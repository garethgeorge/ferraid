//! Narrow, non-blocking boundary between the single-threaded storage engine
//! (`ferraid-coord`) and read-only IPC status/event readers (`ferraid-ipc`).
//!
//! Data crosses this boundary in three lock-free / bounded forms so readers
//! never touch `ferraid-coord`'s mailbox or stall guest IO:
//! 1. [`CoreSnapshot`]: immutable storage snapshot published via
//!    `Arc<RwLock<Arc<CoreSnapshot>>>` on state/job/config/vdev transitions,
//!    degraded reads, IO errors, and the 1 s coordinator housekeeping tick.
//! 2. Live lock-free telemetry handles embedded in every snapshot (aligned with
//!    `status.config_seqno`): per-disk `Arc<AtomicDiskTelemetry>` (parallel 1:1
//!    to `status.members`) and per-vdev `Arc<AtomicIoClassHist>` (inside
//!    `vdevs`).
//! 3. Bounded event ring (`Mutex<EventLog>`, capped at [`EVENT_RING_CAP`] = 256
//!    entries) paired with an [`event_listener::Event`] notifier for stateless
//!    long-polling (`RpcRequest::Events { since_seq, limit, wait_ms }`).

use std::cell::{Cell, RefCell};
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use ferraid_core::array::{ArrayStats, DiskHealth};
use ferraid_core::disk_ref::DiskRef;
use ferraid_core::meta::{Guid, MemberRole, MemberState};
use ferraid_proto::status::{
    ArrayEvent, ArrayState, ArrayStatus, EventKind, FailureReason, LastSweepSummary, MemberStatus,
    MetadataStatus, PoolWarning, Severity,
};
use ferraid_proto::telemetry::MetricsSample;

use super::CoordState;
use super::mailbox::AttachedVdevBinding;
use crate::io::metered_dev::AtomicDiskTelemetry;

/// Maximum retained events in the bounded coordinator event ring.
pub const EVENT_RING_CAP: usize = 256;
/// Maximum retained 1 s telemetry samples in the bounded coordinator history ring.
pub const TELEMETRY_RING_CAP: usize = 120;
/// Conservative serialized response budget (512 KiB) for `TelemetryHistory`
/// frames so replies stay safely below IPC's 1 MiB `MAX_FRAME_BYTES`.
const TELEMETRY_FRAME_BUDGET_BYTES: usize = 512 * 1024;

/// Immutable point-in-time storage snapshot published atomically by
/// `ferraid-coord` on transitions and 1 s housekeeping.
#[derive(Debug, Clone)]
pub struct CoreSnapshot {
    pub snapshot_version: u64,
    pub boot_id: u64,
    pub started_at: Instant,
    pub status: ArrayStatus,
    /// Per-member lock-free OS telemetry handles, parallel 1:1 to
    /// `status.members` and aligned with `status.config_seqno`.
    pub disk_telemetry: Vec<Arc<AtomicDiskTelemetry>>,
    /// Attached ublk data vdevs with their lock-free `AtomicIoClassHist`
    /// handles, aligned with `status.config_seqno`.
    pub vdevs: Vec<AttachedVdevBinding>,
    pub user_recovery_unavailable: bool,
    /// Last completed `scrub` or `verify` summary (loaded from `checkpoints.state`
    /// at boot and updated on sweep completion).
    pub last_sweep: Option<LastSweepSummary>,
}

impl CoreSnapshot {
    /// Initial placeholder snapshot created during boot before the first
    /// full [`CoordState::publish_snapshot`] swap completes.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn placeholder(
        boot_id: u64,
        started_at: Instant,
        meta: &ferraid_core::meta::ArrayMeta,
        config_seqno: u64,
        stats: ArrayStats,
        region_size: u64,
        parity_cover: u64,
        metadata: MetadataStatus,
        read_only: bool,
    ) -> Self {
        Self {
            snapshot_version: 0,
            boot_id,
            started_at,
            status: ArrayStatus {
                array_name: meta.array_name.to_string(),
                array_guid: meta.array_guid.as_guid(),
                config_seqno,
                state: ArrayState::Resyncing,
                stats,
                dirty_regions: 0,
                members: Vec::new(),
                ops: Vec::new(),
                recent_jobs: Vec::new(),
                region_size,
                parity_cover,
                metadata,
                read_only,
                intent_degraded_members: Vec::new(),
                warnings: Vec::new(),
            },
            disk_telemetry: Vec::new(),
            vdevs: Vec::new(),
            user_recovery_unavailable: false,
            last_sweep: None,
        }
    }
}

/// Edge-triggered diff state for coordinator transitions and monotonic
/// [`CoreSnapshot`] versioning.
pub(crate) struct TransitionTracker {
    last_array_state: Cell<ArrayState>,
    last_health_gen: Cell<u64>,
    last_reconciled_health_gen: Cell<Option<u64>>,
    pending_failure_persist: Cell<bool>,
    last_intent_degraded: RefCell<Vec<bool>>,
    last_intent_degraded_gen: Cell<u64>,
    last_mirror_failure: RefCell<Option<String>>,
    snapshot_version: Cell<u64>,
}

impl TransitionTracker {
    pub(crate) fn new(
        initial_state: ArrayState,
        initial_failed_count: usize,
        n_parity: usize,
    ) -> Self {
        Self {
            last_array_state: Cell::new(initial_state),
            last_health_gen: Cell::new(0),
            // If boot starts with any failed member (e.g. missing dedicated
            // intent partition on an `Ok` parity member), run one reconcile pass.
            last_reconciled_health_gen: Cell::new((initial_failed_count == 0).then_some(0)),
            pending_failure_persist: Cell::new(false),
            last_intent_degraded: RefCell::new(vec![false; n_parity]),
            last_intent_degraded_gen: Cell::new(0),
            last_mirror_failure: RefCell::new(None),
            snapshot_version: Cell::new(0),
        }
    }

    pub(crate) fn next_snapshot_version(&self) -> u64 {
        let next = self.snapshot_version.get().wrapping_add(1);
        self.snapshot_version.set(next);
        next
    }

    pub(crate) fn record_health_gen(&self, health_gen: u64) {
        self.last_health_gen.set(health_gen);
    }

    pub(crate) fn health_gen_changed(&self, current_health_gen: u64) -> bool {
        current_health_gen != self.last_health_gen.get()
    }

    pub(crate) fn needs_failure_reconcile(&self, current_health_gen: u64) -> bool {
        self.pending_failure_persist.get()
            || self.last_reconciled_health_gen.get() != Some(current_health_gen)
    }

    pub(crate) fn record_reconciled_health_gen(&self, health_gen: u64) {
        self.last_reconciled_health_gen.set(Some(health_gen));
    }

    pub(crate) fn set_pending_failure_persist(&self, pending: bool) {
        self.pending_failure_persist.set(pending);
    }

    pub(crate) fn intent_degraded_gen_changed(&self, current_intent_gen: u64) -> bool {
        current_intent_gen != self.last_intent_degraded_gen.get()
    }

    /// Re-evaluate `ArrayState`, update tracked state, and emit
    /// `EventKind::StateChanged` into `peek` when a transition occurred.
    pub(crate) fn sync_array_state(
        &self,
        recovery_running: bool,
        members: impl IntoIterator<Item = (MemberState, DiskHealth)>,
        peek: &PeekHandle,
    ) -> bool {
        let next = ArrayState::derive(recovery_running, members);
        let prev = self.last_array_state.get();
        if next != prev {
            self.last_array_state.set(next);
            let sev = match next {
                ArrayState::Degraded => Severity::Error,
                ArrayState::Rebuilding | ArrayState::Resyncing => Severity::Warn,
                ArrayState::Healthy => Severity::Info,
            };
            peek.emit_event(
                sev,
                EventKind::StateChanged {
                    from: prev,
                    to: next,
                },
            );
            true
        } else {
            false
        }
    }

    /// Update tracked external-intent degradation state and emit
    /// `EventKind::IntentDegraded` into `peek` for newly degraded parity disks.
    pub(crate) fn sync_intent_degraded(
        &self,
        parity_members: &[(String, Option<Guid>)],
        current_intent_gen: u64,
        is_degraded: impl Fn(usize) -> bool,
        peek: &PeekHandle,
    ) -> bool {
        let mut prev = self.last_intent_degraded.borrow_mut();
        if prev.len() != parity_members.len() {
            prev.resize(parity_members.len(), false);
        }
        let mut changed = false;
        for (j, (name, guid)) in parity_members.iter().enumerate() {
            let now_deg = is_degraded(j);
            if now_deg && !prev[j] {
                changed = true;
                peek.emit_event(
                    Severity::Error,
                    EventKind::IntentDegraded {
                        disk: name.clone(),
                        guid: *guid,
                        detail:
                            "external intent log IO error; crash recovery will require full resync"
                                .into(),
                    },
                );
            }
            prev[j] = now_deg;
        }
        self.last_intent_degraded_gen.set(current_intent_gen);
        changed
    }

    /// Update tracked config-mirror failure and emit `ConfigMirrorDegraded`
    /// into `peek` when the failure detail changes.
    pub(crate) fn sync_mirror_degraded(&self, failed: Option<String>, peek: &PeekHandle) {
        let mut prev = self.last_mirror_failure.borrow_mut();
        if failed != *prev {
            if let Some(ref detail) = failed {
                peek.emit_event(
                    Severity::Warn,
                    EventKind::ConfigMirrorDegraded {
                        detail: detail.clone(),
                    },
                );
            }
            *prev = failed;
        }
    }
}

impl CoordState {
    /// Return [`PoolWarning::ReadOnlyDirtyDegraded`] when serving read-only
    /// with degraded data disks and an unclean/dirty parity intent state.
    pub(super) fn read_only_dirty_degraded_warning(&self) -> Option<PoolWarning> {
        if !self.boot.read_only {
            return None;
        }
        let dirty_regions = self.core.healthy_dirty_region_union().count_ones();
        if self.boot.read_only_was_clean && dirty_regions == 0 {
            return None;
        }
        let has_degraded_data = (0..self.core.layout().num_data()).any(|i| {
            matches!(
                self.core.disk_health(DiskRef::Data(i)),
                Some(DiskHealth::Failed | DiskHealth::Absent | DiskHealth::Rebuilding)
            )
        });
        has_degraded_data.then_some(PoolWarning::ReadOnlyDirtyDegraded { dirty_regions })
    }

    /// Re-evaluate `ArrayState` and emit `EventKind::StateChanged` on changes.
    pub(super) fn sync_array_state(&self) {
        let (doc, _) = self.config.current();
        self.transitions.sync_array_state(
            self.jobs.recovery.running(),
            doc.members_with_refs().map(|(m, dref)| {
                let h = self.core.disk_health(dref).unwrap_or(DiskHealth::Failed);
                (m.state, h)
            }),
            &self.peek,
        );
    }

    /// Update tracked external-intent degradation and emit `IntentDegraded`
    /// for newly degraded parity disks.
    pub(super) fn sync_intent_degraded(&self) {
        let (doc, _) = self.config.current();
        let parity_members: Vec<(String, Option<Guid>)> = doc
            .members_of(MemberRole::Parity)
            .map(|m| (m.label(), Some(m.part_uuid.as_guid())))
            .collect();
        self.transitions.sync_intent_degraded(
            &parity_members,
            self.core.intent_degraded_gen(),
            |j| self.core.parity_intent_degraded(j),
            &self.peek,
        );
    }

    /// Update tracked config host replica failure and emit
    /// `ConfigMirrorDegraded` when the failure state changes.
    pub(super) fn sync_mirror_degraded(&self) {
        self.transitions
            .sync_mirror_degraded(self.config.degraded_host(), &self.peek);
    }

    /// Construct a side-effect-free [`CoreSnapshot`] for `version`.
    fn build_snapshot(&self, version: u64) -> CoreSnapshot {
        let (doc, seqno) = self.config.current();
        let disk_metrics = self.core.disk_metrics();
        let telem_map = self.dev_telemetry.borrow();
        let rebuild_target = self.rebuild_target.borrow();

        let config_members = self.member_statuses();
        let mut members = Vec::with_capacity(config_members.len());
        let mut disk_telemetry = Vec::with_capacity(config_members.len());

        for m in config_members {
            let h = self.core.disk_health(m.dref).unwrap_or(DiskHealth::Failed);
            let metrics = disk_metrics
                .iter()
                .find(|&&(d, _)| d == m.dref)
                .map(|&(_, mm)| mm)
                .unwrap_or_default();
            let size_bytes = match m.dref {
                DiskRef::Data(i) => self
                    .boot
                    .vdevs
                    .get(i as usize)
                    .map(|v| v.size_bytes)
                    .unwrap_or(0),
                DiskRef::Parity(_) => self.core.parity_cover(),
            };
            let failure_reason = if matches!(
                h,
                DiskHealth::Failed | DiskHealth::Absent | DiskHealth::ClearingFailed
            ) || m.state == MemberState::Failed
            {
                m.failure_reason.or(Some(match h {
                    DiskHealth::Absent => FailureReason::AbsentOnBoot,
                    DiskHealth::Failed if m.state == MemberState::Failed => {
                        FailureReason::ConfigFailed
                    }
                    DiskHealth::Failed | DiskHealth::ClearingFailed => FailureReason::IoError,
                    _ => FailureReason::ConfigFailed,
                }))
            } else {
                None
            };
            let telem = telem_map
                .get(&m.dref)
                .cloned()
                .unwrap_or_else(|| Arc::new(AtomicDiskTelemetry::new(self.boot.started_at)));
            disk_telemetry.push(telem);
            let dev_path = if matches!(h, DiskHealth::Rebuilding | DiskHealth::Syncing)
                && let Some((target_dref, ref target_path)) = *rebuild_target
                && target_dref == m.dref
            {
                target_path.clone()
            } else {
                m.dev_path
            };
            members.push(MemberStatus {
                guid: m.guid,
                role: m.role,
                state: m.state,
                dref: m.dref,
                dev_path,
                health: h,
                size_bytes,
                metrics,
                slot: m.slot,
                failure_reason,
            });
        }

        let ops = self.jobs.collect_active_progress();
        let state = ArrayState::derive(
            self.jobs.recovery.running(),
            members.iter().map(|m| (m.state, m.health)),
        );
        let intent_degraded_members: Vec<String> = doc
            .members_of(MemberRole::Parity)
            .enumerate()
            .filter(|&(j, _)| self.core.parity_intent_degraded(j))
            .map(|(_, m)| m.label())
            .collect();
        let metadata = self.metadata_status();

        let dirty_regions = self.core.dirty_region_union().count_ones();

        let mut warnings = Vec::new();
        if self.config.is_single_config_copy() {
            warnings.push(PoolWarning::SingleConfigCopy {
                parity_count: doc.members_of(MemberRole::Parity).count(),
            });
        }
        for disk in &intent_degraded_members {
            warnings.push(PoolWarning::IntentDegraded {
                disk: disk.clone(),
                detail: "external intent log IO error; crash recovery will require full resync"
                    .into(),
            });
        }
        if let Some(detail) = self.config.degraded_host() {
            warnings.push(PoolWarning::ConfigMirrorDegraded { detail });
        }
        if self.user_recovery_unavailable.get() {
            warnings.push(PoolWarning::UserRecoveryUnavailable);
        }
        if let Some(warn) = self.read_only_dirty_degraded_warning() {
            warnings.push(warn);
        }

        CoreSnapshot {
            snapshot_version: version,
            boot_id: self.boot.boot_id,
            started_at: self.boot.started_at,
            status: ArrayStatus {
                array_name: doc.array_name.to_string(),
                array_guid: doc.array_guid.as_guid(),
                config_seqno: seqno,
                state,
                stats: self.core.stats(),
                dirty_regions,
                members,
                ops,
                recent_jobs: self.jobs.history_snapshot(),
                region_size: self.core.layout().region_size(),
                parity_cover: self.core.parity_cover(),
                metadata,
                read_only: self.boot.read_only,
                intent_degraded_members,
                warnings,
            },
            disk_telemetry,
            vdevs: self.attached_vdevs.borrow().clone(),
            user_recovery_unavailable: self.user_recovery_unavailable.get(),
            last_sweep: self.last_sweep.borrow().clone(),
        }
    }

    /// Record the latest health-transition generation and publish a fresh
    /// [`CoreSnapshot`] to [`PeekHandle`].
    pub(super) fn publish_snapshot(&self) {
        self.transitions
            .record_health_gen(self.core.health_transition_gen());
        let version = self.transitions.next_snapshot_version();
        let snap = self.build_snapshot(version);
        self.peek.publish_snapshot(snap);
    }
}

struct EventLog {
    boot_id: u64,
    started_at: Instant,
    events: VecDeque<ArrayEvent>,
    next_seq: u64,
}

impl EventLog {
    fn new(boot_id: u64, started_at: Instant) -> Self {
        Self {
            boot_id,
            started_at,
            events: VecDeque::with_capacity(EVENT_RING_CAP.min(64)),
            next_seq: 1,
        }
    }

    fn emit(&mut self, severity: Severity, kind: EventKind) -> ArrayEvent {
        let seq = self.next_seq;
        self.next_seq = self.next_seq.saturating_add(1);
        let timestamp_unix_ms = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_millis() as u64;
        let uptime_ms = self.started_at.elapsed().as_millis() as u64;
        let ev = ArrayEvent {
            seq,
            boot_id: self.boot_id,
            timestamp_unix_ms,
            uptime_ms,
            severity,
            kind,
        };
        if self.events.len() >= EVENT_RING_CAP {
            self.events.pop_front();
        }
        self.events.push_back(ev.clone());
        ev
    }

    fn query(&self, since_seq: Option<u64>, limit: Option<usize>) -> (Vec<ArrayEvent>, u64, u64) {
        let latest_seq = self.next_seq.saturating_sub(1);
        let missed = match since_seq {
            Some(since) => match self.events.front() {
                Some(oldest) => oldest.seq.saturating_sub(1).saturating_sub(since),
                None => latest_seq.saturating_sub(since),
            },
            None => 0,
        };
        let mut filtered: Vec<ArrayEvent> = match since_seq {
            Some(since) => self
                .events
                .iter()
                .filter(|e| e.seq > since)
                .cloned()
                .collect(),
            None => self.events.iter().cloned().collect(),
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
        (filtered, latest_seq, missed)
    }

    fn recent(&self, max: usize) -> Vec<ArrayEvent> {
        let skip = self.events.len().saturating_sub(max);
        self.events.iter().skip(skip).cloned().collect()
    }
}

struct PeekInner {
    snapshot: RwLock<Arc<CoreSnapshot>>,
    started_at: Instant,
    boot_id: u64,
    events: Mutex<EventLog>,
    telemetry: Mutex<VecDeque<MetricsSample>>,
    notify: event_listener::Event,
    alive: AtomicBool,
}

/// Cheaply cloneable, non-blocking storage-engine inspection handle shared with
/// `ferraid-ipc` and lightweight status readers.
#[derive(Clone)]
pub struct PeekHandle {
    inner: Arc<PeekInner>,
}

impl PeekHandle {
    pub fn new(initial: CoreSnapshot) -> Self {
        let started_at = initial.started_at;
        let boot_id = initial.boot_id;
        Self {
            inner: Arc::new(PeekInner {
                snapshot: RwLock::new(Arc::new(initial)),
                started_at,
                boot_id,
                events: Mutex::new(EventLog::new(boot_id, started_at)),
                telemetry: Mutex::new(VecDeque::with_capacity(TELEMETRY_RING_CAP.min(32))),
                notify: event_listener::Event::new(),
                alive: AtomicBool::new(true),
            }),
        }
    }

    /// Reference wall-clock epoch shared across coordinator telemetry.
    pub fn started_at(&self) -> Instant {
        self.inner.started_at
    }

    /// Unique per-boot identifier matching `StatusInfo.boot_id` and
    /// `ArrayEvent.boot_id`.
    pub fn boot_id(&self) -> u64 {
        self.inner.boot_id
    }

    /// True while the coordinator thread is still running.
    pub fn is_alive(&self) -> bool {
        self.inner.alive.load(Ordering::Acquire)
    }

    /// Clone the latest published immutable [`CoreSnapshot`] without
    /// contacting `ferraid-coord`.
    pub fn snapshot(&self) -> Arc<CoreSnapshot> {
        let guard = self
            .inner
            .snapshot
            .read()
            .unwrap_or_else(|e| e.into_inner());
        Arc::clone(&guard)
    }

    /// Clone [`ArrayStatus`] directly from the latest published snapshot.
    pub fn array_status(&self) -> ArrayStatus {
        self.snapshot().status.clone()
    }

    /// Atomically swap the published [`CoreSnapshot`].
    pub fn publish_snapshot(&self, snap: CoreSnapshot) {
        let mut guard = self
            .inner
            .snapshot
            .write()
            .unwrap_or_else(|e| e.into_inner());
        *guard = Arc::new(snap);
    }

    /// Append an [`ArrayEvent`] to the bounded ring (`CAP = 256`) and notify
    /// all long-polling waiters.
    pub fn emit_event(&self, severity: Severity, kind: EventKind) -> ArrayEvent {
        let ev = self
            .inner
            .events
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .emit(severity, kind);
        self.inner.notify.notify(usize::MAX);
        ev
    }

    /// Query events from the bounded event ring, returning
    /// `(events, latest_seq, missed)`.
    pub fn events(
        &self,
        since_seq: Option<u64>,
        limit: Option<usize>,
    ) -> (Vec<ArrayEvent>, u64, u64) {
        self.inner
            .events
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .query(since_seq, limit)
    }

    /// Return up to `max` newest events in chronological order.
    pub fn recent_events(&self, max: usize) -> Vec<ArrayEvent> {
        self.inner
            .events
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .recent(max)
    }

    /// Append one 1 s [`MetricsSample`] to the bounded telemetry history ring
    /// (`CAP = 120`), evicting the oldest sample once full.
    pub fn push_telemetry_sample(&self, sample: MetricsSample) {
        let mut ring = self
            .inner
            .telemetry
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if ring.len() >= TELEMETRY_RING_CAP {
            ring.pop_front();
        }
        ring.push_back(sample);
    }

    /// Query bounded 1 s telemetry history samples in chronological order.
    ///
    /// Filters to `uptime_ms > since` when `since_uptime_ms` is `Some`, then
    /// retains the newest matching samples capped by both `limit` and a 512 KiB
    /// serialized frame-budget cap so responses never exceed `MAX_FRAME_BYTES`.
    pub fn telemetry_history(
        &self,
        since_uptime_ms: Option<u64>,
        limit: Option<usize>,
    ) -> Vec<MetricsSample> {
        let ring = self
            .inner
            .telemetry
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let mut filtered: Vec<MetricsSample> = match since_uptime_ms {
            Some(since) => ring
                .iter()
                .filter(|s| s.uptime_ms > since)
                .cloned()
                .collect(),
            None => ring.iter().cloned().collect(),
        };
        if filtered.is_empty() {
            return filtered;
        }
        let max_disk_count = filtered
            .iter()
            .map(|s| s.disk_rates.len())
            .max()
            .unwrap_or(0);
        let max_bytes_per_sample = 400usize.saturating_add(max_disk_count.saturating_mul(260));
        let safe_cap =
            (TELEMETRY_FRAME_BUDGET_BYTES / max_bytes_per_sample).clamp(1, TELEMETRY_RING_CAP);
        let effective_cap = limit.map_or(safe_cap, |l| l.min(safe_cap));
        if filtered.len() > effective_cap {
            let drop_n = filtered.len() - effective_cap;
            filtered.drain(..drop_n);
        }
        filtered
    }

    /// Register a listener for new events or coordinator stop.
    ///
    /// Callers implementing long-polling MUST call `listen_events()` BEFORE
    /// checking `events(...)` so no concurrent `emit_event` wakeup is missed.
    pub fn listen_events(&self) -> event_listener::EventListener {
        self.inner.notify.listen()
    }

    /// Mark the coordinator stopped and wake any long-polling waiters.
    pub(crate) fn mark_stopped(&self) {
        self.inner.alive.store(false, Ordering::Release);
        self.inner.notify.notify(usize::MAX);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ferraid_core::array::OpKind;
    use ferraid_core::meta::Guid;

    fn dummy_snapshot(seqno: u64) -> CoreSnapshot {
        CoreSnapshot {
            snapshot_version: 1,
            boot_id: 7,
            started_at: Instant::now(),
            status: ArrayStatus {
                array_name: "tank".into(),
                array_guid: Guid([1u8; 16]),
                config_seqno: seqno,
                state: ArrayState::Healthy,
                stats: ArrayStats::default(),
                dirty_regions: 0,
                members: Vec::new(),
                ops: Vec::new(),
                recent_jobs: Vec::new(),
                region_size: 65536,
                parity_cover: 65536,
                metadata: MetadataStatus::default(),
                read_only: false,
                intent_degraded_members: Vec::new(),
                warnings: Vec::new(),
            },
            disk_telemetry: Vec::new(),
            vdevs: Vec::new(),
            user_recovery_unavailable: false,
            last_sweep: None,
        }
    }

    #[test]
    fn event_ring_is_bounded_tracks_missed_and_swaps_snapshots_atomically() {
        let peek = PeekHandle::new(dummy_snapshot(1));
        assert_eq!(peek.snapshot().status.config_seqno, 1);

        peek.publish_snapshot(dummy_snapshot(2));
        assert_eq!(peek.snapshot().status.config_seqno, 2);

        for i in 0..(EVENT_RING_CAP + 40) {
            peek.emit_event(
                Severity::Info,
                EventKind::FailurePersisted {
                    disk: format!("d{i}"),
                    guid: None,
                    seqno: i as u64,
                },
            );
        }
        // Asking from seq 0 detects all 40 evicted events and returns the surviving 256.
        let (evs, latest, missed) = peek.events(Some(0), None);
        assert_eq!(missed, 40);
        assert_eq!(latest, (EVENT_RING_CAP + 40) as u64);
        assert_eq!(evs.len(), EVENT_RING_CAP);
        assert_eq!(evs[0].seq, 41);
        assert_eq!(
            evs[0].kind,
            EventKind::FailurePersisted {
                disk: "d40".into(),
                guid: None,
                seqno: 40,
            }
        );
        assert_eq!(
            evs[EVENT_RING_CAP - 1].kind,
            EventKind::FailurePersisted {
                disk: format!("d{}", EVENT_RING_CAP + 39),
                guid: None,
                seqno: (EVENT_RING_CAP + 39) as u64,
            }
        );

        // Asking since seq 40 has 0 missed; asking since latest wakes on next emit_event.
        let (evs_exact, latest_exact, missed_exact) = peek.events(Some(40), None);
        assert_eq!(missed_exact, 0);
        assert_eq!(latest_exact, latest);
        assert_eq!(evs_exact.len(), EVENT_RING_CAP);

        let listener = peek.listen_events();
        peek.emit_event(
            Severity::Info,
            EventKind::JobFinished {
                op: OpKind::Scrub,
                disk: None,
                guid: None,
                error: None,
                aborted: false,
            },
        );
        smol::block_on(listener);
        let (evs2, latest2, missed2) = peek.events(Some(latest), None);
        assert_eq!(missed2, 0);
        assert_eq!(latest2, latest + 1);
        assert_eq!(evs2.len(), 1);
        assert_eq!(peek.recent_events(1).len(), 1);
    }

    #[test]
    fn transition_tracker_detects_state_intent_and_mirror_edges() {
        let peek = PeekHandle::new(dummy_snapshot(1));
        let tracker = TransitionTracker::new(ArrayState::Resyncing, 0, 2);

        assert_eq!(tracker.next_snapshot_version(), 1);
        assert_eq!(tracker.next_snapshot_version(), 2);
        assert!(!tracker.health_gen_changed(0));
        assert!(tracker.health_gen_changed(1));
        tracker.record_health_gen(1);
        assert!(!tracker.health_gen_changed(1));

        // Failure reconcile gate: healthy (gen 0) skips; transition or pending retry triggers.
        assert!(!tracker.needs_failure_reconcile(0));
        assert!(tracker.needs_failure_reconcile(1));
        tracker.record_reconciled_health_gen(1);
        assert!(!tracker.needs_failure_reconcile(1));
        tracker.set_pending_failure_persist(true);
        assert!(tracker.needs_failure_reconcile(1));
        tracker.set_pending_failure_persist(false);
        assert!(!tracker.needs_failure_reconcile(1));
        // Subsequent monotonic generation always triggers even if failed count aliases.
        assert!(tracker.needs_failure_reconcile(3));

        // State edge: Recovering -> Healthy -> Degraded (repeated Healthy is a no-op).
        assert!(tracker.sync_array_state(
            false,
            [
                (MemberState::Ok, DiskHealth::Healthy),
                (MemberState::Ok, DiskHealth::Healthy),
            ],
            &peek
        ));
        assert!(!tracker.sync_array_state(
            false,
            [
                (MemberState::Ok, DiskHealth::Healthy),
                (MemberState::Ok, DiskHealth::Healthy),
            ],
            &peek
        ));
        assert!(tracker.sync_array_state(
            false,
            [
                (MemberState::Failed, DiskHealth::Failed),
                (MemberState::Ok, DiskHealth::Healthy),
            ],
            &peek
        ));

        // Intent degraded edge: emits once on false -> true transition.
        let names = vec![("p0".to_string(), None), ("p1".to_string(), None)];
        assert!(tracker.sync_intent_degraded(&names, 1, |j| j == 1, &peek));
        assert!(!tracker.sync_intent_degraded(&names, 1, |j| j == 1, &peek));
        assert!(!tracker.intent_degraded_gen_changed(1));
        assert!(tracker.intent_degraded_gen_changed(2));

        // Mirror failure: emits on new Some detail, ignores repeats, quiet on clear.
        let fail1 = Some("/mnt/usb: eio".to_string());
        tracker.sync_mirror_degraded(fail1.clone(), &peek);
        tracker.sync_mirror_degraded(fail1, &peek);
        tracker.sync_mirror_degraded(None, &peek);

        let (evs, latest, missed) = peek.events(None, None);
        assert_eq!(missed, 0);
        assert_eq!(latest, 4);
        assert_eq!(evs.len(), 4);
        assert_eq!(
            evs[0].kind,
            EventKind::StateChanged {
                from: ArrayState::Resyncing,
                to: ArrayState::Healthy,
            }
        );
        assert_eq!(
            evs[1].kind,
            EventKind::StateChanged {
                from: ArrayState::Healthy,
                to: ArrayState::Degraded,
            }
        );
        assert!(matches!(
            evs[2].kind,
            EventKind::IntentDegraded { ref disk, .. } if disk == "p1"
        ));
        assert!(matches!(
            evs[3].kind,
            EventKind::ConfigMirrorDegraded { .. }
        ));
    }

    #[test]
    fn telemetry_ring_is_bounded_filters_since_uptime_and_enforces_frame_budget() {
        use ferraid_proto::rpc::{RpcResponse, WireResponse};
        use ferraid_proto::telemetry::{ArrayLiveTotals, DiskLiveRates, DiskOsRates};

        let peek = PeekHandle::new(dummy_snapshot(1));
        assert!(peek.telemetry_history(None, None).is_empty());

        for i in 1..=(TELEMETRY_RING_CAP + 25) {
            peek.push_telemetry_sample(MetricsSample {
                uptime_ms: (i as u64) * 1_000,
                dirty_regions: i as u64,
                array_totals: ArrayLiveTotals {
                    guest_read_iops: i as u64,
                    ..Default::default()
                },
                disk_rates: vec![DiskOsRates::default(); 5],
                vdev_rates: Vec::new(),
            });
        }

        // Bounded at TELEMETRY_RING_CAP (oldest 25 evicted).
        let all = peek.telemetry_history(None, None);
        assert_eq!(all.len(), TELEMETRY_RING_CAP);
        assert_eq!(all.first().unwrap().uptime_ms, 26_000);
        assert_eq!(all.last().unwrap().uptime_ms, 145_000);

        // `since_uptime_ms` strictly filters `uptime_ms > since`.
        let since = peek.telemetry_history(Some(140_000), None);
        assert_eq!(since.len(), 5);
        assert_eq!(since.first().unwrap().uptime_ms, 141_000);
        assert_eq!(since.last().unwrap().uptime_ms, 145_000);

        // `limit` retains the newest matching samples; limit 0 returns empty.
        let latest_two = peek.telemetry_history(None, Some(2));
        assert_eq!(latest_two.len(), 2);
        assert_eq!(latest_two[0].uptime_ms, 144_000);
        assert_eq!(latest_two[1].uptime_ms, 145_000);
        assert!(peek.telemetry_history(None, Some(0)).is_empty());

        // 64-disk worst-case payload enforces 512 KiB budget (`safe_cap == 30`) and stays < 1 MiB.
        let big_peek = PeekHandle::new(dummy_snapshot(1));
        let busy_disk = DiskOsRates {
            io: DiskLiveRates {
                read_iops: u64::MAX,
                write_iops: u64::MAX,
                read_bps: u64::MAX,
                write_bps: u64::MAX,
                read_p50_us: Some(u64::MAX),
                read_p99_us: Some(u64::MAX),
                write_p50_us: Some(u64::MAX),
                write_p99_us: Some(u64::MAX),
            },
            intent_writes_per_sec: u64::MAX,
            intent_bps: u64::MAX,
            intent_p99_us: Some(u64::MAX),
        };
        for i in 1..=TELEMETRY_RING_CAP {
            big_peek.push_telemetry_sample(MetricsSample {
                uptime_ms: (i as u64) * 1_000,
                dirty_regions: 99,
                array_totals: ArrayLiveTotals {
                    guest_read_iops: u64::MAX,
                    guest_write_iops: u64::MAX,
                    guest_read_bps: u64::MAX,
                    guest_write_bps: u64::MAX,
                    dev_read_iops: u64::MAX,
                    dev_write_iops: u64::MAX,
                    dev_read_bps: u64::MAX,
                    dev_write_bps: u64::MAX,
                    intent_writes_per_sec: u64::MAX,
                    intent_bps: u64::MAX,
                    write_amp_x100: Some(u32::MAX),
                    guest_p50_us: Some(u64::MAX),
                    guest_p99_us: Some(u64::MAX),
                    dev_p50_us: Some(u64::MAX),
                    dev_p99_us: Some(u64::MAX),
                },
                disk_rates: vec![busy_disk; 64],
                vdev_rates: Vec::new(),
            });
        }
        let capped = big_peek.telemetry_history(None, Some(TELEMETRY_RING_CAP));
        assert_eq!(capped.len(), 30);
        assert_eq!(capped.first().unwrap().uptime_ms, 91_000);
        assert_eq!(capped.last().unwrap().uptime_ms, 120_000);
        let wire = WireResponse::new(
            Some(1),
            RpcResponse::TelemetryHistory {
                boot_id: 7,
                samples: capped,
            },
        );
        let encoded = serde_json::to_vec(&wire).unwrap();
        assert!(
            encoded.len() < (1 << 20),
            "64-disk TelemetryHistory reply must stay well under 1 MiB, got {} bytes",
            encoded.len()
        );
    }
}
