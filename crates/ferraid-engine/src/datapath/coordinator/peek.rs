//! Narrow, non-blocking boundary between the single-threaded storage engine
//! (`ferraid-coord`) and the dedicated observability thread (`ferraid-obs`).
//!
//! Data crosses this boundary in three lock-free / bounded forms so QoL
//! consumers never touch `ferraid-coord`'s mailbox or stall guest IO:
//! 1. [`CoreStateSnapshot`]: immutable storage snapshot published via
//!    `Arc<RwLock<Arc<CoreStateSnapshot>>>` ONLY on state/job/config
//!    transitions and the 1 s coordinator housekeeping tick. Readers clone the
//!    `Arc` in nanoseconds without blocking writers.
//! 2. Live lock-free telemetry handles embedded in every snapshot (aligned with
//!    `config_seqno`): per-disk `Arc<AtomicDiskTelemetry>` (parallel 1:1 to
//!    `members`) and per-vdev `Arc<GuestVdevTelemetry>` (inside `vdevs`).
//! 3. Bounded transition ring (`Mutex<VecDeque<TransitionEvent>>`, capped at
//!    [`TRANSITION_RING_CAP`] = 256 entries) pushed ONLY on rare coordinator
//!    transitions (`JobStarted`/`JobFinished`, member failures, array state
//!    transitions, intent degradation, mirror degradation, worker recovery) so
//!    `EventBus` fanout runs entirely on `ferraid-obs`.

use std::cell::{Cell, RefCell};
use std::collections::VecDeque;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex, RwLock};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use ferraid_core::array::{ArrayStats, DiskHealth};
use ferraid_core::disk_ref::DiskRef;
use ferraid_core::meta::{Guid, MemberRole, MemberState, MetadataMode, ParityScheme};
use ferraid_proto::status::{
    ArrayState, ArrayStatus, EventKind, FailureReason, IdleClearSummary, LiveJobSnapshot,
    MemberStatus, MetadataStatus, OpProgress, PoolWarning, RebuildSummary, RecoverySummary,
    ScrubSummary, Severity, VerifySummary,
};
use ferraid_proto::telemetry::WindowedRate;

use super::CoordState;
use super::mailbox::AttachedVdevBinding;
use crate::datapath::io::metered_dev::AtomicDiskTelemetry;

/// Maximum queued transition events retained between `ferraid-coord` and
/// `ferraid-obs` (oldest dropped on overflow).
pub const TRANSITION_RING_CAP: usize = 256;

/// Raw active background job progress published by `ferraid-coord`.
///
/// Sliding-window throughput / ETA (`RateWindow`) is computed solely inside
/// `ferraid-obs` so `ferraid-coord` performs zero QoL rate math.
#[derive(Debug, Clone)]
pub struct RawJobProgress {
    pub snapshot: LiveJobSnapshot,
    pub unit_bytes: u64,
    pub elapsed_ms: u64,
    pub paused: bool,
    pub cancellable: bool,
}

impl RawJobProgress {
    /// Materialize wire [`OpProgress`] using a rate computed by `ferraid-obs`
    /// (or [`WindowedRate::default()`] when read directly without an observer).
    pub fn to_op_progress(&self, rate: WindowedRate) -> OpProgress {
        OpProgress {
            snapshot: self.snapshot.clone(),
            elapsed_ms: self.elapsed_ms,
            rate,
            paused: self.paused,
            cancellable: self.cancellable,
        }
    }
}

/// Rare operational transition emitted by `ferraid-coord` (or vdev attach) into
/// the bounded transition ring for asynchronous consumption by `ferraid-obs`.
#[derive(Debug, Clone)]
pub struct TransitionEvent {
    pub severity: Severity,
    pub kind: EventKind,
    pub timestamp_unix_ms: u64,
    pub uptime_ms: u64,
    /// When `true`, `ferraid-obs` immediately broadcasts a fresh
    /// `StreamFrame::Snapshot` to active subscribers after emitting this event.
    pub broadcast_snapshot: bool,
}

impl TransitionEvent {
    pub(crate) fn now(
        started_at: Instant,
        severity: Severity,
        kind: EventKind,
        broadcast_snapshot: bool,
    ) -> Self {
        let timestamp_unix_ms = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_millis() as u64;
        Self {
            severity,
            kind,
            timestamp_unix_ms,
            uptime_ms: started_at.elapsed().as_millis() as u64,
            broadcast_snapshot,
        }
    }
}

/// Immutable point-in-time storage snapshot published atomically by
/// `ferraid-coord` on state/job/config transitions and 1 s housekeeping.
#[derive(Debug, Clone)]
pub struct CoreStateSnapshot {
    pub snapshot_version: u64,
    pub boot_id: u64,
    pub started_at: Instant,
    pub array_name: String,
    pub array_guid: Guid,
    pub config_seqno: u64,
    pub state: ArrayState,
    pub stats: ArrayStats,
    pub dirty_regions: u64,
    pub members: Vec<MemberStatus>,
    /// Per-member lock-free OS telemetry handles, parallel 1:1 to `members`
    /// and aligned with `config_seqno`.
    pub disk_telemetry: Vec<Arc<AtomicDiskTelemetry>>,
    pub active_jobs: Vec<RawJobProgress>,
    pub last_rebuild: Option<RebuildSummary>,
    pub last_scrub: Option<ScrubSummary>,
    pub last_verify: Option<VerifySummary>,
    pub last_recovery: Option<RecoverySummary>,
    pub last_idle_clear: Option<IdleClearSummary>,
    pub granule_size: u64,
    pub region_size: u64,
    pub parity_cover: u64,
    pub metadata_mode: MetadataMode,
    pub metadata: MetadataStatus,
    pub parity_scheme: ParityScheme,
    pub read_only: bool,
    pub intent_degraded: bool,
    pub intent_degraded_members: Vec<String>,
    pub warnings: Vec<PoolWarning>,
    pub config_redundancy_warning: Option<String>,
    /// Attached ublk data vdevs with their lock-free [`GuestVdevTelemetry`]
    /// handles, aligned with `config_seqno`.
    pub vdevs: Vec<AttachedVdevBinding>,
    pub user_recovery_unavailable: bool,
}

impl CoreStateSnapshot {
    /// Materialize [`ArrayStatus`] with caller-supplied `ops` (used by
    /// `ferraid-obs` after attaching sliding-window `RateWindow` estimates).
    pub fn to_array_status_with_ops(&self, ops: Vec<OpProgress>) -> ArrayStatus {
        ArrayStatus {
            array_name: self.array_name.clone(),
            array_guid: self.array_guid,
            config_seqno: self.config_seqno,
            state: self.state,
            stats: self.stats,
            dirty_regions: self.dirty_regions,
            members: self.members.clone(),
            ops,
            last_rebuild: self.last_rebuild.clone(),
            last_scrub: self.last_scrub.clone(),
            last_verify: self.last_verify.clone(),
            last_recovery: self.last_recovery.clone(),
            last_idle_clear: self.last_idle_clear.clone(),
            granule_size: self.granule_size,
            region_size: self.region_size,
            parity_cover: self.parity_cover,
            metadata_mode: self.metadata_mode,
            metadata: self.metadata.clone(),
            parity_scheme: self.parity_scheme,
            read_only: self.read_only,
            intent_degraded: self.intent_degraded,
            intent_degraded_members: self.intent_degraded_members.clone(),
            warnings: self.warnings.clone(),
            config_redundancy_warning: self.config_redundancy_warning.clone(),
        }
    }

    /// Lightweight [`ArrayStatus`] conversion for direct engine/test callers
    /// that do not require sliding-window job rate math.
    pub fn to_array_status(&self) -> ArrayStatus {
        let ops = self
            .active_jobs
            .iter()
            .map(|j| j.to_op_progress(WindowedRate::default()))
            .collect();
        self.to_array_status_with_ops(ops)
    }

    /// Initial placeholder snapshot created during boot before the first
    /// full [`CoordState::publish_core_snapshot`] swap completes.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn placeholder(
        boot_id: u64,
        started_at: Instant,
        meta: &ferraid_core::meta::ArrayMeta,
        config_seqno: u64,
        stats: ArrayStats,
        granule_size: u64,
        region_size: u64,
        parity_cover: u64,
        metadata: MetadataStatus,
        read_only: bool,
    ) -> Self {
        Self {
            snapshot_version: 0,
            boot_id,
            started_at,
            array_name: meta.array_name.clone(),
            array_guid: meta.array_guid,
            config_seqno,
            state: ArrayState::Recovering,
            stats,
            dirty_regions: 0,
            members: Vec::new(),
            disk_telemetry: Vec::new(),
            active_jobs: Vec::new(),
            last_rebuild: None,
            last_scrub: None,
            last_verify: None,
            last_recovery: None,
            last_idle_clear: None,
            granule_size,
            region_size,
            parity_cover,
            metadata_mode: meta.metadata_mode,
            metadata,
            parity_scheme: meta.parity_scheme,
            read_only,
            intent_degraded: false,
            intent_degraded_members: Vec::new(),
            warnings: Vec::new(),
            config_redundancy_warning: None,
            vdevs: Vec::new(),
            user_recovery_unavailable: false,
        }
    }
}

fn format_mirror_failures(failed: &[(PathBuf, String)]) -> String {
    failed
        .iter()
        .map(|(p, e)| format!("{}: {e}", p.display()))
        .collect::<Vec<_>>()
        .join("; ")
}

/// Edge-triggered diff state for rare coordinator transitions and monotonic
/// [`CoreStateSnapshot`] versioning.
pub(crate) struct TransitionTracker {
    last_array_state: Cell<ArrayState>,
    last_failed_count: Cell<usize>,
    last_intent_degraded: RefCell<Vec<bool>>,
    last_intent_degraded_count: Cell<usize>,
    last_mirror_failures: RefCell<Vec<(PathBuf, String)>>,
    snapshot_version: Cell<u64>,
}

impl TransitionTracker {
    pub(crate) fn new(
        initial_state: ArrayState,
        initial_failed_count: usize,
        n_parity: usize,
        initial_intent_degraded_count: usize,
    ) -> Self {
        Self {
            last_array_state: Cell::new(initial_state),
            last_failed_count: Cell::new(initial_failed_count),
            last_intent_degraded: RefCell::new(vec![false; n_parity]),
            last_intent_degraded_count: Cell::new(initial_intent_degraded_count),
            last_mirror_failures: RefCell::new(Vec::new()),
            snapshot_version: Cell::new(0),
        }
    }

    pub(crate) fn next_snapshot_version(&self) -> u64 {
        let next = self.snapshot_version.get().wrapping_add(1);
        self.snapshot_version.set(next);
        next
    }

    pub(crate) fn record_failed_count(&self, failed_count: usize) {
        self.last_failed_count.set(failed_count);
    }

    pub(crate) fn failed_count_changed(&self, current_failed: usize) -> bool {
        current_failed != self.last_failed_count.get()
    }

    pub(crate) fn intent_degraded_count_changed(&self, current_degraded: usize) -> bool {
        current_degraded != self.last_intent_degraded_count.get()
    }

    /// Observe `ArrayState` transitions and push `EventKind::StateChanged` to
    /// `peek`. Returns `true` if a state transition occurred.
    pub(crate) fn check_array_state(
        &self,
        recovery_running: bool,
        health: impl IntoIterator<Item = DiskHealth>,
        peek: &PeekHandle,
    ) -> bool {
        let next = ArrayState::derive(recovery_running, health);
        let prev = self.last_array_state.get();
        if next != prev {
            self.last_array_state.set(next);
            let sev = match next {
                ArrayState::Degraded => Severity::Error,
                ArrayState::Rebuilding | ArrayState::Recovering => Severity::Warn,
                ArrayState::Healthy => Severity::Info,
            };
            peek.record_transition(
                sev,
                EventKind::StateChanged {
                    from: prev,
                    to: next,
                },
                true,
            );
            true
        } else {
            false
        }
    }

    /// Detect newly degraded external parity intent logs and emit
    /// `EventKind::IntentDegraded` to `peek`.
    pub(crate) fn check_intent_degraded(
        &self,
        parity_names: &[String],
        is_degraded: impl Fn(usize) -> bool,
        peek: &PeekHandle,
    ) -> bool {
        let mut prev = self.last_intent_degraded.borrow_mut();
        if prev.len() != parity_names.len() {
            prev.resize(parity_names.len(), false);
        }
        let mut changed = false;
        for (j, name) in parity_names.iter().enumerate() {
            let now_deg = is_degraded(j);
            if now_deg && !prev[j] {
                changed = true;
                peek.record_transition(
                    Severity::Error,
                    EventKind::IntentDegraded {
                        disk: name.clone(),
                        detail:
                            "external intent log IO error; crash recovery will require full resync"
                                .into(),
                    },
                    true,
                );
            }
            prev[j] = now_deg;
        }
        self.last_intent_degraded_count
            .set(prev.iter().filter(|&&b| b).count());
        changed
    }

    /// Inspect secondary config mirror failures and emit a rare
    /// `ConfigMirrorDegraded` transition when the failure set changes.
    pub(crate) fn check_mirror_degraded(&self, failed: Vec<(PathBuf, String)>, peek: &PeekHandle) {
        let mut prev = self.last_mirror_failures.borrow_mut();
        if failed != *prev {
            if !failed.is_empty() {
                let detail = format_mirror_failures(&failed);
                peek.record_transition(
                    Severity::Warn,
                    EventKind::ConfigMirrorDegraded { detail },
                    true,
                );
            }
            *prev = failed;
        }
    }
}

impl CoordState {
    /// Observe `ArrayState` transitions and push `EventKind::StateChanged` to
    /// `ferraid-obs`. Returns `true` if a state transition occurred.
    pub(super) fn check_state_transition(&self) -> bool {
        let health = self.core.health();
        self.transitions.check_array_state(
            self.jobs.recovery.running(),
            health.into_iter().map(|(_, h)| h),
            &self.peek,
        )
    }

    /// Detect newly degraded external parity intent logs and emit a rare
    /// `EventKind::IntentDegraded` transition to `ferraid-obs`.
    pub(super) fn check_intent_degraded_transitions(&self) -> bool {
        let (doc, _) = self.config.current();
        let parity_names: Vec<String> = doc
            .members_of(MemberRole::Parity)
            .map(|m| m.name.clone())
            .collect();
        self.transitions.check_intent_degraded(
            &parity_names,
            |j| self.core.parity_intent_degraded(j),
            &self.peek,
        )
    }

    /// Inspect `PosixHostConfigStore::last_mirror_report` and emit a rare
    /// `ConfigMirrorDegraded` transition when secondary mirror failures change.
    pub(super) fn check_mirror_degraded(&self) {
        let report = self.config.last_mirror_report();
        self.transitions
            .check_mirror_degraded(report.failed, &self.peek);
    }

    /// Build an immutable [`CoreStateSnapshot`] aligned with `config_seqno`.
    pub(super) fn build_core_snapshot(&self) -> CoreStateSnapshot {
        let version = self.transitions.next_snapshot_version();

        let (doc, seqno) = self.config.current();
        let health = self.core.health();
        let disk_metrics = self.core.disk_metrics();
        let reasons = self.failure_reasons.borrow();
        let telem_map = self.dev_telemetry.borrow();

        let config_members = self.config.member_statuses();
        let mut members = Vec::with_capacity(config_members.len());
        let mut disk_telemetry = Vec::with_capacity(config_members.len());

        for m in config_members {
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
                DiskRef::Data(i) => self.boot.vdev_sizes.get(i as usize).copied().unwrap_or(0),
                DiskRef::Parity(_) => self.boot.parity_cover,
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
            let telem = telem_map
                .get(&m.dref)
                .cloned()
                .unwrap_or_else(|| Arc::new(AtomicDiskTelemetry::new(self.boot.started_at)));
            disk_telemetry.push(telem);
            members.push(MemberStatus {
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
            });
        }

        let active_jobs = self.jobs.collect_active_progress();
        let state = ArrayState::derive(
            self.jobs.recovery.running(),
            members.iter().map(|m| m.health),
        );
        let intent_degraded_members: Vec<String> = doc
            .members_of(MemberRole::Parity)
            .enumerate()
            .filter(|&(j, _)| self.core.parity_intent_degraded(j))
            .map(|(_, m)| m.name.clone())
            .collect();
        let intent_degraded = !intent_degraded_members.is_empty();
        let config_redundancy_warning = if doc.metadata_mode == MetadataMode::External {
            self.config.check_external_redundancy()
        } else {
            None
        };
        let metadata = self.config.metadata_status();

        let mut warnings = Vec::new();
        if doc.metadata_mode == MetadataMode::External && config_redundancy_warning.is_some() {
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
        let mirror_report = self.config.last_mirror_report();
        if !mirror_report.failed.is_empty() {
            warnings.push(PoolWarning::ConfigMirrorDegraded {
                detail: format_mirror_failures(&mirror_report.failed),
            });
        }
        if self.user_recovery_unavailable.get() {
            warnings.push(PoolWarning::UserRecoveryUnavailable);
        }

        CoreStateSnapshot {
            snapshot_version: version,
            boot_id: self.boot.boot_id,
            started_at: self.boot.started_at,
            array_name: doc.array_name.clone(),
            array_guid: doc.array_guid,
            config_seqno: seqno,
            state,
            stats: self.core.stats(),
            dirty_regions: self.core.dirty_region_union().count_ones(),
            members,
            disk_telemetry,
            active_jobs,
            last_rebuild: self.jobs.rebuild.last(),
            last_scrub: self.jobs.scrub.last(),
            last_verify: self.jobs.verify.last(),
            last_recovery: self.jobs.recovery.last(),
            last_idle_clear: self.jobs.idle_clear.last(),
            granule_size: self.core.layout().granule_size(),
            region_size: self.core.layout().region_size(),
            parity_cover: self.boot.parity_cover,
            metadata_mode: doc.metadata_mode,
            metadata,
            parity_scheme: doc.parity_scheme,
            read_only: self.boot.read_only,
            intent_degraded,
            intent_degraded_members,
            warnings,
            config_redundancy_warning,
            vdevs: self.attached_vdevs.borrow().clone(),
            user_recovery_unavailable: self.user_recovery_unavailable.get(),
        }
    }

    /// Publish a fresh [`CoreStateSnapshot`] to [`PeekHandle`].
    pub(super) fn publish_core_snapshot(&self) {
        self.transitions
            .record_failed_count(self.core.failed_disk_count());
        let snap = self.build_core_snapshot();
        self.peek.publish_core_snapshot(snap);
    }
}

struct TransitionRing {
    events: VecDeque<TransitionEvent>,
    /// Monotonic counter bumped whenever `ferraid-coord` wants active
    /// subscribers to receive an immediate `StreamFrame::Snapshot`.
    snapshot_broadcast_seq: u64,
    /// Monotonic counter bumped by `ferraid-obs` callers (`ObserverHandle`) to
    /// wake the observer thread promptly on RPC or shutdown.
    observer_wake_seq: u64,
    closed: bool,
}

struct PeekInner {
    snapshot: RwLock<Arc<CoreStateSnapshot>>,
    started_at: Instant,
    boot_id: u64,
    transitions: Mutex<TransitionRing>,
    transition_cv: Condvar,
    alive: AtomicBool,
}

/// Cheaply cloneable, non-blocking storage-engine inspection handle shared with
/// `ferraid-obs` and lightweight status readers.
#[derive(Clone)]
pub struct PeekHandle {
    inner: Arc<PeekInner>,
}

impl PeekHandle {
    pub(crate) fn new(initial: CoreStateSnapshot) -> Self {
        let started_at = initial.started_at;
        let boot_id = initial.boot_id;
        Self {
            inner: Arc::new(PeekInner {
                snapshot: RwLock::new(Arc::new(initial)),
                started_at,
                boot_id,
                transitions: Mutex::new(TransitionRing {
                    events: VecDeque::with_capacity(TRANSITION_RING_CAP.min(64)),
                    snapshot_broadcast_seq: 0,
                    observer_wake_seq: 0,
                    closed: false,
                }),
                transition_cv: Condvar::new(),
                alive: AtomicBool::new(true),
            }),
        }
    }

    /// Reference wall-clock epoch shared across coordinator telemetry and
    /// `ferraid-obs`.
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

    /// Clone the latest published immutable [`CoreStateSnapshot`] without
    /// contacting `ferraid-coord`.
    pub fn snapshot(&self) -> Arc<CoreStateSnapshot> {
        let guard = self
            .inner
            .snapshot
            .read()
            .unwrap_or_else(|e| e.into_inner());
        Arc::clone(&guard)
    }

    /// Build an [`ArrayStatus`] directly from the latest published snapshot.
    pub fn array_status(&self) -> ArrayStatus {
        self.snapshot().to_array_status()
    }

    /// Atomically swap the published [`CoreStateSnapshot`] (called only by
    /// `ferraid-coord` on transitions and 1 s housekeeping).
    pub(crate) fn publish_core_snapshot(&self, snap: CoreStateSnapshot) {
        let mut guard = self
            .inner
            .snapshot
            .write()
            .unwrap_or_else(|e| e.into_inner());
        *guard = Arc::new(snap);
    }

    /// Push a rare [`TransitionEvent`] into the bounded transition ring
    /// (dropping the oldest entry if full at [`TRANSITION_RING_CAP`]) and wake
    /// any waiting observer thread.
    pub fn push_transition(&self, ev: TransitionEvent) {
        let mut ring = self
            .inner
            .transitions
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if ring.events.len() >= TRANSITION_RING_CAP {
            ring.events.pop_front();
        }
        if ev.broadcast_snapshot {
            ring.snapshot_broadcast_seq = ring.snapshot_broadcast_seq.wrapping_add(1);
        }
        ring.events.push_back(ev);
        self.inner.transition_cv.notify_all();
    }

    /// Convenience helper for recording a rare transition timestamped against
    /// this array's shared `started_at`.
    pub fn record_transition(&self, severity: Severity, kind: EventKind, broadcast_snapshot: bool) {
        self.push_transition(TransitionEvent::now(
            self.inner.started_at,
            severity,
            kind,
            broadcast_snapshot,
        ));
    }

    /// Request an immediate `StreamFrame::Snapshot` broadcast to active
    /// subscribers without emitting an `ArrayEvent` (e.g. vdev attachment).
    pub(crate) fn notify_snapshot_changed(&self) {
        let mut ring = self
            .inner
            .transitions
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        ring.snapshot_broadcast_seq = ring.snapshot_broadcast_seq.wrapping_add(1);
        self.inner.transition_cv.notify_all();
    }

    /// Wake `ferraid-obs` promptly when an external observer RPC or shutdown
    /// arrives.
    pub fn wake_observers(&self) {
        let mut ring = self
            .inner
            .transitions
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        ring.observer_wake_seq = ring.observer_wake_seq.wrapping_add(1);
        self.inner.transition_cv.notify_all();
    }

    /// Mark the coordinator stopped and wake any waiting observers.
    pub(crate) fn mark_stopped(&self) {
        self.inner.alive.store(false, Ordering::Release);
        let mut ring = self
            .inner
            .transitions
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        ring.closed = true;
        self.inner.transition_cv.notify_all();
    }

    /// Drain all queued [`TransitionEvent`]s, returning
    /// `(events, snapshot_broadcast_requested, current_observer_wake_seq)`.
    pub fn drain_transitions(
        &self,
        seen_broadcast_seq: &mut u64,
    ) -> (Vec<TransitionEvent>, bool, u64) {
        let mut ring = self
            .inner
            .transitions
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let events: Vec<TransitionEvent> = ring.events.drain(..).collect();
        let broadcast = ring.snapshot_broadcast_seq != *seen_broadcast_seq;
        *seen_broadcast_seq = ring.snapshot_broadcast_seq;
        (events, broadcast, ring.observer_wake_seq)
    }

    /// Sleep up to `timeout` until a transition is queued, a snapshot
    /// broadcast is requested, `wake_observers()` fires, or the coordinator
    /// shuts down.
    pub fn wait_for_activity(
        &self,
        timeout: Duration,
        seen_broadcast_seq: u64,
        seen_wake_seq: u64,
    ) {
        let guard = self
            .inner
            .transitions
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if !guard.events.is_empty()
            || guard.snapshot_broadcast_seq != seen_broadcast_seq
            || guard.observer_wake_seq != seen_wake_seq
            || guard.closed
        {
            return;
        }
        let _ = self.inner.transition_cv.wait_timeout(guard, timeout);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ferraid_core::array::OpKind;

    fn dummy_snapshot(seqno: u64) -> CoreStateSnapshot {
        CoreStateSnapshot {
            snapshot_version: 1,
            boot_id: 7,
            started_at: Instant::now(),
            array_name: "tank".into(),
            array_guid: Guid([1u8; 32]),
            config_seqno: seqno,
            state: ArrayState::Healthy,
            stats: ArrayStats::default(),
            dirty_regions: 0,
            members: Vec::new(),
            disk_telemetry: Vec::new(),
            active_jobs: Vec::new(),
            last_rebuild: None,
            last_scrub: None,
            last_verify: None,
            last_recovery: None,
            last_idle_clear: None,
            granule_size: 4096,
            region_size: 65536,
            parity_cover: 65536,
            metadata_mode: MetadataMode::Gpt,
            metadata: MetadataStatus::default(),
            parity_scheme: ParityScheme::Native,
            read_only: false,
            intent_degraded: false,
            intent_degraded_members: Vec::new(),
            warnings: Vec::new(),
            config_redundancy_warning: None,
            vdevs: Vec::new(),
            user_recovery_unavailable: false,
        }
    }

    #[test]
    fn transition_ring_is_bounded_and_swaps_snapshots_atomically() {
        let peek = PeekHandle::new(dummy_snapshot(1));
        assert_eq!(peek.snapshot().config_seqno, 1);

        peek.publish_core_snapshot(dummy_snapshot(2));
        assert_eq!(peek.snapshot().config_seqno, 2);

        for i in 0..(TRANSITION_RING_CAP + 40) {
            peek.record_transition(
                Severity::Info,
                EventKind::ScrubRepaired { granule: i as u64 },
                false,
            );
        }
        let mut seen = 0;
        let (evs, broadcast, _) = peek.drain_transitions(&mut seen);
        assert!(!broadcast);
        assert_eq!(evs.len(), TRANSITION_RING_CAP);
        // Oldest 40 entries were evicted; newest 256 survive in FIFO order.
        assert_eq!(evs[0].kind, EventKind::ScrubRepaired { granule: 40 });
        assert_eq!(
            evs[TRANSITION_RING_CAP - 1].kind,
            EventKind::ScrubRepaired {
                granule: (TRANSITION_RING_CAP + 39) as u64
            }
        );

        peek.record_transition(
            Severity::Info,
            EventKind::JobFinished {
                op: OpKind::Scrub,
                error: None,
                aborted: false,
            },
            true,
        );
        let (evs2, broadcast2, _) = peek.drain_transitions(&mut seen);
        assert!(broadcast2);
        assert_eq!(evs2.len(), 1);
    }

    #[test]
    fn format_mirror_failures_joins_target_and_error_cleanly() {
        let failed = vec![
            (PathBuf::from("/mnt/usb"), "not found".to_string()),
            (PathBuf::from("/boot/ferraid/cfg.json"), "timed out".into()),
        ];
        assert_eq!(
            format_mirror_failures(&failed),
            "/mnt/usb: not found; /boot/ferraid/cfg.json: timed out"
        );
    }

    #[test]
    fn transition_tracker_detects_state_intent_and_mirror_edges() {
        let peek = PeekHandle::new(dummy_snapshot(1));
        let tracker = TransitionTracker::new(ArrayState::Recovering, 0, 2, 0);

        assert_eq!(tracker.next_snapshot_version(), 1);
        assert_eq!(tracker.next_snapshot_version(), 2);
        assert!(!tracker.failed_count_changed(0));
        assert!(tracker.failed_count_changed(1));
        tracker.record_failed_count(1);
        assert!(!tracker.failed_count_changed(1));

        // State edge: Recovering -> Healthy -> Degraded (repeated Healthy is a no-op).
        assert!(tracker.check_array_state(
            false,
            [DiskHealth::Healthy, DiskHealth::Healthy],
            &peek
        ));
        assert!(!tracker.check_array_state(
            false,
            [DiskHealth::Healthy, DiskHealth::Healthy],
            &peek
        ));
        assert!(tracker.check_array_state(false, [DiskHealth::Failed, DiskHealth::Healthy], &peek));

        // Intent degraded edge: emits once on false -> true transition.
        let names = vec!["p0".to_string(), "p1".to_string()];
        assert!(tracker.check_intent_degraded(&names, |j| j == 1, &peek));
        assert!(!tracker.check_intent_degraded(&names, |j| j == 1, &peek));
        assert!(!tracker.intent_degraded_count_changed(1));
        assert!(tracker.intent_degraded_count_changed(2));

        // Mirror failures: emits on new non-empty set, ignores repeats, quiet on clear.
        let fail1 = vec![(PathBuf::from("/mnt/usb"), "eio".into())];
        tracker.check_mirror_degraded(fail1.clone(), &peek);
        tracker.check_mirror_degraded(fail1, &peek);
        tracker.check_mirror_degraded(Vec::new(), &peek);

        let mut seen = 0;
        let (evs, broadcast, _) = peek.drain_transitions(&mut seen);
        assert!(broadcast);
        assert_eq!(evs.len(), 4);
        assert_eq!(
            evs[0].kind,
            EventKind::StateChanged {
                from: ArrayState::Recovering,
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
}
