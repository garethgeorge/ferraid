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
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use ferraid_core::array::{ArrayStats, DiskHealth};
use ferraid_core::disk_ref::DiskRef;
use ferraid_core::meta::{MemberRole, MemberState};
use ferraid_proto::status::{
    ArrayEvent, ArrayState, ArrayStatus, EventKind, FailureReason, MemberStatus, MetadataStatus,
    PoolWarning, Severity,
};

use super::CoordState;
use super::mailbox::AttachedVdevBinding;
use crate::io::metered_dev::AtomicDiskTelemetry;

/// Maximum retained events in the bounded coordinator event ring.
pub const EVENT_RING_CAP: usize = 256;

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
            status: ArrayStatus {
                array_name: meta.array_name.clone(),
                array_guid: meta.array_guid,
                config_seqno,
                state: ArrayState::Recovering,
                stats,
                dirty_regions: 0,
                members: Vec::new(),
                ops: Vec::new(),
                recent_jobs: Vec::new(),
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
            },
            disk_telemetry: Vec::new(),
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

/// Edge-triggered diff state for coordinator transitions and monotonic
/// [`CoreSnapshot`] versioning.
pub(crate) struct TransitionTracker {
    last_array_state: Cell<ArrayState>,
    last_failed_count: Cell<usize>,
    last_reconciled_failed: Cell<usize>,
    pending_failure_persist: Cell<bool>,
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
            last_reconciled_failed: Cell::new(0),
            pending_failure_persist: Cell::new(false),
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

    pub(crate) fn needs_failure_reconcile(&self, current_failed: usize) -> bool {
        self.pending_failure_persist.get() || current_failed != self.last_reconciled_failed.get()
    }

    pub(crate) fn record_reconciled_failed_count(&self, failed_count: usize) {
        self.last_reconciled_failed.set(failed_count);
    }

    pub(crate) fn set_pending_failure_persist(&self, pending: bool) {
        self.pending_failure_persist.set(pending);
    }

    pub(crate) fn intent_degraded_count_changed(&self, current_degraded: usize) -> bool {
        current_degraded != self.last_intent_degraded_count.get()
    }

    /// Re-evaluate `ArrayState`, update tracked state, and emit
    /// `EventKind::StateChanged` into `peek` when a transition occurred.
    pub(crate) fn sync_array_state(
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
                peek.emit_event(
                    Severity::Error,
                    EventKind::IntentDegraded {
                        disk: name.clone(),
                        detail:
                            "external intent log IO error; crash recovery will require full resync"
                                .into(),
                    },
                );
            }
            prev[j] = now_deg;
        }
        self.last_intent_degraded_count
            .set(prev.iter().filter(|&&b| b).count());
        changed
    }

    /// Update tracked config-mirror failures and emit `ConfigMirrorDegraded`
    /// into `peek` when the non-empty failure set changes.
    pub(crate) fn sync_mirror_degraded(&self, failed: Vec<(PathBuf, String)>, peek: &PeekHandle) {
        let mut prev = self.last_mirror_failures.borrow_mut();
        if failed != *prev {
            if !failed.is_empty() {
                let detail = format_mirror_failures(&failed);
                peek.emit_event(Severity::Warn, EventKind::ConfigMirrorDegraded { detail });
            }
            *prev = failed;
        }
    }
}

impl CoordState {
    /// Re-evaluate `ArrayState` and emit `EventKind::StateChanged` on changes.
    pub(super) fn sync_array_state(&self) {
        let health = self.core.health();
        self.transitions.sync_array_state(
            self.jobs.recovery.running(),
            health.into_iter().map(|(_, h)| h),
            &self.peek,
        );
    }

    /// Update tracked external-intent degradation and emit `IntentDegraded`
    /// for newly degraded parity disks.
    pub(super) fn sync_intent_degraded(&self) {
        let (doc, _) = self.config.current();
        let parity_names: Vec<String> = doc
            .members_of(MemberRole::Parity)
            .map(|m| m.name.clone())
            .collect();
        self.transitions.sync_intent_degraded(
            &parity_names,
            |j| self.core.parity_intent_degraded(j),
            &self.peek,
        );
    }

    /// Update tracked secondary config mirror failures and emit
    /// `ConfigMirrorDegraded` when the failure set changes.
    pub(super) fn sync_mirror_degraded(&self) {
        let report = self.config.last_mirror_report();
        self.transitions
            .sync_mirror_degraded(report.failed, &self.peek);
    }

    /// Construct a side-effect-free [`CoreSnapshot`] for `version`.
    fn build_snapshot(&self, version: u64) -> CoreSnapshot {
        let (doc, seqno) = self.config.current();
        let health = self.core.health();
        let disk_metrics = self.core.disk_metrics();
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
                DiskRef::Data(i) => self
                    .boot
                    .vdevs
                    .get(i as usize)
                    .map(|v| v.size_bytes)
                    .unwrap_or(0),
                DiskRef::Parity(_) => self.boot.parity_cover,
            };
            let failure_reason = if matches!(h, DiskHealth::Failed | DiskHealth::Absent)
                || m.state == MemberState::Failed
            {
                m.failure_reason.or(Some(match h {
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

        let ops = self.jobs.collect_active_progress();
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
        let metadata = self.config.metadata_status();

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
        let mirror_report = self.config.last_mirror_report();
        if !mirror_report.failed.is_empty() {
            warnings.push(PoolWarning::ConfigMirrorDegraded {
                detail: format_mirror_failures(&mirror_report.failed),
            });
        }
        if self.user_recovery_unavailable.get() {
            warnings.push(PoolWarning::UserRecoveryUnavailable);
        }

        CoreSnapshot {
            snapshot_version: version,
            boot_id: self.boot.boot_id,
            started_at: self.boot.started_at,
            status: ArrayStatus {
                array_name: doc.array_name.clone(),
                array_guid: doc.array_guid,
                config_seqno: seqno,
                state,
                stats: self.core.stats(),
                dirty_regions: self.core.dirty_region_union().count_ones(),
                members,
                ops,
                recent_jobs: self.jobs.history_snapshot(),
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
            },
            disk_telemetry,
            vdevs: self.attached_vdevs.borrow().clone(),
            user_recovery_unavailable: self.user_recovery_unavailable.get(),
        }
    }

    /// Record the latest failed-disk count and publish a fresh [`CoreSnapshot`]
    /// to [`PeekHandle`].
    pub(super) fn publish_snapshot(&self) {
        self.transitions
            .record_failed_count(self.core.failed_disk_count());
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
    use ferraid_core::meta::{Guid, MetadataMode, ParityScheme};

    fn dummy_snapshot(seqno: u64) -> CoreSnapshot {
        CoreSnapshot {
            snapshot_version: 1,
            boot_id: 7,
            started_at: Instant::now(),
            status: ArrayStatus {
                array_name: "tank".into(),
                array_guid: Guid([1u8; 32]),
                config_seqno: seqno,
                state: ArrayState::Healthy,
                stats: ArrayStats::default(),
                dirty_regions: 0,
                members: Vec::new(),
                ops: Vec::new(),
                recent_jobs: Vec::new(),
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
            },
            disk_telemetry: Vec::new(),
            vdevs: Vec::new(),
            user_recovery_unavailable: false,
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
                seqno: 40,
            }
        );
        assert_eq!(
            evs[EVENT_RING_CAP - 1].kind,
            EventKind::FailurePersisted {
                disk: format!("d{}", EVENT_RING_CAP + 39),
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

        // Failure reconcile gate: healthy (0) skips; failure or pending retry triggers.
        assert!(!tracker.needs_failure_reconcile(0));
        assert!(tracker.needs_failure_reconcile(1));
        tracker.record_reconciled_failed_count(1);
        assert!(!tracker.needs_failure_reconcile(1));
        tracker.set_pending_failure_persist(true);
        assert!(tracker.needs_failure_reconcile(1));
        tracker.set_pending_failure_persist(false);
        assert!(!tracker.needs_failure_reconcile(1));

        // State edge: Recovering -> Healthy -> Degraded (repeated Healthy is a no-op).
        assert!(tracker.sync_array_state(false, [DiskHealth::Healthy, DiskHealth::Healthy], &peek));
        assert!(!tracker.sync_array_state(
            false,
            [DiskHealth::Healthy, DiskHealth::Healthy],
            &peek
        ));
        assert!(tracker.sync_array_state(false, [DiskHealth::Failed, DiskHealth::Healthy], &peek));

        // Intent degraded edge: emits once on false -> true transition.
        let names = vec!["p0".to_string(), "p1".to_string()];
        assert!(tracker.sync_intent_degraded(&names, |j| j == 1, &peek));
        assert!(!tracker.sync_intent_degraded(&names, |j| j == 1, &peek));
        assert!(!tracker.intent_degraded_count_changed(1));
        assert!(tracker.intent_degraded_count_changed(2));

        // Mirror failures: emits on new non-empty set, ignores repeats, quiet on clear.
        let fail1 = vec![(PathBuf::from("/mnt/usb"), "eio".into())];
        tracker.sync_mirror_degraded(fail1.clone(), &peek);
        tracker.sync_mirror_degraded(fail1, &peek);
        tracker.sync_mirror_degraded(Vec::new(), &peek);

        let (evs, latest, missed) = peek.events(None, None);
        assert_eq!(missed, 0);
        assert_eq!(latest, 4);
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
