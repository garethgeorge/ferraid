//! The array-wide status envelope: ONE serde value-type document
//! ([`ArrayStatus`]) shared verbatim by the coordinator (which builds it
//! inline in its `Status` handler), the RPC wire ([`StatusInfo`] wraps it,
//! adding process/OS telemetry facts), and the CLI / WebUI. There is no
//! daemon-internal snapshot type and no wire mirror to hand-copy fields
//! between.
//!
//! Per-operation metrics stay owned where they are produced: the core's
//! report structs ([`RebuildReport`], [`RecoveryReport`], [`ScrubReport`],
//! [`VerifyReport`]) are embedded whole in the `*Summary` and
//! [`LiveJobSnapshot`] types here — the daemon adds only the facts the core
//! cannot know (wall-clock `duration_ms` / `elapsed_ms`, sliding-window rate,
//! pause/cancel flags, orchestration `error`, and for rebuild the config-side
//! member identity).
//!
//! Strictly pure (zero wall clock, zero `std::fs`, zero `spawn`, zero
//! `dyn Trait`).

use serde::{Deserialize, Serialize};

pub use crate::telemetry::{
    ArrayLiveTotals, DiskLiveRates, DiskOsSnapshot, LatencyHist, WindowedRate,
};
use ferraid_core::array::status::{OpKind, Progress};
use ferraid_core::array::{
    ArrayStats, DiskHealth, RebuildReport, RecoveryReport, ScrubReport, VerifyReport,
};
use ferraid_core::disk::DiskMetrics;
use ferraid_core::disk_ref::DiskRef;
use ferraid_core::meta::{Guid, MemberRole, MemberState, MetadataMode, ParityScheme};

/// Array-level health, derived from member health + the recovery gate.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ArrayState {
    Healthy,
    Degraded,
    Rebuilding,
    Recovering,
}

impl ArrayState {
    /// Human-readable lowercase name (`"healthy"` / `"degraded"` / ...).
    pub fn name(&self) -> &'static str {
        match self {
            ArrayState::Healthy => "healthy",
            ArrayState::Degraded => "degraded",
            ArrayState::Rebuilding => "rebuilding",
            ArrayState::Recovering => "recovering",
        }
    }

    /// The ONE derivation of the array-level word: recovering wins (nothing
    /// else runs until the boot recovery finishes), then any failed member
    /// reads degraded, then any rebuilding member, else healthy.
    pub fn derive(recovering: bool, member_health: impl IntoIterator<Item = DiskHealth>) -> Self {
        if recovering {
            return ArrayState::Recovering;
        }
        let mut state = ArrayState::Healthy;
        for h in member_health {
            match h {
                DiskHealth::Failed | DiskHealth::Absent => return ArrayState::Degraded,
                DiskHealth::Rebuilding => state = ArrayState::Rebuilding,
                DiskHealth::Healthy => {}
            }
        }
        state
    }
}

/// One active kernel mount matching a vdev's `(major, minor)` `st_rdev`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VdevMount {
    pub mountpoint: String,
    pub fstype: String,
    pub read_only: bool,
    pub source: String,
}

/// One published data vdev as reported in [`StatusInfo`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VdevStatus {
    /// Logical member name from the config.
    pub name: String,
    /// Kernel ublk device id (`/dev/ublkb<dev_id>`).
    pub dev_id: i32,
    /// Exposed block-device path (e.g. `/dev/ublkb0`).
    pub bdev_path: String,
    /// Stable `/dev/disk/by-ferraid/<pool>/<member>` symlink path when present.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub symlink_path: Option<String>,
    /// Device size in bytes.
    pub size_bytes: u64,
    /// Active kernel mounts matched by `(major, minor)` `st_rdev`.
    #[serde(default)]
    pub mounts: Vec<VdevMount>,
    /// Cumulative end-to-end guest request latency histogram.
    #[serde(default)]
    pub guest_lat: LatencyHist,
    /// Rolling 1 s guest IOPS, throughput, and p50/p99 latency.
    #[serde(default)]
    pub guest_rates: DiskLiveRates,
}

/// Structured pool metadata persistence status surfaced in [`ArrayStatus`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "mode", rename_all = "snake_case")]
pub enum MetadataStatus {
    /// Symmetric 2-partition GPT on every member disk (16 MiB Partition 2
    /// carrying Anchor + 2PC ConfigMirror, plus parity IntentLog unless
    /// overridden via `intent_dir`) paired with local host config store.
    Gpt {
        copies: usize,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        intent_dir: Option<String>,
    },
    /// Zero-touch external metadata under `/var/lib/ferraid/pools/<guid>/`.
    External {
        meta_dir: String,
        config_copies: usize,
        backup_paths: Vec<String>,
    },
}

impl Default for MetadataStatus {
    fn default() -> Self {
        Self::Gpt {
            copies: 0,
            intent_dir: None,
        }
    }
}

/// Structured operational warnings surfaced in [`ArrayStatus::warnings`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "warning", rename_all = "snake_case")]
pub enum PoolWarning {
    /// Emitted when `External` mode with `P >= 2` (or 0 backup mirrors) has only
    /// 1 `config.json` copy.
    SingleConfigCopy { parity_count: usize },
    /// External intent log hit EIO; crash recovery will require full resync.
    IntentDegraded { disk: String, detail: String },
    /// One or more secondary `--config-backup` mirror targets failed on the
    /// most recent config commit.
    ConfigMirrorDegraded { detail: String },
    /// Imported nonraid pool has not completed read-only parity verification.
    UnverifiedNonraidPool,
    /// Kernel lacks `UBLK_F_USER_RECOVERY`; crashes will drop mounted vdevs.
    UserRecoveryUnavailable,
}

/// Event severity level for [`ArrayEvent`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Severity {
    Info,
    Warn,
    Error,
}

/// Why a member disk is currently failed or absent.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FailureReason {
    IoError,
    AdminFail,
    AbsentOnBoot,
    ConfigFailed,
}

/// Structured event payload stored in the coordinator's bounded ring buffer
/// (`CAP = 256`) and fanned out over `Subscribe` streams.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum EventKind {
    StateChanged {
        from: ArrayState,
        to: ArrayState,
    },
    DiskFailed {
        disk: String,
        reason: FailureReason,
        error: Option<String>,
    },
    FailurePersisted {
        disk: String,
        seqno: u64,
    },
    JobStarted {
        op: OpKind,
    },
    JobPaused {
        op: OpKind,
    },
    JobResumed {
        op: OpKind,
    },
    JobFinished {
        op: OpKind,
        error: Option<String>,
        aborted: bool,
    },
    ScrubRepaired {
        granule: u64,
    },
    VerifyMismatch {
        granule: u64,
    },
    IdleClearFailed {
        error: String,
    },
    IntentDegraded {
        disk: String,
        detail: String,
    },
    ConfigMirrorDegraded {
        detail: String,
    },
    MountChanged {
        vdev: String,
        mounts: Vec<VdevMount>,
    },
    WorkerRecovered {
        reattached_vdevs: usize,
    },
}

/// One timestamped event entry from the pool worker's bounded event ring.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ArrayEvent {
    pub seq: u64,
    pub boot_id: u64,
    pub timestamp_unix_ms: u64,
    pub uptime_ms: u64,
    pub severity: Severity,
    pub kind: EventKind,
}

/// One member of the array as status reports it: the committed config
/// identity joined with the core's live health and the per-disk metrics the
/// disk itself accumulated.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MemberStatus {
    pub name: String,
    pub guid: Guid,
    pub role: MemberRole,
    /// Durable config state (`ok`/`failed`), distinct from the RAM `health`.
    pub state: MemberState,
    /// The member's array-wide position (role-local index).
    pub dref: DiskRef,
    /// Device path the member was opened from (empty when unknown — e.g. a
    /// missing failed disk served by a stand-in).
    pub dev_path: String,
    /// Live RAM health.
    pub health: DiskHealth,
    /// Usable bytes this member serves (data: the vdev size; parity: the
    /// parity cover). 0 when unknown (e.g. a missing disk's stand-in).
    pub size_bytes: u64,
    /// This disk's own activity/error counters.
    pub metrics: DiskMetrics,
    /// Fixed sparse slot index (`NonraidPq`: `0`=P, `1..=28`=Data, `29`=Q;
    /// `None` for `Native`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub slot: Option<u32>,
    /// Payload start offset in bytes on the backing device.
    #[serde(default)]
    pub io_offset: u64,
    /// Why this member is failed/absent, when applicable.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub failure_reason: Option<FailureReason>,
}

/// Live typed snapshot of an in-flight background job, carrying the full core
/// report struct so consumers see live repairs, mismatches, read errors, and
/// unrecoverable granules without extra RPCs.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum LiveJobSnapshot {
    Recovery(RecoveryReport),
    Rebuild(RebuildReport),
    Scrub(ScrubReport),
    Verify(VerifyReport),
}

impl LiveJobSnapshot {
    /// Which background operation this snapshot describes.
    pub fn kind(&self) -> OpKind {
        match self {
            LiveJobSnapshot::Recovery(_) => OpKind::Recovery,
            LiveJobSnapshot::Rebuild(_) => OpKind::Rebuild,
            LiveJobSnapshot::Scrub(_) => OpKind::Scrub,
            LiveJobSnapshot::Verify(_) => OpKind::Verify,
        }
    }

    /// Typed progress cursor/total of this job.
    pub fn progress(&self) -> Progress {
        match self {
            LiveJobSnapshot::Recovery(r) => r.progress,
            LiveJobSnapshot::Rebuild(r) => r.progress,
            LiveJobSnapshot::Scrub(r) => r.progress,
            LiveJobSnapshot::Verify(r) => r.progress,
        }
    }

    /// Live parity repair count (scrub only).
    pub fn repaired_parity(&self) -> Option<u64> {
        match self {
            LiveJobSnapshot::Scrub(r) => Some(r.repaired_parity),
            _ => None,
        }
    }

    /// Live survivor read-error count (rebuild only).
    pub fn read_errors(&self) -> Option<u64> {
        match self {
            LiveJobSnapshot::Rebuild(r) => Some(r.read_errors),
            _ => None,
        }
    }

    /// Live mismatched granule count (verify only).
    pub fn mismatched_granules(&self) -> Option<u64> {
        match self {
            LiveJobSnapshot::Verify(r) => Some(r.mismatched_granules),
            _ => None,
        }
    }

    /// Live unrecoverable granule count (recovery only).
    pub fn unrecoverable_granules(&self) -> Option<u64> {
        match self {
            LiveJobSnapshot::Recovery(r) => Some(r.unrecoverable_granules),
            _ => None,
        }
    }
}

/// One in-flight background operation: its full [`LiveJobSnapshot`], daemon
/// wall-clock `elapsed_ms`, worker-computed 8-sample [`WindowedRate`], and
/// cooperative control state (`paused`, `cancellable`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OpProgress {
    pub snapshot: LiveJobSnapshot,
    pub elapsed_ms: u64,
    #[serde(default)]
    pub rate: WindowedRate,
    #[serde(default)]
    pub paused: bool,
    #[serde(default)]
    pub cancellable: bool,
}

impl OpProgress {
    /// Which background operation this progress entry belongs to.
    pub fn kind(&self) -> OpKind {
        self.snapshot.kind()
    }

    /// Typed progress cursor/total of this job.
    pub fn progress(&self) -> Progress {
        self.snapshot.progress()
    }

    /// Live parity repair count (scrub only).
    pub fn repaired_parity(&self) -> Option<u64> {
        self.snapshot.repaired_parity()
    }

    /// Live survivor read-error count (rebuild only).
    pub fn read_errors(&self) -> Option<u64> {
        self.snapshot.read_errors()
    }

    /// Live mismatched granule count (verify only).
    pub fn mismatched_granules(&self) -> Option<u64> {
        self.snapshot.mismatched_granules()
    }

    /// Live unrecoverable granule count (recovery only).
    pub fn unrecoverable_granules(&self) -> Option<u64> {
        self.snapshot.unrecoverable_granules()
    }
}

/// Outcome of the most recently completed rebuild (from a replace or
/// reattach). The daemon records it BEFORE clearing the in-flight progress,
/// so a poller that sees the rebuild op go absent can read this as that
/// rebuild's outcome.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RebuildSummary {
    /// The member spec the rebuild targeted (as given to replace/reattach).
    pub disk: String,
    /// Device path the member was rebuilt onto.
    pub dev_path: String,
    /// The core's own report: progress high-water mark (== total on
    /// success) and the errors observed over the rebuild's lifetime.
    pub report: RebuildReport,
    /// Wall-clock duration of the whole replace (prep + rebuild + the
    /// completing config commit), in milliseconds.
    pub duration_ms: u64,
    /// `None`: the rebuild completed and the member swap committed.
    /// `Some(msg)`: the rebuild failed/cancelled; re-run replace with a fresh device.
    pub error: Option<String>,
}

impl RebuildSummary {
    /// Bytes reconstructed onto the new device.
    pub fn bytes_rebuilt(&self, granule_size: u64) -> u64 {
        self.report.progress.cursor.saturating_mul(granule_size)
    }
}

/// Outcome of the most recently completed scrub; carries the error (and the
/// progress high-water mark) if it failed.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScrubSummary {
    /// The core's own report: totals, clean/repaired counts, and WHERE the
    /// repairs happened (bounded sample of granule indices).
    pub report: ScrubReport,
    /// Wall-clock duration, in milliseconds.
    pub duration_ms: u64,
    /// `None`: the sweep completed (or was cleanly cancelled with `report.aborted == true`).
    /// `Some(msg)`: it failed (typically a member failure; rebuild first).
    pub error: Option<String>,
}

/// Outcome of the most recently completed read-only parity verification sweep.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VerifySummary {
    /// The core's own read-only verify report.
    pub report: VerifyReport,
    /// Wall-clock duration, in milliseconds.
    pub duration_ms: u64,
    /// `None`: the verification sweep completed (or was cancelled with `report.aborted == true`).
    /// `Some(msg)`: the sweep failed.
    pub error: Option<String>,
}

/// Outcome of the boot-time crash recovery (or initial/post-grow parity
/// resync) this daemon most recently completed. Absent while recovery is
/// still running (its progress is in `ops`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RecoverySummary {
    /// The core's own report (regions recomputed, granules rewritten,
    /// whether the previous shutdown was clean).
    pub report: RecoveryReport,
    /// Wall-clock duration, in milliseconds.
    pub duration_ms: u64,
    /// `None`: recovery completed (the daemon only serves IO after that).
    pub error: Option<String>,
}

/// Outcome of the most recent dwell-based idle intent clearing pass.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct IdleClearSummary {
    /// Regions durably cleared by this pass.
    pub cleared_regions: u64,
    /// Wall-clock duration, in milliseconds.
    pub duration_ms: u64,
    /// A failed pass is retried on a later tick; the error is surfaced here
    /// instead of vanishing into the daemon log.
    pub error: Option<String>,
}

/// The array-wide status document. Built inline by the coordinator's
/// `Status` handler (pure — no IO, no awaits), carried over RPC inside
/// [`StatusInfo`], rendered by the CLI and WebUI.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ArrayStatus {
    pub array_name: String,
    pub array_guid: Guid,
    /// Committed config seqno.
    pub config_seqno: u64,
    pub state: ArrayState,
    /// Array-level activity totals (sums of every member's own metrics).
    pub stats: ArrayStats,
    /// Write-intent regions currently dirty (union across parity members).
    pub dirty_regions: u64,
    /// Members of the committed config document (canonical order), joined
    /// with live health and per-disk metrics.
    pub members: Vec<MemberStatus>,
    /// Every in-flight background operation (recovery/rebuild/scrub/verify)
    /// with its live snapshot and windowed rate; empty when the array is idle.
    pub ops: Vec<OpProgress>,
    pub last_rebuild: Option<RebuildSummary>,
    pub last_scrub: Option<ScrubSummary>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_verify: Option<VerifySummary>,
    pub last_recovery: Option<RecoverySummary>,
    pub last_idle_clear: Option<IdleClearSummary>,
    /// Stripe-lock / background-step granule size in bytes (the unit of
    /// granule-typed cursors and `reconstructed_granules`).
    pub granule_size: u64,
    /// Write-intent dirty-region size in bytes (the unit of `dirty_regions`
    /// and region-typed cursors).
    pub region_size: u64,
    /// Bytes of each parity disk covering data (the parity extent).
    pub parity_cover: u64,
    /// Pool metadata persistence mode (`gpt`, `external`).
    #[serde(default)]
    pub metadata_mode: MetadataMode,
    /// Structured metadata persistence details (`copies`/`intent_dir`/`meta_dir`).
    #[serde(default)]
    pub metadata: MetadataStatus,
    /// Positional parity coding scheme (`native`, `nonraid_pq`).
    #[serde(default)]
    pub parity_scheme: ParityScheme,
    /// True when the array is mounted/served strictly read-only.
    #[serde(default)]
    pub read_only: bool,
    /// True when at least one parity member's external intent log latched degraded.
    #[serde(default)]
    pub intent_degraded: bool,
    /// Parity member names whose external intent log latched `intent_degraded`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub intent_degraded_members: Vec<String>,
    /// Active structured pool warnings.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub warnings: Vec<PoolWarning>,
    /// Non-fatal config redundancy warning string (e.g. `SingleConfigCopy`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub config_redundancy_warning: Option<String>,
}

impl ArrayStatus {
    /// The in-flight operation of `kind`, if one is running.
    pub fn op(&self, kind: OpKind) -> Option<&OpProgress> {
        self.ops.iter().find(|o| o.kind() == kind)
    }
}

/// Complete daemon/pool status snapshot returned by `RpcRequest::Status` and
/// `StreamFrame::Snapshot`: embeds [`ArrayStatus`] verbatim plus worker
/// process identity, aggregate live rates, per-member OS latency snapshots,
/// published vdev status + mounts, and the most recent events.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StatusInfo {
    /// Daemon binary version.
    pub version: String,
    /// Worker process OS PID.
    #[serde(default)]
    pub pid: u32,
    /// Unique per-boot identifier (matches `meta.json` and `ArrayEvent.boot_id`).
    #[serde(default)]
    pub boot_id: u64,
    /// Seconds since this worker started.
    pub uptime_secs: u64,
    /// The array-wide status document.
    pub status: ArrayStatus,
    /// Aggregate live guest vs. physical IOPS, bandwidth, intent IO, write-amp,
    /// and p50/p99 latency over the most recent tick interval.
    #[serde(default)]
    pub array_totals: ArrayLiveTotals,
    /// Per-member OS-layer telemetry (cumulative `IoClass` histograms, rolling
    /// rates, last error age), parallel to `status.members`.
    #[serde(default)]
    pub disk_os: Vec<DiskOsSnapshot>,
    /// Published data vdevs (empty until recovery completes and ublk devices
    /// exist), with live `st_rdev`-matched mount tables and guest latency.
    pub vdevs: Vec<VdevStatus>,
    /// Up to the 10 most recent [`ArrayEvent`]s for zero-round-trip rendering.
    #[serde(default)]
    pub recent_events: Vec<ArrayEvent>,
}

#[cfg(test)]
mod tests {
    use super::*;
    use ferraid_core::array::status::OpUnit;

    #[test]
    fn array_status_additive_fields_deserialize_with_defaults() {
        // Legacy JSON omitting the v2 additive fields must deserialize cleanly.
        let legacy = serde_json::json!({
            "array_name": "tank",
            "array_guid": Guid([0x11; 32]).to_hex(),
            "config_seqno": 3,
            "state": "healthy",
            "stats": ArrayStats::default(),
            "dirty_regions": 0,
            "members": [],
            "ops": [],
            "last_rebuild": null,
            "last_scrub": null,
            "last_recovery": null,
            "last_idle_clear": null,
            "granule_size": 4096,
            "region_size": 16384,
            "parity_cover": 65536
        });
        let st: ArrayStatus = serde_json::from_value(legacy).unwrap();
        assert_eq!(st.metadata_mode, MetadataMode::Gpt);
        assert_eq!(
            st.metadata,
            MetadataStatus::Gpt {
                copies: 0,
                intent_dir: None
            }
        );
        assert_eq!(st.parity_scheme, ParityScheme::Native);
        assert!(!st.read_only);
        assert!(!st.intent_degraded);
        assert!(st.intent_degraded_members.is_empty());
        assert!(st.warnings.is_empty());
        assert_eq!(st.config_redundancy_warning, None);
        assert_eq!(st.last_verify, None);

        // Empty optional vectors/options are skipped on serialization.
        let serialized = serde_json::to_value(&st).unwrap();
        assert!(serialized.get("intent_degraded_members").is_none());
        assert!(serialized.get("warnings").is_none());
        assert!(serialized.get("config_redundancy_warning").is_none());
        assert!(serialized.get("last_verify").is_none());
    }

    #[test]
    fn op_progress_helpers_and_roundtrip() {
        let op = OpProgress {
            snapshot: LiveJobSnapshot::Verify(VerifyReport {
                progress: Progress {
                    kind: OpKind::Verify,
                    unit: OpUnit::Granules,
                    cursor: 12,
                    total: 100,
                    done: false,
                },
                clean_granules: 10,
                mismatched_granules: 2,
                mismatches: Default::default(),
                aborted: false,
            }),
            elapsed_ms: 4200,
            rate: WindowedRate {
                bytes_per_sec: 1_000_000,
                eta_ms: Some(9000),
            },
            paused: true,
            cancellable: true,
        };
        assert_eq!(op.kind(), OpKind::Verify);
        assert_eq!(op.progress().cursor, 12);
        assert_eq!(op.mismatched_granules(), Some(2));
        assert_eq!(op.repaired_parity(), None);
        assert_eq!(op.read_errors(), None);

        let json = serde_json::to_string(&op).unwrap();
        let back: OpProgress = serde_json::from_str(&json).unwrap();
        assert_eq!(back, op);
    }

    #[test]
    fn event_and_warning_roundtrip() {
        let ev = ArrayEvent {
            seq: 7,
            boot_id: 1734087325001,
            timestamp_unix_ms: 1734087326000,
            uptime_ms: 999,
            severity: Severity::Warn,
            kind: EventKind::MountChanged {
                vdev: "d0".into(),
                mounts: vec![VdevMount {
                    mountpoint: "/mnt/my disk".into(),
                    fstype: "xfs".into(),
                    read_only: false,
                    source: "/dev/disk/by-ferraid/tank/d0".into(),
                }],
            },
        };
        let raw = serde_json::to_string(&ev).unwrap();
        assert_eq!(serde_json::from_str::<ArrayEvent>(&raw).unwrap(), ev);

        let warns = vec![
            PoolWarning::SingleConfigCopy { parity_count: 2 },
            PoolWarning::IntentDegraded {
                disk: "p0".into(),
                detail: "EIO".into(),
            },
            PoolWarning::ConfigMirrorDegraded {
                detail: "/mnt/usb/config.json: timed out".into(),
            },
            PoolWarning::UnverifiedNonraidPool,
            PoolWarning::UserRecoveryUnavailable,
        ];
        let wraw = serde_json::to_string(&warns).unwrap();
        assert_eq!(
            serde_json::from_str::<Vec<PoolWarning>>(&wraw).unwrap(),
            warns
        );
    }
}
