//! The array-wide status envelope: ONE serde value-type document
//! ([`ArrayStatus`]) shared verbatim by the coordinator (which builds it
//! inline in its `Status` handler), the RPC wire ([`StatusInfo`] wraps it,
//! adding process/OS telemetry facts), and the CLI / WebUI. There is no
//! daemon-internal snapshot type and no wire mirror to hand-copy fields
//! between.
//!
//! Per-operation metrics stay owned where they are produced: the core's
//! report structs ([`RebuildReport`], [`RecoveryReport`], [`ScrubReport`],
//! [`VerifyReport`]) are embedded whole in [`JobOutcome`] and
//! [`LiveJobSnapshot`] here — the daemon adds only the facts the core
//! cannot know (wall-clock `duration_ms` / `elapsed_ms` / `finished_at_unix_ms`,
//! sliding-window rate, pause/cancel flags, orchestration `error`, and for
//! rebuild the config-side member identity).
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
    /// Cumulative end-to-end guest read latency histogram.
    #[serde(default)]
    pub guest_read_lat: LatencyHist,
    /// Cumulative end-to-end guest write latency histogram.
    #[serde(default)]
    pub guest_write_lat: LatencyHist,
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

/// Lifecycle phases emitted during mount-aware phased `Stop`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StopPhaseKind {
    DrainingUblk,
    SettlingParity,
    SyncingMetadata,
    RemovingLinks,
    Complete,
}

/// Structured event payload stored in the coordinator's bounded ring buffer
/// (`CAP = 256`).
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
    WorkerRecovered {
        reattached_vdevs: usize,
    },
    StopPhase {
        phase: StopPhaseKind,
        detail: String,
    },
    StopFailed {
        error: String,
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

/// Typed payload of a completed background operation, embedding the core's
/// report struct verbatim.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum JobOutcome {
    Rebuild {
        disk: String,
        dev_path: String,
        report: RebuildReport,
    },
    Scrub {
        report: ScrubReport,
    },
    Verify {
        report: VerifyReport,
    },
    Recovery {
        report: RecoveryReport,
    },
    IdleClear {
        cleared_regions: u64,
    },
}

/// Outcome of one completed background operation recorded in
/// [`ArrayStatus::recent_jobs`]. The coordinator records this BEFORE clearing
/// the job's in-flight progress so a poller observing the op leave
/// [`ArrayStatus::ops`] always sees its outcome.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CompletedJob {
    pub outcome: JobOutcome,
    pub duration_ms: u64,
    #[serde(default)]
    pub finished_at_unix_ms: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

impl CompletedJob {
    /// Which background operation this completed job represents.
    pub fn kind(&self) -> OpKind {
        match &self.outcome {
            JobOutcome::Rebuild { .. } => OpKind::Rebuild,
            JobOutcome::Scrub { .. } => OpKind::Scrub,
            JobOutcome::Verify { .. } => OpKind::Verify,
            JobOutcome::Recovery { .. } => OpKind::Recovery,
            JobOutcome::IdleClear { .. } => OpKind::IdleClear,
        }
    }

    /// True if the job was cooperatively cancelled or interrupted before completion.
    pub fn is_aborted(&self) -> bool {
        match &self.outcome {
            JobOutcome::Scrub { report } => report.aborted,
            JobOutcome::Verify { report } => report.aborted,
            JobOutcome::Rebuild { report, .. } => {
                !report.progress.done
                    && self
                        .error
                        .as_deref()
                        .is_some_and(|e| e.contains("cancelled") || e.contains("interrupted"))
            }
            JobOutcome::Recovery { .. } | JobOutcome::IdleClear { .. } => false,
        }
    }

    /// True if this completed job warrants operator attention (exit code 2):
    /// recorded error, verify mismatches, or unrecoverable recovery granules.
    pub fn is_attention_worthy(&self) -> bool {
        self.error.is_some()
            || match &self.outcome {
                JobOutcome::Verify { report } => report.mismatched_granules > 0,
                JobOutcome::Recovery { report } => report.unrecoverable_granules > 0,
                _ => false,
            }
    }

    /// Bytes reconstructed onto the target device (`Rebuild` only).
    pub fn bytes_rebuilt(&self, granule_size: u64) -> Option<u64> {
        match &self.outcome {
            JobOutcome::Rebuild { report, .. } => {
                Some(report.progress.cursor.saturating_mul(granule_size))
            }
            _ => None,
        }
    }

    pub fn scrub_report(&self) -> Option<&ScrubReport> {
        match &self.outcome {
            JobOutcome::Scrub { report } => Some(report),
            _ => None,
        }
    }

    pub fn verify_report(&self) -> Option<&VerifyReport> {
        match &self.outcome {
            JobOutcome::Verify { report } => Some(report),
            _ => None,
        }
    }

    pub fn recovery_report(&self) -> Option<&RecoveryReport> {
        match &self.outcome {
            JobOutcome::Recovery { report } => Some(report),
            _ => None,
        }
    }

    pub fn rebuild_report(&self) -> Option<&RebuildReport> {
        match &self.outcome {
            JobOutcome::Rebuild { report, .. } => Some(report),
            _ => None,
        }
    }
}

/// Maximum number of recent non-`IdleClear` jobs retained in [`JobHistory`]
/// (in addition to preserving the newest entry of every `OpKind` that has ever
/// run and the single coalesced latest `IdleClear`).
pub const RECENT_NON_IDLE_CAP: usize = 8;

const fn op_kind_slot(kind: OpKind) -> usize {
    match kind {
        OpKind::Recovery => 0,
        OpKind::Rebuild => 1,
        OpKind::Scrub => 2,
        OpKind::Verify => 3,
        OpKind::IdleClear => 4,
    }
}

/// Pure, deterministic bounded newest-first history of completed background jobs.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct JobHistory {
    jobs: Vec<CompletedJob>,
}

impl JobHistory {
    /// Record a completed job newest-first:
    /// - `IdleClear` coalesces onto a single entry (never evicting real jobs).
    /// - Non-`IdleClear` jobs preserve the [`RECENT_NON_IDLE_CAP`] newest
    ///   non-`IdleClear` runs, the newest run of every `OpKind` ever seen, and
    ///   the coalesced latest `IdleClear` if present.
    pub fn push(&mut self, job: CompletedJob) {
        if job.kind() == OpKind::IdleClear {
            self.jobs.retain(|j| j.kind() != OpKind::IdleClear);
            self.jobs.insert(0, job);
            return;
        }
        self.jobs.insert(0, job);
        let mut non_idle_kept = 0usize;
        let mut seen_kind = [false; 5];
        self.jobs.retain(|j| {
            let kind = j.kind();
            if kind == OpKind::IdleClear {
                return true;
            }
            let slot = op_kind_slot(kind);
            let is_newest_of_kind = !seen_kind[slot];
            seen_kind[slot] = true;
            if non_idle_kept < RECENT_NON_IDLE_CAP {
                non_idle_kept += 1;
                true
            } else {
                is_newest_of_kind
            }
        });
    }

    pub fn entries(&self) -> &[CompletedJob] {
        &self.jobs
    }

    pub fn snapshot(&self) -> Vec<CompletedJob> {
        self.jobs.clone()
    }

    pub fn into_vec(self) -> Vec<CompletedJob> {
        self.jobs
    }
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
    /// Bounded newest-first history of completed background operations.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub recent_jobs: Vec<CompletedJob>,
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
}

impl ArrayStatus {
    /// The in-flight operation of `kind`, if one is running.
    pub fn op(&self, kind: OpKind) -> Option<&OpProgress> {
        self.ops.iter().find(|o| o.kind() == kind)
    }

    /// The most recently completed operation of `kind`, if any.
    pub fn last_job(&self, kind: OpKind) -> Option<&CompletedJob> {
        self.recent_jobs.iter().find(|j| j.kind() == kind)
    }
}

/// Complete daemon/pool status snapshot returned by `RpcRequest::Status`:
/// embeds [`ArrayStatus`] verbatim plus worker process identity, aggregate
/// live rates, per-member OS latency snapshots, published vdev status + mounts,
/// and the most recent events.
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
    /// Milliseconds since this worker started (for client delta rate math).
    #[serde(default)]
    pub uptime_ms: u64,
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
        assert!(st.recent_jobs.is_empty());
        assert_eq!(st.last_job(OpKind::Verify), None);

        // Empty optional vectors/options are skipped on serialization.
        let serialized = serde_json::to_value(&st).unwrap();
        assert!(serialized.get("intent_degraded_members").is_none());
        assert!(serialized.get("warnings").is_none());
        assert!(serialized.get("recent_jobs").is_none());
    }

    fn mk_scrub(seq: u64, aborted: bool, error: Option<&str>) -> CompletedJob {
        CompletedJob {
            outcome: JobOutcome::Scrub {
                report: ScrubReport {
                    progress: Progress {
                        kind: OpKind::Scrub,
                        unit: OpUnit::Granules,
                        cursor: seq,
                        total: 100,
                        done: !aborted && error.is_none(),
                    },
                    clean: seq,
                    repaired_parity: 0,
                    repairs: Default::default(),
                    aborted,
                },
            },
            duration_ms: seq,
            finished_at_unix_ms: 1_000 + seq,
            error: error.map(str::to_string),
        }
    }

    fn mk_recovery(unrecoverable: u64) -> CompletedJob {
        CompletedJob {
            outcome: JobOutcome::Recovery {
                report: RecoveryReport {
                    progress: Progress {
                        kind: OpKind::Recovery,
                        unit: OpUnit::Regions,
                        cursor: 2,
                        total: 2,
                        done: true,
                    },
                    granules_rewritten: 4,
                    unrecoverable_granules: unrecoverable,
                    was_clean: false,
                },
            },
            duration_ms: 15,
            finished_at_unix_ms: 500,
            error: None,
        }
    }

    fn mk_rebuild(cursor: u64, done: bool, error: Option<&str>) -> CompletedJob {
        CompletedJob {
            outcome: JobOutcome::Rebuild {
                disk: "d1".into(),
                dev_path: "/dev/sde".into(),
                report: RebuildReport {
                    target: DiskRef::Data(1),
                    progress: Progress {
                        kind: OpKind::Rebuild,
                        unit: OpUnit::Granules,
                        cursor,
                        total: 100,
                        done,
                    },
                    read_errors: 0,
                },
            },
            duration_ms: 200,
            finished_at_unix_ms: 700,
            error: error.map(str::to_string),
        }
    }

    fn mk_verify(mismatches: u64, aborted: bool) -> CompletedJob {
        CompletedJob {
            outcome: JobOutcome::Verify {
                report: VerifyReport {
                    progress: Progress {
                        kind: OpKind::Verify,
                        unit: OpUnit::Granules,
                        cursor: 50,
                        total: 50,
                        done: !aborted,
                    },
                    clean_granules: 50 - mismatches,
                    mismatched_granules: mismatches,
                    mismatches: Default::default(),
                    aborted,
                },
            },
            duration_ms: 80,
            finished_at_unix_ms: 800,
            error: None,
        }
    }

    fn mk_idle_clear(cleared: u64, error: Option<&str>) -> CompletedJob {
        CompletedJob {
            outcome: JobOutcome::IdleClear {
                cleared_regions: cleared,
            },
            duration_ms: 5,
            finished_at_unix_ms: 900 + cleared,
            error: error.map(str::to_string),
        }
    }

    #[test]
    fn completed_job_helpers_and_serde_roundtrip() {
        let jobs = vec![
            mk_recovery(0),
            mk_recovery(3),
            mk_rebuild(25, true, None),
            mk_rebuild(10, false, Some("rebuild cancelled")),
            mk_scrub(100, true, None),
            mk_verify(2, false),
            mk_idle_clear(4, Some("io error")),
        ];
        assert!(!jobs[0].is_attention_worthy());
        assert!(jobs[1].is_attention_worthy());
        assert_eq!(jobs[2].bytes_rebuilt(4096), Some(25 * 4096));
        assert!(!jobs[2].is_aborted());
        assert!(jobs[3].is_aborted());
        assert!(jobs[3].is_attention_worthy());
        assert!(jobs[4].is_aborted());
        assert!(!jobs[4].is_attention_worthy());
        assert!(jobs[5].is_attention_worthy());
        assert!(jobs[6].is_attention_worthy());
        assert_eq!(jobs[6].bytes_rebuilt(4096), None);

        for job in &jobs {
            let json = serde_json::to_string(job).unwrap();
            let back: CompletedJob = serde_json::from_str(&json).unwrap();
            assert_eq!(&back, job);
        }
    }

    #[test]
    fn job_history_preserves_cap_every_op_kind_and_coalesces_idle_clear() {
        let mut h = JobHistory::default();
        h.push(mk_recovery(0));
        h.push(mk_rebuild(100, true, None));
        h.push(mk_verify(0, false));
        // Push 10 scrubs interleaved with repeated idle clears.
        for i in 1..=10u64 {
            h.push(mk_idle_clear(i, None));
            h.push(mk_scrub(i, false, None));
        }
        h.push(mk_idle_clear(99, None));

        let entries = h.entries();
        // Exactly 1 IdleClear entry (the latest, coalesced at index 0).
        let idle_entries: Vec<&CompletedJob> = entries
            .iter()
            .filter(|j| j.kind() == OpKind::IdleClear)
            .collect();
        assert_eq!(idle_entries.len(), 1);
        assert_eq!(
            idle_entries[0].outcome,
            JobOutcome::IdleClear {
                cleared_regions: 99
            }
        );

        // Exactly RECENT_NON_IDLE_CAP (8) newest scrubs kept (10 down to 3).
        let scrub_durations: Vec<u64> = entries
            .iter()
            .filter(|j| j.kind() == OpKind::Scrub)
            .map(|j| j.duration_ms)
            .collect();
        assert_eq!(scrub_durations, vec![10, 9, 8, 7, 6, 5, 4, 3]);

        // Boot Recovery, Rebuild, and Verify are ALL still preserved despite 10 scrubs + 11 idle clears!
        assert!(entries.iter().any(|j| j.kind() == OpKind::Recovery));
        assert!(entries.iter().any(|j| j.kind() == OpKind::Rebuild));
        assert!(entries.iter().any(|j| j.kind() == OpKind::Verify));

        // ArrayStatus::last_job returns the newest entry for each OpKind.
        let st = ArrayStatus {
            array_name: "tank".into(),
            array_guid: Guid([0; 32]),
            config_seqno: 1,
            state: ArrayState::Healthy,
            stats: ArrayStats::default(),
            dirty_regions: 0,
            members: Vec::new(),
            ops: Vec::new(),
            recent_jobs: h.snapshot(),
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
        };
        assert_eq!(st.last_job(OpKind::Scrub).unwrap().duration_ms, 10);
        assert_eq!(
            st.last_job(OpKind::IdleClear).unwrap().outcome,
            JobOutcome::IdleClear {
                cleared_regions: 99
            }
        );
        assert!(st.last_job(OpKind::Recovery).is_some());
        assert!(st.last_job(OpKind::Rebuild).is_some());
        assert!(st.last_job(OpKind::Verify).is_some());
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
        let events = vec![
            ArrayEvent {
                seq: 7,
                boot_id: 1734087325001,
                timestamp_unix_ms: 1734087326000,
                uptime_ms: 999,
                severity: Severity::Warn,
                kind: EventKind::DiskFailed {
                    disk: "d0".into(),
                    reason: FailureReason::IoError,
                    error: Some("EIO".into()),
                },
            },
            ArrayEvent {
                seq: 8,
                boot_id: 1734087325001,
                timestamp_unix_ms: 1734087326500,
                uptime_ms: 1499,
                severity: Severity::Info,
                kind: EventKind::StopPhase {
                    phase: StopPhaseKind::DrainingUblk,
                    detail: "draining 2 vdevs".into(),
                },
            },
            ArrayEvent {
                seq: 9,
                boot_id: 1734087325001,
                timestamp_unix_ms: 1734087327000,
                uptime_ms: 1999,
                severity: Severity::Error,
                kind: EventKind::StopFailed {
                    error: "device busy".into(),
                },
            },
        ];
        for ev in &events {
            let raw = serde_json::to_string(ev).unwrap();
            assert_eq!(&serde_json::from_str::<ArrayEvent>(&raw).unwrap(), ev);
        }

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
