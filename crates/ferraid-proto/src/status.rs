//! The array-wide status envelope: ONE serde value-type document
//! ([`ArrayStatus`]) shared verbatim by the coordinator (which builds it
//! inline in its `Status` handler), the RPC wire ([`StatusInfo`] wraps it,
//! adding process/OS telemetry facts), and the CLI / WebUI. There is no
//! daemon-internal snapshot type and no wire mirror to hand-copy fields
//! between.
//!
//! Per-operation metrics stay owned where they are produced: the core's
//! report structs ([`DataRebuildReport`], [`ParitySyncReport`],
//! [`RecoveryReport`], [`ScrubReport`], [`VerifyReport`]) are embedded whole
//! in [`JobOutcome`] and [`LiveJobSnapshot`] here — the daemon adds only the
//! facts the core cannot know (wall-clock `duration_ms` / `elapsed_ms` /
//! `finished_at_unix_ms`, sliding-window rate, pause/cancel flags,
//! orchestration `error`, and for replacement the config-side member identity).
//!
//! Strictly pure (zero wall clock, zero `std::fs`, zero `spawn`, zero
//! `dyn Trait`).

use std::fmt;

use serde::{Deserialize, Serialize};

pub use crate::telemetry::{
    ArrayLiveTotals, DiskLiveRates, DiskOsRates, DiskOsSnapshot, LatencyHist, WindowedRate,
};
pub use ferraid_core::array::status::{DiskHealth, JobTerminalState, LastSweepSummary};
use ferraid_core::array::status::{OpKind, OpUnit, Progress};
use ferraid_core::array::{
    ArrayStats, ClearReport, DataRebuildReport, ParitySyncReport, RecoveryReport, ScrubReport,
    VerifyReport,
};
use ferraid_core::disk::DiskMetrics;
use ferraid_core::disk_ref::DiskRef;
use ferraid_core::meta::{ConfigPlacement, Guid, MemberRole, MemberState};

/// Array-level health, derived from member health + the resync gate.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ArrayState {
    Healthy,
    Degraded,
    Rebuilding,
    Resyncing,
}

impl ArrayState {
    /// Human-readable lowercase name (`"healthy"` / `"degraded"` / ...).
    pub fn name(&self) -> &'static str {
        match self {
            ArrayState::Healthy => "healthy",
            ArrayState::Degraded => "degraded",
            ArrayState::Rebuilding => "rebuilding",
            ArrayState::Resyncing => "resyncing",
        }
    }

    /// The ONE derivation of the array-level word: resyncing wins (nothing
    /// else runs until the boot dirty-region resync finishes), then any failed,
    /// absent, or replacing-parity member (`DiskHealth::Syncing` with
    /// `state != MemberState::Syncing`) reads degraded, then any rebuilding
    /// data member reads rebuilding, else healthy.
    /// Newly added `Syncing` parity (`(MemberState::Syncing, DiskHealth::Syncing)`)
    /// and `Clearing` data disks keep the array `Healthy` because existing
    /// redundancy is untouched.
    pub fn derive(
        resyncing: bool,
        members: impl IntoIterator<Item = (MemberState, DiskHealth)>,
    ) -> Self {
        if resyncing {
            return ArrayState::Resyncing;
        }
        let mut state = ArrayState::Healthy;
        for (cfg_state, health) in members {
            match health {
                DiskHealth::Failed | DiskHealth::Absent => return ArrayState::Degraded,
                DiskHealth::Syncing if cfg_state != MemberState::Syncing => {
                    return ArrayState::Degraded;
                }
                DiskHealth::Rebuilding => state = ArrayState::Rebuilding,
                DiskHealth::Healthy
                | DiskHealth::Syncing
                | DiskHealth::Clearing
                | DiskHealth::ClearingFailed => {}
            }
        }
        state
    }
}

impl fmt::Display for ArrayState {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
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

/// One published data vdev as reported in [`StatusInfo`], carrying its kernel
/// device identity, live mount table, and cumulative guest request latency
/// histograms.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VdevStatus {
    /// Data member identity (`DiskRef::Data(i)`).
    pub dref: DiskRef,
    /// Deterministic member label (`data-{slot}`).
    pub label: String,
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
}

/// Structured pool metadata persistence status surfaced in [`ArrayStatus`].
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct MetadataStatus {
    /// Active pool config placement policy (`on_disk`, `host`).
    #[serde(default)]
    pub config_placement: ConfigPlacement,
    /// Number of active on-disk GPT Partition 2 config replicas.
    #[serde(default)]
    pub disk_copies: usize,
    /// Host `config.img` replica path(s) (`<dir>/<pool_id>/config.img`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub host_config_paths: Vec<String>,
    /// Override directory for host intent logs (`None` = on-disk GPT
    /// `FERRAID_INTENT_TYPE_GUID` partitions or default `<host_config_dir>/<pool_id>/`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub intent_dir: Option<String>,
}

/// Structured operational warnings surfaced in [`ArrayStatus::warnings`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "warning", rename_all = "snake_case")]
pub enum PoolWarning {
    /// Emitted when only a single config replica exists (e.g.
    /// `config_placement = host`).
    SingleConfigCopy { parity_count: usize },
    /// External intent log hit EIO; crash recovery will require full resync.
    IntentDegraded { disk: String, detail: String },
    /// Host config replica failed on the most recent config commit.
    ConfigMirrorDegraded { detail: String },
    /// Kernel lacks `UBLK_F_USER_RECOVERY`; crashes will drop mounted vdevs.
    UserRecoveryUnavailable,
    /// Pool booted `--read-only` with degraded data member(s) and dirty or
    /// unclean parity intent logs (recovery is skipped in read-only mode, so
    /// reconstructed reads in dirty regions may observe pre-crash parity).
    ReadOnlyDirtyDegraded { dirty_regions: u64 },
}

impl fmt::Display for PoolWarning {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::SingleConfigCopy { parity_count } => write!(
                f,
                "single config copy: host-only config placement with P={parity_count} parity has only 1 config.img copy (back up the host config directory or use default on-disk placement)"
            ),
            Self::IntentDegraded { disk, detail } => {
                write!(f, "intent degraded on {disk}: {detail}")
            }
            Self::ConfigMirrorDegraded { detail } => {
                write!(f, "config mirror degraded: {detail}")
            }
            Self::UserRecoveryUnavailable => f.write_str(
                "UBLK_F_USER_RECOVERY unavailable on this kernel; worker crashes will drop mounted vdevs",
            ),
            Self::ReadOnlyDirtyDegraded { dirty_regions } if *dirty_regions > 0 => write!(
                f,
                "read-only boot with degraded data and {dirty_regions} dirty parity region(s): crash recovery is skipped in --read-only mode; reconstructed reads in dirty regions may observe inconsistent pre-crash parity"
            ),
            Self::ReadOnlyDirtyDegraded { .. } => f.write_str(
                "read-only boot with degraded data and unclean parity intent log: crash recovery is skipped in --read-only mode; reconstructed reads may observe inconsistent pre-crash parity",
            ),
        }
    }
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

impl FailureReason {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::IoError => "io_error",
            Self::AdminFail => "admin_fail",
            Self::AbsentOnBoot => "absent_on_boot",
            Self::ConfigFailed => "config_failed",
        }
    }
}

impl fmt::Display for FailureReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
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

impl StopPhaseKind {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::DrainingUblk => "draining_ublk",
            Self::SettlingParity => "settling_parity",
            Self::SyncingMetadata => "syncing_metadata",
            Self::RemovingLinks => "removing_links",
            Self::Complete => "complete",
        }
    }
}

impl fmt::Display for StopPhaseKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::DrainingUblk => f.write_str("draining ublk"),
            Self::SettlingParity => f.write_str("settling parity"),
            Self::SyncingMetadata => f.write_str("syncing metadata"),
            Self::RemovingLinks => f.write_str("removing links"),
            Self::Complete => f.write_str("complete"),
        }
    }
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
        #[serde(default, skip_serializing_if = "Option::is_none")]
        guid: Option<Guid>,
        reason: FailureReason,
        error: Option<String>,
    },
    FailurePersisted {
        disk: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        guid: Option<Guid>,
        seqno: u64,
    },
    JobStarted {
        op: OpKind,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        disk: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        guid: Option<Guid>,
    },
    JobPaused {
        op: OpKind,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        disk: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        guid: Option<Guid>,
    },
    JobResumed {
        op: OpKind,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        disk: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        guid: Option<Guid>,
    },
    JobFinished {
        op: OpKind,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        disk: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        guid: Option<Guid>,
        error: Option<String>,
        aborted: bool,
    },
    IdleClearFailed {
        error: String,
    },
    IntentDegraded {
        disk: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        guid: Option<Guid>,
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
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
pub struct MemberStatus {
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
    /// Fixed 0-based `GF(2^8)` slot index (`0..=254` for data, `0..=2` for
    /// parity `P/Q/R`).
    #[serde(default)]
    pub slot: u8,
    /// Why this member is failed/absent, when applicable.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub failure_reason: Option<FailureReason>,
}

impl MemberStatus {
    /// Deterministic operator-facing member label (`data-{slot}` or
    /// `parity-{slot}`).
    pub fn label(&self) -> String {
        match self.role {
            MemberRole::Data => format!("data-{}", self.slot),
            MemberRole::Parity => format!("parity-{}", self.slot),
        }
    }

    /// Standardized operator-facing member identity: `data-1 (56bd782a408e)`.
    pub fn display_name(&self) -> String {
        ferraid_core::meta::format_member_display(&self.label(), self.guid)
    }

    /// Operator-facing role column label (`"data"`, `"parity-P"`, `"parity-Q"`,
    /// `"parity-R"`, or `"parity"`).
    pub const fn role_label(&self) -> &'static str {
        match self.role {
            MemberRole::Parity => match self.slot {
                0 => "parity-P",
                1 => "parity-Q",
                2 => "parity-R",
                _ => "parity",
            },
            MemberRole::Data => "data",
        }
    }

    /// True when this member is a `Clearing` data disk (either actively
    /// clearing or failed during clearing, withheld from ublk exposure).
    pub const fn is_clearing(&self) -> bool {
        matches!(self.role, MemberRole::Data)
            && (matches!(self.state, MemberState::Clearing)
                || matches!(
                    self.health,
                    DiskHealth::Clearing | DiskHealth::ClearingFailed
                ))
    }

    /// True when config marks this member `Failed` while its live health is
    /// neither `Failed` nor `Absent` (e.g. online replacement in progress).
    pub const fn has_config_failed_mismatch(&self) -> bool {
        matches!(self.state, MemberState::Failed)
            && !matches!(self.health, DiskHealth::Failed | DiskHealth::Absent)
    }

    /// Classify this member's operator-facing display state against `status`.
    pub fn display_state(&self, status: &ArrayStatus) -> MemberDisplayState {
        status.member_display_state(self)
    }
}

/// High-level pool header display state shared by CLI `status` and TUI `top`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ArrayDisplayState {
    Healthy,
    HealthyWarnings,
    Degraded,
    Rebuilding,
    RebuildingDegraded,
    Resyncing,
}

impl ArrayDisplayState {
    /// Canonical lowercase header label shared by `ferraid status` and `ferraid top`.
    pub const fn label(self) -> &'static str {
        match self {
            Self::Healthy => "healthy",
            Self::HealthyWarnings => "healthy (warnings)",
            Self::Degraded => "degraded",
            Self::Rebuilding => "rebuilding",
            Self::RebuildingDegraded => "rebuilding (degraded)",
            Self::Resyncing => "resyncing",
        }
    }
}

/// Unified operator-facing health classification for one [`MemberStatus`]
/// within an [`ArrayStatus`], shared by CLI `ferraid status` and TUI
/// `ferraid top`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MemberDisplayState {
    Healthy,
    Rebuilding { pct: Option<u8>, paused: bool },
    SyncingActive { pct: u8, paused: bool },
    SyncingQueued,
    SyncingIdle,
    Clearing(Option<u8>),
    ClearingFailed,
    Failed(Option<FailureReason>),
    Absent,
}

impl Serialize for MemberStatus {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        #[derive(Serialize)]
        struct MemberStatusWire<'a> {
            guid: &'a Guid,
            role: MemberRole,
            state: MemberState,
            dref: DiskRef,
            label: String,
            dev_path: &'a str,
            health: DiskHealth,
            size_bytes: u64,
            metrics: &'a DiskMetrics,
            slot: u8,
            #[serde(skip_serializing_if = "Option::is_none")]
            failure_reason: Option<FailureReason>,
        }
        // Exhaustive destructuring ensures any new field added to `MemberStatus`
        // fails to compile here rather than being silently omitted from JSON.
        let Self {
            guid,
            role,
            state,
            dref,
            dev_path,
            health,
            size_bytes,
            metrics,
            slot,
            failure_reason,
        } = self;
        MemberStatusWire {
            guid,
            role: *role,
            state: *state,
            dref: *dref,
            label: self.label(),
            dev_path,
            health: *health,
            size_bytes: *size_bytes,
            metrics,
            slot: *slot,
            failure_reason: *failure_reason,
        }
        .serialize(serializer)
    }
}

/// Live typed snapshot of an in-flight background job, carrying the full core
/// report struct so consumers see live repairs, mismatches, read errors, and
/// unrecoverable bytes without extra RPCs.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum LiveJobSnapshot {
    Resync(RecoveryReport),
    Rebuild(DataRebuildReport),
    SyncParity(ParitySyncReport),
    Clear(ClearReport),
    Scrub(ScrubReport),
    Verify(VerifyReport),
}

impl LiveJobSnapshot {
    /// Which background operation this snapshot describes.
    pub fn kind(&self) -> OpKind {
        match self {
            LiveJobSnapshot::Resync(_) => OpKind::Resync,
            LiveJobSnapshot::Rebuild(_) => OpKind::Rebuild,
            LiveJobSnapshot::SyncParity(_) => OpKind::SyncParity,
            LiveJobSnapshot::Clear(_) => OpKind::Clear,
            LiveJobSnapshot::Scrub(_) => OpKind::Scrub,
            LiveJobSnapshot::Verify(_) => OpKind::Verify,
        }
    }

    /// Typed progress cursor/total of this job.
    pub fn progress(&self) -> Progress {
        match self {
            LiveJobSnapshot::Resync(r) => r.progress,
            LiveJobSnapshot::Rebuild(r) => r.progress,
            LiveJobSnapshot::SyncParity(r) => r.progress,
            LiveJobSnapshot::Clear(r) => r.progress,
            LiveJobSnapshot::Scrub(r) => r.progress,
            LiveJobSnapshot::Verify(r) => r.progress,
        }
    }

    /// `(done_bytes, total_bytes)` for rate, ETA, Prometheus, and UI display.
    ///
    /// Boot-time `Resync` uses exact mid-region byte totals whenever
    /// `total_bytes > 0` (preventing `0 B / 1.0 GiB` display on small pools
    /// with large regions).
    pub fn byte_progress(&self, region_size: u64) -> (u64, u64) {
        if let LiveJobSnapshot::Resync(r) = self
            && r.total_bytes > 0
        {
            let done = r
                .bytes_rewritten
                .saturating_add(r.unrecoverable_bytes)
                .min(r.total_bytes);
            return (done, r.total_bytes);
        }
        let p = self.progress();
        let unit_bytes = match p.unit {
            OpUnit::Bytes => 1,
            OpUnit::Regions => region_size,
        };
        (
            p.cursor.saturating_mul(unit_bytes),
            p.total.saturating_mul(unit_bytes),
        )
    }

    /// Integer percent complete (`0..=100`), using exact byte progress for
    /// `Resync` when `total_bytes > 0` and delegating to [`Progress::pct`] otherwise.
    pub fn pct(&self) -> u8 {
        if let LiveJobSnapshot::Resync(r) = self
            && r.total_bytes > 0
        {
            if r.progress.done {
                return 100;
            }
            let done = r
                .bytes_rewritten
                .saturating_add(r.unrecoverable_bytes)
                .min(r.total_bytes);
            return ((done as u128 * 100) / r.total_bytes as u128).min(100) as u8;
        }
        self.progress().pct()
    }

    /// Live parity repair count (scrub only).
    pub fn repaired_parity(&self) -> Option<u64> {
        match self {
            LiveJobSnapshot::Scrub(r) => Some(r.repaired_parity),
            _ => None,
        }
    }

    /// Live survivor read-error count (data rebuild and parity sync).
    pub fn read_errors(&self) -> Option<u64> {
        match self {
            LiveJobSnapshot::Rebuild(r) => Some(r.read_errors),
            LiveJobSnapshot::SyncParity(r) => Some(r.read_errors),
            _ => None,
        }
    }

    /// Live mismatched byte count (verify only).
    pub fn mismatched_bytes(&self) -> Option<u64> {
        match self {
            LiveJobSnapshot::Verify(r) => Some(r.mismatched_bytes),
            _ => None,
        }
    }
}

/// Unique per-boot handle identifying one background job instance: its
/// [`OpKind`], the worker's per-boot identifier (`boot_id`), and the monotonic
/// per-boot sequence number (`job_id`, starting at `1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct JobHandle {
    pub kind: OpKind,
    pub boot_id: u64,
    pub job_id: u64,
}

impl JobHandle {
    pub const fn new(kind: OpKind, boot_id: u64, job_id: u64) -> Self {
        Self {
            kind,
            boot_id,
            job_id,
        }
    }
}

/// Single-poll classification of a tracked [`JobHandle`] against an observed
/// `(boot_id, ArrayStatus)` snapshot.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum JobPollStatus<'a> {
    Running(&'a OpProgress),
    Completed(&'a CompletedJob),
}

/// Typed error returned by [`ArrayStatus::poll_job`] when a tracked
/// [`JobHandle`] can no longer be matched cleanly.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum JobPollError {
    BootIdChanged {
        handle: JobHandle,
        observed_boot_id: u64,
    },
    Superseded {
        handle: JobHandle,
        by_job_id: u64,
    },
    Missing {
        handle: JobHandle,
    },
}

impl fmt::Display for JobPollError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::BootIdChanged {
                handle,
                observed_boot_id,
            } => write!(
                f,
                "worker restarted while waiting for {} job #{} (boot_id changed from {} to {})",
                handle.kind.name(),
                handle.job_id,
                handle.boot_id,
                observed_boot_id
            ),
            Self::Superseded { handle, by_job_id } => write!(
                f,
                "{} job #{} was superseded by job #{} without a recorded summary \
                 (re-check with `ferraid status`)",
                handle.kind.name(),
                handle.job_id,
                by_job_id
            ),
            Self::Missing { handle } => write!(
                f,
                "{} job #{} ended without a matching summary (see the daemon log)",
                handle.kind.name(),
                handle.job_id
            ),
        }
    }
}

impl std::error::Error for JobPollError {}

/// One in-flight background operation: its `(boot_id, job_id)` identity, full
/// [`LiveJobSnapshot`], daemon wall-clock `elapsed_ms`, worker-computed
/// 8-sample [`WindowedRate`], and cooperative control state (`paused`,
/// `cancellable`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OpProgress {
    pub boot_id: u64,
    pub job_id: u64,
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

    /// Unique `(kind, boot_id, job_id)` handle of this in-flight job.
    pub fn handle(&self) -> JobHandle {
        JobHandle::new(self.kind(), self.boot_id, self.job_id)
    }

    /// Typed progress cursor/total of this job.
    pub fn progress(&self) -> Progress {
        self.snapshot.progress()
    }

    /// `(done_bytes, total_bytes)` delegating to [`LiveJobSnapshot::byte_progress`].
    pub fn byte_progress(&self, region_size: u64) -> (u64, u64) {
        self.snapshot.byte_progress(region_size)
    }

    /// Integer percent complete (`0..=100`), delegating to [`LiveJobSnapshot::pct`].
    pub fn pct(&self) -> u8 {
        self.snapshot.pct()
    }

    /// Live parity repair count (scrub only).
    pub fn repaired_parity(&self) -> Option<u64> {
        self.snapshot.repaired_parity()
    }

    /// Live survivor read-error count (rebuild and parity sync).
    pub fn read_errors(&self) -> Option<u64> {
        self.snapshot.read_errors()
    }

    /// Live mismatched byte count (verify only).
    pub fn mismatched_bytes(&self) -> Option<u64> {
        self.snapshot.mismatched_bytes()
    }
}

/// Typed payload of a completed background operation, embedding the core's
/// report struct verbatim.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum JobOutcome {
    Rebuild {
        disk: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        guid: Option<Guid>,
        dev_path: String,
        report: DataRebuildReport,
    },
    SyncParity {
        disks: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        guid: Option<Guid>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        dev_path: Option<String>,
        report: ParitySyncReport,
    },
    Clear {
        disks: String,
        report: ClearReport,
    },
    Scrub {
        report: ScrubReport,
    },
    Verify {
        report: VerifyReport,
    },
    Resync {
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
    pub boot_id: u64,
    pub job_id: u64,
    pub outcome: JobOutcome,
    pub terminal: JobTerminalState,
    pub duration_ms: u64,
    #[serde(default)]
    pub finished_at_unix_ms: u64,
}

impl CompletedJob {
    /// Which background operation this completed job represents.
    pub fn kind(&self) -> OpKind {
        match &self.outcome {
            JobOutcome::Rebuild { .. } => OpKind::Rebuild,
            JobOutcome::SyncParity { .. } => OpKind::SyncParity,
            JobOutcome::Clear { .. } => OpKind::Clear,
            JobOutcome::Scrub { .. } => OpKind::Scrub,
            JobOutcome::Verify { .. } => OpKind::Verify,
            JobOutcome::Resync { .. } => OpKind::Resync,
            JobOutcome::IdleClear { .. } => OpKind::IdleClear,
        }
    }

    /// Unique `(kind, boot_id, job_id)` handle of this completed job.
    pub fn handle(&self) -> JobHandle {
        JobHandle::new(self.kind(), self.boot_id, self.job_id)
    }

    /// True iff the job ran to completion without cancellation, interruption,
    /// or failure.
    pub fn ok(&self) -> bool {
        self.terminal.is_ok()
    }

    /// Extract a persisted last-sweep summary from a completed `Scrub` or
    /// `Verify` job (`None` for other job kinds).
    pub fn last_sweep_summary(&self) -> Option<LastSweepSummary> {
        match &self.outcome {
            JobOutcome::Scrub { report } => Some(LastSweepSummary {
                op: OpKind::Scrub,
                finished_at_unix_ms: self.finished_at_unix_ms,
                duration_ms: self.duration_ms,
                clean_bytes: report.clean_bytes,
                mismatched_bytes: 0,
                repaired_parity: report.repaired_parity,
                repaired_bytes: report.repaired_bytes,
                terminal: self.terminal.clone(),
            }),
            JobOutcome::Verify { report } => Some(LastSweepSummary {
                op: OpKind::Verify,
                finished_at_unix_ms: self.finished_at_unix_ms,
                duration_ms: self.duration_ms,
                clean_bytes: report.clean_bytes,
                mismatched_bytes: report.mismatched_bytes,
                repaired_parity: 0,
                repaired_bytes: 0,
                terminal: self.terminal.clone(),
            }),
            JobOutcome::Rebuild { .. }
            | JobOutcome::SyncParity { .. }
            | JobOutcome::Clear { .. }
            | JobOutcome::Resync { .. }
            | JobOutcome::IdleClear { .. } => None,
        }
    }

    /// True if the job was cooperatively cancelled or interrupted before completion.
    pub fn is_aborted(&self) -> bool {
        self.terminal.is_aborted()
    }

    /// True if the job terminated with a hard failure.
    pub fn is_failed(&self) -> bool {
        self.terminal.is_failed()
    }

    /// Recorded failure message when [`Self::is_failed`] is true.
    pub fn error_message(&self) -> Option<&str> {
        self.terminal.error_message()
    }

    /// True if this completed job warrants operator attention (exit code 2):
    /// hard failure, cancellation or shutdown interruption, verify mismatches,
    /// rebuild/parity-sync read errors or failed disks, clear failures, or
    /// unrecoverable resync bytes.
    pub fn is_attention_worthy(&self) -> bool {
        self.is_failed()
            || self.is_aborted()
            || match &self.outcome {
                JobOutcome::Verify { report } => report.mismatched_bytes > 0,
                JobOutcome::Rebuild { report, .. } => report.read_errors > 0,
                JobOutcome::SyncParity { report, .. } => {
                    report.read_errors > 0 || report.failed_disks > 0
                }
                JobOutcome::Clear { report, .. } => report.failed_disks > 0,
                JobOutcome::Resync { report } => report.unrecoverable_bytes > 0,
                _ => false,
            }
    }

    /// Bytes reconstructed onto the target device(s) (`Rebuild` or `SyncParity`).
    pub fn bytes_rebuilt(&self) -> Option<u64> {
        match &self.outcome {
            JobOutcome::Rebuild { report, .. } => Some(report.progress.cursor),
            JobOutcome::SyncParity { report, .. } => Some(report.progress.cursor),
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
            JobOutcome::Resync { report } => Some(report),
            _ => None,
        }
    }

    pub fn data_rebuild_report(&self) -> Option<&DataRebuildReport> {
        match &self.outcome {
            JobOutcome::Rebuild { report, .. } => Some(report),
            _ => None,
        }
    }

    pub fn parity_sync_report(&self) -> Option<&ParitySyncReport> {
        match &self.outcome {
            JobOutcome::SyncParity { report, .. } => Some(report),
            _ => None,
        }
    }

    pub fn clear_report(&self) -> Option<&ClearReport> {
        match &self.outcome {
            JobOutcome::Clear { report, .. } => Some(report),
            _ => None,
        }
    }
}

/// Maximum number of recent non-`IdleClear` jobs retained in [`JobHistory`]
/// (in addition to preserving the newest entry of every `OpKind` that has ever
/// run and the single coalesced latest `IdleClear`).
pub(crate) const RECENT_NON_IDLE_CAP: usize = 8;

/// Pure, deterministic bounded newest-first history of completed background jobs.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct JobHistory {
    jobs: Vec<CompletedJob>,
}

impl JobHistory {
    /// Record a completed job newest-first:
    /// - `IdleClear` coalesces onto a single entry (never evicting real jobs).
    /// - Non-`IdleClear` jobs preserve the `RECENT_NON_IDLE_CAP` newest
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
        let mut seen_kind = [false; OpKind::COUNT];
        self.jobs.retain(|j| {
            let kind = j.kind();
            if kind == OpKind::IdleClear {
                return true;
            }
            let slot = kind.index();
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
    /// Write-intent dirty-region size in bytes (the unit of `dirty_regions`
    /// and region-typed cursors).
    pub region_size: u64,
    /// Bytes of each parity disk covering data (the parity extent).
    #[serde(default)]
    pub parity_cover: u64,
    /// Structured metadata persistence details (`config_placement`/`copies`/`intent_dir`).
    #[serde(default)]
    pub metadata: MetadataStatus,
    /// True when the array is mounted/served strictly read-only.
    #[serde(default)]
    pub read_only: bool,
    /// Parity member labels whose host intent log latched `intent_degraded`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub intent_degraded_members: Vec<String>,
    /// Active structured pool warnings.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub warnings: Vec<PoolWarning>,
}

/// High-level operator attention classification for [`ArrayStatus`], shared
/// identically across human status rendering, `--json` output, and CLI exit codes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StatusOutcome {
    Healthy,
    NeedsAttention,
}

impl StatusOutcome {
    pub const fn code(self) -> u8 {
        match self {
            StatusOutcome::Healthy => 0,
            StatusOutcome::NeedsAttention => 2,
        }
    }
}

impl ArrayStatus {
    /// The in-flight operation of `kind`, if one is running.
    pub fn op(&self, kind: OpKind) -> Option<&OpProgress> {
        self.ops.iter().find(|o| o.kind() == kind)
    }

    /// The in-flight operation matching exact `handle` (`kind`, `boot_id`,
    /// `job_id`), if it is still running.
    pub fn op_by_handle(&self, handle: JobHandle) -> Option<&OpProgress> {
        self.ops.iter().find(|o| o.handle() == handle)
    }

    /// The most recently completed operation of `kind`, if any.
    pub fn last_job(&self, kind: OpKind) -> Option<&CompletedJob> {
        self.recent_jobs.iter().find(|j| j.kind() == kind)
    }

    /// The completed operation matching exact `handle` (`kind`, `boot_id`,
    /// `job_id`) in `recent_jobs`, if present.
    pub fn job_by_handle(&self, handle: JobHandle) -> Option<&CompletedJob> {
        self.recent_jobs.iter().find(|j| j.handle() == handle)
    }

    /// Classify the state of a tracked `handle` against an observed
    /// `(observed_boot_id, self)` snapshot, failing explicitly on `boot_id`
    /// change or missing / superseded `job_id`.
    pub fn poll_job(
        &self,
        observed_boot_id: u64,
        handle: JobHandle,
    ) -> Result<JobPollStatus<'_>, JobPollError> {
        if observed_boot_id != handle.boot_id {
            return Err(JobPollError::BootIdChanged {
                handle,
                observed_boot_id,
            });
        }
        if let Some(op) = self.op_by_handle(handle) {
            return Ok(JobPollStatus::Running(op));
        }
        if let Some(done) = self.job_by_handle(handle) {
            return Ok(JobPollStatus::Completed(done));
        }
        if let Some(other) = self.op(handle.kind) {
            return Err(JobPollError::Superseded {
                handle,
                by_job_id: other.job_id,
            });
        }
        Err(JobPollError::Missing { handle })
    }

    /// Cumulative IO error counts `(read_errors, write_errors, intent_errors)`
    /// summed across currently active `members` (excluding errors archived in
    /// `ArrayCore::retired_stats` from replaced disks).
    pub fn active_member_errors(&self) -> (u64, u64, u64) {
        self.members
            .iter()
            .fold((0u64, 0u64, 0u64), |(r, w, i), m| {
                (
                    r.saturating_add(m.metrics.read_errors),
                    w.saturating_add(m.metrics.write_errors),
                    i.saturating_add(m.metrics.intent_errors),
                )
            })
    }

    /// Total historical IO errors archived from replaced/retired disks
    /// (`cumulative stats errors - active member errors`, saturating at zero).
    pub fn retired_errors_total(&self) -> u64 {
        let (active_r, active_w, active_i) = self.active_member_errors();
        let active = active_r.saturating_add(active_w).saturating_add(active_i);
        let cumulative = self
            .stats
            .read_errors
            .saturating_add(self.stats.write_errors)
            .saturating_add(self.stats.intent_errors);
        cumulative.saturating_sub(active)
    }

    /// Whether this [`ArrayStatus`] warrants operator attention (exit code `2`):
    /// non-healthy state, any config-`failed` member, active member IO errors
    /// (`active_member_errors()` sum `> 0`), non-empty
    /// `intent_degraded_members`, any active [`PoolWarning`], or any
    /// attention-worthy most-recent completed job per `OpKind` (recorded
    /// failure, cancellation/interruption, verify mismatches, rebuild read
    /// errors, or unrecoverable recovery bytes).
    pub fn needs_attention(&self) -> bool {
        let (active_r, active_w, active_i) = self.active_member_errors();
        self.state != ArrayState::Healthy
            || !self.intent_degraded_members.is_empty()
            || !self.warnings.is_empty()
            || self
                .members
                .iter()
                .any(|m| m.state == MemberState::Failed || m.health == DiskHealth::ClearingFailed)
            || active_r.saturating_add(active_w).saturating_add(active_i) > 0
            || OpKind::ALL.into_iter().any(|kind| {
                self.last_job(kind)
                    .is_some_and(CompletedJob::is_attention_worthy)
            })
    }

    /// Classify this status into [`StatusOutcome::Healthy`] (exit `0`) or
    /// [`StatusOutcome::NeedsAttention`] (exit `2`).
    pub fn outcome(&self) -> StatusOutcome {
        if self.needs_attention() {
            StatusOutcome::NeedsAttention
        } else {
            StatusOutcome::Healthy
        }
    }

    /// True iff any member currently has live health `Failed` or `Absent`.
    pub fn has_failed_member(&self) -> bool {
        self.members
            .iter()
            .any(|m| matches!(m.health, DiskHealth::Failed | DiskHealth::Absent))
    }

    /// `(data_count, parity_count)` across `self.members`.
    pub fn data_parity_counts(&self) -> (usize, usize) {
        let data_cnt = self
            .members
            .iter()
            .filter(|m| m.role == MemberRole::Data)
            .count();
        (data_cnt, self.members.len().saturating_sub(data_cnt))
    }

    /// Classify the pool-level header state (`"healthy"`, `"healthy (warnings)"`,
    /// `"degraded"`, `"rebuilding"`, `"rebuilding (degraded)"`, `"resyncing"`).
    pub fn display_state(&self) -> ArrayDisplayState {
        match self.state {
            ArrayState::Healthy if self.needs_attention() => ArrayDisplayState::HealthyWarnings,
            ArrayState::Healthy => ArrayDisplayState::Healthy,
            ArrayState::Degraded => ArrayDisplayState::Degraded,
            ArrayState::Rebuilding if self.has_failed_member() => {
                ArrayDisplayState::RebuildingDegraded
            }
            ArrayState::Rebuilding => ArrayDisplayState::Rebuilding,
            ArrayState::Resyncing => ArrayDisplayState::Resyncing,
        }
    }

    /// Classify one member's operator-facing display state against active jobs
    /// and member health/reason.
    pub fn member_display_state(&self, m: &MemberStatus) -> MemberDisplayState {
        match m.health {
            DiskHealth::Healthy => MemberDisplayState::Healthy,
            DiskHealth::Rebuilding => match self.ops.iter().find(
                |op| matches!(&op.snapshot, LiveJobSnapshot::Rebuild(r) if r.target == m.dref),
            ) {
                Some(op) => MemberDisplayState::Rebuilding {
                    pct: Some(op.pct()),
                    paused: op.paused,
                },
                None => MemberDisplayState::Rebuilding {
                    pct: None,
                    paused: false,
                },
            },
            DiskHealth::Syncing => {
                if let Some((op, r)) = self.ops.iter().find_map(|op| match &op.snapshot {
                    LiveJobSnapshot::SyncParity(r) => Some((op, r)),
                    _ => None,
                }) {
                    if r.includes_target(m.dref) {
                        MemberDisplayState::SyncingActive {
                            pct: op.pct(),
                            paused: op.paused,
                        }
                    } else {
                        MemberDisplayState::SyncingQueued
                    }
                } else if self
                    .ops
                    .iter()
                    .any(|op| matches!(op.snapshot, LiveJobSnapshot::Rebuild(_)))
                {
                    MemberDisplayState::SyncingQueued
                } else {
                    MemberDisplayState::SyncingIdle
                }
            }
            DiskHealth::Clearing => {
                MemberDisplayState::Clearing(self.op(OpKind::Clear).map(OpProgress::pct))
            }
            DiskHealth::ClearingFailed => MemberDisplayState::ClearingFailed,
            DiskHealth::Failed => MemberDisplayState::Failed(m.failure_reason),
            DiskHealth::Absent => MemberDisplayState::Absent,
        }
    }
}

/// Complete daemon/pool status snapshot returned by `RpcRequest::Status`:
/// embeds [`ArrayStatus`] verbatim plus worker process identity, cumulative
/// per-member OS latency snapshots, published vdev status + mounts + cumulative
/// guest latency histograms, the most recent events, and optional persisted
/// last scrub/verify summary.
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
    /// Milliseconds since this worker started (for uptime display and client delta rate math).
    #[serde(default)]
    pub uptime_ms: u64,
    /// The array-wide status document.
    pub status: ArrayStatus,
    /// Per-member OS-layer cumulative telemetry (cumulative `IoClass`
    /// histograms and last error age), parallel to `status.members`.
    #[serde(default)]
    pub disk_os: Vec<DiskOsSnapshot>,
    /// Published data vdevs (empty until recovery completes and ublk devices
    /// exist), with live `st_rdev`-matched mount tables and guest latency.
    pub vdevs: Vec<VdevStatus>,
    /// Up to the 10 most recent [`ArrayEvent`]s for zero-round-trip rendering.
    #[serde(default)]
    pub recent_events: Vec<ArrayEvent>,
    /// Last completed `scrub` or `verify` summary persisted off-array in
    /// `<intent_dir>/<pool_guid_hex>/last_sweep.json` (survives restarts).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_sweep: Option<LastSweepSummary>,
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
            "array_guid": Guid([0x11; 16]).to_hex(),
            "config_seqno": 3,
            "state": "healthy",
            "stats": ArrayStats::default(),
            "dirty_regions": 0,
            "members": [],
            "ops": [],
            "region_size": 16384,
            "parity_cover": 65536
        });
        let st: ArrayStatus = serde_json::from_value(legacy).unwrap();
        assert_eq!(st.metadata, MetadataStatus::default());
        assert!(!st.read_only);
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

    fn mk_scrub(seq: u64, terminal: JobTerminalState) -> CompletedJob {
        let aborted = terminal.is_aborted();
        let done = terminal.is_ok();
        CompletedJob {
            boot_id: 1,
            job_id: 100 + seq,
            outcome: JobOutcome::Scrub {
                report: ScrubReport {
                    progress: Progress {
                        kind: OpKind::Scrub,
                        unit: OpUnit::Bytes,
                        cursor: seq * 4096,
                        total: 100 * 4096,
                        done,
                    },
                    clean_bytes: seq * 4096,
                    repaired_parity: 0,
                    repaired_bytes: 0,
                    repairs: Default::default(),
                    aborted,
                },
            },
            terminal,
            duration_ms: seq,
            finished_at_unix_ms: 1_000 + seq,
        }
    }

    fn mk_recovery(unrecoverable: u64) -> CompletedJob {
        CompletedJob {
            boot_id: 1,
            job_id: 1,
            outcome: JobOutcome::Resync {
                report: RecoveryReport {
                    progress: Progress {
                        kind: OpKind::Resync,
                        unit: OpUnit::Regions,
                        cursor: 2,
                        total: 2,
                        done: true,
                    },
                    bytes_rewritten: 4 * 4096,
                    unrecoverable_bytes: unrecoverable,
                    total_bytes: 4 * 4096 + unrecoverable,
                    was_clean: false,
                },
            },
            terminal: JobTerminalState::Succeeded,
            duration_ms: 15,
            finished_at_unix_ms: 500,
        }
    }

    fn mk_rebuild(cursor_bytes: u64, terminal: JobTerminalState) -> CompletedJob {
        let done = terminal.is_ok();
        CompletedJob {
            boot_id: 1,
            job_id: 2,
            outcome: JobOutcome::Rebuild {
                disk: "d1".into(),
                guid: None,
                dev_path: "/dev/sde".into(),
                report: DataRebuildReport {
                    target: DiskRef::Data(1),
                    progress: Progress {
                        kind: OpKind::Rebuild,
                        unit: OpUnit::Bytes,
                        cursor: cursor_bytes,
                        total: 100 * 4096,
                        done,
                    },
                    read_errors: 0,
                },
            },
            terminal,
            duration_ms: 200,
            finished_at_unix_ms: 700,
        }
    }

    fn mk_verify(mismatched_bytes: u64, terminal: JobTerminalState) -> CompletedJob {
        let aborted = terminal.is_aborted();
        let done = terminal.is_ok();
        let total = 50 * 4096;
        CompletedJob {
            boot_id: 1,
            job_id: 3,
            outcome: JobOutcome::Verify {
                report: VerifyReport {
                    progress: Progress {
                        kind: OpKind::Verify,
                        unit: OpUnit::Bytes,
                        cursor: total,
                        total,
                        done,
                    },
                    clean_bytes: total - mismatched_bytes,
                    mismatched_bytes,
                    mismatches: Default::default(),
                    aborted,
                },
            },
            terminal,
            duration_ms: 80,
            finished_at_unix_ms: 800,
        }
    }

    fn mk_idle_clear(cleared: u64, terminal: JobTerminalState) -> CompletedJob {
        CompletedJob {
            boot_id: 1,
            job_id: 200 + cleared,
            outcome: JobOutcome::IdleClear {
                cleared_regions: cleared,
            },
            terminal,
            duration_ms: 5,
            finished_at_unix_ms: 900 + cleared,
        }
    }

    #[test]
    fn completed_job_helpers_and_serde_roundtrip() {
        let mut rebuild_with_read_err = mk_rebuild(100 * 4096, JobTerminalState::Succeeded);
        if let JobOutcome::Rebuild { ref mut report, .. } = rebuild_with_read_err.outcome {
            report.read_errors = 2;
        }
        let jobs = vec![
            mk_recovery(0),
            mk_recovery(3 * 4096),
            mk_rebuild(25 * 4096, JobTerminalState::Succeeded),
            mk_rebuild(10 * 4096, JobTerminalState::Cancelled),
            mk_rebuild(10 * 4096, JobTerminalState::Interrupted),
            mk_scrub(100, JobTerminalState::Cancelled),
            mk_verify(2 * 4096, JobTerminalState::Succeeded),
            mk_idle_clear(
                4,
                JobTerminalState::Failed {
                    message: "io error".into(),
                },
            ),
            rebuild_with_read_err,
        ];
        assert!(jobs[0].ok());
        assert!(!jobs[0].is_attention_worthy());
        assert!(jobs[1].is_attention_worthy());
        assert_eq!(jobs[2].bytes_rebuilt(), Some(25 * 4096));
        assert!(jobs[2].ok());
        assert!(!jobs[2].is_aborted());
        assert!(!jobs[2].is_failed());
        assert!(!jobs[2].is_attention_worthy());
        assert!(jobs[3].is_aborted());
        assert!(!jobs[3].is_failed());
        assert!(jobs[3].is_attention_worthy());
        assert!(jobs[4].is_aborted());
        assert!(jobs[4].is_attention_worthy());
        assert!(jobs[5].is_aborted());
        assert!(jobs[5].is_attention_worthy());
        assert!(jobs[6].is_attention_worthy());
        assert!(jobs[7].is_failed());
        assert_eq!(jobs[7].error_message(), Some("io error"));
        assert!(jobs[7].is_attention_worthy());
        assert_eq!(jobs[7].bytes_rebuilt(), None);
        assert!(jobs[8].ok());
        assert!(jobs[8].is_attention_worthy());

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
        h.push(mk_rebuild(100, JobTerminalState::Succeeded));
        h.push(mk_verify(0, JobTerminalState::Succeeded));
        // Push 10 scrubs interleaved with repeated idle clears.
        for i in 1..=10u64 {
            h.push(mk_idle_clear(i, JobTerminalState::Succeeded));
            h.push(mk_scrub(i, JobTerminalState::Succeeded));
        }
        h.push(mk_idle_clear(99, JobTerminalState::Succeeded));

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

        // Boot Resync, Rebuild, and Verify are ALL still preserved despite 10 scrubs + 11 idle clears!
        assert!(entries.iter().any(|j| j.kind() == OpKind::Resync));
        assert!(entries.iter().any(|j| j.kind() == OpKind::Rebuild));
        assert!(entries.iter().any(|j| j.kind() == OpKind::Verify));

        // ArrayStatus::last_job returns the newest entry for each OpKind.
        let st = ArrayStatus {
            array_name: "tank".into(),
            array_guid: Guid::ZERO,
            config_seqno: 1,
            state: ArrayState::Healthy,
            stats: ArrayStats::default(),
            dirty_regions: 0,
            members: Vec::new(),
            ops: Vec::new(),
            recent_jobs: h.snapshot(),
            region_size: 65536,
            parity_cover: 65536,
            metadata: MetadataStatus::default(),
            read_only: false,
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
        assert!(st.last_job(OpKind::Resync).is_some());
        assert!(st.last_job(OpKind::Rebuild).is_some());
        assert!(st.last_job(OpKind::Verify).is_some());
    }

    #[test]
    fn op_progress_helpers_and_roundtrip() {
        let op = OpProgress {
            boot_id: 77,
            job_id: 5,
            snapshot: LiveJobSnapshot::Verify(VerifyReport {
                progress: Progress {
                    kind: OpKind::Verify,
                    unit: OpUnit::Bytes,
                    cursor: 12 * 4096,
                    total: 100 * 4096,
                    done: false,
                },
                clean_bytes: 10 * 4096,
                mismatched_bytes: 2 * 4096,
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
        assert_eq!(op.handle(), JobHandle::new(OpKind::Verify, 77, 5));
        assert_eq!(op.progress().cursor, 12 * 4096);
        assert_eq!(op.mismatched_bytes(), Some(2 * 4096));
        assert_eq!(op.repaired_parity(), None);
        assert_eq!(op.read_errors(), None);

        let json = serde_json::to_string(&op).unwrap();
        let back: OpProgress = serde_json::from_str(&json).unwrap();
        assert_eq!(back, op);

        // Exact handle lookups reject mismatched boot_id, job_id, or kind.
        let completed = mk_scrub(7, JobTerminalState::Succeeded);
        let st = ArrayStatus {
            array_name: "tank".into(),
            array_guid: Guid::ZERO,
            config_seqno: 1,
            state: ArrayState::Healthy,
            stats: ArrayStats::default(),
            dirty_regions: 0,
            members: Vec::new(),
            ops: vec![op.clone()],
            recent_jobs: vec![completed.clone()],
            region_size: 65536,
            parity_cover: 65536,
            metadata: MetadataStatus::default(),
            read_only: false,
            intent_degraded_members: Vec::new(),
            warnings: Vec::new(),
        };
        assert_eq!(st.op_by_handle(op.handle()), Some(&op));
        assert_eq!(st.op_by_handle(JobHandle::new(OpKind::Verify, 78, 5)), None);
        assert_eq!(st.op_by_handle(JobHandle::new(OpKind::Verify, 77, 6)), None);
        assert_eq!(st.op_by_handle(JobHandle::new(OpKind::Scrub, 77, 5)), None);
        assert_eq!(st.job_by_handle(completed.handle()), Some(&completed));
        assert_eq!(
            st.job_by_handle(JobHandle::new(OpKind::Scrub, 2, completed.job_id)),
            None
        );
        assert_eq!(
            st.job_by_handle(JobHandle::new(OpKind::Scrub, 1, completed.job_id + 1)),
            None
        );

        // `poll_job` classifies Running, Completed, BootIdChanged, Superseded, and Missing.
        assert_eq!(
            st.poll_job(77, op.handle()),
            Ok(JobPollStatus::Running(&op))
        );
        assert_eq!(
            st.poll_job(1, completed.handle()),
            Ok(JobPollStatus::Completed(&completed))
        );
        assert_eq!(
            st.poll_job(78, op.handle()),
            Err(JobPollError::BootIdChanged {
                handle: op.handle(),
                observed_boot_id: 78,
            })
        );
        let superseded_handle = JobHandle::new(OpKind::Verify, 77, 4);
        assert_eq!(
            st.poll_job(77, superseded_handle),
            Err(JobPollError::Superseded {
                handle: superseded_handle,
                by_job_id: 5,
            })
        );
        let missing_handle = JobHandle::new(OpKind::Scrub, 1, 999);
        assert_eq!(
            st.poll_job(1, missing_handle),
            Err(JobPollError::Missing {
                handle: missing_handle,
            })
        );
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
                    disk: "data-0".into(),
                    guid: None,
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
                disk: "parity-0".into(),
                detail: "EIO".into(),
            },
            PoolWarning::ConfigMirrorDegraded {
                detail: "/mnt/usb/config.img: timed out".into(),
            },
            PoolWarning::UserRecoveryUnavailable,
            PoolWarning::ReadOnlyDirtyDegraded { dirty_regions: 3 },
            PoolWarning::ReadOnlyDirtyDegraded { dirty_regions: 0 },
        ];
        let wraw = serde_json::to_string(&warns).unwrap();
        assert_eq!(
            serde_json::from_str::<Vec<PoolWarning>>(&wraw).unwrap(),
            warns
        );

        // Exhaustive Display coverage for PoolWarning, StopPhaseKind, JobTerminalState.
        assert!(warns[0].to_string().contains("P=2"));
        assert_eq!(warns[1].to_string(), "intent degraded on parity-0: EIO");
        assert_eq!(
            warns[2].to_string(),
            "config mirror degraded: /mnt/usb/config.img: timed out"
        );
        assert!(warns[3].to_string().contains("UBLK_F_USER_RECOVERY"));
        assert!(warns[4].to_string().contains("3 dirty parity region(s)"));
        assert!(warns[5].to_string().contains("unclean parity intent log"));

        assert_eq!(StopPhaseKind::DrainingUblk.to_string(), "draining ublk");
        assert_eq!(StopPhaseKind::SettlingParity.to_string(), "settling parity");
        assert_eq!(
            StopPhaseKind::SyncingMetadata.to_string(),
            "syncing metadata"
        );
        assert_eq!(StopPhaseKind::RemovingLinks.to_string(), "removing links");
        assert_eq!(StopPhaseKind::Complete.to_string(), "complete");

        assert_eq!(JobTerminalState::Succeeded.to_string(), "succeeded");
        assert_eq!(JobTerminalState::Cancelled.to_string(), "cancelled");
        assert_eq!(JobTerminalState::Interrupted.to_string(), "interrupted");
        assert_eq!(
            JobTerminalState::Failed {
                message: "boom".into()
            }
            .to_string(),
            "failed: boom"
        );
    }

    #[test]
    fn array_status_needs_attention_and_outcome() {
        let mut st = ArrayStatus {
            array_name: "tank".into(),
            array_guid: Guid::ZERO,
            config_seqno: 1,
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
        };
        assert!(!st.needs_attention());
        assert_eq!(st.outcome(), StatusOutcome::Healthy);
        assert_eq!(st.outcome().code(), 0);

        st.warnings.push(PoolWarning::UserRecoveryUnavailable);
        assert!(st.needs_attention());
        assert_eq!(st.outcome(), StatusOutcome::NeedsAttention);
        assert_eq!(st.outcome().code(), 2);

        st.warnings.clear();
        st.recent_jobs.push(mk_idle_clear(
            0,
            JobTerminalState::Failed {
                message: "disk dead".into(),
            },
        ));
        assert!(st.needs_attention());
        assert_eq!(st.outcome(), StatusOutcome::NeedsAttention);

        // Replaced & cleanly rebuilt array: cumulative `stats` keeps retired
        // errors monotonically while active members have 0 errors -> Healthy (0).
        st.recent_jobs.clear();
        st.members = vec![
            MemberStatus {
                guid: Guid([0x11; 16]),
                role: MemberRole::Data,
                state: MemberState::Ok,
                dref: DiskRef::Data(0),
                dev_path: "/dev/sda".into(),
                health: DiskHealth::Healthy,
                size_bytes: 1 << 20,
                metrics: DiskMetrics::default(),
                slot: 0,
                failure_reason: None,
            },
            MemberStatus {
                guid: Guid([0x22; 16]),
                role: MemberRole::Parity,
                state: MemberState::Ok,
                dref: DiskRef::Parity(0),
                dev_path: "/dev/sdb".into(),
                health: DiskHealth::Healthy,
                size_bytes: 1 << 20,
                metrics: DiskMetrics::default(),
                slot: 0,
                failure_reason: None,
            },
        ];
        st.stats.read_errors = 4;
        st.stats.write_errors = 2;
        st.stats.intent_errors = 1;
        assert_eq!(st.active_member_errors(), (0, 0, 0));
        assert_eq!(st.retired_errors_total(), 7);
        assert!(!st.needs_attention());
        assert_eq!(st.outcome(), StatusOutcome::Healthy);

        // Active healthy member with transient IO error still warrants attention.
        st.members[0].metrics.read_errors = 1;
        st.members[1].metrics.intent_errors = 1;
        assert_eq!(st.active_member_errors(), (1, 0, 1));
        assert_eq!(st.retired_errors_total(), 5);
        assert!(st.needs_attention());
        assert_eq!(st.outcome(), StatusOutcome::NeedsAttention);

        // Retired count saturates cleanly at 0 if active ever exceeds cumulative stats.
        st.members[0].metrics.write_errors = 100;
        assert_eq!(st.retired_errors_total(), 0);
    }

    #[test]
    fn member_status_serializes_label_and_ignores_it_on_deserialize() {
        let m = MemberStatus {
            guid: Guid([0x33; 16]),
            role: MemberRole::Parity,
            state: MemberState::Ok,
            dref: DiskRef::Parity(1),
            dev_path: "/dev/sdb1".into(),
            health: DiskHealth::Healthy,
            size_bytes: 1 << 30,
            metrics: DiskMetrics::default(),
            slot: 2,
            failure_reason: None,
        };
        assert_eq!(m.label(), "parity-2");

        let mut val = serde_json::to_value(&m).unwrap();
        assert_eq!(val["label"], "parity-2");
        assert!(val.get("failure_reason").is_none());

        // Round-trip preserves MemberStatus identically.
        let back: MemberStatus = serde_json::from_value(val.clone()).unwrap();
        assert_eq!(back, m);

        // Tampered "label" on wire is ignored: (role, slot) remain authoritative.
        val["label"] = serde_json::json!("bogus-99");
        let back_tampered: MemberStatus = serde_json::from_value(val.clone()).unwrap();
        assert_eq!(back_tampered, m);
        assert_eq!(back_tampered.label(), "parity-2");

        // Legacy payload omitting "label" still deserializes cleanly.
        val.as_object_mut().unwrap().remove("label");
        let back_legacy: MemberStatus = serde_json::from_value(val).unwrap();
        assert_eq!(back_legacy, m);

        // ArrayStatus omitting `parity_cover` deserializes with default 0.
        let no_pcover = serde_json::json!({
            "array_name": "tank",
            "array_guid": Guid([0x11; 16]).to_hex(),
            "config_seqno": 1,
            "state": "healthy",
            "stats": ArrayStats::default(),
            "dirty_regions": 0,
            "members": [],
            "ops": [],
            "region_size": 16384
        });
        let st: ArrayStatus = serde_json::from_value(no_pcover).unwrap();
        assert_eq!(st.parity_cover, 0);
    }

    #[test]
    fn last_sweep_summary_extracts_scrub_and_verify_and_roundtrips() {
        let mut scrub_job = mk_scrub(4, JobTerminalState::Succeeded);
        if let JobOutcome::Scrub { ref mut report } = scrub_job.outcome {
            report.repaired_parity = 2;
            report.repaired_bytes = 8192;
        }
        let s = scrub_job.last_sweep_summary().expect("scrub summary");
        assert_eq!(s.op, OpKind::Scrub);
        assert_eq!(s.finished_at_unix_ms, scrub_job.finished_at_unix_ms);
        assert_eq!(s.clean_bytes, 4 * 4096);
        assert_eq!(s.repaired_parity, 2);
        assert_eq!(s.repaired_bytes, 8192);
        assert_eq!(s.mismatched_bytes, 0);
        assert_eq!(s.terminal, JobTerminalState::Succeeded);
        let raw = serde_json::to_string(&s).unwrap();
        assert_eq!(serde_json::from_str::<LastSweepSummary>(&raw).unwrap(), s);

        let verify_job = mk_verify(8192, JobTerminalState::Succeeded);
        let v = verify_job.last_sweep_summary().expect("verify summary");
        assert_eq!(v.op, OpKind::Verify);
        assert_eq!(v.mismatched_bytes, 8192);
        assert_eq!(v.repaired_parity, 0);
        assert_eq!(v.repaired_bytes, 0);

        assert_eq!(
            mk_rebuild(4096, JobTerminalState::Succeeded).last_sweep_summary(),
            None
        );
        assert_eq!(mk_recovery(0).last_sweep_summary(), None);
        assert_eq!(
            mk_idle_clear(1, JobTerminalState::Succeeded).last_sweep_summary(),
            None
        );
    }

    #[test]
    fn array_state_derive_keeps_syncing_healthy_and_resync_byte_progress_uses_exact_totals() {
        // Newly added parity (`MemberState::Syncing`, `DiskHealth::Syncing`) keeps array Healthy.
        assert_eq!(
            ArrayState::derive(
                false,
                [
                    (MemberState::Ok, DiskHealth::Healthy),
                    (MemberState::Syncing, DiskHealth::Syncing),
                ]
            ),
            ArrayState::Healthy
        );
        // Replaced parity (`MemberState::Failed` or `MemberState::Ok` + `DiskHealth::Syncing`)
        // keeps array Degraded until sync finishes and promotes.
        assert_eq!(
            ArrayState::derive(
                false,
                [
                    (MemberState::Ok, DiskHealth::Healthy),
                    (MemberState::Failed, DiskHealth::Syncing),
                ]
            ),
            ArrayState::Degraded
        );
        assert_eq!(
            ArrayState::derive(
                false,
                [
                    (MemberState::Ok, DiskHealth::Healthy),
                    (MemberState::Ok, DiskHealth::Syncing),
                ]
            ),
            ArrayState::Degraded
        );
        assert_eq!(
            ArrayState::derive(
                false,
                [
                    (MemberState::Failed, DiskHealth::Failed),
                    (MemberState::Syncing, DiskHealth::Syncing),
                ]
            ),
            ArrayState::Degraded
        );
        assert_eq!(
            ArrayState::derive(
                false,
                [
                    (MemberState::Failed, DiskHealth::Rebuilding),
                    (MemberState::Syncing, DiskHealth::Syncing),
                ]
            ),
            ArrayState::Rebuilding
        );
        assert_eq!(
            ArrayState::derive(
                true,
                [
                    (MemberState::Ok, DiskHealth::Healthy),
                    (MemberState::Syncing, DiskHealth::Syncing),
                ]
            ),
            ArrayState::Resyncing
        );

        let region_size = 1u64 << 30;
        let snap = LiveJobSnapshot::Resync(RecoveryReport {
            progress: Progress {
                kind: OpKind::Resync,
                unit: OpUnit::Regions,
                cursor: 0,
                total: 1,
                done: false,
            },
            bytes_rewritten: 13 << 20,
            unrecoverable_bytes: 0,
            total_bytes: 29 << 20,
            was_clean: false,
        });
        assert_eq!(snap.byte_progress(region_size), (13 << 20, 29 << 20));
        assert_eq!(snap.pct(), 44);

        // Healthy `Syncing` parity keeps `needs_attention() == false`, while
        // failed/aborted/read-error/failed-disk `SyncParity` completed jobs flag exit 2.
        let mut st = ArrayStatus {
            array_name: "tank".into(),
            array_guid: Guid::ZERO,
            config_seqno: 1,
            state: ArrayState::Healthy,
            stats: ArrayStats::default(),
            dirty_regions: 0,
            members: vec![MemberStatus {
                guid: Guid([0xaa; 16]),
                role: MemberRole::Parity,
                state: MemberState::Syncing,
                dref: DiskRef::Parity(1),
                dev_path: "/dev/sdb".into(),
                health: DiskHealth::Syncing,
                size_bytes: 1 << 30,
                metrics: DiskMetrics::default(),
                failure_reason: None,
                slot: 1,
            }],
            ops: Vec::new(),
            recent_jobs: Vec::new(),
            region_size,
            parity_cover: 29 << 20,
            metadata: MetadataStatus::default(),
            read_only: false,
            intent_degraded_members: Vec::new(),
            warnings: Vec::new(),
        };
        assert!(!st.needs_attention());

        let mk_sync_job = |terminal, read_errors, failed_disks| CompletedJob {
            boot_id: 1,
            job_id: 2,
            outcome: JobOutcome::SyncParity {
                disks: "parity-1".into(),
                guid: None,
                dev_path: None,
                report: ParitySyncReport {
                    progress: Progress {
                        kind: OpKind::SyncParity,
                        unit: OpUnit::Bytes,
                        cursor: 29 << 20,
                        total: 29 << 20,
                        done: true,
                    },
                    read_errors,
                    active_disks: 0,
                    promoted_disks: if failed_disks == 0 { 1 } else { 0 },
                    failed_disks,
                    active_slot_mask: 0,
                },
            },
            terminal,
            duration_ms: 100,
            finished_at_unix_ms: 0,
        };
        for bad in [
            mk_sync_job(
                JobTerminalState::Failed {
                    message: "eio".into(),
                },
                0,
                0,
            ),
            mk_sync_job(JobTerminalState::Interrupted, 0, 0),
            mk_sync_job(JobTerminalState::Succeeded, 1, 0),
            mk_sync_job(JobTerminalState::Succeeded, 0, 1),
        ] {
            st.recent_jobs = vec![bad];
            assert!(st.needs_attention());
        }
    }

    #[test]
    fn failure_reason_stop_phase_job_poll_error_and_member_display_strings() {
        assert_eq!(FailureReason::IoError.as_str(), "io_error");
        assert_eq!(FailureReason::AdminFail.as_str(), "admin_fail");
        assert_eq!(FailureReason::AbsentOnBoot.as_str(), "absent_on_boot");
        assert_eq!(FailureReason::ConfigFailed.as_str(), "config_failed");
        for reason in [
            FailureReason::IoError,
            FailureReason::AdminFail,
            FailureReason::AbsentOnBoot,
            FailureReason::ConfigFailed,
        ] {
            assert_eq!(reason.to_string(), reason.as_str());
        }

        assert_eq!(StopPhaseKind::DrainingUblk.as_str(), "draining_ublk");
        assert_eq!(StopPhaseKind::SettlingParity.as_str(), "settling_parity");
        assert_eq!(StopPhaseKind::SyncingMetadata.as_str(), "syncing_metadata");
        assert_eq!(StopPhaseKind::RemovingLinks.as_str(), "removing_links");
        assert_eq!(StopPhaseKind::Complete.as_str(), "complete");
        for (phase, expected_display) in [
            (StopPhaseKind::DrainingUblk, "draining ublk"),
            (StopPhaseKind::SettlingParity, "settling parity"),
            (StopPhaseKind::SyncingMetadata, "syncing metadata"),
            (StopPhaseKind::RemovingLinks, "removing links"),
            (StopPhaseKind::Complete, "complete"),
        ] {
            assert_eq!(phase.to_string(), expected_display);
        }

        assert_eq!(ArrayState::Healthy.to_string(), "healthy");
        assert_eq!(ArrayState::Degraded.to_string(), "degraded");
        assert_eq!(ArrayState::Rebuilding.to_string(), "rebuilding");
        assert_eq!(ArrayState::Resyncing.to_string(), "resyncing");

        let member = MemberStatus {
            guid: Guid([0x56; 16]),
            role: MemberRole::Data,
            state: MemberState::Ok,
            dref: DiskRef::Data(1),
            dev_path: "/dev/sda".into(),
            health: DiskHealth::Healthy,
            size_bytes: 4096,
            metrics: DiskMetrics::default(),
            slot: 1,
            failure_reason: None,
        };
        assert_eq!(member.display_name(), "data-1 (565656565656)");

        let handle = JobHandle::new(OpKind::Rebuild, 42, 7);
        let boot_changed = JobPollError::BootIdChanged {
            handle,
            observed_boot_id: 99,
        }
        .to_string();
        assert!(boot_changed.contains("rebuild"));
        assert!(boot_changed.contains("#7"));
        assert!(boot_changed.contains("42"));
        assert!(boot_changed.contains("99"));

        let superseded = JobPollError::Superseded {
            handle,
            by_job_id: 8,
        }
        .to_string();
        assert!(superseded.contains("rebuild"));
        assert!(superseded.contains("#7"));
        assert!(superseded.contains("#8"));

        let missing = JobPollError::Missing { handle }.to_string();
        assert!(missing.contains("rebuild"));
        assert!(missing.contains("#7"));
    }

    #[test]
    fn completed_job_typed_report_accessors_and_live_snapshot_pct_done_shortcut() {
        let scrub = mk_scrub(3, JobTerminalState::Succeeded);
        let verify = mk_verify(0, JobTerminalState::Succeeded);
        let resync = mk_recovery(0);
        let rebuild = mk_rebuild(12 * 4096, JobTerminalState::Succeeded);
        let sync_parity = CompletedJob {
            boot_id: 1,
            job_id: 4,
            outcome: JobOutcome::SyncParity {
                disks: "parity-1".into(),
                guid: None,
                dev_path: None,
                report: ParitySyncReport {
                    progress: Progress {
                        kind: OpKind::SyncParity,
                        unit: OpUnit::Bytes,
                        cursor: 8192,
                        total: 16384,
                        done: true,
                    },
                    read_errors: 1,
                    active_disks: 0,
                    promoted_disks: 1,
                    failed_disks: 0,
                    active_slot_mask: 0,
                },
            },
            terminal: JobTerminalState::Succeeded,
            duration_ms: 40,
            finished_at_unix_ms: 850,
        };
        let clear_ok = CompletedJob {
            boot_id: 1,
            job_id: 5,
            outcome: JobOutcome::Clear {
                disks: "data-2".into(),
                report: ClearReport {
                    progress: Progress {
                        kind: OpKind::Clear,
                        unit: OpUnit::Bytes,
                        cursor: 16384,
                        total: 16384,
                        done: true,
                    },
                    active_disks: 0,
                    promoted_disks: 1,
                    failed_disks: 0,
                },
            },
            terminal: JobTerminalState::Succeeded,
            duration_ms: 20,
            finished_at_unix_ms: 860,
        };
        let clear_failed_disk = CompletedJob {
            outcome: JobOutcome::Clear {
                disks: "data-2".into(),
                report: ClearReport {
                    progress: Progress {
                        kind: OpKind::Clear,
                        unit: OpUnit::Bytes,
                        cursor: 8192,
                        total: 16384,
                        done: true,
                    },
                    active_disks: 0,
                    promoted_disks: 0,
                    failed_disks: 1,
                },
            },
            ..clear_ok.clone()
        };
        let idle = mk_idle_clear(2, JobTerminalState::Succeeded);

        assert!(scrub.scrub_report().is_some());
        assert!(scrub.verify_report().is_none());
        assert!(scrub.recovery_report().is_none());
        assert!(scrub.data_rebuild_report().is_none());
        assert!(scrub.parity_sync_report().is_none());
        assert!(scrub.clear_report().is_none());

        assert!(verify.verify_report().is_some());
        assert!(verify.scrub_report().is_none());
        assert!(resync.recovery_report().is_some());
        assert!(resync.data_rebuild_report().is_none());
        assert!(rebuild.data_rebuild_report().is_some());
        assert!(rebuild.parity_sync_report().is_none());
        assert!(sync_parity.parity_sync_report().is_some());
        assert!(sync_parity.clear_report().is_none());
        assert_eq!(sync_parity.bytes_rebuilt(), Some(8192));
        assert_eq!(sync_parity.last_sweep_summary(), None);

        assert!(clear_ok.clear_report().is_some());
        assert!(clear_ok.recovery_report().is_none());
        assert_eq!(clear_ok.bytes_rebuilt(), None);
        assert_eq!(clear_ok.last_sweep_summary(), None);
        assert!(!clear_ok.is_attention_worthy());
        assert!(clear_failed_disk.is_attention_worthy());

        assert!(idle.scrub_report().is_none());
        assert!(idle.verify_report().is_none());
        assert!(idle.recovery_report().is_none());
        assert!(idle.data_rebuild_report().is_none());
        assert!(idle.parity_sync_report().is_none());
        assert!(idle.clear_report().is_none());

        // Done Resync with total_bytes > 0 shortcuts directly to 100% even if
        // rewritten + unrecoverable < total_bytes.
        let done_resync = LiveJobSnapshot::Resync(RecoveryReport {
            progress: Progress {
                kind: OpKind::Resync,
                unit: OpUnit::Regions,
                cursor: 1,
                total: 1,
                done: true,
            },
            bytes_rewritten: 4096,
            unrecoverable_bytes: 0,
            total_bytes: 65536,
            was_clean: false,
        });
        assert_eq!(done_resync.pct(), 100);
        assert_eq!(done_resync.byte_progress(65536), (4096, 65536));

        // OpProgress delegates byte_progress, pct, repaired_parity, and read_errors.
        let scrub_op = OpProgress {
            boot_id: 1,
            job_id: 10,
            snapshot: LiveJobSnapshot::Scrub(ScrubReport {
                progress: Progress {
                    kind: OpKind::Scrub,
                    unit: OpUnit::Bytes,
                    cursor: 4096,
                    total: 8192,
                    done: false,
                },
                clean_bytes: 4096,
                repaired_parity: 3,
                repaired_bytes: 4096,
                repairs: Default::default(),
                aborted: false,
            }),
            elapsed_ms: 100,
            rate: WindowedRate::default(),
            paused: false,
            cancellable: true,
        };
        assert_eq!(scrub_op.byte_progress(65536), (4096, 8192));
        assert_eq!(scrub_op.pct(), 50);
        assert_eq!(scrub_op.repaired_parity(), Some(3));
        assert_eq!(scrub_op.read_errors(), None);

        let sync_op = OpProgress {
            snapshot: LiveJobSnapshot::SyncParity(ParitySyncReport {
                progress: Progress {
                    kind: OpKind::SyncParity,
                    unit: OpUnit::Bytes,
                    cursor: 4096,
                    total: 16384,
                    done: false,
                },
                read_errors: 5,
                active_disks: 1,
                promoted_disks: 0,
                failed_disks: 0,
                active_slot_mask: 2,
            }),
            ..scrub_op
        };
        assert_eq!(sync_op.read_errors(), Some(5));
        assert_eq!(sync_op.repaired_parity(), None);
        assert_eq!(sync_op.pct(), 25);

        let rebuild_snap = LiveJobSnapshot::Rebuild(DataRebuildReport {
            target: DiskRef::Data(0),
            progress: Progress {
                kind: OpKind::Rebuild,
                unit: OpUnit::Bytes,
                cursor: 8192,
                total: 16384,
                done: false,
            },
            read_errors: 2,
        });
        assert_eq!(rebuild_snap.read_errors(), Some(2));
        assert_eq!(rebuild_snap.mismatched_bytes(), None);

        let clear_snap = LiveJobSnapshot::Clear(ClearReport {
            progress: Progress {
                kind: OpKind::Clear,
                unit: OpUnit::Bytes,
                cursor: 4096,
                total: 16384,
                done: false,
            },
            active_disks: 1,
            promoted_disks: 0,
            failed_disks: 0,
        });
        assert_eq!(clear_snap.kind(), OpKind::Clear);
        assert_eq!(clear_snap.pct(), 25);
        assert_eq!(clear_snap.byte_progress(65536), (4096, 16384));
    }

    #[test]
    fn array_and_member_display_state_classify_header_roles_clearing_and_active_vs_queued_sync() {
        let mk_member =
            |role: MemberRole, slot: u8, dref: DiskRef, state: MemberState, health: DiskHealth| {
                MemberStatus {
                    guid: Guid([slot + 1; 16]),
                    role,
                    state,
                    dref,
                    dev_path: String::new(),
                    health,
                    size_bytes: 4096,
                    metrics: DiskMetrics::default(),
                    slot,
                    failure_reason: None,
                }
            };

        let mut d0 = mk_member(
            MemberRole::Data,
            0,
            DiskRef::Data(0),
            MemberState::Failed,
            DiskHealth::Rebuilding,
        );
        let mut d1 = mk_member(
            MemberRole::Data,
            1,
            DiskRef::Data(1),
            MemberState::Clearing,
            DiskHealth::Clearing,
        );
        let mut d2 = mk_member(
            MemberRole::Data,
            2,
            DiskRef::Data(2),
            MemberState::Failed,
            DiskHealth::Failed,
        );
        d2.failure_reason = Some(FailureReason::IoError);
        let p0 = mk_member(
            MemberRole::Parity,
            0,
            DiskRef::Parity(0),
            MemberState::Syncing,
            DiskHealth::Syncing,
        );
        let p1 = mk_member(
            MemberRole::Parity,
            1,
            DiskRef::Parity(1),
            MemberState::Syncing,
            DiskHealth::Syncing,
        );
        let p2 = mk_member(
            MemberRole::Parity,
            2,
            DiskRef::Parity(2),
            MemberState::Ok,
            DiskHealth::Healthy,
        );
        assert_eq!(d0.role_label(), "data");
        assert_eq!(p0.role_label(), "parity-P");
        assert_eq!(p1.role_label(), "parity-Q");
        assert_eq!(p2.role_label(), "parity-R");
        assert!(d1.is_clearing());
        assert!(!d0.is_clearing());
        assert!(!p0.is_clearing());
        assert!(d0.has_config_failed_mismatch());
        assert!(!d2.has_config_failed_mismatch());

        let mut st = ArrayStatus {
            array_name: "tank".into(),
            array_guid: Guid::ZERO,
            config_seqno: 1,
            state: ArrayState::Rebuilding,
            stats: ArrayStats::default(),
            dirty_regions: 0,
            members: vec![
                d0.clone(),
                d1.clone(),
                d2.clone(),
                p0.clone(),
                p1.clone(),
                p2.clone(),
            ],
            ops: vec![
                OpProgress {
                    boot_id: 1,
                    job_id: 1,
                    snapshot: LiveJobSnapshot::Rebuild(DataRebuildReport {
                        target: DiskRef::Data(0),
                        progress: Progress {
                            kind: OpKind::Rebuild,
                            unit: OpUnit::Bytes,
                            cursor: 37,
                            total: 100,
                            done: false,
                        },
                        read_errors: 0,
                    }),
                    elapsed_ms: 100,
                    rate: WindowedRate::default(),
                    paused: true,
                    cancellable: true,
                },
                OpProgress {
                    boot_id: 1,
                    job_id: 2,
                    snapshot: LiveJobSnapshot::Clear(ClearReport {
                        progress: Progress {
                            kind: OpKind::Clear,
                            unit: OpUnit::Bytes,
                            cursor: 50,
                            total: 100,
                            done: false,
                        },
                        active_disks: 1,
                        promoted_disks: 0,
                        failed_disks: 0,
                    }),
                    elapsed_ms: 100,
                    rate: WindowedRate::default(),
                    paused: false,
                    cancellable: false,
                },
            ],
            recent_jobs: Vec::new(),
            region_size: 65536,
            parity_cover: 65536,
            metadata: MetadataStatus::default(),
            read_only: false,
            intent_degraded_members: Vec::new(),
            warnings: Vec::new(),
        };

        assert_eq!(st.data_parity_counts(), (3, 3));
        assert!(st.has_failed_member());
        assert_eq!(st.display_state(), ArrayDisplayState::RebuildingDegraded);
        assert_eq!(st.display_state().label(), "rebuilding (degraded)");
        assert_eq!(
            d0.display_state(&st),
            MemberDisplayState::Rebuilding {
                pct: Some(37),
                paused: true
            }
        );
        assert_eq!(
            st.member_display_state(&d1),
            MemberDisplayState::Clearing(Some(50))
        );
        assert_eq!(
            st.member_display_state(&d2),
            MemberDisplayState::Failed(Some(FailureReason::IoError))
        );
        // Syncing parity queued behind active Rebuild.
        assert_eq!(
            st.member_display_state(&p0),
            MemberDisplayState::SyncingQueued
        );
        assert_eq!(
            st.member_display_state(&p1),
            MemberDisplayState::SyncingQueued
        );
        assert_eq!(st.member_display_state(&p2), MemberDisplayState::Healthy);

        // Replace ops with SyncParity targeting only parity-0 (mask bit 0).
        st.ops = vec![OpProgress {
            boot_id: 1,
            job_id: 3,
            snapshot: LiveJobSnapshot::SyncParity(ParitySyncReport {
                progress: Progress {
                    kind: OpKind::SyncParity,
                    unit: OpUnit::Bytes,
                    cursor: 42,
                    total: 100,
                    done: false,
                },
                read_errors: 0,
                active_disks: 1,
                promoted_disks: 0,
                failed_disks: 0,
                active_slot_mask: 1 << 0,
            }),
            elapsed_ms: 100,
            rate: WindowedRate::default(),
            paused: false,
            cancellable: true,
        }];
        assert_eq!(
            st.member_display_state(&p0),
            MemberDisplayState::SyncingActive {
                pct: 42,
                paused: false
            }
        );
        assert_eq!(
            st.member_display_state(&p1),
            MemberDisplayState::SyncingQueued
        );

        // No active ops -> SyncingIdle, Clearing(None), Rebuilding(None).
        st.ops.clear();
        assert_eq!(
            st.member_display_state(&p0),
            MemberDisplayState::SyncingIdle
        );
        assert_eq!(
            st.member_display_state(&d0),
            MemberDisplayState::Rebuilding {
                pct: None,
                paused: false
            }
        );
        assert_eq!(
            st.member_display_state(&d1),
            MemberDisplayState::Clearing(None)
        );

        // Healthy with warnings vs clean Healthy.
        d0.health = DiskHealth::Healthy;
        d0.state = MemberState::Ok;
        d1.health = DiskHealth::ClearingFailed;
        assert!(d1.is_clearing());
        assert_eq!(
            st.member_display_state(&d1),
            MemberDisplayState::ClearingFailed
        );
        st.members = vec![d0, p2];
        st.state = ArrayState::Healthy;
        assert!(!st.has_failed_member());
        assert_eq!(st.display_state(), ArrayDisplayState::Healthy);
        st.warnings.push(PoolWarning::UserRecoveryUnavailable);
        assert_eq!(st.display_state(), ArrayDisplayState::HealthyWarnings);
        assert_eq!(st.display_state().label(), "healthy (warnings)");
    }
}
