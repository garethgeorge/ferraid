//! Control-plane RPC Protocol v2: versioned NDJSON wire envelopes, Ring-1/2/3
//! requests and responses, unified two-step `ActionPlan -> Execute` guard
//! schemas, compact high-frequency [`MetricsTick`] payloads, and
//! [`StreamFrame`] streaming frames (Design 02 §4.1–§4.3).
//!
//! Strictly pure (zero wall clock, zero `std::fs`, zero `spawn`, zero
//! `dyn Trait`).

use serde::{Deserialize, Serialize};

pub use crate::status::{
    ArrayEvent, ArrayState, ArrayStatus, EventKind, FailureReason, IdleClearSummary,
    LiveJobSnapshot, MemberStatus, MetadataStatus, OpProgress, PoolWarning, RebuildSummary,
    RecoverySummary, ScrubSummary, Severity, StatusInfo, VdevMount, VdevStatus, VerifySummary,
    WindowedRate,
};
pub use crate::telemetry::{ArrayLiveTotals, DiskLiveRates, DiskOsSnapshot, LatencyHist};
use ferraid_core::array::OpKind;
use ferraid_core::meta::{Guid, MetadataMode, ParityScheme};

/// Current control-plane wire protocol version (Design 02 §4.1).
pub const PROTOCOL_VERSION: u32 = 2;

/// Minimal header decoded BEFORE payload deserialization so version mismatches
/// immediately return [`RpcErrorCode::UnsupportedVersion`] without attempting
/// to parse unknown request variants.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
pub struct WireHeader {
    pub protocol_version: u32,
    #[serde(default)]
    pub id: Option<u64>,
}

/// Versioned NDJSON request envelope sent by CLI / WebUI clients.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WireRequest {
    pub protocol_version: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub id: Option<u64>,
    #[serde(flatten)]
    pub req: RpcRequest,
}

impl WireRequest {
    /// Wrap `req` in a current-version [`WireRequest`] envelope.
    pub fn new(req: RpcRequest) -> Self {
        Self {
            protocol_version: PROTOCOL_VERSION,
            id: None,
            req,
        }
    }

    /// Wrap `req` in a current-version [`WireRequest`] with correlation `id`.
    pub fn with_id(id: u64, req: RpcRequest) -> Self {
        Self {
            protocol_version: PROTOCOL_VERSION,
            id: Some(id),
            req,
        }
    }
}

/// Versioned NDJSON single-reply response envelope returned by pool/admin sockets.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WireResponse {
    pub protocol_version: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub id: Option<u64>,
    #[serde(flatten)]
    pub resp: RpcResponse,
}

impl WireResponse {
    /// Wrap `resp` in a current-version [`WireResponse`] envelope.
    pub fn new(id: Option<u64>, resp: RpcResponse) -> Self {
        Self {
            protocol_version: PROTOCOL_VERSION,
            id,
            resp,
        }
    }
}

/// Structured error code carried on [`RpcResponse::Error`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RpcErrorCode {
    InvalidRequest,
    PermissionDenied,
    UnsupportedVersion,
    NotFound,
    AlreadyRunning,
    Conflict,
    InvalidState,
    IoError,
    Internal,
}

/// Cooperative background job control actions (`RpcRequest::JobControl`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum JobAction {
    Cancel,
    Pause,
    Resume,
}

/// Lifecycle phases streamed during mount-aware phased `Stop`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StopPhaseKind {
    DrainingUblk,
    SettlingParity,
    SyncingMetadata,
    RemovingLinks,
    Complete,
}

/// Structured conflict reason returned with [`RpcResponse::Conflict`] (CLI exit
/// code `3` / HTTP `409`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "reason", rename_all = "snake_case")]
pub enum ConflictReason {
    MountedVdevs {
        vdevs: Vec<(String, Vec<VdevMount>)>,
    },
    PoolLocked {
        holder_pid: Option<u32>,
    },
    StalePlan {
        expected: String,
        current: String,
    },
    PlanExpired,
    ForeignPoolNotImported {
        pool_guid: Guid,
    },
    UnverifiedNonraidPool,
}

/// Specification for Ring-3 `PlanAction::PoolCreate`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PoolCreateSpec {
    pub pool: String,
    pub data: Vec<String>,
    pub parity: Vec<String>,
    #[serde(default)]
    pub metadata_mode: MetadataMode,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub meta_dir: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub config_backups: Vec<String>,
    #[serde(default)]
    pub raw: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub granule_size: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub region_size: Option<u64>,
}

/// Specification for Ring-3 `PlanAction::NonraidImport`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NonraidImportSpec {
    pub pool: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub super_path: Option<String>,
    #[serde(default)]
    pub from_nmdctl: bool,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub slots: Vec<(u32, String)>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub meta_dir: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub config_backups: Vec<String>,
}

/// Every destructive, geometry-changing, or potentially surprising action
/// routed through the shared two-step `ActionPlan -> Execute` guard.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum PlanAction {
    // Ring 2 (online on pool.sock)
    PoolRename {
        new_name: String,
    },
    DiskFail {
        disk: String,
    },
    DiskReplace {
        disk: String,
        new_dev: String,
    },
    DiskReattach {
        disk: String,
    },
    DiskRename {
        disk: String,
        new_name: String,
    },

    // Ring 3 (offline / host on admin.sock or direct CLI)
    PoolCreate(PoolCreateSpec),
    PoolImport {
        pool_or_guid: String,
        #[serde(default)]
        assume_clean: bool,
    },
    PoolRecover {
        pool: String,
    },
    DiskAdd {
        pool: String,
        devices: Vec<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        zeroed_slot: Option<u32>,
    },
    DiskRemove {
        pool: String,
        disk: String,
        #[serde(default)]
        wipe: bool,
    },
    DiskWipe {
        devices: Vec<String>,
    },
    DiskRebind {
        pool: String,
        disk: String,
        dev: String,
    },
    NonraidImport(NonraidImportSpec),
    NonraidConvert {
        pool: String,
    },
}

impl PlanAction {
    /// True for Ring-2 online actions served on `pool.sock`.
    pub const fn is_online(&self) -> bool {
        matches!(
            self,
            PlanAction::PoolRename { .. }
                | PlanAction::DiskFail { .. }
                | PlanAction::DiskReplace { .. }
                | PlanAction::DiskReattach { .. }
                | PlanAction::DiskRename { .. }
        )
    }
}

/// Explicit operator safety confirmations required by an [`ActionPlan`] and
/// echoed back on `RpcRequest::Execute`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ConfirmFlags {
    #[serde(default)]
    pub adopt: bool,
    #[serde(default)]
    pub force: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub confirm_pool: Option<String>,
}

/// Structured operator-facing impact item computed during `Plan`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "impact", rename_all = "snake_case")]
pub enum PlanImpact {
    DestroysData {
        device: String,
        detail: String,
    },
    ForeignSignature {
        device: String,
        signature: String,
    },
    AdoptsExistingData {
        device: String,
        fstype: Option<String>,
    },
    MountedVdev {
        vdev: String,
        mounts: Vec<VdevMount>,
    },
    FullParityResync {
        bytes: u64,
    },
    DegradesRedundancy {
        remaining_fault_tolerance: u32,
    },
    SingleConfigCopyWarning {
        parity_count: usize,
    },
    OneWayConversion {
        from: ParityScheme,
        to: ParityScheme,
    },
}

/// Result of Phase 1 (`RpcRequest::Plan`), carrying an anti-TOCTOU
/// `plan_token` bound to `target_fingerprint` and required safety flags.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ActionPlan {
    /// Hex SHA-256 over canonical action + target_fingerprint + config_seqno + nonce.
    pub plan_token: String,
    /// Plan lifetime in seconds (default 120 s).
    pub ttl_secs: u64,
    /// Human-readable one-line summary of the planned mutation.
    pub summary: String,
    /// Deterministic SHA-256 fingerprint over sorted device identities + `config_seqno`.
    pub target_fingerprint: String,
    /// Structured impacts to present to the operator before execution.
    pub impacts: Vec<PlanImpact>,
    /// Minimum confirmation flags required to execute this plan.
    pub required_confirmations: ConfirmFlags,
}

/// One discovered pool entry returned in [`SystemScanResult`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScannedPool {
    pub pool_name: String,
    pub pool_guid: Guid,
    pub config_seqno: u64,
    pub metadata_mode: MetadataMode,
    pub parity_scheme: ParityScheme,
    pub local: bool,
    pub member_count: usize,
    pub found_members: usize,
}

/// One discovered block device returned in [`SystemScanResult`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScannedDevice {
    pub path: String,
    pub size_bytes: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub serial: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub signatures: Vec<String>,
    #[serde(default)]
    pub in_use: bool,
}

/// Result of Ring-3 `RpcRequest::ScanSystem`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SystemScanResult {
    pub pools: Vec<ScannedPool>,
    pub devices: Vec<ScannedDevice>,
}

fn is_zero_u64(v: &u64) -> bool {
    *v == 0
}

fn is_zero_u32(v: &u32) -> bool {
    *v == 0
}

fn is_default_rates(r: &DiskLiveRates) -> bool {
    *r == DiskLiveRates::default()
}

fn is_default_totals(t: &ArrayLiveTotals) -> bool {
    *t == ArrayLiveTotals::default()
}

mod compact_rates {
    use super::DiskLiveRates;
    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    #[derive(Deserialize)]
    #[serde(untagged)]
    enum RatesWire {
        /// Compact 8-element positional array:
        /// `[read_iops, write_iops, read_bps, write_bps, read_p50_us, read_p99_us, write_p50_us, write_p99_us]`
        Tuple(
            u64,
            u64,
            u64,
            u64,
            Option<u64>,
            Option<u64>,
            Option<u64>,
            Option<u64>,
        ),
        /// Named object form (accepted for backward/manual JSON compatibility).
        Object {
            #[serde(default)]
            read_iops: u64,
            #[serde(default)]
            write_iops: u64,
            #[serde(default)]
            read_bps: u64,
            #[serde(default)]
            write_bps: u64,
            #[serde(default)]
            read_p50_us: Option<u64>,
            #[serde(default)]
            read_p99_us: Option<u64>,
            #[serde(default)]
            write_p50_us: Option<u64>,
            #[serde(default)]
            write_p99_us: Option<u64>,
        },
    }

    pub fn serialize<S: Serializer>(v: &DiskLiveRates, s: S) -> Result<S::Ok, S::Error> {
        (
            v.read_iops,
            v.write_iops,
            v.read_bps,
            v.write_bps,
            v.read_p50_us,
            v.read_p99_us,
            v.write_p50_us,
            v.write_p99_us,
        )
            .serialize(s)
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<DiskLiveRates, D::Error> {
        match RatesWire::deserialize(d)? {
            RatesWire::Tuple(
                read_iops,
                write_iops,
                read_bps,
                write_bps,
                read_p50_us,
                read_p99_us,
                write_p50_us,
                write_p99_us,
            ) => Ok(DiskLiveRates {
                read_iops,
                write_iops,
                read_bps,
                write_bps,
                read_p50_us,
                read_p99_us,
                write_p50_us,
                write_p99_us,
            }),
            RatesWire::Object {
                read_iops,
                write_iops,
                read_bps,
                write_bps,
                read_p50_us,
                read_p99_us,
                write_p50_us,
                write_p99_us,
            } => Ok(DiskLiveRates {
                read_iops,
                write_iops,
                read_bps,
                write_bps,
                read_p50_us,
                read_p99_us,
                write_p50_us,
                write_p99_us,
            }),
        }
    }
}

mod compact_totals {
    use super::{ArrayLiveTotals, is_zero_u64};
    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    #[derive(Serialize, Deserialize)]
    struct CompactArrayLiveTotals {
        #[serde(default, skip_serializing_if = "is_zero_u64")]
        guest_read_iops: u64,
        #[serde(default, skip_serializing_if = "is_zero_u64")]
        guest_write_iops: u64,
        #[serde(default, skip_serializing_if = "is_zero_u64")]
        guest_read_bps: u64,
        #[serde(default, skip_serializing_if = "is_zero_u64")]
        guest_write_bps: u64,
        #[serde(default, skip_serializing_if = "is_zero_u64")]
        dev_read_iops: u64,
        #[serde(default, skip_serializing_if = "is_zero_u64")]
        dev_write_iops: u64,
        #[serde(default, skip_serializing_if = "is_zero_u64")]
        dev_read_bps: u64,
        #[serde(default, skip_serializing_if = "is_zero_u64")]
        dev_write_bps: u64,
        #[serde(default, skip_serializing_if = "is_zero_u64")]
        intent_writes_per_sec: u64,
        #[serde(default, skip_serializing_if = "is_zero_u64")]
        intent_bps: u64,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        write_amp_x100: Option<u32>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        guest_p50_us: Option<u64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        guest_p99_us: Option<u64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        dev_p50_us: Option<u64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        dev_p99_us: Option<u64>,
    }

    pub fn serialize<S: Serializer>(v: &ArrayLiveTotals, s: S) -> Result<S::Ok, S::Error> {
        CompactArrayLiveTotals {
            guest_read_iops: v.guest_read_iops,
            guest_write_iops: v.guest_write_iops,
            guest_read_bps: v.guest_read_bps,
            guest_write_bps: v.guest_write_bps,
            dev_read_iops: v.dev_read_iops,
            dev_write_iops: v.dev_write_iops,
            dev_read_bps: v.dev_read_bps,
            dev_write_bps: v.dev_write_bps,
            intent_writes_per_sec: v.intent_writes_per_sec,
            intent_bps: v.intent_bps,
            write_amp_x100: v.write_amp_x100,
            guest_p50_us: v.guest_p50_us,
            guest_p99_us: v.guest_p99_us,
            dev_p50_us: v.dev_p50_us,
            dev_p99_us: v.dev_p99_us,
        }
        .serialize(s)
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<ArrayLiveTotals, D::Error> {
        let c = CompactArrayLiveTotals::deserialize(d)?;
        Ok(ArrayLiveTotals {
            guest_read_iops: c.guest_read_iops,
            guest_write_iops: c.guest_write_iops,
            guest_read_bps: c.guest_read_bps,
            guest_write_bps: c.guest_write_bps,
            dev_read_iops: c.dev_read_iops,
            dev_write_iops: c.dev_write_iops,
            dev_read_bps: c.dev_read_bps,
            dev_write_bps: c.dev_write_bps,
            intent_writes_per_sec: c.intent_writes_per_sec,
            intent_bps: c.intent_bps,
            write_amp_x100: c.write_amp_x100,
            guest_p50_us: c.guest_p50_us,
            guest_p99_us: c.guest_p99_us,
            dev_p50_us: c.dev_p50_us,
            dev_p99_us: c.dev_p99_us,
        })
    }
}

/// Compact per-disk telemetry sample carried inside [`MetricsTick`] (zero
/// static strings; omits zero/`None` fields on the wire to keep 16-disk ticks
/// under 2 KiB).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DiskTickSample {
    /// Index into `StatusInfo.status.members` (stable for a given `config_seqno`).
    pub member_idx: u16,
    #[serde(default, skip_serializing_if = "is_zero_u32")]
    pub inflight: u32,
    #[serde(
        default,
        skip_serializing_if = "is_default_rates",
        with = "compact_rates"
    )]
    pub rates: DiskLiveRates,
    #[serde(default, skip_serializing_if = "is_zero_u64")]
    pub intent_writes_per_sec: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub intent_p99_us: Option<u64>,
    #[serde(default, skip_serializing_if = "is_zero_u64")]
    pub read_errors: u64,
    #[serde(default, skip_serializing_if = "is_zero_u64")]
    pub write_errors: u64,
    #[serde(default, skip_serializing_if = "is_zero_u64")]
    pub intent_errors: u64,
}

/// Compact per-vdev telemetry sample carried inside [`MetricsTick`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VdevTickSample {
    /// Index into `StatusInfo.vdevs`.
    pub vdev_idx: u16,
    #[serde(
        default,
        skip_serializing_if = "is_default_rates",
        with = "compact_rates"
    )]
    pub guest_rates: DiskLiveRates,
}

/// Lightweight real-time telemetry frame (~1–2 KiB JSON) emitted at 500–1000 ms
/// cadence on `Subscribe` streams. Contains zero static strings (device paths,
/// GUIDs, mount tables).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MetricsTick {
    pub uptime_ms: u64,
    pub config_seqno: u64,
    #[serde(default, skip_serializing_if = "is_zero_u64")]
    pub dirty_regions: u64,
    #[serde(
        default,
        skip_serializing_if = "is_default_totals",
        with = "compact_totals"
    )]
    pub array_totals: ArrayLiveTotals,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub disks: Vec<DiskTickSample>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub vdevs: Vec<VdevTickSample>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub ops: Vec<OpProgress>,
}

/// NDJSON frames emitted on streaming connections (`Subscribe` and phased `Stop`).
#[allow(clippy::large_enum_variant)]
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "frame", rename_all = "snake_case")]
pub enum StreamFrame {
    Snapshot(Box<StatusInfo>),
    MetricsTick(MetricsTick),
    Event(ArrayEvent),
    StopPhase {
        phase: StopPhaseKind,
        detail: String,
    },
    Lagged {
        skipped_events: u64,
    },
    Done {
        exit_code: u8,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        message: Option<String>,
    },
}

/// Control-plane requests sent over `pool.sock` (Ring 1 & Ring 2) and
/// `admin.sock` (Ring 3).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum RpcRequest {
    // --- Ring 1: ReadOnly (pool.sock) ---
    Ping,
    Status,
    Events {
        #[serde(default)]
        since_seq: Option<u64>,
        #[serde(default)]
        limit: Option<usize>,
    },
    Subscribe {
        #[serde(default)]
        since_event_seq: Option<u64>,
        /// Compact high-frequency telemetry tick cadence in ms (recommended
        /// 500..=1000 ms; clamped to >= 250 ms). `None` disables ticks.
        #[serde(default)]
        metrics_interval_ms: Option<u64>,
        /// Full `StatusInfo` resync cadence in ms (e.g. 5000..=10000 ms).
        #[serde(default)]
        status_interval_ms: Option<u64>,
    },

    // --- Ring 2: Online Admin (pool.sock) ---
    Scrub {
        #[serde(default)]
        verify_only: bool,
    },
    JobControl {
        #[serde(rename = "target_op")]
        op: OpKind,
        action: JobAction,
    },
    Stop {
        #[serde(default)]
        force: bool,
        #[serde(default)]
        timeout_ms: u64,
    },

    // --- Unified Two-Step Guard (Ring 2 on pool.sock, Ring 3 on admin.sock) ---
    Plan {
        action: PlanAction,
    },
    Execute {
        plan_token: String,
        #[serde(default)]
        confirm: ConfirmFlags,
    },

    // --- Ring 3: Host / Stopped-Pool Admin (admin.sock only) ---
    ScanSystem,
    StartPool {
        pool: String,
        #[serde(default)]
        allow_degraded: bool,
        #[serde(default)]
        read_only: bool,
    },
}

impl RpcRequest {
    /// True if this request is permitted for Ring-1 `PeerRole::ReadOnly` peers.
    pub const fn is_read_only(&self) -> bool {
        matches!(
            self,
            RpcRequest::Ping
                | RpcRequest::Status
                | RpcRequest::Events { .. }
                | RpcRequest::Subscribe { .. }
        )
    }
}

/// Single-reply control-plane responses.
#[allow(clippy::large_enum_variant)]
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "status", content = "payload", rename_all = "snake_case")]
pub enum RpcResponse {
    Pong,
    Status(StatusInfo),
    Events {
        events: Vec<ArrayEvent>,
        latest_seq: u64,
    },
    Plan(ActionPlan),
    Accepted {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        job: Option<OpKind>,
    },
    Ok,
    SystemScan(SystemScanResult),
    Conflict(ConflictReason),
    Error {
        code: RpcErrorCode,
        message: String,
    },
}

#[cfg(test)]
mod tests {
    use super::*;
    use ferraid_core::array::ArrayStats;

    fn sample_status_info() -> StatusInfo {
        StatusInfo {
            version: "0.1.0".into(),
            pid: 4120,
            boot_id: 1734087325001,
            uptime_secs: 42,
            status: ArrayStatus {
                array_name: "tank".into(),
                array_guid: Guid([0xAA; 32]),
                config_seqno: 7,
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
                parity_cover: 1 << 20,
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
            array_totals: ArrayLiveTotals::default(),
            disk_os: Vec::new(),
            vdevs: vec![VdevStatus {
                name: "d0".into(),
                dev_id: 0,
                bdev_path: "/dev/ublkb0".into(),
                symlink_path: Some("/dev/disk/by-ferraid/tank/d0".into()),
                size_bytes: 1 << 20,
                mounts: vec![VdevMount {
                    mountpoint: "/mnt/d0".into(),
                    fstype: "xfs".into(),
                    read_only: false,
                    source: "/dev/ublkb0".into(),
                }],
                guest_lat: LatencyHist::default(),
                guest_rates: DiskLiveRates::default(),
            }],
            recent_events: Vec::new(),
        }
    }

    #[test]
    fn wire_request_all_variants_roundtrip_and_version_header() {
        let requests = vec![
            RpcRequest::Ping,
            RpcRequest::Status,
            RpcRequest::Events {
                since_seq: Some(10),
                limit: Some(50),
            },
            RpcRequest::Subscribe {
                since_event_seq: Some(3),
                metrics_interval_ms: Some(500),
                status_interval_ms: Some(10_000),
            },
            RpcRequest::Scrub { verify_only: false },
            RpcRequest::Scrub { verify_only: true },
            RpcRequest::JobControl {
                op: OpKind::Scrub,
                action: JobAction::Pause,
            },
            RpcRequest::Stop {
                force: true,
                timeout_ms: 30_000,
            },
            RpcRequest::Plan {
                action: PlanAction::DiskReplace {
                    disk: "d1".into(),
                    new_dev: "/dev/sde".into(),
                },
            },
            RpcRequest::Plan {
                action: PlanAction::PoolRename {
                    new_name: "vault".into(),
                },
            },
            RpcRequest::Plan {
                action: PlanAction::PoolCreate(PoolCreateSpec {
                    pool: "tank".into(),
                    data: vec!["/dev/sda".into()],
                    parity: vec!["/dev/sdb".into()],
                    metadata_mode: MetadataMode::ParityMeta,
                    meta_dir: None,
                    config_backups: Vec::new(),
                    raw: false,
                    granule_size: Some(4096),
                    region_size: Some(65536),
                }),
            },
            RpcRequest::Plan {
                action: PlanAction::NonraidImport(NonraidImportSpec {
                    pool: "media".into(),
                    super_path: Some("/boot/config/super.dat".into()),
                    from_nmdctl: false,
                    slots: vec![(0, "/dev/sda".into()), (1, "/dev/sdb".into())],
                    meta_dir: None,
                    config_backups: Vec::new(),
                }),
            },
            RpcRequest::Execute {
                plan_token: "deadbeef".into(),
                confirm: ConfirmFlags {
                    adopt: true,
                    force: false,
                    confirm_pool: Some("tank".into()),
                },
            },
            RpcRequest::ScanSystem,
            RpcRequest::StartPool {
                pool: "tank".into(),
                allow_degraded: true,
                read_only: false,
            },
        ];

        for (i, req) in requests.into_iter().enumerate() {
            let wire = WireRequest::with_id(i as u64, req);
            let json = serde_json::to_string(&wire).unwrap();
            let hdr: WireHeader = serde_json::from_str(&json).unwrap();
            assert_eq!(hdr.protocol_version, PROTOCOL_VERSION);
            assert_eq!(hdr.id, Some(i as u64));
            let parsed: WireRequest = serde_json::from_str(&json).unwrap();
            assert_eq!(parsed.protocol_version, PROTOCOL_VERSION);
            assert_eq!(parsed.id, Some(i as u64));
        }

        // Future unknown version decodes WireHeader cleanly without failing on payload.
        let future = r#"{"protocol_version":99,"id":7,"op":"future_rpc","foo":123}"#;
        let hdr: WireHeader = serde_json::from_str(future).unwrap();
        assert_eq!(hdr.protocol_version, 99);
        assert_eq!(hdr.id, Some(7));
    }

    #[test]
    fn wire_response_and_stream_frames_roundtrip() {
        let info = sample_status_info();
        let responses = vec![
            RpcResponse::Pong,
            RpcResponse::Status(info.clone()),
            RpcResponse::Events {
                events: vec![ArrayEvent {
                    seq: 1,
                    boot_id: 100,
                    timestamp_unix_ms: 200,
                    uptime_ms: 5,
                    severity: Severity::Info,
                    kind: EventKind::WorkerRecovered {
                        reattached_vdevs: 2,
                    },
                }],
                latest_seq: 1,
            },
            RpcResponse::Plan(ActionPlan {
                plan_token: "abc123".into(),
                ttl_secs: 120,
                summary: "replace d1".into(),
                target_fingerprint: "fp".into(),
                impacts: vec![
                    PlanImpact::DestroysData {
                        device: "/dev/sde".into(),
                        detail: "rebuilt".into(),
                    },
                    PlanImpact::OneWayConversion {
                        from: ParityScheme::NonraidPq,
                        to: ParityScheme::Native,
                    },
                ],
                required_confirmations: ConfirmFlags {
                    adopt: false,
                    force: true,
                    confirm_pool: None,
                },
            }),
            RpcResponse::Accepted {
                job: Some(OpKind::Rebuild),
            },
            RpcResponse::Ok,
            RpcResponse::SystemScan(SystemScanResult::default()),
            RpcResponse::Conflict(ConflictReason::PlanExpired),
            RpcResponse::Conflict(ConflictReason::MountedVdevs {
                vdevs: vec![(
                    "d0".into(),
                    vec![VdevMount {
                        mountpoint: "/mnt/d0".into(),
                        fstype: "xfs".into(),
                        read_only: false,
                        source: "/dev/ublkb0".into(),
                    }],
                )],
            }),
            RpcResponse::Conflict(ConflictReason::StalePlan {
                expected: "aaa".into(),
                current: "bbb".into(),
            }),
            RpcResponse::Error {
                code: RpcErrorCode::UnsupportedVersion,
                message: "bad version".into(),
            },
        ];

        for (i, resp) in responses.into_iter().enumerate() {
            let wire = WireResponse::new(Some(i as u64), resp);
            let json = serde_json::to_string(&wire).unwrap();
            let parsed: WireResponse = serde_json::from_str(&json).unwrap();
            assert_eq!(parsed.protocol_version, PROTOCOL_VERSION);
            assert_eq!(parsed.id, Some(i as u64));
        }

        let frames = vec![
            StreamFrame::Snapshot(Box::new(info)),
            StreamFrame::MetricsTick(MetricsTick {
                uptime_ms: 5000,
                config_seqno: 7,
                dirty_regions: 2,
                array_totals: ArrayLiveTotals::default(),
                disks: vec![DiskTickSample {
                    member_idx: 0,
                    inflight: 1,
                    rates: DiskLiveRates::default(),
                    intent_writes_per_sec: 0,
                    intent_p99_us: None,
                    read_errors: 0,
                    write_errors: 0,
                    intent_errors: 0,
                }],
                vdevs: vec![VdevTickSample {
                    vdev_idx: 0,
                    guest_rates: DiskLiveRates::default(),
                }],
                ops: Vec::new(),
            }),
            StreamFrame::Event(ArrayEvent {
                seq: 2,
                boot_id: 100,
                timestamp_unix_ms: 300,
                uptime_ms: 50,
                severity: Severity::Warn,
                kind: EventKind::JobPaused { op: OpKind::Scrub },
            }),
            StreamFrame::StopPhase {
                phase: StopPhaseKind::DrainingUblk,
                detail: "draining 2 vdevs".into(),
            },
            StreamFrame::Lagged { skipped_events: 14 },
            StreamFrame::Done {
                exit_code: 0,
                message: None,
            },
        ];

        for frame in frames {
            let json = serde_json::to_string(&frame).unwrap();
            let _parsed: StreamFrame = serde_json::from_str(&json).unwrap();
        }
    }
}
