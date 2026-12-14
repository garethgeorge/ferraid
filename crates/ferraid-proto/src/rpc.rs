//! Control-plane RPC Protocol v2: versioned NDJSON wire envelopes, observer
//! and admin requests/responses, stateless `PreviewPlan -> Execute` guard
//! schemas, high-frequency [`MetricsTick`] payloads, and
//! [`StreamFrame`] streaming frames.
//!
//! Strictly pure (zero wall clock, zero `std::fs`, zero `spawn`, zero
//! `dyn Trait`).

use serde::{Deserialize, Serialize};

pub use crate::status::{
    ArrayEvent, ArrayState, ArrayStatus, CompletedJob, EventKind, FailureReason, JobHistory,
    JobOutcome, LiveJobSnapshot, MemberStatus, MetadataStatus, OpProgress, PoolWarning,
    RECENT_NON_IDLE_CAP, Severity, StatusInfo, VdevMount, VdevStatus, WindowedRate,
};
pub use crate::telemetry::{ArrayLiveTotals, DiskLiveRates, DiskOsSnapshot, LatencyHist};
use ferraid_core::array::OpKind;
use ferraid_core::meta::{Guid, MetadataMode, ParityScheme};

/// Current control-plane wire protocol version.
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

/// Versioned NDJSON request envelope sent by CLI clients.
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

/// Versioned NDJSON single-reply response envelope returned by `pool.sock`.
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
/// code `3`).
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
    ForeignPoolNotImported {
        pool_guid: Guid,
    },
    UnverifiedNonraidPool,
}

/// Specification for offline `PlanAction::PoolCreate`.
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

/// Specification for offline `PlanAction::NonraidImport`.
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
/// routed through the stateless `PreviewPlan -> Execute` guard.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum PlanAction {
    // Online (served on pool.sock)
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

    // Offline (direct root CLI on stopped pools)
    PoolCreate(PoolCreateSpec),
    PoolImport {
        pool_or_guid: String,
        #[serde(default)]
        assume_clean: bool,
    },
    PoolRename {
        pool: String,
        new_name: String,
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
    DiskRename {
        disk: String,
        new_name: String,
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
    /// True for online actions served on `pool.sock`.
    pub const fn is_online(&self) -> bool {
        matches!(
            self,
            PlanAction::DiskFail { .. }
                | PlanAction::DiskReplace { .. }
                | PlanAction::DiskReattach { .. }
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

/// Stateless preview returned by `RpcRequest::PreviewPlan` (or offline
/// planning), carrying the observed `config_seqno`, anti-TOCTOU
/// `target_fingerprint`, operator-facing impacts, and required safety flags.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ActionPlan {
    /// Human-readable one-line summary of the planned mutation.
    pub summary: String,
    /// Pool `config_seqno` observed when this plan was derived (`0` for new/unregistered pools).
    pub config_seqno: u64,
    /// Deterministic SHA-256 fingerprint over sorted device identities + `config_seqno`.
    pub target_fingerprint: String,
    /// Structured impacts to present to the operator before execution.
    pub impacts: Vec<PlanImpact>,
    /// Minimum confirmation flags required to execute this plan.
    pub required_confirmations: ConfirmFlags,
}

/// Per-disk telemetry sample carried inside [`MetricsTick`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DiskTickSample {
    /// Index into `StatusInfo.status.members` (stable for a given `config_seqno`).
    pub member_idx: u16,
    #[serde(default)]
    pub inflight: u32,
    #[serde(default)]
    pub rates: DiskLiveRates,
    #[serde(default)]
    pub intent_writes_per_sec: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub intent_p99_us: Option<u64>,
    #[serde(default)]
    pub read_errors: u64,
    #[serde(default)]
    pub write_errors: u64,
    #[serde(default)]
    pub intent_errors: u64,
}

/// Per-vdev telemetry sample carried inside [`MetricsTick`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VdevTickSample {
    /// Index into `StatusInfo.vdevs`.
    pub vdev_idx: u16,
    #[serde(default)]
    pub guest_rates: DiskLiveRates,
}

/// Real-time telemetry frame emitted at 500–1000 ms cadence on `Subscribe`
/// streams. Contains zero static strings (device paths, GUIDs, mount tables).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MetricsTick {
    pub uptime_ms: u64,
    pub config_seqno: u64,
    #[serde(default)]
    pub dirty_regions: u64,
    #[serde(default)]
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

/// Control-plane requests sent over `pool.sock`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum RpcRequest {
    // --- Observer (read-only) ---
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
        /// 500..=1000 ms; clamped to >= 1000 ms). `None` disables ticks.
        #[serde(default)]
        metrics_interval_ms: Option<u64>,
        /// Full `StatusInfo` resync cadence in ms (e.g. 5000..=10000 ms).
        #[serde(default)]
        status_interval_ms: Option<u64>,
    },

    // --- Admin (mutating) ---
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

    // --- Stateless PreviewPlan -> Compare-and-Swap Execute ---
    PreviewPlan {
        action: PlanAction,
    },
    Execute {
        action: PlanAction,
        expected_fingerprint: String,
        expected_seqno: u64,
        #[serde(default)]
        confirm: ConfirmFlags,
    },
}

impl RpcRequest {
    /// True if this request is permitted for read-only `Observer` peers.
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
                recent_jobs: Vec::new(),
                granule_size: 4096,
                region_size: 65536,
                parity_cover: 1 << 20,
                metadata_mode: MetadataMode::Gpt,
                metadata: MetadataStatus::Gpt {
                    copies: 2,
                    intent_dir: None,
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
            RpcRequest::PreviewPlan {
                action: PlanAction::DiskReplace {
                    disk: "d1".into(),
                    new_dev: "/dev/sde".into(),
                },
            },
            RpcRequest::PreviewPlan {
                action: PlanAction::PoolRename {
                    pool: "tank".into(),
                    new_name: "vault".into(),
                },
            },
            RpcRequest::PreviewPlan {
                action: PlanAction::PoolCreate(PoolCreateSpec {
                    pool: "tank".into(),
                    data: vec!["/dev/sda".into()],
                    parity: vec!["/dev/sdb".into()],
                    metadata_mode: MetadataMode::Gpt,
                    meta_dir: None,
                    config_backups: Vec::new(),
                    raw: false,
                    granule_size: Some(4096),
                    region_size: Some(65536),
                }),
            },
            RpcRequest::PreviewPlan {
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
                action: PlanAction::DiskFail { disk: "d1".into() },
                expected_fingerprint: "deadbeef".into(),
                expected_seqno: 7,
                confirm: ConfirmFlags {
                    adopt: true,
                    force: false,
                    confirm_pool: Some("tank".into()),
                },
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
                summary: "replace d1".into(),
                config_seqno: 7,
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
