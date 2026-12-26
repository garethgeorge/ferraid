//! Control-plane RPC protocol: versioned NDJSON wire envelopes, observer
//! and admin requests/responses, and stateless `PreviewPlan -> Execute` guard
//! schemas.
//!
//! Strictly pure (zero wall clock, zero `std::fs`, zero `spawn`, zero
//! `dyn Trait`).

use std::fmt;

use serde::{Deserialize, Serialize};

pub use crate::status::{
    ArrayEvent, EventKind, FailureReason, JobHandle, Severity, StatusInfo, StopPhaseKind,
    VdevMount, VdevStatus,
};
pub use crate::telemetry::{ArrayLiveTotals, LatencyHist, MetricsSample};
use ferraid_core::array::OpKind;
use ferraid_core::meta::{ConfigPlacement, Guid};

/// Current control-plane wire protocol version.
pub const PROTOCOL_VERSION: u32 = 1;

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
    #[cfg(test)]
    pub fn with_id(id: u64, req: RpcRequest) -> Self {
        Self {
            protocol_version: PROTOCOL_VERSION,
            id: Some(id),
            req,
        }
    }
}

/// Versioned NDJSON single-reply response envelope returned by `admin.sock` / `mon.sock`.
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

impl RpcErrorCode {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::InvalidRequest => "invalid_request",
            Self::PermissionDenied => "permission_denied",
            Self::UnsupportedVersion => "unsupported_version",
            Self::NotFound => "not_found",
            Self::AlreadyRunning => "already_running",
            Self::Conflict => "conflict",
            Self::InvalidState => "invalid_state",
            Self::IoError => "io_error",
            Self::Internal => "internal",
        }
    }
}

impl fmt::Display for RpcErrorCode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Cooperative background job control actions (`RpcRequest::JobControl`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum JobAction {
    Cancel,
    Pause,
    Resume,
}

impl JobAction {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Cancel => "cancel",
            Self::Pause => "pause",
            Self::Resume => "resume",
        }
    }
}

impl fmt::Display for JobAction {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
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
}

impl fmt::Display for ConflictReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MountedVdevs { vdevs } => {
                let mut parts = Vec::with_capacity(vdevs.len());
                for (label, mounts) in vdevs {
                    if mounts.is_empty() {
                        parts.push(label.clone());
                    } else {
                        let mps: Vec<&str> = mounts.iter().map(|m| m.mountpoint.as_str()).collect();
                        parts.push(format!("{label} ({})", mps.join(", ")));
                    }
                }
                write!(f, "mounted vdevs: {}", parts.join("; "))
            }
            Self::PoolLocked {
                holder_pid: Some(pid),
            } => write!(f, "pool is locked by pid {pid}"),
            Self::PoolLocked { holder_pid: None } => {
                f.write_str("pool is locked by another process")
            }
            Self::StalePlan { expected, current } => write!(
                f,
                "stale plan: state changed since planning (expected {expected}, current {current})"
            ),
            Self::ForeignPoolNotImported { pool_guid } => {
                write!(f, "foreign pool {pool_guid} is not imported on this host")
            }
        }
    }
}

/// Specification for offline `PlanAction::PoolCreate`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PoolCreateSpec {
    pub pool: String,
    pub data: Vec<String>,
    pub parity: Vec<String>,
    #[serde(default)]
    pub config_placement: ConfigPlacement,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub intent_log_dir: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub host_config_dirs: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub granule_size: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub region_size: Option<u64>,
}

/// Every destructive, geometry-changing, or potentially surprising action
/// routed through the stateless `PreviewPlan -> Execute` guard.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum PlanAction {
    // Online (served on admin.sock)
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
        #[serde(default, skip_serializing_if = "Option::is_none")]
        rename: Option<String>,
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
}

impl PlanAction {
    /// True for online actions served on `admin.sock`.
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

fn is_zero_u64(v: &u64) -> bool {
    *v == 0
}

/// Control-plane requests sent over `admin.sock` / `mon.sock`.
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
        /// Optional long-poll timeout in ms: wait up to `wait_ms` (clamped
        /// server-side) if no events with `seq > since_seq` exist yet.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        wait_ms: Option<u64>,
    },
    TelemetryHistory {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        since_uptime_ms: Option<u64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        limit: Option<usize>,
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
                | RpcRequest::TelemetryHistory { .. }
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
        #[serde(default, skip_serializing_if = "is_zero_u64")]
        missed: u64,
        #[serde(default)]
        boot_id: u64,
    },
    TelemetryHistory {
        boot_id: u64,
        samples: Vec<MetricsSample>,
    },
    Plan(ActionPlan),
    Accepted {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        job: Option<JobHandle>,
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
    use crate::status::{ArrayState, ArrayStatus, MetadataStatus};
    use ferraid_core::array::ArrayStats;

    fn sample_status_info() -> StatusInfo {
        StatusInfo {
            version: "0.1.0".into(),
            pid: 4120,
            boot_id: 1734087325001,
            uptime_ms: 42_000,
            status: ArrayStatus {
                array_name: "tank".into(),
                array_guid: Guid([0xAA; 16]),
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
                metadata: MetadataStatus {
                    config_placement: ConfigPlacement::All,
                    disk_copies: 2,
                    host_config_paths: Vec::new(),
                    intent_dir: None,
                },
                read_only: false,
                intent_degraded_members: Vec::new(),
                warnings: Vec::new(),
            },
            disk_os: Vec::new(),
            vdevs: vec![VdevStatus {
                dref: ferraid_core::disk_ref::DiskRef::Data(0),
                label: "data-0".into(),
                dev_id: 0,
                bdev_path: "/dev/ublkb0".into(),
                symlink_path: Some("/dev/disk/by-ferraid/tank/data-0".into()),
                size_bytes: 1 << 20,
                mounts: vec![VdevMount {
                    mountpoint: "/mnt/d0".into(),
                    fstype: "xfs".into(),
                    read_only: false,
                    source: "/dev/ublkb0".into(),
                }],
                guest_lat: LatencyHist::default(),
                guest_read_lat: LatencyHist::default(),
                guest_write_lat: LatencyHist::default(),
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
                wait_ms: Some(15_000),
            },
            RpcRequest::TelemetryHistory {
                since_uptime_ms: None,
                limit: None,
            },
            RpcRequest::TelemetryHistory {
                since_uptime_ms: Some(10_000),
                limit: Some(120),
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
                action: PlanAction::PoolImport {
                    pool_or_guid: "tank".into(),
                    assume_clean: false,
                    rename: None,
                },
            },
            RpcRequest::PreviewPlan {
                action: PlanAction::PoolImport {
                    pool_or_guid: "tank".into(),
                    assume_clean: true,
                    rename: Some("tank-imported".into()),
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
                    config_placement: ConfigPlacement::All,
                    intent_log_dir: None,
                    host_config_dirs: Vec::new(),
                    granule_size: Some(4096),
                    region_size: Some(65536),
                }),
            },
            RpcRequest::PreviewPlan {
                action: PlanAction::DiskAdd {
                    pool: "tank".into(),
                    devices: vec!["/dev/sdc".into()],
                },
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

        assert!(
            RpcRequest::TelemetryHistory {
                since_uptime_ms: None,
                limit: Some(120),
            }
            .is_read_only()
        );

        // Future unknown version decodes WireHeader cleanly without failing on payload.
        let future = r#"{"protocol_version":99,"id":7,"op":"future_rpc","foo":123}"#;
        let hdr: WireHeader = serde_json::from_str(future).unwrap();
        assert_eq!(hdr.protocol_version, 99);
        assert_eq!(hdr.id, Some(7));
    }

    #[test]
    fn wire_response_roundtrip() {
        let info = sample_status_info();
        let responses = vec![
            RpcResponse::Pong,
            RpcResponse::Status(info),
            RpcResponse::Events {
                events: vec![
                    ArrayEvent {
                        seq: 1,
                        boot_id: 100,
                        timestamp_unix_ms: 200,
                        uptime_ms: 5,
                        severity: Severity::Info,
                        kind: EventKind::WorkerRecovered {
                            reattached_vdevs: 2,
                        },
                    },
                    ArrayEvent {
                        seq: 2,
                        boot_id: 100,
                        timestamp_unix_ms: 250,
                        uptime_ms: 55,
                        severity: Severity::Info,
                        kind: EventKind::StopPhase {
                            phase: StopPhaseKind::DrainingUblk,
                            detail: "draining 2 vdevs".into(),
                        },
                    },
                ],
                latest_seq: 2,
                missed: 3,
                boot_id: 100,
            },
            RpcResponse::TelemetryHistory {
                boot_id: 100,
                samples: vec![MetricsSample {
                    uptime_ms: 42_000,
                    dirty_regions: 1,
                    array_totals: ArrayLiveTotals {
                        guest_read_iops: 50,
                        guest_p99_us: Some(1_024),
                        ..Default::default()
                    },
                    disk_rates: Vec::new(),
                    vdev_rates: Vec::new(),
                }],
            },
            RpcResponse::Plan(ActionPlan {
                summary: "replace d1".into(),
                config_seqno: 7,
                target_fingerprint: "fp".into(),
                impacts: vec![PlanImpact::DestroysData {
                    device: "/dev/sde".into(),
                    detail: "rebuilt".into(),
                }],
                required_confirmations: ConfirmFlags {
                    adopt: false,
                    force: true,
                    confirm_pool: None,
                },
            }),
            RpcResponse::Accepted {
                job: Some(JobHandle::new(OpKind::Rebuild, 100, 3)),
            },
            RpcResponse::Accepted { job: None },
            RpcResponse::Ok,
            RpcResponse::Conflict(ConflictReason::MountedVdevs {
                vdevs: vec![(
                    "data-0".into(),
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
    }

    #[test]
    fn rpc_display_impls_are_human_readable() {
        assert_eq!(JobAction::Cancel.to_string(), "cancel");
        assert_eq!(JobAction::Pause.to_string(), "pause");
        assert_eq!(JobAction::Resume.to_string(), "resume");

        assert_eq!(
            RpcErrorCode::PermissionDenied.to_string(),
            "permission_denied"
        );
        assert_eq!(RpcErrorCode::AlreadyRunning.to_string(), "already_running");

        let mounted = ConflictReason::MountedVdevs {
            vdevs: vec![(
                "data-0".into(),
                vec![VdevMount {
                    mountpoint: "/mnt/d0".into(),
                    fstype: "xfs".into(),
                    read_only: false,
                    source: "/dev/ublkb0".into(),
                }],
            )],
        };
        assert_eq!(mounted.to_string(), "mounted vdevs: data-0 (/mnt/d0)");
        assert_eq!(
            ConflictReason::PoolLocked {
                holder_pid: Some(42)
            }
            .to_string(),
            "pool is locked by pid 42"
        );
        assert_eq!(
            ConflictReason::PoolLocked { holder_pid: None }.to_string(),
            "pool is locked by another process"
        );
        assert_eq!(
            ConflictReason::StalePlan {
                expected: "aaa".into(),
                current: "bbb".into()
            }
            .to_string(),
            "stale plan: state changed since planning (expected aaa, current bbb)"
        );
        let guid = Guid([0x11; 16]);
        assert_eq!(
            ConflictReason::ForeignPoolNotImported { pool_guid: guid }.to_string(),
            format!("foreign pool {guid} is not imported on this host")
        );
    }
}
