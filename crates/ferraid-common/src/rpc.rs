//! Control-plane RPC: the request/response types the CLI and daemon exchange
//! over a unix socket (line-delimited JSON; see `ferraidd::ipc`).
//!
//! Everything is serde-derived and additive. Payloads are named structs (not
//! bare tuples) so fields can be added over time without breaking the wire
//! format.

use serde::{Deserialize, Serialize};

/// Commands sent from the CLI to the daemon.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum RpcRequest {
    /// Check if the daemon is alive.
    Ping,
    /// Request daemon status information.
    Status,
    /// Ask the daemon to shut down cleanly.
    Stop,
    /// Administratively fail a member disk (named by its config name).
    Fail { disk: String },
    /// Replace a failed member disk with a fresh backing device at `path`
    /// and start a background rebuild.
    Replace { disk: String, path: String },
    /// Run a full scrub pass, blocking until it completes.
    Scrub,
}

/// One virtual device (data or parity member) as reported in status.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VdevInfo {
    /// Logical name from the config.
    pub name: String,
    /// Exposed block-device path (e.g. `/dev/ublkbN`), empty for internal
    /// parity devices with no ublk node.
    pub bdev_path: String,
    /// Device size in bytes.
    pub size_bytes: u64,
}

/// Running IO counters for the array.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ArrayStats {
    /// Read requests served.
    pub reads: u64,
    /// Write requests served.
    pub writes: u64,
    /// Blocksum verification failures observed.
    pub verify_failures: u64,
    /// Reads served by reconstruction from a failed/rebuilding member.
    #[serde(default)]
    pub degraded_reads: u64,
    /// Granules reconstructed (degraded reads + rebuild + scrub repair).
    #[serde(default)]
    pub reconstructed_granules: u64,
    /// Members marked failed over the array's life.
    #[serde(default)]
    pub disks_failed: u64,
}

/// Health of one member disk, as reported in status.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MemberHealth {
    /// Member name from the config.
    pub name: String,
    /// `"data"` or `"parity"`.
    pub role: String,
    /// `"healthy"`, `"failed"`, or `"rebuilding"`.
    pub health: String,
}

/// Progress of an in-flight rebuild (granule cursor over the total).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct RebuildInfo {
    /// Granules rebuilt so far.
    pub cursor_granules: u64,
    /// Total granules to rebuild.
    pub total_granules: u64,
}

/// Outcome of a completed scrub (mirrors the core's `ScrubReport`, minus the
/// resumable cursor/done bookkeeping).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScrubSummary {
    /// Total granule positions scrubbed.
    pub total_granules: u64,
    /// Stripes that verified clean.
    pub clean: u64,
    /// UNKNOWN hashes adopted from verified-consistent stripes.
    pub adopted: u64,
    /// Data granules repaired from parity.
    pub repaired_data: u64,
    /// Parity granules recomputed.
    pub repaired_parity: u64,
    /// Stripes with damage beyond what hash evidence + parity can fix.
    pub unrecoverable: u64,
}

/// A snapshot of daemon/array state returned by [`RpcRequest::Status`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StatusInfo {
    /// Daemon binary version.
    pub version: String,
    /// Array name from the config.
    pub array_name: String,
    /// Array UUID (32 hex characters).
    pub uuid: String,
    /// Array/health state as a human-readable string (e.g. "healthy",
    /// "degraded", "recovering").
    pub state: String,
    /// Member devices.
    pub vdevs: Vec<VdevInfo>,
    /// Number of write-intent regions currently dirty.
    pub dirty_regions: u64,
    /// IO counters.
    pub stats: ArrayStats,
    /// Per-member health, data disks then parity disks.
    #[serde(default)]
    pub members: Vec<MemberHealth>,
    /// In-flight rebuild progress, if a rebuild is running.
    #[serde(default)]
    pub rebuild: Option<RebuildInfo>,
}

/// Responses sent from the daemon back to the CLI.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum RpcResponse {
    /// Reply to [`RpcRequest::Ping`].
    Pong,
    /// Reply to [`RpcRequest::Status`].
    Status(StatusInfo),
    /// Acknowledgement that a [`RpcRequest::Stop`] was accepted.
    Stopping,
    /// A command that carries no payload succeeded (Fail/Replace).
    Ok,
    /// Reply to [`RpcRequest::Scrub`]: the completed scrub's summary.
    ScrubDone(ScrubSummary),
    /// The request could not be handled.
    Error { message: String },
}
