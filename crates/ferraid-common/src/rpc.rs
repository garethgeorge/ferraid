//! Control-plane RPC: the request/response types the CLI and daemon exchange
//! over a unix socket (line-delimited JSON; see `ferraidd::ipc`).
//!
//! Everything is serde-derived and additive. Payloads are named structs (not
//! bare tuples) so fields can be added over time without breaking the wire
//! format.

use serde::{Deserialize, Serialize};

use crate::status::ArrayStatus;
// Re-exported so wire consumers keep one import path for everything the
// status RPC carries.
pub use crate::status::{
    ArrayState, IdleClearSummary, MemberStatus, OpProgress, RebuildSummary, RecoverySummary,
    ScrubSummary,
};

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
    /// Start a background scrub pass. The daemon replies [`RpcResponse::Ok`]
    /// as soon as the scrub is accepted; progress and outcome are served via
    /// [`RpcRequest::Status`] (`scrub` / `last_scrub`).
    Scrub,
    /// Rebuild a failed member onto its OWN recorded device (a full rebuild
    /// onto the same path — for a disk that dropped at runtime, e.g. a cable
    /// pull, and is available again). A self-`Replace`: the daemon resolves
    /// the member's recorded device path and runs the replace machinery with
    /// it. Old daemons reply [`RpcResponse::Error`] (unknown request).
    Reattach { disk: String },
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

/// A snapshot of daemon/array state returned by [`RpcRequest::Status`]: the
/// shared [`ArrayStatus`] document verbatim, plus the process/OS facts only
/// the daemon can know (its version and uptime, the published ublk device
/// nodes, and their best-effort mountpoints from /proc/self/mounts).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StatusInfo {
    /// Daemon binary version.
    pub version: String,
    /// Seconds since this daemon started.
    pub uptime_secs: u64,
    /// The array-wide status document (see [`crate::status`]).
    pub status: ArrayStatus,
    /// Published data vdevs (empty until recovery completes and the ublk
    /// devices exist).
    pub vdevs: Vec<VdevInfo>,
    /// Mountpoint of each vdev, parallel to `vdevs` (best-effort from
    /// /proc/self/mounts; empty string = not mounted).
    pub vdev_mounts: Vec<String>,
}

/// Responses sent from the daemon back to the CLI.
// StatusInfo dwarfs the other variants, but responses are constructed a
// handful of times per admin RPC — boxing would only complicate call sites.
#[allow(clippy::large_enum_variant)]
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum RpcResponse {
    /// Reply to [`RpcRequest::Ping`].
    Pong,
    /// Reply to [`RpcRequest::Status`].
    Status(StatusInfo),
    /// Acknowledgement that a [`RpcRequest::Stop`] was accepted.
    Stopping,
    /// A command that carries no payload succeeded (Fail/Replace/Reattach).
    Ok,
    /// The request could not be handled.
    Error { message: String },
}
