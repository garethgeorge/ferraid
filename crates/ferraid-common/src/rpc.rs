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
    /// Start a background scrub pass. New daemons reply [`RpcResponse::Ok`]
    /// as soon as the scrub is accepted; progress and outcome are served via
    /// [`RpcRequest::Status`] (`scrub` / `last_scrub`). Old daemons blocked
    /// and replied [`RpcResponse::ScrubDone`] on completion.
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

/// Running IO counters for the array.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ArrayStats {
    /// Read requests served.
    pub reads: u64,
    /// Write requests served.
    pub writes: u64,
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
    /// The member disk's GUID (64 hex characters); empty from old daemons.
    #[serde(default)]
    pub guid: String,
    /// Durable config state: `"ok"` or `"failed"`; empty from old daemons.
    #[serde(default)]
    pub state: String,
    /// The device path the member was opened from; empty from old daemons or
    /// for a member with no attached device (e.g. a missing failed disk).
    #[serde(default)]
    pub dev_path: String,
}

/// Progress of an in-flight rebuild (granule cursor over the total).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct RebuildInfo {
    /// Granules rebuilt so far.
    pub cursor_granules: u64,
    /// Total granules to rebuild.
    pub total_granules: u64,
}

/// Progress of an in-flight scrub (granule cursor over the total).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScrubInfo {
    /// Granule positions scrubbed so far.
    pub cursor_granules: u64,
    /// Total granule positions to scrub.
    pub total_granules: u64,
}

/// One in-flight background operation, as reported in status. `kind` is
/// `"recovery"` (crash recovery / initial or post-grow parity resync),
/// `"rebuild"`, or `"scrub"`; `cursor`/`total` are in that operation's own
/// unit (regions for recovery, granules otherwise).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OpInfo {
    pub kind: String,
    pub cursor: u64,
    pub total: u64,
}

/// Outcome of the most recently completed rebuild (from a replace or
/// reattach). The daemon records it BEFORE clearing the in-flight `rebuild`
/// progress, so a poller that sees `rebuild` go absent can read this as that
/// rebuild's outcome. Absent from old daemons.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RebuildSummary {
    /// The member spec the rebuild targeted (as given to replace/reattach).
    pub disk: String,
    /// Device path the member was rebuilt onto.
    #[serde(default)]
    pub dev_path: String,
    /// `None`: the rebuild completed and the member swap committed.
    /// `Some(msg)`: the rebuild failed; re-run replace with a fresh device.
    #[serde(default)]
    pub error: Option<String>,
    /// Granules written to the new device (== `total_granules` on success;
    /// the progress high-water mark on failure).
    #[serde(default)]
    pub granules_rebuilt: u64,
    /// Total granules the rebuild covered.
    #[serde(default)]
    pub total_granules: u64,
    /// Bytes reconstructed onto the new device.
    #[serde(default)]
    pub bytes_rebuilt: u64,
    /// Wall-clock duration of the whole replace (prep + rebuild + the
    /// completing config commit), in milliseconds.
    #[serde(default)]
    pub duration_ms: u64,
}

/// Outcome of a completed scrub (mirrors the core's `ScrubReport`, minus the
/// resumable cursor/done bookkeeping).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScrubSummary {
    /// Total granule positions scrubbed.
    pub total_granules: u64,
    /// Codeword-consistent stripes.
    pub clean: u64,
    /// Inconsistent stripes where parity was rewritten from data.
    pub repaired_parity: u64,
    /// Wall-clock duration, in milliseconds. 0 from old daemons.
    #[serde(default)]
    pub duration_ms: u64,
}

/// Outcome of the boot-time crash recovery (or initial/post-grow parity
/// resync) this daemon most recently completed. Absent from old daemons and
/// while recovery is still running (its progress is in `ops`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct RecoverySummary {
    /// True when the previous shutdown was clean (nothing needed resyncing).
    pub was_clean: bool,
    /// Dirty regions whose parity was recomputed.
    pub regions_recovered: u64,
    /// Granules whose parity was actually rewritten.
    #[serde(default)]
    pub granules_rewritten: u64,
    /// Wall-clock duration, in milliseconds.
    #[serde(default)]
    pub duration_ms: u64,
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
    /// The array's full 256-bit GUID (64 hex characters); empty from old
    /// daemons.
    #[serde(default)]
    pub array_guid: String,
    /// Committed on-disk config seqno; 0 from old daemons.
    #[serde(default)]
    pub config_seqno: u64,
    /// Mountpoint of each vdev, parallel to `vdevs` (best-effort from
    /// /proc/self/mounts; empty string = not mounted). Empty from old
    /// daemons.
    #[serde(default)]
    pub vdev_mounts: Vec<String>,
    /// In-flight scrub progress, if a scrub is running. Absent from old
    /// daemons (which blocked on [`RpcRequest::Scrub`] instead).
    #[serde(default)]
    pub scrub: Option<ScrubInfo>,
    /// Outcome of the most recently completed scrub in this daemon's
    /// lifetime; cleared if a later scrub fails. Absent from old daemons.
    #[serde(default)]
    pub last_scrub: Option<ScrubSummary>,
    /// Every in-flight background operation (recovery/rebuild/scrub) with
    /// its progress; empty when the array is idle (and from old daemons).
    /// The legacy `rebuild` field stays populated for compatibility.
    #[serde(default)]
    pub ops: Vec<OpInfo>,
    /// Outcome of the most recently completed rebuild in this daemon's
    /// lifetime; carries the error if it failed. Absent from old daemons.
    #[serde(default)]
    pub last_rebuild: Option<RebuildSummary>,
    /// Outcome of this daemon's boot-time recovery, once it completes.
    /// Absent from old daemons.
    #[serde(default)]
    pub last_recovery: Option<RecoverySummary>,
    /// Seconds since this daemon started. 0 from old daemons.
    #[serde(default)]
    pub uptime_secs: u64,
    /// Stripe-lock / background-step granule size in bytes (the unit of
    /// `reconstructed_granules` and rebuild/scrub cursors). 0 from old
    /// daemons.
    #[serde(default)]
    pub granule_size: u64,
    /// Write-intent dirty-region size in bytes (the unit of
    /// `dirty_regions`). 0 from old daemons.
    #[serde(default)]
    pub region_size: u64,
    /// Bytes of each parity disk covering data (the parity extent). 0 from
    /// old daemons.
    #[serde(default)]
    pub parity_cover_bytes: u64,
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
    /// Reply to [`RpcRequest::Scrub`] from OLD daemons, which blocked until
    /// the scrub completed. New daemons reply [`RpcResponse::Ok`] and expose
    /// the outcome as `StatusInfo::last_scrub`.
    ScrubDone(ScrubSummary),
    /// The request could not be handled.
    Error { message: String },
}
