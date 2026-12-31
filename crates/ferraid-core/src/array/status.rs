//! Shared status/progress vocabulary for the long-running array operations
//! (recovery, rebuild, scrub, idle-clear): one typed [`Progress`] value that
//! flows unchanged from the core out to the RPC wire, plus the small shared
//! containers the per-op report structs embed. Pure serde value types — no
//! clocks, no IO; wall-clock stamping (durations) belongs to the daemon.

use std::fmt;

use serde::{Deserialize, Serialize};

/// Per-member health.
///
/// Role-specific online population states:
/// - `Rebuilding` *(data-only)*: a replacement DATA vdev being refilled from
///   survivors via `data_rebuild`; serves reads by reconstruction from parity
///   and accepts guest writes via reconstruct-write whenever healthy parity
///   covers all non-healthy data disks (parity is written first, spare second;
///   never read directly for RMW).
/// - `Syncing` *(parity-only)*: a replacement or newly added PARITY disk being
///   populated via `parity_sync`; keeps receiving live RMW delta writes and
///   intent marks, keeps its all-dirty intent log, and is never read for
///   reconstruction until promoted to `Healthy`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DiskHealth {
    Healthy,
    Failed,
    /// The disk's physical device is GONE (a degraded start where the disk
    /// vanished). Its bytes are NOT available — it holds zero backing handle —
    /// so reads, degraded writes, and recovery operate via survivors + parity.
    /// This is a transient degraded state: the member stays `Absent` until the
    /// disk is `replace`d with a new device, or returned and `reattach`ed.
    Absent,
    /// Replacement data disk being refilled online via `data_rebuild`
    /// (**data only**).
    Rebuilding,
    /// Replacement or newly added parity disk being populated online via
    /// `parity_sync` (**parity only**); accepts live parity writes and intent
    /// marks, never read for reconstruction until promoted to `Healthy`.
    Syncing,
    /// Newly added data disk being zeroed online; contributes implicit `0` to
    /// parity and is withheld from guest ublk exposure until promoted to
    /// `Healthy`.
    Clearing,
    /// Failed or absent clearing data disk (zero backing handle held). Keeps
    /// `MemberState::Clearing` in config so it never consumes a parity
    /// tolerance slot; contributes implicit `0` until removed offline.
    ClearingFailed,
}

impl DiskHealth {
    /// Human-readable lowercase name.
    pub fn name(&self) -> &'static str {
        match self {
            DiskHealth::Healthy => "healthy",
            DiskHealth::Failed => "failed",
            DiskHealth::Absent => "absent",
            DiskHealth::Rebuilding => "rebuilding",
            DiskHealth::Syncing => "syncing",
            DiskHealth::Clearing => "clearing",
            DiskHealth::ClearingFailed => "clearing_failed",
        }
    }
}

/// Which background operation a [`Progress`] belongs to.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OpKind {
    /// Boot-time dirty-region parity resync (fresh pool, crash, or post-remove).
    Resync,
    /// Refilling a replaced/reattached failed data disk from the survivors.
    Rebuild,
    /// Codeword-consistency sweep (rewrites parity from data on mismatch).
    Scrub,
    /// Read-only codeword-consistency sweep (reports mismatches without writing).
    Verify,
    /// Dwell-based clearing of write-idle intent regions.
    IdleClear,
    /// Online background zeroing of newly added `Clearing` data disk(s) and
    /// any expanded parity tail.
    Clear,
    /// Online single-pass parity sync for replaced or newly added `Syncing`
    /// parity disk(s).
    SyncParity,
}

impl OpKind {
    /// Total number of [`OpKind`] variants (for fixed-size `[T; OpKind::COUNT]` tables).
    pub const COUNT: usize = 7;

    /// All [`OpKind`] variants in canonical index order.
    pub const ALL: [OpKind; Self::COUNT] = [
        OpKind::Resync,
        OpKind::Rebuild,
        OpKind::Scrub,
        OpKind::Verify,
        OpKind::IdleClear,
        OpKind::Clear,
        OpKind::SyncParity,
    ];

    /// Zero-based slot index in `0..Self::COUNT` for fixed-size tables.
    pub const fn index(self) -> usize {
        match self {
            OpKind::Resync => 0,
            OpKind::Rebuild => 1,
            OpKind::Scrub => 2,
            OpKind::Verify => 3,
            OpKind::IdleClear => 4,
            OpKind::Clear => 5,
            OpKind::SyncParity => 6,
        }
    }

    /// Short lowercase CLI / machine token (`"resync"`, `"rebuild"`, `"sync"`, ...).
    pub fn name(&self) -> &'static str {
        match self {
            OpKind::Resync => "resync",
            OpKind::Rebuild => "rebuild",
            OpKind::Scrub => "scrub",
            OpKind::Verify => "verify",
            OpKind::IdleClear => "idle-clear",
            OpKind::Clear => "clear",
            OpKind::SyncParity => "sync",
        }
    }

    /// Short human-readable UI phrase (`"resync dirty parity"`, `"sync parity"`, ...).
    pub const fn label(&self) -> &'static str {
        match self {
            OpKind::Resync => "resync dirty parity",
            OpKind::Rebuild => "rebuild data disk",
            OpKind::Scrub => "scrub parity",
            OpKind::Verify => "verify parity",
            OpKind::IdleClear => "settle intent log",
            OpKind::Clear => "clear new disk",
            OpKind::SyncParity => "sync parity",
        }
    }
}

/// The unit `cursor`/`total` of a [`Progress`] are counted in.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OpUnit {
    Bytes,
    Regions,
}

impl OpUnit {
    /// Human-readable lowercase name (`"bytes"` / `"regions"`).
    pub fn name(&self) -> &'static str {
        match self {
            OpUnit::Bytes => "bytes",
            OpUnit::Regions => "regions",
        }
    }
}

/// Typed progress of one bounded background operation: a cursor over a total
/// in an explicit unit. Every per-op report embeds one, and the same value is
/// what status carries over the wire — there is no untyped `(u64, u64)`
/// re-projection between the core and the CLI.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Progress {
    pub kind: OpKind,
    pub unit: OpUnit,
    /// Units completed so far.
    pub cursor: u64,
    /// Total units this operation covers.
    pub total: u64,
    /// True once the operation has run to completion (final report only —
    /// an in-flight snapshot always carries `false`).
    pub done: bool,
}

impl Progress {
    /// Integer percent complete; 100 for an empty (zero-total) operation.
    pub fn pct(&self) -> u8 {
        if self.total == 0 {
            return 100;
        }
        (((self.cursor as u128) * 100) / (self.total as u128)).min(100) as u8
    }
}

/// A capacity-bounded sample of per-event detail (e.g. the byte offsets
/// scrub repaired) plus a count of how many further events were dropped once
/// the cap was reached — "where it happened" without unbounded growth.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct BoundedSample<T> {
    /// The first `cap` recorded items, in event order.
    pub items: Vec<T>,
    /// Events recorded after `items` was full.
    pub dropped: u64,
}

impl<T> BoundedSample<T> {
    /// Record `item`, keeping at most `cap` items; overflow only counts.
    pub fn push(&mut self, cap: usize, item: T) {
        if self.items.len() < cap {
            self.items.push(item);
        } else {
            self.dropped += 1;
        }
    }

    /// Total events recorded (kept + dropped).
    pub fn total(&self) -> u64 {
        self.items.len() as u64 + self.dropped
    }
}

/// Typed terminal outcome of a completed background job.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "state", rename_all = "snake_case")]
pub enum JobTerminalState {
    Succeeded,
    Cancelled,
    Interrupted,
    Failed { message: String },
}

impl JobTerminalState {
    pub const fn as_str(&self) -> &'static str {
        match self {
            Self::Succeeded => "succeeded",
            Self::Cancelled => "cancelled",
            Self::Interrupted => "interrupted",
            Self::Failed { .. } => "failed",
        }
    }

    pub const fn is_ok(&self) -> bool {
        matches!(self, Self::Succeeded)
    }

    pub const fn is_aborted(&self) -> bool {
        matches!(self, Self::Cancelled | Self::Interrupted)
    }

    pub const fn is_failed(&self) -> bool {
        matches!(self, Self::Failed { .. })
    }

    pub fn error_message(&self) -> Option<&str> {
        match self {
            Self::Failed { message } => Some(message.as_str()),
            Self::Succeeded | Self::Cancelled | Self::Interrupted => None,
        }
    }
}

impl fmt::Display for JobTerminalState {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Succeeded => f.write_str("succeeded"),
            Self::Cancelled => f.write_str("cancelled"),
            Self::Interrupted => f.write_str("interrupted"),
            Self::Failed { message } => write!(f, "failed: {message}"),
        }
    }
}

/// Persisted summary of the most recently completed `scrub` or `verify` sweep
/// (stored inside `<intent_dir>/<pool_guid_hex>/checkpoints.state`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LastSweepSummary {
    /// Which consistency sweep ran (`OpKind::Scrub` or `OpKind::Verify`).
    pub op: OpKind,
    /// Unix timestamp in milliseconds when the sweep completed.
    pub finished_at_unix_ms: u64,
    /// Wall-clock duration of the sweep in milliseconds.
    #[serde(default)]
    pub duration_ms: u64,
    /// Codeword-consistent bytes checked.
    pub clean_bytes: u64,
    /// Inconsistent bytes observed (`verify`: `mismatched_bytes`; `scrub`: `0`).
    #[serde(default)]
    pub mismatched_bytes: u64,
    /// Number of inconsistent sweep chunks repaired (`scrub`: `repaired_parity`; `verify`: `0`).
    #[serde(default)]
    pub repaired_parity: u64,
    /// Total inconsistent bytes repaired (`scrub`: `repaired_bytes`; `verify`: `0`).
    #[serde(default)]
    pub repaired_bytes: u64,
    /// Terminal state (`Succeeded`, `Cancelled`, `Interrupted`, `Failed`).
    pub terminal: JobTerminalState,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pct_rounds_down_and_handles_empty() {
        let p = |cursor, total| Progress {
            kind: OpKind::Scrub,
            unit: OpUnit::Bytes,
            cursor,
            total,
            done: false,
        };
        assert_eq!(p(0, 0).pct(), 100);
        assert_eq!(p(0, 3).pct(), 0);
        assert_eq!(p(1, 3).pct(), 33);
        assert_eq!(p(3, 3).pct(), 100);
    }

    #[test]
    fn pct_handles_large_u64_without_overflow() {
        let p = |cursor, total| Progress {
            kind: OpKind::Rebuild,
            unit: OpUnit::Bytes,
            cursor,
            total,
            done: false,
        };
        assert_eq!(p(u64::MAX / 2, u64::MAX).pct(), 49);
        assert_eq!(p((u64::MAX / 2) + 1, u64::MAX).pct(), 50);
        assert_eq!(p(u64::MAX, u64::MAX).pct(), 100);
        assert_eq!(p(u64::MAX, 1).pct(), 100);
    }

    #[test]
    fn bounded_sample_caps_and_counts() {
        let mut s = BoundedSample::default();
        for i in 0..5u64 {
            s.push(3, i);
        }
        assert_eq!(s.items, vec![0, 1, 2]);
        assert_eq!(s.dropped, 2);
        assert_eq!(s.total(), 5);
    }

    #[test]
    fn op_kind_index_covers_zero_to_count_uniquely() {
        assert_eq!(OpKind::ALL.len(), OpKind::COUNT);
        let mut seen = [false; OpKind::COUNT];
        for (expected, kind) in OpKind::ALL.into_iter().enumerate() {
            assert_eq!(kind.index(), expected);
            assert!(!seen[kind.index()]);
            seen[kind.index()] = true;
        }
        assert!(seen.into_iter().all(|v| v));
    }

    #[test]
    fn op_unit_name_and_job_terminal_state_accessors_cover_all_variants() {
        assert_eq!(OpUnit::Bytes.name(), "bytes");
        assert_eq!(OpUnit::Regions.name(), "regions");

        let succeeded = JobTerminalState::Succeeded;
        assert_eq!(succeeded.as_str(), "succeeded");
        assert!(succeeded.is_ok());
        assert!(!succeeded.is_aborted());
        assert!(!succeeded.is_failed());
        assert_eq!(succeeded.error_message(), None);
        assert_eq!(succeeded.to_string(), "succeeded");

        let cancelled = JobTerminalState::Cancelled;
        assert_eq!(cancelled.as_str(), "cancelled");
        assert!(!cancelled.is_ok());
        assert!(cancelled.is_aborted());
        assert!(!cancelled.is_failed());
        assert_eq!(cancelled.error_message(), None);
        assert_eq!(cancelled.to_string(), "cancelled");

        let interrupted = JobTerminalState::Interrupted;
        assert_eq!(interrupted.as_str(), "interrupted");
        assert!(!interrupted.is_ok());
        assert!(interrupted.is_aborted());
        assert!(!interrupted.is_failed());
        assert_eq!(interrupted.error_message(), None);
        assert_eq!(interrupted.to_string(), "interrupted");

        let failed = JobTerminalState::Failed {
            message: "io error".to_string(),
        };
        assert_eq!(failed.as_str(), "failed");
        assert!(!failed.is_ok());
        assert!(!failed.is_aborted());
        assert!(failed.is_failed());
        assert_eq!(failed.error_message(), Some("io error"));
        assert_eq!(failed.to_string(), "failed: io error");
    }
}
