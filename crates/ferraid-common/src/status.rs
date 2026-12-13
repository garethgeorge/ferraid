//! The array-wide status envelope: ONE serde value-type document
//! ([`ArrayStatus`]) shared verbatim by the coordinator (which builds it
//! inline in its `Status` handler), the RPC wire (`rpc::StatusInfo` wraps it,
//! adding only daemon process facts), and the CLI (which renders it). There
//! is no daemon-internal snapshot type and no wire mirror to hand-copy
//! fields between.
//!
//! Per-operation metrics stay owned where they are produced: the core's
//! report structs ([`RebuildReport`], [`RecoveryReport`], [`ScrubReport`])
//! are embedded whole in the `*Summary` types here — the daemon adds only
//! the facts the core cannot know (wall-clock `duration_ms`, the
//! orchestration `error`, and for rebuild the config-side member identity).

use serde::{Deserialize, Serialize};

use crate::array::status::{OpKind, Progress};
use crate::array::{ArrayStats, DiskHealth, RebuildReport, RecoveryReport, ScrubReport};
use crate::disk::DiskMetrics;
use crate::disk_ref::DiskRef;
use crate::meta::{Guid, MemberRole, MemberState, MetadataMode, ParityScheme};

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
}

/// One in-flight background operation: the core's typed progress plus how
/// long it has been running (daemon-stamped — the core has no wall clock) and
/// optional live counters from the in-flight core report.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct OpProgress {
    pub progress: Progress,
    pub elapsed_ms: u64,
    /// In-flight parity repairs observed so far (scrub ops only).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub repaired_parity: Option<u64>,
    /// In-flight survivor read errors observed so far (rebuild ops only).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub read_errors: Option<u64>,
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
    /// `Some(msg)`: the rebuild failed; re-run replace with a fresh device.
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
    /// `None`: the sweep completed. `Some(msg)`: it aborted (typically a
    /// member failure; the array is then degraded — rebuild first).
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
/// `rpc::StatusInfo`, rendered by the CLI.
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
    /// Every in-flight background operation (recovery/rebuild/scrub) with
    /// its typed progress; empty when the array is idle.
    pub ops: Vec<OpProgress>,
    pub last_rebuild: Option<RebuildSummary>,
    pub last_scrub: Option<ScrubSummary>,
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
    /// Pool metadata persistence mode (`tail_all`, `parity_meta`, `off_array`).
    #[serde(default)]
    pub metadata_mode: MetadataMode,
    /// Positional parity coding scheme (`native`, `nonraid_pq`).
    #[serde(default)]
    pub parity_scheme: ParityScheme,
    /// True when the array is mounted/served strictly read-only.
    #[serde(default)]
    pub read_only: bool,
    /// Parity member names whose off-array intent log latched `intent_degraded`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub intent_degraded_members: Vec<String>,
    /// Non-fatal config redundancy warning (e.g. `SingleOffArrayCopy`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub config_redundancy_warning: Option<String>,
}

impl ArrayStatus {
    /// The in-flight operation of `kind`, if one is running.
    pub fn op(&self, kind: OpKind) -> Option<&OpProgress> {
        self.ops.iter().find(|o| o.progress.kind == kind)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
        assert_eq!(st.metadata_mode, MetadataMode::TailAll);
        assert_eq!(st.parity_scheme, ParityScheme::Native);
        assert!(!st.read_only);
        assert!(st.intent_degraded_members.is_empty());
        assert_eq!(st.config_redundancy_warning, None);

        // Empty optional vectors/options are skipped on serialization.
        let serialized = serde_json::to_value(&st).unwrap();
        assert!(serialized.get("intent_degraded_members").is_none());
        assert!(serialized.get("config_redundancy_warning").is_none());
    }
}
