//! Unified pool assembly for daemon boot ([`assemble_for_daemon`]) and offline
//! administration ([`open_offline_pool`]).
//!
//! Uses a single non-generic `open_pool_locked` core over [`AnyExclusiveBacking`]
//! (never `O_EXCL` double-opening). Daemon assembly upgrades the held
//! `AnyExclusiveBacking` tokens directly to `UringDev` via
//! `UringDev::from_exclusive` and transforms the assembled
//! [`ConfigMirror<FileDev>`] via [`ferraid_core::config_store::ConfigMirror::try_map_replicas`].
//!
//! Absent members are represented cleanly as `MemberDisk::dev = None` (zero
//! sparse stand-in files). A single optional host config directory is used
//! (`--host-config-dir`, defaulting to `/var/lib/ferraid/pools`).

mod backing_store;
mod phase1;
mod recovery;
mod resolve;
mod resume;
#[cfg(test)]
mod tests;

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::path::PathBuf;

use ferraid_core::array::IntentLocation;
use ferraid_core::blockdev::BlockDev;
use ferraid_core::config_store::{ConfigMirror, ConfigStoreError};
use ferraid_core::file_dev::FileDev;
use ferraid_core::meta::{ArrayMeta, Guid, MemberMeta, MemberRole, MemberState, PayloadPartUuid};
use ferraid_proto::rpc::ConflictReason;
use serde::{Deserialize, Serialize};

use crate::disk::device::{AnyExclusiveBacking, BackingOpenError, DeviceKey};
use crate::disk::probe::ScanConfig;
use crate::disk::select::PoolLocality;

pub use backing_store::ClaimSession;
pub use phase1::{
    InspectedPool, active_ok_disk_slices, check_phase_drift,
    find_missing_active_members_in_selected, inspect_pool_readonly, phase1_lockless_consensus,
};
pub use recovery::{
    OpenedRecoveryPool, RecoveryReplica, RecoverySnapshot, inspect_replicas_for_recovery,
    open_replicas_for_recovery,
};
pub use resolve::{assemble_for_daemon, open_offline_pool, open_offline_pool_with_lock};

/// Standardized resolution guidance when missing active (`Ok`/`Clearing`/`Syncing`)
/// disks cannot be bypassed with `--allow-missing-disks`.
pub const MISSING_MEMBERS_HARD_RESOLUTION: &str = "reconnect the disk(s), mark them failed (`ferraid disk fail`), or replace them \
     (`ferraid disk replace`) before running other operations on this pool.";

/// One expected active (`Ok`, `Clearing`, or `Syncing`) pool member that could
/// not be found during discovery or assembly.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MissingMember {
    pub label: String,
    pub role: MemberRole,
    pub guid: Guid,
    pub state: MemberState,
    pub reason: String,
}

impl MissingMember {
    pub fn missing(m: &MemberMeta) -> Self {
        Self {
            label: m.label(),
            role: m.role(),
            guid: m.part_uuid.as_guid(),
            state: m.state,
            reason: "missing".to_string(),
        }
    }
}

/// Collect every active (`MemberState::Ok | Clearing | Syncing`) member in
/// `meta` (in canonical data-then-parity order, excluding any GUID in
/// `skip_guids`) whose `part_uuid` is absent from `is_present`.
pub fn collect_missing_active_members(
    meta: &ArrayMeta,
    skip_guids: &BTreeSet<Guid>,
    mut is_present: impl FnMut(Guid) -> bool,
) -> Vec<MissingMember> {
    meta.members_of(MemberRole::Data)
        .chain(meta.members_of(MemberRole::Parity))
        .filter(|m| m.state.is_active() && !skip_guids.contains(&m.part_uuid.as_guid()))
        .filter(|m| !is_present(m.part_uuid.as_guid()))
        .map(MissingMember::missing)
        .collect()
}

/// Return `Err(AssembleError::MissingMembers)` when `missing` is non-empty.
pub fn require_no_missing_members(
    meta: &ArrayMeta,
    missing: Vec<MissingMember>,
    overridable: bool,
) -> anyhow::Result<()> {
    if !missing.is_empty() {
        return Err(AssembleError::MissingMembers {
            pool: meta.array_name.to_string(),
            pool_guid: meta.array_guid.as_guid(),
            missing,
            overridable,
        }
        .into());
    }
    Ok(())
}

/// Require every active (`Ok`, `Clearing`, or `Syncing`) member in `meta`
/// (excluding `skip_guids`) to satisfy `is_present`.
pub fn require_active_members_present(
    meta: &ArrayMeta,
    skip_guids: &BTreeSet<Guid>,
    overridable: bool,
    is_present: impl FnMut(Guid) -> bool,
) -> anyhow::Result<()> {
    let missing = collect_missing_active_members(meta, skip_guids, is_present);
    require_no_missing_members(meta, missing, overridable)
}

/// Format the standardized missing-member lines (header, per-member rows, and
/// `--scan-dir` / `FERRAID_SCAN_DIRS` hint) shared across CLI errors and
/// read-only `inspect-config` warnings.
pub fn format_missing_members_lines(pool: &str, missing: &[MissingMember], dash: &str) -> String {
    let mut out = format!(
        "pool '{pool}' is missing {} expected member(s):\n",
        missing.len()
    );
    for m in missing {
        let _ = writeln!(
            out,
            "  {}  (role={}, state={}, guid={}) {dash} {}",
            m.label, m.role, m.state, m.guid, m.reason
        );
    }
    out.push_str(
        "If disks are image files or in a non-standard directory, pass --scan-dir <DIR>\n\
         (or set FERRAID_SCAN_DIRS=<DIR>).",
    );
    out
}

/// Format the full standardized missing-member error body (without leading
/// `error: ` prefix).
pub fn format_missing_members_error_body(
    pool: &str,
    missing: &[MissingMember],
    overridable: bool,
) -> String {
    let mut out = format_missing_members_lines(pool, missing, "—");
    out.push('\n');
    if overridable {
        out.push_str("To proceed anyway with missing disk(s), re-run with --allow-missing-disks.");
    } else {
        out.push_str("To resolve this, ");
        out.push_str(MISSING_MEMBERS_HARD_RESOLUTION);
    }
    out
}

/// Typed error returned by pool assembly ([`assemble_for_daemon`] and
/// [`open_offline_pool`]), preserving lower-crate source errors
/// (`BackingOpenError`, `ConfigStoreError`) in the error chain.
#[derive(Debug, thiserror::Error)]
pub enum AssembleError {
    #[error("backing device locked")]
    LockContention(#[source] BackingOpenError),

    #[error("{detail}")]
    ForeignPool {
        pool_name: String,
        pool_guid: Guid,
        detail: String,
    },

    #[error(
        "concurrent config drift detected during two-phase assembly for pool '{pool}' \
         (phase 1 seqno={phase1_seqno}, phase 2 seqno={phase2_seqno}); retry assembly"
    )]
    ConfigDrift {
        pool: String,
        phase1_seqno: u64,
        phase2_seqno: u64,
    },

    #[error("{detail}")]
    DeviceDrift { path: PathBuf, detail: String },

    #[error("{detail}")]
    NoConfigReplicas { detail: String },

    #[error("{op} for {pool_guid}")]
    CorruptConfig {
        pool_guid: Guid,
        op: &'static str,
        #[source]
        source: ConfigStoreError,
    },

    #[error("member identity binding failed for pool '{pool}': {detail}")]
    IdentityBindFailed { pool: String, detail: String },

    #[error("{}", format_missing_members_error_body(.pool, .missing, *.overridable))]
    MissingMembers {
        pool: String,
        pool_guid: Guid,
        missing: Vec<MissingMember>,
        /// True when `--allow-missing-disks` can override this refusal
        /// (`up`/`serve`/`pool import`/`pool recover`); false for offline
        /// mutations (`disk add`/`remove`/`rebind`, `pool rename`) that refuse
        /// missing members unconditionally.
        overridable: bool,
    },

    #[error("{detail}")]
    InvalidMemberBacking { detail: String },
}

impl AssembleError {
    /// Structured conflict reason when this assembly failure maps to CLI exit
    /// code `3` (`EXIT_CONFLICT`).
    pub fn conflict_reason(&self) -> Option<ConflictReason> {
        match self {
            Self::LockContention(_) => Some(ConflictReason::PoolLocked { holder_pid: None }),
            Self::ForeignPool { pool_guid, .. } => Some(ConflictReason::ForeignPoolNotImported {
                pool_guid: *pool_guid,
            }),
            _ => None,
        }
    }
}

/// Execution mode for `open_pool_locked`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OpenMode {
    /// Live coordinator boot: opens backing handles for `UringDev::from_exclusive`.
    Daemon { read_only: bool },
    /// Offline administration: keeps `FileDev` handles and rolls config forward
    /// unless `OpenPoolOptions::read_only` is true.
    Offline,
}

impl OpenMode {
    pub(super) fn read_only(self, opt_ro: bool) -> bool {
        match self {
            Self::Daemon { read_only } => read_only,
            Self::Offline => opt_ro,
        }
    }

    pub(super) fn always_exclusive(self) -> bool {
        matches!(self, Self::Daemon { .. })
    }
}

/// Options governing [`assemble_for_daemon`] and [`open_offline_pool`].
#[derive(Debug, Clone)]
pub struct OpenPoolOptions {
    /// Required non-empty pool name, full GUID, or unique `>= 4`-char hex prefix.
    pub pool: String,
    /// Permit proceeding when expected active (`Ok`/`Clearing`/`Syncing`) data
    /// or parity members are missing.
    pub allow_missing_disks: bool,
    /// Strictly read-only: skips config creation and roll-forward writes.
    pub read_only: bool,
    /// Permit opening a `PoolLocality::Foreign` pool without prior import.
    pub allow_foreign: bool,
    /// Optional host config directory (defaults to `default_host_pools_dir()` when `None`).
    pub host_config_dir: Option<PathBuf>,
    /// Override directory for daemon-owned parity intent logs and `checkpoints.state`.
    pub intent_log_dir: Option<PathBuf>,
    /// Unified disk discovery configuration (`/sys/block` UNION `extra_dirs`).
    pub scan: ScanConfig,
    /// Offline only: allow GPT Partition 2 replicas without a paired Partition 1 payload.
    pub allow_missing_payloads: bool,
    /// Offline only: tolerate identity binding errors (e.g. `disk rebind`).
    pub allow_bind_errors: bool,
    /// Offline only: explicitly claim the resolved target member's backing
    /// device(s) read-write even when `!member.has_config()` (e.g. `remove --wipe-metadata`).
    pub rw_member_spec: Option<String>,
}

impl OpenPoolOptions {
    /// Construct default options targeting required `pool`.
    pub fn for_pool(pool: impl Into<String>) -> Self {
        Self {
            pool: pool.into(),
            allow_missing_disks: false,
            read_only: false,
            allow_foreign: false,
            host_config_dir: None,
            intent_log_dir: None,
            scan: ScanConfig::default(),
            allow_missing_payloads: false,
            allow_bind_errors: false,
            rw_member_spec: None,
        }
    }
}

/// Identity tag for each replica inside `ConfigMirror`, aligned 1:1 with `mirror.replicas()`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MirrorReplicaTag {
    /// On-disk GPT Partition 2 replica belonging to member `part_uuid`.
    Disk(PayloadPartUuid),
    /// Host `config.img` replica at `path`.
    Host(PathBuf),
}

/// One assembled daemon member slot.
pub struct MemberDisk<D> {
    pub member: MemberMeta,
    /// Open, already-sliced backing device covering `[0..payload_len)`, or `None`
    /// when this member is absent (degraded boot / failed parity).
    pub dev: Option<D>,
    /// Logical payload length in bytes exposed to `ArrayCore`.
    pub payload_len: u64,
    /// Open, already-sliced Partition 2 config replica `[0..p2_len)` when present.
    pub meta_dev: Option<D>,
    /// Backing payload device path (empty when absent).
    pub path: PathBuf,
    /// Dedicated GPT `FERRAID_INTENT_TYPE_GUID` partition slice when resolved.
    pub intent_part: Option<(D, IntentLocation)>,
    /// True when this member was active (`Ok`, `Clearing`, or `Syncing`) in
    /// config but absent on disk.
    pub absent_ok: bool,
}

/// Unused disk/partition candidate available for resuming an interrupted `checkpoints.state`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResumeCandidate {
    pub spare_path: PathBuf,
    pub part_uuid: Option<Guid>,
    pub meta_part_uuid: Option<Guid>,
}

/// Assembled live pool ready for coordinator boot (`assemble_for_daemon`).
pub struct PoolAssembly<D: BlockDev> {
    pub meta: ArrayMeta,
    pub seqno: u64,
    pub locality: PoolLocality,
    pub data: Vec<MemberDisk<D>>,
    pub parity: Vec<MemberDisk<D>>,
    pub mirror: ConfigMirror<D, MirrorReplicaTag>,
    pub host_path: Option<PathBuf>,
    pub intent_log_dir: PathBuf,
    pub resume_candidates: Vec<ResumeCandidate>,
}

/// One present member disk opened offline. Payload and Partition 2 metadata are
/// kept cleanly separated (never smuggling `meta_slice` into `dev`).
pub struct OfflineDisk {
    pub member: MemberMeta,
    pub path: PathBuf,
    /// Open payload slice (`None` when only Partition 2 is present and
    /// `allow_missing_payloads == true`).
    pub dev: Option<FileDev>,
    /// Open Partition 2 `ConfigPage` slice (`Some` when present).
    pub meta_dev: Option<FileDev>,
    /// Dedicated GPT `FERRAID_INTENT_TYPE_GUID` partition slice when resolved.
    pub intent_part: Option<(FileDev, IntentLocation)>,
    pub payload_len: u64,
    /// Backing `DeviceKey` for payload slice (indexes into [`OfflinePool::locks`]).
    pub payload_key: Option<DeviceKey>,
    /// Backing `DeviceKey` for Partition 2 config slice (indexes into [`OfflinePool::locks`]).
    pub meta_key: Option<DeviceKey>,
    /// Backing `DeviceKey` for dedicated GPT intent partition (indexes into [`OfflinePool::locks`]).
    pub intent_key: Option<DeviceKey>,
    /// Backing path for dedicated GPT intent partition (may differ from `path`).
    pub intent_path: Option<PathBuf>,
}

/// Pool opened offline for direct root administration (`open_offline_pool`).
pub struct OfflinePool {
    pub meta: ArrayMeta,
    pub seqno: u64,
    pub locality: PoolLocality,
    pub mirror: ConfigMirror<FileDev, MirrorReplicaTag>,
    pub host_config_dir: PathBuf,
    pub host_path: Option<PathBuf>,
    /// Present member disks keyed by member `part_uuid`.
    pub disks: BTreeMap<Guid, OfflineDisk>,
    pub intent_log_dir: PathBuf,
    /// Exclusive `flock` handles kept alive for the lifetime of `OfflinePool`,
    /// ordered deterministically by [`DeviceKey`].
    pub locks: BTreeMap<DeviceKey, AnyExclusiveBacking>,
}

#[cfg(test)]
std::thread_local! {
    static PHASE1_AFTER_HOOK: std::cell::RefCell<Option<Box<dyn FnOnce()>>> =
        const { std::cell::RefCell::new(None) };
}

#[cfg(test)]
pub(super) fn run_phase1_after_hook() {
    PHASE1_AFTER_HOOK.with(|slot| {
        if let Some(hook) = slot.borrow_mut().take() {
            hook();
        }
    });
}
