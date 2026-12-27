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

use std::collections::BTreeMap;
use std::path::PathBuf;

use ferraid_core::array::IntentLocation;
use ferraid_core::blockdev::BlockDev;
use ferraid_core::config_store::{ConfigMirror, ConfigStoreError};
use ferraid_core::file_dev::FileDev;
use ferraid_core::meta::{ArrayMeta, Guid, MemberMeta, PayloadPartUuid};
use ferraid_proto::rpc::ConflictReason;

use crate::disk::device::{AnyExclusiveBacking, BackingOpenError, DeviceKey};
use crate::disk::select::PoolLocality;

pub use phase1::{InspectedPool, inspect_pool_readonly, phase1_lockless_consensus};
pub use recovery::{
    OpenedRecoveryPool, RecoveryReplica, RecoverySnapshot, inspect_replicas_for_recovery,
    open_replicas_for_recovery,
};
pub use resolve::{assemble_for_daemon, open_offline_pool, open_offline_pool_with_lock};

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

    #[error("{role} member {label} ({part_uuid}) is {reason}; re-run with --allow-degraded")]
    DegradedRequiresFlag {
        role: &'static str,
        label: String,
        part_uuid: PayloadPartUuid,
        reason: &'static str,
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
    /// Permit degraded assembly when data or parity members are missing/failed.
    pub allow_degraded: bool,
    /// Strictly read-only: skips config creation and roll-forward writes.
    pub read_only: bool,
    /// Permit opening a `PoolLocality::Foreign` pool without prior import.
    pub allow_foreign: bool,
    /// Optional host config directory (defaults to `default_host_pools_dir()` when `None`).
    pub host_config_dir: Option<PathBuf>,
    /// Override directory for daemon-owned parity intent logs and `rebuild.state`.
    pub intent_log_dir: Option<PathBuf>,
    /// Optional directory override for auto-scanning whole disks/images.
    pub scan_dir: Option<PathBuf>,
    /// When `true` and `devices` is empty, auto-scan `scan_dir` (or `/sys/block`).
    pub auto_scan_when_empty: bool,
    /// Reject on-disk config replicas belonging to any pool other than `pool`.
    pub reject_other_disk_pools: bool,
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
            allow_degraded: false,
            read_only: false,
            allow_foreign: false,
            host_config_dir: None,
            intent_log_dir: None,
            scan_dir: None,
            auto_scan_when_empty: true,
            reject_other_disk_pools: false,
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
    /// True when this member was `MemberState::Ok` in config but absent on disk.
    pub absent_ok: bool,
}

/// Unused disk/partition candidate available for resuming an interrupted `rebuild.state`.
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
