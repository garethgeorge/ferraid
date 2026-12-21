//! Unified pool assembly for daemon boot ([`assemble_for_daemon`]) and offline
//! administration ([`open_offline_pool`]).
//!
//! Uses a single non-generic `open_pool_locked` core over [`AnyExclusiveBacking`]
//! (never `O_EXCL` double-opening). Daemon assembly upgrades the held
//! `AnyExclusiveBacking` tokens directly to `UringDev` via
//! [`UringDev::from_exclusive`] and transforms the assembled
//! [`ConfigMirror<FileDev>`] via [`ConfigMirror::try_map_devs`].
//!
//! Absent members are represented cleanly as `MemberDisk::dev = None` (zero
//! sparse stand-in files). Every host config directory is treated symmetrically
//! (no primary/secondary `idx > 0` branching).

use std::collections::{BTreeMap, BTreeSet};
use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};
use std::rc::Rc;

use anyhow::{Context, Result};
use ferraid_core::array::IntentLocation;
use ferraid_core::blockdev::BlockDev;
use ferraid_core::config_store::{
    AssembleReport, CommitPhase, ConfigMirror, ConfigStoreError, DecodedConfigPage, ReplicaId,
    read_best,
};
use ferraid_core::file_dev::FileDev;
use ferraid_core::meta::{
    ArrayMeta, Guid, MemberMeta, MemberRole, MemberState, MetaPartUuid, PartUuid, PayloadPartUuid,
    PoolGuid,
};
use ferraid_proto::rpc::ConflictReason;

use crate::disk::device::{
    AccessMode, AnyExclusiveBacking, BackingOpenError, DEFAULT_PARTUUID_DIR, DeviceKey,
    collect_related_block_devs_in, device_key_for, is_block_partition,
    lookup_kernel_partition_for_dev, lookup_kernel_partition_table_by_path,
    open_exclusive_backing_any, open_inspect_backing, resolve_parent_dev_num,
};
use crate::disk::gpt::{
    BIOS_BOOT_TYPE_GUID_BYTES, EFI_SYSTEM_TYPE_GUID_BYTES, FERRAID_INTENT_TYPE_GUID,
    FERRAID_INTENT_TYPE_GUID_BYTES, FERRAID_META_TYPE_GUID, FERRAID_META_TYPE_GUID_BYTES,
    FERRAID_PARITY_TYPE_GUID, GptTable, LINUX_SWAP_TYPE_GUID_BYTES,
    MICROSOFT_RESERVED_TYPE_GUID_BYTES, gpt_bytes_to_guid, try_read_gpt_any_lbs,
};
use crate::disk::host_config::{
    CONFIG_IMG_FILENAME, create_or_ensure_config_img, effective_intent_dir,
    resolve_host_config_dirs,
};
use crate::disk::identity_bind::{self, CandidateDevice, bind_array_members, guid_eq};
use crate::disk::intent_resolve::{
    ParityDiskAnchor, resolve_from_probed_disks, verify_intent_header_owner,
};
use crate::disk::probe::{ProbeOptions, ProbedConfigSlice, ProbedDisk, ProbedSlice, SliceOrigin};
use crate::disk::select::{PoolLocality, SelectPoolOptions, classify_pool_locality, select_pool};
use crate::io::uring_dev::{UringDev, UringReactor};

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

fn is_kernel_ebusy(err: &anyhow::Error) -> bool {
    err.chain()
        .filter_map(|cause| cause.downcast_ref::<BackingOpenError>())
        .any(BackingOpenError::is_kernel_ebusy)
}

fn is_lock_contention(err: &anyhow::Error) -> bool {
    err.chain()
        .filter_map(|cause| cause.downcast_ref::<BackingOpenError>())
        .any(BackingOpenError::is_lock_contention)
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
    fn read_only(self, opt_ro: bool) -> bool {
        match self {
            Self::Daemon { read_only } => read_only,
            Self::Offline => opt_ro,
        }
    }

    fn always_exclusive(self) -> bool {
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
    /// Equal host config directories (defaults to `[default_host_pools_dir()]` when empty).
    pub host_config_dirs: Vec<PathBuf>,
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
            host_config_dirs: Vec::new(),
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
    /// Byte offset inside the underlying backing file/device (`0` for kernel
    /// partitions, `p1_start` for virtual GPT slices on `.img` files).
    pub payload_offset: u64,
    /// Logical payload length in bytes exposed to `ArrayCore`.
    pub payload_len: u64,
    /// Open, already-sliced Partition 2 config replica `[0..p2_len)` when present.
    pub meta_dev: Option<D>,
    /// Backing payload device path (empty when absent).
    pub path: PathBuf,
    /// Separate metadata partition path when Partition 2 is a distinct kernel node.
    pub meta_path: Option<PathBuf>,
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
    pub assemble_report: AssembleReport,
    pub locality: PoolLocality,
    pub data: Vec<MemberDisk<D>>,
    pub parity: Vec<MemberDisk<D>>,
    pub mirror: ConfigMirror<D, MirrorReplicaTag>,
    pub host_paths: Vec<PathBuf>,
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
    /// Separate Partition 2 path when distinct from `path`.
    pub meta_path: Option<PathBuf>,
    pub payload_offset: u64,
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
    pub assemble_report: AssembleReport,
    pub locality: PoolLocality,
    pub mirror: ConfigMirror<FileDev, MirrorReplicaTag>,
    pub host_paths: Vec<PathBuf>,
    /// Present member disks keyed by member `part_uuid`.
    pub disks: BTreeMap<Guid, OfflineDisk>,
    pub intent_log_dir: PathBuf,
    /// Exclusive `flock` handles kept alive for the lifetime of `OfflinePool`,
    /// ordered deterministically by [`DeviceKey`].
    pub locks: BTreeMap<DeviceKey, AnyExclusiveBacking>,
}

// ---- Shared single-open backing store --------------------------------------

#[derive(Clone, Copy)]
struct SliceCoord {
    key: DeviceKey,
    off: u64,
    len: u64,
}

struct BackingStore {
    exclusive: BTreeMap<DeviceKey, AnyExclusiveBacking>,
    inspect: BTreeMap<DeviceKey, FileDev>,
    /// Cached UEFI GPT table parsed directly from each exclusively claimed
    /// backing fd (`None` for non-GPT backings such as kernel partition leaves
    /// or host `config.img` files).
    verified_gpts: BTreeMap<DeviceKey, Option<GptTable>>,
}

impl BackingStore {
    fn new() -> Self {
        Self {
            exclusive: BTreeMap::new(),
            inspect: BTreeMap::new(),
            verified_gpts: BTreeMap::new(),
        }
    }

    fn open_file_dev(
        &mut self,
        key: DeviceKey,
        path: &Path,
        access: AccessMode,
        exclusive: bool,
    ) -> Result<(FileDev, u64)> {
        if let Some(b) = self.exclusive.get(&key) {
            if access == AccessMode::ReadWrite && b.access() == AccessMode::ReadOnly {
                return Err(AssembleError::InvalidMemberBacking {
                    detail: format!(
                        "device {} ({key}) was already opened exclusively read-only; cannot upgrade cached handle to read-write",
                        path.display()
                    ),
                }
                .into());
            }
            return Ok((b.clone_file_dev()?, b.len_bytes()));
        }
        if let Some(f) = self.inspect.get(&key) {
            if exclusive {
                return Err(AssembleError::InvalidMemberBacking {
                    detail: format!(
                        "device {} was already opened non-exclusively; cannot upgrade to exclusive handle",
                        path.display()
                    ),
                }
                .into());
            }
            return Ok((f.clone(), f.len_bytes()));
        }
        if exclusive {
            let b = match open_exclusive_backing_any(path, access) {
                Ok(b) => b,
                Err(e) => match e.downcast::<BackingOpenError>() {
                    Ok(boe) if boe.is_lock_contention() => {
                        return Err(AssembleError::LockContention(boe).into());
                    }
                    Ok(boe) => return Err(boe.into()),
                    Err(other) => return Err(other),
                },
            };
            if b.key() != key {
                return Err(AssembleError::DeviceDrift {
                    path: path.to_path_buf(),
                    detail: format!(
                        "device identity changed while claiming {} (expected {key}, opened {}); retry assembly",
                        path.display(),
                        b.key()
                    ),
                }
                .into());
            }
            let len = b.len_bytes();
            let fdev = b.clone_file_dev()?;
            self.exclusive.insert(key, b);
            Ok((fdev, len))
        } else {
            let b = open_inspect_backing(path)?;
            if b.key() != key {
                return Err(AssembleError::DeviceDrift {
                    path: path.to_path_buf(),
                    detail: format!(
                        "device identity changed while inspecting {} (expected {key}, opened {}); retry assembly",
                        path.display(),
                        b.key()
                    ),
                }
                .into());
            }
            let fdev = b.into_file_dev()?;
            let len = fdev.len_bytes();
            self.inspect.insert(key, fdev.clone());
            Ok((fdev, len))
        }
    }

    fn slice_file_dev(
        &mut self,
        key: DeviceKey,
        path: &Path,
        off: u64,
        len: u64,
        access: AccessMode,
        exclusive: bool,
    ) -> Result<FileDev> {
        let (base, _) = self.open_file_dev(key, path, access, exclusive)?;
        base.slice(off, len)
            .with_context(|| format!("file slice [{}..{})", off, off.saturating_add(len)))
    }

    fn verified_gpt(&mut self, key: DeviceKey) -> Option<&GptTable> {
        if !self.verified_gpts.contains_key(&key) {
            let parsed = self.exclusive.get(&key).and_then(|b| {
                try_read_gpt_any_lbs(
                    b.as_file(),
                    b.len_bytes(),
                    u64::from(b.logical_bs()),
                    b.is_block(),
                )
            });
            self.verified_gpts.insert(key, parsed);
        }
        self.verified_gpts.get(&key).and_then(Option::as_ref)
    }

    /// Re-verify a Phase 2 claimed slice directly against the held exclusive fd
    /// (preventing GPT/partition layout TOCTOU between lockless Phase 1 probe
    /// and exclusive Phase 2 claim).
    #[allow(clippy::too_many_arguments)]
    fn verify_claimed_slice(
        &mut self,
        key: DeviceKey,
        path: &Path,
        expected_part_uuid: PartUuid,
        expected_off: u64,
        expected_len: u64,
        expected_type_guid: Option<&str>,
        whole_container: bool,
    ) -> Result<()> {
        let (is_part, dev_num, dev_len) = {
            let b = self.exclusive.get(&key).ok_or_else(|| {
                anyhow::anyhow!(
                    "internal error: slice {} ({key}) not held exclusively during verification",
                    path.display()
                )
            })?;
            (b.is_partition(), b.dev_num(), b.len_bytes())
        };

        if whole_container {
            if is_part {
                let id = lookup_kernel_partition_for_dev(dev_num).ok_or_else(|| {
                    AssembleError::DeviceDrift {
                        path: path.to_path_buf(),
                        detail: format!(
                            "claimed kernel partition {} ({expected_part_uuid}) lost verified parent GPT entry; retry assembly",
                            path.display()
                        ),
                    }
                })?;
                if id.part_uuid != expected_part_uuid {
                    return Err(AssembleError::DeviceDrift {
                        path: path.to_path_buf(),
                        detail: format!(
                            "claimed kernel partition {} PARTUUID changed after probe (expected {expected_part_uuid}, got {}); retry assembly",
                            path.display(),
                            id.part_uuid
                        ),
                    }
                    .into());
                }
                if let Some(ty) = expected_type_guid
                    && !guid_eq(&id.gpt_type_guid, ty)
                {
                    return Err(AssembleError::DeviceDrift {
                        path: path.to_path_buf(),
                        detail: format!(
                            "claimed kernel partition {} GPT type changed after probe (expected {ty}, got {}); retry assembly",
                            path.display(),
                            id.gpt_type_guid
                        ),
                    }
                    .into());
                }
                if expected_off != 0 || dev_len != expected_len {
                    return Err(AssembleError::DeviceDrift {
                        path: path.to_path_buf(),
                        detail: format!(
                            "claimed kernel partition {} bounds changed after probe (expected [0..+{expected_len}], got [0..+{dev_len}]); retry assembly",
                            path.display()
                        ),
                    }
                    .into());
                }
            } else if !expected_off
                .checked_add(expected_len)
                .is_some_and(|end| end <= dev_len)
            {
                return Err(AssembleError::DeviceDrift {
                    path: path.to_path_buf(),
                    detail: format!(
                        "claimed backing {} shrank after probe ({dev_len} B < {} B); retry assembly",
                        path.display(),
                        expected_off.saturating_add(expected_len)
                    ),
                }
                .into());
            }
            return Ok(());
        }

        let gpt = self
            .verified_gpt(key)
            .ok_or_else(|| AssembleError::DeviceDrift {
                path: path.to_path_buf(),
                detail: format!(
                    "claimed disk {} lost valid UEFI GPT after probe; retry assembly",
                    path.display()
                ),
            })?;
        let part = gpt
            .find_by_part_uuid(expected_part_uuid)
            .ok_or_else(|| AssembleError::DeviceDrift {
                path: path.to_path_buf(),
                detail: format!(
                    "claimed disk {} GPT no longer contains partition {expected_part_uuid}; retry assembly",
                    path.display()
                ),
            })?;
        let actual_off = part.start_bytes(gpt.logical_bs);
        let actual_len = part.len_bytes(gpt.logical_bs);
        if actual_off != expected_off || actual_len != expected_len {
            return Err(AssembleError::DeviceDrift {
                path: path.to_path_buf(),
                detail: format!(
                    "claimed disk {} partition {expected_part_uuid} layout shifted after probe \
                     (probed [{expected_off}..+{expected_len}], held GPT [{actual_off}..+{actual_len}]); retry assembly",
                    path.display()
                ),
            }
            .into());
        }
        if let Some(ty) = expected_type_guid {
            let actual_ty = part.type_guid_str();
            if !guid_eq(&actual_ty, ty) {
                return Err(AssembleError::DeviceDrift {
                    path: path.to_path_buf(),
                    detail: format!(
                        "claimed disk {} partition {expected_part_uuid} GPT type changed after probe \
                         (expected {ty}, got {actual_ty}); retry assembly",
                        path.display()
                    ),
                }
                .into());
            }
        }
        Ok(())
    }
}

struct ResolvedCoords {
    payload: Option<SliceCoord>,
    payload_offset: u64,
    payload_len: u64,
    meta: Option<SliceCoord>,
    path: PathBuf,
    meta_path: Option<PathBuf>,
    intent_part: Option<(SliceCoord, IntentLocation)>,
    intent_path: Option<PathBuf>,
}

struct OpenedPool {
    meta: ArrayMeta,
    seqno: u64,
    locality: PoolLocality,
    mirror: ConfigMirror<FileDev, (SliceCoord, MirrorReplicaTag)>,
    host_paths: Vec<PathBuf>,
    present: BTreeMap<Guid, ResolvedCoords>,
    store: BackingStore,
    intent_log_dir: PathBuf,
    disks: Vec<ProbedDisk>,
}

fn zero_write_report(seqno: u64) -> AssembleReport {
    AssembleReport {
        adopted_seqno: seqno,
        repropagated: Vec::new(),
        torn_adopted: false,
        tentative_discarded: false,
        tentative_rolled_forward: false,
    }
}

fn format_bind_errors(errors: &[identity_bind::BindError]) -> String {
    errors
        .iter()
        .map(ToString::to_string)
        .collect::<Vec<_>>()
        .join("; ")
}

fn is_special_gpt_type(gpt_type_guid: Option<&str>) -> bool {
    gpt_type_guid
        .is_some_and(|g| guid_eq(g, FERRAID_META_TYPE_GUID) || guid_eq(g, FERRAID_INTENT_TYPE_GUID))
}

/// True when `gpt_type_guid` is a Ferraid meta/intent type OR a firmware /
/// non-payload system partition (ESP, BIOS Boot, MSR, Linux Swap) that must
/// never be emitted as a resume spare payload candidate. Allows both data
/// partitions and `FERRAID_PARITY_TYPE_GUID` partitions.
fn is_non_payload_resume_gpt_type(gpt_type_guid: Option<&str>) -> bool {
    let Some(raw) = gpt_type_guid else {
        return false;
    };
    let Ok(parsed) = raw.parse::<Guid>() else {
        return false;
    };
    parsed == gpt_bytes_to_guid(&FERRAID_META_TYPE_GUID_BYTES)
        || parsed == gpt_bytes_to_guid(&FERRAID_INTENT_TYPE_GUID_BYTES)
        || parsed == gpt_bytes_to_guid(&EFI_SYSTEM_TYPE_GUID_BYTES)
        || parsed == gpt_bytes_to_guid(&BIOS_BOOT_TYPE_GUID_BYTES)
        || parsed == gpt_bytes_to_guid(&MICROSOFT_RESERVED_TYPE_GUID_BYTES)
        || parsed == gpt_bytes_to_guid(&LINUX_SWAP_TYPE_GUID_BYTES)
}

fn try_open_partition_leaf_for_member(
    array_guid: Guid,
    m: &MemberMeta,
    disks: &[ProbedDisk],
    payload_access: AccessMode,
    intent_access: AccessMode,
    store: &mut BackingStore,
) -> Result<Option<ResolvedCoords>> {
    let by_pu_path = Path::new(DEFAULT_PARTUUID_DIR).join(m.part_uuid.to_string());
    let Ok(canon) = std::fs::canonicalize(&by_pu_path) else {
        return Ok(None);
    };
    if !is_block_partition(&canon) {
        return Ok(None);
    }
    let Some(id) = lookup_kernel_partition_table_by_path(&canon) else {
        return Ok(None);
    };
    if id.part_uuid != m.part_uuid.into() {
        return Ok(None);
    }
    let invalid_type = match m.role() {
        MemberRole::Data => {
            guid_eq(&id.gpt_type_guid, FERRAID_META_TYPE_GUID)
                || guid_eq(&id.gpt_type_guid, FERRAID_PARITY_TYPE_GUID)
                || guid_eq(&id.gpt_type_guid, FERRAID_INTENT_TYPE_GUID)
        }
        MemberRole::Parity => is_special_gpt_type(Some(id.gpt_type_guid.as_str())),
    };
    if invalid_type {
        return Ok(None);
    }
    let Ok(md) = std::fs::metadata(&canon) else {
        return Ok(None);
    };
    let Some((key, dev_num, true)) = device_key_for(&md) else {
        return Ok(None);
    };
    let parent_dev_num = resolve_parent_dev_num(dev_num.0, dev_num.1);
    let (_, dev_len) = store.open_file_dev(key, &canon, payload_access, true)?;
    store.verify_claimed_slice(key, &canon, m.part_uuid.into(), 0, dev_len, None, true)?;
    let usable = m.usable_bytes;
    if usable > dev_len {
        return Err(AssembleError::InvalidMemberBacking {
            detail: format!(
                "member '{}' ({}) partition leaf {} too small: need {usable} B, partition has {dev_len} B",
                m.label(),
                m.part_uuid,
                canon.display()
            ),
        }
        .into());
    }
    let (intent_part, intent_path) =
        if m.role() == MemberRole::Parity && m.intent_part_uuid().is_some() {
            let anchor = ParityDiskAnchor {
                key: Some(key),
                dev_num: Some(dev_num),
                parent_dev_num,
            };
            match open_parity_intent_part(array_guid, m, &anchor, disks, intent_access, store)? {
                Some((coord, loc, p)) => (Some((coord, loc)), Some(p)),
                None => (None, None),
            }
        } else {
            (None, None)
        };
    Ok(Some(ResolvedCoords {
        payload: Some(SliceCoord {
            key,
            off: 0,
            len: usable,
        }),
        payload_offset: 0,
        payload_len: usable,
        meta: None,
        path: canon,
        meta_path: None,
        intent_part,
        intent_path,
    }))
}

fn open_parity_intent_part(
    array_guid: Guid,
    m: &MemberMeta,
    owner: &ParityDiskAnchor,
    disks: &[ProbedDisk],
    access: AccessMode,
    store: &mut BackingStore,
) -> Result<Option<(SliceCoord, IntentLocation, PathBuf)>> {
    let Some(intent_uuid) = m.intent_part_uuid() else {
        return Ok(None);
    };
    let label = m.label();
    let Some(resolved) = resolve_from_probed_disks(&label, intent_uuid, owner, disks)? else {
        log::warn!(
            "parity member '{label}' ({}) dedicated intent partition {intent_uuid} not found",
            m.part_uuid
        );
        return Ok(None);
    };

    let (_, dev_len) = store.open_file_dev(resolved.key, &resolved.path, access, true)?;
    let slice_len = resolved.slice_len.unwrap_or(dev_len);
    store.verify_claimed_slice(
        resolved.key,
        &resolved.path,
        intent_uuid.into(),
        resolved.slice_off,
        slice_len,
        Some(FERRAID_INTENT_TYPE_GUID),
        resolved.slice_len.is_none(),
    )?;
    if let Some(backing) = store.exclusive.get(&resolved.key) {
        verify_intent_header_owner(
            backing.as_file(),
            u64::from(backing.logical_bs()),
            resolved.slice_off,
            slice_len,
            array_guid,
            m.part_uuid,
            &label,
        )?;
    }

    Ok(Some((
        SliceCoord {
            key: resolved.key,
            off: resolved.slice_off,
            len: slice_len,
        },
        resolved.location,
        resolved.path,
    )))
}

fn find_slice_for_candidate<'a>(
    disks: &'a [ProbedDisk],
    cand: &CandidateDevice,
) -> Option<(&'a ProbedDisk, &'a ProbedSlice)> {
    for disk in disks {
        for slice in &disk.slices {
            if slice.path == cand.path
                && slice.part_uuid == cand.part_uuid
                && slice.slice_len == cand.dev_len_bytes
            {
                return Some((disk, slice));
            }
        }
    }
    None
}

fn check_phase_drift(
    p1_seqno: u64,
    p1_meta: &ArrayMeta,
    p2_seqno: u64,
    p2_meta: &ArrayMeta,
) -> Result<()> {
    if p2_seqno != p1_seqno || p2_meta != p1_meta {
        return Err(AssembleError::ConfigDrift {
            pool: p2_meta.array_name.to_string(),
            phase1_seqno: p1_seqno,
            phase2_seqno: p2_seqno,
        }
        .into());
    }
    Ok(())
}

/// Compute the allowed active `Ok` disk `meta_part_uuid` set for Phase 1
/// lockless consensus so stale/ejected or forked spares and `Failed` members
/// never poison `ConfigMirror::read_agree` or trigger deterministic drift
/// between Phase 1 and Phase 2.
///
/// Critical 2PC rule: when `best_page` is `Tentative(S+1)`, also union the `Ok`
/// `meta_part_uuid`s from every `Committed(S)` page at `seqno == S` across disk
/// and host replicas so a torn prepare replacing/failing a member still sees
/// the full `Committed(S)` membership and discards cleanly instead of falsely
/// rolling forward.
fn phase1_allowed_disk_meta_uuids(
    best_page: &DecodedConfigPage,
    disk_config_slices: &[ProbedConfigSlice],
    host_config_paths: &[PathBuf],
) -> BTreeSet<MetaPartUuid> {
    let mut allowed: BTreeSet<MetaPartUuid> = best_page
        .meta
        .members
        .iter()
        .filter(|m| m.state == MemberState::Ok)
        .filter_map(|m| m.meta_part_uuid)
        .collect();

    if best_page.phase == CommitPhase::Tentative
        && let Some(prev_seqno) = best_page.seqno.checked_sub(1)
    {
        for rep in disk_config_slices {
            if let Some(ref d) = rep.decoded
                && d.phase == CommitPhase::Committed
                && d.seqno == prev_seqno
            {
                for m in &d.meta.members {
                    if m.state == MemberState::Ok
                        && let Some(mpu) = m.meta_part_uuid
                    {
                        allowed.insert(mpu);
                    }
                }
            }
        }
        for cfg_path in host_config_paths {
            if !cfg_path.is_file() {
                continue;
            }
            if let Ok(b) = open_inspect_backing(cfg_path)
                && let Ok(fdev) = b.into_file_dev()
                && let Ok(Some(d)) = smol::block_on(read_best(&fdev, None))
                && d.phase == CommitPhase::Committed
                && d.seqno == prev_seqno
                && d.meta.array_guid == best_page.meta.array_guid
            {
                for m in &d.meta.members {
                    if m.state == MemberState::Ok
                        && let Some(mpu) = m.meta_part_uuid
                    {
                        allowed.insert(mpu);
                    }
                }
            }
        }
    }

    allowed
}

/// Phase 1 (strictly lockless RO consensus): open active discovered disk config
/// slices (filtered to `Ok` `meta_part_uuid`s, with `Committed(S)` union under
/// `Tentative(S+1)`) and *existing* host `config.img` files via
/// [`open_inspect_backing`] (zero `flock`, zero `O_EXCL`, NEVER calls
/// `create_or_ensure_config_img`) and run [`ConfigMirror::read_agree`] to
/// determine the active `ArrayMeta` and `seqno`.
fn phase1_lockless_consensus(
    array_guid: Guid,
    best_page: &DecodedConfigPage,
    disk_config_slices: &[ProbedConfigSlice],
    host_config_paths: &[PathBuf],
    allow_degraded: bool,
) -> Result<(ArrayMeta, u64)> {
    let allowed_meta_uuids =
        phase1_allowed_disk_meta_uuids(best_page, disk_config_slices, host_config_paths);
    let mut ro_store = BackingStore::new();
    let mut ro_inputs: Vec<(FileDev, ReplicaId)> = Vec::new();

    for rep in disk_config_slices {
        let meta_uuid = match rep.part_uuid {
            Some(u) => u,
            None => {
                let msg = format!(
                    "GPT Partition 2 {} is missing a valid non-zero metadata partition UUID",
                    rep.path.display()
                );
                if allow_degraded {
                    log::warn!("degraded probe: skipping {msg}");
                    continue;
                }
                return Err(AssembleError::InvalidMemberBacking { detail: msg }.into());
            }
        };
        if !allowed_meta_uuids.contains(&meta_uuid) {
            continue;
        }
        match ro_store.slice_file_dev(
            rep.key,
            &rep.path,
            rep.slice_off,
            rep.slice_len,
            AccessMode::ReadOnly,
            false,
        ) {
            Ok(slice) => ro_inputs.push((slice, ReplicaId::Disk(meta_uuid))),
            Err(e) if allow_degraded => {
                log::warn!(
                    "degraded probe: skipping unreadable GPT Partition 2 {}: {e:#}",
                    rep.path.display()
                );
            }
            Err(e) => return Err(e),
        }
    }

    // Phase 1 NEVER creates missing host config.img files — only inspect files
    // that already exist on disk.
    let mut seen_host_keys: BTreeSet<DeviceKey> = BTreeSet::new();
    for (dir_ordinal, cfg_path) in host_config_paths.iter().enumerate() {
        if !cfg_path.is_file() {
            continue;
        }
        let Ok(canon) = std::fs::canonicalize(cfg_path) else {
            continue;
        };
        let Ok(md) = std::fs::metadata(&canon) else {
            continue;
        };
        let Some((key, _, _)) = device_key_for(&md) else {
            continue;
        };
        if !seen_host_keys.insert(key) {
            continue;
        }
        match ro_store.open_file_dev(key, &canon, AccessMode::ReadOnly, false) {
            Ok((hdev, _)) => ro_inputs.push((hdev, ReplicaId::Host(dir_ordinal))),
            Err(e) => {
                log::warn!(
                    "ignoring unreadable host config {} during lockless phase 1: {e:#}",
                    cfg_path.display()
                );
            }
        }
    }

    if ro_inputs.is_empty() {
        return Err(AssembleError::NoConfigReplicas {
            detail: format!("no readable config replicas found for pool {array_guid}"),
        }
        .into());
    }
    let expected_pool_guid = PoolGuid::try_from(array_guid)?;
    let ro_mirror = smol::block_on(ConfigMirror::read_agree(
        ro_inputs,
        Some(&expected_pool_guid),
    ))
    .map_err(|source| AssembleError::CorruptConfig {
        pool_guid: array_guid,
        op: "assemble config",
        source,
    })?;
    Ok((ro_mirror.current(), ro_mirror.seqno()))
}

fn open_pool_locked(
    devices: &[PathBuf],
    opts: &OpenPoolOptions,
    mode: OpenMode,
) -> Result<OpenedPool> {
    let read_only = mode.read_only(opts.read_only);
    let auto_scanned = opts.auto_scan_when_empty && devices.is_empty();
    let host_dirs = resolve_host_config_dirs(&opts.host_config_dirs);

    let selected = select_pool(
        &opts.pool,
        devices,
        &SelectPoolOptions {
            host_config_dirs: host_dirs.clone(),
            include_host_configs: true,
            reject_other_disk_pools: opts.reject_other_disk_pools,
            probe: ProbeOptions {
                skip_unreadable: opts.allow_degraded || auto_scanned,
                scan_dir: opts.scan_dir.clone(),
                auto_scan_when_empty: opts.auto_scan_when_empty,
            },
        },
    )?;

    let array_guid = selected.array_guid;
    let locality = classify_pool_locality(array_guid, &host_dirs);
    if locality == PoolLocality::Foreign && !opts.allow_foreign {
        let dirs_desc = host_dirs
            .iter()
            .map(|d| d.display().to_string())
            .collect::<Vec<_>>()
            .join(", ");
        let pool_name = selected.best_meta.array_name.to_string();
        let detail = format!(
            "pool '{pool_name}' ({array_guid}) is FOREIGN (no {CONFIG_IMG_FILENAME} in [{dirs_desc}]); \
             run `ferraid pool import {pool_name}` to import it before starting"
        );
        return Err(AssembleError::ForeignPool {
            pool_name,
            pool_guid: array_guid,
            detail,
        }
        .into());
    }

    // ---- Phase 1: strictly lockless RO read_agree (zero locks, zero host file creation) ----
    let (p1_meta, p1_seqno) = phase1_lockless_consensus(
        array_guid,
        &selected.best_page,
        &selected.disk_config_slices,
        &selected.host_config_paths,
        opts.allow_degraded,
    )?;

    #[cfg(test)]
    run_phase1_after_hook();

    // ---- Phase 2: claim ONLY active replicas, active members, and active intents ----
    let all_member_meta_uuids: BTreeSet<MetaPartUuid> = p1_meta
        .members
        .iter()
        .filter_map(|m| m.meta_part_uuid)
        .collect();
    let ok_member_meta_uuids: BTreeSet<MetaPartUuid> = p1_meta
        .members
        .iter()
        .filter(|m| m.state == MemberState::Ok)
        .filter_map(|m| m.meta_part_uuid)
        .collect();

    let mut active_disk_reps: Vec<&ProbedConfigSlice> = Vec::new();
    for rep in &selected.disk_config_slices {
        match rep.part_uuid {
            Some(mpu) if ok_member_meta_uuids.contains(&mpu) => active_disk_reps.push(rep),
            Some(mpu) if all_member_meta_uuids.contains(&mpu) => {
                // Registered Failed member's P2: excluded from active ConfigMirror.
            }
            _ => {
                log::warn!(
                    "{}: carries this pool's config but is not in active config (stale/ejected spare?) — excluding",
                    rep.path.display()
                );
            }
        }
    }

    let all_cands: Vec<CandidateDevice> = selected
        .disks
        .iter()
        .flat_map(ProbedDisk::to_bind_candidates)
        .collect();
    let bind_res = bind_array_members(&p1_meta, &all_cands);

    // Compute `rw_keys` strictly from active `p1_meta` (active Ok P2 config
    // slices + active parity members' resolved dedicated intent partitions).
    let mut rw_keys: BTreeSet<DeviceKey> = active_disk_reps.iter().map(|r| r.key).collect();
    for m in p1_meta.members_of(MemberRole::Parity) {
        let Some(intent_uuid) = m.intent_part_uuid() else {
            continue;
        };
        let anchor = if let Some(binding) = bind_res.binding_for(m.part_uuid.as_guid())
            && let Some((disk, slice)) =
                find_slice_for_candidate(&selected.disks, &binding.candidate)
        {
            ParityDiskAnchor {
                key: Some(disk.key),
                dev_num: Some(disk.dev_num),
                parent_dev_num: match slice.origin {
                    SliceOrigin::GptVirtual => Some(disk.dev_num),
                    SliceOrigin::KernelPartitionLeaf => disk.parent_dev_num,
                },
            }
        } else {
            ParityDiskAnchor::default()
        };
        if let Ok(Some(resolved)) =
            resolve_from_probed_disks(&m.label(), intent_uuid, &anchor, &selected.disks)
        {
            rw_keys.insert(resolved.key);
        }
    }
    // Explicit offline RW opt-in (e.g. `remove --wipe-metadata` on `!has_config` targets).
    if mode == OpenMode::Offline
        && !read_only
        && let Some(ref spec) = opts.rw_member_spec
        && let Ok(target) = p1_meta.resolve_member_spec(spec)
    {
        if let Some(binding) = bind_res.binding_for(target.part_uuid.as_guid())
            && let Some((disk, _)) = find_slice_for_candidate(&selected.disks, &binding.candidate)
        {
            rw_keys.insert(disk.key);
        }
        if let Some(mpu) = target.meta_part_uuid
            && let Some(rep) = selected
                .disk_config_slices
                .iter()
                .find(|r| r.part_uuid == Some(mpu))
        {
            rw_keys.insert(rep.key);
        }
    }

    let rep_access = if read_only {
        AccessMode::ReadOnly
    } else {
        AccessMode::ReadWrite
    };
    let mut store = BackingStore::new();
    let mut mirror_inputs: Vec<(FileDev, ReplicaId, (SliceCoord, Option<PathBuf>))> = Vec::new();
    let mut opened_disk_reps: Vec<ProbedConfigSlice> = Vec::new();

    for rep in &active_disk_reps {
        let Some(meta_uuid) = rep.part_uuid else {
            continue;
        };
        match store.slice_file_dev(
            rep.key,
            &rep.path,
            rep.slice_off,
            rep.slice_len,
            rep_access,
            true,
        ) {
            Ok(slice) => {
                store.verify_claimed_slice(
                    rep.key,
                    &rep.path,
                    meta_uuid.into(),
                    rep.slice_off,
                    rep.slice_len,
                    Some(FERRAID_META_TYPE_GUID),
                    rep.is_whole_container(),
                )?;
                mirror_inputs.push((
                    slice,
                    ReplicaId::Disk(meta_uuid),
                    (
                        SliceCoord {
                            key: rep.key,
                            off: rep.slice_off,
                            len: rep.slice_len,
                        },
                        None,
                    ),
                ));
                opened_disk_reps.push((*rep).clone());
            }
            Err(e) if opts.allow_degraded && !is_lock_contention(&e) => {
                log::warn!(
                    "degraded probe: skipping unreadable GPT Partition 2 {}: {e:#}",
                    rep.path.display()
                );
            }
            Err(e) => return Err(e),
        }
    }

    // Symmetric equal-directory handling: create/ensure missing host config.img
    // files ONLY in Phase 2 (never in Phase 1). Warn/continue on non-contention
    // errors across ANY host config directory; propagate lock contention.
    let mut host_paths: Vec<PathBuf> = Vec::new();
    let mut seen_host_keys: BTreeSet<DeviceKey> = BTreeSet::new();
    let host_exclusive = mode.always_exclusive() || !read_only;
    for (dir_ordinal, cfg_path) in selected.host_config_paths.iter().enumerate() {
        if !read_only {
            if let Err(e) = create_or_ensure_config_img(cfg_path) {
                log::warn!(
                    "ignoring inaccessible host config dir entry {}: {e:#}",
                    cfg_path.display()
                );
                continue;
            }
        } else if !cfg_path.is_file() {
            continue;
        }
        let canon = match std::fs::canonicalize(cfg_path) {
            Ok(c) => c,
            Err(e) => {
                log::warn!(
                    "ignoring unresolvable host config {}: {e}",
                    cfg_path.display()
                );
                continue;
            }
        };
        let md = match std::fs::metadata(&canon) {
            Ok(m) => m,
            Err(e) => {
                log::warn!("ignoring unstatable host config {}: {e}", canon.display());
                continue;
            }
        };
        let Some((key, _, _)) = device_key_for(&md) else {
            continue;
        };
        if !seen_host_keys.insert(key) {
            log::warn!(
                "ignoring duplicate host config alias {} (same backing device as earlier dir)",
                cfg_path.display()
            );
            continue;
        }
        match store.open_file_dev(key, &canon, rep_access, host_exclusive) {
            Ok((hdev, len)) => {
                mirror_inputs.push((
                    hdev,
                    ReplicaId::Host(dir_ordinal),
                    (SliceCoord { key, off: 0, len }, Some(cfg_path.clone())),
                ));
                host_paths.push(cfg_path.clone());
            }
            Err(e) if is_lock_contention(&e) => return Err(e),
            Err(e) => {
                log::warn!(
                    "ignoring unreadable host config {}: {e:#}",
                    cfg_path.display()
                );
            }
        }
    }

    if mirror_inputs.is_empty() {
        return Err(AssembleError::NoConfigReplicas {
            detail: format!("no readable active config replicas found for pool {array_guid}"),
        }
        .into());
    }

    let expected_pool_guid = PoolGuid::try_from(array_guid)?;
    let mirror = smol::block_on(ConfigMirror::read_agree_tagged(
        mirror_inputs,
        Some(&expected_pool_guid),
    ))
    .map_err(|source| AssembleError::CorruptConfig {
        pool_guid: array_guid,
        op: "assemble config",
        source,
    })?;
    let meta = mirror.current();
    check_phase_drift(p1_seqno, &p1_meta, mirror.seqno(), &meta)?;

    if !bind_res.is_ok() && !opts.allow_bind_errors {
        return Err(AssembleError::IdentityBindFailed {
            pool: meta.array_name.to_string(),
            detail: format_bind_errors(&bind_res.errors),
        }
        .into());
    }

    let by_meta_uuid: BTreeMap<MetaPartUuid, &ProbedConfigSlice> = opened_disk_reps
        .iter()
        .filter_map(|r| r.part_uuid.map(|pu| (pu, r)))
        .collect();
    let all_disk_reps_by_meta: BTreeMap<MetaPartUuid, &ProbedConfigSlice> = selected
        .disk_config_slices
        .iter()
        .filter_map(|r| r.part_uuid.map(|pu| (pu, r)))
        .collect();

    let payload_access_for = |key: DeviceKey| -> AccessMode {
        match mode {
            OpenMode::Daemon { read_only: ro } => {
                if ro {
                    AccessMode::ReadOnly
                } else {
                    AccessMode::ReadWrite
                }
            }
            OpenMode::Offline => {
                if !read_only && rw_keys.contains(&key) {
                    AccessMode::ReadWrite
                } else {
                    AccessMode::ReadOnly
                }
            }
        }
    };

    let mut present: BTreeMap<Guid, ResolvedCoords> = BTreeMap::new();
    for m in meta
        .members_of(MemberRole::Data)
        .chain(meta.members_of(MemberRole::Parity))
    {
        let opened_rep = m
            .meta_part_uuid
            .and_then(|mpu| by_meta_uuid.get(&mpu).copied());
        let any_rep = m
            .meta_part_uuid
            .and_then(|mpu| all_disk_reps_by_meta.get(&mpu).copied());
        let meta_coord = opened_rep.map(|r| SliceCoord {
            key: r.key,
            off: r.slice_off,
            len: r.slice_len,
        });

        if let Some(binding) = bind_res.binding_for(m.part_uuid.as_guid()) {
            let (disk, slice) = find_slice_for_candidate(&selected.disks, &binding.candidate)
                .ok_or_else(|| {
                    anyhow::anyhow!(
                        "bound device {} for member '{}' missing from probed slice list",
                        binding.candidate.path.display(),
                        m.label()
                    )
                })?;
            let p_access = payload_access_for(disk.key);
            match store.open_file_dev(disk.key, &slice.path, p_access, true) {
                Ok(_) => {
                    store.verify_claimed_slice(
                        disk.key,
                        &slice.path,
                        m.part_uuid.into(),
                        slice.slice_off,
                        slice.slice_len,
                        None,
                        slice.origin == SliceOrigin::KernelPartitionLeaf,
                    )?;
                }
                Err(e) if !m.has_config() && is_kernel_ebusy(&e) => {
                    if let Some(rc) = try_open_partition_leaf_for_member(
                        array_guid,
                        m,
                        &selected.disks,
                        p_access,
                        rep_access,
                        &mut store,
                    )? {
                        present.insert(m.part_uuid.as_guid(), rc);
                        continue;
                    }
                    return Err(e);
                }
                Err(e) => return Err(e),
            }

            let (intent_part, intent_path) =
                if m.role() == MemberRole::Parity && m.intent_part_uuid().is_some() {
                    let slice_parent = match slice.origin {
                        SliceOrigin::GptVirtual => Some(disk.dev_num),
                        SliceOrigin::KernelPartitionLeaf => disk.parent_dev_num,
                    };
                    let anchor = ParityDiskAnchor {
                        key: Some(disk.key),
                        dev_num: Some(disk.dev_num),
                        parent_dev_num: slice_parent,
                    };
                    match open_parity_intent_part(
                        array_guid,
                        m,
                        &anchor,
                        &selected.disks,
                        rep_access,
                        &mut store,
                    )? {
                        Some((coord, loc, p)) => (Some((coord, loc)), Some(p)),
                        None => (None, None),
                    }
                } else {
                    (None, None)
                };

            let usable = m.usable_bytes;
            if usable > slice.slice_len {
                return Err(AssembleError::InvalidMemberBacking {
                    detail: format!(
                        "member '{}' ({}) backing {} too small: need {usable} B, slice has {} B",
                        m.label(),
                        m.part_uuid,
                        slice.path.display(),
                        slice.slice_len
                    ),
                }
                .into());
            }
            let meta_coord = meta_coord.or_else(|| {
                any_rep.and_then(|r| {
                    (r.key == disk.key).then_some(SliceCoord {
                        key: r.key,
                        off: r.slice_off,
                        len: r.slice_len,
                    })
                })
            });
            let meta_path = any_rep
                .and_then(|r| (r.slice_off == 0 && disk.key != r.key).then(|| r.path.clone()));
            present.insert(
                m.part_uuid.as_guid(),
                ResolvedCoords {
                    payload: Some(SliceCoord {
                        key: disk.key,
                        off: slice.slice_off,
                        len: usable,
                    }),
                    payload_offset: slice.slice_off,
                    payload_len: usable,
                    meta: meta_coord,
                    path: slice.path.clone(),
                    meta_path,
                    intent_part,
                    intent_path,
                },
            );
        } else if auto_scanned
            && !m.has_config()
            && let Some(rc) = try_open_partition_leaf_for_member(
                array_guid,
                m,
                &selected.disks,
                if read_only {
                    AccessMode::ReadOnly
                } else {
                    AccessMode::ReadWrite
                },
                rep_access,
                &mut store,
            )?
        {
            present.insert(m.part_uuid.as_guid(), rc);
        } else if opts.allow_missing_payloads
            && let Some(r) = opened_rep
        {
            let (intent_part, intent_path) =
                if m.role() == MemberRole::Parity && m.intent_part_uuid().is_some() {
                    let rep_parent = if r.is_whole_container() {
                        None
                    } else {
                        selected
                            .disks
                            .iter()
                            .find(|d| d.key == r.key)
                            .map(|d| d.dev_num)
                    };
                    let anchor = ParityDiskAnchor {
                        key: Some(r.key),
                        dev_num: None,
                        parent_dev_num: rep_parent,
                    };
                    match open_parity_intent_part(
                        array_guid,
                        m,
                        &anchor,
                        &selected.disks,
                        rep_access,
                        &mut store,
                    )? {
                        Some((coord, loc, p)) => (Some((coord, loc)), Some(p)),
                        None => (None, None),
                    }
                } else {
                    (None, None)
                };
            present.insert(
                m.part_uuid.as_guid(),
                ResolvedCoords {
                    payload: None,
                    payload_offset: 0,
                    payload_len: m.usable_bytes,
                    meta: meta_coord,
                    path: r.path.clone(),
                    meta_path: (r.slice_off == 0).then(|| r.path.clone()),
                    intent_part,
                    intent_path,
                },
            );
        }
    }

    // Narrow ConfigMirror to active `MemberState::Ok && has_config` disk P2
    // replicas + all host `config.img` replicas, re-tagging disk replicas with
    // their owning `PayloadPartUuid`.
    let active_meta_uuids: BTreeMap<MetaPartUuid, PayloadPartUuid> = meta
        .members
        .iter()
        .filter_map(|m| {
            let mpu = m.meta_part_uuid?;
            (m.state == MemberState::Ok && present.contains_key(&m.part_uuid.as_guid()))
                .then_some((mpu, m.part_uuid))
        })
        .collect();
    let mirror = mirror.filter_map_tags(|id, (coord, host_path)| match id {
        ReplicaId::Disk(mpu) => active_meta_uuids
            .get(&mpu)
            .copied()
            .map(|member_pu| (coord, MirrorReplicaTag::Disk(member_pu))),
        ReplicaId::Host(_) => Some((
            coord,
            MirrorReplicaTag::Host(host_path.expect("host replica carries path")),
        )),
    });
    if mirror.total_replicas() == 0 {
        return Err(AssembleError::NoConfigReplicas {
            detail: format!(
                "no active config replicas remain for pool '{}'",
                meta.array_name
            ),
        }
        .into());
    }

    let seqno = mirror.seqno();
    let intent_log_dir = effective_intent_dir(opts.intent_log_dir.as_deref(), &host_dirs);

    Ok(OpenedPool {
        meta,
        seqno,
        locality,
        mirror,
        host_paths,
        present,
        store,
        intent_log_dir,
        disks: selected.disks,
    })
}

/// Open a pool offline for direct root administration, rolling config forward
/// unless `opts.read_only` is true.
pub fn open_offline_pool(devices: &[PathBuf], opts: &OpenPoolOptions) -> Result<OfflinePool> {
    let mut opened = open_pool_locked(devices, opts, OpenMode::Offline)?;
    let slice_opt = |coord: Option<SliceCoord>, store: &BackingStore| -> Result<Option<FileDev>> {
        let Some(c) = coord else {
            return Ok(None);
        };
        let base = store
            .exclusive
            .get(&c.key)
            .ok_or_else(|| anyhow::anyhow!("missing exclusive FileDev for key {}", c.key))?
            .clone_file_dev()?;
        Ok(Some(base.slice(c.off, c.len).map_err(|e| {
            anyhow::anyhow!(
                "file slice [{}..{}): {e}",
                c.off,
                c.off.saturating_add(c.len)
            )
        })?))
    };

    let mut disks: BTreeMap<Guid, OfflineDisk> = BTreeMap::new();
    for m in opened
        .meta
        .members_of(MemberRole::Data)
        .chain(opened.meta.members_of(MemberRole::Parity))
    {
        let Some(rc) = opened.present.remove(&m.part_uuid.as_guid()) else {
            continue;
        };
        let payload_key = rc.payload.map(|c| c.key);
        let meta_key = rc.meta.map(|c| c.key);
        let intent_key = rc.intent_part.map(|(c, _)| c.key);
        let dev = slice_opt(rc.payload, &opened.store)?;
        let meta_dev = slice_opt(rc.meta, &opened.store)?;
        let intent_part = match rc.intent_part {
            Some((coord, loc)) => {
                let d = slice_opt(Some(coord), &opened.store)?.expect("coord was Some");
                Some((d, loc))
            }
            None => None,
        };
        disks.insert(
            m.part_uuid.as_guid(),
            OfflineDisk {
                member: m.clone(),
                path: rc.path,
                dev,
                meta_dev,
                intent_part,
                meta_path: rc.meta_path,
                payload_offset: rc.payload_offset,
                payload_len: rc.payload_len,
                payload_key,
                meta_key,
                intent_key,
                intent_path: rc.intent_path,
            },
        );
    }

    let (mirror, assemble_report) = if opts.read_only {
        (
            opened.mirror.filter_map_tags(|_, (_, tag)| Some(tag)),
            zero_write_report(opened.seqno),
        )
    } else {
        let mut m = opened.mirror.filter_map_tags(|_, (_, tag)| Some(tag));
        let rep =
            smol::block_on(m.roll_forward()).map_err(|source| AssembleError::CorruptConfig {
                pool_guid: opened.meta.array_guid.as_guid(),
                op: "roll forward config",
                source,
            })?;
        (m, rep)
    };

    Ok(OfflinePool {
        meta: opened.meta,
        seqno: opened.seqno,
        assemble_report,
        locality: opened.locality,
        mirror,
        host_paths: opened.host_paths,
        disks,
        intent_log_dir: opened.intent_log_dir,
        locks: opened.store.exclusive,
    })
}

fn slice_uring(devs: &BTreeMap<DeviceKey, UringDev>, coord: SliceCoord) -> Result<UringDev> {
    let base = devs
        .get(&coord.key)
        .ok_or_else(|| anyhow::anyhow!("missing UringDev for key {}", coord.key))?;
    base.slice(coord.off, coord.len).map_err(|e| {
        anyhow::anyhow!(
            "uring slice [{}..{}): {e}",
            coord.off,
            coord.off.saturating_add(coord.len)
        )
    })
}

/// Assemble a pool for the live daemon coordinator on `reactor`.
///
/// Defers `ConfigMirror::roll_forward` so `coordinator::boot` can run
/// `roll_forward_reporting_failed` on the reactor thread and drop unreachable
/// host replicas when survivors remain.
pub fn assemble_for_daemon(
    devices: &[PathBuf],
    opts: &OpenPoolOptions,
    reactor: &Rc<UringReactor>,
) -> Result<PoolAssembly<UringDev>> {
    let mut opened = open_pool_locked(
        devices,
        opts,
        OpenMode::Daemon {
            read_only: opts.read_only,
        },
    )?;

    // Upgrade every held ExclusiveBacking token directly to UringDev (zero double-open),
    // recording every claimed backing key (active payloads, metas, intents, hosts)
    // for `ClaimedDeviceSet`.
    let claimed_keys: Vec<DeviceKey> = opened.store.exclusive.keys().copied().collect();
    let mut uring_devs: BTreeMap<DeviceKey, UringDev> = BTreeMap::new();
    for (key, backing) in opened.store.exclusive {
        uring_devs.insert(key, UringDev::from_exclusive(backing, (**reactor).clone()));
    }

    // Transform ConfigMirror<FileDev, (SliceCoord, MirrorReplicaTag)> ->
    // ConfigMirror<UringDev, MirrorReplicaTag> preserving cached A/B state.
    let mirror =
        opened
            .mirror
            .try_map_replicas::<_, _, anyhow::Error, _>(|_fdev, _id, (coord, tag)| {
                Ok((slice_uring(&uring_devs, coord)?, tag))
            })?;

    let build_present_member =
        |m: &MemberMeta, rc: ResolvedCoords| -> Result<MemberDisk<UringDev>> {
            let dev = rc
                .payload
                .map(|c| slice_uring(&uring_devs, c))
                .transpose()?;
            let meta_dev = rc.meta.map(|c| slice_uring(&uring_devs, c)).transpose()?;
            let intent_part = match rc.intent_part {
                Some((c, loc)) => Some((slice_uring(&uring_devs, c)?, loc)),
                None => None,
            };
            Ok(MemberDisk {
                member: m.clone(),
                dev,
                payload_offset: rc.payload_offset,
                payload_len: rc.payload_len,
                meta_dev,
                path: rc.path,
                meta_path: rc.meta_path,
                intent_part,
                absent_ok: false,
            })
        };

    let absent_member = |m: &MemberMeta, payload_len: u64, absent_ok: bool| MemberDisk {
        member: m.clone(),
        dev: None,
        payload_offset: 0,
        payload_len,
        meta_dev: None,
        path: PathBuf::new(),
        meta_path: None,
        intent_part: None,
        absent_ok,
    };

    let mut data: Vec<MemberDisk<UringDev>> = Vec::new();
    for m in opened.meta.members_of(MemberRole::Data) {
        match (m.state, opened.present.remove(&m.part_uuid.as_guid())) {
            (MemberState::Ok, Some(rc)) => data.push(build_present_member(m, rc)?),
            (MemberState::Failed, Some(rc)) if opts.allow_degraded => {
                log::warn!(
                    "data member {} ({}) is marked failed; attaching it held failed \
                     (reads reconstruct via parity) — `replace`/`reattach` it to restore redundancy",
                    m.label(),
                    m.part_uuid
                );
                data.push(build_present_member(m, rc)?);
            }
            (_, None) if opts.allow_degraded => {
                log::warn!(
                    "data member {} ({}) is absent; keeping slot absent held failed",
                    m.label(),
                    m.part_uuid
                );
                data.push(absent_member(m, m.usable_bytes, m.state == MemberState::Ok));
            }
            (MemberState::Failed, _) => {
                return Err(AssembleError::DegradedRequiresFlag {
                    role: "data",
                    label: m.label(),
                    part_uuid: m.part_uuid,
                    reason: "marked failed",
                }
                .into());
            }
            (MemberState::Ok, None) => {
                return Err(AssembleError::DegradedRequiresFlag {
                    role: "data",
                    label: m.label(),
                    part_uuid: m.part_uuid,
                    reason: "missing",
                }
                .into());
            }
        }
    }

    let layout = opened.meta.to_layout().context("config geometry")?;
    let io_align = u64::from(opened.meta.io_align);
    let parity_cover =
        layout.required_parity_len_aligned(data.iter().map(|d| d.payload_len), io_align);

    let mut parity: Vec<MemberDisk<UringDev>> = Vec::new();
    for m in opened.meta.members_of(MemberRole::Parity) {
        match (m.state, opened.present.remove(&m.part_uuid.as_guid())) {
            (MemberState::Ok, Some(rc)) | (MemberState::Failed, Some(rc)) => {
                if m.state == MemberState::Failed {
                    log::warn!(
                        "parity member {} ({}) is marked failed; attaching it held failed until replaced",
                        m.label(),
                        m.part_uuid
                    );
                }
                parity.push(build_present_member(m, rc)?);
            }
            (MemberState::Failed, None) => {
                log::warn!(
                    "parity member {} ({}) is failed and absent; keeping slot absent",
                    m.label(),
                    m.part_uuid
                );
                parity.push(absent_member(m, parity_cover.max(m.usable_bytes), false));
            }
            (MemberState::Ok, None) if opts.allow_degraded => {
                log::warn!(
                    "parity member {} ({}) is absent; keeping slot absent held failed",
                    m.label(),
                    m.part_uuid
                );
                parity.push(absent_member(m, parity_cover.max(m.usable_bytes), true));
            }
            (MemberState::Ok, None) => {
                return Err(AssembleError::DegradedRequiresFlag {
                    role: "parity",
                    label: m.label(),
                    part_uuid: m.part_uuid,
                    reason: "missing",
                }
                .into());
            }
        }
    }

    let resume_candidates = if !opts.read_only {
        collect_resume_candidates(&claimed_keys, &data, &parity, &opened.disks)
    } else {
        Vec::new()
    };

    Ok(PoolAssembly {
        meta: opened.meta,
        seqno: opened.seqno,
        assemble_report: zero_write_report(opened.seqno),
        locality: opened.locality,
        data,
        parity,
        mirror,
        host_paths: opened.host_paths,
        intent_log_dir: opened.intent_log_dir,
        resume_candidates,
    })
}

/// Set of physical backing devices — and for Linux block devices, their full
/// sysfs parent-disk / child-partition closure — claimed by active payload,
/// metadata, or dedicated intent handles.
#[derive(Debug, Default)]
pub(crate) struct ClaimedDeviceSet {
    keys: BTreeSet<DeviceKey>,
    block_devs: BTreeSet<(u32, u32)>,
    inodes: BTreeSet<(u64, u64)>,
    paths: BTreeSet<PathBuf>,
}

impl ClaimedDeviceSet {
    pub(crate) fn claim_block_dev_in(&mut self, sysfs_root: &Path, major: u32, minor: u32) {
        for (maj, min) in collect_related_block_devs_in(sysfs_root, major, minor) {
            self.block_devs.insert((maj, min));
            self.keys.insert(DeviceKey::Block(maj, min));
        }
    }

    pub(crate) fn claim_device_key_in(&mut self, sysfs_root: &Path, key: DeviceKey) {
        self.keys.insert(key);
        if let DeviceKey::Block(maj, min) = key {
            self.claim_block_dev_in(sysfs_root, maj, min);
        }
    }

    pub(crate) fn claim_inode(&mut self, ino: (u64, u64)) {
        self.inodes.insert(ino);
    }

    pub(crate) fn claim_path_in(&mut self, sysfs_root: &Path, path: &Path) {
        let canon = std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
        if let Ok(m) = std::fs::metadata(&canon) {
            self.inodes.insert((m.dev(), m.ino()));
            if let Some((k, _, _)) = device_key_for(&m) {
                self.claim_device_key_in(sysfs_root, k);
            }
        }
        self.paths.insert(canon);
    }

    pub(crate) fn claim_probed_parents(&mut self, disks: &[ProbedDisk]) {
        for disk in disks {
            if self.keys.contains(&disk.key)
                && let Some((pmaj, pmin)) = disk.parent_dev_num
            {
                self.block_devs.insert((pmaj, pmin));
                self.keys.insert(DeviceKey::Block(pmaj, pmin));
            }
        }
    }

    pub(crate) fn is_path_claimed(&self, path: &Path) -> bool {
        let canon = std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
        self.paths.contains(&canon)
            || std::fs::metadata(&canon).is_ok_and(|m| {
                self.inodes.contains(&(m.dev(), m.ino()))
                    || device_key_for(&m).is_some_and(|(k, _, _)| self.keys.contains(&k))
            })
    }

    pub(crate) fn is_disk_claimed(&self, disk: &ProbedDisk) -> bool {
        self.keys.contains(&disk.key)
            || (disk.is_block && self.block_devs.contains(&disk.dev_num))
            || self.is_path_claimed(&disk.path)
    }
}

fn collect_resume_candidates_with_claimed(
    claimed: &ClaimedDeviceSet,
    disks: &[ProbedDisk],
) -> Vec<ResumeCandidate> {
    let mut out: Vec<ResumeCandidate> = Vec::new();
    for disk in disks {
        if claimed.is_disk_claimed(disk) {
            continue;
        }
        let disk_meta_uuid = (disk.config_slices.len() == 1)
            .then(|| disk.config_slices[0].part_uuid)
            .flatten();
        for slice in &disk.slices {
            if is_non_payload_resume_gpt_type(slice.gpt_type_guid.as_deref())
                || claimed.is_path_claimed(&slice.path)
            {
                continue;
            }
            if let Some(pu) = slice.part_uuid {
                let already = out
                    .iter()
                    .any(|c| c.spare_path == slice.path && c.part_uuid == Some(pu));
                if !already {
                    out.push(ResumeCandidate {
                        spare_path: slice.path.clone(),
                        part_uuid: Some(pu),
                        meta_part_uuid: disk_meta_uuid.map(MetaPartUuid::as_guid),
                    });
                }
            }
        }
    }
    out
}

fn collect_resume_candidates(
    claimed_keys: &[DeviceKey],
    data: &[MemberDisk<UringDev>],
    parity: &[MemberDisk<UringDev>],
    disks: &[ProbedDisk],
) -> Vec<ResumeCandidate> {
    let sysfs_root = Path::new("/sys");
    let mut claimed = ClaimedDeviceSet::default();
    for &key in claimed_keys {
        claimed.claim_device_key_in(sysfs_root, key);
    }
    for md in data.iter().chain(parity.iter()) {
        if let Some(ref dev) = md.dev
            && let Some(ino) = dev.dev_inode()
        {
            claimed.claim_inode(ino);
        }
        if md.dev.is_none() {
            continue;
        }
        for p in std::iter::once(&md.path).chain(md.meta_path.iter()) {
            claimed.claim_path_in(sysfs_root, p);
        }
    }
    claimed.claim_probed_parents(disks);
    collect_resume_candidates_with_claimed(&claimed, disks)
}

#[cfg(test)]
std::thread_local! {
    static PHASE1_AFTER_HOOK: std::cell::RefCell<Option<Box<dyn FnOnce()>>> =
        const { std::cell::RefCell::new(None) };
}

#[cfg(test)]
fn run_phase1_after_hook() {
    PHASE1_AFTER_HOOK.with(|slot| {
        if let Some(hook) = slot.borrow_mut().take() {
            hook();
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::disk::gpt::{generate_gpt_uuid, plan_member_gpt, write_gpt_layout};
    use crate::disk::host_config::host_config_path;
    use crate::test_support::{make_sparse, tempdir};
    use ferraid_core::meta::{
        ARRAY_META_FORMAT_VERSION, ConfigPlacement, DEFAULT_IO_ALIGN, PoolName,
    };
    use ferraid_core::parity::{DataSlot, ParityKind};
    use std::fs::OpenOptions;

    fn guid(seed: u8) -> Guid {
        let mut b = [0u8; 16];
        for (i, slot) in b.iter_mut().enumerate() {
            *slot = seed.wrapping_mul(37).wrapping_add(i as u8);
        }
        Guid(b)
    }

    fn write_member_gpt(
        path: &Path,
        role: MemberRole,
        label: &str,
        pool_name: &str,
        has_cfg: bool,
    ) -> (Guid, Guid, u64, Option<(PathBuf, u64, u64)>) {
        let disk_len: u64 = 20 << 20;
        let lbs: u64 = 512;
        make_sparse(path, disk_len);
        let planned = plan_member_gpt(disk_len, lbs, role, label, pool_name, has_cfg, 0).unwrap();
        let pu = planned.payload.part_uuid_guid();
        let p1_len = planned.payload.len_bytes(lbs);
        let (mu, p2_coord) = match planned.meta {
            Some(ref meta) => (
                meta.part_uuid_guid(),
                Some((
                    path.to_path_buf(),
                    meta.start_bytes(lbs),
                    meta.len_bytes(lbs),
                )),
            ),
            None => (Guid::ZERO, None),
        };
        let parts = planned.partitions();
        let f = OpenOptions::new()
            .read(true)
            .write(true)
            .open(path)
            .unwrap();
        write_gpt_layout(&f, disk_len, lbs, generate_gpt_uuid().unwrap(), &parts).unwrap();
        (pu, mu, p1_len, p2_coord)
    }

    fn format_gpt_pool_fixture(
        name: &str,
        data_paths: &[PathBuf],
        parity_path: &Path,
        host_dirs: &[PathBuf],
        placement: ConfigPlacement,
    ) -> (Guid, Vec<Guid>, Guid) {
        let pool_guid = guid(name.bytes().fold(1u8, |a, b| a.wrapping_add(b)));
        let p_has_cfg = placement != ConfigPlacement::Host;
        let d_has_cfg = placement == ConfigPlacement::All;

        let mut data_pus = Vec::new();
        let mut members = Vec::new();
        let mut p2_slices = Vec::new();

        for (i, path) in data_paths.iter().enumerate() {
            let label = format!("data-{i}");
            let (pu, mu, p1_len, p2) =
                write_member_gpt(path, MemberRole::Data, &label, name, d_has_cfg);
            data_pus.push(pu);
            if let Some(c) = p2 {
                p2_slices.push(c);
            }
            members.push(MemberMeta::new_data(
                PayloadPartUuid::try_from(pu).unwrap(),
                DataSlot::new(i as u8).unwrap(),
                MemberState::Ok,
                (p1_len / 4096) * 4096,
                MetaPartUuid::try_new(mu),
            ));
        }

        let (p_pu, p_mu, p_len, p2) =
            write_member_gpt(parity_path, MemberRole::Parity, "parity-0", name, p_has_cfg);
        if let Some(c) = p2 {
            p2_slices.push(c);
        }
        members.push(MemberMeta::new_parity(
            PayloadPartUuid::try_from(p_pu).unwrap(),
            ParityKind::P,
            MemberState::Ok,
            (p_len / 4096) * 4096,
            0,
            MetaPartUuid::try_new(p_mu),
            None,
        ));

        let meta = ArrayMeta {
            format_version: ARRAY_META_FORMAT_VERSION,
            config_placement: placement,
            array_guid: PoolGuid::try_from(pool_guid).unwrap(),
            array_name: PoolName::new(name).unwrap(),
            granule_size: 4096,
            region_size: 1 << 20,
            io_align: DEFAULT_IO_ALIGN,
            expected_host_replicas: 0,
            members,
            lineage: Vec::new(),
        };

        let mut mirror_inputs = Vec::new();
        for (p, off, len) in p2_slices {
            let layout = crate::disk::member_format::find_member_gpt_layout(&p)
                .unwrap()
                .unwrap();
            let meta_uuid = layout.meta_part_uuid.unwrap();
            let dev = FileDev::open(&p, true).unwrap().slice(off, len).unwrap();
            mirror_inputs.push((dev, ReplicaId::Disk(meta_uuid)));
        }
        for (h_idx, dir) in host_dirs.iter().enumerate() {
            let cfg = host_config_path(&dir.join(pool_guid.to_hex()));
            create_or_ensure_config_img(&cfg).unwrap();
            mirror_inputs.push((FileDev::open(&cfg, true).unwrap(), ReplicaId::Host(h_idx)));
        }
        smol::block_on(ConfigMirror::format(mirror_inputs, meta)).unwrap();

        (pool_guid, data_pus, p_pu)
    }

    #[test]
    fn assemble_for_daemon_handles_absent_slots_and_equal_host_dirs() {
        let tmp = tempdir();
        let d0 = tmp.path().join("d0.img");
        let d1 = tmp.path().join("d1.img");
        let p0 = tmp.path().join("p0.img");
        let host_a = tmp.path().join("host-a");
        let host_b = tmp.path().join("host-b");

        let (pool_guid, _data_pus, _p_pu) = format_gpt_pool_fixture(
            "tank",
            &[d0.clone(), d1.clone()],
            &p0,
            &[host_a.clone(), host_b.clone()],
            ConfigPlacement::All,
        );

        // Make host_a (index 0!) inaccessible by turning its path into a regular file.
        let bad_host = tmp.path().join("not-a-dir");
        std::fs::write(&bad_host, b"blocker").unwrap();

        let reactor = Rc::new(UringReactor::new(16).unwrap());
        let mut opts = OpenPoolOptions::for_pool("tank");
        opts.host_config_dirs = vec![bad_host, host_b.clone()];
        opts.allow_degraded = true;

        // Omit d1: must assemble with d1 as dev: None, absent_ok: true,
        // and still succeed even though index-0 host dir failed!
        let asm = assemble_for_daemon(&[d0, p0], &opts, &reactor).unwrap();
        assert_eq!(asm.meta.array_guid.as_guid(), pool_guid);
        assert_eq!(asm.locality, PoolLocality::Local);
        assert!(asm.data[0].dev.is_some());
        assert!(asm.data[1].dev.is_none());
        assert!(asm.data[1].absent_ok);
        assert!(asm.parity[0].dev.is_some());
        assert_eq!(
            asm.host_paths,
            vec![host_config_path(&host_b.join(pool_guid.to_hex()))]
        );
        // Host ordinal must stay 1 (NOT renumbered to 0) when dir 0 was skipped.
        let host_ids: Vec<ReplicaId> = asm
            .mirror
            .replicas()
            .map(|(_, id)| id)
            .filter(|id| id.is_host())
            .collect();
        assert_eq!(host_ids, vec![ReplicaId::Host(1)]);
    }

    #[test]
    fn host_config_symlink_alias_is_deduplicated_by_device_key() {
        let tmp = tempdir();
        let d0 = tmp.path().join("d0.img");
        let p0 = tmp.path().join("p0.img");
        let host_real = tmp.path().join("host-real");
        let host_alias = tmp.path().join("host-alias");
        let bad_host = tmp.path().join("not-a-dir");
        std::fs::write(&bad_host, b"blocker").unwrap();

        let (pool_guid, _, _) = format_gpt_pool_fixture(
            "alias-pool",
            std::slice::from_ref(&d0),
            &p0,
            std::slice::from_ref(&host_real),
            ConfigPlacement::Host,
        );
        std::os::unix::fs::symlink(&host_real, &host_alias).unwrap();

        let mut opts = OpenPoolOptions::for_pool("alias-pool");
        opts.host_config_dirs = vec![bad_host, host_real.clone(), host_alias];
        opts.auto_scan_when_empty = false;
        let off = open_offline_pool(&[d0, p0], &opts).unwrap();
        assert_eq!(off.meta.array_guid.as_guid(), pool_guid);
        let host_ids: Vec<ReplicaId> = off
            .mirror
            .replicas()
            .map(|(_, id)| id)
            .filter(|id| id.is_host())
            .collect();
        assert_eq!(host_ids, vec![ReplicaId::Host(1)]);
    }

    #[test]
    fn open_offline_pool_separates_payload_and_meta_and_rejects_foreign() {
        let tmp = tempdir();
        let d0 = tmp.path().join("d0.img");
        let p0 = tmp.path().join("p0.img");
        let host_a = tmp.path().join("host-a");
        let host_empty = tmp.path().join("host-empty");

        let (pool_guid, data_pus, p_pu) = format_gpt_pool_fixture(
            "vault",
            std::slice::from_ref(&d0),
            &p0,
            std::slice::from_ref(&host_a),
            ConfigPlacement::Parity,
        );

        // Foreign rejection when host_empty has no config.img.
        let mut foreign_opts = OpenPoolOptions::for_pool("vault");
        foreign_opts.host_config_dirs = vec![host_empty];
        foreign_opts.allow_foreign = false;
        let foreign_err = open_offline_pool(&[d0.clone(), p0.clone()], &foreign_opts)
            .err()
            .expect("foreign pool must be rejected");
        assert!(matches!(
            foreign_err.downcast_ref::<AssembleError>(),
            Some(AssembleError::ForeignPool { pool_guid: g, .. }) if *g == pool_guid
        ));
        assert_eq!(
            foreign_err
                .downcast_ref::<AssembleError>()
                .unwrap()
                .conflict_reason(),
            Some(ConflictReason::ForeignPoolNotImported { pool_guid })
        );

        // Offline open with allow_degraded works and separates payload/meta cleanly.
        let mut opts = OpenPoolOptions::for_pool("vault");
        opts.host_config_dirs = vec![host_a];
        opts.allow_degraded = true;
        opts.auto_scan_when_empty = false;
        let off = open_offline_pool(&[d0, p0], &opts).unwrap();
        assert_eq!(off.meta.array_guid.as_guid(), pool_guid);
        assert_eq!(off.locality, PoolLocality::Local);
        let d_off = off.disks.get(&data_pus[0]).unwrap();
        assert!(d_off.dev.is_some());
        assert!(d_off.meta_dev.is_none());
        let p_off = off.disks.get(&p_pu).unwrap();
        assert!(p_off.dev.is_some());
        assert!(p_off.meta_dev.is_some());
    }

    #[test]
    fn backing_store_refuses_upgrading_cached_ro_handle_to_rw() {
        let tmp = tempdir();
        let path = tmp.path().join("disk.img");
        let f = std::fs::File::create(&path).unwrap();
        f.set_len(16 * 1024).unwrap();
        let md = f.metadata().unwrap();
        drop(f);
        let (key, _, _) = device_key_for(&md).unwrap();

        let mut store = BackingStore::new();
        // First open cached as ReadOnly.
        let (_ro_dev, len) = store
            .open_file_dev(key, &path, AccessMode::ReadOnly, true)
            .unwrap();
        assert_eq!(len, 16 * 1024);

        // Second ReadOnly request reuses the cached handle cleanly.
        assert!(
            store
                .open_file_dev(key, &path, AccessMode::ReadOnly, true)
                .is_ok()
        );

        // Requesting ReadWrite for the same cached ReadOnly key MUST fail rather
        // than returning a read-only fd.
        let err = store
            .open_file_dev(key, &path, AccessMode::ReadWrite, true)
            .err()
            .expect("cached Ro handle must not satisfy Rw request");
        assert!(
            format!("{err:#}").contains("read-only"),
            "unexpected error: {err:#}"
        );
    }

    #[test]
    fn stale_locked_p2_spare_does_not_block_daemon_or_offline_assembly() {
        use crate::disk::device::{ReadWrite, open_exclusive_backing};

        let tmp = tempdir();
        let d0 = tmp.path().join("d0.img");
        let stale_d0 = tmp.path().join("stale_d0.img");
        let p0 = tmp.path().join("p0.img");
        let host_a = tmp.path().join("host-a");
        let host_b = tmp.path().join("host-b");

        // Format initial pool with stale_d0 + p0 at seqno 1.
        let (pool_guid, stale_pus, p_pu) = format_gpt_pool_fixture(
            "twophase",
            std::slice::from_ref(&stale_d0),
            &p0,
            std::slice::from_ref(&host_a),
            ConfigPlacement::All,
        );
        // Format a replacement d0 disk and advance active replicas (d0, p0, host_a)
        // to seqno 2 so `stale_d0` carries a valid seqno-1 P2 for the same pool
        // that is no longer referenced in active `ArrayMeta`!
        let (d0_pu, d0_mu, d0_len, d0_p2) =
            write_member_gpt(&d0, MemberRole::Data, "data-0", "twophase", true);
        let (_, d0_p2_off, d0_p2_len) = d0_p2.unwrap();
        let p0_layout = crate::disk::member_format::find_member_gpt_layout(&p0)
            .unwrap()
            .unwrap();
        let p0_meta_pu = p0_layout.meta_part_uuid.unwrap();
        let d0_meta_pu = MetaPartUuid::try_from(d0_mu).unwrap();
        let cfg_a = host_config_path(&host_a.join(pool_guid.to_hex()));

        let mut mirror = smol::block_on(ConfigMirror::read_agree(
            vec![
                (
                    FileDev::open(&p0, true)
                        .unwrap()
                        .slice(p0_layout.meta_start.unwrap(), p0_layout.meta_len.unwrap())
                        .unwrap(),
                    ReplicaId::Disk(p0_meta_pu),
                ),
                (FileDev::open(&cfg_a, true).unwrap(), ReplicaId::Host(0)),
            ],
            Some(&PoolGuid::try_from(pool_guid).unwrap()),
        ))
        .unwrap();
        mirror.push_replica(
            FileDev::open(&d0, true)
                .unwrap()
                .slice(d0_p2_off, d0_p2_len)
                .unwrap(),
            ReplicaId::Disk(d0_meta_pu),
        );
        smol::block_on(mirror.update(|m| {
            let dm = m
                .members
                .iter_mut()
                .find(|mm| mm.part_uuid.as_guid() == stale_pus[0])
                .unwrap();
            dm.part_uuid = PayloadPartUuid::try_from(d0_pu).unwrap();
            dm.meta_part_uuid = Some(d0_meta_pu);
            dm.usable_bytes = (d0_len / 4096) * 4096;
        }))
        .unwrap();
        let active_meta = mirror.current();
        let active_seqno = mirror.seqno();
        drop(mirror);

        // Hold an exclusive RW flock on `stale_d0` simulating another process!
        let held_stale_lock = open_exclusive_backing::<ReadWrite>(&stale_d0).unwrap();

        let reactor = Rc::new(UringReactor::new(16).unwrap());
        let mut opts = OpenPoolOptions::for_pool("twophase");
        opts.host_config_dirs = vec![host_a.clone(), host_b.clone()];
        opts.auto_scan_when_empty = false;

        // Phase 1 read-only open MUST NOT create missing host_b/config.img!
        let mut ro_opts = opts.clone();
        ro_opts.read_only = true;
        let ro_off = open_offline_pool(&[d0.clone(), p0.clone(), stale_d0.clone()], &ro_opts)
            .expect("read-only offline open must ignore locked stale P2 spare");
        assert_eq!(ro_off.seqno, active_seqno);
        assert!(
            !host_config_path(&host_b.join(pool_guid.to_hex())).exists(),
            "read-only assembly must never create missing host config.img"
        );
        drop(ro_off);

        // Daemon assembly succeeds even while stale_d0 is flock-locked!
        let asm = assemble_for_daemon(&[d0.clone(), p0.clone(), stale_d0.clone()], &opts, &reactor)
            .expect("assemble_for_daemon must succeed while stale P2 spare is locked");
        assert_eq!(asm.meta.array_guid.as_guid(), pool_guid);
        assert_eq!(asm.data[0].member.part_uuid.as_guid(), d0_pu);
        assert_eq!(asm.parity[0].member.part_uuid.as_guid(), p_pu);
        // Phase 2 (RW) created host_b/config.img only after Phase 1 succeeded.
        assert!(host_config_path(&host_b.join(pool_guid.to_hex())).exists());
        drop(asm);

        // Offline RW open also succeeds while stale_d0 is locked...
        let off = open_offline_pool(&[d0.clone(), p0.clone(), stale_d0.clone()], &opts)
            .expect("open_offline_pool must succeed while stale P2 spare is locked");
        assert_eq!(off.seqno, active_seqno);
        drop(off);

        // ...and even when stale_d0 is unlocked, open_offline_pool MUST NOT lock it!
        drop(held_stale_lock);
        let off2 = open_offline_pool(&[d0.clone(), p0.clone(), stale_d0.clone()], &opts).unwrap();
        assert!(
            open_exclusive_backing::<ReadWrite>(&stale_d0).is_ok(),
            "stale/ejected spare must remain unlocked after open_offline_pool"
        );
        drop(off2);

        // Concurrent config drift between Phase 1 and Phase 2 is rejected.
        let drift_err =
            check_phase_drift(active_seqno, &active_meta, active_seqno + 1, &active_meta)
                .unwrap_err();
        assert!(matches!(
            drift_err.downcast_ref::<AssembleError>(),
            Some(AssembleError::ConfigDrift { .. })
        ));
        assert!(
            format!("{drift_err:#}").contains("concurrent config drift"),
            "unexpected drift error: {drift_err:#}"
        );

        // Active member flock contention surfaces typed AssembleError::LockContention
        // with BackingOpenError::FlockContention preserved as source.
        let _active_lock = open_exclusive_backing::<ReadWrite>(&d0).unwrap();
        let busy_err = open_offline_pool(&[d0, p0], &opts)
            .err()
            .expect("locked active member must fail with LockContention");
        assert!(matches!(
            busy_err.downcast_ref::<AssembleError>(),
            Some(AssembleError::LockContention(
                BackingOpenError::FlockContention { .. }
            ))
        ));
        assert!(is_lock_contention(&busy_err));
        assert!(!is_kernel_ebusy(&busy_err));
    }

    #[test]
    fn open_offline_pool_detects_real_concurrent_config_drift_between_phases() {
        let tmp = tempdir();
        let d0 = tmp.path().join("d0.img");
        let p0 = tmp.path().join("p0.img");
        let host_a = tmp.path().join("host-a");

        let (pool_guid, _data_pus, _p_pu) = format_gpt_pool_fixture(
            "drift2p",
            std::slice::from_ref(&d0),
            &p0,
            std::slice::from_ref(&host_a),
            ConfigPlacement::All,
        );
        let d0_layout = crate::disk::member_format::find_member_gpt_layout(&d0)
            .unwrap()
            .unwrap();
        let p0_layout = crate::disk::member_format::find_member_gpt_layout(&p0)
            .unwrap()
            .unwrap();
        let cfg_a = host_config_path(&host_a.join(pool_guid.to_hex()));

        struct ClearHookGuard;
        impl Drop for ClearHookGuard {
            fn drop(&mut self) {
                PHASE1_AFTER_HOOK.with(|slot| {
                    slot.borrow_mut().take();
                });
            }
        }
        let _guard = ClearHookGuard;

        let d0_hook = d0.clone();
        let p0_hook = p0.clone();
        let cfg_a_hook = cfg_a.clone();
        PHASE1_AFTER_HOOK.with(|slot| {
            *slot.borrow_mut() = Some(Box::new(move || {
                let mut mirror = smol::block_on(ConfigMirror::read_agree(
                    vec![
                        (
                            FileDev::open(&d0_hook, true)
                                .unwrap()
                                .slice(d0_layout.meta_start.unwrap(), d0_layout.meta_len.unwrap())
                                .unwrap(),
                            ReplicaId::Disk(d0_layout.meta_part_uuid.unwrap()),
                        ),
                        (
                            FileDev::open(&p0_hook, true)
                                .unwrap()
                                .slice(p0_layout.meta_start.unwrap(), p0_layout.meta_len.unwrap())
                                .unwrap(),
                            ReplicaId::Disk(p0_layout.meta_part_uuid.unwrap()),
                        ),
                        (
                            FileDev::open(&cfg_a_hook, true).unwrap(),
                            ReplicaId::Host(0),
                        ),
                    ],
                    Some(&PoolGuid::try_from(pool_guid).unwrap()),
                ))
                .unwrap();
                assert_eq!(mirror.seqno(), 1);
                smol::block_on(mirror.update(|m| {
                    m.region_size = 2 << 20;
                }))
                .unwrap();
                assert_eq!(mirror.seqno(), 2);
            }));
        });

        let mut opts = OpenPoolOptions::for_pool("drift2p");
        opts.host_config_dirs = vec![host_a];
        opts.auto_scan_when_empty = false;

        let err = open_offline_pool(&[d0, p0], &opts)
            .err()
            .expect("concurrent seqno advance between Phase 1 and Phase 2 must fail");
        assert!(
            matches!(
                err.downcast_ref::<AssembleError>(),
                Some(AssembleError::ConfigDrift {
                    phase1_seqno: 1,
                    phase2_seqno: 2,
                    ..
                })
            ),
            "expected ConfigDrift(1 -> 2), got: {err:#}"
        );
    }

    #[test]
    fn claimed_device_set_excludes_parent_whole_disk_of_active_partition_leaves() {
        let tmp = tempdir();
        let sysfs = tmp.path().join("sys");

        // Synthetic sysfs tree: sda (8:0) with children sda1 (8:1) & sda2 (8:2),
        // plus unrelated whole disk sdb (8:16).
        let sda = sysfs.join("devices/block/sda");
        let sda1 = sda.join("sda1");
        let sda2 = sda.join("sda2");
        let sdb = sysfs.join("devices/block/sdb");
        for dir in [&sda, &sda1, &sda2, &sdb] {
            std::fs::create_dir_all(dir).unwrap();
        }
        std::fs::write(sda.join("dev"), "8:0\n").unwrap();
        std::fs::write(sda1.join("dev"), "8:1\n").unwrap();
        std::fs::write(sda1.join("partition"), "1\n").unwrap();
        std::fs::write(sda2.join("dev"), "8:2\n").unwrap();
        std::fs::write(sda2.join("partition"), "2\n").unwrap();
        std::fs::write(sdb.join("dev"), "8:16\n").unwrap();

        let dev_block = sysfs.join("dev/block");
        std::fs::create_dir_all(&dev_block).unwrap();
        std::os::unix::fs::symlink(&sda, dev_block.join("8:0")).unwrap();
        std::os::unix::fs::symlink(&sda1, dev_block.join("8:1")).unwrap();
        std::os::unix::fs::symlink(&sda2, dev_block.join("8:2")).unwrap();
        std::os::unix::fs::symlink(&sdb, dev_block.join("8:16")).unwrap();

        // Active partition-leaf member sda1 (8:1) + sibling meta leaf sda2 (8:2).
        let mut claimed = ClaimedDeviceSet::default();
        claimed.claim_device_key_in(&sysfs, DeviceKey::Block(8, 1));
        claimed.claim_device_key_in(&sysfs, DeviceKey::Block(8, 2));

        let sda1_pu = guid(0x11);
        let sdb1_pu = guid(0x22);
        let disks = vec![
            ProbedDisk {
                key: DeviceKey::Block(8, 0),
                path: PathBuf::from("/dev/sda"),
                dev_num: (8, 0),
                parent_dev_num: None,
                dev_len_bytes: 20 << 20,
                logical_bs: 512,
                is_block: true,
                is_partition: false,
                disk_guid: None,
                slices: vec![ProbedSlice {
                    origin: SliceOrigin::GptVirtual,
                    path: PathBuf::from("/dev/sda"),
                    slice_off: 1 << 20,
                    slice_len: 16 << 20,
                    part_uuid: Some(sda1_pu),
                    gpt_type_guid: Some(crate::disk::gpt::LINUX_FILESYSTEM_TYPE_GUID.into()),
                    disk_guid: None,
                }],
                config_slices: Vec::new(),
            },
            ProbedDisk {
                key: DeviceKey::Block(8, 1),
                path: PathBuf::from("/dev/sda1"),
                dev_num: (8, 1),
                parent_dev_num: Some((8, 0)),
                dev_len_bytes: 16 << 20,
                logical_bs: 512,
                is_block: true,
                is_partition: true,
                disk_guid: None,
                slices: vec![ProbedSlice {
                    origin: SliceOrigin::KernelPartitionLeaf,
                    path: PathBuf::from("/dev/sda1"),
                    slice_off: 0,
                    slice_len: 16 << 20,
                    part_uuid: Some(sda1_pu),
                    gpt_type_guid: Some(crate::disk::gpt::LINUX_FILESYSTEM_TYPE_GUID.into()),
                    disk_guid: None,
                }],
                config_slices: Vec::new(),
            },
            ProbedDisk {
                key: DeviceKey::Block(8, 16),
                path: PathBuf::from("/dev/sdb"),
                dev_num: (8, 16),
                parent_dev_num: None,
                dev_len_bytes: 20 << 20,
                logical_bs: 512,
                is_block: true,
                is_partition: false,
                disk_guid: None,
                slices: vec![ProbedSlice {
                    origin: SliceOrigin::GptVirtual,
                    path: PathBuf::from("/dev/sdb"),
                    slice_off: 1 << 20,
                    slice_len: 16 << 20,
                    part_uuid: Some(sdb1_pu),
                    gpt_type_guid: Some(crate::disk::gpt::LINUX_FILESYSTEM_TYPE_GUID.into()),
                    disk_guid: None,
                }],
                config_slices: Vec::new(),
            },
        ];

        let cands = collect_resume_candidates_with_claimed(&claimed, &disks);
        assert!(
            !cands.iter().any(|c| c.spare_path == Path::new("/dev/sda")),
            "parent whole disk /dev/sda MUST be excluded when /dev/sda1 & /dev/sda2 are active: {cands:?}"
        );
        assert!(
            !cands.iter().any(|c| c.spare_path == Path::new("/dev/sda1")),
            "active partition leaf /dev/sda1 must be excluded: {cands:?}"
        );
        assert_eq!(
            cands,
            vec![ResumeCandidate {
                spare_path: PathBuf::from("/dev/sdb"),
                part_uuid: Some(sdb1_pu),
                meta_part_uuid: None,
            }]
        );
    }

    #[test]
    fn collect_resume_candidates_emits_slot2_payload_and_skips_esp() {
        use crate::disk::gpt::{GptPartition, LINUX_FILESYSTEM_TYPE_GUID_BYTES};
        use crate::disk::probe::probe_disks;

        let tmp = tempdir();
        let spare_a = tmp.path().join("spare_esp_slot1.img");
        let spare_b = tmp.path().join("spare_two_data.img");
        let dev_len = 20u64 << 20;
        let lbs = 512u64;
        make_sparse(&spare_a, dev_len);
        make_sparse(&spare_b, dev_len);

        // Spare A: ESP in slot 1 + resumed spare payload in slot 2 + meta in slot 3.
        let esp_raw = generate_gpt_uuid().unwrap();
        let resumed_raw = generate_gpt_uuid().unwrap();
        let meta_raw = generate_gpt_uuid().unwrap();
        let esp_guid = gpt_bytes_to_guid(&esp_raw);
        let resumed_guid = gpt_bytes_to_guid(&resumed_raw);
        let meta_guid = gpt_bytes_to_guid(&meta_raw);
        let specs_a = vec![
            GptPartition {
                part_num: 1,
                type_guid: EFI_SYSTEM_TYPE_GUID_BYTES,
                part_uuid: esp_raw,
                first_lba: (1 << 20) / lbs,
                last_lba: (2 << 20) / lbs - 1,
                attributes: 0,
                name: "esp".into(),
            },
            GptPartition {
                part_num: 2,
                type_guid: LINUX_FILESYSTEM_TYPE_GUID_BYTES,
                part_uuid: resumed_raw,
                first_lba: (2 << 20) / lbs,
                last_lba: (12 << 20) / lbs - 1,
                attributes: 0,
                name: "resumed-payload".into(),
            },
            GptPartition {
                part_num: 3,
                type_guid: FERRAID_META_TYPE_GUID_BYTES,
                part_uuid: meta_raw,
                first_lba: (12 << 20) / lbs,
                last_lba: (13 << 20) / lbs - 1,
                attributes: 0,
                name: "ferraid-meta".into(),
            },
        ];
        {
            let f = OpenOptions::new()
                .read(true)
                .write(true)
                .open(&spare_a)
                .unwrap();
            write_gpt_layout(&f, dev_len, lbs, generate_gpt_uuid().unwrap(), &specs_a).unwrap();
        }

        // Spare B: two Linux data partitions (slot 1 and slot 2) -> both emitted.
        let data1_raw = generate_gpt_uuid().unwrap();
        let data2_raw = generate_gpt_uuid().unwrap();
        let data1_guid = gpt_bytes_to_guid(&data1_raw);
        let data2_guid = gpt_bytes_to_guid(&data2_raw);
        let specs_b = vec![
            GptPartition {
                part_num: 1,
                type_guid: LINUX_FILESYSTEM_TYPE_GUID_BYTES,
                part_uuid: data1_raw,
                first_lba: (1 << 20) / lbs,
                last_lba: (6 << 20) / lbs - 1,
                attributes: 0,
                name: "other-data".into(),
            },
            GptPartition {
                part_num: 2,
                type_guid: LINUX_FILESYSTEM_TYPE_GUID_BYTES,
                part_uuid: data2_raw,
                first_lba: (6 << 20) / lbs,
                last_lba: (12 << 20) / lbs - 1,
                attributes: 0,
                name: "resumed-data-slot2".into(),
            },
        ];
        {
            let f = OpenOptions::new()
                .read(true)
                .write(true)
                .open(&spare_b)
                .unwrap();
            write_gpt_layout(&f, dev_len, lbs, generate_gpt_uuid().unwrap(), &specs_b).unwrap();
        }

        let probed = probe_disks(
            &[spare_a.clone(), spare_b.clone()],
            &ProbeOptions::default(),
        )
        .unwrap();
        let cands = collect_resume_candidates_with_claimed(&ClaimedDeviceSet::default(), &probed);

        assert!(
            !cands.iter().any(|c| c.part_uuid == Some(esp_guid)),
            "ESP in slot 1 must NEVER be emitted as a resume candidate: {cands:?}"
        );
        assert!(
            cands.iter().any(|c| c.spare_path == spare_a
                && c.part_uuid == Some(resumed_guid)
                && c.meta_part_uuid == Some(meta_guid)),
            "resumed payload in slot 2 must be emitted with slot-3 meta UUID: {cands:?}"
        );
        assert!(
            cands
                .iter()
                .any(|c| c.spare_path == spare_b && c.part_uuid == Some(data1_guid)),
            "multi-slice spare must emit slot 1 payload: {cands:?}"
        );
        assert!(
            cands
                .iter()
                .any(|c| c.spare_path == spare_b && c.part_uuid == Some(data2_guid)),
            "multi-slice spare must emit slot 2 payload without .find() truncation: {cands:?}"
        );
    }

    #[test]
    fn f3_phase1_excludes_forked_stale_spare_and_preserves_torn_tentative_discard() {
        use crate::disk::gpt::DEFAULT_META_PARTITION_BYTES;
        use crate::disk::member_format::{
            commit_gpt_member, find_member_gpt_layout, placement_tail_policy, plan_gpt_member,
        };
        use ferraid_core::blockdev::AlignedBuf;
        use ferraid_core::format::config_page::ConfigPage;
        use ferraid_core::format::sealed::PAGE_SIZE;
        use ferraid_core::meta::{
            ARRAY_META_FORMAT_VERSION, ConfigPlacement, DEFAULT_IO_ALIGN, PoolName,
        };
        use ferraid_core::parity::{DataSlot, ParityKind};

        // Part A: A forked stale/ejected spare carrying the same `array_guid`
        // at seqno 2 with a conflicting document/lineage must NOT poison Phase 1
        // `read_agree` or block assembly of the active pool.
        let dir = tempdir();
        let d0 = dir.path().join("d0.img");
        let p0 = dir.path().join("p0.img");
        let stale = dir.path().join("stale_fork.img");
        let host_dir = dir.path().join("pools");
        std::fs::create_dir_all(&host_dir).unwrap();
        for p in [&d0, &p0, &stale] {
            let f = std::fs::File::create(p).unwrap();
            f.set_len(16 << 20).unwrap();
        }

        let format_disk = |path: &Path, role: MemberRole| {
            let b =
                crate::disk::device::open_exclusive_backing::<crate::disk::device::ReadWrite>(path)
                    .unwrap();
            let (has_c, res) = placement_tail_policy(ConfigPlacement::All, role);
            let plan = plan_gpt_member(path, &b, role, false, has_c, res, "f3pool").unwrap();
            commit_gpt_member(path, &b, &plan).unwrap()
        };
        let fmt_d0 = format_disk(&d0, MemberRole::Data);
        let fmt_p0 = format_disk(&p0, MemberRole::Parity);
        let fmt_stale = format_disk(&stale, MemberRole::Data);

        let array_guid = PoolGuid::from_bytes([0xF3; 16]).unwrap();
        let usable = fmt_d0.usable_bytes.min(fmt_p0.usable_bytes);
        let doc1 = ArrayMeta {
            format_version: ARRAY_META_FORMAT_VERSION,
            config_placement: ConfigPlacement::All,
            array_guid,
            array_name: PoolName::new("f3pool").unwrap(),
            granule_size: 4096,
            region_size: 65536,
            io_align: DEFAULT_IO_ALIGN,
            expected_host_replicas: 1,
            members: vec![
                MemberMeta::new_data(
                    fmt_d0.part_uuid,
                    DataSlot::new(0).unwrap(),
                    MemberState::Ok,
                    usable,
                    fmt_d0.meta_part_uuid,
                ),
                MemberMeta::new_parity(
                    fmt_p0.part_uuid,
                    ParityKind::P,
                    MemberState::Ok,
                    usable,
                    0,
                    fmt_p0.meta_part_uuid,
                    None,
                ),
            ],
            lineage: Vec::new(),
        };
        let cfg_path = host_dir.join(array_guid.to_hex()).join(CONFIG_IMG_FILENAME);
        create_or_ensure_config_img(&cfg_path).unwrap();

        let m_d0 = fmt_d0.meta_part_uuid.unwrap();
        let m_p0 = fmt_p0.meta_part_uuid.unwrap();
        let m_stale = fmt_stale.meta_part_uuid.unwrap();

        let mut mirror = smol::block_on(ConfigMirror::format(
            vec![
                (fmt_d0.meta_slice.unwrap(), ReplicaId::Disk(m_d0)),
                (fmt_p0.meta_slice.unwrap(), ReplicaId::Disk(m_p0)),
                (FileDev::open(&cfg_path, true).unwrap(), ReplicaId::Host(0)),
            ],
            doc1.clone(),
        ))
        .unwrap();
        // Advance active pool to seqno 2 (`live-v2`).
        smol::block_on(mirror.update(|m| {
            m.array_name = PoolName::new("f3pool-v2").unwrap();
        }))
        .unwrap();
        drop(mirror);

        // Stamp `stale_fork` with a FORKED seqno-2 config (different lineage & name)
        // for the SAME `array_guid` while NOT listed in `f3pool-v2`'s active members.
        let mut stale_doc = doc1.clone();
        stale_doc.members[0].part_uuid = fmt_stale.part_uuid;
        stale_doc.members[0].meta_part_uuid = Some(m_stale);
        let mut stale_mirror = smol::block_on(ConfigMirror::format(
            vec![(fmt_stale.meta_slice.unwrap(), ReplicaId::Disk(m_stale))],
            stale_doc,
        ))
        .unwrap();
        smol::block_on(stale_mirror.update(|m| {
            m.array_name = PoolName::new("f3pool-fork").unwrap();
        }))
        .unwrap();
        drop(stale_mirror);

        let mut opts = OpenPoolOptions::for_pool("f3pool-v2");
        opts.host_config_dirs = vec![host_dir.clone()];
        let opened = open_offline_pool(&[d0.clone(), p0.clone(), stale.clone()], &opts)
            .expect("forked stale spare must be excluded in Phase 1 and must not block assembly");
        assert_eq!(opened.seqno, 2);
        assert_eq!(opened.meta.array_name, "f3pool-v2");
        assert_eq!(opened.mirror.disk_count(), 2);
        drop(opened);

        // Part B: Torn prepare `Tentative(S+1)` marking `p0` Failed written ONLY
        // to `d0` while `p0` + `host` remain at `Committed(S)` (`p0` still Ok).
        // Phase 1 must union `Committed(S)` Ok meta_part_uuids so `p0` participates
        // and the torn prepare is cleanly discarded back to `Committed(S)`.
        let d0_layout = find_member_gpt_layout(&d0).unwrap().unwrap();
        let d0_meta = FileDev::open(&d0, true)
            .unwrap()
            .slice(d0_layout.meta_start.unwrap(), d0_layout.meta_len.unwrap())
            .unwrap();
        let (d0_best, active_slot) = smol::block_on(
            ferraid_core::config_store::read_best_with_slot(&d0_meta, Some(&array_guid)),
        )
        .unwrap()
        .unwrap();
        assert_eq!(d0_best.seqno, 2);
        let inactive_slot = 1 - active_slot;
        let mut torn_meta = d0_best.meta.clone();
        torn_meta.members[1].state = MemberState::Failed;
        let page = ConfigPage::encode_page(
            &torn_meta,
            3,
            d0_best.epoch + 1,
            CommitPhase::Tentative,
            d0_best.payload_hash,
        )
        .unwrap();
        let mut buf = AlignedBuf::new(PAGE_SIZE);
        buf.as_mut_slice().copy_from_slice(&page);
        smol::block_on(async {
            d0_meta
                .write_at(u64::from(inactive_slot) * PAGE_SIZE as u64, &buf)
                .await
                .unwrap();
            d0_meta.flush().await.unwrap();
        });
        drop(d0_meta);

        // `open_offline_pool` must NOT falsely adopt `Tentative(3)` and must NOT hit
        // phase drift; it discards torn `Tentative(3)` and keeps `p0` Ok at seqno 2.
        let mut opts_torn = OpenPoolOptions::for_pool("f3pool-v2");
        opts_torn.host_config_dirs = vec![host_dir];
        let recovered = open_offline_pool(&[d0, p0], &opts_torn).expect(
            "torn Tentative(S+1) marking p0 Failed must discard cleanly via Committed(S) union",
        );
        assert_eq!(recovered.seqno, 2);
        assert_eq!(recovered.meta.members[1].state, MemberState::Ok);
        assert_eq!(recovered.mirror.disk_count(), 2);
        let _ = DEFAULT_META_PARTITION_BYTES;
    }

    #[test]
    fn f2_and_f4_backing_store_catches_device_key_mismatch_and_gpt_layout_shift() {
        use crate::disk::gpt::DEFAULT_META_PARTITION_BYTES;
        use crate::disk::member_format::{
            commit_gpt_member, placement_tail_policy, plan_gpt_member,
        };

        let dir = tempdir();
        let d0 = dir.path().join("d0.img");
        let d1 = dir.path().join("d1.img");
        for p in [&d0, &d1] {
            let f = std::fs::File::create(p).unwrap();
            f.set_len(16 << 20).unwrap();
        }
        let mut fmt = {
            let b =
                crate::disk::device::open_exclusive_backing::<crate::disk::device::ReadWrite>(&d0)
                    .unwrap();
            let (has_c, res) = placement_tail_policy(ConfigPlacement::All, MemberRole::Data);
            let plan =
                plan_gpt_member(&d0, &b, MemberRole::Data, false, has_c, res, "f4pool").unwrap();
            commit_gpt_member(&d0, &b, &plan).unwrap()
        };
        drop(fmt.meta_slice.take());

        let (key0, _, _) = device_key_for(&std::fs::metadata(&d0).unwrap()).unwrap();
        let (key1, _, _) = device_key_for(&std::fs::metadata(&d1).unwrap()).unwrap();
        assert_ne!(key0, key1);

        // F-2: claiming or inspecting `d0` under `key1` must fail immediately.
        let mut store = BackingStore::new();
        assert!(
            store
                .open_file_dev(key1, &d0, AccessMode::ReadOnly, true)
                .is_err(),
            "exclusive open with mismatched DeviceKey must be rejected"
        );
        assert!(
            store
                .open_file_dev(key1, &d0, AccessMode::ReadOnly, false)
                .is_err(),
            "inspect open with mismatched DeviceKey must be rejected"
        );

        // Claim `d0` legitimately under `key0`.
        store
            .open_file_dev(key0, &d0, AccessMode::ReadOnly, true)
            .unwrap();
        let meta_pu = fmt.meta_part_uuid.unwrap();
        let meta_start = fmt.meta_start.unwrap();
        let meta_len = fmt.meta_len.unwrap();

        // F-4: exact probe coordinates pass.
        store
            .verify_claimed_slice(
                key0,
                &d0,
                fmt.part_uuid.into(),
                fmt.payload_start,
                fmt.payload_len,
                None,
                false,
            )
            .unwrap();
        store
            .verify_claimed_slice(
                key0,
                &d0,
                meta_pu.into(),
                meta_start,
                meta_len,
                Some(FERRAID_META_TYPE_GUID),
                false,
            )
            .unwrap();

        // F-4: shifted offset, shifted length, wrong GPT type, or unknown PARTUUID all fail.
        assert!(
            store
                .verify_claimed_slice(
                    key0,
                    &d0,
                    fmt.part_uuid.into(),
                    fmt.payload_start + 4096,
                    fmt.payload_len,
                    None,
                    false,
                )
                .is_err(),
            "shifted payload offset must be caught"
        );
        assert!(
            store
                .verify_claimed_slice(
                    key0,
                    &d0,
                    fmt.part_uuid.into(),
                    fmt.payload_start,
                    fmt.payload_len - 4096,
                    None,
                    false,
                )
                .is_err(),
            "shifted payload length must be caught"
        );
        assert!(
            store
                .verify_claimed_slice(
                    key0,
                    &d0,
                    meta_pu.into(),
                    meta_start,
                    meta_len,
                    Some(FERRAID_INTENT_TYPE_GUID),
                    false,
                )
                .is_err(),
            "wrong GPT type GUID on claimed slice must be caught"
        );
        let bogus_pu = PartUuid::try_from(Guid([0x99; 16])).unwrap();
        assert!(
            store
                .verify_claimed_slice(
                    key0,
                    &d0,
                    bogus_pu,
                    fmt.payload_start,
                    fmt.payload_len,
                    None,
                    false,
                )
                .is_err(),
            "missing PARTUUID on claimed GPT must be caught"
        );
        let _ = DEFAULT_META_PARTITION_BYTES;
    }
}
