//! Pure, deterministic layered `DataDiskIdentity` binding engine and symmetric
//! GPT Partition 2 <-> Partition 1 pairing.
//!
//! Zero filesystem or kernel IO lives in this module: discovery gathers
//! read-only [`CandidateDevice`] snapshots and passes them here so every
//! matching tier, ambiguity check, parent/child exclusion rule, and
//! `MetadataMode::Gpt` Partition 2 <-> Partition 1 pairing can be exhaustively
//! unit-tested deterministically.
//!
//! # Tiered Match Precedence (`MetadataMode::External`)
//!
//! 1. **Exact byte-size gate:** reject any candidate smaller than
//!    `io_offset + effective_usable()` or smaller than `id.dev_len_bytes`;
//!    also reject candidates larger than `id.dev_len_bytes` unless
//!    [`BindPolicy::allow_grown`] is set.
//! 2. **Tier 1 (Strong match):** `part_uuid` matches, OR `hw_ids` intersects
//!    (with matching `fs_sig` when both `Some`), OR whole-disk
//!    `gpt_disk_guid` + `hw_ids` match.
//! 3. **Tier 2 (Post-`create` `mkfs`):** `hw_ids` or `part_uuid` (or whole-disk
//!    `gpt_disk_guid`) matches uniquely and `id.fs_sig` was `None` while
//!    `c.fs_sig` is `Some(sig)` -> auto-bind with `refresh_fs_sig = Some(sig)`.
//! 4. **Tier 2b (Unexpected `fs_sig` change):** uniquely matched disk had
//!    `id.fs_sig == Some(old)` and `c.fs_sig != Some(old)` -> refuse with
//!    [`BindError::UnexpectedFsChange`] unless [`BindPolicy::accept_fs_change`].
//! 5. **Tier 3 (HBA / USB enclosure swap):** `hw_ids` is disjoint and no other
//!    candidate holds the old `hw_ids`, while `part_uuid` or whole-disk
//!    `gpt_disk_guid` matches uniquely -> auto-bind with `refresh_hw_ids`.
//! 6. **Tier 4 (`dd`-cloned replacement guard):** `fs_sig` matches without a
//!    matching `part_uuid` (or whole-disk `gpt_disk_guid`), `hw_ids` is
//!    disjoint, and old `hw_ids` is absent -> refuse with
//!    [`BindError::ClonedDisk`] unless [`BindPolicy::allow_cloned_disk`].
//! 7. **Tier 5 (unpartitioned blank raw disk moved across HBA):** `part_uuid`,
//!    `gpt_disk_guid`, and `fs_sig` are all `None` and `hw_ids` changed ->
//!    never guess; refuse with [`BindError::RawBlankDiskMoved`] instructing
//!    `ferraid disk rebind`.
//! 8. **Ambiguity / Duplicate (Hard Error):** `>= 2` candidates match the same
//!    member (e.g. original + `dd` clone both attached) OR `1` candidate
//!    matches `>= 2` members -> unconditionally refuse, printing every
//!    conflicting `(path, major:minor, hw_ids, part_uuid, fs_sig)`.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::path::{Path, PathBuf};

use ferraid_core::meta::{ArrayMeta, DataDiskIdentity, FsSignature, Guid, MemberMeta, MemberRole};
use ferraid_core::meta_region::{Anchor, FERRAID_META_TYPE_GUID, FERRAID_PARITY_TYPE_GUID};

/// Canonical Linux block `(major, minor)` (or deterministic regular-file)
/// device number pair.
pub type DevNum = (u32, u32);

/// One deduplicated block device (whole disk, partition, or regular test file)
/// collected read-only during discovery for layered identity binding.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CandidateDevice {
    /// Canonical (or display) path to the device node or backing file.
    pub path: PathBuf,
    /// Raw byte length of the device or partition.
    pub dev_len_bytes: u64,
    /// Canonical device number: `(major, minor)` for block devices, or a
    /// deterministic `(dev, ino)`-derived pair for regular files.
    pub dev_num: DevNum,
    /// Parent whole-disk `(major, minor)` if this candidate is a partition;
    /// `None` for whole disks (and regular test files).
    pub parent_dev_num: Option<DevNum>,
    /// GPT partition entry `UniquePartitionGUID` (hyphenated), if any.
    pub part_uuid: Option<String>,
    /// GPT header `DiskGUID` at LBA 1 (hyphenated), if any.
    pub gpt_disk_guid: Option<String>,
    /// GPT partition `PartitionTypeGUID` (hyphenated), if this is a GPT
    /// partition.
    pub gpt_type_guid: Option<String>,
    /// Sorted, deduplicated `/dev/disk/by-id/*` basenames resolving to this
    /// device.
    pub hw_ids: Vec<String>,
    /// Read-only filesystem superblock signature, if recognized.
    pub fs_sig: Option<FsSignature>,
    /// Probed ferraid anchor (v2 dedicated Partition 2), if present.
    pub anchor: Option<Anchor>,
}

/// Operator policy overrides for non-Tier-1 identity transitions.
/// All flags default to `false` (strict safe mode).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct BindPolicy {
    /// Permit `c.dev_len_bytes > id.dev_len_bytes` (e.g. expanded LUN or
    /// partition). Shrunk devices are always refused.
    pub allow_grown: bool,
    /// Permit Tier 2b binding when a uniquely matched disk's `fs_sig` changed
    /// from `Some(old)` to a different value or `None`.
    pub accept_fs_change: bool,
    /// Permit Tier 4 binding of a `dd`-cloned replacement disk when `fs_sig`
    /// matches without a matching `part_uuid`, `hw_ids` is disjoint, and the
    /// original `hw_ids` disk is absent.
    pub allow_cloned_disk: bool,
}

/// Which layered identity tier matched a member to a [`CandidateDevice`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BindTier {
    /// Member matched via on-disk dedicated Partition 2 `Anchor::disk_guid`.
    Anchor,
    /// Tier 1: strong identity match (`part_uuid`, `hw_ids` + `fs_sig`, or
    /// whole-disk `gpt_disk_guid` + `hw_ids`).
    Tier1Strong,
    /// Tier 2: post-`create` `mkfs` (`id.fs_sig` was `None`, candidate now
    /// carries a recognized `fs_sig`).
    Tier2PostCreateMkfs,
    /// Tier 2b: unexpected `fs_sig` change explicitly authorized by
    /// [`BindPolicy::accept_fs_change`].
    Tier2bAcceptedFsChange,
    /// Tier 3: HBA / USB enclosure swap (disjoint `hw_ids`, unique `part_uuid`
    /// or whole-disk `gpt_disk_guid`, no conflicting device holding old
    /// `hw_ids`).
    Tier3HbaSwap,
    /// Tier 4: `dd`-cloned disk substitution explicitly authorized by
    /// [`BindPolicy::allow_cloned_disk`].
    Tier4AllowedClone,
}

/// A successfully bound member together with any identity fields that the
/// caller should commit back into `ArrayMeta`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MemberBinding {
    pub member_guid: Guid,
    pub member_name: String,
    pub candidate: CandidateDevice,
    pub tier: BindTier,
    /// New filesystem signature to persist in `ArrayMeta` (Tier 2 post-create
    /// `mkfs`, or Tier 2b accepted change to a new filesystem).
    pub refresh_fs_sig: Option<FsSignature>,
    /// True when Tier 2b accepted a change from `Some(old)` to `None` (disk
    /// wiped; caller should clear `id.fs_sig` to `None`).
    pub clear_fs_sig: bool,
    /// Sorted, deduplicated replacement `hw_ids` to persist in `ArrayMeta`
    /// (Tier 3 HBA/USB swap, Tier 4 accepted clone, or Tier 2b + HBA swap).
    pub refresh_hw_ids: Option<Vec<String>>,
    /// Replacement `part_uuid` when a Tier 4 accepted clone carries a
    /// different partition UUID than recorded.
    pub refresh_part_uuid: Option<Option<String>>,
    /// New `dev_len_bytes` when a grown device bound under
    /// [`BindPolicy::allow_grown`].
    pub refresh_dev_len_bytes: Option<u64>,
}

impl MemberBinding {
    /// True if any recorded field of `DataDiskIdentity` should be refreshed
    /// via a config commit.
    pub fn needs_identity_commit(&self) -> bool {
        self.refresh_fs_sig.is_some()
            || self.clear_fs_sig
            || self.refresh_hw_ids.is_some()
            || self.refresh_part_uuid.is_some()
            || self.refresh_dev_len_bytes.is_some()
    }

    /// Apply any pending identity refreshes from this binding onto `id`.
    /// Returns `true` if `id` was modified.
    pub fn apply_refresh(&self, id: &mut DataDiskIdentity) -> bool {
        let mut changed = false;
        if let Some(ref sig) = self.refresh_fs_sig
            && id.fs_sig.as_ref() != Some(sig)
        {
            id.fs_sig = Some(sig.clone());
            changed = true;
        }
        if self.clear_fs_sig && id.fs_sig.is_some() {
            id.fs_sig = None;
            changed = true;
        }
        if let Some(ref hw) = self.refresh_hw_ids
            && &id.hw_ids != hw
        {
            id.hw_ids = hw.clone();
            changed = true;
        }
        if let Some(ref pu) = self.refresh_part_uuid
            && &id.part_uuid != pu
        {
            id.part_uuid = pu.clone();
            changed = true;
        }
        if let Some(len) = self.refresh_dev_len_bytes
            && id.dev_len_bytes != len
        {
            id.dev_len_bytes = len;
            changed = true;
        }
        changed
    }
}

/// Structured refusal from the layered `DataDiskIdentity` binder.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BindError {
    /// Exact byte-size gate rejected a candidate that otherwise matched this
    /// member's identity.
    SizeMismatch {
        member_guid: Guid,
        member_name: String,
        expected_dev_len: u64,
        required_end: u64,
        candidate: CandidateDevice,
    },
    /// Tier 2b: uniquely matched disk's `fs_sig` changed from `Some(expected)`
    /// to `actual`, and [`BindPolicy::accept_fs_change`] is `false`.
    UnexpectedFsChange {
        member_guid: Guid,
        member_name: String,
        expected: FsSignature,
        actual: Option<FsSignature>,
        candidate: CandidateDevice,
    },
    /// Tier 4: candidate matched `fs_sig` without a matching `part_uuid` (or
    /// whole-disk `gpt_disk_guid`), `hw_ids` is disjoint, old `hw_ids` is
    /// absent, and [`BindPolicy::allow_cloned_disk`] is `false`.
    ClonedDisk {
        member_guid: Guid,
        member_name: String,
        old_hw_ids: Vec<String>,
        candidate: CandidateDevice,
    },
    /// Tier 5: unpartitioned blank raw disk (`part_uuid`, `gpt_disk_guid`, `fs_sig` all
    /// `None`) whose `hw_ids` changed; refuses to guess and directs the
    /// operator to `ferraid disk rebind`.
    RawBlankDiskMoved {
        pool_name: String,
        member_guid: Guid,
        member_name: String,
        old_hw_ids: Vec<String>,
        candidates: Vec<CandidateDevice>,
    },
    /// Ambiguity hard error: `>= 2` present devices match the same member
    /// (e.g. original + `dd` clone both attached, or a conflicting device
    /// still holds old `hw_ids`).
    AmbiguousMember {
        member_guid: Guid,
        member_name: String,
        candidates: Vec<CandidateDevice>,
    },
    /// Duplicate hard error: `1` present candidate matches `>= 2` members.
    DuplicateCandidate {
        candidate: CandidateDevice,
        members: Vec<(Guid, String)>,
    },
    /// Candidate matched `hw_ids` uniquely, but its GPT `part_uuid` or
    /// `gpt_disk_guid` contradicted the recorded identity (disk repartitioned
    /// out of band).
    PartitionIdentityChanged {
        member_guid: Guid,
        member_name: String,
        expected_part_uuid: Option<String>,
        actual_part_uuid: Option<String>,
        expected_gpt_disk_guid: Option<String>,
        actual_gpt_disk_guid: Option<String>,
        candidate: CandidateDevice,
    },
}

/// Format a candidate's full identifying tuple for operator diagnostics:
/// `(path, major:minor, hw_ids, part_uuid, fs_sig)`.
pub fn format_candidate(c: &CandidateDevice) -> String {
    let fs = match &c.fs_sig {
        Some(sig) => format!("{:?}:{}", sig.kind, sig.uuid),
        None => "none".to_string(),
    };
    let part = c.part_uuid.as_deref().unwrap_or("none");
    format!(
        "(path={}, dev={}:{}, len={}, hw_ids={:?}, part_uuid={}, fs_sig={})",
        c.path.display(),
        c.dev_num.0,
        c.dev_num.1,
        c.dev_len_bytes,
        c.hw_ids,
        part,
        fs
    )
}

impl fmt::Display for BindError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            BindError::SizeMismatch {
                member_guid,
                member_name,
                expected_dev_len,
                required_end,
                candidate,
            } => {
                if candidate.dev_len_bytes > *expected_dev_len
                    && candidate.dev_len_bytes >= *required_end
                {
                    write!(
                        f,
                        "member '{}' ({}) grew from {} to {} bytes ({}); \
                         re-run with --allow-grown-disk to accept the expanded device",
                        member_name,
                        member_guid,
                        expected_dev_len,
                        candidate.dev_len_bytes,
                        format_candidate(candidate)
                    )
                } else {
                    write!(
                        f,
                        "member '{}' ({}) failed byte-size gate: expected {} bytes \
                         (min required {}), found {} bytes ({})",
                        member_name,
                        member_guid,
                        expected_dev_len,
                        required_end,
                        candidate.dev_len_bytes,
                        format_candidate(candidate)
                    )
                }
            }
            BindError::UnexpectedFsChange {
                member_guid,
                member_name,
                expected,
                actual,
                candidate,
            } => write!(
                f,
                "member '{}' ({}) filesystem signature changed unexpectedly: expected {:?}:{}, \
                 found {:?} on {}; refusing assembly (pass --accept-fs-change or run \
                 `ferraid disk refresh-id` if this reformat was intentional)",
                member_name,
                member_guid,
                expected.kind,
                expected.uuid,
                actual,
                format_candidate(candidate)
            ),
            BindError::ClonedDisk {
                member_guid,
                member_name,
                old_hw_ids,
                candidate,
            } => write!(
                f,
                "member '{}' ({}) matched filesystem signature on a device with disjoint \
                 hardware IDs and no matching PARTUUID (was {:?}, found {}); refusing \
                 suspected dd clone — pass --allow-cloned-disk or run `ferraid disk rebind` \
                 to authorize clone substitution",
                member_name,
                member_guid,
                old_hw_ids,
                format_candidate(candidate)
            ),
            BindError::RawBlankDiskMoved {
                pool_name,
                member_guid,
                member_name,
                old_hw_ids,
                candidates,
            } => {
                let cands = candidates
                    .iter()
                    .map(format_candidate)
                    .collect::<Vec<_>>()
                    .join(", ");
                let example_path = candidates
                    .first()
                    .map(|c| c.path.display().to_string())
                    .unwrap_or_else(|| "<path>".to_string());
                write!(
                    f,
                    "member '{}' ({}) is a blank raw disk with no PARTUUID/GPT/filesystem \
                     signature whose hardware IDs changed (was {:?}); refusing to guess. \
                     Rebind explicitly with: `ferraid disk rebind {} --map {}={}` \
                     (matching-size blank candidates: [{}])",
                    member_name,
                    member_guid,
                    old_hw_ids,
                    pool_name,
                    member_name,
                    example_path,
                    cands
                )
            }
            BindError::AmbiguousMember {
                member_guid,
                member_name,
                candidates,
            } => {
                let cands = candidates
                    .iter()
                    .map(format_candidate)
                    .collect::<Vec<_>>()
                    .join(", ");
                write!(
                    f,
                    "ambiguous identity for member '{}' ({}): {} conflicting candidates match: [{}]",
                    member_name,
                    member_guid,
                    candidates.len(),
                    cands
                )
            }
            BindError::DuplicateCandidate { candidate, members } => {
                let mems = members
                    .iter()
                    .map(|(g, n)| format!("'{}' ({})", n, g))
                    .collect::<Vec<_>>()
                    .join(", ");
                write!(
                    f,
                    "duplicate identity match: candidate {} matches {} members: [{}]",
                    format_candidate(candidate),
                    members.len(),
                    mems
                )
            }
            BindError::PartitionIdentityChanged {
                member_guid,
                member_name,
                expected_part_uuid,
                actual_part_uuid,
                expected_gpt_disk_guid,
                actual_gpt_disk_guid,
                candidate,
            } => write!(
                f,
                "member '{}' ({}) matched hardware IDs on {}, but GPT identity changed \
                 (part_uuid {:?} -> {:?}, gpt_disk_guid {:?} -> {:?}); refusing out-of-band \
                 repartitioned disk",
                member_name,
                member_guid,
                format_candidate(candidate),
                expected_part_uuid,
                actual_part_uuid,
                expected_gpt_disk_guid,
                actual_gpt_disk_guid
            ),
        }
    }
}

impl std::error::Error for BindError {}

/// Outcome of binding a list of [`MemberMeta`] entries against scanned
/// [`CandidateDevice`]s.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BindResult {
    /// Successfully bound members, in member-list order.
    pub bindings: Vec<MemberBinding>,
    /// Members with no matching candidate and no binding error (genuinely
    /// absent disks — handled by caller's degraded-boot policy).
    pub missing: Vec<(Guid, String)>,
    /// Hard binding errors that MUST refuse assembly.
    pub errors: Vec<BindError>,
}

impl BindResult {
    /// True when zero binding errors occurred (missing disks may still exist
    /// and are checked separately by the caller).
    pub fn is_ok(&self) -> bool {
        self.errors.is_empty()
    }

    /// Look up the binding for `member_guid`.
    pub fn binding_for(&self, member_guid: Guid) -> Option<&MemberBinding> {
        self.bindings.iter().find(|b| b.member_guid == member_guid)
    }

    /// True if any binding requires committing refreshed identity fields into
    /// `ArrayMeta`.
    pub fn any_refresh_needed(&self) -> bool {
        self.bindings
            .iter()
            .any(MemberBinding::needs_identity_commit)
    }
}

/// Structured error returned by [`pair_parity_meta_partition`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ParityPairError {
    /// `meta_cand` is not a `FERRAID_META_TYPE_GUID` partition or lacks a
    /// parent device `(major, minor)`.
    InvalidMetaPartition { path: PathBuf, reason: String },
    /// No sibling `FERRAID_PARITY_TYPE_GUID` partition exists on the same
    /// parent whole disk.
    MissingParityPayload {
        member_guid: Guid,
        member_name: String,
        meta_path: PathBuf,
        parent_dev_num: (u32, u32),
    },
    /// Multiple sibling `FERRAID_PARITY_TYPE_GUID` partitions exist on the
    /// same parent whole disk.
    AmbiguousParityPayload {
        member_guid: Guid,
        member_name: String,
        meta_path: PathBuf,
        candidates: Vec<CandidateDevice>,
    },
    /// Sibling Partition 1's `part_uuid` disagrees with
    /// `member.identity.part_uuid`.
    PartUuidMismatch {
        member_guid: Guid,
        member_name: String,
        expected: String,
        actual: Option<String>,
        payload_path: PathBuf,
    },
    /// Sibling Partition 1 is smaller than `member.io_offset + effective_usable()`.
    PayloadTooSmall {
        member_guid: Guid,
        member_name: String,
        required_bytes: u64,
        actual_bytes: u64,
        payload_path: PathBuf,
    },
}

impl fmt::Display for ParityPairError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ParityPairError::InvalidMetaPartition { path, reason } => {
                write!(f, "invalid GPT Partition 2 {}: {}", path.display(), reason)
            }
            ParityPairError::MissingParityPayload {
                member_guid,
                member_name,
                meta_path,
                parent_dev_num,
            } => write!(
                f,
                "parity member '{}' ({}) Partition 2 ({}) has no sibling \
                 FERRAID_PARITY_TYPE_GUID Partition 1 on parent {}:{}",
                member_name,
                member_guid,
                meta_path.display(),
                parent_dev_num.0,
                parent_dev_num.1
            ),
            ParityPairError::AmbiguousParityPayload {
                member_guid,
                member_name,
                meta_path,
                candidates,
            } => {
                let cands = candidates
                    .iter()
                    .map(format_candidate)
                    .collect::<Vec<_>>()
                    .join(", ");
                write!(
                    f,
                    "parity member '{}' ({}) Partition 2 ({}) has {} sibling \
                     FERRAID_PARITY_TYPE_GUID partitions on the same parent: [{}]",
                    member_name,
                    member_guid,
                    meta_path.display(),
                    candidates.len(),
                    cands
                )
            }
            ParityPairError::PartUuidMismatch {
                member_guid,
                member_name,
                expected,
                actual,
                payload_path,
            } => write!(
                f,
                "parity member '{}' ({}) sibling Partition 1 ({}) PARTUUID mismatch: \
                 expected {}, found {:?}",
                member_name,
                member_guid,
                payload_path.display(),
                expected,
                actual
            ),
            ParityPairError::PayloadTooSmall {
                member_guid,
                member_name,
                required_bytes,
                actual_bytes,
                payload_path,
            } => write!(
                f,
                "parity member '{}' ({}) sibling Partition 1 ({}) is too small: \
                 need {} bytes, found {} bytes",
                member_name,
                member_guid,
                payload_path.display(),
                required_bytes,
                actual_bytes
            ),
        }
    }
}

impl std::error::Error for ParityPairError {}

// ---- internal matching primitives ------------------------------------------

fn guid_eq(a: &str, b: &str) -> bool {
    a.eq_ignore_ascii_case(b)
}

fn opt_guid_eq(a: Option<&str>, b: Option<&str>) -> bool {
    matches!((a, b), (Some(x), Some(y)) if guid_eq(x, y))
}

fn fs_sig_eq(a: &FsSignature, b: &FsSignature) -> bool {
    a.kind == b.kind && a.uuid.eq_ignore_ascii_case(&b.uuid)
}

fn hw_ids_intersect(a: &[String], b: &[String]) -> bool {
    !a.is_empty() && !b.is_empty() && a.iter().any(|x| b.iter().any(|y| x == y))
}

fn canonical_hw_ids(ids: &[String]) -> Vec<String> {
    let mut out = ids.to_vec();
    out.sort();
    out.dedup();
    out
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FsState {
    Matched,
    Changed,
    NewlyFormatted,
    BothBlank,
}

fn classify_fs(expected: Option<&FsSignature>, actual: Option<&FsSignature>) -> FsState {
    match (expected, actual) {
        (Some(old), Some(cur)) if fs_sig_eq(old, cur) => FsState::Matched,
        (Some(_), _) => FsState::Changed,
        (None, Some(_)) => FsState::NewlyFormatted,
        (None, None) => FsState::BothBlank,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MatchKind {
    Anchor,
    Tier1Strong { grown: bool, fs_sig_only: bool },
    Tier2PostCreateMkfs { grown: bool },
    Tier2bFsChange { hw_changed: bool, grown: bool },
    Tier3HbaSwap { newly_formatted: bool, grown: bool },
    Tier4ClonedDisk { grown: bool },
    PartitionIdentityChanged,
}

impl MatchKind {
    fn is_fs_sig_only(self) -> bool {
        matches!(
            self,
            MatchKind::Tier4ClonedDisk { .. }
                | MatchKind::Tier1Strong {
                    fs_sig_only: true,
                    ..
                }
        )
    }
}

#[derive(Debug, Clone, Copy)]
struct SizeReject {
    expected_dev_len: u64,
    required_end: u64,
    fs_sig_only: bool,
}

enum PairEval {
    NoMatch,
    SizeRejected(SizeReject),
    Matched(MatchKind),
}

fn evaluate_pair(member: &MemberMeta, cand: &CandidateDevice, policy: BindPolicy) -> PairEval {
    // A `MemberRole::Data` member can never bind to a Ferraid-typed parity
    // payload or dedicated metadata partition (in `N=1, P=1`, parity Partition 1
    // holds `XOR(d0)` — a literal copy of `d0`'s filesystem superblock).
    if member.role == MemberRole::Data
        && cand.gpt_type_guid.as_deref().is_some_and(|g| {
            guid_eq(g, FERRAID_PARITY_TYPE_GUID) || guid_eq(g, FERRAID_META_TYPE_GUID)
        })
    {
        return PairEval::NoMatch;
    }

    let Some(id) = member.identity.as_ref() else {
        // Anchored member without `DataDiskIdentity`: match by on-disk anchor disk_guid.
        if cand.anchor.is_some_and(|a| a.disk_guid == member.guid) {
            return PairEval::Matched(MatchKind::Anchor);
        }
        return PairEval::NoMatch;
    };

    let part_uuid_match = opt_guid_eq(id.part_uuid.as_deref(), cand.part_uuid.as_deref());
    let part_uuid_conflict = id.part_uuid.is_some() && cand.part_uuid.is_some() && !part_uuid_match;

    // Whole-disk `gpt_disk_guid` matching only applies when neither the
    // member nor the candidate is a partition.
    let whole_disk_pair =
        id.part_uuid.is_none() && cand.part_uuid.is_none() && cand.parent_dev_num.is_none();
    let whole_disk_gpt_match =
        whole_disk_pair && opt_guid_eq(id.gpt_disk_guid.as_deref(), cand.gpt_disk_guid.as_deref());
    let whole_disk_gpt_conflict = whole_disk_pair
        && id.gpt_disk_guid.is_some()
        && cand.gpt_disk_guid.is_some()
        && !whole_disk_gpt_match;

    let hw_match = hw_ids_intersect(&id.hw_ids, &cand.hw_ids);
    let hw_disjoint = !id.hw_ids.is_empty() && !hw_match;

    // Parity disks store XOR/RS over data disks (in `N=1, P=1`, a literal copy
    // of `d0`'s filesystem superblock). Ignore `fs_sig` completely for parity
    // members so they never record `refresh_fs_sig` or match Branch 4
    // (`Tier4ClonedDisk`) on `fs_sig`.
    let fs_state = if member.role == MemberRole::Parity {
        FsState::BothBlank
    } else {
        classify_fs(id.fs_sig.as_ref(), cand.fs_sig.as_ref())
    };

    let file_hint_match = id.hw_ids.is_empty()
        && id.part_uuid.is_none()
        && id.gpt_disk_guid.is_none()
        && id
            .file_hint
            .as_deref()
            .is_some_and(|hint| cand.path == Path::new(hint));

    // Gate 1: Exact byte-size gate (refuse shrunk or unexpectedly grown devices).
    let (required_end, end_overflow) = member.io_offset.overflowing_add(member.effective_usable());
    let too_small =
        end_overflow || cand.dev_len_bytes < required_end || cand.dev_len_bytes < id.dev_len_bytes;
    let grown = cand.dev_len_bytes > id.dev_len_bytes;
    if too_small || (grown && !policy.allow_grown) {
        let non_fs_identity =
            part_uuid_match || whole_disk_gpt_match || hw_match || file_hint_match;
        if non_fs_identity || fs_state == FsState::Matched {
            return PairEval::SizeRejected(SizeReject {
                expected_dev_len: id.dev_len_bytes,
                required_end: if end_overflow { u64::MAX } else { required_end },
                fs_sig_only: !non_fs_identity,
            });
        }
        return PairEval::NoMatch;
    }

    // Branch 1: `part_uuid` matches (partitions).
    if part_uuid_match {
        let kind = match fs_state {
            FsState::Changed => MatchKind::Tier2bFsChange {
                hw_changed: hw_disjoint,
                grown,
            },
            FsState::NewlyFormatted if hw_disjoint => MatchKind::Tier3HbaSwap {
                newly_formatted: true,
                grown,
            },
            FsState::NewlyFormatted => MatchKind::Tier2PostCreateMkfs { grown },
            FsState::Matched | FsState::BothBlank if hw_disjoint => MatchKind::Tier3HbaSwap {
                newly_formatted: false,
                grown,
            },
            FsState::Matched | FsState::BothBlank => MatchKind::Tier1Strong {
                grown,
                fs_sig_only: false,
            },
        };
        return PairEval::Matched(kind);
    }

    // Branch 2: whole-disk `gpt_disk_guid` matches.
    if whole_disk_gpt_match {
        let kind = match fs_state {
            FsState::Changed => MatchKind::Tier2bFsChange {
                hw_changed: hw_disjoint,
                grown,
            },
            FsState::NewlyFormatted if hw_disjoint => MatchKind::Tier3HbaSwap {
                newly_formatted: true,
                grown,
            },
            FsState::NewlyFormatted => MatchKind::Tier2PostCreateMkfs { grown },
            FsState::Matched | FsState::BothBlank if hw_disjoint => MatchKind::Tier3HbaSwap {
                newly_formatted: false,
                grown,
            },
            FsState::Matched | FsState::BothBlank => MatchKind::Tier1Strong {
                grown,
                fs_sig_only: false,
            },
        };
        return PairEval::Matched(kind);
    }

    // Branch 3: `hw_ids` intersects (same physical disk / port).
    if hw_match {
        if fs_state == FsState::Changed {
            return PairEval::Matched(MatchKind::Tier2bFsChange {
                hw_changed: false,
                grown,
            });
        }
        if part_uuid_conflict
            || whole_disk_gpt_conflict
            || (id.part_uuid.is_some() && cand.part_uuid.is_none())
            || (whole_disk_pair && id.gpt_disk_guid.is_some() && cand.gpt_disk_guid.is_none())
        {
            return PairEval::Matched(MatchKind::PartitionIdentityChanged);
        }
        let kind = match fs_state {
            FsState::NewlyFormatted => MatchKind::Tier2PostCreateMkfs { grown },
            FsState::Matched | FsState::BothBlank => MatchKind::Tier1Strong {
                grown,
                fs_sig_only: false,
            },
            FsState::Changed => unreachable!(),
        };
        return PairEval::Matched(kind);
    }

    // Branch 4: `fs_sig` matches without `part_uuid`, `gpt_disk_guid`, or `hw_ids`.
    if fs_state == FsState::Matched {
        if hw_disjoint || id.part_uuid.is_some() || id.gpt_disk_guid.is_some() {
            // Tier 4 (`dd` clone guard): `fs_sig` matches without unique
            // `part_uuid` (or `gpt_disk_guid`) and `hw_ids` is disjoint.
            return PairEval::Matched(MatchKind::Tier4ClonedDisk { grown });
        }
        // No `hw_ids`, `part_uuid`, or `gpt_disk_guid` was recorded (e.g.
        // synthetic or file-backed test member identified purely by `fs_sig`).
        return PairEval::Matched(MatchKind::Tier1Strong {
            grown,
            fs_sig_only: true,
        });
    }

    // Branch 5: dev/test `file_hint` fallback (only when no hardware/GPT IDs
    // were recorded).
    if file_hint_match {
        let kind = match fs_state {
            FsState::Changed => MatchKind::Tier2bFsChange {
                hw_changed: false,
                grown,
            },
            FsState::NewlyFormatted => MatchKind::Tier2PostCreateMkfs { grown },
            FsState::Matched | FsState::BothBlank => MatchKind::Tier1Strong {
                grown,
                fs_sig_only: false,
            },
        };
        return PairEval::Matched(kind);
    }

    PairEval::NoMatch
}

/// Bind `members` against `candidates` using the layered
/// `DataDiskIdentity` protocol.
///
/// Pure and deterministic: performs no IO and uses ordered collections only.
pub fn bind_members(
    pool_name: &str,
    members: &[MemberMeta],
    candidates: &[CandidateDevice],
    policy: BindPolicy,
) -> BindResult {
    let mut member_matches: Vec<Vec<(usize, MatchKind)>> = vec![Vec::new(); members.len()];
    let mut size_rejects: Vec<Vec<(usize, SizeReject)>> = vec![Vec::new(); members.len()];
    let mut cand_to_members: BTreeMap<usize, Vec<usize>> = BTreeMap::new();

    for (mi, member) in members.iter().enumerate() {
        for (ci, cand) in candidates.iter().enumerate() {
            match evaluate_pair(member, cand, policy) {
                PairEval::NoMatch => {}
                PairEval::SizeRejected(rej) => size_rejects[mi].push((ci, rej)),
                PairEval::Matched(kind) => {
                    member_matches[mi].push((ci, kind));
                    cand_to_members.entry(ci).or_default().push(mi);
                }
            }
        }
    }

    // In `N=1, P=1` `MetadataMode::External` pools (where parity disks do not carry a Ferraid
    // GPT type GUID), parity holds `XOR(d0)` — a literal copy of `d0`'s
    // filesystem superblock. Drop any `fs_sig`-only Data-member match or size
    // reject against a candidate already claimed by a `MemberRole::Parity`
    // member (which only ever matches via non-`fs_sig` identity).
    let parity_claimed_cands: BTreeSet<usize> = members
        .iter()
        .enumerate()
        .filter(|(_, m)| m.role == MemberRole::Parity)
        .flat_map(|(mi, _)| member_matches[mi].iter().map(|&(ci, _)| ci))
        .collect();
    if !parity_claimed_cands.is_empty() {
        for (mi, member) in members.iter().enumerate() {
            if member.role != MemberRole::Data {
                continue;
            }
            member_matches[mi].retain(|&(ci, kind)| {
                let drop_hit = parity_claimed_cands.contains(&ci) && kind.is_fs_sig_only();
                if drop_hit && let Some(mis) = cand_to_members.get_mut(&ci) {
                    mis.retain(|&m| m != mi);
                }
                !drop_hit
            });
            size_rejects[mi]
                .retain(|&(ci, rej)| !(parity_claimed_cands.contains(&ci) && rej.fs_sig_only));
        }
        cand_to_members.retain(|_, mis| !mis.is_empty());
    }

    let mut bindings = Vec::new();
    let mut missing = Vec::new();
    let mut errors = Vec::new();
    let mut duplicate_members: BTreeSet<usize> = BTreeSet::new();

    // Cross-member duplicate check: 1 candidate matching >= 2 members is an
    // unconditional hard error.
    for (&ci, mis) in &cand_to_members {
        if mis.len() >= 2 {
            for &mi in mis {
                duplicate_members.insert(mi);
            }
            errors.push(BindError::DuplicateCandidate {
                candidate: candidates[ci].clone(),
                members: mis
                    .iter()
                    .map(|&mi| (members[mi].guid, members[mi].name.clone()))
                    .collect(),
            });
        }
    }

    // Per-member resolution.
    for (mi, member) in members.iter().enumerate() {
        if duplicate_members.contains(&mi) {
            continue;
        }
        let matches = &member_matches[mi];
        if matches.len() >= 2 {
            errors.push(BindError::AmbiguousMember {
                member_guid: member.guid,
                member_name: member.name.clone(),
                candidates: matches
                    .iter()
                    .map(|&(ci, _)| candidates[ci].clone())
                    .collect(),
            });
            continue;
        }

        if let Some(&(ci, kind)) = matches.first() {
            let cand = &candidates[ci];
            let id = member.identity.as_ref();

            // Guard for Tier 3 & Tier 4: verify no OTHER present
            // device still holds any of the member's old `hw_ids` (even if
            // that device was resized or wiped).
            if matches!(
                kind,
                MatchKind::Tier3HbaSwap { .. } | MatchKind::Tier4ClonedDisk { .. }
            ) && let Some(id) = id
            {
                let conflicting_old: Vec<CandidateDevice> = candidates
                    .iter()
                    .enumerate()
                    .filter(|&(cj, other)| cj != ci && hw_ids_intersect(&id.hw_ids, &other.hw_ids))
                    .map(|(_, other)| other.clone())
                    .collect();
                if !conflicting_old.is_empty() {
                    let mut all = Vec::with_capacity(1 + conflicting_old.len());
                    all.push(cand.clone());
                    all.extend(conflicting_old);
                    errors.push(BindError::AmbiguousMember {
                        member_guid: member.guid,
                        member_name: member.name.clone(),
                        candidates: all,
                    });
                    continue;
                }
            }

            let refresh_len = |grown: bool| grown.then_some(cand.dev_len_bytes);
            let refreshed_hw = || {
                if cand.hw_ids.is_empty() {
                    None
                } else {
                    Some(canonical_hw_ids(&cand.hw_ids))
                }
            };

            match kind {
                MatchKind::Anchor => {
                    bindings.push(MemberBinding {
                        member_guid: member.guid,
                        member_name: member.name.clone(),
                        candidate: cand.clone(),
                        tier: BindTier::Anchor,
                        refresh_fs_sig: None,
                        clear_fs_sig: false,
                        refresh_hw_ids: None,
                        refresh_part_uuid: None,
                        refresh_dev_len_bytes: None,
                    });
                }
                MatchKind::Tier1Strong { grown, .. } => {
                    bindings.push(MemberBinding {
                        member_guid: member.guid,
                        member_name: member.name.clone(),
                        candidate: cand.clone(),
                        tier: BindTier::Tier1Strong,
                        refresh_fs_sig: None,
                        clear_fs_sig: false,
                        refresh_hw_ids: None,
                        refresh_part_uuid: None,
                        refresh_dev_len_bytes: refresh_len(grown),
                    });
                }
                MatchKind::Tier2PostCreateMkfs { grown } => {
                    bindings.push(MemberBinding {
                        member_guid: member.guid,
                        member_name: member.name.clone(),
                        candidate: cand.clone(),
                        tier: BindTier::Tier2PostCreateMkfs,
                        refresh_fs_sig: cand.fs_sig.clone(),
                        clear_fs_sig: false,
                        refresh_hw_ids: None,
                        refresh_part_uuid: None,
                        refresh_dev_len_bytes: refresh_len(grown),
                    });
                }
                MatchKind::Tier2bFsChange { hw_changed, grown } => {
                    let expected = id
                        .and_then(|i| i.fs_sig.clone())
                        .expect("Tier2bFsChange requires id.fs_sig == Some");
                    if policy.accept_fs_change {
                        log::warn!(
                            "member '{}' ({}) filesystem signature changed from {:?}:{} to {:?} \
                             on {}; accepting due to --accept-fs-change",
                            member.name,
                            member.guid,
                            expected.kind,
                            expected.uuid,
                            cand.fs_sig,
                            cand.path.display()
                        );
                        bindings.push(MemberBinding {
                            member_guid: member.guid,
                            member_name: member.name.clone(),
                            candidate: cand.clone(),
                            tier: BindTier::Tier2bAcceptedFsChange,
                            refresh_fs_sig: cand.fs_sig.clone(),
                            clear_fs_sig: cand.fs_sig.is_none(),
                            refresh_hw_ids: if hw_changed { refreshed_hw() } else { None },
                            refresh_part_uuid: None,
                            refresh_dev_len_bytes: refresh_len(grown),
                        });
                    } else {
                        log::warn!(
                            "member '{}' ({}) filesystem signature changed unexpectedly from \
                             {:?}:{} to {:?} on {}; refusing bind",
                            member.name,
                            member.guid,
                            expected.kind,
                            expected.uuid,
                            cand.fs_sig,
                            cand.path.display()
                        );
                        errors.push(BindError::UnexpectedFsChange {
                            member_guid: member.guid,
                            member_name: member.name.clone(),
                            expected,
                            actual: cand.fs_sig.clone(),
                            candidate: cand.clone(),
                        });
                    }
                }
                MatchKind::Tier3HbaSwap {
                    newly_formatted,
                    grown,
                } => {
                    bindings.push(MemberBinding {
                        member_guid: member.guid,
                        member_name: member.name.clone(),
                        candidate: cand.clone(),
                        tier: BindTier::Tier3HbaSwap,
                        refresh_fs_sig: if newly_formatted {
                            cand.fs_sig.clone()
                        } else {
                            None
                        },
                        clear_fs_sig: false,
                        refresh_hw_ids: refreshed_hw(),
                        refresh_part_uuid: None,
                        refresh_dev_len_bytes: refresh_len(grown),
                    });
                }
                MatchKind::Tier4ClonedDisk { grown } => {
                    let id = id.expect("Tier4ClonedDisk requires identity");
                    if policy.allow_cloned_disk {
                        let refresh_part_uuid =
                            if !opt_guid_eq(id.part_uuid.as_deref(), cand.part_uuid.as_deref())
                                && (id.part_uuid.is_some() || cand.part_uuid.is_some())
                            {
                                Some(cand.part_uuid.clone())
                            } else {
                                None
                            };
                        bindings.push(MemberBinding {
                            member_guid: member.guid,
                            member_name: member.name.clone(),
                            candidate: cand.clone(),
                            tier: BindTier::Tier4AllowedClone,
                            refresh_fs_sig: None,
                            clear_fs_sig: false,
                            refresh_hw_ids: refreshed_hw(),
                            refresh_part_uuid,
                            refresh_dev_len_bytes: refresh_len(grown),
                        });
                    } else {
                        errors.push(BindError::ClonedDisk {
                            member_guid: member.guid,
                            member_name: member.name.clone(),
                            old_hw_ids: id.hw_ids.clone(),
                            candidate: cand.clone(),
                        });
                    }
                }
                MatchKind::PartitionIdentityChanged => {
                    let id = id.expect("PartitionIdentityChanged requires identity");
                    errors.push(BindError::PartitionIdentityChanged {
                        member_guid: member.guid,
                        member_name: member.name.clone(),
                        expected_part_uuid: id.part_uuid.clone(),
                        actual_part_uuid: cand.part_uuid.clone(),
                        expected_gpt_disk_guid: id.gpt_disk_guid.clone(),
                        actual_gpt_disk_guid: cand.gpt_disk_guid.clone(),
                        candidate: cand.clone(),
                    });
                }
            }
            continue;
        }

        // Zero size-passing matches for this member.
        if !size_rejects[mi].is_empty() {
            for &(ci, rej) in &size_rejects[mi] {
                errors.push(BindError::SizeMismatch {
                    member_guid: member.guid,
                    member_name: member.name.clone(),
                    expected_dev_len: rej.expected_dev_len,
                    required_end: rej.required_end,
                    candidate: candidates[ci].clone(),
                });
            }
            continue;
        }

        // Tier 5: unpartitioned blank raw disk moved across HBA before `mkfs`.
        if let Some(id) = member.identity.as_ref()
            && id.part_uuid.is_none()
            && id.gpt_disk_guid.is_none()
            && id.fs_sig.is_none()
            && !id.hw_ids.is_empty()
        {
            let (required_end, end_overflow) =
                member.io_offset.overflowing_add(member.effective_usable());
            let blank_moved: Vec<CandidateDevice> = candidates
                .iter()
                .enumerate()
                .filter(|&(ci, c)| {
                    !end_overflow
                        && !cand_to_members.contains_key(&ci)
                        && c.part_uuid.is_none()
                        && c.gpt_disk_guid.is_none()
                        && c.fs_sig.is_none()
                        && c.anchor.is_none()
                        && c.dev_len_bytes >= required_end
                        && c.dev_len_bytes >= id.dev_len_bytes
                        && (c.dev_len_bytes == id.dev_len_bytes || policy.allow_grown)
                        && !hw_ids_intersect(&id.hw_ids, &c.hw_ids)
                })
                .map(|(_, c)| c.clone())
                .collect();
            if !blank_moved.is_empty() {
                errors.push(BindError::RawBlankDiskMoved {
                    pool_name: pool_name.to_string(),
                    member_guid: member.guid,
                    member_name: member.name.clone(),
                    old_hw_ids: id.hw_ids.clone(),
                    candidates: blank_moved,
                });
                continue;
            }
        }

        missing.push((member.guid, member.name.clone()));
    }

    BindResult {
        bindings,
        missing,
        errors,
    }
}

/// Convenience wrapper over [`bind_members`] for an [`ArrayMeta`].
pub fn bind_array_members(
    meta: &ArrayMeta,
    candidates: &[CandidateDevice],
    policy: BindPolicy,
) -> BindResult {
    bind_members(&meta.array_name, &meta.members, candidates, policy)
}

/// Match a `MetadataMode::Gpt` dedicated Partition 2 (`FERRAID_META_TYPE_GUID`)
/// to its sibling payload Partition 1 on the same parent whole disk
/// (`parent_dev_num`), for EITHER `MemberRole::Data` or `MemberRole::Parity`,
/// cross-checked against `member.identity.part_uuid` and `member.effective_usable()`.
#[allow(clippy::result_large_err)]
pub fn pair_member_meta_partition<'a>(
    candidates: &'a [CandidateDevice],
    meta_cand: &CandidateDevice,
    member: &MemberMeta,
) -> Result<&'a CandidateDevice, ParityPairError> {
    let is_meta_type = meta_cand
        .gpt_type_guid
        .as_deref()
        .is_some_and(|g| guid_eq(g, FERRAID_META_TYPE_GUID));
    if !is_meta_type {
        return Err(ParityPairError::InvalidMetaPartition {
            path: meta_cand.path.clone(),
            reason: format!(
                "expected GPT type GUID {}, found {:?}",
                FERRAID_META_TYPE_GUID, meta_cand.gpt_type_guid
            ),
        });
    }
    let Some(parent) = meta_cand.parent_dev_num else {
        return Err(ParityPairError::InvalidMetaPartition {
            path: meta_cand.path.clone(),
            reason: "metadata partition has no parent whole-disk (major, minor)".to_string(),
        });
    };

    let mut siblings: Vec<&CandidateDevice> = candidates
        .iter()
        .filter(|c| {
            if c.dev_num == meta_cand.dev_num || c.parent_dev_num != Some(parent) {
                return false;
            }
            match member.role {
                MemberRole::Parity => c
                    .gpt_type_guid
                    .as_deref()
                    .is_some_and(|g| guid_eq(g, FERRAID_PARITY_TYPE_GUID)),
                MemberRole::Data => !c.gpt_type_guid.as_deref().is_some_and(|g| {
                    guid_eq(g, FERRAID_META_TYPE_GUID) || guid_eq(g, FERRAID_PARITY_TYPE_GUID)
                }),
            }
        })
        .collect();

    if member.role == MemberRole::Data
        && siblings.len() > 1
        && let Some(expected_uuid) = member
            .identity
            .as_ref()
            .and_then(|id| id.part_uuid.as_deref())
    {
        let exact: Vec<&CandidateDevice> = siblings
            .iter()
            .copied()
            .filter(|c| opt_guid_eq(Some(expected_uuid), c.part_uuid.as_deref()))
            .collect();
        if !exact.is_empty() {
            siblings = exact;
        }
    }

    let payload = match siblings.len() {
        0 => {
            return Err(ParityPairError::MissingParityPayload {
                member_guid: member.guid,
                member_name: member.name.clone(),
                meta_path: meta_cand.path.clone(),
                parent_dev_num: parent,
            });
        }
        1 => siblings[0],
        _ => {
            return Err(ParityPairError::AmbiguousParityPayload {
                member_guid: member.guid,
                member_name: member.name.clone(),
                meta_path: meta_cand.path.clone(),
                candidates: siblings.into_iter().cloned().collect(),
            });
        }
    };

    // Cross-check Partition 1's PARTUUID against `member.identity.part_uuid` if
    // recorded.
    if let Some(expected_uuid) = member
        .identity
        .as_ref()
        .and_then(|id| id.part_uuid.as_deref())
        && !opt_guid_eq(Some(expected_uuid), payload.part_uuid.as_deref())
    {
        return Err(ParityPairError::PartUuidMismatch {
            member_guid: member.guid,
            member_name: member.name.clone(),
            expected: expected_uuid.to_string(),
            actual: payload.part_uuid.clone(),
            payload_path: payload.path.clone(),
        });
    }

    // Cross-check Partition 1's byte length against `io_offset + usable_bytes`.
    let (required_bytes, end_overflow) =
        member.io_offset.overflowing_add(member.effective_usable());
    if end_overflow || payload.dev_len_bytes < required_bytes {
        return Err(ParityPairError::PayloadTooSmall {
            member_guid: member.guid,
            member_name: member.name.clone(),
            required_bytes: if end_overflow {
                u64::MAX
            } else {
                required_bytes
            },
            actual_bytes: payload.dev_len_bytes,
            payload_path: payload.path.clone(),
        });
    }

    Ok(payload)
}

/// Alias for [`pair_member_meta_partition`] for parity-specific callers.
#[allow(clippy::result_large_err)]
pub fn pair_parity_meta_partition<'a>(
    candidates: &'a [CandidateDevice],
    meta_cand: &CandidateDevice,
    member: &MemberMeta,
) -> Result<&'a CandidateDevice, ParityPairError> {
    pair_member_meta_partition(candidates, meta_cand, member)
}

/// Enforce the parent/child device exclusion invariant:
///
/// - **Whole-disk owns children:** if a whole disk's `dev_num` is in
///   `claimed_whole_devs` (e.g. an unpartitioned raw or whole-disk-adopted
///   device), all of its child partitions (`parent_dev_num == Some(whole)`)
///   are excluded.
/// - **Partition owns parent:** if any partition's parent whole-disk `dev_num`
///   is in `claimed_part_parents` (e.g. a `MetadataMode::Gpt` Partition 1/2
///   or a bound GPT data partition), that parent whole disk
///   (`parent_dev_num.is_none()` and `dev_num == parent`) is excluded.
pub fn exclude_parent_child_conflicts(
    candidates: &[CandidateDevice],
    claimed_whole_devs: &BTreeSet<DevNum>,
    claimed_part_parents: &BTreeSet<DevNum>,
) -> Vec<CandidateDevice> {
    candidates
        .iter()
        .filter(|c| match c.parent_dev_num {
            Some(parent) => !claimed_whole_devs.contains(&parent),
            None => !claimed_part_parents.contains(&c.dev_num),
        })
        .cloned()
        .collect()
}

/// Split a set of claimed candidate `dev_num`s into
/// `(claimed_whole_devs, claimed_part_parents)` for
/// [`exclude_parent_child_conflicts`].
pub fn collect_claimed_sets(
    candidates: &[CandidateDevice],
    claimed_dev_nums: &BTreeSet<DevNum>,
) -> (BTreeSet<DevNum>, BTreeSet<DevNum>) {
    let mut claimed_whole_devs = BTreeSet::new();
    let mut claimed_part_parents = BTreeSet::new();
    for c in candidates {
        if claimed_dev_nums.contains(&c.dev_num) {
            match c.parent_dev_num {
                Some(parent) => {
                    claimed_part_parents.insert(parent);
                }
                None => {
                    claimed_whole_devs.insert(c.dev_num);
                }
            }
        }
    }
    (claimed_whole_devs, claimed_part_parents)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ferraid_core::meta::{FsKind, MemberRole, MemberState};

    const DISK_LEN: u64 = 100 << 20;

    fn guid(seed: u8) -> Guid {
        Guid([seed; 32])
    }

    fn xfs(uuid: &str) -> FsSignature {
        FsSignature {
            kind: FsKind::Xfs,
            uuid: uuid.to_string(),
        }
    }

    fn ext4(uuid: &str) -> FsSignature {
        FsSignature {
            kind: FsKind::Ext4,
            uuid: uuid.to_string(),
        }
    }

    fn data_member(seed: u8, name: &str, id: DataDiskIdentity) -> MemberMeta {
        MemberMeta {
            guid: guid(seed),
            name: name.to_string(),
            role: MemberRole::Data,
            state: MemberState::Ok,
            usable_bytes: id.dev_len_bytes,
            io_offset: 0,
            slot: None,
            parity_epoch: 0,
            tail_geom: None,
            identity: Some(id),
        }
    }

    fn cand(path: &str, dev_num: (u32, u32)) -> CandidateDevice {
        CandidateDevice {
            path: PathBuf::from(path),
            dev_len_bytes: DISK_LEN,
            dev_num,
            parent_dev_num: None,
            part_uuid: None,
            gpt_disk_guid: None,
            gpt_type_guid: None,
            hw_ids: Vec::new(),
            fs_sig: None,
            anchor: None,
        }
    }

    #[test]
    fn size_gate_rejects_shrunk_and_grown_unless_allowed() {
        let id = DataDiskIdentity {
            dev_len_bytes: DISK_LEN,
            part_uuid: Some("11111111-1111-4111-8111-111111111111".into()),
            gpt_disk_guid: None,
            hw_ids: vec!["ata-DISK0-part1".into()],
            fs_sig: Some(xfs("aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa")),
            file_hint: None,
        };
        let m = data_member(1, "d0", id);

        // Shrunk disk is ALWAYS rejected, even with allow_grown = true.
        let mut shrunk = cand("/dev/sda1", (8, 1));
        shrunk.parent_dev_num = Some((8, 0));
        shrunk.dev_len_bytes = DISK_LEN - 4096;
        shrunk.part_uuid = Some("11111111-1111-4111-8111-111111111111".into());
        shrunk.hw_ids = vec!["ata-DISK0-part1".into()];
        shrunk.fs_sig = Some(xfs("aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa"));

        let res = bind_members(
            "tank",
            std::slice::from_ref(&m),
            std::slice::from_ref(&shrunk),
            BindPolicy {
                allow_grown: true,
                ..Default::default()
            },
        );
        assert!(!res.is_ok());
        assert!(matches!(res.errors[0], BindError::SizeMismatch { .. }));

        // Grown disk rejected by default, accepted with allow_grown = true.
        let mut grown = shrunk.clone();
        grown.dev_len_bytes = DISK_LEN + (16 << 20);

        let res_refused = bind_members(
            "tank",
            std::slice::from_ref(&m),
            std::slice::from_ref(&grown),
            BindPolicy::default(),
        );
        assert!(!res_refused.is_ok());
        assert!(matches!(
            res_refused.errors[0],
            BindError::SizeMismatch { .. }
        ));
        assert!(
            res_refused.errors[0]
                .to_string()
                .contains("--allow-grown-disk")
        );

        let res_ok = bind_members(
            "tank",
            std::slice::from_ref(&m),
            std::slice::from_ref(&grown),
            BindPolicy {
                allow_grown: true,
                ..Default::default()
            },
        );
        assert!(res_ok.is_ok());
        assert_eq!(res_ok.bindings.len(), 1);
        assert_eq!(res_ok.bindings[0].tier, BindTier::Tier1Strong);
        assert_eq!(
            res_ok.bindings[0].refresh_dev_len_bytes,
            Some(DISK_LEN + (16 << 20))
        );
    }

    #[test]
    fn size_gate_enforces_io_offset_plus_usable_bytes() {
        let mut m = data_member(
            1,
            "d0",
            DataDiskIdentity {
                dev_len_bytes: DISK_LEN,
                part_uuid: Some("11111111-1111-4111-8111-111111111111".into()),
                gpt_disk_guid: None,
                hw_ids: vec!["ata-DISK0".into()],
                fs_sig: None,
                file_hint: None,
            },
        );
        m.io_offset = 1 << 20;
        m.usable_bytes = DISK_LEN; // requires DISK_LEN + 1 MiB

        let mut c = cand("/dev/sda", (8, 0));
        c.dev_len_bytes = DISK_LEN; // matches id.dev_len_bytes, but < io_offset + usable_bytes
        c.part_uuid = Some("11111111-1111-4111-8111-111111111111".into());
        c.hw_ids = vec!["ata-DISK0".into()];

        let res = bind_members("tank", &[m], &[c], BindPolicy::default());
        assert!(!res.is_ok());
        assert!(matches!(res.errors[0], BindError::SizeMismatch { .. }));
    }

    #[test]
    fn tier1_strong_matches_part_uuid_hw_fs_and_whole_disk_gpt() {
        // 1a. Partition matched by case-insensitive part_uuid (blank GPT disk).
        let m_part = data_member(
            1,
            "d0",
            DataDiskIdentity {
                dev_len_bytes: DISK_LEN,
                part_uuid: Some("11111111-1111-4111-8111-11111111111A".into()),
                gpt_disk_guid: None,
                hw_ids: vec!["ata-D0-part1".into(), "wwn-0x1-part1".into()],
                fs_sig: None,
                file_hint: None,
            },
        );
        let mut c_part = cand("/dev/sda1", (8, 1));
        c_part.parent_dev_num = Some((8, 0));
        c_part.part_uuid = Some("11111111-1111-4111-8111-11111111111a".into());
        c_part.hw_ids = vec!["ata-D0-part1".into()];

        // 1b. Raw disk matched by intersecting hw_ids + matching fs_sig.
        let m_raw = data_member(
            2,
            "d1",
            DataDiskIdentity {
                dev_len_bytes: DISK_LEN,
                part_uuid: None,
                gpt_disk_guid: None,
                hw_ids: vec!["ata-D1".into(), "wwn-0x2".into()],
                fs_sig: Some(xfs("22222222-2222-2222-2222-222222222222")),
                file_hint: None,
            },
        );
        let mut c_raw = cand("/dev/sdb", (8, 16));
        c_raw.hw_ids = vec!["wwn-0x2".into()];
        c_raw.fs_sig = Some(xfs("22222222-2222-2222-2222-222222222222"));

        // 1c. Whole-disk GPT adoption matched by gpt_disk_guid + hw_ids.
        let m_whole = data_member(
            3,
            "d2",
            DataDiskIdentity {
                dev_len_bytes: DISK_LEN,
                part_uuid: None,
                gpt_disk_guid: Some("33333333-3333-4333-8333-333333333333".into()),
                hw_ids: vec!["ata-D2".into()],
                fs_sig: None,
                file_hint: None,
            },
        );
        let mut c_whole = cand("/dev/sdc", (8, 32));
        c_whole.gpt_disk_guid = Some("33333333-3333-4333-8333-333333333333".into());
        c_whole.hw_ids = vec!["ata-D2".into()];

        let res = bind_members(
            "tank",
            &[m_part, m_raw, m_whole],
            &[c_whole, c_part, c_raw],
            BindPolicy::default(),
        );
        assert!(res.is_ok(), "unexpected errors: {:?}", res.errors);
        assert!(res.missing.is_empty());
        assert_eq!(res.bindings.len(), 3);
        for b in &res.bindings {
            assert_eq!(b.tier, BindTier::Tier1Strong);
            assert!(!b.needs_identity_commit());
        }
        assert_eq!(res.bindings[0].candidate.path, PathBuf::from("/dev/sda1"));
        assert_eq!(res.bindings[1].candidate.path, PathBuf::from("/dev/sdb"));
        assert_eq!(res.bindings[2].candidate.path, PathBuf::from("/dev/sdc"));
    }

    #[test]
    fn tier2_post_create_mkfs_autobinds_and_refreshes_fs_sig() {
        let mut id = DataDiskIdentity {
            dev_len_bytes: DISK_LEN,
            part_uuid: Some("11111111-1111-4111-8111-111111111111".into()),
            gpt_disk_guid: None,
            hw_ids: vec!["ata-D0-part1".into()],
            fs_sig: None,
            file_hint: None,
        };
        let m = data_member(1, "d0", id.clone());

        let new_fs = xfs("99999999-9999-9999-9999-999999999999");
        let mut c = cand("/dev/sda1", (8, 1));
        c.parent_dev_num = Some((8, 0));
        c.part_uuid = Some("11111111-1111-4111-8111-111111111111".into());
        c.hw_ids = vec!["ata-D0-part1".into()];
        c.fs_sig = Some(new_fs.clone());

        let res = bind_members("tank", &[m], &[c], BindPolicy::default());
        assert!(res.is_ok());
        assert!(res.any_refresh_needed());
        let b = &res.bindings[0];
        assert_eq!(b.tier, BindTier::Tier2PostCreateMkfs);
        assert_eq!(b.refresh_fs_sig, Some(new_fs.clone()));
        assert!(!b.clear_fs_sig);
        assert!(b.apply_refresh(&mut id));
        assert_eq!(id.fs_sig, Some(new_fs));
    }

    #[test]
    fn tier2b_unexpected_fs_change_refuses_unless_accepted() {
        let old_fs = xfs("aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa");
        let new_fs = ext4("bbbbbbbb-bbbb-bbbb-bbbb-bbbbbbbbbbbb");
        let mut id = DataDiskIdentity {
            dev_len_bytes: DISK_LEN,
            part_uuid: Some("11111111-1111-4111-8111-111111111111".into()),
            gpt_disk_guid: None,
            hw_ids: vec!["ata-D0-part1".into()],
            fs_sig: Some(old_fs.clone()),
            file_hint: None,
        };
        let m = data_member(1, "d0", id.clone());

        let mut c = cand("/dev/sda1", (8, 1));
        c.parent_dev_num = Some((8, 0));
        c.part_uuid = Some("11111111-1111-4111-8111-111111111111".into());
        c.hw_ids = vec!["ata-D0-part1".into()];
        c.fs_sig = Some(new_fs.clone());

        // Refused by default.
        let refused = bind_members(
            "tank",
            std::slice::from_ref(&m),
            std::slice::from_ref(&c),
            BindPolicy::default(),
        );
        assert!(!refused.is_ok());
        assert!(refused.bindings.is_empty());
        assert!(matches!(
            &refused.errors[0],
            BindError::UnexpectedFsChange {
                expected,
                actual,
                ..
            } if expected == &old_fs && actual.as_ref() == Some(&new_fs)
        ));
        assert!(refused.errors[0].to_string().contains("--accept-fs-change"));

        // Accepted when accept_fs_change = true.
        let accepted = bind_members(
            "tank",
            std::slice::from_ref(&m),
            std::slice::from_ref(&c),
            BindPolicy {
                accept_fs_change: true,
                ..Default::default()
            },
        );
        assert!(accepted.is_ok());
        assert_eq!(accepted.bindings[0].tier, BindTier::Tier2bAcceptedFsChange);
        assert_eq!(accepted.bindings[0].refresh_fs_sig, Some(new_fs.clone()));
        assert!(accepted.bindings[0].apply_refresh(&mut id));
        assert_eq!(id.fs_sig, Some(new_fs));

        // Also test wipe to None (fs_sig disappeared).
        let mut wiped = c;
        wiped.fs_sig = None;
        let refused_wipe = bind_members(
            "tank",
            std::slice::from_ref(&m),
            std::slice::from_ref(&wiped),
            BindPolicy::default(),
        );
        assert!(matches!(
            &refused_wipe.errors[0],
            BindError::UnexpectedFsChange { actual: None, .. }
        ));
        let accepted_wipe = bind_members(
            "tank",
            std::slice::from_ref(&m),
            &[wiped],
            BindPolicy {
                accept_fs_change: true,
                ..Default::default()
            },
        );
        assert!(accepted_wipe.is_ok());
        assert!(accepted_wipe.bindings[0].clear_fs_sig);
        let mut id2 = m.identity.clone().unwrap();
        assert!(accepted_wipe.bindings[0].apply_refresh(&mut id2));
        assert_eq!(id2.fs_sig, None);
    }

    #[test]
    fn tier3_hba_swap_autobinds_and_refreshes_hw_ids() {
        // 3a. GPT partition moved from internal SATA to USB enclosure (even blank!).
        let mut id_part = DataDiskIdentity {
            dev_len_bytes: DISK_LEN,
            part_uuid: Some("11111111-1111-4111-8111-111111111111".into()),
            gpt_disk_guid: None,
            hw_ids: vec!["ata-WDC_OLD-part1".into()],
            fs_sig: None,
            file_hint: None,
        };
        let m_part = data_member(1, "d0", id_part.clone());
        let mut c_part = cand("/dev/sdb1", (8, 17));
        c_part.parent_dev_num = Some((8, 16));
        c_part.part_uuid = Some("11111111-1111-4111-8111-111111111111".into());
        c_part.hw_ids = vec!["usb-BRIDGE-part1".into(), "scsi-USB-part1".into()];

        // 3b. Whole-disk GPT moved to new HBA.
        let id_whole = DataDiskIdentity {
            dev_len_bytes: DISK_LEN,
            part_uuid: None,
            gpt_disk_guid: Some("44444444-4444-4444-8444-444444444444".into()),
            hw_ids: vec!["ata-WHOLE_OLD".into()],
            fs_sig: Some(xfs("55555555-5555-5555-5555-555555555555")),
            file_hint: None,
        };
        let m_whole = data_member(2, "d1", id_whole);
        let mut c_whole = cand("/dev/sdc", (8, 32));
        c_whole.gpt_disk_guid = Some("44444444-4444-4444-8444-444444444444".into());
        c_whole.hw_ids = vec!["scsi-HBA2_NEW".into()];
        c_whole.fs_sig = Some(xfs("55555555-5555-5555-5555-555555555555"));

        let res = bind_members(
            "tank",
            &[m_part, m_whole],
            &[c_part, c_whole],
            BindPolicy::default(),
        );
        assert!(res.is_ok(), "unexpected errors: {:?}", res.errors);
        assert_eq!(res.bindings.len(), 2);
        assert_eq!(res.bindings[0].tier, BindTier::Tier3HbaSwap);
        assert_eq!(
            res.bindings[0].refresh_hw_ids,
            Some(vec!["scsi-USB-part1".into(), "usb-BRIDGE-part1".into()])
        );
        assert!(res.bindings[0].apply_refresh(&mut id_part));
        assert_eq!(
            id_part.hw_ids,
            vec!["scsi-USB-part1".to_string(), "usb-BRIDGE-part1".to_string()]
        );

        assert_eq!(res.bindings[1].tier, BindTier::Tier3HbaSwap);
        assert_eq!(
            res.bindings[1].refresh_hw_ids,
            Some(vec!["scsi-HBA2_NEW".into()])
        );
    }

    #[test]
    fn tier4_dd_clone_guard_refuses_unless_allow_cloned_disk() {
        // 4a. Unpartitioned raw disk dd'd onto another drive (no part_uuid).
        let id = DataDiskIdentity {
            dev_len_bytes: DISK_LEN,
            part_uuid: None,
            gpt_disk_guid: None,
            hw_ids: vec!["ata-ORIG".into()],
            fs_sig: Some(xfs("cccccccc-cccc-cccc-cccc-cccccccccccc")),
            file_hint: None,
        };
        let m = data_member(1, "d0", id);

        let mut clone_cand = cand("/dev/sdb", (8, 16));
        clone_cand.hw_ids = vec!["usb-CLONE".into()];
        clone_cand.fs_sig = Some(xfs("cccccccc-cccc-cccc-cccc-cccccccccccc"));

        let refused = bind_members(
            "tank",
            std::slice::from_ref(&m),
            std::slice::from_ref(&clone_cand),
            BindPolicy::default(),
        );
        assert!(!refused.is_ok());
        assert!(matches!(refused.errors[0], BindError::ClonedDisk { .. }));
        assert!(
            refused.errors[0]
                .to_string()
                .contains("--allow-cloned-disk")
        );

        let allowed = bind_members(
            "tank",
            std::slice::from_ref(&m),
            std::slice::from_ref(&clone_cand),
            BindPolicy {
                allow_cloned_disk: true,
                ..Default::default()
            },
        );
        assert!(allowed.is_ok());
        assert_eq!(allowed.bindings[0].tier, BindTier::Tier4AllowedClone);
        assert_eq!(
            allowed.bindings[0].refresh_hw_ids,
            Some(vec!["usb-CLONE".into()])
        );

        // 4b. Partition dd'd into a newly created partition (different part_uuid).
        let id_part = DataDiskIdentity {
            dev_len_bytes: DISK_LEN,
            part_uuid: Some("11111111-1111-4111-8111-111111111111".into()),
            gpt_disk_guid: None,
            hw_ids: vec!["ata-ORIG-part1".into()],
            fs_sig: Some(xfs("cccccccc-cccc-cccc-cccc-cccccccccccc")),
            file_hint: None,
        };
        let m_part = data_member(2, "d1", id_part);
        let mut clone_part = cand("/dev/sdc1", (8, 33));
        clone_part.parent_dev_num = Some((8, 32));
        clone_part.part_uuid = Some("99999999-9999-4999-8999-999999999999".into());
        clone_part.hw_ids = vec!["ata-CLONE-part1".into()];
        clone_part.fs_sig = Some(xfs("cccccccc-cccc-cccc-cccc-cccccccccccc"));

        let refused_part = bind_members(
            "tank",
            std::slice::from_ref(&m_part),
            std::slice::from_ref(&clone_part),
            BindPolicy::default(),
        );
        assert!(matches!(
            refused_part.errors[0],
            BindError::ClonedDisk { .. }
        ));
        let allowed_part = bind_members(
            "tank",
            &[m_part],
            &[clone_part],
            BindPolicy {
                allow_cloned_disk: true,
                ..Default::default()
            },
        );
        assert!(allowed_part.is_ok());
        assert_eq!(
            allowed_part.bindings[0].refresh_part_uuid,
            Some(Some("99999999-9999-4999-8999-999999999999".into()))
        );
    }

    #[test]
    fn tier5_raw_blank_disk_moved_across_hba_refuses_with_rebind_diagnostic() {
        let m0 = data_member(
            1,
            "d0",
            DataDiskIdentity {
                dev_len_bytes: DISK_LEN,
                part_uuid: None,
                gpt_disk_guid: None,
                hw_ids: vec!["ata-RAW0".into()],
                fs_sig: None,
                file_hint: None,
            },
        );
        let m1 = data_member(
            2,
            "d1",
            DataDiskIdentity {
                dev_len_bytes: DISK_LEN,
                part_uuid: None,
                gpt_disk_guid: None,
                hw_ids: vec!["ata-RAW1".into()],
                fs_sig: None,
                file_hint: None,
            },
        );

        let mut c0 = cand("/dev/sda", (8, 0));
        c0.hw_ids = vec!["usb-BAY0".into()];
        let mut c1 = cand("/dev/sdb", (8, 16));
        c1.hw_ids = vec!["usb-BAY1".into()];

        let res = bind_members("tank", &[m0, m1], &[c0, c1], BindPolicy::default());
        assert!(!res.is_ok());
        assert!(res.bindings.is_empty());
        assert_eq!(res.errors.len(), 2);
        for err in &res.errors {
            assert!(matches!(err, BindError::RawBlankDiskMoved { .. }));
            let msg = err.to_string();
            assert!(
                msg.contains("ferraid disk rebind tank --map"),
                "expected rebind diagnostic, got: {msg}"
            );
        }
    }

    #[test]
    fn tier5_does_not_fire_when_disk_is_genuinely_absent() {
        let m0 = data_member(
            1,
            "d0",
            DataDiskIdentity {
                dev_len_bytes: DISK_LEN,
                part_uuid: None,
                gpt_disk_guid: None,
                hw_ids: vec!["ata-RAW0".into()],
                fs_sig: None,
                file_hint: None,
            },
        );
        let m1 = data_member(
            2,
            "d1",
            DataDiskIdentity {
                dev_len_bytes: DISK_LEN,
                part_uuid: None,
                gpt_disk_guid: None,
                hw_ids: vec!["ata-RAW1".into()],
                fs_sig: None,
                file_hint: None,
            },
        );
        // Only d0 is plugged in; d1 is genuinely absent.
        let mut c0 = cand("/dev/sda", (8, 0));
        c0.hw_ids = vec!["ata-RAW0".into()];

        let res = bind_members("tank", &[m0, m1], &[c0], BindPolicy::default());
        assert!(res.is_ok(), "unexpected errors: {:?}", res.errors);
        assert_eq!(res.bindings.len(), 1);
        assert_eq!(res.bindings[0].member_name, "d0");
        assert_eq!(res.missing, vec![(guid(2), "d1".to_string())]);
    }

    #[test]
    fn ambiguity_hard_error_when_original_and_dd_clone_both_plugged_in() {
        let m = data_member(
            1,
            "d0",
            DataDiskIdentity {
                dev_len_bytes: DISK_LEN,
                part_uuid: Some("11111111-1111-4111-8111-111111111111".into()),
                gpt_disk_guid: None,
                hw_ids: vec!["ata-ORIG-part1".into()],
                fs_sig: Some(xfs("dddddddd-dddd-dddd-dddd-dddddddddddd")),
                file_hint: None,
            },
        );

        let mut orig = cand("/dev/sda1", (8, 1));
        orig.parent_dev_num = Some((8, 0));
        orig.part_uuid = Some("11111111-1111-4111-8111-111111111111".into());
        orig.hw_ids = vec!["ata-ORIG-part1".into()];
        orig.fs_sig = Some(xfs("dddddddd-dddd-dddd-dddd-dddddddddddd"));

        let mut clone = cand("/dev/sdb1", (8, 17));
        clone.parent_dev_num = Some((8, 16));
        clone.part_uuid = Some("11111111-1111-4111-8111-111111111111".into());
        clone.hw_ids = vec!["usb-CLONE-part1".into()];
        clone.fs_sig = Some(xfs("dddddddd-dddd-dddd-dddd-dddddddddddd"));

        // Even with every policy override enabled, >= 2 matching candidates is
        // an unconditional hard error listing both conflicting devices.
        let res = bind_members(
            "tank",
            &[m],
            &[orig, clone],
            BindPolicy {
                allow_grown: true,
                accept_fs_change: true,
                allow_cloned_disk: true,
            },
        );
        assert!(!res.is_ok());
        assert!(res.bindings.is_empty());
        assert!(matches!(
            &res.errors[0],
            BindError::AmbiguousMember { candidates, .. } if candidates.len() == 2
        ));
        let msg = res.errors[0].to_string();
        assert!(msg.contains("/dev/sda1") && msg.contains("8:1"));
        assert!(msg.contains("/dev/sdb1") && msg.contains("8:17"));
        assert!(msg.contains("ata-ORIG-part1") && msg.contains("usb-CLONE-part1"));
    }

    #[test]
    fn duplicate_candidate_matching_multiple_members_is_hard_error() {
        let m0 = data_member(
            1,
            "d0",
            DataDiskIdentity {
                dev_len_bytes: DISK_LEN,
                part_uuid: None,
                gpt_disk_guid: None,
                hw_ids: vec!["ata-D0".into()],
                fs_sig: Some(xfs("11111111-1111-1111-1111-111111111111")),
                file_hint: None,
            },
        );
        let m1 = data_member(
            2,
            "d1",
            DataDiskIdentity {
                dev_len_bytes: DISK_LEN,
                part_uuid: None,
                gpt_disk_guid: None,
                hw_ids: vec!["ata-D1".into()],
                fs_sig: Some(xfs("22222222-2222-2222-2222-222222222222")),
                file_hint: None,
            },
        );

        // Candidate carries d0's hw_ids AND d1's fs_sig (e.g. d1 dd'd onto d0).
        let mut collided = cand("/dev/sda", (8, 0));
        collided.hw_ids = vec!["ata-D0".into()];
        collided.fs_sig = Some(xfs("22222222-2222-2222-2222-222222222222"));

        let res = bind_members("tank", &[m0, m1], &[collided], BindPolicy::default());
        assert!(!res.is_ok());
        assert!(res.bindings.is_empty());
        assert!(matches!(
            &res.errors[0],
            BindError::DuplicateCandidate { members, .. } if members.len() == 2
        ));
        let msg = res.errors[0].to_string();
        assert!(msg.contains("d0") && msg.contains("d1") && msg.contains("/dev/sda"));
    }

    #[test]
    fn parent_child_exclusion_enforces_both_directions() {
        // Disk A (8, 0) is claimed whole -> child (8, 1) must be excluded.
        let sda = cand("/dev/sda", (8, 0));
        let mut sda1 = cand("/dev/sda1", (8, 1));
        sda1.parent_dev_num = Some((8, 0));

        // Disk B (8, 16) has claimed partitions (8, 17) & (8, 18) -> whole
        // disk (8, 16) must be excluded, while partitions remain.
        let sdb = cand("/dev/sdb", (8, 16));
        let mut sdb1 = cand("/dev/sdb1", (8, 17));
        sdb1.parent_dev_num = Some((8, 16));
        let mut sdb2 = cand("/dev/sdb2", (8, 18));
        sdb2.parent_dev_num = Some((8, 16));

        // Unrelated disk C (8, 32) and its partition (8, 33) stay untouched.
        let sdc = cand("/dev/sdc", (8, 32));
        let mut sdc1 = cand("/dev/sdc1", (8, 33));
        sdc1.parent_dev_num = Some((8, 32));

        let all = vec![sda, sda1, sdb, sdb1, sdb2, sdc, sdc1];
        let claimed: BTreeSet<(u32, u32)> = [(8, 0), (8, 17), (8, 18)].into_iter().collect();
        let (claimed_whole, claimed_part_parents) = collect_claimed_sets(&all, &claimed);
        assert_eq!(claimed_whole, [(8, 0)].into_iter().collect());
        assert_eq!(claimed_part_parents, [(8, 16)].into_iter().collect());

        let filtered = exclude_parent_child_conflicts(&all, &claimed_whole, &claimed_part_parents);
        let paths: Vec<&str> = filtered.iter().map(|c| c.path.to_str().unwrap()).collect();
        assert_eq!(
            paths,
            vec![
                "/dev/sda",
                "/dev/sdb1",
                "/dev/sdb2",
                "/dev/sdc",
                "/dev/sdc1"
            ]
        );
    }

    #[test]
    fn pair_parity_meta_partition_matches_sibling_and_rejects_mismatches() {
        let p1_uuid = "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa";
        let member = MemberMeta {
            guid: guid(10),
            name: "p0".into(),
            role: MemberRole::Parity,
            state: MemberState::Ok,
            usable_bytes: DISK_LEN,
            io_offset: 0,
            slot: None,
            parity_epoch: 0,
            tail_geom: None,
            identity: Some(DataDiskIdentity {
                dev_len_bytes: DISK_LEN,
                part_uuid: Some(p1_uuid.into()),
                gpt_disk_guid: None,
                hw_ids: vec!["ata-P0-part1".into()],
                fs_sig: None,
                file_hint: None,
            }),
        };

        let mut p1 = cand("/dev/sda1", (8, 1));
        p1.parent_dev_num = Some((8, 0));
        p1.part_uuid = Some(p1_uuid.to_uppercase()); // case-insensitive check
        p1.gpt_type_guid = Some(FERRAID_PARITY_TYPE_GUID.to_uppercase());

        let mut p2 = cand("/dev/sda2", (8, 2));
        p2.dev_len_bytes = 16 << 20;
        p2.parent_dev_num = Some((8, 0));
        p2.gpt_type_guid = Some(FERRAID_META_TYPE_GUID.to_lowercase());

        // Another parity disk on a different parent (8, 16) must not interfere.
        let mut other_p1 = cand("/dev/sdb1", (8, 17));
        other_p1.parent_dev_num = Some((8, 16));
        other_p1.gpt_type_guid = Some(FERRAID_PARITY_TYPE_GUID.into());

        // Happy path.
        let cands = vec![other_p1.clone(), p2.clone(), p1.clone()];
        let paired = pair_parity_meta_partition(&cands, &p2, &member).unwrap();
        assert_eq!(paired.path, PathBuf::from("/dev/sda1"));

        // Missing sibling on parent.
        let err =
            pair_parity_meta_partition(&[other_p1.clone(), p2.clone()], &p2, &member).unwrap_err();
        assert!(matches!(err, ParityPairError::MissingParityPayload { .. }));

        // Ambiguous: two FERRAID_PARITY_TYPE_GUID partitions on same parent.
        let mut p1_dup = p1.clone();
        p1_dup.path = PathBuf::from("/dev/sda3");
        p1_dup.dev_num = (8, 3);
        let err = pair_parity_meta_partition(&[p1.clone(), p1_dup, p2.clone()], &p2, &member)
            .unwrap_err();
        assert!(matches!(
            err,
            ParityPairError::AmbiguousParityPayload { .. }
        ));

        // PARTUUID mismatch.
        let mut p1_wrong_uuid = p1.clone();
        p1_wrong_uuid.part_uuid = Some("bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbbbbb".into());
        let err =
            pair_parity_meta_partition(&[p1_wrong_uuid, p2.clone()], &p2, &member).unwrap_err();
        assert!(matches!(err, ParityPairError::PartUuidMismatch { .. }));

        // Undersized Partition 1.
        let mut p1_small = p1.clone();
        p1_small.dev_len_bytes = DISK_LEN - 4096;
        let err = pair_parity_meta_partition(&[p1_small, p2.clone()], &p2, &member).unwrap_err();
        assert!(matches!(err, ParityPairError::PayloadTooSmall { .. }));

        // Wrong GPT type GUID on meta_cand.
        let mut not_meta = p2.clone();
        not_meta.gpt_type_guid = Some(FERRAID_PARITY_TYPE_GUID.into());
        let err =
            pair_parity_meta_partition(&[p1, not_meta.clone()], &not_meta, &member).unwrap_err();
        assert!(matches!(err, ParityPairError::InvalidMetaPartition { .. }));
    }

    #[test]
    fn tier3_and_tier4_refuse_when_old_hw_ids_device_still_present() {
        let m_part = data_member(
            1,
            "d0",
            DataDiskIdentity {
                dev_len_bytes: DISK_LEN,
                part_uuid: Some("11111111-1111-4111-8111-111111111111".into()),
                gpt_disk_guid: None,
                hw_ids: vec!["ata-OLD-part1".into()],
                fs_sig: None,
                file_hint: None,
            },
        );
        let mut moved = cand("/dev/sdb1", (8, 17));
        moved.parent_dev_num = Some((8, 16));
        moved.part_uuid = Some("11111111-1111-4111-8111-111111111111".into());
        moved.hw_ids = vec!["usb-NEW-part1".into()];

        // Original hardware ID still present on a resized/wiped device.
        let mut old_still_there = cand("/dev/sda1", (8, 1));
        old_still_there.parent_dev_num = Some((8, 0));
        old_still_there.dev_len_bytes = DISK_LEN / 2;
        old_still_there.hw_ids = vec!["ata-OLD-part1".into()];

        let res = bind_members(
            "tank",
            &[m_part],
            &[moved, old_still_there],
            BindPolicy::default(),
        );
        assert!(!res.is_ok());
        assert!(matches!(
            &res.errors[0],
            BindError::AmbiguousMember { candidates, .. } if candidates.len() == 2
        ));

        // Same guard for Tier 4 even with allow_cloned_disk = true.
        let m_raw = data_member(
            2,
            "d1",
            DataDiskIdentity {
                dev_len_bytes: DISK_LEN,
                part_uuid: None,
                gpt_disk_guid: None,
                hw_ids: vec!["ata-ORIG".into()],
                fs_sig: Some(xfs("eeeeeeee-eeee-eeee-eeee-eeeeeeeeeeee")),
                file_hint: None,
            },
        );
        let mut cloned = cand("/dev/sdc", (8, 32));
        cloned.hw_ids = vec!["usb-CLONE".into()];
        cloned.fs_sig = Some(xfs("eeeeeeee-eeee-eeee-eeee-eeeeeeeeeeee"));

        let mut old_raw = cand("/dev/sdd", (8, 48));
        old_raw.dev_len_bytes = DISK_LEN / 2;
        old_raw.hw_ids = vec!["ata-ORIG".into()];

        let res4 = bind_members(
            "tank",
            &[m_raw],
            &[cloned, old_raw],
            BindPolicy {
                allow_cloned_disk: true,
                ..Default::default()
            },
        );
        assert!(!res4.is_ok());
        assert!(matches!(
            &res4.errors[0],
            BindError::AmbiguousMember { candidates, .. } if candidates.len() == 2
        ));
    }

    #[test]
    fn tier2_raw_mkfs_and_tier3_hba_swap_with_mkfs() {
        // Tier 2 on an unpartitioned raw disk matched solely by hw_ids.
        let m_raw = data_member(
            1,
            "d0",
            DataDiskIdentity {
                dev_len_bytes: DISK_LEN,
                part_uuid: None,
                gpt_disk_guid: None,
                hw_ids: vec!["ata-RAW0".into()],
                fs_sig: None,
                file_hint: None,
            },
        );
        let mut c_raw = cand("/dev/sda", (8, 0));
        c_raw.hw_ids = vec!["ata-RAW0".into()];
        c_raw.fs_sig = Some(xfs("12121212-1212-1212-1212-121212121212"));

        // Combined HBA swap + post-create mkfs on a GPT partition.
        let m_part = data_member(
            2,
            "d1",
            DataDiskIdentity {
                dev_len_bytes: DISK_LEN,
                part_uuid: Some("77777777-7777-4777-8777-777777777777".into()),
                gpt_disk_guid: None,
                hw_ids: vec!["ata-OLD-part1".into()],
                fs_sig: None,
                file_hint: None,
            },
        );
        let mut c_part = cand("/dev/sdb1", (8, 17));
        c_part.parent_dev_num = Some((8, 16));
        c_part.part_uuid = Some("77777777-7777-4777-8777-777777777777".into());
        c_part.hw_ids = vec!["usb-NEW-part1".into()];
        c_part.fs_sig = Some(ext4("34343434-3434-3434-3434-343434343434"));

        let res = bind_members(
            "tank",
            &[m_raw, m_part],
            &[c_raw, c_part],
            BindPolicy::default(),
        );
        assert!(res.is_ok(), "unexpected errors: {:?}", res.errors);
        assert_eq!(res.bindings[0].tier, BindTier::Tier2PostCreateMkfs);
        assert_eq!(
            res.bindings[0].refresh_fs_sig,
            Some(xfs("12121212-1212-1212-1212-121212121212"))
        );
        assert_eq!(res.bindings[1].tier, BindTier::Tier3HbaSwap);
        assert_eq!(
            res.bindings[1].refresh_hw_ids,
            Some(vec!["usb-NEW-part1".into()])
        );
        assert_eq!(
            res.bindings[1].refresh_fs_sig,
            Some(ext4("34343434-3434-3434-3434-343434343434"))
        );
    }

    #[test]
    fn hw_match_with_changed_part_uuid_and_legacy_anchor_bind() {
        let m_repart = data_member(
            1,
            "d0",
            DataDiskIdentity {
                dev_len_bytes: DISK_LEN,
                part_uuid: Some("11111111-1111-4111-8111-111111111111".into()),
                gpt_disk_guid: None,
                hw_ids: vec!["ata-D0-part1".into()],
                fs_sig: None,
                file_hint: None,
            },
        );
        let mut c_repart = cand("/dev/sda1", (8, 1));
        c_repart.parent_dev_num = Some((8, 0));
        c_repart.part_uuid = Some("22222222-2222-4222-8222-222222222222".into());
        c_repart.hw_ids = vec!["ata-D0-part1".into()];

        let res = bind_members("tank", &[m_repart], &[c_repart], BindPolicy::default());
        assert!(matches!(
            res.errors[0],
            BindError::PartitionIdentityChanged { .. }
        ));

        // Member without identity (`identity: None`) binds by dedicated Anchor::disk_guid.
        let m_anc = MemberMeta {
            guid: guid(9),
            name: "anc_d0".into(),
            role: MemberRole::Data,
            state: MemberState::Ok,
            usable_bytes: DISK_LEN,
            io_offset: 0,
            slot: None,
            parity_epoch: 0,
            tail_geom: None,
            identity: None,
        };
        let mut c_anc = cand("/dev/sde2", (8, 66));
        c_anc.anchor = Some(Anchor::v2_dedicated(
            guid(0xAA),
            guid(9),
            MemberRole::Data,
            16 << 20,
            256 << 10,
        ));

        let res_anc = bind_members("tank", &[m_anc], &[c_anc], BindPolicy::default());
        assert!(res_anc.is_ok());
        assert_eq!(res_anc.bindings[0].tier, BindTier::Anchor);
    }

    #[test]
    fn n1_p1_parity_ignores_fs_sig_and_never_steals_data_identity() {
        let shared_xfs = xfs("6c9990e1-1234-4567-89ab-cdef01234567");
        let d0_part_uuid = "11111111-1111-4111-8111-111111111111";
        let p0_part_uuid = "22222222-2222-4222-8222-222222222222";

        let d0_blank = data_member(
            1,
            "d0",
            DataDiskIdentity {
                dev_len_bytes: DISK_LEN,
                part_uuid: Some(d0_part_uuid.into()),
                gpt_disk_guid: None,
                hw_ids: vec!["ata-D0-part1".into()],
                fs_sig: None,
                file_hint: None,
            },
        );
        let p0_blank = MemberMeta {
            guid: guid(2),
            name: "p0".into(),
            role: MemberRole::Parity,
            state: MemberState::Ok,
            usable_bytes: DISK_LEN,
            io_offset: 0,
            slot: None,
            parity_epoch: 0,
            tail_geom: None,
            identity: Some(DataDiskIdentity {
                dev_len_bytes: DISK_LEN,
                part_uuid: Some(p0_part_uuid.into()),
                gpt_disk_guid: None,
                hw_ids: vec!["ata-P0-part1".into()],
                fs_sig: None,
                file_hint: None,
            }),
        };

        let mut c_d0 = cand("/dev/loop0p1", (7, 1));
        c_d0.parent_dev_num = Some((7, 0));
        c_d0.part_uuid = Some(d0_part_uuid.into());
        c_d0.hw_ids = vec!["ata-D0-part1".into()];
        c_d0.fs_sig = Some(shared_xfs.clone());

        // In N=1, P=1, p0 holds XOR(d0) -> literal copy of d0's XFS superblock.
        let mut c_p0_external = cand("/dev/loop1p1", (7, 9));
        c_p0_external.parent_dev_num = Some((7, 8));
        c_p0_external.part_uuid = Some(p0_part_uuid.into());
        c_p0_external.hw_ids = vec!["ata-P0-part1".into()];
        c_p0_external.fs_sig = Some(shared_xfs.clone());

        // 1. Post-mkfs Boot #2: d0 refreshes fs_sig, p0 MUST NOT refresh fs_sig.
        let res_boot2 = bind_members(
            "fencepool",
            &[d0_blank.clone(), p0_blank.clone()],
            &[c_d0.clone(), c_p0_external.clone()],
            BindPolicy::default(),
        );
        assert!(
            res_boot2.is_ok(),
            "unexpected errors: {:?}",
            res_boot2.errors
        );
        let b_d0 = res_boot2.binding_for(d0_blank.guid).expect("d0 bound");
        let b_p0 = res_boot2.binding_for(p0_blank.guid).expect("p0 bound");
        assert_eq!(b_d0.tier, BindTier::Tier2PostCreateMkfs);
        assert_eq!(b_d0.refresh_fs_sig, Some(shared_xfs.clone()));
        assert_eq!(b_p0.tier, BindTier::Tier1Strong);
        assert_eq!(
            b_p0.refresh_fs_sig, None,
            "parity member must never record or refresh fs_sig"
        );

        // 2. Degraded boot with p0 ABSENT (even if a legacy config had polluted
        //    p0.identity.fs_sig with d0's XFS signature!): p0 must stay missing
        //    and NEVER steal d0's candidate or trigger DuplicateCandidate.
        let mut d0_with_fs = d0_blank;
        d0_with_fs.identity.as_mut().unwrap().fs_sig = Some(shared_xfs.clone());
        let mut p0_polluted = p0_blank.clone();
        p0_polluted.identity.as_mut().unwrap().fs_sig = Some(shared_xfs.clone());

        let res_p0_absent = bind_members(
            "fencepool",
            &[d0_with_fs.clone(), p0_polluted.clone()],
            &[c_d0.clone()],
            BindPolicy::default(),
        );
        assert!(
            res_p0_absent.is_ok(),
            "absent p0 must not collide with d0 on fs_sig: {:?}",
            res_p0_absent.errors
        );
        assert_eq!(res_p0_absent.bindings.len(), 1);
        assert_eq!(res_p0_absent.bindings[0].member_guid, d0_with_fs.guid);
        assert_eq!(res_p0_absent.missing, vec![(p0_polluted.guid, "p0".into())]);

        // 3. Healthy Boot #3 (replug p0 after d0.identity.fs_sig is persisted):
        //    both External (no Ferraid GPT type GUID) and Gpt (Data-only
        //    bind with FERRAID_PARITY_TYPE_GUID on p0_p1) must bind cleanly.
        let res_external_replug = bind_members(
            "fencepool",
            &[d0_with_fs.clone(), p0_blank.clone()],
            &[c_d0.clone(), c_p0_external.clone()],
            BindPolicy::default(),
        );
        assert!(
            res_external_replug.is_ok(),
            "External N=1 P=1 replug must not fail with AmbiguousMember/DuplicateCandidate: {:?}",
            res_external_replug.errors
        );
        assert_eq!(
            res_external_replug
                .binding_for(d0_with_fs.guid)
                .unwrap()
                .candidate
                .path,
            c_d0.path
        );
        assert_eq!(
            res_external_replug
                .binding_for(p0_blank.guid)
                .unwrap()
                .candidate
                .path,
            c_p0_external.path
        );

        let mut c_p0_gpt = c_p0_external.clone();
        c_p0_gpt.gpt_type_guid = Some(FERRAID_PARITY_TYPE_GUID.to_ascii_lowercase());
        let res_pm_replug = bind_members(
            "fencepool",
            std::slice::from_ref(&d0_with_fs),
            &[c_d0, c_p0_gpt.clone()],
            BindPolicy::default(),
        );
        assert!(
            res_pm_replug.is_ok(),
            "Gpt Data-only bind must ignore FERRAID_PARITY_TYPE_GUID candidate: {:?}",
            res_pm_replug.errors
        );
        assert_eq!(res_pm_replug.bindings.len(), 1);
        assert_eq!(res_pm_replug.bindings[0].member_guid, d0_with_fs.guid);

        // 4. Degraded boot with d0 ABSENT and p0 PRESENT: d0 must stay missing
        //    and never bind p0 as a Tier4ClonedDisk (both External and Gpt).
        let res_d0_absent_external = bind_members(
            "fencepool",
            &[d0_with_fs.clone(), p0_blank],
            &[c_p0_external],
            BindPolicy::default(),
        );
        assert!(
            res_d0_absent_external.is_ok(),
            "External degraded boot with d0 absent failed: {:?}",
            res_d0_absent_external.errors
        );
        assert_eq!(
            res_d0_absent_external.missing,
            vec![(d0_with_fs.guid, "d0".into())]
        );

        let res_d0_absent_gpt = bind_members(
            "fencepool",
            std::slice::from_ref(&d0_with_fs),
            &[c_p0_gpt],
            BindPolicy::default(),
        );
        assert!(
            res_d0_absent_gpt.is_ok(),
            "Gpt degraded boot with d0 absent failed: {:?}",
            res_d0_absent_gpt.errors
        );
        assert_eq!(
            res_d0_absent_gpt.missing,
            vec![(d0_with_fs.guid, "d0".into())]
        );
    }
}
