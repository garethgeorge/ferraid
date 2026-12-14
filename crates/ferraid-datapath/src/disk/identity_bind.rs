//! Pure, deterministic stable-ID `DataDiskIdentity` binding engine and
//! symmetric GPT Partition 2 <-> Partition 1 pairing.
//!
//! Zero filesystem or kernel IO lives in this module: discovery gathers
//! read-only [`CandidateDevice`] snapshots and passes them here so every
//! matching rule, size/ambiguity gate, parent/child exclusion rule, and
//! `MetadataMode::Gpt` Partition 2 <-> Partition 1 pairing can be unit-tested
//! deterministically.
//!
//! # Matching Rules (`MetadataMode::External`)
//!
//! For each member carrying a [`DataDiskIdentity`], candidates are matched by
//! strict stable-ID precedence (zero filesystem superblock probing):
//!
//! 1. **`part_uuid`** (`Some`): case-insensitive GPT `UniquePartitionGUID`
//!    match (survives HBA swaps and `mkfs` seamlessly). A candidate matching
//!    `hw_ids` while carrying a contradicting or missing `part_uuid` is refused
//!    with [`BindError::PartitionIdentityChanged`].
//! 2. **`gpt_disk_guid`** (`Some`, when `part_uuid` is `None`): case-insensitive
//!    whole-disk (`parent_dev_num.is_none()`) GPT `DiskGUID` match (with the
//!    same `PartitionIdentityChanged` guard on `hw_ids` mismatch).
//! 3. **`hw_ids`** (non-empty, when both GPT IDs are `None`): non-empty
//!    intersection against `/dev/disk/by-id/*` basenames (legacy MBR / raw
//!    whole disks).
//! 4. **`file_hint`** (`Some`, when no GPT or hardware IDs were recorded):
//!    exact path match (dev/test image files).
//!
//! Three hard safety gates always apply:
//! - **Byte-size gate:** shrunk devices (`< required_end` or `< id.dev_len_bytes`)
//!   are unconditionally fatal; grown devices require [`BindPolicy::allow_grown`].
//! - **1-to-1 bijection:** `>= 2` candidates matching one member produce
//!   [`BindError::AmbiguousMember`]; `1` candidate matching `>= 2` members
//!   produces [`BindError::DuplicateCandidate`].
//! - **Parent/child exclusion:** [`exclude_parent_child_conflicts`] +
//!   [`collect_claimed_sets`].
//!
//! Unmatched members (e.g. a raw whole disk moved across a USB bridge changing
//! `hw_ids`, or a `dd` clone with a new `part_uuid`) land in [`BindResult::missing`]
//! so the operator explicitly rebinds via `ferraid disk rebind`.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::path::{Path, PathBuf};

use ferraid_core::meta::{ArrayMeta, DataDiskIdentity, Guid, MemberMeta, MemberRole};
use ferraid_core::meta_region::{Anchor, FERRAID_META_TYPE_GUID, FERRAID_PARITY_TYPE_GUID};

/// Canonical Linux block `(major, minor)` (or deterministic regular-file)
/// device number pair.
pub type DevNum = (u32, u32);

/// One deduplicated block device (whole disk, partition, or regular test file)
/// collected read-only during discovery for identity binding.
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
    /// Probed ferraid anchor (v2 dedicated Partition 2), if present.
    pub anchor: Option<Anchor>,
}

/// Operator policy overrides for identity binding. Defaults to strict mode.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct BindPolicy {
    /// Permit `c.dev_len_bytes > id.dev_len_bytes` (e.g. expanded LUN or
    /// partition). Shrunk devices are always refused.
    pub allow_grown: bool,
}

/// How a member was matched to a [`CandidateDevice`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BindTier {
    /// Member matched via on-disk dedicated Partition 2 `Anchor::disk_guid`.
    Anchor,
    /// Member matched via strict stable-ID (`part_uuid`, whole-disk
    /// `gpt_disk_guid`, `hw_ids`, or `file_hint`).
    StableId,
}

/// A successfully bound member together with any grown-device byte length that
/// the caller should commit back into `ArrayMeta`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MemberBinding {
    pub member_guid: Guid,
    pub member_name: String,
    pub candidate: CandidateDevice,
    pub tier: BindTier,
    /// New `dev_len_bytes` when a grown device bound under
    /// [`BindPolicy::allow_grown`].
    pub refresh_dev_len_bytes: Option<u64>,
}

impl MemberBinding {
    /// True if `dev_len_bytes` grew under `--allow-grown-disk` and should be
    /// persisted via a config commit.
    pub fn needs_identity_commit(&self) -> bool {
        self.refresh_dev_len_bytes.is_some()
    }

    /// Apply any pending grown `dev_len_bytes` refresh onto `id`.
    /// Returns `true` if `id` was modified.
    pub fn apply_refresh(&self, id: &mut DataDiskIdentity) -> bool {
        if let Some(len) = self.refresh_dev_len_bytes
            && id.dev_len_bytes != len
        {
            id.dev_len_bytes = len;
            return true;
        }
        false
    }
}

/// Structured refusal from the `DataDiskIdentity` binder.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BindError {
    /// Byte-size gate rejected a candidate that matched this member's stable ID.
    SizeMismatch {
        member_guid: Guid,
        member_name: String,
        expected_dev_len: u64,
        required_end: u64,
        candidate: CandidateDevice,
    },
    /// Ambiguity hard error: `>= 2` present devices match the same member
    /// (e.g. original + whole-disk `dd` clone with identical `part_uuid`).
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
    /// Candidate matched `hw_ids`, but its GPT `part_uuid` or `gpt_disk_guid`
    /// contradicted the recorded identity (disk repartitioned out of band).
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

/// Format a candidate's identifying tuple for operator diagnostics:
/// `(path, major:minor, len, hw_ids, part_uuid, gpt_disk_guid)`.
pub fn format_candidate(c: &CandidateDevice) -> String {
    let part = c.part_uuid.as_deref().unwrap_or("none");
    let gpt = c.gpt_disk_guid.as_deref().unwrap_or("none");
    format!(
        "(path={}, dev={}:{}, len={}, hw_ids={:?}, part_uuid={}, gpt_disk_guid={})",
        c.path.display(),
        c.dev_num.0,
        c.dev_num.1,
        c.dev_len_bytes,
        c.hw_ids,
        part,
        gpt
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
    /// absent or moved disks — handled by degraded-boot policy or `disk rebind`).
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

    /// True if any binding requires committing a grown `dev_len_bytes` update
    /// into `ArrayMeta`.
    pub fn any_refresh_needed(&self) -> bool {
        self.bindings
            .iter()
            .any(MemberBinding::needs_identity_commit)
    }
}

/// Structured error returned by [`pair_member_meta_partition`] /
/// [`pair_parity_meta_partition`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ParityPairError {
    /// `meta_cand` is not a `FERRAID_META_TYPE_GUID` partition or lacks a
    /// parent device `(major, minor)`.
    InvalidMetaPartition { path: PathBuf, reason: String },
    /// No sibling payload partition exists on the same parent whole disk.
    MissingParityPayload {
        member_guid: Guid,
        member_name: String,
        meta_path: PathBuf,
        parent_dev_num: (u32, u32),
    },
    /// Multiple sibling payload partitions exist on the same parent whole disk.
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

fn hw_ids_intersect(a: &[String], b: &[String]) -> bool {
    !a.is_empty() && !b.is_empty() && a.iter().any(|x| b.iter().any(|y| x == y))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MatchKind {
    Anchor,
    StableId { grown: bool },
    PartitionIdentityChanged,
}

#[derive(Debug, Clone, Copy)]
struct SizeReject {
    expected_dev_len: u64,
    required_end: u64,
}

enum PairEval {
    NoMatch,
    SizeRejected(SizeReject),
    Matched(MatchKind),
}

fn evaluate_pair(member: &MemberMeta, cand: &CandidateDevice, policy: BindPolicy) -> PairEval {
    // A `MemberRole::Data` member can never bind to a Ferraid-typed parity
    // payload or dedicated metadata partition.
    if member.role == MemberRole::Data
        && cand.gpt_type_guid.as_deref().is_some_and(|g| {
            guid_eq(g, FERRAID_PARITY_TYPE_GUID) || guid_eq(g, FERRAID_META_TYPE_GUID)
        })
    {
        return PairEval::NoMatch;
    }

    let Some(id) = member.identity.as_ref() else {
        // Anchored member without `DataDiskIdentity`: match by Partition 2 anchor disk_guid.
        if cand.anchor.is_some_and(|a| a.disk_guid == member.guid) {
            return PairEval::Matched(MatchKind::Anchor);
        }
        return PairEval::NoMatch;
    };

    let hw_match = hw_ids_intersect(&id.hw_ids, &cand.hw_ids);

    // Strict stable-ID precedence:
    // 1. `part_uuid` (GPT partition)
    // 2. `gpt_disk_guid` (whole-disk GPT, parent_dev_num.is_none())
    // 3. `hw_ids` (legacy MBR / raw whole disk)
    // 4. `file_hint` (dev/test regular file)
    let (stable_match, part_id_changed) = if let Some(expected_pu) = id.part_uuid.as_deref() {
        if opt_guid_eq(Some(expected_pu), cand.part_uuid.as_deref()) {
            (true, false)
        } else if hw_match {
            (false, true)
        } else {
            (false, false)
        }
    } else if let Some(expected_dg) = id.gpt_disk_guid.as_deref() {
        if cand.parent_dev_num.is_none()
            && opt_guid_eq(Some(expected_dg), cand.gpt_disk_guid.as_deref())
        {
            (true, false)
        } else if cand.parent_dev_num.is_none() && hw_match {
            (false, true)
        } else {
            (false, false)
        }
    } else if !id.hw_ids.is_empty() {
        (hw_match, false)
    } else if let Some(hint) = id.file_hint.as_deref() {
        (cand.path == Path::new(hint), false)
    } else {
        (false, false)
    };

    if !stable_match && !part_id_changed {
        return PairEval::NoMatch;
    }

    if part_id_changed {
        return PairEval::Matched(MatchKind::PartitionIdentityChanged);
    }

    // Hard Gate 1: Byte-size gate (shrunk always fatal; grown requires `policy.allow_grown`).
    let (required_end, end_overflow) = member.io_offset.overflowing_add(member.effective_usable());
    let too_small =
        end_overflow || cand.dev_len_bytes < required_end || cand.dev_len_bytes < id.dev_len_bytes;
    let grown = cand.dev_len_bytes > id.dev_len_bytes;
    if too_small || (grown && !policy.allow_grown) {
        return PairEval::SizeRejected(SizeReject {
            expected_dev_len: id.dev_len_bytes,
            required_end: if end_overflow { u64::MAX } else { required_end },
        });
    }

    PairEval::Matched(MatchKind::StableId { grown })
}

/// Bind `members` against `candidates` using strict stable-ID matching.
///
/// Pure and deterministic: performs no IO and uses ordered collections only.
pub fn bind_members(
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

    let mut bindings = Vec::new();
    let mut missing = Vec::new();
    let mut errors = Vec::new();
    let mut duplicate_members: BTreeSet<usize> = BTreeSet::new();

    // Hard Gate 2a: 1 candidate matching >= 2 members is an unconditional error.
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
        // Hard Gate 2b: >= 2 candidates matching 1 member is an unconditional error.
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
            match kind {
                MatchKind::Anchor => {
                    bindings.push(MemberBinding {
                        member_guid: member.guid,
                        member_name: member.name.clone(),
                        candidate: cand.clone(),
                        tier: BindTier::Anchor,
                        refresh_dev_len_bytes: None,
                    });
                }
                MatchKind::StableId { grown } => {
                    bindings.push(MemberBinding {
                        member_guid: member.guid,
                        member_name: member.name.clone(),
                        candidate: cand.clone(),
                        tier: BindTier::StableId,
                        refresh_dev_len_bytes: grown.then_some(cand.dev_len_bytes),
                    });
                }
                MatchKind::PartitionIdentityChanged => {
                    let id = member
                        .identity
                        .as_ref()
                        .expect("PartitionIdentityChanged requires identity");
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
    bind_members(&meta.members, candidates, policy)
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
    use ferraid_core::meta::{MemberRole, MemberState};

    const DISK_LEN: u64 = 100 << 20;

    fn guid(seed: u8) -> Guid {
        Guid([seed; 32])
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

    fn cand(path: &str, dev_num: DevNum) -> CandidateDevice {
        CandidateDevice {
            path: PathBuf::from(path),
            dev_len_bytes: DISK_LEN,
            dev_num,
            parent_dev_num: None,
            part_uuid: None,
            gpt_disk_guid: None,
            gpt_type_guid: None,
            hw_ids: Vec::new(),
            anchor: None,
        }
    }

    #[test]
    fn stable_id_matches_part_uuid_gpt_disk_guid_hw_ids_and_file_hint() {
        // 1. GPT partition matched by case-insensitive part_uuid (even across HBA swap!).
        let m_part = data_member(
            1,
            "d0",
            DataDiskIdentity {
                dev_len_bytes: DISK_LEN,
                part_uuid: Some("11111111-1111-4111-8111-11111111111A".into()),
                gpt_disk_guid: None,
                hw_ids: vec!["ata-OLD_SATA-part1".into()],
                file_hint: None,
            },
        );
        let mut c_part = cand("/dev/sda1", (8, 1));
        c_part.parent_dev_num = Some((8, 0));
        c_part.part_uuid = Some("11111111-1111-4111-8111-11111111111a".into());
        c_part.hw_ids = vec!["usb-BRIDGE-part1".into()];

        // 2. Whole-disk GPT matched by gpt_disk_guid (must ignore child partition with same DiskGUID).
        let m_whole = data_member(
            2,
            "d1",
            DataDiskIdentity {
                dev_len_bytes: DISK_LEN,
                part_uuid: None,
                gpt_disk_guid: Some("33333333-3333-4333-8333-333333333333".into()),
                hw_ids: vec!["ata-D1".into()],
                file_hint: None,
            },
        );
        let mut c_whole = cand("/dev/sdb", (8, 16));
        c_whole.gpt_disk_guid = Some("33333333-3333-4333-8333-333333333333".into());
        c_whole.hw_ids = vec!["scsi-NEW_HBA".into()];
        let mut c_whole_child = cand("/dev/sdb1", (8, 17));
        c_whole_child.parent_dev_num = Some((8, 16));
        c_whole_child.gpt_disk_guid = Some("33333333-3333-4333-8333-333333333333".into());
        c_whole_child.part_uuid = Some("44444444-4444-4444-8444-444444444444".into());

        // 3. Raw/MBR disk matched by intersecting hw_ids.
        let m_raw = data_member(
            3,
            "d2",
            DataDiskIdentity {
                dev_len_bytes: DISK_LEN,
                part_uuid: None,
                gpt_disk_guid: None,
                hw_ids: vec!["ata-D2".into(), "wwn-0x2".into()],
                file_hint: None,
            },
        );
        let mut c_raw = cand("/dev/sdc", (8, 32));
        c_raw.hw_ids = vec!["wwn-0x2".into()];

        // 4. Regular test image matched by file_hint.
        let m_file = data_member(
            4,
            "d3",
            DataDiskIdentity {
                dev_len_bytes: DISK_LEN,
                part_uuid: None,
                gpt_disk_guid: None,
                hw_ids: Vec::new(),
                file_hint: Some("/tmp/d3.img".into()),
            },
        );
        let c_file = cand("/tmp/d3.img", (1, 42));

        let res = bind_members(
            &[m_part, m_whole, m_raw, m_file],
            &[c_file, c_whole_child, c_raw, c_whole, c_part],
            BindPolicy::default(),
        );
        assert!(res.is_ok(), "unexpected errors: {:?}", res.errors);
        assert!(res.missing.is_empty());
        assert_eq!(res.bindings.len(), 4);
        for b in &res.bindings {
            assert_eq!(b.tier, BindTier::StableId);
            assert!(!b.needs_identity_commit());
        }
        assert_eq!(res.bindings[0].candidate.path, PathBuf::from("/dev/sda1"));
        assert_eq!(res.bindings[1].candidate.path, PathBuf::from("/dev/sdb"));
        assert_eq!(res.bindings[2].candidate.path, PathBuf::from("/dev/sdc"));
        assert_eq!(res.bindings[3].candidate.path, PathBuf::from("/tmp/d3.img"));
    }

    #[test]
    fn size_gate_rejects_shrunk_and_grown_unless_allowed_and_enforces_io_offset() {
        let mut id = DataDiskIdentity {
            dev_len_bytes: DISK_LEN,
            part_uuid: Some("11111111-1111-4111-8111-111111111111".into()),
            gpt_disk_guid: None,
            hw_ids: vec!["ata-DISK0-part1".into()],
            file_hint: None,
        };
        let m = data_member(1, "d0", id.clone());

        // Shrunk disk is ALWAYS rejected, even with allow_grown = true.
        let mut shrunk = cand("/dev/sda1", (8, 1));
        shrunk.parent_dev_num = Some((8, 0));
        shrunk.dev_len_bytes = DISK_LEN - 4096;
        shrunk.part_uuid = Some("11111111-1111-4111-8111-111111111111".into());
        let res = bind_members(
            std::slice::from_ref(&m),
            std::slice::from_ref(&shrunk),
            BindPolicy { allow_grown: true },
        );
        assert!(!res.is_ok());
        assert!(matches!(res.errors[0], BindError::SizeMismatch { .. }));

        // Grown disk rejected by default, accepted with allow_grown = true.
        let mut grown = shrunk;
        grown.dev_len_bytes = DISK_LEN + (16 << 20);
        let refused = bind_members(
            std::slice::from_ref(&m),
            std::slice::from_ref(&grown),
            BindPolicy::default(),
        );
        assert!(!refused.is_ok());
        assert!(refused.errors[0].to_string().contains("--allow-grown-disk"));

        let ok = bind_members(
            std::slice::from_ref(&m),
            std::slice::from_ref(&grown),
            BindPolicy { allow_grown: true },
        );
        assert!(ok.is_ok());
        assert!(ok.any_refresh_needed());
        assert_eq!(ok.bindings[0].tier, BindTier::StableId);
        assert_eq!(
            ok.bindings[0].refresh_dev_len_bytes,
            Some(DISK_LEN + (16 << 20))
        );
        assert!(ok.bindings[0].apply_refresh(&mut id));
        assert_eq!(id.dev_len_bytes, DISK_LEN + (16 << 20));

        // io_offset + usable_bytes must also fit inside dev_len_bytes.
        let mut m_off = m;
        m_off.io_offset = 1 << 20;
        let mut exact_old = cand("/dev/sda1", (8, 1));
        exact_old.parent_dev_num = Some((8, 0));
        exact_old.part_uuid = Some("11111111-1111-4111-8111-111111111111".into());
        let res_off = bind_members(&[m_off], &[exact_old], BindPolicy::default());
        assert!(matches!(res_off.errors[0], BindError::SizeMismatch { .. }));
    }

    #[test]
    fn unmatched_moved_raw_disk_or_cloned_new_part_uuid_lands_in_missing() {
        let m_raw = data_member(
            1,
            "d0",
            DataDiskIdentity {
                dev_len_bytes: DISK_LEN,
                part_uuid: None,
                gpt_disk_guid: None,
                hw_ids: vec!["ata-RAW0".into()],
                file_hint: None,
            },
        );
        let m_part = data_member(
            2,
            "d1",
            DataDiskIdentity {
                dev_len_bytes: DISK_LEN,
                part_uuid: Some("11111111-1111-4111-8111-111111111111".into()),
                gpt_disk_guid: None,
                hw_ids: vec!["ata-ORIG-part1".into()],
                file_hint: None,
            },
        );

        let mut moved_raw = cand("/dev/sda", (8, 0));
        moved_raw.hw_ids = vec!["usb-BRIDGE0".into()];

        let mut dd_clone_new_pu = cand("/dev/sdb1", (8, 17));
        dd_clone_new_pu.parent_dev_num = Some((8, 16));
        dd_clone_new_pu.part_uuid = Some("99999999-9999-4999-8999-999999999999".into());
        dd_clone_new_pu.hw_ids = vec!["usb-CLONE-part1".into()];

        let res = bind_members(
            &[m_raw, m_part],
            &[moved_raw, dd_clone_new_pu],
            BindPolicy::default(),
        );
        assert!(res.is_ok(), "unexpected errors: {:?}", res.errors);
        assert!(res.bindings.is_empty());
        assert_eq!(
            res.missing,
            vec![(guid(1), "d0".to_string()), (guid(2), "d1".to_string())]
        );
    }

    #[test]
    fn ambiguity_and_duplicate_candidate_are_hard_errors() {
        let m0 = data_member(
            1,
            "d0",
            DataDiskIdentity {
                dev_len_bytes: DISK_LEN,
                part_uuid: Some("11111111-1111-4111-8111-111111111111".into()),
                gpt_disk_guid: None,
                hw_ids: vec!["ata-ORIG-part1".into()],
                file_hint: None,
            },
        );

        // Two candidates carry the same PARTUUID (e.g. original + whole-disk dd clone).
        let mut orig = cand("/dev/sda1", (8, 1));
        orig.parent_dev_num = Some((8, 0));
        orig.part_uuid = Some("11111111-1111-4111-8111-111111111111".into());
        orig.hw_ids = vec!["ata-ORIG-part1".into()];
        let mut clone = cand("/dev/sdb1", (8, 17));
        clone.parent_dev_num = Some((8, 16));
        clone.part_uuid = Some("11111111-1111-4111-8111-111111111111".into());
        clone.hw_ids = vec!["usb-CLONE-part1".into()];

        let res_amb = bind_members(
            std::slice::from_ref(&m0),
            &[orig.clone(), clone],
            BindPolicy { allow_grown: true },
        );
        assert!(!res_amb.is_ok());
        assert!(matches!(
            &res_amb.errors[0],
            BindError::AmbiguousMember { candidates, .. } if candidates.len() == 2
        ));
        let msg = res_amb.errors[0].to_string();
        assert!(msg.contains("/dev/sda1") && msg.contains("/dev/sdb1"));

        // Duplicate: one candidate matches two members.
        let m1 = data_member(
            2,
            "d1",
            DataDiskIdentity {
                dev_len_bytes: DISK_LEN,
                part_uuid: Some("11111111-1111-4111-8111-111111111111".into()),
                gpt_disk_guid: None,
                hw_ids: Vec::new(),
                file_hint: None,
            },
        );
        let res_dup = bind_members(&[m0, m1], &[orig], BindPolicy::default());
        assert!(!res_dup.is_ok());
        assert!(matches!(
            &res_dup.errors[0],
            BindError::DuplicateCandidate { members, .. } if members.len() == 2
        ));
    }

    #[test]
    fn partition_identity_changed_guard_and_anchor_bind() {
        // 1. Repartitioned partition (same hw_ids, new PARTUUID).
        let m_part = data_member(
            1,
            "d0",
            DataDiskIdentity {
                dev_len_bytes: DISK_LEN,
                part_uuid: Some("11111111-1111-4111-8111-111111111111".into()),
                gpt_disk_guid: None,
                hw_ids: vec!["ata-D0-part1".into()],
                file_hint: None,
            },
        );
        let mut c_part = cand("/dev/sda1", (8, 1));
        c_part.parent_dev_num = Some((8, 0));
        c_part.part_uuid = Some("22222222-2222-4222-8222-222222222222".into());
        c_part.hw_ids = vec!["ata-D0-part1".into()];

        let res_part = bind_members(&[m_part], &[c_part], BindPolicy::default());
        assert!(matches!(
            res_part.errors[0],
            BindError::PartitionIdentityChanged { .. }
        ));

        // 2. Repartitioned whole-disk GPT (same hw_ids, new DiskGUID).
        let m_whole = data_member(
            2,
            "d1",
            DataDiskIdentity {
                dev_len_bytes: DISK_LEN,
                part_uuid: None,
                gpt_disk_guid: Some("33333333-3333-4333-8333-333333333333".into()),
                hw_ids: vec!["ata-D1".into()],
                file_hint: None,
            },
        );
        let mut c_whole = cand("/dev/sdb", (8, 16));
        c_whole.gpt_disk_guid = Some("44444444-4444-4444-8444-444444444444".into());
        c_whole.hw_ids = vec!["ata-D1".into()];

        let res_whole = bind_members(&[m_whole], &[c_whole], BindPolicy::default());
        assert!(matches!(
            res_whole.errors[0],
            BindError::PartitionIdentityChanged { .. }
        ));

        // 3. Anchored member without DataDiskIdentity binds via Anchor::disk_guid.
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
        let res_anc = bind_members(&[m_anc], &[c_anc], BindPolicy::default());
        assert!(res_anc.is_ok());
        assert_eq!(res_anc.bindings[0].tier, BindTier::Anchor);

        // 4. Data member never binds to a FERRAID_PARITY_TYPE_GUID partition.
        let m_data = data_member(
            3,
            "d2",
            DataDiskIdentity {
                dev_len_bytes: DISK_LEN,
                part_uuid: Some("55555555-5555-4555-8555-555555555555".into()),
                gpt_disk_guid: None,
                hw_ids: Vec::new(),
                file_hint: None,
            },
        );
        let mut c_parity_type = cand("/dev/sdf1", (8, 81));
        c_parity_type.parent_dev_num = Some((8, 80));
        c_parity_type.part_uuid = Some("55555555-5555-4555-8555-555555555555".into());
        c_parity_type.gpt_type_guid = Some(FERRAID_PARITY_TYPE_GUID.to_ascii_lowercase());
        let res_pt = bind_members(&[m_data], &[c_parity_type], BindPolicy::default());
        assert!(res_pt.is_ok());
        assert!(res_pt.bindings.is_empty());
        assert_eq!(res_pt.missing.len(), 1);
    }

    #[test]
    fn parent_child_exclusion_enforces_both_directions() {
        let sda = cand("/dev/sda", (8, 0));
        let mut sda1 = cand("/dev/sda1", (8, 1));
        sda1.parent_dev_num = Some((8, 0));

        let sdb = cand("/dev/sdb", (8, 16));
        let mut sdb1 = cand("/dev/sdb1", (8, 17));
        sdb1.parent_dev_num = Some((8, 16));
        let mut sdb2 = cand("/dev/sdb2", (8, 18));
        sdb2.parent_dev_num = Some((8, 16));

        let sdc = cand("/dev/sdc", (8, 32));
        let mut sdc1 = cand("/dev/sdc1", (8, 33));
        sdc1.parent_dev_num = Some((8, 32));

        let all = vec![sda, sda1, sdb, sdb1, sdb2, sdc, sdc1];
        let claimed: BTreeSet<DevNum> = [(8, 0), (8, 17), (8, 18)].into_iter().collect();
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
    fn pair_member_meta_partition_matches_sibling_and_rejects_mismatches() {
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
                file_hint: None,
            }),
        };

        let mut p1 = cand("/dev/sda1", (8, 1));
        p1.parent_dev_num = Some((8, 0));
        p1.part_uuid = Some(p1_uuid.to_uppercase());
        p1.gpt_type_guid = Some(FERRAID_PARITY_TYPE_GUID.to_uppercase());

        let mut p2 = cand("/dev/sda2", (8, 2));
        p2.dev_len_bytes = 16 << 20;
        p2.parent_dev_num = Some((8, 0));
        p2.gpt_type_guid = Some(FERRAID_META_TYPE_GUID.to_lowercase());

        let mut other_p1 = cand("/dev/sdb1", (8, 17));
        other_p1.parent_dev_num = Some((8, 16));
        other_p1.gpt_type_guid = Some(FERRAID_PARITY_TYPE_GUID.into());

        // Happy path.
        let cands = vec![other_p1.clone(), p2.clone(), p1.clone()];
        let paired = pair_parity_meta_partition(&cands, &p2, &member).unwrap();
        assert_eq!(paired.path, PathBuf::from("/dev/sda1"));

        // Missing sibling.
        let err = pair_parity_meta_partition(&[other_p1, p2.clone()], &p2, &member).unwrap_err();
        assert!(matches!(err, ParityPairError::MissingParityPayload { .. }));

        // Ambiguous siblings on same parent.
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
        let mut p1_wrong = p1.clone();
        p1_wrong.part_uuid = Some("bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbbbbb".into());
        let err = pair_parity_meta_partition(&[p1_wrong, p2.clone()], &p2, &member).unwrap_err();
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

        // Data member pairing on multi-partition disk disambiguates by PARTUUID.
        let d1_uuid = "cccccccc-cccc-4ccc-8ccc-cccccccccccc";
        let data_m = data_member(
            11,
            "d0",
            DataDiskIdentity {
                dev_len_bytes: DISK_LEN,
                part_uuid: Some(d1_uuid.into()),
                gpt_disk_guid: None,
                hw_ids: Vec::new(),
                file_hint: None,
            },
        );
        let mut d_p1 = cand("/dev/sda1", (8, 1));
        d_p1.parent_dev_num = Some((8, 0));
        d_p1.part_uuid = Some(d1_uuid.into());
        let mut d_p3 = cand("/dev/sda3", (8, 3));
        d_p3.parent_dev_num = Some((8, 0));
        d_p3.part_uuid = Some("dddddddd-dddd-4ddd-8ddd-dddddddddddd".into());
        let data_cands = [d_p3, d_p1, p2.clone()];
        let paired_data = pair_member_meta_partition(&data_cands, &p2, &data_m).unwrap();
        assert_eq!(paired_data.path, PathBuf::from("/dev/sda1"));
    }
}
