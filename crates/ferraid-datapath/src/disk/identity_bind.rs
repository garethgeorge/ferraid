//! Pure, deterministic GPT `part_uuid` identity binding engine.
//!
//! Zero filesystem or kernel IO lives in this module: discovery gathers
//! read-only [`CandidateDevice`] snapshots and passes them here so every
//! matching rule and size/ambiguity gate can be unit-tested deterministically.
//!
//! # Matching Rules (GPT-only v2)
//!
//! Every [`MemberMeta`] carries its canonical 16-byte GPT `UniquePartitionGUID`
//! in [`MemberMeta::part_uuid`]. Candidates are matched strictly by `part_uuid`
//! (case-insensitive):
//!
//! - **Shrink-only byte-size gate:** shrunk devices (`dev_len_bytes < usable_bytes`)
//!   are rejected with [`BindError::SizeMismatch`]; larger/grown devices bind
//!   cleanly.
//! - **1-to-1 bijection:** `>= 2` candidates matching one member produce
//!   [`BindError::AmbiguousMember`]; `1` candidate matching `>= 2` members
//!   produces [`BindError::DuplicateCandidate`].
//! - **Role type guard:** `MemberRole::Data` refuses to bind to Ferraid
//!   parity/meta/intent GPT partition types, and `MemberRole::Parity` refuses
//!   to bind to Ferraid meta/intent partition types.
//!
//! Unmatched members (e.g. a replaced or missing disk) land in
//! [`BindResult::missing`] so degraded-boot policy or `ferraid disk rebind`
//! handles them explicitly.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::path::PathBuf;

use ferraid_core::meta::{ArrayMeta, Guid, MemberMeta, MemberRole};

use crate::disk::gpt::{
    FERRAID_INTENT_TYPE_GUID, FERRAID_META_TYPE_GUID, FERRAID_PARITY_TYPE_GUID,
};

/// Canonical Linux block `(major, minor)` (or deterministic regular-file)
/// device number pair.
pub(crate) type DevNum = (u32, u32);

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
    /// GPT `UniquePartitionGUID`, if any.
    pub part_uuid: Option<Guid>,
    /// GPT `DiskGUID` (hyphenated lowercase UUID), if any (diagnostic only).
    pub disk_guid: Option<String>,
    /// GPT partition `PartitionTypeGUID` (hyphenated), if known.
    pub gpt_type_guid: Option<String>,
}

/// A successfully bound member candidate.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct MemberBinding {
    pub member_guid: Guid,
    pub member_label: String,
    pub candidate: CandidateDevice,
}

/// Structured refusal from the GPT `part_uuid` binder.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BindError {
    /// Shrink-only byte-size gate rejected a candidate that matched this
    /// member's `part_uuid` (`candidate.dev_len_bytes < required_end`).
    SizeMismatch {
        member_guid: Guid,
        member_label: String,
        required_end: u64,
        candidate: CandidateDevice,
    },
    /// Ambiguity hard error: `>= 2` present devices carry the same `part_uuid`
    /// (e.g. original + whole-disk `dd` clone).
    AmbiguousMember {
        member_guid: Guid,
        member_label: String,
        candidates: Vec<CandidateDevice>,
    },
    /// Duplicate hard error: `1` present candidate matches `>= 2` members.
    DuplicateCandidate {
        candidate: CandidateDevice,
        members: Vec<(Guid, String)>,
    },
}

/// Format a candidate's identifying tuple for operator diagnostics:
/// `(path, major:minor, len, part_uuid, disk_guid)`.
pub(crate) fn format_candidate(c: &CandidateDevice) -> String {
    let part = c
        .part_uuid
        .map_or_else(|| "none".to_string(), |g| g.to_string());
    let dg = c.disk_guid.as_deref().unwrap_or("none");
    format!(
        "(path={}, dev={}:{}, len={}, part_uuid={}, disk_guid={})",
        c.path.display(),
        c.dev_num.0,
        c.dev_num.1,
        c.dev_len_bytes,
        part,
        dg
    )
}

impl fmt::Display for BindError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            BindError::SizeMismatch {
                member_guid,
                member_label,
                required_end,
                candidate,
            } => write!(
                f,
                "member '{}' ({}) failed byte-size gate: min required {} bytes, \
                 found {} bytes ({})",
                member_label,
                member_guid,
                required_end,
                candidate.dev_len_bytes,
                format_candidate(candidate)
            ),
            BindError::AmbiguousMember {
                member_guid,
                member_label,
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
                    member_label,
                    member_guid,
                    candidates.len(),
                    cands
                )
            }
            BindError::DuplicateCandidate { candidate, members } => {
                let mems = members
                    .iter()
                    .map(|(g, lbl)| format!("'{}' ({})", lbl, g))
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
        }
    }
}

impl std::error::Error for BindError {}

/// Outcome of binding a list of [`MemberMeta`] entries against scanned
/// [`CandidateDevice`]s.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct BindResult {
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
    pub(crate) fn binding_for(&self, member_guid: Guid) -> Option<&MemberBinding> {
        self.bindings.iter().find(|b| b.member_guid == member_guid)
    }
}

// ---- internal matching primitives ------------------------------------------

pub(crate) fn guid_eq(a: &str, b: &str) -> bool {
    a.eq_ignore_ascii_case(b)
}

enum PairEval {
    NoMatch,
    SizeRejected(u64),
    Matched,
}

/// True when `gpt_type_guid` is forbidden for a member of `role` (always
/// rejecting Ferraid metadata/intent types, and additionally rejecting parity
/// partitions for data members).
pub(crate) fn is_disallowed_gpt_type_for_role(role: MemberRole, gpt_type_guid: &str) -> bool {
    if guid_eq(gpt_type_guid, FERRAID_META_TYPE_GUID)
        || guid_eq(gpt_type_guid, FERRAID_INTENT_TYPE_GUID)
    {
        return true;
    }
    role == MemberRole::Data && guid_eq(gpt_type_guid, FERRAID_PARITY_TYPE_GUID)
}

fn evaluate_pair(member: &MemberMeta, cand: &CandidateDevice) -> PairEval {
    if let Some(tg) = cand.gpt_type_guid.as_deref()
        && is_disallowed_gpt_type_for_role(member.role(), tg)
    {
        return PairEval::NoMatch;
    }

    let Some(cand_guid) = cand.part_uuid else {
        return PairEval::NoMatch;
    };

    if cand_guid.is_zero() || cand_guid != member.part_uuid.as_guid() {
        return PairEval::NoMatch;
    }

    if cand.dev_len_bytes < member.usable_bytes {
        return PairEval::SizeRejected(member.usable_bytes);
    }

    PairEval::Matched
}

/// Bind `members` against `candidates` using strict GPT `part_uuid` matching.
///
/// Pure and deterministic: performs no IO and uses ordered collections only.
pub(crate) fn bind_members(members: &[MemberMeta], candidates: &[CandidateDevice]) -> BindResult {
    let mut member_matches: Vec<Vec<usize>> = vec![Vec::new(); members.len()];
    let mut size_rejects: Vec<Vec<(usize, u64)>> = vec![Vec::new(); members.len()];
    let mut cand_to_members: BTreeMap<usize, Vec<usize>> = BTreeMap::new();

    for (mi, member) in members.iter().enumerate() {
        for (ci, cand) in candidates.iter().enumerate() {
            match evaluate_pair(member, cand) {
                PairEval::NoMatch => {}
                PairEval::SizeRejected(required_end) => size_rejects[mi].push((ci, required_end)),
                PairEval::Matched => {
                    member_matches[mi].push(ci);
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
                    .map(|&mi| (members[mi].part_uuid.as_guid(), members[mi].label()))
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
        let label = member.label();

        // Hard Gate 2b: >= 2 candidates matching 1 member is an unconditional error.
        if matches.len() >= 2 {
            errors.push(BindError::AmbiguousMember {
                member_guid: member.part_uuid.as_guid(),
                member_label: label,
                candidates: matches.iter().map(|&ci| candidates[ci].clone()).collect(),
            });
            continue;
        }

        if let Some(&ci) = matches.first() {
            bindings.push(MemberBinding {
                member_guid: member.part_uuid.as_guid(),
                member_label: label,
                candidate: candidates[ci].clone(),
            });
            continue;
        }

        if !size_rejects[mi].is_empty() {
            for &(ci, required_end) in &size_rejects[mi] {
                errors.push(BindError::SizeMismatch {
                    member_guid: member.part_uuid.as_guid(),
                    member_label: label.clone(),
                    required_end,
                    candidate: candidates[ci].clone(),
                });
            }
            continue;
        }

        missing.push((member.part_uuid.as_guid(), label));
    }

    BindResult {
        bindings,
        missing,
        errors,
    }
}

/// Convenience wrapper over [`bind_members`] for an [`ArrayMeta`].
pub(crate) fn bind_array_members(meta: &ArrayMeta, candidates: &[CandidateDevice]) -> BindResult {
    bind_members(&meta.members, candidates)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ferraid_core::meta::MemberState;
    use ferraid_core::parity::DataSlot;

    const DISK_LEN: u64 = 100 << 20;

    fn guid(seed: u8) -> Guid {
        let mut b = [0u8; 16];
        for (i, slot) in b.iter_mut().enumerate() {
            *slot = seed.wrapping_mul(19).wrapping_add(i as u8);
        }
        Guid(b)
    }

    fn data_member(slot: u8, part_uuid: Guid) -> MemberMeta {
        MemberMeta::new_data(
            ferraid_core::meta::PayloadPartUuid::try_from(part_uuid).unwrap(),
            DataSlot::new(slot).unwrap(),
            MemberState::Ok,
            DISK_LEN,
            None,
        )
    }

    fn cand(path: &str, dev_num: DevNum) -> CandidateDevice {
        CandidateDevice {
            path: PathBuf::from(path),
            dev_len_bytes: DISK_LEN,
            dev_num,
            parent_dev_num: None,
            part_uuid: None,
            disk_guid: None,
            gpt_type_guid: None,
        }
    }

    #[test]
    fn gpt_part_uuid_matches_case_insensitively() {
        let g0 = Guid::parse("11111111-1111-4111-8111-11111111111a").unwrap();
        let g1 = Guid::parse("33333333-3333-4333-8333-333333333333").unwrap();
        let m0 = data_member(0, g0);
        let m1 = data_member(1, g1);

        let mut c0 = cand("/dev/sda1", (8, 1));
        c0.parent_dev_num = Some((8, 0));
        c0.part_uuid = Some(Guid::parse("11111111-1111-4111-8111-11111111111A").unwrap());

        let mut c_whole = cand("/dev/sda", (8, 0));
        c_whole.disk_guid = Some("22222222-2222-4222-8222-222222222222".into());

        let mut c1 = cand("/dev/sdb1", (8, 17));
        c1.parent_dev_num = Some((8, 16));
        c1.part_uuid = Some(Guid::parse("33333333333343338333333333333333").unwrap());

        let res = bind_members(&[m0, m1], &[c_whole, c1, c0]);
        assert!(res.is_ok(), "unexpected errors: {:?}", res.errors);
        assert!(res.missing.is_empty());
        assert_eq!(res.bindings.len(), 2);
        assert_eq!(res.bindings[0].member_label, "data-0");
        assert_eq!(res.bindings[0].candidate.path, PathBuf::from("/dev/sda1"));
        assert_eq!(res.bindings[1].member_label, "data-1");
        assert_eq!(res.bindings[1].candidate.path, PathBuf::from("/dev/sdb1"));
    }

    #[test]
    fn shrink_only_size_gate_rejects_shrunk_and_accepts_grown() {
        let g = Guid::parse("11111111-1111-4111-8111-111111111111").unwrap();
        let m = data_member(0, g);

        let mut shrunk = cand("/dev/sda1", (8, 1));
        shrunk.parent_dev_num = Some((8, 0));
        shrunk.dev_len_bytes = DISK_LEN - 4096;
        shrunk.part_uuid = Some(g);
        let res = bind_members(std::slice::from_ref(&m), std::slice::from_ref(&shrunk));
        assert!(!res.is_ok());
        assert!(matches!(
            res.errors[0],
            BindError::SizeMismatch {
                required_end: DISK_LEN,
                ..
            }
        ));

        let mut grown = shrunk;
        grown.dev_len_bytes = DISK_LEN + (16 << 20);
        let ok = bind_members(std::slice::from_ref(&m), std::slice::from_ref(&grown));
        assert!(ok.is_ok(), "grown disk must bind cleanly: {:?}", ok.errors);
        assert_eq!(ok.bindings.len(), 1);
    }

    #[test]
    fn unmatched_or_cloned_new_part_uuid_lands_in_missing() {
        let m0 = data_member(0, guid(1));
        let m1 = data_member(1, guid(2));

        let mut other = cand("/dev/sdb1", (8, 17));
        other.parent_dev_num = Some((8, 16));
        other.part_uuid = Some(guid(99));

        let res = bind_members(&[m0.clone(), m1.clone()], &[other]);
        assert!(res.is_ok(), "unexpected errors: {:?}", res.errors);
        assert!(res.bindings.is_empty());
        assert_eq!(
            res.missing,
            vec![
                (m0.part_uuid.as_guid(), "data-0".to_string()),
                (m1.part_uuid.as_guid(), "data-1".to_string()),
            ]
        );
    }

    #[test]
    fn ambiguity_duplicate_and_role_type_guards() {
        let g = Guid::parse("11111111-1111-4111-8111-111111111111").unwrap();
        let m0 = data_member(0, g);

        let mut orig = cand("/dev/sda1", (8, 1));
        orig.parent_dev_num = Some((8, 0));
        orig.part_uuid = Some(g);
        let mut clone = cand("/dev/sdb1", (8, 17));
        clone.parent_dev_num = Some((8, 16));
        clone.part_uuid = Some(g);

        let res_amb = bind_members(std::slice::from_ref(&m0), &[orig.clone(), clone]);
        assert!(!res_amb.is_ok());
        assert!(matches!(
            &res_amb.errors[0],
            BindError::AmbiguousMember { candidates, .. } if candidates.len() == 2
        ));

        let m1 = data_member(1, g);
        let res_dup = bind_members(&[m0, m1], &[orig]);
        assert!(!res_dup.is_ok());
        assert!(matches!(
            &res_dup.errors[0],
            BindError::DuplicateCandidate { members, .. } if members.len() == 2
        ));

        // Data member never binds to a FERRAID_PARITY_TYPE_GUID / META / INTENT partition.
        let g2 = Guid::parse("55555555-5555-4555-8555-555555555555").unwrap();
        let m_data = data_member(2, g2);
        let mut c_parity_type = cand("/dev/sdf1", (8, 81));
        c_parity_type.parent_dev_num = Some((8, 80));
        c_parity_type.part_uuid = Some(g2);
        c_parity_type.gpt_type_guid = Some(FERRAID_PARITY_TYPE_GUID.to_ascii_lowercase());
        let res_pt = bind_members(&[m_data], &[c_parity_type]);
        assert!(res_pt.is_ok());
        assert!(res_pt.bindings.is_empty());
        assert_eq!(res_pt.missing.len(), 1);
    }
}
