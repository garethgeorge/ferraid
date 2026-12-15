//! Pure, deterministic stable-ID `DataDiskIdentity` binding engine.
//!
//! Zero filesystem or kernel IO lives in this module: discovery gathers
//! read-only [`CandidateDevice`] snapshots and passes them here so every
//! matching rule and size/ambiguity gate can be unit-tested deterministically.
//!
//! # Matching Rules (`MetadataMode::External`)
//!
//! For each member carrying a [`DataDiskIdentity`], candidates are matched by
//! strict GPT/MBR stable-ID precedence (zero filesystem superblock probing):
//!
//! 1. **`part_uuid`** (`Some`): case-insensitive `PARTUUID` match (GPT
//!    `UniquePartitionGUID` or MBR `<8-hex-sig>-<02x-partnum>`).
//! 2. **`disk_guid`** (`Some`, when `part_uuid` is `None`): case-insensitive
//!    whole-disk (`parent_dev_num.is_none()`) disk GUID/signature match (GPT
//!    `DiskGUID` or MBR `<8-hex-sig>`).
//!
//! Two hard safety gates always apply:
//! - **Shrink-only byte-size gate:** shrunk devices (`< required_end`, where
//!   `required_end = io_offset + effective_usable()`) are rejected with
//!   [`BindError::SizeMismatch`]; larger/grown devices bind cleanly.
//! - **1-to-1 bijection:** `>= 2` candidates matching one member produce
//!   [`BindError::AmbiguousMember`]; `1` candidate matching `>= 2` members
//!   produces [`BindError::DuplicateCandidate`].
//!
//! Unmatched members (e.g. a replaced or missing disk) land in
//! [`BindResult::missing`] so degraded-boot policy or `ferraid disk rebind`
//! handles them explicitly.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::path::PathBuf;

use ferraid_core::meta::{ArrayMeta, Guid, MemberMeta, MemberRole};
use ferraid_core::meta_region::Anchor;

use crate::disk::gpt::{FERRAID_META_TYPE_GUID, FERRAID_PARITY_TYPE_GUID};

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
    /// GPT `UniquePartitionGUID` or MBR `<8-hex-sig>-<02x-partnum>`, if any.
    pub part_uuid: Option<String>,
    /// GPT `DiskGUID` or MBR `<8-hex-sig>` disk signature, if any.
    pub disk_guid: Option<String>,
    /// GPT partition `PartitionTypeGUID` (hyphenated), if this is a GPT
    /// partition.
    pub gpt_type_guid: Option<String>,
    /// Probed ferraid anchor (v2 dedicated Partition 2), if present.
    pub anchor: Option<Anchor>,
}

/// A successfully bound member candidate.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MemberBinding {
    pub member_guid: Guid,
    pub member_name: String,
    pub candidate: CandidateDevice,
}

/// Structured refusal from the `DataDiskIdentity` binder.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BindError {
    /// Shrink-only byte-size gate rejected a candidate that matched this
    /// member's stable ID (`candidate.dev_len_bytes < required_end`).
    SizeMismatch {
        member_guid: Guid,
        member_name: String,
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
}

/// Format a candidate's identifying tuple for operator diagnostics:
/// `(path, major:minor, len, part_uuid, disk_guid)`.
pub fn format_candidate(c: &CandidateDevice) -> String {
    let part = c.part_uuid.as_deref().unwrap_or("none");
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
                member_name,
                required_end,
                candidate,
            } => write!(
                f,
                "member '{}' ({}) failed byte-size gate: min required {} bytes, \
                 found {} bytes ({})",
                member_name,
                member_guid,
                required_end,
                candidate.dev_len_bytes,
                format_candidate(candidate)
            ),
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
}

// ---- internal matching primitives ------------------------------------------

pub(crate) fn guid_eq(a: &str, b: &str) -> bool {
    a.eq_ignore_ascii_case(b)
}

pub(crate) fn opt_guid_eq(a: Option<&str>, b: Option<&str>) -> bool {
    matches!((a, b), (Some(x), Some(y)) if guid_eq(x, y))
}

enum PairEval {
    NoMatch,
    SizeRejected(u64),
    Matched,
}

fn evaluate_pair(member: &MemberMeta, cand: &CandidateDevice) -> PairEval {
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
            return PairEval::Matched;
        }
        return PairEval::NoMatch;
    };

    // Strict GPT/MBR stable-ID matching:
    // 1. `part_uuid` (GPT UniquePartitionGUID or MBR <8-hex-sig>-<02x-partnum>)
    // 2. `disk_guid` (whole-disk GPT DiskGUID or MBR <8-hex-sig>, when `part_uuid` is None)
    let stable_match = if let Some(expected_pu) = id.part_uuid.as_deref().filter(|s| !s.is_empty())
    {
        opt_guid_eq(Some(expected_pu), cand.part_uuid.as_deref())
    } else if let Some(expected_dg) = id.disk_guid.as_deref().filter(|s| !s.is_empty()) {
        cand.parent_dev_num.is_none() && opt_guid_eq(Some(expected_dg), cand.disk_guid.as_deref())
    } else {
        false
    };

    if !stable_match {
        return PairEval::NoMatch;
    }

    // Shrink-only byte-size gate: reject iff candidate is smaller than `io_offset + effective_usable()`.
    let (required_end, end_overflow) = member.io_offset.overflowing_add(member.effective_usable());
    if end_overflow || cand.dev_len_bytes < required_end {
        return PairEval::SizeRejected(if end_overflow { u64::MAX } else { required_end });
    }

    PairEval::Matched
}

/// Bind `members` against `candidates` using strict GPT/MBR stable-ID matching.
///
/// Pure and deterministic: performs no IO and uses ordered collections only.
pub fn bind_members(members: &[MemberMeta], candidates: &[CandidateDevice]) -> BindResult {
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
                candidates: matches.iter().map(|&ci| candidates[ci].clone()).collect(),
            });
            continue;
        }

        if let Some(&ci) = matches.first() {
            bindings.push(MemberBinding {
                member_guid: member.guid,
                member_name: member.name.clone(),
                candidate: candidates[ci].clone(),
            });
            continue;
        }

        if !size_rejects[mi].is_empty() {
            for &(ci, required_end) in &size_rejects[mi] {
                errors.push(BindError::SizeMismatch {
                    member_guid: member.guid,
                    member_name: member.name.clone(),
                    required_end,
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
pub fn bind_array_members(meta: &ArrayMeta, candidates: &[CandidateDevice]) -> BindResult {
    bind_members(&meta.members, candidates)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ferraid_core::meta::{DataDiskIdentity, MemberRole, MemberState};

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
            usable_bytes: DISK_LEN,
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
            disk_guid: None,
            gpt_type_guid: None,
            anchor: None,
        }
    }

    #[test]
    fn stable_id_matches_gpt_and_mbr_part_uuid_and_whole_disk_guid() {
        // 1. GPT partition matched by case-insensitive part_uuid (even when disk_guid is also set).
        let m_gpt_part = data_member(
            1,
            "d0",
            DataDiskIdentity {
                part_uuid: Some("11111111-1111-4111-8111-11111111111A".into()),
                disk_guid: Some("22222222-2222-4222-8222-222222222222".into()),
            },
        );
        let mut c_gpt_part = cand("/dev/sda1", (8, 1));
        c_gpt_part.parent_dev_num = Some((8, 0));
        c_gpt_part.part_uuid = Some("11111111-1111-4111-8111-11111111111a".into());
        c_gpt_part.disk_guid = Some("22222222-2222-4222-8222-222222222222".into());
        // Whole disk sharing the same disk_guid must NOT match when part_uuid is present.
        let mut c_gpt_parent = cand("/dev/sda", (8, 0));
        c_gpt_parent.disk_guid = Some("22222222-2222-4222-8222-222222222222".into());

        // 2. Whole-disk GPT matched by disk_guid (must ignore child partition with same disk_guid).
        let m_gpt_whole = data_member(
            2,
            "d1",
            DataDiskIdentity::from_disk_guid("33333333-3333-4333-8333-333333333333"),
        );
        let mut c_gpt_whole = cand("/dev/sdb", (8, 16));
        c_gpt_whole.disk_guid = Some("33333333-3333-4333-8333-333333333333".into());
        let mut c_gpt_child = cand("/dev/sdb1", (8, 17));
        c_gpt_child.parent_dev_num = Some((8, 16));
        c_gpt_child.disk_guid = Some("33333333-3333-4333-8333-333333333333".into());
        c_gpt_child.part_uuid = Some("44444444-4444-4444-8444-444444444444".into());

        // 3. MBR partition matched by case-insensitive `<8-hex-sig>-<02x-partnum>`.
        let m_mbr_part = data_member(
            3,
            "d2",
            DataDiskIdentity {
                part_uuid: Some("1A2B3C4D-01".into()),
                disk_guid: Some("1A2B3C4D".into()),
            },
        );
        let mut c_mbr_part = cand("/dev/sdc1", (8, 33));
        c_mbr_part.parent_dev_num = Some((8, 32));
        c_mbr_part.part_uuid = Some("1a2b3c4d-01".into());
        c_mbr_part.disk_guid = Some("1a2b3c4d".into());

        // 4. Whole-disk MBR matched by 8-hex disk signature (must ignore child partition).
        let m_mbr_whole = data_member(4, "d3", DataDiskIdentity::from_disk_guid("DEADBEEF"));
        let mut c_mbr_whole = cand("/dev/sdd", (8, 48));
        c_mbr_whole.disk_guid = Some("deadbeef".into());
        let mut c_mbr_child = cand("/dev/sdd1", (8, 49));
        c_mbr_child.parent_dev_num = Some((8, 48));
        c_mbr_child.disk_guid = Some("deadbeef".into());
        c_mbr_child.part_uuid = Some("deadbeef-01".into());

        let res = bind_members(
            &[m_gpt_part, m_gpt_whole, m_mbr_part, m_mbr_whole],
            &[
                c_mbr_child,
                c_mbr_whole,
                c_gpt_child,
                c_gpt_parent,
                c_gpt_whole,
                c_mbr_part,
                c_gpt_part,
            ],
        );
        assert!(res.is_ok(), "unexpected errors: {:?}", res.errors);
        assert!(res.missing.is_empty());
        assert_eq!(res.bindings.len(), 4);
        assert_eq!(res.bindings[0].candidate.path, PathBuf::from("/dev/sda1"));
        assert_eq!(res.bindings[1].candidate.path, PathBuf::from("/dev/sdb"));
        assert_eq!(res.bindings[2].candidate.path, PathBuf::from("/dev/sdc1"));
        assert_eq!(res.bindings[3].candidate.path, PathBuf::from("/dev/sdd"));
    }

    #[test]
    fn shrink_only_size_gate_rejects_shrunk_accepts_grown_and_enforces_io_offset() {
        let id = DataDiskIdentity::from_part_uuid("11111111-1111-4111-8111-111111111111");
        let m = data_member(1, "d0", id);

        // Shrunk disk is rejected.
        let mut shrunk = cand("/dev/sda1", (8, 1));
        shrunk.parent_dev_num = Some((8, 0));
        shrunk.dev_len_bytes = DISK_LEN - 4096;
        shrunk.part_uuid = Some("11111111-1111-4111-8111-111111111111".into());
        let res = bind_members(std::slice::from_ref(&m), std::slice::from_ref(&shrunk));
        assert!(!res.is_ok());
        assert!(matches!(
            res.errors[0],
            BindError::SizeMismatch {
                required_end: DISK_LEN,
                ..
            }
        ));

        // Grown disk ALWAYS binds cleanly without any policy flag.
        let mut grown = shrunk;
        grown.dev_len_bytes = DISK_LEN + (16 << 20);
        let ok = bind_members(std::slice::from_ref(&m), std::slice::from_ref(&grown));
        assert!(ok.is_ok(), "grown disk must bind cleanly: {:?}", ok.errors);
        assert_eq!(ok.bindings.len(), 1);
        assert_eq!(
            ok.bindings[0].candidate.dev_len_bytes,
            DISK_LEN + (16 << 20)
        );

        // io_offset + usable_bytes must also fit inside dev_len_bytes.
        let mut m_off = m;
        m_off.io_offset = 1 << 20;
        let mut exact_old = cand("/dev/sda1", (8, 1));
        exact_old.parent_dev_num = Some((8, 0));
        exact_old.part_uuid = Some("11111111-1111-4111-8111-111111111111".into());
        let res_off = bind_members(&[m_off], &[exact_old]);
        assert!(matches!(
            res_off.errors[0],
            BindError::SizeMismatch {
                required_end,
                ..
            } if required_end == DISK_LEN + (1 << 20)
        ));
    }

    #[test]
    fn unmatched_or_cloned_new_part_uuid_lands_in_missing() {
        let m_whole = data_member(1, "d0", DataDiskIdentity::from_disk_guid("cafe1234"));
        let m_part = data_member(
            2,
            "d1",
            DataDiskIdentity::from_part_uuid("11111111-1111-4111-8111-111111111111"),
        );

        let mut other_whole = cand("/dev/sda", (8, 0));
        other_whole.disk_guid = Some("dead9999".into());

        let mut dd_clone_new_pu = cand("/dev/sdb1", (8, 17));
        dd_clone_new_pu.parent_dev_num = Some((8, 16));
        dd_clone_new_pu.part_uuid = Some("99999999-9999-4999-8999-999999999999".into());

        let res = bind_members(&[m_whole, m_part], &[other_whole, dd_clone_new_pu]);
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
            DataDiskIdentity::from_part_uuid("11111111-1111-4111-8111-111111111111"),
        );

        // Two candidates carry the same PARTUUID (e.g. original + whole-disk dd clone).
        let mut orig = cand("/dev/sda1", (8, 1));
        orig.parent_dev_num = Some((8, 0));
        orig.part_uuid = Some("11111111-1111-4111-8111-111111111111".into());
        let mut clone = cand("/dev/sdb1", (8, 17));
        clone.parent_dev_num = Some((8, 16));
        clone.part_uuid = Some("11111111-1111-4111-8111-111111111111".into());

        let res_amb = bind_members(std::slice::from_ref(&m0), &[orig.clone(), clone]);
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
            DataDiskIdentity::from_part_uuid("11111111-1111-4111-8111-111111111111"),
        );
        let res_dup = bind_members(&[m0, m1], &[orig]);
        assert!(!res_dup.is_ok());
        assert!(matches!(
            &res_dup.errors[0],
            BindError::DuplicateCandidate { members, .. } if members.len() == 2
        ));
    }

    #[test]
    fn anchor_bind_and_role_type_guard() {
        // 1. Anchored member without DataDiskIdentity binds via Anchor::disk_guid.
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
        c_anc.anchor = Some(Anchor::new(
            guid(0xAA),
            guid(9),
            MemberRole::Data,
            16 << 20,
            256 << 10,
        ));
        let res_anc = bind_members(&[m_anc], &[c_anc]);
        assert!(res_anc.is_ok());
        assert_eq!(res_anc.bindings.len(), 1);
        assert_eq!(
            res_anc.bindings[0].candidate.path,
            PathBuf::from("/dev/sde2")
        );

        // 2. Data member never binds to a FERRAID_PARITY_TYPE_GUID partition.
        let m_data = data_member(
            3,
            "d2",
            DataDiskIdentity::from_part_uuid("55555555-5555-4555-8555-555555555555"),
        );
        let mut c_parity_type = cand("/dev/sdf1", (8, 81));
        c_parity_type.parent_dev_num = Some((8, 80));
        c_parity_type.part_uuid = Some("55555555-5555-4555-8555-555555555555".into());
        c_parity_type.gpt_type_guid = Some(FERRAID_PARITY_TYPE_GUID.to_ascii_lowercase());
        let res_pt = bind_members(&[m_data], &[c_parity_type]);
        assert!(res_pt.is_ok());
        assert!(res_pt.bindings.is_empty());
        assert_eq!(res_pt.missing.len(), 1);
    }
}
