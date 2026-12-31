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
//! `BindResult::missing` so degraded-boot policy or `ferraid disk rebind`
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
        let dup_msg = res_dup.errors[0].to_string();
        assert!(
            dup_msg.contains("duplicate identity match:")
                && dup_msg.contains("matches 2 members")
                && dup_msg.contains("'data-0'")
                && dup_msg.contains("'data-1'"),
            "unexpected DuplicateCandidate Display: {dup_msg}"
        );
        let amb_msg = res_amb.errors[0].to_string();
        assert!(
            amb_msg.contains("ambiguous identity for member 'data-0'")
                && amb_msg.contains("2 conflicting candidates"),
            "unexpected AmbiguousMember Display: {amb_msg}"
        );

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

    fn make_nonzero_guid(salt: u8, seed: u16) -> Guid {
        let hi = ferraid_core::test_seed::splitmix64((u64::from(salt) << 16) | u64::from(seed));
        let lo = ferraid_core::test_seed::splitmix64(hi ^ 0x9E37_79B9_7F4A_7C15);
        let mut b = [0u8; 16];
        b[..8].copy_from_slice(&hi.to_le_bytes());
        b[8..].copy_from_slice(&lo.to_le_bytes());
        b[0] |= 1;
        b[6] = (b[6] & 0x0F) | 0x40;
        b[8] = (b[8] & 0x3F) | 0x80;
        Guid(b)
    }

    fn mix_ascii_case(mut mask: u16, s: &str) -> String {
        s.chars()
            .map(|c| {
                if c.is_ascii_alphabetic() {
                    let upper = (mask & 1) != 0;
                    mask = mask.rotate_right(1);
                    if upper {
                        c.to_ascii_uppercase()
                    } else {
                        c.to_ascii_lowercase()
                    }
                } else {
                    c
                }
            })
            .collect()
    }

    fn parse_case_mixed_guid(use_hyphenated: bool, case_mask: u16, g: Guid) -> Guid {
        let raw = if use_hyphenated {
            g.to_string()
        } else {
            g.to_hex()
        };
        let mixed = mix_ascii_case(case_mask, &raw);
        let parsed = Guid::parse(&mixed).expect("case-mixed GUID must parse");
        assert_eq!(parsed, g);
        parsed
    }

    fn permute_by_key<T>(slice: &mut [T], mut key: u64) {
        for i in (1..slice.len()).rev() {
            key = ferraid_core::test_seed::splitmix64(key.wrapping_add(i as u64));
            let j = (key as usize) % (i + 1);
            slice.swap(i, j);
        }
    }

    #[derive(Debug, bolero::TypeGenerator)]
    enum AllowedTypeSpec {
        None,
        RolePrimary { case_mask: u16 },
        RoleSecondary { case_mask: u16 },
        ArbitraryGuid { guid_seed: u16, case_mask: u16 },
    }

    impl AllowedTypeSpec {
        fn build(&self, role: MemberRole) -> Option<String> {
            use crate::disk::gpt::{EFI_SYSTEM_TYPE_GUID, LINUX_FILESYSTEM_TYPE_GUID};
            match *self {
                Self::None => None,
                Self::RolePrimary { case_mask } => {
                    let raw = match role {
                        MemberRole::Data => LINUX_FILESYSTEM_TYPE_GUID,
                        MemberRole::Parity => FERRAID_PARITY_TYPE_GUID,
                    };
                    Some(mix_ascii_case(case_mask, raw))
                }
                Self::RoleSecondary { case_mask } => {
                    let raw = match role {
                        MemberRole::Data => EFI_SYSTEM_TYPE_GUID,
                        MemberRole::Parity => FERRAID_PARITY_TYPE_GUID,
                    };
                    Some(mix_ascii_case(case_mask, raw))
                }
                Self::ArbitraryGuid {
                    guid_seed,
                    case_mask,
                } => {
                    let s = make_nonzero_guid(0xA5, guid_seed).to_string();
                    Some(mix_ascii_case(case_mask, &s))
                }
            }
        }
    }

    #[derive(Debug, bolero::TypeGenerator)]
    enum DisallowedTypeSpec {
        RoleSpecific { case_mask: u16 },
        Meta { case_mask: u16 },
        Intent { case_mask: u16 },
    }

    impl DisallowedTypeSpec {
        fn build(&self, role: MemberRole) -> String {
            let (raw, case_mask) = match *self {
                Self::RoleSpecific { case_mask } => match role {
                    MemberRole::Data => (FERRAID_PARITY_TYPE_GUID, case_mask),
                    MemberRole::Parity => (FERRAID_META_TYPE_GUID, case_mask),
                },
                Self::Meta { case_mask } => (FERRAID_META_TYPE_GUID, case_mask),
                Self::Intent { case_mask } => (FERRAID_INTENT_TYPE_GUID, case_mask),
            };
            mix_ascii_case(case_mask, raw)
        }
    }

    #[derive(Debug, bolero::TypeGenerator)]
    enum ExtraBytesSpec {
        Exact,
        Plus1,
        Plus512,
        Plus4096,
        PlusMiB(#[generator(1..=16)] u64),
    }

    impl ExtraBytesSpec {
        fn bytes(&self) -> u64 {
            match *self {
                Self::Exact => 0,
                Self::Plus1 => 1,
                Self::Plus512 => 512,
                Self::Plus4096 => 4096,
                Self::PlusMiB(mib) => mib << 20,
            }
        }
    }

    #[derive(Debug, bolero::TypeGenerator)]
    enum ShrinkSpec {
        Minus1,
        Minus512,
        Minus4096,
        ZeroLen,
    }

    impl ShrinkSpec {
        fn shrink_len(&self, min_usable: u64) -> u64 {
            let delta = match *self {
                Self::Minus1 => 1,
                Self::Minus512 => 512,
                Self::Minus4096 => 4096,
                Self::ZeroLen => min_usable,
            };
            min_usable.saturating_sub(delta)
        }
    }

    #[derive(Debug, bolero::TypeGenerator)]
    struct CandVariant {
        allowed_type: AllowedTypeSpec,
        use_hyphenated: bool,
        guid_case_mask: u16,
    }

    #[derive(Debug, bolero::TypeGenerator)]
    enum MemberCandScenario {
        Valid {
            extra: ExtraBytesSpec,
            use_max_usable: bool,
            shadow_disallowed: Option<(DisallowedTypeSpec, bool, u16)>,
            cand: CandVariant,
            disk_guid_seed: u16,
            disk_guid_case_mask: u16,
        },
        Missing,
        Shrunk {
            first: (ShrinkSpec, CandVariant),
            second: Option<(ShrinkSpec, CandVariant)>,
        },
        Ambiguous {
            first: (bool, CandVariant),
            second: (bool, CandVariant),
            third: Option<(bool, CandVariant)>,
        },
        DisallowedOnly {
            disallowed_type: DisallowedTypeSpec,
            use_hyphenated: bool,
            guid_case_mask: u16,
        },
    }

    #[derive(Debug, bolero::TypeGenerator)]
    struct MemberSpec {
        scenario: MemberCandScenario,
        #[generator(1..=64)]
        usable_blocks: u64,
        is_failed: bool,
        guid_seed: u16,
    }

    #[derive(Debug, bolero::TypeGenerator)]
    enum DecoySpec {
        UnrelatedStale {
            guid_seed: u16,
            type_case_mask: u16,
        },
        WholeDiskWithVictimDiskGuid {
            victim_idx: u8,
            has_parent_dev_num: bool,
            case_mask: u16,
        },
        ZeroPartUuid,
    }

    #[derive(Debug, bolero::TypeGenerator)]
    struct IdentityBindCase {
        alias_pair: Option<(u8, u8)>,
        #[generator(bolero::produce::<Vec<MemberSpec>>().with().len(1usize..=6))]
        data_members: Vec<MemberSpec>,
        #[generator(bolero::produce::<Vec<MemberSpec>>().with().len(1usize..=3))]
        parity_members: Vec<MemberSpec>,
        #[generator(bolero::produce::<Vec<DecoySpec>>().with().len(0usize..=4))]
        decoys: Vec<DecoySpec>,
        perm_key_1: u16,
        perm_key_2: u16,
        array_guid_seed: u16,
    }

    #[test]
    fn prop_identity_bind_randomized_topology() {
        use crate::disk::gpt::LINUX_FILESYSTEM_TYPE_GUID;
        use ferraid_core::meta::{
            ARRAY_META_FORMAT_VERSION, ConfigPlacement, DEFAULT_IO_ALIGN, PayloadPartUuid,
            PoolGuid, PoolName,
        };
        use ferraid_core::parity::ParityKind;

        bolero::check!(name = "prop_identity_bind_randomized_topology")
            .with_type::<IdentityBindCase>()
            .with_iterations(256)
            .for_each(|case| {
                let d = case.data_members.len();
                let p = case.parity_members.len();
                let mut members = Vec::with_capacity(d + p);
                let mut scenarios: Vec<&MemberCandScenario> = Vec::with_capacity(d + p);

                for (i, spec) in case.data_members.iter().enumerate() {
                    let g = make_nonzero_guid((i as u8).wrapping_add(1), spec.guid_seed);
                    let pu = PayloadPartUuid::try_from(g).unwrap();
                    let usable = spec.usable_blocks * 4096;
                    let state = if spec.is_failed {
                        MemberState::Failed
                    } else {
                        MemberState::Ok
                    };
                    members.push(MemberMeta::new_data(
                        pu,
                        DataSlot::new(i as u8).unwrap(),
                        state,
                        usable,
                        None,
                    ));
                    scenarios.push(&spec.scenario);
                }

                for ((j, kind), spec) in ParityKind::ALL
                    .into_iter()
                    .take(p)
                    .enumerate()
                    .zip(&case.parity_members)
                {
                    let salt = ((d + j) as u8).wrapping_add(1);
                    let g = make_nonzero_guid(salt, spec.guid_seed);
                    let pu = PayloadPartUuid::try_from(g).unwrap();
                    let usable = spec.usable_blocks * 4096;
                    let state = if spec.is_failed {
                        MemberState::Failed
                    } else {
                        MemberState::Ok
                    };
                    members.push(MemberMeta::new_parity(
                        pu, kind, state, usable, j as u64, None, None,
                    ));
                    scenarios.push(&spec.scenario);
                }

                // Deliberately inject duplicate PayloadPartUuid across two distinct members
                // to exercise BindError::DuplicateCandidate across Data/Parity pairs.
                if let Some((raw_src, raw_dst)) = case.alias_pair
                    && members.len() >= 2
                {
                    let n = members.len();
                    let src = (raw_src as usize) % n;
                    let mut dst = (raw_dst as usize) % (n - 1);
                    if dst >= src {
                        dst += 1;
                    }
                    members[dst].part_uuid = members[src].part_uuid;
                }

                let meta = ArrayMeta {
                    format_version: ARRAY_META_FORMAT_VERSION,
                    config_placement: ConfigPlacement::OnDisk,
                    array_guid: PoolGuid::try_from(make_nonzero_guid(0xEE, case.array_guid_seed))
                        .unwrap(),
                    array_name: PoolName::new("idbind-prop").unwrap(),
                    region_size: 65536,
                    io_align: DEFAULT_IO_ALIGN,
                    members,
                };

                let mut candidates: Vec<CandidateDevice> = Vec::new();
                let mut next_minor: u32 = 1;
                let mut mk_cand = |len: u64,
                                   parent_dev_num: Option<DevNum>,
                                   part_uuid: Option<Guid>,
                                   gpt_type: Option<String>,
                                   disk_guid: Option<String>| {
                    let minor = next_minor;
                    next_minor += 1;
                    CandidateDevice {
                        path: PathBuf::from(format!("/dev/prop_part_{minor}")),
                        dev_len_bytes: len,
                        dev_num: (259, minor),
                        parent_dev_num,
                        part_uuid,
                        disk_guid,
                        gpt_type_guid: gpt_type,
                    }
                };

                // Generate candidates grouped by unique member part_uuid so aliased members
                // cleanly hit 1-candidate -> 2-members DuplicateCandidate.
                let mut handled_guids: BTreeSet<Guid> = BTreeSet::new();
                for (m, scenario) in meta.members.iter().zip(&scenarios) {
                    let g = m.part_uuid.as_guid();
                    if !handled_guids.insert(g) {
                        continue;
                    }
                    let max_usable = meta
                        .members
                        .iter()
                        .filter(|mm| mm.part_uuid.as_guid() == g)
                        .map(|mm| mm.usable_bytes)
                        .max()
                        .unwrap();
                    let min_usable = meta
                        .members
                        .iter()
                        .filter(|mm| mm.part_uuid.as_guid() == g)
                        .map(|mm| mm.usable_bytes)
                        .min()
                        .unwrap();

                    match scenario {
                        MemberCandScenario::Valid {
                            extra,
                            use_max_usable,
                            shadow_disallowed,
                            cand,
                            disk_guid_seed,
                            disk_guid_case_mask,
                        } => {
                            let base = if *use_max_usable {
                                max_usable
                            } else {
                                min_usable
                            };
                            let parsed_g =
                                parse_case_mixed_guid(cand.use_hyphenated, cand.guid_case_mask, g);
                            let tg = cand.allowed_type.build(m.role());
                            let dg_str = make_nonzero_guid(0x77, *disk_guid_seed).to_string();
                            let dg = Some(mix_ascii_case(*disk_guid_case_mask, &dg_str));
                            candidates.push(mk_cand(
                                base + extra.bytes(),
                                Some((259, 0)),
                                Some(parsed_g),
                                tg,
                                dg,
                            ));

                            // Optional disallowed-type shadow carrying the same part_uuid:
                            // role type guard must reject it without causing ambiguity.
                            if let Some((bad_spec, use_hyph, mask)) = shadow_disallowed {
                                let bad_tg = bad_spec.build(m.role());
                                candidates.push(mk_cand(
                                    max_usable + 4096,
                                    Some((259, 0)),
                                    Some(parse_case_mixed_guid(*use_hyph, *mask, g)),
                                    Some(bad_tg),
                                    None,
                                ));
                            }
                        }
                        MemberCandScenario::Missing => {}
                        MemberCandScenario::Shrunk { first, second } => {
                            for (shrink, cand) in std::iter::once(first).chain(second.iter()) {
                                let shrunk_len = shrink.shrink_len(min_usable);
                                let tg = cand.allowed_type.build(m.role());
                                candidates.push(mk_cand(
                                    shrunk_len,
                                    Some((259, 0)),
                                    Some(parse_case_mixed_guid(
                                        cand.use_hyphenated,
                                        cand.guid_case_mask,
                                        g,
                                    )),
                                    tg,
                                    None,
                                ));
                            }
                        }
                        MemberCandScenario::Ambiguous {
                            first,
                            second,
                            third,
                        } => {
                            for (extra_4k, cand) in [first, second].into_iter().chain(third.iter())
                            {
                                let extra = if *extra_4k { 4096 } else { 0 };
                                let tg = cand.allowed_type.build(m.role());
                                candidates.push(mk_cand(
                                    max_usable + extra,
                                    Some((259, 0)),
                                    Some(parse_case_mixed_guid(
                                        cand.use_hyphenated,
                                        cand.guid_case_mask,
                                        g,
                                    )),
                                    tg,
                                    None,
                                ));
                            }
                        }
                        MemberCandScenario::DisallowedOnly {
                            use_hyphenated,
                            guid_case_mask,
                            disallowed_type,
                        } => {
                            let bad_tg = disallowed_type.build(m.role());
                            candidates.push(mk_cand(
                                max_usable + 4096,
                                Some((259, 0)),
                                Some(parse_case_mixed_guid(*use_hyphenated, *guid_case_mask, g)),
                                Some(bad_tg),
                                None,
                            ));
                        }
                    }
                }

                // Stale / whole-disk / zero-GUID decoys (0..=4).
                for (di, decoy) in case.decoys.iter().enumerate() {
                    match decoy {
                        DecoySpec::UnrelatedStale {
                            guid_seed,
                            type_case_mask,
                        } => {
                            let stale_g = make_nonzero_guid(0xC0 | (di as u8), *guid_seed);
                            candidates.push(mk_cand(
                                64 << 20,
                                Some((259, 0)),
                                Some(stale_g),
                                Some(mix_ascii_case(*type_case_mask, LINUX_FILESYSTEM_TYPE_GUID)),
                                None,
                            ));
                        }
                        DecoySpec::WholeDiskWithVictimDiskGuid {
                            victim_idx,
                            case_mask,
                            has_parent_dev_num,
                        } => {
                            // Whole-disk candidate (part_uuid = None) carrying an active member's
                            // part_uuid as disk_guid -> must NEVER match by disk_guid.
                            let victim = meta.members[(*victim_idx as usize) % meta.members.len()]
                                .part_uuid
                                .as_guid();
                            let parent = has_parent_dev_num.then_some((259, 0));
                            candidates.push(mk_cand(
                                64 << 20,
                                parent,
                                None,
                                None,
                                Some(mix_ascii_case(*case_mask, &victim.to_string())),
                            ));
                        }
                        DecoySpec::ZeroPartUuid => {
                            // Explicit zero part_uuid -> must NEVER match.
                            candidates.push(mk_cand(
                                64 << 20,
                                Some((259, 0)),
                                Some(Guid::ZERO),
                                None,
                                None,
                            ));
                        }
                    }
                }

                permute_by_key(&mut candidates, u64::from(case.perm_key_1));
                let mut candidates_perm2 = candidates.clone();
                if case.perm_key_2 == case.perm_key_1 {
                    candidates_perm2.reverse();
                } else {
                    permute_by_key(&mut candidates_perm2, u64::from(case.perm_key_2));
                }

                let res = bind_array_members(&meta, &candidates);
                let res2 = bind_array_members(&meta, &candidates_perm2);

                // ---- Independent reference oracle over (meta.members, candidates) ----
                let disallowed = |role: MemberRole, tg: Option<&str>| -> bool {
                    let Some(t) = tg else { return false };
                    t.eq_ignore_ascii_case(FERRAID_META_TYPE_GUID)
                        || t.eq_ignore_ascii_case(FERRAID_INTENT_TYPE_GUID)
                        || (role == MemberRole::Data
                            && t.eq_ignore_ascii_case(FERRAID_PARITY_TYPE_GUID))
                };

                let mut exp_matches: Vec<Vec<usize>> = vec![Vec::new(); meta.members.len()];
                let mut exp_size_rejects: Vec<Vec<usize>> = vec![Vec::new(); meta.members.len()];
                let mut exp_cand_to_members: BTreeMap<usize, Vec<usize>> = BTreeMap::new();

                for (mi, m) in meta.members.iter().enumerate() {
                    for (ci, c) in candidates.iter().enumerate() {
                        if c.part_uuid != Some(m.part_uuid.as_guid())
                            || m.part_uuid.as_guid().is_zero()
                        {
                            continue;
                        }
                        if disallowed(m.role(), c.gpt_type_guid.as_deref()) {
                            continue;
                        }
                        if c.dev_len_bytes < m.usable_bytes {
                            exp_size_rejects[mi].push(ci);
                        } else {
                            exp_matches[mi].push(ci);
                            exp_cand_to_members.entry(ci).or_default().push(mi);
                        }
                    }
                }

                let mut exp_dup_members: BTreeSet<usize> = BTreeSet::new();
                let mut exp_dup_cands: BTreeMap<DevNum, BTreeSet<String>> = BTreeMap::new();
                for (&ci, mis) in &exp_cand_to_members {
                    if mis.len() >= 2 {
                        exp_dup_cands.insert(
                            candidates[ci].dev_num,
                            mis.iter().map(|&mi| meta.members[mi].label()).collect(),
                        );
                        exp_dup_members.extend(mis.iter().copied());
                    }
                }

                let mut exp_bindings: Vec<(Guid, String, DevNum)> = Vec::new();
                let mut exp_missing: Vec<(Guid, String)> = Vec::new();
                let mut exp_ambiguous: BTreeMap<String, BTreeSet<DevNum>> = BTreeMap::new();
                let mut exp_size_errs: BTreeMap<String, BTreeSet<(DevNum, u64)>> = BTreeMap::new();

                for (mi, m) in meta.members.iter().enumerate() {
                    if exp_dup_members.contains(&mi) {
                        continue;
                    }
                    let lbl = m.label();
                    if exp_matches[mi].len() >= 2 {
                        let set = exp_matches[mi]
                            .iter()
                            .map(|&ci| candidates[ci].dev_num)
                            .collect();
                        exp_ambiguous.insert(lbl, set);
                    } else if let Some(&ci) = exp_matches[mi].first() {
                        exp_bindings.push((m.part_uuid.as_guid(), lbl, candidates[ci].dev_num));
                    } else if !exp_size_rejects[mi].is_empty() {
                        let set = exp_size_rejects[mi]
                            .iter()
                            .map(|&ci| (candidates[ci].dev_num, m.usable_bytes))
                            .collect();
                        exp_size_errs.insert(lbl, set);
                    } else {
                        exp_missing.push((m.part_uuid.as_guid(), lbl));
                    }
                }

                // ---- Core safety invariants (zero misbinds, zero duplicates, exact size gate) ----
                let mut seen_bound_labels = BTreeSet::new();
                let mut seen_bound_devs = BTreeSet::new();
                for b in &res.bindings {
                    assert!(
                        seen_bound_labels.insert(b.member_label.clone()),
                        "duplicate bound member {}",
                        b.member_label
                    );
                    assert!(
                        seen_bound_devs.insert(b.candidate.dev_num),
                        "duplicate bound candidate {:?}",
                        b.candidate.dev_num
                    );
                    let m = meta
                        .members
                        .iter()
                        .find(|mm| mm.label() == b.member_label)
                        .expect("bound member exists in ArrayMeta");
                    assert_eq!(b.member_guid, m.part_uuid.as_guid());
                    assert_eq!(b.candidate.part_uuid, Some(m.part_uuid.as_guid()));
                    let guid_unique_in_meta = meta
                        .members
                        .iter()
                        .filter(|mm| mm.part_uuid.as_guid() == b.member_guid)
                        .count()
                        == 1;
                    if guid_unique_in_meta {
                        assert_eq!(res.binding_for(b.member_guid), Some(b));
                    } else {
                        assert!(res.binding_for(b.member_guid).is_some());
                    }
                    assert!(
                        b.candidate.dev_len_bytes >= m.usable_bytes,
                        "shrink-only size gate violated for {}",
                        b.member_label
                    );
                    assert!(
                        !disallowed(m.role(), b.candidate.gpt_type_guid.as_deref()),
                        "disallowed GPT type bound for {}",
                        b.member_label
                    );
                }

                // ---- Exact oracle equality ----
                let got_bindings: Vec<(Guid, String, DevNum)> = res
                    .bindings
                    .iter()
                    .map(|b| (b.member_guid, b.member_label.clone(), b.candidate.dev_num))
                    .collect();
                assert_eq!(got_bindings, exp_bindings, "bindings mismatch");
                assert_eq!(res.missing, exp_missing, "missing mismatch");

                let normalize_errors = |errors: &[BindError]| {
                    let mut dup_cands: BTreeMap<DevNum, BTreeSet<String>> = BTreeMap::new();
                    let mut ambiguous: BTreeMap<String, BTreeSet<DevNum>> = BTreeMap::new();
                    let mut size_errs: BTreeMap<String, BTreeSet<(DevNum, u64)>> = BTreeMap::new();
                    for err in errors {
                        match err {
                            BindError::DuplicateCandidate { candidate, members } => {
                                assert!(members.len() >= 2);
                                let labels: BTreeSet<String> =
                                    members.iter().map(|(_, lbl)| lbl.clone()).collect();
                                assert!(
                                    dup_cands.insert(candidate.dev_num, labels).is_none(),
                                    "duplicate DuplicateCandidate entry"
                                );
                            }
                            BindError::AmbiguousMember {
                                member_label,
                                candidates: amb_cands,
                                ..
                            } => {
                                assert!(amb_cands.len() >= 2);
                                assert!(
                                    ambiguous
                                        .insert(
                                            member_label.clone(),
                                            amb_cands.iter().map(|c| c.dev_num).collect(),
                                        )
                                        .is_none(),
                                    "duplicate AmbiguousMember entry"
                                );
                            }
                            BindError::SizeMismatch {
                                member_label,
                                required_end,
                                candidate,
                                ..
                            } => {
                                assert!(candidate.dev_len_bytes < *required_end);
                                size_errs
                                    .entry(member_label.clone())
                                    .or_default()
                                    .insert((candidate.dev_num, *required_end));
                            }
                        }
                    }
                    (dup_cands, ambiguous, size_errs)
                };

                let (got_dup_cands, got_ambiguous, got_size_errs) = normalize_errors(&res.errors);
                let got_dup_member_labels: BTreeSet<String> = got_dup_cands
                    .values()
                    .flat_map(|s| s.iter().cloned())
                    .collect();

                assert_eq!(
                    got_dup_cands, exp_dup_cands,
                    "DuplicateCandidate map mismatch"
                );
                assert_eq!(got_ambiguous, exp_ambiguous, "AmbiguousMember map mismatch");
                assert_eq!(got_size_errs, exp_size_errs, "SizeMismatch map mismatch");

                // Exact partition: every member label appears in exactly one outcome bucket.
                for m in &meta.members {
                    let lbl = m.label();
                    let buckets = usize::from(seen_bound_labels.contains(&lbl))
                        + usize::from(res.missing.iter().any(|(_, l)| l == &lbl))
                        + usize::from(got_dup_member_labels.contains(&lbl))
                        + usize::from(got_ambiguous.contains_key(&lbl))
                        + usize::from(got_size_errs.contains_key(&lbl));
                    assert_eq!(buckets, 1, "member {lbl} appeared in {buckets} buckets");
                }

                // ---- Candidate-permutation invariance ----
                assert_eq!(res.is_ok(), res2.is_ok());
                let got_bindings2: Vec<(Guid, String, DevNum)> = res2
                    .bindings
                    .iter()
                    .map(|b| (b.member_guid, b.member_label.clone(), b.candidate.dev_num))
                    .collect();
                assert_eq!(
                    got_bindings, got_bindings2,
                    "bindings not permutation-invariant"
                );
                assert_eq!(
                    res.missing, res2.missing,
                    "missing not permutation-invariant"
                );
                let (got_dup_cands2, got_ambiguous2, got_size_errs2) =
                    normalize_errors(&res2.errors);
                assert_eq!(
                    (got_dup_cands, got_ambiguous, got_size_errs),
                    (got_dup_cands2, got_ambiguous2, got_size_errs2),
                    "normalized error maps not permutation-invariant"
                );
            });
    }
}
