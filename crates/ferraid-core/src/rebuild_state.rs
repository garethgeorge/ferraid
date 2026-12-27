//! Off-array rebuild checkpoint and `(parity_epoch, clean_pause)` fencing.
//!
//! Tracks an active or paused disk replacement in `<intent_dir>/<pool_id>/rebuild.state`
//! as a single [`SealedPage`] (4096 bytes) instead of mutating cluster configuration on every
//! checkpoint. On restart, [`compute_resume_plan`] fences rebuild resumption for both
//! `MemberRole::Data` and `MemberRole::Parity` against `clean_pause` and pre-recovery
//! healthy parity dirty regions (plus `parity_epoch` for parity spares) so crashed rebuilds
//! that accepted live guest writes never retain stale stripes below `cursor_granule`.

use core::mem::{align_of, size_of};

use zerocopy::little_endian::{U32, U64};
use zerocopy::{FromBytes, Immutable, IntoBytes, KnownLayout};

use crate::format::sealed::{
    FORMAT_MAGIC, FORMAT_VERSION, PAGE_SIZE, PageRole, SEALED_BODY_LEN, SealedPage, SealedRecord,
    check_common_header, is_all_zero,
};
use crate::meta::{IntentPartUuid, MemberRole, MetaPartUuid, PayloadPartUuid, PoolGuid};

const MEMBER_ROLE_DATA: u8 = 0;
const MEMBER_ROLE_PARITY: u8 = 1;

/// On-disk/on-host sealed page body for `rebuild.state` (4080 bytes before the 16-byte [`SealedPage`] trailer).
#[derive(Debug, FromBytes, IntoBytes, Immutable, KnownLayout, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct RebuildStatePage {
    pub magic: [u8; 8],
    pub format_version: U32,
    pub role: u8,
    pub member_role: u8,
    pub clean_pause: u8,
    pub reserved0: u8,
    pub array_guid: [u8; 16],
    pub old_part_uuid: [u8; 16],
    pub new_part_uuid: [u8; 16],
    pub new_meta_part_uuid: [u8; 16],
    pub new_intent_part_uuid: [u8; 16],
    pub cursor_granule: U64,
    pub parity_epoch: U64,
    pub reserved_tail: [u8; 3968],
}

const _: () = assert!(size_of::<RebuildStatePage>() == SEALED_BODY_LEN);
const _: () = assert!(align_of::<RebuildStatePage>() == 1);

/// Domain representation of a persisted off-array rebuild checkpoint.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RebuildState {
    pub array_guid: PoolGuid,
    pub member_role: MemberRole,
    pub clean_pause: bool,
    pub old_part_uuid: PayloadPartUuid,
    pub new_part_uuid: PayloadPartUuid,
    pub new_meta_part_uuid: Option<MetaPartUuid>,
    pub new_intent_part_uuid: Option<IntentPartUuid>,
    pub cursor_granule: u64,
    pub parity_epoch: u64,
}

impl RebuildState {
    /// Convert to the little-endian wire layout for sealing.
    pub fn to_wire(&self) -> RebuildStatePage {
        let member_role = match self.member_role {
            MemberRole::Data => MEMBER_ROLE_DATA,
            MemberRole::Parity => MEMBER_ROLE_PARITY,
        };
        RebuildStatePage {
            magic: FORMAT_MAGIC,
            format_version: U32::new(FORMAT_VERSION),
            role: PageRole::RebuildState as u8,
            member_role,
            clean_pause: u8::from(self.clean_pause),
            reserved0: 0,
            array_guid: *self.array_guid.as_bytes(),
            old_part_uuid: *self.old_part_uuid.as_bytes(),
            new_part_uuid: *self.new_part_uuid.as_bytes(),
            new_meta_part_uuid: self.new_meta_part_uuid.map_or([0u8; 16], |u| *u.as_bytes()),
            new_intent_part_uuid: self
                .new_intent_part_uuid
                .map_or([0u8; 16], |u| *u.as_bytes()),
            cursor_granule: U64::new(self.cursor_granule),
            parity_epoch: U64::new(self.parity_epoch),
            reserved_tail: [0u8; 3968],
        }
    }

    /// Decode and validate a wire page body (checking magic, version, role,
    /// zeroed reserved fields, valid discriminants, and non-zero
    /// `array_guid`/`old_part_uuid`/`new_part_uuid`).
    pub fn try_from_wire(wire: &RebuildStatePage) -> Option<Self> {
        if !check_common_header(
            wire.magic,
            wire.format_version.get(),
            wire.role,
            PageRole::RebuildState,
        ) || wire.reserved0 != 0
            || !is_all_zero(&wire.reserved_tail)
        {
            return None;
        }
        let array_guid = PoolGuid::try_from_bytes(wire.array_guid)?;
        let old_part_uuid = PayloadPartUuid::try_from_bytes(wire.old_part_uuid)?;
        let new_part_uuid = PayloadPartUuid::try_from_bytes(wire.new_part_uuid)?;
        let new_meta_part_uuid = MetaPartUuid::try_from_bytes(wire.new_meta_part_uuid);
        let new_intent_part_uuid = IntentPartUuid::try_from_bytes(wire.new_intent_part_uuid);
        let member_role = match wire.member_role {
            MEMBER_ROLE_DATA => MemberRole::Data,
            MEMBER_ROLE_PARITY => MemberRole::Parity,
            _ => return None,
        };
        let clean_pause = match wire.clean_pause {
            0 => false,
            1 => true,
            _ => return None,
        };
        Some(Self {
            array_guid,
            member_role,
            clean_pause,
            old_part_uuid,
            new_part_uuid,
            new_meta_part_uuid,
            new_intent_part_uuid,
            cursor_granule: wire.cursor_granule.get(),
            parity_epoch: wire.parity_epoch.get(),
        })
    }

    /// Serialize and seal into a 4096-byte page ready to write atomically.
    pub fn encode_page(&self) -> [u8; PAGE_SIZE] {
        SealedPage::seal_to_bytes(&self.to_wire())
    }

    /// Verify checksum/magic/version/reserved/GUID/fields and decode a
    /// 4096-byte sealed page.
    pub fn decode_page(buf: &[u8]) -> Option<Self> {
        <Self as SealedRecord>::decode_page(buf, ())
    }
}

impl SealedRecord for RebuildState {
    type Wire = RebuildStatePage;
    type Context = ();
    const ROLE: PageRole = PageRole::RebuildState;

    fn parse_wire(wire: &RebuildStatePage, _ctx: ()) -> Option<Self> {
        Self::try_from_wire(wire)
    }
}

/// Boot-time plan computed from `rebuild.state` and array/intent state.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RebuildResumeDecision {
    /// Checkpoint does not match an active failed member (stale/corrupt); discard it.
    Invalid,
    /// Rebuild must restart from granule 0.
    RestartFromZero,
    /// Resume directly at `cursor_granule` without pre-sweep.
    ResumeAt(u64),
    /// Recompute all granules in `regions` (dirty below `cursor_granule`) onto the
    /// rebuilding spare before resuming linear rebuild from `cursor_granule`.
    RecomputeRegionsThenResume {
        regions: Vec<u64>,
        cursor_granule: u64,
    },
}

/// Fence `state` against current array state and pre-recovery parity dirty regions.
pub fn compute_resume_plan(
    state: &RebuildState,
    member_role: MemberRole,
    member_is_failed: bool,
    current_parity_epoch: u64,
    boot_dirty_regions: Option<&[u64]>,
    granules_per_region: u64,
) -> RebuildResumeDecision {
    if !member_is_failed || state.member_role != member_role {
        return RebuildResumeDecision::Invalid;
    }
    if member_role == MemberRole::Parity && state.parity_epoch != current_parity_epoch {
        return RebuildResumeDecision::RestartFromZero;
    }
    if state.clean_pause {
        return RebuildResumeDecision::ResumeAt(state.cursor_granule);
    }
    let Some(dirty) = boot_dirty_regions else {
        return RebuildResumeDecision::RestartFromZero;
    };
    if granules_per_region == 0 {
        return RebuildResumeDecision::RestartFromZero;
    }
    let mut regions: Vec<u64> = dirty
        .iter()
        .copied()
        .filter(|&r| r.saturating_mul(granules_per_region) < state.cursor_granule)
        .collect();
    regions.sort_unstable();
    regions.dedup();
    if regions.is_empty() {
        RebuildResumeDecision::ResumeAt(state.cursor_granule)
    } else {
        RebuildResumeDecision::RecomputeRegionsThenResume {
            regions,
            cursor_granule: state.cursor_granule,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_state(member_role: MemberRole, clean_pause: bool) -> RebuildState {
        RebuildState {
            array_guid: PoolGuid::from_bytes([0x11; 16]).unwrap(),
            member_role,
            clean_pause,
            old_part_uuid: PayloadPartUuid::from_bytes([0x22; 16]).unwrap(),
            new_part_uuid: PayloadPartUuid::from_bytes([0x33; 16]).unwrap(),
            new_meta_part_uuid: Some(MetaPartUuid::from_bytes([0x44; 16]).unwrap()),
            new_intent_part_uuid: Some(IntentPartUuid::from_bytes([0x55; 16]).unwrap()),
            cursor_granule: 150,
            parity_epoch: 7,
        }
    }

    #[test]
    fn roundtrip_and_single_bit_flip_rejection() {
        let state = sample_state(MemberRole::Parity, true);
        let page = state.encode_page();
        assert_eq!(RebuildState::decode_page(&page), Some(state.clone()));
        assert_eq!(RebuildState::decode_page(&page[..PAGE_SIZE - 1]), None);

        // Every single bit in all 4096 bytes must fail authentication when flipped.
        for byte_idx in 0..PAGE_SIZE {
            for bit in 0..8 {
                let mut corrupted = page;
                corrupted[byte_idx] ^= 1u8 << bit;
                assert!(
                    RebuildState::decode_page(&corrupted).is_none(),
                    "corrupted byte {byte_idx} bit {bit} accepted"
                );
            }
        }
    }

    #[test]
    fn rejects_invalid_header_fields() {
        let base = sample_state(MemberRole::Data, false).to_wire();

        let mut bad_magic = base;
        bad_magic.magic[0] ^= 0xff;
        assert!(RebuildState::try_from_wire(&bad_magic).is_none());

        let mut bad_ver = base;
        bad_ver.format_version = U32::new(FORMAT_VERSION + 1);
        assert!(RebuildState::try_from_wire(&bad_ver).is_none());

        let mut bad_role = base;
        bad_role.role = bad_role.role.wrapping_add(1);
        assert!(RebuildState::try_from_wire(&bad_role).is_none());

        let mut bad_member_role = base;
        bad_member_role.member_role = 2;
        assert!(RebuildState::try_from_wire(&bad_member_role).is_none());

        let mut bad_clean_pause = base;
        bad_clean_pause.clean_pause = 2;
        assert!(RebuildState::try_from_wire(&bad_clean_pause).is_none());

        // Non-zero reserved0 or any non-zero byte in reserved_tail must be rejected
        // even when validly sealed with XXH3-128.
        let mut bad_res0 = base;
        bad_res0.reserved0 = 1;
        assert!(RebuildState::decode_page(&SealedPage::seal_to_bytes(&bad_res0)).is_none());

        for idx in [0usize, 1024, base.reserved_tail.len() - 1] {
            let mut bad_tail = base;
            bad_tail.reserved_tail[idx] = 0x01;
            assert!(
                RebuildState::decode_page(&SealedPage::seal_to_bytes(&bad_tail)).is_none(),
                "non-zero reserved_tail[{idx}] must be rejected"
            );
        }

        // Zero array_guid, old_part_uuid, or new_part_uuid must be rejected.
        let mut zero_array = base;
        zero_array.array_guid = [0u8; 16];
        assert!(RebuildState::decode_page(&SealedPage::seal_to_bytes(&zero_array)).is_none());

        let mut zero_old = base;
        zero_old.old_part_uuid = [0u8; 16];
        assert!(RebuildState::decode_page(&SealedPage::seal_to_bytes(&zero_old)).is_none());

        let mut zero_new = base;
        zero_new.new_part_uuid = [0u8; 16];
        assert!(RebuildState::decode_page(&SealedPage::seal_to_bytes(&zero_new)).is_none());

        // Optional meta/intent UUIDs MAY be zero (host-only / external intent).
        let mut opt_zero = base;
        opt_zero.new_meta_part_uuid = [0u8; 16];
        opt_zero.new_intent_part_uuid = [0u8; 16];
        let dec = RebuildState::decode_page(&SealedPage::seal_to_bytes(&opt_zero))
            .expect("zero optional meta/intent UUIDs remain valid");
        assert_eq!(dec.new_meta_part_uuid, None);
        assert_eq!(dec.new_intent_part_uuid, None);
        assert_eq!(size_of::<RebuildStatePage>(), SEALED_BODY_LEN);
    }

    #[test]
    fn compute_resume_plan_covers_all_fencing_branches() {
        let dirty_data = sample_state(MemberRole::Data, false);
        assert_eq!(
            compute_resume_plan(&dirty_data, MemberRole::Data, false, 7, None, 64),
            RebuildResumeDecision::Invalid
        );
        assert_eq!(
            compute_resume_plan(&dirty_data, MemberRole::Parity, true, 7, None, 64),
            RebuildResumeDecision::Invalid
        );
        // Clean pause on Data resumes directly regardless of parity_epoch or dirty regions.
        let clean_data = sample_state(MemberRole::Data, true);
        assert_eq!(
            compute_resume_plan(&clean_data, MemberRole::Data, true, 99, Some(&[0, 1]), 64),
            RebuildResumeDecision::ResumeAt(150)
        );
        // Unclean crash on Data without witness regions restarts from zero.
        assert_eq!(
            compute_resume_plan(&dirty_data, MemberRole::Data, true, 99, None, 64),
            RebuildResumeDecision::RestartFromZero
        );
        // Unclean crash on Data with witness regions ignores parity_epoch and
        // recomputes dirty regions below cursor_granule (150).
        assert_eq!(
            compute_resume_plan(
                &dirty_data,
                MemberRole::Data,
                true,
                99,
                Some(&[3, 1, 2, 1, 0]),
                64,
            ),
            RebuildResumeDecision::RecomputeRegionsThenResume {
                regions: vec![0, 1, 2],
                cursor_granule: 150,
            }
        );
        // Unclean crash on Data with witness regions all >= cursor_granule resumes directly.
        assert_eq!(
            compute_resume_plan(&dirty_data, MemberRole::Data, true, 99, Some(&[3, 4]), 64),
            RebuildResumeDecision::ResumeAt(150)
        );

        let dirty_parity = sample_state(MemberRole::Parity, false);
        // Epoch mismatch forces full restart from zero for Parity.
        assert_eq!(
            compute_resume_plan(&dirty_parity, MemberRole::Parity, true, 8, Some(&[0]), 64),
            RebuildResumeDecision::RestartFromZero
        );
        // Clean pause resumes directly without pre-sweep.
        let clean_parity = sample_state(MemberRole::Parity, true);
        assert_eq!(
            compute_resume_plan(
                &clean_parity,
                MemberRole::Parity,
                true,
                7,
                Some(&[0, 1]),
                64
            ),
            RebuildResumeDecision::ResumeAt(150)
        );
        // Crash (`!clean_pause`) without witness regions restarts from zero.
        assert_eq!(
            compute_resume_plan(&dirty_parity, MemberRole::Parity, true, 7, None, 64),
            RebuildResumeDecision::RestartFromZero
        );
        // Crash with witness dirty regions recomputes only regions below cursor_granule (150):
        // region 0 -> [0..64), region 1 -> [64..128), region 2 -> [128..192) => starts at 128 < 150!
        // region 3 -> [192..256) >= 150 => excluded.
        assert_eq!(
            compute_resume_plan(
                &dirty_parity,
                MemberRole::Parity,
                true,
                7,
                Some(&[3, 1, 2, 1, 0]),
                64,
            ),
            RebuildResumeDecision::RecomputeRegionsThenResume {
                regions: vec![0, 1, 2],
                cursor_granule: 150,
            }
        );
        // Witness regions all >= cursor_granule => direct resume.
        assert_eq!(
            compute_resume_plan(
                &dirty_parity,
                MemberRole::Parity,
                true,
                7,
                Some(&[3, 4]),
                64,
            ),
            RebuildResumeDecision::ResumeAt(150)
        );
    }

    #[test]
    fn prop_compute_resume_plan_invariants() {
        type DirtyInput = Option<Vec<(u8, u64)>>;
        type Case = (
            bool,       // state_is_parity
            bool,       // member_is_parity
            bool,       // member_is_failed
            bool,       // clean_pause
            bool,       // same_epoch
            (u8, u64),  // cursor selector + raw
            u64,        // state_epoch
            u64,        // mismatch_epoch
            (u8, u64),  // granules_per_region selector + raw
            DirtyInput, // dirty regions (selector + raw)
        );
        bolero::check!(name = "prop_compute_resume_plan_invariants")
            .with_type::<Case>()
            .for_each(
                |(
                    state_is_parity,
                    member_is_parity,
                    member_is_failed,
                    clean_pause,
                    same_epoch,
                    (cursor_sel, cursor_raw),
                    state_epoch,
                    mismatch_epoch,
                    (gpr_sel, gpr_raw),
                    dirty_opt,
                )| {
                    let cursor_granule = match cursor_sel {
                        0..=191 => cursor_raw % 513,
                        192..=223 => u64::MAX,
                        _ => *cursor_raw,
                    };
                    let current_epoch = if *same_epoch {
                        *state_epoch
                    } else if *mismatch_epoch == *state_epoch {
                        state_epoch.wrapping_add(1)
                    } else {
                        *mismatch_epoch
                    };
                    let granules_per_region = match gpr_sel {
                        0..=31 => 0,
                        32..=207 => (gpr_raw % 64) + 1,
                        208..=231 => u64::MAX,
                        _ => *gpr_raw,
                    };
                    let dirty_vec: Option<Vec<u64>> = dirty_opt.as_ref().map(|items| {
                        items
                            .iter()
                            .map(|(sel, raw)| match sel {
                                0..=191 => raw % 32,
                                192..=223 => u64::MAX,
                                _ => *raw,
                            })
                            .collect()
                    });

                    let state_role = if *state_is_parity {
                        MemberRole::Parity
                    } else {
                        MemberRole::Data
                    };
                    let member_role = if *member_is_parity {
                        MemberRole::Parity
                    } else {
                        MemberRole::Data
                    };
                    let state = RebuildState {
                        array_guid: PoolGuid::from_bytes([0x11; 16]).unwrap(),
                        member_role: state_role,
                        clean_pause: *clean_pause,
                        old_part_uuid: PayloadPartUuid::from_bytes([0x22; 16]).unwrap(),
                        new_part_uuid: PayloadPartUuid::from_bytes([0x33; 16]).unwrap(),
                        new_meta_part_uuid: None,
                        new_intent_part_uuid: None,
                        cursor_granule,
                        parity_epoch: *state_epoch,
                    };
                    let dirty_slice = dirty_vec.as_deref();
                    let decision = compute_resume_plan(
                        &state,
                        member_role,
                        *member_is_failed,
                        current_epoch,
                        dirty_slice,
                        granules_per_region,
                    );

                    // Invalid iff member is not failed or role mismatches.
                    if !*member_is_failed || state_role != member_role {
                        assert_eq!(decision, RebuildResumeDecision::Invalid);
                        return;
                    }
                    assert_ne!(decision, RebuildResumeDecision::Invalid);

                    // Parity rebuild fences on epoch mismatch; both Data and Parity
                    // fence on clean_pause, witness availability, and dirty regions.
                    if member_role == MemberRole::Parity && *state_epoch != current_epoch {
                        assert_eq!(decision, RebuildResumeDecision::RestartFromZero);
                        return;
                    }
                    if *clean_pause {
                        assert_eq!(decision, RebuildResumeDecision::ResumeAt(cursor_granule));
                        return;
                    }
                    let Some(dirty) = dirty_slice else {
                        assert_eq!(decision, RebuildResumeDecision::RestartFromZero);
                        return;
                    };
                    if granules_per_region == 0 {
                        assert_eq!(decision, RebuildResumeDecision::RestartFromZero);
                        return;
                    }

                    let expected: Vec<u64> = {
                        let mut v: Vec<u64> = dirty
                            .iter()
                            .copied()
                            .filter(|&r| r.saturating_mul(granules_per_region) < cursor_granule)
                            .collect();
                        v.sort_unstable();
                        v.dedup();
                        v
                    };
                    match decision {
                        RebuildResumeDecision::ResumeAt(c) => {
                            assert_eq!(c, cursor_granule);
                            assert!(expected.is_empty());
                        }
                        RebuildResumeDecision::RecomputeRegionsThenResume {
                            regions,
                            cursor_granule: c,
                        } => {
                            assert_eq!(c, cursor_granule);
                            assert!(!regions.is_empty());
                            assert!(regions.windows(2).all(|w| w[0] < w[1]));
                            assert!(regions.iter().all(|&r| {
                                r.saturating_mul(granules_per_region) < cursor_granule
                            }));
                            assert_eq!(regions, expected);
                        }
                        other => panic!("unexpected resume decision: {other:?}"),
                    }
                },
            );
    }
}
