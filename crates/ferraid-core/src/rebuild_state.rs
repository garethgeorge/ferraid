//! Off-array rebuild checkpoint and `(parity_epoch, clean_pause)` fencing.
//!
//! Tracks an active or paused disk replacement in `<intent_dir>/<pool_id>/rebuild.state`
//! as a single [`SealedPage`] (4096 bytes) instead of mutating cluster configuration on every
//! checkpoint. On restart, [`compute_resume_plan`] fences rebuild resumption for both
//! `MemberRole::Data` and `MemberRole::Parity` against `clean_pause` and pre-recovery
//! healthy parity dirty regions (plus `parity_epoch` for parity spares) so crashed rebuilds
//! that accepted live guest writes never retain stale stripes below `cursor_bytes`.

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
    pub cursor_bytes: U64,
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
    /// Byte offset checkpoint (aligned to `io_align` in production; independent
    /// of internal sweep chunk sizing).
    pub cursor_bytes: u64,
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
            cursor_bytes: U64::new(self.cursor_bytes),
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
            cursor_bytes: wire.cursor_bytes.get(),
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
    /// Rebuild must restart from byte offset 0.
    RestartFromZero,
    /// Resume directly at `cursor_bytes` without pre-sweep.
    ResumeAt(u64),
    /// Recompute every stripe in `regions` (dirty below `cursor_bytes`) onto the
    /// rebuilding spare before resuming linear rebuild from `cursor_bytes`.
    RecomputeRegionsThenResume {
        regions: Vec<u64>,
        cursor_bytes: u64,
    },
}

/// Fence `state` against current array state and pre-recovery parity dirty regions.
pub fn compute_resume_plan(
    state: &RebuildState,
    member_role: MemberRole,
    member_is_failed: bool,
    current_parity_epoch: u64,
    boot_dirty_regions: Option<&[u64]>,
    region_size: u64,
) -> RebuildResumeDecision {
    if !member_is_failed || state.member_role != member_role {
        return RebuildResumeDecision::Invalid;
    }
    if member_role == MemberRole::Parity && state.parity_epoch != current_parity_epoch {
        return RebuildResumeDecision::RestartFromZero;
    }
    if state.clean_pause {
        return RebuildResumeDecision::ResumeAt(state.cursor_bytes);
    }
    let Some(dirty) = boot_dirty_regions else {
        return RebuildResumeDecision::RestartFromZero;
    };
    if region_size == 0 {
        return RebuildResumeDecision::RestartFromZero;
    }
    let mut regions: Vec<u64> = dirty
        .iter()
        .copied()
        .filter(|&r| r.saturating_mul(region_size) < state.cursor_bytes)
        .collect();
    regions.sort_unstable();
    regions.dedup();
    if regions.is_empty() {
        RebuildResumeDecision::ResumeAt(state.cursor_bytes)
    } else {
        RebuildResumeDecision::RecomputeRegionsThenResume {
            regions,
            cursor_bytes: state.cursor_bytes,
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
            cursor_bytes: 150 * 4096,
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
        let region_size = 64 * 4096; // 256 KiB
        let cursor = 150 * 4096; // 600 KiB: inside region 2 [512 KiB..768 KiB)
        let dirty_data = sample_state(MemberRole::Data, false);
        assert_eq!(
            compute_resume_plan(&dirty_data, MemberRole::Data, false, 7, None, region_size),
            RebuildResumeDecision::Invalid
        );
        assert_eq!(
            compute_resume_plan(&dirty_data, MemberRole::Parity, true, 7, None, region_size),
            RebuildResumeDecision::Invalid
        );
        // Clean pause on Data resumes directly regardless of parity_epoch or dirty regions.
        let clean_data = sample_state(MemberRole::Data, true);
        assert_eq!(
            compute_resume_plan(
                &clean_data,
                MemberRole::Data,
                true,
                99,
                Some(&[0, 1]),
                region_size,
            ),
            RebuildResumeDecision::ResumeAt(cursor)
        );
        // Unclean crash on Data without witness regions restarts from zero.
        assert_eq!(
            compute_resume_plan(&dirty_data, MemberRole::Data, true, 99, None, region_size),
            RebuildResumeDecision::RestartFromZero
        );
        // Unclean crash on Data with witness regions ignores parity_epoch and
        // recomputes dirty regions below cursor_bytes (600 KiB).
        assert_eq!(
            compute_resume_plan(
                &dirty_data,
                MemberRole::Data,
                true,
                99,
                Some(&[3, 1, 2, 1, 0]),
                region_size,
            ),
            RebuildResumeDecision::RecomputeRegionsThenResume {
                regions: vec![0, 1, 2],
                cursor_bytes: cursor,
            }
        );
        // Unclean crash on Data with witness regions all >= cursor_bytes resumes directly.
        assert_eq!(
            compute_resume_plan(
                &dirty_data,
                MemberRole::Data,
                true,
                99,
                Some(&[3, 4]),
                region_size,
            ),
            RebuildResumeDecision::ResumeAt(cursor)
        );

        let dirty_parity = sample_state(MemberRole::Parity, false);
        // Epoch mismatch forces full restart from zero for Parity.
        assert_eq!(
            compute_resume_plan(
                &dirty_parity,
                MemberRole::Parity,
                true,
                8,
                Some(&[0]),
                region_size,
            ),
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
                region_size,
            ),
            RebuildResumeDecision::ResumeAt(cursor)
        );
        // Crash (`!clean_pause`) without witness regions restarts from zero.
        assert_eq!(
            compute_resume_plan(
                &dirty_parity,
                MemberRole::Parity,
                true,
                7,
                None,
                region_size
            ),
            RebuildResumeDecision::RestartFromZero
        );
        // Crash with witness dirty regions recomputes only regions below cursor_bytes (600 KiB):
        // region 0 -> [0..256 KiB), region 1 -> [256..512 KiB), region 2 -> [512..768 KiB) => starts at 512 KiB < 600 KiB!
        // region 3 -> [768..1024 KiB) >= 600 KiB => excluded.
        assert_eq!(
            compute_resume_plan(
                &dirty_parity,
                MemberRole::Parity,
                true,
                7,
                Some(&[3, 1, 2, 1, 0]),
                region_size,
            ),
            RebuildResumeDecision::RecomputeRegionsThenResume {
                regions: vec![0, 1, 2],
                cursor_bytes: cursor,
            }
        );
        // Witness regions all >= cursor_bytes => direct resume.
        assert_eq!(
            compute_resume_plan(
                &dirty_parity,
                MemberRole::Parity,
                true,
                7,
                Some(&[3, 4]),
                region_size,
            ),
            RebuildResumeDecision::ResumeAt(cursor)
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
            (u8, u64),  // cursor_bytes selector + raw
            u64,        // state_epoch
            u64,        // mismatch_epoch
            (u8, u64),  // region_size selector + raw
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
                    (rsize_sel, rsize_raw),
                    dirty_opt,
                )| {
                    let cursor_bytes = match cursor_sel {
                        0..=191 => (cursor_raw % 513) * 4096,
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
                    let region_size = match rsize_sel {
                        0..=31 => 0,
                        32..=207 => ((rsize_raw % 64) + 1) * 4096,
                        208..=231 => u64::MAX,
                        _ => *rsize_raw,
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
                        cursor_bytes,
                        parity_epoch: *state_epoch,
                    };
                    let dirty_slice = dirty_vec.as_deref();
                    let decision = compute_resume_plan(
                        &state,
                        member_role,
                        *member_is_failed,
                        current_epoch,
                        dirty_slice,
                        region_size,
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
                        assert_eq!(decision, RebuildResumeDecision::ResumeAt(cursor_bytes));
                        return;
                    }
                    let Some(dirty) = dirty_slice else {
                        assert_eq!(decision, RebuildResumeDecision::RestartFromZero);
                        return;
                    };
                    if region_size == 0 {
                        assert_eq!(decision, RebuildResumeDecision::RestartFromZero);
                        return;
                    }

                    let expected: Vec<u64> = {
                        let mut v: Vec<u64> = dirty
                            .iter()
                            .copied()
                            .filter(|&r| r.saturating_mul(region_size) < cursor_bytes)
                            .collect();
                        v.sort_unstable();
                        v.dedup();
                        v
                    };
                    match decision {
                        RebuildResumeDecision::ResumeAt(c) => {
                            assert_eq!(c, cursor_bytes);
                            assert!(expected.is_empty());
                        }
                        RebuildResumeDecision::RecomputeRegionsThenResume {
                            regions,
                            cursor_bytes: c,
                        } => {
                            assert_eq!(c, cursor_bytes);
                            assert!(!regions.is_empty());
                            assert!(regions.windows(2).all(|w| w[0] < w[1]));
                            assert!(
                                regions
                                    .iter()
                                    .all(|&r| { r.saturating_mul(region_size) < cursor_bytes })
                            );
                            assert_eq!(regions, expected);
                        }
                        other => panic!("unexpected resume decision: {other:?}"),
                    }
                },
            );
    }
}
