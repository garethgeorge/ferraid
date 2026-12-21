//! Shared dedicated GPT intent-partition (`FERRAID_INTENT_TYPE_GUID`)
//! resolution and ownership verification.
//!
//! Used by both pool assembly ([`crate::disk::assemble`]) and live parity
//! replacement ([`crate::coordinator::replace`]) so GPT type verification,
//! `if is_block` kernel-partition checks, `OnDisk` vs `External` locality
//! classification, and `IntentHeaderPage::parity_part_uuid` ownership checks
//! exist in exactly one place.

use std::fs::File;
use std::path::{Path, PathBuf};

use anyhow::{Result, bail};
use ferraid_core::array::IntentLocation;
use ferraid_core::blockdev::AlignedBuf;
use ferraid_core::format::sealed::{FORMAT_MAGIC, FORMAT_VERSION, PAGE_SIZE, PageRole, SealedPage};
use ferraid_core::intent::IntentHeaderPage;
use ferraid_core::meta::{Guid, IntentPartUuid, PayloadPartUuid};

use crate::disk::device::{
    DEFAULT_PARTUUID_DIR, DeviceKey, KernelPartVerifyError, device_key_for, read_aligned_at,
    resolve_parent_dev_num, verified_kernel_partition,
};
use crate::disk::gpt::{
    FERRAID_INTENT_TYPE_GUID, FERRAID_INTENT_TYPE_GUID_BYTES, try_read_gpt_any_lbs,
};
use crate::disk::identity_bind::guid_eq;
use crate::disk::probe::{ProbedDisk, SliceOrigin};

/// Physical device identity of the parity member owning a dedicated intent
/// partition, used to classify [`IntentLocation::OnDisk`] vs
/// [`IntentLocation::External`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct ParityDiskAnchor {
    pub key: Option<DeviceKey>,
    pub dev_num: Option<(u32, u32)>,
    pub parent_dev_num: Option<(u32, u32)>,
}

impl ParityDiskAnchor {
    /// Classify whether a dedicated intent partition at `(intent_key,
    /// intent_parent_dev_num)` sits on the same physical disk as this parity
    /// member (`OnDisk`) or on a separate device (`External`).
    pub(crate) fn classify_location(
        &self,
        intent_key: DeviceKey,
        intent_parent_dev_num: Option<(u32, u32)>,
    ) -> IntentLocation {
        let same_disk = self.key == Some(intent_key)
            || (self.parent_dev_num.is_some() && self.parent_dev_num == intent_parent_dev_num)
            || (self.dev_num.is_some() && intent_parent_dev_num == self.dev_num);
        if same_disk {
            IntentLocation::OnDisk
        } else {
            IntentLocation::External
        }
    }
}

/// Located dedicated GPT intent partition (`FERRAID_INTENT_TYPE_GUID`) prior to
/// acquiring an exclusive handle.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ResolvedIntentTarget {
    pub key: DeviceKey,
    pub path: PathBuf,
    pub slice_off: u64,
    /// Explicit byte length for a virtual GPT slice (`Some`), or `None` when
    /// addressing an entire kernel partition leaf node `[0..len)`.
    pub slice_len: Option<u64>,
    pub location: IntentLocation,
    pub is_block: bool,
    pub dev_num: (u32, u32),
    pub parent_dev_num: Option<(u32, u32)>,
}

/// Result of resolving a dedicated intent partition for an already-held
/// replacement spare descriptor ([`resolve_on_held_spare_or_partuuid`]).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum SpareIntentResolution {
    /// Dedicated intent partition sits directly inside the spare's own GPT.
    SameSpareSlice { off: u64, len: u64 },
    /// Dedicated intent partition resolved via `/dev/disk/by-partuuid/<uuid>`.
    ExternalPath(ResolvedIntentTarget),
}

/// Resolve a dedicated intent partition via `/dev/disk/by-partuuid/<uuid>`,
/// preserving `if is_block` kernel partition-table GPT type verification and
/// classifying [`IntentLocation`].
pub(crate) fn resolve_by_partuuid_link(
    member_label: &str,
    intent_uuid: IntentPartUuid,
    owner: &ParityDiskAnchor,
) -> Result<Option<ResolvedIntentTarget>> {
    let by_pu_path = Path::new(DEFAULT_PARTUUID_DIR).join(intent_uuid.to_string());
    let Ok(canon) = std::fs::canonicalize(&by_pu_path) else {
        return Ok(None);
    };
    let Ok(md) = std::fs::metadata(&canon) else {
        return Ok(None);
    };
    let Some((key, dev_num, is_block)) = device_key_for(&md) else {
        return Ok(None);
    };
    let parent_dev_num = is_block
        .then(|| resolve_parent_dev_num(dev_num.0, dev_num.1))
        .flatten();
    if is_block {
        verified_kernel_partition(
            dev_num,
            Some(FERRAID_INTENT_TYPE_GUID),
            Some(intent_uuid.into()),
        )
        .map_err(|err| match err {
            KernelPartVerifyError::MissingParentGpt => anyhow::anyhow!(
                "parity member '{member_label}' intent partition {intent_uuid} ({}) could not be verified against its parent GPT partition table",
                canon.display()
            ),
            KernelPartVerifyError::TypeMismatch { expected, got } => anyhow::anyhow!(
                "parity member '{member_label}' intent partition {intent_uuid} ({}) has GPT type {got}, expected {expected}",
                canon.display()
            ),
            KernelPartVerifyError::PartUuidMismatch { expected, got } => anyhow::anyhow!(
                "parity member '{member_label}' intent partition {} has verified PARTUUID {got}, expected {expected}",
                canon.display()
            ),
        })?;
    }
    let location = owner.classify_location(key, parent_dev_num);
    Ok(Some(ResolvedIntentTarget {
        key,
        path: canon,
        slice_off: 0,
        slice_len: None,
        location,
        is_block,
        dev_num,
        parent_dev_num,
    }))
}

/// Resolve a parity member's dedicated intent partition from already-probed
/// disks first, falling back to `/dev/disk/by-partuuid/<uuid>`.
pub(crate) fn resolve_from_probed_disks(
    member_label: &str,
    intent_uuid: IntentPartUuid,
    owner: &ParityDiskAnchor,
    disks: &[ProbedDisk],
) -> Result<Option<ResolvedIntentTarget>> {
    let target_guid = intent_uuid.as_guid();
    for disk in disks {
        if let Some(slice) = disk
            .slices
            .iter()
            .find(|s| s.part_uuid == Some(target_guid))
        {
            if !slice
                .gpt_type_guid
                .as_deref()
                .is_some_and(|g| guid_eq(g, FERRAID_INTENT_TYPE_GUID))
            {
                bail!(
                    "parity member '{member_label}' intent partition UUID {intent_uuid} has GPT type {:?}, expected {FERRAID_INTENT_TYPE_GUID}",
                    slice.gpt_type_guid
                );
            }
            let slice_parent = match slice.origin {
                SliceOrigin::GptVirtual => Some(disk.dev_num),
                SliceOrigin::KernelPartitionLeaf => disk.parent_dev_num,
            };
            let location = owner.classify_location(disk.key, slice_parent);
            return Ok(Some(ResolvedIntentTarget {
                key: disk.key,
                path: slice.path.clone(),
                slice_off: slice.slice_off,
                slice_len: Some(slice.slice_len),
                location,
                is_block: disk.is_block,
                dev_num: disk.dev_num,
                parent_dev_num: disk.parent_dev_num,
            }));
        }
    }

    resolve_by_partuuid_link(member_label, intent_uuid, owner)
}

/// Resolve a dedicated intent partition on an already-opened spare descriptor
/// (`UringDev::try_clone_file()`) without re-opening the spare by path,
/// falling back to `/dev/disk/by-partuuid/<uuid>`.
pub(crate) fn resolve_on_held_spare_or_partuuid(
    member_label: &str,
    intent_uuid: IntentPartUuid,
    spare_file: &File,
    spare_len: u64,
    spare_lbs: u64,
) -> Result<Option<SpareIntentResolution>> {
    let spare_md = spare_file.metadata().ok();
    let spare_id = spare_md.as_ref().and_then(device_key_for);
    let spare_is_block = spare_id.is_some_and(|(_, _, is_blk)| is_blk);
    let spare_dev = spare_id.map(|x| x.1);
    let spare_parent = spare_is_block
        .then(|| spare_dev.and_then(|d| resolve_parent_dev_num(d.0, d.1)))
        .flatten();
    let owner = ParityDiskAnchor {
        key: spare_id.map(|x| x.0),
        dev_num: spare_dev,
        parent_dev_num: spare_parent,
    };

    if let Some(tbl) = try_read_gpt_any_lbs(spare_file, spare_len, spare_lbs, spare_is_block)
        && let Some(part) = tbl.find_by_part_uuid(intent_uuid)
    {
        if part.type_guid != FERRAID_INTENT_TYPE_GUID_BYTES {
            bail!(
                "parity member '{member_label}' intent partition {intent_uuid} on spare has GPT type {}, expected {FERRAID_INTENT_TYPE_GUID}",
                part.type_guid_str()
            );
        }
        let off = part.start_bytes(tbl.logical_bs);
        let len = part.len_bytes(tbl.logical_bs);
        if off.checked_add(len).is_some_and(|e| e <= spare_len) {
            return Ok(Some(SpareIntentResolution::SameSpareSlice { off, len }));
        }
    }

    Ok(resolve_by_partuuid_link(member_label, intent_uuid, &owner)?
        .map(SpareIntentResolution::ExternalPath))
}

/// Validated fields from the highest-epoch sealed [`IntentHeaderPage`] in an
/// A/B header slot window.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct IntentHeaderSummary {
    pub epoch: u64,
    pub array_guid: Guid,
    pub parity_part_uuid: Guid,
}

/// Inspect A/B header slots in `[base, base + len)` on `file` and return the
/// highest-epoch valid sealed [`IntentHeaderPage`], if any.
pub(crate) fn read_best_intent_header(
    file: &File,
    logical_bs: u64,
    base: u64,
    len: u64,
) -> Option<IntentHeaderSummary> {
    let slots = if len >= (PAGE_SIZE * 2) as u64 {
        2u64
    } else if len >= PAGE_SIZE as u64 {
        1u64
    } else {
        0u64
    };
    let mut page_buf = AlignedBuf::new(PAGE_SIZE);
    let mut best: Option<IntentHeaderSummary> = None;

    for slot in 0..slots {
        let off = base + slot * PAGE_SIZE as u64;
        if read_aligned_at(file, logical_bs, off, page_buf.as_mut_slice()).is_ok()
            && let Some(hdr) = SealedPage::open::<IntentHeaderPage>(page_buf.as_slice())
            && hdr.magic == FORMAT_MAGIC
            && hdr.format_version.get() == FORMAT_VERSION
            && hdr.role == PageRole::IntentHeader as u8
        {
            let epoch = hdr.epoch.get();
            if best.is_none_or(|b| epoch >= b.epoch) {
                best = Some(IntentHeaderSummary {
                    epoch,
                    array_guid: Guid::from_bytes(hdr.array_guid),
                    parity_part_uuid: Guid::from_bytes(hdr.parity_part_uuid),
                });
            }
        }
    }

    best
}

/// Inspect A/B header slots in `[base, base + len)` on `file` and verify that
/// if a valid sealed [`IntentHeaderPage`] is present, its `array_guid` and
/// `parity_part_uuid` match the expected owning parity member.
///
/// Blank or unformatted intent windows (zero valid sealed headers) return
/// `Ok(())` so callers may format/initialize them all-dirty.
pub(crate) fn verify_intent_header_owner(
    file: &File,
    logical_bs: u64,
    base: u64,
    len: u64,
    expected_array_guid: Guid,
    expected_parity_part_uuid: PayloadPartUuid,
    member_label: &str,
) -> Result<()> {
    if let Some(best) = read_best_intent_header(file, logical_bs, base, len) {
        if best.array_guid != expected_array_guid {
            bail!(
                "dedicated intent partition for parity member '{member_label}' belongs to array {}, expected {expected_array_guid}",
                best.array_guid
            );
        }
        if best.parity_part_uuid != expected_parity_part_uuid.as_guid() {
            bail!(
                "dedicated intent partition for parity member '{member_label}' ({expected_parity_part_uuid}) is owned by parity member {}",
                best.parity_part_uuid
            );
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::disk::member_format::{format_parity_intent, intent_params_with_epoch};
    use crate::test_support::temp_disk;
    use ferraid_core::file_dev::FileDev;

    #[test]
    fn parity_disk_anchor_classifies_on_disk_vs_external() {
        let whole_disk = ParityDiskAnchor {
            key: Some(DeviceKey::Block(8, 0)),
            dev_num: Some((8, 0)),
            parent_dev_num: None,
        };
        assert_eq!(
            whole_disk.classify_location(DeviceKey::Block(8, 0), Some((8, 0))),
            IntentLocation::OnDisk
        );
        assert_eq!(
            whole_disk.classify_location(DeviceKey::Block(8, 3), Some((8, 0))),
            IntentLocation::OnDisk
        );
        assert_eq!(
            whole_disk.classify_location(DeviceKey::Block(259, 1), Some((259, 0))),
            IntentLocation::External
        );

        let part_leaf = ParityDiskAnchor {
            key: Some(DeviceKey::Block(8, 1)),
            dev_num: Some((8, 1)),
            parent_dev_num: Some((8, 0)),
        };
        assert_eq!(
            part_leaf.classify_location(DeviceKey::Block(8, 3), Some((8, 0))),
            IntentLocation::OnDisk
        );
        assert_eq!(
            part_leaf.classify_location(DeviceKey::Block(8, 17), Some((8, 16))),
            IntentLocation::External
        );
    }

    #[test]
    fn verify_intent_header_owner_checks_array_and_parity_part_uuid() {
        let array_guid = Guid([0x11; 16]);
        let other_array = Guid([0x22; 16]);
        let parity_pu = PayloadPartUuid::from_bytes([0xA1; 16]).unwrap();
        let other_parity_pu = PayloadPartUuid::from_bytes([0xB2; 16]).unwrap();

        let iparams = intent_params_with_epoch(
            *array_guid.as_bytes(),
            *parity_pu.as_bytes(),
            16384,
            64 * 16384,
            0,
        );
        let disk = temp_disk(iparams.device_len_required());

        // Blank window is accepted so fresh/unformatted intent partitions can initialize.
        verify_intent_header_owner(
            disk.as_file(),
            512,
            0,
            iparams.device_len_required(),
            array_guid,
            parity_pu,
            "parity-0",
        )
        .unwrap();

        // Format for `array_guid` + `parity_pu`.
        let fdev = FileDev::open(disk.path(), true).unwrap();
        smol::block_on(format_parity_intent(fdev, &iparams)).unwrap();

        // Matching owner passes.
        verify_intent_header_owner(
            disk.as_file(),
            512,
            0,
            iparams.device_len_required(),
            array_guid,
            parity_pu,
            "parity-0",
        )
        .unwrap();

        // Wrong parity_part_uuid fails.
        let err = verify_intent_header_owner(
            disk.as_file(),
            512,
            0,
            iparams.device_len_required(),
            array_guid,
            other_parity_pu,
            "parity-1",
        )
        .unwrap_err();
        assert!(
            format!("{err:#}").contains("is owned by parity member"),
            "unexpected error: {err:#}"
        );

        // Wrong array_guid fails.
        let err_arr = verify_intent_header_owner(
            disk.as_file(),
            512,
            0,
            iparams.device_len_required(),
            other_array,
            parity_pu,
            "parity-0",
        )
        .unwrap_err();
        assert!(
            format!("{err_arr:#}").contains("belongs to array"),
            "unexpected error: {err_arr:#}"
        );
    }
}
