use std::collections::BTreeSet;
use std::fs::File;

use anyhow::{Context, Result};
use ferraid_core::blockdev::{AlignedBuf, BlockDev, DevError};
use ferraid_core::file_dev::FileDev;
use ferraid_core::format::config_page::CONFIG_SLOT_BYTES;
use ferraid_core::format::sealed::PAGE_SIZE;
use ferraid_core::meta::{Guid, PartUuid};

use crate::disk::device::{
    ExclusiveBacking, ReadWrite, lookup_kernel_partition_for_dev, read_aligned_at,
};
use crate::disk::gpt::{
    FERRAID_INTENT_TYPE_GUID, FERRAID_INTENT_TYPE_GUID_BYTES, FERRAID_META_TYPE_GUID,
    FERRAID_META_TYPE_GUID_BYTES, try_read_gpt_any_lbs,
};
use crate::disk::identity_bind::guid_eq;
use crate::disk::preflight::{FerraidMetaKind, probe_sealed_config_or_intent};

async fn zero_header_offsets<D: BlockDev>(
    dev: &D,
    zero_page: &AlignedBuf,
    offsets: &[u64],
) -> Result<(), DevError> {
    let dev_len = dev.len_bytes();
    for &off in offsets {
        if off
            .checked_add(PAGE_SIZE as u64)
            .is_some_and(|end| end <= dev_len)
        {
            dev.write_at(off, zero_page).await?;
        }
    }
    dev.flush().await
}

/// Zero v2 `Config` A/B header pages (`0` and `CONFIG_SLOT_BYTES` = `512 KiB`)
/// within `dev.len_bytes()` and flush.
pub async fn zero_config_ab_headers<D: BlockDev>(
    dev: &D,
    zero_page: &AlignedBuf,
) -> Result<(), DevError> {
    zero_header_offsets(dev, zero_page, &[0, CONFIG_SLOT_BYTES]).await
}

/// Zero all v2 A/B header pages across both layouts (`0`, `PAGE_SIZE`, and
/// `CONFIG_SLOT_BYTES` = `512 KiB`) within `dev.len_bytes()` and flush.
pub async fn zero_ab_header_pages<D: BlockDev>(
    dev: &D,
    zero_page: &AlignedBuf,
) -> Result<(), DevError> {
    zero_header_offsets(dev, zero_page, &[0, PAGE_SIZE as u64, CONFIG_SLOT_BYTES]).await
}

pub(super) fn has_nonzero_ab_header_pages(
    file: &File,
    logical_bs: u64,
    base: u64,
    len: u64,
    slot_b_off: u64,
) -> Result<bool> {
    let mut buf = AlignedBuf::new(PAGE_SIZE);
    for (slot_idx, rel_off) in [0u64, slot_b_off].into_iter().enumerate() {
        if !rel_off
            .checked_add(PAGE_SIZE as u64)
            .is_some_and(|end| end <= len)
        {
            continue;
        }
        let off = base.checked_add(rel_off).ok_or_else(|| {
            anyhow::anyhow!("metadata header offset overflow @ {base} slot {slot_idx}")
        })?;
        read_aligned_at(file, logical_bs, off, buf.as_mut_slice())
            .with_context(|| format!("read metadata header page slot {slot_idx} @ {off}"))?;
        if buf.as_slice().iter().any(|&b| b != 0) {
            return Ok(true);
        }
    }
    Ok(false)
}

/// Scoping rules for [`wipe_member_slices_locked`], preventing a wipe on a
/// shared backing disk from clobbering sibling pools' or active members' metadata.
#[derive(Debug, Clone)]
pub struct WipeScope {
    pub array_guid: Guid,
    pub target_part_uuids: BTreeSet<PartUuid>,
    pub keep_part_uuids: BTreeSet<PartUuid>,
    pub allow_unowned_pool_headers: bool,
}

/// Zero strictly the Ferraid v2 `Config` / `IntentHeader` A/B header pages
/// authorized by `scope` on an already-locked [`ExclusiveBacking<ReadWrite>`].
pub fn wipe_member_slices_locked(
    backing: &ExclusiveBacking<ReadWrite>,
    scope: &WipeScope,
) -> Result<bool> {
    wipe_member_slices_with(
        backing,
        scope,
        has_nonzero_ab_header_pages,
        probe_sealed_config_or_intent,
    )
}

pub(super) fn wipe_member_slices_with<FNonzero, FProbe>(
    backing: &ExclusiveBacking<ReadWrite>,
    scope: &WipeScope,
    has_nonzero: FNonzero,
    probe_header: FProbe,
) -> Result<bool>
where
    FNonzero: Fn(&File, u64, u64, u64, u64) -> Result<bool>,
    FProbe: Fn(&File, u64, &FileDev, u64, u64) -> Result<Option<(FerraidMetaKind, Option<Guid>)>>,
{
    let file = backing.as_file();
    let len = backing.len_bytes();
    let lbs = u64::from(backing.logical_bs());
    let is_block = backing.is_block();
    let key = backing.key();
    let mut wiped = false;

    let fdev = backing
        .clone_file_dev()
        .with_context(|| format!("clone fd for scoped wipe on {key}"))?;
    let zero_page = AlignedBuf::new(PAGE_SIZE);

    let maybe_wipe_slice = |label: &str,
                            part_uuid: Option<ferraid_core::meta::PartUuid>,
                            slice_off: u64,
                            slice_len: u64,
                            slot_b_off: u64|
     -> Result<bool> {
        let is_target = part_uuid.is_some_and(|pu| scope.target_part_uuids.contains(&pu));
        let is_kept = part_uuid.is_some_and(|pu| scope.keep_part_uuids.contains(&pu));
        let should_wipe = if is_target {
            has_nonzero(file, lbs, slice_off, slice_len, slot_b_off)
                .with_context(|| format!("inspect {label} metadata on {key}"))?
        } else if scope.allow_unowned_pool_headers && !is_kept {
            probe_header(file, lbs, &fdev, slice_off, slice_len)
                .with_context(|| format!("probe {label} metadata on {key}"))?
                .is_some_and(|(_, g)| g == Some(scope.array_guid))
        } else {
            false
        };
        if !should_wipe {
            return Ok(false);
        }
        if slice_off == 0 && slice_len == len {
            smol::block_on(zero_header_offsets(&fdev, &zero_page, &[0, slot_b_off]))
                .with_context(|| format!("zero {label} metadata on {key}"))?;
        } else {
            let slice = fdev
                .slice(slice_off, slice_len)
                .with_context(|| format!("slice {label} metadata on {key}"))?;
            smol::block_on(zero_header_offsets(&slice, &zero_page, &[0, slot_b_off]))
                .with_context(|| format!("zero {label} metadata on {key}"))?;
        }
        Ok(true)
    };

    if let Some(gpt) = try_read_gpt_any_lbs(file, len, lbs, is_block) {
        let mut target_parts: Vec<(&crate::disk::gpt::GptPartition, u64)> = gpt
            .find_by_type(&FERRAID_META_TYPE_GUID_BYTES)
            .into_iter()
            .map(|p| (p, CONFIG_SLOT_BYTES))
            .collect();
        target_parts.extend(
            gpt.find_by_type(&FERRAID_INTENT_TYPE_GUID_BYTES)
                .into_iter()
                .map(|p| (p, PAGE_SIZE as u64)),
        );
        for (part, slot_b_off) in target_parts {
            let p_start = part.start_bytes(gpt.logical_bs);
            let p_len = part.len_bytes(gpt.logical_bs);
            if !p_start.checked_add(p_len).is_some_and(|end| end <= len) {
                continue;
            }
            if maybe_wipe_slice(
                &format!("GPT part {}", part.part_num),
                part.part_uuid_typed(),
                p_start,
                p_len,
                slot_b_off,
            )? {
                wiped = true;
            }
        }
        return Ok(wiped);
    }

    if backing.is_partition() {
        let Some(id) = lookup_kernel_partition_for_dev(backing.dev_num()) else {
            return Ok(false);
        };
        let slot_b_off = if guid_eq(&id.gpt_type_guid, FERRAID_META_TYPE_GUID) {
            CONFIG_SLOT_BYTES
        } else if guid_eq(&id.gpt_type_guid, FERRAID_INTENT_TYPE_GUID) {
            PAGE_SIZE as u64
        } else {
            return Ok(false);
        };
        return maybe_wipe_slice("partition", Some(id.part_uuid), 0, len, slot_b_off);
    }

    if probe_header(file, lbs, &fdev, 0, len)
        .with_context(|| format!("probe raw container metadata on {key}"))?
        .is_some_and(|(_, g)| g == Some(scope.array_guid))
    {
        if scope.allow_unowned_pool_headers {
            smol::block_on(zero_ab_header_pages(&fdev, &zero_page))
                .with_context(|| format!("zero raw container metadata on {key}"))?;
            wiped = true;
        } else {
            log::warn!(
                "skipping raw container metadata on {key} for pool {}: unowned-header wipe disallowed by WipeScope",
                scope.array_guid
            );
        }
    }

    Ok(wiped)
}
