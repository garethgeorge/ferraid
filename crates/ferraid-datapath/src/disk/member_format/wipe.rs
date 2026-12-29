use std::collections::BTreeSet;
use std::fs::File;

use anyhow::{Context, Result};
use ferraid_core::blockdev::{AlignedBuf, BlockDev, DevError};
use ferraid_core::file_dev::FileDev;
use ferraid_core::format::config_page::CONFIG_SLOT_STRIDE;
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

/// A/B slot Page-0 header offsets for each v2 container layout.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum AbHeaderLayout {
    /// Mirrored config container: Slot A at `0`, Slot B at `CONFIG_SLOT_STRIDE` (`64 KiB`).
    Config,
    /// Write-intent container: Slot A at `0`, Slot B at `PAGE_SIZE` (`4 KiB`).
    Intent,
}

impl AbHeaderLayout {
    const fn slot_b_off(self) -> u64 {
        match self {
            Self::Config => CONFIG_SLOT_STRIDE,
            Self::Intent => PAGE_SIZE as u64,
        }
    }
}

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

/// Zero the v2 A/B `Config` Slot A (`0`) and Slot B (`CONFIG_SLOT_STRIDE`)
/// Page-0 headers on `dev` and flush.
pub async fn zero_config_ab_headers<D: BlockDev>(
    dev: &D,
    zero_page: &AlignedBuf,
) -> Result<(), DevError> {
    zero_header_offsets(dev, zero_page, &[0, CONFIG_SLOT_STRIDE]).await
}

/// Zero the v2 A/B `IntentHeader` Slot A (`0`) and Slot B (`PAGE_SIZE`)
/// headers on `dev` and flush.
pub async fn zero_intent_ab_headers<D: BlockDev>(
    dev: &D,
    zero_page: &AlignedBuf,
) -> Result<(), DevError> {
    zero_header_offsets(dev, zero_page, &[0, PAGE_SIZE as u64]).await
}

/// Zero all A/B header Page-0 offsets across both v2 layouts
/// (`0`, `PAGE_SIZE`, and `CONFIG_SLOT_STRIDE`) within `dev.len_bytes()` and
/// flush.
pub async fn zero_ab_header_pages<D: BlockDev>(
    dev: &D,
    zero_page: &AlignedBuf,
) -> Result<(), DevError> {
    zero_header_offsets(dev, zero_page, &[0, PAGE_SIZE as u64, CONFIG_SLOT_STRIDE]).await
}

async fn zero_layout_headers<D: BlockDev>(
    dev: &D,
    zero_page: &AlignedBuf,
    layout: AbHeaderLayout,
) -> Result<(), DevError> {
    match layout {
        AbHeaderLayout::Config => zero_config_ab_headers(dev, zero_page).await,
        AbHeaderLayout::Intent => zero_intent_ab_headers(dev, zero_page).await,
    }
}

pub(super) fn has_nonzero_ab_header_pages(
    file: &File,
    logical_bs: u64,
    base: u64,
    len: u64,
    layout: AbHeaderLayout,
) -> Result<bool> {
    let mut buf = AlignedBuf::new(PAGE_SIZE);
    for (slot_idx, rel_off) in [0u64, layout.slot_b_off()].into_iter().enumerate() {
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
/// shared backing disk (e.g. an external intent SSD or another active member's
/// disk) from clobbering sibling pools' or active members' metadata.
#[derive(Debug, Clone)]
pub struct WipeScope {
    /// Pool GUID whose authenticated stale headers may be cleared when
    /// `allow_unowned_pool_headers` is true.
    pub array_guid: Guid,
    /// Exact GPT `UniquePartitionGUID`s (`meta_part_uuid` / `intent_part_uuid`)
    /// belonging to the target member; wiped unconditionally (even if their
    /// header is corrupt) on any backing disk or matching partition leaf.
    pub target_part_uuids: BTreeSet<PartUuid>,
    /// Remaining active members' `meta_part_uuid` and `intent_part_uuid` values
    /// that must never be wiped as unowned stale headers.
    pub keep_part_uuids: BTreeSet<PartUuid>,
    /// When `true` (only safe on an unshared backing not carrying any remaining
    /// member, e.g. target's own unshared `payload_key` or a pool-owned disk in
    /// `disk wipe`), also wipe any `FERRAID_META`/`FERRAID_INTENT` partition (or
    /// raw container) carrying an authenticated header for `array_guid` whose
    /// `part_uuid` is not in `keep_part_uuids`.
    pub allow_unowned_pool_headers: bool,
}

/// Zero strictly the Ferraid v2 `Config` / `IntentHeader` A/B header pages
/// authorized by `scope` on an already-locked [`ExclusiveBacking<ReadWrite>`].
///
/// Never wipes sibling partitions belonging to other active members or other
/// pools on shared disks. Returns `Ok(true)` if at least one authorized header
/// pair was wiped.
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
    FNonzero: Fn(&File, u64, u64, u64, AbHeaderLayout) -> Result<bool>,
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

    if let Some(gpt) = try_read_gpt_any_lbs(file, len, lbs, is_block) {
        let mut target_parts: Vec<(&crate::disk::gpt::GptPartition, AbHeaderLayout)> = gpt
            .find_by_type(&FERRAID_META_TYPE_GUID_BYTES)
            .into_iter()
            .map(|p| (p, AbHeaderLayout::Config))
            .collect();
        target_parts.extend(
            gpt.find_by_type(&FERRAID_INTENT_TYPE_GUID_BYTES)
                .into_iter()
                .map(|p| (p, AbHeaderLayout::Intent)),
        );
        for (part, layout) in target_parts {
            let p_start = part.start_bytes(gpt.logical_bs);
            let p_len = part.len_bytes(gpt.logical_bs);
            if !p_start.checked_add(p_len).is_some_and(|end| end <= len) {
                continue;
            }
            let part_uuid = part.part_uuid_typed();
            let is_target = part_uuid.is_some_and(|pu| scope.target_part_uuids.contains(&pu));
            let is_kept = part_uuid.is_some_and(|pu| scope.keep_part_uuids.contains(&pu));

            let should_wipe = if is_target {
                has_nonzero(file, lbs, p_start, p_len, layout).with_context(|| {
                    format!("inspect GPT part {} metadata on {key}", part.part_num)
                })?
            } else if scope.allow_unowned_pool_headers && !is_kept {
                probe_header(file, lbs, &fdev, p_start, p_len)
                    .with_context(|| format!("probe GPT part {} metadata on {key}", part.part_num))?
                    .is_some_and(|(_, g)| g == Some(scope.array_guid))
            } else {
                false
            };

            if should_wipe {
                let slice = fdev.slice(p_start, p_len).with_context(|| {
                    format!("slice GPT part {} metadata on {key}", part.part_num)
                })?;
                smol::block_on(zero_layout_headers(&slice, &zero_page, layout)).with_context(
                    || format!("zero GPT part {} metadata on {key}", part.part_num),
                )?;
                wiped = true;
            }
        }
        return Ok(wiped);
    }

    // Non-GPT backing: kernel partition leaf or raw container file.
    if backing.is_partition() {
        let Some(id) = lookup_kernel_partition_for_dev(backing.dev_num()) else {
            return Ok(false);
        };
        let layout = if guid_eq(&id.gpt_type_guid, FERRAID_META_TYPE_GUID) {
            AbHeaderLayout::Config
        } else if guid_eq(&id.gpt_type_guid, FERRAID_INTENT_TYPE_GUID) {
            AbHeaderLayout::Intent
        } else {
            return Ok(false);
        };
        let should_wipe = if scope.target_part_uuids.contains(&id.part_uuid) {
            has_nonzero(file, lbs, 0, len, layout)
                .with_context(|| format!("inspect partition metadata on {key}"))?
        } else if scope.allow_unowned_pool_headers && !scope.keep_part_uuids.contains(&id.part_uuid)
        {
            probe_header(file, lbs, &fdev, 0, len)
                .with_context(|| format!("probe partition metadata on {key}"))?
                .is_some_and(|(_, g)| g == Some(scope.array_guid))
        } else {
            false
        };
        if should_wipe {
            smol::block_on(zero_layout_headers(&fdev, &zero_page, layout))
                .with_context(|| format!("zero partition metadata on {key}"))?;
            wiped = true;
        }
        return Ok(wiped);
    }

    if let Some((_kind, Some(found_guid))) = probe_header(file, lbs, &fdev, 0, len)
        .with_context(|| format!("probe raw container metadata on {key}"))?
        && found_guid == scope.array_guid
    {
        if scope.allow_unowned_pool_headers {
            // Raw containers have no GPT partition type GUID to disambiguate
            // `Config` (`0`, `64 KiB`) vs `Intent` (`0`, `4 KiB`), and could
            // hold remnants of both layouts from prior reuse; clear all three
            // header offsets `[0, PAGE_SIZE, CONFIG_SLOT_STRIDE]`.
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
