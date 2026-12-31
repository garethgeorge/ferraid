use std::path::Path;

use anyhow::{Context, Result, ensure};
use ferraid_core::blockdev::BLOCK_ALIGN;
use ferraid_core::layout::align_down;
use ferraid_core::meta::{IntentPartUuid, MemberRole, MetaPartUuid, PayloadPartUuid};

#[cfg(any(test, feature = "test-utils"))]
use crate::disk::device::open_inspect_backing;
use crate::disk::device::{
    BackingRef, DeviceKey, ExclusiveBacking, KernelPartitionIdentity, ReadWrite,
    lookup_kernel_partition_for_dev,
};
use crate::disk::gpt::{
    self, FERRAID_INTENT_TYPE_GUID, FERRAID_META_TYPE_GUID, NotAdoptableError, generate_gpt_uuid,
    plan_member_gpt, reread_partition_table, try_read_gpt_any_lbs, write_gpt_layout,
};
#[cfg(any(test, feature = "test-utils"))]
use crate::disk::gpt::{
    FERRAID_INTENT_TYPE_GUID_BYTES, FERRAID_META_TYPE_GUID_BYTES, FERRAID_PARITY_TYPE_GUID_BYTES,
};
use crate::disk::identity_bind::guid_eq;

// ---- High-level member probing, planning, formatting, wipe & spare prep --

/// Select the unique adoptable data payload partition from `table`, filtering
/// out Ferraid internal types (parity/meta/intent) and firmware/non-data
/// partitions (ESP, BIOS Boot, MSR, Linux Swap).
///
/// Matches purely by partition type regardless of GPT slot index. Errors with
/// candidate `part_uuid`s if zero or multiple adoptable partitions exist.
pub fn select_single_adoptable_payload<'a>(
    table: &'a gpt::GptTable,
    path: &Path,
) -> Result<&'a gpt::GptPartition> {
    let candidates: Vec<&gpt::GptPartition> = table
        .partitions
        .iter()
        .filter(|p| !gpt::is_non_adoptable_gpt_type(&p.type_guid))
        .collect();
    match candidates.as_slice() {
        [] => Err(NotAdoptableError(format!(
            "GPT disk {} has no adoptable data partition \
             (only Ferraid special, firmware, or swap partitions found)",
            path.display()
        ))
        .into()),
        [only] => Ok(only),
        many => {
            let list = many
                .iter()
                .map(|p| {
                    format!(
                        "part_uuid={} (type={})",
                        p.part_uuid_str(),
                        p.type_guid_str()
                    )
                })
                .collect::<Vec<_>>()
                .join(", ");
            Err(NotAdoptableError(format!(
                "GPT disk {} has {} adoptable data partitions; specify a partition device directly \
                 (candidates: {list})",
                path.display(),
                many.len()
            ))
            .into())
        }
    }
}

/// Probed zero-touch payload bounds and GPT `part_uuid` for an adopted disk
/// or kernel partition node.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ZeroTouchMember {
    pub usable_bytes: u64,
    pub payload_len: u64,
    pub part_uuid: PayloadPartUuid,
}

pub(super) fn validate_kernel_partition_leaf(
    path: &Path,
    dev_len: u64,
    id: Option<&KernelPartitionIdentity>,
) -> Result<ZeroTouchMember> {
    let usable_bytes = align_down(dev_len, BLOCK_ALIGN as u64);
    ensure!(
        usable_bytes > 0,
        "partition {} ({dev_len} B) is smaller than {BLOCK_ALIGN} B",
        path.display()
    );
    let id = id.ok_or_else(|| {
        anyhow::anyhow!(
            "partition {} has no verified GPT parent partition entry (MBR or stale kernel partition table is unsupported)",
            path.display()
        )
    })?;
    ensure!(
        !guid_eq(&id.gpt_type_guid, FERRAID_META_TYPE_GUID)
            && !guid_eq(&id.gpt_type_guid, FERRAID_INTENT_TYPE_GUID),
        "partition {} has Ferraid metadata/intent GPT type {} and cannot be used as a payload partition",
        path.display(),
        id.gpt_type_guid
    );
    let part_uuid = PayloadPartUuid::from_guid(id.part_uuid.as_guid())
        .map_err(|_| anyhow::anyhow!("partition {} has all-zero PARTUUID", path.display()))?;
    Ok(ZeroTouchMember {
        usable_bytes,
        payload_len: dev_len,
        part_uuid,
    })
}

/// Inspect `path` (via read-only [`BackingRef`]) for zero-touch
/// [`ZeroTouchMember`] geometry and GPT `part_uuid`, operating strictly on
/// `backing` (zero `&Path` opens or re-stats).
///
/// Raw unpartitioned disks/files and legacy MBR disks are rejected cleanly.
pub fn probe_zero_touch_member(path: &Path, backing: BackingRef<'_>) -> Result<ZeroTouchMember> {
    let dev_len = backing.len_bytes();
    let logical_bs = u64::from(backing.logical_bs());

    // 1. Kernel partition node: verify parent GPT strictly via `backing.dev_num()`.
    if backing.is_partition() {
        let id = lookup_kernel_partition_for_dev(backing.dev_num());
        return validate_kernel_partition_leaf(path, dev_len, id.as_ref());
    }

    // 2. Whole disk or regular `.img` file carrying a valid GPT with a unique adoptable payload.
    let Some(gpt) =
        try_read_gpt_any_lbs(backing.as_file(), dev_len, logical_bs, backing.is_block())
    else {
        return Err(NotAdoptableError(format!(
            "device {} has no valid UEFI GPT (GPT-only v2 does not support MBR or raw unpartitioned disks)",
            path.display()
        ))
        .into());
    };
    let payload = select_single_adoptable_payload(&gpt, path)?;
    let part_uuid = payload.payload_part_uuid().ok_or_else(|| {
        anyhow::anyhow!(
            "adopted GPT disk {} payload partition has invalid or all-zero PARTUUID",
            path.display()
        )
    })?;
    let Some((_, payload_len)) = payload.bounded_byte_range(gpt.logical_bs, dev_len) else {
        let tl = gpt.logical_bs;
        let start = payload.first_lba.saturating_mul(tl);
        let len = payload
            .last_lba
            .saturating_sub(payload.first_lba)
            .saturating_add(1)
            .saturating_mul(tl);
        anyhow::bail!(
            "adopted GPT disk {} payload partition {part_uuid} [{start}..{}) exceeds device length {dev_len}",
            path.display(),
            start.saturating_add(len)
        );
    };
    let usable_bytes = align_down(payload_len, BLOCK_ALIGN as u64);
    ensure!(
        usable_bytes > 0,
        "adopted GPT disk {} payload partition {part_uuid} ({payload_len} B) is smaller than {BLOCK_ALIGN} B",
        path.display()
    );
    Ok(ZeroTouchMember {
        usable_bytes,
        payload_len,
        part_uuid,
    })
}

/// Validated GPT layout plan for a freshly formatted member disk (`Phase A` of
/// create/add), bound to the planned backing device's [`DeviceKey`] and length.
#[derive(Debug, Clone)]
pub struct PlannedGptMember {
    key: DeviceKey,
    has_config: bool,
    pub payload_part_uuid: PayloadPartUuid,
    pub meta_part_uuid: Option<MetaPartUuid>,
    pub intent_part_uuid: Option<IntentPartUuid>,
    disk_guid: [u8; 16],
    specs: Vec<gpt::GptPartition>,
    pub dev_len: u64,
    pub logical_bs: u64,
    pub payload_start: u64,
    pub payload_len: u64,
    pub meta_len: u64,
    pub intent_len: u64,
    pub usable_bytes: u64,
}

/// Materialized member layout returned by [`commit_gpt_member`].
pub struct FormattedMember {
    pub part_uuid: PayloadPartUuid,
    pub meta_part_uuid: Option<MetaPartUuid>,
    pub intent_part_uuid: Option<IntentPartUuid>,
    pub has_config: bool,
    pub payload_start: u64,
    pub payload_len: u64,
    pub meta_start: Option<u64>,
    pub meta_len: Option<u64>,
    pub intent_start: Option<u64>,
    pub intent_len: Option<u64>,
    pub usable_bytes: u64,
    pub meta_slice: Option<ferraid_core::file_dev::FileDev>,
    pub intent_slice: Option<ferraid_core::file_dev::FileDev>,
    pub wrote_block_gpt: bool,
}

fn member_payload_label(role: MemberRole, pool_name: &str) -> String {
    match role {
        MemberRole::Data => format!("ferraid-data-{pool_name}"),
        MemberRole::Parity => format!("ferraid-parity-{pool_name}"),
    }
}

/// Plan a fresh 1 MiB-aligned GPT layout for a whole member disk without
/// mutating the disk (`Phase A`): payload partition, optional 1 MiB tail
/// metadata partition (`has_config == true`), and optional symmetric 8 MiB
/// write-intent reservation (`has_disk_intent == true`, materialized as GPT
/// Partition 3 on `MemberRole::Parity` only).
///
/// Adopted existing whole data disks (`--keep-existing-data`) and
/// `--host-only-config` kernel partition leaves are strictly zero-touch and use
/// [`probe_zero_touch_member`] instead.
pub fn plan_gpt_member(
    path: &Path,
    backing: BackingRef<'_>,
    role: MemberRole,
    has_config: bool,
    has_disk_intent: bool,
    pool_name: &str,
) -> Result<PlannedGptMember> {
    let key = backing.key();
    let dev_len = backing.len_bytes();
    let logical_bs = u64::from(backing.logical_bs()).max(512);
    ensure!(
        !backing.is_partition(),
        "fresh member formatting requires a whole disk, not partition node {} \
         (partition-leaf members require --host-only-config)",
        path.display()
    );

    let payload_label = member_payload_label(role, pool_name);
    let planned = plan_member_gpt(
        dev_len,
        logical_bs,
        role,
        &payload_label,
        pool_name,
        has_config,
        has_disk_intent,
    )
    .with_context(|| format!("plan GPT for disk ({})", path.display()))?;
    let payload_part_uuid = planned.payload.payload_part_uuid().ok_or_else(|| {
        anyhow::anyhow!(
            "planned payload partition on {} has invalid type or all-zero PARTUUID",
            path.display()
        )
    })?;
    let payload_start = planned.payload.start_bytes(logical_bs);
    let payload_len = planned.payload.len_bytes(logical_bs);
    let usable_bytes = align_down(payload_len, BLOCK_ALIGN as u64);
    ensure!(
        usable_bytes > 0,
        "disk ({}) payload partition ({payload_len} B) is smaller than {BLOCK_ALIGN} B",
        path.display()
    );
    let (meta_part_uuid, meta_len) = match planned.meta {
        Some(ref meta) => {
            let mu = meta.meta_part_uuid().ok_or_else(|| {
                anyhow::anyhow!(
                    "planned metadata partition on {} has invalid type or all-zero PARTUUID",
                    path.display()
                )
            })?;
            (Some(mu), meta.len_bytes(logical_bs))
        }
        None => (None, 0),
    };
    let (intent_part_uuid, intent_len) = match planned.intent {
        Some(ref intent) => {
            let iu = intent.intent_part_uuid().ok_or_else(|| {
                anyhow::anyhow!(
                    "planned intent partition on {} has invalid type or all-zero PARTUUID",
                    path.display()
                )
            })?;
            (Some(iu), intent.len_bytes(logical_bs))
        }
        None => (None, 0),
    };

    Ok(PlannedGptMember {
        key,
        has_config,
        payload_part_uuid,
        meta_part_uuid,
        intent_part_uuid,
        disk_guid: generate_gpt_uuid()?,
        specs: planned.partitions(),
        dev_len,
        logical_bs,
        payload_start,
        payload_len,
        meta_len,
        intent_len,
        usable_bytes,
    })
}

pub(super) struct WrittenMemberGpt {
    pub(super) payload_start: u64,
    pub(super) payload_len: u64,
    pub(super) meta_range: Option<(u64, u64)>,
    pub(super) intent_range: Option<(u64, u64)>,
}

impl PlannedGptMember {
    /// Write this planned GPT layout onto `backing` (`write_gpt_layout` +
    /// best-effort `BLKRRPART`) and locate payload, optional metadata, and
    /// optional intent partitions strictly by their planned GUIDs.
    pub(super) fn commit_written(
        &self,
        path: &Path,
        backing: &ExclusiveBacking<ReadWrite>,
    ) -> Result<WrittenMemberGpt> {
        ensure!(
            backing.key() == self.key,
            "backing device {} ({}) does not match planned device ({})",
            path.display(),
            backing.key(),
            self.key
        );
        ensure!(
            backing.len_bytes() == self.dev_len,
            "backing device {} length changed since planning ({} B != {} B)",
            path.display(),
            backing.len_bytes(),
            self.dev_len
        );
        let expected_meta_uuid = if self.has_config {
            Some(self.meta_part_uuid.ok_or_else(|| {
                anyhow::anyhow!(
                    "plan with has_config=true on {} missing planned meta_part_uuid",
                    path.display()
                )
            })?)
        } else {
            None
        };

        let file = backing.as_file();
        let table = write_gpt_layout(
            file,
            self.dev_len,
            self.logical_bs,
            self.disk_guid,
            &self.specs,
        )
        .with_context(|| format!("write GPT on disk ({})", path.display()))?;
        if let Err(e) = reread_partition_table(file) {
            log::debug!("BLKRRPART on {} skipped: {e:#}", path.display());
        }
        let tl = table.logical_bs;
        let lookup = |uuid: ferraid_core::meta::Guid, what: &str| -> Result<(u64, u64)> {
            let part = table.find_by_part_uuid(uuid).ok_or_else(|| {
                anyhow::anyhow!(
                    "written GPT on {} missing planned {what} partition {uuid}",
                    path.display()
                )
            })?;
            Ok((part.start_bytes(tl), part.len_bytes(tl)))
        };
        let (payload_start, payload_len) = lookup(self.payload_part_uuid.as_guid(), "payload")?;
        let meta_range = expected_meta_uuid
            .map(|mu| lookup(mu.as_guid(), "metadata"))
            .transpose()?;
        let intent_range = self
            .intent_part_uuid
            .map(|iu| lookup(iu.as_guid(), "intent"))
            .transpose()?;
        Ok(WrittenMemberGpt {
            payload_start,
            payload_len,
            meta_range,
            intent_range,
        })
    }
}

/// Write a previously planned GPT layout (`write_gpt_layout` + `BLKRRPART`) and
/// open/slice the metadata and intent partitions when planned (`Phase B`).
/// Locates all partitions strictly by their planned GUIDs.
///
/// Compile-time gated on `&ExclusiveBacking<ReadWrite>`.
pub fn commit_gpt_member(
    path: &Path,
    backing: &ExclusiveBacking<ReadWrite>,
    plan: &PlannedGptMember,
) -> Result<FormattedMember> {
    let written = plan.commit_written(path, backing)?;
    let slice_range = |range: Option<(u64, u64)>, what: &str| -> Result<_> {
        match range {
            Some((s, l)) => {
                let fdev = backing
                    .clone_file_dev()
                    .with_context(|| format!("clone member disk fd ({})", path.display()))?;
                let slice = fdev
                    .slice(s, l)
                    .with_context(|| format!("{what} slice on {}", path.display()))?;
                Ok((Some(s), Some(l), Some(slice)))
            }
            None => Ok((None, None, None)),
        }
    };
    let (meta_start, meta_len, meta_slice) = slice_range(written.meta_range, "metadata")?;
    let (intent_start, intent_len, intent_slice) = slice_range(written.intent_range, "intent")?;
    debug_assert_eq!(meta_len.unwrap_or(0), plan.meta_len);
    debug_assert_eq!(intent_len.unwrap_or(0), plan.intent_len);

    Ok(FormattedMember {
        part_uuid: plan.payload_part_uuid,
        meta_part_uuid: plan.meta_part_uuid.filter(|_| meta_slice.is_some()),
        intent_part_uuid: plan.intent_part_uuid.filter(|_| intent_slice.is_some()),
        has_config: plan.has_config,
        payload_start: written.payload_start,
        payload_len: written.payload_len,
        meta_start,
        meta_len,
        intent_start,
        intent_len,
        usable_bytes: plan.usable_bytes,
        meta_slice,
        intent_slice,
        wrote_block_gpt: backing.is_block(),
    })
}

/// Summary of a valid UEFI GPT table on a Ferraid member disk or image.
#[cfg(any(test, feature = "test-utils"))]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MemberGptLayout {
    pub logical_bs: u64,
    pub disk_guid: String,
    pub partition_count: usize,
    pub payload_start: u64,
    pub payload_len: u64,
    pub payload_part_uuid: PayloadPartUuid,
    pub payload_is_ferraid_parity: bool,
    pub meta_start: Option<u64>,
    pub meta_len: Option<u64>,
    pub meta_part_uuid: Option<MetaPartUuid>,
    pub intent_start: Option<u64>,
    pub intent_len: Option<u64>,
    pub intent_part_uuid: Option<IntentPartUuid>,
}

#[cfg(any(test, feature = "test-utils"))]
pub(super) fn read_member_gpt_table(path: &Path) -> Result<Option<gpt::GptTable>> {
    let backing = open_inspect_backing(path).with_context(|| format!("open {}", path.display()))?;
    Ok(try_read_gpt_any_lbs(
        backing.as_file(),
        backing.len_bytes(),
        u64::from(backing.logical_bs()),
        backing.is_block(),
    ))
}

#[cfg(any(test, feature = "test-utils"))]
fn extract_member_gpt_layout(
    table: &gpt::GptTable,
    path: &Path,
    expected_payload_uuid: Option<PayloadPartUuid>,
) -> Option<MemberGptLayout> {
    let payload = match expected_payload_uuid {
        Some(pu) => table.find_by_part_uuid(pu)?,
        None => table
            .find_unique_by_type(&FERRAID_PARITY_TYPE_GUID_BYTES)
            .or_else(|| select_single_adoptable_payload(table, path).ok())?,
    };
    let payload_part_uuid = payload.payload_part_uuid()?;
    let meta = table.find_unique_by_type(&FERRAID_META_TYPE_GUID_BYTES);
    let intent = table.find_unique_by_type(&FERRAID_INTENT_TYPE_GUID_BYTES);
    let tl = table.logical_bs;
    Some(MemberGptLayout {
        logical_bs: tl,
        disk_guid: table.disk_guid_str(),
        partition_count: table.partitions.len(),
        payload_start: payload.start_bytes(tl),
        payload_len: payload.len_bytes(tl),
        payload_part_uuid,
        payload_is_ferraid_parity: payload.type_guid == FERRAID_PARITY_TYPE_GUID_BYTES,
        meta_start: meta.map(|p| p.start_bytes(tl)),
        meta_len: meta.map(|p| p.len_bytes(tl)),
        meta_part_uuid: meta.and_then(gpt::GptPartition::meta_part_uuid),
        intent_start: intent.map(|p| p.start_bytes(tl)),
        intent_len: intent.map(|p| p.len_bytes(tl)),
        intent_part_uuid: intent.and_then(gpt::GptPartition::intent_part_uuid),
    })
}

/// Read-only inspection of a disk / image for a unique GPT member layout
/// (unique `FERRAID_PARITY_TYPE_GUID` or unique adoptable payload partition,
/// matched strictly by type with zero slot-1 fallback).
#[cfg(any(test, feature = "test-utils"))]
pub fn find_member_gpt_layout(path: &Path) -> Result<Option<MemberGptLayout>> {
    let Some(table) = read_member_gpt_table(path)? else {
        return Ok(None);
    };
    Ok(extract_member_gpt_layout(&table, path, None))
}
