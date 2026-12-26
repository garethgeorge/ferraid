use std::path::Path;

use anyhow::{Context, Result, ensure};
use ferraid_core::blockdev::BLOCK_ALIGN;
use ferraid_core::format::config_page::CONFIG_MIN_BYTES;
use ferraid_core::layout::align_down;
use ferraid_core::meta::{MemberRole, MetaPartUuid, PayloadPartUuid};

#[cfg(any(test, feature = "test-utils"))]
use crate::disk::device::open_inspect_backing;
use crate::disk::device::{
    BackingRef, DeviceKey, ExclusiveBacking, ReadWrite, lookup_kernel_partition_for_dev,
};
use crate::disk::gpt::{
    self, FERRAID_INTENT_TYPE_GUID, FERRAID_META_TYPE_GUID, GptTable, NotAdoptableError,
    generate_gpt_uuid, plan_append_meta_partition, plan_member_gpt, reread_partition_table,
    try_read_gpt_any_lbs, write_gpt_layout,
};
#[cfg(any(test, feature = "test-utils"))]
use crate::disk::gpt::{FERRAID_META_TYPE_GUID_BYTES, FERRAID_PARITY_TYPE_GUID_BYTES};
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

/// Inspect `path` (via read-only [`BackingRef`]) for zero-touch
/// [`ZeroTouchMember`] geometry and GPT `part_uuid`, operating strictly on
/// `backing` (zero `&Path` opens or re-stats).
///
/// Raw unpartitioned disks/files and legacy MBR disks are rejected cleanly.
pub fn probe_zero_touch_member(path: &Path, backing: BackingRef<'_>) -> Result<ZeroTouchMember> {
    probe_zero_touch_member_with_gpt(path, backing).map(|(member, _)| member)
}

fn probe_zero_touch_member_with_gpt(
    path: &Path,
    backing: BackingRef<'_>,
) -> Result<(ZeroTouchMember, Option<(GptTable, u64)>)> {
    let dev_len = backing.len_bytes();
    let logical_bs = u64::from(backing.logical_bs());

    // 1. Kernel partition node: verify parent GPT strictly via `backing.dev_num()`.
    if backing.is_partition() {
        let usable_bytes = align_down(dev_len, BLOCK_ALIGN as u64);
        ensure!(
            usable_bytes > 0,
            "partition {} ({dev_len} B) is smaller than {BLOCK_ALIGN} B",
            path.display()
        );
        let id = lookup_kernel_partition_for_dev(backing.dev_num()).ok_or_else(|| {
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
        return Ok((
            ZeroTouchMember {
                usable_bytes,
                payload_len: dev_len,
                part_uuid,
            },
            None,
        ));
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
    let tl = gpt.logical_bs;
    let payload_start = payload.start_bytes(tl);
    let payload_len = payload.len_bytes(tl);
    ensure!(
        payload_start
            .checked_add(payload_len)
            .is_some_and(|e| e <= dev_len),
        "adopted GPT disk {} payload partition {part_uuid} [{payload_start}..{}) exceeds device length {dev_len}",
        path.display(),
        payload_start.saturating_add(payload_len)
    );
    let usable_bytes = align_down(payload_len, BLOCK_ALIGN as u64);
    ensure!(
        usable_bytes > 0,
        "adopted GPT disk {} payload partition {part_uuid} ({payload_len} B) is smaller than {BLOCK_ALIGN} B",
        path.display()
    );
    Ok((
        ZeroTouchMember {
            usable_bytes,
            payload_len,
            part_uuid,
        },
        Some((gpt, payload_start)),
    ))
}

/// Validated GPT layout plan for a member disk (`Phase A` of create/add),
/// bound to the planned backing device's [`DeviceKey`] and length.
#[derive(Debug, Clone)]
pub struct PlannedGptMember {
    key: DeviceKey,
    has_config: bool,
    wrote_gpt: bool,
    pub payload_part_uuid: PayloadPartUuid,
    pub meta_part_uuid: Option<MetaPartUuid>,
    disk_guid: [u8; 16],
    specs: Vec<gpt::GptPartition>,
    pub dev_len: u64,
    pub logical_bs: u64,
    pub payload_start: u64,
    pub payload_len: u64,
    pub meta_len: u64,
    pub usable_bytes: u64,
}

/// Materialized member layout returned by [`commit_gpt_member`].
pub struct FormattedMember {
    pub part_uuid: PayloadPartUuid,
    pub meta_part_uuid: Option<MetaPartUuid>,
    pub has_config: bool,
    pub payload_start: u64,
    pub payload_len: u64,
    pub meta_start: Option<u64>,
    pub meta_len: Option<u64>,
    pub usable_bytes: u64,
    pub meta_slice: Option<ferraid_core::file_dev::FileDev>,
    pub wrote_block_gpt: bool,
}

pub(super) fn member_payload_label(role: MemberRole, pool_name: &str) -> String {
    match role {
        MemberRole::Data => format!("ferraid-data-{pool_name}"),
        MemberRole::Parity => format!("ferraid-parity-{pool_name}"),
    }
}

/// Plan a member disk's GPT layout without mutating the disk (`Phase A`).
///
/// - Fresh (`adopt == false`): formats a 1 MiB-aligned payload partition plus a
///   tail metadata partition (`1 MiB`) when `has_config == true`, or reserves
///   `reserve_tail_bytes` headroom when `has_config == false`.
/// - Adopted (`adopt == true`): locates the unique adoptable payload partition
///   by type (preserving it verbatim regardless of GPT slot index); when
///   `has_config == true`, appends a `FERRAID_META_TYPE_GUID` partition in
///   available GPT slack `>= 8 KiB`; when `has_config == false`, leaves the
///   partition table completely untouched (supports both whole GPT disks/images
///   and kernel partition nodes).
pub fn plan_gpt_member(
    path: &Path,
    backing: BackingRef<'_>,
    role: MemberRole,
    adopt: bool,
    has_config: bool,
    reserve_tail_bytes: u64,
    pool_name: &str,
) -> Result<PlannedGptMember> {
    let key = backing.key();
    let dev_len = backing.len_bytes();
    let logical_bs = u64::from(backing.logical_bs());
    let is_part = backing.is_partition();

    if adopt {
        ensure!(
            role == MemberRole::Data,
            "cannot adopt existing filesystem on a parity disk ({})",
            path.display()
        );
        if is_part {
            ensure!(
                !has_config,
                "cannot append a ferraid config partition onto kernel partition node {}; \
                 pass the whole disk or use --config-placement parity / host",
                path.display()
            );
        }

        let (probed, existing_gpt) = probe_zero_touch_member_with_gpt(path, backing)?;
        let (payload_start, tl, existing) = match existing_gpt {
            Some((gpt, start)) => (start, gpt.logical_bs, Some(gpt)),
            None => (0, logical_bs, None),
        };

        if !has_config {
            return Ok(PlannedGptMember {
                key,
                has_config: false,
                wrote_gpt: false,
                payload_part_uuid: probed.part_uuid,
                meta_part_uuid: None,
                disk_guid: [0u8; 16],
                specs: Vec::new(),
                dev_len,
                logical_bs: tl,
                payload_start,
                payload_len: probed.payload_len,
                meta_len: 0,
                usable_bytes: probed.usable_bytes,
            });
        }

        let existing = existing.expect("non-partition adopt must yield parsed GPT");
        let appended = plan_append_meta_partition(&existing, pool_name).with_context(|| {
            format!(
                "plan metadata partition append for existing disk ({})",
                path.display()
            )
        })?;
        let meta_part_uuid = appended.meta.meta_part_uuid().ok_or_else(|| {
            anyhow::anyhow!(
                "planned metadata partition on {} has invalid type or all-zero PARTUUID",
                path.display()
            )
        })?;
        let meta_len = appended.meta.len_bytes(tl);
        ensure!(
            meta_len >= CONFIG_MIN_BYTES,
            "data disk ({}) metadata partition ({meta_len} B) smaller than {CONFIG_MIN_BYTES} B",
            path.display()
        );
        return Ok(PlannedGptMember {
            key,
            has_config: true,
            wrote_gpt: true,
            payload_part_uuid: probed.part_uuid,
            meta_part_uuid: Some(meta_part_uuid),
            disk_guid: existing.disk_guid,
            specs: appended.all_partitions,
            dev_len,
            logical_bs: tl,
            payload_start,
            payload_len: probed.payload_len,
            meta_len,
            usable_bytes: probed.usable_bytes,
        });
    }

    ensure!(
        !is_part,
        "fresh member formatting requires a whole disk, not partition node {} \
         (pass --keep-existing-data to adopt a partition under --config-placement parity / host)",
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
        reserve_tail_bytes,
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

    Ok(PlannedGptMember {
        key,
        has_config,
        wrote_gpt: true,
        payload_part_uuid,
        meta_part_uuid,
        disk_guid: generate_gpt_uuid()?,
        specs: planned.partitions(),
        dev_len,
        logical_bs,
        payload_start,
        payload_len,
        meta_len,
        usable_bytes,
    })
}

pub(super) struct WrittenMemberGpt {
    pub(super) payload_start: u64,
    pub(super) payload_len: u64,
    pub(super) meta_range: Option<(u64, u64)>,
}

pub(super) struct MemberGptWrite<'a> {
    pub(super) path: &'a Path,
    pub(super) file: &'a std::fs::File,
    pub(super) dev_len: u64,
    pub(super) logical_bs: u64,
    pub(super) disk_guid: [u8; 16],
    pub(super) specs: &'a [crate::disk::gpt::GptPartition],
    pub(super) payload_uuid: PayloadPartUuid,
    pub(super) meta_uuid: Option<MetaPartUuid>,
}

/// Write a GPT layout onto `file`, best-effort `BLKRRPART`, and locate both the
/// payload partition and optional metadata partition strictly by their planned GUIDs.
pub(super) fn write_and_lookup_member_gpt(w: MemberGptWrite<'_>) -> Result<WrittenMemberGpt> {
    let table = write_gpt_layout(w.file, w.dev_len, w.logical_bs, w.disk_guid, w.specs)
        .with_context(|| format!("write GPT on disk ({})", w.path.display()))?;
    if let Err(e) = reread_partition_table(w.file) {
        log::debug!("BLKRRPART on {} skipped: {e:#}", w.path.display());
    }
    let tl = table.logical_bs;
    let payload = table.find_by_part_uuid(w.payload_uuid).ok_or_else(|| {
        anyhow::anyhow!(
            "written GPT on {} missing planned payload partition {}",
            w.path.display(),
            w.payload_uuid
        )
    })?;
    let meta_range = match w.meta_uuid {
        Some(mu) => {
            let meta = table.find_by_part_uuid(mu).ok_or_else(|| {
                anyhow::anyhow!(
                    "written GPT on {} missing planned metadata partition {mu}",
                    w.path.display()
                )
            })?;
            Some((meta.start_bytes(tl), meta.len_bytes(tl)))
        }
        None => None,
    };
    Ok(WrittenMemberGpt {
        payload_start: payload.start_bytes(tl),
        payload_len: payload.len_bytes(tl),
        meta_range,
    })
}

/// Write a previously planned GPT layout (`write_gpt_layout` + `BLKRRPART`) if
/// modified, and open/slice the metadata partition when `has_config == true`
/// (`Phase B`). Locates both partitions strictly by their planned GUIDs.
///
/// Compile-time gated on `&ExclusiveBacking<ReadWrite>`.
pub fn commit_gpt_member(
    path: &Path,
    backing: &ExclusiveBacking<ReadWrite>,
    plan: &PlannedGptMember,
) -> Result<FormattedMember> {
    ensure!(
        backing.key() == plan.key,
        "backing device {} ({}) does not match planned device ({})",
        path.display(),
        backing.key(),
        plan.key
    );
    ensure!(
        backing.len_bytes() == plan.dev_len,
        "backing device {} length changed since planning ({} B != {} B)",
        path.display(),
        backing.len_bytes(),
        plan.dev_len
    );

    if !plan.wrote_gpt {
        return Ok(FormattedMember {
            part_uuid: plan.payload_part_uuid,
            meta_part_uuid: None,
            has_config: false,
            payload_start: plan.payload_start,
            payload_len: plan.payload_len,
            meta_start: None,
            meta_len: None,
            usable_bytes: plan.usable_bytes,
            meta_slice: None,
            wrote_block_gpt: false,
        });
    }

    let lock_file = backing.as_file();
    let wrote_block_gpt = backing.is_block();
    let expected_meta_uuid = if plan.has_config {
        Some(plan.meta_part_uuid.ok_or_else(|| {
            anyhow::anyhow!(
                "plan with has_config=true on {} missing planned meta_part_uuid",
                path.display()
            )
        })?)
    } else {
        None
    };
    let written = write_and_lookup_member_gpt(MemberGptWrite {
        path,
        file: lock_file,
        dev_len: plan.dev_len,
        logical_bs: plan.logical_bs,
        disk_guid: plan.disk_guid,
        specs: &plan.specs,
        payload_uuid: plan.payload_part_uuid,
        meta_uuid: expected_meta_uuid,
    })?;
    let (payload_start, payload_len) = (written.payload_start, written.payload_len);

    let (meta_start, meta_len, meta_part_uuid, meta_slice) =
        match (written.meta_range, expected_meta_uuid) {
            (Some((s, l)), Some(mu)) => {
                debug_assert_eq!(l, plan.meta_len);
                let fdev = backing
                    .clone_file_dev()
                    .with_context(|| format!("clone member disk fd ({})", path.display()))?;
                let slice = fdev
                    .slice(s, l)
                    .with_context(|| format!("metadata slice on {}", path.display()))?;
                (Some(s), Some(l), Some(mu), Some(slice))
            }
            _ => (None, None, None, None),
        };

    Ok(FormattedMember {
        part_uuid: plan.payload_part_uuid,
        meta_part_uuid,
        has_config: plan.has_config,
        payload_start,
        payload_len,
        meta_start,
        meta_len,
        usable_bytes: plan.usable_bytes,
        meta_slice,
        wrote_block_gpt,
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
