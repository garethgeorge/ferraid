//! Member-disk formatting primitives: the ONE place the crash-safety-critical
//! formatting sequence exists, shared by every path that stamps, probes,
//! prepares, or wipes a member disk — offline `create`
//! (`ferraid_control::admin::pool_create`), offline `add`/`remove`/`wipe`
//! (`ferraid_control::admin::pool_admin`), daemon boot
//! ([`crate::coordinator::boot`]), and live replace
//! ([`crate::coordinator::replace`]).
//!
//! # The ordering invariant
//!
//! **A parity disk's intent log must read ALL-DIRTY, durably, BEFORE any
//! config commit that could make its parity content stale is durable.**
//! Two pairings fall out of it, and each has exactly one home in this module:
//!
//! - **Create implies mark-all-dirty.** [`format_parity_intent`] welds
//!   `IntentLog::create` and durable `mark_dirty(0..region_count)` together so
//!   no caller can format a log and forget the marks.
//! - **Stale-log check on open.** [`open_parity_intent`] validates array UUID,
//!   region geometry, and `parity_epoch` against `expected` so no open path can
//!   silently trust a stale intent bitmap.
//!
//! # Slice / GPT encapsulation boundary
//!
//! All UEFI GPT layout planning, reading, writing, and partition-table reread
//! (`BLKRRPART`) for member disks live behind the high-level operations in
//! this module ([`plan_gpt_member`], [`commit_gpt_member`],
//! [`probe_zero_touch_member`], [`find_member_gpt_layout`],
//! [`prepare_spare_disk`], and [`wipe_member_slices_locked`]) so callers outside `disk/`
//! never import GPT internals directly.

use std::collections::BTreeSet;
use std::fs::File;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail, ensure};
use ferraid_core::blockdev::{AlignedBuf, BLOCK_ALIGN, BlockDev, DevError};
use ferraid_core::format::config_page::CONFIG_MIN_BYTES;
use ferraid_core::format::sealed::PAGE_SIZE;
use ferraid_core::intent::{IntentError, IntentLog, IntentParams};
use ferraid_core::layout::align_down;
use ferraid_core::meta::{
    ConfigPlacement, Guid, MemberRole, MetaPartUuid, PartUuid, PayloadPartUuid,
};

use crate::disk::device::{
    AccessKind, DeviceKey, ExclusiveBacking, ReadWrite, fill_random_bytes,
    lookup_kernel_partition_for_dev, lookup_kernel_partition_table, open_exclusive_backing,
    open_inspect_backing, read_aligned_at, resolve_parent_dev_num,
};
use crate::disk::fs_atomic::{RegularFileSize, ensure_sized_regular_file, mon_group_gid};
use crate::disk::gpt::{
    self, DEFAULT_META_PARTITION_BYTES, FERRAID_INTENT_TYPE_GUID, FERRAID_INTENT_TYPE_GUID_BYTES,
    FERRAID_META_TYPE_GUID, FERRAID_META_TYPE_GUID_BYTES, FERRAID_PARITY_TYPE_GUID_BYTES, GptTable,
    generate_gpt_uuid, plan_append_meta_partition, plan_member_gpt, reread_partition_table,
    try_read_gpt_any_lbs, write_gpt_layout,
};
use crate::disk::identity_bind::guid_eq;
use crate::disk::preflight::{
    VerifiedTarget, check_mounts_and_holders_for_backing, probe_sealed_config_or_intent,
};

/// Tail reservation policy (`(has_config, reserve_tail_bytes)`) for a fresh
/// disk of `role` under `placement`.
pub fn placement_tail_policy(placement: ConfigPlacement, role: MemberRole) -> (bool, u64) {
    match placement {
        ConfigPlacement::All => (true, DEFAULT_META_PARTITION_BYTES),
        ConfigPlacement::Parity => (role == MemberRole::Parity, DEFAULT_META_PARTITION_BYTES),
        ConfigPlacement::Host => (false, 0),
    }
}

/// The array-wide intent geometry bound to a specific parity member's GPT
/// `part_uuid`: one dirty-region bit per region of parity coverage.
pub fn intent_params(
    uuid: [u8; 16],
    parity_part_uuid: [u8; 16],
    region_size: u64,
    parity_cover: u64,
) -> IntentParams {
    IntentParams::new(
        uuid,
        parity_part_uuid,
        region_size,
        parity_cover.div_ceil(region_size).max(1),
    )
}

/// Like [`intent_params`], additionally binding `parity_epoch` into the intent
/// header (`MemberMeta.parity_epoch`) for stale-parity fencing.
pub fn intent_params_with_epoch(
    uuid: [u8; 16],
    parity_part_uuid: [u8; 16],
    region_size: u64,
    parity_cover: u64,
    parity_epoch: u64,
) -> IntentParams {
    intent_params(uuid, parity_part_uuid, region_size, parity_cover).with_epoch(parity_epoch)
}

/// Create a fresh intent log in `window` and durably mark EVERY region dirty.
/// Both steps flush before returning; `Ok` means the all-dirty state is durable.
pub async fn format_parity_intent<D: BlockDev>(
    window: D,
    iparams: &IntentParams,
) -> Result<IntentLog<D>, IntentError> {
    let log = IntentLog::create(window, iparams.clone()).await?;
    log.mark_dirty(0..iparams.region_count()).await?;
    Ok(log)
}

/// Ensure a daemon-owned host intent-log file exists with mode `0600` and is
/// at least `min_len` bytes long (without truncating an already-large-enough
/// existing file), creating ancestor directories with mode `0750`.
pub fn ensure_external_intent_file(path: &Path, min_len: u64) -> Result<()> {
    ensure_sized_regular_file(
        path,
        RegularFileSize::AtLeast(min_len),
        0o600,
        0o750,
        mon_group_gid(),
        None,
        false,
    )
    .with_context(|| format!("ensure external intent file {}", path.display()))
}

/// Create/size a parity member's host intent file at `path` and durably
/// format + mark all regions dirty.
pub fn format_host_intent_file(path: &Path, iparams: &IntentParams) -> Result<()> {
    ensure_external_intent_file(path, iparams.device_len_required())?;
    let idev = open_exclusive_backing::<ReadWrite>(path)
        .with_context(|| format!("open host intent file {}", path.display()))?
        .into_file_dev()?;
    smol::block_on(format_parity_intent(idev, iparams))
        .with_context(|| format!("format host intent file {}", path.display()))?;
    Ok(())
}

/// Open one parity disk's intent log, validating the stored array UUID.
/// `Ok(None)` means the window holds no usable log — blank, damaged beyond
/// both header slots, or failing [`IntentParams::matches_expected`] (geometry
/// or `parity_epoch` mismatch).
pub async fn open_parity_intent<D: BlockDev>(
    window: D,
    uuid: [u8; 16],
    expected: Option<&IntentParams>,
) -> Result<Option<IntentLog<D>>> {
    match IntentLog::open(window).await {
        Ok(intent) => {
            if intent.params().array_uuid() != &uuid {
                bail!(
                    "intent log belongs to array {}, this array is {}",
                    Guid::from_bytes(*intent.params().array_uuid()),
                    Guid::from_bytes(uuid)
                );
            }
            if let Some(exp) = expected {
                let p = intent.params();
                if p.parity_part_uuid() != exp.parity_part_uuid() {
                    log::warn!(
                        "intent log parity_part_uuid ({}) disagrees with expected ({}); \
                         treating it as no valid log",
                        Guid::from_bytes(*p.parity_part_uuid()),
                        Guid::from_bytes(*exp.parity_part_uuid())
                    );
                }
                if p.parity_epoch() != exp.parity_epoch() {
                    log::warn!(
                        "intent log parity_epoch ({}) disagrees with config parity_epoch ({}); \
                         fencing stale parity log",
                        p.parity_epoch(),
                        exp.parity_epoch()
                    );
                }
                if !p.matches_expected(exp) {
                    if p.region_size() != exp.region_size()
                        || p.region_count() != exp.region_count()
                    {
                        log::warn!(
                            "intent log geometry ({} regions of {}) disagrees with the \
                             config ({} regions of {}); treating it as no valid log",
                            p.region_count(),
                            p.region_size(),
                            exp.region_count(),
                            exp.region_size()
                        );
                    }
                    return Ok(None);
                }
            }
            Ok(Some(intent))
        }
        Err(IntentError::NoValidHeader) => Ok(None),
        Err(e) => Err(anyhow::Error::new(e).context("open intent log")),
    }
}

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
        [] => bail!(
            "GPT disk {} has no adoptable data partition \
             (only Ferraid special, firmware, or swap partitions found)",
            path.display()
        ),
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
            bail!(
                "GPT disk {} has {} adoptable data partitions; specify a partition device directly \
                 (candidates: {list})",
                path.display(),
                many.len()
            );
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

/// Inspect `path` (held exclusively via `backing`) for zero-touch
/// [`ZeroTouchMember`] geometry and GPT `part_uuid`, operating strictly on
/// `backing` (zero `&Path` opens or re-stats).
///
/// Raw unpartitioned disks/files and legacy MBR disks are rejected cleanly.
pub fn probe_zero_touch_member<M: AccessKind>(
    path: &Path,
    backing: &ExclusiveBacking<M>,
) -> Result<ZeroTouchMember> {
    probe_zero_touch_member_with_gpt(path, backing).map(|(member, _)| member)
}

fn probe_zero_touch_member_with_gpt<M: AccessKind>(
    path: &Path,
    backing: &ExclusiveBacking<M>,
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
        bail!(
            "device {} has no valid UEFI GPT (GPT-only v2 does not support MBR or raw unpartitioned disks)",
            path.display()
        );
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

fn member_payload_label(role: MemberRole, pool_name: &str) -> String {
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
pub fn plan_gpt_member<M: AccessKind>(
    path: &Path,
    backing: &ExclusiveBacking<M>,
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
    let table = write_gpt_layout(
        lock_file,
        plan.dev_len,
        plan.logical_bs,
        plan.disk_guid,
        &plan.specs,
    )
    .with_context(|| format!("write GPT on disk ({})", path.display()))?;
    let wrote_block_gpt = backing.is_block();
    if let Err(e) = reread_partition_table(lock_file) {
        log::debug!("BLKRRPART on {} skipped: {e:#}", path.display());
    }

    let payload = table
        .find_by_part_uuid(plan.payload_part_uuid)
        .ok_or_else(|| {
            anyhow::anyhow!(
                "written GPT on {} missing planned payload partition {}",
                path.display(),
                plan.payload_part_uuid
            )
        })?;
    let payload_start = payload.start_bytes(plan.logical_bs);
    let payload_len = payload.len_bytes(plan.logical_bs);

    let (meta_start, meta_len, meta_part_uuid, meta_slice) = if plan.has_config {
        let expected_meta_uuid = plan.meta_part_uuid.ok_or_else(|| {
            anyhow::anyhow!(
                "plan with has_config=true on {} missing planned meta_part_uuid",
                path.display()
            )
        })?;
        let meta = table.find_by_part_uuid(expected_meta_uuid).ok_or_else(|| {
            anyhow::anyhow!(
                "written GPT on {} missing planned metadata partition {expected_meta_uuid}",
                path.display()
            )
        })?;
        let s = meta.start_bytes(plan.logical_bs);
        let l = meta.len_bytes(plan.logical_bs);
        debug_assert_eq!(l, plan.meta_len);
        let fdev = backing
            .clone_file_dev()
            .with_context(|| format!("clone member disk fd ({})", path.display()))?;
        let slice = fdev
            .slice(s, l)
            .with_context(|| format!("metadata slice on {}", path.display()))?;
        (Some(s), Some(l), Some(expected_meta_uuid), Some(slice))
    } else {
        (None, None, None, None)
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

fn read_member_gpt_table(path: &Path) -> Result<Option<gpt::GptTable>> {
    let backing = open_inspect_backing(path).with_context(|| format!("open {}", path.display()))?;
    Ok(try_read_gpt_any_lbs(
        backing.as_file(),
        backing.len_bytes(),
        u64::from(backing.logical_bs()),
        backing.is_block(),
    ))
}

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

/// Read-only inspection of a disk / image for a GPT member layout whose
/// payload partition carries `payload_uuid`.
pub fn find_member_gpt_layout_by_uuid(
    path: &Path,
    payload_uuid: PayloadPartUuid,
) -> Result<Option<MemberGptLayout>> {
    let Some(table) = read_member_gpt_table(path)? else {
        return Ok(None);
    };
    Ok(extract_member_gpt_layout(&table, path, Some(payload_uuid)))
}

/// Read-only inspection of a disk / image for a unique GPT member layout
/// (unique `FERRAID_PARITY_TYPE_GUID` or unique adoptable payload partition,
/// matched strictly by type with zero slot-1 fallback).
pub fn find_member_gpt_layout(path: &Path) -> Result<Option<MemberGptLayout>> {
    let Some(table) = read_member_gpt_table(path)? else {
        return Ok(None);
    };
    Ok(extract_member_gpt_layout(&table, path, None))
}

async fn zero_ab_header_pages<D: BlockDev>(
    dev: &D,
    zero_page: &AlignedBuf,
) -> Result<(), DevError> {
    if dev.len_bytes() >= PAGE_SIZE as u64 {
        dev.write_at(0, zero_page).await?;
    }
    if dev.len_bytes() >= CONFIG_MIN_BYTES {
        dev.write_at(PAGE_SIZE as u64, zero_page).await?;
    }
    dev.flush().await
}

fn has_nonzero_ab_header_pages(file: &File, logical_bs: u64, base: u64, len: u64) -> bool {
    let slots = if len >= CONFIG_MIN_BYTES {
        2u64
    } else if len >= PAGE_SIZE as u64 {
        1u64
    } else {
        0u64
    };
    let mut buf = AlignedBuf::new(PAGE_SIZE);
    for slot in 0..slots {
        let off = base + slot * PAGE_SIZE as u64;
        if read_aligned_at(file, logical_bs, off, buf.as_mut_slice()).is_ok()
            && buf.as_slice().iter().any(|&b| b != 0)
        {
            return true;
        }
    }
    false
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

/// Zero strictly the Ferraid v2 `ConfigPage` / `IntentHeaderPage` slices
/// authorized by `scope` on an already-locked [`ExclusiveBacking<ReadWrite>`].
///
/// Never wipes sibling partitions belonging to other active members or other
/// pools on shared disks. Returns `Ok(true)` if at least one authorized header
/// pair was wiped.
pub fn wipe_member_slices_locked(
    backing: &ExclusiveBacking<ReadWrite>,
    scope: &WipeScope,
) -> Result<bool> {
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
        let mut target_parts = gpt.find_by_type(&FERRAID_META_TYPE_GUID_BYTES);
        target_parts.extend(gpt.find_by_type(&FERRAID_INTENT_TYPE_GUID_BYTES));
        for part in target_parts {
            let p_start = part.start_bytes(gpt.logical_bs);
            let p_len = part.len_bytes(gpt.logical_bs);
            if !p_start.checked_add(p_len).is_some_and(|end| end <= len) {
                continue;
            }
            let part_uuid = part.part_uuid_typed();
            let is_target = part_uuid.is_some_and(|pu| scope.target_part_uuids.contains(&pu));
            let is_kept = part_uuid.is_some_and(|pu| scope.keep_part_uuids.contains(&pu));

            let should_wipe = if is_target {
                has_nonzero_ab_header_pages(file, lbs, p_start, p_len)
            } else if scope.allow_unowned_pool_headers && !is_kept {
                probe_sealed_config_or_intent(file, lbs, &fdev, p_start, p_len)
                    .is_some_and(|(_, g)| g == Some(scope.array_guid))
            } else {
                false
            };

            if should_wipe && let Ok(slice) = fdev.slice(p_start, p_len) {
                smol::block_on(zero_ab_header_pages(&slice, &zero_page)).with_context(|| {
                    format!("zero GPT part {} metadata on {key}", part.part_num)
                })?;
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
        let is_meta_or_intent = guid_eq(&id.gpt_type_guid, FERRAID_META_TYPE_GUID)
            || guid_eq(&id.gpt_type_guid, FERRAID_INTENT_TYPE_GUID);
        if !is_meta_or_intent {
            return Ok(false);
        }
        let should_wipe = if scope.target_part_uuids.contains(&id.part_uuid) {
            has_nonzero_ab_header_pages(file, lbs, 0, len)
        } else if scope.allow_unowned_pool_headers && !scope.keep_part_uuids.contains(&id.part_uuid)
        {
            probe_sealed_config_or_intent(file, lbs, &fdev, 0, len)
                .is_some_and(|(_, g)| g == Some(scope.array_guid))
        } else {
            false
        };
        if should_wipe {
            smol::block_on(zero_ab_header_pages(&fdev, &zero_page))
                .with_context(|| format!("zero partition metadata on {key}"))?;
            wiped = true;
        }
        return Ok(wiped);
    }

    if scope.allow_unowned_pool_headers
        && probe_sealed_config_or_intent(file, lbs, &fdev, 0, len)
            .is_some_and(|(_, g)| g == Some(scope.array_guid))
    {
        smol::block_on(zero_ab_header_pages(&fdev, &zero_page))
            .with_context(|| format!("zero raw container metadata on {key}"))?;
        wiped = true;
    }

    Ok(wiped)
}

/// Specification parameters for single-pass offloaded live spare preparation
/// ([`prepare_spare_disk`]). Geometry and backing file descriptor come strictly
/// from the caller's held [`VerifiedTarget<ReadWrite>`].
#[derive(Debug, Clone)]
pub struct SparePrepSpec {
    pub role: MemberRole,
    pub required_len: u64,
    pub has_config: bool,
    pub reserve_tail_bytes: u64,
    pub self_replace: bool,
    pub resuming: bool,
    /// Expected payload `UniquePartitionGUID` when reusing an existing GPT
    /// (`Some(rstate.new_part_uuid)` on resume; `Some(old_member.part_uuid)`
    /// on self-replace; `None` on fresh replacement).
    pub expected_payload_uuid: Option<PayloadPartUuid>,
    /// Expected metadata `UniquePartitionGUID` when reusing an existing GPT
    /// carrying config (`Some(rstate.new_meta_part_uuid)` on resume;
    /// `old_member.meta_part_uuid` on self-replace; `None` otherwise).
    pub expected_meta_uuid: Option<MetaPartUuid>,
    pub array_name: String,
    pub separate_meta_path: Option<PathBuf>,
}

/// Result of single-pass [`prepare_spare_disk`] returned to coordinator replace.
pub enum PreparedSpareLayout {
    /// Whole disk or `.img` formatted or reused with a GPT payload partition
    /// (+ optional metadata partition).
    WholeDisk {
        reused_existing: bool,
        part_uuid: PayloadPartUuid,
        meta_part_uuid: Option<MetaPartUuid>,
        payload_start: u64,
        payload_len: u64,
        meta_range: Option<(u64, u64)>,
    },
    /// Kernel partition node bound directly (+ optional sibling metadata node).
    PartitionNode {
        part_uuid: PayloadPartUuid,
        meta_part_uuid: Option<MetaPartUuid>,
        payload_len: u64,
        separate_meta: Option<(PathBuf, ExclusiveBacking<ReadWrite>)>,
    },
}

fn is_valid_payload_partition(p: &gpt::GptPartition, role: MemberRole) -> bool {
    if p.type_guid == FERRAID_META_TYPE_GUID_BYTES || p.type_guid == FERRAID_INTENT_TYPE_GUID_BYTES
    {
        return false;
    }
    if role == MemberRole::Data && p.type_guid == FERRAID_PARITY_TYPE_GUID_BYTES {
        return false;
    }
    true
}

fn reusable_member_gpt(
    table: &gpt::GptTable,
    role: MemberRole,
    required_len: u64,
    has_config: bool,
    expected_payload_uuid: PayloadPartUuid,
    expected_meta_uuid: Option<MetaPartUuid>,
) -> Option<(&gpt::GptPartition, Option<&gpt::GptPartition>)> {
    // Match strictly by expected payload GUID — zero slot-1 fallback.
    let payload = table
        .find_by_part_uuid(expected_payload_uuid)
        .filter(|p| is_valid_payload_partition(p, role))?;
    let tl = table.logical_bs;
    if payload.len_bytes(tl) < required_len {
        return None;
    }
    if !has_config {
        return Some((payload, None));
    }
    let meta = match expected_meta_uuid {
        Some(mu) => table
            .find_by_part_uuid(mu)
            .filter(|p| p.type_guid == FERRAID_META_TYPE_GUID_BYTES)?,
        None => table.find_unique_by_type(&FERRAID_META_TYPE_GUID_BYTES)?,
    };
    if meta.len_bytes(tl) < CONFIG_MIN_BYTES {
        return None;
    }
    Some((payload, Some(meta)))
}

/// Validate AND prepare a replacement / self-reattached / resumed spare disk
/// in a single blocking pass (called via `smol::unblock`), operating strictly
/// on the caller's held [`VerifiedTarget<ReadWrite>`] file descriptor (zero
/// `&Path` reopens of the spare target).
pub fn prepare_spare_disk(
    target: &VerifiedTarget<ReadWrite>,
    spec: &SparePrepSpec,
) -> Result<PreparedSpareLayout> {
    let backing = target.backing();
    let spare_path = target.path();
    let is_part = backing.is_partition();
    let is_block = backing.is_block();
    let dev_len = backing.len_bytes();
    let logical_bs = u64::from(backing.logical_bs()).max(512);
    let file = backing.as_file();

    // Case A: kernel partition node (self-reattach with sibling metadata node, or no-config partition).
    if is_part {
        let probed = probe_zero_touch_member(spare_path, backing)?;
        if spec.resuming
            && let Some(expected_pu) = spec.expected_payload_uuid
            && probed.part_uuid != expected_pu
        {
            bail!(
                "resumed partition {} carries part_uuid {} != expected {expected_pu}",
                spare_path.display(),
                probed.part_uuid
            );
        }
        if probed.usable_bytes < spec.required_len {
            bail!(
                "partition {} too small: {} < {}",
                spare_path.display(),
                probed.usable_bytes,
                spec.required_len
            );
        }

        if spec.has_config {
            if !spec.self_replace {
                bail!(
                    "replacement device {} is a partition node; this pool requires a whole disk \
                     to format payload + metadata partitions",
                    spare_path.display()
                );
            }
            let Some(ref meta_path) = spec.separate_meta_path else {
                bail!(
                    "reattach payload partition {} missing separate metadata partition path",
                    spare_path.display()
                );
            };
            let meta_backing = open_exclusive_backing::<ReadWrite>(meta_path)
                .with_context(|| format!("open metadata partition {}", meta_path.display()))?;
            check_mounts_and_holders_for_backing(meta_path, &meta_backing)
                .with_context(|| format!("preflight metadata partition {}", meta_path.display()))?;
            if !meta_backing.is_partition() {
                bail!(
                    "metadata path {} for reattach payload partition {} is not a kernel partition node",
                    meta_path.display(),
                    spare_path.display()
                );
            }
            let payload_parent = resolve_parent_dev_num(backing.dev_num().0, backing.dev_num().1);
            let meta_parent =
                resolve_parent_dev_num(meta_backing.dev_num().0, meta_backing.dev_num().1);
            if payload_parent.is_none() || meta_parent != payload_parent {
                bail!(
                    "metadata partition {} does not share a parent whole disk with payload partition {}",
                    meta_path.display(),
                    spare_path.display()
                );
            }
            let meta_parent_dev = meta_parent.expect("checked Some above");
            let meta_id = lookup_kernel_partition_table(
                meta_backing.dev_num().0,
                meta_backing.dev_num().1,
                meta_parent_dev,
            )
            .with_context(|| {
                format!(
                    "metadata partition {} has no verified parent GPT partition entry",
                    meta_path.display()
                )
            })?;
            if !guid_eq(&meta_id.gpt_type_guid, FERRAID_META_TYPE_GUID) {
                bail!(
                    "metadata partition {} has GPT type {}, expected {FERRAID_META_TYPE_GUID}",
                    meta_path.display(),
                    meta_id.gpt_type_guid
                );
            }
            let meta_part_uuid = MetaPartUuid::from_guid(meta_id.part_uuid.as_guid())
                .with_context(|| {
                    format!(
                        "metadata partition {} has all-zero PARTUUID",
                        meta_path.display()
                    )
                })?;
            if let Some(expected_mu) = spec.expected_meta_uuid
                && meta_part_uuid != expected_mu
            {
                bail!(
                    "metadata partition {} carries PARTUUID {} != expected {expected_mu}",
                    meta_path.display(),
                    meta_part_uuid
                );
            }
            let meta_len = meta_backing.len_bytes();
            if meta_len < CONFIG_MIN_BYTES {
                bail!(
                    "metadata partition {} too small ({meta_len} B < {CONFIG_MIN_BYTES} B)",
                    meta_path.display()
                );
            }
            return Ok(PreparedSpareLayout::PartitionNode {
                part_uuid: probed.part_uuid,
                meta_part_uuid: Some(meta_part_uuid),
                payload_len: probed.usable_bytes,
                separate_meta: Some((meta_path.clone(), meta_backing)),
            });
        }

        return Ok(PreparedSpareLayout::PartitionNode {
            part_uuid: probed.part_uuid,
            meta_part_uuid: None,
            payload_len: probed.usable_bytes,
            separate_meta: None,
        });
    }

    // Case B: whole disk or `.img` file — operate strictly on the held locked fd.
    if spec.self_replace || spec.resuming {
        if let Some(expected_pu) = spec.expected_payload_uuid
            && let Some(table) = try_read_gpt_any_lbs(file, dev_len, logical_bs, is_block)
            && let Some((payload, meta_opt)) = reusable_member_gpt(
                &table,
                spec.role,
                spec.required_len,
                spec.has_config,
                expected_pu,
                spec.expected_meta_uuid,
            )
        {
            let tl = table.logical_bs;
            let part_uuid = payload
                .payload_part_uuid()
                .context("reused payload partition has invalid or all-zero PARTUUID")?;
            let meta_part_uuid =
                match meta_opt {
                    Some(m) => Some(m.meta_part_uuid().context(
                        "reused metadata partition has invalid type or all-zero PARTUUID",
                    )?),
                    None => None,
                };
            return Ok(PreparedSpareLayout::WholeDisk {
                reused_existing: true,
                part_uuid,
                meta_part_uuid,
                payload_start: payload.start_bytes(tl),
                payload_len: payload.len_bytes(tl),
                meta_range: meta_opt.map(|p| (p.start_bytes(tl), p.len_bytes(tl))),
            });
        }
        // Resuming an interrupted rebuild MUST NEVER silently reformat the
        // spare (doing so would destroy granules 0..start_granule).
        if spec.resuming {
            bail!(
                "resumed spare {} does not carry expected GPT payload partition {:?} \
                 (or required metadata partition); refusing to reformat mid-rebuild",
                spare_path.display(),
                spec.expected_payload_uuid
            );
        }
    }

    let payload_label = member_payload_label(spec.role, &spec.array_name);
    let planned = plan_member_gpt(
        dev_len,
        logical_bs,
        spec.role,
        &payload_label,
        &spec.array_name,
        spec.has_config,
        spec.reserve_tail_bytes,
    )
    .with_context(|| {
        format!(
            "replacement GPT disk {} too small ({dev_len} bytes) for payload ({} bytes)",
            spare_path.display(),
            spec.required_len
        )
    })?;
    let planned_payload_len = planned.payload.len_bytes(logical_bs);
    if planned_payload_len < spec.required_len {
        bail!(
            "spare {} too small: GPT payload partition is {planned_payload_len} bytes, {} required",
            spare_path.display(),
            spec.required_len
        );
    }
    let planned_payload_uuid = planned
        .payload
        .payload_part_uuid()
        .context("planned payload partition has invalid or all-zero PARTUUID")?;
    let planned_meta_uuid = match planned.meta {
        Some(ref meta) => Some(
            meta.meta_part_uuid()
                .context("planned metadata partition has invalid type or all-zero PARTUUID")?,
        ),
        None => None,
    };

    let disk_guid = generate_gpt_uuid()?;
    let specs = planned.partitions();
    let table =
        write_gpt_layout(file, dev_len, logical_bs, disk_guid, &specs).context("write GPT")?;
    if let Err(e) = reread_partition_table(file) {
        log::debug!("BLKRRPART on spare {} skipped: {e:#}", spare_path.display());
    }

    let tl = table.logical_bs;
    let payload = table
        .find_by_part_uuid(planned_payload_uuid)
        .with_context(|| {
            format!("spare GPT missing written payload partition {planned_payload_uuid}")
        })?;
    let meta_opt = match planned_meta_uuid {
        Some(mu) => Some(
            table
                .find_by_part_uuid(mu)
                .with_context(|| format!("spare GPT missing written metadata partition {mu}"))?,
        ),
        None => None,
    };
    Ok(PreparedSpareLayout::WholeDisk {
        reused_existing: false,
        part_uuid: planned_payload_uuid,
        meta_part_uuid: planned_meta_uuid,
        payload_start: payload.start_bytes(tl),
        payload_len: payload.len_bytes(tl),
        meta_range: meta_opt.map(|p| (p.start_bytes(tl), p.len_bytes(tl))),
    })
}

/// Generate a fresh RFC 4122 v4 / variant 1 128-bit [`Guid`] from `getrandom(2)`
/// (identity generation lives in the daemon/engine only; `ferraid-core` stays
/// sim-pure).
pub fn generate_guid() -> Result<Guid> {
    let mut bytes = [0u8; 16];
    fill_random_bytes(&mut bytes)?;
    bytes[6] = (bytes[6] & 0x0F) | 0x40;
    bytes[8] = (bytes[8] & 0x3F) | 0x80;
    Ok(Guid(bytes))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::disk::preflight::{PreflightOpts, TargetRole, preflight_and_lock};
    use crate::test_support::temp_disk;
    use ferraid_core::config_store::{ConfigMirror, ReplicaId, read_best};
    use ferraid_core::file_dev::FileDev;
    use ferraid_core::meta::{
        ARRAY_META_FORMAT_VERSION, ArrayMeta, DEFAULT_IO_ALIGN, MemberMeta, MemberState, PartUuid,
        PoolGuid, PoolName,
    };
    use ferraid_core::parity::{DataSlot, ParityKind};
    use std::os::unix::fs::FileExt;

    const REGION: u64 = 16384;

    #[test]
    fn format_marks_all_dirty_and_reopens() {
        let uuid = [7u8; 16];
        let p_uuid = [0xA1u8; 16];
        let iparams = intent_params(uuid, p_uuid, REGION, 64 * REGION);
        let disk = temp_disk(iparams.device_len_required());
        let dev = FileDev::open(disk.path(), true).unwrap();

        let log = smol::block_on(format_parity_intent(dev.clone(), &iparams)).unwrap();
        assert_eq!(log.dirty_regions().len(), 64);
        drop(log);

        let reopened = smol::block_on(open_parity_intent(dev, uuid, Some(&iparams)))
            .unwrap()
            .expect("valid log");
        assert_eq!(reopened.dirty_regions().len(), 64);
    }

    #[test]
    fn stale_geometry_reads_as_no_valid_log() {
        let uuid = [7u8; 16];
        let p_uuid = [0xA2u8; 16];
        let iparams = intent_params(uuid, p_uuid, REGION, 64 * REGION);
        let disk = temp_disk(iparams.device_len_required());
        let dev = FileDev::open(disk.path(), true).unwrap();
        smol::block_on(format_parity_intent(dev.clone(), &iparams)).unwrap();

        let expected = intent_params(uuid, p_uuid, REGION / 2, 64 * REGION);
        let got = smol::block_on(open_parity_intent(dev, uuid, Some(&expected))).unwrap();
        assert!(got.is_none(), "stale geometry must filter to None");
    }

    #[test]
    fn mismatched_parity_part_uuid_reads_as_no_valid_log() {
        let uuid = [7u8; 16];
        let p_uuid = [0xA3u8; 16];
        let other_p_uuid = [0xB4u8; 16];
        let iparams = intent_params(uuid, p_uuid, REGION, 64 * REGION);
        let disk = temp_disk(iparams.device_len_required());
        let dev = FileDev::open(disk.path(), true).unwrap();
        smol::block_on(format_parity_intent(dev.clone(), &iparams)).unwrap();

        let expected = intent_params(uuid, other_p_uuid, REGION, 64 * REGION);
        let got = smol::block_on(open_parity_intent(dev, uuid, Some(&expected))).unwrap();
        assert!(
            got.is_none(),
            "mismatched parity_part_uuid must filter to None"
        );
    }

    #[test]
    fn unformatted_window_opens_as_none() {
        let disk = temp_disk(DEFAULT_META_PARTITION_BYTES);
        let dev = FileDev::open(disk.path(), true).unwrap();
        let got = smol::block_on(open_parity_intent(dev, [0u8; 16], None)).unwrap();
        assert!(got.is_none(), "blank window must read as no-valid-log");
    }

    #[test]
    fn stale_parity_epoch_reads_as_no_valid_log() {
        let uuid = [9u8; 16];
        let p_uuid = [0xA4u8; 16];
        let epoch0 = intent_params_with_epoch(uuid, p_uuid, REGION, 64 * REGION, 0);
        let disk = temp_disk(epoch0.device_len_required());
        let dev = FileDev::open(disk.path(), true).unwrap();

        let log = smol::block_on(format_parity_intent(dev.clone(), &epoch0)).unwrap();
        let all_regions: Vec<u64> = (0..epoch0.region_count()).collect();
        smol::block_on(log.clear_dirty(&all_regions)).unwrap();
        smol::block_on(log.set_clean_shutdown()).unwrap();
        assert_eq!(log.dirty_regions().len(), 0);
        drop(log);

        let reopened = smol::block_on(open_parity_intent(dev.clone(), uuid, Some(&epoch0)))
            .unwrap()
            .expect("matching epoch must open");
        assert_eq!(reopened.params().parity_epoch(), 0);
        assert_eq!(reopened.dirty_regions().len(), 0);
        drop(reopened);

        let epoch1 = intent_params_with_epoch(uuid, p_uuid, REGION, 64 * REGION, 1);
        let fenced = smol::block_on(open_parity_intent(dev, uuid, Some(&epoch1))).unwrap();
        assert!(
            fenced.is_none(),
            "mismatched parity_epoch must filter to None"
        );
    }

    #[test]
    fn format_find_and_wipe_gpt_member_roundtrip() {
        let disk_len = 64 << 20;
        let disk = temp_disk(disk_len);
        let array_guid = generate_guid().unwrap();

        let lock = open_exclusive_backing::<ReadWrite>(disk.path()).unwrap();
        let plan = plan_gpt_member(
            disk.path(),
            &lock,
            MemberRole::Parity,
            false,
            true,
            DEFAULT_META_PARTITION_BYTES,
            "tank",
        )
        .unwrap();
        let res = commit_gpt_member(disk.path(), &lock, &plan).unwrap();
        drop(lock);
        assert!(res.has_config);
        let meta_pu = res.meta_part_uuid.expect("metadata partition UUID");

        let meta = ArrayMeta {
            format_version: ARRAY_META_FORMAT_VERSION,
            config_placement: ConfigPlacement::All,
            array_guid: PoolGuid::try_from(array_guid).unwrap(),
            array_name: PoolName::new("tank").unwrap(),
            granule_size: 4096,
            region_size: REGION,
            io_align: DEFAULT_IO_ALIGN,
            expected_host_replicas: 0,
            members: vec![
                MemberMeta::new_data(
                    PayloadPartUuid::from_bytes([0x02; 16]).unwrap(),
                    DataSlot::new(0).unwrap(),
                    MemberState::Ok,
                    res.usable_bytes,
                    None,
                ),
                MemberMeta::new_parity(
                    res.part_uuid,
                    ParityKind::P,
                    MemberState::Ok,
                    res.usable_bytes,
                    0,
                    Some(meta_pu),
                    None,
                ),
            ],
            lineage: Vec::new(),
        };
        let array_guid = meta.array_guid.as_guid();
        let meta_slice = res.meta_slice.as_ref().unwrap().clone();
        smol::block_on(ConfigMirror::format(
            vec![(meta_slice, ReplicaId::Disk(meta_pu))],
            meta,
        ))
        .unwrap();

        let layout = find_member_gpt_layout(disk.path())
            .unwrap()
            .expect("GPT layout present");
        assert_eq!(layout.partition_count, 2);
        assert!(layout.payload_is_ferraid_parity);
        assert_eq!(layout.payload_part_uuid, res.part_uuid);
        assert_eq!(layout.meta_start, res.meta_start);
        assert_eq!(layout.meta_len, res.meta_len);
        assert_eq!(layout.meta_part_uuid, Some(meta_pu));
        drop(res);

        let wipe_scope = WipeScope {
            array_guid,
            target_part_uuids: BTreeSet::from([meta_pu.into()]),
            keep_part_uuids: BTreeSet::new(),
            allow_unowned_pool_headers: false,
        };
        let wipe_lock = open_exclusive_backing::<ReadWrite>(disk.path()).unwrap();
        assert!(wipe_member_slices_locked(&wipe_lock, &wipe_scope).unwrap());
        let fdev = FileDev::open(disk.path(), false).unwrap();
        let slice = fdev
            .slice(layout.meta_start.unwrap(), layout.meta_len.unwrap())
            .unwrap();
        assert!(smol::block_on(read_best(&slice, None)).unwrap().is_none());
        assert!(!wipe_member_slices_locked(&wipe_lock, &wipe_scope).unwrap());
    }

    #[test]
    fn adopt_selects_unique_non_firmware_payload_regardless_of_slot() {
        use crate::disk::gpt::{
            EFI_SYSTEM_TYPE_GUID_BYTES, GptPartition, LINUX_FILESYSTEM_TYPE_GUID_BYTES,
            LINUX_SWAP_TYPE_GUID_BYTES,
        };

        let dev_len = 16u64 << 20;
        let lbs = 512u64;

        // (a) ESP in slot 1 + Linux data in slot 3 -> adopts slot 3 (NOT ESP).
        {
            let disk = temp_disk(dev_len);
            let esp_uuid = generate_gpt_uuid().unwrap();
            let data_uuid = generate_gpt_uuid().unwrap();
            let specs = vec![
                GptPartition {
                    part_num: 1,
                    type_guid: EFI_SYSTEM_TYPE_GUID_BYTES,
                    part_uuid: esp_uuid,
                    first_lba: (1 << 20) / lbs,
                    last_lba: (2 << 20) / lbs - 1,
                    attributes: 0,
                    name: "esp".into(),
                },
                GptPartition {
                    part_num: 3,
                    type_guid: LINUX_FILESYSTEM_TYPE_GUID_BYTES,
                    part_uuid: data_uuid,
                    first_lba: (2 << 20) / lbs,
                    last_lba: (10 << 20) / lbs - 1,
                    attributes: 0,
                    name: "linux-data".into(),
                },
            ];
            write_gpt_layout(
                disk.as_file(),
                dev_len,
                lbs,
                generate_gpt_uuid().unwrap(),
                &specs,
            )
            .unwrap();
            let lock = open_exclusive_backing::<ReadWrite>(disk.path()).unwrap();
            let probed = probe_zero_touch_member(disk.path(), &lock).unwrap();
            assert_eq!(
                probed.part_uuid.as_guid(),
                gpt::gpt_bytes_to_guid(&data_uuid)
            );
            assert_eq!(probed.payload_len, 8 << 20);
        }

        // (b) ESP in slot 1 + 2 Linux data partitions -> errors listing BOTH part_uuids.
        {
            let disk = temp_disk(dev_len);
            let data_a = generate_gpt_uuid().unwrap();
            let data_b = generate_gpt_uuid().unwrap();
            let specs = vec![
                GptPartition {
                    part_num: 1,
                    type_guid: EFI_SYSTEM_TYPE_GUID_BYTES,
                    part_uuid: generate_gpt_uuid().unwrap(),
                    first_lba: (1 << 20) / lbs,
                    last_lba: (2 << 20) / lbs - 1,
                    attributes: 0,
                    name: "esp".into(),
                },
                GptPartition {
                    part_num: 2,
                    type_guid: LINUX_FILESYSTEM_TYPE_GUID_BYTES,
                    part_uuid: data_a,
                    first_lba: (2 << 20) / lbs,
                    last_lba: (6 << 20) / lbs - 1,
                    attributes: 0,
                    name: "data-a".into(),
                },
                GptPartition {
                    part_num: 3,
                    type_guid: LINUX_FILESYSTEM_TYPE_GUID_BYTES,
                    part_uuid: data_b,
                    first_lba: (6 << 20) / lbs,
                    last_lba: (10 << 20) / lbs - 1,
                    attributes: 0,
                    name: "data-b".into(),
                },
            ];
            write_gpt_layout(
                disk.as_file(),
                dev_len,
                lbs,
                generate_gpt_uuid().unwrap(),
                &specs,
            )
            .unwrap();
            let lock = open_exclusive_backing::<ReadWrite>(disk.path()).unwrap();
            let err = probe_zero_touch_member(disk.path(), &lock).unwrap_err();
            let msg = format!("{err:#}");
            assert!(
                msg.contains(&gpt::format_gpt_guid(&data_a))
                    && msg.contains(&gpt::format_gpt_guid(&data_b)),
                "ambiguity error must list both candidate part_uuids: {msg}"
            );
        }

        // (c) FERRAID_META_TYPE_GUID in slot 1 + data in slot 2 -> adopts slot 2.
        {
            let disk = temp_disk(dev_len);
            let data_uuid = generate_gpt_uuid().unwrap();
            let specs = vec![
                GptPartition {
                    part_num: 1,
                    type_guid: FERRAID_META_TYPE_GUID_BYTES,
                    part_uuid: generate_gpt_uuid().unwrap(),
                    first_lba: (1 << 20) / lbs,
                    last_lba: (2 << 20) / lbs - 1,
                    attributes: 0,
                    name: "meta".into(),
                },
                GptPartition {
                    part_num: 2,
                    type_guid: LINUX_FILESYSTEM_TYPE_GUID_BYTES,
                    part_uuid: data_uuid,
                    first_lba: (2 << 20) / lbs,
                    last_lba: (10 << 20) / lbs - 1,
                    attributes: 0,
                    name: "data".into(),
                },
            ];
            write_gpt_layout(
                disk.as_file(),
                dev_len,
                lbs,
                generate_gpt_uuid().unwrap(),
                &specs,
            )
            .unwrap();
            let lock = open_exclusive_backing::<ReadWrite>(disk.path()).unwrap();
            let probed = probe_zero_touch_member(disk.path(), &lock).unwrap();
            assert_eq!(
                probed.part_uuid.as_guid(),
                gpt::gpt_bytes_to_guid(&data_uuid)
            );
        }

        // (d) Linux Swap in slot 1 + data in slot 2 -> adopts slot 2 (NOT swap).
        {
            let disk = temp_disk(dev_len);
            let data_uuid = generate_gpt_uuid().unwrap();
            let specs = vec![
                GptPartition {
                    part_num: 1,
                    type_guid: LINUX_SWAP_TYPE_GUID_BYTES,
                    part_uuid: generate_gpt_uuid().unwrap(),
                    first_lba: (1 << 20) / lbs,
                    last_lba: (2 << 20) / lbs - 1,
                    attributes: 0,
                    name: "swap".into(),
                },
                GptPartition {
                    part_num: 2,
                    type_guid: LINUX_FILESYSTEM_TYPE_GUID_BYTES,
                    part_uuid: data_uuid,
                    first_lba: (2 << 20) / lbs,
                    last_lba: (10 << 20) / lbs - 1,
                    attributes: 0,
                    name: "data".into(),
                },
            ];
            write_gpt_layout(
                disk.as_file(),
                dev_len,
                lbs,
                generate_gpt_uuid().unwrap(),
                &specs,
            )
            .unwrap();
            let lock = open_exclusive_backing::<ReadWrite>(disk.path()).unwrap();
            let probed = probe_zero_touch_member(disk.path(), &lock).unwrap();
            assert_eq!(
                probed.part_uuid.as_guid(),
                gpt::gpt_bytes_to_guid(&data_uuid)
            );
        }
    }

    #[test]
    fn plan_and_commit_adopt_data_in_slot_3_appends_meta_with_exact_guids() {
        use crate::disk::gpt::{
            BIOS_BOOT_TYPE_GUID_BYTES, EFI_SYSTEM_TYPE_GUID_BYTES, GptPartition,
            LINUX_FILESYSTEM_TYPE_GUID_BYTES,
        };

        let dev_len = 16u64 << 20;
        let lbs = 512u64;

        // Case 1: slots 1 & 2 occupied by ESP + BIOS Boot, data in slot 3 -> meta appended into slot 4.
        // Case 2: slots 1 & 2 free, data in slot 3 -> meta appended into free slot 1.
        for occupy_1_2 in [true, false] {
            let disk = temp_disk(dev_len);
            let data_uuid = generate_gpt_uuid().unwrap();
            let data_part_uuid = PartUuid::try_new(gpt::gpt_bytes_to_guid(&data_uuid)).unwrap();
            let mut specs = Vec::new();
            if occupy_1_2 {
                specs.push(GptPartition {
                    part_num: 1,
                    type_guid: EFI_SYSTEM_TYPE_GUID_BYTES,
                    part_uuid: generate_gpt_uuid().unwrap(),
                    first_lba: (1 << 20) / lbs,
                    last_lba: (2 << 20) / lbs - 1,
                    attributes: 0,
                    name: "esp".into(),
                });
                specs.push(GptPartition {
                    part_num: 2,
                    type_guid: BIOS_BOOT_TYPE_GUID_BYTES,
                    part_uuid: generate_gpt_uuid().unwrap(),
                    first_lba: (2 << 20) / lbs,
                    last_lba: (3 << 20) / lbs - 1,
                    attributes: 0,
                    name: "bios".into(),
                });
            }
            specs.push(GptPartition {
                part_num: 3,
                type_guid: LINUX_FILESYSTEM_TYPE_GUID_BYTES,
                part_uuid: data_uuid,
                first_lba: (3 << 20) / lbs,
                last_lba: (11 << 20) / lbs - 1,
                attributes: 0,
                name: "data-slot3".into(),
            });
            let orig_disk_guid = generate_gpt_uuid().unwrap();
            write_gpt_layout(disk.as_file(), dev_len, lbs, orig_disk_guid, &specs).unwrap();

            let lock = open_exclusive_backing::<ReadWrite>(disk.path()).unwrap();
            let plan = plan_gpt_member(
                disk.path(),
                &lock,
                MemberRole::Data,
                true,
                true,
                0,
                "adoptpool",
            )
            .unwrap();
            assert_eq!(plan.payload_part_uuid.as_guid(), data_part_uuid.as_guid());
            let planned_meta_uuid = plan.meta_part_uuid.expect("planned meta UUID");

            let fmt = commit_gpt_member(disk.path(), &lock, &plan).unwrap();
            drop(lock);
            assert_eq!(fmt.part_uuid.as_guid(), data_part_uuid.as_guid());
            assert_eq!(fmt.meta_part_uuid, Some(planned_meta_uuid));
            assert_eq!(fmt.payload_start, 3 << 20);
            assert_eq!(fmt.payload_len, 8 << 20);
            assert!(fmt.meta_slice.is_some());

            // Verify on-disk GPT carries exact GUIDs and preserved slot 3 + expected meta slot.
            let tbl = read_member_gpt_table(disk.path()).unwrap().unwrap();
            assert_eq!(tbl.disk_guid, orig_disk_guid);
            let on_disk_payload = tbl.find_by_part_uuid(data_part_uuid).unwrap();
            assert_eq!(on_disk_payload.part_num, 3);
            let on_disk_meta = tbl.find_by_part_uuid(planned_meta_uuid).unwrap();
            assert_eq!(on_disk_meta.part_num, if occupy_1_2 { 4 } else { 1 });

            // Write ArrayMeta referencing exact GUIDs into the meta slice and verify readback.
            let meta = ArrayMeta {
                format_version: ARRAY_META_FORMAT_VERSION,
                config_placement: ConfigPlacement::All,
                array_guid: PoolGuid::try_from(generate_guid().unwrap()).unwrap(),
                array_name: PoolName::new("adoptpool").unwrap(),
                granule_size: 4096,
                region_size: REGION,
                io_align: DEFAULT_IO_ALIGN,
                expected_host_replicas: 0,
                members: vec![
                    MemberMeta::new_data(
                        fmt.part_uuid,
                        DataSlot::new(0).unwrap(),
                        MemberState::Ok,
                        fmt.usable_bytes,
                        fmt.meta_part_uuid,
                    ),
                    MemberMeta::new_parity(
                        PayloadPartUuid::from_bytes([0x55; 16]).unwrap(),
                        ParityKind::P,
                        MemberState::Ok,
                        fmt.usable_bytes,
                        0,
                        None,
                        None,
                    ),
                ],
                lineage: Vec::new(),
            };
            smol::block_on(ConfigMirror::format(
                vec![(fmt.meta_slice.unwrap(), ReplicaId::Disk(planned_meta_uuid))],
                meta,
            ))
            .unwrap();
        }
    }

    #[test]
    fn prepare_spare_disk_resume_in_gpt_slot_3_reuses_without_reformat() {
        use crate::disk::gpt::{
            EFI_SYSTEM_TYPE_GUID_BYTES, GptPartition, LINUX_FILESYSTEM_TYPE_GUID_BYTES,
        };

        let dev_len = 16u64 << 20;
        let lbs = 512u64;
        let disk = temp_disk(dev_len);

        let dummy_slot1_uuid = generate_gpt_uuid().unwrap();
        let resumed_payload_raw = generate_gpt_uuid().unwrap();
        let resumed_meta_raw = generate_gpt_uuid().unwrap();
        let resumed_payload_uuid =
            PartUuid::try_new(gpt::gpt_bytes_to_guid(&resumed_payload_raw)).unwrap();
        let resumed_meta_uuid =
            PartUuid::try_new(gpt::gpt_bytes_to_guid(&resumed_meta_raw)).unwrap();

        let payload_start = 4u64 << 20;
        let payload_len = 8u64 << 20;
        let meta_start = 12u64 << 20;
        let meta_len = 1u64 << 20;

        let specs = vec![
            GptPartition {
                part_num: 1,
                type_guid: EFI_SYSTEM_TYPE_GUID_BYTES,
                part_uuid: dummy_slot1_uuid,
                first_lba: (1 << 20) / lbs,
                last_lba: (2 << 20) / lbs - 1,
                attributes: 0,
                name: "dummy-slot-1".into(),
            },
            GptPartition {
                part_num: 3,
                type_guid: LINUX_FILESYSTEM_TYPE_GUID_BYTES,
                part_uuid: resumed_payload_raw,
                first_lba: payload_start / lbs,
                last_lba: (payload_start + payload_len) / lbs - 1,
                attributes: 0,
                name: "resumed-spare-slot-3".into(),
            },
            GptPartition {
                part_num: 4,
                type_guid: FERRAID_META_TYPE_GUID_BYTES,
                part_uuid: resumed_meta_raw,
                first_lba: meta_start / lbs,
                last_lba: (meta_start + meta_len) / lbs - 1,
                attributes: 0,
                name: "resumed-meta-slot-4".into(),
            },
        ];
        write_gpt_layout(
            disk.as_file(),
            dev_len,
            lbs,
            generate_gpt_uuid().unwrap(),
            &specs,
        )
        .unwrap();

        // Populate granules 0..start_granule (first 64 KiB of slot 3 payload)
        // with a recognizable sentinel pattern and snapshot primary GPT bytes.
        let sentinel = vec![0x5Au8; 64 << 10];
        disk.as_file()
            .write_all_at(&sentinel, payload_start)
            .unwrap();
        let mut gpt_head_before = vec![0u8; (34 * lbs) as usize];
        disk.as_file()
            .read_exact_at(&mut gpt_head_before, 0)
            .unwrap();

        let spec = SparePrepSpec {
            role: MemberRole::Data,
            required_len: payload_len,
            has_config: true,
            reserve_tail_bytes: DEFAULT_META_PARTITION_BYTES,
            self_replace: false,
            resuming: true,
            expected_payload_uuid: Some(
                PayloadPartUuid::from_guid(resumed_payload_uuid.as_guid()).unwrap(),
            ),
            expected_meta_uuid: Some(MetaPartUuid::from_guid(resumed_meta_uuid.as_guid()).unwrap()),
            array_name: "resumepool".into(),
            separate_meta_path: None,
        };
        let target = VerifiedTarget::for_existing_member(
            disk.path().to_path_buf(),
            open_exclusive_backing::<ReadWrite>(disk.path()).unwrap(),
        )
        .unwrap();

        let layout = prepare_spare_disk(&target, &spec).expect("resume in slot 3 must succeed");
        match layout {
            PreparedSpareLayout::WholeDisk {
                reused_existing,
                part_uuid,
                meta_part_uuid,
                payload_start: got_start,
                payload_len: got_len,
                meta_range,
            } => {
                assert!(reused_existing, "resumed spare must reuse existing GPT");
                assert_eq!(part_uuid.as_guid(), resumed_payload_uuid.as_guid());
                assert_eq!(
                    meta_part_uuid.map(MetaPartUuid::as_guid),
                    Some(resumed_meta_uuid.as_guid())
                );
                assert_eq!(got_start, payload_start);
                assert_eq!(got_len, payload_len);
                assert_eq!(meta_range, Some((meta_start, meta_len)));
            }
            PreparedSpareLayout::PartitionNode { .. } => panic!("expected WholeDisk"),
        }

        // Primary GPT sectors and granules 0..start_granule must be byte-for-byte untouched!
        let mut gpt_head_after = vec![0u8; gpt_head_before.len()];
        disk.as_file()
            .read_exact_at(&mut gpt_head_after, 0)
            .unwrap();
        assert_eq!(gpt_head_after, gpt_head_before, "GPT must not be rewritten");

        let mut got_sentinel = vec![0u8; sentinel.len()];
        disk.as_file()
            .read_exact_at(&mut got_sentinel, payload_start)
            .unwrap();
        assert_eq!(
            got_sentinel, sentinel,
            "granules 0..start_granule must stay untouched"
        );

        // Resuming with a non-matching expected_payload_uuid MUST fail without reformatting!
        let bad_spec = SparePrepSpec {
            expected_payload_uuid: Some(PayloadPartUuid::from_bytes([0x99; 16]).unwrap()),
            ..spec
        };
        let err = prepare_spare_disk(&target, &bad_spec)
            .err()
            .expect("mismatched resume UUID must fail");
        let msg = format!("{err:#}");
        assert!(
            msg.contains("refusing to reformat mid-rebuild"),
            "unexpected error: {msg}"
        );
        disk.as_file()
            .read_exact_at(&mut gpt_head_after, 0)
            .unwrap();
        assert_eq!(
            gpt_head_after, gpt_head_before,
            "failed resume must not mutate GPT"
        );
    }

    #[test]
    fn prepare_spare_disk_resuming_without_expected_uuid_refuses_reformat() {
        let disk = temp_disk(16 << 20);
        let mut head_before = [0u8; 4096];
        disk.as_file().read_exact_at(&mut head_before, 0).unwrap();

        let target = VerifiedTarget::for_existing_member(
            disk.path().to_path_buf(),
            open_exclusive_backing::<ReadWrite>(disk.path()).unwrap(),
        )
        .unwrap();
        let spec = SparePrepSpec {
            role: MemberRole::Data,
            array_name: "resumeguard".into(),
            has_config: true,
            required_len: 1 << 20,
            reserve_tail_bytes: 0,
            self_replace: false,
            resuming: true,
            expected_payload_uuid: None,
            expected_meta_uuid: None,
            separate_meta_path: None,
        };
        let err = prepare_spare_disk(&target, &spec)
            .err()
            .expect("resuming without expected UUID must refuse to reformat");
        let msg = format!("{err:#}");
        assert!(
            msg.contains("refusing to reformat mid-rebuild"),
            "unexpected error: {msg}"
        );
        let mut head_after = [0u8; 4096];
        disk.as_file().read_exact_at(&mut head_after, 0).unwrap();
        assert_eq!(head_after, head_before);
    }

    #[test]
    fn single_exclusive_rw_token_flows_from_preflight_through_plan_and_commit() {
        let disk = temp_disk(16 << 20);
        let target = preflight_and_lock::<ReadWrite>(
            disk.path(),
            TargetRole::DataAdd,
            PreflightOpts::default(),
        )
        .unwrap();

        // Exclusive lock stays continuously held from preflight through plan + commit.
        assert!(
            open_exclusive_backing::<ReadWrite>(disk.path()).is_err(),
            "lock must stay held immediately after preflight_and_lock"
        );

        let plan = plan_gpt_member(
            target.path(),
            target.backing(),
            MemberRole::Data,
            false,
            true,
            DEFAULT_META_PARTITION_BYTES,
            "singleopen",
        )
        .unwrap();
        assert!(
            open_exclusive_backing::<ReadWrite>(disk.path()).is_err(),
            "lock must stay held across plan_gpt_member"
        );

        let fmt = commit_gpt_member(target.path(), target.backing(), &plan).unwrap();
        assert!(
            open_exclusive_backing::<ReadWrite>(disk.path()).is_err(),
            "lock must stay held across commit_gpt_member"
        );
        assert_eq!(fmt.part_uuid, plan.payload_part_uuid);
        assert!(fmt.meta_part_uuid.is_some());

        // Verify the GPT was written directly to the held descriptor.
        let tbl = try_read_gpt_any_lbs(
            target.backing().as_file(),
            target.backing().len_bytes(),
            u64::from(target.backing().logical_bs()),
            target.backing().is_block(),
        )
        .expect("committed GPT readable through held fd");
        assert!(tbl.find_by_part_uuid(fmt.part_uuid).is_some());

        drop(fmt);
        drop(target);
        // Once dropped, lock is released.
        assert!(open_exclusive_backing::<ReadWrite>(disk.path()).is_ok());
    }

    #[test]
    fn prepare_spare_disk_formats_strictly_through_held_fd_immune_to_path_swap() {
        use crate::test_support::tempdir;

        let dir = tempdir();
        let spare_path = dir.path().join("spare.img");
        let decoy_path = dir.path().join("decoy.img");
        let dev_len = 16u64 << 20;

        {
            let f = std::fs::File::create(&spare_path).unwrap();
            f.set_len(dev_len).unwrap();
            let d = std::fs::File::create(&decoy_path).unwrap();
            d.set_len(dev_len).unwrap();
        }

        // Single-open preflight locks the original `spare.img` inode.
        let target = preflight_and_lock::<ReadWrite>(
            &spare_path,
            TargetRole::DataReplace,
            PreflightOpts::default(),
        )
        .unwrap();

        // Simulate a TOCTOU path swap: replace `spare.img` with `decoy.img` on disk!
        std::fs::rename(&decoy_path, &spare_path).unwrap();

        let spec = SparePrepSpec {
            role: MemberRole::Data,
            required_len: 8 << 20,
            has_config: true,
            reserve_tail_bytes: DEFAULT_META_PARTITION_BYTES,
            self_replace: false,
            resuming: false,
            expected_payload_uuid: None,
            expected_meta_uuid: None,
            array_name: "p05pool".into(),
            separate_meta_path: None,
        };
        let layout = prepare_spare_disk(&target, &spec).expect("prepare_spare_disk must succeed");
        let payload_pu = match layout {
            PreparedSpareLayout::WholeDisk {
                reused_existing,
                part_uuid,
                ..
            } => {
                assert!(!reused_existing);
                part_uuid
            }
            PreparedSpareLayout::PartitionNode { .. } => panic!("expected WholeDisk"),
        };

        // The held fd received the formatted GPT...
        let held_gpt = try_read_gpt_any_lbs(
            target.backing().as_file(),
            target.backing().len_bytes(),
            u64::from(target.backing().logical_bs()),
            target.backing().is_block(),
        )
        .expect("held fd must carry freshly written GPT");
        assert!(held_gpt.find_by_part_uuid(payload_pu).is_some());

        // ...while the swapped-in decoy file at `spare_path` stayed completely untouched!
        let decoy_gpt = read_member_gpt_table(&spare_path).unwrap();
        assert!(
            decoy_gpt.is_none(),
            "prepare_spare_disk must NEVER open or write to the swapped path"
        );
    }

    #[test]
    fn f1_wipe_member_slices_locked_isolates_shared_disk_siblings_and_clears_unowned_pool_headers()
    {
        use crate::disk::gpt::{GptPartition, gpt_bytes_to_guid};

        let dev_len = 16u64 << 20;
        let lbs = 512u64;
        let disk = temp_disk(dev_len);

        let pool_a = PoolGuid::from_bytes([0xA1; 16]).unwrap();
        let pool_b = PoolGuid::from_bytes([0xB2; 16]).unwrap();

        let target_meta_raw = generate_gpt_uuid().unwrap();
        let active_intent_raw = generate_gpt_uuid().unwrap();
        let foreign_intent_raw = generate_gpt_uuid().unwrap();
        let stale_unowned_raw = generate_gpt_uuid().unwrap();

        let target_meta_pu = PartUuid::try_from(gpt_bytes_to_guid(&target_meta_raw)).unwrap();
        let active_intent_pu = PartUuid::try_from(gpt_bytes_to_guid(&active_intent_raw)).unwrap();
        let foreign_intent_pu = PartUuid::try_from(gpt_bytes_to_guid(&foreign_intent_raw)).unwrap();
        let stale_unowned_pu = PartUuid::try_from(gpt_bytes_to_guid(&stale_unowned_raw)).unwrap();

        let specs = vec![
            GptPartition {
                part_num: 1,
                type_guid: FERRAID_META_TYPE_GUID_BYTES,
                part_uuid: target_meta_raw,
                first_lba: (1 << 20) / lbs,
                last_lba: (2 << 20) / lbs - 1,
                attributes: 0,
                name: "target-meta".into(),
            },
            GptPartition {
                part_num: 2,
                type_guid: FERRAID_INTENT_TYPE_GUID_BYTES,
                part_uuid: active_intent_raw,
                first_lba: (2 << 20) / lbs,
                last_lba: (3 << 20) / lbs - 1,
                attributes: 0,
                name: "active-intent".into(),
            },
            GptPartition {
                part_num: 3,
                type_guid: FERRAID_INTENT_TYPE_GUID_BYTES,
                part_uuid: foreign_intent_raw,
                first_lba: (3 << 20) / lbs,
                last_lba: (4 << 20) / lbs - 1,
                attributes: 0,
                name: "foreign-intent".into(),
            },
            GptPartition {
                part_num: 4,
                type_guid: FERRAID_META_TYPE_GUID_BYTES,
                part_uuid: stale_unowned_raw,
                first_lba: (4 << 20) / lbs,
                last_lba: (5 << 20) / lbs - 1,
                attributes: 0,
                name: "stale-unowned".into(),
            },
        ];
        write_gpt_layout(
            disk.as_file(),
            dev_len,
            lbs,
            generate_gpt_uuid().unwrap(),
            &specs,
        )
        .unwrap();

        let sample_doc = |pool: PoolGuid, meta_pu: PartUuid| ArrayMeta {
            format_version: ARRAY_META_FORMAT_VERSION,
            config_placement: ConfigPlacement::All,
            array_guid: pool,
            array_name: PoolName::new("shared").unwrap(),
            granule_size: 4096,
            region_size: 16384,
            io_align: DEFAULT_IO_ALIGN,
            expected_host_replicas: 0,
            members: vec![
                MemberMeta::new_data(
                    PayloadPartUuid::try_from(generate_guid().unwrap()).unwrap(),
                    DataSlot::new(0).unwrap(),
                    MemberState::Ok,
                    4 << 20,
                    Some(MetaPartUuid::from_guid(meta_pu.as_guid()).unwrap()),
                ),
                MemberMeta::new_parity(
                    PayloadPartUuid::try_from(generate_guid().unwrap()).unwrap(),
                    ParityKind::P,
                    MemberState::Ok,
                    4 << 20,
                    0,
                    None,
                    None,
                ),
            ],
            lineage: Vec::new(),
        };

        let backing = open_exclusive_backing::<ReadWrite>(disk.path()).unwrap();
        let fdev = backing.clone_file_dev().unwrap();
        // Stamp all 4 partitions with real Ferraid headers.
        smol::block_on(ConfigMirror::format(
            vec![(
                fdev.slice(1 << 20, 1 << 20).unwrap(),
                ReplicaId::Disk(MetaPartUuid::from_guid(target_meta_pu.as_guid()).unwrap()),
            )],
            sample_doc(pool_a, target_meta_pu),
        ))
        .unwrap();
        smol::block_on(format_parity_intent(
            fdev.slice(2 << 20, 1 << 20).unwrap(),
            &intent_params(
                *pool_a.as_bytes(),
                active_intent_pu.as_guid().0,
                REGION,
                64 * REGION,
            ),
        ))
        .unwrap();
        smol::block_on(format_parity_intent(
            fdev.slice(3 << 20, 1 << 20).unwrap(),
            &intent_params(
                *pool_b.as_bytes(),
                foreign_intent_pu.as_guid().0,
                REGION,
                64 * REGION,
            ),
        ))
        .unwrap();
        smol::block_on(ConfigMirror::format(
            vec![(
                fdev.slice(4 << 20, 1 << 20).unwrap(),
                ReplicaId::Disk(MetaPartUuid::from_guid(stale_unowned_pu.as_guid()).unwrap()),
            )],
            sample_doc(pool_a, stale_unowned_pu),
        ))
        .unwrap();

        // 1. Shared backing (`allow_unowned_pool_headers = false`): wipes ONLY `target_meta_pu`.
        let shared_scope = WipeScope {
            array_guid: pool_a.as_guid(),
            target_part_uuids: BTreeSet::from([target_meta_pu]),
            keep_part_uuids: BTreeSet::from([active_intent_pu]),
            allow_unowned_pool_headers: false,
        };
        assert!(wipe_member_slices_locked(&backing, &shared_scope).unwrap());
        assert!(
            probe_sealed_config_or_intent(backing.as_file(), lbs, &fdev, 1 << 20, 1 << 20)
                .is_none(),
            "target_meta_pu must be wiped"
        );
        assert!(
            probe_sealed_config_or_intent(backing.as_file(), lbs, &fdev, 2 << 20, 1 << 20)
                .is_some(),
            "active sibling intent on shared disk must NOT be wiped"
        );
        assert!(
            probe_sealed_config_or_intent(backing.as_file(), lbs, &fdev, 3 << 20, 1 << 20)
                .is_some(),
            "foreign pool intent on shared disk must NOT be wiped"
        );
        assert!(
            probe_sealed_config_or_intent(backing.as_file(), lbs, &fdev, 4 << 20, 1 << 20)
                .is_some(),
            "unowned header on shared disk must NOT be wiped when allow_unowned_pool_headers=false"
        );

        // 2. Unshared backing (`allow_unowned_pool_headers = true`): wipes ONLY unowned `pool_a`
        //    header (slot 4), preserving BOTH kept `active_intent_pu` (slot 2) and foreign `pool_b` (slot 3).
        let unshared_scope = WipeScope {
            array_guid: pool_a.as_guid(),
            target_part_uuids: BTreeSet::new(),
            keep_part_uuids: BTreeSet::from([active_intent_pu]),
            allow_unowned_pool_headers: true,
        };
        assert!(wipe_member_slices_locked(&backing, &unshared_scope).unwrap());
        assert!(
            probe_sealed_config_or_intent(backing.as_file(), lbs, &fdev, 4 << 20, 1 << 20)
                .is_none(),
            "stale unowned pool_a header must be wiped when allow_unowned_pool_headers=true"
        );
        assert!(
            probe_sealed_config_or_intent(backing.as_file(), lbs, &fdev, 2 << 20, 1 << 20)
                .is_some(),
            "kept active_intent_pu must NEVER be wiped"
        );
        assert!(
            probe_sealed_config_or_intent(backing.as_file(), lbs, &fdev, 3 << 20, 1 << 20)
                .is_some(),
            "foreign pool_b header must NEVER be wiped"
        );
    }

    #[test]
    fn f27_commit_gpt_member_rejects_mismatched_backing_device_key_or_length() {
        let disk_a = temp_disk(16 << 20);
        let disk_b = temp_disk(16 << 20);
        let lock_a = open_exclusive_backing::<ReadWrite>(disk_a.path()).unwrap();
        let lock_b = open_exclusive_backing::<ReadWrite>(disk_b.path()).unwrap();

        let plan = plan_gpt_member(
            disk_a.path(),
            &lock_a,
            MemberRole::Data,
            false,
            true,
            DEFAULT_META_PARTITION_BYTES,
            "bindpool",
        )
        .unwrap();

        let key_err = commit_gpt_member(disk_b.path(), &lock_b, &plan)
            .err()
            .expect("commit with mismatched DeviceKey must fail");
        assert!(
            format!("{key_err:#}").contains("does not match planned device"),
            "unexpected error: {key_err:#}"
        );
        drop(lock_b);
        assert!(
            read_member_gpt_table(disk_b.path()).unwrap().is_none(),
            "mismatched backing disk_b must stay untouched"
        );

        // Growing disk_a after planning must also be rejected before any write.
        lock_a.as_file().set_len(20 << 20).unwrap();
        drop(lock_a);
        let lock_a_grown = open_exclusive_backing::<ReadWrite>(disk_a.path()).unwrap();
        let len_err = commit_gpt_member(disk_a.path(), &lock_a_grown, &plan)
            .err()
            .expect("commit with changed backing length must fail");
        assert!(
            format!("{len_err:#}").contains("length changed since planning"),
            "unexpected error: {len_err:#}"
        );
        drop(lock_a_grown);
        assert!(
            read_member_gpt_table(disk_a.path()).unwrap().is_none(),
            "resized disk_a must stay untouched"
        );
    }

    #[test]
    fn wipe_member_slices_raw_container_respects_allow_unowned_pool_headers() {
        let raw = temp_disk(2 << 20);
        let pool_a = PoolGuid::try_from(generate_guid().unwrap()).unwrap();
        let meta_pu = PartUuid::try_from(generate_guid().unwrap()).unwrap();
        let doc = ArrayMeta {
            format_version: ARRAY_META_FORMAT_VERSION,
            config_placement: ConfigPlacement::All,
            array_guid: pool_a,
            array_name: PoolName::new("rawwipe").unwrap(),
            granule_size: 4096,
            region_size: REGION,
            io_align: DEFAULT_IO_ALIGN,
            expected_host_replicas: 0,
            members: vec![
                MemberMeta::new_data(
                    PayloadPartUuid::try_from(generate_guid().unwrap()).unwrap(),
                    DataSlot::new(0).unwrap(),
                    MemberState::Ok,
                    4 << 20,
                    Some(MetaPartUuid::from_guid(meta_pu.as_guid()).unwrap()),
                ),
                MemberMeta::new_parity(
                    PayloadPartUuid::try_from(generate_guid().unwrap()).unwrap(),
                    ParityKind::P,
                    MemberState::Ok,
                    4 << 20,
                    0,
                    None,
                    None,
                ),
            ],
            lineage: Vec::new(),
        };

        let backing = open_exclusive_backing::<ReadWrite>(raw.path()).unwrap();
        let fdev = backing.clone_file_dev().unwrap();
        let lbs = u64::from(backing.logical_bs());
        smol::block_on(ConfigMirror::format(
            vec![(
                fdev.slice(0, 1 << 20).unwrap(),
                ReplicaId::Disk(MetaPartUuid::from_guid(meta_pu.as_guid()).unwrap()),
            )],
            doc,
        ))
        .unwrap();

        let disallowed_scope = WipeScope {
            array_guid: pool_a.as_guid(),
            target_part_uuids: BTreeSet::new(),
            keep_part_uuids: BTreeSet::new(),
            allow_unowned_pool_headers: false,
        };
        assert!(!wipe_member_slices_locked(&backing, &disallowed_scope).unwrap());
        assert!(
            probe_sealed_config_or_intent(backing.as_file(), lbs, &fdev, 0, 1 << 20).is_some(),
            "raw container must stay untouched when allow_unowned_pool_headers=false"
        );

        let allowed_scope = WipeScope {
            allow_unowned_pool_headers: true,
            ..disallowed_scope
        };
        assert!(wipe_member_slices_locked(&backing, &allowed_scope).unwrap());
        assert!(
            probe_sealed_config_or_intent(backing.as_file(), lbs, &fdev, 0, 1 << 20).is_none(),
            "raw container matching array_guid must be wiped when allow_unowned_pool_headers=true"
        );
    }
}
