use std::path::PathBuf;

use anyhow::{Context, Result, bail};
use ferraid_core::format::config_page::CONFIG_MIN_BYTES;
use ferraid_core::meta::{MemberRole, MetaPartUuid, PayloadPartUuid};

use super::gpt_member::{member_payload_label, probe_zero_touch_member};
use crate::disk::device::{
    ExclusiveBacking, ReadWrite, lookup_kernel_partition_table, open_exclusive_backing,
    resolve_parent_dev_num,
};
use crate::disk::gpt::{
    self, FERRAID_INTENT_TYPE_GUID_BYTES, FERRAID_META_TYPE_GUID, FERRAID_META_TYPE_GUID_BYTES,
    FERRAID_PARITY_TYPE_GUID_BYTES, generate_gpt_uuid, plan_member_gpt, reread_partition_table,
    try_read_gpt_any_lbs, write_gpt_layout,
};
use crate::disk::identity_bind::guid_eq;
use crate::disk::preflight::{VerifiedTarget, check_mounts_and_holders_for_backing};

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
