use anyhow::{Context, Result, bail};
use ferraid_core::format::config_page::CONFIG_MIN_BYTES;
use ferraid_core::meta::{MemberRole, MetaPartUuid, PayloadPartUuid};

use super::gpt_member::{
    MemberGptWrite, ZeroTouchMember, member_payload_label, probe_zero_touch_member,
    write_and_lookup_member_gpt,
};
use crate::disk::device::ReadWrite;
use crate::disk::gpt::{
    self, FERRAID_INTENT_TYPE_GUID_BYTES, FERRAID_META_TYPE_GUID_BYTES,
    FERRAID_PARITY_TYPE_GUID_BYTES, generate_gpt_uuid, plan_member_gpt, try_read_gpt_any_lbs,
};
use crate::disk::preflight::VerifiedTarget;

/// Specification parameters for single-pass offloaded live spare preparation
/// ([`prepare_spare_disk`]). Geometry and backing file descriptor come strictly
/// from the caller's held [`VerifiedTarget<ReadWrite>`].
#[derive(Debug, Clone)]
pub struct SparePrepSpec {
    pub role: MemberRole,
    pub required_len: u64,
    pub has_config: bool,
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
    /// Payload-only kernel partition node bound directly (external host config & intent).
    PartitionNode {
        part_uuid: PayloadPartUuid,
        payload_len: u64,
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
    // Require an explicit expected metadata partition GUID — never adopt an
    // unrelated `FERRAID_META_TYPE_GUID` partition by type alone.
    let expected_meta_uuid = expected_meta_uuid?;
    let meta = table
        .find_by_part_uuid(expected_meta_uuid)
        .filter(|p| p.type_guid == FERRAID_META_TYPE_GUID_BYTES)?;
    if meta.len_bytes(tl) < CONFIG_MIN_BYTES {
        return None;
    }
    Some((payload, Some(meta)))
}

/// Clean 2-mode disk policy: kernel partition leaves are strictly payload-only
/// (external host config and intent) and cannot host Ferraid metadata partitions.
pub(super) fn validate_partition_spare_spec(
    spare_path: &std::path::Path,
    has_config: bool,
) -> Result<()> {
    if has_config {
        bail!(
            "device {} is a kernel partition node; partition leaves cannot host \
             Ferraid metadata partitions (use whole disks or --host-only-config)",
            spare_path.display()
        );
    }
    Ok(())
}

pub(super) fn validate_partition_spare_probed(
    spare_path: &std::path::Path,
    probed: &ZeroTouchMember,
    spec: &SparePrepSpec,
) -> Result<PreparedSpareLayout> {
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
    Ok(PreparedSpareLayout::PartitionNode {
        part_uuid: probed.part_uuid,
        payload_len: probed.usable_bytes,
    })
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

    // Case A: kernel partition node (strictly payload-only; external host config & intent).
    if is_part {
        validate_partition_spare_spec(spare_path, spec.has_config)?;
        let probed = probe_zero_touch_member(spare_path, backing.as_backing_ref())?;
        return validate_partition_spare_probed(spare_path, &probed, spec);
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
        // spare (doing so would destroy bytes 0..start_bytes).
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
    let written = write_and_lookup_member_gpt(MemberGptWrite {
        path: spare_path,
        file,
        dev_len,
        logical_bs,
        disk_guid,
        specs: &specs,
        payload_uuid: planned_payload_uuid,
        meta_uuid: planned_meta_uuid,
    })?;
    Ok(PreparedSpareLayout::WholeDisk {
        reused_existing: false,
        part_uuid: planned_payload_uuid,
        meta_part_uuid: planned_meta_uuid,
        payload_start: written.payload_start,
        payload_len: written.payload_len,
        meta_range: written.meta_range,
    })
}
