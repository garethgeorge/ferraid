use anyhow::{Context, Result, bail};
use ferraid_core::format::config_page::CONFIG_MIN_BYTES;
use ferraid_core::format::sealed::PAGE_SIZE;
use ferraid_core::meta::{
    ConfigPlacement, IntentPartUuid, MemberRole, MetaPartUuid, PayloadPartUuid,
};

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
    /// Minimum byte length required for a same-disk parity intent partition
    /// when `role == MemberRole::Parity && has_disk_intent` (`0` otherwise).
    pub required_intent_len: u64,
    pub config_placement: ConfigPlacement,
    pub has_config: bool,
    pub has_disk_intent: bool,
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
    /// Expected dedicated intent `UniquePartitionGUID` on this same parity
    /// spare when reusing an existing GPT under `IntentPlacement::OnDisk`
    /// (`Some(rstate.new_intent_part_uuid)` on resume;
    /// `old_member.intent_part_uuid()` on self-replace; `None` otherwise).
    pub expected_intent_uuid: Option<IntentPartUuid>,
    pub array_name: String,
}

/// Result of single-pass [`prepare_spare_disk`] returned to coordinator replace.
pub enum PreparedSpareLayout {
    /// Whole disk or `.img` formatted or reused with a GPT payload partition
    /// (+ optional metadata partition and optional same-disk parity intent partition).
    WholeDisk {
        reused_existing: bool,
        part_uuid: PayloadPartUuid,
        meta_part_uuid: Option<MetaPartUuid>,
        intent_part_uuid: Option<IntentPartUuid>,
        payload_start: u64,
        payload_len: u64,
        meta_range: Option<(u64, u64)>,
        intent_range: Option<(u64, u64)>,
    },
    /// Payload-only kernel partition node bound directly (`ConfigPlacement::Host`
    /// + `IntentPlacement::Host` only).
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

type ReusableGptParts<'a> = (
    &'a gpt::GptPartition,
    Option<&'a gpt::GptPartition>,
    Option<&'a gpt::GptPartition>,
);

#[allow(clippy::too_many_arguments)]
fn reusable_member_gpt<'a>(
    table: &'a gpt::GptTable,
    dev_len: u64,
    role: MemberRole,
    required_len: u64,
    required_intent_len: u64,
    has_config: bool,
    has_disk_intent: bool,
    expected_payload_uuid: PayloadPartUuid,
    expected_meta_uuid: Option<MetaPartUuid>,
    expected_intent_uuid: Option<IntentPartUuid>,
) -> Option<ReusableGptParts<'a>> {
    // Match strictly by expected payload GUID — zero slot-1 fallback.
    let payload = table
        .find_by_part_uuid(expected_payload_uuid)
        .filter(|p| is_valid_payload_partition(p, role))?;
    let tl = table.logical_bs;
    let payload_start = payload.start_bytes(tl);
    let payload_len = payload.len_bytes(tl);
    if payload_len < required_len
        || !payload_start
            .checked_add(payload_len)
            .is_some_and(|e| e <= dev_len)
    {
        return None;
    }

    let meta = if has_config {
        // Require an explicit expected metadata partition GUID — never adopt an
        // unrelated `FERRAID_META_TYPE_GUID` partition by type alone.
        let expected_meta_uuid = expected_meta_uuid?;
        let m = table
            .find_by_part_uuid(expected_meta_uuid)
            .filter(|p| p.type_guid == FERRAID_META_TYPE_GUID_BYTES)?;
        let m_start = m.start_bytes(tl);
        let m_len = m.len_bytes(tl);
        if m_len < CONFIG_MIN_BYTES || !m_start.checked_add(m_len).is_some_and(|e| e <= dev_len) {
            return None;
        }
        Some(m)
    } else {
        None
    };

    let intent = if role == MemberRole::Parity && has_disk_intent {
        let expected_intent_uuid = expected_intent_uuid?;
        let i = table
            .find_by_part_uuid(expected_intent_uuid)
            .filter(|p| p.type_guid == FERRAID_INTENT_TYPE_GUID_BYTES)?;
        let i_start = i.start_bytes(tl);
        let i_len = i.len_bytes(tl);
        let min_intent_len = required_intent_len.max((PAGE_SIZE * 2) as u64);
        if i_len < min_intent_len || !i_start.checked_add(i_len).is_some_and(|e| e <= dev_len) {
            return None;
        }
        Some(i)
    } else {
        None
    };

    Some((payload, meta, intent))
}

/// Partition-leaf members are strictly restricted to `--host-only-config`
/// (`ConfigPlacement::Host` + `IntentPlacement::Host`) payload-only pools.
pub(super) fn validate_partition_spare_spec(
    spare_path: &std::path::Path,
    config_placement: ConfigPlacement,
    has_config: bool,
    has_disk_intent: bool,
) -> Result<()> {
    crate::disk::planner::ensure_partition_leaf_allowed(
        spare_path,
        "device",
        config_placement,
        has_config,
        has_disk_intent,
    )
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

    // Case A: kernel partition node (strictly `--host-only-config` payload-only).
    if is_part {
        validate_partition_spare_spec(
            spare_path,
            spec.config_placement,
            spec.has_config,
            spec.has_disk_intent,
        )?;
        let probed = probe_zero_touch_member(spare_path, backing.as_backing_ref())?;
        return validate_partition_spare_probed(spare_path, &probed, spec);
    }

    // Case B: whole disk or `.img` file — operate strictly on the held locked fd.
    if spec.self_replace || spec.resuming {
        if let Some(expected_pu) = spec.expected_payload_uuid
            && let Some(table) = try_read_gpt_any_lbs(file, dev_len, logical_bs, is_block)
            && let Some((payload, meta_opt, intent_opt)) = reusable_member_gpt(
                &table,
                dev_len,
                spec.role,
                spec.required_len,
                spec.required_intent_len,
                spec.has_config,
                spec.has_disk_intent,
                expected_pu,
                spec.expected_meta_uuid,
                spec.expected_intent_uuid,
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
            let intent_part_uuid = match intent_opt {
                Some(i) => Some(
                    i.intent_part_uuid()
                        .context("reused intent partition has invalid type or all-zero PARTUUID")?,
                ),
                None => None,
            };
            return Ok(PreparedSpareLayout::WholeDisk {
                reused_existing: true,
                part_uuid,
                meta_part_uuid,
                intent_part_uuid,
                payload_start: payload.start_bytes(tl),
                payload_len: payload.len_bytes(tl),
                meta_range: meta_opt.map(|p| (p.start_bytes(tl), p.len_bytes(tl))),
                intent_range: intent_opt.map(|p| (p.start_bytes(tl), p.len_bytes(tl))),
            });
        }
        // Resuming an interrupted rebuild MUST NEVER silently reformat the
        // spare (doing so would destroy bytes 0..start_bytes).
        if spec.resuming {
            bail!(
                "resumed spare {} does not carry expected GPT payload partition {:?} \
                 (or required metadata/intent partitions); refusing to reformat mid-rebuild",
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
        spec.has_disk_intent,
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
    let planned_intent_uuid = match planned.intent {
        Some(ref intent) => {
            let intent_len = intent.len_bytes(logical_bs);
            if intent_len < spec.required_intent_len {
                bail!(
                    "spare {} dedicated intent partition ({intent_len} bytes) is smaller than required ({} bytes)",
                    spare_path.display(),
                    spec.required_intent_len
                );
            }
            Some(
                intent
                    .intent_part_uuid()
                    .context("planned intent partition has invalid type or all-zero PARTUUID")?,
            )
        }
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
        intent_uuid: planned_intent_uuid,
    })?;
    Ok(PreparedSpareLayout::WholeDisk {
        reused_existing: false,
        part_uuid: planned_payload_uuid,
        meta_part_uuid: planned_meta_uuid,
        intent_part_uuid: planned_intent_uuid,
        payload_start: written.payload_start,
        payload_len: written.payload_len,
        meta_range: written.meta_range,
        intent_range: written.intent_range,
    })
}
