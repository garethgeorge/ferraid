use anyhow::{Context, Result, bail};
use ferraid_core::format::config_page::CONFIG_MIN_BYTES;
use ferraid_core::format::sealed::PAGE_SIZE;
use ferraid_core::meta::{
    ConfigPlacement, IntentPartUuid, MemberRole, MetaPartUuid, PayloadPartUuid,
};

use super::gpt_member::{ZeroTouchMember, plan_gpt_member, probe_zero_touch_member};
use crate::disk::device::ReadWrite;
use crate::disk::gpt::{self, FERRAID_PARITY_TYPE_GUID_BYTES, try_read_gpt_any_lbs};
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
    p.payload_part_uuid().is_some()
        && !(role == MemberRole::Data && p.type_guid == FERRAID_PARITY_TYPE_GUID_BYTES)
}

type ReusableGptParts = (
    PayloadPartUuid,
    (u64, u64),
    Option<(MetaPartUuid, (u64, u64))>,
    Option<(IntentPartUuid, (u64, u64))>,
);

#[allow(clippy::too_many_arguments)]
fn reusable_member_gpt(
    table: &gpt::GptTable,
    dev_len: u64,
    role: MemberRole,
    required_len: u64,
    required_intent_len: u64,
    has_config: bool,
    has_disk_intent: bool,
    expected_payload_uuid: PayloadPartUuid,
    expected_meta_uuid: Option<MetaPartUuid>,
    expected_intent_uuid: Option<IntentPartUuid>,
) -> Option<ReusableGptParts> {
    let tl = table.logical_bs;
    // Match strictly by expected payload GUID — zero slot-1 fallback.
    let payload = table
        .find_by_part_uuid(expected_payload_uuid)
        .filter(|p| is_valid_payload_partition(p, role))?;
    let payload_uuid = payload.payload_part_uuid()?;
    let payload_range = payload
        .bounded_byte_range(tl, dev_len)
        .filter(|&(_, len)| len >= required_len)?;

    let meta = if has_config {
        // Require an explicit expected metadata partition GUID — never adopt an
        // unrelated `FERRAID_META_TYPE_GUID` partition by type alone.
        let m = table.find_by_part_uuid(expected_meta_uuid?)?;
        let mu = m.meta_part_uuid()?;
        let range = m
            .bounded_byte_range(tl, dev_len)
            .filter(|&(_, len)| len >= CONFIG_MIN_BYTES)?;
        Some((mu, range))
    } else {
        None
    };

    let intent = if role == MemberRole::Parity && has_disk_intent {
        let i = table.find_by_part_uuid(expected_intent_uuid?)?;
        let iu = i.intent_part_uuid()?;
        let min_intent_len = required_intent_len.max((PAGE_SIZE * 2) as u64);
        let range = i
            .bounded_byte_range(tl, dev_len)
            .filter(|&(_, len)| len >= min_intent_len)?;
        Some((iu, range))
    } else {
        None
    };

    Some((payload_uuid, payload_range, meta, intent))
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
            && let Some((part_uuid, (payload_start, payload_len), meta_opt, intent_opt)) =
                reusable_member_gpt(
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
            return Ok(PreparedSpareLayout::WholeDisk {
                reused_existing: true,
                part_uuid,
                meta_part_uuid: meta_opt.map(|(u, _)| u),
                intent_part_uuid: intent_opt.map(|(u, _)| u),
                payload_start,
                payload_len,
                meta_range: meta_opt.map(|(_, r)| r),
                intent_range: intent_opt.map(|(_, r)| r),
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

    let plan = plan_gpt_member(
        spare_path,
        backing.as_backing_ref(),
        spec.role,
        spec.has_config,
        spec.has_disk_intent,
        &spec.array_name,
    )
    .with_context(|| {
        format!(
            "replacement GPT disk {} too small ({dev_len} bytes) for payload ({} bytes)",
            spare_path.display(),
            spec.required_len
        )
    })?;
    if plan.payload_len < spec.required_len {
        bail!(
            "spare {} too small: GPT payload partition is {} bytes, {} required",
            spare_path.display(),
            plan.payload_len,
            spec.required_len
        );
    }
    if plan.intent_part_uuid.is_some() && plan.intent_len < spec.required_intent_len {
        bail!(
            "spare {} dedicated intent partition ({} bytes) is smaller than required ({} bytes)",
            spare_path.display(),
            plan.intent_len,
            spec.required_intent_len
        );
    }
    let written = plan.commit_written(spare_path, backing)?;
    Ok(PreparedSpareLayout::WholeDisk {
        reused_existing: false,
        part_uuid: plan.payload_part_uuid,
        meta_part_uuid: plan.meta_part_uuid,
        intent_part_uuid: plan.intent_part_uuid,
        payload_start: written.payload_start,
        payload_len: written.payload_len,
        meta_range: written.meta_range,
        intent_range: written.intent_range,
    })
}
