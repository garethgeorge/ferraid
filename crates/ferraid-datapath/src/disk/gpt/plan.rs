use anyhow::{Result, ensure};
use ferraid_core::blockdev::BLOCK_ALIGN;
use ferraid_core::layout::align_down;
use ferraid_core::meta::MemberRole;

use super::codec::standard_gpt_bounds;
use super::{
    FERRAID_META_TYPE_GUID_BYTES, FERRAID_PARITY_TYPE_GUID_BYTES, GPT_ALIGN_1MIB, GptPartition,
    LINUX_FILESYSTEM_TYPE_GUID_BYTES, generate_gpt_uuid,
};

// ---- Member GPT Layout Planners ------------------------------------------

/// Default dedicated metadata config replica size on freshly formatted
/// member disks (`1 MiB`, 1 MiB-aligned).
pub const DEFAULT_META_PARTITION_BYTES: u64 = GPT_ALIGN_1MIB;

/// Typed GPT layout planned for a freshly formatted member disk.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PlannedFreshGpt {
    /// Payload partition (data or parity).
    pub payload: GptPartition,
    /// Optional dedicated `FERRAID_META_TYPE_GUID` config replica partition.
    pub meta: Option<GptPartition>,
}

impl PlannedFreshGpt {
    /// Return all planned partitions in slot order for [`super::write_gpt_layout`].
    pub fn partitions(&self) -> Vec<GptPartition> {
        let mut out = Vec::with_capacity(if self.meta.is_some() { 2 } else { 1 });
        out.push(self.payload.clone());
        if let Some(ref m) = self.meta {
            out.push(m.clone());
        }
        out
    }
}

/// Computed 1 MiB-aligned GPT byte and LBA bounds for a freshly formatted
/// member disk (shared between [`plan_member_gpt`] and read-only dry-run
/// planning so usable-capacity estimates never drift).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MemberGptBounds {
    pub payload_start: u64,
    pub payload_end: u64,
    pub payload_len: u64,
    pub usable_bytes: u64,
    pub meta_len: u64,
    pub payload_first_lba: u64,
    pub payload_last_lba: u64,
    pub tail_last_lba: u64,
}

/// Pure geometry calculation for [`plan_member_gpt`] without generating UUIDs
/// or touching the disk.
pub fn plan_member_gpt_bounds(
    dev_len: u64,
    logical_bs: u64,
    has_config: bool,
) -> Result<MemberGptBounds> {
    let (_, _, first_usable_lba, last_usable_lba) = standard_gpt_bounds(dev_len, logical_bs)?;
    let tail_bytes = if has_config {
        DEFAULT_META_PARTITION_BYTES
    } else {
        0
    };

    let usable_end_bytes = last_usable_lba
        .checked_add(1)
        .and_then(|lbas| lbas.checked_mul(logical_bs))
        .ok_or_else(|| anyhow::anyhow!("GPT usable end overflow for disk length {dev_len} B"))?;
    let tail_end = align_down(usable_end_bytes, GPT_ALIGN_1MIB);
    let payload_end = tail_end.checked_sub(tail_bytes).ok_or_else(|| {
        anyhow::anyhow!("disk too small ({dev_len} B) for {tail_bytes} B metadata partition")
    })?;
    let payload_start = GPT_ALIGN_1MIB;
    ensure!(
        payload_end > payload_start,
        "disk too small ({dev_len} B): no room for payload partition before {tail_bytes} B tail"
    );

    let payload_first_lba = payload_start / logical_bs;
    let payload_last_lba = payload_end / logical_bs - 1;
    let tail_last_lba = tail_end / logical_bs - 1;
    ensure!(
        payload_first_lba >= first_usable_lba && tail_last_lba <= last_usable_lba,
        "planned partitions outside usable bounds {first_usable_lba}..={last_usable_lba}"
    );

    let payload_len = payload_end - payload_start;
    let usable_bytes = align_down(payload_len, BLOCK_ALIGN as u64);
    let meta_len = if has_config {
        tail_end - payload_end
    } else {
        0
    };

    Ok(MemberGptBounds {
        payload_start,
        payload_end,
        payload_len,
        usable_bytes,
        meta_len,
        payload_first_lba,
        payload_last_lba,
        tail_last_lba,
    })
}

/// Plan a 1 MiB-aligned UEFI GPT layout for a freshly formatted member disk
/// (data or parity):
///
/// - Payload partition (`[1 MiB .. payload_end)`):
///   - `MemberRole::Data`: `LINUX_FILESYSTEM_TYPE_GUID_BYTES`
///   - `MemberRole::Parity`: `FERRAID_PARITY_TYPE_GUID_BYTES`
/// - When `has_config == true`, metadata partition (`[payload_end .. tail_end)`,
///   exact `DEFAULT_META_PARTITION_BYTES` = 1 MiB): `FERRAID_META_TYPE_GUID_BYTES`.
pub fn plan_member_gpt(
    dev_len: u64,
    logical_bs: u64,
    role: MemberRole,
    payload_label: &str,
    pool_name: &str,
    has_config: bool,
) -> Result<PlannedFreshGpt> {
    let bounds = plan_member_gpt_bounds(dev_len, logical_bs, has_config)?;

    let payload_type = match role {
        MemberRole::Data => LINUX_FILESYSTEM_TYPE_GUID_BYTES,
        MemberRole::Parity => FERRAID_PARITY_TYPE_GUID_BYTES,
    };

    let payload = GptPartition {
        part_num: 1,
        type_guid: payload_type,
        part_uuid: generate_gpt_uuid()?,
        first_lba: bounds.payload_first_lba,
        last_lba: bounds.payload_last_lba,
        attributes: 0,
        name: payload_label.to_string(),
    };

    let meta = if has_config {
        let meta_first_lba = bounds.payload_end / logical_bs;
        Some(GptPartition {
            part_num: 2,
            type_guid: FERRAID_META_TYPE_GUID_BYTES,
            part_uuid: generate_gpt_uuid()?,
            first_lba: meta_first_lba,
            last_lba: bounds.tail_last_lba,
            attributes: 0,
            name: format!("ferraid-meta-{pool_name}"),
        })
    } else {
        None
    };

    Ok(PlannedFreshGpt { payload, meta })
}

/// Typed refusal returned when a disk cannot be adopted in place (raw/MBR,
/// missing or ambiguous payload partition).
///
/// Distinct from I/O or entropy failures so unflagged `preview()` never
/// swallows unexpected errors during adopt-then-fresh fallback.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("{0}")]
pub struct NotAdoptableError(pub String);
