use std::collections::BTreeSet;

use anyhow::{Result, ensure};
use ferraid_core::blockdev::BLOCK_ALIGN;
use ferraid_core::format::config_page::CONFIG_MIN_BYTES;
use ferraid_core::layout::align_down;
use ferraid_core::meta::MemberRole;

use super::codec::{standard_gpt_bounds, validate_logical_bs};
use super::{
    FERRAID_META_TYPE_GUID, FERRAID_META_TYPE_GUID_BYTES, FERRAID_PARITY_TYPE_GUID_BYTES,
    GPT_ALIGN_1MIB, GPT_ALIGN_4KIB, GPT_ENTRY_COUNT, GptPartition, GptTable,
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

/// Typed GPT layout planned when non-destructively appending a
/// `FERRAID_META_TYPE_GUID` partition to an existing UEFI GPT disk.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PlannedAppendMeta {
    /// Complete sorted partition list (existing entries preserved verbatim
    /// plus `meta`) ready for [`super::write_gpt_layout`].
    pub all_partitions: Vec<GptPartition>,
    /// Newly appended `FERRAID_META_TYPE_GUID` partition entry.
    pub meta: GptPartition,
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
    reserve_tail_bytes: u64,
) -> Result<MemberGptBounds> {
    let (_, _, first_usable_lba, last_usable_lba) = standard_gpt_bounds(dev_len, logical_bs)?;
    let tail_bytes = if has_config {
        reserve_tail_bytes.max(DEFAULT_META_PARTITION_BYTES)
    } else {
        reserve_tail_bytes
    };
    ensure!(
        tail_bytes.is_multiple_of(GPT_ALIGN_1MIB),
        "tail_bytes ({tail_bytes}) must be a 1 MiB multiple"
    );

    let usable_end_bytes = last_usable_lba
        .checked_add(1)
        .and_then(|lbas| lbas.checked_mul(logical_bs))
        .ok_or_else(|| anyhow::anyhow!("GPT usable end overflow for disk length {dev_len} B"))?;
    let tail_end = align_down(usable_end_bytes, GPT_ALIGN_1MIB);
    let payload_end = tail_end.checked_sub(tail_bytes).ok_or_else(|| {
        anyhow::anyhow!("disk too small ({dev_len} B) for {tail_bytes} B tail reservation")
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
/// - When `has_config == false` and `reserve_tail_bytes > 0` (e.g. a data
///   disk under `ConfigPlacement::Parity`), reserves `reserve_tail_bytes` at
///   the aligned tail so equal-sized data and parity disks get bit-for-bit
///   identical payload bounds.
pub fn plan_member_gpt(
    dev_len: u64,
    logical_bs: u64,
    role: MemberRole,
    payload_label: &str,
    pool_name: &str,
    has_config: bool,
    reserve_tail_bytes: u64,
) -> Result<PlannedFreshGpt> {
    let bounds = plan_member_gpt_bounds(dev_len, logical_bs, has_config, reserve_tail_bytes)?;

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
/// missing or ambiguous payload partition, full GPT table, existing Ferraid
/// metadata partition, or insufficient free GPT slack).
///
/// Distinct from I/O or entropy failures so unflagged `preview()` never
/// swallows unexpected errors during adopt-then-fresh fallback.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("{0}")]
pub struct NotAdoptableError(pub String);

/// Non-destructively append a dedicated `FERRAID_META_TYPE_GUID` config
/// partition in available GPT slack (`>= CONFIG_MIN_BYTES` = 8 KiB) on an
/// existing UEFI GPT disk (`--keep-existing-data`).
///
/// Search order:
/// 1. A 1 MiB-aligned `1 MiB` (`DEFAULT_META_PARTITION_BYTES`) window (tail
///    gap preferred, then any interior or head gap).
/// 2. Any 4 KiB-aligned slack window of `8 KiB ..= 1 MiB` (e.g. a head gap
///    between `first_usable_lba` and the first partition at `1 MiB`, or a
///    smaller tail gap).
///
/// - Preserves EVERY existing partition entry verbatim (`part_num`, `type_guid`,
///   `part_uuid`, `first_lba`, `last_lba`, `attributes`, `name`).
/// - Callers must pass `existing.disk_guid` to [`super::write_gpt_layout`] so the
///   existing `DiskGUID` is also preserved verbatim.
/// - Refuses if a `FERRAID_META_TYPE_GUID` partition already exists.
/// - Errors with actionable guidance when fewer than 8 KiB of free GPT slack
///   exist anywhere on the disk.
pub fn plan_append_meta_partition(
    existing: &GptTable,
    pool_name: &str,
) -> Result<PlannedAppendMeta> {
    validate_logical_bs(existing.logical_bs)?;
    if !existing
        .find_by_type(&FERRAID_META_TYPE_GUID_BYTES)
        .is_empty()
    {
        return Err(NotAdoptableError(format!(
            "disk already contains a ferraid metadata partition ({FERRAID_META_TYPE_GUID}); refusing to append another"
        ))
        .into());
    }

    let mut used_nums: BTreeSet<u32> = BTreeSet::new();
    let mut occupied: Vec<(u64, u64)> = Vec::with_capacity(existing.partitions.len());
    for p in &existing.partitions {
        used_nums.insert(p.part_num);
        occupied.push((p.first_lba, p.last_lba));
    }
    occupied.sort_unstable();

    let next_part_num = (1..=GPT_ENTRY_COUNT)
        .find(|n| !used_nums.contains(n))
        .ok_or_else(|| {
            anyhow::Error::new(NotAdoptableError(format!(
                "GPT partition table is full (all {GPT_ENTRY_COUNT} slots occupied); \
                 free a partition slot or use --config-placement host"
            )))
        })?;

    let lbs = existing.logical_bs;
    let usable_start_bytes = existing.first_usable_lba.saturating_mul(lbs);
    let usable_end_bytes = existing
        .last_usable_lba
        .saturating_add(1)
        .saturating_mul(lbs);

    // Collect free byte gaps: tail gap first, then head / interior gaps in ascending order.
    let mut gaps: Vec<(u64, u64, bool)> = Vec::new();
    let mut cur = usable_start_bytes;
    let mut non_tail: Vec<(u64, u64, bool)> = Vec::new();
    for (first_lba, last_lba) in &occupied {
        let p_start = first_lba.saturating_mul(lbs);
        let p_end = last_lba.saturating_add(1).saturating_mul(lbs);
        if p_start > cur {
            non_tail.push((cur, p_start, false));
        }
        cur = cur.max(p_end);
    }
    if usable_end_bytes > cur {
        gaps.push((cur, usable_end_bytes, true));
    }
    gaps.extend(non_tail);

    // Pass 1: 1 MiB-aligned 1 MiB window.
    let cand_1m = gaps.iter().find_map(|&(g_start, g_end, _)| {
        let end = align_down(g_end, GPT_ALIGN_1MIB);
        let start = end.checked_sub(DEFAULT_META_PARTITION_BYTES)?;
        (start >= g_start).then_some((start, end))
    });

    // Pass 2: 4 KiB-aligned slack window of CONFIG_MIN_BYTES ..= DEFAULT_META_PARTITION_BYTES.
    let cand_4k = gaps.iter().find_map(|&(g_start, g_end, is_tail)| {
        let a_start = g_start.next_multiple_of(GPT_ALIGN_4KIB);
        let a_end = align_down(g_end, GPT_ALIGN_4KIB);
        let avail = a_end.checked_sub(a_start)?;
        if avail < CONFIG_MIN_BYTES {
            return None;
        }
        let size = avail.min(DEFAULT_META_PARTITION_BYTES);
        if is_tail {
            Some((a_end - size, a_end))
        } else {
            Some((a_start, a_start + size))
        }
    });

    let Some((meta_start, meta_end)) = cand_1m.or(cand_4k) else {
        let max_gap = gaps
            .iter()
            .map(|&(s, e, _)| e.saturating_sub(s))
            .max()
            .unwrap_or(0);
        return Err(NotAdoptableError(format!(
            "insufficient free GPT slack for a {CONFIG_MIN_BYTES} B ferraid config partition \
             (largest free GPT gap is {max_gap} B); shrink a partition or use \
             --config-placement parity / --config-placement host"
        ))
        .into());
    };

    let meta_first_lba = meta_start / lbs;
    let meta_last_lba = meta_end / lbs - 1;
    ensure!(
        meta_first_lba >= existing.first_usable_lba
            && meta_last_lba <= existing.last_usable_lba
            && occupied
                .iter()
                .all(|&(fs, ls)| meta_last_lba < fs || meta_first_lba > ls),
        "planned appended metadata partition {meta_first_lba}..={meta_last_lba} conflicts with \
         existing partitions or usable bounds {}..={}",
        existing.first_usable_lba,
        existing.last_usable_lba
    );

    let meta = GptPartition {
        part_num: next_part_num,
        type_guid: FERRAID_META_TYPE_GUID_BYTES,
        part_uuid: generate_gpt_uuid()?,
        first_lba: meta_first_lba,
        last_lba: meta_last_lba,
        attributes: 0,
        name: format!("ferraid-meta-{pool_name}"),
    };
    let mut all_partitions = Vec::with_capacity(existing.partitions.len() + 1);
    all_partitions.extend_from_slice(&existing.partitions);
    all_partitions.push(meta.clone());
    all_partitions.sort_by_key(|p| p.part_num);
    Ok(PlannedAppendMeta {
        all_partitions,
        meta,
    })
}
