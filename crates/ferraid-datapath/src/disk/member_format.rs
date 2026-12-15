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
//! [`format_member_disk`], [`format_external_intents`],
//! [`probe_zero_touch_member`], [`find_member_gpt_layout`],
//! [`prepare_spare_disk`], and [`wipe_member_disk`]) so callers outside `disk/`
//! never import GPT internals directly.

use std::fs::File;
use std::os::unix::fs::FileTypeExt;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail, ensure};
use ferraid_core::blockdev::{AlignedBuf, BLOCK_ALIGN, BlockDev, DevError};
use ferraid_core::dev_adapters::WindowedDev;
use ferraid_core::file_dev::FileDev;
use ferraid_core::format::svp::PAGE_SIZE;
use ferraid_core::intent::{IntentError, IntentLog, IntentParams};
use ferraid_core::layout::align_down;
use ferraid_core::meta::{DataDiskIdentity, Guid, MemberRole, MetadataMode};
use ferraid_core::meta_region::{
    Anchor, AnchorError, MEMBER_META_TAIL_BYTES, MetaGeometry, MetaParams, MetaRegionError,
    probe_anchor,
};

use crate::disk::device::{
    is_block_partition, lookup_kernel_partition_table_by_path, open_locked_rw,
};
use crate::disk::gpt::{
    self, FERRAID_META_TYPE_GUID_BYTES, FERRAID_PARITY_TYPE_GUID_BYTES, generate_gpt_uuid,
    plan_append_meta_partition, plan_member_gpt, reread_partition_table, try_read_gpt_any_lbs,
    try_read_mbr_any_lbs, write_gpt_layout,
};
use crate::io::backing_geometry;
use crate::io::uring_dev::UringDev;

/// Dedicated Partition 2 metadata geometry for a `MetadataMode::Gpt` DATA
/// member at the default config-slot size (`256 KiB`).
pub fn data_meta_geometry(part_len: u64) -> Result<MetaGeometry, MetaRegionError> {
    MetaGeometry::for_data(part_len, MetaParams::default())
}

/// Dedicated Partition 2 metadata geometry for a `MetadataMode::Gpt` PARITY
/// member at the default config-slot size (`256 KiB`).
pub fn parity_meta_geometry(
    part_len: u64,
    parity_usable_len: u64,
    region_size: u64,
) -> Result<MetaGeometry, MetaRegionError> {
    MetaGeometry::for_parity(
        part_len,
        parity_usable_len,
        region_size,
        MetaParams::default(),
    )
}

/// Reconstruct the dedicated Partition 2 [`MetaGeometry`] of a probed device
/// from its [`Anchor`].
pub fn geometry_from_anchor(
    part_len: u64,
    anchor: &Anchor,
) -> Result<MetaGeometry, MetaRegionError> {
    MetaGeometry::from_parts(part_len, anchor.meta_len, anchor.config_slot_bytes)
}

/// The array-wide intent geometry: one dirty-region bit per region of parity
/// coverage. The uuid is the array GUID's 16-byte prefix ([`Guid::uuid16`]).
pub fn intent_params(uuid: [u8; 16], region_size: u64, parity_cover: u64) -> IntentParams {
    IntentParams::new(uuid, region_size, parity_cover.div_ceil(region_size).max(1))
}

/// Like [`intent_params`], additionally binding `parity_epoch` into the intent
/// header (`MemberMeta.parity_epoch`) for stale-parity fencing.
pub fn intent_params_with_epoch(
    uuid: [u8; 16],
    region_size: u64,
    parity_cover: u64,
    parity_epoch: u64,
) -> IntentParams {
    intent_params(uuid, region_size, parity_cover).with_epoch(parity_epoch)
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

/// Durably write `dev`'s write-once identity anchor for a dedicated
/// `MetadataMode::Gpt` Partition 2 container for either a data or parity member.
pub async fn write_member_anchor<D: BlockDev>(
    dev: &D,
    geom: &MetaGeometry,
    array_guid: Guid,
    disk_guid: Guid,
    role: MemberRole,
) -> Result<(), AnchorError> {
    geom.write_anchor(dev, array_guid, disk_guid, role).await
}

/// Conventional file path for an external parity intent log
/// (`<meta_dir>/intent_p{parity_idx}.img`).
pub fn external_intent_path(meta_dir: &Path, parity_idx: usize) -> PathBuf {
    meta_dir.join(format!("intent_p{parity_idx}.img"))
}

/// Ensure an external intent-log file exists with mode `0600` and is at least
/// `min_len` bytes long (without truncating an already-large-enough existing
/// file).
pub fn ensure_external_intent_file(path: &Path, min_len: u64) -> Result<()> {
    use std::os::unix::fs::OpenOptionsExt;
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)
            .with_context(|| format!("create intent dir {}", parent.display()))?;
    }
    let f = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .mode(0o600)
        .open(path)
        .with_context(|| format!("open/create external intent file {}", path.display()))?;
    let cur_len = f
        .metadata()
        .with_context(|| format!("stat {}", path.display()))?
        .len();
    if cur_len < min_len {
        f.set_len(min_len)
            .with_context(|| format!("size external intent file {}", path.display()))?;
        f.sync_data()
            .with_context(|| format!("sync external intent file {}", path.display()))?;
    }
    Ok(())
}

/// Create/size `intent_p{parity_idx}.img` under `meta_dir` and durably format
/// + mark all regions dirty.
pub fn format_external_intent(
    meta_dir: &Path,
    parity_idx: usize,
    iparams: &IntentParams,
) -> Result<PathBuf> {
    let path = external_intent_path(meta_dir, parity_idx);
    ensure_external_intent_file(&path, iparams.device_len_required())?;
    let idev = FileDev::open(&path, true)
        .with_context(|| format!("open external intent file {}", path.display()))?;
    smol::block_on(format_parity_intent(idev, iparams))
        .with_context(|| format!("format external intent file {}", path.display()))?;
    Ok(path)
}

/// Create, size, format, and mark-all-dirty external parity intent log files
/// `intent_p0.img..intent_p{parity_count-1}.img` inside `meta_dir`.
pub fn format_external_intents(
    meta_dir: &Path,
    parity_count: usize,
    iparams: &IntentParams,
) -> Result<()> {
    for j in 0..parity_count {
        format_external_intent(meta_dir, j, iparams)?;
    }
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
                    hex16(*intent.params().array_uuid()),
                    hex16(uuid)
                );
            }
            if let Some(exp) = expected {
                let p = intent.params();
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
        Err(e) => Err(anyhow::anyhow!("open intent log: {e}")),
    }
}

// ---- High-level member probing, planning, formatting, wipe & spare prep --

/// Initialization mode requested for a new or adopted member disk.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MemberInitMode {
    /// Partition from scratch (symmetric GPT Partition 1 payload + Partition 2 meta).
    Fresh,
    /// Adopt existing payload / GPT Partition 1 (appending Partition 2 in GPT
    /// mode, or binding GPT/MBR Partition 1 zero-touch in External mode).
    Adopt,
}

/// Probed zero-touch payload bounds and stable identity for a disk under
/// `MetadataMode::External` (or non-destructive inspection).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ZeroTouchMember {
    pub usable_bytes: u64,
    pub io_offset: u64,
    pub p1_len: u64,
    pub identity: DataDiskIdentity,
}

/// Inspect `path` read-only for zero-touch [`ZeroTouchMember`] geometry and
/// stable GPT/MBR identity (`part_uuid` + `disk_guid`).
///
/// Raw unpartitioned disks/files are rejected cleanly.
pub fn probe_zero_touch_member(path: &Path, file: &File) -> Result<ZeroTouchMember> {
    let geo = backing_geometry(file)?;
    let dev_len = geo.size_bytes;
    let logical_bs = 1u64 << geo.logical_bs_shift;
    let is_block = file
        .metadata()
        .with_context(|| format!("stat {}", path.display()))?
        .file_type()
        .is_block_device();
    let canon = std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());

    // 1. Kernel partition node: read parent GPT or signed MBR for PARTUUID/DiskGUID.
    if is_block && is_block_partition(&canon) {
        let usable_bytes = align_down(dev_len, BLOCK_ALIGN as u64);
        ensure!(
            usable_bytes > 0,
            "partition {} ({dev_len} B) is smaller than {BLOCK_ALIGN} B",
            path.display()
        );
        let (part_uuid, _tg, disk_guid) = lookup_kernel_partition_table_by_path(&canon)
            .ok_or_else(|| {
                anyhow::anyhow!(
                    "partition {} has neither a valid GPT nor MBR (non-zero disk signature) parent partition table",
                    path.display()
                )
            })?;
        return Ok(ZeroTouchMember {
            usable_bytes,
            io_offset: 0,
            p1_len: dev_len,
            identity: DataDiskIdentity {
                part_uuid: Some(part_uuid),
                disk_guid: Some(disk_guid),
            },
        });
    }

    // 2. Whole disk or regular `.img` file carrying a valid GPT with Partition 1.
    if let Some(gpt) = try_read_gpt_any_lbs(file, dev_len, logical_bs, is_block)
        && let Some(p1) = gpt.partition(1)
    {
        let tl = gpt.logical_bs;
        let p1_start = p1.start_bytes(tl);
        let p1_len = p1.len_bytes(tl);
        ensure!(
            p1_start.checked_add(p1_len).is_some_and(|e| e <= dev_len),
            "adopted GPT disk {} Partition 1 [{p1_start}..{}) exceeds device length {dev_len}",
            path.display(),
            p1_start.saturating_add(p1_len)
        );
        let usable_bytes = align_down(p1_len, BLOCK_ALIGN as u64);
        ensure!(
            usable_bytes > 0,
            "adopted GPT disk {} Partition 1 ({p1_len} B) is smaller than {BLOCK_ALIGN} B",
            path.display()
        );
        return Ok(ZeroTouchMember {
            usable_bytes,
            io_offset: 0,
            p1_len,
            identity: DataDiskIdentity {
                part_uuid: Some(p1.part_uuid_str()),
                disk_guid: Some(gpt.disk_guid_str()),
            },
        });
    }

    // 3. Whole disk or regular `.img` file carrying a valid signed MBR with Partition 1.
    if let Some(mbr) = try_read_mbr_any_lbs(file, dev_len, logical_bs, is_block)
        && let Some(p1) = mbr.partition(1)
    {
        let tl = mbr.logical_bs;
        let p1_start = p1.start_bytes(tl);
        let p1_len = p1.len_bytes(tl);
        ensure!(
            p1_start.checked_add(p1_len).is_some_and(|e| e <= dev_len),
            "adopted MBR disk {} Partition 1 [{p1_start}..{}) exceeds device length {dev_len}",
            path.display(),
            p1_start.saturating_add(p1_len)
        );
        let usable_bytes = align_down(p1_len, BLOCK_ALIGN as u64);
        ensure!(
            usable_bytes > 0,
            "adopted MBR disk {} Partition 1 ({p1_len} B) is smaller than {BLOCK_ALIGN} B",
            path.display()
        );
        return Ok(ZeroTouchMember {
            usable_bytes,
            io_offset: 0,
            p1_len,
            identity: DataDiskIdentity {
                part_uuid: Some(mbr.part_uuid_str(1)),
                disk_guid: Some(mbr.disk_guid_str()),
            },
        });
    }

    // 4. Raw unpartitioned disk/file is not supported.
    bail!(
        "device {} has neither a valid GPT nor MBR partition table (raw unpartitioned disks are not supported)",
        path.display()
    );
}

/// Validated non-destructive GPT plan for a member disk (symmetric fresh P1+P2
/// or `--keep-existing-data` P2 append). Passed to [`commit_gpt_member`] in
/// Phase B once every member disk in a batch passes planning.
#[derive(Debug, Clone)]
pub struct PlannedGptMember {
    role: MemberRole,
    disk_guid: [u8; 16],
    p1_part_num: u32,
    specs: Vec<gpt::GptPartition>,
    pub dev_len: u64,
    pub logical_bs: u64,
    pub p1_len: u64,
    pub p2_len: u64,
    pub usable_bytes: u64,
    pub p2_geom: MetaGeometry,
}

/// Materialized member layout returned by [`commit_gpt_member`] / [`format_member_disk`].
pub struct FormattedMember {
    pub p1_start: u64,
    pub p1_len: u64,
    pub p2_start: u64,
    pub p2_len: u64,
    pub usable_bytes: u64,
    pub p2_geom: MetaGeometry,
    pub p2_window: WindowedDev<FileDev>,
    pub identity: DataDiskIdentity,
    pub wrote_block_gpt: bool,
}

/// Formatting mode for [`format_member_disk`].
#[derive(Debug, Clone, Copy)]
pub enum MemberFormatMode<'a> {
    /// Plan + write GPT layout + optional on-disk parity intent + P2 anchor.
    Gpt {
        adopt: bool,
        pool_name: &'a str,
        array_guid: Guid,
        disk_guid: Guid,
        /// `Some(ip)` for parity disks storing their intent log inside P2;
        /// `None` for data disks or parity disks using `--intent-log-dir`.
        intent: Option<&'a IntentParams>,
    },
    /// Zero-touch `MetadataMode::External` probe (zero disk writes).
    External,
}

/// Result of [`format_member_disk`].
pub enum MemberFormatResult {
    Gpt(FormattedMember),
    External(ZeroTouchMember),
}

impl MemberFormatResult {
    pub fn into_gpt(self) -> Result<FormattedMember> {
        match self {
            Self::Gpt(m) => Ok(m),
            Self::External(_) => bail!("expected GPT formatted member"),
        }
    }

    pub fn into_external(self) -> Result<ZeroTouchMember> {
        match self {
            Self::External(z) => Ok(z),
            Self::Gpt(_) => bail!("expected External probed member"),
        }
    }
}

fn member_p1_label(role: MemberRole, pool_name: &str) -> String {
    match role {
        MemberRole::Data => format!("ferraid-data-{pool_name}"),
        MemberRole::Parity => format!("ferraid-parity-{pool_name}"),
    }
}

/// Plan a member disk's GPT Partition 1 + Partition 2 layout without mutating
/// the disk (`Phase A` of pool creation / disk addition).
///
/// Pass `intent_geom = Some((parity_cover, region_size))` for a parity member
/// whose intent log will live inside Partition 2, or `None` for data members /
/// parity members using an external `--intent-log-dir`.
pub fn plan_gpt_member(
    path: &Path,
    file: &File,
    role: MemberRole,
    adopt: bool,
    pool_name: &str,
    intent_geom: Option<(u64, u64)>,
) -> Result<PlannedGptMember> {
    let geo = backing_geometry(file)?;
    let dev_len = geo.size_bytes;
    let logical_bs = 1u64 << geo.logical_bs_shift;
    let is_block = file
        .metadata()
        .with_context(|| format!("stat {}", path.display()))?
        .file_type()
        .is_block_device();
    if adopt {
        ensure!(
            role == MemberRole::Data,
            "cannot adopt existing filesystem on a parity disk ({})",
            path.display()
        );
        let Some(existing) = try_read_gpt_any_lbs(file, dev_len, logical_bs, is_block) else {
            bail!(
                "data disk ({}) does not contain a valid UEFI GPT (MBR or raw \
                 disk cannot host a ferraid metadata partition under --mode gpt \
                 --keep-existing-data); use --mode external instead",
                path.display()
            );
        };
        let tl = existing.logical_bs;
        let p1 = existing.partition(1).ok_or_else(|| {
            anyhow::anyhow!(
                "data disk ({}) GPT has no Partition 1; --mode gpt \
                 --keep-existing-data requires Partition 1 or use --mode external",
                path.display()
            )
        })?;
        let p1_start = p1.start_bytes(tl);
        let p1_len = p1.len_bytes(tl);
        ensure!(
            p1_start.saturating_add(p1_len) <= dev_len,
            "data disk ({}) Partition 1 [{p1_start}..{}) exceeds device length {dev_len}",
            path.display(),
            p1_start.saturating_add(p1_len),
        );
        let usable_bytes = align_down(p1_len, BLOCK_ALIGN as u64);
        ensure!(
            usable_bytes > 0,
            "data disk ({}) Partition 1 ({p1_len} B) is smaller than {BLOCK_ALIGN} B",
            path.display()
        );
        let specs = plan_append_meta_partition(&existing, MEMBER_META_TAIL_BYTES, pool_name)
            .with_context(|| {
                format!(
                    "plan Partition 2 append for existing disk ({})",
                    path.display()
                )
            })?;
        let p2_spec = specs
            .iter()
            .find(|s| s.type_guid == FERRAID_META_TYPE_GUID_BYTES)
            .ok_or_else(|| anyhow::anyhow!("planned append missing metadata partition"))?;
        let p2_len = p2_spec.len_bytes(tl);
        let p2_geom = data_meta_geometry(p2_len).map_err(|e| {
            anyhow::anyhow!(
                "data disk ({}) Partition 2 ({p2_len} B) cannot hold metadata: {e}",
                path.display()
            )
        })?;
        return Ok(PlannedGptMember {
            role,
            disk_guid: existing.disk_guid,
            p1_part_num: p1.part_num,
            specs,
            dev_len,
            logical_bs: tl,
            p1_len,
            p2_len,
            usable_bytes,
            p2_geom,
        });
    }

    let p1_label = member_p1_label(role, pool_name);
    let specs = plan_member_gpt(
        dev_len,
        logical_bs,
        role,
        &p1_label,
        pool_name,
        MEMBER_META_TAIL_BYTES,
    )
    .with_context(|| format!("plan symmetric GPT for disk ({})", path.display()))?;
    let p1_len = specs[0].len_bytes(logical_bs);
    let p2_len = specs[1].len_bytes(logical_bs);
    let usable_bytes = align_down(p1_len, BLOCK_ALIGN as u64);
    ensure!(
        usable_bytes > 0,
        "disk ({}) Partition 1 ({p1_len} B) is smaller than {BLOCK_ALIGN} B",
        path.display()
    );
    let p2_geom = match (role, intent_geom) {
        (MemberRole::Parity, Some((parity_cover, region_size))) => {
            parity_meta_geometry(p2_len, parity_cover, region_size).map_err(|e| {
                anyhow::anyhow!(
                    "parity disk ({}) Partition 2 ({p2_len} B) cannot hold metadata + intent \
                     log for {parity_cover} B cover @ {region_size} B regions: {e} \
                     (try --intent-log-dir)",
                    path.display()
                )
            })?
        }
        _ => data_meta_geometry(p2_len).map_err(|e| {
            anyhow::anyhow!(
                "disk ({}) Partition 2 ({p2_len} B) cannot hold metadata: {e}",
                path.display()
            )
        })?,
    };

    Ok(PlannedGptMember {
        role,
        disk_guid: generate_gpt_uuid()?,
        p1_part_num: 1,
        specs,
        dev_len,
        logical_bs,
        p1_len,
        p2_len,
        usable_bytes,
        p2_geom,
    })
}

/// Write a previously planned GPT layout (`write_gpt_layout` + `BLKRRPART`),
/// format any on-disk parity intent log, and durably write Partition 2's
/// member anchor (`Phase B`).
pub fn commit_gpt_member(
    path: &Path,
    lock_file: &File,
    plan: &PlannedGptMember,
    array_guid: Guid,
    disk_guid: Guid,
    iparams: Option<&IntentParams>,
) -> Result<FormattedMember> {
    let table = write_gpt_layout(
        lock_file,
        plan.dev_len,
        plan.logical_bs,
        plan.disk_guid,
        &plan.specs,
    )
    .with_context(|| format!("write GPT on disk ({})", path.display()))?;
    let wrote_block_gpt = lock_file
        .metadata()
        .is_ok_and(|m| m.file_type().is_block_device());
    if let Err(e) = reread_partition_table(lock_file) {
        log::debug!("BLKRRPART on {} skipped: {e:#}", path.display());
    }

    let p1 = table
        .partition(plan.p1_part_num)
        .ok_or_else(|| anyhow::anyhow!("written GPT missing Partition {}", plan.p1_part_num))?;
    let p2 = table
        .find_by_type(&FERRAID_META_TYPE_GUID_BYTES)
        .into_iter()
        .next()
        .ok_or_else(|| anyhow::anyhow!("written GPT missing Partition 2"))?;
    let p1_start = p1.start_bytes(plan.logical_bs);
    let p1_len = p1.len_bytes(plan.logical_bs);
    let p2_start = p2.start_bytes(plan.logical_bs);
    let p2_len = p2.len_bytes(plan.logical_bs);
    debug_assert_eq!(p2_len, plan.p2_len);

    let fdev = FileDev::open(path, true)
        .with_context(|| format!("open member disk ({})", path.display()))?;
    let p2_window = WindowedDev::new(fdev.clone(), p2_start, p2_len)
        .map_err(|e| anyhow::anyhow!("P2 window on {}: {e}", path.display()))?;

    if plan.role == MemberRole::Parity
        && let Some(ip) = iparams
    {
        let intent_win = WindowedDev::new(fdev, p2_start, plan.p2_geom.intent_window_len())
            .map_err(|e| anyhow::anyhow!("P2 intent window on {}: {e}", path.display()))?;
        smol::block_on(format_parity_intent(intent_win, ip))
            .with_context(|| format!("format intent log in P2 of {}", path.display()))?;
    }

    smol::block_on(write_member_anchor(
        &p2_window,
        &plan.p2_geom,
        array_guid,
        disk_guid,
        plan.role,
    ))
    .map_err(|e| anyhow::anyhow!("write anchor on {}: {e}", path.display()))?;

    Ok(FormattedMember {
        p1_start,
        p1_len,
        p2_start,
        p2_len,
        usable_bytes: plan.usable_bytes,
        p2_geom: plan.p2_geom,
        p2_window,
        identity: DataDiskIdentity {
            part_uuid: Some(p1.part_uuid_str()),
            disk_guid: Some(table.disk_guid_str()),
        },
        wrote_block_gpt,
    })
}

/// Format or inspect a single member disk uniformly across GPT (`Fresh` /
/// `Adopt`) and `External` zero-touch modes.
pub fn format_member_disk(
    path: &Path,
    lock_file: &File,
    role: MemberRole,
    mode: MemberFormatMode<'_>,
) -> Result<MemberFormatResult> {
    match mode {
        MemberFormatMode::Gpt {
            adopt,
            pool_name,
            array_guid,
            disk_guid,
            intent,
        } => {
            let intent_geom =
                intent.map(|ip| (ip.region_size() * ip.region_count(), ip.region_size()));
            let plan = plan_gpt_member(path, lock_file, role, adopt, pool_name, intent_geom)?;
            let formatted =
                commit_gpt_member(path, lock_file, &plan, array_guid, disk_guid, intent)?;
            Ok(MemberFormatResult::Gpt(formatted))
        }
        MemberFormatMode::External => {
            let probed = probe_zero_touch_member(path, lock_file)?;
            Ok(MemberFormatResult::External(probed))
        }
    }
}

/// Summary of a valid UEFI GPT table carrying a ferraid Partition 2 metadata
/// container (parsed read-only without exposing internal GPT types).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MemberGptLayout {
    pub logical_bs: u64,
    pub disk_guid: String,
    pub partition_count: usize,
    pub p1_start: u64,
    pub p1_len: u64,
    pub p1_part_uuid: String,
    pub p1_is_ferraid_parity: bool,
    pub p2_start: u64,
    pub p2_len: u64,
    pub p2_part_uuid: String,
}

/// Read-only inspection of a disk / image for a GPT containing a ferraid
/// `FERRAID_META_TYPE_GUID` Partition 2 container. Returns `Ok(None)` if the
/// disk has no valid GPT or no ferraid metadata partition.
pub fn find_member_gpt_layout(path: &Path) -> Result<Option<MemberGptLayout>> {
    let file = File::open(path).with_context(|| format!("open {}", path.display()))?;
    let geo = backing_geometry(&file)?;
    let len = geo.size_bytes;
    let lbs = 1u64 << geo.logical_bs_shift;
    let is_block = file
        .metadata()
        .with_context(|| format!("stat {}", path.display()))?
        .file_type()
        .is_block_device();
    let Some(table) = try_read_gpt_any_lbs(&file, len, lbs, is_block) else {
        return Ok(None);
    };
    let p2s = table.find_by_type(&FERRAID_META_TYPE_GUID_BYTES);
    let Some(p2) = p2s.into_iter().next() else {
        return Ok(None);
    };
    let p1 = select_member_gpt_p1(&table, MemberRole::Parity, None)
        .or_else(|| select_member_gpt_p1(&table, MemberRole::Data, None));
    let Some(p1) = p1 else {
        return Ok(None);
    };
    let tl = table.logical_bs;
    Ok(Some(MemberGptLayout {
        logical_bs: tl,
        disk_guid: table.disk_guid_str(),
        partition_count: table.partitions.len(),
        p1_start: p1.start_bytes(tl),
        p1_len: p1.len_bytes(tl),
        p1_part_uuid: p1.part_uuid_str(),
        p1_is_ferraid_parity: p1.type_guid == FERRAID_PARITY_TYPE_GUID_BYTES,
        p2_start: p2.start_bytes(tl),
        p2_len: p2.len_bytes(tl),
        p2_part_uuid: p2.part_uuid_str(),
    }))
}

async fn zero_meta_container<D: BlockDev>(
    dev: &D,
    geom: &MetaGeometry,
    zero_page: &AlignedBuf,
) -> Result<(), DevError> {
    dev.write_at(geom.anchor_off(), zero_page).await?;
    for slot in 0u8..2 {
        if let Ok(s) = geom.config_slot(dev, slot) {
            s.write_at(0, zero_page).await?;
        }
    }
    if geom.intent_window_len() >= PAGE_SIZE as u64 {
        dev.write_at(0, zero_page).await?;
    }
    dev.flush().await
}

/// Zero all ferraid Partition 2 anchor / config / intent headers at `path`
/// (supporting BOTH a direct kernel Partition 2 node AND a whole disk / `.img`
/// whose GPT contains one or more `FERRAID_META_TYPE_GUID` partitions).
/// Returns `Ok(true)` if at least one metadata container was wiped.
pub fn wipe_member_disk(path: &Path) -> Result<bool> {
    let file = open_locked_rw(path)?;
    let geo = backing_geometry(&file)?;
    let len = geo.size_bytes;
    let lbs = 1u64 << geo.logical_bs_shift;
    let is_block = file.metadata()?.file_type().is_block_device();
    let mut wiped = false;

    let fdev = FileDev::open(path, true)?;
    let zero_page = AlignedBuf::new(PAGE_SIZE);

    // 1. Direct dedicated Partition 2 container on `path`.
    if let Ok(Some(anchor)) = smol::block_on(probe_anchor(&fdev))
        && let Ok(geom) = geometry_from_anchor(len, &anchor)
    {
        smol::block_on(zero_meta_container(&fdev, &geom, &zero_page))
            .map_err(|e| anyhow::anyhow!("zero metadata on {}: {e}", path.display()))?;
        wiped = true;
    }

    // 2. Whole-disk GPT containing `FERRAID_META_TYPE_GUID` Partition 2(s).
    if let Some(gpt) = try_read_gpt_any_lbs(&file, len, lbs, is_block) {
        for p2 in gpt.find_by_type(&FERRAID_META_TYPE_GUID_BYTES) {
            let p2_start = p2.start_bytes(gpt.logical_bs);
            let p2_len = p2.len_bytes(gpt.logical_bs);
            if p2_start.saturating_add(p2_len) <= len
                && let Ok(win) = WindowedDev::new(&fdev, p2_start, p2_len)
                && let Ok(Some(anchor)) = smol::block_on(probe_anchor(&win))
                && let Ok(geom) = geometry_from_anchor(p2_len, &anchor)
            {
                smol::block_on(zero_meta_container(&win, &geom, &zero_page)).map_err(|e| {
                    anyhow::anyhow!("zero GPT P2 metadata on {}: {e}", path.display())
                })?;
                wiped = true;
            }
        }
    }

    Ok(wiped)
}

/// Request parameters for single-pass offloaded live spare preparation
/// ([`prepare_spare_disk`]).
#[derive(Debug, Clone)]
pub struct SparePrepRequest {
    pub metadata_mode: MetadataMode,
    pub role: MemberRole,
    pub spare_path: PathBuf,
    pub dev_len: u64,
    pub logical_bs: u64,
    pub required_len: u64,
    pub region_size: u64,
    pub self_replace: bool,
    pub resuming: bool,
    pub old_io_offset: u64,
    pub old_identity: Option<DataDiskIdentity>,
    pub array_name: String,
    pub separate_meta_path: Option<PathBuf>,
    pub parity_intent_on_disk: bool,
}

/// Result of single-pass [`prepare_spare_disk`] returned to coordinator replace.
pub enum PreparedSpareLayout {
    /// Whole disk / `.img` formatted or reused with symmetric P1 + P2 GPT.
    GptWholeDisk {
        reused_existing: bool,
        p1_start: u64,
        p1_len: u64,
        p2_start: u64,
        p2_len: u64,
        p2_geom: MetaGeometry,
        identity: DataDiskIdentity,
    },
    /// Kernel Partition 1 node reattached against a separate Partition 2 node.
    GptSeparateMeta {
        p2_path: PathBuf,
        p2_file: File,
        p2_len: u64,
        p2_align: u32,
        p2_geom: MetaGeometry,
        io_offset: u64,
        identity: Option<DataDiskIdentity>,
    },
    /// Zero-touch `MetadataMode::External` payload target.
    External {
        payload_offset: u64,
        new_io_offset: u64,
        identity: DataDiskIdentity,
    },
}

fn select_member_gpt_p1<'a>(
    table: &'a gpt::GptTable,
    role: MemberRole,
    expected_part_uuid: Option<&str>,
) -> Option<&'a gpt::GptPartition> {
    if let Some(pu) = expected_part_uuid
        && let Some(p) = table.partitions.iter().find(|p| {
            p.type_guid != FERRAID_META_TYPE_GUID_BYTES
                && p.part_uuid_str().eq_ignore_ascii_case(pu)
        })
    {
        return Some(p);
    }
    if role == MemberRole::Parity {
        let p1s = table.find_by_type(&FERRAID_PARITY_TYPE_GUID_BYTES);
        if p1s.len() == 1 {
            return Some(p1s[0]);
        }
    }
    table
        .partition(1)
        .filter(|p| p.type_guid != FERRAID_META_TYPE_GUID_BYTES)
}

fn spare_p2_geometry(
    p2_len: u64,
    required_len: u64,
    region_size: u64,
    parity_intent_on_disk: bool,
) -> std::result::Result<MetaGeometry, String> {
    if parity_intent_on_disk {
        parity_meta_geometry(p2_len, required_len, region_size)
            .map_err(|e| format!("parity Partition 2 ({p2_len} bytes) cannot hold metadata: {e}"))
    } else {
        data_meta_geometry(p2_len)
            .map_err(|e| format!("member Partition 2 ({p2_len} bytes) cannot hold metadata: {e}"))
    }
}

fn reusable_member_gpt<'a>(
    table: &'a gpt::GptTable,
    role: MemberRole,
    required_len: u64,
    region_size: u64,
    parity_intent_on_disk: bool,
    expected_part_uuid: Option<&str>,
) -> Option<(&'a gpt::GptPartition, &'a gpt::GptPartition, MetaGeometry)> {
    let p1 = select_member_gpt_p1(table, role, expected_part_uuid)?;
    let p2s = table.find_by_type(&FERRAID_META_TYPE_GUID_BYTES);
    if p2s.len() != 1 {
        return None;
    }
    let tl = table.logical_bs;
    let p2 = p2s[0];
    if p1.len_bytes(tl) < required_len {
        return None;
    }
    let p2_geom = spare_p2_geometry(
        p2.len_bytes(tl),
        required_len,
        region_size,
        parity_intent_on_disk,
    )
    .ok()?;
    Some((p1, p2, p2_geom))
}

/// Validate AND prepare a replacement / self-reattached / resumed spare disk
/// in a single blocking pass (called via `smol::unblock`).
///
/// Replaces multi-pass blocking validation + separate GPT format / external
/// identity probing in `coordinator::replace`.
pub fn prepare_spare_disk(
    req: &SparePrepRequest,
) -> std::result::Result<PreparedSpareLayout, String> {
    let old_part_uuid = req
        .old_identity
        .as_ref()
        .and_then(|id| id.part_uuid.as_deref());

    match req.metadata_mode {
        MetadataMode::Gpt => {
            // Case A: kernel partition-node reattach with separate Partition 2 path.
            if req.self_replace
                && let Some(ref p2_path) = req.separate_meta_path
            {
                let avail = req.dev_len.saturating_sub(req.old_io_offset);
                if avail < req.required_len {
                    return Err(format!(
                        "reattach Partition 1 too small: {avail} < {}",
                        req.required_len
                    ));
                }
                let (p2_file, p2_len, p2_align) = UringDev::open_backing(p2_path)
                    .map_err(|e| format!("open Partition 2 {}: {e:#}", p2_path.display()))?;
                let p2_geom = spare_p2_geometry(
                    p2_len,
                    req.required_len,
                    req.region_size,
                    req.parity_intent_on_disk,
                )?;
                return Ok(PreparedSpareLayout::GptSeparateMeta {
                    p2_path: p2_path.clone(),
                    p2_file,
                    p2_len,
                    p2_align,
                    p2_geom,
                    io_offset: req.old_io_offset,
                    identity: req.old_identity.clone(),
                });
            }

            // Case B: whole-disk or `.img` symmetric GPT spare.
            let is_part = is_block_partition(&req.spare_path);
            let file = std::fs::OpenOptions::new()
                .read(true)
                .write(true)
                .open(&req.spare_path)
                .map_err(|e| format!("open spare {}: {e}", req.spare_path.display()))?;
            let is_block = file
                .metadata()
                .is_ok_and(|m| m.file_type().is_block_device());

            if (req.self_replace || req.resuming)
                && !is_part
                && let Some(table) =
                    try_read_gpt_any_lbs(&file, req.dev_len, req.logical_bs, is_block)
                && let Some((p1, p2, p2_geom)) = reusable_member_gpt(
                    &table,
                    req.role,
                    req.required_len,
                    req.region_size,
                    req.parity_intent_on_disk,
                    old_part_uuid,
                )
            {
                let tl = table.logical_bs;
                let p1_len = p1.len_bytes(tl);
                let identity = DataDiskIdentity {
                    part_uuid: Some(p1.part_uuid_str()),
                    disk_guid: Some(table.disk_guid_str()),
                };
                return Ok(PreparedSpareLayout::GptWholeDisk {
                    reused_existing: true,
                    p1_start: p1.start_bytes(tl),
                    p1_len,
                    p2_start: p2.start_bytes(tl),
                    p2_len: p2.len_bytes(tl),
                    p2_geom,
                    identity,
                });
            }

            if is_part {
                return Err(format!(
                    "replacement device {} is a partition node; --mode gpt requires a whole disk \
                     for symmetric Partition 1 + Partition 2",
                    req.spare_path.display()
                ));
            }

            let p1_label = member_p1_label(req.role, &req.array_name);
            let specs = plan_member_gpt(
                req.dev_len,
                req.logical_bs,
                req.role,
                &p1_label,
                &req.array_name,
                MEMBER_META_TAIL_BYTES,
            )
            .map_err(|e| {
                format!(
                    "replacement GPT disk {} too small ({} bytes) for Partition 1 \
                     ({} bytes) + 16 MiB Partition 2 metadata: {e:#}",
                    req.spare_path.display(),
                    req.dev_len,
                    req.required_len
                )
            })?;
            let p1_len = specs[0].len_bytes(req.logical_bs);
            let p2_len = specs[1].len_bytes(req.logical_bs);
            if p1_len < req.required_len {
                return Err(format!(
                    "spare {} too small: GPT Partition 1 is {p1_len} bytes, {} required",
                    req.spare_path.display(),
                    req.required_len
                ));
            }
            let p2_geom = spare_p2_geometry(
                p2_len,
                req.required_len,
                req.region_size,
                req.parity_intent_on_disk,
            )?;

            let disk_guid = generate_gpt_uuid().map_err(|e| format!("{e:#}"))?;
            let table = write_gpt_layout(&file, req.dev_len, req.logical_bs, disk_guid, &specs)
                .map_err(|e| format!("write symmetric GPT: {e:#}"))?;
            if let Err(e) = reread_partition_table(&file) {
                log::debug!(
                    "BLKRRPART on spare {} skipped: {e:#}",
                    req.spare_path.display()
                );
            }

            let tl = table.logical_bs;
            let p1 = select_member_gpt_p1(&table, req.role, old_part_uuid)
                .ok_or_else(|| "spare GPT missing payload Partition 1".to_string())?;
            let p2 = table
                .find_by_type(&FERRAID_META_TYPE_GUID_BYTES)
                .into_iter()
                .next()
                .ok_or_else(|| "spare GPT missing metadata Partition 2".to_string())?;
            let p1_len = p1.len_bytes(tl);
            let identity = DataDiskIdentity {
                part_uuid: Some(p1.part_uuid_str()),
                disk_guid: Some(table.disk_guid_str()),
            };
            Ok(PreparedSpareLayout::GptWholeDisk {
                reused_existing: false,
                p1_start: p1.start_bytes(tl),
                p1_len,
                p2_start: p2.start_bytes(tl),
                p2_len: p2.len_bytes(tl),
                p2_geom,
                identity,
            })
        }
        MetadataMode::External => {
            let canon =
                std::fs::canonicalize(&req.spare_path).unwrap_or_else(|_| req.spare_path.clone());
            let file = std::fs::OpenOptions::new()
                .read(true)
                .open(&canon)
                .map_err(|e| format!("open spare {} for identity probe: {e}", canon.display()))?;
            let is_block = file
                .metadata()
                .map_err(|e| format!("stat {}: {e}", canon.display()))?
                .file_type()
                .is_block_device();
            let is_part = is_block && is_block_partition(&canon);

            if req.old_io_offset == 0 {
                if !is_part {
                    if let Some(gpt) =
                        try_read_gpt_any_lbs(&file, req.dev_len, req.logical_bs, is_block)
                        && let Some(p1) = gpt.partition(1)
                    {
                        let p1_start = p1.start_bytes(gpt.logical_bs);
                        let p1_len = p1.len_bytes(gpt.logical_bs);
                        if p1_start.checked_add(p1_len).is_none_or(|e| e > req.dev_len) {
                            return Err(format!(
                                "replacement External GPT disk {} Partition 1 exceeds device length {}",
                                canon.display(),
                                req.dev_len
                            ));
                        }
                        if p1_len < req.required_len {
                            return Err(format!(
                                "replacement External device too small: {p1_len} usable bytes, \
                                 {} required",
                                req.required_len
                            ));
                        }
                        return Ok(PreparedSpareLayout::External {
                            payload_offset: p1_start,
                            new_io_offset: 0,
                            identity: DataDiskIdentity {
                                part_uuid: Some(p1.part_uuid_str()),
                                disk_guid: Some(gpt.disk_guid_str()),
                            },
                        });
                    }
                    if let Some(mbr) =
                        try_read_mbr_any_lbs(&file, req.dev_len, req.logical_bs, is_block)
                        && let Some(p1) = mbr.partition(1)
                    {
                        let p1_start = p1.start_bytes(mbr.logical_bs);
                        let p1_len = p1.len_bytes(mbr.logical_bs);
                        if p1_start.checked_add(p1_len).is_none_or(|e| e > req.dev_len) {
                            return Err(format!(
                                "replacement External MBR disk {} Partition 1 exceeds device length {}",
                                canon.display(),
                                req.dev_len
                            ));
                        }
                        if p1_len < req.required_len {
                            return Err(format!(
                                "replacement External device too small: {p1_len} usable bytes, \
                                 {} required",
                                req.required_len
                            ));
                        }
                        return Ok(PreparedSpareLayout::External {
                            payload_offset: p1_start,
                            new_io_offset: 0,
                            identity: DataDiskIdentity {
                                part_uuid: Some(mbr.part_uuid_str(1)),
                                disk_guid: Some(mbr.disk_guid_str()),
                            },
                        });
                    }
                    return Err(format!(
                        "replacement External device {} has neither a valid GPT nor MBR partition table (raw unpartitioned disks are not supported)",
                        canon.display()
                    ));
                }

                let probed =
                    probe_zero_touch_member(&canon, &file).map_err(|e| format!("{e:#}"))?;
                if probed.p1_len < req.required_len {
                    return Err(format!(
                        "replacement External device too small: {} usable bytes, {} required",
                        probed.p1_len, req.required_len
                    ));
                }
                return Ok(PreparedSpareLayout::External {
                    payload_offset: 0,
                    new_io_offset: 0,
                    identity: probed.identity,
                });
            }

            let avail = req.dev_len.saturating_sub(req.old_io_offset);
            if avail < req.required_len {
                return Err(format!(
                    "replacement External device too small: {avail} usable bytes, {} required",
                    req.required_len
                ));
            }
            let end = req
                .old_io_offset
                .checked_add(req.required_len)
                .ok_or_else(|| "spare payload range overflow".to_string())?;
            if end > req.dev_len {
                return Err(format!(
                    "replacement device {} too small: need {end} bytes, have {}",
                    canon.display(),
                    req.dev_len
                ));
            }

            let identity = if is_part {
                let (pu, _tg, dg) =
                    lookup_kernel_partition_table_by_path(&canon).ok_or_else(|| {
                        format!(
                            "replacement partition {} has neither a valid GPT nor MBR parent partition table",
                            canon.display()
                        )
                    })?;
                DataDiskIdentity {
                    part_uuid: Some(pu),
                    disk_guid: Some(dg),
                }
            } else if let Some(gpt) =
                try_read_gpt_any_lbs(&file, req.dev_len, req.logical_bs, is_block)
            {
                DataDiskIdentity::from_disk_guid(gpt.disk_guid_str())
            } else if let Some(mbr) =
                try_read_mbr_any_lbs(&file, req.dev_len, req.logical_bs, is_block)
            {
                DataDiskIdentity::from_disk_guid(mbr.disk_guid_str())
            } else {
                return Err(format!(
                    "replacement External device {} has neither a valid GPT nor MBR partition table (raw unpartitioned disks are not supported)",
                    canon.display()
                ));
            };

            Ok(PreparedSpareLayout::External {
                payload_offset: req.old_io_offset,
                new_io_offset: req.old_io_offset,
                identity,
            })
        }
    }
}

/// Format 16 raw bytes as 32 lowercase hex characters (log/error output).
pub fn hex16(bytes: [u8; 16]) -> String {
    let mut s = String::with_capacity(32);
    for b in bytes {
        s.push(char::from_digit((b >> 4) as u32, 16).expect("nibble"));
        s.push(char::from_digit((b & 0x0f) as u32, 16).expect("nibble"));
    }
    s
}

/// Generate a fresh 256-bit GUID from `/dev/urandom` (identity generation
/// lives in the daemon/engine only; ferraid-core stays sim-pure).
pub fn generate_guid() -> Result<Guid> {
    let mut bytes = [0u8; 32];
    read_urandom(&mut bytes)?;
    Ok(Guid(bytes))
}

fn read_urandom(buf: &mut [u8]) -> Result<()> {
    use std::io::Read;
    let mut f = std::fs::File::open("/dev/urandom").context("open /dev/urandom")?;
    f.read_exact(buf).context("read /dev/urandom")?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support::temp_disk;
    use ferraid_core::file_dev::FileDev;
    use ferraid_core::meta_region::{MEMBER_META_TAIL_BYTES, META_FORMAT_VERSION, probe_anchor};

    const PART2_LEN: u64 = MEMBER_META_TAIL_BYTES;
    const REGION: u64 = 16384;

    #[test]
    fn format_marks_all_dirty_and_reopens() {
        let disk = temp_disk(PART2_LEN);
        let dev = FileDev::open(disk.path(), true).unwrap();
        let geom = parity_meta_geometry(dev.len_bytes(), 16 << 20, REGION).unwrap();
        let uuid = [7u8; 16];
        let iparams = intent_params(uuid, REGION, 64 * REGION);

        let log = smol::block_on(format_parity_intent(
            geom.intent_window(dev.clone()).unwrap(),
            &iparams,
        ))
        .unwrap();
        assert_eq!(log.dirty_regions().len(), 64);
        drop(log);

        let window = geom.intent_window(dev).unwrap();
        let reopened = smol::block_on(open_parity_intent(window, uuid, Some(&iparams)))
            .unwrap()
            .expect("valid log");
        assert_eq!(reopened.dirty_regions().len(), 64);
    }

    #[test]
    fn stale_geometry_reads_as_no_valid_log() {
        let disk = temp_disk(PART2_LEN);
        let dev = FileDev::open(disk.path(), true).unwrap();
        let geom = parity_meta_geometry(dev.len_bytes(), 16 << 20, REGION).unwrap();
        let uuid = [7u8; 16];
        let iparams = intent_params(uuid, REGION, 64 * REGION);
        smol::block_on(format_parity_intent(
            geom.intent_window(dev.clone()).unwrap(),
            &iparams,
        ))
        .unwrap();

        let expected = intent_params(uuid, REGION / 2, 64 * REGION);
        let window = geom.intent_window(dev).unwrap();
        let got = smol::block_on(open_parity_intent(window, uuid, Some(&expected))).unwrap();
        assert!(got.is_none(), "stale geometry must filter to None");
    }

    #[test]
    fn unformatted_window_opens_as_none() {
        let disk = temp_disk(PART2_LEN);
        let dev = FileDev::open(disk.path(), true).unwrap();
        let geom = parity_meta_geometry(dev.len_bytes(), 16 << 20, REGION).unwrap();
        let window = geom.intent_window(dev).unwrap();
        let got = smol::block_on(open_parity_intent(window, [0u8; 16], None)).unwrap();
        assert!(got.is_none(), "blank window must read as no-valid-log");

        let dev = FileDev::open(disk.path(), false).unwrap();
        assert!(smol::block_on(probe_anchor(&dev)).unwrap().is_none());
    }

    #[test]
    fn stale_parity_epoch_reads_as_no_valid_log() {
        let disk = temp_disk(PART2_LEN);
        let dev = FileDev::open(disk.path(), true).unwrap();
        let geom = parity_meta_geometry(dev.len_bytes(), 16 << 20, REGION).unwrap();
        let uuid = [9u8; 16];
        let epoch0 = intent_params_with_epoch(uuid, REGION, 64 * REGION, 0);

        let log = smol::block_on(format_parity_intent(
            geom.intent_window(dev.clone()).unwrap(),
            &epoch0,
        ))
        .unwrap();
        let all_regions: Vec<u64> = (0..epoch0.region_count()).collect();
        smol::block_on(log.clear_dirty(&all_regions)).unwrap();
        smol::block_on(log.set_clean_shutdown()).unwrap();
        assert_eq!(log.dirty_regions().len(), 0);
        drop(log);

        let reopened = smol::block_on(open_parity_intent(
            geom.intent_window(dev.clone()).unwrap(),
            uuid,
            Some(&epoch0),
        ))
        .unwrap()
        .expect("matching epoch must open");
        assert_eq!(reopened.params().parity_epoch(), 0);
        assert_eq!(reopened.dirty_regions().len(), 0);
        drop(reopened);

        let epoch1 = intent_params_with_epoch(uuid, REGION, 64 * REGION, 1);
        let fenced = smol::block_on(open_parity_intent(
            geom.intent_window(dev).unwrap(),
            uuid,
            Some(&epoch1),
        ))
        .unwrap();
        assert!(
            fenced.is_none(),
            "mismatched parity_epoch must filter to None"
        );
    }

    #[test]
    fn anchor_data_and_parity_roundtrip_via_probe() {
        for role in [MemberRole::Data, MemberRole::Parity] {
            let disk = temp_disk(PART2_LEN);
            let dev = FileDev::open(disk.path(), true).unwrap();
            let geom = match role {
                MemberRole::Data => data_meta_geometry(dev.len_bytes()).unwrap(),
                MemberRole::Parity => {
                    parity_meta_geometry(dev.len_bytes(), 16 << 20, REGION).unwrap()
                }
            };

            let array_guid = generate_guid().unwrap();
            let disk_guid = generate_guid().unwrap();
            smol::block_on(write_member_anchor(
                &dev, &geom, array_guid, disk_guid, role,
            ))
            .unwrap();

            let anchor = smol::block_on(probe_anchor(&dev))
                .unwrap()
                .expect("anchor present");
            assert_eq!(anchor.format_version, META_FORMAT_VERSION);
            assert_eq!(anchor.array_guid, array_guid);
            assert_eq!(anchor.disk_guid, disk_guid);
            assert_eq!(anchor.role, role);
            assert_eq!(anchor.meta_len, geom.meta_len());

            let reconstructed = geometry_from_anchor(dev.len_bytes(), &anchor).unwrap();
            assert_eq!(reconstructed, geom);
        }
    }

    #[test]
    fn format_find_and_wipe_gpt_member_roundtrip() {
        let disk_len = 64 << 20;
        let disk = temp_disk(disk_len);
        let array_guid = generate_guid().unwrap();
        let disk_guid = generate_guid().unwrap();
        let iparams = intent_params_with_epoch(array_guid.uuid16(), REGION, 16 << 20, 0);

        let lock = open_locked_rw(disk.path()).unwrap();
        let res = format_member_disk(
            disk.path(),
            &lock,
            MemberRole::Parity,
            MemberFormatMode::Gpt {
                adopt: false,
                pool_name: "tank",
                array_guid,
                disk_guid,
                intent: Some(&iparams),
            },
        )
        .unwrap()
        .into_gpt()
        .unwrap();
        drop(lock);
        assert!(res.identity.part_uuid.is_some());

        let layout = find_member_gpt_layout(disk.path())
            .unwrap()
            .expect("GPT layout present");
        assert_eq!(layout.partition_count, 2);
        assert!(layout.p1_is_ferraid_parity);
        assert_eq!(layout.p2_start, res.p2_start);
        assert_eq!(layout.p2_len, res.p2_len);

        let anchor = smol::block_on(probe_anchor(&res.p2_window))
            .unwrap()
            .expect("anchor written");
        assert_eq!(anchor.disk_guid, disk_guid);
        drop(res);

        assert!(wipe_member_disk(disk.path()).unwrap());
        let fdev = FileDev::open(disk.path(), false).unwrap();
        let win = WindowedDev::new(fdev, layout.p2_start, layout.p2_len).unwrap();
        assert!(smol::block_on(probe_anchor(&win)).unwrap().is_none());
        assert!(!wipe_member_disk(disk.path()).unwrap());
    }
}
