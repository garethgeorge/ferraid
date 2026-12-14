//! `ferraidd create`: offline pool formatting across the two symmetric
//! metadata modes:
//!
//! - [`MetadataMode::Gpt`] *(default)*: symmetric 2-partition UEFI GPT on EVERY
//!   member disk (data and parity alike):
//!   - Partition 1 = payload (`LINUX_FILESYSTEM` on data, `FERRAID_PARITY` on
//!     parity, exact same byte length on equal-sized disks).
//!   - Partition 2 = 16 MiB `FERRAID_META_TYPE_GUID` carrying a write-once v2
//!     anchor + 2PC `ConfigMirror` A/B slots on **every** member disk (plus the
//!     ALL-DIRTY `IntentLog` at `parity_epoch = 0` on parity Partition 2 unless
//!     overridden by `--intent-log-dir` or `--no-intent-bitmap`), paired with
//!     [`PosixHostConfigStore`].
//!   - With `--keep-existing-data` (`DataInitMode::Adopt`), existing GPT data
//!     disks preserve their `DiskGUID` and all existing partition entries and
//!     payload bytes verbatim while appending the 16 MiB Partition 2 in free GPT
//!     tail space.
//! - [`MetadataMode::External`] *(zero-touch on all disks)*: writes **0 ferraid
//!   bytes** and makes **0 partition edits** on every data and parity disk
//!   (accepts GPT, MBR, or raw whole disks / partitions untouched). Config lives
//!   in [`PosixHostConfigStore`] (+ optional secondary backups); parity intent
//!   logs live under `--intent-log-dir` (defaulting to `<pool_dir>/`) unless
//!   disabled by `--no-intent-bitmap` (`clean_flag_only`). Surfaces
//!   `SingleConfigCopy` when no reachable secondary config mirror is configured.
//!
//! Both modes enforce pre-flight safety guards (canonical device deduplication,
//! unconditional mount/holder/flock/`O_EXCL` checks, and read-only foreign
//! signature probing) BEFORE opening any target read-write, and hold exclusive
//! `flock` locks for the full formatting duration.

use std::fs::{File, OpenOptions};
use std::os::unix::fs::{FileExt, FileTypeExt, MetadataExt, OpenOptionsExt};
use std::os::unix::io::AsRawFd;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail, ensure};
use ferraid_core::blockdev::BLOCK_ALIGN;
use ferraid_core::config_store::ConfigMirror;
use ferraid_core::dev_adapters::WindowedDev;
use ferraid_core::file_dev::FileDev;
use ferraid_core::layout::{ArrayLayout, align_down};
use ferraid_core::meta::{
    ARRAY_META_FORMAT_VERSION, ArrayMeta, DataDiskIdentity, FsKind, FsSignature, Guid, MemberMeta,
    MemberRole, MemberState, MetadataMode, ParityScheme,
};
use ferraid_core::meta_region::{
    FERRAID_META_TYPE_GUID_BYTES, FERRAID_PARITY_TYPE_GUID_BYTES, MEMBER_META_TAIL_BYTES,
    MetaGeometry,
};

use crate::datapath::ublk::passthrough::backing_geometry;
use crate::storage::gpt::{
    self, GptTable, generate_gpt_uuid, plan_append_meta_partition, plan_member_gpt, read_gpt,
    reread_partition_table, write_gpt_layout,
};
use crate::storage::host_config::{
    PosixHostConfigStore, resolve_external_meta_dir, store_for_pool, write_meta_dir_link,
    write_mirrors_conf,
};
use crate::storage::member_format::{
    data_meta_geometry, ensure_external_intent_file, external_intent_path, format_parity_intent,
    generate_guid, intent_params_with_epoch, parity_meta_geometry, write_member_anchor_v2,
};
use crate::storage::preflight::{
    PreflightOpts, PreflightReport, TargetRole, check_mounts_and_holders, dedup_canonical_devices,
    format_uuid_be, preflight_check_target, probe_fs_signature,
};

/// How member disks are initialized during `create` or `add`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DataInitMode {
    /// Blank disk: in [`MetadataMode::Gpt`], write symmetric 2-partition GPT
    /// (Partition 1 payload + Partition 2 16 MiB metadata). In
    /// [`MetadataMode::External`], zero-touch inspect without modifying disks.
    #[default]
    Fresh,
    /// Preserve existing data (`--keep-existing-data` / `--adopt`):
    /// - In [`MetadataMode::Gpt`], append Partition 2 in free GPT tail space
    ///   while preserving existing `DiskGUID`, Partition 1, and payload bytes
    ///   verbatim.
    /// - In [`MetadataMode::External`], strictly read-only inspection across
    ///   all disks.
    Adopt,
    /// Unpartitioned escape hatch (`--raw`, [`MetadataMode::External`] only):
    /// open strictly read-only, zero GPT writes, bind raw device span
    /// `[0 .. align_down(len, BLOCK_ALIGN))`.
    Raw,
}

/// Full options controlling [`format_pool_with_options`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CreateOptions {
    /// Metadata persistence mode (default [`MetadataMode::Gpt`]).
    pub metadata_mode: MetadataMode,
    /// Data-disk (and `External` parity) initialization mode.
    pub data_init: DataInitMode,
    /// Explicit destructive override (`--force`) for foreign or inactive
    /// Ferraid signatures. Never bypasses mount/holder/lock guards.
    pub force: bool,
    /// Skip on-disk/external intent bitmaps (`--no-intent-bitmap`) and rely on
    /// clean-shutdown tracking (`clean_state.json`) instead. Supported in both
    /// [`MetadataMode::Gpt`] and [`MetadataMode::External`].
    pub clean_flag_only: bool,
    /// Override base directory for [`PosixHostConfigStore`] (default:
    /// `host_config::host_pools_dir(None)`).
    pub host_config_dir: Option<PathBuf>,
    /// Override metadata directory for external `intent_p*.img` /
    /// `clean_state.json` (persisted in `<pool_dir>/meta_dir.link`). Supported
    /// in both [`MetadataMode::Gpt`] (`--intent-log-dir`) and
    /// [`MetadataMode::External`].
    pub meta_dir: Option<PathBuf>,
    /// Secondary atomic config mirror targets persisted into `mirrors.conf`.
    pub config_mirrors: Vec<PathBuf>,
    /// Opt-in secondary mirror target on a mounted data filesystem (directory
    /// or explicit `.json` file), persisted into `mirrors.conf`.
    pub config_mirror_on_data: Option<PathBuf>,
    /// IO alignment floor for `layout.required_parity_len_aligned` (bytes;
    /// defaults to `BLOCK_ALIGN` = 4096; `0` also uses `BLOCK_ALIGN`).
    pub io_align: u64,
}

impl Default for CreateOptions {
    fn default() -> Self {
        Self {
            metadata_mode: MetadataMode::Gpt,
            data_init: DataInitMode::Fresh,
            force: false,
            clean_flag_only: false,
            host_config_dir: None,
            meta_dir: None,
            config_mirrors: Vec::new(),
            config_mirror_on_data: None,
            io_align: BLOCK_ALIGN as u64,
        }
    }
}

/// One formatted member disk, for the CLI to print.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FormatDiskReport {
    pub name: String,
    pub guid: Guid,
    pub path: PathBuf,
    pub role: MemberRole,
    /// Bytes exposed to the array (data area / parity cover capacity).
    pub usable_bytes: u64,
    /// Bytes reserved on this disk for ferraid Partition 2 metadata (`16 MiB`
    /// in [`MetadataMode::Gpt`], `0` in [`MetadataMode::External`]).
    pub meta_bytes: u64,
}

/// What [`format_pool`] / [`format_pool_with_options`] built, for the CLI to
/// print (these functions print nothing themselves).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FormatReport {
    pub array_guid: Guid,
    pub metadata_mode: MetadataMode,
    /// Per-disk identity, data members then parity members, in CLI order.
    pub disks: Vec<FormatDiskReport>,
    /// Parity coverage: the `io_align`-aligned max usable data length each
    /// parity disk's usable prefix spans.
    pub parity_cover: u64,
    /// Regions marked dirty for the initial parity sync (all of them).
    pub regions_to_sync: u64,
    /// Non-fatal `SingleConfigCopy` warning for [`MetadataMode::External`]
    /// pools with 0 reachable secondary config mirrors.
    pub config_redundancy_warning: Option<String>,
}

/// Convenience pool formatter using [`CreateOptions::default()`]
/// ([`MetadataMode::Gpt`]).
pub fn format_pool(
    name: &str,
    data: &[PathBuf],
    parity: &[PathBuf],
    granule_size: u64,
    region_size: u64,
) -> Result<FormatReport> {
    format_pool_with_options(
        name,
        data,
        parity,
        granule_size,
        region_size,
        &CreateOptions::default(),
    )
}

/// Format a new pool in [`MetadataMode::Gpt`] or [`MetadataMode::External`]
/// according to `opts`, enforcing pre-flight safety guards BEFORE any write.
pub fn format_pool_with_options(
    name: &str,
    data: &[PathBuf],
    parity: &[PathBuf],
    granule_size: u64,
    region_size: u64,
    opts: &CreateOptions,
) -> Result<FormatReport> {
    ensure!(!data.is_empty(), "at least one data disk is required");
    ensure!(!parity.is_empty(), "at least one parity disk is required");
    validate_create_options(opts)?;

    let layout = ArrayLayout::new(
        granule_size,
        region_size,
        data.len() as u32,
        parity.len() as u32,
    )
    .map_err(|e| anyhow::anyhow!("invalid geometry: {e}"))?;

    // ---- 1. Pre-flight FIRST across all data + parity targets (zero writes) ----
    let all_paths: Vec<PathBuf> = data.iter().chain(parity.iter()).cloned().collect();
    dedup_canonical_devices(&all_paths)?;

    let pf_opts = PreflightOpts {
        adopt: opts.data_init == DataInitMode::Adopt,
        force: opts.force,
        raw: opts.data_init == DataInitMode::Raw,
        external_mode: opts.metadata_mode == MetadataMode::External,
    };

    let mut data_reports: Vec<PreflightReport> = Vec::with_capacity(data.len());
    for (i, path) in data.iter().enumerate() {
        check_mounts_and_holders(path)
            .with_context(|| format!("pre-flight mount/holder check on data disk d{i}"))?;
        let rep = preflight_check_target(path, TargetRole::DataAdd, pf_opts).map_err(|e| {
            let msg = format!("{e:#}");
            if msg.contains("existing Ferraid member anchor") {
                e.context(format!(
                    "data disk d{i} ({}) already carries a ferraid member anchor; \
                     refusing to overwrite it",
                    path.display()
                ))
            } else {
                e.context(format!(
                    "pre-flight check failed for data disk d{i} ({})",
                    path.display()
                ))
            }
        })?;
        data_reports.push(rep);
    }

    let mut parity_reports: Vec<PreflightReport> = Vec::with_capacity(parity.len());
    for (j, path) in parity.iter().enumerate() {
        check_mounts_and_holders(path)
            .with_context(|| format!("pre-flight mount/holder check on parity disk p{j}"))?;
        let rep = preflight_check_target(path, TargetRole::Parity, pf_opts).map_err(|e| {
            let msg = format!("{e:#}");
            if msg.contains("existing Ferraid member anchor") {
                e.context(format!(
                    "parity disk p{j} ({}) already carries a ferraid member anchor; \
                     refusing to overwrite it",
                    path.display()
                ))
            } else {
                e.context(format!(
                    "pre-flight check failed for parity disk p{j} ({})",
                    path.display()
                ))
            }
        })?;
        parity_reports.push(rep);
    }

    let max_logical_bs = data_reports
        .iter()
        .chain(parity_reports.iter())
        .map(|r| r.logical_bs)
        .max()
        .unwrap_or(512);
    let effective_io_align = if opts.io_align == 0 {
        BLOCK_ALIGN as u64
    } else {
        opts.io_align
    }
    .max(max_logical_bs)
    .max(2);

    match opts.metadata_mode {
        MetadataMode::Gpt => format_gpt(
            name,
            data,
            parity,
            &data_reports,
            &parity_reports,
            &layout,
            granule_size,
            region_size,
            effective_io_align,
            opts,
        ),
        MetadataMode::External => format_external(
            name,
            data,
            parity,
            &data_reports,
            &parity_reports,
            &layout,
            granule_size,
            region_size,
            effective_io_align,
            opts,
        ),
    }
}

fn validate_create_options(opts: &CreateOptions) -> Result<()> {
    ensure!(
        !(opts.data_init == DataInitMode::Adopt && opts.force),
        "--adopt / --keep-existing-data and --force are mutually exclusive"
    );
    if opts.metadata_mode == MetadataMode::Gpt {
        ensure!(
            opts.data_init != DataInitMode::Raw,
            "--raw is not supported with --mode gpt (gpt mode requires a 2-partition GPT on \
             every member disk); use --mode external for raw unpartitioned disks"
        );
    }
    Ok(())
}

// ---- Mode 1: Symmetric GPT -------------------------------------------------

#[allow(clippy::too_many_arguments)]
fn format_gpt(
    name: &str,
    data: &[PathBuf],
    parity: &[PathBuf],
    data_reports: &[PreflightReport],
    parity_reports: &[PreflightReport],
    layout: &ArrayLayout,
    granule_size: u64,
    region_size: u64,
    io_align: u64,
    opts: &CreateOptions,
) -> Result<FormatReport> {
    let array_guid = generate_guid()?;

    // Reject kernel partition nodes BEFORE opening any target read-write:
    // MetadataMode::Gpt requires whole disks to lay out Partition 1 + Partition 2.
    for (i, path) in data.iter().enumerate() {
        ensure!(
            !is_block_partition(path),
            "data disk d{i} ({}) is a partition node; --mode gpt requires whole disks \
             (for symmetric GPT Partition 1 + Partition 2) — pass the whole disk or use \
             --mode external",
            path.display()
        );
    }
    for (j, path) in parity.iter().enumerate() {
        ensure!(
            !is_block_partition(path),
            "parity disk p{j} ({}) is a partition node; --mode gpt requires whole disks \
             (for symmetric GPT Partition 1 + Partition 2) — pass the whole disk or use \
             --mode external",
            path.display()
        );
    }

    // Hold exclusive read-write locks across all data + parity targets before
    // doing any geometry planning or writes.
    let mut data_locks: Vec<File> = Vec::with_capacity(data.len());
    for (i, path) in data.iter().enumerate() {
        let fd = open_locked_rw(path)
            .with_context(|| format!("lock data disk d{i} ({})", path.display()))?;
        data_locks.push(fd);
    }
    let mut parity_locks: Vec<File> = Vec::with_capacity(parity.len());
    for (j, path) in parity.iter().enumerate() {
        let fd = open_locked_rw(path)
            .with_context(|| format!("lock parity disk p{j} ({})", path.display()))?;
        parity_locks.push(fd);
    }

    // ---- Phase A: Plan & validate ALL data and parity geometries before writing ----
    let data_label = format!("ferraid-data-{name}");
    let parity_label = format!("ferraid-parity-{name}");

    struct DataPlan {
        specs: Vec<gpt::GptPartitionSpec>,
        disk_guid: [u8; 16],
        p1_part_num: u32,
        p1_start: u64,
        p1_len: u64,
        p2_len: u64,
        p2_geom: MetaGeometry,
        usable_bytes: u64,
        logical_bs: u64,
        dev_len: u64,
        probe_existing_fs: bool,
    }

    let mut data_plans: Vec<DataPlan> = Vec::with_capacity(data.len());
    for (i, (path, rep)) in data.iter().zip(data_reports.iter()).enumerate() {
        match opts.data_init {
            DataInitMode::Fresh => {
                let specs = plan_member_gpt(
                    rep.dev_len,
                    rep.logical_bs,
                    MemberRole::Data,
                    &data_label,
                    name,
                    MEMBER_META_TAIL_BYTES,
                )
                .with_context(|| {
                    format!("plan symmetric GPT for data disk d{i} ({})", path.display())
                })?;
                let p1_start = specs[0].start_bytes(rep.logical_bs);
                let p1_len = specs[0].len_bytes(rep.logical_bs);
                let p2_len = specs[1].len_bytes(rep.logical_bs);
                let usable_bytes = align_down(p1_len, BLOCK_ALIGN as u64);
                ensure!(
                    usable_bytes > 0,
                    "data disk d{i} ({}) Partition 1 ({p1_len} B) is smaller than {BLOCK_ALIGN} B",
                    path.display()
                );
                let p2_geom = data_meta_geometry(p2_len).map_err(|e| {
                    anyhow::anyhow!(
                        "data disk d{i} ({}) Partition 2 ({p2_len} B) cannot hold metadata: {e}",
                        path.display()
                    )
                })?;
                data_plans.push(DataPlan {
                    specs,
                    disk_guid: generate_gpt_uuid()?,
                    p1_part_num: 1,
                    p1_start,
                    p1_len,
                    p2_len,
                    p2_geom,
                    usable_bytes,
                    logical_bs: rep.logical_bs,
                    dev_len: rep.dev_len,
                    probe_existing_fs: false,
                });
            }
            DataInitMode::Adopt => {
                let Some(existing) = try_read_gpt_any_lbs(
                    &data_locks[i],
                    rep.dev_len,
                    rep.logical_bs,
                    rep.is_block_device,
                ) else {
                    bail!(
                        "data disk d{i} ({}) does not contain a valid UEFI GPT (MBR or raw \
                         disk cannot host a ferraid metadata partition under --mode gpt \
                         --keep-existing-data); use --mode external instead",
                        path.display()
                    );
                };
                let tl = existing.logical_bs;
                let p1 = existing.partition(1).ok_or_else(|| {
                    anyhow::anyhow!(
                        "data disk d{i} ({}) GPT has no Partition 1; --mode gpt \
                         --keep-existing-data requires Partition 1 or use --mode external",
                        path.display()
                    )
                })?;
                let p1_start = p1.start_bytes(tl);
                let p1_len = p1.len_bytes(tl);
                ensure!(
                    p1_start.saturating_add(p1_len) <= rep.dev_len,
                    "data disk d{i} ({}) Partition 1 [{p1_start}..{}) exceeds device length {}",
                    path.display(),
                    p1_start.saturating_add(p1_len),
                    rep.dev_len
                );
                let usable_bytes = align_down(p1_len, BLOCK_ALIGN as u64);
                ensure!(
                    usable_bytes > 0,
                    "data disk d{i} ({}) Partition 1 ({p1_len} B) is smaller than {BLOCK_ALIGN} B",
                    path.display()
                );
                let specs = plan_append_meta_partition(&existing, MEMBER_META_TAIL_BYTES, name)
                    .with_context(|| {
                        format!(
                            "plan Partition 2 append for existing data disk d{i} ({})",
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
                        "data disk d{i} ({}) Partition 2 ({p2_len} B) cannot hold metadata: {e}",
                        path.display()
                    )
                })?;
                data_plans.push(DataPlan {
                    specs,
                    disk_guid: existing.disk_guid,
                    p1_part_num: p1.part_num,
                    p1_start,
                    p1_len,
                    p2_len,
                    p2_geom,
                    usable_bytes,
                    logical_bs: tl,
                    dev_len: rep.dev_len,
                    probe_existing_fs: true,
                });
            }
            DataInitMode::Raw => unreachable!("validated in validate_create_options"),
        }
    }

    let max_data_p1_len = data_plans.iter().map(|p| p.p1_len).max().unwrap_or(0);
    let parity_cover =
        layout.required_parity_len_aligned(data_plans.iter().map(|p| p.usable_bytes), io_align);
    let iparams = intent_params_with_epoch(array_guid.uuid16(), region_size, parity_cover, 0);
    let region_count = iparams.region_count();
    let parity_intent_on_disk = !opts.clean_flag_only && opts.meta_dir.is_none();

    struct ParityPlan {
        specs: Vec<gpt::GptPartitionSpec>,
        p1_len: u64,
        p2_len: u64,
        p2_geom: MetaGeometry,
        logical_bs: u64,
        dev_len: u64,
    }

    let mut parity_plans: Vec<ParityPlan> = Vec::with_capacity(parity.len());
    for (j, (path, rep)) in parity.iter().zip(parity_reports.iter()).enumerate() {
        let specs = plan_member_gpt(
            rep.dev_len,
            rep.logical_bs,
            MemberRole::Parity,
            &parity_label,
            name,
            MEMBER_META_TAIL_BYTES,
        )
        .with_context(|| {
            format!(
                "plan symmetric GPT for parity disk p{j} ({})",
                path.display()
            )
        })?;
        let p1_len = specs[0].len_bytes(rep.logical_bs);
        let p2_len = specs[1].len_bytes(rep.logical_bs);
        if p1_len < parity_cover || p1_len < max_data_p1_len {
            let required = parity_cover.max(max_data_p1_len);
            bail!(
                "parity disk p{j} ({}) is too small: Partition 1 is {p1_len} bytes < required \
                 {required} bytes (max data Partition 1 is {max_data_p1_len} B, parity cover \
                 {parity_cover} B; use a larger parity disk or --mode external)",
                path.display()
            );
        }
        let p2_geom = if parity_intent_on_disk {
            parity_meta_geometry(p2_len, parity_cover, region_size).map_err(|e| {
                anyhow::anyhow!(
                    "parity disk p{j} ({}) Partition 2 ({p2_len} B) cannot hold metadata + intent \
                     log for {parity_cover} B cover @ {region_size} B regions: {e} \
                     (try --intent-log-dir or --no-intent-bitmap)",
                    path.display()
                )
            })?
        } else {
            data_meta_geometry(p2_len).map_err(|e| {
                anyhow::anyhow!(
                    "parity disk p{j} ({}) Partition 2 ({p2_len} B) cannot hold metadata: {e}",
                    path.display()
                )
            })?
        };
        parity_plans.push(ParityPlan {
            specs,
            p1_len,
            p2_len,
            p2_geom,
            logical_bs: rep.logical_bs,
            dev_len: rep.dev_len,
        });
    }

    // ---- Phase B: Execute symmetric GPT writes + Partition 2 formatting ----
    let mut members: Vec<MemberMeta> = Vec::with_capacity(data.len() + parity.len());
    let mut report_disks: Vec<FormatDiskReport> = Vec::with_capacity(data.len() + parity.len());
    let mut mirror_disks: Vec<(WindowedDev<FileDev>, MetaGeometry)> =
        Vec::with_capacity(data.len() + parity.len());
    let mut wrote_block_gpt = false;

    for (i, (path, plan)) in data.iter().zip(data_plans).enumerate() {
        let guid = generate_guid()?;
        let mname = format!("d{i}");
        let table = write_gpt_layout(
            &data_locks[i],
            plan.dev_len,
            plan.logical_bs,
            plan.disk_guid,
            &plan.specs,
        )
        .with_context(|| format!("write GPT on data disk {mname} ({})", path.display()))?;
        if data_reports[i].is_block_device {
            wrote_block_gpt = true;
        }
        if let Err(e) = reread_partition_table(&data_locks[i]) {
            log::debug!("BLKRRPART on data disk {} skipped: {e:#}", path.display());
        }
        let p1 = table
            .partition(plan.p1_part_num)
            .ok_or_else(|| anyhow::anyhow!("written data GPT missing Partition 1"))?;
        let p2 = table
            .find_by_type(&FERRAID_META_TYPE_GUID_BYTES)
            .into_iter()
            .next()
            .ok_or_else(|| anyhow::anyhow!("written data GPT missing Partition 2"))?;
        let p2_start = p2.start_bytes(plan.logical_bs);
        let p2_len = p2.len_bytes(plan.logical_bs);
        debug_assert_eq!(p2_len, plan.p2_len);

        let fs_sig = if plan.probe_existing_fs {
            probe_fs_signature_at_offset(
                &data_locks[i],
                plan.p1_start,
                plan.p1_len,
                plan.logical_bs,
            )?
        } else {
            None
        };

        let fdev = FileDev::open(path, true)
            .with_context(|| format!("open data disk {mname} ({})", path.display()))?;
        let p2_win = WindowedDev::new(fdev, p2_start, p2_len)
            .map_err(|e| anyhow::anyhow!("data P2 window on {mname}: {e}"))?;
        smol::block_on(write_member_anchor_v2(
            &p2_win,
            &plan.p2_geom,
            array_guid,
            guid,
            MemberRole::Data,
        ))
        .map_err(|e| anyhow::anyhow!("write v2 anchor on {mname} ({}): {e}", path.display()))?;

        report_disks.push(FormatDiskReport {
            name: mname.clone(),
            guid,
            path: path.clone(),
            role: MemberRole::Data,
            usable_bytes: plan.usable_bytes,
            meta_bytes: p2_len,
        });
        members.push(MemberMeta {
            guid,
            name: mname,
            role: MemberRole::Data,
            state: MemberState::Ok,
            usable_bytes: plan.usable_bytes,
            io_offset: 0,
            slot: None,
            parity_epoch: 0,
            tail_geom: Some(plan.p2_geom),
            identity: Some(DataDiskIdentity {
                dev_len_bytes: plan.p1_len,
                part_uuid: Some(p1.part_uuid_str()),
                gpt_disk_guid: Some(table.disk_guid_str()),
                hw_ids: Vec::new(),
                fs_sig,
                file_hint: None,
            }),
        });
        mirror_disks.push((p2_win, plan.p2_geom));
    }

    for (j, (path, plan)) in parity.iter().zip(parity_plans).enumerate() {
        let guid = generate_guid()?;
        let mname = format!("p{j}");
        let disk_guid = generate_gpt_uuid()?;
        let table = write_gpt_layout(
            &parity_locks[j],
            plan.dev_len,
            plan.logical_bs,
            disk_guid,
            &plan.specs,
        )
        .with_context(|| format!("write GPT on parity disk {mname} ({})", path.display()))?;
        if parity_reports[j].is_block_device {
            wrote_block_gpt = true;
        }
        if let Err(e) = reread_partition_table(&parity_locks[j]) {
            log::debug!("BLKRRPART on parity disk {} skipped: {e:#}", path.display());
        }
        let p1 = table
            .find_by_type(&FERRAID_PARITY_TYPE_GUID_BYTES)
            .into_iter()
            .next()
            .ok_or_else(|| anyhow::anyhow!("written parity GPT missing Partition 1"))?;
        let p2 = table
            .find_by_type(&FERRAID_META_TYPE_GUID_BYTES)
            .into_iter()
            .next()
            .ok_or_else(|| anyhow::anyhow!("written parity GPT missing Partition 2"))?;
        let p2_start = p2.start_bytes(plan.logical_bs);
        let p2_len = p2.len_bytes(plan.logical_bs);
        debug_assert_eq!(p2_len, plan.p2_len);

        let fdev = FileDev::open(path, true)
            .with_context(|| format!("open parity disk {mname} ({})", path.display()))?;
        let p2_win = WindowedDev::new(fdev.clone(), p2_start, p2_len)
            .map_err(|e| anyhow::anyhow!("parity P2 window on {mname}: {e}"))?;

        if parity_intent_on_disk {
            let intent_win = WindowedDev::new(fdev, p2_start, plan.p2_geom.intent_window_len())
                .map_err(|e| anyhow::anyhow!("parity P2 intent window on {mname}: {e}"))?;
            smol::block_on(format_parity_intent(intent_win, &iparams))
                .with_context(|| format!("format intent log in P2 of {mname}"))?;
        }
        smol::block_on(write_member_anchor_v2(
            &p2_win,
            &plan.p2_geom,
            array_guid,
            guid,
            MemberRole::Parity,
        ))
        .map_err(|e| anyhow::anyhow!("write v2 anchor on {mname} ({}): {e}", path.display()))?;

        let usable_bytes = align_down(plan.p1_len, BLOCK_ALIGN as u64);
        report_disks.push(FormatDiskReport {
            name: mname.clone(),
            guid,
            path: path.clone(),
            role: MemberRole::Parity,
            usable_bytes,
            meta_bytes: p2_len,
        });
        members.push(MemberMeta {
            guid,
            name: mname,
            role: MemberRole::Parity,
            state: MemberState::Ok,
            usable_bytes,
            io_offset: 0,
            slot: None,
            parity_epoch: 0,
            tail_geom: Some(plan.p2_geom),
            identity: Some(DataDiskIdentity {
                dev_len_bytes: plan.p1_len,
                part_uuid: Some(p1.part_uuid_str()),
                gpt_disk_guid: Some(table.disk_guid_str()),
                hw_ids: Vec::new(),
                fs_sig: None,
                file_hint: None,
            }),
        });
        mirror_disks.push((p2_win, plan.p2_geom));
    }

    let meta = ArrayMeta {
        format_version: ARRAY_META_FORMAT_VERSION,
        metadata_mode: MetadataMode::Gpt,
        parity_scheme: ParityScheme::Native,
        array_guid,
        array_name: name.to_string(),
        granule_size,
        region_size,
        members,
        replacements: Vec::new(),
        lineage: Vec::new(),
    };
    meta.validate()
        .map_err(|e| anyhow::anyhow!("generated Gpt config invalid (bug): {e}"))?;

    let all_mirrors = build_mirror_list(
        array_guid,
        &opts.config_mirrors,
        opts.config_mirror_on_data.as_deref(),
    );
    let host_store = store_for_pool(opts.host_config_dir.as_deref(), array_guid, &all_mirrors)?;
    if !all_mirrors.is_empty() {
        write_mirrors_conf(host_store.pool_dir(), host_store.secondary_mirrors())?;
    }
    if let Some(ref custom_meta_dir) = opts.meta_dir {
        write_meta_dir_link(host_store.pool_dir(), custom_meta_dir)?;
        if !opts.clean_flag_only {
            let req_intent_len = iparams.device_len_required();
            for j in 0..parity.len() {
                let intent_path = external_intent_path(custom_meta_dir, j);
                ensure_external_intent_file(&intent_path, req_intent_len)?;
                let idev = FileDev::open(&intent_path, true).with_context(|| {
                    format!("open external intent file {}", intent_path.display())
                })?;
                smol::block_on(format_parity_intent(idev, &iparams)).with_context(|| {
                    format!("format external intent file {}", intent_path.display())
                })?;
            }
        }
    }

    smol::block_on(
        ConfigMirror::<WindowedDev<FileDev>, PosixHostConfigStore>::format_with_host(
            mirror_disks,
            host_store,
            meta,
        ),
    )
    .map_err(|e| anyhow::anyhow!("write Gpt mirrored config: {e}"))?;

    // Release member `flock`s before settling udev so `systemd-udevd` can
    // process `BLKRRPART` uevents and populate `/dev/disk/by-partuuid/*` &
    // `/dev/disk/by-parttypeuuid/*` before a subsequent `up`/`serve` scans.
    drop(data_locks);
    drop(parity_locks);
    if wrote_block_gpt {
        best_effort_udevadm_settle();
    }

    Ok(FormatReport {
        array_guid,
        metadata_mode: MetadataMode::Gpt,
        disks: report_disks,
        parity_cover,
        regions_to_sync: region_count,
        config_redundancy_warning: None,
    })
}

// ---- Mode 2: External (zero-touch on all disks) ----------------------------

#[allow(clippy::too_many_arguments)]
fn format_external(
    name: &str,
    data: &[PathBuf],
    parity: &[PathBuf],
    data_reports: &[PreflightReport],
    parity_reports: &[PreflightReport],
    layout: &ArrayLayout,
    granule_size: u64,
    region_size: u64,
    io_align: u64,
    opts: &CreateOptions,
) -> Result<FormatReport> {
    let array_guid = generate_guid()?;

    // External mode NEVER writes ferraid bytes or modifies partitions on ANY
    // disk (data or parity alike) — open every disk strictly read-only.
    let mut locks: Vec<File> = Vec::with_capacity(data.len() + parity.len());
    for (idx, path) in data.iter().chain(parity.iter()).enumerate() {
        let fd = open_locked_ro(path)
            .with_context(|| format!("lock member #{idx} ({}) read-only", path.display()))?;
        locks.push(fd);
    }

    let probe_mode = if opts.data_init == DataInitMode::Raw {
        DataInitMode::Raw
    } else {
        DataInitMode::Adopt
    };

    let mut data_probes: Vec<ZeroTouchProbe> = Vec::with_capacity(data.len());
    for (i, (path, rep)) in data.iter().zip(data_reports.iter()).enumerate() {
        let mut probed = probe_zero_touch_disk(
            path,
            &locks[i],
            rep.dev_len,
            rep.logical_bs,
            rep.is_block_device,
            probe_mode,
        )
        .with_context(|| format!("inspect data disk d{i} ({})", path.display()))?;
        if opts.data_init == DataInitMode::Fresh {
            probed.identity.fs_sig = None;
        }
        data_probes.push(probed);
    }

    let parity_cover =
        layout.required_parity_len_aligned(data_probes.iter().map(|p| p.usable_bytes), io_align);
    let iparams = intent_params_with_epoch(array_guid.uuid16(), region_size, parity_cover, 0);
    let region_count = iparams.region_count();

    let mut parity_probes: Vec<ZeroTouchProbe> = Vec::with_capacity(parity.len());
    for (j, (path, rep)) in parity.iter().zip(parity_reports.iter()).enumerate() {
        let mut probed = probe_zero_touch_disk(
            path,
            &locks[data.len() + j],
            rep.dev_len,
            rep.logical_bs,
            rep.is_block_device,
            probe_mode,
        )
        .with_context(|| format!("inspect parity disk p{j} ({})", path.display()))?;
        // Parity payload is overwritten by parity sync; never bind parity by a stale FS signature.
        probed.identity.fs_sig = None;
        if probed.usable_bytes < parity_cover {
            bail!(
                "parity disk p{j} ({}) is too small: {} usable bytes < required \
                 {parity_cover} bytes",
                path.display(),
                probed.usable_bytes
            );
        }
        parity_probes.push(probed);
    }

    let mut members: Vec<MemberMeta> = Vec::with_capacity(data.len() + parity.len());
    let mut report_disks: Vec<FormatDiskReport> = Vec::with_capacity(data.len() + parity.len());

    for (i, (path, probed)) in data.iter().zip(data_probes).enumerate() {
        let guid = generate_guid()?;
        let mname = format!("d{i}");
        report_disks.push(FormatDiskReport {
            name: mname.clone(),
            guid,
            path: path.clone(),
            role: MemberRole::Data,
            usable_bytes: probed.usable_bytes,
            meta_bytes: 0,
        });
        members.push(MemberMeta {
            guid,
            name: mname,
            role: MemberRole::Data,
            state: MemberState::Ok,
            usable_bytes: probed.usable_bytes,
            io_offset: probed.io_offset,
            slot: None,
            parity_epoch: 0,
            tail_geom: None,
            identity: Some(probed.identity),
        });
    }
    for (j, (path, probed)) in parity.iter().zip(parity_probes).enumerate() {
        let guid = generate_guid()?;
        let mname = format!("p{j}");
        report_disks.push(FormatDiskReport {
            name: mname.clone(),
            guid,
            path: path.clone(),
            role: MemberRole::Parity,
            usable_bytes: probed.usable_bytes,
            meta_bytes: 0,
        });
        members.push(MemberMeta {
            guid,
            name: mname,
            role: MemberRole::Parity,
            state: MemberState::Ok,
            usable_bytes: probed.usable_bytes,
            io_offset: probed.io_offset,
            slot: None,
            parity_epoch: 0,
            tail_geom: None,
            identity: Some(probed.identity),
        });
    }

    let meta = ArrayMeta {
        format_version: ARRAY_META_FORMAT_VERSION,
        metadata_mode: MetadataMode::External,
        parity_scheme: ParityScheme::Native,
        array_guid,
        array_name: name.to_string(),
        granule_size,
        region_size,
        members,
        replacements: Vec::new(),
        lineage: Vec::new(),
    };
    meta.validate()
        .map_err(|e| anyhow::anyhow!("generated External config invalid (bug): {e}"))?;

    let all_mirrors = build_mirror_list(
        array_guid,
        &opts.config_mirrors,
        opts.config_mirror_on_data.as_deref(),
    );
    let host_store = store_for_pool(opts.host_config_dir.as_deref(), array_guid, &all_mirrors)?;
    if !all_mirrors.is_empty() {
        write_mirrors_conf(host_store.pool_dir(), host_store.secondary_mirrors())?;
    }
    if let Some(ref custom_meta_dir) = opts.meta_dir {
        write_meta_dir_link(host_store.pool_dir(), custom_meta_dir)?;
    }

    if !opts.clean_flag_only {
        let meta_dir = resolve_external_meta_dir(host_store.pool_dir(), opts.meta_dir.as_deref())?;
        let req_intent_len = iparams.device_len_required();
        for j in 0..parity.len() {
            let intent_path = external_intent_path(&meta_dir, j);
            ensure_external_intent_file(&intent_path, req_intent_len)?;
            let idev = FileDev::open(&intent_path, true)
                .with_context(|| format!("open external intent file {}", intent_path.display()))?;
            smol::block_on(format_parity_intent(idev, &iparams)).with_context(|| {
                format!("format external intent file {}", intent_path.display())
            })?;
        }
    }

    let mirror = smol::block_on(
        ConfigMirror::<WindowedDev<FileDev>, PosixHostConfigStore>::format_with_host(
            Vec::new(),
            host_store,
            meta,
        ),
    )
    .map_err(|e| anyhow::anyhow!("write External host config: {e}"))?;
    let config_redundancy_warning = mirror.host().check_external_redundancy();

    drop(locks);

    Ok(FormatReport {
        array_guid,
        metadata_mode: MetadataMode::External,
        disks: report_disks,
        parity_cover,
        regions_to_sync: region_count,
        config_redundancy_warning,
    })
}

// ---- Shared low-level helpers (reused by pool_admin & cli_daemon) ----------

/// Result of read-only zero-touch inspection of an [`MetadataMode::External`]
/// disk.
#[derive(Debug, Clone)]
pub(crate) struct ZeroTouchProbe {
    pub(crate) usable_bytes: u64,
    pub(crate) io_offset: u64,
    pub(crate) identity: DataDiskIdentity,
}

/// Build the deduplicated secondary mirror target list from `--config-backup`
/// plus optional `--config-mirror-on-data` (mapping an existing directory to
/// `<dir>/.ferraid-<pool_guid>.config.json`).
pub(crate) fn build_mirror_list(
    array_guid: Guid,
    config_mirrors: &[PathBuf],
    mirror_on_data: Option<&Path>,
) -> Vec<PathBuf> {
    let mut out: Vec<PathBuf> = Vec::new();
    for m in config_mirrors {
        if !out.contains(m) {
            out.push(m.clone());
        }
    }
    if let Some(target) = mirror_on_data {
        let resolved = resolve_mirror_on_data_path(target, array_guid);
        if !out.contains(&resolved) {
            out.push(resolved);
        }
    }
    out
}

/// Resolve `--config-mirror-on-data <path>`: if `<path>` is an explicit `.json`
/// file, use it as-is; otherwise place `.ferraid-<pool_guid>.config.json` inside
/// that mounted directory.
pub(crate) fn resolve_mirror_on_data_path(target: &Path, array_guid: Guid) -> PathBuf {
    let is_json = target
        .extension()
        .is_some_and(|e| e.eq_ignore_ascii_case("json"));
    if is_json {
        target.to_path_buf()
    } else {
        target.join(format!(".ferraid-{}.config.json", array_guid.to_hex()))
    }
}

/// Best-effort `udevadm settle --timeout=5` after releasing member `flock`s
/// following GPT partitioning / `BLKRRPART`, so kernel partition nodes and
/// `/dev/disk/by-partuuid/*` / `by-parttypeuuid/*` symlinks settle cleanly.
pub(crate) fn best_effort_udevadm_settle() {
    match std::process::Command::new("udevadm")
        .args(["settle", "--timeout=5"])
        .status()
    {
        Ok(st) if st.success() => {}
        Ok(st) => {
            log::debug!("udevadm settle exited with {st}; continuing");
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            log::debug!("udevadm not found; skipping udev settle");
        }
        Err(e) => {
            log::debug!("udevadm settle failed ({e}); continuing");
        }
    }
}

fn flock_exclusive_fd(file: &File, path: &Path) -> Result<()> {
    if let Err(err) =
        ferraid_core::file_dev::flock_exclusive_nonblocking_udev_tolerant(file.as_raw_fd())
    {
        if err.kind() == std::io::ErrorKind::WouldBlock {
            bail!(
                "device {} is locked by another running ferraid process",
                path.display()
            );
        }
        return Err(err).with_context(|| format!("flock(LOCK_EX | LOCK_NB) {}", path.display()));
    }
    Ok(())
}

/// Open `path` read-write and acquire a non-blocking exclusive `flock` (plus
/// kernel `O_EXCL` when `path` is a Linux block device so mounts/md/dm cannot
/// race formatting).
pub(crate) fn open_locked_rw(path: &Path) -> Result<File> {
    let is_block = std::fs::metadata(path)
        .map(|m| m.file_type().is_block_device())
        .unwrap_or(false);
    let mut opts = OpenOptions::new();
    opts.read(true).write(true);
    if is_block {
        opts.custom_flags(libc::O_EXCL);
    }
    let file = opts.open(path).map_err(|e| {
        if is_block && e.raw_os_error() == Some(libc::EBUSY) {
            anyhow::anyhow!(
                "block device {} is exclusively held by the kernel (O_EXCL EBUSY)",
                path.display()
            )
        } else {
            anyhow::Error::from(e).context(format!("open {} read-write", path.display()))
        }
    })?;
    flock_exclusive_fd(&file, path)?;
    Ok(file)
}

/// Open `path` strictly read-only and acquire a non-blocking exclusive `flock`
/// (BSD `flock(LOCK_EX)` works on `O_RDONLY` fds on Linux without granting
/// write access).
pub(crate) fn open_locked_ro(path: &Path) -> Result<File> {
    let file = OpenOptions::new()
        .read(true)
        .open(path)
        .with_context(|| format!("open {} read-only", path.display()))?;
    flock_exclusive_fd(&file, path)?;
    Ok(file)
}

/// True if `path` is a Linux kernel block partition node (has
/// `/sys/dev/block/<maj>:<min>/partition`).
pub(crate) fn is_block_partition(path: &Path) -> bool {
    let Ok(md) = std::fs::metadata(path) else {
        return false;
    };
    if !md.file_type().is_block_device() {
        return false;
    }
    let rdev = md.rdev();
    let maj = libc::major(rdev);
    let min = libc::minor(rdev);
    PathBuf::from(format!("/sys/dev/block/{maj}:{min}/partition")).exists()
}

/// Read a UEFI GPT table using `logical_bs`, with a 4096 B fallback for
/// regular `.img` files whose `backing_geometry` defaults to 512 B.
pub(crate) fn try_read_gpt_any_lbs(
    file: &File,
    dev_len: u64,
    logical_bs: u64,
    is_block: bool,
) -> Option<GptTable> {
    if let Ok(Some(g)) = read_gpt(file, dev_len, logical_bs) {
        return Some(g);
    }
    if !is_block
        && logical_bs == 512
        && let Ok(Some(g)) = read_gpt(file, dev_len, 4096)
    {
        return Some(g);
    }
    None
}

/// Collect sorted, deduplicated `/dev/disk/by-id/*` basenames resolving to
/// `path`'s `(major, minor)` (empty for non-block devices).
pub(crate) fn collect_hw_ids(path: &Path) -> Vec<String> {
    let Ok(md) = std::fs::metadata(path) else {
        return Vec::new();
    };
    if !md.file_type().is_block_device() {
        return Vec::new();
    }
    let target_rdev = md.rdev();
    let Ok(entries) = std::fs::read_dir(crate::storage::discovery::DEFAULT_SCAN_DIR) else {
        return Vec::new();
    };
    let mut ids = Vec::new();
    for entry in entries.flatten() {
        if let Ok(canon) = std::fs::canonicalize(entry.path())
            && let Ok(m) = std::fs::metadata(&canon)
            && m.file_type().is_block_device()
            && m.rdev() == target_rdev
        {
            ids.push(entry.file_name().to_string_lossy().into_owned());
        }
    }
    ids.sort();
    ids.dedup();
    ids
}

/// Look up `(part_uuid, gpt_disk_guid)` for a kernel block partition node by
/// reading its parent disk's GPT via sysfs.
pub(crate) fn lookup_kernel_partition_guids(path: &Path) -> Option<(String, String)> {
    let md = std::fs::metadata(path).ok()?;
    if !md.file_type().is_block_device() {
        return None;
    }
    let rdev = md.rdev();
    let maj = libc::major(rdev);
    let min = libc::minor(rdev);
    let part_num: u32 = std::fs::read_to_string(format!("/sys/dev/block/{maj}:{min}/partition"))
        .ok()?
        .trim()
        .parse()
        .ok()?;
    let real_sys = std::fs::canonicalize(format!("/sys/dev/block/{maj}:{min}")).ok()?;
    let parent_dev = std::fs::read_to_string(real_sys.parent()?.join("dev")).ok()?;
    let (pmaj, pmin) = parent_dev.trim().split_once(':')?;
    let uevent = std::fs::read_to_string(format!("/sys/dev/block/{pmaj}:{pmin}/uevent")).ok()?;
    let devname = uevent
        .lines()
        .find_map(|l| l.strip_prefix("DEVNAME="))?
        .trim();
    let parent_file = File::open(PathBuf::from("/dev").join(devname)).ok()?;
    let pgeo = backing_geometry(&parent_file).ok()?;
    let plbs = 1u64 << pgeo.logical_bs_shift;
    let gpt = read_gpt(&parent_file, pgeo.size_bytes, plbs).ok()??;
    let part = gpt.partition(part_num)?;
    Some((part.part_uuid_str(), gpt.disk_guid_str()))
}

/// Strictly read-only filesystem superblock probe at `[base, base + len)`
/// inside `file` (handles XFS, ext2/3/4, btrfs, LUKS, ZFS inside a GPT
/// Partition 1 slice on a whole disk or regular `.img` file).
pub(crate) fn probe_fs_signature_at_offset(
    file: &File,
    base: u64,
    len: u64,
    logical_bs: u64,
) -> Result<Option<FsSignature>> {
    if base == 0 {
        return probe_fs_signature(file, len, logical_bs);
    }
    let read_rel = |rel: u64, dst: &mut [u8]| -> Result<bool> {
        let Some(end) = rel.checked_add(dst.len() as u64) else {
            return Ok(false);
        };
        if end > len {
            return Ok(false);
        }
        let Some(abs) = base.checked_add(rel) else {
            return Ok(false);
        };
        file.read_exact_at(dst, abs)
            .with_context(|| format!("read signature probe @ {abs}"))?;
        Ok(true)
    };

    // XFS @ +0 ("XFSB", sb_uuid @ 32..48)
    let mut xfs = [0u8; 48];
    if read_rel(0, &mut xfs)? && &xfs[0..4] == b"XFSB" {
        let uuid: [u8; 16] = xfs[32..48].try_into().unwrap();
        return Ok(Some(FsSignature {
            kind: FsKind::Xfs,
            uuid: format_uuid_be(&uuid),
        }));
    }
    // ext2/3/4 @ +1024 (s_magic @ +56 = 0xEF53 LE, s_uuid @ +104..+120)
    let mut ext = [0u8; 120];
    if read_rel(1024, &mut ext)? && u16::from_le_bytes([ext[56], ext[57]]) == 0xEF53 {
        let uuid: [u8; 16] = ext[104..120].try_into().unwrap();
        return Ok(Some(FsSignature {
            kind: FsKind::Ext4,
            uuid: format_uuid_be(&uuid),
        }));
    }
    // btrfs @ +65536 (fsid @ +32..+48, magic @ +64..+72 = "_BHRfS_M")
    let mut btrfs = [0u8; 72];
    if read_rel(65536, &mut btrfs)? && &btrfs[64..72] == b"_BHRfS_M" {
        let fsid: [u8; 16] = btrfs[32..48].try_into().unwrap();
        return Ok(Some(FsSignature {
            kind: FsKind::Btrfs,
            uuid: format_uuid_be(&fsid),
        }));
    }
    // LUKS @ +0 ("LUKS\xba\xbe", ASCII uuid @ 168..208)
    let mut luks = [0u8; 6];
    if read_rel(0, &mut luks)? && &luks == b"LUKS\xba\xbe" {
        let mut uuid_buf = [0u8; 40];
        let uuid = if read_rel(168, &mut uuid_buf)? {
            let nul = uuid_buf.iter().position(|&b| b == 0).unwrap_or(40);
            std::str::from_utf8(&uuid_buf[..nul])
                .ok()
                .map(|s| s.trim().to_ascii_lowercase())
                .unwrap_or_default()
        } else {
            String::new()
        };
        return Ok(Some(FsSignature {
            kind: FsKind::Luks,
            uuid,
        }));
    }
    // ZFS uberblock region @ [128 KiB .. 256 KiB)
    const UBERBLOCK_BASE: u64 = 128 << 10;
    const UBERBLOCK_REGION_LEN: usize = 128 << 10;
    const ZFS_UBERBLOCK_MAGIC: u64 = 0x00BA_B10C;
    if len >= UBERBLOCK_BASE + 32 {
        let read_len = (len - UBERBLOCK_BASE).min(UBERBLOCK_REGION_LEN as u64) as usize;
        let mut buf = vec![0u8; read_len];
        if read_rel(UBERBLOCK_BASE, &mut buf)? {
            let mut best: Option<(u64, u64)> = None;
            let mut off = 0usize;
            while off + 32 <= buf.len() {
                let m_le = u64::from_le_bytes(buf[off..off + 8].try_into().unwrap());
                let m_be = u64::from_be_bytes(buf[off..off + 8].try_into().unwrap());
                let parsed = if m_le == ZFS_UBERBLOCK_MAGIC {
                    Some((
                        u64::from_le_bytes(buf[off + 16..off + 24].try_into().unwrap()),
                        u64::from_le_bytes(buf[off + 24..off + 32].try_into().unwrap()),
                    ))
                } else if m_be == ZFS_UBERBLOCK_MAGIC {
                    Some((
                        u64::from_be_bytes(buf[off + 16..off + 24].try_into().unwrap()),
                        u64::from_be_bytes(buf[off + 24..off + 32].try_into().unwrap()),
                    ))
                } else {
                    None
                };
                if let Some((txg, guid_sum)) = parsed
                    && best.is_none_or(|(best_txg, _)| txg >= best_txg)
                {
                    best = Some((txg, guid_sum));
                }
                off += 1024;
            }
            if let Some((_, guid_sum)) = best {
                return Ok(Some(FsSignature {
                    kind: FsKind::Zfs,
                    uuid: if guid_sum != 0 {
                        format!("{guid_sum:016x}")
                    } else {
                        String::new()
                    },
                }));
            }
        }
    }

    Ok(None)
}

/// Strictly read-only inspection of a zero-touch disk (`Adopt` or `Raw`),
/// matching `discovery.rs`'s `External` Partition 1 and whole-disk assembly
/// conventions.
pub(crate) fn probe_zero_touch_disk(
    path: &Path,
    file: &File,
    dev_len: u64,
    logical_bs: u64,
    is_block: bool,
    mode: DataInitMode,
) -> Result<ZeroTouchProbe> {
    let canon = std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());

    if mode == DataInitMode::Raw {
        let usable_bytes = align_down(dev_len, BLOCK_ALIGN as u64);
        ensure!(
            usable_bytes > 0,
            "raw disk {} ({dev_len} B) is smaller than {BLOCK_ALIGN} B",
            path.display()
        );
        let hw_ids = collect_hw_ids(&canon);
        let file_hint = if !is_block && hw_ids.is_empty() {
            Some(canon.display().to_string())
        } else {
            None
        };
        return Ok(ZeroTouchProbe {
            usable_bytes,
            io_offset: 0,
            identity: DataDiskIdentity {
                dev_len_bytes: dev_len,
                part_uuid: None,
                gpt_disk_guid: None,
                hw_ids,
                fs_sig: None,
                file_hint,
            },
        });
    }

    // 1. Kernel partition node: read parent GPT for PARTUUID/DiskGUID + fs_sig + hw_ids.
    if is_block && is_block_partition(&canon) {
        let usable_bytes = align_down(dev_len, BLOCK_ALIGN as u64);
        ensure!(
            usable_bytes > 0,
            "partition {} ({dev_len} B) is smaller than {BLOCK_ALIGN} B",
            path.display()
        );
        let (part_uuid, gpt_disk_guid) = match lookup_kernel_partition_guids(&canon) {
            Some((pu, dg)) => (Some(pu), Some(dg)),
            None => (None, None),
        };
        let hw_ids = collect_hw_ids(&canon);
        let fs_sig = probe_fs_signature(file, dev_len, logical_bs)?;
        return Ok(ZeroTouchProbe {
            usable_bytes,
            io_offset: 0,
            identity: DataDiskIdentity {
                dev_len_bytes: dev_len,
                part_uuid,
                gpt_disk_guid,
                hw_ids,
                fs_sig,
                file_hint: None,
            },
        });
    }

    // 2. Whole disk or regular `.img` file carrying a valid GPT with Partition 1:
    //    bind to Partition 1 (`io_offset = 0`, `dev_len_bytes = p1_len`,
    //    `usable_bytes = align_down(p1_len, BLOCK_ALIGN)`).
    if let Some(gpt) = try_read_gpt_any_lbs(file, dev_len, logical_bs, is_block)
        && let Some(p1) = gpt.partition(1)
    {
        let tl = gpt.logical_bs;
        let p1_start = p1.start_bytes(tl);
        let p1_len = p1.len_bytes(tl);
        ensure!(
            p1_start.saturating_add(p1_len) <= dev_len,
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
        let fs_sig = probe_fs_signature_at_offset(file, p1_start, p1_len, tl)?;
        return Ok(ZeroTouchProbe {
            usable_bytes,
            io_offset: 0,
            identity: DataDiskIdentity {
                dev_len_bytes: p1_len,
                part_uuid: Some(p1.part_uuid_str()),
                gpt_disk_guid: Some(gpt.disk_guid_str()),
                hw_ids: Vec::new(),
                fs_sig,
                file_hint: None,
            },
        });
    }

    // 3. Whole disk or regular file without GPT (e.g. MBR or raw XFS/ext4/blank).
    let usable_bytes = align_down(dev_len, BLOCK_ALIGN as u64);
    ensure!(
        usable_bytes > 0,
        "adopted disk {} ({dev_len} B) is smaller than {BLOCK_ALIGN} B",
        path.display()
    );
    let hw_ids = collect_hw_ids(&canon);
    let fs_sig = probe_fs_signature(file, dev_len, logical_bs)?;
    let file_hint = if !is_block && hw_ids.is_empty() {
        Some(canon.display().to_string())
    } else {
        None
    };
    Ok(ZeroTouchProbe {
        usable_bytes,
        io_offset: 0,
        identity: DataDiskIdentity {
            dev_len_bytes: dev_len,
            part_uuid: None,
            gpt_disk_guid: None,
            hw_ids,
            fs_sig,
            file_hint,
        },
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::storage::gpt::{GptPartitionSpec, LINUX_FILESYSTEM_TYPE_GUID_BYTES};
    use crate::storage::host_config;
    use crate::storage::member_format::{geometry_from_anchor, open_parity_intent};
    use ferraid_core::config_store::ConfigMirror;
    use ferraid_core::meta_region::probe_anchor;
    use std::path::Path;
    use std::sync::atomic::{AtomicU64, Ordering};

    struct TmpDir {
        path: PathBuf,
    }

    impl TmpDir {
        fn new(tag: &str) -> Self {
            static N: AtomicU64 = AtomicU64::new(0);
            let id = N.fetch_add(1, Ordering::Relaxed);
            let mut path = std::env::temp_dir();
            path.push(format!(
                "ferraid_create_{}_{}_{tag}",
                std::process::id(),
                id
            ));
            std::fs::create_dir_all(&path).unwrap();
            Self { path }
        }

        fn join(&self, name: &str) -> PathBuf {
            self.path.join(name)
        }
    }

    impl Drop for TmpDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.path);
        }
    }

    fn make_disk(path: &Path, len: u64) {
        let f = std::fs::File::create(path).unwrap();
        f.set_len(len).unwrap();
    }

    fn file_digest(path: &Path) -> [u64; 4] {
        let bytes = std::fs::read(path).unwrap();
        let mut h = [
            0x6a09_e667_f3bc_c908u64,
            0xbb67_ae85_84ca_a73bu64,
            0x3c6e_f372_fe94_f82bu64,
            0xa54f_f53a_5f1d_36f1u64,
        ];
        for (i, chunk) in bytes.chunks(8).enumerate() {
            let mut v = 0u64;
            for (k, &b) in chunk.iter().enumerate() {
                v |= u64::from(b) << (k * 8);
            }
            let lane = i & 3;
            h[lane] = h[lane]
                .wrapping_mul(0x9e37_79b9_7f4a_7c15)
                .wrapping_add(v ^ (i as u64));
            h[lane] = h[lane].rotate_left(27);
        }
        h[0] ^= bytes.len() as u64;
        h
    }

    // 20 MiB equal-sized disks: P1 = 2 MiB on both data & parity, P2 = 16 MiB on every member.
    const DISK_LEN: u64 = 20 << 20;
    const GRANULE: u64 = 4096;
    const REGION: u64 = 64 << 10;

    fn setup(dir: &TmpDir) -> (Vec<PathBuf>, Vec<PathBuf>, CreateOptions) {
        let d0 = dir.join("data0.img");
        let d1 = dir.join("data1.img");
        let p0 = dir.join("parity0.img");
        for p in [&d0, &d1, &p0] {
            make_disk(p, DISK_LEN);
        }
        let opts = CreateOptions {
            host_config_dir: Some(dir.join("pools")),
            ..Default::default()
        };
        (vec![d0, d1], vec![p0], opts)
    }

    #[test]
    fn gpt_symmetric_create_and_reopen_via_all_member_anchors() {
        let dir = TmpDir::new("gpt_ok");
        let (data, parity, opts) = setup(&dir);
        let pools_dir = opts.host_config_dir.clone().unwrap();

        let rep = format_pool_with_options("tank", &data, &parity, GRANULE, REGION, &opts).unwrap();
        assert_eq!(rep.metadata_mode, MetadataMode::Gpt);
        assert_eq!(rep.config_redundancy_warning, None);
        assert_eq!(rep.disks.len(), 3);
        assert_eq!(rep.disks[0].meta_bytes, MEMBER_META_TAIL_BYTES);
        assert_eq!(rep.disks[1].meta_bytes, MEMBER_META_TAIL_BYTES);
        assert_eq!(rep.disks[2].meta_bytes, MEMBER_META_TAIL_BYTES);
        assert_eq!(
            rep.disks[0].usable_bytes, rep.disks[2].usable_bytes,
            "equal-sized symmetric GPT data & parity P1 must match to the byte"
        );
        assert_eq!(rep.disks[0].usable_bytes, 2 << 20);
        assert_eq!(rep.parity_cover, 2 << 20);
        assert_eq!(rep.regions_to_sync, (2 << 20) / REGION);

        // Every member (data AND parity) has GPT P1 + 16 MiB P2 with a valid v2 anchor
        // and ConfigMirror copy at seqno 1!
        let mut mirror_disks = Vec::new();
        for (i, path) in data.iter().chain(parity.iter()).enumerate() {
            let f = File::open(path).unwrap();
            let gpt = read_gpt(&f, DISK_LEN, 512).unwrap().expect("member GPT");
            assert_eq!(gpt.partitions.len(), 2);
            let p1 = gpt.partition(1).unwrap();
            assert_eq!(p1.len_bytes(512), rep.disks[i].usable_bytes);
            let expected_type = if i < 2 {
                LINUX_FILESYSTEM_TYPE_GUID_BYTES
            } else {
                FERRAID_PARITY_TYPE_GUID_BYTES
            };
            assert_eq!(p1.type_guid, expected_type);

            let p2 = gpt
                .find_by_type(&FERRAID_META_TYPE_GUID_BYTES)
                .into_iter()
                .next()
                .expect("P2 present on every member");
            assert_eq!(p2.len_bytes(512), MEMBER_META_TAIL_BYTES);
            let fdev = FileDev::open(path, false).unwrap();
            let p2_win = WindowedDev::new(fdev, p2.start_bytes(512), p2.len_bytes(512)).unwrap();
            let anchor = smol::block_on(probe_anchor(&p2_win))
                .unwrap()
                .expect("v2 anchor present on every member");
            assert!(anchor.is_dedicated_partition());
            assert_eq!(anchor.array_guid, rep.array_guid);
            assert_eq!(anchor.disk_guid, rep.disks[i].guid);
            assert_eq!(anchor.role, rep.disks[i].role);
            let geom = geometry_from_anchor(p2.len_bytes(512), &anchor).unwrap();
            mirror_disks.push((p2_win, geom));
        }

        // Assemble strictly from the two DATA disks alone (simulating lost parity + wiped host dir!).
        let data_only_mirrors = mirror_disks.drain(..2).collect();
        let (mirror, report) =
            smol::block_on(ConfigMirror::assemble(data_only_mirrors, None)).unwrap();
        assert_eq!(report.adopted_seqno, 1);
        assert!(!report.torn_adopted);
        let meta = mirror.current();
        assert_eq!(meta.format_version, ARRAY_META_FORMAT_VERSION);
        assert_eq!(meta.metadata_mode, MetadataMode::Gpt);
        assert_eq!(meta.members.len(), 3);
        assert!(meta.members.iter().all(|m| m.tail_geom.is_some()));

        // Verify parity Partition 2 carries ALL-DIRTY epoch-0 intent log.
        let (p0_p2, p0_geom) = mirror_disks.pop().unwrap();
        let intent_win = p0_geom.intent_window(p0_p2).unwrap();
        let intent = smol::block_on(open_parity_intent(
            intent_win,
            rep.array_guid.uuid16(),
            None,
        ))
        .unwrap()
        .expect("valid parity intent log");
        assert_eq!(intent.params().parity_epoch(), 0);
        assert!(!intent.was_clean_shutdown());
        assert_eq!(intent.dirty_regions().len() as u64, rep.regions_to_sync);

        // Host config.json exists and verifies.
        let cfg_path = pools_dir.join(rep.array_guid.to_hex()).join("config.json");
        let env = host_config::read_verified_config_file(&cfg_path).expect("valid host config");
        assert_eq!(env.seqno, 1);
        assert_eq!(env.meta.metadata_mode, MetadataMode::Gpt);

        // Boots cleanly through coordinator!
        let mut devs = data;
        devs.extend(parity);
        let boot = crate::datapath::coordinator::spawn_with_options(
            devs,
            crate::datapath::coordinator::StartOptions {
                host_config_dir: Some(pools_dir),
                ..Default::default()
            },
        )
        .unwrap();
        let outcome = boot.waiter.wait().unwrap();
        assert!(!outcome.was_clean);
        assert_eq!(outcome.recovered_regions, rep.regions_to_sync);
        boot.handle.settle().unwrap();
        boot.handle.shutdown();
        boot.join.join().unwrap().unwrap();
    }

    #[test]
    fn gpt_keep_existing_data_appends_p2_preserving_p1_and_payload_verbatim() {
        let dir = TmpDir::new("gpt_adopt");
        let pools_dir = dir.join("pools");
        let d0 = dir.join("d0.img");
        let p0 = dir.join("p0.img");
        // d0 = 24 MiB with existing 4 MiB Partition 1 + XFS magic + 18 MiB free tail space.
        let d0_len = 24u64 << 20;
        let p0_len = 24u64 << 20;
        make_disk(&d0, d0_len);
        make_disk(&p0, p0_len);

        let xfs_uuid: [u8; 16] = [
            0x10, 0x20, 0x30, 0x40, 0x50, 0x60, 0x47, 0x80, 0x90, 0xa0, 0xb0, 0xc0, 0xd0, 0xe0,
            0xf0, 0x01,
        ];
        let orig_disk_guid = generate_gpt_uuid().unwrap();
        let orig_p1_uuid = generate_gpt_uuid().unwrap();
        let p1_first_lba = (1u64 << 20) / 512;
        let p1_last_lba = ((5u64 << 20) / 512) - 1;
        let p1_start = p1_first_lba * 512;
        let p1_len = (p1_last_lba - p1_first_lba + 1) * 512;
        {
            let f = OpenOptions::new().read(true).write(true).open(&d0).unwrap();
            let spec = GptPartitionSpec {
                part_num: 1,
                type_guid: LINUX_FILESYSTEM_TYPE_GUID_BYTES,
                part_uuid: orig_p1_uuid,
                first_lba: p1_first_lba,
                last_lba: p1_last_lba,
                attributes: 0x0000_0000_0000_0001,
                name: "existing-xfs".to_string(),
            };
            write_gpt_layout(&f, d0_len, 512, orig_disk_guid, &[spec]).unwrap();
            f.write_all_at(b"XFSB", p1_start).unwrap();
            f.write_all_at(&xfs_uuid, p1_start + 32).unwrap();
            f.write_all_at(b"USERDATA-VERBATIM", p1_start + 4096)
                .unwrap();
            f.sync_data().unwrap();
        }
        let mut p1_bytes_before = vec![0u8; p1_len as usize];
        File::open(&d0)
            .unwrap()
            .read_exact_at(&mut p1_bytes_before, p1_start)
            .unwrap();

        // Undersized parity (20 MiB -> P1 = 2 MiB < d0 P1 = 4 MiB) MUST fail BEFORE modifying d0!
        let small_p0 = dir.join("small_p0.img");
        make_disk(&small_p0, 20 << 20);
        let d0_digest_before = file_digest(&d0);
        let err = format_pool_with_options(
            "adopted",
            std::slice::from_ref(&d0),
            std::slice::from_ref(&small_p0),
            GRANULE,
            REGION,
            &CreateOptions {
                metadata_mode: MetadataMode::Gpt,
                data_init: DataInitMode::Adopt,
                host_config_dir: Some(pools_dir.clone()),
                ..Default::default()
            },
        )
        .unwrap_err();
        assert!(format!("{err:#}").contains("too small"), "got: {err:#}");
        assert_eq!(
            file_digest(&d0),
            d0_digest_before,
            "undersized parity refusal must leave d0 untouched"
        );

        // Properly sized parity (24 MiB -> P1 = 6 MiB >= 4 MiB) succeeds!
        let rep = format_pool_with_options(
            "adopted",
            std::slice::from_ref(&d0),
            std::slice::from_ref(&p0),
            GRANULE,
            REGION,
            &CreateOptions {
                metadata_mode: MetadataMode::Gpt,
                data_init: DataInitMode::Adopt,
                host_config_dir: Some(pools_dir.clone()),
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(rep.disks[0].usable_bytes, p1_len);
        assert_eq!(rep.disks[0].meta_bytes, MEMBER_META_TAIL_BYTES);

        // Verify DiskGUID, Partition 1 entry, and Partition 1 payload bytes are bit-for-bit preserved!
        let df = File::open(&d0).unwrap();
        let dgpt = read_gpt(&df, d0_len, 512).unwrap().unwrap();
        assert_eq!(dgpt.disk_guid, orig_disk_guid);
        assert_eq!(dgpt.partitions.len(), 2);
        let p1 = dgpt.partition(1).unwrap();
        assert_eq!(p1.part_uuid, orig_p1_uuid);
        assert_eq!(p1.first_lba, p1_first_lba);
        assert_eq!(p1.last_lba, p1_last_lba);
        assert_eq!(p1.attributes, 0x0000_0000_0000_0001);
        assert_eq!(p1.name, "existing-xfs");
        let mut p1_bytes_after = vec![0u8; p1_len as usize];
        df.read_exact_at(&mut p1_bytes_after, p1_start).unwrap();
        assert_eq!(p1_bytes_before, p1_bytes_after);

        // Verify XFS UUID recorded in host config.
        let cfg_path = pools_dir.join(rep.array_guid.to_hex()).join("config.json");
        let env = host_config::read_verified_config_file(&cfg_path).unwrap();
        assert_eq!(
            env.meta.members[0].identity.as_ref().unwrap().fs_sig,
            Some(FsSignature {
                kind: FsKind::Xfs,
                uuid: "10203040-5060-4780-90a0-b0c0d0e0f001".into(),
            })
        );
    }

    #[test]
    fn gpt_keep_existing_data_refuses_mbr_or_raw_disk_advising_external() {
        let dir = TmpDir::new("gpt_adopt_mbr");
        let d0 = dir.join("mbr_d0.img");
        let p0 = dir.join("p0.img");
        make_disk(&d0, DISK_LEN);
        make_disk(&p0, DISK_LEN);
        {
            let f = OpenOptions::new().write(true).open(&d0).unwrap();
            f.write_all_at(&[0x55, 0xAA], 510).unwrap();
            f.sync_data().unwrap();
        }
        let err = format_pool_with_options(
            "mbr",
            &[d0],
            &[p0],
            GRANULE,
            REGION,
            &CreateOptions {
                metadata_mode: MetadataMode::Gpt,
                data_init: DataInitMode::Adopt,
                host_config_dir: Some(dir.join("pools")),
                ..Default::default()
            },
        )
        .unwrap_err();
        let msg = format!("{err:#}");
        assert!(msg.contains("--mode external"), "got: {msg}");
    }

    #[test]
    fn gpt_supports_external_intent_log_dir_and_clean_flag_only() {
        let dir = TmpDir::new("gpt_ext_intent");
        let (data, parity, mut opts) = setup(&dir);
        let intent_dir = dir.join("nvme_intents");
        opts.meta_dir = Some(intent_dir.clone());

        let rep =
            format_pool_with_options("extint", &data, &parity, GRANULE, REGION, &opts).unwrap();
        let ipath = external_intent_path(&intent_dir, 0);
        assert!(ipath.is_file(), "external intent file must be created");
        let idev = FileDev::open(&ipath, false).unwrap();
        let intent = smol::block_on(open_parity_intent(idev, rep.array_guid.uuid16(), None))
            .unwrap()
            .expect("valid external intent log");
        assert_eq!(intent.dirty_regions().len() as u64, rep.regions_to_sync);

        // clean_flag_only skips formatting any intent file.
        let dir2 = TmpDir::new("gpt_clean_flag");
        let (data2, parity2, mut opts2) = setup(&dir2);
        let intent_dir2 = dir2.join("clean_dir");
        opts2.meta_dir = Some(intent_dir2.clone());
        opts2.clean_flag_only = true;
        format_pool_with_options("cflag", &data2, &parity2, GRANULE, REGION, &opts2).unwrap();
        assert!(
            !external_intent_path(&intent_dir2, 0).exists(),
            "clean_flag_only must not format intent_p0.img"
        );
    }

    #[test]
    fn external_mode_zero_touch_on_all_disks_and_single_copy_warning() {
        let dir = TmpDir::new("external_create");
        let pools_dir = dir.join("pools");
        let custom_meta = dir.join("custom_meta");
        let d0 = dir.join("d0.img");
        let p0 = dir.join("p0.img");
        let disk_len = 2u64 << 20;
        make_disk(&d0, disk_len);
        make_disk(&p0, disk_len);
        let d0_before = file_digest(&d0);
        let p0_before = file_digest(&p0);

        // Fresh External without secondary mirrors -> 0 bytes written to d0 & p0, SingleConfigCopy warning!
        let rep = format_pool_with_options(
            "ext1",
            std::slice::from_ref(&d0),
            std::slice::from_ref(&p0),
            GRANULE,
            REGION,
            &CreateOptions {
                metadata_mode: MetadataMode::External,
                data_init: DataInitMode::Fresh,
                host_config_dir: Some(pools_dir.clone()),
                meta_dir: Some(custom_meta.clone()),
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(rep.metadata_mode, MetadataMode::External);
        assert_eq!(
            file_digest(&d0),
            d0_before,
            "External writes 0 bytes to data"
        );
        assert_eq!(
            file_digest(&p0),
            p0_before,
            "External writes 0 bytes to parity"
        );
        assert!(
            rep.config_redundancy_warning
                .as_deref()
                .is_some_and(|w| w.contains("SingleConfigCopy")),
            "expected SingleConfigCopy warning, got {:?}",
            rep.config_redundancy_warning
        );

        let ipath = external_intent_path(&custom_meta, 0);
        assert!(ipath.is_file());
        let idev = FileDev::open(&ipath, false).unwrap();
        let intent = smol::block_on(open_parity_intent(idev, rep.array_guid.uuid16(), None))
            .unwrap()
            .expect("valid external intent log");
        assert_eq!(intent.params().parity_epoch(), 0);
        assert_eq!(intent.dirty_regions().len() as u64, rep.regions_to_sync);

        // With a reachable secondary mirror -> SingleConfigCopy warning clears.
        let mirror_dir = dir.join("backup_mirror");
        std::fs::create_dir_all(&mirror_dir).unwrap();
        let d1 = dir.join("d1.img");
        let p1 = dir.join("p1.img");
        make_disk(&d1, disk_len);
        make_disk(&p1, disk_len);
        let rep2 = format_pool_with_options(
            "ext2",
            std::slice::from_ref(&d1),
            std::slice::from_ref(&p1),
            GRANULE,
            REGION,
            &CreateOptions {
                metadata_mode: MetadataMode::External,
                data_init: DataInitMode::Raw,
                host_config_dir: Some(pools_dir.clone()),
                config_mirrors: vec![mirror_dir.clone()],
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(rep2.config_redundancy_warning, None);
        let mirrored_cfg = mirror_dir
            .join(rep2.array_guid.to_hex())
            .join("config.json");
        assert!(host_config::read_verified_config_file(&mirrored_cfg).is_some());
    }

    #[test]
    fn create_rejects_missing_tiny_duplicate_locked_and_existing_anchor() {
        let dir = TmpDir::new("guards");
        let (data, parity, opts) = setup(&dir);

        // Missing disk
        let mut missing = data.clone();
        missing[0] = dir.join("nope.img");
        assert!(format_pool_with_options("t", &missing, &parity, GRANULE, REGION, &opts).is_err());

        // Tiny data disk (< 18 MiB)
        let tiny = dir.join("tiny.img");
        make_disk(&tiny, 4 << 20);
        assert!(format_pool_with_options("t", &[tiny], &parity, GRANULE, REGION, &opts).is_err());

        // Undersized parity
        let small_p = dir.join("small_p.img");
        make_disk(&small_p, 19 << 20);
        let err =
            format_pool_with_options("t", &data, &[small_p], GRANULE, REGION, &opts).unwrap_err();
        assert!(format!("{err:#}").contains("too small"), "got: {err:#}");

        // Duplicate devices (via symlink)
        let link = dir.join("d0_link.img");
        std::os::unix::fs::symlink(&data[0], &link).unwrap();
        let err = format_pool_with_options(
            "dup",
            &[data[0].clone(), link],
            &parity,
            GRANULE,
            REGION,
            &opts,
        )
        .unwrap_err();
        assert!(
            format!("{err:#}").contains("duplicate device"),
            "got: {err:#}"
        );

        // Flocked device
        {
            let _held = FileDev::open_locked(&data[0]).unwrap();
            let err = format_pool_with_options("lck", &data, &parity, GRANULE, REGION, &opts)
                .unwrap_err();
            assert!(
                format!("{err:#}").contains("locked by another running ferraid process"),
                "got: {err:#}"
            );
        }

        // Reject --raw under --mode gpt
        let err = format_pool_with_options(
            "rawgpt",
            &data,
            &parity,
            GRANULE,
            REGION,
            &CreateOptions {
                data_init: DataInitMode::Raw,
                ..opts.clone()
            },
        )
        .unwrap_err();
        assert!(
            format!("{err:#}").contains("--mode external"),
            "got: {err:#}"
        );

        // Format once, then refuse existing anchor on BOTH data and parity!
        format_pool_with_options("first", &data, &parity, GRANULE, REGION, &opts).unwrap();
        let fresh_d = dir.join("fresh_d.img");
        let fresh_p = dir.join("fresh_p.img");
        make_disk(&fresh_d, DISK_LEN);
        make_disk(&fresh_p, DISK_LEN);

        let err = format_pool_with_options(
            "re-d",
            &[fresh_d.clone(), data[0].clone()],
            std::slice::from_ref(&fresh_p),
            GRANULE,
            REGION,
            &opts,
        )
        .unwrap_err();
        assert!(
            format!("{err:#}").contains("already carries a ferraid member anchor"),
            "got: {err:#}"
        );

        let err = format_pool_with_options(
            "re-p",
            &[fresh_d],
            std::slice::from_ref(&parity[0]),
            GRANULE,
            REGION,
            &opts,
        )
        .unwrap_err();
        assert!(
            format!("{err:#}").contains("already carries a ferraid member anchor"),
            "got: {err:#}"
        );
    }
}
