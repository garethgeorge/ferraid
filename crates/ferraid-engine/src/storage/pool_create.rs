//! `ferraidd create`: offline pool formatting across all three metadata modes:
//!
//! - [`MetadataMode::TailAll`] *(legacy v1, default for backward compatibility)*:
//!   stamps every member disk (data and parity) with a write-once v1 anchor +
//!   mirrored config in its 512 MiB tail reserve and formats each parity disk's
//!   ALL-DIRTY intent log there. Never writes to a data disk's `[0, usable)`
//!   data area.
//! - [`MetadataMode::ParityMeta`] *(native v2)*: writes **0 ferraid bytes** to
//!   data disks (fresh GPT Partition 1, zero-touch `--adopt`, or `--raw`);
//!   partitions each parity disk with explicit GPT Partition 1 (parity payload)
//!   and Partition 2 (v2 anchor + Config A/B + ALL-DIRTY `IntentLog` at
//!   `parity_epoch = 0`, either Variant A 16 MiB tail or Variant B `--head-meta`
//!   at `LBA 40..=2047` / `LBA 6..=255`), and commits `ArrayMeta` v2 across
//!   parity Partition 2 replicas plus [`PosixHostConfigStore`].
//! - [`MetadataMode::OffArray`] *(zero-touch on all disks)*: writes **0 ferraid
//!   bytes** to every data and parity disk, formats off-array `intent_p{j}.img`
//!   ALL-DIRTY at `parity_epoch = 0` under the resolved metadata directory, and
//!   commits `ArrayMeta` v2 to [`PosixHostConfigStore`] (+ optional secondary
//!   mirrors), surfacing `SingleOffArrayCopy` when no reachable secondary mirror
//!   is configured.
//!
//! Every mode enforces Design 01 §5.4 pre-flight safety guards (canonical
//! device deduplication, unconditional mount/holder/flock/`O_EXCL` checks, and
//! read-only foreign signature probing) BEFORE opening any target read-write,
//! and holds exclusive `flock` locks for the full formatting duration.

use std::fs::{File, OpenOptions};
use std::io::Write;
use std::os::unix::fs::{FileExt, FileTypeExt, MetadataExt, OpenOptionsExt};
use std::os::unix::io::AsRawFd;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail, ensure};
use ferraid_core::blockdev::{BLOCK_ALIGN, BlockDev};
use ferraid_core::config_store::ConfigMirror;
use ferraid_core::dev_adapters::WindowedDev;
use ferraid_core::file_dev::FileDev;
use ferraid_core::layout::{ArrayLayout, align_down};
use ferraid_core::meta::{
    ARRAY_META_FORMAT_V1, ARRAY_META_FORMAT_V2, ArrayMeta, DataDiskIdentity, FsKind, FsSignature,
    Guid, MemberMeta, MemberRole, MemberState, MetadataMode, ParityScheme,
};
use ferraid_core::meta_region::{
    FERRAID_META_TYPE_GUID_BYTES, FERRAID_PARITY_TYPE_GUID_BYTES, META_RESERVE_BYTES, MetaGeometry,
    PARITY_META_TAIL_BYTES,
};

use crate::datapath::ublk::passthrough::backing_geometry;
use crate::storage::gpt::{
    self, GptTable, generate_gpt_uuid, plan_fresh_data_gpt, plan_parity_head_gpt,
    plan_parity_tail_gpt, read_gpt, reread_partition_table, write_gpt_layout,
};
use crate::storage::host_config::{
    META_DIR_LINK_FILENAME, PosixHostConfigStore, resolve_offarray_meta_dir, store_for_pool,
    write_mirrors_conf,
};
use crate::storage::member_format::{
    data_geometry, ensure_offarray_intent_file, format_parity_intent, generate_guid,
    intent_params_with_epoch, offarray_intent_path, parity_geometry, parity_meta_geometry,
    write_member_anchor, write_member_anchor_v2,
};
use crate::storage::preflight::{
    PreflightOpts, PreflightReport, TargetRole, check_mounts_and_holders, dedup_canonical_devices,
    format_uuid_be, preflight_check_target, probe_fs_signature,
};

/// How data disks (and `OffArray` parity disks) are initialized during `create`
/// or `add`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DataInitMode {
    /// Blank disk: write a standard 1 MiB-aligned UEFI GPT Partition 1 (or use
    /// the existing kernel partition if a partition node was passed).
    #[default]
    Fresh,
    /// Zero-touch adoption (`--adopt`): open strictly read-only, never
    /// repartition or write ferraid bytes, record existing GPT/FS/HW identity.
    Adopt,
    /// Unpartitioned escape hatch (`--raw`): open strictly read-only, zero GPT
    /// writes, bind raw device span `[0 .. align_down(len, BLOCK_ALIGN))`.
    Raw,
}

/// Full options controlling [`format_pool_with_options`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CreateOptions {
    /// Metadata persistence mode (default [`MetadataMode::TailAll`] for
    /// backward compatibility with existing scripts and tests).
    pub metadata_mode: MetadataMode,
    /// Data-disk (and `OffArray` parity) initialization mode.
    pub data_init: DataInitMode,
    /// Explicit destructive override (`--force`) for foreign or inactive
    /// Ferraid signatures. Never bypasses mount/holder/lock guards.
    pub force: bool,
    /// Place `ParityMeta` Partition 2 in the 1 MiB GPT head alignment gap
    /// (Variant B: `LBA 40..=2047` on 512 B, `LBA 6..=255` on 4Kn) instead of
    /// the default 16 MiB tail Partition 2 (Variant A).
    pub head_meta: bool,
    /// Override base directory for [`PosixHostConfigStore`] (default:
    /// `host_config::host_pools_dir(None)`).
    pub host_config_dir: Option<PathBuf>,
    /// Override metadata directory for `OffArray` `intent_p*.img` /
    /// `clean_state.json` (persisted in `<pool_dir>/meta_dir.link`).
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
            metadata_mode: MetadataMode::TailAll,
            data_init: DataInitMode::Fresh,
            force: false,
            head_meta: false,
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
    /// Bytes reserved on this disk for ferraid metadata (`0` for zero-touch
    /// `ParityMeta` data disks and all `OffArray` disks).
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
    /// Non-fatal `SingleOffArrayCopy` warning for `OffArray` pools with 0
    /// reachable secondary config mirrors.
    pub config_redundancy_warning: Option<String>,
}

/// Backward-compatible v1 (`MetadataMode::TailAll`) pool formatter.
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

/// Format a new pool in `TailAll`, `ParityMeta`, or `OffArray` mode according
/// to `opts`, enforcing full Design 01 §5.4 pre-flight guards BEFORE any
/// write.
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
        off_array: opts.metadata_mode == MetadataMode::OffArray,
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
        MetadataMode::TailAll => format_tail_all(
            name,
            data,
            parity,
            &layout,
            granule_size,
            region_size,
            effective_io_align,
        ),
        MetadataMode::ParityMeta => format_parity_meta(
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
        MetadataMode::OffArray => format_offarray(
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
        "--adopt and --force are mutually exclusive"
    );
    match opts.metadata_mode {
        MetadataMode::TailAll => {
            ensure!(
                opts.data_init != DataInitMode::Adopt,
                "--adopt is not supported with --mode tail-all (tail-all writes a 512 MiB tail \
                 reserve onto data disks); use --mode parity-meta or --mode off-array"
            );
            ensure!(
                opts.data_init != DataInitMode::Raw,
                "--raw is not supported with --mode tail-all; use --mode parity-meta or \
                 --mode off-array"
            );
            ensure!(
                !opts.head_meta,
                "--head-meta is only supported with --mode parity-meta"
            );
            ensure!(
                opts.meta_dir.is_none(),
                "--meta-dir is only supported with --mode off-array"
            );
            ensure!(
                opts.config_mirrors.is_empty() && opts.config_mirror_on_data.is_none(),
                "--config-mirror and --config-mirror-on-data are not supported with \
                 --mode tail-all; use --mode parity-meta or --mode off-array"
            );
        }
        MetadataMode::ParityMeta => {
            ensure!(
                opts.meta_dir.is_none(),
                "--meta-dir is only supported with --mode off-array"
            );
        }
        MetadataMode::OffArray => {
            ensure!(
                !opts.head_meta,
                "--head-meta is only supported with --mode parity-meta"
            );
        }
    }
    Ok(())
}

// ---- Mode 1: Legacy TailAll ------------------------------------------------

fn format_tail_all(
    name: &str,
    data: &[PathBuf],
    parity: &[PathBuf],
    layout: &ArrayLayout,
    granule_size: u64,
    region_size: u64,
    io_align: u64,
) -> Result<FormatReport> {
    let array_guid = generate_guid()?;

    struct Prep {
        name: String,
        guid: Guid,
        path: PathBuf,
        role: MemberRole,
        dev: FileDev,
        geom: MetaGeometry,
    }

    let mut preps: Vec<Prep> = Vec::with_capacity(data.len() + parity.len());
    let mut _locks: Vec<File> = Vec::with_capacity(data.len() + parity.len());

    for (i, path) in data.iter().enumerate() {
        let lock_fd = open_locked_rw(path)
            .with_context(|| format!("open data disk d{i} ({})", path.display()))?;
        let dev = FileDev::open(path, true)
            .with_context(|| format!("open data disk d{i} ({})", path.display()))?;
        let geom = data_geometry(dev.len_bytes()).map_err(|e| {
            anyhow::anyhow!(
                "data disk d{i} ({}): {e} (needs > {} bytes for its tail metadata reserve)",
                path.display(),
                META_RESERVE_BYTES
            )
        })?;
        _locks.push(lock_fd);
        preps.push(Prep {
            name: format!("d{i}"),
            guid: generate_guid()?,
            path: path.clone(),
            role: MemberRole::Data,
            dev,
            geom,
        });
    }

    let parity_cover =
        layout.required_parity_len_aligned(preps.iter().map(|p| p.geom.usable()), io_align);
    let iparams = intent_params_with_epoch(array_guid.uuid16(), region_size, parity_cover, 0);
    let region_count = iparams.region_count();

    for (j, path) in parity.iter().enumerate() {
        let lock_fd = open_locked_rw(path)
            .with_context(|| format!("open parity disk p{j} ({})", path.display()))?;
        let dev = FileDev::open(path, true)
            .with_context(|| format!("open parity disk p{j} ({})", path.display()))?;
        let geom = parity_geometry(dev.len_bytes(), region_size)
            .map_err(|e| anyhow::anyhow!("parity disk p{j} ({}): {e}", path.display()))?;
        if geom.usable() < parity_cover {
            bail!(
                "parity disk p{j} ({}) is too small: {} usable bytes (after its \
                 {}-byte tail metadata region) < required {parity_cover}",
                path.display(),
                geom.usable(),
                geom.meta_len()
            );
        }
        _locks.push(lock_fd);
        preps.push(Prep {
            name: format!("p{j}"),
            guid: generate_guid()?,
            path: path.clone(),
            role: MemberRole::Parity,
            dev,
            geom,
        });
    }

    for p in preps.iter().filter(|p| p.role == MemberRole::Parity) {
        let window = p
            .geom
            .intent_window(p.dev.clone())
            .map_err(|e| anyhow::anyhow!("intent window on {}: {e}", p.path.display()))?;
        smol::block_on(format_parity_intent(window, &iparams))
            .with_context(|| format!("format intent log on {}", p.name))?;
    }

    let meta = ArrayMeta {
        format_version: ARRAY_META_FORMAT_V1,
        metadata_mode: MetadataMode::TailAll,
        parity_scheme: ParityScheme::Native,
        array_guid,
        array_name: name.to_string(),
        granule_size,
        region_size,
        members: preps
            .iter()
            .map(|p| {
                MemberMeta::legacy_tail(p.guid, p.name.clone(), p.role, MemberState::Ok, p.geom)
            })
            .collect(),
        replacements: vec![],
        lineage: vec![],
    };
    meta.validate()
        .map_err(|e| anyhow::anyhow!("generated config invalid (bug): {e}"))?;

    smol::block_on(async {
        for p in &preps {
            write_member_anchor(&p.dev, &p.geom, array_guid, p.guid, p.role)
                .await
                .map_err(|e| {
                    anyhow::anyhow!("write anchor on {} ({}): {e}", p.name, p.path.display())
                })?;
        }
        Ok::<(), anyhow::Error>(())
    })?;

    let report_disks: Vec<FormatDiskReport> = preps
        .iter()
        .map(|p| FormatDiskReport {
            name: p.name.clone(),
            guid: p.guid,
            path: p.path.clone(),
            role: p.role,
            usable_bytes: p.geom.usable(),
            meta_bytes: p.geom.meta_len(),
        })
        .collect();

    let mut mirror_disks: Vec<(WindowedDev<FileDev>, MetaGeometry)> =
        Vec::with_capacity(preps.len());
    for p in preps {
        let len = p.dev.len_bytes();
        let win = WindowedDev::new(p.dev, 0, len)
            .map_err(|e| anyhow::anyhow!("window {}: {e}", p.path.display()))?;
        mirror_disks.push((win, p.geom));
    }
    smol::block_on(
        ConfigMirror::<WindowedDev<FileDev>, PosixHostConfigStore>::format_with_host(
            mirror_disks,
            PosixHostConfigStore::disabled(),
            meta,
        ),
    )
    .map_err(|e| anyhow::anyhow!("write mirrored config: {e}"))?;

    Ok(FormatReport {
        array_guid,
        metadata_mode: MetadataMode::TailAll,
        disks: report_disks,
        parity_cover,
        regions_to_sync: region_count,
        config_redundancy_warning: None,
    })
}

// ---- Mode 2: ParityMeta (v2) -----------------------------------------------

#[allow(clippy::too_many_arguments)]
fn format_parity_meta(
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

    // Hold exclusive locks across all data + parity targets before doing any
    // geometry planning or writes. Adopt/Raw data disks are opened strictly
    // read-only (zero write fd ever created!).
    let mut data_locks: Vec<File> = Vec::with_capacity(data.len());
    for (i, path) in data.iter().enumerate() {
        let fd = match opts.data_init {
            DataInitMode::Fresh if !is_block_partition(path) => open_locked_rw(path)
                .with_context(|| format!("lock data disk d{i} ({})", path.display()))?,
            _ => open_locked_ro(path)
                .with_context(|| format!("lock data disk d{i} ({}) read-only", path.display()))?,
        };
        data_locks.push(fd);
    }
    let mut parity_locks: Vec<File> = Vec::with_capacity(parity.len());
    for (j, path) in parity.iter().enumerate() {
        let fd = open_locked_rw(path)
            .with_context(|| format!("lock parity disk p{j} ({})", path.display()))?;
        parity_locks.push(fd);
    }

    // ---- Phase A: Plan & validate ALL data and parity geometries before writing ----
    let data_reserve_tail = if opts.head_meta {
        0
    } else {
        PARITY_META_TAIL_BYTES
    };
    let data_label = format!("ferraid-data-{name}");

    enum DataPlan {
        WriteFreshGpt {
            specs: Vec<gpt::GptPartitionSpec>,
            usable_bytes: u64,
            logical_bs: u64,
            dev_len: u64,
        },
        ZeroTouch {
            usable_bytes: u64,
            io_offset: u64,
            identity: DataDiskIdentity,
        },
    }

    let mut data_plans: Vec<DataPlan> = Vec::with_capacity(data.len());
    for (i, (path, rep)) in data.iter().zip(data_reports.iter()).enumerate() {
        let plan = match opts.data_init {
            DataInitMode::Fresh if !is_block_partition(path) => {
                let specs = plan_fresh_data_gpt(
                    rep.dev_len,
                    rep.logical_bs,
                    &data_label,
                    data_reserve_tail,
                )
                .with_context(|| {
                    format!(
                        "plan GPT Partition 1 for data disk d{i} ({})",
                        path.display()
                    )
                })?;
                let p1_len = specs[0].len_bytes(rep.logical_bs);
                let usable_bytes = align_down(p1_len, BLOCK_ALIGN as u64);
                ensure!(
                    usable_bytes > 0,
                    "data disk d{i} ({}) Partition 1 ({p1_len} B) is smaller than {BLOCK_ALIGN} B",
                    path.display()
                );
                DataPlan::WriteFreshGpt {
                    specs,
                    usable_bytes,
                    logical_bs: rep.logical_bs,
                    dev_len: rep.dev_len,
                }
            }
            DataInitMode::Fresh => {
                // Kernel partition passed directly to Fresh mode: use it as-is without nested GPT.
                let probed = probe_zero_touch_disk(
                    path,
                    &data_locks[i],
                    rep.dev_len,
                    rep.logical_bs,
                    rep.is_block_device,
                    DataInitMode::Adopt,
                )
                .with_context(|| format!("inspect data partition d{i} ({})", path.display()))?;
                DataPlan::ZeroTouch {
                    usable_bytes: probed.usable_bytes,
                    io_offset: probed.io_offset,
                    identity: DataDiskIdentity {
                        fs_sig: None,
                        ..probed.identity
                    },
                }
            }
            DataInitMode::Adopt | DataInitMode::Raw => {
                let probed = probe_zero_touch_disk(
                    path,
                    &data_locks[i],
                    rep.dev_len,
                    rep.logical_bs,
                    rep.is_block_device,
                    opts.data_init,
                )
                .with_context(|| format!("inspect data disk d{i} ({})", path.display()))?;
                DataPlan::ZeroTouch {
                    usable_bytes: probed.usable_bytes,
                    io_offset: probed.io_offset,
                    identity: probed.identity,
                }
            }
        };
        data_plans.push(plan);
    }

    let data_usables: Vec<u64> = data_plans
        .iter()
        .map(|p| match p {
            DataPlan::WriteFreshGpt { usable_bytes, .. }
            | DataPlan::ZeroTouch { usable_bytes, .. } => *usable_bytes,
        })
        .collect();
    let parity_cover = layout.required_parity_len_aligned(data_usables.iter().copied(), io_align);
    let iparams = intent_params_with_epoch(array_guid.uuid16(), region_size, parity_cover, 0);
    let region_count = iparams.region_count();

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
        ensure!(
            !is_block_partition(path),
            "parity disk p{j} ({}) is a partition node; ParityMeta requires a whole disk \
             (for GPT Partition 1 + Partition 2) — use --mode off-array for raw partitions",
            path.display()
        );
        let specs = if opts.head_meta {
            plan_parity_head_gpt(rep.dev_len, rep.logical_bs, name, parity_cover).with_context(
                || {
                    format!(
                        "plan Variant B (--head-meta) GPT for parity disk p{j} ({})",
                        path.display()
                    )
                },
            )?
        } else {
            plan_parity_tail_gpt(rep.dev_len, rep.logical_bs, name, PARITY_META_TAIL_BYTES)
                .with_context(|| {
                    format!(
                        "plan Variant A tail GPT for parity disk p{j} ({})",
                        path.display()
                    )
                })?
        };
        let p1_len = specs[0].len_bytes(rep.logical_bs);
        let p2_len = specs[1].len_bytes(rep.logical_bs);
        if p1_len < parity_cover {
            bail!(
                "parity disk p{j} ({}) is too small: Partition 1 is {p1_len} bytes < required \
                 {parity_cover} bytes (try --head-meta for equal-sized adopted disks or \
                 --mode off-array)",
                path.display()
            );
        }
        let p2_geom = parity_meta_geometry(p2_len, parity_cover, region_size).map_err(|e| {
            anyhow::anyhow!(
                "parity disk p{j} ({}) Partition 2 ({p2_len} B) cannot hold metadata + intent \
                 log for {parity_cover} B cover @ {region_size} B regions: {e}",
                path.display()
            )
        })?;
        parity_plans.push(ParityPlan {
            specs,
            p1_len,
            p2_len,
            p2_geom,
            logical_bs: rep.logical_bs,
            dev_len: rep.dev_len,
        });
    }

    // ---- Phase B: Execute GPT writes + parity P2 formatting (ZERO ferraid bytes on data) ----
    let mut members: Vec<MemberMeta> = Vec::with_capacity(data.len() + parity.len());
    let mut report_disks: Vec<FormatDiskReport> = Vec::with_capacity(data.len() + parity.len());
    let mut wrote_block_gpt = false;

    for (i, (path, plan)) in data.iter().zip(data_plans).enumerate() {
        let guid = generate_guid()?;
        let mname = format!("d{i}");
        let (usable_bytes, io_offset, identity) = match plan {
            DataPlan::WriteFreshGpt {
                specs,
                usable_bytes,
                logical_bs,
                dev_len,
            } => {
                let disk_guid = generate_gpt_uuid()?;
                let table =
                    write_gpt_layout(&data_locks[i], dev_len, logical_bs, disk_guid, &specs)
                        .with_context(|| {
                            format!("write GPT on data disk {mname} ({})", path.display())
                        })?;
                if data_reports[i].is_block_device {
                    wrote_block_gpt = true;
                }
                if let Err(e) = reread_partition_table(&data_locks[i]) {
                    log::debug!("BLKRRPART on data disk {} skipped: {e:#}", path.display());
                }
                let p1 = table
                    .partition(1)
                    .ok_or_else(|| anyhow::anyhow!("written GPT missing Partition 1"))?;
                let p1_len = p1.len_bytes(logical_bs);
                let id = DataDiskIdentity {
                    dev_len_bytes: p1_len,
                    part_uuid: Some(p1.part_uuid_str()),
                    gpt_disk_guid: Some(table.disk_guid_str()),
                    hw_ids: Vec::new(),
                    fs_sig: None,
                    file_hint: None,
                };
                (usable_bytes, 0, id)
            }
            DataPlan::ZeroTouch {
                usable_bytes,
                io_offset,
                identity,
            } => (usable_bytes, io_offset, identity),
        };

        report_disks.push(FormatDiskReport {
            name: mname.clone(),
            guid,
            path: path.clone(),
            role: MemberRole::Data,
            usable_bytes,
            meta_bytes: 0,
        });
        members.push(MemberMeta {
            guid,
            name: mname,
            role: MemberRole::Data,
            state: MemberState::Ok,
            usable_bytes,
            io_offset,
            slot: None,
            parity_epoch: 0,
            tail_geom: None,
            identity: Some(identity),
        });
    }

    let mut mirror_disks: Vec<(WindowedDev<FileDev>, MetaGeometry)> =
        Vec::with_capacity(parity.len());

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

        // Open unlocked FileDev while `parity_locks[j]` holds the exclusive flock.
        let fdev = FileDev::open(path, true)
            .with_context(|| format!("open parity disk {mname} ({})", path.display()))?;
        let p2_win = WindowedDev::new(fdev.clone(), p2_start, p2_len)
            .map_err(|e| anyhow::anyhow!("parity P2 window on {mname}: {e}"))?;
        let intent_win = WindowedDev::new(fdev, p2_start, plan.p2_geom.intent_window_len())
            .map_err(|e| anyhow::anyhow!("parity P2 intent window on {mname}: {e}"))?;

        smol::block_on(format_parity_intent(intent_win, &iparams))
            .with_context(|| format!("format intent log in P2 of {mname}"))?;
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
        format_version: ARRAY_META_FORMAT_V2,
        metadata_mode: MetadataMode::ParityMeta,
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
        .map_err(|e| anyhow::anyhow!("generated ParityMeta config invalid (bug): {e}"))?;

    let all_mirrors = build_mirror_list(
        array_guid,
        &opts.config_mirrors,
        opts.config_mirror_on_data.as_deref(),
    );
    let host_store = store_for_pool(opts.host_config_dir.as_deref(), array_guid, &all_mirrors)?;
    if !all_mirrors.is_empty() {
        write_mirrors_conf(host_store.pool_dir(), host_store.secondary_mirrors())?;
    }

    smol::block_on(
        ConfigMirror::<WindowedDev<FileDev>, PosixHostConfigStore>::format_with_host(
            mirror_disks,
            host_store,
            meta,
        ),
    )
    .map_err(|e| anyhow::anyhow!("write ParityMeta mirrored config: {e}"))?;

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
        metadata_mode: MetadataMode::ParityMeta,
        disks: report_disks,
        parity_cover,
        regions_to_sync: region_count,
        config_redundancy_warning: None,
    })
}

// ---- Mode 3: OffArray (v2) -------------------------------------------------

#[allow(clippy::too_many_arguments)]
fn format_offarray(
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

    // Acquire exclusive locks across all data + parity disks. Adopt/Raw disks
    // (and kernel partitions) are opened strictly read-only.
    let mut locks: Vec<File> = Vec::with_capacity(data.len() + parity.len());
    for (idx, path) in data.iter().chain(parity.iter()).enumerate() {
        let fd = match opts.data_init {
            DataInitMode::Fresh if !is_block_partition(path) => open_locked_rw(path)
                .with_context(|| format!("lock member #{idx} ({})", path.display()))?,
            _ => open_locked_ro(path)
                .with_context(|| format!("lock member #{idx} ({}) read-only", path.display()))?,
        };
        locks.push(fd);
    }

    enum OffArrayPlan {
        WriteFreshGpt {
            specs: Vec<gpt::GptPartitionSpec>,
            usable_bytes: u64,
            logical_bs: u64,
            dev_len: u64,
        },
        ZeroTouch {
            usable_bytes: u64,
            io_offset: u64,
            identity: DataDiskIdentity,
        },
    }

    let plan_one = |idx: usize,
                    path: &Path,
                    rep: &PreflightReport,
                    label: &str,
                    role_label: &str|
     -> Result<OffArrayPlan> {
        match opts.data_init {
            DataInitMode::Fresh if !is_block_partition(path) => {
                let specs = plan_fresh_data_gpt(rep.dev_len, rep.logical_bs, label, 0)
                    .with_context(|| {
                        format!("plan GPT Partition 1 for {role_label} ({})", path.display())
                    })?;
                let p1_len = specs[0].len_bytes(rep.logical_bs);
                let usable_bytes = align_down(p1_len, BLOCK_ALIGN as u64);
                ensure!(
                    usable_bytes > 0,
                    "{role_label} ({}) Partition 1 ({p1_len} B) is smaller than {BLOCK_ALIGN} B",
                    path.display()
                );
                Ok(OffArrayPlan::WriteFreshGpt {
                    specs,
                    usable_bytes,
                    logical_bs: rep.logical_bs,
                    dev_len: rep.dev_len,
                })
            }
            DataInitMode::Fresh => {
                let probed = probe_zero_touch_disk(
                    path,
                    &locks[idx],
                    rep.dev_len,
                    rep.logical_bs,
                    rep.is_block_device,
                    DataInitMode::Adopt,
                )
                .with_context(|| format!("inspect {role_label} ({})", path.display()))?;
                Ok(OffArrayPlan::ZeroTouch {
                    usable_bytes: probed.usable_bytes,
                    io_offset: probed.io_offset,
                    identity: DataDiskIdentity {
                        fs_sig: None,
                        ..probed.identity
                    },
                })
            }
            DataInitMode::Adopt | DataInitMode::Raw => {
                let probed = probe_zero_touch_disk(
                    path,
                    &locks[idx],
                    rep.dev_len,
                    rep.logical_bs,
                    rep.is_block_device,
                    opts.data_init,
                )
                .with_context(|| format!("inspect {role_label} ({})", path.display()))?;
                Ok(OffArrayPlan::ZeroTouch {
                    usable_bytes: probed.usable_bytes,
                    io_offset: probed.io_offset,
                    identity: probed.identity,
                })
            }
        }
    };

    let data_label = format!("ferraid-data-{name}");
    let parity_label = format!("ferraid-parity-{name}");

    let mut data_plans = Vec::with_capacity(data.len());
    for (i, (path, rep)) in data.iter().zip(data_reports.iter()).enumerate() {
        data_plans.push(plan_one(
            i,
            path,
            rep,
            &data_label,
            &format!("data disk d{i}"),
        )?);
    }

    let data_usables: Vec<u64> = data_plans
        .iter()
        .map(|p| match p {
            OffArrayPlan::WriteFreshGpt { usable_bytes, .. }
            | OffArrayPlan::ZeroTouch { usable_bytes, .. } => *usable_bytes,
        })
        .collect();
    let parity_cover = layout.required_parity_len_aligned(data_usables.iter().copied(), io_align);
    let iparams = intent_params_with_epoch(array_guid.uuid16(), region_size, parity_cover, 0);
    let region_count = iparams.region_count();

    let mut parity_plans = Vec::with_capacity(parity.len());
    for (j, (path, rep)) in parity.iter().zip(parity_reports.iter()).enumerate() {
        let plan = plan_one(
            data.len() + j,
            path,
            rep,
            &parity_label,
            &format!("parity disk p{j}"),
        )?;
        let usable = match &plan {
            OffArrayPlan::WriteFreshGpt { usable_bytes, .. }
            | OffArrayPlan::ZeroTouch { usable_bytes, .. } => *usable_bytes,
        };
        if usable < parity_cover {
            bail!(
                "parity disk p{j} ({}) is too small: {usable} usable bytes < required \
                 {parity_cover} bytes",
                path.display()
            );
        }
        parity_plans.push(plan);
    }

    // ---- Phase B: Write optional Fresh GPTs (0 ferraid bytes on any disk) ----
    let mut members: Vec<MemberMeta> = Vec::with_capacity(data.len() + parity.len());
    let mut report_disks: Vec<FormatDiskReport> = Vec::with_capacity(data.len() + parity.len());
    let mut wrote_block_gpt = false;

    let mut materialize = |idx: usize,
                           mname: String,
                           role: MemberRole,
                           path: &Path,
                           is_block_device: bool,
                           plan: OffArrayPlan|
     -> Result<()> {
        let guid = generate_guid()?;
        let (usable_bytes, io_offset, identity) = match plan {
            OffArrayPlan::WriteFreshGpt {
                specs,
                usable_bytes,
                logical_bs,
                dev_len,
            } => {
                let disk_guid = generate_gpt_uuid()?;
                let table =
                    write_gpt_layout(&locks[idx], dev_len, logical_bs, disk_guid, &specs)
                        .with_context(|| format!("write GPT on {mname} ({})", path.display()))?;
                if is_block_device {
                    wrote_block_gpt = true;
                }
                if let Err(e) = reread_partition_table(&locks[idx]) {
                    log::debug!("BLKRRPART on {} skipped: {e:#}", path.display());
                }
                let p1 = table
                    .partition(1)
                    .ok_or_else(|| anyhow::anyhow!("written GPT missing Partition 1"))?;
                let p1_len = p1.len_bytes(logical_bs);
                let id = DataDiskIdentity {
                    dev_len_bytes: p1_len,
                    part_uuid: Some(p1.part_uuid_str()),
                    gpt_disk_guid: Some(table.disk_guid_str()),
                    hw_ids: Vec::new(),
                    fs_sig: None,
                    file_hint: None,
                };
                (usable_bytes, 0, id)
            }
            OffArrayPlan::ZeroTouch {
                usable_bytes,
                io_offset,
                identity,
            } => (usable_bytes, io_offset, identity),
        };
        report_disks.push(FormatDiskReport {
            name: mname.clone(),
            guid,
            path: path.to_path_buf(),
            role,
            usable_bytes,
            meta_bytes: 0,
        });
        members.push(MemberMeta {
            guid,
            name: mname,
            role,
            state: MemberState::Ok,
            usable_bytes,
            io_offset,
            slot: None,
            parity_epoch: 0,
            tail_geom: None,
            identity: Some(identity),
        });
        Ok(())
    };

    for (i, (path, plan)) in data.iter().zip(data_plans).enumerate() {
        materialize(
            i,
            format!("d{i}"),
            MemberRole::Data,
            path,
            data_reports[i].is_block_device,
            plan,
        )?;
    }
    for (j, (path, plan)) in parity.iter().zip(parity_plans).enumerate() {
        materialize(
            data.len() + j,
            format!("p{j}"),
            MemberRole::Parity,
            path,
            parity_reports[j].is_block_device,
            plan,
        )?;
    }

    let meta = ArrayMeta {
        format_version: ARRAY_META_FORMAT_V2,
        metadata_mode: MetadataMode::OffArray,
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
        .map_err(|e| anyhow::anyhow!("generated OffArray config invalid (bug): {e}"))?;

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

    let meta_dir = resolve_offarray_meta_dir(host_store.pool_dir(), opts.meta_dir.as_deref())?;
    let req_intent_len = iparams.device_len_required();
    for j in 0..parity.len() {
        let intent_path = offarray_intent_path(&meta_dir, j);
        ensure_offarray_intent_file(&intent_path, req_intent_len)?;
        let idev = FileDev::open(&intent_path, true)
            .with_context(|| format!("open off-array intent file {}", intent_path.display()))?;
        smol::block_on(format_parity_intent(idev, &iparams))
            .with_context(|| format!("format off-array intent file {}", intent_path.display()))?;
    }

    let mirror = smol::block_on(
        ConfigMirror::<WindowedDev<FileDev>, PosixHostConfigStore>::format_with_host(
            Vec::new(),
            host_store,
            meta,
        ),
    )
    .map_err(|e| anyhow::anyhow!("write OffArray host config: {e}"))?;
    let config_redundancy_warning = mirror.host().check_offarray_redundancy();

    drop(locks);
    if wrote_block_gpt {
        best_effort_udevadm_settle();
    }

    Ok(FormatReport {
        array_guid,
        metadata_mode: MetadataMode::OffArray,
        disks: report_disks,
        parity_cover,
        regions_to_sync: region_count,
        config_redundancy_warning,
    })
}

// ---- Shared low-level helpers (reused by pool_admin & cli_daemon) ----------

/// Result of read-only zero-touch inspection of a data or `OffArray` disk.
#[derive(Debug, Clone)]
pub(crate) struct ZeroTouchProbe {
    pub(crate) usable_bytes: u64,
    pub(crate) io_offset: u64,
    pub(crate) identity: DataDiskIdentity,
}

/// Build the deduplicated secondary mirror target list from `--config-mirror`
/// plus optional `--config-mirror-on-data` (mapping an existing directory to
/// `<dir>/.ferraid-<pool_guid>.config.json` per Design 01 §2.3).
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

fn write_meta_dir_link(pool_dir: &Path, meta_dir: &Path) -> Result<()> {
    std::fs::create_dir_all(pool_dir)
        .with_context(|| format!("create pool dir {}", pool_dir.display()))?;
    let s = meta_dir
        .to_str()
        .ok_or_else(|| anyhow::anyhow!("meta-dir is not valid UTF-8: {}", meta_dir.display()))?;
    ensure!(
        !s.trim().is_empty() && !s.contains('\n') && !s.contains('\r'),
        "invalid --meta-dir path: {s:?}"
    );
    let tmp = pool_dir.join(format!("{META_DIR_LINK_FILENAME}.tmp"));
    let final_path = pool_dir.join(META_DIR_LINK_FILENAME);
    let mut f = OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(true)
        .mode(0o640)
        .open(&tmp)
        .with_context(|| format!("create {}", tmp.display()))?;
    f.write_all(format!("{}\n", s.trim()).as_bytes())
        .with_context(|| format!("write {}", tmp.display()))?;
    f.sync_data()
        .with_context(|| format!("sync {}", tmp.display()))?;
    drop(f);
    std::fs::rename(&tmp, &final_path)
        .with_context(|| format!("rename {} -> {}", tmp.display(), final_path.display()))?;
    if let Ok(dir_fd) = File::open(pool_dir) {
        let _ = dir_fd.sync_all();
    }
    Ok(())
}

/// Best-effort `udevadm settle --timeout=5` after releasing member `flock`s
/// following GPT partitioning / `BLKRRPART`, so kernel partition nodes and
/// `/dev/disk/by-partuuid/*` / `by-parttypeuuid/*` symlinks settle cleanly.
fn best_effort_udevadm_settle() {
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
/// matching `discovery.rs`'s `ParityMeta` / `OffArray` Partition 1 and whole-disk
/// assembly conventions.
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

    // Adopt mode (strictly read-only):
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
    //    `usable_bytes = align_down(p1_len, BLOCK_ALIGN)`), matching
    //    `discovery.rs` virtual P1 slice + kernel P1 node binding.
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

    // 3. Whole disk or regular file without GPT (e.g. raw XFS/ext4 superblock at offset 0).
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
    use crate::storage::host_config;
    use crate::storage::member_format::{config_slot_bytes, open_parity_intent};
    use ferraid_core::config_store::ConfigMirror;
    use ferraid_core::meta_region::probe_anchor;
    use std::path::Path;
    use std::sync::atomic::{AtomicU64, Ordering};

    /// Minimal self-cleaning temp directory (ferraidd has no `tempfile` dep).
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

    /// Create a zeroed (sparse) regular file of `len` bytes.
    fn make_disk(path: &Path, len: u64) {
        let f = std::fs::File::create(path).unwrap();
        f.set_len(len).unwrap();
    }

    /// Simple deterministic 256-bit digest (no external crypto crate needed in
    /// ferraidd unit tests) for byte-for-byte invariance assertions.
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

    /// Data disk length: the fixed tail reserve + 1 MiB of data area. Files
    /// are sparse (`set_len`), so the 512 MiB reserve costs no real bytes.
    const DATA_LEN: u64 = META_RESERVE_BYTES + (1 << 20);
    /// Parity disk length: the fixed tail reserve + 16 MiB, leaving plenty of
    /// usable cover for the 1 MiB data area.
    const PARITY_LEN: u64 = META_RESERVE_BYTES + (16 << 20);

    /// Two data disks + one parity disk under `dir`. Returns (data, parity)
    /// path lists.
    fn setup(dir: &TmpDir) -> (Vec<PathBuf>, Vec<PathBuf>) {
        let d0 = dir.join("data0.img");
        let d1 = dir.join("data1.img");
        let p0 = dir.join("parity0.img");
        make_disk(&d0, DATA_LEN);
        make_disk(&d1, DATA_LEN);
        make_disk(&p0, PARITY_LEN);
        (vec![d0, d1], vec![p0])
    }

    const GRANULE: u64 = 4096;
    const REGION: u64 = 16384;

    #[test]
    fn format_then_reopen_via_anchor() {
        let dir = TmpDir::new("ok");
        let (data, parity) = setup(&dir);

        let report = format_pool("tank", &data, &parity, GRANULE, REGION).unwrap();
        assert_eq!(report.metadata_mode, MetadataMode::TailAll);
        assert_eq!(report.config_redundancy_warning, None);
        assert_eq!(report.disks.len(), 3);
        assert_eq!(report.disks[0].name, "d0");
        assert_eq!(report.disks[1].name, "d1");
        assert_eq!(report.disks[2].name, "p0");
        // Data usable = len − tail reserve = 1 MiB.
        assert_eq!(report.disks[0].usable_bytes, 1 << 20);
        assert_eq!(report.disks[0].meta_bytes, META_RESERVE_BYTES);
        assert_eq!(report.parity_cover, 1 << 20);
        // parity_cover 1 MiB / 16 KiB region = 64 regions, all dirty.
        assert_eq!(report.regions_to_sync, 64);

        // Reopen every disk via its anchor: geometry comes from the anchor's
        // meta_len, and the mirrored config assembles at seqno 1.
        let mut mirror_disks = Vec::new();
        for (i, path) in data.iter().chain(parity.iter()).enumerate() {
            let dev = FileDev::open(path, true).unwrap();
            let anchor = smol::block_on(probe_anchor(&dev))
                .unwrap()
                .expect("anchor present");
            assert_eq!(anchor.array_guid, report.array_guid);
            assert_eq!(anchor.disk_guid, report.disks[i].guid);
            assert_eq!(anchor.role, report.disks[i].role);
            assert_eq!(anchor.meta_len, report.disks[i].meta_bytes);
            let geom =
                MetaGeometry::from_meta_len(dev.len_bytes(), anchor.meta_len, config_slot_bytes())
                    .unwrap();
            assert_eq!(geom.usable(), report.disks[i].usable_bytes);
            mirror_disks.push((dev, geom));
        }
        let (mirror, rep) = smol::block_on(ConfigMirror::assemble(mirror_disks, None)).unwrap();
        assert_eq!(rep.adopted_seqno, 1);
        assert!(!rep.torn_adopted);
        let meta = mirror.current();
        assert_eq!(meta.array_name, "tank");
        assert_eq!(meta.array_guid, report.array_guid);
        assert_eq!(meta.members.len(), 3);
        assert!(meta.members.iter().all(|m| m.state == MemberState::Ok));

        // The parity intent log opens against the array uuid16 and reads
        // back all-dirty (initial-sync marker survives reopen).
        let dev = FileDev::open(&parity[0], true).unwrap();
        let geom = parity_geometry(dev.len_bytes(), REGION).unwrap();
        let window = geom.intent_window(dev).unwrap();
        let intent = smol::block_on(open_parity_intent(window, report.array_guid.uuid16(), None))
            .unwrap()
            .expect("valid log");
        assert_eq!(intent.params().region_count(), 64);
        assert!(!intent.was_clean_shutdown());
        assert_eq!(intent.dirty_regions().len(), 64);
    }

    #[test]
    fn missing_data_disk_fails() {
        let dir = TmpDir::new("missingdata");
        let (mut data, parity) = setup(&dir);
        data[0] = dir.join("does_not_exist.img");
        assert!(format_pool("t", &data, &parity, GRANULE, REGION).is_err());
    }

    #[test]
    fn data_disk_too_small_for_reserve_fails() {
        let dir = TmpDir::new("tinydata");
        let (mut data, parity) = setup(&dir);
        // Smaller than the tail reserve.
        make_disk(&data[0], 32 << 20);
        data.truncate(1);
        let err = format_pool("t", &data, &parity, GRANULE, REGION).unwrap_err();
        assert!(
            format!("{err:#}").contains("tail metadata reserve"),
            "got: {err:#}"
        );
    }

    #[test]
    fn undersized_parity_fails() {
        let dir = TmpDir::new("smallparity");
        let (data, parity) = setup(&dir);
        // Shrink the parity disk: tail reserve leaves < 1 MiB usable.
        make_disk(&parity[0], 5 << 20);
        let err = format_pool("t", &data, &parity, GRANULE, REGION).unwrap_err();
        assert!(format!("{err:#}").contains("too small"), "got: {err:#}");
    }

    #[test]
    fn mismatched_uuid_on_reopen_fails() {
        let dir = TmpDir::new("uuidmismatch");
        let (data, parity) = setup(&dir);
        format_pool("t", &data, &parity, GRANULE, REGION).unwrap();
        let dev = FileDev::open(&parity[0], true).unwrap();
        let geom = parity_geometry(dev.len_bytes(), REGION).unwrap();
        let window = geom.intent_window(dev).unwrap();
        // IntentLog is not Debug, so match instead of unwrap_err.
        let err = match smol::block_on(open_parity_intent(window, [0xffu8; 16], None)) {
            Ok(_) => panic!("expected a uuid-mismatch error"),
            Err(e) => e,
        };
        assert!(
            format!("{err:#}").contains("belongs to array"),
            "got: {err:#}"
        );
    }

    #[test]
    fn create_rejects_existing_anchor() {
        let dir = TmpDir::new("existinganchor");
        let (data, parity) = setup(&dir);
        format_pool("first", &data, &parity, GRANULE, REGION).unwrap();

        // Re-running create on the same disks must refuse instead of clobbering.
        let err = format_pool("second", &data, &parity, GRANULE, REGION).unwrap_err();
        assert!(
            format!("{err:#}").contains("already carries a ferraid member anchor"),
            "got: {err:#}"
        );

        // Even a single anchored disk mixed with fresh disks must be rejected.
        let fresh_d0 = dir.join("fresh_d0.img");
        let fresh_p0 = dir.join("fresh_p0.img");
        make_disk(&fresh_d0, DATA_LEN);
        make_disk(&fresh_p0, PARITY_LEN);
        let err = format_pool(
            "mixed",
            &[fresh_d0.clone(), data[1].clone()],
            std::slice::from_ref(&fresh_p0),
            GRANULE,
            REGION,
        )
        .unwrap_err();
        assert!(
            format!("{err:#}").contains("already carries a ferraid member anchor"),
            "got: {err:#}"
        );
        // Same check when the parity disk already carries an anchor.
        let err = format_pool(
            "mixed-p",
            &[fresh_d0],
            &[parity[0].clone()],
            GRANULE,
            REGION,
        )
        .unwrap_err();
        assert!(
            format!("{err:#}").contains("already carries a ferraid member anchor"),
            "got: {err:#}"
        );
    }

    #[test]
    fn create_rejects_duplicate_devices() {
        let dir = TmpDir::new("dupdev");
        let (data, parity) = setup(&dir);
        // Duplicate within --data (via symlink resolving to the same file).
        let link = dir.join("data0_link.img");
        std::os::unix::fs::symlink(&data[0], &link).unwrap();
        let err =
            format_pool("dup-d", &[data[0].clone(), link], &parity, GRANULE, REGION).unwrap_err();
        assert!(
            format!("{err:#}").contains("duplicate device"),
            "got: {err:#}"
        );
        // Same device passed as both --data and --parity.
        let err = format_pool(
            "dup-dp",
            &[data[0].clone()],
            &[data[0].clone()],
            GRANULE,
            REGION,
        )
        .unwrap_err();
        assert!(
            format!("{err:#}").contains("duplicate device"),
            "got: {err:#}"
        );
    }

    #[test]
    fn create_rejects_flock_locked_device() {
        let dir = TmpDir::new("flocked");
        let (data, parity) = setup(&dir);
        let _held = FileDev::open_locked(&data[0]).unwrap();
        let err = format_pool("locked", &data, &parity, GRANULE, REGION).unwrap_err();
        assert!(
            format!("{err:#}").contains("locked by another running ferraid process"),
            "got: {err:#}"
        );
    }

    #[test]
    fn tail_all_rejects_v2_only_flags() {
        let dir = TmpDir::new("tailflags");
        let (data, parity) = setup(&dir);

        let err = format_pool_with_options(
            "t",
            &data,
            &parity,
            GRANULE,
            REGION,
            &CreateOptions {
                data_init: DataInitMode::Adopt,
                ..Default::default()
            },
        )
        .unwrap_err();
        assert!(format!("{err:#}").contains("--adopt"), "got: {err:#}");

        let err = format_pool_with_options(
            "t",
            &data,
            &parity,
            GRANULE,
            REGION,
            &CreateOptions {
                head_meta: true,
                ..Default::default()
            },
        )
        .unwrap_err();
        assert!(format!("{err:#}").contains("--head-meta"), "got: {err:#}");
    }

    #[test]
    fn parity_meta_fresh_variant_a_writes_gpt_and_zero_ferraid_bytes_on_data() {
        let dir = TmpDir::new("pm_fresh_a");
        let pools_dir = dir.join("pools");
        let d0 = dir.join("d0.img");
        let d1 = dir.join("d1.img");
        let p0 = dir.join("p0.img");
        // 20 MiB equal-sized disks: P1 = 2 MiB on both data & parity, P2 = 16 MiB on parity.
        let disk_len = 20u64 << 20;
        for p in [&d0, &d1, &p0] {
            make_disk(p, disk_len);
        }

        let opts = CreateOptions {
            metadata_mode: MetadataMode::ParityMeta,
            data_init: DataInitMode::Fresh,
            host_config_dir: Some(pools_dir.clone()),
            ..Default::default()
        };
        let rep = format_pool_with_options(
            "pmpool",
            &[d0.clone(), d1.clone()],
            std::slice::from_ref(&p0),
            GRANULE,
            64 << 10,
            &opts,
        )
        .unwrap();
        assert_eq!(rep.metadata_mode, MetadataMode::ParityMeta);
        assert_eq!(rep.config_redundancy_warning, None);
        assert_eq!(rep.disks[0].meta_bytes, 0);
        assert_eq!(rep.disks[1].meta_bytes, 0);
        assert_eq!(rep.disks[2].meta_bytes, PARITY_META_TAIL_BYTES);
        assert_eq!(
            rep.disks[0].usable_bytes, rep.disks[2].usable_bytes,
            "identical-size Variant A fresh data and parity P1 must be equal to the byte"
        );

        // Data disks have valid GPT P1 and ZERO ferraid anchors anywhere.
        for dp in [&d0, &d1] {
            let fdev = FileDev::open(dp, false).unwrap();
            assert!(smol::block_on(probe_anchor(&fdev)).unwrap().is_none());
            let f = File::open(dp).unwrap();
            let gpt = read_gpt(&f, disk_len, 512).unwrap().expect("data GPT");
            assert_eq!(gpt.partitions.len(), 1);
            assert_eq!(
                gpt.partition(1).unwrap().len_bytes(512),
                rep.disks[0].usable_bytes
            );
        }

        // Parity disk has valid GPT P1 + P2 (16 MiB) with v2 anchor and ALL-DIRTY epoch-0 intent.
        let pf = File::open(&p0).unwrap();
        let pgpt = read_gpt(&pf, disk_len, 512).unwrap().expect("parity GPT");
        assert_eq!(pgpt.partitions.len(), 2);
        let p2 = pgpt
            .find_by_type(&FERRAID_META_TYPE_GUID_BYTES)
            .into_iter()
            .next()
            .expect("P2 present");
        let p2_start = p2.start_bytes(512);
        let p2_len = p2.len_bytes(512);
        assert_eq!(p2_len, PARITY_META_TAIL_BYTES);

        let pfdev = FileDev::open(&p0, false).unwrap();
        let p2_win = WindowedDev::new(pfdev.clone(), p2_start, p2_len).unwrap();
        let anchor = smol::block_on(probe_anchor(&p2_win))
            .unwrap()
            .expect("v2 anchor in P2");
        assert!(anchor.is_dedicated_partition());
        assert_eq!(anchor.array_guid, rep.array_guid);

        // Host config.json exists and verifies.
        let cfg_path = pools_dir.join(rep.array_guid.to_hex()).join("config.json");
        let env = host_config::read_verified_config_file(&cfg_path).expect("valid host config");
        assert_eq!(env.seqno, 1);
        assert_eq!(env.meta.format_version, ARRAY_META_FORMAT_V2);
        assert_eq!(env.meta.metadata_mode, MetadataMode::ParityMeta);
        assert_eq!(env.meta.members.len(), 3);
        assert!(env.meta.members[0].tail_geom.is_none());
        assert!(env.meta.members[0].identity.is_some());
        assert!(env.meta.members[2].tail_geom.is_some());
        assert_eq!(env.meta.members[2].parity_epoch, 0);

        // Boots cleanly through Wave 3A `coordinator::spawn_with_options`!
        let boot = crate::datapath::coordinator::spawn_with_options(
            vec![d0, d1, p0],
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
    fn parity_meta_head_meta_variant_b_and_adopt_xfs_zero_byte_diff() {
        let dir = TmpDir::new("pm_adopt_head");
        let pools_dir = dir.join("pools");
        let d0 = dir.join("d0.img");
        let p0 = dir.join("p0.img");
        // Equal-sized 8 MiB disks: d0 already has full-capacity 1 MiB-aligned GPT P1 + XFS magic!
        let disk_len = 8u64 << 20;
        make_disk(&d0, disk_len);
        make_disk(&p0, disk_len);

        let xfs_uuid: [u8; 16] = [
            0x10, 0x20, 0x30, 0x40, 0x50, 0x60, 0x47, 0x80, 0x90, 0xa0, 0xb0, 0xc0, 0xd0, 0xe0,
            0xf0, 0x01,
        ];
        {
            let f = OpenOptions::new().read(true).write(true).open(&d0).unwrap();
            let specs = plan_fresh_data_gpt(disk_len, 512, "existing-xfs", 0).unwrap();
            let dg = generate_gpt_uuid().unwrap();
            let tbl = write_gpt_layout(&f, disk_len, 512, dg, &specs).unwrap();
            let p1_start = tbl.partition(1).unwrap().start_bytes(512);
            f.write_all_at(b"XFSB", p1_start).unwrap();
            f.write_all_at(&xfs_uuid, p1_start + 32).unwrap();
            f.sync_data().unwrap();
        }
        let digest_before = file_digest(&d0);

        // Without --adopt, preflight MUST refuse the non-blank XFS/GPT data disk!
        let err = format_pool_with_options(
            "adopted",
            std::slice::from_ref(&d0),
            std::slice::from_ref(&p0),
            GRANULE,
            64 << 10,
            &CreateOptions {
                metadata_mode: MetadataMode::ParityMeta,
                data_init: DataInitMode::Fresh,
                head_meta: true,
                host_config_dir: Some(pools_dir.clone()),
                ..Default::default()
            },
        )
        .unwrap_err();
        assert!(
            format!("{err:#}").contains("not blank"),
            "preflight must refuse foreign data disk without --adopt: {err:#}"
        );
        assert_eq!(
            file_digest(&d0),
            digest_before,
            "refusal must write 0 bytes"
        );

        // With --adopt + --head-meta (Variant B: P2 at LBA 40..=2047): succeeds with 0 bytes touched on d0!
        let rep = format_pool_with_options(
            "adopted",
            std::slice::from_ref(&d0),
            std::slice::from_ref(&p0),
            GRANULE,
            64 << 10,
            &CreateOptions {
                metadata_mode: MetadataMode::ParityMeta,
                data_init: DataInitMode::Adopt,
                head_meta: true,
                host_config_dir: Some(pools_dir.clone()),
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(
            file_digest(&d0),
            digest_before,
            "adopted XFS disk MUST be bit-for-bit identical after create --adopt"
        );

        // Verify parity disk uses Variant B head P2 at LBA 40..=2047 (1,004 KiB).
        let pf = File::open(&p0).unwrap();
        let pgpt = read_gpt(&pf, disk_len, 512).unwrap().expect("parity GPT");
        let p2 = pgpt
            .find_by_type(&FERRAID_META_TYPE_GUID_BYTES)
            .into_iter()
            .next()
            .expect("P2 present");
        assert_eq!(p2.first_lba, 40);
        assert_eq!(p2.last_lba, 2047);
        assert_eq!(p2.len_bytes(512), 1004 << 10);

        // Verify recorded DataDiskIdentity captured XFS UUID & PARTUUID.
        let cfg_path = pools_dir.join(rep.array_guid.to_hex()).join("config.json");
        let env = host_config::read_verified_config_file(&cfg_path).unwrap();
        let d0_id = env.meta.members[0].identity.as_ref().unwrap();
        assert!(d0_id.part_uuid.is_some());
        assert_eq!(
            d0_id.fs_sig,
            Some(FsSignature {
                kind: FsKind::Xfs,
                uuid: "10203040-5060-4780-90a0-b0c0d0e0f001".into(),
            })
        );
    }

    #[test]
    fn offarray_create_emits_single_copy_warning_and_clears_with_mirror() {
        let dir = TmpDir::new("offarray_create");
        let pools_dir = dir.join("pools");
        let custom_meta = dir.join("custom_meta");
        let d0 = dir.join("d0.img");
        let p0 = dir.join("p0.img");
        let disk_len = 2u64 << 20;
        make_disk(&d0, disk_len);
        make_disk(&p0, disk_len);
        let d0_before = file_digest(&d0);
        let p0_before = file_digest(&p0);

        // Raw OffArray without secondary mirrors -> 0 bytes written to d0 & p0, SingleOffArrayCopy warning!
        let rep = format_pool_with_options(
            "off1",
            std::slice::from_ref(&d0),
            std::slice::from_ref(&p0),
            GRANULE,
            64 << 10,
            &CreateOptions {
                metadata_mode: MetadataMode::OffArray,
                data_init: DataInitMode::Raw,
                host_config_dir: Some(pools_dir.clone()),
                meta_dir: Some(custom_meta.clone()),
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(rep.metadata_mode, MetadataMode::OffArray);
        assert_eq!(
            file_digest(&d0),
            d0_before,
            "OffArray raw writes 0 bytes to data"
        );
        assert_eq!(
            file_digest(&p0),
            p0_before,
            "OffArray raw writes 0 bytes to parity"
        );
        assert!(
            rep.config_redundancy_warning
                .as_deref()
                .is_some_and(|w| w.contains("SingleOffArrayCopy")),
            "expected SingleOffArrayCopy warning, got {:?}",
            rep.config_redundancy_warning
        );
        // Intent file created under custom_meta and ALL-DIRTY at epoch 0.
        let ipath = offarray_intent_path(&custom_meta, 0);
        assert!(ipath.is_file(), "intent_p0.img must exist in --meta-dir");
        let idev = FileDev::open(&ipath, false).unwrap();
        let intent = smol::block_on(open_parity_intent(idev, rep.array_guid.uuid16(), None))
            .unwrap()
            .expect("valid off-array intent log");
        assert_eq!(intent.params().parity_epoch(), 0);
        assert_eq!(intent.dirty_regions().len() as u64, rep.regions_to_sync);

        // With a reachable secondary mirror -> SingleOffArrayCopy warning is None and mirror copy written!
        let mirror_dir = dir.join("backup_mirror");
        std::fs::create_dir_all(&mirror_dir).unwrap();
        let d1 = dir.join("d1.img");
        let p1 = dir.join("p1.img");
        make_disk(&d1, disk_len);
        make_disk(&p1, disk_len);
        let rep2 = format_pool_with_options(
            "off2",
            std::slice::from_ref(&d1),
            std::slice::from_ref(&p1),
            GRANULE,
            64 << 10,
            &CreateOptions {
                metadata_mode: MetadataMode::OffArray,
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
        assert!(
            host_config::read_verified_config_file(&mirrored_cfg).is_some(),
            "secondary mirror config.json must be written and valid"
        );
    }

    #[test]
    fn parity_meta_raw_data_and_config_mirror_on_data_and_parity_foreign_refusal() {
        let dir = TmpDir::new("pm_raw_mirror");
        let pools_dir = dir.join("pools");
        let data_mount = dir.join("mnt_data0");
        std::fs::create_dir_all(&data_mount).unwrap();

        let d0 = dir.join("d0.img");
        let p0 = dir.join("p0.img");
        make_disk(&d0, 2u64 << 20);
        make_disk(&p0, 20u64 << 20);
        let d0_before = file_digest(&d0);

        // Foreign signature on parity disk MUST be refused without --force.
        {
            let f = OpenOptions::new().write(true).open(&p0).unwrap();
            f.write_all_at(b"XFSB", 0).unwrap();
            f.sync_data().unwrap();
        }
        let err = format_pool_with_options(
            "rawpm",
            std::slice::from_ref(&d0),
            std::slice::from_ref(&p0),
            GRANULE,
            64 << 10,
            &CreateOptions {
                metadata_mode: MetadataMode::ParityMeta,
                data_init: DataInitMode::Raw,
                host_config_dir: Some(pools_dir.clone()),
                ..Default::default()
            },
        )
        .unwrap_err();
        assert!(
            format!("{err:#}").contains("not blank"),
            "foreign parity disk must be refused without --force: {err:#}"
        );
        assert_eq!(file_digest(&d0), d0_before);

        // With --force + --raw + --config-mirror-on-data: writes 0 bytes to d0, formats p0,
        // and creates `.ferraid-<guid>.config.json` inside `data_mount`.
        let rep = format_pool_with_options(
            "rawpm",
            std::slice::from_ref(&d0),
            std::slice::from_ref(&p0),
            GRANULE,
            64 << 10,
            &CreateOptions {
                metadata_mode: MetadataMode::ParityMeta,
                data_init: DataInitMode::Raw,
                force: true,
                host_config_dir: Some(pools_dir.clone()),
                config_mirror_on_data: Some(data_mount.clone()),
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(
            file_digest(&d0),
            d0_before,
            "--raw must write 0 bytes to data disk"
        );
        let on_data_cfg =
            data_mount.join(format!(".ferraid-{}.config.json", rep.array_guid.to_hex()));
        assert!(
            host_config::read_verified_config_file(&on_data_cfg).is_some(),
            "--config-mirror-on-data must persist verified .ferraid-<guid>.config.json"
        );
        let saved_mirrors =
            host_config::read_mirrors_conf(&pools_dir.join(rep.array_guid.to_hex())).unwrap();
        assert_eq!(saved_mirrors, vec![on_data_cfg]);

        // Verify the raw ParityMeta pool boots cleanly through coordinator!
        let boot = crate::datapath::coordinator::spawn_with_options(
            vec![d0, p0],
            crate::datapath::coordinator::StartOptions {
                host_config_dir: Some(pools_dir),
                ..Default::default()
            },
        )
        .unwrap();
        boot.waiter.wait().unwrap();
        boot.handle.settle().unwrap();
        boot.handle.shutdown();
        boot.join.join().unwrap().unwrap();
    }
}
