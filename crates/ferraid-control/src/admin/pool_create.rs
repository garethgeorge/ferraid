//! `ferraid pool create`: offline pool formatting across the two symmetric
//! metadata modes:
//!
//! - [`MetadataMode::Gpt`] *(default)*: symmetric 2-partition UEFI GPT on EVERY
//!   member disk (data and parity alike):
//!   - Partition 1 = payload (`LINUX_FILESYSTEM` on data, `FERRAID_PARITY` on
//!     parity, exact same byte length on equal-sized disks).
//!   - Partition 2 = 16 MiB `FERRAID_META_TYPE_GUID` carrying a write-once v2
//!     anchor + 2PC `ConfigMirror` A/B slots on **every** member disk (plus the
//!     ALL-DIRTY `IntentLog` at `parity_epoch = 0` on parity Partition 2 unless
//!     overridden by `--intent-log-dir`), paired with
//!     [`PosixHostConfigStore`].
//!   - With `--keep-existing-data` (`DataInitMode::Adopt`), existing GPT data
//!     disks preserve their `DiskGUID` and all existing partition entries and
//!     payload bytes verbatim while appending the 16 MiB Partition 2 in free GPT
//!     tail space.
//! - [`MetadataMode::External`] *(zero-touch on all disks)*: writes **0 ferraid
//!   bytes** and makes **0 partition edits** on every data and parity disk
//!   (accepts GPT, MBR, or raw whole disks / partitions untouched). Config lives
//!   in [`PosixHostConfigStore`] (+ optional secondary backups); parity intent
//!   logs live under `--intent-log-dir` (defaulting to `<pool_dir>/`). Surfaces
//!   `SingleConfigCopy` when no reachable secondary config mirror is configured.
//!
//! Both modes enforce pre-flight safety guards (canonical device deduplication,
//! unconditional mount/holder/flock/`O_EXCL` checks, and read-only foreign
//! signature probing) BEFORE opening any target read-write, and hold exclusive
//! `flock` locks for the full formatting duration.

use std::fs::File;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail, ensure};
use ferraid_core::blockdev::BLOCK_ALIGN;
use ferraid_core::config_store::ConfigMirror;
use ferraid_core::dev_adapters::WindowedDev;
use ferraid_core::file_dev::FileDev;
use ferraid_core::layout::ArrayLayout;
use ferraid_core::meta::{
    ARRAY_META_FORMAT_VERSION, ArrayMeta, Guid, MemberMeta, MemberRole, MemberState, MetadataMode,
    ParityScheme,
};
use ferraid_core::meta_region::MetaGeometry;

use ferraid_datapath::disk::device::{is_block_partition, open_locked_ro, open_locked_rw};
use ferraid_datapath::disk::host_config::{
    PosixHostConfigStore, resolve_intent_log_dir, store_for_pool, write_meta_dir_link,
    write_mirrors_conf,
};
use ferraid_datapath::disk::member_format::{
    PlannedGptMember, ZeroTouchMember, commit_gpt_member, format_external_intents, generate_guid,
    intent_params_with_epoch, plan_gpt_member, probe_zero_touch_member,
};
use ferraid_datapath::disk::preflight::{
    PreflightOpts, PreflightReport, TargetRole, check_mounts_and_holders, dedup_canonical_devices,
    preflight_check_target,
};

/// How member disks are initialized during `create` or `add`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DataInitMode {
    /// Blank disk: in [`MetadataMode::Gpt`], write symmetric 2-partition GPT
    /// (Partition 1 payload + Partition 2 16 MiB metadata). In
    /// [`MetadataMode::External`], zero-touch inspect without modifying disks.
    #[default]
    Fresh,
    /// Preserve existing data (`--keep-existing-data`):
    /// - In [`MetadataMode::Gpt`], append Partition 2 in free GPT tail space
    ///   while preserving existing `DiskGUID`, Partition 1, and payload bytes
    ///   verbatim.
    /// - In [`MetadataMode::External`], strictly read-only inspection across
    ///   all disks.
    Adopt,
    /// Internal unpartitioned raw-device binding ([`MetadataMode::External`]
    /// only): open strictly read-only, zero GPT writes, bind raw device span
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
    /// Override base directory for [`PosixHostConfigStore`] (default:
    /// `host_config::host_pools_dir(None)`).
    pub host_config_dir: Option<PathBuf>,
    /// Override metadata directory for external `intent_p*.img`
    /// (persisted in `<pool_dir>/meta_dir.link`). Supported
    /// in both [`MetadataMode::Gpt`] (`--intent-log-dir`) and
    /// [`MetadataMode::External`].
    pub meta_dir: Option<PathBuf>,
    /// Secondary atomic config backup/mirror targets (`--config-backup`),
    /// persisted into `mirrors.conf` (explicit `.json` file as-is; directory
    /// resolves to `<dir>/.ferraid-<pool_guid>.config.json`).
    pub config_mirrors: Vec<PathBuf>,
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
            host_config_dir: None,
            meta_dir: None,
            config_mirrors: Vec::new(),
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
        "--keep-existing-data and --force are mutually exclusive"
    );
    if opts.metadata_mode == MetadataMode::Gpt {
        ensure!(
            opts.data_init != DataInitMode::Raw,
            "raw unpartitioned binding is not supported with --mode gpt (gpt mode requires a \
             2-partition GPT on every member disk); use --mode external for raw unpartitioned disks"
        );
    }
    Ok(())
}

// ---- Mode 1: Symmetric GPT -------------------------------------------------

fn lock_whole_gpt_disks(paths: &[PathBuf], role_label: &str, prefix: char) -> Result<Vec<File>> {
    for (idx, path) in paths.iter().enumerate() {
        ensure!(
            !is_block_partition(path),
            "{role_label} disk {prefix}{idx} ({}) is a partition node; --mode gpt requires \
             whole disks (for symmetric GPT Partition 1 + Partition 2) — pass the whole disk or \
             use --mode external",
            path.display()
        );
    }
    let mut locks = Vec::with_capacity(paths.len());
    for (idx, path) in paths.iter().enumerate() {
        let fd = open_locked_rw(path).with_context(|| {
            format!("lock {role_label} disk {prefix}{idx} ({})", path.display())
        })?;
        locks.push(fd);
    }
    Ok(locks)
}

#[allow(clippy::too_many_arguments)]
fn format_gpt(
    name: &str,
    data: &[PathBuf],
    parity: &[PathBuf],
    layout: &ArrayLayout,
    granule_size: u64,
    region_size: u64,
    io_align: u64,
    opts: &CreateOptions,
) -> Result<FormatReport> {
    let array_guid = generate_guid()?;

    // Reject kernel partition nodes BEFORE opening any target read-write, then
    // hold exclusive read-write locks across all data + parity targets.
    let data_locks = lock_whole_gpt_disks(data, "data", 'd')?;
    let parity_locks = lock_whole_gpt_disks(parity, "parity", 'p')?;

    // ---- Phase A: Plan & validate ALL data and parity geometries before writing ----
    let adopt_data = opts.data_init == DataInitMode::Adopt;
    let mut data_plans: Vec<PlannedGptMember> = Vec::with_capacity(data.len());
    for (i, path) in data.iter().enumerate() {
        let plan = plan_gpt_member(
            path,
            &data_locks[i],
            MemberRole::Data,
            adopt_data,
            name,
            None,
        )
        .with_context(|| format!("data disk d{i} ({})", path.display()))?;
        data_plans.push(plan);
    }

    let max_data_p1_len = data_plans.iter().map(|p| p.p1_len).max().unwrap_or(0);
    let parity_cover =
        layout.required_parity_len_aligned(data_plans.iter().map(|p| p.usable_bytes), io_align);
    let iparams = intent_params_with_epoch(array_guid.uuid16(), region_size, parity_cover, 0);
    let region_count = iparams.region_count();
    let parity_intent_on_disk = opts.meta_dir.is_none();
    let intent_geom = parity_intent_on_disk.then_some((parity_cover, region_size));

    let mut parity_plans: Vec<PlannedGptMember> = Vec::with_capacity(parity.len());
    for (j, path) in parity.iter().enumerate() {
        let plan = plan_gpt_member(
            path,
            &parity_locks[j],
            MemberRole::Parity,
            false,
            name,
            intent_geom,
        )
        .with_context(|| format!("parity disk p{j} ({})", path.display()))?;
        if plan.p1_len < parity_cover || plan.p1_len < max_data_p1_len {
            let required = parity_cover.max(max_data_p1_len);
            bail!(
                "parity disk p{j} ({}) is too small: Partition 1 is {} bytes < required \
                 {required} bytes (max data Partition 1 is {max_data_p1_len} B, parity cover \
                 {parity_cover} B; use a larger parity disk or --mode external)",
                path.display(),
                plan.p1_len,
            );
        }
        parity_plans.push(plan);
    }

    // ---- Phase B: Execute symmetric GPT writes + Partition 2 formatting ----
    let mut members: Vec<MemberMeta> = Vec::with_capacity(data.len() + parity.len());
    let mut report_disks: Vec<FormatDiskReport> = Vec::with_capacity(data.len() + parity.len());
    let mut mirror_disks: Vec<(WindowedDev<FileDev>, MetaGeometry)> =
        Vec::with_capacity(data.len() + parity.len());
    let mut wrote_block_gpt = false;

    for (role, prefix, paths, locks, plans, intent_opt) in [
        (MemberRole::Data, 'd', data, &data_locks, &data_plans, None),
        (
            MemberRole::Parity,
            'p',
            parity,
            &parity_locks,
            &parity_plans,
            parity_intent_on_disk.then_some(&iparams),
        ),
    ] {
        for (idx, (path, plan)) in paths.iter().zip(plans.iter()).enumerate() {
            let guid = generate_guid()?;
            let mname = format!("{prefix}{idx}");
            let fmt = commit_gpt_member(path, &locks[idx], plan, array_guid, guid, intent_opt)
                .with_context(|| format!("format member {mname} ({})", path.display()))?;
            wrote_block_gpt |= fmt.wrote_block_gpt;
            report_disks.push(FormatDiskReport {
                name: mname.clone(),
                guid,
                path: path.clone(),
                role,
                usable_bytes: fmt.usable_bytes,
                meta_bytes: fmt.p2_len,
            });
            members.push(MemberMeta {
                guid,
                name: mname,
                role,
                state: MemberState::Ok,
                usable_bytes: fmt.usable_bytes,
                io_offset: 0,
                slot: None,
                parity_epoch: 0,
                tail_geom: Some(fmt.p2_geom),
                identity: Some(fmt.identity),
            });
            mirror_disks.push((fmt.p2_window, fmt.p2_geom));
        }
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

    let all_mirrors = build_mirror_list(array_guid, &opts.config_mirrors);
    let host_store = store_for_pool(opts.host_config_dir.as_deref(), array_guid, &all_mirrors)?;
    if !all_mirrors.is_empty() {
        write_mirrors_conf(host_store.pool_dir(), host_store.secondary_mirrors())?;
    }
    if let Some(ref custom_meta_dir) = opts.meta_dir {
        write_meta_dir_link(host_store.pool_dir(), custom_meta_dir)?;
        format_external_intents(custom_meta_dir, parity.len(), &iparams)?;
    }

    smol::block_on(
        ConfigMirror::<WindowedDev<FileDev>, PosixHostConfigStore>::format(
            mirror_disks,
            Some(host_store),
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

    let raw = opts.data_init == DataInitMode::Raw;

    let mut data_probes: Vec<ZeroTouchMember> = Vec::with_capacity(data.len());
    for (i, path) in data.iter().enumerate() {
        let probed = probe_zero_touch_member(path, &locks[i], raw)
            .with_context(|| format!("inspect data disk d{i} ({})", path.display()))?;
        data_probes.push(probed);
    }

    let parity_cover =
        layout.required_parity_len_aligned(data_probes.iter().map(|p| p.usable_bytes), io_align);
    let iparams = intent_params_with_epoch(array_guid.uuid16(), region_size, parity_cover, 0);
    let region_count = iparams.region_count();

    let mut parity_probes: Vec<ZeroTouchMember> = Vec::with_capacity(parity.len());
    for (j, path) in parity.iter().enumerate() {
        let probed = probe_zero_touch_member(path, &locks[data.len() + j], raw)
            .with_context(|| format!("inspect parity disk p{j} ({})", path.display()))?;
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

    for (role, prefix, paths, probes) in [
        (MemberRole::Data, 'd', data, data_probes),
        (MemberRole::Parity, 'p', parity, parity_probes),
    ] {
        for (idx, (path, probed)) in paths.iter().zip(probes).enumerate() {
            let guid = generate_guid()?;
            let mname = format!("{prefix}{idx}");
            report_disks.push(FormatDiskReport {
                name: mname.clone(),
                guid,
                path: path.clone(),
                role,
                usable_bytes: probed.usable_bytes,
                meta_bytes: 0,
            });
            members.push(MemberMeta {
                guid,
                name: mname,
                role,
                state: MemberState::Ok,
                usable_bytes: probed.usable_bytes,
                io_offset: probed.io_offset,
                slot: None,
                parity_epoch: 0,
                tail_geom: None,
                identity: Some(probed.identity),
            });
        }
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

    let all_mirrors = build_mirror_list(array_guid, &opts.config_mirrors);
    let host_store = store_for_pool(opts.host_config_dir.as_deref(), array_guid, &all_mirrors)?;
    if !all_mirrors.is_empty() {
        write_mirrors_conf(host_store.pool_dir(), host_store.secondary_mirrors())?;
    }
    if let Some(ref custom_meta_dir) = opts.meta_dir {
        write_meta_dir_link(host_store.pool_dir(), custom_meta_dir)?;
    }

    let meta_dir = resolve_intent_log_dir(
        MetadataMode::External,
        host_store.pool_dir(),
        opts.meta_dir.as_deref(),
    )?
    .unwrap_or_else(|| host_store.pool_dir().to_path_buf());
    format_external_intents(&meta_dir, parity.len(), &iparams)?;

    let mirror = smol::block_on(
        ConfigMirror::<WindowedDev<FileDev>, PosixHostConfigStore>::format(
            Vec::new(),
            Some(host_store),
            meta,
        ),
    )
    .map_err(|e| anyhow::anyhow!("write External host config: {e}"))?;
    let config_redundancy_warning = mirror.host().and_then(|h| h.check_external_redundancy());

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

// ---- Shared low-level helpers (reused by pool_admin & pool_service) -------

/// Build the deduplicated secondary mirror target list from `--config-backup`
/// targets, mapping each entry through [`resolve_mirror_on_data_path`] (explicit
/// `.json` file as-is; directory -> `<dir>/.ferraid-<pool_guid>.config.json`).
pub(crate) fn build_mirror_list(array_guid: Guid, config_mirrors: &[PathBuf]) -> Vec<PathBuf> {
    let mut out: Vec<PathBuf> = Vec::new();
    for m in config_mirrors {
        let resolved = resolve_mirror_on_data_path(m, array_guid);
        if !out.contains(&resolved) {
            out.push(resolved);
        }
    }
    out
}

/// Resolve a `--config-backup <PATH>` target: if `<PATH>` is an explicit `.json`
/// file, use it as-is; otherwise place `.ferraid-<pool_guid>.config.json` inside
/// that directory.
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

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use ferraid_core::config_store::ConfigMirror;
    use ferraid_core::meta_region::{MEMBER_META_TAIL_BYTES, META_FORMAT_VERSION, probe_anchor};
    use ferraid_datapath::disk::host_config;
    use ferraid_datapath::disk::member_format::{
        external_intent_path, find_member_gpt_layout, geometry_from_anchor, open_parity_intent,
    };
    use std::fs::OpenOptions;
    use std::io::Read;
    use std::os::unix::fs::FileExt;
    use std::path::Path;
    use std::sync::atomic::{AtomicU64, Ordering};

    const LINUX_FS_GPT_TYPE: [u8; 16] = [
        0xAF, 0x3D, 0xC6, 0x0F, 0x83, 0x84, 0x72, 0x47, 0x8E, 0x79, 0x3D, 0x69, 0xD8, 0x47, 0x7D,
        0xE4,
    ];

    fn crc32_ieee(data: &[u8]) -> u32 {
        let mut crc = 0xFFFF_FFFFu32;
        for &b in data {
            crc ^= u32::from(b);
            for _ in 0..8 {
                crc = if (crc & 1) != 0 {
                    0xEDB8_8320 ^ (crc >> 1)
                } else {
                    crc >> 1
                };
            }
        }
        !crc
    }

    fn random_gpt_uuid() -> [u8; 16] {
        let mut raw = [0u8; 16];
        File::open("/dev/urandom")
            .unwrap()
            .read_exact(&mut raw)
            .unwrap();
        raw[7] = (raw[7] & 0x0F) | 0x40;
        raw[8] = (raw[8] & 0x3F) | 0x80;
        raw
    }

    fn format_gpt_uuid(bytes: &[u8; 16]) -> String {
        let mut g = *bytes;
        g[0..4].reverse();
        g[4..6].reverse();
        g[6..8].reverse();
        let mut out = String::with_capacity(36);
        for (i, byte) in g.iter().enumerate() {
            if matches!(i, 4 | 6 | 8 | 10) {
                out.push('-');
            }
            out.push_str(&format!("{byte:02x}"));
        }
        out
    }

    /// Write a valid single-partition (Linux filesystem) UEFI GPT on a 512-byte
    /// LBS regular file for `--keep-existing-data` tests.
    /// Returns `(disk_guid_str, p1_part_uuid_str, p1_entry_bytes)`.
    pub(crate) fn write_test_gpt_p1(
        path: &Path,
        dev_len: u64,
        first_lba: u64,
        last_lba: u64,
        attributes: u64,
        name: &str,
    ) -> (String, String, [u8; 128]) {
        const LBS: u64 = 512;
        const ENTRIES: u32 = 128;
        const ENTRY_SIZE: u32 = 128;
        let total_lbas = dev_len / LBS;
        let disk_guid = random_gpt_uuid();
        let p1_uuid = random_gpt_uuid();

        let mut entry = [0u8; 128];
        entry[0..16].copy_from_slice(&LINUX_FS_GPT_TYPE);
        entry[16..32].copy_from_slice(&p1_uuid);
        entry[32..40].copy_from_slice(&first_lba.to_le_bytes());
        entry[40..48].copy_from_slice(&last_lba.to_le_bytes());
        entry[48..56].copy_from_slice(&attributes.to_le_bytes());
        for (i, cu) in name.encode_utf16().take(36).enumerate() {
            entry[56 + i * 2..58 + i * 2].copy_from_slice(&cu.to_le_bytes());
        }

        let mut entries_buf = vec![0u8; (ENTRIES * ENTRY_SIZE) as usize];
        entries_buf[0..128].copy_from_slice(&entry);
        let entries_crc = crc32_ieee(&entries_buf);

        let build_hdr = |my_lba: u64, alt_lba: u64, entries_lba: u64| -> [u8; 512] {
            let mut h = [0u8; 512];
            h[0..8].copy_from_slice(b"EFI PART");
            h[8..12].copy_from_slice(&0x0001_0000u32.to_le_bytes());
            h[12..16].copy_from_slice(&92u32.to_le_bytes());
            h[24..32].copy_from_slice(&my_lba.to_le_bytes());
            h[32..40].copy_from_slice(&alt_lba.to_le_bytes());
            h[40..48].copy_from_slice(&34u64.to_le_bytes());
            h[48..56].copy_from_slice(&(total_lbas - 34).to_le_bytes());
            h[56..72].copy_from_slice(&disk_guid);
            h[72..80].copy_from_slice(&entries_lba.to_le_bytes());
            h[80..84].copy_from_slice(&ENTRIES.to_le_bytes());
            h[84..88].copy_from_slice(&ENTRY_SIZE.to_le_bytes());
            h[88..92].copy_from_slice(&entries_crc.to_le_bytes());
            let hcrc = crc32_ieee(&h[0..92]);
            h[16..20].copy_from_slice(&hcrc.to_le_bytes());
            h
        };

        let mut mbr = [0u8; 512];
        mbr[446..450].copy_from_slice(&[0x00, 0x02, 0x00, 0xEE]);
        mbr[450..454].copy_from_slice(&[0xFF, 0xFF, 0xFF, 0x01]);
        mbr[454..458].copy_from_slice(&1u32.to_le_bytes());
        mbr[458..462]
            .copy_from_slice(&((total_lbas - 1).min(u32::MAX as u64) as u32).to_le_bytes());
        mbr[510..512].copy_from_slice(&[0x55, 0xAA]);

        let backup_lba = total_lbas - 1;
        let backup_entries_lba = total_lbas - 33;
        let pri_hdr = build_hdr(1, backup_lba, 2);
        let bak_hdr = build_hdr(backup_lba, 1, backup_entries_lba);

        let f = OpenOptions::new()
            .read(true)
            .write(true)
            .open(path)
            .unwrap();
        f.write_all_at(&mbr, 0).unwrap();
        f.write_all_at(&pri_hdr, LBS).unwrap();
        f.write_all_at(&entries_buf, 2 * LBS).unwrap();
        f.write_all_at(&entries_buf, backup_entries_lba * LBS)
            .unwrap();
        f.write_all_at(&bak_hdr, backup_lba * LBS).unwrap();
        f.sync_data().unwrap();

        (
            format_gpt_uuid(&disk_guid),
            format_gpt_uuid(&p1_uuid),
            entry,
        )
    }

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

        // Every member (data AND parity) has GPT P1 + 16 MiB P2 with a valid anchor
        // and ConfigMirror copy at seqno 1!
        let mut mirror_disks = Vec::new();
        for (i, path) in data.iter().chain(parity.iter()).enumerate() {
            let layout = find_member_gpt_layout(path).unwrap().expect("member GPT");
            assert_eq!(layout.partition_count, 2);
            assert_eq!(layout.p1_len, rep.disks[i].usable_bytes);
            assert_eq!(layout.p1_is_ferraid_parity, i >= 2);
            assert_eq!(layout.p2_len, MEMBER_META_TAIL_BYTES);
            let fdev = FileDev::open(path, false).unwrap();
            let p2_win = WindowedDev::new(fdev, layout.p2_start, layout.p2_len).unwrap();
            let anchor = smol::block_on(probe_anchor(&p2_win))
                .unwrap()
                .expect("anchor present on every member");
            assert_eq!(anchor.format_version, META_FORMAT_VERSION);
            assert_eq!(anchor.array_guid, rep.array_guid);
            assert_eq!(anchor.disk_guid, rep.disks[i].guid);
            assert_eq!(anchor.role, rep.disks[i].role);
            let geom = geometry_from_anchor(layout.p2_len, &anchor).unwrap();
            mirror_disks.push((p2_win, geom));
        }

        // Assemble strictly from the two DATA disks alone (simulating lost parity + wiped host dir!).
        let data_only_mirrors = mirror_disks.drain(..2).collect();
        let (mirror, report) = smol::block_on(ConfigMirror::assemble(
            data_only_mirrors,
            None::<ferraid_core::config_store::NoHost>,
            None,
        ))
        .unwrap();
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
        let boot = ferraid_datapath::coordinator::spawn_with_options(
            devs,
            ferraid_datapath::coordinator::StartOptions {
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
        let p1_first_lba = (1u64 << 20) / 512;
        let p1_last_lba = ((5u64 << 20) / 512) - 1;
        let p1_start = p1_first_lba * 512;
        let p1_len = (p1_last_lba - p1_first_lba + 1) * 512;
        let (orig_disk_guid, orig_p1_uuid, p1_entry_before) = write_test_gpt_p1(
            &d0,
            d0_len,
            p1_first_lba,
            p1_last_lba,
            0x0000_0000_0000_0001,
            "existing-xfs",
        );
        {
            let f = OpenOptions::new().read(true).write(true).open(&d0).unwrap();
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
        let layout = find_member_gpt_layout(&d0).unwrap().unwrap();
        assert_eq!(layout.disk_guid, orig_disk_guid);
        assert_eq!(layout.partition_count, 2);
        assert_eq!(layout.p1_part_uuid, orig_p1_uuid);
        assert_eq!(layout.p1_start, p1_start);
        assert_eq!(layout.p1_len, p1_len);
        let mut p1_entry_after = [0u8; 128];
        df.read_exact_at(&mut p1_entry_after, 1024).unwrap();
        assert_eq!(p1_entry_after, p1_entry_before);
        let mut p1_bytes_after = vec![0u8; p1_len as usize];
        df.read_exact_at(&mut p1_bytes_after, p1_start).unwrap();
        assert_eq!(p1_bytes_before, p1_bytes_after);

        // Verify GPT Partition 1 identity recorded in host config.
        let cfg_path = pools_dir.join(rep.array_guid.to_hex()).join("config.json");
        let env = host_config::read_verified_config_file(&cfg_path).unwrap();
        let d0_id = env.meta.members[0].identity.as_ref().unwrap();
        assert_eq!(d0_id.part_uuid.as_deref(), Some(orig_p1_uuid.as_str()));
        assert_eq!(
            d0_id.gpt_disk_guid.as_deref(),
            Some(orig_disk_guid.as_str())
        );
        assert_eq!(d0_id.dev_len_bytes, p1_len);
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
    fn gpt_supports_external_intent_log_dir() {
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

        // With reachable secondary mirrors (directory + explicit .json) -> SingleConfigCopy warning clears.
        let mirror_dir = dir.join("backup_mirror");
        std::fs::create_dir_all(&mirror_dir).unwrap();
        let explicit_backup = dir.join("explicit_backup.json");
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
                config_mirrors: vec![mirror_dir.clone(), explicit_backup.clone()],
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(rep2.config_redundancy_warning, None);
        let mirrored_cfg =
            mirror_dir.join(format!(".ferraid-{}.config.json", rep2.array_guid.to_hex()));
        assert!(host_config::read_verified_config_file(&mirrored_cfg).is_some());
        assert!(host_config::read_verified_config_file(&explicit_backup).is_some());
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

        // Reject DataInitMode::Raw under --mode gpt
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
