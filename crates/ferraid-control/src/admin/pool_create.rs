//! `ferraid pool create`: unified GPT-only pool formatting across the three
//! [`ConfigPlacement`] policies (`all`, `parity`, `host`):
//!
//! - [`ConfigPlacement::All`] *(default)*: Partition 1 payload + Partition 2
//!   `FERRAID_META_TYPE_GUID` (`1 MiB` on fresh disks, or GPT tail slack
//!   `>= 8 KiB` with `--keep-existing-data`) carrying 8 KiB `ConfigPage` A/B on
//!   EVERY member disk (data and parity alike), plus host `config.img`.
//! - [`ConfigPlacement::Parity`]: Partition 2 config replicas on parity disks
//!   plus host `config.img` only; fresh data disks carry Partition 1 and reserve
//!   `1 MiB` tail headroom, while `--keep-existing-data` leaves existing GPT
//!   data disks untouched.
//! - [`ConfigPlacement::Host`]: Partition 1 payload on every disk (`--keep-existing-data`
//!   leaves existing GPT data disks untouched) and config replicas in equal host
//!   `config.img` directories (`--host-config-dir`). Emits
//!   `SingleConfigCopy` when only 1 total config copy exists.
//!
//! Every mode enforces pre-flight safety guards (canonical device deduplication,
//! unconditional mount/holder/flock/`O_EXCL` checks, and read-only foreign
//! signature probing) BEFORE opening any target read-write, and holds exclusive
//! `flock` locks for the full formatting duration.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail, ensure};
use ferraid_core::blockdev::BLOCK_ALIGN;
use ferraid_core::config_store::{ConfigMirror, ReplicaId};
use ferraid_core::file_dev::FileDev;
use ferraid_core::layout::ArrayLayout;
use ferraid_core::meta::{
    ARRAY_META_FORMAT_VERSION, ArrayMeta, ConfigPlacement, Guid, MAX_IO_ALIGN, MIN_IO_ALIGN,
    MemberMeta, MemberRole, MemberState, MetaPartUuid, PayloadPartUuid, PoolGuid, PoolName,
};
use ferraid_core::parity::{DataSlot, MAX_DATA_DISKS, MAX_PARITY, ParityKind};

use ferraid_datapath::disk::device::{
    AnyExclusiveBacking, BackingRef, ExclusiveBacking, InspectBacking, ReadOnly, ReadWrite,
    is_block_partition, open_exclusive_backing, open_inspect_backing,
};
use ferraid_datapath::disk::fs_atomic::CreatedPathsGuard;
use ferraid_datapath::disk::host_config::{
    create_or_ensure_config_img, effective_intent_dir, find_host_pool_name_collision,
    host_config_paths_for_pool, pool_intent_path, resolve_host_config_dirs,
};
use ferraid_datapath::disk::member_format::{
    NotAdoptableError, PlannedGptMember, ZeroTouchMember, commit_gpt_member,
    ensure_external_intent_file, format_parity_intent, generate_guid, intent_params_with_epoch,
    placement_tail_policy, plan_gpt_member, probe_zero_touch_member,
};
use ferraid_datapath::disk::planner::{FingerprintTarget, PlanError, fingerprint_plan};
use ferraid_datapath::disk::pool_lock::validate_safe_name;
use ferraid_datapath::disk::preflight::{
    InspectedDevice, PlannedAction, PreflightOpts, TargetRole, assess_target_policy,
    dedup_canonical_devices, ensure_unmounted_and_unheld, inspect_backing,
};
use ferraid_proto::rpc::{ActionPlan, ConfirmFlags, PlanImpact};

use super::op::{OfflineOp, verify_plan_and_outcomes};

/// How member disks are initialized during `create` or `add`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DataInitMode {
    /// Blank disk: write GPT Partition 1 (+ Partition 2 / tail headroom per
    /// `ConfigPlacement`), or read-only partition binding when `has_config = false`
    /// and a kernel partition node is passed.
    #[default]
    Fresh,
    /// Preserve existing GPT data (`--keep-existing-data`):
    /// - When `has_config = true` (`ConfigPlacement::All`), append Partition 2
    ///   in free GPT slack (`>= 8 KiB`) while preserving `DiskGUID`, Partition 1,
    ///   and payload bytes verbatim.
    /// - When `has_config = false` (`Parity` or `Host`), zero-touch read-only
    ///   inspection leaving existing GPT untouched.
    Adopt,
}

/// Full options controlling `format_pool_with_options`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CreateOptions {
    /// Config replica placement policy (default [`ConfigPlacement::All`]).
    pub config_placement: ConfigPlacement,
    /// Data-disk initialization mode.
    pub data_init: DataInitMode,
    /// Explicit destructive override (`--force`) for foreign or inactive
    /// Ferraid signatures. Never bypasses mount/holder/lock guards.
    pub force: bool,
    /// Equal host config directories holding `<dir>/<pool_guid>/config.img`
    /// (and default intent logs from the first entry; defaults to
    /// `[host_config::default_host_pools_dir()]` when empty).
    pub host_config_dirs: Vec<PathBuf>,
    /// Override directory for host parity intent files (`<dir>/<pool_id>/intent_<member_id>.img`)
    /// and `rebuild.state`.
    pub intent_log_dir: Option<PathBuf>,
    /// IO alignment floor for `layout.required_parity_len_aligned` and the
    /// persisted pool block size (bytes; `0` = auto: `BLOCK_ALIGN` = 4096 for
    /// [`DataInitMode::Fresh`], max backing `logical_bs` for [`DataInitMode::Adopt`]).
    pub io_align: u64,
}

impl Default for CreateOptions {
    fn default() -> Self {
        Self {
            config_placement: ConfigPlacement::All,
            data_init: DataInitMode::Fresh,
            force: false,
            host_config_dirs: Vec::new(),
            intent_log_dir: None,
            io_align: 0,
        }
    }
}

/// One formatted or bound member disk, for the CLI to print.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FormatDiskReport {
    pub label: String,
    pub guid: Guid,
    pub path: PathBuf,
    pub role: MemberRole,
    /// Bytes exposed to the array (data area / parity cover capacity).
    pub usable_bytes: u64,
    /// Bytes reserved on this disk for ferraid Partition 2 metadata (`0` when
    /// `has_config == false`).
    pub meta_bytes: u64,
}

/// What [`CreatePoolOp`] / `format_pool_with_options` built, for the CLI to
/// print (these functions print nothing themselves).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FormatReport {
    pub array_guid: Guid,
    pub config_placement: ConfigPlacement,
    /// Per-disk summary, data members then parity members, in CLI order.
    pub disks: Vec<FormatDiskReport>,
    /// Parity coverage: the `io_align`-aligned max usable data length each
    /// parity disk's usable prefix spans.
    pub parity_cover: u64,
    /// Regions marked dirty for the initial parity sync (all of them).
    pub regions_to_sync: u64,
    /// Non-fatal `SingleConfigCopy` warning when only 1 total config copy exists.
    pub config_redundancy_warning: Option<String>,
}

/// Borrowed target descriptor passed to [`plan_member_targets`] in both
/// `preview()` (over `InspectBacking`) and `apply()` (over `ExclusiveBacking`).
pub(crate) struct MemberTargetInput<'a> {
    pub path: &'a Path,
    pub label: String,
    pub role: MemberRole,
    pub backing: BackingRef<'a>,
}

/// Owned exclusive backing handle preserving compile-time `ReadOnly` vs
/// `ReadWrite` capability typing across planning and commit.
pub(crate) enum OpenedMember {
    ZeroTouch(ExclusiveBacking<ReadOnly>),
    GptFormat(ExclusiveBacking<ReadWrite>),
}

impl OpenedMember {
    pub(crate) fn as_backing_ref(&self) -> BackingRef<'_> {
        match self {
            Self::ZeroTouch(b) => b.as_backing_ref(),
            Self::GptFormat(b) => b.as_backing_ref(),
        }
    }
}

/// Planned on-disk layout for one target member (`ZeroTouch` vs `GptFormat`).
pub(crate) enum PlannedMemberLayout {
    ZeroTouch(ZeroTouchMember),
    GptFormat(PlannedGptMember),
}

impl PlannedMemberLayout {
    pub(crate) fn usable_bytes(&self) -> u64 {
        match self {
            Self::ZeroTouch(z) => z.usable_bytes,
            Self::GptFormat(p) => p.usable_bytes,
        }
    }

    pub(crate) fn staged_member_meta(&self, role: MemberRole, slot: u8) -> Result<MemberMeta> {
        let (part_uuid, meta_part_uuid, usable_bytes) = match self {
            Self::ZeroTouch(z) => (z.part_uuid, None, z.usable_bytes),
            Self::GptFormat(p) => (p.payload_part_uuid, p.meta_part_uuid, p.usable_bytes),
        };
        build_member_meta(role, slot, part_uuid, usable_bytes, meta_part_uuid)
    }
}

pub(crate) fn role_name(role: MemberRole) -> &'static str {
    match role {
        MemberRole::Data => "data",
        MemberRole::Parity => "parity",
    }
}

/// Recorded policy outcome for one inspected target member, enforced
/// uniformly after `verify_expected_plan`.
pub(crate) struct TargetOutcome {
    pub label: String,
    pub path: PathBuf,
    pub role: MemberRole,
    pub outcome: Result<PlannedAction, PlanError>,
}

/// Result of [`plan_member_targets`], shared by `CreatePoolOp` and `AddDisksOp`.
pub(crate) struct PlannedTargets {
    pub inspected: Vec<InspectedDevice>,
    /// Planned layout per target (`None` only when `adopt` failed policy
    /// assessment; callers enforce outcomes before unwrapping).
    pub layouts: Vec<Option<PlannedMemberLayout>>,
    pub impacts: Vec<PlanImpact>,
    pub required: ConfirmFlags,
    pub max_logical_bs: u64,
    pub outcomes: Vec<TargetOutcome>,
}

/// Open all `paths` locklessly read-only for `preview()`.
pub(crate) fn open_inspect_all(paths: &[PathBuf]) -> Result<Vec<InspectBacking>> {
    paths
        .iter()
        .map(|p| open_inspect_backing(p).with_context(|| format!("inspect {}", p.display())))
        .collect()
}

/// Open each target exclusively once with compile-time `ReadOnly` (zero-touch)
/// or `ReadWrite` (GPT format) capability.
///
/// The pre-open `is_block_partition(path)` check avoids opening a partition
/// node `ReadWrite` when `has_config == true`; [`plan_member_targets`]
/// re-validates `backing.is_partition()` on the opened fd to prevent path-vs-fd
/// TOCTOU drift.
pub(crate) fn open_exclusive_members(
    targets: &[(MemberRole, String, &Path)],
    config_placement: ConfigPlacement,
    data_init: DataInitMode,
) -> Result<Vec<OpenedMember>> {
    let mut out = Vec::with_capacity(targets.len());
    for (role, label, path) in targets {
        let rname = role_name(*role);
        let (has_config, _) = placement_tail_policy(config_placement, *role);
        let adopt_role = *role == MemberRole::Data && data_init == DataInitMode::Adopt;
        let is_part = is_block_partition(path);
        if has_config && is_part {
            bail!(
                "{label} ({}) is a partition node; --config-placement {} requires whole disks \
                 on {rname} members for Partition 2 — pass the whole disk or use --config-placement host",
                path.display(),
                config_placement,
            );
        }
        let zero_touch = (adopt_role && !has_config) || (!has_config && is_part);
        let ctx = || {
            format!(
                "pre-flight check failed for {rname} disk {label} ({})",
                path.display()
            )
        };
        let opened = if zero_touch {
            OpenedMember::ZeroTouch(open_exclusive_backing::<ReadOnly>(path).with_context(ctx)?)
        } else {
            OpenedMember::GptFormat(open_exclusive_backing::<ReadWrite>(path).with_context(ctx)?)
        };
        out.push(opened);
    }
    Ok(out)
}

fn fresh_data_gpt_impact_detail(has_config: bool, reserve_tail: u64) -> String {
    if has_config {
        "fresh data disk will be formatted with a new GPT table \
         (payload partition + 1 MiB Ferraid metadata partition)"
            .into()
    } else if reserve_tail > 0 {
        "fresh data disk will be formatted with a new GPT table \
         (payload partition, 1 MiB tail reserved for parity alignment)"
            .into()
    } else {
        "fresh data disk will be formatted with a new GPT table \
         (payload partition; host-only config)"
            .into()
    }
}

/// Enforce unconditional mount/holder guards on every target first, then
/// policy outcomes — identically for `apply(None)` and `apply(Some(&plan))`.
pub(crate) fn enforce_outcomes<'a>(
    items: impl IntoIterator<
        Item = (
            &'a InspectedDevice,
            String,
            &'a Result<PlannedAction, PlanError>,
        ),
    >,
) -> Result<()> {
    let items: Vec<_> = items.into_iter().collect();
    for (insp, label, _) in &items {
        ensure_unmounted_and_unheld(insp)
            .with_context(|| format!("pre-flight check failed for {label}"))?;
    }
    for (_, label, outcome) in &items {
        if let Err(err) = outcome {
            return Err(anyhow::Error::new((*err).clone())
                .context(format!("pre-flight check failed for {label}")));
        }
    }
    Ok(())
}

/// Shared target-disk inspection, policy assessment, and GPT layout planning
/// called by both `CreatePoolOp` and `AddDisksOp` in `preview()` and `apply()`.
pub(crate) fn plan_member_targets(
    targets: &[MemberTargetInput<'_>],
    config_placement: ConfigPlacement,
    data_init: DataInitMode,
    force: bool,
    pool_name: &str,
) -> Result<PlannedTargets> {
    ensure!(
        !(data_init == DataInitMode::Adopt && force),
        "--keep-existing-data and --force are mutually exclusive"
    );

    let mut inspected = Vec::with_capacity(targets.len());
    let mut layouts = Vec::with_capacity(targets.len());
    let mut impacts = Vec::new();
    let mut required = ConfirmFlags::default();
    let mut max_logical_bs = 512u64;
    let mut outcomes = Vec::with_capacity(targets.len());

    let plan_layout =
        |t: &MemberTargetInput<'_>, adopt: bool, has_config: bool, reserve_tail: u64| {
            if (adopt && !has_config) || (!adopt && !has_config && t.backing.is_partition()) {
                probe_zero_touch_member(t.path, t.backing).map(PlannedMemberLayout::ZeroTouch)
            } else {
                plan_gpt_member(
                    t.path,
                    t.backing,
                    t.role,
                    adopt,
                    has_config,
                    reserve_tail,
                    pool_name,
                )
                .map(PlannedMemberLayout::GptFormat)
            }
        };

    for t in targets {
        let rname = role_name(t.role);
        let target_role = match t.role {
            MemberRole::Data => TargetRole::DataAdd,
            MemberRole::Parity => TargetRole::Parity,
        };
        let (has_config, reserve_tail) = placement_tail_policy(config_placement, t.role);
        let adopt_explicit = t.role == MemberRole::Data && data_init == DataInitMode::Adopt;

        let insp = inspect_backing(t.path, t.backing)
            .with_context(|| format!("inspect {rname} disk {} ({})", t.label, t.path.display()))?;
        max_logical_bs = max_logical_bs.max(u64::from(insp.identity.logical_bs));

        if has_config && t.backing.is_partition() {
            bail!(
                "{} ({}) is a partition node; --config-placement {} requires whole disks \
                 on {rname} members for Partition 2 — pass the whole disk or use --config-placement host",
                t.label,
                t.path.display(),
                config_placement,
            );
        }

        let assessment = assess_target_policy(
            &insp,
            target_role,
            PreflightOpts {
                adopt: adopt_explicit,
                force,
            },
        );
        let orig_outcome = assessment.outcome;
        let mut target_impacts = assessment.impacts;
        let mut target_required = assessment.required;

        let (layout, pushes_destroys) = if adopt_explicit {
            if orig_outcome.is_err() {
                (None, false)
            } else {
                let l = plan_layout(t, true, has_config, reserve_tail)
                    .with_context(|| format!("{} ({})", t.label, t.path.display()))?;
                (Some(l), false)
            }
        } else if !force
            && !insp.summary.is_blank
            && t.role == MemberRole::Data
            && insp.summary.is_adoptable_existing()
        {
            // Unflagged preview on adoptable existing data: try adopt first so
            // GPT disks show exact payload size without `DestroysData`. Only a
            // typed `NotAdoptableError` falls back to fresh planning, replacing
            // `AdoptsExistingData`/`required.adopt` with `ForeignSignature` +
            // `required.force` + `DestroysData` so the plan stays truthful.
            match plan_layout(t, true, has_config, reserve_tail) {
                Ok(l) => (Some(l), false),
                Err(e) if e.downcast_ref::<NotAdoptableError>().is_some() => {
                    let fb = assess_target_policy(
                        &insp,
                        target_role,
                        PreflightOpts {
                            adopt: false,
                            force: true,
                        },
                    );
                    target_impacts = fb.impacts;
                    target_required = fb.required;
                    let l = plan_layout(t, false, has_config, reserve_tail)
                        .with_context(|| format!("{} ({})", t.label, t.path.display()))?;
                    (Some(l), !t.backing.is_partition())
                }
                Err(e) => {
                    return Err(e).with_context(|| format!("{} ({})", t.label, t.path.display()));
                }
            }
        } else {
            let l = plan_layout(t, false, has_config, reserve_tail)
                .with_context(|| format!("{} ({})", t.label, t.path.display()))?;
            (
                Some(l),
                t.role == MemberRole::Parity || !t.backing.is_partition(),
            )
        };

        required.adopt |= target_required.adopt;
        required.force |= target_required.force;
        if pushes_destroys {
            let detail = match t.role {
                MemberRole::Parity => "parity disk contents will be overwritten".into(),
                MemberRole::Data => fresh_data_gpt_impact_detail(has_config, reserve_tail),
            };
            impacts.push(PlanImpact::DestroysData {
                device: t.path.display().to_string(),
                detail,
            });
        }
        impacts.extend(target_impacts);
        outcomes.push(TargetOutcome {
            label: t.label.clone(),
            path: t.path.to_path_buf(),
            role: t.role,
            outcome: orig_outcome,
        });
        inspected.push(insp);
        layouts.push(layout);
    }

    Ok(PlannedTargets {
        inspected,
        layouts,
        impacts,
        required,
        max_logical_bs,
        outcomes,
    })
}

/// Convenience wrapper enforcing [`PlannedTargets`] via [`enforce_outcomes`].
pub(crate) fn enforce_planned_targets(planned: &PlannedTargets) -> Result<()> {
    enforce_outcomes(
        planned
            .inspected
            .iter()
            .zip(&planned.outcomes)
            .map(|(insp, o)| {
                (
                    insp,
                    format!(
                        "{} disk {} ({})",
                        role_name(o.role),
                        o.label,
                        o.path.display()
                    ),
                    &o.outcome,
                )
            }),
    )
}

/// Fail fast during `preview()` when explicit `--keep-existing-data` hit a
/// policy refusal and skipped GPT layout planning.
pub(crate) fn reject_unplanned_outcomes(planned: &PlannedTargets) -> Result<()> {
    if planned.layouts.iter().any(Option::is_none) {
        for o in &planned.outcomes {
            if let Err(err) = &o.outcome {
                return Err(anyhow::Error::new(err.clone()).context(format!(
                    "pre-flight check failed for {} disk {} ({})",
                    role_name(o.role),
                    o.label,
                    o.path.display()
                )));
            }
        }
    }
    Ok(())
}

/// Result of committing a planned member via [`commit_planned_member`].
pub(crate) struct CommittedMemberDisk {
    pub(crate) member: MemberMeta,
    pub(crate) meta_bytes: u64,
    pub(crate) meta_slice: Option<(MetaPartUuid, FileDev)>,
    pub(crate) lock: AnyExclusiveBacking,
    pub(crate) wrote_block_gpt: bool,
}

fn build_member_meta(
    role: MemberRole,
    slot: u8,
    part_uuid: PayloadPartUuid,
    usable_bytes: u64,
    meta_part_uuid: Option<MetaPartUuid>,
) -> Result<MemberMeta> {
    Ok(match role {
        MemberRole::Data => MemberMeta::new_data(
            part_uuid,
            DataSlot::new(slot).map_err(|e| anyhow::anyhow!("invalid data slot {slot}: {e}"))?,
            MemberState::Ok,
            usable_bytes,
            meta_part_uuid,
        ),
        MemberRole::Parity => MemberMeta::new_parity(
            part_uuid,
            ParityKind::try_from(slot)
                .map_err(|e| anyhow::anyhow!("invalid parity slot {slot}: {e}"))?,
            MemberState::Ok,
            usable_bytes,
            0,
            meta_part_uuid,
            None,
        ),
    })
}

/// Commit a `(OpenedMember, PlannedMemberLayout)` pair to disk (writing GPT
/// when planned, or keeping zero-touch disks byte-untouched) and return its
/// [`MemberMeta`], optional Partition 2 config slice, and held exclusive lock.
pub(crate) fn commit_planned_member(
    path: &Path,
    role: MemberRole,
    slot: u8,
    opened: OpenedMember,
    layout: PlannedMemberLayout,
) -> Result<CommittedMemberDisk> {
    match (opened, layout) {
        (OpenedMember::GptFormat(lock), PlannedMemberLayout::GptFormat(plan)) => {
            let fmt = commit_gpt_member(path, &lock, &plan)?;
            let meta_bytes = fmt.meta_len.unwrap_or(0);
            let meta_slice = match fmt.meta_slice {
                Some(slice) => {
                    let meta_pu = fmt
                        .meta_part_uuid
                        .context("formatted meta partition slice missing meta_part_uuid")?;
                    Some((meta_pu, slice))
                }
                None => None,
            };
            let member = build_member_meta(
                role,
                slot,
                fmt.part_uuid,
                fmt.usable_bytes,
                fmt.meta_part_uuid,
            )?;
            Ok(CommittedMemberDisk {
                member,
                meta_bytes,
                meta_slice,
                lock: lock.into(),
                wrote_block_gpt: fmt.wrote_block_gpt,
            })
        }
        (OpenedMember::ZeroTouch(lock), PlannedMemberLayout::ZeroTouch(probed)) => {
            let member =
                build_member_meta(role, slot, probed.part_uuid, probed.usable_bytes, None)?;
            Ok(CommittedMemberDisk {
                member,
                meta_bytes: 0,
                meta_slice: None,
                lock: lock.into(),
                wrote_block_gpt: false,
            })
        }
        _ => bail!(
            "internal error: member open mode on {} drifted from planned layout",
            path.display()
        ),
    }
}

/// Tracks newly created host files and directories via atomic `mkdir` /
/// `O_CREAT | O_EXCL` results so any error before `disarm()` cleans them up in
/// reverse order without pre-call `.exists()` races.
pub(crate) struct HostFileStaging {
    guard: CreatedPathsGuard,
}

impl HostFileStaging {
    pub(crate) fn new() -> Self {
        Self {
            guard: CreatedPathsGuard::new(),
        }
    }

    pub(crate) fn stage_config_img(&mut self, cfg_path: &Path) -> Result<FileDev> {
        let res = create_or_ensure_config_img(cfg_path)?;
        self.guard.record(cfg_path, res);
        open_exclusive_backing::<ReadWrite>(cfg_path)
            .with_context(|| format!("lock host config replica {}", cfg_path.display()))?
            .into_file_dev()
    }

    pub(crate) fn stage_intent_file(&mut self, ipath: &Path, min_len: u64) -> Result<FileDev> {
        let res = ensure_external_intent_file(ipath, min_len)?;
        self.guard.record(ipath, res);
        open_exclusive_backing::<ReadWrite>(ipath)
            .with_context(|| format!("lock host intent file {}", ipath.display()))?
            .into_file_dev()
    }

    pub(crate) fn disarm(&mut self) {
        self.guard.disarm();
    }
}

/// Offline `pool create` operation implementing [`OfflineOp`].
pub struct CreatePoolOp<'a> {
    pub name: &'a str,
    pub data: &'a [PathBuf],
    pub parity: &'a [PathBuf],
    pub granule_size: u64,
    pub region_size: u64,
    pub opts: &'a CreateOptions,
}

struct PlannedCreate {
    plan: ActionPlan,
    planned: PlannedTargets,
    effective_io_align: u32,
    parity_cover: u64,
    host_dirs: Vec<PathBuf>,
    pool_name: PoolName,
}

struct CreateSpec<'a> {
    role: MemberRole,
    idx: usize,
    label: String,
    path: &'a Path,
}

fn prepare_create_specs<'a>(
    data: &'a [PathBuf],
    parity: &'a [PathBuf],
) -> Result<(Vec<PathBuf>, Vec<CreateSpec<'a>>)> {
    ensure!(!data.is_empty(), "at least one data disk is required");
    ensure!(!parity.is_empty(), "at least one parity disk is required");
    let all_paths: Vec<PathBuf> = data.iter().chain(parity.iter()).cloned().collect();
    dedup_canonical_devices(&all_paths)?;
    let specs = data
        .iter()
        .enumerate()
        .map(|(i, p)| CreateSpec {
            role: MemberRole::Data,
            idx: i,
            label: format!("data-{i}"),
            path: p.as_path(),
        })
        .chain(parity.iter().enumerate().map(|(i, p)| CreateSpec {
            role: MemberRole::Parity,
            idx: i,
            label: format!("parity-{i}"),
            path: p.as_path(),
        }))
        .collect();
    Ok((all_paths, specs))
}

fn plan_create(op: &CreatePoolOp<'_>, targets: &[MemberTargetInput<'_>]) -> Result<PlannedCreate> {
    ensure!(!op.data.is_empty(), "at least one data disk is required");
    ensure!(
        !op.parity.is_empty(),
        "at least one parity disk is required"
    );
    ensure!(
        op.data.len() <= MAX_DATA_DISKS,
        "too many data disks ({} > max {MAX_DATA_DISKS})",
        op.data.len()
    );
    ensure!(
        op.parity.len() <= MAX_PARITY,
        "too many parity disks ({} > max {MAX_PARITY})",
        op.parity.len()
    );
    validate_safe_name(op.name).context("invalid pool name")?;
    let pool_name = PoolName::new(op.name).context("invalid pool name")?;
    let host_dirs = resolve_host_config_dirs(&op.opts.host_config_dirs);
    if let Some(existing_guid) = find_host_pool_name_collision(&host_dirs, &pool_name, None) {
        bail!(
            "a local pool named '{}' already exists (guid {existing_guid})",
            op.name
        );
    }

    let layout = ArrayLayout::new(
        op.granule_size,
        op.region_size,
        op.data.len() as u32,
        op.parity.len() as u32,
    )
    .context("invalid geometry")?;

    let planned = plan_member_targets(
        targets,
        op.opts.config_placement,
        op.opts.data_init,
        op.opts.force,
        op.name,
    )?;

    let effective_io_align_u64 = if op.opts.io_align == 0 {
        match op.opts.data_init {
            DataInitMode::Fresh => BLOCK_ALIGN as u64,
            DataInitMode::Adopt => planned.max_logical_bs,
        }
    } else {
        op.opts.io_align
    }
    .max(planned.max_logical_bs);
    let effective_io_align = u32::try_from(effective_io_align_u64)
        .ok()
        .filter(|&a| {
            a.is_power_of_two()
                && (MIN_IO_ALIGN..=MAX_IO_ALIGN).contains(&a)
                && u64::from(a) <= op.granule_size
        })
        .ok_or_else(|| {
            anyhow::anyhow!(
                "effective io_align ({effective_io_align_u64}) must be a power of two in \
                 {MIN_IO_ALIGN}..={MAX_IO_ALIGN} and <= granule_size ({})",
                op.granule_size
            )
        })?;

    let all_planned = planned.layouts.iter().all(Option::is_some);
    let parity_cover = if all_planned {
        let pc = layout.required_parity_len_aligned(
            targets
                .iter()
                .zip(&planned.layouts)
                .filter(|(t, _)| t.role == MemberRole::Data)
                .filter_map(|(_, l)| l.as_ref().map(PlannedMemberLayout::usable_bytes)),
            u64::from(effective_io_align),
        );
        for (idx, (t, l)) in targets
            .iter()
            .zip(&planned.layouts)
            .filter(|(t, _)| t.role == MemberRole::Parity)
            .enumerate()
        {
            let usable = l.as_ref().expect("all_planned").usable_bytes();
            if usable < pc {
                bail!(
                    "parity-{idx} ({}) is too small: {usable} usable bytes < required {pc} bytes",
                    t.path.display()
                );
            }
        }
        pc
    } else {
        0
    };

    let insp_refs: Vec<&InspectedDevice> = planned.inspected.iter().collect();
    let target_fingerprint = fingerprint_plan(None, 0, FingerprintTarget::Devices(&insp_refs));
    let mut impacts = planned.impacts.clone();
    if parity_cover > 0 {
        impacts.push(PlanImpact::FullParityResync {
            bytes: parity_cover,
        });
    }
    if op.opts.config_placement == ConfigPlacement::Host && host_dirs.len() <= 1 {
        impacts.push(PlanImpact::SingleConfigCopyWarning {
            parity_count: op.parity.len(),
        });
    }
    let plan = ActionPlan {
        summary: format!(
            "create pool '{}' ({} data + {} parity)",
            op.name,
            op.data.len(),
            op.parity.len()
        ),
        config_seqno: 0,
        target_fingerprint,
        impacts,
        required_confirmations: planned.required.clone(),
    };

    Ok(PlannedCreate {
        plan,
        planned,
        effective_io_align,
        parity_cover,
        host_dirs,
        pool_name,
    })
}

impl<'a> OfflineOp for CreatePoolOp<'a> {
    type Report = FormatReport;

    fn confirm_flags(&self) -> ConfirmFlags {
        ConfirmFlags {
            adopt: self.opts.data_init == DataInitMode::Adopt,
            force: self.opts.force,
            confirm_pool: None,
        }
    }

    fn preview(&self) -> Result<ActionPlan> {
        let (all_paths, specs) = prepare_create_specs(self.data, self.parity)?;
        let opened = open_inspect_all(&all_paths)?;
        let inputs: Vec<MemberTargetInput<'_>> = specs
            .iter()
            .zip(&opened)
            .map(|(s, b)| MemberTargetInput {
                path: s.path,
                label: s.label.clone(),
                role: s.role,
                backing: b.as_backing_ref(),
            })
            .collect();
        let pc = plan_create(self, &inputs)?;
        reject_unplanned_outcomes(&pc.planned)?;
        Ok(pc.plan)
    }

    fn apply(&self, expected: Option<&ActionPlan>) -> Result<FormatReport> {
        ensure!(
            !(self.opts.data_init == DataInitMode::Adopt && self.opts.force),
            "--keep-existing-data and --force are mutually exclusive"
        );
        let (_, specs) = prepare_create_specs(self.data, self.parity)?;
        let open_specs: Vec<(MemberRole, String, &Path)> = specs
            .iter()
            .map(|s| (s.role, s.label.clone(), s.path))
            .collect();
        let opened =
            open_exclusive_members(&open_specs, self.opts.config_placement, self.opts.data_init)?;

        let pc = {
            let inputs: Vec<MemberTargetInput<'_>> = specs
                .iter()
                .zip(&opened)
                .map(|(s, b)| MemberTargetInput {
                    path: s.path,
                    label: s.label.clone(),
                    role: s.role,
                    backing: b.as_backing_ref(),
                })
                .collect();
            plan_create(self, &inputs)?
        };
        verify_plan_and_outcomes(expected, &pc.plan, &self.confirm_flags(), || {
            enforce_planned_targets(&pc.planned)
        })?;

        // ---- Stage metadata + pre-create/lock host config & intent files BEFORE any GPT write ----
        let array_guid = generate_guid()?;
        let pool_guid =
            PoolGuid::try_from(array_guid).context("generated pool GUID must be non-zero")?;
        let region_count = pc.parity_cover.div_ceil(self.region_size).max(1);
        let pool_id = array_guid.to_hex();
        let cfg_paths = host_config_paths_for_pool(&pc.host_dirs, array_guid);
        let expected_host_replicas =
            u16::try_from(cfg_paths.len()).context("too many host config directories for u16")?;

        let mut staged_members: Vec<MemberMeta> = Vec::with_capacity(specs.len());
        for (s, layout) in specs.iter().zip(&pc.planned.layouts) {
            let layout = layout
                .as_ref()
                .expect("verified Ok in enforce_planned_targets");
            staged_members.push(layout.staged_member_meta(s.role, s.idx as u8)?);
        }
        let mut meta = ArrayMeta {
            format_version: ARRAY_META_FORMAT_VERSION,
            config_placement: self.opts.config_placement,
            array_guid: pool_guid,
            array_name: pc.pool_name,
            granule_size: self.granule_size,
            region_size: self.region_size,
            io_align: pc.effective_io_align,
            expected_host_replicas,
            members: staged_members,
            lineage: Vec::new(),
        };
        meta.validate().context("generated config invalid")?;

        let mut staging = HostFileStaging::new();
        let mut preopened_hosts: Vec<(usize, FileDev)> = Vec::with_capacity(cfg_paths.len());
        let mut preopened_intents: Vec<(ferraid_core::intent::IntentParams, FileDev)> = Vec::new();

        for (host_idx, cfg_path) in cfg_paths.iter().enumerate() {
            let host_dev = staging.stage_config_img(cfg_path)?;
            preopened_hosts.push((host_idx, host_dev));
        }

        let intent_dir = effective_intent_dir(self.opts.intent_log_dir.as_deref(), &pc.host_dirs);
        for m in meta.members_of(MemberRole::Parity) {
            let iparams = intent_params_with_epoch(
                *array_guid.as_bytes(),
                *m.part_uuid.as_bytes(),
                self.region_size,
                pc.parity_cover,
                0,
            );
            let ipath = pool_intent_path(&intent_dir, &pool_id, &m.part_uuid.to_hex());
            let idev = staging.stage_intent_file(&ipath, iparams.device_len_required())?;
            preopened_intents.push((iparams, idev));
        }

        // ---- Commit member GPT layouts & collect replica handles ----
        let mut members: Vec<MemberMeta> = Vec::with_capacity(specs.len());
        let mut report_disks: Vec<FormatDiskReport> = Vec::with_capacity(specs.len());
        let mut mirror_replicas: Vec<(FileDev, ReplicaId)> = Vec::new();
        let mut held_locks: Vec<AnyExclusiveBacking> = Vec::new();
        let mut wrote_block_gpt = false;

        for ((s, open_handle), layout) in specs.into_iter().zip(opened).zip(pc.planned.layouts) {
            let layout = layout.expect("verified Ok in enforce_planned_targets");
            let committed = commit_planned_member(s.path, s.role, s.idx as u8, open_handle, layout)
                .with_context(|| format!("format member {} ({})", s.label, s.path.display()))?;
            wrote_block_gpt |= committed.wrote_block_gpt;
            report_disks.push(FormatDiskReport {
                label: s.label,
                guid: committed.member.part_uuid.as_guid(),
                path: s.path.to_path_buf(),
                role: s.role,
                usable_bytes: committed.member.usable_bytes,
                meta_bytes: committed.meta_bytes,
            });
            if let Some((meta_pu, meta_slice)) = committed.meta_slice {
                mirror_replicas.push((meta_slice, ReplicaId::Disk(meta_pu)));
            }
            members.push(committed.member);
            held_locks.push(committed.lock);
        }

        meta.members = members;
        meta.validate().context("generated config invalid (bug)")?;

        for (host_idx, host_dev) in preopened_hosts {
            mirror_replicas.push((host_dev, ReplicaId::Host(host_idx)));
        }
        for (iparams, idev) in preopened_intents {
            smol::block_on(format_parity_intent(idev, &iparams))
                .context("format host intent file")?;
        }

        let mirror = smol::block_on(ConfigMirror::format(mirror_replicas, meta))
            .context("write mirrored config")?;
        staging.disarm();
        let total_copies = mirror.total_replicas();
        drop(mirror);

        let config_redundancy_warning = if total_copies <= 1 {
            Some(format!(
                "SingleConfigCopy: config placement '{}' with P={} parity has only {total_copies} config.img copy (pass repeatable --host-config-dir <DIR>)",
                self.opts.config_placement,
                self.parity.len()
            ))
        } else {
            None
        };

        drop(held_locks);
        if wrote_block_gpt {
            best_effort_udevadm_settle();
        }

        Ok(FormatReport {
            array_guid,
            config_placement: self.opts.config_placement,
            disks: report_disks,
            parity_cover: pc.parity_cover,
            regions_to_sync: region_count,
            config_redundancy_warning,
        })
    }
}

/// Format or adopt a new pool according to `opts`, enforcing pre-flight safety
/// guards BEFORE any write.
#[cfg(any(test, feature = "test-utils"))]
pub fn format_pool_with_options(
    name: &str,
    data: &[PathBuf],
    parity: &[PathBuf],
    granule_size: u64,
    region_size: u64,
    opts: &CreateOptions,
) -> Result<FormatReport> {
    CreatePoolOp {
        name,
        data,
        parity,
        granule_size,
        region_size,
        opts,
    }
    .apply(None)
}

// ---- Shared low-level helpers (reused by pool_admin & pool_service) -------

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
mod tests {
    use super::*;
    use crate::test_support::{make_disk, stamp_xfs_magic, tempdir, write_test_gpt_p1};
    use ferraid_core::blockdev::BlockDev;
    use ferraid_core::config_store::ConfigMirror;
    use ferraid_core::format::config_page::CONFIG_MIN_BYTES;
    use ferraid_datapath::disk::gpt::DEFAULT_META_PARTITION_BYTES;
    use ferraid_datapath::disk::host_config::{
        CONFIG_IMG_FILENAME, host_config_path, pool_intent_path, read_verified_config_img,
    };
    use ferraid_datapath::disk::member_format::{find_member_gpt_layout, open_parity_intent};
    use std::fs::{File, OpenOptions};
    use std::os::unix::fs::FileExt;
    use std::path::Path;
    use xxhash_rust::xxh3::xxh3_128;

    fn file_digest(path: &Path) -> u128 {
        let bytes = std::fs::read(path).unwrap();
        xxh3_128(&bytes)
    }

    // 20 MiB equal-sized disks: P1 = 18 MiB on both data & parity, P2 = 1 MiB.
    const DISK_LEN: u64 = 20 << 20;
    const GRANULE: u64 = 4096;
    const REGION: u64 = 64 << 10;

    fn setup(dir: &tempfile::TempDir) -> (Vec<PathBuf>, Vec<PathBuf>, CreateOptions) {
        let d0 = dir.path().join("data0.img");
        let d1 = dir.path().join("data1.img");
        let p0 = dir.path().join("parity0.img");
        for p in [&d0, &d1, &p0] {
            make_disk(p, DISK_LEN);
        }
        let opts = CreateOptions {
            host_config_dirs: vec![dir.path().join("pools")],
            ..Default::default()
        };
        (vec![d0, d1], vec![p0], opts)
    }

    #[test]
    fn all_placement_symmetric_create_and_reopen_via_data_p2_configs() {
        let dir = tempdir();
        let (data, parity, opts) = setup(&dir);
        let pools_dir = opts.host_config_dirs[0].clone();

        let rep = format_pool_with_options("tank", &data, &parity, GRANULE, REGION, &opts).unwrap();
        assert_eq!(rep.config_placement, ConfigPlacement::All);
        assert_eq!(rep.config_redundancy_warning, None);
        assert_eq!(rep.disks.len(), 3);
        assert_eq!(rep.disks[0].label, "data-0");
        assert_eq!(rep.disks[1].label, "data-1");
        assert_eq!(rep.disks[2].label, "parity-0");
        assert_eq!(rep.disks[0].meta_bytes, DEFAULT_META_PARTITION_BYTES);
        assert_eq!(rep.disks[1].meta_bytes, DEFAULT_META_PARTITION_BYTES);
        assert_eq!(rep.disks[2].meta_bytes, DEFAULT_META_PARTITION_BYTES);
        assert_eq!(
            rep.disks[0].usable_bytes, rep.disks[2].usable_bytes,
            "equal-sized symmetric GPT data & parity P1 must match to the byte"
        );
        assert_eq!(rep.disks[0].usable_bytes, 17 << 20);
        assert_eq!(rep.parity_cover, 17 << 20);
        assert_eq!(rep.regions_to_sync, (17 << 20) / REGION);

        // Every member (data AND parity) has GPT P1 + 1 MiB P2 carrying ConfigPage at seqno 1!
        let mut p2_devs = Vec::new();
        for (i, path) in data.iter().chain(parity.iter()).enumerate() {
            let layout = find_member_gpt_layout(path).unwrap().expect("member GPT");
            assert_eq!(layout.partition_count, 2);
            assert_eq!(layout.payload_len, rep.disks[i].usable_bytes);
            assert_eq!(layout.payload_is_ferraid_parity, i >= 2);
            assert_eq!(layout.payload_part_uuid.as_guid(), rep.disks[i].guid);
            assert_eq!(layout.meta_len, Some(DEFAULT_META_PARTITION_BYTES));
            let fdev = FileDev::open(path, false).unwrap();
            let p2_slice = fdev
                .slice(layout.meta_start.unwrap(), layout.meta_len.unwrap())
                .unwrap();
            let meta_pu = layout.meta_part_uuid.unwrap();
            p2_devs.push((p2_slice, ReplicaId::Disk(meta_pu)));
        }

        // Assemble strictly from the two DATA disks alone (simulating lost parity + wiped host dir!).
        let data_only: Vec<_> = p2_devs.drain(..2).collect();
        let (mirror, report) = smol::block_on(ConfigMirror::assemble(data_only, None)).unwrap();
        assert_eq!(report.adopted_seqno, 1);
        assert!(!report.torn_adopted);
        let meta = mirror.current();
        assert_eq!(meta.format_version, ARRAY_META_FORMAT_VERSION);
        assert_eq!(meta.config_placement, ConfigPlacement::All);
        assert_eq!(meta.members.len(), 3);
        assert!(meta.members.iter().all(|m| m.has_config()));

        // Verify parity host intent file carries ALL-DIRTY epoch-0 intent log.
        let p0_guid = rep.disks[2].guid;
        let p0_ipath = pool_intent_path(&pools_dir, &rep.array_guid.to_hex(), &p0_guid.to_hex());
        let p0_idev = FileDev::open(&p0_ipath, false).unwrap();
        let intent = smol::block_on(open_parity_intent(
            p0_idev,
            *rep.array_guid.as_bytes(),
            None,
        ))
        .unwrap()
        .expect("valid parity intent log");
        assert_eq!(intent.params().parity_epoch(), 0);
        assert!(!intent.was_clean_shutdown());
        assert_eq!(intent.dirty_regions().len() as u64, rep.regions_to_sync);

        // Host config.img exists and verifies.
        let cfg_path = host_config_path(&pools_dir.join(rep.array_guid.to_hex()));
        let env = read_verified_config_img(&cfg_path).expect("valid host config.img");
        assert_eq!(env.seqno, 1);
        assert_eq!(env.meta.config_placement, ConfigPlacement::All);

        // Boots cleanly through coordinator!
        let mut devs = data;
        devs.extend(parity);
        let mut start_opts = ferraid_datapath::coordinator::StartOptions::for_pool("tank");
        start_opts.host_config_dirs = vec![pools_dir];
        let boot = ferraid_datapath::coordinator::spawn_with_options(devs, start_opts).unwrap();
        let outcome = boot.waiter.wait().unwrap();
        assert!(!outcome.was_clean);
        assert_eq!(outcome.recovered_regions, rep.regions_to_sync);
        boot.handle.settle().unwrap();
        boot.handle.shutdown();
        boot.join.join().unwrap().unwrap();
    }

    #[test]
    fn gpt_keep_existing_data_appends_p2_preserving_p1_and_payload_verbatim() {
        let dir = tempdir();
        let pools_dir = dir.path().join("pools");
        let d0 = dir.path().join("d0.img");
        let p0 = dir.path().join("p0.img");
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
        stamp_xfs_magic(&d0, p1_start, &xfs_uuid);
        {
            let f = OpenOptions::new().read(true).write(true).open(&d0).unwrap();
            f.write_all_at(b"USERDATA-VERBATIM", p1_start + 4096)
                .unwrap();
            f.sync_data().unwrap();
        }
        let mut p1_bytes_before = vec![0u8; p1_len as usize];
        File::open(&d0)
            .unwrap()
            .read_exact_at(&mut p1_bytes_before, p1_start)
            .unwrap();

        // Undersized parity (4 MiB -> P1 = 2 MiB < d0 P1 = 4 MiB) MUST fail BEFORE modifying d0!
        let small_p0 = dir.path().join("small_p0.img");
        make_disk(&small_p0, 4 << 20);
        let d0_digest_before = file_digest(&d0);
        let err = format_pool_with_options(
            "adopted",
            std::slice::from_ref(&d0),
            std::slice::from_ref(&small_p0),
            GRANULE,
            REGION,
            &CreateOptions {
                config_placement: ConfigPlacement::All,
                data_init: DataInitMode::Adopt,
                host_config_dirs: vec![pools_dir.clone()],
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

        // Properly sized parity (24 MiB -> P1 = 22 MiB >= 4 MiB) succeeds!
        let rep = format_pool_with_options(
            "adopted",
            std::slice::from_ref(&d0),
            std::slice::from_ref(&p0),
            GRANULE,
            REGION,
            &CreateOptions {
                config_placement: ConfigPlacement::All,
                data_init: DataInitMode::Adopt,
                host_config_dirs: vec![pools_dir.clone()],
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(rep.disks[0].usable_bytes, p1_len);
        assert_eq!(rep.disks[0].meta_bytes, DEFAULT_META_PARTITION_BYTES);

        // Verify DiskGUID, Partition 1 entry, and Partition 1 payload bytes are bit-for-bit preserved!
        let df = File::open(&d0).unwrap();
        let layout = find_member_gpt_layout(&d0).unwrap().unwrap();
        assert_eq!(layout.disk_guid, orig_disk_guid);
        assert_eq!(layout.partition_count, 2);
        assert_eq!(layout.payload_part_uuid.to_string(), orig_p1_uuid);
        assert_eq!(layout.payload_start, p1_start);
        assert_eq!(layout.payload_len, p1_len);
        let mut p1_entry_after = [0u8; 128];
        df.read_exact_at(&mut p1_entry_after, 1024).unwrap();
        assert_eq!(p1_entry_after, p1_entry_before);
        let mut p1_bytes_after = vec![0u8; p1_len as usize];
        df.read_exact_at(&mut p1_bytes_after, p1_start).unwrap();
        assert_eq!(p1_bytes_before, p1_bytes_after);

        // Verify Partition 1 UUID recorded directly in host config.img.
        let cfg_path = host_config_path(&pools_dir.join(rep.array_guid.to_hex()));
        let env = read_verified_config_img(&cfg_path).unwrap();
        assert_eq!(env.meta.members[0].part_uuid.to_string(), orig_p1_uuid);
    }

    #[test]
    fn gpt_keep_existing_data_refuses_mbr_or_raw_disk() {
        let dir = tempdir();
        let d0 = dir.path().join("mbr_d0.img");
        let p0 = dir.path().join("p0.img");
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
                config_placement: ConfigPlacement::All,
                data_init: DataInitMode::Adopt,
                host_config_dirs: vec![dir.path().join("pools")],
                ..Default::default()
            },
        )
        .unwrap_err();
        let msg = format!("{err:#}");
        assert!(
            msg.contains("legacy MBR") && msg.contains("refusing adoption"),
            "got: {msg}"
        );
    }

    #[test]
    fn gpt_supports_external_intent_log_dir() {
        let dir = tempdir();
        let (data, parity, mut opts) = setup(&dir);
        let intent_dir = dir.path().join("nvme_intents");
        opts.intent_log_dir = Some(intent_dir.clone());

        let rep =
            format_pool_with_options("extint", &data, &parity, GRANULE, REGION, &opts).unwrap();
        let p0_guid = rep.disks[2].guid;
        let ipath = pool_intent_path(&intent_dir, &rep.array_guid.to_hex(), &p0_guid.to_hex());
        assert!(ipath.is_file(), "external intent file must be created");
        let idev = FileDev::open(&ipath, false).unwrap();
        let intent = smol::block_on(open_parity_intent(idev, *rep.array_guid.as_bytes(), None))
            .unwrap()
            .expect("valid external intent log");
        assert_eq!(intent.dirty_regions().len() as u64, rep.regions_to_sync);
    }

    #[test]
    fn parity_and_host_config_placement_and_single_copy_warning() {
        let dir = tempdir();
        let pools_dir = dir.path().join("pools");
        let custom_meta = dir.path().join("custom_meta");

        // 1. ConfigPlacement::Parity: P2 only on parity disk, fresh data disk reserves 1 MiB tail.
        let pd0 = dir.path().join("par_d0.img");
        let pp0 = dir.path().join("par_p0.img");
        make_disk(&pd0, DISK_LEN);
        make_disk(&pp0, DISK_LEN);
        let par_rep = format_pool_with_options(
            "parpool",
            std::slice::from_ref(&pd0),
            std::slice::from_ref(&pp0),
            GRANULE,
            REGION,
            &CreateOptions {
                config_placement: ConfigPlacement::Parity,
                data_init: DataInitMode::Fresh,
                host_config_dirs: vec![pools_dir.clone()],
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(par_rep.config_placement, ConfigPlacement::Parity);
        assert_eq!(par_rep.config_redundancy_warning, None);
        assert_eq!(par_rep.disks[0].meta_bytes, 0);
        assert_eq!(par_rep.disks[1].meta_bytes, DEFAULT_META_PARTITION_BYTES);
        assert_eq!(
            find_member_gpt_layout(&pd0)
                .unwrap()
                .unwrap()
                .partition_count,
            1
        );
        assert_eq!(
            find_member_gpt_layout(&pp0)
                .unwrap()
                .unwrap()
                .partition_count,
            2
        );
        assert_eq!(par_rep.disks[0].usable_bytes, 17 << 20);

        // 2. ConfigPlacement::Host + Adopt on existing GPT data disk: zero writes on data disk,
        //    no Partition 2 on parity disk, and SingleConfigCopy warning when 0 backups exist.
        let d0 = dir.path().join("host_d0.img");
        let p0 = dir.path().join("host_p0.img");
        let disk_len = 8u64 << 20;
        make_disk(&d0, disk_len);
        make_disk(&p0, disk_len);
        let first_lba = (1 << 20) / 512;
        let last_lba = (5 << 20) / 512 - 1;
        write_test_gpt_p1(&d0, disk_len, first_lba, last_lba, 0, "host-d0");
        let d0_before = file_digest(&d0);

        let rep = format_pool_with_options(
            "host1",
            std::slice::from_ref(&d0),
            std::slice::from_ref(&p0),
            GRANULE,
            REGION,
            &CreateOptions {
                config_placement: ConfigPlacement::Host,
                data_init: DataInitMode::Adopt,
                host_config_dirs: vec![pools_dir.clone()],
                intent_log_dir: Some(custom_meta.clone()),
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(rep.config_placement, ConfigPlacement::Host);
        assert_eq!(
            file_digest(&d0),
            d0_before,
            "Host + Adopt must leave existing GPT data disk untouched bit-for-bit"
        );
        assert_eq!(
            find_member_gpt_layout(&p0)
                .unwrap()
                .unwrap()
                .partition_count,
            1,
            "Host placement must not allocate Partition 2 on parity disk"
        );
        assert!(
            rep.config_redundancy_warning
                .as_deref()
                .is_some_and(|w| w.contains("SingleConfigCopy")),
            "expected SingleConfigCopy warning, got {:?}",
            rep.config_redundancy_warning
        );

        let p0_guid = rep
            .disks
            .iter()
            .find(|d| d.label == "parity-0")
            .unwrap()
            .guid;
        let ipath = pool_intent_path(&custom_meta, &rep.array_guid.to_hex(), &p0_guid.to_hex());
        assert!(ipath.is_file());
        let idev = FileDev::open(&ipath, false).unwrap();
        let intent = smol::block_on(open_parity_intent(idev, *rep.array_guid.as_bytes(), None))
            .unwrap()
            .expect("valid host intent log");
        assert_eq!(intent.params().parity_epoch(), 0);
        assert_eq!(intent.dirty_regions().len() as u64, rep.regions_to_sync);

        // 3. Host placement with equal host config directories -> SingleConfigCopy clears.
        let mirror_dir = dir.path().join("host_dir_2");
        let mirror_dir2 = dir.path().join("host_dir_3");
        std::fs::create_dir_all(&mirror_dir).unwrap();
        std::fs::create_dir_all(&mirror_dir2).unwrap();
        let d1 = dir.path().join("d1.img");
        let p1 = dir.path().join("p1.img");
        make_disk(&d1, disk_len);
        make_disk(&p1, disk_len);
        let rep2 = format_pool_with_options(
            "host2",
            std::slice::from_ref(&d1),
            std::slice::from_ref(&p1),
            GRANULE,
            REGION,
            &CreateOptions {
                config_placement: ConfigPlacement::Host,
                data_init: DataInitMode::Fresh,
                host_config_dirs: vec![pools_dir.clone(), mirror_dir.clone(), mirror_dir2.clone()],
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(rep2.config_redundancy_warning, None);
        let mirrored_cfg = mirror_dir
            .join(rep2.array_guid.to_hex())
            .join(CONFIG_IMG_FILENAME);
        let mirrored_cfg2 = mirror_dir2
            .join(rep2.array_guid.to_hex())
            .join(CONFIG_IMG_FILENAME);
        assert_eq!(
            FileDev::open(&mirrored_cfg, false).unwrap().len_bytes(),
            CONFIG_MIN_BYTES
        );
        assert!(read_verified_config_img(&mirrored_cfg).is_some());
        assert!(read_verified_config_img(&mirrored_cfg2).is_some());
    }

    #[test]
    fn create_rejects_missing_tiny_duplicate_locked_and_existing_ferraid() {
        let dir = tempdir();
        let (data, parity, opts) = setup(&dir);

        // Missing disk
        let mut missing = data.clone();
        missing[0] = dir.path().join("nope.img");
        assert!(format_pool_with_options("t", &missing, &parity, GRANULE, REGION, &opts).is_err());

        // Tiny data disk (< 3 MiB usable + overhead)
        let tiny = dir.path().join("tiny.img");
        make_disk(&tiny, 2 << 20);
        assert!(format_pool_with_options("t", &[tiny], &parity, GRANULE, REGION, &opts).is_err());

        // Undersized parity (19 MiB -> P1 = 17 MiB < 18 MiB)
        let small_p = dir.path().join("small_p.img");
        make_disk(&small_p, 19 << 20);
        let err =
            format_pool_with_options("t", &data, &[small_p], GRANULE, REGION, &opts).unwrap_err();
        assert!(format!("{err:#}").contains("too small"), "got: {err:#}");

        // Duplicate devices (via symlink)
        let link = dir.path().join("d0_link.img");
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
                matches!(
                    err.downcast_ref::<ferraid_datapath::disk::device::BackingOpenError>(),
                    Some(ferraid_datapath::disk::device::BackingOpenError::FlockContention { .. })
                ),
                "expected FlockContention, got: {err:#}"
            );
            assert!(
                format!("{err:#}").contains("locked by another running ferraid process"),
                "got: {err:#}"
            );
        }

        // Format once, then refuse existing Ferraid metadata on BOTH data and parity!
        format_pool_with_options("first", &data, &parity, GRANULE, REGION, &opts).unwrap();
        let fresh_d = dir.path().join("fresh_d.img");
        let fresh_p = dir.path().join("fresh_p.img");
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
            format!("{err:#}").contains("existing Ferraid member metadata"),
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
            format!("{err:#}").contains("existing Ferraid member metadata"),
            "got: {err:#}"
        );
    }

    #[test]
    fn format_pool_rejects_more_than_three_parity_disks_and_assigns_dense_slots() {
        let dir = tempdir();
        let d0 = dir.path().join("d0.img");
        let d1 = dir.path().join("d1.img");
        let parity: Vec<PathBuf> = (0..4)
            .map(|j| dir.path().join(format!("p{j}.img")))
            .collect();
        for p in [&d0, &d1].into_iter().chain(parity.iter()) {
            make_disk(p, DISK_LEN);
        }
        let opts = CreateOptions {
            host_config_dirs: vec![dir.path().join("pools")],
            ..Default::default()
        };
        let err = format_pool_with_options(
            "too-many-p",
            &[d0.clone(), d1.clone()],
            &parity,
            GRANULE,
            REGION,
            &opts,
        )
        .unwrap_err();
        assert!(
            format!("{err:#}").contains("too many parity disks (4 > max 3)"),
            "got: {err:#}"
        );

        let rep =
            format_pool_with_options("p3-ok", &[d0, d1], &parity[..3], GRANULE, REGION, &opts)
                .unwrap();
        let cfg_path = host_config_path(&dir.path().join("pools").join(rep.array_guid.to_hex()));
        let cfg = read_verified_config_img(&cfg_path).unwrap();
        let d_slots: Vec<u8> = cfg
            .meta
            .members_of(MemberRole::Data)
            .map(|m| m.slot())
            .collect();
        let p_slots: Vec<u8> = cfg
            .meta
            .members_of(MemberRole::Parity)
            .map(|m| m.slot())
            .collect();
        assert_eq!(d_slots, vec![0, 1]);
        assert_eq!(p_slots, vec![0, 1, 2]);
    }

    #[test]
    fn host_only_create_persists_expected_host_replicas_and_adopt_defaults_io_align() {
        let dir = tempdir();
        let d0 = dir.path().join("d0.img");
        let p0 = dir.path().join("p0.img");
        let host_a = dir.path().join("host-a");
        let host_b = dir.path().join("host-b");
        make_disk(&d0, DISK_LEN);
        make_disk(&p0, DISK_LEN);

        // Fresh default: io_align == 4096, expected_host_replicas == cfg_paths.len() (2).
        let fresh_opts = CreateOptions {
            config_placement: ConfigPlacement::Host,
            data_init: DataInitMode::Fresh,
            host_config_dirs: vec![host_a.clone(), host_b.clone()],
            ..Default::default()
        };
        let fresh_rep = format_pool_with_options(
            "host-two",
            std::slice::from_ref(&d0),
            std::slice::from_ref(&p0),
            GRANULE,
            REGION,
            &fresh_opts,
        )
        .unwrap();
        let fresh_cfg = read_verified_config_img(&host_config_path(
            &host_a.join(fresh_rep.array_guid.to_hex()),
        ))
        .unwrap();
        assert_eq!(fresh_cfg.meta.expected_host_replicas, 2);
        assert_eq!(fresh_cfg.meta.io_align, 4096);

        // Adopt default on 512 B-logical backing files: io_align defaults to 512.
        let ad0 = dir.path().join("ad0.img");
        let ap0 = dir.path().join("ap0.img");
        make_disk(&ad0, DISK_LEN);
        make_disk(&ap0, DISK_LEN);
        let first_lba = (1 << 20) / 512;
        let last_lba = (5 << 20) / 512 - 1;
        write_test_gpt_p1(&ad0, DISK_LEN, first_lba, last_lba, 0, "adopt-d0");
        let adopt_host = dir.path().join("host-adopt");
        let adopt_opts = CreateOptions {
            config_placement: ConfigPlacement::Host,
            data_init: DataInitMode::Adopt,
            host_config_dirs: vec![adopt_host.clone()],
            ..Default::default()
        };
        let adopt_rep = format_pool_with_options(
            "adopt-512",
            std::slice::from_ref(&ad0),
            std::slice::from_ref(&ap0),
            GRANULE,
            REGION,
            &adopt_opts,
        )
        .unwrap();
        let adopt_cfg = read_verified_config_img(&host_config_path(
            &adopt_host.join(adopt_rep.array_guid.to_hex()),
        ))
        .unwrap();
        assert_eq!(adopt_cfg.meta.expected_host_replicas, 1);
        assert_eq!(adopt_cfg.meta.io_align, 512);
    }

    #[test]
    fn unwritable_host_or_intent_dir_leaves_disks_untouched_and_rejects_dup_name() {
        let dir = tempdir();
        let (data, parity, mut opts) = setup(&dir);
        let before: Vec<Vec<u8>> = data
            .iter()
            .chain(parity.iter())
            .map(|p| std::fs::read(p).unwrap())
            .collect();

        // 1. Blocking regular file as `host_config_dir` fails before any GPT write (works even as root).
        let blocked_host = dir.path().join("blocked_host");
        std::fs::write(&blocked_host, b"not-a-dir").unwrap();
        opts.host_config_dirs = vec![blocked_host];
        let host_err =
            format_pool_with_options("unwritable-host", &data, &parity, GRANULE, REGION, &opts)
                .unwrap_err();
        assert!(
            host_err
                .chain()
                .any(|c| c.downcast_ref::<std::io::Error>().is_some()),
            "expected io::Error cause for blocked host_config_dir, got: {host_err:#}"
        );
        for (p, orig) in data.iter().chain(parity.iter()).zip(before.iter()) {
            assert_eq!(
                &std::fs::read(p).unwrap(),
                orig,
                "disk {} must remain untouched",
                p.display()
            );
        }

        // 2. Blocking regular file as `intent_log_dir` fails before any GPT write.
        let blocked_intent = dir.path().join("blocked_intent");
        std::fs::write(&blocked_intent, b"not-a-dir").unwrap();
        let good_host = dir.path().join("good_host");
        opts.host_config_dirs = vec![good_host.clone()];
        opts.intent_log_dir = Some(blocked_intent);
        let intent_err =
            format_pool_with_options("unwritable-intent", &data, &parity, GRANULE, REGION, &opts)
                .unwrap_err();
        assert!(
            intent_err
                .chain()
                .any(|c| c.downcast_ref::<std::io::Error>().is_some()),
            "expected io::Error cause for blocked intent_log_dir, got: {intent_err:#}"
        );
        for (p, orig) in data.iter().chain(parity.iter()).zip(before.iter()) {
            assert_eq!(
                &std::fs::read(p).unwrap(),
                orig,
                "disk {} must remain untouched",
                p.display()
            );
        }

        // 3. Invalid pool name and duplicate local pool name rejected before writes.
        opts.intent_log_dir = None;
        let bad_name_err =
            format_pool_with_options("../bad", &data, &parity, GRANULE, REGION, &opts).unwrap_err();
        assert!(
            format!("{bad_name_err:#}").contains("invalid pool name"),
            "expected invalid pool name error, got: {bad_name_err:#}"
        );
        format_pool_with_options("dupname", &data, &parity, GRANULE, REGION, &opts).unwrap();

        let (data2, parity2, mut opts2) = setup(&dir);
        opts2.host_config_dirs = vec![good_host];
        let err = format_pool_with_options("dupname", &data2, &parity2, GRANULE, REGION, &opts2)
            .expect_err("duplicate local pool name must fail");
        assert!(
            format!("{err:#}").contains("already exists"),
            "got: {err:#}"
        );
    }

    #[test]
    fn host_file_staging_rolls_back_post_create_failure_and_keeps_preexisting_files() {
        let dir = tempdir();

        // 1. Post-`create_new` failure (`preallocate(u64::MAX)` -> exceeds off_t::MAX)
        //    inside `stage_intent_file` leaks neither the file nor newly created dirs.
        let doomed_dir = dir.path().join("doomed_base/pool_sub");
        let doomed_intent = doomed_dir.join("intent_p0.img");
        {
            let mut staging = HostFileStaging::new();
            let err = staging
                .stage_intent_file(&doomed_intent, u64::MAX)
                .err()
                .expect("oversized preallocate must fail");
            assert!(format!("{err:#}").contains("preallocate"), "got: {err:#}");
        }
        assert!(
            !doomed_intent.exists(),
            "post-create_new failure must not leak intent file"
        );
        assert!(
            !doomed_dir.exists() && !dir.path().join("doomed_base").exists(),
            "post-create_new failure must not leak newly created ancestor dirs"
        );

        // 2. Armed rollback removes newly created files/dirs while preserving a
        //    pre-existing file (e.g. concurrently created before `O_CREAT|O_EXCL`).
        let pre_dir = dir.path().join("existing_pool");
        let pre_cfg = host_config_path(&pre_dir);
        create_or_ensure_config_img(&pre_cfg).unwrap();
        let sentinel = vec![0xA5u8; CONFIG_MIN_BYTES as usize];
        std::fs::write(&pre_cfg, &sentinel).unwrap();

        let fresh_dir = dir.path().join("fresh_pool/sub");
        let fresh_cfg = host_config_path(&fresh_dir);
        {
            let mut staging = HostFileStaging::new();
            let _pre_dev = staging.stage_config_img(&pre_cfg).unwrap();
            let _fresh_dev = staging.stage_config_img(&fresh_cfg).unwrap();
            assert!(fresh_cfg.exists());
            // Drop armed staging without disarming (simulates downstream failure).
        }
        assert!(
            !fresh_cfg.exists() && !fresh_dir.exists() && !dir.path().join("fresh_pool").exists(),
            "armed staging drop must remove newly created config.img and dirs"
        );
        assert!(
            pre_cfg.exists(),
            "pre-existing config.img must NEVER be unlinked on staging rollback"
        );
        assert_eq!(std::fs::read(&pre_cfg).unwrap(), sentinel);
    }
}
