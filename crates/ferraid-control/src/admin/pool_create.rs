//! `ferraid pool create`: unified GPT-only pool formatting across the two
//! [`ConfigPlacement`] policies (`on_disk`, `host`):
//!
//! - [`ConfigPlacement::OnDisk`] *(default)*: freshly formatted data and parity
//!   disks carry Partition 1 payload + Partition 2 `FERRAID_META_TYPE_GUID`
//!   (`1 MiB`) carrying `512 KiB` A/B config slots, plus a single host `config.img`.
//!   Adopted existing data disks (`--keep-existing-data`) and kernel partition
//!   leaves are strictly zero-touch (`meta_part_uuid = None`).
//! - [`ConfigPlacement::Host`] (`--host-only-config`): Partition 1 payload only
//!   on freshly formatted disks (`--keep-existing-data` and kernel partition
//!   leaves are strictly zero-touch) with config stored only in the single host
//!   `config.img`. Emits `SingleConfigCopy` warning because only 1 copy exists.
//!
//! Every mode enforces pre-flight safety guards (canonical device deduplication,
//! unconditional mount/holder/flock/`O_EXCL` checks, and read-only foreign
//! signature probing) BEFORE opening any target read-write, and holds exclusive
//! `flock` locks for the full formatting duration.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail, ensure};
use ferraid_core::blockdev::{BLOCK_ALIGN, BlockDev};
use ferraid_core::config_store::{ConfigMirror, ReplicaId};
use ferraid_core::file_dev::FileDev;
use ferraid_core::layout::ArrayLayout;
use ferraid_core::meta::{
    ARRAY_META_FORMAT_VERSION, ArrayMeta, ConfigPlacement, Guid, IntentPartUuid, IntentPlacement,
    MAX_IO_ALIGN, MIN_IO_ALIGN, MemberMeta, MemberRole, MemberState, MetaPartUuid, PayloadPartUuid,
    PoolGuid, PoolName,
};
use ferraid_core::parity::{DataSlot, MAX_DATA_DISKS, MAX_PARITY, ParityKind};

use ferraid_datapath::disk::device::{
    AnyExclusiveBacking, BackingRef, InspectBacking, ReadOnly, ReadWrite, is_block_partition,
    open_exclusive_backing, open_inspect_backing,
};
use ferraid_datapath::disk::fs_atomic::CreatedPathsGuard;
use ferraid_datapath::disk::host_config::{
    create_or_ensure_config_img, effective_intent_dir, find_host_pool_name_collision,
    host_config_path_for_pool, pool_intent_path, resolve_host_config_dir,
};
use ferraid_datapath::disk::member_format::{
    NotAdoptableError, PlannedGptMember, ZeroTouchMember, commit_gpt_member,
    ensure_external_intent_file, format_parity_intent, generate_guid, intent_params_with_epoch,
    plan_gpt_member, probe_zero_touch_member,
};
use ferraid_datapath::disk::planner::{
    FingerprintTarget, PlanError, ensure_partition_leaf_allowed, fingerprint_plan,
};
use ferraid_datapath::disk::preflight::{
    InspectedDevice, PlannedAction, PreflightOpts, TargetRole, assess_target_policy,
    dedup_canonical_devices, ensure_unmounted_and_unheld, inspect_backing,
};
use ferraid_proto::rpc::{ActionPlan, ConfirmFlags, PlanImpact};

use super::op::{OfflineOp, verify_plan_and_outcomes};

/// How member disks are initialized during `create` or `add`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DataInitMode {
    /// Blank disk: write GPT Partition 1 (+ Partition 2 under
    /// [`ConfigPlacement::OnDisk`]), or read-only partition binding when
    /// `--host-only-config` is set and a kernel partition node is passed.
    #[default]
    Fresh,
    /// Preserve existing data (`--keep-existing-data`): strictly zero-touch
    /// read-only inspection on both whole GPT disks and kernel partition
    /// leaves under every [`ConfigPlacement`] (`meta_part_uuid = None`).
    Adopt,
}

/// Full options controlling `format_pool_with_options`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CreateOptions {
    /// Config replica placement policy (default [`ConfigPlacement::OnDisk`]).
    pub config_placement: ConfigPlacement,
    /// Store parity write-intent logs on the host (`intent_*.img`) instead of
    /// on-disk GPT Partition 3 (`--host-only-intent`). Automatically implied by
    /// `config_placement == ConfigPlacement::Host` or `intent_log_dir.is_some()`.
    pub host_only_intent: bool,
    /// Data-disk initialization mode.
    pub data_init: DataInitMode,
    /// Explicit destructive override (`--force`) for foreign or inactive
    /// Ferraid signatures. Never bypasses mount/holder/lock guards.
    pub force: bool,
    /// Optional override directory holding `<dir>/<pool_guid>/config.img`
    /// (and default intent logs; defaults to `host_config::default_host_pools_dir()`).
    pub host_config_dir: Option<PathBuf>,
    /// Override directory for host parity intent files (`<dir>/<pool_id>/intent_<member_id>.img`)
    /// and `checkpoints.state`.
    pub intent_log_dir: Option<PathBuf>,
    /// IO alignment floor for `layout.required_parity_len_aligned` and the
    /// persisted pool block size (bytes; `0` = auto: `BLOCK_ALIGN` = 4096 for
    /// [`DataInitMode::Fresh`], max backing `logical_bs` for [`DataInitMode::Adopt`]).
    pub io_align: u64,
}

impl Default for CreateOptions {
    fn default() -> Self {
        Self {
            config_placement: ConfigPlacement::OnDisk,
            host_only_intent: false,
            data_init: DataInitMode::Fresh,
            force: false,
            host_config_dir: None,
            intent_log_dir: None,
            io_align: 0,
        }
    }
}

impl CreateOptions {
    /// Effective pool-wide parity write-intent placement:
    /// - [`IntentPlacement::Host`] when `config_placement == ConfigPlacement::Host`,
    ///   `host_only_intent == true`, or `intent_log_dir.is_some()`,
    /// - [`IntentPlacement::OnDisk`] otherwise (same-disk `8 MiB` GPT Partition 3).
    pub fn effective_intent_placement(&self) -> IntentPlacement {
        if self.config_placement == ConfigPlacement::Host
            || self.host_only_intent
            || self.intent_log_dir.is_some()
        {
            IntentPlacement::Host
        } else {
            IntentPlacement::OnDisk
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
    /// Bytes allocated on this parity disk for ferraid Partition 3 write-intent
    /// log (`0` for data disks or when `intent_placement == IntentPlacement::Host`).
    pub intent_bytes: u64,
}

/// What [`CreatePoolOp`] / `format_pool_with_options` built, for the CLI to
/// print (these functions print nothing themselves).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FormatReport {
    pub array_guid: Guid,
    pub config_placement: ConfigPlacement,
    pub intent_placement: IntentPlacement,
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

/// Planned on-disk layout for one target member (`ZeroTouch` vs `GptFormat`).
pub(crate) enum PlannedMemberLayout {
    ZeroTouch(ZeroTouchMember),
    GptFormat(PlannedGptMember),
}

/// Compute effective usable bytes for a [`ZeroTouchMember`].
///
/// Only `MemberRole::Parity` is rounded down to `io_align` (matching
/// `ArrayMeta::validate`). `MemberRole::Data` records the exact partition size
/// in metadata (parity zero-extends up to `parity_cover`), while boot-time ublk
/// vdev attachment exposes `align_down(usable_bytes, meta.io_align)` and logs a
/// warning if any unaligned tail bytes are hidden.
fn zero_touch_usable_bytes(raw: u64, role: MemberRole, io_align: u64) -> Result<u64> {
    let aligned = if role == MemberRole::Parity {
        raw - (raw % io_align)
    } else {
        raw
    };
    ensure!(
        aligned > 0,
        "member usable capacity ({raw} bytes) is smaller than pool io_align ({io_align} bytes)"
    );
    Ok(aligned)
}

impl PlannedMemberLayout {
    pub(crate) fn usable_bytes_aligned(&self, role: MemberRole, io_align: u64) -> Result<u64> {
        match self {
            Self::ZeroTouch(z) => zero_touch_usable_bytes(z.usable_bytes, role, io_align),
            Self::GptFormat(p) => {
                let aligned = if role == MemberRole::Parity {
                    p.usable_bytes - (p.usable_bytes % io_align)
                } else {
                    p.usable_bytes
                };
                ensure!(
                    aligned > 0,
                    "member usable capacity ({} bytes) is smaller than pool io_align ({io_align} bytes)",
                    p.usable_bytes
                );
                Ok(aligned)
            }
        }
    }

    pub(crate) fn staged_member_meta(
        &self,
        role: MemberRole,
        slot: u8,
        io_align: u64,
    ) -> Result<MemberMeta> {
        let usable_bytes = self.usable_bytes_aligned(role, io_align)?;
        let (part_uuid, meta_part_uuid, intent_part_uuid) = match self {
            Self::ZeroTouch(z) => (z.part_uuid, None, None),
            Self::GptFormat(p) => (p.payload_part_uuid, p.meta_part_uuid, p.intent_part_uuid),
        };
        build_member_meta(
            role,
            slot,
            part_uuid,
            usable_bytes,
            meta_part_uuid,
            intent_part_uuid,
        )
    }

    pub(crate) fn planned_intent_len(&self) -> u64 {
        match self {
            Self::ZeroTouch(_) => 0,
            Self::GptFormat(p) => p.intent_len,
        }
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
/// node `ReadWrite` when on-disk config placement requires whole disks;
/// [`plan_member_targets`] re-validates `backing.is_partition()` on the opened
/// fd to prevent path-vs-fd TOCTOU drift.
pub(crate) fn open_exclusive_members(
    targets: &[(MemberRole, String, &Path)],
    config_placement: ConfigPlacement,
    data_init: DataInitMode,
) -> Result<Vec<AnyExclusiveBacking>> {
    let mut out = Vec::with_capacity(targets.len());
    let has_disk_config = config_placement.has_disk_config();
    for (role, label, path) in targets {
        let rname = role_name(*role);
        let adopt_role = *role == MemberRole::Data && data_init == DataInitMode::Adopt;
        let is_part = is_block_partition(path);
        if is_part {
            ensure_partition_leaf_allowed(path, label, config_placement, has_disk_config, false)?;
        }
        let zero_touch = adopt_role || (!has_disk_config && is_part);
        let ctx = || {
            format!(
                "pre-flight check failed for {rname} disk {label} ({})",
                path.display()
            )
        };
        let opened: AnyExclusiveBacking = if zero_touch {
            open_exclusive_backing::<ReadOnly>(path)
                .with_context(ctx)?
                .into()
        } else {
            open_exclusive_backing::<ReadWrite>(path)
                .with_context(ctx)?
                .into()
        };
        out.push(opened);
    }
    Ok(out)
}

fn fresh_data_gpt_impact_detail(has_config: bool) -> String {
    if has_config {
        "fresh data disk will be formatted with a new GPT table \
         (payload partition + 1 MiB Ferraid metadata partition)"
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
/// called by both `CreatePoolOp` (`allow_adopt_preview = true`) and
/// `AddDisksOp` (`allow_adopt_preview = false`) in `preview()` and `apply()`.
pub(crate) fn plan_member_targets(
    targets: &[MemberTargetInput<'_>],
    config_placement: ConfigPlacement,
    intent_placement: IntentPlacement,
    data_init: DataInitMode,
    force: bool,
    pool_name: &str,
    allow_adopt_preview: bool,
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

    let has_disk_config = config_placement.has_disk_config();
    let has_disk_intent = intent_placement.has_disk_intent();
    let plan_layout = |t: &MemberTargetInput<'_>, adopt: bool| {
        if adopt || (!has_disk_config && t.backing.is_partition()) {
            probe_zero_touch_member(t.path, t.backing).map(PlannedMemberLayout::ZeroTouch)
        } else {
            plan_gpt_member(
                t.path,
                t.backing,
                t.role,
                has_disk_config,
                has_disk_intent,
                pool_name,
            )
            .map(PlannedMemberLayout::GptFormat)
        }
    };

    for t in targets {
        let rname = role_name(t.role);
        if t.backing.is_partition() {
            ensure_partition_leaf_allowed(
                t.path,
                &t.label,
                config_placement,
                has_disk_config,
                has_disk_intent,
            )?;
        }

        let target_role = match t.role {
            MemberRole::Data => TargetRole::DataAdd,
            MemberRole::Parity => TargetRole::Parity,
        };
        let adopt_explicit = t.role == MemberRole::Data && data_init == DataInitMode::Adopt;

        let insp = inspect_backing(t.path, t.backing)
            .with_context(|| format!("inspect {rname} disk {} ({})", t.label, t.path.display()))?;
        max_logical_bs = max_logical_bs.max(u64::from(insp.identity.logical_bs));

        let is_unflagged_non_blank_data =
            !adopt_explicit && !force && !insp.summary.is_blank && t.role == MemberRole::Data;
        let can_try_adopt_preview = allow_adopt_preview
            && is_unflagged_non_blank_data
            && insp.summary.is_adoptable_existing();

        let force_preview_assessment = || {
            assess_target_policy(
                &insp,
                target_role,
                PreflightOpts {
                    adopt: false,
                    force: true,
                },
            )
        };
        let assessment = assess_target_policy(
            &insp,
            target_role,
            PreflightOpts {
                adopt: adopt_explicit,
                force,
            },
        );
        let orig_outcome = assessment.outcome;
        let (mut target_impacts, mut target_required) =
            if !allow_adopt_preview && is_unflagged_non_blank_data {
                // On `disk add --data` without `--keep-existing-data`, never suggest
                // adoption in preview: always surface ForeignSignature impacts and
                // require `--force` alongside `DestroysData`.
                let fb = force_preview_assessment();
                (fb.impacts, fb.required)
            } else {
                (assessment.impacts, assessment.required)
            };

        let (layout, pushes_destroys) = if adopt_explicit {
            if orig_outcome.is_err() {
                (None, false)
            } else {
                let l = plan_layout(t, true)
                    .with_context(|| format!("{} ({})", t.label, t.path.display()))?;
                (Some(l), false)
            }
        } else if can_try_adopt_preview {
            // Unflagged preview on adoptable existing data: try adopt first so
            // existing GPT/partition disks show exact payload size without
            // `DestroysData`. Only a typed `NotAdoptableError` falls back to
            // fresh planning, replacing `AdoptsExistingData`/`required.adopt`
            // with `ForeignSignature` + `required.force` + `DestroysData`.
            match plan_layout(t, true) {
                Ok(l) => (Some(l), false),
                Err(e) if e.downcast_ref::<NotAdoptableError>().is_some() => {
                    let fb = force_preview_assessment();
                    target_impacts = fb.impacts;
                    target_required = fb.required;
                    let l = plan_layout(t, false)
                        .with_context(|| format!("{} ({})", t.label, t.path.display()))?;
                    (Some(l), !t.backing.is_partition())
                }
                Err(e) => {
                    return Err(e).with_context(|| format!("{} ({})", t.label, t.path.display()));
                }
            }
        } else {
            let l = plan_layout(t, false)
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
                MemberRole::Data => fresh_data_gpt_impact_detail(has_disk_config),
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
    pub(crate) intent_bytes: u64,
    pub(crate) meta_slice: Option<(MetaPartUuid, FileDev)>,
    pub(crate) intent_slice: Option<FileDev>,
    pub(crate) lock: AnyExclusiveBacking,
    pub(crate) wrote_block_gpt: bool,
}

fn build_member_meta(
    role: MemberRole,
    slot: u8,
    part_uuid: PayloadPartUuid,
    usable_bytes: u64,
    meta_part_uuid: Option<MetaPartUuid>,
    intent_part_uuid: Option<IntentPartUuid>,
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
            intent_part_uuid,
        ),
    })
}

/// Commit a `(AnyExclusiveBacking, PlannedMemberLayout)` pair to disk (writing
/// GPT when planned, or keeping zero-touch disks byte-untouched) and return its
/// [`MemberMeta`], optional Partition 2 config slice, optional Partition 3
/// intent slice, and held exclusive lock.
pub(crate) fn commit_planned_member(
    path: &Path,
    role: MemberRole,
    slot: u8,
    io_align: u64,
    opened: AnyExclusiveBacking,
    layout: PlannedMemberLayout,
) -> Result<CommittedMemberDisk> {
    match (opened, layout) {
        (AnyExclusiveBacking::Rw(lock), PlannedMemberLayout::GptFormat(plan)) => {
            let fmt = commit_gpt_member(path, &lock, &plan)?;
            let meta_bytes = fmt.meta_len.unwrap_or(0);
            let intent_bytes = fmt.intent_len.unwrap_or(0);
            let meta_slice = match fmt.meta_slice {
                Some(slice) => {
                    let meta_pu = fmt
                        .meta_part_uuid
                        .context("formatted meta partition slice missing meta_part_uuid")?;
                    Some((meta_pu, slice))
                }
                None => None,
            };
            let usable_bytes = if role == MemberRole::Parity {
                fmt.usable_bytes - (fmt.usable_bytes % io_align)
            } else {
                fmt.usable_bytes
            };
            ensure!(
                usable_bytes > 0,
                "member usable capacity ({} bytes) is smaller than pool io_align ({io_align} bytes)",
                fmt.usable_bytes
            );
            let member = build_member_meta(
                role,
                slot,
                fmt.part_uuid,
                usable_bytes,
                fmt.meta_part_uuid,
                fmt.intent_part_uuid,
            )?;
            Ok(CommittedMemberDisk {
                member,
                meta_bytes,
                intent_bytes,
                meta_slice,
                intent_slice: fmt.intent_slice,
                lock: lock.into(),
                wrote_block_gpt: fmt.wrote_block_gpt,
            })
        }
        (AnyExclusiveBacking::Ro(lock), PlannedMemberLayout::ZeroTouch(probed)) => {
            let usable_bytes = zero_touch_usable_bytes(probed.usable_bytes, role, io_align)?;
            let member = build_member_meta(role, slot, probed.part_uuid, usable_bytes, None, None)?;
            Ok(CommittedMemberDisk {
                member,
                meta_bytes: 0,
                intent_bytes: 0,
                meta_slice: None,
                intent_slice: None,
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
    pub region_size: u64,
    pub opts: &'a CreateOptions,
}

/// Verify that a parity member's on-disk GPT Partition 3 write-intent slice
/// (`intent_len`) can hold the required intent log for `(region_size, parity_cover)`.
pub(crate) fn check_planned_on_disk_intent_len(
    label: &str,
    path: &Path,
    intent_len: u64,
    req_intent_len: u64,
    region_size: u64,
    parity_cover: u64,
    create_hint: bool,
) -> Result<()> {
    if req_intent_len > intent_len {
        let hint = if create_hint {
            "; increase --region-size or pass --host-only-intent"
        } else {
            ""
        };
        bail!(
            "{label} ({}) on-disk intent partition ({intent_len} bytes) is smaller than required \
             ({req_intent_len} bytes) for region_size={region_size} and parity_cover={parity_cover}{hint}",
            path.display()
        );
    }
    Ok(())
}

/// Format an all-dirty epoch-0 [`IntentLog`] directly onto a freshly committed
/// parity member's same-disk GPT Partition 3 (`intent_slice`).
pub(crate) fn format_committed_on_disk_intent(
    label: &str,
    path: &Path,
    intent_slice: Option<FileDev>,
    array_uuid: [u8; 16],
    part_uuid: PayloadPartUuid,
    region_size: u64,
    parity_cover: u64,
) -> Result<()> {
    let intent_slice = intent_slice.ok_or_else(|| {
        anyhow::anyhow!(
            "internal error: on-disk intent parity {label} ({}) missing Partition 3 slice",
            path.display()
        )
    })?;
    let iparams = intent_params_with_epoch(
        array_uuid,
        *part_uuid.as_bytes(),
        region_size,
        parity_cover,
        0,
    );
    check_planned_on_disk_intent_len(
        label,
        path,
        intent_slice.len_bytes(),
        iparams.device_len_required(),
        region_size,
        parity_cover,
        false,
    )?;
    smol::block_on(format_parity_intent(intent_slice, &iparams))
        .with_context(|| format!("format on-disk intent partition for {label}"))?;
    Ok(())
}

struct PlannedCreate {
    plan: ActionPlan,
    planned: PlannedTargets,
    effective_io_align: u32,
    parity_cover: u64,
    host_dir: PathBuf,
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
    let pool_name = PoolName::new(op.name).context("invalid pool name")?;
    let host_dir = resolve_host_config_dir(op.opts.host_config_dir.as_deref());
    if let Some(existing_guid) = find_host_pool_name_collision(&host_dir, &pool_name, None) {
        bail!(
            "a local pool named '{}' already exists (guid {existing_guid})",
            op.name
        );
    }

    let layout = ArrayLayout::new(op.region_size, op.data.len() as u32, op.parity.len() as u32)
        .context("invalid geometry")?;

    let intent_placement = op.opts.effective_intent_placement();
    let planned = plan_member_targets(
        targets,
        op.opts.config_placement,
        intent_placement,
        op.opts.data_init,
        op.opts.force,
        op.name,
        true,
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
                && u64::from(a) <= op.region_size
        })
        .ok_or_else(|| {
            anyhow::anyhow!(
                "effective io_align ({effective_io_align_u64}) must be a power of two in \
                 {MIN_IO_ALIGN}..={MAX_IO_ALIGN} and <= region_size ({})",
                op.region_size
            )
        })?;
    let io_align_u64 = u64::from(effective_io_align);

    let all_planned = planned.layouts.iter().all(Option::is_some);
    let parity_cover = if all_planned {
        let data_usables: Vec<u64> = targets
            .iter()
            .zip(&planned.layouts)
            .filter(|(t, _)| t.role == MemberRole::Data)
            .map(|(t, l)| {
                l.as_ref()
                    .expect("all_planned")
                    .usable_bytes_aligned(t.role, io_align_u64)
            })
            .collect::<Result<Vec<_>>>()?;
        let pc = layout.required_parity_len_aligned(data_usables, io_align_u64);
        let req_intent_len =
            intent_params_with_epoch([0; 16], [0; 16], op.region_size, pc, 0).device_len_required();
        for (idx, (t, l)) in targets
            .iter()
            .zip(&planned.layouts)
            .filter(|(t, _)| t.role == MemberRole::Parity)
            .enumerate()
        {
            let layout_item = l.as_ref().expect("all_planned");
            let usable = layout_item.usable_bytes_aligned(t.role, io_align_u64)?;
            if usable < pc {
                bail!(
                    "parity-{idx} ({}) is too small: {usable} usable bytes < required {pc} bytes",
                    t.path.display()
                );
            }
            if intent_placement.has_disk_intent() {
                check_planned_on_disk_intent_len(
                    &format!("parity-{idx}"),
                    t.path,
                    layout_item.planned_intent_len(),
                    req_intent_len,
                    op.region_size,
                    pc,
                    true,
                )?;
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
    if op.opts.config_placement == ConfigPlacement::Host {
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
        host_dir,
        pool_name,
    })
}

impl<'a> OfflineOp for CreatePoolOp<'a> {
    type Report = FormatReport;

    fn confirm_flags(&self) -> ConfirmFlags {
        ConfirmFlags {
            adopt: self.opts.data_init == DataInitMode::Adopt,
            force: self.opts.force,
            allow_parity_invalidation: false,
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
        let cfg_path = host_config_path_for_pool(Some(&pc.host_dir), array_guid);
        let io_align_u64 = u64::from(pc.effective_io_align);

        let mut staged_members: Vec<MemberMeta> = Vec::with_capacity(specs.len());
        for (s, layout) in specs.iter().zip(&pc.planned.layouts) {
            let layout = layout
                .as_ref()
                .expect("verified Ok in enforce_planned_targets");
            staged_members.push(layout.staged_member_meta(s.role, s.idx as u8, io_align_u64)?);
        }
        let mut meta = ArrayMeta {
            format_version: ARRAY_META_FORMAT_VERSION,
            config_placement: self.opts.config_placement,
            array_guid: pool_guid,
            array_name: pc.pool_name,
            region_size: self.region_size,
            io_align: pc.effective_io_align,
            members: staged_members,
        };
        meta.validate().context("generated config invalid")?;

        let intent_placement = self.opts.effective_intent_placement();
        let mut staging = HostFileStaging::new();
        let host_dev = staging.stage_config_img(&cfg_path)?;
        let mut preopened_host_intents: Vec<(ferraid_core::intent::IntentParams, FileDev)> =
            Vec::new();

        if intent_placement == IntentPlacement::Host {
            let intent_dir =
                effective_intent_dir(self.opts.intent_log_dir.as_deref(), Some(&pc.host_dir));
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
                preopened_host_intents.push((iparams, idev));
            }
        }

        // ---- Commit member GPT layouts & collect replica handles ----
        let mut members: Vec<MemberMeta> = Vec::with_capacity(specs.len());
        let mut report_disks: Vec<FormatDiskReport> = Vec::with_capacity(specs.len());
        let mut mirror_replicas: Vec<(FileDev, ReplicaId)> = Vec::new();
        let mut held_locks: Vec<AnyExclusiveBacking> = Vec::new();
        let mut wrote_block_gpt = false;

        for ((s, open_handle), layout) in specs.into_iter().zip(opened).zip(pc.planned.layouts) {
            let layout = layout.expect("verified Ok in enforce_planned_targets");
            let committed = commit_planned_member(
                s.path,
                s.role,
                s.idx as u8,
                io_align_u64,
                open_handle,
                layout,
            )
            .with_context(|| format!("format member {} ({})", s.label, s.path.display()))?;
            wrote_block_gpt |= committed.wrote_block_gpt;
            report_disks.push(FormatDiskReport {
                label: s.label.clone(),
                guid: committed.member.part_uuid.as_guid(),
                path: s.path.to_path_buf(),
                role: s.role,
                usable_bytes: committed.member.usable_bytes,
                meta_bytes: committed.meta_bytes,
                intent_bytes: committed.intent_bytes,
            });
            if let Some((meta_pu, meta_slice)) = committed.meta_slice {
                mirror_replicas.push((meta_slice, ReplicaId::Disk(meta_pu)));
            }
            if intent_placement == IntentPlacement::OnDisk && s.role == MemberRole::Parity {
                format_committed_on_disk_intent(
                    &s.label,
                    s.path,
                    committed.intent_slice,
                    *array_guid.as_bytes(),
                    committed.member.part_uuid,
                    self.region_size,
                    pc.parity_cover,
                )?;
            }
            members.push(committed.member);
            held_locks.push(committed.lock);
        }

        meta.members = members;
        meta.validate().context("generated config invalid (bug)")?;

        mirror_replicas.push((host_dev, ReplicaId::Host(0)));
        for (iparams, idev) in preopened_host_intents {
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
                "SingleConfigCopy: config placement '{}' with P={} parity has only {total_copies} config.img copy (omit --host-only-config for on-disk Partition 2 redundancy)",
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
            intent_placement,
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
    region_size: u64,
    opts: &CreateOptions,
) -> Result<FormatReport> {
    CreatePoolOp {
        name,
        data,
        parity,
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
    use ferraid_datapath::disk::gpt::{
        DEFAULT_INTENT_PARTITION_BYTES, DEFAULT_META_PARTITION_BYTES,
    };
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
    const REGION: u64 = 64 << 10;

    fn setup(dir: &tempfile::TempDir) -> (Vec<PathBuf>, Vec<PathBuf>, CreateOptions) {
        let d0 = dir.path().join("data0.img");
        let d1 = dir.path().join("data1.img");
        let p0 = dir.path().join("parity0.img");
        for p in [&d0, &d1, &p0] {
            make_disk(p, DISK_LEN);
        }
        let opts = CreateOptions {
            host_config_dir: Some(dir.path().join("pools")),
            ..Default::default()
        };
        (vec![d0, d1], vec![p0], opts)
    }

    #[test]
    fn on_disk_placement_symmetric_create_and_reopen_via_data_p2_configs() {
        let dir = tempdir();
        let (data, parity, opts) = setup(&dir);
        let pools_dir = opts.host_config_dir.clone().unwrap();

        let rep = format_pool_with_options("tank", &data, &parity, REGION, &opts).unwrap();
        assert_eq!(rep.config_placement, ConfigPlacement::OnDisk);
        assert_eq!(rep.intent_placement, IntentPlacement::OnDisk);
        assert_eq!(rep.config_redundancy_warning, None);
        assert_eq!(rep.disks.len(), 3);
        assert_eq!(rep.disks[0].label, "data-0");
        assert_eq!(rep.disks[1].label, "data-1");
        assert_eq!(rep.disks[2].label, "parity-0");
        assert_eq!(rep.disks[0].meta_bytes, DEFAULT_META_PARTITION_BYTES);
        assert_eq!(rep.disks[1].meta_bytes, DEFAULT_META_PARTITION_BYTES);
        assert_eq!(rep.disks[2].meta_bytes, DEFAULT_META_PARTITION_BYTES);
        assert_eq!(rep.disks[0].intent_bytes, 0);
        assert_eq!(rep.disks[1].intent_bytes, 0);
        assert_eq!(rep.disks[2].intent_bytes, DEFAULT_INTENT_PARTITION_BYTES);
        assert_eq!(
            rep.disks[0].usable_bytes, rep.disks[2].usable_bytes,
            "equal-sized symmetric GPT data & parity P1 must match to the byte"
        );
        // 20 MiB - (2 MiB GPT alignment + 1 MiB P2 + 8 MiB symmetric P3/slack) = 9 MiB.
        assert_eq!(rep.disks[0].usable_bytes, 9 << 20);
        assert_eq!(rep.parity_cover, 9 << 20);
        assert_eq!(rep.regions_to_sync, (9 << 20) / REGION);

        // Data members carry P1 + 1 MiB P2 (with 8 MiB slack); parity carries P1 + 1 MiB P2 + 8 MiB P3.
        let mut p2_devs = Vec::new();
        for (i, path) in data.iter().chain(parity.iter()).enumerate() {
            let layout = find_member_gpt_layout(path).unwrap().expect("member GPT");
            let is_parity = i >= 2;
            assert_eq!(layout.partition_count, if is_parity { 3 } else { 2 });
            assert_eq!(layout.payload_len, rep.disks[i].usable_bytes);
            assert_eq!(layout.payload_is_ferraid_parity, is_parity);
            assert_eq!(layout.payload_part_uuid.as_guid(), rep.disks[i].guid);
            assert_eq!(layout.meta_len, Some(DEFAULT_META_PARTITION_BYTES));
            if is_parity {
                assert_eq!(layout.intent_len, Some(DEFAULT_INTENT_PARTITION_BYTES));
                assert!(layout.intent_part_uuid.is_some());
            } else {
                assert_eq!(layout.intent_len, None);
                assert!(layout.intent_part_uuid.is_none());
            }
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
        assert_eq!(meta.config_placement, ConfigPlacement::OnDisk);
        assert_eq!(meta.intent_placement(), IntentPlacement::OnDisk);
        assert_eq!(meta.members.len(), 3);
        assert!(meta.members.iter().all(|m| m.has_config()));
        let p0_meta = meta
            .members
            .iter()
            .find(|m| m.role() == MemberRole::Parity)
            .unwrap();
        let p0_layout = find_member_gpt_layout(&parity[0]).unwrap().unwrap();
        assert_eq!(p0_meta.intent_part_uuid(), p0_layout.intent_part_uuid);

        // Verify parity same-disk GPT Partition 3 carries ALL-DIRTY epoch-0 intent log
        // AND zero host intent_*.img files were created!
        let p0_guid = rep.disks[2].guid;
        let p0_ipath = pool_intent_path(&pools_dir, &rep.array_guid.to_hex(), &p0_guid.to_hex());
        assert!(
            !p0_ipath.exists(),
            "OnDisk intent pool must not create host intent file {}",
            p0_ipath.display()
        );
        let p0_fdev = FileDev::open(&parity[0], false).unwrap();
        let p0_idev = p0_fdev
            .slice(
                p0_layout.intent_start.unwrap(),
                p0_layout.intent_len.unwrap(),
            )
            .unwrap();
        let intent = smol::block_on(open_parity_intent(
            p0_idev,
            *rep.array_guid.as_bytes(),
            None,
        ))
        .unwrap()
        .expect("valid same-disk parity intent log");
        assert_eq!(intent.params().parity_epoch(), 0);
        assert!(!intent.was_clean_shutdown());
        assert_eq!(intent.dirty_regions().len() as u64, rep.regions_to_sync);

        // Host config.img exists and verifies.
        let cfg_path = host_config_path(&pools_dir.join(rep.array_guid.to_hex()));
        let env = read_verified_config_img(&cfg_path).expect("valid host config.img");
        assert_eq!(env.seqno, 1);
        assert_eq!(env.meta.config_placement, ConfigPlacement::OnDisk);

        // Boots cleanly through coordinator!
        let mut devs = data;
        devs.extend(parity);
        let attached = crate::test_support::AttachedSet::new(&devs);
        let mut start_opts = ferraid_datapath::coordinator::StartOptions::for_pool("tank");
        start_opts.host_config_dir = Some(pools_dir.clone());
        start_opts.scan = attached.scan();
        let boot = ferraid_datapath::coordinator::spawn_with_options(start_opts).unwrap();
        let outcome = boot.waiter.wait().unwrap();
        assert!(!outcome.was_clean);
        assert_eq!(outcome.recovered_regions, rep.regions_to_sync);
        boot.handle.settle().unwrap();
        boot.handle.shutdown();
        boot.join.join().unwrap().unwrap();

        // Confirm zero host intent_*.img files exist even after boot, recovery, and settle!
        let host_intents: Vec<_> = std::fs::read_dir(pools_dir.join(rep.array_guid.to_hex()))
            .unwrap()
            .flatten()
            .filter(|e| {
                e.file_name()
                    .to_str()
                    .is_some_and(|n| n.starts_with("intent_") && n.ends_with(".img"))
            })
            .collect();
        assert!(
            host_intents.is_empty(),
            "OnDisk intent pool must never create host intent_*.img files: {host_intents:?}"
        );
    }

    #[test]
    fn gpt_keep_existing_data_is_strictly_zero_touch_under_on_disk() {
        let dir = tempdir();
        let pools_dir = dir.path().join("pools");
        let d0 = dir.path().join("d0.img");
        let p0 = dir.path().join("p0.img");
        // d0 = 24 MiB with existing 4 MiB Partition 1 + XFS magic.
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
        let d0_digest_before = file_digest(&d0);

        // Undersized parity (4 MiB -> P1 = 1 MiB < d0 P1 = 4 MiB) MUST fail BEFORE modifying d0!
        let small_p0 = dir.path().join("small_p0.img");
        make_disk(&small_p0, 4 << 20);
        let err = format_pool_with_options(
            "adopted",
            std::slice::from_ref(&d0),
            std::slice::from_ref(&small_p0),
            REGION,
            &CreateOptions {
                config_placement: ConfigPlacement::OnDisk,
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

        // Properly sized parity (24 MiB -> P1 = 21 MiB >= 4 MiB) succeeds with ZERO writes to d0!
        let rep = format_pool_with_options(
            "adopted",
            std::slice::from_ref(&d0),
            std::slice::from_ref(&p0),
            REGION,
            &CreateOptions {
                config_placement: ConfigPlacement::OnDisk,
                data_init: DataInitMode::Adopt,
                host_config_dir: Some(pools_dir.clone()),
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(rep.disks[0].usable_bytes, p1_len);
        assert_eq!(
            rep.disks[0].meta_bytes, 0,
            "Option 3B: adopted data disk must be strictly zero-touch (no Partition 2)"
        );
        assert_eq!(
            rep.disks[1].meta_bytes, DEFAULT_META_PARTITION_BYTES,
            "fresh parity disk under OnDisk still carries Partition 2"
        );
        assert_eq!(
            file_digest(&d0),
            d0_digest_before,
            "adopted data disk must remain byte-for-byte identical after create"
        );

        // Verify DiskGUID and Partition 1 entry remain completely untouched.
        let df = File::open(&d0).unwrap();
        let layout = find_member_gpt_layout(&d0).unwrap().unwrap();
        assert_eq!(layout.disk_guid, orig_disk_guid);
        assert_eq!(layout.partition_count, 1);
        assert_eq!(layout.meta_part_uuid, None);
        assert_eq!(layout.payload_part_uuid.to_string(), orig_p1_uuid);
        assert_eq!(layout.payload_start, p1_start);
        assert_eq!(layout.payload_len, p1_len);
        let mut p1_entry_after = [0u8; 128];
        df.read_exact_at(&mut p1_entry_after, 1024).unwrap();
        assert_eq!(p1_entry_after, p1_entry_before);

        // Verify Partition 1 UUID recorded with meta_part_uuid = None in host config.img.
        let cfg_path = host_config_path(&pools_dir.join(rep.array_guid.to_hex()));
        let env = read_verified_config_img(&cfg_path).unwrap();
        assert_eq!(env.meta.members[0].part_uuid.to_string(), orig_p1_uuid);
        assert_eq!(env.meta.members[0].meta_part_uuid, None);
        assert!(env.meta.members[1].meta_part_uuid.is_some());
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
            REGION,
            &CreateOptions {
                config_placement: ConfigPlacement::OnDisk,
                data_init: DataInitMode::Adopt,
                host_config_dir: Some(dir.path().join("pools")),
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
        // 1. `--intent-log-dir <dir>` selects `IntentPlacement::Host` with P1 + 1 MiB P2 (no P3)
        //    and creates host `intent_*.img` in the custom directory.
        let dir = tempdir();
        let (data, parity, mut opts) = setup(&dir);
        let intent_dir = dir.path().join("nvme_intents");
        opts.intent_log_dir = Some(intent_dir.clone());

        let rep = format_pool_with_options("extint", &data, &parity, REGION, &opts).unwrap();
        assert_eq!(rep.config_placement, ConfigPlacement::OnDisk);
        assert_eq!(rep.intent_placement, IntentPlacement::Host);
        assert_eq!(rep.disks[0].usable_bytes, 17 << 20);
        assert_eq!(rep.disks[2].usable_bytes, 17 << 20);
        assert_eq!(rep.disks[2].intent_bytes, 0);
        let p0_layout = find_member_gpt_layout(&parity[0]).unwrap().unwrap();
        assert_eq!(p0_layout.partition_count, 2);
        assert_eq!(p0_layout.intent_len, None);
        assert_eq!(p0_layout.intent_part_uuid, None);
        let p0_guid = rep.disks[2].guid;
        let ipath = pool_intent_path(&intent_dir, &rep.array_guid.to_hex(), &p0_guid.to_hex());
        assert!(ipath.is_file(), "external intent file must be created");
        let idev = FileDev::open(&ipath, false).unwrap();
        let intent = smol::block_on(open_parity_intent(idev, *rep.array_guid.as_bytes(), None))
            .unwrap()
            .expect("valid external intent log");
        assert_eq!(intent.dirty_regions().len() as u64, rep.regions_to_sync);

        // 2. `--host-only-intent` (without `--intent-log-dir`) also selects `IntentPlacement::Host`,
        //    formats P1 + 1 MiB P2 (no P3), and creates host `intent_*.img` inside `host_config_dir`.
        let dir2 = tempdir();
        let (data2, parity2, mut opts2) = setup(&dir2);
        let pools_dir2 = opts2.host_config_dir.clone().unwrap();
        opts2.host_only_intent = true;

        let rep2 = format_pool_with_options("hostint", &data2, &parity2, REGION, &opts2).unwrap();
        assert_eq!(rep2.config_placement, ConfigPlacement::OnDisk);
        assert_eq!(rep2.intent_placement, IntentPlacement::Host);
        assert_eq!(rep2.disks[0].usable_bytes, 17 << 20);
        assert_eq!(rep2.disks[2].usable_bytes, 17 << 20);
        assert_eq!(rep2.disks[2].intent_bytes, 0);
        let p0_layout2 = find_member_gpt_layout(&parity2[0]).unwrap().unwrap();
        assert_eq!(p0_layout2.partition_count, 2);
        assert_eq!(p0_layout2.intent_len, None);
        let ipath2 = pool_intent_path(
            &pools_dir2,
            &rep2.array_guid.to_hex(),
            &rep2.disks[2].guid.to_hex(),
        );
        assert!(
            ipath2.is_file(),
            "host intent file must be created in pools dir"
        );
        let intent2 = smol::block_on(open_parity_intent(
            FileDev::open(&ipath2, false).unwrap(),
            *rep2.array_guid.as_bytes(),
            None,
        ))
        .unwrap()
        .expect("valid host-only intent log");
        assert_eq!(intent2.dirty_regions().len() as u64, rep2.regions_to_sync);
    }

    #[test]
    fn partition_leaf_targets_require_host_only_config_and_effective_intent_placement_rules() {
        // Effective intent placement matrix.
        assert_eq!(
            CreateOptions::default().effective_intent_placement(),
            IntentPlacement::OnDisk
        );
        assert_eq!(
            CreateOptions {
                host_only_intent: true,
                ..Default::default()
            }
            .effective_intent_placement(),
            IntentPlacement::Host
        );
        assert_eq!(
            CreateOptions {
                intent_log_dir: Some(PathBuf::from("/tmp/intents")),
                ..Default::default()
            }
            .effective_intent_placement(),
            IntentPlacement::Host
        );
        assert_eq!(
            CreateOptions {
                config_placement: ConfigPlacement::Host,
                ..Default::default()
            }
            .effective_intent_placement(),
            IntentPlacement::Host
        );

        // Partition-leaf guard rejects OnDisk (regardless of role/data_init) and allows Host.
        let part = Path::new("/dev/sda2");
        let err =
            ensure_partition_leaf_allowed(part, "data-0", ConfigPlacement::OnDisk, true, false)
                .unwrap_err();
        let msg = format!("{err:#}");
        assert!(
            msg.contains("kernel partition node") && msg.contains("--host-only-config"),
            "unexpected partition-leaf refusal message: {msg}"
        );
        ensure_partition_leaf_allowed(part, "data-0", ConfigPlacement::Host, false, false).unwrap();
    }

    #[test]
    fn host_config_placement_is_zero_touch_and_emits_single_copy_warning() {
        let dir = tempdir();
        let pools_dir = dir.path().join("pools");
        let custom_meta = dir.path().join("custom_meta");

        // ConfigPlacement::Host + Adopt on existing GPT data disk: zero writes on data disk,
        // no Partition 2 on parity disk, and SingleConfigCopy warning.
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
            REGION,
            &CreateOptions {
                config_placement: ConfigPlacement::Host,
                data_init: DataInitMode::Adopt,
                host_config_dir: Some(pools_dir.clone()),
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

        let host_cfg = pools_dir
            .join(rep.array_guid.to_hex())
            .join(CONFIG_IMG_FILENAME);
        assert_eq!(
            FileDev::open(&host_cfg, false).unwrap().len_bytes(),
            CONFIG_MIN_BYTES
        );
        assert!(read_verified_config_img(&host_cfg).is_some());
    }

    #[test]
    fn create_rejects_missing_tiny_duplicate_locked_and_existing_ferraid() {
        let dir = tempdir();
        let (data, parity, opts) = setup(&dir);

        // Missing disk
        let mut missing = data.clone();
        missing[0] = dir.path().join("nope.img");
        assert!(format_pool_with_options("t", &missing, &parity, REGION, &opts).is_err());

        // Tiny data disk (< 3 MiB usable + overhead)
        let tiny = dir.path().join("tiny.img");
        make_disk(&tiny, 2 << 20);
        assert!(format_pool_with_options("t", &[tiny], &parity, REGION, &opts).is_err());

        // Undersized parity (19 MiB -> P1 = 17 MiB < 18 MiB)
        let small_p = dir.path().join("small_p.img");
        make_disk(&small_p, 19 << 20);
        let err = format_pool_with_options("t", &data, &[small_p], REGION, &opts).unwrap_err();
        assert!(format!("{err:#}").contains("too small"), "got: {err:#}");

        // Duplicate devices (via symlink)
        let link = dir.path().join("d0_link.img");
        std::os::unix::fs::symlink(&data[0], &link).unwrap();
        let err = format_pool_with_options("dup", &[data[0].clone(), link], &parity, REGION, &opts)
            .unwrap_err();
        assert!(
            format!("{err:#}").contains("duplicate device"),
            "got: {err:#}"
        );

        // Flocked device
        {
            let _held = FileDev::open_locked(&data[0]).unwrap();
            let err = format_pool_with_options("lck", &data, &parity, REGION, &opts).unwrap_err();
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
        format_pool_with_options("first", &data, &parity, REGION, &opts).unwrap();
        let fresh_d = dir.path().join("fresh_d.img");
        let fresh_p = dir.path().join("fresh_p.img");
        make_disk(&fresh_d, DISK_LEN);
        make_disk(&fresh_p, DISK_LEN);

        let err = format_pool_with_options(
            "re-d",
            &[fresh_d.clone(), data[0].clone()],
            std::slice::from_ref(&fresh_p),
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
            host_config_dir: Some(dir.path().join("pools")),
            ..Default::default()
        };
        let err = format_pool_with_options(
            "too-many-p",
            &[d0.clone(), d1.clone()],
            &parity,
            REGION,
            &opts,
        )
        .unwrap_err();
        assert!(
            format!("{err:#}").contains("too many parity disks (4 > max 3)"),
            "got: {err:#}"
        );

        let rep =
            format_pool_with_options("p3-ok", &[d0, d1], &parity[..3], REGION, &opts).unwrap();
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
    fn host_only_create_and_adopt_io_align_defaults_and_zero_touch_alignment() {
        let dir = tempdir();
        let d0 = dir.path().join("d0.img");
        let p0 = dir.path().join("p0.img");
        let host_a = dir.path().join("host-a");
        make_disk(&d0, DISK_LEN);
        make_disk(&p0, DISK_LEN);

        // Fresh default: io_align == 4096.
        let fresh_opts = CreateOptions {
            config_placement: ConfigPlacement::Host,
            data_init: DataInitMode::Fresh,
            host_config_dir: Some(host_a.clone()),
            ..Default::default()
        };
        let fresh_rep = format_pool_with_options(
            "host-one",
            std::slice::from_ref(&d0),
            std::slice::from_ref(&p0),
            REGION,
            &fresh_opts,
        )
        .unwrap();
        let fresh_cfg = read_verified_config_img(&host_config_path(
            &host_a.join(fresh_rep.array_guid.to_hex()),
        ))
        .unwrap();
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
            host_config_dir: Some(adopt_host.clone()),
            ..Default::default()
        };
        let adopt_rep = format_pool_with_options(
            "adopt-512",
            std::slice::from_ref(&ad0),
            std::slice::from_ref(&ap0),
            REGION,
            &adopt_opts,
        )
        .unwrap();
        let adopt_cfg = read_verified_config_img(&host_config_path(
            &adopt_host.join(adopt_rep.array_guid.to_hex()),
        ))
        .unwrap();
        assert_eq!(adopt_cfg.meta.io_align, 512);

        // ZeroTouch + explicit io_align > 4096: adopted Data keeps its exact
        // partition length (4 MiB + 4096 B, zero tail truncation!), while
        // parity_cover rounds up to 64 KiB (4 MiB + 64 KiB) and ZeroTouch
        // Parity rounds down to 64 KiB (4 MiB).
        let hd0 = dir.path().join("hi_align_d0.img");
        let hp0 = dir.path().join("hi_align_p0.img");
        make_disk(&hd0, DISK_LEN);
        make_disk(&hp0, DISK_LEN);
        let hi_first_lba = (1 << 20) / 512;
        let hi_last_lba = ((5 << 20) + 4096) / 512 - 1;
        write_test_gpt_p1(&hd0, DISK_LEN, hi_first_lba, hi_last_lba, 0, "hi-align-d0");
        let hi_host = dir.path().join("host-hi-align");
        let hi_rep = format_pool_with_options(
            "adopt-64k",
            std::slice::from_ref(&hd0),
            std::slice::from_ref(&hp0),
            REGION,
            &CreateOptions {
                config_placement: ConfigPlacement::OnDisk,
                data_init: DataInitMode::Adopt,
                host_config_dir: Some(hi_host.clone()),
                io_align: 65536,
                ..Default::default()
            },
        )
        .unwrap();
        let expected_data_len = (4 << 20) + 4096;
        let expected_pcover = (4 << 20) + (64 << 10);
        assert_eq!(hi_rep.disks[0].usable_bytes, expected_data_len);
        assert_eq!(hi_rep.parity_cover, expected_pcover);
        let hi_cfg =
            read_verified_config_img(&host_config_path(&hi_host.join(hi_rep.array_guid.to_hex())))
                .unwrap();
        assert_eq!(hi_cfg.meta.io_align, 65536);
        assert_eq!(hi_cfg.meta.members[0].usable_bytes, expected_data_len);
        assert_eq!(
            zero_touch_usable_bytes(expected_data_len, MemberRole::Data, 65536).unwrap(),
            expected_data_len
        );
        assert_eq!(
            zero_touch_usable_bytes(expected_data_len, MemberRole::Parity, 65536).unwrap(),
            4 << 20
        );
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
        opts.host_config_dir = Some(blocked_host);
        let host_err =
            format_pool_with_options("unwritable-host", &data, &parity, REGION, &opts).unwrap_err();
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
        opts.host_config_dir = Some(good_host.clone());
        opts.intent_log_dir = Some(blocked_intent);
        let intent_err =
            format_pool_with_options("unwritable-intent", &data, &parity, REGION, &opts)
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
            format_pool_with_options("../bad", &data, &parity, REGION, &opts).unwrap_err();
        assert!(
            format!("{bad_name_err:#}").contains("invalid pool name"),
            "expected invalid pool name error, got: {bad_name_err:#}"
        );
        format_pool_with_options("dupname", &data, &parity, REGION, &opts).unwrap();

        let (data2, parity2, mut opts2) = setup(&dir);
        opts2.host_config_dir = Some(good_host);
        let err = format_pool_with_options("dupname", &data2, &parity2, REGION, &opts2)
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

    #[test]
    fn pool_create_unflagged_preview_preserves_adopt_preview_with_inner_gpt_fstype() {
        let dir = tempdir();
        let d0 = dir.path().join("d0.img");
        let p0 = dir.path().join("p0.img");
        let host_dir = dir.path().join("pools");
        make_disk(&d0, DISK_LEN);
        make_disk(&p0, DISK_LEN);
        let first_lba = (1 << 20) / 512;
        let last_lba = (5 << 20) / 512 - 1;
        write_test_gpt_p1(&d0, DISK_LEN, first_lba, last_lba, 0, "existing-xfs");
        stamp_xfs_magic(&d0, first_lba * 512, &[0x9A; 16]);

        let opts = CreateOptions {
            host_config_dir: Some(host_dir),
            ..Default::default()
        };
        let plan = CreatePoolOp {
            name: "adoptprev",
            data: std::slice::from_ref(&d0),
            parity: std::slice::from_ref(&p0),
            region_size: REGION,
            opts: &opts,
        }
        .preview()
        .unwrap();
        assert!(plan.required_confirmations.adopt);
        assert!(!plan.required_confirmations.force);
        assert!(!plan.required_confirmations.allow_parity_invalidation);
        assert!(
            plan.impacts.iter().any(|i| matches!(
                i,
                PlanImpact::AdoptsExistingData {
                    device,
                    fstype: Some(fs)
                } if device == &d0.display().to_string() && fs == "xfs"
            )),
            "pool create unflagged preview must preserve AdoptsExistingData with inner GPT xfs: {:?}",
            plan.impacts
        );
        assert!(
            !plan.impacts.iter().any(|i| matches!(
                i,
                PlanImpact::DestroysData { device, .. } if device == &d0.display().to_string()
            )),
            "pool create adopt preview must not emit DestroysData on adoptable data disk: {:?}",
            plan.impacts
        );
    }

    #[test]
    fn usable_bytes_rejects_sub_io_align_capacity_for_zero_touch_and_gpt_layouts() {
        let dir = tempdir();

        // ZeroTouch parity capacity smaller than io_align rounds down to 0 and fails.
        let err_zt_parity = zero_touch_usable_bytes(4096, MemberRole::Parity, 65536).unwrap_err();
        assert!(
            format!("{err_zt_parity:#}").contains("smaller than pool io_align"),
            "unexpected zero_touch parity error: {err_zt_parity:#}"
        );
        // ZeroTouch zero-byte data capacity fails.
        let err_zt_data = zero_touch_usable_bytes(0, MemberRole::Data, 4096).unwrap_err();
        assert!(
            format!("{err_zt_data:#}").contains("smaller than pool io_align"),
            "unexpected zero_touch data error: {err_zt_data:#}"
        );

        // GptFormat parity usable_bytes (1 MiB on a 4 MiB disk) smaller than io_align (2 MiB) fails.
        let disk = dir.path().join("small_gpt.img");
        make_disk(&disk, 4 << 20);
        let inspect = open_inspect_backing(&disk).unwrap();
        let gpt_plan = plan_gpt_member(
            &disk,
            inspect.as_backing_ref(),
            MemberRole::Parity,
            true,
            false,
            "tinyalign",
        )
        .unwrap();
        assert_eq!(gpt_plan.usable_bytes, 1 << 20);
        let layout = PlannedMemberLayout::GptFormat(gpt_plan);
        let err_gpt = layout
            .usable_bytes_aligned(MemberRole::Parity, 2 << 20)
            .unwrap_err();
        assert!(
            format!("{err_gpt:#}").contains("smaller than pool io_align"),
            "unexpected gpt layout usable_bytes error: {err_gpt:#}"
        );
    }

    #[test]
    fn create_preview_rejects_unplanned_adopt_targets_and_invalid_io_align() {
        let dir = tempdir();
        let pools_dir = dir.path().join("pools");
        let blank_d0 = dir.path().join("blank_d0.img");
        let mbr_d0 = dir.path().join("mbr_d0.img");
        let p0 = dir.path().join("p0.img");
        for p in [&blank_d0, &mbr_d0, &p0] {
            make_disk(p, DISK_LEN);
        }
        {
            let f = OpenOptions::new().write(true).open(&mbr_d0).unwrap();
            f.write_all_at(&[0x55, 0xAA], 510).unwrap();
            f.sync_data().unwrap();
        }

        // 1. Explicit `--keep-existing-data` preview on an unadoptable disk
        //    (legacy MBR or existing Ferraid member) fails policy assessment,
        //    skips layout planning (`None`), and fails fast via
        //    `reject_unplanned_outcomes`.
        let existing_d0 = dir.path().join("existing_d0.img");
        let existing_p0 = dir.path().join("existing_p0.img");
        make_disk(&existing_d0, DISK_LEN);
        make_disk(&existing_p0, DISK_LEN);
        format_pool_with_options(
            "existingpool",
            std::slice::from_ref(&existing_d0),
            std::slice::from_ref(&existing_p0),
            REGION,
            &CreateOptions {
                host_config_dir: Some(dir.path().join("other_pools")),
                ..Default::default()
            },
        )
        .unwrap();

        let adopt_opts = CreateOptions {
            config_placement: ConfigPlacement::OnDisk,
            data_init: DataInitMode::Adopt,
            host_config_dir: Some(pools_dir.clone()),
            ..Default::default()
        };
        for target_d0 in [&mbr_d0, &existing_d0] {
            let err = CreatePoolOp {
                name: "badadopt",
                data: std::slice::from_ref(target_d0),
                parity: std::slice::from_ref(&p0),
                region_size: REGION,
                opts: &adopt_opts,
            }
            .preview()
            .expect_err("adopt preview on unadoptable disk must fail fast");
            let msg = format!("{err:#}");
            assert!(
                msg.contains("pre-flight check failed for data disk data-0"),
                "expected reject_unplanned_outcomes context, got: {msg}"
            );
        }

        // 2. Invalid io_align values: non-power-of-two, above MAX_IO_ALIGN,
        //    larger than region_size, and overflowing u32.
        let invalid_cases = [
            (REGION, 3072u64, "non-power-of-two"),
            (REGION, u64::from(MAX_IO_ALIGN) * 2, "above MAX_IO_ALIGN"),
            (4096u64, 8192u64, "exceeds region_size"),
            (REGION, u64::from(u32::MAX) + 1, "exceeds u32::MAX"),
        ];
        for (region_size, io_align, label) in invalid_cases {
            let opts = CreateOptions {
                host_config_dir: Some(pools_dir.clone()),
                io_align,
                ..Default::default()
            };
            let err = CreatePoolOp {
                name: "badalign",
                data: std::slice::from_ref(&blank_d0),
                parity: std::slice::from_ref(&p0),
                region_size,
                opts: &opts,
            }
            .preview()
            .unwrap_err();
            let msg = format!("{err:#}");
            assert!(
                msg.contains("effective io_align") && msg.contains("must be a power of two"),
                "case {label} (region={region_size}, io_align={io_align}) gave unexpected error: {msg}"
            );
        }
    }
}
