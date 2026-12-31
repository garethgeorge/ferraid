//! Shared offline member-target inspection, policy preflight, GPT layout
//! planning/commit, and parity write-intent staging helpers used across
//! `pool_create` and `pool_admin::{grow,import,maintenance,rebind}`.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail, ensure};
use ferraid_core::blockdev::BlockDev;
use ferraid_core::file_dev::FileDev;
use ferraid_core::meta::{
    ArrayMeta, ConfigPlacement, IntentPartUuid, IntentPlacement, MemberMeta, MemberRole,
    MemberState, MetaPartUuid, PayloadPartUuid,
};
use ferraid_core::parity::{DataSlot, ParityKind};

use ferraid_datapath::disk::assemble::ClaimSession;
use ferraid_datapath::disk::device::{
    AccessMode, AnyExclusiveBacking, BackingRef, InspectBacking, is_block_partition,
    open_exclusive_sorted_any, open_inspect_backing,
};
use ferraid_datapath::disk::host_config::pool_intent_path;
use ferraid_datapath::disk::member_format::{
    NotAdoptableError, PlannedGptMember, ZeroTouchMember, commit_gpt_member, format_parity_intent,
    intent_params_with_epoch, plan_gpt_member, probe_zero_touch_member,
};
use ferraid_datapath::disk::planner::{PlanError, ensure_partition_leaf_allowed};
use ferraid_datapath::disk::preflight::{
    InspectedDevice, PlannedAction, PreflightOpts, TargetRole, assess_target_policy,
    ensure_unmounted_and_unheld, inspect_backing,
};
use ferraid_proto::rpc::{ConfirmFlags, PlanImpact};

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

/// Shared member target specification used by both `CreatePoolOp` and `AddDisksOp`.
pub(crate) struct MemberSpec<'a> {
    pub role: MemberRole,
    pub slot: u8,
    pub label: String,
    pub path: &'a Path,
}

/// Borrowed target descriptor passed to [`plan_member_targets`] in both
/// `preview()` (over `InspectBacking`) and `apply()` (over `ExclusiveBacking`).
pub(crate) struct MemberTargetInput<'a> {
    pub path: &'a Path,
    pub label: String,
    pub role: MemberRole,
    pub backing: BackingRef<'a>,
}

pub(crate) fn member_target_inputs<'a>(
    specs: &[MemberSpec<'a>],
    backings: impl IntoIterator<Item = BackingRef<'a>>,
) -> Vec<MemberTargetInput<'a>> {
    specs
        .iter()
        .zip(backings)
        .map(|(s, backing)| MemberTargetInput {
            path: s.path,
            label: s.label.clone(),
            role: s.role,
            backing,
        })
        .collect()
}

/// Planned on-disk layout for one target member (`ZeroTouch` vs `GptFormat`).
pub(crate) enum PlannedMemberLayout {
    ZeroTouch(ZeroTouchMember),
    GptFormat(PlannedGptMember),
}

/// Compute effective usable bytes for a member disk.
///
/// Only `MemberRole::Parity` is rounded down to `io_align` (matching
/// `ArrayMeta::validate`). `MemberRole::Data` records the exact partition size
/// in metadata (parity zero-extends up to `parity_cover`), while boot-time ublk
/// vdev attachment exposes `align_down(usable_bytes, meta.io_align)` and logs a
/// warning if any unaligned tail bytes are hidden.
pub(crate) fn align_member_usable_bytes(raw: u64, role: MemberRole, io_align: u64) -> Result<u64> {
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
        let raw = match self {
            Self::ZeroTouch(z) => z.usable_bytes,
            Self::GptFormat(p) => p.usable_bytes,
        };
        align_member_usable_bytes(raw, role, io_align)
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

fn role_name(role: MemberRole) -> &'static str {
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

impl TargetOutcome {
    fn desc(&self) -> String {
        format!(
            "{} disk {} ({})",
            role_name(self.role),
            self.label,
            self.path.display()
        )
    }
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

/// Open each target exclusively once in ascending `DeviceKey` order with
/// `ReadOnly` (zero-touch) or `ReadWrite` (GPT format) capability, returning
/// handles in caller order.
///
/// The pre-open `is_block_partition(path)` check avoids opening a partition
/// node `ReadWrite` when on-disk config placement requires whole disks;
/// [`plan_member_targets`] re-validates `backing.is_partition()` on the opened
/// fd to prevent path-vs-fd TOCTOU drift.
pub(crate) fn open_exclusive_members(
    targets: &[MemberSpec<'_>],
    config_placement: ConfigPlacement,
    data_init: DataInitMode,
) -> Result<Vec<AnyExclusiveBacking>> {
    let has_disk_config = config_placement.has_disk_config();
    let open_targets: Vec<(&Path, AccessMode)> = targets
        .iter()
        .map(|s| {
            let is_part = is_block_partition(s.path);
            if is_part {
                ensure_partition_leaf_allowed(
                    s.path,
                    &s.label,
                    config_placement,
                    has_disk_config,
                    false,
                )?;
            }
            let zero_touch = (s.role == MemberRole::Data && data_init == DataInitMode::Adopt)
                || (!has_disk_config && is_part);
            let access = if zero_touch {
                AccessMode::ReadOnly
            } else {
                AccessMode::ReadWrite
            };
            Ok((s.path, access))
        })
        .collect::<Result<_>>()?;
    open_exclusive_sorted_any(&open_targets)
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
            .map(|(insp, o)| (insp, o.desc(), &o.outcome)),
    )
}

/// Fail fast during `preview()` when explicit `--keep-existing-data` hit a
/// policy refusal and skipped GPT layout planning.
pub(crate) fn reject_unplanned_outcomes(planned: &PlannedTargets) -> Result<()> {
    if planned.layouts.iter().any(Option::is_none) {
        for o in &planned.outcomes {
            if let Err(err) = &o.outcome {
                return Err(anyhow::Error::new(err.clone())
                    .context(format!("pre-flight check failed for {}", o.desc())));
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
    spec: &MemberSpec<'_>,
    io_align: u64,
    opened: AnyExclusiveBacking,
    layout: PlannedMemberLayout,
) -> Result<CommittedMemberDisk> {
    match (opened, layout) {
        (AnyExclusiveBacking::Rw(lock), PlannedMemberLayout::GptFormat(plan)) => {
            let fmt = commit_gpt_member(spec.path, &lock, &plan)?;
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
            let usable_bytes = align_member_usable_bytes(fmt.usable_bytes, spec.role, io_align)?;
            let member = build_member_meta(
                spec.role,
                spec.slot,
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
            let usable_bytes = align_member_usable_bytes(probed.usable_bytes, spec.role, io_align)?;
            let member = build_member_meta(
                spec.role,
                spec.slot,
                probed.part_uuid,
                usable_bytes,
                None,
                None,
            )?;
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
            spec.path.display()
        ),
    }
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

/// Extract aligned usable byte lengths for planned `MemberRole::Data` targets.
pub(crate) fn planned_data_usables(
    specs: &[MemberSpec<'_>],
    layouts: &[Option<PlannedMemberLayout>],
    io_align: u64,
) -> Result<Vec<u64>> {
    specs
        .iter()
        .zip(layouts)
        .filter(|(s, _)| s.role == MemberRole::Data)
        .map(|(s, l)| {
            l.as_ref()
                .expect("all_planned")
                .usable_bytes_aligned(s.role, io_align)
        })
        .collect()
}

/// Verify planned parity targets meet `parity_cover` capacity and (under
/// `IntentPlacement::OnDisk`) same-disk GPT Partition 3 intent sizing.
pub(crate) fn check_planned_parity_targets(
    specs: &[MemberSpec<'_>],
    layouts: &[Option<PlannedMemberLayout>],
    io_align: u64,
    intent_placement: IntentPlacement,
    region_size: u64,
    parity_cover: u64,
    create_hint: bool,
) -> Result<()> {
    let req_intent_len = intent_params_with_epoch([0; 16], [0; 16], region_size, parity_cover, 0)
        .device_len_required();
    for (spec, layout_opt) in specs.iter().zip(layouts) {
        if spec.role != MemberRole::Parity {
            continue;
        }
        let layout = layout_opt.as_ref().expect("all_planned");
        let usable = layout.usable_bytes_aligned(MemberRole::Parity, io_align)?;
        ensure!(
            usable >= parity_cover,
            "{} ({}) is too small: {usable} usable bytes < required {parity_cover} bytes",
            spec.label,
            spec.path.display()
        );
        if intent_placement.has_disk_intent() {
            check_planned_on_disk_intent_len(
                &spec.label,
                spec.path,
                layout.planned_intent_len(),
                req_intent_len,
                region_size,
                parity_cover,
                create_hint,
            )?;
        }
    }
    Ok(())
}

/// Stage and exclusively lock one parity member's host write-intent log file
/// through `session`, returning `(IntentParams, FileDev)`.
pub(crate) fn stage_parity_host_intent<L>(
    session: &mut ClaimSession<L>,
    intent_dir: &Path,
    meta: &ArrayMeta,
    m: &MemberMeta,
    parity_cover: u64,
) -> Result<(ferraid_core::intent::IntentParams, FileDev)> {
    let iparams = intent_params_with_epoch(
        *meta.array_guid.as_bytes(),
        *m.part_uuid.as_bytes(),
        meta.region_size,
        parity_cover,
        m.parity_epoch(),
    );
    let ipath = pool_intent_path(intent_dir, &meta.array_guid.to_hex(), &m.part_uuid.to_hex());
    let idev = session.stage_host_intent(&ipath, iparams.device_len_required())?;
    Ok((iparams, idev))
}

/// Format an all-dirty epoch-0 [`IntentLog`](ferraid_core::intent::IntentLog)
/// directly onto a freshly committed parity member's same-disk GPT Partition 3
/// (`intent_slice`).
pub(crate) fn format_committed_on_disk_intent(
    spec: &MemberSpec<'_>,
    intent_slice: Option<FileDev>,
    array_uuid: [u8; 16],
    part_uuid: PayloadPartUuid,
    region_size: u64,
    parity_cover: u64,
) -> Result<()> {
    let intent_slice = intent_slice.ok_or_else(|| {
        anyhow::anyhow!(
            "internal error: on-disk intent parity {} ({}) missing Partition 3 slice",
            spec.label,
            spec.path.display()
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
        &spec.label,
        spec.path,
        intent_slice.len_bytes(),
        iparams.device_len_required(),
        region_size,
        parity_cover,
        false,
    )?;
    smol::block_on(format_parity_intent(intent_slice, &iparams))
        .with_context(|| format!("format on-disk intent partition for {}", spec.label))?;
    Ok(())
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
