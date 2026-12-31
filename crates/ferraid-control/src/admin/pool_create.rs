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

use std::path::PathBuf;

use anyhow::{Context, Result, bail, ensure};
use ferraid_core::blockdev::BLOCK_ALIGN;
use ferraid_core::config_store::{ConfigMirror, ReplicaId};
use ferraid_core::file_dev::FileDev;
use ferraid_core::layout::ArrayLayout;
use ferraid_core::meta::{
    ARRAY_META_FORMAT_VERSION, ArrayMeta, ConfigPlacement, Guid, IntentPlacement, MAX_IO_ALIGN,
    MIN_IO_ALIGN, MemberMeta, MemberRole, PoolGuid, PoolName,
};
use ferraid_core::parity::{MAX_DATA_DISKS, MAX_PARITY};

use ferraid_datapath::disk::assemble::ClaimSession;
use ferraid_datapath::disk::device::{AnyExclusiveBacking, InspectBacking};
use ferraid_datapath::disk::host_config::{
    effective_intent_dir, find_host_pool_name_collision, host_config_path_for_pool,
    resolve_host_config_dir,
};
use ferraid_datapath::disk::member_format::{format_parity_intent, generate_guid};
use ferraid_datapath::disk::planner::{FingerprintTarget, fingerprint_plan};
use ferraid_datapath::disk::preflight::{InspectedDevice, dedup_canonical_devices};
use ferraid_proto::rpc::{ActionPlan, ConfirmFlags, PlanImpact};

pub use super::member_plan::DataInitMode;
use super::member_plan::{
    MemberSpec, MemberTargetInput, PlannedTargets, best_effort_udevadm_settle,
    check_planned_parity_targets, commit_planned_member, enforce_planned_targets,
    format_committed_on_disk_intent, member_target_inputs, open_exclusive_members,
    open_inspect_all, plan_member_targets, planned_data_usables, reject_unplanned_outcomes,
    stage_parity_host_intent,
};
use super::op::{OfflineOp, verify_plan_and_outcomes};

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

/// Offline `pool create` operation implementing [`OfflineOp`].
pub struct CreatePoolOp<'a> {
    pub name: &'a str,
    pub data: &'a [PathBuf],
    pub parity: &'a [PathBuf],
    pub region_size: u64,
    pub opts: &'a CreateOptions,
}

struct PlannedCreate {
    plan: ActionPlan,
    planned: PlannedTargets,
    effective_io_align: u32,
    parity_cover: u64,
    host_dir: PathBuf,
    pool_name: PoolName,
}

fn prepare_create_specs<'a>(
    data: &'a [PathBuf],
    parity: &'a [PathBuf],
) -> Result<(Vec<PathBuf>, Vec<MemberSpec<'a>>)> {
    ensure!(!data.is_empty(), "at least one data disk is required");
    ensure!(!parity.is_empty(), "at least one parity disk is required");
    ensure!(
        data.len() <= MAX_DATA_DISKS,
        "too many data disks ({} > max {MAX_DATA_DISKS})",
        data.len()
    );
    ensure!(
        parity.len() <= MAX_PARITY,
        "too many parity disks ({} > max {MAX_PARITY})",
        parity.len()
    );
    let all_paths: Vec<PathBuf> = data.iter().chain(parity.iter()).cloned().collect();
    dedup_canonical_devices(&all_paths)?;
    let specs = data
        .iter()
        .enumerate()
        .map(|(i, p)| MemberSpec {
            role: MemberRole::Data,
            slot: i as u8,
            label: format!("data-{i}"),
            path: p.as_path(),
        })
        .chain(parity.iter().enumerate().map(|(i, p)| MemberSpec {
            role: MemberRole::Parity,
            slot: i as u8,
            label: format!("parity-{i}"),
            path: p.as_path(),
        }))
        .collect();
    Ok((all_paths, specs))
}

fn plan_create(
    op: &CreatePoolOp<'_>,
    specs: &[MemberSpec<'_>],
    targets: &[MemberTargetInput<'_>],
) -> Result<PlannedCreate> {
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
        let data_usables = planned_data_usables(specs, &planned.layouts, io_align_u64)?;
        let pc = layout.required_parity_len_aligned(data_usables, io_align_u64);
        check_planned_parity_targets(
            specs,
            &planned.layouts,
            io_align_u64,
            intent_placement,
            op.region_size,
            pc,
            true,
        )?;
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
        let inputs =
            member_target_inputs(&specs, opened.iter().map(InspectBacking::as_backing_ref));
        let pc = plan_create(self, &specs, &inputs)?;
        reject_unplanned_outcomes(&pc.planned)?;
        Ok(pc.plan)
    }

    fn apply(&self, expected: Option<&ActionPlan>) -> Result<FormatReport> {
        ensure!(
            !(self.opts.data_init == DataInitMode::Adopt && self.opts.force),
            "--keep-existing-data and --force are mutually exclusive"
        );
        let (_, specs) = prepare_create_specs(self.data, self.parity)?;
        let opened =
            open_exclusive_members(&specs, self.opts.config_placement, self.opts.data_init)?;

        let pc = {
            let inputs = member_target_inputs(
                &specs,
                opened.iter().map(AnyExclusiveBacking::as_backing_ref),
            );
            plan_create(self, &specs, &inputs)?
        };
        verify_plan_and_outcomes(expected, &pc.plan, &self.confirm_flags(), || {
            enforce_planned_targets(&pc.planned)
        })?;

        // ---- Stage metadata + pre-create/lock host config & intent files BEFORE any GPT write ----
        let array_guid = generate_guid()?;
        let pool_guid =
            PoolGuid::try_from(array_guid).context("generated pool GUID must be non-zero")?;
        let region_count = pc.parity_cover.div_ceil(self.region_size).max(1);
        let cfg_path = host_config_path_for_pool(Some(&pc.host_dir), array_guid);
        let io_align_u64 = u64::from(pc.effective_io_align);

        let mut staged_members: Vec<MemberMeta> = Vec::with_capacity(specs.len());
        for (s, layout) in specs.iter().zip(&pc.planned.layouts) {
            let layout = layout
                .as_ref()
                .expect("verified Ok in enforce_planned_targets");
            staged_members.push(layout.staged_member_meta(s.role, s.slot, io_align_u64)?);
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
        let mut held_locks: Vec<AnyExclusiveBacking> = Vec::with_capacity(specs.len());
        let mut session = ClaimSession::new(());
        let host_dev = session.stage_host_config(&cfg_path)?;
        let mut preopened_host_intents = Vec::new();

        if intent_placement == IntentPlacement::Host {
            let intent_dir =
                effective_intent_dir(self.opts.intent_log_dir.as_deref(), Some(&pc.host_dir));
            for m in meta.members_of(MemberRole::Parity) {
                preopened_host_intents.push(stage_parity_host_intent(
                    &mut session,
                    &intent_dir,
                    &meta,
                    m,
                    pc.parity_cover,
                )?);
            }
        }

        // ---- Commit member GPT layouts & collect replica handles ----
        let mut members: Vec<MemberMeta> = Vec::with_capacity(specs.len());
        let mut report_disks: Vec<FormatDiskReport> = Vec::with_capacity(specs.len());
        let mut mirror_replicas: Vec<(FileDev, ReplicaId)> = Vec::new();
        let mut wrote_block_gpt = false;

        for ((s, open_handle), layout) in specs.into_iter().zip(opened).zip(pc.planned.layouts) {
            let layout = layout.expect("verified Ok in enforce_planned_targets");
            let committed = commit_planned_member(&s, io_align_u64, open_handle, layout)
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
                    &s,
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
        session.disarm_host_staging();
        let total_copies = mirror.total_replicas();
        drop(mirror);
        drop(session);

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

#[cfg(test)]
#[path = "pool_create_tests.rs"]
mod tests;
