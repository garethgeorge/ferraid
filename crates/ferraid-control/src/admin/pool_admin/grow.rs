use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail, ensure};
use ferraid_core::blockdev::{AlignedBuf, BLOCK_ALIGN};
use ferraid_core::file_dev::FileDev;
use ferraid_core::format::sealed::PAGE_SIZE;
use ferraid_core::layout::ArrayLayout;
use ferraid_core::meta::{ArrayMeta, Guid, MemberRole, MemberState, MetaPartUuid, PayloadPartUuid};
use ferraid_core::parity::{MAX_DATA_DISKS, MAX_DATA_SLOT, MAX_PARITY, ParityKind};
use ferraid_datapath::disk::device::AnyExclusiveBacking;
use ferraid_datapath::disk::host_config::pool_intent_path;
use ferraid_datapath::disk::member_format::{
    format_parity_intent, intent_params_with_epoch, zero_ab_header_pages,
};
use ferraid_datapath::disk::planner::{FingerprintTarget, fingerprint_plan};
use ferraid_datapath::disk::preflight::{
    InspectedDevice, dedup_canonical_devices, ensure_not_pool_member,
};
#[cfg(any(test, feature = "test-utils"))]
use ferraid_datapath::disk::probe::ScanConfig;
use ferraid_proto::rpc::{ActionPlan, ConfirmFlags, PlanImpact};

use crate::admin::op::{LocalPoolTarget, OfflineOp, PoolView, verify_plan_and_outcomes};
use crate::admin::pool_create::{
    DataInitMode, HostFileStaging, MemberTargetInput, PlannedTargets, best_effort_udevadm_settle,
    commit_planned_member, enforce_planned_targets, open_exclusive_members_with_clear,
    open_inspect_all, plan_member_targets, reject_unplanned_outcomes,
};

use super::{mark_all_parity_dirty, mark_parity_tail_dirty, sync_and_commit_offline_update};

// ---- Offline `add` ---------------------------------------------------------

/// Chunk size (1 MiB, 4096-aligned for `O_DIRECT`) used when streaming zeros
/// across a new data disk payload under `disk add --data --clear`.
const CLEAR_CHUNK_BYTES: usize = 1 << 20;

/// How newly added `--data` disks interact with existing parity consistency.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DataClearMode {
    /// Default: mark all existing parity members all-dirty (full resync on next
    /// `ferraid up`).
    #[default]
    Resync,
    /// Offline zero-fill each new data disk's payload partition + `sync_data()`
    /// strictly before `ConfigMirror` commit. Existing parities remain clean
    /// over `[0..old_parity_cover)` (only the expanded tail is dirtied if
    /// `new_parity_cover > old_parity_cover`).
    Clear,
    /// Skip zeroing; caller guarantees every payload byte is already zero
    /// (any non-zero byte silently invalidates parity). Existing parities
    /// remain clean over `[0..old_parity_cover)` (only the expanded tail is
    /// dirtied if `new_parity_cover > old_parity_cover`).
    Precleared,
}

/// Progress snapshot emitted while streaming aligned zeros under `--clear`.
#[derive(Debug, Clone, Copy)]
pub struct ClearProgress<'a> {
    pub label: &'a str,
    pub path: &'a Path,
    pub bytes_cleared: u64,
    pub total_bytes: u64,
}

/// Callback type for reporting offline `--clear` zeroing progress.
pub type ClearProgressFn<'a> = dyn Fn(ClearProgress<'_>) + 'a;

/// What parity resync work the next `ferraid up` will perform after `disk add`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AddParityResyncKind {
    /// Existing parities remain clean and no new parity was added (zero resync).
    None,
    /// Only newly added parity member(s) were initialized all-dirty; existing
    /// parities stayed clean.
    NewParityOnly,
    /// Only tail regions covering `[old_parity_cover..new_parity_cover)` were
    /// marked dirty on existing parities (plus any newly added parity member).
    TailOnly,
    /// All existing parities were marked ALL-DIRTY for a full resync.
    Full,
}

/// Options controlling [`AddDisksOp`], `add_data_disks_with_options`, and
/// `add_disks_with_options`.
#[derive(Debug, Clone, Default)]
pub struct AddOptions {
    pub data_init: DataInitMode,
    pub clear_mode: DataClearMode,
    pub force: bool,
    pub allow_parity_invalidation: bool,
    pub host_config_dir: Option<PathBuf>,
    pub intent_log_dir: Option<PathBuf>,
    pub run_dir: Option<PathBuf>,
}

/// What [`AddDisksOp`] did, for the CLI to print.
pub struct AddReport {
    /// `(member label, guid, path)` per added disk (data then parity, in CLI order).
    pub added: Vec<(String, Guid, PathBuf)>,
    /// Existing parity disks whose intent logs were marked dirty (all-dirty or
    /// tail-dirty).
    pub parity_marked: usize,
    /// Newly added parity disks whose own intent logs were initialized all-dirty
    /// (`parity_epoch = 0`).
    pub new_parity_initialized: usize,
    /// Regions per affected parity disk that the next start will resync
    /// (`0` when `--clear`/`--precleared` did not expand `parity_cover` and no
    /// new parity was added).
    pub regions_to_sync: u64,
    /// Total payload bytes zero-filled offline under `--clear`.
    pub bytes_cleared: u64,
    /// Classification of the parity sync work scheduled for next `ferraid up`.
    pub parity_resync_kind: AddParityResyncKind,
    /// The committed config seqno.
    pub seqno: u64,
}

/// Offline `disk add` operation implementing [`OfflineOp`] for `--data` and/or
/// `--parity` additions.
pub struct AddDisksOp<'a> {
    pub target: LocalPoolTarget<'a>,
    pub new_data: &'a [PathBuf],
    pub new_parity: &'a [PathBuf],
    pub opts: &'a AddOptions,
    pub on_clear_progress: Option<&'a ClearProgressFn<'a>>,
}

struct AllocatedAddSlots {
    data_slots: Vec<u8>,
    parity_kinds: Vec<ParityKind>,
}

struct AddTargetSpec<'a> {
    role: MemberRole,
    slot: u8,
    label: String,
    path: &'a Path,
}

fn check_add_dedup(
    view: &PoolView<'_>,
    new_data: &[PathBuf],
    new_parity: &[PathBuf],
) -> Result<()> {
    let mut check_paths = view.present.collect_paths();
    check_paths.extend(new_data.iter().cloned());
    check_paths.extend(new_parity.iter().cloned());
    dedup_canonical_devices(&check_paths)
}

pub(super) fn validate_add_flags(
    new_data: &[PathBuf],
    new_parity: &[PathBuf],
    opts: &AddOptions,
) -> Result<()> {
    ensure!(
        !new_data.is_empty() || !new_parity.is_empty(),
        "at least one --data or --parity disk must be given to add"
    );
    ensure!(
        !(opts.data_init == DataInitMode::Adopt && opts.force),
        "--keep-existing-data and --force are mutually exclusive"
    );
    ensure!(
        !(opts.data_init == DataInitMode::Adopt && opts.clear_mode != DataClearMode::Resync),
        "--keep-existing-data cannot be combined with --clear or --precleared"
    );
    ensure!(
        !(opts.allow_parity_invalidation && opts.force),
        "--allow-parity-invalidation and --force are mutually exclusive"
    );
    ensure!(
        !(opts.allow_parity_invalidation && opts.clear_mode != DataClearMode::Resync),
        "--allow-parity-invalidation cannot be combined with --clear or --precleared"
    );
    ensure!(
        !(opts.allow_parity_invalidation && opts.data_init != DataInitMode::Adopt),
        "--allow-parity-invalidation only applies alongside --keep-existing-data"
    );
    if new_data.is_empty()
        && (opts.data_init == DataInitMode::Adopt
            || opts.clear_mode != DataClearMode::Resync
            || opts.allow_parity_invalidation)
    {
        bail!(
            "--keep-existing-data, --allow-parity-invalidation, --clear, and --precleared \
             only apply when adding --data disks"
        );
    }
    Ok(())
}

fn validate_add_pre_open(
    view: &PoolView<'_>,
    new_data: &[PathBuf],
    new_parity: &[PathBuf],
    opts: &AddOptions,
) -> Result<AllocatedAddSlots> {
    validate_add_flags(new_data, new_parity, opts)?;
    view.require_ok_members_present(None)?;
    for m in view.meta.members_of(MemberRole::Data) {
        if m.state == MemberState::Failed {
            bail!(
                "data member {} ({}) is marked failed; replace or remove it before \
                 growing the array",
                m.label(),
                m.part_uuid
            );
        }
    }
    check_add_dedup(view, new_data, new_parity)?;
    let n_data = view.meta.members_of(MemberRole::Data).count() + new_data.len();
    ensure!(
        n_data <= MAX_DATA_DISKS,
        "too many data disks ({n_data} > max {MAX_DATA_DISKS})"
    );
    let data_slots = if new_data.is_empty() {
        Vec::new()
    } else {
        allocate_data_slots(view.meta, new_data.len())?
    };
    let parity_kinds = if new_parity.is_empty() {
        Vec::new()
    } else {
        allocate_parity_slots(view.meta, new_parity.len())?
    };
    Ok(AllocatedAddSlots {
        data_slots,
        parity_kinds,
    })
}

struct PlannedAdd {
    plan: ActionPlan,
    planned: PlannedTargets,
    old_parity_cover: u64,
    parity_cover: u64,
    parity_resync_kind: AddParityResyncKind,
}

fn build_add_specs<'a>(
    new_data: &'a [PathBuf],
    new_parity: &'a [PathBuf],
    slots: &AllocatedAddSlots,
) -> Vec<AddTargetSpec<'a>> {
    new_data
        .iter()
        .zip(&slots.data_slots)
        .map(|(p, &slot)| AddTargetSpec {
            role: MemberRole::Data,
            slot,
            label: format!("data-{slot}"),
            path: p.as_path(),
        })
        .chain(
            new_parity
                .iter()
                .zip(&slots.parity_kinds)
                .map(|(p, &kind)| {
                    let slot = kind as u8;
                    AddTargetSpec {
                        role: MemberRole::Parity,
                        slot,
                        label: format!("parity-{slot}"),
                        path: p.as_path(),
                    }
                }),
        )
        .collect()
}

fn format_add_summary(pool_name: &str, n_data: usize, n_parity: usize) -> String {
    match (n_data, n_parity) {
        (d, 0) => format!("add {d} data disk(s) to pool '{pool_name}'"),
        (0, p) => format!("add {p} parity disk(s) to pool '{pool_name}'"),
        (d, p) => format!("add {d} data disk(s) and {p} parity disk(s) to pool '{pool_name}'"),
    }
}

fn plan_add(
    view: &PoolView<'_>,
    specs: &[AddTargetSpec<'_>],
    n_new_data: usize,
    n_new_parity: usize,
    opts: &AddOptions,
    inputs: &[MemberTargetInput<'_>],
) -> Result<PlannedAdd> {
    // Unconditional active-member wipe guard (even under `--force` or empty `member_devices`).
    for input in inputs {
        ensure_not_pool_member(input.path, input.backing, view.meta)?;
    }

    let planned = plan_member_targets(
        inputs,
        view.meta.config_placement,
        opts.data_init,
        opts.force,
        &view.meta.array_name,
        false,
    )?;

    let io_align = u64::from(view.meta.io_align);
    ensure!(
        planned.max_logical_bs <= io_align,
        "cannot add disk with logical sector size {} bytes > pool persisted io_align {io_align} bytes",
        planned.max_logical_bs
    );

    let n_data = view.meta.members_of(MemberRole::Data).count() + n_new_data;
    let n_parity = view.meta.members_of(MemberRole::Parity).count() + n_new_parity;
    let layout = ArrayLayout::new(view.meta.region_size, n_data as u32, n_parity as u32)
        .context("invalid geometry after add")?;
    let old_parity_cover = view.meta.parity_cover();

    let (parity_cover, new_data_usables) = if planned.layouts.iter().all(Option::is_some) {
        let mut new_data_usables = Vec::with_capacity(n_new_data);
        let mut new_parity_usables = Vec::with_capacity(n_new_parity);
        for (spec, layout_opt) in specs.iter().zip(&planned.layouts) {
            let item = layout_opt.as_ref().expect("all_planned");
            let usable = item.usable_bytes_aligned(spec.role, io_align)?;
            match spec.role {
                MemberRole::Data => new_data_usables.push(usable),
                MemberRole::Parity => new_parity_usables.push((spec, usable)),
            }
        }
        let pc = compute_and_check_add_parity_cover(
            view.meta,
            &layout,
            new_data_usables.iter().copied(),
            io_align,
        )?;
        for (spec, usable) in new_parity_usables {
            if usable < pc {
                bail!(
                    "{} ({}) is too small: {usable} usable bytes < required {pc} bytes",
                    spec.label,
                    spec.path.display()
                );
            }
        }
        let mut staged_meta = view.meta.clone();
        for (spec, item) in specs.iter().zip(&planned.layouts) {
            let item = item.as_ref().expect("all_planned");
            let mut mm = item.staged_member_meta(spec.role, spec.slot, io_align)?;
            if spec.role == MemberRole::Parity {
                mm.state = MemberState::Syncing;
            }
            staged_meta.members.push(mm);
        }
        staged_meta
            .validate()
            .context("resulting pool config invalid")?;
        (pc, new_data_usables)
    } else {
        (0, Vec::new())
    };

    let tail_expanded = parity_cover > old_parity_cover;
    let parity_resync_kind = if n_new_data == 0 {
        AddParityResyncKind::NewParityOnly
    } else {
        match opts.clear_mode {
            DataClearMode::Resync => AddParityResyncKind::Full,
            DataClearMode::Clear | DataClearMode::Precleared => {
                if tail_expanded {
                    AddParityResyncKind::TailOnly
                } else if n_new_parity > 0 {
                    AddParityResyncKind::NewParityOnly
                } else {
                    AddParityResyncKind::None
                }
            }
        }
    };

    let insp_refs: Vec<&InspectedDevice> = planned.inspected.iter().collect();
    let fp = fingerprint_plan(
        Some(view.meta.array_guid.as_guid()),
        view.seqno,
        FingerprintTarget::Devices(&insp_refs),
    );
    let mut impacts = planned.impacts.clone();
    if n_new_data > 0 {
        match opts.clear_mode {
            DataClearMode::Clear => {
                for ((spec, input), &bytes) in specs
                    .iter()
                    .zip(inputs)
                    .filter(|(s, _)| s.role == MemberRole::Data)
                    .zip(&new_data_usables)
                {
                    push_clear_data_impacts(
                        &mut impacts,
                        spec.path.display().to_string(),
                        bytes,
                        input.backing.is_partition(),
                    );
                }
            }
            DataClearMode::Precleared => {
                for spec in specs.iter().filter(|s| s.role == MemberRole::Data) {
                    impacts.push(PlanImpact::PreclearedDataWarning {
                        device: spec.path.display().to_string(),
                    });
                }
            }
            DataClearMode::Resync => {}
        }
    }
    match parity_resync_kind {
        AddParityResyncKind::Full | AddParityResyncKind::NewParityOnly => {
            impacts.push(PlanImpact::FullParityResync {
                bytes: parity_cover,
            });
        }
        AddParityResyncKind::TailOnly => {
            impacts.push(PlanImpact::PartialParityResync {
                bytes: parity_cover.saturating_sub(old_parity_cover),
                start_offset: old_parity_cover,
            });
            if n_new_parity > 0 {
                impacts.push(PlanImpact::FullParityResync {
                    bytes: parity_cover,
                });
            }
        }
        AddParityResyncKind::None => {}
    }

    let mut required = planned.required.clone();
    if n_new_data > 0 && opts.data_init == DataInitMode::Adopt {
        required.allow_parity_invalidation = true;
    }

    let plan = ActionPlan {
        summary: format_add_summary(&view.meta.array_name, n_new_data, n_new_parity),
        config_seqno: view.seqno,
        target_fingerprint: fp,
        impacts,
        required_confirmations: required,
    };
    Ok(PlannedAdd {
        plan,
        planned,
        old_parity_cover,
        parity_cover,
        parity_resync_kind,
    })
}

/// Append destructive zero-fill impacts for one data disk being cleared.
///
/// Whole disks already receive `PlanImpact::DestroysData` from GPT formatting in
/// `plan_member_targets`; `--host-only-config` partition leaves skip GPT formatting
/// and therefore emit an explicit `DestroysData` impact here whenever zeroing.
pub(super) fn push_clear_data_impacts(
    impacts: &mut Vec<PlanImpact>,
    device: String,
    bytes: u64,
    is_partition: bool,
) {
    if is_partition {
        impacts.push(PlanImpact::DestroysData {
            device: device.clone(),
            detail:
                "data partition payload will be zero-filled; ALL EXISTING DATA WILL BE DESTROYED"
                    .into(),
        });
    }
    impacts.push(PlanImpact::ZeroFillsDevice { device, bytes });
}

fn zero_fill_payload(
    label: &str,
    path: &Path,
    backing: &AnyExclusiveBacking,
    payload_start: u64,
    usable_bytes: u64,
    on_progress: Option<&ClearProgressFn<'_>>,
) -> Result<()> {
    let AnyExclusiveBacking::Rw(lock) = backing else {
        bail!(
            "internal error: --clear requires ReadWrite handle on {label} ({})",
            path.display()
        );
    };
    let file = lock.as_file();
    let chunk_cap = (usable_bytes as usize).clamp(BLOCK_ALIGN, CLEAR_CHUNK_BYTES);
    let buf = AlignedBuf::new(chunk_cap);
    let mut off = 0u64;
    if let Some(cb) = on_progress {
        cb(ClearProgress {
            label,
            path,
            bytes_cleared: 0,
            total_bytes: usable_bytes,
        });
    }
    while off < usable_bytes {
        let len = ((usable_bytes - off) as usize).min(buf.len());
        file.write_all_at(&buf.as_slice()[..len], payload_start + off)
            .with_context(|| {
                format!(
                    "zero-fill {label} ({}) at offset {}",
                    path.display(),
                    payload_start + off
                )
            })?;
        off += len as u64;
        if let Some(cb) = on_progress {
            cb(ClearProgress {
                label,
                path,
                bytes_cleared: off,
                total_bytes: usable_bytes,
            });
        }
    }
    file.sync_data()
        .with_context(|| format!("sync zero-filled payload on {label} ({})", path.display()))?;
    Ok(())
}

impl<'a> OfflineOp for AddDisksOp<'a> {
    type Report = AddReport;

    fn confirm_flags(&self) -> ConfirmFlags {
        ConfirmFlags {
            adopt: self.opts.data_init == DataInitMode::Adopt,
            force: self.opts.force,
            allow_parity_invalidation: self.opts.allow_parity_invalidation,
            confirm_pool: None,
        }
    }

    fn preview(&self) -> Result<ActionPlan> {
        validate_add_flags(self.new_data, self.new_parity, self.opts)?;
        let ro = self.target.inspect(false, false)?;
        let view = PoolView::from_inspected(&ro);
        let slots = validate_add_pre_open(&view, self.new_data, self.new_parity, self.opts)?;
        let all_paths: Vec<PathBuf> = self
            .new_data
            .iter()
            .chain(self.new_parity.iter())
            .cloned()
            .collect();
        let opened = open_inspect_all(&all_paths)?;
        let specs = build_add_specs(self.new_data, self.new_parity, &slots);
        let inputs: Vec<MemberTargetInput<'_>> = specs
            .iter()
            .zip(&opened)
            .map(|(spec, b)| MemberTargetInput {
                path: spec.path,
                label: spec.label.clone(),
                role: spec.role,
                backing: b.as_backing_ref(),
            })
            .collect();
        let pa = plan_add(
            &view,
            &specs,
            self.new_data.len(),
            self.new_parity.len(),
            self.opts,
            &inputs,
        )?;
        reject_unplanned_outcomes(&pa.planned)?;
        Ok(pa.plan)
    }

    fn apply(&self, expected: Option<&ActionPlan>) -> Result<AddReport> {
        validate_add_flags(self.new_data, self.new_parity, self.opts)?;

        let mut locked = self.target.lock(false, false, None)?;
        let lp = &mut locked.lp;
        let view = PoolView::from_offline(lp);
        let slots = validate_add_pre_open(&view, self.new_data, self.new_parity, self.opts)?;
        let specs = build_add_specs(self.new_data, self.new_parity, &slots);
        let open_specs: Vec<(MemberRole, String, &Path)> = specs
            .iter()
            .map(|s| (s.role, s.label.clone(), s.path))
            .collect();
        let clear_data = self.opts.clear_mode == DataClearMode::Clear;
        let opened = open_exclusive_members_with_clear(
            &open_specs,
            view.meta.config_placement,
            self.opts.data_init,
            clear_data,
        )?;

        let io_align = u64::from(view.meta.io_align);
        let pa = {
            let inputs: Vec<MemberTargetInput<'_>> = specs
                .iter()
                .zip(&opened)
                .map(|(spec, b)| MemberTargetInput {
                    path: spec.path,
                    label: spec.label.clone(),
                    role: spec.role,
                    backing: b.as_backing_ref(),
                })
                .collect();
            plan_add(
                &view,
                &specs,
                self.new_data.len(),
                self.new_parity.len(),
                self.opts,
                &inputs,
            )?
        };
        verify_plan_and_outcomes(expected, &pa.plan, &self.confirm_flags(), || {
            enforce_planned_targets(&pa.planned)
        })?;

        let array_uuid = *lp.meta.array_guid.as_bytes();
        let pool_id = lp.meta.array_guid.to_hex();
        let region_size = lp.meta.region_size;
        let full_region_count = pa.parity_cover.div_ceil(region_size).max(1);
        let intent_dir = self
            .opts
            .intent_log_dir
            .clone()
            .unwrap_or_else(|| lp.intent_log_dir.clone());

        // Stage & durably initialize intent logs ONLY for newly added parity
        // members (`parity_epoch = 0`, all-dirty) BEFORE any disk GPT write or
        // config commit. Existing parities are NOT dirtied for `--parity` adds.
        let mut staging = HostFileStaging::new();
        let mut new_parity_initialized = 0usize;
        for (spec, layout_opt) in specs.iter().zip(&pa.planned.layouts) {
            if spec.role != MemberRole::Parity {
                continue;
            }
            let layout = layout_opt
                .as_ref()
                .expect("verified Ok in enforce_planned_targets");
            let staged_mm = layout.staged_member_meta(MemberRole::Parity, spec.slot, io_align)?;
            let iparams = intent_params_with_epoch(
                array_uuid,
                *staged_mm.part_uuid.as_bytes(),
                region_size,
                pa.parity_cover,
                0,
            );
            let ipath = pool_intent_path(&intent_dir, &pool_id, &staged_mm.part_uuid.to_hex());
            let idev = staging.stage_intent_file(&ipath, iparams.device_len_required())?;
            smol::block_on(format_parity_intent(idev, &iparams))
                .with_context(|| format!("initialize intent log for added {}", spec.label))?;
            new_parity_initialized += 1;
        }

        // For default `Resync`, mark ALL existing Ok parity intent logs ALL-DIRTY
        // BEFORE any GPT write so an unwritable intent directory leaves new
        // member disks byte-for-byte untouched.
        let mut parity_marked = 0usize;
        let mut regions_to_sync = if new_parity_initialized > 0 {
            full_region_count
        } else {
            0
        };
        if pa.parity_resync_kind == AddParityResyncKind::Full {
            parity_marked = mark_all_parity_dirty(
                lp,
                pa.parity_cover,
                None,
                self.opts.intent_log_dir.as_deref(),
            )?;
            regions_to_sync = full_region_count;
        }

        let mut new_members = Vec::with_capacity(specs.len());
        let mut added = Vec::with_capacity(specs.len());
        let mut extra_mirror_disks: Vec<(PayloadPartUuid, MetaPartUuid, FileDev)> = Vec::new();
        let mut held_locks: Vec<AnyExclusiveBacking> = Vec::new();
        let mut wrote_block_gpt = false;
        let mut bytes_cleared = 0u64;

        for ((spec, open_handle), layout_opt) in specs.iter().zip(opened).zip(pa.planned.layouts) {
            let layout = layout_opt.expect("verified Ok in enforce_planned_targets");
            let mut committed = commit_planned_member(
                spec.path,
                spec.role,
                spec.slot,
                io_align,
                open_handle,
                layout,
            )
            .with_context(|| format!("format added disk {}", spec.path.display()))?;
            wrote_block_gpt |= committed.wrote_block_gpt;

            // Offline `--clear`: stream aligned zeros to the data payload and
            // call `sync_data()` strictly BEFORE `ConfigMirror` commit.
            if spec.role == MemberRole::Data && clear_data {
                zero_fill_payload(
                    &spec.label,
                    spec.path,
                    &committed.lock,
                    committed.payload_start,
                    committed.member.usable_bytes,
                    self.on_clear_progress,
                )?;
                bytes_cleared = bytes_cleared.saturating_add(committed.member.usable_bytes);
            }

            let part_uuid = committed.member.part_uuid;
            if spec.role == MemberRole::Parity {
                // Newly added parity members start in `MemberState::Syncing`
                // with a blank/zeroed GPT Partition 2 and stay OUT of
                // `ConfigMirror` until online background sync completes and
                // promotes them via `commit_config_adding_replica`.
                committed.member.state = MemberState::Syncing;
                if let Some((_meta_pu, meta_slice)) = committed.meta_slice.take() {
                    let zero_page = AlignedBuf::new(PAGE_SIZE);
                    smol::block_on(zero_ab_header_pages(&meta_slice, &zero_page)).with_context(
                        || {
                            format!(
                                "zero blank config partition on syncing parity {}",
                                spec.path.display()
                            )
                        },
                    )?;
                }
            } else if let Some((meta_pu, meta_slice)) = committed.meta_slice {
                extra_mirror_disks.push((part_uuid, meta_pu, meta_slice));
            }
            added.push((
                spec.label.clone(),
                part_uuid.as_guid(),
                spec.path.to_path_buf(),
            ));
            new_members.push(committed.member);
            held_locks.push(committed.lock);
        }

        // Tail-expansion guard (`--clear` / `--precleared` with
        // `new_parity_cover > old_parity_cover`): mark ONLY regions covering
        // `[old_parity_cover..new_parity_cover)` dirty on existing Ok parities
        // strictly BEFORE `ConfigMirror` commit.
        if pa.parity_resync_kind == AddParityResyncKind::TailOnly {
            let (updated, tail_regions) = mark_parity_tail_dirty(
                lp,
                pa.old_parity_cover,
                pa.parity_cover,
                self.opts.intent_log_dir.as_deref(),
            )?;
            parity_marked = updated;
            regions_to_sync = if new_parity_initialized > 0 {
                full_region_count
            } else {
                tail_regions
            };
        }

        let full_resync = pa.parity_resync_kind == AddParityResyncKind::Full;
        if full_resync {
            // Pre-check checked_add(1) overflow before committing config update.
            lp.meta
                .clone()
                .bump_syncing_parity_epochs()
                .context("bump syncing parity epochs before full resync")?;
        }
        let (seqno, _) = sync_and_commit_offline_update(
            lp,
            None,
            extra_mirror_disks,
            "commit config update",
            |m| {
                if full_resync {
                    // Fence any pre-existing `Syncing` parity checkpoint when
                    // adding non-zeroed data disks invalidates all parity.
                    m.bump_syncing_parity_epochs()
                        .expect("pre-checked syncing parity epoch bump");
                }
                m.members.extend(new_members.clone());
            },
        )?;

        staging.disarm();
        drop(held_locks);
        drop(locked);
        if wrote_block_gpt {
            best_effort_udevadm_settle();
        }
        Ok(AddReport {
            added,
            parity_marked,
            new_parity_initialized,
            regions_to_sync,
            bytes_cleared,
            parity_resync_kind: pa.parity_resync_kind,
            seqno,
        })
    }
}

/// OFFLINE `add`: append new data disks to `pool` respecting its
/// [`ferraid_core::meta::ConfigPlacement`] policy and optional
/// `--keep-existing-data` / `--clear` / `--precleared`.
#[cfg(any(test, feature = "test-utils"))]
pub fn add_data_disks_with_options(
    pool: &str,
    scan: &ScanConfig,
    new_data: &[PathBuf],
    opts: &AddOptions,
) -> Result<AddReport> {
    add_disks_with_options(pool, scan, new_data, &[], opts)
}

/// OFFLINE `add`: append new data and/or parity disks to `pool`.
#[cfg(any(test, feature = "test-utils"))]
pub fn add_disks_with_options(
    pool: &str,
    scan: &ScanConfig,
    new_data: &[PathBuf],
    new_parity: &[PathBuf],
    opts: &AddOptions,
) -> Result<AddReport> {
    AddDisksOp {
        target: LocalPoolTarget {
            pool,
            scan,
            host_config_dir: opts.host_config_dir.as_deref(),
            run_dir: opts.run_dir.as_deref(),
        },
        new_data,
        new_parity,
        opts,
        on_clear_progress: None,
    }
    .apply(None)
}

fn compute_and_check_add_parity_cover(
    meta: &ArrayMeta,
    layout: &ArrayLayout,
    new_usables: impl Iterator<Item = u64>,
    io_align: u64,
) -> Result<u64> {
    let data_usables: Vec<u64> = meta
        .members_of(MemberRole::Data)
        .map(|m| m.usable_bytes)
        .chain(new_usables)
        .collect();
    let parity_cover = layout.required_parity_len_aligned(data_usables, io_align);
    for m in meta.members_of(MemberRole::Parity) {
        if !matches!(m.state, MemberState::Ok | MemberState::Syncing) {
            continue;
        }
        if m.usable_bytes < parity_cover {
            bail!(
                "parity member {} is too small for the grown array: {} usable bytes \
                 < required {parity_cover}; add a smaller data disk or replace the parity \
                 disk with a larger one first",
                m.label(),
                m.usable_bytes
            );
        }
    }
    Ok(parity_cover)
}

pub(super) fn allocate_data_slots(meta: &ArrayMeta, count: usize) -> Result<Vec<u8>> {
    let mut used = [false; 256];
    for m in meta.members_of(MemberRole::Data) {
        used[m.slot() as usize] = true;
    }
    let mut out = Vec::with_capacity(count);
    for slot in 0..=MAX_DATA_SLOT {
        if !used[slot as usize] {
            out.push(slot);
            used[slot as usize] = true;
            if out.len() == count {
                return Ok(out);
            }
        }
    }
    bail!(
        "no unused data slot available in 0..={MAX_DATA_SLOT} (need {count}, found {})",
        out.len()
    );
}

pub(super) fn allocate_parity_slots(meta: &ArrayMeta, count: usize) -> Result<Vec<ParityKind>> {
    let existing = meta.members_of(MemberRole::Parity).count();
    ensure!(
        existing + count <= MAX_PARITY,
        "cannot add {count} parity disk(s): pool already has {existing} parity disk(s) \
         (max {MAX_PARITY})"
    );
    let mut used = [false; MAX_PARITY];
    for m in meta.members_of(MemberRole::Parity) {
        if let Ok(kind) = ParityKind::try_from(m.slot()) {
            used[kind as usize] = true;
        }
    }
    let mut out = Vec::with_capacity(count);
    for kind in ParityKind::ALL {
        if !used[kind as usize] {
            out.push(kind);
            used[kind as usize] = true;
            if out.len() == count {
                return Ok(out);
            }
        }
    }
    bail!(
        "no unused parity slot available in P/Q/R (need {count}, found {})",
        out.len()
    );
}
