use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail, ensure};
use ferraid_core::file_dev::FileDev;
use ferraid_core::layout::ArrayLayout;
use ferraid_core::meta::{ArrayMeta, Guid, MemberRole, MemberState, MetaPartUuid, PayloadPartUuid};
use ferraid_core::parity::{MAX_DATA_DISKS, MAX_DATA_SLOT};
use ferraid_datapath::disk::device::AnyExclusiveBacking;
use ferraid_datapath::disk::planner::{FingerprintTarget, fingerprint_plan};
use ferraid_datapath::disk::preflight::{
    InspectedDevice, dedup_canonical_devices, ensure_not_pool_member,
};
use ferraid_proto::rpc::{ActionPlan, ConfirmFlags, PlanImpact};

use crate::admin::op::{LocalPoolTarget, OfflineOp, PoolView, verify_plan_and_outcomes};
use crate::admin::pool_create::{
    DataInitMode, MemberTargetInput, PlannedTargets, best_effort_udevadm_settle,
    commit_planned_member, enforce_planned_targets, open_exclusive_members, open_inspect_all,
    plan_member_targets, reject_unplanned_outcomes,
};

use super::{mark_all_parity_dirty, sync_and_commit_offline_update};

// ---- Offline `add` ---------------------------------------------------------

/// Options controlling [`AddDisksOp`] and `add_data_disks_with_options`.
#[derive(Debug, Clone, Default)]
pub struct AddOptions {
    pub data_init: DataInitMode,
    pub force: bool,
    pub host_config_dir: Option<PathBuf>,
    pub intent_log_dir: Option<PathBuf>,
    pub run_dir: Option<PathBuf>,
}

/// What [`AddDisksOp`] / `add_data_disks_with_options` did, for the CLI to
/// print.
pub struct AddReport {
    /// `(member label, guid, path)` per added disk, in CLI order.
    pub added: Vec<(String, Guid, PathBuf)>,
    /// Parity disks whose intent logs were reset all-dirty.
    pub parity_marked: usize,
    /// Regions per parity disk that the next start will resync (all of them).
    pub regions_to_sync: u64,
    /// The committed config seqno.
    pub seqno: u64,
}

/// Offline `disk add` operation implementing [`OfflineOp`].
pub struct AddDisksOp<'a> {
    pub target: LocalPoolTarget<'a>,
    pub new_data: &'a [PathBuf],
    pub opts: &'a AddOptions,
}

fn check_add_dedup(
    view: &PoolView<'_>,
    member_devices: &[PathBuf],
    new_data: &[PathBuf],
) -> Result<()> {
    let mut check_paths = view.present.collect_paths();
    for p in member_devices {
        let canon = std::fs::canonicalize(p).unwrap_or_else(|_| p.clone());
        if !check_paths.iter().any(|existing| {
            std::fs::canonicalize(existing).unwrap_or_else(|_| existing.clone()) == canon
        }) {
            check_paths.push(p.clone());
        }
    }
    check_paths.extend(new_data.iter().cloned());
    dedup_canonical_devices(&check_paths)
}

fn validate_add_pre_open(
    view: &PoolView<'_>,
    member_devices: &[PathBuf],
    new_data: &[PathBuf],
) -> Result<Vec<u8>> {
    ensure!(!new_data.is_empty(), "no data disks given to add");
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
    check_add_dedup(view, member_devices, new_data)?;
    let n_data = view.meta.members_of(MemberRole::Data).count() + new_data.len();
    ensure!(
        n_data <= MAX_DATA_DISKS,
        "too many data disks ({n_data} > max {MAX_DATA_DISKS})"
    );
    allocate_data_slots(view.meta, new_data.len())
}

struct PlannedAdd {
    plan: ActionPlan,
    planned: PlannedTargets,
    parity_cover: u64,
}

fn build_add_specs<'a>(
    new_data: &'a [PathBuf],
    assigned_slots: &[u8],
) -> Vec<(MemberRole, String, &'a Path)> {
    new_data
        .iter()
        .zip(assigned_slots)
        .map(|(p, &slot)| (MemberRole::Data, format!("data-{slot}"), p.as_path()))
        .collect()
}

fn plan_add(
    view: &PoolView<'_>,
    new_data: &[PathBuf],
    assigned_slots: &[u8],
    opts: &AddOptions,
    inputs: &[MemberTargetInput<'_>],
) -> Result<PlannedAdd> {
    for input in inputs {
        ensure_not_pool_member(input.path, input.backing, view.meta)?;
    }

    let planned = plan_member_targets(
        inputs,
        view.meta.config_placement,
        opts.data_init,
        opts.force,
        &view.meta.array_name,
    )?;

    let io_align = u64::from(view.meta.io_align);
    ensure!(
        planned.max_logical_bs <= io_align,
        "cannot add disk with logical sector size {} bytes > pool persisted io_align {io_align} bytes",
        planned.max_logical_bs
    );

    let n_data = view.meta.members_of(MemberRole::Data).count() + new_data.len();
    let n_parity = view.meta.members_of(MemberRole::Parity).count();
    let layout = ArrayLayout::new(
        view.meta.granule_size,
        view.meta.region_size,
        n_data as u32,
        n_parity as u32,
    )
    .context("invalid geometry after add")?;

    let parity_cover = if planned.layouts.iter().all(Option::is_some) {
        let new_usables: Vec<u64> = planned
            .layouts
            .iter()
            .map(|l| {
                l.as_ref()
                    .expect("all_planned")
                    .usable_bytes_aligned(MemberRole::Data, io_align)
            })
            .collect::<Result<Vec<_>>>()?;
        let pc = compute_and_check_add_parity_cover(
            view.meta,
            &layout,
            new_usables.into_iter(),
            io_align,
        )?;
        let mut staged_meta = view.meta.clone();
        for (idx, item) in planned.layouts.iter().enumerate() {
            let item = item.as_ref().expect("all_planned");
            staged_meta.members.push(item.staged_member_meta(
                MemberRole::Data,
                assigned_slots[idx],
                io_align,
            )?);
        }
        staged_meta
            .validate()
            .context("resulting pool config invalid")?;
        pc
    } else {
        0
    };

    let insp_refs: Vec<&InspectedDevice> = planned.inspected.iter().collect();
    let fp = fingerprint_plan(
        Some(view.meta.array_guid.as_guid()),
        view.seqno,
        FingerprintTarget::Devices(&insp_refs),
    );
    let mut impacts = planned.impacts.clone();
    impacts.push(PlanImpact::FullParityResync {
        bytes: parity_cover,
    });
    let plan = ActionPlan {
        summary: format!(
            "add {} data disk(s) to pool '{}'",
            new_data.len(),
            view.meta.array_name
        ),
        config_seqno: view.seqno,
        target_fingerprint: fp,
        impacts,
        required_confirmations: planned.required.clone(),
    };
    Ok(PlannedAdd {
        plan,
        planned,
        parity_cover,
    })
}

impl<'a> OfflineOp for AddDisksOp<'a> {
    type Report = AddReport;

    fn confirm_flags(&self) -> ConfirmFlags {
        ConfirmFlags {
            adopt: self.opts.data_init == DataInitMode::Adopt,
            force: self.opts.force,
            confirm_pool: None,
        }
    }

    fn preview(&self) -> Result<ActionPlan> {
        ensure!(!self.new_data.is_empty(), "no data disks given to add");
        let ro = self.target.inspect(false)?;
        let view = PoolView::from_inspected(&ro);
        let assigned_slots =
            validate_add_pre_open(&view, self.target.member_devices, self.new_data)?;
        let opened = open_inspect_all(self.new_data)?;
        let specs = build_add_specs(self.new_data, &assigned_slots);
        let inputs: Vec<MemberTargetInput<'_>> = specs
            .iter()
            .zip(&opened)
            .map(|((role, label, path), b)| MemberTargetInput {
                path,
                label: label.clone(),
                role: *role,
                backing: b.as_backing_ref(),
            })
            .collect();
        let pa = plan_add(&view, self.new_data, &assigned_slots, self.opts, &inputs)?;
        reject_unplanned_outcomes(&pa.planned)?;
        Ok(pa.plan)
    }

    fn apply(&self, expected: Option<&ActionPlan>) -> Result<AddReport> {
        ensure!(!self.new_data.is_empty(), "no data disks given to add");
        ensure!(
            !(self.opts.data_init == DataInitMode::Adopt && self.opts.force),
            "--keep-existing-data and --force are mutually exclusive"
        );

        let mut locked = self.target.lock(false, None)?;
        let lp = &mut locked.lp;
        let view = PoolView::from_offline(lp);
        let assigned_slots =
            validate_add_pre_open(&view, self.target.member_devices, self.new_data)?;
        let open_specs = build_add_specs(self.new_data, &assigned_slots);
        let opened =
            open_exclusive_members(&open_specs, view.meta.config_placement, self.opts.data_init)?;

        let io_align = u64::from(view.meta.io_align);
        let pa = {
            let inputs: Vec<MemberTargetInput<'_>> = open_specs
                .iter()
                .zip(&opened)
                .map(|((role, label, path), b)| MemberTargetInput {
                    path,
                    label: label.clone(),
                    role: *role,
                    backing: b.as_backing_ref(),
                })
                .collect();
            plan_add(&view, self.new_data, &assigned_slots, self.opts, &inputs)?
        };
        verify_plan_and_outcomes(expected, &pa.plan, &self.confirm_flags(), || {
            enforce_planned_targets(&pa.planned)
        })?;

        // Mark ALL Ok parity intent logs ALL-DIRTY BEFORE any GPT write or config commit
        // so an unwritable intent directory leaves new member disks byte-for-byte untouched.
        let parity_marked = mark_all_parity_dirty(
            lp,
            pa.parity_cover,
            None,
            self.opts.intent_log_dir.as_deref(),
        )?;
        let regions_to_sync = pa.parity_cover.div_ceil(lp.meta.region_size).max(1);

        let mut new_members = Vec::with_capacity(self.new_data.len());
        let mut added = Vec::with_capacity(self.new_data.len());
        let mut extra_mirror_disks: Vec<(PayloadPartUuid, MetaPartUuid, FileDev)> = Vec::new();
        let mut held_locks: Vec<AnyExclusiveBacking> = Vec::new();
        let mut wrote_block_gpt = false;

        for ((path, open_handle), (slot, layout)) in self
            .new_data
            .iter()
            .zip(opened)
            .zip(assigned_slots.into_iter().zip(pa.planned.layouts))
        {
            let layout = layout.expect("verified Ok in enforce_planned_targets");
            let label = format!("data-{slot}");
            let committed =
                commit_planned_member(path, MemberRole::Data, slot, io_align, open_handle, layout)
                    .with_context(|| format!("format added disk {}", path.display()))?;
            wrote_block_gpt |= committed.wrote_block_gpt;
            let part_uuid = committed.member.part_uuid;
            if let Some((meta_pu, meta_slice)) = committed.meta_slice {
                extra_mirror_disks.push((part_uuid, meta_pu, meta_slice));
            }
            added.push((label, part_uuid.as_guid(), path.clone()));
            new_members.push(committed.member);
            held_locks.push(committed.lock);
        }

        let (seqno, _) = sync_and_commit_offline_update(
            lp,
            None,
            extra_mirror_disks,
            "commit config update",
            |m| m.members.extend(new_members.clone()),
        )?;

        drop(held_locks);
        drop(locked);
        if wrote_block_gpt {
            best_effort_udevadm_settle();
        }
        Ok(AddReport {
            added,
            parity_marked,
            regions_to_sync,
            seqno,
        })
    }
}

/// OFFLINE `add`: append new data disks to `pool` respecting its
/// [`ferraid_core::meta::ConfigPlacement`] policy and optional `--keep-existing-data`.
#[cfg(any(test, feature = "test-utils"))]
pub fn add_data_disks_with_options(
    pool: &str,
    member_devices: &[PathBuf],
    new_data: &[PathBuf],
    opts: &AddOptions,
) -> Result<AddReport> {
    AddDisksOp {
        target: LocalPoolTarget {
            pool,
            member_devices,
            host_config_dir: opts.host_config_dir.as_deref(),
            run_dir: opts.run_dir.as_deref(),
        },
        new_data,
        opts,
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
        if m.state != MemberState::Ok {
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
