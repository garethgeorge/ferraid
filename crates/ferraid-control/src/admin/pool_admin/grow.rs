use std::path::PathBuf;

use anyhow::{Context, Result, bail, ensure};
use ferraid_core::file_dev::FileDev;
use ferraid_core::layout::ArrayLayout;
use ferraid_core::meta::{ArrayMeta, Guid, MemberRole, MemberState, MetaPartUuid, PayloadPartUuid};
use ferraid_core::parity::{MAX_DATA_DISKS, MAX_DATA_SLOT};

use crate::admin::pool_create::{
    DataInitMode, LockedMemberTarget, PlannedMemberDisk, best_effort_udevadm_settle,
    commit_planned_member, plan_member_disk,
};
use ferraid_datapath::disk::device::{
    AnyExclusiveBacking, ReadOnly, ReadWrite, is_block_partition,
};
use ferraid_datapath::disk::member_format::placement_tail_policy;
use ferraid_datapath::disk::planner::PlanCas;
use ferraid_datapath::disk::preflight::{
    PreflightOpts, TargetRole, dedup_canonical_devices, preflight_and_lock,
};

use super::{
    LocatedPool, mark_all_parity_dirty, open_pool_locked_with_cas, require_ok_members_present,
    sync_and_commit_offline_update,
};

// ---- Offline `add` ---------------------------------------------------------

/// Options controlling [`add_data_disks_with_options`].
#[derive(Debug, Clone, Default)]
pub struct AddOptions {
    pub data_init: DataInitMode,
    pub force: bool,
    pub host_config_dirs: Vec<PathBuf>,
    pub intent_log_dir: Option<PathBuf>,
    pub run_dir: Option<PathBuf>,
}

/// What [`add_data_disks`] / [`add_data_disks_with_options`] did, for the CLI
/// to print.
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

/// OFFLINE `add`: append new data disks to `pool` respecting its
/// [`ConfigPlacement`] policy and optional `--keep-existing-data`.
#[cfg(any(test, feature = "test-utils"))]
pub fn add_data_disks_with_options(
    pool: &str,
    member_devices: &[PathBuf],
    new_data: &[PathBuf],
    opts: &AddOptions,
) -> Result<AddReport> {
    add_data_disks_with_cas(pool, member_devices, new_data, opts, None)
}

/// Like [`add_data_disks_with_options`], verifying `cas` strictly under
/// `PoolLockGuard` before mutating (`P2-K7`).
pub fn add_data_disks_with_cas(
    pool: &str,
    member_devices: &[PathBuf],
    new_data: &[PathBuf],
    opts: &AddOptions,
    cas: Option<&PlanCas>,
) -> Result<AddReport> {
    ensure!(!new_data.is_empty(), "no data disks given to add");
    ensure!(
        !(opts.data_init == DataInitMode::Adopt && opts.force),
        "--keep-existing-data and --force are mutually exclusive"
    );

    let mut locked = open_pool_locked_with_cas(
        pool,
        member_devices,
        &opts.host_config_dirs,
        opts.run_dir.as_deref(),
        false,
        None,
        cas,
    )?;
    let lp = &mut locked.lp;
    require_ok_members_present(lp, None)?;

    for m in &lp.meta.members {
        if m.role() == MemberRole::Data && m.state == MemberState::Failed {
            bail!(
                "data member {} ({}) is marked failed; replace or remove it before \
                 growing the array",
                m.label(),
                m.part_uuid
            );
        }
    }

    // Reject duplicate devices among `new_data` AND against existing members.
    let mut check_paths: Vec<PathBuf> = lp.disks.values().map(|d| d.path.clone()).collect();
    for d in lp.disks.values() {
        if let Some(ref mp) = d.meta_path {
            check_paths.push(mp.clone());
        }
    }
    for p in member_devices {
        let canon = std::fs::canonicalize(p).unwrap_or_else(|_| p.clone());
        if !check_paths.iter().any(|existing| {
            std::fs::canonicalize(existing).unwrap_or_else(|_| existing.clone()) == canon
        }) {
            check_paths.push(p.clone());
        }
    }
    check_paths.extend(new_data.iter().cloned());
    dedup_canonical_devices(&check_paths)?;

    // Single-open pre-flight + exclusive lock for every new data disk BEFORE touching any disk.
    let adopt = opts.data_init == DataInitMode::Adopt;
    let pf_opts = PreflightOpts {
        adopt,
        force: opts.force,
    };
    let (has_config, reserve_tail) =
        placement_tail_policy(lp.meta.config_placement, MemberRole::Data);

    let mut locked_targets: Vec<LockedMemberTarget> = Vec::with_capacity(new_data.len());
    for path in new_data {
        let is_part = is_block_partition(path);
        if has_config && is_part {
            bail!(
                "{} is a partition node; --config-placement {} requires whole disks on data members",
                path.display(),
                lp.meta.config_placement
            );
        }
        let zero_touch = (adopt && !has_config) || (!has_config && is_part);
        let lt = if zero_touch {
            LockedMemberTarget::ZeroTouch(preflight_and_lock::<ReadOnly>(
                path,
                TargetRole::DataAdd,
                pf_opts,
            )?)
        } else {
            LockedMemberTarget::GptFormat {
                target: preflight_and_lock::<ReadWrite>(path, TargetRole::DataAdd, pf_opts)?,
                adopt,
                has_config,
                reserve_tail,
            }
        };
        locked_targets.push(lt);
    }

    let max_logical_bs = locked_targets
        .iter()
        .map(LockedMemberTarget::logical_bs)
        .max()
        .unwrap_or(512);
    let io_align = u64::from(lp.meta.io_align);
    ensure!(
        max_logical_bs <= io_align,
        "cannot add disk with logical sector size {max_logical_bs} bytes > pool persisted io_align {io_align} bytes"
    );

    let n_data = lp.meta.members_of(MemberRole::Data).count() + new_data.len();
    let n_parity = lp.meta.members_of(MemberRole::Parity).count();
    ensure!(
        n_data <= MAX_DATA_DISKS,
        "too many data disks ({n_data} > max {MAX_DATA_DISKS})"
    );
    let assigned_slots = allocate_data_slots(&lp.meta, new_data.len())?;
    let layout = ArrayLayout::new(
        lp.meta.granule_size,
        lp.meta.region_size,
        n_data as u32,
        n_parity as u32,
    )
    .context("invalid geometry after add")?;

    let mut planned: Vec<PlannedMemberDisk> = Vec::with_capacity(new_data.len());
    for (path, lt) in new_data.iter().zip(locked_targets) {
        planned.push(plan_member_disk(
            path,
            MemberRole::Data,
            &lp.meta.array_name,
            lt,
        )?);
    }

    let parity_cover = compute_and_check_add_parity_cover(
        lp,
        &layout,
        planned.iter().map(PlannedMemberDisk::usable_bytes),
        io_align,
    )?;

    let mut staged_meta = lp.meta.clone();
    for (idx, item) in planned.iter().enumerate() {
        staged_meta
            .members
            .push(item.staged_member_meta(MemberRole::Data, assigned_slots[idx])?);
    }
    staged_meta
        .validate()
        .context("resulting pool config invalid")?;

    // Mark ALL Ok parity intent logs ALL-DIRTY BEFORE any GPT write or config commit
    // so an unwritable intent directory leaves new member disks byte-for-byte untouched.
    let parity_marked =
        mark_all_parity_dirty(lp, parity_cover, None, opts.intent_log_dir.as_deref())?;
    let regions_to_sync = parity_cover.div_ceil(lp.meta.region_size).max(1);

    let mut new_members = Vec::with_capacity(new_data.len());
    let mut added = Vec::with_capacity(new_data.len());
    let mut extra_mirror_disks: Vec<(PayloadPartUuid, MetaPartUuid, FileDev)> = Vec::new();
    let mut held_locks: Vec<AnyExclusiveBacking> = Vec::new();
    let mut wrote_block_gpt = false;

    for (idx, (path, item)) in new_data.iter().zip(planned).enumerate() {
        let slot = assigned_slots[idx];
        let label = format!("data-{slot}");
        let committed = commit_planned_member(path, MemberRole::Data, slot, item)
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

fn compute_and_check_add_parity_cover(
    lp: &LocatedPool,
    layout: &ArrayLayout,
    new_usables: impl Iterator<Item = u64>,
    io_align: u64,
) -> Result<u64> {
    let data_usables: Vec<u64> = lp
        .meta
        .members_of(MemberRole::Data)
        .map(|m| m.usable_bytes)
        .chain(new_usables)
        .collect();
    let parity_cover = layout.required_parity_len_aligned(data_usables, io_align);
    for m in lp.meta.members_of(MemberRole::Parity) {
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
