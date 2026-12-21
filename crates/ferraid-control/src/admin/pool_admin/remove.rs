use std::collections::BTreeSet;
use std::path::PathBuf;

use anyhow::{Context, Result, bail, ensure};
use ferraid_core::layout::ArrayLayout;
use ferraid_core::meta::{ConfigPlacement, MemberMeta, MemberRole, MemberState, PartUuid};

use ferraid_datapath::disk::device::{AnyExclusiveBacking, DeviceKey, ExclusiveBacking, ReadWrite};
use ferraid_datapath::disk::host_config::pool_intent_path;
use ferraid_datapath::disk::member_format::{WipeScope, wipe_member_slices_locked};
use ferraid_datapath::disk::planner::PlanCas;
use ferraid_datapath::disk::rebuild_state::{
    read_rebuild_state, rebuild_state_path, remove_rebuild_state,
};

use super::{
    disk_wipe_targets, mark_all_parity_dirty, open_pool_locked_with_cas,
    require_ok_members_present, sync_and_commit_offline_update,
};

// ---- Offline `remove` ------------------------------------------------------

/// Options controlling [`remove_disk_with_options`].
#[derive(Debug, Clone, Default)]
pub struct RemoveOptions {
    pub host_config_dirs: Vec<PathBuf>,
    pub intent_log_dir: Option<PathBuf>,
    pub run_dir: Option<PathBuf>,
}

/// What [`remove_disk`] / [`remove_disk_with_options`] did, for the CLI to
/// print.
pub struct RemoveReport {
    /// The removed member (as it stood in the config).
    pub removed: MemberMeta,
    /// True when the removal changed N/P and all remaining parity was marked
    /// dirty (the next start performs a full resync).
    pub parity_resync: bool,
    /// The committed config seqno.
    pub seqno: u64,
    /// Pool config placement policy (helps CLI print accurate reuse guidance).
    pub config_placement: ConfigPlacement,
    /// True iff on-disk ferraid metadata was erased on at least one device.
    pub wiped: bool,
    /// Backing device path(s) whose ferraid metadata was erased.
    pub wiped_paths: Vec<PathBuf>,
    /// Non-fatal post-commit metadata wipe failures (`(path, error)`).
    /// Config removal and local state cleanup have already committed.
    pub wipe_errors: Vec<(PathBuf, String)>,
}

/// OFFLINE `remove` with optional in-lock metadata wipe (`--wipe-metadata`).
#[cfg(any(test, feature = "test-utils"))]
pub fn remove_disk_with_wipe(
    pool: &str,
    member_devices: &[PathBuf],
    spec: &str,
    wipe: bool,
    opts: &RemoveOptions,
) -> Result<RemoveReport> {
    remove_disk_inner(pool, member_devices, spec, wipe, opts)
}

/// OFFLINE `remove`: drop a parity member or a failed member from `pool`'s
/// config.
#[cfg(any(test, feature = "test-utils"))]
pub fn remove_disk_with_options(
    pool: &str,
    member_devices: &[PathBuf],
    spec: &str,
    opts: &RemoveOptions,
) -> Result<RemoveReport> {
    remove_disk_inner(pool, member_devices, spec, false, opts)
}

/// Like [`remove_disk_with_wipe`], verifying `cas` strictly under
/// `PoolLockGuard` before mutating (`P2-K7`).
pub fn remove_disk_with_cas(
    pool: &str,
    member_devices: &[PathBuf],
    spec: &str,
    wipe: bool,
    opts: &RemoveOptions,
    cas: Option<&PlanCas>,
) -> Result<RemoveReport> {
    remove_disk_inner_with_wiper(
        pool,
        member_devices,
        spec,
        wipe,
        opts,
        cas,
        wipe_member_slices_locked,
    )
}

#[cfg(any(test, feature = "test-utils"))]
pub(super) fn remove_disk_inner(
    pool: &str,
    member_devices: &[PathBuf],
    spec: &str,
    wipe: bool,
    opts: &RemoveOptions,
) -> Result<RemoveReport> {
    remove_disk_inner_with_wiper(
        pool,
        member_devices,
        spec,
        wipe,
        opts,
        None,
        wipe_member_slices_locked,
    )
}

pub(super) fn remove_disk_inner_with_wiper(
    pool: &str,
    member_devices: &[PathBuf],
    spec: &str,
    wipe: bool,
    opts: &RemoveOptions,
    cas: Option<&PlanCas>,
    wiper: impl Fn(&ExclusiveBacking<ReadWrite>, &WipeScope) -> Result<bool>,
) -> Result<RemoveReport> {
    let mut locked = open_pool_locked_with_cas(
        pool,
        member_devices,
        &opts.host_config_dirs,
        opts.run_dir.as_deref(),
        false,
        wipe.then_some(spec),
        cas,
    )?;
    let lp = &mut locked.lp;
    let target = lp
        .meta
        .resolve_member_spec(spec)
        .map_err(|e| anyhow::anyhow!(e))?;

    #[derive(Default)]
    struct RemoveWipePlan {
        targets: Vec<(DeviceKey, PathBuf)>,
        target_payload_key: Option<DeviceKey>,
        keep_part_uuids: BTreeSet<PartUuid>,
        remaining_keys: BTreeSet<DeviceKey>,
    }

    let wipe_plan = if wipe {
        let Some(d) = lp.disks.get(&target.part_uuid.as_guid()) else {
            bail!(
                "cannot --wipe-metadata: member {} ({}) is not attached/present",
                target.label(),
                target.part_uuid
            );
        };
        let targets = disk_wipe_targets(d);
        if targets.is_empty() {
            bail!(
                "cannot --wipe-metadata: member {} ({}) has no locked backing device",
                target.label(),
                target.part_uuid
            );
        }
        for (key, path) in &targets {
            ensure!(
                lp._locks
                    .get(key)
                    .and_then(AnyExclusiveBacking::as_rw)
                    .is_some(),
                "cannot --wipe-metadata: backing device {} ({key}) is not locked read-write",
                path.display()
            );
        }
        let mut keep_part_uuids = BTreeSet::new();
        let mut remaining_keys = BTreeSet::new();
        for m in &lp.meta.members {
            if m.part_uuid == target.part_uuid {
                continue;
            }
            if let Some(mpu) = m.meta_part_uuid {
                keep_part_uuids.insert(mpu.into());
            }
            if let Some(ipu) = m.intent_part_uuid() {
                keep_part_uuids.insert(ipu.into());
            }
            if let Some(od) = lp.disks.get(&m.part_uuid.as_guid()) {
                for k in [od.payload_key, od.meta_key, od.intent_key]
                    .into_iter()
                    .flatten()
                {
                    remaining_keys.insert(k);
                }
            }
        }
        RemoveWipePlan {
            targets,
            target_payload_key: d.payload_key,
            keep_part_uuids,
            remaining_keys,
        }
    } else {
        RemoveWipePlan::default()
    };

    if target.role() == MemberRole::Data && target.state == MemberState::Ok {
        bail!(
            "member {} is an ok data member: removing it would orphan its data and \
             change the array geometry; only parity members or failed members may be \
             removed (fail it first if you accept losing its contents)",
            target.label()
        );
    }
    let data_after = lp
        .meta
        .members_of(MemberRole::Data)
        .filter(|m| m.part_uuid != target.part_uuid)
        .count();
    let parity_after = lp
        .meta
        .members_of(MemberRole::Parity)
        .filter(|m| m.part_uuid != target.part_uuid)
        .count();
    ensure!(data_after >= 1, "cannot remove the last data member");
    ensure!(parity_after >= 1, "cannot remove the last parity member");

    require_ok_members_present(lp, Some(target.part_uuid.as_guid()))?;

    let parity_marked = {
        let data_usables: Vec<u64> = lp
            .meta
            .members_of(MemberRole::Data)
            .filter(|m| m.part_uuid != target.part_uuid)
            .map(|m| m.usable_bytes)
            .collect();
        let layout = ArrayLayout::new(
            lp.meta.granule_size,
            lp.meta.region_size,
            data_after as u32,
            parity_after as u32,
        )
        .context("invalid geometry after remove")?;
        let parity_cover =
            layout.required_parity_len_aligned(data_usables, u64::from(lp.meta.io_align));
        mark_all_parity_dirty(
            lp,
            parity_cover,
            Some(target.part_uuid.as_guid()),
            opts.intent_log_dir.as_deref(),
        )?
    };
    let parity_resync = parity_marked > 0;

    let target_uuid = target.part_uuid;
    let pool_guid = lp.meta.array_guid.as_guid();
    let pool_id = lp.meta.array_guid.to_hex();
    let config_placement = lp.meta.config_placement;
    let (seqno, _) = sync_and_commit_offline_update(
        lp,
        Some(target.part_uuid),
        Vec::new(),
        "commit config update",
        |m| {
            m.members.retain(|mm| mm.part_uuid != target_uuid);
        },
    )?;

    // Run local rebuild.state / host intent cleanup unconditionally after commit
    // so a post-commit wipe error never skips cleanup or loses `RemoveReport`.
    let intent_dir = opts
        .intent_log_dir
        .clone()
        .unwrap_or_else(|| lp.intent_log_dir.clone());
    let rstate_path = rebuild_state_path(&intent_dir, &pool_id);
    match read_rebuild_state(&rstate_path) {
        Ok(Some(rstate)) if target.part_uuid == rstate.old_part_uuid => {
            if let Err(e) = remove_rebuild_state(&rstate_path) {
                log::warn!(
                    "could not remove obsolete rebuild state {}: {e}",
                    rstate_path.display()
                );
            }
        }
        Ok(_) => {}
        Err(e) => {
            log::warn!(
                "could not read rebuild state {}: {e}",
                rstate_path.display()
            );
        }
    }

    if target.role() == MemberRole::Parity && target.intent_part_uuid().is_none() {
        let ipath = pool_intent_path(&intent_dir, &pool_id, &target_uuid.to_hex());
        match std::fs::remove_file(&ipath) {
            Ok(()) => {}
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => {
                log::warn!(
                    "could not remove obsolete host intent file {}: {e}",
                    ipath.display()
                );
            }
        }
    }

    // Wipe strictly the target's own slices through the held exclusive RW fd(s)
    // BEFORE dropping `locked` (`pool.lock` + device `flock`s).
    let mut target_part_uuids = BTreeSet::new();
    if let Some(mpu) = target.meta_part_uuid {
        target_part_uuids.insert(mpu.into());
    }
    if let Some(ipu) = target.intent_part_uuid() {
        target_part_uuids.insert(ipu.into());
    }
    let mut wiped_paths: Vec<PathBuf> = Vec::new();
    let mut wipe_errors: Vec<(PathBuf, String)> = Vec::new();
    for (key, path) in wipe_plan.targets {
        let rw = lp
            ._locks
            .get(&key)
            .and_then(AnyExclusiveBacking::as_rw)
            .expect("pre-commit verified RW lock");
        let scope = WipeScope {
            array_guid: pool_guid,
            target_part_uuids: target_part_uuids.clone(),
            keep_part_uuids: wipe_plan.keep_part_uuids.clone(),
            allow_unowned_pool_headers: wipe_plan.target_payload_key == Some(key)
                && !wipe_plan.remaining_keys.contains(&key),
        };
        match wiper(rw, &scope) {
            Ok(true) => wiped_paths.push(path),
            Ok(false) => {}
            Err(e) => wipe_errors.push((path, format!("{e:#}"))),
        }
    }

    let wiped = !wiped_paths.is_empty();
    Ok(RemoveReport {
        removed: target,
        parity_resync,
        seqno,
        config_placement,
        wiped,
        wiped_paths,
        wipe_errors,
    })
}
