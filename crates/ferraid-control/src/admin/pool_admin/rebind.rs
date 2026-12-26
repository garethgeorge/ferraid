use std::path::{Path, PathBuf};

use anyhow::{Context, Result, ensure};
use ferraid_core::meta::{ArrayMeta, Guid, MemberRole, PayloadPartUuid};

use ferraid_datapath::disk::device::{ExclusiveBacking, ReadOnly};
use ferraid_datapath::disk::member_format::probe_zero_touch_member;
use ferraid_datapath::disk::planner::PlanCas;
use ferraid_datapath::disk::preflight::{
    PreflightOpts, TargetRole, dedup_canonical_devices, preflight_and_lock,
};

use super::{open_pool_locked_with_cas, sync_and_commit_offline_update};

// ---- Offline `rebind` (manual GPT Partition UUID recovery) -----------------

/// Summary of [`rebind_disks`] / [`rebind_disks_with_devices`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RebindReport {
    pub array_name: String,
    pub array_guid: Guid,
    pub seqno: u64,
    pub rebound: Vec<(String, Guid, PathBuf)>,
}

/// Explicitly rebind member GPT `part_uuid`s (`--map LABEL=PATH`) on stopped
/// members without Partition 2 config metadata (`has_config == false`).
#[cfg(test)]
pub fn rebind_disks(
    pool: &str,
    maps: &[(String, PathBuf)],
    host_config_dirs: &[PathBuf],
    force: bool,
    run_dir: Option<&Path>,
) -> Result<RebindReport> {
    rebind_disks_with_devices(pool, &[], maps, host_config_dirs, force, run_dir)
}

/// Like [`rebind_disks`], additionally accepting explicit `member_devices`.
#[cfg(any(test, feature = "test-utils"))]
pub fn rebind_disks_with_devices(
    pool: &str,
    member_devices: &[PathBuf],
    maps: &[(String, PathBuf)],
    host_config_dirs: &[PathBuf],
    force: bool,
    run_dir: Option<&Path>,
) -> Result<RebindReport> {
    rebind_disks_with_cas(
        pool,
        member_devices,
        maps,
        host_config_dirs,
        force,
        run_dir,
        None,
    )
}

struct PlannedRebind {
    role: MemberRole,
    slot: u8,
    new_uuid: PayloadPartUuid,
    label: String,
    path: PathBuf,
}

fn apply_rebinds(meta: &mut ArrayMeta, updates: &[PlannedRebind]) {
    for upd in updates {
        let mm = meta
            .members
            .iter_mut()
            .find(|x| x.role() == upd.role && x.slot() == upd.slot)
            .expect("pre-validated member (role, slot) present");
        mm.part_uuid = upd.new_uuid;
    }
}

/// Like [`rebind_disks_with_devices`], verifying `cas` strictly under
/// `PoolLockGuard` before mutating (`P2-K7`).
pub fn rebind_disks_with_cas(
    pool: &str,
    member_devices: &[PathBuf],
    maps: &[(String, PathBuf)],
    host_config_dirs: &[PathBuf],
    force: bool,
    run_dir: Option<&Path>,
    cas: Option<&PlanCas>,
) -> Result<RebindReport> {
    ensure!(
        !maps.is_empty(),
        "at least one --map LABEL=PATH is required"
    );

    let map_paths: Vec<PathBuf> = maps.iter().map(|(_, p)| p.clone()).collect();
    dedup_canonical_devices(&map_paths)?;

    let mut locked = open_pool_locked_with_cas(
        pool,
        member_devices,
        host_config_dirs,
        run_dir,
        true,
        None,
        cas,
    )?;
    let lp = &mut locked.lp;

    let mut updates: Vec<PlannedRebind> = Vec::with_capacity(maps.len());
    let mut locks: Vec<ExclusiveBacking<ReadOnly>> = Vec::with_capacity(maps.len());

    for (spec, new_path) in maps {
        let member = lp
            .meta
            .resolve_member_spec(spec)
            .map_err(|e| anyhow::anyhow!(e))?;
        ensure!(
            !member.has_config(),
            "member '{}' carries Partition 2 config metadata; rebind applies only to members \
             without on-disk config replicas (`--config-placement host` or data members under \
             `--config-placement parity`)",
            member.label()
        );
        let role = member.role();
        let slot = member.slot();
        ensure!(
            !updates.iter().any(|u| u.role == role && u.slot == slot),
            "duplicate member '{}' ({}) in --map list",
            member.label(),
            member.part_uuid
        );

        let target_role = match role {
            MemberRole::Data => TargetRole::DataAdd,
            MemberRole::Parity => TargetRole::Parity,
        };
        let pf_opts = PreflightOpts {
            adopt: role == MemberRole::Data && !force,
            force,
        };
        let target =
            preflight_and_lock::<ReadOnly>(new_path, target_role, pf_opts).with_context(|| {
                format!(
                    "pre-flight check failed for rebind target {}",
                    new_path.display()
                )
            })?;
        let ro_lock = target.into_backing();
        let probed = probe_zero_touch_member(new_path, &ro_lock)?;
        locks.push(ro_lock);

        ensure!(
            probed.usable_bytes >= member.usable_bytes,
            "rebind target {} for member '{}' is too small: {} bytes < required {} bytes",
            new_path.display(),
            member.label(),
            probed.usable_bytes,
            member.usable_bytes
        );

        updates.push(PlannedRebind {
            role,
            slot,
            new_uuid: probed.part_uuid,
            label: member.label(),
            path: new_path.clone(),
        });
    }

    let mut preview = lp.meta.clone();
    apply_rebinds(&mut preview, &updates);
    preview
        .validate()
        .context("rebind produces invalid pool config")?;

    let (seqno, _) = sync_and_commit_offline_update(
        lp,
        None,
        Vec::new(),
        "commit rebound member partition UUIDs",
        |m| apply_rebinds(m, &updates),
    )?;

    drop(locks);

    Ok(RebindReport {
        array_name: lp.meta.array_name.to_string(),
        array_guid: lp.meta.array_guid.as_guid(),
        seqno,
        rebound: updates
            .into_iter()
            .map(|u| (u.label, u.new_uuid.as_guid(), u.path))
            .collect(),
    })
}
