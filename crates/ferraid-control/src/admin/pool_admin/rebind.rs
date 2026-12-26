use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, ensure};
use ferraid_core::meta::{Guid, MemberRole, PartUuid, PayloadPartUuid};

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

    let mut seen_guids = BTreeSet::new();
    let mut updates: Vec<(PartUuid, PartUuid, String, PathBuf)> = Vec::with_capacity(maps.len());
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
        ensure!(
            seen_guids.insert(member.part_uuid.as_guid()),
            "duplicate member '{}' ({}) in --map list",
            member.label(),
            member.part_uuid
        );

        let target_role = match member.role() {
            MemberRole::Data => TargetRole::DataAdd,
            MemberRole::Parity => TargetRole::Parity,
        };
        let pf_opts = PreflightOpts {
            adopt: member.role() == MemberRole::Data && !force,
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
        let probed = probe_zero_touch_member(new_path, ro_lock.as_backing_ref())?;
        locks.push(ro_lock);

        ensure!(
            probed.usable_bytes >= member.usable_bytes,
            "rebind target {} for member '{}' is too small: {} bytes < required {} bytes",
            new_path.display(),
            member.label(),
            probed.usable_bytes,
            member.usable_bytes
        );

        updates.push((
            member.part_uuid.into(),
            probed.part_uuid.into(),
            member.label(),
            new_path.clone(),
        ));
    }

    let mut preview = lp.meta.clone();
    for (old_uuid, new_uuid, _, _) in &updates {
        let old_pu = PayloadPartUuid::from_guid(old_uuid.as_guid()).expect("member uuid non-zero");
        let new_pu = PayloadPartUuid::from_guid(new_uuid.as_guid()).expect("probed uuid non-zero");
        if let Some(mm) = preview.members.iter_mut().find(|x| x.part_uuid == old_pu) {
            mm.part_uuid = new_pu;
        }
    }
    preview
        .validate()
        .context("rebind produces invalid pool config")?;

    let (seqno, _) = sync_and_commit_offline_update(
        lp,
        None,
        Vec::new(),
        "commit rebound member partition UUIDs",
        |m| {
            for (old_uuid, new_uuid, _, _) in &updates {
                let old_pu =
                    PayloadPartUuid::from_guid(old_uuid.as_guid()).expect("member uuid non-zero");
                let new_pu =
                    PayloadPartUuid::from_guid(new_uuid.as_guid()).expect("probed uuid non-zero");
                if let Some(mm) = m.members.iter_mut().find(|x| x.part_uuid == old_pu) {
                    mm.part_uuid = new_pu;
                }
            }
        },
    )?;

    drop(locks);

    Ok(RebindReport {
        array_name: lp.meta.array_name.to_string(),
        array_guid: lp.meta.array_guid.as_guid(),
        seqno,
        rebound: updates
            .into_iter()
            .map(|(_, new_uuid, label, path)| (label, new_uuid.as_guid(), path))
            .collect(),
    })
}
