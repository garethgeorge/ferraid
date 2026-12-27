//! OFFLINE pool administration across [`ConfigPlacement::{OnDisk, Host}`]:
//!
//! All 7 existing-pool / wipe offline verbs implement [`super::op::OfflineOp`]:
//! - [`AddDisksOp`] (`grow.rs`)
//! - [`RemoveDiskOp`] (`remove.rs`)
//! - [`ImportPoolOp`] (`import.rs`)
//! - [`RebindDiskOp`] (`rebind.rs`)
//! - [`RenamePoolOp`], [`RecoverPoolOp`], [`WipeDisksOp`] (`maintenance.rs`)
//!
//! All offline verbs run only while no daemon serves the pool (synchronous
//! [`FileDev`] IO driven with `smol::block_on`) and strictly preserve the
//! crash-safety ordering invariant: every parity intent log is marked
//! ALL-DIRTY, durably, **before** any config commit that invalidates parity.

mod grow;
mod import;
mod maintenance;
mod rebind;
mod remove;
#[cfg(test)]
mod tests;

#[cfg(any(test, feature = "test-utils"))]
pub use grow::add_data_disks_with_options;
pub use grow::{AddDisksOp, AddOptions, AddReport};
#[cfg(any(test, feature = "test-utils"))]
pub use import::import_pool;
pub use import::{ImportPoolOp, ImportReport};
pub use maintenance::{
    RecoverPoolOp, RecoverPoolReport, RenamePoolOp, RenamePoolReport, WipeDisksOp, WipeReport,
};
#[cfg(any(test, feature = "test-utils"))]
pub use maintenance::{recover_pool_offline, rename_pool_offline, wipe_devices_for_pool};
#[cfg(test)]
pub use rebind::rebind_disks;
#[cfg(any(test, feature = "test-utils"))]
pub use rebind::rebind_disks_with_devices;
pub use rebind::{RebindDiskOp, RebindReport};
pub use remove::{RemoveDiskOp, RemoveOptions, RemoveReport};
#[cfg(any(test, feature = "test-utils"))]
pub use remove::{remove_disk_with_options, remove_disk_with_wipe};

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use ferraid_core::config_store::ReplicaId;
use ferraid_core::file_dev::FileDev;
use ferraid_core::meta::{ArrayMeta, Guid, MemberRole, MemberState, MetaPartUuid, PayloadPartUuid};

use ferraid_datapath::disk::assemble::{
    MirrorReplicaTag, OfflineDisk, OfflinePool, OpenPoolOptions, open_offline_pool_with_lock,
};
use ferraid_datapath::disk::device::DeviceKey;
use ferraid_datapath::disk::host_config::pool_intent_path;
use ferraid_datapath::disk::member_format::{
    format_host_intent_file, format_parity_intent, intent_params_with_epoch,
};

pub(super) fn disk_wipe_targets(d: &OfflineDisk) -> Vec<(DeviceKey, PathBuf)> {
    let mut out: Vec<(DeviceKey, PathBuf)> = Vec::new();
    let mut seen = BTreeSet::new();
    if let Some(k) = d.payload_key
        && seen.insert(k)
    {
        out.push((k, d.path.clone()));
    }
    if let Some(k) = d.meta_key
        && seen.insert(k)
    {
        out.push((k, d.path.clone()));
    }
    if let Some(k) = d.intent_key
        && seen.insert(k)
    {
        out.push((k, d.intent_path.clone().unwrap_or_else(|| d.path.clone())));
    }
    out
}

fn offline_open_options(
    pool: &str,
    devices: &[PathBuf],
    host_config_dir: Option<&Path>,
    allow_bind_errors: bool,
    rw_member_spec: Option<&str>,
) -> OpenPoolOptions {
    let mut opts = OpenPoolOptions::for_pool(pool);
    opts.allow_degraded = true;
    opts.read_only = false;
    opts.allow_foreign = false;
    opts.host_config_dir = host_config_dir.map(Path::to_path_buf);
    opts.intent_log_dir = None;
    opts.scan_dir = None;
    opts.auto_scan_when_empty = false;
    opts.reject_other_disk_pools = true;
    opts.allow_missing_payloads = true;
    opts.allow_bind_errors = allow_bind_errors || devices.is_empty();
    opts.rw_member_spec = rw_member_spec.map(str::to_string);
    opts
}

/// Open `pool` offline from explicit member device paths (or host `config.img`
/// when `devices` is empty) using the configured `host_config_dir`.
#[cfg(any(test, feature = "test-utils"))]
pub fn open_pool_in(
    pool: &str,
    devices: &[PathBuf],
    host_config_dir: Option<&Path>,
) -> Result<OfflinePool> {
    let opts = offline_open_options(pool, devices, host_config_dir, false, None);
    ferraid_datapath::disk::assemble::open_offline_pool(devices, &opts)
}

pub(super) fn acquire_pool_lock_for(
    run_dir: Option<&Path>,
    pool_guid: Guid,
) -> Result<ferraid_datapath::disk::pool_lock::PoolLockGuard> {
    let effective = ferraid_datapath::disk::pool_lock::resolve_run_dir(run_dir);
    let lock_path = ferraid_datapath::disk::pool_lock::pool_lock_path(&effective, pool_guid);
    let lock = ferraid_datapath::disk::pool_lock::PoolLockGuard::acquire(&lock_path)?;
    let ublk_path = ferraid_datapath::disk::pool_lock::ublk_json_path(&effective, pool_guid);
    // Refuse offline mutations whenever `ublk.json` exists (valid OR corrupt),
    // because orphaned quiesced kernel ublk devices may still be attached.
    match std::fs::symlink_metadata(&ublk_path) {
        Ok(_) => Err(crate::control::errors::CliExitError::conflict(
            format!(
                "pool {pool_guid} has quiesced ublk devices recorded in {}; restart the pool to recover them or run `ferraid down --force` first",
                ublk_path.display()
            ),
            None,
        )
        .into()),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(lock),
        Err(e) => {
            Err(e).with_context(|| format!("inspect ublk recovery table {}", ublk_path.display()))
        }
    }
}

pub(super) struct LockedPool {
    pub(super) lp: OfflinePool,
    _pool_lock: ferraid_datapath::disk::pool_lock::PoolLockGuard,
}

pub(super) fn open_pool_locked(
    pool: &str,
    member_devices: &[PathBuf],
    host_config_dir: Option<&Path>,
    run_dir: Option<&Path>,
    allow_bind_errors: bool,
    rw_member_spec: Option<&str>,
) -> Result<LockedPool> {
    // Global lock order in a single `select_pool` pass:
    // lockless Phase 1 -> PoolLockGuard by GUID -> ExclusiveBacking + Phase 2.
    let opts = offline_open_options(
        pool,
        member_devices,
        host_config_dir,
        allow_bind_errors,
        rw_member_spec,
    );
    let (lp, pool_lock) = open_offline_pool_with_lock(member_devices, &opts, |guid| {
        acquire_pool_lock_for(run_dir, guid)
    })?;
    Ok(LockedPool {
        lp,
        _pool_lock: pool_lock,
    })
}

pub(super) fn sync_and_commit_offline_update(
    lp: &mut OfflinePool,
    exclude: Option<PayloadPartUuid>,
    extra: Vec<(PayloadPartUuid, MetaPartUuid, FileDev)>,
    context: &str,
    edit: impl FnOnce(&mut ArrayMeta),
) -> Result<(u64, usize)> {
    let extra_pus: BTreeSet<PayloadPartUuid> = extra.iter().map(|(g, _, _)| *g).collect();
    lp.mirror.retain_replicas_with_tag(|_id, tag| match tag {
        MirrorReplicaTag::Host(_) => true,
        MirrorReplicaTag::Disk(g) => {
            Some(*g) != exclude
                && !extra_pus.contains(g)
                && lp
                    .meta
                    .member(*g)
                    .is_some_and(|m| m.state == MemberState::Ok && m.has_config())
        }
    });

    for (part_uuid, meta_pu, dev) in extra {
        lp.mirror.push_replica_tagged(
            dev,
            ReplicaId::Disk(meta_pu),
            MirrorReplicaTag::Disk(part_uuid),
        );
    }

    let replica_count = lp.mirror.total_replicas();
    let seqno = smol::block_on(lp.mirror.update(edit)).with_context(|| context.to_string())?;
    lp.meta = lp.mirror.current();
    lp.seqno = seqno;
    Ok((seqno, replica_count))
}

/// Recreate every `state: ok` parity member's intent log (except `exclude`, if
/// given) ALL-DIRTY with `parity_cover` at each parity member's own
/// `parity_epoch`. Callers MUST run this BEFORE their config commit.
pub(super) fn mark_all_parity_dirty(
    lp: &OfflinePool,
    parity_cover: u64,
    exclude: Option<Guid>,
    override_intent_dir: Option<&Path>,
) -> Result<usize> {
    let uuid = *lp.meta.array_guid.as_bytes();
    let pool_id = lp.meta.array_guid.to_hex();
    let region_size = lp.meta.region_size;
    let mut rewritten = 0usize;
    let intent_dir = override_intent_dir
        .map(Path::to_path_buf)
        .unwrap_or_else(|| lp.intent_log_dir.clone());

    for m in lp.meta.members_of(MemberRole::Parity) {
        if m.state != MemberState::Ok || Some(m.part_uuid.as_guid()) == exclude {
            continue;
        }
        let iparams = intent_params_with_epoch(
            uuid,
            *m.part_uuid.as_bytes(),
            region_size,
            parity_cover,
            m.parity_epoch(),
        );
        if m.intent_part_uuid().is_some() {
            let Some(d) = lp.disks.get(&m.part_uuid.as_guid()) else {
                bail!(
                    "parity member {} dedicated intent partition device must be present",
                    m.label()
                );
            };
            let idev = d
                .intent_part
                .as_ref()
                .map(|(dev, _)| dev.clone())
                .ok_or_else(|| {
                    anyhow::anyhow!(
                        "parity disk {} dedicated intent partition not found",
                        d.path.display()
                    )
                })?;
            smol::block_on(format_parity_intent(idev, &iparams))
                .with_context(|| format!("recreate dedicated intent partition on {}", m.label()))?;
        } else {
            let ipath = pool_intent_path(&intent_dir, &pool_id, &m.part_uuid.to_hex());
            format_host_intent_file(&ipath, &iparams)
                .with_context(|| format!("recreate host intent log for {}", m.label()))?;
        }
        rewritten += 1;
    }

    Ok(rewritten)
}
