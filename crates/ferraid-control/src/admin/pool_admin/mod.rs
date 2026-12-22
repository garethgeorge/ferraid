//! OFFLINE pool administration across [`ConfigPlacement::{All, Parity, Host}`]:
//!
//! - `open_pool_in` (`#[cfg(any(test, feature = "test-utils"))]`) — open a
//!   stopped pool offline across GPT Partition 2 replicas and host `config.img`
//!   replicas.
//! - `add_data_disks_with_cas` (plus `test-utils` `add_data_disks_with_options`)
//!   — grow a stopped pool with new data disks (formatting Partition 1 +
//!   optional Partition 2 per `ConfigPlacement`, or `--keep-existing-data` GPT
//!   adoption).
//! - `remove_disk_with_cas` (plus `test-utils` `remove_disk_with_options` /
//!   `remove_disk_with_wipe`) — drop a parity member or a failed member,
//!   optionally wiping Ferraid metadata on removed disks and cleaning up stale
//!   host intent logs.
//! - `import_pool_with_cas` (plus `test-utils` `import_pool`) — foreign pool
//!   import: materializes local `config.img` replicas across equal host config
//!   directories from surviving Partition 2 replicas and bumps all parity
//!   epochs by default unless `--trust-existing-parity` is given.
//! - `rebind_disks_with_cas` (plus `test-utils` `rebind_disks_with_devices` /
//!   test-only `rebind_disks`) — explicitly rebind GPT `part_uuid` for stopped
//!   members without Partition 2 config metadata (`has_config == false`).
//! - `rename_pool_offline_with_cas` / `recover_pool_offline_with_cas` /
//!   `wipe_devices_for_pool_with_cas` (plus `test-utils` wrappers) — offline
//!   pool rename, recovery, and device wipe.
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
pub use grow::{AddOptions, AddReport, add_data_disks_with_cas};
#[cfg(any(test, feature = "test-utils"))]
pub use import::import_pool;
pub use import::{ImportReport, import_pool_with_cas};
pub use maintenance::{
    RecoverPoolReport, RenamePoolReport, WipeReport, recover_pool_offline_with_cas,
    rename_pool_offline_with_cas, wipe_devices_for_pool_with_cas,
};
#[cfg(any(test, feature = "test-utils"))]
pub use maintenance::{recover_pool_offline, rename_pool_offline, wipe_devices_for_pool};
#[cfg(test)]
pub use rebind::rebind_disks;
#[cfg(any(test, feature = "test-utils"))]
pub use rebind::rebind_disks_with_devices;
pub use rebind::{RebindReport, rebind_disks_with_cas};
pub use remove::{RemoveOptions, RemoveReport, remove_disk_with_cas};
#[cfg(any(test, feature = "test-utils"))]
pub use remove::{remove_disk_with_options, remove_disk_with_wipe};

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail, ensure};
use ferraid_core::config_store::{ConfigMirror, ReplicaId};
use ferraid_core::file_dev::FileDev;
use ferraid_core::meta::{ArrayMeta, Guid, MemberRole, MemberState, MetaPartUuid, PayloadPartUuid};

use ferraid_datapath::disk::assemble::{
    MirrorReplicaTag, OfflineDisk, OpenPoolOptions, open_offline_pool,
};
use ferraid_datapath::disk::device::{AnyExclusiveBacking, DeviceKey};
use ferraid_datapath::disk::host_config::{pool_intent_path, resolve_host_config_dirs};
use ferraid_datapath::disk::member_format::{
    format_host_intent_file, format_parity_intent, intent_params_with_epoch,
};
use ferraid_datapath::disk::planner::PlanCas;
use ferraid_datapath::disk::probe::ProbeOptions;
use ferraid_datapath::disk::select::{PoolLocality, SelectPoolOptions, select_pool};

/// A pool opened OFFLINE: the agreed config, its unified monomorphized
/// [`ConfigMirror<FileDev>`], located member handles, and held exclusive locks.
pub struct LocatedPool {
    /// The adopted (highest-seqno) config document.
    pub meta: ArrayMeta,
    /// Its committed seqno.
    pub seqno: u64,
    /// Unified monomorphized config mirror (`ReplicaId::Disk(meta_part_uuid)`
    /// Partition 2 slices followed by `ReplicaId::Host(idx)` `config.img` replicas),
    /// tagged 1:1 with [`MirrorReplicaTag`].
    pub mirror: ConfigMirror<FileDev, MirrorReplicaTag>,
    /// Located member disks by member GPT payload UUID (`part_uuid`).
    pub disks: BTreeMap<Guid, OfflineDisk>,
    /// Whether this pool has a local `config.img` in any configured host config dir.
    pub locality: PoolLocality,
    /// Equal host config directories used when opening this pool.
    pub host_config_dirs: Vec<PathBuf>,
    /// Effective base directory for daemon-owned host intent files
    /// (`<intent_dir>/<pool_id>/intent_<member_id>.img`) and `rebuild.state`.
    pub intent_log_dir: PathBuf,
    /// Exclusive `flock` handles kept alive for the lifetime of `LocatedPool`,
    /// ordered deterministically by [`DeviceKey`].
    pub(super) _locks: BTreeMap<DeviceKey, AnyExclusiveBacking>,
}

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

fn open_pool_internal(
    pool: &str,
    devices: &[PathBuf],
    host_config_dirs: &[PathBuf],
    allow_bind_errors: bool,
    rw_member_spec: Option<&str>,
) -> Result<LocatedPool> {
    let mut opts = OpenPoolOptions::for_pool(pool);
    opts.allow_degraded = true;
    opts.read_only = false;
    opts.allow_foreign = false;
    opts.host_config_dirs = host_config_dirs.to_vec();
    opts.intent_log_dir = None;
    opts.scan_dir = None;
    opts.auto_scan_when_empty = false;
    opts.reject_other_disk_pools = true;
    opts.allow_missing_payloads = true;
    opts.allow_bind_errors = allow_bind_errors || devices.is_empty();
    opts.rw_member_spec = rw_member_spec.map(str::to_string);

    let off = open_offline_pool(devices, &opts)?;

    Ok(LocatedPool {
        meta: off.meta,
        seqno: off.seqno,
        mirror: off.mirror,
        disks: off.disks,
        locality: off.locality,
        host_config_dirs: resolve_host_config_dirs(host_config_dirs),
        intent_log_dir: off.intent_log_dir,
        _locks: off.locks,
    })
}

/// Open `pool` offline from explicit member device paths (or host `config.img`
/// when `devices` is empty) across equal `host_config_dirs`.
#[cfg(any(test, feature = "test-utils"))]
pub fn open_pool_in(
    pool: &str,
    devices: &[PathBuf],
    host_config_dirs: &[PathBuf],
) -> Result<LocatedPool> {
    open_pool_internal(pool, devices, host_config_dirs, false, None)
}

/// Require every config-bearing `state: ok` member (except `skip`, if given) to
/// be among the located disks.
pub(super) fn require_ok_members_present(lp: &LocatedPool, skip: Option<Guid>) -> Result<()> {
    for m in &lp.meta.members {
        if m.state != MemberState::Ok || Some(m.part_uuid.as_guid()) == skip {
            continue;
        }
        if m.has_config() && !lp.disks.contains_key(&m.part_uuid.as_guid()) {
            bail!(
                "member {} ({}) is not among the given/scanned devices; every ok config-bearing \
                 member must be attached for offline pool changes",
                m.label(),
                m.part_uuid
            );
        }
    }
    Ok(())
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
    pub(super) lp: LocatedPool,
    _pool_lock: ferraid_datapath::disk::pool_lock::PoolLockGuard,
}

pub(super) fn open_pool_locked_with_cas(
    pool: &str,
    member_devices: &[PathBuf],
    host_config_dirs: &[PathBuf],
    run_dir: Option<&Path>,
    allow_bind_errors: bool,
    rw_member_spec: Option<&str>,
    cas: Option<&PlanCas>,
) -> Result<LockedPool> {
    // Global lock order: lockless select -> PoolLockGuard by GUID -> open (device flocks + 2PC).
    let selected = select_pool(
        pool,
        member_devices,
        &SelectPoolOptions {
            host_config_dirs: resolve_host_config_dirs(host_config_dirs),
            include_host_configs: true,
            reject_other_disk_pools: true,
            probe: ProbeOptions {
                skip_unreadable: false,
                scan_dir: None,
                auto_scan_when_empty: false,
            },
        },
    )?;
    let expected_guid = selected.array_guid;
    let pool_lock = acquire_pool_lock_for(run_dir, expected_guid)?;
    let lp = open_pool_internal(
        pool,
        member_devices,
        host_config_dirs,
        allow_bind_errors,
        rw_member_spec,
    )?;
    ensure!(
        lp.meta.array_guid.as_guid() == expected_guid,
        "pool GUID changed between select ({expected_guid}) and open ({})",
        lp.meta.array_guid
    );
    // Verify offline PlanCas strictly under `PoolLockGuard` + device `flock`s (`P2-K7`).
    if let Some(cas) = cas {
        cas.verify_under_lock(Some(lp.meta.array_guid.as_guid()), lp.seqno)?;
    }
    Ok(LockedPool {
        lp,
        _pool_lock: pool_lock,
    })
}

pub(super) fn sync_and_commit_offline_update(
    lp: &mut LocatedPool,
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
    lp: &LocatedPool,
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
