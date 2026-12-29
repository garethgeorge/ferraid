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

pub use grow::{AddDisksOp, AddOptions, AddParityResyncKind, AddReport, DataClearMode};
#[cfg(any(test, feature = "test-utils"))]
pub use grow::{add_data_disks_with_options, add_disks_with_options};
#[cfg(any(test, feature = "test-utils"))]
pub use import::import_pool;
pub use import::{ImportPoolOp, ImportReport};
pub use maintenance::{
    RecoverPoolOp, RecoverPoolReport, RenamePoolOp, RenamePoolReport, WipeDisksOp, WipeReport,
};
#[cfg(any(test, feature = "test-utils"))]
pub use maintenance::{recover_pool_offline, rename_pool_offline, wipe_devices_for_pool};
#[cfg(any(test, feature = "test-utils"))]
pub use rebind::rebind_disks;
pub use rebind::{RebindDiskOp, RebindReport};
pub use remove::{RemoveDiskOp, RemoveOptions, RemoveReport};
#[cfg(any(test, feature = "test-utils"))]
pub use remove::{remove_disk_with_options, remove_disk_with_wipe};

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail, ensure};
use ferraid_core::blockdev::BlockDev;
use ferraid_core::config_store::ReplicaId;
use ferraid_core::file_dev::FileDev;
use ferraid_core::meta::{
    ArrayMeta, Guid, MemberMeta, MemberRole, MemberState, MetaPartUuid, PayloadPartUuid,
};

use ferraid_datapath::disk::assemble::{
    MirrorReplicaTag, OfflineDisk, OfflinePool, OpenPoolOptions, open_offline_pool_with_lock,
};
use ferraid_datapath::disk::device::{DeviceKey, ReadWrite, open_exclusive_backing};
use ferraid_datapath::disk::host_config::pool_intent_path;
use ferraid_datapath::disk::member_format::{
    ensure_external_intent_file, format_parity_intent, format_parity_intent_with_dirty,
    intent_params_with_epoch, open_parity_intent,
};
use ferraid_datapath::disk::probe::ScanConfig;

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
    scan: &ScanConfig,
    host_config_dir: Option<&Path>,
    allow_bind_errors: bool,
    allow_missing_disks: bool,
    rw_member_spec: Option<&str>,
) -> OpenPoolOptions {
    let mut opts = OpenPoolOptions::for_pool(pool);
    opts.allow_missing_disks = allow_missing_disks;
    opts.read_only = false;
    opts.allow_foreign = false;
    opts.host_config_dir = host_config_dir.map(Path::to_path_buf);
    opts.intent_log_dir = None;
    opts.scan = scan.clone();
    opts.allow_missing_payloads = true;
    opts.allow_bind_errors = allow_bind_errors;
    opts.rw_member_spec = rw_member_spec.map(str::to_string);
    opts
}

/// Open `pool` offline using `scan` and the configured `host_config_dir`.
#[cfg(any(test, feature = "test-utils"))]
pub fn open_pool_in(
    pool: &str,
    scan: &ScanConfig,
    host_config_dir: Option<&Path>,
) -> Result<OfflinePool> {
    let opts = offline_open_options(pool, scan, host_config_dir, false, false, None);
    ferraid_datapath::disk::assemble::open_offline_pool(&opts)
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
    scan: &ScanConfig,
    host_config_dir: Option<&Path>,
    run_dir: Option<&Path>,
    allow_bind_errors: bool,
    allow_missing_disks: bool,
    rw_member_spec: Option<&str>,
) -> Result<LockedPool> {
    // Global lock order in a single `select_pool` pass:
    // lockless Phase 1 -> PoolLockGuard by GUID -> ExclusiveBacking + Phase 2.
    let opts = offline_open_options(
        pool,
        scan,
        host_config_dir,
        allow_bind_errors,
        allow_missing_disks,
        rw_member_spec,
    );
    let (lp, pool_lock) =
        open_offline_pool_with_lock(&opts, |guid| acquire_pool_lock_for(run_dir, guid))?;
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

fn resolve_parity_intent_dev(
    lp: &OfflinePool,
    m: &MemberMeta,
    intent_dir: &Path,
    pool_id: &str,
    min_bytes: u64,
) -> Result<FileDev> {
    if m.intent_part_uuid().is_some() {
        let Some(d) = lp.disks.get(&m.part_uuid.as_guid()) else {
            bail!(
                "parity member {} dedicated intent partition device must be present",
                m.label()
            );
        };
        let dev = d
            .intent_part
            .as_ref()
            .map(|(dev, _)| dev.clone())
            .ok_or_else(|| {
                anyhow::anyhow!(
                    "parity disk {} dedicated intent partition not found",
                    d.path.display()
                )
            })?;
        ensure!(
            dev.len_bytes() >= min_bytes,
            "parity member {} dedicated intent partition ({} B) is too small ({} B required)",
            m.label(),
            dev.len_bytes(),
            min_bytes
        );
        Ok(dev)
    } else {
        let ipath = pool_intent_path(intent_dir, pool_id, &m.part_uuid.to_hex());
        ensure_external_intent_file(&ipath, min_bytes)?;
        open_exclusive_backing::<ReadWrite>(&ipath)
            .with_context(|| format!("open host intent file {}", ipath.display()))?
            .into_file_dev()
    }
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
        let idev =
            resolve_parity_intent_dev(lp, m, &intent_dir, &pool_id, iparams.device_len_required())?;
        smol::block_on(format_parity_intent(idev, &iparams))
            .with_context(|| format!("recreate intent log on {}", m.label()))?;
        rewritten += 1;
    }

    Ok(rewritten)
}

/// Update every `state: ok` existing parity member's intent log when adding
/// `--precleared` data disk(s) exposes new non-`Clearing` coverage
/// `[dirty_start_offset..dirty_end_offset)` while resizing total intent-log
/// geometry from `old_intent_cover` to `new_intent_cover`
/// (`new_intent_cover >= old_intent_cover`, `dirty_end_offset > dirty_start_offset`,
/// `dirty_end_offset <= new_intent_cover`).
///
/// Keeping `new_intent_cover` distinct from `dirty_end_offset` handles adding a
/// `--precleared` disk after an un-cleared larger `MemberState::Clearing` disk:
/// `[dirty_start_offset..dirty_end_offset)` is marked dirty for boot recovery
/// while any remaining `[dirty_end_offset..new_intent_cover)` tail stays clean
/// for the still-`Clearing` disk's online `ParityTail` pass.
///
/// Preserves existing clean prefix regions `[0..dirty_start_offset / region_size)`
/// and any pre-existing dirty bits. If an existing parity member's intent log is
/// missing, corrupt, or fails geometry/epoch checks, falls back conservatively
/// to ALL-DIRTY at `new_intent_cover`. Callers MUST run this BEFORE their
/// config commit.
pub(super) fn mark_parity_tail_dirty(
    lp: &OfflinePool,
    old_intent_cover: u64,
    new_intent_cover: u64,
    dirty_start_offset: u64,
    dirty_end_offset: u64,
    override_intent_dir: Option<&Path>,
) -> Result<(usize, u64)> {
    ensure!(
        new_intent_cover >= old_intent_cover
            && dirty_end_offset > dirty_start_offset
            && dirty_end_offset <= new_intent_cover,
        "mark_parity_tail_dirty invalid bounds (intent {old_intent_cover}->{new_intent_cover}, \
         dirty [{dirty_start_offset}..{dirty_end_offset}))"
    );
    let uuid = *lp.meta.array_guid.as_bytes();
    let pool_id = lp.meta.array_guid.to_hex();
    let region_size = lp.meta.region_size;
    let old_region_count = old_intent_cover.div_ceil(region_size).max(1);
    let new_region_count = new_intent_cover.div_ceil(region_size).max(1);
    let tail_start_region = dirty_start_offset / region_size;
    let tail_end_region = dirty_end_offset.div_ceil(region_size).min(new_region_count);
    let tail_regions = tail_end_region.saturating_sub(tail_start_region);
    let intent_dir = override_intent_dir
        .map(Path::to_path_buf)
        .unwrap_or_else(|| lp.intent_log_dir.clone());

    let mut updated = 0usize;
    for m in lp.meta.members_of(MemberRole::Parity) {
        if m.state != MemberState::Ok {
            continue;
        }
        let old_iparams = intent_params_with_epoch(
            uuid,
            *m.part_uuid.as_bytes(),
            region_size,
            old_intent_cover,
            m.parity_epoch(),
        );
        let new_iparams = intent_params_with_epoch(
            uuid,
            *m.part_uuid.as_bytes(),
            region_size,
            new_intent_cover,
            m.parity_epoch(),
        );
        let idev = resolve_parity_intent_dev(
            lp,
            m,
            &intent_dir,
            &pool_id,
            new_iparams.device_len_required(),
        )?;

        let existing = smol::block_on(open_parity_intent(idev.clone(), uuid, Some(&old_iparams)))
            .with_context(|| format!("open existing intent log on {}", m.label()))?;
        match existing {
            None => {
                smol::block_on(format_parity_intent(idev, &new_iparams)).with_context(|| {
                    format!("recreate missing/stale intent log on {}", m.label())
                })?;
            }
            Some(log) if new_region_count == old_region_count => {
                smol::block_on(log.mark_dirty(tail_start_region..tail_end_region))
                    .with_context(|| format!("mark tail region(s) dirty on {}", m.label()))?;
            }
            Some(log) => {
                let mut dirty: Vec<u64> = log
                    .dirty_regions()
                    .into_iter()
                    .filter(|&r| r < new_region_count)
                    .collect();
                dirty.extend(tail_start_region..tail_end_region);
                drop(log);
                smol::block_on(format_parity_intent_with_dirty(idev, &new_iparams, dirty))
                    .with_context(|| {
                        format!("expand intent log with tail dirty bits on {}", m.label())
                    })?;
            }
        }
        updated += 1;
    }

    Ok((updated, tail_regions))
}

/// Shared clean intent-log resize helper used by [`expand_parity_intent_clean`]
/// and [`shrink_parity_intent_clean`].
///
/// When `new_region_count == old_region_count`, existing logs already have the
/// exact right geometry and remain untouched (`Ok(0)`). Otherwise re-formats
/// every `MemberState::Ok` parity intent log at `new_parity_cover` via
/// `format_parity_intent_with_dirty`, preserving ONLY pre-existing dirty bits
/// `< keep_limit` (leaving newly expanded tail regions clean so boot recovery
/// never blocks). Missing/corrupt logs fall back conservatively to ALL-DIRTY.
fn resize_parity_intent_clean(
    lp: &OfflinePool,
    old_parity_cover: u64,
    new_parity_cover: u64,
    override_intent_dir: Option<&Path>,
    op_verb: &str,
) -> Result<usize> {
    let region_size = lp.meta.region_size;
    let old_region_count = old_parity_cover.div_ceil(region_size).max(1);
    let new_region_count = new_parity_cover.div_ceil(region_size).max(1);
    if new_region_count == old_region_count {
        return Ok(0);
    }

    let uuid = *lp.meta.array_guid.as_bytes();
    let pool_id = lp.meta.array_guid.to_hex();
    let keep_limit = old_region_count.min(new_region_count);
    let intent_dir = override_intent_dir
        .map(Path::to_path_buf)
        .unwrap_or_else(|| lp.intent_log_dir.clone());

    let mut updated = 0usize;
    for m in lp.meta.members_of(MemberRole::Parity) {
        if m.state != MemberState::Ok {
            continue;
        }
        let old_iparams = intent_params_with_epoch(
            uuid,
            *m.part_uuid.as_bytes(),
            region_size,
            old_parity_cover,
            m.parity_epoch(),
        );
        let new_iparams = intent_params_with_epoch(
            uuid,
            *m.part_uuid.as_bytes(),
            region_size,
            new_parity_cover,
            m.parity_epoch(),
        );
        let req_bytes = old_iparams
            .device_len_required()
            .max(new_iparams.device_len_required());
        let idev = resolve_parity_intent_dev(lp, m, &intent_dir, &pool_id, req_bytes)?;

        let existing = smol::block_on(open_parity_intent(idev.clone(), uuid, Some(&old_iparams)))
            .with_context(|| format!("open existing intent log on {}", m.label()))?;
        match existing {
            None => {
                smol::block_on(format_parity_intent(idev, &new_iparams)).with_context(|| {
                    format!("recreate missing/stale intent log on {}", m.label())
                })?;
            }
            Some(log) => {
                let dirty: Vec<u64> = log
                    .dirty_regions()
                    .into_iter()
                    .filter(|&r| r < keep_limit)
                    .collect();
                drop(log);
                smol::block_on(format_parity_intent_with_dirty(idev, &new_iparams, dirty))
                    .with_context(|| format!("{op_verb} intent log cleanly on {}", m.label()))?;
            }
        }
        updated += 1;
    }

    Ok(updated)
}

/// Cleanly expand every `MemberState::Ok` parity member's intent log when
/// adding `MemberState::Clearing` data disk(s) grows `parity_cover` from
/// `old_parity_cover` to `new_parity_cover` (`new_parity_cover > old_parity_cover`).
///
/// Preserves ONLY pre-existing dirty bits `< old_region_count`; newly added
/// tail regions stay clean so boot `recover()` does not block (online
/// `ClearJob::ParityTail` zeroes and flushes the tail before promoting any
/// clearing disk). Callers MUST run this BEFORE their config commit.
pub(super) fn expand_parity_intent_clean(
    lp: &OfflinePool,
    old_parity_cover: u64,
    new_parity_cover: u64,
    override_intent_dir: Option<&Path>,
) -> Result<usize> {
    ensure!(
        new_parity_cover > old_parity_cover,
        "expand_parity_intent_clean requires expanded parity_cover ({new_parity_cover} > {old_parity_cover})"
    );
    resize_parity_intent_clean(
        lp,
        old_parity_cover,
        new_parity_cover,
        override_intent_dir,
        "expand",
    )
}

/// Cleanly shrink every `MemberState::Ok` parity member's intent log when
/// removing a `MemberState::Clearing` data disk shrinks `parity_cover` from
/// `old_parity_cover` to `new_parity_cover` (`new_parity_cover < old_parity_cover`).
///
/// Preserves pre-existing dirty bits `< new_region_count` with zero resync.
/// Callers MUST run this BEFORE their config commit.
pub(super) fn shrink_parity_intent_clean(
    lp: &OfflinePool,
    old_parity_cover: u64,
    new_parity_cover: u64,
    override_intent_dir: Option<&Path>,
) -> Result<usize> {
    ensure!(
        new_parity_cover < old_parity_cover,
        "shrink_parity_intent_clean requires shrunk parity_cover ({new_parity_cover} < {old_parity_cover})"
    );
    resize_parity_intent_clean(
        lp,
        old_parity_cover,
        new_parity_cover,
        override_intent_dir,
        "shrink",
    )
}
