//! OFFLINE pool administration across [`ConfigPlacement::{All, Parity, Host}`]:
//!
//! - `open_pool` / `open_pool_in` — open a stopped pool offline across GPT
//!   Partition 2 replicas and host `config.img` replicas.
//! - `add_data_disks` / `add_data_disks_with_options` — grow a stopped pool
//!   with new data disks (formatting Partition 1 + optional Partition 2 per
//!   `ConfigPlacement`, or `--keep-existing-data` GPT adoption).
//! - `remove_disk` / `remove_disk_with_options` / `remove_disk_with_wipe` —
//!   drop a parity member or a failed member, optionally wiping Ferraid
//!   metadata on removed disks and cleaning up stale host intent logs.
//! - `import_pool` — foreign pool import: materializes local `config.img`
//!   replicas across equal host config directories from surviving Partition 2
//!   replicas and bumps all parity epochs by default unless
//!   `--trust-existing-parity` is given.
//! - `rebind_disks` — explicitly rebind GPT `part_uuid` for stopped members
//!   without Partition 2 config metadata (`has_config == false`).
//!
//! All offline verbs run only while no daemon serves the pool (synchronous
//! [`FileDev`] IO driven with `smol::block_on`) and strictly preserve the
//! crash-safety ordering invariant: every parity intent log is marked
//! ALL-DIRTY, durably, **before** any config commit that invalidates parity.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail, ensure};
use ferraid_core::blockdev::BlockDev;
use ferraid_core::config_store::{ConfigMirror, ReplicaId};
use ferraid_core::file_dev::FileDev;
use ferraid_core::intent::IntentLog;
use ferraid_core::layout::ArrayLayout;
use ferraid_core::meta::{
    ArrayMeta, ConfigPlacement, Guid, MemberMeta, MemberRole, MemberState, MetaPartUuid, PartUuid,
    PayloadPartUuid, PoolGuid, PoolName,
};
use ferraid_core::parity::{MAX_DATA_DISKS, MAX_DATA_SLOT};

use crate::admin::pool_create::{
    DataInitMode, HostFileStaging, LockedMemberTarget, PlannedMemberDisk,
    best_effort_udevadm_settle, commit_planned_member, plan_member_disk,
};
use ferraid_datapath::disk::assemble::{
    MirrorReplicaTag, OfflineDisk, OpenPoolOptions, open_offline_pool,
};
use ferraid_datapath::disk::device::{
    AnyExclusiveBacking, DeviceKey, ExclusiveBacking, ReadOnly, ReadWrite, is_block_partition,
    lookup_kernel_partition_for_dev, open_exclusive_backing, open_inspect_backing,
};
use ferraid_datapath::disk::host_config::{
    effective_intent_dir, host_config_paths_for_pool, matches_pool_selector, pool_intent_path,
    resolve_host_config_dirs, scan_host_configs_in_dirs,
};
use ferraid_datapath::disk::member_format::{
    WipeScope, format_host_intent_file, format_parity_intent, intent_params_with_epoch,
    placement_tail_policy, probe_zero_touch_member, wipe_member_slices_locked,
};
use ferraid_datapath::disk::planner::PlanCas;
use ferraid_datapath::disk::preflight::{
    PreflightOpts, TargetRole, check_mounts_and_holders_for_backing, dedup_canonical_devices,
    preflight_and_lock,
};
use ferraid_datapath::disk::probe::ProbeOptions;
use ferraid_datapath::disk::rebuild_state::{
    read_rebuild_state, rebuild_state_path, remove_rebuild_state,
};
use ferraid_datapath::disk::select::{
    PoolLocality, SelectPoolOptions, classify_pool_locality, select_pool,
};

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
    _locks: BTreeMap<DeviceKey, AnyExclusiveBacking>,
}

fn disk_wipe_targets(d: &OfflineDisk) -> Vec<(DeviceKey, PathBuf)> {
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
        out.push((k, d.meta_path.clone().unwrap_or_else(|| d.path.clone())));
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
fn require_ok_members_present(lp: &LocatedPool, skip: Option<Guid>) -> Result<()> {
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

fn acquire_pool_lock_for(
    run_dir: Option<&Path>,
    pool_guid: Guid,
) -> Result<ferraid_datapath::disk::pool_lock::PoolLockGuard> {
    let effective = ferraid_datapath::disk::pool_lock::resolve_run_dir(run_dir);
    let lock_path = ferraid_datapath::disk::pool_lock::pool_lock_path(&effective, pool_guid);
    ferraid_datapath::disk::pool_lock::PoolLockGuard::acquire(&lock_path)
}

struct LockedPool {
    lp: LocatedPool,
    _pool_lock: ferraid_datapath::disk::pool_lock::PoolLockGuard,
}

fn open_pool_locked_with_cas(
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

fn sync_and_commit_offline_update(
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
fn mark_all_parity_dirty(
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
fn remove_disk_inner(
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

fn remove_disk_inner_with_wiper(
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

fn allocate_data_slots(meta: &ArrayMeta, count: usize) -> Result<Vec<u8>> {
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

// ---- Offline `import` ------------------------------------------------------

/// Summary of [`import_pool`], for the CLI to print.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ImportReport {
    pub array_name: String,
    pub array_guid: Guid,
    pub config_placement: ConfigPlacement,
    pub seqno: u64,
    pub assumed_clean: bool,
    pub epochs_bumped: usize,
    pub was_foreign: bool,
    pub config_paths: Vec<PathBuf>,
}

/// Import a foreign pool onto this host from any surviving Partition 2
/// replicas (data and/or parity alike):
/// - Refuses if the pool is running locally.
/// - Assembles `ConfigMirror<FileDev>` pointing at equal local `config.img` replicas.
/// - Unless `assume_clean == true`, bumps every parity member's
///   `parity_epoch += 1` so stale `IntentLog` headers are fenced on first start.
/// - Commits `S+1` via 2PC across all active member Partition 2s + equal local
///   `config.img` directories.
#[cfg(any(test, feature = "test-utils"))]
pub fn import_pool(
    pool: &str,
    devices: &[PathBuf],
    scan_dir: Option<&Path>,
    assume_clean: bool,
    host_config_dirs: &[PathBuf],
    run_dir: Option<&Path>,
) -> Result<ImportReport> {
    import_pool_with_cas(
        pool,
        devices,
        scan_dir,
        assume_clean,
        host_config_dirs,
        run_dir,
        None,
    )
}

/// Like [`import_pool`], verifying `cas` strictly under `PoolLockGuard` and
/// locked on-disk replicas before creating host config files or committing (`P2-K7`).
pub fn import_pool_with_cas(
    pool: &str,
    devices: &[PathBuf],
    scan_dir: Option<&Path>,
    assume_clean: bool,
    host_config_dirs: &[PathBuf],
    run_dir: Option<&Path>,
    cas: Option<&PlanCas>,
) -> Result<ImportReport> {
    let pool = pool.trim();
    ensure!(!pool.is_empty(), "pool name or GUID prefix is required");

    let host_dirs = resolve_host_config_dirs(host_config_dirs);
    let selected = select_pool(
        pool,
        devices,
        &SelectPoolOptions {
            host_config_dirs: host_dirs.clone(),
            include_host_configs: false,
            reject_other_disk_pools: false,
            probe: ProbeOptions {
                skip_unreadable: devices.is_empty(),
                scan_dir: scan_dir.map(Path::to_path_buf),
                auto_scan_when_empty: true,
            },
        },
    )?;
    let array_guid = selected.array_guid;
    let reps = selected.disk_config_slices;
    ensure!(
        !reps.is_empty(),
        "no on-disk Partition 2 config replicas found for pool '{pool}'"
    );

    let _pool_lock = acquire_pool_lock_for(run_dir, array_guid)?;

    let locality = classify_pool_locality(array_guid, &host_dirs);
    ensure!(
        locality != PoolLocality::Local,
        "pool '{pool}' ({array_guid}) is already local in [{}]; nothing to import",
        host_dirs
            .iter()
            .map(|d| d.display().to_string())
            .collect::<Vec<_>>()
            .join(", ")
    );
    let was_foreign = locality == PoolLocality::Foreign;
    let intent_dir = effective_intent_dir(None, &host_dirs);

    // Validate host config count before creating any host files.
    let cfg_paths = host_config_paths_for_pool(&host_dirs, array_guid);
    let expected_host_replicas =
        u16::try_from(cfg_paths.len()).context("too many host config directories for u16")?;
    if expected_host_replicas > ferraid_core::meta::MAX_HOST_CONFIG_REPLICAS {
        bail!(
            "too many host config directories ({expected_host_replicas} > {})",
            ferraid_core::meta::MAX_HOST_CONFIG_REPLICAS
        );
    }

    // Global lock order: PoolLockGuard -> ExclusiveBacking(RW) sorted by DeviceKey -> host files.
    let mut reps = reps;
    reps.sort_by_key(|r| r.key);
    let mut locked_devs: BTreeMap<DeviceKey, FileDev> = BTreeMap::new();
    let mut replica_inputs: Vec<(FileDev, ReplicaId)> = Vec::new();
    for rep in &reps {
        let meta_pu = rep.part_uuid.ok_or_else(|| {
            anyhow::anyhow!(
                "metadata partition {} is missing valid non-zero PARTUUID",
                rep.path.display()
            )
        })?;
        let fdev = if let Some(d) = locked_devs.get(&rep.key) {
            d.clone()
        } else {
            let backing = open_exclusive_backing::<ReadWrite>(&rep.path)
                .with_context(|| format!("lock/open {}", rep.path.display()))?;
            ensure!(
                backing.key() == rep.key,
                "device {} changed identity before lock acquisition; refusing import",
                rep.path.display()
            );
            let d = backing.into_file_dev()?;
            locked_devs.insert(rep.key, d.clone());
            d
        };
        let slice = fdev
            .slice(rep.slice_off, rep.slice_len)
            .with_context(|| format!("metadata slice on {}", rep.path.display()))?;
        replica_inputs.push((slice, ReplicaId::Disk(meta_pu)));
    }

    // RAII staging guard declared BEFORE open fds so any error before `try_update`
    // succeeds closes handles first and rolls back newly created host files/dirs.
    let mut staging = HostFileStaging::new();
    let mut preopened_intents: Vec<(ferraid_core::intent::IntentParams, FileDev)> = Vec::new();

    for (host_idx, cfg_path) in cfg_paths.iter().enumerate() {
        let hdev = staging.stage_config_img(cfg_path)?;
        replica_inputs.push((hdev, ReplicaId::Host(host_idx)));
    }

    let pool_guid = PoolGuid::try_from(array_guid).context("pool GUID must be non-zero")?;
    let mut mirror = smol::block_on(ConfigMirror::read_agree(replica_inputs, Some(&pool_guid)))
        .with_context(|| format!("assemble config for import of '{pool}'"))?;

    let agreed = mirror.current();
    // Verify offline PlanCas strictly under `PoolLockGuard` + locked replicas BEFORE
    // committing `try_update` (`P2-K7`).
    if let Some(cas) = cas {
        cas.verify_under_lock(Some(array_guid), mirror.seqno())?;
    }
    let active_meta_uuids: BTreeSet<MetaPartUuid> = agreed
        .members
        .iter()
        .filter(|m| m.state == MemberState::Ok)
        .filter_map(|m| m.meta_part_uuid)
        .collect();
    mirror.retain_replicas_by_id(|id| match id {
        ReplicaId::Disk(meta_uuid) => active_meta_uuids.contains(&meta_uuid),
        ReplicaId::Host(_) => true,
    });

    // Pre-stage and lock `assume_clean` host intent files BEFORE `try_update` so an
    // unwritable intent dir rolls back host `config.img` and leaves the pool `Foreign`.
    if assume_clean {
        let layout = agreed.to_layout().context("imported layout invalid")?;
        let data_usables = agreed.members_of(MemberRole::Data).map(|m| m.usable_bytes);
        let parity_cover =
            layout.required_parity_len_aligned(data_usables, u64::from(agreed.io_align));
        let pool_id = agreed.array_guid.to_hex();
        for m in agreed.members_of(MemberRole::Parity) {
            if m.state != MemberState::Ok || m.intent_part_uuid().is_some() {
                continue;
            }
            let ipath = pool_intent_path(&intent_dir, &pool_id, &m.part_uuid.to_hex());
            let iparams = intent_params_with_epoch(
                *agreed.array_guid.as_bytes(),
                *m.part_uuid.as_bytes(),
                agreed.region_size,
                parity_cover,
                m.parity_epoch(),
            );
            let idev = staging.stage_intent_file(&ipath, iparams.device_len_required())?;
            preopened_intents.push((iparams, idev));
        }
    }

    let (seqno, epochs_bumped) = smol::block_on(mirror.try_update(|m| {
        m.expected_host_replicas = expected_host_replicas;
        if !assume_clean {
            m.bump_all_parity_epochs()
        } else {
            Ok(0)
        }
    }))
    .context("commit imported pool config")?;
    staging.disarm();

    let final_meta = mirror.current();
    drop(mirror);
    drop(locked_devs);

    for (iparams, idev) in preopened_intents {
        let log = smol::block_on(IntentLog::create(idev, iparams))
            .context("init clean imported intent")?;
        smol::block_on(log.set_clean_shutdown()).context("seal clean imported intent")?;
    }

    Ok(ImportReport {
        array_name: final_meta.array_name.into_string(),
        array_guid: final_meta.array_guid.as_guid(),
        config_placement: final_meta.config_placement,
        seqno,
        assumed_clean: assume_clean,
        epochs_bumped,
        was_foreign,
        config_paths: cfg_paths,
    })
}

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

/// Summary of [`rename_pool_offline`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RenamePoolReport {
    pub old_name: String,
    pub new_name: String,
    pub array_guid: Guid,
    pub seqno: u64,
}

/// OFFLINE `pool rename`: rename a stopped pool across all config replicas.
#[cfg(any(test, feature = "test-utils"))]
pub fn rename_pool_offline(
    pool: &str,
    new_name: &str,
    member_devices: &[PathBuf],
    host_config_dirs: &[PathBuf],
    run_dir: Option<&Path>,
) -> Result<RenamePoolReport> {
    rename_pool_offline_with_cas(
        pool,
        new_name,
        member_devices,
        host_config_dirs,
        run_dir,
        None,
    )
}

/// Like [`rename_pool_offline`], verifying `cas` strictly under `PoolLockGuard`
/// before committing (`P2-K7`).
pub fn rename_pool_offline_with_cas(
    pool: &str,
    new_name: &str,
    member_devices: &[PathBuf],
    host_config_dirs: &[PathBuf],
    run_dir: Option<&Path>,
    cas: Option<&PlanCas>,
) -> Result<RenamePoolReport> {
    ferraid_datapath::disk::pool_lock::validate_safe_name(new_name)
        .context("invalid new pool name")?;
    let mut locked = open_pool_locked_with_cas(
        pool,
        member_devices,
        host_config_dirs,
        run_dir,
        false,
        None,
        cas,
    )?;
    let lp = &mut locked.lp;
    require_ok_members_present(lp, None)?;
    let old_name = lp.meta.array_name.to_string();
    if old_name == new_name {
        return Ok(RenamePoolReport {
            old_name,
            new_name: new_name.to_string(),
            array_guid: lp.meta.array_guid.as_guid(),
            seqno: lp.seqno,
        });
    }
    let target = PoolName::new(new_name).context("invalid new pool name")?;
    if let Some((_, existing)) = scan_host_configs_in_dirs(host_config_dirs)
        .into_iter()
        .find(|(_, page)| {
            page.meta.array_name == target && page.meta.array_guid != lp.meta.array_guid
        })
    {
        bail!(
            "cannot rename pool '{old_name}' to '{new_name}': another local pool already uses that name (guid {})",
            existing.meta.array_guid
        );
    }
    let (seqno, _) =
        sync_and_commit_offline_update(lp, None, Vec::new(), "commit pool rename", |m| {
            m.array_name = target.clone();
        })?;
    Ok(RenamePoolReport {
        old_name,
        new_name: new_name.to_string(),
        array_guid: lp.meta.array_guid.as_guid(),
        seqno,
    })
}

/// Summary of [`recover_pool_offline`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RecoverPoolReport {
    pub array_name: String,
    pub array_guid: Guid,
    pub prev_seqno: u64,
    pub new_seqno: u64,
    pub replicas_synced: usize,
}

/// OFFLINE `pool recover`: 2PC `ConfigMirror` roll-forward / replica resync
/// repair helper. Re-commits the highest valid config across all reachable
/// member Partition 2 replicas and equal host `config.img` directories at
/// `seqno + 1` so torn prepares and lagging mirrors converge cleanly.
#[cfg(any(test, feature = "test-utils"))]
pub fn recover_pool_offline(
    pool: &str,
    member_devices: &[PathBuf],
    host_config_dirs: &[PathBuf],
    run_dir: Option<&Path>,
) -> Result<RecoverPoolReport> {
    recover_pool_offline_with_cas(pool, member_devices, host_config_dirs, run_dir, None)
}

/// Like [`recover_pool_offline`], verifying `cas` strictly under `PoolLockGuard`
/// before committing (`P2-K7`).
pub fn recover_pool_offline_with_cas(
    pool: &str,
    member_devices: &[PathBuf],
    host_config_dirs: &[PathBuf],
    run_dir: Option<&Path>,
    cas: Option<&PlanCas>,
) -> Result<RecoverPoolReport> {
    let mut locked = open_pool_locked_with_cas(
        pool,
        member_devices,
        host_config_dirs,
        run_dir,
        false,
        None,
        cas,
    )?;
    let lp = &mut locked.lp;
    let prev_seqno = lp.seqno;
    let (new_seqno, replicas_synced) = sync_and_commit_offline_update(
        lp,
        None,
        Vec::new(),
        "commit recovered config mirror",
        |_m| {},
    )?;
    Ok(RecoverPoolReport {
        array_name: lp.meta.array_name.to_string(),
        array_guid: lp.meta.array_guid.as_guid(),
        prev_seqno,
        new_seqno,
        replicas_synced,
    })
}

/// Summary of [`wipe_devices_for_pool`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WipeReport {
    pub pool_name: String,
    pub pool_guid: Guid,
    pub wiped_devices: Vec<PathBuf>,
}

/// Inspect a single backing fd (GPT meta/intent partitions or non-GPT raw/leaf
/// container) and return all authenticated owning pool GUIDs plus an optional
/// pool name from any decoded `ConfigPage`.
fn inspect_device_pool_owners(
    file: &std::fs::File,
    dev_len: u64,
    lbs: u64,
    is_block: bool,
    is_partition: bool,
    dev_num: (u32, u32),
    fdev: &FileDev,
) -> (BTreeSet<Guid>, Option<String>) {
    let mut guids = BTreeSet::new();
    let mut name: Option<String> = None;

    let mut probe_slice = |slice: &FileDev, is_meta: bool, is_intent: bool| {
        if is_meta
            && slice.len_bytes() >= ferraid_core::format::config_page::CONFIG_MIN_BYTES
            && let Ok(Some(decoded)) =
                smol::block_on(ferraid_core::config_store::read_best(slice, None))
        {
            guids.insert(decoded.meta.array_guid.as_guid());
            if name.is_none() {
                name = Some(decoded.meta.array_name.into_string());
            }
        }
        if is_intent && let Ok(intent) = smol::block_on(IntentLog::open(slice.clone())) {
            guids.insert(Guid::from_bytes(*intent.params().array_uuid()));
        }
    };

    if let Some(gpt) =
        ferraid_datapath::disk::gpt::try_read_gpt_any_lbs(file, dev_len, lbs, is_block)
    {
        for part in gpt.find_by_type(&ferraid_datapath::disk::gpt::FERRAID_META_TYPE_GUID_BYTES) {
            let p_start = part.start_bytes(gpt.logical_bs);
            let p_len = part.len_bytes(gpt.logical_bs);
            if p_start.checked_add(p_len).is_some_and(|e| e <= dev_len)
                && let Ok(slice) = fdev.slice(p_start, p_len)
            {
                probe_slice(&slice, true, false);
            }
        }
        for part in gpt.find_by_type(&ferraid_datapath::disk::gpt::FERRAID_INTENT_TYPE_GUID_BYTES) {
            let p_start = part.start_bytes(gpt.logical_bs);
            let p_len = part.len_bytes(gpt.logical_bs);
            if p_start.checked_add(p_len).is_some_and(|e| e <= dev_len)
                && let Ok(slice) = fdev.slice(p_start, p_len)
            {
                probe_slice(&slice, false, true);
            }
        }
        return (guids, name);
    }

    if is_partition {
        if let Some(id) = lookup_kernel_partition_for_dev(dev_num) {
            let is_meta = id
                .gpt_type_guid
                .eq_ignore_ascii_case(ferraid_datapath::disk::gpt::FERRAID_META_TYPE_GUID);
            let is_intent = id
                .gpt_type_guid
                .eq_ignore_ascii_case(ferraid_datapath::disk::gpt::FERRAID_INTENT_TYPE_GUID);
            probe_slice(fdev, is_meta, is_intent);
        }
        return (guids, name);
    }

    probe_slice(fdev, true, true);
    (guids, name)
}

/// OFFLINE `disk wipe`: safely erase ferraid metadata from `devices` after
/// proving exclusive `flock`, no active mounts/holders, stopped pool state, and
/// exact per-device ownership match against `confirm_pool`.
#[cfg(any(test, feature = "test-utils"))]
pub fn wipe_devices_for_pool(
    devices: &[PathBuf],
    confirm_pool: &str,
    host_config_dirs: &[PathBuf],
    run_dir: Option<&Path>,
) -> Result<WipeReport> {
    wipe_devices_for_pool_with_cas(devices, confirm_pool, host_config_dirs, run_dir, None)
}

/// Like [`wipe_devices_for_pool`], verifying `cas` strictly under
/// `PoolLockGuard` + exclusive RW device locks before wiping any byte (`P2-K7`).
pub fn wipe_devices_for_pool_with_cas(
    devices: &[PathBuf],
    confirm_pool: &str,
    host_config_dirs: &[PathBuf],
    run_dir: Option<&Path>,
    cas: Option<&PlanCas>,
) -> Result<WipeReport> {
    ensure!(!devices.is_empty(), "at least one device path is required");
    ensure!(
        !confirm_pool.trim().is_empty(),
        "--confirm-pool <pool-or-guid> is required"
    );
    dedup_canonical_devices(devices)?;

    // 1. Lockless RO per-device ownership verification BEFORE taking pool.lock or RW locks.
    let mut all_guids: BTreeSet<Guid> = BTreeSet::new();
    let mut disk_name: Option<String> = None;
    for d in devices {
        let backing = open_inspect_backing(d)
            .with_context(|| format!("open {} for wipe verification", d.display()))?;
        let fdev = backing
            .clone_file_dev()
            .with_context(|| format!("clone inspect fd for {}", d.display()))?;
        let (dev_guids, dev_name) = inspect_device_pool_owners(
            backing.as_file(),
            backing.len_bytes(),
            u64::from(backing.logical_bs()),
            backing.is_block(),
            backing.is_partition(),
            backing.dev_num(),
            &fdev,
        );
        ensure!(
            !dev_guids.is_empty(),
            "device {} carries no authenticated ferraid config or intent header; refusing wipe",
            d.display()
        );
        if disk_name.is_none() {
            disk_name = dev_name;
        }
        all_guids.extend(dev_guids);
    }
    ensure!(
        all_guids.len() == 1,
        "the given devices carry metadata from multiple pools ({}); refusing wipe",
        all_guids
            .iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>()
            .join(", ")
    );
    let pool_guid = *all_guids.iter().next().expect("checked len == 1");
    let host_dirs = resolve_host_config_dirs(host_config_dirs);
    let host_name = scan_host_configs_in_dirs(&host_dirs)
        .into_iter()
        .find(|(_, page)| page.meta.array_guid.as_guid() == pool_guid)
        .map(|(_, page)| page.meta.array_name.into_string());
    let pool_name = host_name
        .or(disk_name)
        .unwrap_or_else(|| pool_guid.to_hex());
    ensure!(
        matches_pool_selector(confirm_pool, &pool_name, &pool_guid),
        "the given devices belong to pool '{pool_name}' ({pool_guid}), not '{confirm_pool}'"
    );

    // 2. Global lock order: PoolLockGuard -> ExclusiveBacking(RW) sorted by DeviceKey.
    let _pool_lock = acquire_pool_lock_for(run_dir, pool_guid)?;

    let mut keyed: Vec<(DeviceKey, PathBuf)> = devices
        .iter()
        .map(|d| {
            let meta = std::fs::metadata(d)
                .with_context(|| format!("stat {} before locking for wipe", d.display()))?;
            let (key, _, _) = ferraid_datapath::disk::device::device_key_for(&meta)
                .ok_or_else(|| anyhow::anyhow!("cannot derive device key for {}", d.display()))?;
            Ok((key, d.clone()))
        })
        .collect::<Result<Vec<_>>>()?;
    keyed.sort_by_key(|(k, _)| *k);

    let mut held_locks: BTreeMap<DeviceKey, ExclusiveBacking<ReadWrite>> = BTreeMap::new();
    for (key, d) in &keyed {
        let backing = open_exclusive_backing::<ReadWrite>(d)?;
        ensure!(
            backing.key() == *key,
            "device {} changed identity before lock acquisition; refusing wipe",
            d.display()
        );
        check_mounts_and_holders_for_backing(d, &backing)
            .with_context(|| format!("mount/holder check on {}", d.display()))?;
        held_locks.insert(*key, backing);
    }

    // 3. Re-verify per-device pool ownership directly from held RW fds (zero path reopens).
    for (key, d) in &keyed {
        let backing = held_locks.get(key).expect("locked above");
        let fdev = backing
            .clone_file_dev()
            .with_context(|| format!("clone locked fd for re-verify on {}", d.display()))?;
        let (dev_guids, _) = inspect_device_pool_owners(
            backing.as_file(),
            backing.len_bytes(),
            u64::from(backing.logical_bs()),
            backing.is_block(),
            backing.is_partition(),
            backing.dev_num(),
            &fdev,
        );
        ensure!(
            dev_guids.len() == 1 && dev_guids.contains(&pool_guid),
            "on-disk pool identity on {} changed after locking; refusing wipe",
            d.display()
        );
    }

    // Verify offline PlanCas strictly under `PoolLockGuard` + RW locks BEFORE erasing (`P2-K7`).
    if let Some(cas) = cas {
        let live_host = scan_host_configs_in_dirs(&host_dirs)
            .into_iter()
            .find(|(_, page)| page.meta.array_guid.as_guid() == pool_guid);
        let (live_guid, live_seqno) = match live_host {
            Some((_, page)) => (Some(pool_guid), page.seqno),
            None => (None, 0),
        };
        cas.verify_under_lock(live_guid, live_seqno)?;
    }

    let scope = WipeScope {
        array_guid: pool_guid,
        target_part_uuids: BTreeSet::new(),
        keep_part_uuids: BTreeSet::new(),
        allow_unowned_pool_headers: true,
    };
    let mut wiped_devices = Vec::new();
    for (key, d) in &keyed {
        let backing = held_locks.get(key).expect("locked above");
        if wipe_member_slices_locked(backing, &scope)? {
            wiped_devices.push(d.clone());
        }
    }
    drop(held_locks);
    ensure!(
        !wiped_devices.is_empty(),
        "no ferraid metadata was erased on any target device"
    );

    Ok(WipeReport {
        pool_name,
        pool_guid,
        wiped_devices,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::admin::pool_create::{CreateOptions, format_pool_with_options};
    use crate::test_support::{
        make_disk, make_gpt_disk, stamp_xfs_magic, tempdir, write_test_gpt_p1,
    };
    use ferraid_core::config_store::read_best;
    use ferraid_core::format::config_page::{SlotInspectStatus, inspect_config_device};
    use ferraid_core::parity::DataSlot;
    use ferraid_datapath::disk::host_config::{
        CONFIG_IMG_FILENAME, host_config_path, read_verified_config_img,
    };
    use ferraid_datapath::disk::member_format::{find_member_gpt_layout, open_parity_intent};
    use sha2::{Digest, Sha256};

    fn open_p2_slice(path: &Path, rw: bool) -> FileDev {
        let layout = find_member_gpt_layout(path).unwrap().expect("GPT present");
        let dev = FileDev::open(path, rw).unwrap();
        dev.slice(layout.meta_start.unwrap(), layout.meta_len.unwrap())
            .unwrap()
    }

    const DISK_LEN: u64 = 20 << 20;
    const GRANULE: u64 = 4096;
    const REGION: u64 = 64 << 10;

    #[test]
    fn remove_parity_marks_remaining_parity_all_dirty() {
        let dir = tempdir();
        let pools_dir = dir.path().join("pools");
        let d0 = dir.path().join("d0.img");
        let d1 = dir.path().join("d1.img");
        let p0 = dir.path().join("p0.img");
        let p1 = dir.path().join("p1.img");
        for p in [&d0, &d1, &p0, &p1] {
            make_disk(p, DISK_LEN);
        }
        let created = format_pool_with_options(
            "tank",
            &[d0.clone(), d1.clone()],
            &[p0.clone(), p1.clone()],
            GRANULE,
            REGION,
            &CreateOptions {
                host_config_dirs: vec![pools_dir.clone()],
                ..Default::default()
            },
        )
        .unwrap();

        // Mark parity-0 clean first.
        let p0_guid = created
            .disks
            .iter()
            .find(|d| d.label == "parity-0")
            .unwrap()
            .guid;
        let p0_ipath =
            pool_intent_path(&pools_dir, &created.array_guid.to_hex(), &p0_guid.to_hex());
        {
            let idev = FileDev::open(&p0_ipath, true).unwrap();
            let intent = smol::block_on(open_parity_intent(
                idev,
                *created.array_guid.as_bytes(),
                None,
            ))
            .unwrap()
            .expect("valid intent");
            let all: Vec<u64> = intent.dirty_regions();
            smol::block_on(intent.clear_dirty(&all)).unwrap();
            smol::block_on(intent.set_clean_shutdown()).unwrap();
            assert!(intent.was_clean_shutdown());
        }

        let rep = remove_disk_with_wipe(
            "tank",
            &[d0.clone(), d1.clone(), p0.clone(), p1.clone()],
            "parity-1",
            true,
            &RemoveOptions {
                host_config_dirs: vec![pools_dir],
                intent_log_dir: None,
                run_dir: Some(dir.path().join("run")),
            },
        )
        .unwrap();
        assert_eq!(rep.removed.label(), "parity-1");
        assert!(rep.parity_resync);
        assert_eq!(rep.config_placement, ConfigPlacement::All);

        // Verify parity-1 Partition 2 ConfigPage slots were wiped cleanly.
        let p2_rep = smol::block_on(inspect_config_device(&open_p2_slice(&p1, false))).unwrap();
        assert!(p2_rep.active_slot.is_none());
        assert_eq!(
            p2_rep.slots,
            [SlotInspectStatus::Blank, SlotInspectStatus::Blank]
        );

        // Verify remaining parity-0 intent log is ALL-DIRTY.
        let idev = FileDev::open(&p0_ipath, false).unwrap();
        let intent = smol::block_on(open_parity_intent(
            idev,
            *created.array_guid.as_bytes(),
            None,
        ))
        .unwrap()
        .expect("valid intent");
        assert!(!intent.was_clean_shutdown());
        assert_eq!(intent.dirty_regions().len() as u64, created.regions_to_sync);
    }

    #[test]
    fn remove_with_second_absent_failed_data_member_does_not_panic() {
        let dir = tempdir();
        let pools_dir = dir.path().join("pools");
        let d0 = dir.path().join("d0.img");
        let d1 = dir.path().join("d1.img");
        let d2 = dir.path().join("d2.img");
        let p0 = dir.path().join("p0.img");
        let p1 = dir.path().join("p1.img");
        for p in [&d0, &d1, &d2, &p0, &p1] {
            make_disk(p, DISK_LEN);
        }
        format_pool_with_options(
            "tank",
            &[d0.clone(), d1.clone(), d2.clone()],
            &[p0.clone(), p1.clone()],
            GRANULE,
            REGION,
            &CreateOptions {
                host_config_dirs: vec![pools_dir.clone()],
                ..Default::default()
            },
        )
        .unwrap();

        {
            let mut lp = open_pool_in(
                "tank",
                &[d0.clone(), d1.clone(), d2.clone(), p0.clone(), p1.clone()],
                std::slice::from_ref(&pools_dir),
            )
            .unwrap();
            sync_and_commit_offline_update(&mut lp, None, Vec::new(), "mark d1+d2 failed", |m| {
                for mm in &mut m.members {
                    let lbl = mm.label();
                    if lbl == "data-1" || lbl == "data-2" {
                        mm.state = MemberState::Failed;
                    }
                }
            })
            .unwrap();
        }

        let rep = remove_disk_with_options(
            "tank",
            &[d0.clone(), p0.clone(), p1.clone()],
            "data-1",
            &RemoveOptions {
                host_config_dirs: vec![pools_dir.clone()],
                intent_log_dir: None,
                run_dir: Some(dir.path().join("run")),
            },
        )
        .unwrap();
        assert_eq!(rep.removed.label(), "data-1");
        assert!(rep.parity_resync);

        let lp = open_pool_in("tank", &[d0, p0, p1], std::slice::from_ref(&pools_dir)).unwrap();
        let labels: Vec<String> = lp.meta.members.iter().map(MemberMeta::label).collect();
        assert_eq!(labels, vec!["data-0", "data-2", "parity-0", "parity-1"]);
    }

    #[test]
    fn open_pool_skips_roll_forward_on_failed_disk() {
        let dir = tempdir();
        let pools_dir = dir.path().join("pools");
        let d0 = dir.path().join("d0.img");
        let d1 = dir.path().join("d1.img");
        let p0 = dir.path().join("p0.img");
        for p in [&d0, &d1, &p0] {
            make_disk(p, DISK_LEN);
        }
        let created = format_pool_with_options(
            "tank",
            &[d0.clone(), d1.clone()],
            std::slice::from_ref(&p0),
            GRANULE,
            REGION,
            &CreateOptions {
                host_config_dirs: vec![pools_dir.clone()],
                ..Default::default()
            },
        )
        .unwrap();

        {
            let mut lp = open_pool_in(
                "tank",
                &[d0.clone(), d1.clone(), p0.clone()],
                std::slice::from_ref(&pools_dir),
            )
            .unwrap();
            let d1_guid = lp
                .meta
                .members
                .iter()
                .find(|m| m.label() == "data-1")
                .unwrap()
                .part_uuid;
            let (seq, _) = sync_and_commit_offline_update(
                &mut lp,
                Some(d1_guid),
                Vec::new(),
                "mark d1 failed",
                |m| {
                    for mm in &mut m.members {
                        if mm.part_uuid == d1_guid {
                            mm.state = MemberState::Failed;
                        }
                    }
                },
            )
            .unwrap();
            assert_eq!(seq, 2);
        }

        let lp = open_pool_in(
            "tank",
            &[d0, d1.clone(), p0],
            std::slice::from_ref(&pools_dir),
        )
        .unwrap();
        assert_eq!(lp.seqno, 2);
        drop(lp);

        let p2_slice = open_p2_slice(&d1, false);
        let doc = smol::block_on(read_best(
            &p2_slice,
            Some(&PoolGuid::try_from(created.array_guid).unwrap()),
        ))
        .unwrap()
        .expect("d1 Partition 2 config still readable");
        assert_eq!(
            doc.seqno, 1,
            "Failed member data-1 must NOT be rolled forward during open_pool"
        );
    }

    #[test]
    fn add_data_disks_rejects_duplicate_paths() {
        let dir = tempdir();
        let pools_dir = dir.path().join("pools");
        let d0 = dir.path().join("d0.img");
        let p0 = dir.path().join("p0.img");
        let d1 = dir.path().join("d1.img");
        for p in [&d0, &p0, &d1] {
            make_disk(p, DISK_LEN);
        }
        format_pool_with_options(
            "tank",
            std::slice::from_ref(&d0),
            std::slice::from_ref(&p0),
            GRANULE,
            REGION,
            &CreateOptions {
                host_config_dirs: vec![pools_dir.clone()],
                ..Default::default()
            },
        )
        .unwrap();

        let opts = AddOptions {
            host_config_dirs: vec![pools_dir],
            run_dir: Some(dir.path().join("run")),
            ..Default::default()
        };
        let err = add_data_disks_with_options(
            "tank",
            &[d0.clone(), p0.clone()],
            &[d1.clone(), d1],
            &opts,
        )
        .err()
        .expect("duplicate new_data must fail");
        assert!(
            format!("{err:#}").contains("duplicate device"),
            "got: {err:#}"
        );

        let err = add_data_disks_with_options(
            "tank",
            &[d0.clone(), p0],
            std::slice::from_ref(&d0),
            &opts,
        )
        .err()
        .expect("existing member as new_data must fail");
        assert!(
            format!("{err:#}").contains("duplicate device"),
            "got: {err:#}"
        );
    }

    #[test]
    fn import_pool_recovers_from_data_only_and_handles_assume_clean() {
        let dir = tempdir();
        let orig_host = dir.path().join("orig_host");
        let new_host_default = dir.path().join("new_host_default");
        let new_host_clean = dir.path().join("new_host_clean");
        let data_only_host = dir.path().join("data_only_host");
        let mirror_dir = dir.path().join("mirror_target");
        std::fs::create_dir_all(&mirror_dir).unwrap();

        let d0 = dir.path().join("d0.img");
        let p0 = dir.path().join("p0.img");
        make_disk(&d0, DISK_LEN);
        make_disk(&p0, DISK_LEN);

        let created = format_pool_with_options(
            "nomad",
            std::slice::from_ref(&d0),
            std::slice::from_ref(&p0),
            GRANULE,
            REGION,
            &CreateOptions {
                config_placement: ConfigPlacement::All,
                data_init: DataInitMode::Fresh,
                host_config_dirs: vec![orig_host],
                ..Default::default()
            },
        )
        .unwrap();

        assert_eq!(
            classify_pool_locality(created.array_guid, std::slice::from_ref(&new_host_clean)),
            PoolLocality::Foreign
        );
        assert!(
            open_pool_in(
                "nomad",
                &[d0.clone(), p0.clone()],
                std::slice::from_ref(&new_host_clean)
            )
            .is_err()
        );

        let run_dir = dir.path().join("run");
        // 1. Import with `--trust-existing-parity` onto equal host dirs `[new_host_clean, mirror_dir]`.
        let rep_clean = import_pool(
            "nomad",
            &[d0.clone(), p0.clone()],
            None,
            true,
            &[new_host_clean, mirror_dir.clone()],
            Some(&run_dir),
        )
        .unwrap();
        assert_eq!(rep_clean.array_name, "nomad");
        assert_eq!(rep_clean.array_guid, created.array_guid);
        assert!(rep_clean.was_foreign);
        assert!(rep_clean.assumed_clean);
        assert_eq!(rep_clean.epochs_bumped, 0);
        assert_eq!(rep_clean.seqno, 2);
        assert_eq!(rep_clean.config_paths.len(), 2);
        let env_clean = read_verified_config_img(&rep_clean.config_paths[0]).unwrap();
        assert_eq!(env_clean.meta.members[1].parity_epoch(), 0);
        assert!(
            read_verified_config_img(
                &mirror_dir
                    .join(created.array_guid.to_hex())
                    .join(CONFIG_IMG_FILENAME)
            )
            .is_some()
        );

        // 2. Default import onto `new_host_default`: bumps parity_epoch 0 -> 1.
        let rep_def = import_pool(
            "nomad",
            &[d0.clone(), p0],
            None,
            false,
            std::slice::from_ref(&new_host_default),
            Some(&run_dir),
        )
        .unwrap();
        assert_eq!(rep_def.epochs_bumped, 1);
        assert_eq!(rep_def.seqno, 3);
        let env_def = read_verified_config_img(&rep_def.config_paths[0]).unwrap();
        assert_eq!(env_def.meta.members[1].parity_epoch(), 1);

        // 3. Import from DATA DISK ALONE (parity lost + no host config)!
        let rep_data = import_pool(
            "nomad",
            std::slice::from_ref(&d0),
            None,
            false,
            std::slice::from_ref(&data_only_host),
            Some(&run_dir),
        )
        .unwrap();
        assert_eq!(rep_data.array_guid, created.array_guid);
        assert_eq!(rep_data.epochs_bumped, 1);
        assert_eq!(rep_data.seqno, 4);
    }

    #[test]
    fn rebind_disks_updates_part_uuid_and_rejects_undersized_target() {
        let dir = tempdir();
        let pools_dir = dir.path().join("pools");
        let d0 = dir.path().join("d0.img");
        let p0 = dir.path().join("p0.img");
        let d0_moved = dir.path().join("d0_moved.img");
        let d0_tiny = dir.path().join("d0_tiny.img");
        let disk_len = 8u64 << 20;
        make_gpt_disk(&d0, disk_len, "d0");
        make_disk(&p0, disk_len);
        let (_, moved_p1_uuid, _) = make_gpt_disk(&d0_moved, disk_len, "d0_moved");
        make_gpt_disk(&d0_tiny, 3u64 << 20, "d0_tiny");

        stamp_xfs_magic(&d0_moved, 1 << 20, &[0x22u8; 16]);

        format_pool_with_options(
            "hostrebind",
            std::slice::from_ref(&d0),
            std::slice::from_ref(&p0),
            GRANULE,
            REGION,
            &CreateOptions {
                config_placement: ConfigPlacement::Host,
                data_init: DataInitMode::Adopt,
                host_config_dirs: vec![pools_dir.clone()],
                ..Default::default()
            },
        )
        .unwrap();

        let run_dir = dir.path().join("run");
        let err = rebind_disks(
            "hostrebind",
            &[("data-0".into(), d0_tiny)],
            std::slice::from_ref(&pools_dir),
            false,
            Some(&run_dir),
        )
        .unwrap_err();
        assert!(format!("{err:#}").contains("too small"), "got: {err:#}");

        let rep = rebind_disks(
            "hostrebind",
            &[("data-0".into(), d0_moved.clone())],
            std::slice::from_ref(&pools_dir),
            false,
            Some(&run_dir),
        )
        .unwrap();
        assert_eq!(rep.seqno, 2);
        assert_eq!(rep.rebound.len(), 1);
        assert_eq!(rep.rebound[0].0, "data-0");
        assert_eq!(rep.rebound[0].1.to_string(), moved_p1_uuid);

        let lp = open_pool_in(
            "hostrebind",
            &[d0_moved, p0],
            std::slice::from_ref(&pools_dir),
        )
        .unwrap();
        assert_eq!(lp.meta.members[0].part_uuid.to_string(), moved_p1_uuid);
    }

    #[test]
    fn gpt_add_joins_p2_to_config_mirror_and_host_remove_cleans_intent() {
        let dir = tempdir();
        let pools_dir = dir.path().join("pools");

        // 1. All-placement `--keep-existing-data` add of data-1: appends P2 and joins ConfigMirror!
        let d0 = dir.path().join("gpt_d0.img");
        let d1 = dir.path().join("gpt_d1.img");
        let p0 = dir.path().join("gpt_p0.img");
        for p in [&d0, &d1, &p0] {
            make_disk(p, DISK_LEN);
        }
        {
            let p1_first_lba = (1u64 << 20) / 512;
            let p1_last_lba = ((3u64 << 20) / 512) - 1;
            write_test_gpt_p1(&d1, DISK_LEN, p1_first_lba, p1_last_lba, 0, "adopted-d1");
            stamp_xfs_magic(&d1, p1_first_lba * 512, &[0x55; 16]);
        }
        let created = format_pool_with_options(
            "gptgrow",
            std::slice::from_ref(&d0),
            std::slice::from_ref(&p0),
            GRANULE,
            REGION,
            &CreateOptions {
                config_placement: ConfigPlacement::All,
                data_init: DataInitMode::Fresh,
                host_config_dirs: vec![pools_dir.clone()],
                ..Default::default()
            },
        )
        .unwrap();

        let run_dir = dir.path().join("run");
        let add_rep = add_data_disks_with_options(
            "gptgrow",
            &[d0, p0],
            std::slice::from_ref(&d1),
            &AddOptions {
                data_init: DataInitMode::Adopt,
                force: false,
                host_config_dirs: vec![pools_dir.clone()],
                intent_log_dir: None,
                run_dir: Some(run_dir.clone()),
            },
        )
        .unwrap();
        assert_eq!(add_rep.seqno, 2);
        assert_eq!(add_rep.parity_marked, 1);
        assert_eq!(add_rep.added[0].0, "data-1");

        // Verify d1 now carries Partition 2 with seqno 2 config!
        let d1_p2 = open_p2_slice(&d1, false);
        let rep = smol::block_on(inspect_config_device(&d1_p2)).unwrap();
        assert!(matches!(
            rep.active_slot.map(|i| &rep.slots[i]),
            Some(SlotInspectStatus::Valid(d)) if d.seqno == 2 && d.meta.members.len() == 3 && d.meta.array_guid.as_guid() == created.array_guid
        ));

        // 2. Host-placement P=2 -> remove parity-1 cleans up obsolete host intent file.
        let od0 = dir.path().join("host_d0.img");
        let op0 = dir.path().join("host_p0.img");
        let op1 = dir.path().join("host_p1.img");
        for p in [&od0, &op0, &op1] {
            make_disk(p, 8u64 << 20);
        }
        let host_created = format_pool_with_options(
            "hostrm",
            std::slice::from_ref(&od0),
            &[op0.clone(), op1.clone()],
            GRANULE,
            REGION,
            &CreateOptions {
                config_placement: ConfigPlacement::Host,
                data_init: DataInitMode::Fresh,
                host_config_dirs: vec![pools_dir.clone()],
                ..Default::default()
            },
        )
        .unwrap();
        let ep0_guid = host_created
            .disks
            .iter()
            .find(|d| d.label == "parity-0")
            .unwrap()
            .guid;
        let ep1_guid = host_created
            .disks
            .iter()
            .find(|d| d.label == "parity-1")
            .unwrap()
            .guid;
        let ep0_ipath = pool_intent_path(
            &pools_dir,
            &host_created.array_guid.to_hex(),
            &ep0_guid.to_hex(),
        );
        let ep1_ipath = pool_intent_path(
            &pools_dir,
            &host_created.array_guid.to_hex(),
            &ep1_guid.to_hex(),
        );
        assert!(ep0_ipath.is_file());
        assert!(ep1_ipath.is_file());

        let rm_rep = remove_disk_with_options(
            "hostrm",
            &[od0, op0, op1],
            "parity-1",
            &RemoveOptions {
                host_config_dirs: vec![pools_dir],
                intent_log_dir: None,
                run_dir: Some(run_dir),
            },
        )
        .unwrap();
        assert_eq!(rm_rep.removed.label(), "parity-1");
        assert_eq!(rm_rep.config_placement, ConfigPlacement::Host);
        assert!(ep0_ipath.is_file());
        assert!(!ep1_ipath.exists());
    }

    #[test]
    fn gpt_import_boot_resync_semantics() {
        let dir = tempdir();
        let orig_host = dir.path().join("orig_host");
        let clean_host = dir.path().join("clean_host");
        let fenced_host = dir.path().join("fenced_host");
        let d0 = dir.path().join("d0.img");
        let p0 = dir.path().join("p0.img");
        make_disk(&d0, DISK_LEN);
        make_disk(&p0, DISK_LEN);

        let created = format_pool_with_options(
            "traveler",
            std::slice::from_ref(&d0),
            std::slice::from_ref(&p0),
            GRANULE,
            REGION,
            &CreateOptions {
                config_placement: ConfigPlacement::All,
                data_init: DataInitMode::Fresh,
                host_config_dirs: vec![orig_host],
                ..Default::default()
            },
        )
        .unwrap();

        // Boot once on orig_host and settle cleanly so parity-0's IntentLog is CLEAN at epoch 0.
        {
            let mut start_opts = ferraid_datapath::coordinator::StartOptions::for_pool("traveler");
            start_opts.host_config_dirs = vec![dir.path().join("orig_host")];
            let boot = ferraid_datapath::coordinator::spawn_with_options(
                vec![d0.clone(), p0.clone()],
                start_opts,
            )
            .unwrap();
            let o = boot.waiter.wait().unwrap();
            assert!(!o.was_clean);
            boot.handle.settle().unwrap();
            boot.handle.shutdown();
            boot.join.join().unwrap().unwrap();
        }

        let run_dir = dir.path().join("run");
        // Import with `--trust-existing-parity` onto `clean_host`: next boot is CLEAN.
        let rep_clean = import_pool(
            "traveler",
            &[d0.clone(), p0.clone()],
            None,
            true,
            std::slice::from_ref(&clean_host),
            Some(&run_dir),
        )
        .unwrap();
        assert_eq!(rep_clean.epochs_bumped, 0);
        {
            let mut start_opts = ferraid_datapath::coordinator::StartOptions::for_pool("traveler");
            start_opts.host_config_dirs = vec![clean_host];
            let boot = ferraid_datapath::coordinator::spawn_with_options(
                vec![d0.clone(), p0.clone()],
                start_opts,
            )
            .unwrap();
            let o = boot.waiter.wait().unwrap();
            assert!(o.was_clean);
            assert_eq!(o.recovered_regions, 0);
            boot.handle.settle().unwrap();
            boot.handle.shutdown();
            boot.join.join().unwrap().unwrap();
        }

        // Default import onto `fenced_host`: bumps parity_epoch 0 -> 1 -> FULL resync.
        let rep_fenced = import_pool(
            "traveler",
            &[d0.clone(), p0.clone()],
            None,
            false,
            std::slice::from_ref(&fenced_host),
            Some(&run_dir),
        )
        .unwrap();
        assert_eq!(rep_fenced.epochs_bumped, 1);
        {
            let mut start_opts = ferraid_datapath::coordinator::StartOptions::for_pool("traveler");
            start_opts.host_config_dirs = vec![fenced_host];
            let boot = ferraid_datapath::coordinator::spawn_with_options(vec![d0, p0], start_opts)
                .unwrap();
            let o = boot.waiter.wait().unwrap();
            assert!(!o.was_clean && o.recovered_regions == created.regions_to_sync);
            boot.handle.settle().unwrap();
            boot.handle.shutdown();
            boot.join.join().unwrap().unwrap();
        }
    }

    #[test]
    fn host_placement_add_data_disks_adopt_fresh_and_raw_refusal() {
        let dir = tempdir();
        let pools_dir = dir.path().join("pools");
        let d0 = dir.path().join("d0.img");
        let p0 = dir.path().join("p0.img");
        let d1_gpt = dir.path().join("d1_gpt.img");
        let d2_fresh = dir.path().join("d2_fresh.img");
        let d3_raw = dir.path().join("d3_raw.img");
        let disk_len: u64 = 4 << 20;
        for p in [&d0, &p0, &d1_gpt, &d2_fresh, &d3_raw] {
            make_disk(p, disk_len);
        }

        // Format d1_gpt with an existing 1 MiB GPT Partition 1 + XFS magic.
        let (p1_uuid_str, p1_len) = {
            let p1_first_lba = (512 << 10) / 512;
            let p1_last_lba = ((1536 << 10) / 512) - 1;
            let (_dg_str, p1_uuid_str, _) = write_test_gpt_p1(
                &d1_gpt,
                disk_len,
                p1_first_lba,
                p1_last_lba,
                0,
                "host-adopt-d1",
            );
            stamp_xfs_magic(&d1_gpt, p1_first_lba * 512, &[0x44; 16]);
            (p1_uuid_str, (p1_last_lba - p1_first_lba + 1) * 512)
        };
        let d1_sha_before: [u8; 32] = Sha256::digest(std::fs::read(&d1_gpt).unwrap()).into();

        let created = format_pool_with_options(
            "hostgrow",
            std::slice::from_ref(&d0),
            std::slice::from_ref(&p0),
            GRANULE,
            REGION,
            &CreateOptions {
                config_placement: ConfigPlacement::Host,
                data_init: DataInitMode::Fresh,
                host_config_dirs: vec![pools_dir.clone()],
                ..Default::default()
            },
        )
        .unwrap();

        let run_dir = dir.path().join("run");
        // 1. Add d1_gpt with DataInitMode::Adopt (zero writes to existing GPT disk).
        let rep1 = add_data_disks_with_options(
            "hostgrow",
            &[d0.clone(), p0.clone()],
            std::slice::from_ref(&d1_gpt),
            &AddOptions {
                data_init: DataInitMode::Adopt,
                force: false,
                host_config_dirs: vec![pools_dir.clone()],
                intent_log_dir: None,
                run_dir: Some(run_dir.clone()),
            },
        )
        .unwrap();
        assert_eq!(rep1.seqno, 2);
        assert!(rep1.parity_marked > 0);
        assert_eq!(rep1.added[0].0, "data-1");
        let d1_sha_after: [u8; 32] = Sha256::digest(std::fs::read(&d1_gpt).unwrap()).into();
        assert_eq!(
            d1_sha_after, d1_sha_before,
            "Host Adopt add must modify 0 bytes on newly added GPT disk"
        );

        let cfg_path = host_config_path(&pools_dir.join(created.array_guid.to_hex()));
        let env1 = read_verified_config_img(&cfg_path).unwrap();
        assert_eq!(env1.seqno, 2);
        let d1_meta = env1
            .meta
            .members
            .iter()
            .find(|m| m.label() == "data-1")
            .unwrap();
        assert!(!d1_meta.has_config());
        assert_eq!(d1_meta.usable_bytes, p1_len);
        assert_eq!(d1_meta.part_uuid.to_string(), p1_uuid_str);

        // 2. Add blank d2_fresh with DataInitMode::Fresh -> formats GPT P1 ONLY (no P2).
        let rep2 = add_data_disks_with_options(
            "hostgrow",
            &[d0.clone(), d1_gpt.clone(), p0.clone()],
            std::slice::from_ref(&d2_fresh),
            &AddOptions {
                data_init: DataInitMode::Fresh,
                force: false,
                host_config_dirs: vec![pools_dir.clone()],
                intent_log_dir: None,
                run_dir: Some(run_dir.clone()),
            },
        )
        .unwrap();
        assert_eq!(rep2.seqno, 3);
        assert_eq!(rep2.added[0].0, "data-2");
        let d2_layout = find_member_gpt_layout(&d2_fresh).unwrap().unwrap();
        assert_eq!(d2_layout.partition_count, 1);

        // 3. Adding an unpartitioned raw disk with Adopt is refused cleanly.
        let err_raw = add_data_disks_with_options(
            "hostgrow",
            &[d0.clone(), d1_gpt.clone(), d2_fresh.clone(), p0.clone()],
            std::slice::from_ref(&d3_raw),
            &AddOptions {
                data_init: DataInitMode::Adopt,
                force: false,
                host_config_dirs: vec![pools_dir.clone()],
                intent_log_dir: None,
                run_dir: Some(run_dir),
            },
        )
        .err()
        .expect("raw adopt add must be refused");
        assert!(
            format!("{err_raw:#}").contains("valid UEFI GPT"),
            "unexpected raw add error: {err_raw:#}"
        );

        let p0_guid = created
            .disks
            .iter()
            .find(|d| d.label == "parity-0")
            .unwrap()
            .guid;
        let ipath = pool_intent_path(&pools_dir, &created.array_guid.to_hex(), &p0_guid.to_hex());
        let idev = FileDev::open(&ipath, false).unwrap();
        let intent = smol::block_on(open_parity_intent(
            idev,
            *created.array_guid.as_bytes(),
            None,
        ))
        .unwrap()
        .expect("valid host intent log");
        assert!(!intent.was_clean_shutdown());
        assert_eq!(intent.dirty_regions().len() as u64, rep2.regions_to_sync);

        let lp = open_pool_in(
            "hostgrow",
            &[d0, d1_gpt, d2_fresh, p0],
            std::slice::from_ref(&pools_dir),
        )
        .unwrap();
        assert_eq!(lp.seqno, 3);
        assert_eq!(lp.disks.len(), 4);
    }

    #[test]
    fn host_add_data_disks_refuses_undersized_parity() {
        let dir = tempdir();
        let pools_dir = dir.path().join("pools");
        let d0 = dir.path().join("d0.img");
        let p0 = dir.path().join("p0.img");
        let d_big = dir.path().join("d_big.img");
        make_gpt_disk(&d0, 4 << 20, "d0");
        make_disk(&p0, 4 << 20);
        make_gpt_disk(&d_big, 8 << 20, "d_big");
        let d_big_sha_before: [u8; 32] = Sha256::digest(std::fs::read(&d_big).unwrap()).into();

        let created = format_pool_with_options(
            "hostsmallp",
            std::slice::from_ref(&d0),
            std::slice::from_ref(&p0),
            GRANULE,
            REGION,
            &CreateOptions {
                config_placement: ConfigPlacement::Host,
                data_init: DataInitMode::Adopt,
                host_config_dirs: vec![pools_dir.clone()],
                ..Default::default()
            },
        )
        .unwrap();

        let err = add_data_disks_with_options(
            "hostsmallp",
            &[d0, p0],
            std::slice::from_ref(&d_big),
            &AddOptions {
                data_init: DataInitMode::Adopt,
                force: false,
                host_config_dirs: vec![pools_dir.clone()],
                intent_log_dir: None,
                run_dir: Some(dir.path().join("run")),
            },
        )
        .err()
        .expect("undersized Ok parity must be refused");
        let msg = format!("{err:#}");
        assert!(
            msg.contains("parity member parity-0 is too small for the grown array"),
            "unexpected error: {msg}"
        );

        let d_big_sha_after: [u8; 32] = Sha256::digest(std::fs::read(&d_big).unwrap()).into();
        assert_eq!(d_big_sha_after, d_big_sha_before);

        let cfg_path = host_config_path(&pools_dir.join(created.array_guid.to_hex()));
        let env = read_verified_config_img(&cfg_path).unwrap();
        assert_eq!(env.seqno, 1);
        assert_eq!(env.meta.members.len(), 2);
    }

    #[test]
    fn allocate_data_slots_picks_lowest_unused_in_range() {
        use ferraid_core::meta::{ARRAY_META_FORMAT_VERSION, DEFAULT_IO_ALIGN};
        use ferraid_core::parity::ParityKind;
        let mk = |role: MemberRole, slot: u8, seed: u8| {
            let pu = PayloadPartUuid::try_from(Guid([seed; 16])).unwrap();
            match role {
                MemberRole::Data => MemberMeta::new_data(
                    pu,
                    DataSlot::new(slot).unwrap(),
                    MemberState::Ok,
                    1 << 20,
                    None,
                ),
                MemberRole::Parity => MemberMeta::new_parity(
                    pu,
                    ParityKind::try_from(slot).unwrap(),
                    MemberState::Ok,
                    1 << 20,
                    0,
                    None,
                    None,
                ),
            }
        };
        let meta = ArrayMeta {
            format_version: ARRAY_META_FORMAT_VERSION,
            config_placement: ConfigPlacement::Host,
            array_guid: PoolGuid::try_from(Guid([0xAA; 16])).unwrap(),
            array_name: PoolName::new("slots").unwrap(),
            granule_size: 4096,
            region_size: 65536,
            io_align: DEFAULT_IO_ALIGN,
            expected_host_replicas: 0,
            members: vec![
                mk(MemberRole::Data, 0, 1),
                mk(MemberRole::Data, 2, 2),
                mk(MemberRole::Parity, 1, 3), // parity slot 1 must NOT block data slot 1
            ],
            lineage: Vec::new(),
        };
        assert_eq!(allocate_data_slots(&meta, 2).unwrap(), vec![1, 3]);
    }

    #[test]
    fn p0_7_remove_wipe_handles_absent_precommit_and_non_config_stale_header() {
        let dir = tempdir();
        let pools_dir = dir.path().join("pools");
        let run_dir = dir.path().join("run");
        let d0 = dir.path().join("d0.img");
        let p0 = dir.path().join("p0.img");
        let p1 = dir.path().join("p1.img");
        for p in [&d0, &p0, &p1] {
            make_disk(p, DISK_LEN);
        }

        let created = format_pool_with_options(
            "hostwipe",
            std::slice::from_ref(&d0),
            &[p0.clone(), p1.clone()],
            GRANULE,
            REGION,
            &CreateOptions {
                config_placement: ConfigPlacement::Host,
                host_config_dirs: vec![pools_dir.clone()],
                ..Default::default()
            },
        )
        .unwrap();

        // 1. Absent member with `--wipe-metadata` fails pre-commit without bumping seqno.
        let cfg_path = host_config_path(&pools_dir.join(created.array_guid.to_hex()));
        let seq_before = read_verified_config_img(&cfg_path).unwrap().seqno;
        let err_absent = remove_disk_with_wipe(
            "hostwipe",
            &[d0.clone(), p0.clone()], // p1 omitted
            "parity-1",
            true,
            &RemoveOptions {
                host_config_dirs: vec![pools_dir.clone()],
                intent_log_dir: None,
                run_dir: Some(run_dir.clone()),
            },
        )
        .err()
        .expect("absent --wipe-metadata must fail pre-commit");
        assert!(
            format!("{err_absent:#}").contains("not attached"),
            "got: {err_absent:#}"
        );
        assert_eq!(
            read_verified_config_img(&cfg_path).unwrap().seqno,
            seq_before
        );

        // 2. In-lock wipe is enforced structurally: `remove_disk_inner` borrows
        //    `&ExclusiveBacking<ReadWrite>` from `lp._locks` while `locked._pool_lock`
        //    is still alive. Here we append a realistic dedicated `FERRAID_INTENT_TYPE_GUID`
        //    partition (preserving the primary GPT!) carrying a sealed header for the pool,
        //    remove `!has_config` parity-1 with `wipe = true`, and assert it is wiped cleanly.
        let (intent_off, intent_len) = {
            let f = std::fs::OpenOptions::new()
                .read(true)
                .write(true)
                .open(&p1)
                .unwrap();
            let tbl = ferraid_datapath::disk::gpt::read_gpt_at(&f, DISK_LEN, 512, 1)
                .unwrap()
                .expect("parity-1 GPT");
            let mut parts = tbl.partitions.clone();
            let last_end = parts.iter().map(|p| p.last_lba).max().unwrap();
            let i_first = (last_end + 1).div_ceil(2048) * 2048;
            let usable_last = tbl.last_usable_lba;
            let intent_sectors = ((usable_last - i_first + 1) / 8) * 8;
            let i_last = i_first + intent_sectors.min((1 << 20) / 512) - 1;
            let ipu = [0x44u8; 16];
            parts.push(ferraid_datapath::disk::gpt::GptPartition {
                part_num: 2,
                type_guid: ferraid_datapath::disk::gpt::FERRAID_INTENT_TYPE_GUID_BYTES,
                part_uuid: ipu,
                first_lba: i_first,
                last_lba: i_last,
                attributes: 0,
                name: "stale-intent".into(),
            });
            ferraid_datapath::disk::gpt::write_gpt_layout(&f, DISK_LEN, 512, tbl.disk_guid, &parts)
                .unwrap();
            (i_first * 512, (i_last - i_first + 1) * 512)
        };
        {
            let p1_slice = FileDev::open(&p1, true)
                .unwrap()
                .slice(intent_off, intent_len)
                .unwrap();
            let ip = intent_params_with_epoch(
                *created.array_guid.as_bytes(),
                [0x44; 16],
                REGION,
                8 << 20,
                0,
            );
            smol::block_on(IntentLog::create(p1_slice, ip)).unwrap();
        }
        let rep = remove_disk_with_wipe(
            "hostwipe",
            &[d0, p0, p1.clone()],
            "parity-1",
            true,
            &RemoveOptions {
                host_config_dirs: vec![pools_dir],
                intent_log_dir: None,
                run_dir: Some(run_dir),
            },
        )
        .unwrap();
        assert!(!rep.removed.has_config());
        assert!(
            rep.wiped,
            "stale intent partition on !has_config member must be wiped"
        );
        assert!(rep.wipe_errors.is_empty(), "errors: {:?}", rep.wipe_errors);
        assert_eq!(rep.wiped_paths.len(), 1);
        let p1_slice = FileDev::open(&p1, false)
            .unwrap()
            .slice(intent_off, intent_len)
            .unwrap();
        assert!(
            smol::block_on(open_parity_intent(
                p1_slice,
                *created.array_guid.as_bytes(),
                None
            ))
            .unwrap()
            .is_none(),
            "stale dedicated intent header must be zeroed"
        );
    }

    #[test]
    fn f1_remove_wipe_isolates_shared_disk_sibling_intent_and_p2() {
        let dir = tempdir();
        let pools_dir = dir.path().join("pools");
        let run_dir = dir.path().join("run");
        let d0 = dir.path().join("d0.img");
        let p0 = dir.path().join("p0.img");
        let p1 = dir.path().join("p1.img");
        let shared = dir.path().join("shared_intent.img");
        for p in [&d0, &p0, &p1] {
            make_disk(p, DISK_LEN);
        }
        make_disk(&shared, 8 << 20);

        let created = format_pool_with_options(
            "sharedwipe",
            std::slice::from_ref(&d0),
            &[p0.clone(), p1.clone()],
            GRANULE,
            REGION,
            &CreateOptions {
                config_placement: ConfigPlacement::All,
                host_config_dirs: vec![pools_dir.clone()],
                ..Default::default()
            },
        )
        .unwrap();

        let p0_guid = created.disks[1].guid;
        let p1_guid = created.disks[2].guid;
        let p0_intent_pu = PartUuid::try_from(Guid([0x51; 16])).unwrap();
        let p1_intent_pu = PartUuid::try_from(Guid([0x52; 16])).unwrap();
        let foreign_meta_pu = PartUuid::try_from(Guid([0x53; 16])).unwrap();

        // Build a shared GPT disk carrying parity-0's intent, parity-1's intent, AND
        // a foreign pool's P2 replica — removing parity-1 must wipe ONLY parity-1's intent.
        let i0_off = 1u64 << 20;
        let i1_off = 2u64 << 20;
        let fm_off = 3u64 << 20;
        let part_len = 1u64 << 20;
        {
            let f = std::fs::OpenOptions::new()
                .read(true)
                .write(true)
                .open(&shared)
                .unwrap();
            let parts = vec![
                ferraid_datapath::disk::gpt::GptPartition {
                    part_num: 1,
                    type_guid: ferraid_datapath::disk::gpt::FERRAID_INTENT_TYPE_GUID_BYTES,
                    part_uuid: *p0_intent_pu.as_bytes(),
                    first_lba: i0_off / 512,
                    last_lba: (i0_off + part_len) / 512 - 1,
                    attributes: 0,
                    name: "p0-intent".into(),
                },
                ferraid_datapath::disk::gpt::GptPartition {
                    part_num: 2,
                    type_guid: ferraid_datapath::disk::gpt::FERRAID_INTENT_TYPE_GUID_BYTES,
                    part_uuid: *p1_intent_pu.as_bytes(),
                    first_lba: i1_off / 512,
                    last_lba: (i1_off + part_len) / 512 - 1,
                    attributes: 0,
                    name: "p1-intent".into(),
                },
                ferraid_datapath::disk::gpt::GptPartition {
                    part_num: 3,
                    type_guid: ferraid_datapath::disk::gpt::FERRAID_META_TYPE_GUID_BYTES,
                    part_uuid: *foreign_meta_pu.as_bytes(),
                    first_lba: fm_off / 512,
                    last_lba: (fm_off + part_len) / 512 - 1,
                    attributes: 0,
                    name: "foreign-meta".into(),
                },
            ];
            let tbl =
                ferraid_datapath::disk::gpt::write_gpt_layout(&f, 8 << 20, 512, [0x99; 16], &parts)
                    .unwrap();
            let fdev = FileDev::from_file(f).unwrap();
            let p0_pu = tbl
                .find_by_part_uuid(p0_intent_pu)
                .unwrap()
                .part_uuid_typed()
                .unwrap();
            let p1_pu = tbl
                .find_by_part_uuid(p1_intent_pu)
                .unwrap()
                .part_uuid_typed()
                .unwrap();
            let fm_pu = tbl
                .find_by_part_uuid(foreign_meta_pu)
                .unwrap()
                .part_uuid_typed()
                .unwrap();
            let ip0 = intent_params_with_epoch(
                *created.array_guid.as_bytes(),
                *p0_guid.as_bytes(),
                REGION,
                created.parity_cover,
                0,
            );
            let ip1 = intent_params_with_epoch(
                *created.array_guid.as_bytes(),
                *p1_guid.as_bytes(),
                REGION,
                created.parity_cover,
                0,
            );
            smol::block_on(IntentLog::create(
                fdev.slice(i0_off, part_len).unwrap(),
                ip0,
            ))
            .unwrap();
            smol::block_on(IntentLog::create(
                fdev.slice(i1_off, part_len).unwrap(),
                ip1,
            ))
            .unwrap();

            let mut foreign_meta = open_pool_in(
                "sharedwipe",
                &[d0.clone(), p0.clone(), p1.clone()],
                std::slice::from_ref(&pools_dir),
            )
            .unwrap()
            .meta;
            foreign_meta.array_guid = PoolGuid::try_from(Guid([0xEE; 16])).unwrap();
            foreign_meta.array_name = PoolName::new("otherpool").unwrap();
            smol::block_on(ConfigMirror::format(
                vec![(
                    fdev.slice(fm_off, part_len).unwrap(),
                    ReplicaId::Disk(MetaPartUuid::from_guid(fm_pu.as_guid()).unwrap()),
                )],
                foreign_meta,
            ))
            .unwrap();

            // Record both dedicated intent UUIDs in the pool config.
            let mut lp = open_pool_in(
                "sharedwipe",
                &[d0.clone(), p0.clone(), p1.clone()],
                std::slice::from_ref(&pools_dir),
            )
            .unwrap();
            sync_and_commit_offline_update(&mut lp, None, Vec::new(), "attach intents", |m| {
                for mm in &mut m.members {
                    if mm.part_uuid.as_guid() == p0_guid
                        && let ferraid_core::meta::MemberRoleSpec::Parity {
                            intent_part_uuid, ..
                        } = &mut mm.role_spec
                    {
                        *intent_part_uuid = Some(
                            ferraid_core::meta::IntentPartUuid::from_guid(p0_pu.as_guid()).unwrap(),
                        );
                    } else if mm.part_uuid.as_guid() == p1_guid
                        && let ferraid_core::meta::MemberRoleSpec::Parity {
                            intent_part_uuid, ..
                        } = &mut mm.role_spec
                    {
                        *intent_part_uuid = Some(
                            ferraid_core::meta::IntentPartUuid::from_guid(p1_pu.as_guid()).unwrap(),
                        );
                    }
                }
            })
            .unwrap();
        }

        // First verify the low-level slice wiper isolates sibling intent AND a
        // foreign pool's P2 on the same shared disk (open_pool_locked itself
        // fails closed on explicit mixed-pool device lists via reject_other_disk_pools).
        {
            let lock = ferraid_datapath::disk::device::open_exclusive_backing::<
                ferraid_datapath::disk::device::ReadWrite,
            >(&shared)
            .unwrap();
            let p0_pu = p0_intent_pu;
            let p1_pu = p1_intent_pu;
            let scope = ferraid_datapath::disk::member_format::WipeScope {
                array_guid: created.array_guid,
                target_part_uuids: BTreeSet::from([p1_pu]),
                keep_part_uuids: BTreeSet::from([p0_pu]),
                allow_unowned_pool_headers: false,
            };
            assert!(
                ferraid_datapath::disk::member_format::wipe_member_slices_locked(&lock, &scope)
                    .unwrap()
            );
            let sf = FileDev::open(&shared, false).unwrap();
            assert!(
                smol::block_on(open_parity_intent(
                    sf.slice(i1_off, part_len).unwrap(),
                    *created.array_guid.as_bytes(),
                    None
                ))
                .unwrap()
                .is_none(),
                "removed parity-1 intent MUST be wiped"
            );
            assert!(
                smol::block_on(open_parity_intent(
                    sf.slice(i0_off, part_len).unwrap(),
                    *created.array_guid.as_bytes(),
                    None
                ))
                .unwrap()
                .is_some(),
                "active sibling parity-0 intent MUST remain intact"
            );
            let foreign_cfg = smol::block_on(read_best(&sf.slice(fm_off, part_len).unwrap(), None))
                .unwrap()
                .expect("foreign P2 MUST remain intact");
            assert_eq!(foreign_cfg.meta.array_name, "otherpool");
        }

        // Now recreate parity-1's intent without the foreign P2 (single-pool
        // shared intent disk) and run remove_disk_with_wipe end-to-end.
        {
            let f = std::fs::OpenOptions::new()
                .read(true)
                .write(true)
                .open(&shared)
                .unwrap();
            let parts = vec![
                ferraid_datapath::disk::gpt::GptPartition {
                    part_num: 1,
                    type_guid: ferraid_datapath::disk::gpt::FERRAID_INTENT_TYPE_GUID_BYTES,
                    part_uuid: *p0_intent_pu.as_bytes(),
                    first_lba: i0_off / 512,
                    last_lba: (i0_off + part_len) / 512 - 1,
                    attributes: 0,
                    name: "p0-intent".into(),
                },
                ferraid_datapath::disk::gpt::GptPartition {
                    part_num: 2,
                    type_guid: ferraid_datapath::disk::gpt::FERRAID_INTENT_TYPE_GUID_BYTES,
                    part_uuid: *p1_intent_pu.as_bytes(),
                    first_lba: i1_off / 512,
                    last_lba: (i1_off + part_len) / 512 - 1,
                    attributes: 0,
                    name: "p1-intent".into(),
                },
            ];
            ferraid_datapath::disk::gpt::write_gpt_layout(&f, 8 << 20, 512, [0x99; 16], &parts)
                .unwrap();
            let fdev = FileDev::from_file(f).unwrap();
            let ip1 = intent_params_with_epoch(
                *created.array_guid.as_bytes(),
                *p1_guid.as_bytes(),
                REGION,
                created.parity_cover,
                0,
            );
            smol::block_on(IntentLog::create(
                fdev.slice(i1_off, part_len).unwrap(),
                ip1,
            ))
            .unwrap();
            let ip0 = intent_params_with_epoch(
                *created.array_guid.as_bytes(),
                *p0_guid.as_bytes(),
                REGION,
                created.parity_cover,
                0,
            );
            smol::block_on(IntentLog::create(
                fdev.slice(i0_off, part_len).unwrap(),
                ip0,
            ))
            .unwrap();
        }

        let rep = remove_disk_with_wipe(
            "sharedwipe",
            &[d0, p0, p1, shared.clone()],
            "parity-1",
            true,
            &RemoveOptions {
                host_config_dirs: vec![pools_dir],
                intent_log_dir: None,
                run_dir: Some(run_dir),
            },
        )
        .unwrap();
        assert!(rep.wiped);
        assert!(rep.wipe_errors.is_empty(), "errors: {:?}", rep.wipe_errors);
        assert!(
            rep.wiped_paths
                .iter()
                .any(|p| p.file_name() == shared.file_name()),
            "wiped_paths must include actual external intent device: {:?}",
            rep.wiped_paths
        );

        let sf = FileDev::open(&shared, false).unwrap();
        assert!(
            smol::block_on(open_parity_intent(
                sf.slice(i1_off, part_len).unwrap(),
                *created.array_guid.as_bytes(),
                None
            ))
            .unwrap()
            .is_none(),
            "removed parity-1 intent MUST be wiped"
        );
        assert!(
            smol::block_on(open_parity_intent(
                sf.slice(i0_off, part_len).unwrap(),
                *created.array_guid.as_bytes(),
                None
            ))
            .unwrap()
            .is_some(),
            "active sibling parity-0 intent MUST remain intact"
        );
    }

    #[test]
    fn p2_d10_d11_d12_import_local_stale_intent_rename_collision_and_rebind_dup_uuid() {
        let dir = tempdir();
        let pools_a = dir.path().join("pools_a");
        let pools_b = dir.path().join("pools_b");
        let run_dir = dir.path().join("run");
        let d0 = dir.path().join("d0.img");
        let p0 = dir.path().join("p0.img");
        let d0_alt = dir.path().join("d0_alt.img");
        let d1_host = dir.path().join("d1_host.img");
        let p0_host = dir.path().join("p0_host.img");
        for p in [&d0, &p0, &d0_alt, &d1_host, &p0_host] {
            make_disk(p, DISK_LEN);
        }

        // Pool A (`alpha`) with All placement.
        let alpha = format_pool_with_options(
            "alpha",
            std::slice::from_ref(&d0),
            std::slice::from_ref(&p0),
            GRANULE,
            REGION,
            &CreateOptions {
                config_placement: ConfigPlacement::All,
                host_config_dirs: vec![pools_a.clone()],
                ..Default::default()
            },
        )
        .unwrap();

        // P2-D10: re-importing an already-local pool is rejected.
        let err_local = import_pool(
            "alpha",
            &[d0.clone(), p0.clone()],
            None,
            false,
            std::slice::from_ref(&pools_a),
            Some(&run_dir),
        )
        .expect_err("re-importing local pool must fail");
        assert!(
            format!("{err_local:#}").contains("already local"),
            "got: {err_local:#}"
        );

        // P2-D10: `import_pool(..., assume_clean = true)` overwrites stale dirty/wrong-epoch intent file.
        let p0_guid = alpha.disks[1].guid;
        let stale_ipath = pool_intent_path(&pools_b, &alpha.array_guid.to_hex(), &p0_guid.to_hex());
        ferraid_datapath::disk::member_format::ensure_external_intent_file(&stale_ipath, 1 << 20)
            .unwrap();
        {
            let stale_dev = FileDev::open(&stale_ipath, true).unwrap();
            let stale_ip = intent_params_with_epoch(
                *alpha.array_guid.as_bytes(),
                *p0_guid.as_bytes(),
                REGION,
                alpha.parity_cover,
                99, // wrong stale epoch
            );
            let log = smol::block_on(IntentLog::create(stale_dev, stale_ip)).unwrap();
            smol::block_on(log.mark_dirty(0..1)).unwrap();
            assert!(!log.was_clean_shutdown());
        }
        let imp = import_pool(
            "alpha",
            &[d0.clone(), p0.clone()],
            None,
            true,
            std::slice::from_ref(&pools_b),
            Some(&run_dir),
        )
        .unwrap();
        assert_eq!(imp.epochs_bumped, 0);
        let idev = FileDev::open(&stale_ipath, false).unwrap();
        let reopened_intent =
            smol::block_on(open_parity_intent(idev, *alpha.array_guid.as_bytes(), None))
                .unwrap()
                .expect("valid overwritten intent");
        assert!(reopened_intent.was_clean_shutdown());
        assert_eq!(reopened_intent.params().parity_epoch(), 0);

        // Pool B (`beta`) in `pools_a` with Host placement for rename collision & rebind tests.
        let first_lba = (1 << 20) / 512;
        let last_lba = (17 << 20) / 512 - 1;
        let alt_last_lba = (19 << 20) / 512 - 1;
        write_test_gpt_p1(&d1_host, DISK_LEN, first_lba, last_lba, 0, "beta-d0");
        write_test_gpt_p1(&d0_alt, DISK_LEN, first_lba, alt_last_lba, 0, "alt-d0");
        format_pool_with_options(
            "beta",
            std::slice::from_ref(&d1_host),
            std::slice::from_ref(&p0_host),
            GRANULE,
            REGION,
            &CreateOptions {
                config_placement: ConfigPlacement::Host,
                data_init: DataInitMode::Adopt,
                host_config_dirs: vec![pools_a.clone()],
                ..Default::default()
            },
        )
        .unwrap();

        // P2-D11: renaming `beta` -> `alpha` collides with existing local pool `alpha`.
        let err_rename = rename_pool_offline(
            "beta",
            "alpha",
            &[d1_host.clone(), p0_host.clone()],
            std::slice::from_ref(&pools_a),
            Some(&run_dir),
        )
        .expect_err("rename collision must fail");
        assert!(
            format!("{err_rename:#}").contains("already uses that name"),
            "got: {err_rename:#}"
        );

        // P2-D12: rebinding two members to distinct backing files carrying the same
        // GPT `part_uuid` violates global UUID uniqueness and fails `preview.validate()`.
        let d0_alt_dup = dir.path().join("d0_alt_dup.img");
        std::fs::copy(&d0_alt, &d0_alt_dup).unwrap();
        let err_dup_uuid = rebind_disks_with_devices(
            "beta",
            &[d1_host, p0_host],
            &[("data-0".into(), d0_alt), ("parity-0".into(), d0_alt_dup)],
            std::slice::from_ref(&pools_a),
            true,
            Some(&run_dir),
        )
        .expect_err("duplicate target part_uuid must fail");
        assert!(
            format!("{err_dup_uuid:#}").contains("invalid pool config")
                && format!("{err_dup_uuid:#}").contains("duplicate"),
            "got: {err_dup_uuid:#}"
        );
    }

    #[test]
    fn f18_rebind_parity_role_and_import_epoch_overflow_propagate() {
        let dir = tempdir();
        let pools_a = dir.path().join("pools_a");
        let pools_b = dir.path().join("pools_b");
        let run_dir = dir.path().join("run");
        let d0 = dir.path().join("d0.img");
        let p0 = dir.path().join("p0.img");
        let p0_new = dir.path().join("p0_new.img");
        let p0_xfs = dir.path().join("p0_xfs.img");
        for p in [&d0, &p0, &p0_new, &p0_xfs] {
            make_disk(p, DISK_LEN);
        }
        let first_lba = (1 << 20) / 512;
        let last_lba = (19 << 20) / 512 - 1;
        write_test_gpt_p1(&p0_new, DISK_LEN, first_lba, last_lba, 0, "p0-new");
        write_test_gpt_p1(&p0_xfs, DISK_LEN, first_lba, last_lba, 0, "p0-xfs");
        stamp_xfs_magic(&p0_xfs, 1 << 20, &[0x66; 16]);

        // Host-placement pool: parity-0 has `has_config == false`, eligible for rebind.
        format_pool_with_options(
            "parrebind",
            std::slice::from_ref(&d0),
            std::slice::from_ref(&p0),
            GRANULE,
            REGION,
            &CreateOptions {
                config_placement: ConfigPlacement::Host,
                host_config_dirs: vec![pools_a.clone()],
                ..Default::default()
            },
        )
        .unwrap();

        // P2-D12: `TargetRole::Parity` refuses unforced foreign XFS target (unlike DataAdd+adopt).
        let err_xfs = rebind_disks_with_devices(
            "parrebind",
            &[d0.clone(), p0.clone()],
            &[("parity-0".into(), p0_xfs)],
            std::slice::from_ref(&pools_a),
            false,
            Some(&run_dir),
        )
        .expect_err("parity rebind onto foreign XFS without --force must fail");
        assert!(
            format!("{err_xfs:#}").contains("pre-flight check failed"),
            "got: {err_xfs:#}"
        );

        // With `force = true`, parity rebind succeeds.
        let rep = rebind_disks_with_devices(
            "parrebind",
            &[d0, p0],
            &[("parity-0".into(), p0_new)],
            std::slice::from_ref(&pools_a),
            true,
            Some(&run_dir),
        )
        .unwrap();
        assert_eq!(rep.rebound[0].0, "parity-0");

        // P2-D10: `import_pool` propagates `bump_all_parity_epochs` overflow (`u64::MAX`)
        // via `try_update` and rolls back newly created host `config.img`.
        let id0 = dir.path().join("id0.img");
        let ip0 = dir.path().join("ip0.img");
        make_disk(&id0, DISK_LEN);
        make_disk(&ip0, DISK_LEN);
        let ov = format_pool_with_options(
            "epochmax",
            std::slice::from_ref(&id0),
            std::slice::from_ref(&ip0),
            GRANULE,
            REGION,
            &CreateOptions {
                config_placement: ConfigPlacement::All,
                host_config_dirs: vec![pools_a.clone()],
                ..Default::default()
            },
        )
        .unwrap();
        {
            let mut lp = open_pool_in(
                "epochmax",
                &[id0.clone(), ip0.clone()],
                std::slice::from_ref(&pools_a),
            )
            .unwrap();
            sync_and_commit_offline_update(&mut lp, None, Vec::new(), "max epoch", |m| {
                for mm in &mut m.members {
                    if let ferraid_core::meta::MemberRoleSpec::Parity { parity_epoch, .. } =
                        &mut mm.role_spec
                    {
                        *parity_epoch = u64::MAX;
                    }
                }
            })
            .unwrap();
        }
        let err_ov = import_pool(
            "epochmax",
            &[id0, ip0],
            None,
            false,
            std::slice::from_ref(&pools_b),
            Some(&run_dir),
        )
        .expect_err("parity_epoch u64::MAX overflow must propagate");
        assert!(
            format!("{err_ov:#}").contains("parity_epoch overflow"),
            "got: {err_ov:#}"
        );
        assert_eq!(
            classify_pool_locality(ov.array_guid, &[pools_b]),
            PoolLocality::Foreign
        );
    }

    #[test]
    fn f8c_remove_post_commit_wipe_error_preserves_report_and_runs_cleanup() {
        let dir = tempdir();
        let pools_dir = dir.path().join("pools");
        let intent_dir = dir.path().join("intent");
        let run_dir = dir.path().join("run");
        let d0 = dir.path().join("d0.img");
        let p0 = dir.path().join("p0.img");
        let p1 = dir.path().join("p1.img");
        for p in [&d0, &p0, &p1] {
            make_disk(p, DISK_LEN);
        }

        let created = format_pool_with_options(
            "wiperr",
            std::slice::from_ref(&d0),
            &[p0.clone(), p1.clone()],
            GRANULE,
            REGION,
            &CreateOptions {
                config_placement: ConfigPlacement::Host,
                host_config_dirs: vec![pools_dir.clone()],
                intent_log_dir: Some(intent_dir.clone()),
                ..Default::default()
            },
        )
        .unwrap();

        let p1_guid = created.disks[2].guid;
        let pool_id = created.array_guid.to_hex();
        let cfg_path = host_config_path(&pools_dir.join(&pool_id));
        let seq_before = read_verified_config_img(&cfg_path).unwrap().seqno;
        let ipath = pool_intent_path(&intent_dir, &pool_id, &p1_guid.to_hex());
        assert!(ipath.exists(), "host intent file for parity-1 must exist");

        let rstate_path = rebuild_state_path(&intent_dir, &pool_id);
        let rstate = ferraid_core::rebuild_state::RebuildState {
            array_guid: PoolGuid::try_new(created.array_guid).unwrap(),
            member_role: MemberRole::Parity,
            clean_pause: false,
            old_part_uuid: PayloadPartUuid::try_new(p1_guid).unwrap(),
            new_part_uuid: PayloadPartUuid::from_bytes([0x56; 16]).unwrap(),
            new_meta_part_uuid: Some(MetaPartUuid::from_bytes([0x78; 16]).unwrap()),
            new_intent_part_uuid: Some(
                ferraid_core::meta::IntentPartUuid::from_bytes([0x9a; 16]).unwrap(),
            ),
            cursor_granule: 7,
            parity_epoch: 0,
        };
        ferraid_datapath::disk::rebuild_state::write_rebuild_state(&rstate_path, &rstate).unwrap();
        assert!(rstate_path.exists());

        let rep = remove_disk_inner_with_wiper(
            "wiperr",
            &[d0, p0, p1.clone()],
            "parity-1",
            true,
            &RemoveOptions {
                host_config_dirs: vec![pools_dir],
                intent_log_dir: Some(intent_dir),
                run_dir: Some(run_dir),
            },
            None,
            |_rw, _scope| bail!("simulated wipe EIO"),
        )
        .expect("post-commit wipe failure must still return Ok(RemoveReport)");

        assert!(!rep.wiped);
        assert!(rep.wiped_paths.is_empty());
        assert_eq!(rep.wipe_errors.len(), 1);
        assert_eq!(
            rep.wipe_errors[0].0.file_name(),
            p1.file_name(),
            "unexpected wipe_errors: {:?}",
            rep.wipe_errors
        );
        assert!(
            rep.wipe_errors[0].1.contains("simulated wipe EIO"),
            "unexpected wipe_errors: {:?}",
            rep.wipe_errors
        );
        assert!(rep.seqno > seq_before, "removal must have committed");
        let after = read_verified_config_img(&cfg_path).unwrap();
        assert_eq!(after.seqno, rep.seqno);
        assert!(
            after
                .meta
                .members
                .iter()
                .all(|m| m.part_uuid.as_guid() != p1_guid),
            "removed parity-1 must be absent from committed config"
        );
        assert!(
            !rstate_path.exists(),
            "rebuild.state cleanup must run despite post-commit wipe error"
        );
        assert!(
            !ipath.exists(),
            "obsolete host intent cleanup must run despite post-commit wipe error"
        );
    }

    #[test]
    fn f9_wipe_devices_for_pool_rejects_unowned_or_mixed_and_wipes_intent_only() {
        let dir = tempdir();
        let pools_a = dir.path().join("pools_a");
        let pools_b = dir.path().join("pools_b");
        let run_dir = dir.path().join("run");
        let d0 = dir.path().join("d0.img");
        let p0 = dir.path().join("p0.img");
        let d1 = dir.path().join("d1.img");
        let p1 = dir.path().join("p1.img");
        let blank = dir.path().join("blank.img");
        let intent_only = dir.path().join("intent_only.img");
        for p in [&d0, &p0, &d1, &p1, &blank] {
            make_disk(p, DISK_LEN);
        }
        make_disk(&intent_only, 4 << 20);

        let alpha = format_pool_with_options(
            "wipea",
            std::slice::from_ref(&d0),
            std::slice::from_ref(&p0),
            GRANULE,
            REGION,
            &CreateOptions {
                config_placement: ConfigPlacement::All,
                host_config_dirs: vec![pools_a],
                ..Default::default()
            },
        )
        .unwrap();
        format_pool_with_options(
            "wipeb",
            std::slice::from_ref(&d1),
            std::slice::from_ref(&p1),
            GRANULE,
            REGION,
            &CreateOptions {
                config_placement: ConfigPlacement::All,
                host_config_dirs: vec![pools_b],
                ..Default::default()
            },
        )
        .unwrap();

        // 1. Blank/unowned disk paired with pool disk MUST be refused.
        let err_blank = wipe_devices_for_pool(&[d0.clone(), blank], "wipea", &[], Some(&run_dir))
            .expect_err("unowned disk must be refused");
        assert!(
            format!("{err_blank:#}").contains("no authenticated ferraid"),
            "got: {err_blank:#}"
        );

        // 2. Mixed pools MUST be refused.
        let err_mix = wipe_devices_for_pool(&[d0, d1], "wipea", &[], Some(&run_dir))
            .expect_err("mixed pool devices must be refused");
        assert!(
            format!("{err_mix:#}").contains("multiple pools"),
            "got: {err_mix:#}"
        );

        // 3. Valid intent-only disk owned by `alpha` wipes cleanly when confirmed by GUID.
        {
            let f = std::fs::OpenOptions::new()
                .read(true)
                .write(true)
                .open(&intent_only)
                .unwrap();
            let parts = vec![ferraid_datapath::disk::gpt::GptPartition {
                part_num: 1,
                type_guid: ferraid_datapath::disk::gpt::FERRAID_INTENT_TYPE_GUID_BYTES,
                part_uuid: [0x61; 16],
                first_lba: (1 << 20) / 512,
                last_lba: (2 << 20) / 512 - 1,
                attributes: 0,
                name: "intent-only".into(),
            }];
            ferraid_datapath::disk::gpt::write_gpt_layout(&f, 4 << 20, 512, [0x62; 16], &parts)
                .unwrap();
            let fdev = FileDev::from_file(f)
                .unwrap()
                .slice(1 << 20, 1 << 20)
                .unwrap();
            let ip = intent_params_with_epoch(
                *alpha.array_guid.as_bytes(),
                [0x63; 16],
                REGION,
                alpha.parity_cover,
                0,
            );
            smol::block_on(IntentLog::create(fdev, ip)).unwrap();
        }
        let wrep = wipe_devices_for_pool(
            std::slice::from_ref(&intent_only),
            &alpha.array_guid.to_hex(),
            &[],
            Some(&run_dir),
        )
        .unwrap();
        assert_eq!(wrep.pool_guid, alpha.array_guid);
        assert_eq!(wrep.wiped_devices, vec![intent_only.clone()]);
        let islice = FileDev::open(&intent_only, false)
            .unwrap()
            .slice(1 << 20, 1 << 20)
            .unwrap();
        assert!(
            smol::block_on(open_parity_intent(
                islice,
                *alpha.array_guid.as_bytes(),
                None
            ))
            .unwrap()
            .is_none()
        );
    }

    #[test]
    fn p1_10_add_with_unwritable_intent_dir_leaves_new_disk_untouched() {
        let dir = tempdir();
        let pools_dir = dir.path().join("pools");
        let run_dir = dir.path().join("run");
        let d0 = dir.path().join("d0.img");
        let p0 = dir.path().join("p0.img");
        let d1_new = dir.path().join("d1_new.img");
        for p in [&d0, &p0, &d1_new] {
            make_disk(p, DISK_LEN);
        }
        format_pool_with_options(
            "addstage",
            std::slice::from_ref(&d0),
            std::slice::from_ref(&p0),
            GRANULE,
            REGION,
            &CreateOptions {
                config_placement: ConfigPlacement::Host,
                host_config_dirs: vec![pools_dir.clone()],
                ..Default::default()
            },
        )
        .unwrap();

        let before = std::fs::read(&d1_new).unwrap();
        let blocked_intent = dir.path().join("blocked_intent");
        std::fs::write(&blocked_intent, b"not-a-dir").unwrap();

        assert!(
            add_data_disks_with_options(
                "addstage",
                &[d0, p0],
                std::slice::from_ref(&d1_new),
                &AddOptions {
                    data_init: DataInitMode::Fresh,
                    force: false,
                    host_config_dirs: vec![pools_dir],
                    intent_log_dir: Some(blocked_intent),
                    run_dir: Some(run_dir),
                },
            )
            .is_err()
        );
        assert_eq!(
            std::fs::read(&d1_new).unwrap(),
            before,
            "new disk must remain byte-for-byte untouched"
        );
    }

    #[test]
    fn p2_d9_wipe_verifies_confirm_before_locking_and_p2_d10_import_rolls_back_on_error() {
        let dir = tempdir();
        let pools_src = dir.path().join("pools_src");
        let pools_ok = dir.path().join("pools_ok");
        let pools_bad = dir.path().join("pools_bad");
        let run_dir = dir.path().join("run");
        std::fs::write(&pools_bad, b"not-a-dir").unwrap();

        let d0 = dir.path().join("d0.img");
        let p0 = dir.path().join("p0.img");
        make_disk(&d0, DISK_LEN);
        make_disk(&p0, DISK_LEN);
        let created = format_pool_with_options(
            "lockord",
            std::slice::from_ref(&d0),
            std::slice::from_ref(&p0),
            GRANULE,
            REGION,
            &CreateOptions {
                config_placement: ConfigPlacement::All,
                host_config_dirs: vec![pools_src.clone()],
                ..Default::default()
            },
        )
        .unwrap();

        // P2-D9: with BOTH device flock and pool.lock held, wrong `confirm_pool` must still
        // fail on the ownership mismatch (lockless probe + confirm runs before any lock!).
        let _dev_lock = open_exclusive_backing::<ReadWrite>(&d0).unwrap();
        let lock_path =
            ferraid_datapath::disk::pool_lock::pool_lock_path(&run_dir, created.array_guid);
        let _pool_lock =
            ferraid_datapath::disk::pool_lock::PoolLockGuard::acquire(&lock_path).unwrap();
        let err_wrong = wipe_devices_for_pool(
            std::slice::from_ref(&d0),
            "wrongpool",
            std::slice::from_ref(&pools_src),
            Some(&run_dir),
        )
        .expect_err("wrong confirm_pool must fail before locking");
        assert!(
            format!("{err_wrong:#}").contains("not 'wrongpool'"),
            "got: {err_wrong:#}"
        );
        drop(_pool_lock);
        drop(_dev_lock);

        // P2-D10: if creating the second host `config.img` fails during `import_pool`, the
        // first newly created `config.img` and its pool subdir are rolled back so the pool
        // does not appear `Local` on retry.
        let err_imp = import_pool(
            "lockord",
            &[d0.clone(), p0.clone()],
            None,
            false,
            &[pools_ok.clone(), pools_bad],
            Some(&run_dir),
        )
        .expect_err("import with unwritable second host dir must fail");
        assert!(
            format!("{err_imp:#}").contains("create config.img dir")
                || format!("{err_imp:#}").contains("Not a directory"),
            "got: {err_imp:#}"
        );
        let rolled_back_dir = pools_ok.join(created.array_guid.to_hex());
        assert!(
            !rolled_back_dir.join(CONFIG_IMG_FILENAME).exists(),
            "newly created config.img must be rolled back on error"
        );
        assert!(
            !rolled_back_dir.exists(),
            "newly created pool dir must be rolled back on error"
        );
        assert_eq!(
            classify_pool_locality(created.array_guid, std::slice::from_ref(&pools_ok)),
            PoolLocality::Foreign
        );

        // F-8(b): `import_pool(..., assume_clean = true)` with a blocking intent path rolls
        // back host `config.img` BEFORE committing so the pool remains `Foreign`.
        let p0_guid = created.disks[1].guid;
        let blocking_intent =
            pool_intent_path(&pools_ok, &created.array_guid.to_hex(), &p0_guid.to_hex());
        std::fs::create_dir_all(&blocking_intent).unwrap();
        let err_clean = import_pool(
            "lockord",
            &[d0, p0],
            None,
            true,
            std::slice::from_ref(&pools_ok),
            Some(&run_dir),
        )
        .expect_err("assume_clean import with blocked intent file must fail");
        assert!(
            format!("{err_clean:#}").contains("external intent")
                || format!("{err_clean:#}").contains("directory"),
            "got: {err_clean:#}"
        );
        assert_eq!(
            classify_pool_locality(created.array_guid, &[pools_ok]),
            PoolLocality::Foreign
        );
    }

    #[test]
    fn offline_plan_cas_rejects_stale_seqno_under_pool_lock() {
        use crate::control::errors::{ExitClass, classify_error};
        use ferraid_datapath::disk::planner::{PlanCas, PlanError, derive_offline_plan};
        use ferraid_proto::rpc::{ConfirmFlags, PlanAction};

        let dir = tempdir();
        let run_dir = dir.path().join("run");
        let host_dir = dir.path().join("var");
        std::fs::create_dir_all(&run_dir).unwrap();
        std::fs::create_dir_all(&host_dir).unwrap();

        let d0 = dir.path().join("d0.img");
        let p0 = dir.path().join("p0.img");
        make_disk(&d0, 20 << 20);
        make_disk(&p0, 20 << 20);
        let created = format_pool_with_options(
            "caspool",
            std::slice::from_ref(&d0),
            std::slice::from_ref(&p0),
            4096,
            64 << 10,
            &CreateOptions {
                config_placement: ConfigPlacement::All,
                host_config_dirs: vec![host_dir.clone()],
                ..Default::default()
            },
        )
        .unwrap();

        let devs = vec![d0.clone(), p0.clone()];
        let action = PlanAction::PoolRename {
            pool: "caspool".into(),
            new_name: "caspool2".into(),
        };
        let derived = derive_offline_plan(&action, &devs, 1, Some(created.array_guid), 0).unwrap();
        let cas = PlanCas::from_plan(
            action,
            devs.clone(),
            Some(created.array_guid),
            &derived.plan,
            ConfirmFlags::default(),
        );

        // Concurrent offline mutation bumps seqno 1 -> 2 before our rename acquires PoolLockGuard.
        recover_pool_offline(
            "caspool",
            &devs,
            std::slice::from_ref(&host_dir),
            Some(&run_dir),
        )
        .unwrap();

        let err = rename_pool_offline_with_cas(
            "caspool",
            "caspool2",
            &devs,
            std::slice::from_ref(&host_dir),
            Some(&run_dir),
            Some(&cas),
        )
        .unwrap_err();
        assert!(
            matches!(
                err.downcast_ref::<PlanError>(),
                Some(PlanError::StalePlan(_))
            ),
            "expected PlanError::StalePlan under lock, got: {err:#}"
        );
        assert_eq!(classify_error(&err).exit_class, ExitClass::Conflict);

        // Pool name remained unchanged (`caspool`) at seqno 2.
        let lp = open_pool_in("caspool", &devs, std::slice::from_ref(&host_dir)).unwrap();
        assert_eq!(lp.meta.array_name, "caspool");
        assert_eq!(lp.seqno, 2);
    }
}
