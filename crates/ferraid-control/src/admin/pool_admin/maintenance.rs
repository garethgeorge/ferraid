use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail, ensure};
use ferraid_core::blockdev::BlockDev;
use ferraid_core::file_dev::FileDev;
use ferraid_core::intent::IntentLog;
use ferraid_core::meta::{Guid, PoolName};

use ferraid_datapath::disk::device::{
    DeviceKey, ExclusiveBacking, ReadWrite, lookup_kernel_partition_for_dev,
    open_exclusive_backing, open_inspect_backing,
};
use ferraid_datapath::disk::host_config::{
    matches_pool_selector, resolve_host_config_dirs, scan_host_configs_in_dirs,
};
use ferraid_datapath::disk::member_format::{WipeScope, wipe_member_slices_locked};
use ferraid_datapath::disk::planner::PlanCas;
use ferraid_datapath::disk::preflight::{
    check_mounts_and_holders_for_backing, dedup_canonical_devices,
};

use super::{
    acquire_pool_lock_for, open_pool_locked_with_cas, require_ok_members_present,
    sync_and_commit_offline_update,
};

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
