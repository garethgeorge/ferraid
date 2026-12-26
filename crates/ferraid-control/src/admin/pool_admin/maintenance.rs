use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail, ensure};
use ferraid_core::meta::{Guid, PoolName};
use ferraid_datapath::disk::device::{
    DeviceKey, ExclusiveBacking, ReadWrite, device_key_for, open_exclusive_backing,
    open_inspect_backing,
};
use ferraid_datapath::disk::host_config::{
    matches_pool_selector, resolve_host_config_dirs, scan_host_configs_in_dirs,
};
use ferraid_datapath::disk::member_format::{WipeScope, wipe_member_slices_locked};
use ferraid_datapath::disk::planner::{FingerprintTarget, check_confirmations, fingerprint_plan};
use ferraid_datapath::disk::pool_lock::validate_safe_name;
use ferraid_datapath::disk::preflight::{
    InspectedDevice, dedup_canonical_devices, ensure_unmounted_and_unheld, inspect_backing,
};
use ferraid_datapath::disk::probe::inspect_device_pool_owners;
use ferraid_proto::rpc::{ActionPlan, ConfirmFlags, PlanImpact};

use crate::admin::op::{LocalPoolTarget, OfflineOp, PoolView, verify_expected_plan};

use super::{acquire_pool_lock_for, sync_and_commit_offline_update};

// ---- Offline `pool rename` -------------------------------------------------

/// Summary of [`RenamePoolOp`] / [`rename_pool_offline`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RenamePoolReport {
    pub old_name: String,
    pub new_name: String,
    pub array_guid: Guid,
    pub seqno: u64,
}

/// Offline `pool rename` operation implementing [`OfflineOp`].
pub struct RenamePoolOp<'a> {
    pub target: LocalPoolTarget<'a>,
    pub new_name: &'a str,
}

fn plan_rename(view: &PoolView<'_>, new_name: &str) -> Result<(ActionPlan, PoolName, String)> {
    validate_safe_name(new_name).context("invalid new pool name")?;
    let target_name = PoolName::new(new_name).context("invalid new pool name")?;
    view.require_ok_members_present(None)?;
    let old_name = view.meta.array_name.to_string();
    if old_name != new_name
        && let Some((_, existing)) = scan_host_configs_in_dirs(view.host_config_dirs)
            .into_iter()
            .find(|(_, page)| {
                page.meta.array_name == target_name && page.meta.array_guid != view.meta.array_guid
            })
    {
        bail!(
            "cannot rename pool '{old_name}' to '{new_name}': another local pool already uses that name (guid {})",
            existing.meta.array_guid
        );
    }
    let fp = fingerprint_plan(
        Some(view.meta.array_guid.as_guid()),
        view.seqno,
        FingerprintTarget::Member {
            action: "pool_rename",
            member_guid: view.meta.array_guid.as_guid(),
        },
    );
    let plan = ActionPlan {
        summary: format!("rename stopped pool '{old_name}' -> '{new_name}'"),
        config_seqno: view.seqno,
        target_fingerprint: fp,
        impacts: Vec::new(),
        required_confirmations: ConfirmFlags::default(),
    };
    Ok((plan, target_name, old_name))
}

impl<'a> OfflineOp for RenamePoolOp<'a> {
    type Report = RenamePoolReport;

    fn preview(&self) -> Result<ActionPlan> {
        validate_safe_name(self.new_name).context("invalid new pool name")?;
        let ro = self.target.inspect(false)?;
        let (plan, _, _) = plan_rename(&PoolView::from_inspected(&ro), self.new_name)?;
        Ok(plan)
    }

    fn apply(&self, expected: Option<&ActionPlan>) -> Result<RenamePoolReport> {
        validate_safe_name(self.new_name).context("invalid new pool name")?;
        let mut locked = self.target.lock(false, None)?;
        let lp = &mut locked.lp;
        let (live_plan, target_name, old_name) = plan_rename(&lp.as_view(), self.new_name)?;
        let confirm = self.confirm_flags();
        if expected.is_some() {
            verify_expected_plan(expected, &live_plan, &confirm)?;
        } else {
            check_confirmations(&live_plan.required_confirmations, &confirm)?;
        }
        if old_name == self.new_name {
            return Ok(RenamePoolReport {
                old_name,
                new_name: self.new_name.to_string(),
                array_guid: lp.meta.array_guid.as_guid(),
                seqno: lp.seqno,
            });
        }
        let (seqno, _) =
            sync_and_commit_offline_update(lp, None, Vec::new(), "commit pool rename", |m| {
                m.array_name = target_name.clone();
            })?;
        Ok(RenamePoolReport {
            old_name,
            new_name: self.new_name.to_string(),
            array_guid: lp.meta.array_guid.as_guid(),
            seqno,
        })
    }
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
    RenamePoolOp {
        target: LocalPoolTarget {
            pool,
            member_devices,
            host_config_dirs,
            run_dir,
        },
        new_name,
    }
    .apply(None)
}

// ---- Offline `pool recover` ------------------------------------------------

/// Summary of [`RecoverPoolOp`] / [`recover_pool_offline`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RecoverPoolReport {
    pub array_name: String,
    pub array_guid: Guid,
    pub prev_seqno: u64,
    pub new_seqno: u64,
    pub replicas_synced: usize,
}

/// Offline `pool recover` operation implementing [`OfflineOp`].
pub struct RecoverPoolOp<'a> {
    pub target: LocalPoolTarget<'a>,
}

fn plan_recover(view: &PoolView<'_>) -> ActionPlan {
    let fp = fingerprint_plan(
        Some(view.meta.array_guid.as_guid()),
        view.seqno,
        FingerprintTarget::Member {
            action: "pool_recover",
            member_guid: view.meta.array_guid.as_guid(),
        },
    );
    ActionPlan {
        summary: format!("recover config mirror for pool '{}'", view.meta.array_name),
        config_seqno: view.seqno,
        target_fingerprint: fp,
        impacts: Vec::new(),
        required_confirmations: ConfirmFlags::default(),
    }
}

impl<'a> OfflineOp for RecoverPoolOp<'a> {
    type Report = RecoverPoolReport;

    fn preview(&self) -> Result<ActionPlan> {
        let ro = self.target.inspect(false)?;
        Ok(plan_recover(&PoolView::from_inspected(&ro)))
    }

    fn apply(&self, expected: Option<&ActionPlan>) -> Result<RecoverPoolReport> {
        let mut locked = self.target.lock(false, None)?;
        let lp = &mut locked.lp;
        let live_plan = plan_recover(&lp.as_view());
        let confirm = self.confirm_flags();
        if expected.is_some() {
            verify_expected_plan(expected, &live_plan, &confirm)?;
        } else {
            check_confirmations(&live_plan.required_confirmations, &confirm)?;
        }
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
}

/// OFFLINE `pool recover`: 2PC `ConfigMirror` roll-forward / replica resync
/// repair helper.
#[cfg(any(test, feature = "test-utils"))]
pub fn recover_pool_offline(
    pool: &str,
    member_devices: &[PathBuf],
    host_config_dirs: &[PathBuf],
    run_dir: Option<&Path>,
) -> Result<RecoverPoolReport> {
    RecoverPoolOp {
        target: LocalPoolTarget {
            pool,
            member_devices,
            host_config_dirs,
            run_dir,
        },
    }
    .apply(None)
}

// ---- Offline `disk wipe` ---------------------------------------------------

/// Summary of [`WipeDisksOp`] / [`wipe_devices_for_pool`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WipeReport {
    pub pool_name: String,
    pub pool_guid: Guid,
    pub wiped_devices: Vec<PathBuf>,
}

/// Offline `disk wipe` operation implementing [`OfflineOp`].
pub struct WipeDisksOp<'a> {
    pub devices: &'a [PathBuf],
    pub confirm_pool: &'a str,
    pub force: bool,
    pub host_config_dirs: &'a [PathBuf],
    pub run_dir: Option<&'a Path>,
}

fn plan_wipe(
    devices: &[PathBuf],
    confirm_pool: &str,
    host_dirs: &[PathBuf],
    inspected: &[InspectedDevice],
    owners: &[(BTreeSet<Guid>, Option<String>)],
) -> Result<(ActionPlan, Guid, String)> {
    let mut all_guids: BTreeSet<Guid> = BTreeSet::new();
    let mut disk_name: Option<String> = None;
    for (d, (dev_guids, dev_name)) in devices.iter().zip(owners) {
        ensure!(
            !dev_guids.is_empty(),
            "device {} carries no authenticated ferraid config or intent header; refusing wipe",
            d.display()
        );
        if disk_name.is_none() {
            disk_name = dev_name.clone();
        }
        all_guids.extend(dev_guids.iter().copied());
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
    let live_host = scan_host_configs_in_dirs(host_dirs)
        .into_iter()
        .find(|(_, page)| page.meta.array_guid.as_guid() == pool_guid);
    let pool_name = live_host
        .as_ref()
        .map(|(_, page)| page.meta.array_name.to_string())
        .or(disk_name)
        .unwrap_or_else(|| pool_guid.to_hex());
    ensure!(
        matches_pool_selector(confirm_pool, &pool_name, &pool_guid),
        "the given devices belong to pool '{pool_name}' ({pool_guid}), not '{confirm_pool}'"
    );

    let (is_registered, seqno) = match live_host {
        Some((_, page)) => (true, page.seqno),
        None => (false, 0),
    };
    let insp_refs: Vec<&InspectedDevice> = inspected.iter().collect();
    let fp = fingerprint_plan(
        Some(pool_guid),
        seqno,
        FingerprintTarget::Devices(&insp_refs),
    );
    let mut impacts = Vec::new();
    for (d, insp) in devices.iter().zip(inspected) {
        impacts.push(PlanImpact::DestroysData {
            device: d.display().to_string(),
            detail: "ferraid config and intent metadata headers will be erased".into(),
        });
        if !insp.mounts.is_empty() {
            impacts.push(PlanImpact::MountedVdev {
                vdev: d.display().to_string(),
                mounts: insp.mounts.clone(),
            });
        }
    }
    let plan = ActionPlan {
        summary: format!("wipe ferraid metadata from {} device(s)", devices.len()),
        config_seqno: seqno,
        target_fingerprint: fp,
        impacts,
        required_confirmations: ConfirmFlags {
            adopt: false,
            force: !is_registered,
            confirm_pool: Some(confirm_pool.to_string()),
        },
    };
    Ok((plan, pool_guid, pool_name))
}

impl<'a> OfflineOp for WipeDisksOp<'a> {
    type Report = WipeReport;

    fn confirm_flags(&self) -> ConfirmFlags {
        ConfirmFlags {
            adopt: false,
            force: self.force,
            confirm_pool: Some(self.confirm_pool.to_string()),
        }
    }

    fn preview(&self) -> Result<ActionPlan> {
        ensure!(
            !self.devices.is_empty(),
            "at least one device path is required"
        );
        ensure!(
            !self.confirm_pool.trim().is_empty(),
            "--confirm-pool <pool-or-guid> is required"
        );
        dedup_canonical_devices(self.devices)?;

        let host_dirs = resolve_host_config_dirs(self.host_config_dirs);
        let mut inspected = Vec::with_capacity(self.devices.len());
        let mut owners = Vec::with_capacity(self.devices.len());
        for d in self.devices {
            let backing = open_inspect_backing(d)
                .with_context(|| format!("open {} for wipe verification", d.display()))?;
            let bref = backing.as_backing_ref();
            inspected.push(inspect_backing(d, bref)?);
            owners.push(inspect_device_pool_owners(bref));
        }
        let (plan, _, _) = plan_wipe(
            self.devices,
            self.confirm_pool,
            &host_dirs,
            &inspected,
            &owners,
        )?;
        Ok(plan)
    }

    fn apply(&self, expected: Option<&ActionPlan>) -> Result<WipeReport> {
        ensure!(
            !self.devices.is_empty(),
            "at least one device path is required"
        );
        ensure!(
            !self.confirm_pool.trim().is_empty(),
            "--confirm-pool <pool-or-guid> is required"
        );
        dedup_canonical_devices(self.devices)?;

        // 1. Lockless RO per-device ownership & confirm_pool verification BEFORE taking pool.lock or RW locks.
        let host_dirs = resolve_host_config_dirs(self.host_config_dirs);
        let mut ro_inspected = Vec::with_capacity(self.devices.len());
        let mut ro_owners = Vec::with_capacity(self.devices.len());
        for d in self.devices {
            let backing = open_inspect_backing(d)
                .with_context(|| format!("open {} for wipe verification", d.display()))?;
            let bref = backing.as_backing_ref();
            ro_inspected.push(inspect_backing(d, bref)?);
            ro_owners.push(inspect_device_pool_owners(bref));
        }
        let (_, pool_guid, pool_name) = plan_wipe(
            self.devices,
            self.confirm_pool,
            &host_dirs,
            &ro_inspected,
            &ro_owners,
        )?;

        // 2. Global lock order: PoolLockGuard -> ExclusiveBacking(RW) sorted by DeviceKey.
        let _pool_lock = acquire_pool_lock_for(self.run_dir, pool_guid)?;

        let mut keyed: Vec<(DeviceKey, PathBuf)> = self
            .devices
            .iter()
            .map(|d| {
                let meta = std::fs::metadata(d)
                    .with_context(|| format!("stat {} before locking for wipe", d.display()))?;
                let (key, _, _) = device_key_for(&meta).ok_or_else(|| {
                    anyhow::anyhow!("cannot derive device key for {}", d.display())
                })?;
                Ok((key, d.clone()))
            })
            .collect::<Result<Vec<_>>>()?;
        keyed.sort_by_key(|(k, _)| *k);

        let mut held_locks: BTreeMap<DeviceKey, ExclusiveBacking<ReadWrite>> = BTreeMap::new();
        let mut live_inspected = Vec::with_capacity(keyed.len());
        let mut live_owners = Vec::with_capacity(keyed.len());
        let mut live_paths = Vec::with_capacity(keyed.len());
        for (key, d) in &keyed {
            let backing = open_exclusive_backing::<ReadWrite>(d)?;
            ensure!(
                backing.key() == *key,
                "device {} changed identity before lock acquisition; refusing wipe",
                d.display()
            );
            let bref = backing.as_backing_ref();
            let insp = inspect_backing(d, bref)?;
            ensure_unmounted_and_unheld(&insp)
                .with_context(|| format!("mount/holder check on {}", d.display()))?;
            let owner = inspect_device_pool_owners(bref);
            ensure!(
                owner.0.len() == 1 && owner.0.contains(&pool_guid),
                "on-disk pool identity on {} changed after locking; refusing wipe",
                d.display()
            );
            live_inspected.push(insp);
            live_owners.push(owner);
            live_paths.push(d.clone());
            held_locks.insert(*key, backing);
        }

        let (live_plan, _, _) = plan_wipe(
            &live_paths,
            self.confirm_pool,
            &host_dirs,
            &live_inspected,
            &live_owners,
        )?;
        let confirm = self.confirm_flags();
        if expected.is_some() {
            verify_expected_plan(expected, &live_plan, &confirm)?;
        } else {
            check_confirmations(&live_plan.required_confirmations, &confirm)?;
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
    WipeDisksOp {
        devices,
        confirm_pool,
        force: true,
        host_config_dirs,
        run_dir,
    }
    .apply(None)
}
