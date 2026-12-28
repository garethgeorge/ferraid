use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail, ensure};
use ferraid_core::meta::{Guid, PoolName};
use ferraid_datapath::disk::assemble::{
    OpenPoolOptions, RecoverySnapshot, inspect_replicas_for_recovery, open_replicas_for_recovery,
};
use ferraid_datapath::disk::device::{
    DeviceKey, ExclusiveBacking, ReadWrite, device_key_for, open_exclusive_backing,
    open_inspect_backing,
};
use ferraid_datapath::disk::host_config::{
    find_host_pool_name_collision, matches_pool_selector, resolve_host_config_dir,
    scan_host_configs,
};
use ferraid_datapath::disk::member_format::{WipeScope, wipe_member_slices_locked};
use ferraid_datapath::disk::planner::{FingerprintTarget, fingerprint_plan};
use ferraid_datapath::disk::preflight::{
    InspectedDevice, dedup_canonical_devices, ensure_unmounted_and_unheld, inspect_backing,
};
#[cfg(any(test, feature = "test-utils"))]
use ferraid_datapath::disk::probe::ScanConfig;
use ferraid_datapath::disk::probe::inspect_device_pool_owners;
use ferraid_proto::rpc::{ActionPlan, ConfirmFlags, PlanImpact};

use crate::admin::op::{LocalPoolTarget, OfflineOp, PoolView, verify_expected_plan};

use super::{acquire_pool_lock_for, sync_and_commit_offline_update};

// ---- Offline `pool rename` -------------------------------------------------

/// Summary of [`RenamePoolOp`] / `rename_pool_offline`.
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
    let target_name = PoolName::new(new_name).context("invalid new pool name")?;
    view.require_ok_members_present(None)?;
    let old_name = view.meta.array_name.to_string();
    if old_name != new_name
        && let Some(existing_guid) = find_host_pool_name_collision(
            view.host_config_dir,
            &target_name,
            Some(view.meta.array_guid),
        )
    {
        bail!(
            "cannot rename pool '{old_name}' to '{new_name}': another local pool already uses that name (guid {existing_guid})"
        );
    }
    let fp = fingerprint_plan(
        Some(view.meta.array_guid.as_guid()),
        view.seqno,
        FingerprintTarget::PoolAction("pool_rename"),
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
        let ro = self.target.inspect(false, false)?;
        let (plan, _, _) = plan_rename(&PoolView::from_inspected(&ro), self.new_name)?;
        Ok(plan)
    }

    fn apply(&self, expected: Option<&ActionPlan>) -> Result<RenamePoolReport> {
        let mut locked = self.target.lock(false, false, None)?;
        let lp = &mut locked.lp;
        let (live_plan, target_name, old_name) =
            plan_rename(&PoolView::from_offline(lp), self.new_name)?;
        verify_expected_plan(expected, &live_plan, &self.confirm_flags())?;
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
    scan: &ScanConfig,
    host_config_dir: Option<&Path>,
    run_dir: Option<&Path>,
) -> Result<RenamePoolReport> {
    RenamePoolOp {
        target: LocalPoolTarget {
            pool,
            scan,
            host_config_dir,
            run_dir,
        },
        new_name,
    }
    .apply(None)
}

// ---- Offline `pool recover` ------------------------------------------------

/// Summary of [`RecoverPoolOp`] / `recover_pool_offline`.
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
    /// Operator-authorized replica selector (`data-0`/`parity-0`,
    /// `host`/`host:0`/`config.img`, `disk:<uuid>`, UUID, or device path) that
    /// bypasses `ConfigMirror::read_agree` consensus to resolve split-brain
    /// (`Diverged`) or active-replica lag `>= 2` (`LineageDiverged`).
    pub accept_replica: Option<String>,
    /// Permit proceeding when expected `MemberState::Ok` pool members are missing.
    pub allow_missing_disks: bool,
}

fn recovery_open_options(
    target: &LocalPoolTarget<'_>,
    allow_missing_disks: bool,
) -> OpenPoolOptions {
    let mut opts = OpenPoolOptions::for_pool(target.pool);
    opts.allow_missing_disks = allow_missing_disks;
    opts.read_only = false;
    opts.allow_foreign = false;
    opts.host_config_dir = target.host_config_dir.map(Path::to_path_buf);
    opts.scan = target.scan.clone();
    opts.allow_missing_payloads = true;
    opts.allow_bind_errors = true;
    opts
}

fn plan_recover(view: &PoolView<'_>, allow_missing_disks: bool) -> Result<ActionPlan> {
    view.check_ok_members_for_recovery(allow_missing_disks)?;
    let fp = fingerprint_plan(
        Some(view.meta.array_guid.as_guid()),
        view.seqno,
        FingerprintTarget::PoolAction("pool_recover"),
    );
    Ok(ActionPlan {
        summary: format!("recover config mirror for pool '{}'", view.meta.array_name),
        config_seqno: view.seqno,
        target_fingerprint: fp,
        impacts: Vec::new(),
        required_confirmations: ConfirmFlags::default(),
    })
}

fn plan_recover_accept(snap: &RecoverySnapshot) -> ActionPlan {
    let replica_id = snap.accepted.id.to_string();
    let fp = fingerprint_plan(
        Some(snap.array_guid),
        snap.max_observed_seqno,
        FingerprintTarget::AcceptReplica {
            replica_id: &replica_id,
            payload_hash: snap.accepted_doc.payload_hash,
        },
    );
    let label_suffix = snap
        .accepted
        .label
        .as_deref()
        .map(|l| format!(" ({l})"))
        .unwrap_or_default();
    ActionPlan {
        summary: format!(
            "force-adopt config replica {replica_id}{label_suffix} (seqno {}, hash {}) \
             for pool '{}' at seqno {}",
            snap.accepted_doc.seqno,
            snap.accepted_doc.payload_hash.short_hex(),
            snap.accepted_doc.meta.array_name,
            snap.max_observed_seqno.saturating_add(1),
        ),
        config_seqno: snap.max_observed_seqno,
        target_fingerprint: fp,
        impacts: Vec::new(),
        required_confirmations: ConfirmFlags::default(),
    }
}

impl<'a> OfflineOp for RecoverPoolOp<'a> {
    type Report = RecoverPoolReport;

    fn preview(&self) -> Result<ActionPlan> {
        if let Some(ref target) = self.accept_replica {
            let opts = recovery_open_options(&self.target, self.allow_missing_disks);
            let snap = inspect_replicas_for_recovery(&opts, target)?;
            return Ok(plan_recover_accept(&snap));
        }
        let ro = self.target.inspect(false, self.allow_missing_disks)?;
        plan_recover(&PoolView::from_inspected(&ro), self.allow_missing_disks)
    }

    fn apply(&self, expected: Option<&ActionPlan>) -> Result<RecoverPoolReport> {
        if let Some(ref target) = self.accept_replica {
            let opts = recovery_open_options(&self.target, self.allow_missing_disks);
            let opened = open_replicas_for_recovery(&opts, target, |guid| {
                acquire_pool_lock_for(self.target.run_dir, guid)
            })?;
            let live_plan = plan_recover_accept(&opened.snapshot);
            verify_expected_plan(expected, &live_plan, &self.confirm_flags())?;
            let prev_seqno = opened.snapshot.max_observed_seqno;
            let array_guid = opened.snapshot.array_guid;
            let (new_seqno, replicas_synced, committed_meta) = opened.commit()?;
            return Ok(RecoverPoolReport {
                array_name: committed_meta.array_name.into_string(),
                array_guid,
                prev_seqno,
                new_seqno,
                replicas_synced,
            });
        }
        let mut locked = self.target.lock(false, self.allow_missing_disks, None)?;
        let lp = &mut locked.lp;
        let live_plan = plan_recover(&PoolView::from_offline(lp), self.allow_missing_disks)?;
        verify_expected_plan(expected, &live_plan, &self.confirm_flags())?;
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

/// OFFLINE `pool recover`: `ConfigMirror` roll-forward / replica resync repair
/// helper.
#[cfg(any(test, feature = "test-utils"))]
pub fn recover_pool_offline(
    pool: &str,
    scan: &ScanConfig,
    allow_missing_disks: bool,
    host_config_dir: Option<&Path>,
    run_dir: Option<&Path>,
) -> Result<RecoverPoolReport> {
    RecoverPoolOp {
        target: LocalPoolTarget {
            pool,
            scan,
            host_config_dir,
            run_dir,
        },
        accept_replica: None,
        allow_missing_disks,
    }
    .apply(None)
}

// ---- Offline `disk wipe` ---------------------------------------------------

/// Summary of [`WipeDisksOp`] / `wipe_devices_for_pool`.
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
    pub host_config_dir: Option<&'a Path>,
    pub run_dir: Option<&'a Path>,
}

fn resolve_wipe_owner(
    devices: &[PathBuf],
    confirm_pool: &str,
    host_dir: &Path,
    owners: &[(BTreeSet<Guid>, Option<String>)],
) -> Result<(Guid, String, bool, u64)> {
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
    let live_host = scan_host_configs(host_dir)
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
    Ok((pool_guid, pool_name, is_registered, seqno))
}

fn plan_wipe(
    devices: &[PathBuf],
    confirm_pool: &str,
    host_dir: &Path,
    inspected: &[InspectedDevice],
    owners: &[(BTreeSet<Guid>, Option<String>)],
) -> Result<(ActionPlan, Guid, String)> {
    let (pool_guid, pool_name, is_registered, seqno) =
        resolve_wipe_owner(devices, confirm_pool, host_dir, owners)?;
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
            allow_parity_invalidation: false,
            confirm_pool: Some(confirm_pool.to_string()),
        },
    };
    Ok((plan, pool_guid, pool_name))
}

impl<'a> WipeDisksOp<'a> {
    fn validate_wipe_args(&self) -> Result<PathBuf> {
        ensure!(
            !self.devices.is_empty(),
            "at least one device path is required"
        );
        ensure!(
            !self.confirm_pool.trim().is_empty(),
            "--confirm-pool <pool-or-guid> is required"
        );
        dedup_canonical_devices(self.devices)?;
        Ok(resolve_host_config_dir(self.host_config_dir))
    }
}

impl<'a> OfflineOp for WipeDisksOp<'a> {
    type Report = WipeReport;

    fn confirm_flags(&self) -> ConfirmFlags {
        ConfirmFlags {
            adopt: false,
            force: self.force,
            allow_parity_invalidation: false,
            confirm_pool: Some(self.confirm_pool.to_string()),
        }
    }

    fn preview(&self) -> Result<ActionPlan> {
        let host_dir = self.validate_wipe_args()?;
        let mut inspected = Vec::with_capacity(self.devices.len());
        let mut owners = Vec::with_capacity(self.devices.len());
        for d in self.devices {
            let backing = open_inspect_backing(d)
                .with_context(|| format!("open {} for wipe verification", d.display()))?;
            let bref = backing.as_backing_ref();
            inspected.push(inspect_backing(d, bref)?);
            owners.push(inspect_device_pool_owners(bref)?);
        }
        let (plan, _, _) = plan_wipe(
            self.devices,
            self.confirm_pool,
            &host_dir,
            &inspected,
            &owners,
        )?;
        Ok(plan)
    }

    fn apply(&self, expected: Option<&ActionPlan>) -> Result<WipeReport> {
        let host_dir = self.validate_wipe_args()?;

        // 1. Lockless RO ownership & confirm_pool verification BEFORE taking pool.lock or RW locks.
        let mut ro_owners = Vec::with_capacity(self.devices.len());
        for d in self.devices {
            let backing = open_inspect_backing(d)
                .with_context(|| format!("open {} for wipe verification", d.display()))?;
            ro_owners.push(inspect_device_pool_owners(backing.as_backing_ref())?);
        }
        let (pool_guid, _, _, _) =
            resolve_wipe_owner(self.devices, self.confirm_pool, &host_dir, &ro_owners)?;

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
            let owner = inspect_device_pool_owners(bref)?;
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

        let (live_plan, _, pool_name) = plan_wipe(
            &live_paths,
            self.confirm_pool,
            &host_dir,
            &live_inspected,
            &live_owners,
        )?;
        verify_expected_plan(expected, &live_plan, &self.confirm_flags())?;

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
    host_config_dir: Option<&Path>,
    run_dir: Option<&Path>,
) -> Result<WipeReport> {
    WipeDisksOp {
        devices,
        confirm_pool,
        force: true,
        host_config_dir,
        run_dir,
    }
    .apply(None)
}
