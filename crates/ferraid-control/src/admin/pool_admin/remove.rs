use std::collections::BTreeSet;
use std::path::PathBuf;

use anyhow::{Context, Result, bail, ensure};
use ferraid_core::layout::ArrayLayout;
use ferraid_core::meta::{ConfigPlacement, MemberMeta, MemberRole, MemberState, PartUuid};
use ferraid_datapath::disk::checkpoints::{checkpoints_path, remove_checkpoint_for_member};
use ferraid_datapath::disk::device::{AnyExclusiveBacking, DeviceKey, ExclusiveBacking, ReadWrite};
use ferraid_datapath::disk::host_config::pool_intent_path;
use ferraid_datapath::disk::member_format::{WipeScope, wipe_member_slices_locked};
use ferraid_datapath::disk::planner::{FingerprintTarget, fingerprint_plan};
#[cfg(any(test, feature = "test-utils"))]
use ferraid_datapath::disk::probe::ScanConfig;
use ferraid_proto::rpc::{ActionPlan, ConfirmFlags, PlanImpact};

use crate::admin::op::{LocalPoolTarget, OfflineOp, PoolView, verify_expected_plan};

use super::{
    disk_wipe_targets, mark_all_parity_dirty, shrink_parity_intent_clean,
    sync_and_commit_offline_update,
};

// ---- Offline `remove` ------------------------------------------------------

/// Options controlling [`RemoveDiskOp`] and `remove_disk_with_options`.
#[derive(Debug, Clone, Default)]
pub struct RemoveOptions {
    pub host_config_dir: Option<PathBuf>,
    pub intent_log_dir: Option<PathBuf>,
    pub run_dir: Option<PathBuf>,
}

/// What [`RemoveDiskOp`] / `remove_disk_with_options` did, for the CLI to
/// print.
pub struct RemoveReport {
    /// The removed member (as it stood in the config).
    pub removed: MemberMeta,
    /// True when the removal invalidated surviving parity and marked remaining
    /// parity logs dirty (the next start performs a full resync). False when
    /// removing a parity member (P/Q/R equations are independent).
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

/// Offline `disk remove` operation implementing [`OfflineOp`].
pub struct RemoveDiskOp<'a> {
    pub target: LocalPoolTarget<'a>,
    pub spec: &'a str,
    pub wipe: bool,
    pub opts: &'a RemoveOptions,
}

fn plan_remove(
    view: &PoolView<'_>,
    spec: &str,
    wipe: bool,
) -> Result<(ActionPlan, MemberMeta, u64)> {
    let target = view
        .meta
        .resolve_member_spec(spec)
        .map_err(|e| anyhow::anyhow!(e))?;
    if wipe && !view.present.contains(target.part_uuid.as_guid()) {
        bail!(
            "cannot --wipe-metadata: member {} ({}) is not attached/present",
            target.label(),
            target.part_uuid
        );
    }
    if target.role() == MemberRole::Data && target.state == MemberState::Ok {
        bail!(
            "member {} is an ok data member: removing it would orphan its data and \
             change the array geometry; only parity, failed, or clearing members may be \
             removed (fail it first if you accept losing its contents)",
            target.label()
        );
    }
    let data_after = view
        .meta
        .members_of(MemberRole::Data)
        .filter(|m| m.part_uuid != target.part_uuid)
        .count();
    let non_clearing_data_after = view
        .meta
        .members_of(MemberRole::Data)
        .filter(|m| m.part_uuid != target.part_uuid && m.state != MemberState::Clearing)
        .count();
    let parity_after = view
        .meta
        .members_of(MemberRole::Parity)
        .filter(|m| m.part_uuid != target.part_uuid)
        .count();
    ensure!(data_after >= 1, "cannot remove the last data member");
    ensure!(
        non_clearing_data_after >= 1,
        "cannot remove the last non-clearing data member"
    );
    ensure!(parity_after >= 1, "cannot remove the last parity member");

    view.require_ok_members_present(Some(target.part_uuid.as_guid()))?;

    let data_usables: Vec<u64> = view
        .meta
        .members_of(MemberRole::Data)
        .filter(|m| m.part_uuid != target.part_uuid)
        .map(|m| m.usable_bytes)
        .collect();
    let layout = ArrayLayout::new(
        view.meta.region_size,
        data_after as u32,
        parity_after as u32,
    )
    .context("invalid geometry after remove")?;
    let parity_cover =
        layout.required_parity_len_aligned(data_usables, u64::from(view.meta.io_align));

    let fp = fingerprint_plan(
        Some(view.meta.array_guid.as_guid()),
        view.seqno,
        FingerprintTarget::Member {
            action: "disk_remove",
            member_guid: target.part_uuid.as_guid(),
        },
    );
    let mut impacts = Vec::new();
    if wipe {
        impacts.push(PlanImpact::DestroysData {
            device: target.label(),
            detail: "ferraid metadata on removed disk will be wiped".into(),
        });
    }
    if target.role() != MemberRole::Parity
        && target.state != MemberState::Clearing
        && parity_cover > 0
    {
        impacts.push(PlanImpact::FullParityResync {
            bytes: parity_cover,
        });
    }
    let plan = ActionPlan {
        summary: format!(
            "remove disk '{}' from pool '{}'",
            target.label(),
            view.meta.array_name
        ),
        config_seqno: view.seqno,
        target_fingerprint: fp,
        impacts,
        required_confirmations: ConfirmFlags::default(),
    };
    Ok((plan, target, parity_cover))
}

impl<'a> OfflineOp for RemoveDiskOp<'a> {
    type Report = RemoveReport;

    fn preview(&self) -> Result<ActionPlan> {
        let ro = self.target.inspect(false, false)?;
        let (plan, _, _) = plan_remove(&PoolView::from_inspected(&ro), self.spec, self.wipe)?;
        Ok(plan)
    }

    fn apply(&self, expected: Option<&ActionPlan>) -> Result<RemoveReport> {
        remove_disk_with_wiper(self, expected, wipe_member_slices_locked)
    }
}

/// OFFLINE `remove` with optional in-lock metadata wipe (`--wipe-metadata`).
#[cfg(any(test, feature = "test-utils"))]
pub fn remove_disk_with_wipe(
    pool: &str,
    scan: &ScanConfig,
    spec: &str,
    wipe: bool,
    opts: &RemoveOptions,
) -> Result<RemoveReport> {
    RemoveDiskOp {
        target: LocalPoolTarget {
            pool,
            scan,
            host_config_dir: opts.host_config_dir.as_deref(),
            run_dir: opts.run_dir.as_deref(),
        },
        spec,
        wipe,
        opts,
    }
    .apply(None)
}

/// OFFLINE `remove`: drop a parity member or a failed member from `pool`'s
/// config.
#[cfg(any(test, feature = "test-utils"))]
pub fn remove_disk_with_options(
    pool: &str,
    scan: &ScanConfig,
    spec: &str,
    opts: &RemoveOptions,
) -> Result<RemoveReport> {
    remove_disk_with_wipe(pool, scan, spec, false, opts)
}

#[cfg(test)]
pub(super) fn remove_disk_inner_with_wiper(
    pool: &str,
    scan: &ScanConfig,
    spec: &str,
    wipe: bool,
    opts: &RemoveOptions,
    wiper: impl Fn(&ExclusiveBacking<ReadWrite>, &WipeScope) -> Result<bool>,
) -> Result<RemoveReport> {
    remove_disk_with_wiper(
        &RemoveDiskOp {
            target: LocalPoolTarget {
                pool,
                scan,
                host_config_dir: opts.host_config_dir.as_deref(),
                run_dir: opts.run_dir.as_deref(),
            },
            spec,
            wipe,
            opts,
        },
        None,
        wiper,
    )
}

fn remove_disk_with_wiper(
    op: &RemoveDiskOp<'_>,
    expected: Option<&ActionPlan>,
    wiper: impl Fn(&ExclusiveBacking<ReadWrite>, &WipeScope) -> Result<bool>,
) -> Result<RemoveReport> {
    let mut locked = op.target.lock(false, false, op.wipe.then_some(op.spec))?;
    let lp = &mut locked.lp;
    let (live_plan, target, parity_cover) =
        plan_remove(&PoolView::from_offline(lp), op.spec, op.wipe)?;
    verify_expected_plan(expected, &live_plan, &op.confirm_flags())?;

    #[derive(Default)]
    struct RemoveWipePlan {
        targets: Vec<(DeviceKey, PathBuf)>,
        target_payload_key: Option<DeviceKey>,
        keep_part_uuids: BTreeSet<PartUuid>,
        remaining_keys: BTreeSet<DeviceKey>,
    }

    let wipe_plan = if op.wipe {
        let d = lp
            .disks
            .get(&target.part_uuid.as_guid())
            .expect("presence verified in plan_remove");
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
                lp.locks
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

    let old_parity_cover = lp.meta.parity_cover();
    let is_clearing_data =
        target.role() == MemberRole::Data && target.state == MemberState::Clearing;
    let parity_marked = if target.role() == MemberRole::Parity {
        0
    } else if is_clearing_data {
        // Removing a `Clearing` data disk changes zero parity bytes (implicit 0).
        // Cleanly shrink surviving `Ok` parity intent logs if `parity_cover` shrank.
        if parity_cover < old_parity_cover {
            shrink_parity_intent_clean(
                lp,
                old_parity_cover,
                parity_cover,
                op.opts.intent_log_dir.as_deref(),
            )?;
        }
        0
    } else {
        mark_all_parity_dirty(
            lp,
            parity_cover,
            Some(target.part_uuid.as_guid()),
            op.opts.intent_log_dir.as_deref(),
        )?
    };
    let parity_resync = parity_marked > 0;

    let target_uuid = target.part_uuid;
    let pool_guid = lp.meta.array_guid.as_guid();
    let pool_guid_typed = lp.meta.array_guid;
    let pool_id = lp.meta.array_guid.to_hex();
    let config_placement = lp.meta.config_placement;
    let invalidates_parity = target.role() == MemberRole::Data && !is_clearing_data;
    if invalidates_parity {
        lp.meta
            .clone()
            .bump_syncing_parity_epochs()
            .context("bump syncing parity epochs before data removal")?;
    }
    let (seqno, _) = sync_and_commit_offline_update(
        lp,
        Some(target.part_uuid),
        Vec::new(),
        "commit config update",
        |m| {
            m.members.retain(|mm| mm.part_uuid != target_uuid);
            if invalidates_parity {
                // Removing a non-clearing data disk changes parity equations;
                // fence any surviving `Syncing` parity checkpoint so it restarts from 0.
                m.bump_syncing_parity_epochs()
                    .expect("pre-checked syncing parity epoch bump");
            }
        },
    )?;

    // Run local checkpoints.state / host intent cleanup unconditionally after
    // commit so a post-commit wipe error never skips cleanup or loses
    // `RemoveReport`.
    let intent_dir = op
        .opts
        .intent_log_dir
        .clone()
        .unwrap_or_else(|| lp.intent_log_dir.clone());
    let cpath = checkpoints_path(&intent_dir, &pool_id);
    if let Err(e) = remove_checkpoint_for_member(&cpath, pool_guid_typed, target.part_uuid) {
        log::warn!(
            "could not update checkpoints state {}: {e}",
            cpath.display()
        );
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
            .locks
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
