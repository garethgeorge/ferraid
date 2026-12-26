use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, ensure};
use ferraid_core::meta::{Guid, MemberRole, PartUuid, PayloadPartUuid};
use ferraid_datapath::disk::device::{
    BackingRef, ExclusiveBacking, ReadOnly, open_exclusive_backing, open_inspect_backing,
};
use ferraid_datapath::disk::member_format::probe_zero_touch_member;
use ferraid_datapath::disk::planner::{FingerprintTarget, PlanError, fingerprint_plan};
use ferraid_datapath::disk::preflight::{
    InspectedDevice, PlannedAction, PreflightOpts, TargetRole, assess_target_policy,
    dedup_canonical_devices, ensure_unmounted_and_unheld, inspect_backing,
};
use ferraid_proto::rpc::{ActionPlan, ConfirmFlags};

use crate::admin::op::{LocalPoolTarget, OfflineOp, PoolView, verify_expected_plan};

use super::sync_and_commit_offline_update;

// ---- Offline `rebind` (manual GPT Partition UUID recovery) -----------------

/// Summary of [`RebindDiskOp`] / [`rebind_disks_with_devices`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RebindReport {
    pub array_name: String,
    pub array_guid: Guid,
    pub seqno: u64,
    pub rebound: Vec<(String, Guid, PathBuf)>,
}

/// Offline `disk rebind` operation implementing [`OfflineOp`].
pub struct RebindDiskOp<'a> {
    pub target: LocalPoolTarget<'a>,
    pub maps: &'a [(String, PathBuf)],
    pub force: bool,
}

struct PlannedRebind {
    old_uuid: PartUuid,
    new_uuid: PartUuid,
    label: String,
    path: PathBuf,
    inspected: InspectedDevice,
    outcome: Result<PlannedAction, PlanError>,
}

fn plan_rebind(
    view: &PoolView<'_>,
    maps: &[(String, PathBuf)],
    backings: &[BackingRef<'_>],
    force: bool,
    enforce: bool,
) -> Result<(ActionPlan, Vec<PlannedRebind>)> {
    ensure!(
        !maps.is_empty(),
        "at least one --map LABEL=PATH is required"
    );

    let mut seen_guids = BTreeSet::new();
    let mut planned = Vec::with_capacity(maps.len());
    let mut impacts = Vec::new();
    let mut required = ConfirmFlags::default();

    for ((spec, new_path), &backing) in maps.iter().zip(backings) {
        let member = view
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

        let inspected = inspect_backing(new_path, backing)?;
        if enforce {
            ensure_unmounted_and_unheld(&inspected).with_context(|| {
                format!(
                    "pre-flight check failed for rebind target {}",
                    new_path.display()
                )
            })?;
        }
        let target_role = match member.role() {
            MemberRole::Data => TargetRole::DataAdd,
            MemberRole::Parity => TargetRole::Parity,
        };
        let pf_opts = PreflightOpts {
            adopt: member.role() == MemberRole::Data && !force,
            force,
        };
        let mut assessment = assess_target_policy(&inspected, target_role, pf_opts);
        // `ferraid disk rebind` has no `--keep-existing-data` CLI flag.
        if member.role() == MemberRole::Data {
            assessment.required.adopt = false;
        }
        if enforce {
            assessment
                .outcome
                .clone()
                .map_err(anyhow::Error::from)
                .with_context(|| {
                    format!(
                        "pre-flight check failed for rebind target {}",
                        new_path.display()
                    )
                })?;
        }

        let probed = probe_zero_touch_member(new_path, backing)?;
        ensure!(
            probed.usable_bytes >= member.usable_bytes,
            "rebind target {} for member '{}' is too small: {} bytes < required {} bytes",
            new_path.display(),
            member.label(),
            probed.usable_bytes,
            member.usable_bytes
        );

        impacts.extend(assessment.impacts);
        required.force |= assessment.required.force;
        planned.push(PlannedRebind {
            old_uuid: member.part_uuid.into(),
            new_uuid: probed.part_uuid.into(),
            label: member.label(),
            path: new_path.clone(),
            inspected,
            outcome: assessment.outcome,
        });
    }

    let mut preview = view.meta.clone();
    for item in &planned {
        let old_pu =
            PayloadPartUuid::from_guid(item.old_uuid.as_guid()).expect("member uuid non-zero");
        let new_pu =
            PayloadPartUuid::from_guid(item.new_uuid.as_guid()).expect("probed uuid non-zero");
        if let Some(mm) = preview.members.iter_mut().find(|x| x.part_uuid == old_pu) {
            mm.part_uuid = new_pu;
        }
    }
    preview
        .validate()
        .context("rebind produces invalid pool config")?;

    let insp_refs: Vec<&InspectedDevice> = planned.iter().map(|p| &p.inspected).collect();
    let fp = fingerprint_plan(
        Some(view.meta.array_guid.as_guid()),
        view.seqno,
        FingerprintTarget::Devices(&insp_refs),
    );
    let summary = if maps.len() == 1 {
        format!(
            "rebind disk '{}' in pool '{}' to '{}'",
            maps[0].0,
            view.meta.array_name,
            maps[0].1.display()
        )
    } else {
        format!(
            "rebind {} disk(s) in pool '{}'",
            maps.len(),
            view.meta.array_name
        )
    };
    let plan = ActionPlan {
        summary,
        config_seqno: view.seqno,
        target_fingerprint: fp,
        impacts,
        required_confirmations: required,
    };
    Ok((plan, planned))
}

impl<'a> OfflineOp for RebindDiskOp<'a> {
    type Report = RebindReport;

    fn confirm_flags(&self) -> ConfirmFlags {
        ConfirmFlags {
            force: self.force,
            ..Default::default()
        }
    }

    fn preview(&self) -> Result<ActionPlan> {
        ensure!(
            !self.maps.is_empty(),
            "at least one --map LABEL=PATH is required"
        );
        let map_paths: Vec<PathBuf> = self.maps.iter().map(|(_, p)| p.clone()).collect();
        dedup_canonical_devices(&map_paths)?;

        let ro = self.target.inspect(true)?;
        let opened = map_paths
            .iter()
            .map(|p| {
                open_inspect_backing(p)
                    .with_context(|| format!("inspect rebind target {}", p.display()))
            })
            .collect::<Result<Vec<_>>>()?;
        let backings: Vec<BackingRef<'_>> = opened.iter().map(|b| b.as_backing_ref()).collect();
        let (plan, _) = plan_rebind(
            &PoolView::from_inspected(&ro),
            self.maps,
            &backings,
            self.force,
            false,
        )?;
        Ok(plan)
    }

    fn apply(&self, expected: Option<&ActionPlan>) -> Result<RebindReport> {
        ensure!(
            !self.maps.is_empty(),
            "at least one --map LABEL=PATH is required"
        );
        let map_paths: Vec<PathBuf> = self.maps.iter().map(|(_, p)| p.clone()).collect();
        dedup_canonical_devices(&map_paths)?;

        let mut locked = self.target.lock(true, None)?;
        let lp = &mut locked.lp;
        let locks: Vec<ExclusiveBacking<ReadOnly>> = map_paths
            .iter()
            .map(|p| {
                open_exclusive_backing::<ReadOnly>(p).with_context(|| {
                    format!("pre-flight check failed for rebind target {}", p.display())
                })
            })
            .collect::<Result<Vec<_>>>()?;

        let (live_plan, planned) = {
            let backings: Vec<BackingRef<'_>> = locks.iter().map(|b| b.as_backing_ref()).collect();
            plan_rebind(
                &lp.as_view(),
                self.maps,
                &backings,
                self.force,
                expected.is_none(),
            )?
        };
        verify_expected_plan(expected, &live_plan, &self.confirm_flags())?;
        if expected.is_some() {
            for item in &planned {
                ensure_unmounted_and_unheld(&item.inspected).with_context(|| {
                    format!(
                        "pre-flight check failed for rebind target {}",
                        item.path.display()
                    )
                })?;
                if let Err(err) = &item.outcome {
                    return Err(anyhow::Error::new(err.clone()).context(format!(
                        "pre-flight check failed for rebind target {}",
                        item.path.display()
                    )));
                }
            }
        }

        let updates: Vec<(PartUuid, PartUuid, String, PathBuf)> = planned
            .into_iter()
            .map(|item| (item.old_uuid, item.new_uuid, item.label, item.path))
            .collect();
        let (seqno, _) = sync_and_commit_offline_update(
            lp,
            None,
            Vec::new(),
            "commit rebound member partition UUIDs",
            |m| {
                for (old_uuid, new_uuid, _, _) in &updates {
                    let old_pu = PayloadPartUuid::from_guid(old_uuid.as_guid())
                        .expect("member uuid non-zero");
                    let new_pu = PayloadPartUuid::from_guid(new_uuid.as_guid())
                        .expect("probed uuid non-zero");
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
    RebindDiskOp {
        target: LocalPoolTarget {
            pool,
            member_devices,
            host_config_dirs,
            run_dir,
        },
        maps,
        force,
    }
    .apply(None)
}
