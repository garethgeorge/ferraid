use std::collections::BTreeSet;
#[cfg(any(test, feature = "test-utils"))]
use std::path::Path;
use std::path::PathBuf;

use anyhow::{Context, Result, ensure};
use ferraid_core::meta::{ArrayMeta, Guid, MemberRole, PayloadPartUuid};
use ferraid_datapath::disk::device::{
    BackingRef, DeviceKey, ExclusiveBacking, ReadOnly, device_key_for, open_exclusive_backing,
    open_inspect_backing,
};
use ferraid_datapath::disk::member_format::probe_zero_touch_member;
use ferraid_datapath::disk::planner::{FingerprintTarget, PlanError, fingerprint_plan};
use ferraid_datapath::disk::preflight::{
    InspectedDevice, PlannedAction, PreflightOpts, TargetRole, assess_target_policy,
    dedup_canonical_devices, inspect_backing,
};
#[cfg(any(test, feature = "test-utils"))]
use ferraid_datapath::disk::probe::ScanConfig;
use ferraid_proto::rpc::{ActionPlan, ConfirmFlags};

use crate::admin::op::{LocalPoolTarget, OfflineOp, PoolView, verify_plan_and_outcomes};
use crate::admin::pool_create::enforce_outcomes;

use super::sync_and_commit_offline_update;

// ---- Offline `rebind` (manual GPT Partition UUID recovery) -----------------

/// Summary of [`RebindDiskOp`] / `rebind_disks`.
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
    role: MemberRole,
    slot: u8,
    new_uuid: PayloadPartUuid,
    label: String,
    path: PathBuf,
    inspected: InspectedDevice,
    outcome: Result<PlannedAction, PlanError>,
}

/// Key updates by immutable `(role, slot)` so simultaneous swaps and 2-step
/// chains never overwrite or collide on `part_uuid`.
fn apply_rebinds(
    meta: &mut ArrayMeta,
    pairs: impl Iterator<Item = (MemberRole, u8, PayloadPartUuid)>,
) {
    for (role, slot, new_uuid) in pairs {
        let mm = meta
            .members
            .iter_mut()
            .find(|x| x.role() == role && x.slot() == slot)
            .expect("pre-validated member (role, slot) present");
        mm.part_uuid = new_uuid;
    }
}

fn validate_rebind_maps(maps: &[(String, PathBuf)]) -> Result<Vec<PathBuf>> {
    ensure!(
        !maps.is_empty(),
        "at least one --map LABEL=PATH is required"
    );
    let map_paths: Vec<PathBuf> = maps.iter().map(|(_, p)| p.clone()).collect();
    dedup_canonical_devices(&map_paths)?;
    Ok(map_paths)
}

fn plan_rebind(
    view: &PoolView<'_>,
    maps: &[(String, PathBuf)],
    backings: &[BackingRef<'_>],
    force: bool,
) -> Result<(ActionPlan, Vec<PlannedRebind>)> {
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
             without on-disk config replicas (`--host-only-config` or zero-touch adopted data disks)",
            member.label()
        );
        ensure!(
            seen_guids.insert(member.part_uuid.as_guid()),
            "duplicate member '{}' ({}) in --map list",
            member.label(),
            member.part_uuid
        );

        if backing.is_partition() {
            ferraid_datapath::disk::planner::ensure_partition_leaf_allowed(
                new_path,
                &member.label(),
                view.meta.config_placement,
                view.meta.config_placement.has_disk_config(),
                view.meta.intent_placement().has_disk_intent(),
            )?;
        }

        let inspected = inspect_backing(new_path, backing)?;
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
            role: member.role(),
            slot: member.slot(),
            new_uuid: probed.part_uuid,
            label: member.label(),
            path: new_path.clone(),
            inspected,
            outcome: assessment.outcome,
        });
    }

    // Require every OTHER `MemberState::Ok` member (including all `Ok`
    // config-bearing replicas on `OnDisk` pools) to be present so rebind never
    // silently leaves on-disk config replicas lagging behind host `config.img`.
    view.require_ok_members_present_excluding(&seen_guids)?;

    let mut preview = view.meta.clone();
    apply_rebinds(
        &mut preview,
        planned.iter().map(|p| (p.role, p.slot, p.new_uuid)),
    );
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
        let map_paths = validate_rebind_maps(self.maps)?;
        let ro = self.target.inspect(true, false)?;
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
        )?;
        Ok(plan)
    }

    fn apply(&self, expected: Option<&ActionPlan>) -> Result<RebindReport> {
        enum RebindTargetLock {
            PoolLock(DeviceKey),
            Extra(ExclusiveBacking<ReadOnly>),
        }

        let map_paths = validate_rebind_maps(self.maps)?;
        let mut locked = self.target.lock(true, false, None)?;
        let lp = &mut locked.lp;
        let target_locks: Vec<RebindTargetLock> = map_paths
            .iter()
            .map(|p| {
                if let Some((key, _, _)) =
                    std::fs::metadata(p).ok().and_then(|md| device_key_for(&md))
                    && lp.locks.contains_key(&key)
                {
                    return Ok(RebindTargetLock::PoolLock(key));
                }
                let lock = open_exclusive_backing::<ReadOnly>(p).with_context(|| {
                    format!("pre-flight check failed for rebind target {}", p.display())
                })?;
                Ok(RebindTargetLock::Extra(lock))
            })
            .collect::<Result<Vec<_>>>()?;

        let (live_plan, planned) = {
            let backings: Vec<BackingRef<'_>> = target_locks
                .iter()
                .map(|t| match t {
                    RebindTargetLock::PoolLock(key) => lp.locks[key].as_backing_ref(),
                    RebindTargetLock::Extra(lock) => lock.as_backing_ref(),
                })
                .collect();
            plan_rebind(
                &PoolView::from_offline(lp),
                self.maps,
                &backings,
                self.force,
            )?
        };
        verify_plan_and_outcomes(expected, &live_plan, &self.confirm_flags(), || {
            enforce_outcomes(planned.iter().map(|item| {
                (
                    &item.inspected,
                    format!("rebind target {}", item.path.display()),
                    &item.outcome,
                )
            }))
        })?;

        let (seqno, _) = sync_and_commit_offline_update(
            lp,
            None,
            Vec::new(),
            "commit rebound member partition UUIDs",
            |m| apply_rebinds(m, planned.iter().map(|p| (p.role, p.slot, p.new_uuid))),
        )?;

        drop(target_locks);

        Ok(RebindReport {
            array_name: lp.meta.array_name.to_string(),
            array_guid: lp.meta.array_guid.as_guid(),
            seqno,
            rebound: planned
                .into_iter()
                .map(|item| (item.label, item.new_uuid.as_guid(), item.path))
                .collect(),
        })
    }
}

/// Explicitly rebind member GPT `part_uuid`s (`--map LABEL=PATH`) on stopped
/// members without Partition 2 config metadata (`has_config == false`).
#[cfg(any(test, feature = "test-utils"))]
pub fn rebind_disks(
    pool: &str,
    scan: &ScanConfig,
    maps: &[(String, PathBuf)],
    host_config_dir: Option<&Path>,
    force: bool,
    run_dir: Option<&Path>,
) -> Result<RebindReport> {
    RebindDiskOp {
        target: LocalPoolTarget {
            pool,
            scan,
            host_config_dir,
            run_dir,
        },
        maps,
        force,
    }
    .apply(None)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ferraid_core::meta::{
        ARRAY_META_FORMAT_VERSION, ConfigPlacement, MemberMeta, MemberState, PoolGuid, PoolName,
    };
    use ferraid_core::parity::{DataSlot, ParityKind};

    #[test]
    fn rebind_uuid_swap_and_chain_update_by_immutable_slot() {
        let u0 = PayloadPartUuid::from_guid(Guid([0xA0; 16])).unwrap();
        let u1 = PayloadPartUuid::from_guid(Guid([0xB1; 16])).unwrap();
        let u2 = PayloadPartUuid::from_guid(Guid([0xD3; 16])).unwrap();
        let up = PayloadPartUuid::from_guid(Guid([0xC2; 16])).unwrap();
        let mut meta = ArrayMeta {
            format_version: ARRAY_META_FORMAT_VERSION,
            config_placement: ConfigPlacement::Host,
            array_guid: PoolGuid::try_from(Guid([0x77; 16])).unwrap(),
            array_name: PoolName::new("swaptest").unwrap(),
            region_size: 65536,
            io_align: 4096,
            members: vec![
                MemberMeta::new_data(
                    u0,
                    DataSlot::new(0).unwrap(),
                    MemberState::Ok,
                    1 << 20,
                    None,
                ),
                MemberMeta::new_data(
                    u1,
                    DataSlot::new(1).unwrap(),
                    MemberState::Ok,
                    1 << 20,
                    None,
                ),
                MemberMeta::new_parity(up, ParityKind::P, MemberState::Ok, 1 << 20, 0, None, None),
            ],
        };

        apply_rebinds(
            &mut meta,
            [(MemberRole::Data, 0, u1), (MemberRole::Data, 1, u0)].into_iter(),
        );
        assert_eq!(meta.members[0].part_uuid, u1);
        assert_eq!(meta.members[1].part_uuid, u0);
        assert_eq!(meta.members[2].part_uuid, up);
        meta.validate().unwrap();

        apply_rebinds(
            &mut meta,
            [(MemberRole::Data, 0, u2), (MemberRole::Data, 1, u1)].into_iter(),
        );
        assert_eq!(meta.members[0].part_uuid, u2);
        assert_eq!(meta.members[1].part_uuid, u1);
        meta.validate().unwrap();
    }
}
