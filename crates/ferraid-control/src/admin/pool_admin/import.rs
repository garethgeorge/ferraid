use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail, ensure};
use ferraid_core::config_store::{ConfigMirror, ReplicaId};
use ferraid_core::file_dev::FileDev;
use ferraid_core::intent::IntentLog;
use ferraid_core::meta::{
    ArrayMeta, ConfigPlacement, Guid, MemberRole, MemberState, MetaPartUuid, PoolGuid, PoolName,
};
use ferraid_datapath::disk::assemble::{
    AssembleError, find_missing_active_members_in_selected, phase1_lockless_consensus,
};
use ferraid_datapath::disk::device::{
    DeviceKey, ReadWrite, open_exclusive_backing, open_inspect_backing,
};
use ferraid_datapath::disk::host_config::{
    effective_intent_dir, find_host_pool_name_collision, host_config_path_for_pool,
    pool_intent_path, resolve_host_config_dir,
};
use ferraid_datapath::disk::member_format::intent_params_with_epoch;
use ferraid_datapath::disk::planner::{FingerprintTarget, PlanError, fingerprint_plan};
use ferraid_datapath::disk::preflight::{InspectedDevice, inspect_backing};
use ferraid_datapath::disk::probe::{ProbedConfigSlice, ScanConfig};
use ferraid_datapath::disk::select::{
    PoolLocality, SelectPoolOptions, classify_pool_locality, select_pool,
};
use ferraid_proto::rpc::{ActionPlan, ConfirmFlags, PlanImpact};

use crate::admin::op::{OfflineOp, verify_expected_plan};
use crate::admin::pool_create::HostFileStaging;

use super::acquire_pool_lock_for;

// ---- Offline `import` ------------------------------------------------------

/// Summary of [`ImportPoolOp`] / `import_pool`, for the CLI to print.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ImportReport {
    pub array_name: String,
    pub array_guid: Guid,
    pub config_placement: ConfigPlacement,
    pub seqno: u64,
    pub assumed_clean: bool,
    pub epochs_bumped: usize,
    pub was_foreign: bool,
    pub config_path: PathBuf,
}

/// Offline `pool import` operation implementing [`OfflineOp`].
pub struct ImportPoolOp<'a> {
    pub pool: &'a str,
    pub scan: &'a ScanConfig,
    pub allow_missing_disks: bool,
    pub assume_clean: bool,
    pub rename: Option<&'a str>,
    pub force: bool,
    pub host_config_dir: Option<&'a Path>,
    pub run_dir: Option<&'a Path>,
}

struct ImportSelection {
    array_guid: Guid,
    pool_guid: PoolGuid,
    active_reps: Vec<ProbedConfigSlice>,
    meta: ArrayMeta,
    seqno: u64,
    host_dir: PathBuf,
    rename_target: Option<PoolName>,
}

fn check_import_name_collision(
    host_dir: &Path,
    effective_name: &PoolName,
    pool_guid: PoolGuid,
    renamed: bool,
) -> Result<()> {
    if let Some(existing_guid) =
        find_host_pool_name_collision(host_dir, effective_name, Some(pool_guid))
    {
        if renamed {
            bail!(
                "cannot import pool as '{effective_name}': a local pool named '{effective_name}' \
                 already exists (guid {existing_guid})"
            );
        } else {
            bail!(
                "cannot import pool '{effective_name}' ({pool_guid}): a local pool named \
                 '{effective_name}' already exists (guid {existing_guid}); pass --rename <NEW_NAME> \
                 to import under a different name"
            );
        }
    }
    Ok(())
}

fn validate_import_target(
    pool: &str,
    array_guid: Guid,
    locality: PoolLocality,
    host_dir: &Path,
    allow_corrupt_overwrite: bool,
) -> Result<PathBuf> {
    match locality {
        PoolLocality::Local => {
            bail!(
                "pool '{pool}' ({array_guid}) is already local in {}; nothing to import",
                host_dir.display()
            );
        }
        PoolLocality::LocalCorrupt if !allow_corrupt_overwrite => {
            return Err(PlanError::MissingConfirmation(format!(
                "pool '{pool}' ({array_guid}) has a corrupt or empty local config.img in {}; \
                 inspect with `ferraid inspect-config` or re-run `ferraid pool import --force {pool}` \
                 to overwrite it from verified on-disk Partition 2 replicas",
                host_dir.display()
            ))
            .into());
        }
        PoolLocality::LocalCorrupt | PoolLocality::Foreign => {}
    }
    Ok(host_config_path_for_pool(Some(host_dir), array_guid))
}

fn select_import_pool(op: &ImportPoolOp<'_>) -> Result<ImportSelection> {
    let pool = op.pool.trim();
    ensure!(!pool.is_empty(), "pool name or GUID prefix is required");
    let rename_target = match op.rename {
        Some(new_name) => Some(PoolName::new(new_name).context("invalid --rename pool name")?),
        None => None,
    };
    let host_dir = resolve_host_config_dir(op.host_config_dir);
    let selected = select_pool(
        pool,
        &SelectPoolOptions {
            host_config_dir: Some(host_dir.clone()),
            include_host_configs: false,
            scan: op.scan.clone(),
        },
    )?;
    let pool_guid =
        PoolGuid::try_from(selected.array_guid).context("pool GUID must be non-zero")?;
    ensure!(
        !selected.disk_config_slices.is_empty(),
        "no on-disk Partition 2 config replicas found for pool '{pool}'"
    );
    // Match `assemble/resolve.rs` Phase 2 ordering: reach lockless consensus
    // first, then inspect/lock ONLY active `Ok` config replicas (skipping
    // missing PARTUUIDs, `Failed` members, and stale/ejected slices).
    let (meta, seqno) = phase1_lockless_consensus(
        selected.array_guid,
        &selected.disk_config_slices,
        None,
        op.allow_missing_disks,
    )?;
    if !op.allow_missing_disks {
        let missing = find_missing_active_members_in_selected(&selected, &meta, op.scan, true);
        if !missing.is_empty() {
            return Err(AssembleError::MissingMembers {
                pool: meta.array_name.to_string(),
                pool_guid: meta.array_guid.as_guid(),
                missing,
                overridable: true,
            }
            .into());
        }
    }
    let active_meta_uuids: BTreeSet<MetaPartUuid> = meta
        .members
        .iter()
        .filter(|m| m.state == MemberState::Ok)
        .filter_map(|m| m.meta_part_uuid)
        .collect();
    let mut active_reps: Vec<ProbedConfigSlice> = selected
        .disk_config_slices
        .into_iter()
        .filter(|rep| {
            rep.part_uuid
                .is_some_and(|mu| active_meta_uuids.contains(&mu))
        })
        .collect();
    active_reps.sort_by_key(|r| r.key);
    ensure!(
        !active_reps.is_empty(),
        "no active on-disk Partition 2 config replicas found for pool '{pool}'"
    );
    Ok(ImportSelection {
        array_guid: selected.array_guid,
        pool_guid,
        active_reps,
        meta,
        seqno,
        host_dir,
        rename_target,
    })
}

fn plan_import(
    op: &ImportPoolOp<'_>,
    sel: &ImportSelection,
    meta: &ArrayMeta,
    seqno: u64,
    locality: PoolLocality,
    replica_inspected: &[InspectedDevice],
) -> Result<(ActionPlan, u64)> {
    validate_import_target(
        op.pool.trim(),
        sel.array_guid,
        locality,
        &sel.host_dir,
        true,
    )?;
    let effective_name = sel.rename_target.as_ref().unwrap_or(&meta.array_name);
    check_import_name_collision(
        &sel.host_dir,
        effective_name,
        sel.pool_guid,
        sel.rename_target.is_some(),
    )?;
    let layout = meta.to_layout().context("imported layout invalid")?;
    let data_usables = meta.members_of(MemberRole::Data).map(|m| m.usable_bytes);
    let parity_cover = layout.required_parity_len_aligned(data_usables, u64::from(meta.io_align));

    let insp_refs: Vec<&InspectedDevice> = replica_inspected.iter().collect();
    let fp = fingerprint_plan(
        Some(sel.array_guid),
        seqno,
        FingerprintTarget::Devices(&insp_refs),
    );
    let mut impacts = Vec::new();
    if !op.assume_clean && parity_cover > 0 {
        impacts.push(PlanImpact::FullParityResync {
            bytes: parity_cover,
        });
    }
    let summary = match &sel.rename_target {
        Some(new_name) => format!("import pool '{}' as '{new_name}'", meta.array_name),
        None => format!("import foreign pool '{}'", meta.array_name),
    };
    let plan = ActionPlan {
        summary,
        config_seqno: seqno,
        target_fingerprint: fp,
        impacts,
        required_confirmations: ConfirmFlags {
            force: locality == PoolLocality::LocalCorrupt,
            ..Default::default()
        },
    };
    Ok((plan, parity_cover))
}

fn inspect_active_replicas(active_reps: &[ProbedConfigSlice]) -> Result<Vec<InspectedDevice>> {
    let mut seen = BTreeSet::new();
    let mut inspected = Vec::new();
    for rep in active_reps {
        if seen.insert(rep.key) {
            let backing = open_inspect_backing(&rep.path)
                .with_context(|| format!("inspect {}", rep.path.display()))?;
            inspected.push(inspect_backing(&rep.path, backing.as_backing_ref())?);
        }
    }
    Ok(inspected)
}

impl<'a> OfflineOp for ImportPoolOp<'a> {
    type Report = ImportReport;

    fn confirm_flags(&self) -> ConfirmFlags {
        ConfirmFlags {
            force: self.force,
            ..Default::default()
        }
    }

    fn preview(&self) -> Result<ActionPlan> {
        let sel = select_import_pool(self)?;
        let locality = classify_pool_locality(sel.array_guid, Some(&sel.host_dir));

        // Inspect each unique active replica backing locklessly so preview
        // hashes the exact same backing device set as apply().
        let inspected = inspect_active_replicas(&sel.active_reps)?;
        let (plan, _) = plan_import(self, &sel, &sel.meta, sel.seqno, locality, &inspected)?;
        Ok(plan)
    }

    fn apply(&self, expected: Option<&ActionPlan>) -> Result<ImportReport> {
        let pool = self.pool.trim();
        let sel = select_import_pool(self)?;
        let array_guid = sel.array_guid;
        let _pool_lock = acquire_pool_lock_for(self.run_dir, array_guid)?;

        let locality = classify_pool_locality(array_guid, Some(&sel.host_dir));
        // When `LocalCorrupt && !self.force` with a previewed plan, check the
        // lockless snapshot first so `StalePlan` takes precedence over
        // `MissingConfirmation` without locking RW or staging host files.
        if locality == PoolLocality::LocalCorrupt
            && !self.force
            && let Some(prev) = expected
        {
            let ro_inspected = inspect_active_replicas(&sel.active_reps)?;
            let (ro_plan, _) =
                plan_import(self, &sel, &sel.meta, sel.seqno, locality, &ro_inspected)?;
            verify_expected_plan(Some(prev), &ro_plan, &self.confirm_flags())?;
        }
        // Never touch disk locks or stage/overwrite corrupt host config.img without `--force`.
        let cfg_path =
            validate_import_target(pool, array_guid, locality, &sel.host_dir, self.force)?;
        let was_foreign = locality == PoolLocality::Foreign;
        let intent_dir = effective_intent_dir(None, Some(&sel.host_dir));

        // Reject colliding local pool names before touching any disk locks or host files.
        let pre_effective_name = sel.rename_target.as_ref().unwrap_or(&sel.meta.array_name);
        check_import_name_collision(
            &sel.host_dir,
            pre_effective_name,
            sel.pool_guid,
            sel.rename_target.is_some(),
        )?;

        // RAII staging guard declared BEFORE open fds (`locked_devs` /
        // `replica_inputs` / `mirror` / `preopened_intents`) so any error before
        // `try_update` succeeds closes handles first and rolls back newly created
        // host files/dirs.
        let mut staging = HostFileStaging::new();

        // Global lock order: PoolLockGuard -> ExclusiveBacking(RW) on active replicas sorted by DeviceKey -> host file.
        let mut locked_devs: BTreeMap<DeviceKey, FileDev> = BTreeMap::new();
        let mut replica_inspected: Vec<InspectedDevice> = Vec::new();
        let mut replica_inputs: Vec<(FileDev, ReplicaId)> = Vec::new();
        for rep in &sel.active_reps {
            let meta_pu = rep
                .part_uuid
                .expect("filtered to Some in select_import_pool");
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
                replica_inspected.push(inspect_backing(&rep.path, backing.as_backing_ref())?);
                let d = backing.into_file_dev()?;
                locked_devs.insert(rep.key, d.clone());
                d
            };
            let slice = fdev
                .slice(rep.slice_off, rep.slice_len)
                .with_context(|| format!("metadata slice on {}", rep.path.display()))?;
            replica_inputs.push((slice, ReplicaId::Disk(meta_pu)));
        }

        // Verify disk consensus and preview plan BEFORE staging or scrubbing host
        // `config.img`, so an aborted or stale-plan import never destroys forensic
        // state on a pre-existing `LocalCorrupt` host file.
        let disk_mirror = smol::block_on(ConfigMirror::read_agree(
            replica_inputs.clone(),
            Some(&sel.pool_guid),
        ))
        .with_context(|| format!("assemble config for import of '{pool}'"))?;

        let agreed = disk_mirror.current();
        let (live_plan, parity_cover) = plan_import(
            self,
            &sel,
            &agreed,
            disk_mirror.seqno(),
            locality,
            &replica_inspected,
        )?;
        verify_expected_plan(expected, &live_plan, &self.confirm_flags())?;

        if !self.assume_clean {
            agreed
                .clone()
                .bump_all_parity_epochs()
                .context("commit imported pool config")?;
        }

        // Pre-stage and lock `assume_clean` host intent files BEFORE touching host
        // `config.img` or committing so an unwritable intent dir leaves the pool untouched.
        let mut preopened_intents: Vec<(ferraid_core::intent::IntentParams, FileDev)> = Vec::new();
        if self.assume_clean {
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

        let active_meta_uuids: BTreeSet<MetaPartUuid> = agreed
            .members
            .iter()
            .filter(|m| m.state == MemberState::Ok)
            .filter_map(|m| m.meta_part_uuid)
            .collect();
        replica_inputs.retain(|(_, id)| match id {
            ReplicaId::Disk(meta_uuid) => active_meta_uuids.contains(meta_uuid),
            ReplicaId::Host(_) => true,
        });

        let hdev = staging.stage_config_img(&cfg_path)?;
        if locality == PoolLocality::LocalCorrupt {
            let zero_page =
                ferraid_core::blockdev::AlignedBuf::new(ferraid_core::format::sealed::PAGE_SIZE);
            smol::block_on(
                ferraid_datapath::disk::member_format::zero_config_ab_headers(&hdev, &zero_page),
            )
            .with_context(|| format!("scrub corrupt host config {}", cfg_path.display()))?;
        }
        replica_inputs.push((hdev, ReplicaId::Host(0)));

        let mut mirror = smol::block_on(ConfigMirror::read_agree(
            replica_inputs,
            Some(&sel.pool_guid),
        ))
        .with_context(|| format!("assemble config for import of '{pool}'"))?;

        // Populate both A/B slots of the newly staged or scrubbed host `config.img`
        // replica before advancing `seqno` via `try_update`.
        smol::block_on(mirror.roll_forward()).context("sync imported config replicas")?;

        let (seqno, epochs_bumped) = smol::block_on(mirror.try_update(|m| {
            if let Some(ref new_name) = sel.rename_target {
                m.array_name = new_name.clone();
            }
            if !self.assume_clean {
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
            assumed_clean: self.assume_clean,
            epochs_bumped,
            was_foreign,
            config_path: cfg_path,
        })
    }
}

/// Import a foreign pool onto this host from discovered Partition 2 replicas
/// (data and/or parity alike).
#[cfg(any(test, feature = "test-utils"))]
pub fn import_pool(
    pool: &str,
    scan: &ScanConfig,
    allow_missing_disks: bool,
    assume_clean: bool,
    host_config_dir: Option<&Path>,
    run_dir: Option<&Path>,
) -> Result<ImportReport> {
    ImportPoolOp {
        pool,
        scan,
        allow_missing_disks,
        assume_clean,
        rename: None,
        force: false,
        host_config_dir,
        run_dir,
    }
    .apply(None)
}
