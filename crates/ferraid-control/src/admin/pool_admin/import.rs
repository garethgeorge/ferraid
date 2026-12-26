use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail, ensure};
use ferraid_core::config_store::{ConfigMirror, ReplicaId};
use ferraid_core::file_dev::FileDev;
use ferraid_core::intent::IntentLog;
use ferraid_core::meta::{
    ArrayMeta, ConfigPlacement, Guid, MemberRole, MemberState, MetaPartUuid, PoolGuid,
};
use ferraid_datapath::disk::assemble::phase1_lockless_consensus;
use ferraid_datapath::disk::device::{
    DeviceKey, ReadWrite, open_exclusive_backing, open_inspect_backing,
};
use ferraid_datapath::disk::host_config::{
    effective_intent_dir, host_config_paths_for_pool, pool_intent_path, resolve_host_config_dirs,
};
use ferraid_datapath::disk::member_format::intent_params_with_epoch;
use ferraid_datapath::disk::planner::{FingerprintTarget, fingerprint_plan};
use ferraid_datapath::disk::preflight::{InspectedDevice, inspect_backing};
use ferraid_datapath::disk::probe::ProbeOptions;
use ferraid_datapath::disk::select::{
    PoolLocality, SelectPoolOptions, classify_pool_locality, select_pool,
};
use ferraid_proto::rpc::{ActionPlan, ConfirmFlags, PlanImpact};

use crate::admin::op::{OfflineOp, verify_expected_plan};
use crate::admin::pool_create::HostFileStaging;

use super::acquire_pool_lock_for;

// ---- Offline `import` ------------------------------------------------------

/// Summary of [`ImportPoolOp`] / [`import_pool`], for the CLI to print.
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

/// Offline `pool import` operation implementing [`OfflineOp`].
pub struct ImportPoolOp<'a> {
    pub pool: &'a str,
    pub devices: &'a [PathBuf],
    pub scan_dir: Option<&'a Path>,
    pub assume_clean: bool,
    pub host_config_dirs: &'a [PathBuf],
    pub run_dir: Option<&'a Path>,
}

fn plan_import(
    op: &ImportPoolOp<'_>,
    array_guid: Guid,
    meta: &ArrayMeta,
    seqno: u64,
    locality: PoolLocality,
    host_dirs: &[PathBuf],
    replica_inspected: &[InspectedDevice],
) -> Result<(ActionPlan, u64)> {
    let pool = op.pool.trim();
    ensure!(
        locality != PoolLocality::Local,
        "pool '{pool}' ({array_guid}) is already local in [{}]; nothing to import",
        host_dirs
            .iter()
            .map(|d| d.display().to_string())
            .collect::<Vec<_>>()
            .join(", ")
    );
    let cfg_paths = host_config_paths_for_pool(host_dirs, array_guid);
    let expected_host_replicas =
        u16::try_from(cfg_paths.len()).context("too many host config directories for u16")?;
    if expected_host_replicas > ferraid_core::meta::MAX_HOST_CONFIG_REPLICAS {
        bail!(
            "too many host config directories ({expected_host_replicas} > {})",
            ferraid_core::meta::MAX_HOST_CONFIG_REPLICAS
        );
    }

    let layout = meta.to_layout().context("imported layout invalid")?;
    let data_usables = meta.members_of(MemberRole::Data).map(|m| m.usable_bytes);
    let parity_cover = layout.required_parity_len_aligned(data_usables, u64::from(meta.io_align));

    let insp_refs: Vec<&InspectedDevice> = replica_inspected.iter().collect();
    let fp = fingerprint_plan(
        Some(array_guid),
        seqno,
        FingerprintTarget::Devices(&insp_refs),
    );
    let mut impacts = Vec::new();
    if !op.assume_clean && parity_cover > 0 {
        impacts.push(PlanImpact::FullParityResync {
            bytes: parity_cover,
        });
    }
    let plan = ActionPlan {
        summary: format!("import foreign pool '{}'", meta.array_name),
        config_seqno: seqno,
        target_fingerprint: fp,
        impacts,
        required_confirmations: ConfirmFlags::default(),
    };
    Ok((plan, parity_cover))
}

impl<'a> OfflineOp for ImportPoolOp<'a> {
    type Report = ImportReport;

    fn preview(&self) -> Result<ActionPlan> {
        let pool = self.pool.trim();
        ensure!(!pool.is_empty(), "pool name or GUID prefix is required");
        let host_dirs = resolve_host_config_dirs(self.host_config_dirs);
        let selected = select_pool(
            pool,
            self.devices,
            &SelectPoolOptions {
                host_config_dirs: host_dirs.clone(),
                include_host_configs: false,
                reject_other_disk_pools: false,
                probe: ProbeOptions {
                    skip_unreadable: self.devices.is_empty(),
                    scan_dir: self.scan_dir.map(Path::to_path_buf),
                    auto_scan_when_empty: true,
                },
            },
        )?;
        ensure!(
            !selected.disk_config_slices.is_empty(),
            "no on-disk Partition 2 config replicas found for pool '{pool}'"
        );
        let (meta, seqno) = phase1_lockless_consensus(
            selected.array_guid,
            &selected.best_page,
            &selected.disk_config_slices,
            &[],
            true,
        )?;
        let locality = classify_pool_locality(selected.array_guid, &host_dirs);

        // Inspect each unique replica backing locklessly so preview hashes the
        // exact same backing device set as apply().
        let mut seen = BTreeSet::new();
        let mut inspected = Vec::new();
        for rep in &selected.disk_config_slices {
            if seen.insert(rep.key) {
                let backing = open_inspect_backing(&rep.path)
                    .with_context(|| format!("inspect {}", rep.path.display()))?;
                inspected.push(inspect_backing(&rep.path, backing.as_backing_ref())?);
            }
        }
        let (plan, _) = plan_import(
            self,
            selected.array_guid,
            &meta,
            seqno,
            locality,
            &host_dirs,
            &inspected,
        )?;
        Ok(plan)
    }

    fn apply(&self, expected: Option<&ActionPlan>) -> Result<ImportReport> {
        let pool = self.pool.trim();
        ensure!(!pool.is_empty(), "pool name or GUID prefix is required");

        let host_dirs = resolve_host_config_dirs(self.host_config_dirs);
        let selected = select_pool(
            pool,
            self.devices,
            &SelectPoolOptions {
                host_config_dirs: host_dirs.clone(),
                include_host_configs: false,
                reject_other_disk_pools: false,
                probe: ProbeOptions {
                    skip_unreadable: self.devices.is_empty(),
                    scan_dir: self.scan_dir.map(Path::to_path_buf),
                    auto_scan_when_empty: true,
                },
            },
        )?;
        let array_guid = selected.array_guid;
        let mut reps = selected.disk_config_slices;
        ensure!(
            !reps.is_empty(),
            "no on-disk Partition 2 config replicas found for pool '{pool}'"
        );

        let _pool_lock = acquire_pool_lock_for(self.run_dir, array_guid)?;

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
        reps.sort_by_key(|r| r.key);
        let mut locked_devs: BTreeMap<DeviceKey, FileDev> = BTreeMap::new();
        let mut replica_inspected: Vec<InspectedDevice> = Vec::new();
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
        let (live_plan, parity_cover) = plan_import(
            self,
            array_guid,
            &agreed,
            mirror.seqno(),
            locality,
            &host_dirs,
            &replica_inspected,
        )?;
        verify_expected_plan(expected, &live_plan, &self.confirm_flags())?;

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

        let (seqno, epochs_bumped) = smol::block_on(mirror.try_update(|m| {
            m.expected_host_replicas = expected_host_replicas;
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
            config_paths: cfg_paths,
        })
    }
}

/// Import a foreign pool onto this host from any surviving Partition 2
/// replicas (data and/or parity alike).
#[cfg(any(test, feature = "test-utils"))]
pub fn import_pool(
    pool: &str,
    devices: &[PathBuf],
    scan_dir: Option<&Path>,
    assume_clean: bool,
    host_config_dirs: &[PathBuf],
    run_dir: Option<&Path>,
) -> Result<ImportReport> {
    ImportPoolOp {
        pool,
        devices,
        scan_dir,
        assume_clean,
        host_config_dirs,
        run_dir,
    }
    .apply(None)
}
