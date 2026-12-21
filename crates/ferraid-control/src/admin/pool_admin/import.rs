use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail, ensure};
use ferraid_core::config_store::{ConfigMirror, ReplicaId};
use ferraid_core::file_dev::FileDev;
use ferraid_core::intent::IntentLog;
use ferraid_core::meta::{ConfigPlacement, Guid, MemberRole, MemberState, MetaPartUuid, PoolGuid};

use crate::admin::pool_create::HostFileStaging;
use ferraid_datapath::disk::device::{DeviceKey, ReadWrite, open_exclusive_backing};
use ferraid_datapath::disk::host_config::{
    effective_intent_dir, host_config_paths_for_pool, pool_intent_path, resolve_host_config_dirs,
};
use ferraid_datapath::disk::member_format::intent_params_with_epoch;
use ferraid_datapath::disk::planner::PlanCas;
use ferraid_datapath::disk::probe::ProbeOptions;
use ferraid_datapath::disk::select::{
    PoolLocality, SelectPoolOptions, classify_pool_locality, select_pool,
};

use super::acquire_pool_lock_for;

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
