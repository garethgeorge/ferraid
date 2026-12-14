//! Offline / Ring-3 pool and disk verbs: `pool create`, `pool import`,
//! `pool rename` (online or offline), `pool recover`, `disk add`, `disk remove`,
//! `disk rename` (online or offline), `disk wipe`, `disk rebind`, and
//! `nonraid import|verify|convert`.
//!
//! Every mutating verb routes through the shared [`ferraid_engine::storage::planner`]
//! `ActionPlan -> Execute` guard (`--dry-run`, interactive TTY confirmation,
//! `--yes`, required `--adopt`/`--force`/`--confirm-pool`, anti-TOCTOU
//! fingerprint check, and `PoolLockGuard` exclusivity).

use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Result, bail};
use ferraid_core::meta::{Guid, MemberRole, MetadataMode};
use ferraid_proto::rpc::{
    ConfirmFlags, ConflictReason, NonraidImportSpec, PlanAction, PoolCreateSpec,
};

use crate::cli::{PlanConfirmArgs, confirm_action_plan, guid_short, locate_pool_devices, role_str};
use crate::cli_control;
use crate::render::metadata_mode_str;
use ferraid_engine::control::pool_service::{
    CliExitError, EXIT_OK, discover_local_pools, match_pool_in_list,
};
use ferraid_engine::storage::host_config::{host_pools_dir, scan_host_configs};
use ferraid_engine::storage::planner::{
    DerivedPlan, PlanCache, PlanValidationError, derive_offline_plan, fingerprint_paths,
};
use ferraid_engine::storage::pool_lock::{
    PoolLockGuard, PoolLockedError, pool_lock_path, resolve_run_dir,
};
use ferraid_engine::storage::{pool_admin, pool_create};

/// Refuse an offline Ring-3 mutation with exit code `3` when a worker already
/// serves `pool`.
fn refuse_if_running(pool: &str, run_dir: &Path) -> Result<()> {
    if let Some(sock) = pool_admin::pool_daemon_running_in(pool, run_dir, &[]) {
        return Err(CliExitError::conflict(
            format!(
                "pool '{pool}' is being served by a running worker ({}); stop it with `ferraid down {pool}` first",
                sock.display()
            ),
            Some(ConflictReason::PoolLocked { holder_pid: None }),
        )
        .into());
    }
    Ok(())
}

/// Shared `PlanCache` insertion, confirmation prompt / `--dry-run`, and
/// anti-TOCTOU fingerprint verification right before executing an offline
/// Ring-3 mutation. Returns `Ok(true)` if execution should proceed, `Ok(false)`
/// on `--dry-run` or declined confirmation.
fn confirm_and_validate_offline_plan(
    action: PlanAction,
    derived: DerivedPlan,
    config_seqno: u64,
    pool_guid: Option<Guid>,
    confirm: &ConfirmFlags,
    args: PlanConfirmArgs,
) -> Result<bool> {
    let mut cache = PlanCache::new();
    let plan = cache.insert(action, derived, config_seqno, Instant::now());

    if !confirm_action_plan(&plan, Some(config_seqno), confirm, args)? {
        return Ok(false);
    }

    let target_paths = cache
        .peek(&plan.plan_token)
        .map(|p| p.target_paths.clone())
        .unwrap_or_default();
    let (_probed, current_fp) = fingerprint_paths(&target_paths, config_seqno, pool_guid);
    match cache.validate_and_take(&plan.plan_token, &current_fp, confirm, Instant::now()) {
        Ok(_) => Ok(true),
        Err(PlanValidationError::Conflict(reason)) => {
            Err(CliExitError::conflict(format!("conflict: {reason:?}"), Some(reason)).into())
        }
        Err(e) => bail!("{e}"),
    }
}

/// Run Phase 1 (`derive_offline_plan` + `confirm_action_plan`) and verify the
/// anti-TOCTOU fingerprint right before executing an offline Ring-3 mutation.
/// Returns `Ok(true)` if execution should proceed, `Ok(false)` on `--dry-run`
/// or declined confirmation.
fn plan_and_confirm_offline(
    action: PlanAction,
    config_seqno: u64,
    pool_guid: Option<Guid>,
    parity_cover_hint: u64,
    confirm: &ConfirmFlags,
    args: PlanConfirmArgs,
) -> Result<bool> {
    let derived = derive_offline_plan(&action, config_seqno, pool_guid, parity_cover_hint)
        .map_err(|e| anyhow::anyhow!("{e}"))?;
    confirm_and_validate_offline_plan(action, derived, config_seqno, pool_guid, confirm, args)
}

/// Derive a SHA-256-fingerprinted [`DerivedPlan`] for offline `pool rename`
/// (routed through [`PlanCache`] so `--dry-run` and execution carry real
/// SHA-256 `target_fingerprint` + `plan_token`).
fn derive_offline_pool_rename_plan(
    pool: &str,
    new_name: &str,
    devices: &[PathBuf],
    config_seqno: u64,
    pool_guid: Option<Guid>,
) -> Result<DerivedPlan> {
    ferraid_engine::storage::pool_lock::validate_safe_name(new_name)?;
    let target_paths = devices.to_vec();
    let (_probed, target_fingerprint) = fingerprint_paths(&target_paths, config_seqno, pool_guid);
    Ok(DerivedPlan {
        summary: format!("rename stopped pool '{pool}' -> '{new_name}'"),
        target_paths,
        target_fingerprint,
        impacts: Vec::new(),
        required_confirmations: ConfirmFlags::default(),
    })
}

/// Derive a SHA-256-fingerprinted [`DerivedPlan`] for offline `disk rename`
/// (routed through [`PlanCache`] so `--dry-run` and execution carry real
/// SHA-256 `target_fingerprint` + `plan_token`).
fn derive_offline_disk_rename_plan(
    pool: &str,
    disk: &str,
    new_name: &str,
    devices: &[PathBuf],
    config_seqno: u64,
    pool_guid: Option<Guid>,
) -> Result<DerivedPlan> {
    ferraid_engine::storage::pool_lock::validate_safe_name(new_name)?;
    let target_paths = devices.to_vec();
    let (_probed, target_fingerprint) = fingerprint_paths(&target_paths, config_seqno, pool_guid);
    Ok(DerivedPlan {
        summary: format!("rename disk '{disk}' -> '{new_name}' in stopped pool '{pool}'"),
        target_paths,
        target_fingerprint,
        impacts: Vec::new(),
        required_confirmations: ConfirmFlags::default(),
    })
}

fn acquire_pool_lock_if_known(
    run_dir: &Path,
    pool_guid: Option<Guid>,
) -> Result<Option<PoolLockGuard>> {
    let Some(guid) = pool_guid else {
        return Ok(None);
    };
    let lock_path = pool_lock_path(run_dir, guid);
    PoolLockGuard::acquire(Some(&lock_path), &[])
        .map(Some)
        .map_err(|e| {
            if let Some(locked) = e.downcast_ref::<PoolLockedError>() {
                CliExitError::conflict(
                    locked.to_string(),
                    Some(ConflictReason::PoolLocked {
                        holder_pid: locked.holder_pid,
                    }),
                )
                .into()
            } else {
                e
            }
        })
}

fn lookup_host_pool_hint(pool: &str, host_config_dir: Option<&Path>) -> (Option<Guid>, u64, u64) {
    let host_base = host_pools_dir(host_config_dir);
    let q_lower = pool.to_ascii_lowercase();
    let is_prefix = pool.len() >= 4 && pool.bytes().all(|b| b.is_ascii_hexdigit());
    for (_p, env) in scan_host_configs(&host_base) {
        let hex = env.meta.array_guid.to_hex();
        if env.meta.array_name == pool || hex == q_lower || (is_prefix && hex.starts_with(&q_lower))
        {
            let pcover = env
                .meta
                .members
                .iter()
                .filter(|m| m.role == MemberRole::Data)
                .map(|m| m.effective_usable())
                .max()
                .unwrap_or(0);
            return (Some(env.meta.array_guid), env.seqno, pcover);
        }
    }
    (None, 0, 0)
}

fn locate_offline_members(
    pool: &str,
    devices: &[PathBuf],
    scan_dir: Option<PathBuf>,
    host_config_dir: Option<&Path>,
) -> Result<Vec<PathBuf>> {
    if !devices.is_empty() {
        return Ok(devices.to_vec());
    }
    let host_base = host_pools_dir(host_config_dir);
    let q_lower = pool.to_ascii_lowercase();
    let is_prefix = pool.len() >= 4 && pool.bytes().all(|b| b.is_ascii_hexdigit());
    let host_match = scan_host_configs(&host_base).into_iter().find(|(_, env)| {
        let hex = env.meta.array_guid.to_hex();
        env.meta.array_name == pool || hex == q_lower || (is_prefix && hex.starts_with(&q_lower))
    });
    if let Some((_, ref env)) = host_match
        && env.meta.metadata_mode == MetadataMode::OffArray
    {
        return Ok(Vec::new());
    }
    match locate_pool_devices(pool, devices, scan_dir) {
        Ok(paths) => Ok(paths),
        Err(_) if host_match.is_some() => Ok(Vec::new()),
        Err(e) => Err(e),
    }
}

// ---- `ferraid pool create` -------------------------------------------------

#[allow(clippy::too_many_arguments)]
pub fn cmd_pool_create(
    pool: &str,
    data: &[PathBuf],
    parity: &[PathBuf],
    granule_size: u64,
    region_size: u64,
    opts: &pool_create::CreateOptions,
    plan_args: PlanConfirmArgs,
) -> Result<u8> {
    let spec = PoolCreateSpec {
        pool: pool.to_string(),
        data: data.iter().map(|p| p.display().to_string()).collect(),
        parity: parity.iter().map(|p| p.display().to_string()).collect(),
        metadata_mode: opts.metadata_mode,
        meta_dir: opts.meta_dir.as_ref().map(|p| p.display().to_string()),
        config_backups: opts
            .config_mirrors
            .iter()
            .map(|p| p.display().to_string())
            .collect(),
        raw: opts.data_init == pool_create::DataInitMode::Raw,
        granule_size: Some(granule_size),
        region_size: Some(region_size),
    };
    let confirm = ConfirmFlags {
        adopt: opts.data_init == pool_create::DataInitMode::Adopt,
        force: opts.force,
        confirm_pool: None,
    };

    if !plan_and_confirm_offline(
        PlanAction::PoolCreate(spec),
        0,
        None,
        0,
        &confirm,
        plan_args,
    )? {
        return Ok(EXIT_OK);
    }

    let report =
        pool_create::format_pool_with_options(pool, data, parity, granule_size, region_size, opts)?;
    if plan_args.json {
        println!(
            "{}",
            serde_json::to_string_pretty(&serde_json::json!({
                "status": "ok",
                "pool": pool,
                "array_guid": report.array_guid.to_hex(),
                "metadata_mode": metadata_mode_str(report.metadata_mode),
                "parity_cover": report.parity_cover,
                "regions_to_sync": report.regions_to_sync,
                "warning": report.config_redundancy_warning,
            }))?
        );
        return Ok(EXIT_OK);
    }
    println!("pool '{pool}' created:");
    println!("  array guid: {}", report.array_guid);
    println!("  mode:       {}", metadata_mode_str(report.metadata_mode));
    for d in &report.disks {
        let role = role_str(d.role);
        let meta_desc = if d.meta_bytes == 0 {
            "0 bytes ferraid metadata (zero-touch)".to_string()
        } else {
            format!("{} reserved for metadata", d.meta_bytes)
        };
        println!(
            "  {role} disk {} ({}): {} usable bytes, {meta_desc}\n    guid {}",
            d.name,
            d.path.display(),
            d.usable_bytes,
            d.guid
        );
    }
    println!("  parity cover: {} bytes", report.parity_cover);
    println!(
        "  {} region(s) marked for initial parity sync (runs on first `ferraid up`)",
        report.regions_to_sync
    );
    if let Some(ref warn) = report.config_redundancy_warning {
        println!("WARNING: {warn}");
    }
    Ok(EXIT_OK)
}

// ---- `ferraid pool import` -------------------------------------------------

#[allow(clippy::too_many_arguments)]
pub fn cmd_pool_import(
    pool: &str,
    devices: &[PathBuf],
    scan_dir: Option<PathBuf>,
    assume_clean: bool,
    host_config_dir: Option<&Path>,
    config_mirrors: &[PathBuf],
    run_dir: Option<&Path>,
    plan_args: PlanConfirmArgs,
) -> Result<u8> {
    let run_dir = resolve_run_dir(run_dir);
    refuse_if_running(pool, &run_dir)?;

    if !plan_and_confirm_offline(
        PlanAction::PoolImport {
            pool_or_guid: pool.to_string(),
            assume_clean,
        },
        0,
        None,
        0,
        &ConfirmFlags::default(),
        plan_args,
    )? {
        return Ok(EXIT_OK);
    }

    let effective_devices: Vec<PathBuf> = if !devices.is_empty() {
        devices.to_vec()
    } else if let Some(dir) = scan_dir {
        let mut found = Vec::new();
        for entry in std::fs::read_dir(&dir)? {
            let Ok(entry) = entry else { continue };
            found.push(entry.path());
        }
        found.sort();
        found
    } else {
        Vec::new()
    };

    let rep = pool_admin::import_pool(
        pool,
        &effective_devices,
        assume_clean,
        host_config_dir,
        config_mirrors,
    )?;
    if plan_args.json {
        println!(
            "{}",
            serde_json::to_string_pretty(&serde_json::json!({
                "status": "ok",
                "pool": rep.array_name,
                "array_guid": rep.array_guid.to_hex(),
                "config_seqno": rep.seqno,
                "was_foreign": rep.was_foreign,
                "assumed_clean": rep.assumed_clean,
                "epochs_bumped": rep.epochs_bumped,
            }))?
        );
        return Ok(EXIT_OK);
    }
    println!(
        "pool '{}' imported (guid {}, mode {}, config seqno {}):",
        rep.array_name,
        guid_short(&rep.array_guid.to_hex()),
        metadata_mode_str(rep.metadata_mode),
        rep.seqno
    );
    println!("  local config: {}", rep.config_path.display());
    println!(
        "  locality:     {}",
        if rep.was_foreign {
            "foreign -> local"
        } else {
            "already local (re-imported)"
        }
    );
    if rep.assumed_clean {
        println!(
            "  parity epoch: preserved (--assume-clean); run `ferraid scrub {}` after \
             starting to verify parity consistency",
            rep.array_name
        );
    } else {
        println!(
            "  parity epoch: bumped on {} parity member(s) (first `ferraid up` will run a full \
             parity resync to fence any stale parity)",
            rep.epochs_bumped
        );
    }
    Ok(EXIT_OK)
}

// ---- `ferraid pool rename` (online or offline) -----------------------------

#[allow(clippy::too_many_arguments)]
pub fn cmd_pool_rename(
    pool: &str,
    new_name: &str,
    devices: &[PathBuf],
    scan_dir: Option<PathBuf>,
    run_dir: Option<&Path>,
    host_config_dir: Option<&Path>,
    plan_args: PlanConfirmArgs,
) -> Result<u8> {
    let run_dir = resolve_run_dir(run_dir);
    let locals = discover_local_pools(&run_dir, host_config_dir);
    if let Ok(target) = match_pool_in_list(&locals, Some(pool), false)
        && target.is_live
    {
        let ran = cli_control::execute_online_plan(
            &target.pool_sock,
            PlanAction::PoolRename {
                new_name: new_name.to_string(),
            },
            ConfirmFlags::default(),
            plan_args,
        )?;
        if ran {
            if plan_args.json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&serde_json::json!({
                        "status": "ok",
                        "mode": "online",
                        "old_name": target.pool_name,
                        "new_name": new_name,
                        "array_guid": target.pool_guid.to_hex(),
                    }))?
                );
            } else {
                println!(
                    "pool '{}' renamed to '{new_name}' (online)",
                    target.pool_name
                );
            }
        }
        return Ok(EXIT_OK);
    }

    // Offline path: verify not running, derive SHA-256-fingerprinted plan
    // through PlanCache, acquire pool.lock, and commit offline.
    refuse_if_running(pool, &run_dir)?;
    let (guid, seqno, _) = lookup_host_pool_hint(pool, host_config_dir);
    let derived = derive_offline_pool_rename_plan(pool, new_name, devices, seqno, guid)?;
    if !confirm_and_validate_offline_plan(
        PlanAction::PoolRename {
            new_name: new_name.to_string(),
        },
        derived,
        seqno,
        guid,
        &ConfirmFlags::default(),
        plan_args,
    )? {
        return Ok(EXIT_OK);
    }
    let _lock = acquire_pool_lock_if_known(&run_dir, guid)?;
    let members = locate_offline_members(pool, devices, scan_dir, host_config_dir)?;
    let rep = pool_admin::rename_pool_offline(pool, new_name, &members, host_config_dir)?;
    if plan_args.json {
        println!(
            "{}",
            serde_json::to_string_pretty(&serde_json::json!({
                "status": "ok",
                "mode": "offline",
                "old_name": rep.old_name,
                "new_name": rep.new_name,
                "array_guid": rep.array_guid.to_hex(),
                "config_seqno": rep.seqno,
            }))?
        );
        return Ok(EXIT_OK);
    }
    println!(
        "pool '{}' renamed to '{}' (guid {}, config seqno {})",
        rep.old_name,
        rep.new_name,
        guid_short(&rep.array_guid.to_hex()),
        rep.seqno
    );
    Ok(EXIT_OK)
}

// ---- `ferraid pool recover` ------------------------------------------------

pub fn cmd_pool_recover(
    pool: &str,
    devices: &[PathBuf],
    scan_dir: Option<PathBuf>,
    run_dir: Option<&Path>,
    host_config_dir: Option<&Path>,
    plan_args: PlanConfirmArgs,
) -> Result<u8> {
    let run_dir = resolve_run_dir(run_dir);
    refuse_if_running(pool, &run_dir)?;
    let (guid, seqno, pcover) = lookup_host_pool_hint(pool, host_config_dir);

    if !plan_and_confirm_offline(
        PlanAction::PoolRecover {
            pool: pool.to_string(),
        },
        seqno,
        guid,
        pcover,
        &ConfirmFlags::default(),
        plan_args,
    )? {
        return Ok(EXIT_OK);
    }

    let _lock = acquire_pool_lock_if_known(&run_dir, guid)?;
    let members = locate_offline_members(pool, devices, scan_dir, host_config_dir)?;
    let rep = pool_admin::recover_pool_offline(pool, &members, host_config_dir)?;
    if plan_args.json {
        println!(
            "{}",
            serde_json::to_string_pretty(&serde_json::json!({
                "status": "ok",
                "pool": rep.array_name,
                "array_guid": rep.array_guid.to_hex(),
                "prev_seqno": rep.prev_seqno,
                "config_seqno": rep.new_seqno,
                "replicas_synced": rep.replicas_synced,
            }))?
        );
        return Ok(EXIT_OK);
    }
    println!(
        "pool '{}' config mirror recovered ({} -> seqno {}, {} replica(s) synced)",
        rep.array_name, rep.prev_seqno, rep.new_seqno, rep.replicas_synced
    );
    Ok(EXIT_OK)
}

// ---- `ferraid disk add` ----------------------------------------------------

#[allow(clippy::too_many_arguments)]
pub fn cmd_disk_add(
    pool: &str,
    data: &[PathBuf],
    devices: &[PathBuf],
    scan_dir: Option<PathBuf>,
    zeroed: bool,
    slot: Option<u32>,
    run_dir: Option<&Path>,
    opts: &pool_admin::AddOptions,
    plan_args: PlanConfirmArgs,
) -> Result<u8> {
    let run_dir = resolve_run_dir(run_dir);
    refuse_if_running(pool, &run_dir)?;
    if zeroed && slot.is_none() {
        bail!("--zeroed requires --slot <K> on sparse nonraid-compat pools");
    }
    if slot.is_some() && !zeroed {
        bail!("--slot requires --zeroed on sparse nonraid-compat pools");
    }
    let zeroed_slot = if zeroed { slot } else { None };
    let (guid, seqno, pcover) = lookup_host_pool_hint(pool, opts.host_config_dir.as_deref());
    let confirm = ConfirmFlags {
        adopt: opts.data_init == pool_create::DataInitMode::Adopt,
        force: opts.force,
        confirm_pool: None,
    };

    if !plan_and_confirm_offline(
        PlanAction::DiskAdd {
            pool: pool.to_string(),
            devices: data.iter().map(|p| p.display().to_string()).collect(),
            zeroed_slot,
        },
        seqno,
        guid,
        pcover,
        &confirm,
        plan_args,
    )? {
        return Ok(EXIT_OK);
    }

    if zeroed_slot.is_some() {
        bail!("nonraid-compat --zeroed --slot sparse slot insertion pending Doc 3");
    }

    let _lock = acquire_pool_lock_if_known(&run_dir, guid)?;
    let members = locate_offline_members(pool, devices, scan_dir, opts.host_config_dir.as_deref())?;
    let report = pool_admin::add_data_disks_with_options(pool, &members, data, opts)?;
    if plan_args.json {
        let added: Vec<_> = report
            .added
            .iter()
            .map(|(name, mguid, path)| {
                serde_json::json!({
                    "name": name,
                    "guid": mguid.to_hex(),
                    "path": path.display().to_string(),
                })
            })
            .collect();
        println!(
            "{}",
            serde_json::to_string_pretty(&serde_json::json!({
                "status": "ok",
                "pool": pool,
                "config_seqno": report.seqno,
                "added": added,
                "parity_marked": report.parity_marked,
                "regions_to_sync": report.regions_to_sync,
            }))?
        );
        return Ok(EXIT_OK);
    }
    println!("pool '{pool}' grown (config seqno {}):", report.seqno);
    for (name, mguid, path) in &report.added {
        println!(
            "  added data disk {} ({}): guid {}",
            name,
            path.display(),
            mguid
        );
    }
    println!(
        "  {} parity disk(s) marked ALL-DIRTY ({} regions each)",
        report.parity_marked, report.regions_to_sync
    );
    println!(
        "NOTE: adding a data disk changes the array geometry, so ALL existing parity is \
         now invalid. The next `ferraid up` runs a FULL parity resync before serving IO."
    );
    Ok(EXIT_OK)
}

// ---- `ferraid disk remove` -------------------------------------------------

#[allow(clippy::too_many_arguments)]
pub fn cmd_disk_remove(
    pool: &str,
    disk: &str,
    devices: &[PathBuf],
    scan_dir: Option<PathBuf>,
    wipe: bool,
    force: bool,
    run_dir: Option<&Path>,
    opts: &pool_admin::RemoveOptions,
    plan_args: PlanConfirmArgs,
) -> Result<u8> {
    let run_dir = resolve_run_dir(run_dir);
    refuse_if_running(pool, &run_dir)?;
    let (guid, seqno, pcover) = lookup_host_pool_hint(pool, opts.host_config_dir.as_deref());
    let confirm = ConfirmFlags {
        force,
        ..Default::default()
    };

    if !plan_and_confirm_offline(
        PlanAction::DiskRemove {
            pool: pool.to_string(),
            disk: disk.to_string(),
            wipe,
        },
        seqno,
        guid,
        pcover,
        &confirm,
        plan_args,
    )? {
        return Ok(EXIT_OK);
    }

    let _lock = acquire_pool_lock_if_known(&run_dir, guid)?;
    let members = locate_offline_members(pool, devices, scan_dir, opts.host_config_dir.as_deref())?;
    let report = pool_admin::remove_disk_with_wipe(pool, &members, disk, wipe, opts)?;
    if plan_args.json {
        println!(
            "{}",
            serde_json::to_string_pretty(&serde_json::json!({
                "status": "ok",
                "pool": pool,
                "config_seqno": report.seqno,
                "removed": {
                    "name": report.removed.name,
                    "guid": report.removed.guid.to_hex(),
                    "role": role_str(report.removed.role),
                },
                "wiped": wipe,
                "parity_resync": report.parity_resync,
            }))?
        );
        return Ok(EXIT_OK);
    }
    println!(
        "pool '{pool}': removed {} member {} (guid {}, config seqno {})",
        role_str(report.removed.role),
        report.removed.name,
        guid_short(&report.removed.guid.to_hex()),
        report.seqno
    );
    if wipe {
        println!("  ferraid metadata on removed member wiped");
    } else if report.removed.role == MemberRole::Parity
        && report.metadata_mode != MetadataMode::OffArray
    {
        println!(
            "NOTE: the removed disk still carries a stale ferraid anchor. Run `ferraid disk wipe` \
             before reusing it elsewhere."
        );
    }
    if report.parity_resync {
        println!(
            "NOTE: removing a member changes the array geometry; the next `ferraid up` runs a \
             FULL parity resync before serving IO."
        );
    }
    Ok(EXIT_OK)
}

// ---- `ferraid disk rename` (online or offline) -----------------------------

#[allow(clippy::too_many_arguments)]
pub fn cmd_disk_rename(
    pool: &str,
    disk: &str,
    new_name: &str,
    devices: &[PathBuf],
    scan_dir: Option<PathBuf>,
    run_dir: Option<&Path>,
    host_config_dir: Option<&Path>,
    plan_args: PlanConfirmArgs,
) -> Result<u8> {
    let run_dir = resolve_run_dir(run_dir);
    let locals = discover_local_pools(&run_dir, host_config_dir);
    if let Ok(target) = match_pool_in_list(&locals, Some(pool), false)
        && target.is_live
    {
        let ran = cli_control::execute_online_plan(
            &target.pool_sock,
            PlanAction::DiskRename {
                disk: disk.to_string(),
                new_name: new_name.to_string(),
            },
            ConfirmFlags::default(),
            plan_args,
        )?;
        if ran {
            if plan_args.json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&serde_json::json!({
                        "status": "ok",
                        "mode": "online",
                        "pool": target.pool_name,
                        "array_guid": target.pool_guid.to_hex(),
                        "old_name": disk,
                        "new_name": new_name,
                    }))?
                );
            } else {
                println!(
                    "disk '{disk}' renamed to '{new_name}' in pool '{}' (online)",
                    target.pool_name
                );
            }
        }
        return Ok(EXIT_OK);
    }

    refuse_if_running(pool, &run_dir)?;
    let (guid, seqno, _) = lookup_host_pool_hint(pool, host_config_dir);
    let derived = derive_offline_disk_rename_plan(pool, disk, new_name, devices, seqno, guid)?;
    if !confirm_and_validate_offline_plan(
        PlanAction::DiskRename {
            disk: disk.to_string(),
            new_name: new_name.to_string(),
        },
        derived,
        seqno,
        guid,
        &ConfirmFlags::default(),
        plan_args,
    )? {
        return Ok(EXIT_OK);
    }
    let _lock = acquire_pool_lock_if_known(&run_dir, guid)?;
    let members = locate_offline_members(pool, devices, scan_dir, host_config_dir)?;
    let rep = pool_admin::rename_disk_offline(pool, disk, new_name, &members, host_config_dir)?;
    if plan_args.json {
        println!(
            "{}",
            serde_json::to_string_pretty(&serde_json::json!({
                "status": "ok",
                "mode": "offline",
                "pool": rep.array_name,
                "array_guid": rep.array_guid.to_hex(),
                "member_guid": rep.member_guid.to_hex(),
                "old_name": rep.old_name,
                "new_name": rep.new_name,
                "config_seqno": rep.seqno,
            }))?
        );
        return Ok(EXIT_OK);
    }
    println!(
        "pool '{}': renamed disk '{}' -> '{}' (guid {}, config seqno {})",
        rep.array_name,
        rep.old_name,
        rep.new_name,
        guid_short(&rep.member_guid.to_hex()),
        rep.seqno
    );
    Ok(EXIT_OK)
}

// ---- `ferraid disk wipe` ---------------------------------------------------

pub fn cmd_disk_wipe(
    devices: &[PathBuf],
    confirm_pool: &str,
    force: bool,
    run_dir: Option<&Path>,
    host_config_dir: Option<&Path>,
    plan_args: PlanConfirmArgs,
) -> Result<u8> {
    let run_dir = resolve_run_dir(run_dir);
    refuse_if_running(confirm_pool, &run_dir)?;
    let (guid, seqno, _) = lookup_host_pool_hint(confirm_pool, host_config_dir);
    // Match `derive_offline_plan`'s required confirmation token: if the pool is
    // registered locally, `confirm_pool` satisfies it via either name or GUID
    // without `--force`; for unregistered/foreign pools (`guid == None`),
    // `derive_offline_plan` requires explicit `--force`.
    let confirm = ConfirmFlags {
        adopt: false,
        force,
        confirm_pool: guid
            .map(|g| g.to_hex())
            .or_else(|| Some(confirm_pool.to_string())),
    };

    if !plan_and_confirm_offline(
        PlanAction::DiskWipe {
            devices: devices.iter().map(|p| p.display().to_string()).collect(),
        },
        seqno,
        guid,
        0,
        &confirm,
        plan_args,
    )? {
        return Ok(EXIT_OK);
    }

    let rep =
        pool_admin::wipe_devices_for_pool(devices, confirm_pool, host_config_dir, Some(&run_dir))?;
    if plan_args.json {
        println!(
            "{}",
            serde_json::to_string_pretty(&serde_json::json!({
                "status": "ok",
                "pool": rep.pool_name,
                "array_guid": rep.pool_guid.to_hex(),
                "wiped_devices": rep
                    .wiped_devices
                    .iter()
                    .map(|p| p.display().to_string())
                    .collect::<Vec<_>>(),
            }))?
        );
        return Ok(EXIT_OK);
    }
    println!(
        "wiped ferraid metadata for pool '{}' (guid {}) from {} device(s):",
        rep.pool_name,
        guid_short(&rep.pool_guid.to_hex()),
        rep.wiped_devices.len()
    );
    for p in &rep.wiped_devices {
        println!("  {}", p.display());
    }
    Ok(EXIT_OK)
}

// ---- `ferraid disk rebind` -------------------------------------------------

#[allow(clippy::too_many_arguments)]
pub fn cmd_disk_rebind(
    pool: &str,
    disk: &str,
    dev: &Path,
    member_devices: &[PathBuf],
    force: bool,
    run_dir: Option<&Path>,
    host_config_dir: Option<&Path>,
    plan_args: PlanConfirmArgs,
) -> Result<u8> {
    let run_dir = resolve_run_dir(run_dir);
    refuse_if_running(pool, &run_dir)?;
    let (guid, seqno, _) = lookup_host_pool_hint(pool, host_config_dir);
    let confirm = ConfirmFlags {
        force,
        ..Default::default()
    };

    if !plan_and_confirm_offline(
        PlanAction::DiskRebind {
            pool: pool.to_string(),
            disk: disk.to_string(),
            dev: dev.display().to_string(),
        },
        seqno,
        guid,
        0,
        &confirm,
        plan_args,
    )? {
        return Ok(EXIT_OK);
    }

    let _lock = acquire_pool_lock_if_known(&run_dir, guid)?;
    let maps = vec![(disk.to_string(), dev.to_path_buf())];
    let rep =
        pool_admin::rebind_disks_with_devices(pool, member_devices, &maps, host_config_dir, force)?;
    if plan_args.json {
        let rebound: Vec<_> = rep
            .rebound
            .iter()
            .map(|(name, mguid, path)| {
                serde_json::json!({
                    "name": name,
                    "guid": mguid.to_hex(),
                    "path": path.display().to_string(),
                })
            })
            .collect();
        println!(
            "{}",
            serde_json::to_string_pretty(&serde_json::json!({
                "status": "ok",
                "pool": rep.array_name,
                "array_guid": rep.array_guid.to_hex(),
                "config_seqno": rep.seqno,
                "rebound": rebound,
            }))?
        );
        return Ok(EXIT_OK);
    }
    println!(
        "pool '{}' rebound {} member(s) (guid {}, config seqno {}):",
        rep.array_name,
        rep.rebound.len(),
        guid_short(&rep.array_guid.to_hex()),
        rep.seqno
    );
    for (name, mguid, path) in &rep.rebound {
        println!(
            "  {name} (guid {}) -> {}",
            guid_short(&mguid.to_hex()),
            path.display()
        );
    }
    Ok(EXIT_OK)
}

// ---- `ferraid nonraid {import, verify, convert}` ---------------------------

pub fn cmd_nonraid_import(spec: NonraidImportSpec, plan_args: PlanConfirmArgs) -> Result<u8> {
    if spec.super_path.is_none() && !spec.from_nmdctl && spec.slots.is_empty() {
        bail!("nonraid import requires one of --super <PATH>, --from-nmdctl, or --slot K=DEV");
    }
    if !plan_and_confirm_offline(
        PlanAction::NonraidImport(spec),
        0,
        None,
        0,
        &ConfirmFlags::default(),
        plan_args,
    )? {
        return Ok(EXIT_OK);
    }
    bail!("nonraid-compat runtime implementation pending Doc 3")
}

pub fn cmd_nonraid_verify(
    pool: &str,
    _sample: Option<u64>,
    no_wait: bool,
    run_dir: Option<&Path>,
    host_config_dir: Option<&Path>,
) -> Result<u8> {
    let run_dir = resolve_run_dir(run_dir);
    let locals = discover_local_pools(&run_dir, host_config_dir);
    if let Ok(target) = match_pool_in_list(&locals, Some(pool), false)
        && target.is_live
    {
        return cli_control::cmd_scrub(Some(pool), true, no_wait, Some(&run_dir), host_config_dir);
    }
    bail!(
        "nonraid-compat runtime implementation pending Doc 3 \
         (for live pools, start read-only and run `ferraid scrub {pool} --verify-only`)"
    )
}

pub fn cmd_nonraid_convert(
    pool: &str,
    to_native: bool,
    force: bool,
    run_dir: Option<&Path>,
    host_config_dir: Option<&Path>,
    plan_args: PlanConfirmArgs,
) -> Result<u8> {
    anyhow::ensure!(
        to_native,
        "nonraid convert requires explicit `--to-native` flag"
    );
    let run_dir = resolve_run_dir(run_dir);
    refuse_if_running(pool, &run_dir)?;
    let (guid, seqno, pcover) = lookup_host_pool_hint(pool, host_config_dir);
    let confirm = ConfirmFlags {
        force,
        ..Default::default()
    };
    if !plan_and_confirm_offline(
        PlanAction::NonraidConvert {
            pool: pool.to_string(),
        },
        seqno,
        guid,
        pcover,
        &confirm,
        plan_args,
    )? {
        return Ok(EXIT_OK);
    }
    bail!("nonraid-compat runtime implementation pending Doc 3")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::render::RenderStyle;
    use std::fs::File;
    use std::sync::atomic::{AtomicU64, Ordering};

    struct TmpDir(PathBuf);
    impl TmpDir {
        fn new(tag: &str) -> Self {
            static N: AtomicU64 = AtomicU64::new(0);
            let id = N.fetch_add(1, Ordering::Relaxed);
            let p = std::env::temp_dir().join(format!(
                "ferraid_offcli_{}_{}_{tag}",
                std::process::id(),
                id
            ));
            std::fs::create_dir_all(&p).unwrap();
            Self(p)
        }
        fn join(&self, s: &str) -> PathBuf {
            self.0.join(s)
        }
    }
    impl Drop for TmpDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn make_disk(path: &Path, len: u64) {
        let f = File::create(path).unwrap();
        f.set_len(len).unwrap();
    }

    #[test]
    fn offline_rename_plans_use_real_sha256_fingerprint_and_token() {
        let guid = Some(Guid([0x9a; 32]));
        let mut cache = PlanCache::new();
        let now = Instant::now();

        let p_derived = derive_offline_pool_rename_plan("tank", "vault", &[], 7, guid).unwrap();
        assert_eq!(p_derived.target_fingerprint.len(), 64);
        assert!(
            p_derived
                .target_fingerprint
                .bytes()
                .all(|b| b.is_ascii_hexdigit())
        );
        let p_plan = cache.insert(
            PlanAction::PoolRename {
                new_name: "vault".into(),
            },
            p_derived.clone(),
            7,
            now,
        );
        assert_eq!(p_plan.plan_token.len(), 64);
        assert!(!p_plan.plan_token.starts_with("offline-rename-"));
        assert_eq!(p_plan.target_fingerprint, p_derived.target_fingerprint);
        assert!(
            cache
                .validate_and_take(
                    &p_plan.plan_token,
                    &p_derived.target_fingerprint,
                    &ConfirmFlags::default(),
                    now,
                )
                .is_ok()
        );

        let d_derived =
            derive_offline_disk_rename_plan("vault", "d0", "media0", &[], 8, guid).unwrap();
        assert_eq!(d_derived.target_fingerprint.len(), 64);
        let d_plan = cache.insert(
            PlanAction::DiskRename {
                disk: "d0".into(),
                new_name: "media0".into(),
            },
            d_derived.clone(),
            8,
            now,
        );
        assert_eq!(d_plan.plan_token.len(), 64);
        assert!(!d_plan.plan_token.starts_with("offline-disk-rename-"));
        assert!(
            cache
                .validate_and_take(
                    &d_plan.plan_token,
                    &d_derived.target_fingerprint,
                    &ConfirmFlags::default(),
                    now,
                )
                .is_ok()
        );

        // Invalid names still fail fast before planning.
        assert!(derive_offline_pool_rename_plan("tank", "../bad", &[], 7, guid).is_err());
        assert!(derive_offline_disk_rename_plan("tank", "d0", "bad/name", &[], 7, guid).is_err());
    }

    #[test]
    fn offline_mutating_commands_execute_cleanly_with_yes_and_json() {
        let dir = TmpDir::new("json_exec");
        let run_dir = dir.join("run");
        let host_dir = dir.join("var");
        std::fs::create_dir_all(&run_dir).unwrap();
        std::fs::create_dir_all(&host_dir).unwrap();

        let d0 = dir.join("d0.img");
        let d1 = dir.join("d1.img");
        let p0 = dir.join("p0.img");
        let p1 = dir.join("p1.img");
        for p in [&d0, &d1, &p0, &p1] {
            make_disk(p, 20 << 20);
        }

        let json_yes = PlanConfirmArgs {
            dry_run: false,
            yes: true,
            json: true,
            style: RenderStyle::PLAIN,
        };
        let create_opts = pool_create::CreateOptions {
            metadata_mode: MetadataMode::ParityMeta,
            data_init: pool_create::DataInitMode::Fresh,
            host_config_dir: Some(host_dir.clone()),
            ..Default::default()
        };

        assert_eq!(
            cmd_pool_create(
                "alpha",
                std::slice::from_ref(&d0),
                &[p0.clone(), p1.clone()],
                4096,
                64 << 10,
                &create_opts,
                json_yes,
            )
            .unwrap(),
            EXIT_OK
        );

        let devs_3 = vec![d0.clone(), p0.clone(), p1.clone()];
        assert_eq!(
            cmd_pool_rename(
                "alpha",
                "beta",
                &devs_3,
                None,
                Some(&run_dir),
                Some(&host_dir),
                json_yes,
            )
            .unwrap(),
            EXIT_OK
        );
        assert_eq!(
            cmd_disk_rename(
                "beta",
                "d0",
                "data0",
                &devs_3,
                None,
                Some(&run_dir),
                Some(&host_dir),
                json_yes,
            )
            .unwrap(),
            EXIT_OK
        );
        assert_eq!(
            cmd_pool_recover(
                "beta",
                &devs_3,
                None,
                Some(&run_dir),
                Some(&host_dir),
                json_yes,
            )
            .unwrap(),
            EXIT_OK
        );
        assert_eq!(
            cmd_disk_add(
                "beta",
                std::slice::from_ref(&d1),
                &devs_3,
                None,
                false,
                None,
                Some(&run_dir),
                &pool_admin::AddOptions {
                    host_config_dir: Some(host_dir.clone()),
                    ..Default::default()
                },
                json_yes,
            )
            .unwrap(),
            EXIT_OK
        );

        let devs_4 = vec![d0.clone(), d1.clone(), p0.clone(), p1.clone()];
        assert_eq!(
            cmd_disk_remove(
                "beta",
                "p1",
                &devs_4,
                None,
                false,
                false,
                Some(&run_dir),
                &pool_admin::RemoveOptions {
                    host_config_dir: Some(host_dir.clone()),
                    ..Default::default()
                },
                json_yes,
            )
            .unwrap(),
            EXIT_OK
        );
        assert_eq!(
            cmd_disk_wipe(
                std::slice::from_ref(&p1),
                "beta",
                false,
                Some(&run_dir),
                Some(&host_dir),
                json_yes,
            )
            .unwrap(),
            EXIT_OK
        );
    }

    #[test]
    fn disk_wipe_unregistered_pool_requires_explicit_force_flag() {
        let dir = TmpDir::new("wipe_force");
        let run_dir = dir.join("run");
        let orig_host = dir.join("orig_var");
        let empty_host = dir.join("empty_var");
        std::fs::create_dir_all(&run_dir).unwrap();
        std::fs::create_dir_all(&orig_host).unwrap();
        std::fs::create_dir_all(&empty_host).unwrap();

        let d0 = dir.join("d0.img");
        let p0 = dir.join("p0.img");
        make_disk(&d0, 20 << 20);
        make_disk(&p0, 20 << 20);

        let created = pool_create::format_pool_with_options(
            "foreignpool",
            std::slice::from_ref(&d0),
            std::slice::from_ref(&p0),
            4096,
            64 << 10,
            &pool_create::CreateOptions {
                metadata_mode: MetadataMode::ParityMeta,
                data_init: pool_create::DataInitMode::Fresh,
                host_config_dir: Some(orig_host),
                ..Default::default()
            },
        )
        .unwrap();

        let dry_args = PlanConfirmArgs {
            dry_run: true,
            yes: false,
            json: true,
            style: RenderStyle::PLAIN,
        };
        let exec_args = PlanConfirmArgs {
            dry_run: false,
            yes: true,
            json: true,
            style: RenderStyle::PLAIN,
        };
        let guid_prefix = &created.array_guid.to_hex()[..8];

        // 1. `--dry-run` works even without `--force`.
        assert_eq!(
            cmd_disk_wipe(
                std::slice::from_ref(&p0),
                guid_prefix,
                false,
                Some(&run_dir),
                Some(&empty_host),
                dry_args,
            )
            .unwrap(),
            EXIT_OK
        );

        // 2. Without `--force`, unregistered/foreign pool wipe MUST be rejected.
        let err = cmd_disk_wipe(
            std::slice::from_ref(&p0),
            guid_prefix,
            false,
            Some(&run_dir),
            Some(&empty_host),
            exec_args,
        )
        .unwrap_err();
        assert!(
            format!("{err:#}").contains("--force"),
            "expected --force confirmation error, got: {err:#}"
        );

        // 3. With explicit `--force`, wipe succeeds cleanly.
        assert_eq!(
            cmd_disk_wipe(
                std::slice::from_ref(&p0),
                guid_prefix,
                true,
                Some(&run_dir),
                Some(&empty_host),
                exec_args,
            )
            .unwrap(),
            EXIT_OK
        );
    }
}
