//! Direct root offline pool and disk verbs: `pool create`, `pool import`,
//! `pool rename` (offline only), `pool recover`, `disk add`, `disk remove`,
//! `disk rename` (online or offline), `disk wipe`, `disk rebind`, and
//! `nonraid import|verify|convert`.
//!
//! Every mutating verb runs a stateless anti-TOCTOU sequence via
//! [`ferraid_engine::storage::planner`]: probe -> render `ActionPlan` ->
//! `--dry-run` or confirmation prompt -> acquire `PoolLockGuard` -> re-probe
//! & compare fingerprint/seqno under lock -> execute.

use std::path::{Path, PathBuf};

use anyhow::{Result, bail};
use ferraid_core::meta::{Guid, MemberRole, MetadataMode};
use ferraid_proto::rpc::{
    ConfirmFlags, ConflictReason, NonraidImportSpec, PlanAction, PoolCreateSpec,
};

use crate::cli::{PlanConfirmArgs, confirm_action_plan, guid_short, locate_pool_devices, role_str};
use crate::cli_control;
use crate::render::{RenderStyle, metadata_mode_str};
use ferraid_engine::control::pool_service::{
    CliExitError, EXIT_OK, discover_local_pools, match_pool_in_list,
};
use ferraid_engine::storage::host_config::{host_pools_dir, scan_host_configs};
use ferraid_engine::storage::planner::{
    PlanVerifyError, derive_offline_plan, verify_stateless_plan,
};
use ferraid_engine::storage::pool_lock::{
    PoolLockGuard, PoolLockedError, pool_lock_path, resolve_run_dir,
};
use ferraid_engine::storage::{pool_admin, pool_create};

/// Refuse an offline mutation with exit code `3` when a worker already serves
/// `pool` (matched by socket name, pool name, or GUID prefix).
fn refuse_if_running(pool: &str, run_dir: &Path, host_config_dir: Option<&Path>) -> Result<()> {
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
    let locals = discover_local_pools(run_dir, host_config_dir);
    if let Ok(target) = match_pool_in_list(&locals, Some(pool), false)
        && target.is_live
    {
        return Err(CliExitError::conflict(
            format!(
                "pool '{}' is being served by a running worker ({}); stop it with `ferraid down {}` first",
                target.pool_name,
                target.pool_sock.display(),
                target.pool_name
            ),
            Some(ConflictReason::PoolLocked {
                holder_pid: target.runtime_meta.as_ref().map(|m| m.pid),
            }),
        )
        .into());
    }
    Ok(())
}

/// Stateless offline `PreviewPlan -> confirm -> PoolLockGuard -> re-probe &
/// compare fingerprint/seqno under lock` guard.
///
/// Returns `Ok(Some(lock))` when execution should proceed (holding any acquired
/// `PoolLockGuard` across the mutation), or `Ok(None)` on `--dry-run` or a
/// declined interactive prompt.
#[allow(clippy::too_many_arguments)]
fn plan_confirm_and_lock_offline(
    action: &PlanAction,
    extra_paths: &[PathBuf],
    pool_query: Option<&str>,
    lock_run_dir: Option<&Path>,
    host_config_dir: Option<&Path>,
    confirm: &ConfirmFlags,
    args: PlanConfirmArgs,
) -> Result<Option<Option<PoolLockGuard>>> {
    let probe_hint = || -> (Option<Guid>, u64, u64) {
        match pool_query {
            Some(q) => lookup_host_pool_hint(q, host_config_dir),
            None => (None, 0, 0),
        }
    };

    let (guid, seqno, pcover) = probe_hint();
    let preview = derive_offline_plan(action, extra_paths, seqno, guid, pcover)
        .map_err(|e| anyhow::anyhow!("{e}"))?;

    if !confirm_action_plan(&preview.plan, confirm, args)? {
        return Ok(None);
    }

    let lock = match lock_run_dir {
        Some(rdir) => acquire_pool_lock_if_known(rdir, guid)?,
        None => None,
    };

    let (live_guid, live_seqno, live_pcover) = probe_hint();
    let live = derive_offline_plan(action, extra_paths, live_seqno, live_guid, live_pcover)
        .map_err(|e| anyhow::anyhow!("{e}"))?;
    match verify_stateless_plan(
        &live.plan,
        &preview.plan.target_fingerprint,
        preview.plan.config_seqno,
        confirm,
    ) {
        Ok(()) => Ok(Some(lock)),
        Err(PlanVerifyError::Stale(reason)) => {
            Err(CliExitError::conflict(format!("conflict: {reason:?}"), Some(reason)).into())
        }
        Err(PlanVerifyError::MissingConfirmation(msg)) => bail!("{msg}"),
    }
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
        && env.meta.metadata_mode == MetadataMode::External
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

    if plan_confirm_and_lock_offline(
        &PlanAction::PoolCreate(spec),
        &[],
        None,
        None,
        opts.host_config_dir.as_deref(),
        &confirm,
        plan_args,
    )?
    .is_none()
    {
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
    trust_existing_parity: bool,
    host_config_dir: Option<&Path>,
    config_mirrors: &[PathBuf],
    run_dir: Option<&Path>,
    plan_args: PlanConfirmArgs,
) -> Result<u8> {
    let run_dir = resolve_run_dir(run_dir);
    refuse_if_running(pool, &run_dir, host_config_dir)?;

    if plan_confirm_and_lock_offline(
        &PlanAction::PoolImport {
            pool_or_guid: pool.to_string(),
            assume_clean: trust_existing_parity,
        },
        devices,
        None,
        None,
        host_config_dir,
        &ConfirmFlags::default(),
        plan_args,
    )?
    .is_none()
    {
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
        trust_existing_parity,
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
            "  parity epoch: preserved (--trust-existing-parity); run `ferraid scrub {}` after \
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

// ---- `ferraid pool rename` (offline only) ----------------------------------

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
    refuse_if_running(pool, &run_dir, host_config_dir)?;

    let Some(_lock) = plan_confirm_and_lock_offline(
        &PlanAction::PoolRename {
            pool: pool.to_string(),
            new_name: new_name.to_string(),
        },
        devices,
        Some(pool),
        Some(&run_dir),
        host_config_dir,
        &ConfirmFlags::default(),
        plan_args,
    )?
    else {
        return Ok(EXIT_OK);
    };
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
    refuse_if_running(pool, &run_dir, host_config_dir)?;

    let Some(_lock) = plan_confirm_and_lock_offline(
        &PlanAction::PoolRecover {
            pool: pool.to_string(),
        },
        devices,
        Some(pool),
        Some(&run_dir),
        host_config_dir,
        &ConfirmFlags::default(),
        plan_args,
    )?
    else {
        return Ok(EXIT_OK);
    };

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
    pre_zeroed: bool,
    slot: Option<u32>,
    run_dir: Option<&Path>,
    opts: &pool_admin::AddOptions,
    plan_args: PlanConfirmArgs,
) -> Result<u8> {
    let run_dir = resolve_run_dir(run_dir);
    refuse_if_running(pool, &run_dir, opts.host_config_dir.as_deref())?;
    if pre_zeroed && slot.is_none() {
        bail!("--pre-zeroed requires --slot <K> on sparse nonraid-compat pools");
    }
    if slot.is_some() && !pre_zeroed {
        bail!("--slot requires --pre-zeroed on sparse nonraid-compat pools");
    }
    let zeroed_slot = if pre_zeroed { slot } else { None };
    let confirm = ConfirmFlags {
        adopt: opts.data_init == pool_create::DataInitMode::Adopt,
        force: opts.force,
        confirm_pool: None,
    };

    let Some(_lock) = plan_confirm_and_lock_offline(
        &PlanAction::DiskAdd {
            pool: pool.to_string(),
            devices: data.iter().map(|p| p.display().to_string()).collect(),
            zeroed_slot,
        },
        &[],
        Some(pool),
        Some(&run_dir),
        opts.host_config_dir.as_deref(),
        &confirm,
        plan_args,
    )?
    else {
        return Ok(EXIT_OK);
    };

    if zeroed_slot.is_some() {
        bail!("nonraid-compat --pre-zeroed --slot sparse slot insertion is not yet implemented");
    }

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
    refuse_if_running(pool, &run_dir, opts.host_config_dir.as_deref())?;
    let confirm = ConfirmFlags {
        force,
        ..Default::default()
    };

    let Some(_lock) = plan_confirm_and_lock_offline(
        &PlanAction::DiskRemove {
            pool: pool.to_string(),
            disk: disk.to_string(),
            wipe,
        },
        devices,
        Some(pool),
        Some(&run_dir),
        opts.host_config_dir.as_deref(),
        &confirm,
        plan_args,
    )?
    else {
        return Ok(EXIT_OK);
    };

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
    } else if report.metadata_mode == MetadataMode::Gpt {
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

    refuse_if_running(pool, &run_dir, host_config_dir)?;
    let Some(_lock) = plan_confirm_and_lock_offline(
        &PlanAction::DiskRename {
            disk: disk.to_string(),
            new_name: new_name.to_string(),
        },
        devices,
        Some(pool),
        Some(&run_dir),
        host_config_dir,
        &ConfirmFlags::default(),
        plan_args,
    )?
    else {
        return Ok(EXIT_OK);
    };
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
    refuse_if_running(confirm_pool, &run_dir, host_config_dir)?;
    let (guid, _, _) = lookup_host_pool_hint(confirm_pool, host_config_dir);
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

    // Note: `wipe_devices_for_pool` acquires `pool.lock` internally, so drop the
    // verification lock immediately before handing off to avoid BSD flock self-contention.
    let Some(lock) = plan_confirm_and_lock_offline(
        &PlanAction::DiskWipe {
            devices: devices.iter().map(|p| p.display().to_string()).collect(),
        },
        &[],
        Some(confirm_pool),
        Some(&run_dir),
        host_config_dir,
        &confirm,
        plan_args,
    )?
    else {
        return Ok(EXIT_OK);
    };
    drop(lock);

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
    refuse_if_running(pool, &run_dir, host_config_dir)?;
    let confirm = ConfirmFlags {
        force,
        ..Default::default()
    };

    let Some(_lock) = plan_confirm_and_lock_offline(
        &PlanAction::DiskRebind {
            pool: pool.to_string(),
            disk: disk.to_string(),
            dev: dev.display().to_string(),
        },
        &[],
        Some(pool),
        Some(&run_dir),
        host_config_dir,
        &confirm,
        plan_args,
    )?
    else {
        return Ok(EXIT_OK);
    };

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
    if plan_confirm_and_lock_offline(
        &PlanAction::NonraidImport(spec),
        &[],
        None,
        None,
        None,
        &ConfirmFlags::default(),
        plan_args,
    )?
    .is_none()
    {
        return Ok(EXIT_OK);
    }
    bail!("nonraid-compat runtime import is not yet implemented")
}

#[allow(clippy::too_many_arguments)]
pub fn cmd_nonraid_verify(
    pool: &str,
    _sample: Option<u64>,
    no_wait: bool,
    json: bool,
    style: RenderStyle,
    run_dir: Option<&Path>,
    host_config_dir: Option<&Path>,
) -> Result<u8> {
    let run_dir = resolve_run_dir(run_dir);
    let locals = discover_local_pools(&run_dir, host_config_dir);
    if let Ok(target) = match_pool_in_list(&locals, Some(pool), false)
        && target.is_live
    {
        return cli_control::cmd_scrub(
            Some(pool),
            true,
            no_wait,
            json,
            style,
            Some(&run_dir),
            host_config_dir,
        );
    }
    bail!(
        "offline nonraid-compat verify is not yet implemented \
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
    refuse_if_running(pool, &run_dir, host_config_dir)?;
    let confirm = ConfirmFlags {
        force,
        ..Default::default()
    };
    if plan_confirm_and_lock_offline(
        &PlanAction::NonraidConvert {
            pool: pool.to_string(),
        },
        &[],
        Some(pool),
        Some(&run_dir),
        host_config_dir,
        &confirm,
        plan_args,
    )?
    .is_none()
    {
        return Ok(EXIT_OK);
    }
    bail!("nonraid-compat conversion is not yet implemented")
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
    fn offline_rename_plans_use_stateless_sha256_fingerprint_and_seqno() {
        let guid = Some(Guid([0x9a; 32]));

        let p_act = PlanAction::PoolRename {
            pool: "tank".into(),
            new_name: "vault".into(),
        };
        let p_plan = derive_offline_plan(&p_act, &[], 7, guid, 0).unwrap().plan;
        assert_eq!(p_plan.config_seqno, 7);
        assert_eq!(p_plan.target_fingerprint.len(), 64);
        assert!(
            p_plan
                .target_fingerprint
                .bytes()
                .all(|b| b.is_ascii_hexdigit())
        );
        assert!(
            verify_stateless_plan(
                &p_plan,
                &p_plan.target_fingerprint,
                7,
                &ConfirmFlags::default(),
            )
            .is_ok()
        );
        assert!(matches!(
            verify_stateless_plan(
                &p_plan,
                &p_plan.target_fingerprint,
                8,
                &ConfirmFlags::default(),
            ),
            Err(PlanVerifyError::Stale(ConflictReason::StalePlan { .. }))
        ));

        let d_act = PlanAction::DiskRename {
            disk: "d0".into(),
            new_name: "media0".into(),
        };
        let d_plan = derive_offline_plan(&d_act, &[], 8, guid, 0).unwrap().plan;
        assert_eq!(d_plan.config_seqno, 8);
        assert_eq!(d_plan.target_fingerprint.len(), 64);
        assert!(
            verify_stateless_plan(
                &d_plan,
                &d_plan.target_fingerprint,
                8,
                &ConfirmFlags::default(),
            )
            .is_ok()
        );

        // Invalid names still fail fast before planning.
        assert!(
            derive_offline_plan(
                &PlanAction::PoolRename {
                    pool: "tank".into(),
                    new_name: "../bad".into(),
                },
                &[],
                7,
                guid,
                0,
            )
            .is_err()
        );
        assert!(
            derive_offline_plan(
                &PlanAction::DiskRename {
                    disk: "d0".into(),
                    new_name: "bad/name".into(),
                },
                &[],
                7,
                guid,
                0,
            )
            .is_err()
        );
    }

    #[test]
    fn pool_rename_refuses_when_daemon_is_running() {
        use ferraid_engine::control::ipc;
        use ferraid_engine::control::peer_auth::GroupPolicy;
        use ferraid_engine::storage::pool_lock::{
            RuntimeMeta, meta_json_path, pool_sock_path, write_runtime_meta,
        };
        use ferraid_proto::rpc::{PROTOCOL_VERSION, RpcRequest, RpcResponse};

        // Keep socket path under Linux's 108-byte SUN_LEN limit.
        let run_dir = PathBuf::from(format!("/tmp/fr_ren_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&run_dir);
        std::fs::create_dir_all(&run_dir).unwrap();
        let host_dir = TmpDir::new("ren_live_host");
        let guid = Guid([0x5a; 32]);
        let sock = pool_sock_path(&run_dir, guid);
        write_runtime_meta(
            &meta_json_path(&run_dir, guid),
            &RuntimeMeta {
                pool_guid: guid.to_hex(),
                pool_name: "livepool".into(),
                pid: std::process::id(),
                boot_id: 1,
                protocol_version: PROTOCOL_VERSION,
                started_at_unix: 1_700_000_000,
            },
        )
        .unwrap();

        let policy = GroupPolicy::for_test_admin_uid(unsafe { libc::geteuid() });
        let server = ipc::serve_with_policy(&sock, policy, |req| match req {
            RpcRequest::Ping => RpcResponse::Pong,
            _ => RpcResponse::Ok,
        })
        .unwrap();

        let err = cmd_pool_rename(
            "livepool",
            "newname",
            &[],
            None,
            Some(&run_dir),
            Some(&host_dir.0),
            PlanConfirmArgs {
                dry_run: false,
                yes: true,
                json: false,
                style: RenderStyle::PLAIN,
            },
        )
        .unwrap_err();
        assert_eq!(
            ferraid_engine::control::pool_service::classify_error_exit(&err).0,
            ferraid_engine::control::pool_service::EXIT_CONFLICT
        );
        assert!(format!("{err:#}").contains("ferraid down livepool"));

        server.shutdown().unwrap();
        let _ = std::fs::remove_dir_all(&run_dir);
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
            metadata_mode: MetadataMode::Gpt,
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
                metadata_mode: MetadataMode::Gpt,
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
