//! Direct root offline pool and disk verbs: `pool create`, `pool import`,
//! `pool rename` (offline only), `pool recover`, `disk add`, `disk remove`,
//! `disk rename` (offline only), `disk wipe`, and `disk rebind`.
//!
//! Every mutating verb runs a stateless anti-TOCTOU sequence via
//! [`ferraid_datapath::disk::planner`]: probe -> render `ActionPlan` ->
//! `--dry-run` or confirmation prompt -> acquire `PoolLockGuard` -> re-probe
//! & compare fingerprint/seqno under lock -> execute.

use std::io::Write;
use std::path::{Path, PathBuf};

use anyhow::{Result, bail};
use ferraid_core::meta::{Guid, MemberRole, MetadataMode};
use ferraid_proto::rpc::{ConfirmFlags, ConflictReason, PlanAction, PoolCreateSpec};

use crate::cli::{PlanConfirmArgs, confirm_action_plan, guid_short, role_str};
use crate::cli_control::{print_json, write_json};
use crate::render::metadata_mode_str;
use ferraid_control::admin::{pool_admin, pool_create};
use ferraid_control::control::pool_service::{
    CliExitError, EXIT_OK, discover_local_pools, match_pool_in_list,
};
use ferraid_datapath::disk::discovery::locate_pool_devices;
use ferraid_datapath::disk::host_config::{
    host_pools_dir, matches_pool_selector, scan_host_configs,
};
use ferraid_datapath::disk::planner::{
    PlanVerifyError, derive_offline_plan, verify_stateless_plan,
};
use ferraid_datapath::disk::pool_lock::{
    PoolLockGuard, PoolLockedError, pool_lock_path, resolve_run_dir,
};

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
    for (_p, env) in scan_host_configs(&host_base) {
        if matches_pool_selector(pool, &env.meta.array_name, &env.meta.array_guid) {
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
    let host_match = scan_host_configs(&host_base)
        .into_iter()
        .find(|(_, env)| matches_pool_selector(pool, &env.meta.array_name, &env.meta.array_guid));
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
        print_json(&serde_json::json!({
            "status": "ok",
            "pool": pool,
            "array_guid": report.array_guid.to_hex(),
            "metadata_mode": metadata_mode_str(report.metadata_mode),
            "parity_cover": report.parity_cover,
            "regions_to_sync": report.regions_to_sync,
            "warning": report.config_redundancy_warning,
        }))?;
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
    let mut out = std::io::stdout();
    cmd_pool_import_to(
        pool,
        devices,
        scan_dir,
        trust_existing_parity,
        host_config_dir,
        config_mirrors,
        run_dir,
        plan_args,
        &mut out,
    )
}

#[allow(clippy::too_many_arguments)]
fn cmd_pool_import_to<W: Write>(
    pool: &str,
    devices: &[PathBuf],
    scan_dir: Option<PathBuf>,
    trust_existing_parity: bool,
    host_config_dir: Option<&Path>,
    config_mirrors: &[PathBuf],
    run_dir: Option<&Path>,
    plan_args: PlanConfirmArgs,
    out: &mut W,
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
        write_json(
            out,
            &serde_json::json!({
                "status": "ok",
                "pool": rep.array_name,
                "array_guid": rep.array_guid.to_hex(),
                "config_seqno": rep.seqno,
                "was_foreign": rep.was_foreign,
                "assumed_clean": rep.assumed_clean,
                "epochs_bumped": rep.epochs_bumped,
            }),
        )?;
        return Ok(EXIT_OK);
    }
    writeln!(
        out,
        "pool '{}' imported (guid {}, mode {}, config seqno {}):",
        rep.array_name,
        guid_short(&rep.array_guid.to_hex()),
        metadata_mode_str(rep.metadata_mode),
        rep.seqno
    )?;
    writeln!(out, "  local config: {}", rep.config_path.display())?;
    writeln!(
        out,
        "  locality:     {}",
        if rep.was_foreign {
            "foreign -> local"
        } else {
            "already local (re-imported)"
        }
    )?;
    if rep.assumed_clean {
        writeln!(
            out,
            "  parity epoch: preserved (--trust-existing-parity); run `ferraid scrub {}` after \
             starting to verify parity consistency",
            rep.array_name
        )?;
    } else {
        writeln!(
            out,
            "  parity epoch: bumped on {} parity member(s) (first `ferraid up` will run a full \
             parity resync to fence any stale parity)",
            rep.epochs_bumped
        )?;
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
        print_json(&serde_json::json!({
            "status": "ok",
            "mode": "offline",
            "old_name": rep.old_name,
            "new_name": rep.new_name,
            "array_guid": rep.array_guid.to_hex(),
            "config_seqno": rep.seqno,
        }))?;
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
        print_json(&serde_json::json!({
            "status": "ok",
            "pool": rep.array_name,
            "array_guid": rep.array_guid.to_hex(),
            "prev_seqno": rep.prev_seqno,
            "config_seqno": rep.new_seqno,
            "replicas_synced": rep.replicas_synced,
        }))?;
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
    run_dir: Option<&Path>,
    opts: &pool_admin::AddOptions,
    plan_args: PlanConfirmArgs,
) -> Result<u8> {
    let run_dir = resolve_run_dir(run_dir);
    refuse_if_running(pool, &run_dir, opts.host_config_dir.as_deref())?;
    let confirm = ConfirmFlags {
        adopt: opts.data_init == pool_create::DataInitMode::Adopt,
        force: opts.force,
        confirm_pool: None,
    };

    let Some(_lock) = plan_confirm_and_lock_offline(
        &PlanAction::DiskAdd {
            pool: pool.to_string(),
            devices: data.iter().map(|p| p.display().to_string()).collect(),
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
        print_json(&serde_json::json!({
            "status": "ok",
            "pool": pool,
            "config_seqno": report.seqno,
            "added": added,
            "parity_marked": report.parity_marked,
            "regions_to_sync": report.regions_to_sync,
        }))?;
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
        print_json(&serde_json::json!({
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
        }))?;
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

// ---- `ferraid disk rename` (offline only) ----------------------------------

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
        print_json(&serde_json::json!({
            "status": "ok",
            "mode": "offline",
            "pool": rep.array_name,
            "array_guid": rep.array_guid.to_hex(),
            "member_guid": rep.member_guid.to_hex(),
            "old_name": rep.old_name,
            "new_name": rep.new_name,
            "config_seqno": rep.seqno,
        }))?;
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
        print_json(&serde_json::json!({
            "status": "ok",
            "pool": rep.pool_name,
            "array_guid": rep.pool_guid.to_hex(),
            "wiped_devices": rep
                .wiped_devices
                .iter()
                .map(|p| p.display().to_string())
                .collect::<Vec<_>>(),
        }))?;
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
    let mut out = std::io::stdout();
    cmd_disk_rebind_to(
        pool,
        disk,
        dev,
        member_devices,
        force,
        run_dir,
        host_config_dir,
        plan_args,
        &mut out,
    )
}

#[allow(clippy::too_many_arguments)]
fn cmd_disk_rebind_to<W: Write>(
    pool: &str,
    disk: &str,
    dev: &Path,
    member_devices: &[PathBuf],
    force: bool,
    run_dir: Option<&Path>,
    host_config_dir: Option<&Path>,
    plan_args: PlanConfirmArgs,
    out: &mut W,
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
        write_json(
            out,
            &serde_json::json!({
                "status": "ok",
                "pool": rep.array_name,
                "array_guid": rep.array_guid.to_hex(),
                "config_seqno": rep.seqno,
                "rebound": rebound,
            }),
        )?;
        return Ok(EXIT_OK);
    }
    writeln!(
        out,
        "pool '{}' rebound {} member(s) (guid {}, config seqno {}):",
        rep.array_name,
        rep.rebound.len(),
        guid_short(&rep.array_guid.to_hex()),
        rep.seqno
    )?;
    for (name, mguid, path) in &rep.rebound {
        writeln!(
            out,
            "  {name} (guid {}) -> {}",
            guid_short(&mguid.to_hex()),
            path.display()
        )?;
    }
    Ok(EXIT_OK)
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
        use ferraid_control::control::ipc;
        use ferraid_control::control::peer_auth::GroupPolicy;
        use ferraid_datapath::disk::pool_lock::{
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
            ferraid_control::control::pool_service::classify_error_exit(&err).0,
            ferraid_control::control::pool_service::EXIT_CONFLICT
        );
        assert!(format!("{err:#}").contains("ferraid down livepool"));

        let disk_err = cmd_disk_rename(
            "livepool",
            "d0",
            "media0",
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
            ferraid_control::control::pool_service::classify_error_exit(&disk_err).0,
            ferraid_control::control::pool_service::EXIT_CONFLICT
        );
        assert!(format!("{disk_err:#}").contains("ferraid down livepool"));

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

    #[test]
    fn cmd_pool_import_dry_run_human_epoch_bump_json_trust_and_scan_dir() {
        let dry_args = PlanConfirmArgs {
            dry_run: true,
            yes: false,
            json: false,
            style: RenderStyle::PLAIN,
        };
        let human_yes = PlanConfirmArgs {
            dry_run: false,
            yes: true,
            json: false,
            style: RenderStyle::PLAIN,
        };
        let json_yes = PlanConfirmArgs {
            dry_run: false,
            yes: true,
            json: true,
            style: RenderStyle::PLAIN,
        };

        // 1. `--dry-run` exits 0 without importing into `host_config_dir`, then
        //    human `--yes` imports the foreign pool and bumps parity epoch 0 -> 1.
        {
            let dir = TmpDir::new("imp_human");
            let run_dir = dir.join("run");
            let orig_host = dir.join("orig_host");
            let local_host = dir.join("local_host");
            std::fs::create_dir_all(&run_dir).unwrap();
            std::fs::create_dir_all(&orig_host).unwrap();
            std::fs::create_dir_all(&local_host).unwrap();

            let d0 = dir.join("d0.img");
            let p0 = dir.join("p0.img");
            make_disk(&d0, 20 << 20);
            make_disk(&p0, 20 << 20);
            let created = pool_create::format_pool_with_options(
                "imp_human",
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

            let devs = vec![d0, p0];
            assert_eq!(
                cmd_pool_import(
                    "imp_human",
                    &devs,
                    None,
                    false,
                    Some(&local_host),
                    &[],
                    Some(&run_dir),
                    dry_args,
                )
                .unwrap(),
                EXIT_OK
            );
            assert!(
                scan_host_configs(&local_host).is_empty(),
                "dry-run must not persist host config"
            );

            let mut out = Vec::new();
            assert_eq!(
                cmd_pool_import_to(
                    "imp_human",
                    &devs,
                    None,
                    false,
                    Some(&local_host),
                    &[],
                    Some(&run_dir),
                    human_yes,
                    &mut out,
                )
                .unwrap(),
                EXIT_OK
            );
            let out_s = String::from_utf8(out).unwrap();
            assert!(out_s.contains("foreign -> local"), "got:\n{out_s}");
            assert!(
                out_s.contains("parity epoch: bumped on 1 parity member(s)"),
                "got:\n{out_s}"
            );

            let configs = scan_host_configs(&local_host);
            assert_eq!(configs.len(), 1);
            let env = &configs[0].1;
            assert_eq!(env.meta.array_guid, created.array_guid);
            assert!(env.seqno > 1);
            let parity_epoch = env
                .meta
                .members_of(MemberRole::Parity)
                .next()
                .unwrap()
                .parity_epoch;
            assert_eq!(parity_epoch, 1);
        }

        // 2. `--json --trust-existing-parity` preserves epoch and reports
        //    `was_foreign == true`, `assumed_clean == true`, and persists config.
        {
            let dir = TmpDir::new("imp_trust");
            let run_dir = dir.join("run");
            let orig_host = dir.join("orig_host");
            let local_host = dir.join("local_host");
            std::fs::create_dir_all(&run_dir).unwrap();
            std::fs::create_dir_all(&orig_host).unwrap();
            std::fs::create_dir_all(&local_host).unwrap();

            let d0 = dir.join("d0.img");
            let p0 = dir.join("p0.img");
            make_disk(&d0, 20 << 20);
            make_disk(&p0, 20 << 20);
            let created = pool_create::format_pool_with_options(
                "imp_trust",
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

            let mut out = Vec::new();
            assert_eq!(
                cmd_pool_import_to(
                    "imp_trust",
                    &[d0, p0],
                    None,
                    true,
                    Some(&local_host),
                    &[],
                    Some(&run_dir),
                    json_yes,
                    &mut out,
                )
                .unwrap(),
                EXIT_OK
            );
            let v: serde_json::Value = serde_json::from_slice(&out).unwrap();
            assert_eq!(v["status"], "ok");
            assert_eq!(v["pool"], "imp_trust");
            assert_eq!(v["array_guid"], created.array_guid.to_hex());
            assert_eq!(v["was_foreign"], true);
            assert_eq!(v["assumed_clean"], true);
            assert_eq!(v["epochs_bumped"], 0);

            let configs = scan_host_configs(&local_host);
            assert_eq!(configs.len(), 1);
            assert_eq!(configs[0].1.meta.array_guid, created.array_guid);
            assert_eq!(
                configs[0]
                    .1
                    .meta
                    .members_of(MemberRole::Parity)
                    .next()
                    .unwrap()
                    .parity_epoch,
                0
            );
        }

        // 3. `--scan-dir` discovery without explicit `--device` args.
        {
            let dir = TmpDir::new("imp_scan");
            let scan_dir = dir.join("scan");
            let run_dir = dir.join("run");
            let orig_host = dir.join("orig_host");
            let local_host = dir.join("local_host");
            std::fs::create_dir_all(&scan_dir).unwrap();
            std::fs::create_dir_all(&run_dir).unwrap();
            std::fs::create_dir_all(&orig_host).unwrap();
            std::fs::create_dir_all(&local_host).unwrap();

            let d0 = scan_dir.join("d0.img");
            let p0 = scan_dir.join("p0.img");
            make_disk(&d0, 20 << 20);
            make_disk(&p0, 20 << 20);
            let created = pool_create::format_pool_with_options(
                "imp_scan",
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

            assert_eq!(
                cmd_pool_import(
                    "imp_scan",
                    &[],
                    Some(scan_dir),
                    false,
                    Some(&local_host),
                    &[],
                    Some(&run_dir),
                    human_yes,
                )
                .unwrap(),
                EXIT_OK
            );

            let configs = scan_host_configs(&local_host);
            assert_eq!(configs.len(), 1);
            assert_eq!(configs[0].1.meta.array_guid, created.array_guid);
            assert_eq!(configs[0].1.meta.array_name, "imp_scan");
        }
    }

    #[test]
    fn cmd_disk_rebind_external_dry_run_human_and_json() {
        let dir = TmpDir::new("disk_rebind");
        let run_dir = dir.join("run");
        let host_dir = dir.join("var");
        std::fs::create_dir_all(&run_dir).unwrap();
        std::fs::create_dir_all(&host_dir).unwrap();

        let d0 = dir.join("d0.img");
        let p0 = dir.join("p0.img");
        make_disk(&d0, 2 << 20);
        make_disk(&p0, 2 << 20);

        let created = pool_create::format_pool_with_options(
            "extrebind",
            std::slice::from_ref(&d0),
            std::slice::from_ref(&p0),
            4096,
            64 << 10,
            &pool_create::CreateOptions {
                metadata_mode: MetadataMode::External,
                data_init: pool_create::DataInitMode::Raw,
                host_config_dir: Some(host_dir.clone()),
                ..Default::default()
            },
        )
        .unwrap();
        let d0_guid = created.disks[0].guid;
        let orig_canon = std::fs::canonicalize(&d0).unwrap();

        let initial_cfgs = scan_host_configs(&host_dir);
        assert_eq!(initial_cfgs.len(), 1);
        assert_eq!(initial_cfgs[0].1.seqno, 1);

        // Move backing image to a new path.
        let d0_moved = dir.join("d0_moved.img");
        std::fs::rename(&d0, &d0_moved).unwrap();
        let moved_canon = std::fs::canonicalize(&d0_moved).unwrap();

        let dry_args = PlanConfirmArgs {
            dry_run: true,
            yes: false,
            json: false,
            style: RenderStyle::PLAIN,
        };
        let human_yes = PlanConfirmArgs {
            dry_run: false,
            yes: true,
            json: false,
            style: RenderStyle::PLAIN,
        };
        let json_yes = PlanConfirmArgs {
            dry_run: false,
            yes: true,
            json: true,
            style: RenderStyle::PLAIN,
        };

        // 1. `--dry-run` performs no mutation.
        assert_eq!(
            cmd_disk_rebind(
                "extrebind",
                "d0",
                &d0_moved,
                &[],
                false,
                Some(&run_dir),
                Some(&host_dir),
                dry_args,
            )
            .unwrap(),
            EXIT_OK
        );
        let after_dry = scan_host_configs(&host_dir);
        assert_eq!(after_dry[0].1.seqno, 1);
        assert_eq!(
            after_dry[0]
                .1
                .meta
                .member(d0_guid)
                .unwrap()
                .identity
                .as_ref()
                .unwrap()
                .file_hint
                .as_deref(),
            Some(orig_canon.to_string_lossy().as_ref())
        );

        // 2. Human `--yes` increments seqno and binds the moved backing path.
        let mut out = Vec::new();
        assert_eq!(
            cmd_disk_rebind_to(
                "extrebind",
                "d0",
                &d0_moved,
                &[],
                false,
                Some(&run_dir),
                Some(&host_dir),
                human_yes,
                &mut out,
            )
            .unwrap(),
            EXIT_OK
        );
        let out_s = String::from_utf8(out).unwrap();
        assert!(out_s.contains("rebound 1 member(s)"), "got:\n{out_s}");
        assert!(
            out_s.contains(&d0_moved.display().to_string()),
            "got:\n{out_s}"
        );

        let after_human = scan_host_configs(&host_dir);
        assert_eq!(after_human[0].1.seqno, 2);
        assert_eq!(
            after_human[0]
                .1
                .meta
                .member(d0_guid)
                .unwrap()
                .identity
                .as_ref()
                .unwrap()
                .file_hint
                .as_deref(),
            Some(moved_canon.to_string_lossy().as_ref())
        );
        let lp = pool_admin::open_pool_in(
            "extrebind",
            &[d0_moved.clone(), p0.clone()],
            Some(&host_dir),
        )
        .unwrap();
        assert_eq!(lp.disks.get(&d0_guid).unwrap().path, moved_canon);
        drop(lp);

        // 3. `--json --yes` after moving again increments seqno to 3 and
        //    emits valid JSON + opens cleanly via the rebound path.
        let d0_moved2 = dir.join("d0_moved2.img");
        std::fs::rename(&d0_moved, &d0_moved2).unwrap();
        let moved2_canon = std::fs::canonicalize(&d0_moved2).unwrap();

        let mut json_out = Vec::new();
        assert_eq!(
            cmd_disk_rebind_to(
                "extrebind",
                "d0",
                &d0_moved2,
                &[],
                false,
                Some(&run_dir),
                Some(&host_dir),
                json_yes,
                &mut json_out,
            )
            .unwrap(),
            EXIT_OK
        );
        let v: serde_json::Value = serde_json::from_slice(&json_out).unwrap();
        assert_eq!(v["status"], "ok");
        assert_eq!(v["pool"], "extrebind");
        assert_eq!(v["array_guid"], created.array_guid.to_hex());
        assert_eq!(v["config_seqno"], 3);
        assert_eq!(v["rebound"][0]["name"], "d0");
        assert_eq!(v["rebound"][0]["guid"], d0_guid.to_hex());
        assert_eq!(v["rebound"][0]["path"], d0_moved2.display().to_string());

        let after_json = scan_host_configs(&host_dir);
        assert_eq!(after_json[0].1.seqno, 3);
        let lp2 = pool_admin::open_pool_in("extrebind", &[d0_moved2, p0], Some(&host_dir)).unwrap();
        assert_eq!(lp2.disks.get(&d0_guid).unwrap().path, moved2_canon);
    }
}
