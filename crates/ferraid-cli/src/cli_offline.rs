//! Direct root offline pool and disk verbs: `pool create`, `pool import`,
//! `pool rename` (offline only), `pool recover`, `disk add`, `disk remove`,
//! `disk wipe`, and `disk rebind`.
//!
//! Every mutating verb runs a stateless anti-TOCTOU sequence via
//! [`ferraid_datapath::disk::planner`]: probe -> render `ActionPlan` ->
//! `--dry-run` or confirmation prompt -> re-probe & compare
//! fingerprint/seqno -> execute (while `pool_admin` holds `PoolLockGuard` on
//! `pool.lock` when a local pool GUID is known).

use std::fmt::Write as _;
use std::path::{Path, PathBuf};

use anyhow::Result;
use ferraid_core::meta::{ArrayMeta, ConfigPlacement, Guid, MemberRole};
use ferraid_proto::rpc::{ConfirmFlags, PlanAction, PoolCreateSpec};

use crate::cli::{PlanConfirmArgs, PlanConfirmOutcome, confirm_action_plan, guid_short, role_str};
use crate::output::CommandOutcome;
use crate::render::{config_placement_str, human_bytes};
use ferraid_control::admin::{pool_admin, pool_create};
use ferraid_datapath::disk::host_config::{lookup_host_pool, resolve_host_config_dirs};
use ferraid_datapath::disk::planner::{PlanCas, derive_offline_plan};
use ferraid_datapath::disk::pool_lock::resolve_run_dir;
use ferraid_datapath::disk::probe::ProbeOptions;
use ferraid_datapath::disk::select::{
    PoolSelectError, SelectPoolOptions, locate_pool_devices, select_pool,
};

enum OfflineConfirm {
    Proceed(Box<PlanCas>),
    DryRun(CommandOutcome),
}

/// Stateless offline `PreviewPlan -> confirm` guard returning
/// [`OfflineConfirm::Proceed`] with a [`PlanCas`] when execution should proceed,
/// or [`OfflineConfirm::DryRun`] carrying the envelope-ready plan preview.
///
/// The returned [`PlanCas`] is verified strictly under `PoolLockGuard` inside
/// `pool_admin` (or under exclusive target locks inside `pool_create`) before
/// mutating any disk or config replica (`P2-K7`).
fn plan_confirm_offline(
    action: PlanAction,
    extra_paths: Vec<PathBuf>,
    pool_guid: Option<Guid>,
    seqno: u64,
    parity_cover_hint: u64,
    confirm: ConfirmFlags,
    args: PlanConfirmArgs,
) -> Result<OfflineConfirm> {
    let preview = derive_offline_plan(&action, &extra_paths, seqno, pool_guid, parity_cover_hint)?;

    match confirm_action_plan(&preview.plan, &confirm, args)? {
        PlanConfirmOutcome::Proceed => Ok(OfflineConfirm::Proceed(Box::new(PlanCas::from_plan(
            action,
            extra_paths,
            pool_guid,
            &preview.plan,
            confirm,
        )))),
        PlanConfirmOutcome::DryRun(outcome) => Ok(OfflineConfirm::DryRun(outcome)),
    }
}

fn data_parity_cover_hint(meta: &ArrayMeta) -> u64 {
    meta.members_of(MemberRole::Data)
        .map(|m| m.usable_bytes)
        .max()
        .unwrap_or(0)
}

fn lookup_host_pool_hint(
    pool: &str,
    host_config_dirs: &[PathBuf],
) -> Result<(Option<Guid>, u64, u64)> {
    let Some(env) = lookup_host_pool(pool, host_config_dirs)? else {
        return Ok((None, 0, 0));
    };
    let pcover = data_parity_cover_hint(&env.meta);
    Ok((Some(env.meta.array_guid.as_guid()), env.seqno, pcover))
}

fn locate_offline_members(
    pool: &str,
    devices: &[PathBuf],
    scan_dir: Option<PathBuf>,
    host_config_dirs: &[PathBuf],
) -> Result<Vec<PathBuf>> {
    if !devices.is_empty() {
        return Ok(devices.to_vec());
    }
    let host_match = lookup_host_pool(pool, host_config_dirs)?;
    if let Some(ref env) = host_match
        && env.meta.config_placement == ConfigPlacement::Host
    {
        return Ok(Vec::new());
    }
    match locate_pool_devices(pool, devices, scan_dir.as_deref()) {
        Ok(paths) => Ok(paths),
        Err(e)
            if host_match.is_some()
                && matches!(
                    e.downcast_ref::<PoolSelectError>(),
                    Some(PoolSelectError::NotFound(_))
                ) =>
        {
            Ok(Vec::new())
        }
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
) -> Result<CommandOutcome> {
    let spec = PoolCreateSpec {
        pool: pool.to_string(),
        data: data.iter().map(|p| p.display().to_string()).collect(),
        parity: parity.iter().map(|p| p.display().to_string()).collect(),
        config_placement: opts.config_placement,
        intent_log_dir: opts
            .intent_log_dir
            .as_ref()
            .map(|p| p.display().to_string()),
        host_config_dirs: opts
            .host_config_dirs
            .iter()
            .map(|p| p.display().to_string())
            .collect(),
        granule_size: Some(granule_size),
        region_size: Some(region_size),
    };
    let confirm = ConfirmFlags {
        adopt: opts.data_init == pool_create::DataInitMode::Adopt,
        force: opts.force,
        confirm_pool: None,
    };

    let cas = match plan_confirm_offline(
        PlanAction::PoolCreate(spec),
        Vec::new(),
        None,
        0,
        0,
        confirm,
        plan_args,
    )? {
        OfflineConfirm::Proceed(cas) => cas,
        OfflineConfirm::DryRun(outcome) => return Ok(outcome),
    };

    let report = pool_create::format_pool_with_cas(
        pool,
        data,
        parity,
        granule_size,
        region_size,
        opts,
        Some(&cas),
    )?;
    let mut human = String::new();
    let _ = writeln!(human, "pool '{pool}' created:");
    let _ = writeln!(human, "  array guid: {}", report.array_guid);
    let _ = writeln!(
        human,
        "  placement:  {}",
        config_placement_str(report.config_placement)
    );
    for d in &report.disks {
        let role = role_str(d.role);
        let meta_desc = if d.meta_bytes == 0 {
            "0 bytes ferraid config metadata (zero-touch)".to_string()
        } else {
            format!("{} reserved for config partition", d.meta_bytes)
        };
        let _ = writeln!(
            human,
            "  {role} disk {} ({}): {} ({} usable bytes), {meta_desc}\n    guid {}",
            d.label,
            d.path.display(),
            human_bytes(d.usable_bytes),
            d.usable_bytes,
            d.guid
        );
    }
    let _ = writeln!(
        human,
        "  parity cover: {} ({} bytes)",
        human_bytes(report.parity_cover),
        report.parity_cover
    );
    let _ = writeln!(
        human,
        "  {} region(s) marked for initial parity sync (runs on first `ferraid up`)",
        report.regions_to_sync
    );
    if let Some(ref warn) = report.config_redundancy_warning {
        let _ = writeln!(human, "WARNING: {warn}");
    }
    CommandOutcome::ok(
        human,
        &serde_json::json!({
            "pool": pool,
            "array_guid": report.array_guid.to_hex(),
            "config_placement": config_placement_str(report.config_placement),
            "parity_cover": report.parity_cover,
            "regions_to_sync": report.regions_to_sync,
            "warning": report.config_redundancy_warning,
        }),
    )
}

// ---- `ferraid pool import` -------------------------------------------------

#[allow(clippy::too_many_arguments)]
pub fn cmd_pool_import(
    pool: &str,
    devices: &[PathBuf],
    scan_dir: Option<PathBuf>,
    trust_existing_parity: bool,
    rename: Option<&str>,
    force: bool,
    host_config_dirs: &[PathBuf],
    run_dir: Option<&Path>,
    plan_args: PlanConfirmArgs,
) -> Result<CommandOutcome> {
    let run_dir = resolve_run_dir(run_dir);
    let host_dirs = resolve_host_config_dirs(host_config_dirs);

    // Probe target on-disk replicas BEFORE planning so `pool import` builds a
    // non-vacuous ActionPlan with real GUID, seqno, replica fingerprints, and
    // parity resync impact (`P2-K7`).
    let selected = select_pool(
        pool,
        devices,
        &SelectPoolOptions {
            host_config_dirs: host_dirs,
            include_host_configs: false,
            reject_other_disk_pools: false,
            probe: ProbeOptions {
                skip_unreadable: devices.is_empty(),
                scan_dir: scan_dir.clone(),
                auto_scan_when_empty: true,
            },
        },
    )?;
    let mut replica_paths: Vec<PathBuf> = selected
        .disk_config_slices
        .iter()
        .map(|s| s.path.clone())
        .collect();
    replica_paths.sort();
    replica_paths.dedup();
    let pcover = data_parity_cover_hint(&selected.best_meta);
    let confirm = ConfirmFlags {
        force,
        ..Default::default()
    };

    let cas = match plan_confirm_offline(
        PlanAction::PoolImport {
            pool_or_guid: pool.to_string(),
            assume_clean: trust_existing_parity,
            rename: rename.map(str::to_string),
        },
        replica_paths,
        Some(selected.array_guid),
        selected.best_page.seqno,
        pcover,
        confirm,
        plan_args,
    )? {
        OfflineConfirm::Proceed(cas) => cas,
        OfflineConfirm::DryRun(outcome) => return Ok(outcome),
    };

    let rep = pool_admin::import_pool_with_cas(
        pool,
        devices,
        scan_dir.as_deref(),
        trust_existing_parity,
        rename,
        force,
        host_config_dirs,
        Some(&run_dir),
        Some(&cas),
    )?;
    let config_paths: Vec<String> = rep
        .config_paths
        .iter()
        .map(|p| p.display().to_string())
        .collect();
    let mut human = String::new();
    let _ = writeln!(
        human,
        "pool '{}' imported (guid {}, placement {}, config seqno {}):",
        rep.array_name,
        guid_short(rep.array_guid.short_hex(), plan_args.style),
        config_placement_str(rep.config_placement),
        rep.seqno
    );
    for path in &rep.config_paths {
        let _ = writeln!(human, "  local config: {}", path.display());
    }
    let _ = writeln!(
        human,
        "  locality:     {}",
        if rep.was_foreign {
            "foreign -> local"
        } else {
            "local-corrupt -> local (repaired with --force)"
        }
    );
    if rep.assumed_clean {
        let _ = writeln!(
            human,
            "  parity epoch: preserved (--trust-existing-parity); run `ferraid scrub {}` after \
             starting to verify parity consistency",
            rep.array_name
        );
    } else {
        let _ = writeln!(
            human,
            "  parity epoch: bumped on {} parity member(s) (first `ferraid up` will run a full \
             parity resync to fence any stale parity)",
            rep.epochs_bumped
        );
    }
    CommandOutcome::ok(
        human,
        &serde_json::json!({
            "pool": rep.array_name,
            "array_guid": rep.array_guid.to_hex(),
            "config_seqno": rep.seqno,
            "was_foreign": rep.was_foreign,
            "assumed_clean": rep.assumed_clean,
            "epochs_bumped": rep.epochs_bumped,
            "config_paths": config_paths,
        }),
    )
}

// ---- `ferraid pool rename` (offline only) ----------------------------------

#[allow(clippy::too_many_arguments)]
pub fn cmd_pool_rename(
    pool: &str,
    new_name: &str,
    devices: &[PathBuf],
    scan_dir: Option<PathBuf>,
    run_dir: Option<&Path>,
    host_config_dirs: &[PathBuf],
    plan_args: PlanConfirmArgs,
) -> Result<CommandOutcome> {
    let run_dir = resolve_run_dir(run_dir);
    let (guid, seqno, pcover) = lookup_host_pool_hint(pool, host_config_dirs)?;
    let members = locate_offline_members(pool, devices, scan_dir, host_config_dirs)?;

    let cas = match plan_confirm_offline(
        PlanAction::PoolRename {
            pool: pool.to_string(),
            new_name: new_name.to_string(),
        },
        members.clone(),
        guid,
        seqno,
        pcover,
        ConfirmFlags::default(),
        plan_args,
    )? {
        OfflineConfirm::Proceed(cas) => cas,
        OfflineConfirm::DryRun(outcome) => return Ok(outcome),
    };
    let rep = pool_admin::rename_pool_offline_with_cas(
        pool,
        new_name,
        &members,
        host_config_dirs,
        Some(&run_dir),
        Some(&cas),
    )?;
    let human = format!(
        "pool '{}' renamed to '{}' (guid {}, config seqno {})",
        rep.old_name,
        rep.new_name,
        guid_short(rep.array_guid.short_hex(), plan_args.style),
        rep.seqno
    );
    CommandOutcome::ok(
        human,
        &serde_json::json!({
            "mode": "offline",
            "old_name": rep.old_name,
            "new_name": rep.new_name,
            "array_guid": rep.array_guid.to_hex(),
            "config_seqno": rep.seqno,
        }),
    )
}

// ---- `ferraid pool recover` ------------------------------------------------

pub fn cmd_pool_recover(
    pool: &str,
    devices: &[PathBuf],
    scan_dir: Option<PathBuf>,
    run_dir: Option<&Path>,
    host_config_dirs: &[PathBuf],
    plan_args: PlanConfirmArgs,
) -> Result<CommandOutcome> {
    let run_dir = resolve_run_dir(run_dir);
    let (guid, seqno, pcover) = lookup_host_pool_hint(pool, host_config_dirs)?;
    let members = locate_offline_members(pool, devices, scan_dir, host_config_dirs)?;

    let cas = match plan_confirm_offline(
        PlanAction::PoolRecover {
            pool: pool.to_string(),
        },
        members.clone(),
        guid,
        seqno,
        pcover,
        ConfirmFlags::default(),
        plan_args,
    )? {
        OfflineConfirm::Proceed(cas) => cas,
        OfflineConfirm::DryRun(outcome) => return Ok(outcome),
    };

    let rep = pool_admin::recover_pool_offline_with_cas(
        pool,
        &members,
        host_config_dirs,
        Some(&run_dir),
        Some(&cas),
    )?;
    let human = format!(
        "pool '{}' config mirror recovered ({} -> seqno {}, {} replica(s) synced)",
        rep.array_name, rep.prev_seqno, rep.new_seqno, rep.replicas_synced
    );
    CommandOutcome::ok(
        human,
        &serde_json::json!({
            "pool": rep.array_name,
            "array_guid": rep.array_guid.to_hex(),
            "prev_seqno": rep.prev_seqno,
            "config_seqno": rep.new_seqno,
            "replicas_synced": rep.replicas_synced,
        }),
    )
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
) -> Result<CommandOutcome> {
    let run_dir = resolve_run_dir(run_dir);
    let (guid, seqno, pcover) = lookup_host_pool_hint(pool, &opts.host_config_dirs)?;
    let members = locate_offline_members(pool, devices, scan_dir, &opts.host_config_dirs)?;
    let confirm = ConfirmFlags {
        adopt: opts.data_init == pool_create::DataInitMode::Adopt,
        force: opts.force,
        confirm_pool: None,
    };

    let cas = match plan_confirm_offline(
        PlanAction::DiskAdd {
            pool: pool.to_string(),
            devices: data.iter().map(|p| p.display().to_string()).collect(),
        },
        members.clone(),
        guid,
        seqno,
        pcover,
        confirm,
        plan_args,
    )? {
        OfflineConfirm::Proceed(cas) => cas,
        OfflineConfirm::DryRun(outcome) => return Ok(outcome),
    };

    let mut eff_opts = opts.clone();
    if eff_opts.run_dir.is_none() {
        eff_opts.run_dir = Some(run_dir);
    }
    let report = pool_admin::add_data_disks_with_cas(pool, &members, data, &eff_opts, Some(&cas))?;
    let added: Vec<_> = report
        .added
        .iter()
        .map(|(label, mguid, path)| {
            serde_json::json!({
                "label": label,
                "guid": mguid.to_hex(),
                "path": path.display().to_string(),
            })
        })
        .collect();
    let mut human = String::new();
    let _ = writeln!(
        human,
        "pool '{pool}' grown (config seqno {}):",
        report.seqno
    );
    for (label, mguid, path) in &report.added {
        let _ = writeln!(
            human,
            "  added data disk {} ({}): guid {}",
            label,
            path.display(),
            mguid
        );
    }
    let _ = writeln!(
        human,
        "  {} parity disk(s) marked ALL-DIRTY ({} regions each)",
        report.parity_marked, report.regions_to_sync
    );
    let _ = writeln!(
        human,
        "NOTE: adding a data disk changes the array geometry, so ALL existing parity is \
         now invalid. The next `ferraid up` runs a FULL parity resync before serving IO."
    );
    CommandOutcome::ok(
        human,
        &serde_json::json!({
            "pool": pool,
            "config_seqno": report.seqno,
            "added": added,
            "parity_marked": report.parity_marked,
            "regions_to_sync": report.regions_to_sync,
        }),
    )
}

// ---- `ferraid disk remove` -------------------------------------------------

fn format_disk_remove_outcome<W: std::io::Write>(
    pool: &str,
    report: &pool_admin::RemoveReport,
    wipe: bool,
    style: crate::render::RenderStyle,
    stderr: &mut W,
) -> Result<CommandOutcome> {
    let wipe_errors: Vec<serde_json::Value> = report
        .wipe_errors
        .iter()
        .map(|(p, e)| {
            serde_json::json!({
                "path": p.display().to_string(),
                "error": e,
            })
        })
        .collect();
    let mut human = String::new();
    let _ = writeln!(
        human,
        "pool '{pool}': removed {} member {} (guid {}, config seqno {})",
        role_str(report.removed.role()),
        report.removed.label(),
        guid_short(report.removed.part_uuid.short_hex(), style),
        report.seqno
    );
    if report.wiped {
        let _ = writeln!(
            human,
            "  ferraid metadata on removed member wiped ({} device(s))",
            report.wiped_paths.len()
        );
    } else if wipe && report.wipe_errors.is_empty() {
        let _ = writeln!(
            human,
            "  no ferraid metadata found on removed member to wipe"
        );
    } else if !wipe && report.removed.has_config() {
        let _ = writeln!(
            human,
            "NOTE: the removed disk still carries a stale ferraid Partition 2 config replica. \
             Run `ferraid disk wipe` before reusing it elsewhere."
        );
    }
    if !report.wipe_errors.is_empty() {
        let _ = writeln!(
            stderr,
            "WARNING: member removal committed, but wiping metadata failed on {} device(s):",
            report.wipe_errors.len()
        );
        for (path, err) in &report.wipe_errors {
            let _ = writeln!(stderr, "  {}: {err}", path.display());
        }
    }
    if report.parity_resync {
        let _ = writeln!(
            human,
            "NOTE: removing a member changes the array geometry; the next `ferraid up` runs a \
             FULL parity resync before serving IO."
        );
    }
    CommandOutcome::ok(
        human,
        &serde_json::json!({
            "pool": pool,
            "config_seqno": report.seqno,
            "removed": {
                "label": report.removed.label(),
                "guid": report.removed.part_uuid.to_hex(),
                "role": role_str(report.removed.role()),
            },
            "wiped": report.wiped,
            "wiped_paths": report.wiped_paths,
            "wipe_errors": wipe_errors,
            "parity_resync": report.parity_resync,
        }),
    )
}

#[allow(clippy::too_many_arguments)]
pub fn cmd_disk_remove(
    pool: &str,
    disk: &str,
    devices: &[PathBuf],
    scan_dir: Option<PathBuf>,
    wipe: bool,
    run_dir: Option<&Path>,
    opts: &pool_admin::RemoveOptions,
    plan_args: PlanConfirmArgs,
) -> Result<CommandOutcome> {
    let run_dir = resolve_run_dir(run_dir);
    let (guid, seqno, pcover) = lookup_host_pool_hint(pool, &opts.host_config_dirs)?;
    let members = locate_offline_members(pool, devices, scan_dir, &opts.host_config_dirs)?;

    let cas = match plan_confirm_offline(
        PlanAction::DiskRemove {
            pool: pool.to_string(),
            disk: disk.to_string(),
            wipe,
        },
        members.clone(),
        guid,
        seqno,
        pcover,
        ConfirmFlags::default(),
        plan_args,
    )? {
        OfflineConfirm::Proceed(cas) => cas,
        OfflineConfirm::DryRun(outcome) => return Ok(outcome),
    };

    let mut eff_opts = opts.clone();
    if eff_opts.run_dir.is_none() {
        eff_opts.run_dir = Some(run_dir);
    }
    let report =
        pool_admin::remove_disk_with_cas(pool, &members, disk, wipe, &eff_opts, Some(&cas))?;
    let mut stderr = std::io::stderr();
    format_disk_remove_outcome(pool, &report, wipe, plan_args.style, &mut stderr)
}

// ---- `ferraid disk wipe` ---------------------------------------------------

pub fn cmd_disk_wipe(
    devices: &[PathBuf],
    confirm_pool: &str,
    force: bool,
    run_dir: Option<&Path>,
    host_config_dirs: &[PathBuf],
    plan_args: PlanConfirmArgs,
) -> Result<CommandOutcome> {
    let run_dir = resolve_run_dir(run_dir);
    let (guid, seqno, pcover) = lookup_host_pool_hint(confirm_pool, host_config_dirs)?;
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

    let cas = match plan_confirm_offline(
        PlanAction::DiskWipe {
            devices: devices.iter().map(|p| p.display().to_string()).collect(),
        },
        Vec::new(),
        guid,
        seqno,
        pcover,
        confirm,
        plan_args,
    )? {
        OfflineConfirm::Proceed(cas) => cas,
        OfflineConfirm::DryRun(outcome) => return Ok(outcome),
    };

    let rep = pool_admin::wipe_devices_for_pool_with_cas(
        devices,
        confirm_pool,
        host_config_dirs,
        Some(&run_dir),
        Some(&cas),
    )?;
    let wiped_devices: Vec<String> = rep
        .wiped_devices
        .iter()
        .map(|p| p.display().to_string())
        .collect();
    let mut human = String::new();
    let _ = writeln!(
        human,
        "wiped ferraid metadata for pool '{}' (guid {}) from {} device(s):",
        rep.pool_name,
        guid_short(rep.pool_guid.short_hex(), plan_args.style),
        rep.wiped_devices.len()
    );
    for p in &rep.wiped_devices {
        let _ = writeln!(human, "  {}", p.display());
    }
    CommandOutcome::ok(
        human,
        &serde_json::json!({
            "pool": rep.pool_name,
            "array_guid": rep.pool_guid.to_hex(),
            "wiped_devices": wiped_devices,
        }),
    )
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
    host_config_dirs: &[PathBuf],
    plan_args: PlanConfirmArgs,
) -> Result<CommandOutcome> {
    let run_dir = resolve_run_dir(run_dir);
    let (guid, seqno, pcover) = lookup_host_pool_hint(pool, host_config_dirs)?;
    let confirm = ConfirmFlags {
        force,
        ..Default::default()
    };

    let cas = match plan_confirm_offline(
        PlanAction::DiskRebind {
            pool: pool.to_string(),
            disk: disk.to_string(),
            dev: dev.display().to_string(),
        },
        member_devices.to_vec(),
        guid,
        seqno,
        pcover,
        confirm,
        plan_args,
    )? {
        OfflineConfirm::Proceed(cas) => cas,
        OfflineConfirm::DryRun(outcome) => return Ok(outcome),
    };

    let maps = vec![(disk.to_string(), dev.to_path_buf())];
    let rep = pool_admin::rebind_disks_with_cas(
        pool,
        member_devices,
        &maps,
        host_config_dirs,
        force,
        Some(&run_dir),
        Some(&cas),
    )?;
    let rebound: Vec<_> = rep
        .rebound
        .iter()
        .map(|(label, mguid, path)| {
            serde_json::json!({
                "label": label,
                "guid": mguid.to_hex(),
                "path": path.display().to_string(),
            })
        })
        .collect();
    let mut human = String::new();
    let _ = writeln!(
        human,
        "pool '{}' rebound {} member(s) (guid {}, config seqno {}):",
        rep.array_name,
        rep.rebound.len(),
        guid_short(rep.array_guid.short_hex(), plan_args.style),
        rep.seqno
    );
    for (name, mguid, path) in &rep.rebound {
        let _ = writeln!(
            human,
            "  {name} (guid {}) -> {}",
            guid_short(mguid.short_hex(), plan_args.style),
            path.display()
        );
    }
    CommandOutcome::ok(
        human,
        &serde_json::json!({
            "pool": rep.array_name,
            "array_guid": rep.array_guid.to_hex(),
            "config_seqno": rep.seqno,
            "rebound": rebound,
        }),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::render::RenderStyle;
    use crate::test_support::{make_disk, make_gpt_disk, tempdir};
    use ferraid_datapath::disk::host_config::scan_host_configs;
    use ferraid_datapath::disk::member_format::find_member_gpt_layout;
    use ferraid_datapath::disk::planner::{PlanError, verify_stateless_plan};
    use ferraid_proto::rpc::ConflictReason;

    #[test]
    fn offline_rename_plans_use_stateless_xxh3_fingerprint_and_seqno() {
        let guid = Some(Guid([0x9a; 16]));

        let p_act = PlanAction::PoolRename {
            pool: "tank".into(),
            new_name: "vault".into(),
        };
        let p_plan = derive_offline_plan(&p_act, &[], 7, guid, 0).unwrap().plan;
        assert_eq!(p_plan.config_seqno, 7);
        assert_eq!(p_plan.target_fingerprint.len(), 32);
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
            Err(PlanError::StalePlan(ConflictReason::StalePlan { .. }))
        ));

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
    }

    #[test]
    fn pool_rename_refuses_when_daemon_is_running() {
        use ferraid_datapath::disk::pool_lock::{
            PoolLockGuard, RuntimeMeta, meta_json_path, pool_lock_path, write_runtime_meta,
        };
        use ferraid_proto::rpc::PROTOCOL_VERSION;

        let dir = tempdir();
        let run_dir = dir.path().join("run");
        let host_dir = dir.path().join("host");
        std::fs::create_dir_all(&run_dir).unwrap();
        std::fs::create_dir_all(&host_dir).unwrap();

        let d0 = dir.path().join("d0.img");
        let p0 = dir.path().join("p0.img");
        make_disk(&d0, 8 << 20);
        make_disk(&p0, 8 << 20);

        let report = pool_create::format_pool_with_options(
            "livepool",
            std::slice::from_ref(&d0),
            std::slice::from_ref(&p0),
            4096,
            65536,
            &pool_create::CreateOptions {
                config_placement: ConfigPlacement::Host,
                host_config_dirs: vec![host_dir.clone()],
                intent_log_dir: Some(dir.path().join("intent")),
                ..Default::default()
            },
        )
        .unwrap();
        let guid = report.array_guid;

        let lock_guard = PoolLockGuard::acquire(&pool_lock_path(&run_dir, guid)).unwrap();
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

        let err = cmd_pool_rename(
            "livepool",
            "newname",
            &[],
            None,
            Some(&run_dir),
            std::slice::from_ref(&host_dir),
            PlanConfirmArgs {
                dry_run: false,
                yes: true,
                json: false,
                style: RenderStyle::PLAIN,
            },
        )
        .unwrap_err();
        assert_eq!(
            ferraid_control::control::pool_service::classify_error_exit(&err),
            ferraid_control::control::errors::ExitClass::Conflict.code()
        );
        assert!(format!("{err:#}").contains("already locked"));

        drop(lock_guard);
    }

    #[test]
    fn offline_mutating_commands_execute_cleanly_with_yes_and_json() {
        let dir = tempdir();
        let run_dir = dir.path().join("run");
        let host_dir = dir.path().join("var");
        std::fs::create_dir_all(&run_dir).unwrap();
        std::fs::create_dir_all(&host_dir).unwrap();

        let d0 = dir.path().join("d0.img");
        let d1 = dir.path().join("d1.img");
        let p0 = dir.path().join("p0.img");
        let p1 = dir.path().join("p1.img");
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
            config_placement: ConfigPlacement::All,
            data_init: pool_create::DataInitMode::Fresh,
            host_config_dirs: vec![host_dir.clone()],
            ..Default::default()
        };

        let create_out = cmd_pool_create(
            "alpha",
            std::slice::from_ref(&d0),
            &[p0.clone(), p1.clone()],
            4096,
            64 << 10,
            &create_opts,
            json_yes,
        )
        .unwrap();
        assert_eq!(create_out.exit_code(), 0);
        let mut create_human = Vec::new();
        assert_eq!(
            crate::output::emit_outcome(&create_out, false, &mut create_human).unwrap(),
            0
        );
        let create_txt = String::from_utf8(create_human).unwrap();
        assert!(
            create_txt.contains("MiB (") && create_txt.contains(" usable bytes)"),
            "pool create must format human-readable usable bytes:\n{create_txt}"
        );
        assert!(
            create_txt.contains("parity cover: ") && create_txt.contains(" MiB ("),
            "pool create must format human-readable parity cover:\n{create_txt}"
        );

        let devs_3 = vec![d0.clone(), p0.clone(), p1.clone()];
        assert_eq!(
            cmd_pool_rename(
                "alpha",
                "beta",
                &devs_3,
                None,
                Some(&run_dir),
                std::slice::from_ref(&host_dir),
                json_yes,
            )
            .unwrap()
            .exit_code(),
            0
        );
        assert_eq!(
            cmd_pool_recover(
                "beta",
                &devs_3,
                None,
                Some(&run_dir),
                std::slice::from_ref(&host_dir),
                json_yes,
            )
            .unwrap()
            .exit_code(),
            0
        );
        assert_eq!(
            cmd_disk_add(
                "beta",
                std::slice::from_ref(&d1),
                &devs_3,
                None,
                Some(&run_dir),
                &pool_admin::AddOptions {
                    host_config_dirs: vec![host_dir.clone()],
                    ..Default::default()
                },
                json_yes,
            )
            .unwrap()
            .exit_code(),
            0
        );

        let devs_4 = vec![d0.clone(), d1.clone(), p0.clone(), p1.clone()];
        assert_eq!(
            cmd_disk_remove(
                "beta",
                "parity-1",
                &devs_4,
                None,
                false,
                Some(&run_dir),
                &pool_admin::RemoveOptions {
                    host_config_dirs: vec![host_dir.clone()],
                    ..Default::default()
                },
                json_yes,
            )
            .unwrap()
            .exit_code(),
            0
        );
        assert_eq!(
            cmd_disk_wipe(
                std::slice::from_ref(&p1),
                "beta",
                false,
                Some(&run_dir),
                std::slice::from_ref(&host_dir),
                json_yes,
            )
            .unwrap()
            .exit_code(),
            0
        );
    }

    #[test]
    fn disk_remove_wipe_formats_no_metadata_and_wipe_errors_warning() {
        let dir = tempdir();
        let run_dir = dir.path().join("run");
        let host_dir = dir.path().join("var");
        std::fs::create_dir_all(&run_dir).unwrap();
        std::fs::create_dir_all(&host_dir).unwrap();

        let d0 = dir.path().join("d0.img");
        let p0 = dir.path().join("p0.img");
        let p1 = dir.path().join("p1.img");
        for p in [&d0, &p0, &p1] {
            make_disk(p, 20 << 20);
        }
        pool_create::format_pool_with_options(
            "hostrm",
            std::slice::from_ref(&d0),
            &[p0.clone(), p1.clone()],
            4096,
            64 << 10,
            &pool_create::CreateOptions {
                config_placement: ConfigPlacement::Host,
                data_init: pool_create::DataInitMode::Fresh,
                host_config_dirs: vec![host_dir.clone()],
                ..Default::default()
            },
        )
        .unwrap();

        let json_yes = PlanConfirmArgs {
            dry_run: false,
            yes: true,
            json: true,
            style: RenderStyle::PLAIN,
        };
        let devs = vec![d0.clone(), p0.clone(), p1.clone()];
        let out = cmd_disk_remove(
            "hostrm",
            "parity-1",
            &devs,
            None,
            true,
            Some(&run_dir),
            &pool_admin::RemoveOptions {
                host_config_dirs: vec![host_dir],
                ..Default::default()
            },
            json_yes,
        )
        .unwrap();
        let mut human_buf = Vec::new();
        assert_eq!(
            crate::output::emit_outcome(&out, false, &mut human_buf).unwrap(),
            0
        );
        let human_s = String::from_utf8(human_buf).unwrap();
        assert!(
            human_s.contains("no ferraid metadata found on removed member to wipe"),
            "got:\n{human_s}"
        );
        let mut json_buf = Vec::new();
        assert_eq!(
            crate::output::emit_outcome(&out, true, &mut json_buf).unwrap(),
            0
        );
        let env: serde_json::Value = serde_json::from_slice(&json_buf).unwrap();
        assert_eq!(env["data"]["wiped"], false);
        assert_eq!(env["data"]["wipe_errors"].as_array().unwrap().len(), 0);

        // Non-empty `wipe_errors` prints warning to stderr and serializes `wipe_errors` in JSON.
        let removed = ferraid_core::meta::MemberMeta::new_parity(
            ferraid_core::meta::PayloadPartUuid::try_from(Guid([0x33; 16])).unwrap(),
            ferraid_core::parity::ParityKind::Q,
            ferraid_core::meta::MemberState::Ok,
            16 << 20,
            0,
            None,
            None,
        );
        let err_report = pool_admin::RemoveReport {
            removed,
            parity_resync: true,
            seqno: 7,
            config_placement: ConfigPlacement::All,
            wiped: false,
            wiped_paths: Vec::new(),
            wipe_errors: vec![(PathBuf::from("/dev/fake-p1"), "simulated EIO".into())],
        };
        let mut stderr_buf = Vec::new();
        let err_out = format_disk_remove_outcome(
            "hostrm",
            &err_report,
            true,
            RenderStyle::PLAIN,
            &mut stderr_buf,
        )
        .unwrap();
        let stderr_s = String::from_utf8(stderr_buf).unwrap();
        assert!(
            stderr_s.contains(
                "WARNING: member removal committed, but wiping metadata failed on 1 device(s):"
            ) && stderr_s.contains("/dev/fake-p1: simulated EIO"),
            "got stderr:\n{stderr_s}"
        );
        let mut err_human = Vec::new();
        assert_eq!(
            crate::output::emit_outcome(&err_out, false, &mut err_human).unwrap(),
            0
        );
        assert!(
            !String::from_utf8(err_human)
                .unwrap()
                .contains("no ferraid metadata found"),
            "wipe_errors must suppress the 'no ferraid metadata found' message"
        );
        let mut err_json = Vec::new();
        assert_eq!(
            crate::output::emit_outcome(&err_out, true, &mut err_json).unwrap(),
            0
        );
        let err_env: serde_json::Value = serde_json::from_slice(&err_json).unwrap();
        assert_eq!(err_env["data"]["wipe_errors"][0]["path"], "/dev/fake-p1");
        assert_eq!(err_env["data"]["wipe_errors"][0]["error"], "simulated EIO");
        assert_eq!(err_env["data"]["parity_resync"], true);
    }

    #[test]
    fn disk_wipe_unregistered_pool_requires_explicit_force_flag() {
        let dir = tempdir();
        let run_dir = dir.path().join("run");
        let orig_host = dir.path().join("orig_var");
        let empty_host = dir.path().join("empty_var");
        std::fs::create_dir_all(&run_dir).unwrap();
        std::fs::create_dir_all(&orig_host).unwrap();
        std::fs::create_dir_all(&empty_host).unwrap();

        let d0 = dir.path().join("d0.img");
        let p0 = dir.path().join("p0.img");
        make_disk(&d0, 20 << 20);
        make_disk(&p0, 20 << 20);

        let created = pool_create::format_pool_with_options(
            "foreignpool",
            std::slice::from_ref(&d0),
            std::slice::from_ref(&p0),
            4096,
            64 << 10,
            &pool_create::CreateOptions {
                config_placement: ConfigPlacement::All,
                data_init: pool_create::DataInitMode::Fresh,
                host_config_dirs: vec![orig_host],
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
                std::slice::from_ref(&empty_host),
                dry_args,
            )
            .unwrap()
            .exit_code(),
            0
        );

        // 2. Without `--force`, unregistered/foreign pool wipe MUST be rejected.
        let err = cmd_disk_wipe(
            std::slice::from_ref(&p0),
            guid_prefix,
            false,
            Some(&run_dir),
            std::slice::from_ref(&empty_host),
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
                std::slice::from_ref(&empty_host),
                exec_args,
            )
            .unwrap()
            .exit_code(),
            0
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

        // 1. `--dry-run` exits 0 without importing into `host_config_dirs`, then
        //    human `--yes` imports the foreign pool and bumps parity epoch 0 -> 1.
        {
            let dir = tempdir();
            let run_dir = dir.path().join("run");
            let orig_host = dir.path().join("orig_host");
            let local_host = dir.path().join("local_host");
            std::fs::create_dir_all(&run_dir).unwrap();
            std::fs::create_dir_all(&orig_host).unwrap();
            std::fs::create_dir_all(&local_host).unwrap();

            let d0 = dir.path().join("d0.img");
            let p0 = dir.path().join("p0.img");
            make_disk(&d0, 20 << 20);
            make_disk(&p0, 20 << 20);
            let created = pool_create::format_pool_with_options(
                "imp_human",
                std::slice::from_ref(&d0),
                std::slice::from_ref(&p0),
                4096,
                64 << 10,
                &pool_create::CreateOptions {
                    config_placement: ConfigPlacement::All,
                    data_init: pool_create::DataInitMode::Fresh,
                    host_config_dirs: vec![orig_host],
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
                    None,
                    false,
                    std::slice::from_ref(&local_host),
                    Some(&run_dir),
                    dry_args,
                )
                .unwrap()
                .exit_code(),
                0
            );
            assert!(
                scan_host_configs(&local_host).is_empty(),
                "dry-run must not persist host config"
            );

            let outcome = cmd_pool_import(
                "imp_human",
                &devs,
                None,
                false,
                None,
                false,
                std::slice::from_ref(&local_host),
                Some(&run_dir),
                human_yes,
            )
            .unwrap();
            let mut out = Vec::new();
            assert_eq!(
                crate::output::emit_outcome(&outcome, false, &mut out).unwrap(),
                0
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
            assert_eq!(env.meta.array_guid.as_guid(), created.array_guid);
            assert!(env.seqno > 1);
            let parity_epoch = env
                .meta
                .members_of(MemberRole::Parity)
                .next()
                .unwrap()
                .parity_epoch();
            assert_eq!(parity_epoch, 1);
        }

        // 2. `--json --trust-existing-parity` preserves epoch and reports
        //    `was_foreign == true`, `assumed_clean == true`, and persists config.
        {
            let dir = tempdir();
            let run_dir = dir.path().join("run");
            let orig_host = dir.path().join("orig_host");
            let local_host = dir.path().join("local_host");
            std::fs::create_dir_all(&run_dir).unwrap();
            std::fs::create_dir_all(&orig_host).unwrap();
            std::fs::create_dir_all(&local_host).unwrap();

            let d0 = dir.path().join("d0.img");
            let p0 = dir.path().join("p0.img");
            make_disk(&d0, 20 << 20);
            make_disk(&p0, 20 << 20);
            let created = pool_create::format_pool_with_options(
                "imp_trust",
                std::slice::from_ref(&d0),
                std::slice::from_ref(&p0),
                4096,
                64 << 10,
                &pool_create::CreateOptions {
                    config_placement: ConfigPlacement::All,
                    data_init: pool_create::DataInitMode::Fresh,
                    host_config_dirs: vec![orig_host],
                    ..Default::default()
                },
            )
            .unwrap();

            let outcome = cmd_pool_import(
                "imp_trust",
                &[d0, p0],
                None,
                true,
                None,
                false,
                std::slice::from_ref(&local_host),
                Some(&run_dir),
                json_yes,
            )
            .unwrap();
            let mut out = Vec::new();
            assert_eq!(
                crate::output::emit_outcome(&outcome, true, &mut out).unwrap(),
                0
            );
            let env: serde_json::Value = serde_json::from_slice(&out).unwrap();
            assert_eq!(env["status"], "ok");
            assert_eq!(env["exit_code"], 0);
            let v = &env["data"];
            assert_eq!(v["pool"], "imp_trust");
            assert_eq!(v["array_guid"], created.array_guid.to_hex());
            assert_eq!(v["was_foreign"], true);
            assert_eq!(v["assumed_clean"], true);
            assert_eq!(v["epochs_bumped"], 0);

            let configs = scan_host_configs(&local_host);
            assert_eq!(configs.len(), 1);
            assert_eq!(configs[0].1.meta.array_guid.as_guid(), created.array_guid);
            assert_eq!(
                configs[0]
                    .1
                    .meta
                    .members_of(MemberRole::Parity)
                    .next()
                    .unwrap()
                    .parity_epoch(),
                0
            );
        }

        // 3. `--scan-dir` discovery without explicit `--device` args.
        {
            let dir = tempdir();
            let scan_dir = dir.path().join("scan");
            let run_dir = dir.path().join("run");
            let orig_host = dir.path().join("orig_host");
            let local_host = dir.path().join("local_host");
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
                    config_placement: ConfigPlacement::All,
                    data_init: pool_create::DataInitMode::Fresh,
                    host_config_dirs: vec![orig_host],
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
                    None,
                    false,
                    std::slice::from_ref(&local_host),
                    Some(&run_dir),
                    human_yes,
                )
                .unwrap()
                .exit_code(),
                0
            );

            let configs = scan_host_configs(&local_host);
            assert_eq!(configs.len(), 1);
            assert_eq!(configs[0].1.meta.array_guid.as_guid(), created.array_guid);
            assert_eq!(configs[0].1.meta.array_name, "imp_scan");
        }

        // 4. `--rename` and `--force` on a `LocalCorrupt` host config.img via CLI.
        {
            let dir = tempdir();
            let run_dir = dir.path().join("run");
            let orig_host = dir.path().join("orig_host");
            let local_host = dir.path().join("local_host");
            std::fs::create_dir_all(&run_dir).unwrap();
            std::fs::create_dir_all(&orig_host).unwrap();
            std::fs::create_dir_all(&local_host).unwrap();

            let d0 = dir.path().join("d0.img");
            let p0 = dir.path().join("p0.img");
            make_disk(&d0, 20 << 20);
            make_disk(&p0, 20 << 20);
            let created = pool_create::format_pool_with_options(
                "imp_corrupt",
                std::slice::from_ref(&d0),
                std::slice::from_ref(&p0),
                4096,
                64 << 10,
                &pool_create::CreateOptions {
                    config_placement: ConfigPlacement::All,
                    host_config_dirs: vec![orig_host],
                    ..Default::default()
                },
            )
            .unwrap();

            // Place a 0-byte `config.img` at the pool's host config path -> LocalCorrupt.
            let zero_cfg = local_host
                .join(created.array_guid.to_hex())
                .join("config.img");
            std::fs::create_dir_all(zero_cfg.parent().unwrap()).unwrap();
            std::fs::write(&zero_cfg, b"").unwrap();

            let devs = vec![d0, p0];
            assert!(
                cmd_pool_import(
                    "imp_corrupt",
                    &devs,
                    None,
                    false,
                    Some("imp_renamed"),
                    false,
                    std::slice::from_ref(&local_host),
                    Some(&run_dir),
                    human_yes,
                )
                .is_err(),
                "LocalCorrupt import without --force must fail"
            );

            let outcome = cmd_pool_import(
                "imp_corrupt",
                &devs,
                None,
                false,
                Some("imp_renamed"),
                true,
                std::slice::from_ref(&local_host),
                Some(&run_dir),
                human_yes,
            )
            .unwrap();
            let mut out = Vec::new();
            assert_eq!(
                crate::output::emit_outcome(&outcome, false, &mut out).unwrap(),
                0
            );
            let out_s = String::from_utf8(out).unwrap();
            assert!(out_s.contains("imp_renamed"), "got:\n{out_s}");
            assert!(out_s.contains("local-corrupt -> local"), "got:\n{out_s}");
            let configs = scan_host_configs(&local_host);
            assert_eq!(configs.len(), 1);
            assert_eq!(configs[0].1.meta.array_name, "imp_renamed");
        }
    }

    #[test]
    fn cmd_disk_rebind_external_dry_run_human_and_json() {
        let dir = tempdir();
        let run_dir = dir.path().join("run");
        let host_dir = dir.path().join("var");
        std::fs::create_dir_all(&run_dir).unwrap();
        std::fs::create_dir_all(&host_dir).unwrap();

        let d0 = dir.path().join("d0.img");
        let p0 = dir.path().join("p0.img");
        let d0_new = dir.path().join("d0_new.img");
        let d0_new2 = dir.path().join("d0_new2.img");
        make_gpt_disk(&d0, 8 << 20, "d0");
        make_disk(&p0, 8 << 20);
        make_gpt_disk(&d0_new, 8 << 20, "d0_new");
        make_gpt_disk(&d0_new2, 8 << 20, "d0_new2");
        let d0_orig_p1 = find_member_gpt_layout(&d0)
            .unwrap()
            .unwrap()
            .payload_part_uuid
            .as_guid();
        let d0_new_p1 = find_member_gpt_layout(&d0_new)
            .unwrap()
            .unwrap()
            .payload_part_uuid
            .as_guid();
        let d0_new2_p1 = find_member_gpt_layout(&d0_new2)
            .unwrap()
            .unwrap()
            .payload_part_uuid
            .as_guid();

        let created = pool_create::format_pool_with_options(
            "extrebind",
            std::slice::from_ref(&d0),
            std::slice::from_ref(&p0),
            4096,
            64 << 10,
            &pool_create::CreateOptions {
                config_placement: ConfigPlacement::Host,
                data_init: pool_create::DataInitMode::Adopt,
                host_config_dirs: vec![host_dir.clone()],
                ..Default::default()
            },
        )
        .unwrap();
        let d0_guid = created.disks[0].guid;
        assert_eq!(d0_guid, d0_orig_p1);

        let initial_cfgs = scan_host_configs(&host_dir);
        assert_eq!(initial_cfgs.len(), 1);
        assert_eq!(initial_cfgs[0].1.seqno, 1);

        let new_canon = std::fs::canonicalize(&d0_new).unwrap();
        let new2_canon = std::fs::canonicalize(&d0_new2).unwrap();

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
                "data-0",
                &d0_new,
                &[],
                false,
                Some(&run_dir),
                std::slice::from_ref(&host_dir),
                dry_args,
            )
            .unwrap()
            .exit_code(),
            0
        );
        let after_dry = scan_host_configs(&host_dir);
        assert_eq!(after_dry[0].1.seqno, 1);
        assert_eq!(
            after_dry[0]
                .1
                .meta
                .member(ferraid_core::meta::PayloadPartUuid::try_from(d0_guid).unwrap())
                .unwrap()
                .part_uuid
                .as_guid(),
            d0_orig_p1
        );

        // 2. Human `--yes` increments seqno and binds the new backing disk.
        let outcome = cmd_disk_rebind(
            "extrebind",
            "data-0",
            &d0_new,
            &[],
            false,
            Some(&run_dir),
            std::slice::from_ref(&host_dir),
            human_yes,
        )
        .unwrap();
        let mut out = Vec::new();
        assert_eq!(
            crate::output::emit_outcome(&outcome, false, &mut out).unwrap(),
            0
        );
        let out_s = String::from_utf8(out).unwrap();
        assert!(out_s.contains("rebound 1 member(s)"), "got:\n{out_s}");
        assert!(
            out_s.contains(&d0_new.display().to_string()),
            "got:\n{out_s}"
        );

        let after_human = scan_host_configs(&host_dir);
        assert_eq!(after_human[0].1.seqno, 2);
        assert!(
            after_human[0]
                .1
                .meta
                .member(ferraid_core::meta::PayloadPartUuid::try_from(d0_new_p1).unwrap())
                .is_some()
        );
        let lp = pool_admin::open_pool_in(
            "extrebind",
            &[d0_new.clone(), p0.clone()],
            std::slice::from_ref(&host_dir),
        )
        .unwrap();
        assert_eq!(lp.disks.get(&d0_new_p1).unwrap().path, new_canon);
        drop(lp);

        // 3. `--json --yes` after moving again increments seqno to 3 and
        //    emits valid JSON + opens cleanly via the second rebound disk.
        let outcome_json = cmd_disk_rebind(
            "extrebind",
            "data-0",
            &d0_new2,
            &[],
            false,
            Some(&run_dir),
            std::slice::from_ref(&host_dir),
            json_yes,
        )
        .unwrap();
        let mut json_out = Vec::new();
        assert_eq!(
            crate::output::emit_outcome(&outcome_json, true, &mut json_out).unwrap(),
            0
        );
        let env: serde_json::Value = serde_json::from_slice(&json_out).unwrap();
        assert_eq!(env["status"], "ok");
        assert_eq!(env["exit_code"], 0);
        let v = &env["data"];
        assert_eq!(v["pool"], "extrebind");
        assert_eq!(v["array_guid"], created.array_guid.to_hex());
        assert_eq!(v["config_seqno"], 3);
        assert_eq!(v["rebound"][0]["label"], "data-0");
        assert_eq!(v["rebound"][0]["guid"], d0_new2_p1.to_hex());
        assert_eq!(v["rebound"][0]["path"], d0_new2.display().to_string());

        let after_json = scan_host_configs(&host_dir);
        assert_eq!(after_json[0].1.seqno, 3);
        let lp2 =
            pool_admin::open_pool_in("extrebind", &[d0_new2, p0], std::slice::from_ref(&host_dir))
                .unwrap();
        assert_eq!(lp2.disks.get(&d0_new2_p1).unwrap().path, new2_canon);
    }

    #[test]
    fn offline_import_plan_is_non_vacuous_and_rebind_and_discovery_propagate_errors() {
        use ferraid_datapath::disk::planner::{PlanError, verify_stateless_plan};
        use ferraid_proto::rpc::PlanImpact;

        let dir = tempdir();
        let run_dir = dir.path().join("run");
        let orig_host = dir.path().join("orig_host");
        let local_host = dir.path().join("local_host");
        std::fs::create_dir_all(&run_dir).unwrap();
        std::fs::create_dir_all(&orig_host).unwrap();
        std::fs::create_dir_all(&local_host).unwrap();

        let d0 = dir.path().join("d0.img");
        let p0 = dir.path().join("p0.img");
        make_disk(&d0, 20 << 20);
        make_disk(&p0, 20 << 20);
        let created = pool_create::format_pool_with_options(
            "imp_plan",
            std::slice::from_ref(&d0),
            std::slice::from_ref(&p0),
            4096,
            64 << 10,
            &pool_create::CreateOptions {
                config_placement: ConfigPlacement::All,
                host_config_dirs: vec![orig_host],
                ..Default::default()
            },
        )
        .unwrap();

        // 1. Probing foreign pool before `pool import` yields a REAL non-vacuous plan
        //    (non-zero seqno, real GUID, real FullParityResync impact, non-empty fingerprint).
        let selected = select_pool(
            "imp_plan",
            &[d0.clone(), p0.clone()],
            &SelectPoolOptions {
                host_config_dirs: vec![local_host.clone()],
                include_host_configs: false,
                reject_other_disk_pools: false,
                probe: ProbeOptions {
                    skip_unreadable: false,
                    scan_dir: None,
                    auto_scan_when_empty: false,
                },
            },
        )
        .unwrap();
        let mut replica_paths: Vec<PathBuf> = selected
            .disk_config_slices
            .iter()
            .map(|s| s.path.clone())
            .collect();
        replica_paths.sort();
        replica_paths.dedup();
        let derived = derive_offline_plan(
            &PlanAction::PoolImport {
                pool_or_guid: "imp_plan".into(),
                assume_clean: false,
                rename: None,
            },
            &replica_paths,
            selected.best_page.seqno,
            Some(selected.array_guid),
            data_parity_cover_hint(&selected.best_meta),
        )
        .unwrap();
        assert_eq!(selected.array_guid, created.array_guid);
        assert!(derived.plan.config_seqno >= 1);
        assert!(
            derived
                .plan
                .impacts
                .iter()
                .any(|i| matches!(i, PlanImpact::FullParityResync { bytes } if *bytes > 0)),
            "expected non-zero FullParityResync impact, got: {:?}",
            derived.plan.impacts
        );
        assert!(
            verify_stateless_plan(
                &derived.plan,
                &derived.plan.target_fingerprint,
                derived.plan.config_seqno,
                &ConfirmFlags::default(),
            )
            .is_ok()
        );

        // 2. `disk rebind` probes target before planning and rejects missing target cleanly.
        let rebind_err = cmd_disk_rebind(
            "imp_plan",
            "data-0",
            Path::new("/nonexistent/ferraid/rebind_dev"),
            &[],
            false,
            Some(&run_dir),
            std::slice::from_ref(&local_host),
            PlanConfirmArgs {
                dry_run: true,
                yes: false,
                json: false,
                style: RenderStyle::PLAIN,
            },
        )
        .unwrap_err();
        assert!(
            matches!(
                rebind_err.downcast_ref::<PlanError>(),
                Some(PlanError::InvalidAction(_))
            ),
            "expected PlanError::InvalidAction for missing rebind target, got: {rebind_err:#}"
        );

        // 3. Ambiguous host-pool match MUST propagate PoolSelectError::Ambiguous (never swallowed).
        let ambig_a = dir.path().join("ambig_a");
        let ambig_b = dir.path().join("ambig_b");
        std::fs::create_dir_all(&ambig_a).unwrap();
        std::fs::create_dir_all(&ambig_b).unwrap();
        for (idx, hdir) in [&ambig_a, &ambig_b].into_iter().enumerate() {
            let da = dir.path().join(format!("ambig_d{idx}.img"));
            let pa = dir.path().join(format!("ambig_p{idx}.img"));
            make_disk(&da, 8 << 20);
            make_disk(&pa, 8 << 20);
            pool_create::format_pool_with_options(
                "dup_pool",
                std::slice::from_ref(&da),
                std::slice::from_ref(&pa),
                4096,
                65536,
                &pool_create::CreateOptions {
                    config_placement: ConfigPlacement::Host,
                    host_config_dirs: vec![hdir.clone()],
                    intent_log_dir: Some(dir.path().join(format!("ambig_intent_{idx}"))),
                    ..Default::default()
                },
            )
            .unwrap();
        }

        let ambig_err = lookup_host_pool_hint("dup_pool", &[ambig_a, ambig_b]).unwrap_err();
        assert!(
            matches!(
                ambig_err.downcast_ref::<PoolSelectError>(),
                Some(PoolSelectError::Ambiguous(_))
            ),
            "expected PoolSelectError::Ambiguous to propagate, got: {ambig_err:#}"
        );
    }

    fn s_args(parts: &[&str]) -> Vec<String> {
        parts.iter().map(|s| (*s).to_string()).collect()
    }

    fn dev_flags(devs: &[PathBuf]) -> Vec<String> {
        let mut out = Vec::with_capacity(devs.len() * 2);
        for d in devs {
            out.push("--device".into());
            out.push(d.display().to_string());
        }
        out
    }

    fn format_all_pool(name: &str, data: &[PathBuf], parity: &[PathBuf], host_dir: &Path) -> Guid {
        pool_create::format_pool_with_options(
            name,
            data,
            parity,
            4096,
            64 << 10,
            &pool_create::CreateOptions {
                config_placement: ConfigPlacement::All,
                data_init: pool_create::DataInitMode::Fresh,
                host_config_dirs: vec![host_dir.to_path_buf()],
                ..Default::default()
            },
        )
        .unwrap()
        .array_guid
    }

    #[test]
    fn cli_offline_envelope_and_exit_class_matrix() {
        use super::cli_matrix_harness::{CellExpect, ConflictCheck, EmitMode, assert_cli_cell};
        use ferraid_datapath::disk::device::{ReadWrite, open_exclusive_backing};
        use ferraid_datapath::disk::pool_lock::{PoolLockGuard, pool_lock_path};

        let dir = tempdir();
        let run_dir = dir.path().join("run");
        let host_dir = dir.path().join("host");
        let warn_host = dir.path().join("warn_host");
        let orig_host = dir.path().join("orig_host");
        let empty_host = dir.path().join("empty_host");
        let dry_import_host = dir.path().join("dry_import_host");
        for d in [
            &run_dir,
            &host_dir,
            &warn_host,
            &orig_host,
            &empty_host,
            &dry_import_host,
        ] {
            std::fs::create_dir_all(d).unwrap();
        }

        let ps = |p: &Path| p.display().to_string();
        let mk20 = |name: &str| {
            let p = dir.path().join(name);
            make_disk(&p, 20 << 20);
            p
        };

        // Base `ConfigPlacement::All` pool (`base0`), foreign pool (`forpool`),
        // and three 1D+2P pools (`rempool_{human,plain,json}`) for remove -> wipe.
        let (base_d0, base_p0) = (mk20("base_d0.img"), mk20("base_p0.img"));
        let base_guid = format_all_pool(
            "base0",
            std::slice::from_ref(&base_d0),
            std::slice::from_ref(&base_p0),
            &host_dir,
        );

        let (for_d0, for_p0) = (mk20("for_d0.img"), mk20("for_p0.img"));
        let for_guid = format_all_pool(
            "forpool",
            std::slice::from_ref(&for_d0),
            std::slice::from_ref(&for_p0),
            &orig_host,
        );
        let for_guid_prefix = for_guid.to_hex()[..8].to_string();

        // Single-copy `ConfigPlacement::Host` pool (`rebpool`) triggers `SingleConfigCopy`
        // (`pool list` Attention(2)) and backs `disk rebind`.
        let reb_d0 = dir.path().join("reb_d0.img");
        let reb_p0 = dir.path().join("reb_p0.img");
        let reb_targets: [PathBuf; 3] = [
            dir.path().join("reb_t0.img"),
            dir.path().join("reb_t1.img"),
            dir.path().join("reb_t2.img"),
        ];
        make_gpt_disk(&reb_d0, 8 << 20, "reb_d0");
        make_disk(&reb_p0, 8 << 20);
        for (i, p) in reb_targets.iter().enumerate() {
            make_gpt_disk(p, 8 << 20, &format!("reb_t{i}"));
        }
        let reb_guid = pool_create::format_pool_with_options(
            "rebpool",
            std::slice::from_ref(&reb_d0),
            std::slice::from_ref(&reb_p0),
            4096,
            64 << 10,
            &pool_create::CreateOptions {
                config_placement: ConfigPlacement::Host,
                data_init: pool_create::DataInitMode::Adopt,
                host_config_dirs: vec![warn_host.clone()],
                intent_log_dir: Some(dir.path().join("reb_intent")),
                ..Default::default()
            },
        )
        .unwrap()
        .array_guid;

        let rem_pools: Vec<(String, Guid, PathBuf, PathBuf, PathBuf)> = EmitMode::ALL
            .into_iter()
            .map(|mode| {
                let tag = mode.tag();
                let name = format!("rempool_{tag}");
                let (d0, p0, p1) = (
                    mk20(&format!("rem_{tag}_d0.img")),
                    mk20(&format!("rem_{tag}_p0.img")),
                    mk20(&format!("rem_{tag}_p1.img")),
                );
                let g = format_all_pool(
                    &name,
                    std::slice::from_ref(&d0),
                    &[p0.clone(), p1.clone()],
                    &host_dir,
                );
                (name, g, d0, p0, p1)
            })
            .collect();

        let (dry_cd0, dry_cp0) = (mk20("dry_cd0.img"), mk20("dry_cp0.img"));
        let add_disks = [mk20("add_d1.img"), mk20("add_d2.img"), mk20("add_d3.img")];
        let extra_add = mk20("conflict_add.img");

        let is_pool_locked: ConflictCheck =
            |c| matches!(c, Some(ConflictReason::PoolLocked { .. }));
        let mut total_cells = 0usize;

        // ---- 1. `--dry-run` parity on all 8 offline mutating verbs × {human, --plain, --json} ----
        let (dry_cd0_s, dry_cp0_s) = (ps(&dry_cd0), ps(&dry_cp0));
        let (for_d0_s, for_p0_s) = (ps(&for_d0), ps(&for_p0));
        let (base_d0_s, base_p0_s) = (ps(&base_d0), ps(&base_p0));
        let (add0_s, reb0_s) = (ps(&add_disks[0]), ps(&reb_targets[0]));
        let (rem0_d0_s, rem0_p0_s, rem0_p1_s) = (
            ps(&rem_pools[0].2),
            ps(&rem_pools[0].3),
            ps(&rem_pools[0].4),
        );

        let dry_run_rows: Vec<(&str, &Path, Vec<String>)> = vec![
            (
                "pool create",
                &host_dir,
                s_args(&[
                    "pool",
                    "create",
                    "drypool",
                    "--data",
                    &dry_cd0_s,
                    "--parity",
                    &dry_cp0_s,
                    "--granule-size",
                    "4096",
                    "--region-size",
                    "65536",
                    "--dry-run",
                ]),
            ),
            (
                "pool import",
                &dry_import_host,
                s_args(&[
                    "pool",
                    "import",
                    "forpool",
                    "--device",
                    &for_d0_s,
                    "--device",
                    &for_p0_s,
                    "--dry-run",
                ]),
            ),
            (
                "pool rename",
                &host_dir,
                s_args(&[
                    "pool",
                    "rename",
                    "base0",
                    "base_dry",
                    "--device",
                    &base_d0_s,
                    "--device",
                    &base_p0_s,
                    "--dry-run",
                ]),
            ),
            (
                "pool recover",
                &host_dir,
                s_args(&[
                    "pool",
                    "recover",
                    "base0",
                    "--device",
                    &base_d0_s,
                    "--device",
                    &base_p0_s,
                    "--dry-run",
                ]),
            ),
            (
                "disk add",
                &host_dir,
                s_args(&[
                    "disk",
                    "add",
                    "base0",
                    "--data",
                    &add0_s,
                    "--device",
                    &base_d0_s,
                    "--device",
                    &base_p0_s,
                    "--dry-run",
                ]),
            ),
            (
                "disk remove",
                &host_dir,
                s_args(&[
                    "disk",
                    "remove",
                    &rem_pools[0].0,
                    "parity-1",
                    "--device",
                    &rem0_d0_s,
                    "--device",
                    &rem0_p0_s,
                    "--device",
                    &rem0_p1_s,
                    "--dry-run",
                ]),
            ),
            (
                "disk wipe",
                &host_dir,
                s_args(&[
                    "disk",
                    "wipe",
                    &rem0_p1_s,
                    "--confirm-pool",
                    &rem_pools[0].0,
                    "--dry-run",
                ]),
            ),
            (
                "disk rebind",
                &warn_host,
                s_args(&["disk", "rebind", "rebpool", "data-0", &reb0_s, "--dry-run"]),
            ),
        ];

        for (verb, hdir, args) in &dry_run_rows {
            let expect = CellExpect::dry_run(verb);
            for emit in EmitMode::ALL {
                assert_cli_cell(&run_dir, hdir, args, emit, &expect);
                total_cells += 1;
            }
        }
        assert!(
            scan_host_configs(&dry_import_host).is_empty(),
            "pool import --dry-run must not persist host config"
        );
        let host_pool_names: Vec<String> = scan_host_configs(&host_dir)
            .into_iter()
            .map(|(_, env)| env.meta.array_name.to_string())
            .collect();
        assert!(
            !host_pool_names.iter().any(|n| n == "drypool"),
            "pool create --dry-run must not persist host config: {host_pool_names:?}"
        );
        assert!(
            host_pool_names.iter().any(|n| n == "base0")
                && !host_pool_names.iter().any(|n| n == "base_dry"),
            "pool rename --dry-run must not mutate pool name: {host_pool_names:?}"
        );

        // ---- 2. `Ok(0)` & `Attention(2)` on all 10 offline verbs × {human, --plain, --json} ----
        for emit in EmitMode::ALL {
            assert_cli_cell(
                &run_dir,
                &host_dir,
                &s_args(&["pool", "list"]),
                emit,
                &CellExpect::ok("pool list", |d| {
                    let arr = d.as_array().unwrap();
                    assert!(!arr.is_empty());
                    assert!(arr.iter().all(|p| p["exit_code"] == 0));
                }),
            );
            assert_cli_cell(
                &run_dir,
                &warn_host,
                &s_args(&["pool", "list"]),
                emit,
                &CellExpect::attention("pool list", |d| {
                    let arr = d.as_array().unwrap();
                    assert_eq!(arr.len(), 1);
                    assert_eq!(arr[0]["exit_code"], 2);
                }),
            );
            total_cells += 2;
        }

        for emit in EmitMode::ALL {
            let tag = emit.tag();
            let (cd, cp) = (
                mk20(&format!("cr_{tag}_d0.img")),
                mk20(&format!("cr_{tag}_p0.img")),
            );
            let (cd_s, cp_s) = (ps(&cd), ps(&cp));
            let cr_host = dir.path().join(format!("cr_host_{tag}"));
            let imp_host = dir.path().join(format!("imp_host_{tag}"));
            std::fs::create_dir_all(&cr_host).unwrap();
            std::fs::create_dir_all(&imp_host).unwrap();

            let pool_name = format!("crpool_{tag}");
            assert_cli_cell(
                &run_dir,
                &cr_host,
                &s_args(&[
                    "pool",
                    "create",
                    &pool_name,
                    "--data",
                    &cd_s,
                    "--parity",
                    &cp_s,
                    "--granule-size",
                    "4096",
                    "--region-size",
                    "65536",
                    "--yes",
                ]),
                emit,
                &CellExpect::ok("pool create", |d| {
                    assert_eq!(d["pool"], "crpool_json");
                    assert!(d["array_guid"].is_string());
                }),
            );
            assert_cli_cell(
                &run_dir,
                &imp_host,
                &s_args(&[
                    "pool", "import", "forpool", "--device", &for_d0_s, "--device", &for_p0_s,
                    "--yes",
                ]),
                emit,
                &CellExpect::ok("pool import", |d| {
                    assert_eq!(d["pool"], "forpool");
                    assert_eq!(d["was_foreign"], true);
                }),
            );
            total_cells += 2;
        }

        for (emit, old_name, new_name) in [
            (EmitMode::Human, "base0", "base1"),
            (EmitMode::Plain, "base1", "base2"),
            (EmitMode::Json, "base2", "base3"),
        ] {
            assert_cli_cell(
                &run_dir,
                &host_dir,
                &s_args(&[
                    "pool", "rename", old_name, new_name, "--device", &base_d0_s, "--device",
                    &base_p0_s, "--yes",
                ]),
                emit,
                &CellExpect::ok("pool rename", |d| {
                    assert_eq!(d["mode"], "offline");
                    assert_eq!(d["old_name"], "base2");
                    assert_eq!(d["new_name"], "base3");
                }),
            );
            total_cells += 1;
        }

        for emit in EmitMode::ALL {
            assert_cli_cell(
                &run_dir,
                &host_dir,
                &s_args(&[
                    "pool", "recover", "base3", "--device", &base_d0_s, "--device", &base_p0_s,
                    "--yes",
                ]),
                emit,
                &CellExpect::ok("pool recover", |d| {
                    assert_eq!(d["pool"], "base3");
                    assert!(d["config_seqno"].is_u64());
                }),
            );
            total_cells += 1;
        }

        let mut base_members = vec![base_d0.clone(), base_p0.clone()];
        for (idx, emit) in EmitMode::ALL.into_iter().enumerate() {
            let add_s = ps(&add_disks[idx]);
            let mut args = s_args(&["disk", "add", "base3", "--data", &add_s]);
            args.extend(dev_flags(&base_members));
            args.push("--yes".into());
            assert_cli_cell(
                &run_dir,
                &host_dir,
                &args,
                emit,
                &CellExpect::ok("disk add", |d| {
                    assert_eq!(d["pool"], "base3");
                    assert_eq!(d["added"].as_array().unwrap().len(), 1);
                }),
            );
            base_members.push(add_disks[idx].clone());
            total_cells += 1;
        }

        for (idx, emit) in EmitMode::ALL.into_iter().enumerate() {
            let (ref name, _, ref d0, ref p0, ref p1) = rem_pools[idx];
            let (d0_s, p0_s, p1_s) = (ps(d0), ps(p0), ps(p1));
            assert_cli_cell(
                &run_dir,
                &host_dir,
                &s_args(&[
                    "disk", "remove", name, "parity-1", "--device", &d0_s, "--device", &p0_s,
                    "--device", &p1_s, "--yes",
                ]),
                emit,
                &CellExpect::ok("disk remove", |d| {
                    assert_eq!(d["removed"]["label"], "parity-1")
                }),
            );
            total_cells += 1;
        }

        // Test `disk wipe` Conflict(3) before wiping the removed `p1` metadata.
        {
            let _lock = PoolLockGuard::acquire(&pool_lock_path(&run_dir, rem_pools[0].1)).unwrap();
            let args = s_args(&[
                "disk",
                "wipe",
                &rem0_p1_s,
                "--confirm-pool",
                &rem_pools[0].0,
                "--yes",
            ]);
            let expect = CellExpect::conflict("disk wipe", is_pool_locked);
            for emit in EmitMode::ALL {
                assert_cli_cell(&run_dir, &host_dir, &args, emit, &expect);
                total_cells += 1;
            }
        }

        for (idx, emit) in EmitMode::ALL.into_iter().enumerate() {
            let (ref name, _, _, _, ref p1) = rem_pools[idx];
            let p1_s = ps(p1);
            let reb_s = ps(&reb_targets[idx]);
            assert_cli_cell(
                &run_dir,
                &host_dir,
                &s_args(&["disk", "wipe", &p1_s, "--confirm-pool", name, "--yes"]),
                emit,
                &CellExpect::ok("disk wipe", |d| {
                    assert_eq!(d["pool"], "rempool_json");
                    assert_eq!(d["wiped_devices"].as_array().unwrap().len(), 1);
                }),
            );
            assert_cli_cell(
                &run_dir,
                &warn_host,
                &s_args(&["disk", "rebind", "rebpool", "data-0", &reb_s, "--yes"]),
                emit,
                &CellExpect::ok("disk rebind", |d| {
                    assert_eq!(d["pool"], "rebpool");
                    assert_eq!(d["rebound"][0]["label"], "data-0");
                }),
            );
            assert_cli_cell(
                &run_dir,
                &host_dir,
                &s_args(&[
                    "inspect-config",
                    "base3",
                    "--device",
                    &base_d0_s,
                    "--device",
                    &base_p0_s,
                ]),
                emit,
                &CellExpect::ok("inspect-config", |d| {
                    let reps = d["replicas"].as_array().unwrap();
                    assert!(!reps.is_empty());
                    assert!(reps[0]["active_slot"].is_string());
                }),
            );
            total_cells += 3;
        }

        // ---- 3. `Conflict(3)` on remaining 7 offline mutating verbs × {human, --plain, --json} ----
        {
            let (lock_d0, lock_p0) = (mk20("lock_cd0.img"), mk20("lock_cp0.img"));
            let (lock_d0_s, lock_p0_s) = (ps(&lock_d0), ps(&lock_p0));
            let _disk_lock = open_exclusive_backing::<ReadWrite>(&lock_d0).unwrap();
            let args = s_args(&[
                "pool",
                "create",
                "lockpool",
                "--data",
                &lock_d0_s,
                "--parity",
                &lock_p0_s,
                "--granule-size",
                "4096",
                "--region-size",
                "65536",
                "--yes",
            ]);
            let expect = CellExpect::conflict("pool create", is_pool_locked);
            for emit in EmitMode::ALL {
                assert_cli_cell(&run_dir, &host_dir, &args, emit, &expect);
                total_cells += 1;
            }
        }

        let base_dev_args = dev_flags(&base_members);
        let extra_add_s = ps(&extra_add);
        let lock_conflicts: Vec<(&str, Guid, &Path, Vec<String>)> = vec![
            (
                "pool import",
                for_guid,
                &empty_host,
                s_args(&[
                    "pool", "import", "forpool", "--device", &for_d0_s, "--device", &for_p0_s,
                    "--yes",
                ]),
            ),
            (
                "pool rename",
                base_guid,
                &host_dir,
                [
                    s_args(&["pool", "rename", "base3", "base4"]),
                    base_dev_args.clone(),
                    s_args(&["--yes"]),
                ]
                .concat(),
            ),
            (
                "pool recover",
                base_guid,
                &host_dir,
                [
                    s_args(&["pool", "recover", "base3"]),
                    base_dev_args.clone(),
                    s_args(&["--yes"]),
                ]
                .concat(),
            ),
            (
                "disk add",
                base_guid,
                &host_dir,
                [
                    s_args(&["disk", "add", "base3", "--data", &extra_add_s]),
                    base_dev_args.clone(),
                    s_args(&["--yes"]),
                ]
                .concat(),
            ),
            (
                "disk remove",
                base_guid,
                &host_dir,
                [
                    s_args(&["disk", "remove", "base3", "parity-0"]),
                    base_dev_args.clone(),
                    s_args(&["--yes"]),
                ]
                .concat(),
            ),
            (
                "disk rebind",
                reb_guid,
                &warn_host,
                s_args(&["disk", "rebind", "rebpool", "data-0", &reb0_s, "--yes"]),
            ),
        ];

        for (verb, guid, hdir, args) in &lock_conflicts {
            let _lock = PoolLockGuard::acquire(&pool_lock_path(&run_dir, *guid)).unwrap();
            let expect = CellExpect::conflict(verb, is_pool_locked);
            for emit in EmitMode::ALL {
                assert_cli_cell(&run_dir, hdir, args, emit, &expect);
                total_cells += 1;
            }
        }

        // ---- 4. `Error(1)` on all 10 offline verbs × {human, --plain, --json} ----
        let missing_dir_s = ps(&dir.path().join("does_not_exist_scan"));
        let missing_dev_s = ps(&dir.path().join("does_not_exist_dev.img"));
        let error_rows: Vec<(&str, &Path, Vec<String>)> = vec![
            (
                "pool list",
                &host_dir,
                s_args(&["pool", "list", "--scan-dir", &missing_dir_s]),
            ),
            (
                "pool create",
                &host_dir,
                s_args(&[
                    "pool", "create", "../bad", "--data", &dry_cd0_s, "--parity", &dry_cp0_s,
                    "--yes",
                ]),
            ),
            (
                "pool import",
                &empty_host,
                s_args(&[
                    "pool",
                    "import",
                    "ghostpool",
                    "--device",
                    &for_d0_s,
                    "--device",
                    &for_p0_s,
                    "--yes",
                ]),
            ),
            (
                "pool rename",
                &host_dir,
                [
                    s_args(&["pool", "rename", "base3", "../bad"]),
                    base_dev_args.clone(),
                    s_args(&["--yes"]),
                ]
                .concat(),
            ),
            (
                "pool recover",
                &host_dir,
                [
                    s_args(&["pool", "recover", "ghostpool"]),
                    base_dev_args.clone(),
                    s_args(&["--yes"]),
                ]
                .concat(),
            ),
            (
                "disk add",
                &host_dir,
                [
                    s_args(&["disk", "add", "ghostpool", "--data", &extra_add_s]),
                    base_dev_args.clone(),
                    s_args(&["--yes"]),
                ]
                .concat(),
            ),
            (
                "disk remove",
                &host_dir,
                [
                    s_args(&["disk", "remove", "base3", "parity-9"]),
                    base_dev_args,
                    s_args(&["--yes"]),
                ]
                .concat(),
            ),
            (
                "disk wipe",
                &empty_host,
                s_args(&[
                    "disk",
                    "wipe",
                    &for_p0_s,
                    "--confirm-pool",
                    &for_guid_prefix,
                    "--yes",
                ]),
            ),
            (
                "disk rebind",
                &warn_host,
                s_args(&[
                    "disk",
                    "rebind",
                    "rebpool",
                    "data-0",
                    &missing_dev_s,
                    "--yes",
                ]),
            ),
            (
                "inspect-config",
                &empty_host,
                s_args(&["inspect-config", "ghostpool"]),
            ),
        ];

        for (verb, hdir, args) in &error_rows {
            let expect = CellExpect::error(verb);
            for emit in EmitMode::ALL {
                assert_cli_cell(&run_dir, hdir, args, emit, &expect);
                total_cells += 1;
            }
        }

        assert_eq!(total_cells, 111, "expected 111 offline matrix cells");
    }
}

#[cfg(test)]
pub(crate) mod cli_matrix_harness {
    use std::path::Path;

    use clap::Parser as _;
    use ferraid_control::control::errors::{ExitClass, classify_error};
    use ferraid_proto::rpc::{ActionPlan, ConflictReason};

    use crate::cli::{Cli, dispatch, dispatch_with_poll_interval};
    use crate::output::{
        CliJsonEnvelope, CliJsonErrorEnvelope, CommandOutcome, emit_error, emit_outcome,
    };

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(crate) enum EmitMode {
        Human,
        Plain,
        Json,
    }

    impl EmitMode {
        pub(crate) const ALL: [Self; 3] = [Self::Human, Self::Plain, Self::Json];

        pub(crate) const fn tag(self) -> &'static str {
            match self {
                Self::Human => "human",
                Self::Plain => "plain",
                Self::Json => "json",
            }
        }

        pub(crate) const fn cli_flags(self) -> &'static [&'static str] {
            match self {
                Self::Human => &["--color", "always"],
                Self::Plain => &["--plain"],
                Self::Json => &["--json"],
            }
        }

        pub(crate) const fn is_json(self) -> bool {
            matches!(self, Self::Json)
        }
    }

    pub(crate) type ConflictCheck = fn(&Option<ConflictReason>) -> bool;
    pub(crate) type JsonCheck = fn(&serde_json::Value);

    pub(crate) struct CellExpect<'a> {
        verb: &'a str,
        case: &'a str,
        exit_class: ExitClass,
        expect_action_plan: bool,
        check_conflict: Option<ConflictCheck>,
        check_json_data: Option<JsonCheck>,
    }

    impl<'a> CellExpect<'a> {
        pub(crate) const fn ok(verb: &'a str, check_json_data: JsonCheck) -> Self {
            Self {
                verb,
                case: "ok",
                exit_class: ExitClass::Ok,
                expect_action_plan: false,
                check_conflict: None,
                check_json_data: Some(check_json_data),
            }
        }

        pub(crate) const fn attention(verb: &'a str, check_json_data: JsonCheck) -> Self {
            Self {
                verb,
                case: "attention",
                exit_class: ExitClass::Attention,
                expect_action_plan: false,
                check_conflict: None,
                check_json_data: Some(check_json_data),
            }
        }

        pub(crate) const fn dry_run(verb: &'a str) -> Self {
            Self {
                verb,
                case: "dry-run",
                exit_class: ExitClass::Ok,
                expect_action_plan: true,
                check_conflict: None,
                check_json_data: None,
            }
        }

        pub(crate) const fn conflict(verb: &'a str, check_conflict: ConflictCheck) -> Self {
            Self {
                verb,
                case: "conflict",
                exit_class: ExitClass::Conflict,
                expect_action_plan: false,
                check_conflict: Some(check_conflict),
                check_json_data: None,
            }
        }

        pub(crate) const fn error(verb: &'a str) -> Self {
            Self {
                verb,
                case: "error",
                exit_class: ExitClass::Error,
                expect_action_plan: false,
                check_conflict: None,
                check_json_data: None,
            }
        }
    }

    pub(crate) fn assert_cli_cell(
        run_dir: &Path,
        host_dir: &Path,
        sub_args: &[impl AsRef<str>],
        mode: EmitMode,
        expect: &CellExpect<'_>,
    ) {
        assert_cli_cell_with_poll_interval(run_dir, host_dir, sub_args, mode, expect, None);
    }

    pub(crate) fn assert_cli_cell_with_poll_interval(
        run_dir: &Path,
        host_dir: &Path,
        sub_args: &[impl AsRef<str>],
        mode: EmitMode,
        expect: &CellExpect<'_>,
        job_poll_interval: Option<std::time::Duration>,
    ) {
        let mut argv = vec![
            "ferraid".to_string(),
            "--run-dir".to_string(),
            run_dir.display().to_string(),
            "--host-config-dir".to_string(),
            host_dir.display().to_string(),
        ];
        argv.extend(sub_args.iter().map(|s| s.as_ref().to_string()));
        argv.extend(mode.cli_flags().iter().map(|s| (*s).to_string()));

        let ctx = format!("{} [{} {:?}]", expect.verb, expect.case, mode);
        let cli = Cli::try_parse_from(&argv)
            .unwrap_or_else(|e| panic!("{ctx}: parse argv {argv:?}: {e}"));
        assert_eq!(cli.output.json, mode.is_json());

        let mut stdout = Vec::new();
        let mut stderr = Vec::new();
        let dispatched = match job_poll_interval {
            Some(iv) => dispatch_with_poll_interval(cli, iv),
            None => dispatch(cli),
        };
        let (emitted_code, classified_class) = match dispatched {
            Ok(outcome) => {
                assert!(
                    matches!(outcome, CommandOutcome::Completed { .. }),
                    "{ctx}: expected Completed outcome, got {outcome:?}"
                );
                let outcome_code = outcome.exit_code();
                let code = emit_outcome(&outcome, mode.is_json(), &mut stdout).unwrap();
                assert_eq!(code, outcome_code);
                let cls = match code {
                    0 => ExitClass::Ok,
                    2 => ExitClass::Attention,
                    other => panic!("{ctx}: unexpected ok exit code {other}"),
                };
                (code, cls)
            }
            Err(err) => {
                let classified = classify_error(&err);
                let code = emit_error(&err, mode.is_json(), &mut stdout, &mut stderr);
                assert_eq!(code, classified.exit_code());
                (code, classified.exit_class)
            }
        };

        assert_eq!(
            classified_class,
            expect.exit_class,
            "{ctx}: exit class mismatch (stdout={:?}, stderr={:?})",
            String::from_utf8_lossy(&stdout),
            String::from_utf8_lossy(&stderr),
        );
        assert_eq!(emitted_code, expect.exit_class.code(), "{ctx}: exit code");

        let is_ok_family = matches!(expect.exit_class, ExitClass::Ok | ExitClass::Attention);
        let expected_status = match expect.exit_class {
            ExitClass::Ok => "ok",
            ExitClass::Attention => "attention",
            ExitClass::Conflict => "conflict",
            ExitClass::Error => "error",
        };

        if mode == EmitMode::Json {
            assert!(
                stderr.is_empty(),
                "{ctx}: --json must keep stderr empty, got {:?}",
                String::from_utf8_lossy(&stderr)
            );
            let v: serde_json::Value = serde_json::from_slice(&stdout).unwrap_or_else(|e| {
                panic!(
                    "{ctx}: invalid JSON: {e}\nraw={:?}",
                    String::from_utf8_lossy(&stdout)
                )
            });
            let obj = v
                .as_object()
                .unwrap_or_else(|| panic!("{ctx}: envelope not object: {v}"));
            assert_eq!(
                obj.len(),
                3,
                "{ctx}: expected exact 3 top-level keys (zero collisions): {v}"
            );
            assert_eq!(v["status"], expected_status, "{ctx}: status field");
            assert_eq!(v["exit_code"], expect.exit_class.code(), "{ctx}: exit_code");

            if is_ok_family {
                assert!(obj.contains_key("data") && !obj.contains_key("error"));
                assert!(!v["data"].is_null());
                let env: CliJsonEnvelope<serde_json::Value> =
                    serde_json::from_slice(&stdout).unwrap();
                assert_eq!(env.status, expect.exit_class);
                assert_eq!(env.exit_code, expect.exit_class.code());
                if expect.expect_action_plan {
                    let plan_env: CliJsonEnvelope<ActionPlan> =
                        serde_json::from_slice(&stdout).unwrap();
                    assert_eq!(plan_env.status, ExitClass::Ok);
                    assert_eq!(plan_env.exit_code, 0);
                    assert!(!plan_env.data.summary.is_empty());
                    assert!(!plan_env.data.target_fingerprint.is_empty());
                }
                if let Some(check) = expect.check_json_data {
                    check(&v["data"]);
                }
            } else {
                assert!(obj.contains_key("error") && !obj.contains_key("data"));
                let env: CliJsonErrorEnvelope = serde_json::from_slice(&stdout).unwrap();
                assert_eq!(env.status, expect.exit_class);
                assert_eq!(env.exit_code, expect.exit_class.code());
                assert!(!env.error.code.is_empty());
                assert!(!env.error.message.is_empty());
                if expect.exit_class == ExitClass::Error {
                    assert!(env.error.conflict.is_none());
                    assert!(v["error"].get("conflict").is_none());
                }
                if let Some(check) = expect.check_conflict {
                    assert!(
                        check(&env.error.conflict),
                        "{ctx}: unexpected conflict: {:?}",
                        env.error.conflict
                    );
                }
            }
            return;
        }

        let text = if is_ok_family {
            assert!(stderr.is_empty(), "{ctx}: unexpected stderr");
            String::from_utf8(stdout).unwrap()
        } else {
            assert!(stdout.is_empty(), "{ctx}: unexpected stdout on error");
            String::from_utf8(stderr).unwrap()
        };
        assert!(!text.trim().is_empty(), "{ctx}: empty output");
        if mode == EmitMode::Plain {
            assert!(
                !text.contains("\x1b["),
                "{ctx}: ANSI sequence leaked into --plain output: {text:?}"
            );
        }
    }
}
