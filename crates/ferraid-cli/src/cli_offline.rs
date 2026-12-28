//! Direct root offline pool and disk verbs: `pool create`, `pool import`,
//! `pool rename` (offline only), `pool recover`, `disk add`, `disk remove`,
//! `disk wipe`, and `disk rebind`.
//!
//! Every mutating verb executes via [`OfflineOp`] and `run_offline_op`:
//! dry-run (`--dry-run`) runs only `preview()`; non-interactive `--yes` runs
//! single-pass `apply(None)` directly under `PoolLockGuard` and exclusive
//! backing locks (still enforcing confirmations, mounts/holders, and preflight
//! guards); interactive wet-run runs `preview() -> confirm -> apply(Some(&plan))`.

use std::fmt::Write as _;
use std::path::{Path, PathBuf};

use anyhow::Result;
use ferraid_core::meta::{Guid, PoolGuid};

use crate::cli::{PlanConfirmArgs, PlanConfirmOutcome, confirm_action_plan, guid_short, role_str};
use crate::output::CommandOutcome;
use crate::render::{RenderStyle, config_placement_str, human_bytes};
use ferraid_control::admin::op::{LocalPoolTarget, OfflineOp};
use ferraid_control::admin::{pool_admin, pool_create};
use ferraid_control::control::systemd::{
    is_ferraid_service_unit_installed, missing_service_unit_remediation,
};
use ferraid_datapath::disk::pool_lock::resolve_run_dir;
use ferraid_datapath::disk::probe::ScanConfig;

/// Universal offline runner:
/// - `--yes` without `--dry-run`: single-pass `op.apply(None)` directly under
///   locks (enforcing confirmations, mounts/holders, and preflight guards).
/// - Otherwise: `op.preview()` -> `confirm_action_plan()` -> `op.apply(Some(&plan))`
///   (returning early on `--dry-run`).
fn run_offline_op<O: OfflineOp>(
    op: &O,
    plan_args: PlanConfirmArgs,
    render_report: impl FnOnce(O::Report) -> Result<CommandOutcome>,
) -> Result<CommandOutcome> {
    let report = if plan_args.yes && !plan_args.dry_run {
        op.apply(None)?
    } else {
        let plan = op.preview()?;
        if let PlanConfirmOutcome::DryRun(outcome) =
            confirm_action_plan(&plan, &op.confirm_flags(), plan_args)?
        {
            return Ok(outcome);
        }
        op.apply(Some(&plan))?
    };
    render_report(report)
}

fn append_missing_systemd_unit_hint(
    human: &mut String,
    pool: &str,
    array_guid: Guid,
    unit_installed: bool,
) {
    if !unit_installed && let Ok(pool_guid) = PoolGuid::try_from(array_guid) {
        let _ = writeln!(
            human,
            "NOTE: `ferraid@.service` is not installed; {}.",
            missing_service_unit_remediation(pool, pool_guid)
        );
    }
}

// ---- `ferraid pool create` -------------------------------------------------

fn format_pool_create_outcome(
    pool: &str,
    report: &pool_create::FormatReport,
    unit_installed: bool,
) -> Result<CommandOutcome> {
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
    append_missing_systemd_unit_hint(&mut human, pool, report.array_guid, unit_installed);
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

#[allow(clippy::too_many_arguments)]
pub fn cmd_pool_create(
    pool: &str,
    data: &[PathBuf],
    parity: &[PathBuf],
    region_size: u64,
    opts: &pool_create::CreateOptions,
    plan_args: PlanConfirmArgs,
) -> Result<CommandOutcome> {
    let op = pool_create::CreatePoolOp {
        name: pool,
        data,
        parity,
        region_size,
        opts,
    };
    run_offline_op(&op, plan_args, |report| {
        format_pool_create_outcome(pool, &report, is_ferraid_service_unit_installed())
    })
}

// ---- `ferraid pool import` -------------------------------------------------

fn format_pool_import_outcome(
    rep: &pool_admin::ImportReport,
    style: RenderStyle,
    unit_installed: bool,
) -> Result<CommandOutcome> {
    let mut human = String::new();
    let _ = writeln!(
        human,
        "pool '{}' imported (guid {}, placement {}, config seqno {}):",
        rep.array_name,
        guid_short(rep.array_guid.short_hex(), style),
        config_placement_str(rep.config_placement),
        rep.seqno
    );
    let _ = writeln!(human, "  local config: {}", rep.config_path.display());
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
    append_missing_systemd_unit_hint(&mut human, &rep.array_name, rep.array_guid, unit_installed);
    CommandOutcome::ok(
        human,
        &serde_json::json!({
            "pool": rep.array_name,
            "array_guid": rep.array_guid.to_hex(),
            "config_seqno": rep.seqno,
            "was_foreign": rep.was_foreign,
            "assumed_clean": rep.assumed_clean,
            "epochs_bumped": rep.epochs_bumped,
            "config_path": rep.config_path.display().to_string(),
        }),
    )
}

#[allow(clippy::too_many_arguments)]
pub fn cmd_pool_import(
    pool: &str,
    scan: &ScanConfig,
    allow_missing_disks: bool,
    trust_existing_parity: bool,
    rename: Option<&str>,
    force: bool,
    host_config_dir: Option<&Path>,
    run_dir: Option<&Path>,
    plan_args: PlanConfirmArgs,
) -> Result<CommandOutcome> {
    let run_dir = resolve_run_dir(run_dir);
    let op = pool_admin::ImportPoolOp {
        pool,
        scan,
        allow_missing_disks,
        assume_clean: trust_existing_parity,
        rename,
        force,
        host_config_dir,
        run_dir: Some(&run_dir),
    };
    run_offline_op(&op, plan_args, |rep| {
        format_pool_import_outcome(&rep, plan_args.style, is_ferraid_service_unit_installed())
    })
}

// ---- `ferraid pool rename` (offline only) ----------------------------------

#[allow(clippy::too_many_arguments)]
pub fn cmd_pool_rename(
    pool: &str,
    new_name: &str,
    scan: &ScanConfig,
    run_dir: Option<&Path>,
    host_config_dir: Option<&Path>,
    plan_args: PlanConfirmArgs,
) -> Result<CommandOutcome> {
    let run_dir = resolve_run_dir(run_dir);
    let op = pool_admin::RenamePoolOp {
        target: LocalPoolTarget {
            pool,
            scan,
            host_config_dir,
            run_dir: Some(&run_dir),
        },
        new_name,
    };
    run_offline_op(&op, plan_args, |rep| {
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
    })
}

// ---- `ferraid pool recover` ------------------------------------------------

#[allow(clippy::too_many_arguments)]
pub fn cmd_pool_recover(
    pool: &str,
    scan: &ScanConfig,
    allow_missing_disks: bool,
    accept_replica: Option<String>,
    run_dir: Option<&Path>,
    host_config_dir: Option<&Path>,
    plan_args: PlanConfirmArgs,
) -> Result<CommandOutcome> {
    let run_dir = resolve_run_dir(run_dir);
    let op = pool_admin::RecoverPoolOp {
        target: LocalPoolTarget {
            pool,
            scan,
            host_config_dir,
            run_dir: Some(&run_dir),
        },
        accept_replica,
        allow_missing_disks,
    };
    run_offline_op(&op, plan_args, |rep| {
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
    })
}

// ---- `ferraid disk add` ----------------------------------------------------

#[allow(clippy::too_many_arguments)]
pub fn cmd_disk_add(
    pool: &str,
    data: &[PathBuf],
    parity: &[PathBuf],
    scan: &ScanConfig,
    run_dir: Option<&Path>,
    opts: &pool_admin::AddOptions,
    plan_args: PlanConfirmArgs,
) -> Result<CommandOutcome> {
    use std::cell::RefCell;
    use std::time::{Duration, Instant};

    use ferraid_core::array::{OpKind, OpUnit, Progress};

    let run_dir = resolve_run_dir(run_dir);

    let reporter_state: RefCell<Option<(String, crate::render::ProgressReporter, Instant)>> =
        RefCell::new(None);
    let emit_progress = opts.clear_mode == pool_admin::DataClearMode::Clear && !plan_args.json;
    let progress_cb = |p: pool_admin::ClearProgress<'_>| {
        if !emit_progress {
            return;
        }
        let mut guard = reporter_state.borrow_mut();
        let now = Instant::now();
        let done = p.bytes_cleared >= p.total_bytes;
        let switched = guard
            .as_ref()
            .is_some_and(|(cur_lbl, _, _)| cur_lbl != p.label);
        if switched && let Some((_, mut prev, _)) = guard.take() {
            prev.finish();
        }
        let is_new = guard.is_none();
        let (_, rep, last_emit) = guard.get_or_insert_with(|| {
            println!("clearing {} ({})...", p.label, p.path.display());
            (
                p.label.to_string(),
                crate::render::ProgressReporter::with_style("clear", 1, plan_args.style),
                now,
            )
        });
        if is_new || done || last_emit.elapsed() >= Duration::from_millis(250) {
            rep.update(Progress {
                kind: OpKind::Rebuild,
                unit: OpUnit::Bytes,
                cursor: p.bytes_cleared,
                total: p.total_bytes,
                done,
            });
            *last_emit = now;
        }
    };

    let op = pool_admin::AddDisksOp {
        target: LocalPoolTarget {
            pool,
            scan,
            host_config_dir: opts.host_config_dir.as_deref(),
            run_dir: opts.run_dir.as_deref().or(Some(run_dir.as_path())),
        },
        new_data: data,
        new_parity: parity,
        opts,
        on_clear_progress: emit_progress.then_some(&progress_cb),
    };
    let outcome = run_offline_op(&op, plan_args, |report| {
        if let Some((_, mut rep, _)) = reporter_state.borrow_mut().take() {
            rep.finish();
        }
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
            let role_word = if label.starts_with("parity-") {
                "parity"
            } else {
                "data"
            };
            let _ = writeln!(
                human,
                "  added {role_word} disk {} ({}): guid {}",
                label,
                path.display(),
                mguid
            );
        }
        if report.bytes_cleared > 0 {
            let _ = writeln!(
                human,
                "  zero-filled {} of new data payload offline before config commit",
                human_bytes(report.bytes_cleared)
            );
        }
        match report.parity_resync_kind {
            pool_admin::AddParityResyncKind::None => {
                let _ = writeln!(
                    human,
                    "  existing parity disks remain clean (0 regions to resync)"
                );
            }
            pool_admin::AddParityResyncKind::NewParityOnly => {
                let _ = writeln!(
                    human,
                    "  {} newly added parity disk(s) committed as syncing ({} regions); \
                     existing parity disks remain healthy and untouched",
                    report.new_parity_initialized, report.regions_to_sync
                );
                let _ = writeln!(
                    human,
                    "NOTE: the next `ferraid up` starts immediately and syncs the new parity \
                     disk(s) online in the background without rewriting already-clean existing parity."
                );
            }
            pool_admin::AddParityResyncKind::TailOnly => {
                let _ = writeln!(
                    human,
                    "  {} existing parity disk(s) marked dirty on expanded tail ({} region(s))",
                    report.parity_marked, report.regions_to_sync
                );
                if report.new_parity_initialized > 0 {
                    let _ = writeln!(
                        human,
                        "  {} newly added parity disk(s) committed as syncing \
                         (background sync on `ferraid up`)",
                        report.new_parity_initialized
                    );
                }
                let _ = writeln!(
                    human,
                    "NOTE: existing parity prefix stays clean; the next `ferraid up` resyncs \
                     only the expanded tail regions (and syncs any newly added parity online in the background)."
                );
            }
            pool_admin::AddParityResyncKind::Full => {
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
            }
        }
        CommandOutcome::ok(
            human,
            &serde_json::json!({
                "pool": pool,
                "config_seqno": report.seqno,
                "added": added,
                "parity_marked": report.parity_marked,
                "new_parity_initialized": report.new_parity_initialized,
                "regions_to_sync": report.regions_to_sync,
                "bytes_cleared": report.bytes_cleared,
            }),
        )
    });
    if let Some((_, mut rep, _)) = reporter_state.borrow_mut().take() {
        rep.finish();
    }
    outcome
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
    scan: &ScanConfig,
    wipe: bool,
    run_dir: Option<&Path>,
    opts: &pool_admin::RemoveOptions,
    plan_args: PlanConfirmArgs,
) -> Result<CommandOutcome> {
    let run_dir = resolve_run_dir(run_dir);
    let op = pool_admin::RemoveDiskOp {
        target: LocalPoolTarget {
            pool,
            scan,
            host_config_dir: opts.host_config_dir.as_deref(),
            run_dir: opts.run_dir.as_deref().or(Some(run_dir.as_path())),
        },
        spec: disk,
        wipe,
        opts,
    };
    run_offline_op(&op, plan_args, |report| {
        let mut stderr = std::io::stderr();
        format_disk_remove_outcome(pool, &report, wipe, plan_args.style, &mut stderr)
    })
}

// ---- `ferraid disk wipe` ---------------------------------------------------

pub fn cmd_disk_wipe(
    devices: &[PathBuf],
    confirm_pool: &str,
    force: bool,
    run_dir: Option<&Path>,
    host_config_dir: Option<&Path>,
    plan_args: PlanConfirmArgs,
) -> Result<CommandOutcome> {
    let run_dir = resolve_run_dir(run_dir);
    let op = pool_admin::WipeDisksOp {
        devices,
        confirm_pool,
        force,
        host_config_dir,
        run_dir: Some(&run_dir),
    };
    run_offline_op(&op, plan_args, |rep| {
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
    })
}

// ---- `ferraid disk rebind` -------------------------------------------------

#[allow(clippy::too_many_arguments)]
pub fn cmd_disk_rebind(
    pool: &str,
    disk: &str,
    dev: &Path,
    scan: &ScanConfig,
    force: bool,
    run_dir: Option<&Path>,
    host_config_dir: Option<&Path>,
    plan_args: PlanConfirmArgs,
) -> Result<CommandOutcome> {
    let run_dir = resolve_run_dir(run_dir);
    let maps = vec![(disk.to_string(), dev.to_path_buf())];
    let op = pool_admin::RebindDiskOp {
        target: LocalPoolTarget {
            pool,
            scan,
            host_config_dir,
            run_dir: Some(&run_dir),
        },
        maps: &maps,
        force,
    };
    run_offline_op(&op, plan_args, |rep| {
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
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::render::RenderStyle;
    use crate::test_support::{make_disk, make_gpt_disk, tempdir};
    use ferraid_core::meta::{ConfigPlacement, Guid, MemberRole};
    use ferraid_datapath::disk::host_config::scan_host_configs;
    use ferraid_datapath::disk::member_format::find_member_gpt_layout;
    use ferraid_datapath::disk::planner::{PlanError, verify_stateless_plan};
    use ferraid_datapath::disk::select::PoolSelectError;
    use ferraid_proto::rpc::ConflictReason;

    #[test]
    fn offline_rename_plans_use_stateless_xxh3_fingerprint_and_seqno() {
        let dir = tempdir();
        let host_dir = dir.path().join("host");
        std::fs::create_dir_all(&host_dir).unwrap();
        let d0 = dir.path().join("d0.img");
        let p0 = dir.path().join("p0.img");
        make_disk(&d0, 8 << 20);
        make_disk(&p0, 8 << 20);
        pool_create::format_pool_with_options(
            "tank",
            std::slice::from_ref(&d0),
            std::slice::from_ref(&p0),
            65536,
            &pool_create::CreateOptions {
                host_config_dir: Some(host_dir.clone()),
                ..Default::default()
            },
        )
        .unwrap();
        let scan = ScanConfig::only_dir(dir.path());
        let op = pool_admin::RenamePoolOp {
            target: LocalPoolTarget {
                pool: "tank",
                scan: &scan,
                host_config_dir: Some(&host_dir),
                run_dir: None,
            },
            new_name: "vault",
        };
        let p_plan = op.preview().unwrap();
        assert_eq!(p_plan.config_seqno, 1);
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
                1,
                &ferraid_proto::rpc::ConfirmFlags::default(),
            )
            .is_ok()
        );
        assert!(matches!(
            verify_stateless_plan(
                &p_plan,
                &p_plan.target_fingerprint,
                2,
                &ferraid_proto::rpc::ConfirmFlags::default(),
            ),
            Err(PlanError::StalePlan(ConflictReason::StalePlan { .. }))
        ));

        // Invalid names still fail fast during preview.
        let bad_op = pool_admin::RenamePoolOp {
            target: op.target,
            new_name: "../bad",
        };
        assert!(bad_op.preview().is_err());
    }

    #[test]
    fn dry_run_surfaces_real_validation_force_semantics_and_torn_import() {
        use ferraid_core::format::config_page::ConfigPage;
        use ferraid_core::format::sealed::{PAGE_SIZE, SealedPage};
        use ferraid_core::meta::PoolGuid;
        use ferraid_proto::rpc::PlanImpact;
        use std::os::unix::fs::FileExt;

        let dir = tempdir();
        let run_dir = dir.path().join("run");
        let host_a = dir.path().join("host_a");
        let host_b = dir.path().join("host_b");
        std::fs::create_dir_all(&run_dir).unwrap();
        std::fs::create_dir_all(&host_a).unwrap();
        std::fs::create_dir_all(&host_b).unwrap();

        // 1. Raw unpartitioned XFS: strict --keep-existing-data --dry-run fails,
        //    --force --dry-run emits ForeignSignature + DestroysData (never AdoptsExistingData),
        //    and unflagged --dry-run falls back cleanly to fresh plan + required.adopt.
        let raw_xfs = dir.path().join("raw_xfs.img");
        let p0 = dir.path().join("p0.img");
        let tiny_p = dir.path().join("tiny_p.img");
        make_disk(&raw_xfs, 16 << 20);
        std::fs::OpenOptions::new()
            .write(true)
            .open(&raw_xfs)
            .unwrap()
            .write_all_at(b"XFSB", 0)
            .unwrap();
        make_disk(&p0, 16 << 20);
        make_disk(&tiny_p, 8 << 20);

        let adopt_opts = pool_create::CreateOptions {
            data_init: pool_create::DataInitMode::Adopt,
            host_config_dir: Some(host_a.clone()),
            ..Default::default()
        };
        assert!(
            pool_create::CreatePoolOp {
                name: "xfsraw",
                data: std::slice::from_ref(&raw_xfs),
                parity: std::slice::from_ref(&p0),
                region_size: 65536,
                opts: &adopt_opts,
            }
            .preview()
            .is_err(),
            "explicit --keep-existing-data --dry-run must reject raw unpartitioned XFS"
        );

        let force_opts = pool_create::CreateOptions {
            force: true,
            host_config_dir: Some(host_a.clone()),
            ..Default::default()
        };
        let force_plan = pool_create::CreatePoolOp {
            name: "xfsraw",
            data: std::slice::from_ref(&raw_xfs),
            parity: std::slice::from_ref(&p0),
            region_size: 65536,
            opts: &force_opts,
        }
        .preview()
        .unwrap();
        assert!(
            force_plan
                .impacts
                .iter()
                .any(|i| matches!(i, PlanImpact::ForeignSignature { .. }))
        );
        assert!(
            force_plan
                .impacts
                .iter()
                .any(|i| matches!(i, PlanImpact::DestroysData { .. }))
        );
        assert!(
            !force_plan
                .impacts
                .iter()
                .any(|i| matches!(i, PlanImpact::AdoptsExistingData { .. }))
        );
        assert!(force_plan.required_confirmations.force);

        let unflagged_opts = pool_create::CreateOptions {
            host_config_dir: Some(host_a.clone()),
            ..Default::default()
        };
        let fallback_plan = pool_create::CreatePoolOp {
            name: "xfsraw",
            data: std::slice::from_ref(&raw_xfs),
            parity: std::slice::from_ref(&p0),
            region_size: 65536,
            opts: &unflagged_opts,
        }
        .preview()
        .unwrap();
        assert!(!fallback_plan.required_confirmations.adopt);
        assert!(fallback_plan.required_confirmations.force);
        assert!(
            fallback_plan
                .impacts
                .iter()
                .any(|i| matches!(i, PlanImpact::ForeignSignature { .. }))
        );
        assert!(
            fallback_plan
                .impacts
                .iter()
                .any(|i| matches!(i, PlanImpact::DestroysData { .. }))
        );
        assert!(
            !fallback_plan
                .impacts
                .iter()
                .any(|i| matches!(i, PlanImpact::AdoptsExistingData { .. }))
        );

        // 2. Undersized parity disk fails during pool create dry-run.
        assert!(
            pool_create::CreatePoolOp {
                name: "tiny",
                data: std::slice::from_ref(&raw_xfs),
                parity: std::slice::from_ref(&tiny_p),
                region_size: 65536,
                opts: &force_opts,
            }
            .preview()
            .is_err(),
            "pool create dry-run must reject undersized parity disk"
        );

        // 3. Torn 1-phase commit (d0 at S+1 with parent_hash == S, p0 still at S) on a
        //    foreign pool: ImportPoolOp::preview() and apply(Some(&plan)) both roll
        //    forward cleanly to S+1 with zero false StalePlan.
        let id0 = dir.path().join("id0.img");
        let ip0 = dir.path().join("ip0.img");
        make_disk(&id0, 12 << 20);
        make_disk(&ip0, 12 << 20);
        let created = pool_create::format_pool_with_options(
            "tornimp",
            std::slice::from_ref(&id0),
            std::slice::from_ref(&ip0),
            65536,
            &pool_create::CreateOptions {
                host_config_dir: Some(host_a),
                ..Default::default()
            },
        )
        .unwrap();
        let d0_layout = find_member_gpt_layout(&id0).unwrap().unwrap();
        let meta_off = d0_layout.meta_start.unwrap();
        let ag = PoolGuid::try_from(created.array_guid).unwrap();
        let d0_file = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(&id0)
            .unwrap();
        let (slot, best) = (0u64..2)
            .filter_map(|s| {
                let mut raw = [0u8; PAGE_SIZE];
                d0_file
                    .read_exact_at(&mut raw, meta_off + s * PAGE_SIZE as u64)
                    .unwrap();
                let decoded = SealedPage::open::<ConfigPage>(&raw)?
                    .decode_and_verify(Some(&ag))
                    .ok()?;
                Some((s, decoded))
            })
            .max_by_key(|(_, d)| d.seqno)
            .unwrap();
        let mut torn = best.meta.clone();
        if let ferraid_core::meta::MemberRoleSpec::Parity {
            ref mut parity_epoch,
            ..
        } = torn.members[1].role_spec
        {
            *parity_epoch = 1;
        }
        let page =
            ConfigPage::encode_page(&torn, best.seqno + 1, best.epoch + 1, best.payload_hash)
                .unwrap();
        d0_file
            .write_all_at(&page, meta_off + (1 - slot) * PAGE_SIZE as u64)
            .unwrap();
        d0_file.sync_all().unwrap();
        drop(d0_file);

        let imp_scan = ScanConfig::only_dir(dir.path());
        let imp_op = pool_admin::ImportPoolOp {
            pool: "tornimp",
            scan: &imp_scan,
            allow_missing_disks: false,
            assume_clean: false,
            rename: None,
            force: false,
            host_config_dir: Some(&host_b),
            run_dir: Some(&run_dir),
        };
        let imp_plan = imp_op.preview().unwrap();
        assert_eq!(imp_plan.config_seqno, best.seqno + 1);
        let imp_rep = imp_op.apply(Some(&imp_plan)).unwrap();
        assert_eq!(imp_rep.array_guid, created.array_guid);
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
            65536,
            &pool_create::CreateOptions {
                config_placement: ConfigPlacement::Host,
                host_config_dir: Some(host_dir.clone()),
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
            &ScanConfig::only_dir(dir.path()),
            Some(&run_dir),
            Some(&host_dir),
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
            config_placement: ConfigPlacement::OnDisk,
            data_init: pool_create::DataInitMode::Fresh,
            host_config_dir: Some(host_dir.clone()),
            ..Default::default()
        };

        let create_out = cmd_pool_create(
            "alpha",
            std::slice::from_ref(&d0),
            &[p0.clone(), p1.clone()],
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

        let scan = ScanConfig::only_dir(dir.path());
        assert_eq!(
            cmd_pool_rename(
                "alpha",
                "beta",
                &scan,
                Some(&run_dir),
                Some(&host_dir),
                json_yes,
            )
            .unwrap()
            .exit_code(),
            0
        );
        assert_eq!(
            cmd_pool_recover(
                "beta",
                &scan,
                false,
                None,
                Some(&run_dir),
                Some(&host_dir),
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
                &[],
                &scan,
                Some(&run_dir),
                &pool_admin::AddOptions {
                    host_config_dir: Some(host_dir.clone()),
                    ..Default::default()
                },
                json_yes,
            )
            .unwrap()
            .exit_code(),
            0
        );

        assert_eq!(
            cmd_disk_remove(
                "beta",
                "parity-1",
                &scan,
                false,
                Some(&run_dir),
                &pool_admin::RemoveOptions {
                    host_config_dir: Some(host_dir.clone()),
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
                Some(&host_dir),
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
            64 << 10,
            &pool_create::CreateOptions {
                config_placement: ConfigPlacement::Host,
                data_init: pool_create::DataInitMode::Fresh,
                host_config_dir: Some(host_dir.clone()),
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
        let scan = ScanConfig::only_dir(dir.path());
        let out = cmd_disk_remove(
            "hostrm",
            "parity-1",
            &scan,
            true,
            Some(&run_dir),
            &pool_admin::RemoveOptions {
                host_config_dir: Some(host_dir),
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
        assert_eq!(env["data"]["parity_resync"], false);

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
            config_placement: ConfigPlacement::OnDisk,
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
            64 << 10,
            &pool_create::CreateOptions {
                config_placement: ConfigPlacement::OnDisk,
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

        // 1. `--dry-run` exits 0 without importing into `host_config_dir`, then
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
                64 << 10,
                &pool_create::CreateOptions {
                    config_placement: ConfigPlacement::OnDisk,
                    data_init: pool_create::DataInitMode::Fresh,
                    host_config_dir: Some(orig_host),
                    ..Default::default()
                },
            )
            .unwrap();

            let scan = ScanConfig::only_dir(dir.path());
            assert_eq!(
                cmd_pool_import(
                    "imp_human",
                    &scan,
                    false,
                    false,
                    None,
                    false,
                    Some(&local_host),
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
                &scan,
                false,
                false,
                None,
                false,
                Some(&local_host),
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
                64 << 10,
                &pool_create::CreateOptions {
                    config_placement: ConfigPlacement::OnDisk,
                    data_init: pool_create::DataInitMode::Fresh,
                    host_config_dir: Some(orig_host),
                    ..Default::default()
                },
            )
            .unwrap();

            let scan = ScanConfig::only_dir(dir.path());
            let outcome = cmd_pool_import(
                "imp_trust",
                &scan,
                false,
                true,
                None,
                false,
                Some(&local_host),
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

        // 3. `--scan-dir` discovery via `ScanConfig`.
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
                64 << 10,
                &pool_create::CreateOptions {
                    config_placement: ConfigPlacement::OnDisk,
                    data_init: pool_create::DataInitMode::Fresh,
                    host_config_dir: Some(orig_host),
                    ..Default::default()
                },
            )
            .unwrap();

            assert_eq!(
                cmd_pool_import(
                    "imp_scan",
                    &ScanConfig::only_dir(&scan_dir),
                    false,
                    false,
                    None,
                    false,
                    Some(&local_host),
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
                64 << 10,
                &pool_create::CreateOptions {
                    config_placement: ConfigPlacement::OnDisk,
                    host_config_dir: Some(orig_host),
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

            let scan = ScanConfig::only_dir(dir.path());
            assert!(
                cmd_pool_import(
                    "imp_corrupt",
                    &scan,
                    false,
                    false,
                    Some("imp_renamed"),
                    false,
                    Some(&local_host),
                    Some(&run_dir),
                    human_yes,
                )
                .is_err(),
                "LocalCorrupt import without --force must fail"
            );

            let outcome = cmd_pool_import(
                "imp_corrupt",
                &scan,
                false,
                false,
                Some("imp_renamed"),
                true,
                Some(&local_host),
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
            64 << 10,
            &pool_create::CreateOptions {
                config_placement: ConfigPlacement::Host,
                data_init: pool_create::DataInitMode::Adopt,
                host_config_dir: Some(host_dir.clone()),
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

        let scan = ScanConfig::only_dir(dir.path());
        // 1. `--dry-run` performs no mutation.
        assert_eq!(
            cmd_disk_rebind(
                "extrebind",
                "data-0",
                &d0_new,
                &scan,
                false,
                Some(&run_dir),
                Some(&host_dir),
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
            &scan,
            false,
            Some(&run_dir),
            Some(&host_dir),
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
        let lp = pool_admin::open_pool_in("extrebind", &scan, Some(&host_dir)).unwrap();
        assert_eq!(lp.disks.get(&d0_new_p1).unwrap().path, new_canon);
        drop(lp);

        // 3. `--json --yes` after moving again increments seqno to 3 and
        //    emits valid JSON + opens cleanly via the second rebound disk.
        let outcome_json = cmd_disk_rebind(
            "extrebind",
            "data-0",
            &d0_new2,
            &scan,
            false,
            Some(&run_dir),
            Some(&host_dir),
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
        let lp2 = pool_admin::open_pool_in("extrebind", &scan, Some(&host_dir)).unwrap();
        assert_eq!(lp2.disks.get(&d0_new2_p1).unwrap().path, new2_canon);
    }

    #[test]
    fn offline_import_plan_is_non_vacuous_and_rebind_and_discovery_propagate_errors() {
        use ferraid_datapath::disk::planner::verify_stateless_plan;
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
        let _created = pool_create::format_pool_with_options(
            "imp_plan",
            std::slice::from_ref(&d0),
            std::slice::from_ref(&p0),
            64 << 10,
            &pool_create::CreateOptions {
                config_placement: ConfigPlacement::OnDisk,
                host_config_dir: Some(orig_host),
                ..Default::default()
            },
        )
        .unwrap();

        // 1. Probing foreign pool before `pool import` yields a REAL non-vacuous plan
        //    (non-zero seqno, real GUID, real FullParityResync impact, non-empty fingerprint).
        let scan = ScanConfig::only_dir(dir.path());
        let plan = pool_admin::ImportPoolOp {
            pool: "imp_plan",
            scan: &scan,
            allow_missing_disks: false,
            assume_clean: false,
            rename: None,
            force: false,
            host_config_dir: Some(&local_host),
            run_dir: Some(&run_dir),
        }
        .preview()
        .unwrap();
        assert!(plan.config_seqno >= 1);
        assert!(
            plan.impacts
                .iter()
                .any(|i| matches!(i, PlanImpact::FullParityResync { bytes } if *bytes > 0)),
            "expected non-zero FullParityResync impact, got: {:?}",
            plan.impacts
        );
        assert!(
            verify_stateless_plan(
                &plan,
                &plan.target_fingerprint,
                plan.config_seqno,
                &ferraid_proto::rpc::ConfirmFlags::default(),
            )
            .is_ok()
        );

        // 2. `disk rebind` rejects missing pool/target cleanly via typed errors.
        let rebind_err = cmd_disk_rebind(
            "imp_plan",
            "data-0",
            Path::new("/nonexistent/ferraid/rebind_dev"),
            &ScanConfig::empty(),
            false,
            Some(&run_dir),
            Some(&local_host),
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
                rebind_err.downcast_ref::<PoolSelectError>(),
                Some(PoolSelectError::NotFound(_))
            ) || matches!(
                rebind_err.downcast_ref::<ferraid_datapath::disk::device::BackingOpenError>(),
                Some(ferraid_datapath::disk::device::BackingOpenError::NotFound { .. })
            ),
            "expected NotFound for missing rebind pool/target, got: {rebind_err:#}"
        );

        // 3. Ambiguous host-pool match MUST propagate PoolSelectError::Ambiguous (never swallowed).
        let ambig_a = dir.path().join("ambig_a");
        let ambig_b = dir.path().join("ambig_b");
        std::fs::create_dir_all(&ambig_a).unwrap();
        std::fs::create_dir_all(&ambig_b).unwrap();
        let mut guids = Vec::new();
        for (idx, hdir) in [&ambig_a, &ambig_b].into_iter().enumerate() {
            let da = dir.path().join(format!("ambig_d{idx}.img"));
            let pa = dir.path().join(format!("ambig_p{idx}.img"));
            make_disk(&da, 8 << 20);
            make_disk(&pa, 8 << 20);
            let rep = pool_create::format_pool_with_options(
                "dup_pool",
                std::slice::from_ref(&da),
                std::slice::from_ref(&pa),
                65536,
                &pool_create::CreateOptions {
                    config_placement: ConfigPlacement::Host,
                    host_config_dir: Some(hdir.clone()),
                    intent_log_dir: Some(dir.path().join(format!("ambig_intent_{idx}"))),
                    ..Default::default()
                },
            )
            .unwrap();
            guids.push(rep.array_guid);
        }
        let src_dir = ambig_b.join(guids[1].to_hex());
        let dst_dir = ambig_a.join(guids[1].to_hex());
        std::fs::create_dir_all(&dst_dir).unwrap();
        std::fs::copy(src_dir.join("config.img"), dst_dir.join("config.img")).unwrap();

        let ambig_err = cmd_pool_rename(
            "dup_pool",
            "renamed",
            &scan,
            Some(&run_dir),
            Some(&ambig_a),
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
                ambig_err.downcast_ref::<PoolSelectError>(),
                Some(PoolSelectError::Ambiguous(_))
            ),
            "expected PoolSelectError::Ambiguous to propagate, got: {ambig_err:#}"
        );
    }

    fn s_args(parts: &[&str]) -> Vec<String> {
        parts.iter().map(|s| (*s).to_string()).collect()
    }

    fn format_on_disk_pool(
        name: &str,
        data: &[PathBuf],
        parity: &[PathBuf],
        host_dir: &Path,
    ) -> Guid {
        pool_create::format_pool_with_options(
            name,
            data,
            parity,
            64 << 10,
            &pool_create::CreateOptions {
                config_placement: ConfigPlacement::OnDisk,
                data_init: pool_create::DataInitMode::Fresh,
                host_config_dir: Some(host_dir.to_path_buf()),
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

        // Base `ConfigPlacement::OnDisk` pool (`base0`), foreign pool (`forpool`),
        // and three 1D+2P pools (`rempool_{human,plain,json}`) for remove -> wipe.
        let (base_d0, base_p0) = (mk20("base_d0.img"), mk20("base_p0.img"));
        let base_guid = format_on_disk_pool(
            "base0",
            std::slice::from_ref(&base_d0),
            std::slice::from_ref(&base_p0),
            &host_dir,
        );

        let (for_d0, for_p0) = (mk20("for_d0.img"), mk20("for_p0.img"));
        let for_guid = format_on_disk_pool(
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
            64 << 10,
            &pool_create::CreateOptions {
                config_placement: ConfigPlacement::Host,
                data_init: pool_create::DataInitMode::Adopt,
                host_config_dir: Some(warn_host.clone()),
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
                let g = format_on_disk_pool(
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
        let scan_s = ps(dir.path());
        let (dry_cd0_s, dry_cp0_s) = (ps(&dry_cd0), ps(&dry_cp0));
        let for_p0_s = ps(&for_p0);
        let (add0_s, reb0_s) = (ps(&add_disks[0]), ps(&reb_targets[0]));
        let rem0_p1_s = ps(&rem_pools[0].4);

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
                    "--scan-dir",
                    &scan_s,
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
                    "--scan-dir",
                    &scan_s,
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
                    "--scan-dir",
                    &scan_s,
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
                    "--scan-dir",
                    &scan_s,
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
                    "--scan-dir",
                    &scan_s,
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
                s_args(&[
                    "disk",
                    "rebind",
                    "rebpool",
                    "data-0",
                    &reb0_s,
                    "--scan-dir",
                    &scan_s,
                    "--dry-run",
                ]),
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
                &s_args(&["pool", "import", "forpool", "--scan-dir", &scan_s, "--yes"]),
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
                    "pool",
                    "rename",
                    old_name,
                    new_name,
                    "--scan-dir",
                    &scan_s,
                    "--yes",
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
                &s_args(&["pool", "recover", "base3", "--scan-dir", &scan_s, "--yes"]),
                emit,
                &CellExpect::ok("pool recover", |d| {
                    assert_eq!(d["pool"], "base3");
                    assert!(d["config_seqno"].is_u64());
                }),
            );
            total_cells += 1;
        }

        for (idx, emit) in EmitMode::ALL.into_iter().enumerate() {
            let add_s = ps(&add_disks[idx]);
            let args = s_args(&[
                "disk",
                "add",
                "base3",
                "--data",
                &add_s,
                "--scan-dir",
                &scan_s,
                "--yes",
            ]);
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
            total_cells += 1;
        }

        for (idx, emit) in EmitMode::ALL.into_iter().enumerate() {
            let (ref name, _, _, _, _) = rem_pools[idx];
            assert_cli_cell(
                &run_dir,
                &host_dir,
                &s_args(&[
                    "disk",
                    "remove",
                    name,
                    "parity-1",
                    "--scan-dir",
                    &scan_s,
                    "--yes",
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
                &s_args(&[
                    "disk",
                    "rebind",
                    "rebpool",
                    "data-0",
                    &reb_s,
                    "--scan-dir",
                    &scan_s,
                    "--yes",
                ]),
                emit,
                &CellExpect::ok("disk rebind", |d| {
                    assert_eq!(d["pool"], "rebpool");
                    assert_eq!(d["rebound"][0]["label"], "data-0");
                }),
            );
            assert_cli_cell(
                &run_dir,
                &host_dir,
                &s_args(&["inspect-config", "base3", "--scan-dir", &scan_s]),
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

        let extra_add_s = ps(&extra_add);
        let (rml_d0, rml_p0, rml_p1) = (
            mk20("rmlock_d0.img"),
            mk20("rmlock_p0.img"),
            mk20("rmlock_p1.img"),
        );
        let rml_guid = pool_create::format_pool_with_options(
            "rmlock",
            std::slice::from_ref(&rml_d0),
            &[rml_p0.clone(), rml_p1.clone()],
            65536,
            &pool_create::CreateOptions {
                host_config_dir: Some(host_dir.clone()),
                ..Default::default()
            },
        )
        .unwrap()
        .array_guid;
        let lock_conflicts: Vec<(&str, Guid, &Path, Vec<String>)> = vec![
            (
                "pool import",
                for_guid,
                &empty_host,
                s_args(&["pool", "import", "forpool", "--scan-dir", &scan_s, "--yes"]),
            ),
            (
                "pool rename",
                base_guid,
                &host_dir,
                s_args(&[
                    "pool",
                    "rename",
                    "base3",
                    "base4",
                    "--scan-dir",
                    &scan_s,
                    "--yes",
                ]),
            ),
            (
                "pool recover",
                base_guid,
                &host_dir,
                s_args(&["pool", "recover", "base3", "--scan-dir", &scan_s, "--yes"]),
            ),
            (
                "disk add",
                base_guid,
                &host_dir,
                s_args(&[
                    "disk",
                    "add",
                    "base3",
                    "--data",
                    &extra_add_s,
                    "--scan-dir",
                    &scan_s,
                    "--yes",
                ]),
            ),
            (
                "disk remove",
                rml_guid,
                &host_dir,
                s_args(&[
                    "disk",
                    "remove",
                    "rmlock",
                    "parity-1",
                    "--scan-dir",
                    &scan_s,
                    "--yes",
                ]),
            ),
            (
                "disk rebind",
                reb_guid,
                &warn_host,
                s_args(&[
                    "disk",
                    "rebind",
                    "rebpool",
                    "data-0",
                    &reb0_s,
                    "--scan-dir",
                    &scan_s,
                    "--yes",
                ]),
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
                    "--scan-dir",
                    &scan_s,
                    "--yes",
                ]),
            ),
            (
                "pool rename",
                &host_dir,
                s_args(&[
                    "pool",
                    "rename",
                    "base3",
                    "../bad",
                    "--scan-dir",
                    &scan_s,
                    "--yes",
                ]),
            ),
            (
                "pool recover",
                &host_dir,
                s_args(&[
                    "pool",
                    "recover",
                    "ghostpool",
                    "--scan-dir",
                    &scan_s,
                    "--yes",
                ]),
            ),
            (
                "disk add",
                &host_dir,
                s_args(&[
                    "disk",
                    "add",
                    "ghostpool",
                    "--data",
                    &extra_add_s,
                    "--scan-dir",
                    &scan_s,
                    "--yes",
                ]),
            ),
            (
                "disk remove",
                &host_dir,
                s_args(&[
                    "disk",
                    "remove",
                    "base3",
                    "parity-9",
                    "--scan-dir",
                    &scan_s,
                    "--yes",
                ]),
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
                    "--scan-dir",
                    &scan_s,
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

    #[test]
    fn cli_pool_recover_accept_replica_displays_conflict_table_and_resolves_split_brain() {
        use clap::Parser as _;
        use ferraid_core::format::config_page::ConfigPage;
        use ferraid_core::format::sealed::{PAGE_SIZE, SealedPage};
        use ferraid_core::meta::{PoolGuid, PoolName};
        use std::os::unix::fs::FileExt;

        let dir = tempdir();
        let run_dir = dir.path().join("run");
        let host_dir = dir.path().join("host");
        std::fs::create_dir_all(&run_dir).unwrap();
        std::fs::create_dir_all(&host_dir).unwrap();

        let d0 = dir.path().join("d0.img");
        let p0 = dir.path().join("p0.img");
        make_disk(&d0, 12 << 20);
        make_disk(&p0, 12 << 20);
        let created = pool_create::format_pool_with_options(
            "splitcli",
            std::slice::from_ref(&d0),
            std::slice::from_ref(&p0),
            65536,
            &pool_create::CreateOptions {
                host_config_dir: Some(host_dir.clone()),
                ..Default::default()
            },
        )
        .unwrap();
        let ag = PoolGuid::try_from(created.array_guid).unwrap();

        // Induce same-seqno split-brain: d0 gets seqno=2 ("splitcli"), p0 gets seqno=2 ("othername").
        let write_fork = |path: &Path, new_name: &str| {
            let layout = find_member_gpt_layout(path).unwrap().unwrap();
            let meta_off = layout.meta_start.unwrap();
            let f = std::fs::OpenOptions::new()
                .read(true)
                .write(true)
                .open(path)
                .unwrap();
            let (slot, cur) = (0u64..2)
                .filter_map(|s| {
                    let mut raw = [0u8; PAGE_SIZE];
                    f.read_exact_at(&mut raw, meta_off + s * PAGE_SIZE as u64)
                        .unwrap();
                    let dec = SealedPage::open::<ConfigPage>(&raw)?
                        .decode_and_verify(Some(&ag))
                        .ok()?;
                    Some((s, dec))
                })
                .max_by_key(|(_, d)| d.seqno)
                .unwrap();
            let mut next = cur.meta.clone();
            next.array_name = PoolName::new(new_name).unwrap();
            let page =
                ConfigPage::encode_page(&next, cur.seqno + 1, cur.epoch + 1, cur.payload_hash)
                    .unwrap();
            f.write_all_at(&page, meta_off + (1 - slot) * PAGE_SIZE as u64)
                .unwrap();
            f.sync_all().unwrap();
        };
        write_fork(&d0, "split_d0");
        write_fork(&p0, "split_p0");

        let scan_s = dir.path().display().to_string();
        let guid_hex = created.array_guid.to_hex();

        // 1. Plain `ferraid pool recover <guid>` without `--accept-replica` fails and
        //    emits the structured replica table + `--accept-replica` hint on stderr.
        let cli_fail = crate::cli::Cli::try_parse_from([
            "ferraid",
            "--run-dir",
            &run_dir.display().to_string(),
            "--host-config-dir",
            &host_dir.display().to_string(),
            "--scan-dir",
            &scan_s,
            "pool",
            "recover",
            &guid_hex,
            "--yes",
        ])
        .unwrap();
        let err = crate::cli::dispatch(cli_fail).unwrap_err();
        let mut stdout = Vec::new();
        let mut stderr = Vec::new();
        let code = crate::output::emit_error(&err, false, &mut stdout, &mut stderr);
        assert_eq!(code, 1);
        assert!(stdout.is_empty());
        let err_s = String::from_utf8(stderr).unwrap();
        assert!(err_s.contains("REPLICA"), "stderr:\n{err_s}");
        assert!(err_s.contains("PAYLOAD_HASH"), "stderr:\n{err_s}");
        assert!(
            err_s.contains("ferraid pool recover --accept-replica <target> <pool>"),
            "stderr:\n{err_s}"
        );

        // 2. `ferraid pool recover <guid> --accept-replica data-0 --yes` resolves split-brain.
        let cli_ok = crate::cli::Cli::try_parse_from([
            "ferraid",
            "--run-dir",
            &run_dir.display().to_string(),
            "--host-config-dir",
            &host_dir.display().to_string(),
            "--scan-dir",
            &scan_s,
            "pool",
            "recover",
            &guid_hex,
            "--accept-replica",
            "data-0",
            "--yes",
            "--json",
        ])
        .unwrap();
        let out = crate::cli::dispatch(cli_ok).unwrap();
        assert_eq!(out.exit_code(), 0);
        let mut json_buf = Vec::new();
        crate::output::emit_outcome(&out, true, &mut json_buf).unwrap();
        let env: serde_json::Value = serde_json::from_slice(&json_buf).unwrap();
        assert_eq!(env["status"], "ok");
        assert_eq!(env["data"]["pool"], "split_d0");
        assert_eq!(env["data"]["config_seqno"], 3);
        assert_eq!(env["data"]["replicas_synced"], 3);
    }

    #[test]
    fn pool_create_and_import_missing_systemd_unit_hint_is_human_only() {
        let guid = Guid([0x2a; 16]);
        let guid_hex = guid.to_hex();

        let create_rep = pool_create::FormatReport {
            array_guid: guid,
            config_placement: ConfigPlacement::OnDisk,
            disks: vec![pool_create::FormatDiskReport {
                label: "data-0".into(),
                guid: Guid([0x01; 16]),
                path: PathBuf::from("/dev/sda"),
                role: MemberRole::Data,
                usable_bytes: 16 << 20,
                meta_bytes: 1 << 20,
            }],
            parity_cover: 16 << 20,
            regions_to_sync: 256,
            config_redundancy_warning: None,
        };
        let create_missing = format_pool_create_outcome("tank", &create_rep, false).unwrap();
        let create_present = format_pool_create_outcome("tank", &create_rep, true).unwrap();

        let mut human_missing = Vec::new();
        let mut human_present = Vec::new();
        let mut json_missing = Vec::new();
        let mut json_present = Vec::new();
        crate::output::emit_outcome(&create_missing, false, &mut human_missing).unwrap();
        crate::output::emit_outcome(&create_present, false, &mut human_present).unwrap();
        crate::output::emit_outcome(&create_missing, true, &mut json_missing).unwrap();
        crate::output::emit_outcome(&create_present, true, &mut json_present).unwrap();

        let create_missing_s = String::from_utf8(human_missing).unwrap();
        let create_present_s = String::from_utf8(human_present).unwrap();
        assert!(
            create_missing_s.contains("ferraid@.service"),
            "{create_missing_s}"
        );
        assert!(
            create_missing_s.contains("packaging/systemd/ferraid@.service"),
            "{create_missing_s}"
        );
        assert!(
            create_missing_s.contains("ferraid up --foreground tank"),
            "{create_missing_s}"
        );
        assert!(
            create_missing_s.contains(&format!("ferraid serve {guid_hex}")),
            "{create_missing_s}"
        );
        assert!(!create_missing_s.contains("sudo ferraid"));
        assert!(!create_present_s.contains("ferraid@.service"));
        assert_eq!(
            json_missing, json_present,
            "pool create --json output must stay unchanged regardless of systemd unit presence"
        );

        let import_rep = pool_admin::ImportReport {
            array_name: "vault".into(),
            array_guid: guid,
            config_placement: ConfigPlacement::OnDisk,
            seqno: 4,
            assumed_clean: false,
            epochs_bumped: 1,
            was_foreign: true,
            config_path: PathBuf::from("/var/lib/ferraid/pools/x/config.img"),
        };
        let imp_missing =
            format_pool_import_outcome(&import_rep, RenderStyle::PLAIN, false).unwrap();
        let imp_present =
            format_pool_import_outcome(&import_rep, RenderStyle::PLAIN, true).unwrap();

        let mut imp_h_miss = Vec::new();
        let mut imp_h_pres = Vec::new();
        let mut imp_j_miss = Vec::new();
        let mut imp_j_pres = Vec::new();
        crate::output::emit_outcome(&imp_missing, false, &mut imp_h_miss).unwrap();
        crate::output::emit_outcome(&imp_present, false, &mut imp_h_pres).unwrap();
        crate::output::emit_outcome(&imp_missing, true, &mut imp_j_miss).unwrap();
        crate::output::emit_outcome(&imp_present, true, &mut imp_j_pres).unwrap();

        let imp_miss_s = String::from_utf8(imp_h_miss).unwrap();
        let imp_pres_s = String::from_utf8(imp_h_pres).unwrap();
        assert!(imp_miss_s.contains("ferraid@.service"), "{imp_miss_s}");
        assert!(
            imp_miss_s.contains("packaging/systemd/ferraid@.service"),
            "{imp_miss_s}"
        );
        assert!(
            imp_miss_s.contains("ferraid up --foreground vault"),
            "{imp_miss_s}"
        );
        assert!(
            imp_miss_s.contains(&format!("ferraid serve {guid_hex}")),
            "{imp_miss_s}"
        );
        assert!(!imp_pres_s.contains("ferraid@.service"));
        assert_eq!(
            imp_j_miss, imp_j_pres,
            "pool import --json output must stay unchanged regardless of systemd unit presence"
        );
    }

    #[test]
    fn run_offline_op_single_pass_yes_skips_preview_and_dry_run_wins() {
        use ferraid_proto::rpc::{ActionPlan, ConfirmFlags};
        use std::cell::Cell;

        struct CountingOp {
            previews: Cell<usize>,
            applies: Cell<usize>,
            last_expected_was_some: Cell<Option<bool>>,
            fail_mount: bool,
        }

        impl OfflineOp for CountingOp {
            type Report = ();

            fn preview(&self) -> Result<ActionPlan> {
                self.previews.set(self.previews.get() + 1);
                Ok(ActionPlan {
                    summary: "counting test op".into(),
                    config_seqno: 1,
                    target_fingerprint: "0123456789abcdef0123456789abcdef".into(),
                    impacts: Vec::new(),
                    required_confirmations: ConfirmFlags::default(),
                })
            }

            fn apply(&self, expected: Option<&ActionPlan>) -> Result<()> {
                self.applies.set(self.applies.get() + 1);
                self.last_expected_was_some.set(Some(expected.is_some()));
                if self.fail_mount {
                    use ferraid_datapath::disk::device::{BackingIdentity, DeviceKey};
                    use ferraid_datapath::disk::preflight::{
                        InspectedDevice, SignatureSummary, ensure_unmounted_and_unheld,
                    };
                    use ferraid_proto::rpc::VdevMount;
                    let mounted = InspectedDevice {
                        path: PathBuf::from("/dev/sda1"),
                        identity: BackingIdentity {
                            is_block: true,
                            is_partition: true,
                            len_bytes: 16 << 20,
                            logical_bs: 512,
                            physical_bs: 4096,
                            key: DeviceKey::Block(8, 1),
                            dev_num: (8, 1),
                        },
                        signatures: Vec::new(),
                        summary: SignatureSummary {
                            is_blank: true,
                            has_ferraid: false,
                            has_lvm2: false,
                            has_mdadm: false,
                            has_legacy_mbr: false,
                            has_gpt: false,
                            fs_sig: None,
                        },
                        mounts: vec![VdevMount {
                            mountpoint: "/mnt/data".into(),
                            fstype: "ext4".into(),
                            read_only: false,
                            source: "/dev/sda1".into(),
                        }],
                        holders: Vec::new(),
                    };
                    ensure_unmounted_and_unheld(&mounted)?;
                }
                Ok(())
            }
        }

        let make_op = |fail_mount| CountingOp {
            previews: Cell::new(0),
            applies: Cell::new(0),
            last_expected_was_some: Cell::new(None),
            fail_mount,
        };

        // 1. `--yes` without `--dry-run`: single-pass `apply(None)` with 0 preview calls.
        let op_yes = make_op(false);
        let out = run_offline_op(
            &op_yes,
            PlanConfirmArgs {
                dry_run: false,
                yes: true,
                json: false,
                style: RenderStyle::PLAIN,
            },
            |()| CommandOutcome::ok("done", &serde_json::json!({})),
        )
        .unwrap();
        assert_eq!(out.exit_code(), 0);
        assert_eq!(op_yes.previews.get(), 0);
        assert_eq!(op_yes.applies.get(), 1);
        assert_eq!(op_yes.last_expected_was_some.get(), Some(false));

        // 2. `--dry-run` (even combined with `--yes`) runs ONLY `preview()` and never `apply()`.
        for yes in [false, true] {
            let op_dry = make_op(false);
            let dry = run_offline_op(
                &op_dry,
                PlanConfirmArgs {
                    dry_run: true,
                    yes,
                    json: true,
                    style: RenderStyle::PLAIN,
                },
                |()| unreachable!("dry-run must not render apply report"),
            )
            .unwrap();
            assert_eq!(dry.exit_code(), 0);
            assert_eq!(op_dry.previews.get(), 1);
            assert_eq!(op_dry.applies.get(), 0);
        }

        // 3. Single-pass `--yes` enforces active-mount guard inside `apply(None)`.
        let op_mounted = make_op(true);
        let err = run_offline_op(
            &op_mounted,
            PlanConfirmArgs {
                dry_run: false,
                yes: true,
                json: false,
                style: RenderStyle::PLAIN,
            },
            |()| unreachable!("mounted guard must abort apply"),
        )
        .unwrap_err();
        assert_eq!(op_mounted.previews.get(), 0);
        assert_eq!(op_mounted.applies.get(), 1);
        assert!(
            matches!(
                err.downcast_ref::<PlanError>(),
                Some(PlanError::PreFlightFailed(_))
            ),
            "expected PlanError::PreFlightFailed, got: {err:#}"
        );
    }

    #[test]
    fn single_pass_yes_enforces_confirm_pool_pool_member_adopt_and_local_corrupt_guards() {
        use std::os::unix::fs::FileExt;

        let dir = tempdir();
        let run_dir = dir.path().join("run");
        let host_dir = dir.path().join("host");
        let import_host = dir.path().join("import_host");
        std::fs::create_dir_all(&run_dir).unwrap();
        std::fs::create_dir_all(&host_dir).unwrap();
        std::fs::create_dir_all(&import_host).unwrap();

        let d0 = dir.path().join("d0.img");
        let p0 = dir.path().join("p0.img");
        make_disk(&d0, 16 << 20);
        make_disk(&p0, 16 << 20);
        let created = pool_create::format_pool_with_options(
            "guardpool",
            std::slice::from_ref(&d0),
            std::slice::from_ref(&p0),
            64 << 10,
            &pool_create::CreateOptions {
                config_placement: ConfigPlacement::OnDisk,
                host_config_dir: Some(host_dir.clone()),
                ..Default::default()
            },
        )
        .unwrap();

        let yes_args = PlanConfirmArgs {
            dry_run: false,
            yes: true,
            json: true,
            style: RenderStyle::PLAIN,
        };

        // 1. Missing/empty and mismatched `--confirm-pool` on `disk wipe --yes` fail
        //    and leave on-disk GPT/config metadata intact.
        for bad_confirm in ["", "   ", "wrongpool"] {
            let err = cmd_disk_wipe(
                std::slice::from_ref(&p0),
                bad_confirm,
                true,
                Some(&run_dir),
                Some(&host_dir),
                yes_args,
            )
            .unwrap_err();
            assert!(
                format!("{err:#}").contains("confirm-pool")
                    || format!("{err:#}").contains("belong to pool"),
                "confirm={bad_confirm:?}, got: {err:#}"
            );
        }
        assert!(
            find_member_gpt_layout(&p0).unwrap().is_some(),
            "failed wipe must not erase GPT/config metadata"
        );

        // 2. `disk add --force --yes` still enforces `ensure_not_pool_member` in
        //    single-pass mode across both OnDisk and Host pools (tested via a
        //    separate copy outside `scan` carrying the active member's GPT UUID).
        let scan = ScanConfig::only_dir(dir.path());
        let copy_dir = tempdir();
        let d0_copy = copy_dir.path().join("d0_copy.img");
        std::fs::copy(&d0, &d0_copy).unwrap();
        let err_member = cmd_disk_add(
            "guardpool",
            std::slice::from_ref(&d0_copy),
            &[],
            &scan,
            Some(&run_dir),
            &pool_admin::AddOptions {
                force: true,
                host_config_dir: Some(host_dir.clone()),
                ..Default::default()
            },
            yes_args,
        )
        .unwrap_err();
        assert!(
            matches!(
                err_member.downcast_ref::<PlanError>(),
                Some(PlanError::PreFlightFailed(_))
            ),
            "expected PreFlightFailed on active-member add, got: {err_member:#}"
        );

        let hd0 = dir.path().join("hd0.img");
        let hp0 = dir.path().join("hp0.img");
        make_disk(&hd0, 16 << 20);
        make_disk(&hp0, 16 << 20);
        pool_create::format_pool_with_options(
            "hostguard",
            std::slice::from_ref(&hd0),
            std::slice::from_ref(&hp0),
            64 << 10,
            &pool_create::CreateOptions {
                config_placement: ConfigPlacement::Host,
                host_config_dir: Some(host_dir.clone()),
                intent_log_dir: Some(dir.path().join("host_intent")),
                ..Default::default()
            },
        )
        .unwrap();
        let hd0_copy = copy_dir.path().join("hd0_copy.img");
        std::fs::copy(&hd0, &hd0_copy).unwrap();
        let err_host_member = cmd_disk_add(
            "hostguard",
            std::slice::from_ref(&hd0_copy),
            &[],
            &scan,
            Some(&run_dir),
            &pool_admin::AddOptions {
                force: true,
                host_config_dir: Some(host_dir.clone()),
                ..Default::default()
            },
            yes_args,
        )
        .unwrap_err();
        assert!(
            matches!(
                err_host_member.downcast_ref::<PlanError>(),
                Some(PlanError::PreFlightFailed(_))
            ),
            "expected ensure_not_pool_member PreFlightFailed, got: {err_host_member:#}"
        );

        // 3. `pool create --yes` on a populated data disk without `--keep-existing-data`
        //    or `--force` refuses without mutating the disk.
        let pop = dir.path().join("populated.img");
        let fresh_p = dir.path().join("fresh_p.img");
        make_disk(&pop, 16 << 20);
        make_disk(&fresh_p, 16 << 20);
        std::fs::OpenOptions::new()
            .write(true)
            .open(&pop)
            .unwrap()
            .write_all_at(b"XFSB", 0)
            .unwrap();
        let err_pop = cmd_pool_create(
            "popfail",
            std::slice::from_ref(&pop),
            std::slice::from_ref(&fresh_p),
            64 << 10,
            &pool_create::CreateOptions {
                host_config_dir: Some(host_dir.clone()),
                ..Default::default()
            },
            yes_args,
        )
        .unwrap_err();
        assert!(
            matches!(
                err_pop.downcast_ref::<PlanError>(),
                Some(PlanError::PreFlightFailed(_))
            ),
            "expected PreFlightFailed on non-blank data disk, got: {err_pop:#}"
        );
        let mut magic = [0u8; 4];
        std::fs::File::open(&pop)
            .unwrap()
            .read_exact_at(&mut magic, 0)
            .unwrap();
        assert_eq!(&magic, b"XFSB", "populated disk must remain untouched");

        // 3b. `pool create --keep-existing-data --yes` adopts an existing GPT disk zero-touch
        //     in single-pass mode, preserving its existing Partition 1 UUID.
        let adopt_d = dir.path().join("adopt_d0.img");
        let adopt_p = dir.path().join("adopt_p0.img");
        make_gpt_disk(&adopt_d, 16 << 20, "adopt_d0");
        make_disk(&adopt_p, 20 << 20);
        let orig_p1_uuid = find_member_gpt_layout(&adopt_d)
            .unwrap()
            .unwrap()
            .payload_part_uuid;
        let adopt_out = cmd_pool_create(
            "adoptpool",
            std::slice::from_ref(&adopt_d),
            std::slice::from_ref(&adopt_p),
            64 << 10,
            &pool_create::CreateOptions {
                data_init: pool_create::DataInitMode::Adopt,
                host_config_dir: Some(host_dir),
                ..Default::default()
            },
            yes_args,
        )
        .unwrap();
        assert_eq!(adopt_out.exit_code(), 0);
        assert_eq!(
            find_member_gpt_layout(&adopt_d)
                .unwrap()
                .unwrap()
                .payload_part_uuid,
            orig_p1_uuid,
            "single-pass --keep-existing-data --yes must stay zero-touch"
        );

        // 4. `pool import --yes` on `LocalCorrupt` without `--force` returns typed
        //    `PlanError::MissingConfirmation` and leaves the corrupt `config.img` untouched.
        let corrupt_cfg = import_host
            .join(created.array_guid.to_hex())
            .join("config.img");
        std::fs::create_dir_all(corrupt_cfg.parent().unwrap()).unwrap();
        std::fs::write(&corrupt_cfg, b"bad").unwrap();
        let err_corrupt = cmd_pool_import(
            "guardpool",
            &scan,
            false,
            true,
            None,
            false,
            Some(&import_host),
            Some(&run_dir),
            yes_args,
        )
        .unwrap_err();
        assert!(
            matches!(
                err_corrupt.downcast_ref::<PlanError>(),
                Some(PlanError::MissingConfirmation(_))
            ),
            "expected PlanError::MissingConfirmation for LocalCorrupt without --force, got: {err_corrupt:#}"
        );
        assert_eq!(std::fs::read(&corrupt_cfg).unwrap(), b"bad");
    }

    #[test]
    fn cli_invalid_scan_dir_fails_loudly_and_up_without_foreground_refuses_scan_dir() {
        use clap::Parser as _;

        let dir = tempdir();
        let run_dir = dir.path().join("run");
        let host_dir = dir.path().join("host");
        let scan_dir = dir.path().join("disks");
        std::fs::create_dir_all(&run_dir).unwrap();
        std::fs::create_dir_all(&host_dir).unwrap();
        std::fs::create_dir_all(&scan_dir).unwrap();

        let d0 = scan_dir.join("d0.img");
        let p0 = scan_dir.join("p0.img");
        make_disk(&d0, 16 << 20);
        make_disk(&p0, 16 << 20);
        pool_create::format_pool_with_options(
            "upcli",
            std::slice::from_ref(&d0),
            std::slice::from_ref(&p0),
            64 << 10,
            &pool_create::CreateOptions {
                config_placement: ConfigPlacement::OnDisk,
                host_config_dir: Some(host_dir.clone()),
                ..Default::default()
            },
        )
        .unwrap();

        // 1. Non-existent explicit `--scan-dir` fails loudly.
        let bogus_dir = dir.path().join("no_such_scan_dir");
        let cli_bad_scan = crate::cli::Cli::try_parse_from([
            "ferraid",
            "--run-dir",
            &run_dir.display().to_string(),
            "--host-config-dir",
            &host_dir.display().to_string(),
            "--scan-dir",
            &bogus_dir.display().to_string(),
            "pool",
            "list",
        ])
        .unwrap();
        let bad_err = crate::cli::dispatch(cli_bad_scan).unwrap_err();
        let bad_msg = format!("{bad_err:#}");
        assert!(
            bad_msg.contains("no_such_scan_dir"),
            "missing explicit --scan-dir must fail loudly naming the dir, got: {bad_msg}"
        );

        // 2. `ferraid up <pool> --scan-dir <dir>` without `--foreground` refuses loudly
        //    instructing `FERRAID_SCAN_DIRS` in `/etc/default/ferraid` or `--foreground`.
        let cli_up = crate::cli::Cli::try_parse_from([
            "ferraid",
            "--run-dir",
            &run_dir.display().to_string(),
            "--host-config-dir",
            &host_dir.display().to_string(),
            "--scan-dir",
            &scan_dir.display().to_string(),
            "up",
            "upcli",
        ])
        .unwrap();
        let up_err = crate::cli::dispatch(cli_up).unwrap_err();
        let up_msg = format!("{up_err:#}");
        assert!(
            up_msg.contains("FERRAID_SCAN_DIRS")
                && up_msg.contains("/etc/default/ferraid")
                && up_msg.contains("--foreground"),
            "up without --foreground must refuse --scan-dir cleanly, got: {up_msg}"
        );
    }

    #[test]
    fn disk_add_non_blank_preview_warns_red_and_adopt_requires_parity_invalidation_flag() {
        use std::os::unix::fs::FileExt;

        let dir = tempdir();
        let run_dir = dir.path().join("run");
        let host_dir = dir.path().join("var");
        std::fs::create_dir_all(&run_dir).unwrap();
        std::fs::create_dir_all(&host_dir).unwrap();

        let d0 = dir.path().join("d0.img");
        let p0 = dir.path().join("p0.img");
        let d_existing = dir.path().join("d_existing.img");
        make_disk(&d0, 12 << 20);
        make_disk(&p0, 16 << 20);
        make_disk(&d_existing, 12 << 20);
        make_gpt_disk(&d_existing, 12 << 20, "existing-data");
        // Stamp XFS inside GPT partition 1 (1 MiB offset).
        std::fs::OpenOptions::new()
            .write(true)
            .open(&d_existing)
            .unwrap()
            .write_all_at(b"XFSB", 1 << 20)
            .unwrap();

        pool_create::format_pool_with_options(
            "guardpool",
            std::slice::from_ref(&d0),
            std::slice::from_ref(&p0),
            64 << 10,
            &pool_create::CreateOptions {
                config_placement: ConfigPlacement::OnDisk,
                data_init: pool_create::DataInitMode::Fresh,
                host_config_dir: Some(host_dir.clone()),
                ..Default::default()
            },
        )
        .unwrap();

        let scan = ScanConfig::only_dir(dir.path());
        let dry_fancy = PlanConfirmArgs {
            dry_run: true,
            yes: false,
            json: false,
            style: RenderStyle::FANCY,
        };
        let yes_plain = PlanConfirmArgs {
            dry_run: false,
            yes: true,
            json: false,
            style: RenderStyle::PLAIN,
        };

        // 1. Unflagged `disk add --data --dry-run` on non-blank GPT+XFS disk must emit
        //    red DestroysData + ForeignSignature (including inner XFS in GPT part 1) +
        //    REQUIRED FLAGS: --force (never AdoptsExistingData).
        let unflagged_out = cmd_disk_add(
            "guardpool",
            std::slice::from_ref(&d_existing),
            &[],
            &scan,
            Some(&run_dir),
            &pool_admin::AddOptions {
                clear_mode: pool_admin::DataClearMode::Clear,
                host_config_dir: Some(host_dir.clone()),
                ..Default::default()
            },
            dry_fancy,
        )
        .unwrap();
        let mut unflagged_buf = Vec::new();
        crate::output::emit_outcome(&unflagged_out, false, &mut unflagged_buf).unwrap();
        let unflagged_txt = String::from_utf8(unflagged_buf).unwrap();
        assert!(
            unflagged_txt.contains(&RenderStyle::FANCY.red("DestroysData")),
            "expected red DestroysData:\n{unflagged_txt}"
        );
        assert!(
            unflagged_txt.contains(&RenderStyle::FANCY.red("ZeroFillsDevice")),
            "expected red ZeroFillsDevice:\n{unflagged_txt}"
        );
        assert!(
            unflagged_txt.contains("ALL EXISTING DATA WILL BE DESTROYED"),
            "expected unmistakable destructive wording:\n{unflagged_txt}"
        );
        assert!(
            unflagged_txt.contains("Xfs filesystem in GPT part 1"),
            "expected inner GPT XFS signature:\n{unflagged_txt}"
        );
        assert!(
            !unflagged_txt.contains("AdoptsExistingData"),
            "unflagged disk add must never suggest adoption:\n{unflagged_txt}"
        );
        assert!(
            unflagged_txt.contains("--force"),
            "expected --force in required flags:\n{unflagged_txt}"
        );

        // 2. `disk add --data --keep-existing-data --dry-run` shows BOTH required flags,
        //    while `--yes` without `--allow-parity-invalidation` fails with MissingConfirmation.
        let adopt_only_opts = pool_admin::AddOptions {
            data_init: pool_create::DataInitMode::Adopt,
            allow_parity_invalidation: false,
            host_config_dir: Some(host_dir.clone()),
            ..Default::default()
        };
        let adopt_dry = cmd_disk_add(
            "guardpool",
            std::slice::from_ref(&d_existing),
            &[],
            &scan,
            Some(&run_dir),
            &adopt_only_opts,
            PlanConfirmArgs {
                dry_run: true,
                yes: false,
                json: false,
                style: RenderStyle::PLAIN,
            },
        )
        .unwrap();
        let mut adopt_dry_buf = Vec::new();
        crate::output::emit_outcome(&adopt_dry, false, &mut adopt_dry_buf).unwrap();
        let adopt_dry_txt = String::from_utf8(adopt_dry_buf).unwrap();
        assert!(
            adopt_dry_txt.contains("--keep-existing-data --allow-parity-invalidation"),
            "expected paired required flags in dry-run:\n{adopt_dry_txt}"
        );

        let err_missing = cmd_disk_add(
            "guardpool",
            std::slice::from_ref(&d_existing),
            &[],
            &scan,
            Some(&run_dir),
            &adopt_only_opts,
            yes_plain,
        )
        .unwrap_err();
        assert!(
            matches!(
                err_missing.downcast_ref::<PlanError>(),
                Some(PlanError::MissingConfirmation(msg))
                    if msg.contains("--allow-parity-invalidation")
            ),
            "expected MissingConfirmation for missing --allow-parity-invalidation, got: {err_missing:#}"
        );

        // 3. Pairing `--keep-existing-data --allow-parity-invalidation --yes` succeeds!
        let adopt_ok = cmd_disk_add(
            "guardpool",
            std::slice::from_ref(&d_existing),
            &[],
            &scan,
            Some(&run_dir),
            &pool_admin::AddOptions {
                data_init: pool_create::DataInitMode::Adopt,
                allow_parity_invalidation: true,
                host_config_dir: Some(host_dir),
                ..Default::default()
            },
            yes_plain,
        )
        .unwrap();
        assert_eq!(adopt_ok.exit_code(), 0);
    }

    #[test]
    fn disk_add_parity_prints_online_background_sync_wording() {
        let dir = tempdir();
        let host_dir = dir.path().join("host");
        let run_dir = dir.path().join("run");
        std::fs::create_dir_all(&host_dir).unwrap();
        std::fs::create_dir_all(&run_dir).unwrap();
        let d0 = dir.path().join("d0.img");
        let p0 = dir.path().join("p0.img");
        let p1 = dir.path().join("p1.img");
        make_disk(&d0, 12 << 20);
        make_disk(&p0, 12 << 20);
        make_disk(&p1, 12 << 20);

        pool_create::format_pool_with_options(
            "parmsg",
            std::slice::from_ref(&d0),
            std::slice::from_ref(&p0),
            65536,
            &pool_create::CreateOptions {
                host_config_dir: Some(host_dir.clone()),
                ..Default::default()
            },
        )
        .unwrap();

        let scan = ScanConfig::only_dir(dir.path());
        let out = cmd_disk_add(
            "parmsg",
            &[],
            std::slice::from_ref(&p1),
            &scan,
            Some(&run_dir),
            &pool_admin::AddOptions {
                host_config_dir: Some(host_dir),
                ..Default::default()
            },
            PlanConfirmArgs {
                dry_run: false,
                yes: true,
                json: false,
                style: RenderStyle::PLAIN,
            },
        )
        .unwrap();
        let mut buf = Vec::new();
        assert_eq!(
            crate::output::emit_outcome(&out, false, &mut buf).unwrap(),
            0
        );
        let text = String::from_utf8(buf).unwrap();
        assert!(
            text.contains("committed as syncing") && text.contains("online in the background"),
            "expected online background sync wording, got:\n{text}"
        );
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
