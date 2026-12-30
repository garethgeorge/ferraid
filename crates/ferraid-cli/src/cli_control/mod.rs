//! Control-plane RPC clients: `status` (single-pool, `--all`),
//! `top`, `events` (snapshot + `--follow`), `scrub` / `--verify-only`,
//! cooperative job control (`cancel`/`pause`/`resume`), and online
//! `PreviewPlan -> Execute` mutations (`disk fail`/`replace`/`reattach`).

mod events;
mod jobs;
mod status;
#[cfg(test)]
mod tests;

#[cfg(any(feature = "tui", test))]
pub(crate) use events::EventCursor;
pub use events::cmd_events;
pub(crate) use jobs::cmd_scrub_with_interval;
pub use jobs::{cmd_job_control, cmd_scrub};
pub use status::{cmd_pool_list, cmd_status, cmd_status_formatted, cmd_top};

use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use anyhow::{Result, bail};
use ferraid_control::control::ipc::{self, IpcClient};
use ferraid_control::control::pool_service::{
    CliExitError, DownOutcome, KnownPool, MountedVdevsRefusal, down_pool, resolve_live_pool,
};
#[cfg(test)]
use ferraid_control::control::pool_service::{PoolLiveness, discover_all_pools};
use ferraid_core::array::OpKind;
use ferraid_core::meta::MemberRole;
use ferraid_datapath::disk::pool_lock::resolve_run_dir;
use ferraid_proto::rpc::{
    ActionPlan, ConfirmFlags, ConflictReason, JobHandle, PlanAction, StatusInfo,
};

use crate::cli::{PlanConfirmArgs, PlanConfirmOutcome, confirm_action_plan};
use crate::output::CommandOutcome;
use crate::render::{self, RenderStyle, stdout_is_tty};

use self::jobs::finish_online_rebuild_with_interval;

const VANISH_GRACE: Duration = Duration::from_secs(5);

pub(super) fn fetch_status(admin_sock: &Path, mon_sock: &Path) -> Result<(StatusInfo, PathBuf)> {
    let client = IpcClient::connect_read_only(admin_sock, mon_sock)?;
    let chosen = client.path().to_path_buf();
    let info = client.status()?;
    Ok((info, chosen))
}

pub(super) fn fetch_status_watch(
    admin_sock: &Path,
    mon_sock: &Path,
    expected_boot_id: u64,
) -> Result<StatusInfo> {
    let deadline = Instant::now() + VANISH_GRACE;
    loop {
        match IpcClient::read_only(admin_sock, mon_sock).status() {
            Ok(info) => {
                if info.boot_id != expected_boot_id {
                    bail!(
                        "operation outcome unknown: the daemon restarted (boot_id changed from {} to {}); \
                         re-check with `ferraid status`",
                        expected_boot_id,
                        info.boot_id
                    );
                }
                return Ok(info);
            }
            Err(e) if e.is_disconnected() || matches!(e, ipc::RpcClientError::Timeout) => {
                if Instant::now() >= deadline {
                    bail!(
                        "operation outcome unknown: the daemon stopped answering ({e}); \
                         the operation may still be running -- re-check with `ferraid status`"
                    );
                }
                eprintln!("daemon not responding, retrying...");
                std::thread::sleep(Duration::from_millis(500));
            }
            Err(e) => return Err(e.into()),
        }
    }
}

pub(super) const fn poll_interval_for_tty(is_tty: bool) -> Duration {
    if is_tty {
        Duration::from_secs(1)
    } else {
        Duration::from_secs(2)
    }
}

pub(super) fn poll_interval() -> Duration {
    poll_interval_for_tty(stdout_is_tty())
}

enum OnlinePlanOutcome {
    Executed {
        plan: ActionPlan,
        job: Option<JobHandle>,
    },
    DryRun(CommandOutcome),
}

/// Shared stateless `PreviewPlan -> Execute` helper for online verbs on
/// `admin.sock`.
fn execute_online_plan(
    socket: &Path,
    action: PlanAction,
    confirm: ConfirmFlags,
    args: PlanConfirmArgs,
) -> Result<OnlinePlanOutcome> {
    let client = IpcClient::new(socket);
    let plan = client.preview_plan(action.clone())?;

    if let PlanConfirmOutcome::DryRun(outcome) = confirm_action_plan(&plan, &confirm, args)? {
        return Ok(OnlinePlanOutcome::DryRun(outcome));
    }

    let job = client.execute(
        action,
        plan.target_fingerprint.clone(),
        plan.config_seqno,
        confirm,
    )?;
    Ok(OnlinePlanOutcome::Executed { plan, job })
}

pub(super) fn infer_failed_disk_role(
    target: &KnownPool,
    disk: &str,
    plan_summary: &str,
) -> Option<MemberRole> {
    if let Some(ref meta) = target.meta
        && let Ok(member) = meta.resolve_member_spec(disk)
    {
        return Some(member.role());
    }
    if let Some(rest) = plan_summary.strip_prefix("mark disk '") {
        if rest.starts_with("data-") {
            return Some(MemberRole::Data);
        }
        if rest.starts_with("parity-") {
            return Some(MemberRole::Parity);
        }
    }
    if disk.starts_with("data-") {
        Some(MemberRole::Data)
    } else if disk.starts_with("parity-") {
        Some(MemberRole::Parity)
    } else {
        None
    }
}

pub fn cmd_disk_fail(
    pool: &str,
    disk: &str,
    plan_args: PlanConfirmArgs,
    run_dir: Option<&Path>,
    host_config_dir: Option<&Path>,
) -> Result<CommandOutcome> {
    let run_dir = resolve_run_dir(run_dir);
    let target = resolve_live_pool(Some(pool), false, &run_dir, host_config_dir)?;
    let plan = match execute_online_plan(
        &target.admin_sock,
        PlanAction::DiskFail {
            disk: disk.to_string(),
        },
        ConfirmFlags::default(),
        plan_args,
    )? {
        OnlinePlanOutcome::DryRun(dry_run) => return Ok(dry_run),
        OnlinePlanOutcome::Executed { plan, .. } => plan,
    };
    let mut human = format!(
        "disk {disk} marked failed in pool '{}'\n  \
         the array is now degraded -- run `ferraid disk replace` or `ferraid disk reattach` to restore redundancy\n",
        target.pool_name
    );
    if infer_failed_disk_role(&target, disk, &plan.summary) == Some(MemberRole::Data) {
        human.push_str(
            "  note: reads and writes on this data volume continue via parity while redundancy \
             covers all failed data disks; replace or reattach it to restore fault tolerance\n",
        );
    }
    CommandOutcome::ok(
        human,
        &serde_json::json!({
            "pool": target.pool_name,
            "array_guid": target.pool_guid.to_hex(),
            "disk": disk,
        }),
    )
}

#[allow(clippy::too_many_arguments)]
pub fn cmd_disk_replace(
    pool: &str,
    old: &str,
    new_dev: &Path,
    no_wait: bool,
    force: bool,
    plan_args: PlanConfirmArgs,
    run_dir: Option<&Path>,
    host_config_dir: Option<&Path>,
) -> Result<CommandOutcome> {
    cmd_disk_replace_with_interval(
        pool,
        old,
        new_dev,
        no_wait,
        force,
        plan_args,
        run_dir,
        host_config_dir,
        poll_interval(),
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn cmd_disk_replace_with_interval(
    pool: &str,
    old: &str,
    new_dev: &Path,
    no_wait: bool,
    force: bool,
    plan_args: PlanConfirmArgs,
    run_dir: Option<&Path>,
    host_config_dir: Option<&Path>,
    interval: Duration,
) -> Result<CommandOutcome> {
    let run_dir = resolve_run_dir(run_dir);
    let target = resolve_live_pool(Some(pool), false, &run_dir, host_config_dir)?;
    let confirm = ConfirmFlags {
        force,
        ..Default::default()
    };
    let handle = match execute_online_plan(
        &target.admin_sock,
        PlanAction::DiskReplace {
            disk: old.to_string(),
            new_dev: new_dev.display().to_string(),
        },
        confirm,
        plan_args,
    )? {
        OnlinePlanOutcome::DryRun(dry_run) => return Ok(dry_run),
        OnlinePlanOutcome::Executed { job: Some(h), .. }
            if matches!(h.kind, OpKind::Rebuild | OpKind::SyncParity) =>
        {
            h
        }
        OnlinePlanOutcome::Executed { job, .. } => {
            bail!("daemon accepted disk replace with unexpected job handle: {job:?}");
        }
    };
    finish_online_rebuild_with_interval(
        &target,
        old,
        Some(new_dev),
        handle,
        no_wait,
        plan_args,
        interval,
    )
}

pub fn cmd_disk_reattach(
    pool: &str,
    disk: &str,
    no_wait: bool,
    plan_args: PlanConfirmArgs,
    run_dir: Option<&Path>,
    host_config_dir: Option<&Path>,
) -> Result<CommandOutcome> {
    cmd_disk_reattach_with_interval(
        pool,
        disk,
        no_wait,
        plan_args,
        run_dir,
        host_config_dir,
        poll_interval(),
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn cmd_disk_reattach_with_interval(
    pool: &str,
    disk: &str,
    no_wait: bool,
    plan_args: PlanConfirmArgs,
    run_dir: Option<&Path>,
    host_config_dir: Option<&Path>,
    interval: Duration,
) -> Result<CommandOutcome> {
    let run_dir = resolve_run_dir(run_dir);
    let target = resolve_live_pool(Some(pool), false, &run_dir, host_config_dir)?;
    let handle = match execute_online_plan(
        &target.admin_sock,
        PlanAction::DiskReattach {
            disk: disk.to_string(),
        },
        ConfirmFlags::default(),
        plan_args,
    )? {
        OnlinePlanOutcome::DryRun(dry_run) => return Ok(dry_run),
        OnlinePlanOutcome::Executed { job: Some(h), .. }
            if matches!(h.kind, OpKind::Rebuild | OpKind::SyncParity) =>
        {
            h
        }
        OnlinePlanOutcome::Executed { job, .. } => {
            bail!("daemon accepted disk reattach with unexpected job handle: {job:?}");
        }
    };
    finish_online_rebuild_with_interval(&target, disk, None, handle, no_wait, plan_args, interval)
}

/// `ferraid down <pool> [--force] [--timeout SECS]`: mount-aware phased stop,
/// plus `--force` cleanup of orphaned quiesced `ublk.json` devices after a
/// crash loop when no worker is running.
#[allow(clippy::too_many_arguments)]
pub fn cmd_down(
    pool: &str,
    force: bool,
    timeout_secs: u64,
    run_dir: Option<&Path>,
    host_config_dir: Option<&Path>,
    by_ferraid_dir: Option<&Path>,
    json: bool,
    style: RenderStyle,
) -> Result<CommandOutcome> {
    let outcome = down_pool(
        pool,
        force,
        timeout_secs,
        run_dir,
        host_config_dir,
        by_ferraid_dir,
        |phase, detail| {
            if !json {
                println!("  [{phase}] {detail}");
            }
        },
    )?;

    match outcome {
        DownOutcome::ForceCleanedQuiesced {
            pool_name,
            deleted_quiesced_vdevs,
        } => CommandOutcome::ok(
            format!(
                "pool '{pool_name}': force-cleaned {deleted_quiesced_vdevs} orphaned quiesced ublk device(s)"
            ),
            &serde_json::json!({
                "pool": pool_name,
                "deleted_quiesced_vdevs": deleted_quiesced_vdevs,
            }),
        ),
        DownOutcome::Stopped { pool_name } => CommandOutcome::ok(
            format!("pool '{pool_name}' stopped"),
            &serde_json::json!({ "pool": pool_name }),
        ),
        DownOutcome::MountedVdevs(MountedVdevsRefusal { pool_name, vdevs }) => {
            let message = if json {
                format!("pool '{pool_name}' has mounted volumes")
            } else {
                render::format_mounted_vdevs_refusal(&pool_name, &vdevs, style)
                    .trim_end()
                    .to_string()
            };
            Err(
                CliExitError::conflict(message, Some(ConflictReason::MountedVdevs { vdevs }))
                    .into(),
            )
        }
    }
}

/// Helper kept for tests: render all discovered offline pools into a string.
#[cfg(test)]
pub(crate) fn render_status_offline_for_test(
    scan: &ferraid_datapath::disk::probe::ScanConfig,
    run_dir: Option<std::path::PathBuf>,
    host_config_dir: Option<&Path>,
) -> Result<String> {
    let rdir = resolve_run_dir(run_dir.as_deref());
    let pools = discover_all_pools(&rdir, host_config_dir, scan)?;
    let mut out = String::new();
    for kp in pools {
        if let Some(ref meta) = kp.meta {
            out.push_str(&render::format_offline_pool(&render::OfflinePoolView {
                array_guid: kp.pool_guid,
                meta,
                seqno: kp.config_seqno,
                locality: kp.locality,
                daemon: match &kp.liveness {
                    PoolLiveness::Live => "running",
                    PoolLiveness::Unreachable(_) => "unreachable",
                    PoolLiveness::Stopped => "not running",
                },
                config_redundancy_warning: kp.config_redundancy_warning.as_deref(),
                member_paths: &kp.member_paths,
                style: RenderStyle::PLAIN,
            }));
        }
    }
    Ok(out)
}
