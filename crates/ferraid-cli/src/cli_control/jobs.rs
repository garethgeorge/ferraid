use std::fmt::Write as _;
use std::path::Path;
use std::time::Duration;

use anyhow::{Result, bail};
use ferraid_control::control::errors::ExitClass;
use ferraid_control::control::ipc::IpcClient;
use ferraid_control::control::pool_service::{CliExitError, KnownPool, resolve_live_pool};
use ferraid_core::array::OpKind;
use ferraid_datapath::disk::pool_lock::resolve_run_dir;
use ferraid_proto::rpc::JobAction;
use ferraid_proto::status::{CompletedJob, JobHandle, JobOutcome, JobTerminalState};

use crate::cli::PlanConfirmArgs;
use crate::output::CommandOutcome;
use crate::render::{
    self, ProgressReporter, RenderStyle, human_bytes, human_duration_ms, human_rate,
};

use super::{fetch_status_watch, poll_interval};

/// Single canonical exit-class mapping for completed background jobs:
///
/// - `Failed { .. }`: `Error` (1).
/// - Any attention-worthy completion ([`CompletedJob::is_attention_worthy`]:
///   `Cancelled`, `Interrupted`, verify mismatches, rebuild read errors, or
///   unrecoverable recovery bytes): `Attention` (2).
/// - Clean `Succeeded`: `Ok` (0).
pub(super) fn classify_completed_job(job: &CompletedJob) -> ExitClass {
    if job.is_failed() {
        ExitClass::Error
    } else if job.is_attention_worthy() {
        ExitClass::Attention
    } else {
        ExitClass::Ok
    }
}

fn job_heading(op_word: &str, terminal: &JobTerminalState) -> String {
    match terminal {
        JobTerminalState::Succeeded => format!("{op_word} complete:"),
        JobTerminalState::Cancelled => format!("{op_word} cancelled:"),
        JobTerminalState::Interrupted => format!("{op_word} interrupted:"),
        JobTerminalState::Failed { message } => format!("{op_word} failed: {message}"),
    }
}

// ---- `ferraid scrub` & `cancel|pause|resume` -------------------------------

#[allow(clippy::too_many_arguments)]
pub fn cmd_scrub(
    pool: Option<&str>,
    verify_only: bool,
    no_wait: bool,
    json: bool,
    style: RenderStyle,
    run_dir: Option<&Path>,
    host_config_dir: Option<&Path>,
) -> Result<CommandOutcome> {
    cmd_scrub_with_interval(
        pool,
        verify_only,
        no_wait,
        json,
        style,
        run_dir,
        host_config_dir,
        poll_interval(),
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn cmd_scrub_with_interval(
    pool: Option<&str>,
    verify_only: bool,
    no_wait: bool,
    json: bool,
    style: RenderStyle,
    run_dir: Option<&Path>,
    host_config_dir: Option<&Path>,
    interval: Duration,
) -> Result<CommandOutcome> {
    let run_dir = resolve_run_dir(run_dir);
    let target = resolve_live_pool(pool, true, &run_dir, host_config_dir)?;

    let op_kind = if verify_only {
        OpKind::Verify
    } else {
        OpKind::Scrub
    };
    let handle = IpcClient::new(&target.admin_sock).scrub(verify_only)?;
    if handle.kind != op_kind {
        bail!(
            "daemon accepted unexpected job kind {} (expected {})",
            handle.kind.name(),
            op_kind.name()
        );
    }

    let op_word = op_kind.name();
    if no_wait {
        let human = format!(
            "{op_word} started on pool '{}'\n\
             poll `ferraid status {}` for progress and the outcome\n",
            target.pool_name, target.pool_name
        );
        return CommandOutcome::ok(
            human,
            &serde_json::json!({
                "pool": target.pool_name,
                "array_guid": target.pool_guid.to_hex(),
                "job": op_word,
                "boot_id": handle.boot_id,
                "job_id": handle.job_id,
                "waited": false,
            }),
        );
    }
    if !json {
        println!("{op_word} started on pool '{}'", target.pool_name);
        println!(
            "watching progress (Ctrl-C detaches; the {op_word} keeps running in the worker -- \
             re-check with `ferraid status {}`)",
            target.pool_name
        );
    }

    let completed = poll_socket_job_with_interval(
        &target.admin_sock,
        &target.mon_sock,
        handle,
        style,
        !json,
        interval,
    )?;
    if let JobTerminalState::Failed { ref message } = completed.terminal {
        return Err(CliExitError::error(format!("{op_word} failed: {message}")).into());
    }
    let exit_class = classify_completed_job(&completed);
    match &completed.outcome {
        JobOutcome::Verify { report } => {
            let mut human = String::new();
            let _ = writeln!(human, "{}", job_heading("verify", &completed.terminal));
            let _ = writeln!(
                human,
                "  checked:    {}",
                human_bytes(report.progress.total)
            );
            let _ = writeln!(human, "  clean:      {}", human_bytes(report.clean_bytes));
            let _ = writeln!(
                human,
                "  mismatches: {}",
                human_bytes(report.mismatched_bytes)
            );
            let _ = writeln!(
                human,
                "  took:       {}",
                human_duration_ms(completed.duration_ms)
            );
            CommandOutcome::with_class(
                exit_class,
                Some(human),
                &serde_json::json!({
                    "pool": target.pool_name,
                    "array_guid": target.pool_guid.to_hex(),
                    "job": "verify",
                    "boot_id": completed.boot_id,
                    "job_id": completed.job_id,
                    "waited": true,
                    "terminal": completed.terminal,
                    "checked_bytes": report.progress.total,
                    "clean_bytes": report.clean_bytes,
                    "mismatched_bytes": report.mismatched_bytes,
                    "aborted": report.aborted,
                    "duration_ms": completed.duration_ms,
                }),
            )
        }
        JobOutcome::Scrub { report } => {
            let mut human = String::new();
            let _ = writeln!(human, "{}", job_heading("scrub", &completed.terminal));
            let _ = writeln!(human, "  checked:   {}", human_bytes(report.progress.total));
            let _ = writeln!(human, "  clean:     {}", human_bytes(report.clean_bytes));
            let _ = writeln!(human, "  repaired:  {} parity", report.repaired_parity);
            render::write_scrub_repairs(&mut human, "  ", report);
            let _ = writeln!(
                human,
                "  took:      {}",
                human_duration_ms(completed.duration_ms)
            );
            CommandOutcome::with_class(
                exit_class,
                Some(human),
                &serde_json::json!({
                    "pool": target.pool_name,
                    "array_guid": target.pool_guid.to_hex(),
                    "job": "scrub",
                    "boot_id": completed.boot_id,
                    "job_id": completed.job_id,
                    "waited": true,
                    "terminal": completed.terminal,
                    "checked_bytes": report.progress.total,
                    "clean_bytes": report.clean_bytes,
                    "repaired_parity": report.repaired_parity,
                    "repaired_bytes": report.repaired_bytes,
                    "aborted": report.aborted,
                    "duration_ms": completed.duration_ms,
                }),
            )
        }
        _ => bail!(
            "unexpected job outcome for {} (got {})",
            op_kind.name(),
            completed.kind().name()
        ),
    }
}

#[allow(clippy::too_many_arguments)]
pub fn cmd_job_control(
    pool: &str,
    op: OpKind,
    action: JobAction,
    style: RenderStyle,
    run_dir: Option<&Path>,
    host_config_dir: Option<&Path>,
) -> Result<CommandOutcome> {
    let run_dir = resolve_run_dir(run_dir);
    let target = resolve_live_pool(Some(pool), false, &run_dir, host_config_dir)?;
    IpcClient::new(&target.admin_sock).job_control(op, action)?;
    let action_word = action.to_string();
    let human = format!(
        "{action_word} {} on pool '{}': {}",
        op.name(),
        target.pool_name,
        style.green("ok")
    );
    CommandOutcome::ok(
        human,
        &serde_json::json!({
            "pool": target.pool_name,
            "array_guid": target.pool_guid.to_hex(),
            "job": op.name(),
            "action": action_word,
        }),
    )
}

// ---- Shared socket job polling & online mutations --------------------------

pub(super) fn poll_socket_job_with_interval(
    admin_sock: &Path,
    mon_sock: &Path,
    handle: JobHandle,
    style: RenderStyle,
    emit_progress: bool,
    interval: Duration,
) -> Result<CompletedJob> {
    let mut reporter: Option<ProgressReporter> = None;
    let res = ferraid_datapath::ublk::array_target::poll_job_to_completion(
        handle,
        interval,
        || {
            let info = fetch_status_watch(admin_sock, mon_sock, handle.boot_id)?;
            Ok((info.boot_id, info.status))
        },
        |op| {
            if emit_progress {
                reporter
                    .get_or_insert_with(|| {
                        ProgressReporter::with_style(handle.kind.name(), 1, style)
                    })
                    .update(op.progress());
            }
        },
    );
    if let Some(rep) = reporter.as_mut() {
        rep.finish();
    }
    res
}

fn replacement_summary_json(completed: &CompletedJob) -> serde_json::Value {
    let bytes = completed.bytes_rebuilt().unwrap_or(0);
    match &completed.outcome {
        JobOutcome::Rebuild {
            disk,
            guid,
            dev_path,
            report,
        } => {
            let mut obj = serde_json::json!({
                "disk": disk,
                "dev_path": dev_path,
                "rebuilt_bytes": bytes,
                "read_errors": report.read_errors,
                "duration_ms": completed.duration_ms,
            });
            if let Some(g) = guid {
                obj["disk_guid"] = serde_json::json!(g.to_hex());
            }
            obj
        }
        JobOutcome::SyncParity {
            disks,
            guid,
            dev_path,
            report,
        } => {
            let mut obj = serde_json::json!({
                "disks": disks,
                "dev_path": dev_path,
                "synced_bytes": bytes,
                "read_errors": report.read_errors,
                "active_disks": report.active_disks,
                "promoted_disks": report.promoted_disks,
                "failed_disks": report.failed_disks,
                "duration_ms": completed.duration_ms,
            });
            if let Some(g) = guid {
                obj["disk_guid"] = serde_json::json!(g.to_hex());
            }
            obj
        }
        _ => serde_json::Value::Null,
    }
}

pub(super) fn finish_online_rebuild_with_interval(
    target: &KnownPool,
    disk: &str,
    new_dev: Option<&Path>,
    handle: JobHandle,
    no_wait: bool,
    plan_args: PlanConfirmArgs,
    interval: Duration,
) -> Result<CommandOutcome> {
    let mut stdout = std::io::stdout();
    finish_online_rebuild_with_io_and_interval(
        target,
        disk,
        new_dev,
        handle,
        no_wait,
        plan_args,
        &mut stdout,
        interval,
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn finish_online_rebuild_with_io_and_interval<W: std::io::Write>(
    target: &KnownPool,
    disk: &str,
    new_dev: Option<&Path>,
    handle: JobHandle,
    no_wait: bool,
    plan_args: PlanConfirmArgs,
    pre_out: &mut W,
    interval: Duration,
) -> Result<CommandOutcome> {
    let is_sync = handle.kind == OpKind::SyncParity;
    let op_word = handle.kind.name();
    let op_phrase = if is_sync { "parity sync" } else { "rebuild" };
    let mut payload = serde_json::json!({
        "pool": target.pool_name,
        "array_guid": target.pool_guid.to_hex(),
        "disk": disk,
        "job": op_word,
        "boot_id": handle.boot_id,
        "job_id": handle.job_id,
        "waited": !no_wait,
    });
    if let Some(dev) = new_dev {
        payload["new_dev"] = serde_json::json!(dev.display().to_string());
    }
    let started_line = match new_dev {
        Some(dev) => format!(
            "{op_phrase} of {disk} onto {} started in pool '{}'",
            dev.display(),
            target.pool_name
        ),
        None => format!(
            "full {op_phrase} of {disk} onto its recorded device started in pool '{}'",
            target.pool_name
        ),
    };
    if no_wait {
        let human = format!(
            "{started_line}\n\
             poll `ferraid status {}` for progress and the outcome\n",
            target.pool_name
        );
        return CommandOutcome::ok(human, &payload);
    }
    if !plan_args.json {
        let _ = writeln!(pre_out, "{started_line}");
        let _ = writeln!(
            pre_out,
            "watching progress (Ctrl-C detaches; the {op_phrase} keeps running in the worker -- \
             re-check with `ferraid status {}`)",
            target.pool_name
        );
        let _ = pre_out.flush();
    }
    let completed = poll_socket_job_with_interval(
        &target.admin_sock,
        &target.mon_sock,
        handle,
        plan_args.style,
        !plan_args.json,
        interval,
    )?;
    let (member_display, dev_path, read_errors, bytes_label, payload_key) =
        match (handle.kind, &completed.outcome) {
            (
                OpKind::Rebuild,
                JobOutcome::Rebuild {
                    disk: rebuilt_disk,
                    guid: rebuilt_guid,
                    dev_path,
                    report,
                },
            ) => (
                ferraid_core::meta::format_member_display_opt(rebuilt_disk, *rebuilt_guid),
                Some(dev_path.as_str()),
                report.read_errors,
                "rebuilt:  ",
                "rebuild",
            ),
            (
                OpKind::SyncParity,
                JobOutcome::SyncParity {
                    disks,
                    guid,
                    dev_path,
                    report,
                },
            ) => (
                ferraid_core::meta::format_member_display_opt(disks, *guid),
                dev_path.as_deref(),
                report.read_errors,
                "synced:   ",
                "sync",
            ),
            _ => bail!(
                "unexpected job outcome for {op_phrase} (got {})",
                completed.kind().name()
            ),
        };
    let bytes = completed.bytes_rebuilt().unwrap_or(0);
    if let JobTerminalState::Failed { ref message } = completed.terminal {
        return Err(CliExitError::error(format!("{op_phrase} failed: {message}")).into());
    }
    let exit_class = classify_completed_job(&completed);
    let mut human = String::new();
    let _ = writeln!(human, "{}", job_heading(op_phrase, &completed.terminal));
    if let Some(dev) = dev_path {
        let _ = writeln!(human, "  member:    {member_display} (now on {dev})");
    } else {
        let _ = writeln!(human, "  member:    {member_display}");
    }
    let _ = writeln!(human, "  {bytes_label} {}", human_bytes(bytes));
    if read_errors > 0 {
        let _ = writeln!(
            human,
            "  errors:    {read_errors} read error(s) on survivors during the {op_phrase} \
             (reconstructed around; check `ferraid status` for per-disk counts)"
        );
    }
    let _ = writeln!(
        human,
        "  took:      {} ({})",
        human_duration_ms(completed.duration_ms),
        human_rate(bytes, completed.duration_ms)
    );
    payload["terminal"] = serde_json::to_value(&completed.terminal)?;
    payload[payload_key] = replacement_summary_json(&completed);
    CommandOutcome::with_class(exit_class, Some(human), &payload)
}
