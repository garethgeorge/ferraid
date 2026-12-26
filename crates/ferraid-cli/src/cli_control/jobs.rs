use std::fmt::Write as _;
use std::path::{Path, PathBuf};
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

/// Single canonical exit-class mapping for completed background jobs (`P1-11`).
///
/// - `Succeeded`: `Attention` (2) if verify mismatches, rebuild read errors, or
///   unrecoverable recovery granules occurred; otherwise `Ok` (0).
/// - `Cancelled` | `Interrupted`: `Attention` (2).
/// - `Failed { .. }`: `Error` (1).
pub(super) fn classify_completed_job(job: &CompletedJob) -> ExitClass {
    match &job.terminal {
        JobTerminalState::Failed { .. } => ExitClass::Error,
        JobTerminalState::Cancelled | JobTerminalState::Interrupted => ExitClass::Attention,
        JobTerminalState::Succeeded => match &job.outcome {
            JobOutcome::Verify { report } if report.mismatched_granules > 0 => ExitClass::Attention,
            JobOutcome::Rebuild { report, .. } if report.read_errors > 0 => ExitClass::Attention,
            JobOutcome::Recovery { report } if report.unrecoverable_granules > 0 => {
                ExitClass::Attention
            }
            _ => ExitClass::Ok,
        },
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
    host_config_dirs: &[PathBuf],
) -> Result<CommandOutcome> {
    cmd_scrub_with_interval(
        pool,
        verify_only,
        no_wait,
        json,
        style,
        run_dir,
        host_config_dirs,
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
    host_config_dirs: &[PathBuf],
    interval: Duration,
) -> Result<CommandOutcome> {
    let run_dir = resolve_run_dir(run_dir);
    let target = resolve_live_pool(pool, true, &run_dir, host_config_dirs)?;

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

    let (completed, _granule_size) = poll_socket_job_with_interval(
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
            let _ = writeln!(human, "  checked:    {} granules", report.progress.total);
            let _ = writeln!(human, "  clean:      {}", report.clean_granules);
            let _ = writeln!(human, "  mismatches: {}", report.mismatched_granules);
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
                    "checked_granules": report.progress.total,
                    "clean_granules": report.clean_granules,
                    "mismatched_granules": report.mismatched_granules,
                    "aborted": report.aborted,
                    "duration_ms": completed.duration_ms,
                }),
            )
        }
        JobOutcome::Scrub { report } => {
            let mut human = String::new();
            let _ = writeln!(human, "{}", job_heading("scrub", &completed.terminal));
            let _ = writeln!(human, "  checked:   {} granules", report.progress.total);
            let _ = writeln!(human, "  clean:     {}", report.clean);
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
                    "checked_granules": report.progress.total,
                    "clean_granules": report.clean,
                    "repaired_parity": report.repaired_parity,
                    "aborted": report.aborted,
                    "duration_ms": completed.duration_ms,
                }),
            )
        }
        other => bail!(
            "unexpected job outcome for {} (got {})",
            op_kind.name(),
            completed_outcome_name(other)
        ),
    }
}

const fn completed_outcome_name(outcome: &JobOutcome) -> &'static str {
    match outcome {
        JobOutcome::Rebuild { .. } => "rebuild",
        JobOutcome::Scrub { .. } => "scrub",
        JobOutcome::Verify { .. } => "verify",
        JobOutcome::Recovery { .. } => "recovery",
        JobOutcome::IdleClear { .. } => "idle_clear",
    }
}

#[allow(clippy::too_many_arguments)]
pub fn cmd_job_control(
    pool: &str,
    op: OpKind,
    action: JobAction,
    style: RenderStyle,
    run_dir: Option<&Path>,
    host_config_dirs: &[PathBuf],
) -> Result<CommandOutcome> {
    let run_dir = resolve_run_dir(run_dir);
    let target = resolve_live_pool(Some(pool), false, &run_dir, host_config_dirs)?;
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
) -> Result<(CompletedJob, u64)> {
    let mut reporter: Option<ProgressReporter> = None;
    let res = ferraid_datapath::ublk::array_target::poll_job_to_completion(
        handle,
        interval,
        || {
            let info = fetch_status_watch(admin_sock, mon_sock, handle.boot_id)?;
            Ok((info.boot_id, info.status))
        },
        |op, granule_size| {
            if emit_progress {
                reporter
                    .get_or_insert_with(|| {
                        ProgressReporter::with_style(handle.kind.name(), granule_size, style)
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

fn rebuild_summary_json(completed: &CompletedJob, granule_size: u64) -> serde_json::Value {
    let JobOutcome::Rebuild {
        disk,
        dev_path,
        report,
    } = &completed.outcome
    else {
        return serde_json::Value::Null;
    };
    serde_json::json!({
        "disk": disk,
        "dev_path": dev_path,
        "rebuilt_granules": report.progress.cursor,
        "rebuilt_bytes": completed.bytes_rebuilt(granule_size).unwrap_or(0),
        "read_errors": report.read_errors,
        "duration_ms": completed.duration_ms,
    })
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
    let mut payload = serde_json::json!({
        "pool": target.pool_name,
        "array_guid": target.pool_guid.to_hex(),
        "disk": disk,
        "job": "rebuild",
        "boot_id": handle.boot_id,
        "job_id": handle.job_id,
        "waited": !no_wait,
    });
    if let Some(dev) = new_dev {
        payload["new_dev"] = serde_json::json!(dev.display().to_string());
    }
    let started_line = match new_dev {
        Some(dev) => format!(
            "rebuild of {disk} onto {} started in pool '{}'",
            dev.display(),
            target.pool_name
        ),
        None => format!(
            "full rebuild of {disk} onto its recorded device started in pool '{}'",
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
            "watching progress (Ctrl-C detaches; the rebuild keeps running in the worker -- \
             re-check with `ferraid status {}`)",
            target.pool_name
        );
        let _ = pre_out.flush();
    }
    let (completed, granule_size) = poll_socket_job_with_interval(
        &target.admin_sock,
        &target.mon_sock,
        handle,
        plan_args.style,
        !plan_args.json,
        interval,
    )?;
    let JobOutcome::Rebuild {
        disk: rebuilt_disk,
        dev_path,
        report,
    } = &completed.outcome
    else {
        bail!(
            "unexpected job outcome for rebuild (got {})",
            completed_outcome_name(&completed.outcome)
        );
    };
    let bytes = completed.bytes_rebuilt(granule_size).unwrap_or(0);
    if let JobTerminalState::Failed { ref message } = completed.terminal {
        return Err(CliExitError::error(format!("rebuild failed: {message}")).into());
    }
    let exit_class = classify_completed_job(&completed);
    let mut human = String::new();
    let _ = writeln!(human, "{}", job_heading("rebuild", &completed.terminal));
    let _ = writeln!(human, "  member:    {rebuilt_disk} (now on {dev_path})");
    let _ = writeln!(
        human,
        "  rebuilt:   {} granules, {}",
        report.progress.cursor,
        human_bytes(bytes)
    );
    if report.read_errors > 0 {
        let _ = writeln!(
            human,
            "  errors:    {} read error(s) on survivors during the rebuild \
             (reconstructed around; check `ferraid status` for per-disk counts)",
            report.read_errors
        );
    }
    let _ = writeln!(
        human,
        "  took:      {} ({})",
        human_duration_ms(completed.duration_ms),
        human_rate(bytes, completed.duration_ms)
    );
    payload["terminal"] = serde_json::to_value(&completed.terminal)?;
    payload["rebuild"] = rebuild_summary_json(&completed, granule_size);
    CommandOutcome::with_class(exit_class, Some(human), &payload)
}
