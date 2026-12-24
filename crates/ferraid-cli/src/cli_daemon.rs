//! Thin CLI adapter bridging `ferraid serve`, `ferraid up`, and
//! `ferraid systemd install` to `ferraid_control::control`.

use std::fmt::Write as _;
use std::io::{self, BufRead, IsTerminal, Write};
use std::path::{Path, PathBuf};
use std::time::Duration;

use anyhow::Result;
use ferraid_core::meta::PoolGuid;

use crate::output::CommandOutcome;
use ferraid_control::control::errors::ExitClass;
use ferraid_control::control::pool_service::{
    self, PoolService, PoolServiceConfig, RecoveryProgressTick,
};
use ferraid_control::control::systemd_install::{
    self, RenderedSystemdAsset, SystemdInstallOutcome,
};
use ferraid_datapath::disk::planner::PlanError;

/// Execution mode for `ferraid systemd install`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SystemdInstallMode {
    Print,
    DryRun,
    Install { yes: bool },
}

fn run_pool_service_with_tty_progress(
    mut cfg: PoolServiceConfig,
    required_guid: Option<PoolGuid>,
) -> Result<()> {
    let poll = if crate::render::stdout_is_tty() {
        Duration::from_secs(1)
    } else {
        Duration::from_secs(2)
    };
    let mut reporter: Option<crate::render::ProgressReporter> = None;
    let on_progress = |tick: RecoveryProgressTick| match tick {
        RecoveryProgressTick::Progress {
            region_size,
            progress,
        } => {
            reporter
                .get_or_insert_with(|| {
                    crate::render::ProgressReporter::new("recovering", region_size)
                })
                .update(progress);
        }
        RecoveryProgressTick::Finished => {
            if let Some(r) = reporter.as_mut() {
                r.finish();
            }
        }
    };
    if let Some(guid) = required_guid {
        PoolService::serve_with_progress(guid, cfg, poll, on_progress)
    } else {
        cfg.required_guid = None;
        PoolService::run_with_progress(cfg, poll, on_progress)
    }
}

/// `ferraid serve <pool_guid>`: systemd template unit (`ferraid@.service`) worker.
pub fn cmd_serve(pool_guid: PoolGuid, cfg: PoolServiceConfig) -> Result<CommandOutcome> {
    run_pool_service_with_tty_progress(cfg, Some(pool_guid))?;
    Ok(CommandOutcome::AlreadyEmitted(ExitClass::Ok))
}

/// `ferraid up <pool>`: starts `ferraid@<guid>.service` or runs in-process with
/// `--foreground`.
pub fn cmd_up(cfg: PoolServiceConfig, foreground: bool, json: bool) -> Result<CommandOutcome> {
    if foreground {
        run_pool_service_with_tty_progress(cfg, None)?;
        return Ok(CommandOutcome::AlreadyEmitted(ExitClass::Ok));
    }
    let outcome = pool_service::cmd_up_with_outcome(cfg, |unit, pool| {
        if !json {
            println!("starting systemd unit {unit} for pool '{pool}'...");
        }
    })?;
    CommandOutcome::ok(
        format!("pool '{}' is online ({})", outcome.pool, outcome.unit),
        &serde_json::json!({
            "pool": outcome.pool,
            "array_guid": outcome.array_guid.to_hex(),
            "unit": outcome.unit,
        }),
    )
}

fn format_print_human(root: &Path, assets: &[RenderedSystemdAsset]) -> String {
    let mut out = String::new();
    for (idx, asset) in assets.iter().enumerate() {
        if idx > 0 {
            out.push('\n');
        }
        let dest = asset.target_path(root);
        let _ = writeln!(out, "# --- {} ---", dest.display());
        out.push_str(&asset.content);
        if !asset.content.ends_with('\n') {
            out.push('\n');
        }
    }
    out
}

fn format_plan_summary(
    header: &str,
    root: &Path,
    bin_path: &Path,
    target_paths: &[PathBuf],
    reloads: &[String],
) -> String {
    let mut out = String::new();
    let _ = writeln!(out, "{header}");
    let _ = writeln!(out, "  root:     {}", root.display());
    let _ = writeln!(out, "  binary:   {}", bin_path.display());
    let _ = writeln!(out, "  files (mode 0644):");
    for path in target_paths {
        let _ = writeln!(out, "    {}", path.display());
    }
    if reloads.is_empty() {
        let _ = writeln!(out, "  reloads:  skipped (--root is not /)");
    } else {
        let _ = writeln!(out, "  reloads (best-effort):");
        for cmd in reloads {
            let _ = writeln!(out, "    {cmd}");
        }
    }
    out
}

fn format_install_human(outcome: &SystemdInstallOutcome) -> String {
    let mut out = String::new();
    let _ = writeln!(
        out,
        "installed ferraid systemd/udev/tmpfiles assets (binary: {}):",
        outcome.bin_path.display()
    );
    for path in &outcome.installed_files {
        let _ = writeln!(out, "  wrote {}", path.display());
    }
    if outcome.reloads_attempted {
        let _ = writeln!(out, "reloads:");
        for step in &outcome.reloads {
            if step.ok {
                let _ = writeln!(out, "  [ok] {}", step.command);
            } else {
                let _ = writeln!(out, "  [warn] {}: {}", step.command, step.detail);
            }
        }
    } else {
        let _ = writeln!(out, "reloads: skipped (--root is not /)");
    }
    let _ = writeln!(
        out,
        "next: run `ferraid up <pool>` to start a pool, or \
         `systemctl enable ferraid@<pool_guid>.service` to start on boot"
    );
    out
}

/// `ferraid systemd install`: print, dry-run, or install embedded systemd unit,
/// udev rules, and tmpfiles config.
pub fn cmd_systemd_install(
    root: &Path,
    bin_path: Option<&Path>,
    mode: SystemdInstallMode,
    json: bool,
) -> Result<CommandOutcome> {
    let stdin_is_tty = io::stdin().is_terminal();
    let mut stdin = io::stdin().lock();
    let mut stderr = io::stderr().lock();
    cmd_systemd_install_with_io(
        root,
        bin_path,
        mode,
        json,
        stdin_is_tty,
        &mut stdin,
        &mut stderr,
    )
}

pub(crate) fn cmd_systemd_install_with_io<R: BufRead, W: Write>(
    root: &Path,
    bin_path: Option<&Path>,
    mode: SystemdInstallMode,
    json: bool,
    stdin_is_tty: bool,
    reader: &mut R,
    err: &mut W,
) -> Result<CommandOutcome> {
    let resolved_bin = systemd_install::resolve_install_bin_path(bin_path)?;
    let assets = systemd_install::render_embedded_assets(&resolved_bin)?;
    let target_paths: Vec<PathBuf> = assets.iter().map(|a| a.target_path(root)).collect();
    let planned_reloads = systemd_install::planned_reload_commands(root);

    match mode {
        SystemdInstallMode::Print => {
            let human = format_print_human(root, &assets);
            let files: Vec<serde_json::Value> = assets
                .iter()
                .zip(&target_paths)
                .map(|(asset, path)| {
                    serde_json::json!({
                        "rel_path": asset.rel_path,
                        "path": path,
                        "content": asset.content,
                    })
                })
                .collect();
            CommandOutcome::ok(
                human,
                &serde_json::json!({
                    "mode": "print",
                    "root": root,
                    "bin_path": resolved_bin,
                    "files": files,
                }),
            )
        }
        SystemdInstallMode::DryRun => {
            let human = format_plan_summary(
                "DRY-RUN  install ferraid systemd/udev/tmpfiles assets",
                root,
                &resolved_bin,
                &target_paths,
                &planned_reloads,
            );
            CommandOutcome::ok(
                human,
                &serde_json::json!({
                    "mode": "dry_run",
                    "root": root,
                    "bin_path": resolved_bin,
                    "files": target_paths,
                    "reloads": planned_reloads,
                }),
            )
        }
        SystemdInstallMode::Install { yes } => {
            if !yes {
                if json || !stdin_is_tty {
                    if !json {
                        write!(
                            err,
                            "{}",
                            format_plan_summary(
                                "PLAN  install ferraid systemd/udev/tmpfiles assets",
                                root,
                                &resolved_bin,
                                &target_paths,
                                &planned_reloads,
                            )
                        )?;
                    }
                    return Err(PlanError::MissingConfirmation(
                        "confirmation required: re-run with `--yes` for non-interactive or `--json` \
                         execution (or `--dry-run` / `--print` to preview)"
                            .into(),
                    )
                    .into());
                }

                write!(
                    err,
                    "{}",
                    format_plan_summary(
                        "PLAN  install ferraid systemd/udev/tmpfiles assets",
                        root,
                        &resolved_bin,
                        &target_paths,
                        &planned_reloads,
                    )
                )?;
                write!(err, "Proceed? [y/N]: ")?;
                err.flush()?;
                let mut answer = String::new();
                reader.read_line(&mut answer)?;
                let trimmed = answer.trim();
                if !(trimmed.eq_ignore_ascii_case("y") || trimmed.eq_ignore_ascii_case("yes")) {
                    writeln!(err, "aborted")?;
                    return Err(PlanError::MissingConfirmation("aborted".into()).into());
                }
            }

            let outcome = systemd_install::install_systemd_assets(root, &resolved_bin, true)?;
            let human = format_install_human(&outcome);
            CommandOutcome::ok(human, &outcome)
        }
    }
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::io::Cursor;
    use std::os::unix::fs::PermissionsExt;

    use super::*;
    use crate::output::{CliJsonEnvelope, emit_outcome};

    #[test]
    fn systemd_install_print_mode_emits_human_headers_and_pure_json() {
        let tmp = tempfile::tempdir().unwrap();
        let bin = Path::new("/usr/local/bin/ferraid");
        let mut input = Cursor::new(b"" as &[u8]);
        let mut err = Vec::new();

        let outcome = cmd_systemd_install_with_io(
            tmp.path(),
            Some(bin),
            SystemdInstallMode::Print,
            false,
            false,
            &mut input,
            &mut err,
        )
        .unwrap();
        assert!(err.is_empty());

        // Nothing written to disk under `--print`.
        assert!(!tmp.path().join("etc").exists());

        let mut human_out = Vec::new();
        assert_eq!(emit_outcome(&outcome, false, &mut human_out).unwrap(), 0);
        let text = String::from_utf8(human_out).unwrap();
        assert!(
            text.contains(&format!(
                "# --- {} ---",
                tmp.path()
                    .join("etc/systemd/system/ferraid@.service")
                    .display()
            )),
            "got:\n{text}"
        );
        assert!(text.contains("ExecStart=/usr/local/bin/ferraid serve %i"));
        assert!(text.contains("IMPORT{program}=\"/usr/local/bin/ferraid internal udev-link %k\""));
        assert!(text.contains("d /run/ferraid 0755 root root -"));

        let mut json_out = Vec::new();
        assert_eq!(emit_outcome(&outcome, true, &mut json_out).unwrap(), 0);
        let env: serde_json::Value = serde_json::from_slice(&json_out).unwrap();
        assert_eq!(env["status"], "ok");
        assert_eq!(env["exit_code"], 0);
        assert_eq!(env["data"]["mode"], "print");
        assert_eq!(env["data"]["bin_path"], "/usr/local/bin/ferraid");
        let files = env["data"]["files"].as_array().unwrap();
        assert_eq!(files.len(), 3);
        assert_eq!(files[0]["rel_path"], systemd_install::SERVICE_REL_PATH);
        assert!(
            files[0]["content"]
                .as_str()
                .unwrap()
                .contains("ExecStart=/usr/local/bin/ferraid serve %i")
        );
    }

    #[test]
    fn systemd_install_dry_run_emits_plan_for_root_and_custom_root_without_writing() {
        let bin = Path::new("/usr/local/bin/ferraid");
        let mut input = Cursor::new(b"" as &[u8]);
        let mut err = Vec::new();

        // Dry-run against `/` includes the 3 reload commands and performs zero writes.
        let root_out = cmd_systemd_install_with_io(
            Path::new("/"),
            Some(bin),
            SystemdInstallMode::DryRun,
            true,
            false,
            &mut input,
            &mut err,
        )
        .unwrap();
        assert!(err.is_empty());

        let mut human_buf = Vec::new();
        assert_eq!(emit_outcome(&root_out, false, &mut human_buf).unwrap(), 0);
        let human = String::from_utf8(human_buf).unwrap();
        assert!(human.contains("/etc/systemd/system/ferraid@.service"));
        assert!(human.contains("/usr/local/bin/ferraid"));
        assert!(human.contains("systemctl daemon-reload"));
        assert!(human.contains("udevadm control --reload-rules"));
        assert!(human.contains("systemd-tmpfiles --create /etc/tmpfiles.d/ferraid.conf"));

        let mut json_buf = Vec::new();
        assert_eq!(emit_outcome(&root_out, true, &mut json_buf).unwrap(), 0);
        let env: serde_json::Value = serde_json::from_slice(&json_buf).unwrap();
        assert_eq!(env["status"], "ok");
        assert_eq!(env["data"]["mode"], "dry_run");
        assert_eq!(env["data"]["files"].as_array().unwrap().len(), 3);
        assert_eq!(env["data"]["reloads"].as_array().unwrap().len(), 3);

        // Dry-run against a staging `--root` skips live reloads and creates nothing.
        let tmp = tempfile::tempdir().unwrap();
        let staged = cmd_systemd_install_with_io(
            tmp.path(),
            Some(bin),
            SystemdInstallMode::DryRun,
            true,
            false,
            &mut input,
            &mut err,
        )
        .unwrap();
        assert!(!tmp.path().join("etc").exists());
        let mut staged_json = Vec::new();
        assert_eq!(emit_outcome(&staged, true, &mut staged_json).unwrap(), 0);
        let staged_env: serde_json::Value = serde_json::from_slice(&staged_json).unwrap();
        assert!(staged_env["data"]["reloads"].as_array().unwrap().is_empty());
    }

    #[test]
    fn systemd_install_enforces_confirmation_and_installs_to_temp_root() {
        let tmp = tempfile::tempdir().unwrap();
        let bin = Path::new("/opt/ferraid/ferraid");

        // 1. Non-TTY without `--yes` refuses cleanly and writes nothing.
        let mut empty_in = Cursor::new(b"" as &[u8]);
        let mut err_ntty = Vec::new();
        let ntty_err = cmd_systemd_install_with_io(
            tmp.path(),
            Some(bin),
            SystemdInstallMode::Install { yes: false },
            false,
            false,
            &mut empty_in,
            &mut err_ntty,
        )
        .unwrap_err();
        assert!(matches!(
            ntty_err.downcast_ref::<PlanError>(),
            Some(PlanError::MissingConfirmation(_))
        ));
        assert!(!tmp.path().join("etc").exists());

        // 2. `--json` without `--yes` refuses even when stdin is a TTY, leaving stderr empty.
        let mut yes_in = Cursor::new(b"y\n" as &[u8]);
        let mut err_json = Vec::new();
        let json_err = cmd_systemd_install_with_io(
            tmp.path(),
            Some(bin),
            SystemdInstallMode::Install { yes: false },
            true,
            true,
            &mut yes_in,
            &mut err_json,
        )
        .unwrap_err();
        assert!(matches!(
            json_err.downcast_ref::<PlanError>(),
            Some(PlanError::MissingConfirmation(_))
        ));
        assert!(err_json.is_empty());
        assert!(!tmp.path().join("etc").exists());

        // 3. Interactive TTY declining prompt aborts cleanly without writing.
        let mut no_in = Cursor::new(b"n\n" as &[u8]);
        let mut err_decline = Vec::new();
        let abort_err = cmd_systemd_install_with_io(
            tmp.path(),
            Some(bin),
            SystemdInstallMode::Install { yes: false },
            false,
            true,
            &mut no_in,
            &mut err_decline,
        )
        .unwrap_err();
        assert!(matches!(
            abort_err.downcast_ref::<PlanError>(),
            Some(PlanError::MissingConfirmation(msg)) if msg == "aborted"
        ));
        let decline_txt = String::from_utf8(err_decline).unwrap();
        assert!(decline_txt.contains("Proceed? [y/N]: "));
        assert!(decline_txt.contains("aborted"));
        assert!(!tmp.path().join("etc").exists());

        // 4. Interactive TTY accepting `'y'` installs all 3 files with mode 0644.
        let mut confirm_in = Cursor::new(b"y\n" as &[u8]);
        let mut err_accept = Vec::new();
        let accepted = cmd_systemd_install_with_io(
            tmp.path(),
            Some(bin),
            SystemdInstallMode::Install { yes: false },
            false,
            true,
            &mut confirm_in,
            &mut err_accept,
        )
        .unwrap();
        assert_eq!(accepted.exit_code(), 0);
        let mut human_out = Vec::new();
        assert_eq!(emit_outcome(&accepted, false, &mut human_out).unwrap(), 0);
        let human = String::from_utf8(human_out).unwrap();
        assert!(human.contains("wrote "));
        assert!(human.contains("ferraid up <pool>"));
        assert!(human.contains("systemctl enable ferraid@<pool_guid>.service"));

        // 5. `--yes` with `--json` succeeds and emits pure JSON matching `SystemdInstallOutcome`.
        let mut err_yes = Vec::new();
        let installed = cmd_systemd_install_with_io(
            tmp.path(),
            Some(bin),
            SystemdInstallMode::Install { yes: true },
            true,
            false,
            &mut empty_in,
            &mut err_yes,
        )
        .unwrap();
        assert!(err_yes.is_empty());
        let mut json_out = Vec::new();
        assert_eq!(emit_outcome(&installed, true, &mut json_out).unwrap(), 0);
        let parsed: CliJsonEnvelope<SystemdInstallOutcome> =
            serde_json::from_slice(&json_out).unwrap();
        assert_eq!(parsed.status, ExitClass::Ok);
        assert_eq!(parsed.exit_code, 0);
        assert_eq!(parsed.data.bin_path, bin);
        assert!(!parsed.data.reloads_attempted);
        assert_eq!(parsed.data.installed_files.len(), 3);
        for f in &parsed.data.installed_files {
            assert!(f.is_file());
            assert_eq!(fs::metadata(f).unwrap().permissions().mode() & 0o777, 0o644);
        }
    }
}
