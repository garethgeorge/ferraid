//! Thin CLI adapter bridging `ferraid serve` and `ferraid up` to
//! `ferraid_control::control`.

use std::time::Duration;

use anyhow::Result;
use ferraid_core::meta::PoolGuid;

use crate::output::CommandOutcome;
use crate::render::{RenderStyle, stdout_is_tty, terminal_is_dumb};
use ferraid_control::control::errors::ExitClass;
use ferraid_control::control::pool_service::{
    self, PoolService, PoolServiceConfig, RecoveryProgressTick,
};

fn run_pool_service_with_tty_progress(
    mut cfg: PoolServiceConfig,
    required_guid: Option<PoolGuid>,
    style: RenderStyle,
) -> Result<()> {
    let poll = if stdout_is_tty() && !terminal_is_dumb() {
        Duration::from_secs(1)
    } else {
        Duration::from_secs(2)
    };
    let mut reporter: Option<crate::render::ProgressReporter> = None;
    let on_progress = |tick: RecoveryProgressTick| match tick {
        RecoveryProgressTick::Progress {
            unit_bytes,
            progress,
        } => {
            reporter
                .get_or_insert_with(|| {
                    crate::render::ProgressReporter::with_style("resyncing", unit_bytes, style)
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
pub fn cmd_serve(
    pool_guid: PoolGuid,
    cfg: PoolServiceConfig,
    style: RenderStyle,
) -> Result<CommandOutcome> {
    run_pool_service_with_tty_progress(cfg, Some(pool_guid), style)?;
    Ok(CommandOutcome::AlreadyEmitted(ExitClass::Ok))
}

fn format_up_outcome(outcome: &pool_service::UpOutcome) -> Result<CommandOutcome> {
    CommandOutcome::ok(
        format!("pool '{}' is online ({})", outcome.pool, outcome.unit),
        &serde_json::json!({
            "pool": outcome.pool,
            "array_guid": outcome.array_guid.to_hex(),
            "unit": outcome.unit,
        }),
    )
}

fn cmd_up_with_starter<F, N>(
    cfg: PoolServiceConfig,
    foreground: bool,
    json: bool,
    style: RenderStyle,
    start: F,
    emit_notice: N,
) -> Result<CommandOutcome>
where
    F: FnOnce(PoolServiceConfig, &mut dyn FnMut(&str, &str)) -> Result<pool_service::UpOutcome>,
    N: FnOnce(&str),
{
    if foreground {
        run_pool_service_with_tty_progress(cfg, None, style)?;
        return Ok(CommandOutcome::AlreadyEmitted(ExitClass::Ok));
    }
    let mut emit_notice = Some(emit_notice);
    let mut on_starting = |unit: &str, pool: &str| {
        if !json && let Some(emit) = emit_notice.take() {
            emit(&format!(
                "starting systemd unit {unit} for pool '{pool}'..."
            ));
        }
    };
    let outcome = start(cfg, &mut on_starting)?;
    format_up_outcome(&outcome)
}

/// `ferraid up <pool>`: starts `ferraid@<guid>.service` or runs in-process with
/// `--foreground`.
pub fn cmd_up(
    cfg: PoolServiceConfig,
    foreground: bool,
    json: bool,
    style: RenderStyle,
) -> Result<CommandOutcome> {
    cmd_up_with_starter(
        cfg,
        foreground,
        json,
        style,
        |cfg, on_starting| {
            pool_service::cmd_up_with_outcome(cfg, |unit, pool| on_starting(unit, pool))
        },
        |msg| println!("{msg}"),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use ferraid_core::meta::Guid;
    use ferraid_datapath::disk::probe::ScanConfig;

    fn sample_cfg() -> PoolServiceConfig {
        PoolServiceConfig {
            pool: "tank".into(),
            scan: ScanConfig::empty(),
            cli_scan_dirs: Vec::new(),
            allow_missing_disks: false,
            host_config_dir: None,
            by_ferraid_dir: None,
            intent_log_dir: None,
            run_dir: None,
            required_guid: None,
            read_only: false,
            external_intent_policy: ferraid_core::array::ExternalIntentErrorPolicy::default(),
        }
    }

    #[test]
    fn cmd_up_formats_human_and_json_outcomes_and_starting_notice() {
        let guid = Guid([0xab; 16]);
        let unit = format!("ferraid@{}.service", guid.to_hex());

        // Human mode emits the starting-unit notice and online summary.
        let mut human_notices = Vec::new();
        let human_outcome = cmd_up_with_starter(
            sample_cfg(),
            false,
            false,
            RenderStyle::PLAIN,
            |cfg, on_starting| {
                on_starting(&unit, &cfg.pool);
                Ok(pool_service::UpOutcome {
                    pool: cfg.pool,
                    array_guid: guid,
                    unit: unit.clone(),
                })
            },
            |msg| human_notices.push(msg.to_string()),
        )
        .unwrap();
        assert_eq!(
            human_notices,
            vec![format!("starting systemd unit {unit} for pool 'tank'...")]
        );
        let mut human_out = Vec::new();
        assert_eq!(
            crate::output::emit_outcome(&human_outcome, false, &mut human_out).unwrap(),
            0
        );
        assert_eq!(
            String::from_utf8(human_out).unwrap(),
            format!("pool 'tank' is online ({unit})\n")
        );

        // JSON mode suppresses the human notice and emits structured fields.
        let mut json_notices = Vec::new();
        let json_outcome = cmd_up_with_starter(
            sample_cfg(),
            false,
            true,
            RenderStyle::PLAIN,
            |cfg, on_starting| {
                on_starting(&unit, &cfg.pool);
                Ok(pool_service::UpOutcome {
                    pool: cfg.pool,
                    array_guid: guid,
                    unit: unit.clone(),
                })
            },
            |msg| json_notices.push(msg.to_string()),
        )
        .unwrap();
        assert!(
            json_notices.is_empty(),
            "json mode must suppress starting-unit notice"
        );
        let mut json_out = Vec::new();
        assert_eq!(
            crate::output::emit_outcome(&json_outcome, true, &mut json_out).unwrap(),
            0
        );
        let env: serde_json::Value = serde_json::from_slice(&json_out).unwrap();
        assert_eq!(env["status"], "ok");
        assert_eq!(env["exit_code"], 0);
        assert_eq!(env["data"]["pool"], "tank");
        assert_eq!(env["data"]["array_guid"], guid.to_hex());
        assert_eq!(env["data"]["unit"], unit);

        // Starter errors propagate unchanged.
        let err = cmd_up_with_starter(
            sample_cfg(),
            false,
            false,
            RenderStyle::PLAIN,
            |_cfg, _on_starting| anyhow::bail!("systemctl failed"),
            |_msg| {},
        )
        .unwrap_err();
        assert!(format!("{err:#}").contains("systemctl failed"));
    }
}
