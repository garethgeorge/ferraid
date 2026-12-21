//! Thin CLI adapter bridging `ferraid serve` and `ferraid up` to
//! [`ferraid_control::control::pool_service::PoolService`].

use std::time::Duration;

use anyhow::Result;
use ferraid_core::meta::PoolGuid;

use crate::output::CommandOutcome;
use ferraid_control::control::errors::ExitClass;
use ferraid_control::control::pool_service::{
    self, PoolService, PoolServiceConfig, RecoveryProgressTick,
};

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
