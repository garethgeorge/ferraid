//! Thin CLI adapter bridging `ferraid serve` and `ferraid up` to
//! [`ferraid_control::control::pool_service::PoolService`].

use std::time::Duration;

use anyhow::Result;

use ferraid_control::control::pool_service::{
    self, PoolService, PoolServiceConfig, RecoveryProgressTick,
};

fn run_pool_service_with_tty_progress(cfg: PoolServiceConfig) -> Result<()> {
    let poll = if crate::render::stdout_is_tty() {
        Duration::from_secs(1)
    } else {
        Duration::from_secs(2)
    };
    let mut reporter: Option<crate::render::ProgressReporter> = None;
    PoolService::run_with_progress(cfg, poll, |tick| match tick {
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
    })
}

/// `ferraid serve <pool>`: systemd template unit (`ferraid@.service`) worker.
pub fn cmd_serve(cfg: PoolServiceConfig) -> Result<()> {
    run_pool_service_with_tty_progress(cfg)
}

/// `ferraid up <pool>`: starts `ferraid@<guid>.service` or runs in-process with
/// `--foreground`.
pub fn cmd_up(cfg: PoolServiceConfig, foreground: bool, json: bool) -> Result<()> {
    if foreground {
        return run_pool_service_with_tty_progress(cfg);
    }
    let outcome = pool_service::cmd_up_with_outcome(cfg, |unit, pool| {
        if !json {
            println!("starting systemd unit {unit} for pool '{pool}'...");
        }
    })?;
    if json {
        crate::cli_control::print_json(&serde_json::json!({
            "status": "ok",
            "pool": outcome.pool,
            "array_guid": outcome.array_guid.to_hex(),
            "unit": outcome.unit,
        }))?;
    } else {
        println!("pool '{}' is online ({})", outcome.pool, outcome.unit);
    }
    Ok(())
}
