//! Thin CLI adapter bridging `ferraid serve` and `ferraid up` to
//! [`ferraid_engine::control::pool_service::PoolService`].

use std::path::PathBuf;
use std::time::Duration;

use anyhow::Result;
use ferraid_core::array::ExternalIntentErrorPolicy;

use ferraid_engine::control::pool_service::{
    self, PoolService, PoolServiceConfig, RecoveryProgressTick,
};

/// Arguments parsed by `ferraid serve` / `ferraid up`.
pub struct ServeCmdArgs {
    pub pool: String,
    pub run_dir: Option<PathBuf>,
    pub host_config_dir: Option<PathBuf>,
    pub by_ferraid_dir: Option<PathBuf>,
    pub devices: Vec<PathBuf>,
    pub scan_dir: Option<PathBuf>,
    pub intent_log_dir: Option<PathBuf>,
    pub allow_degraded: bool,
    pub read_only: bool,
    pub allow_grown_disk: bool,
    pub accept_fs_change: bool,
    pub allow_cloned_disk: bool,
    pub no_intent_bitmap: bool,
    pub config_backups: Vec<PathBuf>,
    pub external_intent_policy: ExternalIntentErrorPolicy,
}

impl From<ServeCmdArgs> for PoolServiceConfig {
    fn from(a: ServeCmdArgs) -> Self {
        PoolServiceConfig {
            pool: a.pool,
            run_dir: a.run_dir,
            host_config_dir: a.host_config_dir,
            by_ferraid_dir: a.by_ferraid_dir,
            devices: a.devices,
            scan_dir: a.scan_dir,
            intent_log_dir: a.intent_log_dir,
            allow_degraded: a.allow_degraded,
            read_only: a.read_only,
            allow_grown_disk: a.allow_grown_disk,
            accept_fs_change: a.accept_fs_change,
            allow_cloned_disk: a.allow_cloned_disk,
            no_intent_bitmap: a.no_intent_bitmap,
            config_backups: a.config_backups,
            external_intent_policy: a.external_intent_policy,
        }
    }
}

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
pub fn cmd_serve(args: ServeCmdArgs) -> Result<()> {
    run_pool_service_with_tty_progress(args.into())
}

/// `ferraid up <pool>`: starts `ferraid@<guid>.service` or runs in-process with
/// `--foreground`.
pub fn cmd_up(args: ServeCmdArgs, foreground: bool, json: bool) -> Result<()> {
    if foreground {
        return run_pool_service_with_tty_progress(args.into());
    }
    let outcome = pool_service::cmd_up_with_outcome(args.into(), |unit, pool| {
        if !json {
            println!("starting systemd unit {unit} for pool '{pool}'...");
        }
    })?;
    if json {
        println!(
            "{}",
            serde_json::to_string_pretty(&serde_json::json!({
                "status": "ok",
                "pool": outcome.pool,
                "array_guid": outcome.array_guid.to_hex(),
                "unit": outcome.unit,
            }))?
        );
    } else {
        println!("pool '{}' is online ({})", outcome.pool, outcome.unit);
    }
    Ok(())
}
