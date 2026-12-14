//! `ferraid` unified binary entry point (Design 02 §2.1, §7.1–§7.2).
//!
//! Uniform exit codes honored identically in human and `--json` output modes:
//! - `0`: OK / Healthy
//! - `1`: Error / Usage / PermissionDenied / NotFound / Missing confirmation
//! - `2`: Needs Attention (`status`: degraded, rebuilding, warnings, errors)
//! - `3`: Busy / Conflict (mounted vdevs, flock held, stale/expired plan,
//!   unimported foreign pool, unverified nonraid R/W)

use std::process::ExitCode;

use clap::Parser;
use ferraid_cli::cli::{Cli, dispatch};
use ferraid_engine::control::pool_service::classify_error_exit;

fn main() -> ExitCode {
    env_logger::builder()
        .format_target(false)
        .format_timestamp(None)
        .init();

    match dispatch(Cli::parse()) {
        Ok(code) => ExitCode::from(code),
        Err(e) => {
            let (code, already_printed) = classify_error_exit(&e);
            if !already_printed {
                eprintln!("Error: {e:#}");
            }
            ExitCode::from(code)
        }
    }
}
