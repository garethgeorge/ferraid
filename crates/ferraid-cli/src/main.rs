//! `ferraid` unified binary entry point.
//!
//! Uniform exit codes honored identically in human and `--json` output modes:
//! - `0`: OK / Healthy
//! - `1`: Error / Usage / PermissionDenied / NotFound / Missing confirmation
//! - `2`: Needs Attention (`status`: degraded, rebuilding, warnings, errors)
//! - `3`: Busy / Conflict (mounted vdevs, flock held, stale/expired plan,
//!   unimported foreign pool)

use std::io;
use std::process::ExitCode;

use clap::Parser;
use ferraid_cli::cli::{Cli, dispatch};
use ferraid_cli::output::{emit_error, emit_outcome};

fn main() -> ExitCode {
    env_logger::builder()
        .format_target(false)
        .format_timestamp(None)
        .init();

    let cli = Cli::parse();
    let json = cli.output.json;
    let res = dispatch(cli);
    let mut stdout = io::stdout().lock();
    let mut stderr = io::stderr().lock();

    let code = match res {
        Ok(outcome) => match emit_outcome(&outcome, json, &mut stdout) {
            Ok(code) => code,
            Err(e) => emit_error(&e, json, &mut stdout, &mut stderr),
        },
        Err(e) => emit_error(&e, json, &mut stdout, &mut stderr),
    };
    ExitCode::from(code)
}
