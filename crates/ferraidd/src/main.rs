//! `ferraidd` entry point: parse arguments and route them to the CLI
//! modules (`ferraidd::cli` and its `cli_*` siblings).
//!
//! Exit codes: 0 = success; 1 = any error; 2 = `status` ran fine but the
//! array needs operator attention (degraded/rebuilding/failed member or a
//! recorded operation error) — so `ferraidd status <pool> || alert` works
//! in cron without parsing text.

use std::process::ExitCode;

use clap::Parser;
use ferraidd::cli::{Cli, dispatch};

fn main() -> ExitCode {
    env_logger::builder()
        .format_target(false)
        .format_timestamp(None)
        .init();

    match dispatch(Cli::parse()) {
        Ok(code) => ExitCode::from(code),
        Err(e) => {
            eprintln!("Error: {e:#}");
            ExitCode::from(1)
        }
    }
}
