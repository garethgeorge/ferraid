//! `ferraidd` entry point: parse arguments and route them to the CLI
//! modules (`ferraidd::cli` and its `cli_*` siblings).

use clap::Parser;
use ferraidd::cli::{Cli, dispatch};

fn main() -> anyhow::Result<()> {
    env_logger::builder()
        .format_target(false)
        .format_timestamp(None)
        .init();

    dispatch(Cli::parse())
}
