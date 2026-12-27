//! Unified `ferraid` command-line interface and interactive `ratatui` dashboard.
//!
//! Dispatches daily top-level verbs (`status`, `top`, `events`, `up`, `down`,
//! `scrub`, `cancel`, `pause`, `resume`, `serve`) alongside `pool`, `disk`,
//! `inspect-config`, `completions`, and hidden `internal udev-link`
//! subcommands ([`cli`], [`cli_control`], [`cli_offline`], [`cli_daemon`],
//! [`inspect_config`]). Wraps `--json` results in nested `CliJsonEnvelope` /
//! `CliJsonErrorEnvelope` with exit codes `0`/`1`/`2`/`3` ([`output`]), renders
//! `NO_COLOR`/`--plain`-safe terminal views ([`render`]), and powers the live
//! `ferraid top` dashboard behind the `tui` feature flag.

pub mod cli;
pub mod cli_control;
pub mod cli_daemon;
pub mod cli_offline;
pub mod inspect_config;
pub mod output;
pub mod render;
// Keep `crates/ferraid-cli/src/tui/` `crate::sampler::*` paths resolving
// without retaining a separate pass-through `sampler.rs` file.
#[cfg(feature = "tui")]
pub(crate) use ferraid_proto::sampler;
#[cfg(test)]
pub(crate) mod test_support;
#[cfg(feature = "tui")]
pub mod tui;
