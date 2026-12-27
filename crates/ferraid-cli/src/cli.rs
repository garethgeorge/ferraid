//! Hybrid `ferraid` command-line surface: short daily top-level verbs
//! (`status`, `top`, `events`, `up`, `down`, `scrub`, `cancel`, `pause`,
//! `resume`, `serve`) plus explicit namespaces (`pool`, `disk`) for
//! structural and destructive operations, with mutating verbs routed through
//! the stateless `PreviewPlan -> Execute` confirmation flow.

use std::io::{self, BufRead, IsTerminal, Write};
use std::path::{Path, PathBuf};

use anyhow::Result;
use clap::builder::{PossibleValuesParser, TypedValueParser as _};
use clap::{Args, CommandFactory, Parser, Subcommand};
use ferraid_core::array::{ExternalIntentErrorPolicy, OpKind};
use ferraid_core::layout::DEFAULT_REGION_SIZE;
use ferraid_core::meta::{ConfigPlacement, Guid, MemberRole, MemberState, PoolGuid, ShortHex};
use ferraid_proto::rpc::{ActionPlan, ConfirmFlags, JobAction};

use crate::output::CommandOutcome;
use crate::render::{self, ColorMode, RenderStyle};
use ferraid_control::admin::pool_create::DataInitMode;
use ferraid_control::control::errors::ExitClass;
use ferraid_control::control::pool_service::{self, PoolServiceConfig};
use ferraid_datapath::disk::planner::{PlanError, check_confirmations};

// ---- Clap value parsers (direct domain types, zero mirror enums; `S8`) ----

fn job_kind_parser() -> impl clap::builder::TypedValueParser<Value = OpKind> {
    PossibleValuesParser::new(["scrub", "verify", "rebuild"]).map(|s| match s.as_str() {
        "scrub" => OpKind::Scrub,
        "verify" => OpKind::Verify,
        "rebuild" => OpKind::Rebuild,
        _ => unreachable!(),
    })
}

fn intent_error_policy_parser()
-> impl clap::builder::TypedValueParser<Value = ExternalIntentErrorPolicy> {
    PossibleValuesParser::new(["degrade-log", "fail-writes"]).map(|s| match s.as_str() {
        "degrade-log" => ExternalIntentErrorPolicy::DegradeIntent,
        "fail-writes" => ExternalIntentErrorPolicy::FailClosed,
        _ => unreachable!(),
    })
}

// ---- Shared clap argument groups -----------------------------------------

/// Output format for `ferraid status` (`--json` remains supported independently).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, clap::ValueEnum)]
pub enum StatusFormat {
    #[default]
    Human,
    Prometheus,
}

/// Global output-formatting options (`--json`, `--plain`, `--color`),
/// accepted before or after any subcommand (`P1-15`).
#[derive(Args, Debug, Clone, Copy, Default)]
pub struct OutputArgs {
    /// Emit machine-readable JSON output.
    #[arg(long, global = true)]
    pub json: bool,
    /// Plain ASCII output with zero ANSI escape sequences or Unicode glyphs.
    #[arg(long, global = true)]
    pub plain: bool,
    /// ANSI color mode (`auto`, `always`, `never`).
    #[arg(long, global = true, value_enum, default_value_t = ColorMode::Auto)]
    pub color: ColorMode,
}

impl OutputArgs {
    pub fn style(&self) -> RenderStyle {
        RenderStyle::resolve(self.color, self.plain)
    }
}

/// Common `PreviewPlan -> Execute` confirmation options (`--dry-run`, `--yes`).
///
/// Destructive `--force` is intentionally separated and attached ONLY to verbs
/// that actually consume it (`P2-K7`).
#[derive(Args, Debug, Clone, Copy, Default)]
pub struct ConfirmArgs {
    /// Preview the ActionPlan without modifying disks or pool state.
    #[arg(long)]
    pub dry_run: bool,
    /// Skip interactive confirmation prompt (required for non-TTY scripts).
    #[arg(short = 'y', long)]
    pub yes: bool,
}

impl ConfirmArgs {
    pub fn into_confirm(self, output: OutputArgs) -> PlanConfirmArgs {
        PlanConfirmArgs {
            dry_run: self.dry_run,
            yes: self.yes,
            json: output.json,
            style: output.style(),
        }
    }
}

/// Common pool-service runtime options shared between `up` and `serve`.
#[derive(Args, Debug, Clone)]
pub struct ServeArgs {
    /// Bring the array online even if data or parity disks are missing/failed.
    #[arg(long)]
    pub allow_degraded: bool,
    /// Serve the pool strictly read-only (zero metadata/intent writes).
    #[arg(long)]
    pub read_only: bool,
    /// Explicit member device paths (repeatable; skips scanning).
    #[arg(long)]
    pub device: Vec<PathBuf>,
    /// Directory to scan for member devices (default: /sys/block whole block devices).
    #[arg(long)]
    pub scan_dir: Option<PathBuf>,
    /// Override directory for external write-intent logs (`intent_p*.img`).
    #[arg(long)]
    pub intent_log_dir: Option<PathBuf>,
    /// Override base directory for `/dev/disk/by-ferraid/<pool>/<member>` symlinks.
    #[arg(long)]
    pub by_ferraid_dir: Option<PathBuf>,
    /// Write-path error policy when an external `intent_p*.img` hits EIO/ENOSPC.
    #[arg(long, value_parser = intent_error_policy_parser(), default_value = "degrade-log")]
    pub intent_error_policy: ExternalIntentErrorPolicy,
}

impl ServeArgs {
    pub fn into_service_config(
        self,
        pool: String,
        run_dir: Option<PathBuf>,
        host_config_dir: Option<PathBuf>,
    ) -> PoolServiceConfig {
        PoolServiceConfig {
            pool,
            required_guid: None,
            run_dir,
            host_config_dir,
            by_ferraid_dir: self.by_ferraid_dir,
            devices: self.device,
            scan_dir: self.scan_dir,
            intent_log_dir: self.intent_log_dir,
            allow_degraded: self.allow_degraded,
            read_only: self.read_only,
            external_intent_policy: self.intent_error_policy,
        }
    }
}

fn parse_pool_guid_arg(s: &str) -> std::result::Result<PoolGuid, String> {
    let guid = Guid::parse(s.trim()).map_err(|e| {
        format!("`ferraid serve` requires a canonical pool GUID (32 hex chars or UUID): {e}")
    })?;
    PoolGuid::try_from(guid).map_err(|e| format!("invalid pool GUID: {e}"))
}

const DISK_DISCOVERY_HELP: &str = "\
Tip: list host block devices with `lsblk -d -o NAME,SIZE,MODEL,SERIAL,FSTYPE`.\n\
Prefer stable `/dev/disk/by-id/...` or `/dev/mapper/...` paths, and pass `--dry-run` to preview.";

// ---- Clap command tree -----------------------------------------------------

#[derive(Parser, Debug)]
#[command(
    name = "ferraid",
    about = "Ferraid userspace positional-parity RAID control plane & worker"
)]
pub struct Cli {
    /// Override runtime socket/lock base directory (default: $FERRAID_RUN_DIR
    /// or /run/ferraid).
    #[arg(long, global = true)]
    pub run_dir: Option<PathBuf>,

    /// Override host config store base directory (stores
    /// `<dir>/<pool_guid>/config.img`; defaults to $FERRAID_VAR_DIR/pools or
    /// /var/lib/ferraid/pools).
    #[arg(long = "host-config-dir", global = true)]
    pub host_config_dir: Option<PathBuf>,

    #[command(flatten)]
    pub output: OutputArgs,

    #[command(subcommand)]
    pub command: Command,
}

#[derive(Subcommand, Debug)]
pub enum Command {
    /// Print pool status (one-shot or `--all` overview; use `ferraid top` for live watch).
    #[command(alias = "st")]
    Status {
        /// Pool name or unique >=4-char hex GUID prefix (auto-selects sole pool when omitted).
        pool: Option<String>,
        /// Show all known pools in a summary table.
        #[arg(long)]
        all: bool,
        /// Probe `/sys/block` whole block devices for foreign/unregistered pools (requires root).
        #[arg(long)]
        scan_disks: bool,
        /// Optional device directory to scan for foreign/unregistered pools.
        #[arg(long)]
        scan_dir: Option<PathBuf>,
        /// Output format (`human` or `prometheus`; mutually exclusive with `--json`).
        #[arg(long, value_enum, conflicts_with = "json")]
        format: Option<StatusFormat>,
    },

    /// Interactive full-screen live dashboard (real-time IO graphs, latency, jobs, drill-down).
    Top {
        /// Pool name or unique >=4-char hex GUID prefix (auto-selects sole pool when omitted).
        pool: Option<String>,
        /// Telemetry tick cadence in seconds (1..=60, default 1).
        #[arg(long, default_value_t = 1, value_parser = clap::value_parser!(u64).range(1..=60))]
        interval: u64,
    },

    /// Display or tail a live pool's bounded event ring.
    Events {
        /// Pool name or unique >=4-char hex GUID prefix (auto-selects sole pool when omitted).
        pool: Option<String>,
        /// Follow live events as they occur.
        #[arg(short = 'f', long)]
        follow: bool,
        /// Only show events with `seq > SINCE`.
        #[arg(long)]
        since: Option<u64>,
        /// Maximum number of historical events to display.
        #[arg(long)]
        limit: Option<usize>,
    },

    /// Bring a local pool online (via `ferraid@<guid>.service` or `--foreground`).
    Up {
        /// Pool name or unique >=4-char hex GUID prefix (required).
        pool: String,
        /// Run `PoolService` in-process without systemd (dev, containers, tests).
        #[arg(long)]
        foreground: bool,
        #[command(flatten)]
        serve: ServeArgs,
    },

    /// Mount-aware phased stop of a running pool (exits 3 if volumes are mounted unless `--force`).
    Down {
        /// Pool name or unique >=4-char hex GUID prefix (required).
        pool: String,
        /// Force stop even with mounted vdevs (or clean orphaned quiesced ublk devs after crash loop).
        #[arg(long)]
        force: bool,
        /// Teardown timeout in seconds.
        #[arg(long, default_value_t = 300)]
        timeout: u64,
        /// Override base directory for `/dev/disk/by-ferraid` symlink cleanup.
        #[arg(long)]
        by_ferraid_dir: Option<PathBuf>,
    },

    /// Start a background parity scrub (or read-only `--verify-only` check).
    Scrub {
        /// Pool name or unique >=4-char hex GUID prefix (auto-selects sole pool when omitted).
        pool: Option<String>,
        /// Run read-only parity verification without modifying parity disks.
        #[arg(long)]
        verify_only: bool,
        /// Return immediately after starting the job.
        #[arg(long)]
        no_wait: bool,
    },

    /// Cooperatively cancel a running background job (`scrub`, `verify`, or `rebuild`).
    Cancel {
        /// Pool name or unique >=4-char hex GUID prefix (required).
        pool: String,
        /// Background job to cancel.
        #[arg(value_parser = job_kind_parser())]
        job: OpKind,
    },

    /// Cooperatively pause a running background job (`scrub`, `verify`, or `rebuild`).
    Pause {
        /// Pool name or unique >=4-char hex GUID prefix (required).
        pool: String,
        /// Background job to pause.
        #[arg(value_parser = job_kind_parser())]
        job: OpKind,
    },

    /// Resume a paused background job (`scrub`, `verify`, or `rebuild`).
    Resume {
        /// Pool name or unique >=4-char hex GUID prefix (required).
        pool: String,
        /// Background job to resume.
        #[arg(value_parser = job_kind_parser())]
        job: OpKind,
    },

    /// Systemd template unit (`ferraid@.service`) worker entrypoint.
    Serve {
        /// Canonical non-zero pool GUID (32 hex chars or 36-char UUID, e.g. `%i`).
        #[arg(value_name = "POOL_GUID", value_parser = parse_pool_guid_arg)]
        pool_guid: PoolGuid,
        #[command(flatten)]
        serve: ServeArgs,
    },

    /// Pool-level administration (`list`, `create`, `import`, `rename`, `recover`).
    Pool {
        #[command(subcommand)]
        action: PoolCommand,
    },

    /// Member disk administration (`fail`, `replace`, `reattach`, `add`, `remove`, `wipe`, `rebind`).
    Disk {
        #[command(subcommand)]
        action: DiskCommand,
    },

    /// Inspect A/B `ConfigPage` slots on a disk, GPT Partition 2, `config.img`, or pool target.
    InspectConfig {
        /// File path / block device / partition node, OR pool name / unique >=4-char hex GUID prefix.
        target: String,
        /// Explicit member device paths (repeatable; used when resolving a pool target).
        #[arg(long)]
        device: Vec<PathBuf>,
        /// Directory to scan for GPT Partition 2 replicas when resolving a pool target.
        #[arg(long)]
        scan_dir: Option<PathBuf>,
    },

    /// Systemd template unit (`ferraid@.service`), udev rules, and tmpfiles integration.
    Systemd {
        #[command(subcommand)]
        action: SystemdCommand,
    },

    /// Generate static shell completion scripts (`bash`, `zsh`, `fish`, ...).
    Completions {
        /// Target shell.
        #[arg(value_enum)]
        shell: clap_complete::Shell,
    },

    /// Internal udev helper (`udev-link`).
    #[command(hide = true)]
    Internal {
        #[command(subcommand)]
        action: InternalCommand,
    },
}

#[derive(Subcommand, Debug)]
pub enum PoolCommand {
    /// List local live/stopped pools (and foreign pools when `--scan-disks` or `--scan-dir`).
    List {
        /// Optional device directory to scan for foreign pools.
        #[arg(long)]
        scan_dir: Option<PathBuf>,
        /// Probe `/sys/block` whole block devices for foreign/unregistered pools (requires root).
        #[arg(long)]
        scan_disks: bool,
    },

    /// Initialize a new pool (defaults to on-disk Partition 2 + host config).
    #[command(after_help = DISK_DISCOVERY_HELP)]
    Create {
        /// Pool name (`[A-Za-z0-9][A-Za-z0-9._-]{0,62}`).
        pool: String,
        /// Data disk device path (repeatable; order defines data-0, data-1, ...).
        #[arg(long, required = true)]
        data: Vec<PathBuf>,
        /// Parity disk device path (repeatable; order defines parity-0, parity-1, ...).
        #[arg(long, required = true)]
        parity: Vec<PathBuf>,
        /// Store config only on the host (`config.img`) with zero Partition 2 replicas on disks.
        #[arg(long)]
        host_only_config: bool,
        /// Directory for external write-intent logs (`intent_p*.img`).
        #[arg(long)]
        intent_log_dir: Option<PathBuf>,
        /// Write-intent dirty-region size in bytes.
        #[arg(long, default_value_t = DEFAULT_REGION_SIZE)]
        region_size: u64,
        /// Keep existing data on pre-populated data disks (strictly zero-touch).
        #[arg(long, conflicts_with = "force")]
        keep_existing_data: bool,
        /// Overwrite existing foreign signatures on target disks.
        #[arg(long, conflicts_with = "keep_existing_data")]
        force: bool,
        #[command(flatten)]
        confirm: ConfirmArgs,
    },

    /// Explicitly import a foreign pool discovered on disk onto this host.
    Import {
        /// Pool name or GUID prefix.
        pool_or_guid: String,
        /// Optional explicit member device paths (repeatable).
        #[arg(long)]
        device: Vec<PathBuf>,
        /// Directory to scan for member devices.
        #[arg(long)]
        scan_dir: Option<PathBuf>,
        /// Preserve existing parity epochs instead of forcing full parity resync.
        #[arg(long)]
        trust_existing_parity: bool,
        /// Rename the pool during import (required when a local pool already uses this name).
        #[arg(long, value_name = "NEW_NAME")]
        rename: Option<String>,
        /// Overwrite existing corrupt or empty local `config.img` from verified disk replicas.
        #[arg(long)]
        force: bool,
        #[command(flatten)]
        confirm: ConfirmArgs,
    },

    /// Rename a stopped pool (offline only).
    Rename {
        /// Existing pool name or unique GUID prefix.
        pool: String,
        /// New pool name (`[A-Za-z0-9][A-Za-z0-9._-]{0,62}`).
        new_name: String,
        /// Explicit member device paths (repeatable).
        #[arg(long)]
        device: Vec<PathBuf>,
        /// Directory to scan for member devices.
        #[arg(long)]
        scan_dir: Option<PathBuf>,
        #[command(flatten)]
        confirm: ConfirmArgs,
    },

    /// Offline `ConfigMirror` roll-forward / conflict-resolution repair helper.
    Recover {
        /// Pool name or unique GUID prefix.
        pool: String,
        /// Explicit member device paths (repeatable).
        #[arg(long)]
        device: Vec<PathBuf>,
        /// Directory to scan for member devices.
        #[arg(long)]
        scan_dir: Option<PathBuf>,
        /// Bypass consensus and force-adopt the specified replica (`data-0`/`parity-0`,
        /// `host`/`host:0`/`config.img`, `disk:<uuid>`, UUID, or device path) to resolve
        /// split-brain or active-replica lag >= 2.
        #[arg(long, value_name = "TARGET")]
        accept_replica: Option<String>,
        #[command(flatten)]
        confirm: ConfirmArgs,
    },
}

#[derive(Subcommand, Debug)]
pub enum DiskCommand {
    /// Administratively fail a member disk on a live pool.
    Fail {
        pool: String,
        /// Member name or GUID prefix.
        disk: String,
        #[command(flatten)]
        confirm: ConfirmArgs,
    },

    /// Replace a failed member disk with a new device and start checkpointed rebuild.
    #[command(after_help = DISK_DISCOVERY_HELP)]
    Replace {
        pool: String,
        /// Failed member name or GUID prefix.
        old: String,
        /// Path to the replacement block device / image.
        new_dev: PathBuf,
        /// Return immediately after starting the rebuild.
        #[arg(long)]
        no_wait: bool,
        /// Overwrite existing foreign signatures on the replacement device.
        #[arg(long)]
        force: bool,
        #[command(flatten)]
        confirm: ConfirmArgs,
    },

    /// Rebuild a failed member onto its own recorded device.
    Reattach {
        pool: String,
        /// Failed member name or GUID prefix.
        disk: String,
        /// Return immediately after starting the rebuild.
        #[arg(long)]
        no_wait: bool,
        #[command(flatten)]
        confirm: ConfirmArgs,
    },

    /// Offline: grow a stopped pool by adding one or more data and/or parity disks.
    #[command(after_help = DISK_DISCOVERY_HELP)]
    Add {
        pool: String,
        /// New data disk device path (repeatable).
        #[arg(long, required_unless_present = "parity")]
        data: Vec<PathBuf>,
        /// New parity disk device path (repeatable; allocates next unused P/Q/R slot up to 3 total).
        #[arg(long, required_unless_present = "data")]
        parity: Vec<PathBuf>,
        /// Existing member device paths (repeatable; skips scanning).
        #[arg(long)]
        device: Vec<PathBuf>,
        /// Directory to scan for existing member devices.
        #[arg(long)]
        scan_dir: Option<PathBuf>,
        /// Keep existing data on pre-populated new data disks.
        #[arg(long, conflicts_with_all = ["force", "clear", "precleared"])]
        keep_existing_data: bool,
        /// Offline zero-fill new data disk payload before config commit so existing parity stays valid.
        #[arg(long, conflicts_with_all = ["keep_existing_data", "precleared"])]
        clear: bool,
        /// Skip zeroing new data disks (caller asserts all payload bytes are already zero; un-zeroed bytes invalidate parity).
        #[arg(long, conflicts_with_all = ["keep_existing_data", "clear"])]
        precleared: bool,
        /// Overwrite existing foreign signatures on new disks.
        #[arg(long, conflicts_with = "keep_existing_data")]
        force: bool,
        /// Override directory for external write-intent logs.
        #[arg(long)]
        intent_log_dir: Option<PathBuf>,
        #[command(flatten)]
        confirm: ConfirmArgs,
    },

    /// Offline: remove a parity or failed member from a stopped pool.
    Remove {
        pool: String,
        /// Member name or GUID prefix.
        disk: String,
        /// Existing member device paths (repeatable; skips scanning).
        #[arg(long)]
        device: Vec<PathBuf>,
        /// Directory to scan for existing member devices.
        #[arg(long)]
        scan_dir: Option<PathBuf>,
        /// Erase ferraid metadata on the removed disk after config commit.
        #[arg(long)]
        wipe_metadata: bool,
        /// Override directory for external write-intent logs.
        #[arg(long)]
        intent_log_dir: Option<PathBuf>,
        #[command(flatten)]
        confirm: ConfirmArgs,
    },

    /// Offline: safely erase ferraid metadata from stopped member device(s).
    Wipe {
        /// Target device path(s) to wipe.
        #[arg(required = true)]
        devices: Vec<PathBuf>,
        /// Owning pool name or GUID prefix (safety confirmation).
        #[arg(long, required = true)]
        confirm_pool: String,
        /// Allow wiping devices belonging to an unregistered/foreign pool.
        #[arg(long)]
        force: bool,
        #[command(flatten)]
        confirm: ConfirmArgs,
    },

    /// Offline: rebind an external or HBA-swapped member identity in a stopped pool.
    Rebind {
        pool: String,
        /// Member name or GUID prefix.
        disk: String,
        /// New device path to bind.
        dev: PathBuf,
        /// Optional existing member/parity device paths (for GPT Partition 2 commit).
        #[arg(long)]
        device: Vec<PathBuf>,
        /// Bypass non-blank/foreign signature checks on the rebind target.
        #[arg(long)]
        force: bool,
        #[command(flatten)]
        confirm: ConfirmArgs,
    },
}

#[derive(Subcommand, Debug)]
pub enum SystemdCommand {
    /// Install embedded systemd unit (`ferraid@.service`), udev rules, and tmpfiles config.
    Install {
        /// Print rendered unit, udev, and tmpfiles contents without writing or requiring root.
        #[arg(long, conflicts_with = "dry_run")]
        print: bool,
        /// Show planned destination paths, binary path, and reload commands without writing.
        #[arg(long, conflicts_with = "print")]
        dry_run: bool,
        /// Skip interactive confirmation prompt (required in non-TTY or `--json` mode).
        #[arg(short = 'y', long)]
        yes: bool,
        /// Override binary path embedded into `ExecStart=` and udev `IMPORT{program}=`.
        #[arg(long)]
        bin_path: Option<PathBuf>,
        /// Target root directory (default: `/`; skips live reloads when != `/`).
        #[arg(long, default_value = "/")]
        root: PathBuf,
    },
}

#[derive(Subcommand, Debug)]
pub enum InternalCommand {
    /// Read-only `udev` helper printing `ID_FERRAID_POOL` and `ID_FERRAID_MEMBER`.
    UdevLink {
        /// Kernel block device name (`ublkb0` or `/dev/ublkb0`).
        devname: String,
    },
}

// ---- Shared PreviewPlan -> Execute Confirmation Helper ---------------------

/// Common confirmation & output arguments for all mutating `PreviewPlan ->
/// Execute` CLI commands.
#[derive(Debug, Clone, Copy)]
pub struct PlanConfirmArgs {
    pub dry_run: bool,
    pub yes: bool,
    pub json: bool,
    pub style: RenderStyle,
}

/// Outcome of [`confirm_action_plan`]: proceed to mutation or emit the
/// `--dry-run` plan through the central [`CommandOutcome`] / [`crate::output::CliJsonEnvelope`]
/// boundary (`F-2`).
#[derive(Debug)]
pub enum PlanConfirmOutcome {
    Proceed,
    DryRun(CommandOutcome),
}

/// Evaluate [`ActionPlan`] confirmation rules:
/// - `--dry-run`: return [`PlanConfirmOutcome::DryRun`] carrying both human and
///   JSON plan payloads so `main.rs` wraps `--json` in [`crate::output::CliJsonEnvelope`].
/// - Validate all required [`ConfirmFlags`] (`--keep-existing-data`/`--force`/`--confirm-pool`),
///   preserving typed [`PlanError::MissingConfirmation`] (`F-3`).
/// - `--yes`: return [`PlanConfirmOutcome::Proceed`] immediately.
/// - Interactive TTY: render plan + prompt `Proceed? [y/N]: ` strictly to `stderr`
///   so `stdout` remains clean for pipes and `--json` (`P2-K15`). Declining
///   returns typed [`PlanError::MissingConfirmation`] (`"aborted"`).
/// - Non-TTY without `--yes`: refuse cleanly with typed [`PlanError::MissingConfirmation`].
pub fn confirm_action_plan(
    plan: &ActionPlan,
    provided: &ConfirmFlags,
    args: PlanConfirmArgs,
) -> Result<PlanConfirmOutcome> {
    let stdin_is_tty = io::stdin().is_terminal();
    let mut stdin = io::stdin().lock();
    let mut stderr = io::stderr().lock();
    confirm_action_plan_with_io(plan, provided, args, stdin_is_tty, &mut stdin, &mut stderr)
}

pub fn confirm_action_plan_with_io<R: BufRead, W: Write>(
    plan: &ActionPlan,
    provided: &ConfirmFlags,
    args: PlanConfirmArgs,
    stdin_is_tty: bool,
    reader: &mut R,
    err: &mut W,
) -> Result<PlanConfirmOutcome> {
    if args.dry_run {
        let human = render::format_action_plan(plan, args.style);
        return Ok(PlanConfirmOutcome::DryRun(CommandOutcome::ok(human, plan)?));
    }

    if let Err(e) = check_confirmations(&plan.required_confirmations, provided) {
        if !args.json {
            write!(err, "{}", render::format_action_plan(plan, args.style))?;
        }
        return Err(e.into());
    }

    if args.yes {
        return Ok(PlanConfirmOutcome::Proceed);
    }

    if !stdin_is_tty {
        if !args.json {
            write!(err, "{}", render::format_action_plan(plan, args.style))?;
        }
        return Err(PlanError::MissingConfirmation(
            "confirmation required: re-run with `--yes` for non-interactive execution \
             (or `--dry-run` to preview the plan)"
                .into(),
        )
        .into());
    }

    write!(err, "{}", render::format_action_plan(plan, args.style))?;
    write!(err, "Proceed? [y/N]: ")?;
    err.flush()?;
    let mut answer = String::new();
    reader.read_line(&mut answer)?;
    let trimmed = answer.trim();
    if trimmed.eq_ignore_ascii_case("y") || trimmed.eq_ignore_ascii_case("yes") {
        Ok(PlanConfirmOutcome::Proceed)
    } else {
        writeln!(err, "aborted")?;
        Err(PlanError::MissingConfirmation("aborted".into()).into())
    }
}

// ---- Dispatch --------------------------------------------------------------

fn dispatch_job_control(
    pool: &str,
    job: OpKind,
    action: JobAction,
    output: OutputArgs,
    run_dir: Option<&Path>,
    host_config_dir: Option<&Path>,
) -> Result<CommandOutcome> {
    crate::cli_control::cmd_job_control(pool, job, action, output.style(), run_dir, host_config_dir)
}

/// Route a parsed `ferraid` command line and return a structured
/// [`CommandOutcome`] for central rendering and exit-code reporting in
/// `main.rs` (`P1-15`).
pub fn dispatch(cli: Cli) -> Result<CommandOutcome> {
    dispatch_inner(cli, None)
}

#[cfg(test)]
pub(crate) fn dispatch_with_poll_interval(
    cli: Cli,
    job_poll_interval: std::time::Duration,
) -> Result<CommandOutcome> {
    dispatch_inner(cli, Some(job_poll_interval))
}

fn dispatch_inner(
    cli: Cli,
    job_poll_interval: Option<std::time::Duration>,
) -> Result<CommandOutcome> {
    let run_dir = cli.run_dir;
    let host_config_dir = cli.host_config_dir;
    let output = cli.output;

    match cli.command {
        Command::Status {
            pool,
            all,
            scan_disks,
            scan_dir,
            format,
        } => crate::cli_control::cmd_status_formatted(
            pool.as_deref(),
            all,
            scan_disks,
            output.plain,
            output.color,
            format.unwrap_or_default(),
            scan_dir.as_deref(),
            run_dir.as_deref(),
            host_config_dir.as_deref(),
        ),
        Command::Top { pool, interval } => {
            let class = crate::cli_control::cmd_top(
                pool.as_deref(),
                interval.saturating_mul(1_000),
                output.plain,
                output.color,
                output.json,
                run_dir.as_deref(),
                host_config_dir.as_deref(),
            )?;
            Ok(CommandOutcome::AlreadyEmitted(class))
        }
        Command::Events {
            pool,
            follow,
            since,
            limit,
        } => crate::cli_control::cmd_events(
            pool.as_deref(),
            follow,
            since,
            limit,
            output.json,
            output.style(),
            run_dir.as_deref(),
            host_config_dir.as_deref(),
        ),
        Command::Up {
            pool,
            foreground,
            serve,
        } => crate::cli_daemon::cmd_up(
            serve.into_service_config(pool, run_dir, host_config_dir),
            foreground,
            output.json,
        ),
        Command::Down {
            pool,
            force,
            timeout,
            by_ferraid_dir,
        } => crate::cli_control::cmd_down(
            &pool,
            force,
            timeout,
            run_dir.as_deref(),
            host_config_dir.as_deref(),
            by_ferraid_dir.as_deref(),
            output.json,
            output.style(),
        ),
        Command::Scrub {
            pool,
            verify_only,
            no_wait,
        } => match job_poll_interval {
            Some(iv) => crate::cli_control::cmd_scrub_with_interval(
                pool.as_deref(),
                verify_only,
                no_wait,
                output.json,
                output.style(),
                run_dir.as_deref(),
                host_config_dir.as_deref(),
                iv,
            ),
            None => crate::cli_control::cmd_scrub(
                pool.as_deref(),
                verify_only,
                no_wait,
                output.json,
                output.style(),
                run_dir.as_deref(),
                host_config_dir.as_deref(),
            ),
        },
        Command::Cancel { pool, job } => dispatch_job_control(
            &pool,
            job,
            JobAction::Cancel,
            output,
            run_dir.as_deref(),
            host_config_dir.as_deref(),
        ),
        Command::Pause { pool, job } => dispatch_job_control(
            &pool,
            job,
            JobAction::Pause,
            output,
            run_dir.as_deref(),
            host_config_dir.as_deref(),
        ),
        Command::Resume { pool, job } => dispatch_job_control(
            &pool,
            job,
            JobAction::Resume,
            output,
            run_dir.as_deref(),
            host_config_dir.as_deref(),
        ),
        Command::Serve { pool_guid, serve } => crate::cli_daemon::cmd_serve(
            pool_guid,
            serve.into_service_config(pool_guid.to_hex(), run_dir, host_config_dir),
        ),
        Command::Pool { action } => match action {
            PoolCommand::List {
                scan_dir,
                scan_disks,
            } => crate::cli_control::cmd_pool_list(
                scan_dir.as_deref(),
                run_dir.as_deref(),
                host_config_dir.as_deref(),
                scan_disks,
                output.style(),
            ),
            PoolCommand::Create {
                pool,
                data,
                parity,
                host_only_config,
                intent_log_dir,
                region_size,
                keep_existing_data,
                force,
                confirm,
            } => {
                let config_placement = if host_only_config {
                    ConfigPlacement::Host
                } else {
                    ConfigPlacement::OnDisk
                };
                let data_init = if keep_existing_data {
                    DataInitMode::Adopt
                } else {
                    DataInitMode::Fresh
                };
                let opts = ferraid_control::admin::pool_create::CreateOptions {
                    config_placement,
                    data_init,
                    force,
                    host_config_dir,
                    intent_log_dir,
                    ..Default::default()
                };
                crate::cli_offline::cmd_pool_create(
                    &pool,
                    &data,
                    &parity,
                    region_size,
                    &opts,
                    confirm.into_confirm(output),
                )
            }
            PoolCommand::Import {
                pool_or_guid,
                device,
                scan_dir,
                trust_existing_parity,
                rename,
                force,
                confirm,
            } => crate::cli_offline::cmd_pool_import(
                &pool_or_guid,
                &device,
                scan_dir,
                trust_existing_parity,
                rename.as_deref(),
                force,
                host_config_dir.as_deref(),
                run_dir.as_deref(),
                confirm.into_confirm(output),
            ),
            PoolCommand::Rename {
                pool,
                new_name,
                device,
                scan_dir,
                confirm,
            } => crate::cli_offline::cmd_pool_rename(
                &pool,
                &new_name,
                &device,
                scan_dir,
                run_dir.as_deref(),
                host_config_dir.as_deref(),
                confirm.into_confirm(output),
            ),
            PoolCommand::Recover {
                pool,
                device,
                scan_dir,
                accept_replica,
                confirm,
            } => crate::cli_offline::cmd_pool_recover(
                &pool,
                &device,
                scan_dir,
                accept_replica,
                run_dir.as_deref(),
                host_config_dir.as_deref(),
                confirm.into_confirm(output),
            ),
        },
        Command::Disk { action } => match action {
            DiskCommand::Fail {
                pool,
                disk,
                confirm,
            } => crate::cli_control::cmd_disk_fail(
                &pool,
                &disk,
                confirm.into_confirm(output),
                run_dir.as_deref(),
                host_config_dir.as_deref(),
            ),
            DiskCommand::Replace {
                pool,
                old,
                new_dev,
                no_wait,
                force,
                confirm,
            } => match job_poll_interval {
                Some(iv) => crate::cli_control::cmd_disk_replace_with_interval(
                    &pool,
                    &old,
                    &new_dev,
                    no_wait,
                    force,
                    confirm.into_confirm(output),
                    run_dir.as_deref(),
                    host_config_dir.as_deref(),
                    iv,
                ),
                None => crate::cli_control::cmd_disk_replace(
                    &pool,
                    &old,
                    &new_dev,
                    no_wait,
                    force,
                    confirm.into_confirm(output),
                    run_dir.as_deref(),
                    host_config_dir.as_deref(),
                ),
            },
            DiskCommand::Reattach {
                pool,
                disk,
                no_wait,
                confirm,
            } => match job_poll_interval {
                Some(iv) => crate::cli_control::cmd_disk_reattach_with_interval(
                    &pool,
                    &disk,
                    no_wait,
                    confirm.into_confirm(output),
                    run_dir.as_deref(),
                    host_config_dir.as_deref(),
                    iv,
                ),
                None => crate::cli_control::cmd_disk_reattach(
                    &pool,
                    &disk,
                    no_wait,
                    confirm.into_confirm(output),
                    run_dir.as_deref(),
                    host_config_dir.as_deref(),
                ),
            },
            DiskCommand::Add {
                pool,
                data,
                parity,
                device,
                scan_dir,
                keep_existing_data,
                clear,
                precleared,
                force,
                intent_log_dir,
                confirm,
            } => {
                let data_init = if keep_existing_data {
                    DataInitMode::Adopt
                } else {
                    DataInitMode::Fresh
                };
                let clear_mode = if clear {
                    ferraid_control::admin::pool_admin::DataClearMode::Clear
                } else if precleared {
                    ferraid_control::admin::pool_admin::DataClearMode::Precleared
                } else {
                    ferraid_control::admin::pool_admin::DataClearMode::Resync
                };
                let opts = ferraid_control::admin::pool_admin::AddOptions {
                    data_init,
                    clear_mode,
                    force,
                    host_config_dir,
                    intent_log_dir,
                    run_dir: run_dir.clone(),
                };
                crate::cli_offline::cmd_disk_add(
                    &pool,
                    &data,
                    &parity,
                    &device,
                    scan_dir,
                    run_dir.as_deref(),
                    &opts,
                    confirm.into_confirm(output),
                )
            }
            DiskCommand::Remove {
                pool,
                disk,
                device,
                scan_dir,
                wipe_metadata,
                intent_log_dir,
                confirm,
            } => {
                let opts = ferraid_control::admin::pool_admin::RemoveOptions {
                    host_config_dir,
                    intent_log_dir,
                    run_dir: run_dir.clone(),
                };
                crate::cli_offline::cmd_disk_remove(
                    &pool,
                    &disk,
                    &device,
                    scan_dir,
                    wipe_metadata,
                    run_dir.as_deref(),
                    &opts,
                    confirm.into_confirm(output),
                )
            }
            DiskCommand::Wipe {
                devices,
                confirm_pool,
                force,
                confirm,
            } => crate::cli_offline::cmd_disk_wipe(
                &devices,
                &confirm_pool,
                force,
                run_dir.as_deref(),
                host_config_dir.as_deref(),
                confirm.into_confirm(output),
            ),
            DiskCommand::Rebind {
                pool,
                disk,
                dev,
                device,
                force,
                confirm,
            } => crate::cli_offline::cmd_disk_rebind(
                &pool,
                &disk,
                &dev,
                &device,
                force,
                run_dir.as_deref(),
                host_config_dir.as_deref(),
                confirm.into_confirm(output),
            ),
        },
        Command::InspectConfig {
            target,
            device,
            scan_dir,
        } => crate::inspect_config::cmd_inspect_config(
            &target,
            &device,
            scan_dir.as_deref(),
            host_config_dir.as_deref(),
            output.style(),
        ),
        Command::Systemd { action } => match action {
            SystemdCommand::Install {
                print,
                dry_run,
                yes,
                bin_path,
                root,
            } => {
                let mode = if print {
                    crate::cli_daemon::SystemdInstallMode::Print
                } else if dry_run {
                    crate::cli_daemon::SystemdInstallMode::DryRun
                } else {
                    crate::cli_daemon::SystemdInstallMode::Install { yes }
                };
                crate::cli_daemon::cmd_systemd_install(
                    &root,
                    bin_path.as_deref(),
                    mode,
                    output.json,
                )
            }
        },
        Command::Completions { shell } => {
            let mut stdout = io::stdout().lock();
            write_completions(shell, &mut stdout);
            stdout.flush()?;
            Ok(CommandOutcome::AlreadyEmitted(ExitClass::Ok))
        }
        Command::Internal { action } => match action {
            InternalCommand::UdevLink { devname } => {
                pool_service::cmd_udev_link(&devname, run_dir.as_deref())?;
                Ok(CommandOutcome::AlreadyEmitted(ExitClass::Ok))
            }
        },
    }
}

// ---- Shared printing helpers -----------------------------------------------

/// Generate static shell completions for `ferraid` into `out`.
pub fn write_completions(shell: clap_complete::Shell, out: &mut impl Write) {
    let mut cmd = Cli::command();
    clap_complete::generate(shell, &mut cmd, "ferraid", out);
}

pub(crate) fn guid_short(short: ShortHex, style: RenderStyle) -> String {
    if style.unicode {
        format!("{short}…")
    } else {
        format!("{short}...")
    }
}

pub(crate) fn role_str(r: MemberRole) -> &'static str {
    match r {
        MemberRole::Data => "data",
        MemberRole::Parity => "parity",
    }
}

pub(crate) fn state_str(s: MemberState) -> &'static str {
    match s {
        MemberState::Ok => "ok",
        MemberState::Failed => "failed",
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ferraid_proto::rpc::PlanImpact;
    use std::io::Cursor;

    #[test]
    fn parse_pool_create_defaults_to_on_disk_and_supports_locked_flags() {
        let cli = Cli::try_parse_from([
            "ferraid",
            "pool",
            "create",
            "tank",
            "--data",
            "/dev/sda",
            "--parity",
            "/dev/sdb",
            "--host-config-dir",
            "/mnt/usb",
            "--keep-existing-data",
            "--intent-log-dir",
            "/mnt/nvme/intents",
            "--dry-run",
            "--yes",
        ])
        .unwrap();
        assert_eq!(cli.host_config_dir, Some(PathBuf::from("/mnt/usb")));
        match cli.command {
            Command::Pool {
                action:
                    PoolCommand::Create {
                        pool,
                        host_only_config,
                        keep_existing_data,
                        force,
                        intent_log_dir,
                        confirm: ConfirmArgs { dry_run, yes },
                        ..
                    },
            } => {
                assert_eq!(pool, "tank");
                assert!(!host_only_config);
                assert!(keep_existing_data && !force && dry_run && yes);
                assert_eq!(intent_log_dir, Some(PathBuf::from("/mnt/nvme/intents")));
            }
            other => panic!("unexpected: {other:?}"),
        }

        // `--keep-existing-data` and `--force` conflict directly in clap (`S8`).
        assert!(
            Cli::try_parse_from([
                "ferraid",
                "pool",
                "create",
                "tank",
                "--data",
                "/dev/sda",
                "--parity",
                "/dev/sdb",
                "--keep-existing-data",
                "--force",
            ])
            .is_err()
        );
        assert!(
            Cli::try_parse_from([
                "ferraid",
                "disk",
                "add",
                "tank",
                "--data",
                "/dev/sdc",
                "--keep-existing-data",
                "--force",
            ])
            .is_err()
        );

        // `--host-only-config` parses cleanly.
        let host = Cli::try_parse_from([
            "ferraid",
            "pool",
            "create",
            "extpool",
            "--host-only-config",
            "--data",
            "/dev/sda",
            "--parity",
            "/dev/sdb",
            "--intent-log-dir",
            "/var/lib/intents",
        ])
        .unwrap();
        assert!(matches!(
            host.command,
            Command::Pool {
                action: PoolCommand::Create {
                    host_only_config: true,
                    ..
                }
            }
        ));

        // `pool recover --accept-replica <target>` parses cleanly.
        let rec = Cli::try_parse_from([
            "ferraid",
            "pool",
            "recover",
            "tank",
            "--accept-replica",
            "data-0",
            "--yes",
        ])
        .unwrap();
        assert!(matches!(
            rec.command,
            Command::Pool {
                action: PoolCommand::Recover {
                    ref pool,
                    accept_replica: Some(ref target),
                    confirm: ConfirmArgs { yes: true, .. },
                    ..
                }
            } if pool == "tank" && target == "data-0"
        ));

        // Legacy & removed flags (including `--config-placement` and repeatable
        // `--host-config-dir`) are rejected cleanly.
        for bad in [
            vec![
                "ferraid",
                "pool",
                "create",
                "t",
                "--config-placement",
                "all",
                "--data",
                "/dev/sda",
                "--parity",
                "/dev/sdb",
            ],
            vec![
                "ferraid",
                "pool",
                "create",
                "t",
                "--host-config-dir",
                "/mnt/a",
                "--host-config-dir",
                "/mnt/b",
                "--data",
                "/dev/sda",
                "--parity",
                "/dev/sdb",
            ],
            vec![
                "ferraid", "pool", "create", "t", "--data", "/dev/sda", "--parity", "/dev/sdb",
                "--mode", "gpt",
            ],
            vec![
                "ferraid",
                "pool",
                "create",
                "t",
                "--data",
                "/dev/sda",
                "--parity",
                "/dev/sdb",
                "--meta-mode",
                "gpt",
            ],
            vec![
                "ferraid", "pool", "create", "t", "--data", "/dev/sda", "--parity", "/dev/sdb",
                "--adopt",
            ],
            vec![
                "ferraid",
                "pool",
                "create",
                "t",
                "--data",
                "/dev/sda",
                "--parity",
                "/dev/sdb",
                "--meta-dir",
                "/tmp/m",
            ],
            vec![
                "ferraid",
                "pool",
                "create",
                "t",
                "--data",
                "/dev/sda",
                "--parity",
                "/dev/sdb",
                "--config-mirror-on-data",
                "/mnt/d0",
            ],
        ] {
            assert!(Cli::try_parse_from(&bad).is_err(), "should reject {bad:?}");
        }
    }

    #[test]
    fn parse_top_level_verbs_and_single_pool_optionality() {
        // Read-only / safe verbs allow omitting <pool>.
        assert!(Cli::try_parse_from(["ferraid", "st", "--plain"]).is_ok());
        assert!(Cli::try_parse_from(["ferraid", "status", "--all", "--json"]).is_ok());
        // Global OutputArgs accepted before OR after subcommand (`P1-15`).
        let pre_json = Cli::try_parse_from(["ferraid", "--json", "status", "--all"]).unwrap();
        assert!(pre_json.output.json);
        assert!(Cli::try_parse_from(["ferraid", "status", "--scan-disks"]).is_ok());
        assert!(Cli::try_parse_from(["ferraid", "pool", "list", "--scan-disks"]).is_ok());
        assert!(Cli::try_parse_from(["ferraid", "pool", "list", "--all"]).is_err());

        // `status -w` / `--watch` is dropped (use `ferraid top`; `P2-K15`).
        assert!(Cli::try_parse_from(["ferraid", "st", "-w"]).is_err());
        assert!(Cli::try_parse_from(["ferraid", "status", "--watch"]).is_err());
        assert!(Cli::try_parse_from(["ferraid", "status", "--interval", "5"]).is_err());

        // Interval is in seconds (1..=60) on `top`; 0 and >60 are rejected.
        assert!(
            Cli::try_parse_from(["ferraid", "top", "--interval", "1", "--color", "never"]).is_ok()
        );
        assert!(Cli::try_parse_from(["ferraid", "top", "--interval", "60"]).is_ok());
        assert!(Cli::try_parse_from(["ferraid", "top", "--interval", "0"]).is_err());
        assert!(Cli::try_parse_from(["ferraid", "top", "--interval", "61"]).is_err());

        assert!(Cli::try_parse_from(["ferraid", "events", "-f", "--since", "10"]).is_ok());
        assert!(
            Cli::try_parse_from([
                "ferraid",
                "scrub",
                "--verify-only",
                "--no-wait",
                "--json",
                "--plain",
                "--color",
                "never"
            ])
            .is_ok()
        );

        // Lifecycle / destructive verbs REQUIRE <pool> (no auto-selection).
        assert!(Cli::try_parse_from(["ferraid", "up"]).is_err());
        assert!(Cli::try_parse_from(["ferraid", "down"]).is_err());
        assert!(Cli::try_parse_from(["ferraid", "cancel", "scrub"]).is_err());
        assert!(Cli::try_parse_from(["ferraid", "serve"]).is_err());

        // Top-level `inspect-config` parses target + options cleanly.
        let ic = Cli::try_parse_from([
            "ferraid",
            "inspect-config",
            "/dev/sda",
            "--device",
            "/dev/sdb",
            "--scan-dir",
            "/tmp/devs",
            "--host-config-dir",
            "/mnt/usb",
            "--json",
        ])
        .unwrap();
        assert_eq!(ic.host_config_dir, Some(PathBuf::from("/mnt/usb")));
        assert!(ic.output.json);
        assert!(matches!(
            ic.command,
            Command::InspectConfig {
                ref target,
                ref device,
                scan_dir: Some(_),
            } if target == "/dev/sda" && device == &[PathBuf::from("/dev/sdb")]
        ));
        assert!(Cli::try_parse_from(["ferraid", "inspect-config"]).is_err());
        assert!(Cli::try_parse_from(["ferraid", "disk", "rename", "tank", "data-0", "x"]).is_err());

        // Valid lifecycle & job control commands parse cleanly with 1:1 `up`/`serve` flags.
        let up_cli = Cli::try_parse_from([
            "ferraid",
            "up",
            "tank",
            "--foreground",
            "--json",
            "--intent-log-dir",
            "/mnt/nvme",
            "--intent-error-policy",
            "fail-writes",
            "--host-config-dir",
            "/mnt/usb",
            "--run-dir",
            "/tmp/r",
        ])
        .unwrap();
        assert_eq!(up_cli.host_config_dir, Some(PathBuf::from("/mnt/usb")));
        assert!(up_cli.output.json);
        assert!(matches!(
            up_cli.command,
            Command::Up {
                foreground: true,
                serve: ServeArgs {
                    intent_error_policy: ExternalIntentErrorPolicy::FailClosed,
                    ..
                },
                ..
            }
        ));
        let sample_guid = "11111111111111111111111111111111";
        let serve_cli = Cli::try_parse_from([
            "ferraid",
            "serve",
            sample_guid,
            "--intent-log-dir",
            "/mnt/nvme",
            "--intent-error-policy",
            "degrade-log",
            "--host-config-dir",
            "/mnt/usb",
        ])
        .unwrap();
        assert_eq!(serve_cli.host_config_dir, Some(PathBuf::from("/mnt/usb")));
        assert!(matches!(
            serve_cli.command,
            Command::Serve {
                pool_guid,
                serve: ServeArgs {
                    intent_error_policy: ExternalIntentErrorPolicy::DegradeIntent,
                    ..
                },
            } if pool_guid.to_hex() == sample_guid
        ));
        // `ferraid serve` MUST reject plain pool names and all-zero GUIDs (`P2-K6`).
        assert!(Cli::try_parse_from(["ferraid", "serve", "tank"]).is_err());
        assert!(
            Cli::try_parse_from(["ferraid", "serve", "00000000000000000000000000000000"]).is_err()
        );
        assert!(
            Cli::try_parse_from([
                "ferraid",
                "up",
                "tank",
                "--offarray-intent-policy",
                "degrade"
            ])
            .is_err()
        );
        assert!(Cli::try_parse_from(["ferraid", "up", "tank", "--accept-fs-change"]).is_err());
        assert!(Cli::try_parse_from(["ferraid", "up", "tank", "--allow-cloned-disk"]).is_err());
        assert!(
            Cli::try_parse_from(["ferraid", "serve", sample_guid, "--accept-fs-change"]).is_err()
        );
        assert!(
            Cli::try_parse_from(["ferraid", "serve", sample_guid, "--allow-cloned-disk"]).is_err()
        );
        assert!(
            Cli::try_parse_from(["ferraid", "down", "tank", "--force", "--timeout", "60"]).is_ok()
        );
        assert!(
            Cli::try_parse_from(["ferraid", "pause", "tank", "rebuild", "--json", "--plain"])
                .is_ok()
        );
        assert!(
            Cli::try_parse_from(["ferraid", "resume", "tank", "scrub", "--color", "always"])
                .is_ok()
        );
        assert!(Cli::try_parse_from(["ferraid", "cancel", "tank", "verify", "--json"]).is_ok());
    }

    #[test]
    fn parse_disk_and_internal_namespaces() {
        let imp_cli = Cli::try_parse_from([
            "ferraid",
            "pool",
            "import",
            "tank",
            "--trust-existing-parity",
            "--rename",
            "tank2",
            "--force",
            "--dry-run",
        ])
        .unwrap();
        assert!(matches!(
            imp_cli.command,
            Command::Pool {
                action: PoolCommand::Import {
                    ref pool_or_guid,
                    trust_existing_parity: true,
                    rename: Some(ref new_name),
                    force: true,
                    confirm: ConfirmArgs { dry_run: true, .. },
                    ..
                }
            } if pool_or_guid == "tank" && new_name == "tank2"
        ));
        assert!(
            Cli::try_parse_from(["ferraid", "pool", "import", "tank", "--assume-clean"]).is_err()
        );
        assert!(Cli::try_parse_from(["ferraid", "disk", "fail", "tank", "d0", "--yes"]).is_ok());
        assert!(
            Cli::try_parse_from([
                "ferraid",
                "disk",
                "replace",
                "tank",
                "d0",
                "/dev/sde",
                "--no-wait",
                "--yes"
            ])
            .is_ok()
        );
        assert!(
            Cli::try_parse_from([
                "ferraid",
                "disk",
                "add",
                "tank",
                "--data",
                "/dev/sdf",
                "--keep-existing-data",
                "--intent-log-dir",
                "/mnt/nvme",
            ])
            .is_ok()
        );
        assert!(
            Cli::try_parse_from([
                "ferraid",
                "disk",
                "add",
                "tank",
                "--data",
                "/dev/sdf",
                "--pre-zeroed",
            ])
            .is_err()
        );
        assert!(
            Cli::try_parse_from([
                "ferraid", "disk", "add", "tank", "--data", "/dev/sdf", "--zeroed"
            ])
            .is_err()
        );
        assert!(
            Cli::try_parse_from([
                "ferraid",
                "disk",
                "remove",
                "tank",
                "p1",
                "--wipe-metadata",
                "--intent-log-dir",
                "/mnt/nvme"
            ])
            .is_ok()
        );
        assert!(
            Cli::try_parse_from(["ferraid", "disk", "remove", "tank", "p1", "--wipe"]).is_err()
        );
        let wipe_default = Cli::try_parse_from([
            "ferraid",
            "disk",
            "wipe",
            "/dev/sdb",
            "--confirm-pool",
            "tank",
            "--dry-run",
        ])
        .unwrap();
        assert!(matches!(
            wipe_default.command,
            Command::Disk {
                action: DiskCommand::Wipe {
                    force: false,
                    confirm: ConfirmArgs { dry_run: true, .. },
                    ..
                }
            }
        ));
        let wipe_force = Cli::try_parse_from([
            "ferraid",
            "disk",
            "wipe",
            "/dev/sdb",
            "--confirm-pool",
            "tank",
            "--force",
            "--yes",
        ])
        .unwrap();
        assert!(matches!(
            wipe_force.command,
            Command::Disk {
                action: DiskCommand::Wipe {
                    force: true,
                    confirm: ConfirmArgs { yes: true, .. },
                    ..
                }
            }
        ));
        // Verbs that do NOT consume `--force` must reject it at parse time (`P2-K7`).
        for bad_force in [
            vec!["ferraid", "pool", "rename", "tank", "vault", "--force"],
            vec!["ferraid", "pool", "recover", "tank", "--force"],
            vec!["ferraid", "disk", "fail", "tank", "d0", "--force"],
            vec!["ferraid", "disk", "reattach", "tank", "d0", "--force"],
            vec!["ferraid", "disk", "remove", "tank", "p1", "--force"],
        ] {
            assert!(
                Cli::try_parse_from(&bad_force).is_err(),
                "verb must reject unused --force: {bad_force:?}"
            );
        }
        assert!(
            Cli::try_parse_from(["ferraid", "disk", "rebind", "tank", "d0", "/dev/sdx"]).is_ok()
        );
        assert!(Cli::try_parse_from(["ferraid", "nonraid", "verify", "media"]).is_err());
        assert!(Cli::try_parse_from(["ferraid", "internal", "udev-link", "ublkb0"]).is_ok());
        assert!(Cli::try_parse_from(["ferraid", "internal", "admin-helper"]).is_err());

        // Legacy flat commands no longer exist (clean break).
        assert!(Cli::try_parse_from(["ferraid", "create", "tank"]).is_err());
        assert!(Cli::try_parse_from(["ferraid", "start", "tank"]).is_err());
        assert!(Cli::try_parse_from(["ferraid", "stop", "tank"]).is_err());
    }

    #[test]
    fn action_plan_dry_run_confirm_flags_and_tty_prompt_gating() {
        let plan = ActionPlan {
            summary: "create pool 'tank'".into(),
            config_seqno: 0,
            target_fingerprint: "abcdef1234567890".into(),
            impacts: vec![PlanImpact::AdoptsExistingData {
                device: "/dev/sda".into(),
                fstype: Some("xfs".into()),
            }],
            required_confirmations: ConfirmFlags {
                adopt: true,
                force: false,
                confirm_pool: None,
            },
        };

        // 1. --dry-run returns DryRun(CommandOutcome) wrapped in CliJsonEnvelope
        //    (and leaves stderr empty).
        let mut err_buf = Vec::new();
        let mut input = Cursor::new(b"" as &[u8]);
        let dry_res = confirm_action_plan_with_io(
            &plan,
            &ConfirmFlags::default(),
            PlanConfirmArgs {
                dry_run: true,
                yes: false,
                json: true,
                style: RenderStyle::PLAIN,
            },
            false,
            &mut input,
            &mut err_buf,
        )
        .unwrap();
        let PlanConfirmOutcome::DryRun(dry_outcome) = dry_res else {
            panic!("expected DryRun outcome, got {dry_res:?}");
        };
        assert!(err_buf.is_empty(), "dry-run must not write to stderr");
        let mut dry_human = Vec::new();
        assert_eq!(
            crate::output::emit_outcome(&dry_outcome, false, &mut dry_human).unwrap(),
            0
        );
        let txt = String::from_utf8(dry_human).unwrap();
        assert!(txt.contains("PLAN  create pool 'tank'"));
        assert!(txt.contains("--keep-existing-data"));
        let mut dry_json = Vec::new();
        assert_eq!(
            crate::output::emit_outcome(&dry_outcome, true, &mut dry_json).unwrap(),
            0
        );
        let env: serde_json::Value = serde_json::from_slice(&dry_json).unwrap();
        assert_eq!(env["status"], "ok");
        assert_eq!(env["exit_code"], 0);
        assert_eq!(env["data"]["summary"], "create pool 'tank'");

        // 2. Missing required --keep-existing-data (and --force) fails with typed
        //    PlanError::MissingConfirmation even with --yes.
        let mut err2 = Vec::new();
        let err = confirm_action_plan_with_io(
            &plan,
            &ConfirmFlags::default(),
            PlanConfirmArgs {
                dry_run: false,
                yes: true,
                json: false,
                style: RenderStyle::PLAIN,
            },
            false,
            &mut input,
            &mut err2,
        )
        .unwrap_err();
        assert!(
            matches!(
                err.downcast_ref::<PlanError>(),
                Some(PlanError::MissingConfirmation(_))
            ),
            "expected typed PlanError::MissingConfirmation, got: {err:?}"
        );
        assert!(format!("{err:#}").contains("--keep-existing-data"));

        // 2b. Explicit `--force` satisfies populated-disk confirmation for overwrite.
        let mut err_force = Vec::new();
        assert!(matches!(
            confirm_action_plan_with_io(
                &plan,
                &ConfirmFlags {
                    force: true,
                    ..Default::default()
                },
                PlanConfirmArgs {
                    dry_run: false,
                    yes: true,
                    json: false,
                    style: RenderStyle::PLAIN,
                },
                false,
                &mut input,
                &mut err_force,
            )
            .unwrap(),
            PlanConfirmOutcome::Proceed
        ));
        assert!(err_force.is_empty());

        // 3. Non-TTY without --yes refuses cleanly with typed PlanError::MissingConfirmation.
        let adopt_ok = ConfirmFlags {
            adopt: true,
            ..Default::default()
        };
        let mut err3 = Vec::new();
        let err_ntty = confirm_action_plan_with_io(
            &plan,
            &adopt_ok,
            PlanConfirmArgs {
                dry_run: false,
                yes: false,
                json: false,
                style: RenderStyle::PLAIN,
            },
            false,
            &mut input,
            &mut err3,
        )
        .unwrap_err();
        assert!(matches!(
            err_ntty.downcast_ref::<PlanError>(),
            Some(PlanError::MissingConfirmation(_))
        ));
        assert!(format!("{err_ntty:#}").contains("--yes"));

        // 4. Interactive TTY prompts strictly to stderr (`P2-K15`); declining
        //    returns typed PlanError::MissingConfirmation("aborted").
        let mut err4 = Vec::new();
        let mut yes_in = Cursor::new(b"y\n" as &[u8]);
        assert!(matches!(
            confirm_action_plan_with_io(
                &plan,
                &adopt_ok,
                PlanConfirmArgs {
                    dry_run: false,
                    yes: false,
                    json: false,
                    style: RenderStyle::PLAIN,
                },
                true,
                &mut yes_in,
                &mut err4,
            )
            .unwrap(),
            PlanConfirmOutcome::Proceed
        ));
        let err4_s = String::from_utf8(err4).unwrap();
        assert!(err4_s.contains("Proceed? [y/N]: "), "got stderr:\n{err4_s}");

        let mut err5 = Vec::new();
        let mut no_in = Cursor::new(b"n\n" as &[u8]);
        let abort_err = confirm_action_plan_with_io(
            &plan,
            &adopt_ok,
            PlanConfirmArgs {
                dry_run: false,
                yes: false,
                json: false,
                style: RenderStyle::PLAIN,
            },
            true,
            &mut no_in,
            &mut err5,
        )
        .unwrap_err();
        assert!(matches!(
            abort_err.downcast_ref::<PlanError>(),
            Some(PlanError::MissingConfirmation(msg)) if msg == "aborted"
        ));
        let err5_s = String::from_utf8(err5).unwrap();
        assert!(err5_s.contains("aborted"), "got stderr:\n{err5_s}");

        // 5. guid_short respects RenderStyle::PLAIN (ASCII `...`) vs FANCY (`…`).
        let guid = Guid::parse("0123456789abcdef0123456789abcdef").unwrap();
        assert_eq!(
            guid_short(guid.short_hex(), RenderStyle::PLAIN),
            "0123456789ab..."
        );
        assert!(guid_short(guid.short_hex(), RenderStyle::PLAIN).is_ascii());
        assert_eq!(
            guid_short(guid.short_hex(), RenderStyle::FANCY),
            "0123456789ab…"
        );
    }

    #[test]
    fn static_completions_generate_for_bash_zsh_fish() {
        for (arg, expected_shell, needle) in [
            ("bash", clap_complete::Shell::Bash, "_ferraid()"),
            ("zsh", clap_complete::Shell::Zsh, "#compdef ferraid"),
            ("fish", clap_complete::Shell::Fish, "complete -c ferraid"),
        ] {
            let cli = Cli::try_parse_from(["ferraid", "completions", arg]).unwrap();
            assert!(matches!(
                cli.command,
                Command::Completions { shell } if shell == expected_shell
            ));
            let mut buf = Vec::new();
            write_completions(expected_shell, &mut buf);
            let script = String::from_utf8(buf).unwrap();
            assert!(
                script.contains(needle),
                "expected {needle:?} in {arg} completion script:\n{script}"
            );
            for sub in ["status", "inspect-config", "completions"] {
                assert!(
                    script.contains(sub),
                    "expected public subcommand {sub:?} in {arg} completion script"
                );
            }
        }
        assert!(Cli::try_parse_from(["ferraid", "completions"]).is_err());
        assert!(Cli::try_parse_from(["ferraid", "completions", "not-a-shell"]).is_err());
    }

    #[test]
    fn disk_discovery_after_help_hints_present_and_disk_list_absent() {
        assert!(Cli::try_parse_from(["ferraid", "disk", "list"]).is_err());

        let cmd = Cli::command();
        let pool_create = cmd
            .find_subcommand("pool")
            .unwrap()
            .find_subcommand("create")
            .unwrap()
            .clone()
            .render_help()
            .to_string();
        let disk_add = cmd
            .find_subcommand("disk")
            .unwrap()
            .find_subcommand("add")
            .unwrap()
            .clone()
            .render_help()
            .to_string();
        let disk_replace = cmd
            .find_subcommand("disk")
            .unwrap()
            .find_subcommand("replace")
            .unwrap()
            .clone()
            .render_help()
            .to_string();

        for (label, help) in [
            ("pool create", pool_create),
            ("disk add", disk_add),
            ("disk replace", disk_replace),
        ] {
            for needle in [
                "lsblk -d -o NAME,SIZE,MODEL,SERIAL,FSTYPE",
                "/dev/disk/by-id/",
                "/dev/mapper/",
                "--dry-run",
            ] {
                assert!(
                    help.contains(needle),
                    "{label} help missing {needle:?}:\n{help}"
                );
            }
        }
    }

    #[test]
    fn parse_systemd_install_flags_and_dispatch_modes() {
        let def = Cli::try_parse_from(["ferraid", "systemd", "install"]).unwrap();
        assert!(matches!(
            def.command,
            Command::Systemd {
                action: SystemdCommand::Install {
                    print: false,
                    dry_run: false,
                    yes: false,
                    bin_path: None,
                    ref root,
                },
            } if root == Path::new("/")
        ));

        let full = Cli::try_parse_from([
            "ferraid",
            "systemd",
            "install",
            "--print",
            "--bin-path",
            "/usr/local/bin/ferraid",
            "--root",
            "/tmp/stage",
            "--json",
        ])
        .unwrap();
        assert!(full.output.json);
        assert!(matches!(
            full.command,
            Command::Systemd {
                action: SystemdCommand::Install {
                    print: true,
                    dry_run: false,
                    yes: false,
                    ref bin_path,
                    ref root,
                },
            } if bin_path.as_deref() == Some(Path::new("/usr/local/bin/ferraid"))
                && root == Path::new("/tmp/stage")
        ));

        let dry = Cli::try_parse_from(["ferraid", "systemd", "install", "--dry-run"]).unwrap();
        assert!(matches!(
            dry.command,
            Command::Systemd {
                action: SystemdCommand::Install {
                    print: false,
                    dry_run: true,
                    ..
                },
            }
        ));

        let yes_short = Cli::try_parse_from(["ferraid", "systemd", "install", "-y"]).unwrap();
        assert!(matches!(
            yes_short.command,
            Command::Systemd {
                action: SystemdCommand::Install { yes: true, .. },
            }
        ));

        assert!(
            Cli::try_parse_from(["ferraid", "systemd", "install", "--print", "--dry-run"]).is_err()
        );
        assert!(Cli::try_parse_from(["ferraid", "systemd"]).is_err());

        // End-to-end dispatch for `--print` and `--root <tempdir> --yes`.
        let print_out = dispatch(full).unwrap();
        let mut json_buf = Vec::new();
        assert_eq!(
            crate::output::emit_outcome(&print_out, true, &mut json_buf).unwrap(),
            0
        );
        let env: serde_json::Value = serde_json::from_slice(&json_buf).unwrap();
        assert_eq!(env["status"], "ok");
        assert_eq!(env["data"]["files"].as_array().unwrap().len(), 3);

        let tmp = tempfile::tempdir().unwrap();
        let install_cli = Cli::try_parse_from([
            "ferraid",
            "systemd",
            "install",
            "--root",
            tmp.path().to_str().unwrap(),
            "--bin-path",
            "/opt/bin/ferraid",
            "--yes",
        ])
        .unwrap();
        let install_out = dispatch(install_cli).unwrap();
        assert_eq!(install_out.exit_code(), 0);
        assert!(
            tmp.path()
                .join("etc/systemd/system/ferraid@.service")
                .is_file()
        );
    }

    #[test]
    fn parse_disk_add_parity_clear_precleared_and_status_format_prometheus() {
        // 1. `ferraid disk add --parity <dev>` without `--data`
        let add_par = Cli::try_parse_from([
            "ferraid", "disk", "add", "tank", "--parity", "/dev/sdd", "--yes",
        ])
        .unwrap();
        match add_par.command {
            Command::Disk {
                action:
                    DiskCommand::Add {
                        pool,
                        data,
                        parity,
                        clear,
                        precleared,
                        keep_existing_data,
                        ..
                    },
            } => {
                assert_eq!(pool, "tank");
                assert!(data.is_empty());
                assert_eq!(parity, vec![PathBuf::from("/dev/sdd")]);
                assert!(!clear && !precleared && !keep_existing_data);
            }
            other => panic!("unexpected command: {other:?}"),
        }

        // 2. `ferraid disk add --data <dev> --clear` and `--precleared`
        let add_clear = Cli::try_parse_from([
            "ferraid", "disk", "add", "tank", "--data", "/dev/sde", "--clear", "--yes",
        ])
        .unwrap();
        assert!(matches!(
            add_clear.command,
            Command::Disk {
                action: DiskCommand::Add {
                    clear: true,
                    precleared: false,
                    ..
                }
            }
        ));
        let add_pre = Cli::try_parse_from([
            "ferraid",
            "disk",
            "add",
            "tank",
            "--data",
            "/dev/sde",
            "--precleared",
            "--yes",
        ])
        .unwrap();
        assert!(matches!(
            add_pre.command,
            Command::Disk {
                action: DiskCommand::Add {
                    clear: false,
                    precleared: true,
                    ..
                }
            }
        ));

        // Conflicting / missing combinations rejected by clap.
        assert!(Cli::try_parse_from(["ferraid", "disk", "add", "tank"]).is_err());
        assert!(
            Cli::try_parse_from([
                "ferraid",
                "disk",
                "add",
                "tank",
                "--data",
                "/dev/sde",
                "--clear",
                "--precleared",
            ])
            .is_err()
        );
        assert!(
            Cli::try_parse_from([
                "ferraid",
                "disk",
                "add",
                "tank",
                "--data",
                "/dev/sde",
                "--keep-existing-data",
                "--precleared",
            ])
            .is_err()
        );
        assert!(
            Cli::try_parse_from([
                "ferraid",
                "disk",
                "add",
                "tank",
                "--data",
                "/dev/sde",
                "--keep-existing-data",
                "--clear",
            ])
            .is_err()
        );

        // 3. `ferraid status --format prometheus` (sole pool, named pool, `--all`)
        //    and mutual exclusion with `--json` while keeping `--json` untouched.
        let st_prom = Cli::try_parse_from(["ferraid", "status", "--format", "prometheus"]).unwrap();
        assert!(matches!(
            st_prom.command,
            Command::Status {
                pool: None,
                all: false,
                format: Some(StatusFormat::Prometheus),
                ..
            }
        ));
        let st_all_prom =
            Cli::try_parse_from(["ferraid", "status", "--all", "--format", "prometheus"]).unwrap();
        assert!(matches!(
            st_all_prom.command,
            Command::Status {
                all: true,
                format: Some(StatusFormat::Prometheus),
                ..
            }
        ));
        let st_json = Cli::try_parse_from(["ferraid", "status", "--json"]).unwrap();
        assert!(st_json.output.json);
        assert!(matches!(
            st_json.command,
            Command::Status { format: None, .. }
        ));
        assert!(
            Cli::try_parse_from(["ferraid", "status", "--format", "prometheus", "--json"]).is_err()
        );
    }
}
