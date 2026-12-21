//! Hybrid `ferraid` command-line surface: short daily top-level verbs
//! (`status`, `top`, `events`, `up`, `down`, `scrub`, `cancel`, `pause`,
//! `resume`, `serve`) plus explicit namespaces (`pool`, `disk`) for
//! structural and destructive operations, with mutating verbs routed through
//! the stateless `PreviewPlan -> Execute` confirmation flow.

use std::io::{self, BufRead, IsTerminal, Write};
use std::path::{Path, PathBuf};

use anyhow::{Result, bail};
use clap::{Args, Parser, Subcommand, ValueEnum};
use ferraid_core::array::{ExternalIntentErrorPolicy, OpKind};
use ferraid_core::layout::{DEFAULT_GRANULE_SIZE, DEFAULT_REGION_SIZE};
use ferraid_core::meta::{ConfigPlacement, Guid, MemberRole, MemberState, PoolGuid};
use ferraid_proto::rpc::{ActionPlan, ConfirmFlags, JobAction};

use crate::render::{self, ColorMode, RenderStyle};
use ferraid_control::admin::pool_create::DataInitMode;
use ferraid_control::control::pool_service::{self, EXIT_OK, PoolServiceConfig};
use ferraid_datapath::disk::planner::check_confirmations;

// ---- Value enums -----------------------------------------------------------

/// CLI value enum for `pool create --config-placement`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum CliConfigPlacement {
    /// On-disk GPT Partition 2 `ConfigPage` replica on every member + host `config.img` (default).
    #[value(name = "all")]
    All,
    /// On-disk GPT Partition 2 `ConfigPage` replica on parity members only + host `config.img` (1 MiB tail headroom on fresh data disks).
    #[value(name = "parity")]
    Parity,
    /// Host-only `config.img` + `intent_p*.img` replicas (zero ferraid metadata partitions added on member disks).
    #[value(name = "host")]
    Host,
}

impl From<CliConfigPlacement> for ConfigPlacement {
    fn from(p: CliConfigPlacement) -> Self {
        match p {
            CliConfigPlacement::All => ConfigPlacement::All,
            CliConfigPlacement::Parity => ConfigPlacement::Parity,
            CliConfigPlacement::Host => ConfigPlacement::Host,
        }
    }
}

/// CLI value enum for `--color <auto|always|never>`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, ValueEnum)]
pub enum CliColorMode {
    #[default]
    Auto,
    Always,
    Never,
}

impl From<CliColorMode> for ColorMode {
    fn from(c: CliColorMode) -> Self {
        match c {
            CliColorMode::Auto => ColorMode::Auto,
            CliColorMode::Always => ColorMode::Always,
            CliColorMode::Never => ColorMode::Never,
        }
    }
}

/// CLI value enum for `cancel|pause|resume <pool> <scrub|verify|rebuild>`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum CliJobKind {
    Scrub,
    Verify,
    Rebuild,
}

impl From<CliJobKind> for OpKind {
    fn from(j: CliJobKind) -> Self {
        match j {
            CliJobKind::Scrub => OpKind::Scrub,
            CliJobKind::Verify => OpKind::Verify,
            CliJobKind::Rebuild => OpKind::Rebuild,
        }
    }
}

/// CLI value enum for `up|serve --intent-error-policy`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum CliIntentErrorPolicy {
    /// Latch `intent_degraded` on external intent IO errors and continue
    /// serving writes (default; crash triggers full parity resync).
    #[value(name = "degrade-log")]
    DegradeLog,
    /// Fail writes whose region is not yet durable-dirty in `intent_p*.img`
    /// while keeping the healthy parity HDD online (`FailClosed`).
    #[value(name = "fail-writes")]
    FailWrites,
}

impl From<CliIntentErrorPolicy> for ExternalIntentErrorPolicy {
    fn from(p: CliIntentErrorPolicy) -> Self {
        match p {
            CliIntentErrorPolicy::DegradeLog => ExternalIntentErrorPolicy::DegradeIntent,
            CliIntentErrorPolicy::FailWrites => ExternalIntentErrorPolicy::FailClosed,
        }
    }
}

// ---- Shared clap argument groups -----------------------------------------

/// Common output-formatting options (`--json`, `--plain`, `--color`).
#[derive(Args, Debug, Clone, Copy, Default)]
pub struct OutputArgs {
    /// Emit machine-readable JSON output.
    #[arg(long)]
    pub json: bool,
    /// Plain ASCII output with zero ANSI escape sequences or Unicode glyphs.
    #[arg(long)]
    pub plain: bool,
    /// ANSI color mode (`auto`, `always`, `never`).
    #[arg(long, value_enum, default_value_t = CliColorMode::Auto)]
    pub color: CliColorMode,
}

impl OutputArgs {
    pub fn style(&self) -> RenderStyle {
        RenderStyle::resolve(self.color.into(), self.plain)
    }
}

/// Common `PreviewPlan -> Execute` confirmation options (`--dry-run`, `--yes`, `--force`).
#[derive(Args, Debug, Clone, Copy, Default)]
pub struct PlanArgs {
    /// Preview the ActionPlan without modifying disks or pool state.
    #[arg(long)]
    pub dry_run: bool,
    /// Skip interactive confirmation prompt (required for non-TTY scripts).
    #[arg(short = 'y', long)]
    pub yes: bool,
    /// Override safety confirmations (e.g. foreign signatures or unregistered wipe).
    #[arg(long)]
    pub force: bool,
}

impl PlanArgs {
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
    #[arg(long, value_enum, default_value_t = CliIntentErrorPolicy::DegradeLog)]
    pub intent_error_policy: CliIntentErrorPolicy,
}

impl ServeArgs {
    pub fn into_service_config(
        self,
        pool: String,
        run_dir: Option<PathBuf>,
        host_config_dirs: Vec<PathBuf>,
    ) -> PoolServiceConfig {
        PoolServiceConfig {
            pool,
            required_guid: None,
            run_dir,
            host_config_dirs,
            by_ferraid_dir: self.by_ferraid_dir,
            devices: self.device,
            scan_dir: self.scan_dir,
            intent_log_dir: self.intent_log_dir,
            allow_degraded: self.allow_degraded,
            read_only: self.read_only,
            external_intent_policy: self.intent_error_policy.into(),
        }
    }
}

fn parse_pool_guid_arg(s: &str) -> std::result::Result<PoolGuid, String> {
    let guid = Guid::parse(s.trim()).map_err(|e| {
        format!("`ferraid serve` requires a canonical pool GUID (32 hex chars or UUID): {e}")
    })?;
    PoolGuid::try_from(guid).map_err(|e| format!("invalid pool GUID: {e}"))
}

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

    /// Equal host config store base directory (repeatable; stores
    /// `<dir>/<pool_guid>/config.img`; defaults to $FERRAID_VAR_DIR/pools or
    /// /var/lib/ferraid/pools).
    #[arg(long = "host-config-dir", global = true)]
    pub host_config_dirs: Vec<PathBuf>,

    #[command(subcommand)]
    pub command: Command,
}

#[derive(Subcommand, Debug)]
pub enum Command {
    /// Print pool status (one-shot, `--all` overview, or `-w`/`--watch` live TUI).
    #[command(alias = "st")]
    Status {
        /// Pool name or unique >=4-char hex GUID prefix (auto-selects sole pool when omitted).
        pool: Option<String>,
        /// Stream live updates (launches interactive TUI on a TTY, or plain
        /// single-line metrics when piped / `--plain`).
        #[arg(short = 'w', long)]
        watch: bool,
        /// Show all known pools in a summary table.
        #[arg(long)]
        all: bool,
        /// Probe `/sys/block` whole block devices for foreign/unregistered pools (requires root).
        #[arg(long)]
        scan_disks: bool,
        /// Telemetry tick cadence in seconds for `--watch` (1..=60, default 1).
        #[arg(long, default_value_t = 1, value_parser = clap::value_parser!(u64).range(1..=60))]
        interval: u64,
        /// Optional device directory to scan for foreign/unregistered pools.
        #[arg(long)]
        scan_dir: Option<PathBuf>,
        #[command(flatten)]
        output: OutputArgs,
    },

    /// Interactive full-screen live dashboard (real-time IO graphs, latency, jobs, drill-down).
    Top {
        /// Pool name or unique >=4-char hex GUID prefix (auto-selects sole pool when omitted).
        pool: Option<String>,
        /// Telemetry tick cadence in seconds (1..=60, default 1).
        #[arg(long, default_value_t = 1, value_parser = clap::value_parser!(u64).range(1..=60))]
        interval: u64,
        #[command(flatten)]
        output: OutputArgs,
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
        #[command(flatten)]
        output: OutputArgs,
    },

    /// Bring a local pool online (via `ferraid@<guid>.service` or `--foreground`).
    Up {
        /// Pool name or unique >=4-char hex GUID prefix (required).
        pool: String,
        /// Run `PoolService` in-process without systemd (dev, containers, tests).
        #[arg(long)]
        foreground: bool,
        /// Emit machine-readable JSON (non-foreground mode).
        #[arg(long)]
        json: bool,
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
        #[command(flatten)]
        output: OutputArgs,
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
        #[command(flatten)]
        output: OutputArgs,
    },

    /// Cooperatively cancel a running background job (`scrub`, `verify`, or `rebuild`).
    Cancel {
        /// Pool name or unique >=4-char hex GUID prefix (required).
        pool: String,
        /// Background job to cancel.
        #[arg(value_enum)]
        job: CliJobKind,
        #[command(flatten)]
        output: OutputArgs,
    },

    /// Cooperatively pause a running background job (`scrub`, `verify`, or `rebuild`).
    Pause {
        /// Pool name or unique >=4-char hex GUID prefix (required).
        pool: String,
        /// Background job to pause.
        #[arg(value_enum)]
        job: CliJobKind,
        #[command(flatten)]
        output: OutputArgs,
    },

    /// Resume a paused background job (`scrub`, `verify`, or `rebuild`).
    Resume {
        /// Pool name or unique >=4-char hex GUID prefix (required).
        pool: String,
        /// Background job to resume.
        #[arg(value_enum)]
        job: CliJobKind,
        #[command(flatten)]
        output: OutputArgs,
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
        #[command(flatten)]
        output: OutputArgs,
    },

    /// Internal udev helper (`udev-link`).
    #[command(hide = true)]
    Internal {
        #[command(subcommand)]
        action: InternalCommand,
    },

    /// Test ramdisk operations.
    #[command(hide = true)]
    TestRamdisk {
        #[command(subcommand)]
        action: TestRamdiskAction,
    },

    /// Test single-disk pass-through operations.
    #[command(hide = true)]
    TestPassthrough {
        #[command(subcommand)]
        action: TestPassthroughAction,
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
        #[command(flatten)]
        output: OutputArgs,
    },

    /// Initialize a new pool (defaults to `--config-placement all`).
    Create {
        /// Pool name (`[A-Za-z0-9][A-Za-z0-9._-]{0,62}`).
        pool: String,
        /// Data disk device path (repeatable; order defines data-0, data-1, ...).
        #[arg(long, required = true)]
        data: Vec<PathBuf>,
        /// Parity disk device path (repeatable; order defines parity-0, parity-1, ...).
        #[arg(long, required = true)]
        parity: Vec<PathBuf>,
        /// Config replica placement policy (`all`, `parity`, or `host`; default: `all`).
        #[arg(long, value_enum, default_value_t = CliConfigPlacement::All)]
        config_placement: CliConfigPlacement,
        /// Directory for external write-intent logs (`intent_p*.img`).
        #[arg(long)]
        intent_log_dir: Option<PathBuf>,
        /// Stripe-lock / background-step granule size in bytes.
        #[arg(long, default_value_t = DEFAULT_GRANULE_SIZE)]
        granule_size: u64,
        /// Write-intent dirty-region size in bytes.
        #[arg(long, default_value_t = DEFAULT_REGION_SIZE)]
        region_size: u64,
        /// Keep existing data on pre-populated data disks.
        #[arg(long)]
        keep_existing_data: bool,
        #[command(flatten)]
        plan: PlanArgs,
        #[command(flatten)]
        output: OutputArgs,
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
        #[command(flatten)]
        plan: PlanArgs,
        #[command(flatten)]
        output: OutputArgs,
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
        plan: PlanArgs,
        #[command(flatten)]
        output: OutputArgs,
    },

    /// Offline 2PC `ConfigMirror` fork / roll-forward repair helper.
    Recover {
        /// Pool name or unique GUID prefix.
        pool: String,
        /// Explicit member device paths (repeatable).
        #[arg(long)]
        device: Vec<PathBuf>,
        /// Directory to scan for member devices.
        #[arg(long)]
        scan_dir: Option<PathBuf>,
        #[command(flatten)]
        plan: PlanArgs,
        #[command(flatten)]
        output: OutputArgs,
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
        plan: PlanArgs,
        #[command(flatten)]
        output: OutputArgs,
    },

    /// Replace a failed member disk with a new device and start checkpointed rebuild.
    Replace {
        pool: String,
        /// Failed member name or GUID prefix.
        old: String,
        /// Path to the replacement block device / image.
        new_dev: PathBuf,
        /// Return immediately after starting the rebuild.
        #[arg(long)]
        no_wait: bool,
        #[command(flatten)]
        plan: PlanArgs,
        #[command(flatten)]
        output: OutputArgs,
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
        plan: PlanArgs,
        #[command(flatten)]
        output: OutputArgs,
    },

    /// Offline: grow a stopped pool by adding one or more data disks.
    Add {
        pool: String,
        /// New data disk device path (repeatable).
        #[arg(long, required = true)]
        data: Vec<PathBuf>,
        /// Existing member device paths (repeatable; skips scanning).
        #[arg(long)]
        device: Vec<PathBuf>,
        /// Directory to scan for existing member devices.
        #[arg(long)]
        scan_dir: Option<PathBuf>,
        /// Keep existing data on pre-populated new data disks.
        #[arg(long)]
        keep_existing_data: bool,
        /// Override directory for external write-intent logs.
        #[arg(long)]
        intent_log_dir: Option<PathBuf>,
        #[command(flatten)]
        plan: PlanArgs,
        #[command(flatten)]
        output: OutputArgs,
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
        plan: PlanArgs,
        #[command(flatten)]
        output: OutputArgs,
    },

    /// Offline: safely erase ferraid metadata from stopped member device(s).
    Wipe {
        /// Target device path(s) to wipe.
        #[arg(required = true)]
        devices: Vec<PathBuf>,
        /// Owning pool name or GUID prefix (safety confirmation).
        #[arg(long, required = true)]
        confirm_pool: String,
        #[command(flatten)]
        plan: PlanArgs,
        #[command(flatten)]
        output: OutputArgs,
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
        #[command(flatten)]
        plan: PlanArgs,
        #[command(flatten)]
        output: OutputArgs,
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

#[derive(Subcommand, Debug)]
pub enum TestRamdiskAction {
    /// Create a ramdisk and block until stdin is closed.
    Create {
        #[arg(long, default_value_t = 32)]
        size_mb: u64,
    },
}

#[derive(Subcommand, Debug)]
pub enum TestPassthroughAction {
    /// Create a pass-through device and block until stdin is closed.
    Create {
        #[arg(long)]
        file: PathBuf,
        #[arg(long, default_value_t = 64)]
        size_mb: u64,
        #[arg(long, default_value_t = false)]
        buffered: bool,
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

/// Evaluate [`ActionPlan`] confirmation rules:
/// - `--dry-run`: render the plan (human or JSON) and return `Ok(false)`.
/// - Validate all required [`ConfirmFlags`] (`--keep-existing-data`/`--force`/`--confirm-pool`).
/// - `--yes`: return `Ok(true)` immediately.
/// - Interactive TTY: render plan + prompt `Proceed? [y/N]: `.
/// - Non-TTY without `--yes`: refuse cleanly with exit `1`.
pub fn confirm_action_plan(
    plan: &ActionPlan,
    provided: &ConfirmFlags,
    args: PlanConfirmArgs,
) -> Result<bool> {
    let stdin_is_tty = io::stdin().is_terminal();
    let mut stdin = io::stdin().lock();
    let mut stdout = io::stdout().lock();
    confirm_action_plan_with_io(plan, provided, args, stdin_is_tty, &mut stdin, &mut stdout)
}

pub fn confirm_action_plan_with_io<R: BufRead, W: Write>(
    plan: &ActionPlan,
    provided: &ConfirmFlags,
    args: PlanConfirmArgs,
    stdin_is_tty: bool,
    reader: &mut R,
    writer: &mut W,
) -> Result<bool> {
    if args.dry_run {
        if args.json {
            crate::cli_control::write_json(writer, plan)?;
        } else {
            write!(writer, "{}", render::format_action_plan(plan, args.style))?;
        }
        return Ok(false);
    }

    if let Err(msg) = check_confirmations(&plan.required_confirmations, provided) {
        if !args.json {
            write!(writer, "{}", render::format_action_plan(plan, args.style))?;
        }
        bail!("{msg}");
    }

    if args.yes {
        return Ok(true);
    }

    if !stdin_is_tty {
        if !args.json {
            write!(writer, "{}", render::format_action_plan(plan, args.style))?;
        }
        bail!(
            "confirmation required: re-run with `--yes` for non-interactive execution \
             (or `--dry-run` to preview the plan)"
        );
    }

    write!(writer, "{}", render::format_action_plan(plan, args.style))?;
    write!(writer, "Proceed? [y/N]: ")?;
    writer.flush()?;
    let mut answer = String::new();
    reader.read_line(&mut answer)?;
    let trimmed = answer.trim();
    if trimmed.eq_ignore_ascii_case("y") || trimmed.eq_ignore_ascii_case("yes") {
        Ok(true)
    } else {
        writeln!(writer, "aborted")?;
        Ok(false)
    }
}

// ---- Dispatch --------------------------------------------------------------

fn dispatch_job_control(
    pool: &str,
    job: CliJobKind,
    action: JobAction,
    output: OutputArgs,
    run_dir: Option<&Path>,
    host_config_dirs: &[PathBuf],
) -> Result<u8> {
    crate::cli_control::cmd_job_control(
        pool,
        job.into(),
        action,
        output.json,
        output.style(),
        run_dir,
        host_config_dirs,
    )
}

/// Route a parsed `ferraid` command line and return the exact process exit code
/// (`0`, `1`, `2`, or `3`).
pub fn dispatch(cli: Cli) -> Result<u8> {
    let run_dir = cli.run_dir;
    let host_config_dirs = cli.host_config_dirs;

    match cli.command {
        Command::Status {
            pool,
            watch,
            all,
            scan_disks,
            interval,
            scan_dir,
            output,
        } => crate::cli_control::cmd_status(
            pool.as_deref(),
            watch,
            all,
            scan_disks,
            output.plain,
            output.color.into(),
            output.json,
            interval.saturating_mul(1_000),
            scan_dir.as_deref(),
            run_dir.as_deref(),
            &host_config_dirs,
        ),
        Command::Top {
            pool,
            interval,
            output,
        } => crate::cli_control::cmd_top(
            pool.as_deref(),
            interval.saturating_mul(1_000),
            output.plain,
            output.color.into(),
            output.json,
            run_dir.as_deref(),
            &host_config_dirs,
        ),
        Command::Events {
            pool,
            follow,
            since,
            limit,
            output,
        } => crate::cli_control::cmd_events(
            pool.as_deref(),
            follow,
            since,
            limit,
            output.json,
            output.style(),
            run_dir.as_deref(),
            &host_config_dirs,
        ),
        Command::Up {
            pool,
            foreground,
            json,
            serve,
        } => {
            crate::cli_daemon::cmd_up(
                serve.into_service_config(pool, run_dir, host_config_dirs),
                foreground,
                json,
            )?;
            Ok(EXIT_OK)
        }
        Command::Down {
            pool,
            force,
            timeout,
            by_ferraid_dir,
            output,
        } => crate::cli_control::cmd_down(
            &pool,
            force,
            timeout,
            run_dir.as_deref(),
            &host_config_dirs,
            by_ferraid_dir.as_deref(),
            output.json,
            output.style(),
        ),
        Command::Scrub {
            pool,
            verify_only,
            no_wait,
            output,
        } => crate::cli_control::cmd_scrub(
            pool.as_deref(),
            verify_only,
            no_wait,
            output.json,
            output.style(),
            run_dir.as_deref(),
            &host_config_dirs,
        ),
        Command::Cancel { pool, job, output } => dispatch_job_control(
            &pool,
            job,
            JobAction::Cancel,
            output,
            run_dir.as_deref(),
            &host_config_dirs,
        ),
        Command::Pause { pool, job, output } => dispatch_job_control(
            &pool,
            job,
            JobAction::Pause,
            output,
            run_dir.as_deref(),
            &host_config_dirs,
        ),
        Command::Resume { pool, job, output } => dispatch_job_control(
            &pool,
            job,
            JobAction::Resume,
            output,
            run_dir.as_deref(),
            &host_config_dirs,
        ),
        Command::Serve { pool_guid, serve } => {
            crate::cli_daemon::cmd_serve(
                pool_guid,
                serve.into_service_config(pool_guid.to_hex(), run_dir, host_config_dirs),
            )?;
            Ok(EXIT_OK)
        }
        Command::Pool { action } => match action {
            PoolCommand::List {
                scan_dir,
                scan_disks,
                output,
            } => crate::cli_control::cmd_pool_list(
                scan_dir.as_deref(),
                run_dir.as_deref(),
                &host_config_dirs,
                scan_disks,
                output.json,
                output.style(),
            ),
            PoolCommand::Create {
                pool,
                data,
                parity,
                config_placement,
                intent_log_dir,
                granule_size,
                region_size,
                keep_existing_data,
                plan,
                output,
            } => {
                let data_init = if keep_existing_data {
                    DataInitMode::Adopt
                } else {
                    DataInitMode::Fresh
                };
                let opts = ferraid_control::admin::pool_create::CreateOptions {
                    config_placement: config_placement.into(),
                    data_init,
                    force: plan.force,
                    host_config_dirs,
                    intent_log_dir,
                    ..Default::default()
                };
                crate::cli_offline::cmd_pool_create(
                    &pool,
                    &data,
                    &parity,
                    granule_size,
                    region_size,
                    &opts,
                    plan.into_confirm(output),
                )
            }
            PoolCommand::Import {
                pool_or_guid,
                device,
                scan_dir,
                trust_existing_parity,
                plan,
                output,
            } => crate::cli_offline::cmd_pool_import(
                &pool_or_guid,
                &device,
                scan_dir,
                trust_existing_parity,
                &host_config_dirs,
                run_dir.as_deref(),
                plan.into_confirm(output),
            ),
            PoolCommand::Rename {
                pool,
                new_name,
                device,
                scan_dir,
                plan,
                output,
            } => crate::cli_offline::cmd_pool_rename(
                &pool,
                &new_name,
                &device,
                scan_dir,
                run_dir.as_deref(),
                &host_config_dirs,
                plan.into_confirm(output),
            ),
            PoolCommand::Recover {
                pool,
                device,
                scan_dir,
                plan,
                output,
            } => crate::cli_offline::cmd_pool_recover(
                &pool,
                &device,
                scan_dir,
                run_dir.as_deref(),
                &host_config_dirs,
                plan.into_confirm(output),
            ),
        },
        Command::Disk { action } => match action {
            DiskCommand::Fail {
                pool,
                disk,
                plan,
                output,
            } => crate::cli_control::cmd_disk_fail(
                &pool,
                &disk,
                plan.into_confirm(output),
                run_dir.as_deref(),
                &host_config_dirs,
            ),
            DiskCommand::Replace {
                pool,
                old,
                new_dev,
                no_wait,
                plan,
                output,
            } => crate::cli_control::cmd_disk_replace(
                &pool,
                &old,
                &new_dev,
                no_wait,
                plan.force,
                plan.into_confirm(output),
                run_dir.as_deref(),
                &host_config_dirs,
            ),
            DiskCommand::Reattach {
                pool,
                disk,
                no_wait,
                plan,
                output,
            } => crate::cli_control::cmd_disk_reattach(
                &pool,
                &disk,
                no_wait,
                plan.into_confirm(output),
                run_dir.as_deref(),
                &host_config_dirs,
            ),
            DiskCommand::Add {
                pool,
                data,
                device,
                scan_dir,
                keep_existing_data,
                intent_log_dir,
                plan,
                output,
            } => {
                let data_init = if keep_existing_data {
                    DataInitMode::Adopt
                } else {
                    DataInitMode::Fresh
                };
                let opts = ferraid_control::admin::pool_admin::AddOptions {
                    data_init,
                    force: plan.force,
                    host_config_dirs,
                    intent_log_dir,
                    run_dir: run_dir.clone(),
                };
                crate::cli_offline::cmd_disk_add(
                    &pool,
                    &data,
                    &device,
                    scan_dir,
                    run_dir.as_deref(),
                    &opts,
                    plan.into_confirm(output),
                )
            }
            DiskCommand::Remove {
                pool,
                disk,
                device,
                scan_dir,
                wipe_metadata,
                intent_log_dir,
                plan,
                output,
            } => {
                let opts = ferraid_control::admin::pool_admin::RemoveOptions {
                    host_config_dirs,
                    intent_log_dir,
                    run_dir: run_dir.clone(),
                };
                crate::cli_offline::cmd_disk_remove(
                    &pool,
                    &disk,
                    &device,
                    scan_dir,
                    wipe_metadata,
                    plan.force,
                    run_dir.as_deref(),
                    &opts,
                    plan.into_confirm(output),
                )
            }
            DiskCommand::Wipe {
                devices,
                confirm_pool,
                plan,
                output,
            } => crate::cli_offline::cmd_disk_wipe(
                &devices,
                &confirm_pool,
                plan.force,
                run_dir.as_deref(),
                &host_config_dirs,
                plan.into_confirm(output),
            ),
            DiskCommand::Rebind {
                pool,
                disk,
                dev,
                device,
                plan,
                output,
            } => crate::cli_offline::cmd_disk_rebind(
                &pool,
                &disk,
                &dev,
                &device,
                plan.force,
                run_dir.as_deref(),
                &host_config_dirs,
                plan.into_confirm(output),
            ),
        },
        Command::InspectConfig {
            target,
            device,
            scan_dir,
            output,
        } => crate::inspect_config::cmd_inspect_config(
            &target,
            &device,
            scan_dir.as_deref(),
            &host_config_dirs,
            output.json,
            output.style(),
        ),
        Command::Internal { action } => match action {
            InternalCommand::UdevLink { devname } => {
                pool_service::cmd_udev_link(&devname, run_dir.as_deref())?;
                Ok(EXIT_OK)
            }
        },
        Command::TestRamdisk { action } => {
            crate::cli_test::cmd_test_ramdisk(action)?;
            Ok(EXIT_OK)
        }
        Command::TestPassthrough { action } => {
            crate::cli_test::cmd_test_passthrough(action)?;
            Ok(EXIT_OK)
        }
    }
}

// ---- Shared printing helpers -----------------------------------------------

pub(crate) fn guid_short(hex: &str) -> String {
    match hex.get(..12) {
        Some(p) => format!("{p}…"),
        None => hex.to_string(),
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
    fn parse_pool_create_defaults_to_gpt_and_supports_locked_flags() {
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
            "--host-config-dir",
            "/mnt/nas",
            "--keep-existing-data",
            "--intent-log-dir",
            "/mnt/nvme/intents",
            "--dry-run",
            "--yes",
        ])
        .unwrap();
        assert_eq!(
            cli.host_config_dirs,
            vec![PathBuf::from("/mnt/usb"), PathBuf::from("/mnt/nas")]
        );
        match cli.command {
            Command::Pool {
                action:
                    PoolCommand::Create {
                        pool,
                        config_placement,
                        keep_existing_data,
                        intent_log_dir,
                        plan: PlanArgs { dry_run, yes, .. },
                        ..
                    },
            } => {
                assert_eq!(pool, "tank");
                assert_eq!(config_placement, CliConfigPlacement::All);
                assert!(keep_existing_data && dry_run && yes);
                assert_eq!(intent_log_dir, Some(PathBuf::from("/mnt/nvme/intents")));
            }
            other => panic!("unexpected: {other:?}"),
        }

        // `--config-placement parity` and `--config-placement host` parse cleanly.
        let par = Cli::try_parse_from([
            "ferraid",
            "pool",
            "create",
            "parpool",
            "--config-placement",
            "parity",
            "--data",
            "/dev/sda",
            "--parity",
            "/dev/sdb",
        ])
        .unwrap();
        assert!(matches!(
            par.command,
            Command::Pool {
                action: PoolCommand::Create {
                    config_placement: CliConfigPlacement::Parity,
                    ..
                }
            }
        ));

        let host = Cli::try_parse_from([
            "ferraid",
            "pool",
            "create",
            "extpool",
            "--config-placement",
            "host",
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
                    config_placement: CliConfigPlacement::Host,
                    ..
                }
            }
        ));

        // Legacy flags are rejected cleanly.
        for bad in [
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
        assert!(Cli::try_parse_from(["ferraid", "st", "-w", "--plain"]).is_ok());
        assert!(Cli::try_parse_from(["ferraid", "status", "--all", "--json"]).is_ok());
        assert!(Cli::try_parse_from(["ferraid", "status", "--scan-disks"]).is_ok());
        assert!(Cli::try_parse_from(["ferraid", "pool", "list", "--scan-disks"]).is_ok());
        assert!(Cli::try_parse_from(["ferraid", "pool", "list", "--all"]).is_err());

        // Interval is in seconds (1..=60); 0 and >60 are rejected.
        assert!(
            Cli::try_parse_from(["ferraid", "top", "--interval", "1", "--color", "never"]).is_ok()
        );
        assert!(Cli::try_parse_from(["ferraid", "top", "--interval", "60"]).is_ok());
        assert!(Cli::try_parse_from(["ferraid", "top", "--interval", "0"]).is_err());
        assert!(Cli::try_parse_from(["ferraid", "top", "--interval", "61"]).is_err());
        assert!(Cli::try_parse_from(["ferraid", "status", "-w", "--interval", "0"]).is_err());
        assert!(Cli::try_parse_from(["ferraid", "status", "-w", "--interval", "5"]).is_ok());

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
        assert_eq!(ic.host_config_dirs, vec![PathBuf::from("/mnt/usb")]);
        assert!(matches!(
            ic.command,
            Command::InspectConfig {
                ref target,
                ref device,
                scan_dir: Some(_),
                output: OutputArgs { json: true, .. },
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
            "--host-config-dir",
            "/mnt/nas",
            "--run-dir",
            "/tmp/r",
        ])
        .unwrap();
        assert_eq!(
            up_cli.host_config_dirs,
            vec![PathBuf::from("/mnt/usb"), PathBuf::from("/mnt/nas")]
        );
        assert!(matches!(
            up_cli.command,
            Command::Up {
                json: true,
                serve: ServeArgs {
                    intent_error_policy: CliIntentErrorPolicy::FailWrites,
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
        assert_eq!(serve_cli.host_config_dirs, vec![PathBuf::from("/mnt/usb")]);
        assert!(matches!(
            serve_cli.command,
            Command::Serve {
                pool_guid,
                serve: ServeArgs {
                    intent_error_policy: CliIntentErrorPolicy::DegradeLog,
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
        assert!(
            Cli::try_parse_from([
                "ferraid",
                "pool",
                "import",
                "tank",
                "--trust-existing-parity",
                "--dry-run"
            ])
            .is_ok()
        );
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
                    plan: PlanArgs {
                        force: false,
                        dry_run: true,
                        ..
                    },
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
                    plan: PlanArgs {
                        force: true,
                        yes: true,
                        ..
                    },
                    ..
                }
            }
        ));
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

        // 1. --dry-run renders plan and returns Ok(false) even without --keep-existing-data/--yes.
        let mut out = Vec::new();
        let mut input = Cursor::new(b"" as &[u8]);
        let go = confirm_action_plan_with_io(
            &plan,
            &ConfirmFlags::default(),
            PlanConfirmArgs {
                dry_run: true,
                yes: false,
                json: false,
                style: RenderStyle::PLAIN,
            },
            false,
            &mut input,
            &mut out,
        )
        .unwrap();
        assert!(!go);
        let txt = String::from_utf8(out).unwrap();
        assert!(txt.contains("PLAN  create pool 'tank'"));
        assert!(txt.contains("--keep-existing-data"));

        // 2. Missing required --keep-existing-data (and --force) fails even with --yes.
        let mut out2 = Vec::new();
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
            &mut out2,
        )
        .unwrap_err();
        assert!(format!("{err:#}").contains("--keep-existing-data"));

        // 2b. Explicit `--force` satisfies populated-disk confirmation for overwrite.
        let mut out_force = Vec::new();
        assert!(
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
                &mut out_force,
            )
            .unwrap()
        );

        // 3. Non-TTY without --yes refuses cleanly.
        let adopt_ok = ConfirmFlags {
            adopt: true,
            ..Default::default()
        };
        let mut out3 = Vec::new();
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
            &mut out3,
        )
        .unwrap_err();
        assert!(format!("{err_ntty:#}").contains("--yes"));

        // 4. Interactive TTY with "y" proceeds; "n" aborts cleanly.
        let mut out4 = Vec::new();
        let mut yes_in = Cursor::new(b"y\n" as &[u8]);
        assert!(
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
                &mut out4,
            )
            .unwrap()
        );

        let mut out5 = Vec::new();
        let mut no_in = Cursor::new(b"n\n" as &[u8]);
        assert!(
            !confirm_action_plan_with_io(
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
                &mut out5,
            )
            .unwrap()
        );
    }
}
