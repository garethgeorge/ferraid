//! Hybrid `ferraid` command-line surface: short daily top-level verbs
//! (`status`, `top`, `events`, `up`, `down`, `scrub`, `cancel`, `pause`,
//! `resume`, `serve`) plus explicit namespaces (`pool`, `disk`, `nonraid`) for
//! structural and destructive operations, with mutating verbs routed through
//! the stateless `PreviewPlan -> Execute` confirmation flow.

use std::io::{self, BufRead, Write};
use std::path::PathBuf;

use anyhow::{Result, bail, ensure};
use clap::{Parser, Subcommand, ValueEnum};
use ferraid_core::array::{ExternalIntentErrorPolicy, OpKind};
use ferraid_core::layout::{DEFAULT_GRANULE_SIZE, DEFAULT_REGION_SIZE};
use ferraid_core::meta::{MemberRole, MemberState, MetadataMode};
use ferraid_proto::rpc::{ActionPlan, ConfirmFlags, JobAction, NonraidImportSpec};

use crate::render::{self, ColorMode, RenderStyle};
use ferraid_engine::control::pool_service::{self, EXIT_OK};
use ferraid_engine::storage::planner::check_confirmations;
use ferraid_engine::storage::pool_create::DataInitMode;

// ---- Value enums -----------------------------------------------------------

/// CLI value enum for `pool create --mode`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum CliMetadataMode {
    /// Symmetric 2-partition GPT on every member disk (default).
    #[value(name = "gpt")]
    Gpt,
    /// Zero-touch on all disks: config.json + intent_p*.img on host storage.
    #[value(name = "external")]
    External,
}

impl From<CliMetadataMode> for MetadataMode {
    fn from(m: CliMetadataMode) -> Self {
        match m {
            CliMetadataMode::Gpt => MetadataMode::Gpt,
            CliMetadataMode::External => MetadataMode::External,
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

    /// Override host config store base directory (default:
    /// $FERRAID_VAR_DIR/pools or /var/lib/ferraid/pools).
    #[arg(long, global = true)]
    pub host_config_dir: Option<PathBuf>,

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
        /// Probe `/dev/disk/by-id` block devices for foreign/unregistered pools (requires root).
        #[arg(long)]
        scan_disks: bool,
        /// Plain ASCII output with zero ANSI escape sequences or Unicode glyphs.
        #[arg(long)]
        plain: bool,
        /// ANSI color mode (`auto`, `always`, `never`).
        #[arg(long, value_enum, default_value_t = CliColorMode::Auto)]
        color: CliColorMode,
        /// Emit machine-readable JSON (honoring uniform exit codes 0/1/2/3).
        #[arg(long)]
        json: bool,
        /// Telemetry tick cadence in seconds for `--watch` (1..=60, default 1).
        #[arg(long, default_value_t = 1, value_parser = clap::value_parser!(u64).range(1..=60))]
        interval: u64,
        /// Optional device directory to scan for foreign/unregistered pools.
        #[arg(long)]
        scan_dir: Option<PathBuf>,
    },

    /// Interactive full-screen live dashboard (real-time IO graphs, latency, jobs, drill-down).
    Top {
        /// Pool name or unique >=4-char hex GUID prefix (auto-selects sole pool when omitted).
        pool: Option<String>,
        /// Telemetry tick cadence in seconds (1..=60, default 1).
        #[arg(long, default_value_t = 1, value_parser = clap::value_parser!(u64).range(1..=60))]
        interval: u64,
        /// Force plain single-line metrics stream instead of full-screen TUI.
        #[arg(long)]
        plain: bool,
        /// ANSI color mode (`auto`, `always`, `never`).
        #[arg(long, value_enum, default_value_t = CliColorMode::Auto)]
        color: CliColorMode,
        /// Stream raw NDJSON `StreamFrame` lines.
        #[arg(long)]
        json: bool,
    },

    /// Display or tail a live pool's bounded event ring.
    Events {
        /// Pool name or unique >=4-char hex GUID prefix (auto-selects sole pool when omitted).
        pool: Option<String>,
        /// Follow live `StreamFrame::Event` frames.
        #[arg(short = 'f', long)]
        follow: bool,
        /// Only show events with `seq > SINCE`.
        #[arg(long)]
        since: Option<u64>,
        /// Maximum number of historical events to display.
        #[arg(long)]
        limit: Option<usize>,
        /// Emit JSON output.
        #[arg(long)]
        json: bool,
        /// Plain ASCII formatting without ANSI escapes.
        #[arg(long)]
        plain: bool,
        /// ANSI color mode.
        #[arg(long, value_enum, default_value_t = CliColorMode::Auto)]
        color: CliColorMode,
    },

    /// Bring a local pool online (via `ferraid@<guid>.service` or `--foreground`).
    Up {
        /// Pool name or unique >=4-char hex GUID prefix (required).
        pool: String,
        /// Bring the array online even if data or parity disks are missing/failed.
        #[arg(long)]
        allow_degraded: bool,
        /// Serve the pool strictly read-only (zero metadata/intent writes).
        #[arg(long)]
        read_only: bool,
        /// Run `PoolService` in-process without systemd (dev, containers, tests).
        #[arg(long)]
        foreground: bool,
        /// Emit machine-readable JSON (non-foreground mode).
        #[arg(long)]
        json: bool,
        /// Explicit member device paths (repeatable; skips scanning).
        #[arg(long)]
        device: Vec<PathBuf>,
        /// Directory to scan for member devices (default: /dev/disk/by-id).
        #[arg(long)]
        scan_dir: Option<PathBuf>,
        /// Override directory for external write-intent logs (`intent_p*.img` / `clean_state.json`).
        #[arg(long)]
        intent_log_dir: Option<PathBuf>,
        /// Override base directory for `/dev/disk/by-ferraid/<pool>/<member>` symlinks.
        #[arg(long)]
        by_ferraid_dir: Option<PathBuf>,
        /// Permit binding a zero-touch member device larger than recorded.
        #[arg(long)]
        allow_grown_disk: bool,
        /// Permit Tier 2b binding when a uniquely matched disk's FS signature changed.
        #[arg(long)]
        accept_fs_change: bool,
        /// Permit Tier 4 binding of a suspected cloned disk.
        #[arg(long)]
        allow_cloned_disk: bool,
        /// Omit write-intent bitmaps and track clean shutdown via `clean_state.json`.
        #[arg(long)]
        no_intent_bitmap: bool,
        /// Secondary atomic config backup/mirror path (repeatable; file `.json` or directory).
        #[arg(long = "config-backup")]
        config_backup: Vec<PathBuf>,
        /// Write-path error policy when an external `intent_p*.img` hits EIO/ENOSPC.
        #[arg(long, value_enum, default_value_t = CliIntentErrorPolicy::DegradeLog)]
        intent_error_policy: CliIntentErrorPolicy,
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
        /// Emit JSON output.
        #[arg(long)]
        json: bool,
        /// Plain ASCII output.
        #[arg(long)]
        plain: bool,
        /// ANSI color mode.
        #[arg(long, value_enum, default_value_t = CliColorMode::Auto)]
        color: CliColorMode,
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
        /// Emit JSON output.
        #[arg(long)]
        json: bool,
        /// Plain ASCII output.
        #[arg(long)]
        plain: bool,
        /// ANSI color mode.
        #[arg(long, value_enum, default_value_t = CliColorMode::Auto)]
        color: CliColorMode,
    },

    /// Cooperatively cancel a running background job (`scrub`, `verify`, or `rebuild`).
    Cancel {
        /// Pool name or unique >=4-char hex GUID prefix (required).
        pool: String,
        /// Background job to cancel.
        #[arg(value_enum)]
        job: CliJobKind,
        /// Emit JSON output.
        #[arg(long)]
        json: bool,
        /// Plain ASCII output.
        #[arg(long)]
        plain: bool,
        /// ANSI color mode.
        #[arg(long, value_enum, default_value_t = CliColorMode::Auto)]
        color: CliColorMode,
    },

    /// Cooperatively pause a running background job (`scrub`, `verify`, or `rebuild`).
    Pause {
        /// Pool name or unique >=4-char hex GUID prefix (required).
        pool: String,
        /// Background job to pause.
        #[arg(value_enum)]
        job: CliJobKind,
        /// Emit JSON output.
        #[arg(long)]
        json: bool,
        /// Plain ASCII output.
        #[arg(long)]
        plain: bool,
        /// ANSI color mode.
        #[arg(long, value_enum, default_value_t = CliColorMode::Auto)]
        color: CliColorMode,
    },

    /// Resume a paused background job (`scrub`, `verify`, or `rebuild`).
    Resume {
        /// Pool name or unique >=4-char hex GUID prefix (required).
        pool: String,
        /// Background job to resume.
        #[arg(value_enum)]
        job: CliJobKind,
        /// Emit JSON output.
        #[arg(long)]
        json: bool,
        /// Plain ASCII output.
        #[arg(long)]
        plain: bool,
        /// ANSI color mode.
        #[arg(long, value_enum, default_value_t = CliColorMode::Auto)]
        color: CliColorMode,
    },

    /// Systemd template unit (`ferraid@.service`) worker entrypoint.
    Serve {
        /// Pool name or canonical GUID (required).
        pool: String,
        /// Bring the array online even if data or parity disks are missing/failed.
        #[arg(long)]
        allow_degraded: bool,
        /// Serve strictly read-only.
        #[arg(long)]
        read_only: bool,
        /// Explicit member device paths (repeatable; skips scanning).
        #[arg(long)]
        device: Vec<PathBuf>,
        /// Directory to scan for member devices.
        #[arg(long)]
        scan_dir: Option<PathBuf>,
        /// Override directory for external write-intent logs (`intent_p*.img` / `clean_state.json`).
        #[arg(long)]
        intent_log_dir: Option<PathBuf>,
        /// Override base directory for `/dev/disk/by-ferraid/<pool>/<member>` symlinks.
        #[arg(long)]
        by_ferraid_dir: Option<PathBuf>,
        /// Permit binding a zero-touch member device larger than recorded.
        #[arg(long)]
        allow_grown_disk: bool,
        /// Permit Tier 2b binding when a uniquely matched disk's FS signature changed.
        #[arg(long)]
        accept_fs_change: bool,
        /// Permit Tier 4 binding of a suspected cloned disk.
        #[arg(long)]
        allow_cloned_disk: bool,
        /// Omit write-intent bitmaps and track clean shutdown via `clean_state.json`.
        #[arg(long)]
        no_intent_bitmap: bool,
        /// Secondary atomic config backup/mirror path (repeatable; file `.json` or directory).
        #[arg(long = "config-backup")]
        config_backup: Vec<PathBuf>,
        /// Write-path error policy when an external `intent_p*.img` hits EIO/ENOSPC.
        #[arg(long, value_enum, default_value_t = CliIntentErrorPolicy::DegradeLog)]
        intent_error_policy: CliIntentErrorPolicy,
    },

    /// Pool-level administration (`list`, `create`, `import`, `rename`, `recover`).
    Pool {
        #[command(subcommand)]
        action: PoolCommand,
    },

    /// Member disk administration (`fail`, `replace`, `reattach`, `add`, `remove`, `rename`, `wipe`, `rebind`).
    Disk {
        #[command(subcommand)]
        action: DiskCommand,
    },

    /// NonRAID / Unraid compatibility workflows (`import`, `verify`, `convert`).
    #[command(hide = true)]
    Nonraid {
        #[command(subcommand)]
        action: NonraidCommand,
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
        /// Probe `/dev/disk/by-id` block devices for foreign/unregistered pools (requires root).
        #[arg(long)]
        scan_disks: bool,
        /// Emit JSON output.
        #[arg(long)]
        json: bool,
        /// Plain ASCII output.
        #[arg(long)]
        plain: bool,
        /// ANSI color mode.
        #[arg(long, value_enum, default_value_t = CliColorMode::Auto)]
        color: CliColorMode,
    },

    /// Initialize a new pool (defaults to symmetric `--mode gpt`).
    Create {
        /// Pool name (`[A-Za-z0-9][A-Za-z0-9._-]{0,62}`).
        pool: String,
        /// Data disk device path (repeatable; order defines d0, d1, ...).
        #[arg(long, required = true)]
        data: Vec<PathBuf>,
        /// Parity disk device path (repeatable; order defines p0, p1, ...).
        #[arg(long, required = true)]
        parity: Vec<PathBuf>,
        /// Metadata persistence mode (`gpt` or `external`; default: `gpt`).
        #[arg(long, value_enum, default_value_t = CliMetadataMode::Gpt)]
        mode: CliMetadataMode,
        /// Directory for external write-intent logs (`intent_p*.img` / `clean_state.json`),
        /// supported in both `--mode gpt` and `--mode external`.
        #[arg(long)]
        intent_log_dir: Option<PathBuf>,
        /// Omit write-intent bitmaps and track clean shutdown via `clean_state.json`
        /// (supported in both `gpt` and `external`).
        #[arg(long)]
        no_intent_bitmap: bool,
        /// Secondary atomic config backup/mirror path (repeatable; explicit `.json` file
        /// or directory resolving to `<dir>/.ferraid-<guid>.config.json`).
        #[arg(long = "config-backup")]
        config_backup: Vec<PathBuf>,
        /// Stripe-lock / background-step granule size in bytes.
        #[arg(long, default_value_t = DEFAULT_GRANULE_SIZE)]
        granule_size: u64,
        /// Write-intent dirty-region size in bytes.
        #[arg(long, default_value_t = DEFAULT_REGION_SIZE)]
        region_size: u64,
        /// Keep existing data on pre-populated data disks.
        #[arg(long)]
        keep_existing_data: bool,
        /// Preview the ActionPlan without modifying disks.
        #[arg(long)]
        dry_run: bool,
        /// Override foreign signature refusals on target disks.
        #[arg(long)]
        force: bool,
        /// Skip interactive confirmation prompt (required for non-TTY scripts).
        #[arg(short = 'y', long)]
        yes: bool,
        /// Emit JSON output.
        #[arg(long)]
        json: bool,
        /// Plain ASCII output.
        #[arg(long)]
        plain: bool,
        /// ANSI color mode.
        #[arg(long, value_enum, default_value_t = CliColorMode::Auto)]
        color: CliColorMode,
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
        /// Secondary atomic config backup/mirror path (repeatable).
        #[arg(long = "config-backup")]
        config_backup: Vec<PathBuf>,
        /// Preview the ActionPlan without modifying disks.
        #[arg(long)]
        dry_run: bool,
        /// Skip interactive confirmation prompt.
        #[arg(short = 'y', long)]
        yes: bool,
        /// Emit JSON output.
        #[arg(long)]
        json: bool,
        /// Plain ASCII output.
        #[arg(long)]
        plain: bool,
        /// ANSI color mode.
        #[arg(long, value_enum, default_value_t = CliColorMode::Auto)]
        color: CliColorMode,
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
        #[arg(long)]
        dry_run: bool,
        #[arg(short = 'y', long)]
        yes: bool,
        #[arg(long)]
        json: bool,
        #[arg(long)]
        plain: bool,
        #[arg(long, value_enum, default_value_t = CliColorMode::Auto)]
        color: CliColorMode,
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
        #[arg(long)]
        dry_run: bool,
        #[arg(short = 'y', long)]
        yes: bool,
        #[arg(long)]
        json: bool,
        #[arg(long)]
        plain: bool,
        #[arg(long, value_enum, default_value_t = CliColorMode::Auto)]
        color: CliColorMode,
    },
}

#[derive(Subcommand, Debug)]
pub enum DiskCommand {
    /// Administratively fail a member disk on a live pool.
    Fail {
        pool: String,
        /// Member name or GUID prefix.
        disk: String,
        #[arg(long)]
        dry_run: bool,
        #[arg(short = 'y', long)]
        yes: bool,
        #[arg(long)]
        json: bool,
        #[arg(long)]
        plain: bool,
        #[arg(long, value_enum, default_value_t = CliColorMode::Auto)]
        color: CliColorMode,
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
        #[arg(long)]
        dry_run: bool,
        #[arg(long)]
        force: bool,
        #[arg(short = 'y', long)]
        yes: bool,
        #[arg(long)]
        json: bool,
        #[arg(long)]
        plain: bool,
        #[arg(long, value_enum, default_value_t = CliColorMode::Auto)]
        color: CliColorMode,
    },

    /// Rebuild a failed member onto its own recorded device.
    Reattach {
        pool: String,
        /// Failed member name or GUID prefix.
        disk: String,
        /// Return immediately after starting the rebuild.
        #[arg(long)]
        no_wait: bool,
        #[arg(long)]
        dry_run: bool,
        #[arg(short = 'y', long)]
        yes: bool,
        #[arg(long)]
        json: bool,
        #[arg(long)]
        plain: bool,
        #[arg(long, value_enum, default_value_t = CliColorMode::Auto)]
        color: CliColorMode,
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
        /// Assert the added disk is pre-zeroed (skips full resync on sparse nonraid pools).
        #[arg(long)]
        pre_zeroed: bool,
        /// Explicit sparse slot index `K` (requires `--pre-zeroed`).
        #[arg(long)]
        slot: Option<u32>,
        /// Keep existing data on pre-populated new data disks.
        #[arg(long)]
        keep_existing_data: bool,
        /// Override directory for external write-intent logs.
        #[arg(long)]
        intent_log_dir: Option<PathBuf>,
        #[arg(long)]
        dry_run: bool,
        #[arg(long)]
        force: bool,
        #[arg(short = 'y', long)]
        yes: bool,
        #[arg(long)]
        json: bool,
        #[arg(long)]
        plain: bool,
        #[arg(long, value_enum, default_value_t = CliColorMode::Auto)]
        color: CliColorMode,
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
        #[arg(long)]
        dry_run: bool,
        #[arg(long)]
        force: bool,
        #[arg(short = 'y', long)]
        yes: bool,
        #[arg(long)]
        json: bool,
        #[arg(long)]
        plain: bool,
        #[arg(long, value_enum, default_value_t = CliColorMode::Auto)]
        color: CliColorMode,
    },

    /// Rename a member disk (online if live, offline if stopped).
    Rename {
        pool: String,
        /// Existing member name or GUID prefix.
        disk: String,
        /// New member name (`[A-Za-z0-9][A-Za-z0-9._-]{0,62}`).
        new_name: String,
        /// Existing member device paths (offline rename only).
        #[arg(long)]
        device: Vec<PathBuf>,
        /// Directory to scan for member devices (offline rename only).
        #[arg(long)]
        scan_dir: Option<PathBuf>,
        #[arg(long)]
        dry_run: bool,
        #[arg(short = 'y', long)]
        yes: bool,
        #[arg(long)]
        json: bool,
        #[arg(long)]
        plain: bool,
        #[arg(long, value_enum, default_value_t = CliColorMode::Auto)]
        color: CliColorMode,
    },

    /// Offline: safely erase ferraid metadata from stopped member device(s).
    Wipe {
        /// Target device path(s) to wipe.
        #[arg(required = true)]
        devices: Vec<PathBuf>,
        /// Owning pool name or GUID prefix (safety confirmation).
        #[arg(long, required = true)]
        confirm_pool: String,
        #[arg(long)]
        dry_run: bool,
        /// Required when wiping disks of an unregistered/foreign pool not in
        /// the local host config store.
        #[arg(long)]
        force: bool,
        #[arg(short = 'y', long)]
        yes: bool,
        #[arg(long)]
        json: bool,
        #[arg(long)]
        plain: bool,
        #[arg(long, value_enum, default_value_t = CliColorMode::Auto)]
        color: CliColorMode,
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
        #[arg(long)]
        dry_run: bool,
        #[arg(long)]
        force: bool,
        #[arg(short = 'y', long)]
        yes: bool,
        #[arg(long)]
        json: bool,
        #[arg(long)]
        plain: bool,
        #[arg(long, value_enum, default_value_t = CliColorMode::Auto)]
        color: CliColorMode,
    },
}

#[derive(Subcommand, Debug)]
pub enum NonraidCommand {
    /// Zero-touch external import of a NonRAID / Unraid pool into unverified state.
    Import {
        pool: String,
        /// Path to a NonRAID superblock file (`super.dat`).
        #[arg(long = "super")]
        super_path: Option<PathBuf>,
        /// Read slot mapping from `nmdctl`.
        #[arg(long)]
        from_nmdctl: bool,
        /// Explicit slot mapping `K=DEV` (repeatable: `0=/dev/...`, `1=/dev/...`, `29=/dev/...`).
        #[arg(long = "slot", value_name = "K=DEV")]
        slots: Vec<String>,
        /// Override directory for external write-intent logs.
        #[arg(long)]
        intent_log_dir: Option<PathBuf>,
        /// Secondary atomic config backup/mirror path (repeatable).
        #[arg(long = "config-backup")]
        config_backup: Vec<PathBuf>,
        #[arg(long)]
        dry_run: bool,
        #[arg(short = 'y', long)]
        yes: bool,
        #[arg(long)]
        json: bool,
        #[arg(long)]
        plain: bool,
        #[arg(long, value_enum, default_value_t = CliColorMode::Auto)]
        color: CliColorMode,
    },

    /// Mandatory read-only P+Q verification before R/W mount.
    Verify {
        pool: String,
        /// Optional sample granule count.
        #[arg(long)]
        sample: Option<u64>,
        /// Return immediately after starting verification.
        #[arg(long)]
        no_wait: bool,
        /// Emit JSON output.
        #[arg(long)]
        json: bool,
        /// Plain ASCII output.
        #[arg(long)]
        plain: bool,
        /// ANSI color mode.
        #[arg(long, value_enum, default_value_t = CliColorMode::Auto)]
        color: CliColorMode,
    },

    /// Explicit one-way migration from `NonraidPq` / `External` to native `Gpt`.
    Convert {
        pool: String,
        /// Confirm one-way conversion to native `Gpt`.
        #[arg(long)]
        to_native: bool,
        #[arg(long)]
        dry_run: bool,
        #[arg(long)]
        force: bool,
        #[arg(short = 'y', long)]
        yes: bool,
        #[arg(long)]
        json: bool,
        #[arg(long)]
        plain: bool,
        #[arg(long, value_enum, default_value_t = CliColorMode::Auto)]
        color: CliColorMode,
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
    let stdin_is_tty = unsafe { libc::isatty(0) == 1 };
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
            writeln!(writer, "{}", serde_json::to_string_pretty(plan)?)?;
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

// ---- Parsing helpers -------------------------------------------------------

pub(crate) fn parse_slot_spec(spec: &str) -> Result<(u32, String)> {
    let Some((k, dev)) = spec.split_once('=') else {
        bail!("invalid --slot '{spec}': expected K=DEV (e.g. 1=/dev/sdb1)");
    };
    let slot: u32 = k
        .trim()
        .parse()
        .map_err(|_| anyhow::anyhow!("invalid slot index '{k}' in --slot '{spec}'"))?;
    let dev = dev.trim();
    ensure!(!dev.is_empty(), "empty device path in --slot '{spec}'");
    Ok((slot, dev.to_string()))
}

// ---- Dispatch --------------------------------------------------------------

/// Route a parsed `ferraid` command line and return the exact process exit code
/// (`0`, `1`, `2`, or `3`).
pub fn dispatch(cli: Cli) -> Result<u8> {
    let run_dir = cli.run_dir;
    let host_config_dir = cli.host_config_dir;

    match cli.command {
        Command::Status {
            pool,
            watch,
            all,
            scan_disks,
            plain,
            color,
            json,
            interval,
            scan_dir,
        } => crate::cli_control::cmd_status(
            pool.as_deref(),
            watch,
            all,
            scan_disks,
            plain,
            color.into(),
            json,
            interval.saturating_mul(1_000),
            scan_dir.as_deref(),
            run_dir.as_deref(),
            host_config_dir.as_deref(),
        ),
        Command::Top {
            pool,
            interval,
            plain,
            color,
            json,
        } => crate::cli_control::cmd_top(
            pool.as_deref(),
            interval.saturating_mul(1_000),
            plain,
            color.into(),
            json,
            run_dir.as_deref(),
            host_config_dir.as_deref(),
        ),
        Command::Events {
            pool,
            follow,
            since,
            limit,
            json,
            plain,
            color,
        } => crate::cli_control::cmd_events(
            pool.as_deref(),
            follow,
            since,
            limit,
            json,
            RenderStyle::resolve(color.into(), plain),
            run_dir.as_deref(),
            host_config_dir.as_deref(),
        ),
        Command::Up {
            pool,
            allow_degraded,
            read_only,
            foreground,
            json,
            device,
            scan_dir,
            intent_log_dir,
            by_ferraid_dir,
            allow_grown_disk,
            accept_fs_change,
            allow_cloned_disk,
            no_intent_bitmap,
            config_backup,
            intent_error_policy,
        } => {
            crate::cli_daemon::cmd_up(
                crate::cli_daemon::ServeCmdArgs {
                    pool,
                    run_dir,
                    host_config_dir,
                    by_ferraid_dir,
                    devices: device,
                    scan_dir,
                    intent_log_dir,
                    allow_degraded,
                    read_only,
                    allow_grown_disk,
                    accept_fs_change,
                    allow_cloned_disk,
                    no_intent_bitmap,
                    config_backups: config_backup,
                    external_intent_policy: intent_error_policy.into(),
                },
                foreground,
                json,
            )?;
            Ok(EXIT_OK)
        }
        Command::Down {
            pool,
            force,
            timeout,
            json,
            plain,
            color,
            by_ferraid_dir,
        } => crate::cli_control::cmd_down(
            &pool,
            force,
            timeout,
            run_dir.as_deref(),
            host_config_dir.as_deref(),
            by_ferraid_dir.as_deref(),
            json,
            RenderStyle::resolve(color.into(), plain),
        ),
        Command::Scrub {
            pool,
            verify_only,
            no_wait,
            json,
            plain,
            color,
        } => crate::cli_control::cmd_scrub(
            pool.as_deref(),
            verify_only,
            no_wait,
            json,
            RenderStyle::resolve(color.into(), plain),
            run_dir.as_deref(),
            host_config_dir.as_deref(),
        ),
        Command::Cancel {
            pool,
            job,
            json,
            plain,
            color,
        } => crate::cli_control::cmd_job_control(
            &pool,
            job.into(),
            JobAction::Cancel,
            json,
            RenderStyle::resolve(color.into(), plain),
            run_dir.as_deref(),
            host_config_dir.as_deref(),
        ),
        Command::Pause {
            pool,
            job,
            json,
            plain,
            color,
        } => crate::cli_control::cmd_job_control(
            &pool,
            job.into(),
            JobAction::Pause,
            json,
            RenderStyle::resolve(color.into(), plain),
            run_dir.as_deref(),
            host_config_dir.as_deref(),
        ),
        Command::Resume {
            pool,
            job,
            json,
            plain,
            color,
        } => crate::cli_control::cmd_job_control(
            &pool,
            job.into(),
            JobAction::Resume,
            json,
            RenderStyle::resolve(color.into(), plain),
            run_dir.as_deref(),
            host_config_dir.as_deref(),
        ),
        Command::Serve {
            pool,
            allow_degraded,
            read_only,
            device,
            scan_dir,
            intent_log_dir,
            by_ferraid_dir,
            allow_grown_disk,
            accept_fs_change,
            allow_cloned_disk,
            no_intent_bitmap,
            config_backup,
            intent_error_policy,
        } => {
            crate::cli_daemon::cmd_serve(crate::cli_daemon::ServeCmdArgs {
                pool,
                run_dir,
                host_config_dir,
                by_ferraid_dir,
                devices: device,
                scan_dir,
                intent_log_dir,
                allow_degraded,
                read_only,
                allow_grown_disk,
                accept_fs_change,
                allow_cloned_disk,
                no_intent_bitmap,
                config_backups: config_backup,
                external_intent_policy: intent_error_policy.into(),
            })?;
            Ok(EXIT_OK)
        }
        Command::Pool { action } => match action {
            PoolCommand::List {
                scan_dir,
                scan_disks,
                json,
                plain,
                color,
            } => crate::cli_control::cmd_pool_list(
                scan_dir.as_deref(),
                run_dir.as_deref(),
                host_config_dir.as_deref(),
                scan_disks,
                json,
                RenderStyle::resolve(color.into(), plain),
            ),
            PoolCommand::Create {
                pool,
                data,
                parity,
                mode,
                intent_log_dir,
                no_intent_bitmap,
                config_backup,
                granule_size,
                region_size,
                keep_existing_data,
                dry_run,
                force,
                yes,
                json,
                plain,
                color,
            } => {
                let data_init = if keep_existing_data {
                    DataInitMode::Adopt
                } else {
                    DataInitMode::Fresh
                };
                let opts = ferraid_engine::storage::pool_create::CreateOptions {
                    metadata_mode: mode.into(),
                    data_init,
                    force,
                    clean_flag_only: no_intent_bitmap,
                    host_config_dir,
                    meta_dir: intent_log_dir,
                    config_mirrors: config_backup,
                    ..Default::default()
                };
                crate::cli_offline::cmd_pool_create(
                    &pool,
                    &data,
                    &parity,
                    granule_size,
                    region_size,
                    &opts,
                    PlanConfirmArgs {
                        dry_run,
                        yes,
                        json,
                        style: RenderStyle::resolve(color.into(), plain),
                    },
                )
            }
            PoolCommand::Import {
                pool_or_guid,
                device,
                scan_dir,
                trust_existing_parity,
                config_backup,
                dry_run,
                yes,
                json,
                plain,
                color,
            } => crate::cli_offline::cmd_pool_import(
                &pool_or_guid,
                &device,
                scan_dir,
                trust_existing_parity,
                host_config_dir.as_deref(),
                &config_backup,
                run_dir.as_deref(),
                PlanConfirmArgs {
                    dry_run,
                    yes,
                    json,
                    style: RenderStyle::resolve(color.into(), plain),
                },
            ),
            PoolCommand::Rename {
                pool,
                new_name,
                device,
                scan_dir,
                dry_run,
                yes,
                json,
                plain,
                color,
            } => crate::cli_offline::cmd_pool_rename(
                &pool,
                &new_name,
                &device,
                scan_dir,
                run_dir.as_deref(),
                host_config_dir.as_deref(),
                PlanConfirmArgs {
                    dry_run,
                    yes,
                    json,
                    style: RenderStyle::resolve(color.into(), plain),
                },
            ),
            PoolCommand::Recover {
                pool,
                device,
                scan_dir,
                dry_run,
                yes,
                json,
                plain,
                color,
            } => crate::cli_offline::cmd_pool_recover(
                &pool,
                &device,
                scan_dir,
                run_dir.as_deref(),
                host_config_dir.as_deref(),
                PlanConfirmArgs {
                    dry_run,
                    yes,
                    json,
                    style: RenderStyle::resolve(color.into(), plain),
                },
            ),
        },
        Command::Disk { action } => match action {
            DiskCommand::Fail {
                pool,
                disk,
                dry_run,
                yes,
                json,
                plain,
                color,
            } => crate::cli_control::cmd_disk_fail(
                &pool,
                &disk,
                PlanConfirmArgs {
                    dry_run,
                    yes,
                    json,
                    style: RenderStyle::resolve(color.into(), plain),
                },
                run_dir.as_deref(),
                host_config_dir.as_deref(),
            ),
            DiskCommand::Replace {
                pool,
                old,
                new_dev,
                no_wait,
                dry_run,
                force,
                yes,
                json,
                plain,
                color,
            } => crate::cli_control::cmd_disk_replace(
                &pool,
                &old,
                &new_dev,
                no_wait,
                force,
                PlanConfirmArgs {
                    dry_run,
                    yes,
                    json,
                    style: RenderStyle::resolve(color.into(), plain),
                },
                run_dir.as_deref(),
                host_config_dir.as_deref(),
            ),
            DiskCommand::Reattach {
                pool,
                disk,
                no_wait,
                dry_run,
                yes,
                json,
                plain,
                color,
            } => crate::cli_control::cmd_disk_reattach(
                &pool,
                &disk,
                no_wait,
                PlanConfirmArgs {
                    dry_run,
                    yes,
                    json,
                    style: RenderStyle::resolve(color.into(), plain),
                },
                run_dir.as_deref(),
                host_config_dir.as_deref(),
            ),
            DiskCommand::Add {
                pool,
                data,
                device,
                scan_dir,
                pre_zeroed,
                slot,
                keep_existing_data,
                intent_log_dir,
                dry_run,
                force,
                yes,
                json,
                plain,
                color,
            } => {
                let data_init = if keep_existing_data {
                    DataInitMode::Adopt
                } else {
                    DataInitMode::Fresh
                };
                let opts = ferraid_engine::storage::pool_admin::AddOptions {
                    data_init,
                    force,
                    host_config_dir,
                    meta_dir: intent_log_dir,
                };
                crate::cli_offline::cmd_disk_add(
                    &pool,
                    &data,
                    &device,
                    scan_dir,
                    pre_zeroed,
                    slot,
                    run_dir.as_deref(),
                    &opts,
                    PlanConfirmArgs {
                        dry_run,
                        yes,
                        json,
                        style: RenderStyle::resolve(color.into(), plain),
                    },
                )
            }
            DiskCommand::Remove {
                pool,
                disk,
                device,
                scan_dir,
                wipe_metadata,
                intent_log_dir,
                dry_run,
                force,
                yes,
                json,
                plain,
                color,
            } => {
                let opts = ferraid_engine::storage::pool_admin::RemoveOptions {
                    host_config_dir,
                    meta_dir: intent_log_dir,
                };
                crate::cli_offline::cmd_disk_remove(
                    &pool,
                    &disk,
                    &device,
                    scan_dir,
                    wipe_metadata,
                    force,
                    run_dir.as_deref(),
                    &opts,
                    PlanConfirmArgs {
                        dry_run,
                        yes,
                        json,
                        style: RenderStyle::resolve(color.into(), plain),
                    },
                )
            }
            DiskCommand::Rename {
                pool,
                disk,
                new_name,
                device,
                scan_dir,
                dry_run,
                yes,
                json,
                plain,
                color,
            } => crate::cli_offline::cmd_disk_rename(
                &pool,
                &disk,
                &new_name,
                &device,
                scan_dir,
                run_dir.as_deref(),
                host_config_dir.as_deref(),
                PlanConfirmArgs {
                    dry_run,
                    yes,
                    json,
                    style: RenderStyle::resolve(color.into(), plain),
                },
            ),
            DiskCommand::Wipe {
                devices,
                confirm_pool,
                dry_run,
                force,
                yes,
                json,
                plain,
                color,
            } => crate::cli_offline::cmd_disk_wipe(
                &devices,
                &confirm_pool,
                force,
                run_dir.as_deref(),
                host_config_dir.as_deref(),
                PlanConfirmArgs {
                    dry_run,
                    yes,
                    json,
                    style: RenderStyle::resolve(color.into(), plain),
                },
            ),
            DiskCommand::Rebind {
                pool,
                disk,
                dev,
                device,
                dry_run,
                force,
                yes,
                json,
                plain,
                color,
            } => crate::cli_offline::cmd_disk_rebind(
                &pool,
                &disk,
                &dev,
                &device,
                force,
                run_dir.as_deref(),
                host_config_dir.as_deref(),
                PlanConfirmArgs {
                    dry_run,
                    yes,
                    json,
                    style: RenderStyle::resolve(color.into(), plain),
                },
            ),
        },
        Command::Nonraid { action } => match action {
            NonraidCommand::Import {
                pool,
                super_path,
                from_nmdctl,
                slots,
                intent_log_dir,
                config_backup,
                dry_run,
                yes,
                json,
                plain,
                color,
            } => {
                let parsed_slots: Vec<(u32, String)> = slots
                    .iter()
                    .map(|s| parse_slot_spec(s))
                    .collect::<Result<_>>()?;
                let spec = NonraidImportSpec {
                    pool,
                    super_path: super_path.map(|p| p.display().to_string()),
                    from_nmdctl,
                    slots: parsed_slots,
                    meta_dir: intent_log_dir.map(|p| p.display().to_string()),
                    config_backups: config_backup
                        .into_iter()
                        .map(|p| p.display().to_string())
                        .collect(),
                };
                crate::cli_offline::cmd_nonraid_import(
                    spec,
                    PlanConfirmArgs {
                        dry_run,
                        yes,
                        json,
                        style: RenderStyle::resolve(color.into(), plain),
                    },
                )
            }
            NonraidCommand::Verify {
                pool,
                sample,
                no_wait,
                json,
                plain,
                color,
            } => crate::cli_offline::cmd_nonraid_verify(
                &pool,
                sample,
                no_wait,
                json,
                RenderStyle::resolve(color.into(), plain),
                run_dir.as_deref(),
                host_config_dir.as_deref(),
            ),
            NonraidCommand::Convert {
                pool,
                to_native,
                dry_run,
                force,
                yes,
                json,
                plain,
                color,
            } => crate::cli_offline::cmd_nonraid_convert(
                &pool,
                to_native,
                force,
                run_dir.as_deref(),
                host_config_dir.as_deref(),
                PlanConfirmArgs {
                    dry_run,
                    yes,
                    json,
                    style: RenderStyle::resolve(color.into(), plain),
                },
            ),
        },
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

// ---- Legacy socket fallback & device location helpers ----------------------

pub use ferraid_engine::storage::discovery::{locate_pool_devices, scan_dir_or_default};
pub use ferraid_engine::storage::pool_lock::candidate_sockets;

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
            "--config-backup",
            "/mnt/usb/cfg.json",
            "--config-backup",
            "/mnt/nas",
            "--keep-existing-data",
            "--intent-log-dir",
            "/mnt/nvme/intents",
            "--no-intent-bitmap",
            "--dry-run",
            "--yes",
        ])
        .unwrap();
        match cli.command {
            Command::Pool {
                action:
                    PoolCommand::Create {
                        pool,
                        mode,
                        keep_existing_data,
                        intent_log_dir,
                        no_intent_bitmap,
                        dry_run,
                        yes,
                        config_backup,
                        ..
                    },
            } => {
                assert_eq!(pool, "tank");
                assert_eq!(mode, CliMetadataMode::Gpt);
                assert!(keep_existing_data && no_intent_bitmap && dry_run && yes);
                assert_eq!(intent_log_dir, Some(PathBuf::from("/mnt/nvme/intents")));
                assert_eq!(
                    config_backup,
                    vec![
                        PathBuf::from("/mnt/usb/cfg.json"),
                        PathBuf::from("/mnt/nas")
                    ]
                );
            }
            other => panic!("unexpected: {other:?}"),
        }

        // `--mode external` parses cleanly.
        let ext = Cli::try_parse_from([
            "ferraid",
            "pool",
            "create",
            "extpool",
            "--mode",
            "external",
            "--data",
            "/dev/sda",
            "--parity",
            "/dev/sdb",
            "--intent-log-dir",
            "/var/lib/intents",
            "--no-intent-bitmap",
        ])
        .unwrap();
        assert!(matches!(
            ext.command,
            Command::Pool {
                action: PoolCommand::Create {
                    mode: CliMetadataMode::External,
                    no_intent_bitmap: true,
                    ..
                }
            }
        ));

        // Legacy flags are rejected cleanly.
        for bad in [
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
                "ferraid", "pool", "create", "t", "--data", "/dev/sda", "--parity", "/dev/sdb",
                "--raw",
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

        // Valid lifecycle & job control commands parse cleanly with 1:1 `up`/`serve` flags.
        let up_cli = Cli::try_parse_from([
            "ferraid",
            "up",
            "tank",
            "--foreground",
            "--json",
            "--intent-log-dir",
            "/mnt/nvme",
            "--no-intent-bitmap",
            "--intent-error-policy",
            "fail-writes",
            "--config-backup",
            "/mnt/usb/a.json",
            "--config-backup",
            "/mnt/nas",
            "--allow-grown-disk",
            "--run-dir",
            "/tmp/r",
        ])
        .unwrap();
        assert!(matches!(
            up_cli.command,
            Command::Up {
                json: true,
                no_intent_bitmap: true,
                allow_grown_disk: true,
                intent_error_policy: CliIntentErrorPolicy::FailWrites,
                ..
            }
        ));
        let serve_cli = Cli::try_parse_from([
            "ferraid",
            "serve",
            "tank",
            "--intent-log-dir",
            "/mnt/nvme",
            "--no-intent-bitmap",
            "--intent-error-policy",
            "degrade-log",
            "--config-backup",
            "/mnt/usb/a.json",
            "--allow-grown-disk",
        ])
        .unwrap();
        assert!(matches!(
            serve_cli.command,
            Command::Serve {
                no_intent_bitmap: true,
                allow_grown_disk: true,
                intent_error_policy: CliIntentErrorPolicy::DegradeLog,
                ..
            }
        ));
        assert!(Cli::try_parse_from(["ferraid", "up", "tank", "--clean-flag-only"]).is_err());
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
        assert!(Cli::try_parse_from(["ferraid", "up", "tank", "--allow-grown"]).is_err());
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
    fn parse_disk_nonraid_and_internal_namespaces() {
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
                "--pre-zeroed",
                "--slot",
                "4",
                "--keep-existing-data",
                "--intent-log-dir",
                "/mnt/nvme",
            ])
            .is_ok()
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
                    dry_run: true,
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
                    yes: true,
                    ..
                }
            }
        ));
        assert!(
            Cli::try_parse_from(["ferraid", "disk", "rebind", "tank", "d0", "/dev/sdx"]).is_ok()
        );
        assert!(
            Cli::try_parse_from([
                "ferraid",
                "nonraid",
                "import",
                "media",
                "--slot",
                "0=/dev/sda1",
                "--slot",
                "1=/dev/sdb1",
                "--intent-log-dir",
                "/mnt/nvme",
                "--dry-run"
            ])
            .is_ok()
        );
        assert!(
            Cli::try_parse_from([
                "ferraid", "nonraid", "verify", "media", "--sample", "100", "--json", "--plain",
                "--color", "never",
            ])
            .is_ok()
        );
        assert!(
            Cli::try_parse_from([
                "ferraid",
                "nonraid",
                "convert",
                "media",
                "--to-native",
                "--dry-run"
            ])
            .is_ok()
        );
        assert!(Cli::try_parse_from(["ferraid", "internal", "udev-link", "ublkb0"]).is_ok());
        assert!(Cli::try_parse_from(["ferraid", "internal", "admin-helper"]).is_err());

        // Legacy flat commands no longer exist (clean break).
        assert!(Cli::try_parse_from(["ferraid", "create", "tank"]).is_err());
        assert!(Cli::try_parse_from(["ferraid", "start", "tank"]).is_err());
        assert!(Cli::try_parse_from(["ferraid", "stop", "tank"]).is_err());
    }

    #[test]
    fn nonraid_subcommand_hidden_in_help_but_still_parses() {
        use clap::CommandFactory;
        let help = Cli::command().render_help().to_string();
        assert!(
            !help.contains("nonraid"),
            "hidden `nonraid` subcommand must not appear in top-level help:\n{help}"
        );
        let long_help = Cli::command().render_long_help().to_string();
        assert!(
            !long_help.contains("nonraid"),
            "hidden `nonraid` subcommand must not appear in top-level long help:\n{long_help}"
        );
        assert!(
            Cli::try_parse_from([
                "ferraid",
                "nonraid",
                "import",
                "media",
                "--slot",
                "0=/dev/sda1",
                "--dry-run",
            ])
            .is_ok()
        );
        assert!(Cli::try_parse_from(["ferraid", "nonraid", "verify", "media"]).is_ok());
        assert!(
            Cli::try_parse_from([
                "ferraid",
                "nonraid",
                "convert",
                "media",
                "--to-native",
                "--dry-run",
            ])
            .is_ok()
        );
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
