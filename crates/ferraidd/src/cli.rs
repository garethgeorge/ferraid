//! Clean-break hybrid `ferraid` command-line surface (Design 02 §7.1–§7.2):
//! short daily top-level verbs (`status`, `top`, `events`, `up`, `down`,
//! `scrub`, `cancel`, `pause`, `resume`, `serve`) plus explicit namespaces
//! (`pool`, `disk`, `nonraid`) for structural and destructive operations, all
//! mutating verbs routed through the shared `ActionPlan -> Execute` confirmation
//! flow.

use std::io::{self, BufRead, Write};
use std::path::PathBuf;
use std::time::Duration;

use anyhow::{Result, bail, ensure};
use clap::{Parser, Subcommand, ValueEnum};
use ferraid_common::array::{OffArrayIntentErrorPolicy, OpKind};
use ferraid_common::layout::{DEFAULT_GRANULE_SIZE, DEFAULT_REGION_SIZE};
use ferraid_common::meta::{MemberRole, MemberState, MetadataMode};
use ferraid_common::rpc::{ActionPlan, ConfirmFlags, JobAction, NonraidImportSpec};

use crate::discovery;
use crate::planner::check_confirmations;
use crate::pool_create::DataInitMode;
use crate::pool_service::{self, AdminHelperConfig, EXIT_OK};
use crate::render::{self, ColorMode, RenderStyle};

// ---- Value enums -----------------------------------------------------------

/// CLI value enum for `pool create --meta-mode`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum CliMetadataMode {
    /// Native v2 (default): 0 ferraid bytes on data disks; GPT Partition 2 on
    /// parity disks + local host config replica.
    #[value(name = "parity-meta")]
    ParityMeta,
    /// Zero-touch on all disks: config.json + intent_p*.img off-array on host
    /// storage.
    #[value(name = "off-array")]
    OffArray,
    /// Legacy v1: raw 512 MiB tail reserve on every member disk.
    #[value(name = "tail-all")]
    TailAll,
}

impl From<CliMetadataMode> for MetadataMode {
    fn from(m: CliMetadataMode) -> Self {
        match m {
            CliMetadataMode::ParityMeta => MetadataMode::ParityMeta,
            CliMetadataMode::OffArray => MetadataMode::OffArray,
            CliMetadataMode::TailAll => MetadataMode::TailAll,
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

/// CLI value enum for `up|serve --offarray-intent-policy`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum CliOffArrayIntentPolicy {
    /// Latch `intent_degraded` on off-array intent IO errors and continue
    /// serving writes (default; crash triggers full parity resync).
    #[value(name = "degrade")]
    Degrade,
    /// Fail writes whose region is not yet durable-dirty in `intent_p*.img`
    /// while keeping the healthy parity HDD online (`FailClosed`).
    #[value(name = "fail-parity")]
    FailParity,
}

impl From<CliOffArrayIntentPolicy> for OffArrayIntentErrorPolicy {
    fn from(p: CliOffArrayIntentPolicy) -> Self {
        match p {
            CliOffArrayIntentPolicy::Degrade => OffArrayIntentErrorPolicy::DegradeIntent,
            CliOffArrayIntentPolicy::FailParity => OffArrayIntentErrorPolicy::FailClosed,
        }
    }
}

// ---- Clap command tree (Design 02 §7.1) ------------------------------------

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
        /// Show all live, stopped, and discovered foreign pools in a summary table.
        #[arg(long)]
        all: bool,
        /// Plain ASCII output with zero ANSI escape sequences or Unicode glyphs.
        #[arg(long)]
        plain: bool,
        /// ANSI color mode (`auto`, `always`, `never`).
        #[arg(long, value_enum, default_value_t = CliColorMode::Auto)]
        color: CliColorMode,
        /// Emit machine-readable JSON (honoring uniform exit codes 0/1/2/3).
        #[arg(long)]
        json: bool,
        /// Telemetry tick cadence in milliseconds for `--watch` (250..=5000).
        #[arg(long, default_value_t = 500)]
        interval: u64,
        /// Optional device directory to scan for foreign/unregistered pools.
        #[arg(long)]
        scan_dir: Option<PathBuf>,
    },

    /// Interactive full-screen live dashboard (real-time IO graphs, latency, jobs, drill-down).
    Top {
        /// Pool name or unique >=4-char hex GUID prefix (auto-selects sole pool when omitted).
        pool: Option<String>,
        /// Telemetry tick cadence in milliseconds (250..=5000, default 500).
        #[arg(long, default_value_t = 500)]
        interval: u64,
        /// Force plain single-line metrics stream instead of full-screen TUI.
        #[arg(long)]
        plain: bool,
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
        /// Explicit member device paths (repeatable; skips scanning).
        #[arg(long)]
        device: Vec<PathBuf>,
        /// Directory to scan for member devices (default: /dev/disk/by-id).
        #[arg(long)]
        scan_dir: Option<PathBuf>,
        /// Override metadata directory for OffArray intent_p*.img / clean_state.json.
        #[arg(long)]
        meta_dir: Option<PathBuf>,
        /// Override base directory for `/dev/disk/by-ferraid/<pool>/<member>` symlinks.
        #[arg(long)]
        by_ferraid_dir: Option<PathBuf>,
        /// Permit binding a zero-touch member device larger than recorded.
        #[arg(long)]
        allow_grown: bool,
        /// Permit Tier 2b binding when a uniquely matched disk's FS signature changed.
        #[arg(long)]
        accept_fs_change: bool,
        /// Permit Tier 4 binding of a suspected cloned disk.
        #[arg(long)]
        allow_cloned_disk: bool,
        /// Omit OffArray intent_p*.img bitmaps and track clean shutdown via clean_state.json.
        #[arg(long)]
        clean_flag_only: bool,
        /// Opt-in secondary config mirror target on a mounted data filesystem.
        #[arg(long)]
        config_mirror_on_data: Option<PathBuf>,
        /// Write-path error policy when an OffArray intent_p*.img hits EIO/ENOSPC.
        #[arg(long, value_enum, default_value_t = CliOffArrayIntentPolicy::Degrade)]
        offarray_intent_policy: CliOffArrayIntentPolicy,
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
    },

    /// Cooperatively cancel a running background job (`scrub`, `verify`, or `rebuild`).
    Cancel {
        /// Pool name or unique >=4-char hex GUID prefix (required).
        pool: String,
        /// Background job to cancel.
        #[arg(value_enum)]
        job: CliJobKind,
    },

    /// Cooperatively pause a running background job (`scrub`, `verify`, or `rebuild`).
    Pause {
        /// Pool name or unique >=4-char hex GUID prefix (required).
        pool: String,
        /// Background job to pause.
        #[arg(value_enum)]
        job: CliJobKind,
    },

    /// Resume a paused background job (`scrub`, `verify`, or `rebuild`).
    Resume {
        /// Pool name or unique >=4-char hex GUID prefix (required).
        pool: String,
        /// Background job to resume.
        #[arg(value_enum)]
        job: CliJobKind,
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
        /// Override OffArray metadata directory.
        #[arg(long)]
        meta_dir: Option<PathBuf>,
        /// Override base directory for `/dev/disk/by-ferraid/<pool>/<member>` symlinks.
        #[arg(long)]
        by_ferraid_dir: Option<PathBuf>,
        #[arg(long)]
        allow_grown: bool,
        #[arg(long)]
        accept_fs_change: bool,
        #[arg(long)]
        allow_cloned_disk: bool,
        #[arg(long)]
        clean_flag_only: bool,
        #[arg(long)]
        config_mirror_on_data: Option<PathBuf>,
        #[arg(long, value_enum, default_value_t = CliOffArrayIntentPolicy::Degrade)]
        offarray_intent_policy: CliOffArrayIntentPolicy,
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
    Nonraid {
        #[command(subcommand)]
        action: NonraidCommand,
    },

    /// Internal systemd & udev helpers (`admin-helper`, `udev-link`).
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
    /// List local live/stopped pools and discovered foreign pools.
    List {
        /// Optional device directory to scan for foreign pools.
        #[arg(long)]
        scan_dir: Option<PathBuf>,
        /// Include foreign/unregistered on-disk pools (default when root or `--scan-dir`).
        #[arg(long)]
        all: bool,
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

    /// Initialize a new pool (defaults to zero-touch `--meta-mode parity-meta`).
    Create {
        /// Pool name (`[A-Za-z0-9][A-Za-z0-9._-]{0,62}`).
        pool: String,
        /// Data disk device path (repeatable; order defines d0, d1, ...).
        #[arg(long, required = true)]
        data: Vec<PathBuf>,
        /// Parity disk device path (repeatable; order defines p0, p1, ...).
        #[arg(long, required = true)]
        parity: Vec<PathBuf>,
        /// Metadata persistence mode (default: `parity-meta`).
        #[arg(long, value_enum, default_value_t = CliMetadataMode::ParityMeta)]
        meta_mode: CliMetadataMode,
        /// Override directory for OffArray `intent_p*.img` / `clean_state.json`.
        #[arg(long)]
        meta_dir: Option<PathBuf>,
        /// Secondary atomic config backup/mirror path (repeatable).
        #[arg(long = "config-backup")]
        config_backup: Vec<PathBuf>,
        /// Opt-in secondary config mirror on a mounted data filesystem.
        #[arg(long)]
        config_mirror_on_data: Option<PathBuf>,
        /// Stripe-lock / background-step granule size in bytes.
        #[arg(long, default_value_t = DEFAULT_GRANULE_SIZE)]
        granule_size: u64,
        /// Write-intent dirty-region size in bytes.
        #[arg(long, default_value_t = DEFAULT_REGION_SIZE)]
        region_size: u64,
        /// Unpartitioned escape hatch: bind raw disks without writing a GPT.
        #[arg(long)]
        raw: bool,
        /// Zero-touch adoption of pre-populated data disks (read-only probe).
        #[arg(long)]
        adopt: bool,
        /// Place ParityMeta Partition 2 inside the 1 MiB GPT head alignment gap.
        #[arg(long)]
        head_meta: bool,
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
        assume_clean: bool,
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

    /// Rename a pool (online via `pool.sock` if running, or offline if stopped).
    Rename {
        /// Existing pool name or unique GUID prefix.
        pool: String,
        /// New pool name (`[A-Za-z0-9][A-Za-z0-9._-]{0,62}`).
        new_name: String,
        /// Explicit member device paths (offline rename only).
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
        zeroed: bool,
        /// Explicit sparse slot index `K` (requires `--zeroed`).
        #[arg(long)]
        slot: Option<u32>,
        /// Zero-touch adoption of pre-populated new data disks.
        #[arg(long)]
        adopt: bool,
        /// Bind raw unpartitioned new data disks without writing a GPT.
        #[arg(long)]
        raw: bool,
        /// Override OffArray metadata directory.
        #[arg(long)]
        meta_dir: Option<PathBuf>,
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
        wipe: bool,
        /// Override OffArray metadata directory.
        #[arg(long)]
        meta_dir: Option<PathBuf>,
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

    /// Offline: rebind a `--raw` or HBA-swapped member identity in a stopped pool.
    Rebind {
        pool: String,
        /// Member name or GUID prefix.
        disk: String,
        /// New device path to bind.
        dev: PathBuf,
        /// Optional existing member/parity device paths (for ParityMeta P2 commit).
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
    /// Zero-touch OffArray import of a NonRAID / Unraid pool into unverified state.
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
        /// Override OffArray metadata directory.
        #[arg(long)]
        meta_dir: Option<PathBuf>,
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
    },

    /// Explicit one-way migration from `NonraidPq` / `OffArray` to native `ParityMeta`.
    Convert {
        pool: String,
        /// Confirm one-way conversion to native `ParityMeta`.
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
    /// Stateless socket-activated Ring-3 admin helper (`ferraid-admin.service`).
    AdminHelper {
        /// Idle exit timeout in seconds (accepts `30` or `30s`).
        #[arg(long, default_value = "30")]
        idle_timeout: String,
        /// Optional device scan directory override.
        #[arg(long)]
        scan_dir: Option<PathBuf>,
    },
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

// ---- Shared Plan -> Execute Confirmation Helper (Design 02 §4.3) -----------

/// Common confirmation & output arguments for all mutating `Plan -> Execute`
/// CLI commands.
#[derive(Debug, Clone, Copy)]
pub struct PlanConfirmArgs {
    pub dry_run: bool,
    pub yes: bool,
    pub json: bool,
    pub style: RenderStyle,
}

/// Evaluate Phase 1 [`ActionPlan`] confirmation rules:
/// - `--dry-run`: render the plan (human or JSON) and return `Ok(false)`.
/// - Validate all required [`ConfirmFlags`] (`--adopt`/`--force`/`--confirm-pool`).
/// - `--yes`: return `Ok(true)` immediately.
/// - Interactive TTY: render plan + prompt `Proceed? [y/N]: `.
/// - Non-TTY without `--yes`: refuse cleanly with exit `1`.
pub fn confirm_action_plan(
    plan: &ActionPlan,
    seqno: Option<u64>,
    provided: &ConfirmFlags,
    args: PlanConfirmArgs,
) -> Result<bool> {
    let stdin_is_tty = unsafe { libc::isatty(0) == 1 };
    let mut stdin = io::stdin().lock();
    let mut stdout = io::stdout().lock();
    confirm_action_plan_with_io(
        plan,
        seqno,
        provided,
        args,
        stdin_is_tty,
        &mut stdin,
        &mut stdout,
    )
}

pub fn confirm_action_plan_with_io<R: BufRead, W: Write>(
    plan: &ActionPlan,
    seqno: Option<u64>,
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
            write!(
                writer,
                "{}",
                render::format_action_plan(plan, seqno, args.style)
            )?;
        }
        return Ok(false);
    }

    if let Err(msg) = check_confirmations(&plan.required_confirmations, provided) {
        if !args.json {
            write!(
                writer,
                "{}",
                render::format_action_plan(plan, seqno, args.style)
            )?;
        }
        bail!("{msg}");
    }

    if args.yes {
        return Ok(true);
    }

    if !stdin_is_tty {
        if !args.json {
            write!(
                writer,
                "{}",
                render::format_action_plan(plan, seqno, args.style)
            )?;
        }
        bail!(
            "confirmation required: re-run with `--yes` for non-interactive execution \
             (or `--dry-run` to preview the plan)"
        );
    }

    write!(
        writer,
        "{}",
        render::format_action_plan(plan, seqno, args.style)
    )?;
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

pub(crate) fn resolve_data_init_mode(adopt: bool, raw: bool) -> Result<DataInitMode> {
    if adopt && raw {
        bail!("--adopt and --raw are mutually exclusive");
    }
    Ok(if adopt {
        DataInitMode::Adopt
    } else if raw {
        DataInitMode::Raw
    } else {
        DataInitMode::Fresh
    })
}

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

pub(crate) fn parse_duration_secs(raw: &str) -> Result<Duration> {
    let s = raw.trim();
    let num_str = s.strip_suffix('s').unwrap_or(s);
    let secs: u64 = num_str.parse().map_err(|_| {
        anyhow::anyhow!("invalid duration '{raw}' (expected seconds, e.g. 30 or 30s)")
    })?;
    Ok(Duration::from_secs(secs))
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
            plain,
            color,
            json,
            interval,
            scan_dir,
        } => crate::cli_control::cmd_status(
            pool.as_deref(),
            watch,
            all,
            plain,
            color.into(),
            json,
            interval,
            scan_dir.as_deref(),
            run_dir.as_deref(),
            host_config_dir.as_deref(),
        ),
        Command::Top {
            pool,
            interval,
            plain,
            json,
        } => crate::cli_control::cmd_top(
            pool.as_deref(),
            interval,
            plain,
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
            device,
            scan_dir,
            meta_dir,
            by_ferraid_dir,
            allow_grown,
            accept_fs_change,
            allow_cloned_disk,
            clean_flag_only,
            config_mirror_on_data,
            offarray_intent_policy,
        } => {
            crate::cli_daemon::cmd_up(
                crate::cli_daemon::ServeCmdArgs {
                    pool,
                    run_dir,
                    host_config_dir,
                    by_ferraid_dir,
                    devices: device,
                    scan_dir,
                    meta_dir,
                    allow_degraded,
                    read_only,
                    allow_grown,
                    accept_fs_change,
                    allow_cloned_disk,
                    clean_flag_only,
                    config_mirror_on_data,
                    offarray_policy: offarray_intent_policy.into(),
                },
                foreground,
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
        } => pool_service::cmd_down(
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
        } => crate::cli_control::cmd_scrub(
            pool.as_deref(),
            verify_only,
            no_wait,
            run_dir.as_deref(),
            host_config_dir.as_deref(),
        ),
        Command::Cancel { pool, job } => crate::cli_control::cmd_job_control(
            &pool,
            job.into(),
            JobAction::Cancel,
            run_dir.as_deref(),
            host_config_dir.as_deref(),
        ),
        Command::Pause { pool, job } => crate::cli_control::cmd_job_control(
            &pool,
            job.into(),
            JobAction::Pause,
            run_dir.as_deref(),
            host_config_dir.as_deref(),
        ),
        Command::Resume { pool, job } => crate::cli_control::cmd_job_control(
            &pool,
            job.into(),
            JobAction::Resume,
            run_dir.as_deref(),
            host_config_dir.as_deref(),
        ),
        Command::Serve {
            pool,
            allow_degraded,
            read_only,
            device,
            scan_dir,
            meta_dir,
            by_ferraid_dir,
            allow_grown,
            accept_fs_change,
            allow_cloned_disk,
            clean_flag_only,
            config_mirror_on_data,
            offarray_intent_policy,
        } => {
            crate::cli_daemon::cmd_serve(crate::cli_daemon::ServeCmdArgs {
                pool,
                run_dir,
                host_config_dir,
                by_ferraid_dir,
                devices: device,
                scan_dir,
                meta_dir,
                allow_degraded,
                read_only,
                allow_grown,
                accept_fs_change,
                allow_cloned_disk,
                clean_flag_only,
                config_mirror_on_data,
                offarray_policy: offarray_intent_policy.into(),
            })?;
            Ok(EXIT_OK)
        }
        Command::Pool { action } => match action {
            PoolCommand::List {
                scan_dir,
                all,
                json,
                plain,
                color,
            } => crate::cli_control::cmd_pool_list(
                scan_dir.as_deref(),
                run_dir.as_deref(),
                host_config_dir.as_deref(),
                all || scan_dir.is_some() || unsafe { libc::geteuid() == 0 },
                json,
                RenderStyle::resolve(color.into(), plain),
            ),
            PoolCommand::Create {
                pool,
                data,
                parity,
                meta_mode,
                meta_dir,
                config_backup,
                config_mirror_on_data,
                granule_size,
                region_size,
                raw,
                adopt,
                head_meta,
                dry_run,
                force,
                yes,
                json,
                plain,
                color,
            } => {
                let data_init = resolve_data_init_mode(adopt, raw)?;
                let opts = crate::pool_create::CreateOptions {
                    metadata_mode: meta_mode.into(),
                    data_init,
                    force,
                    head_meta,
                    host_config_dir,
                    meta_dir,
                    config_mirrors: config_backup,
                    config_mirror_on_data,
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
                assume_clean,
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
                assume_clean,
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
                zeroed,
                slot,
                adopt,
                raw,
                meta_dir,
                dry_run,
                force,
                yes,
                json,
                plain,
                color,
            } => {
                let data_init = resolve_data_init_mode(adopt, raw)?;
                let opts = crate::pool_admin::AddOptions {
                    data_init,
                    force,
                    host_config_dir,
                    meta_dir,
                };
                crate::cli_offline::cmd_disk_add(
                    &pool,
                    &data,
                    &device,
                    scan_dir,
                    zeroed,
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
                wipe,
                meta_dir,
                dry_run,
                force,
                yes,
                json,
                plain,
                color,
            } => {
                let opts = crate::pool_admin::RemoveOptions {
                    host_config_dir,
                    meta_dir,
                };
                crate::cli_offline::cmd_disk_remove(
                    &pool,
                    &disk,
                    &device,
                    scan_dir,
                    wipe,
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
                meta_dir,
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
                    meta_dir: meta_dir.map(|p| p.display().to_string()),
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
            } => crate::cli_offline::cmd_nonraid_verify(
                &pool,
                sample,
                no_wait,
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
            InternalCommand::AdminHelper {
                idle_timeout,
                scan_dir,
            } => {
                let dur = parse_duration_secs(&idle_timeout)?;
                pool_service::run_admin_helper(AdminHelperConfig {
                    idle_timeout: dur,
                    run_dir,
                    host_config_dir,
                    scan_dir,
                    policy: None,
                })?;
                Ok(EXIT_OK)
            }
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

/// Legacy conventional socket paths (checked alongside `<run_dir>/pools/*/pool.sock`
/// in [`crate::pool_admin::pool_daemon_running_in`]).
pub fn candidate_sockets(pool: &str) -> [PathBuf; 2] {
    [
        PathBuf::from(format!("/run/ferraid/{pool}.sock")),
        PathBuf::from(format!("/tmp/ferraid-{pool}.sock")),
    ]
}

/// The scan directory: `--scan-dir` or the by-id default.
pub fn scan_dir_or_default(scan_dir: Option<PathBuf>) -> PathBuf {
    scan_dir.unwrap_or_else(|| PathBuf::from(discovery::DEFAULT_SCAN_DIR))
}

/// Member device paths for name-addressed verbs: explicit `--device` paths,
/// or the scanned member set of the pool named `pool`.
pub fn locate_pool_devices(
    pool: &str,
    devices: &[PathBuf],
    scan_dir: Option<PathBuf>,
) -> Result<Vec<PathBuf>> {
    if !devices.is_empty() {
        return Ok(devices.to_vec());
    }
    let dir = scan_dir_or_default(scan_dir);
    let group = discovery::select_pool(&dir, pool)?;
    let paths: Vec<PathBuf> = group.members.into_iter().map(|(p, _)| p).collect();
    println!(
        "scanned {}: found {} member device(s) for pool '{pool}'",
        dir.display(),
        paths.len()
    );
    Ok(paths)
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
    use ferraid_common::rpc::PlanImpact;
    use std::io::Cursor;

    #[test]
    fn parse_hybrid_pool_create_defaults_to_parity_meta() {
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
            "--adopt",
            "--head-meta",
            "--dry-run",
            "--yes",
        ])
        .unwrap();
        match cli.command {
            Command::Pool {
                action:
                    PoolCommand::Create {
                        pool,
                        meta_mode,
                        adopt,
                        head_meta,
                        dry_run,
                        yes,
                        config_backup,
                        ..
                    },
            } => {
                assert_eq!(pool, "tank");
                assert_eq!(meta_mode, CliMetadataMode::ParityMeta);
                assert!(adopt && head_meta && dry_run && yes);
                assert_eq!(config_backup, vec![PathBuf::from("/mnt/usb/cfg.json")]);
            }
            other => panic!("unexpected: {other:?}"),
        }
    }

    #[test]
    fn parse_top_level_verbs_and_single_pool_optionality() {
        // Read-only / safe verbs allow omitting <pool>.
        assert!(Cli::try_parse_from(["ferraid", "st", "-w", "--plain"]).is_ok());
        assert!(Cli::try_parse_from(["ferraid", "status", "--all", "--json"]).is_ok());
        assert!(Cli::try_parse_from(["ferraid", "top", "--interval", "250"]).is_ok());
        assert!(Cli::try_parse_from(["ferraid", "events", "-f", "--since", "10"]).is_ok());
        assert!(Cli::try_parse_from(["ferraid", "scrub", "--verify-only", "--no-wait"]).is_ok());

        // Lifecycle / destructive verbs REQUIRE <pool> (no auto-selection).
        assert!(Cli::try_parse_from(["ferraid", "up"]).is_err());
        assert!(Cli::try_parse_from(["ferraid", "down"]).is_err());
        assert!(Cli::try_parse_from(["ferraid", "cancel", "scrub"]).is_err());
        assert!(Cli::try_parse_from(["ferraid", "serve"]).is_err());

        // Valid lifecycle & job control commands parse cleanly.
        assert!(
            Cli::try_parse_from([
                "ferraid",
                "up",
                "tank",
                "--foreground",
                "--run-dir",
                "/tmp/r"
            ])
            .is_ok()
        );
        assert!(
            Cli::try_parse_from(["ferraid", "down", "tank", "--force", "--timeout", "60"]).is_ok()
        );
        assert!(Cli::try_parse_from(["ferraid", "pause", "tank", "rebuild"]).is_ok());
        assert!(Cli::try_parse_from(["ferraid", "resume", "tank", "scrub"]).is_ok());
        assert!(Cli::try_parse_from(["ferraid", "cancel", "tank", "verify"]).is_ok());
    }

    #[test]
    fn parse_disk_nonraid_and_internal_namespaces() {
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
                "ferraid", "disk", "add", "tank", "--data", "/dev/sdf", "--zeroed", "--slot", "4"
            ])
            .is_ok()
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
                "--dry-run"
            ])
            .is_ok()
        );
        assert!(
            Cli::try_parse_from(["ferraid", "nonraid", "verify", "media", "--sample", "100"])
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
        assert!(
            Cli::try_parse_from([
                "ferraid",
                "internal",
                "admin-helper",
                "--idle-timeout",
                "30s"
            ])
            .is_ok()
        );
        assert!(Cli::try_parse_from(["ferraid", "internal", "udev-link", "ublkb0"]).is_ok());

        // Legacy flat commands no longer exist (clean break).
        assert!(Cli::try_parse_from(["ferraid", "create", "tank"]).is_err());
        assert!(Cli::try_parse_from(["ferraid", "start", "tank"]).is_err());
        assert!(Cli::try_parse_from(["ferraid", "stop", "tank"]).is_err());
    }

    #[test]
    fn action_plan_dry_run_confirm_flags_and_tty_prompt_gating() {
        let plan = ActionPlan {
            plan_token: "abcdef1234567890".into(),
            ttl_secs: 120,
            summary: "create pool 'tank'".into(),
            target_fingerprint: "fp".into(),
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

        // 1. --dry-run renders plan and returns Ok(false) even without --adopt/--yes.
        let mut out = Vec::new();
        let mut input = Cursor::new(b"" as &[u8]);
        let go = confirm_action_plan_with_io(
            &plan,
            Some(0),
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
        assert!(txt.contains("--adopt"));

        // 2. Missing required --adopt flag fails even with --yes.
        let mut out2 = Vec::new();
        let err = confirm_action_plan_with_io(
            &plan,
            Some(0),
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
        assert!(format!("{err:#}").contains("--adopt"));

        // 3. Non-TTY without --yes refuses cleanly.
        let adopt_ok = ConfirmFlags {
            adopt: true,
            ..Default::default()
        };
        let mut out3 = Vec::new();
        let err_ntty = confirm_action_plan_with_io(
            &plan,
            Some(0),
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
                Some(0),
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
                Some(0),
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
