//! The `ferraidd` command-line surface: the clap command tree, the pool
//! socket-path convention, and shared parsing/printing helpers.
//!
//! Command implementations live next to their concerns in the `cli_*`
//! siblings:
//!
//! - [`crate::cli_offline`] — create/add/remove/import/rebind/refresh-id (no
//!   daemon may be running)
//! - [`crate::cli_daemon`] — start (assembly, serving loop, RPC server)
//! - [`crate::cli_control`] — stop/status/fail/replace/reattach/scrub (RPC
//!   clients + offline listing)
//! - [`crate::cli_test`] — test devices

use std::path::{Path, PathBuf};

use anyhow::{Result, bail};
use clap::{Parser, Subcommand, ValueEnum};
use ferraid_common::array::OffArrayIntentErrorPolicy;
use ferraid_common::layout::{DEFAULT_GRANULE_SIZE, DEFAULT_REGION_SIZE};
use ferraid_common::meta::{MemberRole, MemberState, MetadataMode};

use crate::discovery;
use crate::pool_create::DataInitMode;

/// CLI value enum for `create --mode`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum CliMetadataMode {
    /// Legacy v1: raw 512 MiB tail reserve on every member disk.
    #[value(name = "tail-all")]
    TailAll,
    /// Native v2: 0 ferraid bytes on data disks; GPT Partition 2 on parity
    /// disks + local host config replica.
    #[value(name = "parity-meta")]
    ParityMeta,
    /// Zero-touch on all disks: config.json + intent_p*.img off-array on host
    /// storage.
    #[value(name = "off-array")]
    OffArray,
}

impl From<CliMetadataMode> for MetadataMode {
    fn from(m: CliMetadataMode) -> Self {
        match m {
            CliMetadataMode::TailAll => MetadataMode::TailAll,
            CliMetadataMode::ParityMeta => MetadataMode::ParityMeta,
            CliMetadataMode::OffArray => MetadataMode::OffArray,
        }
    }
}

/// CLI value enum for `start --offarray-intent-policy`.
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

#[derive(Parser, Debug)]
#[command(name = "ferraidd", about = "Ferraid storage daemon")]
pub struct Cli {
    #[command(subcommand)]
    pub command: Command,
}

#[derive(Subcommand, Debug)]
pub enum Command {
    /// Initialize a new pool (supports legacy `tail-all`, native zero-touch
    /// `parity-meta`, and fully off-array `off-array` metadata modes).
    Create {
        /// Pool name.
        pool: String,
        /// Data disk device path (repeatable; order defines d0, d1, ...).
        #[arg(long, required = true)]
        data: Vec<PathBuf>,
        /// Parity disk device path (repeatable; order defines p0, p1, ...).
        #[arg(long, required = true)]
        parity: Vec<PathBuf>,
        /// Stripe-lock / background-step granule size in bytes.
        #[arg(long, default_value_t = DEFAULT_GRANULE_SIZE)]
        granule_size: u64,
        /// Write-intent dirty-region size in bytes.
        #[arg(long, default_value_t = DEFAULT_REGION_SIZE)]
        region_size: u64,
        /// Metadata persistence mode (default: tail-all for backward compatibility).
        #[arg(long, value_enum, default_value_t = CliMetadataMode::TailAll)]
        mode: CliMetadataMode,
        /// Zero-touch adoption of pre-populated data disks (and OffArray parity
        /// disks): open strictly read-only, never repartition or write ferraid bytes.
        #[arg(long)]
        adopt: bool,
        /// Unpartitioned escape hatch: bind raw disks without writing a GPT.
        #[arg(long)]
        raw: bool,
        /// Override foreign or inactive Ferraid signature refusals (never
        /// bypasses mount, holder, or active lock guards).
        #[arg(long)]
        force: bool,
        /// Place ParityMeta Partition 2 inside the 1 MiB GPT head alignment gap
        /// (Variant B: LBA 40..=2047 on 512 B / LBA 6..=255 on 4Kn).
        #[arg(long)]
        head_meta: bool,
        /// Override base directory for host config replicas
        /// (default: $FERRAID_VAR_DIR/pools or /var/lib/ferraid/pools).
        #[arg(long)]
        host_config_dir: Option<PathBuf>,
        /// Override directory for OffArray intent_p*.img / clean_state.json.
        #[arg(long)]
        meta_dir: Option<PathBuf>,
        /// Secondary atomic config mirror target directory or .json file
        /// (repeatable; saved in mirrors.conf).
        #[arg(long)]
        config_mirror: Vec<PathBuf>,
        /// Opt-in secondary config mirror on a mounted data filesystem path.
        #[arg(long)]
        config_mirror_on_data: Option<PathBuf>,
    },
    /// Assemble and serve a pool by name (runs crash recovery first). The
    /// member devices are found by scanning unless --device is given.
    Start {
        /// Pool name (the config's array_name).
        pool: String,
        /// Member device path (repeatable). When given, scanning is skipped
        /// and every member must be listed.
        #[arg(long)]
        device: Vec<PathBuf>,
        /// Directory to scan for member devices (default: /dev/disk/by-id).
        #[arg(long)]
        scan_dir: Option<PathBuf>,
        /// Control socket path (default: /run/ferraid/<pool>.sock, falling
        /// back to /tmp/ferraid-<pool>.sock).
        #[arg(long)]
        socket: Option<PathBuf>,
        /// Bring the array online even if data or parity disks are missing or
        /// failed.
        #[arg(long)]
        allow_degraded: bool,
        /// Mount/serve the array strictly read-only (zero config/intent writes,
        /// no degraded parity fencing, guest writes fail with EROFS).
        #[arg(long)]
        read_only: bool,
        /// Override base directory for host config replicas.
        #[arg(long)]
        host_config_dir: Option<PathBuf>,
        /// Override directory for OffArray intent_p*.img / clean_state.json.
        #[arg(long)]
        meta_dir: Option<PathBuf>,
        /// Permit binding a zero-touch member device larger than recorded.
        #[arg(long)]
        allow_grown: bool,
        /// Permit Tier 2b binding when a uniquely matched disk's filesystem
        /// signature changed unexpectedly.
        #[arg(long)]
        accept_fs_change: bool,
        /// Permit Tier 4 binding of a suspected dd-cloned replacement disk.
        #[arg(long)]
        allow_cloned_disk: bool,
        /// Omit OffArray intent_p*.img bitmaps and track clean shutdown via
        /// atomic clean_state.json.
        #[arg(long)]
        clean_flag_only: bool,
        /// Opt-in secondary config mirror target on a mounted data filesystem.
        #[arg(long)]
        config_mirror_on_data: Option<PathBuf>,
        /// Write-path error policy when an OffArray intent_p*.img hits EIO/ENOSPC.
        #[arg(long, value_enum, default_value_t = CliOffArrayIntentPolicy::Degrade)]
        offarray_intent_policy: CliOffArrayIntentPolicy,
    },
    /// Ask the pool's running daemon to stop cleanly.
    Stop {
        /// Pool name.
        pool: String,
        /// Control socket path (default: the pool's conventional socket).
        #[arg(long)]
        socket: Option<PathBuf>,
    },
    /// Print a running pool's status, or — without a pool — scan for pools
    /// and list them offline.
    Status {
        /// Pool name; omit to scan and list every pool found.
        pool: Option<String>,
        /// Directory to scan for member devices (default: /dev/disk/by-id;
        /// used only without a pool name).
        #[arg(long)]
        scan_dir: Option<PathBuf>,
        /// Control socket path (default: the pool's conventional socket).
        #[arg(long)]
        socket: Option<PathBuf>,
        /// Print the raw status document as JSON (requires a pool name).
        #[arg(long)]
        json: bool,
        /// Override base directory for host config replicas (offline listing).
        #[arg(long)]
        host_config_dir: Option<PathBuf>,
    },
    /// Administratively fail a member disk.
    Fail {
        /// Pool name.
        pool: String,
        /// Member name, or a member-GUID hex prefix (>= 8 characters).
        #[arg(long)]
        disk: String,
        /// Control socket path (default: the pool's conventional socket).
        #[arg(long)]
        socket: Option<PathBuf>,
    },
    /// Replace a failed member disk with a fresh backing device and rebuild;
    /// by default polls the rebuild's progress and prints its summary.
    Replace {
        /// Pool name.
        pool: String,
        /// Failed member to replace: name, or a member-GUID hex prefix
        /// (>= 8 characters).
        #[arg(long)]
        old: String,
        /// Path of the fresh replacement device.
        #[arg(long)]
        new: PathBuf,
        /// Control socket path (default: the pool's conventional socket).
        #[arg(long)]
        socket: Option<PathBuf>,
        /// Return right after the rebuild is started (poll `status` for
        /// progress and the outcome).
        #[arg(long)]
        no_wait: bool,
    },
    /// Rebuild a FAILED member onto its own recorded device: a full rebuild
    /// onto the same device, for a disk that dropped (e.g. a bad cable) and
    /// is available again at the same path. Use `replace` instead to rebuild
    /// onto a different device.
    Reattach {
        /// Pool name.
        pool: String,
        /// Failed member to reattach: name, or a member-GUID hex prefix
        /// (>= 8 characters).
        #[arg(long)]
        disk: String,
        /// Control socket path (default: the pool's conventional socket).
        #[arg(long)]
        socket: Option<PathBuf>,
        /// Return right after the rebuild is started (poll `status` for
        /// progress and the outcome).
        #[arg(long)]
        no_wait: bool,
    },
    /// Start a scrub pass; by default polls its progress and prints the
    /// report when it completes.
    Scrub {
        /// Pool name.
        pool: String,
        /// Control socket path (default: the pool's conventional socket).
        #[arg(long)]
        socket: Option<PathBuf>,
        /// Return right after the scrub is started (poll `status` for
        /// progress and the outcome).
        #[arg(long)]
        no_wait: bool,
    },
    /// OFFLINE: grow a stopped pool with new data disks. All parity is
    /// invalidated; the next start performs a full parity resync.
    Add {
        /// Pool name.
        pool: String,
        /// New data disk device path (repeatable).
        #[arg(long, required = true)]
        data: Vec<PathBuf>,
        /// Existing member device path (repeatable). When given, scanning is
        /// skipped and every ok config-bearing member must be listed.
        #[arg(long)]
        device: Vec<PathBuf>,
        /// Directory to scan for member devices (default: /dev/disk/by-id).
        #[arg(long)]
        scan_dir: Option<PathBuf>,
        /// Control socket of a daemon that may be serving this pool, so the
        /// offline change is refused if it answers.
        #[arg(long)]
        socket: Option<PathBuf>,
        /// Override base directory for host config replicas.
        #[arg(long)]
        host_config_dir: Option<PathBuf>,
        /// Override directory for OffArray intent_p*.img files.
        #[arg(long)]
        meta_dir: Option<PathBuf>,
        /// Zero-touch adoption of pre-populated new data disks (v2 pools only).
        #[arg(long)]
        adopt: bool,
        /// Bind unpartitioned raw new data disks without writing a GPT (v2 pools only).
        #[arg(long)]
        raw: bool,
        /// Override foreign or inactive Ferraid signature refusals on new disks.
        #[arg(long)]
        force: bool,
    },
    /// OFFLINE: drop a member from a stopped pool. Only parity members or
    /// failed members may be removed (an ok data member would orphan its data).
    Remove {
        /// Pool name.
        pool: String,
        /// Member to remove: name, or a member-GUID hex prefix (>= 8
        /// characters).
        #[arg(long)]
        disk: String,
        /// Existing member device path (repeatable). When given, scanning is
        /// skipped and every ok config-bearing member must be listed.
        #[arg(long)]
        device: Vec<PathBuf>,
        /// Directory to scan for member devices (default: /dev/disk/by-id).
        #[arg(long)]
        scan_dir: Option<PathBuf>,
        /// Control socket of a daemon that may be serving this pool, so the
        /// offline change is refused if it answers.
        #[arg(long)]
        socket: Option<PathBuf>,
        /// Override base directory for host config replicas.
        #[arg(long)]
        host_config_dir: Option<PathBuf>,
        /// Override directory for OffArray intent_p*.img files.
        #[arg(long)]
        meta_dir: Option<PathBuf>,
    },
    /// OFFLINE: import a foreign pool discovered on disk onto this host,
    /// materializing local host config and (by default) bumping all parity
    /// epochs to fence stale parity logs.
    Import {
        /// Pool name or GUID prefix.
        pool: String,
        /// Optional explicit member device paths (positional).
        devices: Vec<PathBuf>,
        /// Explicit member device path (repeatable; merged with positional paths).
        #[arg(long)]
        device: Vec<PathBuf>,
        /// Directory to scan for member devices when no devices are listed.
        #[arg(long)]
        scan_dir: Option<PathBuf>,
        /// Preserve existing parity_epoch values and clean bitmaps instead of
        /// forcing a full parity resync on first start.
        #[arg(long)]
        assume_clean: bool,
        /// Override base directory for the new local host config store.
        #[arg(long)]
        host_config_dir: Option<PathBuf>,
        /// Secondary atomic config mirror target (repeatable; saved in mirrors.conf).
        #[arg(long)]
        config_mirror: Vec<PathBuf>,
        /// Control socket to probe for a live daemon before importing.
        #[arg(long)]
        socket: Option<PathBuf>,
    },
    /// OFFLINE: explicitly rebind moved or replaced zero-touch member
    /// identities (`--map NAME=PATH`) on a stopped v2 pool.
    Rebind {
        /// Pool name or GUID prefix.
        pool: String,
        /// Member-to-device mapping in `NAME=PATH` form (repeatable).
        #[arg(long = "map", value_name = "NAME=PATH", required = true)]
        map: Vec<String>,
        /// Optional existing member/parity device paths (for ParityMeta P2 commit).
        #[arg(long)]
        device: Vec<PathBuf>,
        /// Override existing Ferraid anchor refusal on target device (never
        /// bypasses mounts, holders, or active locks).
        #[arg(long)]
        force: bool,
        /// Override base directory for host config replicas.
        #[arg(long)]
        host_config_dir: Option<PathBuf>,
        /// Control socket to probe for a live daemon before rebinding.
        #[arg(long)]
        socket: Option<PathBuf>,
    },
    /// OFFLINE: refresh recorded `DataDiskIdentity` fields (reformatted FS,
    /// HBA swap, grown device, or accepted clone) on a stopped v2 pool.
    RefreshId {
        /// Pool name or GUID prefix.
        pool: String,
        /// Optional candidate/member device paths (positional).
        devices: Vec<PathBuf>,
        /// Explicit device path (repeatable; merged with positional paths).
        #[arg(long)]
        device: Vec<PathBuf>,
        /// Override base directory for host config replicas.
        #[arg(long)]
        host_config_dir: Option<PathBuf>,
        /// Control socket to probe for a live daemon before refreshing.
        #[arg(long)]
        socket: Option<PathBuf>,
    },
    /// Test ramdisk operations.
    TestRamdisk {
        #[command(subcommand)]
        action: TestRamdiskAction,
    },
    /// Test single-disk pass-through operations.
    TestPassthrough {
        #[command(subcommand)]
        action: TestPassthroughAction,
    },
}

#[derive(Subcommand, Debug)]
pub enum TestRamdiskAction {
    /// Create a ramdisk and block until stdin is closed.
    Create {
        /// Size in megabytes.
        #[arg(long, default_value_t = 32)]
        size_mb: u64,
    },
}

#[derive(Subcommand, Debug)]
pub enum TestPassthroughAction {
    /// Create a pass-through device and block until stdin is closed.
    Create {
        /// Backing file or block device. A missing regular file is created
        /// and sized to --size-mb.
        #[arg(long)]
        file: PathBuf,
        /// Size in megabytes when creating a new backing file.
        #[arg(long, default_value_t = 64)]
        size_mb: u64,
        /// Open the backing store without O_DIRECT (use the page cache).
        #[arg(long, default_value_t = false)]
        buffered: bool,
    },
}

/// Resolve mutually exclusive `--adopt` / `--raw` CLI flags into [`DataInitMode`].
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

/// Parse one `--map NAME=PATH` argument for `rebind`.
pub(crate) fn parse_rebind_map(spec: &str) -> Result<(String, PathBuf)> {
    let Some((name, path)) = spec.split_once('=') else {
        bail!("invalid --map '{spec}': expected NAME=PATH");
    };
    let name = name.trim();
    let path = path.trim();
    if name.is_empty() || path.is_empty() {
        bail!("invalid --map '{spec}': both NAME and PATH must be non-empty");
    }
    Ok((name.to_string(), PathBuf::from(path)))
}

/// Route a parsed command line to its implementation module.
/// Run one CLI command. `Ok(code)` is the process exit code: 0 for success,
/// 2 for "`status` succeeded but the array needs attention" — errors exit 1
/// via `main`'s `Err` path as before.
pub fn dispatch(cli: Cli) -> Result<u8> {
    if let Command::Status {
        pool: Some(pool),
        socket,
        json,
        ..
    } = cli.command
    {
        return crate::cli_control::cmd_status_pool(&resolve_socket(&pool, socket), json);
    }
    dispatch_unit(cli).map(|()| 0)
}

fn dispatch_unit(cli: Cli) -> Result<()> {
    match cli.command {
        Command::Create {
            pool,
            data,
            parity,
            granule_size,
            region_size,
            mode,
            adopt,
            raw,
            force,
            head_meta,
            host_config_dir,
            meta_dir,
            config_mirror,
            config_mirror_on_data,
        } => {
            let data_init = resolve_data_init_mode(adopt, raw)?;
            let opts = crate::pool_create::CreateOptions {
                metadata_mode: mode.into(),
                data_init,
                force,
                head_meta,
                host_config_dir,
                meta_dir,
                config_mirrors: config_mirror,
                config_mirror_on_data,
                ..Default::default()
            };
            crate::cli_offline::cmd_create(&pool, &data, &parity, granule_size, region_size, &opts)
        }
        Command::Start {
            pool,
            device,
            scan_dir,
            socket,
            allow_degraded,
            read_only,
            host_config_dir,
            meta_dir,
            allow_grown,
            accept_fs_change,
            allow_cloned_disk,
            clean_flag_only,
            config_mirror_on_data,
            offarray_intent_policy,
        } => crate::cli_daemon::cmd_start(crate::cli_daemon::StartCmdArgs {
            pool,
            devices: device,
            scan_dir,
            socket,
            allow_degraded,
            read_only,
            host_config_dir,
            meta_dir,
            allow_grown,
            accept_fs_change,
            allow_cloned_disk,
            clean_flag_only,
            config_mirror_on_data,
            offarray_policy: offarray_intent_policy.into(),
        }),
        Command::Stop { pool, socket } => {
            crate::cli_control::cmd_stop(&resolve_socket(&pool, socket))
        }
        Command::Status {
            pool: _,
            scan_dir,
            socket,
            json,
            host_config_dir,
        } => {
            anyhow::ensure!(!json, "--json requires a pool name");
            crate::cli_control::cmd_status_offline(scan_dir, socket, host_config_dir)
        }
        Command::Fail { pool, disk, socket } => {
            crate::cli_control::cmd_fail(&resolve_socket(&pool, socket), &disk)
        }
        Command::Replace {
            pool,
            old,
            new,
            socket,
            no_wait,
        } => crate::cli_control::cmd_replace(&resolve_socket(&pool, socket), &old, &new, no_wait),
        Command::Reattach {
            pool,
            disk,
            socket,
            no_wait,
        } => crate::cli_control::cmd_reattach(&resolve_socket(&pool, socket), &disk, no_wait),
        Command::Scrub {
            pool,
            socket,
            no_wait,
        } => crate::cli_control::cmd_scrub(&resolve_socket(&pool, socket), no_wait),
        Command::Add {
            pool,
            data,
            device,
            scan_dir,
            socket,
            host_config_dir,
            meta_dir,
            adopt,
            raw,
            force,
        } => {
            let data_init = resolve_data_init_mode(adopt, raw)?;
            let opts = crate::pool_admin::AddOptions {
                data_init,
                force,
                host_config_dir,
                meta_dir,
            };
            crate::cli_offline::cmd_add(&pool, &data, &device, scan_dir, socket, &opts)
        }
        Command::Remove {
            pool,
            disk,
            device,
            scan_dir,
            socket,
            host_config_dir,
            meta_dir,
        } => {
            let opts = crate::pool_admin::RemoveOptions {
                host_config_dir,
                meta_dir,
            };
            crate::cli_offline::cmd_remove(&pool, &disk, &device, scan_dir, socket, &opts)
        }
        Command::Import {
            pool,
            mut devices,
            device,
            scan_dir,
            assume_clean,
            host_config_dir,
            config_mirror,
            socket,
        } => {
            devices.extend(device);
            crate::cli_offline::cmd_import(
                &pool,
                &devices,
                scan_dir,
                assume_clean,
                host_config_dir.as_deref(),
                &config_mirror,
                socket.as_deref(),
            )
        }
        Command::Rebind {
            pool,
            map,
            device,
            force,
            host_config_dir,
            socket,
        } => {
            let maps: Vec<(String, PathBuf)> = map
                .iter()
                .map(|s| parse_rebind_map(s))
                .collect::<Result<_>>()?;
            crate::cli_offline::cmd_rebind(
                &pool,
                &device,
                &maps,
                host_config_dir.as_deref(),
                force,
                socket.as_deref(),
            )
        }
        Command::RefreshId {
            pool,
            mut devices,
            device,
            host_config_dir,
            socket,
        } => {
            devices.extend(device);
            crate::cli_offline::cmd_refresh_id(
                &pool,
                &devices,
                host_config_dir.as_deref(),
                socket.as_deref(),
            )
        }
        Command::TestRamdisk { action } => crate::cli_test::cmd_test_ramdisk(action),
        Command::TestPassthrough { action } => crate::cli_test::cmd_test_passthrough(action),
    }
}

// ---- socket-path convention ----------------------------------------------

/// The two conventional socket paths for `pool`, in resolution order:
/// `/run/ferraid/<pool>.sock` then `/tmp/ferraid-<pool>.sock`. The ONE source
/// the bind-side default, the client-side resolver, and the offline liveness
/// probe all derive from.
pub fn candidate_sockets(pool: &str) -> [PathBuf; 2] {
    [
        PathBuf::from(format!("/run/ferraid/{pool}.sock")),
        PathBuf::from(format!("/tmp/ferraid-{pool}.sock")),
    ]
}

/// The socket a NEW daemon for `pool` should bind: `/run/ferraid/<pool>.sock`
/// when that directory can be created and written (root), else
/// `/tmp/ferraid-<pool>.sock`.
pub fn default_socket(pool: &str) -> PathBuf {
    let [run, tmp] = candidate_sockets(pool);
    let dir = Path::new("/run/ferraid");
    if std::fs::create_dir_all(dir).is_ok() {
        let probe = dir.join(format!(".sockcheck-{}", std::process::id()));
        if std::fs::File::create(&probe).is_ok() {
            let _ = std::fs::remove_file(&probe);
            return run;
        }
    }
    tmp
}

/// The socket a CLIENT command should talk to: an explicit `--socket` wins;
/// otherwise whichever conventional path exists, falling back to the same
/// default a new daemon would pick (so error messages point at it).
pub fn resolve_socket(pool: &str, explicit: Option<PathBuf>) -> PathBuf {
    if let Some(s) = explicit {
        return s;
    }
    let [run, tmp] = candidate_sockets(pool);
    if run.exists() {
        return run;
    }
    if tmp.exists() {
        return tmp;
    }
    default_socket(pool)
}

// ---- device location ------------------------------------------------------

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

// ---- shared printing helpers ------------------------------------------------

/// Short display form of a GUID hex string: the first 12 characters + `…`.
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

    #[test]
    fn parse_create_v2_flags() {
        let cli = Cli::try_parse_from([
            "ferraidd",
            "create",
            "tank",
            "--data",
            "/dev/sda",
            "--data",
            "/dev/sdb",
            "--parity",
            "/dev/sdc",
            "--mode",
            "parity-meta",
            "--adopt",
            "--head-meta",
            "--host-config-dir",
            "/tmp/pools",
            "--config-mirror",
            "/boot/ferraid",
            "--config-mirror",
            "/mnt/usb/ferraid",
            "--config-mirror-on-data",
            "/mnt/data0",
        ])
        .unwrap();

        match cli.command {
            Command::Create {
                pool,
                data,
                parity,
                mode,
                adopt,
                raw,
                force,
                head_meta,
                host_config_dir,
                config_mirror,
                config_mirror_on_data,
                ..
            } => {
                assert_eq!(pool, "tank");
                assert_eq!(data.len(), 2);
                assert_eq!(parity.len(), 1);
                assert_eq!(mode, CliMetadataMode::ParityMeta);
                assert!(adopt);
                assert!(!raw);
                assert!(!force);
                assert!(head_meta);
                assert_eq!(host_config_dir, Some(PathBuf::from("/tmp/pools")));
                assert_eq!(
                    config_mirror,
                    vec![
                        PathBuf::from("/boot/ferraid"),
                        PathBuf::from("/mnt/usb/ferraid")
                    ]
                );
                assert_eq!(config_mirror_on_data, Some(PathBuf::from("/mnt/data0")));
            }
            other => panic!("expected Create, got {other:?}"),
        }
    }

    #[test]
    fn parse_create_defaults_to_tail_all_for_compat() {
        let cli = Cli::try_parse_from([
            "ferraidd", "create", "legacy", "--data", "/d0", "--parity", "/p0",
        ])
        .unwrap();
        match cli.command {
            Command::Create {
                mode, adopt, raw, ..
            } => {
                assert_eq!(mode, CliMetadataMode::TailAll);
                assert!(!adopt && !raw);
            }
            other => panic!("expected Create, got {other:?}"),
        }
        assert!(resolve_data_init_mode(true, true).is_err());
    }

    #[test]
    fn parse_start_v2_options() {
        let cli = Cli::try_parse_from([
            "ferraidd",
            "start",
            "tank",
            "--allow-degraded",
            "--read-only",
            "--host-config-dir",
            "/tmp/hc",
            "--meta-dir",
            "/tmp/meta",
            "--allow-grown",
            "--accept-fs-change",
            "--allow-cloned-disk",
            "--clean-flag-only",
            "--config-mirror-on-data",
            "/mnt/d0",
            "--offarray-intent-policy",
            "fail-parity",
        ])
        .unwrap();

        match cli.command {
            Command::Start {
                pool,
                allow_degraded,
                read_only,
                host_config_dir,
                meta_dir,
                allow_grown,
                accept_fs_change,
                allow_cloned_disk,
                clean_flag_only,
                config_mirror_on_data,
                offarray_intent_policy,
                ..
            } => {
                assert_eq!(pool, "tank");
                assert!(allow_degraded);
                assert!(read_only);
                assert_eq!(host_config_dir, Some(PathBuf::from("/tmp/hc")));
                assert_eq!(meta_dir, Some(PathBuf::from("/tmp/meta")));
                assert!(allow_grown);
                assert!(accept_fs_change);
                assert!(allow_cloned_disk);
                assert!(clean_flag_only);
                assert_eq!(config_mirror_on_data, Some(PathBuf::from("/mnt/d0")));
                assert_eq!(
                    OffArrayIntentErrorPolicy::from(offarray_intent_policy),
                    OffArrayIntentErrorPolicy::FailClosed
                );
            }
            other => panic!("expected Start, got {other:?}"),
        }
    }

    #[test]
    fn parse_import_rebind_refresh_id_and_status_host_config_dir() {
        let cli = Cli::try_parse_from([
            "ferraidd",
            "import",
            "nomad",
            "/dev/sdb2",
            "--assume-clean",
            "--host-config-dir",
            "/tmp/pools",
            "--config-mirror",
            "/boot/ferraid",
        ])
        .unwrap();
        match cli.command {
            Command::Import {
                pool,
                devices,
                assume_clean,
                host_config_dir,
                config_mirror,
                ..
            } => {
                assert_eq!(pool, "nomad");
                assert_eq!(devices, vec![PathBuf::from("/dev/sdb2")]);
                assert!(assume_clean);
                assert_eq!(host_config_dir, Some(PathBuf::from("/tmp/pools")));
                assert_eq!(config_mirror, vec![PathBuf::from("/boot/ferraid")]);
            }
            other => panic!("expected Import, got {other:?}"),
        }

        let cli = Cli::try_parse_from([
            "ferraidd",
            "rebind",
            "tank",
            "--map",
            "d0=/dev/sda1",
            "--map",
            "d1=/dev/sdb1",
            "--force",
            "--host-config-dir",
            "/tmp/pools",
        ])
        .unwrap();
        match cli.command {
            Command::Rebind {
                pool,
                map,
                force,
                host_config_dir,
                ..
            } => {
                assert_eq!(pool, "tank");
                assert_eq!(map, vec!["d0=/dev/sda1", "d1=/dev/sdb1"]);
                assert!(force);
                assert_eq!(host_config_dir, Some(PathBuf::from("/tmp/pools")));
                assert_eq!(
                    parse_rebind_map(&map[0]).unwrap(),
                    ("d0".into(), PathBuf::from("/dev/sda1"))
                );
            }
            other => panic!("expected Rebind, got {other:?}"),
        }
        assert!(parse_rebind_map("missing_equals").is_err());
        assert!(parse_rebind_map("=no_name").is_err());
        assert!(parse_rebind_map("d0=").is_err());

        let cli = Cli::try_parse_from([
            "ferraidd",
            "refresh-id",
            "tank",
            "/dev/sda1",
            "/dev/sdb1",
            "--host-config-dir",
            "/tmp/pools",
        ])
        .unwrap();
        match cli.command {
            Command::RefreshId {
                pool,
                devices,
                host_config_dir,
                ..
            } => {
                assert_eq!(pool, "tank");
                assert_eq!(
                    devices,
                    vec![PathBuf::from("/dev/sda1"), PathBuf::from("/dev/sdb1")]
                );
                assert_eq!(host_config_dir, Some(PathBuf::from("/tmp/pools")));
            }
            other => panic!("expected RefreshId, got {other:?}"),
        }

        let cli =
            Cli::try_parse_from(["ferraidd", "status", "--host-config-dir", "/tmp/pools"]).unwrap();
        match cli.command {
            Command::Status {
                pool,
                host_config_dir,
                ..
            } => {
                assert_eq!(pool, None);
                assert_eq!(host_config_dir, Some(PathBuf::from("/tmp/pools")));
            }
            other => panic!("expected Status, got {other:?}"),
        }
    }
}
