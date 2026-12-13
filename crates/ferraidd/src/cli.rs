//! The `ferraidd` command-line surface: the clap command tree, the pool
//! socket-path convention, and shared parsing/printing helpers.
//!
//! Command implementations live next to their concerns in the `cli_*`
//! siblings:
//!
//! - [`crate::cli_offline`] — create/add/remove (no daemon may be running)
//! - [`crate::cli_daemon`] — start (assembly, serving loop, RPC server)
//! - [`crate::cli_control`] — stop/status/fail/replace/reattach/scrub (RPC
//!   clients)
//! - [`crate::cli_test`] — test devices

use std::path::{Path, PathBuf};

use anyhow::Result;
use clap::{Parser, Subcommand};
use ferraid_common::layout::{DEFAULT_GRANULE_SIZE, DEFAULT_REGION_SIZE};
use ferraid_common::meta::{MemberRole, MemberState};

use crate::discovery;

#[derive(Parser)]
#[command(name = "ferraidd", about = "Ferraid storage daemon")]
pub struct Cli {
    #[command(subcommand)]
    pub command: Command,
}

#[derive(Subcommand)]
pub enum Command {
    /// Initialize a new pool: stamp every member disk with its identity
    /// anchor + mirrored config, and format the parity intent logs. Never
    /// writes to a data disk's data area.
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
        /// Bring the array online even if data disks are missing or failed
        /// (reads reconstruct via parity; run `replace` afterward to restore
        /// redundancy).
        #[arg(long)]
        allow_degraded: bool,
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
    /// OFFLINE: grow a stopped pool with fresh data disks. All parity is
    /// invalidated; the next start performs a full parity resync.
    Add {
        /// Pool name.
        pool: String,
        /// New data disk device path (repeatable).
        #[arg(long, required = true)]
        data: Vec<PathBuf>,
        /// Existing member device path (repeatable). When given, scanning is
        /// skipped and every ok member must be listed.
        #[arg(long)]
        device: Vec<PathBuf>,
        /// Directory to scan for member devices (default: /dev/disk/by-id).
        #[arg(long)]
        scan_dir: Option<PathBuf>,
        /// Control socket of a daemon that may be serving this pool, so the
        /// offline change is refused if it answers. Only needed for a daemon
        /// started with a CUSTOM --socket; the two conventional paths are
        /// always probed.
        #[arg(long)]
        socket: Option<PathBuf>,
    },
    /// OFFLINE: drop a member from a stopped pool. v1 removes only parity
    /// members or failed members (an ok data member would orphan its data).
    Remove {
        /// Pool name.
        pool: String,
        /// Member to remove: name, or a member-GUID hex prefix (>= 8
        /// characters).
        #[arg(long)]
        disk: String,
        /// Existing member device path (repeatable). When given, scanning is
        /// skipped and every ok member must be listed.
        #[arg(long)]
        device: Vec<PathBuf>,
        /// Directory to scan for member devices (default: /dev/disk/by-id).
        #[arg(long)]
        scan_dir: Option<PathBuf>,
        /// Control socket of a daemon that may be serving this pool, so the
        /// offline change is refused if it answers. Only needed for a daemon
        /// started with a CUSTOM --socket; the two conventional paths are
        /// always probed.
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

#[derive(Subcommand)]
pub enum TestRamdiskAction {
    /// Create a ramdisk and block until stdin is closed.
    Create {
        /// Size in megabytes.
        #[arg(long, default_value_t = 32)]
        size_mb: u64,
    },
}

#[derive(Subcommand)]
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

/// Route a parsed command line to its implementation module.
/// Run one CLI command. `Ok(code)` is the process exit code: 0 for success,
/// 2 for "`status` succeeded but the array needs attention" — errors exit 1
/// via `main`'s `Err` path as before.
pub fn dispatch(cli: Cli) -> Result<u8> {
    // `status <pool>` is the one verb with a non-boolean outcome (exit 2 =
    // needs attention); everything else maps success to 0.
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
        } => crate::cli_offline::cmd_create(&pool, &data, &parity, granule_size, region_size),
        Command::Start {
            pool,
            device,
            scan_dir,
            socket,
            allow_degraded,
        } => crate::cli_daemon::cmd_start(&pool, &device, scan_dir, socket, allow_degraded),
        Command::Stop { pool, socket } => {
            crate::cli_control::cmd_stop(&resolve_socket(&pool, socket))
        }
        Command::Status {
            pool: _,
            scan_dir,
            socket,
            json,
        } => {
            // A named pool was already routed in `dispatch`; only the
            // offline listing reaches here.
            anyhow::ensure!(!json, "--json requires a pool name");
            crate::cli_control::cmd_status_offline(scan_dir, socket)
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
        } => crate::cli_offline::cmd_add(&pool, &data, &device, scan_dir, socket),
        Command::Remove {
            pool,
            disk,
            device,
            scan_dir,
            socket,
        } => crate::cli_offline::cmd_remove(&pool, &disk, &device, scan_dir, socket),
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
