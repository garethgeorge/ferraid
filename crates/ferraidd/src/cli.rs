//! The `ferraidd` command-line surface: the clap command tree, the pool
//! socket-path convention, and shared parsing/printing helpers.
//!
//! Command implementations live next to their concerns in the `cli_*`
//! siblings:
//!
//! - [`crate::cli_offline`] — create/add/remove (no daemon may be running)
//! - [`crate::cli_daemon`] — start (assembly, serving loop, RPC server)
//! - [`crate::cli_control`] — stop/status/fail/replace/scrub (RPC clients)
//! - [`crate::cli_test`] — test devices and the reactor spike

use std::path::{Path, PathBuf};

use anyhow::Result;
use clap::{Parser, Subcommand};
use ferraid_common::layout::{DEFAULT_GRANULE_SIZE, DEFAULT_REGION_SIZE};
use ferraid_common::meta::{ArrayMeta, MemberMeta, MemberRole, MemberState};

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
    /// Replace a failed member disk with a fresh backing device and rebuild.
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
    },
    /// Run a full scrub pass (blocks until it completes, prints the report).
    Scrub {
        /// Pool name.
        pool: String,
        /// Control socket path (default: the pool's conventional socket).
        #[arg(long)]
        socket: Option<PathBuf>,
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
    /// Run the coordinator reactor spike (second io_uring + eventfd doorbell).
    SpikeCoordinator {
        /// Backing file (created/truncated).
        #[arg(long)]
        file: PathBuf,
        /// Number of 4 KiB write+read round-trips.
        #[arg(long, default_value_t = 256)]
        requests: usize,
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
pub fn dispatch(cli: Cli) -> Result<()> {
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
        } => crate::cli_daemon::cmd_start(&pool, &device, scan_dir, socket),
        Command::Stop { pool, socket } => {
            crate::cli_control::cmd_stop(&resolve_socket(&pool, socket))
        }
        Command::Status {
            pool,
            scan_dir,
            socket,
        } => match pool {
            Some(pool) => crate::cli_control::cmd_status_pool(&resolve_socket(&pool, socket)),
            None => crate::cli_control::cmd_status_offline(scan_dir),
        },
        Command::Fail { pool, disk, socket } => {
            crate::cli_control::cmd_fail(&resolve_socket(&pool, socket), &disk)
        }
        Command::Replace {
            pool,
            old,
            new,
            socket,
        } => crate::cli_control::cmd_replace(&resolve_socket(&pool, socket), &old, &new),
        Command::Scrub { pool, socket } => {
            crate::cli_control::cmd_scrub(&resolve_socket(&pool, socket))
        }
        Command::Add {
            pool,
            data,
            device,
            scan_dir,
        } => crate::cli_offline::cmd_add(&pool, &data, &device, scan_dir),
        Command::Remove {
            pool,
            disk,
            device,
            scan_dir,
        } => crate::cli_offline::cmd_remove(&pool, &disk, &device, scan_dir),
        Command::TestRamdisk { action } => crate::cli_test::cmd_test_ramdisk(action),
        Command::TestPassthrough { action } => crate::cli_test::cmd_test_passthrough(action),
        Command::SpikeCoordinator { file, requests } => {
            crate::cli_test::cmd_spike_coordinator(&file, requests)
        }
    }
}

// ---- socket-path convention ----------------------------------------------

/// The socket a NEW daemon for `pool` should bind: `/run/ferraid/<pool>.sock`
/// when that directory can be created and written (root), else
/// `/tmp/ferraid-<pool>.sock`.
pub fn default_socket(pool: &str) -> PathBuf {
    let dir = Path::new("/run/ferraid");
    if std::fs::create_dir_all(dir).is_ok() {
        let probe = dir.join(format!(".sockcheck-{}", std::process::id()));
        if std::fs::File::create(&probe).is_ok() {
            let _ = std::fs::remove_file(&probe);
            return dir.join(format!("{pool}.sock"));
        }
    }
    PathBuf::from(format!("/tmp/ferraid-{pool}.sock"))
}

/// The socket a CLIENT command should talk to: an explicit `--socket` wins;
/// otherwise whichever conventional path exists, falling back to the same
/// default a new daemon would pick (so error messages point at it).
pub fn resolve_socket(pool: &str, explicit: Option<PathBuf>) -> PathBuf {
    if let Some(s) = explicit {
        return s;
    }
    let run = PathBuf::from(format!("/run/ferraid/{pool}.sock"));
    if run.exists() {
        return run;
    }
    let tmp = PathBuf::from(format!("/tmp/ferraid-{pool}.sock"));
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

// ---- name-or-guid-prefix parsing -------------------------------------------

/// Resolve a `--disk`/`--old` member spec against the config: a member NAME
/// first, then an unambiguous member-GUID hex prefix (>= 8 hex characters).
/// Shared by the daemon-side RPC handlers and the offline verbs.
pub fn resolve_member_spec(meta: &ArrayMeta, spec: &str) -> Result<MemberMeta, String> {
    if let Some(m) = meta.members.iter().find(|m| m.name == spec) {
        return Ok(m.clone());
    }
    let lower = spec.to_ascii_lowercase();
    if lower.len() < 8 || lower.len() > 64 || !lower.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(format!(
            "no member named '{spec}' (to address by GUID, give at least 8 hex characters \
             of its prefix)"
        ));
    }
    let hits: Vec<&MemberMeta> = meta
        .members
        .iter()
        .filter(|m| m.guid.to_hex().starts_with(&lower))
        .collect();
    match hits.len() {
        1 => Ok(hits[0].clone()),
        0 => Err(format!("no member with name or guid prefix '{spec}'")),
        n => Err(format!(
            "guid prefix '{spec}' is ambiguous ({n} members match); give more characters"
        )),
    }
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
    use ferraid_common::meta::Guid;

    fn guid(seed: u8) -> Guid {
        Guid([seed; 32])
    }

    fn meta() -> ArrayMeta {
        ArrayMeta {
            array_guid: guid(0xAA),
            array_name: "tank".into(),
            granule_size: 4096,
            region_size: 16384,
            members: vec![
                MemberMeta {
                    guid: guid(0x11),
                    name: "d0".into(),
                    role: MemberRole::Data,
                    state: MemberState::Ok,
                },
                MemberMeta {
                    guid: guid(0x12),
                    name: "d1".into(),
                    role: MemberRole::Data,
                    state: MemberState::Ok,
                },
                MemberMeta {
                    guid: guid(0x21),
                    name: "p0".into(),
                    role: MemberRole::Parity,
                    state: MemberState::Ok,
                },
            ],
            replacements: vec![],
        }
    }

    #[test]
    fn spec_resolves_name_first_then_guid_prefix() {
        let m = meta();
        assert_eq!(resolve_member_spec(&m, "d1").unwrap().name, "d1");
        // 8-hex prefix of 0x11 repeated.
        assert_eq!(resolve_member_spec(&m, "11111111").unwrap().name, "d0");
        // Case-insensitive, longer prefix.
        assert_eq!(resolve_member_spec(&m, "212121212121").unwrap().name, "p0");
    }

    #[test]
    fn spec_rejects_short_ambiguous_and_unknown() {
        let m = meta();
        // Too short to be a guid prefix.
        assert!(resolve_member_spec(&m, "1111").is_err());
        // Ambiguous: 0x11... and 0x12... share the "1" nibble start, but an
        // 8-char prefix "11121112" matches nothing.
        assert!(resolve_member_spec(&m, "11121112").is_err());
        // Unknown name / non-hex.
        assert!(resolve_member_spec(&m, "nope").is_err());
        // A name wins even if it could parse as hex: add a member literally
        // named like a prefix of another's guid.
        let mut m2 = m.clone();
        m2.members.push(MemberMeta {
            guid: guid(0x33),
            name: "11111111".into(),
            role: MemberRole::Data,
            state: MemberState::Ok,
        });
        assert_eq!(
            resolve_member_spec(&m2, "11111111").unwrap().guid,
            guid(0x33)
        );
    }
}
