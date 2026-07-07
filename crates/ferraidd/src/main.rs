use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use clap::{Parser, Subcommand};
use ferraid_common::array::DiskHealth;
use ferraid_common::blocksum::DiskRef;
use ferraid_common::config::ArrayConfig;
use ferraid_common::rpc::{
    ArrayStats, MemberHealth, RebuildInfo, RpcRequest, RpcResponse, StatusInfo, VdevInfo,
};
use ferraidd::passthrough::{PassthroughConfig, PassthroughDevice};
use ferraidd::ramdisk::{RamdiskConfig, RamdiskDevice};
use ferraidd::{array_target, create_cmd, ipc};

#[derive(Parser)]
#[command(name = "ferraidd", about = "Ferraid storage daemon")]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Initialize a new array: format the SSD metadata stores. Writes
    /// nothing to data disks.
    Create {
        #[arg(long)]
        config: PathBuf,
    },
    /// Assemble and serve the array (runs crash recovery first).
    Start {
        #[arg(long)]
        config: PathBuf,
    },
    /// Ask a running daemon to stop cleanly.
    Stop {
        #[arg(long)]
        config: PathBuf,
    },
    /// Print a running daemon's status.
    Status {
        #[arg(long)]
        config: PathBuf,
    },
    /// Administratively fail a member disk (by its config name).
    Fail {
        #[arg(long)]
        config: PathBuf,
        #[arg(long)]
        disk: String,
    },
    /// Replace a failed member disk with a fresh backing device and rebuild.
    Replace {
        #[arg(long)]
        config: PathBuf,
        #[arg(long)]
        disk: String,
        #[arg(long)]
        path: PathBuf,
    },
    /// Run a full scrub pass (blocks until it completes, prints the report).
    Scrub {
        #[arg(long)]
        config: PathBuf,
    },
    /// Generate a fresh array UUID (for writing configs by hand).
    GenUuid,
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
enum TestRamdiskAction {
    /// Create a ramdisk and block until stdin is closed.
    Create {
        /// Size in megabytes.
        #[arg(long, default_value_t = 32)]
        size_mb: u64,
    },
}

#[derive(Subcommand)]
enum TestPassthroughAction {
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

static SIGNALLED: AtomicBool = AtomicBool::new(false);

extern "C" fn on_signal(_sig: libc::c_int) {
    SIGNALLED.store(true, Ordering::Relaxed);
}

fn install_signal_handlers() {
    // Safety: installing an async-signal-safe handler that only stores an
    // atomic flag.
    unsafe {
        libc::signal(libc::SIGINT, on_signal as *const () as libc::sighandler_t);
        libc::signal(libc::SIGTERM, on_signal as *const () as libc::sighandler_t);
    }
}

fn cmd_create(config: &Path) -> anyhow::Result<()> {
    let report = create_cmd::create_array(config)?;
    println!("array created:");
    for (name, bytes) in &report.data_disks {
        println!("  data disk {name}: {bytes} bytes (untouched)");
    }
    println!("  parity cover: {} bytes", report.parity_cover);
    println!("  blocksum store: {} bytes", report.blocksum_bytes);
    println!("  intent log: {} bytes", report.intent_bytes);
    Ok(())
}

fn cmd_start(config_path: &Path) -> anyhow::Result<()> {
    let cfg = ArrayConfig::load(config_path)?;
    cfg.validate()
        .map_err(|e| anyhow::anyhow!("invalid config: {e}"))?;

    let handle = array_target::start_array(&cfg)?;
    println!(
        "array '{}' online (recovery: clean={} regions={})",
        cfg.array_name, handle.was_clean, handle.recovered_regions
    );
    for v in handle.vdevs() {
        println!(
            "  {} -> {} ({} bytes)",
            v.name,
            v.bdev_path.display(),
            v.size_bytes
        );
    }

    install_signal_handlers();
    let stop_requested = Arc::new(AtomicBool::new(false));

    // Map config disk names <-> DiskRef by role/position so admin RPCs can
    // resolve a friendly name and status can label members.
    let name_to_ref: HashMap<String, DiskRef> = disk_name_map(&cfg);
    let ref_to_name: HashMap<DiskRef, String> =
        name_to_ref.iter().map(|(n, &d)| (d, n.clone())).collect();

    let server = {
        let coord = handle.coord().clone();
        let stop = stop_requested.clone();
        let array_name = cfg.array_name.clone();
        let uuid = cfg.array_uuid.clone();
        let vdevs: Vec<VdevInfo> = handle
            .vdevs()
            .iter()
            .map(|v| VdevInfo {
                name: v.name.clone(),
                bdev_path: v.bdev_path.display().to_string(),
                size_bytes: v.size_bytes,
            })
            .collect();
        ipc::serve(&cfg.control_socket, move |req| match req {
            RpcRequest::Ping => RpcResponse::Pong,
            RpcRequest::Status => match coord.status() {
                Ok(snap) => {
                    let members = snap
                        .health
                        .iter()
                        .map(|&(dref, h)| MemberHealth {
                            name: ref_to_name
                                .get(&dref)
                                .cloned()
                                .unwrap_or_else(|| format!("{dref:?}")),
                            role: disk_role(dref).to_string(),
                            health: health_str(h).to_string(),
                        })
                        .collect();
                    let rebuild = snap.rebuild.map(|(c, t)| RebuildInfo {
                        cursor_granules: c,
                        total_granules: t,
                    });
                    RpcResponse::Status(StatusInfo {
                        version: env!("CARGO_PKG_VERSION").to_string(),
                        array_name: array_name.clone(),
                        uuid: uuid.clone(),
                        state: state_from_health(&snap.health),
                        vdevs: vdevs.clone(),
                        dirty_regions: snap.dirty_regions,
                        stats: ArrayStats {
                            reads: snap.stats.reads,
                            writes: snap.stats.writes,
                            verify_failures: snap.stats.verify_failures,
                            degraded_reads: snap.stats.degraded_reads,
                            reconstructed_granules: snap.stats.reconstructed_granules,
                            disks_failed: snap.stats.disks_failed,
                        },
                        members,
                        rebuild,
                    })
                }
                Err(e) => RpcResponse::Error {
                    message: format!("{e:#}"),
                },
            },
            RpcRequest::Fail { disk } => match name_to_ref.get(&disk) {
                Some(&dref) => match coord.fail(dref) {
                    Ok(()) => RpcResponse::Ok,
                    Err(e) => RpcResponse::Error {
                        message: format!("{e:#}"),
                    },
                },
                None => RpcResponse::Error {
                    message: format!("no such disk: {disk}"),
                },
            },
            RpcRequest::Replace { disk, path } => match name_to_ref.get(&disk) {
                Some(&dref) => match coord.replace(dref, PathBuf::from(&path)) {
                    Ok(()) => RpcResponse::Ok,
                    Err(e) => RpcResponse::Error {
                        message: format!("{e:#}"),
                    },
                },
                None => RpcResponse::Error {
                    message: format!("no such disk: {disk}"),
                },
            },
            // Blocks the single control connection until the scrub finishes —
            // intentional (the CLI `scrub` command waits for the report).
            RpcRequest::Scrub => match coord.scrub() {
                Ok(summary) => RpcResponse::ScrubDone(summary),
                Err(e) => RpcResponse::Error {
                    message: format!("{e:#}"),
                },
            },
            RpcRequest::Stop => {
                stop.store(true, Ordering::Relaxed);
                RpcResponse::Stopping
            }
        })?
    };

    while !SIGNALLED.load(Ordering::Relaxed) && !stop_requested.load(Ordering::Relaxed) {
        std::thread::sleep(std::time::Duration::from_millis(200));
    }

    println!("stopping...");
    server.shutdown()?;
    handle.stop()?;
    let _ = std::fs::remove_file(&cfg.control_socket);
    println!("stopped cleanly");
    Ok(())
}

fn cmd_stop(config_path: &Path) -> anyhow::Result<()> {
    let cfg = ArrayConfig::load(config_path)?;
    match ipc::request(&cfg.control_socket, &RpcRequest::Stop)? {
        RpcResponse::Stopping => {
            // Wait for the daemon to actually go away.
            for _ in 0..150 {
                if ipc::request(&cfg.control_socket, &RpcRequest::Ping).is_err() {
                    println!("stopped");
                    return Ok(());
                }
                std::thread::sleep(std::time::Duration::from_millis(200));
            }
            anyhow::bail!("daemon acknowledged stop but is still running");
        }
        other => anyhow::bail!("unexpected response: {other:?}"),
    }
}

fn cmd_status(config_path: &Path) -> anyhow::Result<()> {
    let cfg = ArrayConfig::load(config_path)?;
    match ipc::request(&cfg.control_socket, &RpcRequest::Status)? {
        RpcResponse::Status(info) => {
            println!("array:   {} ({})", info.array_name, info.uuid);
            println!("state:   {} (daemon v{})", info.state, info.version);
            println!("dirty:   {} intent regions", info.dirty_regions);
            println!(
                "io:      {} reads, {} writes, {} verify failures",
                info.stats.reads, info.stats.writes, info.stats.verify_failures
            );
            println!(
                "degrade: {} degraded reads, {} reconstructed granules, {} disks failed",
                info.stats.degraded_reads,
                info.stats.reconstructed_granules,
                info.stats.disks_failed
            );
            if let Some(r) = &info.rebuild {
                println!(
                    "rebuild: {}/{} granules",
                    r.cursor_granules, r.total_granules
                );
            }
            for m in &info.members {
                println!("  {} [{}] -> {}", m.name, m.role, m.health);
            }
            for v in &info.vdevs {
                println!("  {} -> {} ({} bytes)", v.name, v.bdev_path, v.size_bytes);
            }
            Ok(())
        }
        other => anyhow::bail!("unexpected response: {other:?}"),
    }
}

fn cmd_fail(config_path: &Path, disk: &str) -> anyhow::Result<()> {
    let cfg = ArrayConfig::load(config_path)?;
    match ipc::request(
        &cfg.control_socket,
        &RpcRequest::Fail {
            disk: disk.to_string(),
        },
    )? {
        RpcResponse::Ok => {
            println!("disk {disk} marked failed");
            Ok(())
        }
        RpcResponse::Error { message } => anyhow::bail!("{message}"),
        other => anyhow::bail!("unexpected response: {other:?}"),
    }
}

fn cmd_replace(config_path: &Path, disk: &str, path: &Path) -> anyhow::Result<()> {
    let cfg = ArrayConfig::load(config_path)?;
    match ipc::request(
        &cfg.control_socket,
        &RpcRequest::Replace {
            disk: disk.to_string(),
            path: path.display().to_string(),
        },
    )? {
        RpcResponse::Ok => {
            println!(
                "disk {disk} replaced with {}; rebuild started (poll `status`)",
                path.display()
            );
            Ok(())
        }
        RpcResponse::Error { message } => anyhow::bail!("{message}"),
        other => anyhow::bail!("unexpected response: {other:?}"),
    }
}

fn cmd_scrub(config_path: &Path) -> anyhow::Result<()> {
    let cfg = ArrayConfig::load(config_path)?;
    // A scrub can run for a long time; the daemon replies only when it is done,
    // so wait without a read deadline.
    match ipc::request_timeout(&cfg.control_socket, &RpcRequest::Scrub, None)? {
        RpcResponse::ScrubDone(s) => {
            println!("scrub complete:");
            println!("  total granules:    {}", s.total_granules);
            println!("  clean:             {}", s.clean);
            println!("  adopted hashes:    {}", s.adopted);
            println!("  repaired data:     {}", s.repaired_data);
            println!("  repaired parity:   {}", s.repaired_parity);
            println!("  unrecoverable:     {}", s.unrecoverable);
            if s.unrecoverable > 0 {
                anyhow::bail!("{} stripe(s) unrecoverable", s.unrecoverable);
            }
            Ok(())
        }
        RpcResponse::Error { message } => anyhow::bail!("{message}"),
        other => anyhow::bail!("unexpected response: {other:?}"),
    }
}

/// Map every config disk name to its `DiskRef` by role and position.
fn disk_name_map(cfg: &ArrayConfig) -> HashMap<String, DiskRef> {
    let mut m = HashMap::new();
    for (i, d) in cfg.data_disks.iter().enumerate() {
        m.insert(d.name.clone(), DiskRef::Data(i as u32));
    }
    for (j, d) in cfg.parity_disks.iter().enumerate() {
        m.insert(d.name.clone(), DiskRef::Parity(j as u32));
    }
    m
}

fn disk_role(d: DiskRef) -> &'static str {
    match d {
        DiskRef::Data(_) => "data",
        DiskRef::Parity(_) => "parity",
    }
}

fn health_str(h: DiskHealth) -> &'static str {
    match h {
        DiskHealth::Healthy => "healthy",
        DiskHealth::Failed => "failed",
        DiskHealth::Rebuilding => "rebuilding",
    }
}

/// Summarize per-member health into one array-level state word.
fn state_from_health(health: &[(DiskRef, DiskHealth)]) -> String {
    if health.iter().any(|&(_, h)| h == DiskHealth::Failed) {
        "degraded".to_string()
    } else if health.iter().any(|&(_, h)| h == DiskHealth::Rebuilding) {
        "rebuilding".to_string()
    } else {
        "healthy".to_string()
    }
}

fn wait_for_stdin_then<F: FnOnce() -> anyhow::Result<()>>(shutdown: F) -> anyhow::Result<()> {
    eprintln!("press enter to shut down...");
    let mut buf = String::new();
    let _ = std::io::stdin().read_line(&mut buf);
    shutdown()
}

fn main() -> anyhow::Result<()> {
    env_logger::builder()
        .format_target(false)
        .format_timestamp(None)
        .init();

    let cli = Cli::parse();

    match cli.command {
        Command::Create { config } => cmd_create(&config)?,
        Command::Start { config } => cmd_start(&config)?,
        Command::Stop { config } => cmd_stop(&config)?,
        Command::Status { config } => cmd_status(&config)?,
        Command::Fail { config, disk } => cmd_fail(&config, &disk)?,
        Command::Replace { config, disk, path } => cmd_replace(&config, &disk, &path)?,
        Command::Scrub { config } => cmd_scrub(&config)?,
        Command::GenUuid => println!("{}", create_cmd::generate_uuid()),
        Command::TestRamdisk { action } => match action {
            TestRamdiskAction::Create { size_mb } => {
                let config = RamdiskConfig { size_mb };
                let dev = RamdiskDevice::create(&config)?;
                eprintln!(
                    "ramdisk online: dev_id={} path={}",
                    dev.dev_id(),
                    dev.bdev_path().display()
                );
                wait_for_stdin_then(|| dev.shutdown())?;
            }
        },
        Command::TestPassthrough { action } => match action {
            TestPassthroughAction::Create {
                file,
                size_mb,
                buffered,
            } => {
                if !file.exists() {
                    let f = std::fs::File::create(&file)?;
                    f.set_len(size_mb << 20)?;
                }
                let mut config = PassthroughConfig::new(&file);
                config.direct_io = !buffered;
                let dev = PassthroughDevice::create(&config)?;
                eprintln!(
                    "passthrough online: dev_id={} path={} backing={}",
                    dev.dev_id(),
                    dev.bdev_path().display(),
                    file.display()
                );
                wait_for_stdin_then(|| dev.shutdown())?;
            }
        },
        Command::SpikeCoordinator { file, requests } => {
            let stats = ferraidd::coordinator_spike::run_spike(&file, requests)?;
            println!(
                "spike PASS: writes={} reads={} verified={}",
                stats.writes, stats.reads, stats.verified
            );
        }
    }

    Ok(())
}
