//! `start`: assemble the pool (by scan or explicit devices), serve its
//! vdevs, and run the control-socket RPC server until a signal or a `stop`
//! request arrives.

use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use anyhow::Result;
use ferraid_common::array::DiskHealth;
use ferraid_common::disk_ref::DiskRef;
use ferraid_common::meta::MemberRole;
use ferraid_common::rpc::{
    ArrayStats, MemberHealth, RebuildInfo, RpcRequest, RpcResponse, StatusInfo, VdevInfo,
};

use crate::cli::{default_socket, locate_pool_devices};
use crate::{array_target, create_cmd, ipc};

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

/// Best-effort mountpoint per vdev from /proc/self/mounts (matched by the
/// device path; empty string = not mounted).
fn vdev_mountpoints(vdevs: &[VdevInfo]) -> Vec<String> {
    let mounts = std::fs::read_to_string("/proc/self/mounts").unwrap_or_default();
    vdevs
        .iter()
        .map(|v| {
            mounts
                .lines()
                .find_map(|line| {
                    let mut it = line.split_whitespace();
                    let dev = it.next()?;
                    let mnt = it.next()?;
                    (dev == v.bdev_path).then(|| mnt.to_string())
                })
                .unwrap_or_default()
        })
        .collect()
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

pub fn cmd_start(
    pool: &str,
    devices: &[PathBuf],
    scan_dir: Option<PathBuf>,
    socket: Option<PathBuf>,
) -> Result<()> {
    let devices = locate_pool_devices(pool, devices, scan_dir)?;
    let handle = array_target::start_array(&devices)?;
    if handle.meta.array_name != pool {
        // Explicit --device paths can point anywhere; keep pool addressing
        // honest (the socket convention keys off the name).
        let found = handle.meta.array_name.clone();
        drop(handle);
        anyhow::bail!("the given devices belong to pool '{found}', not '{pool}'");
    }
    let array_name = handle.meta.array_name.clone();
    let array_guid = handle.meta.array_guid;
    let socket = socket.unwrap_or_else(|| default_socket(&array_name));

    println!(
        "array '{}' online (guid {}, config seqno {}, recovery: clean={} regions={})",
        array_name, array_guid, handle.seqno, handle.was_clean, handle.recovered_regions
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

    let server = {
        let coord = handle.coord().clone();
        let stop = stop_requested.clone();
        let vdevs: Vec<VdevInfo> = handle
            .vdevs()
            .iter()
            .map(|v| VdevInfo {
                name: v.name.clone(),
                bdev_path: v.bdev_path.display().to_string(),
                size_bytes: v.size_bytes,
            })
            .collect();
        ipc::serve(&socket, move |req| match req {
            RpcRequest::Ping => RpcResponse::Pong,
            RpcRequest::Status => match coord.status() {
                Ok(snap) => {
                    // Zip the config members with the core's RAM health by
                    // role-local position.
                    let (mut di, mut pi) = (0u32, 0u32);
                    let members = snap
                        .members
                        .iter()
                        .map(|m| {
                            let dref = match m.role {
                                MemberRole::Data => {
                                    let r = DiskRef::Data(di);
                                    di += 1;
                                    r
                                }
                                MemberRole::Parity => {
                                    let r = DiskRef::Parity(pi);
                                    pi += 1;
                                    r
                                }
                            };
                            let health = snap
                                .health
                                .iter()
                                .find(|(d, _)| *d == dref)
                                .map(|&(_, h)| health_str(h))
                                .unwrap_or("unknown");
                            MemberHealth {
                                name: m.name.clone(),
                                role: crate::cli::role_str(m.role).to_string(),
                                health: health.to_string(),
                                guid: m.guid.to_hex(),
                                state: crate::cli::state_str(m.state).to_string(),
                                dev_path: m.dev_path.clone(),
                            }
                        })
                        .collect();
                    let rebuild = snap.rebuild.map(|(c, t)| RebuildInfo {
                        cursor_granules: c,
                        total_granules: t,
                    });
                    RpcResponse::Status(StatusInfo {
                        version: env!("CARGO_PKG_VERSION").to_string(),
                        array_name: snap.array_name.clone(),
                        uuid: create_cmd::hex16(snap.array_guid.uuid16()),
                        state: state_from_health(&snap.health),
                        vdev_mounts: vdev_mountpoints(&vdevs),
                        vdevs: vdevs.clone(),
                        dirty_regions: snap.dirty_regions,
                        stats: ArrayStats {
                            reads: snap.stats.reads,
                            writes: snap.stats.writes,
                            degraded_reads: snap.stats.degraded_reads,
                            reconstructed_granules: snap.stats.reconstructed_granules,
                            disks_failed: snap.stats.disks_failed,
                        },
                        members,
                        rebuild,
                        array_guid: snap.array_guid.to_hex(),
                        config_seqno: snap.seqno,
                    })
                }
                Err(e) => RpcResponse::Error {
                    message: format!("{e:#}"),
                },
            },
            RpcRequest::Fail { disk } => match coord.fail(disk) {
                Ok(()) => RpcResponse::Ok,
                Err(e) => RpcResponse::Error {
                    message: format!("{e:#}"),
                },
            },
            RpcRequest::Replace { disk, path } => match coord.replace(disk, PathBuf::from(&path)) {
                Ok(()) => RpcResponse::Ok,
                Err(e) => RpcResponse::Error {
                    message: format!("{e:#}"),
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
    println!("control socket: {}", socket.display());

    while !SIGNALLED.load(Ordering::Relaxed) && !stop_requested.load(Ordering::Relaxed) {
        std::thread::sleep(std::time::Duration::from_millis(200));
    }

    println!("stopping...");
    server.shutdown()?;
    handle.stop()?;
    let _ = std::fs::remove_file(&socket);
    println!("stopped cleanly");
    Ok(())
}
