//! `start`: assemble the pool (by scan or explicit devices), bring the RPC
//! server up IMMEDIATELY (status/ping answer while crash recovery — possibly
//! a multi-hour initial sync — is still running), then create the vdevs and
//! serve until a signal or a `stop` request arrives.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use anyhow::Result;
use ferraid_common::array::DiskHealth;
use ferraid_common::disk_ref::DiskRef;
use ferraid_common::rpc::{
    ArrayStats, MemberHealth, OpInfo, RebuildInfo, RpcRequest, RpcResponse, ScrubInfo, StatusInfo,
    VdevInfo,
};

use crate::cli::{default_socket, locate_pool_devices};
use crate::coordinator::StatusSnapshot;
use crate::{array_target, coordinator, ipc, member_format};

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

/// Project a coordinator status snapshot onto the wire `StatusInfo`.
/// `vdevs` is the published vdev list — empty while recovery still runs
/// (the ublk devices are created only afterwards).
fn status_info(snap: &StatusSnapshot, vdevs: &[VdevInfo], uptime_secs: u64) -> StatusInfo {
    // Join each config member with the core's RAM health by the `DiskRef`
    // the coordinator snapshot attached (derived once from the document via
    // `ArrayMeta::members_with_refs` — never re-derived here).
    let members = snap
        .members
        .iter()
        .map(|m| {
            let health = snap
                .health
                .iter()
                .find(|(d, _)| *d == m.dref)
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
    // The unified in-flight operations list (recovery and a post-add resync
    // are the same mechanism — both report as "recovery").
    let mut ops = Vec::new();
    if let Some((c, t)) = snap.recovery {
        ops.push(OpInfo {
            kind: "recovery".to_string(),
            cursor: c,
            total: t,
        });
    }
    if let Some((c, t)) = snap.rebuild {
        ops.push(OpInfo {
            kind: "rebuild".to_string(),
            cursor: c,
            total: t,
        });
    }
    if let Some((c, t)) = snap.scrub {
        ops.push(OpInfo {
            kind: "scrub".to_string(),
            cursor: c,
            total: t,
        });
    }
    let state = if snap.recovery.is_some() {
        "recovering".to_string()
    } else {
        state_from_health(&snap.health)
    };
    StatusInfo {
        version: env!("CARGO_PKG_VERSION").to_string(),
        array_name: snap.array_name.clone(),
        uuid: member_format::hex16(snap.array_guid.uuid16()),
        state,
        vdev_mounts: vdev_mountpoints(vdevs),
        vdevs: vdevs.to_vec(),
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
        scrub: snap.scrub.map(|(c, t)| ScrubInfo {
            cursor_granules: c,
            total_granules: t,
        }),
        last_scrub: snap.last_scrub,
        ops,
        last_rebuild: snap.last_rebuild.clone(),
        last_recovery: snap.last_recovery,
        uptime_secs,
        granule_size: snap.granule_size,
        region_size: snap.region_size,
        parity_cover_bytes: snap.parity_cover,
    }
}

/// Stop a coordinator whose vdevs were never created (recovery still
/// running or failed): no settle — the dirty regions stay marked and the
/// next start's recovery redoes them.
fn abort_boot(boot: coordinator::CoordinatorBoot) {
    boot.handle.shutdown();
    match boot.join.join() {
        Ok(Ok(())) => {}
        Ok(Err(e)) => log::error!("coordinator exited with error: {e:#}"),
        Err(_) => log::error!("coordinator panicked"),
    }
}

pub fn cmd_start(
    pool: &str,
    devices: &[PathBuf],
    scan_dir: Option<PathBuf>,
    socket: Option<PathBuf>,
) -> Result<()> {
    // Refuse a SECOND daemon for a pool that is already being served. A live
    // daemon holds the member disks open read-write; a second `start` would
    // open them again from another process (a double-mount-class corruption
    // hazard) and, once past assembly, `ipc::serve` would try to steal the
    // running daemon's control socket. Probe BEFORE opening any disk — the
    // same Ping-based liveness check `add`/`remove` use to stay offline-only,
    // over the pool's conventional sockets plus any explicit `--socket`. (Note
    // `ipc::serve` re-checks the socket itself as a backstop; this earlier gate
    // is what protects the member disks, since assembly opens them first.)
    let extra: Vec<&Path> = socket.as_deref().into_iter().collect();
    if let Some(sock) = crate::pool_admin::pool_daemon_running(pool, &extra) {
        anyhow::bail!(
            "pool '{pool}' is already being served by a running daemon (control socket {}); \
             stop it first",
            sock.display()
        );
    }

    let devices = locate_pool_devices(pool, devices, scan_dir)?;
    let boot = coordinator::spawn(devices)?;
    if boot.meta.array_name != pool {
        // Explicit --device paths can point anywhere; keep pool addressing
        // honest (the socket convention keys off the name).
        let found = boot.meta.array_name.clone();
        abort_boot(boot);
        anyhow::bail!("the given devices belong to pool '{found}', not '{pool}'");
    }
    let array_name = boot.meta.array_name.clone();
    let array_guid = boot.meta.array_guid;
    let socket = socket.unwrap_or_else(|| default_socket(&array_name));

    install_signal_handlers();
    let stop_requested = Arc::new(AtomicBool::new(false));
    // Published vdev list: empty until recovery completes and the ublk
    // devices exist; the RPC server serves status meanwhile.
    let vdev_infos: Arc<Mutex<Vec<VdevInfo>>> = Arc::new(Mutex::new(Vec::new()));

    let daemon_started = std::time::Instant::now();
    let server = {
        let coord = boot.handle.clone();
        let stop = stop_requested.clone();
        let vdev_infos = vdev_infos.clone();
        ipc::serve(&socket, move |req| match req {
            RpcRequest::Ping => RpcResponse::Pong,
            RpcRequest::Status => match coord.status() {
                Ok(snap) => {
                    let vdevs = vdev_infos.lock().unwrap().clone();
                    RpcResponse::Status(status_info(
                        &snap,
                        &vdevs,
                        daemon_started.elapsed().as_secs(),
                    ))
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
            RpcRequest::Reattach { disk } => match coord.reattach(disk) {
                Ok(()) => RpcResponse::Ok,
                Err(e) => RpcResponse::Error {
                    message: format!("{e:#}"),
                },
            },
            // Replies as soon as the scrub is accepted; the CLI polls
            // `Status` (scrub/last_scrub) for progress and the outcome.
            RpcRequest::Scrub => match coord.scrub() {
                Ok(()) => RpcResponse::Ok,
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

    // Wait out recovery (possibly a long initial/post-grow parity sync),
    // reporting progress; Ctrl-C or a `stop` request aborts cleanly (the
    // recovery driver bails between steps and resumes on the next start).
    if let Ok(snap) = boot.handle.status()
        && let Some((done, total)) = snap.recovery
    {
        println!(
            "recovery started: {done}/{total} regions to sync — reporting progress every 5s \
             (Ctrl-C stops cleanly; recovery resumes on the next start)"
        );
    }
    let outcome = loop {
        match boot.waiter.wait_timeout(Duration::from_secs(5)) {
            Some(Ok(outcome)) => break outcome,
            Some(Err(e)) => {
                server.shutdown()?;
                abort_boot(boot);
                let _ = std::fs::remove_file(&socket);
                return Err(e);
            }
            None => {
                if SIGNALLED.load(Ordering::Relaxed) || stop_requested.load(Ordering::Relaxed) {
                    println!("stopping during recovery...");
                    server.shutdown()?;
                    abort_boot(boot);
                    let _ = std::fs::remove_file(&socket);
                    println!("stopped cleanly (recovery resumes on the next start)");
                    return Ok(());
                }
                if let Ok(snap) = boot.handle.status()
                    && let Some((done, total)) = snap.recovery
                {
                    let pct = (done * 100).checked_div(total).unwrap_or(100);
                    println!("recovering: {done}/{total} regions ({pct}%)");
                }
            }
        }
    };

    let handle = array_target::attach_vdevs(boot, outcome)?;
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
    // The parity members have no device node but operators should still see
    // the full roster the daemon is serving.
    if let Ok(snap) = handle.status() {
        for m in &snap.members {
            if m.role == ferraid_common::meta::MemberRole::Parity {
                let at = if m.dev_path.is_empty() {
                    String::new()
                } else {
                    format!(" at {}", m.dev_path)
                };
                println!("  {} -> (parity, daemon-internal){at}", m.name);
            }
        }
    }
    *vdev_infos.lock().unwrap() = handle
        .vdevs()
        .iter()
        .map(|v| VdevInfo {
            name: v.name.clone(),
            bdev_path: v.bdev_path.display().to_string(),
            size_bytes: v.size_bytes,
        })
        .collect();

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
