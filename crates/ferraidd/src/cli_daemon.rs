//! `start`: assemble the pool (by scan or explicit devices), bring the RPC
//! server up IMMEDIATELY (status/ping answer while crash recovery — possibly
//! a multi-hour initial sync — is still running), then create the vdevs and
//! serve until a signal or a `stop` request arrives.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use anyhow::Result;
use ferraid_common::array::OpKind;
use ferraid_common::rpc::{RpcRequest, RpcResponse, StatusInfo, VdevInfo};
use ferraid_common::status::ArrayStatus;

use crate::cli::{default_socket, locate_pool_devices};
use crate::{array_target, coordinator, ipc};

/// Count of INT/TERM signals received. The first begins a clean stop; the
/// handler prints an acknowledgment for every one, and once the count reaches
/// [`FORCE_QUIT_AFTER`] it force-exits — so a stop wedged on a dead member's
/// IO (the two unbounded joins in `ArrayHandle::stop`) can always be killed
/// from the same terminal without a separate `kill -9`.
static SIGNAL_COUNT: AtomicUsize = AtomicUsize::new(0);

/// Repeated INT/TERM presses that force an immediate `_exit`. The first press
/// starts the graceful stop; this many *total* presses hard-exit.
const FORCE_QUIT_AFTER: usize = 3;

/// True once at least one INT/TERM has been received (the graceful-stop flag).
fn signalled() -> bool {
    SIGNAL_COUNT.load(Ordering::Relaxed) > 0
}

extern "C" fn on_signal(_sig: libc::c_int) {
    // Async-signal-safe only: an atomic add, `write(2)` of a static string,
    // and `_exit(2)`. No allocation, no locks, no `println!`.
    let n = SIGNAL_COUNT.fetch_add(1, Ordering::SeqCst) + 1;
    let msg: &[u8] = if n == 1 {
        b"\nreceived signal; stopping cleanly (press Ctrl-C again to force-quit)...\n"
    } else if n < FORCE_QUIT_AFTER {
        b"\nstill stopping; press Ctrl-C again to force-quit (dirty regions recover on the next start)...\n"
    } else {
        b"\nforce-quitting (recovery resumes on the next start)\n"
    };
    unsafe {
        libc::write(2, msg.as_ptr() as *const libc::c_void, msg.len());
        if n >= FORCE_QUIT_AFTER {
            libc::_exit(130);
        }
    }
}

fn install_signal_handlers() {
    // Safety: installing an async-signal-safe handler (atomic add + write +
    // _exit only).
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

/// Wrap the shared [`ArrayStatus`] document in the wire `StatusInfo`,
/// adding the process/OS facts only this daemon knows: its version and
/// uptime, the published vdev list (empty while recovery still runs — the
/// ublk devices are created only afterwards), and the vdevs' best-effort
/// mountpoints.
fn status_info(status: ArrayStatus, vdevs: &[VdevInfo], uptime_secs: u64) -> StatusInfo {
    StatusInfo {
        version: env!("CARGO_PKG_VERSION").to_string(),
        uptime_secs,
        status,
        vdev_mounts: vdev_mountpoints(vdevs),
        vdevs: vdevs.to_vec(),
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
    allow_degraded: bool,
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
    let boot = coordinator::spawn(devices, allow_degraded)?;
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
    let stopping = Arc::new(AtomicBool::new(false));
    // Published vdev list: empty until recovery completes and the ublk
    // devices exist; the RPC server serves status meanwhile.
    let vdev_infos: Arc<Mutex<Vec<VdevInfo>>> = Arc::new(Mutex::new(Vec::new()));

    let daemon_started = std::time::Instant::now();
    let server = {
        let coord = boot.handle.clone();
        let stop = stop_requested.clone();
        let stopping = stopping.clone();
        let vdev_infos = vdev_infos.clone();
        ipc::serve(&socket, move |req| match req {
            RpcRequest::Ping => RpcResponse::Pong,
            RpcRequest::Stop => {
                stop.store(true, Ordering::Release);
                stopping.store(true, Ordering::Release);
                RpcResponse::Stopping
            }
            _ if stopping.load(Ordering::Acquire) => RpcResponse::Error {
                message: "daemon is stopping".into(),
            },
            RpcRequest::Status => match coord.status() {
                Ok(status) => {
                    let vdevs = vdev_infos.lock().unwrap().clone();
                    RpcResponse::Status(status_info(
                        status,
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
        })?
    };
    println!("control socket: {}", socket.display());

    // Wait out recovery (possibly a long initial/post-grow parity sync),
    // reporting progress; Ctrl-C or a `stop` request aborts cleanly (the
    // recovery driver bails between steps and resumes on the next start).
    if let Ok(snap) = boot.handle.status()
        && let Some(op) = snap.op(OpKind::Recovery)
    {
        // total == 0 is the pre-first-step placeholder (the driver hasn't
        // sized the dirty-region work list yet).
        let extent = if op.progress.total > 0 {
            format!(
                "{}/{} regions to sync",
                op.progress.cursor, op.progress.total
            )
        } else {
            "sizing the dirty-region work list".to_string()
        };
        println!(
            "recovery started: {extent} — reporting progress \
             (Ctrl-C stops cleanly; recovery resumes on the next start)"
        );
    }
    let mut reporter: Option<crate::render::ProgressReporter> = None;
    let outcome = loop {
        // On a TTY the reporter rewrites one line in place (1s polls); on a
        // pipe it prints the historical periodic "recovering: N/M regions"
        // lines (5s polls).
        let poll = if crate::render::stdout_is_tty() {
            Duration::from_secs(1)
        } else {
            Duration::from_secs(5)
        };
        match boot.waiter.wait_timeout(poll) {
            Some(Ok(outcome)) => break outcome,
            Some(Err(e)) => {
                stopping.store(true, Ordering::Release);
                abort_boot(boot);
                server.shutdown()?;
                let _ = std::fs::remove_file(&socket);
                return Err(e);
            }
            None => {
                if signalled() || stop_requested.load(Ordering::Relaxed) {
                    if let Some(r) = reporter.as_mut() {
                        r.finish();
                    }
                    println!("stopping during recovery...");
                    stopping.store(true, Ordering::Release);
                    abort_boot(boot);
                    server.shutdown()?;
                    let _ = std::fs::remove_file(&socket);
                    println!("stopped cleanly (recovery resumes on the next start)");
                    return Ok(());
                }
                if let Ok(snap) = boot.handle.status()
                    && let Some(op) = snap.op(OpKind::Recovery)
                {
                    reporter
                        .get_or_insert_with(|| {
                            crate::render::ProgressReporter::new("recovering", snap.region_size)
                        })
                        .update(op.progress);
                }
            }
        }
    };

    if let Some(r) = reporter.as_mut() {
        r.finish();
    }
    let handle = match array_target::attach_vdevs(boot, outcome) {
        Ok(h) => h,
        Err(e) => {
            stopping.store(true, Ordering::Release);
            let _ = server.shutdown();
            let _ = std::fs::remove_file(&socket);
            return Err(e);
        }
    };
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

    while !signalled() && !stop_requested.load(Ordering::Relaxed) {
        std::thread::sleep(std::time::Duration::from_millis(200));
    }

    // `ArrayHandle::stop` does two unbounded thread joins that wait for
    // in-flight IO to drain, which a dead/failed member can make slow — so say
    // so up front. The stop stays force-quittable: another Ctrl-C hard-exits
    // (see `on_signal`), and unsettled regions recover on the next start. Each
    // teardown phase logs at info (`RUST_LOG=info`) to pinpoint a slow stop.
    println!("stopping... (draining in-flight IO; press Ctrl-C again to force-quit)");
    // Keep the IPC server alive (answering Ping while refusing mutating RPCs)
    // until `handle.stop()` has ACTUALLY drained ublk queues, settled parity,
    // and joined the coordinator — so `ferraidd stop` only sees Ping fail and
    // returns once the daemon has truly released the pool and member locks.
    stopping.store(true, Ordering::Release);
    let stop_res = handle.stop();
    let srv_res = server.shutdown();
    let _ = std::fs::remove_file(&socket);
    stop_res?;
    srv_res?;
    println!("stopped cleanly");
    Ok(())
}
