//! `start`: assemble the pool (by scan or explicit devices across `TailAll`,
//! `ParityMeta`, and `OffArray`), bring the RPC server up IMMEDIATELY
//! (status/ping answer while crash recovery — possibly a multi-hour initial
//! sync — is still running), then create the vdevs and serve until a signal or
//! a `stop` request arrives.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use anyhow::Result;
use ferraid_common::array::{OffArrayIntentErrorPolicy, OpKind};
use ferraid_common::meta::MetadataMode;
use ferraid_common::rpc::{RpcRequest, RpcResponse, StatusInfo, VdevInfo};
use ferraid_common::status::ArrayStatus;

use crate::cli::{default_socket, locate_pool_devices};
use crate::coordinator::StartOptions;
use crate::discovery::ScanDirs;
use crate::discovery::identity_bind::BindPolicy;
use crate::host_config::{host_pools_dir, scan_host_configs};
use crate::pool_create::resolve_mirror_on_data_path;
use crate::{array_target, coordinator, ipc};

/// Arguments parsed by `ferraidd start`.
pub struct StartCmdArgs {
    pub pool: String,
    pub devices: Vec<PathBuf>,
    pub scan_dir: Option<PathBuf>,
    pub socket: Option<PathBuf>,
    pub allow_degraded: bool,
    pub read_only: bool,
    pub host_config_dir: Option<PathBuf>,
    pub meta_dir: Option<PathBuf>,
    pub allow_grown: bool,
    pub accept_fs_change: bool,
    pub allow_cloned_disk: bool,
    pub clean_flag_only: bool,
    pub config_mirror_on_data: Option<PathBuf>,
    pub offarray_policy: OffArrayIntentErrorPolicy,
}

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

pub fn cmd_start(args: StartCmdArgs) -> Result<()> {
    let pool = args.pool.as_str();

    // Refuse a SECOND daemon for a pool that is already being served BEFORE
    // opening any disk.
    let extra: Vec<&Path> = args.socket.as_deref().into_iter().collect();
    if let Some(sock) = crate::pool_admin::pool_daemon_running(pool, &extra) {
        anyhow::bail!(
            "pool '{pool}' is already being served by a running daemon (control socket {}); \
             stop it first",
            sock.display()
        );
    }

    // Check host configs so v2 pools (`ParityMeta` / `OffArray`) can resolve
    // their GUID (for `--config-mirror-on-data`) and scan without dropping
    // zero-touch data disks.
    let host_base = host_pools_dir(args.host_config_dir.as_deref());
    let matched_host = scan_host_configs(&host_base)
        .into_iter()
        .find(|(_, env)| {
            env.meta.array_name == pool || env.meta.array_guid.to_hex().eq_ignore_ascii_case(pool)
        })
        .map(|(_, env)| env);

    let extra_config_mirrors: Vec<PathBuf> = match (&args.config_mirror_on_data, &matched_host) {
        (Some(target), Some(env)) => vec![resolve_mirror_on_data_path(target, env.meta.array_guid)],
        (Some(target), None) => vec![target.clone()],
        (None, _) => Vec::new(),
    };

    let (devices, scan_dirs) = if !args.devices.is_empty() {
        (args.devices, None)
    } else if matched_host
        .as_ref()
        .is_some_and(|env| env.meta.metadata_mode != MetadataMode::TailAll)
    {
        // v2 pool (`ParityMeta` or `OffArray`): let `assemble_with_options`
        // scan all candidate devices (both anchored parity P2s and zero-touch
        // data/parity disks) using `scan_dirs` or default udev dirs.
        let sdirs = args.scan_dir.map(|d| ScanDirs {
            by_id: Some(d),
            by_partuuid: None,
            by_parttypeuuid: None,
        });
        (Vec::new(), sdirs)
    } else {
        // Legacy `TailAll` or foreign anchored pool discovered via scan_dir.
        let located = locate_pool_devices(pool, &[], args.scan_dir.clone())?;
        let sdirs = args.scan_dir.map(|d| ScanDirs {
            by_id: Some(d),
            by_partuuid: None,
            by_parttypeuuid: None,
        });
        (located, sdirs)
    };

    let start_opts = StartOptions {
        allow_degraded: args.allow_degraded,
        read_only: args.read_only,
        allow_foreign: false,
        trust_host_config: false,
        pool_hint: Some(args.pool.clone()),
        host_config_dir: args.host_config_dir,
        extra_config_mirrors,
        offarray_meta_dir: args.meta_dir,
        bind_policy: BindPolicy {
            allow_grown: args.allow_grown,
            accept_fs_change: args.accept_fs_change,
            allow_cloned_disk: args.allow_cloned_disk,
        },
        scan_dirs,
        offarray_policy: args.offarray_policy,
        clean_flag_only: args.clean_flag_only,
    };

    let boot = coordinator::spawn_with_options(devices, start_opts)?;
    if boot.meta.array_name != pool && !boot.meta.array_guid.to_hex().eq_ignore_ascii_case(pool) {
        let found = boot.meta.array_name.clone();
        abort_boot(boot);
        anyhow::bail!("the given devices belong to pool '{found}', not '{pool}'");
    }
    let array_name = boot.meta.array_name.clone();
    let array_guid = boot.meta.array_guid;
    let socket = args.socket.unwrap_or_else(|| default_socket(&array_name));

    install_signal_handlers();
    let stop_requested = Arc::new(AtomicBool::new(false));
    let stopping = Arc::new(AtomicBool::new(false));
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
            RpcRequest::Scrub => match coord.scrub() {
                Ok(()) => RpcResponse::Ok,
                Err(e) => RpcResponse::Error {
                    message: format!("{e:#}"),
                },
            },
        })?
    };
    println!("control socket: {}", socket.display());

    if let Ok(snap) = boot.handle.status()
        && let Some(op) = snap.op(OpKind::Recovery)
    {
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
    let ro_tag = if handle.read_only { " [READ-ONLY]" } else { "" };
    println!(
        "array '{}' online{ro_tag} (guid {}, config seqno {}, recovery: clean={} regions={})",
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
        if let Some(ref warn) = snap.config_redundancy_warning {
            println!("WARNING: {warn}");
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

    println!("stopping... (draining in-flight IO; press Ctrl-C again to force-quit)");
    stopping.store(true, Ordering::Release);
    let stop_res = handle.stop();
    let srv_res = server.shutdown();
    let _ = std::fs::remove_file(&socket);
    stop_res?;
    srv_res?;
    println!("stopped cleanly");
    Ok(())
}
