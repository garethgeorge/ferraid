//! `start`: assemble the pool (by scan or explicit devices across `TailAll`,
//! `ParityMeta`, and `OffArray`), bring the Protocol v2 `smol` RPC server up
//! IMMEDIATELY (status/ping/events/subscribe answer while crash recovery —
//! possibly a multi-hour initial sync — is still running), then create/recover
//! the ublk vdevs and serve until a signal or a mount-aware phased `stop`
//! request arrives.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use anyhow::Result;
use ferraid_common::array::{OffArrayIntentErrorPolicy, OpKind};
use ferraid_common::meta::MetadataMode;
use ferraid_common::rpc::{
    ConflictReason, RpcErrorCode, RpcRequest, RpcResponse, StopPhaseKind, StreamFrame,
};

use crate::cli::{default_socket, locate_pool_devices};
use crate::coordinator::{
    CoordHandle, CoordRpcError, ExecuteOutcome, StartOptions, SubscriberQueue,
    SubscriberRegistration,
};
use crate::discovery::ScanDirs;
use crate::discovery::identity_bind::BindPolicy;
use crate::host_config::{host_pools_dir, scan_host_configs};
use crate::ipc::{HandlerAction, IpcHandler};
use crate::peer_auth::{GroupPolicy, PeerAuth};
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

static SIGNAL_COUNT: AtomicUsize = AtomicUsize::new(0);
const FORCE_QUIT_AFTER: usize = 3;

fn signalled() -> bool {
    SIGNAL_COUNT.load(Ordering::Relaxed) > 0
}

extern "C" fn on_signal(_sig: libc::c_int) {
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
    unsafe {
        libc::signal(libc::SIGINT, on_signal as *const () as libc::sighandler_t);
        libc::signal(libc::SIGTERM, on_signal as *const () as libc::sighandler_t);
    }
}

fn abort_boot(boot: coordinator::CoordinatorBoot) {
    boot.handle.shutdown();
    match boot.join.join() {
        Ok(Ok(())) => {}
        Ok(Err(e)) => log::error!("coordinator exited with error: {e:#}"),
        Err(_) => log::error!("coordinator panicked"),
    }
}

fn map_coord_rpc_err(err: CoordRpcError) -> RpcResponse {
    match err {
        CoordRpcError::Conflict(reason) => RpcResponse::Conflict(reason),
        CoordRpcError::Error { code, message } => RpcResponse::Error { code, message },
    }
}

struct PoolIpcHandler {
    coord: CoordHandle,
    stop_requested: Arc<AtomicBool>,
    stopping: Arc<AtomicBool>,
    stop_streams: Arc<Mutex<Vec<smol::channel::Sender<StreamFrame>>>>,
    next_sub_id: AtomicU64,
}

impl PoolIpcHandler {
    fn broadcast_stop_frame(
        streams: &Mutex<Vec<smol::channel::Sender<StreamFrame>>>,
        frame: StreamFrame,
    ) {
        let mut guard = streams.lock().unwrap();
        guard.retain(|tx| tx.send_blocking(frame.clone()).is_ok());
    }

    fn close_stop_streams(streams: &Mutex<Vec<smol::channel::Sender<StreamFrame>>>) {
        streams.lock().unwrap().clear();
    }
}

impl IpcHandler for PoolIpcHandler {
    fn handle(&self, _peer: PeerAuth, req: RpcRequest) -> HandlerAction {
        match req {
            RpcRequest::Ping => HandlerAction::Reply(RpcResponse::Pong),
            RpcRequest::Stop { force, .. } => {
                if !force && let Ok(info) = self.coord.status_info() {
                    let mounted: Vec<_> = info
                        .vdevs
                        .into_iter()
                        .filter(|v| !v.mounts.is_empty())
                        .map(|v| (v.name, v.mounts))
                        .collect();
                    if !mounted.is_empty() {
                        return HandlerAction::Reply(RpcResponse::Conflict(
                            ConflictReason::MountedVdevs { vdevs: mounted },
                        ));
                    }
                }
                let (tx, rx) = smol::channel::bounded(16);
                self.stop_streams.lock().unwrap().push(tx);
                self.stop_requested.store(true, Ordering::Release);
                self.stopping.store(true, Ordering::Release);
                HandlerAction::StopStream { rx }
            }
            _ if self.stopping.load(Ordering::Acquire) => {
                HandlerAction::Reply(RpcResponse::Error {
                    code: RpcErrorCode::InvalidState,
                    message: "daemon is stopping".into(),
                })
            }
            RpcRequest::Status => match self.coord.status_info() {
                Ok(info) => HandlerAction::Reply(RpcResponse::Status(info)),
                Err(e) => HandlerAction::Reply(RpcResponse::Error {
                    code: RpcErrorCode::Internal,
                    message: format!("{e:#}"),
                }),
            },
            RpcRequest::Events { since_seq, limit } => match self.coord.events(since_seq, limit) {
                Ok((events, latest_seq)) => {
                    HandlerAction::Reply(RpcResponse::Events { events, latest_seq })
                }
                Err(e) => HandlerAction::Reply(RpcResponse::Error {
                    code: RpcErrorCode::Internal,
                    message: format!("{e:#}"),
                }),
            },
            RpcRequest::Subscribe {
                since_event_seq,
                metrics_interval_ms,
                status_interval_ms,
            } => {
                let sub_id = self.next_sub_id.fetch_add(1, Ordering::Relaxed) + 1;
                let queue = SubscriberQueue::new();
                self.coord.register_subscriber(SubscriberRegistration {
                    id: sub_id,
                    since_event_seq,
                    metrics_interval_ms,
                    status_interval_ms,
                    queue: queue.clone(),
                });
                HandlerAction::Stream { sub_id, queue }
            }
            RpcRequest::Scrub { verify_only } => {
                match self.coord.scrub_or_verify_rpc(verify_only) {
                    Ok(Ok(op)) => HandlerAction::Reply(RpcResponse::Accepted { job: Some(op) }),
                    Ok(Err(e)) => HandlerAction::Reply(map_coord_rpc_err(e)),
                    Err(e) => HandlerAction::Reply(RpcResponse::Error {
                        code: RpcErrorCode::Internal,
                        message: format!("{e:#}"),
                    }),
                }
            }
            RpcRequest::JobControl { op, action } => match self.coord.job_control_rpc(op, action) {
                Ok(Ok(())) => HandlerAction::Reply(RpcResponse::Ok),
                Ok(Err(e)) => HandlerAction::Reply(map_coord_rpc_err(e)),
                Err(e) => HandlerAction::Reply(RpcResponse::Error {
                    code: RpcErrorCode::Internal,
                    message: format!("{e:#}"),
                }),
            },
            RpcRequest::Plan { action } => match self.coord.plan_rpc(action) {
                Ok(Ok(plan)) => HandlerAction::Reply(RpcResponse::Plan(plan)),
                Ok(Err(e)) => HandlerAction::Reply(map_coord_rpc_err(e)),
                Err(e) => HandlerAction::Reply(RpcResponse::Error {
                    code: RpcErrorCode::Internal,
                    message: format!("{e:#}"),
                }),
            },
            RpcRequest::Execute {
                plan_token,
                confirm,
            } => match self.coord.execute_rpc(plan_token, confirm) {
                Ok(Ok(ExecuteOutcome::Ok)) => HandlerAction::Reply(RpcResponse::Ok),
                Ok(Ok(ExecuteOutcome::Accepted { job })) => {
                    HandlerAction::Reply(RpcResponse::Accepted { job })
                }
                Ok(Err(e)) => HandlerAction::Reply(map_coord_rpc_err(e)),
                Err(e) => HandlerAction::Reply(RpcResponse::Error {
                    code: RpcErrorCode::Internal,
                    message: format!("{e:#}"),
                }),
            },
            RpcRequest::ScanSystem | RpcRequest::StartPool { .. } => {
                HandlerAction::Reply(RpcResponse::Error {
                    code: RpcErrorCode::InvalidRequest,
                    message: "Ring-3 host operations are only supported on admin.sock".into(),
                })
            }
        }
    }

    fn on_unsubscribe(&self, sub_id: u64) {
        self.coord.unregister_subscriber(sub_id);
    }
}

pub fn cmd_start(args: StartCmdArgs) -> Result<()> {
    let pool = args.pool.as_str();

    let extra: Vec<&Path> = args.socket.as_deref().into_iter().collect();
    if let Some(sock) = crate::pool_admin::pool_daemon_running(pool, &extra) {
        anyhow::bail!(
            "pool '{pool}' is already being served by a running daemon (control socket {}); \
             stop it first",
            sock.display()
        );
    }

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
        let sdirs = args.scan_dir.map(|d| ScanDirs {
            by_id: Some(d),
            by_partuuid: None,
            by_parttypeuuid: None,
        });
        (Vec::new(), sdirs)
    } else {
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
        ..Default::default()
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
    let stop_streams: Arc<Mutex<Vec<smol::channel::Sender<StreamFrame>>>> =
        Arc::new(Mutex::new(Vec::new()));

    let server = ipc::serve_v2(
        &socket,
        GroupPolicy::from_system(),
        PoolIpcHandler {
            coord: boot.handle.clone(),
            stop_requested: stop_requested.clone(),
            stopping: stopping.clone(),
            stop_streams: stop_streams.clone(),
            next_sub_id: AtomicU64::new(0),
        },
    )?;
    println!("control socket: {}", socket.display());

    if let Ok(snap) = boot.handle.status()
        && let Some(op) = snap.op(OpKind::Recovery)
    {
        let p = op.progress();
        let extent = if p.total > 0 {
            format!("{}/{} regions to sync", p.cursor, p.total)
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
                    PoolIpcHandler::broadcast_stop_frame(
                        &stop_streams,
                        StreamFrame::StopPhase {
                            phase: StopPhaseKind::SyncingMetadata,
                            detail: "stopping coordinator during recovery".into(),
                        },
                    );
                    abort_boot(boot);
                    PoolIpcHandler::broadcast_stop_frame(
                        &stop_streams,
                        StreamFrame::StopPhase {
                            phase: StopPhaseKind::Complete,
                            detail: "stopped cleanly during recovery".into(),
                        },
                    );
                    PoolIpcHandler::broadcast_stop_frame(
                        &stop_streams,
                        StreamFrame::Done {
                            exit_code: 0,
                            message: Some(
                                "stopped cleanly (recovery resumes on next start)".into(),
                            ),
                        },
                    );
                    PoolIpcHandler::close_stop_streams(&stop_streams);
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
                        .update(op.progress());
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

    while !signalled() && !stop_requested.load(Ordering::Relaxed) {
        std::thread::sleep(Duration::from_millis(200));
    }

    println!("stopping... (draining in-flight IO; press Ctrl-C again to force-quit)");
    stopping.store(true, Ordering::Release);

    // Keep `pool.sock` open through the entire teardown so phased `Stop`
    // clients receive every `StopPhase` frame and final `Done` before EOF.
    let stop_res = handle.stop_with_phases(|phase, detail| {
        PoolIpcHandler::broadcast_stop_frame(
            &stop_streams,
            StreamFrame::StopPhase {
                phase,
                detail: detail.to_string(),
            },
        );
    });
    match &stop_res {
        Ok(()) => {
            PoolIpcHandler::broadcast_stop_frame(
                &stop_streams,
                StreamFrame::Done {
                    exit_code: 0,
                    message: Some("stopped cleanly".into()),
                },
            );
        }
        Err(e) => {
            PoolIpcHandler::broadcast_stop_frame(
                &stop_streams,
                StreamFrame::Done {
                    exit_code: 1,
                    message: Some(format!("{e:#}")),
                },
            );
        }
    }
    PoolIpcHandler::close_stop_streams(&stop_streams);

    let srv_res = server.shutdown();
    let _ = std::fs::remove_file(&socket);
    stop_res?;
    srv_res?;
    println!("stopped cleanly");
    Ok(())
}
