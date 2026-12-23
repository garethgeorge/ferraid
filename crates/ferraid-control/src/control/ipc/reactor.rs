use std::cell::Cell;
use std::io;
use std::os::unix::fs::{FileTypeExt, PermissionsExt};
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread::JoinHandle;
use std::time::Duration;

use anyhow::{Context, Result, anyhow, ensure};
use ferraid_datapath::coordinator::PeekHandle;
use ferraid_datapath::disk::fs_atomic::MON_GROUP_NAME;
use ferraid_proto::rpc::{
    PROTOCOL_VERSION, RpcErrorCode, RpcRequest, RpcResponse, WireHeader, WireRequest, WireResponse,
};

use super::client::send_wire;
use super::{
    IO_TIMEOUT, IpcBindError, LineRead, MAX_ADMIN_CONNS, MAX_FRAME_BYTES, MAX_LONG_POLL_WAIT,
    MAX_MON_CONNS, PROBE_TIMEOUT, read_line_capped_async, request_kind, with_timeout,
    write_json_line_timeout,
};

/// Socket role determined by which listening socket accepted the connection.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SocketRole {
    /// Admin socket (`0600`, root only): full control + observability.
    Admin,
    /// Monitor socket (`0660 root:ferraid-mon`, or `0600` if group missing): read-only observability.
    Observer,
}

impl SocketRole {
    /// True if `req` is permitted on a connection with this role.
    pub const fn allows(self, req: &RpcRequest) -> bool {
        match self {
            Self::Admin => true,
            Self::Observer => req.is_read_only(),
        }
    }

    const fn label(self) -> &'static str {
        match self {
            Self::Admin => "admin",
            Self::Observer => "observer",
        }
    }
}

/// Result produced by an [`IpcHandler`] for a validated `(SocketRole, RpcRequest)`.
#[allow(clippy::large_enum_variant)]
pub enum HandlerAction {
    /// Emit one `WireResponse` NDJSON line and close the connection.
    Reply(RpcResponse),
    /// Long-poll `peek` up to `wait` (clamped to [`MAX_LONG_POLL_WAIT`]) for
    /// events with `seq > since_seq`, then emit one `WireResponse` and close.
    WaitEvents {
        peek: PeekHandle,
        since_seq: Option<u64>,
        limit: Option<usize>,
        wait: Duration,
    },
}

/// Cold-path server-side RPC handler invoked by the UDS reactor.
pub trait IpcHandler: Send + Sync + 'static {
    fn handle(&self, role: SocketRole, req: RpcRequest) -> HandlerAction;
}

impl<T: IpcHandler + ?Sized> IpcHandler for Arc<T> {
    fn handle(&self, role: SocketRole, req: RpcRequest) -> HandlerAction {
        (**self).handle(role, req)
    }
}

pub(super) struct FnHandler<F>(pub(super) F);

impl<F> IpcHandler for FnHandler<F>
where
    F: Fn(RpcRequest) -> RpcResponse + Send + Sync + 'static,
{
    fn handle(&self, _role: SocketRole, req: RpcRequest) -> HandlerAction {
        HandlerAction::Reply((self.0)(req))
    }
}

/// Running non-blocking `smol` control-socket server. Dropping or calling
/// [`Self::shutdown`] cleanly wakes the reactor, closes active streams, joins
/// the thread, and unlinks both bound socket paths.
pub struct IpcServer {
    shutdown_tx: Option<smol::channel::Sender<()>>,
    stopping: Arc<AtomicBool>,
    thread: Option<JoinHandle<()>>,
    admin_path: Option<PathBuf>,
    mon_path: Option<PathBuf>,
}

impl IpcServer {
    /// Stop the server cleanly, join its reactor thread, and remove bound sockets.
    pub fn shutdown(mut self) -> Result<()> {
        self.do_shutdown()
    }

    fn do_shutdown(&mut self) -> Result<()> {
        self.stopping.store(true, Ordering::Release);
        drop(self.shutdown_tx.take());
        let join_res = if let Some(thread) = self.thread.take() {
            thread
                .join()
                .map_err(|_| anyhow!("ipc reactor thread panicked"))
        } else {
            Ok(())
        };
        if let Some(admin_path) = self.admin_path.take() {
            let _ = std::fs::remove_file(&admin_path);
        }
        if let Some(mon_path) = self.mon_path.take() {
            let _ = std::fs::remove_file(&mon_path);
        }
        join_res
    }
}

impl Drop for IpcServer {
    fn drop(&mut self) {
        if let Err(e) = self.do_shutdown() {
            log::error!("error shutting down ipc server: {e:#}");
        }
    }
}

pub(super) struct UnlinkOnDrop(pub(super) Option<PathBuf>);

impl Drop for UnlinkOnDrop {
    fn drop(&mut self) {
        if let Some(path) = self.0.take() {
            let _ = std::fs::remove_file(path);
        }
    }
}

pub(super) fn format_missing_mon_group_warning(mon_path: &Path) -> String {
    format!(
        "monitor group '{MON_GROUP_NAME}' not found in /etc/group for {}; \
         keeping root-only mode 0600 (create system group '{MON_GROUP_NAME}' \
         for 0660 read-only monitoring access)",
        mon_path.display()
    )
}

pub(super) fn format_chgrp_mon_socket_warning(
    mon_path: &Path,
    gid: u32,
    err: &io::Error,
) -> String {
    format!(
        "could not chgrp monitor socket {} to group '{MON_GROUP_NAME}' (gid {gid}): {err}; \
         keeping root-only mode 0600",
        mon_path.display()
    )
}

/// Serve `admin_sock` (`0600`) and optional `mon_sock` (`0660 root:<mon_gid>`,
/// or `0600` when `mon_gid` is `None` or `chown` fails) on a single non-blocking
/// `smol` UDS reactor thread.
pub fn serve<H: IpcHandler>(
    admin_sock: &Path,
    mon_sock: Option<(&Path, Option<u32>)>,
    handler: H,
) -> Result<IpcServer> {
    let handler: Arc<dyn IpcHandler> = Arc::new(handler);
    if let Some((mon_path, _)) = mon_sock {
        ensure!(
            mon_path != admin_sock,
            "admin socket and monitor socket paths must be distinct ({})",
            admin_sock.display()
        );
    }

    prepare_socket_path(admin_sock)?;
    let admin_listener = UnixListener::bind(admin_sock)
        .with_context(|| format!("bind admin control socket {}", admin_sock.display()))?;
    let mut admin_cleanup = UnlinkOnDrop(Some(admin_sock.to_path_buf()));
    std::fs::set_permissions(admin_sock, std::fs::Permissions::from_mode(0o600))
        .with_context(|| format!("chmod 0600 admin socket {}", admin_sock.display()))?;

    let mut mon_cleanup = UnlinkOnDrop(None);
    let mon_listener = if let Some((mon_path, mon_gid)) = mon_sock {
        prepare_socket_path(mon_path)?;
        let listener = UnixListener::bind(mon_path)
            .with_context(|| format!("bind monitor socket {}", mon_path.display()))?;
        mon_cleanup.0 = Some(mon_path.to_path_buf());
        std::fs::set_permissions(mon_path, std::fs::Permissions::from_mode(0o600))
            .with_context(|| format!("chmod 0600 monitor socket {}", mon_path.display()))?;

        if let Some(gid) = mon_gid {
            match std::os::unix::fs::chown(mon_path, None, Some(gid)) {
                Ok(()) => {
                    std::fs::set_permissions(mon_path, std::fs::Permissions::from_mode(0o660))
                        .with_context(|| {
                            format!("chmod 0660 monitor socket {}", mon_path.display())
                        })?;
                }
                Err(e) => {
                    log::warn!("{}", format_chgrp_mon_socket_warning(mon_path, gid, &e));
                }
            }
        } else {
            log::warn!("{}", format_missing_mon_group_warning(mon_path));
        }
        Some(listener)
    } else {
        None
    };

    let (shutdown_tx, shutdown_rx) = smol::channel::bounded::<()>(1);
    let stopping = Arc::new(AtomicBool::new(false));

    let thread = {
        let stopping = Arc::clone(&stopping);
        std::thread::Builder::new()
            .name("ferraid-ipc".into())
            .spawn(move || {
                if let Err(e) =
                    run_reactor(admin_listener, mon_listener, handler, shutdown_rx, stopping)
                {
                    log::error!("ipc reactor exited with error: {e:#}");
                }
            })
            .context("spawn ipc reactor thread")?
    };

    Ok(IpcServer {
        shutdown_tx: Some(shutdown_tx),
        stopping,
        thread: Some(thread),
        admin_path: admin_cleanup.0.take(),
        mon_path: mon_cleanup.0.take(),
    })
}

/// Serve only `admin_sock` (`0600`) with a simple single-reply closure handler.
pub fn serve_fn(
    admin_sock: &Path,
    f: impl Fn(RpcRequest) -> RpcResponse + Send + Sync + 'static,
) -> Result<IpcServer> {
    serve(admin_sock, None, FnHandler(f))
}

fn describe_file_type(ft: std::fs::FileType) -> &'static str {
    if ft.is_file() {
        "regular file"
    } else if ft.is_dir() {
        "directory"
    } else if ft.is_symlink() {
        "symlink"
    } else if ft.is_fifo() {
        "FIFO"
    } else if ft.is_block_device() {
        "block device"
    } else if ft.is_char_device() {
        "character device"
    } else {
        "non-socket"
    }
}

fn prepare_socket_path(path: &Path) -> Result<()> {
    // Reclaim a stale socket left by a previous crash — NEVER steal a live one
    // and NEVER silently fall through on a non-socket path.
    match std::fs::symlink_metadata(path) {
        Ok(meta) => {
            let ft = meta.file_type();
            if !ft.is_socket() {
                return Err(IpcBindError::NotASocket {
                    path: path.to_path_buf(),
                    file_type: describe_file_type(ft),
                }
                .into());
            }
            if socket_is_live(path) {
                return Err(IpcBindError::AlreadyServed {
                    path: path.to_path_buf(),
                }
                .into());
            }
            if let Err(e) = std::fs::remove_file(path)
                && e.kind() != io::ErrorKind::NotFound
            {
                return Err(e)
                    .with_context(|| format!("remove stale control socket {}", path.display()));
            }
        }
        Err(e) if e.kind() == io::ErrorKind::NotFound => {}
        Err(e) => {
            return Err(e)
                .with_context(|| format!("inspect control socket path {}", path.display()));
        }
    }

    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)
            .with_context(|| format!("create socket parent dir {}", parent.display()))?;
    }
    Ok(())
}

/// Conservative stale-socket probe: only `ConnectionRefused` certifies a socket
/// stale. Any successful connect counts as live; sends a Protocol v2 `Ping` as
/// best-effort confirmation.
fn socket_is_live(path: &Path) -> bool {
    let stream = match UnixStream::connect(path) {
        Ok(s) => s,
        Err(e) if e.kind() == io::ErrorKind::ConnectionRefused => return false,
        Err(_) => return true,
    };
    if let Ok(RpcResponse::Pong) = send_wire(
        stream,
        &RpcRequest::Ping,
        Some(PROBE_TIMEOUT),
        Some(PROBE_TIMEOUT),
    ) {
        log::warn!(
            "control socket {} answered a Ping (live daemon)",
            path.display()
        );
    }
    true
}

// ---- Non-blocking smol Reactor ---------------------------------------------

enum ReactorEvent {
    Accept(
        SocketRole,
        io::Result<(smol::Async<UnixStream>, std::os::unix::net::SocketAddr)>,
    ),
    Shutdown,
}

struct ActiveConnGuard {
    active: Rc<Cell<usize>>,
    done_event: Arc<event_listener::Event>,
}

impl Drop for ActiveConnGuard {
    fn drop(&mut self) {
        self.active.set(self.active.get().saturating_sub(1));
        self.done_event.notify(usize::MAX);
    }
}

fn run_reactor(
    admin_listener: UnixListener,
    mon_listener: Option<UnixListener>,
    handler: Arc<dyn IpcHandler>,
    shutdown_rx: smol::channel::Receiver<()>,
    stopping: Arc<AtomicBool>,
) -> Result<()> {
    let admin_listener =
        smol::Async::new(admin_listener).context("wrap admin UnixListener in smol::Async")?;
    let mon_listener = mon_listener
        .map(smol::Async::new)
        .transpose()
        .context("wrap monitor UnixListener in smol::Async")?;
    let exe = Rc::new(smol::LocalExecutor::new());
    let active_admin = Rc::new(Cell::new(0usize));
    let active_mon = Rc::new(Cell::new(0usize));
    let conn_done_event = Arc::new(event_listener::Event::new());
    let (conn_stop_tx, conn_stop_rx) = smol::channel::bounded::<()>(1);

    let exe_run = Rc::clone(&exe);
    smol::block_on(exe_run.run(async move {
        loop {
            let next = smol::future::or(
                async {
                    let _ = shutdown_rx.recv().await;
                    ReactorEvent::Shutdown
                },
                smol::future::or(
                    async {
                        ReactorEvent::Accept(SocketRole::Admin, admin_listener.accept().await)
                    },
                    async {
                        match mon_listener.as_ref() {
                            Some(mon) => {
                                ReactorEvent::Accept(SocketRole::Observer, mon.accept().await)
                            }
                            None => std::future::pending::<ReactorEvent>().await,
                        }
                    },
                ),
            )
            .await;

            match next {
                ReactorEvent::Shutdown => break,
                ReactorEvent::Accept(role, Ok((stream, _addr))) => {
                    let (active, max_conns) = match role {
                        SocketRole::Admin => (&active_admin, MAX_ADMIN_CONNS),
                        SocketRole::Observer => (&active_mon, MAX_MON_CONNS),
                    };
                    if active.get() >= max_conns {
                        let mut s = stream;
                        exe.spawn(async move {
                            let resp = WireResponse::new(
                                None,
                                RpcResponse::Error {
                                    code: RpcErrorCode::Conflict,
                                    message: format!(
                                        "max concurrent {} IPC connections ({max_conns}) reached",
                                        role.label()
                                    ),
                                },
                            );
                            let _ = write_json_line_timeout(&mut s, &resp, IO_TIMEOUT).await;
                        })
                        .detach();
                        continue;
                    }

                    active.set(active.get() + 1);
                    let guard = ActiveConnGuard {
                        active: Rc::clone(active),
                        done_event: Arc::clone(&conn_done_event),
                    };
                    let handler = Arc::clone(&handler);
                    let stop_rx = conn_stop_rx.clone();
                    let stopping_flag = Arc::clone(&stopping);
                    exe.spawn(async move {
                        let _guard = guard;
                        if let Err(e) =
                            handle_connection(stream, role, handler, stop_rx, stopping_flag).await
                        {
                            log::debug!("ipc {role:?} connection ended: {e:#}");
                        }
                    })
                    .detach();
                }
                ReactorEvent::Accept(role, Err(e)) => {
                    if stopping.load(Ordering::Acquire) {
                        break;
                    }
                    log::warn!("ipc {role:?} accept error: {e}");
                    smol::Timer::after(Duration::from_millis(10)).await;
                }
            }
        }

        // Listeners stopped: wake parked long-poll tasks and wait cleanly via
        // `event_listener::Event` (up to 500 ms) for active connections to drop.
        drop(admin_listener);
        drop(mon_listener);
        drop(conn_stop_tx);
        let deadline = std::time::Instant::now() + Duration::from_millis(500);
        loop {
            if active_admin.get() + active_mon.get() == 0 {
                break;
            }
            let listener = conn_done_event.listen();
            if active_admin.get() + active_mon.get() == 0 {
                break;
            }
            let Some(remaining) = deadline.checked_duration_since(std::time::Instant::now()) else {
                break;
            };
            if with_timeout(remaining, listener).await.is_none() {
                break;
            }
        }
    }));

    Ok(())
}

async fn reply_err(
    stream: &mut smol::Async<UnixStream>,
    id: Option<u64>,
    code: RpcErrorCode,
    message: impl Into<String>,
) -> Result<()> {
    let resp = WireResponse::new(
        id,
        RpcResponse::Error {
            code,
            message: message.into(),
        },
    );
    write_json_line_timeout(stream, &resp, IO_TIMEOUT).await
}

async fn handle_connection(
    mut stream: smol::Async<UnixStream>,
    role: SocketRole,
    handler: Arc<dyn IpcHandler>,
    conn_stop_rx: smol::channel::Receiver<()>,
    stopping: Arc<AtomicBool>,
) -> Result<()> {
    // 1. Read one NDJSON request line capped strictly at 1 MiB.
    let raw_line = match with_timeout(
        IO_TIMEOUT,
        read_line_capped_async(&mut stream, MAX_FRAME_BYTES),
    )
    .await
    {
        None => {
            let _ = reply_err(
                &mut stream,
                None,
                RpcErrorCode::InvalidRequest,
                "timed out reading request",
            )
            .await;
            return Ok(());
        }
        Some(Ok(LineRead::Eof)) => return Ok(()),
        Some(Ok(LineRead::TooLong)) => {
            let _ = reply_err(
                &mut stream,
                None,
                RpcErrorCode::InvalidRequest,
                format!("request frame exceeds {} byte limit", MAX_FRAME_BYTES),
            )
            .await;
            return Ok(());
        }
        Some(Ok(LineRead::InvalidUtf8)) => {
            let _ = reply_err(
                &mut stream,
                None,
                RpcErrorCode::InvalidRequest,
                "request frame is not valid UTF-8",
            )
            .await;
            return Ok(());
        }
        Some(Ok(LineRead::Line(line))) => line,
        Some(Err(e)) => return Err(e).context("read ipc request"),
    };

    // 2. Validate `protocol_version == PROTOCOL_VERSION` BEFORE decoding
    //    `RpcRequest` payload variants.
    let header = match serde_json::from_str::<WireHeader>(&raw_line) {
        Ok(h) => h,
        Err(e) => {
            reply_err(
                &mut stream,
                None,
                RpcErrorCode::InvalidRequest,
                format!("malformed request header: {e}"),
            )
            .await?;
            return Ok(());
        }
    };

    if header.protocol_version != PROTOCOL_VERSION {
        reply_err(
            &mut stream,
            header.id,
            RpcErrorCode::UnsupportedVersion,
            format!(
                "unsupported protocol_version {} (server requires {})",
                header.protocol_version, PROTOCOL_VERSION
            ),
        )
        .await?;
        return Ok(());
    }

    let wire_req = match serde_json::from_str::<WireRequest>(&raw_line) {
        Ok(w) => w,
        Err(e) => {
            reply_err(
                &mut stream,
                header.id,
                RpcErrorCode::InvalidRequest,
                format!("malformed request payload: {e}"),
            )
            .await?;
            return Ok(());
        }
    };

    // 3. Defense-in-depth: `mon.sock` (`Observer`) only permits read-only RPCs.
    let req_id = wire_req.id;
    let req = wire_req.req;
    if !role.allows(&req) {
        log::warn!(
            "ipc permission denied: role={role:?} attempted non-observer op {}",
            request_kind(&req)
        );
        reply_err(
            &mut stream,
            req_id,
            RpcErrorCode::PermissionDenied,
            "permission denied: monitor socket only permits read-only RPCs",
        )
        .await?;
        return Ok(());
    }

    // 4. Read-only non-blocking RPCs (`Ping`/`Status`/`Events`) run inline on
    //    the reactor; blocking/mutating RPCs offload via `smol::unblock`.
    let action = if req.is_read_only() {
        handler.handle(role, req)
    } else {
        log::info!("ipc admin request: op={}", request_kind(&req));
        let h_dispatch = Arc::clone(&handler);
        smol::unblock(move || h_dispatch.handle(role, req)).await
    };

    match action {
        HandlerAction::Reply(resp) => {
            let wire = WireResponse::new(req_id, resp);
            write_json_line_timeout(&mut stream, &wire, IO_TIMEOUT).await?;
        }
        HandlerAction::WaitEvents {
            peek,
            since_seq,
            limit,
            wait,
        } => {
            let max_wait = wait.min(MAX_LONG_POLL_WAIT);
            let listener = peek.listen_events();
            let (events, latest_seq, missed) = peek.events(since_seq, limit);
            let resp = if !events.is_empty()
                || missed > 0
                || since_seq.is_none()
                || max_wait.is_zero()
                || !peek.is_alive()
                || stopping.load(Ordering::Acquire)
            {
                RpcResponse::Events {
                    events,
                    latest_seq,
                    missed,
                    boot_id: peek.boot_id(),
                }
            } else {
                let _ = with_timeout(
                    max_wait,
                    smol::future::or(listener, async {
                        let _ = conn_stop_rx.recv().await;
                    }),
                )
                .await;
                let (events, latest_seq, missed) = peek.events(since_seq, limit);
                RpcResponse::Events {
                    events,
                    latest_seq,
                    missed,
                    boot_id: peek.boot_id(),
                }
            };
            let wire = WireResponse::new(req_id, resp);
            write_json_line_timeout(&mut stream, &wire, IO_TIMEOUT).await?;
        }
    }

    Ok(())
}
