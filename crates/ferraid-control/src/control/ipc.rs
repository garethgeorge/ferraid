//! Control-plane IPC Protocol v2: two-socket non-blocking `smol` Unix-domain-socket
//! NDJSON server & client (100% single-request / single-reply, zero `unsafe`).
//!
//! Architecture & invariants:
//! - **Two-socket kernel authorization:** `admin.sock` (`0600`, root-only)
//!   serves full control + observability as [`SocketRole::Admin`]; optional
//!   `mon.sock` (`0660 root:ferraid-mon`, or `0600` if no monitor GID / `chown`
//!   fails) serves read-only observability as [`SocketRole::Observer`].
//!   Authorization is enforced by kernel filesystem permissions at `connect(2)`
//!   time, plus a defense-in-depth read-only allowlist (`Ping`, `Status`,
//!   `Events`) on [`SocketRole::Observer`] dispatch.
//! - **Independent connection caps:** `admin.sock` ([`MAX_ADMIN_CONNS`] = 16)
//!   and `mon.sock` ([`MAX_MON_CONNS`] = 48) maintain separate active-connection
//!   budgets on the single `smol` reactor thread so observer traffic can never
//!   starve administrative operations.
//! - **NDJSON framing & bounds:** Each RPC request and response is a single
//!   newline-delimited JSON line capped strictly at [`MAX_FRAME_BYTES`] (1 MiB);
//!   [`serve`] erases `H: IpcHandler` once into `Arc<dyn IpcHandler>` on this
//!   cold control-plane boundary so the UDS reactor compiles only once.
//!   [`WireHeader::protocol_version`] is checked against [`PROTOCOL_VERSION`]
//!   BEFORE decoding `RpcRequest` variants, returning
//!   [`RpcErrorCode::UnsupportedVersion`] on mismatch.
//! - **Inline reads, offloaded mutations, stateless long-polling:** Non-blocking
//!   read-only ops (`Ping`, `Status`, `Events`) execute inline on the `smol`
//!   reactor thread, while potentially blocking/mutating admin ops (`Scrub`,
//!   `JobControl`, `Execute`, `Stop`, `PreviewPlan`) run on `smol::unblock`.
//!   `Events` long-polls park cleanly on [`PeekHandle::listen_events`] +
//!   `smol::Timer` without per-client queues, clamping waits to
//!   [`MAX_LONG_POLL_WAIT`] (`30 s`).

use std::cell::Cell;
use std::fmt;
use std::future::Future;
use std::io::{self, Read, Write};
use std::os::unix::fs::{FileTypeExt, PermissionsExt};
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::Duration;

use anyhow::{Context, Result, anyhow, bail, ensure};
use ferraid_core::array::OpKind;
use ferraid_datapath::coordinator::PeekHandle;
use ferraid_proto::rpc::{
    ActionPlan, ArrayEvent, ConfirmFlags, ConflictReason, JobAction, PROTOCOL_VERSION, PlanAction,
    RpcErrorCode, RpcRequest, RpcResponse, StatusInfo, WireHeader, WireRequest, WireResponse,
};
use smol::io::{AsyncReadExt, AsyncWriteExt};

/// Maximum concurrent client connections accepted on `admin.sock`.
pub const MAX_ADMIN_CONNS: usize = 16;
/// Maximum concurrent client connections accepted on `mon.sock`.
pub const MAX_MON_CONNS: usize = 48;
/// Maximum NDJSON request frame size in bytes (1 MiB).
pub const MAX_FRAME_BYTES: usize = 1 << 20;
/// Maximum server-side wait duration for a long-polling `Events` request.
pub const MAX_LONG_POLL_WAIT: Duration = Duration::from_secs(30);
/// Default client/server read & write timeout for single-reply RPCs.
const IO_TIMEOUT: Duration = Duration::from_secs(5);
/// Short timeout for the stale-socket liveness probe so a wedged peer never
/// stalls `serve`.
const PROBE_TIMEOUT: Duration = Duration::from_millis(500);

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

struct FnHandler<F>(F);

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

struct UnlinkOnDrop(Option<PathBuf>);

impl Drop for UnlinkOnDrop {
    fn drop(&mut self) {
        if let Some(path) = self.0.take() {
            let _ = std::fs::remove_file(path);
        }
    }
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
                    log::warn!(
                        "could not chgrp monitor socket {} to gid {gid}: {e}; keeping mode 0600",
                        mon_path.display()
                    );
                }
            }
        } else {
            log::warn!(
                "no monitor group gid configured for {}; keeping mode 0600",
                mon_path.display()
            );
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

/// Typed error returned when preparing or binding an IPC Unix domain socket
/// fails because the path is occupied by a non-socket or a live daemon.
#[derive(Debug, thiserror::Error)]
pub enum IpcBindError {
    /// Target path exists and is not a Unix domain socket (regular file,
    /// directory, symlink, FIFO, device node). Refuses to unlink or overwrite.
    #[error(
        "control socket path {} already exists and is not a Unix domain socket ({file_type}); \
         refusing to unlink or overwrite it",
        path.display()
    )]
    NotASocket {
        path: PathBuf,
        file_type: &'static str,
    },

    /// Target socket is actively served by another running daemon.
    #[error(
        "control socket {} is already served by a live daemon; refusing to \
         bind over it (stop that daemon first)",
        path.display()
    )]
    AlreadyServed { path: PathBuf },
}

/// Typed client error returned by [`IpcClient`] and the IPC convenience helpers.
#[derive(Debug, thiserror::Error)]
pub enum RpcClientError {
    /// Server returned a structured [`RpcResponse::Error`].
    #[error("RPC error ({code}): {message}")]
    Rpc { code: RpcErrorCode, message: String },

    /// Server returned a structured [`RpcResponse::Conflict`].
    #[error("conflict: {0}")]
    Conflict(ConflictReason),

    /// Response line exceeded [`MAX_FRAME_BYTES`] (capped without unbounded buffering).
    #[error("IPC response frame exceeds {limit} byte limit")]
    FrameTooLarge { limit: usize },

    /// Daemon closed the socket cleanly or abruptly before sending a full response.
    #[error("daemon closed the connection without responding")]
    Disconnected,

    /// Kernel refused socket access (`EACCES` / `EPERM`).
    #[error("permission denied connecting to control socket {}", path.display())]
    PermissionDenied {
        path: PathBuf,
        #[source]
        source: io::Error,
    },

    /// Control socket is absent or not listening (`ENOENT` / `ECONNREFUSED`).
    #[error("daemon is not running (control socket {}: {source})", path.display())]
    NotRunning {
        path: PathBuf,
        #[source]
        source: io::Error,
    },

    /// Socket read or write timed out (`ETIMEDOUT` / `EAGAIN` / `EWOULDBLOCK`).
    #[error("timed out waiting for daemon IPC response")]
    Timeout,

    /// Wire framing, UTF-8, JSON, protocol version, or unexpected reply variant error.
    #[error("IPC protocol error: {0}")]
    Protocol(String),

    /// Other underlying Unix socket I/O error.
    #[error("IPC I/O error: {0}")]
    Io(#[source] io::Error),
}

impl RpcClientError {
    /// True if the daemon closed the connection or is no longer listening.
    pub fn is_disconnected(&self) -> bool {
        matches!(self, Self::Disconnected | Self::NotRunning { .. })
    }

    /// True if the connection closed mid-stream, or (when `allow_not_running`
    /// is set after at least one prior poll succeeded) the daemon socket is
    /// gone or refusing new connections.
    pub fn is_closed(&self, allow_not_running: bool) -> bool {
        matches!(self, Self::Disconnected)
            || (allow_not_running && matches!(self, Self::NotRunning { .. }))
    }

    /// True if access was denied either by kernel socket permissions or by the
    /// server's read-only observer allowlist.
    pub fn is_permission_denied(&self) -> bool {
        matches!(
            self,
            Self::PermissionDenied { .. }
                | Self::Rpc {
                    code: RpcErrorCode::PermissionDenied,
                    ..
                }
        )
    }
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

enum LineRead {
    Line(String),
    Eof,
    TooLong,
    InvalidUtf8,
}

/// Bounded incremental NDJSON line accumulator shared by async server
/// (`read_line_capped_async`) and sync client (`read_line_capped_sync`).
struct CappedLineAcc {
    buf: Vec<u8>,
    max_bytes: usize,
}

impl CappedLineAcc {
    fn new(max_bytes: usize) -> Self {
        Self {
            buf: Vec::with_capacity(256.min(max_bytes)),
            max_bytes,
        }
    }

    fn push_chunk(&mut self, chunk: &[u8]) -> Option<LineRead> {
        if let Some(pos) = chunk.iter().position(|&b| b == b'\n') {
            if self.buf.len() + pos > self.max_bytes {
                return Some(LineRead::TooLong);
            }
            self.buf.extend_from_slice(&chunk[..pos]);
            if self.buf.ends_with(b"\r") {
                self.buf.pop();
            }
            return Some(Self::finish_utf8(std::mem::take(&mut self.buf)));
        }
        if self.buf.len() + chunk.len() > self.max_bytes {
            return Some(LineRead::TooLong);
        }
        self.buf.extend_from_slice(chunk);
        None
    }

    fn finish_eof(mut self) -> LineRead {
        if self.buf.is_empty() {
            return LineRead::Eof;
        }
        if self.buf.ends_with(b"\r") {
            self.buf.pop();
        }
        Self::finish_utf8(std::mem::take(&mut self.buf))
    }

    fn finish_utf8(bytes: Vec<u8>) -> LineRead {
        match String::from_utf8(bytes) {
            Ok(s) => LineRead::Line(s),
            Err(_) => LineRead::InvalidUtf8,
        }
    }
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

async fn with_timeout<T>(dur: Duration, fut: impl Future<Output = T>) -> Option<T> {
    smol::future::or(async { Some(fut.await) }, async {
        smol::Timer::after(dur).await;
        None
    })
    .await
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
            let resp = WireResponse::new(
                None,
                RpcResponse::Error {
                    code: RpcErrorCode::InvalidRequest,
                    message: "timed out reading request".into(),
                },
            );
            let _ = write_json_line_timeout(&mut stream, &resp, IO_TIMEOUT).await;
            return Ok(());
        }
        Some(Ok(LineRead::Eof)) => return Ok(()),
        Some(Ok(LineRead::TooLong)) => {
            let resp = WireResponse::new(
                None,
                RpcResponse::Error {
                    code: RpcErrorCode::InvalidRequest,
                    message: format!("request frame exceeds {} byte limit", MAX_FRAME_BYTES),
                },
            );
            let _ = write_json_line_timeout(&mut stream, &resp, IO_TIMEOUT).await;
            return Ok(());
        }
        Some(Ok(LineRead::InvalidUtf8)) => {
            let resp = WireResponse::new(
                None,
                RpcResponse::Error {
                    code: RpcErrorCode::InvalidRequest,
                    message: "request frame is not valid UTF-8".into(),
                },
            );
            let _ = write_json_line_timeout(&mut stream, &resp, IO_TIMEOUT).await;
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
            let resp = WireResponse::new(
                None,
                RpcResponse::Error {
                    code: RpcErrorCode::InvalidRequest,
                    message: format!("malformed request header: {e}"),
                },
            );
            write_json_line_timeout(&mut stream, &resp, IO_TIMEOUT).await?;
            return Ok(());
        }
    };

    if header.protocol_version != PROTOCOL_VERSION {
        let resp = WireResponse::new(
            header.id,
            RpcResponse::Error {
                code: RpcErrorCode::UnsupportedVersion,
                message: format!(
                    "unsupported protocol_version {} (server requires {})",
                    header.protocol_version, PROTOCOL_VERSION
                ),
            },
        );
        write_json_line_timeout(&mut stream, &resp, IO_TIMEOUT).await?;
        return Ok(());
    }

    let wire_req = match serde_json::from_str::<WireRequest>(&raw_line) {
        Ok(w) => w,
        Err(e) => {
            let resp = WireResponse::new(
                header.id,
                RpcResponse::Error {
                    code: RpcErrorCode::InvalidRequest,
                    message: format!("malformed request payload: {e}"),
                },
            );
            write_json_line_timeout(&mut stream, &resp, IO_TIMEOUT).await?;
            return Ok(());
        }
    };

    // 3. Defense-in-depth: `mon.sock` (`Observer`) only permits read-only RPCs.
    let req_id = wire_req.id;
    let req = wire_req.req;
    if !role.allows(&req) {
        log::warn!(
            "ipc permission denied: role={role:?} attempted non-observer op {:?}",
            req
        );
        let resp = WireResponse::new(
            req_id,
            RpcResponse::Error {
                code: RpcErrorCode::PermissionDenied,
                message: "permission denied: monitor socket only permits read-only RPCs".into(),
            },
        );
        write_json_line_timeout(&mut stream, &resp, IO_TIMEOUT).await?;
        return Ok(());
    }

    // 4. Read-only non-blocking RPCs (`Ping`/`Status`/`Events`) run inline on
    //    the reactor; blocking/mutating RPCs offload via `smol::unblock`.
    let action = if req.is_read_only() {
        handler.handle(role, req)
    } else {
        log::info!("ipc admin request: op={req:?}");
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

async fn read_line_capped_async(
    stream: &mut smol::Async<UnixStream>,
    max_bytes: usize,
) -> io::Result<LineRead> {
    let mut acc = CappedLineAcc::new(max_bytes);
    let mut chunk = [0u8; 4096];
    loop {
        let n = stream.read(&mut chunk).await?;
        if n == 0 {
            return Ok(acc.finish_eof());
        }
        if let Some(done) = acc.push_chunk(&chunk[..n]) {
            return Ok(done);
        }
    }
}

fn read_line_capped_sync(stream: &mut impl Read, max_bytes: usize) -> io::Result<LineRead> {
    let mut acc = CappedLineAcc::new(max_bytes);
    let mut chunk = [0u8; 4096];
    loop {
        let n = match stream.read(&mut chunk) {
            Ok(n) => n,
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        };
        if n == 0 {
            return Ok(acc.finish_eof());
        }
        if let Some(done) = acc.push_chunk(&chunk[..n]) {
            return Ok(done);
        }
    }
}

async fn write_json_line_timeout(
    stream: &mut smol::Async<UnixStream>,
    value: &WireResponse,
    timeout: Duration,
) -> Result<()> {
    let mut bytes = serde_json::to_vec(value).context("serialize ipc frame")?;
    bytes.push(b'\n');
    match with_timeout(timeout, async {
        stream.write_all(&bytes).await?;
        stream.flush().await
    })
    .await
    {
        Some(Ok(())) => Ok(()),
        Some(Err(e)) => Err(e).context("write ipc frame"),
        None => bail!("timed out writing ipc frame"),
    }
}

// ---- Protocol v2 Client & Convenience Helpers ------------------------------

/// Decoded reply returned by [`IpcClient::events`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EventsReply {
    pub events: Vec<ArrayEvent>,
    pub latest_seq: u64,
    pub missed: u64,
    pub boot_id: u64,
}

fn classify_connect_io(path: &Path, err: io::Error) -> RpcClientError {
    match err.kind() {
        io::ErrorKind::PermissionDenied => RpcClientError::PermissionDenied {
            path: path.to_path_buf(),
            source: err,
        },
        io::ErrorKind::NotFound | io::ErrorKind::ConnectionRefused => RpcClientError::NotRunning {
            path: path.to_path_buf(),
            source: err,
        },
        io::ErrorKind::TimedOut | io::ErrorKind::WouldBlock => RpcClientError::Timeout,
        _ => RpcClientError::Io(err),
    }
}

fn classify_stream_io(err: io::Error) -> RpcClientError {
    match err.kind() {
        io::ErrorKind::TimedOut | io::ErrorKind::WouldBlock => RpcClientError::Timeout,
        io::ErrorKind::BrokenPipe
        | io::ErrorKind::ConnectionReset
        | io::ErrorKind::UnexpectedEof => RpcClientError::Disconnected,
        _ => RpcClientError::Io(err),
    }
}

fn send_wire(
    mut stream: UnixStream,
    req: &RpcRequest,
    read_timeout: Option<Duration>,
    write_timeout: Option<Duration>,
) -> Result<RpcResponse, RpcClientError> {
    stream.set_read_timeout(read_timeout).ok();
    stream.set_write_timeout(write_timeout).ok();

    let wire = WireRequest::new(req.clone());
    let mut bytes = serde_json::to_vec(&wire)
        .map_err(|e| RpcClientError::Protocol(format!("serialize wire request: {e}")))?;
    bytes.push(b'\n');
    stream.write_all(&bytes).map_err(classify_stream_io)?;
    stream.flush().map_err(classify_stream_io)?;

    let line =
        match read_line_capped_sync(&mut stream, MAX_FRAME_BYTES).map_err(classify_stream_io)? {
            LineRead::Line(line) => line,
            LineRead::Eof => return Err(RpcClientError::Disconnected),
            LineRead::TooLong => {
                return Err(RpcClientError::FrameTooLarge {
                    limit: MAX_FRAME_BYTES,
                });
            }
            LineRead::InvalidUtf8 => {
                return Err(RpcClientError::Protocol(
                    "daemon response frame is not valid UTF-8".into(),
                ));
            }
        };

    let resp: WireResponse = serde_json::from_str(line.trim_end())
        .map_err(|e| RpcClientError::Protocol(format!("parse wire response: {e}")))?;
    if resp.protocol_version != PROTOCOL_VERSION {
        return Err(RpcClientError::Protocol(format!(
            "daemon protocol version {} != client version {}",
            resp.protocol_version, PROTOCOL_VERSION
        )));
    }
    Ok(resp.resp)
}

fn open_read_only_stream(
    admin_sock: &Path,
    mon_sock: &Path,
) -> Result<(PathBuf, UnixStream), RpcClientError> {
    match UnixStream::connect(admin_sock) {
        Ok(stream) => Ok((admin_sock.to_path_buf(), stream)),
        Err(admin_err)
            if matches!(
                admin_err.kind(),
                io::ErrorKind::PermissionDenied | io::ErrorKind::NotFound
            ) =>
        {
            match UnixStream::connect(mon_sock) {
                Ok(stream) => Ok((mon_sock.to_path_buf(), stream)),
                Err(mon_err)
                    if admin_err.kind() == io::ErrorKind::PermissionDenied
                        && mon_err.kind() == io::ErrorKind::NotFound =>
                {
                    Err(classify_connect_io(admin_sock, admin_err))
                }
                Err(mon_err) => Err(classify_connect_io(mon_sock, mon_err)),
            }
        }
        Err(admin_err) => Err(classify_connect_io(admin_sock, admin_err)),
    }
}

/// Protocol v2 Unix-domain-socket NDJSON client.
///
/// [`Self::connect`] and [`Self::connect_read_only`] open a single `UnixStream`
/// and cache it for immediate reuse by the first RPC call (single-connect, zero
/// wasted probe `accept()`s); subsequent calls open a fresh connection per
/// single-request/single-reply RPC.
pub struct IpcClient {
    path: PathBuf,
    fallback: Option<PathBuf>,
    cached_stream: Mutex<Option<UnixStream>>,
}

impl fmt::Debug for IpcClient {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let has_cached = self
            .cached_stream
            .lock()
            .map(|g| g.is_some())
            .unwrap_or(false);
        f.debug_struct("IpcClient")
            .field("path", &self.path)
            .field("fallback", &self.fallback)
            .field("has_cached_stream", &has_cached)
            .finish()
    }
}

impl Clone for IpcClient {
    fn clone(&self) -> Self {
        Self {
            path: self.path.clone(),
            fallback: self.fallback.clone(),
            cached_stream: Mutex::new(None),
        }
    }
}

impl IpcClient {
    /// Construct a lazy client targeting `path` (connects on each RPC call).
    pub fn new(path: impl Into<PathBuf>) -> Self {
        Self {
            path: path.into(),
            fallback: None,
            cached_stream: Mutex::new(None),
        }
    }

    /// Construct a lazy read-only client that tries `admin_sock` first and
    /// falls back to `mon_sock` on `PermissionDenied` or `NotFound`.
    pub fn read_only(admin_sock: impl Into<PathBuf>, mon_sock: impl Into<PathBuf>) -> Self {
        Self {
            path: admin_sock.into(),
            fallback: Some(mon_sock.into()),
            cached_stream: Mutex::new(None),
        }
    }

    /// Connect once to `path` and cache the stream for the first RPC call.
    pub fn connect(path: impl AsRef<Path>) -> Result<Self, RpcClientError> {
        let path = path.as_ref();
        let stream = UnixStream::connect(path).map_err(|e| classify_connect_io(path, e))?;
        Ok(Self {
            path: path.to_path_buf(),
            fallback: None,
            cached_stream: Mutex::new(Some(stream)),
        })
    }

    /// Connect once for read-only observability, trying `admin_sock` first and
    /// falling back to `mon_sock` on `PermissionDenied` or `NotFound`, caching
    /// the opened stream for the first RPC call.
    pub fn connect_read_only(admin_sock: &Path, mon_sock: &Path) -> Result<Self, RpcClientError> {
        let (chosen, stream) = open_read_only_stream(admin_sock, mon_sock)?;
        Ok(Self {
            path: chosen,
            fallback: None,
            cached_stream: Mutex::new(Some(stream)),
        })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    fn take_or_connect(&self) -> Result<UnixStream, RpcClientError> {
        if let Some(stream) = self
            .cached_stream
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take()
        {
            return Ok(stream);
        }
        if let Some(ref mon_sock) = self.fallback {
            let (_chosen, stream) = open_read_only_stream(&self.path, mon_sock)?;
            return Ok(stream);
        }
        UnixStream::connect(&self.path).map_err(|e| classify_connect_io(&self.path, e))
    }

    /// Execute one single-reply Protocol v2 RPC with default timeout.
    pub fn call(&self, req: &RpcRequest) -> Result<RpcResponse, RpcClientError> {
        self.call_timeout(req, Some(IO_TIMEOUT))
    }

    /// Execute one single-reply Protocol v2 RPC with a custom read timeout.
    pub fn call_timeout(
        &self,
        req: &RpcRequest,
        read_timeout: Option<Duration>,
    ) -> Result<RpcResponse, RpcClientError> {
        let stream = self.take_or_connect()?;
        send_wire(stream, req, read_timeout, Some(IO_TIMEOUT))
    }

    /// Send a liveness `Ping` RPC.
    pub fn ping(&self) -> Result<(), RpcClientError> {
        match self.call(&RpcRequest::Ping)? {
            RpcResponse::Pong => Ok(()),
            RpcResponse::Conflict(reason) => Err(RpcClientError::Conflict(reason)),
            RpcResponse::Error { code, message } => Err(RpcClientError::Rpc { code, message }),
            other => Err(RpcClientError::Protocol(format!(
                "unexpected response to ping: {other:?}"
            ))),
        }
    }

    /// Fetch a live pool [`StatusInfo`] snapshot.
    pub fn status(&self) -> Result<StatusInfo, RpcClientError> {
        match self.call(&RpcRequest::Status)? {
            RpcResponse::Status(info) => Ok(info),
            RpcResponse::Conflict(reason) => Err(RpcClientError::Conflict(reason)),
            RpcResponse::Error { code, message } => Err(RpcClientError::Rpc { code, message }),
            other => Err(RpcClientError::Protocol(format!(
                "unexpected response to status: {other:?}"
            ))),
        }
    }

    /// Query pool events (optionally long-polling up to `wait_ms` when
    /// `since_seq` is `Some` and no newer events exist yet).
    pub fn events(
        &self,
        since_seq: Option<u64>,
        limit: Option<usize>,
        wait_ms: Option<u64>,
    ) -> Result<EventsReply, RpcClientError> {
        let read_timeout =
            Some(Duration::from_millis(wait_ms.unwrap_or(0)).saturating_add(IO_TIMEOUT));
        match self.call_timeout(
            &RpcRequest::Events {
                since_seq,
                limit,
                wait_ms,
            },
            read_timeout,
        )? {
            RpcResponse::Events {
                events,
                latest_seq,
                missed,
                boot_id,
            } => Ok(EventsReply {
                events,
                latest_seq,
                missed,
                boot_id,
            }),
            RpcResponse::Conflict(reason) => Err(RpcClientError::Conflict(reason)),
            RpcResponse::Error { code, message } => Err(RpcClientError::Rpc { code, message }),
            other => Err(RpcClientError::Protocol(format!(
                "unexpected response to events: {other:?}"
            ))),
        }
    }

    /// Trigger a parity scrub (`verify_only == false`) or read-only parity
    /// verification (`verify_only == true`).
    pub fn scrub(&self, verify_only: bool) -> Result<Option<OpKind>, RpcClientError> {
        match self.call(&RpcRequest::Scrub { verify_only })? {
            RpcResponse::Accepted { job } => Ok(job),
            RpcResponse::Ok => Ok(None),
            RpcResponse::Conflict(reason) => Err(RpcClientError::Conflict(reason)),
            RpcResponse::Error { code, message } => Err(RpcClientError::Rpc { code, message }),
            other => Err(RpcClientError::Protocol(format!(
                "unexpected response to scrub: {other:?}"
            ))),
        }
    }

    /// Send a cooperative job control command (`cancel`, `pause`, `resume`).
    pub fn job_control(&self, op: OpKind, action: JobAction) -> Result<(), RpcClientError> {
        match self.call(&RpcRequest::JobControl { op, action })? {
            RpcResponse::Ok | RpcResponse::Accepted { .. } => Ok(()),
            RpcResponse::Conflict(reason) => Err(RpcClientError::Conflict(reason)),
            RpcResponse::Error { code, message } => Err(RpcClientError::Rpc { code, message }),
            other => Err(RpcClientError::Protocol(format!(
                "unexpected response to job_control: {other:?}"
            ))),
        }
    }

    /// Request phased daemon shutdown (`Stop`).
    pub fn stop(&self, force: bool, timeout_ms: u64) -> Result<(), RpcClientError> {
        match self.call(&RpcRequest::Stop { force, timeout_ms })? {
            RpcResponse::Accepted { .. } | RpcResponse::Ok => Ok(()),
            RpcResponse::Conflict(reason) => Err(RpcClientError::Conflict(reason)),
            RpcResponse::Error { code, message } => Err(RpcClientError::Rpc { code, message }),
            other => Err(RpcClientError::Protocol(format!(
                "unexpected response to stop: {other:?}"
            ))),
        }
    }

    /// Compute a stateless dry-run [`ActionPlan`] for an online mutation.
    pub fn preview_plan(&self, action: PlanAction) -> Result<ActionPlan, RpcClientError> {
        match self.call(&RpcRequest::PreviewPlan { action })? {
            RpcResponse::Plan(plan) => Ok(plan),
            RpcResponse::Conflict(reason) => Err(RpcClientError::Conflict(reason)),
            RpcResponse::Error { code, message } => Err(RpcClientError::Rpc { code, message }),
            other => Err(RpcClientError::Protocol(format!(
                "unexpected response to preview_plan: {other:?}"
            ))),
        }
    }

    /// Execute an online mutation using compare-and-swap guards from [`Self::preview_plan`].
    pub fn execute(
        &self,
        action: PlanAction,
        expected_fingerprint: String,
        expected_seqno: u64,
        confirm: ConfirmFlags,
    ) -> Result<Option<OpKind>, RpcClientError> {
        match self.call_timeout(
            &RpcRequest::Execute {
                action,
                expected_fingerprint,
                expected_seqno,
                confirm,
            },
            Some(Duration::from_secs(60)),
        )? {
            RpcResponse::Ok => Ok(None),
            RpcResponse::Accepted { job } => Ok(job),
            RpcResponse::Conflict(reason) => Err(RpcClientError::Conflict(reason)),
            RpcResponse::Error { code, message } => Err(RpcClientError::Rpc { code, message }),
            other => Err(RpcClientError::Protocol(format!(
                "unexpected response to execute: {other:?}"
            ))),
        }
    }

    /// Execute an online stateless `PreviewPlan -> Execute` sequence over `admin.sock`.
    pub fn plan_and_execute(
        &self,
        action: PlanAction,
        confirm: ConfirmFlags,
    ) -> Result<RpcResponse, RpcClientError> {
        let plan = match self.call(&RpcRequest::PreviewPlan {
            action: action.clone(),
        })? {
            RpcResponse::Plan(p) => p,
            other => return Ok(other),
        };
        self.call_timeout(
            &RpcRequest::Execute {
                action,
                expected_fingerprint: plan.target_fingerprint,
                expected_seqno: plan.config_seqno,
                confirm,
            },
            Some(Duration::from_secs(60)),
        )
    }
}

/// Send one Protocol v2 `RpcRequest` to `socket_path` with default timeout.
pub fn request(socket_path: &Path, req: &RpcRequest) -> Result<RpcResponse, RpcClientError> {
    IpcClient::new(socket_path).call(req)
}

/// Send one Protocol v2 `RpcRequest` to `socket_path` with a custom read timeout.
pub fn request_timeout(
    socket_path: &Path,
    req: &RpcRequest,
    read_timeout: Option<Duration>,
) -> Result<RpcResponse, RpcClientError> {
    IpcClient::new(socket_path).call_timeout(req, read_timeout)
}

/// Send one read-only Protocol v2 `RpcRequest`, trying `admin_sock` first and
/// falling back to `mon_sock` on `PermissionDenied` or `NotFound`.
pub fn request_read_only(
    admin_sock: &Path,
    mon_sock: &Path,
    req: &RpcRequest,
) -> Result<RpcResponse, RpcClientError> {
    request_read_only_timeout(admin_sock, mon_sock, req, Some(IO_TIMEOUT))
}

/// Send one read-only Protocol v2 `RpcRequest` with a custom read timeout,
/// trying `admin_sock` first and falling back to `mon_sock` on
/// `PermissionDenied` or `NotFound`.
pub fn request_read_only_timeout(
    admin_sock: &Path,
    mon_sock: &Path,
    req: &RpcRequest,
    read_timeout: Option<Duration>,
) -> Result<RpcResponse, RpcClientError> {
    let (_chosen, stream) = open_read_only_stream(admin_sock, mon_sock)?;
    send_wire(stream, req, read_timeout, Some(IO_TIMEOUT))
}

/// Two-step stateless `PreviewPlan -> Execute` over `socket_path`.
pub fn plan_and_execute(
    socket_path: &Path,
    action: PlanAction,
    confirm: ConfirmFlags,
) -> Result<RpcResponse, RpcClientError> {
    IpcClient::new(socket_path).plan_and_execute(action, confirm)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{BufRead, BufReader, ErrorKind};
    use std::net::Shutdown;
    use std::os::unix::fs::MetadataExt;
    use std::sync::atomic::{AtomicU64, AtomicUsize};
    use std::sync::{Barrier, Mutex, mpsc};
    use std::time::Instant;

    use crate::test_support::{sample_array_status, sample_status_info};
    use ferraid_core::array::OpKind;
    use ferraid_core::meta::Guid;
    use ferraid_datapath::coordinator::peek::{CoreSnapshot, EVENT_RING_CAP};
    use ferraid_proto::rpc::{ActionPlan, EventKind, FailureReason, JobAction, Severity};

    fn sock_path(tag: &str) -> PathBuf {
        static N: AtomicU64 = AtomicU64::new(0);
        let id = N.fetch_add(1, Ordering::Relaxed);
        let name = format!("ferraid_ipc_{}_{}_{tag}.sock", std::process::id(), id);
        let path = std::env::temp_dir().join(&name);
        if path.as_os_str().len() > 100 {
            PathBuf::from("/tmp").join(name)
        } else {
            path
        }
    }

    fn mode_bits(path: &Path) -> u32 {
        std::fs::metadata(path).unwrap().mode() & 0o777
    }

    fn sample_peek(boot_id: u64, array_name: &str) -> PeekHandle {
        PeekHandle::new(CoreSnapshot {
            snapshot_version: 1,
            boot_id,
            started_at: Instant::now(),
            status: sample_array_status(array_name, Guid([0xAA; 16])),
            disk_telemetry: Vec::new(),
            vdevs: Vec::new(),
            user_recovery_unavailable: false,
        })
    }

    struct PeekEventsTestHandler {
        peek: PeekHandle,
        wait_entered_tx: Option<mpsc::Sender<SocketRole>>,
    }

    impl PeekEventsTestHandler {
        fn new(peek: PeekHandle) -> Self {
            Self {
                peek,
                wait_entered_tx: None,
            }
        }
    }

    impl IpcHandler for PeekEventsTestHandler {
        fn handle(&self, role: SocketRole, req: RpcRequest) -> HandlerAction {
            match req {
                RpcRequest::Ping => HandlerAction::Reply(RpcResponse::Pong),
                RpcRequest::Status => {
                    let mut info = sample_status_info();
                    let snap = self.peek.snapshot();
                    info.boot_id = snap.boot_id;
                    info.status = snap.status.clone();
                    info.recent_events = self.peek.recent_events(10);
                    HandlerAction::Reply(RpcResponse::Status(info))
                }
                RpcRequest::Events {
                    since_seq,
                    limit,
                    wait_ms,
                } => {
                    if let Some(ms) = wait_ms.filter(|&ms| ms > 0)
                        && since_seq.is_some()
                    {
                        if let Some(tx) = &self.wait_entered_tx {
                            let _ = tx.send(role);
                        }
                        HandlerAction::WaitEvents {
                            peek: self.peek.clone(),
                            since_seq,
                            limit,
                            wait: Duration::from_millis(ms),
                        }
                    } else {
                        let (events, latest_seq, missed) = self.peek.events(since_seq, limit);
                        HandlerAction::Reply(RpcResponse::Events {
                            events,
                            latest_seq,
                            missed,
                            boot_id: self.peek.boot_id(),
                        })
                    }
                }
                RpcRequest::Scrub { verify_only } => HandlerAction::Reply(RpcResponse::Accepted {
                    job: Some(if verify_only {
                        OpKind::Verify
                    } else {
                        OpKind::Scrub
                    }),
                }),
                other => HandlerAction::Reply(RpcResponse::Error {
                    code: RpcErrorCode::InvalidRequest,
                    message: format!("unexpected test op: {other:?}"),
                }),
            }
        }
    }

    fn test_handler(req: RpcRequest) -> RpcResponse {
        match req {
            RpcRequest::Ping => RpcResponse::Pong,
            RpcRequest::Status => RpcResponse::Status(sample_status_info()),
            RpcRequest::Events { .. } => RpcResponse::Events {
                events: Vec::new(),
                latest_seq: 0,
                missed: 0,
                boot_id: 1,
            },
            RpcRequest::Scrub { verify_only } => RpcResponse::Accepted {
                job: Some(if verify_only {
                    OpKind::Verify
                } else {
                    OpKind::Scrub
                }),
            },
            RpcRequest::JobControl { .. } | RpcRequest::Stop { .. } => RpcResponse::Ok,
            RpcRequest::PreviewPlan { action } => RpcResponse::Plan(ActionPlan {
                summary: format!("plan {action:?}"),
                config_seqno: 7,
                target_fingerprint: "fp-7".into(),
                impacts: Vec::new(),
                required_confirmations: ConfirmFlags::default(),
            }),
            RpcRequest::Execute {
                expected_fingerprint,
                expected_seqno,
                ..
            } => {
                if expected_fingerprint == "fp-7" && expected_seqno == 7 {
                    RpcResponse::Ok
                } else {
                    RpcResponse::Error {
                        code: RpcErrorCode::Conflict,
                        message: "stale plan".into(),
                    }
                }
            }
        }
    }

    #[test]
    fn ping_status_and_plan_and_execute_roundtrip() {
        let path = sock_path("roundtrip");
        let server = serve_fn(&path, test_handler).unwrap();

        match request(&path, &RpcRequest::Ping).unwrap() {
            RpcResponse::Pong => {}
            other => panic!("expected Pong, got {other:?}"),
        }
        match request(&path, &RpcRequest::Status).unwrap() {
            RpcResponse::Status(info) => {
                assert_eq!(info.status.array_name, "arr");
                assert_eq!(info.status.dirty_regions, 3);
                assert_eq!(info.status.stats.dev_reads, 10);
                assert_eq!(info.uptime_ms, 10_000);
                assert_eq!(info.vdevs.len(), 1);
                assert_eq!(info.vdevs[0].guest_read_lat.count, 1);
                assert_eq!(info.vdevs[0].guest_write_lat.count, 1);
                assert_eq!(info.vdevs[0].guest_lat.count, 2);
            }
            other => panic!("expected Status, got {other:?}"),
        }

        let exec_res = plan_and_execute(
            &path,
            PlanAction::DiskFail { disk: "d0".into() },
            ConfirmFlags::default(),
        )
        .unwrap();
        assert!(matches!(exec_res, RpcResponse::Ok));

        server.shutdown().unwrap();
        assert!(!path.exists());
    }

    #[test]
    fn replaces_stale_socket_file() {
        let path = sock_path("stale");
        {
            let leaked = UnixListener::bind(&path).unwrap();
            drop(leaked);
        }
        assert!(path.exists());

        let server = serve_fn(&path, test_handler).unwrap();
        assert!(matches!(
            request(&path, &RpcRequest::Ping).unwrap(),
            RpcResponse::Pong
        ));
        server.shutdown().unwrap();
    }

    #[test]
    fn refuses_to_bind_over_a_live_socket() {
        let path = sock_path("live");
        let server = serve_fn(&path, test_handler).unwrap();
        assert!(matches!(
            request(&path, &RpcRequest::Ping).unwrap(),
            RpcResponse::Pong
        ));

        let err = match serve_fn(&path, test_handler) {
            Ok(_) => panic!("second serve must refuse a live socket"),
            Err(e) => e,
        };
        assert!(
            format!("{err:#}").contains("already served by a live daemon"),
            "unexpected refusal message: {err:#}"
        );
        assert!(matches!(
            request(&path, &RpcRequest::Ping).unwrap(),
            RpcResponse::Pong
        ));
        server.shutdown().unwrap();
    }

    #[test]
    fn connection_refused_when_no_server() {
        let path = sock_path("absent");
        assert!(!path.exists());
        assert!(request(&path, &RpcRequest::Ping).is_err());
        assert!(IpcClient::connect(&path).is_err());
    }

    #[test]
    fn malformed_request_and_frame_cap_rejected() {
        let path = sock_path("malformed");
        let server = serve_fn(&path, test_handler).unwrap();

        // Malformed JSON
        {
            let mut stream = UnixStream::connect(&path).unwrap();
            stream.write_all(b"{not json}\n").unwrap();
            stream.flush().unwrap();
            let mut line = String::new();
            BufReader::new(stream).read_line(&mut line).unwrap();
            let resp: WireResponse = serde_json::from_str(line.trim_end()).unwrap();
            assert!(matches!(
                resp.resp,
                RpcResponse::Error {
                    code: RpcErrorCode::InvalidRequest,
                    ..
                }
            ));
        }

        // Frame exceeding 1 MiB
        {
            let mut stream = UnixStream::connect(&path).unwrap();
            let huge = vec![b'a'; MAX_FRAME_BYTES + 128];
            let _ = stream.write_all(&huge);
            let _ = stream.write_all(b"\n");
            let _ = stream.flush();
            let mut line = String::new();
            BufReader::new(stream).read_line(&mut line).unwrap();
            let resp: WireResponse = serde_json::from_str(line.trim_end()).unwrap();
            assert!(matches!(
                resp.resp,
                RpcResponse::Error {
                    code: RpcErrorCode::InvalidRequest,
                    ..
                }
            ));
        }

        server.shutdown().unwrap();
    }

    #[test]
    fn version_mismatch_returns_unsupported_version_before_payload_decode() {
        let path = sock_path("version");
        let server = serve_fn(&path, test_handler).unwrap();

        let mut stream = UnixStream::connect(&path).unwrap();
        // Unknown future `op` variant paired with mismatched `protocol_version`:
        // server MUST reject with UnsupportedVersion before decoding `op`!
        stream
            .write_all(b"{\"protocol_version\":99,\"id\":42,\"op\":\"future_op_v99\"}\n")
            .unwrap();
        stream.flush().unwrap();

        let mut line = String::new();
        BufReader::new(stream).read_line(&mut line).unwrap();
        let resp: WireResponse = serde_json::from_str(line.trim_end()).unwrap();
        assert_eq!(resp.protocol_version, PROTOCOL_VERSION);
        assert_eq!(resp.id, Some(42));
        assert!(matches!(
            resp.resp,
            RpcResponse::Error {
                code: RpcErrorCode::UnsupportedVersion,
                ..
            }
        ));

        server.shutdown().unwrap();
    }

    #[test]
    fn two_socket_permissions_and_shutdown_cleanup() {
        // 1. mon_gid = None -> both admin.sock and mon.sock stay 0600, both unlink on shutdown.
        let admin_a = sock_path("perm_none_admin");
        let mon_a = sock_path("perm_none_mon");
        let srv_a = serve(&admin_a, Some((&mon_a, None)), FnHandler(test_handler)).unwrap();
        assert_eq!(mode_bits(&admin_a), 0o600);
        assert_eq!(mode_bits(&mon_a), 0o600);
        assert!(matches!(
            request(&admin_a, &RpcRequest::Ping).unwrap(),
            RpcResponse::Pong
        ));
        assert!(matches!(
            request(&mon_a, &RpcRequest::Ping).unwrap(),
            RpcResponse::Pong
        ));

        let own_meta = std::fs::metadata(&admin_a).unwrap();
        let own_uid = own_meta.uid();
        let own_gid = own_meta.gid();

        srv_a.shutdown().unwrap();
        assert!(!admin_a.exists());
        assert!(!mon_a.exists());

        // 2. mon_gid = Some(own_gid) -> chown succeeds, mon.sock upgrades to 0660.
        let admin_b = sock_path("perm_gid_admin");
        let mon_b = sock_path("perm_gid_mon");
        let srv_b = serve(
            &admin_b,
            Some((&mon_b, Some(own_gid))),
            FnHandler(test_handler),
        )
        .unwrap();
        assert_eq!(mode_bits(&admin_b), 0o600);
        assert_eq!(mode_bits(&mon_b), 0o660);
        assert_eq!(std::fs::metadata(&mon_b).unwrap().gid(), own_gid);
        srv_b.shutdown().unwrap();
        assert!(!admin_b.exists());
        assert!(!mon_b.exists());

        // 3. When non-root, an unowned mon_gid fails chown cleanly and keeps mon.sock at 0600.
        if own_uid != 0 {
            let admin_c = sock_path("perm_badgid_admin");
            let mon_c = sock_path("perm_badgid_mon");
            let srv_c = serve(
                &admin_c,
                Some((&mon_c, Some(4_000_000_000))),
                FnHandler(test_handler),
            )
            .unwrap();
            assert_eq!(mode_bits(&admin_c), 0o600);
            assert_eq!(mode_bits(&mon_c), 0o600);
            srv_c.shutdown().unwrap();
            assert!(!admin_c.exists());
            assert!(!mon_c.exists());
        }

        // 4. Rejects identical admin and mon socket paths.
        let dup_path = sock_path("dup");
        assert!(serve(&dup_path, Some((&dup_path, None)), FnHandler(test_handler)).is_err());

        // 5. Partial bind failure (mon_sock already live) rolls back newly bound admin_sock.
        let existing_mon = sock_path("existing_mon");
        let live_srv = serve_fn(&existing_mon, test_handler).unwrap();
        let rollback_admin = sock_path("rollback_admin");
        assert!(
            serve(
                &rollback_admin,
                Some((&existing_mon, None)),
                FnHandler(test_handler)
            )
            .is_err()
        );
        assert!(!rollback_admin.exists());
        live_srv.shutdown().unwrap();
    }

    #[test]
    fn observer_socket_enforces_read_only_allowlist_and_role() {
        struct RecordingHandler {
            seen: Mutex<Vec<(SocketRole, &'static str)>>,
        }

        impl IpcHandler for RecordingHandler {
            fn handle(&self, role: SocketRole, req: RpcRequest) -> HandlerAction {
                let tag = match &req {
                    RpcRequest::Ping => "ping",
                    RpcRequest::Status => "status",
                    RpcRequest::Events { .. } => "events",
                    RpcRequest::Scrub { .. } => "scrub",
                    RpcRequest::JobControl { .. } => "job_control",
                    RpcRequest::Stop { .. } => "stop",
                    RpcRequest::PreviewPlan { .. } => "preview_plan",
                    RpcRequest::Execute { .. } => "execute",
                };
                self.seen.lock().unwrap().push((role, tag));
                HandlerAction::Reply(test_handler(req))
            }
        }

        let handler = Arc::new(RecordingHandler {
            seen: Mutex::new(Vec::new()),
        });

        let admin_sock = sock_path("role_admin");
        let mon_sock = sock_path("role_mon");
        let server = serve(&admin_sock, Some((&mon_sock, None)), Arc::clone(&handler)).unwrap();

        // Observer allows Ping, Status, Events with SocketRole::Observer.
        assert!(matches!(
            request(&mon_sock, &RpcRequest::Ping).unwrap(),
            RpcResponse::Pong
        ));
        assert!(matches!(
            request(&mon_sock, &RpcRequest::Status).unwrap(),
            RpcResponse::Status(_)
        ));
        assert!(matches!(
            request(
                &mon_sock,
                &RpcRequest::Events {
                    since_seq: None,
                    limit: None,
                    wait_ms: None,
                }
            )
            .unwrap(),
            RpcResponse::Events { .. }
        ));

        // Observer rejects ALL mutating/admin RPCs with PermissionDenied before reaching handler.
        let mutating_reqs = [
            RpcRequest::Scrub { verify_only: false },
            RpcRequest::JobControl {
                op: OpKind::Scrub,
                action: JobAction::Pause,
            },
            RpcRequest::Stop {
                force: true,
                timeout_ms: 1000,
            },
            RpcRequest::PreviewPlan {
                action: PlanAction::DiskFail { disk: "d0".into() },
            },
            RpcRequest::Execute {
                action: PlanAction::DiskFail { disk: "d0".into() },
                expected_fingerprint: "fp-7".into(),
                expected_seqno: 7,
                confirm: ConfirmFlags::default(),
            },
        ];
        for req in &mutating_reqs {
            match request(&mon_sock, req).unwrap() {
                RpcResponse::Error {
                    code: RpcErrorCode::PermissionDenied,
                    ..
                } => {}
                other => panic!("expected PermissionDenied for {req:?}, got {other:?}"),
            }
        }

        // Admin permits both read-only and mutating RPCs with SocketRole::Admin.
        assert!(matches!(
            request(&admin_sock, &RpcRequest::Ping).unwrap(),
            RpcResponse::Pong
        ));
        for req in &mutating_reqs {
            let resp = request(&admin_sock, req).unwrap();
            assert!(
                !matches!(
                    resp,
                    RpcResponse::Error {
                        code: RpcErrorCode::PermissionDenied,
                        ..
                    }
                ),
                "admin socket unexpectedly denied {req:?}: {resp:?}"
            );
        }

        let recorded = handler.seen.lock().unwrap().clone();
        assert_eq!(
            recorded,
            vec![
                (SocketRole::Observer, "ping"),
                (SocketRole::Observer, "status"),
                (SocketRole::Observer, "events"),
                (SocketRole::Admin, "ping"),
                (SocketRole::Admin, "scrub"),
                (SocketRole::Admin, "job_control"),
                (SocketRole::Admin, "stop"),
                (SocketRole::Admin, "preview_plan"),
                (SocketRole::Admin, "execute"),
            ]
        );

        server.shutdown().unwrap();
    }

    #[test]
    fn independent_connection_limits_for_admin_and_observer() {
        let admin_sock = sock_path("cap_admin");
        let mon_sock = sock_path("cap_mon");
        let peek = sample_peek(333, "caps-pool");
        let (entered_tx, entered_rx) = mpsc::channel();

        let server = serve(
            &admin_sock,
            Some((&mon_sock, None)),
            PeekEventsTestHandler {
                peek: peek.clone(),
                wait_entered_tx: Some(entered_tx),
            },
        )
        .unwrap();

        // 1. Saturate all MAX_MON_CONNS slots with parked observer long-polls.
        let mut mon_waiters = Vec::with_capacity(MAX_MON_CONNS);
        for _ in 0..MAX_MON_CONNS {
            let p = mon_sock.clone();
            mon_waiters.push(std::thread::spawn(move || {
                IpcClient::new(&p)
                    .events(Some(0), None, Some(15_000))
                    .unwrap()
            }));
        }
        for _ in 0..MAX_MON_CONNS {
            let role = entered_rx.recv_timeout(Duration::from_secs(5)).unwrap();
            assert_eq!(role, SocketRole::Observer);
        }

        // 49th observer connection receives Conflict, while admin remains unaffected.
        assert!(matches!(
            request(&mon_sock, &RpcRequest::Ping).unwrap(),
            RpcResponse::Error {
                code: RpcErrorCode::Conflict,
                ..
            }
        ));
        assert!(matches!(
            request(&admin_sock, &RpcRequest::Ping).unwrap(),
            RpcResponse::Pong
        ));
        assert!(matches!(
            request(&admin_sock, &RpcRequest::Scrub { verify_only: false }).unwrap(),
            RpcResponse::Accepted {
                job: Some(OpKind::Scrub)
            }
        ));

        // Wake all 48 observer waiters and verify they drain cleanly.
        let ev1 = peek.emit_event(Severity::Info, EventKind::JobStarted { op: OpKind::Verify });
        for w in mon_waiters {
            let reply = w.join().unwrap();
            assert_eq!(reply.events, vec![ev1.clone()]);
        }

        // Brief spin-free wait for active_mon decrements to complete on reactor.
        let deadline = Instant::now() + Duration::from_secs(1);
        loop {
            match request(&mon_sock, &RpcRequest::Ping).unwrap() {
                RpcResponse::Pong => break,
                RpcResponse::Error {
                    code: RpcErrorCode::Conflict,
                    ..
                } if Instant::now() < deadline => {
                    std::thread::sleep(Duration::from_millis(5));
                }
                other => panic!("expected mon.sock recovery after waiters drained, got {other:?}"),
            }
        }

        // 2. Saturate all MAX_ADMIN_CONNS slots with parked admin long-polls.
        let cur_seq = ev1.seq;
        let mut admin_waiters = Vec::with_capacity(MAX_ADMIN_CONNS);
        for _ in 0..MAX_ADMIN_CONNS {
            let p = admin_sock.clone();
            admin_waiters.push(std::thread::spawn(move || {
                IpcClient::new(&p)
                    .events(Some(cur_seq), None, Some(15_000))
                    .unwrap()
            }));
        }
        for _ in 0..MAX_ADMIN_CONNS {
            let role = entered_rx.recv_timeout(Duration::from_secs(5)).unwrap();
            assert_eq!(role, SocketRole::Admin);
        }

        // 17th admin connection receives Conflict, while observer remains unaffected.
        assert!(matches!(
            request(&admin_sock, &RpcRequest::Ping).unwrap(),
            RpcResponse::Error {
                code: RpcErrorCode::Conflict,
                ..
            }
        ));
        assert!(matches!(
            request(&mon_sock, &RpcRequest::Ping).unwrap(),
            RpcResponse::Pong
        ));

        let ev2 = peek.emit_event(
            Severity::Error,
            EventKind::DiskFailed {
                disk: "d0".into(),
                reason: FailureReason::IoError,
                error: Some("eio".into()),
            },
        );
        for w in admin_waiters {
            let reply = w.join().unwrap();
            assert_eq!(reply.events, vec![ev2.clone()]);
        }

        server.shutdown().unwrap();
    }

    #[test]
    fn connect_read_only_and_request_read_only_fallback() {
        let admin_sock = sock_path("ro_admin");
        let mon_sock = sock_path("ro_mon");
        let server = serve(
            &admin_sock,
            Some((&mon_sock, None)),
            FnHandler(test_handler),
        )
        .unwrap();

        // 1. Both sockets reachable -> chooses admin_sock.
        let client = IpcClient::connect_read_only(&admin_sock, &mon_sock).unwrap();
        assert_eq!(client.path(), admin_sock.as_path());
        assert!(matches!(
            client.call(&RpcRequest::Ping).unwrap(),
            RpcResponse::Pong
        ));
        assert!(matches!(
            request_read_only(&admin_sock, &mon_sock, &RpcRequest::Status).unwrap(),
            RpcResponse::Status(_)
        ));

        // 2. Missing admin_sock (NotFound) -> falls back to mon_sock.
        let missing_admin = sock_path("ro_missing_admin");
        let ro_client = IpcClient::connect_read_only(&missing_admin, &mon_sock).unwrap();
        assert_eq!(ro_client.path(), mon_sock.as_path());
        assert!(matches!(
            ro_client.call(&RpcRequest::Ping).unwrap(),
            RpcResponse::Pong
        ));
        assert!(matches!(
            request_read_only(&missing_admin, &mon_sock, &RpcRequest::Status).unwrap(),
            RpcResponse::Status(_)
        ));

        // 3. When non-root, PermissionDenied on admin_sock falls back to mon_sock.
        if std::fs::metadata(&mon_sock).unwrap().uid() != 0 {
            let locked_dir =
                std::env::temp_dir().join(format!("ferraid_ro_locked_{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&locked_dir);
            std::fs::create_dir_all(&locked_dir).unwrap();

            struct RestoreDir(PathBuf);
            impl Drop for RestoreDir {
                fn drop(&mut self) {
                    let _ =
                        std::fs::set_permissions(&self.0, std::fs::Permissions::from_mode(0o700));
                    let _ = std::fs::remove_dir_all(&self.0);
                }
            }
            let _restore = RestoreDir(locked_dir.clone());

            let blocked_admin = locked_dir.join("admin.sock");
            std::fs::set_permissions(&locked_dir, std::fs::Permissions::from_mode(0o000)).unwrap();

            let ro_perm = IpcClient::connect_read_only(&blocked_admin, &mon_sock).unwrap();
            assert_eq!(ro_perm.path(), mon_sock.as_path());
            assert!(matches!(
                request_read_only(&blocked_admin, &mon_sock, &RpcRequest::Ping).unwrap(),
                RpcResponse::Pong
            ));
        }

        // 4. Both sockets missing -> error.
        let missing_mon = sock_path("ro_missing_mon");
        assert!(IpcClient::connect_read_only(&missing_admin, &missing_mon).is_err());
        assert!(request_read_only(&missing_admin, &missing_mon, &RpcRequest::Ping).is_err());

        server.shutdown().unwrap();
    }

    #[test]
    fn events_long_poll_wakes_immediately_on_emit_event() {
        let path = sock_path("events_wake");
        let peek = sample_peek(77, "wake-pool");
        let server = serve(&path, None, PeekEventsTestHandler::new(peek.clone())).unwrap();

        let bg_peek = peek.clone();
        let emitter = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(40));
            bg_peek.emit_event(Severity::Info, EventKind::JobStarted { op: OpKind::Verify })
        });

        let t0 = Instant::now();
        let reply = IpcClient::new(&path)
            .events(Some(0), None, Some(10_000))
            .unwrap();
        let elapsed = t0.elapsed();
        let emitted = emitter.join().unwrap();

        assert!(
            elapsed < Duration::from_secs(2),
            "long-poll must wake promptly on emit_event, took {elapsed:?}"
        );
        assert_eq!(reply.boot_id, 77);
        assert_eq!(reply.latest_seq, 1);
        assert_eq!(reply.missed, 0);
        assert_eq!(reply.events, vec![emitted]);

        server.shutdown().unwrap();
    }

    #[test]
    fn events_long_poll_returns_empty_on_idle_timeout() {
        let path = sock_path("events_idle");
        let peek = sample_peek(88, "idle-pool");
        let server = serve(&path, None, PeekEventsTestHandler::new(peek.clone())).unwrap();

        let t0 = Instant::now();
        let reply = IpcClient::new(&path)
            .events(Some(0), None, Some(120))
            .unwrap();
        let elapsed = t0.elapsed();

        assert!(
            elapsed >= Duration::from_millis(80) && elapsed < Duration::from_secs(2),
            "idle long-poll should return near 120ms, took {elapsed:?}"
        );
        assert_eq!(
            reply,
            EventsReply {
                events: Vec::new(),
                latest_seq: 0,
                missed: 0,
                boot_id: 88,
            }
        );

        server.shutdown().unwrap();
    }

    #[test]
    fn events_reports_missed_on_ring_overflow() {
        let path = sock_path("events_missed");
        let peek = sample_peek(99, "overflow-pool");
        for i in 0..(EVENT_RING_CAP + 25) {
            peek.emit_event(
                Severity::Info,
                EventKind::DiskFailed {
                    disk: format!("d{i}"),
                    reason: FailureReason::IoError,
                    error: None,
                },
            );
        }

        let server = serve(&path, None, PeekEventsTestHandler::new(peek.clone())).unwrap();

        let t0 = Instant::now();
        let reply = IpcClient::new(&path)
            .events(Some(0), None, Some(10_000))
            .unwrap();
        assert!(
            t0.elapsed() < Duration::from_millis(500),
            "missed > 0 must reply immediately without waiting"
        );
        assert_eq!(reply.boot_id, 99);
        assert_eq!(reply.missed, 25);
        assert_eq!(reply.latest_seq, (EVENT_RING_CAP + 25) as u64);
        assert_eq!(reply.events.len(), EVENT_RING_CAP);
        assert_eq!(reply.events[0].seq, 26);

        let limited = IpcClient::new(&path)
            .events(Some(0), Some(5), Some(10_000))
            .unwrap();
        assert_eq!(limited.missed, 25);
        assert_eq!(limited.events.len(), 5);
        assert_eq!(limited.events[0].seq, 26);

        server.shutdown().unwrap();
    }

    #[test]
    fn events_long_poll_wakes_cleanly_on_server_shutdown() {
        let path = sock_path("events_shutdown");
        let peek = sample_peek(111, "shutdown-pool");
        let server = serve(&path, None, PeekEventsTestHandler::new(peek.clone())).unwrap();

        let client_path = path.clone();
        let client_handle = std::thread::spawn(move || {
            let t0 = Instant::now();
            let reply = IpcClient::new(&client_path)
                .events(Some(0), None, Some(25_000))
                .unwrap();
            (reply, t0.elapsed())
        });

        std::thread::sleep(Duration::from_millis(50));
        let shut_t0 = Instant::now();
        server.shutdown().unwrap();
        let shut_elapsed = shut_t0.elapsed();

        let (reply, client_elapsed) = client_handle.join().unwrap();
        assert!(
            shut_elapsed < Duration::from_secs(2),
            "server.shutdown() must wake long-pollers promptly, took {shut_elapsed:?}"
        );
        assert!(
            client_elapsed < Duration::from_secs(2),
            "blocked client.events() must wake promptly on shutdown, took {client_elapsed:?}"
        );
        assert_eq!(
            reply,
            EventsReply {
                events: Vec::new(),
                latest_seq: 0,
                missed: 0,
                boot_id: 111,
            }
        );
    }

    #[derive(Debug)]
    enum HostileOutcome {
        ErrorReply(RpcErrorCode, String),
        CleanClose,
    }

    fn send_hostile_raw(
        sock: &Path,
        payload: &[u8],
        half_close_write: bool,
    ) -> Result<HostileOutcome> {
        let mut stream = UnixStream::connect(sock)?;
        stream.set_read_timeout(Some(Duration::from_secs(5)))?;
        stream.set_write_timeout(Some(Duration::from_secs(5)))?;

        for chunk in payload.chunks(32 * 1024) {
            match stream.write_all(chunk) {
                Ok(()) => {}
                Err(e)
                    if matches!(e.kind(), ErrorKind::BrokenPipe | ErrorKind::ConnectionReset) =>
                {
                    break;
                }
                Err(e) => return Err(e.into()),
            }
        }
        let _ = stream.flush();
        if half_close_write {
            let _ = stream.shutdown(Shutdown::Write);
        }

        let mut reader = BufReader::new(stream);
        let mut line = String::new();
        match reader.read_line(&mut line) {
            Ok(0) => Ok(HostileOutcome::CleanClose),
            Ok(_) => {
                let resp: WireResponse = serde_json::from_str(line.trim_end())
                    .with_context(|| format!("hostile reply must be valid WireResponse: {line}"))?;
                assert_eq!(resp.protocol_version, PROTOCOL_VERSION);
                match resp.resp {
                    RpcResponse::Error { code, message } => {
                        Ok(HostileOutcome::ErrorReply(code, message))
                    }
                    other => bail!("hostile input produced unexpected non-error reply: {other:?}"),
                }
            }
            Err(e) if e.kind() == ErrorKind::ConnectionReset => Ok(HostileOutcome::CleanClose),
            Err(e) => Err(e.into()),
        }
    }

    #[test]
    fn hostile_ndjson_frames_return_bounded_errors_and_preserve_long_poll_events() {
        let admin_sock = sock_path("hostile_admin");
        let mon_sock = sock_path("hostile_mon");
        let peek = sample_peek(222, "hostile-pool");
        let server = serve(
            &admin_sock,
            Some((&mon_sock, None)),
            PeekEventsTestHandler::new(peek.clone()),
        )
        .unwrap();

        // Start a concurrent long-polling observer before unleashing hostile traffic.
        let waiter_path = mon_sock.clone();
        let waiter = std::thread::spawn(move || {
            IpcClient::new(&waiter_path)
                .events(Some(0), None, Some(15_000))
                .unwrap()
        });
        std::thread::sleep(Duration::from_millis(30));

        // 1. Oversized terminated line (> 1 MiB) -> InvalidRequest
        let mut oversized_nl = vec![b'x'; MAX_FRAME_BYTES + 4096];
        oversized_nl.push(b'\n');
        match send_hostile_raw(&mon_sock, &oversized_nl, false).unwrap() {
            HostileOutcome::ErrorReply(code, msg) => {
                assert_eq!(code, RpcErrorCode::InvalidRequest);
                assert!(msg.contains("exceeds"), "got: {msg}");
            }
            other => panic!("expected InvalidRequest for oversized frame, got {other:?}"),
        }

        // 2. Oversized unterminated line (> 1 MiB)
        let oversized_no_nl = vec![b'y'; MAX_FRAME_BYTES + 4096];
        match send_hostile_raw(&mon_sock, &oversized_no_nl, false).unwrap() {
            HostileOutcome::ErrorReply(code, _) => assert_eq!(code, RpcErrorCode::InvalidRequest),
            HostileOutcome::CleanClose => {}
        }

        // 3. Truncated JSON, bad syntax, empty/whitespace lines, wrong field types
        let trunc_req =
            format!("{{\"protocol_version\":{PROTOCOL_VERSION},\"op\":\"stat").into_bytes();
        let bad_field_req = format!(
            "{{\"protocol_version\":{PROTOCOL_VERSION},\"op\":\"events\",\"since_seq\":\"bad\"}}\n"
        )
        .into_bytes();
        for (payload, half_close) in [
            (trunc_req.as_slice(), true),
            (b"{not valid json}\n".as_slice(), false),
            (b"\n".as_slice(), false),
            (b"   \r\n".as_slice(), false),
            (bad_field_req.as_slice(), false),
        ] {
            match send_hostile_raw(&mon_sock, payload, half_close).unwrap() {
                HostileOutcome::ErrorReply(code, _) => {
                    assert_eq!(code, RpcErrorCode::InvalidRequest)
                }
                other => panic!("expected InvalidRequest, got {other:?}"),
            }
        }

        // 4. Unsupported protocol version -> UnsupportedVersion
        match send_hostile_raw(
            &mon_sock,
            b"{\"protocol_version\":999,\"op\":\"future_op\"}\n",
            false,
        )
        .unwrap()
        {
            HostileOutcome::ErrorReply(code, _) => {
                assert_eq!(code, RpcErrorCode::UnsupportedVersion)
            }
            other => panic!("expected UnsupportedVersion, got {other:?}"),
        }

        // 5. Invalid UTF-8 (both newline-terminated and EOF-terminated) MUST
        //    reply with explicit `RpcErrorCode::InvalidRequest` rather than
        //    silently dropping the socket; immediate empty EOF stays CleanClose.
        match send_hostile_raw(&mon_sock, b"\xff\xfe\x80\x81\n", false).unwrap() {
            HostileOutcome::ErrorReply(RpcErrorCode::InvalidRequest, msg) => {
                assert!(msg.contains("UTF-8"), "got: {msg}");
            }
            other => panic!("expected InvalidRequest for invalid UTF-8 line, got {other:?}"),
        }
        match send_hostile_raw(&mon_sock, b"\xff\xfe\x80\x81", true).unwrap() {
            HostileOutcome::ErrorReply(RpcErrorCode::InvalidRequest, msg) => {
                assert!(msg.contains("UTF-8"), "got: {msg}");
            }
            other => panic!("expected InvalidRequest for invalid UTF-8 EOF, got {other:?}"),
        }
        assert!(matches!(
            send_hostile_raw(&mon_sock, b"", true).unwrap(),
            HostileOutcome::CleanClose
        ));

        // 6. Concurrent hostile storm across 68 connections on mon_sock (> MAX_MON_CONNS).
        let oversized_shared = Arc::new(oversized_nl);
        let concurrency = 68usize;
        let barrier = Arc::new(Barrier::new(concurrency));
        let storm_trunc =
            Arc::new(format!("{{\"protocol_version\":{PROTOCOL_VERSION},\"op\":\"pi").into_bytes());
        let mut workers = Vec::with_capacity(concurrency);
        for tid in 0..concurrency {
            let sock = mon_sock.clone();
            let bar = Arc::clone(&barrier);
            let big = Arc::clone(&oversized_shared);
            let trunc = Arc::clone(&storm_trunc);
            workers.push(std::thread::spawn(move || {
                bar.wait();
                let outcome = match tid % 6 {
                    0 => send_hostile_raw(&sock, &big, false),
                    1 => send_hostile_raw(&sock, &trunc, true),
                    2 => send_hostile_raw(&sock, b"{broken json\n", false),
                    3 => send_hostile_raw(&sock, b"\n", false),
                    4 => send_hostile_raw(&sock, b"", true),
                    _ => send_hostile_raw(&sock, b"\xff\xfe\xfd\n", false),
                };
                match outcome {
                    Ok(HostileOutcome::ErrorReply(code, _)) => assert!(matches!(
                        code,
                        RpcErrorCode::InvalidRequest
                            | RpcErrorCode::UnsupportedVersion
                            | RpcErrorCode::Conflict
                    )),
                    Ok(HostileOutcome::CleanClose) => {}
                    Err(e) => panic!("hostile storm client {tid} failed: {e:#}"),
                }
            }));
        }
        for w in workers {
            w.join().unwrap();
        }

        // Wake the parked long-poller and verify normal RPCs on admin_sock still work.
        let ev = peek.emit_event(
            Severity::Error,
            EventKind::DiskFailed {
                disk: "d0".into(),
                reason: FailureReason::IoError,
                error: None,
            },
        );
        let reply = waiter.join().unwrap();
        assert_eq!(reply.events, vec![ev]);
        assert!(matches!(
            request(&admin_sock, &RpcRequest::Ping).unwrap(),
            RpcResponse::Pong
        ));

        server.shutdown().unwrap();
    }

    #[test]
    fn client_rejects_oversized_response_frame_without_oom() {
        let path = sock_path("client_frame_cap");
        let _ = std::fs::remove_file(&path);
        let listener = UnixListener::bind(&path).unwrap();
        let _cleanup = UnlinkOnDrop(Some(path.clone()));

        let server = std::thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let mut req_line = String::new();
            let _ = BufReader::new(stream.try_clone().unwrap()).read_line(&mut req_line);
            // Stream > 2 MiB with NO newline; client must cap at MAX_FRAME_BYTES
            // and drop the connection without OOM.
            let chunk = vec![b'z'; 64 * 1024];
            for _ in 0..40 {
                if stream.write_all(&chunk).is_err() {
                    break;
                }
            }
            let _ = stream.flush();
        });

        let err = IpcClient::new(&path).ping().unwrap_err();
        assert!(
            matches!(
                err,
                RpcClientError::FrameTooLarge {
                    limit: MAX_FRAME_BYTES
                }
            ),
            "expected FrameTooLarge({MAX_FRAME_BYTES}), got: {err:?}"
        );
        server.join().unwrap();
    }

    #[test]
    fn connect_and_connect_read_only_use_single_accept() {
        fn spawn_counting_server(
            path: &Path,
            expected_accepts: usize,
        ) -> (Arc<AtomicUsize>, JoinHandle<()>) {
            let _ = std::fs::remove_file(path);
            let listener = UnixListener::bind(path).unwrap();
            let accepts = Arc::new(AtomicUsize::new(0));
            let accepts_bg = Arc::clone(&accepts);
            let handle = std::thread::spawn(move || {
                for _ in 0..expected_accepts {
                    let (mut stream, _) = listener.accept().unwrap();
                    accepts_bg.fetch_add(1, Ordering::SeqCst);
                    let mut req_line = String::new();
                    let n = BufReader::new(stream.try_clone().unwrap())
                        .read_line(&mut req_line)
                        .unwrap();
                    assert!(
                        n > 0,
                        "client must send a request on the accepted socket (no probe-drop)"
                    );
                    let wire_req: WireRequest = serde_json::from_str(req_line.trim_end()).unwrap();
                    let wire_resp = WireResponse::new(wire_req.id, test_handler(wire_req.req));
                    let mut bytes = serde_json::to_vec(&wire_resp).unwrap();
                    bytes.push(b'\n');
                    stream.write_all(&bytes).unwrap();
                    stream.flush().unwrap();
                }
            });
            (accepts, handle)
        }

        // 1. IpcClient::connect(&path) + ping() -> exactly 1 accept(), then a second call -> 2nd accept().
        let admin = sock_path("single_conn_admin");
        let _cleanup_admin = UnlinkOnDrop(Some(admin.clone()));
        let (accepts, srv) = spawn_counting_server(&admin, 2);
        let client = IpcClient::connect(&admin).unwrap();
        client.ping().unwrap();
        assert_eq!(accepts.load(Ordering::SeqCst), 1);
        client.ping().unwrap();
        srv.join().unwrap();
        assert_eq!(accepts.load(Ordering::SeqCst), 2);

        // 2. IpcClient::connect_read_only(missing_admin, &mon) + status() -> exactly 1 accept().
        let missing_admin = sock_path("single_conn_missing_admin");
        let mon = sock_path("single_conn_mon");
        let _cleanup_mon = UnlinkOnDrop(Some(mon.clone()));
        let (mon_accepts, mon_srv) = spawn_counting_server(&mon, 1);
        let ro = IpcClient::connect_read_only(&missing_admin, &mon).unwrap();
        assert_eq!(ro.path(), mon.as_path());
        let info = ro.status().unwrap();
        assert_eq!(info.status.array_name, "arr");
        mon_srv.join().unwrap();
        assert_eq!(mon_accepts.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn prepare_socket_path_rejects_non_socket_path() {
        let dir = std::env::temp_dir().join(format!(
            "ferraid_nonsock_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();

        // 1. Regular file at socket path -> IpcBindError::NotASocket, file untouched.
        let reg = dir.join("admin.sock");
        std::fs::write(&reg, b"do not delete").unwrap();
        let err = match serve_fn(&reg, test_handler) {
            Ok(_) => panic!("serve must refuse regular file at socket path"),
            Err(e) => e,
        };
        assert!(
            matches!(
                err.downcast_ref::<IpcBindError>(),
                Some(IpcBindError::NotASocket {
                    file_type: "regular file",
                    ..
                })
            ),
            "expected IpcBindError::NotASocket(regular file), got: {err:#}"
        );
        assert_eq!(std::fs::read(&reg).unwrap(), b"do not delete");

        // 2. Directory at socket path -> IpcBindError::NotASocket, dir untouched.
        let subdir = dir.join("dir.sock");
        std::fs::create_dir(&subdir).unwrap();
        let err = match serve_fn(&subdir, test_handler) {
            Ok(_) => panic!("serve must refuse directory at socket path"),
            Err(e) => e,
        };
        assert!(
            matches!(
                err.downcast_ref::<IpcBindError>(),
                Some(IpcBindError::NotASocket {
                    file_type: "directory",
                    ..
                })
            ),
            "expected IpcBindError::NotASocket(directory), got: {err:#}"
        );
        assert!(subdir.is_dir());

        // 3. Live socket -> IpcBindError::AlreadyServed.
        let live = sock_path("bind_live_typed");
        let srv = serve_fn(&live, test_handler).unwrap();
        let err = match serve_fn(&live, test_handler) {
            Ok(_) => panic!("second serve must fail"),
            Err(e) => e,
        };
        assert!(
            matches!(
                err.downcast_ref::<IpcBindError>(),
                Some(IpcBindError::AlreadyServed { .. })
            ),
            "expected IpcBindError::AlreadyServed, got: {err:#}"
        );
        srv.shutdown().unwrap();

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn typed_ipc_client_methods_and_error_variants() {
        let admin = sock_path("typed_admin");
        let mon = sock_path("typed_mon");
        let server = serve(&admin, Some((&mon, None)), FnHandler(test_handler)).unwrap();

        let client = IpcClient::new(&admin);
        client.ping().unwrap();
        let info = client.status().unwrap();
        assert_eq!(info.status.array_name, "arr");
        assert_eq!(client.scrub(false).unwrap(), Some(OpKind::Scrub));
        assert_eq!(client.scrub(true).unwrap(), Some(OpKind::Verify));
        client.job_control(OpKind::Scrub, JobAction::Pause).unwrap();
        client.stop(false, 1000).unwrap();

        let plan = client
            .preview_plan(PlanAction::DiskFail { disk: "d0".into() })
            .unwrap();
        assert_eq!(plan.config_seqno, 7);
        assert_eq!(plan.target_fingerprint, "fp-7");

        // Good execute -> Ok(None)
        assert_eq!(
            client
                .execute(
                    PlanAction::DiskFail { disk: "d0".into() },
                    "fp-7".into(),
                    7,
                    ConfirmFlags::default(),
                )
                .unwrap(),
            None
        );

        // Stale execute -> RpcClientError::Rpc { code: Conflict }
        let stale_err = client
            .execute(
                PlanAction::DiskFail { disk: "d0".into() },
                "wrong".into(),
                7,
                ConfirmFlags::default(),
            )
            .unwrap_err();
        assert!(matches!(
            stale_err,
            RpcClientError::Rpc {
                code: RpcErrorCode::Conflict,
                ..
            }
        ));

        // Observer socket rejects scrub with RpcClientError::Rpc { code: PermissionDenied }
        let obs = IpcClient::new(&mon);
        let perm_err = obs.scrub(false).unwrap_err();
        assert!(perm_err.is_permission_denied());
        assert!(matches!(
            perm_err,
            RpcClientError::Rpc {
                code: RpcErrorCode::PermissionDenied,
                ..
            }
        ));

        // Lazy IpcClient::read_only works without probing at construction
        let missing = sock_path("typed_missing_admin");
        let lazy_ro = IpcClient::read_only(&missing, &mon);
        lazy_ro.ping().unwrap();

        // Missing socket -> RpcClientError::NotRunning
        let not_running = IpcClient::new(&missing).ping().unwrap_err();
        assert!(matches!(not_running, RpcClientError::NotRunning { .. }));
        assert!(not_running.is_disconnected());
        assert!(!not_running.is_closed(false));
        assert!(not_running.is_closed(true));

        server.shutdown().unwrap();

        // Conflict variant returned directly from server -> RpcClientError::Conflict
        let conflict_sock = sock_path("typed_conflict");
        let conflict_srv = serve_fn(&conflict_sock, |_| {
            RpcResponse::Conflict(ConflictReason::PoolLocked {
                holder_pid: Some(99),
            })
        })
        .unwrap();
        let conf_err = IpcClient::new(&conflict_sock)
            .stop(false, 1000)
            .unwrap_err();
        assert!(matches!(
            conf_err,
            RpcClientError::Conflict(ConflictReason::PoolLocked {
                holder_pid: Some(99)
            })
        ));
        conflict_srv.shutdown().unwrap();

        // Immediate EOF from server -> RpcClientError::Disconnected
        let eof_sock = sock_path("typed_eof");
        let _cleanup_eof = UnlinkOnDrop(Some(eof_sock.clone()));
        let eof_listener = UnixListener::bind(&eof_sock).unwrap();
        let eof_srv = std::thread::spawn(move || {
            let (_stream, _) = eof_listener.accept().unwrap();
        });
        let disc_err = IpcClient::new(&eof_sock).ping().unwrap_err();
        assert!(matches!(disc_err, RpcClientError::Disconnected));
        assert!(disc_err.is_disconnected());
        assert!(disc_err.is_closed(false));
        eof_srv.join().unwrap();

        // Invalid UTF-8 response from server -> RpcClientError::Protocol
        let utf8_sock = sock_path("typed_bad_utf8");
        let _cleanup_utf8 = UnlinkOnDrop(Some(utf8_sock.clone()));
        let utf8_listener = UnixListener::bind(&utf8_sock).unwrap();
        let utf8_srv = std::thread::spawn(move || {
            let (mut stream, _) = utf8_listener.accept().unwrap();
            let mut req_line = String::new();
            let _ = BufReader::new(stream.try_clone().unwrap()).read_line(&mut req_line);
            let _ = stream.write_all(b"\xff\xfe\n");
            let _ = stream.flush();
        });
        let proto_err = IpcClient::new(&utf8_sock).ping().unwrap_err();
        assert!(matches!(proto_err, RpcClientError::Protocol(_)));
        utf8_srv.join().unwrap();

        // Stalled server -> RpcClientError::Timeout
        let timeout_sock = sock_path("typed_timeout");
        let _cleanup_timeout = UnlinkOnDrop(Some(timeout_sock.clone()));
        let timeout_listener = UnixListener::bind(&timeout_sock).unwrap();
        let (done_tx, done_rx) = mpsc::channel::<()>();
        let timeout_srv = std::thread::spawn(move || {
            let (_stream, _) = timeout_listener.accept().unwrap();
            let _ = done_rx.recv_timeout(Duration::from_secs(5));
        });
        let timeout_err = IpcClient::new(&timeout_sock)
            .call_timeout(&RpcRequest::Ping, Some(Duration::from_millis(50)))
            .unwrap_err();
        assert!(matches!(timeout_err, RpcClientError::Timeout));
        let _ = done_tx.send(());
        timeout_srv.join().unwrap();
    }
}
