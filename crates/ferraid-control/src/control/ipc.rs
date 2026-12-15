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
//!   newline-delimited JSON line capped strictly at [`MAX_FRAME_BYTES`] (1 MiB)
//!   with zero `dyn Trait`. [`WireHeader::protocol_version`] is checked against
//!   [`PROTOCOL_VERSION`] BEFORE decoding `RpcRequest` variants, returning
//!   [`RpcErrorCode::UnsupportedVersion`] on mismatch.
//! - **Inline reads, offloaded mutations, stateless long-polling:** Non-blocking
//!   read-only ops (`Ping`, `Status`, `Events`) execute inline on the `smol`
//!   reactor thread, while potentially blocking/mutating admin ops (`Scrub`,
//!   `JobControl`, `Execute`, `Stop`, `PreviewPlan`) run on `smol::unblock`.
//!   `Events` long-polls park cleanly on [`PeekHandle::listen_events`] +
//!   `smol::Timer` without per-client queues, clamping waits to
//!   [`MAX_LONG_POLL_WAIT`] (`30 s`).

use std::cell::Cell;
use std::future::Future;
use std::io::{self, BufRead, BufReader, Write};
use std::os::unix::fs::{FileTypeExt, PermissionsExt};
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread::JoinHandle;
use std::time::Duration;

use anyhow::{Context, Result, anyhow, bail, ensure};
use ferraid_datapath::coordinator::PeekHandle;
use ferraid_proto::rpc::{
    ArrayEvent, ConfirmFlags, PROTOCOL_VERSION, PlanAction, RpcErrorCode, RpcRequest, RpcResponse,
    WireHeader, WireRequest, WireResponse,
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
    /// True if this socket role permits mutating administrative RPCs.
    pub const fn is_admin(self) -> bool {
        matches!(self, Self::Admin)
    }

    /// True if `req` is permitted on a connection with this role.
    pub const fn allows(self, req: &RpcRequest) -> bool {
        match self {
            Self::Admin => true,
            Self::Observer => !needs_unblock(req),
        }
    }

    const fn label(self) -> &'static str {
        match self {
            Self::Admin => "admin",
            Self::Observer => "observer",
        }
    }
}

/// True for potentially blocking or mutating admin RPCs that must run on
/// `smol::unblock` rather than inline on the reactor thread.
const fn needs_unblock(req: &RpcRequest) -> bool {
    !matches!(
        req,
        RpcRequest::Ping | RpcRequest::Status | RpcRequest::Events { .. }
    )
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

/// Monomorphized server-side RPC handler (no `dyn Trait`).
pub trait IpcHandler: Send + Sync + 'static {
    fn handle(&self, role: SocketRole, req: RpcRequest) -> HandlerAction;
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
    let handler = Arc::new(handler);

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

/// Serve only `admin_sock` (`0600`) with a full [`IpcHandler`].
pub fn serve_admin_only<H: IpcHandler>(admin_sock: &Path, handler: H) -> Result<IpcServer> {
    serve(admin_sock, None, handler)
}

/// Serve only `admin_sock` (`0600`) with a simple single-reply closure handler.
pub fn serve_fn(
    admin_sock: &Path,
    f: impl Fn(RpcRequest) -> RpcResponse + Send + Sync + 'static,
) -> Result<IpcServer> {
    serve_admin_only(admin_sock, FnHandler(f))
}

fn prepare_socket_path(path: &Path) -> Result<()> {
    // Reclaim a stale socket left by a previous crash — NEVER steal a live one.
    if let Ok(meta) = std::fs::symlink_metadata(path)
        && meta.file_type().is_socket()
    {
        if socket_is_live(path) {
            bail!(
                "control socket {} is already served by a live daemon; refusing to \
                 bind over it (stop that daemon first)",
                path.display()
            );
        }
        let _ = std::fs::remove_file(path);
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

fn run_reactor<H: IpcHandler>(
    admin_listener: UnixListener,
    mon_listener: Option<UnixListener>,
    handler: Arc<H>,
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

async fn handle_connection<H: IpcHandler>(
    mut stream: smol::Async<UnixStream>,
    role: SocketRole,
    handler: Arc<H>,
    conn_stop_rx: smol::channel::Receiver<()>,
    stopping: Arc<AtomicBool>,
) -> Result<()> {
    // 1. Read one NDJSON request line capped strictly at 1 MiB.
    let raw_line =
        match with_timeout(IO_TIMEOUT, read_line_capped(&mut stream, MAX_FRAME_BYTES)).await {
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
    let action = if needs_unblock(&req) {
        log::info!("ipc admin request: op={req:?}");
        let h_dispatch = Arc::clone(&handler);
        smol::unblock(move || h_dispatch.handle(role, req)).await
    } else {
        handler.handle(role, req)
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

async fn read_line_capped(
    stream: &mut smol::Async<UnixStream>,
    max_bytes: usize,
) -> io::Result<LineRead> {
    let mut out = Vec::with_capacity(256);
    let mut chunk = [0u8; 4096];
    loop {
        let n = stream.read(&mut chunk).await?;
        if n == 0 {
            if out.is_empty() {
                return Ok(LineRead::Eof);
            }
            let s = String::from_utf8(out)
                .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
            return Ok(LineRead::Line(s));
        }
        if let Some(pos) = chunk[..n].iter().position(|&b| b == b'\n') {
            if out.len() + pos > max_bytes {
                return Ok(LineRead::TooLong);
            }
            out.extend_from_slice(&chunk[..pos]);
            if out.ends_with(b"\r") {
                out.pop();
            }
            let s = String::from_utf8(out)
                .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
            return Ok(LineRead::Line(s));
        }
        if out.len() + n > max_bytes {
            return Ok(LineRead::TooLong);
        }
        out.extend_from_slice(&chunk[..n]);
    }
}

async fn write_json_line_timeout<T: serde::Serialize>(
    stream: &mut smol::Async<UnixStream>,
    value: &T,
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

fn send_wire(
    mut stream: UnixStream,
    req: &RpcRequest,
    read_timeout: Option<Duration>,
    write_timeout: Option<Duration>,
) -> Result<RpcResponse> {
    stream.set_read_timeout(read_timeout).ok();
    stream.set_write_timeout(write_timeout).ok();

    let wire = WireRequest::new(req.clone());
    let mut bytes = serde_json::to_vec(&wire).context("serialize wire request")?;
    bytes.push(b'\n');
    stream.write_all(&bytes).context("write request")?;
    stream.flush().context("flush request")?;

    let mut reader = BufReader::new(stream);
    let mut line = String::new();
    let n = reader.read_line(&mut line).context("read response")?;
    if n == 0 {
        bail!("daemon closed the connection without responding");
    }
    let resp: WireResponse =
        serde_json::from_str(line.trim_end()).context("parse wire response")?;
    if resp.protocol_version != PROTOCOL_VERSION {
        bail!(
            "daemon protocol version {} != client version {}",
            resp.protocol_version,
            PROTOCOL_VERSION
        );
    }
    Ok(resp.resp)
}

fn open_read_only_stream(admin_sock: &Path, mon_sock: &Path) -> Result<(PathBuf, UnixStream)> {
    match UnixStream::connect(admin_sock) {
        Ok(stream) => Ok((admin_sock.to_path_buf(), stream)),
        Err(e)
            if matches!(
                e.kind(),
                io::ErrorKind::PermissionDenied | io::ErrorKind::NotFound
            ) =>
        {
            let stream = UnixStream::connect(mon_sock).with_context(|| {
                format!(
                    "connect to monitor socket {} (fallback after {} on {})",
                    mon_sock.display(),
                    e,
                    admin_sock.display()
                )
            })?;
            Ok((mon_sock.to_path_buf(), stream))
        }
        Err(e) => Err(e)
            .with_context(|| format!("connect to admin control socket {}", admin_sock.display())),
    }
}

/// Protocol v2 Unix-domain-socket NDJSON client.
#[derive(Debug, Clone)]
pub struct IpcClient {
    path: PathBuf,
}

impl IpcClient {
    pub fn new(path: impl Into<PathBuf>) -> Self {
        Self { path: path.into() }
    }

    /// Probe connectivity to `path` and return an [`IpcClient`] bound to it.
    pub fn connect(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let _stream = UnixStream::connect(path)
            .with_context(|| format!("connect to control socket {}", path.display()))?;
        Ok(Self {
            path: path.to_path_buf(),
        })
    }

    /// Connect for read-only observability, trying `admin_sock` first and
    /// falling back to `mon_sock` on `PermissionDenied` or `NotFound`.
    pub fn connect_read_only(admin_sock: &Path, mon_sock: &Path) -> Result<Self> {
        let (chosen, _stream) = open_read_only_stream(admin_sock, mon_sock)?;
        Ok(Self { path: chosen })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Execute one single-reply Protocol v2 RPC with default timeout.
    pub fn call(&self, req: &RpcRequest) -> Result<RpcResponse> {
        self.call_timeout(req, Some(IO_TIMEOUT))
    }

    /// Execute one single-reply Protocol v2 RPC with a custom read timeout.
    pub fn call_timeout(
        &self,
        req: &RpcRequest,
        read_timeout: Option<Duration>,
    ) -> Result<RpcResponse> {
        let stream = UnixStream::connect(&self.path)
            .with_context(|| format!("connect to control socket {}", self.path.display()))?;
        send_wire(stream, req, read_timeout, Some(IO_TIMEOUT))
    }

    /// Query pool events (optionally long-polling up to `wait_ms` when
    /// `since_seq` is `Some` and no newer events exist yet).
    pub fn events(
        &self,
        since_seq: Option<u64>,
        limit: Option<usize>,
        wait_ms: Option<u64>,
    ) -> Result<EventsReply> {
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
            RpcResponse::Error { code, message } => {
                bail!("events request failed ({code:?}): {message}")
            }
            other => bail!("unexpected response to events: {other:?}"),
        }
    }

    /// Execute an online stateless `PreviewPlan -> Execute` sequence over `admin.sock`.
    pub fn plan_and_execute(
        &self,
        action: PlanAction,
        confirm: ConfirmFlags,
    ) -> Result<RpcResponse> {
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
pub fn request(socket_path: &Path, req: &RpcRequest) -> Result<RpcResponse> {
    IpcClient::new(socket_path).call(req)
}

/// Send one Protocol v2 `RpcRequest` to `socket_path` with a custom read timeout.
pub fn request_timeout(
    socket_path: &Path,
    req: &RpcRequest,
    read_timeout: Option<Duration>,
) -> Result<RpcResponse> {
    IpcClient::new(socket_path).call_timeout(req, read_timeout)
}

/// Send one read-only Protocol v2 `RpcRequest`, trying `admin_sock` first and
/// falling back to `mon_sock` on `PermissionDenied` or `NotFound`.
pub fn request_read_only(
    admin_sock: &Path,
    mon_sock: &Path,
    req: &RpcRequest,
) -> Result<RpcResponse> {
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
) -> Result<RpcResponse> {
    let (_chosen, stream) = open_read_only_stream(admin_sock, mon_sock)?;
    send_wire(stream, req, read_timeout, Some(IO_TIMEOUT))
}

/// Two-step stateless `PreviewPlan -> Execute` over `socket_path`.
pub fn plan_and_execute(
    socket_path: &Path,
    action: PlanAction,
    confirm: ConfirmFlags,
) -> Result<RpcResponse> {
    IpcClient::new(socket_path).plan_and_execute(action, confirm)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::ErrorKind;
    use std::net::Shutdown;
    use std::os::unix::fs::MetadataExt;
    use std::sync::atomic::AtomicU64;
    use std::sync::{Barrier, Mutex, mpsc};
    use std::time::Instant;

    use ferraid_core::array::{ArrayStats, OpKind};
    use ferraid_core::meta::{Guid, MetadataMode, ParityScheme};
    use ferraid_datapath::coordinator::peek::{CoreSnapshot, EVENT_RING_CAP};
    use ferraid_proto::rpc::{
        ActionPlan, ArrayLiveTotals, DiskLiveRates, EventKind, FailureReason, JobAction,
        LatencyHist, Severity, StatusInfo, VdevStatus,
    };
    use ferraid_proto::status::{ArrayState, ArrayStatus, MetadataStatus};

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

    fn sample_status_info() -> StatusInfo {
        let mut guest_read_lat = LatencyHist::default();
        guest_read_lat.record_us(120);
        let mut guest_write_lat = LatencyHist::default();
        guest_write_lat.record_us(240);
        let guest_lat = guest_read_lat.merge(&guest_write_lat);

        StatusInfo {
            version: "test".into(),
            pid: std::process::id(),
            boot_id: 1,
            uptime_secs: 10,
            uptime_ms: 10_000,
            status: ArrayStatus {
                array_name: "arr".into(),
                array_guid: Guid([0u8; 32]),
                config_seqno: 1,
                state: ArrayState::Healthy,
                stats: ArrayStats {
                    dev_reads: 10,
                    dev_writes: 5,
                    ..Default::default()
                },
                dirty_regions: 3,
                members: Vec::new(),
                ops: Vec::new(),
                recent_jobs: Vec::new(),
                granule_size: 4096,
                region_size: 65536,
                parity_cover: 65536,
                metadata_mode: Default::default(),
                metadata: Default::default(),
                parity_scheme: Default::default(),
                read_only: false,
                intent_degraded: false,
                intent_degraded_members: Vec::new(),
                warnings: Vec::new(),
            },
            array_totals: ArrayLiveTotals::default(),
            disk_os: Vec::new(),
            vdevs: vec![VdevStatus {
                name: "d0".into(),
                dev_id: 0,
                bdev_path: "/dev/ublkb0".into(),
                symlink_path: None,
                size_bytes: 65536,
                mounts: Vec::new(),
                guest_lat,
                guest_read_lat,
                guest_write_lat,
                guest_rates: DiskLiveRates::default(),
            }],
            recent_events: Vec::new(),
        }
    }

    fn sample_peek(boot_id: u64, array_name: &str) -> PeekHandle {
        PeekHandle::new(CoreSnapshot {
            snapshot_version: 1,
            boot_id,
            started_at: Instant::now(),
            status: ArrayStatus {
                array_name: array_name.into(),
                array_guid: Guid([0xAA; 32]),
                config_seqno: 1,
                state: ArrayState::Healthy,
                stats: ArrayStats::default(),
                dirty_regions: 0,
                members: Vec::new(),
                ops: Vec::new(),
                recent_jobs: Vec::new(),
                granule_size: 4096,
                region_size: 65536,
                parity_cover: 65536,
                metadata_mode: MetadataMode::Gpt,
                metadata: MetadataStatus::default(),
                parity_scheme: ParityScheme::Native,
                read_only: false,
                intent_degraded: false,
                intent_degraded_members: Vec::new(),
                warnings: Vec::new(),
            },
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

        struct SharedHandler(Arc<RecordingHandler>);
        impl IpcHandler for SharedHandler {
            fn handle(&self, role: SocketRole, req: RpcRequest) -> HandlerAction {
                self.0.handle(role, req)
            }
        }

        let admin_sock = sock_path("role_admin");
        let mon_sock = sock_path("role_mon");
        let server = serve(
            &admin_sock,
            Some((&mon_sock, None)),
            SharedHandler(Arc::clone(&handler)),
        )
        .unwrap();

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
        let server = serve_admin_only(&path, PeekEventsTestHandler::new(peek.clone())).unwrap();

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
        let server = serve_admin_only(&path, PeekEventsTestHandler::new(peek.clone())).unwrap();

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

        let server = serve_admin_only(&path, PeekEventsTestHandler::new(peek.clone())).unwrap();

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
        let server = serve_admin_only(&path, PeekEventsTestHandler::new(peek.clone())).unwrap();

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

        // 5. Invalid UTF-8 and immediate empty EOF
        match send_hostile_raw(&mon_sock, b"\xff\xfe\x80\x81\n", false).unwrap() {
            HostileOutcome::CleanClose
            | HostileOutcome::ErrorReply(RpcErrorCode::InvalidRequest, _) => {}
            other => panic!("unexpected invalid UTF-8 outcome: {other:?}"),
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
}
