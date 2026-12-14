//! Control-plane IPC Protocol v2: single non-blocking `smol` Unix-domain-socket
//! NDJSON server & client (Design 02 §3.1 & §4.1–§4.2).
//!
//! Architecture & invariants:
//! - Single non-blocking `smol` reactor thread (`Async<UnixListener>` +
//!   `Async<UnixStream>`, max [`MAX_CONCURRENT_CONNS`] = 64 concurrent
//!   connections, [`MAX_FRAME_BYTES`] = 1 MiB frame cap, zero `dyn Trait`).
//! - Kernel `SO_PEERCRED` + `SO_PEERGROUPS` authentication
//!   ([`peer_auth::authenticate_peer`]) runs IMMEDIATELY on accept BEFORE
//!   reading a single byte from the peer. Unauthorized peers receive
//!   `RpcResponse::Error { code: PermissionDenied, .. }` and are closed.
//!   `PeerRole::ReadOnly` peers (`ferraid-mon`) are restricted to Ring-1
//!   read-only ops (`Ping`, `Status`, `Events`, `Subscribe`).
//! - [`WireHeader::protocol_version`] is verified against [`PROTOCOL_VERSION`]
//!   BEFORE decoding `RpcRequest` payload variants, returning
//!   [`RpcErrorCode::UnsupportedVersion`] on mismatch.
//! - Supports both single-reply RPCs (`WireResponse`) and newline-delimited
//!   [`StreamFrame`] streams (`Subscribe` over bounded [`SubscriberQueue`]s
//!   with `Lagged` backpressure notices, and mount-aware phased `Stop` keeping
//!   `pool.sock` open until teardown completes).

use std::cell::Cell;
use std::io::{self, BufRead, BufReader, Write};
use std::os::unix::fs::{FileTypeExt, PermissionsExt};
use std::os::unix::io::AsRawFd;
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread::JoinHandle;
use std::time::Duration;

use anyhow::{Context, Result, anyhow, bail};
use ferraid_proto::rpc::{
    ConfirmFlags, ConflictReason, PROTOCOL_VERSION, PlanAction, RpcErrorCode, RpcRequest,
    RpcResponse, StreamFrame, WireHeader, WireRequest, WireResponse,
};
use smol::io::{AsyncReadExt, AsyncWriteExt};

use crate::control::peer_auth::{GroupPolicy, PeerAuth, PeerRole, authenticate_peer};
use crate::datapath::coordinator::SubscriberQueue;

/// Maximum concurrent client connections accepted by the UDS server.
pub const MAX_CONCURRENT_CONNS: usize = 64;
/// Maximum NDJSON request frame size in bytes (1 MiB, Design 02 §4.1).
pub const MAX_FRAME_BYTES: usize = 1 << 20;
/// Default client/server read & write timeout for single-reply RPCs.
const IO_TIMEOUT: Duration = Duration::from_secs(5);
/// Per-write timeout for streaming frames (`Subscribe` / phased `Stop`).
const STREAM_WRITE_TIMEOUT: Duration = Duration::from_secs(10);
/// Short timeout for the stale-socket liveness probe so a wedged peer never
/// stalls `serve`.
const PROBE_TIMEOUT: Duration = Duration::from_millis(500);

/// Result produced by an [`IpcHandler`] for a validated `(PeerAuth, RpcRequest)`.
#[allow(clippy::large_enum_variant)]
pub enum HandlerAction {
    /// Emit one `WireResponse` NDJSON line and close the connection.
    Reply(RpcResponse),
    /// Switch the connection into `Subscribe` streaming mode, writing every
    /// [`StreamFrame`] pulled from `queue` until closed or peer disconnects.
    /// On disconnect, [`IpcHandler::on_unsubscribe`] is invoked with `sub_id`.
    Stream {
        sub_id: u64,
        queue: Arc<SubscriberQueue>,
    },
    /// Switch the connection into phased `Stop` streaming mode, writing every
    /// [`StreamFrame`] (`StopPhase` ... `Done`) pulled from `rx` while keeping
    /// `pool.sock` open until teardown finishes.
    StopStream {
        rx: smol::channel::Receiver<StreamFrame>,
    },
}

/// Monomorphized server-side RPC handler (no `dyn Trait`).
pub trait IpcHandler: Send + Sync + 'static {
    fn handle(&self, peer: PeerAuth, req: RpcRequest) -> HandlerAction;

    /// Called when a `HandlerAction::Stream` client disconnects or the server
    /// shuts down.
    fn on_unsubscribe(&self, _sub_id: u64) {}
}

struct FnHandler<F>(F);

impl<F> IpcHandler for FnHandler<F>
where
    F: Fn(RpcRequest) -> RpcResponse + Send + Sync + 'static,
{
    fn handle(&self, _peer: PeerAuth, req: RpcRequest) -> HandlerAction {
        HandlerAction::Reply((self.0)(req))
    }
}

/// Running non-blocking `smol` control-socket server. Dropping or calling
/// [`Self::shutdown`] cleanly wakes the reactor, closes active streams, joins
/// the thread, and unlinks the socket path when `unlink_on_drop` is true.
pub struct IpcServer {
    shutdown_tx: Option<smol::channel::Sender<()>>,
    stopping: Arc<AtomicBool>,
    thread: Option<JoinHandle<()>>,
    path: Option<PathBuf>,
    unlink_on_drop: bool,
}

impl IpcServer {
    /// Stop the server cleanly, join its reactor thread, and remove the socket
    /// when `unlink_on_drop` was set.
    pub fn shutdown(mut self) -> Result<()> {
        self.do_shutdown()
    }

    fn do_shutdown(&mut self) -> Result<()> {
        self.stopping.store(true, Ordering::Release);
        drop(self.shutdown_tx.take());
        if let Some(thread) = self.thread.take() {
            thread
                .join()
                .map_err(|_| anyhow!("ipc reactor thread panicked"))?;
        }
        if self.unlink_on_drop
            && let Some(ref path) = self.path
        {
            let _ = std::fs::remove_file(path);
        }
        Ok(())
    }
}

impl Drop for IpcServer {
    fn drop(&mut self) {
        if let Err(e) = self.do_shutdown() {
            log::error!("error shutting down ipc server: {e:#}");
        }
    }
}

/// Serve a simple single-reply closure handler using the system [`GroupPolicy`]
/// (`root` / `ferraid` / `ferraid-mon`).
pub fn serve(
    socket_path: &Path,
    handler: impl Fn(RpcRequest) -> RpcResponse + Send + Sync + 'static,
) -> Result<IpcServer> {
    serve_with_policy(socket_path, GroupPolicy::from_system(), handler)
}

/// Serve a simple single-reply closure handler with an explicit [`GroupPolicy`].
pub fn serve_with_policy(
    socket_path: &Path,
    policy: GroupPolicy,
    handler: impl Fn(RpcRequest) -> RpcResponse + Send + Sync + 'static,
) -> Result<IpcServer> {
    serve_v2(socket_path, policy, FnHandler(handler))
}

/// Serve a full Protocol v2 [`IpcHandler`] (supporting streaming `Subscribe`
/// and phased `Stop`) on a single non-blocking `smol` UDS reactor thread.
pub fn serve_v2<H: IpcHandler>(
    socket_path: &Path,
    policy: GroupPolicy,
    handler: H,
) -> Result<IpcServer> {
    // Reclaim a stale socket left by a previous crash — NEVER steal a live one.
    if let Ok(meta) = std::fs::symlink_metadata(socket_path)
        && meta.file_type().is_socket()
    {
        if socket_is_live(socket_path) {
            bail!(
                "control socket {} is already served by a live daemon; refusing to \
                 bind over it (stop that daemon first)",
                socket_path.display()
            );
        }
        let _ = std::fs::remove_file(socket_path);
    }

    if let Some(parent) = socket_path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)
            .with_context(|| format!("create socket parent dir {}", parent.display()))?;
    }

    let listener = UnixListener::bind(socket_path)
        .with_context(|| format!("bind control socket {}", socket_path.display()))?;
    // Allow non-root `ferraid` / `ferraid-mon` users to reach `connect(2)`;
    // kernel `SO_PEERCRED` + `SO_PEERGROUPS` enforces authorization on accept.
    if let Err(e) = std::fs::set_permissions(socket_path, std::fs::Permissions::from_mode(0o666)) {
        log::warn!(
            "could not chmod 0666 control socket {}: {e}",
            socket_path.display()
        );
    }

    serve_v2_listener_inner(
        listener,
        Some(socket_path.to_path_buf()),
        policy,
        true,
        handler,
    )
}

/// Serve a full Protocol v2 [`IpcHandler`] over an already-bound listening
/// [`UnixListener`] (e.g. a systemd socket-activated fd from `LISTEN_FDS`).
///
/// When `unlink_on_drop` is `false`, shutting down or dropping the returned
/// [`IpcServer`] stops the accept reactor without unlinking the filesystem
/// socket path (preserving systemd-managed sockets such as
/// `/run/ferraid/admin.sock`).
pub fn serve_v2_listener<H: IpcHandler>(
    listener: UnixListener,
    policy: GroupPolicy,
    unlink_on_drop: bool,
    handler: H,
) -> Result<IpcServer> {
    let path = listener
        .local_addr()
        .ok()
        .and_then(|addr| addr.as_pathname().map(Path::to_path_buf));
    serve_v2_listener_inner(listener, path, policy, unlink_on_drop, handler)
}

fn serve_v2_listener_inner<H: IpcHandler>(
    listener: UnixListener,
    path: Option<PathBuf>,
    policy: GroupPolicy,
    unlink_on_drop: bool,
    handler: H,
) -> Result<IpcServer> {
    let (shutdown_tx, shutdown_rx) = smol::channel::bounded::<()>(1);
    let stopping = Arc::new(AtomicBool::new(false));
    let handler = Arc::new(handler);

    let thread = {
        let stopping = stopping.clone();
        std::thread::Builder::new()
            .name("ferraid-ipc".into())
            .spawn(move || {
                if let Err(e) = run_reactor(listener, policy, handler, shutdown_rx, stopping) {
                    log::error!("ipc reactor exited with error: {e:#}");
                }
            })
            .context("spawn ipc reactor thread")?
    };

    Ok(IpcServer {
        shutdown_tx: Some(shutdown_tx),
        stopping,
        thread: Some(thread),
        path,
        unlink_on_drop,
    })
}

/// Conservative stale-socket probe: only `ConnectionRefused` certifies a socket
/// stale. Any successful connect counts as live; sends a Protocol v2 `Ping` as
/// best-effort confirmation.
fn socket_is_live(path: &Path) -> bool {
    let mut stream = match UnixStream::connect(path) {
        Ok(s) => s,
        Err(e) if e.kind() == io::ErrorKind::ConnectionRefused => return false,
        Err(_) => return true,
    };
    stream.set_read_timeout(Some(PROBE_TIMEOUT)).ok();
    stream.set_write_timeout(Some(PROBE_TIMEOUT)).ok();
    if let Ok(mut bytes) = serde_json::to_vec(&WireRequest::new(RpcRequest::Ping)) {
        bytes.push(b'\n');
        if stream
            .write_all(&bytes)
            .and_then(|_| stream.flush())
            .is_ok()
        {
            let mut line = String::new();
            if let Ok(n) = BufReader::new(&mut stream).read_line(&mut line)
                && n > 0
                && matches!(
                    serde_json::from_str::<WireResponse>(line.trim_end()),
                    Ok(WireResponse {
                        resp: RpcResponse::Pong,
                        ..
                    })
                )
            {
                log::warn!(
                    "control socket {} answered a Ping (live daemon)",
                    path.display()
                );
            }
        }
    }
    true
}

// ---- Non-blocking smol Reactor ---------------------------------------------

enum AcceptOrShutdown {
    Accepted(io::Result<(smol::Async<UnixStream>, std::os::unix::net::SocketAddr)>),
    Shutdown,
}

enum ReadOrTimeout {
    Read(io::Result<LineRead>),
    Timeout,
}

enum LineRead {
    Line(String),
    Eof,
    TooLong,
}

enum WriteOrTimeout {
    Done(io::Result<()>),
    Timeout,
}

#[allow(clippy::large_enum_variant)]
enum NextFrameOrStop {
    Frame(Option<StreamFrame>),
    Shutdown,
}

struct ActiveConnGuard {
    active: Rc<Cell<usize>>,
}

impl Drop for ActiveConnGuard {
    fn drop(&mut self) {
        self.active.set(self.active.get().saturating_sub(1));
    }
}

struct UnsubGuard<H: IpcHandler> {
    handler: Arc<H>,
    sub_id: u64,
    queue: Arc<SubscriberQueue>,
}

impl<H: IpcHandler> Drop for UnsubGuard<H> {
    fn drop(&mut self) {
        self.queue.close();
        self.handler.on_unsubscribe(self.sub_id);
    }
}

fn run_reactor<H: IpcHandler>(
    listener: UnixListener,
    policy: GroupPolicy,
    handler: Arc<H>,
    shutdown_rx: smol::channel::Receiver<()>,
    stopping: Arc<AtomicBool>,
) -> Result<()> {
    let listener = smol::Async::new(listener).context("wrap UnixListener in smol::Async")?;
    let exe = Rc::new(smol::LocalExecutor::new());
    let active_conns = Rc::new(Cell::new(0usize));
    let (conn_stop_tx, conn_stop_rx) = smol::channel::bounded::<()>(1);

    let exe_run = exe.clone();
    smol::block_on(exe_run.run(async move {
        loop {
            let next = smol::future::race(
                async { AcceptOrShutdown::Accepted(listener.accept().await) },
                async {
                    let _ = shutdown_rx.recv().await;
                    AcceptOrShutdown::Shutdown
                },
            )
            .await;

            match next {
                AcceptOrShutdown::Shutdown => break,
                AcceptOrShutdown::Accepted(Ok((stream, _addr))) => {
                    if active_conns.get() >= MAX_CONCURRENT_CONNS {
                        let mut s = stream;
                        exe.spawn(async move {
                            let resp = WireResponse::new(
                                None,
                                RpcResponse::Error {
                                    code: RpcErrorCode::Conflict,
                                    message: format!(
                                        "max concurrent IPC connections ({MAX_CONCURRENT_CONNS}) reached"
                                    ),
                                },
                            );
                            let _ = write_json_line_timeout(&mut s, &resp, IO_TIMEOUT).await;
                        })
                        .detach();
                        continue;
                    }

                    active_conns.set(active_conns.get() + 1);
                    let guard = ActiveConnGuard {
                        active: active_conns.clone(),
                    };
                    let handler = Arc::clone(&handler);
                    let stop_rx = conn_stop_rx.clone();
                    let stopping_flag = Arc::clone(&stopping);
                    exe.spawn(async move {
                        let _guard = guard;
                        if let Err(e) = handle_connection(
                            stream,
                            policy,
                            handler,
                            stop_rx,
                            stopping_flag,
                        )
                        .await
                        {
                            log::debug!("ipc connection ended: {e:#}");
                        }
                    })
                    .detach();
                }
                AcceptOrShutdown::Accepted(Err(e)) => {
                    if stopping.load(Ordering::Acquire) {
                        break;
                    }
                    log::warn!("ipc accept error: {e}");
                    smol::Timer::after(Duration::from_millis(10)).await;
                }
            }
        }

        // Listener stopped: wake all long-lived streaming tasks so they close
        // cleanly and give active connections a brief grace period to flush.
        drop(listener);
        drop(conn_stop_tx);
        let deadline = std::time::Instant::now() + Duration::from_millis(500);
        while active_conns.get() > 0 && std::time::Instant::now() < deadline {
            smol::Timer::after(Duration::from_millis(5)).await;
        }
    }));

    Ok(())
}

async fn handle_connection<H: IpcHandler>(
    mut stream: smol::Async<UnixStream>,
    policy: GroupPolicy,
    handler: Arc<H>,
    conn_stop_rx: smol::channel::Receiver<()>,
    stopping: Arc<AtomicBool>,
) -> Result<()> {
    // 1. Authenticate peer via kernel SO_PEERCRED + SO_PEERGROUPS BEFORE
    //    reading a single byte from the socket (Design 02 §3.1).
    let peer = match authenticate_peer(stream.as_raw_fd(), &policy) {
        Ok(auth) => auth,
        Err(auth_err) => {
            log::warn!("ipc auth rejected: {auth_err}");
            let resp = WireResponse::new(
                None,
                RpcResponse::Error {
                    code: RpcErrorCode::PermissionDenied,
                    message: auth_err.to_string(),
                },
            );
            let _ = write_json_line_timeout(&mut stream, &resp, IO_TIMEOUT).await;
            return Ok(());
        }
    };

    // 2. Read one NDJSON request line capped strictly at 1 MiB.
    let raw_line = match smol::future::race(
        async { ReadOrTimeout::Read(read_line_capped(&mut stream, MAX_FRAME_BYTES).await) },
        async {
            smol::Timer::after(IO_TIMEOUT).await;
            ReadOrTimeout::Timeout
        },
    )
    .await
    {
        ReadOrTimeout::Timeout => {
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
        ReadOrTimeout::Read(Ok(LineRead::Eof)) => return Ok(()),
        ReadOrTimeout::Read(Ok(LineRead::TooLong)) => {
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
        ReadOrTimeout::Read(Ok(LineRead::Line(line))) => line,
        ReadOrTimeout::Read(Err(e)) => return Err(e).context("read ipc request"),
    };

    // 3. Validate `protocol_version == PROTOCOL_VERSION` BEFORE decoding
    //    `RpcRequest` payload variants (Design 02 §4.1).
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

    // 4. Enforce Ring-1 ReadOnly vs Ring-2 Admin role before invoking handler.
    if peer.role == PeerRole::ReadOnly && !wire_req.req.is_read_only() {
        log::warn!(
            "ipc permission denied: pid={} uid={} gid={} role=read_only attempted mutating op {:?}",
            peer.pid,
            peer.uid,
            peer.gid,
            wire_req.req
        );
        let resp = WireResponse::new(
            wire_req.id,
            RpcResponse::Error {
                code: RpcErrorCode::PermissionDenied,
                message: "permission denied: read-only peer cannot execute mutating RPC".into(),
            },
        );
        write_json_line_timeout(&mut stream, &resp, IO_TIMEOUT).await?;
        return Ok(());
    }

    if !wire_req.req.is_read_only() {
        log::info!(
            "ipc admin request: pid={} uid={} gid={} op={:?}",
            peer.pid,
            peer.uid,
            peer.gid,
            wire_req.req
        );
    }

    // 5. Dispatch on smol's blocking pool so slow coordinator operations never
    //    stall the single-threaded UDS reactor (`Ping`/`Status`/`Stop`).
    let req_id = wire_req.id;
    let req = wire_req.req;
    let h_dispatch = Arc::clone(&handler);
    let action = smol::unblock(move || h_dispatch.handle(peer, req)).await;

    match action {
        HandlerAction::Reply(resp) => {
            let wire = WireResponse::new(req_id, resp);
            write_json_line_timeout(&mut stream, &wire, IO_TIMEOUT).await?;
        }
        HandlerAction::Stream { sub_id, queue } => {
            let _unsub = UnsubGuard {
                handler: Arc::clone(&handler),
                sub_id,
                queue: Arc::clone(&queue),
            };
            loop {
                if stopping.load(Ordering::Acquire) {
                    break;
                }
                let next = smol::future::race(
                    async { NextFrameOrStop::Frame(queue.next_frame().await) },
                    async {
                        let _ = conn_stop_rx.recv().await;
                        NextFrameOrStop::Shutdown
                    },
                )
                .await;
                match next {
                    NextFrameOrStop::Shutdown | NextFrameOrStop::Frame(None) => break,
                    NextFrameOrStop::Frame(Some(frame)) => {
                        let is_done = matches!(frame, StreamFrame::Done { .. });
                        if write_json_line_timeout(&mut stream, &frame, STREAM_WRITE_TIMEOUT)
                            .await
                            .is_err()
                        {
                            break;
                        }
                        if is_done {
                            break;
                        }
                    }
                }
            }
        }
        HandlerAction::StopStream { rx } => {
            while let Ok(frame) = rx.recv().await {
                let is_done = matches!(frame, StreamFrame::Done { .. });
                if write_json_line_timeout(&mut stream, &frame, STREAM_WRITE_TIMEOUT)
                    .await
                    .is_err()
                {
                    break;
                }
                if is_done {
                    break;
                }
            }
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
    let res = smol::future::race(
        async {
            WriteOrTimeout::Done(
                async {
                    stream.write_all(&bytes).await?;
                    stream.flush().await
                }
                .await,
            )
        },
        async {
            smol::Timer::after(timeout).await;
            WriteOrTimeout::Timeout
        },
    )
    .await;
    match res {
        WriteOrTimeout::Done(Ok(())) => Ok(()),
        WriteOrTimeout::Done(Err(e)) => Err(e).context("write ipc frame"),
        WriteOrTimeout::Timeout => bail!("timed out writing ipc frame"),
    }
}

// ---- Protocol v2 Client & Compatibility Shims ------------------------------

/// Terminal outcome of [`IpcClient::stop_stream`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StopClientOutcome {
    Done {
        exit_code: u8,
        message: Option<String>,
    },
    Conflict(ConflictReason),
    Error {
        code: RpcErrorCode,
        message: String,
    },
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
        let mut stream = UnixStream::connect(&self.path)
            .with_context(|| format!("connect to control socket {}", self.path.display()))?;
        stream.set_read_timeout(read_timeout).ok();
        stream.set_write_timeout(Some(IO_TIMEOUT)).ok();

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

    /// Open a streaming `Subscribe` connection, invoking `on_frame` for each
    /// [`StreamFrame`] until `on_frame` returns `Ok(false)`, `Done` arrives,
    /// or the server closes the stream.
    pub fn subscribe(
        &self,
        since_event_seq: Option<u64>,
        metrics_interval_ms: Option<u64>,
        status_interval_ms: Option<u64>,
        read_timeout: Option<Duration>,
        mut on_frame: impl FnMut(StreamFrame) -> Result<bool>,
    ) -> Result<()> {
        let mut stream = UnixStream::connect(&self.path)
            .with_context(|| format!("connect to control socket {}", self.path.display()))?;
        stream.set_read_timeout(read_timeout).ok();
        stream.set_write_timeout(Some(IO_TIMEOUT)).ok();

        let wire = WireRequest::new(RpcRequest::Subscribe {
            since_event_seq,
            metrics_interval_ms,
            status_interval_ms,
        });
        let mut bytes = serde_json::to_vec(&wire).context("serialize subscribe request")?;
        bytes.push(b'\n');
        stream
            .write_all(&bytes)
            .context("write subscribe request")?;
        stream.flush().context("flush subscribe request")?;

        let mut reader = BufReader::new(stream);
        let mut line = String::new();
        loop {
            line.clear();
            let n = reader.read_line(&mut line).context("read stream frame")?;
            if n == 0 {
                return Ok(());
            }
            let trimmed = line.trim_end();
            // Rejections (PermissionDenied, UnsupportedVersion, Error) come as
            // a WireResponse instead of StreamFrame.
            if let Ok(wire_resp) = serde_json::from_str::<WireResponse>(trimmed) {
                match wire_resp.resp {
                    RpcResponse::Error { code, message } => {
                        bail!("subscribe rejected ({code:?}): {message}");
                    }
                    other => bail!("unexpected non-stream response to subscribe: {other:?}"),
                }
            }
            let frame: StreamFrame =
                serde_json::from_str(trimmed).context("parse subscribe stream frame")?;
            let is_done = matches!(frame, StreamFrame::Done { .. });
            let keep_going = on_frame(frame)?;
            if !keep_going || is_done {
                return Ok(());
            }
        }
    }

    /// Send a mount-aware phased `Stop` request, streaming `StopPhase` frames
    /// to `on_frame` until `Done`, `Conflict(MountedVdevs)`, or `Error`.
    pub fn stop_stream(
        &self,
        force: bool,
        timeout_ms: u64,
        mut on_frame: impl FnMut(StreamFrame),
    ) -> Result<StopClientOutcome> {
        let mut stream = UnixStream::connect(&self.path)
            .with_context(|| format!("connect to control socket {}", self.path.display()))?;
        let read_to = if timeout_ms > 0 {
            Some(Duration::from_millis(timeout_ms).max(Duration::from_secs(10)))
        } else {
            Some(Duration::from_secs(300))
        };
        stream.set_read_timeout(read_to).ok();
        stream.set_write_timeout(Some(IO_TIMEOUT)).ok();

        let wire = WireRequest::new(RpcRequest::Stop { force, timeout_ms });
        let mut bytes = serde_json::to_vec(&wire).context("serialize stop request")?;
        bytes.push(b'\n');
        stream.write_all(&bytes).context("write stop request")?;
        stream.flush().context("flush stop request")?;

        let mut reader = BufReader::new(stream);
        let mut line = String::new();
        loop {
            line.clear();
            let n = reader.read_line(&mut line).context("read stop response")?;
            if n == 0 {
                return Ok(StopClientOutcome::Done {
                    exit_code: 0,
                    message: None,
                });
            }
            let trimmed = line.trim_end();
            if let Ok(wire_resp) = serde_json::from_str::<WireResponse>(trimmed) {
                return match wire_resp.resp {
                    RpcResponse::Ok => Ok(StopClientOutcome::Done {
                        exit_code: 0,
                        message: None,
                    }),
                    RpcResponse::Conflict(reason) => Ok(StopClientOutcome::Conflict(reason)),
                    RpcResponse::Error { code, message } => {
                        Ok(StopClientOutcome::Error { code, message })
                    }
                    other => bail!("unexpected response to stop: {other:?}"),
                };
            }
            let frame: StreamFrame =
                serde_json::from_str(trimmed).context("parse stop stream frame")?;
            match frame {
                StreamFrame::Done { exit_code, message } => {
                    on_frame(StreamFrame::Done {
                        exit_code,
                        message: message.clone(),
                    });
                    return Ok(StopClientOutcome::Done { exit_code, message });
                }
                other => on_frame(other),
            }
        }
    }

    /// Execute a Ring-2 two-step `Plan -> Execute` sequence over `pool.sock`.
    pub fn plan_and_execute(
        &self,
        action: PlanAction,
        confirm: ConfirmFlags,
    ) -> Result<RpcResponse> {
        let plan = match self.call(&RpcRequest::Plan { action })? {
            RpcResponse::Plan(p) => p,
            other => return Ok(other),
        };
        self.call_timeout(
            &RpcRequest::Execute {
                plan_token: plan.plan_token,
                confirm,
            },
            Some(Duration::from_secs(60)),
        )
    }
}

/// Thin compatibility shim: send one Protocol v2 `RpcRequest` with default
/// timeout.
pub fn request(socket_path: &Path, req: &RpcRequest) -> Result<RpcResponse> {
    IpcClient::new(socket_path).call(req)
}

/// Thin compatibility shim: send one Protocol v2 `RpcRequest` with a custom
/// read timeout.
pub fn request_timeout(
    socket_path: &Path,
    req: &RpcRequest,
    read_timeout: Option<Duration>,
) -> Result<RpcResponse> {
    IpcClient::new(socket_path).call_timeout(req, read_timeout)
}

/// Thin compatibility shim: two-step `Plan -> Execute` over `socket_path`.
pub fn plan_and_execute(
    socket_path: &Path,
    action: PlanAction,
    confirm: ConfirmFlags,
) -> Result<RpcResponse> {
    IpcClient::new(socket_path).plan_and_execute(action, confirm)
}

/// Thin compatibility shim: phased `Stop` streaming over `socket_path`.
pub fn stop_stream(
    socket_path: &Path,
    force: bool,
    timeout_ms: u64,
    on_frame: impl FnMut(StreamFrame),
) -> Result<StopClientOutcome> {
    IpcClient::new(socket_path).stop_stream(force, timeout_ms, on_frame)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;
    use std::sync::atomic::AtomicU64;

    use ferraid_core::array::{ArrayStats, OpKind};
    use ferraid_core::meta::Guid;
    use ferraid_proto::rpc::{
        ArrayEvent, ArrayLiveTotals, DiskLiveRates, DiskTickSample, EventKind, MetricsTick,
        Severity, StatusInfo, StopPhaseKind, VdevMount, VdevTickSample,
    };
    use ferraid_proto::status::{ArrayState, ArrayStatus};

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

    fn current_supp_gids() -> Vec<u32> {
        let n = unsafe { libc::getgroups(0, std::ptr::null_mut()) };
        if n <= 0 {
            return Vec::new();
        }
        let mut gids = vec![0 as libc::gid_t; n as usize];
        let got = unsafe { libc::getgroups(n, gids.as_mut_ptr()) };
        assert!(got >= 0);
        gids.truncate(got as usize);
        gids
    }

    fn admin_policy_for_self() -> GroupPolicy {
        GroupPolicy {
            admin_gid: Some(unsafe { libc::getegid() }),
            mon_gid: None,
        }
    }

    fn readonly_policy_for_self() -> GroupPolicy {
        GroupPolicy {
            admin_gid: None,
            mon_gid: Some(unsafe { libc::getegid() }),
        }
    }

    fn deny_policy_for_self() -> GroupPolicy {
        let egid = unsafe { libc::getegid() };
        let supp = current_supp_gids();
        let mut unused = 4_000_000_000u32;
        while unused == egid || supp.contains(&unused) {
            unused += 1;
        }
        GroupPolicy {
            admin_gid: Some(unused),
            mon_gid: Some(unused + 1),
        }
    }

    fn sample_status_info() -> StatusInfo {
        StatusInfo {
            version: "test".into(),
            pid: std::process::id(),
            boot_id: 1,
            uptime_secs: 10,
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
                last_rebuild: None,
                last_scrub: None,
                last_verify: None,
                last_recovery: None,
                last_idle_clear: None,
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
                config_redundancy_warning: None,
            },
            array_totals: ArrayLiveTotals::default(),
            disk_os: Vec::new(),
            vdevs: Vec::new(),
            recent_events: Vec::new(),
        }
    }

    fn test_handler(req: RpcRequest) -> RpcResponse {
        match req {
            RpcRequest::Ping => RpcResponse::Pong,
            RpcRequest::Status => RpcResponse::Status(sample_status_info()),
            RpcRequest::Events { .. } => RpcResponse::Events {
                events: Vec::new(),
                latest_seq: 0,
            },
            RpcRequest::Scrub { verify_only } => RpcResponse::Accepted {
                job: Some(if verify_only {
                    OpKind::Verify
                } else {
                    OpKind::Scrub
                }),
            },
            RpcRequest::Stop { .. } => RpcResponse::Ok,
            other => RpcResponse::Error {
                code: RpcErrorCode::InvalidRequest,
                message: format!("unhandled: {other:?}"),
            },
        }
    }

    #[test]
    fn ping_and_status_roundtrip() {
        let path = sock_path("roundtrip");
        let server = serve_with_policy(&path, admin_policy_for_self(), test_handler).unwrap();

        match request(&path, &RpcRequest::Ping).unwrap() {
            RpcResponse::Pong => {}
            other => panic!("expected Pong, got {other:?}"),
        }
        match request(&path, &RpcRequest::Status).unwrap() {
            RpcResponse::Status(info) => {
                assert_eq!(info.status.array_name, "arr");
                assert_eq!(info.status.dirty_regions, 3);
                assert_eq!(info.status.stats.dev_reads, 10);
            }
            other => panic!("expected Status, got {other:?}"),
        }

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

        let server = serve_with_policy(&path, admin_policy_for_self(), test_handler).unwrap();
        assert!(matches!(
            request(&path, &RpcRequest::Ping).unwrap(),
            RpcResponse::Pong
        ));
        server.shutdown().unwrap();
    }

    #[test]
    fn refuses_to_bind_over_a_live_socket() {
        let path = sock_path("live");
        let server = serve_with_policy(&path, admin_policy_for_self(), test_handler).unwrap();
        assert!(matches!(
            request(&path, &RpcRequest::Ping).unwrap(),
            RpcResponse::Pong
        ));

        let err = match serve_with_policy(&path, admin_policy_for_self(), test_handler) {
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
    }

    #[test]
    fn malformed_request_and_frame_cap_rejected() {
        let path = sock_path("malformed");
        let server = serve_with_policy(&path, admin_policy_for_self(), test_handler).unwrap();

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
        let server = serve_with_policy(&path, admin_policy_for_self(), test_handler).unwrap();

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
    fn metrics_tick_json_under_2kib_for_16_disk_pool() {
        // 14 data disks + 2 parity disks = 16-disk pool with realistic active I/O
        // across 4 data disks + 2 parity disks and idle remaining disks.
        let mut disks = Vec::with_capacity(16);
        for i in 0..16u16 {
            let active = !(4..14).contains(&i);
            let is_parity = i >= 14;
            disks.push(DiskTickSample {
                member_idx: i,
                inflight: if active { 4 } else { 0 },
                rates: if active {
                    DiskLiveRates {
                        read_iops: if is_parity { 0 } else { 240 },
                        write_iops: 120,
                        read_bps: if is_parity { 0 } else { 16 << 20 },
                        write_bps: 8 << 20,
                        read_p50_us: (!is_parity).then_some(140),
                        read_p99_us: (!is_parity).then_some(620),
                        write_p50_us: Some(220),
                        write_p99_us: Some(980),
                    }
                } else {
                    DiskLiveRates::default()
                },
                intent_writes_per_sec: if is_parity { 15 } else { 0 },
                intent_p99_us: is_parity.then_some(310),
                read_errors: 0,
                write_errors: 0,
                intent_errors: 0,
            });
        }
        let mut vdevs = Vec::with_capacity(14);
        for i in 0..14u16 {
            vdevs.push(VdevTickSample {
                vdev_idx: i,
                guest_rates: if i < 4 {
                    DiskLiveRates {
                        read_iops: 240,
                        write_iops: 120,
                        read_bps: 16 << 20,
                        write_bps: 8 << 20,
                        read_p50_us: Some(180),
                        read_p99_us: Some(740),
                        write_p50_us: Some(320),
                        write_p99_us: Some(1400),
                    }
                } else {
                    DiskLiveRates::default()
                },
            });
        }
        let tick = MetricsTick {
            uptime_ms: 86_400_500,
            config_seqno: 12,
            dirty_regions: 5,
            array_totals: ArrayLiveTotals {
                guest_read_iops: 960,
                guest_write_iops: 480,
                guest_read_bps: 64 << 20,
                guest_write_bps: 32 << 20,
                dev_read_iops: 960,
                dev_write_iops: 720,
                dev_read_bps: 64 << 20,
                dev_write_bps: 48 << 20,
                intent_writes_per_sec: 30,
                intent_bps: 120 << 10,
                write_amp_x100: Some(150),
                guest_p50_us: Some(250),
                guest_p99_us: Some(1400),
                dev_p50_us: Some(180),
                dev_p99_us: Some(980),
            },
            disks,
            vdevs,
            ops: Vec::new(),
        };

        let bytes = serde_json::to_vec(&tick).unwrap();
        assert!(
            bytes.len() < 2048,
            "16-disk MetricsTick JSON must be < 2 KiB, got {} bytes: {}",
            bytes.len(),
            String::from_utf8_lossy(&bytes)
        );
        let back: MetricsTick = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(back, tick);
    }

    #[test]
    fn so_peercred_role_enforcement_admin_readonly_and_denied() {
        // 1. Admin role permits both read-only and mutating RPCs.
        {
            let path = sock_path("role_admin");
            let server = serve_with_policy(&path, admin_policy_for_self(), test_handler).unwrap();
            assert!(matches!(
                request(&path, &RpcRequest::Ping).unwrap(),
                RpcResponse::Pong
            ));
            assert!(matches!(
                request(&path, &RpcRequest::Scrub { verify_only: false }).unwrap(),
                RpcResponse::Accepted {
                    job: Some(OpKind::Scrub)
                }
            ));
            server.shutdown().unwrap();
        }

        // Non-root tests can exercise real kernel ReadOnly and Denied roles!
        if unsafe { libc::geteuid() } != 0 {
            // 2. ReadOnly role permits Ring-1 reads and rejects mutations.
            {
                let path = sock_path("role_ro");
                let server =
                    serve_with_policy(&path, readonly_policy_for_self(), test_handler).unwrap();
                assert!(matches!(
                    request(&path, &RpcRequest::Ping).unwrap(),
                    RpcResponse::Pong
                ));
                assert!(matches!(
                    request(&path, &RpcRequest::Status).unwrap(),
                    RpcResponse::Status(_)
                ));
                assert!(matches!(
                    request(
                        &path,
                        &RpcRequest::Events {
                            since_seq: None,
                            limit: None
                        }
                    )
                    .unwrap(),
                    RpcResponse::Events { .. }
                ));
                assert!(matches!(
                    request(&path, &RpcRequest::Scrub { verify_only: false }).unwrap(),
                    RpcResponse::Error {
                        code: RpcErrorCode::PermissionDenied,
                        ..
                    }
                ));
                assert!(matches!(
                    request(
                        &path,
                        &RpcRequest::Stop {
                            force: true,
                            timeout_ms: 1000
                        }
                    )
                    .unwrap(),
                    RpcResponse::Error {
                        code: RpcErrorCode::PermissionDenied,
                        ..
                    }
                ));
                server.shutdown().unwrap();
            }

            // 3. Unauthorized peer receives PermissionDenied BEFORE sending any bytes!
            {
                let path = sock_path("role_deny");
                let server =
                    serve_with_policy(&path, deny_policy_for_self(), test_handler).unwrap();
                let stream = UnixStream::connect(&path).unwrap();
                stream.set_read_timeout(Some(Duration::from_secs(2))).ok();
                // Do NOT write anything; server must authenticate on accept and
                // immediately write PermissionDenied + close!
                let mut line = String::new();
                BufReader::new(stream).read_line(&mut line).unwrap();
                let resp: WireResponse = serde_json::from_str(line.trim_end()).unwrap();
                assert!(matches!(
                    resp.resp,
                    RpcResponse::Error {
                        code: RpcErrorCode::PermissionDenied,
                        ..
                    }
                ));
                server.shutdown().unwrap();
            }
        }
    }

    struct StreamAndStopTestHandler {
        sub_queues: Mutex<Vec<Arc<SubscriberQueue>>>,
        mounted: AtomicBool,
        unsubscribed: AtomicU64,
    }

    impl IpcHandler for StreamAndStopTestHandler {
        fn handle(&self, _peer: PeerAuth, req: RpcRequest) -> HandlerAction {
            match req {
                RpcRequest::Ping => HandlerAction::Reply(RpcResponse::Pong),
                RpcRequest::Subscribe { .. } => {
                    let q = SubscriberQueue::with_capacity(4);
                    // Initial snapshot always sent first.
                    q.push(StreamFrame::Snapshot(Box::new(sample_status_info())));
                    self.sub_queues.lock().unwrap().push(q.clone());
                    HandlerAction::Stream {
                        sub_id: 1,
                        queue: q,
                    }
                }
                RpcRequest::Stop { force, .. } => {
                    if self.mounted.load(Ordering::Acquire) && !force {
                        return HandlerAction::Reply(RpcResponse::Conflict(
                            ConflictReason::MountedVdevs {
                                vdevs: vec![(
                                    "d0".into(),
                                    vec![VdevMount {
                                        mountpoint: "/mnt/d0".into(),
                                        fstype: "xfs".into(),
                                        read_only: false,
                                        source: "/dev/ublkb0".into(),
                                    }],
                                )],
                            },
                        ));
                    }
                    let (tx, rx) = smol::channel::bounded(8);
                    std::thread::spawn(move || {
                        let phases = [
                            (StopPhaseKind::DrainingUblk, "draining ublk"),
                            (StopPhaseKind::SettlingParity, "settling parity"),
                            (StopPhaseKind::SyncingMetadata, "syncing metadata"),
                            (StopPhaseKind::RemovingLinks, "removing links"),
                            (StopPhaseKind::Complete, "stopped"),
                        ];
                        for (phase, detail) in phases {
                            let _ = tx.send_blocking(StreamFrame::StopPhase {
                                phase,
                                detail: detail.into(),
                            });
                        }
                        let _ = tx.send_blocking(StreamFrame::Done {
                            exit_code: 0,
                            message: Some("clean".into()),
                        });
                    });
                    HandlerAction::StopStream { rx }
                }
                _ => HandlerAction::Reply(RpcResponse::Ok),
            }
        }

        fn on_unsubscribe(&self, sub_id: u64) {
            self.unsubscribed.store(sub_id, Ordering::Release);
        }
    }

    #[test]
    fn subscriber_backpressure_emits_lagged_without_blocking_ping_or_stop() {
        let path = sock_path("backpressure");
        let handler = Arc::new(StreamAndStopTestHandler {
            sub_queues: Mutex::new(Vec::new()),
            mounted: AtomicBool::new(false),
            unsubscribed: AtomicU64::new(0),
        });

        struct ArcForward(Arc<StreamAndStopTestHandler>);
        impl IpcHandler for ArcForward {
            fn handle(&self, peer: PeerAuth, req: RpcRequest) -> HandlerAction {
                self.0.handle(peer, req)
            }
            fn on_unsubscribe(&self, sub_id: u64) {
                self.0.on_unsubscribe(sub_id);
            }
        }

        let server = serve_v2(&path, admin_policy_for_self(), ArcForward(handler.clone())).unwrap();

        // Connect subscriber and read initial Snapshot, then STOP reading while
        // flooding its bounded queue (`cap = 4`) so Lagged accumulates.
        let mut sub_stream = UnixStream::connect(&path).unwrap();
        sub_stream
            .set_read_timeout(Some(Duration::from_secs(3)))
            .ok();
        let mut req_bytes = serde_json::to_vec(&WireRequest::new(RpcRequest::Subscribe {
            since_event_seq: None,
            metrics_interval_ms: Some(500),
            status_interval_ms: None,
        }))
        .unwrap();
        req_bytes.push(b'\n');
        sub_stream.write_all(&req_bytes).unwrap();
        sub_stream.flush().unwrap();

        let mut reader = BufReader::new(sub_stream);
        let mut first_line = String::new();
        reader.read_line(&mut first_line).unwrap();
        let first: StreamFrame = serde_json::from_str(first_line.trim_end()).unwrap();
        assert!(matches!(first, StreamFrame::Snapshot(_)));

        // Flood 40 events synchronously into the subscriber's cap-4 queue —
        // producer NEVER blocks, and queue records skipped frames.
        let q = handler.sub_queues.lock().unwrap()[0].clone();
        for seq in 1..=40u64 {
            assert!(q.push(StreamFrame::Event(ArrayEvent {
                seq,
                boot_id: 1,
                timestamp_unix_ms: 1000 + seq,
                uptime_ms: seq,
                severity: Severity::Info,
                kind: EventKind::JobStarted { op: OpKind::Scrub },
            })));
        }

        // While the subscriber is stalled (not reading), Ping and Stop on other
        // connections MUST complete immediately!
        let t0 = std::time::Instant::now();
        assert!(matches!(
            request(&path, &RpcRequest::Ping).unwrap(),
            RpcResponse::Pong
        ));
        assert!(
            t0.elapsed() < Duration::from_millis(500),
            "Ping must not block on stalled subscriber"
        );

        let mut stop_phases = Vec::new();
        let outcome = stop_stream(&path, false, 5000, |f| stop_phases.push(f)).unwrap();
        assert_eq!(
            outcome,
            StopClientOutcome::Done {
                exit_code: 0,
                message: Some("clean".into())
            }
        );
        assert!(stop_phases.iter().any(|f| matches!(
            f,
            StreamFrame::StopPhase {
                phase: StopPhaseKind::Complete,
                ..
            }
        )));

        // Close queue cleanly so reader drains buffered frames and observe Lagged!
        q.close();
        let mut saw_lagged = false;
        let mut line = String::new();
        while reader.read_line(&mut line).unwrap() > 0 {
            let f: StreamFrame = serde_json::from_str(line.trim_end()).unwrap();
            if let StreamFrame::Lagged { skipped_events } = f {
                assert!(skipped_events > 0);
                saw_lagged = true;
            }
            line.clear();
        }
        assert!(
            saw_lagged,
            "stalled subscriber must receive StreamFrame::Lagged"
        );

        drop(reader);
        server.shutdown().unwrap();
        assert_eq!(handler.unsubscribed.load(Ordering::Acquire), 1);
    }

    #[test]
    fn phased_stop_conflicts_when_mounted_and_streams_when_forced() {
        let path = sock_path("stop_phases");
        let handler = StreamAndStopTestHandler {
            sub_queues: Mutex::new(Vec::new()),
            mounted: AtomicBool::new(true),
            unsubscribed: AtomicU64::new(0),
        };
        let server = serve_v2(&path, admin_policy_for_self(), handler).unwrap();

        // Without --force: Conflict(MountedVdevs)
        let mut frames = Vec::new();
        let c = stop_stream(&path, false, 5000, |f| frames.push(f)).unwrap();
        assert!(matches!(
            c,
            StopClientOutcome::Conflict(ConflictReason::MountedVdevs { ref vdevs }) if vdevs.len() == 1
        ));
        assert!(frames.is_empty());

        // With --force: streams all StopPhase frames + Done
        let mut phases = Vec::new();
        let ok = stop_stream(&path, true, 5000, |f| {
            if let StreamFrame::StopPhase { phase, .. } = f {
                phases.push(phase);
            }
        })
        .unwrap();
        assert_eq!(
            ok,
            StopClientOutcome::Done {
                exit_code: 0,
                message: Some("clean".into())
            }
        );
        assert_eq!(
            phases,
            vec![
                StopPhaseKind::DrainingUblk,
                StopPhaseKind::SettlingParity,
                StopPhaseKind::SyncingMetadata,
                StopPhaseKind::RemovingLinks,
                StopPhaseKind::Complete,
            ]
        );

        server.shutdown().unwrap();
    }

    #[test]
    fn serve_v2_listener_preserves_socket_when_unlink_on_drop_false() {
        let path = sock_path("prebound_keep");
        let _ = std::fs::remove_file(&path);
        // Simulate systemd holding the listening fd while handing a dup'd fd
        // to the socket-activated service.
        let systemd_listener = UnixListener::bind(&path).unwrap();
        let handoff = systemd_listener.try_clone().unwrap();

        let server = serve_v2_listener(
            handoff,
            admin_policy_for_self(),
            false,
            FnHandler(test_handler),
        )
        .unwrap();
        assert!(matches!(
            request(&path, &RpcRequest::Ping).unwrap(),
            RpcResponse::Pong
        ));

        // Shutting down must NOT unlink the pre-bound socket path.
        server.shutdown().unwrap();
        assert!(
            path.exists(),
            "socket path must survive shutdown when unlink_on_drop=false"
        );

        // A second activation on systemd's original listener works immediately
        // and unlinks cleanly when unlink_on_drop=true.
        let server2 = serve_v2_listener(
            systemd_listener,
            admin_policy_for_self(),
            true,
            FnHandler(test_handler),
        )
        .unwrap();
        assert!(matches!(
            request(&path, &RpcRequest::Ping).unwrap(),
            RpcResponse::Pong
        ));
        server2.shutdown().unwrap();
        assert!(
            !path.exists(),
            "socket path must be unlinked when unlink_on_drop=true"
        );
    }
}
