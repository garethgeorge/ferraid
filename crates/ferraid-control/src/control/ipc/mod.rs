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
//!   `Events`, `TelemetryHistory`) on [`SocketRole::Observer`] dispatch.
//! - **Independent connection caps:** `admin.sock` (`MAX_ADMIN_CONNS` = 16)
//!   and `mon.sock` (`MAX_MON_CONNS` = 48) maintain separate active-connection
//!   budgets on the single `smol` reactor thread so observer traffic can never
//!   starve administrative operations.
//! - **NDJSON framing & bounds:** Each RPC request and response is a single
//!   newline-delimited JSON line capped strictly at `MAX_FRAME_BYTES` (1 MiB);
//!   [`serve`] erases `H: IpcHandler` once into `Arc<dyn IpcHandler>` on this
//!   cold control-plane boundary so the UDS reactor compiles only once.
//!   [`ferraid_proto::rpc::WireHeader::protocol_version`] is checked against [`ferraid_proto::rpc::PROTOCOL_VERSION`]
//!   BEFORE decoding `RpcRequest` variants, returning
//!   [`RpcErrorCode::UnsupportedVersion`] on mismatch.
//! - **Inline reads, offloaded mutations, stateless long-polling:** Non-blocking
//!   read-only ops (`Ping`, `Status`, `Events`, `TelemetryHistory`) execute
//!   inline on the `smol` reactor thread, while potentially blocking/mutating
//!   admin ops (`Scrub`, `JobControl`, `Execute`, `Stop`, `PreviewPlan`) run on
//!   `smol::unblock`.
//!   `Events` long-polls park cleanly on [`ferraid_datapath::coordinator::peek::PeekHandle::listen_events`] +
//!   `smol::Timer` without per-client queues, clamping waits to
//!   `MAX_LONG_POLL_WAIT` (`30 s`).

mod client;
mod reactor;
#[cfg(test)]
mod tests;

#[cfg(test)]
pub(crate) use client::request_read_only;
pub(crate) use client::request_read_only_timeout;
pub use client::{EventsReply, IpcClient, TelemetryHistoryReply, plan_and_execute, request};
pub use reactor::{HandlerAction, IpcHandler, IpcServer, SocketRole, serve, serve_fn};

use std::future::Future;
use std::io::{self, Read};
use std::os::unix::net::UnixStream;
use std::path::PathBuf;
use std::time::Duration;

use anyhow::{Context, Result, bail};
use ferraid_proto::rpc::{ConflictReason, RpcErrorCode, RpcRequest, RpcResponse, WireResponse};
use smol::io::{AsyncReadExt, AsyncWriteExt};

/// Maximum concurrent client connections accepted on `admin.sock`.
pub(crate) const MAX_ADMIN_CONNS: usize = 16;
/// Maximum concurrent client connections accepted on `mon.sock`.
pub(crate) const MAX_MON_CONNS: usize = 48;
/// Maximum NDJSON request frame size in bytes (1 MiB).
pub(crate) const MAX_FRAME_BYTES: usize = 1 << 20;
/// Maximum server-side wait duration for a long-polling `Events` request.
pub(crate) const MAX_LONG_POLL_WAIT: Duration = Duration::from_secs(30);
/// Default client/server read & write timeout for single-reply RPCs.
pub(super) const IO_TIMEOUT: Duration = Duration::from_secs(5);
/// Short timeout for the stale-socket liveness probe so a wedged peer never
/// stalls `serve`.
pub(super) const PROBE_TIMEOUT: Duration = Duration::from_millis(500);
/// Maximum idle age for a cached `IpcClient::connect` stream before dropping
/// and reconnecting cleanly (strictly below the server's 5s read timeout).
pub(super) const CACHED_STREAM_TTL: Duration = Duration::from_secs(2);

/// Concise, stable variant name for user/protocol diagnostics (avoiding `{:?}`
/// `Debug` dumps of full `RpcRequest` payloads).
pub(crate) const fn request_kind(req: &RpcRequest) -> &'static str {
    match req {
        RpcRequest::Ping => "ping",
        RpcRequest::Status => "status",
        RpcRequest::Events { .. } => "events",
        RpcRequest::TelemetryHistory { .. } => "telemetry_history",
        RpcRequest::Scrub { .. } => "scrub",
        RpcRequest::JobControl { .. } => "job_control",
        RpcRequest::Stop { .. } => "stop",
        RpcRequest::PreviewPlan { .. } => "preview_plan",
        RpcRequest::Execute { .. } => "execute",
    }
}

/// Concise, stable variant name for user/protocol diagnostics (avoiding `{:?}`
/// `Debug` dumps of full `RpcResponse` payloads).
pub const fn response_kind(resp: &RpcResponse) -> &'static str {
    match resp {
        RpcResponse::Pong => "pong",
        RpcResponse::Status(_) => "status",
        RpcResponse::Events { .. } => "events",
        RpcResponse::TelemetryHistory { .. } => "telemetry_history",
        RpcResponse::Plan(_) => "plan",
        RpcResponse::Accepted { .. } => "accepted",
        RpcResponse::Ok => "ok",
        RpcResponse::Conflict(_) => "conflict",
        RpcResponse::Error { .. } => "error",
    }
}

/// Typed error returned when preparing or binding an IPC Unix domain socket
/// fails because the path is occupied by a non-socket or a live daemon.
#[derive(Debug, thiserror::Error)]
pub(crate) enum IpcBindError {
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

    /// Response line exceeded `MAX_FRAME_BYTES` (capped without unbounded buffering).
    #[error("IPC response frame exceeds {limit} byte limit")]
    FrameTooLarge { limit: usize },

    /// Daemon closed the socket cleanly or abruptly before sending a full response.
    #[error("daemon closed the connection without responding")]
    Disconnected,

    /// Kernel refused socket access (`EACCES` / `EPERM`).
    #[error(
        "permission denied connecting to control socket {} \
         (re-run with `sudo`, or add your user to the `ferraid-mon` group \
         with `sudo usermod -aG ferraid-mon $USER` for read-only monitoring)",
        path.display()
    )]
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

pub(super) enum LineRead {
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

pub(super) async fn with_timeout<T>(dur: Duration, fut: impl Future<Output = T>) -> Option<T> {
    smol::future::or(async { Some(fut.await) }, async {
        smol::Timer::after(dur).await;
        None
    })
    .await
}

pub(super) async fn read_line_capped_async(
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

pub(super) fn read_line_capped_sync(
    stream: &mut impl Read,
    max_bytes: usize,
) -> io::Result<LineRead> {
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

pub(super) async fn write_json_line_timeout(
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
