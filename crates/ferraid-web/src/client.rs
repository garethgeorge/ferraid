//! Asynchronous Protocol v2 NDJSON Unix-domain-socket client for `pool.sock`
//! and optional `admin.sock` (Design 02 §4.1–§4.3 & §6.1).
//!
//! Strictly caps every inbound line at [`MAX_FRAME_BYTES`] (1 MiB) and
//! verifies [`PROTOCOL_VERSION`] before decoding payloads.

use std::fmt;
use std::io;
use std::path::{Path, PathBuf};
use std::time::Duration;

use ferraid_common::rpc::{
    PROTOCOL_VERSION, RpcErrorCode, RpcRequest, RpcResponse, StreamFrame, WireHeader, WireRequest,
    WireResponse,
};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::net::UnixStream;
use tokio::net::unix::{OwnedReadHalf, OwnedWriteHalf};
use tokio::time::timeout;

/// Hard per-line NDJSON frame cap (1 MiB, Design 02 §4.1).
pub const MAX_FRAME_BYTES: usize = 1 << 20;

/// Default connect timeout for UDS RPCs.
pub const CONNECT_TIMEOUT: Duration = Duration::from_secs(3);

/// Default total timeout for single-reply UDS RPCs (`Status`, `Events`, `Plan`, `Execute`, `ScanSystem`).
pub const DEFAULT_RPC_TIMEOUT: Duration = Duration::from_secs(15);

/// Errors returned by the async Protocol v2 UDS client.
#[derive(Debug)]
pub enum ClientError {
    /// Connecting to `path` failed (`ENOENT`, `ECONNREFUSED`, `EACCES`, ...).
    Connect { path: PathBuf, source: io::Error },
    /// The RPC exceeded its timeout.
    Timeout,
    /// Underlying socket IO failure after connecting.
    Io(io::Error),
    /// Server emitted a line exceeding [`MAX_FRAME_BYTES`].
    FrameTooLarge,
    /// Server emitted invalid JSON, mismatched protocol version, or unexpected EOF.
    Protocol(String),
    /// Server rejected a streaming request with a structured `RpcResponse::Error`.
    ServerError { code: RpcErrorCode, message: String },
}

impl ClientError {
    /// True when the connection failed with `EACCES` / `EPERM` or `PermissionDenied`.
    pub fn is_permission_denied(&self) -> bool {
        match self {
            Self::Connect { source, .. } => source.kind() == io::ErrorKind::PermissionDenied,
            Self::ServerError { code, .. } => *code == RpcErrorCode::PermissionDenied,
            _ => false,
        }
    }

    /// True when the socket does not exist or no listener is accepting connections.
    pub fn is_unavailable(&self) -> bool {
        match self {
            Self::Connect { source, .. } => matches!(
                source.kind(),
                io::ErrorKind::NotFound | io::ErrorKind::ConnectionRefused
            ),
            _ => false,
        }
    }
}

impl fmt::Display for ClientError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Connect { path, source } => {
                write!(f, "connect {}: {source}", path.display())
            }
            Self::Timeout => f.write_str("UDS RPC timed out"),
            Self::Io(e) => write!(f, "UDS IO error: {e}"),
            Self::FrameTooLarge => write!(f, "UDS frame exceeds {MAX_FRAME_BYTES} byte limit"),
            Self::Protocol(msg) => write!(f, "UDS protocol error: {msg}"),
            Self::ServerError { code, message } => {
                write!(f, "server error ({code:?}): {message}")
            }
        }
    }
}

impl std::error::Error for ClientError {}

/// Read one `\n`-terminated UTF-8 line capped strictly at `max_bytes`
/// (excluding the terminating `\n`), preventing unbounded allocation from a
/// misbehaving peer. Returns `Ok(None)` on clean EOF with zero buffered bytes.
pub async fn read_line_bounded<R>(
    reader: &mut BufReader<R>,
    max_bytes: usize,
) -> Result<Option<String>, ClientError>
where
    R: tokio::io::AsyncRead + Unpin,
{
    let mut out = Vec::with_capacity(256);
    loop {
        let avail = reader.fill_buf().await.map_err(ClientError::Io)?;
        if avail.is_empty() {
            if out.is_empty() {
                return Ok(None);
            }
            break;
        }
        if let Some(pos) = avail.iter().position(|&b| b == b'\n') {
            if out.len().saturating_add(pos) > max_bytes {
                return Err(ClientError::FrameTooLarge);
            }
            out.extend_from_slice(&avail[..pos]);
            reader.consume(pos + 1);
            break;
        }
        let len = avail.len();
        if out.len().saturating_add(len) > max_bytes {
            return Err(ClientError::FrameTooLarge);
        }
        out.extend_from_slice(avail);
        reader.consume(len);
    }

    if out.last() == Some(&b'\r') {
        out.pop();
    }
    String::from_utf8(out).map(Some).map_err(|e| {
        ClientError::Protocol(format!("non-UTF-8 NDJSON frame from control socket: {e}"))
    })
}

async fn write_wire_request(
    writer: &mut OwnedWriteHalf,
    req: &WireRequest,
) -> Result<(), ClientError> {
    let mut bytes = serde_json::to_vec(req)
        .map_err(|e| ClientError::Protocol(format!("serialize WireRequest: {e}")))?;
    if bytes.len() > MAX_FRAME_BYTES {
        return Err(ClientError::FrameTooLarge);
    }
    bytes.push(b'\n');
    writer.write_all(&bytes).await.map_err(ClientError::Io)?;
    writer.flush().await.map_err(ClientError::Io)?;
    Ok(())
}

/// Execute one single-reply Protocol v2 RPC against `sock_path`.
pub async fn uds_rpc(
    sock_path: &Path,
    req: RpcRequest,
    rpc_timeout: Duration,
) -> Result<RpcResponse, ClientError> {
    timeout(rpc_timeout, uds_rpc_inner(sock_path, req))
        .await
        .map_err(|_| ClientError::Timeout)?
}

async fn uds_rpc_inner(sock_path: &Path, req: RpcRequest) -> Result<RpcResponse, ClientError> {
    let stream = UnixStream::connect(sock_path)
        .await
        .map_err(|source| ClientError::Connect {
            path: sock_path.to_path_buf(),
            source,
        })?;
    let (read_half, mut write_half) = stream.into_split();
    let mut reader = BufReader::new(read_half);

    let wire = WireRequest::new(req);
    write_wire_request(&mut write_half, &wire).await?;

    let Some(line) = read_line_bounded(&mut reader, MAX_FRAME_BYTES).await? else {
        return Err(ClientError::Protocol(
            "control socket closed before sending response".into(),
        ));
    };

    let header: WireHeader = serde_json::from_str(&line)
        .map_err(|e| ClientError::Protocol(format!("malformed WireHeader: {e}")))?;
    if header.protocol_version != PROTOCOL_VERSION {
        return Err(ClientError::Protocol(format!(
            "unsupported protocol_version {} (expected {PROTOCOL_VERSION})",
            header.protocol_version
        )));
    }

    let wire_resp: WireResponse = serde_json::from_str(&line)
        .map_err(|e| ClientError::Protocol(format!("malformed WireResponse: {e}")))?;
    Ok(wire_resp.resp)
}

/// Persistent Protocol v2 `Subscribe` stream over a pool's `pool.sock`.
pub struct UdsSubscribeStream {
    reader: BufReader<OwnedReadHalf>,
    _writer: OwnedWriteHalf,
}

impl UdsSubscribeStream {
    /// Connect to `sock_path` and initiate a `RpcRequest::Subscribe` stream.
    pub async fn connect(
        sock_path: &Path,
        since_event_seq: Option<u64>,
        metrics_interval_ms: Option<u64>,
        status_interval_ms: Option<u64>,
    ) -> Result<Self, ClientError> {
        let stream = timeout(CONNECT_TIMEOUT, UnixStream::connect(sock_path))
            .await
            .map_err(|_| ClientError::Timeout)?
            .map_err(|source| ClientError::Connect {
                path: sock_path.to_path_buf(),
                source,
            })?;

        let (read_half, mut write_half) = stream.into_split();
        let wire = WireRequest::new(RpcRequest::Subscribe {
            since_event_seq,
            metrics_interval_ms,
            status_interval_ms,
        });
        timeout(CONNECT_TIMEOUT, write_wire_request(&mut write_half, &wire))
            .await
            .map_err(|_| ClientError::Timeout)??;

        Ok(Self {
            reader: BufReader::new(read_half),
            _writer: write_half,
        })
    }

    /// Read the next [`StreamFrame`] from the UDS stream.
    ///
    /// Returns `Ok(None)` on clean EOF. If the server rejected the subscription
    /// with a single-reply `WireResponse` (`RpcResponse::Error`), surfaces it
    /// as [`ClientError::ServerError`].
    pub async fn next_frame(&mut self) -> Result<Option<StreamFrame>, ClientError> {
        let Some(line) = read_line_bounded(&mut self.reader, MAX_FRAME_BYTES).await? else {
            return Ok(None);
        };
        if line.is_empty() {
            return Err(ClientError::Protocol(
                "empty NDJSON line on subscribe stream".into(),
            ));
        }

        if let Ok(frame) = serde_json::from_str::<StreamFrame>(&line) {
            return Ok(Some(frame));
        }

        // If the server rejected auth/version/limits before entering streaming
        // mode, it sends a standard `WireResponse` (`RpcResponse::Error`).
        if let Ok(wire) = serde_json::from_str::<WireResponse>(&line) {
            if let RpcResponse::Error { code, message } = wire.resp {
                return Err(ClientError::ServerError { code, message });
            }
            return Err(ClientError::Protocol(format!(
                "unexpected WireResponse on subscribe stream: {:?}",
                wire.resp
            )));
        }

        Err(ClientError::Protocol(format!(
            "unrecognized frame on subscribe stream: {}",
            &line[..line.len().min(200)]
        )))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::net::UnixListener;

    #[tokio::test]
    async fn read_line_bounded_enforces_cap() {
        let data = format!("{}\n", "x".repeat(64));
        let mut r = BufReader::new(data.as_bytes());
        let line = read_line_bounded(&mut r, 64).await.unwrap().unwrap();
        assert_eq!(line.len(), 64);

        let too_big = format!("{}\n", "x".repeat(65));
        let mut r2 = BufReader::new(too_big.as_bytes());
        let err = read_line_bounded(&mut r2, 64).await.unwrap_err();
        assert!(matches!(err, ClientError::FrameTooLarge));
    }

    #[tokio::test]
    async fn uds_rpc_and_subscribe_error_surface_cleanly() {
        let dir = tempfile::tempdir().unwrap();
        let sock = dir.path().join("test.sock");
        let listener = UnixListener::bind(&sock).unwrap();

        let server = tokio::spawn(async move {
            // 1. Ping -> Pong
            let (mut s, _) = listener.accept().await.unwrap();
            let mut line = String::new();
            let (rh, mut wh) = s.split();
            let mut br = BufReader::new(rh);
            br.read_line(&mut line).await.unwrap();
            let req: WireRequest = serde_json::from_str(line.trim()).unwrap();
            assert!(matches!(req.req, RpcRequest::Ping));
            let resp = WireResponse::new(req.id, RpcResponse::Pong);
            let mut out = serde_json::to_vec(&resp).unwrap();
            out.push(b'\n');
            wh.write_all(&out).await.unwrap();

            // 2. Subscribe rejected with PermissionDenied WireResponse
            let (mut s2, _) = listener.accept().await.unwrap();
            let (rh2, mut wh2) = s2.split();
            let mut br2 = BufReader::new(rh2);
            let mut line2 = String::new();
            br2.read_line(&mut line2).await.unwrap();
            let err_resp = WireResponse::new(
                None,
                RpcResponse::Error {
                    code: RpcErrorCode::PermissionDenied,
                    message: "nope".into(),
                },
            );
            let mut out2 = serde_json::to_vec(&err_resp).unwrap();
            out2.push(b'\n');
            wh2.write_all(&out2).await.unwrap();
        });

        let resp = uds_rpc(&sock, RpcRequest::Ping, DEFAULT_RPC_TIMEOUT)
            .await
            .unwrap();
        assert!(matches!(resp, RpcResponse::Pong));

        let mut sub = UdsSubscribeStream::connect(&sock, None, Some(500), Some(5000))
            .await
            .unwrap();
        let err = sub.next_frame().await.unwrap_err();
        assert!(err.is_permission_denied());
        assert!(matches!(
            err,
            ClientError::ServerError {
                code: RpcErrorCode::PermissionDenied,
                ..
            }
        ));

        server.await.unwrap();
    }
}
