use std::fmt;
use std::io::{self, Write};
use std::os::unix::net::UnixStream;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::{Duration, Instant};

use ferraid_core::array::OpKind;
use ferraid_proto::rpc::{
    ActionPlan, ArrayEvent, ConfirmFlags, JobAction, JobHandle, MetricsSample, PROTOCOL_VERSION,
    PlanAction, RpcRequest, RpcResponse, StatusInfo, WireRequest, WireResponse,
};

use super::{
    CACHED_STREAM_TTL, IO_TIMEOUT, LineRead, MAX_FRAME_BYTES, RpcClientError,
    read_line_capped_sync, response_kind,
};

// ---- Protocol v2 Client & Convenience Helpers ------------------------------

/// Decoded reply returned by [`IpcClient::events`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EventsReply {
    pub events: Vec<ArrayEvent>,
    pub latest_seq: u64,
    pub missed: u64,
    pub boot_id: u64,
}

/// Decoded reply returned by [`IpcClient::telemetry_history`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TelemetryHistoryReply {
    pub boot_id: u64,
    pub samples: Vec<MetricsSample>,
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

pub(super) fn send_wire(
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
    cached_stream: Mutex<Option<(UnixStream, Instant)>>,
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
            cached_stream: Mutex::new(Some((stream, Instant::now()))),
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
            cached_stream: Mutex::new(Some((stream, Instant::now()))),
        })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    fn take_or_connect(&self) -> Result<UnixStream, RpcClientError> {
        let cached = self
            .cached_stream
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take();
        if let Some((stream, opened_at)) = cached
            && opened_at.elapsed() < CACHED_STREAM_TTL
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
    pub(crate) fn call_timeout(
        &self,
        req: &RpcRequest,
        read_timeout: Option<Duration>,
    ) -> Result<RpcResponse, RpcClientError> {
        let stream = self.take_or_connect()?;
        send_wire(stream, req, read_timeout, Some(IO_TIMEOUT))
    }

    fn expect<T>(
        resp: RpcResponse,
        op: &str,
        extract: impl FnOnce(RpcResponse) -> Option<T>,
    ) -> Result<T, RpcClientError> {
        match resp {
            RpcResponse::Conflict(reason) => Err(RpcClientError::Conflict(reason)),
            RpcResponse::Error { code, message } => Err(RpcClientError::Rpc { code, message }),
            other => {
                let kind = response_kind(&other);
                extract(other).ok_or_else(|| {
                    RpcClientError::Protocol(format!("unexpected response to {op}: {kind}"))
                })
            }
        }
    }

    /// Send a liveness `Ping` RPC.
    #[cfg(test)]
    pub fn ping(&self) -> Result<(), RpcClientError> {
        Self::expect(self.call(&RpcRequest::Ping)?, "ping", |r| {
            matches!(r, RpcResponse::Pong).then_some(())
        })
    }

    /// Fetch a live pool [`StatusInfo`] snapshot.
    pub fn status(&self) -> Result<StatusInfo, RpcClientError> {
        Self::expect(self.call(&RpcRequest::Status)?, "status", |r| match r {
            RpcResponse::Status(info) => Some(info),
            _ => None,
        })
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
        Self::expect(
            self.call_timeout(
                &RpcRequest::Events {
                    since_seq,
                    limit,
                    wait_ms,
                },
                read_timeout,
            )?,
            "events",
            |r| match r {
                RpcResponse::Events {
                    events,
                    latest_seq,
                    missed,
                    boot_id,
                } => Some(EventsReply {
                    events,
                    latest_seq,
                    missed,
                    boot_id,
                }),
                _ => None,
            },
        )
    }

    /// Query bounded daemon-side 1 s telemetry history samples.
    pub fn telemetry_history(
        &self,
        since_uptime_ms: Option<u64>,
        limit: Option<usize>,
    ) -> Result<TelemetryHistoryReply, RpcClientError> {
        Self::expect(
            self.call(&RpcRequest::TelemetryHistory {
                since_uptime_ms,
                limit,
            })?,
            "telemetry_history",
            |r| match r {
                RpcResponse::TelemetryHistory { boot_id, samples } => {
                    Some(TelemetryHistoryReply { boot_id, samples })
                }
                _ => None,
            },
        )
    }

    /// Trigger a parity scrub (`verify_only == false`) or read-only parity
    /// verification (`verify_only == true`), returning its unique `(kind,
    /// boot_id, job_id)` [`JobHandle`].
    pub fn scrub(&self, verify_only: bool) -> Result<JobHandle, RpcClientError> {
        Self::expect(
            self.call(&RpcRequest::Scrub { verify_only })?,
            "scrub",
            |r| match r {
                RpcResponse::Accepted { job: Some(handle) } => Some(handle),
                _ => None,
            },
        )
    }

    /// Send a cooperative job control command (`cancel`, `pause`, `resume`).
    pub fn job_control(&self, op: OpKind, action: JobAction) -> Result<(), RpcClientError> {
        Self::expect(
            self.call(&RpcRequest::JobControl { op, action })?,
            "job_control",
            |r| matches!(r, RpcResponse::Ok | RpcResponse::Accepted { .. }).then_some(()),
        )
    }

    /// Request phased daemon shutdown (`Stop`).
    pub fn stop(&self, force: bool, timeout_ms: u64) -> Result<(), RpcClientError> {
        Self::expect(
            self.call(&RpcRequest::Stop { force, timeout_ms })?,
            "stop",
            |r| matches!(r, RpcResponse::Accepted { job: None } | RpcResponse::Ok).then_some(()),
        )
    }

    /// Compute a stateless dry-run [`ActionPlan`] for an online mutation.
    pub fn preview_plan(&self, action: PlanAction) -> Result<ActionPlan, RpcClientError> {
        Self::expect(
            self.call(&RpcRequest::PreviewPlan { action })?,
            "preview_plan",
            |r| match r {
                RpcResponse::Plan(plan) => Some(plan),
                _ => None,
            },
        )
    }

    /// Execute an online mutation using compare-and-swap guards from [`Self::preview_plan`].
    pub fn execute(
        &self,
        action: PlanAction,
        expected_fingerprint: String,
        expected_seqno: u64,
        confirm: ConfirmFlags,
    ) -> Result<Option<JobHandle>, RpcClientError> {
        Self::expect(
            self.call_timeout(
                &RpcRequest::Execute {
                    action,
                    expected_fingerprint,
                    expected_seqno,
                    confirm,
                },
                Some(Duration::from_secs(60)),
            )?,
            "execute",
            |r| match r {
                RpcResponse::Ok => Some(None),
                RpcResponse::Accepted { job: Some(handle) } => Some(Some(handle)),
                _ => None,
            },
        )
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

/// Send one read-only Protocol v2 `RpcRequest`, trying `admin_sock` first and
/// falling back to `mon_sock` on `PermissionDenied` or `NotFound`.
#[cfg(test)]
pub(crate) fn request_read_only(
    admin_sock: &Path,
    mon_sock: &Path,
    req: &RpcRequest,
) -> Result<RpcResponse, RpcClientError> {
    request_read_only_timeout(admin_sock, mon_sock, req, Some(IO_TIMEOUT))
}

/// Send one read-only Protocol v2 `RpcRequest` with a custom read timeout,
/// trying `admin_sock` first and falling back to `mon_sock` on
/// `PermissionDenied` or `NotFound`.
pub(crate) fn request_read_only_timeout(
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
