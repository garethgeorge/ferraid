//! HTTP REST, SSE (`/api/v1/stream`), WebSocket (`/api/v1/ws`), and Prometheus
//! (`/metrics`) endpoints for `ferraid-web` (Design 02 §6.2).

use std::collections::HashMap;
use std::convert::Infallible;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use axum::Json;
use axum::extract::ws::{Message, WebSocket, WebSocketUpgrade};
use axum::extract::{Path, Query, State};
use axum::http::header::CONTENT_TYPE;
use axum::http::{HeaderValue, StatusCode};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Router, middleware};
use ferraid_common::rpc::{
    ArrayEvent, ConfirmFlags, PlanAction, RpcErrorCode, RpcRequest, RpcResponse, ScannedPool,
    StreamFrame,
};
use futures_util::stream;
use serde::{Deserialize, Serialize};
use tokio::sync::broadcast;

use crate::auth::{AuthConfig, auth_middleware};
use crate::client::{ClientError, DEFAULT_RPC_TIMEOUT, uds_rpc};
use crate::discovery::{
    LivePoolSummary, PlanRouteHint, PoolRegistry, PoolStreamEnvelope, ResolvedPool,
    StoppedPoolInfo, pool_filter_matches,
};
use crate::metrics::{PROMETHEUS_CONTENT_TYPE, render_metrics};

/// Shared Axum router state.
#[derive(Clone)]
pub struct AppState {
    pub registry: Arc<PoolRegistry>,
}

/// Build the complete Axum router with all `/api/v1/*` and `/metrics` routes
/// protected by [`auth_middleware`].
pub fn build_router(registry: Arc<PoolRegistry>, auth: Arc<AuthConfig>) -> Router {
    let state = AppState { registry };
    Router::new()
        .route("/api/v1/pools", get(get_pools))
        .route("/api/v1/pools/{guid}", get(get_pool))
        .route("/api/v1/pools/{guid}/events", get(get_pool_events))
        .route("/api/v1/stream", get(stream_sse))
        .route("/api/v1/ws", get(stream_ws))
        .route("/api/v1/plan", post(post_plan))
        .route("/api/v1/execute", post(post_execute))
        .route("/metrics", get(get_metrics))
        .layer(middleware::from_fn_with_state(auth, auth_middleware))
        .with_state(state)
}

// ---- Wire / HTTP Schemas ---------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PoolsListResponse {
    pub live: Vec<LivePoolSummary>,
    pub stopped: Vec<StoppedPoolInfo>,
    #[serde(default)]
    pub foreign: Vec<ScannedPool>,
    pub admin_available: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PoolEventsResponse {
    pub pool_guid: String,
    pub events: Vec<ArrayEvent>,
    pub latest_seq: u64,
}

#[derive(Debug, Default, Deserialize)]
pub struct EventsQuery {
    pub since: Option<u64>,
    pub limit: Option<usize>,
}

#[derive(Debug, Default, Deserialize)]
pub struct StreamQuery {
    pub pool: Option<String>,
    pub interval_ms: Option<u64>,
}

/// Body accepted by `POST /api/v1/plan`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PlanRequest {
    #[serde(default)]
    pub target_pool: Option<String>,
    pub action: PlanAction,
}

/// Body accepted by `POST /api/v1/execute`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExecuteRequest {
    #[serde(default)]
    pub target_pool: Option<String>,
    pub plan_token: String,
    #[serde(default)]
    pub confirm: ConfirmFlags,
}

#[derive(Debug, Serialize, Deserialize)]
struct ApiError {
    error: &'static str,
    message: String,
}

fn json_error(status: StatusCode, error: &'static str, message: impl Into<String>) -> Response {
    (
        status,
        Json(ApiError {
            error,
            message: message.into(),
        }),
    )
        .into_response()
}

// ---- Endpoint Handlers -----------------------------------------------------

/// `GET /api/v1/pools` — combined live, stopped, and optional foreign scan.
async fn get_pools(State(state): State<AppState>) -> Json<PoolsListResponse> {
    let (live, stopped) = state.registry.list_pools();

    let admin_sock = state.registry.admin_sock_path();
    let (admin_available, foreign) = if admin_sock.exists() {
        match uds_rpc(&admin_sock, RpcRequest::ScanSystem, Duration::from_secs(3)).await {
            Ok(RpcResponse::SystemScan(scan)) => {
                let foreign = scan.pools.into_iter().filter(|p| !p.local).collect();
                (true, foreign)
            }
            Ok(_) | Err(_) => (false, Vec::new()),
        }
    } else {
        (false, Vec::new())
    };

    Json(PoolsListResponse {
        live,
        stopped,
        foreign,
        admin_available,
    })
}

/// `GET /api/v1/pools/{guid}` — full `StatusInfo` (live) or `StoppedPoolInfo`.
async fn get_pool(State(state): State<AppState>, Path(guid): Path<String>) -> Response {
    let Some(resolved) = state.registry.resolve_pool(&guid) else {
        return json_error(
            StatusCode::NOT_FOUND,
            "not_found",
            format!("pool '{guid}' not found"),
        );
    };

    match resolved {
        ResolvedPool::Live {
            pool_guid,
            sock_path,
            status,
            ..
        } => {
            if let Some(info) = status {
                return (StatusCode::OK, Json(info)).into_response();
            }
            // Initial subscriber snapshot has not arrived yet: fetch synchronously via UDS.
            match uds_rpc(&sock_path, RpcRequest::Status, DEFAULT_RPC_TIMEOUT).await {
                Ok(RpcResponse::Status(info)) => {
                    state.registry.cache_status(&pool_guid, info.clone());
                    (StatusCode::OK, Json(info)).into_response()
                }
                Ok(RpcResponse::Error { code, message }) => map_rpc_error(code, message, false),
                Ok(other) => json_error(
                    StatusCode::BAD_GATEWAY,
                    "unexpected_response",
                    format!("unexpected response from pool socket: {other:?}"),
                ),
                Err(e) => map_client_error(e, false),
            }
        }
        ResolvedPool::Stopped(stopped) => (StatusCode::OK, Json(stopped)).into_response(),
    }
}

/// `GET /api/v1/pools/{guid}/events?since=SEQ&limit=N`
async fn get_pool_events(
    State(state): State<AppState>,
    Path(guid): Path<String>,
    Query(query): Query<EventsQuery>,
) -> Response {
    let Some(resolved) = state.registry.resolve_pool(&guid) else {
        return json_error(
            StatusCode::NOT_FOUND,
            "not_found",
            format!("pool '{guid}' not found"),
        );
    };

    match resolved {
        ResolvedPool::Live {
            pool_guid,
            sock_path,
            ..
        } => {
            let req = RpcRequest::Events {
                since_seq: query.since,
                limit: query.limit,
            };
            match uds_rpc(&sock_path, req, DEFAULT_RPC_TIMEOUT).await {
                Ok(RpcResponse::Events { events, latest_seq }) => (
                    StatusCode::OK,
                    Json(PoolEventsResponse {
                        pool_guid,
                        events,
                        latest_seq,
                    }),
                )
                    .into_response(),
                Ok(RpcResponse::Error { code, message }) => map_rpc_error(code, message, false),
                Ok(other) => json_error(
                    StatusCode::BAD_GATEWAY,
                    "unexpected_response",
                    format!("unexpected response from pool socket: {other:?}"),
                ),
                Err(e) => map_client_error(e, false),
            }
        }
        ResolvedPool::Stopped(stopped) => (
            StatusCode::OK,
            Json(PoolEventsResponse {
                pool_guid: stopped.pool_guid,
                events: Vec::new(),
                latest_seq: 0,
            }),
        )
            .into_response(),
    }
}

/// `GET /api/v1/stream?pool={guid}&interval_ms=500` — Server-Sent Events stream.
async fn stream_sse(
    State(state): State<AppState>,
    Query(query): Query<StreamQuery>,
) -> Sse<impl futures_util::Stream<Item = Result<Event, Infallible>>> {
    // Subscribe BEFORE snapshotting so no live frames are missed in the gap.
    let rx = state.registry.subscribe_frames();
    let initial = state.registry.initial_snapshots(query.pool.as_deref());
    let min_tick_interval = query
        .interval_ms
        .map(|ms| Duration::from_millis(ms.max(50)));

    struct SseState {
        pending: std::collections::VecDeque<PoolStreamEnvelope>,
        rx: broadcast::Receiver<PoolStreamEnvelope>,
        pool_filter: Option<String>,
        min_tick_interval: Option<Duration>,
        last_tick_sent: HashMap<String, Instant>,
    }

    let init_state = SseState {
        pending: initial.into(),
        rx,
        pool_filter: query.pool,
        min_tick_interval,
        last_tick_sent: HashMap::new(),
    };

    let s = stream::unfold(init_state, |mut st| async move {
        loop {
            if let Some(env) = st.pending.pop_front() {
                if let Ok(ev) = Event::default().json_data(&env) {
                    return Some((Ok(ev), st));
                }
                continue;
            }

            match st.rx.recv().await {
                Ok(env) => {
                    if !pool_filter_matches(
                        st.pool_filter.as_deref(),
                        &env.pool_guid,
                        env.pool_name.as_deref(),
                    ) {
                        continue;
                    }
                    if matches!(env.frame, StreamFrame::MetricsTick(_))
                        && let Some(min_iv) = st.min_tick_interval
                    {
                        let now = Instant::now();
                        if let Some(&last) = st.last_tick_sent.get(&env.pool_guid)
                            && now.duration_since(last) < min_iv
                        {
                            continue;
                        }
                        st.last_tick_sent.insert(env.pool_guid.clone(), now);
                    }
                    if let Ok(ev) = Event::default().json_data(&env) {
                        return Some((Ok(ev), st));
                    }
                }
                Err(broadcast::error::RecvError::Lagged(skipped)) => {
                    let lagged = PoolStreamEnvelope {
                        pool_guid: st.pool_filter.clone().unwrap_or_default(),
                        pool_name: None,
                        frame: StreamFrame::Lagged {
                            skipped_events: skipped,
                        },
                    };
                    if let Ok(ev) = Event::default().json_data(&lagged) {
                        return Some((Ok(ev), st));
                    }
                }
                Err(broadcast::error::RecvError::Closed) => return None,
            }
        }
    });

    Sse::new(s).keep_alive(KeepAlive::default())
}

/// `GET /api/v1/ws?pool={guid}&interval_ms=500` — multiplexed WebSocket stream.
async fn stream_ws(
    ws: WebSocketUpgrade,
    State(state): State<AppState>,
    Query(query): Query<StreamQuery>,
) -> Response {
    ws.on_upgrade(move |socket| handle_ws(socket, state.registry, query))
}

async fn handle_ws(mut socket: WebSocket, registry: Arc<PoolRegistry>, query: StreamQuery) {
    let mut rx = registry.subscribe_frames();
    let initial = registry.initial_snapshots(query.pool.as_deref());
    let min_tick_interval = query
        .interval_ms
        .map(|ms| Duration::from_millis(ms.max(50)));
    let mut last_tick_sent: HashMap<String, Instant> = HashMap::new();

    for env in initial {
        let Ok(text) = serde_json::to_string(&env) else {
            continue;
        };
        if socket.send(Message::Text(text.into())).await.is_err() {
            return;
        }
    }

    loop {
        tokio::select! {
            biased;
            incoming = socket.recv() => {
                match incoming {
                    Some(Ok(Message::Close(_))) | None | Some(Err(_)) => break,
                    Some(Ok(Message::Ping(payload))) => {
                        if socket.send(Message::Pong(payload)).await.is_err() {
                            break;
                        }
                    }
                    Some(Ok(_)) => {}
                }
            }
            recv = rx.recv() => {
                match recv {
                    Ok(env) => {
                        if !pool_filter_matches(
                            query.pool.as_deref(),
                            &env.pool_guid,
                            env.pool_name.as_deref(),
                        ) {
                            continue;
                        }
                        if matches!(env.frame, StreamFrame::MetricsTick(_))
                            && let Some(min_iv) = min_tick_interval
                        {
                            let now = Instant::now();
                            if let Some(&last) = last_tick_sent.get(&env.pool_guid)
                                && now.duration_since(last) < min_iv
                            {
                                continue;
                            }
                            last_tick_sent.insert(env.pool_guid.clone(), now);
                        }
                        let Ok(text) = serde_json::to_string(&env) else {
                            continue;
                        };
                        if socket.send(Message::Text(text.into())).await.is_err() {
                            break;
                        }
                    }
                    Err(broadcast::error::RecvError::Lagged(skipped)) => {
                        let lagged = PoolStreamEnvelope {
                            pool_guid: query.pool.clone().unwrap_or_default(),
                            pool_name: None,
                            frame: StreamFrame::Lagged { skipped_events: skipped },
                        };
                        if let Ok(text) = serde_json::to_string(&lagged)
                            && socket.send(Message::Text(text.into())).await.is_err()
                        {
                            break;
                        }
                    }
                    Err(broadcast::error::RecvError::Closed) => break,
                }
            }
        }
    }
}

/// `POST /api/v1/plan` — routes Ring-2 online actions to target `pool.sock` and
/// Ring-3 offline actions to `<run_dir>/admin.sock`.
async fn post_plan(State(state): State<AppState>, Json(req): Json<PlanRequest>) -> Response {
    let (target_sock, is_admin_sock) = if req.action.is_online() {
        let Some(target_pool) = req.target_pool.as_deref().filter(|s| !s.trim().is_empty()) else {
            return json_error(
                StatusCode::BAD_REQUEST,
                "missing_target_pool",
                "online PlanAction requires a non-empty target_pool",
            );
        };
        let Some((_guid, sock_path)) = state.registry.resolve_live_sock(target_pool) else {
            return json_error(
                StatusCode::NOT_FOUND,
                "not_found",
                format!("live pool '{target_pool}' not found"),
            );
        };
        (sock_path, false)
    } else {
        (state.registry.admin_sock_path(), true)
    };

    match uds_rpc(
        &target_sock,
        RpcRequest::Plan { action: req.action },
        DEFAULT_RPC_TIMEOUT,
    )
    .await
    {
        Ok(RpcResponse::Plan(plan)) => {
            state.registry.record_plan_route(PlanRouteHint {
                plan_token: plan.plan_token.clone(),
                target_sock,
                is_admin_sock,
                required_confirmations: plan.required_confirmations.clone(),
            });
            (StatusCode::OK, Json(plan)).into_response()
        }
        Ok(RpcResponse::Conflict(reason)) => (StatusCode::CONFLICT, Json(reason)).into_response(),
        Ok(RpcResponse::Error { code, message }) => map_rpc_error(code, message, false),
        Ok(other) => json_error(
            StatusCode::BAD_GATEWAY,
            "unexpected_response",
            format!("unexpected response from Plan RPC: {other:?}"),
        ),
        Err(e) => map_client_error(e, is_admin_sock),
    }
}

/// `POST /api/v1/execute` — forwards `{ target_pool, plan_token, confirm }` to
/// the target `pool.sock` or `admin.sock`, preserving kernel `SO_PEERCRED`
/// (`403`), anti-TOCTOU conflicts (`409`), and missing-confirmation errors (`422`).
async fn post_execute(State(state): State<AppState>, Json(req): Json<ExecuteRequest>) -> Response {
    let cached_hint = state.registry.lookup_plan_route(&req.plan_token);

    let (target_sock, is_admin_sock): (PathBuf, bool) = match req.target_pool.as_deref() {
        Some(raw_target) => {
            let target_pool = raw_target.trim();
            if target_pool.is_empty() {
                return json_error(
                    StatusCode::BAD_REQUEST,
                    "invalid_target_pool",
                    "target_pool must not be blank when provided",
                );
            }
            let Some((_guid, sock)) = state.registry.resolve_live_sock(target_pool) else {
                return json_error(
                    StatusCode::NOT_FOUND,
                    "not_found",
                    format!("live pool '{target_pool}' not found"),
                );
            };
            if let Some(ref hint) = cached_hint
                && (hint.is_admin_sock || hint.target_sock != sock)
            {
                return json_error(
                    StatusCode::BAD_REQUEST,
                    "target_pool_mismatch",
                    format!("plan_token does not belong to target_pool '{target_pool}'"),
                );
            }
            (sock, false)
        }
        None => {
            if let Some(ref hint) = cached_hint {
                (hint.target_sock.clone(), hint.is_admin_sock)
            } else {
                (state.registry.admin_sock_path(), true)
            }
        }
    };

    let confirm_for_check = req.confirm.clone();
    let token_for_cleanup = req.plan_token.clone();

    match uds_rpc(
        &target_sock,
        RpcRequest::Execute {
            plan_token: req.plan_token,
            confirm: req.confirm,
        },
        DEFAULT_RPC_TIMEOUT,
    )
    .await
    {
        Ok(RpcResponse::Ok) => {
            state.registry.remove_plan_route(&token_for_cleanup);
            (StatusCode::OK, Json(serde_json::json!({ "status": "ok" }))).into_response()
        }
        Ok(RpcResponse::Accepted { job }) => {
            state.registry.remove_plan_route(&token_for_cleanup);
            (
                StatusCode::ACCEPTED,
                Json(serde_json::json!({ "status": "accepted", "job": job })),
            )
                .into_response()
        }
        Ok(RpcResponse::Conflict(reason)) => {
            state.registry.remove_plan_route(&token_for_cleanup);
            (StatusCode::CONFLICT, Json(reason)).into_response()
        }
        Ok(RpcResponse::Error {
            code: RpcErrorCode::InvalidRequest,
            message,
        }) => {
            let missing_confirm = is_missing_confirmation_msg(&message)
                || cached_hint.as_ref().is_some_and(|h| {
                    !confirm_flags_satisfied(&h.required_confirmations, &confirm_for_check)
                });
            if missing_confirm {
                json_error(
                    StatusCode::UNPROCESSABLE_ENTITY,
                    "missing_confirmation",
                    message,
                )
            } else {
                json_error(StatusCode::BAD_REQUEST, "invalid_request", message)
            }
        }
        Ok(RpcResponse::Error { code, message }) => map_rpc_error(code, message, true),
        Ok(other) => json_error(
            StatusCode::BAD_GATEWAY,
            "unexpected_response",
            format!("unexpected response from Execute RPC: {other:?}"),
        ),
        Err(e) => map_client_error(e, is_admin_sock),
    }
}

/// `GET /metrics` — Prometheus / OpenMetrics text exposition.
async fn get_metrics(State(state): State<AppState>) -> Response {
    let statuses = state.registry.live_statuses();
    let body = render_metrics(&statuses);
    let mut resp = (StatusCode::OK, body).into_response();
    resp.headers_mut().insert(
        CONTENT_TYPE,
        HeaderValue::from_static(PROMETHEUS_CONTENT_TYPE),
    );
    resp
}

// ---- Error Mapping Helpers -------------------------------------------------

fn is_missing_confirmation_msg(msg: &str) -> bool {
    let lower = msg.to_ascii_lowercase();
    lower.contains("confirmation required")
        || lower.contains("missing confirm")
        || lower.contains("--adopt")
        || lower.contains("--force")
        || lower.contains("--confirm-pool")
}

fn confirm_flags_satisfied(required: &ConfirmFlags, provided: &ConfirmFlags) -> bool {
    if required.adopt && !provided.adopt {
        return false;
    }
    if required.force && !provided.force {
        return false;
    }
    if let Some(ref expected) = required.confirm_pool {
        let matched = provided
            .confirm_pool
            .as_deref()
            .is_some_and(|got| got.eq_ignore_ascii_case(expected));
        if !matched {
            return false;
        }
    }
    true
}

fn map_rpc_error(code: RpcErrorCode, message: String, is_execute: bool) -> Response {
    match code {
        RpcErrorCode::PermissionDenied => {
            json_error(StatusCode::FORBIDDEN, "permission_denied", message)
        }
        RpcErrorCode::NotFound => json_error(StatusCode::NOT_FOUND, "not_found", message),
        RpcErrorCode::Conflict | RpcErrorCode::AlreadyRunning => {
            json_error(StatusCode::CONFLICT, "conflict", message)
        }
        RpcErrorCode::InvalidRequest => {
            if is_execute && is_missing_confirmation_msg(&message) {
                json_error(
                    StatusCode::UNPROCESSABLE_ENTITY,
                    "missing_confirmation",
                    message,
                )
            } else {
                json_error(StatusCode::BAD_REQUEST, "invalid_request", message)
            }
        }
        RpcErrorCode::InvalidState => json_error(StatusCode::CONFLICT, "invalid_state", message),
        RpcErrorCode::UnsupportedVersion => {
            json_error(StatusCode::BAD_GATEWAY, "unsupported_version", message)
        }
        RpcErrorCode::IoError | RpcErrorCode::Internal => {
            json_error(StatusCode::INTERNAL_SERVER_ERROR, "internal_error", message)
        }
    }
}

fn map_client_error(err: ClientError, is_admin_sock: bool) -> Response {
    if err.is_permission_denied() {
        return json_error(
            StatusCode::FORBIDDEN,
            "permission_denied",
            if is_admin_sock {
                format!("access to Ring-3 admin socket denied: {err}")
            } else {
                err.to_string()
            },
        );
    }
    if err.is_unavailable() {
        return json_error(
            StatusCode::SERVICE_UNAVAILABLE,
            if is_admin_sock {
                "admin_unavailable"
            } else {
                "pool_unavailable"
            },
            if is_admin_sock {
                format!("Ring-3 admin socket is not enabled or unreachable ({err})")
            } else {
                format!("pool control socket unreachable ({err})")
            },
        );
    }
    match err {
        ClientError::Timeout => json_error(
            StatusCode::GATEWAY_TIMEOUT,
            "timeout",
            "control socket RPC timed out",
        ),
        other => json_error(StatusCode::BAD_GATEWAY, "upstream_error", other.to_string()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::{IpAddr, Ipv4Addr, SocketAddr};
    use std::path::Path as StdPath;

    use ferraid_common::array::status::{OpKind, OpUnit, Progress};
    use ferraid_common::array::{ArrayStats, DiskHealth, ScrubReport};
    use ferraid_common::config_store::{CommitPhase, ConfigEnvelope};
    use ferraid_common::disk::DiskMetrics;
    use ferraid_common::disk_ref::DiskRef;
    use ferraid_common::meta::{
        ARRAY_META_FORMAT_V2, ArrayMeta, DataDiskIdentity, Guid, Hash128, MemberMeta, MemberRole,
        MemberState, MetadataMode, ParityScheme,
    };
    use ferraid_common::meta_region::{MetaGeometry, MetaParams};
    use ferraid_common::rpc::{
        ActionPlan, ArrayLiveTotals, ArrayState, ArrayStatus, ConflictReason, DiskLiveRates,
        DiskOsSnapshot, EventKind, LiveJobSnapshot, MemberStatus, MetadataStatus, MetricsTick,
        OpProgress, PlanImpact, Severity, StatusInfo, SystemScanResult, VdevStatus, WindowedRate,
        WireRequest, WireResponse,
    };
    use ferraid_common::telemetry::{DevIoClassHist, IoClass, LatencyHist};
    use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
    use tokio::net::{TcpStream, UnixListener};
    use tokio::sync::broadcast as tokio_broadcast;

    use crate::WebServer;
    use crate::discovery::RuntimeMeta;

    // ---- Test HTTP/1.1, SSE & RFC 6455 WebSocket Client Helpers ------------

    struct TestHttpResp {
        status: u16,
        headers: HashMap<String, String>,
        body: String,
    }

    async fn http_req(
        addr: SocketAddr,
        method: &str,
        path: &str,
        headers: &[(&str, &str)],
        body: Option<&str>,
    ) -> TestHttpResp {
        let mut stream = TcpStream::connect(addr).await.unwrap();
        let mut raw = format!("{method} {path} HTTP/1.1\r\nHost: {addr}\r\nConnection: close\r\n");
        for (k, v) in headers {
            raw.push_str(&format!("{k}: {v}\r\n"));
        }
        if let Some(b) = body {
            raw.push_str(&format!("Content-Length: {}\r\n", b.len()));
        }
        raw.push_str("\r\n");
        if let Some(b) = body {
            raw.push_str(b);
        }
        stream.write_all(raw.as_bytes()).await.unwrap();
        stream.flush().await.unwrap();

        let mut resp_bytes = Vec::new();
        stream.read_to_end(&mut resp_bytes).await.unwrap();
        let text = String::from_utf8(resp_bytes).unwrap();
        let (head, body_raw) = text.split_once("\r\n\r\n").unwrap();
        let mut lines = head.split("\r\n");
        let status_line = lines.next().unwrap();
        let status: u16 = status_line
            .split_whitespace()
            .nth(1)
            .unwrap()
            .parse()
            .unwrap();
        let mut map = HashMap::new();
        for l in lines {
            if let Some((k, v)) = l.split_once(':') {
                map.insert(k.trim().to_ascii_lowercase(), v.trim().to_string());
            }
        }
        let body = if map
            .get("transfer-encoding")
            .is_some_and(|v| v.to_ascii_lowercase().contains("chunked"))
        {
            decode_chunked(body_raw)
        } else {
            body_raw.to_string()
        };
        TestHttpResp {
            status,
            headers: map,
            body,
        }
    }

    fn decode_chunked(mut rest: &str) -> String {
        let mut out = String::new();
        loop {
            let (sz, after) = rest.split_once("\r\n").unwrap();
            let n = usize::from_str_radix(sz.split(';').next().unwrap().trim(), 16).unwrap();
            if n == 0 {
                return out;
            }
            out.push_str(&after[..n]);
            rest = &after[n + 2..];
        }
    }

    struct TestSseClient {
        reader: BufReader<TcpStream>,
        is_chunked: bool,
    }

    impl TestSseClient {
        async fn connect(addr: SocketAddr, path: &str, headers: &[(&str, &str)]) -> Self {
            let mut stream = TcpStream::connect(addr).await.unwrap();
            let mut req =
                format!("GET {path} HTTP/1.1\r\nHost: {addr}\r\nAccept: text/event-stream\r\n");
            for (k, v) in headers {
                req.push_str(&format!("{k}: {v}\r\n"));
            }
            req.push_str("\r\n");
            stream.write_all(req.as_bytes()).await.unwrap();
            stream.flush().await.unwrap();

            let mut reader = BufReader::new(stream);
            let mut status_line = String::new();
            reader.read_line(&mut status_line).await.unwrap();
            assert!(
                status_line.contains("200"),
                "expected 200 SSE status, got: {status_line}"
            );
            let mut is_chunked = false;
            let mut saw_sse_ct = false;
            loop {
                let mut h = String::new();
                reader.read_line(&mut h).await.unwrap();
                let t = h.trim_end_matches(['\r', '\n']);
                if t.is_empty() {
                    break;
                }
                let lower = t.to_ascii_lowercase();
                if lower.starts_with("content-type:") && lower.contains("text/event-stream") {
                    saw_sse_ct = true;
                }
                if lower.starts_with("transfer-encoding:") && lower.contains("chunked") {
                    is_chunked = true;
                }
            }
            assert!(saw_sse_ct, "missing text/event-stream Content-Type");
            Self { reader, is_chunked }
        }

        async fn next_envelope(&mut self) -> PoolStreamEnvelope {
            tokio::time::timeout(Duration::from_secs(5), async {
                loop {
                    let mut line = String::new();
                    let n = self.reader.read_line(&mut line).await.unwrap();
                    assert!(n > 0, "SSE stream closed unexpectedly!");
                    let trimmed = line.trim_end_matches(['\r', '\n']);
                    if self.is_chunked
                        && !trimmed.is_empty()
                        && trimmed.bytes().all(|b| b.is_ascii_hexdigit())
                    {
                        continue;
                    }
                    if let Some(data) = trimmed.strip_prefix("data:") {
                        let json = data.trim();
                        if !json.is_empty() {
                            return serde_json::from_str::<PoolStreamEnvelope>(json).unwrap();
                        }
                    }
                }
            })
            .await
            .expect("timed out waiting for SSE frame")
        }
    }

    struct TestWsClient {
        reader: BufReader<TcpStream>,
    }

    impl TestWsClient {
        async fn connect(addr: SocketAddr, path: &str, headers: &[(&str, &str)]) -> Self {
            let mut stream = TcpStream::connect(addr).await.unwrap();
            // RFC 6455 §1.3 canonical test key -> Sec-WebSocket-Accept = s3pPLMBiTxaQ9kYGzzhZRbK+xOo=
            let mut req = format!(
                "GET {path} HTTP/1.1\r\n\
                 Host: {addr}\r\n\
                 Upgrade: websocket\r\n\
                 Connection: Upgrade\r\n\
                 Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n\
                 Sec-WebSocket-Version: 13\r\n"
            );
            for (k, v) in headers {
                req.push_str(&format!("{k}: {v}\r\n"));
            }
            req.push_str("\r\n");
            stream.write_all(req.as_bytes()).await.unwrap();
            stream.flush().await.unwrap();

            let mut reader = BufReader::new(stream);
            let mut status_line = String::new();
            reader.read_line(&mut status_line).await.unwrap();
            assert!(
                status_line.contains("101"),
                "expected 101 Switching Protocols, got: {status_line}"
            );
            let mut accept_ok = false;
            loop {
                let mut h = String::new();
                reader.read_line(&mut h).await.unwrap();
                let t = h.trim_end_matches(['\r', '\n']);
                if t.is_empty() {
                    break;
                }
                if let Some((k, v)) = t.split_once(':')
                    && k.trim().eq_ignore_ascii_case("sec-websocket-accept")
                    && v.trim() == "s3pPLMBiTxaQ9kYGzzhZRbK+xOo="
                {
                    accept_ok = true;
                }
            }
            assert!(accept_ok, "invalid or missing Sec-WebSocket-Accept header");
            Self { reader }
        }

        async fn next_envelope(&mut self) -> PoolStreamEnvelope {
            tokio::time::timeout(Duration::from_secs(5), async {
                loop {
                    let mut hdr = [0u8; 2];
                    self.reader.read_exact(&mut hdr).await.unwrap();
                    let opcode = hdr[0] & 0x0f;
                    let masked = (hdr[1] & 0x80) != 0;
                    assert!(!masked, "RFC 6455 server frames must not be masked");
                    let len_code = hdr[1] & 0x7f;
                    let payload_len: usize = match len_code {
                        0..=125 => len_code as usize,
                        126 => {
                            let mut b = [0u8; 2];
                            self.reader.read_exact(&mut b).await.unwrap();
                            u16::from_be_bytes(b) as usize
                        }
                        127 => {
                            let mut b = [0u8; 8];
                            self.reader.read_exact(&mut b).await.unwrap();
                            u64::from_be_bytes(b) as usize
                        }
                        _ => unreachable!(),
                    };
                    let mut payload = vec![0u8; payload_len];
                    self.reader.read_exact(&mut payload).await.unwrap();
                    match opcode {
                        0x1 => {
                            let text = String::from_utf8(payload).unwrap();
                            return serde_json::from_str::<PoolStreamEnvelope>(&text).unwrap();
                        }
                        0x9 | 0xA => continue, // Ping / Pong
                        0x8 => panic!("WebSocket closed unexpectedly!"),
                        other => panic!("unexpected WS opcode {other}"),
                    }
                }
            })
            .await
            .expect("timed out waiting for WebSocket frame")
        }
    }

    // ---- Mock Protocol v2 Pool & Admin UDS Servers -------------------------

    fn sample_status(pool_name: &str, guid: Guid, boot_id: u64, pid: u32) -> StatusInfo {
        let mut d0_hist = DevIoClassHist::default();
        d0_hist.record_read_us(IoClass::Data, 1);
        d0_hist.record_read_us(IoClass::Data, 12);
        d0_hist.record_write_us(IoClass::Data, 500);

        let mut guest_lat = LatencyHist::default();
        guest_lat.record_us(15);
        guest_lat.record_us(2000);

        StatusInfo {
            version: "0.1.0".into(),
            pid,
            boot_id,
            uptime_secs: 42,
            status: ArrayStatus {
                array_name: pool_name.into(),
                array_guid: guid,
                config_seqno: 7,
                state: ArrayState::Healthy,
                stats: ArrayStats::default(),
                dirty_regions: 2,
                members: vec![
                    MemberStatus {
                        name: "d0".into(),
                        guid: Guid([0x01; 32]),
                        role: MemberRole::Data,
                        state: MemberState::Ok,
                        dref: DiskRef::Data(0),
                        dev_path: "/dev/loop0".into(),
                        health: DiskHealth::Healthy,
                        size_bytes: 64 << 20,
                        metrics: DiskMetrics {
                            guest_reads: 10,
                            guest_writes: 5,
                            guest_read_bytes: 40_960,
                            guest_write_bytes: 20_480,
                            dev_reads: 12,
                            dev_writes: 6,
                            dev_read_bytes: 49_152,
                            dev_write_bytes: 24_576,
                            dev_flushes: 3,
                            ..Default::default()
                        },
                        slot: None,
                        io_offset: 0,
                        failure_reason: None,
                    },
                    MemberStatus {
                        name: "p0".into(),
                        guid: Guid([0x02; 32]),
                        role: MemberRole::Parity,
                        state: MemberState::Ok,
                        dref: DiskRef::Parity(0),
                        dev_path: "/dev/loop1".into(),
                        health: DiskHealth::Healthy,
                        size_bytes: 64 << 20,
                        metrics: DiskMetrics {
                            dev_reads: 4,
                            dev_writes: 6,
                            dev_read_bytes: 16_384,
                            dev_write_bytes: 24_576,
                            dev_flushes: 3,
                            intent_reads: 1,
                            intent_writes: 5,
                            intent_bytes: 20_480,
                            intent_flushes: 5,
                            ..Default::default()
                        },
                        slot: None,
                        io_offset: 0,
                        failure_reason: None,
                    },
                ],
                ops: vec![OpProgress {
                    snapshot: LiveJobSnapshot::Scrub(ScrubReport {
                        progress: Progress {
                            kind: OpKind::Scrub,
                            unit: OpUnit::Granules,
                            cursor: 50,
                            total: 100,
                            done: false,
                        },
                        clean: 50,
                        repaired_parity: 0,
                        repairs: Default::default(),
                        aborted: false,
                    }),
                    elapsed_ms: 1000,
                    rate: WindowedRate {
                        bytes_per_sec: 8_388_608,
                        eta_ms: Some(1000),
                    },
                    paused: false,
                    cancellable: true,
                }],
                last_rebuild: None,
                last_scrub: None,
                last_verify: None,
                last_recovery: None,
                last_idle_clear: None,
                granule_size: 4096,
                region_size: 65536,
                parity_cover: 64 << 20,
                metadata_mode: MetadataMode::ParityMeta,
                metadata: MetadataStatus::ParityMeta {
                    placement: "tail_16m".into(),
                    copies: 2,
                },
                parity_scheme: ParityScheme::Native,
                read_only: false,
                intent_degraded: false,
                intent_degraded_members: Vec::new(),
                warnings: Vec::new(),
                config_redundancy_warning: None,
            },
            array_totals: ArrayLiveTotals::default(),
            disk_os: vec![
                DiskOsSnapshot {
                    lat: d0_hist,
                    ..Default::default()
                },
                DiskOsSnapshot::default(),
            ],
            vdevs: vec![VdevStatus {
                name: "d0".into(),
                dev_id: 0,
                bdev_path: "/dev/ublkb0".into(),
                symlink_path: Some(format!("/dev/disk/by-ferraid/{pool_name}/d0")),
                size_bytes: 64 << 20,
                mounts: Vec::new(),
                guest_lat,
                guest_rates: DiskLiveRates::default(),
            }],
            recent_events: vec![ArrayEvent {
                seq: 1,
                boot_id,
                timestamp_unix_ms: 1_700_000_000_000,
                uptime_ms: 10,
                severity: Severity::Info,
                kind: EventKind::JobStarted { op: OpKind::Scrub },
            }],
        }
    }

    struct MockPoolWorker {
        frame_tx: tokio_broadcast::Sender<StreamFrame>,
        stop_tx: tokio::sync::watch::Sender<bool>,
        handle: tokio::task::JoinHandle<()>,
    }

    impl MockPoolWorker {
        async fn spawn(
            run_dir: &StdPath,
            pool_name: &str,
            guid: Guid,
            boot_id: u64,
            pid: u32,
        ) -> Self {
            let pool_dir = run_dir.join("pools").join(guid.to_hex());
            std::fs::create_dir_all(&pool_dir).unwrap();
            let sock_path = pool_dir.join("pool.sock");
            let _ = std::fs::remove_file(&sock_path);
            let listener = UnixListener::bind(&sock_path).unwrap();

            // Write atomic meta.json
            let meta = RuntimeMeta {
                pool_guid: guid.to_hex(),
                pool_name: pool_name.into(),
                pid,
                boot_id,
                protocol_version: 2,
                started_at_unix: 1_700_000_000,
            };
            let tmp = pool_dir.join(format!("meta.json.tmp.{boot_id}"));
            std::fs::write(&tmp, serde_json::to_vec(&meta).unwrap()).unwrap();
            std::fs::rename(&tmp, pool_dir.join("meta.json")).unwrap();

            let status = sample_status(pool_name, guid, boot_id, pid);
            let events = vec![
                ArrayEvent {
                    seq: 1,
                    boot_id,
                    timestamp_unix_ms: 1_700_000_000_001,
                    uptime_ms: 10,
                    severity: Severity::Info,
                    kind: EventKind::JobStarted { op: OpKind::Scrub },
                },
                ArrayEvent {
                    seq: 2,
                    boot_id,
                    timestamp_unix_ms: 1_700_000_000_002,
                    uptime_ms: 20,
                    severity: Severity::Warn,
                    kind: EventKind::ScrubRepaired { granule: 7 },
                },
                ArrayEvent {
                    seq: 3,
                    boot_id,
                    timestamp_unix_ms: 1_700_000_000_003,
                    uptime_ms: 30,
                    severity: Severity::Info,
                    kind: EventKind::JobFinished {
                        op: OpKind::Scrub,
                        error: None,
                        aborted: false,
                    },
                },
            ];

            let (frame_tx, _) = tokio_broadcast::channel::<StreamFrame>(64);
            let frame_tx_clone = frame_tx.clone();
            let (stop_tx, mut stop_rx) = tokio::sync::watch::channel(false);

            let handle = tokio::spawn(async move {
                loop {
                    let accept = tokio::select! {
                        biased;
                        _ = stop_rx.changed() => break,
                        res = listener.accept() => res,
                    };
                    let Ok((stream, _)) = accept else {
                        break;
                    };
                    let st = status.clone();
                    let evs = events.clone();
                    let mut rx = frame_tx_clone.subscribe();
                    let mut conn_stop = stop_rx.clone();

                    tokio::spawn(async move {
                        let (rh, mut wh) = stream.into_split();
                        let mut br = BufReader::new(rh);
                        let mut line = String::new();
                        if br.read_line(&mut line).await.unwrap_or(0) == 0 {
                            return;
                        }
                        let Ok(wire_req) = serde_json::from_str::<WireRequest>(line.trim()) else {
                            return;
                        };
                        match wire_req.req {
                            RpcRequest::Ping => {
                                send_wire(&mut wh, wire_req.id, RpcResponse::Pong).await;
                            }
                            RpcRequest::Status => {
                                send_wire(&mut wh, wire_req.id, RpcResponse::Status(st)).await;
                            }
                            RpcRequest::Events { since_seq, limit } => {
                                let mut filtered: Vec<ArrayEvent> = evs
                                    .into_iter()
                                    .filter(|e| since_seq.is_none_or(|s| e.seq > s))
                                    .collect();
                                if let Some(lim) = limit
                                    && filtered.len() > lim
                                {
                                    let drop_n = filtered.len() - lim;
                                    filtered.drain(..drop_n);
                                }
                                send_wire(
                                    &mut wh,
                                    wire_req.id,
                                    RpcResponse::Events {
                                        events: filtered,
                                        latest_seq: 3,
                                    },
                                )
                                .await;
                            }
                            RpcRequest::Subscribe { .. } => {
                                // Emit initial snapshot immediately, then live broadcast frames.
                                send_frame(&mut wh, &StreamFrame::Snapshot(Box::new(st))).await;
                                loop {
                                    tokio::select! {
                                        biased;
                                        _ = conn_stop.changed() => break,
                                        res = rx.recv() => {
                                            match res {
                                                Ok(frame) => {
                                                    if !send_frame(&mut wh, &frame).await {
                                                        break;
                                                    }
                                                }
                                                Err(tokio_broadcast::error::RecvError::Closed) => break,
                                                Err(tokio_broadcast::error::RecvError::Lagged(_)) => {}
                                            }
                                        }
                                    }
                                }
                            }
                            RpcRequest::Plan { action } => {
                                let (token, req_confirm) = match &action {
                                    PlanAction::PoolRename { .. } => {
                                        ("tok-ok".to_string(), ConfirmFlags::default())
                                    }
                                    PlanAction::DiskReplace { .. } => (
                                        "tok-replace".to_string(),
                                        ConfirmFlags {
                                            force: true,
                                            ..Default::default()
                                        },
                                    ),
                                    _ => ("tok-generic".to_string(), ConfirmFlags::default()),
                                };
                                send_wire(
                                    &mut wh,
                                    wire_req.id,
                                    RpcResponse::Plan(ActionPlan {
                                        plan_token: token,
                                        ttl_secs: 120,
                                        summary: format!("plan {:?}", action),
                                        target_fingerprint: "fp1234".into(),
                                        impacts: vec![PlanImpact::DegradesRedundancy {
                                            remaining_fault_tolerance: 0,
                                        }],
                                        required_confirmations: req_confirm,
                                    }),
                                )
                                .await;
                            }
                            RpcRequest::Execute {
                                plan_token,
                                confirm,
                            } => {
                                let resp = match plan_token.as_str() {
                                    "tok-ok" => RpcResponse::Ok,
                                    "tok-replace" => {
                                        if !confirm.force {
                                            RpcResponse::Error {
                                                code: RpcErrorCode::InvalidRequest,
                                                message: "confirmation required: pass --force"
                                                    .into(),
                                            }
                                        } else {
                                            RpcResponse::Accepted {
                                                job: Some(OpKind::Rebuild),
                                            }
                                        }
                                    }
                                    "tok-denied" => RpcResponse::Error {
                                        code: RpcErrorCode::PermissionDenied,
                                        message: "read-only peer".into(),
                                    },
                                    "tok-stale" => {
                                        RpcResponse::Conflict(ConflictReason::StalePlan {
                                            expected: "aaa".into(),
                                            current: "bbb".into(),
                                        })
                                    }
                                    _ => RpcResponse::Error {
                                        code: RpcErrorCode::NotFound,
                                        message: "unknown plan_token".into(),
                                    },
                                };
                                send_wire(&mut wh, wire_req.id, resp).await;
                            }
                            _ => {
                                send_wire(
                                    &mut wh,
                                    wire_req.id,
                                    RpcResponse::Error {
                                        code: RpcErrorCode::InvalidRequest,
                                        message: "unsupported mock op".into(),
                                    },
                                )
                                .await;
                            }
                        }
                    });
                }
            });

            Self {
                frame_tx,
                stop_tx,
                handle,
            }
        }

        fn send_frame(&self, frame: StreamFrame) {
            let _ = self.frame_tx.send(frame);
        }

        async fn stop(self) {
            let _ = self.stop_tx.send(true);
            let _ = self.handle.await;
        }
    }

    async fn send_wire(
        wh: &mut tokio::net::unix::OwnedWriteHalf,
        id: Option<u64>,
        resp: RpcResponse,
    ) {
        let mut bytes = serde_json::to_vec(&WireResponse::new(id, resp)).unwrap();
        bytes.push(b'\n');
        let _ = wh.write_all(&bytes).await;
        let _ = wh.flush().await;
    }

    async fn send_frame(wh: &mut tokio::net::unix::OwnedWriteHalf, frame: &StreamFrame) -> bool {
        let mut bytes = serde_json::to_vec(frame).unwrap();
        bytes.push(b'\n');
        wh.write_all(&bytes).await.is_ok() && wh.flush().await.is_ok()
    }

    fn write_stopped_pool_config(var_dir: &StdPath, name: &str, guid: Guid) {
        let parity_geom =
            MetaGeometry::dedicated_partition(16 << 20, 32 << 20, 16 << 20, MetaParams::default())
                .unwrap();
        let meta = ArrayMeta {
            format_version: ARRAY_META_FORMAT_V2,
            metadata_mode: MetadataMode::ParityMeta,
            parity_scheme: ParityScheme::Native,
            array_guid: guid,
            array_name: name.into(),
            granule_size: 4096,
            region_size: 16 << 20,
            members: vec![
                MemberMeta {
                    guid: Guid([0x31; 32]),
                    name: "d0".into(),
                    role: MemberRole::Data,
                    state: MemberState::Ok,
                    usable_bytes: 32 << 20,
                    io_offset: 0,
                    slot: None,
                    parity_epoch: 0,
                    tail_geom: None,
                    identity: Some(DataDiskIdentity {
                        dev_len_bytes: 32 << 20,
                        part_uuid: None,
                        gpt_disk_guid: None,
                        hw_ids: Vec::new(),
                        fs_sig: None,
                        file_hint: Some("/tmp/backup_d0.img".into()),
                    }),
                },
                MemberMeta {
                    guid: Guid([0x32; 32]),
                    name: "p0".into(),
                    role: MemberRole::Parity,
                    state: MemberState::Ok,
                    usable_bytes: 32 << 20,
                    io_offset: 0,
                    slot: None,
                    parity_epoch: 0,
                    tail_geom: Some(parity_geom),
                    identity: None,
                },
            ],
            replacements: Vec::new(),
            lineage: Vec::new(),
        };
        let env = ConfigEnvelope::new(4, 1, CommitPhase::Committed, Hash128::ZERO, meta).unwrap();
        let dir = var_dir.join("pools").join(guid.to_hex());
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(
            dir.join("config.json"),
            serde_json::to_vec_pretty(&env).unwrap(),
        )
        .unwrap();
    }

    async fn spawn_mock_admin_sock(
        run_dir: &StdPath,
        foreign_guid: Guid,
    ) -> (
        tokio::sync::watch::Sender<bool>,
        tokio::task::JoinHandle<()>,
    ) {
        let sock = run_dir.join("admin.sock");
        let _ = std::fs::remove_file(&sock);
        let listener = UnixListener::bind(&sock).unwrap();
        let (stop_tx, mut stop_rx) = tokio::sync::watch::channel(false);

        let handle = tokio::spawn(async move {
            loop {
                let acc = tokio::select! {
                    biased;
                    _ = stop_rx.changed() => break,
                    res = listener.accept() => res,
                };
                let Ok((stream, _)) = acc else { break };
                tokio::spawn(async move {
                    let (rh, mut wh) = stream.into_split();
                    let mut br = BufReader::new(rh);
                    let mut line = String::new();
                    if br.read_line(&mut line).await.unwrap_or(0) == 0 {
                        return;
                    }
                    let Ok(req) = serde_json::from_str::<WireRequest>(line.trim()) else {
                        return;
                    };
                    let resp = match req.req {
                        RpcRequest::ScanSystem => RpcResponse::SystemScan(SystemScanResult {
                            pools: vec![ScannedPool {
                                pool_name: "nomad".into(),
                                pool_guid: foreign_guid,
                                config_seqno: 9,
                                metadata_mode: MetadataMode::ParityMeta,
                                parity_scheme: ParityScheme::Native,
                                local: false,
                                member_count: 3,
                                found_members: 3,
                            }],
                            devices: Vec::new(),
                        }),
                        RpcRequest::Plan { action } => RpcResponse::Plan(ActionPlan {
                            plan_token: "tok-admin-wipe".into(),
                            ttl_secs: 120,
                            summary: format!("ring3 {:?}", action),
                            target_fingerprint: "fp-admin".into(),
                            impacts: Vec::new(),
                            required_confirmations: ConfirmFlags {
                                confirm_pool: Some("backup".into()),
                                ..Default::default()
                            },
                        }),
                        RpcRequest::Execute {
                            plan_token,
                            confirm,
                        } => {
                            if plan_token == "tok-admin-wipe"
                                && confirm.confirm_pool.as_deref() == Some("backup")
                            {
                                RpcResponse::Ok
                            } else {
                                RpcResponse::Error {
                                    code: RpcErrorCode::InvalidRequest,
                                    message: "confirmation required: pass --confirm-pool backup"
                                        .into(),
                                }
                            }
                        }
                        _ => RpcResponse::Error {
                            code: RpcErrorCode::InvalidRequest,
                            message: "unsupported admin op".into(),
                        },
                    };
                    send_wire(&mut wh, req.id, resp).await;
                });
            }
        });

        (stop_tx, handle)
    }

    async fn wait_pool_connected(addr: SocketAddr, guid: &str, auth_hdr: Option<(&str, &str)>) {
        let deadline = Instant::now() + Duration::from_secs(5);
        loop {
            let hdrs: Vec<(&str, &str)> = auth_hdr.into_iter().collect();
            let resp = http_req(addr, "GET", "/api/v1/pools", &hdrs, None).await;
            if resp.status == 200
                && let Ok(v) = serde_json::from_str::<PoolsListResponse>(&resp.body)
                && v.live
                    .iter()
                    .any(|p| p.pool_guid == guid && p.connected && p.state.is_some())
            {
                return;
            }
            assert!(
                Instant::now() < deadline,
                "timed out waiting for pool {guid} snapshot"
            );
            tokio::time::sleep(Duration::from_millis(25)).await;
        }
    }

    // ---- Integration Tests -------------------------------------------------

    #[tokio::test]
    async fn startup_loopback_guard_and_auth_csrf_matrix() {
        // 1. Non-loopback + --dev-no-auth MUST fail before binding.
        let non_lo = SocketAddr::new(IpAddr::V4(Ipv4Addr::UNSPECIFIED), 8443);
        assert!(AuthConfig::resolve(non_lo, None, None, None, true).is_err());

        let tmp = tempfile::tempdir().unwrap();
        let run_dir = tmp.path().join("run");
        let var_dir = tmp.path().join("var");
        let guid = Guid([0xaa; 32]);
        let worker = MockPoolWorker::spawn(&run_dir, "tank", guid, 1001, 4100).await;

        let lo = SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0);

        // 2. Bearer token mode: 401 without/wrong token, 200 with Bearer, 403 on cross-origin POST.
        let bearer_auth = AuthConfig::resolve(lo, Some("secret-tok"), None, None, false).unwrap();
        let srv = WebServer::start(
            lo,
            run_dir.clone(),
            var_dir.clone(),
            bearer_auth,
            Duration::from_millis(100),
        )
        .await
        .unwrap();
        let addr = srv.local_addr;
        wait_pool_connected(
            addr,
            &guid.to_hex(),
            Some(("Authorization", "Bearer secret-tok")),
        )
        .await;

        let unauth = http_req(addr, "GET", "/api/v1/pools", &[], None).await;
        assert_eq!(unauth.status, 401);
        assert!(unauth.headers.contains_key("www-authenticate"));

        let unauth_metrics = http_req(addr, "GET", "/metrics", &[], None).await;
        assert_eq!(unauth_metrics.status, 401);

        let wrong = http_req(
            addr,
            "GET",
            "/api/v1/pools",
            &[("Authorization", "Bearer wrong")],
            None,
        )
        .await;
        assert_eq!(wrong.status, 401);

        let plan_body = serde_json::json!({
            "target_pool": guid.to_hex(),
            "action": { "kind": "pool_rename", "new_name": "tank2" }
        })
        .to_string();

        // Bearer auth on POST without Origin/X-Requested-With succeeds.
        let ok_post = http_req(
            addr,
            "POST",
            "/api/v1/plan",
            &[
                ("Authorization", "Bearer secret-tok"),
                ("Content-Type", "application/json"),
            ],
            Some(&plan_body),
        )
        .await;
        assert_eq!(ok_post.status, 200);

        // Cross-origin Origin header on POST is blocked with 403 even with Bearer auth.
        let cross_origin = http_req(
            addr,
            "POST",
            "/api/v1/plan",
            &[
                ("Authorization", "Bearer secret-tok"),
                ("Content-Type", "application/json"),
                ("Origin", "https://evil.example"),
            ],
            Some(&plan_body),
        )
        .await;
        assert_eq!(cross_origin.status, 403);
        assert!(cross_origin.body.contains("csrf_rejected"));
        srv.shutdown().await.unwrap();

        // 3. Trusted reverse-proxy header mode enforces CSRF on POST.
        let proxy_auth =
            AuthConfig::resolve(lo, None, None, Some("X-Auth-Request-User"), false).unwrap();
        let srv_proxy = WebServer::start(
            lo,
            run_dir.clone(),
            var_dir.clone(),
            proxy_auth,
            Duration::from_millis(100),
        )
        .await
        .unwrap();
        let paddr = srv_proxy.local_addr;
        wait_pool_connected(
            paddr,
            &guid.to_hex(),
            Some(("X-Auth-Request-User", "alice")),
        )
        .await;

        let proxy_missing_csrf = http_req(
            paddr,
            "POST",
            "/api/v1/plan",
            &[
                ("X-Auth-Request-User", "alice"),
                ("Content-Type", "application/json"),
            ],
            Some(&plan_body),
        )
        .await;
        assert_eq!(proxy_missing_csrf.status, 403);

        let proxy_xrw = http_req(
            paddr,
            "POST",
            "/api/v1/plan",
            &[
                ("X-Auth-Request-User", "alice"),
                ("X-Requested-With", "ferraid-web"),
                ("Content-Type", "application/json"),
            ],
            Some(&plan_body),
        )
        .await;
        assert_eq!(proxy_xrw.status, 200);

        let same_origin = format!("http://{paddr}");
        let proxy_origin = http_req(
            paddr,
            "POST",
            "/api/v1/plan",
            &[
                ("X-Auth-Request-User", "alice"),
                ("Origin", &same_origin),
                ("Content-Type", "application/json"),
            ],
            Some(&plan_body),
        )
        .await;
        assert_eq!(proxy_origin.status, 200);
        srv_proxy.shutdown().await.unwrap();

        // 4. Loopback --dev-no-auth accepts GET without credentials, still enforces CSRF on POST.
        let dev_auth = AuthConfig::resolve(lo, None, None, None, true).unwrap();
        let srv_dev = WebServer::start(
            lo,
            run_dir.clone(),
            var_dir.clone(),
            dev_auth,
            Duration::from_millis(100),
        )
        .await
        .unwrap();
        let daddr = srv_dev.local_addr;
        wait_pool_connected(daddr, &guid.to_hex(), None).await;

        let dev_post_no_csrf = http_req(
            daddr,
            "POST",
            "/api/v1/plan",
            &[("Content-Type", "application/json")],
            Some(&plan_body),
        )
        .await;
        assert_eq!(dev_post_no_csrf.status, 403);

        let dev_post_csrf = http_req(
            daddr,
            "POST",
            "/api/v1/plan",
            &[
                ("Content-Type", "application/json"),
                ("X-Requested-With", "ferraid-ui"),
            ],
            Some(&plan_body),
        )
        .await;
        assert_eq!(dev_post_csrf.status, 200);

        srv_dev.shutdown().await.unwrap();
        worker.stop().await;
    }

    #[tokio::test]
    async fn full_mock_uds_rest_sse_ws_plan_execute_metrics_and_boot_id_recovery() {
        let tmp = tempfile::tempdir().unwrap();
        let run_dir = tmp.path().join("run");
        let var_dir = tmp.path().join("var");
        std::fs::create_dir_all(&run_dir).unwrap();
        std::fs::create_dir_all(&var_dir).unwrap();

        let live_guid = Guid([0xaa; 32]);
        let stopped_guid = Guid([0xbb; 32]);
        let foreign_guid = Guid([0xcc; 32]);

        write_stopped_pool_config(&var_dir, "backup", stopped_guid);
        let worker1 = MockPoolWorker::spawn(&run_dir, "tank", live_guid, 1001, 5001).await;
        let (admin_stop, admin_handle) = spawn_mock_admin_sock(&run_dir, foreign_guid).await;

        let lo = SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0);
        let auth = AuthConfig::resolve(lo, Some("tok123"), None, None, false).unwrap();
        let srv = WebServer::start(
            lo,
            run_dir.clone(),
            var_dir.clone(),
            auth,
            Duration::from_millis(100),
        )
        .await
        .unwrap();
        let addr = srv.local_addr;
        let auth_hdr = ("Authorization", "Bearer tok123");

        wait_pool_connected(addr, &live_guid.to_hex(), Some(auth_hdr)).await;

        // 1. GET /api/v1/pools (live + stopped + foreign via admin.sock)
        let pools_resp = http_req(addr, "GET", "/api/v1/pools", &[auth_hdr], None).await;
        assert_eq!(pools_resp.status, 200);
        let list: PoolsListResponse = serde_json::from_str(&pools_resp.body).unwrap();
        assert_eq!(list.live.len(), 1);
        assert_eq!(list.live[0].pool_name, "tank");
        assert_eq!(list.live[0].boot_id, 1001);
        assert_eq!(list.stopped.len(), 1);
        assert_eq!(list.stopped[0].pool_name, "backup");
        assert!(list.admin_available);
        assert_eq!(list.foreign.len(), 1);
        assert_eq!(list.foreign[0].pool_name, "nomad");

        // 2. GET /api/v1/pools/{guid} (live, stopped, 404)
        let live_detail = http_req(
            addr,
            "GET",
            &format!("/api/v1/pools/{}", live_guid.to_hex()),
            &[auth_hdr],
            None,
        )
        .await;
        assert_eq!(live_detail.status, 200);
        let st_info: StatusInfo = serde_json::from_str(&live_detail.body).unwrap();
        assert_eq!(st_info.boot_id, 1001);
        assert_eq!(st_info.status.array_name, "tank");

        let stopped_detail = http_req(
            addr,
            "GET",
            &format!("/api/v1/pools/{}", stopped_guid.to_hex()),
            &[auth_hdr],
            None,
        )
        .await;
        assert_eq!(stopped_detail.status, 200);
        let stopped_info: StoppedPoolInfo = serde_json::from_str(&stopped_detail.body).unwrap();
        assert!(!stopped_info.online);
        assert_eq!(stopped_info.pool_name, "backup");

        let missing = http_req(addr, "GET", "/api/v1/pools/deadbeef", &[auth_hdr], None).await;
        assert_eq!(missing.status, 404);

        // 3. GET /api/v1/pools/{guid}/events?since=1&limit=2
        let ev_resp = http_req(
            addr,
            "GET",
            &format!(
                "/api/v1/pools/{}/events?since=1&limit=2",
                live_guid.to_hex()
            ),
            &[auth_hdr],
            None,
        )
        .await;
        assert_eq!(ev_resp.status, 200);
        let evs: PoolEventsResponse = serde_json::from_str(&ev_resp.body).unwrap();
        assert_eq!(evs.latest_seq, 3);
        assert_eq!(evs.events.len(), 2);
        assert_eq!(evs.events[0].seq, 2);
        assert_eq!(evs.events[1].seq, 3);

        // 4. GET /metrics (exact Content-Type & all 11 metric families)
        let metrics_resp = http_req(addr, "GET", "/metrics", &[auth_hdr], None).await;
        assert_eq!(metrics_resp.status, 200);
        assert_eq!(
            metrics_resp.headers.get("content-type").map(String::as_str),
            Some(PROMETHEUS_CONTENT_TYPE)
        );
        let g = live_guid.to_hex();
        for expected in [
            format!("ferraid_pool_info{{pool=\"tank\",guid=\"{g}\""),
            format!("ferraid_pool_state{{pool=\"tank\",guid=\"{g}\""),
            format!("ferraid_pool_dirty_regions{{pool=\"tank\",guid=\"{g}\""),
            format!("ferraid_pool_intent_degraded{{pool=\"tank\",guid=\"{g}\""),
            format!("ferraid_pool_config_copies{{pool=\"tank\",guid=\"{g}\""),
            format!("ferraid_disk_health{{pool=\"tank\",guid=\"{g}\",disk=\"d0\""),
            format!(
                "ferraid_disk_io_ops_total{{pool=\"tank\",guid=\"{g}\",disk=\"d0\",role=\"data\",layer=\"guest\",op=\"read\"}} 10"
            ),
            format!(
                "ferraid_disk_io_bytes_total{{pool=\"tank\",guid=\"{g}\",disk=\"p0\",role=\"parity\",layer=\"intent\",op=\"total\"}} 20480"
            ),
            format!(
                "ferraid_disk_errors_total{{pool=\"tank\",guid=\"{g}\",disk=\"d0\",role=\"data\",kind=\"read\"}} 0"
            ),
            format!(
                "ferraid_disk_io_latency_microseconds_bucket{{pool=\"tank\",guid=\"{g}\",disk=\"d0\",class=\"data\",op=\"read\",le=\"2\"}} 1"
            ),
            format!(
                "ferraid_disk_io_latency_microseconds_bucket{{pool=\"tank\",guid=\"{g}\",disk=\"d0\",class=\"data\",op=\"read\",le=\"16\"}} 2"
            ),
            format!(
                "ferraid_disk_io_latency_microseconds_bucket{{pool=\"tank\",guid=\"{g}\",disk=\"d0\",class=\"data\",op=\"read\",le=\"+Inf\"}} 2"
            ),
            format!(
                "ferraid_vdev_guest_latency_microseconds_bucket{{pool=\"tank\",guid=\"{g}\",vdev=\"d0\",op=\"all\",le=\"16\"}} 1"
            ),
            format!(
                "ferraid_vdev_guest_latency_microseconds_bucket{{pool=\"tank\",guid=\"{g}\",vdev=\"d0\",op=\"all\",le=\"+Inf\"}} 2"
            ),
            format!(
                "ferraid_job_progress_ratio{{pool=\"tank\",guid=\"{g}\",op=\"scrub\"}} 0.500000"
            ),
            format!(
                "ferraid_job_rate_bytes_per_second{{pool=\"tank\",guid=\"{g}\",op=\"scrub\"}} 8388608"
            ),
        ] {
            assert!(
                metrics_resp.body.contains(&expected),
                "missing expected Prometheus line `{expected}` in:\n{}",
                metrics_resp.body
            );
        }

        // 5. POST /api/v1/plan & POST /api/v1/execute (200 / 202 / 403 / 409 / 422 / 404 / Ring-3 200 & 503)
        let json_hdrs = [auth_hdr, ("Content-Type", "application/json")];

        // 5a. Ring-2 Plan + Execute -> 200 OK
        let r_plan = http_req(
            addr,
            "POST",
            "/api/v1/plan",
            &json_hdrs,
            Some(
                &serde_json::json!({
                    "target_pool": "tank",
                    "action": { "kind": "pool_rename", "new_name": "tank2" }
                })
                .to_string(),
            ),
        )
        .await;
        assert_eq!(r_plan.status, 200);
        let plan_ok: ActionPlan = serde_json::from_str(&r_plan.body).unwrap();
        assert_eq!(plan_ok.plan_token, "tok-ok");

        let r_exec_ok = http_req(
            addr,
            "POST",
            "/api/v1/execute",
            &json_hdrs,
            Some(
                &serde_json::json!({
                    "target_pool": "tank",
                    "plan_token": "tok-ok",
                    "confirm": {}
                })
                .to_string(),
            ),
        )
        .await;
        assert_eq!(r_exec_ok.status, 200);

        // 5b. Ring-2 DiskReplace: missing --force -> 422; with force: true -> 202 Accepted
        let r_plan_rep = http_req(
            addr,
            "POST",
            "/api/v1/plan",
            &json_hdrs,
            Some(
                &serde_json::json!({
                    "target_pool": "tank",
                    "action": { "kind": "disk_replace", "disk": "d0", "new_dev": "/dev/loop9" }
                })
                .to_string(),
            ),
        )
        .await;
        assert_eq!(r_plan_rep.status, 200);

        let r_exec_422 = http_req(
            addr,
            "POST",
            "/api/v1/execute",
            &json_hdrs,
            Some(
                &serde_json::json!({
                    "target_pool": "tank",
                    "plan_token": "tok-replace",
                    "confirm": { "force": false }
                })
                .to_string(),
            ),
        )
        .await;
        assert_eq!(r_exec_422.status, 422);

        let r_exec_202 = http_req(
            addr,
            "POST",
            "/api/v1/execute",
            &json_hdrs,
            Some(
                &serde_json::json!({
                    "target_pool": "tank",
                    "plan_token": "tok-replace",
                    "confirm": { "force": true }
                })
                .to_string(),
            ),
        )
        .await;
        assert_eq!(r_exec_202.status, 202);

        // 5c. 403 PermissionDenied, 409 StalePlan, 404 NotFound
        let r_exec_403 = http_req(
            addr,
            "POST",
            "/api/v1/execute",
            &json_hdrs,
            Some(
                &serde_json::json!({
                    "target_pool": "tank",
                    "plan_token": "tok-denied",
                    "confirm": {}
                })
                .to_string(),
            ),
        )
        .await;
        assert_eq!(r_exec_403.status, 403);

        let r_exec_409 = http_req(
            addr,
            "POST",
            "/api/v1/execute",
            &json_hdrs,
            Some(
                &serde_json::json!({
                    "target_pool": "tank",
                    "plan_token": "tok-stale",
                    "confirm": {}
                })
                .to_string(),
            ),
        )
        .await;
        assert_eq!(r_exec_409.status, 409);
        assert!(r_exec_409.body.contains("stale_plan"));

        let r_exec_404 = http_req(
            addr,
            "POST",
            "/api/v1/execute",
            &json_hdrs,
            Some(
                &serde_json::json!({
                    "target_pool": "tank",
                    "plan_token": "tok-missing",
                    "confirm": {}
                })
                .to_string(),
            ),
        )
        .await;
        assert_eq!(r_exec_404.status, 404);

        // 5d. Ring-3 DiskWipe via admin.sock -> 200 Plan -> 422 missing confirm -> 200 Execute
        let r_r3_plan = http_req(
            addr,
            "POST",
            "/api/v1/plan",
            &json_hdrs,
            Some(
                &serde_json::json!({
                    "action": { "kind": "disk_wipe", "devices": ["/dev/loop9"] }
                })
                .to_string(),
            ),
        )
        .await;
        assert_eq!(r_r3_plan.status, 200);

        let r_r3_exec = http_req(
            addr,
            "POST",
            "/api/v1/execute",
            &json_hdrs,
            Some(
                &serde_json::json!({
                    "plan_token": "tok-admin-wipe",
                    "confirm": { "confirm_pool": "backup" }
                })
                .to_string(),
            ),
        )
        .await;
        assert_eq!(r_r3_exec.status, 200);

        // Disable admin.sock -> Ring-3 Plan returns 503 cleanly.
        let _ = admin_stop.send(true);
        let _ = admin_handle.await;
        let _ = std::fs::remove_file(run_dir.join("admin.sock"));
        let r_r3_503 = http_req(
            addr,
            "POST",
            "/api/v1/plan",
            &json_hdrs,
            Some(
                &serde_json::json!({
                    "action": { "kind": "disk_wipe", "devices": ["/dev/loop9"] }
                })
                .to_string(),
            ),
        )
        .await;
        assert_eq!(r_r3_503.status, 503);

        // 6. Concurrent SSE + WebSocket streaming & recovery continuity across worker `boot_id` change!
        let mut sse = TestSseClient::connect(
            addr,
            &format!("/api/v1/stream?pool={}", live_guid.to_hex()),
            &[auth_hdr],
        )
        .await;
        let mut ws = TestWsClient::connect(
            addr,
            &format!("/api/v1/ws?pool={}", live_guid.to_hex()),
            &[auth_hdr],
        )
        .await;

        // Both clients immediately receive cached initial Snapshot from worker1 (boot_id = 1001).
        let sse_init = sse.next_envelope().await;
        let ws_init = ws.next_envelope().await;
        assert!(matches!(
            sse_init.frame,
            StreamFrame::Snapshot(ref s) if s.boot_id == 1001
        ));
        assert!(matches!(
            ws_init.frame,
            StreamFrame::Snapshot(ref s) if s.boot_id == 1001
        ));

        // Broadcast a live MetricsTick from worker1 -> both SSE & WS receive it.
        worker1.send_frame(StreamFrame::MetricsTick(MetricsTick {
            uptime_ms: 5000,
            config_seqno: 7,
            dirty_regions: 2,
            array_totals: ArrayLiveTotals::default(),
            disks: Vec::new(),
            vdevs: Vec::new(),
            ops: Vec::new(),
        }));
        let sse_tick1 = sse.next_envelope().await;
        let ws_tick1 = ws.next_envelope().await;
        assert!(matches!(
            sse_tick1.frame,
            StreamFrame::MetricsTick(ref t) if t.uptime_ms == 5000
        ));
        assert!(matches!(
            ws_tick1.frame,
            StreamFrame::MetricsTick(ref t) if t.uptime_ms == 5000
        ));

        // Simulate UBLK_F_USER_RECOVERY worker restart: worker1 dies, worker2 binds pool.sock
        // with boot_id = 2002 while BOTH SSE and WS browser connections remain open!
        worker1.stop().await;
        let worker2 = MockPoolWorker::spawn(&run_dir, "tank", live_guid, 2002, 6002).await;

        // Wait until SSE & WS receive fresh Snapshot from worker2 (`boot_id == 2002`).
        let mut sse_saw_new_boot = false;
        for _ in 0..8 {
            let env = sse.next_envelope().await;
            if matches!(env.frame, StreamFrame::Snapshot(ref s) if s.boot_id == 2002) {
                sse_saw_new_boot = true;
                break;
            }
        }
        assert!(
            sse_saw_new_boot,
            "SSE stream did not receive boot_id=2002 Snapshot"
        );

        let mut ws_saw_new_boot = false;
        for _ in 0..8 {
            let env = ws.next_envelope().await;
            if matches!(env.frame, StreamFrame::Snapshot(ref s) if s.boot_id == 2002) {
                ws_saw_new_boot = true;
                break;
            }
        }
        assert!(
            ws_saw_new_boot,
            "WS stream did not receive boot_id=2002 Snapshot"
        );

        // Emit WorkerRecovered event from worker2 -> BOTH original streams receive it cleanly!
        worker2.send_frame(StreamFrame::Event(ArrayEvent {
            seq: 1,
            boot_id: 2002,
            timestamp_unix_ms: 1_700_000_005_000,
            uptime_ms: 50,
            severity: Severity::Info,
            kind: EventKind::WorkerRecovered {
                reattached_vdevs: 1,
            },
        }));

        let sse_rec = sse.next_envelope().await;
        let ws_rec = ws.next_envelope().await;
        assert!(matches!(
            sse_rec.frame,
            StreamFrame::Event(ref e)
                if e.boot_id == 2002
                    && e.kind == EventKind::WorkerRecovered { reattached_vdevs: 1 }
        ));
        assert!(matches!(
            ws_rec.frame,
            StreamFrame::Event(ref e)
                if e.boot_id == 2002
                    && e.kind == EventKind::WorkerRecovered { reattached_vdevs: 1 }
        ));

        drop(sse);
        drop(ws);
        srv.shutdown().await.unwrap();
        worker2.stop().await;
    }

    #[tokio::test]
    async fn inotify_discovers_dynamic_pools_and_cuts_over_boot_id_without_polling() {
        let tmp = tempfile::tempdir().unwrap();
        let run_dir = tmp.path().join("run");
        let var_dir = tmp.path().join("var");
        std::fs::create_dir_all(run_dir.join("pools")).unwrap();
        std::fs::create_dir_all(var_dir.join("pools")).unwrap();

        let lo = SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0);
        let auth = AuthConfig::resolve(lo, None, None, None, true).unwrap();
        // 60-second fallback interval guarantees all discoveries below MUST come
        // directly from Linux `inotify` + `AsyncFd`, not periodic polling.
        let srv = WebServer::start(
            lo,
            run_dir.clone(),
            var_dir.clone(),
            auth,
            Duration::from_secs(60),
        )
        .await
        .unwrap();
        let addr = srv.local_addr;

        // Open SSE stream BEFORE any pool exists.
        let mut sse = TestSseClient::connect(addr, "/api/v1/stream", &[]).await;

        // Dynamically spawn live pool + stopped pool after watcher is running.
        let live_guid = Guid([0x55; 32]);
        let stopped_guid = Guid([0x66; 32]);
        let worker1 = MockPoolWorker::spawn(&run_dir, "dynpool", live_guid, 10, 7001).await;
        write_stopped_pool_config(&var_dir, "dynstopped", stopped_guid);

        // SSE receives Snapshot(boot_id=10) rapidly via inotify.
        let env1 = sse.next_envelope().await;
        assert!(matches!(
            env1.frame,
            StreamFrame::Snapshot(ref s) if s.boot_id == 10 && s.status.array_name == "dynpool"
        ));

        // Verify stopped pool was also picked up dynamically via inotify.
        let deadline = Instant::now() + Duration::from_secs(3);
        loop {
            let r = http_req(addr, "GET", "/api/v1/pools", &[], None).await;
            let list: PoolsListResponse = serde_json::from_str(&r.body).unwrap();
            if list.stopped.iter().any(|p| p.pool_name == "dynstopped") {
                break;
            }
            assert!(
                Instant::now() < deadline,
                "inotify did not pick up stopped config.json"
            );
            tokio::time::sleep(Duration::from_millis(25)).await;
        }

        // Replace `pool.sock` and atomically rewrite `meta.json` (`boot_id=20`)
        // while `worker1` is STILL holding the old unlinked socket open — proves
        // `inotify` actively triggers reconnect_notify on `boot_id`/inode change!
        let worker2 = MockPoolWorker::spawn(&run_dir, "dynpool", live_guid, 20, 7002).await;
        let mut saw_20 = false;
        for _ in 0..8 {
            let env = sse.next_envelope().await;
            if matches!(env.frame, StreamFrame::Snapshot(ref s) if s.boot_id == 20) {
                saw_20 = true;
                break;
            }
        }
        assert!(saw_20, "inotify did not cut over to boot_id=20 worker");

        drop(sse);
        srv.shutdown().await.unwrap();
        worker1.stop().await;
        worker2.stop().await;
    }

    #[tokio::test]
    async fn get_pool_events_surfaces_permission_denied_and_unavailable_errors() {
        let tmp = tempfile::tempdir().unwrap();
        let run_dir = tmp.path().join("run");
        let var_dir = tmp.path().join("var");
        let guid = Guid([0x71; 32]);
        let pool_dir = run_dir.join("pools").join(guid.to_hex());
        std::fs::create_dir_all(&pool_dir).unwrap();
        let sock_path = pool_dir.join("pool.sock");
        let listener = UnixListener::bind(&sock_path).unwrap();

        let meta = RuntimeMeta {
            pool_guid: guid.to_hex(),
            pool_name: "evpool".into(),
            pid: 8001,
            boot_id: 11,
            protocol_version: 2,
            started_at_unix: 1_700_000_000,
        };
        std::fs::write(
            pool_dir.join("meta.json"),
            serde_json::to_vec(&meta).unwrap(),
        )
        .unwrap();

        // Mock worker that sends a valid Subscribe Snapshot (populating the cached
        // event ring), but rejects single-reply `RpcRequest::Events` with PermissionDenied.
        let status = sample_status("evpool", guid, 11, 8001);
        let (stop_tx, mut stop_rx) = tokio::sync::watch::channel(false);
        let worker_handle = tokio::spawn(async move {
            loop {
                let acc = tokio::select! {
                    biased;
                    _ = stop_rx.changed() => break,
                    res = listener.accept() => res,
                };
                let Ok((stream, _)) = acc else { break };
                let st = status.clone();
                let mut conn_stop = stop_rx.clone();
                tokio::spawn(async move {
                    let (rh, mut wh) = stream.into_split();
                    let mut br = BufReader::new(rh);
                    let mut line = String::new();
                    if br.read_line(&mut line).await.unwrap_or(0) == 0 {
                        return;
                    }
                    let Ok(req) = serde_json::from_str::<WireRequest>(line.trim()) else {
                        return;
                    };
                    match req.req {
                        RpcRequest::Subscribe { .. } => {
                            send_frame(&mut wh, &StreamFrame::Snapshot(Box::new(st))).await;
                            let _ = conn_stop.changed().await;
                        }
                        RpcRequest::Events { .. } => {
                            send_wire(
                                &mut wh,
                                req.id,
                                RpcResponse::Error {
                                    code: RpcErrorCode::PermissionDenied,
                                    message: "peer denied on events".into(),
                                },
                            )
                            .await;
                        }
                        _ => {}
                    }
                });
            }
        });

        let lo = SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0);
        let auth = AuthConfig::resolve(lo, Some("ev-tok"), None, None, false).unwrap();
        let srv = WebServer::start(
            lo,
            run_dir.clone(),
            var_dir.clone(),
            auth,
            Duration::from_secs(60),
        )
        .await
        .unwrap();
        let addr = srv.local_addr;
        let auth_hdr = ("Authorization", "Bearer ev-tok");

        wait_pool_connected(addr, &guid.to_hex(), Some(auth_hdr)).await;

        // 1. PermissionDenied RPC error MUST return 403 Forbidden (never 200 cached fallback).
        let r_denied = http_req(
            addr,
            "GET",
            &format!("/api/v1/pools/{}/events", guid.to_hex()),
            &[auth_hdr],
            None,
        )
        .await;
        assert_eq!(r_denied.status, 403, "body={}", r_denied.body);
        assert!(r_denied.body.contains("permission_denied"));

        // 2. Dead / unreachable pool.sock (while meta.json remains) MUST return 503 Service Unavailable.
        let _ = stop_tx.send(true);
        let _ = worker_handle.await;
        let _ = std::fs::remove_file(&sock_path);

        let r_unavail = http_req(
            addr,
            "GET",
            &format!("/api/v1/pools/{}/events", guid.to_hex()),
            &[auth_hdr],
            None,
        )
        .await;
        assert_eq!(r_unavail.status, 503, "body={}", r_unavail.body);
        assert!(r_unavail.body.contains("pool_unavailable"));

        // 3. Socket-level EACCES from ClientError also maps to 403 Forbidden.
        let perm_resp = map_client_error(
            ClientError::Connect {
                path: sock_path.clone(),
                source: std::io::Error::from(std::io::ErrorKind::PermissionDenied),
            },
            false,
        );
        assert_eq!(perm_resp.status(), StatusCode::FORBIDDEN);

        srv.shutdown().await.unwrap();
    }

    #[tokio::test]
    async fn post_execute_rejects_unknown_or_mismatched_target_pool_without_hint_fallback() {
        let tmp = tempfile::tempdir().unwrap();
        let run_dir = tmp.path().join("run");
        let var_dir = tmp.path().join("var");
        let guid_a = Guid([0x81; 32]);
        let guid_b = Guid([0x82; 32]);
        let stopped_guid = Guid([0x83; 32]);
        let foreign_guid = Guid([0x84; 32]);

        write_stopped_pool_config(&var_dir, "stopped-pool", stopped_guid);
        let worker_a = MockPoolWorker::spawn(&run_dir, "pool-a", guid_a, 100, 9001).await;
        let worker_b = MockPoolWorker::spawn(&run_dir, "pool-b", guid_b, 200, 9002).await;
        let (admin_stop, admin_handle) = spawn_mock_admin_sock(&run_dir, foreign_guid).await;

        let lo = SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0);
        let auth = AuthConfig::resolve(lo, Some("exec-tok"), None, None, false).unwrap();
        let srv = WebServer::start(
            lo,
            run_dir.clone(),
            var_dir.clone(),
            auth,
            Duration::from_millis(100),
        )
        .await
        .unwrap();
        let addr = srv.local_addr;
        let auth_hdr = ("Authorization", "Bearer exec-tok");
        let json_hdrs = [auth_hdr, ("Content-Type", "application/json")];

        wait_pool_connected(addr, &guid_a.to_hex(), Some(auth_hdr)).await;
        wait_pool_connected(addr, &guid_b.to_hex(), Some(auth_hdr)).await;

        // Plan a Ring-2 action on `pool-a` (`tok-ok`) and a Ring-3 action on `admin.sock` (`tok-admin-wipe`).
        let p_a = http_req(
            addr,
            "POST",
            "/api/v1/plan",
            &json_hdrs,
            Some(
                &serde_json::json!({
                    "target_pool": "pool-a",
                    "action": { "kind": "pool_rename", "new_name": "pool-a2" }
                })
                .to_string(),
            ),
        )
        .await;
        assert_eq!(p_a.status, 200);

        let p_r3 = http_req(
            addr,
            "POST",
            "/api/v1/plan",
            &json_hdrs,
            Some(
                &serde_json::json!({
                    "action": { "kind": "disk_wipe", "devices": ["/dev/loop9"] }
                })
                .to_string(),
            ),
        )
        .await;
        assert_eq!(p_r3.status, 200);

        // 1. Unknown target_pool with cached Ring-2 token -> 404 (never falls back to cached_hint!).
        let r_unknown = http_req(
            addr,
            "POST",
            "/api/v1/execute",
            &json_hdrs,
            Some(
                &serde_json::json!({
                    "target_pool": "no-such-pool",
                    "plan_token": "tok-ok",
                    "confirm": {}
                })
                .to_string(),
            ),
        )
        .await;
        assert_eq!(r_unknown.status, 404, "body={}", r_unknown.body);

        // 2. Stopped target_pool with cached Ring-2 token -> 404 (never falls back to cached_hint!).
        let r_stopped = http_req(
            addr,
            "POST",
            "/api/v1/execute",
            &json_hdrs,
            Some(
                &serde_json::json!({
                    "target_pool": "stopped-pool",
                    "plan_token": "tok-ok",
                    "confirm": {}
                })
                .to_string(),
            ),
        )
        .await;
        assert_eq!(r_stopped.status, 404, "body={}", r_stopped.body);

        // 3. Unknown target_pool with cached Ring-3 token -> 404 (never falls back to admin.sock!).
        let r_unknown_r3 = http_req(
            addr,
            "POST",
            "/api/v1/execute",
            &json_hdrs,
            Some(
                &serde_json::json!({
                    "target_pool": "no-such-pool",
                    "plan_token": "tok-admin-wipe",
                    "confirm": { "confirm_pool": "backup" }
                })
                .to_string(),
            ),
        )
        .await;
        assert_eq!(r_unknown_r3.status, 404, "body={}", r_unknown_r3.body);

        // 4. Blank target_pool string -> 400 invalid_target_pool.
        let r_blank = http_req(
            addr,
            "POST",
            "/api/v1/execute",
            &json_hdrs,
            Some(
                &serde_json::json!({
                    "target_pool": "   ",
                    "plan_token": "tok-ok",
                    "confirm": {}
                })
                .to_string(),
            ),
        )
        .await;
        assert_eq!(r_blank.status, 400, "body={}", r_blank.body);
        assert!(r_blank.body.contains("invalid_target_pool"));

        // 5. Different live pool (`pool-b`) with `pool-a`'s token -> 400 target_pool_mismatch.
        let r_mismatch = http_req(
            addr,
            "POST",
            "/api/v1/execute",
            &json_hdrs,
            Some(
                &serde_json::json!({
                    "target_pool": "pool-b",
                    "plan_token": "tok-ok",
                    "confirm": {}
                })
                .to_string(),
            ),
        )
        .await;
        assert_eq!(r_mismatch.status, 400, "body={}", r_mismatch.body);
        assert!(r_mismatch.body.contains("target_pool_mismatch"));

        // 6. Live pool (`pool-a`) with Ring-3 admin token -> 400 target_pool_mismatch.
        let r_admin_mismatch = http_req(
            addr,
            "POST",
            "/api/v1/execute",
            &json_hdrs,
            Some(
                &serde_json::json!({
                    "target_pool": "pool-a",
                    "plan_token": "tok-admin-wipe",
                    "confirm": { "confirm_pool": "backup" }
                })
                .to_string(),
            ),
        )
        .await;
        assert_eq!(
            r_admin_mismatch.status, 400,
            "body={}",
            r_admin_mismatch.body
        );
        assert!(r_admin_mismatch.body.contains("target_pool_mismatch"));

        // 7. Exact matching executions still succeed cleanly.
        let r_ok_a = http_req(
            addr,
            "POST",
            "/api/v1/execute",
            &json_hdrs,
            Some(
                &serde_json::json!({
                    "target_pool": "pool-a",
                    "plan_token": "tok-ok",
                    "confirm": {}
                })
                .to_string(),
            ),
        )
        .await;
        assert_eq!(r_ok_a.status, 200);

        let r_ok_r3 = http_req(
            addr,
            "POST",
            "/api/v1/execute",
            &json_hdrs,
            Some(
                &serde_json::json!({
                    "plan_token": "tok-admin-wipe",
                    "confirm": { "confirm_pool": "backup" }
                })
                .to_string(),
            ),
        )
        .await;
        assert_eq!(r_ok_r3.status, 200);

        let _ = admin_stop.send(true);
        let _ = admin_handle.await;
        srv.shutdown().await.unwrap();
        worker_a.stop().await;
        worker_b.stop().await;
    }

    #[tokio::test]
    async fn metrics_reflects_live_metrics_tick_overlay_and_ws_cswsh_enforcement() {
        use ferraid_common::rpc::DiskTickSample;

        let tmp = tempfile::tempdir().unwrap();
        let run_dir = tmp.path().join("run");
        let var_dir = tmp.path().join("var");
        let guid = Guid([0x91; 32]);
        let g = guid.to_hex();
        let worker = MockPoolWorker::spawn(&run_dir, "tickpool", guid, 501, 9501).await;

        let lo = SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0);
        let auth = AuthConfig::resolve(lo, Some("tick-tok"), None, None, false).unwrap();
        let srv = WebServer::start(
            lo,
            run_dir.clone(),
            var_dir.clone(),
            auth,
            Duration::from_millis(100),
        )
        .await
        .unwrap();
        let addr = srv.local_addr;
        let auth_hdr = ("Authorization", "Bearer tick-tok");

        wait_pool_connected(addr, &g, Some(auth_hdr)).await;

        // Subscribe via SSE so we know precisely when the registry has processed each tick.
        let mut sse =
            TestSseClient::connect(addr, &format!("/api/v1/stream?pool={g}"), &[auth_hdr]).await;
        let _init = sse.next_envelope().await;

        // 1. Send a live MetricsTick updating dirty_regions, disk errors, and scrub progress.
        worker.send_frame(StreamFrame::MetricsTick(MetricsTick {
            uptime_ms: 90_000,
            config_seqno: 7,
            dirty_regions: 11,
            array_totals: ArrayLiveTotals::default(),
            disks: vec![
                DiskTickSample {
                    member_idx: 0,
                    inflight: 3,
                    rates: DiskLiveRates::default(),
                    intent_writes_per_sec: 0,
                    intent_p99_us: None,
                    read_errors: 4,
                    write_errors: 2,
                    intent_errors: 0,
                },
                DiskTickSample {
                    member_idx: 1,
                    inflight: 1,
                    rates: DiskLiveRates::default(),
                    intent_writes_per_sec: 12,
                    intent_p99_us: Some(400),
                    read_errors: 0,
                    write_errors: 0,
                    intent_errors: 5,
                },
            ],
            vdevs: Vec::new(),
            ops: vec![OpProgress {
                snapshot: LiveJobSnapshot::Scrub(ScrubReport {
                    progress: Progress {
                        kind: OpKind::Scrub,
                        unit: OpUnit::Granules,
                        cursor: 80,
                        total: 100,
                        done: false,
                    },
                    clean: 80,
                    repaired_parity: 0,
                    repairs: Default::default(),
                    aborted: false,
                }),
                elapsed_ms: 2000,
                rate: WindowedRate {
                    bytes_per_sec: 16_777_216,
                    eta_ms: Some(500),
                },
                paused: false,
                cancellable: true,
            }],
        }));
        let _tick1 = sse.next_envelope().await;

        let m1 = http_req(addr, "GET", "/metrics", &[auth_hdr], None).await;
        assert_eq!(m1.status, 200);
        assert!(
            m1.body.contains(&format!(
                "ferraid_pool_dirty_regions{{pool=\"tickpool\",guid=\"{g}\"}} 11"
            )),
            "expected live dirty_regions in /metrics:\n{}",
            m1.body
        );
        assert!(m1.body.contains(&format!(
            "ferraid_disk_errors_total{{pool=\"tickpool\",guid=\"{g}\",disk=\"d0\",role=\"data\",kind=\"read\"}} 4"
        )));
        assert!(m1.body.contains(&format!(
            "ferraid_disk_errors_total{{pool=\"tickpool\",guid=\"{g}\",disk=\"d0\",role=\"data\",kind=\"write\"}} 2"
        )));
        assert!(m1.body.contains(&format!(
            "ferraid_disk_errors_total{{pool=\"tickpool\",guid=\"{g}\",disk=\"p0\",role=\"parity\",kind=\"intent\"}} 5"
        )));
        assert!(m1.body.contains(&format!(
            "ferraid_job_progress_ratio{{pool=\"tickpool\",guid=\"{g}\",op=\"scrub\"}} 0.800000"
        )));
        assert!(m1.body.contains(&format!(
            "ferraid_job_rate_bytes_per_second{{pool=\"tickpool\",guid=\"{g}\",op=\"scrub\"}} 16777216"
        )));

        // 2. Send a newer tick with empty ops -> job metrics MUST clear immediately in /metrics.
        worker.send_frame(StreamFrame::MetricsTick(MetricsTick {
            uptime_ms: 91_000,
            config_seqno: 7,
            dirty_regions: 0,
            array_totals: ArrayLiveTotals::default(),
            disks: Vec::new(),
            vdevs: Vec::new(),
            ops: Vec::new(),
        }));
        let _tick2 = sse.next_envelope().await;

        let m2 = http_req(addr, "GET", "/metrics", &[auth_hdr], None).await;
        assert_eq!(m2.status, 200);
        assert!(m2.body.contains(&format!(
            "ferraid_pool_dirty_regions{{pool=\"tickpool\",guid=\"{g}\"}} 0"
        )));
        assert!(
            !m2.body.contains(&format!(
                "ferraid_job_progress_ratio{{pool=\"tickpool\",guid=\"{g}\""
            )),
            "finished job should clear immediately from /metrics:\n{}",
            m2.body
        );

        // 3. End-to-end WebSocket CSWSH enforcement on `/api/v1/ws`:
        // Unauthenticated WS upgrade -> 401; cross-origin WS upgrade with Bearer -> 403.
        let ws_unauth = http_req(
            addr,
            "GET",
            "/api/v1/ws",
            &[
                ("Upgrade", "websocket"),
                ("Connection", "Upgrade"),
                ("Sec-WebSocket-Key", "dGhlIHNhbXBsZSBub25jZQ=="),
                ("Sec-WebSocket-Version", "13"),
            ],
            None,
        )
        .await;
        assert_eq!(ws_unauth.status, 401);

        let ws_cswsh = http_req(
            addr,
            "GET",
            "/api/v1/ws",
            &[
                auth_hdr,
                ("Upgrade", "websocket"),
                ("Connection", "Upgrade"),
                ("Sec-WebSocket-Key", "dGhlIHNhbXBsZSBub25jZQ=="),
                ("Sec-WebSocket-Version", "13"),
                ("Origin", "https://evil.example"),
            ],
            None,
        )
        .await;
        assert_eq!(ws_cswsh.status, 403);
        assert!(ws_cswsh.body.contains("csrf_rejected"));

        drop(sse);
        srv.shutdown().await.unwrap();
        worker.stop().await;
    }
}
