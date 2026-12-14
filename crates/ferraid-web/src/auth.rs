//! Network authentication, loopback guard, and CSRF middleware for
//! `ferraid-web` (Design 02 §6.2).
//!
//! Security discipline:
//! - Production defaults to `127.0.0.1:8443` and refuses to start without an
//!   explicit authentication mechanism (`--token`, `--token-file`,
//!   `FERRAID_WEB_TOKEN`, or `--trust-proxy-header`).
//! - `--dev-no-auth` and `--trust-proxy-header` are strictly restricted to
//!   loopback listen addresses (`127.0.0.1` / `::1`); pairing either with ANY
//!   non-loopback IP (such as `0.0.0.0` or `::`) is a hard startup error. When
//!   `ConnectInfo<SocketAddr>` is attached to the request, proxy headers
//!   (`--trust-proxy-header` and `X-Forwarded-Host`) are honored ONLY when the
//!   direct peer address is loopback.
//! - Mutating requests (`POST`, `PUT`, `PATCH`, `DELETE`) enforce CSRF
//!   protection: bearer-token auth is accepted (unless a cross-origin `Origin`
//!   header is present), while reverse-proxy / dev-no-auth sessions require
//!   either a non-empty `X-Requested-With` header or a same-origin `Origin`
//!   header matching `Host` (or a single unambiguous `X-Forwarded-Host` for
//!   trusted proxy auth).
//! - WebSocket upgrades enforce CSWSH protection: any `Origin` header must
//!   match `Host` (or trusted `X-Forwarded-Host`), and non-Bearer upgrades
//!   (trusted-proxy or dev-no-auth) strictly require a same-origin `Origin`
//!   header.

use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{Context, Result, bail};
use axum::Json;
use axum::extract::connect_info::ConnectInfo;
use axum::extract::{Request, State};
use axum::http::header::{
    AUTHORIZATION, HOST, HeaderName, HeaderValue, ORIGIN, SEC_WEBSOCKET_KEY, UPGRADE,
    WWW_AUTHENTICATE,
};
use axum::http::{HeaderMap, Method, StatusCode};
use axum::middleware::Next;
use axum::response::{IntoResponse, Response};
use clap::Parser;
use serde::Serialize;

/// Default bind address (loopback-only by default, Design 02 §6.2).
pub const DEFAULT_LISTEN: &str = "127.0.0.1:8443";
/// Default runtime directory holding `pools/<guid>/{pool.sock,meta.json}` and optional `admin.sock`.
pub const DEFAULT_RUN_DIR: &str = "/run/ferraid";
/// Default persistent state directory holding `pools/<guid>/config.json`.
pub const DEFAULT_VAR_DIR: &str = "/var/lib/ferraid";

/// Environment variable overriding `--run-dir`.
pub const FERRAID_RUN_DIR_ENV: &str = "FERRAID_RUN_DIR";
/// Environment variable overriding `--var-dir`.
pub const FERRAID_VAR_DIR_ENV: &str = "FERRAID_VAR_DIR";
/// Environment variable providing the bearer token.
pub const FERRAID_WEB_TOKEN_ENV: &str = "FERRAID_WEB_TOKEN";

static X_REQUESTED_WITH: HeaderName = HeaderName::from_static("x-requested-with");
static X_FORWARDED_HOST: HeaderName = HeaderName::from_static("x-forwarded-host");

/// Command-line configuration for the unprivileged `ferraid-web` bridge.
#[derive(Debug, Clone, Parser)]
#[command(
    name = "ferraid-web",
    version,
    about = "Unprivileged HTTP/SSE/WebSocket & Prometheus metrics bridge for ferraid"
)]
pub struct WebCli {
    /// Listen socket address (default: 127.0.0.1:8443).
    #[arg(long, default_value = DEFAULT_LISTEN)]
    pub listen: SocketAddr,

    /// Runtime directory containing `pools/<guid>/pool.sock` and optional `admin.sock`.
    #[arg(long, env = FERRAID_RUN_DIR_ENV, default_value = DEFAULT_RUN_DIR)]
    pub run_dir: PathBuf,

    /// Persistent host metadata directory containing `pools/<guid>/config.json`.
    #[arg(long, env = FERRAID_VAR_DIR_ENV, default_value = DEFAULT_VAR_DIR)]
    pub var_dir: PathBuf,

    /// Static bearer token required on `/api/v1/*` and `/metrics`.
    #[arg(long, env = FERRAID_WEB_TOKEN_ENV)]
    pub token: Option<String>,

    /// Path to a file containing the bearer token (trimmed).
    #[arg(long)]
    pub token_file: Option<PathBuf>,

    /// Optional trusted reverse-proxy OIDC identity header (e.g. `X-Forwarded-User`).
    #[arg(long)]
    pub trust_proxy_header: Option<String>,

    /// Disable HTTP authentication for local development (STRICTLY loopback-only).
    #[arg(long, default_value_t = false)]
    pub dev_no_auth: bool,
}

/// Validated runtime authentication policy enforced by [`auth_middleware`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AuthConfig {
    /// Loopback-only local development mode with auth disabled (CSRF on POST still active).
    DevNoAuth,
    /// Production mode enforcing bearer token and/or trusted reverse-proxy identity header.
    Enforced {
        bearer_token: Option<String>,
        trust_proxy_header: Option<HeaderName>,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AuthKind {
    DevNoAuth,
    Bearer,
    TrustedProxy,
}

#[derive(Debug, Serialize)]
struct AuthErrorBody {
    error: &'static str,
    message: String,
}

impl AuthConfig {
    /// Validate CLI arguments and build an [`AuthConfig`], refusing unsafe
    /// configurations at startup.
    pub fn from_cli(cli: &WebCli) -> Result<Self> {
        Self::resolve(
            cli.listen,
            cli.token.as_deref(),
            cli.token_file.as_deref(),
            cli.trust_proxy_header.as_deref(),
            cli.dev_no_auth,
        )
    }

    /// Pure/testable constructor enforcing the loopback guard and auth
    /// requirements without touching process environment variables.
    pub fn resolve(
        listen: SocketAddr,
        token: Option<&str>,
        token_file: Option<&Path>,
        trust_proxy_header: Option<&str>,
        dev_no_auth: bool,
    ) -> Result<Self> {
        if dev_no_auth {
            if !listen.ip().is_loopback() {
                bail!(
                    "refusing to start with --dev-no-auth on non-loopback address {listen}: \
                     --dev-no-auth is permitted strictly on loopback addresses (127.0.0.1 / [::1])"
                );
            }
            return Ok(Self::DevNoAuth);
        }

        let bearer_token = resolve_token(token, token_file)?;
        let trust_header = resolve_proxy_header(trust_proxy_header)?;

        if trust_header.is_some() && !listen.ip().is_loopback() {
            bail!(
                "refusing to start with --trust-proxy-header on non-loopback address {listen}: \
                 --trust-proxy-header is permitted strictly on loopback addresses (127.0.0.1 / [::1]) \
                 behind a local reverse proxy"
            );
        }

        if bearer_token.is_none() && trust_header.is_none() {
            bail!(
                "refusing to start without authentication: configure --token, --token-file, \
                 {FERRAID_WEB_TOKEN_ENV}, or --trust-proxy-header (or pass --dev-no-auth on a \
                 loopback --listen address)"
            );
        }

        Ok(Self::Enforced {
            bearer_token,
            trust_proxy_header: trust_header,
        })
    }

    /// Returns `true` when running in `--dev-no-auth` mode.
    pub fn is_dev_no_auth(&self) -> bool {
        matches!(self, Self::DevNoAuth)
    }
}

fn resolve_token(token: Option<&str>, token_file: Option<&Path>) -> Result<Option<String>> {
    if let Some(raw) = token {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            bail!("configured bearer token must not be empty");
        }
        return Ok(Some(trimmed.to_string()));
    }
    if let Some(path) = token_file {
        let content = std::fs::read_to_string(path)
            .with_context(|| format!("read token file {}", path.display()))?;
        let trimmed = content.trim();
        if trimmed.is_empty() {
            bail!("token file {} is empty", path.display());
        }
        return Ok(Some(trimmed.to_string()));
    }
    Ok(None)
}

fn resolve_proxy_header(raw: Option<&str>) -> Result<Option<HeaderName>> {
    let Some(s) = raw else {
        return Ok(None);
    };
    let trimmed = s.trim();
    if trimmed.is_empty() {
        bail!("--trust-proxy-header must not be empty");
    }
    let name = HeaderName::from_bytes(trimmed.as_bytes()).with_context(|| {
        format!("invalid HTTP header name for --trust-proxy-header: {trimmed:?}")
    })?;
    let lower = name.as_str();
    if matches!(
        lower,
        "authorization"
            | "cookie"
            | "host"
            | "origin"
            | "referer"
            | "user-agent"
            | "accept"
            | "content-type"
            | "connection"
            | "upgrade"
            | "sec-websocket-key"
            | "sec-websocket-version"
            | "x-requested-with"
            | "x-forwarded-host"
    ) {
        bail!("--trust-proxy-header cannot use standard header '{lower}'");
    }
    Ok(Some(name))
}

/// FIPS 180-4 SHA-256 (branchless ARX compression, no lookup tables).
fn sha256(data: &[u8]) -> [u8; 32] {
    const H0: [u32; 8] = [
        0x6a09_e667,
        0xbb67_ae85,
        0x3c6e_f372,
        0xa54f_f53a,
        0x510e_527f,
        0x9b05_688c,
        0x1f83_d9ab,
        0x5be0_cd19,
    ];
    const K: [u32; 64] = [
        0x428a_2f98,
        0x7137_4491,
        0xb5c0_fbcf,
        0xe9b5_dba5,
        0x3956_c25b,
        0x59f1_11f1,
        0x923f_82a4,
        0xab1c_5ed5,
        0xd807_aa98,
        0x1283_5b01,
        0x2431_85be,
        0x550c_7dc3,
        0x72be_5d74,
        0x80de_b1fe,
        0x9bdc_06a7,
        0xc19b_f174,
        0xe49b_69c1,
        0xefbe_4786,
        0x0fc1_9dc6,
        0x240c_a1cc,
        0x2de9_2c6f,
        0x4a74_84aa,
        0x5cb0_a9dc,
        0x76f9_88da,
        0x983e_5152,
        0xa831_c66d,
        0xb003_27c8,
        0xbf59_7fc7,
        0xc6e0_0bf3,
        0xd5a7_9147,
        0x06ca_6351,
        0x1429_2967,
        0x27b7_0a85,
        0x2e1b_2138,
        0x4d2c_6dfc,
        0x5338_0d13,
        0x650a_7354,
        0x766a_0abb,
        0x81c2_c92e,
        0x9272_2c85,
        0xa2bf_e8a1,
        0xa81a_664b,
        0xc24b_8b70,
        0xc76c_51a3,
        0xd192_e819,
        0xd699_0624,
        0xf40e_3585,
        0x106a_a070,
        0x19a4_c116,
        0x1e37_6c08,
        0x2748_774c,
        0x34b0_bcb5,
        0x391c_0cb3,
        0x4ed8_aa4a,
        0x5b9c_ca4f,
        0x682e_6ff3,
        0x748f_82ee,
        0x78a5_636f,
        0x84c8_7814,
        0x8cc7_0208,
        0x90be_fffa,
        0xa450_6ceb,
        0xbef9_a3f7,
        0xc671_78f2,
    ];

    fn compress(state: &mut [u32; 8], block: &[u8; 64]) {
        let mut w = [0u32; 64];
        for (i, &chunk) in block.as_chunks::<4>().0.iter().enumerate() {
            w[i] = u32::from_be_bytes(chunk);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }

        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = *state;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = h
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);

            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }

        state[0] = state[0].wrapping_add(a);
        state[1] = state[1].wrapping_add(b);
        state[2] = state[2].wrapping_add(c);
        state[3] = state[3].wrapping_add(d);
        state[4] = state[4].wrapping_add(e);
        state[5] = state[5].wrapping_add(f);
        state[6] = state[6].wrapping_add(g);
        state[7] = state[7].wrapping_add(h);
    }

    let mut state = H0;
    let (blocks, rem) = data.as_chunks::<64>();
    for block in blocks {
        compress(&mut state, block);
    }

    let mut block = [0u8; 64];
    block[..rem.len()].copy_from_slice(rem);
    block[rem.len()] = 0x80;
    if rem.len() >= 56 {
        compress(&mut state, &block);
        block = [0u8; 64];
    }
    let bit_len = (data.len() as u64).wrapping_mul(8);
    block[56..64].copy_from_slice(&bit_len.to_be_bytes());
    compress(&mut state, &block);

    let mut out = [0u8; 32];
    for (i, word) in state.iter().enumerate() {
        out[i * 4..(i + 1) * 4].copy_from_slice(&word.to_be_bytes());
    }
    out
}

/// Constant-time byte slice equality without secret-length early returns.
///
/// Both inputs are independently compressed with SHA-256 and compared across
/// all 32 digest bytes together with a branchless length XOR, so runtime
/// depends only on `a.len()` plus a constant for fixed `b` and never leaks
/// `b.len()` or prefix-match length.
fn ct_eq(a: &[u8], b: &[u8]) -> bool {
    let ha = sha256(a);
    let hb = sha256(b);
    let mut diff: usize = std::hint::black_box(a.len() ^ b.len());
    for i in 0..32 {
        diff |= usize::from(std::hint::black_box(ha[i]) ^ std::hint::black_box(hb[i]));
    }
    std::hint::black_box(diff) == 0
}

/// Extract a single non-empty, control-character-free header value.
/// Returns `None` if the header is missing, duplicated, invalid UTF-8, or blank.
fn extract_single_non_empty<'a>(headers: &'a HeaderMap, name: &HeaderName) -> Option<&'a str> {
    let mut iter = headers.get_all(name).iter();
    let first = iter.next()?;
    if iter.next().is_some() {
        return None;
    }
    let val = first.to_str().ok()?.trim();
    if val.is_empty() || val.bytes().any(|b| b.is_ascii_control()) {
        return None;
    }
    Some(val)
}

/// Extract the `<token>` portion from a single `Authorization: Bearer <token>` header.
fn extract_bearer(headers: &HeaderMap) -> Option<&str> {
    let raw = extract_single_non_empty(headers, &AUTHORIZATION)?;
    let (scheme, token) = raw.split_once(' ')?;
    if !scheme.eq_ignore_ascii_case("bearer") {
        return None;
    }
    let token = token.trim();
    if token.is_empty() { None } else { Some(token) }
}

/// Check whether an `Origin` header (`http(s)://host[:port]`) matches the
/// request's `Host` (or `X-Forwarded-Host`) authority.
pub fn origin_matches_host(origin: &str, host: &str) -> bool {
    let origin = origin.trim();
    let host = host.trim();
    if origin.is_empty() || host.is_empty() {
        return false;
    }
    let Some((scheme, rest)) = origin.split_once("://") else {
        return false;
    };
    let default_port = if scheme.eq_ignore_ascii_case("http") {
        "80"
    } else if scheme.eq_ignore_ascii_case("https") {
        "443"
    } else {
        return false;
    };

    // Origin must be `scheme://authority` (no path, query, fragment, userinfo, or control/whitespace).
    if rest.is_empty()
        || rest.contains(['/', '@', '?', '#', '\\'])
        || rest
            .bytes()
            .any(|b| b.is_ascii_whitespace() || b.is_ascii_control())
    {
        return false;
    }
    if host.contains(['/', '@', '?', '#', '\\'])
        || host
            .bytes()
            .any(|b| b.is_ascii_whitespace() || b.is_ascii_control())
    {
        return false;
    }

    let norm_origin = strip_default_port(rest, default_port);
    let norm_host = strip_default_port(host, default_port);
    if norm_origin.is_empty() || norm_host.is_empty() {
        return false;
    }
    norm_origin.eq_ignore_ascii_case(norm_host)
}

fn strip_default_port<'a>(authority: &'a str, default_port: &str) -> &'a str {
    // Handle bracketed IPv6 literals `[::1]:8443` vs hostnames `127.0.0.1:8443`.
    let colon_pos = if let Some(bracket_end) = authority.rfind(']') {
        authority[bracket_end + 1..]
            .strip_prefix(':')
            .map(|_| bracket_end + 1)
    } else {
        authority.rfind(':')
    };

    if let Some(idx) = colon_pos {
        let port = &authority[idx + 1..];
        if port == default_port {
            return &authority[..idx];
        }
    }
    authority
}

fn request_host(headers: &HeaderMap, trust_forwarded: bool) -> Option<&str> {
    if trust_forwarded {
        let mut xfh_iter = headers.get_all(&X_FORWARDED_HOST).iter();
        if let Some(first) = xfh_iter.next() {
            // Fail closed on duplicate or comma-chained X-Forwarded-Host headers
            // so a client cannot smuggle a leftmost spoofed host before a proxy appends.
            if xfh_iter.next().is_some() {
                return None;
            }
            let val = first.to_str().ok()?.trim();
            if val.is_empty() || val.contains(',') || val.bytes().any(|b| b.is_ascii_control()) {
                return None;
            }
            return Some(val);
        }
    }
    extract_single_non_empty(headers, &HOST)
}

fn peer_is_trusted_proxy(req: &Request) -> bool {
    // When `ConnectInfo<SocketAddr>` is attached to the request, verify that
    // the direct TCP peer is strictly loopback. When absent (e.g. plain
    // `axum::serve`), `AuthConfig::resolve` enforces that `--trust-proxy-header`
    // can only bind loopback listeners (`127.0.0.1` / `[::1]`).
    match req.extensions().get::<ConnectInfo<SocketAddr>>() {
        Some(ConnectInfo(peer)) => peer.ip().is_loopback(),
        None => true,
    }
}

fn is_websocket_upgrade(req: &Request) -> bool {
    let headers = req.headers();
    let has_ws_upgrade_token = headers.get_all(UPGRADE).iter().any(|v| {
        v.to_str().ok().is_some_and(|s| {
            s.split(',')
                .any(|tok| tok.trim().eq_ignore_ascii_case("websocket"))
        })
    });
    has_ws_upgrade_token
        || headers.contains_key(SEC_WEBSOCKET_KEY)
        || req.uri().path() == "/api/v1/ws"
}

fn unauthorized_response(msg: impl Into<String>) -> Response {
    let body = AuthErrorBody {
        error: "unauthorized",
        message: msg.into(),
    };
    let mut resp = (StatusCode::UNAUTHORIZED, Json(body)).into_response();
    resp.headers_mut().insert(
        WWW_AUTHENTICATE,
        HeaderValue::from_static("Bearer realm=\"ferraid\""),
    );
    resp
}

fn forbidden_response(error: &'static str, msg: impl Into<String>) -> Response {
    let body = AuthErrorBody {
        error,
        message: msg.into(),
    };
    (StatusCode::FORBIDDEN, Json(body)).into_response()
}

/// Axum middleware enforcing bearer / trusted-proxy authentication and CSRF
/// protection on mutating (`POST`/`PUT`/`PATCH`/`DELETE`) routes and WebSocket
/// upgrades.
pub async fn auth_middleware(
    State(auth): State<Arc<AuthConfig>>,
    req: Request,
    next: Next,
) -> Response {
    let peer_trusted = peer_is_trusted_proxy(&req);
    let is_ws_upgrade = is_websocket_upgrade(&req);
    let headers = req.headers();
    let method = req.method().clone();

    let auth_kind = match auth.as_ref() {
        AuthConfig::DevNoAuth => AuthKind::DevNoAuth,
        AuthConfig::Enforced {
            bearer_token,
            trust_proxy_header,
        } => {
            let bearer_ok = bearer_token.as_deref().is_some_and(|expected| {
                !expected.is_empty()
                    && extract_bearer(headers)
                        .is_some_and(|got| ct_eq(got.as_bytes(), expected.as_bytes()))
            });

            if bearer_ok {
                AuthKind::Bearer
            } else if peer_trusted
                && let Some(hdr_name) = trust_proxy_header
                && extract_single_non_empty(headers, hdr_name).is_some()
            {
                AuthKind::TrustedProxy
            } else {
                return unauthorized_response(
                    "missing or invalid credentials (provide Authorization: Bearer <token>)",
                );
            }
        }
    };

    let trust_forwarded = auth_kind == AuthKind::TrustedProxy && peer_trusted;
    let is_mutating = matches!(
        method,
        Method::POST | Method::PUT | Method::PATCH | Method::DELETE
    );

    // Always validate `Origin` against `Host` (or trusted `X-Forwarded-Host`)
    // whenever `Origin` is present on mutating requests or WebSocket upgrades
    // (blocks cross-site POST & CSWSH). Reject duplicate `Origin` headers.
    let mut has_valid_origin = false;
    if is_mutating || is_ws_upgrade {
        let mut origin_iter = headers.get_all(ORIGIN).iter();
        if let Some(origin_val) = origin_iter.next() {
            if origin_iter.next().is_some() {
                return forbidden_response(
                    "csrf_rejected",
                    "multiple Origin headers are not permitted",
                );
            }
            let Ok(origin_str) = origin_val.to_str() else {
                return forbidden_response("csrf_rejected", "invalid Origin header");
            };
            let Some(host_str) = request_host(headers, trust_forwarded) else {
                return forbidden_response(
                    "csrf_rejected",
                    "missing or invalid Host header for Origin check",
                );
            };
            if !origin_matches_host(origin_str, host_str) {
                return forbidden_response(
                    "csrf_rejected",
                    format!(
                        "cross-origin request blocked: Origin '{origin_str}' does not match Host '{host_str}'"
                    ),
                );
            }
            has_valid_origin = true;
        }
    }

    // WebSocket upgrades without Bearer auth (trusted-proxy cookies or
    // loopback --dev-no-auth) MUST carry a validated same-origin `Origin`
    // header to prevent CSWSH.
    if is_ws_upgrade && auth_kind != AuthKind::Bearer && !has_valid_origin {
        return forbidden_response(
            "csrf_rejected",
            "WebSocket upgrades without Bearer auth require a same-origin Origin header",
        );
    }

    // For mutating routes without Bearer auth (trusted proxy cookies or
    // loopback --dev-no-auth), require either X-Requested-With or same-origin Origin.
    if is_mutating && auth_kind != AuthKind::Bearer {
        let has_x_requested_with = extract_single_non_empty(headers, &X_REQUESTED_WITH).is_some();

        if !has_x_requested_with && !has_valid_origin {
            return forbidden_response(
                "csrf_rejected",
                "POST requests without Bearer auth require X-Requested-With or same-origin Origin header",
            );
        }
    }

    next.run(req).await
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::{IpAddr, Ipv4Addr, Ipv6Addr};

    #[test]
    fn dev_no_auth_rejects_non_loopback_and_accepts_loopback() {
        let any_v4 = SocketAddr::new(IpAddr::V4(Ipv4Addr::UNSPECIFIED), 8443);
        let err = AuthConfig::resolve(any_v4, None, None, None, true).unwrap_err();
        assert!(err.to_string().contains("non-loopback"), "{err}");

        let lan_v4 = SocketAddr::new(IpAddr::V4(Ipv4Addr::new(192, 168, 1, 10)), 8443);
        assert!(AuthConfig::resolve(lan_v4, None, None, None, true).is_err());

        let any_v6 = SocketAddr::new(IpAddr::V6(Ipv6Addr::UNSPECIFIED), 8443);
        assert!(AuthConfig::resolve(any_v6, None, None, None, true).is_err());

        let lo_v4 = SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0);
        let cfg = AuthConfig::resolve(lo_v4, None, None, None, true).unwrap();
        assert!(cfg.is_dev_no_auth());

        let lo_v6 = SocketAddr::new(IpAddr::V6(Ipv6Addr::LOCALHOST), 8443);
        let cfg6 = AuthConfig::resolve(lo_v6, None, None, None, true).unwrap();
        assert!(cfg6.is_dev_no_auth());
    }

    #[test]
    fn production_requires_token_or_proxy_header() {
        let lo = SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 8443);
        assert!(AuthConfig::resolve(lo, None, None, None, false).is_err());
        assert!(AuthConfig::resolve(lo, Some("   "), None, None, false).is_err());

        let cfg = AuthConfig::resolve(lo, Some("s3cr3t"), None, None, false).unwrap();
        assert_eq!(
            cfg,
            AuthConfig::Enforced {
                bearer_token: Some("s3cr3t".into()),
                trust_proxy_header: None,
            }
        );

        let tf = tempfile::NamedTempFile::new().unwrap();
        std::fs::write(tf.path(), "  file-secret\n").unwrap();
        let cfg_file = AuthConfig::resolve(lo, None, Some(tf.path()), None, false).unwrap();
        assert_eq!(
            cfg_file,
            AuthConfig::Enforced {
                bearer_token: Some("file-secret".into()),
                trust_proxy_header: None,
            }
        );

        let cfg_proxy =
            AuthConfig::resolve(lo, None, None, Some("X-Forwarded-User"), false).unwrap();
        assert_eq!(
            cfg_proxy,
            AuthConfig::Enforced {
                bearer_token: None,
                trust_proxy_header: Some(HeaderName::from_static("x-forwarded-user")),
            }
        );

        assert!(AuthConfig::resolve(lo, None, None, Some("Authorization"), false).is_err());
        assert!(AuthConfig::resolve(lo, None, None, Some("X-Forwarded-Host"), false).is_err());
        assert!(AuthConfig::resolve(lo, None, None, Some("X-Requested-With"), false).is_err());
        assert!(AuthConfig::resolve(lo, None, None, Some("Upgrade"), false).is_err());
    }

    #[test]
    fn trust_proxy_header_rejects_non_loopback_listeners() {
        let any_v4 = SocketAddr::new(IpAddr::V4(Ipv4Addr::UNSPECIFIED), 8443);
        let lan_v4 = SocketAddr::new(IpAddr::V4(Ipv4Addr::new(192, 168, 1, 10)), 8443);
        let any_v6 = SocketAddr::new(IpAddr::V6(Ipv6Addr::UNSPECIFIED), 8443);
        let lo_v4 = SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 8443);
        let lo_v6 = SocketAddr::new(IpAddr::V6(Ipv6Addr::LOCALHOST), 8443);

        for non_lo in [any_v4, lan_v4, any_v6] {
            let err = AuthConfig::resolve(non_lo, None, None, Some("X-Forwarded-User"), false)
                .unwrap_err();
            assert!(err.to_string().contains("non-loopback"), "{err}");

            // Even when combined with a bearer token, a non-loopback listener MUST
            // refuse `--trust-proxy-header` so remote peers cannot forge the header.
            assert!(
                AuthConfig::resolve(
                    non_lo,
                    Some("s3cr3t"),
                    None,
                    Some("X-Forwarded-User"),
                    false
                )
                .is_err()
            );
        }

        assert!(AuthConfig::resolve(lo_v4, None, None, Some("X-Forwarded-User"), false).is_ok());
        assert!(AuthConfig::resolve(lo_v6, None, None, Some("X-Forwarded-User"), false).is_ok());
    }

    #[test]
    fn sha256_matches_nist_vectors_and_ct_eq_handles_lengths_and_empty() {
        fn to_hex(bytes: [u8; 32]) -> String {
            bytes.iter().map(|b| format!("{b:02x}")).collect()
        }

        // NIST FIPS 180-4 vectors (empty, short, and 56-byte/multi-block padding boundaries).
        assert_eq!(
            to_hex(sha256(b"")),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            to_hex(sha256(b"abc")),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert_eq!(
            to_hex(sha256(
                b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"
            )),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );

        assert!(ct_eq(b"", b""));
        assert!(!ct_eq(b"", b"secret"));
        assert!(!ct_eq(b"secret", b""));
        assert!(ct_eq(b"secret-token-123", b"secret-token-123"));
        assert!(!ct_eq(b"secret-token-123", b"secret-token-124"));
        assert!(!ct_eq(b"secret-token-12", b"secret-token-123"));
        assert!(!ct_eq(b"secret-token-1234", b"secret-token-123"));
        let long_a = vec![b'a'; 192];
        let mut long_b = long_a.clone();
        assert!(ct_eq(&long_a, &long_b));
        long_b[191] = b'b';
        assert!(!ct_eq(&long_a, &long_b));
    }

    #[tokio::test]
    async fn middleware_blocks_proxy_spoofing_empty_token_and_cswsh() {
        use axum::Router;
        use axum::middleware;
        use axum::routing::{get, post};
        use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
        use tokio::net::{TcpListener, TcpStream};

        async fn spawn_test_app(
            auth: AuthConfig,
            injected_peer: Option<SocketAddr>,
        ) -> (SocketAddr, tokio::task::JoinHandle<()>) {
            let mut app = Router::new()
                .route("/api/v1/pools", get(|| async { StatusCode::OK }))
                .route("/api/v1/plan", post(|| async { StatusCode::OK }))
                .route("/api/v1/ws", get(|| async { StatusCode::OK }))
                .layer(middleware::from_fn_with_state(
                    Arc::new(auth),
                    auth_middleware,
                ));
            if let Some(peer) = injected_peer {
                app = app.layer(middleware::from_fn(
                    move |mut req: Request, next: Next| async move {
                        req.extensions_mut().insert(ConnectInfo(peer));
                        next.run(req).await
                    },
                ));
            }
            let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
            let addr = listener.local_addr().unwrap();
            let handle = tokio::spawn(async move {
                let _ = axum::serve(listener, app).await;
            });
            (addr, handle)
        }

        async fn send_raw(addr: SocketAddr, raw: &str) -> (u16, String) {
            let mut s = TcpStream::connect(addr).await.unwrap();
            s.write_all(raw.as_bytes()).await.unwrap();
            s.flush().await.unwrap();
            let mut br = BufReader::new(s);
            let mut status_line = String::new();
            br.read_line(&mut status_line).await.unwrap();
            let status: u16 = status_line
                .split_whitespace()
                .nth(1)
                .unwrap()
                .parse()
                .unwrap();
            (status, status_line)
        }

        // 1. Manually constructed empty expected bearer token MUST never authenticate.
        let (addr_empty, h_empty) = spawn_test_app(
            AuthConfig::Enforced {
                bearer_token: Some(String::new()),
                trust_proxy_header: None,
            },
            None,
        )
        .await;
        let (st, _) = send_raw(
            addr_empty,
            &format!("GET /api/v1/pools HTTP/1.1\r\nHost: {addr_empty}\r\nAuthorization: Bearer \r\nConnection: close\r\n\r\n"),
        )
        .await;
        assert_eq!(st, 401);
        h_empty.abort();

        // 2. Non-loopback peer MUST NOT be able to use trust_proxy_header or X-Forwarded-Host.
        let non_lo_peer = SocketAddr::new(IpAddr::V4(Ipv4Addr::new(192, 168, 1, 50)), 44444);
        let (addr_remote, h_remote) = spawn_test_app(
            AuthConfig::Enforced {
                bearer_token: Some("tok".into()),
                trust_proxy_header: Some(HeaderName::from_static("x-auth-request-user")),
            },
            Some(non_lo_peer),
        )
        .await;
        let (st, _) = send_raw(
            addr_remote,
            &format!(
                "GET /api/v1/pools HTTP/1.1\r\nHost: {addr_remote}\r\nX-Auth-Request-User: admin\r\nConnection: close\r\n\r\n"
            ),
        )
        .await;
        assert_eq!(
            st, 401,
            "non-loopback peer must not satisfy proxy header auth"
        );

        // Even with Bearer auth, spoofed X-Forwarded-Host must be ignored on POST & WS.
        let (st, _) = send_raw(
            addr_remote,
            &format!(
                "POST /api/v1/plan HTTP/1.1\r\nHost: {addr_remote}\r\nAuthorization: Bearer tok\r\nX-Forwarded-Host: evil.example\r\nOrigin: https://evil.example\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
            ),
        )
        .await;
        assert_eq!(st, 403, "Bearer mode must ignore spoofed X-Forwarded-Host");
        h_remote.abort();

        // 3. Loopback trusted proxy accepts single X-Forwarded-Host, rejects smuggled/multi headers & CSWSH.
        let lo_peer = SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 55555);
        let (addr_proxy, h_proxy) = spawn_test_app(
            AuthConfig::Enforced {
                bearer_token: None,
                trust_proxy_header: Some(HeaderName::from_static("x-auth-request-user")),
            },
            Some(lo_peer),
        )
        .await;

        // Valid single X-Forwarded-Host matching Origin on POST and WS.
        let (st, _) = send_raw(
            addr_proxy,
            &format!(
                "POST /api/v1/plan HTTP/1.1\r\nHost: {addr_proxy}\r\nX-Auth-Request-User: alice\r\nX-Forwarded-Host: nas.local\r\nOrigin: https://nas.local\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
            ),
        )
        .await;
        assert_eq!(st, 200);

        // Comma-chained X-Forwarded-Host smuggling MUST fail closed with 403.
        let (st, _) = send_raw(
            addr_proxy,
            &format!(
                "POST /api/v1/plan HTTP/1.1\r\nHost: {addr_proxy}\r\nX-Auth-Request-User: alice\r\nX-Forwarded-Host: evil.example, nas.local\r\nOrigin: https://evil.example\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
            ),
        )
        .await;
        assert_eq!(st, 403);

        // Duplicate X-Forwarded-Host headers MUST fail closed with 403.
        let (st, _) = send_raw(
            addr_proxy,
            &format!(
                "POST /api/v1/plan HTTP/1.1\r\nHost: {addr_proxy}\r\nX-Auth-Request-User: alice\r\nX-Forwarded-Host: evil.example\r\nX-Forwarded-Host: nas.local\r\nOrigin: https://evil.example\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
            ),
        )
        .await;
        assert_eq!(st, 403);

        // Duplicate proxy identity header MUST fail with 401.
        let (st, _) = send_raw(
            addr_proxy,
            &format!(
                "GET /api/v1/pools HTTP/1.1\r\nHost: {addr_proxy}\r\nX-Auth-Request-User: alice\r\nX-Auth-Request-User: bob\r\nConnection: close\r\n\r\n"
            ),
        )
        .await;
        assert_eq!(st, 401);

        // CSWSH: WS upgrade without Origin in TrustedProxy mode MUST be blocked with 403.
        let (st, _) = send_raw(
            addr_proxy,
            &format!(
                "GET /api/v1/ws HTTP/1.1\r\nHost: {addr_proxy}\r\nX-Auth-Request-User: alice\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\nSec-WebSocket-Version: 13\r\n\r\n"
            ),
        )
        .await;
        assert_eq!(st, 403, "TrustedProxy WS without Origin must be blocked");

        // CSWSH: comma-separated Upgrade token with cross-origin Origin MUST be blocked.
        let (st, _) = send_raw(
            addr_proxy,
            &format!(
                "GET /api/v1/ws HTTP/1.1\r\nHost: {addr_proxy}\r\nX-Auth-Request-User: alice\r\nUpgrade: h2c, websocket\r\nConnection: Upgrade\r\nOrigin: https://evil.example\r\n\r\n"
            ),
        )
        .await;
        assert_eq!(st, 403);

        // CSWSH: duplicate Origin headers (first valid, second evil) MUST be blocked.
        let (st, _) = send_raw(
            addr_proxy,
            &format!(
                "GET /api/v1/ws HTTP/1.1\r\nHost: {addr_proxy}\r\nX-Auth-Request-User: alice\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nOrigin: http://{addr_proxy}\r\nOrigin: https://evil.example\r\n\r\n"
            ),
        )
        .await;
        assert_eq!(st, 403);

        // Valid same-origin WS with trusted X-Forwarded-Host succeeds.
        let (st, _) = send_raw(
            addr_proxy,
            &format!(
                "GET /api/v1/ws HTTP/1.1\r\nHost: {addr_proxy}\r\nX-Auth-Request-User: alice\r\nX-Forwarded-Host: nas.local\r\nOrigin: https://nas.local\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n\r\n"
            ),
        )
        .await;
        assert_eq!(st, 200);
        h_proxy.abort();

        // 4. DevNoAuth mode: WS requires same-origin Origin and ignores X-Forwarded-Host.
        let (addr_dev, h_dev) = spawn_test_app(AuthConfig::DevNoAuth, None).await;
        let (st, _) = send_raw(
            addr_dev,
            &format!(
                "GET /api/v1/ws HTTP/1.1\r\nHost: {addr_dev}\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n\r\n"
            ),
        )
        .await;
        assert_eq!(st, 403, "DevNoAuth WS without Origin must be blocked");

        let (st, _) = send_raw(
            addr_dev,
            &format!(
                "GET /api/v1/ws HTTP/1.1\r\nHost: {addr_dev}\r\nX-Forwarded-Host: evil.example\r\nOrigin: https://evil.example\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n\r\n"
            ),
        )
        .await;
        assert_eq!(st, 403, "DevNoAuth must ignore spoofed X-Forwarded-Host");

        let (st, _) = send_raw(
            addr_dev,
            &format!(
                "GET /api/v1/ws HTTP/1.1\r\nHost: {addr_dev}\r\nOrigin: null\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n\r\n"
            ),
        )
        .await;
        assert_eq!(st, 403, "Origin: null must be blocked");

        let (st, _) = send_raw(
            addr_dev,
            &format!(
                "GET /api/v1/ws HTTP/1.1\r\nHost: {addr_dev}\r\nOrigin: http://{addr_dev}\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n\r\n"
            ),
        )
        .await;
        assert_eq!(st, 200);
        h_dev.abort();
    }

    #[test]
    fn origin_host_matching_handles_ports_ipv6_and_mismatches() {
        assert!(origin_matches_host(
            "https://127.0.0.1:8443",
            "127.0.0.1:8443"
        ));
        assert!(origin_matches_host("http://localhost:80", "localhost"));
        assert!(origin_matches_host("https://nas.local", "nas.local:443"));
        assert!(origin_matches_host("http://[::1]:8080", "[::1]:8080"));
        assert!(origin_matches_host("https://[::1]:443", "[::1]"));

        assert!(!origin_matches_host(
            "https://evil.example",
            "127.0.0.1:8443"
        ));
        assert!(!origin_matches_host(
            "http://127.0.0.1:8080",
            "127.0.0.1:8443"
        ));
        assert!(!origin_matches_host(
            "http://127.0.0.1:8443/path",
            "127.0.0.1:8443"
        ));
        assert!(!origin_matches_host("ftp://127.0.0.1", "127.0.0.1"));
        assert!(!origin_matches_host(
            "https://user@127.0.0.1:8443",
            "127.0.0.1:8443"
        ));
    }
}
