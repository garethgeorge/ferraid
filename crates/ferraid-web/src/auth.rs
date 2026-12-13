//! Network authentication, loopback guard, and CSRF middleware for
//! `ferraid-web` (Design 02 §6.2).
//!
//! Security discipline:
//! - Production defaults to `127.0.0.1:8443` and refuses to start without an
//!   explicit authentication mechanism (`--token`, `--token-file`,
//!   `FERRAID_WEB_TOKEN`, or `--trust-proxy-header`).
//! - `--dev-no-auth` is strictly restricted to loopback listen addresses
//!   (`127.0.0.1` / `::1`); pairing `--dev-no-auth` with ANY non-loopback IP
//!   (such as `0.0.0.0` or `::`) is a hard startup error.
//! - Mutating requests (`POST`, `PUT`, `PATCH`, `DELETE`) enforce CSRF
//!   protection: bearer-token auth is accepted (unless a cross-origin `Origin`
//!   header is present), while reverse-proxy / dev-no-auth sessions require
//!   either a non-empty `X-Requested-With` header or a same-origin `Origin`
//!   header matching `Host` (or `X-Forwarded-Host` for trusted proxy auth).

use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{Context, Result, bail};
use axum::Json;
use axum::extract::{Request, State};
use axum::http::header::{AUTHORIZATION, HOST, HeaderName, HeaderValue, ORIGIN, WWW_AUTHENTICATE};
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
    if matches!(lower, "authorization" | "cookie" | "host" | "origin") {
        bail!("--trust-proxy-header cannot use standard header '{lower}'");
    }
    Ok(Some(name))
}

/// Constant-time byte slice equality to prevent bearer-token timing leaks.
fn ct_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (&x, &y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

/// Extract the `<token>` portion from `Authorization: Bearer <token>`.
fn extract_bearer(headers: &HeaderMap) -> Option<&str> {
    let raw = headers.get(AUTHORIZATION)?.to_str().ok()?;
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

    // Origin must be `scheme://authority` (optionally with no path, no userinfo, no whitespace).
    if rest.contains('/') || rest.contains('@') || rest.bytes().any(|b| b.is_ascii_whitespace()) {
        return false;
    }
    if host.contains('/') || host.contains('@') || host.bytes().any(|b| b.is_ascii_whitespace()) {
        return false;
    }

    let norm_origin = strip_default_port(rest, default_port);
    let norm_host = strip_default_port(host, default_port);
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
    if trust_forwarded
        && let Some(fh) = headers
            .get(&X_FORWARDED_HOST)
            .and_then(|v| v.to_str().ok())
            .and_then(|s| s.split(',').next())
            .map(str::trim)
            .filter(|s| !s.is_empty())
    {
        return Some(fh);
    }
    headers
        .get(HOST)
        .and_then(|v| v.to_str().ok())
        .map(str::trim)
        .filter(|s| !s.is_empty())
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
    let headers = req.headers();
    let method = req.method().clone();

    let auth_kind = match auth.as_ref() {
        AuthConfig::DevNoAuth => AuthKind::DevNoAuth,
        AuthConfig::Enforced {
            bearer_token,
            trust_proxy_header,
        } => {
            let bearer_ok = bearer_token.as_deref().is_some_and(|expected| {
                extract_bearer(headers)
                    .is_some_and(|got| ct_eq(got.as_bytes(), expected.as_bytes()))
            });

            if bearer_ok {
                AuthKind::Bearer
            } else if let Some(hdr_name) = trust_proxy_header
                && headers
                    .get(hdr_name)
                    .and_then(|v| v.to_str().ok())
                    .is_some_and(|v| !v.trim().is_empty())
            {
                AuthKind::TrustedProxy
            } else {
                return unauthorized_response(
                    "missing or invalid credentials (provide Authorization: Bearer <token>)",
                );
            }
        }
    };

    let trust_forwarded = auth_kind == AuthKind::TrustedProxy;
    let is_mutating = matches!(
        method,
        Method::POST | Method::PUT | Method::PATCH | Method::DELETE
    );
    let is_ws_upgrade = headers
        .get(axum::http::header::UPGRADE)
        .and_then(|v| v.to_str().ok())
        .is_some_and(|v| v.eq_ignore_ascii_case("websocket"));

    // Always validate `Origin` against `Host` whenever `Origin` is present on
    // mutating requests or WebSocket upgrades (blocks cross-site POST & CSWSH).
    if (is_mutating || is_ws_upgrade)
        && let Some(origin_val) = headers.get(ORIGIN)
    {
        let Ok(origin_str) = origin_val.to_str() else {
            return forbidden_response("csrf_rejected", "invalid Origin header");
        };
        let Some(host_str) = request_host(headers, trust_forwarded) else {
            return forbidden_response("csrf_rejected", "missing Host header for Origin check");
        };
        if !origin_matches_host(origin_str, host_str) {
            return forbidden_response(
                "csrf_rejected",
                format!(
                    "cross-origin request blocked: Origin '{origin_str}' does not match Host '{host_str}'"
                ),
            );
        }
    }

    // For mutating routes without Bearer auth (trusted proxy cookies or
    // loopback --dev-no-auth), require either X-Requested-With or same-origin Origin.
    if is_mutating && auth_kind != AuthKind::Bearer {
        let has_x_requested_with = headers
            .get(&X_REQUESTED_WITH)
            .and_then(|v| v.to_str().ok())
            .is_some_and(|v| !v.trim().is_empty());
        let has_valid_origin = headers.contains_key(ORIGIN);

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
