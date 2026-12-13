//! Control-plane IPC: line-delimited JSON over a unix socket
//! (`RpcRequest`/`RpcResponse` from ferraid-common).
//!
//! One request/response per connection keeps the protocol trivial: the client
//! connects, writes a single JSON line, reads a single JSON line, and closes.
//! The server runs a background accept loop on its own thread; [`IpcServer`]
//! stops that loop on `shutdown` (or drop) and removes the socket file.

use std::io::{BufRead, BufReader, Write};
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread::JoinHandle;
use std::time::Duration;

use anyhow::{Context, Result, anyhow, bail};
use ferraid_common::rpc::{RpcRequest, RpcResponse};

/// How often the accept loop wakes to check the shutdown flag.
const ACCEPT_POLL: Duration = Duration::from_millis(10);
/// Per-connection read/write timeout (server and client).
const IO_TIMEOUT: Duration = Duration::from_secs(5);
/// How long the stale-socket liveness probe waits for a Ping reply before it
/// gives up (short so a wedged peer can't stall `serve`).
const PROBE_TIMEOUT: Duration = Duration::from_millis(500);

/// A running control-socket server: a background accept-loop thread plus the
/// state needed to stop it. Dropping it shuts the loop down.
pub struct IpcServer {
    stop: Arc<AtomicBool>,
    thread: Option<JoinHandle<()>>,
    path: PathBuf,
}

impl IpcServer {
    /// Stop the accept loop, join the thread, and remove the socket file.
    pub fn shutdown(mut self) -> Result<()> {
        self.do_shutdown()
    }

    fn do_shutdown(&mut self) -> Result<()> {
        self.stop.store(true, Ordering::Release);
        if let Some(thread) = self.thread.take() {
            thread
                .join()
                .map_err(|_| anyhow!("ipc accept thread panicked"))?;
        }
        let _ = std::fs::remove_file(&self.path);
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

/// Serve `handler` on a unix socket at `socket_path`. Any stale socket file at
/// that path is removed first. Returns once the listener is bound and the
/// accept loop is running in the background.
pub fn serve(
    socket_path: &Path,
    handler: impl Fn(RpcRequest) -> RpcResponse + Send + Sync + 'static,
) -> Result<IpcServer> {
    // Reclaim a stale socket left by a previous run (bind fails on EADDRINUSE
    // otherwise) — but NEVER steal a *live* one. Blindly unlinking here would
    // let a second `ferraidd start` for the same pool bind over a running
    // daemon's socket, so the two daemons would open the same member disks
    // read-write from separate processes (a double-mount-class corruption
    // hazard). So probe before reclaiming: only a definitively refused
    // connection (no listener) certifies the socket stale and safe to unlink;
    // any successful connect means a process owns the path and we refuse.
    // Only ever unlink a socket, never a real file the user pointed at.
    if let Ok(meta) = std::fs::symlink_metadata(socket_path) {
        use std::os::unix::fs::FileTypeExt;
        if meta.file_type().is_socket() {
            if socket_is_live(socket_path) {
                bail!(
                    "control socket {} is already served by a live daemon; refusing to \
                     bind over it (stop that daemon first)",
                    socket_path.display()
                );
            }
            let _ = std::fs::remove_file(socket_path);
        }
    }

    let listener = UnixListener::bind(socket_path)
        .with_context(|| format!("bind control socket {}", socket_path.display()))?;
    listener
        .set_nonblocking(true)
        .context("set control socket nonblocking")?;

    let stop = Arc::new(AtomicBool::new(false));
    let handler = Arc::new(handler);
    let path = socket_path.to_path_buf();

    let thread = {
        let stop = stop.clone();
        std::thread::spawn(move || accept_loop(listener, &stop, handler))
    };

    Ok(IpcServer {
        stop,
        thread: Some(thread),
        path,
    })
}

/// Decide whether an existing socket file is owned by a LIVE daemon (refuse to
/// reclaim it) or is a stale leftover from a crashed run (safe to unlink).
///
/// Conservative by design: only a definitively *refused* connection — no
/// listener bound to the path — counts as stale. Any successful connect means a
/// process is listening and owns the path, so we treat it as live even if the
/// peer never answers the Ping; any other connect error is treated as occupied
/// rather than risk stealing a socket. The Ping is best-effort confirmation
/// that the listener is a ferraid daemon (and appears in the logs); the
/// occupancy decision does not depend on its reply.
fn socket_is_live(path: &Path) -> bool {
    let mut stream = match UnixStream::connect(path) {
        Ok(s) => s,
        // Nothing is listening: a stale inode left by a previous run.
        Err(e) if e.kind() == std::io::ErrorKind::ConnectionRefused => return false,
        // Any other connect error: be conservative and treat as occupied.
        Err(_) => return true,
    };
    stream.set_read_timeout(Some(PROBE_TIMEOUT)).ok();
    stream.set_write_timeout(Some(PROBE_TIMEOUT)).ok();
    if let Ok(mut bytes) = serde_json::to_vec(&RpcRequest::Ping) {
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
                    serde_json::from_str::<RpcResponse>(line.trim_end()),
                    Ok(RpcResponse::Pong)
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

/// Poll `accept` (the listener is nonblocking) until the shutdown flag is set,
/// dispatching each accepted connection onto its own short-lived thread so a
/// stalled client or a slow admin RPC never freezes `Ping`/`Status`/`Stop`.
fn accept_loop<F>(listener: UnixListener, stop: &AtomicBool, handler: Arc<F>)
where
    F: Fn(RpcRequest) -> RpcResponse + Send + Sync + 'static,
{
    while !stop.load(Ordering::Acquire) {
        match listener.accept() {
            Ok((stream, _addr)) => {
                let handler = Arc::clone(&handler);
                std::thread::spawn(move || {
                    if let Err(e) = handle_conn(stream, handler.as_ref()) {
                        log::warn!("ipc connection error: {e:#}");
                    }
                });
            }
            Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                std::thread::sleep(ACCEPT_POLL);
            }
            Err(e) => {
                log::warn!("ipc accept error: {e}");
                std::thread::sleep(ACCEPT_POLL);
            }
        }
    }
}

/// Read one JSON request line, dispatch it, and write one JSON response line.
fn handle_conn(
    mut stream: UnixStream,
    handler: &(impl Fn(RpcRequest) -> RpcResponse + Send + Sync + 'static),
) -> Result<()> {
    // The accepted stream inherits nothing from the listener's nonblocking
    // flag; make it blocking with a timeout so a stuck client cannot wedge the
    // single-threaded accept loop forever.
    stream.set_nonblocking(false).ok();
    stream.set_read_timeout(Some(IO_TIMEOUT)).ok();
    stream.set_write_timeout(Some(IO_TIMEOUT)).ok();

    let mut reader = BufReader::new(stream.try_clone().context("clone ipc stream")?);
    let mut line = String::new();
    let n = reader.read_line(&mut line).context("read ipc request")?;
    if n == 0 {
        return Ok(()); // client closed without sending anything
    }

    let resp = match serde_json::from_str::<RpcRequest>(line.trim_end()) {
        Ok(req) => handler(req),
        Err(e) => RpcResponse::Error {
            message: format!("malformed request: {e}"),
        },
    };

    write_line(&mut stream, &resp)
}

/// Serialize `resp` as one JSON line and write it to `stream`.
fn write_line(stream: &mut UnixStream, resp: &RpcResponse) -> Result<()> {
    let mut bytes = serde_json::to_vec(resp).context("serialize ipc response")?;
    bytes.push(b'\n');
    stream.write_all(&bytes).context("write ipc response")?;
    stream.flush().context("flush ipc response")?;
    Ok(())
}

/// Connect to a daemon's control socket, send `req`, and read the reply
/// (default per-connection read timeout).
pub fn request(socket_path: &Path, req: &RpcRequest) -> Result<RpcResponse> {
    request_timeout(socket_path, req, Some(IO_TIMEOUT))
}

/// Like [`request`] but with a caller-chosen read timeout. `None` waits
/// indefinitely for the reply — used for long-running commands (e.g. `scrub`)
/// where the daemon answers only on completion.
pub fn request_timeout(
    socket_path: &Path,
    req: &RpcRequest,
    read_timeout: Option<Duration>,
) -> Result<RpcResponse> {
    let mut stream = UnixStream::connect(socket_path)
        .with_context(|| format!("connect to control socket {}", socket_path.display()))?;
    stream.set_read_timeout(read_timeout).ok();
    stream.set_write_timeout(Some(IO_TIMEOUT)).ok();

    let mut bytes = serde_json::to_vec(req).context("serialize request")?;
    bytes.push(b'\n');
    stream.write_all(&bytes).context("write request")?;
    stream.flush().context("flush request")?;

    let mut reader = BufReader::new(stream);
    let mut line = String::new();
    let n = reader.read_line(&mut line).context("read response")?;
    if n == 0 {
        bail!("daemon closed the connection without responding");
    }
    serde_json::from_str(line.trim_end()).context("parse response")
}

#[cfg(test)]
mod tests {
    use super::*;
    use ferraid_common::array::ArrayStats;
    use ferraid_common::rpc::StatusInfo;
    use ferraid_common::status::{ArrayState, ArrayStatus};
    use std::sync::atomic::AtomicU64;

    /// A short, unique socket path in the canonical temp dir (honors $TMPDIR).
    fn sock_path(tag: &str) -> PathBuf {
        static N: AtomicU64 = AtomicU64::new(0);
        let id = N.fetch_add(1, Ordering::Relaxed);
        let name = format!("ferraid_ipc_{}_{}_{tag}.sock", std::process::id(), id);
        let path = std::env::temp_dir().join(&name);
        // sockaddr_un.sun_path caps a unix socket path near 108 bytes; a long
        // $TMPDIR (e.g. macOS) would push past it and make `serve`'s bind fail
        // with EADDRINUSE/ENAMETOOLONG. Fall back to /tmp to stay under the cap.
        if path.as_os_str().len() > 100 {
            PathBuf::from("/tmp").join(name)
        } else {
            path
        }
    }

    fn test_handler(req: RpcRequest) -> RpcResponse {
        match req {
            RpcRequest::Ping => RpcResponse::Pong,
            RpcRequest::Status => RpcResponse::Status(StatusInfo {
                version: "test".into(),
                uptime_secs: 0,
                status: ArrayStatus {
                    array_name: "arr".into(),
                    array_guid: ferraid_common::meta::Guid([0u8; 32]),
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
                    last_recovery: None,
                    last_idle_clear: None,
                    granule_size: 0,
                    region_size: 0,
                    parity_cover: 0,
                    metadata_mode: Default::default(),
                    parity_scheme: Default::default(),
                    read_only: false,
                    intent_degraded_members: Vec::new(),
                    config_redundancy_warning: None,
                },
                vdevs: Vec::new(),
                vdev_mounts: Vec::new(),
            }),
            RpcRequest::Stop => RpcResponse::Stopping,
            other => RpcResponse::Error {
                message: format!("unhandled: {other:?}"),
            },
        }
    }

    #[test]
    fn ping_and_status_roundtrip() {
        let path = sock_path("roundtrip");
        let server = serve(&path, test_handler).unwrap();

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
        match request(&path, &RpcRequest::Stop).unwrap() {
            RpcResponse::Stopping => {}
            other => panic!("expected Stopping, got {other:?}"),
        }

        server.shutdown().unwrap();
        // Socket file is removed on shutdown.
        assert!(!path.exists());
    }

    #[test]
    fn replaces_stale_socket_file() {
        let path = sock_path("stale");
        // A leftover regular file at the path must not block binding... but we
        // only unlink sockets. Simulate a real stale *socket* by binding once
        // and leaking it, then serving again at the same path.
        {
            let leaked = UnixListener::bind(&path).unwrap();
            drop(leaked); // closes fd but leaves the socket inode on disk
        }
        assert!(path.exists());

        let server = serve(&path, test_handler).unwrap();
        assert!(matches!(
            request(&path, &RpcRequest::Ping).unwrap(),
            RpcResponse::Pong
        ));
        server.shutdown().unwrap();
    }

    #[test]
    fn refuses_to_bind_over_a_live_socket() {
        // A live daemon owns the path: a second `serve` at the same path must
        // refuse rather than steal it (the P1 double-start guard). The first
        // server stays up and keeps answering.
        let path = sock_path("live");
        let server = serve(&path, test_handler).unwrap();
        assert!(matches!(
            request(&path, &RpcRequest::Ping).unwrap(),
            RpcResponse::Pong
        ));

        let err = match serve(&path, test_handler) {
            Ok(_) => panic!("second serve must refuse a live socket"),
            Err(e) => e,
        };
        assert!(
            format!("{err:#}").contains("already served by a live daemon"),
            "unexpected refusal message: {err:#}"
        );
        // The original server is untouched and still answers.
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
    fn malformed_request_gets_error_response() {
        let path = sock_path("malformed");
        let server = serve(&path, test_handler).unwrap();

        let mut stream = UnixStream::connect(&path).unwrap();
        stream.write_all(b"{not json}\n").unwrap();
        stream.flush().unwrap();
        let mut reader = BufReader::new(stream);
        let mut line = String::new();
        reader.read_line(&mut line).unwrap();
        let resp: RpcResponse = serde_json::from_str(line.trim_end()).unwrap();
        assert!(matches!(resp, RpcResponse::Error { .. }));

        server.shutdown().unwrap();
    }
}
