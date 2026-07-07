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
    // Replace a stale socket left by a previous run (bind fails on EADDRINUSE
    // otherwise). Only unlink a socket, never a real file the user pointed at.
    if let Ok(meta) = std::fs::symlink_metadata(socket_path) {
        use std::os::unix::fs::FileTypeExt;
        if meta.file_type().is_socket() {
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
        std::thread::spawn(move || accept_loop(listener, &stop, handler.as_ref()))
    };

    Ok(IpcServer {
        stop,
        thread: Some(thread),
        path,
    })
}

/// Poll `accept` (the listener is nonblocking) until the shutdown flag is set,
/// handling one connection at a time.
fn accept_loop(
    listener: UnixListener,
    stop: &AtomicBool,
    handler: &(impl Fn(RpcRequest) -> RpcResponse + Send + Sync + 'static),
) {
    while !stop.load(Ordering::Acquire) {
        match listener.accept() {
            Ok((stream, _addr)) => {
                if let Err(e) = handle_conn(stream, handler) {
                    log::warn!("ipc connection error: {e:#}");
                }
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
    use ferraid_common::rpc::{ArrayStats, StatusInfo};
    use std::sync::atomic::AtomicU64;

    /// A short, unique socket path under `/tmp` (unix socket paths are capped
    /// near 104 bytes, so the long macOS `$TMPDIR` is unusable here).
    fn sock_path(tag: &str) -> PathBuf {
        static N: AtomicU64 = AtomicU64::new(0);
        let id = N.fetch_add(1, Ordering::Relaxed);
        PathBuf::from(format!(
            "/tmp/ferraid_ipc_{}_{}_{tag}.sock",
            std::process::id(),
            id
        ))
    }

    fn test_handler(req: RpcRequest) -> RpcResponse {
        match req {
            RpcRequest::Ping => RpcResponse::Pong,
            RpcRequest::Status => RpcResponse::Status(StatusInfo {
                version: "test".into(),
                array_name: "arr".into(),
                uuid: "0".repeat(32),
                state: "healthy".into(),
                vdevs: Vec::new(),
                dirty_regions: 3,
                stats: ArrayStats {
                    reads: 10,
                    writes: 5,
                    ..Default::default()
                },
                members: Vec::new(),
                rebuild: None,
                array_guid: "0".repeat(64),
                config_seqno: 1,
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
                assert_eq!(info.array_name, "arr");
                assert_eq!(info.dirty_regions, 3);
                assert_eq!(info.stats.reads, 10);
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
