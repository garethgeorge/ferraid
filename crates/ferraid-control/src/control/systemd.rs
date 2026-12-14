//! Pure-Rust `sd_notify(3)` client for Linux `Type=notify` systemd services.
//!
//! Supports both filesystem (`/run/systemd/notify`) and Linux abstract
//! (`@...`) `AF_UNIX` `SOCK_DGRAM` `$NOTIFY_SOCKET` endpoints without linking
//! against `libsystemd`.

use std::ffi::OsStr;
use std::io;
use std::os::unix::ffi::OsStrExt;
use std::os::unix::io::{AsRawFd, FromRawFd, OwnedFd};

use anyhow::{Context, Result, bail, ensure};

/// Environment variable set by `systemd` for `Type=notify` services.
pub const NOTIFY_SOCKET_ENV: &str = "NOTIFY_SOCKET";

fn sanitize_status_line(status: &str) -> String {
    status
        .chars()
        .map(|c| if matches!(c, '\n' | '\r') { ' ' } else { c })
        .collect()
}

/// Send an arbitrary `sd_notify(3)` state payload to `socket_addr` (filesystem
/// `/...` path or Linux abstract `@...` socket).
///
/// Returns `Ok(false)` silently when `socket_addr` is `None` or empty.
pub fn sd_notify_to(socket_addr: Option<&OsStr>, state: &str) -> Result<bool> {
    let Some(raw_addr) = socket_addr else {
        return Ok(false);
    };
    let addr_bytes = raw_addr.as_bytes();
    if addr_bytes.is_empty() {
        return Ok(false);
    }

    let mut sun: libc::sockaddr_un = unsafe { std::mem::zeroed() };
    sun.sun_family = libc::AF_UNIX as libc::sa_family_t;
    let sun_path_offset = std::mem::offset_of!(libc::sockaddr_un, sun_path);
    let max_path = sun.sun_path.len();

    let addrlen: usize = match addr_bytes[0] {
        b'@' => {
            let name = &addr_bytes[1..];
            ensure!(
                !name.is_empty(),
                "NOTIFY_SOCKET abstract socket name is empty"
            );
            ensure!(
                name.len() < max_path,
                "NOTIFY_SOCKET abstract socket name exceeds sun_path capacity ({} >= {})",
                name.len(),
                max_path
            );
            sun.sun_path[0] = 0;
            for (dst, &src) in sun.sun_path[1..1 + name.len()].iter_mut().zip(name) {
                *dst = src as libc::c_char;
            }
            sun_path_offset + 1 + name.len()
        }
        b'/' => {
            ensure!(
                !addr_bytes.contains(&0),
                "NOTIFY_SOCKET filesystem path contains interior NUL"
            );
            ensure!(
                addr_bytes.len() < max_path,
                "NOTIFY_SOCKET filesystem path exceeds sun_path capacity ({} >= {})",
                addr_bytes.len(),
                max_path
            );
            for (dst, &src) in sun.sun_path[..addr_bytes.len()].iter_mut().zip(addr_bytes) {
                *dst = src as libc::c_char;
            }
            sun.sun_path[addr_bytes.len()] = 0;
            sun_path_offset + addr_bytes.len() + 1
        }
        _ => {
            bail!(
                "invalid NOTIFY_SOCKET {:?}: must start with '/' or '@'",
                raw_addr
            );
        }
    };

    // Safety: standard Linux AF_UNIX SOCK_DGRAM socket creation.
    let raw_fd = unsafe { libc::socket(libc::AF_UNIX, libc::SOCK_DGRAM | libc::SOCK_CLOEXEC, 0) };
    if raw_fd < 0 {
        return Err(io::Error::last_os_error()).context("socket(AF_UNIX, SOCK_DGRAM)");
    }
    // Safety: `raw_fd` is a newly created, valid file descriptor owned by us.
    let sock = unsafe { OwnedFd::from_raw_fd(raw_fd) };

    let payload = state.as_bytes();
    // Safety: `sock` is valid, `payload` and `sun` are valid for the duration of sendto.
    let sent = unsafe {
        libc::sendto(
            sock.as_raw_fd(),
            payload.as_ptr().cast(),
            payload.len(),
            libc::MSG_NOSIGNAL,
            (&sun as *const libc::sockaddr_un).cast(),
            addrlen as libc::socklen_t,
        )
    };
    if sent < 0 {
        return Err(io::Error::last_os_error())
            .with_context(|| format!("sendto NOTIFY_SOCKET {:?}", raw_addr));
    }
    ensure!(
        sent as usize == payload.len(),
        "short sendto on NOTIFY_SOCKET: sent {sent} of {} bytes",
        payload.len()
    );
    Ok(true)
}

/// Send an arbitrary `sd_notify(3)` state payload using `$NOTIFY_SOCKET`.
/// Returns `Ok(false)` silently when `$NOTIFY_SOCKET` is unset.
pub fn sd_notify(state: &str) -> Result<bool> {
    let sock = std::env::var_os(NOTIFY_SOCKET_ENV);
    sd_notify_to(sock.as_deref(), state)
}

/// Notify systemd with `STATUS=<status>`.
pub fn sd_notify_status(status: &str) -> Result<bool> {
    let clean = sanitize_status_line(status);
    sd_notify(&format!("STATUS={clean}"))
}

/// Notify systemd with `READY=1` (and `STATUS=<status>` if non-empty).
pub fn sd_notify_ready(status: &str) -> Result<bool> {
    if status.is_empty() {
        sd_notify("READY=1")
    } else {
        let clean = sanitize_status_line(status);
        sd_notify(&format!("READY=1\nSTATUS={clean}"))
    }
}

/// Notify systemd with `WATCHDOG=1`.
pub fn sd_notify_watchdog() -> Result<bool> {
    sd_notify("WATCHDOG=1")
}

/// Notify systemd with `STOPPING=1` (and `STATUS=<status>` if non-empty).
pub fn sd_notify_stopping(status: &str) -> Result<bool> {
    if status.is_empty() {
        sd_notify("STOPPING=1")
    } else {
        let clean = sanitize_status_line(status);
        sd_notify(&format!("STOPPING=1\nSTATUS={clean}"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::os::unix::net::UnixDatagram;
    use std::path::PathBuf;
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::time::Duration;

    static ENV_LOCK: Mutex<()> = Mutex::new(());

    struct TmpDir {
        path: PathBuf,
    }

    impl TmpDir {
        fn new(tag: &str) -> Self {
            static N: AtomicU64 = AtomicU64::new(0);
            let id = N.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "ferraid_sd_{}_{}_{tag}",
                std::process::id(),
                id
            ));
            fs::create_dir_all(&path).unwrap();
            Self { path }
        }
    }

    impl Drop for TmpDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.path);
        }
    }

    #[test]
    fn sd_notify_unset_filesystem_socket_and_abstract_socket() {
        let _guard = ENV_LOCK.lock().unwrap();

        // 1. Unset NOTIFY_SOCKET returns Ok(false) silently.
        // Safety: serialized by ENV_LOCK across all tests in this module.
        unsafe { std::env::remove_var(NOTIFY_SOCKET_ENV) };
        assert!(!sd_notify_status("recovering").unwrap());
        assert!(!sd_notify_ready("online").unwrap());
        assert!(!sd_notify_watchdog().unwrap());
        assert!(!sd_notify_stopping("draining").unwrap());

        // 2. Filesystem UnixDatagram socket via $NOTIFY_SOCKET.
        let tmp = TmpDir::new("sdnotify");
        let sock_path = tmp.path.join("notify.sock");
        let server = UnixDatagram::bind(&sock_path).unwrap();
        server
            .set_read_timeout(Some(Duration::from_secs(2)))
            .unwrap();

        unsafe { std::env::set_var(NOTIFY_SOCKET_ENV, &sock_path) };
        let recv_msg = |srv: &UnixDatagram| -> String {
            let mut buf = [0u8; 256];
            let n = srv.recv(&mut buf).unwrap();
            String::from_utf8(buf[..n].to_vec()).unwrap()
        };

        assert!(sd_notify_status("recovering\n1/4").unwrap());
        assert_eq!(recv_msg(&server), "STATUS=recovering 1/4");

        assert!(sd_notify_ready("pool tank online").unwrap());
        assert_eq!(recv_msg(&server), "READY=1\nSTATUS=pool tank online");

        assert!(sd_notify_ready("").unwrap());
        assert_eq!(recv_msg(&server), "READY=1");

        assert!(sd_notify_watchdog().unwrap());
        assert_eq!(recv_msg(&server), "WATCHDOG=1");

        assert!(sd_notify_stopping("draining ublk").unwrap());
        assert_eq!(recv_msg(&server), "STOPPING=1\nSTATUS=draining ublk");

        assert!(sd_notify_stopping("").unwrap());
        assert_eq!(recv_msg(&server), "STOPPING=1");

        // 3. Linux abstract namespace socket (@...).
        use std::os::linux::net::SocketAddrExt;
        let abstract_name = format!("ferraid-test-notify-{}", std::process::id());
        let abs_addr =
            std::os::unix::net::SocketAddr::from_abstract_name(abstract_name.as_bytes()).unwrap();
        let abs_server = UnixDatagram::bind_addr(&abs_addr).unwrap();
        abs_server
            .set_read_timeout(Some(Duration::from_secs(2)))
            .unwrap();

        let env_abstract = format!("@{abstract_name}");
        unsafe { std::env::set_var(NOTIFY_SOCKET_ENV, &env_abstract) };
        assert!(sd_notify_ready("abstract ok").unwrap());
        assert_eq!(recv_msg(&abs_server), "READY=1\nSTATUS=abstract ok");

        // 4. Malformed NOTIFY_SOCKET fails cleanly.
        unsafe { std::env::set_var(NOTIFY_SOCKET_ENV, "relative/bad.sock") };
        assert!(sd_notify_watchdog().is_err());

        unsafe { std::env::remove_var(NOTIFY_SOCKET_ENV) };
    }
}
