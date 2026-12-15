//! Pure-Rust `sd_notify(3)` client for Linux `Type=notify` systemd services.
//!
//! Supports both filesystem (`/run/systemd/notify`) and Linux abstract
//! (`@...`) `AF_UNIX` `SOCK_DGRAM` `$NOTIFY_SOCKET` endpoints without linking
//! against `libsystemd` or using any `unsafe` code.

use std::ffi::OsStr;
use std::os::linux::net::SocketAddrExt;
use std::os::unix::ffi::OsStrExt;
use std::os::unix::net::{SocketAddr, UnixDatagram};
use std::path::Path;

use anyhow::{Context, Result, bail, ensure};

/// Environment variable set by `systemd` for `Type=notify` services.
pub const NOTIFY_SOCKET_ENV: &str = "NOTIFY_SOCKET";

/// Linux `sockaddr_un.sun_path` capacity in bytes.
const MAX_SUN_PATH: usize = 108;

fn sanitize_status_line(status: &str) -> String {
    status
        .chars()
        .map(|c| if matches!(c, '\n' | '\r') { ' ' } else { c })
        .collect()
}

fn status_payload(status: &str) -> String {
    format!("STATUS={}", sanitize_status_line(status))
}

fn ready_payload(status: &str) -> String {
    if status.is_empty() {
        "READY=1".to_string()
    } else {
        format!("READY=1\nSTATUS={}", sanitize_status_line(status))
    }
}

fn stopping_payload(status: &str) -> String {
    if status.is_empty() {
        "STOPPING=1".to_string()
    } else {
        format!("STOPPING=1\nSTATUS={}", sanitize_status_line(status))
    }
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

    let addr = match addr_bytes[0] {
        b'@' => {
            let name = &addr_bytes[1..];
            ensure!(
                !name.is_empty(),
                "NOTIFY_SOCKET abstract socket name is empty"
            );
            ensure!(
                name.len() < MAX_SUN_PATH,
                "NOTIFY_SOCKET abstract socket name exceeds sun_path capacity ({} >= {})",
                name.len(),
                MAX_SUN_PATH
            );
            SocketAddr::from_abstract_name(name)
                .with_context(|| format!("invalid NOTIFY_SOCKET abstract socket {:?}", raw_addr))?
        }
        b'/' => {
            ensure!(
                !addr_bytes.contains(&0),
                "NOTIFY_SOCKET filesystem path contains interior NUL"
            );
            ensure!(
                addr_bytes.len() < MAX_SUN_PATH,
                "NOTIFY_SOCKET filesystem path exceeds sun_path capacity ({} >= {})",
                addr_bytes.len(),
                MAX_SUN_PATH
            );
            SocketAddr::from_pathname(Path::new(raw_addr))
                .with_context(|| format!("invalid NOTIFY_SOCKET filesystem path {:?}", raw_addr))?
        }
        _ => {
            bail!(
                "invalid NOTIFY_SOCKET {:?}: must start with '/' or '@'",
                raw_addr
            );
        }
    };

    let sock = UnixDatagram::unbound().context("socket(AF_UNIX, SOCK_DGRAM)")?;
    let payload = state.as_bytes();
    let sent = sock
        .send_to_addr(payload, &addr)
        .with_context(|| format!("sendto NOTIFY_SOCKET {:?}", raw_addr))?;
    ensure!(
        sent == payload.len(),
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
    sd_notify(&status_payload(status))
}

/// Notify systemd with `READY=1` (and `STATUS=<status>` if non-empty).
pub fn sd_notify_ready(status: &str) -> Result<bool> {
    sd_notify(&ready_payload(status))
}

/// Notify systemd with `WATCHDOG=1`.
pub fn sd_notify_watchdog() -> Result<bool> {
    sd_notify("WATCHDOG=1")
}

/// Notify systemd with `STOPPING=1` (and `STATUS=<status>` if non-empty).
pub fn sd_notify_stopping(status: &str) -> Result<bool> {
    sd_notify(&stopping_payload(status))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::time::Duration;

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
        // 1. None / empty address returns Ok(false) silently; unset env wrappers do too.
        assert!(!sd_notify_to(None, "WATCHDOG=1").unwrap());
        assert!(!sd_notify_to(Some(OsStr::new("")), "WATCHDOG=1").unwrap());
        if std::env::var_os(NOTIFY_SOCKET_ENV).is_none() {
            assert!(!sd_notify_status("recovering").unwrap());
            assert!(!sd_notify_ready("online").unwrap());
            assert!(!sd_notify_watchdog().unwrap());
            assert!(!sd_notify_stopping("draining").unwrap());
        }

        // 2. Filesystem UnixDatagram socket via sd_notify_to.
        let tmp = TmpDir::new("sdnotify");
        let sock_path = tmp.path.join("notify.sock");
        let server = UnixDatagram::bind(&sock_path).unwrap();
        server
            .set_read_timeout(Some(Duration::from_secs(2)))
            .unwrap();

        let recv_msg = |srv: &UnixDatagram| -> String {
            let mut buf = [0u8; 256];
            let n = srv.recv(&mut buf).unwrap();
            String::from_utf8(buf[..n].to_vec()).unwrap()
        };

        assert!(
            sd_notify_to(
                Some(sock_path.as_os_str()),
                &status_payload("recovering\n1/4")
            )
            .unwrap()
        );
        assert_eq!(recv_msg(&server), "STATUS=recovering 1/4");

        assert!(
            sd_notify_to(
                Some(sock_path.as_os_str()),
                &ready_payload("pool tank online")
            )
            .unwrap()
        );
        assert_eq!(recv_msg(&server), "READY=1\nSTATUS=pool tank online");

        assert!(sd_notify_to(Some(sock_path.as_os_str()), &ready_payload("")).unwrap());
        assert_eq!(recv_msg(&server), "READY=1");

        assert!(sd_notify_to(Some(sock_path.as_os_str()), "WATCHDOG=1").unwrap());
        assert_eq!(recv_msg(&server), "WATCHDOG=1");

        assert!(
            sd_notify_to(
                Some(sock_path.as_os_str()),
                &stopping_payload("draining ublk")
            )
            .unwrap()
        );
        assert_eq!(recv_msg(&server), "STOPPING=1\nSTATUS=draining ublk");

        assert!(sd_notify_to(Some(sock_path.as_os_str()), &stopping_payload("")).unwrap());
        assert_eq!(recv_msg(&server), "STOPPING=1");

        // 3. Linux abstract namespace socket (@...).
        let abstract_name = format!("ferraid-test-notify-{}", std::process::id());
        let abs_addr = SocketAddr::from_abstract_name(abstract_name.as_bytes()).unwrap();
        let abs_server = UnixDatagram::bind_addr(&abs_addr).unwrap();
        abs_server
            .set_read_timeout(Some(Duration::from_secs(2)))
            .unwrap();

        let env_abstract = format!("@{abstract_name}");
        assert!(
            sd_notify_to(
                Some(OsStr::new(&env_abstract)),
                &ready_payload("abstract ok")
            )
            .unwrap()
        );
        assert_eq!(recv_msg(&abs_server), "READY=1\nSTATUS=abstract ok");

        // 4. Malformed NOTIFY_SOCKET values fail cleanly with descriptive errors.
        let rel_err =
            sd_notify_to(Some(OsStr::new("relative/bad.sock")), "WATCHDOG=1").unwrap_err();
        assert!(rel_err.to_string().contains("must start with '/' or '@'"));

        let empty_abs_err = sd_notify_to(Some(OsStr::new("@")), "WATCHDOG=1").unwrap_err();
        assert!(
            empty_abs_err
                .to_string()
                .contains("abstract socket name is empty")
        );

        let nul_err = sd_notify_to(Some(OsStr::new("/tmp/bad\0.sock")), "WATCHDOG=1").unwrap_err();
        assert!(nul_err.to_string().contains("interior NUL"));

        let huge_path = format!("/{}", "a".repeat(MAX_SUN_PATH));
        let huge_path_err = sd_notify_to(Some(OsStr::new(&huge_path)), "WATCHDOG=1").unwrap_err();
        assert!(huge_path_err.to_string().contains("sun_path capacity"));

        let huge_abs = format!("@{}", "a".repeat(MAX_SUN_PATH));
        let huge_abs_err = sd_notify_to(Some(OsStr::new(&huge_abs)), "WATCHDOG=1").unwrap_err();
        assert!(huge_abs_err.to_string().contains("sun_path capacity"));
    }
}
