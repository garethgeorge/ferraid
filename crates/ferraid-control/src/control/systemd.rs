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
use ferraid_core::meta::PoolGuid;

/// Standard systemd unit search paths checked by
/// [`is_ferraid_service_unit_installed`].
pub const SYSTEMD_UNIT_SEARCH_PATHS: &[&str] = &[
    "/etc/systemd/system/ferraid@.service",
    "/run/systemd/system/ferraid@.service",
    "/usr/local/lib/systemd/system/ferraid@.service",
    "/usr/lib/systemd/system/ferraid@.service",
    "/lib/systemd/system/ferraid@.service",
];

/// Return `true` iff any path in `candidates` resolves via `stat(2)` to a
/// regular file (following symlinks so NixOS/systemd symlinked unit files
/// return `true`, while missing paths, directories, dangling symlinks, and
/// `/dev/null` masks return `false`).
pub fn unit_installed_in<P: AsRef<Path>>(candidates: &[P]) -> bool {
    candidates.iter().any(|p| p.as_ref().is_file())
}

/// Stat-only check (zero subprocess spawn; safe in containers and NixOS) for
/// whether `ferraid@.service` is installed in any standard systemd unit search
/// directory.
pub fn is_ferraid_service_unit_installed() -> bool {
    unit_installed_in(SYSTEMD_UNIT_SEARCH_PATHS)
}

/// Shared remediation instruction when `ferraid@.service` is not installed.
pub fn missing_service_unit_remediation(pool: &str, pool_guid: PoolGuid) -> String {
    format!(
        "run `./install.sh` to install `ferraid@.service` (`packaging/systemd/ferraid@.service`, \
         plus udev/tmpfiles/sysusers rules) and reload systemd, or serve manually with \
         `ferraid up --foreground {pool}` or `ferraid serve {}`",
        pool_guid.to_hex()
    )
}

/// Environment variable set by `systemd` for `Type=notify` services.
pub(crate) const NOTIFY_SOCKET_ENV: &str = "NOTIFY_SOCKET";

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
pub(crate) fn sd_notify_to(socket_addr: Option<&OsStr>, state: &str) -> Result<bool> {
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
pub(crate) fn sd_notify(state: &str) -> Result<bool> {
    let sock = std::env::var_os(NOTIFY_SOCKET_ENV);
    sd_notify_to(sock.as_deref(), state)
}

/// Notify systemd with `STATUS=<status>`.
pub(crate) fn sd_notify_status(status: &str) -> Result<bool> {
    sd_notify(&status_payload(status))
}

/// Notify systemd with `READY=1` (and `STATUS=<status>` if non-empty).
pub(crate) fn sd_notify_ready(status: &str) -> Result<bool> {
    sd_notify(&ready_payload(status))
}

/// Notify systemd with `WATCHDOG=1`.
#[cfg(test)]
pub(crate) fn sd_notify_watchdog() -> Result<bool> {
    sd_notify("WATCHDOG=1")
}

/// Notify systemd with `STOPPING=1` (and `STATUS=<status>` if non-empty).
pub(crate) fn sd_notify_stopping(status: &str) -> Result<bool> {
    sd_notify(&stopping_payload(status))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support::tempdir;
    use std::time::Duration;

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
        let tmp = tempdir();
        let sock_path = tmp.path().join("notify.sock");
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

    #[test]
    fn sd_notify_to_nonexistent_socket_fails_and_sanitizes_crlf() {
        assert_eq!(
            status_payload("line1\r\nline2\nline3"),
            "STATUS=line1  line2 line3"
        );
        assert_eq!(ready_payload("up\r\nready"), "READY=1\nSTATUS=up  ready");
        assert_eq!(stopping_payload("bye\rnow"), "STOPPING=1\nSTATUS=bye now");

        let tmp = tempdir();
        let missing = tmp.path().join("does-not-exist.sock");
        assert!(sd_notify_to(Some(missing.as_os_str()), "READY=1").is_err());
    }

    #[test]
    fn unit_installed_in_checks_regular_files_and_symlinks_only() {
        use std::os::unix::fs::symlink;

        let tmp = tempdir();
        let missing = tmp.path().join("missing.service");
        let dir_path = tmp.path().join("dir.service");
        std::fs::create_dir(&dir_path).unwrap();

        let dangling = tmp.path().join("dangling.service");
        symlink(tmp.path().join("no-such-target"), &dangling).unwrap();

        let masked = tmp.path().join("masked.service");
        symlink("/dev/null", &masked).unwrap();

        assert!(!unit_installed_in::<&Path>(&[]));
        assert!(!unit_installed_in(&[
            missing.as_path(),
            dir_path.as_path(),
            dangling.as_path(),
            masked.as_path(),
        ]));

        // Regular file at any position returns true.
        let regular = tmp.path().join("ferraid@.service");
        std::fs::write(&regular, b"[Unit]\nDescription=test\n").unwrap();
        assert!(unit_installed_in(&[missing.as_path(), regular.as_path()]));

        // NixOS-style symlink resolving to a regular file returns true.
        let store_unit = tmp.path().join("nix-store-unit");
        std::fs::write(&store_unit, b"[Unit]\nDescription=nix\n").unwrap();
        let linked = tmp.path().join("linked-ferraid@.service");
        symlink(&store_unit, &linked).unwrap();
        assert!(unit_installed_in(&[missing.as_path(), linked.as_path()]));

        // Standard search list has all 5 expected systemd paths.
        assert_eq!(
            SYSTEMD_UNIT_SEARCH_PATHS,
            &[
                "/etc/systemd/system/ferraid@.service",
                "/run/systemd/system/ferraid@.service",
                "/usr/local/lib/systemd/system/ferraid@.service",
                "/usr/lib/systemd/system/ferraid@.service",
                "/lib/systemd/system/ferraid@.service",
            ]
        );
    }

    #[test]
    fn missing_service_unit_remediation_includes_packaged_and_manual_options() {
        let guid = PoolGuid::try_from(ferraid_core::meta::Guid([0xab; 16])).unwrap();
        let msg = missing_service_unit_remediation("tank", guid);
        assert!(msg.contains("./install.sh"), "got: {msg}");
        assert!(msg.contains("ferraid@.service"), "got: {msg}");
        assert!(
            msg.contains("packaging/systemd/ferraid@.service"),
            "got: {msg}"
        );
        assert!(msg.contains("udev/tmpfiles"), "got: {msg}");
        assert!(msg.contains("ferraid up --foreground tank"), "got: {msg}");
        assert!(
            msg.contains(&format!("ferraid serve {}", guid.to_hex())),
            "got: {msg}"
        );
        assert!(!msg.contains("sudo ferraid"), "got: {msg}");
    }
}
