//! Kernel-enforced `SO_PEERCRED` + `SO_PEERGROUPS` Unix socket peer
//! authentication for two personas:
//! - [`PeerPersona::Admin`] (`uid == 0` only): full pool administration and observability.
//! - [`PeerPersona::Observer`] (`uid == 0` or member of `ferraid-mon`): read-only observability.

use std::ffi::CString;
use std::fmt;
use std::io;
use std::os::unix::io::RawFd;

use serde::{Deserialize, Serialize};

/// Linux group granting read-only [`PeerPersona::Observer`] access to live and
/// stopped pools.
pub const MON_GROUP_NAME: &str = "ferraid-mon";

/// Linux `NGROUPS_MAX` upper bound for `SO_PEERGROUPS` retry safety.
const MAX_PEER_GROUPS: usize = 65_536;

/// Maximum scratch buffer size for `getgrnam_r` `ERANGE` retries (1 MiB).
const MAX_GETGRNAM_BUF: usize = 1 << 20;

/// Authorization persona assigned to an authenticated Unix-socket peer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PeerPersona {
    /// Read-only observability (`uid == 0` or member of `ferraid-mon`).
    Observer,
    /// Full pool administration (`uid == 0` only).
    Admin,
}

impl PeerPersona {
    /// True if this peer has administrative privileges (`uid == 0`).
    pub const fn is_admin(self) -> bool {
        matches!(self, Self::Admin)
    }

    /// True if this peer is permitted to issue read-only observer requests.
    pub const fn can_observe(self) -> bool {
        matches!(self, Self::Admin | Self::Observer)
    }
}

/// Verified kernel credentials and resolved authorization persona of a UDS peer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PeerAuth {
    pub pid: i32,
    pub uid: u32,
    pub gid: u32,
    pub persona: PeerPersona,
}

/// Host authorization policy for Unix-socket peers.
///
/// Production (`GroupPolicy::from_system()` / `Default`) grants
/// [`PeerPersona::Admin`] exclusively to `uid == 0` (root) and
/// [`PeerPersona::Observer`] to `uid == 0` or members of `ferraid-mon`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct GroupPolicy {
    pub mon_gid: Option<u32>,
    /// Test-only non-root UID override so unprivileged host unit tests can
    /// exercise Admin RPCs over local sockets. Always `None` in production.
    test_admin_uid: Option<u32>,
}

impl GroupPolicy {
    /// Resolve the `ferraid-mon` group ID from the local system group database
    /// via thread-safe `getgrnam_r(3)`.
    pub fn from_system() -> Self {
        Self {
            mon_gid: lookup_group_gid(MON_GROUP_NAME),
            test_admin_uid: None,
        }
    }

    /// Construct a policy with an explicit `ferraid-mon` GID (`uid == 0` only for Admin).
    pub const fn with_mon_gid(mon_gid: Option<u32>) -> Self {
        Self {
            mon_gid,
            test_admin_uid: None,
        }
    }

    /// Test-only helper authorizing an unprivileged host test process UID as
    /// `Admin` on a local test socket.
    #[doc(hidden)]
    pub const fn for_test_admin_uid(uid: u32) -> Self {
        Self {
            mon_gid: None,
            test_admin_uid: Some(uid),
        }
    }
}

/// Error returned when peer credential inspection or authorization fails.
#[derive(Debug)]
pub enum AuthError {
    PermissionDenied { pid: i32, uid: u32, gid: u32 },
    Os { op: &'static str, source: io::Error },
}

impl AuthError {
    /// Returns `true` if this error is an authorization denial (rather than a
    /// kernel syscall failure).
    pub fn is_permission_denied(&self) -> bool {
        matches!(self, Self::PermissionDenied { .. })
    }
}

impl fmt::Display for AuthError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::PermissionDenied { pid, uid, gid } => write!(
                f,
                "permission denied for peer (pid={pid}, uid={uid}, gid={gid}): \
                 must be root (admin) or in '{MON_GROUP_NAME}' group (observer)"
            ),
            Self::Os { op, source } => write!(f, "{op} failed: {source}"),
        }
    }
}

impl std::error::Error for AuthError {}

/// Thread-safe `getgrnam_r(3)` lookup returning the numeric GID for `name`,
/// growing its scratch buffer on `ERANGE`.
pub fn lookup_group_gid(name: &str) -> Option<u32> {
    let c_name = CString::new(name).ok()?;
    let mut buf_len = 4096usize;

    loop {
        let mut grp: libc::group = unsafe { std::mem::zeroed() };
        let mut result: *mut libc::group = std::ptr::null_mut();
        let mut buf = vec![0u8; buf_len];

        // Safety: `c_name` is NUL-terminated, `grp`, `buf`, and `result` are valid.
        let rc = unsafe {
            libc::getgrnam_r(
                c_name.as_ptr(),
                &mut grp,
                buf.as_mut_ptr().cast::<libc::c_char>(),
                buf.len(),
                &mut result,
            )
        };

        if rc == 0 {
            return if result.is_null() {
                None
            } else {
                Some(grp.gr_gid)
            };
        }
        if rc == libc::ERANGE && buf_len < MAX_GETGRNAM_BUF {
            buf_len = (buf_len * 2).min(MAX_GETGRNAM_BUF);
            continue;
        }
        return None;
    }
}

/// Pure credential classifier backing [`authenticate_peer`]:
/// - `uid == 0` -> [`PeerPersona::Admin`] (both admin and observer permissions)
/// - else `policy.mon_gid` in `{gid} ∪ supp_gids` -> [`PeerPersona::Observer`]
/// - else -> `Err(AuthError::PermissionDenied { pid, uid, gid })`
pub fn classify_credentials(
    pid: i32,
    uid: u32,
    gid: u32,
    supp_gids: &[u32],
    policy: &GroupPolicy,
) -> Result<PeerAuth, AuthError> {
    let is_admin = uid == 0 || policy.test_admin_uid == Some(uid);
    let in_mon_group = policy
        .mon_gid
        .is_some_and(|target| gid == target || supp_gids.contains(&target));

    let persona = if is_admin {
        PeerPersona::Admin
    } else if in_mon_group {
        PeerPersona::Observer
    } else {
        return Err(AuthError::PermissionDenied { pid, uid, gid });
    };

    Ok(PeerAuth {
        pid,
        uid,
        gid,
        persona,
    })
}

/// Query raw kernel `(pid, uid, gid, supplementary_gids)` on a connected Unix
/// domain socket via `SO_PEERCRED` and `SO_PEERGROUPS`.
pub fn peer_credentials(raw_fd: RawFd) -> Result<(i32, u32, u32, Vec<u32>), AuthError> {
    let mut cred: libc::ucred = unsafe { std::mem::zeroed() };
    let mut len = std::mem::size_of::<libc::ucred>() as libc::socklen_t;

    // Safety: `cred` is properly sized and aligned for `SO_PEERCRED`.
    let rc = unsafe {
        libc::getsockopt(
            raw_fd,
            libc::SOL_SOCKET,
            libc::SO_PEERCRED,
            (&mut cred as *mut libc::ucred).cast(),
            &mut len,
        )
    };
    if rc != 0 {
        return Err(AuthError::Os {
            op: "getsockopt(SO_PEERCRED)",
            source: io::Error::last_os_error(),
        });
    }
    if (len as usize) < std::mem::size_of::<libc::ucred>() {
        return Err(AuthError::Os {
            op: "getsockopt(SO_PEERCRED)",
            source: io::Error::new(io::ErrorKind::InvalidData, "short ucred returned by kernel"),
        });
    }

    let supp_gids = query_peer_groups_with_initial_cap(raw_fd, 64)?;
    Ok((cred.pid, cred.uid, cred.gid, supp_gids))
}

fn query_peer_groups_with_initial_cap(
    raw_fd: RawFd,
    initial_cap: usize,
) -> Result<Vec<u32>, AuthError> {
    let gid_size = std::mem::size_of::<libc::gid_t>();
    let mut cap = initial_cap.clamp(1, MAX_PEER_GROUPS);

    for _ in 0..8 {
        let mut gids = vec![0 as libc::gid_t; cap];
        let mut optlen = (gids.len() * gid_size) as libc::socklen_t;

        // Safety: `gids` buffer is valid for `optlen` bytes.
        let rc = unsafe {
            libc::getsockopt(
                raw_fd,
                libc::SOL_SOCKET,
                libc::SO_PEERGROUPS,
                gids.as_mut_ptr().cast(),
                &mut optlen,
            )
        };
        if rc == 0 {
            let count = (optlen as usize) / gid_size;
            gids.truncate(count.min(gids.len()));
            return Ok(gids);
        }

        let err = io::Error::last_os_error();
        if err.raw_os_error() == Some(libc::ERANGE) {
            let needed = (optlen as usize).div_ceil(gid_size);
            let next_cap = needed.max(cap.saturating_mul(2));
            if next_cap > MAX_PEER_GROUPS || next_cap <= cap {
                return Err(AuthError::Os {
                    op: "getsockopt(SO_PEERGROUPS)",
                    source: err,
                });
            }
            cap = next_cap;
            continue;
        }

        return Err(AuthError::Os {
            op: "getsockopt(SO_PEERGROUPS)",
            source: err,
        });
    }

    Err(AuthError::Os {
        op: "getsockopt(SO_PEERGROUPS)",
        source: io::Error::from_raw_os_error(libc::ERANGE),
    })
}

/// Authenticate a connected Unix domain socket peer using kernel `SO_PEERCRED`
/// and `SO_PEERGROUPS`, classifying it against `policy` before any bytes are
/// read from the socket.
pub fn authenticate_peer(raw_fd: RawFd, policy: &GroupPolicy) -> Result<PeerAuth, AuthError> {
    let (pid, uid, gid, supp_gids) = peer_credentials(raw_fd)?;
    classify_credentials(pid, uid, gid, &supp_gids, policy)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::io::AsRawFd;
    use std::os::unix::net::UnixStream;

    fn current_process_supp_gids() -> Vec<u32> {
        let n = unsafe { libc::getgroups(0, std::ptr::null_mut()) };
        if n <= 0 {
            return Vec::new();
        }
        let mut gids = vec![0 as libc::gid_t; n as usize];
        let got = unsafe { libc::getgroups(n, gids.as_mut_ptr()) };
        assert!(got >= 0);
        gids.truncate(got as usize);
        gids
    }

    #[test]
    fn classify_credentials_two_persona_matrix() {
        let policy = GroupPolicy::with_mon_gid(Some(901));

        // 1. Root (UID 0) is always Admin even with empty policy and unrelated groups.
        let root_no_policy = classify_credentials(10, 0, 0, &[], &GroupPolicy::default()).unwrap();
        assert_eq!(root_no_policy.persona, PeerPersona::Admin);
        assert!(root_no_policy.persona.is_admin());
        assert!(root_no_policy.persona.can_observe());
        let root_with_policy = classify_credentials(11, 0, 500, &[600], &policy).unwrap();
        assert_eq!(root_with_policy.persona, PeerPersona::Admin);

        // 2. Primary GID == mon_gid -> Observer (cannot mutate).
        let prim_mon = classify_credentials(14, 1000, 901, &[], &policy).unwrap();
        assert_eq!(
            prim_mon,
            PeerAuth {
                pid: 14,
                uid: 1000,
                gid: 901,
                persona: PeerPersona::Observer,
            }
        );
        assert!(!prim_mon.persona.is_admin());
        assert!(prim_mon.persona.can_observe());

        // 3. Supplementary GID contains mon_gid -> Observer.
        let supp_mon = classify_credentials(15, 1000, 1000, &[20, 901], &policy).unwrap();
        assert_eq!(supp_mon.persona, PeerPersona::Observer);

        // 4. Non-root with unrelated groups (even gid 0) is rejected.
        let err = classify_credentials(19, 1000, 0, &[10, 20, 30], &policy).unwrap_err();
        assert!(err.is_permission_denied());
        assert!(matches!(
            err,
            AuthError::PermissionDenied {
                pid: 19,
                uid: 1000,
                gid: 0
            }
        ));
        assert!(err.to_string().contains("permission denied"));

        // 5. Missing mon_gid in policy rejects all non-root peers.
        let err_empty =
            classify_credentials(20, 1000, 901, &[901], &GroupPolicy::default()).unwrap_err();
        assert!(err_empty.is_permission_denied());
    }

    #[test]
    fn live_unix_stream_pair_so_peercred_and_so_peergroups() {
        let (a, _b) = UnixStream::pair().expect("UnixStream::pair");
        let fd = a.as_raw_fd();

        let expected_pid = std::process::id() as i32;
        let expected_uid = unsafe { libc::geteuid() };
        let expected_gid = unsafe { libc::getegid() };
        let expected_supp = current_process_supp_gids();

        let (pid, uid, gid, mut supp) = peer_credentials(fd).expect("peer_credentials");
        assert_eq!(pid, expected_pid);
        assert_eq!(uid, expected_uid);
        assert_eq!(gid, expected_gid);

        let mut expected_sorted = expected_supp.clone();
        supp.sort_unstable();
        expected_sorted.sort_unstable();
        assert_eq!(supp, expected_sorted);

        // Exercise ERANGE growth path with initial_cap = 1 when supplementary groups exist.
        let mut grown = query_peer_groups_with_initial_cap(fd, 1).expect("ERANGE growth");
        grown.sort_unstable();
        assert_eq!(grown, expected_sorted);

        // Authenticate against policies constructed from our real live UID/GID/supplementary GIDs.
        if expected_uid == 0 {
            let auth = authenticate_peer(fd, &GroupPolicy::default()).unwrap();
            assert_eq!(auth.persona, PeerPersona::Admin);
        } else {
            let mon_policy = GroupPolicy::with_mon_gid(Some(expected_gid));
            assert_eq!(
                authenticate_peer(fd, &mon_policy).unwrap().persona,
                PeerPersona::Observer
            );

            // Pick a supplementary GID distinct from primary GID if one exists.
            if let Some(&distinct_sg) = expected_supp.iter().find(|&&g| g != expected_gid) {
                assert_eq!(
                    authenticate_peer(fd, &GroupPolicy::with_mon_gid(Some(distinct_sg)))
                        .unwrap()
                        .persona,
                    PeerPersona::Observer
                );
            }

            // Pick an unused GID not in {expected_gid} U expected_supp -> PermissionDenied.
            let mut unused = 4_000_000_000u32;
            while unused == expected_gid || expected_supp.contains(&unused) {
                unused += 1;
            }
            let deny_err =
                authenticate_peer(fd, &GroupPolicy::with_mon_gid(Some(unused))).unwrap_err();
            assert!(matches!(
                deny_err,
                AuthError::PermissionDenied {
                    pid: p,
                    uid: u,
                    gid: g
                } if p == expected_pid && u == expected_uid && g == expected_gid
            ));
        }

        // Invalid fd returns AuthError::Os rather than panicking.
        let bad_err = authenticate_peer(-1, &GroupPolicy::default()).unwrap_err();
        assert!(!bad_err.is_permission_denied());
        assert!(matches!(bad_err, AuthError::Os { .. }));
    }

    #[test]
    fn live_unix_listener_accept_so_peercred() {
        use std::os::unix::net::UnixListener;

        let sock_path = std::env::temp_dir().join(format!(
            "ferraid_peer_auth_accept_{}.sock",
            std::process::id()
        ));
        let _ = std::fs::remove_file(&sock_path);
        let listener = UnixListener::bind(&sock_path).expect("bind UnixListener");
        let client = UnixStream::connect(&sock_path).expect("connect client");
        let (server_stream, _) = listener.accept().expect("accept peer");

        let expected_uid = unsafe { libc::geteuid() };
        let expected_gid = unsafe { libc::getegid() };
        let policy = GroupPolicy::with_mon_gid(Some(expected_gid));
        let auth = authenticate_peer(server_stream.as_raw_fd(), &policy).unwrap();
        assert_eq!(auth.pid, std::process::id() as i32);
        assert_eq!(auth.uid, expected_uid);
        assert_eq!(auth.gid, expected_gid);
        assert_eq!(
            auth.persona,
            if expected_uid == 0 {
                PeerPersona::Admin
            } else {
                PeerPersona::Observer
            }
        );

        drop(client);
        drop(server_stream);
        drop(listener);
        let _ = std::fs::remove_file(&sock_path);
    }

    #[test]
    fn system_group_lookup_works_without_panicking() {
        // `root` group (gid 0) is present on Linux; nonexistent group returns None.
        assert_eq!(lookup_group_gid("root"), Some(0));
        assert_eq!(
            lookup_group_gid("ferraid_definitely_no_such_group_999"),
            None
        );
        let _ = GroupPolicy::from_system();
    }
}
