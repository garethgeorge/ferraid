//! Kernel-enforced `SO_PEERCRED` + `SO_PEERGROUPS` Unix socket peer
//! authentication for Ring-1 (`ReadOnly`) and Ring-2/Ring-3 (`Admin`) access
//! (Design 02 §3.1).

use std::ffi::CString;
use std::fmt;
use std::io;
use std::os::unix::io::RawFd;

use serde::{Deserialize, Serialize};

/// Linux group granting Ring-2 online pool administration (and Ring-3 when
/// `ferraid-admin.socket` is enabled).
pub const ADMIN_GROUP_NAME: &str = "ferraid";

/// Linux group granting Ring-1 read-only observability across live and stopped
/// pools.
pub const MON_GROUP_NAME: &str = "ferraid-mon";

/// Linux `NGROUPS_MAX` upper bound for `SO_PEERGROUPS` retry safety.
const MAX_PEER_GROUPS: usize = 65_536;

/// Maximum scratch buffer size for `getgrnam_r` `ERANGE` retries (1 MiB).
const MAX_GETGRNAM_BUF: usize = 1 << 20;

/// Authorization ring assigned to an authenticated UDS peer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PeerRole {
    ReadOnly,
    Admin,
}

/// Verified kernel credentials and resolved authorization role of a UDS peer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PeerAuth {
    pub pid: i32,
    pub uid: u32,
    pub gid: u32,
    pub role: PeerRole,
}

/// Resolved host GIDs for `ferraid` (`Admin`) and `ferraid-mon` (`ReadOnly`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct GroupPolicy {
    pub admin_gid: Option<u32>,
    pub mon_gid: Option<u32>,
}

impl GroupPolicy {
    /// Resolve `ferraid` and `ferraid-mon` group IDs from the local system
    /// group database via thread-safe `getgrnam_r(3)`.
    pub fn from_system() -> Self {
        Self {
            admin_gid: lookup_group_gid(ADMIN_GROUP_NAME),
            mon_gid: lookup_group_gid(MON_GROUP_NAME),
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
                 must be root or in '{ADMIN_GROUP_NAME}' / '{MON_GROUP_NAME}' group"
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
/// - `uid == 0` OR `policy.admin_gid` in `{gid} ∪ supp_gids` -> [`PeerRole::Admin`]
/// - else `policy.mon_gid` in `{gid} ∪ supp_gids` -> [`PeerRole::ReadOnly`]
/// - else -> `Err(AuthError::PermissionDenied { pid, uid, gid })`
pub fn classify_credentials(
    pid: i32,
    uid: u32,
    gid: u32,
    supp_gids: &[u32],
    policy: &GroupPolicy,
) -> Result<PeerAuth, AuthError> {
    let in_group = |target: Option<u32>| -> bool {
        let Some(target_gid) = target else {
            return false;
        };
        gid == target_gid || supp_gids.contains(&target_gid)
    };

    let role = if uid == 0 || in_group(policy.admin_gid) {
        PeerRole::Admin
    } else if in_group(policy.mon_gid) {
        PeerRole::ReadOnly
    } else {
        return Err(AuthError::PermissionDenied { pid, uid, gid });
    };

    Ok(PeerAuth {
        pid,
        uid,
        gid,
        role,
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
    fn classify_credentials_complete_authorization_matrix() {
        let policy = GroupPolicy {
            admin_gid: Some(900),
            mon_gid: Some(901),
        };

        // 1. Root (UID 0) is always Admin even with empty policy and unrelated groups.
        let root_no_policy = classify_credentials(10, 0, 0, &[], &GroupPolicy::default()).unwrap();
        assert_eq!(root_no_policy.role, PeerRole::Admin);
        let root_with_policy = classify_credentials(11, 0, 500, &[600], &policy).unwrap();
        assert_eq!(root_with_policy.role, PeerRole::Admin);

        // 2. Primary GID == admin_gid -> Admin.
        let prim_admin = classify_credentials(12, 1000, 900, &[], &policy).unwrap();
        assert_eq!(
            prim_admin,
            PeerAuth {
                pid: 12,
                uid: 1000,
                gid: 900,
                role: PeerRole::Admin,
            }
        );

        // 3. Supplementary GID contains admin_gid -> Admin.
        let supp_admin = classify_credentials(13, 1000, 1000, &[10, 900, 42], &policy).unwrap();
        assert_eq!(supp_admin.role, PeerRole::Admin);

        // 4. Primary GID == mon_gid -> ReadOnly.
        let prim_mon = classify_credentials(14, 1000, 901, &[], &policy).unwrap();
        assert_eq!(prim_mon.role, PeerRole::ReadOnly);

        // 5. Supplementary GID contains mon_gid -> ReadOnly.
        let supp_mon = classify_credentials(15, 1000, 1000, &[20, 901], &policy).unwrap();
        assert_eq!(supp_mon.role, PeerRole::ReadOnly);

        // 6. Both admin_gid and mon_gid present -> promotes to Admin in every combination.
        assert_eq!(
            classify_credentials(16, 1000, 901, &[900], &policy)
                .unwrap()
                .role,
            PeerRole::Admin
        );
        assert_eq!(
            classify_credentials(17, 1000, 900, &[901], &policy)
                .unwrap()
                .role,
            PeerRole::Admin
        );
        assert_eq!(
            classify_credentials(18, 1000, 1000, &[901, 900], &policy)
                .unwrap()
                .role,
            PeerRole::Admin
        );

        // 7. Unrelated UID and GIDs rejected with PermissionDenied carrying (pid, uid, gid).
        let err = classify_credentials(19, 1000, 1000, &[10, 20, 30], &policy).unwrap_err();
        assert!(err.is_permission_denied());
        assert!(matches!(
            err,
            AuthError::PermissionDenied {
                pid: 19,
                uid: 1000,
                gid: 1000
            }
        ));
        assert!(err.to_string().contains("permission denied"));

        // 8. Missing groups in policy rejects non-root peers.
        let err_empty =
            classify_credentials(20, 1000, 900, &[901], &GroupPolicy::default()).unwrap_err();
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
            assert_eq!(auth.role, PeerRole::Admin);
        } else {
            let admin_policy = GroupPolicy {
                admin_gid: Some(expected_gid),
                mon_gid: None,
            };
            assert_eq!(
                authenticate_peer(fd, &admin_policy).unwrap().role,
                PeerRole::Admin
            );

            let mon_policy = GroupPolicy {
                admin_gid: None,
                mon_gid: Some(expected_gid),
            };
            assert_eq!(
                authenticate_peer(fd, &mon_policy).unwrap().role,
                PeerRole::ReadOnly
            );

            // Pick a supplementary GID distinct from primary GID if one exists.
            if let Some(&distinct_sg) = expected_supp.iter().find(|&&g| g != expected_gid) {
                assert_eq!(
                    authenticate_peer(
                        fd,
                        &GroupPolicy {
                            admin_gid: Some(distinct_sg),
                            mon_gid: None,
                        },
                    )
                    .unwrap()
                    .role,
                    PeerRole::Admin
                );
                assert_eq!(
                    authenticate_peer(
                        fd,
                        &GroupPolicy {
                            admin_gid: None,
                            mon_gid: Some(distinct_sg),
                        },
                    )
                    .unwrap()
                    .role,
                    PeerRole::ReadOnly
                );
            }

            // Pick unused GIDs not in {expected_gid} U expected_supp -> PermissionDenied.
            let mut unused = 4_000_000_000u32;
            while unused == expected_gid || expected_supp.contains(&unused) {
                unused += 1;
            }
            let deny_err = authenticate_peer(
                fd,
                &GroupPolicy {
                    admin_gid: Some(unused),
                    mon_gid: Some(unused + 1),
                },
            )
            .unwrap_err();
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
        let policy = GroupPolicy {
            admin_gid: Some(expected_gid),
            mon_gid: None,
        };
        let auth = authenticate_peer(server_stream.as_raw_fd(), &policy).unwrap();
        assert_eq!(auth.pid, std::process::id() as i32);
        assert_eq!(auth.uid, expected_uid);
        assert_eq!(auth.gid, expected_gid);
        assert_eq!(auth.role, PeerRole::Admin);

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
