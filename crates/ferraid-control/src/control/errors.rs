//! Typed `downcast_ref`-only error classification for CLI exit codes,
//! machine-readable `--json` error envelopes, and RPC wire error codes.
//!
//! Zero substring or message-text inspection: every classification walks
//! [`anyhow::Error::chain`] and matches concrete error types via
//! `downcast_ref`. Enforced across `ferraid-proto`, `ferraid-datapath`,
//! `ferraid-control`, and `ferraid-cli` by the
//! `no_error_string_matching_in_production` unit test.

use std::fmt;
use std::io;

use ferraid_core::array::ArrayError;
use ferraid_core::config_store::ConfigStoreError;
use ferraid_core::meta::MetaError;
use ferraid_datapath::coordinator::CoordRpcError;
use ferraid_datapath::disk::assemble::{
    AssembleError, MISSING_MEMBERS_HARD_RESOLUTION, MissingMember,
};
use ferraid_datapath::disk::device::BackingOpenError;
use ferraid_datapath::disk::identity_bind::BindError;
use ferraid_datapath::disk::planner::PlanError;
use ferraid_datapath::disk::pool_lock::PoolLockedError;
use ferraid_datapath::disk::select::PoolSelectError;
use ferraid_proto::rpc::{ConflictReason, RpcErrorCode};
use serde::{Deserialize, Serialize};

use crate::control::ipc::{IpcBindError, RpcClientError};
use crate::control::pool_service::LocalPoolAccessDenied;

/// Typed CLI error carrying an exact [`ExitClass`] and optional structured
/// [`ConflictReason`].
#[derive(Debug, Clone)]
pub struct CliExitError {
    pub code: ExitClass,
    pub message: String,
    pub conflict: Option<ConflictReason>,
}

impl CliExitError {
    pub fn conflict(message: impl Into<String>, reason: Option<ConflictReason>) -> Self {
        Self {
            code: ExitClass::Conflict,
            message: message.into(),
            conflict: reason,
        }
    }

    pub fn error(message: impl Into<String>) -> Self {
        Self {
            code: ExitClass::Error,
            message: message.into(),
            conflict: None,
        }
    }
}

impl fmt::Display for CliExitError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for CliExitError {}

/// Canonical CLI exit-code class shared across all `ferraid` subcommands.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[repr(u8)]
pub enum ExitClass {
    /// Exit code `0`: healthy / success.
    Ok = 0,
    /// Exit code `1`: error / usage / permission denied / not found / I/O failure.
    Error = 1,
    /// Exit code `2`: needs operator attention (`status`).
    Attention = 2,
    /// Exit code `3`: busy / conflict (mounted vdevs, lock contention, stale
    /// plan, unimported foreign pool, already running).
    Conflict = 3,
}

impl ExitClass {
    /// Numeric process exit code (`0`, `1`, `2`, or `3`).
    pub const fn code(self) -> u8 {
        self as u8
    }
}

/// Machine-readable error envelope derived strictly from typed downcasting.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StructuredError {
    /// Stable `snake_case` error code (matches [`RpcErrorCode::as_str`] plus
    /// transport-specific codes `"frame_too_large"`, `"disconnected"`,
    /// `"not_running"`, `"timeout"`, `"protocol_error"`).
    pub code: String,
    /// Human-readable formatted error chain (`format!("{err:#}")`).
    pub message: String,
    /// Structured conflict detail when `exit_class == ExitClass::Conflict`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub conflict: Option<ConflictReason>,
    /// Machine-readable sub-reason (e.g. `"missing_members"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    /// Pool name associated with a structured error (e.g. `"missing_members"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pool: Option<String>,
    /// All missing `MemberState::Ok` pool members when `reason == "missing_members"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub missing_members: Option<Vec<MissingMember>>,
    /// CLI override flag when a missing-member refusal is overridable (`"--allow-missing-disks"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub override_flag: Option<String>,
    /// Resolution guidance when a missing-member refusal is hard-refused (non-overridable).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub resolution: Option<String>,
}

/// Complete typed classification of an [`anyhow::Error`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ClassifiedError {
    pub exit_class: ExitClass,
    pub rpc_code: RpcErrorCode,
    pub error: StructuredError,
}

impl ClassifiedError {
    /// Numeric CLI exit code corresponding to [`Self::exit_class`].
    pub const fn exit_code(&self) -> u8 {
        self.exit_class.code()
    }
}

/// Map an [`RpcErrorCode`] to its canonical [`ExitClass`].
pub(crate) const fn exit_class_for_rpc_code(code: RpcErrorCode) -> ExitClass {
    match code {
        RpcErrorCode::Conflict | RpcErrorCode::AlreadyRunning => ExitClass::Conflict,
        RpcErrorCode::InvalidRequest
        | RpcErrorCode::PermissionDenied
        | RpcErrorCode::UnsupportedVersion
        | RpcErrorCode::NotFound
        | RpcErrorCode::InvalidState
        | RpcErrorCode::IoError
        | RpcErrorCode::Internal => ExitClass::Error,
    }
}

fn classified(
    exit_class: ExitClass,
    rpc_code: RpcErrorCode,
    code: impl Into<String>,
    message: String,
    conflict: Option<ConflictReason>,
) -> ClassifiedError {
    ClassifiedError {
        exit_class,
        rpc_code,
        error: StructuredError {
            code: code.into(),
            message,
            conflict,
            reason: None,
            pool: None,
            missing_members: None,
            override_flag: None,
            resolution: None,
        },
    }
}

/// Map one concrete domain or transport error cause to
/// `(rpc_code, optional_code_override, optional_conflict_reason)`.
///
/// [`ExitClass`] is derived uniformly via [`exit_class_for_rpc_code`].
fn classify_cause(
    cause: &(dyn std::error::Error + 'static),
) -> Option<(RpcErrorCode, Option<&'static str>, Option<ConflictReason>)> {
    if let Some(locked) = cause.downcast_ref::<PoolLockedError>() {
        return Some((
            RpcErrorCode::Conflict,
            None,
            Some(ConflictReason::PoolLocked {
                holder_pid: locked.holder_pid,
            }),
        ));
    }

    if let Some(bind_err) = cause.downcast_ref::<IpcBindError>() {
        return Some(match bind_err {
            IpcBindError::AlreadyServed { .. } => (RpcErrorCode::AlreadyRunning, None, None),
            IpcBindError::NotASocket { .. } => (RpcErrorCode::InvalidState, None, None),
        });
    }

    if let Some(coord_err) = cause.downcast_ref::<CoordRpcError>() {
        return Some(match coord_err {
            CoordRpcError::Conflict(reason) => (RpcErrorCode::Conflict, None, Some(reason.clone())),
            CoordRpcError::Error { code, .. } => (*code, None, None),
        });
    }

    if cause.downcast_ref::<LocalPoolAccessDenied>().is_some() {
        return Some((RpcErrorCode::PermissionDenied, None, None));
    }

    if let Some(rpc_err) = cause.downcast_ref::<RpcClientError>() {
        return Some(match rpc_err {
            RpcClientError::Rpc { code, .. } => (*code, None, None),
            RpcClientError::Conflict(reason) => {
                (RpcErrorCode::Conflict, None, Some(reason.clone()))
            }
            RpcClientError::FrameTooLarge { .. } => {
                (RpcErrorCode::InvalidRequest, Some("frame_too_large"), None)
            }
            RpcClientError::Disconnected => (RpcErrorCode::IoError, Some("disconnected"), None),
            RpcClientError::PermissionDenied { .. } => (RpcErrorCode::PermissionDenied, None, None),
            RpcClientError::NotRunning { .. } => {
                (RpcErrorCode::NotFound, Some("not_running"), None)
            }
            RpcClientError::Timeout => (RpcErrorCode::IoError, Some("timeout"), None),
            RpcClientError::Protocol(_) => {
                (RpcErrorCode::InvalidRequest, Some("protocol_error"), None)
            }
            RpcClientError::Io(_) => (RpcErrorCode::IoError, None, None),
        });
    }

    if let Some(asm_err) = cause.downcast_ref::<AssembleError>() {
        return Some(match asm_err {
            AssembleError::LockContention(BackingOpenError::KernelExclusiveBusy { .. }) => {
                (RpcErrorCode::Conflict, None, None)
            }
            AssembleError::LockContention(_) => (
                RpcErrorCode::Conflict,
                None,
                Some(ConflictReason::PoolLocked { holder_pid: None }),
            ),
            AssembleError::ForeignPool { pool_guid, .. } => (
                RpcErrorCode::Conflict,
                None,
                Some(ConflictReason::ForeignPoolNotImported {
                    pool_guid: *pool_guid,
                }),
            ),
            AssembleError::ConfigDrift { .. } | AssembleError::DeviceDrift { .. } => {
                (RpcErrorCode::Conflict, None, None)
            }
            AssembleError::NoConfigReplicas { .. } => (RpcErrorCode::NotFound, None, None),
            AssembleError::CorruptConfig { .. }
            | AssembleError::IdentityBindFailed { .. }
            | AssembleError::MissingMembers { .. }
            | AssembleError::InvalidMemberBacking { .. } => {
                (RpcErrorCode::InvalidState, None, None)
            }
        });
    }

    if let Some(open_err) = cause.downcast_ref::<BackingOpenError>() {
        return Some(match open_err {
            BackingOpenError::FlockContention { .. } => (
                RpcErrorCode::Conflict,
                None,
                Some(ConflictReason::PoolLocked { holder_pid: None }),
            ),
            BackingOpenError::KernelExclusiveBusy { .. }
            | BackingOpenError::DeviceChanged { .. } => (RpcErrorCode::Conflict, None, None),
            BackingOpenError::PermissionDenied { .. } => {
                (RpcErrorCode::PermissionDenied, None, None)
            }
            BackingOpenError::NotFound { .. } => (RpcErrorCode::NotFound, None, None),
            BackingOpenError::NotBlockOrFile { .. } => (RpcErrorCode::InvalidRequest, None, None),
            BackingOpenError::Io { .. } => (RpcErrorCode::IoError, None, None),
        });
    }

    if let Some(sel_err) = cause.downcast_ref::<PoolSelectError>() {
        return Some(match sel_err {
            PoolSelectError::NotFound(_) => (RpcErrorCode::NotFound, None, None),
            PoolSelectError::Ambiguous(_) => (RpcErrorCode::InvalidRequest, None, None),
            PoolSelectError::ForeignPool { pool_guid, .. } => (
                RpcErrorCode::Conflict,
                None,
                Some(ConflictReason::ForeignPoolNotImported {
                    pool_guid: *pool_guid,
                }),
            ),
            PoolSelectError::Corrupt(_) => (RpcErrorCode::InvalidState, None, None),
        });
    }

    if let Some(plan_err) = cause.downcast_ref::<PlanError>() {
        return Some(match plan_err {
            PlanError::StalePlan(reason) => (RpcErrorCode::Conflict, None, Some(reason.clone())),
            PlanError::MissingConfirmation(_) | PlanError::InvalidAction(_) => {
                (RpcErrorCode::InvalidRequest, None, None)
            }
            PlanError::PreFlightFailed(_) | PlanError::ForeignMember { .. } => {
                (RpcErrorCode::InvalidState, None, None)
            }
        });
    }

    if cause.downcast_ref::<BindError>().is_some() {
        return Some((RpcErrorCode::InvalidState, None, None));
    }

    if let Some(cfg_err) = cause.downcast_ref::<ConfigStoreError>() {
        let rpc_code = match cfg_err {
            ConfigStoreError::Dev(_) => RpcErrorCode::IoError,
            ConfigStoreError::Invalid(_) => RpcErrorCode::InvalidRequest,
            ConfigStoreError::NoValidConfig => RpcErrorCode::NotFound,
            ConfigStoreError::Diverged { .. }
            | ConfigStoreError::LineageDiverged { .. }
            | ConfigStoreError::CounterOverflow
            | ConfigStoreError::ReplicaTooSmall { .. } => RpcErrorCode::InvalidState,
        };
        return Some((rpc_code, None, None));
    }

    if let Some(arr_err) = cause.downcast_ref::<ArrayError>() {
        let rpc_code = match arr_err {
            ArrayError::InvalidRequest | ArrayError::Geometry(_) => RpcErrorCode::InvalidRequest,
            ArrayError::NoSuchDevice => RpcErrorCode::NotFound,
            ArrayError::Dev(_) | ArrayError::Intent(_) => RpcErrorCode::IoError,
            ArrayError::Cancelled => RpcErrorCode::InvalidState,
            ArrayError::Parity(_) => RpcErrorCode::Internal,
        };
        return Some((rpc_code, None, None));
    }

    if cause.downcast_ref::<MetaError>().is_some() {
        return Some((RpcErrorCode::InvalidRequest, None, None));
    }

    None
}

/// Classify any [`anyhow::Error`] strictly by walking [`anyhow::Error::chain`]
/// with `downcast_ref` (zero error-string matching).
pub fn classify_error(err: &anyhow::Error) -> ClassifiedError {
    let message = format!("{err:#}");

    // Pass 1: match concrete Ferraid domain / transport errors outermost-first.
    // Note: `BootError` intentionally passes through to `BootError::source()`
    // so the wrapped lower-crate error (`AssembleError`, `BackingOpenError`,
    // `PoolSelectError`, `ConfigStoreError`, `ArrayError`, ...) is classified
    // directly.
    for cause in err.chain() {
        if let Some(exit) = cause.downcast_ref::<CliExitError>() {
            let exit_class = exit.code;
            let rpc_code = if exit_class == ExitClass::Conflict {
                RpcErrorCode::Conflict
            } else {
                RpcErrorCode::Internal
            };
            return classified(
                exit_class,
                rpc_code,
                rpc_code.as_str(),
                message,
                exit.conflict.clone(),
            );
        }

        if let Some((rpc_code, code_override, conflict)) = classify_cause(cause) {
            let mut out = classified(
                exit_class_for_rpc_code(rpc_code),
                rpc_code,
                code_override.unwrap_or(rpc_code.as_str()),
                message,
                conflict,
            );
            if let Some(AssembleError::MissingMembers {
                pool,
                missing,
                overridable,
                ..
            }) = cause.downcast_ref::<AssembleError>()
            {
                out.error.reason = Some("missing_members".to_string());
                out.error.pool = Some(pool.clone());
                out.error.missing_members = Some(missing.clone());
                if *overridable {
                    out.error.override_flag = Some("--allow-missing-disks".to_string());
                } else {
                    out.error.resolution = Some(MISSING_MEMBERS_HARD_RESOLUTION.to_string());
                }
            }
            return out;
        }
    }

    // Pass 2: fallback to raw `std::io::Error` if no domain error was present.
    for cause in err.chain() {
        if let Some(ioe) = cause.downcast_ref::<io::Error>() {
            let rpc_code = match ioe.kind() {
                io::ErrorKind::PermissionDenied => RpcErrorCode::PermissionDenied,
                io::ErrorKind::NotFound => RpcErrorCode::NotFound,
                _ => RpcErrorCode::IoError,
            };
            return classified(
                exit_class_for_rpc_code(rpc_code),
                rpc_code,
                rpc_code.as_str(),
                message,
                None,
            );
        }
    }

    classified(
        ExitClass::Error,
        RpcErrorCode::Internal,
        RpcErrorCode::Internal.as_str(),
        message,
        None,
    )
}

/// Map any [`anyhow::Error`] to an [`RpcErrorCode`] strictly via `downcast_ref`.
pub(crate) fn classify_error_code(err: &anyhow::Error) -> RpcErrorCode {
    classify_error(err).rpc_code
}

/// Classify any [`anyhow::Error`] into its numeric CLI exit code strictly via
/// `downcast_ref`.
pub fn classify_error_exit(err: &anyhow::Error) -> u8 {
    classify_error(err).exit_code()
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::path::{Path, PathBuf};

    use ferraid_core::blockdev::DevError;
    use ferraid_core::meta::Guid;
    use ferraid_datapath::coordinator::{BootError, BootPhase};

    use super::*;
    use crate::control::ipc::MAX_FRAME_BYTES;

    #[test]
    fn classify_every_rpc_error_code_variant() {
        let cases = [
            (
                RpcErrorCode::InvalidRequest,
                ExitClass::Error,
                "invalid_request",
            ),
            (
                RpcErrorCode::PermissionDenied,
                ExitClass::Error,
                "permission_denied",
            ),
            (
                RpcErrorCode::UnsupportedVersion,
                ExitClass::Error,
                "unsupported_version",
            ),
            (RpcErrorCode::NotFound, ExitClass::Error, "not_found"),
            (
                RpcErrorCode::AlreadyRunning,
                ExitClass::Conflict,
                "already_running",
            ),
            (RpcErrorCode::Conflict, ExitClass::Conflict, "conflict"),
            (
                RpcErrorCode::InvalidState,
                ExitClass::Error,
                "invalid_state",
            ),
            (RpcErrorCode::IoError, ExitClass::Error, "io_error"),
            (RpcErrorCode::Internal, ExitClass::Error, "internal"),
        ];

        for (code, expected_exit, expected_str) in cases {
            let rpc_err: anyhow::Error = RpcClientError::Rpc {
                code,
                message: format!("detail for {code}"),
            }
            .into();
            let c = classify_error(&rpc_err);
            assert_eq!(c.exit_class, expected_exit, "RpcClientError({code:?})");
            assert_eq!(c.rpc_code, code);
            assert_eq!(c.error.code, expected_str);
            assert_eq!(classify_error_code(&rpc_err), code);

            let coord_err: anyhow::Error = CoordRpcError::Error {
                code,
                message: format!("coord detail for {code}"),
            }
            .into();
            let cc = classify_error(&coord_err);
            assert_eq!(cc.exit_class, expected_exit, "CoordRpcError({code:?})");
            assert_eq!(cc.rpc_code, code);
            assert_eq!(cc.error.code, expected_str);
        }
    }

    #[test]
    fn classify_backing_open_error_variants() {
        let flock: anyhow::Error = BackingOpenError::FlockContention {
            path: PathBuf::from("/dev/sda"),
        }
        .into();
        let c = classify_error(&flock);
        assert_eq!(c.exit_class, ExitClass::Conflict);
        assert_eq!(c.rpc_code, RpcErrorCode::Conflict);
        assert_eq!(c.error.code, "conflict");
        assert_eq!(
            c.error.conflict,
            Some(ConflictReason::PoolLocked { holder_pid: None })
        );

        let ebusy: anyhow::Error = BackingOpenError::KernelExclusiveBusy {
            path: PathBuf::from("/dev/sdb"),
        }
        .into();
        let ce = classify_error(&ebusy);
        assert_eq!(ce.exit_class, ExitClass::Conflict);
        assert_eq!(ce.error.conflict, None);

        let changed: anyhow::Error = BackingOpenError::DeviceChanged {
            path: PathBuf::from("/dev/sdc"),
            detail: "rdev changed".into(),
        }
        .into();
        assert_eq!(classify_error(&changed).exit_class, ExitClass::Conflict);

        let perm: anyhow::Error = BackingOpenError::PermissionDenied {
            path: PathBuf::from("/dev/sdd"),
            source: io::Error::from(io::ErrorKind::PermissionDenied),
        }
        .into();
        let cp = classify_error(&perm);
        assert_eq!(cp.exit_class, ExitClass::Error);
        assert_eq!(cp.rpc_code, RpcErrorCode::PermissionDenied);
        assert_eq!(cp.error.code, "permission_denied");

        let missing: anyhow::Error = BackingOpenError::NotFound {
            path: PathBuf::from("/dev/sde"),
            source: io::Error::from(io::ErrorKind::NotFound),
        }
        .into();
        assert_eq!(classify_error_code(&missing), RpcErrorCode::NotFound);

        let bad_kind: anyhow::Error = BackingOpenError::NotBlockOrFile {
            path: PathBuf::from("/tmp/fifo"),
        }
        .into();
        assert_eq!(classify_error_code(&bad_kind), RpcErrorCode::InvalidRequest);

        let io_err: anyhow::Error = BackingOpenError::Io {
            path: PathBuf::from("/dev/sdf"),
            op: "open",
            source: io::Error::from_raw_os_error(libc::EIO),
        }
        .into();
        assert_eq!(classify_error_code(&io_err), RpcErrorCode::IoError);
    }

    #[test]
    fn classify_pool_select_assemble_plan_and_ipc_errors() {
        let guid = Guid([0x42; 16]);

        // PoolSelectError
        assert_eq!(
            classify_error_code(&PoolSelectError::NotFound("none".into()).into()),
            RpcErrorCode::NotFound
        );
        assert_eq!(
            classify_error_code(&PoolSelectError::Ambiguous("two".into()).into()),
            RpcErrorCode::InvalidRequest
        );
        assert_eq!(
            classify_error_code(&PoolSelectError::Corrupt("bad".into()).into()),
            RpcErrorCode::InvalidState
        );
        let sel_foreign = classify_error(
            &PoolSelectError::ForeignPool {
                pool_name: "nomad".into(),
                pool_guid: guid,
                detail: "foreign".into(),
            }
            .into(),
        );
        assert_eq!(sel_foreign.exit_class, ExitClass::Conflict);
        assert_eq!(
            sel_foreign.error.conflict,
            Some(ConflictReason::ForeignPoolNotImported { pool_guid: guid })
        );

        // AssembleError
        let asm_lock = classify_error(
            &AssembleError::LockContention(BackingOpenError::FlockContention {
                path: PathBuf::from("/dev/loop0"),
            })
            .into(),
        );
        assert_eq!(asm_lock.exit_class, ExitClass::Conflict);
        assert_eq!(
            asm_lock.error.conflict,
            Some(ConflictReason::PoolLocked { holder_pid: None })
        );

        let asm_foreign = classify_error(
            &AssembleError::ForeignPool {
                pool_name: "nomad".into(),
                pool_guid: guid,
                detail: "foreign".into(),
            }
            .into(),
        );
        assert_eq!(asm_foreign.exit_class, ExitClass::Conflict);
        assert_eq!(
            asm_foreign.error.conflict,
            Some(ConflictReason::ForeignPoolNotImported { pool_guid: guid })
        );

        let asm_drift = classify_error(
            &AssembleError::ConfigDrift {
                pool: "tank".into(),
                phase1_seqno: 1,
                phase2_seqno: 2,
            }
            .into(),
        );
        assert_eq!(asm_drift.exit_class, ExitClass::Conflict);
        assert_eq!(
            classify_error_code(&AssembleError::NoConfigReplicas { detail: "0".into() }.into()),
            RpcErrorCode::NotFound
        );
        let missing_overridable = classify_error(
            &AssembleError::MissingMembers {
                pool: "tank".into(),
                pool_guid: guid,
                missing: vec![MissingMember {
                    label: "data-0".into(),
                    role: ferraid_core::meta::MemberRole::Data,
                    guid,
                    state: ferraid_core::meta::MemberState::Ok,
                    reason: "missing".into(),
                }],
                overridable: true,
            }
            .into(),
        );
        assert_eq!(missing_overridable.rpc_code, RpcErrorCode::InvalidState);
        assert_eq!(
            missing_overridable.error.reason.as_deref(),
            Some("missing_members")
        );
        assert_eq!(missing_overridable.error.pool.as_deref(), Some("tank"));
        assert_eq!(
            missing_overridable.error.override_flag.as_deref(),
            Some("--allow-missing-disks")
        );
        assert_eq!(missing_overridable.error.resolution, None);

        let missing_hard = classify_error(
            &AssembleError::MissingMembers {
                pool: "tank".into(),
                pool_guid: guid,
                missing: vec![MissingMember {
                    label: "parity-0".into(),
                    role: ferraid_core::meta::MemberRole::Parity,
                    guid,
                    state: ferraid_core::meta::MemberState::Ok,
                    reason: "missing".into(),
                }],
                overridable: false,
            }
            .into(),
        );
        assert_eq!(missing_hard.rpc_code, RpcErrorCode::InvalidState);
        assert_eq!(missing_hard.error.override_flag, None);
        assert_eq!(
            missing_hard.error.resolution.as_deref(),
            Some(MISSING_MEMBERS_HARD_RESOLUTION)
        );

        // PlanError
        let stale_reason = ConflictReason::StalePlan {
            expected: "fp1".into(),
            current: "fp2".into(),
        };
        let plan_stale = classify_error(&PlanError::StalePlan(stale_reason.clone()).into());
        assert_eq!(plan_stale.exit_class, ExitClass::Conflict);
        assert_eq!(plan_stale.error.conflict, Some(stale_reason));
        assert_eq!(
            classify_error_code(&PlanError::MissingConfirmation("need --force".into()).into()),
            RpcErrorCode::InvalidRequest
        );
        assert_eq!(
            classify_error_code(&PlanError::PreFlightFailed("not blank".into()).into()),
            RpcErrorCode::InvalidState
        );
        let plan_fm = classify_error(
            &PlanError::ForeignMember {
                device: PathBuf::from("/dev/sda"),
                detail: "has ferraid meta".into(),
            }
            .into(),
        );
        assert_eq!(plan_fm.exit_class, ExitClass::Error);
        assert_eq!(plan_fm.rpc_code, RpcErrorCode::InvalidState);

        // RpcClientError transport variants
        let frame_c = classify_error(
            &RpcClientError::FrameTooLarge {
                limit: MAX_FRAME_BYTES,
            }
            .into(),
        );
        assert_eq!(frame_c.exit_class, ExitClass::Error);
        assert_eq!(frame_c.error.code, "frame_too_large");
        assert_eq!(frame_c.rpc_code, RpcErrorCode::InvalidRequest);

        assert_eq!(
            classify_error(&RpcClientError::Disconnected.into())
                .error
                .code,
            "disconnected"
        );
        assert_eq!(
            classify_error(
                &RpcClientError::PermissionDenied {
                    path: PathBuf::from("/run/ferraid/admin.sock"),
                    source: io::Error::from(io::ErrorKind::PermissionDenied),
                }
                .into()
            )
            .rpc_code,
            RpcErrorCode::PermissionDenied
        );
        let access_classified = classify_error(
            &LocalPoolAccessDenied {
                path: PathBuf::from("/var/lib/ferraid/pools"),
                query: Some("demo2".into()),
            }
            .into(),
        );
        assert_eq!(access_classified.exit_class, ExitClass::Error);
        assert_eq!(access_classified.rpc_code, RpcErrorCode::PermissionDenied);
        assert_eq!(
            classify_error(
                &RpcClientError::NotRunning {
                    path: PathBuf::from("/run/ferraid/admin.sock"),
                    source: io::Error::from(io::ErrorKind::ConnectionRefused),
                }
                .into()
            )
            .error
            .code,
            "not_running"
        );
        assert_eq!(
            classify_error(&RpcClientError::Timeout.into()).error.code,
            "timeout"
        );
        assert_eq!(
            classify_error(&RpcClientError::Protocol("bad".into()).into())
                .error
                .code,
            "protocol_error"
        );
        assert_eq!(
            classify_error(&RpcClientError::Io(io::Error::other("err")).into()).rpc_code,
            RpcErrorCode::IoError
        );

        let rpc_conf = classify_error(
            &RpcClientError::Conflict(ConflictReason::PoolLocked {
                holder_pid: Some(7),
            })
            .into(),
        );
        assert_eq!(rpc_conf.exit_class, ExitClass::Conflict);
        assert_eq!(
            rpc_conf.error.conflict,
            Some(ConflictReason::PoolLocked {
                holder_pid: Some(7)
            })
        );

        // PoolLockedError & IpcBindError
        let locked = classify_error(
            &PoolLockedError {
                path: PathBuf::from("/run/ferraid/pool.lock"),
                holder_pid: Some(123),
            }
            .into(),
        );
        assert_eq!(locked.exit_class, ExitClass::Conflict);
        assert_eq!(
            locked.error.conflict,
            Some(ConflictReason::PoolLocked {
                holder_pid: Some(123)
            })
        );

        let already = classify_error(
            &IpcBindError::AlreadyServed {
                path: PathBuf::from("/run/ferraid/admin.sock"),
            }
            .into(),
        );
        assert_eq!(already.exit_class, ExitClass::Conflict);
        assert_eq!(already.rpc_code, RpcErrorCode::AlreadyRunning);
        assert_eq!(already.error.code, "already_running");
        assert_eq!(already.error.conflict, None);

        let not_sock = classify_error(
            &IpcBindError::NotASocket {
                path: PathBuf::from("/tmp/not_a_sock"),
                file_type: "regular file",
            }
            .into(),
        );
        assert_eq!(not_sock.exit_class, ExitClass::Error);
        assert_eq!(not_sock.rpc_code, RpcErrorCode::InvalidState);

        // CoordRpcError::Conflict
        let coord_conflict = classify_error(
            &CoordRpcError::Conflict(ConflictReason::StalePlan {
                expected: "a".into(),
                current: "b".into(),
            })
            .into(),
        );
        assert_eq!(coord_conflict.exit_class, ExitClass::Conflict);
        assert_eq!(coord_conflict.rpc_code, RpcErrorCode::Conflict);
        assert_eq!(
            coord_conflict.error.conflict,
            Some(ConflictReason::StalePlan {
                expected: "a".into(),
                current: "b".into(),
            })
        );

        // BindError
        let bind_err = classify_error(
            &BindError::SizeMismatch {
                member_guid: guid,
                member_label: "data-0".into(),
                required_end: 8192,
                candidate: ferraid_datapath::disk::identity_bind::CandidateDevice {
                    path: PathBuf::from("/dev/sda"),
                    dev_len_bytes: 4096,
                    dev_num: (8, 0),
                    parent_dev_num: None,
                    part_uuid: None,
                    disk_guid: None,
                    gpt_type_guid: None,
                },
            }
            .into(),
        );
        assert_eq!(bind_err.exit_class, ExitClass::Error);
        assert_eq!(bind_err.rpc_code, RpcErrorCode::InvalidState);

        // Core errors + io::Error fallback + untyped default
        assert_eq!(
            classify_error_code(
                &ConfigStoreError::Dev(DevError::Io {
                    errno: libc::EIO,
                    transient: false,
                })
                .into()
            ),
            RpcErrorCode::IoError
        );
        assert_eq!(
            classify_error_code(&ConfigStoreError::Invalid(MetaError::BadPoolName).into()),
            RpcErrorCode::InvalidRequest
        );
        assert_eq!(
            classify_error_code(&ConfigStoreError::NoValidConfig.into()),
            RpcErrorCode::NotFound
        );
        assert_eq!(
            classify_error_code(
                &ConfigStoreError::Diverged {
                    seqno: 2,
                    replicas: Vec::new(),
                }
                .into()
            ),
            RpcErrorCode::InvalidState
        );
        assert_eq!(
            classify_error_code(
                &ConfigStoreError::LineageDiverged {
                    older_seq: 1,
                    newer_seq: 3,
                    replicas: Vec::new(),
                }
                .into()
            ),
            RpcErrorCode::InvalidState
        );
        assert_eq!(
            classify_error_code(&ConfigStoreError::CounterOverflow.into()),
            RpcErrorCode::InvalidState
        );
        assert_eq!(
            classify_error_code(
                &ConfigStoreError::ReplicaTooSmall {
                    required: 1 << 20,
                    available: 8192,
                }
                .into()
            ),
            RpcErrorCode::InvalidState
        );

        assert_eq!(
            classify_error_code(&ArrayError::InvalidRequest.into()),
            RpcErrorCode::InvalidRequest
        );
        assert_eq!(
            classify_error_code(&ArrayError::Geometry("bad geo").into()),
            RpcErrorCode::InvalidRequest
        );
        assert_eq!(
            classify_error_code(&ArrayError::NoSuchDevice.into()),
            RpcErrorCode::NotFound
        );
        assert_eq!(
            classify_error_code(
                &ArrayError::Dev(DevError::Io {
                    errno: libc::EIO,
                    transient: false,
                })
                .into()
            ),
            RpcErrorCode::IoError
        );
        assert_eq!(
            classify_error_code(
                &ArrayError::Intent(ferraid_core::intent::IntentError::NoValidHeader).into()
            ),
            RpcErrorCode::IoError
        );
        assert_eq!(
            classify_error_code(&ArrayError::Cancelled.into()),
            RpcErrorCode::InvalidState
        );
        assert_eq!(
            classify_error_code(
                &ArrayError::Parity(ferraid_core::parity::ParityError::NoDataDisks).into()
            ),
            RpcErrorCode::Internal
        );

        assert_eq!(
            classify_error_code(&MetaError::BadPoolName.into()),
            RpcErrorCode::InvalidRequest
        );
        assert_eq!(
            classify_error_code(&anyhow::Error::new(io::Error::from(
                io::ErrorKind::PermissionDenied
            ))),
            RpcErrorCode::PermissionDenied
        );
        assert_eq!(
            classify_error_code(&anyhow::Error::new(io::Error::from(
                io::ErrorKind::NotFound
            ))),
            RpcErrorCode::NotFound
        );
        assert_eq!(
            classify_error_code(&anyhow::Error::new(io::Error::from(
                io::ErrorKind::BrokenPipe
            ))),
            RpcErrorCode::IoError
        );
        assert_eq!(
            classify_error_code(&anyhow::anyhow!("opaque internal failure")),
            RpcErrorCode::Internal
        );
    }

    #[test]
    fn classify_preserves_lower_crate_errors_across_boot_error_and_context() {
        let inner: anyhow::Error =
            AssembleError::LockContention(BackingOpenError::KernelExclusiveBusy {
                path: PathBuf::from("/dev/nvme0n1"),
            })
            .into();
        let boot = BootError::new(BootPhase::Assemble, inner.context("assemble pool 'tank'"));
        let outer = anyhow::Error::from(boot).context("start pool service");

        let c = classify_error(&outer);
        assert_eq!(c.exit_class, ExitClass::Conflict);
        assert_eq!(c.exit_code(), 3);
        assert_eq!(c.rpc_code, RpcErrorCode::Conflict);
        assert_eq!(c.error.code, "conflict");
        assert_eq!(c.error.conflict, None);

        let flock_inner: anyhow::Error =
            AssembleError::LockContention(BackingOpenError::FlockContention {
                path: PathBuf::from("/dev/nvme0n1"),
            })
            .into();
        let flock_boot = BootError::new(BootPhase::Assemble, flock_inner);
        let cf_flock = classify_error(&anyhow::Error::from(flock_boot));
        assert_eq!(
            cf_flock.error.conflict,
            Some(ConflictReason::PoolLocked { holder_pid: None })
        );

        // Verify JSON serialization of StructuredError
        let json = serde_json::to_string(&c.error).unwrap();
        let decoded: StructuredError = serde_json::from_str(&json).unwrap();
        assert_eq!(decoded, c.error);

        // Verify plain text strings mimicking old conflict messages do NOT match without a typed error!
        let fake_string = anyhow::anyhow!(
            "flock contention / O_EXCL EBUSY / foreign pool / stale plan (untyped string)"
        );
        let cf = classify_error(&fake_string);
        assert_eq!(cf.exit_class, ExitClass::Error);
        assert_eq!(cf.rpc_code, RpcErrorCode::Internal);
    }

    // ---- CI guardrail: no_error_string_matching_in_production --------------

    use ferraid_datapath::extract_production_lines;

    /// Permanent non-error input-validation `.contains("...")` allowlist.
    /// Each entry pins `(relative_path, exact_line_snippet)` so no other
    /// `.contains("...")` can be added to those files silently.
    const NON_ERROR_VALIDATION_ALLOWLIST: &[(&str, &str)] = &[];

    fn is_allowlisted_line(rel_path: &str, trimmed: &str) -> bool {
        NON_ERROR_VALIDATION_ALLOWLIST
            .iter()
            .any(|&(p, snippet)| rel_path == p && trimmed.contains(snippet))
    }

    fn line_has_forbidden_error_string_match(trimmed: &str) -> bool {
        // 1. Any literal `.contains("...")` in production code across the 4 crates
        //    (error messages, notices, etc. must use typed enums / `downcast_ref`).
        if trimmed.contains(".contains(\"") {
            return true;
        }
        // 2. Formatted-error substring matching even with non-literal patterns.
        let formats_error = trimmed.contains(".to_string()")
            || trimmed.contains(".to_ascii_lowercase()")
            || trimmed.contains(".to_lowercase()")
            || (trimmed.contains("format!(") && trimmed.contains(":#}"));
        formats_error
            && (trimmed.contains(".contains(")
                || trimmed.contains(".starts_with(")
                || trimmed.contains(".ends_with(")
                || trimmed.contains(".find("))
    }

    #[test]
    fn extract_production_lines_catches_code_after_cfg_test_items() {
        let src = r#"
#[cfg(test)]
use foo::bar;

fn prod_before(e: &anyhow::Error) -> bool {
    format!("{e:#}").contains("flock contention")
}

#[cfg(test)]
mod tests {
    fn ignored() {
        assert!(format!("{e:#}").contains("ignored"));
    }
}

fn prod_after(msg: &str) -> bool {
    msg.contains("stale plan")
}

fn prod_starts(e: &anyhow::Error, pat: &str) -> bool {
    e.to_string().starts_with(pat) || e.to_string().find(pat).is_some()
}
"#;
        let prod: Vec<&str> = extract_production_lines(src)
            .into_iter()
            .map(|(_, l)| l.trim())
            .collect();
        assert!(prod.iter().any(|l| line_has_forbidden_error_string_match(l)
            && l.contains("flock contention")));
        assert!(
            prod.iter()
                .any(|l| line_has_forbidden_error_string_match(l) && l.contains("stale plan"))
        );
        assert!(
            prod.iter()
                .any(|l| line_has_forbidden_error_string_match(l) && l.contains("starts_with"))
        );
        assert!(!prod.iter().any(|l| l.contains("ignored")));
    }

    #[test]
    fn no_error_string_matching_in_production() {
        fn visit(crates_dir: &Path, dir: &Path, hits: &mut Vec<String>) {
            let Ok(entries) = fs::read_dir(dir) else {
                return;
            };
            for entry in entries.flatten() {
                let path = entry.path();
                if path.is_dir() {
                    visit(crates_dir, &path, hits);
                    continue;
                }
                if path.extension().and_then(|e| e.to_str()) != Some("rs") {
                    continue;
                }
                let file_name = path.file_name().and_then(|n| n.to_str());
                if matches!(file_name, Some("tests.rs" | "test_support.rs"))
                    || file_name.is_some_and(|n| n.ends_with("_tests.rs"))
                {
                    continue;
                }
                let rel = path
                    .strip_prefix(crates_dir)
                    .ok()
                    .and_then(Path::to_str)
                    .unwrap_or("");
                let Ok(src) = fs::read_to_string(&path) else {
                    continue;
                };
                for (lineno, line) in extract_production_lines(&src) {
                    let trimmed = line.trim();
                    if trimmed.starts_with("//") || trimmed.starts_with("/*") {
                        continue;
                    }
                    if line_has_forbidden_error_string_match(trimmed)
                        && !is_allowlisted_line(rel, trimmed)
                    {
                        hits.push(format!("{rel}:{lineno}: {trimmed}"));
                    }
                }
            }
        }

        let crates_dir = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
        let mut hits = Vec::new();
        for crate_name in [
            "ferraid-proto",
            "ferraid-datapath",
            "ferraid-control",
            "ferraid-cli",
        ] {
            visit(
                crates_dir,
                &crates_dir.join(crate_name).join("src"),
                &mut hits,
            );
        }
        assert!(
            hits.is_empty(),
            "found forbidden error/string `.contains(...)` matching in production code \
             (use typed errors + `downcast_ref` instead):\n{}",
            hits.join("\n")
        );
    }

    fn has_ephemeral_ticket_prefix(name: &str) -> bool {
        let bytes = name.as_bytes();
        let consume_digits = |mut i: usize| -> Option<usize> {
            let start = i;
            while i < bytes.len() && bytes[i].is_ascii_digit() {
                i += 1;
            }
            (i > start).then_some(i)
        };

        if let Some(after) = bytes.strip_prefix(b"doc") {
            let mut i = 0;
            let start = i;
            while i < after.len() && after[i].is_ascii_digit() {
                i += 1;
            }
            return i > start && after.get(i) == Some(&b'_');
        }

        if bytes.first() == Some(&b'p')
            && let Some(mut i) = consume_digits(1)
            && bytes.get(i) == Some(&b'_')
        {
            i += 1;
            if bytes.get(i) == Some(&b'd') {
                i += 1;
            }
            if let Some(after_sub) = consume_digits(i) {
                return bytes.get(after_sub) == Some(&b'_');
            }
        }

        if bytes.first() == Some(&b'f')
            && let Some(mut i) = consume_digits(1)
        {
            if bytes.get(i).is_some_and(u8::is_ascii_lowercase) {
                i += 1;
            }
            return bytes.get(i) == Some(&b'_');
        }

        false
    }

    fn is_test_attr_line(trimmed: &str) -> bool {
        for prefix in ["#[test", "#[tokio::test"] {
            if let Some(rest) = trimmed.strip_prefix(prefix)
                && rest
                    .as_bytes()
                    .first()
                    .is_some_and(|b| matches!(b, b']' | b'(' | b' ' | b'\t'))
            {
                return true;
            }
        }
        false
    }

    fn extract_fn_name(trimmed: &str) -> Option<&str> {
        let mut s = trimmed;
        if let Some(rest) = s.strip_prefix("pub") {
            let rest = rest.trim_start();
            let after_vis = if let Some(inner) = rest.strip_prefix('(') {
                inner.split_once(')')?.1
            } else if rest.len() < s.len() - 3 {
                rest
            } else {
                ""
            };
            if !after_vis.is_empty() {
                s = after_vis.trim_start();
            }
        }
        for kw in ["async ", "unsafe ", "const "] {
            if let Some(rest) = s.strip_prefix(kw) {
                s = rest.trim_start();
            }
        }
        let rest = s.strip_prefix("fn ")?;
        let end = rest
            .find(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
            .unwrap_or(rest.len());
        (end > 0).then_some(&rest[..end])
    }

    fn find_ephemeral_test_names(src: &str) -> Vec<(usize, String)> {
        let mut hits = Vec::new();
        let mut saw_test_attr = false;
        let mut attr_depth: usize = 0;

        for (idx, line) in src.lines().enumerate() {
            let trimmed = line.trim();
            if attr_depth > 0 {
                for b in trimmed.bytes() {
                    match b {
                        b'[' => attr_depth += 1,
                        b']' => attr_depth = attr_depth.saturating_sub(1),
                        _ => {}
                    }
                }
                continue;
            }
            if trimmed.is_empty() || trimmed.starts_with("//") || trimmed.starts_with("/*") {
                continue;
            }
            if trimmed.starts_with("#[") {
                if is_test_attr_line(trimmed) {
                    saw_test_attr = true;
                }
                let mut depth = 0usize;
                for b in trimmed.bytes() {
                    match b {
                        b'[' => depth += 1,
                        b']' => depth = depth.saturating_sub(1),
                        _ => {}
                    }
                }
                attr_depth = depth;
                continue;
            }
            if saw_test_attr {
                if let Some(name) = extract_fn_name(trimmed)
                    && has_ephemeral_ticket_prefix(name)
                {
                    hits.push((idx + 1, name.to_string()));
                }
                saw_test_attr = false;
            }
        }

        hits
    }

    #[test]
    fn ephemeral_ticket_prefix_matcher_handles_valid_and_invalid_names() {
        for bad in [
            "doc1_gpt_verify",
            "doc2_socket_auth",
            "doc12_edge_case",
            "p0_7_remove_wipe",
            "p1_3_replace",
            "p1_4_replica",
            "p1_10_unwritable",
            "p2_d9_wipe",
            "p2_d10_d11_d12_import",
            "f1_shared_disk",
            "f2_and_f4_layout",
            "f8c_post_commit",
            "f18_overflow",
            "f27_device_key",
        ] {
            assert!(
                has_ephemeral_ticket_prefix(bad),
                "expected {bad:?} to be rejected"
            );
        }
        for good in [
            "phase1_excludes_forked_stale_spare",
            "phase2_commit_recovers",
            "p1_parity_recovery",
            "p2_degraded_write",
            "p3_data_rebuild",
            "matrix_row_01_clean_commit",
            "fuzz_config_page",
            "prop_roundtrip",
            "sim_smoke_profile_seeds_pass",
            "dm_flakey_transient_eio",
            "doc_comment_parsing",
            "fast_path_skips_flush",
        ] {
            assert!(
                !has_ephemeral_ticket_prefix(good),
                "expected {good:?} to be allowed"
            );
        }

        let sample = [
            concat!("#", "[test]"),
            "fn p0_7_bad_name() {}",
            concat!("#", "[tokio::test(flavor = \"current_thread\")]"),
            concat!("#", "[ignore = \"multiline"),
            "reason\"]",
            "async fn f8c_also_bad() {}",
            concat!("#", "[test]"),
            "fn phase1_ok_name() {}",
        ]
        .join("\n");
        let hits = find_ephemeral_test_names(&sample);
        assert_eq!(
            hits,
            vec![
                (2, "p0_7_bad_name".to_string()),
                (6, "f8c_also_bad".to_string()),
            ]
        );
    }

    #[test]
    fn no_ephemeral_ticket_prefixes_in_test_names() {
        fn visit(crates_dir: &Path, dir: &Path, hits: &mut Vec<String>) {
            let Ok(entries) = fs::read_dir(dir) else {
                return;
            };
            for entry in entries.flatten() {
                let path = entry.path();
                if path.is_dir() {
                    visit(crates_dir, &path, hits);
                    continue;
                }
                if path.extension().and_then(|e| e.to_str()) != Some("rs") {
                    continue;
                }
                let rel = path
                    .strip_prefix(crates_dir)
                    .ok()
                    .and_then(Path::to_str)
                    .unwrap_or("");
                let Ok(src) = fs::read_to_string(&path) else {
                    continue;
                };
                for (lineno, name) in find_ephemeral_test_names(&src) {
                    hits.push(format!("{rel}:{lineno}: {name}"));
                }
            }
        }

        let crates_dir = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
        let mut hits = Vec::new();
        if let Ok(entries) = fs::read_dir(crates_dir) {
            let mut crate_dirs: Vec<_> = entries
                .flatten()
                .map(|e| e.path())
                .filter(|p| p.is_dir())
                .collect();
            crate_dirs.sort();
            for crate_dir in crate_dirs {
                for sub in ["src", "tests"] {
                    let dir = crate_dir.join(sub);
                    if dir.is_dir() {
                        visit(crates_dir, &dir, &mut hits);
                    }
                }
            }
        }
        assert!(
            hits.is_empty(),
            "found forbidden ephemeral ticket/doc prefixes in test names \
             (use behavior-only names instead):\n{}",
            hits.join("\n")
        );
    }
}
