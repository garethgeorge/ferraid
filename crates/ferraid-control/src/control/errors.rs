//! Typed `downcast_ref`-only error classification for CLI exit codes,
//! machine-readable `--json` error envelopes, and RPC wire error codes.
//!
//! Zero substring or message-text inspection: every classification walks
//! [`anyhow::Error::chain`] and matches concrete error types via
//! `downcast_ref`. Enforced across `ferraid-proto`, `ferraid-datapath`,
//! `ferraid-control`, and `ferraid-cli` by the
//! `no_error_string_matching_in_production` unit test.

use std::io;

use ferraid_core::array::ArrayError;
use ferraid_core::config_store::ConfigStoreError;
use ferraid_core::meta::MetaError;
use ferraid_datapath::coordinator::CoordRpcError;
use ferraid_datapath::disk::assemble::AssembleError;
use ferraid_datapath::disk::device::BackingOpenError;
use ferraid_datapath::disk::identity_bind::BindError;
use ferraid_datapath::disk::planner::PlanError;
use ferraid_datapath::disk::pool_lock::PoolLockedError;
use ferraid_datapath::disk::select::PoolSelectError;
use ferraid_proto::rpc::{ConflictReason, RpcErrorCode};
use serde::{Deserialize, Serialize};

use crate::control::ipc::{IpcBindError, RpcClientError};
use crate::control::pool_service::CliExitError;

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

    /// Map a numeric exit code into its canonical [`ExitClass`].
    pub const fn from_code(code: u8) -> Self {
        match code {
            0 => Self::Ok,
            2 => Self::Attention,
            3 => Self::Conflict,
            _ => Self::Error,
        }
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
}

/// Complete typed classification of an [`anyhow::Error`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ClassifiedError {
    pub exit_class: ExitClass,
    pub rpc_code: RpcErrorCode,
    pub already_printed: bool,
    pub error: StructuredError,
}

impl ClassifiedError {
    /// Numeric CLI exit code corresponding to [`Self::exit_class`].
    pub const fn exit_code(&self) -> u8 {
        self.exit_class.code()
    }
}

/// Map an [`RpcErrorCode`] to its canonical [`ExitClass`].
pub const fn exit_class_for_rpc_code(code: RpcErrorCode) -> ExitClass {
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
    already_printed: bool,
    conflict: Option<ConflictReason>,
) -> ClassifiedError {
    ClassifiedError {
        exit_class,
        rpc_code,
        already_printed,
        error: StructuredError {
            code: code.into(),
            message,
            conflict,
        },
    }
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
            let exit_class = ExitClass::from_code(exit.code);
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
                exit.already_printed,
                exit.conflict.clone(),
            );
        }

        if let Some(locked) = cause.downcast_ref::<PoolLockedError>() {
            return classified(
                ExitClass::Conflict,
                RpcErrorCode::Conflict,
                RpcErrorCode::Conflict.as_str(),
                message,
                false,
                Some(ConflictReason::PoolLocked {
                    holder_pid: locked.holder_pid,
                }),
            );
        }

        if let Some(bind_err) = cause.downcast_ref::<IpcBindError>() {
            return match bind_err {
                IpcBindError::AlreadyServed { .. } => classified(
                    ExitClass::Conflict,
                    RpcErrorCode::AlreadyRunning,
                    RpcErrorCode::AlreadyRunning.as_str(),
                    message,
                    false,
                    Some(ConflictReason::PoolLocked { holder_pid: None }),
                ),
                IpcBindError::NotASocket { .. } => classified(
                    ExitClass::Error,
                    RpcErrorCode::InvalidState,
                    RpcErrorCode::InvalidState.as_str(),
                    message,
                    false,
                    None,
                ),
            };
        }

        if let Some(coord_err) = cause.downcast_ref::<CoordRpcError>() {
            return match coord_err {
                CoordRpcError::Conflict(reason) => classified(
                    ExitClass::Conflict,
                    RpcErrorCode::Conflict,
                    RpcErrorCode::Conflict.as_str(),
                    message,
                    false,
                    Some(reason.clone()),
                ),
                CoordRpcError::Error { code, .. } => classified(
                    exit_class_for_rpc_code(*code),
                    *code,
                    code.as_str(),
                    message,
                    false,
                    None,
                ),
            };
        }

        if let Some(rpc_err) = cause.downcast_ref::<RpcClientError>() {
            return match rpc_err {
                RpcClientError::Rpc { code, .. } => classified(
                    exit_class_for_rpc_code(*code),
                    *code,
                    code.as_str(),
                    message,
                    false,
                    None,
                ),
                RpcClientError::Conflict(reason) => classified(
                    ExitClass::Conflict,
                    RpcErrorCode::Conflict,
                    RpcErrorCode::Conflict.as_str(),
                    message,
                    false,
                    Some(reason.clone()),
                ),
                RpcClientError::FrameTooLarge { .. } => classified(
                    ExitClass::Error,
                    RpcErrorCode::InvalidRequest,
                    "frame_too_large",
                    message,
                    false,
                    None,
                ),
                RpcClientError::Disconnected => classified(
                    ExitClass::Error,
                    RpcErrorCode::IoError,
                    "disconnected",
                    message,
                    false,
                    None,
                ),
                RpcClientError::PermissionDenied { .. } => classified(
                    ExitClass::Error,
                    RpcErrorCode::PermissionDenied,
                    RpcErrorCode::PermissionDenied.as_str(),
                    message,
                    false,
                    None,
                ),
                RpcClientError::NotRunning { .. } => classified(
                    ExitClass::Error,
                    RpcErrorCode::NotFound,
                    "not_running",
                    message,
                    false,
                    None,
                ),
                RpcClientError::Timeout => classified(
                    ExitClass::Error,
                    RpcErrorCode::IoError,
                    "timeout",
                    message,
                    false,
                    None,
                ),
                RpcClientError::Protocol(_) => classified(
                    ExitClass::Error,
                    RpcErrorCode::InvalidRequest,
                    "protocol_error",
                    message,
                    false,
                    None,
                ),
                RpcClientError::Io(_) => classified(
                    ExitClass::Error,
                    RpcErrorCode::IoError,
                    RpcErrorCode::IoError.as_str(),
                    message,
                    false,
                    None,
                ),
            };
        }

        if let Some(asm_err) = cause.downcast_ref::<AssembleError>() {
            return match asm_err {
                AssembleError::LockContention(_) => classified(
                    ExitClass::Conflict,
                    RpcErrorCode::Conflict,
                    RpcErrorCode::Conflict.as_str(),
                    message,
                    false,
                    Some(ConflictReason::PoolLocked { holder_pid: None }),
                ),
                AssembleError::ForeignPool { pool_guid, .. } => classified(
                    ExitClass::Conflict,
                    RpcErrorCode::Conflict,
                    RpcErrorCode::Conflict.as_str(),
                    message,
                    false,
                    Some(ConflictReason::ForeignPoolNotImported {
                        pool_guid: *pool_guid,
                    }),
                ),
                AssembleError::ConfigDrift { .. } | AssembleError::DeviceDrift { .. } => {
                    classified(
                        ExitClass::Conflict,
                        RpcErrorCode::Conflict,
                        RpcErrorCode::Conflict.as_str(),
                        message,
                        false,
                        None,
                    )
                }
                AssembleError::NoConfigReplicas { .. } => classified(
                    ExitClass::Error,
                    RpcErrorCode::NotFound,
                    RpcErrorCode::NotFound.as_str(),
                    message,
                    false,
                    None,
                ),
                AssembleError::CorruptConfig { .. }
                | AssembleError::IdentityBindFailed { .. }
                | AssembleError::DegradedRequiresFlag { .. }
                | AssembleError::InvalidMemberBacking { .. } => classified(
                    ExitClass::Error,
                    RpcErrorCode::InvalidState,
                    RpcErrorCode::InvalidState.as_str(),
                    message,
                    false,
                    None,
                ),
            };
        }

        if let Some(open_err) = cause.downcast_ref::<BackingOpenError>() {
            return match open_err {
                BackingOpenError::FlockContention { .. }
                | BackingOpenError::KernelExclusiveBusy { .. } => classified(
                    ExitClass::Conflict,
                    RpcErrorCode::Conflict,
                    RpcErrorCode::Conflict.as_str(),
                    message,
                    false,
                    Some(ConflictReason::PoolLocked { holder_pid: None }),
                ),
                BackingOpenError::DeviceChanged { .. } => classified(
                    ExitClass::Conflict,
                    RpcErrorCode::Conflict,
                    RpcErrorCode::Conflict.as_str(),
                    message,
                    false,
                    None,
                ),
                BackingOpenError::PermissionDenied { .. } => classified(
                    ExitClass::Error,
                    RpcErrorCode::PermissionDenied,
                    RpcErrorCode::PermissionDenied.as_str(),
                    message,
                    false,
                    None,
                ),
                BackingOpenError::NotFound { .. } => classified(
                    ExitClass::Error,
                    RpcErrorCode::NotFound,
                    RpcErrorCode::NotFound.as_str(),
                    message,
                    false,
                    None,
                ),
                BackingOpenError::NotBlockOrFile { .. } => classified(
                    ExitClass::Error,
                    RpcErrorCode::InvalidRequest,
                    RpcErrorCode::InvalidRequest.as_str(),
                    message,
                    false,
                    None,
                ),
                BackingOpenError::Io { .. } => classified(
                    ExitClass::Error,
                    RpcErrorCode::IoError,
                    RpcErrorCode::IoError.as_str(),
                    message,
                    false,
                    None,
                ),
            };
        }

        if let Some(sel_err) = cause.downcast_ref::<PoolSelectError>() {
            return match sel_err {
                PoolSelectError::NotFound(_) => classified(
                    ExitClass::Error,
                    RpcErrorCode::NotFound,
                    RpcErrorCode::NotFound.as_str(),
                    message,
                    false,
                    None,
                ),
                PoolSelectError::Ambiguous(_) | PoolSelectError::PoolMismatch(_) => classified(
                    ExitClass::Error,
                    RpcErrorCode::InvalidRequest,
                    RpcErrorCode::InvalidRequest.as_str(),
                    message,
                    false,
                    None,
                ),
                PoolSelectError::ForeignPool { pool_guid, .. } => classified(
                    ExitClass::Conflict,
                    RpcErrorCode::Conflict,
                    RpcErrorCode::Conflict.as_str(),
                    message,
                    false,
                    Some(ConflictReason::ForeignPoolNotImported {
                        pool_guid: *pool_guid,
                    }),
                ),
                PoolSelectError::Corrupt(_) => classified(
                    ExitClass::Error,
                    RpcErrorCode::InvalidState,
                    RpcErrorCode::InvalidState.as_str(),
                    message,
                    false,
                    None,
                ),
            };
        }

        if let Some(plan_err) = cause.downcast_ref::<PlanError>() {
            return match plan_err {
                PlanError::StalePlan(reason) => classified(
                    ExitClass::Conflict,
                    RpcErrorCode::Conflict,
                    RpcErrorCode::Conflict.as_str(),
                    message,
                    false,
                    Some(reason.clone()),
                ),
                PlanError::MissingConfirmation(_) | PlanError::InvalidAction(_) => classified(
                    ExitClass::Error,
                    RpcErrorCode::InvalidRequest,
                    RpcErrorCode::InvalidRequest.as_str(),
                    message,
                    false,
                    None,
                ),
                PlanError::PreFlightFailed(_) | PlanError::ForeignMember { .. } => classified(
                    ExitClass::Error,
                    RpcErrorCode::InvalidState,
                    RpcErrorCode::InvalidState.as_str(),
                    message,
                    false,
                    None,
                ),
            };
        }

        if cause.downcast_ref::<BindError>().is_some() {
            return classified(
                ExitClass::Error,
                RpcErrorCode::InvalidState,
                RpcErrorCode::InvalidState.as_str(),
                message,
                false,
                None,
            );
        }

        if let Some(cfg_err) = cause.downcast_ref::<ConfigStoreError>() {
            let rpc_code = match cfg_err {
                ConfigStoreError::Dev(_) => RpcErrorCode::IoError,
                ConfigStoreError::Invalid(_) => RpcErrorCode::InvalidRequest,
                ConfigStoreError::NoValidConfig => RpcErrorCode::NotFound,
                ConfigStoreError::Diverged { .. }
                | ConfigStoreError::LineageDiverged { .. }
                | ConfigStoreError::CounterOverflow => RpcErrorCode::InvalidState,
            };
            return classified(
                ExitClass::Error,
                rpc_code,
                rpc_code.as_str(),
                message,
                false,
                None,
            );
        }

        if let Some(arr_err) = cause.downcast_ref::<ArrayError>() {
            let rpc_code = match arr_err {
                ArrayError::InvalidRequest | ArrayError::Geometry(_) => {
                    RpcErrorCode::InvalidRequest
                }
                ArrayError::NoSuchDevice => RpcErrorCode::NotFound,
                ArrayError::Dev(_) | ArrayError::Intent(_) => RpcErrorCode::IoError,
                ArrayError::Cancelled => RpcErrorCode::InvalidState,
                ArrayError::Parity(_) => RpcErrorCode::Internal,
            };
            return classified(
                ExitClass::Error,
                rpc_code,
                rpc_code.as_str(),
                message,
                false,
                None,
            );
        }

        if cause.downcast_ref::<MetaError>().is_some() {
            return classified(
                ExitClass::Error,
                RpcErrorCode::InvalidRequest,
                RpcErrorCode::InvalidRequest.as_str(),
                message,
                false,
                None,
            );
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
                ExitClass::Error,
                rpc_code,
                rpc_code.as_str(),
                message,
                false,
                None,
            );
        }
    }

    classified(
        ExitClass::Error,
        RpcErrorCode::Internal,
        RpcErrorCode::Internal.as_str(),
        message,
        false,
        None,
    )
}

/// Map any [`anyhow::Error`] to an [`RpcErrorCode`] strictly via `downcast_ref`.
pub fn classify_error_code(err: &anyhow::Error) -> RpcErrorCode {
    classify_error(err).rpc_code
}

/// Classify any [`anyhow::Error`] into `(exit_code, already_printed)` strictly
/// via `downcast_ref`.
pub fn classify_error_exit(err: &anyhow::Error) -> (u8, bool) {
    let c = classify_error(err);
    (c.exit_code(), c.already_printed)
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::path::{Path, PathBuf};

    use ferraid_core::blockdev::DevError;
    use ferraid_core::meta::{Guid, PayloadPartUuid};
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
        assert_eq!(classify_error(&ebusy).exit_class, ExitClass::Conflict);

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
            classify_error_code(&PoolSelectError::PoolMismatch("other".into()).into()),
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
        assert_eq!(
            classify_error_code(
                &AssembleError::DegradedRequiresFlag {
                    role: "data",
                    label: "data-0".into(),
                    part_uuid: PayloadPartUuid::try_new(guid).unwrap(),
                    reason: "missing",
                }
                .into()
            ),
            RpcErrorCode::InvalidState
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

        let not_sock = classify_error(
            &IpcBindError::NotASocket {
                path: PathBuf::from("/tmp/not_a_sock"),
                file_type: "regular file",
            }
            .into(),
        );
        assert_eq!(not_sock.exit_class, ExitClass::Error);
        assert_eq!(not_sock.rpc_code, RpcErrorCode::InvalidState);

        // Core errors + io::Error fallback + untyped default
        assert_eq!(
            classify_error_code(&ConfigStoreError::NoValidConfig.into()),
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
        assert_eq!(
            c.error.conflict,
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

    #[derive(Clone, Copy, PartialEq, Eq)]
    enum SkipState {
        None,
        AwaitItemBody,
        InBraces(usize),
    }

    /// Extract non-`#[cfg(test)]` production `(1_based_lineno, line)` slices
    /// from a Rust source file. Strips ONLY the single item or braced block
    /// annotated by each `#[cfg(test)]` attribute (never truncating subsequent
    /// production code in the file).
    fn extract_production_lines(src: &str) -> Vec<(usize, &str)> {
        let mut out = Vec::new();
        let mut state = SkipState::None;
        let mut in_block_comment = 0usize;

        for (idx, line) in src.lines().enumerate() {
            let trimmed = line.trim();
            if state == SkipState::None {
                if in_block_comment == 0 && trimmed.starts_with("#[cfg(test)]") {
                    state = SkipState::AwaitItemBody;
                    let rest = trimmed["#[cfg(test)]".len()..].trim();
                    if !rest.is_empty() {
                        advance_skip_state(rest, &mut state, &mut in_block_comment);
                    }
                    continue;
                }
                update_block_comment_depth(line, &mut in_block_comment);
                out.push((idx + 1, line));
            } else {
                advance_skip_state(line, &mut state, &mut in_block_comment);
            }
        }
        out
    }

    fn update_block_comment_depth(line: &str, block_depth: &mut usize) {
        let bytes = line.as_bytes();
        let mut i = 0;
        let mut in_str = false;
        while i < bytes.len() {
            if *block_depth > 0 {
                if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'*' {
                    *block_depth += 1;
                    i += 2;
                } else if i + 1 < bytes.len() && bytes[i] == b'*' && bytes[i + 1] == b'/' {
                    *block_depth -= 1;
                    i += 2;
                } else {
                    i += 1;
                }
                continue;
            }
            if in_str {
                if bytes[i] == b'\\' {
                    i += 2;
                } else if bytes[i] == b'"' {
                    in_str = false;
                    i += 1;
                } else {
                    i += 1;
                }
                continue;
            }
            if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'/' {
                break;
            }
            if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'*' {
                *block_depth += 1;
                i += 2;
                continue;
            }
            if bytes[i] == b'"' {
                in_str = true;
            }
            i += 1;
        }
    }

    fn advance_skip_state(line: &str, state: &mut SkipState, block_depth: &mut usize) {
        let trimmed = line.trim();
        if *state == SkipState::AwaitItemBody
            && *block_depth == 0
            && (trimmed.is_empty() || trimmed.starts_with("//") || trimmed.starts_with("#["))
        {
            return;
        }
        let bytes = line.as_bytes();
        let mut i = 0;
        let mut in_str = false;
        let mut in_char = false;
        while i < bytes.len() {
            if *block_depth > 0 {
                if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'*' {
                    *block_depth += 1;
                    i += 2;
                } else if i + 1 < bytes.len() && bytes[i] == b'*' && bytes[i + 1] == b'/' {
                    *block_depth -= 1;
                    i += 2;
                } else {
                    i += 1;
                }
                continue;
            }
            if in_str {
                if bytes[i] == b'\\' {
                    i += 2;
                } else if bytes[i] == b'"' {
                    in_str = false;
                    i += 1;
                } else {
                    i += 1;
                }
                continue;
            }
            if in_char {
                if bytes[i] == b'\\' {
                    i += 2;
                } else if bytes[i] == b'\'' {
                    in_char = false;
                    i += 1;
                } else {
                    i += 1;
                }
                continue;
            }
            if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'/' {
                break;
            }
            if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'*' {
                *block_depth += 1;
                i += 2;
                continue;
            }
            if bytes[i] == b'"' {
                in_str = true;
                i += 1;
                continue;
            }
            if bytes[i] == b'\'' {
                if i + 2 < bytes.len() && bytes[i + 1] != b'\\' && bytes[i + 2] == b'\'' {
                    i += 3;
                    continue;
                }
                if i + 1 < bytes.len() && bytes[i + 1] == b'\\' {
                    in_char = true;
                    i += 1;
                    continue;
                }
                i += 1;
                continue;
            }
            match (*state, bytes[i]) {
                (SkipState::AwaitItemBody, b';') => {
                    *state = SkipState::None;
                    return;
                }
                (SkipState::AwaitItemBody, b'{') => {
                    *state = SkipState::InBraces(1);
                }
                (SkipState::InBraces(d), b'{') => {
                    *state = SkipState::InBraces(d + 1);
                }
                (SkipState::InBraces(1), b'}') => {
                    *state = SkipState::None;
                    return;
                }
                (SkipState::InBraces(d), b'}') if d > 1 => {
                    *state = SkipState::InBraces(d - 1);
                }
                _ => {}
            }
            i += 1;
        }
    }

    /// Permanent non-error input-validation `.contains("...")` allowlist.
    /// Each entry pins `(relative_path, exact_line_snippet)` so no other
    /// `.contains("...")` can be added to those files silently.
    const NON_ERROR_VALIDATION_ALLOWLIST: &[(&str, &str)] = &[
        // Pool name path-traversal validator (`validate_safe_name`).
        (
            "ferraid-datapath/src/disk/pool_lock.rs",
            "!name.contains(\"..\")",
        ),
    ];

    /// Temporary allowlist for remaining UI/CLI string-matching sites
    /// scheduled for deletion in Phase `3F` / `3H`. Every entry MUST be
    /// removed as soon as its owning step lands.
    const TEMPORARY_3F_3H_ALLOWLIST: &[(&str, &str)] = &[
        // Deleted in Phase 3H when `FooterNotice` replaces string-sniffing on `footer_notice`.
        ("ferraid-cli/src/tui/ui.rs", "n.contains(\"read-only\")"),
    ];

    fn is_allowlisted_line(rel_path: &str, trimmed: &str) -> bool {
        NON_ERROR_VALIDATION_ALLOWLIST
            .iter()
            .chain(TEMPORARY_3F_3H_ALLOWLIST.iter())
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
        formats_error && trimmed.contains(".contains(")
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
                if matches!(file_name, Some("tests.rs" | "test_support.rs")) {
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
}
