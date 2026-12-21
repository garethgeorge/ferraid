//! Centralized CLI output boundary: nested [`CliJsonEnvelope`],
//! [`CliJsonErrorEnvelope`], [`CommandOutcome`], and `main.rs` emission
//! helpers (`P1-15`).
//!
//! JSON contract (uniform across all commands):
//! - Success / Attention (`exit_code` `0` or `2`):
//!   `{ "status": "ok" | "attention", "exit_code": 0 | 2, "data": <T> }`
//!   Payloads are ALWAYS nested under `"data"` (NEVER `#[serde(flatten)]`) so
//!   payload fields such as `StatusInfo::status` never collide with the outer
//!   `"status"` discriminator.
//! - Conflict / Error (`exit_code` `3` or `1`):
//!   `{ "status": "conflict" | "error", "exit_code": 3 | 1, "error": StructuredError }`

use std::io::Write;

use anyhow::Result;
use ferraid_control::control::errors::{ExitClass, StructuredError, classify_error};
use serde::{Deserialize, Serialize};

/// Machine-readable JSON envelope for successful (`0`) or attention (`2`)
/// CLI outcomes.
///
/// Payloads are ALWAYS nested under `"data"` — NEVER `#[serde(flatten)]`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CliJsonEnvelope<T> {
    /// `"ok"` (exit `0`) or `"attention"` (exit `2`).
    pub status: ExitClass,
    /// Numeric CLI exit code (`0` or `2`).
    pub exit_code: u8,
    /// Command-specific structured payload.
    pub data: T,
}

impl<T> CliJsonEnvelope<T> {
    pub fn new(exit_class: ExitClass, data: T) -> Self {
        Self {
            status: exit_class,
            exit_code: exit_class.code(),
            data,
        }
    }

    pub fn ok(data: T) -> Self {
        Self::new(ExitClass::Ok, data)
    }

    pub fn attention(data: T) -> Self {
        Self::new(ExitClass::Attention, data)
    }
}

/// Machine-readable JSON envelope for conflict (`3`) or error (`1`) outcomes,
/// emitted centrally by `main.rs` when `--json` is active.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CliJsonErrorEnvelope {
    /// `"conflict"` (exit `3`) or `"error"` (exit `1`).
    pub status: ExitClass,
    /// Numeric CLI exit code (`3` or `1`).
    pub exit_code: u8,
    /// Typed error details derived strictly via `classify_error`.
    pub error: StructuredError,
}

/// Result returned from [`crate::cli::dispatch`] to `main.rs` so exit codes,
/// human output, and `--json` [`CliJsonEnvelope`] serialization are handled
/// in one central place.
#[derive(Debug, Clone)]
pub enum CommandOutcome {
    /// Command completed with structured data + optional human text for
    /// central `main.rs` rendering:
    /// - When `--json`: writes [`CliJsonEnvelope<serde_json::Value>`] to stdout.
    /// - Otherwise: writes `human` (if `Some`) to stdout.
    Completed {
        exit_class: ExitClass,
        human: Option<String>,
        data: serde_json::Value,
    },
    /// Command streamed or rendered its own output directly (e.g. `top`,
    /// `events -f`, `serve`, `up --foreground`, `internal udev-link`, or
    /// commands awaiting `3F` envelope migration). `main.rs` emits nothing
    /// extra and returns `exit_class.code()`.
    AlreadyEmitted(ExitClass),
}

impl CommandOutcome {
    /// Construct an `ExitClass::Ok` (`0`) outcome with both human text and
    /// structured JSON payload nested under `"data"`.
    pub fn ok<T: Serialize>(human: impl Into<String>, data: &T) -> Result<Self> {
        Self::with_class(ExitClass::Ok, Some(human.into()), data)
    }

    /// Construct an `ExitClass::Ok` (`0`) outcome with structured JSON payload
    /// and no human text.
    pub fn ok_data<T: Serialize>(data: &T) -> Result<Self> {
        Self::with_class(ExitClass::Ok, None, data)
    }

    /// Construct an `ExitClass::Ok` (`0`) outcome with human text and an empty
    /// JSON object payload (`{}`).
    pub fn ok_human(human: impl Into<String>) -> Self {
        Self::Completed {
            exit_class: ExitClass::Ok,
            human: Some(human.into()),
            data: serde_json::Value::Object(serde_json::Map::new()),
        }
    }

    /// Construct an `ExitClass::Attention` (`2`) outcome with human text and
    /// structured JSON payload nested under `"data"`.
    pub fn attention<T: Serialize>(human: impl Into<String>, data: &T) -> Result<Self> {
        Self::with_class(ExitClass::Attention, Some(human.into()), data)
    }

    /// Construct a [`CommandOutcome::Completed`] with explicit [`ExitClass`],
    /// optional human output, and serialized `data` payload.
    pub fn with_class<T: Serialize>(
        exit_class: ExitClass,
        human: Option<String>,
        data: &T,
    ) -> Result<Self> {
        Ok(Self::Completed {
            exit_class,
            human,
            data: serde_json::to_value(data)?,
        })
    }

    /// Wrap an exit code from a streaming or pre-migrated command that already
    /// wrote its own stdout/stderr output.
    pub const fn from_exit_code(code: u8) -> Self {
        Self::AlreadyEmitted(ExitClass::from_code(code))
    }

    /// Numeric CLI exit code (`0`, `1`, `2`, or `3`).
    pub const fn exit_code(&self) -> u8 {
        match self {
            Self::Completed { exit_class, .. } | Self::AlreadyEmitted(exit_class) => {
                exit_class.code()
            }
        }
    }
}

/// Emit a successful or attention [`CommandOutcome`] to `out` (stdout) and
/// return its numeric exit code.
pub fn emit_outcome(outcome: &CommandOutcome, json: bool, out: &mut impl Write) -> Result<u8> {
    match outcome {
        CommandOutcome::Completed {
            exit_class,
            human,
            data,
        } => {
            if json {
                let env = CliJsonEnvelope::new(*exit_class, data);
                serde_json::to_writer_pretty(&mut *out, &env)?;
                writeln!(out)?;
                out.flush()?;
            } else if let Some(text) = human {
                write!(out, "{text}")?;
                if !text.is_empty() && !text.ends_with('\n') {
                    writeln!(out)?;
                }
                out.flush()?;
            }
            Ok(exit_class.code())
        }
        CommandOutcome::AlreadyEmitted(exit_class) => Ok(exit_class.code()),
    }
}

/// Emit a classified CLI error centrally:
/// - When `json == true` (and not `already_printed`), writes
///   [`CliJsonErrorEnvelope`] to `out` (stdout).
/// - Otherwise (and not `already_printed`), writes `Error: {err:#}` to `err_out`
///   (stderr).
///
/// Returns the classified numeric exit code (`1` or `3`).
pub fn emit_error(
    err: &anyhow::Error,
    json: bool,
    out: &mut impl Write,
    err_out: &mut impl Write,
) -> u8 {
    let classified = classify_error(err);
    let exit_code = classified.exit_code();
    if !classified.already_printed {
        if json {
            let env = CliJsonErrorEnvelope {
                status: classified.exit_class,
                exit_code,
                error: classified.error,
            };
            if serde_json::to_writer_pretty(&mut *out, &env).is_ok() {
                let _ = writeln!(out);
                let _ = out.flush();
            } else {
                let _ = writeln!(err_out, "Error: {err:#}");
            }
        } else {
            let _ = writeln!(err_out, "Error: {err:#}");
        }
    }
    exit_code
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support::sample_status_info;
    use ferraid_core::meta::Guid;
    use ferraid_datapath::disk::pool_lock::PoolLockedError;
    use ferraid_datapath::disk::select::PoolSelectError;
    use ferraid_proto::rpc::ConflictReason;
    use std::path::PathBuf;

    #[test]
    fn json_envelope_nests_status_info_under_data_without_status_key_collision() {
        let info = sample_status_info("arr", Guid([0x11; 16]));
        let outcome = CommandOutcome::attention("degraded\n", &info).unwrap();

        let mut stdout = Vec::new();
        let code = emit_outcome(&outcome, true, &mut stdout).unwrap();
        assert_eq!(code, 2);

        let v: serde_json::Value = serde_json::from_slice(&stdout).unwrap();
        assert_eq!(v["status"], "attention");
        assert_eq!(v["exit_code"], 2);
        // Inner `StatusInfo::status` is cleanly preserved under `data.status`.
        assert_eq!(v["data"]["status"]["array_name"], "arr");
        assert_eq!(v["data"]["boot_id"], info.boot_id);
        assert!(v.get("error").is_none());

        // Round-trip typed deserialize.
        let parsed: CliJsonEnvelope<ferraid_proto::rpc::StatusInfo> =
            serde_json::from_slice(&stdout).unwrap();
        assert_eq!(parsed.status, ExitClass::Attention);
        assert_eq!(parsed.exit_code, 2);
        assert_eq!(parsed.data.status.array_name, "arr");
    }

    #[test]
    fn emit_outcome_human_and_already_emitted() {
        let outcome =
            CommandOutcome::ok("pool 'tank' ok", &serde_json::json!({"pool": "tank"})).unwrap();
        let mut out = Vec::new();
        assert_eq!(emit_outcome(&outcome, false, &mut out).unwrap(), 0);
        assert_eq!(String::from_utf8(out).unwrap(), "pool 'tank' ok\n");

        let mut out_json = Vec::new();
        assert_eq!(emit_outcome(&outcome, true, &mut out_json).unwrap(), 0);
        let v: serde_json::Value = serde_json::from_slice(&out_json).unwrap();
        assert_eq!(v["status"], "ok");
        assert_eq!(v["exit_code"], 0);
        assert_eq!(v["data"]["pool"], "tank");

        let mut out_noop = Vec::new();
        assert_eq!(
            emit_outcome(&CommandOutcome::from_exit_code(2), true, &mut out_noop).unwrap(),
            2
        );
        assert!(out_noop.is_empty());
    }

    #[test]
    fn emit_error_json_envelope_for_conflict_and_error() {
        // 1. Conflict (exit 3) with structured ConflictReason.
        let locked: anyhow::Error = PoolLockedError {
            path: PathBuf::from("/run/ferraid/pool.lock"),
            holder_pid: Some(4242),
        }
        .into();
        let mut stdout = Vec::new();
        let mut stderr = Vec::new();
        let code = emit_error(&locked, true, &mut stdout, &mut stderr);
        assert_eq!(code, 3);
        assert!(stderr.is_empty());

        let parsed: CliJsonErrorEnvelope = serde_json::from_slice(&stdout).unwrap();
        assert_eq!(parsed.status, ExitClass::Conflict);
        assert_eq!(parsed.exit_code, 3);
        assert_eq!(parsed.error.code, "conflict");
        assert_eq!(
            parsed.error.conflict,
            Some(ConflictReason::PoolLocked {
                holder_pid: Some(4242),
            })
        );

        // 2. NotFound error (exit 1) omits `conflict` field in JSON.
        let missing: anyhow::Error =
            PoolSelectError::NotFound("pool 'ghost' not found".into()).into();
        let mut out2 = Vec::new();
        let mut err2 = Vec::new();
        assert_eq!(emit_error(&missing, true, &mut out2, &mut err2), 1);
        assert!(err2.is_empty());
        let v2: serde_json::Value = serde_json::from_slice(&out2).unwrap();
        assert_eq!(v2["status"], "error");
        assert_eq!(v2["exit_code"], 1);
        assert_eq!(v2["error"]["code"], "not_found");
        assert!(v2["error"].get("conflict").is_none());

        // 3. Human error writes to stderr and leaves stdout empty.
        let mut out3 = Vec::new();
        let mut err3 = Vec::new();
        let foreign: anyhow::Error = PoolSelectError::ForeignPool {
            pool_name: "nomad".into(),
            pool_guid: Guid([0x55; 16]),
            detail: "foreign pool".into(),
        }
        .into();
        assert_eq!(emit_error(&foreign, false, &mut out3, &mut err3), 3);
        assert!(out3.is_empty());
        assert!(String::from_utf8(err3).unwrap().contains("foreign pool"));
    }
}
