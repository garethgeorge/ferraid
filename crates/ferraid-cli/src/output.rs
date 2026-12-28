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

use std::fmt::Write as _;
use std::io::Write;

use anyhow::Result;
use ferraid_control::control::errors::{ExitClass, StructuredError, classify_error};
use ferraid_core::config_store::{ConfigStoreError, ReplicaSummary};
use ferraid_datapath::disk::assemble::AssembleError;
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
        debug_assert!(
            matches!(exit_class, ExitClass::Ok | ExitClass::Attention),
            "CliJsonEnvelope is only valid for Ok/Attention outcomes, got {exit_class:?}"
        );
        Self {
            status: exit_class,
            exit_code: exit_class.code(),
            data,
        }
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
    /// `events -f`, `serve`, `up --foreground`, `internal udev-link`).
    /// `main.rs` emits nothing extra and returns `exit_class.code()`.
    AlreadyEmitted(ExitClass),
}

impl CommandOutcome {
    /// Construct an `ExitClass::Ok` (`0`) outcome with both human text and
    /// structured JSON payload nested under `"data"`.
    pub fn ok<T: Serialize>(human: impl Into<String>, data: &T) -> Result<Self> {
        Self::with_class(ExitClass::Ok, Some(human.into()), data)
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
        debug_assert!(
            matches!(exit_class, ExitClass::Ok | ExitClass::Attention),
            "CommandOutcome::Completed is only valid for Ok/Attention outcomes, got {exit_class:?}"
        );
        Ok(Self::Completed {
            exit_class,
            human,
            data: serde_json::to_value(data)?,
        })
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

/// Render a deterministic ASCII table of conflicting config replicas and
/// operator recovery guidance when a command fails with `Diverged` or
/// `LineageDiverged`.
pub fn format_config_conflict_table(replicas: &[ReplicaSummary]) -> String {
    use crate::render::{Align, RenderStyle, Table};

    let mut out = String::new();
    let _ = writeln!(out, "\nConflicting config replicas:");
    let mut table = Table::styled(
        &["REPLICA", "SEQNO", "PAYLOAD_HASH", "PARENT_HASH"],
        &[Align::Left, Align::Right, Align::Left, Align::Left],
        RenderStyle::PLAIN,
        false,
    );
    for r in replicas {
        table.row(vec![
            r.id.to_string(),
            r.seqno.to_string(),
            r.payload_hash.short_hex().to_string(),
            r.parent_hash.short_hex().to_string(),
        ]);
    }
    table.write_to(&mut out);
    let _ = writeln!(
        out,
        "\nInspect replicas with `ferraid inspect-config <pool>`, then resolve with:\n  \
         ferraid pool recover --accept-replica <target> <pool>\n  \
         (<target>: member label such as `data-0`/`parity-0`, `host`, `disk:<uuid>`, UUID, or device path)"
    );
    out
}

/// Emit a classified CLI error centrally:
/// - When `json == true`, writes [`CliJsonErrorEnvelope`] to `out` (stdout).
/// - Otherwise, writes `Error: {err:#}` to `err_out` (stderr), appending a
///   structured conflict replica table if the error chain carries a
///   `ConfigStoreError::Diverged` / `LineageDiverged` with replicas.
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
    } else if let Some(missing_err @ AssembleError::MissingMembers { .. }) =
        err.chain().find_map(|c| c.downcast_ref::<AssembleError>())
    {
        let _ = writeln!(err_out, "error: {missing_err}");
    } else {
        let _ = writeln!(err_out, "Error: {err:#}");
        if let Some(replicas) = err
            .chain()
            .find_map(|c| c.downcast_ref::<ConfigStoreError>())
            .and_then(ConfigStoreError::conflict_replicas)
            .filter(|r| !r.is_empty())
        {
            let _ = write!(err_out, "{}", format_config_conflict_table(replicas));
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
            emit_outcome(
                &CommandOutcome::AlreadyEmitted(ExitClass::Attention),
                true,
                &mut out_noop
            )
            .unwrap(),
            2
        );
        assert!(out_noop.is_empty());

        let attention = CommandOutcome::attention(
            "pool 'tank' degraded",
            &serde_json::json!({"pool": "tank", "degraded": true}),
        )
        .unwrap();
        let mut att_json = Vec::new();
        assert_eq!(emit_outcome(&attention, true, &mut att_json).unwrap(), 2);
        let av: serde_json::Value = serde_json::from_slice(&att_json).unwrap();
        assert_eq!(av["status"], "attention");
        assert_eq!(av["exit_code"], 2);
        assert_eq!(av["data"]["degraded"], true);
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

        // 4. ConfigStoreError::Diverged appends structured conflict replica table on stderr.
        use ferraid_core::config_store::ReplicaId;
        use ferraid_core::meta::{Hash128, MetaPartUuid};
        let div_err: anyhow::Error = ConfigStoreError::Diverged {
            seqno: 2,
            replicas: vec![
                ReplicaSummary {
                    id: ReplicaId::Disk(MetaPartUuid::from_bytes([0x11; 16]).unwrap()),
                    seqno: 2,
                    payload_hash: Hash128([0xaa; 16]),
                    parent_hash: Hash128([0x01; 16]),
                },
                ReplicaSummary {
                    id: ReplicaId::Host(0),
                    seqno: 2,
                    payload_hash: Hash128([0xbb; 16]),
                    parent_hash: Hash128([0x01; 16]),
                },
            ],
        }
        .into();
        let mut out4 = Vec::new();
        let mut err4 = Vec::new();
        assert_eq!(emit_error(&div_err, false, &mut out4, &mut err4), 1);
        assert!(out4.is_empty());
        let err4_s = String::from_utf8(err4).unwrap();
        assert!(err4_s.contains("Conflicting config replicas:"), "{err4_s}");
        assert!(err4_s.contains("host:0"), "{err4_s}");
        assert!(err4_s.contains("aaaaaaaaaaaa"), "{err4_s}");
        assert!(err4_s.contains("bbbbbbbbbbbb"), "{err4_s}");
        assert!(
            err4_s.contains("ferraid pool recover --accept-replica <target> <pool>"),
            "{err4_s}"
        );
    }

    #[test]
    fn emit_error_renders_multi_disk_missing_members_in_human_and_json() {
        use ferraid_core::meta::{MemberRole, MemberState};
        use ferraid_datapath::disk::assemble::MissingMember;

        let missing = vec![
            MissingMember {
                label: "data-1".into(),
                role: MemberRole::Data,
                guid: Guid([0x11; 16]),
                state: MemberState::Ok,
                reason: "missing".into(),
            },
            MissingMember {
                label: "parity-0".into(),
                role: MemberRole::Parity,
                guid: Guid([0x22; 16]),
                state: MemberState::Ok,
                reason: "missing".into(),
            },
        ];

        // 1. Overridable (`up` / `serve` / `pool import` / `pool recover`).
        let overridable_err: anyhow::Error = AssembleError::MissingMembers {
            pool: "tank".into(),
            pool_guid: Guid([0xaa; 16]),
            missing: missing.clone(),
            overridable: true,
        }
        .into();

        let mut human_out = Vec::new();
        let mut human_err = Vec::new();
        assert_eq!(
            emit_error(&overridable_err, false, &mut human_out, &mut human_err),
            1
        );
        assert!(human_out.is_empty());
        let h = String::from_utf8(human_err).unwrap();
        assert!(
            h.contains("error: pool 'tank' is missing 2 expected member(s):"),
            "{h}"
        );
        assert!(h.contains("data-1"), "{h}");
        assert!(h.contains("parity-0"), "{h}");
        assert!(h.contains("--scan-dir"), "{h}");
        assert!(h.contains("FERRAID_SCAN_DIRS"), "{h}");
        assert!(h.contains("--allow-missing-disks"), "{h}");

        let mut json_out = Vec::new();
        let mut json_err = Vec::new();
        assert_eq!(
            emit_error(&overridable_err, true, &mut json_out, &mut json_err),
            1
        );
        assert!(json_err.is_empty());
        let j: serde_json::Value = serde_json::from_slice(&json_out).unwrap();
        assert_eq!(j["status"], "error");
        assert_eq!(j["exit_code"], 1);
        assert_eq!(j["error"]["reason"], "missing_members");
        assert_eq!(j["error"]["pool"], "tank");
        assert_eq!(j["error"]["override_flag"], "--allow-missing-disks");
        assert!(j["error"].get("resolution").is_none());
        let arr = j["error"]["missing_members"].as_array().unwrap();
        assert_eq!(arr.len(), 2);
        assert_eq!(arr[0]["label"], "data-1");
        assert_eq!(arr[0]["role"], "data");
        assert_eq!(arr[0]["reason"], "missing");
        assert_eq!(arr[1]["label"], "parity-0");
        assert_eq!(arr[1]["role"], "parity");

        // 2. Hard-refused (offline mutations such as `disk add` / `disk rebind`).
        let hard_err: anyhow::Error = AssembleError::MissingMembers {
            pool: "tank".into(),
            pool_guid: Guid([0xaa; 16]),
            missing,
            overridable: false,
        }
        .into();

        let mut hard_human_err = Vec::new();
        assert_eq!(
            emit_error(&hard_err, false, &mut Vec::new(), &mut hard_human_err),
            1
        );
        let hh = String::from_utf8(hard_human_err).unwrap();
        assert!(hh.contains("data-1") && hh.contains("parity-0"), "{hh}");
        assert!(
            hh.contains("ferraid disk fail") && hh.contains("ferraid disk replace"),
            "{hh}"
        );
        assert!(!hh.contains("--allow-missing-disks"), "{hh}");

        let mut hard_json_out = Vec::new();
        assert_eq!(
            emit_error(&hard_err, true, &mut hard_json_out, &mut Vec::new()),
            1
        );
        let hj: serde_json::Value = serde_json::from_slice(&hard_json_out).unwrap();
        assert_eq!(hj["error"]["reason"], "missing_members");
        assert_eq!(hj["error"]["pool"], "tank");
        assert!(hj["error"].get("override_flag").is_none());
        let res = hj["error"]["resolution"].as_str().unwrap();
        assert!(res.contains("ferraid disk fail") && res.contains("ferraid disk replace"));
        assert_eq!(hj["error"]["missing_members"].as_array().unwrap().len(), 2);
    }
}
