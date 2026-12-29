//! Unified off-array task checkpoints (`checkpoints.state`) and resume fencing.
//!
//! Tracks active or paused background storage tasks in
//! `<intent_dir>/<pool_id>/checkpoints.state` as an unpadded v2
//! [`SealedFrame`] (`32 + cbor_len` bytes, up to [`TASK_CHECKPOINTS_MAX_BYTES`])
//! carrying up to [`MAX_CHECKPOINT_SLOTS`] (`258`) entries instead of mutating
//! cluster configuration on every checkpoint.
//!
//! On R/W boot, [`compute_resume_plan`] fences resumption against `member_state`,
//! `clean_pause`, pre-recovery healthy parity dirty regions, and (for parity
//! tasks) `parity_epoch` so crashed rebuilds or parity syncs that accepted live
//! guest writes never retain stale stripes below `cursor_bytes`.

use core::fmt;
use std::collections::BTreeSet;

use serde::{Deserialize, Serialize};

use crate::format::cbor::{CborError, CborSchema, bytes16, opt_bytes16};
use crate::format::sealed::{PageRole, SealedFrame};
use crate::meta::{
    IntentPartUuid, MAX_MEMBERS, MemberRole, MemberState, MetaPartUuid, PayloadPartUuid, PoolGuid,
};

/// Maximum number of concurrent checkpoint entries stored in one
/// [`TaskCheckpoints`] table (matches [`MAX_MEMBERS`] = `258`).
pub const MAX_CHECKPOINT_SLOTS: usize = MAX_MEMBERS;

/// Maximum total byte size of an encoded `checkpoints.state` [`SealedFrame`]
/// (including the 32-byte header): `64 KiB`.
pub const TASK_CHECKPOINTS_MAX_BYTES: usize = 64 * 1024;

/// `ClearData` phase 0: zeroing new data disk payload bytes `[0..usable_bytes)`.
pub const CLEAR_PHASE_PAYLOAD: u8 = 0;
/// `ClearData` phase 1: zeroing expanded parity tail `[existing_cover..parity_cover)`.
pub const CLEAR_PHASE_PARITY_TAIL: u8 = 1;

const TASK_KIND_REBUILD_DATA: u8 = 1;
const TASK_KIND_REBUILD_PARITY: u8 = 2;
const TASK_KIND_SYNC_PARITY: u8 = 3;
const TASK_KIND_CLEAR_DATA: u8 = 4;

/// Discriminant for one persisted task checkpoint entry in `checkpoints.state`.
///
/// Values `5` (`Scrub`) and `6` (`Verify`) are reserved for future resumable
/// consistency sweeps and are rejected by v2 decode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum TaskKind {
    RebuildData = TASK_KIND_REBUILD_DATA,
    RebuildParity = TASK_KIND_REBUILD_PARITY,
    SyncParity = TASK_KIND_SYNC_PARITY,
    ClearData = TASK_KIND_CLEAR_DATA,
}

impl TaskKind {
    /// Decode a wire `task_kind` byte (`1..=4`).
    pub const fn from_u8(v: u8) -> Option<Self> {
        match v {
            TASK_KIND_REBUILD_DATA => Some(Self::RebuildData),
            TASK_KIND_REBUILD_PARITY => Some(Self::RebuildParity),
            TASK_KIND_SYNC_PARITY => Some(Self::SyncParity),
            TASK_KIND_CLEAR_DATA => Some(Self::ClearData),
            _ => None,
        }
    }

    /// Member role owned by this task kind.
    pub const fn member_role(self) -> MemberRole {
        match self {
            Self::RebuildData | Self::ClearData => MemberRole::Data,
            Self::RebuildParity | Self::SyncParity => MemberRole::Parity,
        }
    }

    /// True for replacement rebuilds (`RebuildData` or `RebuildParity`), which
    /// are mutually exclusive with `ClearData` and `SyncParity` in one table.
    pub const fn is_rebuild(self) -> bool {
        matches!(self, Self::RebuildData | Self::RebuildParity)
    }

    /// True for tasks that require `clean_pause = false` clearing before R/W
    /// guest I/O starts (`RebuildData`, `RebuildParity`, `SyncParity`).
    pub const fn needs_boot_clean_pause_clear(self) -> bool {
        matches!(
            self,
            Self::RebuildData | Self::RebuildParity | Self::SyncParity
        )
    }
}

// ---- Frozen v2 private wire DTOs (no `#[serde(flatten)]`) ------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
enum ClearPhaseWire {
    Payload,
    ParityTail,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
enum TaskCheckpointWire {
    RebuildData {
        clean_pause: bool,
        #[serde(with = "bytes16")]
        old_part_uuid: [u8; 16],
        #[serde(with = "bytes16")]
        new_part_uuid: [u8; 16],
        #[serde(default, skip_serializing_if = "Option::is_none", with = "opt_bytes16")]
        new_meta_part_uuid: Option<[u8; 16]>,
        cursor_bytes: u64,
    },
    RebuildParity {
        clean_pause: bool,
        #[serde(with = "bytes16")]
        old_part_uuid: [u8; 16],
        #[serde(with = "bytes16")]
        new_part_uuid: [u8; 16],
        #[serde(default, skip_serializing_if = "Option::is_none", with = "opt_bytes16")]
        new_meta_part_uuid: Option<[u8; 16]>,
        #[serde(default, skip_serializing_if = "Option::is_none", with = "opt_bytes16")]
        new_intent_part_uuid: Option<[u8; 16]>,
        cursor_bytes: u64,
        parity_epoch: u64,
    },
    SyncParity {
        clean_pause: bool,
        #[serde(with = "bytes16")]
        part_uuid: [u8; 16],
        #[serde(default, skip_serializing_if = "Option::is_none", with = "opt_bytes16")]
        meta_part_uuid: Option<[u8; 16]>,
        #[serde(default, skip_serializing_if = "Option::is_none", with = "opt_bytes16")]
        intent_part_uuid: Option<[u8; 16]>,
        cursor_bytes: u64,
        parity_epoch: u64,
    },
    ClearData {
        clean_pause: bool,
        phase: ClearPhaseWire,
        #[serde(with = "bytes16")]
        part_uuid: [u8; 16],
        #[serde(default, skip_serializing_if = "Option::is_none", with = "opt_bytes16")]
        meta_part_uuid: Option<[u8; 16]>,
        cursor_bytes: u64,
    },
}

#[doc(hidden)]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TaskCheckpointsWire {
    #[serde(with = "bytes16")]
    array_guid: [u8; 16],
    entries: Vec<TaskCheckpointWire>,
}

/// Specific reason a v2 `TaskCheckpoints` payload failed decoding or validation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CheckpointDecodeError {
    /// CBOR syntax, type, unknown field, or trailing-byte error.
    Cbor(CborError),
    /// Checkpoint table contained zero entries.
    EmptyEntries,
    /// Checkpoint table exceeded [`MAX_CHECKPOINT_SLOTS`].
    TooManyEntries(usize),
    /// A required or present optional UUID was all zeros.
    ZeroUuid,
    /// Two checkpoint entries targeted the same `old_part_uuid`.
    DuplicateMember,
    /// Table illegally mixed `Rebuild*` entries with `ClearData` / `SyncParity`.
    MixedTaskKinds,
    /// An individual [`TaskCheckpoint`] failed structural validation.
    InvalidEntry,
}

impl fmt::Display for CheckpointDecodeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            CheckpointDecodeError::Cbor(e) => write!(f, "{e}"),
            CheckpointDecodeError::EmptyEntries => {
                f.write_str("task checkpoints table must not be empty")
            }
            CheckpointDecodeError::TooManyEntries(n) => {
                write!(
                    f,
                    "task checkpoints entry count {n} exceeds max {MAX_CHECKPOINT_SLOTS}"
                )
            }
            CheckpointDecodeError::ZeroUuid => f.write_str("checkpoint UUID must be non-zero"),
            CheckpointDecodeError::DuplicateMember => {
                f.write_str("duplicate old_part_uuid in task checkpoints table")
            }
            CheckpointDecodeError::MixedTaskKinds => {
                f.write_str("task checkpoints cannot mix rebuild with clear/sync entries")
            }
            CheckpointDecodeError::InvalidEntry => f.write_str("invalid task checkpoint entry"),
        }
    }
}

impl std::error::Error for CheckpointDecodeError {}

impl From<CborError> for CheckpointDecodeError {
    fn from(e: CborError) -> Self {
        Self::Cbor(e)
    }
}

/// Domain representation of one persisted task checkpoint entry.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TaskCheckpoint {
    pub task_kind: TaskKind,
    pub clean_pause: bool,
    /// `0` for `RebuildData`/`RebuildParity`/`SyncParity`; `0` (`Payload`) or
    /// `1` (`ParityTail`) for `ClearData`.
    pub phase: u8,
    pub old_part_uuid: PayloadPartUuid,
    /// Equal to `old_part_uuid` for `ClearData`, `SyncParity`, and self-replace.
    pub new_part_uuid: PayloadPartUuid,
    pub new_meta_part_uuid: Option<MetaPartUuid>,
    /// Always `None` for `RebuildData` and `ClearData`.
    pub new_intent_part_uuid: Option<IntentPartUuid>,
    /// Byte offset checkpoint (aligned to `io_align` in production).
    pub cursor_bytes: u64,
    /// Always `0` for `RebuildData` and `ClearData`.
    pub parity_epoch: u64,
}

impl TaskCheckpoint {
    /// Validate single-entry structural invariants shared by encode and decode.
    pub fn is_valid(&self) -> bool {
        match self.task_kind {
            TaskKind::RebuildData => {
                self.phase == 0 && self.new_intent_part_uuid.is_none() && self.parity_epoch == 0
            }
            TaskKind::RebuildParity => self.phase == 0,
            TaskKind::SyncParity => self.phase == 0 && self.old_part_uuid == self.new_part_uuid,
            TaskKind::ClearData => {
                self.phase <= CLEAR_PHASE_PARITY_TAIL
                    && self.old_part_uuid == self.new_part_uuid
                    && self.new_intent_part_uuid.is_none()
                    && self.parity_epoch == 0
            }
        }
    }

    fn to_wire(&self) -> Result<TaskCheckpointWire, CheckpointDecodeError> {
        if !self.is_valid() {
            return Err(CheckpointDecodeError::InvalidEntry);
        }
        let meta_opt = self.new_meta_part_uuid.map(|u| *u.as_bytes());
        let intent_opt = self.new_intent_part_uuid.map(|u| *u.as_bytes());
        Ok(match self.task_kind {
            TaskKind::RebuildData => TaskCheckpointWire::RebuildData {
                clean_pause: self.clean_pause,
                old_part_uuid: *self.old_part_uuid.as_bytes(),
                new_part_uuid: *self.new_part_uuid.as_bytes(),
                new_meta_part_uuid: meta_opt,
                cursor_bytes: self.cursor_bytes,
            },
            TaskKind::RebuildParity => TaskCheckpointWire::RebuildParity {
                clean_pause: self.clean_pause,
                old_part_uuid: *self.old_part_uuid.as_bytes(),
                new_part_uuid: *self.new_part_uuid.as_bytes(),
                new_meta_part_uuid: meta_opt,
                new_intent_part_uuid: intent_opt,
                cursor_bytes: self.cursor_bytes,
                parity_epoch: self.parity_epoch,
            },
            TaskKind::SyncParity => TaskCheckpointWire::SyncParity {
                clean_pause: self.clean_pause,
                part_uuid: *self.old_part_uuid.as_bytes(),
                meta_part_uuid: meta_opt,
                intent_part_uuid: intent_opt,
                cursor_bytes: self.cursor_bytes,
                parity_epoch: self.parity_epoch,
            },
            TaskKind::ClearData => TaskCheckpointWire::ClearData {
                clean_pause: self.clean_pause,
                phase: match self.phase {
                    CLEAR_PHASE_PAYLOAD => ClearPhaseWire::Payload,
                    CLEAR_PHASE_PARITY_TAIL => ClearPhaseWire::ParityTail,
                    _ => return Err(CheckpointDecodeError::InvalidEntry),
                },
                part_uuid: *self.old_part_uuid.as_bytes(),
                meta_part_uuid: meta_opt,
                cursor_bytes: self.cursor_bytes,
            },
        })
    }

    fn try_from_wire(wire: TaskCheckpointWire) -> Result<Self, CheckpointDecodeError> {
        let opt_meta =
            |m: Option<[u8; 16]>| -> Result<Option<MetaPartUuid>, CheckpointDecodeError> {
                match m {
                    Some(raw) => MetaPartUuid::try_from_bytes(raw)
                        .ok_or(CheckpointDecodeError::ZeroUuid)
                        .map(Some),
                    None => Ok(None),
                }
            };
        let opt_intent =
            |i: Option<[u8; 16]>| -> Result<Option<IntentPartUuid>, CheckpointDecodeError> {
                match i {
                    Some(raw) => IntentPartUuid::try_from_bytes(raw)
                        .ok_or(CheckpointDecodeError::ZeroUuid)
                        .map(Some),
                    None => Ok(None),
                }
            };

        let entry = match wire {
            TaskCheckpointWire::RebuildData {
                clean_pause,
                old_part_uuid,
                new_part_uuid,
                new_meta_part_uuid,
                cursor_bytes,
            } => Self {
                task_kind: TaskKind::RebuildData,
                clean_pause,
                phase: 0,
                old_part_uuid: PayloadPartUuid::try_from_bytes(old_part_uuid)
                    .ok_or(CheckpointDecodeError::ZeroUuid)?,
                new_part_uuid: PayloadPartUuid::try_from_bytes(new_part_uuid)
                    .ok_or(CheckpointDecodeError::ZeroUuid)?,
                new_meta_part_uuid: opt_meta(new_meta_part_uuid)?,
                new_intent_part_uuid: None,
                cursor_bytes,
                parity_epoch: 0,
            },
            TaskCheckpointWire::RebuildParity {
                clean_pause,
                old_part_uuid,
                new_part_uuid,
                new_meta_part_uuid,
                new_intent_part_uuid,
                cursor_bytes,
                parity_epoch,
            } => Self {
                task_kind: TaskKind::RebuildParity,
                clean_pause,
                phase: 0,
                old_part_uuid: PayloadPartUuid::try_from_bytes(old_part_uuid)
                    .ok_or(CheckpointDecodeError::ZeroUuid)?,
                new_part_uuid: PayloadPartUuid::try_from_bytes(new_part_uuid)
                    .ok_or(CheckpointDecodeError::ZeroUuid)?,
                new_meta_part_uuid: opt_meta(new_meta_part_uuid)?,
                new_intent_part_uuid: opt_intent(new_intent_part_uuid)?,
                cursor_bytes,
                parity_epoch,
            },
            TaskCheckpointWire::SyncParity {
                clean_pause,
                part_uuid,
                meta_part_uuid,
                intent_part_uuid,
                cursor_bytes,
                parity_epoch,
            } => {
                let pu = PayloadPartUuid::try_from_bytes(part_uuid)
                    .ok_or(CheckpointDecodeError::ZeroUuid)?;
                Self {
                    task_kind: TaskKind::SyncParity,
                    clean_pause,
                    phase: 0,
                    old_part_uuid: pu,
                    new_part_uuid: pu,
                    new_meta_part_uuid: opt_meta(meta_part_uuid)?,
                    new_intent_part_uuid: opt_intent(intent_part_uuid)?,
                    cursor_bytes,
                    parity_epoch,
                }
            }
            TaskCheckpointWire::ClearData {
                clean_pause,
                phase,
                part_uuid,
                meta_part_uuid,
                cursor_bytes,
            } => {
                let pu = PayloadPartUuid::try_from_bytes(part_uuid)
                    .ok_or(CheckpointDecodeError::ZeroUuid)?;
                Self {
                    task_kind: TaskKind::ClearData,
                    clean_pause,
                    phase: match phase {
                        ClearPhaseWire::Payload => CLEAR_PHASE_PAYLOAD,
                        ClearPhaseWire::ParityTail => CLEAR_PHASE_PARITY_TAIL,
                    },
                    old_part_uuid: pu,
                    new_part_uuid: pu,
                    new_meta_part_uuid: opt_meta(meta_part_uuid)?,
                    new_intent_part_uuid: None,
                    cursor_bytes,
                    parity_epoch: 0,
                }
            }
        };
        if !entry.is_valid() {
            return Err(CheckpointDecodeError::InvalidEntry);
        }
        Ok(entry)
    }
}

/// Domain representation of a pool's unified `checkpoints.state` file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TaskCheckpoints {
    pub array_guid: PoolGuid,
    pub entries: Vec<TaskCheckpoint>,
}

fn validate_entries_table(entries: &[TaskCheckpoint]) -> Result<(), CheckpointDecodeError> {
    if entries.is_empty() {
        return Err(CheckpointDecodeError::EmptyEntries);
    }
    if entries.len() > MAX_CHECKPOINT_SLOTS {
        return Err(CheckpointDecodeError::TooManyEntries(entries.len()));
    }
    let mut has_rebuild = false;
    let mut has_clear_or_sync = false;
    let mut seen = BTreeSet::new();
    for e in entries {
        if !e.is_valid() {
            return Err(CheckpointDecodeError::InvalidEntry);
        }
        if e.task_kind.is_rebuild() {
            has_rebuild = true;
        } else {
            has_clear_or_sync = true;
        }
        if !seen.insert(e.old_part_uuid) {
            return Err(CheckpointDecodeError::DuplicateMember);
        }
    }
    if has_rebuild && has_clear_or_sync {
        return Err(CheckpointDecodeError::MixedTaskKinds);
    }
    Ok(())
}

impl TaskCheckpoints {
    /// Construct a validated single-entry checkpoint table.
    pub fn single(array_guid: PoolGuid, entry: TaskCheckpoint) -> Self {
        Self {
            array_guid,
            entries: vec![entry],
        }
    }

    /// True iff all entries and table-level invariants (non-empty `1..=258`,
    /// per-entry rules, no duplicate `old_part_uuid`, `Rebuild*` mutually
    /// exclusive with `ClearData`/`SyncParity`) hold.
    pub fn is_valid(&self) -> bool {
        validate_entries_table(&self.entries).is_ok()
    }

    /// Validate, encode as CBOR, and seal into an unpadded host-file frame of
    /// exact length `32 + cbor_len`. Returns `None` if `self` violates any
    /// table/entry invariant.
    pub fn encode_bytes(&self) -> Option<Vec<u8>> {
        SealedFrame::encode_bytes(self).ok()
    }

    /// Verify framing, checksum, strict CBOR schema, GUIDs, and table
    /// invariants on an unpadded host-file frame (`32 + cbor_len` bytes).
    pub fn decode_bytes(buf: &[u8]) -> Option<Self> {
        SealedFrame::decode_bytes::<Self>(buf, ()).ok()
    }
}

impl CborSchema for TaskCheckpoints {
    type Wire = TaskCheckpointsWire;
    type Context = ();
    type Error = CheckpointDecodeError;
    const ROLE: PageRole = PageRole::TaskCheckpoints;
    const MAX_SLOT_BYTES: usize = TASK_CHECKPOINTS_MAX_BYTES;

    fn from_wire(wire: TaskCheckpointsWire, _ctx: ()) -> Result<Self, Self::Error> {
        let array_guid =
            PoolGuid::try_from_bytes(wire.array_guid).ok_or(CheckpointDecodeError::ZeroUuid)?;
        if wire.entries.is_empty() {
            return Err(CheckpointDecodeError::EmptyEntries);
        }
        if wire.entries.len() > MAX_CHECKPOINT_SLOTS {
            return Err(CheckpointDecodeError::TooManyEntries(wire.entries.len()));
        }
        let mut entries = Vec::with_capacity(wire.entries.len());
        for w in wire.entries {
            entries.push(TaskCheckpoint::try_from_wire(w)?);
        }
        validate_entries_table(&entries)?;
        Ok(Self {
            array_guid,
            entries,
        })
    }

    fn to_wire(&self) -> Result<TaskCheckpointsWire, Self::Error> {
        validate_entries_table(&self.entries)?;
        let mut entries = Vec::with_capacity(self.entries.len());
        for e in &self.entries {
            entries.push(e.to_wire()?);
        }
        Ok(TaskCheckpointsWire {
            array_guid: *self.array_guid.as_bytes(),
            entries,
        })
    }
}

/// Boot-time plan computed from one [`TaskCheckpoint`] and current array/intent
/// state.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ResumeDecision {
    /// Checkpoint does not match the member's role/state or fails invariants;
    /// discard it.
    Invalid,
    /// Task must restart from byte offset `0`.
    RestartFromZero,
    /// Resume directly at `cursor_bytes` without a dirty-region pre-sweep.
    ResumeAt(u64),
    /// Recompute every stripe in `regions` (dirty below `cursor_bytes`) onto
    /// the rebuilding/syncing member before resuming linearly at `cursor_bytes`.
    RecomputeRegionsThenResume {
        regions: Vec<u64>,
        cursor_bytes: u64,
    },
}

/// Fence one checkpoint `entry` against the member's committed `(role, state,
/// parity_epoch)` and pre-recovery healthy parity dirty regions.
pub fn compute_resume_plan(
    entry: &TaskCheckpoint,
    member_role: MemberRole,
    member_state: MemberState,
    current_parity_epoch: u64,
    boot_dirty_regions: Option<&[u64]>,
    region_size: u64,
) -> ResumeDecision {
    if !entry.is_valid() || entry.task_kind.member_role() != member_role {
        return ResumeDecision::Invalid;
    }
    match (entry.task_kind, member_state) {
        (TaskKind::RebuildData | TaskKind::RebuildParity, MemberState::Failed) => {}
        (TaskKind::SyncParity, MemberState::Syncing) => {}
        (TaskKind::ClearData, MemberState::Clearing) => {
            // Online zeroing is idempotent and neither guest writes nor
            // degraded reconstruction write to a Clearing disk or expanded
            // parity tail; flushed cursor progress always resumes directly.
            return ResumeDecision::ResumeAt(entry.cursor_bytes);
        }
        _ => return ResumeDecision::Invalid,
    }

    if matches!(
        entry.task_kind,
        TaskKind::RebuildParity | TaskKind::SyncParity
    ) && entry.parity_epoch != current_parity_epoch
    {
        return ResumeDecision::RestartFromZero;
    }

    if entry.clean_pause {
        return ResumeDecision::ResumeAt(entry.cursor_bytes);
    }
    let Some(dirty) = boot_dirty_regions else {
        return ResumeDecision::RestartFromZero;
    };
    if region_size == 0 {
        return ResumeDecision::RestartFromZero;
    }
    let mut regions: Vec<u64> = dirty
        .iter()
        .copied()
        .filter(|&r| r.saturating_mul(region_size) < entry.cursor_bytes)
        .collect();
    regions.sort_unstable();
    regions.dedup();
    if regions.is_empty() {
        ResumeDecision::ResumeAt(entry.cursor_bytes)
    } else {
        ResumeDecision::RecomputeRegionsThenResume {
            regions,
            cursor_bytes: entry.cursor_bytes,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::format::cbor::encode_to_vec;
    use crate::format::sealed::{FrameError, SEALED_HEADER_LEN, seal_raw_bytes};

    fn pool_guid(seed: u8) -> PoolGuid {
        PoolGuid::from_bytes([seed; 16]).unwrap()
    }

    fn payload_uuid(seed: u8) -> PayloadPartUuid {
        PayloadPartUuid::from_bytes([seed; 16]).unwrap()
    }

    fn meta_uuid(seed: u8) -> MetaPartUuid {
        MetaPartUuid::from_bytes([seed; 16]).unwrap()
    }

    fn intent_uuid(seed: u8) -> IntentPartUuid {
        IntentPartUuid::from_bytes([seed; 16]).unwrap()
    }

    fn unique_payload(tag: u8, idx: u16) -> PayloadPartUuid {
        let mut b = [0u8; 16];
        b[0] = tag;
        b[1..3].copy_from_slice(&idx.to_le_bytes());
        PayloadPartUuid::from_bytes(b).unwrap()
    }

    fn unique_meta(tag: u8, idx: u16) -> MetaPartUuid {
        let mut b = [0u8; 16];
        b[0] = tag;
        b[1..3].copy_from_slice(&idx.to_le_bytes());
        MetaPartUuid::from_bytes(b).unwrap()
    }

    fn unique_intent(tag: u8, idx: u16) -> IntentPartUuid {
        let mut b = [0u8; 16];
        b[0] = tag;
        b[1..3].copy_from_slice(&idx.to_le_bytes());
        IntentPartUuid::from_bytes(b).unwrap()
    }

    fn sample_entry(task_kind: TaskKind, clean_pause: bool) -> TaskCheckpoint {
        let old = payload_uuid(0x22);
        let new = match task_kind {
            TaskKind::ClearData | TaskKind::SyncParity => old,
            TaskKind::RebuildData | TaskKind::RebuildParity => payload_uuid(0x33),
        };
        let (new_intent, parity_epoch) = match task_kind {
            TaskKind::RebuildData | TaskKind::ClearData => (None, 0),
            TaskKind::RebuildParity | TaskKind::SyncParity => (Some(intent_uuid(0x55)), 7),
        };
        TaskCheckpoint {
            task_kind,
            clean_pause,
            phase: 0,
            old_part_uuid: old,
            new_part_uuid: new,
            new_meta_part_uuid: Some(meta_uuid(0x44)),
            new_intent_part_uuid: new_intent,
            cursor_bytes: 150 * 4096,
            parity_epoch,
        }
    }

    #[test]
    fn unpadded_exact_length_roundtrip_and_single_bit_flip_rejection() {
        let mut clear = sample_entry(TaskKind::ClearData, false);
        clear.old_part_uuid = payload_uuid(0x21);
        clear.new_part_uuid = payload_uuid(0x21);
        clear.phase = CLEAR_PHASE_PARITY_TAIL;
        let sync = sample_entry(TaskKind::SyncParity, true);
        let table = TaskCheckpoints {
            array_guid: pool_guid(0x11),
            entries: vec![clear, sync],
        };
        let encoded = table.encode_bytes().expect("valid table encodes");
        let payload_len =
            SealedFrame::inspect_header::<TaskCheckpoints>(&encoded).expect("valid header");
        assert_eq!(encoded.len(), SEALED_HEADER_LEN + payload_len);
        assert!(encoded.len() < 4096, "host file must be unpadded");
        assert_eq!(TaskCheckpoints::decode_bytes(&encoded), Some(table.clone()));
        assert_eq!(
            TaskCheckpoints::decode_bytes(&encoded[..encoded.len() - 1]),
            None
        );

        let mut with_extra = encoded.clone();
        with_extra.push(0);
        assert_eq!(
            SealedFrame::decode_bytes::<TaskCheckpoints>(&with_extra, ()),
            Err(FrameError::NonZeroPadding)
        );

        for byte_idx in 0..encoded.len() {
            for bit in 0..8 {
                let mut corrupted = encoded.clone();
                corrupted[byte_idx] ^= 1u8 << bit;
                assert!(
                    TaskCheckpoints::decode_bytes(&corrupted).is_none(),
                    "corrupted byte {byte_idx} bit {bit} accepted"
                );
            }
        }
    }

    #[test]
    fn max_258_entries_roundtrip_including_worst_case_rebuild_parity() {
        // 1. Worst-case 258 RebuildParity entries (largest variant, all optional UUIDs + u64::MAX).
        let worst_entries: Vec<TaskCheckpoint> = (0..MAX_CHECKPOINT_SLOTS as u16)
            .map(|i| TaskCheckpoint {
                task_kind: TaskKind::RebuildParity,
                clean_pause: i % 2 == 0,
                phase: 0,
                old_part_uuid: unique_payload(0x10, i + 1),
                new_part_uuid: unique_payload(0x20, i + 1),
                new_meta_part_uuid: Some(unique_meta(0x30, i + 1)),
                new_intent_part_uuid: Some(unique_intent(0x40, i + 1)),
                cursor_bytes: u64::MAX - u64::from(i),
                parity_epoch: u64::MAX - u64::from(i),
            })
            .collect();
        let worst_table = TaskCheckpoints {
            array_guid: pool_guid(0xAB),
            entries: worst_entries,
        };
        let worst_encoded = worst_table
            .encode_bytes()
            .expect("258 worst-case RebuildParity entries must fit inside 64 KiB");
        assert!(
            worst_encoded.len() <= TASK_CHECKPOINTS_MAX_BYTES,
            "258 worst-case checkpoints ({}) must fit inside TASK_CHECKPOINTS_MAX_BYTES ({TASK_CHECKPOINTS_MAX_BYTES})",
            worst_encoded.len()
        );
        assert_eq!(
            TaskCheckpoints::decode_bytes(&worst_encoded),
            Some(worst_table)
        );

        // 2. 255 ClearData + 3 SyncParity = 258 entries.
        let mut mixed = Vec::with_capacity(MAX_CHECKPOINT_SLOTS);
        for i in 0..255u16 {
            let pu = unique_payload(0x50, i + 1);
            mixed.push(TaskCheckpoint {
                task_kind: TaskKind::ClearData,
                clean_pause: i % 2 == 0,
                phase: (i % 2) as u8,
                old_part_uuid: pu,
                new_part_uuid: pu,
                new_meta_part_uuid: if i % 3 == 0 {
                    None
                } else {
                    Some(unique_meta(0x60, i + 1))
                },
                new_intent_part_uuid: None,
                cursor_bytes: u64::from(i) * 4096,
                parity_epoch: 0,
            });
        }
        for j in 0..3u16 {
            let pu = unique_payload(0x70, j + 1);
            mixed.push(TaskCheckpoint {
                task_kind: TaskKind::SyncParity,
                clean_pause: j % 2 == 1,
                phase: 0,
                old_part_uuid: pu,
                new_part_uuid: pu,
                new_meta_part_uuid: Some(unique_meta(0x80, j + 1)),
                new_intent_part_uuid: Some(unique_intent(0x90, j + 1)),
                cursor_bytes: u64::from(j + 1) * 65536,
                parity_epoch: u64::from(j + 1),
            });
        }
        let mixed_table = TaskCheckpoints {
            array_guid: pool_guid(0xCD),
            entries: mixed,
        };
        let mixed_encoded = mixed_table.encode_bytes().unwrap();
        assert_eq!(
            TaskCheckpoints::decode_bytes(&mixed_encoded),
            Some(mixed_table)
        );
    }

    #[test]
    fn golden_v2_checkpoints_bytes_are_stable() {
        const EXPECTED_HEX: &str = concat!(
            "4645525241494400020004001b010000f8608a7426b4acb19b1b76e71329fd67",
            "a26a61727261795f67756964501111111111111111111111111111111167656e",
            "747269657382a5646b696e646a636c6561725f646174616b636c65616e5f7061",
            "757365f46570686173656b7061726974795f7461696c69706172745f75756964",
            "50212121212121212121212121212121216c637572736f725f62797465731910",
            "00a7646b696e646b73796e635f7061726974796b636c65616e5f7061757365f5",
            "69706172745f7575696450222222222222222222222222222222226e6d657461",
            "5f706172745f75756964504444444444444444444444444444444470696e7465",
            "6e745f706172745f7575696450555555555555555555555555555555556c6375",
            "72736f725f62797465731920006c7061726974795f65706f636807",
        );

        let mut clear = sample_entry(TaskKind::ClearData, false);
        clear.old_part_uuid = payload_uuid(0x21);
        clear.new_part_uuid = payload_uuid(0x21);
        clear.phase = CLEAR_PHASE_PARITY_TAIL;
        clear.new_meta_part_uuid = None;
        clear.cursor_bytes = 4096;
        let mut sync = sample_entry(TaskKind::SyncParity, true);
        sync.cursor_bytes = 8192;
        let table = TaskCheckpoints {
            array_guid: pool_guid(0x11),
            entries: vec![clear, sync],
        };
        let encoded = table.encode_bytes().unwrap();
        assert_eq!(encoded.len(), 315);
        let actual_hex: String = encoded.iter().map(|b| format!("{b:02x}")).collect();
        assert_eq!(actual_hex, EXPECTED_HEX);
        assert_eq!(TaskCheckpoints::decode_bytes(&encoded), Some(table));
    }

    #[test]
    fn strict_cbor_rejects_unknown_fields_trailing_bytes_zero_uuids_and_invalid_tables() {
        let base_table = TaskCheckpoints::single(
            pool_guid(0x11),
            sample_entry(TaskKind::RebuildParity, false),
        );
        let base_wire = base_table.to_wire().unwrap();
        let base_cbor = encode_to_vec(&base_wire).unwrap();

        // 1. Trailing CBOR byte inside validly-sealed frame -> CborError::TrailingBytes.
        let mut trailing = base_cbor.clone();
        trailing.push(0x00);
        assert_eq!(
            SealedFrame::decode_bytes::<TaskCheckpoints>(
                &seal_raw_bytes(PageRole::TaskCheckpoints, &trailing),
                ()
            ),
            Err(FrameError::Payload(CheckpointDecodeError::Cbor(
                CborError::TrailingBytes
            )))
        );

        // 2. Unknown CBOR field at top-level and inside each variant.
        let base_val: ciborium::Value = ciborium::from_reader(base_cbor.as_slice()).unwrap();
        let mut top_unknown = base_val.clone();
        top_unknown.as_map_mut().unwrap().push((
            ciborium::Value::Text("rogue".into()),
            ciborium::Value::Bool(true),
        ));
        assert!(matches!(
            SealedFrame::decode_bytes::<TaskCheckpoints>(
                &seal_raw_bytes(
                    PageRole::TaskCheckpoints,
                    &encode_to_vec(&top_unknown).unwrap()
                ),
                ()
            ),
            Err(FrameError::Payload(CheckpointDecodeError::Cbor(
                CborError::Decode(_)
            )))
        ));

        for kind in [
            TaskKind::RebuildData,
            TaskKind::RebuildParity,
            TaskKind::SyncParity,
            TaskKind::ClearData,
        ] {
            let t = TaskCheckpoints::single(pool_guid(0x11), sample_entry(kind, false));
            let cbor = encode_to_vec(&t.to_wire().unwrap()).unwrap();
            let mut val: ciborium::Value = ciborium::from_reader(cbor.as_slice()).unwrap();
            for (k, v) in val.as_map_mut().unwrap() {
                if k.as_text() == Some("entries") {
                    v.as_array_mut().unwrap()[0].as_map_mut().unwrap().push((
                        ciborium::Value::Text("extra_entry_field".into()),
                        ciborium::Value::Integer(1.into()),
                    ));
                }
            }
            assert!(
                matches!(
                    SealedFrame::decode_bytes::<TaskCheckpoints>(
                        &seal_raw_bytes(PageRole::TaskCheckpoints, &encode_to_vec(&val).unwrap()),
                        ()
                    ),
                    Err(FrameError::Payload(CheckpointDecodeError::Cbor(
                        CborError::Decode(_)
                    )))
                ),
                "unknown field in {kind:?} must be rejected"
            );
        }

        // 3. Empty entries and > MAX_CHECKPOINT_SLOTS entries rejected.
        let empty = TaskCheckpointsWire {
            array_guid: [0x11; 16],
            entries: vec![],
        };
        assert_eq!(
            TaskCheckpoints::from_wire(empty, ()),
            Err(CheckpointDecodeError::EmptyEntries)
        );

        let too_many = TaskCheckpointsWire {
            array_guid: [0x11; 16],
            entries: (0..=MAX_CHECKPOINT_SLOTS as u16)
                .map(|i| TaskCheckpointWire::ClearData {
                    clean_pause: false,
                    phase: ClearPhaseWire::Payload,
                    part_uuid: *unique_payload(0x10, i + 1).as_bytes(),
                    meta_part_uuid: None,
                    cursor_bytes: 0,
                })
                .collect(),
        };
        assert_eq!(
            TaskCheckpoints::from_wire(too_many, ()),
            Err(CheckpointDecodeError::TooManyEntries(
                MAX_CHECKPOINT_SLOTS + 1
            ))
        );

        // 4. Zero required UUIDs and Some([0; 16]) optional UUIDs rejected (both CBOR and from_wire).
        let mut zero_guid = base_wire.clone();
        zero_guid.array_guid = [0u8; 16];
        assert_eq!(
            TaskCheckpoints::from_wire(zero_guid, ()),
            Err(CheckpointDecodeError::ZeroUuid)
        );

        let mut zero_old = base_wire.clone();
        if let TaskCheckpointWire::RebuildParity { old_part_uuid, .. } = &mut zero_old.entries[0] {
            *old_part_uuid = [0u8; 16];
        }
        assert_eq!(
            TaskCheckpoints::from_wire(zero_old, ()),
            Err(CheckpointDecodeError::ZeroUuid)
        );

        let mut zero_opt_meta = base_wire.clone();
        if let TaskCheckpointWire::RebuildParity {
            new_meta_part_uuid, ..
        } = &mut zero_opt_meta.entries[0]
        {
            *new_meta_part_uuid = Some([0u8; 16]);
        }
        assert!(matches!(
            SealedFrame::decode_bytes::<TaskCheckpoints>(
                &seal_raw_bytes(
                    PageRole::TaskCheckpoints,
                    &encode_to_vec(&zero_opt_meta).unwrap()
                ),
                ()
            ),
            Err(FrameError::Payload(CheckpointDecodeError::Cbor(
                CborError::Decode(_)
            )))
        ));
        assert_eq!(
            TaskCheckpoints::from_wire(zero_opt_meta, ()),
            Err(CheckpointDecodeError::ZeroUuid)
        );

        let mut zero_opt_intent = base_wire.clone();
        if let TaskCheckpointWire::RebuildParity {
            new_intent_part_uuid,
            ..
        } = &mut zero_opt_intent.entries[0]
        {
            *new_intent_part_uuid = Some([0u8; 16]);
        }
        assert!(matches!(
            SealedFrame::decode_bytes::<TaskCheckpoints>(
                &seal_raw_bytes(
                    PageRole::TaskCheckpoints,
                    &encode_to_vec(&zero_opt_intent).unwrap()
                ),
                ()
            ),
            Err(FrameError::Payload(CheckpointDecodeError::Cbor(
                CborError::Decode(_)
            )))
        ));
        assert_eq!(
            TaskCheckpoints::from_wire(zero_opt_intent, ()),
            Err(CheckpointDecodeError::ZeroUuid)
        );

        // 5. Duplicate old_part_uuid rejected.
        let mut dup = base_wire.clone();
        dup.entries.push(dup.entries[0].clone());
        assert_eq!(
            TaskCheckpoints::from_wire(dup, ()),
            Err(CheckpointDecodeError::DuplicateMember)
        );

        // 6. Rebuild* mixed with ClearData / SyncParity rejected.
        for other_kind in [TaskKind::ClearData, TaskKind::SyncParity] {
            let mut other = sample_entry(other_kind, false);
            other.old_part_uuid = payload_uuid(0x88);
            other.new_part_uuid = payload_uuid(0x88);
            let mut mixed = base_wire.clone();
            mixed.entries.push(other.to_wire().unwrap());
            assert_eq!(
                TaskCheckpoints::from_wire(mixed, ()),
                Err(CheckpointDecodeError::MixedTaskKinds)
            );
        }

        // 7. Optional None meta/intent UUIDs round-trip cleanly.
        let mut none_opts = base_table;
        none_opts.entries[0].new_meta_part_uuid = None;
        none_opts.entries[0].new_intent_part_uuid = None;
        let bytes = none_opts.encode_bytes().unwrap();
        assert_eq!(TaskCheckpoints::decode_bytes(&bytes), Some(none_opts));
    }

    #[test]
    fn compute_resume_plan_covers_all_task_kinds_and_states() {
        let region_size = 64 * 4096; // 256 KiB
        let cursor = 150 * 4096; // 600 KiB: inside region 2 [512..768 KiB)

        // RebuildData requires Data + Failed.
        let rb_data = sample_entry(TaskKind::RebuildData, false);
        assert_eq!(
            compute_resume_plan(
                &rb_data,
                MemberRole::Data,
                MemberState::Ok,
                0,
                None,
                region_size
            ),
            ResumeDecision::Invalid
        );
        assert_eq!(
            compute_resume_plan(
                &rb_data,
                MemberRole::Data,
                MemberState::Clearing,
                0,
                None,
                region_size
            ),
            ResumeDecision::Invalid
        );
        assert_eq!(
            compute_resume_plan(
                &rb_data,
                MemberRole::Parity,
                MemberState::Failed,
                0,
                None,
                region_size
            ),
            ResumeDecision::Invalid
        );
        assert_eq!(
            compute_resume_plan(
                &rb_data,
                MemberRole::Data,
                MemberState::Failed,
                99,
                Some(&[3, 1, 2, 1, 0]),
                region_size
            ),
            ResumeDecision::RecomputeRegionsThenResume {
                regions: vec![0, 1, 2],
                cursor_bytes: cursor,
            }
        );

        // RebuildParity requires Parity + Failed and fences parity_epoch.
        let rb_parity = sample_entry(TaskKind::RebuildParity, false);
        assert_eq!(
            compute_resume_plan(
                &rb_parity,
                MemberRole::Parity,
                MemberState::Syncing,
                7,
                Some(&[0]),
                region_size
            ),
            ResumeDecision::Invalid
        );
        assert_eq!(
            compute_resume_plan(
                &rb_parity,
                MemberRole::Parity,
                MemberState::Failed,
                8,
                Some(&[0]),
                region_size
            ),
            ResumeDecision::RestartFromZero
        );

        // SyncParity requires Parity + Syncing and fences parity_epoch, clean_pause, dirty regions.
        let sync_dirty = sample_entry(TaskKind::SyncParity, false);
        assert_eq!(
            compute_resume_plan(
                &sync_dirty,
                MemberRole::Parity,
                MemberState::Failed,
                7,
                Some(&[0]),
                region_size
            ),
            ResumeDecision::Invalid
        );
        assert_eq!(
            compute_resume_plan(
                &sync_dirty,
                MemberRole::Parity,
                MemberState::Ok,
                7,
                Some(&[0]),
                region_size
            ),
            ResumeDecision::Invalid
        );
        assert_eq!(
            compute_resume_plan(
                &sync_dirty,
                MemberRole::Parity,
                MemberState::Syncing,
                8,
                Some(&[0]),
                region_size
            ),
            ResumeDecision::RestartFromZero
        );
        assert_eq!(
            compute_resume_plan(
                &sync_dirty,
                MemberRole::Parity,
                MemberState::Syncing,
                7,
                None,
                region_size
            ),
            ResumeDecision::RestartFromZero
        );
        assert_eq!(
            compute_resume_plan(
                &sync_dirty,
                MemberRole::Parity,
                MemberState::Syncing,
                7,
                Some(&[3, 2, 0]),
                region_size
            ),
            ResumeDecision::RecomputeRegionsThenResume {
                regions: vec![0, 2],
                cursor_bytes: cursor,
            }
        );
        let sync_clean = sample_entry(TaskKind::SyncParity, true);
        assert_eq!(
            compute_resume_plan(
                &sync_clean,
                MemberRole::Parity,
                MemberState::Syncing,
                7,
                Some(&[0, 1]),
                region_size
            ),
            ResumeDecision::ResumeAt(cursor)
        );

        // ClearData requires Data + Clearing and always resumes directly at cursor_bytes.
        let mut clear = sample_entry(TaskKind::ClearData, false);
        clear.phase = CLEAR_PHASE_PARITY_TAIL;
        assert_eq!(
            compute_resume_plan(
                &clear,
                MemberRole::Data,
                MemberState::Ok,
                0,
                None,
                region_size
            ),
            ResumeDecision::Invalid
        );
        assert_eq!(
            compute_resume_plan(&clear, MemberRole::Data, MemberState::Clearing, 99, None, 0),
            ResumeDecision::ResumeAt(cursor)
        );
    }

    #[test]
    fn prop_compute_resume_plan_invariants() {
        type DirtyInput = Option<Vec<(u8, u64)>>;
        type Case = (
            u8,         // task_kind selector (0..4)
            bool,       // member_is_parity
            u8,         // member_state selector (0..4)
            bool,       // clean_pause
            bool,       // same_epoch
            (u8, u64),  // cursor_bytes selector + raw
            u64,        // state_epoch
            u64,        // mismatch_epoch
            (u8, u64),  // region_size selector + raw
            DirtyInput, // dirty regions (selector + raw)
        );
        bolero::check!(name = "prop_compute_resume_plan_invariants")
            .with_type::<Case>()
            .for_each(
                |(
                    kind_sel,
                    member_is_parity,
                    state_sel,
                    clean_pause,
                    same_epoch,
                    (cursor_sel, cursor_raw),
                    state_epoch,
                    mismatch_epoch,
                    (rsize_sel, rsize_raw),
                    dirty_opt,
                )| {
                    let task_kind = match kind_sel % 4 {
                        0 => TaskKind::RebuildData,
                        1 => TaskKind::RebuildParity,
                        2 => TaskKind::SyncParity,
                        _ => TaskKind::ClearData,
                    };
                    let member_role = if *member_is_parity {
                        MemberRole::Parity
                    } else {
                        MemberRole::Data
                    };
                    let member_state = match state_sel % 4 {
                        0 => MemberState::Ok,
                        1 => MemberState::Failed,
                        2 => MemberState::Clearing,
                        _ => MemberState::Syncing,
                    };
                    let cursor_bytes = match cursor_sel {
                        0..=191 => (cursor_raw % 513) * 4096,
                        192..=223 => u64::MAX,
                        _ => *cursor_raw,
                    };
                    let entry_epoch = match task_kind {
                        TaskKind::RebuildData | TaskKind::ClearData => 0,
                        TaskKind::RebuildParity | TaskKind::SyncParity => *state_epoch,
                    };
                    let current_epoch = if *same_epoch {
                        entry_epoch
                    } else if *mismatch_epoch == entry_epoch {
                        entry_epoch.wrapping_add(1)
                    } else {
                        *mismatch_epoch
                    };
                    let region_size = match rsize_sel {
                        0..=31 => 0,
                        32..=207 => ((rsize_raw % 64) + 1) * 4096,
                        208..=231 => u64::MAX,
                        _ => *rsize_raw,
                    };
                    let dirty_vec: Option<Vec<u64>> = dirty_opt.as_ref().map(|items| {
                        items
                            .iter()
                            .map(|(sel, raw)| match sel {
                                0..=191 => raw % 32,
                                192..=223 => u64::MAX,
                                _ => *raw,
                            })
                            .collect()
                    });
                    let old_pu = payload_uuid(0x22);
                    let new_pu = match task_kind {
                        TaskKind::ClearData | TaskKind::SyncParity => old_pu,
                        TaskKind::RebuildData | TaskKind::RebuildParity => payload_uuid(0x33),
                    };
                    let entry = TaskCheckpoint {
                        task_kind,
                        clean_pause: *clean_pause,
                        phase: 0,
                        old_part_uuid: old_pu,
                        new_part_uuid: new_pu,
                        new_meta_part_uuid: None,
                        new_intent_part_uuid: None,
                        cursor_bytes,
                        parity_epoch: entry_epoch,
                    };
                    let dirty_slice = dirty_vec.as_deref();
                    let decision = compute_resume_plan(
                        &entry,
                        member_role,
                        member_state,
                        current_epoch,
                        dirty_slice,
                        region_size,
                    );

                    let expected_valid = matches!(
                        (task_kind, member_role, member_state),
                        (TaskKind::RebuildData, MemberRole::Data, MemberState::Failed)
                            | (
                                TaskKind::RebuildParity,
                                MemberRole::Parity,
                                MemberState::Failed
                            )
                            | (
                                TaskKind::SyncParity,
                                MemberRole::Parity,
                                MemberState::Syncing
                            )
                            | (TaskKind::ClearData, MemberRole::Data, MemberState::Clearing)
                    );
                    if !expected_valid {
                        assert_eq!(decision, ResumeDecision::Invalid);
                        return;
                    }
                    assert_ne!(decision, ResumeDecision::Invalid);

                    if task_kind == TaskKind::ClearData {
                        assert_eq!(decision, ResumeDecision::ResumeAt(cursor_bytes));
                        return;
                    }
                    if matches!(task_kind, TaskKind::RebuildParity | TaskKind::SyncParity)
                        && entry_epoch != current_epoch
                    {
                        assert_eq!(decision, ResumeDecision::RestartFromZero);
                        return;
                    }
                    if *clean_pause {
                        assert_eq!(decision, ResumeDecision::ResumeAt(cursor_bytes));
                        return;
                    }
                    let Some(dirty) = dirty_slice else {
                        assert_eq!(decision, ResumeDecision::RestartFromZero);
                        return;
                    };
                    if region_size == 0 {
                        assert_eq!(decision, ResumeDecision::RestartFromZero);
                        return;
                    }
                    let expected: Vec<u64> = {
                        let mut v: Vec<u64> = dirty
                            .iter()
                            .copied()
                            .filter(|&r| r.saturating_mul(region_size) < cursor_bytes)
                            .collect();
                        v.sort_unstable();
                        v.dedup();
                        v
                    };
                    match decision {
                        ResumeDecision::ResumeAt(c) => {
                            assert_eq!(c, cursor_bytes);
                            assert!(expected.is_empty());
                        }
                        ResumeDecision::RecomputeRegionsThenResume {
                            regions,
                            cursor_bytes: c,
                        } => {
                            assert_eq!(c, cursor_bytes);
                            assert!(!regions.is_empty());
                            assert!(regions.windows(2).all(|w| w[0] < w[1]));
                            assert!(
                                regions
                                    .iter()
                                    .all(|&r| r.saturating_mul(region_size) < cursor_bytes)
                            );
                            assert_eq!(regions, expected);
                        }
                        other => panic!("unexpected resume decision: {other:?}"),
                    }
                },
            );
    }
}
