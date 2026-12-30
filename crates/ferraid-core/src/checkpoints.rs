//! Unified off-array task checkpoints + last-sweep summary (`checkpoints.state`)
//! and boot-time resume fencing.
//!
//! Persisted in `<intent_dir>/<pool_id>/checkpoints.state` as a `1 MiB`
//! contiguous A/B container ([`CHECKPOINTS_LAYOUT`], `512 KiB` per slot)
//! carrying up to [`MAX_MEMBERS`] (`258`) active task checkpoint entries plus
//! the most recent `scrub`/`verify` [`LastSweepSummary`].

use serde::{Deserialize, Serialize};

use crate::array::status::{JobTerminalState, LastSweepSummary, OpKind};
use crate::blockdev::{AlignedBuf, BlockDev, DevResult};
use crate::format::ab_slot::{AbLayout, AbSlot, AbSlotWriteError, META_SLOT_BYTES};
use crate::format::sealed::{Cbor, CborError, FrameError, PageRole, SealedFrame};
use crate::meta::{
    IntentPartUuid, MAX_MEMBERS, MemberRole, MemberState, MetaPartUuid, PayloadPartUuid, PoolGuid,
};

/// Contiguous A/B layout for `checkpoints.state` (`512 KiB` per slot, `1 MiB` container).
pub const CHECKPOINTS_LAYOUT: AbLayout = AbLayout::meta(PageRole::TaskCheckpoints);

/// Minimum backing file size required for `checkpoints.state` (`1 MiB`).
pub const CHECKPOINTS_MIN_BYTES: u64 = CHECKPOINTS_LAYOUT.min_container_bytes();

/// `ClearData` phase 0: zeroing new data disk payload bytes `[0..usable_bytes)`.
pub const CLEAR_PHASE_PAYLOAD: u8 = 0;
/// `ClearData` phase 1: zeroing expanded parity tail `[existing_cover..parity_cover)`.
pub const CLEAR_PHASE_PARITY_TAIL: u8 = 1;

/// Discriminant for one persisted task checkpoint entry in `checkpoints.state`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TaskKind {
    RebuildData,
    #[serde(alias = "rebuild_parity")]
    ReplaceParity,
    SyncParity,
    ClearData,
}

impl TaskKind {
    /// Member role owned by this task kind.
    pub const fn member_role(self) -> MemberRole {
        match self {
            Self::RebuildData | Self::ClearData => MemberRole::Data,
            Self::ReplaceParity | Self::SyncParity => MemberRole::Parity,
        }
    }

    /// True for replacement tasks (`RebuildData` or `ReplaceParity`), which
    /// are mutually exclusive with `ClearData` and `SyncParity` in one table.
    pub const fn is_replacement(self) -> bool {
        matches!(self, Self::RebuildData | Self::ReplaceParity)
    }

    /// True for tasks that require `clean_pause = false` clearing before R/W
    /// guest I/O starts (`RebuildData`, `ReplaceParity`, `SyncParity`).
    pub const fn needs_boot_clean_pause_clear(self) -> bool {
        matches!(
            self,
            Self::RebuildData | Self::ReplaceParity | Self::SyncParity
        )
    }
}

/// Domain representation of one persisted task checkpoint entry.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TaskCheckpoint {
    pub task_kind: TaskKind,
    pub clean_pause: bool,
    /// `0` for `RebuildData`/`ReplaceParity`/`SyncParity`; `0` (`Payload`) or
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
            TaskKind::ReplaceParity => self.phase == 0,
            TaskKind::SyncParity => self.phase == 0 && self.old_part_uuid == self.new_part_uuid,
            TaskKind::ClearData => {
                self.phase <= CLEAR_PHASE_PARITY_TAIL
                    && self.old_part_uuid == self.new_part_uuid
                    && self.new_intent_part_uuid.is_none()
                    && self.parity_epoch == 0
            }
        }
    }
}

/// Domain representation of a pool's unified `checkpoints.state` file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TaskCheckpoints {
    pub array_guid: PoolGuid,
    pub entries: Vec<TaskCheckpoint>,
    pub last_sweep: Option<LastSweepSummary>,
}

/// Decoded A/B slot carrying monotonic `epoch` alongside [`TaskCheckpoints`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecodedTaskCheckpoints {
    pub epoch: u64,
    pub state: TaskCheckpoints,
}

fn entries_are_table_valid(entries: &[TaskCheckpoint]) -> bool {
    if entries.len() > MAX_MEMBERS {
        return false;
    }
    let mut has_rebuild = false;
    let mut has_clear_or_sync = false;
    for (idx, e) in entries.iter().enumerate() {
        if !e.is_valid() {
            return false;
        }
        if e.task_kind.is_replacement() {
            has_rebuild = true;
        } else {
            has_clear_or_sync = true;
        }
        if entries[..idx]
            .iter()
            .any(|prev| prev.old_part_uuid == e.old_part_uuid)
        {
            return false;
        }
    }
    !(has_rebuild && has_clear_or_sync)
}

fn last_sweep_is_valid(summary: &LastSweepSummary) -> bool {
    matches!(summary.op, OpKind::Scrub | OpKind::Verify)
}

impl TaskCheckpoints {
    /// Construct a single-entry checkpoint table with no `last_sweep`.
    pub fn single(array_guid: PoolGuid, entry: TaskCheckpoint) -> Self {
        Self {
            array_guid,
            entries: vec![entry],
            last_sweep: None,
        }
    }

    /// Construct an empty checkpoint table (`entries: []`, `last_sweep: None`).
    pub fn empty(array_guid: PoolGuid) -> Self {
        Self {
            array_guid,
            entries: Vec::new(),
            last_sweep: None,
        }
    }

    /// True iff all entries (`0..=MAX_MEMBERS`, unique `old_part_uuid`, no
    /// `Rebuild*` + `ClearData`/`SyncParity` mix) and optional `last_sweep`
    /// (`Scrub` or `Verify`) are valid.
    pub fn is_valid(&self) -> bool {
        entries_are_table_valid(&self.entries)
            && self.last_sweep.as_ref().is_none_or(last_sweep_is_valid)
    }
}

// ---- Frozen v2 CBOR storage DTOs -------------------------------------------

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct CheckpointsDoc {
    epoch: u64,
    array_guid: PoolGuid,
    entries: Vec<CheckpointEntryDoc>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    last_sweep: Option<LastSweepDoc>,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct CheckpointEntryDoc {
    task_kind: TaskKind,
    clean_pause: bool,
    phase: u8,
    old_part_uuid: PayloadPartUuid,
    new_part_uuid: PayloadPartUuid,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    new_meta_part_uuid: Option<MetaPartUuid>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    new_intent_part_uuid: Option<IntentPartUuid>,
    cursor_bytes: u64,
    parity_epoch: u64,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
enum TerminalStateDoc {
    Succeeded,
    Cancelled,
    Interrupted,
    Failed { message: String },
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct LastSweepDoc {
    op: OpKind,
    finished_at_unix_ms: u64,
    duration_ms: u64,
    clean_bytes: u64,
    mismatched_bytes: u64,
    repaired_parity: u64,
    repaired_bytes: u64,
    terminal: TerminalStateDoc,
}

impl CheckpointsDoc {
    fn from_state(epoch: u64, state: &TaskCheckpoints) -> Self {
        Self {
            epoch,
            array_guid: state.array_guid,
            entries: state
                .entries
                .iter()
                .map(|e| CheckpointEntryDoc {
                    task_kind: e.task_kind,
                    clean_pause: e.clean_pause,
                    phase: e.phase,
                    old_part_uuid: e.old_part_uuid,
                    new_part_uuid: e.new_part_uuid,
                    new_meta_part_uuid: e.new_meta_part_uuid,
                    new_intent_part_uuid: e.new_intent_part_uuid,
                    cursor_bytes: e.cursor_bytes,
                    parity_epoch: e.parity_epoch,
                })
                .collect(),
            last_sweep: state.last_sweep.as_ref().map(|s| LastSweepDoc {
                op: s.op,
                finished_at_unix_ms: s.finished_at_unix_ms,
                duration_ms: s.duration_ms,
                clean_bytes: s.clean_bytes,
                mismatched_bytes: s.mismatched_bytes,
                repaired_parity: s.repaired_parity,
                repaired_bytes: s.repaired_bytes,
                terminal: match &s.terminal {
                    JobTerminalState::Succeeded => TerminalStateDoc::Succeeded,
                    JobTerminalState::Cancelled => TerminalStateDoc::Cancelled,
                    JobTerminalState::Interrupted => TerminalStateDoc::Interrupted,
                    JobTerminalState::Failed { message } => TerminalStateDoc::Failed {
                        message: message.clone(),
                    },
                },
            }),
        }
    }

    fn try_into_decoded(self, expect_guid: Option<PoolGuid>) -> Result<DecodedTaskCheckpoints, ()> {
        if self.epoch == 0 {
            return Err(());
        }
        if let Some(expected) = expect_guid
            && self.array_guid != expected
        {
            return Err(());
        }
        let entries: Vec<TaskCheckpoint> = self
            .entries
            .into_iter()
            .map(|e| TaskCheckpoint {
                task_kind: e.task_kind,
                clean_pause: e.clean_pause,
                phase: e.phase,
                old_part_uuid: e.old_part_uuid,
                new_part_uuid: e.new_part_uuid,
                new_meta_part_uuid: e.new_meta_part_uuid,
                new_intent_part_uuid: e.new_intent_part_uuid,
                cursor_bytes: e.cursor_bytes,
                parity_epoch: e.parity_epoch,
            })
            .collect();
        let last_sweep = self.last_sweep.map(|s| LastSweepSummary {
            op: s.op,
            finished_at_unix_ms: s.finished_at_unix_ms,
            duration_ms: s.duration_ms,
            clean_bytes: s.clean_bytes,
            mismatched_bytes: s.mismatched_bytes,
            repaired_parity: s.repaired_parity,
            repaired_bytes: s.repaired_bytes,
            terminal: match s.terminal {
                TerminalStateDoc::Succeeded => JobTerminalState::Succeeded,
                TerminalStateDoc::Cancelled => JobTerminalState::Cancelled,
                TerminalStateDoc::Interrupted => JobTerminalState::Interrupted,
                TerminalStateDoc::Failed { message } => JobTerminalState::Failed { message },
            },
        });
        let state = TaskCheckpoints {
            array_guid: self.array_guid,
            entries,
            last_sweep,
        };
        if !state.is_valid() {
            return Err(());
        }
        Ok(DecodedTaskCheckpoints {
            epoch: self.epoch,
            state,
        })
    }
}

impl DecodedTaskCheckpoints {
    /// Encode into a sealed 4 KiB-aligned slot buffer (`None` if `epoch == 0`
    /// or `!state.is_valid()`).
    pub fn encode_slot(&self) -> Option<AlignedBuf> {
        if self.epoch == 0 || !self.state.is_valid() {
            return None;
        }
        let doc = CheckpointsDoc::from_state(self.epoch, &self.state);
        SealedFrame::encode_to_aligned::<Cbor<CheckpointsDoc>>(
            PageRole::TaskCheckpoints,
            &doc,
            META_SLOT_BYTES as usize,
        )
        .ok()
    }

    /// Verify framing, checksum, zero-padding, CBOR schema, and table invariants
    /// on one sealed checkpoints slot buffer.
    pub fn decode_slot(buf: &[u8], expect_guid: Option<PoolGuid>) -> Option<Self> {
        let doc = SealedFrame::decode_aligned::<Cbor<CheckpointsDoc>>(
            PageRole::TaskCheckpoints,
            buf,
            META_SLOT_BYTES as usize,
        )
        .ok()?;
        doc.try_into_decoded(expect_guid).ok()
    }
}

/// Read the highest-epoch valid checkpoints slot from `dev` under [`CHECKPOINTS_LAYOUT`].
pub async fn read_checkpoints_dev<D: BlockDev>(
    dev: &D,
    expect_guid: Option<PoolGuid>,
) -> DevResult<Option<(AbSlot, DecodedTaskCheckpoints)>> {
    AbSlot::open::<Cbor<CheckpointsDoc>, _, _, D>(dev, CHECKPOINTS_LAYOUT, |doc| {
        doc.try_into_decoded(expect_guid).map(|d| (d.epoch, d))
    })
    .await
}

/// Lockless reader for `checkpoints.state` with 1 bounded ABA retry.
/// Returns `(winner, both_blank)`.
pub async fn read_checkpoints_dev_lockless<D: BlockDev>(
    dev: &D,
    expect_guid: Option<PoolGuid>,
) -> DevResult<(Option<(AbSlot, DecodedTaskCheckpoints)>, bool)> {
    AbSlot::open_lockless::<Cbor<CheckpointsDoc>, _, _, D>(dev, CHECKPOINTS_LAYOUT, |doc| {
        doc.try_into_decoded(expect_guid).map(|d| (d.epoch, d))
    })
    .await
}

/// Persist `state` into the inactive A/B slot of `dev` (or initialize both
/// slots if `dev` is blank/corrupt/unowned) and flush. Returns the committed epoch.
pub async fn write_checkpoints_dev<D: BlockDev>(
    dev: &D,
    state: &TaskCheckpoints,
) -> Result<u64, AbSlotWriteError<CborError>> {
    if !state.is_valid() {
        return Err(AbSlotWriteError::Frame(FrameError::Payload(
            CborError::Codec("invalid task checkpoints".into()),
        )));
    }
    let existing = read_checkpoints_dev(dev, Some(state.array_guid))
        .await
        .map_err(AbSlotWriteError::DevWrite)?;
    if let Some((ab, _)) = existing {
        let Some((target, _, next_epoch)) = ab.next_write_slot() else {
            return Err(AbSlotWriteError::Frame(FrameError::Payload(
                CborError::Codec("checkpoints epoch overflow".into()),
            )));
        };
        let doc = CheckpointsDoc::from_state(next_epoch, state);
        AbSlot::write_slot::<Cbor<CheckpointsDoc>, D>(dev, CHECKPOINTS_LAYOUT, target, &doc)
            .await?;
        Ok(next_epoch)
    } else {
        let ab = AbSlot::init_both::<Cbor<CheckpointsDoc>, D>(dev, CHECKPOINTS_LAYOUT, |ep| {
            CheckpointsDoc::from_state(ep, state)
        })
        .await?;
        Ok(ab.epoch())
    }
}

/// Boot-time plan computed from one [`TaskCheckpoint`] and current array/intent state.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ResumeDecision {
    Invalid,
    RestartFromZero,
    ResumeAt(u64),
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
        (TaskKind::RebuildData | TaskKind::ReplaceParity, MemberState::Failed) => {}
        (TaskKind::SyncParity, MemberState::Syncing) => {}
        (TaskKind::ClearData, MemberState::Clearing) => {
            return ResumeDecision::ResumeAt(entry.cursor_bytes);
        }
        _ => return ResumeDecision::Invalid,
    }

    if matches!(
        entry.task_kind,
        TaskKind::ReplaceParity | TaskKind::SyncParity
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
    use crate::test_support::{MemDev, block_on};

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

    fn sample_entry(task_kind: TaskKind, clean_pause: bool) -> TaskCheckpoint {
        let old = payload_uuid(0x22);
        let new = match task_kind {
            TaskKind::ClearData | TaskKind::SyncParity => old,
            TaskKind::RebuildData | TaskKind::ReplaceParity => payload_uuid(0x33),
        };
        let (new_intent, parity_epoch) = match task_kind {
            TaskKind::RebuildData | TaskKind::ClearData => (None, 0),
            TaskKind::ReplaceParity | TaskKind::SyncParity => (Some(intent_uuid(0x55)), 7),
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

    fn sample_sweep(op: OpKind) -> LastSweepSummary {
        LastSweepSummary {
            op,
            finished_at_unix_ms: 1_750_000_000_000,
            duration_ms: 42_500,
            clean_bytes: 128 << 20,
            mismatched_bytes: 0,
            repaired_parity: 2,
            repaired_bytes: 512 << 10,
            terminal: JobTerminalState::Succeeded,
        }
    }

    #[test]
    fn ab_dev_roundtrip_empty_sweep_258_entries_and_golden_wire_names() {
        let dev = MemDev::new(CHECKPOINTS_MIN_BYTES as usize);
        let pg = pool_guid(0x11);
        assert!(
            block_on(read_checkpoints_dev(&dev, Some(pg)))
                .unwrap()
                .is_none()
        );

        // Empty entries + last_sweep is valid and persists cleanly.
        let s1 = TaskCheckpoints {
            array_guid: pg,
            entries: Vec::new(),
            last_sweep: Some(sample_sweep(OpKind::Scrub)),
        };
        let ep1 = block_on(write_checkpoints_dev(&dev, &s1)).unwrap();
        assert_eq!(ep1, 2);
        let (_, dec1) = block_on(read_checkpoints_dev(&dev, Some(pg)))
            .unwrap()
            .unwrap();
        assert_eq!(dec1.epoch, 2);
        assert_eq!(dec1.state, s1);

        // Next write advances epoch to 3 into inactive slot, preserving fallback.
        let s2 = TaskCheckpoints {
            array_guid: pg,
            entries: vec![sample_entry(TaskKind::SyncParity, true)],
            last_sweep: Some(sample_sweep(OpKind::Verify)),
        };
        let ep2 = block_on(write_checkpoints_dev(&dev, &s2)).unwrap();
        assert_eq!(ep2, 3);
        let (ab2, dec2) = block_on(read_checkpoints_dev(&dev, Some(pg)))
            .unwrap()
            .unwrap();
        assert_eq!(dec2.epoch, 3);
        assert_eq!(dec2.state, s2);

        // Corrupt live slot -> falls back to epoch 2.
        dev.data.borrow_mut()[ab2.slot_off(ab2.live_slot()) as usize + 20] ^= 0xFF;
        let (_, fb) = block_on(read_checkpoints_dev(&dev, Some(pg)))
            .unwrap()
            .unwrap();
        assert_eq!((fb.epoch, fb.state), (2, s1));

        // Golden wire-token check on CBOR encoding.
        let slot = DecodedTaskCheckpoints {
            epoch: 3,
            state: s2,
        }
        .encode_slot()
        .unwrap();
        let plen = SealedFrame::inspect_header::<CborError>(
            slot.as_slice(),
            PageRole::TaskCheckpoints,
            META_SLOT_BYTES as usize,
        )
        .unwrap();
        let val: ciborium::Value = ciborium::from_reader(&slot.as_slice()[32..32 + plen]).unwrap();
        let dbg = format!("{val:?}");
        for tok in [
            "\"epoch\"",
            "\"array_guid\"",
            "\"entries\"",
            "\"last_sweep\"",
            "\"sync_parity\"",
            "\"verify\"",
            "\"Succeeded\"",
        ] {
            assert!(dbg.contains(tok), "missing wire token {tok} in {dbg}");
        }

        // Max 258 entries fits comfortably inside 512 KiB slot.
        let mut entries = Vec::with_capacity(MAX_MEMBERS);
        for i in 0..MAX_MEMBERS {
            let mut b = [0u8; 16];
            b[0] = 1;
            b[1] = (i & 0xFF) as u8;
            b[2] = (i >> 8) as u8;
            let pu = PayloadPartUuid::from_bytes(b).unwrap();
            entries.push(TaskCheckpoint {
                task_kind: TaskKind::ClearData,
                clean_pause: false,
                phase: CLEAR_PHASE_PAYLOAD,
                old_part_uuid: pu,
                new_part_uuid: pu,
                new_meta_part_uuid: None,
                new_intent_part_uuid: None,
                cursor_bytes: 4096,
                parity_epoch: 0,
            });
        }
        let max_state = TaskCheckpoints {
            array_guid: pg,
            entries,
            last_sweep: Some(sample_sweep(OpKind::Scrub)),
        };
        let encoded = DecodedTaskCheckpoints {
            epoch: 10,
            state: max_state.clone(),
        }
        .encode_slot()
        .unwrap();
        assert!(encoded.len() <= META_SLOT_BYTES as usize);
        assert_eq!(
            DecodedTaskCheckpoints::decode_slot(encoded.as_slice(), Some(pg))
                .unwrap()
                .state,
            max_state
        );
    }

    #[test]
    fn table_and_entry_invariants_reject_invalid_combinations() {
        let pg = pool_guid(0x11);
        // Invalid sweep op (Rebuild is not Scrub/Verify).
        let bad_sweep = TaskCheckpoints {
            array_guid: pg,
            entries: Vec::new(),
            last_sweep: Some(sample_sweep(OpKind::Rebuild)),
        };
        assert!(!bad_sweep.is_valid());

        // Mixing Rebuild + ClearData rejected.
        let mut clear = sample_entry(TaskKind::ClearData, false);
        clear.old_part_uuid = payload_uuid(0x77);
        clear.new_part_uuid = clear.old_part_uuid;
        let mixed = TaskCheckpoints {
            array_guid: pg,
            entries: vec![sample_entry(TaskKind::RebuildData, false), clear],
            last_sweep: None,
        };
        assert!(!mixed.is_valid());

        // Duplicate old_part_uuid rejected.
        let dup = TaskCheckpoints {
            array_guid: pg,
            entries: vec![
                sample_entry(TaskKind::SyncParity, true),
                sample_entry(TaskKind::SyncParity, false),
            ],
            last_sweep: None,
        };
        assert!(!dup.is_valid());

        // RebuildData with non-zero parity_epoch rejected.
        let mut bad_rd = sample_entry(TaskKind::RebuildData, true);
        bad_rd.parity_epoch = 1;
        assert!(!bad_rd.is_valid());
    }

    #[test]
    fn compute_resume_plan_covers_all_fencing_cases() {
        let rd = sample_entry(TaskKind::RebuildData, false);
        assert_eq!(
            compute_resume_plan(
                &rd,
                MemberRole::Data,
                MemberState::Failed,
                0,
                Some(&[0, 5]),
                65536
            ),
            ResumeDecision::RecomputeRegionsThenResume {
                regions: vec![0, 5],
                cursor_bytes: rd.cursor_bytes,
            }
        );
        assert_eq!(
            compute_resume_plan(
                &rd,
                MemberRole::Data,
                MemberState::Failed,
                0,
                Some(&[20]),
                65536
            ),
            ResumeDecision::ResumeAt(rd.cursor_bytes)
        );
        assert_eq!(
            compute_resume_plan(&rd, MemberRole::Data, MemberState::Ok, 0, Some(&[]), 65536),
            ResumeDecision::Invalid
        );

        let sp = sample_entry(TaskKind::SyncParity, true);
        assert_eq!(
            compute_resume_plan(
                &sp,
                MemberRole::Parity,
                MemberState::Syncing,
                7,
                None,
                65536
            ),
            ResumeDecision::ResumeAt(sp.cursor_bytes)
        );
        assert_eq!(
            compute_resume_plan(
                &sp,
                MemberRole::Parity,
                MemberState::Syncing,
                8,
                None,
                65536
            ),
            ResumeDecision::RestartFromZero
        );

        let cd = sample_entry(TaskKind::ClearData, false);
        assert_eq!(
            compute_resume_plan(&cd, MemberRole::Data, MemberState::Clearing, 0, None, 0),
            ResumeDecision::ResumeAt(cd.cursor_bytes)
        );
    }

    #[test]
    fn replace_parity_decodes_legacy_rebuild_parity_alias_and_encodes_canonical() {
        let pg = pool_guid(0x11);
        let entry = sample_entry(TaskKind::ReplaceParity, false);
        let expected = DecodedTaskCheckpoints {
            epoch: 4,
            state: TaskCheckpoints::single(pg, entry),
        };

        // Canonical encode writes `"replace_parity"`.
        let canonical = expected.encode_slot().unwrap();
        let plen = SealedFrame::inspect_header::<CborError>(
            canonical.as_slice(),
            PageRole::TaskCheckpoints,
            META_SLOT_BYTES as usize,
        )
        .unwrap();
        let mut cbor_val: ciborium::Value =
            ciborium::from_reader(&canonical.as_slice()[32..32 + plen]).unwrap();
        let canonical_dbg = format!("{cbor_val:?}");
        assert!(
            canonical_dbg.contains("\"replace_parity\""),
            "expected canonical wire name in {canonical_dbg}"
        );
        assert!(!canonical_dbg.contains("\"rebuild_parity\""));

        // Mutate the wire token in the CBOR map to legacy `"rebuild_parity"`
        // and re-seal in a valid `SealedFrame` to verify backward-compatible decode.
        fn rewrite_replace_to_legacy(v: &mut ciborium::Value) -> bool {
            match v {
                ciborium::Value::Text(s) if s == "replace_parity" => {
                    *s = "rebuild_parity".to_string();
                    true
                }
                ciborium::Value::Array(items) => items.iter_mut().any(rewrite_replace_to_legacy),
                ciborium::Value::Map(entries) => entries
                    .iter_mut()
                    .any(|(_, val)| rewrite_replace_to_legacy(val)),
                _ => false,
            }
        }
        assert!(rewrite_replace_to_legacy(&mut cbor_val));
        let mut legacy_payload = Vec::new();
        ciborium::into_writer(&cbor_val, &mut legacy_payload).unwrap();
        let legacy_slot = SealedFrame::seal_payload_to_aligned::<CborError>(
            PageRole::TaskCheckpoints,
            &legacy_payload,
            META_SLOT_BYTES as usize,
        )
        .unwrap();

        let decoded = DecodedTaskCheckpoints::decode_slot(legacy_slot.as_slice(), Some(pg))
            .expect("legacy rebuild_parity token must decode");
        assert_eq!(decoded, expected);
        assert_eq!(decoded.state.entries[0].task_kind, TaskKind::ReplaceParity);
    }
}
