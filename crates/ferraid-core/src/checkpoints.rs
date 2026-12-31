//! Unified off-array task checkpoints + last-sweep summary (`checkpoints.state`)
//! and boot-time resume fencing.
//!
//! Persisted in `<intent_dir>/<pool_id>/checkpoints.state` as a `1 MiB`
//! contiguous A/B container ([`CHECKPOINTS_LAYOUT`], `512 KiB` per slot)
//! carrying up to [`MAX_MEMBERS`] (`258`) active task checkpoint entries plus
//! the most recent `scrub`/`verify` [`LastSweepSummary`].

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::array::ClearPhase;
use crate::array::status::{JobTerminalState, LastSweepSummary, OpKind};
use crate::blockdev::{AlignedBuf, BlockDev, DevResult};
use crate::disk_ref::DiskRef;
use crate::format::ab_slot::{AbLayout, AbSlot, AbSlotWriteError, META_SLOT_BYTES};
use crate::format::sealed::{Cbor, CborError, FrameError, PageRole, SealedFrame};
use crate::layout::{align_down, align_up};
use crate::meta::{
    ArrayMeta, Guid, IntentPartUuid, MAX_MEMBERS, MemberRole, MemberState, MetaPartUuid,
    PayloadPartUuid, PoolGuid,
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

    /// Return `Ok(self)` iff `self.array_guid == expected`, else `Err(self.array_guid)`.
    pub fn into_matching_guid(self, expected: PoolGuid) -> Result<Self, PoolGuid> {
        if self.array_guid == expected {
            Ok(self)
        } else {
            Err(self.array_guid)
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

/// Geometry inputs used to clamp resumed `ClearData` and `SyncParity` cursors.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BootCheckpointGeometry {
    pub region_size: u64,
    pub io_align: u64,
    pub existing_cover: u64,
    pub parity_cover: u64,
}

/// Path- and device-free runtime presence of one member for boot reconciliation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BootMemberPresence {
    pub has_dev: bool,
    pub has_path: bool,
    pub payload_len: u64,
    pub active_population: bool,
}

/// Pure resumed replacement plan emitted by [`reconcile_boot_checkpoints`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BootRebuildPlan {
    pub dref: DiskRef,
    pub expected_payload_uuid: PayloadPartUuid,
    pub expected_meta_uuid: Option<MetaPartUuid>,
    pub new_intent_part_uuid: Option<IntentPartUuid>,
    pub cursor_bytes: u64,
    pub recompute_regions: Vec<u64>,
    /// `Some(idx)` for a matched `resume_spares` entry; `None` for self-replace.
    pub spare_idx: Option<usize>,
}

/// Pure online `ClearData` plan emitted by [`reconcile_boot_checkpoints`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BootClearPlan {
    pub data_idx: usize,
    pub start_phase: ClearPhase,
    pub start_cursor_bytes: u64,
}

/// Pure online `SyncParity` plan emitted by [`reconcile_boot_checkpoints`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BootSyncParityPlan {
    pub parity_idx: usize,
    pub start_bytes: u64,
    pub recompute_regions: Vec<u64>,
}

/// Pure outcome of [`reconcile_boot_checkpoints`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReconciledBootCheckpoints {
    /// `Some(cp)` when `checkpoints.state` must be atomically rewritten before
    /// guest I/O starts (pruned stale entries, `RestartFromZero` cursor/epoch
    /// rewind, or R/W `clean_pause = false` clearing). Preserves `last_sweep`.
    pub rewritten: Option<TaskCheckpoints>,
    /// `true` when `loaded` carried a foreign `array_guid != meta.array_guid`
    /// and must be discarded (`remove_checkpoints`) on R/W boot.
    pub discard_foreign: bool,
    /// Validated `last_sweep` summary (`None` if `loaded` was `None` or foreign).
    pub last_sweep: Option<LastSweepSummary>,
    /// First matched interrupted `RebuildData` / `ReplaceParity` task, if any.
    pub resume_rebuild: Option<BootRebuildPlan>,
    /// `true` when an interrupted replacement had no currently present spare.
    pub missing_rebuild_spare: bool,
    /// Present active `MemberState::Clearing` data targets to schedule.
    pub clear_plans: Vec<BootClearPlan>,
    /// Present active `MemberState::Syncing` parity targets to schedule.
    pub sync_parity_plans: Vec<BootSyncParityPlan>,
}

/// Pure, zero-I/O boot-time reconciliation of `checkpoints.state` against
/// committed [`ArrayMeta`], pre-recovery healthy dirty regions, geometry,
/// opened member presence, and unused spare candidates.
///
/// Enforces R/W boot durability invariants: discards foreign-`array_guid`
/// files, prunes stale entries while preserving `last_sweep`, rewinds
/// `RestartFromZero` cursor/`clean_pause`/`parity_epoch`, clears
/// `clean_pause = false` on active `Rebuild*`/`SyncParity` entries, and emits
/// clamped `ClearData`/`SyncParity` plans for active present members even when
/// `loaded` is `None` or foreign.
pub fn reconcile_boot_checkpoints(
    loaded: Option<TaskCheckpoints>,
    meta: &ArrayMeta,
    boot_dirty_regions: Option<&[u64]>,
    geom: BootCheckpointGeometry,
    member_presence: impl Fn(DiskRef) -> Option<BootMemberPresence>,
    resume_spares: &[Option<Guid>],
) -> ReconciledBootCheckpoints {
    let mut discard_foreign = false;
    let mut rewritten = None;
    let mut last_sweep = None;
    let mut resume_rebuild: Option<BootRebuildPlan> = None;
    let mut missing_rebuild_spare = false;
    let mut clear_resumes: BTreeMap<PayloadPartUuid, (ClearPhase, u64)> = BTreeMap::new();
    let mut sync_resumes: BTreeMap<PayloadPartUuid, (u64, Vec<u64>)> = BTreeMap::new();

    if let Some(cp) = loaded {
        match cp.into_matching_guid(meta.array_guid) {
            Err(found) => {
                log::warn!(
                    "discarding task checkpoints with mismatched array_guid (found {found}, expected {})",
                    meta.array_guid
                );
                discard_foreign = true;
            }
            Ok(cp) => {
                last_sweep = cp.last_sweep.clone();
                let mut retained_entries = Vec::with_capacity(cp.entries.len());
                let mut dirty_rewrite = false;

                let has_disk_intent = meta.intent_placement().has_disk_intent();
                for entry in &cp.entries {
                    let Some((old_m, dref)) = meta
                        .members_with_refs()
                        .find(|(m, _)| m.part_uuid == entry.old_part_uuid)
                    else {
                        log::warn!(
                            "discarding stale checkpoint entry: target member no longer exists in config"
                        );
                        dirty_rewrite = true;
                        continue;
                    };

                    let decision = compute_resume_plan(
                        entry,
                        old_m.role(),
                        old_m.state,
                        old_m.parity_epoch(),
                        boot_dirty_regions,
                        geom.region_size,
                    );
                    let restart_from_zero = matches!(decision, ResumeDecision::RestartFromZero);
                    let old_label = old_m.label();
                    let (cursor_bytes, recompute_regions) = match decision {
                        ResumeDecision::Invalid => {
                            log::warn!(
                                "discarding stale checkpoint entry for member '{old_label}'"
                            );
                            dirty_rewrite = true;
                            continue;
                        }
                        ResumeDecision::RestartFromZero => {
                            log::info!(
                                "restarting interrupted {:?} for '{old_label}' from offset 0 after fencing check",
                                entry.task_kind
                            );
                            (0, Vec::new())
                        }
                        ResumeDecision::ResumeAt(c) => (c, Vec::new()),
                        ResumeDecision::RecomputeRegionsThenResume {
                            regions,
                            cursor_bytes,
                        } => {
                            log::info!(
                                "resuming crashed {:?} for '{old_label}' from offset {cursor_bytes} after recomputing {} dirty region(s)",
                                entry.task_kind,
                                regions.len()
                            );
                            (cursor_bytes, regions)
                        }
                    };

                    let mut updated = entry.clone();
                    if !has_disk_intent && updated.new_intent_part_uuid.is_some() {
                        updated.new_intent_part_uuid = None;
                        dirty_rewrite = true;
                    }
                    let sanitized_intent = updated.new_intent_part_uuid;
                    if restart_from_zero {
                        if updated.cursor_bytes != 0 {
                            updated.cursor_bytes = 0;
                            dirty_rewrite = true;
                        }
                        if updated.clean_pause {
                            updated.clean_pause = false;
                            dirty_rewrite = true;
                        }
                        if matches!(
                            updated.task_kind,
                            TaskKind::ReplaceParity | TaskKind::SyncParity
                        ) && updated.parity_epoch != old_m.parity_epoch()
                        {
                            updated.parity_epoch = old_m.parity_epoch();
                            dirty_rewrite = true;
                        }
                    } else if updated.task_kind.needs_boot_clean_pause_clear()
                        && updated.clean_pause
                    {
                        updated.clean_pause = false;
                        dirty_rewrite = true;
                    }
                    retained_entries.push(updated);

                    match entry.task_kind {
                        TaskKind::RebuildData | TaskKind::ReplaceParity => {
                            if resume_rebuild.is_some() {
                                continue;
                            }
                            let matched = if let Some(spare_idx) = resume_spares
                                .iter()
                                .position(|u| *u == Some(entry.new_part_uuid.as_guid()))
                            {
                                Some((
                                    entry.new_part_uuid,
                                    entry.new_meta_part_uuid,
                                    Some(spare_idx),
                                ))
                            } else if entry.old_part_uuid == entry.new_part_uuid
                                && member_presence(dref).is_some_and(|p| p.has_dev && p.has_path)
                            {
                                Some((
                                    old_m.part_uuid,
                                    entry.new_meta_part_uuid.or(old_m.meta_part_uuid),
                                    None,
                                ))
                            } else {
                                None
                            };
                            if let Some((expected_payload_uuid, expected_meta_uuid, spare_idx)) =
                                matched
                            {
                                resume_rebuild = Some(BootRebuildPlan {
                                    dref,
                                    expected_payload_uuid,
                                    expected_meta_uuid,
                                    new_intent_part_uuid: sanitized_intent,
                                    cursor_bytes,
                                    recompute_regions,
                                    spare_idx,
                                });
                            } else {
                                missing_rebuild_spare = true;
                                log::warn!(
                                    "spare device for interrupted rebuild of '{old_label}' is not currently present; leaving member failed and retaining checkpoints.state"
                                );
                            }
                        }
                        TaskKind::SyncParity => {
                            sync_resumes.insert(old_m.part_uuid, (cursor_bytes, recompute_regions));
                        }
                        TaskKind::ClearData => {
                            let phase =
                                ClearPhase::from_wire(entry.phase).unwrap_or(ClearPhase::Payload);
                            clear_resumes.insert(old_m.part_uuid, (phase, cursor_bytes));
                        }
                    }
                }

                if dirty_rewrite || retained_entries.len() != cp.entries.len() {
                    rewritten = Some(TaskCheckpoints {
                        array_guid: meta.array_guid,
                        entries: retained_entries,
                        last_sweep: cp.last_sweep,
                    });
                }
            }
        }
    }

    let align = geom.io_align.is_power_of_two();
    let mut clear_plans = Vec::new();
    let mut sync_parity_plans = Vec::new();

    for (m, dref) in meta.members_with_refs() {
        let Some(p) = member_presence(dref).filter(|p| p.has_dev && p.active_population) else {
            continue;
        };
        match dref {
            DiskRef::Data(i) if m.state == MemberState::Clearing => {
                let disk_len = p.payload_len;
                let (start_phase, start_cursor_bytes) = match clear_resumes.remove(&m.part_uuid) {
                    Some((ClearPhase::Payload, raw)) => (
                        ClearPhase::Payload,
                        if raw >= disk_len {
                            disk_len
                        } else if align {
                            align_down(raw, geom.io_align)
                        } else {
                            raw
                        },
                    ),
                    Some((ClearPhase::ParityTail, raw)) => {
                        let tail_end = if align {
                            align_up(disk_len, geom.io_align)
                        } else {
                            disk_len
                        };
                        let eff_end = tail_end.max(geom.existing_cover);
                        let clamped = raw.max(geom.existing_cover);
                        let cur = if clamped >= eff_end {
                            eff_end
                        } else if align {
                            align_down(clamped, geom.io_align).max(geom.existing_cover)
                        } else {
                            clamped
                        };
                        (ClearPhase::ParityTail, cur)
                    }
                    None => (ClearPhase::Payload, 0),
                };
                clear_plans.push(BootClearPlan {
                    data_idx: i as usize,
                    start_phase,
                    start_cursor_bytes,
                });
            }
            DiskRef::Parity(j) if m.state == MemberState::Syncing => {
                let (raw_cursor, recompute_regions) =
                    sync_resumes.remove(&m.part_uuid).unwrap_or((0, Vec::new()));
                let start_bytes = if raw_cursor >= geom.parity_cover {
                    geom.parity_cover
                } else if align {
                    align_down(raw_cursor, geom.io_align)
                } else {
                    raw_cursor
                };
                sync_parity_plans.push(BootSyncParityPlan {
                    parity_idx: j as usize,
                    start_bytes,
                    recompute_regions,
                });
            }
            _ => {}
        }
    }

    ReconciledBootCheckpoints {
        rewritten,
        discard_foreign,
        last_sweep,
        resume_rebuild,
        missing_rebuild_spare,
        clear_plans,
        sync_parity_plans,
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

    #[test]
    fn reconcile_boot_checkpoints_sanitizes_stale_intent_uuid_on_host_intent_pool() {
        use crate::meta::{
            ARRAY_META_FORMAT_VERSION, ConfigPlacement, DEFAULT_IO_ALIGN, MemberMeta, PoolName,
        };
        use crate::parity::{DataSlot, ParityKind};

        let pg = pool_guid(0x11);
        let d0_pu = payload_uuid(0x20);
        let p0_pu = payload_uuid(0x40);
        let spare_pu = payload_uuid(0x60);
        let stale_iu = intent_uuid(0x77);
        let disk_len = 16 * 4096;
        let geom = BootCheckpointGeometry {
            region_size: 4096,
            io_align: 4096,
            existing_cover: disk_len,
            parity_cover: disk_len,
        };
        let presence = |_| {
            Some(BootMemberPresence {
                has_dev: true,
                has_path: true,
                payload_len: disk_len,
                active_population: true,
            })
        };
        let make_cp = || {
            TaskCheckpoints::single(
                pg,
                TaskCheckpoint {
                    task_kind: TaskKind::ReplaceParity,
                    clean_pause: false,
                    phase: 0,
                    old_part_uuid: p0_pu,
                    new_part_uuid: spare_pu,
                    new_meta_part_uuid: None,
                    new_intent_part_uuid: Some(stale_iu),
                    cursor_bytes: 4096,
                    parity_epoch: 0,
                },
            )
        };

        // 1. Host-intent pool: stale `new_intent_part_uuid` must be sanitized to `None`
        //    both in `BootRebuildPlan` and in the rewritten `checkpoints.state`.
        let host_meta = ArrayMeta {
            format_version: ARRAY_META_FORMAT_VERSION,
            config_placement: ConfigPlacement::Host,
            array_guid: pg,
            array_name: PoolName::new("hostpool").unwrap(),
            region_size: 4096,
            io_align: DEFAULT_IO_ALIGN,
            members: vec![
                MemberMeta::new_data(
                    d0_pu,
                    DataSlot::new(0).unwrap(),
                    MemberState::Ok,
                    disk_len,
                    None,
                ),
                MemberMeta::new_parity(
                    p0_pu,
                    ParityKind::P,
                    MemberState::Failed,
                    disk_len,
                    0,
                    None,
                    None,
                ),
            ],
        };
        let host_out = reconcile_boot_checkpoints(
            Some(make_cp()),
            &host_meta,
            Some(&[]),
            geom,
            presence,
            &[Some(spare_pu.as_guid())],
        );
        let rb = host_out
            .resume_rebuild
            .expect("host pool resume rebuild plan");
        assert_eq!(rb.new_intent_part_uuid, None);
        let rw = host_out
            .rewritten
            .expect("stale intent UUID on host pool must trigger rewrite");
        assert_eq!(rw.entries[0].new_intent_part_uuid, None);

        // 2. OnDisk-intent pool: `new_intent_part_uuid` is preserved verbatim.
        let on_disk_meta = ArrayMeta {
            config_placement: ConfigPlacement::OnDisk,
            members: vec![
                MemberMeta::new_data(
                    d0_pu,
                    DataSlot::new(0).unwrap(),
                    MemberState::Ok,
                    disk_len,
                    Some(meta_uuid(0x21)),
                ),
                MemberMeta::new_parity(
                    p0_pu,
                    ParityKind::P,
                    MemberState::Failed,
                    disk_len,
                    0,
                    Some(meta_uuid(0x41)),
                    Some(intent_uuid(0x42)),
                ),
            ],
            ..host_meta
        };
        let disk_out = reconcile_boot_checkpoints(
            Some(make_cp()),
            &on_disk_meta,
            Some(&[]),
            geom,
            presence,
            &[Some(spare_pu.as_guid())],
        );
        let disk_rb = disk_out
            .resume_rebuild
            .expect("on-disk pool resume rebuild plan");
        assert_eq!(disk_rb.new_intent_part_uuid, Some(stale_iu));
        assert!(disk_out.rewritten.is_none());
    }

    #[test]
    fn prop_boot_checkpoint_reconcile() {
        use crate::meta::{
            ARRAY_META_FORMAT_VERSION, ConfigPlacement, DEFAULT_IO_ALIGN, MemberMeta, PoolName,
        };
        use crate::parity::{DataSlot, ParityKind};

        // Structured generator covering arbitrary data/parity topologies,
        // states, geometry, presence flags, spare sets, dirty witnesses,
        // foreign GUIDs, stale entries, last_sweep preservation, and cursors.
        let member_spec = (
            0u8..=2u8,                 // state selector
            1u64..=128u64,             // payload len in 512 B blocks
            0u64..=3u64,               // parity_epoch (parity only)
            bolero::produce::<bool>(), // has_dev
            bolero::produce::<bool>(), // has_path
            bolero::produce::<bool>(), // active_population
        );
        let entry_spec = (
            0u8..=7u8,                 // target member index (or out-of-range -> unknown member)
            0u8..=3u8,                 // TaskKind selector
            bolero::produce::<bool>(), // clean_pause
            0u8..=2u8,                 // phase (0, 1, or invalid 2)
            bolero::produce::<bool>(), // self_replace (new == old)
            0u64..=128_000u64,         // cursor_bytes (arbitrary, possibly unaligned or > cover)
            0u64..=4u64,               // parity_epoch
        );
        let generator = (
            bolero::produce::<Vec<(u8, u64, u64, bool, bool, bool)>>()
                .with()
                .len(1usize..=4)
                .values(member_spec.clone()),
            bolero::produce::<Vec<(u8, u64, u64, bool, bool, bool)>>()
                .with()
                .len(1usize..=3)
                .values(member_spec),
            0u8..=4u8, // io_align choice
            0u8..=3u8, // region_size choice
            0u8..=3u8, // loaded mode: 0=None, 1=Foreign, 2=Match(no sweep), 3=Match(with sweep)
            bolero::produce::<Vec<(u8, u8, bool, u8, bool, u64, u64)>>()
                .with()
                .len(0usize..=6)
                .values(entry_spec),
            0u8..=2u8, // boot_dirty_regions mode: 0=None, 1=Some([]), 2=Some(dirty)
            bolero::produce::<Vec<u64>>()
                .with()
                .len(0usize..=6)
                .values(0u64..16u64),
            0u16..=63u16, // per-entry spare availability bitmask (up to 6 entries)
        );

        bolero::check!(name = "prop_boot_checkpoint_reconcile")
            .with_generator(generator)
            .with_iterations(384)
            .for_each(
                |(
                    data_specs,
                    parity_specs,
                    align_choice,
                    region_choice,
                    loaded_mode,
                    raw_entries,
                    dirty_mode,
                    dirty_list,
                    spare_mask,
                )| {
                    let array_guid = pool_guid(0x10);
                    let foreign_guid = pool_guid(0x99);
                    let io_align = [0u64, 512, 4096, 8192, 65536][*align_choice as usize];
                    let region_size = [4096u64, 16384, 32768, 65536][*region_choice as usize];
                    let align_pow2 = io_align.is_power_of_two();

                    let mut meta_members = Vec::new();
                    let mut data_presences = Vec::new();
                    let mut parity_presences = Vec::new();
                    let mut existing_cover = 0u64;
                    let mut max_data_len = 0u64;

                    for (i, &(st_sel, blocks, _, has_dev, has_path, active_pop)) in
                        data_specs.iter().enumerate()
                    {
                        // Guarantee slot 0 is non-Clearing so ArrayMeta is valid.
                        let state = if i == 0 && st_sel == 2 {
                            MemberState::Ok
                        } else {
                            match st_sel {
                                0 => MemberState::Ok,
                                1 => MemberState::Failed,
                                _ => MemberState::Clearing,
                            }
                        };
                        let len = blocks * 512;
                        max_data_len = max_data_len.max(len);
                        if state != MemberState::Clearing {
                            existing_cover = existing_cover.max(if align_pow2 {
                                align_up(len, io_align)
                            } else {
                                len
                            });
                        }
                        let pu = payload_uuid(0x20 + i as u8);
                        meta_members.push(MemberMeta::new_data(
                            pu,
                            DataSlot::new(i as u8).unwrap(),
                            state,
                            len,
                            None,
                        ));
                        data_presences.push(BootMemberPresence {
                            has_dev,
                            has_path,
                            payload_len: len,
                            active_population: active_pop,
                        });
                    }

                    let parity_cover = if align_pow2 {
                        align_up(max_data_len, io_align)
                    } else {
                        max_data_len
                    };
                    let kinds = [ParityKind::P, ParityKind::Q, ParityKind::R];
                    for (j, &(st_sel, _, ep, has_dev, has_path, active_pop)) in
                        parity_specs.iter().enumerate()
                    {
                        let state = match st_sel {
                            0 => MemberState::Ok,
                            1 => MemberState::Failed,
                            _ => MemberState::Syncing,
                        };
                        let pu = payload_uuid(0x40 + j as u8);
                        meta_members.push(MemberMeta::new_parity(
                            pu,
                            kinds[j],
                            state,
                            parity_cover.max(DEFAULT_IO_ALIGN as u64),
                            ep,
                            None,
                            None,
                        ));
                        parity_presences.push(BootMemberPresence {
                            has_dev,
                            has_path,
                            payload_len: parity_cover.max(DEFAULT_IO_ALIGN as u64),
                            active_population: active_pop,
                        });
                    }

                    let member_presence = |dref: DiskRef| -> Option<BootMemberPresence> {
                        match dref {
                            DiskRef::Data(i) => data_presences.get(i as usize).copied(),
                            DiskRef::Parity(j) => parity_presences.get(j as usize).copied(),
                        }
                    };

                    let meta = ArrayMeta {
                        format_version: ARRAY_META_FORMAT_VERSION,
                        config_placement: ConfigPlacement::Host,
                        array_guid,
                        array_name: PoolName::new("propboot").unwrap(),
                        region_size,
                        io_align: DEFAULT_IO_ALIGN,
                        members: meta_members,
                    };
                    let geom = BootCheckpointGeometry {
                        region_size,
                        io_align,
                        existing_cover,
                        parity_cover,
                    };

                    // Build unique-old_part_uuid checkpoint entries + candidate spares.
                    let mut entries = Vec::new();
                    let mut spares: Vec<Option<Guid>> = Vec::new();
                    let mut used_old = Vec::new();
                    for (idx, &(tgt, kind_sel, clean_pause, phase, self_rep, cursor, ep)) in
                        raw_entries.iter().enumerate()
                    {
                        let old_pu = if (tgt as usize) < meta.members.len() {
                            meta.members[tgt as usize].part_uuid
                        } else {
                            payload_uuid(0xD0 + (idx as u8))
                        };
                        if used_old.contains(&old_pu) {
                            continue;
                        }
                        used_old.push(old_pu);
                        let task_kind = match kind_sel {
                            0 => TaskKind::RebuildData,
                            1 => TaskKind::ReplaceParity,
                            2 => TaskKind::SyncParity,
                            _ => TaskKind::ClearData,
                        };
                        let new_pu = match task_kind {
                            TaskKind::ClearData | TaskKind::SyncParity => old_pu,
                            TaskKind::RebuildData | TaskKind::ReplaceParity => {
                                if self_rep {
                                    old_pu
                                } else {
                                    let sp = payload_uuid(0xA0 + (idx as u8));
                                    if (*spare_mask & (1u16 << idx)) != 0 {
                                        spares.push(Some(sp.as_guid()));
                                    }
                                    sp
                                }
                            }
                        };
                        let (entry_phase, entry_ep) = match task_kind {
                            TaskKind::ClearData => (phase, 0),
                            TaskKind::RebuildData => (0, 0),
                            TaskKind::ReplaceParity | TaskKind::SyncParity => (0, ep),
                        };
                        entries.push(TaskCheckpoint {
                            task_kind,
                            clean_pause,
                            phase: entry_phase,
                            old_part_uuid: old_pu,
                            new_part_uuid: new_pu,
                            new_meta_part_uuid: None,
                            new_intent_part_uuid: None,
                            cursor_bytes: cursor,
                            parity_epoch: entry_ep,
                        });
                    }

                    let loaded = match *loaded_mode {
                        0 => None,
                        1 => Some(TaskCheckpoints {
                            array_guid: foreign_guid,
                            entries,
                            last_sweep: Some(sample_sweep(OpKind::Scrub)),
                        }),
                        2 => Some(TaskCheckpoints {
                            array_guid,
                            entries,
                            last_sweep: None,
                        }),
                        _ => Some(TaskCheckpoints {
                            array_guid,
                            entries,
                            last_sweep: Some(sample_sweep(OpKind::Verify)),
                        }),
                    };
                    let dirty_opt: Option<&[u64]> = match *dirty_mode {
                        0 => None,
                        1 => Some(&[]),
                        _ => Some(dirty_list.as_slice()),
                    };

                    let out1 = reconcile_boot_checkpoints(
                        loaded.clone(),
                        &meta,
                        dirty_opt,
                        geom,
                        member_presence,
                        &spares,
                    );

                    // 1. Foreign GUID vs matching GUID & last_sweep preservation.
                    match &loaded {
                        None => {
                            assert!(!out1.discard_foreign);
                            assert!(out1.rewritten.is_none());
                            assert!(out1.last_sweep.is_none());
                            assert!(out1.resume_rebuild.is_none());
                            assert!(!out1.missing_rebuild_spare);
                            for p in &out1.clear_plans {
                                assert_eq!(
                                    (p.start_phase, p.start_cursor_bytes),
                                    (ClearPhase::Payload, 0)
                                );
                            }
                            for p in &out1.sync_parity_plans {
                                assert_eq!(p.start_bytes, 0);
                                assert!(p.recompute_regions.is_empty());
                            }
                        }
                        Some(cp) if cp.array_guid != meta.array_guid => {
                            assert!(out1.discard_foreign);
                            assert!(out1.rewritten.is_none());
                            assert!(out1.last_sweep.is_none());
                            assert!(out1.resume_rebuild.is_none());
                            assert!(!out1.missing_rebuild_spare);
                            for p in &out1.clear_plans {
                                assert_eq!(
                                    (p.start_phase, p.start_cursor_bytes),
                                    (ClearPhase::Payload, 0)
                                );
                            }
                            for p in &out1.sync_parity_plans {
                                assert_eq!(p.start_bytes, 0);
                                assert!(p.recompute_regions.is_empty());
                            }
                        }
                        Some(cp) => {
                            assert!(!out1.discard_foreign);
                            assert_eq!(out1.last_sweep, cp.last_sweep);
                            if let Some(ref rw) = out1.rewritten {
                                assert_eq!(rw.array_guid, meta.array_guid);
                                assert_eq!(rw.last_sweep, cp.last_sweep);
                            }
                        }
                    }

                    // 2. Resulting on-disk state satisfies R/W boot durability invariants
                    //    and per-entry RestartFromZero / RecomputeRegionsThenResume /
                    //    spare-vs-self-replace / missing_rebuild_spare contracts.
                    let next_loaded = if out1.discard_foreign {
                        None
                    } else if let Some(ref rw) = out1.rewritten {
                        Some(rw.clone())
                    } else {
                        loaded.clone()
                    };
                    if let Some(ref on_disk) = next_loaded {
                        assert_eq!(on_disk.array_guid, meta.array_guid);
                        for e in &on_disk.entries {
                            let m = meta
                                .member(e.old_part_uuid)
                                .expect("retained entry must exist in meta");
                            if e.task_kind.needs_boot_clean_pause_clear() {
                                assert!(
                                    !e.clean_pause,
                                    "R/W boot must clear clean_pause on {:?}",
                                    e.task_kind
                                );
                            }
                            if matches!(e.task_kind, TaskKind::ReplaceParity | TaskKind::SyncParity)
                            {
                                assert_eq!(
                                    e.parity_epoch,
                                    m.parity_epoch(),
                                    "parity_epoch must match committed meta after RestartFromZero rewind"
                                );
                            }
                            assert_ne!(
                                compute_resume_plan(
                                    e,
                                    m.role(),
                                    m.state,
                                    m.parity_epoch(),
                                    Some(&[]),
                                    geom.region_size,
                                ),
                                ResumeDecision::Invalid
                            );
                        }
                    }

                    if let Some(ref cp) = loaded
                        && cp.array_guid == meta.array_guid
                    {
                        let on_disk = next_loaded.as_ref().unwrap();
                        let mut expected_rb: Option<BootRebuildPlan> = None;
                        let mut expected_missing_spare = false;

                        for entry in &cp.entries {
                            let Some((old_m, dref)) = meta
                                .members_with_refs()
                                .find(|(m, _)| m.part_uuid == entry.old_part_uuid)
                            else {
                                assert!(out1.rewritten.is_some());
                                assert!(
                                    !on_disk
                                        .entries
                                        .iter()
                                        .any(|e| e.old_part_uuid == entry.old_part_uuid)
                                );
                                continue;
                            };
                            let dec = compute_resume_plan(
                                entry,
                                old_m.role(),
                                old_m.state,
                                old_m.parity_epoch(),
                                dirty_opt,
                                geom.region_size,
                            );
                            if dec == ResumeDecision::Invalid {
                                assert!(out1.rewritten.is_some());
                                assert!(
                                    !on_disk
                                        .entries
                                        .iter()
                                        .any(|e| e.old_part_uuid == entry.old_part_uuid)
                                );
                                continue;
                            }
                            let ret = on_disk
                                .entries
                                .iter()
                                .find(|e| e.old_part_uuid == entry.old_part_uuid)
                                .expect("valid entry must be retained");
                            let (exp_cur, exp_regions) = match dec {
                                ResumeDecision::RestartFromZero => {
                                    assert_eq!(ret.cursor_bytes, 0);
                                    assert!(!ret.clean_pause);
                                    if entry.cursor_bytes != 0
                                        || entry.clean_pause
                                        || (matches!(
                                            entry.task_kind,
                                            TaskKind::ReplaceParity | TaskKind::SyncParity
                                        ) && entry.parity_epoch != old_m.parity_epoch())
                                    {
                                        assert!(out1.rewritten.is_some());
                                    }
                                    (0u64, Vec::new())
                                }
                                ResumeDecision::ResumeAt(c) => (c, Vec::new()),
                                ResumeDecision::RecomputeRegionsThenResume {
                                    regions,
                                    cursor_bytes,
                                } => {
                                    let mut exp: Vec<u64> = dirty_opt
                                        .unwrap()
                                        .iter()
                                        .copied()
                                        .filter(|&r| {
                                            r.saturating_mul(geom.region_size) < entry.cursor_bytes
                                        })
                                        .collect();
                                    exp.sort_unstable();
                                    exp.dedup();
                                    assert_eq!(regions, exp);
                                    (cursor_bytes, exp)
                                }
                                ResumeDecision::Invalid => unreachable!(),
                            };

                            let expected_intent = if meta.intent_placement().has_disk_intent() {
                                entry.new_intent_part_uuid
                            } else {
                                None
                            };
                            assert_eq!(ret.new_intent_part_uuid, expected_intent);
                            if entry.task_kind.is_replacement() && expected_rb.is_none() {
                                if let Some(sidx) = spares
                                    .iter()
                                    .position(|u| *u == Some(entry.new_part_uuid.as_guid()))
                                {
                                    expected_rb = Some(BootRebuildPlan {
                                        dref,
                                        expected_payload_uuid: entry.new_part_uuid,
                                        expected_meta_uuid: entry.new_meta_part_uuid,
                                        new_intent_part_uuid: expected_intent,
                                        cursor_bytes: exp_cur,
                                        recompute_regions: exp_regions,
                                        spare_idx: Some(sidx),
                                    });
                                } else if entry.old_part_uuid == entry.new_part_uuid
                                    && member_presence(dref)
                                        .is_some_and(|p| p.has_dev && p.has_path)
                                {
                                    expected_rb = Some(BootRebuildPlan {
                                        dref,
                                        expected_payload_uuid: old_m.part_uuid,
                                        expected_meta_uuid: entry
                                            .new_meta_part_uuid
                                            .or(old_m.meta_part_uuid),
                                        new_intent_part_uuid: expected_intent,
                                        cursor_bytes: exp_cur,
                                        recompute_regions: exp_regions,
                                        spare_idx: None,
                                    });
                                } else {
                                    expected_missing_spare = true;
                                }
                            } else if entry.task_kind == TaskKind::SyncParity
                                && let DiskRef::Parity(j) = dref
                                && let Some(plan) = out1
                                    .sync_parity_plans
                                    .iter()
                                    .find(|p| p.parity_idx == j as usize)
                            {
                                assert_eq!(plan.recompute_regions, exp_regions);
                                if exp_cur == 0 {
                                    assert_eq!(plan.start_bytes, 0);
                                }
                            }
                        }

                        assert_eq!(out1.missing_rebuild_spare, expected_missing_spare);
                        assert_eq!(out1.resume_rebuild, expected_rb);
                    }

                    // 3. Every Clear & SyncParity plan obeys alignment, range bounds,
                    //    and active-presence completeness.
                    let expected_clears: usize = meta
                        .members_with_refs()
                        .filter(|(m, dref)| {
                            matches!(dref, DiskRef::Data(_))
                                && m.state == MemberState::Clearing
                                && member_presence(*dref)
                                    .is_some_and(|p| p.has_dev && p.active_population)
                        })
                        .count();
                    assert_eq!(out1.clear_plans.len(), expected_clears);
                    for p in &out1.clear_plans {
                        let disk_len = data_presences[p.data_idx].payload_len;
                        match p.start_phase {
                            ClearPhase::Payload => {
                                assert!(p.start_cursor_bytes <= disk_len);
                                if align_pow2 && p.start_cursor_bytes < disk_len {
                                    assert_eq!(p.start_cursor_bytes % io_align, 0);
                                }
                            }
                            ClearPhase::ParityTail => {
                                let tail_end = if align_pow2 {
                                    align_up(disk_len, io_align)
                                } else {
                                    disk_len
                                };
                                let eff_end = tail_end.max(geom.existing_cover);
                                assert!(p.start_cursor_bytes >= geom.existing_cover);
                                assert!(p.start_cursor_bytes <= eff_end);
                                if align_pow2
                                    && p.start_cursor_bytes < eff_end
                                    && p.start_cursor_bytes > geom.existing_cover
                                {
                                    assert_eq!(p.start_cursor_bytes % io_align, 0);
                                }
                            }
                        }
                    }

                    let expected_syncs: usize = meta
                        .members_with_refs()
                        .filter(|(m, dref)| {
                            matches!(dref, DiskRef::Parity(_))
                                && m.state == MemberState::Syncing
                                && member_presence(*dref)
                                    .is_some_and(|p| p.has_dev && p.active_population)
                        })
                        .count();
                    assert_eq!(out1.sync_parity_plans.len(), expected_syncs);
                    for p in &out1.sync_parity_plans {
                        assert!(p.start_bytes <= geom.parity_cover);
                        if align_pow2 && p.start_bytes < geom.parity_cover {
                            assert_eq!(p.start_bytes % io_align, 0);
                        }
                    }

                    // 4. Idempotence: re-reconciling the resulting on-disk state with
                    //    a clean witness `Some(&[])` requires zero further rewrites and
                    //    preserves identical plans (with empty recompute_regions).
                    let out2 = reconcile_boot_checkpoints(
                        next_loaded.clone(),
                        &meta,
                        Some(&[]),
                        geom,
                        member_presence,
                        &spares,
                    );
                    assert!(out2.rewritten.is_none(), "second reconcile must be a no-op");
                    assert!(!out2.discard_foreign);
                    assert_eq!(out2.last_sweep, out1.last_sweep);
                    assert_eq!(out2.clear_plans, out1.clear_plans);
                    let strip_rb = |rb: &Option<BootRebuildPlan>| {
                        rb.as_ref().map(|r| {
                            let mut c = r.clone();
                            c.recompute_regions.clear();
                            c
                        })
                    };
                    assert_eq!(strip_rb(&out2.resume_rebuild), strip_rb(&out1.resume_rebuild));
                    if let Some(ref rb2) = out2.resume_rebuild {
                        assert!(rb2.recompute_regions.is_empty());
                    }
                    let strip_sync = |plans: &[BootSyncParityPlan]| -> Vec<BootSyncParityPlan> {
                        plans
                            .iter()
                            .map(|p| {
                                let mut c = p.clone();
                                c.recompute_regions.clear();
                                c
                            })
                            .collect()
                    };
                    assert_eq!(
                        strip_sync(&out2.sync_parity_plans),
                        strip_sync(&out1.sync_parity_plans)
                    );
                    assert!(
                        out2.sync_parity_plans
                            .iter()
                            .all(|p| p.recompute_regions.is_empty())
                    );

                    // Third reconcile with identical clean witness is bit-for-bit identical.
                    let out3 = reconcile_boot_checkpoints(
                        next_loaded,
                        &meta,
                        Some(&[]),
                        geom,
                        member_presence,
                        &spares,
                    );
                    assert_eq!(out3, out2);
                },
            );
    }
}
