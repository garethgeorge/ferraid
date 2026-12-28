//! Unified off-array task checkpoints (`checkpoints.state`) and resume fencing.
//!
//! Tracks active or paused background storage tasks in
//! `<intent_dir>/<pool_id>/checkpoints.state` as a single [`SealedPage`]
//! (4096 bytes) carrying up to [`MAX_CHECKPOINT_SLOTS`] (`16`) fixed 128-byte
//! entries instead of mutating cluster configuration on every checkpoint.
//!
//! On R/W boot, [`compute_resume_plan`] fences resumption against `member_state`,
//! `clean_pause`, pre-recovery healthy parity dirty regions, and (for parity
//! tasks) `parity_epoch` so crashed rebuilds or parity syncs that accepted live
//! guest writes never retain stale stripes below `cursor_bytes`.

use core::mem::{align_of, offset_of, size_of};

use zerocopy::little_endian::{U32, U64};
use zerocopy::{FromBytes, FromZeros, Immutable, IntoBytes, KnownLayout};

use crate::format::sealed::{
    FORMAT_MAGIC, FORMAT_VERSION, PAGE_SIZE, PageRole, SEALED_BODY_LEN, SealedPage, SealedRecord,
    check_common_header, is_all_zero,
};
use crate::meta::{
    IntentPartUuid, MemberRole, MemberState, MetaPartUuid, PayloadPartUuid, PoolGuid,
};

/// Maximum number of concurrent checkpoint entries stored in one
/// [`TaskCheckpointsPage`].
pub const MAX_CHECKPOINT_SLOTS: usize = 16;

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
/// consistency sweeps and are rejected by v1 decode.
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

/// 128-byte fixed wire slot for one task checkpoint inside [`TaskCheckpointsPage`].
#[derive(Debug, FromBytes, IntoBytes, Immutable, KnownLayout, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct WireTaskCheckpoint {
    pub task_kind: u8,
    pub clean_pause: u8,
    pub phase: u8,
    pub reserved: u8,
    pub old_part_uuid: [u8; 16],
    pub new_part_uuid: [u8; 16],
    pub new_meta_part_uuid: [u8; 16],
    pub new_intent_part_uuid: [u8; 16],
    pub cursor_bytes: U64,
    pub parity_epoch: U64,
    pub entry_reserved: [u8; 44],
}

const _: () = assert!(size_of::<WireTaskCheckpoint>() == 128);
const _: () = assert!(align_of::<WireTaskCheckpoint>() == 1);
const _: () = assert!(offset_of!(WireTaskCheckpoint, task_kind) == 0);
const _: () = assert!(offset_of!(WireTaskCheckpoint, clean_pause) == 1);
const _: () = assert!(offset_of!(WireTaskCheckpoint, phase) == 2);
const _: () = assert!(offset_of!(WireTaskCheckpoint, reserved) == 3);
const _: () = assert!(offset_of!(WireTaskCheckpoint, old_part_uuid) == 4);
const _: () = assert!(offset_of!(WireTaskCheckpoint, new_part_uuid) == 20);
const _: () = assert!(offset_of!(WireTaskCheckpoint, new_meta_part_uuid) == 36);
const _: () = assert!(offset_of!(WireTaskCheckpoint, new_intent_part_uuid) == 52);
const _: () = assert!(offset_of!(WireTaskCheckpoint, cursor_bytes) == 68);
const _: () = assert!(offset_of!(WireTaskCheckpoint, parity_epoch) == 76);
const _: () = assert!(offset_of!(WireTaskCheckpoint, entry_reserved) == 84);

/// 4080-byte sealed page body for `checkpoints.state` (before the 16-byte
/// [`SealedPage`] XXH3-128 trailer).
#[derive(Debug, FromBytes, IntoBytes, Immutable, KnownLayout, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct TaskCheckpointsPage {
    pub magic: [u8; 8],
    pub format_version: U32,
    pub role: u8,
    pub entry_count: u8,
    pub reserved0: [u8; 2],
    pub array_guid: [u8; 16],
    pub reserved1: [u8; 16],
    pub entries: [WireTaskCheckpoint; MAX_CHECKPOINT_SLOTS],
    pub reserved_tail: [u8; 1984],
}

const _: () = assert!(size_of::<TaskCheckpointsPage>() == SEALED_BODY_LEN);
const _: () = assert!(align_of::<TaskCheckpointsPage>() == 1);
const _: () = assert!(offset_of!(TaskCheckpointsPage, magic) == 0);
const _: () = assert!(offset_of!(TaskCheckpointsPage, format_version) == 8);
const _: () = assert!(offset_of!(TaskCheckpointsPage, role) == 12);
const _: () = assert!(offset_of!(TaskCheckpointsPage, entry_count) == 13);
const _: () = assert!(offset_of!(TaskCheckpointsPage, reserved0) == 14);
const _: () = assert!(offset_of!(TaskCheckpointsPage, array_guid) == 16);
const _: () = assert!(offset_of!(TaskCheckpointsPage, reserved1) == 32);
const _: () = assert!(offset_of!(TaskCheckpointsPage, entries) == 48);
const _: () = assert!(offset_of!(TaskCheckpointsPage, reserved_tail) == 2096);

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

    fn to_wire(&self) -> WireTaskCheckpoint {
        WireTaskCheckpoint {
            task_kind: self.task_kind as u8,
            clean_pause: u8::from(self.clean_pause),
            phase: self.phase,
            reserved: 0,
            old_part_uuid: *self.old_part_uuid.as_bytes(),
            new_part_uuid: *self.new_part_uuid.as_bytes(),
            new_meta_part_uuid: self.new_meta_part_uuid.map_or([0u8; 16], |u| *u.as_bytes()),
            new_intent_part_uuid: self
                .new_intent_part_uuid
                .map_or([0u8; 16], |u| *u.as_bytes()),
            cursor_bytes: U64::new(self.cursor_bytes),
            parity_epoch: U64::new(self.parity_epoch),
            entry_reserved: [0u8; 44],
        }
    }

    fn try_from_wire(wire: &WireTaskCheckpoint) -> Option<Self> {
        if wire.reserved != 0 || !is_all_zero(&wire.entry_reserved) {
            return None;
        }
        let task_kind = TaskKind::from_u8(wire.task_kind)?;
        let clean_pause = match wire.clean_pause {
            0 => false,
            1 => true,
            _ => return None,
        };
        let old_part_uuid = PayloadPartUuid::try_from_bytes(wire.old_part_uuid)?;
        let new_part_uuid = PayloadPartUuid::try_from_bytes(wire.new_part_uuid)?;
        let new_meta_part_uuid = MetaPartUuid::try_from_bytes(wire.new_meta_part_uuid);
        let new_intent_part_uuid = IntentPartUuid::try_from_bytes(wire.new_intent_part_uuid);
        let entry = Self {
            task_kind,
            clean_pause,
            phase: wire.phase,
            old_part_uuid,
            new_part_uuid,
            new_meta_part_uuid,
            new_intent_part_uuid,
            cursor_bytes: wire.cursor_bytes.get(),
            parity_epoch: wire.parity_epoch.get(),
        };
        entry.is_valid().then_some(entry)
    }
}

/// Domain representation of a pool's unified `checkpoints.state` file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TaskCheckpoints {
    pub array_guid: PoolGuid,
    pub entries: Vec<TaskCheckpoint>,
}

fn entries_are_table_valid(entries: &[TaskCheckpoint]) -> bool {
    if entries.is_empty() || entries.len() > MAX_CHECKPOINT_SLOTS {
        return false;
    }
    let mut has_rebuild = false;
    let mut has_clear_or_sync = false;
    for (idx, e) in entries.iter().enumerate() {
        if !e.is_valid() {
            return false;
        }
        if e.task_kind.is_rebuild() {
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

impl TaskCheckpoints {
    /// Construct a validated single-entry checkpoint table.
    pub fn single(array_guid: PoolGuid, entry: TaskCheckpoint) -> Self {
        Self {
            array_guid,
            entries: vec![entry],
        }
    }

    /// True iff all entries and table-level invariants (non-empty `1..=16`,
    /// per-entry rules, no duplicate `old_part_uuid`, `Rebuild*` mutually
    /// exclusive with `ClearData`/`SyncParity`) hold.
    pub fn is_valid(&self) -> bool {
        entries_are_table_valid(&self.entries)
    }

    /// Convert to the little-endian wire layout for sealing, returning `None`
    /// if any table or entry invariant is violated.
    pub fn try_to_wire(&self) -> Option<TaskCheckpointsPage> {
        if !self.is_valid() {
            return None;
        }
        let mut page = TaskCheckpointsPage::new_zeroed();
        page.magic = FORMAT_MAGIC;
        page.format_version = U32::new(FORMAT_VERSION);
        page.role = PageRole::TaskCheckpoints as u8;
        page.entry_count = self.entries.len() as u8;
        page.array_guid = *self.array_guid.as_bytes();
        for (dst, src) in page.entries.iter_mut().zip(self.entries.iter()) {
            *dst = src.to_wire();
        }
        Some(page)
    }

    /// Decode and strictly validate a wire page body.
    pub fn try_from_wire(wire: &TaskCheckpointsPage) -> Option<Self> {
        if !check_common_header(
            wire.magic,
            wire.format_version.get(),
            wire.role,
            PageRole::TaskCheckpoints,
        ) || !is_all_zero(&wire.reserved0)
            || !is_all_zero(&wire.reserved1)
            || !is_all_zero(&wire.reserved_tail)
        {
            return None;
        }
        let count = wire.entry_count as usize;
        if count == 0 || count > MAX_CHECKPOINT_SLOTS {
            return None;
        }
        for unused in &wire.entries[count..] {
            if !is_all_zero(unused.as_bytes()) {
                return None;
            }
        }
        let array_guid = PoolGuid::try_from_bytes(wire.array_guid)?;
        let mut entries = Vec::with_capacity(count);
        for slot in &wire.entries[..count] {
            entries.push(TaskCheckpoint::try_from_wire(slot)?);
        }
        if !entries_are_table_valid(&entries) {
            return None;
        }
        Some(Self {
            array_guid,
            entries,
        })
    }

    /// Validate, serialize, and seal into a 4096-byte page ready to write
    /// atomically. Returns `None` if `self` violates any table/entry invariant.
    pub fn encode_page(&self) -> Option<[u8; PAGE_SIZE]> {
        let wire = self.try_to_wire()?;
        Some(SealedPage::seal_to_bytes(&wire))
    }

    /// Verify checksum/magic/version/role/reserved/GUID/entry invariants and
    /// decode a 4096-byte sealed page.
    pub fn decode_page(buf: &[u8]) -> Option<Self> {
        <Self as SealedRecord>::decode_page(buf, ())
    }
}

impl SealedRecord for TaskCheckpoints {
    type Wire = TaskCheckpointsPage;
    type Context = ();
    const ROLE: PageRole = PageRole::TaskCheckpoints;

    fn parse_wire(wire: &TaskCheckpointsPage, _ctx: ()) -> Option<Self> {
        Self::try_from_wire(wire)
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
    fn wire_layout_sizes_and_offsets_match_spec() {
        assert_eq!(size_of::<WireTaskCheckpoint>(), 128);
        assert_eq!(align_of::<WireTaskCheckpoint>(), 1);
        assert_eq!(size_of::<TaskCheckpointsPage>(), SEALED_BODY_LEN);
        assert_eq!(align_of::<TaskCheckpointsPage>(), 1);
        assert_eq!(offset_of!(TaskCheckpointsPage, entries), 48);
        assert_eq!(
            offset_of!(TaskCheckpointsPage, reserved_tail),
            48 + 16 * 128
        );
    }

    #[test]
    fn roundtrip_and_single_bit_flip_rejection() {
        let mut clear = sample_entry(TaskKind::ClearData, false);
        clear.old_part_uuid = payload_uuid(0x21);
        clear.new_part_uuid = payload_uuid(0x21);
        clear.phase = CLEAR_PHASE_PARITY_TAIL;
        let sync = sample_entry(TaskKind::SyncParity, true);
        let table = TaskCheckpoints {
            array_guid: pool_guid(0x11),
            entries: vec![clear, sync],
        };
        let page = table.encode_page().expect("valid table encodes");
        assert_eq!(TaskCheckpoints::decode_page(&page), Some(table.clone()));
        assert_eq!(TaskCheckpoints::decode_page(&page[..PAGE_SIZE - 1]), None);

        for byte_idx in 0..PAGE_SIZE {
            for bit in 0..8 {
                let mut corrupted = page;
                corrupted[byte_idx] ^= 1u8 << bit;
                assert!(
                    TaskCheckpoints::decode_page(&corrupted).is_none(),
                    "corrupted byte {byte_idx} bit {bit} accepted"
                );
            }
        }
    }

    #[test]
    fn max_16_entries_roundtrip() {
        let mut entries = Vec::with_capacity(MAX_CHECKPOINT_SLOTS);
        for i in 0..MAX_CHECKPOINT_SLOTS as u8 {
            let pu = payload_uuid(i + 1);
            let is_sync = i >= 13;
            entries.push(TaskCheckpoint {
                task_kind: if is_sync {
                    TaskKind::SyncParity
                } else {
                    TaskKind::ClearData
                },
                clean_pause: i % 2 == 0,
                phase: if is_sync { 0 } else { i % 2 },
                old_part_uuid: pu,
                new_part_uuid: pu,
                new_meta_part_uuid: Some(meta_uuid(i + 0x40)),
                new_intent_part_uuid: is_sync.then(|| intent_uuid(i + 0x80)),
                cursor_bytes: u64::from(i) * 4096,
                parity_epoch: if is_sync { u64::from(i) } else { 0 },
            });
        }
        let table = TaskCheckpoints {
            array_guid: pool_guid(0xAB),
            entries,
        };
        let page = table.encode_page().unwrap();
        assert_eq!(TaskCheckpoints::decode_page(&page), Some(table));
    }

    #[test]
    fn strict_parse_wire_rejects_all_malformed_variants() {
        let base_table = TaskCheckpoints::single(
            pool_guid(0x11),
            sample_entry(TaskKind::RebuildParity, false),
        );
        let base = base_table.try_to_wire().unwrap();
        assert!(TaskCheckpoints::try_from_wire(&base).is_some());

        let assert_rejected = |wire: TaskCheckpointsPage, label: &str| {
            assert!(
                TaskCheckpoints::decode_page(&SealedPage::seal_to_bytes(&wire)).is_none(),
                "{label} must be rejected"
            );
        };

        let mut w = base;
        w.magic[0] ^= 0xff;
        assert_rejected(w, "bad magic");

        let mut w = base;
        w.format_version = U32::new(FORMAT_VERSION + 1);
        assert_rejected(w, "bad version");

        let mut w = base;
        w.role = PageRole::Config as u8;
        assert_rejected(w, "bad role");

        for bad_count in [0u8, (MAX_CHECKPOINT_SLOTS + 1) as u8, 255] {
            let mut w = base;
            w.entry_count = bad_count;
            assert_rejected(w, "bad entry_count");
        }

        let mut w = base;
        w.reserved0[0] = 1;
        assert_rejected(w, "non-zero reserved0");

        let mut w = base;
        w.reserved1[15] = 1;
        assert_rejected(w, "non-zero reserved1");

        for idx in [0usize, 999, base.reserved_tail.len() - 1] {
            let mut w = base;
            w.reserved_tail[idx] = 1;
            assert_rejected(w, "non-zero reserved_tail");
        }

        // Unused entry slot non-zero.
        let mut w = base;
        w.entries[1].task_kind = 1;
        assert_rejected(w, "non-zero unused entry");

        // Zero required GUIDs.
        let mut w = base;
        w.array_guid = [0u8; 16];
        assert_rejected(w, "zero array_guid");

        let mut w = base;
        w.entries[0].old_part_uuid = [0u8; 16];
        assert_rejected(w, "zero old_part_uuid");

        let mut w = base;
        w.entries[0].new_part_uuid = [0u8; 16];
        assert_rejected(w, "zero new_part_uuid");

        // Invalid task_kind (0, reserved 5/6, 255), clean_pause, reserved, entry_reserved.
        for bad_kind in [0u8, 5, 6, 255] {
            let mut w = base;
            w.entries[0].task_kind = bad_kind;
            assert_rejected(w, "bad task_kind");
        }
        let mut w = base;
        w.entries[0].clean_pause = 2;
        assert_rejected(w, "bad clean_pause");

        let mut w = base;
        w.entries[0].reserved = 1;
        assert_rejected(w, "non-zero entry reserved");

        let mut w = base;
        w.entries[0].entry_reserved[43] = 1;
        assert_rejected(w, "non-zero entry_reserved");

        // Phase constraints: phase != 0 rejected on RebuildData/RebuildParity/SyncParity;
        // phase > 1 rejected on ClearData.
        for kind in [
            TaskKind::RebuildData,
            TaskKind::RebuildParity,
            TaskKind::SyncParity,
        ] {
            let mut w = TaskCheckpoints::single(pool_guid(0x11), sample_entry(kind, false))
                .try_to_wire()
                .unwrap();
            w.entries[0].phase = 1;
            assert_rejected(w, "non-zero phase on rebuild/sync");
        }
        let mut w =
            TaskCheckpoints::single(pool_guid(0x11), sample_entry(TaskKind::ClearData, false))
                .try_to_wire()
                .unwrap();
        w.entries[0].phase = 2;
        assert_rejected(w, "phase > 1 on ClearData");

        // ClearData and SyncParity require old_part_uuid == new_part_uuid.
        for kind in [TaskKind::ClearData, TaskKind::SyncParity] {
            let mut w = TaskCheckpoints::single(pool_guid(0x11), sample_entry(kind, false))
                .try_to_wire()
                .unwrap();
            w.entries[0].new_part_uuid = [0x99; 16];
            assert_rejected(w, "old != new on ClearData/SyncParity");
        }

        // RebuildData and ClearData require new_intent_part_uuid == 0 and parity_epoch == 0.
        for kind in [TaskKind::RebuildData, TaskKind::ClearData] {
            let mut w = TaskCheckpoints::single(pool_guid(0x11), sample_entry(kind, false))
                .try_to_wire()
                .unwrap();
            w.entries[0].new_intent_part_uuid = [0x77; 16];
            assert_rejected(w, "non-zero intent on RebuildData/ClearData");

            let mut w = TaskCheckpoints::single(pool_guid(0x11), sample_entry(kind, false))
                .try_to_wire()
                .unwrap();
            w.entries[0].parity_epoch = U64::new(1);
            assert_rejected(w, "non-zero parity_epoch on RebuildData/ClearData");
        }

        // Duplicate old_part_uuid rejected.
        let mut w =
            TaskCheckpoints::single(pool_guid(0x11), sample_entry(TaskKind::SyncParity, false))
                .try_to_wire()
                .unwrap();
        w.entry_count = 2;
        w.entries[1] = w.entries[0];
        assert_rejected(w, "duplicate old_part_uuid");

        // Rebuild* mutually exclusive with ClearData / SyncParity.
        for other_kind in [TaskKind::ClearData, TaskKind::SyncParity] {
            let mut other = sample_entry(other_kind, false);
            other.old_part_uuid = payload_uuid(0x88);
            other.new_part_uuid = payload_uuid(0x88);
            let mut w = base;
            w.entry_count = 2;
            w.entries[1] = other.to_wire();
            assert_rejected(w, "Rebuild mixed with ClearData/SyncParity");
        }

        // Optional meta/intent UUIDs may be zero.
        let mut opt_zero = base;
        opt_zero.entries[0].new_meta_part_uuid = [0u8; 16];
        opt_zero.entries[0].new_intent_part_uuid = [0u8; 16];
        let dec = TaskCheckpoints::decode_page(&SealedPage::seal_to_bytes(&opt_zero))
            .expect("zero optional meta/intent UUIDs remain valid");
        assert_eq!(dec.entries[0].new_meta_part_uuid, None);
        assert_eq!(dec.entries[0].new_intent_part_uuid, None);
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
