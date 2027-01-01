//! Unified 1-phase monotonic A/B mirrored config store over `1 MiB` [`BlockDev`]
//! replicas (`Slot A @ 0`, `Slot B @ 512 KiB`, `CONFIG_LAYOUT`).
//!
//! Every config replica — whether a GPT metadata partition (`ReplicaId::Disk`)
//! or a host `config.img` (`ReplicaId::Host`) — stores the exact same two-slot
//! contiguous A/B layout (`512 KiB` per slot, `1 MiB` container):
//!
//! ```text
//! Offset 0x00000 (  0 KiB): Slot A — SealedFrame<Config> (4 KiB..=512 KiB)
//! Offset 0x80000 (512 KiB): Slot B — SealedFrame<Config> (4 KiB..=512 KiB)
//! ```
//!
//! # 1-Phase Monotonic A/B Commit
//!
//! Single writer (the daemon or an offline admin holding `pool.lock`),
//! serialized at compile time via exclusive `&mut self` on `roll_forward*` /
//! `update*` / `try_update*`. Every update tracks each replica's `AbSlot`
//! (`live_slot`, `epoch`), advances `next_seqno` strictly before writing, and
//! writes `(seqno, parent_hash = prev_committed_hash)` directly into
//! `live_slot.other()` + `flush()` across all `Disk` replicas first, then `Host`,
//! updating `AbSlot::live_slot` strictly after `flush()` succeeds (preserving
//! the last confirmed-durable `ab` on write-ok / flush-err).
//!
//! # Uniform Assembly Resolution (`read_agree` -> `roll_forward`)
//!
//! `read_agree()` issues ZERO writes and inspects both pages `[0, 1]` of every
//! replica uniformly (disks and host treated identically — no silent host
//! overwrites):
//! - Pick the highest `seqno` across all readable replicas (`best`). Any two
//!   replicas at `best.seqno` with differing content -> `ConfigStoreError::Diverged`.
//! - Disk replicas whose `meta_part_uuid` is not in `best.meta`'s active
//!   `MemberState::Ok` members (failed, removed, or stale spare disks) are
//!   warned and ignored.
//! - Any active replica (disk OR host) at `older.seqno < best.seqno` is auto
//!   rolled forward **only** when `older.seqno + 1 == best.seqno &&
//!   older.payload_hash == best.parent_hash`. Any `parent_hash` mismatch or lag
//!   of `>= 2` seqnos returns `ConfigStoreError::LineageDiverged` with a
//!   structured `Vec<ReplicaSummary>` for `ferraid pool recover --accept-replica`.
//! - A read `EIO` on `ReplicaId::Host` is tolerated (marked for roll-forward)
//!   only when at least one disk replica (or another host replica) exists; it is
//!   fatal on a sole host replica (`Host`-only placement).

use std::collections::BTreeSet;
use std::fmt;

use crate::blockdev::{BlockDev, DevError};
use crate::format::ab_slot::{AbSlot, AbSlotWriteError, Slot, SlotRead};
use crate::format::config_page::{CONFIG_LAYOUT, ConfigSlotDoc, EncodedConfigMeta};
pub use crate::format::config_page::{
    CONFIG_MIN_BYTES, CONFIG_SLOT_BYTES, ConfigDecodeError, DecodedConfigPage, canonical_meta_hash,
};
use crate::format::sealed::{Cbor, CborError, FrameError};
use crate::meta::{ArrayMeta, Hash128, MemberState, MetaError, MetaPartUuid, PoolGuid};

/// Typed identity of one config replica managed by [`ConfigMirror`].
///
/// - [`ReplicaId::Disk`] **MUST** carry the replica's **metadata partition
///   UUID** ([`crate::meta::MemberMeta::meta_part_uuid`], GPT
///   `FERRAID_META_TYPE_GUID`) — **NEVER** the payload partition `part_uuid`.
///   [`ConfigMirror::read_agree`] checks observed disk replicas against the
///   exact `meta_part_uuid` set of `MemberState::Ok` config-bearing members so
///   stale `Failed`/ejected disks or fresh spares are cleanly ignored.
/// - [`ReplicaId::Host`] identifies the host `config.img` replica (`Host(0)`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ReplicaId {
    /// On-disk GPT metadata partition identified by its `meta_part_uuid`.
    Disk(MetaPartUuid),
    /// Host `config.img` replica identified by index.
    Host(usize),
}

impl ReplicaId {
    /// True iff this replica lives on a member disk's GPT metadata partition.
    pub const fn is_disk(self) -> bool {
        matches!(self, Self::Disk(_))
    }

    /// True iff this replica lives in a host `config.img` file.
    pub const fn is_host(self) -> bool {
        matches!(self, Self::Host(_))
    }

    /// Returns the disk metadata partition UUID if this is [`Self::Disk`].
    pub const fn disk_meta_uuid(self) -> Option<MetaPartUuid> {
        match self {
            Self::Disk(u) => Some(u),
            Self::Host(_) => None,
        }
    }
}

impl fmt::Display for ReplicaId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Disk(u) => write!(f, "disk:{u}"),
            Self::Host(idx) => write!(f, "host:{idx}"),
        }
    }
}

/// Compact header summary of one readable config replica, attached to
/// divergence errors so operators can inspect branches and pass
/// `--accept-replica <target>`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReplicaSummary {
    pub id: ReplicaId,
    pub seqno: u64,
    pub payload_hash: Hash128,
    pub parent_hash: Hash128,
}

impl fmt::Display for ReplicaSummary {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{} seqno={} hash={} parent={}",
            self.id,
            self.seqno,
            self.payload_hash.short_hex(),
            self.parent_hash.short_hex()
        )
    }
}

/// Identifies which replica in a [`ConfigMirror`] failed during I/O.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FailedReplica {
    /// Position of the failing replica in the mirror's active replica list.
    pub index: usize,
    /// Typed identity (`ReplicaId::Disk(meta_part_uuid)` or `ReplicaId::Host(n)`).
    pub id: ReplicaId,
}

/// Typed outcome of a 1-phase monotonic A/B [`ConfigMirror`] update.
///
/// Separates aborted updates (zero writes landed), durable commits
/// (`durable_replicas >= 1`), and in-doubt writes (at least one `write_at`
/// landed in volatile cache, yet zero replicas completed `flush()`).
#[must_use]
#[derive(Debug)]
pub enum ConfigUpdateOutcome<R = ()> {
    /// No page write landed on any replica (pre-flight/edit validation failed,
    /// lazy probe failed, counter overflow, or every `write_at` failed).
    /// `mirror.current()` and `mirror.seqno()` are unchanged.
    Aborted {
        failed: Vec<(Option<FailedReplica>, ConfigStoreError)>,
    },
    /// At least one replica durably flushed `seqno` (`durable_replicas >= 1`).
    /// `mirror.current()` and `mirror.seqno()` have advanced to `seqno`.
    /// `failed` collects every per-replica error observed (empty on a clean
    /// full commit).
    Committed {
        seqno: u64,
        value: R,
        durable_replicas: usize,
        failed: Vec<(Option<FailedReplica>, ConfigStoreError)>,
    },
    /// At least one replica's `write_at(seqno)` succeeded, yet **zero**
    /// replicas completed `flush()` (`durable_replicas == 0`).
    ///
    /// `mirror.next_seqno()` stays advanced past `seqno`, every written
    /// replica's cached `ab` slot stays at the last confirmed-durable slot (or
    /// `None` if none was ever confirmed durable), and `mirror.current()` /
    /// `mirror.seqno()` are **not** advanced.
    InDoubt {
        seqno: u64,
        failed: Vec<(Option<FailedReplica>, ConfigStoreError)>,
    },
}

impl<R> ConfigUpdateOutcome<R> {
    /// All replica/mirror errors recorded during this update attempt.
    pub fn failed(&self) -> &[(Option<FailedReplica>, ConfigStoreError)] {
        match self {
            Self::Aborted { failed }
            | Self::Committed { failed, .. }
            | Self::InDoubt { failed, .. } => failed,
        }
    }

    /// Collapse into a strict `Result` succeeding ONLY on a clean commit with
    /// zero replica failures (`Committed { failed: [], .. }`).
    pub fn into_strict_result(self) -> Result<(u64, R), ConfigStoreError> {
        match self {
            Self::Committed {
                seqno,
                value,
                failed,
                ..
            } if failed.is_empty() => Ok((seqno, value)),
            Self::Aborted { failed }
            | Self::Committed { failed, .. }
            | Self::InDoubt { failed, .. } => Err(select_primary_error(failed)),
        }
    }
}

/// Errors from the config store. A torn/invalid SLOT is never an error —
/// readers fall back; these are real faults.
#[derive(Debug)]
pub enum ConfigStoreError {
    /// Device IO failed.
    Dev(DevError),
    /// The document failed [`ArrayMeta::validate`] or a fallible edit callback
    /// rejected the update before any write.
    Invalid(MetaError),
    /// No replica in the mirror set yielded any valid config.
    NoValidConfig,
    /// Two replicas present the same seqno with different content
    /// (split brain or corruption).
    Diverged {
        seqno: u64,
        replicas: Vec<ReplicaSummary>,
    },
    /// An active replica at `older_seq < newer_seq` cannot be auto rolled
    /// forward because either `older_seq + 1 != newer_seq` (lag `>= 2`) or
    /// `older.payload_hash != newer.parent_hash`.
    LineageDiverged {
        older_seq: u64,
        newer_seq: u64,
        replicas: Vec<ReplicaSummary>,
    },
    /// A config `seqno` or page `epoch` counter reached `u64::MAX` and cannot
    /// advance monotonically.
    CounterOverflow,
    /// A config replica device is smaller than [`CONFIG_MIN_BYTES`] (`1 MiB`).
    ReplicaTooSmall { required: u64, available: u64 },
}

impl ConfigStoreError {
    /// Structured replica summaries attached to conflict/divergence errors
    /// (`Diverged` / `LineageDiverged`), for operator display.
    pub fn conflict_replicas(&self) -> Option<&[ReplicaSummary]> {
        match self {
            Self::Diverged { replicas, .. } | Self::LineageDiverged { replicas, .. } => {
                Some(replicas.as_slice())
            }
            _ => None,
        }
    }
}

fn fmt_replica_list(f: &mut fmt::Formatter<'_>, replicas: &[ReplicaSummary]) -> fmt::Result {
    if replicas.is_empty() {
        return Ok(());
    }
    f.write_str(" [")?;
    for (i, r) in replicas.iter().enumerate() {
        if i > 0 {
            f.write_str("; ")?;
        }
        write!(f, "{r}")?;
    }
    f.write_str("]")
}

impl fmt::Display for ConfigStoreError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ConfigStoreError::Dev(e) => write!(f, "device error: {e}"),
            ConfigStoreError::Invalid(e) => write!(f, "invalid config document: {e}"),
            ConfigStoreError::NoValidConfig => f.write_str("no valid config slot on any replica"),
            ConfigStoreError::Diverged { seqno, replicas } => {
                write!(
                    f,
                    "config seqno {seqno} has divergent content across replicas (split brain?); \
                     resolve with `ferraid pool recover --accept-replica <target>`"
                )?;
                fmt_replica_list(f, replicas)
            }
            ConfigStoreError::LineageDiverged {
                older_seq,
                newer_seq,
                replicas,
            } => {
                write!(
                    f,
                    "config lineage diverged: seqno {older_seq} cannot auto roll-forward to seqno \
                     {newer_seq}; resolve with `ferraid pool recover --accept-replica <target>`"
                )?;
                fmt_replica_list(f, replicas)
            }
            ConfigStoreError::CounterOverflow => {
                f.write_str("config seqno or epoch counter overflow")
            }
            ConfigStoreError::ReplicaTooSmall {
                required,
                available,
            } => write!(f, "config replica too small ({available} B < {required} B)"),
        }
    }
}

impl std::error::Error for ConfigStoreError {}

impl From<DevError> for ConfigStoreError {
    fn from(e: DevError) -> Self {
        ConfigStoreError::Dev(e)
    }
}

impl From<MetaError> for ConfigStoreError {
    fn from(e: MetaError) -> Self {
        ConfigStoreError::Invalid(e)
    }
}

fn decode_slot_reads(
    slots: [SlotRead<ConfigSlotDoc, CborError>; 2],
    expect_guid: Option<&PoolGuid>,
) -> [Option<DecodedConfigPage>; 2] {
    slots.map(|sr| match sr {
        SlotRead::Valid(doc) => DecodedConfigPage::try_from_doc(doc, expect_guid.copied()).ok(),
        SlotRead::OutOfRange | SlotRead::Blank | SlotRead::Corrupt(_) => None,
    })
}

/// Read and strictly verify both slots (`Slot::A @ 0`, `Slot::B @ 512 KiB`)
/// of one config device. Invalid/blank/torn/out-of-range slots return `None`;
/// device IO errors propagate.
pub async fn read_both_slots<D: BlockDev>(
    dev: &D,
    expect_guid: Option<&PoolGuid>,
) -> Result<[Option<DecodedConfigPage>; 2], ConfigStoreError> {
    let raw = AbSlot::read_slots::<Cbor<ConfigSlotDoc>, D>(dev, CONFIG_LAYOUT).await?;
    Ok(decode_slot_reads(raw, expect_guid))
}

/// Lockless reader for a config replica with 1 bounded ABA retry on dual
/// `ChecksumMismatch`. Returns the highest `(seqno, epoch)` valid slot.
pub async fn read_best_lockless<D: BlockDev>(
    dev: &D,
    expect_guid: Option<&PoolGuid>,
) -> Result<Option<DecodedConfigPage>, ConfigStoreError> {
    let raw = AbSlot::read_slots_lockless::<Cbor<ConfigSlotDoc>, D>(dev, CONFIG_LAYOUT).await?;
    let slots = decode_slot_reads(raw, expect_guid);
    Ok(summarize_slots(&slots).best.map(|(doc, _)| doc))
}

/// Decoded summary of a replica's A/B slot pair.
struct SlotSummary {
    best: Option<(DecodedConfigPage, Slot)>,
    max_epoch: u64,
    max_seqno: u64,
}

/// Pick the highest `(seqno, epoch)` valid slot from an A/B pair (ties break to
/// `Slot::A`), along with `(max_epoch, max_seqno)` across both slots.
fn summarize_slots(slots: &[Option<DecodedConfigPage>; 2]) -> SlotSummary {
    let mut best: Option<(DecodedConfigPage, Slot)> = None;
    let mut max_epoch = 0u64;
    let mut max_seqno = 0u64;
    for (slot, doc_opt) in Slot::ALL.into_iter().zip(slots.iter()) {
        let Some(doc) = doc_opt else { continue };
        max_epoch = max_epoch.max(doc.epoch);
        max_seqno = max_seqno.max(doc.seqno);
        if best
            .as_ref()
            .is_none_or(|(b, _)| (doc.seqno, doc.epoch) > (b.seqno, b.epoch))
        {
            best = Some((doc.clone(), slot));
        }
    }
    SlotSummary {
        best,
        max_epoch,
        max_seqno,
    }
}

/// Read the best valid slot on one config device (highest `(seqno, epoch)`,
/// ties break to slot `0`), returning both the decoded document and slot index.
pub async fn read_best_with_slot<D: BlockDev>(
    dev: &D,
    expect_guid: Option<&PoolGuid>,
) -> Result<Option<(DecodedConfigPage, u8)>, ConfigStoreError> {
    let slots = read_both_slots(dev, expect_guid).await?;
    Ok(summarize_slots(&slots).best.map(|(d, s)| (d, s as u8)))
}

/// Read the best valid slot on one config device.
pub async fn read_best<D: BlockDev>(
    dev: &D,
    expect_guid: Option<&PoolGuid>,
) -> Result<Option<DecodedConfigPage>, ConfigStoreError> {
    Ok(read_best_with_slot(dev, expect_guid)
        .await?
        .map(|(doc, _)| doc))
}

fn map_frame_err(err: FrameError<CborError>, member_count: usize) -> ConfigStoreError {
    match err {
        FrameError::PayloadTooLarge(_) => {
            ConfigStoreError::Invalid(MetaError::TooManyMembers(member_count))
        }
        _ => ConfigStoreError::Dev(DevError::InvalidRange),
    }
}

fn map_write_err(
    err: AbSlotWriteError<CborError>,
    member_count: usize,
) -> (bool, ConfigStoreError) {
    match err {
        AbSlotWriteError::DevWrite(e) => (false, ConfigStoreError::Dev(e)),
        AbSlotWriteError::DevFlush(e) => (true, ConfigStoreError::Dev(e)),
        AbSlotWriteError::DeviceTooSmall {
            required,
            available,
        } => (
            false,
            ConfigStoreError::ReplicaTooSmall {
                required,
                available,
            },
        ),
        AbSlotWriteError::Frame(e) => (false, map_frame_err(e, member_count)),
    }
}

/// Write a single v2 config slot into `slot` (`0` = Slot A, `1` = Slot B) and flush.
#[cfg(any(test, feature = "test-utils"))]
pub async fn write_slot<D: BlockDev>(
    dev: &D,
    slot: u8,
    seqno: u64,
    epoch: u64,
    parent_hash: Hash128,
    meta: &ArrayMeta,
) -> Result<(), ConfigStoreError> {
    let slot = match slot {
        0 => Slot::A,
        1 => Slot::B,
        _ => return Err(ConfigStoreError::Dev(DevError::InvalidRange)),
    };
    let encoded = EncodedConfigMeta::try_from_meta(meta).map_err(ConfigStoreError::Invalid)?;
    let frame = encoded
        .encode_slot_to_aligned(seqno, epoch, parent_hash)
        .map_err(|e| map_frame_err(e, meta.members.len()))?;
    AbSlot::write_frame::<D, CborError>(dev, CONFIG_LAYOUT, slot, &frame)
        .await
        .map_err(|e| map_write_err(e, meta.members.len()).1)
}

/// Pick the most actionable error from a non-empty failure list: prefer a fatal
/// disk error, then a fatal host error, otherwise preserve the first error.
fn select_primary_error(
    failed: Vec<(Option<FailedReplica>, ConfigStoreError)>,
) -> ConfigStoreError {
    fn rank(rep: Option<FailedReplica>, err: &ConfigStoreError) -> u8 {
        match (rep, err) {
            (
                Some(FailedReplica {
                    id: ReplicaId::Disk(_),
                    ..
                }),
                ConfigStoreError::Dev(de),
            ) if de.is_fatal() => 3,
            (
                Some(FailedReplica {
                    id: ReplicaId::Host(_),
                    ..
                }),
                ConfigStoreError::Dev(de),
            ) if de.is_fatal() => 2,
            _ => 1,
        }
    }
    let mut best: Option<(u8, ConfigStoreError)> = None;
    for (rep, err) in failed {
        let r = rank(rep, &err);
        if best.as_ref().is_none_or(|(br, _)| r > *br) {
            best = Some((r, err));
        }
    }
    best.map_or(ConfigStoreError::NoValidConfig, |(_, err)| err)
}

/// What assembly found and did (surfaced through `status`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AssembleReport {
    pub adopted_seqno: u64,
    /// Indices into [`ConfigMirror::replicas`] that held an older seqno (or
    /// missing/corrupt config) and were rolled forward.
    pub repropagated: Vec<usize>,
    /// True if the adopted seqno was not present on every active replica (a
    /// torn update or stale replica was repaired by this assembly).
    pub torn_adopted: bool,
}

/// Pre-encoded payload parameters shared across replicas in one write/roll-forward pass.
struct SlotWriteSpec<'a> {
    seqno: u64,
    parent_hash: Hash128,
    member_count: usize,
    encoded: &'a EncodedConfigMeta,
}

/// Seal, write, and flush one v2 config slot to `rep` at `slot`, tagging any
/// error with `FailedReplica { index, id }`.
async fn write_replica_slot<D: BlockDev, T>(
    index: usize,
    rep: &ConfigReplica<D, T>,
    slot: Slot,
    epoch: u64,
    spec: &SlotWriteSpec<'_>,
) -> (bool, Result<(), (Option<FailedReplica>, ConfigStoreError)>) {
    let frame = match spec
        .encoded
        .encode_slot_to_aligned(spec.seqno, epoch, spec.parent_hash)
    {
        Ok(f) => f,
        Err(e) => {
            let (written, err) = map_write_err(AbSlotWriteError::Frame(e), spec.member_count);
            return (
                written,
                Err((Some(FailedReplica { index, id: rep.id }), err)),
            );
        }
    };
    match AbSlot::write_frame::<D, CborError>(&rep.dev, CONFIG_LAYOUT, slot, &frame).await {
        Ok(()) => (true, Ok(())),
        Err(e) => {
            let (written, err) = map_write_err(e, spec.member_count);
            (
                written,
                Err((Some(FailedReplica { index, id: rep.id }), err)),
            )
        }
    }
}

/// Pending assembly repair action for one replica (executed by `roll_forward`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ReplicaRepair {
    /// Active replica already holds the adopted document; flush on roll-forward
    /// to ensure durability of any volatile page left by a prior flush EIO.
    Clean,
    /// Active replica must receive the adopted document (`live_slot.other()` if
    /// `ab.is_some()`, else both slots `[Slot::A, Slot::B]`).
    Commit,
}

/// One config replica managed by [`ConfigMirror`].
struct ConfigReplica<D: BlockDev, T = ()> {
    dev: D,
    id: ReplicaId,
    tag: T,
    ab: Option<AbSlot>,
    repair: ReplicaRepair,
}

impl<D: BlockDev, T> ConfigReplica<D, T> {
    fn new(dev: D, id: ReplicaId, tag: T) -> Self {
        Self {
            dev,
            id,
            tag,
            ab: None,
            repair: ReplicaRepair::Clean,
        }
    }

    fn epochs_needed_for_repair(&self) -> u64 {
        match self.repair {
            ReplicaRepair::Clean => 0,
            ReplicaRepair::Commit => {
                if self.ab.is_some() {
                    1
                } else {
                    2
                }
            }
        }
    }
}

/// Replica indices ordered canonically for writes: all `Disk` replicas first
/// (preserving relative order), then all `Host` replicas.
fn disk_then_host_indices<D: BlockDev, T>(replicas: &[ConfigReplica<D, T>]) -> Vec<usize> {
    let mut order = Vec::with_capacity(replicas.len());
    for want_disk in [true, false] {
        for (idx, rep) in replicas.iter().enumerate() {
            if rep.id.is_disk() == want_disk {
                order.push(idx);
            }
        }
    }
    order
}

/// Per-replica decoded state collected during [`ConfigMirror::read_agree_tagged`].
struct ProbedReplica {
    id: ReplicaId,
    best: Option<(DecodedConfigPage, Slot)>,
    max_epoch: u64,
    max_seqno: u64,
    host_read_errored: bool,
}

impl ProbedReplica {
    fn doc(&self) -> Option<&DecodedConfigPage> {
        self.best.as_ref().map(|(d, _)| d)
    }
}

/// Build structured [`ReplicaSummary`] entries from `probed`, optionally
/// excluding retired disk replicas outside `active_disk_meta_uuids`.
fn summarize_probed(
    probed: &[ProbedReplica],
    active_disk_meta_uuids: Option<&BTreeSet<MetaPartUuid>>,
) -> Vec<ReplicaSummary> {
    probed
        .iter()
        .filter_map(|p| {
            if let (Some(active), ReplicaId::Disk(mpu)) = (active_disk_meta_uuids, p.id)
                && !active.contains(&mpu)
            {
                return None;
            }
            let doc = p.doc()?;
            Some(ReplicaSummary {
                id: p.id,
                seqno: doc.seqno,
                payload_hash: doc.payload_hash,
                parent_hash: doc.parent_hash,
            })
        })
        .collect()
}

/// Exact set of metadata partition UUIDs (`meta_part_uuid`) belonging to
/// `MemberState::Ok` config-bearing members declared in `meta`.
fn expected_disk_meta_uuids(meta: &ArrayMeta) -> BTreeSet<MetaPartUuid> {
    meta.members
        .iter()
        .filter(|m| m.state == MemberState::Ok)
        .filter_map(|m| m.meta_part_uuid)
        .collect()
}

/// Unified 1-phase monotonic A/B mirrored-config store over
/// `Vec<ConfigReplica<D, T>>`.
///
/// Every method is an admin-path operation (never on the hot data IO path).
/// Mutating async operations (`roll_forward*`, `update*`, `try_update*`) take
/// `&mut self`, enforcing single-writer serialization at compile time.
pub struct ConfigMirror<D: BlockDev, T = ()> {
    replicas: Vec<ConfigReplica<D, T>>,
    seqno: u64,
    committed_hash: Hash128,
    parent_hash: Hash128,
    #[cfg_attr(feature = "canary-config-reuse-seqno", allow(dead_code))]
    next_seqno: u64,
    next_epoch: u64,
    current: ArrayMeta,
}

impl<D: BlockDev> ConfigMirror<D, ()> {
    /// Format-time: initialize both A/B slots (`Page 0` at `epoch = 1`, `Page 1`
    /// at `epoch = 2`, `seqno = 1`, `parent_hash = ZERO`) and flush on every
    /// replica (`Disk` replicas first, then `Host` replicas).
    pub async fn format(
        replicas: Vec<(D, ReplicaId)>,
        initial: ArrayMeta,
    ) -> Result<Self, ConfigStoreError> {
        Self::format_tagged(
            replicas.into_iter().map(|(d, id)| (d, id, ())).collect(),
            initial,
        )
        .await
    }

    /// Phase 1 of assembly (strictly READ-ONLY): read both pages `[0, 1]` of
    /// every replica and deterministically resolve uniform agreement.
    ///
    /// Disk and host replicas are treated uniformly (no silent host overwrites).
    /// Issues ZERO writes so callers can inspect the agreed config and prune
    /// inactive replicas before calling [`Self::roll_forward`].
    ///
    /// Each [`ReplicaId::Disk`] carries the replica's [`MetaPartUuid`] (NOT
    /// the payload `part_uuid`). Disk replicas absent from `best.meta`'s
    /// `MemberState::Ok` config-bearing members are warned and ignored.
    pub async fn read_agree(
        replicas: Vec<(D, ReplicaId)>,
        expect_guid: Option<&PoolGuid>,
    ) -> Result<Self, ConfigStoreError> {
        Self::read_agree_tagged(
            replicas.into_iter().map(|(d, id)| (d, id, ())).collect(),
            expect_guid,
        )
        .await
    }

    /// Assembly-time agreement: convenience wrapper over
    /// [`Self::read_agree`] + [`Self::roll_forward`].
    pub async fn assemble(
        replicas: Vec<(D, ReplicaId)>,
        expect_guid: Option<&PoolGuid>,
    ) -> Result<(Self, AssembleReport), ConfigStoreError> {
        Self::assemble_tagged(
            replicas.into_iter().map(|(d, id)| (d, id, ())).collect(),
            expect_guid,
        )
        .await
    }

    /// Append a replica to the mirror set without disturbing existing replicas'
    /// cached `AbSlot` states. Its live slot is probed lazily on the next write.
    #[cfg(any(test, feature = "test-utils"))]
    pub fn push_replica(&mut self, dev: D, id: ReplicaId) {
        self.push_replica_tagged(dev, id, ());
    }

    /// Replace the mirror's active replica set (unknown slot caches are probed
    /// lazily before their next write).
    #[cfg(any(test, feature = "test-utils"))]
    pub fn set_replicas(&mut self, replicas: Vec<(D, ReplicaId)>) {
        self.set_replicas_tagged(replicas.into_iter().map(|(d, id)| (d, id, ())).collect());
    }
}

impl<D: BlockDev, T> ConfigMirror<D, T> {
    fn alloc_epoch(&mut self) -> Result<u64, ConfigStoreError> {
        let next = self
            .next_epoch
            .checked_add(1)
            .ok_or(ConfigStoreError::CounterOverflow)?;
        self.next_epoch = next;
        Ok(next)
    }

    /// Format-time with caller-attached per-replica metadata tags `T`.
    pub(crate) async fn format_tagged(
        replicas: Vec<(D, ReplicaId, T)>,
        initial: ArrayMeta,
    ) -> Result<Self, ConfigStoreError> {
        if replicas.is_empty() {
            return Err(ConfigStoreError::NoValidConfig);
        }
        let encoded =
            EncodedConfigMeta::try_from_meta(&initial).map_err(ConfigStoreError::Invalid)?;
        let payload_hash = encoded.payload_hash();
        let frame_a = encoded
            .encode_slot_to_aligned(1, 1, Hash128::ZERO)
            .map_err(|e| map_write_err(AbSlotWriteError::Frame(e), initial.members.len()).1)?;
        let frame_b = encoded
            .encode_slot_to_aligned(1, 2, Hash128::ZERO)
            .map_err(|e| map_write_err(AbSlotWriteError::Frame(e), initial.members.len()).1)?;

        let mut mirror_replicas: Vec<ConfigReplica<D, T>> = replicas
            .into_iter()
            .map(|(dev, id, tag)| ConfigReplica::new(dev, id, tag))
            .collect();

        // Pre-check every replica's capacity before writing any disk so an
        // undersized replica never leaves earlier disks half-formatted.
        for rep in &mirror_replicas {
            if rep.dev.len_bytes() < CONFIG_MIN_BYTES {
                return Err(ConfigStoreError::ReplicaTooSmall {
                    required: CONFIG_MIN_BYTES,
                    available: rep.dev.len_bytes(),
                });
            }
        }

        for idx in disk_then_host_indices(&mirror_replicas) {
            let rep = &mut mirror_replicas[idx];
            rep.dev
                .write_at(CONFIG_LAYOUT.slot_off(Slot::A), &frame_a)
                .await?;
            rep.dev
                .write_at(CONFIG_LAYOUT.slot_off(Slot::B), &frame_b)
                .await?;
            rep.dev.flush().await?;
            rep.ab = Some(AbSlot::new(CONFIG_LAYOUT, Slot::B, 2));
        }

        Ok(Self {
            replicas: mirror_replicas,
            seqno: 1,
            committed_hash: payload_hash,
            parent_hash: Hash128::ZERO,
            next_seqno: 2,
            next_epoch: 2,
            current: initial,
        })
    }

    /// Phase 1 of assembly (strictly READ-ONLY) carrying caller-attached
    /// per-replica metadata tags `T` alongside each replica's cached `AbPair`
    /// and repair state.
    pub async fn read_agree_tagged(
        replicas: Vec<(D, ReplicaId, T)>,
        expect_guid: Option<&PoolGuid>,
    ) -> Result<Self, ConfigStoreError> {
        if replicas.is_empty() {
            return Err(ConfigStoreError::NoValidConfig);
        }

        let has_any_disk = replicas.iter().any(|(_, id, _)| id.is_disk());
        let host_count = replicas.iter().filter(|(_, id, _)| id.is_host()).count();

        let mut probed: Vec<ProbedReplica> = Vec::with_capacity(replicas.len());

        for (idx, (dev, id, _)) in replicas.iter().enumerate() {
            let mut host_read_errored = false;
            let slots = match read_both_slots(dev, expect_guid).await {
                Ok(s) => s,
                Err(ConfigStoreError::Dev(e))
                    if id.is_host() && (has_any_disk || host_count > 1) =>
                {
                    log::warn!(
                        "host config replica #{idx} ({id}) read failed ({e}); treating as \
                         unreadable and marking for roll-forward"
                    );
                    host_read_errored = true;
                    [None, None]
                }
                Err(e) => return Err(e),
            };

            let summary = summarize_slots(&slots);
            probed.push(ProbedReplica {
                id: *id,
                best: summary.best,
                max_epoch: summary.max_epoch,
                max_seqno: summary.max_seqno,
                host_read_errored,
            });
        }

        // ---- Step 1: Highest seqno uniformly across all replicas ----
        let Some(max_seq) = probed.iter().filter_map(|p| p.doc().map(|d| d.seqno)).max() else {
            return Err(ConfigStoreError::NoValidConfig);
        };

        let adopted = probed
            .iter()
            .filter_map(ProbedReplica::doc)
            .filter(|d| d.seqno == max_seq)
            .max_by_key(|d| d.epoch)
            .cloned()
            .expect("max_seq came from at least one readable replica");

        // Any replica (disk OR host) disagreeing at max_seq is a split-brain error.
        for p in &probed {
            if let Some(d) = p.doc()
                && d.seqno == max_seq
                && !d.same_content(&adopted)
            {
                return Err(ConfigStoreError::Diverged {
                    seqno: max_seq,
                    replicas: summarize_probed(&probed, None),
                });
            }
        }

        // ---- Step 2: Single `parent_hash` rule over active replicas ----
        // Disk replicas belonging to Failed/absent/removed members in
        // `adopted.meta` are warned and ignored directly inside `read_agree_tagged`.
        let active_disk_meta_uuids = expected_disk_meta_uuids(&adopted.meta);
        let is_retired_disk = |id: ReplicaId| -> bool {
            matches!(id, ReplicaId::Disk(mpu) if !active_disk_meta_uuids.contains(&mpu))
        };

        let mut max_epoch = adopted.epoch;
        let mut max_observed_seqno = adopted.seqno;
        for p in &probed {
            if is_retired_disk(p.id) {
                let is_pending_promotion = matches!(
                    p.id,
                    ReplicaId::Disk(mpu)
                        if adopted.meta.members.iter().any(|m| {
                            m.meta_part_uuid == Some(mpu)
                                && matches!(m.state, MemberState::Clearing | MemberState::Syncing)
                        })
                );
                if is_pending_promotion && p.doc().is_none() {
                    log::debug!(
                        "ignoring blank config replica {} on clearing/syncing member (seqno {})",
                        p.id,
                        adopted.seqno
                    );
                } else if let Some(d) = p.doc() {
                    log::warn!(
                        "ignoring stale/retired disk config replica {} (seqno {}, not in active Ok members of seqno {})",
                        p.id,
                        d.seqno,
                        adopted.seqno
                    );
                } else {
                    log::warn!(
                        "ignoring inactive disk config replica {} (not in active Ok members of seqno {})",
                        p.id,
                        adopted.seqno
                    );
                }
                continue;
            }
            max_epoch = max_epoch.max(p.max_epoch);
            max_observed_seqno = max_observed_seqno.max(p.max_seqno);

            if let Some(older) = p.doc()
                && older.seqno < adopted.seqno
            {
                let valid_roll_forward = older.seqno.checked_add(1) == Some(adopted.seqno)
                    && older.payload_hash == adopted.parent_hash;
                if !valid_roll_forward {
                    return Err(ConfigStoreError::LineageDiverged {
                        older_seq: older.seqno,
                        newer_seq: adopted.seqno,
                        replicas: summarize_probed(&probed, Some(&active_disk_meta_uuids)),
                    });
                }
            }
        }

        // Counter-overflow guards (never wrap or panic).
        let next_seqno = max_observed_seqno
            .checked_add(1)
            .ok_or(ConfigStoreError::CounterOverflow)?;
        if max_epoch.checked_add(1).is_none() {
            return Err(ConfigStoreError::CounterOverflow);
        }

        let adopted_seqno = adopted.seqno;
        // Exclude retired/failed/absent disk replicas from the returned mirror
        // so `total_replicas()`, `disk_count()`, `roll_forward()`, and future
        // `update()` calls only see and mutate active replicas.
        let mirror_replicas: Vec<ConfigReplica<D, T>> = replicas
            .into_iter()
            .zip(probed)
            .filter_map(|((dev, id, tag), p)| {
                if is_retired_disk(id) {
                    return None;
                }
                let repair = if p.host_read_errored
                    || p.doc()
                        .is_none_or(|d| d.seqno < adopted_seqno || !d.same_content(&adopted))
                {
                    ReplicaRepair::Commit
                } else {
                    ReplicaRepair::Clean
                };
                let ab = p
                    .best
                    .as_ref()
                    .map(|(d, slot)| AbSlot::new(CONFIG_LAYOUT, *slot, d.epoch));

                Some(ConfigReplica {
                    dev,
                    id,
                    tag,
                    ab,
                    repair,
                })
            })
            .collect();
        if mirror_replicas.is_empty() {
            return Err(ConfigStoreError::NoValidConfig);
        }

        Ok(Self {
            replicas: mirror_replicas,
            seqno: adopted_seqno,
            committed_hash: adopted.payload_hash,
            parent_hash: adopted.parent_hash,
            next_seqno,
            next_epoch: max_epoch,
            current: adopted.meta,
        })
    }

    /// Operator-authorized conflict resolution (`ferraid pool recover --accept-replica`):
    /// bypasses consensus and commits `accepted.meta` across all active
    /// `replicas` (disks first, then host) at
    /// `seqno = max(min_seqno, max_observed_seqno) + 1` with
    /// `parent_hash = accepted.payload_hash`, preserving each replica's prior
    /// live A/B slot (`1 - live_slot`) for crash safety.
    pub async fn force_adopt(
        replicas: Vec<(D, ReplicaId, T)>,
        accepted: &DecodedConfigPage,
        min_seqno: u64,
    ) -> Result<Self, ConfigStoreError> {
        if replicas.is_empty() {
            return Err(ConfigStoreError::NoValidConfig);
        }
        let encoded =
            EncodedConfigMeta::try_from_meta(&accepted.meta).map_err(ConfigStoreError::Invalid)?;
        let payload_hash = encoded.payload_hash();
        debug_assert_eq!(payload_hash, accepted.payload_hash);

        let expect_guid = accepted.meta.array_guid;
        let mut max_seqno = min_seqno.max(accepted.seqno);
        let mut max_epoch = accepted.epoch;
        let mut mirror_replicas: Vec<ConfigReplica<D, T>> = Vec::with_capacity(replicas.len());

        for (dev, id, tag) in replicas {
            if dev.len_bytes() < CONFIG_MIN_BYTES {
                return Err(ConfigStoreError::ReplicaTooSmall {
                    required: CONFIG_MIN_BYTES,
                    available: dev.len_bytes(),
                });
            }
            let slots = read_both_slots(&dev, Some(&expect_guid)).await?;
            let summary = summarize_slots(&slots);
            max_seqno = max_seqno.max(summary.max_seqno);
            max_epoch = max_epoch.max(summary.max_epoch);
            let ab = summary
                .best
                .map(|(d, slot)| AbSlot::new(CONFIG_LAYOUT, slot, d.epoch));
            mirror_replicas.push(ConfigReplica {
                dev,
                id,
                tag,
                ab,
                repair: ReplicaRepair::Commit,
            });
        }

        let new_seqno = max_seqno
            .checked_add(1)
            .ok_or(ConfigStoreError::CounterOverflow)?;
        let next_seqno = new_seqno
            .checked_add(1)
            .ok_or(ConfigStoreError::CounterOverflow)?;
        let needed_epochs: u64 = mirror_replicas
            .iter()
            .map(ConfigReplica::epochs_needed_for_repair)
            .sum();
        if max_epoch.checked_add(needed_epochs).is_none() {
            return Err(ConfigStoreError::CounterOverflow);
        }

        let mut mirror = Self {
            replicas: mirror_replicas,
            seqno: new_seqno,
            committed_hash: payload_hash,
            parent_hash: accepted.payload_hash,
            next_seqno,
            next_epoch: max_epoch,
            current: accepted.meta.clone(),
        };

        let spec = SlotWriteSpec {
            seqno: new_seqno,
            parent_hash: accepted.payload_hash,
            member_count: accepted.meta.members.len(),
            encoded: &encoded,
        };
        for idx in disk_then_host_indices(&mirror.replicas) {
            let (slots, n_slots) = match mirror.replicas[idx].ab {
                Some(ab) => ([ab.live_slot().other(), Slot::A], 1),
                None => ([Slot::A, Slot::B], 2),
            };
            for &slot in &slots[..n_slots] {
                let epoch = mirror.alloc_epoch()?;
                let (_written, res) =
                    write_replica_slot(idx, &mirror.replicas[idx], slot, epoch, &spec).await;
                if let Err((_, err)) = res {
                    // Preserve `ab` at last confirmed-durable slot on flush EIO.
                    return Err(err);
                }
                mirror.replicas[idx].ab = Some(AbSlot::new(CONFIG_LAYOUT, slot, epoch));
            }
            mirror.replicas[idx].repair = ReplicaRepair::Clean;
        }

        Ok(mirror)
    }

    /// Assembly-time agreement with tags: [`Self::read_agree_tagged`] +
    /// [`Self::roll_forward`].
    pub async fn assemble_tagged(
        replicas: Vec<(D, ReplicaId, T)>,
        expect_guid: Option<&PoolGuid>,
    ) -> Result<(Self, AssembleReport), ConfigStoreError> {
        let mut mirror = Self::read_agree_tagged(replicas, expect_guid).await?;
        let report = mirror.roll_forward().await?;
        Ok((mirror, report))
    }

    /// Filter the mirror's replica list in place by index, preserving each
    /// retained replica's tag, cached `AbPair`, and roll-forward flags.
    #[cfg(any(test, feature = "test-utils"))]
    pub fn retain_replicas(&mut self, mut keep: impl FnMut(usize) -> bool) {
        let mut idx = 0usize;
        self.replicas.retain(|_| {
            let k = keep(idx);
            idx += 1;
            k
        });
    }

    /// Filter the mirror's replica list in place by [`ReplicaId`], preserving
    /// each retained replica's tag, cached `AbPair`, and roll-forward flags.
    pub fn retain_replicas_by_id(&mut self, mut keep: impl FnMut(ReplicaId) -> bool) {
        self.retain_replicas_with_tag(|id, _| keep(id));
    }

    /// Filter the mirror's replica list in place by `(ReplicaId, &T)`,
    /// preserving each retained replica's tag, cached `AbPair`, and
    /// roll-forward flags.
    pub fn retain_replicas_with_tag(&mut self, mut keep: impl FnMut(ReplicaId, &T) -> bool) {
        self.replicas.retain(|r| keep(r.id, &r.tag));
    }

    /// Remove the first replica matching `drop_id` and return its tag if found,
    /// preserving every remaining replica's cached `AbPair` and repair flags.
    pub fn remove_replica_by_id(&mut self, drop_id: ReplicaId) -> Option<T> {
        let pos = self.replicas.iter().position(|r| r.id == drop_id)?;
        Some(self.replicas.remove(pos).tag)
    }

    fn try_with_replicas<D2: BlockDev, T2, E>(
        self,
        f: impl FnOnce(Vec<ConfigReplica<D, T>>) -> Result<Vec<ConfigReplica<D2, T2>>, E>,
    ) -> Result<ConfigMirror<D2, T2>, E> {
        let Self {
            replicas,
            seqno,
            committed_hash,
            parent_hash,
            next_seqno,
            next_epoch,
            current,
        } = self;
        Ok(ConfigMirror {
            replicas: f(replicas)?,
            seqno,
            committed_hash,
            parent_hash,
            next_seqno,
            next_epoch,
            current,
        })
    }

    /// Filter and transform per-replica tags `T -> T2`, preserving each
    /// retained replica's device handle, [`ReplicaId`], cached `AbPair`, and
    /// roll-forward flags.
    pub fn filter_map_tags<T2>(
        self,
        mut f: impl FnMut(ReplicaId, T) -> Option<T2>,
    ) -> ConfigMirror<D, T2> {
        let Ok(mapped) = self.try_with_replicas::<D, T2, std::convert::Infallible>(|reps| {
            let mut replicas = Vec::with_capacity(reps.len());
            for rep in reps {
                let id = rep.id;
                let dev = rep.dev;
                let ab = rep.ab;
                let repair = rep.repair;
                if let Some(tag) = f(id, rep.tag) {
                    replicas.push(ConfigReplica {
                        dev,
                        id,
                        tag,
                        ab,
                        repair,
                    });
                }
            }
            Ok(replicas)
        });
        mapped
    }

    /// Append a tagged replica to the mirror set without disturbing existing
    /// replicas' cached `AbPair` states. Its live slot is probed lazily on the
    /// next write.
    pub fn push_replica_tagged(&mut self, dev: D, id: ReplicaId, tag: T) {
        self.replicas.push(ConfigReplica::new(dev, id, tag));
    }

    /// Transform every replica's backing device handle and tag (e.g. upgrading
    /// cold `FileDev` handles to `UringDev` while stripping assembly-only
    /// coordinates) while preserving replica order, [`ReplicaId`], cached
    /// `AbPair` state, roll-forward flags, and [`ArrayMeta`] state.
    pub fn try_map_replicas<D2, T2, E, F>(self, mut f: F) -> Result<ConfigMirror<D2, T2>, E>
    where
        D2: BlockDev,
        F: FnMut(D, ReplicaId, T) -> Result<(D2, T2), E>,
    {
        self.try_with_replicas(|reps| {
            let mut replicas = Vec::with_capacity(reps.len());
            for rep in reps {
                let (dev, tag) = f(rep.dev, rep.id, rep.tag)?;
                replicas.push(ConfigReplica {
                    dev,
                    id: rep.id,
                    tag,
                    ab: rep.ab,
                    repair: rep.repair,
                });
            }
            Ok(replicas)
        })
    }

    /// Transform every replica's backing device handle while preserving tags,
    /// replica order, [`ReplicaId`], cached `AbPair` state, roll-forward flags,
    /// and [`ArrayMeta`] state.
    #[cfg(test)]
    pub fn try_map_devs<D2, E, F>(self, mut f: F) -> Result<ConfigMirror<D2, T>, E>
    where
        D2: BlockDev,
        F: FnMut(D) -> Result<D2, E>,
    {
        self.try_map_replicas(|dev, _id, tag| Ok((f(dev)?, tag)))
    }

    /// Replace the mirror's active tagged replica set (unknown slot caches are
    /// probed lazily before their next write).
    #[cfg(any(test, feature = "test-utils"))]
    pub(crate) fn set_replicas_tagged(&mut self, replicas: Vec<(D, ReplicaId, T)>) {
        self.replicas = replicas
            .into_iter()
            .map(|(dev, id, tag)| ConfigReplica::new(dev, id, tag))
            .collect();
    }

    /// Read-only view over all active replicas (`(&D, ReplicaId)`).
    pub fn replicas(&self) -> impl Iterator<Item = (&D, ReplicaId)> {
        self.replicas.iter().map(|r| (&r.dev, r.id))
    }

    /// Read-only view over all active replicas with their tags (`(&D, ReplicaId, &T)`).
    #[cfg(any(test, feature = "test-utils"))]
    pub fn replicas_with_tags(&self) -> impl Iterator<Item = (&D, ReplicaId, &T)> {
        self.replicas.iter().map(|r| (&r.dev, r.id, &r.tag))
    }

    /// Read-only view over per-replica tags in replica order.
    pub fn tags(&self) -> impl Iterator<Item = &T> {
        self.replicas.iter().map(|r| &r.tag)
    }

    /// Look up the tag for the first replica matching `id`.
    pub fn tag_for(&self, id: ReplicaId) -> Option<&T> {
        self.replicas.iter().find(|r| r.id == id).map(|r| &r.tag)
    }

    /// Number of active `Disk` replicas in this mirror set.
    #[cfg(any(test, feature = "test-utils"))]
    pub fn disk_count(&self) -> usize {
        self.replicas.iter().filter(|r| r.id.is_disk()).count()
    }

    /// Number of active `Host` replicas in this mirror set.
    pub fn host_count(&self) -> usize {
        self.replicas.iter().filter(|r| r.id.is_host()).count()
    }

    /// Total active replicas across member disks and host files.
    pub fn total_replicas(&self) -> usize {
        self.replicas.len()
    }

    /// Phase 2 of assembly: roll the agreed document forward onto every
    /// stale/uninitialized active replica (disks first, then host) and flush
    /// clean replicas.
    pub async fn roll_forward(&mut self) -> Result<AssembleReport, ConfigStoreError> {
        self.roll_forward_reporting_failed()
            .await
            .map_err(|(_, err)| err)
    }

    /// Like [`Self::roll_forward`], but on a replica I/O failure reports which
    /// replica (`FailedReplica { index, id }`) failed so callers can drop a
    /// degraded replica and retry across surviving peers.
    pub async fn roll_forward_reporting_failed(
        &mut self,
    ) -> Result<AssembleReport, (Option<FailedReplica>, ConfigStoreError)> {
        let needed_epochs: u64 = self
            .replicas
            .iter()
            .map(ConfigReplica::epochs_needed_for_repair)
            .sum();
        if self.next_epoch.checked_add(needed_epochs).is_none() {
            return Err((None, ConfigStoreError::CounterOverflow));
        }

        let adopted_seqno = self.seqno;
        let adopted_parent = self.parent_hash;
        let member_count = self.current.members.len();

        let encoded = if needed_epochs > 0 {
            let enc = EncodedConfigMeta::try_from_meta(&self.current)
                .map_err(|e| (None, ConfigStoreError::Invalid(e)))?;
            Some(enc)
        } else {
            None
        };

        let mut repropagated = Vec::new();
        for idx in disk_then_host_indices(&self.replicas) {
            let (slots, n_slots) = match self.replicas[idx].repair {
                ReplicaRepair::Clean => {
                    self.replicas[idx].dev.flush().await.map_err(|e| {
                        (
                            Some(FailedReplica {
                                index: idx,
                                id: self.replicas[idx].id,
                            }),
                            ConfigStoreError::Dev(e),
                        )
                    })?;
                    continue;
                }
                ReplicaRepair::Commit => match self.replicas[idx].ab {
                    Some(ab) => ([ab.live_slot().other(), Slot::A], 1),
                    None => ([Slot::A, Slot::B], 2),
                },
            };
            let enc = encoded
                .as_ref()
                .expect("payload encoded whenever repairs need epochs");
            let spec = SlotWriteSpec {
                seqno: adopted_seqno,
                parent_hash: adopted_parent,
                member_count,
                encoded: enc,
            };
            for &slot in &slots[..n_slots] {
                let epoch = self.alloc_epoch().map_err(|e| (None, e))?;
                let (_written, res) =
                    write_replica_slot(idx, &self.replicas[idx], slot, epoch, &spec).await;
                // Preserve `ab` at last confirmed-durable slot on flush EIO.
                res?;
                self.replicas[idx].ab = Some(AbSlot::new(CONFIG_LAYOUT, slot, epoch));
            }
            self.replicas[idx].repair = ReplicaRepair::Clean;
            repropagated.push(idx);
        }
        if let Some(enc) = encoded {
            self.committed_hash = enc.payload_hash();
        }
        repropagated.sort_unstable();

        Ok(AssembleReport {
            adopted_seqno,
            torn_adopted: !repropagated.is_empty(),
            repropagated,
        })
    }

    /// The current committed document.
    pub fn current(&self) -> ArrayMeta {
        self.current.clone()
    }

    /// The canonical XXH3-128 hash of the current committed document.
    pub fn committed_hash(&self) -> Hash128 {
        self.committed_hash
    }

    /// The current committed seqno.
    pub fn seqno(&self) -> u64 {
        self.seqno
    }

    /// Next monotonic seqno that will be allocated by [`Self::update`].
    pub fn next_seqno(&self) -> u64 {
        self.next_seqno
    }

    /// 1-phase monotonic A/B committed update: apply `edit` to a copy,
    /// validate, allocate a fresh monotonic `seqno`, write `1 - live_slot` +
    /// `flush()` across `Disk` replicas then `Host`, and commit in RAM.
    ///
    /// **Cancel safety:** Not cancel-safe once writes begin — dropping the
    /// returned future mid-write can leave on-disk replicas at `seqno` while
    /// in-memory state remains at the prior `seqno`. Drive to completion.
    pub async fn update<F: FnOnce(&mut ArrayMeta)>(
        &mut self,
        edit: F,
    ) -> Result<u64, ConfigStoreError> {
        self.update_reporting_failed(edit)
            .await
            .into_strict_result()
            .map(|(seqno, ())| seqno)
    }

    /// Like [`Self::update`], returning a typed [`ConfigUpdateOutcome`] that
    /// separates aborted attempts, durable commits (with any peer errors), and
    /// zero-flush in-doubt writes so callers never probe `seqno` after an error.
    pub async fn update_reporting_failed<F: FnOnce(&mut ArrayMeta)>(
        &mut self,
        edit: F,
    ) -> ConfigUpdateOutcome<()> {
        self.try_update_reporting_failed(|meta| {
            edit(meta);
            Ok(())
        })
        .await
    }

    /// Fallible 1-phase monotonic A/B committed update: applies `edit` to a
    /// copy of the latest committed [`ArrayMeta`], aborts cleanly with
    /// [`ConfigStoreError::Invalid`] before any seqno allocation or disk I/O
    /// if `edit` returns `Err`, otherwise commits and returns `(seqno, out)`.
    ///
    /// **Cancel safety:** Not cancel-safe once writes begin (see [`Self::update`]).
    pub async fn try_update<R, F>(&mut self, edit: F) -> Result<(u64, R), ConfigStoreError>
    where
        F: FnOnce(&mut ArrayMeta) -> Result<R, MetaError>,
    {
        self.try_update_reporting_failed(edit)
            .await
            .into_strict_result()
    }

    /// Like [`Self::try_update`], returning a typed [`ConfigUpdateOutcome`].
    /// An `Err(e)` from `edit` returns `ConfigUpdateOutcome::Aborted` with
    /// `(None, ConfigStoreError::Invalid(e))` and zero I/O or counter mutation.
    pub async fn try_update_reporting_failed<R, F>(&mut self, edit: F) -> ConfigUpdateOutcome<R>
    where
        F: FnOnce(&mut ArrayMeta) -> Result<R, MetaError>,
    {
        if self.replicas.is_empty() {
            return ConfigUpdateOutcome::Aborted {
                failed: vec![(None, ConfigStoreError::NoValidConfig)],
            };
        }

        let parent_hash = self.committed_hash;
        let mut next = self.current.clone();
        let out = match edit(&mut next) {
            Ok(v) => v,
            Err(e) => {
                return ConfigUpdateOutcome::Aborted {
                    failed: vec![(None, ConfigStoreError::Invalid(e))],
                };
            }
        };

        let encoded = match EncodedConfigMeta::try_from_meta(&next) {
            Ok(p) => p,
            Err(e) => {
                return ConfigUpdateOutcome::Aborted {
                    failed: vec![(None, ConfigStoreError::Invalid(e))],
                };
            }
        };
        let payload_hash = encoded.payload_hash();

        let epochs_needed = self.replicas.len() as u64;
        if self.next_epoch.checked_add(epochs_needed).is_none() {
            return ConfigUpdateOutcome::Aborted {
                failed: vec![(None, ConfigStoreError::CounterOverflow)],
            };
        }

        #[cfg(not(feature = "canary-config-reuse-seqno"))]
        let (seqno, next_after) = {
            let s = self.next_seqno;
            let Some(na) = s.checked_add(1) else {
                return ConfigUpdateOutcome::Aborted {
                    failed: vec![(None, ConfigStoreError::CounterOverflow)],
                };
            };
            (s, na)
        };
        #[cfg(feature = "canary-config-reuse-seqno")]
        let seqno = match self.seqno.checked_add(1).filter(|&s| s < u64::MAX) {
            Some(s) => s,
            None => {
                return ConfigUpdateOutcome::Aborted {
                    failed: vec![(None, ConfigStoreError::CounterOverflow)],
                };
            }
        };

        // Resolve target slots (`live_slot.other()`), pre-checking container
        // capacity and lazily probing any replica whose cached `AbSlot` is `None`.
        let mut target_slots: Vec<Option<Slot>> = vec![None; self.replicas.len()];
        let mut probe_failed: Vec<(Option<FailedReplica>, ConfigStoreError)> = Vec::new();
        let mut max_probed_epoch = 0u64;
        let mut probe_ok_count = 0usize;
        for (i, rep) in self.replicas.iter_mut().enumerate() {
            if rep.dev.len_bytes() < CONFIG_MIN_BYTES {
                probe_failed.push((
                    Some(FailedReplica {
                        index: i,
                        id: rep.id,
                    }),
                    ConfigStoreError::ReplicaTooSmall {
                        required: CONFIG_MIN_BYTES,
                        available: rep.dev.len_bytes(),
                    },
                ));
                continue;
            }
            let target_slot = match rep.ab {
                Some(ab) => {
                    max_probed_epoch = max_probed_epoch.max(ab.epoch());
                    ab.live_slot().other()
                }
                None => {
                    let slots = match read_both_slots(&rep.dev, Some(&next.array_guid)).await {
                        Ok(s) => s,
                        Err(e) => {
                            probe_failed.push((
                                Some(FailedReplica {
                                    index: i,
                                    id: rep.id,
                                }),
                                e,
                            ));
                            continue;
                        }
                    };
                    let summary = summarize_slots(&slots);
                    max_probed_epoch = max_probed_epoch.max(summary.max_epoch);
                    if let Some((doc, slot)) = summary.best {
                        rep.ab = Some(AbSlot::new(CONFIG_LAYOUT, slot, doc.epoch));
                        slot.other()
                    } else if seqno.is_multiple_of(2) {
                        Slot::A
                    } else {
                        Slot::B
                    }
                }
            };
            target_slots[i] = Some(target_slot);
            probe_ok_count += 1;
        }

        if probe_ok_count == 0 {
            return ConfigUpdateOutcome::Aborted {
                failed: probe_failed,
            };
        }

        let base_epoch = self.next_epoch.max(max_probed_epoch);
        if base_epoch.checked_add(probe_ok_count as u64).is_none() {
            return ConfigUpdateOutcome::Aborted {
                failed: vec![(None, ConfigStoreError::CounterOverflow)],
            };
        }
        self.next_epoch = base_epoch;

        // Advance `next_seqno` only once at least one replica probed cleanly
        // and overflow checks pass, right before writes begin.
        #[cfg(not(feature = "canary-config-reuse-seqno"))]
        {
            self.next_seqno = next_after;
        }

        let spec = SlotWriteSpec {
            seqno,
            parent_hash,
            member_count: next.members.len(),
            encoded: &encoded,
        };

        let write_order = disk_then_host_indices(&self.replicas);

        // ---- Single-phase Commit — Disks first, then Host ----
        let mut any_written = false;
        let mut durable_replicas = 0usize;
        let mut failed = probe_failed;

        for &i in &write_order {
            let Some(target_slot) = target_slots[i] else {
                continue;
            };
            let epoch = match self.alloc_epoch() {
                Ok(e) => e,
                Err(e) => {
                    failed.push((None, e));
                    break;
                }
            };
            let (written, res) =
                write_replica_slot(i, &self.replicas[i], target_slot, epoch, &spec).await;

            any_written |= written;
            match res {
                Ok(()) => {
                    durable_replicas += 1;
                    self.replicas[i].ab = Some(AbSlot::new(CONFIG_LAYOUT, target_slot, epoch));
                }
                Err(err) => {
                    // Preserve `self.replicas[i].ab` at its last confirmed-durable
                    // slot on flush EIO so subsequent writes overwrite the volatile
                    // `target_slot` rather than clobbering the only durable slot.
                    failed.push(err);
                }
            }
        }

        if durable_replicas > 0 {
            self.seqno = seqno;
            self.committed_hash = payload_hash;
            self.parent_hash = parent_hash;
            self.current = next;
            ConfigUpdateOutcome::Committed {
                seqno,
                value: out,
                durable_replicas,
                failed,
            }
        } else if any_written {
            ConfigUpdateOutcome::InDoubt { seqno, failed }
        } else {
            ConfigUpdateOutcome::Aborted { failed }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::blockdev::{AlignedBuf, UnfilledBuf};
    use crate::format::sealed::{PageRole, SealedFrame};
    use crate::meta::{
        ARRAY_META_FORMAT_VERSION, ConfigPlacement, DEFAULT_IO_ALIGN, MemberMeta, MemberRoleSpec,
        MetaPartUuid, PayloadPartUuid, PoolName,
    };
    use crate::parity::{DataSlot, ParityKind};
    use crate::test_support::{MemDev, block_on};

    fn pool_guid(seed: u8) -> PoolGuid {
        PoolGuid::from_bytes([seed; 16]).unwrap()
    }

    fn part_uuid(seed: u8) -> PayloadPartUuid {
        PayloadPartUuid::from_bytes([seed; 16]).unwrap()
    }

    fn meta_part_uuid(seed: u8) -> MetaPartUuid {
        MetaPartUuid::from_bytes([seed; 16]).unwrap()
    }

    fn meta_id(seed: u8) -> ReplicaId {
        ReplicaId::Disk(meta_part_uuid(seed.wrapping_add(0x80)))
    }

    fn pool_name(s: &str) -> PoolName {
        PoolName::parse(s).unwrap()
    }

    fn data_member(seed: u8, slot: u8) -> MemberMeta {
        MemberMeta::new_data(
            part_uuid(seed),
            DataSlot::new(slot).unwrap(),
            MemberState::Ok,
            1 << 20,
            Some(meta_part_uuid(seed.wrapping_add(0x80))),
        )
    }

    fn parity_member(seed: u8, kind: ParityKind) -> MemberMeta {
        MemberMeta::new_parity(
            part_uuid(seed),
            kind,
            MemberState::Ok,
            1 << 20,
            0,
            Some(meta_part_uuid(seed.wrapping_add(0x80))),
            None,
        )
    }

    fn meta() -> ArrayMeta {
        ArrayMeta {
            format_version: ARRAY_META_FORMAT_VERSION,
            config_placement: ConfigPlacement::OnDisk,
            array_guid: pool_guid(0xAA),
            array_name: pool_name("tank"),
            region_size: 16384,
            io_align: DEFAULT_IO_ALIGN,
            members: vec![
                data_member(1, 0),
                data_member(2, 1),
                parity_member(3, ParityKind::P),
            ],
        }
    }

    fn cfg_dev() -> MemDev {
        MemDev::new(CONFIG_MIN_BYTES as usize)
    }

    #[test]
    fn format_update_and_ab_slot_alternation() {
        block_on(async {
            let m = meta();
            let d0 = cfg_dev();
            let d1 = cfg_dev();
            let h0 = cfg_dev();

            let mut mirror = ConfigMirror::format(
                vec![
                    (d0.clone(), meta_id(1)),
                    (d1.clone(), meta_id(2)),
                    (h0.clone(), ReplicaId::Host(0)),
                ],
                m.clone(),
            )
            .await
            .unwrap();
            assert_eq!(mirror.seqno(), 1);
            assert_eq!(mirror.disk_count(), 2);
            assert_eq!(mirror.host_count(), 1);
            assert_eq!(mirror.total_replicas(), 3);

            // Both slot 0 (epoch 1) and slot 1 (epoch 2) were initialized at format.
            for dev in [&d0, &d1, &h0] {
                let [s0, s1] = read_both_slots(dev, Some(&m.array_guid)).await.unwrap();
                assert_eq!(s0.as_ref().unwrap().seqno, 1);
                assert_eq!(s0.as_ref().unwrap().epoch, 1);
                assert_eq!(s1.as_ref().unwrap().seqno, 1);
                assert_eq!(s1.as_ref().unwrap().epoch, 2);
            }

            // Update 2 -> lands in slot 0 (1 - live_slot=1); slot 1 retains seqno 1!
            assert_eq!(
                mirror
                    .update(|doc| doc.array_name = pool_name("tank-v2"))
                    .await
                    .unwrap(),
                2
            );
            // Update 3 -> lands in slot 1; slot 0 retains seqno 2!
            assert_eq!(
                mirror
                    .update(|doc| doc.array_name = pool_name("tank-v3"))
                    .await
                    .unwrap(),
                3
            );

            for dev in [&d0, &d1, &h0] {
                let [s0, s1] = read_both_slots(dev, Some(&m.array_guid)).await.unwrap();
                assert_eq!(s0.unwrap().seqno, 2);
                assert_eq!(s1.unwrap().seqno, 3);
            }
        });
    }

    #[test]
    fn counter_overflow_rejected_cleanly() {
        block_on(async {
            let m = meta();
            let h1 = canonical_meta_hash(&m).unwrap();

            // 1. seqno == u64::MAX rejected at read_agree.
            let dev = cfg_dev();
            write_slot(&dev, 1, u64::MAX, 1, Hash128::ZERO, &m)
                .await
                .unwrap();
            let err = ConfigMirror::read_agree(vec![(dev, meta_id(1))], Some(&m.array_guid))
                .await
                .err()
                .unwrap();
            assert!(matches!(err, ConfigStoreError::CounterOverflow));

            // 2. epoch == u64::MAX rejected at read_agree.
            let dev = cfg_dev();
            write_slot(&dev, 1, 1, u64::MAX, Hash128::ZERO, &m)
                .await
                .unwrap();
            let err = ConfigMirror::read_agree(vec![(dev, meta_id(1))], Some(&m.array_guid))
                .await
                .err()
                .unwrap();
            assert!(matches!(err, ConfigStoreError::CounterOverflow));

            // 3. seqno == u64::MAX - 1 opens cleanly, update() hits CounterOverflow.
            let dev = cfg_dev();
            write_slot(&dev, 1, u64::MAX - 1, 1, Hash128::ZERO, &m)
                .await
                .unwrap();
            let mut mirror = ConfigMirror::read_agree(vec![(dev, meta_id(1))], Some(&m.array_guid))
                .await
                .unwrap();
            let err = mirror
                .update(|doc| doc.array_name = pool_name("tank2"))
                .await
                .unwrap_err();
            assert!(matches!(err, ConfigStoreError::CounterOverflow));

            // 4. epoch == u64::MAX - 1: roll_forward onto 2 stale disks hits CounterOverflow.
            let d0 = cfg_dev();
            let d1 = cfg_dev();
            let d2 = cfg_dev();
            write_slot(&d0, 0, 2, u64::MAX - 1, h1, &m).await.unwrap();
            write_slot(&d1, 1, 1, 1, Hash128::ZERO, &m).await.unwrap();
            write_slot(&d2, 1, 1, 1, Hash128::ZERO, &m).await.unwrap();
            let mut mirror = ConfigMirror::read_agree(
                vec![(d0, meta_id(1)), (d1, meta_id(2)), (d2, meta_id(3))],
                Some(&m.array_guid),
            )
            .await
            .unwrap();
            let err = mirror.roll_forward().await.unwrap_err();
            assert!(matches!(err, ConfigStoreError::CounterOverflow));

            // 5. epoch == u64::MAX - 1 on 2-replica mirror (1-phase needs 2 epochs).
            let d0 = cfg_dev();
            let d1 = cfg_dev();
            write_slot(&d0, 0, 2, u64::MAX - 1, h1, &m).await.unwrap();
            write_slot(&d1, 0, 2, u64::MAX - 1, h1, &m).await.unwrap();
            let mut mirror = ConfigMirror::read_agree(
                vec![(d0, meta_id(1)), (d1, meta_id(2))],
                Some(&m.array_guid),
            )
            .await
            .unwrap();
            let err = mirror
                .update(|doc| doc.array_name = pool_name("tank3"))
                .await
                .unwrap_err();
            assert!(matches!(err, ConfigStoreError::CounterOverflow));
        });
    }

    #[test]
    fn push_and_retain_replicas_preserve_ab_cache() {
        block_on(async {
            let m = meta();
            let d0 = cfg_dev();
            let d1 = cfg_dev();
            let d2 = cfg_dev();

            // Seed d2 with slot 1 at seqno 1 -> lazy probe picks slot 1 -> targets slot 0.
            write_slot(&d2, 1, 1, 1, Hash128::ZERO, &m).await.unwrap();

            let mut mirror = ConfigMirror::format(
                vec![(d0.clone(), meta_id(1)), (d1.clone(), meta_id(2))],
                m.clone(),
            )
            .await
            .unwrap();

            assert_eq!(
                mirror
                    .update(|doc| doc.array_name = pool_name("tank-v2"))
                    .await
                    .unwrap(),
                2
            );

            // Drop d0, keep d1, push d2 -> d1 keeps live_slot=0 (seqno 2); d2 probes lazily.
            mirror.retain_replicas(|i| i == 1);
            assert_eq!(mirror.disk_count(), 1);
            mirror.push_replica(d2.clone(), meta_id(3));
            assert_eq!(mirror.disk_count(), 2);
            assert_eq!(mirror.replicas[0].ab.unwrap().live_slot(), Slot::A);
            assert!(mirror.replicas[1].ab.is_none());

            assert_eq!(
                mirror
                    .update(|doc| doc.array_name = pool_name("tank-v3"))
                    .await
                    .unwrap(),
                3
            );
            let [d1_s0, d1_s1] = read_both_slots(&d1, Some(&m.array_guid)).await.unwrap();
            assert_eq!(d1_s0.unwrap().seqno, 2);
            assert_eq!(d1_s1.unwrap().seqno, 3);

            let [d2_s0, d2_s1] = read_both_slots(&d2, Some(&m.array_guid)).await.unwrap();
            assert_eq!(d2_s1.unwrap().seqno, 1);
            assert_eq!(d2_s0.unwrap().seqno, 3);
        });
    }

    #[test]
    fn uniform_single_parent_hash_rule_auto_rolls_forward_and_refuses_conflicts() {
        block_on(async {
            let m1 = meta();
            let h1 = canonical_meta_hash(&m1).unwrap();

            let mut m2a = m1.clone();
            m2a.array_name = pool_name("tank-2a");
            let h2a = canonical_meta_hash(&m2a).unwrap();

            let mut m2b = m1.clone();
            m2b.array_name = pool_name("tank-2b");
            let h2b = canonical_meta_hash(&m2b).unwrap();

            let mut m3a = m2a.clone();
            m3a.array_name = pool_name("tank-3a");

            // 1. Valid 1-step lag with matching parent_hash (disk OR host) auto rolls forward!
            for host_lags in [false, true] {
                let d0 = cfg_dev();
                let h0 = cfg_dev();
                if host_lags {
                    write_slot(&d0, 0, 2, 2, h1, &m2a).await.unwrap();
                    write_slot(&h0, 0, 1, 1, Hash128::ZERO, &m1).await.unwrap();
                } else {
                    write_slot(&d0, 0, 1, 1, Hash128::ZERO, &m1).await.unwrap();
                    write_slot(&h0, 0, 2, 2, h1, &m2a).await.unwrap();
                }
                let (reopened, rep) = ConfigMirror::assemble(
                    vec![(d0.clone(), meta_id(1)), (h0.clone(), ReplicaId::Host(0))],
                    Some(&m1.array_guid),
                )
                .await
                .unwrap();
                assert_eq!(rep.adopted_seqno, 2);
                assert!(rep.torn_adopted);
                assert_eq!(rep.repropagated, vec![usize::from(host_lags)]);
                assert_eq!(reopened.current().array_name, "tank-2a");
            }

            // 2. Uniform same-seqno divergence between Disk and Host -> Diverged with summaries!
            let d0 = cfg_dev();
            let h0 = cfg_dev();
            write_slot(&d0, 0, 2, 2, h1, &m2a).await.unwrap();
            write_slot(&h0, 0, 2, 2, h1, &m2b).await.unwrap();
            let err = ConfigMirror::read_agree(
                vec![(d0, meta_id(1)), (h0, ReplicaId::Host(0))],
                Some(&m1.array_guid),
            )
            .await
            .err()
            .unwrap();
            match err {
                ConfigStoreError::Diverged { seqno: 2, replicas } => {
                    assert_eq!(replicas.len(), 2);
                    assert_eq!(replicas[0].id, meta_id(1));
                    assert_eq!(replicas[0].payload_hash, h2a);
                    assert_eq!(replicas[1].id, ReplicaId::Host(0));
                    assert_eq!(replicas[1].payload_hash, h2b);
                }
                other => panic!("expected Diverged(2), got {other:?}"),
            }

            // 3. Adjacent seqno (2 vs 3) with mismatched parent_hash (disk OR host) -> LineageDiverged!
            let d0 = cfg_dev();
            let h0 = cfg_dev();
            write_slot(&d0, 0, 3, 3, h2a, &m3a).await.unwrap();
            write_slot(&h0, 0, 2, 2, h1, &m2b).await.unwrap();
            let err = ConfigMirror::read_agree(
                vec![(d0, meta_id(1)), (h0, ReplicaId::Host(0))],
                Some(&m1.array_guid),
            )
            .await
            .err()
            .unwrap();
            assert!(
                matches!(
                    err,
                    ConfigStoreError::LineageDiverged {
                        older_seq: 2,
                        newer_seq: 3,
                        ref replicas,
                    } if replicas.len() == 2
                ),
                "expected LineageDiverged(2, 3), got {err:?}"
            );

            // 4. Active replica lagging by >= 2 seqnos (1 vs 3) -> LineageDiverged (disk AND host)!
            for host_lags in [false, true] {
                let d0 = cfg_dev();
                let h0 = cfg_dev();
                if host_lags {
                    write_slot(&d0, 0, 3, 3, h2a, &m3a).await.unwrap();
                    write_slot(&h0, 0, 1, 1, Hash128::ZERO, &m1).await.unwrap();
                } else {
                    write_slot(&d0, 0, 1, 1, Hash128::ZERO, &m1).await.unwrap();
                    write_slot(&h0, 0, 3, 3, h2a, &m3a).await.unwrap();
                }
                let err = ConfigMirror::read_agree(
                    vec![(d0, meta_id(1)), (h0, ReplicaId::Host(0))],
                    Some(&m1.array_guid),
                )
                .await
                .err()
                .unwrap();
                assert!(
                    matches!(
                        err,
                        ConfigStoreError::LineageDiverged {
                            older_seq: 1,
                            newer_seq: 3,
                            ref replicas,
                        } if replicas.len() == 2
                    ),
                    "lag >= 2 must refuse with LineageDiverged, got {err:?}"
                );
            }
        });
    }

    #[test]
    fn retired_failed_and_absent_disk_replicas_are_ignored_in_read_agree() {
        block_on(async {
            let m1 = meta();
            let h1 = canonical_meta_hash(&m1).unwrap();

            let mut m2 = m1.clone();
            m2.members[1].state = MemberState::Failed;
            let h2 = canonical_meta_hash(&m2).unwrap();

            let mut m3 = m2.clone();
            m3.array_name = pool_name("tank-v3");

            // d0 and host at seqno 3; d1 (Failed in m3) still at seqno 1 (lag = 2);
            // d_ejected (not in m3 at all) at seqno 1 with a blank spare d_spare.
            let d0 = cfg_dev();
            let d1_failed = cfg_dev();
            let d_ejected = cfg_dev();
            let d_spare = cfg_dev();
            let h0 = cfg_dev();

            write_slot(&d0, 0, 3, 3, h2, &m3).await.unwrap();
            write_slot(&h0, 0, 3, 3, h2, &m3).await.unwrap();
            write_slot(&d1_failed, 0, 1, 1, Hash128::ZERO, &m1)
                .await
                .unwrap();
            write_slot(&d_ejected, 0, 1, 1, h1, &m1).await.unwrap();

            let (mut mirror, report) = ConfigMirror::assemble(
                vec![
                    (d0.clone(), meta_id(1)),
                    (d1_failed.clone(), meta_id(2)),
                    (d_ejected.clone(), meta_id(99)),
                    (d_spare.clone(), meta_id(100)),
                    (h0.clone(), ReplicaId::Host(0)),
                ],
                Some(&m1.array_guid),
            )
            .await
            .unwrap();
            assert_eq!(report.adopted_seqno, 3);
            assert!(!report.torn_adopted);
            assert!(report.repropagated.is_empty());
            assert_eq!(mirror.current().array_name, "tank-v3");
            // Retired/failed/spare disk replicas are excluded from the assembled mirror.
            assert_eq!(mirror.total_replicas(), 2);
            assert_eq!(mirror.disk_count(), 1);
            assert_eq!(mirror.host_count(), 1);

            // Post-assemble update must commit on active replicas (d0, h0) and
            // leave retired/failed/spare disks completely untouched.
            let seq4 = mirror
                .update(|m| m.array_name = pool_name("tank-v4"))
                .await
                .unwrap();
            assert_eq!(seq4, 4);
            assert_eq!(
                read_best(&d0, Some(&m1.array_guid))
                    .await
                    .unwrap()
                    .unwrap()
                    .seqno,
                4
            );
            assert_eq!(
                read_best(&h0, Some(&m1.array_guid))
                    .await
                    .unwrap()
                    .unwrap()
                    .seqno,
                4
            );
            assert_eq!(
                read_best(&d1_failed, Some(&m1.array_guid))
                    .await
                    .unwrap()
                    .unwrap()
                    .seqno,
                1
            );
            assert_eq!(
                read_best(&d_ejected, Some(&m1.array_guid))
                    .await
                    .unwrap()
                    .unwrap()
                    .seqno,
                1
            );
            assert!(
                read_best(&d_spare, Some(&m1.array_guid))
                    .await
                    .unwrap()
                    .is_none()
            );
        });
    }

    #[test]
    fn host_read_eio_tolerated_with_disk_and_fatal_when_sole_host() {
        block_on(async {
            let eio = DevError::Io {
                errno: 5,
                transient: false,
            };

            // OnDisk pool: Host(0) read EIO is tolerated and repaired on roll_forward.
            let m = meta();
            let d0 = cfg_dev();
            let h0 = cfg_dev();
            ConfigMirror::format(
                vec![(d0.clone(), meta_id(1)), (h0.clone(), ReplicaId::Host(0))],
                m.clone(),
            )
            .await
            .unwrap();

            h0.fail_read.set(Some(eio));
            let mut mirror = ConfigMirror::read_agree(
                vec![(d0.clone(), meta_id(1)), (h0.clone(), ReplicaId::Host(0))],
                Some(&m.array_guid),
            )
            .await
            .unwrap();
            h0.fail_read.set(None);
            let report = mirror.roll_forward().await.unwrap();
            assert_eq!(report.repropagated, vec![1]);
            assert!(report.torn_adopted);

            // Host-only pool (sole host replica): read EIO is fatal.
            let mut host_meta = m.clone();
            host_meta.config_placement = ConfigPlacement::Host;
            for mem in &mut host_meta.members {
                mem.meta_part_uuid = None;
            }
            let sole = cfg_dev();
            ConfigMirror::format(vec![(sole.clone(), ReplicaId::Host(0))], host_meta.clone())
                .await
                .unwrap();
            sole.fail_read.set(Some(eio));
            let err = ConfigMirror::read_agree(
                vec![(sole.clone(), ReplicaId::Host(0))],
                Some(&host_meta.array_guid),
            )
            .await
            .err()
            .unwrap();
            assert!(matches!(err, ConfigStoreError::Dev(e) if e == eio));
        });
    }

    #[test]
    fn force_adopt_resolves_divergence_and_preserves_prior_live_slot() {
        block_on(async {
            let m1 = meta();
            let h1 = canonical_meta_hash(&m1).unwrap();

            let mut m2a = m1.clone();
            m2a.array_name = pool_name("branch-a");
            let mut m2b = m1.clone();
            m2b.array_name = pool_name("branch-b");

            let d0 = cfg_dev();
            let d1 = cfg_dev();
            let h0 = cfg_dev();
            // d0 at seqno 2 (branch-a) in slot 0; d1 at seqno 2 (branch-b) in slot 1;
            // h0 blank/corrupt.
            write_slot(&d0, 0, 2, 10, h1, &m2a).await.unwrap();
            write_slot(&d1, 1, 2, 11, h1, &m2b).await.unwrap();

            // Normal read_agree refuses with Diverged(2).
            let err = ConfigMirror::read_agree(
                vec![
                    (d0.clone(), meta_id(1)),
                    (d1.clone(), meta_id(2)),
                    (h0.clone(), ReplicaId::Host(0)),
                ],
                Some(&m1.array_guid),
            )
            .await
            .err()
            .unwrap();
            assert!(matches!(err, ConfigStoreError::Diverged { seqno: 2, .. }));

            // Operator accepts d0 (branch-a) with min_seqno=5 -> commits at seqno 6!
            let accepted = read_best(&d0, Some(&m1.array_guid)).await.unwrap().unwrap();
            let adopted = ConfigMirror::force_adopt(
                vec![
                    (d0.clone(), meta_id(1), "d0"),
                    (d1.clone(), meta_id(2), "d1"),
                    (h0.clone(), ReplicaId::Host(0), "h0"),
                ],
                &accepted,
                5,
            )
            .await
            .unwrap();
            assert_eq!(adopted.seqno(), 6);
            assert_eq!(adopted.next_seqno(), 7);
            assert_eq!(adopted.current().array_name, "branch-a");

            // Prior live slots were preserved (d0 slot 0 kept, slot 1 got seqno 6;
            // d1 slot 1 kept, slot 0 got seqno 6; blank h0 got both slots at seqno 6).
            let [d0_s0, d0_s1] = read_both_slots(&d0, Some(&m1.array_guid)).await.unwrap();
            assert_eq!(d0_s0.unwrap().seqno, 2);
            assert_eq!(d0_s1.as_ref().unwrap().seqno, 6);
            assert_eq!(d0_s1.as_ref().unwrap().parent_hash, accepted.payload_hash);

            let [d1_s0, d1_s1] = read_both_slots(&d1, Some(&m1.array_guid)).await.unwrap();
            assert_eq!(d1_s0.as_ref().unwrap().seqno, 6);
            assert_eq!(d1_s1.unwrap().seqno, 2);

            let [h0_s0, h0_s1] = read_both_slots(&h0, Some(&m1.array_guid)).await.unwrap();
            assert_eq!(h0_s0.unwrap().seqno, 6);
            assert_eq!(h0_s1.unwrap().seqno, 6);

            // Reopening cleanly agrees at seqno 6 with zero repropagations!
            let (reopened, rep) = ConfigMirror::assemble(
                vec![(d0, meta_id(1)), (d1, meta_id(2)), (h0, ReplicaId::Host(0))],
                Some(&m1.array_guid),
            )
            .await
            .unwrap();
            assert_eq!(reopened.seqno(), 6);
            assert!(!rep.torn_adopted);
            assert!(rep.repropagated.is_empty());
        });
    }

    #[test]
    fn try_update_propagates_edit_error_with_zero_io_and_returns_value_on_ok() {
        block_on(async {
            let mut m = meta();
            m.members[2].role_spec = MemberRoleSpec::Parity {
                kind: ParityKind::P,
                parity_epoch: u64::MAX,
                intent_part_uuid: None,
            };
            let d0 = cfg_dev();
            let h0 = cfg_dev();
            let mut mirror = ConfigMirror::format(
                vec![(d0.clone(), meta_id(1)), (h0.clone(), ReplicaId::Host(0))],
                m.clone(),
            )
            .await
            .unwrap();
            let flushes_before = d0.flushes.get() + h0.flushes.get();

            // Failing closure aborts before any seqno allocation or I/O.
            let err = mirror
                .try_update(|doc| doc.bump_all_parity_epochs())
                .await
                .unwrap_err();
            assert!(matches!(
                err,
                ConfigStoreError::Invalid(MetaError::ParityEpochOverflow(u)) if u == part_uuid(3)
            ));
            assert_eq!(mirror.seqno(), 1);
            assert_eq!(mirror.next_seqno(), 2);
            assert_eq!(d0.flushes.get() + h0.flushes.get(), flushes_before);

            // Reset epoch and run a succeeding fallible edit returning a value.
            mirror
                .update(|doc| {
                    doc.members[2].role_spec = MemberRoleSpec::Parity {
                        kind: ParityKind::P,
                        parity_epoch: 10,
                        intent_part_uuid: None,
                    };
                })
                .await
                .unwrap();
            let (seqno, bumped) = mirror
                .try_update(|doc| doc.bump_all_parity_epochs())
                .await
                .unwrap();
            assert_eq!(seqno, 3);
            assert_eq!(bumped, 1);
            assert_eq!(mirror.current().members[2].parity_epoch(), 11);
        });
    }

    #[test]
    fn higher_seqno_validly_sealed_semantically_invalid_slot_falls_back_to_older_slot() {
        block_on(async {
            let m = meta();
            let h1 = canonical_meta_hash(&m).unwrap();
            let mut m2 = m.clone();
            m2.array_name = pool_name("hostile-v2");
            let valid_v2 = DecodedConfigPage::encode_slot(&m2, 9, 99, h1).unwrap();
            let plen = SealedFrame::inspect_header::<CborError>(
                valid_v2.as_slice(),
                PageRole::Config,
                CONFIG_SLOT_BYTES as usize,
            )
            .unwrap();
            let base_cbor: ciborium::Value =
                ciborium::from_reader(&valid_v2.as_slice()[32..32 + plen]).unwrap();

            let mut hostile_frames: Vec<(&str, crate::blockdev::AlignedBuf)> = Vec::new();
            // Case 1: invalid io_align = 3000 inside valid CBOR frame.
            let mut bad_align = base_cbor.clone();
            if let ciborium::Value::Map(ref mut top) = bad_align {
                for (k, v) in top.iter_mut() {
                    if *k == ciborium::Value::Text("meta".into())
                        && let ciborium::Value::Map(meta_map) = v
                    {
                        for (mk, mv) in meta_map.iter_mut() {
                            if *mk == ciborium::Value::Text("io_align".into()) {
                                *mv = ciborium::Value::Integer(3000.into());
                            }
                        }
                    }
                }
            }
            let mut raw = Vec::new();
            ciborium::into_writer(&bad_align, &mut raw).unwrap();
            hostile_frames.push((
                "non-power-of-two io_align=3000",
                SealedFrame::seal_payload_to_aligned::<CborError>(
                    PageRole::Config,
                    &raw,
                    CONFIG_SLOT_BYTES as usize,
                )
                .unwrap(),
            ));
            // Case 2: unknown top-level field (deny_unknown_fields).
            let mut extra = base_cbor;
            if let ciborium::Value::Map(ref mut top) = extra {
                top.push((
                    ciborium::Value::Text("bogus".into()),
                    ciborium::Value::Integer(1.into()),
                ));
            }
            let mut raw2 = Vec::new();
            ciborium::into_writer(&extra, &mut raw2).unwrap();
            hostile_frames.push((
                "unknown top-level field",
                SealedFrame::seal_payload_to_aligned::<CborError>(
                    PageRole::Config,
                    &raw2,
                    CONFIG_SLOT_BYTES as usize,
                )
                .unwrap(),
            ));
            // Case 3: seqno == 0 validly sealed.
            hostile_frames.push((
                "zero seqno",
                DecodedConfigPage::encode_slot(&m2, 0, 99, h1).unwrap(),
            ));

            for (label, bad_buf) in hostile_frames {
                for (good_slot, bad_slot) in [(0u8, 1u8), (1u8, 0u8)] {
                    let dev = cfg_dev();
                    write_slot(&dev, good_slot, 1, 1, Hash128::ZERO, &m)
                        .await
                        .unwrap();
                    let bad_off = (bad_slot as usize) * CONFIG_SLOT_BYTES as usize;
                    dev.data.borrow_mut()[bad_off..bad_off + bad_buf.len()]
                        .copy_from_slice(bad_buf.as_slice());

                    let (best, slot) = read_best_with_slot(&dev, Some(&m.array_guid))
                        .await
                        .unwrap()
                        .unwrap_or_else(|| panic!("{label}: must fall back to intact slot"));
                    assert_eq!(slot, good_slot, "{label}: picked wrong slot");
                    assert_eq!(best.seqno, 1, "{label}: must keep older seqno");
                    assert_eq!(best.meta, m, "{label}: must keep intact ArrayMeta");

                    let agreed = ConfigMirror::read_agree(
                        vec![(dev.clone(), meta_id(1))],
                        Some(&m.array_guid),
                    )
                    .await
                    .unwrap_or_else(|e| panic!("{label}: read_agree failed: {e}"));
                    assert_eq!(agreed.seqno(), 1, "{label}: read_agree adopted bad seqno");
                    assert_eq!(agreed.current(), m, "{label}: read_agree adopted bad meta");
                }
            }
        });
    }

    #[test]
    fn try_map_devs_and_tagged_ops_preserve_replica_state_and_errors() {
        #[derive(Clone)]
        struct TaggedDev {
            tag: usize,
            inner: MemDev,
        }

        impl BlockDev for TaggedDev {
            fn len_bytes(&self) -> u64 {
                self.inner.len_bytes()
            }
            fn io_align(&self) -> u32 {
                self.inner.io_align()
            }
            async fn read_at(&self, off: u64, buf: &mut UnfilledBuf) -> Result<(), DevError> {
                self.inner.read_at(off, buf).await
            }
            async fn write_at(&self, off: u64, buf: &AlignedBuf) -> Result<(), DevError> {
                self.inner.write_at(off, buf).await
            }
            async fn flush(&self) -> Result<(), DevError> {
                self.inner.flush().await
            }
        }

        block_on(async {
            let m = meta();
            let d0 = cfg_dev();
            let d1 = cfg_dev();
            let h0 = cfg_dev();

            let mut formatted = ConfigMirror::format_tagged(
                vec![
                    (d0.clone(), meta_id(1), "d0"),
                    (d1.clone(), meta_id(2), "d1"),
                    (h0.clone(), ReplicaId::Host(0), "h0"),
                ],
                m.clone(),
            )
            .await
            .unwrap();
            assert_eq!(
                formatted
                    .update(|doc| doc.array_name = pool_name("v2"))
                    .await
                    .unwrap(),
                2
            );

            // Corrupt h0 so read_agree marks it Commit while d0 and d1 keep cached AbPairs.
            h0.data.borrow_mut().fill(0);
            let mirror = ConfigMirror::read_agree_tagged(
                vec![
                    (d0.clone(), meta_id(1), 10usize),
                    (d1.clone(), meta_id(2), 20usize),
                    (h0.clone(), ReplicaId::Host(0), 30usize),
                ],
                Some(&m.array_guid),
            )
            .await
            .unwrap();

            assert_eq!(mirror.tag_for(meta_id(1)), Some(&10));
            assert_eq!(mirror.tag_for(ReplicaId::Host(0)), Some(&30));
            assert_eq!(mirror.tag_for(meta_id(99)), None);

            let orig_d1 = (
                mirror.replicas[1].ab.map(|p| (p.live_slot(), p.epoch())),
                mirror.replicas[1].repair,
            );
            let orig_h0 = (
                mirror.replicas[2].ab.map(|p| (p.live_slot(), p.epoch())),
                mirror.replicas[2].repair,
            );

            let filtered = mirror.filter_map_tags(|id, tag| {
                if id == meta_id(1) {
                    None
                } else {
                    Some(format!("tag-{tag}"))
                }
            });
            assert_eq!(
                filtered.tags().map(String::as_str).collect::<Vec<_>>(),
                vec!["tag-20", "tag-30"]
            );
            assert_eq!(
                (
                    filtered.replicas[0].ab.map(|p| (p.live_slot(), p.epoch())),
                    filtered.replicas[0].repair,
                ),
                orig_d1
            );
            assert_eq!(
                (
                    filtered.replicas[1].ab.map(|p| (p.live_slot(), p.epoch())),
                    filtered.replicas[1].repair,
                ),
                orig_h0
            );

            let mut next_tag = 100usize;
            let mut mapped = filtered
                .try_map_devs(|inner| -> Result<TaggedDev, &'static str> {
                    let tag = next_tag;
                    next_tag += 1;
                    Ok(TaggedDev { tag, inner })
                })
                .unwrap();
            assert_eq!(
                mapped
                    .replicas
                    .iter()
                    .map(|r| r.dev.tag)
                    .collect::<Vec<_>>(),
                vec![100, 101]
            );

            let report = mapped.roll_forward().await.unwrap();
            assert_eq!(report.adopted_seqno, 2);
            assert_eq!(report.repropagated, vec![1]);
            assert_eq!(
                read_best(&h0, Some(&m.array_guid))
                    .await
                    .unwrap()
                    .unwrap()
                    .seqno,
                2
            );

            assert_eq!(
                mapped.remove_replica_by_id(ReplicaId::Host(0)),
                Some("tag-30".to_string())
            );
            assert_eq!(mapped.remove_replica_by_id(ReplicaId::Host(99)), None);

            // Error propagation short-circuits cleanly.
            let err = match mapped.try_map_devs(|_| -> Result<MemDev, &'static str> { Err("boom") })
            {
                Ok(_) => panic!("expected error"),
                Err(e) => e,
            };
            assert_eq!(err, "boom");
        });
    }

    #[test]
    fn flush_eio_invalidates_ab_returns_in_doubt_and_subsequent_update_detects_branch_fork() {
        block_on(async {
            let m = meta();
            let d0 = cfg_dev();
            let d1 = cfg_dev();
            let mut mirror = ConfigMirror::format(
                vec![(d0.clone(), meta_id(1)), (d1.clone(), meta_id(2))],
                m.clone(),
            )
            .await
            .unwrap();
            assert_eq!(mirror.seqno(), 1);
            assert_eq!(mirror.next_seqno(), 2);

            // d0 fails flush() AFTER write_at(seqno=2), while d1 fails write_at -> InDoubt(2).
            d0.set_fail_flush(Some(DevError::Io {
                errno: 5,
                transient: false,
            }));
            d1.set_fail_write(Some(DevError::Io {
                errno: 5,
                transient: true,
            }));

            let out = mirror
                .update_reporting_failed(|doc| doc.array_name = pool_name("in-doubt-v2"))
                .await;
            assert!(
                matches!(
                    out,
                    ConfigUpdateOutcome::InDoubt {
                        seqno: 2,
                        ref failed,
                    } if failed.len() == 2
                        && failed[0].0 == Some(FailedReplica { index: 0, id: meta_id(1) })
                        && failed[1].0 == Some(FailedReplica { index: 1, id: meta_id(2) })
                ),
                "expected InDoubt(2), got {out:?}"
            );
            assert_eq!(
                mirror.replicas[0].ab.map(|ab| ab.live_slot()),
                Some(Slot::B),
                "flush EIO after write_at must preserve last confirmed-durable ab on d0"
            );
            assert_eq!(mirror.seqno(), 1, "InDoubt must not advance RAM seqno");
            assert_eq!(mirror.current().array_name, "tank");
            #[cfg(not(feature = "canary-config-reuse-seqno"))]
            assert_eq!(mirror.next_seqno(), 3);

            // Clear d1 write fault, make d0 fail write_at so next update commits on d1 only.
            d0.set_fail_flush(None);
            d0.set_fail_write(Some(DevError::Io {
                errno: 5,
                transient: true,
            }));
            d1.set_fail_write(None);

            let out2 = mirror
                .update_reporting_failed(|doc| doc.array_name = pool_name("branch-v3"))
                .await;
            assert!(matches!(
                out2,
                ConfigUpdateOutcome::Committed {
                    durable_replicas: 1,
                    ..
                }
            ));
            d0.set_fail_write(None);

            // Rebooting with both d0 (seqno 2, hash H2A) and d1 (seqno 3, parent=H1)
            // MUST refuse with LineageDiverged (or Diverged under canary-config-reuse-seqno).
            let err = ConfigMirror::read_agree(
                vec![(d0.clone(), meta_id(1)), (d1.clone(), meta_id(2))],
                Some(&m.array_guid),
            )
            .await
            .err()
            .expect("must refuse divergent InDoubt branch");
            #[cfg(not(feature = "canary-config-reuse-seqno"))]
            assert!(
                matches!(
                    err,
                    ConfigStoreError::LineageDiverged {
                        older_seq: 2,
                        newer_seq: 3,
                        ..
                    }
                ),
                "expected LineageDiverged(2, 3), got {err:?}"
            );
            #[cfg(feature = "canary-config-reuse-seqno")]
            assert!(
                matches!(err, ConfigStoreError::Diverged { seqno: 2, .. }),
                "expected Diverged(2) under canary, got {err:?}"
            );

            // Transient lazy-probe read error does NOT burn next_seqno.
            let fresh = cfg_dev();
            let mut probe_mirror =
                ConfigMirror::format(vec![(fresh.clone(), ReplicaId::Host(0))], m.clone())
                    .await
                    .unwrap();
            probe_mirror.replicas[0].ab = None;
            fresh.fail_read.set(Some(DevError::Io {
                errno: 5,
                transient: true,
            }));
            let before_next = probe_mirror.next_seqno();
            let probe_out = probe_mirror
                .update_reporting_failed(|doc| doc.array_name = pool_name("probe-fail"))
                .await;
            assert!(matches!(probe_out, ConfigUpdateOutcome::Aborted { .. }));
            assert_eq!(probe_mirror.next_seqno(), before_next);
            fresh.fail_read.set(None);
        });
    }

    #[test]
    fn lazy_probe_error_and_post_probe_epoch_overflow_preserve_next_seqno() {
        block_on(async {
            let m = meta();
            let eio = DevError::Io {
                errno: 5,
                transient: true,
            };

            // 1a. Lazy-probe read error on one `ab == None` replica alongside a
            //     healthy peer commits the healthy peer and reports the probe error.
            let d0 = cfg_dev();
            let mut mirror = ConfigMirror::format(vec![(d0.clone(), meta_id(1))], m.clone())
                .await
                .unwrap();
            let bad = cfg_dev();
            bad.fail_read.set(Some(eio));
            mirror.push_replica(bad, meta_id(2));
            let out = mirror
                .update_reporting_failed(|doc| doc.array_name = pool_name("probe-partial"))
                .await;
            assert!(
                matches!(
                    out,
                    ConfigUpdateOutcome::Committed {
                        seqno: 2,
                        durable_replicas: 1,
                        ref failed,
                        ..
                    } if failed.len() == 1
                        && failed[0].0 == Some(FailedReplica { index: 1, id: meta_id(2) })
                        && matches!(failed[0].1, ConfigStoreError::Dev(e) if e == eio)
                ),
                "expected Committed(2, durable=1) with FailedReplica(1), got {out:?}"
            );
            assert_eq!(
                read_best(&d0, Some(&m.array_guid))
                    .await
                    .unwrap()
                    .unwrap()
                    .seqno,
                2
            );

            // 1b. When ALL replicas fail lazy probing, abort before advancing next_seqno.
            let bad_only = cfg_dev();
            let mut mirror_all_bad =
                ConfigMirror::format(vec![(bad_only.clone(), meta_id(1))], m.clone())
                    .await
                    .unwrap();
            mirror_all_bad.replicas[0].ab = None;
            bad_only.fail_read.set(Some(eio));
            let next_before = mirror_all_bad.next_seqno();
            let out_all = mirror_all_bad
                .update_reporting_failed(|doc| doc.array_name = pool_name("probe-all-err"))
                .await;
            assert!(
                matches!(
                    out_all,
                    ConfigUpdateOutcome::Aborted { ref failed }
                        if failed.len() == 1
                            && failed[0].0 == Some(FailedReplica { index: 0, id: meta_id(1) })
                            && matches!(failed[0].1, ConfigStoreError::Dev(e) if e == eio)
                ),
                "expected Aborted with FailedReplica(0), got {out_all:?}"
            );
            assert_eq!(mirror_all_bad.next_seqno(), next_before);

            // 2. Post-probe max_probed_epoch overflow aborts cleanly without burning next_seqno.
            let d0 = cfg_dev();
            let mut mirror = ConfigMirror::format(vec![(d0, meta_id(1))], m.clone())
                .await
                .unwrap();
            let high_ep = cfg_dev();
            // Two replicas require 2 epochs; u64::MAX - 1 + 2 overflows.
            write_slot(&high_ep, 0, 1, u64::MAX - 1, Hash128::ZERO, &m)
                .await
                .unwrap();
            mirror.push_replica(high_ep, meta_id(2));
            let next_before = mirror.next_seqno();
            let out = mirror
                .update_reporting_failed(|doc| doc.array_name = pool_name("epoch-ovf"))
                .await;
            assert!(
                matches!(
                    out,
                    ConfigUpdateOutcome::Aborted { ref failed }
                        if failed.len() == 1
                            && failed[0].0.is_none()
                            && matches!(failed[0].1, ConfigStoreError::CounterOverflow)
                ),
                "expected Aborted with CounterOverflow, got {out:?}"
            );
            assert_eq!(mirror.next_seqno(), next_before);
        });
    }

    #[test]
    fn roll_forward_flush_error_on_clean_replica_fails_fast_with_replica_id() {
        block_on(async {
            let m = meta();
            let d0 = cfg_dev();
            let d1 = cfg_dev();
            write_slot(&d0, 0, 1, 1, Hash128::ZERO, &m).await.unwrap();
            write_slot(&d1, 0, 1, 1, Hash128::ZERO, &m).await.unwrap();

            let mut mirror = ConfigMirror::read_agree(
                vec![(d0.clone(), meta_id(1)), (d1.clone(), meta_id(2))],
                Some(&m.array_guid),
            )
            .await
            .unwrap();
            assert_eq!(mirror.replicas[0].repair, ReplicaRepair::Clean);
            assert_eq!(mirror.replicas[1].repair, ReplicaRepair::Clean);

            let eio = DevError::Io {
                errno: 5,
                transient: false,
            };
            d0.set_fail_flush(Some(eio));
            let d1_flushes_before = d1.flushes.get();

            let err = mirror.roll_forward_reporting_failed().await.unwrap_err();
            assert!(
                matches!(
                    err,
                    (
                        Some(FailedReplica { index: 0, id }),
                        ConfigStoreError::Dev(e)
                    ) if id == meta_id(1) && e == eio
                ),
                "unexpected error: {err:?}"
            );
            assert_eq!(
                d1.flushes.get(),
                d1_flushes_before,
                "roll_forward must stop immediately after first flush error"
            );
        });
    }

    #[test]
    fn error_mapping_and_select_primary_error_rank_fatal_host_above_non_fatal() {
        let eio = DevError::Io {
            errno: 5,
            transient: false,
        };
        let transient = DevError::Io {
            errno: 11,
            transient: true,
        };
        assert!(matches!(
            map_write_err(AbSlotWriteError::DevWrite(eio), 3),
            (false, ConfigStoreError::Dev(e)) if e == eio
        ));
        assert!(matches!(
            map_write_err(AbSlotWriteError::DevFlush(eio), 3),
            (true, ConfigStoreError::Dev(e)) if e == eio
        ));
        assert!(matches!(
            map_write_err(
                AbSlotWriteError::DeviceTooSmall {
                    required: CONFIG_MIN_BYTES,
                    available: 4096,
                },
                3,
            ),
            (
                false,
                ConfigStoreError::ReplicaTooSmall {
                    required: CONFIG_MIN_BYTES,
                    available: 4096,
                }
            )
        ));
        assert!(matches!(
            map_write_err(
                AbSlotWriteError::Frame(FrameError::PayloadTooLarge(999)),
                42
            ),
            (
                false,
                ConfigStoreError::Invalid(MetaError::TooManyMembers(42))
            )
        ));
        assert!(matches!(
            map_write_err(AbSlotWriteError::Frame(FrameError::Truncated), 42),
            (false, ConfigStoreError::Dev(DevError::InvalidRange))
        ));

        // Fatal Host (rank 2) beats non-fatal Disk (rank 1).
        let primary = select_primary_error(vec![
            (
                Some(FailedReplica {
                    index: 0,
                    id: meta_id(1),
                }),
                ConfigStoreError::Dev(transient),
            ),
            (
                Some(FailedReplica {
                    index: 1,
                    id: ReplicaId::Host(0),
                }),
                ConfigStoreError::Dev(eio),
            ),
        ]);
        assert!(matches!(primary, ConfigStoreError::Dev(e) if e == eio));

        // Fatal Disk (rank 3) beats fatal Host (rank 2).
        let disk_fatal = DevError::Dead;
        let primary2 = select_primary_error(vec![
            (
                Some(FailedReplica {
                    index: 0,
                    id: ReplicaId::Host(0),
                }),
                ConfigStoreError::Dev(eio),
            ),
            (
                Some(FailedReplica {
                    index: 1,
                    id: meta_id(2),
                }),
                ConfigStoreError::Dev(disk_fatal),
            ),
        ]);
        assert!(matches!(primary2, ConfigStoreError::Dev(e) if e == disk_fatal));
        assert!(matches!(
            select_primary_error(vec![]),
            ConfigStoreError::NoValidConfig
        ));
    }

    #[test]
    fn format_and_force_adopt_validate_empty_and_undersized_replicas() {
        block_on(async {
            let m = meta();
            assert!(matches!(
                ConfigMirror::<MemDev, ()>::format_tagged(vec![], m.clone())
                    .await
                    .err()
                    .unwrap(),
                ConfigStoreError::NoValidConfig
            ));

            let ok_dev = cfg_dev();
            let small_dev = MemDev::new(4096);
            assert!(matches!(
                ConfigMirror::format_tagged(
                    vec![
                        (ok_dev.clone(), meta_id(1), ()),
                        (small_dev.clone(), meta_id(2), ()),
                    ],
                    m.clone(),
                )
                .await
                .err()
                .unwrap(),
                ConfigStoreError::ReplicaTooSmall {
                    required: CONFIG_MIN_BYTES,
                    available: 4096,
                }
            ));
            assert_eq!(
                ok_dev.flushes.get(),
                0,
                "undersized peer must fail before writing any disk"
            );

            let accepted = DecodedConfigPage {
                seqno: 1,
                epoch: 1,
                payload_hash: canonical_meta_hash(&m).unwrap(),
                parent_hash: Hash128::ZERO,
                meta: m.clone(),
            };
            assert!(matches!(
                ConfigMirror::<MemDev, ()>::force_adopt(vec![], &accepted, 0)
                    .await
                    .err()
                    .unwrap(),
                ConfigStoreError::NoValidConfig
            ));
            assert!(matches!(
                ConfigMirror::force_adopt(vec![(small_dev, meta_id(2), ())], &accepted, 0)
                    .await
                    .err()
                    .unwrap(),
                ConfigStoreError::ReplicaTooSmall {
                    required: CONFIG_MIN_BYTES,
                    available: 4096,
                }
            ));
        });
    }

    #[test]
    fn try_update_skips_undersized_replica_and_rejects_post_edit_invalid_meta() {
        block_on(async {
            let m = meta();
            let d0 = cfg_dev();
            let mut mirror = ConfigMirror::format(vec![(d0.clone(), meta_id(1))], m.clone())
                .await
                .unwrap();

            // Post-edit validation rejection leaves seqno and next_seqno untouched.
            let next_before = mirror.next_seqno();
            let invalid_out = mirror
                .try_update_reporting_failed(|doc| {
                    doc.members.clear();
                    Ok(())
                })
                .await;
            assert!(matches!(
                invalid_out,
                ConfigUpdateOutcome::Aborted { ref failed }
                    if failed.len() == 1
                        && failed[0].0.is_none()
                        && matches!(failed[0].1, ConfigStoreError::Invalid(_))
            ));
            assert_eq!(mirror.seqno(), 1);
            assert_eq!(mirror.next_seqno(), next_before);

            // Undersized peer is skipped while healthy replica commits.
            let tiny = MemDev::new(4096);
            mirror.push_replica(tiny, meta_id(2));
            let partial = mirror
                .update_reporting_failed(|doc| doc.array_name = pool_name("skip-tiny"))
                .await;
            assert!(matches!(
                partial,
                ConfigUpdateOutcome::Committed {
                    seqno: 2,
                    durable_replicas: 1,
                    ref failed,
                    ..
                } if failed.len() == 1
                    && failed[0].0 == Some(FailedReplica { index: 1, id: meta_id(2) })
                    && matches!(
                        failed[0].1,
                        ConfigStoreError::ReplicaTooSmall {
                            required: CONFIG_MIN_BYTES,
                            available: 4096,
                        }
                    )
            ));

            // If every replica is undersized, abort without advancing next_seqno.
            let mut tiny_only = ConfigMirror::format(vec![(cfg_dev(), meta_id(1))], m)
                .await
                .unwrap();
            tiny_only.set_replicas(vec![(MemDev::new(4096), meta_id(2))]);
            let next_before = tiny_only.next_seqno();
            let all_tiny = tiny_only
                .update_reporting_failed(|doc| doc.array_name = pool_name("all-tiny"))
                .await;
            assert!(matches!(
                all_tiny,
                ConfigUpdateOutcome::Aborted { ref failed }
                    if failed.len() == 1
                        && failed[0].0 == Some(FailedReplica { index: 0, id: meta_id(2) })
                        && matches!(
                            failed[0].1,
                            ConfigStoreError::ReplicaTooSmall {
                                required: CONFIG_MIN_BYTES,
                                available: 4096,
                            }
                        )
            ));
            assert_eq!(tiny_only.next_seqno(), next_before);
        });
    }

    #[test]
    fn read_agree_ignores_blank_clearing_syncing_and_inactive_disk_replicas() {
        block_on(async {
            let mut m = meta();
            let mut clearing = data_member(4, 2);
            clearing.state = MemberState::Clearing;
            let mut syncing = parity_member(5, ParityKind::Q);
            syncing.state = MemberState::Syncing;
            let mut failed = parity_member(6, ParityKind::R);
            failed.state = MemberState::Failed;
            m.members.push(clearing);
            m.members.push(syncing);
            m.members.push(failed);

            let ok_dev = cfg_dev();
            write_slot(&ok_dev, 0, 1, 1, Hash128::ZERO, &m)
                .await
                .unwrap();
            let blank_clearing = cfg_dev();
            let blank_syncing = cfg_dev();
            let blank_failed = cfg_dev();

            let mirror = ConfigMirror::read_agree_tagged(
                vec![
                    (ok_dev, meta_id(1), ()),
                    (blank_clearing, meta_id(4), ()),
                    (blank_syncing, meta_id(5), ()),
                    (blank_failed, meta_id(6), ()),
                ],
                Some(&m.array_guid),
            )
            .await
            .unwrap();
            assert_eq!(mirror.total_replicas(), 1);
            assert_eq!(mirror.seqno(), 1);
        });
    }
}
