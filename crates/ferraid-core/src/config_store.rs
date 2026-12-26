//! The unified 2PC mirrored config store over `8 KiB` [`BlockDev`] replicas.
//!
//! Every config replica — whether a GPT metadata partition (`ReplicaId::Disk`)
//! or a host `config.img` (`ReplicaId::Host`) — stores the exact same two-page
//! A/B slot layout:
//!
//! ```text
//! Page 0 (Slot A): SealedPage<ConfigPage> (4080 B body + 16 B XXH3-128)
//! Page 1 (Slot B): SealedPage<ConfigPage> (4080 B body + 16 B XXH3-128)
//! ```
//!
//! # Two-Phase Commit & A/B Slot Discipline
//!
//! Single writer (the daemon), serialized at compile time via exclusive
//! `&mut self` on `roll_forward*` / `update*` / `try_update*`. Every
//! `update()` / `try_update()` tracks each replica's `AbPair` (`live_slot`,
//! `epoch`) and writes the next version into `1 - live_slot`, never clobbering
//! the prior committed slot:
//!
//! - **Phase 1 (Prepare / `Tentative`):** Write `ConfigPage(Tentative)` to
//!   `1 - live_slot` + `flush()` across every `Disk` replica, then every `Host`
//!   replica. `AbPair::live_slot` remains untouched.
//! - **Phase 2 (Commit / `Committed`):** Only entered once EVERY active
//!   replica has durably flushed Phase 1. Overwrite `1 - live_slot` with
//!   `ConfigPage(Committed)` and a bumped `epoch` + `flush()` across `Disk`s,
//!   then `Host`s, calling `AbPair::commit_flip` only after `flush()` succeeds.
//!
//! # Assembly Resolution (`read_agree` -> `retain_replicas` -> `roll_forward`)
//!
//! `read_agree()` issues ZERO writes and inspects both pages `[0, 1]` of every
//! replica:
//! - `Committed(S+1)` strictly outranks `Tentative(<= S+1)`.
//! - Uncommitted `Tentative(S+1)` is cleanly discarded back to `Committed(S)`
//!   ONLY when every `MemberState::Ok` config-bearing member's exact
//!   `meta_part_uuid` is present at `Committed(S)` (`expected_disk_ids.is_subset`),
//!   or — for host-only pools (`expected_disk_ids.is_empty()`) — when at least
//!   `expected_host_replicas.max(distinct_hosts)` distinct host replicas hold
//!   `Committed(S)`. `roll_forward()` then scrubs any lingering `Tentative`
//!   slot by overwriting it with `Committed(S)`.
//! - Otherwise, uncommitted `Tentative(S+1)` is rolled forward to
//!   `Committed(S+1)` (monotone against a vanished peer that may have flipped
//!   in Phase 2).
//! - Two disk replicas diverging at equal `Committed` `seqno` -> `Diverged`.
//! - Cross-`seqno` lineage forks -> `LineageDiverged`.
//! - Disk replicas are always authoritative over divergent `Host` replicas.

use std::collections::BTreeSet;

use crate::blockdev::{AlignedBuf, BlockDev, DevError};
use crate::format::ab_pair::AbPair;
pub use crate::format::config_page::{
    CONFIG_MIN_BYTES, CommitPhase, ConfigPage, ConfigPayload, DecodedConfigPage,
    canonical_meta_hash,
};
use crate::format::sealed::{PAGE_SIZE, SealedPage};
use crate::meta::{
    ArrayMeta, Hash128, LineageEntry, MAX_LINEAGE_ENTRIES, MemberState, MetaError, MetaPartUuid,
    PoolGuid,
};

/// Typed identity of one config replica managed by [`ConfigMirror`].
///
/// - [`ReplicaId::Disk`] **MUST** carry the replica's **metadata partition
///   UUID** ([`crate::meta::MemberMeta::meta_part_uuid`], GPT
///   `FERRAID_META_TYPE_GUID`) — **NEVER** the payload partition `part_uuid`.
///   [`ConfigMirror::read_agree`] matches observed disk replicas against the
///   exact `meta_part_uuid` set of `MemberState::Ok` config-bearing members so
///   a stale `Failed`/ejected or duplicate disk can never mask a missing `Ok`
///   member.
/// - [`ReplicaId::Host`] identifies a host `config.img` replica by caller-
///   assigned index (`0, 1, ...`).
///
/// Disk replicas are always authoritative over host replicas on divergence.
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

    /// Returns the host replica index if this is [`Self::Host`].
    pub(crate) const fn host_index(self) -> Option<usize> {
        match self {
            Self::Disk(_) => None,
            Self::Host(idx) => Some(idx),
        }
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

/// Typed outcome of a two-phase [`ConfigMirror`] update.
///
/// Replaces the ambiguous `Result` + post-error `seqno` probing pattern by
/// separating aborted updates (zero Phase-2 writes), durable commits
/// (`durable_replicas >= 1`), and in-doubt writes (at least one Phase-2
/// `write_at` landed in volatile cache, yet zero replicas completed `flush()`).
#[must_use]
#[derive(Debug)]
pub enum ConfigUpdateOutcome<R = ()> {
    /// No Phase-2 `Committed` page landed on any replica (pre-flight/edit
    /// validation failed, Phase 1 failed, or every Phase-2 `write_at` failed).
    /// `mirror.current()` and `mirror.seqno()` are unchanged.
    Aborted {
        failed: Vec<(Option<FailedReplica>, ConfigStoreError)>,
    },
    /// Phase 2 durably flushed `Committed(seqno)` to at least one replica
    /// (`durable_replicas >= 1`). `mirror.current()` and `mirror.seqno()` have
    /// advanced to `seqno`. `failed` collects every Phase-2 replica error
    /// observed (empty on a clean full commit).
    Committed {
        seqno: u64,
        value: R,
        durable_replicas: usize,
        failed: Vec<(Option<FailedReplica>, ConfigStoreError)>,
    },
    /// At least one replica's Phase-2 `write_at(Committed(seqno))` succeeded,
    /// yet **zero** replicas completed `flush()` (`durable_replicas == 0`).
    ///
    /// `mirror.next_seqno()` stays advanced past `seqno`, every written
    /// replica's cached `ab` slot is invalidated (`None`), and
    /// `mirror.current()` / `mirror.seqno()` are **not** advanced.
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
    /// Two authoritative replicas present the same seqno with different content
    /// (split brain or corruption).
    Diverged { seqno: u64 },
    /// Cross-`seqno` lineage fork: an older committed replica is NOT an
    /// ancestor of the highest committed replica (contradicts `parent_hash` /
    /// `lineage` ring).
    LineageDiverged { older_seq: u64, newer_seq: u64 },
    /// A config `seqno` or page `epoch` counter reached `u64::MAX` and cannot
    /// advance monotonically.
    CounterOverflow,
}

impl std::fmt::Display for ConfigStoreError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ConfigStoreError::Dev(e) => write!(f, "device error: {e}"),
            ConfigStoreError::Invalid(e) => write!(f, "invalid config document: {e}"),
            ConfigStoreError::NoValidConfig => f.write_str("no valid config slot on any replica"),
            ConfigStoreError::Diverged { seqno } => write!(
                f,
                "config seqno {seqno} has divergent content across replicas (split brain?)"
            ),
            ConfigStoreError::LineageDiverged {
                older_seq,
                newer_seq,
            } => write!(
                f,
                "config lineage diverged: seqno {older_seq} is not an ancestor of seqno {newer_seq}"
            ),
            ConfigStoreError::CounterOverflow => {
                f.write_str("config seqno or epoch counter overflow")
            }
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

/// Read and strictly verify both slots (`Page 0` = Slot A, `Page 1` = Slot B)
/// of one 8 KiB config device. Invalid/blank/torn slots return `None` in their
/// slot position; device IO errors propagate.
pub async fn read_both_slots<D: BlockDev>(
    dev: &D,
    expect_guid: Option<&PoolGuid>,
) -> Result<[Option<DecodedConfigPage>; 2], ConfigStoreError> {
    Ok(AbPair::read_parsed_slots::<DecodedConfigPage, D>(dev, 0, 1, expect_guid.copied()).await?)
}

/// Read the best valid slot on one 8 KiB config device, preferring `Committed`
/// over `Tentative` (and highest `(seqno, epoch)` within each phase), returning
/// both the decoded document and the slot index (`0` or `1`).
pub async fn read_best_with_slot<D: BlockDev>(
    dev: &D,
    expect_guid: Option<&PoolGuid>,
) -> Result<Option<(DecodedConfigPage, u8)>, ConfigStoreError> {
    let slots = read_both_slots(dev, expect_guid).await?;
    let summary = best_by_phase(&slots);
    Ok(summary.committed.or(summary.tentative))
}

/// Read the best valid slot on one 8 KiB config device (preferring `Committed`
/// over `Tentative`).
pub async fn read_best<D: BlockDev>(
    dev: &D,
    expect_guid: Option<&PoolGuid>,
) -> Result<Option<DecodedConfigPage>, ConfigStoreError> {
    Ok(read_best_with_slot(dev, expect_guid)
        .await?
        .map(|(doc, _)| doc))
}

/// Write a single `ConfigPage` into `slot` (`0` = Page 0, `1` = Page 1) and flush.
#[cfg(any(test, feature = "test-utils"))]
pub async fn write_slot<D: BlockDev>(
    dev: &D,
    slot: u8,
    seqno: u64,
    epoch: u64,
    phase: CommitPhase,
    parent_hash: Hash128,
    meta: &ArrayMeta,
) -> Result<(), ConfigStoreError> {
    if slot > 1 {
        return Err(ConfigStoreError::Dev(DevError::InvalidRange));
    }
    let page = ConfigPage::try_from_meta(meta, seqno, epoch, phase, parent_hash)
        .map_err(ConfigStoreError::Invalid)?;
    write_page_and_flush(dev, slot, &page).await.1
}

/// Write one pre-encoded `ConfigPage` into `slot` (`0` or `1`) and flush,
/// reporting `(page_written, Result)` where `page_written` becomes `true` once
/// `write_at` succeeds even if `flush()` subsequently fails.
async fn write_page_and_flush<D: BlockDev>(
    dev: &D,
    slot: u8,
    page: &ConfigPage,
) -> (bool, Result<(), ConfigStoreError>) {
    let mut buf = AlignedBuf::new(PAGE_SIZE);
    SealedPage::seal_into(page, &mut buf);
    let off = (slot as u64) * PAGE_SIZE as u64;
    if let Err(e) = dev.write_at(off, &buf).await {
        return (false, Err(ConfigStoreError::Dev(e)));
    }
    if let Err(e) = dev.flush().await {
        return (true, Err(ConfigStoreError::Dev(e)));
    }
    (true, Ok(()))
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
    /// missing config) and were rolled forward.
    pub repropagated: Vec<usize>,
    /// True if the adopted seqno was not present on every replica (a torn
    /// update or stale replica was repaired by this assembly).
    pub torn_adopted: bool,
    /// True if an uncommitted Phase-1 `Tentative` update was discarded because
    /// all authoritative replicas of `meta_S` were present with zero
    /// `Committed(S+1)`.
    pub tentative_discarded: bool,
    /// True if an in-flight `Tentative` update was rolled forward to `Committed`
    /// because at least one authoritative replica of `meta_S` was absent.
    pub tentative_rolled_forward: bool,
}

/// Pre-encoded payload parameters shared across replicas in one 2PC/roll-forward pass.
struct PageSpec<'a> {
    array_guid: PoolGuid,
    seqno: u64,
    parent_hash: Hash128,
    payload_hash: Hash128,
    payload: &'a ConfigPayload,
}

/// Seal, write, and flush one `ConfigPage` to `rep` at `slot`, tagging any I/O
/// error with `FailedReplica { index, id }`.
async fn write_replica_page<D: BlockDev, T>(
    index: usize,
    rep: &ConfigReplica<D, T>,
    slot: u8,
    epoch: u64,
    phase: CommitPhase,
    spec: &PageSpec<'_>,
) -> (bool, Result<(), (Option<FailedReplica>, ConfigStoreError)>) {
    let page = ConfigPage::from_payload(
        spec.array_guid,
        spec.seqno,
        epoch,
        phase,
        spec.parent_hash,
        spec.payload_hash,
        *spec.payload,
    );
    let (written, res) = write_page_and_flush(&rep.dev, slot, &page).await;
    let res = res.map_err(|e| (Some(FailedReplica { index, id: rep.id }), e));
    (written, res)
}

/// Decoded summary of a replica's A/B slot pair split by `CommitPhase`.
struct PhaseSummary {
    committed: Option<(DecodedConfigPage, u8)>,
    tentative: Option<(DecodedConfigPage, u8)>,
    max_epoch: u64,
    max_seqno: u64,
}

/// Extract the best `Committed` and best `Tentative` slot `(doc, slot_idx)`
/// from a decoded A/B slot pair, along with `(max_epoch, max_seqno)` observed.
fn best_by_phase(slots: &[Option<DecodedConfigPage>; 2]) -> PhaseSummary {
    let mut best_c: Option<(DecodedConfigPage, u8)> = None;
    let mut best_t: Option<(DecodedConfigPage, u8)> = None;
    let mut max_epoch = 0u64;
    let mut max_seqno = 0u64;
    for (slot_idx, doc_opt) in slots.iter().enumerate() {
        let Some(doc) = doc_opt else { continue };
        max_epoch = max_epoch.max(doc.epoch);
        max_seqno = max_seqno.max(doc.seqno);
        let target = match doc.phase {
            CommitPhase::Committed => &mut best_c,
            CommitPhase::Tentative => &mut best_t,
        };
        if target
            .as_ref()
            .is_none_or(|(b, _)| (doc.seqno, doc.epoch) > (b.seqno, b.epoch))
        {
            *target = Some((doc.clone(), slot_idx as u8));
        }
    }
    PhaseSummary {
        committed: best_c,
        tentative: best_t,
        max_epoch,
        max_seqno,
    }
}

/// Pending assembly repair action for one replica (executed by `roll_forward`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ReplicaRepair {
    /// Replica already holds the adopted `Committed` doc with no stale `Tentative`.
    Clean,
    /// Committed slot is current, but `target_slot` still holds a discarded `Tentative`.
    ScrubTentative { target_slot: u8 },
    /// Replica must receive the adopted `Committed` doc (1 slot if `ab.is_some()`,
    /// else both slots avoiding clobbering `tentative_slot` first).
    Commit { tentative_slot: Option<u8> },
}

/// One config replica managed by [`ConfigMirror`].
struct ConfigReplica<D: BlockDev, T = ()> {
    dev: D,
    id: ReplicaId,
    tag: T,
    ab: Option<AbPair>,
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
            ReplicaRepair::ScrubTentative { .. } => 1,
            ReplicaRepair::Commit { .. } => {
                if self.ab.is_some() {
                    1
                } else {
                    2
                }
            }
        }
    }
}

#[derive(Debug, Clone, Copy, Default)]
struct PendingRollForward {
    tentative_discarded: bool,
    tentative_rolled_forward: bool,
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
    raw_slots: [Option<DecodedConfigPage>; 2],
    best_committed: Option<(DecodedConfigPage, u8)>,
    higher_tentative: Option<(DecodedConfigPage, u8)>,
    host_read_errored: bool,
    force_repropagate_host: bool,
}

impl ProbedReplica {
    fn committed_doc(&self) -> Option<&DecodedConfigPage> {
        self.best_committed.as_ref().map(|(d, _)| d)
    }

    fn tentative_doc(&self) -> Option<&DecodedConfigPage> {
        self.higher_tentative.as_ref().map(|(d, _)| d)
    }
}

/// Pick the highest-epoch replica matching `want_disk` at `seqno`, returning
/// `Err(Diverged { seqno })` if any two matching replicas at `seqno` hold
/// different content.
fn pick_agreed(
    probed: &[ProbedReplica],
    doc_of: impl Fn(&ProbedReplica) -> Option<&DecodedConfigPage>,
    want_disk: bool,
    seqno: u64,
) -> Result<Option<DecodedConfigPage>, ConfigStoreError> {
    let winner = probed
        .iter()
        .filter(|p| p.id.is_disk() == want_disk)
        .filter_map(&doc_of)
        .filter(|d| d.seqno == seqno)
        .max_by_key(|d| d.epoch)
        .cloned();
    if let Some(ref w) = winner {
        for p in probed {
            if p.id.is_disk() == want_disk
                && let Some(d) = doc_of(p)
                && d.seqno == seqno
                && !d.same_content(w)
            {
                return Err(ConfigStoreError::Diverged { seqno });
            }
        }
    }
    Ok(winner)
}

/// Pick the agreed document at `seqno`, preferring `Disk` replicas over `Host`
/// replicas. Returns `(doc, from_host)`.
fn pick_disk_then_host(
    probed: &[ProbedReplica],
    doc_of: impl Fn(&ProbedReplica) -> Option<&DecodedConfigPage>,
    seqno: u64,
) -> Result<(DecodedConfigPage, bool), ConfigStoreError> {
    if let Some(dw) = pick_agreed(probed, &doc_of, true, seqno)? {
        Ok((dw, false))
    } else {
        let hw = pick_agreed(probed, &doc_of, false, seqno)?
            .expect("seqno present on at least one host replica");
        Ok((hw, true))
    }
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

/// Verify whether `older` (`older.seqno < newer.seqno`) is a valid ancestor of
/// `newer` according to `newer`'s `(lineage, parent_hash)` metadata.
fn is_valid_ancestor(newer: &DecodedConfigPage, older: &DecodedConfigPage) -> bool {
    debug_assert!(older.seqno < newer.seqno);
    if newer.meta.lineage.is_empty() && newer.parent_hash.is_zero() {
        return true;
    }
    if !newer.meta.lineage.is_empty() {
        let min_seq = newer.meta.lineage[0].seqno;
        if older.seqno < min_seq {
            return true;
        }
        return newer
            .meta
            .lineage
            .iter()
            .any(|e| e.seqno == older.seqno && e.blob_hash == older.payload_hash);
    }
    if older.seqno.checked_add(1) == Some(newer.seqno) {
        return older.payload_hash == newer.parent_hash;
    }
    true
}

/// Push `(seqno, blob_hash)` onto `lineage` and cap to [`MAX_LINEAGE_ENTRIES`].
fn push_lineage(lineage: &mut Vec<LineageEntry>, seqno: u64, blob_hash: Hash128) {
    if seqno == 0 || blob_hash.is_zero() {
        return;
    }
    if lineage.last().is_none_or(|e| e.seqno < seqno) {
        lineage.push(LineageEntry { seqno, blob_hash });
    }
    if lineage.len() > MAX_LINEAGE_ENTRIES {
        let drop_n = lineage.len() - MAX_LINEAGE_ENTRIES;
        lineage.drain(..drop_n);
    }
}

/// The unified 2PC mirrored-config protocol over `Vec<ConfigReplica<D, T>>`.
///
/// Every method is an admin-path operation (never on the hot data IO path).
/// Mutating async operations (`roll_forward*`, `update*`, `try_update*`) take
/// `&mut self`, enforcing single-writer serialization at compile time so
/// concurrent callers can never interleave Phase 1 / Phase 2 writes or drop
/// edits.
pub struct ConfigMirror<D: BlockDev, T = ()> {
    replicas: Vec<ConfigReplica<D, T>>,
    pending: PendingRollForward,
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
    /// at `epoch = 2`, `seqno = 1`, `Committed`, `parent_hash = ZERO`) and flush
    /// on every replica (`Disk` replicas first, then `Host` replicas).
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
    /// every replica and deterministically resolve 2PC phase & lineage agreement.
    ///
    /// Always disk-authoritative when disk replicas exist; host-consensus when
    /// no disk replicas are present. Issues ZERO writes so callers can inspect
    /// the agreed config and prune `Failed`/ejected replicas (via
    /// `Self::retain_replicas`) before calling [`Self::roll_forward`].
    ///
    /// Each [`ReplicaId::Disk`] carries the replica's [`MetaPartUuid`] (NOT
    /// the payload `part_uuid`). Uncommitted `Tentative(S+1)` is discarded back
    /// to `Committed(S)` ONLY when every `MemberState::Ok` config-bearing
    /// member's `meta_part_uuid` is present at `Committed(S)` (or, in host-only
    /// pools with zero `Ok` config-bearing disks, when at least
    /// `expected_host_replicas.max(distinct_hosts)` distinct host replicas hold
    /// `Committed(S)`).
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
    /// cached `AbPair` states. Its live slot is probed lazily on the next write.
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
        let payload = ConfigPayload::try_from_meta(&initial).map_err(ConfigStoreError::Invalid)?;
        let payload_hash = payload.hash();

        let mut mirror_replicas: Vec<ConfigReplica<D, T>> = replicas
            .into_iter()
            .map(|(dev, id, tag)| ConfigReplica::new(dev, id, tag))
            .collect();

        for idx in disk_then_host_indices(&mirror_replicas) {
            let rep = &mut mirror_replicas[idx];
            let pair = AbPair::init_both(&rep.dev, 0, 1, |ep| {
                ConfigPage::from_payload(
                    initial.array_guid,
                    1,
                    ep,
                    CommitPhase::Committed,
                    Hash128::ZERO,
                    payload_hash,
                    payload,
                )
            })
            .await?;
            rep.ab = Some(pair);
        }

        Ok(Self {
            replicas: mirror_replicas,
            pending: PendingRollForward::default(),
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
        let mut max_epoch: u64 = 0;
        let mut max_observed_seqno: u64 = 0;

        for (idx, (dev, id, _)) in replicas.iter().enumerate() {
            let mut host_read_errored = false;
            let slots = match read_both_slots(dev, expect_guid).await {
                Ok(s) => s,
                Err(ConfigStoreError::Dev(e))
                    if id.is_host() && (has_any_disk || host_count > 1) =>
                {
                    log::warn!(
                        "host config replica #{idx} ({id:?}) read failed ({e}); treating as \
                         unreadable and marking for roll-forward"
                    );
                    host_read_errored = true;
                    [None, None]
                }
                Err(e) => return Err(e),
            };

            let summary = best_by_phase(&slots);
            max_epoch = max_epoch.max(summary.max_epoch);
            max_observed_seqno = max_observed_seqno.max(summary.max_seqno);

            let higher_tentative = match (&summary.committed, summary.tentative) {
                (Some((c, _)), Some((t, ts))) if t.seqno > c.seqno => Some((t, ts)),
                (None, Some((t, ts))) => Some((t, ts)),
                _ => None,
            };

            probed.push(ProbedReplica {
                id: *id,
                raw_slots: slots,
                best_committed: summary.committed,
                higher_tentative,
                host_read_errored,
                force_repropagate_host: false,
            });
        }

        // ---- Step 1: Highest Committed replica ----
        let max_c_seq = probed
            .iter()
            .filter_map(|p| p.committed_doc().map(|d| d.seqno))
            .max();

        let mut pending = PendingRollForward::default();

        let adopted: DecodedConfigPage = if let Some(c_seq) = max_c_seq {
            let (best_comm, best_is_host) =
                pick_disk_then_host(&probed, ProbedReplica::committed_doc, c_seq)?;
            if !best_is_host {
                for (j, p) in probed.iter_mut().enumerate() {
                    if p.id.is_host()
                        && let Some(hc) = p.committed_doc()
                        && hc.seqno == c_seq
                        && !hc.same_content(&best_comm)
                    {
                        log::error!(
                            "host config replica #{j} ({:?}) diverges from member disk at seqno \
                             {c_seq}; trusting member disk and overwriting host replica on \
                             roll-forward",
                            p.id
                        );
                        p.force_repropagate_host = true;
                    }
                }
            }

            // Cross-seqno lineage fork check for EVERY present Committed(seq < c_seq).
            for (j, p) in probed.iter_mut().enumerate() {
                let Some(older) = p.committed_doc() else {
                    continue;
                };
                if older.seqno < c_seq && !is_valid_ancestor(&best_comm, older) {
                    if p.id.is_host() && !best_is_host {
                        log::warn!(
                            "host config replica #{j} ({:?}) at seqno {} diverged from \
                             member disk lineage at seqno {c_seq}; member disk wins and \
                             will overwrite host replica on roll-forward",
                            p.id,
                            older.seqno
                        );
                        p.force_repropagate_host = true;
                    } else {
                        return Err(ConfigStoreError::LineageDiverged {
                            older_seq: older.seqno,
                            newer_seq: c_seq,
                        });
                    }
                }
            }

            // ---- Step 2: Evaluate Tentative strictly newer than c_seq ----
            let max_t_seq = probed
                .iter()
                .filter_map(|p| p.tentative_doc().map(|t| t.seqno))
                .filter(|&s| s > c_seq)
                .max();

            if let Some(t_seq) = max_t_seq {
                let (best_tentative, tentative_from_host_only) =
                    pick_disk_then_host(&probed, ProbedReplica::tentative_doc, t_seq)?;

                let expected_disk_ids = expected_disk_meta_uuids(&best_comm.meta);
                let all_members_of_s_present = if !expected_disk_ids.is_empty() {
                    let present_disk_ids: BTreeSet<MetaPartUuid> = probed
                        .iter()
                        .filter_map(|p| match (p.committed_doc(), p.id) {
                            (Some(d), ReplicaId::Disk(meta_uuid))
                                if d.seqno == c_seq && d.same_content(&best_comm) =>
                            {
                                Some(meta_uuid)
                            }
                            _ => None,
                        })
                        .collect();
                    expected_disk_ids.is_subset(&present_disk_ids)
                } else {
                    let distinct_host_ids: BTreeSet<usize> =
                        probed.iter().filter_map(|p| p.id.host_index()).collect();
                    let present_host_ids: BTreeSet<usize> = probed
                        .iter()
                        .filter_map(|p| match (p.committed_doc(), p.id) {
                            (Some(d), ReplicaId::Host(host_idx))
                                if d.seqno == c_seq && d.same_content(&best_comm) =>
                            {
                                Some(host_idx)
                            }
                            _ => None,
                        })
                        .collect();
                    let required_hosts = (best_comm.meta.expected_host_replicas as usize)
                        .max(distinct_host_ids.len());
                    required_hosts > 0 && present_host_ids.len() >= required_hosts
                };

                if all_members_of_s_present {
                    pending.tentative_discarded = true;
                    best_comm
                } else if !is_valid_ancestor(&best_tentative, &best_comm) {
                    if !tentative_from_host_only {
                        return Err(ConfigStoreError::LineageDiverged {
                            older_seq: c_seq,
                            newer_seq: t_seq,
                        });
                    }
                    pending.tentative_discarded = true;
                    best_comm
                } else {
                    pending.tentative_rolled_forward = true;
                    best_tentative
                }
            } else {
                best_comm
            }
        } else {
            // Zero Committed slots anywhere; roll forward agreed Tentative if present.
            let max_t_seq = probed
                .iter()
                .filter_map(|p| p.tentative_doc().map(|t| t.seqno))
                .max();
            let Some(t_seq) = max_t_seq else {
                return Err(ConfigStoreError::NoValidConfig);
            };
            let (best_tentative, _) =
                pick_disk_then_host(&probed, ProbedReplica::tentative_doc, t_seq)?;
            pending.tentative_rolled_forward = true;
            best_tentative
        };

        // Counter-overflow guards (never wrap or panic).
        let next_seqno = max_observed_seqno
            .checked_add(1)
            .ok_or(ConfigStoreError::CounterOverflow)?;
        if max_epoch.checked_add(1).is_none() {
            return Err(ConfigStoreError::CounterOverflow);
        }

        let adopted_seqno = adopted.seqno;
        let mirror_replicas: Vec<ConfigReplica<D, T>> = replicas
            .into_iter()
            .zip(probed)
            .map(|((dev, id, tag), p)| {
                let needs_commit = p.host_read_errored
                    || p.force_repropagate_host
                    || p.committed_doc()
                        .is_none_or(|c| c.seqno < adopted_seqno || !c.same_content(&adopted));
                let repair = if needs_commit {
                    let tentative_slot = if p.best_committed.is_none() {
                        p.higher_tentative.as_ref().map(|(_, s)| *s)
                    } else {
                        None
                    };
                    ReplicaRepair::Commit { tentative_slot }
                } else if let Some((_, c_slot)) = p.best_committed
                    && p.raw_slots[1 - c_slot as usize]
                        .as_ref()
                        .is_some_and(|other| other.phase == CommitPhase::Tentative)
                {
                    ReplicaRepair::ScrubTentative {
                        target_slot: 1 - c_slot,
                    }
                } else {
                    ReplicaRepair::Clean
                };
                let ab = p
                    .best_committed
                    .as_ref()
                    .map(|(c, c_slot)| AbPair::new(0, 1, *c_slot, c.epoch));

                ConfigReplica {
                    dev,
                    id,
                    tag,
                    ab,
                    repair,
                }
            })
            .collect();

        Ok(Self {
            replicas: mirror_replicas,
            pending,
            seqno: adopted_seqno,
            committed_hash: adopted.payload_hash,
            parent_hash: adopted.parent_hash,
            next_seqno,
            next_epoch: max_epoch,
            current: adopted.meta,
        })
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
            pending,
            seqno,
            committed_hash,
            parent_hash,
            next_seqno,
            next_epoch,
            current,
        } = self;
        Ok(ConfigMirror {
            replicas: f(replicas)?,
            pending,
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

    /// Phase 2 of assembly: roll the agreed `Committed` document forward onto
    /// every stale/uninitialized replica (disks first, then hosts) and scrub
    /// any lingering discarded `Tentative` slot.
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
        let array_guid = self.current.array_guid;
        let pending = self.pending;

        let encoded = if needed_epochs > 0 {
            let payload = ConfigPayload::try_from_meta(&self.current)
                .map_err(|e| (None, ConfigStoreError::Invalid(e)))?;
            let phash = payload.hash();
            Some((payload, phash))
        } else {
            None
        };

        let mut repropagated = Vec::new();
        for idx in disk_then_host_indices(&self.replicas) {
            let (slots, n_slots, mark_repropagated) = match self.replicas[idx].repair {
                ReplicaRepair::Clean => {
                    // A warm restart (no intervening power cut) can observe a
                    // `Committed` page still sitting in volatile cache after a
                    // prior Phase-2 flush EIO; flush every `Clean` replica here
                    // so convergence guarantees durability before returning.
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
                ReplicaRepair::ScrubTentative { target_slot } => ([target_slot, 0], 1, false),
                ReplicaRepair::Commit { tentative_slot } => match self.replicas[idx].ab {
                    Some(ab) => ([1 - ab.live_slot(), 0], 1, true),
                    None => {
                        // Zero readable `Committed` slots: populate both slots cleanly
                        // without clobbering any sole `Tentative` slot first.
                        let (first, second) = tentative_slot.map_or((0, 1), |ts| (1 - ts, ts));
                        ([first, second], 2, true)
                    }
                },
            };
            let (payload, phash) = encoded
                .as_ref()
                .expect("payload encoded whenever repairs need epochs");
            let spec = PageSpec {
                array_guid,
                seqno: adopted_seqno,
                parent_hash: adopted_parent,
                payload_hash: *phash,
                payload,
            };
            for &slot in &slots[..n_slots] {
                let epoch = self.alloc_epoch().map_err(|e| (None, e))?;
                let (written, res) = write_replica_page(
                    idx,
                    &self.replicas[idx],
                    slot,
                    epoch,
                    CommitPhase::Committed,
                    &spec,
                )
                .await;
                if let Err(err) = res {
                    if written {
                        // `write_at(Committed)` succeeded before `flush()` failed:
                        // invalidate cached `ab` so no subsequent write clobbers `slot`.
                        self.replicas[idx].ab = None;
                    }
                    return Err(err);
                }
                self.replicas[idx].ab = Some(AbPair::new(0, 1, slot, epoch));
            }
            self.replicas[idx].repair = ReplicaRepair::Clean;
            if mark_repropagated {
                repropagated.push(idx);
            }
        }
        if let Some((_, phash)) = encoded {
            self.committed_hash = phash;
        }
        repropagated.sort_unstable();

        self.pending = PendingRollForward::default();

        Ok(AssembleReport {
            adopted_seqno,
            torn_adopted: !repropagated.is_empty() || pending.tentative_rolled_forward,
            repropagated,
            tentative_discarded: pending.tentative_discarded,
            tentative_rolled_forward: pending.tentative_rolled_forward,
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

    /// Two-phase committed update: apply `edit` to a copy, append lineage,
    /// validate, allocate a fresh monotonic `seqno`, execute Phase 1
    /// (`Tentative`), then Phase 2 (`Committed`), and commit in RAM.
    ///
    /// **Cancel safety:** Not cancel-safe once Phase 2 writes begin — dropping
    /// the returned future mid-Phase-2 can leave on-disk replicas at
    /// `Committed(S+1)` while in-memory state remains at `S`. Drive to completion.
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
    /// separates aborted attempts, durable commits (with any Phase-2 peer
    /// errors), and zero-flush in-doubt writes so callers never probe `seqno`
    /// after an error.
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

    /// Fallible two-phase committed update: applies `edit` to a copy of the
    /// latest committed [`ArrayMeta`], aborts cleanly with
    /// [`ConfigStoreError::Invalid`] before any seqno allocation or disk I/O
    /// if `edit` returns `Err`, otherwise commits via 2PC and returns
    /// `(seqno, out)`.
    ///
    /// **Cancel safety:** Not cancel-safe once Phase 2 writes begin (see
    /// [`Self::update`]).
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

        let current_seqno = self.seqno;
        let parent_hash = self.committed_hash;
        let prev_lineage = self.current.lineage.clone();
        let mut next = self.current.clone();
        let out = match edit(&mut next) {
            Ok(v) => v,
            Err(e) => {
                return ConfigUpdateOutcome::Aborted {
                    failed: vec![(None, ConfigStoreError::Invalid(e))],
                };
            }
        };

        // `ConfigMirror` owns the bounded lineage ring: preserve prior lineage
        // even if `edit` replaced `*m`, then append `(current_seqno, parent_hash)`.
        next.lineage = prev_lineage;
        push_lineage(&mut next.lineage, current_seqno, parent_hash);

        let payload = match ConfigPayload::try_from_meta(&next) {
            Ok(p) => p,
            Err(e) => {
                return ConfigUpdateOutcome::Aborted {
                    failed: vec![(None, ConfigStoreError::Invalid(e))],
                };
            }
        };
        let payload_hash = payload.hash();

        let Some(epochs_needed) = (self.replicas.len() as u64).checked_mul(2) else {
            return ConfigUpdateOutcome::Aborted {
                failed: vec![(None, ConfigStoreError::CounterOverflow)],
            };
        };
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

        // Resolve target slots (`1 - live_slot`), lazily probing any replica
        // whose cached `AbPair` is `None`.
        let mut target_slots = vec![0u8; self.replicas.len()];
        let mut max_probed_epoch = 0u64;
        for (i, rep) in self.replicas.iter_mut().enumerate() {
            let target_slot = match rep.ab {
                Some(ab) => {
                    max_probed_epoch = max_probed_epoch.max(ab.epoch());
                    1 - ab.live_slot()
                }
                None => {
                    let slots = match read_both_slots(&rep.dev, Some(&next.array_guid)).await {
                        Ok(s) => s,
                        Err(e) => {
                            return ConfigUpdateOutcome::Aborted {
                                failed: vec![(
                                    Some(FailedReplica {
                                        index: i,
                                        id: rep.id,
                                    }),
                                    e,
                                )],
                            };
                        }
                    };
                    let summary = best_by_phase(&slots);
                    max_probed_epoch = max_probed_epoch.max(summary.max_epoch);
                    if let Some((c, c_slot)) = summary.committed {
                        rep.ab = Some(AbPair::new(0, 1, c_slot, c.epoch));
                        1 - c_slot
                    } else if let Some((_, t_slot)) = summary.tentative {
                        1 - t_slot
                    } else {
                        (seqno % 2) as u8
                    }
                }
            };
            target_slots[i] = target_slot;
        }

        self.next_epoch = self.next_epoch.max(max_probed_epoch);
        if self.next_epoch.checked_add(epochs_needed).is_none() {
            return ConfigUpdateOutcome::Aborted {
                failed: vec![(None, ConfigStoreError::CounterOverflow)],
            };
        }

        // Advance `next_seqno` only once all read-only probes and overflow checks
        // pass, right before Phase 1 writes begin, so transient probe/overflow
        // failures never burn a seqno while any write attempt always consumes one.
        #[cfg(not(feature = "canary-config-reuse-seqno"))]
        {
            self.next_seqno = next_after;
        }

        let spec = PageSpec {
            array_guid: next.array_guid,
            seqno,
            parent_hash,
            payload_hash,
            payload: &payload,
        };

        let write_order = disk_then_host_indices(&self.replicas);

        // ---- Phase 1: Prepare (`Tentative`) — Disks first, then Hosts ----
        #[cfg(not(feature = "canary-2pc-skip-prepare"))]
        for &i in &write_order {
            let epoch = match self.alloc_epoch() {
                Ok(e) => e,
                Err(e) => {
                    return ConfigUpdateOutcome::Aborted {
                        failed: vec![(None, e)],
                    };
                }
            };
            if let Err(err) = write_replica_page(
                i,
                &self.replicas[i],
                target_slots[i],
                epoch,
                CommitPhase::Tentative,
                &spec,
            )
            .await
            .1
            {
                return ConfigUpdateOutcome::Aborted { failed: vec![err] };
            }
        }

        // ---- Phase 2: Commit (`Committed`) — Disks first, then Hosts ----
        let mut any_written = false;
        let mut durable_replicas = 0usize;
        let mut phase2_failed: Vec<(Option<FailedReplica>, ConfigStoreError)> = Vec::new();

        for &i in &write_order {
            let target_slot = target_slots[i];
            let epoch = match self.alloc_epoch() {
                Ok(e) => e,
                Err(e) => {
                    phase2_failed.push((None, e));
                    break;
                }
            };
            let (written, res) = write_replica_page(
                i,
                &self.replicas[i],
                target_slot,
                epoch,
                CommitPhase::Committed,
                &spec,
            )
            .await;

            any_written |= written;
            match res {
                Ok(()) => {
                    durable_replicas += 1;
                    self.replicas[i].ab = Some(AbPair::new(0, 1, target_slot, epoch));
                }
                Err(err) => {
                    if written {
                        // `write_at(Committed)` succeeded before `flush()` failed:
                        // `target_slot` may hold `Committed(seqno)` in volatile
                        // cache or on media, so invalidate cached `ab` to force
                        // lazy re-probe before any future write touches either slot.
                        self.replicas[i].ab = None;
                    }
                    phase2_failed.push(err);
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
                failed: phase2_failed,
            }
        } else if any_written {
            ConfigUpdateOutcome::InDoubt {
                seqno,
                failed: phase2_failed,
            }
        } else {
            ConfigUpdateOutcome::Aborted {
                failed: phase2_failed,
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use zerocopy::little_endian::{U16, U32, U64};

    use super::*;
    use crate::meta::{
        ARRAY_META_FORMAT_VERSION, ConfigPlacement, DEFAULT_IO_ALIGN, MAX_HOST_CONFIG_REPLICAS,
        MemberMeta, MemberRoleSpec, MetaPartUuid, PayloadPartUuid, PoolName,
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
            config_placement: ConfigPlacement::All,
            array_guid: pool_guid(0xAA),
            array_name: pool_name("tank"),
            granule_size: 4096,
            region_size: 16384,
            io_align: DEFAULT_IO_ALIGN,
            expected_host_replicas: 0,
            members: vec![
                data_member(1, 0),
                data_member(2, 1),
                parity_member(3, ParityKind::P),
            ],
            lineage: vec![],
        }
    }

    fn cfg_dev() -> MemDev {
        MemDev::with_pages(2)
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

            // 1. seqno == u64::MAX rejected at read_agree.
            let dev = cfg_dev();
            write_slot(
                &dev,
                1,
                u64::MAX,
                1,
                CommitPhase::Committed,
                Hash128::ZERO,
                &m,
            )
            .await
            .unwrap();
            let err = ConfigMirror::read_agree(vec![(dev, meta_id(1))], Some(&m.array_guid))
                .await
                .err()
                .unwrap();
            assert!(matches!(err, ConfigStoreError::CounterOverflow));

            // 2. epoch == u64::MAX rejected at read_agree.
            let dev = cfg_dev();
            write_slot(
                &dev,
                1,
                1,
                u64::MAX,
                CommitPhase::Committed,
                Hash128::ZERO,
                &m,
            )
            .await
            .unwrap();
            let err = ConfigMirror::read_agree(vec![(dev, meta_id(1))], Some(&m.array_guid))
                .await
                .err()
                .unwrap();
            assert!(matches!(err, ConfigStoreError::CounterOverflow));

            // 3. seqno == u64::MAX - 1 opens cleanly, update() hits CounterOverflow.
            let dev = cfg_dev();
            write_slot(
                &dev,
                1,
                u64::MAX - 1,
                1,
                CommitPhase::Committed,
                Hash128::ZERO,
                &m,
            )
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
            write_slot(
                &d0,
                0,
                2,
                u64::MAX - 1,
                CommitPhase::Committed,
                Hash128::ZERO,
                &m,
            )
            .await
            .unwrap();
            write_slot(&d1, 1, 1, 1, CommitPhase::Committed, Hash128::ZERO, &m)
                .await
                .unwrap();
            write_slot(&d2, 1, 1, 1, CommitPhase::Committed, Hash128::ZERO, &m)
                .await
                .unwrap();
            let mut mirror = ConfigMirror::read_agree(
                vec![(d0, meta_id(1)), (d1, meta_id(2)), (d2, meta_id(3))],
                Some(&m.array_guid),
            )
            .await
            .unwrap();
            let err = mirror.roll_forward().await.unwrap_err();
            assert!(matches!(err, ConfigStoreError::CounterOverflow));

            // 5. epoch == u64::MAX - 3 on 2-replica mirror (2PC needs 4 epochs).
            let d0 = cfg_dev();
            let d1 = cfg_dev();
            write_slot(
                &d0,
                0,
                2,
                u64::MAX - 3,
                CommitPhase::Committed,
                Hash128::ZERO,
                &m,
            )
            .await
            .unwrap();
            write_slot(
                &d1,
                0,
                2,
                u64::MAX - 3,
                CommitPhase::Committed,
                Hash128::ZERO,
                &m,
            )
            .await
            .unwrap();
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
            write_slot(&d2, 1, 1, 1, CommitPhase::Committed, Hash128::ZERO, &m)
                .await
                .unwrap();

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
            assert_eq!(mirror.replicas[0].ab.unwrap().live_slot(), 0);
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
    fn aborted_phase1_tentative_is_scrubbed_cleanly_on_roll_forward() {
        block_on(async {
            let m = meta();
            let d0 = cfg_dev();
            let d1 = cfg_dev();
            let d2 = cfg_dev();
            let h0 = cfg_dev();

            let mut mirror = ConfigMirror::format(
                vec![
                    (d0.clone(), meta_id(1)),
                    (d1.clone(), meta_id(2)),
                    (d2.clone(), meta_id(3)),
                    (h0.clone(), ReplicaId::Host(0)),
                ],
                m.clone(),
            )
            .await
            .unwrap();

            // Fail Phase 1 on h0 after d0, d1, d2 wrote Tentative(seqno=2) into slot 0.
            h0.set_fail_write(Some(DevError::Io {
                errno: 5,
                transient: false,
            }));
            let res = mirror
                .update_reporting_failed(|doc| doc.array_name = pool_name("aborted"))
                .await;
            assert!(matches!(
                res,
                ConfigUpdateOutcome::Aborted { ref failed }
                    if failed.len() == 1
                        && failed[0].0
                            == Some(FailedReplica {
                                index: 3,
                                id: ReplicaId::Host(0),
                            })
            ));
            h0.set_fail_write(None);

            // Also stamp Tentative(2) onto h0's slot 0 to prove host scrubbing too.
            let mut m2 = m.clone();
            m2.array_name = pool_name("aborted");
            write_slot(
                &h0,
                0,
                2,
                99,
                CommitPhase::Tentative,
                canonical_meta_hash(&m).unwrap(),
                &m2,
            )
            .await
            .unwrap();

            let (reopened, report) = ConfigMirror::assemble(
                vec![
                    (d0.clone(), meta_id(1)),
                    (d1.clone(), meta_id(2)),
                    (d2.clone(), meta_id(3)),
                    (h0.clone(), ReplicaId::Host(0)),
                ],
                Some(&m.array_guid),
            )
            .await
            .unwrap();
            assert_eq!(report.adopted_seqno, 1);
            assert!(report.tentative_discarded);
            assert!(!report.tentative_rolled_forward);
            assert!(!report.torn_adopted);
            assert!(report.repropagated.is_empty());
            assert_eq!(reopened.current().array_name, "tank");

            // ZERO Tentative slots remain anywhere across disks OR host!
            for dev in [&d0, &d1, &d2, &h0] {
                let [s0, s1] = read_both_slots(dev, Some(&m.array_guid)).await.unwrap();
                assert_eq!(s0.as_ref().unwrap().phase, CommitPhase::Committed);
                assert_eq!(s0.as_ref().unwrap().seqno, 1);
                assert_eq!(s1.as_ref().unwrap().phase, CommitPhase::Committed);
                assert_eq!(s1.as_ref().unwrap().seqno, 1);
            }
        });
    }

    #[test]
    fn stale_failed_disk_cannot_mask_missing_ok_disk_and_discard_tentative() {
        block_on(async {
            // P0-3 regression test:
            // meta_S has 3 Ok config-bearing disks (m1, m2, m3) and 1 Failed disk (m4).
            // m3 is ABSENT (may have received Phase-2 Committed(S+1)).
            // Stale Failed disk m4 IS present holding Committed(S) alongside m1, m2
            // (which hold Committed(S) + Tentative(S+1)).
            // Count-based logic saw 3 Disk replicas at Committed(S) >= 3 expected and
            // FALSELY discarded Tentative(S+1)! Set-containment MUST roll forward!
            let mut m1 = meta();
            let mut failed_disk = data_member(4, 2);
            failed_disk.state = MemberState::Failed;
            m1.members.push(failed_disk);
            let h1 = canonical_meta_hash(&m1).unwrap();

            let mut m2 = m1.clone();
            m2.array_name = pool_name("live-v2");
            push_lineage(&mut m2.lineage, 1, h1);

            let d1 = cfg_dev();
            let d2 = cfg_dev();
            let d4_stale_failed = cfg_dev();

            for d in [&d1, &d2, &d4_stale_failed] {
                write_slot(d, 0, 1, 1, CommitPhase::Committed, Hash128::ZERO, &m1)
                    .await
                    .unwrap();
            }
            for d in [&d1, &d2] {
                write_slot(d, 1, 2, 2, CommitPhase::Tentative, h1, &m2)
                    .await
                    .unwrap();
            }

            let (mirror, report) = ConfigMirror::assemble(
                vec![
                    (d1.clone(), meta_id(1)),
                    (d2.clone(), meta_id(2)),
                    (d4_stale_failed.clone(), meta_id(4)),
                ],
                Some(&m1.array_guid),
            )
            .await
            .unwrap();

            assert_eq!(report.adopted_seqno, 2);
            assert!(report.tentative_rolled_forward);
            assert!(!report.tentative_discarded);
            assert_eq!(mirror.current().array_name, "live-v2");
        });
    }

    #[test]
    fn duplicate_disk_meta_uuid_cannot_double_count_to_discard_tentative() {
        block_on(async {
            // meta_S has 3 Ok config-bearing disks (m1, m2, m3).
            // m3 is ABSENT; m1 is passed TWICE alongside m2 (3 handles total,
            // only 2 distinct meta_part_uuids). MUST NOT discard Tentative(2)!
            let m1 = meta();
            let h1 = canonical_meta_hash(&m1).unwrap();

            let mut m2 = m1.clone();
            m2.array_name = pool_name("rolled-v2");
            push_lineage(&mut m2.lineage, 1, h1);

            let d1 = cfg_dev();
            let d2 = cfg_dev();
            for d in [&d1, &d2] {
                write_slot(d, 0, 1, 1, CommitPhase::Committed, Hash128::ZERO, &m1)
                    .await
                    .unwrap();
                write_slot(d, 1, 2, 2, CommitPhase::Tentative, h1, &m2)
                    .await
                    .unwrap();
            }

            let (mirror, report) = ConfigMirror::assemble(
                vec![
                    (d1.clone(), meta_id(1)),
                    (d1.clone(), meta_id(1)),
                    (d2.clone(), meta_id(2)),
                ],
                Some(&m1.array_guid),
            )
            .await
            .unwrap();

            assert_eq!(report.adopted_seqno, 2);
            assert!(report.tentative_rolled_forward);
            assert!(!report.tentative_discarded);
            assert_eq!(mirror.current().array_name, "rolled-v2");
        });
    }

    #[test]
    fn host_only_pool_honors_expected_host_replicas_for_tentative_discard() {
        block_on(async {
            let mut m1 = meta();
            m1.config_placement = ConfigPlacement::Host;
            m1.expected_host_replicas = 3;
            for mem in &mut m1.members {
                mem.meta_part_uuid = None;
            }
            let h1 = canonical_meta_hash(&m1).unwrap();

            let mut m2 = m1.clone();
            m2.array_name = pool_name("host-v2");
            push_lineage(&mut m2.lineage, 1, h1);

            let r0 = cfg_dev();
            let r1 = cfg_dev();
            let r2 = cfg_dev();
            for r in [&r0, &r1, &r2] {
                write_slot(r, 0, 1, 1, CommitPhase::Committed, Hash128::ZERO, &m1)
                    .await
                    .unwrap();
                write_slot(r, 1, 2, 2, CommitPhase::Tentative, h1, &m2)
                    .await
                    .unwrap();
            }

            // 1. Only 2 of 3 expected hosts present (r2 absent) -> MUST roll forward!
            let (m_partial, rep_partial) = ConfigMirror::assemble(
                vec![
                    (r0.clone(), ReplicaId::Host(0)),
                    (r1.clone(), ReplicaId::Host(1)),
                ],
                Some(&m1.array_guid),
            )
            .await
            .unwrap();
            assert_eq!(rep_partial.adopted_seqno, 2);
            assert!(rep_partial.tentative_rolled_forward);
            assert!(!rep_partial.tentative_discarded);
            assert_eq!(m_partial.current().array_name, "host-v2");

            // Reset r0, r1 to Committed(1) + Tentative(2) for duplicate-host & full-set tests.
            for r in [&r0, &r1] {
                r.data.borrow_mut().fill(0);
                write_slot(r, 0, 1, 1, CommitPhase::Committed, Hash128::ZERO, &m1)
                    .await
                    .unwrap();
                write_slot(r, 1, 2, 2, CommitPhase::Tentative, h1, &m2)
                    .await
                    .unwrap();
            }

            // 2. Duplicate Host(0) + Host(1) (3 handles, only 2 distinct hosts < 3) -> MUST roll forward!
            let mirror_dup = ConfigMirror::read_agree(
                vec![
                    (r0.clone(), ReplicaId::Host(0)),
                    (r0.clone(), ReplicaId::Host(0)),
                    (r1.clone(), ReplicaId::Host(1)),
                ],
                Some(&m1.array_guid),
            )
            .await
            .unwrap();
            assert_eq!(mirror_dup.seqno(), 2);
            assert_eq!(mirror_dup.current().array_name, "host-v2");

            // 3. All 3 distinct expected hosts present at Committed(1) -> cleanly discards Tentative(2)!
            let (m_full, rep_full) = ConfigMirror::assemble(
                vec![
                    (r0.clone(), ReplicaId::Host(0)),
                    (r1.clone(), ReplicaId::Host(1)),
                    (r2.clone(), ReplicaId::Host(2)),
                ],
                Some(&m1.array_guid),
            )
            .await
            .unwrap();
            assert_eq!(rep_full.adopted_seqno, 1);
            assert!(rep_full.tentative_discarded);
            assert!(!rep_full.tentative_rolled_forward);
            assert_eq!(m_full.current().array_name, "tank");
        });
    }

    #[test]
    fn zero_committed_with_tentative_rolls_forward_without_clobbering_tentative_slot() {
        block_on(async {
            let m = meta();
            let d0 = cfg_dev();
            let d1 = cfg_dev();
            let h0 = cfg_dev();

            // Simulate initial Phase-1 crash: only d0 has Tentative(seqno=1) in slot 1.
            write_slot(&d0, 1, 1, 1, CommitPhase::Tentative, Hash128::ZERO, &m)
                .await
                .unwrap();

            let mut mirror = ConfigMirror::read_agree(
                vec![
                    (d0.clone(), meta_id(1)),
                    (d1.clone(), meta_id(2)),
                    (h0.clone(), ReplicaId::Host(0)),
                ],
                Some(&m.array_guid),
            )
            .await
            .unwrap();
            assert_eq!(mirror.seqno(), 1);
            let report = mirror.roll_forward().await.unwrap();
            assert!(report.tentative_rolled_forward);
            assert!(!report.tentative_discarded);
            assert!(report.torn_adopted);
            assert_eq!(report.repropagated, vec![0, 1, 2]);

            // d0's Committed(1) landed in slot 0 (1 - tentative_slot=1), preserving slot 1 during write!
            let [d0_s0, _] = read_both_slots(&d0, Some(&m.array_guid)).await.unwrap();
            assert_eq!(d0_s0.as_ref().unwrap().phase, CommitPhase::Committed);
            assert_eq!(d0_s0.as_ref().unwrap().seqno, 1);

            for dev in [&d0, &d1, &h0] {
                let best = read_best(dev, Some(&m.array_guid)).await.unwrap().unwrap();
                assert_eq!(best.phase, CommitPhase::Committed);
                assert_eq!(best.seqno, 1);
                assert_eq!(best.meta, m);
            }
        });
    }

    #[test]
    fn orphaned_tentative_with_absent_member_lineage_diverged_and_host_discard() {
        block_on(async {
            let m1 = meta();
            let h1 = canonical_meta_hash(&m1).unwrap();

            let mut m2a = m1.clone();
            m2a.array_name = pool_name("tank-a");
            push_lineage(&mut m2a.lineage, 1, h1);

            let mut m2b = m1.clone();
            m2b.array_name = pool_name("tank-b");
            push_lineage(&mut m2b.lineage, 1, h1);
            let h2b = canonical_meta_hash(&m2b).unwrap();

            let mut m3b = m2b.clone();
            m3b.array_name = pool_name("tank-b-next");
            push_lineage(&mut m3b.lineage, 2, h2b);

            // 1. Orphaned Tentative(3) from Disk while d2 is absent -> LineageDiverged.
            let d0 = cfg_dev();
            let d1 = cfg_dev();
            let h0 = cfg_dev();
            write_slot(&d0, 0, 2, 2, CommitPhase::Committed, h1, &m2a)
                .await
                .unwrap();
            write_slot(&d1, 1, 1, 1, CommitPhase::Committed, Hash128::ZERO, &m1)
                .await
                .unwrap();
            write_slot(&d1, 0, 3, 3, CommitPhase::Tentative, h2b, &m3b)
                .await
                .unwrap();

            let err = ConfigMirror::read_agree(
                vec![(d0, meta_id(1)), (d1, meta_id(2)), (h0, ReplicaId::Host(0))],
                Some(&m1.array_guid),
            )
            .await
            .err()
            .unwrap();
            assert!(matches!(
                err,
                ConfigStoreError::LineageDiverged {
                    older_seq: 2,
                    newer_seq: 3
                }
            ));

            // 2. Orphaned Tentative(3) ONLY in Host while d2 is absent -> discards host tentative!
            let d0 = cfg_dev();
            let d1 = cfg_dev();
            let h0 = cfg_dev();
            for dev in [&d0, &d1] {
                write_slot(dev, 0, 2, 2, CommitPhase::Committed, h1, &m2a)
                    .await
                    .unwrap();
            }
            write_slot(&h0, 0, 2, 2, CommitPhase::Committed, h1, &m2a)
                .await
                .unwrap();
            write_slot(&h0, 1, 3, 5, CommitPhase::Tentative, h2b, &m3b)
                .await
                .unwrap();

            let (mirror, report) = ConfigMirror::assemble(
                vec![
                    (d0, meta_id(1)),
                    (d1, meta_id(2)),
                    (h0.clone(), ReplicaId::Host(0)),
                ],
                Some(&m1.array_guid),
            )
            .await
            .unwrap();
            assert_eq!(mirror.seqno(), 2);
            assert_eq!(mirror.current(), m2a);
            assert!(report.tentative_discarded);
            assert!(!report.tentative_rolled_forward);
            assert!(report.repropagated.is_empty());
            assert!(!report.torn_adopted);

            let [hs0, hs1] = read_both_slots(&h0, Some(&m1.array_guid)).await.unwrap();
            assert_eq!(hs0.unwrap().phase, CommitPhase::Committed);
            assert_eq!(hs1.as_ref().unwrap().phase, CommitPhase::Committed);
            assert_eq!(hs1.unwrap().seqno, 2);
        });
    }

    #[test]
    fn host_only_config_placement_multi_host_recovery_and_failure_reporting() {
        block_on(async {
            let mut m = meta();
            m.config_placement = ConfigPlacement::Host;
            for mem in &mut m.members {
                mem.meta_part_uuid = None;
            }

            let h0 = cfg_dev();
            let h1 = cfg_dev();
            let h2 = cfg_dev();
            let mut mirror = ConfigMirror::format(
                vec![
                    (h0.clone(), ReplicaId::Host(0)),
                    (h1.clone(), ReplicaId::Host(1)),
                    (h2.clone(), ReplicaId::Host(2)),
                ],
                m.clone(),
            )
            .await
            .unwrap();
            assert_eq!(mirror.disk_count(), 0);
            assert_eq!(mirror.host_count(), 3);

            assert_eq!(
                mirror
                    .update(|doc| doc.array_name = pool_name("tank-v2"))
                    .await
                    .unwrap(),
                2
            );

            // Read error on h0 while h1 survives -> boots & repropagates h0; sole host read error -> Dev.
            h0.fail_read.set(Some(DevError::Io {
                errno: 5,
                transient: false,
            }));
            let mut mirror = ConfigMirror::read_agree(
                vec![
                    (h0.clone(), ReplicaId::Host(0)),
                    (h1.clone(), ReplicaId::Host(1)),
                    (h2.clone(), ReplicaId::Host(2)),
                ],
                Some(&m.array_guid),
            )
            .await
            .unwrap();
            h0.fail_read.set(None);
            let report = mirror.roll_forward().await.unwrap();
            assert_eq!(report.repropagated, vec![0]);

            let eio = DevError::Io {
                errno: 5,
                transient: false,
            };
            h0.fail_read.set(Some(eio));
            // 2-host-only survivor: host_count == 2, one unreadable, one healthy -> boots & repropagates.
            let mut mirror2 = ConfigMirror::read_agree(
                vec![
                    (h0.clone(), ReplicaId::Host(0)),
                    (h1.clone(), ReplicaId::Host(1)),
                ],
                Some(&m.array_guid),
            )
            .await
            .unwrap();
            h0.fail_read.set(None);
            let report2 = mirror2.roll_forward().await.unwrap();
            assert_eq!(report2.repropagated, vec![0]);

            // Sole host replica read error propagates ConfigStoreError::Dev.
            h0.fail_read.set(Some(eio));
            let err = ConfigMirror::read_agree(
                vec![(h0.clone(), ReplicaId::Host(0))],
                Some(&m.array_guid),
            )
            .await
            .err()
            .unwrap();
            assert!(
                matches!(err, ConfigStoreError::Dev(e) if e == eio),
                "expected {eio:?}, got {err:?}"
            );
            h0.fail_read.set(None);

            // Phase-1 failure on Host(1) reports index 1 without advancing seqno.
            let mut mirror = ConfigMirror::read_agree(
                vec![
                    (h0.clone(), ReplicaId::Host(0)),
                    (h1.clone(), ReplicaId::Host(1)),
                    (h2.clone(), ReplicaId::Host(2)),
                ],
                Some(&m.array_guid),
            )
            .await
            .unwrap();
            h1.set_fail_write(Some(DevError::Io {
                errno: 5,
                transient: false,
            }));
            let res = mirror
                .update_reporting_failed(|doc| doc.array_name = pool_name("p1-fail"))
                .await;
            assert!(matches!(
                res,
                ConfigUpdateOutcome::Aborted { ref failed }
                    if failed.len() == 1
                        && failed[0].0
                            == Some(FailedReplica {
                                index: 1,
                                id: ReplicaId::Host(1),
                            })
            ));
            assert_eq!(mirror.seqno(), 2);
            h1.set_fail_write(None);

            // Phase-2 failure on Host(2) burns seqno 3, commits seqno 4 on h0+h1, advances RAM seqno to 4.
            // Skip 1 flush so Phase 1 Tentative on h2 succeeds and Phase 2 Committed flush fails.
            h2.set_fail_flush_after(
                1,
                DevError::Io {
                    errno: 5,
                    transient: false,
                },
            );
            let res = mirror
                .update_reporting_failed(|doc| doc.array_name = pool_name("p2-fail"))
                .await;
            assert!(matches!(
                res,
                ConfigUpdateOutcome::Committed {
                    seqno: 4,
                    durable_replicas: 2,
                    ref failed,
                    ..
                } if failed.len() == 1
                    && failed[0].0
                        == Some(FailedReplica {
                            index: 2,
                            id: ReplicaId::Host(2),
                        })
            ));
            assert!(
                mirror.replicas[2].ab.is_none(),
                "Phase-2 flush error after write_at must invalidate cached ab slot"
            );
            assert_eq!(mirror.seqno(), 4);
            h2.set_fail_flush(None);

            mirror.retain_replicas(|i| i != 2);
            assert_eq!(mirror.host_count(), 2);
            assert_eq!(
                mirror
                    .update(|doc| doc.array_name = pool_name("p2-recovered"))
                    .await
                    .unwrap(),
                5
            );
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
            // P0-2 config-level falsifier (F-12a): a higher-seqno slot whose
            // XXH3-128 page trailer AND payload_hash both pass, yet whose
            // ArrayMeta fails semantic validation, MUST be rejected inside
            // AbPair::read_parsed_slots and lose to the intact older slot.
            let m = meta();
            let h1 = canonical_meta_hash(&m).unwrap();
            let mut m2 = m.clone();
            m2.array_name = pool_name("hostile-v2");
            push_lineage(&mut m2.lineage, 1, h1);

            let base_v2 =
                ConfigPage::try_from_meta(&m2, 9, 99, CommitPhase::Committed, h1).unwrap();
            let resign_and_seal = |mut page: ConfigPage| -> [u8; PAGE_SIZE] {
                page.header.payload_hash = page.payload.hash().0;
                let sealed = SealedPage::seal_to_bytes(&page);
                let opened = SealedPage::open::<ConfigPage>(&sealed)
                    .expect("hostile page must remain validly sealed");
                assert_eq!(opened.payload.hash(), Hash128(opened.header.payload_hash));
                sealed
            };

            let hostile_cases: Vec<(&str, ConfigPage)> = vec![
                ("non-power-of-two io_align=3000", {
                    let mut p = base_v2;
                    p.payload.meta_header.io_align = U32::new(3000);
                    p
                }),
                ("duplicate member part_uuid", {
                    let mut p = base_v2;
                    p.payload.members[1].part_uuid = p.payload.members[0].part_uuid;
                    p
                }),
                ("zero member part_uuid", {
                    let mut p = base_v2;
                    p.payload.members[0].part_uuid = [0u8; 16];
                    p
                }),
                ("excessive expected_host_replicas", {
                    let mut p = base_v2;
                    p.payload.meta_header.expected_host_replicas =
                        U16::new(MAX_HOST_CONFIG_REPLICAS + 1);
                    p
                }),
                ("lineage seqno >= header seqno", {
                    let mut p = base_v2;
                    p.payload.lineage[0].seqno = U64::new(9);
                    p
                }),
            ];

            for (label, bad_page) in hostile_cases {
                let bad_bytes = resign_and_seal(bad_page);
                for (good_slot, bad_slot) in [(0u8, 1u8), (1u8, 0u8)] {
                    let dev = cfg_dev();
                    write_slot(
                        &dev,
                        good_slot,
                        1,
                        1,
                        CommitPhase::Committed,
                        Hash128::ZERO,
                        &m,
                    )
                    .await
                    .unwrap();
                    let bad_off = (bad_slot as usize) * PAGE_SIZE;
                    dev.data.borrow_mut()[bad_off..bad_off + PAGE_SIZE].copy_from_slice(&bad_bytes);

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
    fn try_map_devs_preserves_replica_state_and_propagates_errors() {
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
            async fn read_at(&self, off: u64, buf: &mut AlignedBuf) -> Result<(), DevError> {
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
            let h0 = cfg_dev();
            let h1 = cfg_dev();

            // Format with all three replicas (seqno 1), then advance to seqno 2.
            let mut formatted = ConfigMirror::format(
                vec![
                    (d0.clone(), meta_id(1)),
                    (h0.clone(), ReplicaId::Host(0)),
                    (h1.clone(), ReplicaId::Host(1)),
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

            // Corrupt h1 so read_agree marks it Commit while d0 and h0 have cached AbPairs.
            h1.data.borrow_mut().fill(0);
            let mirror = ConfigMirror::read_agree(
                vec![
                    (d0.clone(), meta_id(1)),
                    (h0.clone(), ReplicaId::Host(0)),
                    (h1.clone(), ReplicaId::Host(1)),
                ],
                Some(&m.array_guid),
            )
            .await
            .unwrap();

            // Snapshot expected metadata and per-replica fields before mapping.
            let orig_seqno = mirror.seqno();
            let orig_next_seqno = mirror.next_seqno();
            let orig_hash = mirror.committed_hash();
            let orig_meta = mirror.current();
            let orig_next_epoch = mirror.next_epoch;
            let orig_parent_hash = mirror.parent_hash;
            let orig_rep_state: Vec<_> = mirror
                .replicas
                .iter()
                .map(|r| (r.id, r.ab.map(|p| (p.live_slot(), p.epoch())), r.repair))
                .collect();

            // Successful map preserves order, replica state, and mirror metadata.
            let mut next_tag = 10usize;
            let mut mapped = mirror
                .try_map_devs(|inner| -> Result<TaggedDev, &'static str> {
                    let tag = next_tag;
                    next_tag += 1;
                    Ok(TaggedDev { tag, inner })
                })
                .unwrap();

            assert_eq!(mapped.seqno(), orig_seqno);
            assert_eq!(mapped.next_seqno(), orig_next_seqno);
            assert_eq!(mapped.committed_hash(), orig_hash);
            assert_eq!(mapped.current(), orig_meta);
            assert_eq!(mapped.next_epoch, orig_next_epoch);
            assert_eq!(mapped.parent_hash, orig_parent_hash);
            let mapped_tags: Vec<_> = mapped.replicas.iter().map(|r| r.dev.tag).collect();
            assert_eq!(mapped_tags, vec![10, 11, 12]);
            let mapped_rep_state: Vec<_> = mapped
                .replicas
                .iter()
                .map(|r| (r.id, r.ab.map(|p| (p.live_slot(), p.epoch())), r.repair))
                .collect();
            assert_eq!(mapped_rep_state, orig_rep_state);

            // Roll-forward through mapped handles repairs h1 (index 2).
            let report = mapped.roll_forward().await.unwrap();
            assert_eq!(report.adopted_seqno, 2);
            assert_eq!(report.repropagated, vec![2]);
            assert_eq!(
                read_best(&h1, Some(&m.array_guid))
                    .await
                    .unwrap()
                    .unwrap()
                    .seqno,
                2
            );

            // Error propagation short-circuits cleanly.
            let mut seen = 0usize;
            let err = match mapped.try_map_devs(|_| -> Result<MemDev, &'static str> {
                seen += 1;
                if seen == 2 {
                    Err("boom")
                } else {
                    Ok(cfg_dev())
                }
            }) {
                Ok(_) => panic!("expected error from try_map_devs"),
                Err(e) => e,
            };
            assert_eq!(err, "boom");
            assert_eq!(seen, 2);
        });
    }

    #[test]
    fn tagged_mirror_ops_preserve_ab_cache_and_repair_state() {
        block_on(async {
            let m = meta();
            let d0 = cfg_dev();
            let d1 = cfg_dev();
            let h0 = cfg_dev();
            let h1 = cfg_dev();

            let mut formatted = ConfigMirror::format_tagged(
                vec![
                    (d0.clone(), meta_id(1), "d0"),
                    (d1.clone(), meta_id(2), "d1"),
                    (h0.clone(), ReplicaId::Host(0), "h0"),
                    (h1.clone(), ReplicaId::Host(1), "h1"),
                ],
                m.clone(),
            )
            .await
            .unwrap();
            assert_eq!(
                formatted
                    .update(|doc| doc.array_name = pool_name("tagged-v2"))
                    .await
                    .unwrap(),
                2
            );
            // Corrupt h1 so read_agree_tagged marks it Commit while others keep cached AbPairs.
            h1.data.borrow_mut().fill(0);

            let mirror = ConfigMirror::read_agree_tagged(
                vec![
                    (d0.clone(), meta_id(1), 10usize),
                    (d1.clone(), meta_id(2), 20usize),
                    (h0.clone(), ReplicaId::Host(0), 30usize),
                    (h1.clone(), ReplicaId::Host(1), 40usize),
                ],
                Some(&m.array_guid),
            )
            .await
            .unwrap();

            assert_eq!(mirror.tag_for(meta_id(1)), Some(&10));
            assert_eq!(mirror.tag_for(ReplicaId::Host(1)), Some(&40));
            assert_eq!(mirror.tag_for(meta_id(99)), None);
            let orig_d1 = (
                mirror.replicas[1].ab.map(|p| (p.live_slot(), p.epoch())),
                mirror.replicas[1].repair,
            );
            let orig_h1 = (
                mirror.replicas[3].ab.map(|p| (p.live_slot(), p.epoch())),
                mirror.replicas[3].repair,
            );
            assert!(orig_d1.0.is_some());
            assert!(matches!(orig_h1.1, ReplicaRepair::Commit { .. }));

            // filter_map_tags drops d0 and transforms retained tags while preserving AbPair & repair.
            let mut filtered = mirror.filter_map_tags(|id, tag| {
                if id == meta_id(1) {
                    None
                } else {
                    Some(format!("tag-{tag}"))
                }
            });
            let tags: Vec<&str> = filtered.tags().map(String::as_str).collect();
            assert_eq!(tags, vec!["tag-20", "tag-30", "tag-40"]);
            assert_eq!(
                (
                    filtered.replicas[0].ab.map(|p| (p.live_slot(), p.epoch())),
                    filtered.replicas[0].repair,
                ),
                orig_d1
            );
            assert_eq!(
                (
                    filtered.replicas[2].ab.map(|p| (p.live_slot(), p.epoch())),
                    filtered.replicas[2].repair,
                ),
                orig_h1
            );

            // remove_replica_by_id returns the dropped tag and keeps remaining state intact.
            assert_eq!(
                filtered.remove_replica_by_id(ReplicaId::Host(0)),
                Some("tag-30".to_string())
            );
            assert_eq!(filtered.remove_replica_by_id(ReplicaId::Host(99)), None);
            assert_eq!(
                filtered.tags().map(String::as_str).collect::<Vec<_>>(),
                vec!["tag-20", "tag-40"]
            );

            // try_map_replicas maps device & tag while preserving AbPair & repair.
            let mut mapped = filtered
                .try_map_replicas(|dev, _id, tag| -> Result<(MemDev, usize), &'static str> {
                    Ok((dev, tag.len()))
                })
                .unwrap();
            assert_eq!(mapped.tags().copied().collect::<Vec<_>>(), vec![6, 6]);
            assert_eq!(
                (
                    mapped.replicas[0].ab.map(|p| (p.live_slot(), p.epoch())),
                    mapped.replicas[0].repair,
                ),
                orig_d1
            );
            assert_eq!(
                (
                    mapped.replicas[1].ab.map(|p| (p.live_slot(), p.epoch())),
                    mapped.replicas[1].repair,
                ),
                orig_h1
            );

            // retain_replicas_with_tag keeps only matching replicas and preserves state.
            mapped.retain_replicas_with_tag(|id, &len| id == meta_id(2) && len == 6);
            assert_eq!(mapped.total_replicas(), 1);
            assert_eq!(mapped.replicas[0].id, meta_id(2));
            assert_eq!(
                (
                    mapped.replicas[0].ab.map(|p| (p.live_slot(), p.epoch())),
                    mapped.replicas[0].repair,
                ),
                orig_d1
            );
        });
    }

    #[test]
    fn phase2_flush_eio_invalidates_ab_returns_in_doubt_and_preserves_committed_across_next_update()
    {
        use std::cell::Cell;
        use std::rc::Rc;

        #[derive(Clone)]
        struct WriteCountdownDev {
            inner: MemDev,
            write_err: Rc<Cell<Option<(u32, DevError)>>>,
        }
        impl BlockDev for WriteCountdownDev {
            fn len_bytes(&self) -> u64 {
                self.inner.len_bytes()
            }
            fn io_align(&self) -> u32 {
                self.inner.io_align()
            }
            async fn read_at(&self, off: u64, buf: &mut AlignedBuf) -> Result<(), DevError> {
                self.inner.read_at(off, buf).await
            }
            async fn write_at(&self, off: u64, buf: &AlignedBuf) -> Result<(), DevError> {
                if let Some((skip, err)) = self.write_err.get() {
                    if skip == 0 {
                        return Err(err);
                    }
                    self.write_err.set(Some((skip - 1, err)));
                }
                self.inner.write_at(off, buf).await
            }
            async fn flush(&self) -> Result<(), DevError> {
                self.inner.flush().await
            }
        }

        block_on(async {
            // (a) 2-disk mirror: d0 fails Phase-2 flush() AFTER write_at(Committed(2))
            // while d1 fails Phase-2 write_at -> InDoubt(2), ab invalidated on d0,
            // current/seqno unchanged, next_seqno burned past 2.
            let m = meta();
            let d0_raw = cfg_dev();
            let d1_raw = cfg_dev();
            let d0 = WriteCountdownDev {
                inner: d0_raw.clone(),
                write_err: Rc::new(Cell::new(None)),
            };
            let d1 = WriteCountdownDev {
                inner: d1_raw.clone(),
                write_err: Rc::new(Cell::new(None)),
            };
            let mut mirror = ConfigMirror::format(
                vec![(d0.clone(), meta_id(1)), (d1.clone(), meta_id(2))],
                m.clone(),
            )
            .await
            .unwrap();
            assert_eq!(mirror.seqno(), 1);
            assert_eq!(mirror.next_seqno(), 2);

            // Phase 1 issues 1 flush + 1 write per disk; arm Phase-2 faults (skip 1).
            d0_raw.set_fail_flush_after(
                1,
                DevError::Io {
                    errno: 5,
                    transient: false,
                },
            );
            d1.write_err.set(Some((
                1,
                DevError::Io {
                    errno: 5,
                    transient: true,
                },
            )));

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
                "expected InDoubt(2) with both failures, got {out:?}"
            );
            assert!(
                mirror.replicas[0].ab.is_none(),
                "Phase-2 flush EIO after write_at must invalidate cached ab on d0"
            );
            assert_eq!(mirror.seqno(), 1, "InDoubt must not advance RAM seqno");
            assert_eq!(
                mirror.current().array_name,
                "tank",
                "InDoubt must not advance RAM current"
            );
            assert_eq!(
                mirror.next_seqno(),
                3,
                "InDoubt must keep next_seqno burned past 2"
            );

            d0_raw.set_fail_flush(None);
            d1.write_err.set(None);

            // Next update (seqno 3) interrupted in Phase 1 on d1: because d0.ab == None,
            // d0 lazily re-probes both slots, sees Committed(2) in slot 0, and writes
            // Tentative(3) to slot 1 WITHOUT overwriting Committed(2)!
            d1_raw.set_fail_write(Some(DevError::Io {
                errno: 5,
                transient: true,
            }));
            let out3 = mirror
                .update_reporting_failed(|doc| doc.array_name = pool_name("aborted-v3"))
                .await;
            assert!(matches!(out3, ConfigUpdateOutcome::Aborted { .. }));
            d1_raw.set_fail_write(None);

            // Verify d0 preserved Committed(2) in slot 0 and put Tentative(3) in slot 1.
            let d0_slots = read_both_slots(&d0_raw, Some(&m.array_guid)).await.unwrap();
            assert_eq!(d0_slots[0].as_ref().unwrap().phase, CommitPhase::Committed);
            assert_eq!(d0_slots[0].as_ref().unwrap().seqno, 2);
            assert_eq!(d0_slots[0].as_ref().unwrap().meta.array_name, "in-doubt-v2");
            assert_eq!(d0_slots[1].as_ref().unwrap().phase, CommitPhase::Tentative);
            assert_eq!(d0_slots[1].as_ref().unwrap().seqno, 3);
            // Re-agreeing d0+d1 MUST detect the lineage fork (Tentative(3) from seq 1 vs
            // preserved Committed(2)) rather than silently reverting Committed(2) -> 1.
            let agree_err = ConfigMirror::read_agree(
                vec![(d0_raw.clone(), meta_id(1)), (d1_raw.clone(), meta_id(2))],
                Some(&m.array_guid),
            )
            .await
            .err()
            .expect("must detect lineage fork against preserved Committed(2)");
            assert!(matches!(
                agree_err,
                ConfigStoreError::LineageDiverged {
                    older_seq: 2,
                    newer_seq: 3
                }
            ));

            // (b) Single-host mirror (ConfigPlacement::Host): Phase-2 flush EIO -> InDoubt,
            // ab == None; subsequent interrupted Phase-1 write targets slot 1 and
            // read_agree preserves Committed(2) instead of reverting to 1!
            let mut host_meta = m.clone();
            host_meta.config_placement = ConfigPlacement::Host;
            host_meta.expected_host_replicas = 1;
            for mm in &mut host_meta.members {
                mm.meta_part_uuid = None;
            }
            let h0 = cfg_dev();
            let mut single =
                ConfigMirror::format(vec![(h0.clone(), ReplicaId::Host(0))], host_meta.clone())
                    .await
                    .unwrap();
            h0.set_fail_flush_after(
                1,
                DevError::Io {
                    errno: 5,
                    transient: false,
                },
            );
            let out_h = single
                .update_reporting_failed(|doc| doc.array_name = pool_name("host-v2"))
                .await;
            assert!(matches!(
                out_h,
                ConfigUpdateOutcome::InDoubt { seqno: 2, .. }
            ));
            assert!(single.replicas[0].ab.is_none());
            assert_eq!(single.seqno(), 1);
            assert_eq!(single.next_seqno(), 3);

            h0.set_fail_flush(Some(DevError::Io {
                errno: 5,
                transient: true,
            }));
            let out_h3 = single
                .update_reporting_failed(|doc| doc.array_name = pool_name("host-v3"))
                .await;
            assert!(matches!(out_h3, ConfigUpdateOutcome::Aborted { .. }));
            h0.set_fail_flush(None);

            let agreed_h = ConfigMirror::read_agree(
                vec![(h0.clone(), ReplicaId::Host(0))],
                Some(&host_meta.array_guid),
            )
            .await
            .unwrap();
            assert_eq!(
                agreed_h.seqno(),
                2,
                "interrupted S+2 on single-host mirror must NOT revert Committed(S+1) to S"
            );
            assert_eq!(agreed_h.current().array_name, "host-v2");

            // (c) Partial Committed (d0 durable, d1 transient Phase-2 flush EIO):
            // d1.ab is invalidated, so interrupted S+2 does not clobber Committed(2)
            // on d1 and read_agree cleanly adopts Committed(2).
            let mut two_disk_meta = m.clone();
            two_disk_meta.members[2].meta_part_uuid = None;
            let p0 = cfg_dev();
            let p1 = cfg_dev();
            let mut partial = ConfigMirror::format(
                vec![(p0.clone(), meta_id(1)), (p1.clone(), meta_id(2))],
                two_disk_meta.clone(),
            )
            .await
            .unwrap();
            p1.set_fail_flush_after(
                1,
                DevError::Io {
                    errno: 5,
                    transient: true,
                },
            );
            let out_c = partial
                .update_reporting_failed(|doc| doc.array_name = pool_name("partial-v2"))
                .await;
            assert!(matches!(
                out_c,
                ConfigUpdateOutcome::Committed {
                    seqno: 2,
                    durable_replicas: 1,
                    ref failed,
                    ..
                } if failed.len() == 1
                    && failed[0].0 == Some(FailedReplica { index: 1, id: meta_id(2) })
            ));
            assert!(partial.replicas[1].ab.is_none());
            p1.set_fail_flush(Some(DevError::Io {
                errno: 5,
                transient: true,
            }));
            let out_c3 = partial
                .update_reporting_failed(|doc| doc.array_name = pool_name("partial-v3"))
                .await;
            assert!(matches!(out_c3, ConfigUpdateOutcome::Aborted { .. }));
            p1.set_fail_flush(None);
            let agreed_c = ConfigMirror::read_agree(
                vec![(p0.clone(), meta_id(1)), (p1.clone(), meta_id(2))],
                Some(&two_disk_meta.array_guid),
            )
            .await
            .unwrap();
            assert_eq!(agreed_c.seqno(), 2);
            assert_eq!(agreed_c.current().array_name, "partial-v2");

            // (d) D5 hygiene: transient lazy-probe read error does NOT burn next_seqno.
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
            assert_eq!(
                probe_mirror.next_seqno(),
                before_next,
                "lazy-probe failure before Phase 1 must not burn next_seqno"
            );
            fresh.fail_read.set(None);
        });
    }

    #[test]
    fn lazy_probe_tentative_slot_failed_replica_and_max_epoch_overflow() {
        block_on(async {
            let m = meta();
            let eio = DevError::Io {
                errno: 5,
                transient: true,
            };

            // 1. Tentative-only slot in slot `t` must target `1 - t` without clobbering `t`.
            for t_slot in [0u8, 1u8] {
                let d0 = cfg_dev();
                let mut mirror = ConfigMirror::format(vec![(d0.clone(), meta_id(1))], m.clone())
                    .await
                    .unwrap();
                let d1 = cfg_dev();
                write_slot(&d1, t_slot, 1, 5, CommitPhase::Tentative, Hash128::ZERO, &m)
                    .await
                    .unwrap();
                mirror.push_replica(d1.clone(), meta_id(2));
                assert!(mirror.replicas[1].ab.is_none());

                let out = mirror
                    .update_reporting_failed(|doc| doc.array_name = pool_name("tent-target"))
                    .await;
                assert!(matches!(
                    out,
                    ConfigUpdateOutcome::Committed {
                        seqno: 2,
                        durable_replicas: 2,
                        ref failed,
                        ..
                    } if failed.is_empty()
                ));
                let slots = read_both_slots(&d1, Some(&m.array_guid)).await.unwrap();
                let kept = slots[t_slot as usize]
                    .as_ref()
                    .expect("tentative slot kept");
                assert_eq!(kept.phase, CommitPhase::Tentative);
                assert_eq!(kept.epoch, 5);
                let written = slots[(1 - t_slot) as usize]
                    .as_ref()
                    .expect("opposite slot written");
                assert_eq!(written.phase, CommitPhase::Committed);
                assert_eq!(written.seqno, 2);
                assert_eq!(written.meta.array_name, "tent-target");
            }

            // 2. Lazy-probe read_both_slots error reports exact Some(FailedReplica) and preserves next_seqno.
            let d0 = cfg_dev();
            let mut mirror = ConfigMirror::format(vec![(d0, meta_id(1))], m.clone())
                .await
                .unwrap();
            let bad = cfg_dev();
            bad.fail_read.set(Some(eio));
            mirror.push_replica(bad, meta_id(2));
            let next_before = mirror.next_seqno();
            let out = mirror
                .update_reporting_failed(|doc| doc.array_name = pool_name("probe-err"))
                .await;
            assert!(
                matches!(
                    out,
                    ConfigUpdateOutcome::Aborted { ref failed }
                        if failed.len() == 1
                            && failed[0].0 == Some(FailedReplica { index: 1, id: meta_id(2) })
                            && matches!(failed[0].1, ConfigStoreError::Dev(e) if e == eio)
                ),
                "expected Aborted with FailedReplica(1) and {eio:?}, got {out:?}"
            );
            assert_eq!(mirror.next_seqno(), next_before);

            // 3. Post-probe max_probed_epoch overflow aborts with CounterOverflow and preserves next_seqno.
            let d0 = cfg_dev();
            let mut mirror = ConfigMirror::format(vec![(d0, meta_id(1))], m.clone())
                .await
                .unwrap();
            let high_ep = cfg_dev();
            // Two replicas require 4 epochs; u64::MAX - 2 + 4 overflows.
            write_slot(
                &high_ep,
                0,
                1,
                u64::MAX - 2,
                CommitPhase::Committed,
                Hash128::ZERO,
                &m,
            )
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
    fn is_valid_ancestor_empty_lineage_and_gap_contract() {
        let m = meta();
        let make_page =
            |seqno: u64, payload_hash: Hash128, parent_hash: Hash128| DecodedConfigPage {
                seqno,
                epoch: seqno,
                phase: CommitPhase::Committed,
                payload_hash,
                parent_hash,
                meta: m.clone(),
            };
        let h_a = Hash128([0xAA; 16]);
        let h_b = Hash128([0xBB; 16]);
        let h_wrong = Hash128([0xCC; 16]);

        // Adjacent seqno with empty lineage checks `older.payload_hash == newer.parent_hash`.
        let older = make_page(4, h_a, Hash128::ZERO);
        let newer_ok = make_page(5, h_b, h_a);
        let newer_bad = make_page(5, h_b, h_wrong);
        assert!(is_valid_ancestor(&newer_ok, &older));
        assert!(!is_valid_ancestor(&newer_bad, &older));

        // Gap > 1 with empty lineage intentionally accepts (`true`) because single parent_hash
        // cannot prove or disprove non-adjacent ancestry.
        let newer_gap = make_page(6, h_b, h_wrong);
        assert!(is_valid_ancestor(&newer_gap, &older));
    }
}
