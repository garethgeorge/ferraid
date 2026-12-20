//! The unified 2PC mirrored config store over `8 KiB` [`BlockDev`] replicas.
//!
//! Every config replica — whether a GPT Partition 2 (`ReplicaOrigin::Disk`) or
//! a host `config.img` (`ReplicaOrigin::Host`) — stores the exact same two-page
//! A/B slot layout:
//!
//! ```text
//! Page 0 (Slot A): SealedPage<ConfigPage> (4080 B body + 16 B XXH3-128)
//! Page 1 (Slot B): SealedPage<ConfigPage> (4080 B body + 16 B XXH3-128)
//! ```
//!
//! # Two-Phase Commit & A/B Slot Discipline
//!
//! Single writer (the daemon). Every `update()` tracks each replica's [`AbPair`]
//! (`live_slot`, `epoch`) and writes the next version into `1 - live_slot`,
//! never clobbering the prior committed slot:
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
//! - Uncommitted `Tentative(S+1)` with all config-bearing `Ok` members of
//!   `meta_S` present (`has_config == true`) is cleanly discarded back to
//!   `Committed(S)`, and `roll_forward()` scrubs any lingering `Tentative` slot
//!   by overwriting it with `Committed(S)`.
//! - Uncommitted `Tentative(S+1)` when a config-bearing member of `meta_S` is
//!   absent is rolled forward to `Committed(S+1)` (monotone against a vanished
//!   peer that may have flipped in Phase 2).
//! - Two disk replicas diverging at equal `Committed` `seqno` -> `Diverged`.
//! - Cross-`seqno` lineage forks -> `LineageDiverged`.
//! - Disk replicas are always authoritative over divergent `Host` replicas.

use std::cell::{Cell, RefCell};

use crate::blockdev::{AlignedBuf, BlockDev, DevError};
use crate::format::ab_pair::AbPair;
pub use crate::format::config_page::{
    CONFIG_MIN_BYTES, CommitPhase, ConfigPage, ConfigPayload, DecodedConfigPage,
    canonical_meta_hash,
};
use crate::format::sealed::{PAGE_SIZE, SealedPage};
use crate::meta::{
    ArrayMeta, Hash128, LineageEntry, MAX_LINEAGE_ENTRIES, MemberState, MetaError, PoolGuid,
};

/// Whether a config replica lives on a member disk's GPT Partition 2 or on
/// host storage (`config.img`). Disk replicas are authoritative over host
/// replicas on divergence.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReplicaOrigin {
    Disk,
    Host,
}

/// Identifies which replica in a [`ConfigMirror`] failed during I/O.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FailedReplica {
    pub index: usize,
    pub origin: ReplicaOrigin,
}

/// Errors from the config store. A torn/invalid SLOT is never an error —
/// readers fall back; these are real faults.
#[derive(Debug)]
pub enum ConfigStoreError {
    /// Device IO failed.
    Dev(DevError),
    /// The document failed [`ArrayMeta::validate`] before a write.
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

/// Read and strictly verify both slots (`Page 0` = Slot A, `Page 1` = Slot B)
/// of one 8 KiB config device. Invalid/blank/torn slots return `None` in their
/// slot position; device IO errors propagate.
pub async fn read_both_slots<D: BlockDev>(
    dev: &D,
    expect_guid: Option<&PoolGuid>,
) -> Result<[Option<DecodedConfigPage>; 2], ConfigStoreError> {
    let [raw0, raw1] = AbPair::read_slots::<ConfigPage, D>(dev, 0, 1).await?;
    Ok([
        raw0.and_then(|p| p.decode_and_verify(expect_guid).ok()),
        raw1.and_then(|p| p.decode_and_verify(expect_guid).ok()),
    ])
}

/// Read the best valid slot on one 8 KiB config device, preferring `Committed`
/// over `Tentative` (and highest `(seqno, epoch)` within each phase), returning
/// both the decoded document and the slot index (`0` or `1`).
pub async fn read_best_with_slot<D: BlockDev>(
    dev: &D,
    expect_guid: Option<&PoolGuid>,
) -> Result<Option<(DecodedConfigPage, u8)>, ConfigStoreError> {
    let slots = read_both_slots(dev, expect_guid).await?;
    let mut best: Option<(DecodedConfigPage, u8)> = None;
    for (slot, doc_opt) in slots.into_iter().enumerate() {
        let Some(doc) = doc_opt else { continue };
        if best
            .as_ref()
            .is_none_or(|(b, _)| (doc.phase, doc.seqno, doc.epoch) > (b.phase, b.seqno, b.epoch))
        {
            best = Some((doc, slot as u8));
        }
    }
    Ok(best)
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
    let mut buf = AlignedBuf::new(PAGE_SIZE);
    SealedPage::seal_into(&page, &mut buf);
    let off = (slot as u64) * PAGE_SIZE as u64;
    dev.write_at(off, &buf).await?;
    dev.flush().await?;
    Ok(())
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

/// Record the most actionable Phase-2 error across replicas: prefer a fatal
/// disk error (so callers like `ConfigManager` drop the dead disk immediately),
/// then a fatal host error, otherwise preserve the first error encountered.
#[cfg_attr(feature = "canary-2pc-skip-prepare", allow(dead_code))]
fn record_phase2_error(
    slot: &mut Option<(Option<FailedReplica>, ConfigStoreError)>,
    replica: Option<FailedReplica>,
    err: ConfigStoreError,
) {
    fn rank(rep: Option<FailedReplica>, err: &ConfigStoreError) -> u8 {
        match (rep, err) {
            (
                Some(FailedReplica {
                    origin: ReplicaOrigin::Disk,
                    ..
                }),
                ConfigStoreError::Dev(de),
            ) if de.is_fatal() => 3,
            (
                Some(FailedReplica {
                    origin: ReplicaOrigin::Host,
                    ..
                }),
                ConfigStoreError::Dev(de),
            ) if de.is_fatal() => 2,
            _ => 1,
        }
    }
    let next_rank = rank(replica, &err);
    let replace = match slot {
        None => true,
        Some((prev_rep, prev_err)) => next_rank > rank(*prev_rep, prev_err),
    };
    if replace {
        *slot = Some((replica, err));
    }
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
    /// all config-bearing members of `meta_S` were present with zero `Committed(S+1)`.
    pub tentative_discarded: bool,
    /// True if an in-flight `Tentative` update was rolled forward to `Committed`
    /// because at least one config-bearing member of `meta_S` was absent.
    pub tentative_rolled_forward: bool,
}

/// One config replica managed by [`ConfigMirror`].
struct ConfigReplica<D: BlockDev> {
    dev: D,
    origin: ReplicaOrigin,
    ab: Cell<Option<AbPair>>,
    tentative_slot: Cell<Option<u8>>,
    needs_commit: Cell<bool>,
    needs_scrub_tentative: Cell<bool>,
}

impl<D: BlockDev> ConfigReplica<D> {
    fn new(dev: D, origin: ReplicaOrigin) -> Self {
        Self {
            dev,
            origin,
            ab: Cell::new(None),
            tentative_slot: Cell::new(None),
            needs_commit: Cell::new(false),
            needs_scrub_tentative: Cell::new(false),
        }
    }

    /// Cached A/B pair tracking the live committed slot, if probed.
    #[cfg(test)]
    fn ab(&self) -> Option<AbPair> {
        self.ab.get()
    }
}

#[derive(Debug, Clone, Copy, Default)]
struct PendingRollForward {
    tentative_discarded: bool,
    tentative_rolled_forward: bool,
}

struct MirrorMetaState {
    pending: PendingRollForward,
    seqno: u64,
    committed_hash: Hash128,
    parent_hash: Hash128,
    #[cfg_attr(feature = "canary-config-reuse-seqno", allow(dead_code))]
    next_seqno: u64,
    next_epoch: u64,
    current: ArrayMeta,
}

/// Pick the highest-epoch replica matching `origin` at `seqno`, returning
/// `Err(Diverged { seqno })` if any two matching replicas at `seqno` hold
/// different content.
fn pick_agreed(
    docs: &[Option<(DecodedConfigPage, u8)>],
    origins: &[ReplicaOrigin],
    want_origin: ReplicaOrigin,
    seqno: u64,
) -> Result<Option<DecodedConfigPage>, ConfigStoreError> {
    let winner = docs
        .iter()
        .zip(origins.iter())
        .filter(|&(_, &o)| o == want_origin)
        .filter_map(|(opt, _)| opt.as_ref())
        .filter(|(d, _)| d.seqno == seqno)
        .map(|(d, _)| d)
        .max_by_key(|d| d.epoch)
        .cloned();
    if let Some(ref w) = winner {
        for (opt, &o) in docs.iter().zip(origins.iter()) {
            if o == want_origin
                && let Some((d, _)) = opt
                && d.seqno == seqno
                && d.meta != w.meta
            {
                return Err(ConfigStoreError::Diverged { seqno });
            }
        }
    }
    Ok(winner)
}

/// Number of config-bearing member disks declared `MemberState::Ok` in `meta`.
fn expected_disk_replicas(meta: &ArrayMeta) -> usize {
    meta.members
        .iter()
        .filter(|m| m.state == MemberState::Ok && m.has_config())
        .count()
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

/// The unified 2PC mirrored-config protocol over `Vec<ConfigReplica<D>>`.
/// Every method is an admin-path operation (never on the hot data IO path).
pub struct ConfigMirror<D: BlockDev> {
    replicas: Vec<ConfigReplica<D>>,
    state: RefCell<MirrorMetaState>,
}

impl<D: BlockDev> ConfigMirror<D> {
    fn alloc_epoch(&self) -> Result<u64, ConfigStoreError> {
        let mut st = self.state.borrow_mut();
        let next = st
            .next_epoch
            .checked_add(1)
            .ok_or(ConfigStoreError::CounterOverflow)?;
        st.next_epoch = next;
        Ok(next)
    }

    /// Format-time: initialize both A/B slots (`Page 0` at `epoch = 1`, `Page 1`
    /// at `epoch = 2`, `seqno = 1`, `Committed`, `parent_hash = ZERO`) and flush
    /// on every replica (`Disk` replicas first, then `Host` replicas).
    pub async fn format(
        replicas: Vec<(D, ReplicaOrigin)>,
        initial: ArrayMeta,
    ) -> Result<Self, ConfigStoreError> {
        if replicas.is_empty() {
            return Err(ConfigStoreError::NoValidConfig);
        }
        let payload = ConfigPayload::try_from_meta(&initial).map_err(ConfigStoreError::Invalid)?;
        let payload_hash = payload.hash();

        let mut mirror_replicas: Vec<ConfigReplica<D>> = replicas
            .into_iter()
            .map(|(dev, origin)| ConfigReplica::new(dev, origin))
            .collect();

        for pass_origin in [ReplicaOrigin::Disk, ReplicaOrigin::Host] {
            for rep in mirror_replicas.iter().filter(|r| r.origin == pass_origin) {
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
                rep.ab.set(Some(pair));
            }
        }

        // Normalize `replicas` handles' `ab` already populated above.
        for r in &mut mirror_replicas {
            debug_assert!(r.ab.get().is_some());
        }

        Ok(Self {
            replicas: mirror_replicas,
            state: RefCell::new(MirrorMetaState {
                pending: PendingRollForward::default(),
                seqno: 1,
                committed_hash: payload_hash,
                parent_hash: Hash128::ZERO,
                next_seqno: 2,
                next_epoch: 2,
                current: initial,
            }),
        })
    }

    /// Phase 1 of assembly (strictly READ-ONLY): read both pages `[0, 1]` of
    /// every replica and deterministically resolve 2PC phase & lineage agreement.
    ///
    /// Always disk-authoritative when disk replicas exist; host-consensus when
    /// no disk replicas are present. Issues ZERO writes so callers can inspect
    /// the agreed config and prune `Failed`/ejected replicas (via
    /// [`Self::retain_replicas`]) before calling [`Self::roll_forward`].
    pub async fn read_agree(
        replicas: Vec<(D, ReplicaOrigin)>,
        expect_guid: Option<&PoolGuid>,
    ) -> Result<Self, ConfigStoreError> {
        if replicas.is_empty() {
            return Err(ConfigStoreError::NoValidConfig);
        }

        let has_any_disk = replicas.iter().any(|(_, o)| *o == ReplicaOrigin::Disk);
        let host_count = replicas
            .iter()
            .filter(|(_, o)| *o == ReplicaOrigin::Host)
            .count();
        let origins: Vec<ReplicaOrigin> = replicas.iter().map(|(_, o)| *o).collect();

        let mut raw_slots: Vec<[Option<DecodedConfigPage>; 2]> = Vec::with_capacity(replicas.len());
        let mut best_committed: Vec<Option<(DecodedConfigPage, u8)>> =
            Vec::with_capacity(replicas.len());
        let mut higher_tentative: Vec<Option<(DecodedConfigPage, u8)>> =
            Vec::with_capacity(replicas.len());
        let mut host_read_errored = vec![false; replicas.len()];
        let mut max_epoch: u64 = 0;
        let mut max_observed_seqno: u64 = 0;

        for (idx, (dev, origin)) in replicas.iter().enumerate() {
            let slots = match read_both_slots(dev, expect_guid).await {
                Ok(s) => s,
                Err(ConfigStoreError::Dev(e))
                    if *origin == ReplicaOrigin::Host && (has_any_disk || host_count > 1) =>
                {
                    log::warn!(
                        "host config replica #{idx} read failed ({e}); treating as unreadable \
                         and marking for roll-forward"
                    );
                    host_read_errored[idx] = true;
                    [None, None]
                }
                Err(e) => return Err(e),
            };

            let mut best_c: Option<(DecodedConfigPage, u8)> = None;
            let mut best_t: Option<(DecodedConfigPage, u8)> = None;
            for (slot_idx, doc_opt) in slots.iter().enumerate() {
                let Some(doc) = doc_opt else { continue };
                max_epoch = max_epoch.max(doc.epoch);
                max_observed_seqno = max_observed_seqno.max(doc.seqno);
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

            let ht = match (&best_c, best_t) {
                (Some((c, _)), Some((t, ts))) if t.seqno > c.seqno => Some((t, ts)),
                (None, Some((t, ts))) => Some((t, ts)),
                _ => None,
            };

            raw_slots.push(slots);
            best_committed.push(best_c);
            higher_tentative.push(ht);
        }

        // ---- Step 1: Highest Committed replica ----
        let max_disk_c_seq = best_committed
            .iter()
            .zip(&origins)
            .filter(|&(_, &o)| o == ReplicaOrigin::Disk)
            .filter_map(|(opt, _)| opt.as_ref().map(|(d, _)| d.seqno))
            .max();
        let max_host_c_seq = best_committed
            .iter()
            .zip(&origins)
            .filter(|&(_, &o)| o == ReplicaOrigin::Host)
            .filter_map(|(opt, _)| opt.as_ref().map(|(d, _)| d.seqno))
            .max();
        let max_c_seq = [max_disk_c_seq, max_host_c_seq].into_iter().flatten().max();

        let mut force_repropagate_host = vec![false; replicas.len()];
        let mut pending = PendingRollForward::default();

        let adopted: DecodedConfigPage = if let Some(c_seq) = max_c_seq {
            let disk_winner = pick_agreed(&best_committed, &origins, ReplicaOrigin::Disk, c_seq)?;

            let (best_comm, best_is_host) = if let Some(dw) = disk_winner {
                for (j, (opt, &o)) in best_committed.iter().zip(&origins).enumerate() {
                    if o == ReplicaOrigin::Host
                        && let Some((hc, _)) = opt
                        && hc.seqno == c_seq
                        && hc.meta != dw.meta
                    {
                        log::error!(
                            "host config replica #{j} diverges from member disk at seqno {c_seq}; \
                             trusting member disk and overwriting host replica on roll-forward"
                        );
                        force_repropagate_host[j] = true;
                    }
                }
                (dw, false)
            } else {
                let hw = pick_agreed(&best_committed, &origins, ReplicaOrigin::Host, c_seq)?
                    .expect("max_c_seq was Some from hosts");
                (hw, true)
            };

            // Cross-seqno lineage fork check for EVERY present Committed(seq < c_seq).
            for (j, (opt, &o)) in best_committed.iter().zip(&origins).enumerate() {
                let Some((older, _)) = opt else { continue };
                if older.seqno < c_seq && !is_valid_ancestor(&best_comm, older) {
                    match o {
                        ReplicaOrigin::Disk => {
                            return Err(ConfigStoreError::LineageDiverged {
                                older_seq: older.seqno,
                                newer_seq: c_seq,
                            });
                        }
                        ReplicaOrigin::Host => {
                            if !best_is_host {
                                log::warn!(
                                    "host config replica #{j} at seqno {} diverged from member \
                                     disk lineage at seqno {c_seq}; member disk wins and will \
                                     overwrite host replica on roll-forward",
                                    older.seqno
                                );
                                force_repropagate_host[j] = true;
                            } else {
                                return Err(ConfigStoreError::LineageDiverged {
                                    older_seq: older.seqno,
                                    newer_seq: c_seq,
                                });
                            }
                        }
                    }
                }
            }

            // ---- Step 2: Evaluate Tentative strictly newer than c_seq ----
            let max_disk_t_seq = higher_tentative
                .iter()
                .zip(&origins)
                .filter(|&(_, &o)| o == ReplicaOrigin::Disk)
                .filter_map(|(opt, _)| opt.as_ref().map(|(t, _)| t))
                .filter(|t| t.seqno > c_seq)
                .map(|t| t.seqno)
                .max();
            let max_host_t_seq = higher_tentative
                .iter()
                .zip(&origins)
                .filter(|&(_, &o)| o == ReplicaOrigin::Host)
                .filter_map(|(opt, _)| opt.as_ref().map(|(t, _)| t))
                .filter(|t| t.seqno > c_seq)
                .map(|t| t.seqno)
                .max();
            let max_t_seq = [max_disk_t_seq, max_host_t_seq].into_iter().flatten().max();

            if let Some(t_seq) = max_t_seq {
                let disk_t_winner =
                    pick_agreed(&higher_tentative, &origins, ReplicaOrigin::Disk, t_seq)?;
                let best_tentative = match disk_t_winner {
                    Some(dtw) => dtw,
                    None => pick_agreed(&higher_tentative, &origins, ReplicaOrigin::Host, t_seq)?
                        .expect("max_t_seq was Some from hosts"),
                };

                let expected_disks = expected_disk_replicas(&best_comm.meta);
                let all_members_of_s_present = if expected_disks > 0 {
                    let present_at_committed = best_committed
                        .iter()
                        .zip(&origins)
                        .filter(|&(opt, &o)| {
                            o == ReplicaOrigin::Disk
                                && opt.as_ref().is_some_and(|(d, _)| {
                                    d.seqno == c_seq && d.meta == best_comm.meta
                                })
                        })
                        .count();
                    present_at_committed >= expected_disks
                } else {
                    let hosts_at_committed = best_committed
                        .iter()
                        .zip(&origins)
                        .filter(|&(opt, &o)| {
                            o == ReplicaOrigin::Host
                                && opt.as_ref().is_some_and(|(d, _)| {
                                    d.seqno == c_seq && d.meta == best_comm.meta
                                })
                        })
                        .count();
                    hosts_at_committed >= host_count
                };

                if all_members_of_s_present {
                    pending.tentative_discarded = true;
                    best_comm
                } else if !is_valid_ancestor(&best_tentative, &best_comm) {
                    if max_disk_t_seq == Some(t_seq) {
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
            let max_disk_t_seq = higher_tentative
                .iter()
                .zip(&origins)
                .filter(|&(_, &o)| o == ReplicaOrigin::Disk)
                .filter_map(|(opt, _)| opt.as_ref().map(|(t, _)| t.seqno))
                .max();
            let max_host_t_seq = higher_tentative
                .iter()
                .zip(&origins)
                .filter(|&(_, &o)| o == ReplicaOrigin::Host)
                .filter_map(|(opt, _)| opt.as_ref().map(|(t, _)| t.seqno))
                .max();
            let max_t_seq = [max_disk_t_seq, max_host_t_seq].into_iter().flatten().max();
            let Some(t_seq) = max_t_seq else {
                return Err(ConfigStoreError::NoValidConfig);
            };
            let disk_t_winner =
                pick_agreed(&higher_tentative, &origins, ReplicaOrigin::Disk, t_seq)?;
            pending.tentative_rolled_forward = true;
            match disk_t_winner {
                Some(dtw) => dtw,
                None => pick_agreed(&higher_tentative, &origins, ReplicaOrigin::Host, t_seq)?
                    .expect("max_t_seq was Some from hosts"),
            }
        };

        // Counter-overflow guards (never wrap or panic).
        let next_seqno = max_observed_seqno
            .checked_add(1)
            .ok_or(ConfigStoreError::CounterOverflow)?;
        if max_epoch.checked_add(1).is_none() {
            return Err(ConfigStoreError::CounterOverflow);
        }

        let adopted_seqno = adopted.seqno;
        let mirror_replicas: Vec<ConfigReplica<D>> = replicas
            .into_iter()
            .enumerate()
            .map(|(idx, (dev, origin))| {
                let needs_commit = host_read_errored[idx]
                    || force_repropagate_host[idx]
                    || best_committed[idx]
                        .as_ref()
                        .is_none_or(|(c, _)| c.seqno < adopted_seqno || c.meta != adopted.meta);
                let needs_scrub_tentative = !needs_commit
                    && best_committed[idx].as_ref().is_some_and(|(_, c_slot)| {
                        raw_slots[idx][1 - *c_slot as usize]
                            .as_ref()
                            .is_some_and(|other| other.phase == CommitPhase::Tentative)
                    });
                let ab = best_committed[idx]
                    .as_ref()
                    .map(|(c, c_slot)| AbPair::new(0, 1, *c_slot, c.epoch));
                let tentative_slot = if best_committed[idx].is_none() {
                    higher_tentative[idx].as_ref().map(|(_, s)| *s)
                } else {
                    None
                };

                ConfigReplica {
                    dev,
                    origin,
                    ab: Cell::new(ab),
                    tentative_slot: Cell::new(tentative_slot),
                    needs_commit: Cell::new(needs_commit),
                    needs_scrub_tentative: Cell::new(needs_scrub_tentative),
                }
            })
            .collect();

        Ok(Self {
            replicas: mirror_replicas,
            state: RefCell::new(MirrorMetaState {
                pending,
                seqno: adopted_seqno,
                committed_hash: adopted.payload_hash,
                parent_hash: adopted.parent_hash,
                next_seqno,
                next_epoch: max_epoch,
                current: adopted.meta,
            }),
        })
    }

    /// Assembly-time agreement: convenience wrapper over
    /// [`Self::read_agree`] + [`Self::roll_forward`].
    pub async fn assemble(
        replicas: Vec<(D, ReplicaOrigin)>,
        expect_guid: Option<&PoolGuid>,
    ) -> Result<(Self, AssembleReport), ConfigStoreError> {
        let mirror = Self::read_agree(replicas, expect_guid).await?;
        let report = mirror.roll_forward().await?;
        Ok((mirror, report))
    }

    /// Filter the mirror's replica list in place by index, preserving each
    /// retained replica's cached [`AbPair`] and roll-forward flags.
    pub fn retain_replicas(&mut self, mut keep: impl FnMut(usize) -> bool) {
        let mut idx = 0usize;
        self.replicas.retain(|_| {
            let k = keep(idx);
            idx += 1;
            k
        });
    }

    /// Append a replica to the mirror set without disturbing existing replicas'
    /// cached [`AbPair`] states. Its live slot is probed lazily on the next write.
    pub fn push_replica(&mut self, dev: D, origin: ReplicaOrigin) {
        self.replicas.push(ConfigReplica::new(dev, origin));
    }

    /// Transform every replica's backing device handle (e.g. upgrading cold
    /// `FileDev` handles to `UringDev` after read-only assembly) while
    /// preserving replica order, [`ReplicaOrigin`], cached [`AbPair`] state,
    /// roll-forward flags, and [`ArrayMeta`] state.
    pub fn try_map_devs<D2, E, F>(self, mut f: F) -> Result<ConfigMirror<D2>, E>
    where
        D2: BlockDev,
        F: FnMut(D) -> Result<D2, E>,
    {
        let mut replicas = Vec::with_capacity(self.replicas.len());
        for rep in self.replicas {
            let dev = f(rep.dev)?;
            replicas.push(ConfigReplica {
                dev,
                origin: rep.origin,
                ab: rep.ab,
                tentative_slot: rep.tentative_slot,
                needs_commit: rep.needs_commit,
                needs_scrub_tentative: rep.needs_scrub_tentative,
            });
        }
        Ok(ConfigMirror {
            replicas,
            state: self.state,
        })
    }

    /// Replace the mirror's active replica set (unknown slot caches are probed
    /// lazily before their next write).
    pub fn set_replicas(&mut self, replicas: Vec<(D, ReplicaOrigin)>) {
        self.replicas = replicas
            .into_iter()
            .map(|(dev, origin)| ConfigReplica::new(dev, origin))
            .collect();
    }

    /// Read-only view over all active replicas (`(&D, ReplicaOrigin)`).
    pub fn replicas(&self) -> impl Iterator<Item = (&D, ReplicaOrigin)> {
        self.replicas.iter().map(|r| (&r.dev, r.origin))
    }

    /// Number of active `Disk` replicas in this mirror set.
    pub fn disk_count(&self) -> usize {
        self.replicas
            .iter()
            .filter(|r| r.origin == ReplicaOrigin::Disk)
            .count()
    }

    /// Number of active `Host` replicas in this mirror set.
    pub fn host_count(&self) -> usize {
        self.replicas
            .iter()
            .filter(|r| r.origin == ReplicaOrigin::Host)
            .count()
    }

    /// Total active replicas across member disks and host files.
    pub fn total_replicas(&self) -> usize {
        self.replicas.len()
    }

    /// Phase 2 of assembly: roll the agreed `Committed` document forward onto
    /// every stale/uninitialized replica (disks first, then hosts) and scrub
    /// any lingering discarded `Tentative` slot.
    pub async fn roll_forward(&self) -> Result<AssembleReport, ConfigStoreError> {
        self.roll_forward_reporting_failed()
            .await
            .map_err(|(_, err)| err)
    }

    /// Like [`Self::roll_forward`], but on a replica I/O failure reports which
    /// replica (`FailedReplica { index, origin }`) failed so callers can drop a
    /// degraded host replica and retry across surviving peers.
    pub async fn roll_forward_reporting_failed(
        &self,
    ) -> Result<AssembleReport, (Option<FailedReplica>, ConfigStoreError)> {
        let (adopted_seqno, adopted_parent, current_hash, meta, pending, needed_epochs) = {
            let st = self.state.borrow();
            let needed: u64 = self
                .replicas
                .iter()
                .map(|r| {
                    if r.needs_commit.get() {
                        if r.ab.get().is_some() { 1 } else { 2 }
                    } else if r.needs_scrub_tentative.get() {
                        1
                    } else {
                        0
                    }
                })
                .sum();
            if st.next_epoch.checked_add(needed).is_none() {
                return Err((None, ConfigStoreError::CounterOverflow));
            }
            (
                st.seqno,
                st.parent_hash,
                st.committed_hash,
                st.current.clone(),
                st.pending,
                needed,
            )
        };

        let encoded = if needed_epochs > 0 {
            let payload = ConfigPayload::try_from_meta(&meta)
                .map_err(|e| (None, ConfigStoreError::Invalid(e)))?;
            let phash = payload.hash();
            Some((payload, phash))
        } else {
            None
        };

        let mut repropagated = Vec::new();
        for pass_origin in [ReplicaOrigin::Disk, ReplicaOrigin::Host] {
            for (idx, rep) in self.replicas.iter().enumerate() {
                if rep.origin != pass_origin {
                    continue;
                }
                if rep.needs_commit.get() {
                    let (payload, phash) = encoded.as_ref().expect("encoded payload computed");
                    if let Some(ab) = rep.ab.get() {
                        let target_slot = 1 - ab.live_slot();
                        let epoch = self.alloc_epoch().map_err(|e| (None, e))?;
                        let page = ConfigPage::from_payload(
                            meta.array_guid,
                            adopted_seqno,
                            epoch,
                            CommitPhase::Committed,
                            adopted_parent,
                            *phash,
                            *payload,
                        );
                        let (_, res) = write_page_and_flush(&rep.dev, target_slot, &page).await;
                        res.map_err(|e| {
                            (
                                Some(FailedReplica {
                                    index: idx,
                                    origin: rep.origin,
                                }),
                                e,
                            )
                        })?;
                        rep.ab.set(Some(AbPair::new(0, 1, target_slot, epoch)));
                    } else {
                        // Zero readable `Committed` slots (new/corrupt/unreadable/sole-Tentative):
                        // populate both slots cleanly so no stale `Tentative` or corrupt page lingers.
                        let (first_slot, second_slot) =
                            rep.tentative_slot.get().map_or((0, 1), |ts| (1 - ts, ts));
                        for slot in [first_slot, second_slot] {
                            let epoch = self.alloc_epoch().map_err(|e| (None, e))?;
                            let page = ConfigPage::from_payload(
                                meta.array_guid,
                                adopted_seqno,
                                epoch,
                                CommitPhase::Committed,
                                adopted_parent,
                                *phash,
                                *payload,
                            );
                            let (_, res) = write_page_and_flush(&rep.dev, slot, &page).await;
                            res.map_err(|e| {
                                (
                                    Some(FailedReplica {
                                        index: idx,
                                        origin: rep.origin,
                                    }),
                                    e,
                                )
                            })?;
                            rep.ab.set(Some(AbPair::new(0, 1, slot, epoch)));
                        }
                    }
                    rep.tentative_slot.set(None);
                    rep.needs_commit.set(false);
                    rep.needs_scrub_tentative.set(false);
                    repropagated.push(idx);
                } else if rep.needs_scrub_tentative.get() {
                    let mut ab = rep
                        .ab
                        .get()
                        .expect("needs_scrub_tentative requires committed slot");
                    let target_slot = 1 - ab.live_slot();
                    let epoch = self.alloc_epoch().map_err(|e| (None, e))?;
                    let (payload, phash) = encoded.as_ref().expect("encoded payload computed");
                    let page = ConfigPage::from_payload(
                        meta.array_guid,
                        adopted_seqno,
                        epoch,
                        CommitPhase::Committed,
                        adopted_parent,
                        *phash,
                        *payload,
                    );
                    let (_, res) = write_page_and_flush(&rep.dev, target_slot, &page).await;
                    res.map_err(|e| {
                        (
                            Some(FailedReplica {
                                index: idx,
                                origin: rep.origin,
                            }),
                            e,
                        )
                    })?;
                    ab.commit_flip(target_slot, epoch);
                    rep.ab.set(Some(ab));
                    rep.tentative_slot.set(None);
                    rep.needs_scrub_tentative.set(false);
                }
            }
        }
        repropagated.sort_unstable();

        {
            let mut st = self.state.borrow_mut();
            if let Some((_, phash)) = encoded {
                st.committed_hash = phash;
            } else {
                st.committed_hash = current_hash;
            }
            st.pending.tentative_discarded = false;
            st.pending.tentative_rolled_forward = false;
        }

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
        self.state.borrow().current.clone()
    }

    /// The canonical XXH3-128 hash of the current committed document.
    pub fn committed_hash(&self) -> Hash128 {
        self.state.borrow().committed_hash
    }

    /// The current committed seqno.
    pub fn seqno(&self) -> u64 {
        self.state.borrow().seqno
    }

    /// Next monotonic seqno that will be allocated by [`Self::update`].
    pub fn next_seqno(&self) -> u64 {
        self.state.borrow().next_seqno
    }

    /// Two-phase committed update: apply `edit` to a copy, append lineage,
    /// validate, allocate a fresh monotonic `seqno`, execute Phase 1
    /// (`Tentative`), then Phase 2 (`Committed`), and commit in RAM.
    pub async fn update<F: FnOnce(&mut ArrayMeta)>(
        &self,
        edit: F,
    ) -> Result<u64, ConfigStoreError> {
        self.update_reporting_failed(edit)
            .await
            .map_err(|(_, err)| err)
    }

    /// Like [`Self::update`], but on a replica error also reports which replica
    /// failed so the caller can drop a dead peer from its fan-out and retry
    /// with a fresh monotonic seqno.
    pub async fn update_reporting_failed<F: FnOnce(&mut ArrayMeta)>(
        &self,
        edit: F,
    ) -> Result<u64, (Option<FailedReplica>, ConfigStoreError)> {
        if self.replicas.is_empty() {
            return Err((None, ConfigStoreError::NoValidConfig));
        }

        let (current_seqno, parent_hash, mut next, prev_lineage) = {
            let st = self.state.borrow();
            (
                st.seqno,
                st.committed_hash,
                st.current.clone(),
                st.current.lineage.clone(),
            )
        };
        edit(&mut next);

        // `ConfigMirror` owns the bounded lineage ring: preserve prior lineage
        // even if `edit` replaced `*m`, then append `(current_seqno, parent_hash)`.
        next.lineage = prev_lineage;
        push_lineage(&mut next.lineage, current_seqno, parent_hash);

        let payload = ConfigPayload::try_from_meta(&next)
            .map_err(|e| (None, ConfigStoreError::Invalid(e)))?;
        let payload_hash = payload.hash();

        let epochs_needed = (self.replicas.len() as u64)
            .checked_mul(2)
            .ok_or((None, ConfigStoreError::CounterOverflow))?;

        let seqno = {
            #[allow(unused_mut)]
            let mut st = self.state.borrow_mut();
            if st.next_epoch.checked_add(epochs_needed).is_none() {
                return Err((None, ConfigStoreError::CounterOverflow));
            }

            #[cfg(not(feature = "canary-config-reuse-seqno"))]
            let seqno = {
                let s = st.next_seqno;
                let next_after = s
                    .checked_add(1)
                    .ok_or((None, ConfigStoreError::CounterOverflow))?;
                st.next_seqno = next_after;
                s
            };
            #[cfg(feature = "canary-config-reuse-seqno")]
            let seqno = st
                .seqno
                .checked_add(1)
                .filter(|&s| s < u64::MAX)
                .ok_or((None, ConfigStoreError::CounterOverflow))?;
            seqno
        };

        // Resolve target slots (`1 - live_slot`), lazily probing any replica
        // whose cached `AbPair` is `None`.
        let mut target_slots = vec![0u8; self.replicas.len()];
        let mut max_probed_epoch = 0u64;
        for (i, rep) in self.replicas.iter().enumerate() {
            let target_slot = match rep.ab.get() {
                Some(ab) => {
                    max_probed_epoch = max_probed_epoch.max(ab.epoch());
                    1 - ab.live_slot()
                }
                None => {
                    let slots = read_both_slots(&rep.dev, Some(&next.array_guid))
                        .await
                        .map_err(|e| {
                            (
                                Some(FailedReplica {
                                    index: i,
                                    origin: rep.origin,
                                }),
                                e,
                            )
                        })?;
                    let mut best_c: Option<(DecodedConfigPage, u8)> = None;
                    let mut best_t: Option<(DecodedConfigPage, u8)> = None;
                    for (slot_idx, doc_opt) in slots.into_iter().enumerate() {
                        let Some(doc) = doc_opt else { continue };
                        max_probed_epoch = max_probed_epoch.max(doc.epoch);
                        let target = match doc.phase {
                            CommitPhase::Committed => &mut best_c,
                            CommitPhase::Tentative => &mut best_t,
                        };
                        if target
                            .as_ref()
                            .is_none_or(|(b, _)| (doc.seqno, doc.epoch) > (b.seqno, b.epoch))
                        {
                            *target = Some((doc, slot_idx as u8));
                        }
                    }
                    if let Some((c, c_slot)) = best_c {
                        rep.ab.set(Some(AbPair::new(0, 1, c_slot, c.epoch)));
                        1 - c_slot
                    } else if let Some((_, t_slot)) = best_t {
                        1 - t_slot
                    } else {
                        (seqno % 2) as u8
                    }
                }
            };
            target_slots[i] = target_slot;
        }

        {
            let mut st = self.state.borrow_mut();
            st.next_epoch = st.next_epoch.max(max_probed_epoch);
            if st.next_epoch.checked_add(epochs_needed).is_none() {
                return Err((None, ConfigStoreError::CounterOverflow));
            }
        }

        // ---- Phase 1: Prepare (`Tentative`) — Disks first, then Hosts ----
        #[cfg(not(feature = "canary-2pc-skip-prepare"))]
        for pass_origin in [ReplicaOrigin::Disk, ReplicaOrigin::Host] {
            for (i, rep) in self.replicas.iter().enumerate() {
                if rep.origin != pass_origin {
                    continue;
                }
                let epoch = self.alloc_epoch().map_err(|e| (None, e))?;
                let page = ConfigPage::from_payload(
                    next.array_guid,
                    seqno,
                    epoch,
                    CommitPhase::Tentative,
                    parent_hash,
                    payload_hash,
                    payload,
                );
                let (_, res) = write_page_and_flush(&rep.dev, target_slots[i], &page).await;
                res.map_err(|e| {
                    (
                        Some(FailedReplica {
                            index: i,
                            origin: rep.origin,
                        }),
                        e,
                    )
                })?;
            }
        }

        // ---- Phase 2: Commit (`Committed`) — Disks first, then Hosts ----
        let mut any_committed = false;
        let mut phase2_err: Option<(Option<FailedReplica>, ConfigStoreError)> = None;

        for pass_origin in [ReplicaOrigin::Disk, ReplicaOrigin::Host] {
            for (i, rep) in self.replicas.iter().enumerate() {
                if rep.origin != pass_origin {
                    continue;
                }
                let target_slot = target_slots[i];
                let epoch = match self.alloc_epoch() {
                    Ok(e) => e,
                    Err(e) => {
                        if cfg!(feature = "canary-2pc-skip-prepare") {
                            return Err((None, e));
                        }
                        record_phase2_error(&mut phase2_err, None, e);
                        break;
                    }
                };
                let page = ConfigPage::from_payload(
                    next.array_guid,
                    seqno,
                    epoch,
                    CommitPhase::Committed,
                    parent_hash,
                    payload_hash,
                    payload,
                );
                let (written, res) = write_page_and_flush(&rep.dev, target_slot, &page).await;

                #[cfg(feature = "canary-2pc-skip-prepare")]
                if let Err(e) = res {
                    return Err((
                        Some(FailedReplica {
                            index: i,
                            origin: rep.origin,
                        }),
                        e,
                    ));
                }

                any_committed |= written;
                match res {
                    Ok(()) => {
                        let pair = match rep.ab.get() {
                            Some(mut p) => {
                                p.commit_flip(target_slot, epoch);
                                p
                            }
                            None => AbPair::new(0, 1, target_slot, epoch),
                        };
                        rep.ab.set(Some(pair));
                    }
                    Err(e) => record_phase2_error(
                        &mut phase2_err,
                        Some(FailedReplica {
                            index: i,
                            origin: rep.origin,
                        }),
                        e,
                    ),
                }
            }
        }

        if any_committed || phase2_err.is_none() {
            let mut st = self.state.borrow_mut();
            st.seqno = seqno;
            st.committed_hash = payload_hash;
            st.parent_hash = parent_hash;
            st.current = next;
        }
        match phase2_err {
            Some(err) => Err(err),
            None => Ok(seqno),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::meta::{
        ARRAY_META_FORMAT_VERSION, ConfigPlacement, DEFAULT_IO_ALIGN, MemberMeta, PartUuid,
        PoolName,
    };
    use crate::parity::{DataSlot, ParityKind};
    use crate::test_support::{MemDev, block_on};

    fn pool_guid(seed: u8) -> PoolGuid {
        PoolGuid::from_bytes([seed; 16]).unwrap()
    }

    fn part_uuid(seed: u8) -> PartUuid {
        PartUuid::from_bytes([seed; 16]).unwrap()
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
            Some(part_uuid(seed.wrapping_add(0x80))),
        )
    }

    fn parity_member(seed: u8, kind: ParityKind) -> MemberMeta {
        MemberMeta::new_parity(
            part_uuid(seed),
            kind,
            MemberState::Ok,
            1 << 20,
            0,
            Some(part_uuid(seed.wrapping_add(0x80))),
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

            let mirror = ConfigMirror::format(
                vec![
                    (d0.clone(), ReplicaOrigin::Disk),
                    (d1.clone(), ReplicaOrigin::Disk),
                    (h0.clone(), ReplicaOrigin::Host),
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
            let err =
                ConfigMirror::read_agree(vec![(dev, ReplicaOrigin::Disk)], Some(&m.array_guid))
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
            let err =
                ConfigMirror::read_agree(vec![(dev, ReplicaOrigin::Disk)], Some(&m.array_guid))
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
            let mirror =
                ConfigMirror::read_agree(vec![(dev, ReplicaOrigin::Disk)], Some(&m.array_guid))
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
            let mirror = ConfigMirror::read_agree(
                vec![
                    (d0, ReplicaOrigin::Disk),
                    (d1, ReplicaOrigin::Disk),
                    (d2, ReplicaOrigin::Disk),
                ],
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
            let mirror = ConfigMirror::read_agree(
                vec![(d0, ReplicaOrigin::Disk), (d1, ReplicaOrigin::Disk)],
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
                vec![
                    (d0.clone(), ReplicaOrigin::Disk),
                    (d1.clone(), ReplicaOrigin::Disk),
                ],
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
            mirror.push_replica(d2.clone(), ReplicaOrigin::Disk);
            assert_eq!(mirror.disk_count(), 2);
            assert_eq!(mirror.replicas[0].ab().unwrap().live_slot(), 0);
            assert!(mirror.replicas[1].ab().is_none());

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

            let mirror = ConfigMirror::format(
                vec![
                    (d0.clone(), ReplicaOrigin::Disk),
                    (d1.clone(), ReplicaOrigin::Disk),
                    (d2.clone(), ReplicaOrigin::Disk),
                    (h0.clone(), ReplicaOrigin::Host),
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
                .await
                .unwrap_err();
            assert_eq!(
                res.0,
                Some(FailedReplica {
                    index: 3,
                    origin: ReplicaOrigin::Host,
                })
            );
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
                    (d0.clone(), ReplicaOrigin::Disk),
                    (d1.clone(), ReplicaOrigin::Disk),
                    (d2.clone(), ReplicaOrigin::Disk),
                    (h0.clone(), ReplicaOrigin::Host),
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

            let mirror = ConfigMirror::read_agree(
                vec![
                    (d0.clone(), ReplicaOrigin::Disk),
                    (d1.clone(), ReplicaOrigin::Disk),
                    (h0.clone(), ReplicaOrigin::Host),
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
                vec![
                    (d0, ReplicaOrigin::Disk),
                    (d1, ReplicaOrigin::Disk),
                    (h0, ReplicaOrigin::Host),
                ],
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
                    (d0, ReplicaOrigin::Disk),
                    (d1, ReplicaOrigin::Disk),
                    (h0.clone(), ReplicaOrigin::Host),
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
            let mirror = ConfigMirror::format(
                vec![
                    (h0.clone(), ReplicaOrigin::Host),
                    (h1.clone(), ReplicaOrigin::Host),
                    (h2.clone(), ReplicaOrigin::Host),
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
            let mirror = ConfigMirror::read_agree(
                vec![
                    (h0.clone(), ReplicaOrigin::Host),
                    (h1.clone(), ReplicaOrigin::Host),
                    (h2.clone(), ReplicaOrigin::Host),
                ],
                Some(&m.array_guid),
            )
            .await
            .unwrap();
            h0.fail_read.set(None);
            let report = mirror.roll_forward().await.unwrap();
            assert_eq!(report.repropagated, vec![0]);

            h0.fail_read.set(Some(DevError::Io {
                errno: 5,
                transient: false,
            }));
            let err = ConfigMirror::read_agree(
                vec![(h0.clone(), ReplicaOrigin::Host)],
                Some(&m.array_guid),
            )
            .await
            .err()
            .unwrap();
            assert!(matches!(err, ConfigStoreError::Dev(_)));
            h0.fail_read.set(None);

            // Phase-1 failure on Host(1) reports index 1 without advancing seqno.
            let mirror = ConfigMirror::read_agree(
                vec![
                    (h0.clone(), ReplicaOrigin::Host),
                    (h1.clone(), ReplicaOrigin::Host),
                    (h2.clone(), ReplicaOrigin::Host),
                ],
                Some(&m.array_guid),
            )
            .await
            .unwrap();
            h1.set_fail_write(Some(DevError::Io {
                errno: 5,
                transient: false,
            }));
            let err = mirror
                .update_reporting_failed(|doc| doc.array_name = pool_name("p1-fail"))
                .await
                .unwrap_err();
            assert_eq!(
                err.0,
                Some(FailedReplica {
                    index: 1,
                    origin: ReplicaOrigin::Host,
                })
            );
            assert_eq!(mirror.seqno(), 2);
            h1.set_fail_write(None);

            // Phase-2 failure on Host(2) burns seqno 3, commits seqno 4 on h0+h1, advances RAM seqno to 4.
            // Skip 1 flush so Phase 1 Tentative on h2 succeeds and Phase 2 Committed flush fails.
            let mut mirror = mirror;
            h2.set_fail_flush_after(
                1,
                DevError::Io {
                    errno: 5,
                    transient: false,
                },
            );
            let err = mirror
                .update_reporting_failed(|doc| doc.array_name = pool_name("p2-fail"))
                .await
                .unwrap_err();
            assert_eq!(
                err.0,
                Some(FailedReplica {
                    index: 2,
                    origin: ReplicaOrigin::Host,
                })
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
            let formatted = ConfigMirror::format(
                vec![
                    (d0.clone(), ReplicaOrigin::Disk),
                    (h0.clone(), ReplicaOrigin::Host),
                    (h1.clone(), ReplicaOrigin::Host),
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

            // Corrupt h1 so read_agree marks it needs_commit=true while d0 and h0 have cached AbPairs.
            h1.data.borrow_mut().fill(0);
            let mirror = ConfigMirror::read_agree(
                vec![
                    (d0.clone(), ReplicaOrigin::Disk),
                    (h0.clone(), ReplicaOrigin::Host),
                    (h1.clone(), ReplicaOrigin::Host),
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
            let orig_next_epoch = mirror.state.borrow().next_epoch;
            let orig_parent_hash = mirror.state.borrow().parent_hash;
            let orig_rep_state: Vec<_> = mirror
                .replicas
                .iter()
                .map(|r| {
                    (
                        r.origin,
                        r.ab.get().map(|p| (p.live_slot(), p.epoch())),
                        r.tentative_slot.get(),
                        r.needs_commit.get(),
                        r.needs_scrub_tentative.get(),
                    )
                })
                .collect();

            // Successful map preserves order, replica state, and MirrorMetaState.
            let mut next_tag = 10usize;
            let mapped = mirror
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
            assert_eq!(mapped.state.borrow().next_epoch, orig_next_epoch);
            assert_eq!(mapped.state.borrow().parent_hash, orig_parent_hash);
            let mapped_tags: Vec<_> = mapped.replicas.iter().map(|r| r.dev.tag).collect();
            assert_eq!(mapped_tags, vec![10, 11, 12]);
            let mapped_rep_state: Vec<_> = mapped
                .replicas
                .iter()
                .map(|r| {
                    (
                        r.origin,
                        r.ab.get().map(|p| (p.live_slot(), p.epoch())),
                        r.tentative_slot.get(),
                        r.needs_commit.get(),
                        r.needs_scrub_tentative.get(),
                    )
                })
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
}
