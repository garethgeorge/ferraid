//! The on-disk and host-mirrored config store: [`ArrayMeta`] persisted via a
//! 2-phase commit (`Tentative -> Committed`) across member-disk A/B config
//! slots and an optional pure [`HostConfigStore`] replica.
//!
//! # On-disk slot layout (one slot = a [`WindowedDev`] of `config_slot_bytes`)
//!
//! ```text
//! page 0    ConfigHeader SVP page: array_guid, seqno, blob_len, blob_hash,
//!           parent_hash, phase (Tentative=0 / Committed=1)
//! page 1..  raw canonical serde_json blob of the ArrayMeta, zero-padded to pages
//! ```
//!
//! Blob pages are deliberately NOT SVPs: the header's `blob_hash` (XXH3-128)
//! covers every blob byte, so a torn write anywhere in the slot (header or
//! blob) invalidates the WHOLE slot atomically and the reader falls back to
//! the other slot.
//!
//! # Two-Phase Commit & A/B Slot Discipline
//!
//! Single writer (the daemon). Every `update()` tracks each disk's last
//! committed `(committed_seqno, committed_slot)` and writes the next version
//! into `1 - committed_slot`, never clobbering a disk's prior committed slot:
//!
//! - **Phase 1 (Prepare / `Tentative`):** Write blob pages `1..` + `Tentative`
//!   header page `0` into `1 - committed_slot` and `flush()` on every active
//!   member disk, then `host.write_tentative()`. `committed_slot` remains
//!   completely untouched.
//! - **Phase 2 (Commit / `Committed`):** Only entered once EVERY active
//!   replica has durably flushed Phase 1. Overwrite ONLY page `0` of
//!   `target_slot` with `phase = Committed` and a bumped SVP epoch + `flush()`
//!   on every member disk, then `host.commit()`.
//!
//! # Assembly Resolution (`read_agree_with_host` -> `retain_disks` -> `roll_forward`)
//!
//! Assembly is strictly two-phase: `read_agree_with_host()` issues ZERO writes
//! and inspects both slots of every member disk plus `(committed, tentative)`
//! from `HostConfigStore`:
//! - `Committed(S+1)` strictly outranks `Tentative(<= S+1)` (zero false
//!   `Diverged` when a Phase-1 vanished disk returns).
//! - Uncommitted `Tentative(S+1)` with all config-bearing members of `meta_S`
//!   present is cleanly discarded back to `Committed(S)`.
//! - Uncommitted `Tentative(S+1)` when a config-bearing member of `meta_S` is
//!   absent is rolled forward to `Committed(S+1)` (monotone against a vanished
//!   peer that may have flipped in Phase 2).
//! - Two member disks diverging at equal `Committed` `seqno` -> `Diverged`.
//! - Cross-`seqno` lineage forks (within the 8-entry `lineage` ring or
//!   `parent_hash`) -> `LineageDiverged`.
//! - Divergent `HostReplica` yields to `MemberDisk` unless `trust_host_config`.

use std::cell::RefCell;
use std::future::{Future, poll_fn};
use std::pin::Pin;
use std::task::Poll;

use serde::{Deserialize, Serialize};
use xxhash_rust::xxh3::xxh3_128;

use crate::blockdev::{AlignedBuf, BlockDev, DevError};
use crate::dev_adapters::WindowedDev;
use crate::format::svp::{self, PAGE_SIZE, PageRole, seal_page};
use crate::meta::{
    ArrayMeta, Guid, Hash128, LineageEntry, MAX_LINEAGE_ENTRIES, MemberState, MetadataMode,
};
use crate::meta_region::MetaGeometry;

/// Poll a homogeneous `Vec` of futures concurrently to completion in fixed
/// index order `0..N` (zero `unsafe`, zero `dyn Trait`, 100% deterministic for
/// `ferraid-sim`).
pub async fn join_all_vec<F: Future>(futs: Vec<F>) -> Vec<F::Output> {
    let n = futs.len();
    let mut pending: Vec<Option<Pin<Box<F>>>> =
        futs.into_iter().map(|f| Some(Box::pin(f))).collect();
    let mut outputs: Vec<Option<F::Output>> = (0..n).map(|_| None).collect();
    let mut remaining = n;

    poll_fn(move |cx| {
        for i in 0..n {
            if let Some(fut) = pending[i].as_mut()
                && let Poll::Ready(out) = fut.as_mut().poll(cx)
            {
                pending[i] = None;
                outputs[i] = Some(out);
                remaining -= 1;
            }
        }
        if remaining == 0 {
            let results = outputs
                .iter_mut()
                .map(|slot| slot.take().expect("all futures completed"))
                .collect();
            Poll::Ready(results)
        } else {
            Poll::Pending
        }
    })
    .await
}

// ---- header payload codec (fixed 96-byte little-endian) -----------------
//
// [0..32)   array_guid  (full; bytes 0..16 must equal the SVP header uuid)
// [32..40)  seqno       u64 LE
// [40..48)  blob_len    u64 LE
// [48..64)  blob_hash   XXH3-128 of exact blob bytes (seed 0), LE
// [64..80)  parent_hash XXH3-128 of parent Committed ArrayMeta blob (ZERO at seqno 1)
// [80]      phase       u8 (0 = Tentative, 1 = Committed)
// [81..96)  reserved    (zero)

const HDR_LEN: usize = 96;

/// 2PC commit state of a config version across all replicas.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CommitPhase {
    Tentative = 0,
    Committed = 1,
}

/// Self-verifying JSON envelope persisted by [`HostConfigStore`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ConfigEnvelope {
    pub format_version: u32,
    pub seqno: u64,
    pub epoch: u64,
    pub phase: CommitPhase,
    /// 32 lowercase hex chars = 16-byte XXH3-128 of parent committed `ArrayMeta`.
    pub parent_hash: Hash128,
    /// 32 lowercase hex chars = 16-byte XXH3-128 of canonical `meta` JSON.
    pub blob_hash: Hash128,
    /// 32 lowercase hex chars = 16-byte XXH3-128 over
    /// `(format_version, seqno, epoch, phase, parent_hash, blob_hash)`
    /// to detect corruption/tampering of envelope headers too.
    pub envelope_hash: Hash128,
    pub meta: ArrayMeta,
}

impl ConfigEnvelope {
    /// Deterministic XXH3-128 digest over the envelope header fields.
    pub fn compute_envelope_hash(
        format_version: u32,
        seqno: u64,
        epoch: u64,
        phase: CommitPhase,
        parent_hash: Hash128,
        blob_hash: Hash128,
    ) -> Hash128 {
        let mut buf = [0u8; 4 + 8 + 8 + 1 + 16 + 16];
        buf[0..4].copy_from_slice(&format_version.to_le_bytes());
        buf[4..12].copy_from_slice(&seqno.to_le_bytes());
        buf[12..20].copy_from_slice(&epoch.to_le_bytes());
        buf[20] = phase as u8;
        buf[21..37].copy_from_slice(&parent_hash.0);
        buf[37..53].copy_from_slice(&blob_hash.0);
        Hash128::from_u128(xxh3_128(&buf))
    }

    /// Construct a sealed [`ConfigEnvelope`] from `meta`, computing canonical
    /// `blob_hash` and `envelope_hash`.
    pub fn new(
        seqno: u64,
        epoch: u64,
        phase: CommitPhase,
        parent_hash: Hash128,
        meta: ArrayMeta,
    ) -> Result<Self, ConfigStoreError> {
        let blob_hash = canonical_meta_hash(&meta)?;
        Ok(Self::new_with_hash(
            seqno,
            epoch,
            phase,
            parent_hash,
            blob_hash,
            meta,
        ))
    }

    fn new_with_hash(
        seqno: u64,
        epoch: u64,
        phase: CommitPhase,
        parent_hash: Hash128,
        blob_hash: Hash128,
        meta: ArrayMeta,
    ) -> Self {
        let format_version = meta.format_version;
        let envelope_hash = Self::compute_envelope_hash(
            format_version,
            seqno,
            epoch,
            phase,
            parent_hash,
            blob_hash,
        );
        Self {
            format_version,
            seqno,
            epoch,
            phase,
            parent_hash,
            blob_hash,
            envelope_hash,
            meta,
        }
    }

    /// Verify `envelope_hash`, `format_version`, canonical `blob_hash`, and
    /// `meta.validate()`. Returns `false` if any check fails.
    pub fn verify(&self) -> bool {
        let expected_env = Self::compute_envelope_hash(
            self.format_version,
            self.seqno,
            self.epoch,
            self.phase,
            self.parent_hash,
            self.blob_hash,
        );
        if self.envelope_hash != expected_env || self.format_version != self.meta.format_version {
            return false;
        }
        let Ok(computed_blob) = canonical_meta_hash(&self.meta) else {
            return false;
        };
        if computed_blob != self.blob_hash {
            return false;
        }
        self.meta.validate().is_ok()
    }

    fn into_slot_doc(self) -> SlotDoc {
        SlotDoc {
            seqno: self.seqno,
            epoch: self.epoch,
            phase: self.phase,
            blob_hash: self.blob_hash,
            parent_hash: self.parent_hash,
            meta: self.meta,
        }
    }
}

/// Deterministic compact JSON serialization of [`ArrayMeta`] used for both
/// binary config slots and canonical `blob_hash` calculation.
pub fn canonical_meta_bytes(meta: &ArrayMeta) -> Result<Vec<u8>, ConfigStoreError> {
    serde_json::to_vec(meta).map_err(|e| ConfigStoreError::Encode(e.to_string()))
}

/// Canonical 128-bit XXH3 digest of [`canonical_meta_bytes`]. Identical across
/// binary parity slots (`ConfigHeader`) and pretty-printed `config.json`.
pub fn canonical_meta_hash(meta: &ArrayMeta) -> Result<Hash128, ConfigStoreError> {
    let bytes = canonical_meta_bytes(meta)?;
    Ok(Hash128::from_u128(xxh3_128(&bytes)))
}

/// Host-side config replica storage abstraction.
/// Monomorphized into `ConfigMirror<D, H = NoHostStore>` (zero `dyn Trait`).
pub trait HostConfigStore {
    /// True if this store is an active host replica (`false` for [`NoHostStore`]).
    fn is_enabled(&self) -> bool {
        true
    }
    /// Read the durable committed envelope (`config.json`), if present and valid.
    async fn read_committed(&self) -> Result<Option<ConfigEnvelope>, DevError>;
    /// Read an in-flight Phase-1 tentative envelope (`config.tentative.json`), if any.
    async fn read_tentative(&self) -> Result<Option<ConfigEnvelope>, DevError>;
    /// Phase 1: durably stage a `Tentative` envelope without touching `Committed`.
    async fn write_tentative(&self, env: &ConfigEnvelope) -> Result<(), DevError>;
    /// Phase 2: atomically promote `env` (`phase == Committed`) to `config.json`
    /// and remove any staged tentative file.
    async fn commit(&self, env: &ConfigEnvelope) -> Result<(), DevError>;
    /// Abort cleanup: remove `config.tentative.json` when discarding a Phase-1 crash.
    async fn discard_tentative(&self) -> Result<(), DevError>;
}

impl<H: HostConfigStore> HostConfigStore for &H {
    fn is_enabled(&self) -> bool {
        (**self).is_enabled()
    }
    async fn read_committed(&self) -> Result<Option<ConfigEnvelope>, DevError> {
        (**self).read_committed().await
    }
    async fn read_tentative(&self) -> Result<Option<ConfigEnvelope>, DevError> {
        (**self).read_tentative().await
    }
    async fn write_tentative(&self, env: &ConfigEnvelope) -> Result<(), DevError> {
        (**self).write_tentative(env).await
    }
    async fn commit(&self, env: &ConfigEnvelope) -> Result<(), DevError> {
        (**self).commit(env).await
    }
    async fn discard_tentative(&self) -> Result<(), DevError> {
        (**self).discard_tentative().await
    }
}

/// Zero-sized no-op host store (default type parameter for legacy/disk-only callers).
#[derive(Debug, Default, Clone, Copy)]
pub struct NoHostStore;

impl HostConfigStore for NoHostStore {
    fn is_enabled(&self) -> bool {
        false
    }
    async fn read_committed(&self) -> Result<Option<ConfigEnvelope>, DevError> {
        Ok(None)
    }
    async fn read_tentative(&self) -> Result<Option<ConfigEnvelope>, DevError> {
        Ok(None)
    }
    async fn write_tentative(&self, _env: &ConfigEnvelope) -> Result<(), DevError> {
        Ok(())
    }
    async fn commit(&self, _env: &ConfigEnvelope) -> Result<(), DevError> {
        Ok(())
    }
    async fn discard_tentative(&self) -> Result<(), DevError> {
        Ok(())
    }
}

/// One decoded, fully-validated config slot (or verified [`ConfigEnvelope`]).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SlotDoc {
    pub seqno: u64,
    /// SVP epoch of the header page (or envelope epoch).
    pub epoch: u64,
    /// 2PC phase (`Tentative` or `Committed`).
    pub phase: CommitPhase,
    /// Canonical XXH3-128 hash of the serialized `ArrayMeta` blob.
    pub blob_hash: Hash128,
    /// XXH3-128 hash of the parent `Committed` `ArrayMeta` blob (`ZERO` at seqno 1 or v1).
    pub parent_hash: Hash128,
    pub meta: ArrayMeta,
}

/// Errors from the config store. A torn/invalid SLOT is never an error —
/// readers fall back; these are real faults.
#[derive(Debug)]
pub enum ConfigStoreError {
    /// Device IO failed.
    Dev(DevError),
    /// The document does not fit the slot (too many members).
    TooLarge,
    /// The document failed [`ArrayMeta::validate`] before a write.
    Invalid(crate::meta::MetaError),
    /// No replica in the mirror set yielded any valid config.
    NoValidConfig,
    /// Two member disks present the same seqno with different content — split
    /// brain or corruption; manual intervention (see module docs).
    Diverged { seqno: u64 },
    /// Cross-`seqno` lineage fork: an older committed replica is NOT an
    /// ancestor of the highest committed replica (contradicts `parent_hash` /
    /// `lineage` ring).
    LineageDiverged { older_seq: u64, newer_seq: u64 },
    /// A config `seqno` or SVP `epoch` counter reached `u64::MAX` and cannot
    /// advance monotonically.
    CounterOverflow,
    /// serde_json failed to serialize (a bug if reachable).
    Encode(String),
}

impl std::fmt::Display for ConfigStoreError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ConfigStoreError::Dev(e) => write!(f, "device error: {e}"),
            ConfigStoreError::TooLarge => f.write_str("config document exceeds slot capacity"),
            ConfigStoreError::Invalid(e) => write!(f, "invalid config document: {e}"),
            ConfigStoreError::NoValidConfig => f.write_str("no valid config slot on any replica"),
            ConfigStoreError::Diverged { seqno } => write!(
                f,
                "config seqno {seqno} has divergent content across disks (split brain?)"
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
            ConfigStoreError::Encode(e) => write!(f, "config serialization failed: {e}"),
        }
    }
}

impl std::error::Error for ConfigStoreError {}

impl From<DevError> for ConfigStoreError {
    fn from(e: DevError) -> Self {
        ConfigStoreError::Dev(e)
    }
}

fn encode_header(
    guid: &Guid,
    seqno: u64,
    blob_len: u64,
    blob_hash: Hash128,
    parent_hash: Hash128,
    phase: CommitPhase,
) -> Vec<u8> {
    let mut b = vec![0u8; HDR_LEN];
    b[0..32].copy_from_slice(&guid.0);
    b[32..40].copy_from_slice(&seqno.to_le_bytes());
    b[40..48].copy_from_slice(&blob_len.to_le_bytes());
    b[48..64].copy_from_slice(&blob_hash.0);
    b[64..80].copy_from_slice(&parent_hash.0);
    b[80] = phase as u8;
    b
}

struct DecodedHeader {
    guid: Guid,
    seqno: u64,
    blob_len: u64,
    blob_hash: Hash128,
    parent_hash: Hash128,
    phase: CommitPhase,
}

fn decode_header(svp_uuid: &[u8; 16], payload: &[u8]) -> Option<DecodedHeader> {
    if payload.len() != HDR_LEN {
        return None;
    }
    let mut g = [0u8; 32];
    g.copy_from_slice(&payload[0..32]);
    let guid = Guid(g);
    if guid.uuid16() != *svp_uuid {
        return None;
    }
    let seqno = u64::from_le_bytes(payload[32..40].try_into().unwrap());
    let blob_len = u64::from_le_bytes(payload[40..48].try_into().unwrap());
    let mut blob_hash = [0u8; 16];
    blob_hash.copy_from_slice(&payload[48..64]);
    let mut ph = [0u8; 16];
    ph.copy_from_slice(&payload[64..80]);
    let phase = match payload[80] {
        0 => CommitPhase::Tentative,
        1 => CommitPhase::Committed,
        _ => return None,
    };

    Some(DecodedHeader {
        guid,
        seqno,
        blob_len,
        blob_hash: Hash128(blob_hash),
        parent_hash: Hash128(ph),
        phase,
    })
}

/// Read one slot. `Ok(None)` covers every "not a usable slot" case (blank,
/// torn, foreign array, hash mismatch, unparseable JSON, invalid document) —
/// the caller falls back to the other slot. `Err` is device IO only.
pub async fn read_slot<D: BlockDev>(
    win: &WindowedDev<D>,
    expect_guid: Option<&Guid>,
) -> Result<Option<SlotDoc>, DevError> {
    let mut buf = AlignedBuf::new(PAGE_SIZE);
    win.read_at(0, &mut buf).await?;
    let Ok((header, payload)) = svp::read_page(buf.as_slice()) else {
        return Ok(None);
    };
    if header.role != PageRole::ConfigHeader.as_u8() {
        return Ok(None);
    }
    let Some(hdr) = decode_header(&header.uuid, payload) else {
        return Ok(None);
    };
    if let Some(g) = expect_guid
        && hdr.guid != *g
    {
        return Ok(None);
    }
    let cap = win.len_bytes().saturating_sub(PAGE_SIZE as u64);
    if hdr.blob_len == 0 || hdr.blob_len > cap {
        return Ok(None);
    }

    // Read the blob's pages and hash-check the exact blob prefix.
    let blob_pages = (hdr.blob_len as usize).div_ceil(PAGE_SIZE);
    let mut blob = Vec::with_capacity(blob_pages * PAGE_SIZE);
    for p in 0..blob_pages {
        win.read_at(((1 + p) * PAGE_SIZE) as u64, &mut buf).await?;
        blob.extend_from_slice(buf.as_slice());
    }
    blob.truncate(hdr.blob_len as usize);
    if Hash128::from_u128(xxh3_128(&blob)) != hdr.blob_hash {
        return Ok(None);
    }
    let Ok(meta) = serde_json::from_slice::<ArrayMeta>(&blob) else {
        return Ok(None);
    };
    if meta.array_guid != hdr.guid || meta.validate().is_err() {
        return Ok(None);
    }
    Ok(Some(SlotDoc {
        seqno: hdr.seqno,
        epoch: header.epoch,
        phase: hdr.phase,
        blob_hash: hdr.blob_hash,
        parent_hash: hdr.parent_hash,
        meta,
    }))
}

/// Write pre-validated canonical `blob` + header with explicit `phase` and
/// `parent_hash` into one slot: blob pages first, header page last, then flush.
#[allow(clippy::too_many_arguments)]
async fn write_slot_raw<D: BlockDev>(
    win: &WindowedDev<D>,
    array_guid: &Guid,
    seqno: u64,
    epoch: u64,
    phase: CommitPhase,
    parent_hash: Hash128,
    blob: &[u8],
    blob_hash: Hash128,
) -> Result<(), ConfigStoreError> {
    let cap = win.len_bytes().saturating_sub(PAGE_SIZE as u64);
    if blob.is_empty() || blob.len() as u64 > cap {
        return Err(ConfigStoreError::TooLarge);
    }

    // Blob pages first…
    let mut buf = AlignedBuf::new(PAGE_SIZE);
    for (p, chunk) in blob.chunks(PAGE_SIZE).enumerate() {
        buf.zero();
        buf.as_mut_slice()[..chunk.len()].copy_from_slice(chunk);
        win.write_at(((1 + p) * PAGE_SIZE) as u64, &buf).await?;
    }
    // …header last…
    seal_page(
        PageRole::ConfigHeader,
        &array_guid.uuid16(),
        epoch,
        &encode_header(
            array_guid,
            seqno,
            blob.len() as u64,
            blob_hash,
            parent_hash,
            phase,
        ),
        buf.as_mut_slice(),
    )
    .expect("header payload fits");
    win.write_at(0, &buf).await?;
    // …then make the slot durable.
    win.flush().await?;
    Ok(())
}

/// Phase-2 optimization: overwrite ONLY page 0 (`ConfigHeader`) of a slot
/// whose blob pages `1..` were already durably flushed in Phase 1, then flush.
///
/// Returns `(header_written, result)` where `header_written` becomes `true` as
/// soon as `win.write_at(0, &buf)` succeeds (even if the subsequent `flush()`
/// fails, since the `Committed` header may already have reached the device).
#[cfg(not(feature = "canary-2pc-skip-prepare"))]
#[allow(clippy::too_many_arguments)]
async fn write_slot_header_only<D: BlockDev>(
    win: &WindowedDev<D>,
    array_guid: &Guid,
    seqno: u64,
    epoch: u64,
    phase: CommitPhase,
    blob_len: u64,
    blob_hash: Hash128,
    parent_hash: Hash128,
) -> (bool, Result<(), ConfigStoreError>) {
    let mut buf = AlignedBuf::new(PAGE_SIZE);
    seal_page(
        PageRole::ConfigHeader,
        &array_guid.uuid16(),
        epoch,
        &encode_header(array_guid, seqno, blob_len, blob_hash, parent_hash, phase),
        buf.as_mut_slice(),
    )
    .expect("header payload fits");
    if let Err(e) = win.write_at(0, &buf).await {
        return (false, Err(ConfigStoreError::Dev(e)));
    }
    if let Err(e) = win.flush().await {
        return (true, Err(ConfigStoreError::Dev(e)));
    }
    (true, Ok(()))
}

/// Record the most actionable Phase-2 error across replicas: prefer a fatal
/// disk error (so callers like `ConfigManager` can drop the dead peer
/// immediately and retry), otherwise preserve the first error encountered.
#[cfg(not(feature = "canary-2pc-skip-prepare"))]
fn record_phase2_error(
    slot: &mut Option<(Option<usize>, ConfigStoreError)>,
    idx: Option<usize>,
    err: ConfigStoreError,
) {
    let is_fatal_disk = idx.is_some() && matches!(&err, ConfigStoreError::Dev(de) if de.is_fatal());
    let replace = match slot {
        None => true,
        Some((prev_idx, prev_err)) => {
            let prev_fatal_disk = prev_idx.is_some()
                && matches!(prev_err, ConfigStoreError::Dev(de) if de.is_fatal());
            !prev_fatal_disk && is_fatal_disk
        }
    };
    if replace {
        *slot = Some((idx, err));
    }
}

/// Write `meta` at `seqno` (`Committed`, `parent_hash = ZERO`) into one slot:
/// blob pages, then the header page, then flush.
pub async fn write_slot<D: BlockDev>(
    win: &WindowedDev<D>,
    seqno: u64,
    epoch: u64,
    meta: &ArrayMeta,
) -> Result<(), ConfigStoreError> {
    meta.validate().map_err(ConfigStoreError::Invalid)?;
    let blob = canonical_meta_bytes(meta)?;
    let blob_hash = Hash128::from_u128(xxh3_128(&blob));
    write_slot_raw(
        win,
        &meta.array_guid,
        seqno,
        epoch,
        CommitPhase::Committed,
        Hash128::ZERO,
        &blob,
        blob_hash,
    )
    .await
}

/// Write `meta` with explicit 2PC `phase` and `parent_hash` into one slot.
pub async fn write_slot_with_phase<D: BlockDev>(
    win: &WindowedDev<D>,
    seqno: u64,
    epoch: u64,
    phase: CommitPhase,
    parent_hash: Hash128,
    meta: &ArrayMeta,
) -> Result<(), ConfigStoreError> {
    meta.validate().map_err(ConfigStoreError::Invalid)?;
    let blob = canonical_meta_bytes(meta)?;
    let blob_hash = Hash128::from_u128(xxh3_128(&blob));
    write_slot_raw(
        win,
        &meta.array_guid,
        seqno,
        epoch,
        phase,
        parent_hash,
        &blob,
        blob_hash,
    )
    .await
}

/// Read both A/B slots of one disk's metadata region.
pub async fn read_both_slots<D: BlockDev>(
    dev: &D,
    geom: &MetaGeometry,
    expect_guid: Option<&Guid>,
) -> Result<[Option<SlotDoc>; 2], ConfigStoreError> {
    let win0 = geom.config_slot(dev, 0)?;
    let s0 = read_slot(&win0, expect_guid).await?;
    let win1 = geom.config_slot(dev, 1)?;
    let s1 = read_slot(&win1, expect_guid).await?;
    Ok([s0, s1])
}

/// Read the best valid slot on one disk's metadata region, preferring
/// `Committed` over `Tentative` (and highest `(seqno, epoch)` within each
/// phase), returning both the decoded document and the slot index (`0` or `1`)
/// so callers target `1 - committed_slot`.
pub async fn read_best_with_slot<D: BlockDev>(
    dev: &D,
    geom: &MetaGeometry,
    expect_guid: Option<&Guid>,
) -> Result<Option<(SlotDoc, u8)>, ConfigStoreError> {
    let slots = read_both_slots(dev, geom, expect_guid).await?;
    let mut best: Option<(SlotDoc, u8)> = None;
    for (slot, doc) in slots.into_iter().enumerate() {
        let Some(doc) = doc else { continue };
        if best
            .as_ref()
            .is_none_or(|(b, _)| (doc.phase, doc.seqno, doc.epoch) > (b.phase, b.seqno, b.epoch))
        {
            best = Some((doc, slot as u8));
        }
    }
    Ok(best)
}

/// Read the best valid slot on one disk's metadata region (preferring
/// `Committed` over `Tentative`).
pub async fn read_best<D: BlockDev>(
    dev: &D,
    geom: &MetaGeometry,
    expect_guid: Option<&Guid>,
) -> Result<Option<SlotDoc>, ConfigStoreError> {
    Ok(read_best_with_slot(dev, geom, expect_guid)
        .await?
        .map(|(doc, _)| doc))
}

/// Write `meta` at `seqno` (`Committed`) to its slot (`seqno % 2`) on one disk.
pub async fn write_next<D: BlockDev>(
    dev: &D,
    geom: &MetaGeometry,
    seqno: u64,
    epoch: u64,
    meta: &ArrayMeta,
) -> Result<(), ConfigStoreError> {
    let win = geom.config_slot(dev, (seqno % 2) as u8)?;
    write_slot(&win, seqno, epoch, meta).await
}

/// What assembly found and did (surfaced through `status`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AssembleReport {
    pub adopted_seqno: u64,
    /// Disk indices (into the mirror set) that held an older seqno and were
    /// rolled forward.
    pub repropagated: Vec<usize>,
    /// True if the adopted seqno was not present on every replica (a torn
    /// update or stale replica was repaired by this assembly).
    pub torn_adopted: bool,
    /// True if the `HostConfigStore` replica was written/promoted during
    /// `roll_forward()`.
    pub host_repropagated: bool,
    /// True if an uncommitted Phase-1 `Tentative` update was discarded because
    /// all config-bearing members of `meta_S` were present with zero `Committed(S+1)`.
    pub tentative_discarded: bool,
    /// True if an in-flight `Tentative` update was rolled forward to `Committed`
    /// because at least one config-bearing member of `meta_S` was absent.
    pub tentative_rolled_forward: bool,
}

/// Cached per-disk committed slot tracking so every write targets
/// `1 - committed_slot` and never clobbers the prior committed slot.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct DiskSlotState {
    committed_seqno: u64,
    committed_slot: u8,
    needs_repropagate: bool,
}

/// Number of member-disk config replicas declared `MemberState::Ok` in `meta`.
///
/// In [`MetadataMode::Gpt`], EVERY `Ok` member disk (both data and parity)
/// carries a dedicated Partition 2 config replica; in
/// [`MetadataMode::External`], zero on-disk config replicas exist.
fn expected_disk_replicas(meta: &ArrayMeta) -> usize {
    match meta.metadata_mode {
        MetadataMode::Gpt => meta
            .members
            .iter()
            .filter(|m| m.state == MemberState::Ok)
            .count(),
        MetadataMode::External => 0,
    }
}

/// Verify whether `older` (`older.seqno < newer.seqno`) is a valid ancestor of
/// `newer` according to `newer`'s `(lineage, parent_hash)` metadata.
///
/// - If `newer` carries no lineage metadata (`lineage.is_empty() && parent_hash.is_zero()`,
///   e.g. legacy v1 or raw `write_next`), returns `true`.
/// - If `older.seqno` is older than the 8-entry lineage ring window, returns `true`.
/// - If `older.seqno` falls within the lineage ring window `[min_lineage_seq .. newer.seqno)`,
///   returns `true` iff `(older.seqno, older.blob_hash)` appears in `newer.meta.lineage`.
/// - If `lineage` is empty but `parent_hash` is non-zero and `older.seqno + 1 == newer.seqno`,
///   returns `older.blob_hash == newer.parent_hash`.
fn is_valid_ancestor(newer: &SlotDoc, older: &SlotDoc) -> bool {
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
            .any(|e| e.seqno == older.seqno && e.blob_hash == older.blob_hash);
    }
    if older.seqno.checked_add(1) == Some(newer.seqno) {
        return older.blob_hash == newer.parent_hash;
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

/// The mirrored-config protocol over the member disks and optional host config
/// replica (`H = NoHostStore` by default). Every method is an admin-path
/// operation (never on the hot data IO path).
pub struct ConfigMirror<D: BlockDev, H: HostConfigStore = NoHostStore> {
    /// `(disk, its metadata geometry)` for every LIVE config-bearing member.
    disks: Vec<(D, MetaGeometry)>,
    /// Parallel to `disks`: per-disk committed `(seqno, committed_slot)` so
    /// every write targets `1 - committed_slot` and NEVER clobbers the disk's
    /// prior committed slot.
    disk_slots: RefCell<Vec<Option<DiskSlotState>>>,
    /// Optional host-side config replica (`NoHostStore` when disabled).
    host: H,
    /// Whether `roll_forward()` must call `host.commit()`.
    host_needs_commit: RefCell<bool>,
    /// Whether `roll_forward()` must call `host.discard_tentative()`.
    host_needs_discard_tentative: RefCell<bool>,
    /// Assembly metadata remembered between `read_agree_with_host` and `roll_forward`.
    tentative_discarded: RefCell<bool>,
    tentative_rolled_forward: RefCell<bool>,
    /// The latest fully committed `(seqno, blob_hash, parent_hash)`.
    seqno: RefCell<u64>,
    committed_hash: RefCell<Hash128>,
    parent_hash: RefCell<Hash128>,
    /// Next seqno to allocate on `update()`. Incremented monotonically on
    /// every ATTEMPT (before Phase-1 IO) so a partially-failed update's
    /// seqno is NEVER reused for a different `ArrayMeta`.
    #[cfg_attr(feature = "canary-config-reuse-seqno", allow(dead_code))]
    next_seqno: RefCell<u64>,
    /// Monotonic SVP/envelope epoch counter.
    next_epoch: RefCell<u64>,
    current: RefCell<ArrayMeta>,
}

impl<D: BlockDev> ConfigMirror<D, NoHostStore> {
    /// Format-time (disk-only): write `meta` at seqno 1 (`Committed`) to every
    /// disk's slot 1 (`1 % 2`), then construct the mirror.
    pub async fn format(
        disks: Vec<(D, MetaGeometry)>,
        meta: ArrayMeta,
    ) -> Result<Self, ConfigStoreError> {
        Self::format_with_host(disks, NoHostStore, meta).await
    }

    /// Phase 1 of assembly (disk-only, strictly READ-ONLY): read both slots of
    /// every disk, apply the 2PC resolution rules, and error on divergence.
    pub async fn read_agree(
        disks: Vec<(D, MetaGeometry)>,
        expect_guid: Option<&Guid>,
    ) -> Result<Self, ConfigStoreError> {
        Self::read_agree_with_host(disks, NoHostStore, expect_guid, false).await
    }

    /// Assembly-time agreement (disk-only): convenience wrapper over
    /// [`Self::read_agree`] + [`Self::roll_forward`].
    pub async fn assemble(
        disks: Vec<(D, MetaGeometry)>,
        expect_guid: Option<&Guid>,
    ) -> Result<(Self, AssembleReport), ConfigStoreError> {
        Self::assemble_with_host(disks, NoHostStore, expect_guid, false).await
    }
}

impl<D: BlockDev, H: HostConfigStore> ConfigMirror<D, H> {
    /// Format-time: write `meta` at seqno 1 (`Committed`, `parent_hash = ZERO`)
    /// to every disk's slot 1 (`1 % 2`) and (if enabled) `host.commit()`, then
    /// construct the mirror.
    pub async fn format_with_host(
        disks: Vec<(D, MetaGeometry)>,
        host: H,
        meta: ArrayMeta,
    ) -> Result<Self, ConfigStoreError> {
        meta.validate().map_err(ConfigStoreError::Invalid)?;
        let blob = canonical_meta_bytes(&meta)?;
        let blob_hash = Hash128::from_u128(xxh3_128(&blob));

        for (_, geom) in &disks {
            let cap = geom.config_slot_bytes().saturating_sub(PAGE_SIZE as u64);
            if blob.is_empty() || blob.len() as u64 > cap {
                return Err(ConfigStoreError::TooLarge);
            }
        }
        for (dev, geom) in &disks {
            let win = geom.config_slot(dev, 1)?;
            write_slot_raw(
                &win,
                &meta.array_guid,
                1,
                1,
                CommitPhase::Committed,
                Hash128::ZERO,
                &blob,
                blob_hash,
            )
            .await?;
        }
        if host.is_enabled() {
            let env = ConfigEnvelope::new_with_hash(
                1,
                1,
                CommitPhase::Committed,
                Hash128::ZERO,
                blob_hash,
                meta.clone(),
            );
            host.commit(&env).await?;
        }

        let slots = vec![
            Some(DiskSlotState {
                committed_seqno: 1,
                committed_slot: 1,
                needs_repropagate: false,
            });
            disks.len()
        ];
        Ok(Self {
            disks,
            disk_slots: RefCell::new(slots),
            host,
            host_needs_commit: RefCell::new(false),
            host_needs_discard_tentative: RefCell::new(false),
            tentative_discarded: RefCell::new(false),
            tentative_rolled_forward: RefCell::new(false),
            seqno: RefCell::new(1),
            committed_hash: RefCell::new(blob_hash),
            parent_hash: RefCell::new(Hash128::ZERO),
            next_seqno: RefCell::new(2),
            next_epoch: RefCell::new(1),
            current: RefCell::new(meta),
        })
    }

    /// Phase 1 of assembly (strictly READ-ONLY): read **both** slots of every
    /// member disk plus `(committed, tentative)` from `host`, and deterministically
    /// resolve 2PC phase & lineage agreement.
    ///
    /// Issues ZERO writes so callers can classify and drop `Failed`/ejected
    /// disks (via [`Self::retain_disks`]) before calling [`Self::roll_forward`].
    pub async fn read_agree_with_host(
        disks: Vec<(D, MetaGeometry)>,
        host: H,
        expect_guid: Option<&Guid>,
        trust_host_config: bool,
    ) -> Result<Self, ConfigStoreError> {
        let mut disk_committed: Vec<Option<(SlotDoc, u8)>> = Vec::with_capacity(disks.len());
        let mut disk_tentative: Vec<Option<(SlotDoc, u8)>> = Vec::with_capacity(disks.len());
        let mut max_epoch: u64 = 0;
        let mut max_observed_seqno: u64 = 0;

        for (dev, geom) in &disks {
            let slots = read_both_slots(dev, geom, expect_guid).await?;
            let mut best_c: Option<(SlotDoc, u8)> = None;
            let mut best_t: Option<(SlotDoc, u8)> = None;
            for (slot_idx, doc_opt) in slots.into_iter().enumerate() {
                let Some(doc) = doc_opt else { continue };
                max_epoch = max_epoch.max(doc.epoch);
                max_observed_seqno = max_observed_seqno.max(doc.seqno);
                match doc.phase {
                    CommitPhase::Committed => {
                        if best_c
                            .as_ref()
                            .is_none_or(|(b, _)| (doc.seqno, doc.epoch) > (b.seqno, b.epoch))
                        {
                            best_c = Some((doc, slot_idx as u8));
                        }
                    }
                    CommitPhase::Tentative => {
                        if best_t
                            .as_ref()
                            .is_none_or(|(b, _)| (doc.seqno, doc.epoch) > (b.seqno, b.epoch))
                        {
                            best_t = Some((doc, slot_idx as u8));
                        }
                    }
                }
            }
            // Keep only a tentative strictly newer than this disk's highest committed slot.
            let higher_t = match (&best_c, best_t) {
                (Some((c, _)), Some((t, ts))) if t.seqno > c.seqno => Some((t, ts)),
                (None, Some((t, ts))) => Some((t, ts)),
                _ => None,
            };
            disk_committed.push(best_c);
            disk_tentative.push(higher_t);
        }

        // Read & verify host config envelopes (never fatal on corrupt host file:
        // log loudly and let parity disks take over & repair on roll-forward).
        let mut host_committed: Option<SlotDoc> = None;
        let mut host_tentative: Option<SlotDoc> = None;
        let mut host_tentative_present = false;
        if host.is_enabled() {
            if let Some(env) = host.read_committed().await? {
                let guid_ok = expect_guid.is_none_or(|g| env.meta.array_guid == *g);
                if env.phase == CommitPhase::Committed && guid_ok && env.verify() {
                    max_epoch = max_epoch.max(env.epoch);
                    max_observed_seqno = max_observed_seqno.max(env.seqno);
                    host_committed = Some(env.into_slot_doc());
                } else {
                    log::error!(
                        "host committed config failed verification (seqno={}, phase={:?}); \
                         ignoring corrupt/mismatched host replica",
                        env.seqno,
                        env.phase
                    );
                }
            }
            if let Some(env) = host.read_tentative().await? {
                host_tentative_present = true;
                let guid_ok = expect_guid.is_none_or(|g| env.meta.array_guid == *g);
                if env.phase == CommitPhase::Tentative && guid_ok && env.verify() {
                    max_epoch = max_epoch.max(env.epoch);
                    max_observed_seqno = max_observed_seqno.max(env.seqno);
                    if host_committed.as_ref().is_none_or(|c| env.seqno > c.seqno) {
                        host_tentative = Some(env.into_slot_doc());
                    }
                } else {
                    log::error!(
                        "host tentative config failed verification (seqno={}, phase={:?}); \
                         ignoring and scheduling cleanup",
                        env.seqno,
                        env.phase
                    );
                }
            }
        }

        // ---- Step 1: Highest Committed replica (Rows 1, 3, 4, 7, 8, 9, 10, 11) ----
        let max_disk_c_seq = disk_committed.iter().flatten().map(|(d, _)| d.seqno).max();
        let host_c_seq = host_committed.as_ref().map(|d| d.seqno);
        let max_c_seq = match (max_disk_c_seq, host_c_seq) {
            (Some(ds), Some(hs)) => Some(ds.max(hs)),
            (Some(ds), None) => Some(ds),
            (None, Some(hs)) => Some(hs),
            (None, None) => None,
        };

        let mut force_repropagate_disks = false;
        let mut force_repropagate_host = false;
        let mut tentative_discarded = false;
        let mut tentative_rolled_forward = false;

        let adopted: SlotDoc = if let Some(c_seq) = max_c_seq {
            // Row 9: Check all MemberDisks holding Committed(c_seq) agree on content.
            let disk_winner: Option<SlotDoc> = disk_committed
                .iter()
                .flatten()
                .filter(|(d, _)| d.seqno == c_seq)
                .map(|(d, _)| d)
                .max_by_key(|d| d.epoch)
                .cloned();
            if let Some(ref dw) = disk_winner {
                for (doc, _) in disk_committed.iter().flatten() {
                    if doc.seqno == c_seq && doc.meta != dw.meta {
                        return Err(ConfigStoreError::Diverged { seqno: c_seq });
                    }
                }
            }

            // Row 8 & Row 11: Reconcile MemberDisk vs HostReplica at c_seq.
            let (best_committed, best_is_host) = match (disk_winner, host_committed.as_ref()) {
                (Some(dw), Some(hc)) if hc.seqno == c_seq => {
                    if hc.meta != dw.meta {
                        if trust_host_config {
                            log::warn!(
                                "host config diverges from member disk at seqno {c_seq}; \
                                 trusting host replica (--trust-host-config) and rolling disks forward"
                            );
                            force_repropagate_disks = true;
                            (hc.clone(), true)
                        } else {
                            log::error!(
                                "host config diverges from member disk at seqno {c_seq}; \
                                 trusting member disk and overwriting host replica on roll-forward"
                            );
                            force_repropagate_host = true;
                            (dw, false)
                        }
                    } else {
                        (dw, false)
                    }
                }
                (Some(dw), _) => (dw, false),
                (None, Some(hc)) => {
                    debug_assert_eq!(hc.seqno, c_seq);
                    (hc.clone(), true)
                }
                (None, None) => unreachable!("max_c_seq was Some"),
            };

            // Row 10: Cross-seqno lineage fork check for EVERY present Committed(seq < c_seq).
            for (older, _) in disk_committed.iter().flatten() {
                if older.seqno < c_seq && !is_valid_ancestor(&best_committed, older) {
                    return Err(ConfigStoreError::LineageDiverged {
                        older_seq: older.seqno,
                        newer_seq: c_seq,
                    });
                }
            }
            if let Some(ref hc) = host_committed
                && hc.seqno < c_seq
                && !is_valid_ancestor(&best_committed, hc)
            {
                if !best_is_host {
                    log::warn!(
                        "host config at seqno {} diverged from member disk lineage at seqno {c_seq}; \
                         member disk wins and will overwrite host replica on roll-forward",
                        hc.seqno
                    );
                    force_repropagate_host = true;
                } else {
                    return Err(ConfigStoreError::LineageDiverged {
                        older_seq: hc.seqno,
                        newer_seq: c_seq,
                    });
                }
            }

            // ---- Step 2: Evaluate Tentative strictly newer than c_seq (Rows 2, 3, 5, 6) ----
            // Row 3 & Row 4: Any Tentative with seqno <= c_seq is strictly outranked by
            // `best_committed` and ignored (zero false Diverged).
            let max_disk_t_seq = disk_tentative
                .iter()
                .flatten()
                .filter(|(t, _)| t.seqno > c_seq)
                .map(|(t, _)| t.seqno)
                .max();
            let host_t_seq = host_tentative
                .as_ref()
                .filter(|t| t.seqno > c_seq)
                .map(|t| t.seqno);
            let max_t_seq = match (max_disk_t_seq, host_t_seq) {
                (Some(ds), Some(hs)) => Some(ds.max(hs)),
                (Some(ds), None) => Some(ds),
                (None, Some(hs)) => Some(hs),
                (None, None) => None,
            };

            if let Some(t_seq) = max_t_seq {
                // Check all MemberDisks holding Tentative(t_seq) agree on content
                // (catches single-writer seqno reuse such as `canary-config-reuse-seqno`
                // and Phase-1 split brain).
                let disk_t_winner: Option<SlotDoc> = disk_tentative
                    .iter()
                    .flatten()
                    .filter(|(t, _)| t.seqno == t_seq)
                    .map(|(t, _)| t)
                    .max_by_key(|t| t.epoch)
                    .cloned();
                if let Some(ref dtw) = disk_t_winner {
                    for (t, _) in disk_tentative.iter().flatten() {
                        if t.seqno == t_seq && t.meta != dtw.meta {
                            return Err(ConfigStoreError::Diverged { seqno: t_seq });
                        }
                    }
                }

                let best_tentative = match (disk_t_winner, host_tentative.as_ref()) {
                    (Some(_), Some(ht)) if ht.seqno == t_seq && trust_host_config => ht.clone(),
                    (Some(dtw), _) => dtw,
                    (None, Some(ht)) if ht.seqno == t_seq => ht.clone(),
                    _ => unreachable!("max_t_seq was Some"),
                };

                // Count how many config-bearing MemberDisks of `meta_S` are present at Committed(S).
                // Phase 2 flips all MemberDisks before `host.commit()`, so if every config-bearing
                // MemberDisk of `meta_S` is present and NONE reached Committed(> S), Phase 2
                // could NEVER have begun -> Row 2 safely discards Tentative(t_seq).
                // Conversely, if ANY config-bearing MemberDisk of `meta_S` is absent, that
                // absent peer may already hold Committed(t_seq) -> Rows 5 & 6 roll forward!
                let expected_disks = expected_disk_replicas(&best_committed.meta);
                let present_at_committed = disk_committed
                    .iter()
                    .filter(|opt| {
                        opt.as_ref()
                            .is_some_and(|(d, _)| d.seqno == c_seq && d.meta == best_committed.meta)
                    })
                    .count();
                let all_members_of_s_present = present_at_committed >= expected_disks;

                if all_members_of_s_present {
                    // Row 2: Phase-1 crash with all members of meta_S present -> discard Tentative.
                    tentative_discarded = true;
                    best_committed
                } else if !is_valid_ancestor(&best_tentative, &best_committed) {
                    // An orphaned tentative that does not descend from `best_committed`:
                    // discard if it came only from host; error if from a MemberDisk.
                    if max_disk_t_seq == Some(t_seq) {
                        return Err(ConfigStoreError::LineageDiverged {
                            older_seq: c_seq,
                            newer_seq: t_seq,
                        });
                    }
                    tentative_discarded = true;
                    best_committed
                } else {
                    // Rows 5 & 6: Absent member of meta_S -> roll Tentative(t_seq) forward!
                    tentative_rolled_forward = true;
                    best_tentative
                }
            } else {
                best_committed
            }
        } else {
            // Zero Committed slots anywhere; check if a valid Tentative exists.
            let max_disk_t_seq = disk_tentative.iter().flatten().map(|(t, _)| t.seqno).max();
            let host_t_seq = host_tentative.as_ref().map(|t| t.seqno);
            let max_t_seq = match (max_disk_t_seq, host_t_seq) {
                (Some(ds), Some(hs)) => Some(ds.max(hs)),
                (Some(ds), None) => Some(ds),
                (None, Some(hs)) => Some(hs),
                (None, None) => None,
            };
            let Some(t_seq) = max_t_seq else {
                return Err(ConfigStoreError::NoValidConfig);
            };
            let disk_t_winner = disk_tentative
                .iter()
                .flatten()
                .filter(|(t, _)| t.seqno == t_seq)
                .map(|(t, _)| t)
                .max_by_key(|t| t.epoch)
                .cloned();
            if let Some(ref dtw) = disk_t_winner {
                for (t, _) in disk_tentative.iter().flatten() {
                    if t.seqno == t_seq && t.meta != dtw.meta {
                        return Err(ConfigStoreError::Diverged { seqno: t_seq });
                    }
                }
            }
            tentative_rolled_forward = true;
            match (disk_t_winner, host_tentative) {
                (Some(dtw), _) => dtw,
                (None, Some(ht)) => ht,
                (None, None) => unreachable!(),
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
        let disk_slots: Vec<Option<DiskSlotState>> = disk_committed
            .into_iter()
            .map(|opt| {
                opt.map(|(d, slot)| DiskSlotState {
                    committed_seqno: d.seqno,
                    committed_slot: slot,
                    needs_repropagate: force_repropagate_disks || d.seqno < adopted_seqno,
                })
            })
            .collect();

        let host_needs_commit = host.is_enabled()
            && (force_repropagate_host
                || host_committed
                    .as_ref()
                    .is_none_or(|hc| hc.seqno < adopted_seqno || hc.meta != adopted.meta));
        let host_needs_discard_tentative =
            host.is_enabled() && !host_needs_commit && host_tentative_present;

        Ok(Self {
            disks,
            disk_slots: RefCell::new(disk_slots),
            host,
            host_needs_commit: RefCell::new(host_needs_commit),
            host_needs_discard_tentative: RefCell::new(host_needs_discard_tentative),
            tentative_discarded: RefCell::new(tentative_discarded),
            tentative_rolled_forward: RefCell::new(tentative_rolled_forward),
            seqno: RefCell::new(adopted_seqno),
            committed_hash: RefCell::new(adopted.blob_hash),
            parent_hash: RefCell::new(adopted.parent_hash),
            next_seqno: RefCell::new(next_seqno),
            next_epoch: RefCell::new(max_epoch),
            current: RefCell::new(adopted.meta),
        })
    }

    /// Assembly-time agreement with a [`HostConfigStore`]: convenience wrapper
    /// over [`Self::read_agree_with_host`] + [`Self::roll_forward`].
    pub async fn assemble_with_host(
        disks: Vec<(D, MetaGeometry)>,
        host: H,
        expect_guid: Option<&Guid>,
        trust_host_config: bool,
    ) -> Result<(Self, AssembleReport), ConfigStoreError> {
        let mirror =
            Self::read_agree_with_host(disks, host, expect_guid, trust_host_config).await?;
        let report = mirror.roll_forward().await?;
        Ok((mirror, report))
    }

    /// Filter the mirror's disk list in place by index, preserving each
    /// retained disk's observed committed slot state. Call between
    /// [`Self::read_agree_with_host`] and [`Self::roll_forward`] so `Failed`
    /// and stale/ejected disks are never written during roll-forward.
    pub fn retain_disks(&mut self, mut keep: impl FnMut(usize) -> bool) {
        let mut idx = 0usize;
        let mut kept_flags = Vec::with_capacity(self.disks.len());
        self.disks.retain(|_| {
            let k = keep(idx);
            kept_flags.push(k);
            idx += 1;
            k
        });
        let mut slots = self.disk_slots.borrow_mut();
        let mut sidx = 0usize;
        slots.retain(|_| {
            let k = kept_flags[sidx];
            sidx += 1;
            k
        });
    }

    /// Phase 2 of assembly: roll the agreed `Committed` document forward onto
    /// every stale active disk (into `1 - committed_slot`) and promote or
    /// discard on `HostConfigStore` as needed.
    pub async fn roll_forward(&self) -> Result<AssembleReport, ConfigStoreError> {
        let adopted_seqno = *self.seqno.borrow();
        let adopted_parent = *self.parent_hash.borrow();
        let meta = self.current.borrow().clone();
        let host_commit = *self.host_needs_commit.borrow();
        let host_discard = *self.host_needs_discard_tentative.borrow();
        let tentative_discarded = *self.tentative_discarded.borrow();
        let tentative_rolled_forward = *self.tentative_rolled_forward.borrow();

        let stale_disks = self
            .disk_slots
            .borrow()
            .iter()
            .filter(|observed| {
                observed.is_none_or(|s| s.needs_repropagate || s.committed_seqno < adopted_seqno)
            })
            .count() as u64;
        let needed_epochs = stale_disks
            .checked_add(u64::from(host_commit))
            .ok_or(ConfigStoreError::CounterOverflow)?;
        if self
            .next_epoch
            .borrow()
            .checked_add(needed_epochs)
            .is_none()
        {
            return Err(ConfigStoreError::CounterOverflow);
        }

        let blob = if stale_disks > 0 || host_commit {
            Some(canonical_meta_bytes(&meta)?)
        } else {
            None
        };
        let blob_hash = blob
            .as_ref()
            .map(|b| Hash128::from_u128(xxh3_128(b)))
            .unwrap_or(*self.committed_hash.borrow());

        let mut repropagated = Vec::new();
        for (i, (dev, geom)) in self.disks.iter().enumerate() {
            let observed = self.disk_slots.borrow()[i];
            let stale =
                observed.is_none_or(|s| s.needs_repropagate || s.committed_seqno < adopted_seqno);
            if stale {
                let target_slot = observed
                    .map(|s| 1 - s.committed_slot)
                    .unwrap_or((adopted_seqno % 2) as u8);
                let epoch = {
                    let mut e = self.next_epoch.borrow_mut();
                    let next = e.checked_add(1).ok_or(ConfigStoreError::CounterOverflow)?;
                    *e = next;
                    next
                };
                let win = geom.config_slot(dev, target_slot)?;
                write_slot_raw(
                    &win,
                    &meta.array_guid,
                    adopted_seqno,
                    epoch,
                    CommitPhase::Committed,
                    adopted_parent,
                    blob.as_deref().expect("blob computed"),
                    blob_hash,
                )
                .await?;
                self.disk_slots.borrow_mut()[i] = Some(DiskSlotState {
                    committed_seqno: adopted_seqno,
                    committed_slot: target_slot,
                    needs_repropagate: false,
                });
                repropagated.push(i);
            }
        }

        let mut host_repropagated = false;
        if host_commit {
            let epoch = {
                let mut e = self.next_epoch.borrow_mut();
                let next = e.checked_add(1).ok_or(ConfigStoreError::CounterOverflow)?;
                *e = next;
                next
            };
            let env = ConfigEnvelope::new_with_hash(
                adopted_seqno,
                epoch,
                CommitPhase::Committed,
                adopted_parent,
                blob_hash,
                meta,
            );
            self.host.commit(&env).await?;
            *self.host_needs_commit.borrow_mut() = false;
            *self.host_needs_discard_tentative.borrow_mut() = false;
            host_repropagated = true;
        } else if host_discard {
            self.host.discard_tentative().await?;
            *self.host_needs_discard_tentative.borrow_mut() = false;
        }

        if blob.is_some() {
            *self.committed_hash.borrow_mut() = blob_hash;
        }
        *self.tentative_discarded.borrow_mut() = false;
        *self.tentative_rolled_forward.borrow_mut() = false;

        Ok(AssembleReport {
            adopted_seqno,
            torn_adopted: !repropagated.is_empty() || host_repropagated || tentative_rolled_forward,
            repropagated,
            host_repropagated,
            tentative_discarded,
            tentative_rolled_forward,
        })
    }

    /// The current committed document.
    pub fn current(&self) -> ArrayMeta {
        self.current.borrow().clone()
    }

    /// The canonical XXH3-128 hash of the current committed document.
    pub fn committed_hash(&self) -> Hash128 {
        *self.committed_hash.borrow()
    }

    /// Reference to the attached [`HostConfigStore`].
    pub fn host(&self) -> &H {
        &self.host
    }

    /// Replace the mirror's disk set (admin path: a member died or a spare
    /// was adopted). Future updates fan out to exactly these disks; unknown
    /// per-disk committed slots are probed lazily before writing so
    /// `1 - committed_slot` alternation is always preserved.
    pub fn set_disks(&mut self, disks: Vec<(D, MetaGeometry)>) {
        let len = disks.len();
        self.disks = disks;
        *self.disk_slots.borrow_mut() = vec![None; len];
    }

    /// The current committed seqno.
    pub fn seqno(&self) -> u64 {
        *self.seqno.borrow()
    }

    /// Next monotonic seqno that will be allocated by [`Self::update`].
    pub fn next_seqno(&self) -> u64 {
        *self.next_seqno.borrow()
    }

    /// Two-phase committed update: apply `edit` to a copy, append lineage,
    /// validate, allocate a fresh monotonic `seqno`, execute Phase 1
    /// (`Tentative` on every disk + `host.write_tentative()`), then Phase 2
    /// (`Committed` header-only overwrite on every disk + `host.commit()`),
    /// and finally commit in RAM. Returns the new `seqno`.
    pub async fn update<F: FnOnce(&mut ArrayMeta)>(
        &self,
        edit: F,
    ) -> Result<u64, ConfigStoreError> {
        self.update_reporting_failed(edit)
            .await
            .map_err(|(_, err)| err)
    }

    /// Like [`Self::update`], but on a disk error also reports the failing
    /// disk's index in `self.disks` (`None` for host-store or pre-IO errors)
    /// so the coordinator can drop a fatally dead peer from its fan-out and
    /// retry with a fresh monotonic seqno.
    pub async fn update_reporting_failed<F: FnOnce(&mut ArrayMeta)>(
        &self,
        edit: F,
    ) -> Result<u64, (Option<usize>, ConfigStoreError)> {
        let current_seqno = *self.seqno.borrow();
        let parent_hash = *self.committed_hash.borrow();
        let (mut next, prev_lineage) = {
            let cur = self.current.borrow();
            (cur.clone(), cur.lineage.clone())
        };
        edit(&mut next);

        // `ConfigMirror` owns the bounded lineage ring: preserve prior lineage
        // even if `edit` replaced `*m`, then append `(current_seqno, parent_hash)`.
        next.lineage = prev_lineage;
        push_lineage(&mut next.lineage, current_seqno, parent_hash);

        next.validate()
            .map_err(|e| (None, ConfigStoreError::Invalid(e)))?;
        let blob = canonical_meta_bytes(&next).map_err(|e| (None, e))?;
        let blob_hash = Hash128::from_u128(xxh3_128(&blob));

        // Fail fast before allocating seqno or touching any replica if the
        // serialized document exceeds any disk's config slot capacity.
        for (i, (_, geom)) in self.disks.iter().enumerate() {
            let cap = geom.config_slot_bytes().saturating_sub(PAGE_SIZE as u64);
            if blob.is_empty() || blob.len() as u64 > cap {
                return Err((Some(i), ConfigStoreError::TooLarge));
            }
        }

        // Pre-check epoch counter for 2 epochs per active replica (Phase 1 + Phase 2).
        let active_replicas = self.disks.len() + usize::from(self.host.is_enabled());
        let epochs_needed = (active_replicas as u64)
            .checked_mul(2)
            .ok_or((None, ConfigStoreError::CounterOverflow))?;
        if self
            .next_epoch
            .borrow()
            .checked_add(epochs_needed)
            .is_none()
        {
            return Err((None, ConfigStoreError::CounterOverflow));
        }

        // Allocate the seqno monotonically BEFORE touching any replica so a
        // partial failure followed by a different edit NEVER reuses the same
        // seqno.
        #[cfg(not(feature = "canary-config-reuse-seqno"))]
        let seqno = {
            let mut ns = self.next_seqno.borrow_mut();
            let s = *ns;
            let next_after = s
                .checked_add(1)
                .ok_or((None, ConfigStoreError::CounterOverflow))?;
            *ns = next_after;
            s
        };
        // CANARY: reuses committed `seqno + 1` instead of monotonic `next_seqno`.
        // Never ships enabled.
        #[cfg(feature = "canary-config-reuse-seqno")]
        let seqno = self
            .seqno
            .borrow()
            .checked_add(1)
            .filter(|&s| s < u64::MAX)
            .ok_or((None, ConfigStoreError::CounterOverflow))?;

        // Resolve per-disk target slots (`1 - committed_slot`), lazily probing
        // any disk whose slot cache was reset by `set_disks`.
        let mut target_slots: Vec<u8> = Vec::with_capacity(self.disks.len());
        for (i, (dev, geom)) in self.disks.iter().enumerate() {
            let cached = self.disk_slots.borrow()[i];
            let committed_slot = match cached {
                Some(st) => Some(st.committed_slot),
                None => {
                    let probed = read_best_with_slot(dev, geom, Some(&next.array_guid))
                        .await
                        .map_err(|e| (Some(i), e))?;
                    if let Some((doc, slot)) = probed {
                        if doc.phase == CommitPhase::Committed {
                            self.disk_slots.borrow_mut()[i] = Some(DiskSlotState {
                                committed_seqno: doc.seqno,
                                committed_slot: slot,
                                needs_repropagate: false,
                            });
                        }
                        Some(slot)
                    } else {
                        None
                    }
                }
            };
            let target_slot = committed_slot.map_or((seqno % 2) as u8, |s| 1 - s);
            target_slots.push(target_slot);
        }

        #[cfg(not(feature = "canary-2pc-skip-prepare"))]
        {
            // ---- Phase 1: Prepare (`Tentative`) across EVERY active replica ----
            // `disk_slots[i]` is NOT updated here so `committed_slot` stays intact
            // even if Phase 1 fails partway and a follow-up update retries.
            let phase1_epochs: Vec<u64> = {
                let mut e = self.next_epoch.borrow_mut();
                let mut epochs = Vec::with_capacity(self.disks.len());
                for _ in 0..self.disks.len() {
                    let next_e = e
                        .checked_add(1)
                        .ok_or((None, ConfigStoreError::CounterOverflow))?;
                    *e = next_e;
                    epochs.push(next_e);
                }
                epochs
            };
            let array_guid = &next.array_guid;
            let blob_ref = blob.as_slice();
            let phase1_futs: Vec<_> = self
                .disks
                .iter()
                .enumerate()
                .map(|(i, (dev, geom))| {
                    let target_slot = target_slots[i];
                    let epoch = phase1_epochs[i];
                    async move {
                        let win = geom
                            .config_slot(dev, target_slot)
                            .map_err(ConfigStoreError::Dev)?;
                        write_slot_raw(
                            &win,
                            array_guid,
                            seqno,
                            epoch,
                            CommitPhase::Tentative,
                            parent_hash,
                            blob_ref,
                            blob_hash,
                        )
                        .await
                    }
                })
                .collect();
            for (i, res) in join_all_vec(phase1_futs).await.into_iter().enumerate() {
                if let Err(e) = res {
                    return Err((Some(i), e));
                }
            }
            if self.host.is_enabled() {
                let epoch = {
                    let mut e = self.next_epoch.borrow_mut();
                    let next_e = e
                        .checked_add(1)
                        .ok_or((None, ConfigStoreError::CounterOverflow))?;
                    *e = next_e;
                    next_e
                };
                let tentative_env = ConfigEnvelope::new_with_hash(
                    seqno,
                    epoch,
                    CommitPhase::Tentative,
                    parent_hash,
                    blob_hash,
                    next.clone(),
                );
                self.host
                    .write_tentative(&tentative_env)
                    .await
                    .map_err(|e| (None, ConfigStoreError::Dev(e)))?;
            }

            // ---- Phase 2: Commit (`Committed`) — page-0 flip + flush on disks, then host ----
            // Once Phase 1 has durably prepared every active replica, complete
            // Phase 2 across ALL remaining non-failed replicas instead of
            // stopping at the first error so healthy peers and the host are not
            // left at `Tentative`. If ANY replica wrote `Committed` (even if
            // another replica failed or `flush()` errored after `write_at(0)`),
            // advance RAM state (`seqno`, `committed_hash`, `parent_hash`,
            // `current`) before returning the error so retries / follow-up
            // updates descend from `(seqno, blob_hash)` without causing
            // `LineageDiverged`.
            let mut any_committed = false;
            let mut phase2_err: Option<(Option<usize>, ConfigStoreError)> = None;

            let phase2_epochs: Option<Vec<u64>> = {
                let mut e = self.next_epoch.borrow_mut();
                let n = self.disks.len() as u64;
                if e.checked_add(n).is_some() {
                    let mut epochs = Vec::with_capacity(self.disks.len());
                    for _ in 0..self.disks.len() {
                        *e += 1;
                        epochs.push(*e);
                    }
                    Some(epochs)
                } else {
                    None
                }
            };
            if let Some(phase2_epochs) = phase2_epochs {
                let blob_len = blob.len() as u64;
                let phase2_futs: Vec<_> = self
                    .disks
                    .iter()
                    .enumerate()
                    .map(|(i, (dev, geom))| {
                        let target_slot = target_slots[i];
                        let epoch = phase2_epochs[i];
                        async move {
                            match geom.config_slot(dev, target_slot) {
                                Ok(win) => {
                                    write_slot_header_only(
                                        &win,
                                        array_guid,
                                        seqno,
                                        epoch,
                                        CommitPhase::Committed,
                                        blob_len,
                                        blob_hash,
                                        parent_hash,
                                    )
                                    .await
                                }
                                Err(e) => (false, Err(ConfigStoreError::Dev(e))),
                            }
                        }
                    })
                    .collect();
                for (i, (header_written, res)) in
                    join_all_vec(phase2_futs).await.into_iter().enumerate()
                {
                    any_committed |= header_written;
                    match res {
                        Ok(()) => {
                            self.disk_slots.borrow_mut()[i] = Some(DiskSlotState {
                                committed_seqno: seqno,
                                committed_slot: target_slots[i],
                                needs_repropagate: false,
                            });
                        }
                        Err(e) => {
                            record_phase2_error(&mut phase2_err, Some(i), e);
                        }
                    }
                }
            } else {
                record_phase2_error(&mut phase2_err, None, ConfigStoreError::CounterOverflow);
            }
            if self.host.is_enabled() {
                let epoch_opt = {
                    let mut e = self.next_epoch.borrow_mut();
                    e.checked_add(1).inspect(|&next_e| {
                        *e = next_e;
                    })
                };
                match epoch_opt {
                    Some(epoch) => {
                        let committed_env = ConfigEnvelope::new_with_hash(
                            seqno,
                            epoch,
                            CommitPhase::Committed,
                            parent_hash,
                            blob_hash,
                            next.clone(),
                        );
                        match self.host.commit(&committed_env).await {
                            Ok(()) => {
                                any_committed = true;
                            }
                            Err(e) => {
                                record_phase2_error(
                                    &mut phase2_err,
                                    None,
                                    ConfigStoreError::Dev(e),
                                );
                            }
                        }
                    }
                    None => {
                        record_phase2_error(
                            &mut phase2_err,
                            None,
                            ConfigStoreError::CounterOverflow,
                        );
                    }
                }
            }

            if any_committed || phase2_err.is_none() {
                // ---- Commit in RAM ----
                *self.seqno.borrow_mut() = seqno;
                *self.committed_hash.borrow_mut() = blob_hash;
                *self.parent_hash.borrow_mut() = parent_hash;
                *self.current.borrow_mut() = next;
            }
            match phase2_err {
                Some(err) => Err(err),
                None => Ok(seqno),
            }
        }

        // CANARY: deliberately skips Phase 1 (`Tentative`) and writes `Committed`
        // directly to every replica. A crash after disk 0 vanishes + survivor
        // commit at the same seqno + return produces `ConfigStoreError::Diverged`.
        // Never ships enabled.
        #[cfg(feature = "canary-2pc-skip-prepare")]
        {
            for (i, (dev, geom)) in self.disks.iter().enumerate() {
                let target_slot = target_slots[i];
                let epoch = {
                    let mut e = self.next_epoch.borrow_mut();
                    let next_e = e
                        .checked_add(1)
                        .ok_or((None, ConfigStoreError::CounterOverflow))?;
                    *e = next_e;
                    next_e
                };
                let win = geom
                    .config_slot(dev, target_slot)
                    .map_err(|e| (Some(i), ConfigStoreError::Dev(e)))?;
                write_slot_raw(
                    &win,
                    &next.array_guid,
                    seqno,
                    epoch,
                    CommitPhase::Committed,
                    parent_hash,
                    &blob,
                    blob_hash,
                )
                .await
                .map_err(|e| (Some(i), e))?;
                self.disk_slots.borrow_mut()[i] = Some(DiskSlotState {
                    committed_seqno: seqno,
                    committed_slot: target_slot,
                    needs_repropagate: false,
                });
            }
            if self.host.is_enabled() {
                let epoch = {
                    let mut e = self.next_epoch.borrow_mut();
                    let next_e = e
                        .checked_add(1)
                        .ok_or((None, ConfigStoreError::CounterOverflow))?;
                    *e = next_e;
                    next_e
                };
                let committed_env = ConfigEnvelope::new_with_hash(
                    seqno,
                    epoch,
                    CommitPhase::Committed,
                    parent_hash,
                    blob_hash,
                    next.clone(),
                );
                self.host
                    .commit(&committed_env)
                    .await
                    .map_err(|e| (None, ConfigStoreError::Dev(e)))?;
            }

            // ---- Commit in RAM ----
            *self.seqno.borrow_mut() = seqno;
            *self.committed_hash.borrow_mut() = blob_hash;
            *self.parent_hash.borrow_mut() = parent_hash;
            *self.current.borrow_mut() = next;
            Ok(seqno)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::meta::{
        ARRAY_META_FORMAT_VERSION, MemberMeta, MemberRole, MemberState, MetadataMode, ParityScheme,
    };
    use crate::meta_region::{MetaGeometry, MetaParams};

    fn guid(seed: u8) -> Guid {
        Guid([seed; 32])
    }

    fn member(seed: u8, name: &str, role: MemberRole, geom: MetaGeometry) -> MemberMeta {
        MemberMeta {
            guid: guid(seed),
            name: name.into(),
            role,
            state: MemberState::Ok,
            usable_bytes: 1 << 20,
            io_offset: 0,
            slot: None,
            parity_epoch: 0,
            tail_geom: Some(geom),
            identity: None,
        }
    }

    fn meta() -> ArrayMeta {
        let g = MetaGeometry::dedicated_data_partition(
            3 * 4096,
            MetaParams {
                config_slot_bytes: 4096,
            },
        )
        .unwrap();
        ArrayMeta {
            format_version: ARRAY_META_FORMAT_VERSION,
            metadata_mode: MetadataMode::Gpt,
            parity_scheme: ParityScheme::Native,
            array_guid: guid(0xAA),
            array_name: "tank".into(),
            granule_size: 4096,
            region_size: 16384,
            members: vec![
                member(1, "d0", MemberRole::Data, g),
                member(2, "p0", MemberRole::Parity, g),
            ],
            replacements: vec![],
            lineage: vec![],
        }
    }

    #[test]
    fn header_codec_roundtrip_and_rejections() {
        let g = guid(0xAA);
        let blob = canonical_meta_bytes(&meta()).unwrap();
        let blob_hash = Hash128::from_u128(xxh3_128(&blob));
        let parent_hash = Hash128([0x5A; 16]);

        for phase in [CommitPhase::Tentative, CommitPhase::Committed] {
            let payload = encode_header(&g, 42, blob.len() as u64, blob_hash, parent_hash, phase);
            assert_eq!(payload.len(), HDR_LEN);

            let hdr = decode_header(&g.uuid16(), &payload).expect("decodes v2");
            assert_eq!(hdr.guid, g);
            assert_eq!(hdr.seqno, 42);
            assert_eq!(hdr.blob_len, blob.len() as u64);
            assert_eq!(hdr.blob_hash, blob_hash);
            assert_eq!(hdr.parent_hash, parent_hash);
            assert_eq!(hdr.phase, phase);

            // Wrong SVP uuid prefix.
            assert!(decode_header(&guid(0xBB).uuid16(), &payload).is_none());
            // Truncated or legacy 80-byte payloads rejected.
            assert!(decode_header(&g.uuid16(), &payload[..HDR_LEN - 1]).is_none());
            assert!(decode_header(&g.uuid16(), &payload[..80]).is_none());
            assert!(decode_header(&g.uuid16(), &payload[..79]).is_none());
        }

        // Invalid phase byte (> 1) rejected.
        let mut bad_phase = encode_header(
            &g,
            42,
            blob.len() as u64,
            blob_hash,
            parent_hash,
            CommitPhase::Committed,
        );
        bad_phase[80] = 2;
        assert!(decode_header(&g.uuid16(), &bad_phase).is_none());
    }

    #[test]
    fn config_envelope_canonical_hash_and_tamper_detection() {
        let m = meta();
        let env = ConfigEnvelope::new(3, 9, CommitPhase::Committed, Hash128([0x11; 16]), m.clone())
            .unwrap();
        assert!(env.verify());
        // Pretty-printed JSON preserves exact canonical blob_hash.
        let pretty = serde_json::to_string_pretty(&env).unwrap();
        let parsed: ConfigEnvelope = serde_json::from_str(&pretty).unwrap();
        assert_eq!(parsed, env);
        assert!(parsed.verify());

        // Tampering any header field invalidates envelope_hash.
        let mut bad = env.clone();
        bad.seqno += 1;
        assert!(!bad.verify());

        // Tampering meta invalidates blob_hash.
        let mut bad = env.clone();
        bad.meta.array_name = "tampered".into();
        assert!(!bad.verify());
    }

    #[test]
    fn slot_alternation_is_seqno_mod_two() {
        for s in 1..10u64 {
            assert_ne!(s % 2, (s + 1) % 2);
        }
    }

    #[derive(Clone)]
    struct MemDev(std::rc::Rc<RefCell<Vec<u8>>>);

    impl MemDev {
        fn new(len: usize) -> Self {
            Self(std::rc::Rc::new(RefCell::new(vec![0u8; len])))
        }
    }

    impl BlockDev for MemDev {
        fn len_bytes(&self) -> u64 {
            self.0.borrow().len() as u64
        }

        fn io_align(&self) -> u32 {
            PAGE_SIZE as u32
        }

        async fn read_at(&self, off: u64, buf: &mut AlignedBuf) -> Result<(), DevError> {
            let start = off as usize;
            let end = start + buf.len();
            buf.as_mut_slice()
                .copy_from_slice(&self.0.borrow()[start..end]);
            Ok(())
        }

        async fn write_at(&self, off: u64, buf: &AlignedBuf) -> Result<(), DevError> {
            let start = off as usize;
            let end = start + buf.len();
            self.0.borrow_mut()[start..end].copy_from_slice(buf.as_slice());
            Ok(())
        }

        async fn flush(&self) -> Result<(), DevError> {
            Ok(())
        }
    }

    fn slot_meta() -> (ArrayMeta, MetaGeometry) {
        let geom = MetaGeometry::dedicated_data_partition(
            20 * 4096,
            MetaParams {
                config_slot_bytes: 8 * 4096,
            },
        )
        .unwrap();
        let m = ArrayMeta {
            format_version: ARRAY_META_FORMAT_VERSION,
            metadata_mode: MetadataMode::Gpt,
            parity_scheme: ParityScheme::Native,
            array_guid: guid(0xAA),
            array_name: "tank".into(),
            granule_size: 4096,
            region_size: 16384,
            members: vec![
                member(1, "d0", MemberRole::Data, geom),
                member(2, "p0", MemberRole::Parity, geom),
            ],
            replacements: vec![],
            lineage: vec![],
        };
        (m, geom)
    }

    #[test]
    fn counter_overflow_rejected_cleanly() {
        smol::block_on(async {
            let (m, geom) = slot_meta();
            let part_len = geom.meta_len() as usize;

            // 1. seqno == u64::MAX rejected at read_agree (no panic or wrap).
            let dev = MemDev::new(part_len);
            write_next(&dev, &geom, u64::MAX, 1, &m).await.unwrap();
            let err = match ConfigMirror::read_agree(vec![(dev, geom)], Some(&m.array_guid)).await {
                Err(e) => e,
                Ok(_) => panic!("expected CounterOverflow for seqno == u64::MAX"),
            };
            assert!(matches!(err, ConfigStoreError::CounterOverflow));

            // 2. epoch == u64::MAX rejected at read_agree.
            let dev = MemDev::new(part_len);
            write_next(&dev, &geom, 1, u64::MAX, &m).await.unwrap();
            let err = match ConfigMirror::read_agree(vec![(dev, geom)], Some(&m.array_guid)).await {
                Err(e) => e,
                Ok(_) => panic!("expected CounterOverflow for epoch == u64::MAX"),
            };
            assert!(matches!(err, ConfigStoreError::CounterOverflow));

            // 3. seqno == u64::MAX - 1 opens cleanly, but update() rejects
            //    overflowing next_seqno instead of panicking or wrapping.
            let dev = MemDev::new(part_len);
            write_next(&dev, &geom, u64::MAX - 1, 1, &m).await.unwrap();
            let mirror = ConfigMirror::read_agree(vec![(dev, geom)], Some(&m.array_guid))
                .await
                .unwrap();
            let err = mirror
                .update(|doc| doc.array_name = "tank2".into())
                .await
                .unwrap_err();
            assert!(matches!(err, ConfigStoreError::CounterOverflow));

            // 4. epoch == u64::MAX - 1: roll_forward onto 2 stale disks hits
            //    CounterOverflow without panicking or wrapping.
            let d0 = MemDev::new(part_len);
            let d1 = MemDev::new(part_len);
            let d2 = MemDev::new(part_len);
            write_next(&d0, &geom, 2, u64::MAX - 1, &m).await.unwrap();
            write_next(&d1, &geom, 1, 1, &m).await.unwrap();
            write_next(&d2, &geom, 1, 1, &m).await.unwrap();
            let mirror = ConfigMirror::read_agree(
                vec![(d0, geom), (d1, geom), (d2, geom)],
                Some(&m.array_guid),
            )
            .await
            .unwrap();
            let err = mirror.roll_forward().await.unwrap_err();
            assert!(matches!(err, ConfigStoreError::CounterOverflow));

            // 5. epoch == u64::MAX - 3 on a 2-disk agreed mirror (2PC needs 4 epochs):
            //    update() fails fast with CounterOverflow before writing any disk.
            let d0 = MemDev::new(part_len);
            let d1 = MemDev::new(part_len);
            write_next(&d0, &geom, 2, u64::MAX - 3, &m).await.unwrap();
            write_next(&d1, &geom, 2, u64::MAX - 3, &m).await.unwrap();
            let mirror =
                ConfigMirror::read_agree(vec![(d0, geom), (d1, geom)], Some(&m.array_guid))
                    .await
                    .unwrap();
            let err = mirror
                .update(|doc| doc.array_name = "tank3".into())
                .await
                .unwrap_err();
            assert!(matches!(err, ConfigStoreError::CounterOverflow));
        });
    }

    #[test]
    fn join_all_vec_polls_deterministically_and_preserves_order() {
        smol::block_on(async {
            // Empty vec resolves immediately.
            let empty: Vec<std::future::Ready<u32>> = Vec::new();
            assert!(join_all_vec(empty).await.is_empty());

            // Non-Clone outputs complete in index order regardless of yield counts,
            // and polling order is strictly deterministic `0..N` each round.
            struct NonClone(usize);
            let log = std::rc::Rc::new(RefCell::new(Vec::new()));
            let yields = [2usize, 0, 1];
            let futs: Vec<_> = yields
                .into_iter()
                .enumerate()
                .map(|(idx, mut remaining_yields)| {
                    let log = std::rc::Rc::clone(&log);
                    poll_fn(move |cx| {
                        log.borrow_mut().push(idx);
                        if remaining_yields == 0 {
                            Poll::Ready(NonClone(idx * 10))
                        } else {
                            remaining_yields -= 1;
                            cx.waker().wake_by_ref();
                            Poll::Pending
                        }
                    })
                })
                .collect();

            let out: Vec<usize> = join_all_vec(futs).await.into_iter().map(|v| v.0).collect();
            assert_eq!(out, vec![0, 10, 20]);
            // Round 1 polls 0, 1 (done), 2; Round 2 polls 0, 2 (done); Round 3 polls 0 (done).
            assert_eq!(*log.borrow(), vec![0, 1, 2, 0, 2, 0]);
        });
    }
}
