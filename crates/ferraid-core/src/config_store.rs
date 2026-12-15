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
//! # Assembly Resolution (`read_agree` -> `retain_disks` -> `roll_forward`)
//!
//! Assembly is strictly two-phase: `read_agree()` issues ZERO writes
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
//! - Divergent `HostReplica` yields to `MemberDisk` (disk-authoritative
//!   whenever disk replicas exist).

use std::cell::{Cell, RefCell};

use serde::{Deserialize, Serialize};
use xxhash_rust::xxh3::xxh3_128;

use crate::blockdev::{AlignedBuf, BlockDev, DevError};
use crate::dev_adapters::WindowedDev;
use crate::format::svp::{self, PAGE_SIZE, PageRole, seal_page};
use crate::meta::{
    ArrayMeta, Guid, Hash128, LineageEntry, MAX_LINEAGE_ENTRIES, MemberState, MetadataMode,
};
use crate::meta_region::MetaGeometry;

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
    /// `meta.validate()`, returning a descriptive reason on the first failure.
    pub fn verify_detailed(&self) -> Result<(), String> {
        let expected_env = Self::compute_envelope_hash(
            self.format_version,
            self.seqno,
            self.epoch,
            self.phase,
            self.parent_hash,
            self.blob_hash,
        );
        if self.envelope_hash != expected_env {
            return Err(format!(
                "envelope_hash mismatch (stored {}, computed {expected_env})",
                self.envelope_hash
            ));
        }
        if self.format_version != self.meta.format_version {
            return Err(format!(
                "format_version mismatch (envelope {}, meta {})",
                self.format_version, self.meta.format_version
            ));
        }
        let computed_blob = canonical_meta_hash(&self.meta)
            .map_err(|e| format!("canonical meta hashing failed: {e}"))?;
        if computed_blob != self.blob_hash {
            return Err(format!(
                "blob_hash mismatch (stored {}, computed {computed_blob})",
                self.blob_hash
            ));
        }
        self.meta
            .validate()
            .map_err(|e| format!("ArrayMeta::validate failed: {e}"))
    }

    /// Verify `envelope_hash`, `format_version`, canonical `blob_hash`, and
    /// `meta.validate()`. Returns `false` if any check fails.
    pub fn verify(&self) -> bool {
        self.verify_detailed().is_ok()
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
/// Monomorphized into `ConfigMirror<D, H = NoHost>` (zero `dyn Trait`).
pub trait HostConfigStore {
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

/// Marker host type for `ConfigMirror<D, NoHost>` when no host config replica is used.
#[derive(Debug, Clone, Copy, Default)]
pub struct NoHost;

impl HostConfigStore for NoHost {
    async fn read_committed(&self) -> Result<Option<ConfigEnvelope>, DevError> {
        unreachable!()
    }
    async fn read_tentative(&self) -> Result<Option<ConfigEnvelope>, DevError> {
        unreachable!()
    }
    async fn write_tentative(&self, _env: &ConfigEnvelope) -> Result<(), DevError> {
        unreachable!()
    }
    async fn commit(&self, _env: &ConfigEnvelope) -> Result<(), DevError> {
        unreachable!()
    }
    async fn discard_tentative(&self) -> Result<(), DevError> {
        unreachable!()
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
) -> [u8; HDR_LEN] {
    let mut b = [0u8; HDR_LEN];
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
#[cfg_attr(feature = "canary-2pc-skip-prepare", allow(dead_code))]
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
}

struct MirrorDisk<D> {
    dev: D,
    geom: MetaGeometry,
    slot: Cell<Option<DiskSlotState>>,
}

#[derive(Debug, Clone, Copy, Default)]
struct PendingRollForward {
    host_needs_commit: bool,
    host_needs_discard_tentative: bool,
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

fn validate_host_envelope(
    env: ConfigEnvelope,
    expected_phase: CommitPhase,
    expect_guid: Option<&Guid>,
) -> Option<SlotDoc> {
    let guid_ok = expect_guid.is_none_or(|g| env.meta.array_guid == *g);
    if env.phase != expected_phase || !guid_ok {
        log::error!(
            "host {:?} config failed verification (seqno={}, phase={:?}); ignoring host replica",
            expected_phase,
            env.seqno,
            env.phase
        );
        return None;
    }
    if let Err(reason) = env.verify_detailed() {
        log::error!(
            "host {:?} config failed verification (seqno={}): {reason}; ignoring host replica",
            expected_phase,
            env.seqno
        );
        return None;
    }
    Some(env.into_slot_doc())
}

/// Pick the highest-epoch disk replica at `seqno`, returning
/// `Err(Diverged { seqno })` if any disk at `seqno` holds different content.
fn pick_agreed_disk(
    docs: &[Option<(SlotDoc, u8)>],
    seqno: u64,
) -> Result<Option<SlotDoc>, ConfigStoreError> {
    let winner = docs
        .iter()
        .flatten()
        .filter(|(d, _)| d.seqno == seqno)
        .map(|(d, _)| d)
        .max_by_key(|d| d.epoch)
        .cloned();
    if let Some(ref w) = winner {
        for (d, _) in docs.iter().flatten() {
            if d.seqno == seqno && d.meta != w.meta {
                return Err(ConfigStoreError::Diverged { seqno });
            }
        }
    }
    Ok(winner)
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
/// replica (`H = NoHost` by default). Every method is an admin-path operation
/// (never on the hot data IO path).
pub struct ConfigMirror<D: BlockDev, H: HostConfigStore = NoHost> {
    /// Live config-bearing member disks paired with their cached slot states.
    disks: Vec<MirrorDisk<D>>,
    /// Optional host-side config replica (`None` when disabled).
    host: Option<H>,
    /// Mutable config/epoch/roll-forward state (`RefCell` never borrowed across `.await`).
    state: RefCell<MirrorMetaState>,
}

impl<D: BlockDev, H: HostConfigStore> ConfigMirror<D, H> {
    fn alloc_epoch(&self) -> Result<u64, ConfigStoreError> {
        let mut st = self.state.borrow_mut();
        let next = st
            .next_epoch
            .checked_add(1)
            .ok_or(ConfigStoreError::CounterOverflow)?;
        st.next_epoch = next;
        Ok(next)
    }

    /// Format-time: write `initial` at seqno 1 (`Committed`, `parent_hash = ZERO`)
    /// to every disk's slot 1 (`1 % 2`) and (if `host` is `Some`) `host.commit()`,
    /// then construct the mirror.
    pub async fn format(
        disks: Vec<(D, MetaGeometry)>,
        host: Option<H>,
        initial: ArrayMeta,
    ) -> Result<Self, ConfigStoreError> {
        initial.validate().map_err(ConfigStoreError::Invalid)?;
        let blob = canonical_meta_bytes(&initial)?;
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
                &initial.array_guid,
                1,
                1,
                CommitPhase::Committed,
                Hash128::ZERO,
                &blob,
                blob_hash,
            )
            .await?;
        }
        if let Some(ref host_store) = host {
            let env = ConfigEnvelope::new_with_hash(
                1,
                1,
                CommitPhase::Committed,
                Hash128::ZERO,
                blob_hash,
                initial.clone(),
            );
            host_store.commit(&env).await?;
        }

        let mirror_disks = disks
            .into_iter()
            .map(|(dev, geom)| MirrorDisk {
                dev,
                geom,
                slot: Cell::new(Some(DiskSlotState {
                    committed_seqno: 1,
                    committed_slot: 1,
                })),
            })
            .collect();
        Ok(Self {
            disks: mirror_disks,
            host,
            state: RefCell::new(MirrorMetaState {
                pending: PendingRollForward::default(),
                seqno: 1,
                committed_hash: blob_hash,
                parent_hash: Hash128::ZERO,
                next_seqno: 2,
                next_epoch: 1,
                current: initial,
            }),
        })
    }

    /// Phase 1 of assembly (strictly READ-ONLY): read **both** slots of every
    /// member disk plus `(committed, tentative)` from `host` (if `Some`), and
    /// deterministically resolve 2PC phase & lineage agreement.
    ///
    /// Always disk-authoritative when disk replicas exist; host-only when
    /// `disks.is_empty()`. Issues ZERO writes so callers can classify and drop
    /// `Failed`/ejected disks (via [`Self::retain_disks`]) before calling
    /// [`Self::roll_forward`].
    pub async fn read_agree(
        disks: Vec<(D, MetaGeometry)>,
        host: Option<H>,
        expect_guid: Option<&Guid>,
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
        if let Some(ref host_store) = host {
            if let Some(env) = host_store.read_committed().await?
                && let Some(doc) = validate_host_envelope(env, CommitPhase::Committed, expect_guid)
            {
                max_epoch = max_epoch.max(doc.epoch);
                max_observed_seqno = max_observed_seqno.max(doc.seqno);
                host_committed = Some(doc);
            }
            if let Some(env) = host_store.read_tentative().await? {
                host_tentative_present = true;
                if let Some(doc) = validate_host_envelope(env, CommitPhase::Tentative, expect_guid)
                {
                    max_epoch = max_epoch.max(doc.epoch);
                    max_observed_seqno = max_observed_seqno.max(doc.seqno);
                    if host_committed.as_ref().is_none_or(|c| doc.seqno > c.seqno) {
                        host_tentative = Some(doc);
                    }
                }
            }
        }

        // ---- Step 1: Highest Committed replica (Rows 1, 3, 4, 7, 8, 9, 10, 11) ----
        let max_disk_c_seq = disk_committed.iter().flatten().map(|(d, _)| d.seqno).max();
        let host_c_seq = host_committed.as_ref().map(|d| d.seqno);
        let max_c_seq = [max_disk_c_seq, host_c_seq].into_iter().flatten().max();

        let mut force_repropagate_host = false;
        let mut pending = PendingRollForward::default();

        let adopted: SlotDoc = if let Some(c_seq) = max_c_seq {
            // Row 9: Check all MemberDisks holding Committed(c_seq) agree on content.
            let disk_winner = pick_agreed_disk(&disk_committed, c_seq)?;

            // Row 8 & Row 11: Reconcile MemberDisk vs HostReplica at c_seq (always disk-authoritative).
            let (best_committed, best_is_host) = match (disk_winner, host_committed.as_ref()) {
                (Some(dw), Some(hc)) if hc.seqno == c_seq => {
                    if hc.meta != dw.meta {
                        log::error!(
                            "host config diverges from member disk at seqno {c_seq}; \
                             trusting member disk and overwriting host replica on roll-forward"
                        );
                        force_repropagate_host = true;
                    }
                    (dw, false)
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
            let max_t_seq = [max_disk_t_seq, host_t_seq].into_iter().flatten().max();

            if let Some(t_seq) = max_t_seq {
                // Check all MemberDisks holding Tentative(t_seq) agree on content
                // (catches single-writer seqno reuse such as `canary-config-reuse-seqno`
                // and Phase-1 split brain).
                let disk_t_winner = pick_agreed_disk(&disk_tentative, t_seq)?;
                let best_tentative = match (disk_t_winner, host_tentative.as_ref()) {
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
                    pending.tentative_discarded = true;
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
                    pending.tentative_discarded = true;
                    best_committed
                } else {
                    // Rows 5 & 6: Absent member of meta_S -> roll Tentative(t_seq) forward!
                    pending.tentative_rolled_forward = true;
                    best_tentative
                }
            } else {
                best_committed
            }
        } else {
            // Zero Committed slots anywhere; check if a valid Tentative exists.
            let max_disk_t_seq = disk_tentative.iter().flatten().map(|(t, _)| t.seqno).max();
            let host_t_seq = host_tentative.as_ref().map(|t| t.seqno);
            let max_t_seq = [max_disk_t_seq, host_t_seq].into_iter().flatten().max();
            let Some(t_seq) = max_t_seq else {
                return Err(ConfigStoreError::NoValidConfig);
            };
            let disk_t_winner = pick_agreed_disk(&disk_tentative, t_seq)?;
            pending.tentative_rolled_forward = true;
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
        let mirror_disks: Vec<MirrorDisk<D>> = disks
            .into_iter()
            .zip(disk_committed)
            .map(|((dev, geom), opt)| MirrorDisk {
                dev,
                geom,
                slot: Cell::new(opt.map(|(d, slot)| DiskSlotState {
                    committed_seqno: d.seqno,
                    committed_slot: slot,
                })),
            })
            .collect();

        pending.host_needs_commit = host.is_some()
            && (force_repropagate_host
                || host_committed
                    .as_ref()
                    .is_none_or(|hc| hc.seqno < adopted_seqno || hc.meta != adopted.meta));
        pending.host_needs_discard_tentative =
            host.is_some() && !pending.host_needs_commit && host_tentative_present;

        Ok(Self {
            disks: mirror_disks,
            host,
            state: RefCell::new(MirrorMetaState {
                pending,
                seqno: adopted_seqno,
                committed_hash: adopted.blob_hash,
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
        disks: Vec<(D, MetaGeometry)>,
        host: Option<H>,
        expect_guid: Option<&Guid>,
    ) -> Result<(Self, AssembleReport), ConfigStoreError> {
        let mirror = Self::read_agree(disks, host, expect_guid).await?;
        let report = mirror.roll_forward().await?;
        Ok((mirror, report))
    }

    /// Filter the mirror's disk list in place by index, preserving each
    /// retained disk's observed committed slot state. Call between
    /// [`Self::read_agree`] and [`Self::roll_forward`] so `Failed`
    /// and stale/ejected disks are never written during roll-forward.
    pub fn retain_disks(&mut self, mut keep: impl FnMut(usize) -> bool) {
        let mut idx = 0usize;
        self.disks.retain(|_| {
            let k = keep(idx);
            idx += 1;
            k
        });
    }

    /// Append a newly attached config-bearing member disk to the mirror set
    /// without disturbing surviving disks' cached slot states. Its committed
    /// slot is probed lazily before its first write.
    pub fn push_disk(&mut self, dev: D, geom: MetaGeometry) {
        self.disks.push(MirrorDisk {
            dev,
            geom,
            slot: Cell::new(None),
        });
    }

    /// Number of active config-bearing disks currently in this mirror set.
    pub fn disk_count(&self) -> usize {
        self.disks.len()
    }

    /// Phase 2 of assembly: roll the agreed `Committed` document forward onto
    /// every stale active disk (into `1 - committed_slot`) and promote or
    /// discard on `HostConfigStore` as needed.
    pub async fn roll_forward(&self) -> Result<AssembleReport, ConfigStoreError> {
        let (adopted_seqno, adopted_parent, current_hash, meta, pending, has_stale_disks) = {
            let st = self.state.borrow();
            let stale_disks = self
                .disks
                .iter()
                .filter(|d| d.slot.get().is_none_or(|s| s.committed_seqno < st.seqno))
                .count() as u64;
            let needed_epochs = stale_disks
                .checked_add(u64::from(st.pending.host_needs_commit))
                .ok_or(ConfigStoreError::CounterOverflow)?;
            if st.next_epoch.checked_add(needed_epochs).is_none() {
                return Err(ConfigStoreError::CounterOverflow);
            }
            (
                st.seqno,
                st.parent_hash,
                st.committed_hash,
                st.current.clone(),
                st.pending,
                stale_disks > 0,
            )
        };

        let blob = if has_stale_disks || pending.host_needs_commit {
            Some(canonical_meta_bytes(&meta)?)
        } else {
            None
        };
        let blob_hash = blob
            .as_ref()
            .map(|b| Hash128::from_u128(xxh3_128(b)))
            .unwrap_or(current_hash);

        let mut repropagated = Vec::new();
        for (i, disk) in self.disks.iter().enumerate() {
            let observed = disk.slot.get();
            if observed.is_none_or(|s| s.committed_seqno < adopted_seqno) {
                let target_slot = observed
                    .map(|s| 1 - s.committed_slot)
                    .unwrap_or((adopted_seqno % 2) as u8);
                let epoch = self.alloc_epoch()?;
                let win = disk.geom.config_slot(&disk.dev, target_slot)?;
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
                disk.slot.set(Some(DiskSlotState {
                    committed_seqno: adopted_seqno,
                    committed_slot: target_slot,
                }));
                repropagated.push(i);
            }
        }

        let mut host_repropagated = false;
        if let Some(ref host) = self.host {
            if pending.host_needs_commit {
                let epoch = self.alloc_epoch()?;
                let env = ConfigEnvelope::new_with_hash(
                    adopted_seqno,
                    epoch,
                    CommitPhase::Committed,
                    adopted_parent,
                    blob_hash,
                    meta,
                );
                host.commit(&env).await?;
                let mut st = self.state.borrow_mut();
                st.pending.host_needs_commit = false;
                st.pending.host_needs_discard_tentative = false;
                host_repropagated = true;
            } else if pending.host_needs_discard_tentative {
                host.discard_tentative().await?;
                self.state.borrow_mut().pending.host_needs_discard_tentative = false;
            }
        }

        {
            let mut st = self.state.borrow_mut();
            if blob.is_some() {
                st.committed_hash = blob_hash;
            }
            st.pending.tentative_discarded = false;
            st.pending.tentative_rolled_forward = false;
        }

        Ok(AssembleReport {
            adopted_seqno,
            torn_adopted: !repropagated.is_empty()
                || host_repropagated
                || pending.tentative_rolled_forward,
            repropagated,
            host_repropagated,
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

    /// Reference to the attached [`HostConfigStore`], if any.
    pub fn host(&self) -> Option<&H> {
        self.host.as_ref()
    }

    /// Mutable reference to the attached [`HostConfigStore`], if any.
    pub fn host_mut(&mut self) -> Option<&mut H> {
        self.host.as_mut()
    }

    /// Replace the mirror's disk set (admin path: a member died or a spare
    /// was adopted). Future updates fan out to exactly these disks; unknown
    /// per-disk committed slots are probed lazily before writing so
    /// `1 - committed_slot` alternation is always preserved.
    pub fn set_disks(&mut self, disks: Vec<(D, MetaGeometry)>) {
        self.disks = disks
            .into_iter()
            .map(|(dev, geom)| MirrorDisk {
                dev,
                geom,
                slot: Cell::new(None),
            })
            .collect();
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

        next.validate()
            .map_err(|e| (None, ConfigStoreError::Invalid(e)))?;
        let blob = canonical_meta_bytes(&next).map_err(|e| (None, e))?;
        let blob_hash = Hash128::from_u128(xxh3_128(&blob));

        // Fail fast before allocating seqno or touching any replica if the
        // serialized document exceeds any disk's config slot capacity.
        for (i, disk) in self.disks.iter().enumerate() {
            let cap = disk
                .geom
                .config_slot_bytes()
                .saturating_sub(PAGE_SIZE as u64);
            if blob.is_empty() || blob.len() as u64 > cap {
                return Err((Some(i), ConfigStoreError::TooLarge));
            }
        }

        // Pre-check epoch counter for 2 epochs per active replica (Phase 1 + Phase 2).
        let active_replicas = self.disks.len() + usize::from(self.host.is_some());
        let epochs_needed = (active_replicas as u64)
            .checked_mul(2)
            .ok_or((None, ConfigStoreError::CounterOverflow))?;
        let seqno = {
            #[allow(unused_mut)]
            let mut st = self.state.borrow_mut();
            if st.next_epoch.checked_add(epochs_needed).is_none() {
                return Err((None, ConfigStoreError::CounterOverflow));
            }

            // Allocate the seqno monotonically BEFORE touching any replica so a
            // partial failure followed by a different edit NEVER reuses the same
            // seqno.
            #[cfg(not(feature = "canary-config-reuse-seqno"))]
            let seqno = {
                let s = st.next_seqno;
                let next_after = s
                    .checked_add(1)
                    .ok_or((None, ConfigStoreError::CounterOverflow))?;
                st.next_seqno = next_after;
                s
            };
            // CANARY: reuses committed `seqno + 1` instead of monotonic `next_seqno`.
            // Never ships enabled.
            #[cfg(feature = "canary-config-reuse-seqno")]
            let seqno = st
                .seqno
                .checked_add(1)
                .filter(|&s| s < u64::MAX)
                .ok_or((None, ConfigStoreError::CounterOverflow))?;
            seqno
        };

        // Resolve per-disk target slots (`1 - committed_slot`), lazily probing
        // any disk whose slot cache is `None` (e.g. from `push_disk` / `set_disks`).
        let mut target_slots: Vec<u8> = Vec::with_capacity(self.disks.len());
        for (i, disk) in self.disks.iter().enumerate() {
            let committed_slot = match disk.slot.get() {
                Some(st) => Some(st.committed_slot),
                None => {
                    let probed = read_best_with_slot(&disk.dev, &disk.geom, Some(&next.array_guid))
                        .await
                        .map_err(|e| (Some(i), e))?;
                    if let Some((doc, slot)) = probed {
                        if doc.phase == CommitPhase::Committed {
                            disk.slot.set(Some(DiskSlotState {
                                committed_seqno: doc.seqno,
                                committed_slot: slot,
                            }));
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
            // `disk.slot` is NOT updated here so `committed_slot` stays intact
            // even if Phase 1 fails partway and a follow-up update retries.
            for (i, disk) in self.disks.iter().enumerate() {
                let epoch = self.alloc_epoch().map_err(|e| (None, e))?;
                let win = disk
                    .geom
                    .config_slot(&disk.dev, target_slots[i])
                    .map_err(|e| (Some(i), ConfigStoreError::Dev(e)))?;
                write_slot_raw(
                    &win,
                    &next.array_guid,
                    seqno,
                    epoch,
                    CommitPhase::Tentative,
                    parent_hash,
                    &blob,
                    blob_hash,
                )
                .await
                .map_err(|e| (Some(i), e))?;
            }
            if let Some(ref host) = self.host {
                let epoch = self.alloc_epoch().map_err(|e| (None, e))?;
                let tentative_env = ConfigEnvelope::new_with_hash(
                    seqno,
                    epoch,
                    CommitPhase::Tentative,
                    parent_hash,
                    blob_hash,
                    next.clone(),
                );
                host.write_tentative(&tentative_env)
                    .await
                    .map_err(|e| (None, ConfigStoreError::Dev(e)))?;
            }
        }

        // ---- Phase 2: Commit (`Committed`) — page-0 flip + flush on disks, then host ----
        // Once Phase 1 has durably prepared every active replica, complete
        // Phase 2 across ALL remaining non-failed replicas instead of stopping at
        // the first error so healthy peers and the host are not left at `Tentative`.
        // If ANY replica wrote `Committed` (even if another replica failed or
        // `flush()` errored after `write_at(0)`), advance RAM state before
        // returning the error so retries descend from `(seqno, blob_hash)`.
        //
        // Under `canary-2pc-skip-prepare` (never ships enabled), Phase 1 was
        // skipped and Phase 2 writes full `Committed` slots directly, failing
        // fast on the first replica error to expose the split-brain bug.
        let mut any_committed = false;
        let mut phase2_err: Option<(Option<usize>, ConfigStoreError)> = None;

        for (i, disk) in self.disks.iter().enumerate() {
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
            let win = match disk.geom.config_slot(&disk.dev, target_slot) {
                Ok(w) => w,
                Err(e) => {
                    if cfg!(feature = "canary-2pc-skip-prepare") {
                        return Err((Some(i), ConfigStoreError::Dev(e)));
                    }
                    record_phase2_error(&mut phase2_err, Some(i), ConfigStoreError::Dev(e));
                    continue;
                }
            };
            #[cfg(not(feature = "canary-2pc-skip-prepare"))]
            let (header_written, res) = write_slot_header_only(
                &win,
                &next.array_guid,
                seqno,
                epoch,
                CommitPhase::Committed,
                blob.len() as u64,
                blob_hash,
                parent_hash,
            )
            .await;
            #[cfg(feature = "canary-2pc-skip-prepare")]
            let (header_written, res) = match write_slot_raw(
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
            {
                Ok(()) => (true, Ok(())),
                Err(e) => return Err((Some(i), e)),
            };

            any_committed |= header_written;
            match res {
                Ok(()) => {
                    disk.slot.set(Some(DiskSlotState {
                        committed_seqno: seqno,
                        committed_slot: target_slot,
                    }));
                }
                Err(e) => record_phase2_error(&mut phase2_err, Some(i), e),
            }
        }

        if let Some(ref host) = self.host {
            match self.alloc_epoch() {
                Ok(epoch) => {
                    let committed_env = ConfigEnvelope::new_with_hash(
                        seqno,
                        epoch,
                        CommitPhase::Committed,
                        parent_hash,
                        blob_hash,
                        next.clone(),
                    );
                    match host.commit(&committed_env).await {
                        Ok(()) => any_committed = true,
                        Err(e) => {
                            let err = ConfigStoreError::Dev(e);
                            if cfg!(feature = "canary-2pc-skip-prepare") {
                                return Err((None, err));
                            }
                            record_phase2_error(&mut phase2_err, None, err);
                        }
                    }
                }
                Err(e) => {
                    if cfg!(feature = "canary-2pc-skip-prepare") {
                        return Err((None, e));
                    }
                    record_phase2_error(&mut phase2_err, None, e);
                }
            }
        }

        if any_committed || phase2_err.is_none() {
            // ---- Commit in RAM ----
            let mut st = self.state.borrow_mut();
            st.seqno = seqno;
            st.committed_hash = blob_hash;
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
        let g = MetaGeometry::for_data(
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
        assert_eq!(env.verify_detailed(), Ok(()));
        // Pretty-printed JSON preserves exact canonical blob_hash.
        let pretty = serde_json::to_string_pretty(&env).unwrap();
        let parsed: ConfigEnvelope = serde_json::from_str(&pretty).unwrap();
        assert_eq!(parsed, env);
        assert!(parsed.verify());
        assert_eq!(parsed.verify_detailed(), Ok(()));

        // Tampering any header field invalidates envelope_hash.
        let mut bad = env.clone();
        bad.seqno += 1;
        assert!(!bad.verify());
        assert!(bad.verify_detailed().is_err());

        // Format-version mismatch fails detailed check.
        let mut bad_ver = env.clone();
        bad_ver.format_version += 1;
        bad_ver.envelope_hash = ConfigEnvelope::compute_envelope_hash(
            bad_ver.format_version,
            bad_ver.seqno,
            bad_ver.epoch,
            bad_ver.phase,
            bad_ver.parent_hash,
            bad_ver.blob_hash,
        );
        assert!(!bad_ver.verify());
        assert!(
            bad_ver
                .verify_detailed()
                .unwrap_err()
                .contains("format_version")
        );

        // Tampering meta invalidates blob_hash.
        let mut bad = env.clone();
        bad.meta.array_name = "tampered".into();
        assert!(!bad.verify());
        assert!(bad.verify_detailed().unwrap_err().contains("blob_hash"));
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
        let geom = MetaGeometry::for_data(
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
            let err = match ConfigMirror::read_agree(
                vec![(dev, geom)],
                None::<NoHost>,
                Some(&m.array_guid),
            )
            .await
            {
                Err(e) => e,
                Ok(_) => panic!("expected CounterOverflow for seqno == u64::MAX"),
            };
            assert!(matches!(err, ConfigStoreError::CounterOverflow));

            // 2. epoch == u64::MAX rejected at read_agree.
            let dev = MemDev::new(part_len);
            write_next(&dev, &geom, 1, u64::MAX, &m).await.unwrap();
            let err = match ConfigMirror::read_agree(
                vec![(dev, geom)],
                None::<NoHost>,
                Some(&m.array_guid),
            )
            .await
            {
                Err(e) => e,
                Ok(_) => panic!("expected CounterOverflow for epoch == u64::MAX"),
            };
            assert!(matches!(err, ConfigStoreError::CounterOverflow));

            // 3. seqno == u64::MAX - 1 opens cleanly, but update() rejects
            //    overflowing next_seqno instead of panicking or wrapping.
            let dev = MemDev::new(part_len);
            write_next(&dev, &geom, u64::MAX - 1, 1, &m).await.unwrap();
            let mirror =
                ConfigMirror::read_agree(vec![(dev, geom)], None::<NoHost>, Some(&m.array_guid))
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
                None::<NoHost>,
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
            let mirror = ConfigMirror::read_agree(
                vec![(d0, geom), (d1, geom)],
                None::<NoHost>,
                Some(&m.array_guid),
            )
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
    fn push_disk_and_retain_disks_preserve_slot_cache() {
        smol::block_on(async {
            let (m, geom) = slot_meta();
            let part_len = geom.meta_len() as usize;
            let d0 = MemDev::new(part_len);
            let d1 = MemDev::new(part_len);
            let d2 = MemDev::new(part_len);

            // Seed d2 with an initial slot 1 commit so lazy probe finds slot 1 -> targets slot 0.
            write_next(&d2, &geom, 1, 1, &m).await.unwrap();

            let mut mirror = ConfigMirror::format(
                vec![(d0.clone(), geom), (d1.clone(), geom)],
                None::<NoHost>,
                m.clone(),
            )
            .await
            .unwrap();
            assert!(mirror.host().is_none());
            assert!(mirror.host_mut().is_none());
            assert_eq!(mirror.disk_count(), 2);

            // Commit seqno 2 -> slot 0 on d0 and d1.
            assert_eq!(
                mirror
                    .update(|doc| doc.array_name = "tank-v2".into())
                    .await
                    .unwrap(),
                2
            );

            // Drop d0, keep d1, push d2 -> d1's slot cache (seqno=2, slot=0) stays intact!
            mirror.retain_disks(|i| i == 1);
            assert_eq!(mirror.disk_count(), 1);
            mirror.push_disk(d2.clone(), geom);
            assert_eq!(mirror.disk_count(), 2);
            assert_eq!(
                mirror.disks[0].slot.get(),
                Some(DiskSlotState {
                    committed_seqno: 2,
                    committed_slot: 0,
                })
            );
            assert_eq!(mirror.disks[1].slot.get(), None);

            // Commit seqno 3 -> d1 lands in slot 1 (preserving slot 0 seqno 2);
            // d2 lazily probes slot 1 (seqno 1) and lands in slot 0 (preserving slot 1 seqno 1).
            assert_eq!(
                mirror
                    .update(|doc| doc.array_name = "tank-v3".into())
                    .await
                    .unwrap(),
                3
            );
            assert_eq!(
                read_slot(&geom.config_slot(&d1, 0).unwrap(), None)
                    .await
                    .unwrap()
                    .unwrap()
                    .seqno,
                2
            );
            assert_eq!(
                read_slot(&geom.config_slot(&d1, 1).unwrap(), None)
                    .await
                    .unwrap()
                    .unwrap()
                    .seqno,
                3
            );
            assert_eq!(
                read_slot(&geom.config_slot(&d2, 1).unwrap(), None)
                    .await
                    .unwrap()
                    .unwrap()
                    .seqno,
                1
            );
            assert_eq!(
                read_slot(&geom.config_slot(&d2, 0).unwrap(), None)
                    .await
                    .unwrap()
                    .unwrap()
                    .seqno,
                3
            );
        });
    }

    #[derive(Clone)]
    struct MemHostState {
        committed: Option<ConfigEnvelope>,
        tentative: Option<ConfigEnvelope>,
        discard_calls: usize,
    }

    #[derive(Clone)]
    struct MemHostStore {
        state: std::rc::Rc<RefCell<MemHostState>>,
    }

    impl MemHostStore {
        fn new() -> Self {
            Self {
                state: std::rc::Rc::new(RefCell::new(MemHostState {
                    committed: None,
                    tentative: None,
                    discard_calls: 0,
                })),
            }
        }

        fn set_committed(&self, env: Option<ConfigEnvelope>) {
            self.state.borrow_mut().committed = env;
        }

        fn set_tentative(&self, env: Option<ConfigEnvelope>) {
            self.state.borrow_mut().tentative = env;
        }

        fn committed(&self) -> Option<ConfigEnvelope> {
            self.state.borrow().committed.clone()
        }

        fn tentative(&self) -> Option<ConfigEnvelope> {
            self.state.borrow().tentative.clone()
        }

        fn discard_calls(&self) -> usize {
            self.state.borrow().discard_calls
        }
    }

    impl HostConfigStore for MemHostStore {
        async fn read_committed(&self) -> Result<Option<ConfigEnvelope>, DevError> {
            Ok(self.state.borrow().committed.clone())
        }

        async fn read_tentative(&self) -> Result<Option<ConfigEnvelope>, DevError> {
            Ok(self.state.borrow().tentative.clone())
        }

        async fn write_tentative(&self, env: &ConfigEnvelope) -> Result<(), DevError> {
            self.state.borrow_mut().tentative = Some(env.clone());
            Ok(())
        }

        async fn commit(&self, env: &ConfigEnvelope) -> Result<(), DevError> {
            let mut st = self.state.borrow_mut();
            st.committed = Some(env.clone());
            st.tentative = None;
            Ok(())
        }

        async fn discard_tentative(&self) -> Result<(), DevError> {
            let mut st = self.state.borrow_mut();
            st.tentative = None;
            st.discard_calls += 1;
            Ok(())
        }
    }

    fn three_member_slot_meta() -> (ArrayMeta, MetaGeometry) {
        let (mut m, geom) = slot_meta();
        m.members = vec![
            member(1, "d0", MemberRole::Data, geom),
            member(2, "d1", MemberRole::Data, geom),
            member(3, "p0", MemberRole::Parity, geom),
        ];
        (m, geom)
    }

    #[test]
    fn zero_committed_with_disk_tentative_rolls_forward() {
        smol::block_on(async {
            let (m, geom) = slot_meta();
            let part_len = geom.meta_len() as usize;
            let d0 = MemDev::new(part_len);
            let d1 = MemDev::new(part_len);

            // Simulate an initial Phase-1 crash: zero Committed slots anywhere,
            // only d0 has a durable Tentative(seqno=1).
            let win0 = geom.config_slot(&d0, 1).unwrap();
            write_slot_with_phase(&win0, 1, 1, CommitPhase::Tentative, Hash128::ZERO, &m)
                .await
                .unwrap();

            let host = MemHostStore::new();
            let mirror = ConfigMirror::read_agree(
                vec![(d0.clone(), geom), (d1.clone(), geom)],
                Some(host.clone()),
                Some(&m.array_guid),
            )
            .await
            .unwrap();
            assert!(mirror.host().is_some());
            assert_eq!(mirror.seqno(), 1);
            assert_eq!(mirror.current(), m);

            let report = mirror.roll_forward().await.unwrap();
            assert!(report.tentative_rolled_forward);
            assert!(!report.tentative_discarded);
            assert_eq!(report.adopted_seqno, 1);
            assert!(report.torn_adopted);
            assert_eq!(report.repropagated, vec![0, 1]);
            assert!(report.host_repropagated);

            for dev in [&d0, &d1] {
                let doc = read_best(dev, &geom, Some(&m.array_guid))
                    .await
                    .unwrap()
                    .unwrap();
                assert_eq!(doc.phase, CommitPhase::Committed);
                assert_eq!(doc.seqno, 1);
                assert_eq!(doc.meta, m);
            }
            let hc = host.committed().unwrap();
            assert_eq!(hc.phase, CommitPhase::Committed);
            assert_eq!(hc.seqno, 1);
            assert_eq!(hc.meta, m);
            assert!(host.tentative().is_none());
        });
    }

    #[test]
    fn zero_committed_with_host_only_tentative_rolls_forward() {
        smol::block_on(async {
            let (m, geom) = slot_meta();
            let part_len = geom.meta_len() as usize;
            let d0 = MemDev::new(part_len); // missing
            let d1 = MemDev::new(part_len); // corrupt tentative

            let win1 = geom.config_slot(&d1, 1).unwrap();
            write_slot_with_phase(&win1, 1, 1, CommitPhase::Tentative, Hash128::ZERO, &m)
                .await
                .unwrap();
            let mut corrupt = AlignedBuf::new(PAGE_SIZE);
            win1.read_at(0, &mut corrupt).await.unwrap();
            corrupt.as_mut_slice()[100] ^= 0xFF;
            win1.write_at(0, &corrupt).await.unwrap();

            let host = MemHostStore::new();
            let t_env = ConfigEnvelope::new(1, 2, CommitPhase::Tentative, Hash128::ZERO, m.clone())
                .unwrap();
            host.set_tentative(Some(t_env));

            let (mirror, report) = ConfigMirror::assemble(
                vec![(d0.clone(), geom), (d1.clone(), geom)],
                Some(host.clone()),
                Some(&m.array_guid),
            )
            .await
            .unwrap();

            assert!(report.tentative_rolled_forward);
            assert!(!report.tentative_discarded);
            assert_eq!(report.adopted_seqno, 1);
            assert!(report.torn_adopted);
            assert!(report.host_repropagated);
            assert_eq!(report.repropagated, vec![0, 1]);
            assert_eq!(mirror.seqno(), 1);
            assert_eq!(mirror.current(), m);

            for dev in [&d0, &d1] {
                let doc = read_best(dev, &geom, Some(&m.array_guid))
                    .await
                    .unwrap()
                    .unwrap();
                assert_eq!(doc.phase, CommitPhase::Committed);
                assert_eq!(doc.seqno, 1);
                assert_eq!(doc.meta, m);
            }
            let hc = host.committed().unwrap();
            assert_eq!(hc.phase, CommitPhase::Committed);
            assert_eq!(hc.seqno, 1);
            assert_eq!(hc.meta, m);
            assert!(host.tentative().is_none());
        });
    }

    #[test]
    fn zero_committed_diverged_disk_tentative_errors() {
        smol::block_on(async {
            let (m1, geom) = slot_meta();
            let mut m2 = m1.clone();
            m2.array_name = "tank-diverged".into();
            let part_len = geom.meta_len() as usize;
            let d0 = MemDev::new(part_len);
            let d1 = MemDev::new(part_len);

            write_slot_with_phase(
                &geom.config_slot(&d0, 1).unwrap(),
                1,
                1,
                CommitPhase::Tentative,
                Hash128::ZERO,
                &m1,
            )
            .await
            .unwrap();
            write_slot_with_phase(
                &geom.config_slot(&d1, 1).unwrap(),
                1,
                1,
                CommitPhase::Tentative,
                Hash128::ZERO,
                &m2,
            )
            .await
            .unwrap();

            let err = match ConfigMirror::read_agree(
                vec![(d0, geom), (d1, geom)],
                None::<NoHost>,
                Some(&m1.array_guid),
            )
            .await
            {
                Err(e) => e,
                Ok(_) => panic!("expected Diverged for diverging disk Tentatives"),
            };
            assert!(matches!(err, ConfigStoreError::Diverged { seqno: 1 }));
        });
    }

    #[test]
    fn zero_committed_and_zero_tentative_returns_no_valid_config() {
        smol::block_on(async {
            let (m, geom) = slot_meta();
            let part_len = geom.meta_len() as usize;
            let d0 = MemDev::new(part_len);
            let d1 = MemDev::new(part_len);

            let err = match ConfigMirror::read_agree(
                vec![(d0.clone(), geom), (d1.clone(), geom)],
                Some(MemHostStore::new()),
                Some(&m.array_guid),
            )
            .await
            {
                Err(e) => e,
                Ok(_) => panic!("expected NoValidConfig with empty host store"),
            };
            assert!(matches!(err, ConfigStoreError::NoValidConfig));

            let err = match ConfigMirror::read_agree(
                vec![(d0, geom), (d1, geom)],
                None::<NoHost>,
                Some(&m.array_guid),
            )
            .await
            {
                Err(e) => e,
                Ok(_) => panic!("expected NoValidConfig with NoHost"),
            };
            assert!(matches!(err, ConfigStoreError::NoValidConfig));
        });
    }

    #[test]
    fn orphaned_tentative_with_absent_member_lineage_diverged_and_host_discard() {
        smol::block_on(async {
            let (m1, geom) = three_member_slot_meta();
            let h1 = canonical_meta_hash(&m1).unwrap();

            // Branch A: seqno 2 committed on d0 (and d1 in host-only subcase).
            let mut m2a = m1.clone();
            m2a.array_name = "tank-a".into();
            push_lineage(&mut m2a.lineage, 1, h1);

            // Branch B: forked seqno 2 -> tentative seqno 3 (does NOT descend from m2a).
            let mut m2b = m1.clone();
            m2b.array_name = "tank-b".into();
            push_lineage(&mut m2b.lineage, 1, h1);
            let h2b = canonical_meta_hash(&m2b).unwrap();

            let mut m3b = m2b.clone();
            m3b.array_name = "tank-b-next".into();
            push_lineage(&mut m3b.lineage, 2, h2b);

            let part_len = geom.meta_len() as usize;

            // 1. Orphaned Tentative(3) from MemberDisk while p0 is absent -> LineageDiverged.
            let d0 = MemDev::new(part_len);
            let d1 = MemDev::new(part_len);
            write_slot_with_phase(
                &geom.config_slot(&d0, 0).unwrap(),
                2,
                2,
                CommitPhase::Committed,
                h1,
                &m2a,
            )
            .await
            .unwrap();
            write_slot_with_phase(
                &geom.config_slot(&d1, 1).unwrap(),
                1,
                1,
                CommitPhase::Committed,
                Hash128::ZERO,
                &m1,
            )
            .await
            .unwrap();
            write_slot_with_phase(
                &geom.config_slot(&d1, 0).unwrap(),
                3,
                3,
                CommitPhase::Tentative,
                h2b,
                &m3b,
            )
            .await
            .unwrap();

            let err = match ConfigMirror::read_agree(
                vec![(d0, geom), (d1, geom)],
                Some(MemHostStore::new()),
                Some(&m1.array_guid),
            )
            .await
            {
                Err(e) => e,
                Ok(_) => panic!("expected LineageDiverged for orphaned disk Tentative"),
            };
            assert!(matches!(
                err,
                ConfigStoreError::LineageDiverged {
                    older_seq: 2,
                    newer_seq: 3
                }
            ));

            // 2. Orphaned Tentative(3) ONLY in HostConfigStore while p0 is absent ->
            //    discards orphaned host tentative and preserves best_committed (seqno 2).
            let d0 = MemDev::new(part_len);
            let d1 = MemDev::new(part_len);
            for dev in [&d0, &d1] {
                write_slot_with_phase(
                    &geom.config_slot(dev, 0).unwrap(),
                    2,
                    2,
                    CommitPhase::Committed,
                    h1,
                    &m2a,
                )
                .await
                .unwrap();
            }
            let host = MemHostStore::new();
            host.set_committed(Some(
                ConfigEnvelope::new(2, 2, CommitPhase::Committed, h1, m2a.clone()).unwrap(),
            ));
            host.set_tentative(Some(
                ConfigEnvelope::new(3, 5, CommitPhase::Tentative, h2b, m3b).unwrap(),
            ));

            let mirror = ConfigMirror::read_agree(
                vec![(d0, geom), (d1, geom)],
                Some(host.clone()),
                Some(&m1.array_guid),
            )
            .await
            .unwrap();
            assert_eq!(mirror.seqno(), 2);
            assert_eq!(mirror.current(), m2a);

            let report = mirror.roll_forward().await.unwrap();
            assert_eq!(report.adopted_seqno, 2);
            assert!(report.tentative_discarded);
            assert!(!report.tentative_rolled_forward);
            assert!(report.repropagated.is_empty());
            assert!(!report.host_repropagated);
            assert!(!report.torn_adopted);
            assert_eq!(host.discard_calls(), 1);
            assert!(host.tentative().is_none());
            assert_eq!(host.committed().unwrap().meta, m2a);
        });
    }
}
