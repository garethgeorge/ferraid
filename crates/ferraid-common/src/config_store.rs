//! The on-disk mirrored config store: [`ArrayMeta`] persisted in the A/B
//! config slots of every member disk's tail metadata region.
//!
//! # Slot layout (one slot = a [`WindowedDev`] of `config_slot_bytes`)
//!
//! ```text
//! page 0    ConfigHeader SVP page: array_guid, seqno, blob_len, XXH3(blob)
//! page 1..  raw serde_json blob of the ArrayMeta, zero-padded to pages
//! ```
//!
//! Blob pages are deliberately NOT SVPs: the header's blob hash covers every
//! blob byte, so a torn write anywhere in the slot (header or blob)
//! invalidates the WHOLE slot atomically and the reader falls back to the
//! other slot. Write order within a slot: blob pages first, header page
//! last, then flush — a header can never validate against unwritten blob
//! bytes even before the flush.
//!
//! # Versioning and the A/B discipline
//!
//! The version counter (`seqno`) lives in the header, not the JSON.
//! **`slot(seqno) = seqno % 2`** — consecutive seqnos alternate slots, so
//! writing version N+1 never touches the slot holding live version N; the
//! fallback a torn write lands on is always the previous committed version.
//!
//! # Update / agreement protocol (the mirror layer)
//!
//! Single writer (the daemon). A **committed** update wrote seqno N+1 to
//! every live member and flushed them all before the writer proceeded, so
//! any future assembly whose disk set intersects the old live set sees it.
//! Assembly therefore adopts **the highest valid seqno found on any disk**
//! and ROLLS FORWARD (re-propagates it to stale disks):
//!
//! - A seqno present on only some disks is a torn admin update; completing
//!   it and never-having-started are both consistent outcomes, and
//!   roll-forward is monotone — a returning stale disk can never override.
//!   Rolling *back* is the dangerous direction (an offline disk could
//!   "resurrect" a rolled-back doc later).
//! - Majority voting is actively wrong here: a legal degraded subset could
//!   out-vote the newest committed doc.
//! - Two disks presenting the SAME seqno with DIFFERENT content is
//!   impossible under the single-writer discipline ⇒ [`ConfigStoreError::
//!   Diverged`], manual intervention, never guessed at.

use std::cell::RefCell;

use xxhash_rust::xxh3::xxh3_128;

use crate::blockdev::{AlignedBuf, BlockDev, DevError};
use crate::dev_adapters::WindowedDev;
use crate::format::svp::{self, PAGE_SIZE, PageRole, seal_page};
use crate::meta::{ArrayMeta, Guid};
use crate::meta_region::MetaGeometry;

// ---- header payload codec (fixed little-endian) -------------------------
//
// [0..32)   array_guid (full; bytes 0..16 must equal the SVP header uuid)
// [32..40)  seqno     u64
// [40..48)  blob_len  u64
// [48..64)  xxh3-128 of the exact blob bytes (seed 0), little-endian
// [64..80)  reserved (zero)

const HDR_LEN: usize = 80;

/// One decoded, fully-validated config slot.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SlotDoc {
    pub seqno: u64,
    /// SVP epoch of the header page (tiebreak only; unique seqnos make it
    /// unreachable in practice).
    pub epoch: u64,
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
    /// No disk in the mirror set yielded any valid config slot.
    NoValidConfig,
    /// Two disks present the same seqno with different content — split
    /// brain or corruption; manual intervention (see module docs).
    Diverged { seqno: u64 },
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
            ConfigStoreError::NoValidConfig => f.write_str("no valid config slot on any disk"),
            ConfigStoreError::Diverged { seqno } => write!(
                f,
                "config seqno {seqno} has divergent content across disks (split brain?)"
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

fn encode_header(guid: &Guid, seqno: u64, blob: &[u8]) -> Vec<u8> {
    let mut b = vec![0u8; HDR_LEN];
    b[0..32].copy_from_slice(&guid.0);
    b[32..40].copy_from_slice(&seqno.to_le_bytes());
    b[40..48].copy_from_slice(&(blob.len() as u64).to_le_bytes());
    b[48..64].copy_from_slice(&xxh3_128(blob).to_le_bytes());
    b
}

struct DecodedHeader {
    guid: Guid,
    seqno: u64,
    blob_len: u64,
    blob_hash: [u8; 16],
}

fn decode_header(svp_uuid: &[u8; 16], payload: &[u8]) -> Option<DecodedHeader> {
    if payload.len() < HDR_LEN {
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
    Some(DecodedHeader {
        guid,
        seqno,
        blob_len,
        blob_hash,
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
    if xxh3_128(&blob).to_le_bytes() != hdr.blob_hash {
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
        meta,
    }))
}

/// Write `meta` at `seqno` into one slot: blob pages, then the header page,
/// then flush. The caller picks the slot (`seqno % 2`) and the SVP epoch.
pub async fn write_slot<D: BlockDev>(
    win: &WindowedDev<D>,
    seqno: u64,
    epoch: u64,
    meta: &ArrayMeta,
) -> Result<(), ConfigStoreError> {
    meta.validate().map_err(ConfigStoreError::Invalid)?;
    let blob = serde_json::to_vec(meta).map_err(|e| ConfigStoreError::Encode(e.to_string()))?;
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
        &meta.array_guid.uuid16(),
        epoch,
        &encode_header(&meta.array_guid, seqno, &blob),
        buf.as_mut_slice(),
    )
    .expect("header payload fits");
    win.write_at(0, &buf).await?;
    // …then make the slot durable.
    win.flush().await?;
    Ok(())
}

/// Read the best (highest-seqno valid) slot on one disk's tail region,
/// returning both the decoded document and the slot index (`0` or `1`) it
/// came from so callers can write the next version to `1 - slot`.
pub async fn read_best_with_slot<D: BlockDev>(
    dev: &D,
    geom: &MetaGeometry,
    expect_guid: Option<&Guid>,
) -> Result<Option<(SlotDoc, u8)>, ConfigStoreError> {
    let mut best: Option<(SlotDoc, u8)> = None;
    for slot in 0..2u8 {
        let win = geom.config_slot(dev, slot)?;
        if let Some(doc) = read_slot(&win, expect_guid).await?
            && best
                .as_ref()
                .is_none_or(|(b, _)| (doc.seqno, doc.epoch) > (b.seqno, b.epoch))
        {
            best = Some((doc, slot));
        }
    }
    Ok(best)
}

/// Read the best (highest-seqno valid) slot on one disk's tail region.
pub async fn read_best<D: BlockDev>(
    dev: &D,
    geom: &MetaGeometry,
    expect_guid: Option<&Guid>,
) -> Result<Option<SlotDoc>, ConfigStoreError> {
    Ok(read_best_with_slot(dev, geom, expect_guid)
        .await?
        .map(|(doc, _)| doc))
}

/// Write `meta` at `seqno` to its slot (`seqno % 2`) on one disk.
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
    /// True if the adopted seqno was not present on every disk (a torn
    /// update was completed by this assembly).
    pub torn_adopted: bool,
}

/// The mirrored-config protocol over the member disks the daemon has open.
/// Every method is an admin-path operation (never on the IO path).
pub struct ConfigMirror<D: BlockDev> {
    /// `(disk, its tail geometry)` for every LIVE member being mirrored to.
    disks: Vec<(D, MetaGeometry)>,
    /// Parallel to `disks`: `Some((seqno, live_slot))` for the most recent
    /// valid slot observed or written on each disk (`None` if blank or reset
    /// via `set_disks`, in which case the next write probes `read_best_with_slot`
    /// so it always targets `1 - live_slot` and never clobbers a disk's sole
    /// valid slot even if a failed update skipped a seqno).
    disk_slots: RefCell<Vec<Option<(u64, u8)>>>,
    /// The latest seqno committed to ALL disks in `disks`.
    seqno: RefCell<u64>,
    /// Next seqno to allocate on `update()`. Incremented monotonically on
    /// every ATTEMPT (before writing disk 0) so a partially-failed update's
    /// seqno is NEVER reused for a different `ArrayMeta` (preventing
    /// `ConfigStoreError::Diverged` split-brain).
    #[cfg_attr(feature = "canary-config-reuse-seqno", allow(dead_code))]
    next_seqno: RefCell<u64>,
    /// Monotonic SVP epoch for header pages (shared across disks; only a
    /// tiebreak).
    next_epoch: RefCell<u64>,
    current: RefCell<ArrayMeta>,
}

impl<D: BlockDev> ConfigMirror<D> {
    /// Format-time: write `meta` at seqno 1 to every disk's slot 1 (`1 % 2`),
    /// then construct the mirror.
    pub async fn format(
        disks: Vec<(D, MetaGeometry)>,
        meta: ArrayMeta,
    ) -> Result<Self, ConfigStoreError> {
        meta.validate().map_err(ConfigStoreError::Invalid)?;
        for (dev, geom) in &disks {
            write_next(dev, geom, 1, 1, &meta).await?;
        }
        let slots = vec![Some((1, 1)); disks.len()];
        Ok(Self {
            disks,
            disk_slots: RefCell::new(slots),
            seqno: RefCell::new(1),
            next_seqno: RefCell::new(2),
            next_epoch: RefCell::new(1),
            current: RefCell::new(meta),
        })
    }

    /// Phase 1 of assembly (strictly READ-ONLY): read every disk's best config
    /// slot, adopt the highest valid seqno found on any disk, and error on
    /// same-seqno content divergence (`Diverged`). Issues ZERO writes so
    /// callers can classify and drop `Failed`/ejected disks (via
    /// [`Self::retain_disks`]) before calling [`Self::roll_forward`].
    pub async fn read_agree(
        disks: Vec<(D, MetaGeometry)>,
        expect_guid: Option<&Guid>,
    ) -> Result<Self, ConfigStoreError> {
        let mut per_disk: Vec<Option<(SlotDoc, u8)>> = Vec::with_capacity(disks.len());
        for (dev, geom) in &disks {
            per_disk.push(read_best_with_slot(dev, geom, expect_guid).await?);
        }

        let best = per_disk
            .iter()
            .flatten()
            .map(|(d, _)| d)
            .max_by_key(|d| (d.seqno, d.epoch))
            .cloned()
            .ok_or(ConfigStoreError::NoValidConfig)?;
        // Same seqno, different content ⇒ split brain. Never guess.
        for (doc, _) in per_disk.iter().flatten() {
            if doc.seqno == best.seqno && doc.meta != best.meta {
                return Err(ConfigStoreError::Diverged { seqno: best.seqno });
            }
        }
        let max_epoch = per_disk
            .iter()
            .flatten()
            .map(|(d, _)| d.epoch)
            .max()
            .unwrap();
        let next_seqno = best
            .seqno
            .checked_add(1)
            .ok_or(ConfigStoreError::CounterOverflow)?;
        if max_epoch.checked_add(1).is_none() {
            return Err(ConfigStoreError::CounterOverflow);
        }
        let disk_slots: Vec<Option<(u64, u8)>> = per_disk
            .into_iter()
            .map(|opt| opt.map(|(d, slot)| (d.seqno, slot)))
            .collect();

        Ok(Self {
            disks,
            disk_slots: RefCell::new(disk_slots),
            seqno: RefCell::new(best.seqno),
            next_seqno: RefCell::new(next_seqno),
            next_epoch: RefCell::new(max_epoch),
            current: RefCell::new(best.meta),
        })
    }

    /// Filter the mirror's disk list in place by index, preserving each
    /// retained disk's observed `(seqno, live_slot)`. Call between
    /// [`Self::read_agree`] and [`Self::roll_forward`] so `Failed` and
    /// stale/ejected disks are never written during roll-forward.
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

    /// Phase 2 of assembly: roll the agreed document forward onto every disk
    /// currently in the mirror whose observed seqno is older than the adopted
    /// seqno. Writes to `1 - live_slot` on each stale disk so a torn
    /// roll-forward never clobbers that disk's prior valid slot.
    pub async fn roll_forward(&self) -> Result<AssembleReport, ConfigStoreError> {
        let adopted_seqno = *self.seqno.borrow();
        let meta = self.current.borrow().clone();
        let stale_count = self
            .disk_slots
            .borrow()
            .iter()
            .filter(|observed| observed.is_none_or(|(s, _)| s < adopted_seqno))
            .count() as u64;
        if self.next_epoch.borrow().checked_add(stale_count).is_none() {
            return Err(ConfigStoreError::CounterOverflow);
        }
        let mut repropagated = Vec::new();
        for (i, (dev, geom)) in self.disks.iter().enumerate() {
            let observed = self.disk_slots.borrow()[i];
            let stale = observed.is_none_or(|(s, _)| s < adopted_seqno);
            if stale {
                let target_slot = observed
                    .map(|(_, slot)| 1 - slot)
                    .unwrap_or((adopted_seqno % 2) as u8);
                let epoch = {
                    let mut e = self.next_epoch.borrow_mut();
                    let next = e.checked_add(1).ok_or(ConfigStoreError::CounterOverflow)?;
                    *e = next;
                    next
                };
                let win = geom.config_slot(dev, target_slot)?;
                write_slot(&win, adopted_seqno, epoch, &meta).await?;
                self.disk_slots.borrow_mut()[i] = Some((adopted_seqno, target_slot));
                repropagated.push(i);
            }
        }
        Ok(AssembleReport {
            adopted_seqno,
            torn_adopted: !repropagated.is_empty(),
            repropagated,
        })
    }

    /// Assembly-time agreement: adopt the highest valid seqno on any disk,
    /// error on same-seqno divergence, roll the adopted doc forward to every
    /// stale disk. Convenience wrapper over [`Self::read_agree`] +
    /// [`Self::roll_forward`].
    pub async fn assemble(
        disks: Vec<(D, MetaGeometry)>,
        expect_guid: Option<&Guid>,
    ) -> Result<(Self, AssembleReport), ConfigStoreError> {
        let mirror = Self::read_agree(disks, expect_guid).await?;
        let report = mirror.roll_forward().await?;
        Ok((mirror, report))
    }

    /// The current committed document.
    pub fn current(&self) -> ArrayMeta {
        self.current.borrow().clone()
    }

    /// Replace the mirror's disk set (admin path: a member died or a spare
    /// was adopted). Future updates fan out to exactly these disks; unknown
    /// per-disk live slots are probed lazily before writing so `1 - live_slot`
    /// alternation is always preserved.
    pub fn set_disks(&mut self, disks: Vec<(D, MetaGeometry)>) {
        let len = disks.len();
        self.disks = disks;
        *self.disk_slots.borrow_mut() = vec![None; len];
    }

    /// The current committed seqno.
    pub fn seqno(&self) -> u64 {
        *self.seqno.borrow()
    }

    /// Committed update: apply `edit` to a copy, validate, allocate a fresh
    /// monotonic `seqno` (never reused even if this update fails partway),
    /// write to `1 - live_slot` on EVERY disk in the mirror set
    /// (blob→header→flush each), and only then commit in RAM. Returns the new
    /// seqno.
    pub async fn update<F: FnOnce(&mut ArrayMeta)>(
        &self,
        edit: F,
    ) -> Result<u64, ConfigStoreError> {
        self.update_reporting_failed(edit)
            .await
            .map_err(|(_, err)| err)
    }

    /// Like [`Self::update`], but on a disk error also reports the failing
    /// disk's index in `self.disks` so the coordinator can drop a fatally dead
    /// peer from its fan-out and retry with a fresh monotonic seqno.
    pub async fn update_reporting_failed<F: FnOnce(&mut ArrayMeta)>(
        &self,
        edit: F,
    ) -> Result<u64, (Option<usize>, ConfigStoreError)> {
        let mut next = self.current.borrow().clone();
        edit(&mut next);
        next.validate()
            .map_err(|e| (None, ConfigStoreError::Invalid(e)))?;

        // Fail fast before allocating a seqno or touching any disk if the
        // epoch counter cannot cover this fan-out.
        if self
            .next_epoch
            .borrow()
            .checked_add(self.disks.len() as u64)
            .is_none()
        {
            return Err((None, ConfigStoreError::CounterOverflow));
        }

        // Allocate the seqno monotonically BEFORE touching any disk so a
        // partial failure followed by a different edit NEVER reuses the same
        // seqno (which would cause `ConfigStoreError::Diverged` on reboot).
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
        // CANARY: reuses committed `seqno + 1` instead of monotonic `next_seqno`,
        // so a partial failure followed by a different edit writes divergent
        // content at the same seqno (`ConfigStoreError::Diverged` on reopen).
        // Never ships enabled.
        #[cfg(feature = "canary-config-reuse-seqno")]
        let seqno = self
            .seqno
            .borrow()
            .checked_add(1)
            .filter(|&s| s < u64::MAX)
            .ok_or((None, ConfigStoreError::CounterOverflow))?;

        for (i, (dev, geom)) in self.disks.iter().enumerate() {
            let cached_slot = self.disk_slots.borrow()[i];
            let live_slot = match cached_slot {
                Some((_, slot)) => Some(slot),
                None => {
                    // Disk set was replaced via `set_disks`: probe this disk's
                    // current live slot so we write to `1 - live_slot` and
                    // never clobber its sole valid slot if a prior seqno failed.
                    let probed = read_best_with_slot(dev, geom, Some(&next.array_guid))
                        .await
                        .map_err(|e| (Some(i), e))?;
                    probed.map(|(_, slot)| slot)
                }
            };
            let target_slot = live_slot.map_or((seqno % 2) as u8, |s| 1 - s);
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
            write_slot(&win, seqno, epoch, &next)
                .await
                .map_err(|e| (Some(i), e))?;
            self.disk_slots.borrow_mut()[i] = Some((seqno, target_slot));
        }

        *self.seqno.borrow_mut() = seqno;
        *self.current.borrow_mut() = next;
        Ok(seqno)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::meta::{MemberMeta, MemberRole, MemberState};
    use crate::meta_region::MetaGeometry;

    fn guid(seed: u8) -> Guid {
        Guid([seed; 32])
    }

    fn meta() -> ArrayMeta {
        ArrayMeta {
            array_guid: guid(0xAA),
            array_name: "tank".into(),
            granule_size: 4096,
            region_size: 16384,
            members: vec![
                MemberMeta {
                    guid: guid(1),
                    name: "d0".into(),
                    role: MemberRole::Data,
                    state: MemberState::Ok,
                    geom: MetaGeometry::data(2 << 20, 3 * 4096, 4096).unwrap(),
                },
                MemberMeta {
                    guid: guid(2),
                    name: "p0".into(),
                    role: MemberRole::Parity,
                    state: MemberState::Ok,
                    geom: MetaGeometry::data(2 << 20, 3 * 4096, 4096).unwrap(),
                },
            ],
            replacements: vec![],
        }
    }

    #[test]
    fn header_codec_roundtrip_and_rejections() {
        let g = guid(0xAA);
        let blob = serde_json::to_vec(&meta()).unwrap();
        let payload = encode_header(&g, 42, &blob);
        assert_eq!(payload.len(), HDR_LEN);

        let hdr = decode_header(&g.uuid16(), &payload).expect("decodes");
        assert_eq!(hdr.guid, g);
        assert_eq!(hdr.seqno, 42);
        assert_eq!(hdr.blob_len, blob.len() as u64);
        assert_eq!(hdr.blob_hash, xxh3_128(&blob).to_le_bytes());

        // Wrong SVP uuid prefix.
        assert!(decode_header(&guid(0xBB).uuid16(), &payload).is_none());
        // Short payload.
        assert!(decode_header(&g.uuid16(), &payload[..HDR_LEN - 1]).is_none());
    }

    #[test]
    fn slot_alternation_is_seqno_mod_two() {
        // The load-bearing discipline: consecutive seqnos hit distinct slots.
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
        let geom = MetaGeometry::data(2 << 20, 20 * 4096, 8 * 4096).unwrap();
        let m = ArrayMeta {
            array_guid: guid(0xAA),
            array_name: "tank".into(),
            granule_size: 4096,
            region_size: 16384,
            members: vec![
                MemberMeta {
                    guid: guid(1),
                    name: "d0".into(),
                    role: MemberRole::Data,
                    state: MemberState::Ok,
                    geom,
                },
                MemberMeta {
                    guid: guid(2),
                    name: "p0".into(),
                    role: MemberRole::Parity,
                    state: MemberState::Ok,
                    geom,
                },
            ],
            replacements: vec![],
        };
        (m, geom)
    }

    #[test]
    fn counter_overflow_rejected_cleanly() {
        smol::block_on(async {
            let (m, geom) = slot_meta();

            // 1. seqno == u64::MAX rejected at read_agree (no panic or wrap).
            let dev = MemDev::new(2 << 20);
            write_next(&dev, &geom, u64::MAX, 1, &m).await.unwrap();
            let err = match ConfigMirror::read_agree(vec![(dev, geom)], Some(&m.array_guid)).await {
                Err(e) => e,
                Ok(_) => panic!("expected CounterOverflow for seqno == u64::MAX"),
            };
            assert!(matches!(err, ConfigStoreError::CounterOverflow));

            // 2. epoch == u64::MAX rejected at read_agree.
            let dev = MemDev::new(2 << 20);
            write_next(&dev, &geom, 1, u64::MAX, &m).await.unwrap();
            let err = match ConfigMirror::read_agree(vec![(dev, geom)], Some(&m.array_guid)).await {
                Err(e) => e,
                Ok(_) => panic!("expected CounterOverflow for epoch == u64::MAX"),
            };
            assert!(matches!(err, ConfigStoreError::CounterOverflow));

            // 3. seqno == u64::MAX - 1 opens cleanly, but update() rejects
            //    overflowing next_seqno instead of panicking or wrapping.
            let dev = MemDev::new(2 << 20);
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
            //    CounterOverflow on the second disk without panicking or wrapping.
            let d0 = MemDev::new(2 << 20);
            let d1 = MemDev::new(2 << 20);
            let d2 = MemDev::new(2 << 20);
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

            // 5. epoch == u64::MAX - 1 on a 2-disk agreed mirror: update() fails
            //    fast with CounterOverflow before writing any disk.
            let d0 = MemDev::new(2 << 20);
            let d1 = MemDev::new(2 << 20);
            write_next(&d0, &geom, 2, u64::MAX - 1, &m).await.unwrap();
            write_next(&d1, &geom, 2, u64::MAX - 1, &m).await.unwrap();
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
}
