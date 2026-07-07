//! Tail metadata-region geometry for member disks.
//!
//! Every parity disk reserves a region at its **end** for ferraid metadata;
//! the disk's parity-data area is the prefix `[0, usable)`. Addressing is
//! top-down from `aligned_end = align_down(dev_len, PAGE_SIZE)` (the sub-page
//! slack above it is never touched):
//!
//! ```text
//! aligned_end − PAGE                       ANCHOR page      (reserved; M3)
//! … − PAGE − 1*config_slot_bytes           CONFIG slot B    (reserved; M3)
//! … − PAGE − 2*config_slot_bytes           CONFIG slot A    (reserved; M3)
//! aligned_end − meta_len … slot A start    INTENT WINDOW    (in use)
//! ```
//!
//! The intent window is sized so the log could cover the WHOLE disk at the
//! array's region size (an upper bound on any future parity cover this disk
//! can serve) — growth never requires relocating the window. The anchor and
//! config slots are laid out now so the on-disk-config milestone is purely
//! additive.
//!
//! Geometry is a pure function of `(dev_len, region_size, MetaParams)`; open
//! recomputes it from the same inputs it formatted with. Production uses
//! [`MetaParams::default`]; the sim uses small values (the formula is the
//! contract, the constants are scale).

use crate::blockdev::{AlignedBuf, BlockDev, DevError};
use crate::dev_adapters::WindowedDev;
use crate::format::svp::{self, PAGE_SIZE, PageRole, seal_page};
use crate::layout::{align_down, align_up};
use crate::meta::{Guid, MemberRole};

/// Fixed metadata reserve at the tail of every DATA disk (the ublk vdev
/// exposes `len − DATA_META_BYTES`).
pub const DATA_META_BYTES: u64 = 64 << 20;

/// Current version of the tail metadata region format.
pub const META_FORMAT_VERSION: u32 = 1;

/// Sizing knobs for a parity disk's tail region. `Default` is production
/// scale; sim tests shrink everything.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MetaParams {
    /// Bytes per config slot (A/B pair reserved above the intent window).
    pub config_slot_bytes: u64,
    /// Slack reserved below the intent window for future structures.
    pub headroom: u64,
    /// The total region size is rounded up to this (power of two).
    pub align: u64,
}

impl Default for MetaParams {
    fn default() -> Self {
        Self {
            config_slot_bytes: 256 << 10,
            headroom: 4 << 20,
            align: 1 << 20,
        }
    }
}

/// Why a tail region could not be laid out.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MetaRegionError {
    /// Params are unusable (zero/unaligned config slot or align).
    InvalidParams,
    /// The disk cannot hold the metadata region plus any usable space.
    DiskTooSmall,
}

impl std::fmt::Display for MetaRegionError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            MetaRegionError::InvalidParams => f.write_str("invalid metadata-region params"),
            MetaRegionError::DiskTooSmall => {
                f.write_str("disk too small for its tail metadata region")
            }
        }
    }
}

impl std::error::Error for MetaRegionError {}

/// The computed tail-region geometry of one parity disk.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MetaGeometry {
    aligned_end: u64,
    meta_len: u64,
    config_slot_bytes: u64,
}

impl MetaGeometry {
    /// Lay out the fixed tail region of a DATA disk: `meta_len` bytes (in
    /// production [`DATA_META_BYTES`]) holding just the anchor page and the
    /// two config slots — there is no intent window on data disks; the space
    /// below the slots is reserved. The ublk vdev exposes `usable()`.
    pub fn data(
        dev_len: u64,
        meta_len: u64,
        config_slot_bytes: u64,
    ) -> Result<Self, MetaRegionError> {
        let page = PAGE_SIZE as u64;
        if !meta_len.is_multiple_of(page)
            || !config_slot_bytes.is_multiple_of(page)
            || config_slot_bytes < page
            || meta_len < page + 2 * config_slot_bytes
        {
            return Err(MetaRegionError::InvalidParams);
        }
        let aligned_end = align_down(dev_len, page);
        // Require at least one page of usable space below the region.
        if aligned_end < meta_len + page {
            return Err(MetaRegionError::DiskTooSmall);
        }
        Ok(Self {
            aligned_end,
            meta_len,
            config_slot_bytes,
        })
    }

    /// Rebuild a geometry from an anchor's recorded `meta_len` (the
    /// authority at open time — using the anchor instead of re-running the
    /// sizing formula means later changes to [`MetaParams`] defaults can
    /// never mis-place existing arrays' windows).
    pub fn from_meta_len(
        dev_len: u64,
        meta_len: u64,
        config_slot_bytes: u64,
    ) -> Result<Self, MetaRegionError> {
        let page = PAGE_SIZE as u64;
        if !meta_len.is_multiple_of(page)
            || !config_slot_bytes.is_multiple_of(page)
            || config_slot_bytes < page
            || meta_len < page + 2 * config_slot_bytes
        {
            return Err(MetaRegionError::InvalidParams);
        }
        let aligned_end = align_down(dev_len, page);
        if aligned_end < meta_len + page {
            return Err(MetaRegionError::DiskTooSmall);
        }
        Ok(Self {
            aligned_end,
            meta_len,
            config_slot_bytes,
        })
    }

    /// Lay out the tail region of a parity disk of `dev_len` bytes for an
    /// array with the given `region_size` (the intent dirty-region unit).
    pub fn parity(
        dev_len: u64,
        region_size: u64,
        params: MetaParams,
    ) -> Result<Self, MetaRegionError> {
        let page = PAGE_SIZE as u64;
        if region_size == 0
            || params.align == 0
            || !params.align.is_power_of_two()
            || params.align < page
            || !params.config_slot_bytes.is_multiple_of(page)
            || params.config_slot_bytes < page
        {
            return Err(MetaRegionError::InvalidParams);
        }
        let aligned_end = align_down(dev_len, page);
        // Upper bound of regions this disk could ever need to track: its own
        // whole (aligned) length at the array's region size.
        let rc_cap = aligned_end.div_ceil(region_size).max(1);
        let intent_win = crate::intent::device_len_required(rc_cap);
        let need = page + 2 * params.config_slot_bytes + intent_win + params.headroom;
        let meta_len = align_up(need, params.align);
        // Require at least one region_size of usable space below the region.
        if aligned_end < meta_len + region_size {
            return Err(MetaRegionError::DiskTooSmall);
        }
        Ok(Self {
            aligned_end,
            meta_len,
            config_slot_bytes: params.config_slot_bytes,
        })
    }

    /// Total bytes reserved at the tail (from `usable()` to `aligned_end`).
    pub fn meta_len(&self) -> u64 {
        self.meta_len
    }

    /// Usable (parity-data) length: everything below the metadata region.
    pub fn usable(&self) -> u64 {
        self.aligned_end - self.meta_len
    }

    /// Byte offset of the (reserved) anchor page.
    pub fn anchor_off(&self) -> u64 {
        self.aligned_end - PAGE_SIZE as u64
    }

    /// Byte offset of (reserved) config slot 0 (A) or 1 (B).
    pub fn config_slot_off(&self, slot: u8) -> u64 {
        debug_assert!(slot < 2);
        self.aligned_end - PAGE_SIZE as u64 - (2 - slot as u64) * self.config_slot_bytes
    }

    /// Byte offset of the intent window (bottom of the metadata region).
    pub fn intent_base(&self) -> u64 {
        self.usable()
    }

    /// Length of the intent window: the whole region minus the anchor page
    /// and the two config slots.
    pub fn intent_window_len(&self) -> u64 {
        self.config_slot_off(0) - self.intent_base()
    }

    /// A [`WindowedDev`] view of the intent window on `dev` (the whole
    /// underlying parity disk this geometry was computed for).
    pub fn intent_window<D: BlockDev>(&self, dev: D) -> Result<WindowedDev<D>, DevError> {
        WindowedDev::new(dev, self.intent_base(), self.intent_window_len())
    }

    /// A [`WindowedDev`] view of the parity-data (usable) prefix of `dev`.
    pub fn parity_data<D: BlockDev>(&self, dev: D) -> Result<WindowedDev<D>, DevError> {
        WindowedDev::new(dev, 0, self.usable())
    }

    /// A [`WindowedDev`] view of config slot 0 (A) or 1 (B) on `dev`.
    pub fn config_slot<D: BlockDev>(&self, dev: D, slot: u8) -> Result<WindowedDev<D>, DevError> {
        WindowedDev::new(dev, self.config_slot_off(slot), self.config_slot_bytes)
    }

    /// Durably write the anchor page (format/adopt time only — the anchor is
    /// write-once; see [`Anchor`]).
    pub async fn write_anchor<D: BlockDev>(
        &self,
        dev: &D,
        anchor: &Anchor,
    ) -> Result<(), AnchorError> {
        let mut buf = AlignedBuf::new(PAGE_SIZE);
        seal_page(
            PageRole::MetaAnchor,
            &anchor.array_guid.uuid16(),
            1,
            &encode_anchor(anchor),
            buf.as_mut_slice(),
        )
        .expect("anchor payload fits");
        dev.write_at(self.anchor_off(), &buf).await?;
        dev.flush().await?;
        Ok(())
    }
}

// ---- anchor page -------------------------------------------------------
//
// One SVP page (role MetaAnchor) at `aligned_end - PAGE_SIZE`, written ONCE
// at format/adopt time and never rewritten at runtime — so it has no
// torn-write exposure after format (a torn create leaves the disk simply
// unrecognized; re-run the offline create/adopt). Single slot by design.
//
// Fixed little-endian payload (NOT JSON — must be decodable before any
// config exists):
//
// [0..32)   array_guid  (full 256-bit; bytes 0..16 must equal the SVP uuid)
// [32..64)  disk_guid
// [64..72)  meta_len    u64  (tail-region bytes, incl. this page — lets
//                            discovery find a parity disk's windows without
//                            knowing the sizing formula's inputs)
// [72]      role hint   u8   (0 data / 1 parity; the CONFIG is the
//                            authority — this is a discovery cross-check)
// [73..76)  reserved    (zero)
// [76..80)  format ver  u32  (== META_FORMAT_VERSION)
// [80..96)  reserved    (zero)

const ANCHOR_LEN: usize = 96;

/// The identity a member disk carries at a fixed offset from its end.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Anchor {
    pub array_guid: Guid,
    pub disk_guid: Guid,
    /// Total tail-region bytes on this disk.
    pub meta_len: u64,
    /// Discovery hint; the mirrored config is the authority.
    pub role: MemberRole,
}

/// Why an anchor failed to decode (a page that simply isn't a valid anchor
/// is `Ok(None)` from [`probe_anchor`], not an error).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AnchorError {
    /// Device IO failed.
    Dev(DevError),
    /// The payload is malformed (bad length/role byte/version, or the full
    /// GUID contradicts the SVP header uuid).
    Corrupt,
}

impl std::fmt::Display for AnchorError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            AnchorError::Dev(e) => write!(f, "device error: {e}"),
            AnchorError::Corrupt => f.write_str("anchor payload is corrupt"),
        }
    }
}

impl std::error::Error for AnchorError {}

impl From<DevError> for AnchorError {
    fn from(e: DevError) -> Self {
        AnchorError::Dev(e)
    }
}

fn encode_anchor(a: &Anchor) -> Vec<u8> {
    let mut b = vec![0u8; ANCHOR_LEN];
    b[0..32].copy_from_slice(&a.array_guid.0);
    b[32..64].copy_from_slice(&a.disk_guid.0);
    b[64..72].copy_from_slice(&a.meta_len.to_le_bytes());
    b[72] = match a.role {
        MemberRole::Data => 0,
        MemberRole::Parity => 1,
    };
    b[76..80].copy_from_slice(&META_FORMAT_VERSION.to_le_bytes());
    b
}

fn decode_anchor(svp_uuid: &[u8; 16], payload: &[u8]) -> Result<Anchor, AnchorError> {
    if payload.len() < ANCHOR_LEN {
        return Err(AnchorError::Corrupt);
    }
    let mut array_guid = [0u8; 32];
    array_guid.copy_from_slice(&payload[0..32]);
    let array_guid = Guid(array_guid);
    if array_guid.uuid16() != *svp_uuid {
        return Err(AnchorError::Corrupt);
    }
    let mut disk_guid = [0u8; 32];
    disk_guid.copy_from_slice(&payload[32..64]);
    let meta_len = u64::from_le_bytes(payload[64..72].try_into().unwrap());
    let role = match payload[72] {
        0 => MemberRole::Data,
        1 => MemberRole::Parity,
        _ => return Err(AnchorError::Corrupt),
    };
    let version = u32::from_le_bytes(payload[76..80].try_into().unwrap());
    if version != META_FORMAT_VERSION {
        return Err(AnchorError::Corrupt);
    }
    Ok(Anchor {
        array_guid,
        disk_guid: Guid(disk_guid),
        meta_len,
        role,
    })
}

/// Discovery probe: read the last aligned page of `dev` and try to decode a
/// member anchor. `Ok(None)` = not a ferraid member (blank, foreign, or torn
/// anchor — never fatal); `Err` = real device IO error only.
pub async fn probe_anchor<D: BlockDev>(dev: &D) -> Result<Option<Anchor>, DevError> {
    let aligned_end = align_down(dev.len_bytes(), PAGE_SIZE as u64);
    if aligned_end < PAGE_SIZE as u64 {
        return Ok(None);
    }
    let mut buf = AlignedBuf::new(PAGE_SIZE);
    dev.read_at(aligned_end - PAGE_SIZE as u64, &mut buf)
        .await?;
    let Ok((header, payload)) = svp::read_page(buf.as_slice()) else {
        return Ok(None);
    };
    if header.role != PageRole::MetaAnchor.as_u8() {
        return Ok(None);
    }
    match decode_anchor(&header.uuid, payload) {
        Ok(a) => Ok(Some(a)),
        Err(_) => Ok(None),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Sim-scale params: one 4 KiB "slot", no headroom, page alignment.
    fn small() -> MetaParams {
        MetaParams {
            config_slot_bytes: 4096,
            headroom: 0,
            align: 4096,
        }
    }

    #[test]
    fn production_scale_layout() {
        // 20 TB disk, 1 GiB regions.
        let len = 20_000_000_000_000u64;
        let g = MetaGeometry::parity(len, 1 << 30, MetaParams::default()).unwrap();
        // ~20k regions -> 1 bitmap pair -> intent window needs 4 pages;
        // meta_len therefore rounds to a small number of MiB.
        assert!(g.meta_len() >= (4 << 20), "at least the headroom");
        assert!(
            g.meta_len() <= (8 << 20),
            "but still tiny: {}",
            g.meta_len()
        );
        assert_eq!(g.meta_len() % (1 << 20), 0);
        assert_eq!(g.usable(), align_down(len, 4096) - g.meta_len());
        // Region internal layout is contiguous and ordered.
        assert!(g.intent_base() < g.config_slot_off(0));
        assert!(g.config_slot_off(0) < g.config_slot_off(1));
        assert_eq!(g.config_slot_off(1) + (256 << 10), g.anchor_off());
        assert_eq!(g.anchor_off() + 4096, align_down(len, 4096));
        assert_eq!(
            g.intent_window_len(),
            g.config_slot_off(0) - g.intent_base()
        );
        // The window comfortably holds the required intent pages.
        let rc = align_down(len, 4096).div_ceil(1 << 30);
        assert!(g.intent_window_len() >= crate::intent::device_len_required(rc));
    }

    #[test]
    fn sim_scale_layout() {
        // 128 KiB parity disk + 64 KiB regions, small params.
        let g = MetaGeometry::parity(128 * 1024 + 24 * 1024, 64 * 1024, small()).unwrap();
        // 2 regions cap -> intent window (2+2)*4096; + anchor + 2 slots.
        assert_eq!(g.meta_len(), 4096 + 2 * 4096 + 4 * 4096);
        assert!(g.usable() >= 2 * 64 * 1024 - g.meta_len());
        assert_eq!(g.intent_window_len(), 4 * 4096);
    }

    #[test]
    fn unaligned_dev_len_ignores_slack() {
        let g = MetaGeometry::parity(256 * 1024 + 100, 64 * 1024, small()).unwrap();
        assert_eq!(g.anchor_off() + 4096, 256 * 1024); // slack above never used
    }

    #[test]
    fn too_small_and_invalid_params_rejected() {
        assert_eq!(
            MetaGeometry::parity(64 * 1024, 64 * 1024, small()),
            Err(MetaRegionError::DiskTooSmall)
        );
        let mut p = small();
        p.align = 100; // not a power of two
        assert_eq!(
            MetaGeometry::parity(1 << 30, 64 * 1024, p),
            Err(MetaRegionError::InvalidParams)
        );
        let mut p = small();
        p.config_slot_bytes = 100; // not page-aligned
        assert_eq!(
            MetaGeometry::parity(1 << 30, 64 * 1024, p),
            Err(MetaRegionError::InvalidParams)
        );
        assert_eq!(
            MetaGeometry::parity(1 << 30, 0, small()),
            Err(MetaRegionError::InvalidParams)
        );
    }

    #[test]
    fn growth_headroom_covers_whole_disk() {
        // The window is sized for the disk's own length, so any parity_cover
        // <= usable() fits regardless of current data-disk sizes.
        let g = MetaGeometry::parity(1 << 30, 1 << 20, small()).unwrap();
        let max_regions = g.usable().div_ceil(1 << 20);
        assert!(g.intent_window_len() >= crate::intent::device_len_required(max_regions));
    }
}
