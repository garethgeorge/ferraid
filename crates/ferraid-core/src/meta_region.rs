//! Dedicated metadata-partition geometry (Partition 2) and identity anchors
//! for [`MetadataMode::Gpt`].
//!
//! # Dedicated Partition 2 layout
//!
//! In [`MetadataMode::Gpt`], every member disk (data and parity alike) carries
//! a symmetric 16 MiB GPT Partition 2 ([`MEMBER_META_TAIL_BYTES`], type GUID
//! [`FERRAID_META_TYPE_GUID`]). Inside that metadata partition, the entire
//! page-aligned span `[0, aligned_end)` is metadata (`aligned_end == meta_len`,
//! `usable() == 0`), stacked top-down from `aligned_end`:
//!
//! ```text
//!   aligned_end ─────────┐  (partition end, page-aligned)
//!     anchor    1 page    │  identity beacon, write-once — see "Anchor" below
//!     config[B] slot_bytes│  mirrored config, B slot
//!     config[A] slot_bytes│  mirrored config, A slot
//!     intent    remainder │  write-intent window (used on parity disks only)
//!   0 ───────────────────┘  (start of Partition 2)
//! ```
//!
//! Geometry is a pure function of `(part_len, meta_len, config_slot_bytes)`;
//! open recomputes it from `(meta_len, config_slot_bytes)` recorded in the
//! anchor at format time so later changes to [`MetaParams::default`] can never
//! mis-place an existing array's windows.
//!
//! # Anchor
//!
//! The **anchor** is the member's identity beacon: a single self-verifying page
//! at `aligned_end - PAGE_SIZE`. Discovery identifies any member disk by
//! reading that single page at the end of its `FERRAID_META_TYPE_GUID`
//! partition, with no prior knowledge of the array. It is written **once** at
//! create/add/replace time and never rewritten at runtime.

use crate::blockdev::{AlignedBuf, BlockDev, DevError};
use crate::dev_adapters::WindowedDev;
use crate::format::svp::{self, PAGE_SIZE, PageRole, seal_page};
use crate::layout::align_down;
use crate::meta::{Guid, MemberRole, MetadataMode};

/// Default size of a [`MetadataMode::Gpt`] dedicated Partition 2 (`16 MiB`)
/// on every member disk (data and parity alike). Holds 1 anchor page +
/// 2×256 KiB config slots + 3,967-page intent window (covering > 60 PiB at
/// 1 GiB regions on parity disks; reserved on data disks).
pub const MEMBER_META_TAIL_BYTES: u64 = 16 << 20;

/// Alias for [`MEMBER_META_TAIL_BYTES`].
pub const PARITY_META_TAIL_BYTES: u64 = MEMBER_META_TAIL_BYTES;

/// GPT Partition Type GUID (RFC 4122 v4 / variant 1) for parity Partition 1
/// (positional parity payload).
pub const FERRAID_PARITY_TYPE_GUID: &str = "66657272-6169-4470-8000-706172697479";

/// GPT Partition Type GUID (RFC 4122 v4 / variant 1) for dedicated member
/// Partition 2 (Anchor + Config A/B + optional parity IntentLog).
pub const FERRAID_META_TYPE_GUID: &str = "66657272-6169-446D-8000-6D6574610001";

/// Mixed-endian on-disk UEFI GPT bytes for [`FERRAID_PARITY_TYPE_GUID`].
pub const FERRAID_PARITY_TYPE_GUID_BYTES: [u8; 16] = [
    0x72, 0x72, 0x65, 0x66, 0x69, 0x61, 0x70, 0x44, 0x80, 0x00, 0x70, 0x61, 0x72, 0x69, 0x74, 0x79,
];

/// Mixed-endian on-disk UEFI GPT bytes for [`FERRAID_META_TYPE_GUID`].
pub const FERRAID_META_TYPE_GUID_BYTES: [u8; 16] = [
    0x72, 0x72, 0x65, 0x66, 0x69, 0x61, 0x6D, 0x44, 0x80, 0x00, 0x6D, 0x65, 0x74, 0x61, 0x00, 0x01,
];

/// Parse a canonical hyphenated GUID (`xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx`)
/// into its 16-byte UEFI GPT mixed-endian representation (first three groups
/// little-endian, last two big-endian).
pub fn parse_gpt_guid(s: &str) -> Option<[u8; 16]> {
    let b = s.as_bytes();
    if b.len() != 36 || b[8] != b'-' || b[13] != b'-' || b[18] != b'-' || b[23] != b'-' {
        return None;
    }
    let hex_byte = |hi: u8, lo: u8| -> Option<u8> {
        let nibble = |c: u8| match c {
            b'0'..=b'9' => Some(c - b'0'),
            b'a'..=b'f' => Some(c - b'a' + 10),
            b'A'..=b'F' => Some(c - b'A' + 10),
            _ => None,
        };
        Some((nibble(hi)? << 4) | nibble(lo)?)
    };
    let mut raw = [0u8; 16];
    let offsets = [0, 2, 4, 6, 9, 11, 14, 16, 19, 21, 24, 26, 28, 30, 32, 34];
    for (dst, &off) in raw.iter_mut().zip(offsets.iter()) {
        *dst = hex_byte(b[off], b[off + 1])?;
    }
    // GPT mixed-endian: reverse groups 0..4, 4..6, 6..8; keep 8..16 big-endian.
    raw[0..4].reverse();
    raw[4..6].reverse();
    raw[6..8].reverse();
    Some(raw)
}

/// Format a 16-byte UEFI GPT mixed-endian GUID into canonical lowercase
/// hyphenated form (`xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx`).
pub fn format_gpt_guid(bytes: &[u8; 16]) -> String {
    let mut g = *bytes;
    g[0..4].reverse();
    g[4..6].reverse();
    g[6..8].reverse();
    let mut out = String::with_capacity(36);
    for (i, byte) in g.iter().enumerate() {
        if matches!(i, 4 | 6 | 8 | 10) {
            out.push('-');
        }
        out.push(char::from_digit((byte >> 4) as u32, 16).expect("nibble"));
        out.push(char::from_digit((byte & 0x0f) as u32, 16).expect("nibble"));
    }
    out
}

/// Dedicated-partition metadata container format version (`2`).
pub const META_FORMAT_VERSION: u32 = 2;

/// `Anchor.layout_flags` bit 0: metadata lives in a dedicated GPT Partition 2
/// (`aligned_end == meta_len`, `usable() == 0` inside the metadata device).
pub const ANCHOR_FLAG_DEDICATED_PARTITION: u8 = 0x01;

/// Sizing knobs for a member's dedicated metadata partition. `Default` is
/// production scale (`256 KiB` config slots); sim tests shrink
/// `config_slot_bytes` and pass smaller `part_len` values.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MetaParams {
    /// Bytes per config slot (the A/B pair reserved below the anchor page).
    pub config_slot_bytes: u64,
}

impl Default for MetaParams {
    fn default() -> Self {
        Self {
            config_slot_bytes: 256 << 10,
        }
    }
}

/// Why a dedicated metadata partition could not be laid out.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MetaRegionError {
    /// Params are unusable (zero/unaligned config slot, mismatched `meta_len`,
    /// or a zero region size).
    InvalidParams,
    /// The partition cannot hold the anchor, both config slots, and (for
    /// parity) the required intent-log window.
    DiskTooSmall,
}

impl std::fmt::Display for MetaRegionError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            MetaRegionError::InvalidParams => f.write_str("invalid metadata-region params"),
            MetaRegionError::DiskTooSmall => {
                f.write_str("metadata partition too small for anchor, config slots, and intent log")
            }
        }
    }
}

impl std::error::Error for MetaRegionError {}

/// The computed Partition 2 geometry of one [`MetadataMode::Gpt`] member disk.
///
/// Serialized into each member's config entry so an absent disk's geometry is
/// still known at start. Deserialized geometry is untrusted input:
/// [`Self::check_for_mode`] re-imposes all layout invariants before use.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct MetaGeometry {
    aligned_end: u64,
    meta_len: u64,
    config_slot_bytes: u64,
}

/// One contiguous slice of the metadata partition: a byte offset plus length.
#[derive(Debug, Clone, Copy)]
struct Slice {
    off: u64,
    len: u64,
}

impl Slice {
    fn window<D: BlockDev>(&self, dev: D) -> Result<WindowedDev<D>, DevError> {
        WindowedDev::new(dev, self.off, self.len)
    }
}

/// Named slices of a dedicated Partition 2 container, stacked top-down from
/// `aligned_end`. Single source of truth for all window offsets.
#[derive(Debug, Clone, Copy)]
struct TailMap {
    /// Identity beacon, one page at the very top. Write-once.
    anchor: Slice,
    /// Mirrored-config slots, `[A, B]`, directly below the anchor.
    config: [Slice; 2],
    /// Write-intent window: `[0, config_a.off)`. Used on parity disks;
    /// reserved on data disks.
    intent: Slice,
}

impl MetaGeometry {
    fn map(&self) -> TailMap {
        let page = PAGE_SIZE as u64;
        let anchor_off = self
            .aligned_end
            .checked_sub(page)
            .expect("MetaGeometry invariant: aligned_end >= PAGE_SIZE");
        let anchor = Slice {
            off: anchor_off,
            len: page,
        };
        let config_b_off = anchor
            .off
            .checked_sub(self.config_slot_bytes)
            .expect("MetaGeometry invariant: anchor.off >= config_slot_bytes");
        let config_b = Slice {
            off: config_b_off,
            len: self.config_slot_bytes,
        };
        let config_a_off = config_b
            .off
            .checked_sub(self.config_slot_bytes)
            .expect("MetaGeometry invariant: config_b.off >= config_slot_bytes");
        let config_a = Slice {
            off: config_a_off,
            len: self.config_slot_bytes,
        };
        let usable = self.usable();
        let intent_len = config_a
            .off
            .checked_sub(usable)
            .expect("MetaGeometry invariant: config_a.off >= usable");
        let intent = Slice {
            off: usable,
            len: intent_len,
        };
        TailMap {
            anchor,
            config: [config_a, config_b],
            intent,
        }
    }

    fn assemble(
        part_len: u64,
        meta_len: u64,
        config_slot_bytes: u64,
    ) -> Result<Self, MetaRegionError> {
        let page = PAGE_SIZE as u64;
        let Some(min_meta) = config_slot_bytes
            .checked_mul(2)
            .and_then(|slots| slots.checked_add(page))
        else {
            return Err(MetaRegionError::InvalidParams);
        };
        if !meta_len.is_multiple_of(page)
            || !config_slot_bytes.is_multiple_of(page)
            || config_slot_bytes < page
            || meta_len < min_meta
        {
            return Err(MetaRegionError::InvalidParams);
        }
        let aligned_end = align_down(part_len, page);
        if aligned_end < meta_len {
            return Err(MetaRegionError::DiskTooSmall);
        }
        Ok(Self {
            aligned_end,
            meta_len,
            config_slot_bytes,
        })
    }

    /// Lay out a dedicated Partition 2 metadata container for a **data** member
    /// (`aligned_end == meta_len`, `usable() == 0`), verifying it fits the
    /// anchor page plus both A/B config slots.
    pub fn dedicated_data_partition(
        part_len: u64,
        params: MetaParams,
    ) -> Result<Self, MetaRegionError> {
        let page = PAGE_SIZE as u64;
        if params.config_slot_bytes < page || !params.config_slot_bytes.is_multiple_of(page) {
            return Err(MetaRegionError::InvalidParams);
        }
        let Some(min_meta) = params
            .config_slot_bytes
            .checked_mul(2)
            .and_then(|slots| slots.checked_add(page))
        else {
            return Err(MetaRegionError::InvalidParams);
        };
        let aligned_end = align_down(part_len, page);
        if aligned_end < min_meta {
            return Err(MetaRegionError::DiskTooSmall);
        }
        Self::assemble(part_len, aligned_end, params.config_slot_bytes)
    }

    /// Lay out a dedicated Partition 2 metadata container for a **parity**
    /// member (`aligned_end == meta_len`, `usable() == 0`), verifying it fits
    /// the anchor page, both A/B config slots, and an intent-log window
    /// covering `ceil(parity_usable_len / region_size).max(1)` regions.
    pub fn dedicated_partition(
        part_len: u64,
        parity_usable_len: u64,
        region_size: u64,
        params: MetaParams,
    ) -> Result<Self, MetaRegionError> {
        if region_size == 0 {
            return Err(MetaRegionError::InvalidParams);
        }
        let geom = Self::dedicated_data_partition(part_len, params)?;
        let rc_cap = parity_usable_len.div_ceil(region_size).max(1);
        let Some(required_intent) = crate::intent::checked_device_len_required(rc_cap) else {
            return Err(MetaRegionError::DiskTooSmall);
        };
        if geom.intent_window_len() < required_intent {
            return Err(MetaRegionError::DiskTooSmall);
        }
        Ok(geom)
    }

    /// Rebuild a dedicated-partition geometry at open time from an anchor's
    /// recorded `(meta_len, config_slot_bytes)`.
    pub fn from_dedicated_partition(
        part_len: u64,
        meta_len: u64,
        config_slot_bytes: u64,
    ) -> Result<Self, MetaRegionError> {
        let aligned_end = align_down(part_len, PAGE_SIZE as u64);
        if aligned_end != meta_len {
            return Err(MetaRegionError::InvalidParams);
        }
        Self::assemble(part_len, meta_len, config_slot_bytes)
    }

    /// Page-aligned end offset of the dedicated metadata partition.
    pub fn aligned_end(&self) -> u64 {
        self.aligned_end
    }

    /// Bytes reserved per mirrored config slot (A and B each occupy this size).
    pub fn config_slot_bytes(&self) -> u64 {
        self.config_slot_bytes
    }

    /// Total bytes spanned by the metadata partition (`== aligned_end()`).
    pub fn meta_len(&self) -> u64 {
        self.meta_len
    }

    /// Bytes below the metadata region (`0` for dedicated Partition 2 containers).
    pub fn usable(&self) -> u64 {
        self.aligned_end
            .checked_sub(self.meta_len)
            .expect("MetaGeometry invariant: aligned_end >= meta_len")
    }

    /// Re-impose mode-appropriate invariants on a deserialized [`MetaGeometry`]:
    /// - [`MetadataMode::Gpt`]: `aligned_end == meta_len` (`usable() == 0`).
    /// - [`MetadataMode::External`]: never valid (no on-disk metadata region).
    pub fn check_for_mode(&self, mode: MetadataMode) -> Result<(), MetaRegionError> {
        match mode {
            MetadataMode::Gpt => {
                if self.aligned_end != self.meta_len {
                    return Err(MetaRegionError::InvalidParams);
                }
            }
            MetadataMode::External => return Err(MetaRegionError::InvalidParams),
        }
        let rebuilt = Self::assemble(self.aligned_end, self.meta_len, self.config_slot_bytes)?;
        if rebuilt == *self {
            Ok(())
        } else {
            Err(MetaRegionError::InvalidParams)
        }
    }

    /// Byte offset of the anchor page (`aligned_end - PAGE_SIZE`).
    pub fn anchor_off(&self) -> u64 {
        self.map().anchor.off
    }

    /// Length of the intent window: the partition minus the anchor page and
    /// both config slots.
    pub fn intent_window_len(&self) -> u64 {
        self.map().intent.len
    }

    /// A [`WindowedDev`] view of the intent window inside Partition 2.
    pub fn intent_window<D: BlockDev>(&self, dev: D) -> Result<WindowedDev<D>, DevError> {
        self.map().intent.window(dev)
    }

    /// A [`WindowedDev`] view of config slot 0 (A) or 1 (B) inside Partition 2.
    pub fn config_slot<D: BlockDev>(&self, dev: D, slot: u8) -> Result<WindowedDev<D>, DevError> {
        debug_assert!(slot < 2);
        self.map().config[slot as usize].window(dev)
    }

    /// Durably write the anchor page (write-once at format/add/replace time).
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

    /// Durably write a dedicated-partition anchor page (Partition 2,
    /// write-once) recording `role`, `self.meta_len()`, and
    /// `self.config_slot_bytes()`.
    pub async fn write_anchor_v2<D: BlockDev>(
        &self,
        dev: &D,
        array_guid: Guid,
        disk_guid: Guid,
        role: MemberRole,
    ) -> Result<(), AnchorError> {
        if self.aligned_end != self.meta_len {
            return Err(AnchorError::Corrupt);
        }
        let anchor = Anchor::v2_dedicated(
            array_guid,
            disk_guid,
            role,
            self.meta_len,
            self.config_slot_bytes,
        );
        self.write_anchor(dev, &anchor).await
    }
}

// ---- anchor page -------------------------------------------------------
//
// One SVP page (role MetaAnchor) at `aligned_end - PAGE_SIZE`, written ONCE
// at create/add/replace time and never rewritten at runtime.
//
// Fixed 96-byte little-endian payload (NOT JSON — decodable before any config):
//
// [0..32)   array_guid        (full 256-bit; bytes 0..16 must equal SVP uuid)
// [32..64)  disk_guid
// [64..72)  meta_len          u64 LE (total dedicated Partition 2 bytes)
// [72]      role hint         u8  (0 data / 1 parity)
// [73]      layout_flags      u8  (bit 0 = ANCHOR_FLAG_DEDICATED_PARTITION)
// [74..76)  reserved          (zero)
// [76..80)  format_version    u32 LE (must equal META_FORMAT_VERSION = 2)
// [80..88)  config_slot_bytes u64 LE (explicit, >= PAGE_SIZE)
// [88..96)  reserved          (zero)

const ANCHOR_LEN: usize = 96;

/// The identity a [`MetadataMode::Gpt`] member disk carries at the end of its
/// dedicated Partition 2.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Anchor {
    pub array_guid: Guid,
    pub disk_guid: Guid,
    /// Total dedicated Partition 2 bytes (`aligned_end`).
    pub meta_len: u64,
    /// Discovery hint (`Data` or `Parity`); the mirrored config is the authority.
    pub role: MemberRole,
    /// Layout flags ([`ANCHOR_FLAG_DEDICATED_PARTITION`]).
    pub layout_flags: u8,
    /// Anchor format version ([`META_FORMAT_VERSION`] = 2).
    pub format_version: u32,
    /// Explicit config-slot size in bytes.
    pub config_slot_bytes: u64,
}

impl Anchor {
    /// Construct a v2 anchor with explicit layout flags and config-slot size.
    pub fn v2(
        array_guid: Guid,
        disk_guid: Guid,
        meta_len: u64,
        role: MemberRole,
        layout_flags: u8,
        config_slot_bytes: u64,
    ) -> Self {
        Self {
            array_guid,
            disk_guid,
            meta_len,
            role,
            layout_flags,
            format_version: META_FORMAT_VERSION,
            config_slot_bytes,
        }
    }

    /// Construct a v2 dedicated-partition anchor for either a data or parity
    /// member's Partition 2.
    pub fn v2_dedicated(
        array_guid: Guid,
        disk_guid: Guid,
        role: MemberRole,
        meta_len: u64,
        config_slot_bytes: u64,
    ) -> Self {
        Self::v2(
            array_guid,
            disk_guid,
            meta_len,
            role,
            ANCHOR_FLAG_DEDICATED_PARTITION,
            config_slot_bytes,
        )
    }

    /// True when this anchor describes a dedicated metadata partition
    /// (`aligned_end == meta_len`, `usable() == 0`).
    pub fn is_dedicated_partition(&self) -> bool {
        (self.layout_flags & ANCHOR_FLAG_DEDICATED_PARTITION) != 0
    }

    /// Explicit config-slot size recorded in this anchor.
    pub fn effective_config_slot_bytes(&self) -> u64 {
        self.config_slot_bytes
    }
}

/// Why an anchor failed to decode (a page that simply isn't a valid anchor
/// is `Ok(None)` from [`probe_anchor`], not an error).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AnchorError {
    /// Device IO failed.
    Dev(DevError),
    /// The payload is malformed (bad length/role/version/flags, or the full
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
    b[73] = a.layout_flags;
    b[76..80].copy_from_slice(&a.format_version.to_le_bytes());
    b[80..88].copy_from_slice(&a.config_slot_bytes.to_le_bytes());
    b
}

fn decode_anchor(svp_uuid: &[u8; 16], payload: &[u8]) -> Result<Anchor, AnchorError> {
    if payload.len() != ANCHOR_LEN {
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
    let flags = payload[73];
    if flags != ANCHOR_FLAG_DEDICATED_PARTITION {
        return Err(AnchorError::Corrupt);
    }
    let version = u32::from_le_bytes(payload[76..80].try_into().unwrap());
    if version != META_FORMAT_VERSION {
        return Err(AnchorError::Corrupt);
    }
    let config_slot_bytes = u64::from_le_bytes(payload[80..88].try_into().unwrap());
    if config_slot_bytes < PAGE_SIZE as u64 || !config_slot_bytes.is_multiple_of(PAGE_SIZE as u64) {
        return Err(AnchorError::Corrupt);
    }
    Ok(Anchor {
        array_guid,
        disk_guid: Guid(disk_guid),
        meta_len,
        role,
        layout_flags: flags,
        format_version: version,
        config_slot_bytes,
    })
}

/// Discovery probe: read the last aligned page of `dev` and try to decode a
/// dedicated Partition 2 member anchor. `Ok(None)` = not a ferraid member
/// (blank, foreign, or torn anchor — never fatal); `Err` = real device IO error.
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

    fn small() -> MetaParams {
        MetaParams {
            config_slot_bytes: 4096,
        }
    }

    #[test]
    fn gpt_type_guids_roundtrip_mixed_endian() {
        assert_eq!(
            parse_gpt_guid(FERRAID_PARITY_TYPE_GUID),
            Some(FERRAID_PARITY_TYPE_GUID_BYTES)
        );
        assert_eq!(
            parse_gpt_guid(FERRAID_META_TYPE_GUID),
            Some(FERRAID_META_TYPE_GUID_BYTES)
        );
        assert_eq!(
            format_gpt_guid(&FERRAID_PARITY_TYPE_GUID_BYTES),
            FERRAID_PARITY_TYPE_GUID.to_ascii_lowercase()
        );
        assert_eq!(
            format_gpt_guid(&FERRAID_META_TYPE_GUID_BYTES),
            FERRAID_META_TYPE_GUID.to_ascii_lowercase()
        );
        // RFC 4122 v4 (nibble 4 in group 3) and variant 1 (0x80 in clock_seq_hi).
        assert_eq!(FERRAID_PARITY_TYPE_GUID_BYTES[7] >> 4, 4);
        assert_eq!(FERRAID_PARITY_TYPE_GUID_BYTES[8] >> 6, 2);
        assert_eq!(FERRAID_META_TYPE_GUID_BYTES[7] >> 4, 4);
        assert_eq!(FERRAID_META_TYPE_GUID_BYTES[8] >> 6, 2);
    }

    #[test]
    fn dedicated_data_and_parity_partition_layouts() {
        let p = MetaParams::default(); // 256 KiB config slots

        // 16 MiB Partition 2 on a 20 TB drive at 1 GiB regions (data & parity share identical geometry!).
        let dg = MetaGeometry::dedicated_data_partition(MEMBER_META_TAIL_BYTES, p).unwrap();
        let pg = MetaGeometry::dedicated_partition(
            MEMBER_META_TAIL_BYTES,
            20_000_000_000_000,
            1 << 30,
            p,
        )
        .unwrap();
        assert_eq!(dg, pg);
        assert_eq!(pg.usable(), 0);
        assert_eq!(pg.aligned_end(), MEMBER_META_TAIL_BYTES);
        assert_eq!(pg.meta_len(), MEMBER_META_TAIL_BYTES);
        assert_eq!(pg.intent_window_len(), 3967 * PAGE_SIZE as u64);
        assert_eq!(pg.check_for_mode(MetadataMode::Gpt), Ok(()));
        assert_eq!(
            pg.check_for_mode(MetadataMode::External),
            Err(MetaRegionError::InvalidParams)
        );

        // Slices stack contiguously top-down: intent | A | B | anchor.
        let m = pg.map();
        assert_eq!(m.intent.off, 0);
        assert_eq!(m.intent.off + m.intent.len, m.config[0].off);
        assert_eq!(m.config[0].off + m.config[0].len, m.config[1].off);
        assert_eq!(m.config[1].off + m.config[1].len, m.anchor.off);
        assert_eq!(m.anchor.off + m.anchor.len, MEMBER_META_TAIL_BYTES);

        // Reconstruction from anchor reproduces exact geometry.
        let rebuilt = MetaGeometry::from_dedicated_partition(
            MEMBER_META_TAIL_BYTES,
            pg.meta_len(),
            pg.config_slot_bytes(),
        )
        .unwrap();
        assert_eq!(rebuilt, pg);

        // Minimal sim-scale data partition (3 pages = 1 anchor + 2 slots, 0 intent).
        let min_data = MetaGeometry::dedicated_data_partition(3 * 4096, small()).unwrap();
        assert_eq!(min_data.intent_window_len(), 0);
        assert_eq!(min_data.check_for_mode(MetadataMode::Gpt), Ok(()));

        // Too small for anchor + 2 config slots -> DiskTooSmall.
        assert_eq!(
            MetaGeometry::dedicated_data_partition(512 << 10, p),
            Err(MetaRegionError::DiskTooSmall)
        );
        assert_eq!(
            MetaGeometry::dedicated_partition(512 << 10, 1 << 30, 1 << 20, p),
            Err(MetaRegionError::DiskTooSmall)
        );
        // Too small for required intent bitmap -> DiskTooSmall.
        assert_eq!(
            MetaGeometry::dedicated_partition(28 << 10, 64u64 << 30, 4096, small()),
            Err(MetaRegionError::DiskTooSmall)
        );
        // Zero region_size -> InvalidParams.
        assert_eq!(
            MetaGeometry::dedicated_partition(MEMBER_META_TAIL_BYTES, 1 << 30, 0, p),
            Err(MetaRegionError::InvalidParams)
        );
        // Unaligned config_slot_bytes -> InvalidParams.
        assert_eq!(
            MetaGeometry::dedicated_data_partition(
                MEMBER_META_TAIL_BYTES,
                MetaParams {
                    config_slot_bytes: 100
                }
            ),
            Err(MetaRegionError::InvalidParams)
        );
    }

    #[test]
    fn overflow_and_hostile_deserialized_geometry_rejected() {
        let slot_overflow = 1u64 << 63;
        assert_eq!(
            MetaGeometry::dedicated_data_partition(
                MEMBER_META_TAIL_BYTES,
                MetaParams {
                    config_slot_bytes: slot_overflow
                }
            ),
            Err(MetaRegionError::InvalidParams)
        );
        let hostile_slot: MetaGeometry = serde_json::from_str(&format!(
            r#"{{"aligned_end": 12288, "meta_len": 12288, "config_slot_bytes": {slot_overflow}}}"#
        ))
        .unwrap();
        assert_eq!(
            hostile_slot.check_for_mode(MetadataMode::Gpt),
            Err(MetaRegionError::InvalidParams)
        );

        // Non-dedicated geometry (aligned_end > meta_len) rejected.
        let non_ded: MetaGeometry = serde_json::from_str(
            r#"{"aligned_end": 2097152, "meta_len": 12288, "config_slot_bytes": 4096}"#,
        )
        .unwrap();
        assert_eq!(
            non_ded.check_for_mode(MetadataMode::Gpt),
            Err(MetaRegionError::InvalidParams)
        );
    }

    #[test]
    fn anchor_v2_codec_roundtrip_and_rejects_v1() {
        let ag = Guid([0xAA; 32]);
        let dg = Guid([0x11; 32]);

        for role in [MemberRole::Data, MemberRole::Parity] {
            let a = Anchor::v2_dedicated(ag, dg, role, MEMBER_META_TAIL_BYTES, 256 << 10);
            let enc = encode_anchor(&a);
            assert_eq!(enc.len(), ANCHOR_LEN);
            assert_eq!(enc[73], ANCHOR_FLAG_DEDICATED_PARTITION);
            let dec = decode_anchor(&ag.uuid16(), &enc).unwrap();
            assert_eq!(dec, a);
            assert!(dec.is_dedicated_partition());
            assert_eq!(dec.effective_config_slot_bytes(), 256 << 10);
        }

        // Legacy v1 80-byte payload must be rejected.
        let mut raw_v1_80 = vec![0u8; 80];
        raw_v1_80[0..32].copy_from_slice(&ag.0);
        raw_v1_80[32..64].copy_from_slice(&dg.0);
        raw_v1_80[64..72].copy_from_slice(&(512u64 << 20).to_le_bytes());
        raw_v1_80[76..80].copy_from_slice(&1u32.to_le_bytes());
        assert_eq!(
            decode_anchor(&ag.uuid16(), &raw_v1_80),
            Err(AnchorError::Corrupt)
        );

        // 96-byte v1 version must be rejected.
        let mut raw_v1_96 = vec![0u8; ANCHOR_LEN];
        raw_v1_96[0..32].copy_from_slice(&ag.0);
        raw_v1_96[32..64].copy_from_slice(&dg.0);
        raw_v1_96[64..72].copy_from_slice(&MEMBER_META_TAIL_BYTES.to_le_bytes());
        raw_v1_96[73] = ANCHOR_FLAG_DEDICATED_PARTITION;
        raw_v1_96[76..80].copy_from_slice(&1u32.to_le_bytes());
        raw_v1_96[80..88].copy_from_slice(&(256u64 << 10).to_le_bytes());
        assert_eq!(
            decode_anchor(&ag.uuid16(), &raw_v1_96),
            Err(AnchorError::Corrupt)
        );

        // Unknown or missing dedicated flag bit rejected.
        let enc = encode_anchor(&Anchor::v2_dedicated(
            ag,
            dg,
            MemberRole::Parity,
            MEMBER_META_TAIL_BYTES,
            256 << 10,
        ));
        let mut bad_flags = enc.clone();
        bad_flags[73] = 0x02;
        assert_eq!(
            decode_anchor(&ag.uuid16(), &bad_flags),
            Err(AnchorError::Corrupt)
        );
        let mut no_flags = enc.clone();
        no_flags[73] = 0x00;
        assert_eq!(
            decode_anchor(&ag.uuid16(), &no_flags),
            Err(AnchorError::Corrupt)
        );
    }
}
