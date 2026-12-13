//! Tail metadata-region geometry for member disks.
//!
//! # The tail region
//!
//! Every member disk reserves a **fixed**-size region at its **end** for
//! ferraid metadata (production [`META_RESERVE_BYTES`]); everything below it,
//! the prefix `[0, usable)`, is the disk's usable data area. The region is
//! addressed top-down from `aligned_end = align_down(dev_len, PAGE_SIZE)` — the
//! sub-page slack between `aligned_end` and the true device end is never
//! touched, so an odd-sized disk behaves like one truncated to a page boundary.
//!
//! Stacked downward from `aligned_end`, the region is a fixed sequence of named
//! slices (this is the [`TailMap`], the one place the layout is spelled out):
//!
//! ```text
//!   aligned_end ─────────┐  (device end, page-aligned)
//!     anchor    1 page    │  identity beacon, write-once — see "Anchor" below
//!     config[B] slot_bytes│  mirrored config, B slot
//!     config[A] slot_bytes│  mirrored config, A slot
//!     intent    remainder │  write-intent window — parity disks only
//!   usable ──────────────┘  (top of the usable data prefix)
//! ```
//!
//! The reserve is the same size on data and parity disks, so their geometry is
//! **identical** — only the use of the intent slice differs: a parity disk
//! fills it with its write-intent log, a data disk leaves it reserved (data
//! disks carry no dirty-region tracking). The reserve is fixed once, large
//! enough that a parity disk's intent window can cover any realistic disk at
//! the array's region size, so the window never has to be relocated as the
//! array grows.
//!
//! Geometry is a pure function of `(dev_len, meta_len, config_slot_bytes)`;
//! open recomputes it from the `meta_len` the anchor recorded at format time,
//! so later changes to [`MetaParams::default`] can never mis-place an existing
//! array's window. Production uses [`MetaParams::default`]; the sim shrinks the
//! reserve (the layout is the contract, the constants are scale).
//!
//! # Anchor
//!
//! The **anchor** is the disk's identity beacon: a single self-verifying page
//! at a *fixed, always-findable* location — the last aligned page, at
//! `aligned_end − PAGE`. Because that offset depends on nothing but the raw
//! device length, discovery can identify a disk by reading exactly one page,
//! with no prior knowledge of the array. The anchor is the *root* of the tail
//! region: it records `meta_len`, which is all you need to reconstruct the rest
//! of the [`TailMap`] (via [`MetaGeometry::from_meta_len`]), plus the array and
//! disk GUIDs and a role hint. It is written **once**, at create/adopt time,
//! and never rewritten at runtime, so it has no torn-write exposure after
//! format. See [`Anchor`] and [`probe_anchor`].

use crate::blockdev::{AlignedBuf, BlockDev, DevError};
use crate::dev_adapters::WindowedDev;
use crate::format::svp::{self, PAGE_SIZE, PageRole, seal_page};
use crate::layout::align_down;
use crate::meta::{Guid, MemberRole, MetadataMode};

/// Fixed metadata reserve at the tail of EVERY member disk in legacy v1
/// (`MetadataMode::TailAll`), data and parity alike. Large enough that a
/// parity disk's intent window can cover any realistic HDD at the array's
/// region size; a data disk leaves the space below its config slots reserved.
/// The ublk vdev exposes `len − reserve`.
pub const META_RESERVE_BYTES: u64 = 512 << 20;

/// Default size of a `MetadataMode::ParityMeta` tail Partition 2 (`16 MiB`).
/// Holds 1 anchor page + 2×256 KiB config slots + 3,967-page intent window
/// (covering > 60 PiB at 1 GiB regions while reclaiming 496 MiB over v1).
pub const PARITY_META_TAIL_BYTES: u64 = 16 << 20;

/// GPT Partition Type GUID (RFC 4122 v4 / variant 1) for `ParityMeta`
/// Partition 1 (positional parity payload).
pub const FERRAID_PARITY_TYPE_GUID: &str = "66657272-6169-4470-8000-706172697479";

/// GPT Partition Type GUID (RFC 4122 v4 / variant 1) for `ParityMeta`
/// Partition 2 (dedicated metadata container: IntentLog + Config A/B + Anchor).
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

/// Legacy v1 tail metadata region format version (`TailAll`).
pub const META_FORMAT_VERSION_V1: u32 = 1;

/// v2 dedicated-partition metadata container format version (`ParityMeta`).
pub const META_FORMAT_VERSION_V2: u32 = 2;

/// Legacy alias for v1 metadata format version.
pub const META_FORMAT_VERSION: u32 = META_FORMAT_VERSION_V1;

/// `Anchor.layout_flags` bit 0: metadata lives in a dedicated GPT Partition 2
/// (`aligned_end == meta_len`, `usable() == 0` inside the metadata device).
pub const ANCHOR_FLAG_DEDICATED_PARTITION: u8 = 0x01;

/// Sizing knobs for a member's fixed tail region. `Default` is production
/// scale; sim tests shrink both fields.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MetaParams {
    /// Total fixed tail reserve (production: [`META_RESERVE_BYTES`]).
    pub reserve_bytes: u64,
    /// Bytes per config slot (the A/B pair reserved below the anchor page).
    pub config_slot_bytes: u64,
}

impl Default for MetaParams {
    fn default() -> Self {
        Self {
            reserve_bytes: META_RESERVE_BYTES,
            config_slot_bytes: 256 << 10,
        }
    }
}

/// Why a tail region could not be laid out.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MetaRegionError {
    /// Params are unusable (zero/unaligned config slot, a meta_len too small
    /// to hold the anchor and both config slots, or a zero region size).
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

/// The computed tail-region geometry of one member disk.
///
/// Serialized into each member's config entry so an ABSENT disk's geometry is
/// still known at start (it is otherwise only derivable by reading the disk).
/// Deserialized geometry is untrusted input: [`Self::check`] re-imposes the
/// [`Self::assemble`] invariants before it is used.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct MetaGeometry {
    aligned_end: u64,
    meta_len: u64,
    config_slot_bytes: u64,
}

/// One contiguous slice of the tail region: a byte offset on the underlying
/// disk plus a length. Every offset this module hands out is a `Slice` field,
/// so the offset arithmetic lives in exactly one place ([`MetaGeometry::map`]).
#[derive(Debug, Clone, Copy)]
struct Slice {
    off: u64,
    len: u64,
}

impl Slice {
    /// A [`WindowedDev`] over this slice of `dev` (the whole underlying disk).
    fn window<D: BlockDev>(&self, dev: D) -> Result<WindowedDev<D>, DevError> {
        WindowedDev::new(dev, self.off, self.len)
    }
}

/// The named slices of a member's tail region, in on-disk order top-down from
/// `aligned_end` (see the module diagram). This is the single source of truth
/// for the layout; every [`MetaGeometry`] accessor reads a field off it.
#[derive(Debug, Clone, Copy)]
struct TailMap {
    /// Identity beacon, one page at the very top. Write-once.
    anchor: Slice,
    /// Mirrored-config slots, `[A, B]`, directly below the anchor.
    config: [Slice; 2],
    /// Write-intent window: everything left between the config slots and the
    /// usable prefix. Non-empty on parity disks; reserved on data disks.
    intent: Slice,
}

impl MetaGeometry {
    /// Spell out the tail region as named slices, stacked downward from
    /// `aligned_end` — each slice sits directly below the one above it, exactly
    /// as the module diagram reads. This is the one place offsets are computed.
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
        // The intent window fills the gap between the usable prefix and slot A.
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

    /// Lay out a fixed tail region: `meta_len` bytes holding the anchor page
    /// and the two config slots, with `min_usable` bytes required below it.
    /// The single primitive behind [`data`](Self::data),
    /// [`parity`](Self::parity), and [`from_meta_len`](Self::from_meta_len).
    fn assemble(
        dev_len: u64,
        meta_len: u64,
        config_slot_bytes: u64,
        min_usable: u64,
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
        let aligned_end = align_down(dev_len, page);
        let Some(min_dev) = meta_len.checked_add(min_usable) else {
            return Err(MetaRegionError::DiskTooSmall);
        };
        if aligned_end < min_dev {
            return Err(MetaRegionError::DiskTooSmall);
        }
        Ok(Self {
            aligned_end,
            meta_len,
            config_slot_bytes,
        })
    }

    /// Lay out the fixed tail region of a DATA disk: `meta_len` bytes (in
    /// production [`META_RESERVE_BYTES`]) holding just the anchor page and the
    /// two config slots — there is no intent window on data disks; the space
    /// below the slots is reserved. The ublk vdev exposes `usable()`.
    pub fn data(
        dev_len: u64,
        meta_len: u64,
        config_slot_bytes: u64,
    ) -> Result<Self, MetaRegionError> {
        // Format-time layout is *by definition* what open-time reconstruction
        // yields from the same `meta_len`: delegate so the two can never drift.
        Self::from_meta_len(dev_len, meta_len, config_slot_bytes)
    }

    /// Rebuild a geometry from an anchor's recorded `meta_len` (the authority
    /// at open time — using the anchor instead of the sizing knobs means later
    /// changes to [`MetaParams`] defaults can never mis-place existing arrays'
    /// windows).
    pub fn from_meta_len(
        dev_len: u64,
        meta_len: u64,
        config_slot_bytes: u64,
    ) -> Result<Self, MetaRegionError> {
        Self::assemble(dev_len, meta_len, config_slot_bytes, PAGE_SIZE as u64)
    }

    /// Lay out the tail region of a PARITY disk of `dev_len` bytes for an array
    /// with the given `region_size` (the intent dirty-region unit). The reserve
    /// is fixed at `params.reserve_bytes`; this verifies the resulting intent
    /// window can cover the disk's own whole (aligned) length at `region_size`
    /// — the upper bound on any parity cover this disk can ever serve — so the
    /// window never has to be relocated as the array grows.
    pub fn parity(
        dev_len: u64,
        region_size: u64,
        params: MetaParams,
    ) -> Result<Self, MetaRegionError> {
        if region_size == 0 {
            return Err(MetaRegionError::InvalidParams);
        }
        // A parity disk needs at least one region_size of usable space.
        let geom = Self::assemble(
            dev_len,
            params.reserve_bytes,
            params.config_slot_bytes,
            region_size,
        )?;
        let rc_cap = geom.aligned_end.div_ceil(region_size).max(1);
        if geom.intent_window_len() < crate::intent::device_len_required(rc_cap) {
            return Err(MetaRegionError::DiskTooSmall);
        }
        Ok(geom)
    }

    /// Lay out a dedicated metadata partition (`MetadataMode::ParityMeta`
    /// Partition 2) of `part_len` bytes, where the entire page-aligned span
    /// `[0, aligned_end)` is the metadata container (`aligned_end == meta_len`,
    /// `usable() == 0`). Verifies the intent window can cover
    /// `ceil(parity_usable_len / region_size)` regions.
    pub fn dedicated_partition(
        part_len: u64,
        parity_usable_len: u64,
        region_size: u64,
        params: MetaParams,
    ) -> Result<Self, MetaRegionError> {
        let page = PAGE_SIZE as u64;
        if region_size == 0
            || params.config_slot_bytes < page
            || !params.config_slot_bytes.is_multiple_of(page)
        {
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
        let geom = Self::assemble(part_len, aligned_end, params.config_slot_bytes, 0)?;
        let rc_cap = parity_usable_len.div_ceil(region_size).max(1);
        let Some(required_intent) = crate::intent::checked_device_len_required(rc_cap) else {
            return Err(MetaRegionError::DiskTooSmall);
        };
        if geom.intent_window_len() < required_intent {
            return Err(MetaRegionError::DiskTooSmall);
        }
        Ok(geom)
    }

    /// Rebuild a dedicated-partition geometry at open time from a v2 anchor's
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
        Self::assemble(part_len, meta_len, config_slot_bytes, 0)
    }

    /// Page-aligned end offset of the device or dedicated metadata partition.
    pub fn aligned_end(&self) -> u64 {
        self.aligned_end
    }

    /// Bytes reserved per mirrored config slot (A and B each occupy this size).
    pub fn config_slot_bytes(&self) -> u64 {
        self.config_slot_bytes
    }

    /// Total bytes reserved at the tail (from `usable()` to `aligned_end`).
    pub fn meta_len(&self) -> u64 {
        self.meta_len
    }

    /// Usable (parity-data) length: everything below the metadata region
    /// (`0` for a dedicated `ParityMeta` Partition 2 container).
    pub fn usable(&self) -> u64 {
        self.aligned_end
            .checked_sub(self.meta_len)
            .expect("MetaGeometry invariant: aligned_end >= meta_len")
    }

    /// Re-impose the [`Self::assemble`] invariants on a geometry that came from
    /// an untrusted source (a deserialized config entry): page alignment, a
    /// sane config-slot size, room for the anchor + both slots, and at least one
    /// usable page below the reserve (v1 `TailAll` invariant).
    pub fn check(&self) -> Result<(), MetaRegionError> {
        self.check_for_mode(MetadataMode::TailAll)
    }

    /// Re-impose mode-appropriate invariants on a deserialized [`MetaGeometry`]:
    /// - [`MetadataMode::TailAll`]: `aligned_end >= meta_len + PAGE_SIZE`.
    /// - [`MetadataMode::ParityMeta`]: `aligned_end == meta_len` (`usable() == 0`).
    /// - [`MetadataMode::OffArray`]: never valid (no on-disk metadata region).
    pub fn check_for_mode(&self, mode: MetadataMode) -> Result<(), MetaRegionError> {
        let min_usable = match mode {
            MetadataMode::TailAll => PAGE_SIZE as u64,
            MetadataMode::ParityMeta => {
                if self.aligned_end != self.meta_len {
                    return Err(MetaRegionError::InvalidParams);
                }
                0
            }
            MetadataMode::OffArray => return Err(MetaRegionError::InvalidParams),
        };
        let rebuilt = Self::assemble(
            self.aligned_end,
            self.meta_len,
            self.config_slot_bytes,
            min_usable,
        )?;
        if rebuilt == *self {
            Ok(())
        } else {
            Err(MetaRegionError::InvalidParams)
        }
    }

    /// Byte offset of the (reserved) anchor page. Exposed for fault-injection
    /// tests that scribble on the raw anchor bytes; runtime code writes the
    /// anchor via [`write_anchor`](Self::write_anchor).
    pub fn anchor_off(&self) -> u64 {
        self.map().anchor.off
    }

    /// Length of the intent window: the whole region minus the anchor page and
    /// the two config slots. Exposed so callers can check it holds their
    /// intent log ([`intent::device_len_required`](crate::intent::device_len_required)).
    pub fn intent_window_len(&self) -> u64 {
        self.map().intent.len
    }

    /// A [`WindowedDev`] view of the intent window on `dev` (the whole
    /// underlying parity disk this geometry was computed for).
    pub fn intent_window<D: BlockDev>(&self, dev: D) -> Result<WindowedDev<D>, DevError> {
        self.map().intent.window(dev)
    }

    /// A [`WindowedDev`] view of the parity-data (usable) prefix of `dev`.
    pub fn parity_data<D: BlockDev>(&self, dev: D) -> Result<WindowedDev<D>, DevError> {
        WindowedDev::new(dev, 0, self.usable())
    }

    /// A [`WindowedDev`] view of config slot 0 (A) or 1 (B) on `dev`.
    pub fn config_slot<D: BlockDev>(&self, dev: D, slot: u8) -> Result<WindowedDev<D>, DevError> {
        debug_assert!(slot < 2);
        self.map().config[slot as usize].window(dev)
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
    /// Durably write a v2 dedicated-partition anchor page (`ParityMeta`
    /// Partition 2, write-once) recording `self.meta_len()` and
    /// `self.config_slot_bytes()`.
    pub async fn write_anchor_v2<D: BlockDev>(
        &self,
        dev: &D,
        array_guid: Guid,
        disk_guid: Guid,
    ) -> Result<(), AnchorError> {
        if self.aligned_end != self.meta_len {
            return Err(AnchorError::Corrupt);
        }
        let anchor =
            Anchor::v2_dedicated(array_guid, disk_guid, self.meta_len, self.config_slot_bytes);
        self.write_anchor(dev, &anchor).await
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
// [0..32)   array_guid        (full 256-bit; bytes 0..16 must equal SVP uuid)
// [32..64)  disk_guid
// [64..72)  meta_len          u64 LE (tail reserve in v1; total meta part in v2)
// [72]      role hint         u8  (0 data / 1 parity; 1 parity in v2)
// [73]      layout_flags      u8  (v1: 0; v2: bit 0 = ANCHOR_FLAG_DEDICATED_PARTITION)
// [74..76)  reserved          (zero)
// [76..80)  format_version    u32 LE (1 = v1 TailAll, 2 = v2 ParityMeta)
// [80..88)  config_slot_bytes u64 LE (v1: 0 => frozen 256 KiB; v2: explicit)
// [88..96)  reserved          (zero)

const ANCHOR_V1_MIN_LEN: usize = 80;
const ANCHOR_LEN: usize = 96;

/// The identity a member disk carries at a fixed offset from its end.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Anchor {
    pub array_guid: Guid,
    pub disk_guid: Guid,
    /// Total tail-region bytes (v1) or dedicated Partition 2 bytes (v2).
    pub meta_len: u64,
    /// Discovery hint; the mirrored config is the authority.
    pub role: MemberRole,
    /// Layout flags (`0` for v1 whole-disk tail;
    /// [`ANCHOR_FLAG_DEDICATED_PARTITION`] for v2 Partition 2).
    pub layout_flags: u8,
    /// Anchor format version ([`META_FORMAT_VERSION_V1`] or
    /// [`META_FORMAT_VERSION_V2`]).
    pub format_version: u32,
    /// Explicit config-slot size in bytes (`0` in v1 means the frozen `256 KiB`
    /// default; explicit in v2).
    pub config_slot_bytes: u64,
}

impl Anchor {
    /// Construct a legacy v1 whole-disk tail anchor (`TailAll`).
    pub fn v1(array_guid: Guid, disk_guid: Guid, meta_len: u64, role: MemberRole) -> Self {
        Self {
            array_guid,
            disk_guid,
            meta_len,
            role,
            layout_flags: 0,
            format_version: META_FORMAT_VERSION_V1,
            config_slot_bytes: 0,
        }
    }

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
            format_version: META_FORMAT_VERSION_V2,
            config_slot_bytes,
        }
    }

    /// Construct a v2 dedicated-partition parity anchor (`ParityMeta` Partition 2).
    pub fn v2_dedicated(
        array_guid: Guid,
        disk_guid: Guid,
        meta_len: u64,
        config_slot_bytes: u64,
    ) -> Self {
        Self::v2(
            array_guid,
            disk_guid,
            meta_len,
            MemberRole::Parity,
            ANCHOR_FLAG_DEDICATED_PARTITION,
            config_slot_bytes,
        )
    }

    /// True when this anchor describes a dedicated metadata partition
    /// (`aligned_end == meta_len`, `usable() == 0`).
    pub fn is_dedicated_partition(&self) -> bool {
        (self.layout_flags & ANCHOR_FLAG_DEDICATED_PARTITION) != 0
    }

    /// Resolved config-slot size: explicit value when non-zero, else the
    /// frozen v1 default (`256 KiB`).
    pub fn effective_config_slot_bytes(&self) -> u64 {
        if self.config_slot_bytes != 0 {
            self.config_slot_bytes
        } else {
            MetaParams::default().config_slot_bytes
        }
    }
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
    let version = if a.format_version == 0 {
        META_FORMAT_VERSION_V1
    } else {
        a.format_version
    };
    if version >= META_FORMAT_VERSION_V2 {
        b[73] = a.layout_flags;
        b[80..88].copy_from_slice(&a.config_slot_bytes.to_le_bytes());
    }
    b[76..80].copy_from_slice(&version.to_le_bytes());
    b
}

fn decode_anchor(svp_uuid: &[u8; 16], payload: &[u8]) -> Result<Anchor, AnchorError> {
    if payload.len() < ANCHOR_V1_MIN_LEN {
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
    let (layout_flags, config_slot_bytes) = match version {
        META_FORMAT_VERSION_V1 => (0, 0),
        META_FORMAT_VERSION_V2 => {
            if payload.len() < ANCHOR_LEN {
                return Err(AnchorError::Corrupt);
            }
            let flags = payload[73];
            if flags & !ANCHOR_FLAG_DEDICATED_PARTITION != 0 {
                return Err(AnchorError::Corrupt);
            }
            let slot_bytes = u64::from_le_bytes(payload[80..88].try_into().unwrap());
            (flags, slot_bytes)
        }
        _ => return Err(AnchorError::Corrupt),
    };
    Ok(Anchor {
        array_guid,
        disk_guid: Guid(disk_guid),
        meta_len,
        role,
        layout_flags,
        format_version: version,
        config_slot_bytes,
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

    /// Sim-scale params: a 4 KiB "slot" and a 28 KiB reserve — exactly the
    /// tail geometry the sim rigs use (anchor + two slots + a 4-page window).
    fn small() -> MetaParams {
        MetaParams {
            reserve_bytes: 28 * 1024,
            config_slot_bytes: 4096,
        }
    }

    #[test]
    fn production_scale_layout() {
        // 20 TB disk, 1 GiB regions.
        let len = 20_000_000_000_000u64;
        let g = MetaGeometry::parity(len, 1 << 30, MetaParams::default()).unwrap();
        // The reserve is fixed, not sized to the disk.
        assert_eq!(g.meta_len(), META_RESERVE_BYTES);
        assert_eq!(g.usable(), align_down(len, 4096) - META_RESERVE_BYTES);
        // The slices stack contiguously, top-down: intent | A | B | anchor.
        let m = g.map();
        assert_eq!(m.intent.off, g.usable());
        assert_eq!(m.intent.off + m.intent.len, m.config[0].off);
        assert_eq!(m.config[0].off + m.config[0].len, m.config[1].off);
        assert_eq!(m.config[1].off + m.config[1].len, m.anchor.off);
        assert_eq!(m.anchor.off + m.anchor.len, align_down(len, 4096));
        // The public accessors agree with the map.
        assert_eq!(g.anchor_off(), m.anchor.off);
        assert_eq!(g.intent_window_len(), m.intent.len);
        // The fixed window comfortably holds the required intent pages.
        let rc = align_down(len, 4096).div_ceil(1 << 30);
        assert!(g.intent_window_len() >= crate::intent::device_len_required(rc));
    }

    #[test]
    fn sim_scale_layout() {
        // 128 KiB parity disk + 64 KiB regions, small params.
        let g = MetaGeometry::parity(128 * 1024 + 24 * 1024, 64 * 1024, small()).unwrap();
        // meta_len is the fixed 28 KiB reserve: anchor + 2 slots + 4-page window.
        assert_eq!(g.meta_len(), 4096 + 2 * 4096 + 4 * 4096);
        assert!(g.usable() >= 2 * 64 * 1024 - g.meta_len());
        assert_eq!(g.intent_window_len(), 4 * 4096);
    }

    #[test]
    fn data_and_parity_share_geometry() {
        // Same disk length + reserve => identical geometry; only the use of the
        // sub-slot space (intent window vs reserved) differs by role.
        let len = 1 << 30;
        let p = MetaParams::default();
        let dg = MetaGeometry::data(len, META_RESERVE_BYTES, p.config_slot_bytes).unwrap();
        let pg = MetaGeometry::parity(len, 1 << 20, p).unwrap();
        assert_eq!(dg, pg);
    }

    #[test]
    fn unaligned_dev_len_ignores_slack() {
        let g = MetaGeometry::parity(256 * 1024 + 100, 64 * 1024, small()).unwrap();
        assert_eq!(g.anchor_off() + 4096, 256 * 1024); // slack above never used
    }

    #[test]
    fn too_small_and_invalid_params_rejected() {
        // Disk smaller than the fixed reserve + one region.
        assert_eq!(
            MetaGeometry::parity(64 * 1024, 64 * 1024, small()),
            Err(MetaRegionError::DiskTooSmall)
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
    fn window_too_small_for_disk_rejected() {
        // A large disk at a tiny region needs more intent pages than a small
        // (sim) reserve can hold: the growth guard rejects it up front.
        assert_eq!(
            MetaGeometry::parity(64u64 << 30, 4096, small()),
            Err(MetaRegionError::DiskTooSmall)
        );
    }

    #[test]
    fn growth_headroom_covers_whole_disk() {
        // The window covers the disk's own whole length at region_size, so any
        // parity_cover <= usable() fits regardless of current data-disk sizes.
        let g = MetaGeometry::parity(1 << 30, 1 << 20, small()).unwrap();
        let max_regions = g.usable().div_ceil(1 << 20);
        assert!(g.intent_window_len() >= crate::intent::device_len_required(max_regions));
    }

    #[test]
    fn overflow_params_rejected_without_panic_or_wrap() {
        // 2 * config_slot_bytes overflows u64 even though config_slot_bytes is
        // page-aligned.
        let slot_overflow = 1u64 << 63;
        assert_eq!(
            MetaGeometry::data(2 << 20, 3 * 4096, slot_overflow),
            Err(MetaRegionError::InvalidParams)
        );
        let hostile_slot: MetaGeometry = serde_json::from_str(&format!(
            r#"{{"aligned_end": 2097152, "meta_len": 12288, "config_slot_bytes": {slot_overflow}}}"#
        ))
        .unwrap();
        assert_eq!(hostile_slot.check(), Err(MetaRegionError::InvalidParams));

        // meta_len + min_usable overflows u64 even though meta_len is
        // page-aligned.
        let meta_overflow = u64::MAX - 4095;
        assert_eq!(
            MetaGeometry::data(2 << 20, meta_overflow, 4096),
            Err(MetaRegionError::DiskTooSmall)
        );
        let hostile_meta: MetaGeometry = serde_json::from_str(&format!(
            r#"{{"aligned_end": 2097152, "meta_len": {meta_overflow}, "config_slot_bytes": 4096}}"#
        ))
        .unwrap();
        assert_eq!(hostile_meta.check(), Err(MetaRegionError::DiskTooSmall));

        // Both near u64::MAX/2: 2 * slot fits, + page fits, + min_usable overflows.
        let half_slot = (u64::MAX / 2) & !4095;
        assert_eq!(
            MetaGeometry::data(u64::MAX, meta_overflow, half_slot),
            Err(MetaRegionError::DiskTooSmall)
        );

        // Parity with huge region_size or reserve_bytes.
        assert_eq!(
            MetaGeometry::parity(2 << 20, u64::MAX, small()),
            Err(MetaRegionError::DiskTooSmall)
        );
        assert_eq!(
            MetaGeometry::parity(
                u64::MAX,
                4096,
                MetaParams {
                    reserve_bytes: meta_overflow,
                    config_slot_bytes: 4096,
                }
            ),
            Err(MetaRegionError::DiskTooSmall)
        );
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
    fn dedicated_partition_variant_a_and_b_layouts() {
        let p = MetaParams::default(); // 256 KiB config slots
        // Variant A: 16 MiB tail Partition 2 covering a 20 TB drive at 1 GiB regions.
        let va = MetaGeometry::dedicated_partition(
            PARITY_META_TAIL_BYTES,
            20_000_000_000_000,
            1 << 30,
            p,
        )
        .unwrap();
        assert_eq!(va.usable(), 0);
        assert_eq!(va.aligned_end(), PARITY_META_TAIL_BYTES);
        assert_eq!(va.meta_len(), PARITY_META_TAIL_BYTES);
        assert_eq!(va.intent_window_len(), 3967 * PAGE_SIZE as u64);
        assert_eq!(va.check_for_mode(MetadataMode::ParityMeta), Ok(()));
        assert_eq!(
            va.check_for_mode(MetadataMode::TailAll),
            Err(MetaRegionError::DiskTooSmall)
        );
        assert_eq!(
            va.check_for_mode(MetadataMode::OffArray),
            Err(MetaRegionError::InvalidParams)
        );

        // Variant B (512B): LBA 40..=2047 = 1004 KiB = 251 pages -> 122 intent pages.
        let vb512 =
            MetaGeometry::dedicated_partition(1004 << 10, 100u64 << 40, 64 << 20, p).unwrap();
        assert_eq!(vb512.usable(), 0);
        assert_eq!(vb512.intent_window_len(), 122 * PAGE_SIZE as u64);

        // Variant B (4Kn): LBA 6..=255 = 1000 KiB = 250 pages -> 121 intent pages.
        let vb4k =
            MetaGeometry::dedicated_partition(1000 << 10, 100u64 << 40, 64 << 20, p).unwrap();
        assert_eq!(vb4k.intent_window_len(), 121 * PAGE_SIZE as u64);

        // Variant B (64 KiB alt): 960 KiB = 240 pages -> 111 intent pages.
        let vb64 = MetaGeometry::dedicated_partition(960 << 10, 100u64 << 40, 64 << 20, p).unwrap();
        assert_eq!(vb64.intent_window_len(), 111 * PAGE_SIZE as u64);

        // Too small for even anchor + 2 config slots -> DiskTooSmall.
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
            MetaGeometry::dedicated_partition(PARITY_META_TAIL_BYTES, 1 << 30, 0, p),
            Err(MetaRegionError::InvalidParams)
        );
    }

    #[test]
    fn anchor_v1_and_v2_codec_compat() {
        let ag = Guid([0xAA; 32]);
        let dg = Guid([0x11; 32]);

        // v1 80-byte payload backward-compat decode.
        let mut raw_v1_80 = vec![0u8; 80];
        raw_v1_80[0..32].copy_from_slice(&ag.0);
        raw_v1_80[32..64].copy_from_slice(&dg.0);
        raw_v1_80[64..72].copy_from_slice(&META_RESERVE_BYTES.to_le_bytes());
        raw_v1_80[72] = 0; // Data
        raw_v1_80[76..80].copy_from_slice(&META_FORMAT_VERSION_V1.to_le_bytes());
        let decoded_v1 = decode_anchor(&ag.uuid16(), &raw_v1_80).unwrap();
        assert_eq!(
            decoded_v1,
            Anchor::v1(ag, dg, META_RESERVE_BYTES, MemberRole::Data)
        );
        assert!(!decoded_v1.is_dedicated_partition());
        assert_eq!(
            decoded_v1.effective_config_slot_bytes(),
            MetaParams::default().config_slot_bytes
        );

        // v2 dedicated partition roundtrip.
        let a2 = Anchor::v2_dedicated(ag, dg, PARITY_META_TAIL_BYTES, 256 << 10);
        let enc = encode_anchor(&a2);
        assert_eq!(enc.len(), ANCHOR_LEN);
        assert_eq!(enc[73], ANCHOR_FLAG_DEDICATED_PARTITION);
        let dec = decode_anchor(&ag.uuid16(), &enc).unwrap();
        assert_eq!(dec, a2);
        assert!(dec.is_dedicated_partition());
        assert_eq!(dec.effective_config_slot_bytes(), 256 << 10);

        // Truncated v2 payload (< 96 bytes) rejected.
        assert_eq!(
            decode_anchor(&ag.uuid16(), &enc[..80]),
            Err(AnchorError::Corrupt)
        );
        // Unknown v2 flag bit rejected.
        let mut bad_flags = enc.clone();
        bad_flags[73] = 0x02;
        assert_eq!(
            decode_anchor(&ag.uuid16(), &bad_flags),
            Err(AnchorError::Corrupt)
        );
    }
}
