//! Zero-unsafe 4080-byte `zerocopy` wire format for mirrored pool config
//! pages ([`ConfigPage`]) and offline config inspection ([`inspect_config_device`]).
//!
//! Every config replica — whether a GPT metadata partition (`>= 8 KiB`) or a
//! host `config.img` (`8 KiB`) — stores the exact same two-page layout:
//!
//! ```text
//! Page 0 (offset    0): Slot A — SealedPage<ConfigPage> (4080 B body + 16 B XXH3-128)
//! Page 1 (offset 4096): Slot B — SealedPage<ConfigPage> (4080 B body + 16 B XXH3-128)
//! ```
//!
//! `ConfigPage` splits cleanly into:
//! - `[0..96)` [`ConfigPageHeader`] (`magic`, `format_version`, `role`, `phase`,
//!   `array_guid`, `seqno`, `epoch`, `parent_hash`, `payload_hash`, `payload_len`)
//! - `[96..4080)` [`ConfigPayload`] (`ArrayMetaHeader`, `[WireParityExtra; 3]`,
//!   `[WireLineageEntry; 4]`, `[WireMemberEntry; 64]`, `reserved_tail`)
//!
//! `payload_hash` is `XXH3-128` over `[96..4080)` (`ConfigPayload::as_bytes()`),
//! so [`canonical_meta_hash`] produces the exact same 128-bit digest directly
//! from an [`ArrayMeta`].

use core::mem::{align_of, offset_of, size_of};

use serde::{Deserialize, Serialize};
use xxhash_rust::xxh3::xxh3_128;
use zerocopy::little_endian::{U16, U32, U64};
use zerocopy::{FromBytes, FromZeros, Immutable, IntoBytes, KnownLayout};

use crate::blockdev::{AlignedBuf, BlockDev, DevResult};
use crate::format::sealed::{
    FORMAT_MAGIC, FORMAT_VERSION, PAGE_SIZE, PageRole, SEALED_BODY_LEN, SealedPage, SealedRecord,
    is_all_zero,
};
use crate::meta::{
    ARRAY_META_FORMAT_VERSION, ArrayMeta, ConfigPlacement, Guid, Hash128, IntentPartUuid,
    LineageEntry, MAX_ARRAY_NAME_LEN, MAX_LINEAGE_ENTRIES, MAX_MEMBERS, MemberMeta, MemberRoleSpec,
    MemberState, MetaError, MetaPartUuid, PayloadPartUuid, PoolGuid, PoolName,
};
use crate::parity::{DataSlot, ParityKind};

/// Exact byte length of [`ConfigPageHeader`].
const CONFIG_HEADER_LEN: usize = 96;

/// Exact byte length of [`ConfigPayload`] (`SEALED_BODY_LEN - CONFIG_HEADER_LEN`).
pub const CONFIG_PAYLOAD_LEN: usize = SEALED_BODY_LEN - CONFIG_HEADER_LEN;

/// Minimum backing device size required for an A/B [`ConfigPage`] pair (`8 KiB`).
pub const CONFIG_MIN_BYTES: u64 = 2 * PAGE_SIZE as u64;

/// Fixed wire slot width for [`ArrayMetaHeader::array_name`] (`[0..64)`).
///
/// Valid pool names are `1..=MAX_ARRAY_NAME_LEN` (`63`) ASCII bytes, so bytes
/// `[array_name_len..64)` (including byte `63`) are always zero.
pub(crate) const ARRAY_NAME_WIRE_BYTES: usize = 64;

const MEMBER_FLAG_IS_PARITY: u32 = 1 << 0;
const MEMBER_FLAG_IS_FAILED: u32 = 1 << 1;
const ALL_MEMBER_FLAGS: u32 = MEMBER_FLAG_IS_PARITY | MEMBER_FLAG_IS_FAILED;

const PLACEMENT_ALL: u8 = 0;
const PLACEMENT_PARITY: u8 = 1;
const PLACEMENT_HOST: u8 = 2;

/// 2PC commit state of a config version across all replicas.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CommitPhase {
    Tentative = 0,
    Committed = 1,
}

impl CommitPhase {
    const fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::Tentative),
            1 => Some(Self::Committed),
            _ => None,
        }
    }
}

/// 96-byte wire header at `[0..96)` inside [`ConfigPage`].
#[derive(Debug, FromBytes, IntoBytes, Immutable, KnownLayout, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct ConfigPageHeader {
    pub magic: [u8; 8],
    pub format_version: U32,
    pub role: u8,
    pub phase: u8,
    pub reserved0: U16,
    pub array_guid: [u8; 16],
    pub seqno: U64,
    pub epoch: U64,
    pub parent_hash: [u8; 16],
    pub payload_hash: [u8; 16],
    pub payload_len: U16,
    pub reserved1: [u8; 14],
}

const _: () = assert!(size_of::<ConfigPageHeader>() == CONFIG_HEADER_LEN);
const _: () = assert!(align_of::<ConfigPageHeader>() == 1);

/// 128-byte pool-level header inside [`ConfigPayload`].
#[derive(Debug, FromBytes, IntoBytes, Immutable, KnownLayout, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct ArrayMetaHeader {
    pub array_name: [u8; ARRAY_NAME_WIRE_BYTES],
    pub granule_size: U64,
    pub region_size: U64,
    pub member_count: U16,
    pub array_name_len: u8,
    pub config_placement: u8,
    pub lineage_len: u8,
    pub io_align: U32,
    pub expected_host_replicas: U16,
    pub reserved: [u8; 37],
}

const _: () = assert!(size_of::<ArrayMetaHeader>() == 128);
const _: () = assert!(align_of::<ArrayMetaHeader>() == 1);
const _: () = assert!(offset_of!(ArrayMetaHeader, array_name) == 0);
const _: () = assert!(offset_of!(ArrayMetaHeader, granule_size) == 64);
const _: () = assert!(offset_of!(ArrayMetaHeader, region_size) == 72);
const _: () = assert!(offset_of!(ArrayMetaHeader, member_count) == 80);
const _: () = assert!(offset_of!(ArrayMetaHeader, array_name_len) == 82);
const _: () = assert!(offset_of!(ArrayMetaHeader, config_placement) == 83);
const _: () = assert!(offset_of!(ArrayMetaHeader, lineage_len) == 84);
const _: () = assert!(offset_of!(ArrayMetaHeader, io_align) == 85);
const _: () = assert!(offset_of!(ArrayMetaHeader, expected_host_replicas) == 89);
const _: () = assert!(offset_of!(ArrayMetaHeader, reserved) == 91);

/// 24-byte per-parity-slot fencing & intent-partition metadata (`P=0, Q=1, R=2`).
#[derive(Debug, FromBytes, IntoBytes, Immutable, KnownLayout, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct WireParityExtra {
    pub parity_epoch: U64,
    pub intent_part_uuid: [u8; 16],
}

const _: () = assert!(size_of::<WireParityExtra>() == 24);
const _: () = assert!(align_of::<WireParityExtra>() == 1);

/// 24-byte ancestor lineage entry inside [`ConfigPayload`].
#[derive(Debug, FromBytes, IntoBytes, Immutable, KnownLayout, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct WireLineageEntry {
    pub seqno: U64,
    pub blob_hash: [u8; 16],
}

const _: () = assert!(size_of::<WireLineageEntry>() == 24);
const _: () = assert!(align_of::<WireLineageEntry>() == 1);

/// 48-byte per-member wire record inside [`ConfigPayload`].
///
/// Presence of an on-disk config replica is encoded directly by a non-zero
/// `meta_part_uuid` (all-zero encodes `None`); no separate `HAS_CONFIG` flag
/// bit is used.
#[derive(Debug, FromBytes, IntoBytes, Immutable, KnownLayout, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct WireMemberEntry {
    pub flags: U32,
    pub slot: u8,
    pub reserved: [u8; 3],
    pub part_uuid: [u8; 16],
    pub meta_part_uuid: [u8; 16],
    pub usable_bytes: U64,
}

const _: () = assert!(size_of::<WireMemberEntry>() == 48);
const _: () = assert!(align_of::<WireMemberEntry>() == 1);
const _: () = assert!(offset_of!(WireMemberEntry, flags) == 0);
const _: () = assert!(offset_of!(WireMemberEntry, slot) == 4);
const _: () = assert!(offset_of!(WireMemberEntry, reserved) == 5);
const _: () = assert!(offset_of!(WireMemberEntry, part_uuid) == 8);
const _: () = assert!(offset_of!(WireMemberEntry, meta_part_uuid) == 24);
const _: () = assert!(offset_of!(WireMemberEntry, usable_bytes) == 40);

/// 3984-byte canonical payload (`[96..4080)`) hashed by `payload_hash`.
#[derive(Debug, FromBytes, IntoBytes, Immutable, KnownLayout, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct ConfigPayload {
    pub meta_header: ArrayMetaHeader,
    pub parity_extra: [WireParityExtra; 3],
    pub lineage: [WireLineageEntry; MAX_LINEAGE_ENTRIES],
    pub members: [WireMemberEntry; MAX_MEMBERS],
    pub reserved_tail: [u8; 616],
}

const _: () = assert!(size_of::<ConfigPayload>() == CONFIG_PAYLOAD_LEN);
const _: () = assert!(align_of::<ConfigPayload>() == 1);

/// Complete 4080-byte body of one v2 `SealedPage` config slot.
#[derive(Debug, FromBytes, IntoBytes, Immutable, KnownLayout, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct ConfigPage {
    pub header: ConfigPageHeader,
    pub payload: ConfigPayload,
}

const _: () = assert!(size_of::<ConfigPage>() == SEALED_BODY_LEN);
const _: () = assert!(align_of::<ConfigPage>() == 1);

/// Decoded, strictly verified contents of one [`ConfigPage`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct DecodedConfigPage {
    pub seqno: u64,
    pub epoch: u64,
    pub phase: CommitPhase,
    pub payload_hash: Hash128,
    pub parent_hash: Hash128,
    pub meta: ArrayMeta,
}

impl DecodedConfigPage {
    /// True iff `self` and `other` carry the same [`ArrayMeta`] content
    /// (`array_guid` from the page header plus the 128-bit `payload_hash` over
    /// the canonical [`ConfigPayload`]).
    pub(crate) fn same_content(&self, other: &Self) -> bool {
        (self.meta.array_guid, self.payload_hash) == (other.meta.array_guid, other.payload_hash)
    }
}

impl SealedRecord for DecodedConfigPage {
    type Wire = ConfigPage;
    type Context = Option<PoolGuid>;
    const ROLE: PageRole = PageRole::Config;

    fn parse_wire(wire: &ConfigPage, expect_guid: Option<PoolGuid>) -> Option<Self> {
        wire.decode_and_verify(expect_guid.as_ref()).ok()
    }
}

/// Specific reason [`ConfigPage::decode_and_verify`] rejected a page.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ConfigDecodeError {
    BadMagic,
    UnsupportedFormatVersion(u32),
    BadRole(u8),
    BadPhase(u8),
    ZeroSeqno,
    ZeroEpoch,
    UnexpectedArrayGuid { expected: PoolGuid, found: Guid },
    BadPayloadLen(u16),
    BadPayloadHash,
    NonZeroReserved,
    BadArrayNameLen(u8),
    BadArrayNameUtf8,
    BadConfigPlacement(u8),
    TooManyMembers(u16),
    TooManyLineageEntries(u8),
    UnknownMemberFlags(u32),
    InvalidMemberSlot(u8),
    InvalidMeta(MetaError),
}

impl std::fmt::Display for ConfigDecodeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ConfigDecodeError::BadMagic => f.write_str("bad config page magic"),
            ConfigDecodeError::UnsupportedFormatVersion(v) => {
                write!(f, "unsupported config page format_version: {v}")
            }
            ConfigDecodeError::BadRole(r) => write!(f, "unexpected page role: {r}"),
            ConfigDecodeError::BadPhase(p) => write!(f, "invalid commit phase: {p}"),
            ConfigDecodeError::ZeroSeqno => f.write_str("config page seqno must be non-zero"),
            ConfigDecodeError::ZeroEpoch => f.write_str("config page epoch must be non-zero"),
            ConfigDecodeError::UnexpectedArrayGuid { expected, found } => {
                write!(f, "array_guid mismatch (expected {expected}, got {found})")
            }
            ConfigDecodeError::BadPayloadLen(n) => {
                write!(
                    f,
                    "unexpected payload_len {n} (expected {CONFIG_PAYLOAD_LEN})"
                )
            }
            ConfigDecodeError::BadPayloadHash => f.write_str("payload_hash mismatch"),
            ConfigDecodeError::NonZeroReserved => {
                f.write_str("non-zero reserved or unused padding bytes")
            }
            ConfigDecodeError::BadArrayNameLen(n) => {
                write!(f, "invalid array_name_len {n} (max {MAX_ARRAY_NAME_LEN})")
            }
            ConfigDecodeError::BadArrayNameUtf8 => f.write_str("array_name is not valid UTF-8"),
            ConfigDecodeError::BadConfigPlacement(v) => {
                write!(f, "invalid config_placement byte: {v}")
            }
            ConfigDecodeError::TooManyMembers(n) => {
                write!(f, "member_count {n} exceeds max {MAX_MEMBERS}")
            }
            ConfigDecodeError::TooManyLineageEntries(n) => {
                write!(f, "lineage_len {n} exceeds max {MAX_LINEAGE_ENTRIES}")
            }
            ConfigDecodeError::UnknownMemberFlags(fl) => {
                write!(f, "unknown member flags: {fl:#x}")
            }
            ConfigDecodeError::InvalidMemberSlot(s) => {
                write!(f, "invalid member slot {s} in config page")
            }
            ConfigDecodeError::InvalidMeta(e) => write!(f, "invalid ArrayMeta: {e}"),
        }
    }
}

impl std::error::Error for ConfigDecodeError {}

impl ConfigPayload {
    /// Encode a validated [`ArrayMeta`] into its canonical 3984-byte wire payload.
    pub fn try_from_meta(meta: &ArrayMeta) -> Result<Self, MetaError> {
        meta.validate()?;

        let mut payload = Self::new_zeroed();
        let name_bytes = meta.array_name.as_bytes();
        payload.meta_header.array_name[..name_bytes.len()].copy_from_slice(name_bytes);
        payload.meta_header.granule_size = U64::new(meta.granule_size);
        payload.meta_header.region_size = U64::new(meta.region_size);
        payload.meta_header.member_count = U16::new(meta.members.len() as u16);
        payload.meta_header.array_name_len = name_bytes.len() as u8;
        payload.meta_header.config_placement = match meta.config_placement {
            ConfigPlacement::All => PLACEMENT_ALL,
            ConfigPlacement::Parity => PLACEMENT_PARITY,
            ConfigPlacement::Host => PLACEMENT_HOST,
        };
        payload.meta_header.lineage_len = meta.lineage.len() as u8;
        payload.meta_header.io_align = U32::new(meta.io_align);
        payload.meta_header.expected_host_replicas = U16::new(meta.expected_host_replicas);

        for (dst, src) in payload.lineage.iter_mut().zip(meta.lineage.iter()) {
            dst.seqno = U64::new(src.seqno);
            dst.blob_hash = src.blob_hash.0;
        }

        for (dst, src) in payload.members.iter_mut().zip(meta.members.iter()) {
            let mut flags = 0u32;
            let slot = match src.role_spec {
                MemberRoleSpec::Data { slot } => slot.get(),
                MemberRoleSpec::Parity {
                    kind,
                    parity_epoch,
                    intent_part_uuid,
                } => {
                    flags |= MEMBER_FLAG_IS_PARITY;
                    payload.parity_extra[kind as usize] = WireParityExtra {
                        parity_epoch: U64::new(parity_epoch),
                        intent_part_uuid: intent_part_uuid.map_or([0u8; 16], |u| *u.as_bytes()),
                    };
                    kind as u8
                }
            };
            if src.state == MemberState::Failed {
                flags |= MEMBER_FLAG_IS_FAILED;
            }
            dst.flags = U32::new(flags);
            dst.slot = slot;
            dst.part_uuid = *src.part_uuid.as_bytes();
            dst.meta_part_uuid = src.meta_part_uuid.map_or([0u8; 16], |u| *u.as_bytes());
            dst.usable_bytes = U64::new(src.usable_bytes);
        }

        Ok(payload)
    }

    /// 128-bit XXH3 hash over this exact 3984-byte wire payload.
    pub fn hash(&self) -> Hash128 {
        Hash128::from_u128(xxh3_128(self.as_bytes()))
    }
}

/// Deterministic 128-bit XXH3 digest over the canonical [`ConfigPayload`]
/// representation of `meta`, identical to [`ConfigPageHeader::payload_hash`].
pub fn canonical_meta_hash(meta: &ArrayMeta) -> Result<Hash128, MetaError> {
    Ok(ConfigPayload::try_from_meta(meta)?.hash())
}

impl ConfigPage {
    /// Construct a [`ConfigPage`] from a validated [`ArrayMeta`] and header fields.
    pub fn try_from_meta(
        meta: &ArrayMeta,
        seqno: u64,
        epoch: u64,
        phase: CommitPhase,
        parent_hash: Hash128,
    ) -> Result<Self, MetaError> {
        let payload = ConfigPayload::try_from_meta(meta)?;
        let payload_hash = payload.hash();
        Ok(Self::from_payload(
            meta.array_guid,
            seqno,
            epoch,
            phase,
            parent_hash,
            payload_hash,
            payload,
        ))
    }

    /// Construct a [`ConfigPage`] directly from a pre-built [`ConfigPayload`]
    /// and its pre-computed `payload_hash` (avoids recomputing payload encoding
    /// across multiple replicas in `ConfigMirror`).
    pub(crate) fn from_payload(
        array_guid: PoolGuid,
        seqno: u64,
        epoch: u64,
        phase: CommitPhase,
        parent_hash: Hash128,
        payload_hash: Hash128,
        payload: ConfigPayload,
    ) -> Self {
        Self {
            header: ConfigPageHeader {
                magic: FORMAT_MAGIC,
                format_version: U32::new(FORMAT_VERSION),
                role: PageRole::Config as u8,
                phase: phase as u8,
                reserved0: U16::ZERO,
                array_guid: *array_guid.as_bytes(),
                seqno: U64::new(seqno),
                epoch: U64::new(epoch),
                parent_hash: parent_hash.0,
                payload_hash: payload_hash.0,
                payload_len: U16::new(CONFIG_PAYLOAD_LEN as u16),
                reserved1: [0u8; 14],
            },
            payload,
        }
    }

    /// Validate, encode, and seal `meta` into a 4096-byte page ready to write.
    pub fn encode_page(
        meta: &ArrayMeta,
        seqno: u64,
        epoch: u64,
        phase: CommitPhase,
        parent_hash: Hash128,
    ) -> Result<[u8; PAGE_SIZE], MetaError> {
        let body = Self::try_from_meta(meta, seqno, epoch, phase, parent_hash)?;
        Ok(SealedPage::seal_to_bytes(&body))
    }

    /// Strictly validate every header, payload, reserved byte, unused slot,
    /// pool name, hash, and [`ArrayMeta`] invariant, decoding into
    /// [`DecodedConfigPage`].
    pub fn decode_and_verify(
        &self,
        expect_guid: Option<&PoolGuid>,
    ) -> Result<DecodedConfigPage, ConfigDecodeError> {
        let h = &self.header;
        if h.magic != FORMAT_MAGIC {
            return Err(ConfigDecodeError::BadMagic);
        }
        let ver = h.format_version.get();
        if ver != FORMAT_VERSION {
            return Err(ConfigDecodeError::UnsupportedFormatVersion(ver));
        }
        if h.role != PageRole::Config as u8 {
            return Err(ConfigDecodeError::BadRole(h.role));
        }
        let phase = CommitPhase::from_u8(h.phase).ok_or(ConfigDecodeError::BadPhase(h.phase))?;
        if h.reserved0.get() != 0 || !is_all_zero(&h.reserved1) {
            return Err(ConfigDecodeError::NonZeroReserved);
        }
        let seqno = h.seqno.get();
        if seqno == 0 {
            return Err(ConfigDecodeError::ZeroSeqno);
        }
        let epoch = h.epoch.get();
        if epoch == 0 {
            return Err(ConfigDecodeError::ZeroEpoch);
        }
        let raw_guid = Guid(h.array_guid);
        if let Some(&expected) = expect_guid
            && raw_guid != expected.as_guid()
        {
            return Err(ConfigDecodeError::UnexpectedArrayGuid {
                expected,
                found: raw_guid,
            });
        }
        let array_guid = PoolGuid::from_guid(raw_guid).map_err(ConfigDecodeError::InvalidMeta)?;
        let plen = h.payload_len.get();
        if plen as usize != CONFIG_PAYLOAD_LEN {
            return Err(ConfigDecodeError::BadPayloadLen(plen));
        }

        let computed_hash = self.payload.hash();
        let stored_hash = Hash128(h.payload_hash);
        if computed_hash != stored_hash {
            return Err(ConfigDecodeError::BadPayloadHash);
        }

        let mh = &self.payload.meta_header;
        if !is_all_zero(&mh.reserved) || !is_all_zero(&self.payload.reserved_tail) {
            return Err(ConfigDecodeError::NonZeroReserved);
        }
        let name_len = mh.array_name_len as usize;
        if name_len > MAX_ARRAY_NAME_LEN {
            return Err(ConfigDecodeError::BadArrayNameLen(mh.array_name_len));
        }
        if !is_all_zero(&mh.array_name[name_len..]) {
            return Err(ConfigDecodeError::NonZeroReserved);
        }
        let name_str = std::str::from_utf8(&mh.array_name[..name_len])
            .map_err(|_| ConfigDecodeError::BadArrayNameUtf8)?;
        let array_name = PoolName::parse(name_str).map_err(ConfigDecodeError::InvalidMeta)?;

        let config_placement = match mh.config_placement {
            PLACEMENT_ALL => ConfigPlacement::All,
            PLACEMENT_PARITY => ConfigPlacement::Parity,
            PLACEMENT_HOST => ConfigPlacement::Host,
            other => return Err(ConfigDecodeError::BadConfigPlacement(other)),
        };

        let member_count = mh.member_count.get() as usize;
        if member_count > MAX_MEMBERS {
            return Err(ConfigDecodeError::TooManyMembers(mh.member_count.get()));
        }
        let lineage_len = mh.lineage_len as usize;
        if lineage_len > MAX_LINEAGE_ENTRIES {
            return Err(ConfigDecodeError::TooManyLineageEntries(mh.lineage_len));
        }

        for unused_lin in &self.payload.lineage[lineage_len..] {
            if !is_all_zero(unused_lin.as_bytes()) {
                return Err(ConfigDecodeError::NonZeroReserved);
            }
        }
        for unused_mem in &self.payload.members[member_count..] {
            if !is_all_zero(unused_mem.as_bytes()) {
                return Err(ConfigDecodeError::NonZeroReserved);
            }
        }

        let lineage: Vec<LineageEntry> = self.payload.lineage[..lineage_len]
            .iter()
            .map(|e| LineageEntry {
                seqno: e.seqno.get(),
                blob_hash: Hash128(e.blob_hash),
            })
            .collect();
        if lineage.iter().any(|e| e.seqno >= seqno) {
            return Err(ConfigDecodeError::InvalidMeta(MetaError::InvalidLineage));
        }

        let mut used_parity_slots = [false; 3];
        let mut members = Vec::with_capacity(member_count);
        for wm in &self.payload.members[..member_count] {
            if !is_all_zero(&wm.reserved) {
                return Err(ConfigDecodeError::NonZeroReserved);
            }
            let flags = wm.flags.get();
            if flags & !ALL_MEMBER_FLAGS != 0 {
                return Err(ConfigDecodeError::UnknownMemberFlags(flags));
            }
            let part_uuid = PayloadPartUuid::from_bytes(wm.part_uuid)
                .map_err(ConfigDecodeError::InvalidMeta)?;
            let meta_part_uuid = MetaPartUuid::try_from_bytes(wm.meta_part_uuid);
            let state = if (flags & MEMBER_FLAG_IS_FAILED) != 0 {
                MemberState::Failed
            } else {
                MemberState::Ok
            };

            let role_spec = if (flags & MEMBER_FLAG_IS_PARITY) != 0 {
                let kind = ParityKind::from_u8(wm.slot)
                    .ok_or(ConfigDecodeError::InvalidMemberSlot(wm.slot))?;
                used_parity_slots[kind as usize] = true;
                let pe = &self.payload.parity_extra[kind as usize];
                let intent_part_uuid = IntentPartUuid::try_from_bytes(pe.intent_part_uuid);
                MemberRoleSpec::Parity {
                    kind,
                    parity_epoch: pe.parity_epoch.get(),
                    intent_part_uuid,
                }
            } else {
                let slot = DataSlot::new(wm.slot)
                    .map_err(|_| ConfigDecodeError::InvalidMemberSlot(wm.slot))?;
                MemberRoleSpec::Data { slot }
            };

            members.push(MemberMeta {
                part_uuid,
                role_spec,
                state,
                usable_bytes: wm.usable_bytes.get(),
                meta_part_uuid,
            });
        }

        for (slot_idx, used) in used_parity_slots.into_iter().enumerate() {
            if !used && !is_all_zero(self.payload.parity_extra[slot_idx].as_bytes()) {
                return Err(ConfigDecodeError::NonZeroReserved);
            }
        }

        let meta = ArrayMeta {
            format_version: ARRAY_META_FORMAT_VERSION,
            config_placement,
            array_guid,
            array_name,
            granule_size: mh.granule_size.get(),
            region_size: mh.region_size.get(),
            io_align: mh.io_align.get(),
            expected_host_replicas: mh.expected_host_replicas.get(),
            members,
            lineage,
        };
        meta.validate().map_err(ConfigDecodeError::InvalidMeta)?;

        Ok(DecodedConfigPage {
            seqno,
            epoch,
            phase,
            payload_hash: stored_hash,
            parent_hash: Hash128(h.parent_hash),
            meta,
        })
    }
}

/// Per-slot inspection result for offline `inspect-config` diagnostics.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SlotInspectStatus {
    /// Device is smaller than `(slot + 1) * 4096` bytes.
    OutOfRange,
    /// Page contains all zero bytes (never written).
    Blank,
    /// `SealedPage::open::<ConfigPage>` failed (bad XXH3-128 trailer or torn write).
    ChecksumMismatch,
    /// Checksum passed, but [`ConfigPage::decode_and_verify`] rejected the contents.
    Invalid { reason: String },
    /// Valid, verified config slot.
    Valid(DecodedConfigPage),
}

/// Offline inspection report over Page 0 (Slot A) and Page 1 (Slot B) of a
/// config partition or `config.img` file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConfigInspectReport {
    pub device_len_bytes: u64,
    pub slots: [SlotInspectStatus; 2],
    /// Index (`0` or `1`) of the winning slot maximizing `(phase, seqno, epoch)`.
    pub active_slot: Option<usize>,
}

/// Read and inspect Page 0 (Slot A) and Page 1 (Slot B) of `dev` without mutating it.
pub async fn inspect_config_device<D: BlockDev>(dev: &D) -> DevResult<ConfigInspectReport> {
    let device_len_bytes = dev.len_bytes();
    let mut buf = AlignedBuf::new(PAGE_SIZE);
    let mut slots = [SlotInspectStatus::OutOfRange, SlotInspectStatus::OutOfRange];

    for (slot_idx, slot_status) in slots.iter_mut().enumerate() {
        let off = (slot_idx * PAGE_SIZE) as u64;
        if device_len_bytes < off + PAGE_SIZE as u64 {
            continue;
        }
        dev.read_at(off, &mut buf).await?;
        let slice = buf.as_slice();
        *slot_status = if is_all_zero(slice) {
            SlotInspectStatus::Blank
        } else if let Some(page) = SealedPage::open::<ConfigPage>(slice) {
            match page.decode_and_verify(None) {
                Ok(decoded) => SlotInspectStatus::Valid(decoded),
                Err(err) => SlotInspectStatus::Invalid {
                    reason: err.to_string(),
                },
            }
        } else {
            SlotInspectStatus::ChecksumMismatch
        };
    }

    let mut active_slot: Option<usize> = None;
    let mut best_key: Option<(CommitPhase, u64, u64)> = None;
    for (idx, st) in slots.iter().enumerate() {
        if let SlotInspectStatus::Valid(d) = st {
            let key = (d.phase, d.seqno, d.epoch);
            if best_key.is_none_or(|b| key > b) {
                best_key = Some(key);
                active_slot = Some(idx);
            }
        }
    }

    Ok(ConfigInspectReport {
        device_len_bytes,
        slots,
        active_slot,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::meta::DEFAULT_IO_ALIGN;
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

    fn intent_part_uuid(seed: u8) -> IntentPartUuid {
        IntentPartUuid::from_bytes([seed; 16]).unwrap()
    }

    fn pool_name(s: &str) -> PoolName {
        PoolName::parse(s).unwrap()
    }

    fn sample_meta() -> ArrayMeta {
        ArrayMeta {
            format_version: ARRAY_META_FORMAT_VERSION,
            config_placement: ConfigPlacement::Parity,
            array_guid: pool_guid(0xAA),
            array_name: pool_name("tank-pool"),
            granule_size: 4096,
            region_size: 16384,
            io_align: 512,
            expected_host_replicas: 3,
            members: vec![
                MemberMeta::new_data(
                    part_uuid(0x11),
                    DataSlot::new(0).unwrap(),
                    MemberState::Ok,
                    2 << 20,
                    None,
                ),
                MemberMeta::new_data(
                    part_uuid(0x12),
                    DataSlot::new(5).unwrap(),
                    MemberState::Failed,
                    4 << 20,
                    Some(meta_part_uuid(0x92)),
                ),
                MemberMeta::new_parity(
                    part_uuid(0x21),
                    ParityKind::P,
                    MemberState::Ok,
                    4 << 20,
                    3,
                    Some(meta_part_uuid(0xA1)),
                    Some(intent_part_uuid(0xB1)),
                ),
                MemberMeta::new_parity(
                    part_uuid(0x22),
                    ParityKind::R,
                    MemberState::Ok,
                    4 << 20,
                    7,
                    Some(meta_part_uuid(0xA2)),
                    None,
                ),
            ],
            lineage: vec![
                LineageEntry {
                    seqno: 1,
                    blob_hash: Hash128([0x10; 16]),
                },
                LineageEntry {
                    seqno: 2,
                    blob_hash: Hash128([0x20; 16]),
                },
            ],
        }
    }

    #[test]
    fn wire_layout_sizes_and_offsets() {
        assert_eq!(size_of::<ConfigPageHeader>(), 96);
        assert_eq!(size_of::<ArrayMetaHeader>(), 128);
        assert_eq!(size_of::<WireParityExtra>(), 24);
        assert_eq!(size_of::<WireLineageEntry>(), 24);
        assert_eq!(size_of::<WireMemberEntry>(), 48);
        assert_eq!(size_of::<ConfigPayload>(), 3984);
        assert_eq!(size_of::<ConfigPage>(), SEALED_BODY_LEN);

        assert_eq!(offset_of!(ArrayMetaHeader, array_name), 0);
        assert_eq!(offset_of!(ArrayMetaHeader, granule_size), 64);
        assert_eq!(offset_of!(ArrayMetaHeader, region_size), 72);
        assert_eq!(offset_of!(ArrayMetaHeader, member_count), 80);
        assert_eq!(offset_of!(ArrayMetaHeader, array_name_len), 82);
        assert_eq!(offset_of!(ArrayMetaHeader, config_placement), 83);
        assert_eq!(offset_of!(ArrayMetaHeader, lineage_len), 84);
        assert_eq!(offset_of!(ArrayMetaHeader, io_align), 85);
        assert_eq!(offset_of!(ArrayMetaHeader, expected_host_replicas), 89);
        assert_eq!(offset_of!(ArrayMetaHeader, reserved), 91);

        assert_eq!(offset_of!(WireMemberEntry, flags), 0);
        assert_eq!(offset_of!(WireMemberEntry, slot), 4);
        assert_eq!(offset_of!(WireMemberEntry, reserved), 5);
        assert_eq!(offset_of!(WireMemberEntry, part_uuid), 8);
        assert_eq!(offset_of!(WireMemberEntry, meta_part_uuid), 24);
        assert_eq!(offset_of!(WireMemberEntry, usable_bytes), 40);

        assert_eq!(offset_of!(ConfigPage, header), 0);
        assert_eq!(offset_of!(ConfigPage, payload), 96);
    }

    #[test]
    fn roundtrip_and_canonical_hash_matches_payload_hash() {
        let meta = sample_meta();
        let parent_hash = Hash128([0x5A; 16]);
        let expected_hash = canonical_meta_hash(&meta).unwrap();

        for phase in [CommitPhase::Tentative, CommitPhase::Committed] {
            let page_bytes = ConfigPage::encode_page(&meta, 7, 19, phase, parent_hash).unwrap();
            let raw = SealedPage::open::<ConfigPage>(&page_bytes).expect("valid sealed page");
            assert_eq!(Hash128(raw.header.payload_hash), expected_hash);
            assert_eq!(raw.payload.meta_header.io_align.get(), 512);
            assert_eq!(raw.payload.meta_header.expected_host_replicas.get(), 3);
            assert_eq!(raw.payload.members[0].meta_part_uuid, [0u8; 16]);
            assert_eq!(raw.payload.members[1].meta_part_uuid, [0x92; 16]);

            let dec = raw.decode_and_verify(Some(&meta.array_guid)).unwrap();
            assert_eq!(dec.seqno, 7);
            assert_eq!(dec.epoch, 19);
            assert_eq!(dec.phase, phase);
            assert_eq!(dec.parent_hash, parent_hash);
            assert_eq!(dec.payload_hash, expected_hash);
            assert_eq!(dec.meta, meta);
            assert!(!dec.meta.members[0].has_config());
            assert_eq!(dec.meta.members[0].meta_part_uuid, None);
            assert_eq!(
                dec.meta.members[1].meta_part_uuid,
                Some(meta_part_uuid(0x92))
            );
            assert_eq!(dec.meta.io_align, 512);
            assert_eq!(dec.meta.expected_host_replicas, 3);
        }
    }

    #[test]
    fn single_bit_flip_anywhere_is_rejected() {
        let meta = sample_meta();
        let sealed =
            ConfigPage::encode_page(&meta, 1, 1, CommitPhase::Committed, Hash128::ZERO).unwrap();
        for pos in 0..PAGE_SIZE {
            for bit in 0..8u8 {
                let mut mutated = sealed;
                mutated[pos] ^= 1u8 << bit;
                assert!(
                    SealedPage::open::<ConfigPage>(&mutated).is_none(),
                    "bit flip at byte {pos} bit {bit} must fail SealedPage::open"
                );
            }
        }
    }

    #[test]
    fn max_64_members_and_63_byte_name_roundtrip() {
        let mut members = Vec::with_capacity(MAX_MEMBERS);
        for i in 0..61u8 {
            members.push(MemberMeta::new_data(
                part_uuid(i + 1),
                DataSlot::new(i * 3).unwrap(),
                MemberState::Ok,
                1 << 20,
                Some(meta_part_uuid(i + 100)),
            ));
        }
        for (j, kind) in ParityKind::ALL.into_iter().enumerate() {
            let j = j as u8;
            members.push(MemberMeta::new_parity(
                part_uuid(200 + j),
                kind,
                MemberState::Ok,
                1 << 20,
                j as u64 + 1,
                Some(meta_part_uuid(220 + j)),
                Some(intent_part_uuid(240 + j)),
            ));
        }
        let meta = ArrayMeta {
            format_version: ARRAY_META_FORMAT_VERSION,
            config_placement: ConfigPlacement::All,
            array_guid: pool_guid(0xFE),
            array_name: PoolName::new("n".repeat(MAX_ARRAY_NAME_LEN)).unwrap(),
            granule_size: 4096,
            region_size: 16384,
            io_align: DEFAULT_IO_ALIGN,
            expected_host_replicas: 2,
            members,
            lineage: (1..=4)
                .map(|s| LineageEntry {
                    seqno: s,
                    blob_hash: Hash128([s as u8; 16]),
                })
                .collect(),
        };
        let encoded =
            ConfigPage::encode_page(&meta, 5, 9, CommitPhase::Committed, Hash128::ZERO).unwrap();
        let page = SealedPage::open::<ConfigPage>(&encoded).unwrap();
        assert_eq!(page.payload.meta_header.array_name_len, 63);
        assert_eq!(page.payload.meta_header.array_name[63], 0);
        let decoded = page.decode_and_verify(Some(&meta.array_guid)).unwrap();
        assert_eq!(decoded.meta, meta);
    }

    #[test]
    fn strict_decode_rejects_every_malformed_or_non_zero_reserved_variant() {
        let meta = sample_meta();
        let base =
            ConfigPage::try_from_meta(&meta, 3, 4, CommitPhase::Committed, Hash128::ZERO).unwrap();
        assert!(base.decode_and_verify(Some(&meta.array_guid)).is_ok());

        let resign = |mut p: ConfigPage| -> ConfigPage {
            p.header.payload_hash = p.payload.hash().0;
            p
        };

        let mut p = base;
        p.header.magic[0] ^= 1;
        assert_eq!(p.decode_and_verify(None), Err(ConfigDecodeError::BadMagic));

        let mut p = base;
        p.header.format_version = U32::new(1);
        assert_eq!(
            p.decode_and_verify(None),
            Err(ConfigDecodeError::UnsupportedFormatVersion(1))
        );

        let mut p = base;
        p.header.role = PageRole::IntentHeader as u8;
        assert_eq!(
            p.decode_and_verify(None),
            Err(ConfigDecodeError::BadRole(PageRole::IntentHeader as u8))
        );

        let mut p = base;
        p.header.phase = 2;
        assert_eq!(
            p.decode_and_verify(None),
            Err(ConfigDecodeError::BadPhase(2))
        );

        let mut p = base;
        p.header.seqno = U64::ZERO;
        assert_eq!(p.decode_and_verify(None), Err(ConfigDecodeError::ZeroSeqno));

        let mut p = base;
        p.header.epoch = U64::ZERO;
        assert_eq!(p.decode_and_verify(None), Err(ConfigDecodeError::ZeroEpoch));

        assert!(matches!(
            base.decode_and_verify(Some(&pool_guid(0xBB))),
            Err(ConfigDecodeError::UnexpectedArrayGuid { .. })
        ));

        // Zero array_guid in header is rejected (and surfaces raw Guid::ZERO on mismatch).
        let mut p = base;
        p.header.array_guid = [0u8; 16];
        assert_eq!(
            p.decode_and_verify(None),
            Err(ConfigDecodeError::InvalidMeta(MetaError::ZeroPoolGuid))
        );
        assert_eq!(
            p.decode_and_verify(Some(&meta.array_guid)),
            Err(ConfigDecodeError::UnexpectedArrayGuid {
                expected: meta.array_guid,
                found: Guid::ZERO,
            })
        );

        let mut p = base;
        p.header.payload_len = U16::new(100);
        assert_eq!(
            p.decode_and_verify(None),
            Err(ConfigDecodeError::BadPayloadLen(100))
        );

        let mut p = base;
        p.header.payload_hash[0] ^= 1;
        assert_eq!(
            p.decode_and_verify(None),
            Err(ConfigDecodeError::BadPayloadHash)
        );

        let mut p = base;
        p.header.reserved0 = U16::new(1);
        assert_eq!(
            p.decode_and_verify(None),
            Err(ConfigDecodeError::NonZeroReserved)
        );

        let mut p = base;
        p.header.reserved1[13] = 1;
        assert_eq!(
            p.decode_and_verify(None),
            Err(ConfigDecodeError::NonZeroReserved)
        );

        // Non-zero reserved payload fields (re-signed payload_hash so decode checks them!).
        let mut p = base;
        p.payload.meta_header.reserved[0] = 1;
        assert_eq!(
            resign(p).decode_and_verify(None),
            Err(ConfigDecodeError::NonZeroReserved)
        );

        let mut p = base;
        p.payload.meta_header.reserved[36] = 1;
        assert_eq!(
            resign(p).decode_and_verify(None),
            Err(ConfigDecodeError::NonZeroReserved)
        );

        let mut p = base;
        p.payload.reserved_tail[615] = 1;
        assert_eq!(
            resign(p).decode_and_verify(None),
            Err(ConfigDecodeError::NonZeroReserved)
        );

        let mut p = base;
        let nlen = p.payload.meta_header.array_name_len as usize;
        p.payload.meta_header.array_name[nlen] = b'x';
        assert_eq!(
            resign(p).decode_and_verify(None),
            Err(ConfigDecodeError::NonZeroReserved)
        );

        // 64-byte name length exceeds MAX_ARRAY_NAME_LEN (63).
        let mut p = base;
        p.payload.meta_header.array_name.fill(b'a');
        p.payload.meta_header.array_name_len = 64;
        assert_eq!(
            resign(p).decode_and_verify(None),
            Err(ConfigDecodeError::BadArrayNameLen(64))
        );

        // Byte 63 non-zero when array_name_len == 63 -> NonZeroReserved.
        let mut p = base;
        p.payload.meta_header.array_name.fill(b'a');
        p.payload.meta_header.array_name_len = 63;
        assert_eq!(
            resign(p).decode_and_verify(None),
            Err(ConfigDecodeError::NonZeroReserved)
        );

        // Valid UTF-8 but invalid PoolName (leading dash / "..") -> InvalidMeta(BadPoolName).
        let mut p = base;
        p.payload.meta_header.array_name.fill(0);
        p.payload.meta_header.array_name[..4].copy_from_slice(b"-bad");
        p.payload.meta_header.array_name_len = 4;
        assert_eq!(
            resign(p).decode_and_verify(None),
            Err(ConfigDecodeError::InvalidMeta(MetaError::BadPoolName))
        );

        // Invalid UTF-8 in array_name
        let mut p = base;
        p.payload.meta_header.array_name[0] = 0xFF;
        assert_eq!(
            resign(p).decode_and_verify(None),
            Err(ConfigDecodeError::BadArrayNameUtf8)
        );

        // Invalid io_align on wire
        let mut p = base;
        p.payload.meta_header.io_align = U32::new(0);
        assert_eq!(
            resign(p).decode_and_verify(None),
            Err(ConfigDecodeError::InvalidMeta(MetaError::BadIoAlign(0)))
        );

        // Non-zero unused lineage entry
        let mut p = base;
        p.payload.lineage[3].seqno = U64::new(99);
        assert_eq!(
            resign(p).decode_and_verify(None),
            Err(ConfigDecodeError::NonZeroReserved)
        );

        // Non-zero unused member entry
        let mut p = base;
        p.payload.members[10].slot = 1;
        assert_eq!(
            resign(p).decode_and_verify(None),
            Err(ConfigDecodeError::NonZeroReserved)
        );

        // Non-zero unused parity_extra entry (slot 1 is unused in sample_meta)
        let mut p = base;
        p.payload.parity_extra[1].parity_epoch = U64::new(5);
        assert_eq!(
            resign(p).decode_and_verify(None),
            Err(ConfigDecodeError::NonZeroReserved)
        );

        // Non-zero member reserved bytes and unknown flags (including dropped HAS_CONFIG bit 1<<2).
        let mut p = base;
        p.payload.members[0].reserved[0] = 1;
        assert_eq!(
            resign(p).decode_and_verify(None),
            Err(ConfigDecodeError::NonZeroReserved)
        );

        let mut p = base;
        p.payload.members[0].flags = U32::new(1 << 2);
        assert_eq!(
            resign(p).decode_and_verify(None),
            Err(ConfigDecodeError::UnknownMemberFlags(1 << 2))
        );

        let mut p = base;
        p.payload.members[0].flags = U32::new(1 << 10);
        assert_eq!(
            resign(p).decode_and_verify(None),
            Err(ConfigDecodeError::UnknownMemberFlags(1 << 10))
        );

        // Invalid data slot 255 and invalid parity slot 3.
        let mut p = base;
        p.payload.members[0].slot = 255;
        assert_eq!(
            resign(p).decode_and_verify(None),
            Err(ConfigDecodeError::InvalidMemberSlot(255))
        );

        let mut p = base;
        p.payload.members[2].slot = 3;
        assert_eq!(
            resign(p).decode_and_verify(None),
            Err(ConfigDecodeError::InvalidMemberSlot(3))
        );

        // Zero member part_uuid -> InvalidMeta(ZeroPartUuid).
        let mut p = base;
        p.payload.members[0].part_uuid = [0u8; 16];
        assert_eq!(
            resign(p).decode_and_verify(None),
            Err(ConfigDecodeError::InvalidMeta(MetaError::ZeroPartUuid))
        );

        // Duplicate UUID across array_guid and member.meta_part_uuid -> InvalidMeta(DuplicateGuid).
        let mut p = base;
        p.payload.members[0].meta_part_uuid = p.header.array_guid;
        assert_eq!(
            resign(p).decode_and_verify(None),
            Err(ConfigDecodeError::InvalidMeta(MetaError::DuplicateGuid(
                meta.array_guid.as_guid()
            )))
        );

        let mut p = base;
        p.payload.meta_header.config_placement = 9;
        assert_eq!(
            resign(p).decode_and_verify(None),
            Err(ConfigDecodeError::BadConfigPlacement(9))
        );

        // Lineage entry with seqno >= header.seqno is rejected (F-8c).
        let mut p = base;
        p.payload.lineage[1].seqno = base.header.seqno;
        assert_eq!(
            resign(p).decode_and_verify(None),
            Err(ConfigDecodeError::InvalidMeta(MetaError::InvalidLineage))
        );

        // Non-increasing lineage ring ordering (lineage[0].seqno >= lineage[1].seqno).
        let mut p = base;
        p.payload.lineage[0].seqno = p.payload.lineage[1].seqno;
        assert_eq!(
            resign(p).decode_and_verify(None),
            Err(ConfigDecodeError::InvalidMeta(MetaError::InvalidLineage))
        );

        // Non-power-of-two io_align on wire (300) is rejected.
        let mut p = base;
        p.payload.meta_header.io_align = U32::new(300);
        assert_eq!(
            resign(p).decode_and_verify(None),
            Err(ConfigDecodeError::InvalidMeta(MetaError::BadIoAlign(300)))
        );

        // expected_host_replicas exceeding MAX_HOST_CONFIG_REPLICAS (64) is rejected.
        let mut p = base;
        p.payload.meta_header.expected_host_replicas = U16::new(65);
        assert_eq!(
            resign(p).decode_and_verify(None),
            Err(ConfigDecodeError::InvalidMeta(
                MetaError::TooManyHostReplicas(65)
            ))
        );

        // Non-zero byte in header reserved1[0] is rejected.
        let mut p = base;
        p.header.reserved1[0] = 0x42;
        assert_eq!(
            p.decode_and_verify(None),
            Err(ConfigDecodeError::NonZeroReserved)
        );
    }

    #[test]
    fn inspect_config_device_reports_blank_corrupt_invalid_and_valid_slots() {
        let meta = sample_meta();

        // Sub-8KiB device (1 page) -> slot 1 is OutOfRange, slot 0 is Blank.
        let small = MemDev::with_pages(1);
        let rep = block_on(inspect_config_device(&small)).unwrap();
        assert_eq!(rep.device_len_bytes, PAGE_SIZE as u64);
        assert_eq!(
            rep.slots,
            [SlotInspectStatus::Blank, SlotInspectStatus::OutOfRange]
        );
        assert_eq!(rep.active_slot, None);

        // 8 KiB device: slot 0 = Valid(Committed seqno=3, epoch=3), slot 1 = Valid(Tentative seqno=4, epoch=4)
        let dev = MemDev::with_pages(2);
        let p0 =
            ConfigPage::encode_page(&meta, 3, 3, CommitPhase::Committed, Hash128::ZERO).unwrap();
        let p1 =
            ConfigPage::encode_page(&meta, 4, 4, CommitPhase::Tentative, Hash128::ZERO).unwrap();
        dev.data.borrow_mut()[..PAGE_SIZE].copy_from_slice(&p0);
        dev.data.borrow_mut()[PAGE_SIZE..].copy_from_slice(&p1);

        let rep = block_on(inspect_config_device(&dev)).unwrap();
        assert!(matches!(rep.slots[0], SlotInspectStatus::Valid(_)));
        assert!(matches!(rep.slots[1], SlotInspectStatus::Valid(_)));
        assert_eq!(rep.active_slot, Some(0)); // Committed beats Tentative

        // Corrupt slot 0 checksum -> active_slot falls back to slot 1.
        dev.data.borrow_mut()[10] ^= 0xFF;
        let rep = block_on(inspect_config_device(&dev)).unwrap();
        assert_eq!(rep.slots[0], SlotInspectStatus::ChecksumMismatch);
        assert!(matches!(rep.slots[1], SlotInspectStatus::Valid(_)));
        assert_eq!(rep.active_slot, Some(1));

        // Put a valid-checksum page with bad magic in slot 0 -> Invalid { .. }.
        let mut bad_page =
            ConfigPage::try_from_meta(&meta, 5, 5, CommitPhase::Committed, Hash128::ZERO).unwrap();
        bad_page.header.magic[0] = b'X';
        let bad_bytes = SealedPage::seal_to_bytes(&bad_page);
        dev.data.borrow_mut()[..PAGE_SIZE].copy_from_slice(&bad_bytes);
        let rep = block_on(inspect_config_device(&dev)).unwrap();
        assert!(matches!(rep.slots[0], SlotInspectStatus::Invalid { .. }));
        assert_eq!(rep.active_slot, Some(1));
    }

    #[test]
    fn same_content_distinguishes_array_guid_even_with_identical_payload() {
        let meta_a = sample_meta();
        let mut meta_b = meta_a.clone();
        meta_b.array_guid = pool_guid(0xBB);

        let page_a =
            ConfigPage::try_from_meta(&meta_a, 3, 1, CommitPhase::Committed, Hash128::ZERO)
                .unwrap()
                .decode_and_verify(None)
                .unwrap();
        let page_a2 =
            ConfigPage::try_from_meta(&meta_a, 3, 2, CommitPhase::Committed, Hash128::ZERO)
                .unwrap()
                .decode_and_verify(None)
                .unwrap();
        let page_b =
            ConfigPage::try_from_meta(&meta_b, 3, 1, CommitPhase::Committed, Hash128::ZERO)
                .unwrap()
                .decode_and_verify(None)
                .unwrap();

        assert_eq!(page_a.payload_hash, page_b.payload_hash);
        assert!(page_a.same_content(&page_a2));
        assert!(!page_a.same_content(&page_b));

        let mut meta_c = meta_a.clone();
        meta_c.array_name = pool_name("other-pool");
        let page_c =
            ConfigPage::try_from_meta(&meta_c, 3, 1, CommitPhase::Committed, Hash128::ZERO)
                .unwrap()
                .decode_and_verify(None)
                .unwrap();
        assert!(!page_a.same_content(&page_c));
    }
}
