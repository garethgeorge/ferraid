//! V2 CBOR wire codec for mirrored pool config slots ([`DecodedConfigPage`]),
//! canonical metadata hashing ([`canonical_meta_hash`]), and offline config
//! inspection ([`inspect_config_device`]).
//!
//! Every config replica — whether a GPT metadata partition (`>= 128 KiB`,
//! typically `1 MiB`) or a host `config.img` (`128 KiB`) — stores two 64 KiB
//! A/B slots managed by [`AbSlot`]:
//!
//! ```text
//! Offset 0x00000 (  0 KiB): Slot A — SealedFrame<Config> (4 KiB..=64 KiB)
//! Offset 0x10000 ( 64 KiB): Slot B — SealedFrame<Config> (4 KiB..=64 KiB)
//! ```
//!
//! Small pools occupy a single 4 KiB page per slot (0 extra reads on open);
//! maximum-size `GF(2^8)` pools (255 data + 3 parity = 258 members) grow
//! transparently across multiple 4 KiB pages within the 64 KiB slot stride.

use core::fmt;

use serde::{Deserialize, Serialize};
use xxhash_rust::xxh3::xxh3_128;

use crate::blockdev::{AlignedBuf, BlockDev, DevResult};
use crate::format::ab_slot::{AbSlot, SlotRead};
use crate::format::cbor::{
    CborError, CborSchema, bytes16, encode_into, encode_to_vec, opt_bytes16,
};
use crate::format::sealed::{EpochPayload, FrameError, PageRole, SealedFrame};
use crate::meta::{
    ARRAY_META_FORMAT_VERSION, ArrayMeta, ConfigPlacement, Guid, Hash128, IntentPartUuid,
    MAX_MEMBERS, MemberMeta, MemberRoleSpec, MemberState, MetaError, MetaPartUuid, PayloadPartUuid,
    PoolGuid, PoolName,
};
use crate::parity::{DataSlot, ParityKind};

/// Byte stride between Slot A (offset `0`) and Slot B (`64 KiB`) on every
/// config replica.
pub const CONFIG_SLOT_STRIDE: u64 = 64 * 1024;

/// Maximum byte size of one encoded config slot (including the 32-byte
/// [`crate::format::sealed::SealedHeader`]).
pub const CONFIG_MAX_SLOT_BYTES: usize = CONFIG_SLOT_STRIDE as usize;

/// Minimum backing device size required for an A/B config slot pair (`128 KiB`).
pub const CONFIG_MIN_BYTES: u64 = 2 * CONFIG_SLOT_STRIDE;

// ---- Frozen v2 private wire DTOs (no `#[serde(flatten)]`) ------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
enum ConfigPlacementWire {
    OnDisk,
    Host,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
enum DataMemberStateWire {
    Ok,
    Failed,
    Clearing,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
enum ParityMemberStateWire {
    Ok,
    Failed,
    Syncing,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
enum ParityKindWire {
    P,
    Q,
    R,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "role", rename_all = "snake_case", deny_unknown_fields)]
enum MemberWire {
    Data {
        #[serde(with = "bytes16")]
        part_uuid: [u8; 16],
        slot: u8,
        state: DataMemberStateWire,
        usable_bytes: u64,
        #[serde(default, skip_serializing_if = "Option::is_none", with = "opt_bytes16")]
        meta_part_uuid: Option<[u8; 16]>,
    },
    Parity {
        #[serde(with = "bytes16")]
        part_uuid: [u8; 16],
        kind: ParityKindWire,
        state: ParityMemberStateWire,
        usable_bytes: u64,
        parity_epoch: u64,
        #[serde(default, skip_serializing_if = "Option::is_none", with = "opt_bytes16")]
        meta_part_uuid: Option<[u8; 16]>,
        #[serde(default, skip_serializing_if = "Option::is_none", with = "opt_bytes16")]
        intent_part_uuid: Option<[u8; 16]>,
    },
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct ArrayMetaWire {
    #[serde(with = "bytes16")]
    array_guid: [u8; 16],
    array_name: String,
    region_size: u64,
    io_align: u32,
    config_placement: ConfigPlacementWire,
    members: Vec<MemberWire>,
}

#[doc(hidden)]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ConfigSlotWire {
    epoch: u64,
    seqno: u64,
    #[serde(with = "bytes16")]
    parent_hash: [u8; 16],
    meta: ArrayMetaWire,
}

/// Borrowed mirror of [`ConfigSlotWire`] with identical field names and order
/// so multi-replica commits encode directly without cloning `ArrayMetaWire`.
#[derive(Serialize)]
struct ConfigSlotWireRef<'a> {
    epoch: u64,
    seqno: u64,
    #[serde(with = "bytes16")]
    parent_hash: [u8; 16],
    meta: &'a ArrayMetaWire,
}

impl ArrayMetaWire {
    /// Convert an already-validated [`ArrayMeta`] into its canonical wire DTO.
    fn from_validated_meta(meta: &ArrayMeta) -> Self {
        let config_placement = match meta.config_placement {
            ConfigPlacement::OnDisk => ConfigPlacementWire::OnDisk,
            ConfigPlacement::Host => ConfigPlacementWire::Host,
        };
        let mut members = Vec::with_capacity(meta.members.len());
        for m in &meta.members {
            let meta_part_uuid = m.meta_part_uuid.map(|u| *u.as_bytes());
            match m.role_spec {
                MemberRoleSpec::Data { slot } => {
                    let state = match m.state {
                        MemberState::Ok => DataMemberStateWire::Ok,
                        MemberState::Failed => DataMemberStateWire::Failed,
                        MemberState::Clearing => DataMemberStateWire::Clearing,
                        MemberState::Syncing => {
                            unreachable!("ArrayMeta::validate forbids Syncing on data members")
                        }
                    };
                    members.push(MemberWire::Data {
                        part_uuid: *m.part_uuid.as_bytes(),
                        slot: slot.get(),
                        state,
                        usable_bytes: m.usable_bytes,
                        meta_part_uuid,
                    });
                }
                MemberRoleSpec::Parity {
                    kind,
                    parity_epoch,
                    intent_part_uuid,
                } => {
                    let kind = match kind {
                        ParityKind::P => ParityKindWire::P,
                        ParityKind::Q => ParityKindWire::Q,
                        ParityKind::R => ParityKindWire::R,
                    };
                    let state = match m.state {
                        MemberState::Ok => ParityMemberStateWire::Ok,
                        MemberState::Failed => ParityMemberStateWire::Failed,
                        MemberState::Syncing => ParityMemberStateWire::Syncing,
                        MemberState::Clearing => {
                            unreachable!("ArrayMeta::validate forbids Clearing on parity members")
                        }
                    };
                    members.push(MemberWire::Parity {
                        part_uuid: *m.part_uuid.as_bytes(),
                        kind,
                        state,
                        usable_bytes: m.usable_bytes,
                        parity_epoch,
                        meta_part_uuid,
                        intent_part_uuid: intent_part_uuid.map(|u| *u.as_bytes()),
                    });
                }
            }
        }
        Self {
            array_guid: *meta.array_guid.as_bytes(),
            array_name: meta.array_name.as_str().to_owned(),
            region_size: meta.region_size,
            io_align: meta.io_align,
            config_placement,
            members,
        }
    }

    /// Deterministic XXH3-128 digest over the canonical CBOR encoding of this
    /// `ArrayMetaWire`.
    fn canonical_hash(&self) -> Hash128 {
        let cbor = encode_to_vec(self).expect("in-memory ArrayMetaWire CBOR encode");
        Hash128::from_u128(xxh3_128(&cbor))
    }

    fn into_validated_meta(
        self,
        expect_guid: Option<PoolGuid>,
    ) -> Result<ArrayMeta, ConfigDecodeError> {
        let raw_guid = Guid(self.array_guid);
        if let Some(expected) = expect_guid
            && raw_guid != expected.as_guid()
        {
            return Err(ConfigDecodeError::UnexpectedArrayGuid {
                expected,
                found: raw_guid,
            });
        }
        let array_guid = PoolGuid::from_guid(raw_guid).map_err(ConfigDecodeError::InvalidMeta)?;
        let array_name = PoolName::new(self.array_name).map_err(ConfigDecodeError::InvalidMeta)?;
        let config_placement = match self.config_placement {
            ConfigPlacementWire::OnDisk => ConfigPlacement::OnDisk,
            ConfigPlacementWire::Host => ConfigPlacement::Host,
        };
        if self.members.len() > MAX_MEMBERS {
            return Err(ConfigDecodeError::InvalidMeta(MetaError::TooManyMembers(
                self.members.len(),
            )));
        }

        let mut members = Vec::with_capacity(self.members.len());
        for wm in self.members {
            match wm {
                MemberWire::Data {
                    part_uuid,
                    slot,
                    state,
                    usable_bytes,
                    meta_part_uuid,
                } => {
                    let part_uuid = PayloadPartUuid::from_bytes(part_uuid)
                        .map_err(ConfigDecodeError::InvalidMeta)?;
                    let slot = DataSlot::new(slot)
                        .map_err(|_| ConfigDecodeError::InvalidMemberSlot(slot))?;
                    let state = match state {
                        DataMemberStateWire::Ok => MemberState::Ok,
                        DataMemberStateWire::Failed => MemberState::Failed,
                        DataMemberStateWire::Clearing => MemberState::Clearing,
                    };
                    let meta_part_uuid = match meta_part_uuid {
                        Some(raw) => Some(
                            MetaPartUuid::from_bytes(raw)
                                .map_err(ConfigDecodeError::InvalidMeta)?,
                        ),
                        None => None,
                    };
                    members.push(MemberMeta::new_data(
                        part_uuid,
                        slot,
                        state,
                        usable_bytes,
                        meta_part_uuid,
                    ));
                }
                MemberWire::Parity {
                    part_uuid,
                    kind,
                    state,
                    usable_bytes,
                    parity_epoch,
                    meta_part_uuid,
                    intent_part_uuid,
                } => {
                    let part_uuid = PayloadPartUuid::from_bytes(part_uuid)
                        .map_err(ConfigDecodeError::InvalidMeta)?;
                    let kind = match kind {
                        ParityKindWire::P => ParityKind::P,
                        ParityKindWire::Q => ParityKind::Q,
                        ParityKindWire::R => ParityKind::R,
                    };
                    let state = match state {
                        ParityMemberStateWire::Ok => MemberState::Ok,
                        ParityMemberStateWire::Failed => MemberState::Failed,
                        ParityMemberStateWire::Syncing => MemberState::Syncing,
                    };
                    let meta_part_uuid = match meta_part_uuid {
                        Some(raw) => Some(
                            MetaPartUuid::from_bytes(raw)
                                .map_err(ConfigDecodeError::InvalidMeta)?,
                        ),
                        None => None,
                    };
                    let intent_part_uuid = match intent_part_uuid {
                        Some(raw) => Some(
                            IntentPartUuid::from_bytes(raw)
                                .map_err(ConfigDecodeError::InvalidMeta)?,
                        ),
                        None => None,
                    };
                    members.push(MemberMeta::new_parity(
                        part_uuid,
                        kind,
                        state,
                        usable_bytes,
                        parity_epoch,
                        meta_part_uuid,
                        intent_part_uuid,
                    ));
                }
            }
        }

        let meta = ArrayMeta {
            format_version: ARRAY_META_FORMAT_VERSION,
            config_placement,
            array_guid,
            array_name,
            region_size: self.region_size,
            io_align: self.io_align,
            members,
        };
        meta.validate().map_err(ConfigDecodeError::InvalidMeta)?;
        Ok(meta)
    }
}

/// Deterministic 128-bit XXH3 digest over the canonical CBOR wire encoding of
/// `meta`, completely independent of per-replica slot `epoch`, `seqno`, and
/// `parent_hash`.
pub fn canonical_meta_hash(meta: &ArrayMeta) -> Result<Hash128, MetaError> {
    meta.validate()?;
    Ok(ArrayMetaWire::from_validated_meta(meta).canonical_hash())
}

/// Pre-validated, pre-converted config payload reused across all replicas in a
/// single `ConfigMirror` commit pass.
pub(crate) struct EncodedConfigMeta {
    meta_wire: ArrayMetaWire,
    payload_hash: Hash128,
}

impl EncodedConfigMeta {
    pub(crate) fn try_from_meta(meta: &ArrayMeta) -> Result<Self, MetaError> {
        meta.validate()?;
        let meta_wire = ArrayMetaWire::from_validated_meta(meta);
        let payload_hash = meta_wire.canonical_hash();
        Ok(Self {
            meta_wire,
            payload_hash,
        })
    }

    pub(crate) fn payload_hash(&self) -> Hash128 {
        self.payload_hash
    }

    /// Encode this validated `ArrayMeta` with `(seqno, epoch, parent_hash)`
    /// into a freshly allocated 4 KiB-aligned [`AlignedBuf`] of exact written
    /// length `align_up(32 + cbor_len, 4096)`.
    pub(crate) fn encode_slot_to_aligned(
        &self,
        seqno: u64,
        epoch: u64,
        parent_hash: Hash128,
    ) -> Result<AlignedBuf, FrameError<ConfigDecodeError>> {
        let mut buf = AlignedBuf::new(CONFIG_MAX_SLOT_BYTES);
        let wire_ref = ConfigSlotWireRef {
            epoch,
            seqno,
            parent_hash: parent_hash.0,
            meta: &self.meta_wire,
        };
        let aligned_len = SealedFrame::encode_into_aligned_with(
            PageRole::Config,
            CONFIG_MAX_SLOT_BYTES,
            buf.as_mut_slice(),
            |dst| encode_into(&wire_ref, dst).map_err(ConfigDecodeError::Cbor),
        )?;
        buf.set_len(aligned_len);
        Ok(buf)
    }
}

/// Specific reason a v2 `Config` slot payload failed decoding or validation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ConfigDecodeError {
    /// CBOR syntax, type, unknown field, or trailing-byte error.
    Cbor(CborError),
    /// Config `seqno` must be strictly positive (`>= 1`).
    ZeroSeqno,
    /// Config slot `epoch` must be strictly positive (`>= 1`).
    ZeroEpoch,
    /// Decoded `array_guid` did not match the caller's expected [`PoolGuid`].
    UnexpectedArrayGuid { expected: PoolGuid, found: Guid },
    /// Member `slot` exceeded the valid `GF(2^8)` range (`0..=254`).
    InvalidMemberSlot(u8),
    /// Decoded [`ArrayMeta`] violated a domain validation invariant.
    InvalidMeta(MetaError),
}

impl fmt::Display for ConfigDecodeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ConfigDecodeError::Cbor(e) => write!(f, "{e}"),
            ConfigDecodeError::ZeroSeqno => f.write_str("config seqno must be non-zero"),
            ConfigDecodeError::ZeroEpoch => f.write_str("config epoch must be non-zero"),
            ConfigDecodeError::UnexpectedArrayGuid { expected, found } => {
                write!(f, "array_guid mismatch (expected {expected}, got {found})")
            }
            ConfigDecodeError::InvalidMemberSlot(s) => {
                write!(f, "invalid member slot {s} in config")
            }
            ConfigDecodeError::InvalidMeta(e) => write!(f, "invalid ArrayMeta: {e}"),
        }
    }
}

impl std::error::Error for ConfigDecodeError {}

impl From<CborError> for ConfigDecodeError {
    fn from(e: CborError) -> Self {
        Self::Cbor(e)
    }
}

/// Decoded, strictly verified contents of one v2 `Config` slot.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct DecodedConfigPage {
    pub seqno: u64,
    pub epoch: u64,
    pub payload_hash: Hash128,
    pub parent_hash: Hash128,
    pub meta: ArrayMeta,
}

impl DecodedConfigPage {
    /// Validate `meta` and construct a [`DecodedConfigPage`] with canonical
    /// `payload_hash`.
    pub fn try_new(
        meta: ArrayMeta,
        seqno: u64,
        epoch: u64,
        parent_hash: Hash128,
    ) -> Result<Self, ConfigDecodeError> {
        if seqno == 0 {
            return Err(ConfigDecodeError::ZeroSeqno);
        }
        if epoch == 0 {
            return Err(ConfigDecodeError::ZeroEpoch);
        }
        let payload_hash = canonical_meta_hash(&meta).map_err(ConfigDecodeError::InvalidMeta)?;
        Ok(Self {
            seqno,
            epoch,
            payload_hash,
            parent_hash,
            meta,
        })
    }

    /// Validate, encode, and seal `(meta, seqno, epoch, parent_hash)` into a
    /// 4 KiB-aligned [`AlignedBuf`] ready to write to a config slot.
    pub fn encode_slot(
        meta: &ArrayMeta,
        seqno: u64,
        epoch: u64,
        parent_hash: Hash128,
    ) -> Result<AlignedBuf, FrameError<ConfigDecodeError>> {
        let page =
            Self::try_new(meta.clone(), seqno, epoch, parent_hash).map_err(FrameError::Payload)?;
        SealedFrame::encode_to_aligned(&page)
    }

    /// Authenticate and decode a 4 KiB-aligned v2 `Config` slot buffer.
    pub fn decode_slot(
        buf: &[u8],
        expect_guid: Option<PoolGuid>,
    ) -> Result<Self, FrameError<ConfigDecodeError>> {
        SealedFrame::decode_aligned::<Self>(buf, expect_guid)
    }

    /// True iff `self` and `other` carry the same [`ArrayMeta`] content
    /// (`array_guid` plus the canonical 128-bit `payload_hash`).
    pub(crate) fn same_content(&self, other: &Self) -> bool {
        (self.meta.array_guid, self.payload_hash) == (other.meta.array_guid, other.payload_hash)
    }
}

impl CborSchema for DecodedConfigPage {
    type Wire = ConfigSlotWire;
    type Context = Option<PoolGuid>;
    type Error = ConfigDecodeError;
    const ROLE: PageRole = PageRole::Config;
    const MAX_SLOT_BYTES: usize = CONFIG_MAX_SLOT_BYTES;

    fn from_wire(wire: ConfigSlotWire, expect_guid: Option<PoolGuid>) -> Result<Self, Self::Error> {
        if wire.seqno == 0 {
            return Err(ConfigDecodeError::ZeroSeqno);
        }
        if wire.epoch == 0 {
            return Err(ConfigDecodeError::ZeroEpoch);
        }
        let meta = wire.meta.into_validated_meta(expect_guid)?;
        let payload_hash = ArrayMetaWire::from_validated_meta(&meta).canonical_hash();
        Ok(Self {
            seqno: wire.seqno,
            epoch: wire.epoch,
            payload_hash,
            parent_hash: Hash128(wire.parent_hash),
            meta,
        })
    }

    fn to_wire(&self) -> Result<ConfigSlotWire, Self::Error> {
        if self.seqno == 0 {
            return Err(ConfigDecodeError::ZeroSeqno);
        }
        if self.epoch == 0 {
            return Err(ConfigDecodeError::ZeroEpoch);
        }
        self.meta
            .validate()
            .map_err(ConfigDecodeError::InvalidMeta)?;
        Ok(ConfigSlotWire {
            epoch: self.epoch,
            seqno: self.seqno,
            parent_hash: self.parent_hash.0,
            meta: ArrayMetaWire::from_validated_meta(&self.meta),
        })
    }
}

impl EpochPayload for DecodedConfigPage {
    fn epoch(&self) -> u64 {
        self.epoch
    }
}

/// Per-slot inspection result for offline `inspect-config` diagnostics.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SlotInspectStatus {
    /// Device is smaller than `slot_off + 4096` bytes.
    OutOfRange,
    /// Page 0 of the slot contains all zero bytes (never written).
    Blank,
    /// `SealedFrame` XXH3-128 checksum failed (corrupt or torn write).
    ChecksumMismatch,
    /// Framing, header, zero-padding, CBOR, or domain validation failed.
    Invalid { reason: String },
    /// Valid, verified config slot.
    Valid(DecodedConfigPage),
}

/// Offline inspection report over Slot A (`0`) and Slot B (`64 KiB`) of a
/// config partition or `config.img` file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConfigInspectReport {
    pub device_len_bytes: u64,
    pub slots: [SlotInspectStatus; 2],
    /// Index (`0` or `1`) of the winning slot maximizing `(seqno, epoch)`.
    pub active_slot: Option<usize>,
}

/// Read and inspect Slot A (`0`) and Slot B (`64 KiB`) of `dev` without
/// mutating it.
pub async fn inspect_config_device<D: BlockDev>(dev: &D) -> DevResult<ConfigInspectReport> {
    let device_len_bytes = dev.len_bytes();
    let raw_slots =
        AbSlot::read_slots::<DecodedConfigPage, D>(dev, 0, CONFIG_SLOT_STRIDE, None).await?;

    let slots = raw_slots.map(|status| match status {
        SlotRead::OutOfRange => SlotInspectStatus::OutOfRange,
        SlotRead::Blank => SlotInspectStatus::Blank,
        SlotRead::Corrupt(FrameError::ChecksumMismatch) => SlotInspectStatus::ChecksumMismatch,
        SlotRead::Corrupt(err) => SlotInspectStatus::Invalid {
            reason: err.to_string(),
        },
        SlotRead::Valid(decoded) => SlotInspectStatus::Valid(decoded),
    });

    let mut active_slot: Option<usize> = None;
    let mut best_key: Option<(u64, u64)> = None;
    for (idx, st) in slots.iter().enumerate() {
        if let SlotInspectStatus::Valid(d) = st {
            let key = (d.seqno, d.epoch);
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
    use crate::format::sealed::{PAGE_SIZE, SEALED_HEADER_LEN, seal_raw_aligned};
    use crate::meta::{DEFAULT_IO_ALIGN, MAX_ARRAY_NAME_LEN};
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

    fn unique_payload(tag: u8, idx: u16) -> PayloadPartUuid {
        let mut b = [0u8; 16];
        b[0] = tag;
        b[1..3].copy_from_slice(&idx.to_le_bytes());
        PayloadPartUuid::from_bytes(b).unwrap()
    }

    fn unique_meta(tag: u8, idx: u16) -> MetaPartUuid {
        let mut b = [0u8; 16];
        b[0] = tag;
        b[1..3].copy_from_slice(&idx.to_le_bytes());
        MetaPartUuid::from_bytes(b).unwrap()
    }

    fn unique_intent(tag: u8, idx: u16) -> IntentPartUuid {
        let mut b = [0u8; 16];
        b[0] = tag;
        b[1..3].copy_from_slice(&idx.to_le_bytes());
        IntentPartUuid::from_bytes(b).unwrap()
    }

    fn sample_meta() -> ArrayMeta {
        ArrayMeta {
            format_version: ARRAY_META_FORMAT_VERSION,
            config_placement: ConfigPlacement::OnDisk,
            array_guid: pool_guid(0xAA),
            array_name: pool_name("tank-pool"),
            region_size: 16384,
            io_align: 512,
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
                    MemberState::Syncing,
                    4 << 20,
                    7,
                    Some(meta_part_uuid(0xA2)),
                    None,
                ),
            ],
        }
    }

    #[test]
    fn roundtrip_and_canonical_hash_independent_of_epoch() {
        let meta = sample_meta();
        let parent_hash = Hash128([0x5A; 16]);
        let expected_hash = canonical_meta_hash(&meta).unwrap();

        let slot1 = DecodedConfigPage::encode_slot(&meta, 7, 19, parent_hash).unwrap();
        let slot2 = DecodedConfigPage::encode_slot(&meta, 7, 999, parent_hash).unwrap();
        assert_eq!(slot1.len(), PAGE_SIZE);
        assert_eq!(slot2.len(), PAGE_SIZE);
        assert_ne!(slot1.as_slice(), slot2.as_slice());

        let dec1 = DecodedConfigPage::decode_slot(slot1.as_slice(), Some(meta.array_guid)).unwrap();
        let dec2 = DecodedConfigPage::decode_slot(slot2.as_slice(), Some(meta.array_guid)).unwrap();
        assert_eq!(dec1.seqno, 7);
        assert_eq!(dec1.epoch, 19);
        assert_eq!(dec2.epoch, 999);
        assert_eq!(dec1.parent_hash, parent_hash);
        assert_eq!(dec1.payload_hash, expected_hash);
        assert_eq!(dec2.payload_hash, expected_hash);
        assert!(dec1.same_content(&dec2));
        assert_eq!(dec1.meta, meta);

        // EncodedConfigMeta produces byte-for-byte identical output to DecodedConfigPage::encode_slot.
        let pre = EncodedConfigMeta::try_from_meta(&meta).unwrap();
        assert_eq!(pre.payload_hash(), expected_hash);
        let pre_buf = pre.encode_slot_to_aligned(7, 19, parent_hash).unwrap();
        assert_eq!(pre_buf.as_slice(), slot1.as_slice());

        // Host placement + Clearing data member round-trip.
        let mut host_meta = meta;
        host_meta.config_placement = ConfigPlacement::Host;
        host_meta.members[1].state = MemberState::Clearing;
        let host_buf = DecodedConfigPage::encode_slot(&host_meta, 8, 20, expected_hash).unwrap();
        let host_dec =
            DecodedConfigPage::decode_slot(host_buf.as_slice(), Some(host_meta.array_guid))
                .unwrap();
        assert_eq!(host_dec.meta, host_meta);
    }

    #[test]
    fn member_counts_64_and_max_258_multi_page_roundtrip() {
        for (n_data, label) in [(61usize, "64-member"), (255usize, "258-member")] {
            let mut members = Vec::with_capacity(n_data + 3);
            for i in 0..n_data {
                members.push(MemberMeta::new_data(
                    unique_payload(0x10, i as u16 + 1),
                    DataSlot::new(i as u8).unwrap(),
                    if i == n_data - 1 {
                        MemberState::Clearing
                    } else {
                        MemberState::Ok
                    },
                    u64::MAX - 4095,
                    Some(unique_meta(0x20, i as u16 + 1)),
                ));
            }
            for (j, kind) in ParityKind::ALL.into_iter().enumerate() {
                members.push(MemberMeta::new_parity(
                    unique_payload(0x30, j as u16 + 1),
                    kind,
                    MemberState::Syncing,
                    u64::MAX - 4095,
                    u64::MAX - j as u64,
                    Some(unique_meta(0x40, j as u16 + 1)),
                    Some(unique_intent(0x50, j as u16 + 1)),
                ));
            }
            let meta = ArrayMeta {
                format_version: ARRAY_META_FORMAT_VERSION,
                config_placement: ConfigPlacement::OnDisk,
                array_guid: pool_guid(0xFE),
                array_name: PoolName::new("n".repeat(MAX_ARRAY_NAME_LEN)).unwrap(),
                region_size: 1u64 << 30,
                io_align: DEFAULT_IO_ALIGN,
                members,
            };
            let encoded = DecodedConfigPage::encode_slot(
                &meta,
                u64::MAX - 1,
                u64::MAX - 2,
                Hash128([0xCC; 16]),
            )
            .unwrap();
            let payload_len =
                SealedFrame::inspect_header::<DecodedConfigPage>(encoded.as_slice()).unwrap();
            assert!(
                encoded.len() > PAGE_SIZE,
                "{label} config must span multiple 4 KiB pages (got {} bytes, payload {payload_len})",
                encoded.len()
            );
            assert!(
                encoded.len() <= CONFIG_MAX_SLOT_BYTES,
                "{label} config ({}) must fit inside 64 KiB slot",
                encoded.len()
            );
            let decoded =
                DecodedConfigPage::decode_slot(encoded.as_slice(), Some(meta.array_guid)).unwrap();
            assert_eq!(decoded.meta, meta);
        }
    }

    #[test]
    fn golden_v2_config_bytes_are_stable() {
        const EXPECTED_HASH: &str = "6b00fb1aba02f402bfdbe7bc53fe523d";
        const EXPECTED_HEX: &str = concat!(
            "4645525241494400020001007e0100001f570516453b1041e5ca019bbdc93944",
            "a46565706f636802657365716e6f016b706172656e745f686173685000000000",
            "000000000000000000000000646d657461a66a61727261795f67756964501111",
            "11111111111111111111111111116a61727261795f6e616d6566676f6c64656e",
            "6b726567696f6e5f73697a6519400068696f5f616c69676e19100070636f6e66",
            "69675f706c6163656d656e74676f6e5f6469736b676d656d6265727382a66472",
            "6f6c65646461746169706172745f757569645022222222222222222222222222",
            "22222264736c6f7400657374617465626f6b6c757361626c655f62797465731a",
            "001000006e6d6574615f706172745f7575696450333333333333333333333333",
            "33333333a764726f6c656670617269747969706172745f757569645044444444",
            "444444444444444444444444646b696e646170657374617465626f6b6c757361",
            "626c655f62797465731a001000006c7061726974795f65706f63680270696e74",
            "656e745f706172745f757569645055555555555555555555555555555555",
        );

        let meta = ArrayMeta {
            format_version: ARRAY_META_FORMAT_VERSION,
            config_placement: ConfigPlacement::OnDisk,
            array_guid: pool_guid(0x11),
            array_name: pool_name("golden"),
            region_size: 16384,
            io_align: 4096,
            members: vec![
                MemberMeta::new_data(
                    part_uuid(0x22),
                    DataSlot::new(0).unwrap(),
                    MemberState::Ok,
                    1 << 20,
                    Some(meta_part_uuid(0x33)),
                ),
                MemberMeta::new_parity(
                    part_uuid(0x44),
                    ParityKind::P,
                    MemberState::Ok,
                    1 << 20,
                    2,
                    None,
                    Some(intent_part_uuid(0x55)),
                ),
            ],
        };
        let encoded = DecodedConfigPage::encode_slot(&meta, 1, 2, Hash128::ZERO).unwrap();
        assert_eq!(encoded.len(), PAGE_SIZE);
        let plen = SealedFrame::inspect_header::<DecodedConfigPage>(encoded.as_slice()).unwrap();
        let used = &encoded.as_slice()[..SEALED_HEADER_LEN + plen];
        assert!(
            encoded.as_slice()[SEALED_HEADER_LEN + plen..]
                .iter()
                .all(|&b| b == 0)
        );

        let actual_hex: String = used.iter().map(|b| format!("{b:02x}")).collect();
        assert_eq!(actual_hex, EXPECTED_HEX);
        assert_eq!(canonical_meta_hash(&meta).unwrap().to_hex(), EXPECTED_HASH);

        let decoded =
            DecodedConfigPage::decode_slot(encoded.as_slice(), Some(meta.array_guid)).unwrap();
        assert_eq!(decoded.seqno, 1);
        assert_eq!(decoded.epoch, 2);
        assert_eq!(decoded.parent_hash, Hash128::ZERO);
        assert_eq!(decoded.payload_hash.to_hex(), EXPECTED_HASH);
        assert_eq!(decoded.meta, meta);
    }

    #[test]
    fn single_bit_flip_anywhere_is_rejected() {
        let meta = sample_meta();
        let sealed = DecodedConfigPage::encode_slot(&meta, 1, 1, Hash128::ZERO).unwrap();
        for pos in 0..sealed.len() {
            for bit in 0..8u8 {
                let mut mutated = sealed.as_slice().to_vec();
                mutated[pos] ^= 1u8 << bit;
                assert!(
                    DecodedConfigPage::decode_slot(&mutated, None).is_err(),
                    "bit flip at byte {pos} bit {bit} must be rejected"
                );
            }
        }
    }

    #[test]
    fn strict_cbor_rejects_unknown_fields_trailing_bytes_zero_uuids_and_invalid_states() {
        let meta = sample_meta();
        let valid_slot = DecodedConfigPage::try_new(meta.clone(), 3, 4, Hash128::ZERO).unwrap();
        let base_wire = valid_slot.to_wire().unwrap();
        let base_cbor = encode_to_vec(&base_wire).unwrap();

        // 1. Trailing CBOR bytes inside an otherwise validly-sealed frame -> CborError::TrailingBytes.
        let mut trailing_payload = base_cbor.clone();
        trailing_payload.push(0x00);
        let trailing_frame = seal_raw_aligned(PageRole::Config, &trailing_payload);
        assert_eq!(
            DecodedConfigPage::decode_slot(&trailing_frame, None),
            Err(FrameError::Payload(ConfigDecodeError::Cbor(
                CborError::TrailingBytes
            )))
        );

        // 2. Unknown field at ConfigSlotWire, ArrayMetaWire, MemberWire::Data, and MemberWire::Parity.
        let base_val: ciborium::Value = ciborium::from_reader(base_cbor.as_slice()).unwrap();

        // 2a. Top-level unknown field.
        let mut top_unknown = base_val.clone();
        top_unknown.as_map_mut().unwrap().push((
            ciborium::Value::Text("unknown_top".into()),
            ciborium::Value::Bool(true),
        ));
        let top_frame = seal_raw_aligned(PageRole::Config, &encode_to_vec(&top_unknown).unwrap());
        assert!(matches!(
            DecodedConfigPage::decode_slot(&top_frame, None),
            Err(FrameError::Payload(ConfigDecodeError::Cbor(
                CborError::Decode(_)
            )))
        ));

        // 2b. ArrayMetaWire unknown field.
        let mut meta_unknown = base_val.clone();
        for (k, v) in meta_unknown.as_map_mut().unwrap() {
            if k.as_text() == Some("meta") {
                v.as_map_mut().unwrap().push((
                    ciborium::Value::Text("unknown_meta".into()),
                    ciborium::Value::Integer(1.into()),
                ));
            }
        }
        let meta_frame = seal_raw_aligned(PageRole::Config, &encode_to_vec(&meta_unknown).unwrap());
        assert!(matches!(
            DecodedConfigPage::decode_slot(&meta_frame, None),
            Err(FrameError::Payload(ConfigDecodeError::Cbor(
                CborError::Decode(_)
            )))
        ));

        // 2c. MemberWire::Data unknown field (`parity_epoch` on a data member!).
        let mut data_unknown = base_val.clone();
        for (k, v) in data_unknown.as_map_mut().unwrap() {
            if k.as_text() == Some("meta") {
                for (mk, mv) in v.as_map_mut().unwrap() {
                    if mk.as_text() == Some("members") {
                        mv.as_array_mut().unwrap()[0].as_map_mut().unwrap().push((
                            ciborium::Value::Text("parity_epoch".into()),
                            ciborium::Value::Integer(0.into()),
                        ));
                    }
                }
            }
        }
        let data_frame = seal_raw_aligned(PageRole::Config, &encode_to_vec(&data_unknown).unwrap());
        assert!(matches!(
            DecodedConfigPage::decode_slot(&data_frame, None),
            Err(FrameError::Payload(ConfigDecodeError::Cbor(
                CborError::Decode(_)
            )))
        ));

        // 2d. MemberWire::Parity unknown field (`slot` on a parity member!).
        let mut parity_unknown = base_val.clone();
        for (k, v) in parity_unknown.as_map_mut().unwrap() {
            if k.as_text() == Some("meta") {
                for (mk, mv) in v.as_map_mut().unwrap() {
                    if mk.as_text() == Some("members") {
                        mv.as_array_mut().unwrap()[2].as_map_mut().unwrap().push((
                            ciborium::Value::Text("slot".into()),
                            ciborium::Value::Integer(0.into()),
                        ));
                    }
                }
            }
        }
        let parity_frame =
            seal_raw_aligned(PageRole::Config, &encode_to_vec(&parity_unknown).unwrap());
        assert!(matches!(
            DecodedConfigPage::decode_slot(&parity_frame, None),
            Err(FrameError::Payload(ConfigDecodeError::Cbor(
                CborError::Decode(_)
            )))
        ));

        // 3. `Some([0; 16])` in optional `meta_part_uuid` and `intent_part_uuid` MUST be rejected!
        let mut w_zero_meta = base_wire.clone();
        if let MemberWire::Data { meta_part_uuid, .. } = &mut w_zero_meta.meta.members[0] {
            *meta_part_uuid = Some([0u8; 16]);
        }
        let zero_meta_frame =
            seal_raw_aligned(PageRole::Config, &encode_to_vec(&w_zero_meta).unwrap());
        assert!(matches!(
            DecodedConfigPage::decode_slot(&zero_meta_frame, None),
            Err(FrameError::Payload(ConfigDecodeError::Cbor(
                CborError::Decode(_)
            )))
        ));
        // Even calling from_wire directly rejects Some([0; 16])!
        assert_eq!(
            DecodedConfigPage::from_wire(w_zero_meta, None),
            Err(ConfigDecodeError::InvalidMeta(MetaError::ZeroPartUuid))
        );

        let mut w_zero_intent = base_wire.clone();
        if let MemberWire::Parity {
            intent_part_uuid, ..
        } = &mut w_zero_intent.meta.members[2]
        {
            *intent_part_uuid = Some([0u8; 16]);
        }
        let zero_intent_frame =
            seal_raw_aligned(PageRole::Config, &encode_to_vec(&w_zero_intent).unwrap());
        assert!(matches!(
            DecodedConfigPage::decode_slot(&zero_intent_frame, None),
            Err(FrameError::Payload(ConfigDecodeError::Cbor(
                CborError::Decode(_)
            )))
        ));
        assert_eq!(
            DecodedConfigPage::from_wire(w_zero_intent, None),
            Err(ConfigDecodeError::InvalidMeta(MetaError::ZeroPartUuid))
        );

        // 4. Zero seqno, zero epoch, zero array_guid, mismatched expect_guid, zero part_uuid, bad slot.
        let mut w = base_wire.clone();
        w.seqno = 0;
        assert_eq!(
            DecodedConfigPage::from_wire(w, None),
            Err(ConfigDecodeError::ZeroSeqno)
        );

        let mut w = base_wire.clone();
        w.epoch = 0;
        assert_eq!(
            DecodedConfigPage::from_wire(w, None),
            Err(ConfigDecodeError::ZeroEpoch)
        );

        assert_eq!(
            DecodedConfigPage::from_wire(base_wire.clone(), Some(pool_guid(0xBB))),
            Err(ConfigDecodeError::UnexpectedArrayGuid {
                expected: pool_guid(0xBB),
                found: meta.array_guid.as_guid(),
            })
        );

        let mut w = base_wire.clone();
        w.meta.array_guid = [0u8; 16];
        assert_eq!(
            DecodedConfigPage::from_wire(w, None),
            Err(ConfigDecodeError::InvalidMeta(MetaError::ZeroPoolGuid))
        );

        let mut w = base_wire.clone();
        if let MemberWire::Data { slot, .. } = &mut w.meta.members[0] {
            *slot = 255;
        }
        assert_eq!(
            DecodedConfigPage::from_wire(w, None),
            Err(ConfigDecodeError::InvalidMemberSlot(255))
        );

        let mut w = base_wire.clone();
        if let MemberWire::Data { part_uuid, .. } = &mut w.meta.members[0] {
            *part_uuid = [0u8; 16];
        }
        assert_eq!(
            DecodedConfigPage::from_wire(w, None),
            Err(ConfigDecodeError::InvalidMeta(MetaError::ZeroPartUuid))
        );

        let mut w = base_wire;
        w.meta.array_name = "-bad".into();
        assert_eq!(
            DecodedConfigPage::from_wire(w, None),
            Err(ConfigDecodeError::InvalidMeta(MetaError::BadPoolName))
        );
    }

    #[test]
    fn inspect_config_device_reports_blank_corrupt_invalid_and_valid_slots() {
        let meta = sample_meta();

        // 1-page device (< CONFIG_SLOT_STRIDE + PAGE_SIZE) -> slot 0 Blank, slot 1 OutOfRange.
        let small = MemDev::with_pages(1);
        let rep = block_on(inspect_config_device(&small)).unwrap();
        assert_eq!(rep.device_len_bytes, PAGE_SIZE as u64);
        assert_eq!(
            rep.slots,
            [SlotInspectStatus::Blank, SlotInspectStatus::OutOfRange]
        );
        assert_eq!(rep.active_slot, None);

        // Full 128 KiB device: slot 0 = Valid(seqno=3, epoch=3), slot 1 = Valid(seqno=4, epoch=4).
        let dev = MemDev::new(CONFIG_MIN_BYTES as usize);
        let s0 = DecodedConfigPage::encode_slot(&meta, 3, 3, Hash128::ZERO).unwrap();
        let s1 = DecodedConfigPage::encode_slot(&meta, 4, 4, Hash128::ZERO).unwrap();
        block_on(dev.write_at(0, &s0)).unwrap();
        block_on(dev.write_at(CONFIG_SLOT_STRIDE, &s1)).unwrap();

        let rep = block_on(inspect_config_device(&dev)).unwrap();
        assert!(matches!(rep.slots[0], SlotInspectStatus::Valid(_)));
        assert!(matches!(rep.slots[1], SlotInspectStatus::Valid(_)));
        assert_eq!(rep.active_slot, Some(1));

        // Flip payload byte in slot 1 -> ChecksumMismatch, active_slot falls back to slot 0.
        dev.data.borrow_mut()[CONFIG_SLOT_STRIDE as usize + SEALED_HEADER_LEN + 2] ^= 0xFF;
        let rep = block_on(inspect_config_device(&dev)).unwrap();
        assert!(matches!(rep.slots[0], SlotInspectStatus::Valid(_)));
        assert_eq!(rep.slots[1], SlotInspectStatus::ChecksumMismatch);
        assert_eq!(rep.active_slot, Some(0));

        // Write a validly-sealed frame with wrong PageRole into slot 1 -> Invalid { .. }.
        let wrong_role = seal_raw_aligned(PageRole::IntentHeader, b"dummy");
        dev.data.borrow_mut()[CONFIG_SLOT_STRIDE as usize..CONFIG_SLOT_STRIDE as usize + PAGE_SIZE]
            .copy_from_slice(&wrong_role);
        let rep = block_on(inspect_config_device(&dev)).unwrap();
        assert!(matches!(rep.slots[1], SlotInspectStatus::Invalid { .. }));
        assert_eq!(rep.active_slot, Some(0));
    }

    #[test]
    fn same_content_distinguishes_array_guid_and_pool_name() {
        let meta_a = sample_meta();
        let mut meta_b = meta_a.clone();
        meta_b.array_guid = pool_guid(0xBB);

        let page_a = DecodedConfigPage::try_new(meta_a.clone(), 3, 1, Hash128::ZERO).unwrap();
        let page_a2 = DecodedConfigPage::try_new(meta_a.clone(), 3, 2, Hash128::ZERO).unwrap();
        let page_b = DecodedConfigPage::try_new(meta_b, 3, 1, Hash128::ZERO).unwrap();

        assert!(page_a.same_content(&page_a2));
        assert!(!page_a.same_content(&page_b));
        assert_ne!(page_a.payload_hash, page_b.payload_hash);

        let mut meta_c = meta_a;
        meta_c.array_name = pool_name("other-pool");
        let page_c = DecodedConfigPage::try_new(meta_c, 3, 1, Hash128::ZERO).unwrap();
        assert!(!page_a.same_content(&page_c));
    }
}
