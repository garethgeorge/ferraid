//! v2 CBOR mirrored pool configuration format (`PageRole::Config`) and
//! offline config inspector ([`inspect_config_device`]).
//!
//! Every config replica — GPT Partition 2 (`FERRAID_META_TYPE_GUID`) or host
//! `config.img` — uses the exact same `1 MiB` contiguous A/B layout
//! ([`CONFIG_LAYOUT`]):
//! ```text
//! Offset 0x00000 (  0 KiB): Slot A — SealedFrame<Config> (4 KiB..=512 KiB)
//! Offset 0x80000 (512 KiB): Slot B — SealedFrame<Config> (4 KiB..=512 KiB)
//! ```

use core::fmt;

use serde::{Deserialize, Serialize};
use xxhash_rust::xxh3::xxh3_128;

use crate::blockdev::{AlignedBuf, BlockDev, DevResult};
use crate::format::ab_slot::{AbLayout, AbSlot, META_SLOT_BYTES, SlotRead};
use crate::format::sealed::{Cbor, CborError, FrameError, PageRole, SealedFrame};
use crate::meta::{
    ARRAY_META_FORMAT_VERSION, ArrayMeta, ConfigPlacement, Guid, Hash128, IntentPartUuid,
    MemberMeta, MemberRoleSpec, MemberState, MetaError, MetaPartUuid, PayloadPartUuid, PoolGuid,
    PoolName,
};
use crate::parity::{DataSlot, ParityKind};

/// Contiguous A/B layout for mirrored pool configuration (`512 KiB` per slot, `1 MiB` container).
pub const CONFIG_LAYOUT: AbLayout = AbLayout::meta(PageRole::Config);

/// Hardcoded per-slot ceiling for v2 config slots (`512 KiB`).
pub const CONFIG_SLOT_BYTES: u64 = META_SLOT_BYTES;

/// Minimum backing device size required for an A/B config container (`1 MiB`).
pub const CONFIG_MIN_BYTES: u64 = CONFIG_LAYOUT.min_container_bytes();

// ---- Frozen v2 CBOR storage DTOs (isolated from domain/JSON structs) -------

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct ConfigSlotDoc {
    pub(crate) epoch: u64,
    pub(crate) seqno: u64,
    pub(crate) parent_hash: Hash128,
    pub(crate) meta: ArrayMetaDoc,
}

#[derive(Serialize)]
struct ConfigSlotEncodeRef<'a> {
    epoch: u64,
    seqno: u64,
    parent_hash: Hash128,
    meta: &'a ArrayMetaDoc,
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct ArrayMetaDoc {
    format_version: u32,
    config_placement: ConfigPlacement,
    array_guid: PoolGuid,
    array_name: PoolName,
    region_size: u64,
    io_align: u32,
    members: Vec<MemberDoc>,
}

/// Externally tagged member role DTO (avoids `serde` `ContentDeserializer`
/// `is_human_readable()` mismatch on `bstr(16)` `intent_part_uuid`, and keeps
/// `ferraid-parity` free of `serde`).
#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
enum MemberRoleDoc {
    Data {
        slot: u8,
    },
    Parity {
        slot: u8,
        parity_epoch: u64,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        intent_part_uuid: Option<IntentPartUuid>,
    },
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct MemberDoc {
    part_uuid: PayloadPartUuid,
    role: MemberRoleDoc,
    state: MemberState,
    usable_bytes: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    meta_part_uuid: Option<MetaPartUuid>,
}

impl ArrayMetaDoc {
    fn from_validated_meta(meta: &ArrayMeta) -> Self {
        Self {
            format_version: meta.format_version,
            config_placement: meta.config_placement,
            array_guid: meta.array_guid,
            array_name: meta.array_name.clone(),
            region_size: meta.region_size,
            io_align: meta.io_align,
            members: meta
                .members
                .iter()
                .map(|m| MemberDoc {
                    part_uuid: m.part_uuid,
                    role: match m.role_spec {
                        MemberRoleSpec::Data { slot } => MemberRoleDoc::Data { slot: slot.get() },
                        MemberRoleSpec::Parity {
                            kind,
                            parity_epoch,
                            intent_part_uuid,
                        } => MemberRoleDoc::Parity {
                            slot: kind as u8,
                            parity_epoch,
                            intent_part_uuid,
                        },
                    },
                    state: m.state,
                    usable_bytes: m.usable_bytes,
                    meta_part_uuid: m.meta_part_uuid,
                })
                .collect(),
        }
    }

    fn canonical_hash(&self) -> Hash128 {
        let mut bytes = Vec::new();
        ciborium::into_writer(self, &mut bytes).expect("ArrayMetaDoc CBOR serialize is infallible");
        Hash128::from_u128(xxh3_128(&bytes))
    }

    fn try_into_meta(self) -> Result<ArrayMeta, ConfigDecodeError> {
        if self.format_version != ARRAY_META_FORMAT_VERSION {
            return Err(ConfigDecodeError::InvalidMeta(
                MetaError::UnsupportedFormatVersion(self.format_version),
            ));
        }
        let mut members = Vec::with_capacity(self.members.len());
        for m in self.members {
            let role_spec = match m.role {
                MemberRoleDoc::Data { slot } => MemberRoleSpec::Data {
                    slot: DataSlot::new(slot)
                        .map_err(|_| ConfigDecodeError::InvalidMemberSlot(slot))?,
                },
                MemberRoleDoc::Parity {
                    slot,
                    parity_epoch,
                    intent_part_uuid,
                } => MemberRoleSpec::Parity {
                    kind: ParityKind::from_u8(slot)
                        .ok_or(ConfigDecodeError::InvalidMemberSlot(slot))?,
                    parity_epoch,
                    intent_part_uuid,
                },
            };
            members.push(MemberMeta {
                part_uuid: m.part_uuid,
                role_spec,
                state: m.state,
                usable_bytes: m.usable_bytes,
                meta_part_uuid: m.meta_part_uuid,
            });
        }
        let meta = ArrayMeta {
            format_version: self.format_version,
            config_placement: self.config_placement,
            array_guid: self.array_guid,
            array_name: self.array_name,
            region_size: self.region_size,
            io_align: self.io_align,
            members,
        };
        meta.validate().map_err(ConfigDecodeError::InvalidMeta)?;
        Ok(meta)
    }
}

/// Decoded, strictly verified contents of one v2 config slot.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct DecodedConfigPage {
    pub seqno: u64,
    pub epoch: u64,
    pub payload_hash: Hash128,
    pub parent_hash: Hash128,
    pub meta: ArrayMeta,
}

/// Semantic validation failure when decoding a v2 config slot.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ConfigDecodeError {
    Cbor(CborError),
    ZeroSeqno,
    ZeroEpoch,
    UnexpectedArrayGuid { expected: PoolGuid, found: Guid },
    InvalidMemberSlot(u8),
    InvalidMeta(MetaError),
}

impl fmt::Display for ConfigDecodeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Cbor(e) => write!(f, "config CBOR error: {e}"),
            Self::ZeroSeqno => f.write_str("config seqno must be non-zero"),
            Self::ZeroEpoch => f.write_str("config epoch must be non-zero"),
            Self::UnexpectedArrayGuid { expected, found } => {
                write!(f, "array_guid mismatch (expected {expected}, got {found})")
            }
            Self::InvalidMemberSlot(s) => write!(f, "invalid member slot {s} in config"),
            Self::InvalidMeta(e) => write!(f, "invalid ArrayMeta: {e}"),
        }
    }
}

impl std::error::Error for ConfigDecodeError {}

impl DecodedConfigPage {
    /// True iff `self` and `other` carry the same [`ArrayMeta`] content.
    pub(crate) fn same_content(&self, other: &Self) -> bool {
        (self.meta.array_guid, self.payload_hash) == (other.meta.array_guid, other.payload_hash)
    }

    pub(crate) fn try_from_doc(
        doc: ConfigSlotDoc,
        expect_guid: Option<PoolGuid>,
    ) -> Result<Self, ConfigDecodeError> {
        if doc.seqno == 0 {
            return Err(ConfigDecodeError::ZeroSeqno);
        }
        if doc.epoch == 0 {
            return Err(ConfigDecodeError::ZeroEpoch);
        }
        if let Some(expected) = expect_guid
            && doc.meta.array_guid != expected
        {
            return Err(ConfigDecodeError::UnexpectedArrayGuid {
                expected,
                found: doc.meta.array_guid.as_guid(),
            });
        }
        let payload_hash = doc.meta.canonical_hash();
        let meta = doc.meta.try_into_meta()?;
        Ok(Self {
            seqno: doc.seqno,
            epoch: doc.epoch,
            payload_hash,
            parent_hash: doc.parent_hash,
            meta,
        })
    }

    /// Encode `meta` into a sealed 4 KiB-aligned config slot buffer.
    pub fn encode_slot(
        meta: &ArrayMeta,
        seqno: u64,
        epoch: u64,
        parent_hash: Hash128,
    ) -> Result<AlignedBuf, FrameError<ConfigDecodeError>> {
        let encoded = EncodedConfigMeta::try_from_meta(meta)
            .map_err(|e| FrameError::Payload(ConfigDecodeError::InvalidMeta(e)))?;
        encoded
            .encode_slot_to_aligned(seqno, epoch, parent_hash)
            .map_err(map_cbor_frame_err)
    }

    /// Verify framing, checksum, zero-padding, CBOR schema, and `ArrayMeta`
    /// invariants on one sealed config slot buffer.
    pub fn decode_slot(
        buf: &[u8],
        expect_guid: Option<PoolGuid>,
    ) -> Result<Self, FrameError<ConfigDecodeError>> {
        let doc = SealedFrame::decode_aligned::<Cbor<ConfigSlotDoc>>(
            PageRole::Config,
            buf,
            CONFIG_SLOT_BYTES as usize,
        )
        .map_err(map_cbor_frame_err)?;
        Self::try_from_doc(doc, expect_guid).map_err(FrameError::Payload)
    }
}

fn map_cbor_frame_err(err: FrameError<CborError>) -> FrameError<ConfigDecodeError> {
    match err {
        FrameError::BadMagic => FrameError::BadMagic,
        FrameError::UnsupportedVersion(v) => FrameError::UnsupportedVersion(v),
        FrameError::BadRole(r) => FrameError::BadRole(r),
        FrameError::NonZeroPad => FrameError::NonZeroPad,
        FrameError::PayloadTooLarge(n) => FrameError::PayloadTooLarge(n),
        FrameError::Truncated => FrameError::Truncated,
        FrameError::ChecksumMismatch => FrameError::ChecksumMismatch,
        FrameError::NonZeroPadding => FrameError::NonZeroPadding,
        FrameError::Payload(e) => FrameError::Payload(ConfigDecodeError::Cbor(e)),
    }
}

/// Pre-validated, pre-converted `ArrayMetaDoc` reused across replicas during
/// one `ConfigMirror` commit pass without cloning.
pub(crate) struct EncodedConfigMeta {
    meta_doc: ArrayMetaDoc,
    payload_hash: Hash128,
}

impl EncodedConfigMeta {
    pub(crate) fn try_from_meta(meta: &ArrayMeta) -> Result<Self, MetaError> {
        meta.validate()?;
        let meta_doc = ArrayMetaDoc::from_validated_meta(meta);
        let payload_hash = meta_doc.canonical_hash();
        Ok(Self {
            meta_doc,
            payload_hash,
        })
    }

    pub(crate) fn payload_hash(&self) -> Hash128 {
        self.payload_hash
    }

    pub(crate) fn encode_slot_to_aligned(
        &self,
        seqno: u64,
        epoch: u64,
        parent_hash: Hash128,
    ) -> Result<AlignedBuf, FrameError<CborError>> {
        let slot_ref = ConfigSlotEncodeRef {
            epoch,
            seqno,
            parent_hash,
            meta: &self.meta_doc,
        };
        SealedFrame::encode_cbor_to_aligned(PageRole::Config, &slot_ref, CONFIG_SLOT_BYTES as usize)
    }
}

/// Deterministic 128-bit XXH3 digest over the canonical CBOR wire encoding of
/// `meta`, independent of `seqno`, `epoch`, and `parent_hash`.
pub fn canonical_meta_hash(meta: &ArrayMeta) -> Result<Hash128, MetaError> {
    Ok(EncodedConfigMeta::try_from_meta(meta)?.payload_hash())
}

/// Per-slot inspection result for offline `inspect-config` diagnostics.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SlotInspectStatus {
    /// Device is smaller than `slot_off + PAGE_SIZE`.
    OutOfRange,
    /// Slot Page 0 contains all zero bytes (never written).
    Blank,
    /// XXH3-128 checksum failed (corrupt or torn write).
    ChecksumMismatch,
    /// Framing or semantic validation rejected the slot contents.
    Invalid { reason: String },
    /// Valid, verified config slot.
    Valid(DecodedConfigPage),
}

/// Offline inspection report over Slot A (`0`) and Slot B (`512 KiB`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConfigInspectReport {
    pub device_len_bytes: u64,
    pub slots: [SlotInspectStatus; 2],
    /// Index (`0` or `1`) of the winning slot maximizing `(seqno, epoch)`.
    pub active_slot: Option<usize>,
}

/// Read and inspect Slot A and Slot B of `dev` without mutating it.
pub async fn inspect_config_device<D: BlockDev>(dev: &D) -> DevResult<ConfigInspectReport> {
    let device_len_bytes = dev.len_bytes();
    let raw = AbSlot::read_slots::<Cbor<ConfigSlotDoc>, D>(dev, CONFIG_LAYOUT).await?;
    let slots = raw.map(|sr| match sr {
        SlotRead::OutOfRange => SlotInspectStatus::OutOfRange,
        SlotRead::Blank => SlotInspectStatus::Blank,
        SlotRead::Corrupt(FrameError::ChecksumMismatch) => SlotInspectStatus::ChecksumMismatch,
        SlotRead::Corrupt(err) => SlotInspectStatus::Invalid {
            reason: err.to_string(),
        },
        SlotRead::Valid(doc) => match DecodedConfigPage::try_from_doc(doc, None) {
            Ok(decoded) => SlotInspectStatus::Valid(decoded),
            Err(err) => SlotInspectStatus::Invalid {
                reason: err.to_string(),
            },
        },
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
    use crate::format::sealed::PAGE_SIZE;
    use crate::meta::{DEFAULT_IO_ALIGN, MAX_MEMBERS};
    use crate::test_support::{MemDev, block_on};

    fn guid<T: TryFrom<[u8; 16]>>(seed: u8) -> T
    where
        T::Error: fmt::Debug,
    {
        let mut b = [0u8; 16];
        for (i, slot) in b.iter_mut().enumerate() {
            *slot = seed.wrapping_mul(31).wrapping_add(i as u8 + 1);
        }
        T::try_from(b).unwrap()
    }

    fn sample_meta() -> ArrayMeta {
        ArrayMeta {
            format_version: ARRAY_META_FORMAT_VERSION,
            config_placement: ConfigPlacement::OnDisk,
            array_guid: guid(1),
            array_name: PoolName::parse("tank-pool").unwrap(),
            region_size: 1 << 20,
            io_align: DEFAULT_IO_ALIGN,
            members: vec![
                MemberMeta::new_data(
                    guid(10),
                    DataSlot::new(0).unwrap(),
                    MemberState::Ok,
                    16 << 20,
                    Some(guid(11)),
                ),
                MemberMeta::new_data(
                    guid(12),
                    DataSlot::new(1).unwrap(),
                    MemberState::Clearing,
                    16 << 20,
                    None,
                ),
                MemberMeta::new_parity(
                    guid(20),
                    ParityKind::P,
                    MemberState::Ok,
                    16 << 20,
                    7,
                    Some(guid(21)),
                    Some(guid(22)), // exercises bstr(16) intent_part_uuid inside MemberRoleDoc!
                ),
                MemberMeta::new_parity(
                    guid(30),
                    ParityKind::Q,
                    MemberState::Syncing,
                    16 << 20,
                    0,
                    Some(guid(31)),
                    Some(guid(32)),
                ),
            ],
        }
    }

    #[test]
    fn roundtrip_hash_independence_and_258_member_multipage_fit() {
        let meta = sample_meta();
        let parent = Hash128([0x42; 16]);
        let h = canonical_meta_hash(&meta).unwrap();

        let s1 = DecodedConfigPage::encode_slot(&meta, 5, 11, parent).unwrap();
        let s2 = DecodedConfigPage::encode_slot(&meta, 5, 99, parent).unwrap();
        assert_eq!(s1.len(), PAGE_SIZE);
        assert_ne!(s1.as_slice(), s2.as_slice());

        let d1 = DecodedConfigPage::decode_slot(s1.as_slice(), Some(meta.array_guid)).unwrap();
        let d2 = DecodedConfigPage::decode_slot(s2.as_slice(), Some(meta.array_guid)).unwrap();
        assert_eq!(d1.meta, meta);
        assert_eq!(d1.payload_hash, h);
        assert!(d1.same_content(&d2));

        // EncodedConfigMeta matches encode_slot byte-for-byte.
        let pre = EncodedConfigMeta::try_from_meta(&meta).unwrap();
        assert_eq!(pre.payload_hash(), h);
        assert_eq!(
            pre.encode_slot_to_aligned(5, 11, parent)
                .unwrap()
                .as_slice(),
            s1.as_slice()
        );

        // Full 258-member pool (255 data + 3 parity) encodes well within 512 KiB.
        let mut members = Vec::with_capacity(MAX_MEMBERS);
        for i in 0..255u8 {
            let mut b = [0u8; 16];
            b[0] = 1;
            b[1] = i;
            let mut mb = b;
            mb[0] = 2;
            members.push(MemberMeta::new_data(
                PayloadPartUuid::from_bytes(b).unwrap(),
                DataSlot::new(i).unwrap(),
                MemberState::Ok,
                16 << 20,
                Some(MetaPartUuid::from_bytes(mb).unwrap()),
            ));
        }
        for (j, kind) in [ParityKind::P, ParityKind::Q, ParityKind::R]
            .into_iter()
            .enumerate()
        {
            let mut b = [0u8; 16];
            b[0] = 3;
            b[1] = j as u8;
            let mut mb = b;
            mb[0] = 4;
            let mut ib = b;
            ib[0] = 5;
            members.push(MemberMeta::new_parity(
                PayloadPartUuid::from_bytes(b).unwrap(),
                kind,
                MemberState::Ok,
                16 << 20,
                j as u64 + 1,
                Some(MetaPartUuid::from_bytes(mb).unwrap()),
                Some(IntentPartUuid::from_bytes(ib).unwrap()),
            ));
        }
        let max_meta = ArrayMeta {
            members,
            ..sample_meta()
        };
        let big = DecodedConfigPage::encode_slot(&max_meta, 1, 1, Hash128::ZERO).unwrap();
        assert!(big.len() > PAGE_SIZE && big.len() <= CONFIG_SLOT_BYTES as usize);
        let dec_big =
            DecodedConfigPage::decode_slot(big.as_slice(), Some(max_meta.array_guid)).unwrap();
        assert_eq!(dec_big.meta, max_meta);
    }

    #[test]
    fn golden_cbor_wire_names_and_semantic_rejections() {
        let meta = sample_meta();
        let slot = DecodedConfigPage::encode_slot(&meta, 1, 2, Hash128::ZERO).unwrap();
        let plen = SealedFrame::inspect_header::<CborError>(
            slot.as_slice(),
            PageRole::Config,
            CONFIG_SLOT_BYTES as usize,
        )
        .unwrap();
        let cbor_val: ciborium::Value =
            ciborium::from_reader(&slot.as_slice()[32..32 + plen]).unwrap();
        // Pin top-level and enum wire tokens so accidental domain renames fail fast.
        let dbg = format!("{cbor_val:?}");
        for token in [
            "\"epoch\"",
            "\"seqno\"",
            "\"parent_hash\"",
            "\"meta\"",
            "\"on_disk\"",
            "\"clearing\"",
            "\"syncing\"",
            "\"Data\"",
            "\"Parity\"",
            "\"intent_part_uuid\"",
        ] {
            assert!(dbg.contains(token), "missing wire token {token} in {dbg}");
        }

        // Unknown field rejected strictly via deny_unknown_fields.
        let mut map = match cbor_val {
            ciborium::Value::Map(m) => m,
            _ => panic!("expected CBOR map"),
        };
        map.push((
            ciborium::Value::Text("unexpected_field".into()),
            ciborium::Value::Integer(1.into()),
        ));
        let mut raw = Vec::new();
        ciborium::into_writer(&ciborium::Value::Map(map), &mut raw).unwrap();
        let bad_frame = SealedFrame::seal_payload_to_aligned::<CborError>(
            PageRole::Config,
            &raw,
            CONFIG_SLOT_BYTES as usize,
        )
        .unwrap();
        assert!(matches!(
            DecodedConfigPage::decode_slot(bad_frame.as_slice(), None),
            Err(FrameError::Payload(ConfigDecodeError::Cbor(_)))
        ));

        // Zero seqno / zero epoch / GUID mismatch rejected.
        let z_seq = DecodedConfigPage::encode_slot(&meta, 0, 1, Hash128::ZERO).unwrap();
        assert_eq!(
            DecodedConfigPage::decode_slot(z_seq.as_slice(), None),
            Err(FrameError::Payload(ConfigDecodeError::ZeroSeqno))
        );
        let z_ep = DecodedConfigPage::encode_slot(&meta, 1, 0, Hash128::ZERO).unwrap();
        assert_eq!(
            DecodedConfigPage::decode_slot(z_ep.as_slice(), None),
            Err(FrameError::Payload(ConfigDecodeError::ZeroEpoch))
        );
        let other: PoolGuid = guid(99);
        assert!(matches!(
            DecodedConfigPage::decode_slot(slot.as_slice(), Some(other)),
            Err(FrameError::Payload(
                ConfigDecodeError::UnexpectedArrayGuid { .. }
            ))
        ));
    }

    #[test]
    fn inspect_config_device_reports_all_slot_states() {
        let dev = MemDev::new(CONFIG_MIN_BYTES as usize);
        let blank = block_on(inspect_config_device(&dev)).unwrap();
        assert_eq!(blank.active_slot, None);
        assert_eq!(
            blank.slots,
            [SlotInspectStatus::Blank, SlotInspectStatus::Blank]
        );

        let meta = sample_meta();
        let s_a = DecodedConfigPage::encode_slot(&meta, 2, 4, Hash128::ZERO).unwrap();
        let s_b = DecodedConfigPage::encode_slot(&meta, 3, 5, Hash128::ZERO).unwrap();
        block_on(dev.write_at(0, &s_a)).unwrap();
        block_on(dev.write_at(CONFIG_SLOT_BYTES, &s_b)).unwrap();
        let rep = block_on(inspect_config_device(&dev)).unwrap();
        assert_eq!(rep.active_slot, Some(1));
        assert!(matches!(rep.slots[0], SlotInspectStatus::Valid(ref d) if d.seqno == 2));
        assert!(matches!(rep.slots[1], SlotInspectStatus::Valid(ref d) if d.seqno == 3));

        // Corrupt Slot B -> ChecksumMismatch, Slot A wins.
        dev.data.borrow_mut()[CONFIG_SLOT_BYTES as usize + 20] ^= 0xFF;
        let rep2 = block_on(inspect_config_device(&dev)).unwrap();
        assert_eq!(rep2.active_slot, Some(0));
        assert_eq!(rep2.slots[1], SlotInspectStatus::ChecksumMismatch);

        // Truncated 512 KiB device -> Slot B is OutOfRange, Slot A still Valid.
        let short = MemDev::new(CONFIG_SLOT_BYTES as usize);
        block_on(short.write_at(0, &s_a)).unwrap();
        let rep3 = block_on(inspect_config_device(&short)).unwrap();
        assert_eq!(rep3.active_slot, Some(0));
        assert_eq!(rep3.slots[1], SlotInspectStatus::OutOfRange);
    }
}
