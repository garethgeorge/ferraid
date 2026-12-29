//! Pure, panic-free `&[u8]` parser fuzz entrypoints and deterministic
//! `ChaCha8Rng` parser fuzz driver.
//!
//! All seven `fuzz_*_bytes` functions are designed for BOTH:
//! - Coverage-guided libFuzzer (Bolero targets in `crates/ferraid-fuzz`), and
//! - Host-native deterministic fuzzing via [`fuzz_parsers_one`].
//!
//! Determinism: `fuzz_parsers_one` uses strictly `ChaCha8Rng` via
//! [`crate::substream`]; zero wall clock, zero OS entropy, zero `SmallRng`.

use std::panic::{AssertUnwindSafe, catch_unwind};

use crate::testkit::mutate_bytes;
use arbitrary::Unstructured;
use ferraid_core::array::{ArrayStats, DiskHealth};
use ferraid_core::blockdev::{AlignedBuf, BlockDev};
use ferraid_core::checkpoints::{
    CLEAR_PHASE_PARITY_TAIL, TaskCheckpoint, TaskCheckpoints, TaskKind, compute_resume_plan,
};
use ferraid_core::config_store::{ConfigMirror, ReplicaId, read_best, read_both_slots};
use ferraid_core::disk::DiskMetrics;
use ferraid_core::disk_ref::DiskRef;
use ferraid_core::format::config_page::{
    CONFIG_MAX_SLOT_BYTES, CONFIG_MIN_BYTES, CONFIG_SLOT_STRIDE, DecodedConfigPage,
    canonical_meta_hash, inspect_config_device,
};
use ferraid_core::format::sealed::{FORMAT_VERSION, PAGE_SIZE, PageRole, SEALED_HEADER_LEN};
use ferraid_core::intent::{
    INTENT_BITMAP_BODY_LEN, IntentLog, IntentParams, REGIONS_PER_PAGE, decode_intent_bitmap_page,
    decode_intent_header_page, encode_intent_bitmap_page, encode_intent_header_page,
};
use ferraid_core::meta::{
    ARRAY_META_FORMAT_VERSION, ArrayMeta, ConfigPlacement, DEFAULT_IO_ALIGN, Guid, Hash128,
    IntentPartUuid, MemberMeta, MemberRole, MemberState, MetaPartUuid, PayloadPartUuid, PoolGuid,
    PoolName,
};
use ferraid_core::parity::{DataSlot, ParityKind};
use ferraid_proto::rpc::{
    ArrayEvent, ConfirmFlags, JobAction, LatencyHist, PlanAction, RpcErrorCode, RpcRequest,
    RpcResponse, StatusInfo, VdevStatus, WireHeader, WireRequest, WireResponse,
};
use ferraid_proto::status::{ArrayState, ArrayStatus, MemberStatus, MetadataStatus};
use rand::Rng;
use rand_chacha::ChaCha8Rng;

use crate::fuzz::Failure;
use crate::testkit::drive;
use crate::{SimDev, SimExecutor, substream};

const PAGE: u64 = PAGE_SIZE as u64;
const DEFAULT_UUID: [u8; 16] = [0xAA; 16];

crate::define_fuzz_summary! {
    /// Aggregate counters produced by [`fuzz_parsers_one`].
    pub struct ParserFuzzSummary {
        pub total_inputs: u64 => "total_inputs",
        pub sealed_page_inputs: u64 => "sealed",
        pub config_page_inputs: u64 => "config",
        pub task_checkpoints_inputs: u64 => "checkpoints",
        pub intent_log_inputs: u64 => "intent_log",
        pub array_meta_inputs: u64 => "array_meta",
        pub rpc_json_inputs: u64 => "rpc_json",
        pub config_slot_inputs: u64 => "config_slots",
    }
}

async fn write_aligned_durable(dev: &SimDev, off: u64, bytes: &[u8]) {
    assert!(bytes.len().is_multiple_of(PAGE_SIZE));
    let mut buf = AlignedBuf::new(bytes.len());
    buf.as_mut_slice().copy_from_slice(bytes);
    dev.write_at(off, &buf)
        .await
        .expect("write_aligned_durable write succeeds");
    dev.flush()
        .await
        .expect("write_aligned_durable flush succeeds");
}

async fn write_page_durable(dev: &SimDev, off: u64, page: &[u8]) {
    write_aligned_durable(dev, off, page).await;
}

fn sample_guid(seed: u8) -> Guid {
    let mut b = [0u8; 16];
    for (i, byte) in b.iter_mut().enumerate() {
        *byte = seed.wrapping_add(i as u8);
    }
    Guid(b)
}

fn sample_payload_uuid(seed: u8) -> PayloadPartUuid {
    PayloadPartUuid::try_new(sample_guid(seed)).expect("non-zero payload part uuid")
}

fn sample_meta_uuid(seed: u8) -> MetaPartUuid {
    MetaPartUuid::try_new(sample_guid(seed)).expect("non-zero meta part uuid")
}

fn sample_intent_uuid(seed: u8) -> IntentPartUuid {
    IntentPartUuid::try_new(sample_guid(seed)).expect("non-zero intent part uuid")
}

fn sample_meta() -> ArrayMeta {
    ArrayMeta {
        format_version: ARRAY_META_FORMAT_VERSION,
        config_placement: ConfigPlacement::OnDisk,
        array_guid: PoolGuid::try_new(sample_guid(0xAA)).expect("non-zero pool guid"),
        array_name: PoolName::new("tank").expect("valid pool name"),
        region_size: 16384,
        io_align: DEFAULT_IO_ALIGN,
        members: vec![
            MemberMeta::new_data(
                sample_payload_uuid(0x10),
                DataSlot::new(0).expect("valid data slot"),
                MemberState::Ok,
                1 << 20,
                Some(sample_meta_uuid(0x50)),
            ),
            MemberMeta::new_data(
                sample_payload_uuid(0x20),
                DataSlot::new(1).expect("valid data slot"),
                MemberState::Ok,
                1 << 20,
                Some(sample_meta_uuid(0x60)),
            ),
            MemberMeta::new_parity(
                sample_payload_uuid(0x30),
                ParityKind::P,
                MemberState::Ok,
                1 << 20,
                0,
                Some(sample_meta_uuid(0x70)),
                Some(sample_intent_uuid(0x80)),
            ),
        ],
    }
}

/// Return a guaranteed non-zero [`PoolGuid`] distinct from `raw`.
fn other_pool_guid(raw: [u8; 16]) -> PoolGuid {
    let mut b = raw;
    b[0] ^= 0xFF;
    if b == [0u8; 16] {
        b[1] ^= 0xFF;
    }
    PoolGuid::try_new(Guid(b)).expect("non-zero flipped pool guid")
}

/// Exercise [`compute_resume_plan`] across normal and extreme (`dirty = &[0, 1, u64::MAX]`,
/// `epoch = u64::MAX`) arguments for all member roles and states.
fn exercise_resume_plan(doc: &TaskCheckpoints) {
    let dirty = [0u64, 2, 5];
    let extreme_dirty = [0u64, 1, u64::MAX];
    for st in &doc.entries {
        let role = st.task_kind.member_role();
        for member_state in [
            MemberState::Ok,
            MemberState::Failed,
            MemberState::Clearing,
            MemberState::Syncing,
        ] {
            let _ =
                compute_resume_plan(st, role, member_state, st.parity_epoch, Some(&dirty), 16384);
            let _ = compute_resume_plan(
                st,
                role,
                member_state,
                st.parity_epoch.wrapping_add(1),
                None,
                0,
            );
        }
        let _ = compute_resume_plan(
            st,
            MemberRole::Data,
            MemberState::Failed,
            0,
            Some(&extreme_dirty),
            16384,
        );
        let _ = compute_resume_plan(
            st,
            MemberRole::Parity,
            MemberState::Syncing,
            u64::MAX,
            None,
            0,
        );
        let _ = compute_resume_plan(
            st,
            role,
            MemberState::Failed,
            u64::MAX,
            Some(&extreme_dirty),
            16384,
        );
    }
}

/// Fuzz target 1: v2 `SealedFrame` decode on raw bytes, torn half-pages across
/// all four page roles, and `Unstructured`-drawn frames stamped with valid
/// streaming XXH3-128 headers.
pub fn fuzz_sealed_page_bytes(data: &[u8]) {
    let default_pool = PoolGuid::try_new(Guid(DEFAULT_UUID)).expect("non-zero pool guid");

    // 1. Raw arbitrary-length slice across all 4 v2 frame schemas.
    let _ = DecodedConfigPage::decode_slot(data, None);
    let _ = DecodedConfigPage::decode_slot(data, Some(default_pool));
    let _ = decode_intent_header_page(data, None);
    let _ = decode_intent_bitmap_page(data, DEFAULT_UUID);
    let _ = TaskCheckpoints::decode_bytes(data);

    // 2. `Unstructured`-drawn 4096-byte aligned frame carrying valid XXH3-128 header.
    let mut u = Unstructured::new(data);
    let role_byte = u.int_in_range(0..=5u8).unwrap_or(PageRole::Config as u8);
    let role = PageRole::from_u8(role_byte).unwrap_or(PageRole::Config);
    let payload_len = u
        .int_in_range(0..=(PAGE_SIZE - SEALED_HEADER_LEN))
        .unwrap_or(0);
    let payload = structured::draw_payload_bytes(&mut u, payload_len);
    let page = structured::stamp_sealed_frame_aligned(role, &payload);

    if let Ok(cp) = DecodedConfigPage::decode_slot(&page, None) {
        let _ = DecodedConfigPage::decode_slot(&page, Some(cp.meta.array_guid));
        let other = other_pool_guid(*cp.meta.array_guid.as_bytes());
        assert!(DecodedConfigPage::decode_slot(&page, Some(other)).is_err());
    }
    let _ = decode_intent_header_page(&page, None);
    let _ = decode_intent_bitmap_page(&page, DEFAULT_UUID);

    // Unpadded version of the same frame for TaskCheckpoints.
    let unpadded = structured::stamp_sealed_frame_bytes(role, &payload);
    if let Some(decoded) = TaskCheckpoints::decode_bytes(&unpadded) {
        let reencoded = decoded.encode_bytes().expect("decoded checkpoints encode");
        assert_eq!(
            TaskCheckpoints::decode_bytes(&reencoded).as_ref(),
            Some(&decoded)
        );
    }

    // 3. Encode/decode round-trip for IntentBitmap derived from `data`.
    let sealed_bm =
        encode_intent_bitmap_page(DEFAULT_UUID, 1, data).expect("valid intent bitmap encodes");
    let (ep, bits) =
        decode_intent_bitmap_page(&sealed_bm, DEFAULT_UUID).expect("valid sealed bitmap decodes");
    assert_eq!(ep, 1);
    let cmp_len = data.len().min(bits.len());
    assert_eq!(&bits[..cmp_len], &data[..cmp_len]);

    // 4. Torn half-page check across all 4 roles (first half intact, tail zeroed or filled).
    if data.len() == PAGE_SIZE {
        let split = u.int_in_range(1..=(PAGE_SIZE - 1)).unwrap_or(PAGE_SIZE / 2);
        let mut torn = [0u8; PAGE_SIZE];
        torn[..split].copy_from_slice(&data[..split]);
        if !u.arbitrary().unwrap_or(true) {
            let fill = u.arbitrary().unwrap_or(0xA5);
            torn[split..].fill(fill);
        }
        let _ = DecodedConfigPage::decode_slot(&torn, None);
        let _ = decode_intent_header_page(&torn, None);
        let _ = decode_intent_bitmap_page(&torn, DEFAULT_UUID);
        let _ = TaskCheckpoints::decode_bytes(&torn);
    }
}

/// Fuzz target 2: `DecodedConfigPage::decode_slot`, `inspect_config_device`,
/// positive encode/decode/hash round-trip on `Unstructured`-drawn `ArrayMeta`,
/// and corrupt-higher-epoch A/B fallback invariant (including multi-page torn writes).
pub fn fuzz_config_page_bytes(data: &[u8]) {
    let default_pool = PoolGuid::try_new(Guid(DEFAULT_UUID)).expect("non-zero pool guid");

    // 1. Direct decode attempt on raw bytes.
    if let Ok(cp) = DecodedConfigPage::decode_slot(data, None) {
        assert_eq!(canonical_meta_hash(&cp.meta).ok(), Some(cp.payload_hash));
        let other = other_pool_guid(*cp.meta.array_guid.as_bytes());
        assert!(DecodedConfigPage::decode_slot(data, Some(other)).is_err());
    }

    // 2. `Unstructured`-drawn aligned frame with valid v2 header/checksum.
    let mut u = Unstructured::new(data);
    let payload_len = u
        .int_in_range(0..=(PAGE_SIZE - SEALED_HEADER_LEN))
        .unwrap_or(0);
    let payload = structured::draw_payload_bytes(&mut u, payload_len);
    let frame = structured::stamp_sealed_frame_aligned(PageRole::Config, &payload);

    if let Ok(cp) = DecodedConfigPage::decode_slot(&frame, None) {
        assert_eq!(canonical_meta_hash(&cp.meta).ok(), Some(cp.payload_hash));
        let _ = DecodedConfigPage::decode_slot(&frame, Some(cp.meta.array_guid));
        let other = other_pool_guid(*cp.meta.array_guid.as_bytes());
        assert!(DecodedConfigPage::decode_slot(&frame, Some(other)).is_err());
    }
    let _ = DecodedConfigPage::decode_slot(&frame, Some(default_pool));

    // 3. Also test a raw-buffer frame patched with valid magic/version/role/XXH3-128.
    let raw_take = data.len().min(PAGE_SIZE - SEALED_HEADER_LEN);
    let raw_frame = structured::stamp_sealed_frame_aligned(PageRole::Config, &data[..raw_take]);
    if let Ok(cp) = DecodedConfigPage::decode_slot(&raw_frame, None) {
        assert_eq!(canonical_meta_hash(&cp.meta).ok(), Some(cp.payload_hash));
    }

    // 4. Positive round-trip on a valid `Unstructured`-drawn `ArrayMeta` +
    //    corrupt higher-epoch A/B fallback invariant.
    let valid_meta = structured::draw_valid_array_meta(&mut u);
    let seqno = 1u64.saturating_add(u.int_in_range(0..=32u64).unwrap_or(0));
    let epoch = u.int_in_range(1..=1024u64).unwrap_or(1);
    let valid_slot = DecodedConfigPage::encode_slot(&valid_meta, seqno, epoch, Hash128::ZERO)
        .expect("valid_meta encodes");
    let decoded =
        DecodedConfigPage::decode_slot(valid_slot.as_slice(), Some(valid_meta.array_guid))
            .expect("valid config slot verifies");
    assert_eq!(decoded.meta, valid_meta);
    assert_eq!(decoded.seqno, seqno);
    assert_eq!(decoded.epoch, epoch);

    let corrupt_higher = structured::draw_corrupt_higher_epoch_config_page(
        &mut u,
        &valid_meta,
        seqno.saturating_add(1),
        epoch.saturating_add(1),
    );
    structured::assert_config_ab_corrupt_higher_epoch_fallback(
        &valid_meta,
        seqno,
        epoch,
        &corrupt_higher,
    );

    // 5. Drive `inspect_config_device` on a 128 KiB SimDev (slots at 0 and CONFIG_SLOT_STRIDE).
    let mut ex = SimExecutor::from_seed(0xC06F_1001);
    let dev = SimDev::new(CONFIG_MIN_BYTES, substream(0x41, "inspect-fuzz"));
    drive(&mut ex, {
        let d = dev.clone();
        async move {
            write_aligned_durable(&d, 0, &frame).await;
            write_aligned_durable(&d, CONFIG_SLOT_STRIDE, &raw_frame).await;
            let _ = inspect_config_device(&d).await;
        }
    });
}

/// Fuzz target 3: `TaskCheckpoints::decode_bytes`, positive `Unstructured`
/// round-trip (up to `MAX_CHECKPOINT_SLOTS = 258`), and `compute_resume_plan`.
pub fn fuzz_task_checkpoints_bytes(data: &[u8]) {
    if let Some(raw_decoded) = TaskCheckpoints::decode_bytes(data) {
        exercise_resume_plan(&raw_decoded);
    }

    let mut u = Unstructured::new(data);
    let payload_len = u.int_in_range(0..=512usize.min(u.len())).unwrap_or(0);
    let payload = structured::draw_payload_bytes(&mut u, payload_len);
    let frame = structured::stamp_sealed_frame_bytes(PageRole::TaskCheckpoints, &payload);

    if let Some(decoded) = TaskCheckpoints::decode_bytes(&frame) {
        let reencoded = decoded.encode_bytes().expect("decoded checkpoints encode");
        assert_eq!(
            TaskCheckpoints::decode_bytes(&reencoded).as_ref(),
            Some(&decoded)
        );
        exercise_resume_plan(&decoded);
    }

    // Positive round-trip on valid `Unstructured`-drawn `TaskCheckpoints`.
    let valid = structured::draw_valid_task_checkpoints(&mut u);
    let enc = valid.encode_bytes().expect("valid checkpoints encode");
    let roundtrip = TaskCheckpoints::decode_bytes(&enc).expect("valid checkpoints decode");
    assert_eq!(roundtrip, valid);
    exercise_resume_plan(&roundtrip);

    // Extreme cursor / epoch boundary exercise into `compute_resume_plan`.
    let mut extreme = roundtrip;
    for entry in &mut extreme.entries {
        entry.cursor_bytes = u64::MAX;
        entry.parity_epoch = u64::MAX;
    }
    exercise_resume_plan(&extreme);
}

/// Fuzz target 4: `IntentLog::open` on raw + `Unstructured`-drawn pages AND
/// corrupt-higher-epoch A/B fallback invariant.
pub fn fuzz_intent_log_bytes(data: &[u8]) {
    const WIN_PAGES: usize = 6;
    const WIN_LEN: u64 = (WIN_PAGES as u64) * PAGE;

    let _ = decode_intent_header_page(data, None);
    let _ = decode_intent_bitmap_page(data, DEFAULT_UUID);

    let mut ex = SimExecutor::from_seed(0x147E_0001);
    let dev = SimDev::new(WIN_LEN, substream(0x22, "intent-fuzz"));

    // 1. Raw page pass: lay `data` directly across the 6-page window.
    for p in 0..WIN_PAGES {
        let mut page = [0u8; PAGE_SIZE];
        let start = p * PAGE_SIZE;
        if start < data.len() {
            let take = (data.len() - start).min(PAGE_SIZE);
            page[..take].copy_from_slice(&data[start..start + take]);
        }
        let d = dev.clone();
        drive(&mut ex, async move {
            write_page_durable(&d, (p as u64) * PAGE, &page).await
        });
    }
    if let Ok(opened) = drive(&mut ex, {
        let d = dev.clone();
        async move { IntentLog::open(d).await }
    }) {
        let st = opened.stats();
        assert!(st.dirty_count <= opened.params().region_count());
        let _ = opened.was_clean_shutdown();
        let _ = opened.dirty_regions();
    }

    // 2. `Unstructured`-driven valid header + bitmap + corrupt higher-epoch A/B fallback.
    let mut u = Unstructured::new(data);
    let guid = structured::draw_nonzero_guid(&mut u).0;
    let parity_uuid = structured::draw_nonzero_guid(&mut u).0;
    let epoch = u.int_in_range(1..=1000u64).unwrap_or(2);
    let clean = u.arbitrary().unwrap_or(true);
    let region_count = u.int_in_range(1..=64u64).unwrap_or(16);
    let region_size = 4096u64 << u.int_in_range(0..=4u32).unwrap_or(0);
    let parity_epoch = u.int_in_range(0..=100u64).unwrap_or(0);
    let params =
        IntentParams::new(guid, parity_uuid, region_size, region_count).with_epoch(parity_epoch);
    let hdr_page =
        encode_intent_header_page(&params, epoch, clean).expect("valid intent header encodes");

    let bm_take = u.int_in_range(0..=64usize.min(u.len())).unwrap_or(0);
    let bm_bytes = u.bytes(bm_take).unwrap_or(&[]);
    let bm_epoch = epoch.saturating_add(1);
    let bm_page =
        encode_intent_bitmap_page(guid, bm_epoch, bm_bytes).expect("valid intent bitmap encodes");

    let corrupt_higher = structured::draw_corrupt_higher_epoch_intent_header(
        &mut u,
        &params,
        epoch.saturating_add(1),
        clean,
        WIN_LEN,
    );
    structured::assert_intent_ab_corrupt_higher_epoch_fallback(
        &params,
        clean,
        &hdr_page,
        &corrupt_higher,
        &bm_page,
        WIN_LEN,
    );

    // 3. Valid-checksum corrupt `IntentBitmap` A/B fallback + fail-closed both-corrupt check.
    let corrupt_bm = structured::draw_corrupt_higher_epoch_intent_bitmap(
        &mut u,
        guid,
        bm_epoch.saturating_add(1),
        bm_bytes,
    );
    structured::assert_intent_bitmap_ab_corrupt_higher_epoch_fallback(
        &params,
        &hdr_page,
        &bm_page,
        bm_bytes,
        &corrupt_bm,
        WIN_LEN,
    );
}

/// Fuzz target 5: `ArrayMeta` JSON deserialization + `validate()` +
/// round-trip + `canonical_meta_hash()` + `DecodedConfigPage::encode_slot()`.
pub fn fuzz_array_meta_bytes(data: &[u8]) {
    if let Ok(meta) = serde_json::from_slice::<ArrayMeta>(data) {
        if meta.validate().is_ok() {
            let _ = meta.to_layout();
            let h1 = canonical_meta_hash(&meta).expect("validated meta hashes");
            let json = serde_json::to_vec(&meta).expect("validated meta serializes");
            let roundtrip: ArrayMeta =
                serde_json::from_slice(&json).expect("serialized meta deserializes");
            assert_eq!(roundtrip, meta);
            assert_eq!(canonical_meta_hash(&roundtrip).ok(), Some(h1));
            let encoded = DecodedConfigPage::encode_slot(&meta, 1, 1, Hash128::ZERO)
                .expect("validated meta encodes");
            let decoded = DecodedConfigPage::decode_slot(encoded.as_slice(), Some(meta.array_guid))
                .expect("encoded slot verifies");
            assert_eq!(decoded.meta, meta);
            for m in &meta.members {
                let _ = m.usable_bytes;
                let _ = m.label();
            }
        }
        if let Ok(s) = std::str::from_utf8(data) {
            let _ = meta.resolve_member_spec(s);
        }
    }
    let mut u = Unstructured::new(data);
    let generated = structured::draw_valid_array_meta(&mut u);
    assert_eq!(generated.validate(), Ok(()));
    let json = serde_json::to_vec(&generated).expect("generated meta serializes");
    let rt: ArrayMeta = serde_json::from_slice(&json).expect("generated meta deserializes");
    assert_eq!(rt, generated);
    if let Ok(s) = std::str::from_utf8(data) {
        let _ = Guid::parse(s);
        let _ = Hash128::parse(s);
        let _ = generated.resolve_member_spec(s);
    }
}

/// Fuzz target 6: JSON deserialization + round-trip of control-plane RPC wire
/// envelopes (`WireHeader`, `WireRequest`, `WireResponse`, `RpcRequest`,
/// `RpcResponse`, `ArrayEvent`).
pub fn fuzz_rpc_json_bytes(data: &[u8]) {
    let _ = serde_json::from_slice::<WireHeader>(data);
    if let Ok(v) = serde_json::from_slice::<WireRequest>(data) {
        let re = serde_json::to_vec(&v).expect("WireRequest re-serializes");
        let _: WireRequest = serde_json::from_slice(&re).expect("WireRequest round-trips");
    }
    let _ = serde_json::from_slice::<WireResponse>(data);
    if let Ok(v) = serde_json::from_slice::<RpcRequest>(data) {
        let re = serde_json::to_vec(&v).expect("RpcRequest re-serializes");
        let _: RpcRequest = serde_json::from_slice(&re).expect("RpcRequest round-trips");
    }
    let _ = serde_json::from_slice::<RpcResponse>(data);
    if let Ok(v) = serde_json::from_slice::<ArrayEvent>(data) {
        let re = serde_json::to_vec(&v).expect("ArrayEvent re-serializes");
        let _: ArrayEvent = serde_json::from_slice(&re).expect("ArrayEvent round-trips");
    }
}

/// Fuzz target 7: `read_best`, `read_both_slots`, and `ConfigMirror::read_agree`
/// over 2 Disk + 1 Host 128 KiB `SimDev`s using `Unstructured`-drawn `ArrayMeta`
/// + corrupt-higher-epoch A/B fallback invariant.
pub fn fuzz_config_slots_bytes(data: &[u8]) {
    let mut ex = SimExecutor::from_seed(0xC06F_0001);
    let baseline = sample_meta();
    let baseline_guid = baseline.array_guid;

    let d0 = SimDev::new(CONFIG_MIN_BYTES, substream(0x31, "cfg-slot-d0"));
    let d1 = SimDev::new(CONFIG_MIN_BYTES, substream(0x32, "cfg-slot-d1"));
    let h0 = SimDev::new(CONFIG_MIN_BYTES, substream(0x33, "cfg-slot-h0"));

    // 1. Raw page bytes across both slots of all 3 replicas.
    for p in 0..2usize {
        let mut p0 = [0u8; PAGE_SIZE];
        let start = p * PAGE_SIZE;
        if start < data.len() {
            let take = (data.len() - start).min(PAGE_SIZE);
            p0[..take].copy_from_slice(&data[start..start + take]);
        }
        let mut p1 = p0;
        p1.reverse();
        let off = (p as u64) * CONFIG_SLOT_STRIDE;
        let d0c = d0.clone();
        let d1c = d1.clone();
        let h0c = h0.clone();
        drive(&mut ex, async move {
            write_page_durable(&d0c, off, &p0).await;
            write_page_durable(&d1c, off, &p1).await;
            write_page_durable(&h0c, off, &p0).await;
        });
    }
    let baseline_m0 = baseline.members[0].meta_part_uuid.expect("d0 meta uuid");
    let baseline_m1 = baseline.members[1].meta_part_uuid.expect("d1 meta uuid");
    drive(&mut ex, {
        let d0c = d0.clone();
        let d1c = d1.clone();
        let h0c = h0.clone();
        async move {
            let _ = read_best(&d0c, None).await;
            let _ = read_both_slots(&d1c, Some(&baseline_guid)).await;
            let _ = inspect_config_device(&d1c).await;
            let _ = ConfigMirror::read_agree(
                vec![
                    (d0c, ReplicaId::Disk(baseline_m0)),
                    (d1c, ReplicaId::Disk(baseline_m1)),
                    (h0c, ReplicaId::Host(0)),
                ],
                None,
            )
            .await;
        }
    });

    // 2. `Unstructured`-drawn valid `ArrayMeta` + corrupt higher-epoch A/B fallback.
    let mut u = Unstructured::new(data);
    let meta = structured::draw_valid_array_meta(&mut u);
    let seqno = 1u64.saturating_add(u.int_in_range(0..=32u64).unwrap_or(0));
    let epoch = u.int_in_range(1..=1000u64).unwrap_or(1);
    let hdr_guid = meta.array_guid;

    let m0 = meta.members[0]
        .meta_part_uuid
        .unwrap_or_else(|| sample_meta_uuid(0x50));
    let m1 = meta
        .members
        .get(1)
        .and_then(|m| m.meta_part_uuid)
        .unwrap_or_else(|| sample_meta_uuid(0x60));
    let slot0_buf = DecodedConfigPage::encode_slot(&meta, seqno, epoch, Hash128::ZERO)
        .expect("validated meta encodes cleanly");
    let slot0_bytes = slot0_buf.as_slice().to_vec();
    let slot1_bytes = structured::draw_corrupt_higher_epoch_config_page(
        &mut u,
        &meta,
        seqno.saturating_add(1),
        epoch.saturating_add(1),
    );
    structured::assert_config_ab_corrupt_higher_epoch_fallback(&meta, seqno, epoch, &slot1_bytes);

    drive(&mut ex, {
        let d0c = d0.clone();
        let d1c = d1.clone();
        let h0c = h0.clone();
        let expected_meta = meta.clone();
        let s0 = slot0_bytes;
        let s1 = slot1_bytes;
        async move {
            write_aligned_durable(&d0c, 0, &s0).await;
            write_aligned_durable(&d0c, CONFIG_SLOT_STRIDE, &s1).await;
            write_aligned_durable(&d1c, 0, &s1).await;
            write_aligned_durable(&d1c, CONFIG_SLOT_STRIDE, &s0).await;
            write_aligned_durable(&h0c, 0, &s0).await;
            write_aligned_durable(&h0c, CONFIG_SLOT_STRIDE, &s1).await;

            for (dev, guid_filter) in [(&d0c, Some(&hdr_guid)), (&d1c, Some(&hdr_guid))] {
                let best = read_best(dev, guid_filter)
                    .await
                    .expect("read_best ok")
                    .expect("valid slot present");
                assert_eq!(best.seqno, seqno);
                assert_eq!(best.epoch, epoch);
                assert_eq!(best.meta, expected_meta);
            }
            let slot1_valid_unfiltered = DecodedConfigPage::decode_slot(&s1, None).is_ok();
            let best_unfiltered = read_best(&d0c, None)
                .await
                .expect("read_best(None) ok")
                .expect("valid slot present");
            if slot1_valid_unfiltered {
                assert_ne!(best_unfiltered.meta.array_guid, hdr_guid);
            } else {
                assert_eq!(best_unfiltered.seqno, seqno);
                assert_eq!(best_unfiltered.epoch, epoch);
                assert_eq!(best_unfiltered.meta, expected_meta);
            }
            let mirror = ConfigMirror::read_agree(
                vec![
                    (d0c, ReplicaId::Disk(m0)),
                    (d1c, ReplicaId::Disk(m1)),
                    (h0c, ReplicaId::Host(0)),
                ],
                Some(&hdr_guid),
            )
            .await
            .expect("read_agree converges past corrupt higher-epoch slot");
            assert_eq!(mirror.seqno(), seqno);
            assert_eq!(mirror.current(), expected_meta);
        }
    });
}

pub(crate) fn panic_payload_message(payload: Box<dyn std::any::Any + Send>) -> String {
    if let Some(s) = payload.downcast_ref::<&str>() {
        (*s).to_string()
    } else if let Some(s) = payload.downcast_ref::<String>() {
        s.clone()
    } else {
        "non-string panic payload".to_string()
    }
}

pub(crate) fn rand_bytes(rng: &mut ChaCha8Rng, len: usize) -> Vec<u8> {
    let mut v = vec![0u8; len];
    rng.fill(v.as_mut_slice());
    v
}

fn run_guarded<F: FnOnce()>(seed: u64, parser: &str, round: usize, f: F) -> Result<(), Failure> {
    catch_unwind(AssertUnwindSafe(f)).map_err(|payload| {
        Failure::parsers(
            seed,
            None,
            format!(
                "parser '{parser}' panicked at round {round}: {}",
                panic_payload_message(payload)
            ),
        )
    })
}

fn sample_rpc_payloads() -> Vec<Vec<u8>> {
    let status_sample = StatusInfo {
        version: "0.1.0".into(),
        pid: 1234,
        boot_id: 99,
        uptime_ms: 42_000,
        status: ArrayStatus {
            array_name: "tank".into(),
            array_guid: sample_guid(0xAA),
            config_seqno: 1,
            state: ArrayState::Healthy,
            stats: ArrayStats::default(),
            dirty_regions: 0,
            members: vec![MemberStatus {
                guid: sample_guid(0x10),
                role: MemberRole::Data,
                state: MemberState::Ok,
                dref: DiskRef::Data(0),
                dev_path: "/dev/loop0".into(),
                health: DiskHealth::Healthy,
                size_bytes: 65536,
                metrics: DiskMetrics::default(),
                slot: 0,
                failure_reason: None,
            }],
            ops: vec![],
            recent_jobs: vec![],
            region_size: 16384,
            parity_cover: 65536,
            metadata: MetadataStatus::default(),
            read_only: false,
            intent_degraded_members: Vec::new(),
            warnings: Vec::new(),
        },
        disk_os: Vec::new(),
        vdevs: vec![VdevStatus {
            dref: DiskRef::Data(0),
            label: "data-0".into(),
            dev_id: 0,
            bdev_path: "/dev/ublkb0".into(),
            symlink_path: None,
            size_bytes: 65536,
            mounts: Vec::new(),
            guest_lat: LatencyHist::default(),
            guest_read_lat: LatencyHist::default(),
            guest_write_lat: LatencyHist::default(),
        }],
        recent_events: Vec::new(),
        last_sweep: None,
    };

    let mut out: Vec<Vec<u8>> = vec![
        RpcRequest::Ping,
        RpcRequest::Status,
        RpcRequest::Events {
            since_seq: Some(0),
            limit: Some(16),
            wait_ms: None,
        },
        RpcRequest::Scrub { verify_only: true },
        RpcRequest::Scrub { verify_only: false },
        RpcRequest::JobControl {
            op: ferraid_core::array::OpKind::Scrub,
            action: JobAction::Cancel,
        },
        RpcRequest::JobControl {
            op: ferraid_core::array::OpKind::Scrub,
            action: JobAction::Pause,
        },
        RpcRequest::Stop {
            force: false,
            timeout_ms: 30_000,
        },
        RpcRequest::PreviewPlan {
            action: PlanAction::DiskFail { disk: "d0".into() },
        },
        RpcRequest::PreviewPlan {
            action: PlanAction::DiskReplace {
                disk: "d0".into(),
                new_dev: "/dev/null".into(),
            },
        },
        RpcRequest::PreviewPlan {
            action: PlanAction::DiskReattach { disk: "p0".into() },
        },
        RpcRequest::Execute {
            action: PlanAction::DiskFail {
                disk: "data-0".into(),
            },
            expected_fingerprint: "aa".repeat(32),
            expected_seqno: 1,
            confirm: ConfirmFlags::default(),
        },
    ]
    .into_iter()
    .map(|r| serde_json::to_vec(&WireRequest::new(r)).expect("serialize wire request"))
    .collect();

    for resp in [
        RpcResponse::Pong,
        RpcResponse::Status(status_sample),
        RpcResponse::Accepted {
            job: Some(ferraid_proto::rpc::JobHandle::new(
                ferraid_core::array::OpKind::Scrub,
                99,
                2,
            )),
        },
        RpcResponse::Ok,
        RpcResponse::Error {
            code: RpcErrorCode::Internal,
            message: "boom".into(),
        },
    ] {
        out.push(serde_json::to_vec(&WireResponse::new(Some(1), resp)).expect("serialize resp"));
    }

    for req in [
        RpcRequest::TelemetryHistory {
            since_uptime_ms: None,
            limit: None,
        },
        RpcRequest::TelemetryHistory {
            since_uptime_ms: Some(10_000),
            limit: Some(60),
        },
    ] {
        out.push(serde_json::to_vec(&WireRequest::new(req)).expect("serialize wire request"));
    }
    out.push(
        serde_json::to_vec(&WireResponse::new(
            Some(1),
            RpcResponse::TelemetryHistory {
                boot_id: 99,
                samples: vec![ferraid_proto::telemetry::MetricsSample {
                    uptime_ms: 42_000,
                    dirty_regions: 2,
                    array_totals: ferraid_proto::telemetry::ArrayLiveTotals {
                        guest_read_iops: 100,
                        guest_write_iops: 50,
                        guest_read_bps: 409_600,
                        guest_write_bps: 204_800,
                        dev_read_iops: 150,
                        dev_write_iops: 100,
                        dev_read_bps: 614_400,
                        dev_write_bps: 409_600,
                        intent_writes_per_sec: 8,
                        intent_bps: 32_768,
                        write_amp_x100: Some(216),
                        guest_p50_us: Some(500),
                        guest_p99_us: Some(4_000),
                        dev_p50_us: Some(250),
                        dev_p99_us: Some(2_000),
                    },
                    disk_rates: vec![ferraid_proto::telemetry::DiskOsRates {
                        io: ferraid_proto::telemetry::DiskLiveRates {
                            read_iops: 100,
                            write_iops: 50,
                            read_bps: 409_600,
                            write_bps: 204_800,
                            read_p50_us: Some(250),
                            read_p99_us: Some(1_500),
                            write_p50_us: Some(300),
                            write_p99_us: Some(2_000),
                        },
                        intent_writes_per_sec: 8,
                        intent_bps: 32_768,
                        intent_p99_us: Some(600),
                    }],
                    vdev_rates: Vec::new(),
                }],
            },
        ))
        .expect("serialize resp"),
    );
    out
}

/// Run one seeded deterministic parser fuzz iteration across all 7 entrypoints,
/// generating both structured/mutated images and raw byte slices via
/// `ChaCha8Rng`.
pub fn fuzz_parsers_one(seed: u64, rounds_per_parser: usize) -> Result<ParserFuzzSummary, Failure> {
    let mut rng = substream(seed, "parser-fuzz");
    let mut summary = ParserFuzzSummary::default();

    let meta = sample_meta();
    let valid_meta_json = serde_json::to_vec(&meta).expect("serialize sample meta");
    let valid_config_page = DecodedConfigPage::encode_slot(&meta, 1, 7, Hash128::ZERO)
        .expect("encode sample config slot")
        .as_slice()
        .to_vec();
    let valid_checkpoints = TaskCheckpoints {
        array_guid: meta.array_guid,
        entries: vec![TaskCheckpoint {
            task_kind: TaskKind::RebuildParity,
            clean_pause: true,
            phase: 0,
            old_part_uuid: sample_payload_uuid(0x30),
            new_part_uuid: sample_payload_uuid(0x31),
            new_meta_part_uuid: Some(sample_meta_uuid(0x71)),
            new_intent_part_uuid: Some(sample_intent_uuid(0x81)),
            cursor_bytes: 42 * 4096,
            parity_epoch: 3,
        }],
    };
    let valid_checkpoints_bytes = valid_checkpoints
        .encode_bytes()
        .expect("encode sample checkpoints");
    let rpc_samples = sample_rpc_payloads();

    let valid_intent_params = IntentParams::new(DEFAULT_UUID, [0x77; 16], 4096, 64);
    let valid_intent_page =
        encode_intent_header_page(&valid_intent_params, 2, true).expect("encode intent header");
    let valid_intent_bm_page =
        encode_intent_bitmap_page(DEFAULT_UUID, 2, &[0x5A; 16]).expect("encode intent bitmap");
    let sealed_baselines: [&[u8]; 4] = [
        valid_config_page.as_slice(),
        valid_intent_page.as_slice(),
        valid_intent_bm_page.as_slice(),
        valid_checkpoints_bytes.as_slice(),
    ];

    // Per-arm seed-derived phase offsets ensure sub-arm selectors (whose modulus
    // exceeds the per-arm hit count at `rounds_per_parser = 16`) cover all arms
    // uniformly across seeds while remaining strictly stratified within a seed.
    let sealed_len_phase = rng.random_range(0..5usize);
    let rb_mut_phase = rng.random_range(0..7usize);
    let intent_rc_phase = rng.random_range(0..5usize);
    let intent_rs_phase = rng.random_range(0..3usize);
    let meta_len_phase = rng.random_range(0..5usize);

    for round in 0..rounds_per_parser {
        // 1. SealedFrame across all 4 v2 schemas (incl. torn half-pages on all 4 roles).
        // `sub4 = round / 4` advances 0, 1, 2, 3 within each `round % 4` arm so all 4
        // baselines are exercised in arms 0, 2, and 3 even at `rounds_per_parser = 16`.
        let sub4 = round / 4;
        let base = sealed_baselines[sub4 % sealed_baselines.len()];
        let sealed_buf = match round % 4 {
            0 => mutate_bytes(base, &mut rng),
            1 => {
                let len = match sub4.wrapping_add(sealed_len_phase) % 5 {
                    0 => 0,
                    1 => PAGE_SIZE - 1,
                    2 => PAGE_SIZE,
                    3 => PAGE_SIZE + 1,
                    _ => rng.random_range(0..=PAGE_SIZE + 512),
                };
                rand_bytes(&mut rng, len)
            }
            2 => {
                let mut p = base.to_vec();
                if p.len() > 1 {
                    let split = rng.random_range(1..p.len());
                    if rng.random_bool(0.5) {
                        p[split..].fill(0);
                    } else {
                        rng.fill(&mut p[split..]);
                    }
                }
                p
            }
            _ => {
                let mut p = base.to_vec();
                if rng.random_bool(0.5) && !p.is_empty() {
                    let flips = rng.random_range(1..=8usize);
                    for _ in 0..flips {
                        let pos = rng.random_range(0..p.len());
                        let bit = rng.random_range(0..8u32);
                        p[pos] ^= 1u8 << bit;
                    }
                } else {
                    let len = if rng.random_bool(0.5) {
                        rng.random_range(0..PAGE_SIZE)
                    } else {
                        rng.random_range((PAGE_SIZE + 1)..=(PAGE_SIZE * 2))
                    };
                    p.resize(len, rng.random());
                }
                p
            }
        };
        run_guarded(seed, "sealed_page", round, || {
            fuzz_sealed_page_bytes(&sealed_buf)
        })?;
        summary.sealed_page_inputs += 1;
        summary.total_inputs += 1;

        // 2. DecodedConfigPage + inspect_config_device
        let cfg_buf = match round % 3 {
            0 => mutate_bytes(&valid_config_page, &mut rng),
            1 => {
                let mut c = valid_config_page.clone();
                let idx = rng.random_range(0..c.len());
                c[idx] ^= rng.random_range(1..=u8::MAX);
                c
            }
            _ => {
                let len = rng.random_range(0..=PAGE_SIZE);
                rand_bytes(&mut rng, len)
            }
        };
        run_guarded(seed, "config_page", round, || {
            fuzz_config_page_bytes(&cfg_buf)
        })?;
        summary.config_page_inputs += 1;
        summary.total_inputs += 1;

        // 3. TaskCheckpoints (raw + valid-checksum header/payload mutations)
        let tc_buf = match round % 4 {
            0 => mutate_bytes(&valid_checkpoints_bytes, &mut rng),
            1 => {
                let mut r = valid_checkpoints_bytes.clone();
                let off = rng.random_range(0..r.len());
                r[off] = rng.random();
                r
            }
            2 => {
                let mut payload = valid_checkpoints_bytes[SEALED_HEADER_LEN..].to_vec();
                match sub4.wrapping_add(rb_mut_phase) % 7 {
                    0 => {
                        let mut f = structured::stamp_sealed_frame_bytes(
                            PageRole::TaskCheckpoints,
                            &payload,
                        );
                        f[0..8].copy_from_slice(b"BADMAGIC");
                        f
                    }
                    1 => {
                        let mut f = structured::stamp_sealed_frame_bytes(
                            PageRole::TaskCheckpoints,
                            &payload,
                        );
                        f[8..10].copy_from_slice(&(FORMAT_VERSION + 1).to_le_bytes());
                        f
                    }
                    2 => structured::stamp_sealed_frame_bytes(PageRole::Config, &payload),
                    3 => {
                        // Flip a byte inside the CBOR payload and re-sign frame.
                        if !payload.is_empty() {
                            let idx = rng.random_range(0..payload.len());
                            payload[idx] ^= rng.random_range(1..=u8::MAX);
                        }
                        structured::stamp_sealed_frame_bytes(PageRole::TaskCheckpoints, &payload)
                    }
                    4 => {
                        // Trailing garbage byte after valid CBOR.
                        payload.push(0x00);
                        structured::stamp_sealed_frame_bytes(PageRole::TaskCheckpoints, &payload)
                    }
                    5 => {
                        // Empty payload.
                        structured::stamp_sealed_frame_bytes(PageRole::TaskCheckpoints, &[])
                    }
                    _ => {
                        // Truncated CBOR payload.
                        let cut = payload.len().saturating_sub(1);
                        structured::stamp_sealed_frame_bytes(
                            PageRole::TaskCheckpoints,
                            &payload[..cut],
                        )
                    }
                }
            }
            _ => {
                let len = rng.random_range(0..=512usize);
                rand_bytes(&mut rng, len)
            }
        };
        run_guarded(seed, "task_checkpoints", round, || {
            fuzz_task_checkpoints_bytes(&tc_buf)
        })?;
        summary.task_checkpoints_inputs += 1;
        summary.total_inputs += 1;

        // 4. IntentLog (hostile sealed header + hostile sealed bitmap + raw mutations)
        let intent_buf = match round % 4 {
            0 => {
                let rc: u64 = match sub4.wrapping_add(intent_rc_phase) % 5 {
                    0 => 0,
                    1 => 2 * REGIONS_PER_PAGE,
                    2 => 2 * REGIONS_PER_PAGE + 1,
                    3 => u64::MAX,
                    _ => rng.random(),
                };
                let rs: u64 = match sub4.wrapping_add(intent_rs_phase) % 3 {
                    0 => 0,
                    1 => 12288, // non-power-of-two
                    _ => rng.random(),
                };
                let ep = if sub4.is_multiple_of(2) { 0u64 } else { 2u64 };
                structured::encode_raw_intent_header_cbor(
                    DEFAULT_UUID,
                    [0x77; 16],
                    ep,
                    rc,
                    rs,
                    0,
                    true,
                )
                .to_vec()
            }
            1 => mutate_bytes(&valid_intent_page, &mut rng),
            2 => {
                // Valid header + valid-checksum corrupt bitmap page in slots 2..3.
                let mut bm_body = [0u8; INTENT_BITMAP_BODY_LEN];
                bm_body[0..16].copy_from_slice(&DEFAULT_UUID);
                bm_body[16..24].copy_from_slice(&2u64.to_le_bytes());
                bm_body[24..40].copy_from_slice(&[0x5A; 16]);
                let corrupt_bm = match sub4 % 4 {
                    0 => structured::stamp_sealed_frame_aligned(PageRole::IntentHeader, &bm_body),
                    1 => {
                        let mut p = structured::stamp_sealed_frame_aligned(
                            PageRole::IntentBitmap,
                            &bm_body,
                        );
                        p[8..10].copy_from_slice(&(FORMAT_VERSION + 1).to_le_bytes());
                        p
                    }
                    2 => {
                        bm_body[16..24].copy_from_slice(&0u64.to_le_bytes());
                        structured::stamp_sealed_frame_aligned(PageRole::IntentBitmap, &bm_body)
                    }
                    _ => {
                        bm_body[0] ^= 0xFF;
                        structured::stamp_sealed_frame_aligned(PageRole::IntentBitmap, &bm_body)
                    }
                };
                let mut win = Vec::with_capacity(4 * PAGE_SIZE);
                win.extend_from_slice(&valid_intent_page);
                win.extend_from_slice(&[0u8; PAGE_SIZE]);
                win.extend_from_slice(&corrupt_bm);
                win.extend_from_slice(&valid_intent_bm_page);
                win
            }
            _ => {
                let len = rng.random_range(0..=2 * PAGE_SIZE);
                rand_bytes(&mut rng, len)
            }
        };
        run_guarded(seed, "intent_log", round, || {
            fuzz_intent_log_bytes(&intent_buf)
        })?;
        summary.intent_log_inputs += 1;
        summary.total_inputs += 1;

        // 5. ArrayMeta JSON + Guid::parse + resolve_member_spec (Unicode & {0,31,32,36} & 500-deep)
        let meta_buf = match round % 5 {
            0 => mutate_bytes(&valid_meta_json, &mut rng),
            1 => {
                let len = rng.random_range(0..=512usize);
                rand_bytes(&mut rng, len)
            }
            2 => {
                let depth = rng.random_range(1..=500usize);
                if rng.random_bool(0.5) {
                    format!("{}{}", "{\"a\":".repeat(depth), "0}".repeat(depth)).into_bytes()
                } else {
                    format!("{}{}", "[".repeat(depth), "]".repeat(depth)).into_bytes()
                }
            }
            3 => {
                let sub5 = round / 5;
                let len = match sub5.wrapping_add(meta_len_phase) % 5 {
                    0 => 0,
                    1 => 31,
                    2 => 32,
                    3 => 36,
                    _ => rng.random_range(1..=128usize),
                };
                let s: String = (0..len)
                    .map(|_| {
                        let c: u8 = rng.random_range(0..80);
                        match c {
                            0..=9 => (b'0' + c) as char,
                            10..=15 => (b'a' + (c - 10)) as char,
                            16..=21 => (b'A' + (c - 16)) as char,
                            22..=25 => '-',
                            26..=27 => 'é',
                            28..=29 => '🦀',
                            _ => (b'!' + (c % 90)) as char,
                        }
                    })
                    .collect();
                s.into_bytes()
            }
            _ => {
                if rng.random_bool(0.5) {
                    let mut v = valid_meta_json.clone();
                    let extra = rng.random_range(1..=32usize);
                    for _ in 0..extra {
                        v.push(rng.random());
                    }
                    v
                } else {
                    let cut = rng.random_range(0..valid_meta_json.len());
                    valid_meta_json[..cut].to_vec()
                }
            }
        };
        run_guarded(seed, "array_meta", round, || {
            fuzz_array_meta_bytes(&meta_buf)
        })?;
        summary.array_meta_inputs += 1;
        summary.total_inputs += 1;

        // 6. RPC JSON
        let rpc_buf = match round % 3 {
            0 => {
                let sample = &rpc_samples[rng.random_range(0..rpc_samples.len())];
                mutate_bytes(sample, &mut rng)
            }
            1 => {
                let len = rng.random_range(0..=512usize);
                rand_bytes(&mut rng, len)
            }
            _ => {
                let mut v = rpc_samples[rng.random_range(0..rpc_samples.len())].clone();
                v.extend_from_slice(&[0xFF, 0x00, b'}']);
                v
            }
        };
        run_guarded(seed, "rpc_json", round, || fuzz_rpc_json_bytes(&rpc_buf))?;
        summary.rpc_json_inputs += 1;
        summary.total_inputs += 1;

        // 7. Config slots (ConfigMirror::read_agree + read_best + valid-header mutations)
        let slot_buf = match round % 3 {
            0 => mutate_bytes(&valid_config_page, &mut rng),
            1 => {
                let mutated = mutate_bytes(&valid_config_page, &mut rng);
                let payload_start = SEALED_HEADER_LEN.min(mutated.len());
                let payload_end = mutated.len().min(PAGE_SIZE);
                structured::stamp_sealed_frame_aligned(
                    PageRole::Config,
                    &mutated[payload_start..payload_end],
                )
            }
            _ => {
                let len = rng.random_range(0..=PAGE_SIZE + 128);
                rand_bytes(&mut rng, len)
            }
        };
        run_guarded(seed, "config_slots", round, || {
            fuzz_config_slots_bytes(&slot_buf)
        })?;
        summary.config_slot_inputs += 1;
        summary.total_inputs += 1;
    }

    Ok(summary)
}

/// Emit compact, deterministic curated seed files for all 11 host-native
/// libFuzzer targets (`fuzz_sealed_page`, `fuzz_config_page`,
/// `fuzz_task_checkpoints`, `fuzz_intent_log`, `fuzz_array_meta`, `fuzz_rpc_json`,
/// `fuzz_config_slots`, `fuzz_parity`, `fuzz_config_2pc`,
/// `fuzz_sync_reentrant`, `fuzz_array_core`) under `out_dir/<target>/corpus/`.
pub fn emit_host_seeds(out_dir: &std::path::Path) -> std::io::Result<usize> {
    let mut total = 0usize;
    let write_seed = |target: &str, name: &str, bytes: &[u8], total: &mut usize| {
        let dir = out_dir.join(target).join("corpus");
        std::fs::create_dir_all(&dir)?;
        std::fs::write(dir.join(name), bytes)?;
        *total += 1;
        Ok::<(), std::io::Error>(())
    };

    let meta = sample_meta();
    let meta_json = serde_json::to_vec(&meta).expect("sample_meta serializes");
    let cfg_page = DecodedConfigPage::encode_slot(&meta, 1, 1, Hash128::ZERO)
        .expect("sample_meta encodes")
        .as_slice()
        .to_vec();
    let cp_rebuild_page = TaskCheckpoints {
        array_guid: meta.array_guid,
        entries: vec![TaskCheckpoint {
            task_kind: TaskKind::RebuildData,
            clean_pause: false,
            phase: 0,
            old_part_uuid: meta.members[0].part_uuid,
            new_part_uuid: sample_payload_uuid(0x77),
            new_meta_part_uuid: Some(sample_meta_uuid(0x88)),
            new_intent_part_uuid: None,
            cursor_bytes: 2 * 4096,
            parity_epoch: 0,
        }],
    }
    .encode_bytes()
    .expect("sample rebuild checkpoints encode");
    let cp_sync_clear_page = TaskCheckpoints {
        array_guid: meta.array_guid,
        entries: vec![
            TaskCheckpoint {
                task_kind: TaskKind::SyncParity,
                clean_pause: true,
                phase: 0,
                old_part_uuid: meta.members[2].part_uuid,
                new_part_uuid: meta.members[2].part_uuid,
                new_meta_part_uuid: meta.members[2].meta_part_uuid,
                new_intent_part_uuid: meta.members[2].intent_part_uuid(),
                cursor_bytes: 4 * 4096,
                parity_epoch: 0,
            },
            TaskCheckpoint {
                task_kind: TaskKind::ClearData,
                clean_pause: false,
                phase: CLEAR_PHASE_PARITY_TAIL,
                old_part_uuid: meta.members[1].part_uuid,
                new_part_uuid: meta.members[1].part_uuid,
                new_meta_part_uuid: meta.members[1].meta_part_uuid,
                new_intent_part_uuid: None,
                cursor_bytes: 8 * 4096,
                parity_epoch: 0,
            },
        ],
    }
    .encode_bytes()
    .expect("sample sync/clear checkpoints encode");
    let ih_params = IntentParams::new(
        *meta.array_guid.as_bytes(),
        *meta.members[1].part_uuid.as_bytes(),
        16384,
        16,
    );
    let ih_page = encode_intent_header_page(&ih_params, 1, true).expect("encode intent header");
    let bm_page = encode_intent_bitmap_page(*meta.array_guid.as_bytes(), 2, &[0x01, 0x04, 0xFF])
        .expect("encode intent bitmap");

    // 1. fuzz_sealed_page
    write_seed("fuzz_sealed_page", "seed_config", &cfg_page, &mut total)?;
    write_seed(
        "fuzz_sealed_page",
        "seed_rebuild",
        &cp_rebuild_page,
        &mut total,
    )?;
    write_seed("fuzz_sealed_page", "seed_intent_hdr", &ih_page, &mut total)?;
    write_seed("fuzz_sealed_page", "seed_intent_bm", &bm_page, &mut total)?;
    write_seed("fuzz_sealed_page", "seed_empty", &[], &mut total)?;

    // 2. fuzz_config_page
    write_seed("fuzz_config_page", "seed_valid", &cfg_page, &mut total)?;
    let cfg_payload_len = u32::from_le_bytes(cfg_page[12..16].try_into().unwrap()) as usize;
    let cfg_payload = &cfg_page[SEALED_HEADER_LEN..SEALED_HEADER_LEN + cfg_payload_len];
    let mut cfg_structured = Vec::with_capacity(2 + cfg_payload.len());
    cfg_structured.push(0x00); // placeholder byte
    cfg_structured.extend_from_slice(cfg_payload);
    write_seed(
        "fuzz_config_page",
        "seed_structured",
        &cfg_structured,
        &mut total,
    )?;
    write_seed(
        "fuzz_config_page",
        "seed_compact",
        &[1, 2, 3, 4, 5, 6, 7, 8],
        &mut total,
    )?;
    write_seed("fuzz_config_page", "seed_empty", &[], &mut total)?;

    // 3. fuzz_task_checkpoints
    write_seed(
        "fuzz_task_checkpoints",
        "seed_valid_rebuild",
        &cp_rebuild_page,
        &mut total,
    )?;
    write_seed(
        "fuzz_task_checkpoints",
        "seed_valid_sync_clear",
        &cp_sync_clear_page,
        &mut total,
    )?;
    write_seed(
        "fuzz_task_checkpoints",
        "seed_compact",
        &[0, 1, 2, 3, 4, 5, 6, 7],
        &mut total,
    )?;
    write_seed("fuzz_task_checkpoints", "seed_empty", &[], &mut total)?;

    // 4. fuzz_intent_log
    write_seed("fuzz_intent_log", "seed_header", &ih_page, &mut total)?;
    write_seed("fuzz_intent_log", "seed_bitmap", &bm_page, &mut total)?;
    write_seed("fuzz_intent_log", "seed_empty", &[], &mut total)?;

    // 5. fuzz_array_meta (valid JSON, empty/{0,31,32,36}-byte strings, Unicode, 500-deep JSON)
    write_seed("fuzz_array_meta", "seed_valid_json", &meta_json, &mut total)?;
    write_seed("fuzz_array_meta", "seed_empty_obj", b"{}", &mut total)?;
    write_seed("fuzz_array_meta", "seed_empty", &[], &mut total)?;
    write_seed(
        "fuzz_array_meta",
        "seed_len31",
        b"0102030405060708090a0b0c0d0e0f1",
        &mut total,
    )?;
    write_seed(
        "fuzz_array_meta",
        "seed_len32",
        b"0102030405060708090a0b0c0d0e0f10",
        &mut total,
    )?;
    write_seed(
        "fuzz_array_meta",
        "seed_uuid",
        b"01020304-0506-0708-090a-0b0c0d0e0f10",
        &mut total,
    )?;
    write_seed(
        "fuzz_array_meta",
        "seed_unicode",
        "é🦀-data-0-01020304-é🦀".as_bytes(),
        &mut total,
    )?;
    let deep_arr = format!("{}{}", "[".repeat(500), "]".repeat(500));
    write_seed(
        "fuzz_array_meta",
        "seed_deep_array",
        deep_arr.as_bytes(),
        &mut total,
    )?;
    let deep_obj = format!("{}{}", "{\"a\":".repeat(500), "0}".repeat(500));
    write_seed(
        "fuzz_array_meta",
        "seed_deep_object",
        deep_obj.as_bytes(),
        &mut total,
    )?;

    // 6. fuzz_rpc_json
    for (i, payload) in sample_rpc_payloads().into_iter().enumerate() {
        write_seed(
            "fuzz_rpc_json",
            &format!("seed_rpc_{i:02}.json"),
            &payload,
            &mut total,
        )?;
    }

    // 7. fuzz_config_slots
    write_seed("fuzz_config_slots", "seed_page", &cfg_page, &mut total)?;
    write_seed("fuzz_config_slots", "seed_empty", &[], &mut total)?;

    // 8. fuzz_parity (compact Unstructured seeds aligned at byte 0)
    write_seed(
        "fuzz_parity",
        "seed_zero_len",
        &[0, 0, 0, 0, 0, 0],
        &mut total,
    )?;
    // style=1 (dense), n=3 (slots 0..=2), dense=true (odd), subset=6 ([P,Q,R]), boundary=len[22]=512
    write_seed(
        "fuzz_parity",
        "seed_pqr_dense",
        &[1, 2, 1, 6, 1, 22, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31],
        &mut total,
    )?;
    // style=5 (word-boundary), pick=0xFF (all 8 boundary slots), extra=0, subset=6 ([P,Q,R]), boundary=len[14]=64
    write_seed(
        "fuzz_parity",
        "seed_word_boundary",
        &[5, 0xFF, 0, 6, 1, 14, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
        &mut total,
    )?;
    // style=9 (wide), n_mode=0 (255), start=0 (0..=254), subset=6 ([P,Q,R]), boundary=len[24]=1024
    write_seed(
        "fuzz_parity",
        "seed_wide_255",
        &[9, 0, 0, 6, 1, 24, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12],
        &mut total,
    )?;

    // 9. fuzz_config_2pc
    write_seed(
        "fuzz_config_2pc",
        "seed_ondisk",
        &[0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 2, 1, 3, 5],
        &mut total,
    )?;
    write_seed(
        "fuzz_config_2pc",
        "seed_host",
        &[1, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 1, 2, 3, 5, 5],
        &mut total,
    )?;

    // 10. fuzz_sync_reentrant
    write_seed(
        "fuzz_sync_reentrant",
        "seed_contend",
        &[1, 2, 3, 4, 5, 6, 7, 8, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
        &mut total,
    )?;
    write_seed(
        "fuzz_sync_reentrant",
        "seed_mixed",
        &[
            0xAA, 0x55, 0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 3, 4, 2, 1, 0, 2, 3, 1,
        ],
        &mut total,
    )?;

    // 11. fuzz_array_core
    write_seed(
        "fuzz_array_core",
        "seed_ondisk",
        &[1, 2, 3, 4, 5, 6, 7, 8, 0, 0, 0, 1, 2, 3, 5, 7, 8, 5, 0],
        &mut total,
    )?;
    write_seed(
        "fuzz_array_core",
        "seed_external",
        &[9, 8, 7, 6, 5, 4, 3, 2, 1, 1, 1, 0, 1, 3, 4, 6, 7, 5, 0],
        &mut total,
    )?;

    Ok(total)
}

// ============================================================================
// F6 / F-12b: `arbitrary::Unstructured` structured parser fuzz helpers and
// `AbSlot::open` corrupt-higher-epoch fallback invariant verifiers
// ============================================================================

/// Structured `arbitrary::Unstructured` generators and positive/differential
/// invariant helpers for upgrading all 7 parser targets to v2 `SealedFrame` +
/// `ciborium` CBOR.
pub mod structured {
    use arbitrary::Unstructured;
    use ferraid_core::blockdev::BlockDev;
    use ferraid_core::checkpoints::{
        CLEAR_PHASE_PARITY_TAIL, CLEAR_PHASE_PAYLOAD, MAX_CHECKPOINT_SLOTS, TaskCheckpoint,
        TaskCheckpoints, TaskKind,
    };
    use ferraid_core::config_store::read_best;
    use ferraid_core::format::config_page::{
        CONFIG_MIN_BYTES, CONFIG_SLOT_STRIDE, DecodedConfigPage,
    };
    use ferraid_core::format::sealed::{
        FORMAT_MAGIC, FORMAT_VERSION, PAGE_SIZE, PageRole, SEALED_HEADER_LEN,
    };
    use ferraid_core::intent::{
        INTENT_BITMAP_BODY_LEN, IntentLog, IntentParams, encode_intent_header_page,
    };
    use ferraid_core::meta::{
        ARRAY_META_FORMAT_VERSION, ArrayMeta, ConfigPlacement, Guid, Hash128, IntentPartUuid,
        MemberMeta, MemberState, MetaPartUuid, PayloadPartUuid, PoolGuid, PoolName,
    };
    use ferraid_core::parity::{DataSlot, ParityKind};
    use xxhash_rust::xxh3::Xxh3;

    use super::{PAGE, write_aligned_durable, write_page_durable};
    use crate::testkit::drive;
    use crate::{SimDev, SimExecutor, substream};

    /// Compute the v2 streaming XXH3-128 checksum over `header[0..16] || payload`.
    pub fn compute_frame_checksum(header_prefix: &[u8], payload: &[u8]) -> [u8; 16] {
        debug_assert_eq!(header_prefix.len(), 16);
        let mut hasher = Xxh3::new();
        hasher.update(header_prefix);
        hasher.update(payload);
        hasher.digest128().to_le_bytes()
    }

    /// Write a v2 `SealedHeader` for `(role, payload.len())` into `frame[..32]`,
    /// hashing `frame[0..16]` then `payload`.
    pub fn stamp_sealed_frame_header(frame: &mut [u8], role: PageRole, payload: &[u8]) {
        assert!(frame.len() >= SEALED_HEADER_LEN + payload.len());
        frame[0..8].copy_from_slice(&FORMAT_MAGIC);
        frame[8..10].copy_from_slice(&FORMAT_VERSION.to_le_bytes());
        frame[10] = role as u8;
        frame[11] = 0;
        frame[12..16].copy_from_slice(&(payload.len() as u32).to_le_bytes());
        let csum = compute_frame_checksum(&frame[..16], payload);
        frame[16..32].copy_from_slice(&csum);
    }

    /// Stamp a validly-signed unpadded v2 `SealedFrame` (`32 + payload.len()` bytes).
    pub fn stamp_sealed_frame_bytes(role: PageRole, payload: &[u8]) -> Vec<u8> {
        let mut buf = vec![0u8; SEALED_HEADER_LEN + payload.len()];
        buf[SEALED_HEADER_LEN..].copy_from_slice(payload);
        stamp_sealed_frame_header(&mut buf, role, payload);
        buf
    }

    /// Stamp a validly-signed 4 KiB-aligned, zero-padded v2 `SealedFrame`.
    pub fn stamp_sealed_frame_aligned(role: PageRole, payload: &[u8]) -> Vec<u8> {
        let total = SEALED_HEADER_LEN + payload.len();
        let aligned = total.next_multiple_of(PAGE_SIZE);
        let mut buf = vec![0u8; aligned];
        buf[SEALED_HEADER_LEN..total].copy_from_slice(payload);
        stamp_sealed_frame_header(&mut buf, role, payload);
        buf
    }

    /// Draw `len` payload bytes from `u` without exhausting entropy on large
    /// buffers (supports raw prefix, repeated pattern, and sparse patches).
    pub fn draw_payload_bytes(u: &mut Unstructured<'_>, len: usize) -> Vec<u8> {
        let mut out = vec![0u8; len];
        if len == 0 {
            return out;
        }
        let mode = u.int_in_range(0..=2u8).unwrap_or(0);
        match mode {
            0 => {
                let take = u.int_in_range(0..=len.min(u.len())).unwrap_or(0);
                if let Ok(raw) = u.bytes(take) {
                    out[..take].copy_from_slice(raw);
                }
            }
            1 => {
                let fill: u8 = u.arbitrary().unwrap_or(0);
                out.fill(fill);
                let patches = u.int_in_range(0..=16usize).unwrap_or(0);
                for _ in 0..patches {
                    let off = u.int_in_range(0..=(len - 1)).unwrap_or(0);
                    out[off] = u.arbitrary().unwrap_or(0);
                }
            }
            _ => {
                let prefix_len = u.int_in_range(0..=len.min(256).min(u.len())).unwrap_or(0);
                if let Ok(raw) = u.bytes(prefix_len) {
                    out[..prefix_len].copy_from_slice(raw);
                }
                let patches = u.int_in_range(0..=8usize).unwrap_or(0);
                for _ in 0..patches {
                    let off = u.int_in_range(0..=(len - 1)).unwrap_or(0);
                    out[off] = u.arbitrary().unwrap_or(0xFF);
                }
            }
        }
        out
    }

    fn cbor_head(out: &mut Vec<u8>, major: u8, val: u64) {
        let prefix = major << 5;
        if val < 24 {
            out.push(prefix | (val as u8));
        } else if val <= u8::MAX as u64 {
            out.push(prefix | 24);
            out.push(val as u8);
        } else if val <= u16::MAX as u64 {
            out.push(prefix | 25);
            out.extend_from_slice(&(val as u16).to_be_bytes());
        } else if val <= u32::MAX as u64 {
            out.push(prefix | 26);
            out.extend_from_slice(&(val as u32).to_be_bytes());
        } else {
            out.push(prefix | 27);
            out.extend_from_slice(&val.to_be_bytes());
        }
    }

    fn cbor_text(out: &mut Vec<u8>, s: &str) {
        cbor_head(out, 3, s.len() as u64);
        out.extend_from_slice(s.as_bytes());
    }

    /// Encode an arbitrary (possibly semantically invalid) `IntentHeader` CBOR
    /// payload inside a validly-signed 4 KiB v2 `SealedFrame`.
    pub fn encode_raw_intent_header_cbor(
        array_guid: [u8; 16],
        parity_part_uuid: [u8; 16],
        epoch: u64,
        region_count: u64,
        region_size: u64,
        parity_epoch: u64,
        clean_shutdown: bool,
    ) -> [u8; PAGE_SIZE] {
        let mut cbor = Vec::with_capacity(144);
        cbor_head(&mut cbor, 5, 7); // map(7)
        cbor_text(&mut cbor, "array_guid");
        cbor_head(&mut cbor, 2, 16);
        cbor.extend_from_slice(&array_guid);
        cbor_text(&mut cbor, "parity_part_uuid");
        cbor_head(&mut cbor, 2, 16);
        cbor.extend_from_slice(&parity_part_uuid);
        cbor_text(&mut cbor, "epoch");
        cbor_head(&mut cbor, 0, epoch);
        cbor_text(&mut cbor, "region_count");
        cbor_head(&mut cbor, 0, region_count);
        cbor_text(&mut cbor, "region_size");
        cbor_head(&mut cbor, 0, region_size);
        cbor_text(&mut cbor, "parity_epoch");
        cbor_head(&mut cbor, 0, parity_epoch);
        cbor_text(&mut cbor, "clean_shutdown");
        cbor.push(if clean_shutdown { 0xF5 } else { 0xF4 });

        let frame = stamp_sealed_frame_aligned(PageRole::IntentHeader, &cbor);
        let mut page = [0u8; PAGE_SIZE];
        page.copy_from_slice(&frame);
        page
    }

    /// Draw a non-zero [`Guid`] from `u` (forces byte 0 non-zero if all zeros).
    pub fn draw_nonzero_guid(u: &mut Unstructured<'_>) -> Guid {
        let mut raw = [0u8; 16];
        for b in &mut raw {
            *b = u.arbitrary().unwrap_or(0);
        }
        if raw == [0u8; 16] {
            raw[0] = 1;
        }
        Guid(raw)
    }

    /// Draw a guaranteed-valid [`ArrayMeta`] from `u` covering `OnDisk`/`Host`
    /// placements, `1..=6` data + `1..=3` parity members, `512`/`4096`
    /// `io_align`, and unique non-zero member GUIDs.
    pub fn draw_valid_array_meta(u: &mut Unstructured<'_>) -> ArrayMeta {
        let placement = if u.arbitrary().unwrap_or(true) {
            ConfigPlacement::OnDisk
        } else {
            ConfigPlacement::Host
        };
        let io_align = if u.arbitrary().unwrap_or(false) {
            4096u32
        } else {
            512u32
        };
        let step_bytes = *[4096u64, 8192, 16384, 65536]
            .get(u.int_in_range(0..=3usize).unwrap_or(0))
            .unwrap();
        let region_mult = *[1u64, 4, 8, 16]
            .get(u.int_in_range(0..=3usize).unwrap_or(1))
            .unwrap();
        let region_size = step_bytes * region_mult;

        let n_data = u.int_in_range(1..=6usize).unwrap_or(2);
        let n_parity = u.int_in_range(1..=3usize).unwrap_or(1);

        let name_len = u.int_in_range(1..=24usize).unwrap_or(4);
        let mut name = String::with_capacity(name_len);
        for i in 0..name_len {
            let idx = u.int_in_range(0..=35usize).unwrap_or(i % 26);
            let ch = if idx < 26 {
                (b'a' + idx as u8) as char
            } else {
                (b'0' + (idx - 26) as u8) as char
            };
            name.push(ch);
        }
        let array_name = PoolName::new(name).expect("alphanumeric pool name is valid");

        // Deterministic collision-free GUID allocator anchored on fuzzer seed byte.
        let base_tag: u8 = u.arbitrary().unwrap_or(1).max(1);
        let mut counter = 1u64;
        let mut next_guid = || -> Guid {
            let mut b = [0u8; 16];
            b[0] = base_tag;
            b[8..16].copy_from_slice(&counter.to_le_bytes());
            counter += 1;
            Guid(b)
        };
        let array_guid = PoolGuid::try_new(next_guid()).expect("non-zero pool guid");

        let mut members = Vec::with_capacity(n_data + n_parity);
        let mut max_data_usable = 0u64;
        for i in 0..n_data {
            let blocks = u.int_in_range(1..=16u64).unwrap_or(4);
            let usable_bytes = blocks * step_bytes;
            max_data_usable = max_data_usable.max(usable_bytes);
            let state = match u.int_in_range(0..=5u8).unwrap_or(0) {
                0 => MemberState::Failed,
                1 if i > 0 => MemberState::Clearing,
                _ => MemberState::Ok,
            };
            let meta_uuid = match placement {
                ConfigPlacement::OnDisk if u.arbitrary().unwrap_or(true) => {
                    Some(MetaPartUuid::try_new(next_guid()).expect("non-zero meta uuid"))
                }
                _ => None,
            };
            members.push(MemberMeta::new_data(
                PayloadPartUuid::try_new(next_guid()).expect("non-zero payload uuid"),
                DataSlot::new(i as u8).expect("valid data slot"),
                state,
                usable_bytes,
                meta_uuid,
            ));
        }

        let parity_min = ferraid_core::layout::align_up(max_data_usable, u64::from(io_align));
        for j in 0..n_parity {
            let extra = u.int_in_range(0..=4u64).unwrap_or(0) * step_bytes;
            let state = match u.int_in_range(0..=5u8).unwrap_or(0) {
                0 => MemberState::Failed,
                1 => MemberState::Syncing,
                _ => MemberState::Ok,
            };
            let parity_epoch: u64 = u.int_in_range(0..=100u64).unwrap_or(0);
            let meta_uuid = match placement {
                ConfigPlacement::OnDisk => {
                    Some(MetaPartUuid::try_new(next_guid()).expect("non-zero meta uuid"))
                }
                ConfigPlacement::Host => None,
            };
            let intent_uuid = if u.arbitrary().unwrap_or(true) {
                Some(IntentPartUuid::try_new(next_guid()).expect("non-zero intent uuid"))
            } else {
                None
            };
            members.push(MemberMeta::new_parity(
                PayloadPartUuid::try_new(next_guid()).expect("non-zero payload uuid"),
                ParityKind::try_from(j as u8).expect("valid parity kind"),
                state,
                parity_min + extra,
                parity_epoch,
                meta_uuid,
                intent_uuid,
            ));
        }

        ArrayMeta {
            format_version: ARRAY_META_FORMAT_VERSION,
            config_placement: placement,
            array_guid,
            array_name,
            region_size,
            io_align,
            members,
        }
    }

    /// Draw a guaranteed-valid [`TaskCheckpoints`] from `u` covering both
    /// single-slot `Rebuild*` and multi-slot `SyncParity`/`ClearData` modes.
    pub fn draw_valid_task_checkpoints(u: &mut Unstructured<'_>) -> TaskCheckpoints {
        let array_guid = PoolGuid::try_new(draw_nonzero_guid(u)).expect("non-zero pool guid");
        let is_rebuild = u.arbitrary().unwrap_or(false);
        if is_rebuild {
            let old_part_uuid =
                PayloadPartUuid::try_new(draw_nonzero_guid(u)).expect("non-zero old part uuid");
            let new_part_uuid =
                PayloadPartUuid::try_new(draw_nonzero_guid(u)).expect("non-zero new part uuid");
            let task_kind = if u.arbitrary().unwrap_or(false) {
                TaskKind::RebuildParity
            } else {
                TaskKind::RebuildData
            };
            let new_meta_part_uuid = if u.arbitrary().unwrap_or(false) {
                Some(MetaPartUuid::try_new(draw_nonzero_guid(u)).expect("non-zero meta part uuid"))
            } else {
                None
            };
            let new_intent_part_uuid =
                if task_kind == TaskKind::RebuildParity && u.arbitrary().unwrap_or(false) {
                    Some(
                        IntentPartUuid::try_new(draw_nonzero_guid(u))
                            .expect("non-zero intent part uuid"),
                    )
                } else {
                    None
                };
            let parity_epoch = if task_kind == TaskKind::RebuildParity {
                u.arbitrary().unwrap_or(0)
            } else {
                0
            };
            TaskCheckpoints {
                array_guid,
                entries: vec![TaskCheckpoint {
                    task_kind,
                    clean_pause: u.arbitrary().unwrap_or(false),
                    phase: 0,
                    old_part_uuid,
                    new_part_uuid,
                    new_meta_part_uuid,
                    new_intent_part_uuid,
                    cursor_bytes: u.arbitrary().unwrap_or(0),
                    parity_epoch,
                }],
            }
        } else {
            let count = u.int_in_range(1..=MAX_CHECKPOINT_SLOTS).unwrap_or(1);
            let base_tag: u8 = u.arbitrary().unwrap_or(1).max(1);
            let mut entries = Vec::with_capacity(count);
            for i in 0..count {
                let mut raw = [0u8; 16];
                raw[0] = base_tag;
                raw[8..16].copy_from_slice(&((i as u64) + 1).to_le_bytes());
                let part_uuid = PayloadPartUuid::try_new(Guid(raw)).expect("non-zero part uuid");
                let task_kind = if u.arbitrary().unwrap_or(false) {
                    TaskKind::SyncParity
                } else {
                    TaskKind::ClearData
                };
                let new_meta_part_uuid = if u.arbitrary().unwrap_or(false) {
                    Some(
                        MetaPartUuid::try_new(draw_nonzero_guid(u))
                            .expect("non-zero meta part uuid"),
                    )
                } else {
                    None
                };
                let new_intent_part_uuid =
                    if task_kind == TaskKind::SyncParity && u.arbitrary().unwrap_or(false) {
                        Some(
                            IntentPartUuid::try_new(draw_nonzero_guid(u))
                                .expect("non-zero intent part uuid"),
                        )
                    } else {
                        None
                    };
                let phase = if task_kind == TaskKind::ClearData && u.arbitrary().unwrap_or(false) {
                    CLEAR_PHASE_PARITY_TAIL
                } else {
                    CLEAR_PHASE_PAYLOAD
                };
                let parity_epoch = if task_kind == TaskKind::SyncParity {
                    u.arbitrary().unwrap_or(0)
                } else {
                    0
                };
                entries.push(TaskCheckpoint {
                    task_kind,
                    clean_pause: u.arbitrary().unwrap_or(false),
                    phase,
                    old_part_uuid: part_uuid,
                    new_part_uuid: part_uuid,
                    new_meta_part_uuid,
                    new_intent_part_uuid,
                    cursor_bytes: u.arbitrary().unwrap_or(0),
                    parity_epoch,
                });
            }
            TaskCheckpoints {
                array_guid,
                entries,
            }
        }
    }

    /// Build a **validly-framed** (or header-mutated) higher-epoch
    /// `IntentHeader` page containing a fuzzer-selected semantic defect.
    pub fn draw_corrupt_higher_epoch_intent_header(
        u: &mut Unstructured<'_>,
        base: &IntentParams,
        higher_epoch: u64,
        clean: bool,
        dev_len: u64,
    ) -> [u8; PAGE_SIZE] {
        let mut array_guid = *base.array_uuid();
        let mut parity_part_uuid = *base.parity_part_uuid();
        let mut epoch = higher_epoch;
        let mut region_count = base.region_count();
        let mut region_size = base.region_size();
        let parity_epoch = base.parity_epoch();
        let mode = u.int_in_range(0..=10u8).unwrap_or(0);

        match mode {
            0 => {
                let mut p = encode_intent_header_page(base, higher_epoch, clean)
                    .expect("base intent header encodes");
                p[0] ^= 0xFF; // bad magic
                return p;
            }
            1 => {
                let mut p = encode_intent_header_page(base, higher_epoch, clean)
                    .expect("base intent header encodes");
                let bad_ver: u16 = match u.int_in_range(0..=2u8).unwrap_or(2) {
                    0 => 0,
                    1 => FORMAT_VERSION + 2,
                    _ => FORMAT_VERSION + 1,
                };
                p[8..10].copy_from_slice(&bad_ver.to_le_bytes());
                return p;
            }
            2 => {
                let mut p = encode_intent_header_page(base, higher_epoch, clean)
                    .expect("base intent header encodes");
                p[10] = match u.int_in_range(0..=3u8).unwrap_or(0) {
                    0 => PageRole::Config as u8,
                    1 => PageRole::IntentBitmap as u8,
                    2 => 0,
                    _ => 255,
                };
                return p;
            }
            3 => {
                let mut p = encode_intent_header_page(base, higher_epoch, clean)
                    .expect("base intent header encodes");
                p[11] = u.int_in_range(1..=255u8).unwrap_or(1);
                let plen = u32::from_le_bytes(p[12..16].try_into().unwrap()) as usize;
                let csum = compute_frame_checksum(&p[..16], &p[32..32 + plen]);
                p[16..32].copy_from_slice(&csum);
                return p;
            }
            4 => array_guid = [0u8; 16],
            5 => parity_part_uuid = [0u8; 16],
            6 => region_count = 0,
            7 => region_size = 6000, // non-power-of-two
            8 => {
                // Oversize region_count exceeding `dev_len`'s bitmap capacity.
                let dev_pages = (dev_len / PAGE).max(2);
                region_count = (dev_pages.saturating_sub(2) / 2 + 1)
                    * ferraid_core::intent::REGIONS_PER_PAGE
                    + 64;
            }
            9 => epoch = 0,
            _ => {
                // Trailing byte after valid CBOR payload.
                let valid = encode_intent_header_page(base, higher_epoch, clean)
                    .expect("base intent header encodes");
                let plen = u32::from_le_bytes(valid[12..16].try_into().unwrap()) as usize;
                let mut payload = valid[32..32 + plen].to_vec();
                payload.push(0x00);
                let frame = stamp_sealed_frame_aligned(PageRole::IntentHeader, &payload);
                let mut p = [0u8; PAGE_SIZE];
                p.copy_from_slice(&frame);
                return p;
            }
        }
        encode_raw_intent_header_cbor(
            array_guid,
            parity_part_uuid,
            epoch,
            region_count,
            region_size,
            parity_epoch,
            clean,
        )
    }

    /// Build a **validly-sealed** (or header-mutated) `IntentBitmap` page
    /// containing a fuzzer-selected semantic defect.
    pub fn draw_corrupt_higher_epoch_intent_bitmap(
        u: &mut Unstructured<'_>,
        array_guid: [u8; 16],
        higher_epoch: u64,
        src_bits: &[u8],
    ) -> [u8; PAGE_SIZE] {
        let mut body = [0u8; INTENT_BITMAP_BODY_LEN];
        body[0..16].copy_from_slice(&array_guid);
        body[16..24].copy_from_slice(&higher_epoch.to_le_bytes());
        let n = src_bits.len().min(4040);
        body[24..24 + n].copy_from_slice(&src_bits[..n]);

        let mode = u.int_in_range(0..=6u8).unwrap_or(0);
        let frame = match mode {
            0 => {
                let mut f = stamp_sealed_frame_aligned(PageRole::IntentBitmap, &body);
                f[0] ^= 0xFF;
                f
            }
            1 => {
                let mut f = stamp_sealed_frame_aligned(PageRole::IntentBitmap, &body);
                let bad_ver: u16 = match u.int_in_range(0..=2u8).unwrap_or(2) {
                    0 => 0,
                    1 => FORMAT_VERSION + 2,
                    _ => FORMAT_VERSION + 1,
                };
                f[8..10].copy_from_slice(&bad_ver.to_le_bytes());
                f
            }
            2 => {
                let role = match u.int_in_range(0..=2u8).unwrap_or(0) {
                    0 => PageRole::IntentHeader,
                    1 => PageRole::Config,
                    _ => PageRole::TaskCheckpoints,
                };
                stamp_sealed_frame_aligned(role, &body)
            }
            3 => {
                let mut f = stamp_sealed_frame_aligned(PageRole::IntentBitmap, &body);
                f[PAGE_SIZE - 1] ^= 0x01; // checksum mismatch (last byte of bitmap body)
                f
            }
            4 => {
                body[0..16].fill(0); // zero array_guid
                stamp_sealed_frame_aligned(PageRole::IntentBitmap, &body)
            }
            5 => {
                body[0] ^= 0xFF;
                if body[0..16] == [0u8; 16] {
                    body[1] ^= 0xFF;
                }
                stamp_sealed_frame_aligned(PageRole::IntentBitmap, &body)
            }
            _ => {
                body[16..24].fill(0); // zero epoch
                stamp_sealed_frame_aligned(PageRole::IntentBitmap, &body)
            }
        };
        let mut page = [0u8; PAGE_SIZE];
        page.copy_from_slice(&frame);
        page
    }

    /// Build a **corrupt** higher-epoch v2 `Config` slot covering framing
    /// defects (bad magic, bad version, wrong role, non-zero pad, oversized
    /// `payload_len`, non-zero padding tail) and validly-sealed CBOR / semantic
    /// defects (zero `seqno`, zero `epoch`, foreign `array_guid`, trailing CBOR
    /// bytes, invalid CBOR, empty payload).
    pub fn draw_corrupt_higher_epoch_config_page(
        u: &mut Unstructured<'_>,
        base_meta: &ArrayMeta,
        higher_seqno: u64,
        higher_epoch: u64,
    ) -> Vec<u8> {
        let valid_buf =
            DecodedConfigPage::encode_slot(base_meta, higher_seqno, higher_epoch, Hash128::ZERO)
                .expect("valid base_meta encodes");
        let valid = valid_buf.as_slice().to_vec();
        let plen = u32::from_le_bytes(valid[12..16].try_into().unwrap()) as usize;
        let payload = &valid[SEALED_HEADER_LEN..SEALED_HEADER_LEN + plen];

        let mode = u.int_in_range(0..=11u8).unwrap_or(0);
        match mode {
            0 => {
                let mut f = valid;
                f[0..8].copy_from_slice(b"BADMAGIC");
                f
            }
            1 => {
                let mut f = valid;
                let bad_ver: u16 = FORMAT_VERSION + 1;
                f[8..10].copy_from_slice(&bad_ver.to_le_bytes());
                f
            }
            2 => stamp_sealed_frame_aligned(PageRole::TaskCheckpoints, payload),
            3 => {
                let mut f = valid;
                f[11] = u.int_in_range(1..=255u8).unwrap_or(1);
                let csum = compute_frame_checksum(&f[..16], &f[32..32 + plen]);
                f[16..32].copy_from_slice(&csum);
                f
            }
            4 => {
                let mut f = valid;
                let too_big = (super::CONFIG_MAX_SLOT_BYTES - SEALED_HEADER_LEN + 1) as u32;
                f[12..16].copy_from_slice(&too_big.to_le_bytes());
                f
            }
            5 => {
                // Non-zero trailing padding byte inside the aligned slot.
                let mut f = valid;
                let last = f.len() - 1;
                if last >= SEALED_HEADER_LEN + plen {
                    f[last] = 0x01;
                } else {
                    f[16] ^= 0xFF;
                }
                f
            }
            6 => {
                // Foreign non-zero pool GUID inside validly-sealed CBOR.
                let mut foreign = base_meta.clone();
                let mut raw = *foreign.array_guid.as_bytes();
                raw[0] ^= 0xFF;
                if raw == [0u8; 16] {
                    raw[1] ^= 0xFF;
                }
                foreign.array_guid = PoolGuid::try_new(Guid(raw)).expect("non-zero foreign guid");
                DecodedConfigPage::encode_slot(&foreign, higher_seqno, higher_epoch, Hash128::ZERO)
                    .expect("foreign meta encodes")
                    .as_slice()
                    .to_vec()
            }
            7 => {
                // Valid CBOR with trailing garbage byte.
                let mut ext = payload.to_vec();
                ext.push(0x00);
                stamp_sealed_frame_aligned(PageRole::Config, &ext)
            }
            8 => {
                // Empty payload.
                stamp_sealed_frame_aligned(PageRole::Config, &[])
            }
            9 => {
                // Truncated CBOR payload.
                let cut = plen.saturating_sub(2);
                stamp_sealed_frame_aligned(PageRole::Config, &payload[..cut])
            }
            10 => {
                // Corrupted byte inside payload -> checksum mismatch.
                let mut f = valid;
                f[SEALED_HEADER_LEN] ^= 0xFF;
                f
            }
            _ => {
                // Unknown/malformed CBOR map `{ "unknown": 1 }`.
                let mut bad_cbor = Vec::new();
                bad_cbor.extend_from_slice(&[0xA1, 0x67]); // map(1), text(7)
                bad_cbor.extend_from_slice(b"unknown");
                bad_cbor.push(0x01); // uint(1)
                stamp_sealed_frame_aligned(PageRole::Config, &bad_cbor)
            }
        }
    }

    /// Positive invariant for `IntentLog::open`:
    /// valid Slot A + corrupt higher-epoch Slot B MUST fall back to Slot A in
    /// BOTH `(A=valid, B=corrupt)` and `(A=corrupt, B=valid)` orientations.
    pub fn assert_intent_ab_corrupt_higher_epoch_fallback(
        valid_params: &IntentParams,
        clean_shutdown: bool,
        valid_hdr_page: &[u8; PAGE_SIZE],
        corrupt_slot_b: &[u8; PAGE_SIZE],
        valid_bitmap_page: &[u8; PAGE_SIZE],
        dev_len: u64,
    ) {
        let empty_p = [0u8; PAGE_SIZE];

        for swap in [false, true] {
            let mut ex = SimExecutor::from_seed(0xAB10_0001 + u64::from(swap));
            let dev = SimDev::new(dev_len, substream(0xAB10, "intent-ab-fallback"));
            let (p0, p1) = if swap {
                (*corrupt_slot_b, *valid_hdr_page)
            } else {
                (*valid_hdr_page, *corrupt_slot_b)
            };
            let bm_p = *valid_bitmap_page;
            drive(&mut ex, {
                let d = dev.clone();
                async move {
                    write_page_durable(&d, 0, &p0).await;
                    write_page_durable(&d, PAGE, &p1).await;
                    write_page_durable(&d, 2 * PAGE, &bm_p).await;
                    if d.len_bytes() >= 4 * PAGE {
                        write_page_durable(&d, 3 * PAGE, &empty_p).await;
                    }
                }
            });
            let opened = drive(&mut ex, {
                let d = dev.clone();
                async move { IntentLog::open(d).await }
            })
            .expect("AbSlot::open must fall back to intact slot past corrupt higher-epoch slot");
            assert_eq!(opened.params().array_uuid(), valid_params.array_uuid());
            assert_eq!(
                opened.params().parity_part_uuid(),
                valid_params.parity_part_uuid()
            );
            assert_eq!(opened.params().region_size(), valid_params.region_size());
            assert_eq!(opened.params().region_count(), valid_params.region_count());
            assert_eq!(opened.was_clean_shutdown(), clean_shutdown);
        }
    }

    /// Positive invariant for `IntentLog::open` bitmap A/B pairs:
    /// - Valid bitmap slot + corrupt higher-epoch bitmap slot MUST fall back to
    ///   the valid bitmap in BOTH orientations with `invalid_page_pairs_seen == 0`.
    /// - Both bitmap slots corrupt MUST fail closed as conservatively all-dirty.
    pub fn assert_intent_bitmap_ab_corrupt_higher_epoch_fallback(
        valid_params: &IntentParams,
        valid_hdr_page: &[u8; PAGE_SIZE],
        valid_bm_page: &[u8; PAGE_SIZE],
        valid_bm_bits: &[u8],
        corrupt_bm: &[u8; PAGE_SIZE],
        dev_len: u64,
    ) {
        let rc = valid_params.region_count();
        let expected_dirty: Vec<u64> = (0..rc)
            .filter(|&r| {
                let idx = (r / 8) as usize;
                idx < valid_bm_bits.len() && (valid_bm_bits[idx] & (1u8 << (r % 8))) != 0
            })
            .collect();

        for swap in [false, true] {
            let mut ex = SimExecutor::from_seed(0xAB15_0001 + u64::from(swap));
            let dev = SimDev::new(dev_len, substream(0xAB15, "intent-bm-ab-fallback"));
            let (b0, b1) = if swap {
                (*corrupt_bm, *valid_bm_page)
            } else {
                (*valid_bm_page, *corrupt_bm)
            };
            let hdr_p = *valid_hdr_page;
            drive(&mut ex, {
                let d = dev.clone();
                async move {
                    write_page_durable(&d, 0, &hdr_p).await;
                    write_page_durable(&d, PAGE, &hdr_p).await;
                    write_page_durable(&d, 2 * PAGE, &b0).await;
                    write_page_durable(&d, 3 * PAGE, &b1).await;
                }
            });
            let opened = drive(&mut ex, {
                let d = dev.clone();
                async move { IntentLog::open(d).await }
            })
            .expect("IntentLog::open must fall back to intact bitmap slot");
            assert_eq!(opened.stats().invalid_page_pairs_seen, 0);
            assert_eq!(opened.dirty_regions(), expected_dirty);
        }

        // Both bitmap slots corrupt -> conservative all-dirty fail-closed.
        let mut ex = SimExecutor::from_seed(0xAB15_0003);
        let dev = SimDev::new(dev_len, substream(0xAB15, "intent-bm-both-corrupt"));
        let hdr_p = *valid_hdr_page;
        let corrupt_p = *corrupt_bm;
        drive(&mut ex, {
            let d = dev.clone();
            async move {
                write_page_durable(&d, 0, &hdr_p).await;
                write_page_durable(&d, PAGE, &hdr_p).await;
                write_page_durable(&d, 2 * PAGE, &corrupt_p).await;
                write_page_durable(&d, 3 * PAGE, &corrupt_p).await;
            }
        });
        let opened = drive(&mut ex, {
            let d = dev.clone();
            async move { IntentLog::open(d).await }
        })
        .expect("IntentLog::open with both bitmap slots corrupt succeeds conservatively");
        assert!(opened.stats().invalid_page_pairs_seen >= 1);
        if rc <= ferraid_core::intent::REGIONS_PER_PAGE {
            assert_eq!(opened.stats().dirty_count, rc);
        }
    }

    /// Positive invariant for `DecodedConfigPage` / `read_best`:
    /// valid Slot A + corrupt higher-epoch Slot B MUST fall back to Slot A in
    /// BOTH slot orientations across `CONFIG_SLOT_STRIDE` (`64 KiB`).
    pub fn assert_config_ab_corrupt_higher_epoch_fallback(
        valid_meta: &ArrayMeta,
        seqno: u64,
        epoch: u64,
        corrupt_higher_slot: &[u8],
    ) {
        let valid_p = DecodedConfigPage::encode_slot(valid_meta, seqno, epoch, Hash128::ZERO)
            .expect("valid_meta encodes")
            .as_slice()
            .to_vec();
        let guid = valid_meta.array_guid;

        for swap in [false, true] {
            let mut ex = SimExecutor::from_seed(0xAB20_0001 + u64::from(swap));
            let dev = SimDev::new(CONFIG_MIN_BYTES, substream(0xAB20, "config-ab-fallback"));
            let (p0, p1) = if swap {
                (corrupt_higher_slot.to_vec(), valid_p.clone())
            } else {
                (valid_p.clone(), corrupt_higher_slot.to_vec())
            };
            drive(&mut ex, {
                let d = dev.clone();
                async move {
                    write_aligned_durable(&d, 0, &p0).await;
                    write_aligned_durable(&d, CONFIG_SLOT_STRIDE, &p1).await;
                }
            });
            let best = drive(&mut ex, {
                let d = dev.clone();
                async move { read_best(&d, Some(&guid)).await }
            })
            .expect("read_best succeeds")
            .expect("AbSlot::open must fall back to intact config slot");
            assert_eq!(best.seqno, seqno);
            assert_eq!(best.epoch, epoch);
            assert_eq!(&best.meta, valid_meta);
        }
    }
}

/// Verify that a structured `fuzz_config_page` corpus seed (`seed_structured`)
/// builds a sealed v2 `Config` frame that opens and decodes cleanly.
pub fn assert_valid_structured_config_page_seed(bytes: &[u8]) {
    let payload = if bytes.len() > 1 { &bytes[1..] } else { bytes };
    let frame = structured::stamp_sealed_frame_aligned(PageRole::Config, payload);
    DecodedConfigPage::decode_slot(&frame, None)
        .expect("fuzz_config_page/seed_structured must decode Ok");
}

#[cfg(test)]
mod tests {
    use super::*;
    use arbitrary::Unstructured;

    #[test]
    fn structured_array_meta_and_rebuild_state_always_valid_and_roundtrip() {
        let mut rng = substream(0xF6_0001, "structured-parsers");
        for round in 0..64usize {
            let mut raw = vec![0u8; rng.random_range(0..=256usize)];
            rng.fill(raw.as_mut_slice());
            let mut u = Unstructured::new(&raw);

            let meta = structured::draw_valid_array_meta(&mut u);
            meta.validate()
                .unwrap_or_else(|e| panic!("round {round}: generated ArrayMeta invalid: {e}"));
            let encoded = DecodedConfigPage::encode_slot(&meta, 1, 10, Hash128::ZERO)
                .expect("generated ArrayMeta encodes");
            let decoded = DecodedConfigPage::decode_slot(encoded.as_slice(), Some(meta.array_guid))
                .expect("Config slot round-trip verifies");
            assert_eq!(decoded.meta, meta);
            let json = serde_json::to_vec(&meta).expect("ArrayMeta serializes to JSON");
            let from_json: ArrayMeta =
                serde_json::from_slice(&json).expect("ArrayMeta deserializes from JSON");
            assert_eq!(from_json, meta);

            let tc = structured::draw_valid_task_checkpoints(&mut u);
            let tc_bytes = tc.encode_bytes().expect("generated checkpoints encode");
            assert_eq!(TaskCheckpoints::decode_bytes(&tc_bytes), Some(tc));
        }
    }

    #[test]
    fn ab_slot_corrupt_higher_epoch_fallback_invariants_hold() {
        let dev_len = 6 * PAGE;
        let params = IntentParams::new(DEFAULT_UUID, [0x55; 16], 16384, 64).with_epoch(3);
        let hdr_page = encode_intent_header_page(&params, 5, true).unwrap();
        let bm_bits = [0x05, 0xA0, 0x00, 0x11];
        let bm_page = encode_intent_bitmap_page(DEFAULT_UUID, 5, &bm_bits).unwrap();

        // Sweep across 0..64 input bytes so every intent-header corruption mode fires.
        for seed_b in 0..64u8 {
            let input = [seed_b, 7, 13, 19, 23];
            let mut u = Unstructured::new(&input);
            let corrupt_b = structured::draw_corrupt_higher_epoch_intent_header(
                &mut u, &params, 99, true, dev_len,
            );
            structured::assert_intent_ab_corrupt_higher_epoch_fallback(
                &params, true, &hdr_page, &corrupt_b, &bm_page, dev_len,
            );
        }

        // Sweep across 0..64 input bytes so every intent-bitmap corruption mode fires.
        for seed_b in 0..64u8 {
            let input = [seed_b, 7, 13, 19, 23];
            let mut u = Unstructured::new(&input);
            let corrupt_bm = structured::draw_corrupt_higher_epoch_intent_bitmap(
                &mut u,
                DEFAULT_UUID,
                99,
                &bm_bits,
            );
            structured::assert_intent_bitmap_ab_corrupt_higher_epoch_fallback(
                &params,
                &hdr_page,
                &bm_page,
                &bm_bits,
                &corrupt_bm,
                dev_len,
            );
        }

        // Sweep across 0..64 input bytes so every config-slot corruption mode fires.
        let meta = sample_meta();
        for seed_b in 0..64u8 {
            let input = [seed_b, 7, 13, 19, 23];
            let mut u = Unstructured::new(&input);
            let corrupt_b = structured::draw_corrupt_higher_epoch_config_page(&mut u, &meta, 9, 99);
            assert!(
                DecodedConfigPage::decode_slot(&corrupt_b, Some(meta.array_guid)).is_err(),
                "corrupt higher config slot must fail decode_slot"
            );
            structured::assert_config_ab_corrupt_higher_epoch_fallback(&meta, 3, 5, &corrupt_b);
        }
    }

    #[test]
    fn fuzz_parsers_one_exercises_all_roles_and_sub_arms() {
        // 28 rounds >= max(4*4, 4*5, 4*7, 5*5) = 28 so every baseline role and
        // every inner sub-arm executes deterministically on each seed.
        const ROUNDS: usize = 28;
        let mut agg = ParserFuzzSummary::default();
        for seed in [0x5EED_0001u64, 0x5EED_0002u64] {
            let s = fuzz_parsers_one(seed, ROUNDS)
                .unwrap_or_else(|f| panic!("fuzz_parsers_one({seed:#x}) failed: {f}"));
            assert_eq!(s.sealed_page_inputs, ROUNDS as u64);
            assert_eq!(s.config_page_inputs, ROUNDS as u64);
            assert_eq!(s.task_checkpoints_inputs, ROUNDS as u64);
            assert_eq!(s.intent_log_inputs, ROUNDS as u64);
            assert_eq!(s.array_meta_inputs, ROUNDS as u64);
            assert_eq!(s.rpc_json_inputs, ROUNDS as u64);
            assert_eq!(s.config_slot_inputs, ROUNDS as u64);
            assert_eq!(s.total_inputs, (ROUNDS * 7) as u64);
            agg += s;
        }
        assert_eq!(agg.total_inputs, (2 * ROUNDS * 7) as u64);
    }
}
