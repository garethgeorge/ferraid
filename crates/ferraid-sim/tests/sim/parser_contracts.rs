//! Deterministic parser & on-disk contract matrices for v2 `SealedFrame` +
//! `AbSlot` + `ciborium` CBOR formats.
//!
//! Randomized & coverage-guided parser fuzzing lives in `ferraid_sim::parser_fuzz`
//! and `crates/ferraid-fuzz`. This file pins exact deterministic contracts:
//! 1. `SealedFrame` header error matrix (`BADMAGIC`, bad `u16` version, bad role,
//!    non-zero pad, oversized `payload_len`, truncated, checksum mismatch, non-zero
//!    padding tail)
//! 2. `TaskCheckpoints` unpadded bytes matrix & `inspect_config_device` `SlotInspectStatus` matrix
//! 3. `IntentLog::open` exact `IntentError::NoValidHeader` geometry & malformed-header matrices
//! 4. Hostile `ArrayMeta` & control-plane RPC JSON documents
//! 5. Slot A rejection / Slot B fallback table at `CONFIG_SLOT_STRIDE` (including
//!    multi-page torn write) & 4-case `(u64::MAX / MAX-1)` `CounterOverflow` tests

use ferraid_core::blockdev::{AlignedBuf, BlockDev};
use ferraid_core::checkpoints::{
    ResumeDecision, TaskCheckpoint, TaskCheckpoints, TaskKind, compute_resume_plan,
};
use ferraid_core::config_store::{
    ConfigMirror, ConfigStoreError, ReplicaId, read_best, read_both_slots, write_slot,
};
use ferraid_core::format::config_page::{
    CONFIG_MAX_SLOT_BYTES, CONFIG_MIN_BYTES, CONFIG_SLOT_STRIDE, DecodedConfigPage,
    SlotInspectStatus, inspect_config_device,
};
use ferraid_core::format::sealed::{
    FORMAT_MAGIC, FORMAT_VERSION, FrameError, PAGE_SIZE, PageRole, SEALED_HEADER_LEN, SealedFrame,
};
use ferraid_core::intent::{
    IntentError, IntentLog, IntentParams, REGIONS_PER_PAGE, decode_intent_bitmap_page,
    decode_intent_header_page, encode_intent_bitmap_page, encode_intent_header_page,
};
use ferraid_core::meta::{
    ARRAY_META_FORMAT_VERSION, ArrayMeta, ConfigPlacement, DEFAULT_IO_ALIGN, Guid, Hash128,
    MemberMeta, MemberRole, MemberState, MetaPartUuid, PayloadPartUuid, PoolGuid, PoolName,
};
use ferraid_core::parity::{DataSlot, ParityKind};
use ferraid_proto::rpc::{ArrayEvent, RpcRequest, RpcResponse, WireRequest, WireResponse};
use ferraid_sim::parser_fuzz::structured::{
    compute_frame_checksum, encode_raw_intent_header_cbor, stamp_sealed_frame_aligned,
    stamp_sealed_frame_bytes,
};
use ferraid_sim::testkit::drive;
use ferraid_sim::{SimDev, SimExecutor, substream};

const PAGE: u64 = PAGE_SIZE as u64;

fn sample_guid(seed: u8) -> Guid {
    Guid(std::array::from_fn(|i| seed.wrapping_add(i as u8)))
}

fn sample_meta() -> ArrayMeta {
    let pu = |s| PayloadPartUuid::try_new(sample_guid(s)).unwrap();
    let mu = |s| Some(MetaPartUuid::try_new(sample_guid(s)).unwrap());
    let d0 = MemberMeta::new_data(
        pu(0x10),
        DataSlot::new(0).unwrap(),
        MemberState::Ok,
        1 << 20,
        mu(0x11),
    );
    let d1 = MemberMeta::new_data(
        pu(0x20),
        DataSlot::new(1).unwrap(),
        MemberState::Ok,
        1 << 20,
        mu(0x21),
    );
    let p0 = MemberMeta::new_parity(
        pu(0x30),
        ParityKind::P,
        MemberState::Ok,
        1 << 20,
        0,
        mu(0x31),
        None,
    );
    ArrayMeta {
        format_version: ARRAY_META_FORMAT_VERSION,
        array_guid: PoolGuid::try_new(sample_guid(0xAA)).unwrap(),
        array_name: PoolName::new("tank").unwrap(),
        region_size: 16384,
        io_align: DEFAULT_IO_ALIGN,
        config_placement: ConfigPlacement::OnDisk,
        members: vec![d0, d1, p0],
    }
}

fn large_multi_page_meta() -> ArrayMeta {
    let mut members = Vec::with_capacity(256);
    for i in 0..255u16 {
        let mut b = [0u8; 16];
        b[0] = 0x10;
        b[1..3].copy_from_slice(&(i + 1).to_le_bytes());
        let mut mb = [0u8; 16];
        mb[0] = 0x20;
        mb[1..3].copy_from_slice(&(i + 1).to_le_bytes());
        members.push(MemberMeta::new_data(
            PayloadPartUuid::from_bytes(b).unwrap(),
            DataSlot::new(i as u8).unwrap(),
            MemberState::Ok,
            1 << 20,
            Some(MetaPartUuid::from_bytes(mb).unwrap()),
        ));
    }
    members.push(MemberMeta::new_parity(
        PayloadPartUuid::try_new(sample_guid(0xD0)).unwrap(),
        ParityKind::P,
        MemberState::Ok,
        1 << 20,
        1,
        Some(MetaPartUuid::try_new(sample_guid(0xE0)).unwrap()),
        Some(ferraid_core::meta::IntentPartUuid::try_new(sample_guid(0xF0)).unwrap()),
    ));
    ArrayMeta {
        format_version: ARRAY_META_FORMAT_VERSION,
        array_guid: PoolGuid::try_new(sample_guid(0xCC)).unwrap(),
        array_name: PoolName::new("wide").unwrap(),
        region_size: 16384,
        io_align: DEFAULT_IO_ALIGN,
        config_placement: ConfigPlacement::OnDisk,
        members,
    }
}

fn sample_task_checkpoints() -> TaskCheckpoints {
    TaskCheckpoints {
        array_guid: PoolGuid::try_new(sample_guid(0xAA)).unwrap(),
        entries: vec![TaskCheckpoint {
            task_kind: TaskKind::RebuildData,
            clean_pause: false,
            phase: 0,
            old_part_uuid: PayloadPartUuid::try_new(sample_guid(0x10)).unwrap(),
            new_part_uuid: PayloadPartUuid::try_new(sample_guid(0x40)).unwrap(),
            new_meta_part_uuid: Some(MetaPartUuid::try_new(sample_guid(0x41)).unwrap()),
            new_intent_part_uuid: None,
            cursor_bytes: 128 * 4096,
            parity_epoch: 0,
        }],
    }
}

async fn write_aligned_durable(dev: &SimDev, off: u64, bytes: &[u8]) {
    let mut buf = AlignedBuf::new(bytes.len());
    buf.as_mut_slice().copy_from_slice(bytes);
    dev.write_at(off, &buf).await.unwrap();
    dev.flush().await.unwrap();
}

async fn write_page_durable(dev: &SimDev, off: u64, page: &[u8]) {
    write_aligned_durable(dev, off, page).await;
}

#[test]
fn sealed_frame_header_error_matrix() {
    let meta = sample_meta();
    let guid = meta.array_guid;

    let zeros = [0u8; PAGE_SIZE];
    assert_eq!(
        DecodedConfigPage::decode_slot(&zeros, Some(guid)),
        Err(FrameError::BadMagic)
    );
    assert!(decode_intent_header_page(&zeros, None).is_none());
    assert!(decode_intent_bitmap_page(&zeros, guid.as_bytes().to_owned()).is_err());
    assert!(TaskCheckpoints::decode_bytes(&zeros).is_none());

    let valid_buf = DecodedConfigPage::encode_slot(&meta, 7, 11, Hash128::ZERO).unwrap();
    let valid = valid_buf.as_slice().to_vec();
    let payload_len = u32::from_le_bytes(valid[12..16].try_into().unwrap()) as usize;

    // Bad magic (including legacy v1 FERRMD01)
    for bad_magic in [*b"BADMAGIC", *b"FERRMD01"] {
        let mut p = valid.clone();
        p[0..8].copy_from_slice(&bad_magic);
        assert_eq!(
            DecodedConfigPage::decode_slot(&p, Some(guid)),
            Err(FrameError::BadMagic)
        );
    }

    // Bad u16 version
    for bad_ver in [0u16, 1, FORMAT_VERSION + 1, FORMAT_VERSION + 2, u16::MAX] {
        let mut p = valid.clone();
        p[8..10].copy_from_slice(&bad_ver.to_le_bytes());
        assert_eq!(
            DecodedConfigPage::decode_slot(&p, Some(guid)),
            Err(FrameError::UnsupportedVersion(bad_ver))
        );
    }

    // Bad role
    for role in [
        PageRole::IntentHeader as u8,
        PageRole::IntentBitmap as u8,
        PageRole::TaskCheckpoints as u8,
        0,
        5,
        255,
    ] {
        let mut p = valid.clone();
        p[10] = role;
        assert_eq!(
            DecodedConfigPage::decode_slot(&p, Some(guid)),
            Err(FrameError::BadRole(role))
        );
    }

    // Non-zero pad byte (even when checksum is re-signed)
    {
        let mut p = valid.clone();
        p[11] = 1;
        let csum = compute_frame_checksum(&p[..16], &p[32..32 + payload_len]);
        p[16..32].copy_from_slice(&csum);
        assert_eq!(
            DecodedConfigPage::decode_slot(&p, Some(guid)),
            Err(FrameError::NonZeroPad)
        );
    }

    // Oversized payload_len
    {
        let mut p = valid.clone();
        let too_big = (CONFIG_MAX_SLOT_BYTES - SEALED_HEADER_LEN + 1) as u32;
        p[12..16].copy_from_slice(&too_big.to_le_bytes());
        assert_eq!(
            SealedFrame::inspect_header::<DecodedConfigPage>(&p),
            Err(FrameError::PayloadTooLarge(too_big))
        );
    }

    // Truncated header & frame
    assert_eq!(
        SealedFrame::inspect_header::<DecodedConfigPage>(&valid[..SEALED_HEADER_LEN - 1]),
        Err(FrameError::Truncated)
    );
    assert_eq!(
        DecodedConfigPage::decode_slot(&valid[..PAGE_SIZE - 1], Some(guid)),
        Err(FrameError::Truncated)
    );

    // Checksum mismatch
    {
        let mut p = valid.clone();
        p[SEALED_HEADER_LEN] ^= 0x01;
        assert_eq!(
            DecodedConfigPage::decode_slot(&p, Some(guid)),
            Err(FrameError::ChecksumMismatch)
        );
    }

    // Non-zero padding tail
    {
        let mut p = valid.clone();
        p[PAGE_SIZE - 1] = 0x01;
        assert_eq!(
            DecodedConfigPage::decode_slot(&p, Some(guid)),
            Err(FrameError::NonZeroPadding)
        );
    }

    // Valid header magic/version/role
    assert_eq!(&valid[0..8], &FORMAT_MAGIC);
    assert_eq!(u16::from_le_bytes([valid[8], valid[9]]), FORMAT_VERSION);
    assert_eq!(valid[10], PageRole::Config as u8);
    assert_eq!(
        DecodedConfigPage::decode_slot(&valid, Some(guid))
            .unwrap()
            .meta,
        meta
    );
}

#[test]
fn task_checkpoints_bytes_and_inspect_config_slot_status_matrix() {
    let mut ex = SimExecutor::from_seed(0xC071_0001);

    for &dev_len in &[
        0u64,
        512,
        1024,
        3584,
        4096,
        CONFIG_SLOT_STRIDE,
        CONFIG_MIN_BYTES,
    ] {
        let dev = SimDev::new(dev_len, substream(dev_len, "tiny-inspect"));
        let report = drive(&mut ex, async move { inspect_config_device(&dev).await }).unwrap();
        assert_eq!(report.device_len_bytes, dev_len);
        for (i, slot) in report.slots.iter().enumerate() {
            let slot_off = (i as u64) * CONFIG_SLOT_STRIDE;
            if dev_len < slot_off + PAGE {
                assert!(matches!(slot, SlotInspectStatus::OutOfRange));
            } else {
                assert!(matches!(slot, SlotInspectStatus::Blank));
            }
        }
    }

    let valid_tc = sample_task_checkpoints();
    let valid_tc_bytes = valid_tc.encode_bytes().unwrap();
    assert_eq!(
        TaskCheckpoints::decode_bytes(&valid_tc_bytes),
        Some(valid_tc.clone())
    );
    // Unpadded host format must NOT be 4 KiB-padded.
    assert!(valid_tc_bytes.len() < PAGE_SIZE);

    // Trailing byte, truncation, and flipped payload byte all fail closed.
    let mut extra = valid_tc_bytes.clone();
    extra.push(0x00);
    assert_eq!(TaskCheckpoints::decode_bytes(&extra), None);
    assert_eq!(
        TaskCheckpoints::decode_bytes(&valid_tc_bytes[..valid_tc_bytes.len() - 1]),
        None
    );
    let mut flipped = valid_tc_bytes.clone();
    flipped[SEALED_HEADER_LEN] ^= 0x01;
    assert_eq!(TaskCheckpoints::decode_bytes(&flipped), None);

    // Valid-checksum semantic mutations on TaskCheckpoints unpadded frame.
    let tc_payload = &valid_tc_bytes[SEALED_HEADER_LEN..];
    for variant in 0..6usize {
        let mutated = match variant {
            0 => {
                let mut f = stamp_sealed_frame_bytes(PageRole::TaskCheckpoints, tc_payload);
                f[0..8].copy_from_slice(b"BADMAGIC");
                f
            }
            1 => {
                let mut f = stamp_sealed_frame_bytes(PageRole::TaskCheckpoints, tc_payload);
                f[8..10].copy_from_slice(&(FORMAT_VERSION + 1).to_le_bytes());
                f
            }
            2 => stamp_sealed_frame_bytes(PageRole::Config, tc_payload),
            3 => {
                let mut p = tc_payload.to_vec();
                p.push(0x00);
                stamp_sealed_frame_bytes(PageRole::TaskCheckpoints, &p)
            }
            4 => stamp_sealed_frame_bytes(PageRole::TaskCheckpoints, &[]),
            _ => stamp_sealed_frame_bytes(
                PageRole::TaskCheckpoints,
                &tc_payload[..tc_payload.len() - 2],
            ),
        };
        assert_eq!(
            TaskCheckpoints::decode_bytes(&mutated),
            None,
            "variant {variant}"
        );
    }

    // inspect_config_device rejects a flipped page and a wrong-role aligned frame.
    let cfg_dev = SimDev::new(CONFIG_MIN_BYTES, substream(1, "inspect-matrix-dev"));
    let mut flipped_page = [0u8; PAGE_SIZE];
    flipped_page[..flipped.len()].copy_from_slice(&flipped);
    let wrong_role_page = stamp_sealed_frame_aligned(PageRole::TaskCheckpoints, tc_payload);
    let rep = drive(&mut ex, {
        let d = cfg_dev.clone();
        async move {
            write_page_durable(&d, 0, &flipped_page).await;
            write_aligned_durable(&d, CONFIG_SLOT_STRIDE, &wrong_role_page).await;
            inspect_config_device(&d).await
        }
    })
    .unwrap();
    assert!(matches!(rep.slots[0], SlotInspectStatus::Invalid { .. }));
    assert!(matches!(rep.slots[1], SlotInspectStatus::Invalid { .. }));

    for cursor in [0u64, 1 << 62, u64::MAX] {
        let mut st = valid_tc.entries[0].clone();
        st.cursor_bytes = cursor;
        st.parity_epoch = 0;
        st.task_kind = TaskKind::RebuildData;
        let expected_data = if cursor == 0 {
            ResumeDecision::ResumeAt(0)
        } else {
            ResumeDecision::RecomputeRegionsThenResume {
                regions: vec![0, 1],
                cursor_bytes: cursor,
            }
        };
        assert_eq!(
            compute_resume_plan(
                &st,
                MemberRole::Data,
                MemberState::Failed,
                0,
                Some(&[0, 1, u64::MAX]),
                16384
            ),
            expected_data
        );
        st.clean_pause = true;
        assert_eq!(
            compute_resume_plan(
                &st,
                MemberRole::Data,
                MemberState::Failed,
                0,
                Some(&[0, 1, u64::MAX]),
                16384
            ),
            ResumeDecision::ResumeAt(cursor)
        );
        st.clean_pause = false;
        st.task_kind = TaskKind::RebuildParity;
        st.parity_epoch = u64::MAX;
        assert_eq!(
            compute_resume_plan(
                &st,
                MemberRole::Parity,
                MemberState::Failed,
                u64::MAX,
                Some(&[0]),
                0
            ),
            ResumeDecision::RestartFromZero
        );
    }
}

#[test]
fn intent_log_open_hostile_header_and_bitmap_matrix() {
    let mut ex = SimExecutor::from_seed(0xC071_0002);
    let uuid = sample_guid(0xCC).0;
    let parity_uuid = [0x77; 16];
    let dev = SimDev::new(8 * PAGE, substream(2, "intent-matrix-dev"));

    let assert_no_valid_hdr = |ex: &mut SimExecutor, page: &[u8; PAGE_SIZE], label: &str| {
        let p = *page;
        let blank = [0u8; PAGE_SIZE];
        let d = dev.clone();
        let res = drive(ex, async move {
            write_page_durable(&d, 0, &p).await;
            write_page_durable(&d, PAGE, &blank).await;
            IntentLog::open(d).await
        });
        assert!(
            matches!(res, Err(IntentError::NoValidHeader)),
            "{label} -> {:?}",
            res.err()
        );
    };

    #[rustfmt::skip]
    let hostile_pairs: &[(u64, u64)] = &[
        (0, 0), (0, 4096), (0, u64::MAX), (1, 0), (1, 3), (4, 4097), (16, 12288),
        (u64::MAX, 0), (u64::MAX, 1), (u64::MAX, 2), (u64::MAX, 4096), (u64::MAX, u64::MAX),
        (u64::MAX - 1, 1), (u64::MAX / 2, 4), (usize::MAX as u64, 1), (usize::MAX as u64, 4096),
        (1u64 << 63, 1), (1u64 << 63, 2), (1u64 << 60, 16), (1u64 << 48, 4096), (1u64 << 32, 4096),
        (3 * REGIONS_PER_PAGE + 1, 4096), (1_000_000, 4096), (REGIONS_PER_PAGE * 1000, 65536),
    ];
    for (idx, &(rc, rs)) in hostile_pairs.iter().enumerate() {
        let page = encode_raw_intent_header_cbor(
            uuid,
            parity_uuid,
            (idx as u64) + 10,
            rc,
            rs,
            0,
            idx % 2 == 0,
        );
        assert_no_valid_hdr(&mut ex, &page, &format!("({rc}, {rs})"));
    }

    let valid_params = IntentParams::new(uuid, parity_uuid, 4096, 64);
    let valid_hdr = encode_intent_header_page(&valid_params, 100, true).unwrap();
    for variant in 0..9usize {
        let mut page = valid_hdr;
        match variant {
            0 => page[0..8].copy_from_slice(b"BADMAGIC"),
            1 => page[8..10].copy_from_slice(&0u16.to_le_bytes()),
            2 => page[8..10].copy_from_slice(&(FORMAT_VERSION + 2).to_le_bytes()),
            3 => page[8..10].copy_from_slice(&(FORMAT_VERSION + 1).to_le_bytes()),
            4 => page[10] = PageRole::IntentBitmap as u8,
            5 => page[10] = PageRole::Config as u8,
            6 => page[10] = 0,
            7 => page[10] = 255,
            _ => {
                page = encode_raw_intent_header_cbor(uuid, parity_uuid, 0, 64, 4096, 0, true);
            }
        }
        assert_no_valid_hdr(&mut ex, &page, &format!("variant {variant}"));
    }

    // IntentBitmap round-trip and wrong-GUID rejection.
    let bm_page = encode_intent_bitmap_page(uuid, 7, &[0xAA, 0x55]).unwrap();
    let (ep, bits) = decode_intent_bitmap_page(&bm_page, uuid).unwrap();
    assert_eq!(ep, 7);
    assert_eq!(&bits[..2], &[0xAA, 0x55]);
    assert!(decode_intent_bitmap_page(&bm_page, [0x99; 16]).is_err());
}

#[test]
fn hostile_array_meta_and_rpc_json_docs() {
    let valid_meta = sample_meta();
    let valid_json = serde_json::to_vec(&valid_meta).unwrap();
    assert_eq!(
        serde_json::from_slice::<ArrayMeta>(&valid_json).unwrap(),
        valid_meta
    );
    assert_eq!(valid_meta.validate(), Ok(()));

    let (g_arr, g_d0, g_d0_m, g_p0, g_p0_m) = (
        sample_guid(0xAA),
        sample_guid(0x10),
        sample_guid(0x11),
        sample_guid(0x30),
        sample_guid(0x31),
    );
    let deep_arr = format!("{}{}", "[".repeat(500), "]".repeat(500)).into_bytes();
    let deep_obj = format!("{}{}", "{\"a\":".repeat(500), "0}".repeat(500)).into_bytes();
    let mut meta_docs: Vec<Vec<u8>> = vec![
        b"".to_vec(), b"{}".to_vec(), b"null".to_vec(), b"[]".to_vec(), b"\xff\xfe\xfd\x00".to_vec(),
        deep_arr.clone(),
        deep_obj.clone(),
        format!(r#"{{"format_version":2,"array_guid":"{g_arr}","array_name":"{}","region_size":16384,"config_placement":"on_disk","members":[]}}"#, "A".repeat(128 * 1024)).into_bytes(),
        format!(r#"{{"format_version":2,"array_guid":"{g_arr}","array_name":"bad-cfg","region_size":16384,"config_placement":"on_disk","members":[{{"part_uuid":"{g_d0}","role":"data","state":"ok","usable_bytes":1048576,"slot":0,"parity_epoch":0,"has_config":true,"meta_part_uuid":"00000000-0000-0000-0000-000000000000","intent_part_uuid":"00000000-0000-0000-0000-000000000000"}},{{"part_uuid":"{g_p0}","role":"parity","state":"ok","usable_bytes":1048576,"slot":0,"parity_epoch":0,"has_config":true,"meta_part_uuid":"{g_p0_m}","intent_part_uuid":"00000000-0000-0000-0000-000000000000"}}]}}"#).into_bytes(),
        format!(r#"{{"format_version":2,"array_guid":"{g_arr}","array_name":"bad-data-intent","region_size":16384,"config_placement":"on_disk","members":[{{"part_uuid":"{g_d0}","role":"data","state":"ok","usable_bytes":1048576,"slot":0,"parity_epoch":1,"has_config":true,"meta_part_uuid":"{g_d0_m}","intent_part_uuid":"{g_p0_m}"}},{{"part_uuid":"{g_p0}","role":"parity","state":"ok","usable_bytes":1048576,"slot":0,"parity_epoch":0,"has_config":true,"meta_part_uuid":"{g_p0_m}","intent_part_uuid":"00000000-0000-0000-0000-000000000000"}}]}}"#).into_bytes(),
    ];
    for &ia in &[0u32, 1, 511, 512, 4095, 4096, 65536, u32::MAX] {
        for &rs in &[0u64, 1, 4096, 1 << 63, u64::MAX] {
            meta_docs.push(format!(r#"{{"format_version":2,"array_guid":"{g_arr}","array_name":"sz","io_align":{ia},"region_size":{rs},"config_placement":"on_disk","members":[{{"part_uuid":"{g_d0}","role":"data","state":"ok","usable_bytes":1048576,"slot":0,"meta_part_uuid":"{g_d0_m}"}},{{"part_uuid":"{g_p0}","role":"parity","state":"ok","usable_bytes":1048576,"slot":0,"parity_epoch":0,"meta_part_uuid":"{g_p0_m}"}}]}}"#).into_bytes());
        }
    }
    for doc in &meta_docs {
        if let Ok(meta) = serde_json::from_slice::<ArrayMeta>(doc)
            && meta.validate().is_ok()
        {
            assert!(meta.to_layout().is_ok());
            assert!(DecodedConfigPage::encode_slot(&meta, 1, 1, Hash128::ZERO).is_ok());
            for m in &meta.members {
                let _ = m.label();
            }
        }
    }

    let huge_err =
        format!(r#"{{"Error":{{"message":"{}"}}}}"#, "X".repeat(128 * 1024)).into_bytes();
    let rpc_docs: &[&[u8]] = &[
        b"",
        b"null",
        b"{}",
        b"[]",
        b"\"UnknownVariant\"",
        b"{\"Fail\":{}}",
        b"{\"Replace\":{\"disk\":123,\"path\":null}}",
        b"{\"Status\":{\"version\":\"\",\"uptime_ms\":18446744073709551615}}",
        b"{\"Status\":{\"version\":\"\",\"uptime_ms\":-1}}",
        b"\"Ping\" trailing",
        b"\x80\x81\xfe\xff",
        &deep_arr,
        &deep_obj,
        &huge_err,
    ];
    for buf in rpc_docs {
        let _ = serde_json::from_slice::<RpcRequest>(buf);
        let _ = serde_json::from_slice::<RpcResponse>(buf);
        let _ = serde_json::from_slice::<WireRequest>(buf);
        let _ = serde_json::from_slice::<WireResponse>(buf);
        let _ = serde_json::from_slice::<ArrayEvent>(buf);
    }
}

#[test]
fn config_slots_hostile_slot_a_fallback_multipage_torn_and_counter_overflow() {
    let mut ex = SimExecutor::from_seed(0xC071_0003);
    let valid_meta = sample_meta();
    let array_guid = valid_meta.array_guid;
    let dev = SimDev::new(CONFIG_MIN_BYTES, substream(3, "cfg-slot-contract"));

    // Write intact Slot B at CONFIG_SLOT_STRIDE (seqno = 1, epoch = 1).
    drive(&mut ex, {
        let (d, m) = (dev.clone(), valid_meta.clone());
        async move { write_slot(&d, 1, 1, 1, Hash128::ZERO, &m).await }
    })
    .unwrap();

    let valid_buf = DecodedConfigPage::encode_slot(&valid_meta, 50, 50, Hash128::ZERO).unwrap();
    let valid_bytes = valid_buf.as_slice().to_vec();
    let plen = u32::from_le_bytes(valid_bytes[12..16].try_into().unwrap()) as usize;
    let payload = &valid_bytes[SEALED_HEADER_LEN..SEALED_HEADER_LEN + plen];

    // Framing + semantic defects in Slot A at offset 0 must all fall back to Slot B at 64 KiB.
    for variant in 0..10usize {
        let bad = match variant {
            0 => {
                let mut p = valid_bytes.clone();
                p[0..8].copy_from_slice(b"BADMAGIC");
                p
            }
            1 => {
                let mut p = valid_bytes.clone();
                p[8..10].copy_from_slice(&(FORMAT_VERSION + 1).to_le_bytes());
                p
            }
            2 => stamp_sealed_frame_aligned(PageRole::TaskCheckpoints, payload),
            3 => {
                let mut p = valid_bytes.clone();
                p[11] = 7;
                let csum = compute_frame_checksum(&p[..16], &p[32..32 + plen]);
                p[16..32].copy_from_slice(&csum);
                p
            }
            4 => {
                let mut p = valid_bytes.clone();
                let too_big = (CONFIG_MAX_SLOT_BYTES - SEALED_HEADER_LEN + 1) as u32;
                p[12..16].copy_from_slice(&too_big.to_le_bytes());
                p
            }
            5 => {
                let mut p = valid_bytes.clone();
                p[PAGE_SIZE - 1] = 0x01;
                p
            }
            6 => {
                let mut p = valid_bytes.clone();
                p[SEALED_HEADER_LEN] ^= 0xFF;
                p
            }
            7 => {
                let mut foreign = valid_meta.clone();
                foreign.array_guid = PoolGuid::try_new(sample_guid(0x99)).unwrap();
                DecodedConfigPage::encode_slot(&foreign, 50, 50, Hash128::ZERO)
                    .unwrap()
                    .as_slice()
                    .to_vec()
            }
            8 => {
                let mut ext = payload.to_vec();
                ext.push(0x00);
                stamp_sealed_frame_aligned(PageRole::Config, &ext)
            }
            _ => stamp_sealed_frame_aligned(PageRole::Config, &[]),
        };
        let d = dev.clone();
        let (slots, best) = drive(&mut ex, async move {
            write_aligned_durable(&d, 0, &bad).await;
            (
                read_both_slots(&d, Some(&array_guid)).await.unwrap(),
                read_best(&d, Some(&array_guid)).await.unwrap(),
            )
        });
        assert!(slots[0].is_none(), "variant {variant} must reject Slot A");
        assert_eq!(best.expect("must fall back to Slot B").seqno, 1);
    }

    // Multi-page (256-member) torn write at Slot A falls back cleanly to intact Slot B.
    let wide_meta = large_multi_page_meta();
    let wide_guid = wide_meta.array_guid;
    let wide_slot_b = DecodedConfigPage::encode_slot(&wide_meta, 2, 2, Hash128::ZERO).unwrap();
    let wide_slot_a_new = DecodedConfigPage::encode_slot(&wide_meta, 3, 3, Hash128::ZERO).unwrap();
    assert!(wide_slot_b.len() > PAGE_SIZE);
    let mut torn_page0 = vec![0u8; PAGE_SIZE];
    torn_page0.copy_from_slice(&wide_slot_a_new.as_slice()[..PAGE_SIZE]);
    let wide_dev = SimDev::new(CONFIG_MIN_BYTES, substream(4, "cfg-multipage-torn"));
    let (wide_slots, wide_best) = drive(&mut ex, {
        let d = wide_dev.clone();
        let sb = wide_slot_b.as_slice().to_vec();
        async move {
            write_aligned_durable(&d, CONFIG_SLOT_STRIDE, &sb).await;
            write_page_durable(&d, 0, &torn_page0).await;
            (
                read_both_slots(&d, Some(&wide_guid)).await.unwrap(),
                read_best(&d, Some(&wide_guid)).await.unwrap(),
            )
        }
    });
    assert!(
        wide_slots[0].is_none(),
        "torn multi-page Slot A must be rejected"
    );
    assert_eq!(wide_best.expect("intact multi-page Slot B wins").seqno, 2);

    // 4-case (u64::MAX / MAX-1) CounterOverflow tests via read_agree + roll_forward + update.
    let (m0, m1) = (
        valid_meta.members[0].meta_part_uuid.unwrap(),
        valid_meta.members[1].meta_part_uuid.unwrap(),
    );
    for &(seq, ep) in &[
        (u64::MAX, 1u64),
        (u64::MAX, u64::MAX),
        (u64::MAX - 1, u64::MAX),
        (10, u64::MAX),
    ] {
        let buf = DecodedConfigPage::encode_slot(&valid_meta, seq, ep, Hash128::ZERO).unwrap();
        let bytes = buf.as_slice().to_vec();
        let d = dev.clone();
        let d_stale = SimDev::new(CONFIG_MIN_BYTES, substream(seq ^ ep, "stale"));
        let res = drive(&mut ex, async move {
            write_aligned_durable(&d, 0, &bytes).await;
            let mut m = ConfigMirror::read_agree(
                vec![(d, ReplicaId::Disk(m0)), (d_stale, ReplicaId::Disk(m1))],
                Some(&array_guid),
            )
            .await?;
            let pre_seq = m.seqno();
            let rf = m.roll_forward().await;
            let mut upd = Ok(pre_seq);
            for _ in 0..2 {
                match m
                    .update(|mm| mm.array_name = PoolName::new("bump").unwrap())
                    .await
                {
                    Ok(next_s) => {
                        assert!(next_s > pre_seq, "seqno wrapped: {next_s} <= {pre_seq}");
                        upd = Ok(next_s);
                    }
                    Err(e) => {
                        upd = Err(e);
                        break;
                    }
                }
            }
            rf.and_then(|_| upd.map(|_| ()))
        });
        assert!(
            matches!(res, Err(ConfigStoreError::CounterOverflow)),
            "({seq}, {ep}) -> {res:?}"
        );
    }
}
