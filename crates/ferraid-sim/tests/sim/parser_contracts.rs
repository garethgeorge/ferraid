//! Deterministic parser & on-disk contract matrices.
//!
//! Randomized & coverage-guided parser fuzzing lives in `ferraid_sim::parser_fuzz`
//! and `crates/ferraid-fuzz`. This file pins exact deterministic contracts:
//! 1. `SealedPage` all-zeros / `seal_into` / `ConfigDecodeError` header matrix
//! 2. `RebuildState` hostile wire matrix & `inspect_config_device` `SlotInspectStatus` matrix
//! 3. `IntentLog::open` exact `IntentError::NoValidHeader` geometry & malformed-header matrices
//! 4. Hostile `ArrayMeta` & control-plane RPC JSON documents
//! 5. Slot A rejection / Slot B fallback table (10 header + 11 valid-`payload_hash` payload
//!    defects) & 4-case `(u64::MAX / MAX-1)` `CounterOverflow` tests

use ferraid_core::blockdev::{AlignedBuf, BlockDev};
use ferraid_core::checkpoints::{
    ResumeDecision, TaskCheckpoint, TaskCheckpoints, TaskCheckpointsPage, TaskKind,
    compute_resume_plan,
};
use ferraid_core::config_store::{
    ConfigMirror, ConfigStoreError, ReplicaId, read_best, read_both_slots, write_slot,
};
use ferraid_core::format::config_page::{
    CONFIG_MIN_BYTES, CONFIG_PAYLOAD_LEN, ConfigDecodeError, ConfigPage, SlotInspectStatus,
    inspect_config_device,
};
use ferraid_core::format::sealed::{
    FORMAT_MAGIC, FORMAT_VERSION, PAGE_SIZE, PageRole, SEALED_BODY_LEN, SealedPage,
};
use ferraid_core::intent::{
    IntentBitmapPage, IntentError, IntentHeaderPage, IntentLog, REGIONS_PER_PAGE,
};
use ferraid_core::meta::{
    ARRAY_META_FORMAT_VERSION, ArrayMeta, ConfigPlacement, DEFAULT_IO_ALIGN, Guid, Hash128,
    MAX_ARRAY_NAME_LEN, MAX_MEMBERS, MemberMeta, MemberRole, MemberState, MetaPartUuid,
    PayloadPartUuid, PoolGuid, PoolName,
};
use ferraid_core::parity::{DataSlot, ParityKind};
use ferraid_proto::rpc::{ArrayEvent, RpcRequest, RpcResponse, WireRequest, WireResponse};
use ferraid_sim::parser_fuzz::structured::stamp_sealed_trailer;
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

async fn write_page_durable(dev: &SimDev, off: u64, page: &[u8]) {
    let mut buf = AlignedBuf::new(PAGE_SIZE);
    buf.as_mut_slice().copy_from_slice(page);
    dev.write_at(off, &buf).await.unwrap();
    dev.flush().await.unwrap();
}

#[test]
fn sealed_page_and_config_decode_error_matrix() {
    let meta = sample_meta();
    let guid = meta.array_guid;

    let zeros = [0u8; PAGE_SIZE];
    assert!(SealedPage::open::<ConfigPage>(&zeros).is_none());
    assert!(SealedPage::open::<IntentHeaderPage>(&zeros).is_none());
    assert!(SealedPage::open::<IntentBitmapPage>(&zeros).is_none());
    assert!(SealedPage::open::<TaskCheckpointsPage>(&zeros).is_none());

    let check = |magic: [u8; 8], version: u32, role: u8, err: ConfigDecodeError, check_rb: bool| {
        let mut p = [0u8; PAGE_SIZE];
        p[0..8].copy_from_slice(&magic);
        p[8..12].copy_from_slice(&version.to_le_bytes());
        p[12] = role;
        p[16..32].copy_from_slice(guid.as_bytes());
        stamp_sealed_trailer(&mut p);
        let cp = SealedPage::open::<ConfigPage>(&p).unwrap();
        assert_eq!(cp.decode_and_verify(Some(&guid)), Err(err));
        if check_rb {
            let tc = SealedPage::open::<TaskCheckpointsPage>(&p).unwrap();
            assert!(TaskCheckpoints::try_from_wire(tc).is_none());
        }
    };

    check(
        *b"BADMAGIC",
        FORMAT_VERSION,
        PageRole::Config as u8,
        ConfigDecodeError::BadMagic,
        true,
    );
    for bad_ver in [0u32, FORMAT_VERSION + 1, FORMAT_VERSION + 2, u32::MAX] {
        let err = ConfigDecodeError::UnsupportedFormatVersion(bad_ver);
        check(FORMAT_MAGIC, bad_ver, PageRole::Config as u8, err, true);
    }
    let bad_roles = [
        PageRole::IntentHeader as u8,
        PageRole::IntentBitmap as u8,
        PageRole::TaskCheckpoints as u8,
        0,
        5,
        255,
    ];
    for role in bad_roles {
        let check_rb = role != PageRole::TaskCheckpoints as u8;
        check(
            FORMAT_MAGIC,
            FORMAT_VERSION,
            role,
            ConfigDecodeError::BadRole(role),
            check_rb,
        );
    }

    let cfg = ConfigPage::try_from_meta(&meta, 7, 11, Hash128::ZERO).unwrap();
    let mut exact_out = AlignedBuf::new(PAGE_SIZE);
    SealedPage::seal_into(&cfg, &mut exact_out);
    assert!(SealedPage::open::<ConfigPage>(exact_out.as_slice()).is_some());
    assert_eq!(SEALED_BODY_LEN + 16, PAGE_SIZE);
}

#[test]
fn rebuild_state_and_inspect_config_slot_status_matrix() {
    let mut ex = SimExecutor::from_seed(0xC071_0001);

    for &dev_len in &[0u64, 512, 1024, 3584, 4096, 4096 + 512, 8192] {
        let dev = SimDev::new(dev_len, substream(dev_len, "tiny-inspect"));
        let report = drive(&mut ex, async move { inspect_config_device(&dev).await }).unwrap();
        assert_eq!(report.device_len_bytes, dev_len);
        for (i, slot) in report.slots.iter().enumerate() {
            if dev_len < ((i as u64) + 1) * PAGE {
                assert!(matches!(slot, SlotInspectStatus::OutOfRange));
            } else {
                assert!(matches!(slot, SlotInspectStatus::Blank));
            }
        }
    }

    let valid_tc = sample_task_checkpoints();
    let valid_tc_page = valid_tc.encode_page().unwrap();
    assert_eq!(
        TaskCheckpoints::decode_page(&valid_tc_page),
        Some(valid_tc.clone())
    );

    let cfg_dev = SimDev::new(CONFIG_MIN_BYTES, substream(1, "inspect-matrix-dev"));
    let mut flipped = valid_tc_page;
    flipped[100] ^= 0x01;
    assert!(TaskCheckpoints::decode_page(&flipped).is_none());
    let rep = drive(&mut ex, {
        let d = cfg_dev.clone();
        async move {
            write_page_durable(&d, 0, &flipped).await;
            write_page_durable(&d, PAGE, &valid_tc_page).await;
            inspect_config_device(&d).await
        }
    })
    .unwrap();
    assert!(matches!(rep.slots[0], SlotInspectStatus::ChecksumMismatch));
    assert!(matches!(rep.slots[1], SlotInspectStatus::Invalid { .. }));

    for variant in 0..9usize {
        let mut wire = valid_tc.try_to_wire().unwrap();
        match variant {
            0 => wire.magic = *b"BADMAGIC",
            1 => wire.format_version = (FORMAT_VERSION + 1).into(),
            2 => wire.role = PageRole::Config as u8,
            3 => wire.entries[0].task_kind = 5,
            4 => wire.entries[0].task_kind = 255,
            5 => wire.entries[0].clean_pause = 2,
            6 => wire.entries[0].clean_pause = 255,
            7 => wire.array_guid = [0u8; 16],
            _ => wire.entries[0].new_part_uuid = [0u8; 16],
        }
        let sealed = SealedPage::seal_to_bytes(&wire);
        assert_eq!(
            TaskCheckpoints::decode_page(&sealed),
            None,
            "variant {variant}"
        );
        let d = cfg_dev.clone();
        let rep = drive(&mut ex, async move {
            write_page_durable(&d, 0, &sealed).await;
            inspect_config_device(&d).await
        })
        .unwrap();
        assert!(matches!(rep.slots[0], SlotInspectStatus::Invalid { .. }));
    }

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
fn intent_log_open_hostile_header_matrix() {
    let mut ex = SimExecutor::from_seed(0xC071_0002);
    let uuid = sample_guid(0xCC).0;
    let dev = SimDev::new(8 * PAGE, substream(2, "intent-matrix-dev"));

    let make_hdr = |epoch: u64, rc: u64, rs: u64, clean: u8| IntentHeaderPage {
        magic: FORMAT_MAGIC,
        format_version: FORMAT_VERSION.into(),
        role: PageRole::IntentHeader as u8,
        clean_shutdown: clean,
        reserved: 0u16.into(),
        array_guid: uuid,
        epoch: epoch.into(),
        region_count: rc.into(),
        region_size: rs.into(),
        parity_epoch: 0u64.into(),
        parity_part_uuid: [0x77; 16],
        reserved_tail: [0u8; 4000],
    };
    let assert_no_valid_hdr = |ex: &mut SimExecutor, hdr: &IntentHeaderPage, label: &str| {
        let page = SealedPage::seal_to_bytes(hdr);
        let blank = [0u8; PAGE_SIZE];
        let d = dev.clone();
        let res = drive(ex, async move {
            write_page_durable(&d, 0, &page).await;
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
        let hdr = make_hdr((idx as u64) + 10, rc, rs, (idx % 2) as u8);
        assert_no_valid_hdr(&mut ex, &hdr, &format!("({rc}, {rs})"));
    }

    for variant in 0..11usize {
        let mut hdr = make_hdr(100 + variant as u64, 64, 4096, 1);
        match variant {
            0 => hdr.magic = *b"BADMAGIC",
            1 => hdr.format_version = 0u32.into(),
            2 => hdr.format_version = (FORMAT_VERSION + 2).into(),
            3 => hdr.format_version = (FORMAT_VERSION + 1).into(),
            4 => hdr.role = PageRole::IntentBitmap as u8,
            5 => hdr.role = PageRole::Config as u8,
            6 => hdr.role = 0,
            7 => hdr.role = 255,
            8 => hdr.clean_shutdown = 2,
            9 => hdr.clean_shutdown = 255,
            _ => hdr.epoch = 0u64.into(),
        }
        assert_no_valid_hdr(&mut ex, &hdr, &format!("variant {variant}"));
    }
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
        format!(r#"{{"format_version":1,"array_guid":"{g_arr}","array_name":"{}","region_size":16384,"config_placement":"on_disk","members":[]}}"#, "A".repeat(128 * 1024)).into_bytes(),
        format!(r#"{{"format_version":1,"array_guid":"{g_arr}","array_name":"bad-cfg","region_size":16384,"config_placement":"on_disk","members":[{{"part_uuid":"{g_d0}","role":"data","state":"ok","usable_bytes":1048576,"slot":0,"parity_epoch":0,"has_config":true,"meta_part_uuid":"00000000-0000-0000-0000-000000000000","intent_part_uuid":"00000000-0000-0000-0000-000000000000"}},{{"part_uuid":"{g_p0}","role":"parity","state":"ok","usable_bytes":1048576,"slot":0,"parity_epoch":0,"has_config":true,"meta_part_uuid":"{g_p0_m}","intent_part_uuid":"00000000-0000-0000-0000-000000000000"}}]}}"#).into_bytes(),
        format!(r#"{{"format_version":1,"array_guid":"{g_arr}","array_name":"bad-data-intent","region_size":16384,"config_placement":"on_disk","members":[{{"part_uuid":"{g_d0}","role":"data","state":"ok","usable_bytes":1048576,"slot":0,"parity_epoch":1,"has_config":true,"meta_part_uuid":"{g_d0_m}","intent_part_uuid":"{g_p0_m}"}},{{"part_uuid":"{g_p0}","role":"parity","state":"ok","usable_bytes":1048576,"slot":0,"parity_epoch":0,"has_config":true,"meta_part_uuid":"{g_p0_m}","intent_part_uuid":"00000000-0000-0000-0000-000000000000"}}]}}"#).into_bytes(),
    ];
    for &ia in &[0u32, 1, 511, 512, 4095, 4096, 65536, u32::MAX] {
        for &rs in &[0u64, 1, 4096, 1 << 63, u64::MAX] {
            meta_docs.push(format!(r#"{{"format_version":1,"array_guid":"{g_arr}","array_name":"sz","io_align":{ia},"region_size":{rs},"config_placement":"on_disk","members":[{{"part_uuid":"{g_d0}","role":"data","state":"ok","usable_bytes":1048576,"slot":0,"meta_part_uuid":"{g_d0_m}"}},{{"part_uuid":"{g_p0}","role":"parity","state":"ok","usable_bytes":1048576,"slot":0,"parity_epoch":0,"meta_part_uuid":"{g_p0_m}"}}]}}"#).into_bytes());
        }
    }
    for doc in &meta_docs {
        if let Ok(meta) = serde_json::from_slice::<ArrayMeta>(doc)
            && meta.validate().is_ok()
        {
            assert!(meta.to_layout().is_ok());
            assert!(ConfigPage::try_from_meta(&meta, 1, 1, Hash128::ZERO).is_ok());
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
fn config_slots_hostile_slot_a_fallback_and_counter_overflow() {
    let mut ex = SimExecutor::from_seed(0xC071_0003);
    let valid_meta = sample_meta();
    let array_guid = valid_meta.array_guid;
    let dev = SimDev::new(CONFIG_MIN_BYTES, substream(3, "cfg-slot-contract"));

    drive(&mut ex, {
        let (d, m) = (dev.clone(), valid_meta.clone());
        async move { write_slot(&d, 1, 1, 1, Hash128::ZERO, &m).await }
    })
    .unwrap();

    let valid_page = ConfigPage::try_from_meta(&valid_meta, 50, 50, Hash128::ZERO).unwrap();

    // 10 header defects (0..10) + 10 valid-payload_hash payload defects (10..20) -> Slot A rejected, Slot B fallback.
    let expected_errs = [
        ConfigDecodeError::BadMagic,
        ConfigDecodeError::UnsupportedFormatVersion(FORMAT_VERSION + 1),
        ConfigDecodeError::BadRole(PageRole::TaskCheckpoints as u8),
        ConfigDecodeError::NonZeroReserved,
        ConfigDecodeError::ZeroSeqno,
        ConfigDecodeError::ZeroEpoch,
        ConfigDecodeError::UnexpectedArrayGuid {
            expected: array_guid,
            found: sample_guid(0x99),
        },
        ConfigDecodeError::BadPayloadLen(CONFIG_PAYLOAD_LEN as u16 + 1),
        ConfigDecodeError::BadPayloadHash,
        ConfigDecodeError::NonZeroReserved,
        ConfigDecodeError::NonZeroReserved,
        ConfigDecodeError::NonZeroReserved,
        ConfigDecodeError::BadArrayNameLen((MAX_ARRAY_NAME_LEN as u8) + 1),
        ConfigDecodeError::BadArrayNameUtf8,
        ConfigDecodeError::NonZeroReserved,
        ConfigDecodeError::BadConfigPlacement(99),
        ConfigDecodeError::TooManyMembers(MAX_MEMBERS as u16 + 1),
        ConfigDecodeError::UnknownMemberFlags(0x8000_0000),
        ConfigDecodeError::InvalidMemberSlot(9),
        ConfigDecodeError::NonZeroReserved,
    ];
    for (variant, expected_err) in expected_errs.into_iter().enumerate() {
        let mut p = valid_page;
        match variant {
            0 => p.header.magic = *b"BADMAGIC",
            1 => p.header.format_version = (FORMAT_VERSION + 1).into(),
            2 => p.header.role = PageRole::TaskCheckpoints as u8,
            3 => p.header.reserved0[0] = 7,
            4 => p.header.seqno = 0u64.into(),
            5 => p.header.epoch = 0u64.into(),
            6 => p.header.array_guid = sample_guid(0x99).0,
            7 => p.header.payload_len = (CONFIG_PAYLOAD_LEN as u16 + 1).into(),
            8 => p.header.payload_hash[0] ^= 0xFF,
            9 => p.header.reserved1[3] = 0xAA,
            10 => p.payload.reserved_tail[0] = 0x01,
            11 => p.payload.meta_header.reserved[17] = 0x42,
            12 => p.payload.meta_header.array_name_len = (MAX_ARRAY_NAME_LEN as u8) + 1,
            13 => {
                p.payload.meta_header.array_name_len = 4;
                p.payload.meta_header.array_name[0..4].copy_from_slice(&[0xFF, 0xFE, 0x80, 0x81]);
            }
            14 => {
                p.payload.meta_header.array_name[p.payload.meta_header.array_name_len as usize] =
                    0x20
            }
            15 => p.payload.meta_header.config_placement = 99,
            16 => p.payload.meta_header.member_count = (MAX_MEMBERS as u16 + 1).into(),
            17 => p.payload.members[0].flags = 0x8000_0000u32.into(),
            18 => p.payload.members[2].slot = 9,
            _ => p.payload.members[63].usable_bytes = 4096u64.into(),
        }
        if variant >= 10 {
            p.header.payload_hash = p.payload.hash().0;
        }
        assert_eq!(
            p.decode_and_verify(Some(&array_guid)),
            Err(expected_err),
            "variant {variant}"
        );

        let sealed = SealedPage::seal_to_bytes(&p);
        let d = dev.clone();
        let (slots, best) = drive(&mut ex, async move {
            write_page_durable(&d, 0, &sealed).await;
            (
                read_both_slots(&d, Some(&array_guid)).await.unwrap(),
                read_best(&d, Some(&array_guid)).await.unwrap(),
            )
        });
        assert!(slots[0].is_none(), "variant {variant} must reject Slot A");
        assert_eq!(best.expect("must fall back to Slot B").seqno, 1);
    }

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
        let p = ConfigPage::try_from_meta(&valid_meta, seq, ep, Hash128::ZERO).unwrap();
        let sealed = SealedPage::seal_to_bytes(&p);
        let d = dev.clone();
        let d_stale = SimDev::new(CONFIG_MIN_BYTES, substream(seq ^ ep, "stale"));
        let res = drive(&mut ex, async move {
            write_page_durable(&d, 0, &sealed).await;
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
