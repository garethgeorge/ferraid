//! Deterministic v2 parser & on-disk contract matrices.
//!
//! 1. 258-member multi-page torn Slot A -> Slot B fallback (`CONFIG_SLOT_BYTES`)
//! 2. Truncated-device `inspect_config_device` geometry (`OutOfRange` vs `Blank` vs `Invalid`)
//! 3. `DecodedTaskCheckpoints` A/B matrix (incl. `entries: []` + `last_sweep: Some(...)`)
//! 4. Hostile `IntentLog::open` header matrix (geometry + CBOR + framing)
//! 5. Hostile `ArrayMeta` & control-plane RPC JSON documents
//! 6. Slot A CBOR defect fallback + 4-case `(u64::MAX / MAX-1)` `CounterOverflow`

use ciborium::Value;
use ferraid_core::array::status::{JobTerminalState, LastSweepSummary, OpKind};
use ferraid_core::checkpoints::{
    CHECKPOINTS_LAYOUT, CHECKPOINTS_MIN_BYTES, DecodedTaskCheckpoints, TaskCheckpoint,
    TaskCheckpoints, TaskKind, read_checkpoints_dev, write_checkpoints_dev,
};
use ferraid_core::config_store::{
    ConfigMirror, ConfigStoreError, ReplicaId, read_best, read_both_slots, write_slot,
};
use ferraid_core::format::ab_slot::Slot;
use ferraid_core::format::config_page::{
    CONFIG_MIN_BYTES, CONFIG_SLOT_BYTES, ConfigDecodeError, DecodedConfigPage, SlotInspectStatus,
    inspect_config_device,
};
use ferraid_core::format::sealed::{CborError, FrameError, PAGE_SIZE, PageRole};
use ferraid_core::intent::{
    IntentError, IntentLog, IntentParams, REGIONS_PER_PAGE, encode_intent_header_page,
};
use ferraid_core::meta::{
    ARRAY_META_FORMAT_VERSION, ArrayMeta, ConfigPlacement, DEFAULT_IO_ALIGN, Guid, Hash128,
    IntentPartUuid, MAX_MEMBERS, MemberMeta, MemberState, MetaPartUuid, PayloadPartUuid, PoolGuid,
    PoolName,
};
use ferraid_core::parity::{DataSlot, ParityKind};
use ferraid_proto::rpc::{ArrayEvent, RpcRequest, RpcResponse, WireRequest, WireResponse};
use ferraid_sim::parser_fuzz::structured::{
    extract_frame_payload, mutate_cbor_map, mutate_cbor_submap, mutate_sealed_header,
    set_cbor_field, stamp_sealed_frame, write_aligned_durable,
};
use ferraid_sim::testkit::drive;
use ferraid_sim::{SimDev, SimExecutor, substream};

const PAGE: u64 = PAGE_SIZE as u64;

fn guid(tag: u8, idx: u16) -> Guid {
    let mut b = [0u8; 16];
    b[0] = tag;
    b[14..16].copy_from_slice(&idx.to_be_bytes());
    Guid(b)
}

fn make_meta(n_data: u16, n_parity: u16, name: &str) -> ArrayMeta {
    let mut members = Vec::with_capacity((n_data + n_parity) as usize);
    for i in 0..n_data {
        let pu = PayloadPartUuid::try_new(guid(0x10, i + 1)).unwrap();
        let mu = Some(MetaPartUuid::try_new(guid(0x20, i + 1)).unwrap());
        let slot = DataSlot::new(i as u8).unwrap();
        members.push(MemberMeta::new_data(pu, slot, MemberState::Ok, 1 << 20, mu));
    }
    for j in 0..n_parity {
        let pu = PayloadPartUuid::try_new(guid(0x30, j + 1)).unwrap();
        let mu = Some(MetaPartUuid::try_new(guid(0x40, j + 1)).unwrap());
        let iu = Some(IntentPartUuid::try_new(guid(0x50, j + 1)).unwrap());
        let kind = ParityKind::try_from(j as u8).unwrap();
        members.push(MemberMeta::new_parity(
            pu,
            kind,
            MemberState::Ok,
            1 << 20,
            j as u64,
            mu,
            iu,
        ));
    }
    ArrayMeta {
        format_version: ARRAY_META_FORMAT_VERSION,
        array_guid: PoolGuid::try_new(guid(0xAA, n_data)).unwrap(),
        array_name: PoolName::new(name).unwrap(),
        region_size: 16384,
        io_align: DEFAULT_IO_ALIGN,
        config_placement: ConfigPlacement::OnDisk,
        members,
    }
}

#[test]
fn multipage_258_member_torn_slot_a_fallback_and_truncated_inspect() {
    let mut ex = SimExecutor::from_seed(0xC071_0001);
    let wide = make_meta(255, 3, "wide258");
    assert_eq!(wide.members.len(), MAX_MEMBERS);
    let slot_v1 = DecodedConfigPage::encode_slot(&wide, 1, 1, Hash128::ZERO).unwrap();
    let mut wide_v2 = wide.clone();
    wide_v2.array_name = PoolName::new("wide258v2").unwrap();
    let slot_v2 = DecodedConfigPage::encode_slot(&wide_v2, 2, 2, Hash128::ZERO).unwrap();
    assert!(slot_v1.len() > PAGE_SIZE && (slot_v1.len() as u64) <= CONFIG_SLOT_BYTES);

    let mut torn_v2 = vec![0u8; slot_v2.len()];
    torn_v2[..PAGE_SIZE].copy_from_slice(&slot_v2.as_slice()[..PAGE_SIZE]);

    let dev = SimDev::new(CONFIG_MIN_BYTES, substream(1, "wide-torn"));
    let (rep, best, both) = drive(&mut ex, {
        let (d, array_guid, s1) = (dev.clone(), wide.array_guid, slot_v1.as_slice().to_vec());
        async move {
            write_aligned_durable(&d, 0, &torn_v2).await;
            write_aligned_durable(&d, CONFIG_SLOT_BYTES, &s1).await;
            (
                inspect_config_device(&d).await.unwrap(),
                read_best(&d, Some(&array_guid)).await.unwrap(),
                read_both_slots(&d, Some(&array_guid)).await.unwrap(),
            )
        }
    });
    assert!(matches!(rep.slots[0], SlotInspectStatus::ChecksumMismatch));
    assert!(matches!(rep.slots[1], SlotInspectStatus::Valid(ref d) if d.seqno == 1));
    assert_eq!(rep.active_slot, Some(1));
    assert!(both[0].is_none() && best.unwrap().meta == wide);

    #[rustfmt::skip]
    let lens = [
        0u64, 512, PAGE - 512, PAGE, 8192, CONFIG_SLOT_BYTES,
        CONFIG_SLOT_BYTES + PAGE - 512, CONFIG_SLOT_BYTES + PAGE, CONFIG_MIN_BYTES,
    ];
    for dev_len in lens {
        let d = SimDev::new(dev_len, substream(dev_len, "trunc-inspect"));
        let r = drive(&mut ex, async move { inspect_config_device(&d).await }).unwrap();
        assert_eq!(r.device_len_bytes, dev_len);
        assert_eq!(
            matches!(r.slots[0], SlotInspectStatus::OutOfRange),
            dev_len < PAGE
        );
        assert_eq!(
            matches!(r.slots[1], SlotInspectStatus::OutOfRange),
            dev_len < CONFIG_SLOT_BYTES + PAGE
        );
    }

    let tiny = SimDev::new(PAGE, substream(99, "tiny-multipage"));
    let r = drive(&mut ex, async move {
        write_aligned_durable(&tiny, 0, &slot_v1.as_slice()[..PAGE_SIZE]).await;
        inspect_config_device(&tiny).await
    })
    .unwrap();
    assert!(matches!(r.slots[0], SlotInspectStatus::Invalid { .. }));
    assert!(matches!(r.slots[1], SlotInspectStatus::OutOfRange));
}

#[test]
fn task_checkpoints_ab_and_last_sweep_matrix() {
    let mut ex = SimExecutor::from_seed(0xC071_0002);
    let pool_guid = PoolGuid::try_new(guid(0xAA, 1)).unwrap();
    let sweep = |op, terminal| LastSweepSummary {
        op,
        finished_at_unix_ms: 1_700_000_000_000,
        duration_ms: 420,
        clean_bytes: 65536,
        mismatched_bytes: 0,
        repaired_parity: 0,
        repaired_bytes: 0,
        terminal,
    };

    let dev = SimDev::new(CHECKPOINTS_MIN_BYTES, substream(2, "cp-ab"));
    let fail = JobTerminalState::Failed {
        message: "eio".into(),
    };
    let st1 = TaskCheckpoints {
        array_guid: pool_guid,
        entries: Vec::new(),
        last_sweep: Some(sweep(OpKind::Scrub, fail)),
    };
    let st2 = TaskCheckpoints {
        array_guid: pool_guid,
        entries: vec![TaskCheckpoint {
            task_kind: TaskKind::RebuildData,
            clean_pause: false,
            phase: 0,
            old_part_uuid: PayloadPartUuid::try_new(guid(0x10, 1)).unwrap(),
            new_part_uuid: PayloadPartUuid::try_new(guid(0x40, 1)).unwrap(),
            new_meta_part_uuid: Some(MetaPartUuid::try_new(guid(0x41, 1)).unwrap()),
            new_intent_part_uuid: None,
            cursor_bytes: 128 * 4096,
            parity_epoch: 0,
        }],
        last_sweep: Some(sweep(OpKind::Verify, JobTerminalState::Succeeded)),
    };
    let (ep1, ep2, read2) = drive(&mut ex, {
        let (d, s1, s2) = (dev.clone(), st1.clone(), st2.clone());
        async move {
            let e1 = write_checkpoints_dev(&d, &s1).await.unwrap();
            let e2 = write_checkpoints_dev(&d, &s2).await.unwrap();
            let (_, dec) = read_checkpoints_dev(&d, Some(pool_guid))
                .await
                .unwrap()
                .unwrap();
            (e1, e2, dec)
        }
    });
    assert!(ep2 > ep1 && read2.epoch == ep2 && read2.state == st2);

    let encode_cp = |epoch| {
        DecodedTaskCheckpoints {
            epoch,
            state: st1.clone(),
        }
        .encode_slot()
        .unwrap()
    };
    let hi_slot = encode_cp(ep2 + 10);
    let orig_cbor = extract_frame_payload(hi_slot.as_slice());
    let slot_b_off = CHECKPOINTS_LAYOUT.slot_off(Slot::B);
    let slot_a_bytes = encode_cp(5).as_slice().to_vec();

    for bad_op in ["resync", "rebuild", "idle_clear", "clear", "sync_parity"] {
        let cbor = mutate_cbor_map(orig_cbor, |m| {
            mutate_cbor_submap(m, "last_sweep", |sw| {
                set_cbor_field(sw, "op", Value::Text(bad_op.into()))
            });
        });
        let bad = stamp_sealed_frame(PageRole::TaskCheckpoints, &cbor);
        assert!(DecodedTaskCheckpoints::decode_slot(bad.as_slice(), Some(pool_guid)).is_none());
        let (d, a) = (dev.clone(), slot_a_bytes.clone());
        let (_, best) = drive(&mut ex, async move {
            write_aligned_durable(&d, 0, &a).await;
            write_aligned_durable(&d, slot_b_off, bad.as_slice()).await;
            read_checkpoints_dev(&d, Some(pool_guid))
                .await
                .unwrap()
                .unwrap()
        });
        assert_eq!((best.epoch, best.state), (5, st1.clone()));
    }
}

#[test]
fn intent_log_open_hostile_header_matrix() {
    let mut ex = SimExecutor::from_seed(0xC071_0003);
    let dev = SimDev::new(8 * PAGE, substream(3, "intent-matrix"));
    let params = IntentParams::new(guid(0xCC, 1).0, [0x77; 16], 4096, 64);
    let valid_hdr = encode_intent_header_page(&params, 10, true).unwrap();
    let orig_cbor = extract_frame_payload(valid_hdr.as_slice());

    let assert_no_hdr = |ex: &mut SimExecutor, frame: &[u8], label: &str| {
        let (d, f) = (dev.clone(), frame.to_vec());
        let res = drive(ex, async move {
            write_aligned_durable(&d, 0, &f).await;
            write_aligned_durable(&d, PAGE, &[0u8; PAGE_SIZE]).await;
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
        (0, 0), (0, 4096), (1, 0), (1, 3), (4, 4097), (16, 12288), (u64::MAX, 4096),
        (u64::MAX, u64::MAX), (1u64 << 63, 2), (3 * REGIONS_PER_PAGE + 1, 4096),
    ];
    for &(rc, rs) in hostile_pairs {
        let cbor = mutate_cbor_map(orig_cbor, |m| {
            set_cbor_field(m, "region_count", Value::from(rc));
            set_cbor_field(m, "region_size", Value::from(rs));
        });
        assert_no_hdr(
            &mut ex,
            stamp_sealed_frame(PageRole::IntentHeader, &cbor).as_slice(),
            &format!("({rc},{rs})"),
        );
    }
    for mode in 0..8u8 {
        let mut f = valid_hdr.as_slice().to_vec();
        mutate_sealed_header(&mut f, mode);
        assert_no_hdr(&mut ex, &f, &format!("hdr_mode_{mode}"));
    }
    let field_cases = [
        ("epoch", Value::from(0u64)),
        ("array_guid", Value::Bytes(vec![0u8; 16])),
        ("parity_part_uuid", Value::Bytes(vec![0u8; 16])),
        ("clean_shutdown", Value::from(2u8)),
        ("extra", Value::Bool(true)),
    ];
    for (key, val) in field_cases {
        let cbor = mutate_cbor_map(orig_cbor, |m| set_cbor_field(m, key, val));
        let frame = stamp_sealed_frame(PageRole::IntentHeader, &cbor);
        assert_no_hdr(&mut ex, frame.as_slice(), key);
    }
}

#[test]
fn hostile_array_meta_and_rpc_json_docs() {
    let valid_meta = make_meta(2, 1, "tank");
    assert_eq!(
        serde_json::from_slice::<ArrayMeta>(&serde_json::to_vec(&valid_meta).unwrap()).unwrap(),
        valid_meta
    );

    let (ga, gd, gm, gp, gpm) = (
        guid(0xAA, 2),
        guid(0x10, 1),
        guid(0x20, 1),
        guid(0x30, 1),
        guid(0x40, 1),
    );
    let deep_arr = format!("{}{}", "[".repeat(500), "]".repeat(500)).into_bytes();
    let deep_obj = format!("{}{}", "{\"a\":".repeat(500), "0}".repeat(500)).into_bytes();
    let big_name = format!(
        r#"{{"format_version":2,"array_guid":"{ga}","array_name":"{}","region_size":16384,"config_placement":"on_disk","members":[]}}"#,
        "A".repeat(128 * 1024)
    );
    #[rustfmt::skip]
    let mut docs: Vec<Vec<u8>> = vec![
        b"".into(), b"{}".into(), b"null".into(), b"[]".into(), b"\xff\xfe\xfd\x00".into(),
        deep_arr.clone(), deep_obj.clone(), big_name.into_bytes(),
    ];
    for ia in [0u32, 1, 511, 512, 4096, u32::MAX] {
        for rs in [0u64, 1, 4096, u64::MAX] {
            docs.push(format!(r#"{{"format_version":2,"array_guid":"{ga}","array_name":"sz","io_align":{ia},"region_size":{rs},"config_placement":"on_disk","members":[{{"part_uuid":"{gd}","role":"data","state":"ok","usable_bytes":1048576,"slot":0,"meta_part_uuid":"{gm}"}},{{"part_uuid":"{gp}","role":"parity","state":"ok","usable_bytes":1048576,"slot":0,"parity_epoch":0,"meta_part_uuid":"{gpm}"}}]}}"#).into_bytes());
        }
    }
    for doc in &docs {
        if let Ok(meta) = serde_json::from_slice::<ArrayMeta>(doc)
            && meta.validate().is_ok()
        {
            assert!(meta.to_layout().is_ok());
            assert!(DecodedConfigPage::encode_slot(&meta, 1, 1, Hash128::ZERO).is_ok());
        }
    }
    let huge_err =
        format!(r#"{{"Error":{{"message":"{}"}}}}"#, "X".repeat(128 * 1024)).into_bytes();
    #[rustfmt::skip]
    let rpc_docs: [&[u8]; 11] = [
        b"", b"null", b"{}", b"[]", b"\"Unknown\"", b"{\"Fail\":{}}",
        b"\"Ping\" trailing", b"\x80\x81\xfe\xff", &deep_arr, &deep_obj, &huge_err,
    ];
    for buf in rpc_docs {
        let _ = (
            serde_json::from_slice::<RpcRequest>(buf),
            serde_json::from_slice::<RpcResponse>(buf),
            serde_json::from_slice::<WireRequest>(buf),
            serde_json::from_slice::<WireResponse>(buf),
            serde_json::from_slice::<ArrayEvent>(buf),
        );
    }
}

#[test]
fn config_slots_defect_fallback_and_counter_overflow() {
    let mut ex = SimExecutor::from_seed(0xC071_0004);
    let valid_meta = make_meta(2, 1, "tank");
    let array_guid = valid_meta.array_guid;
    let dev = SimDev::new(CONFIG_MIN_BYTES, substream(4, "cfg-slot-contract"));
    drive(&mut ex, {
        let (d, m) = (dev.clone(), valid_meta.clone());
        async move { write_slot(&d, 1, 1, 1, Hash128::ZERO, &m).await }
    })
    .unwrap();

    let base_slot = DecodedConfigPage::encode_slot(&valid_meta, 50, 50, Hash128::ZERO).unwrap();
    let orig_cbor = extract_frame_payload(base_slot.as_slice());

    type ErrPred = fn(&FrameError<ConfigDecodeError>) -> bool;
    #[rustfmt::skip]
    let cases: [(&str, Vec<u8>, ErrPred); 4] = [
        ("zero_seqno", mutate_cbor_map(orig_cbor, |m| set_cbor_field(m, "seqno", Value::from(0u64))), |e| matches!(e, FrameError::Payload(ConfigDecodeError::ZeroSeqno))),
        ("unknown", mutate_cbor_map(orig_cbor, |m| set_cbor_field(m, "extra", Value::Bool(true))), |e| matches!(e, FrameError::Payload(ConfigDecodeError::Cbor(_)))),
        ("trailing", [orig_cbor, &[0]].concat(), |e| matches!(e, FrameError::Payload(ConfigDecodeError::Cbor(CborError::TrailingBytes)))),
        ("foreign", mutate_cbor_map(orig_cbor, |m| mutate_cbor_submap(m, "meta", |mm| set_cbor_field(mm, "array_guid", Value::Bytes(guid(0x99, 1).0.to_vec())))), |e| matches!(e, FrameError::Payload(ConfigDecodeError::UnexpectedArrayGuid { .. }))),
    ];
    for (label, cbor, pred) in cases {
        let frame = stamp_sealed_frame(PageRole::Config, &cbor);
        let err = DecodedConfigPage::decode_slot(frame.as_slice(), Some(array_guid)).unwrap_err();
        assert!(pred(&err), "{label}: unexpected {err:?}");
        let d = dev.clone();
        let (slots, best) = drive(&mut ex, async move {
            write_aligned_durable(&d, 0, frame.as_slice()).await;
            (
                read_both_slots(&d, Some(&array_guid)).await.unwrap(),
                read_best(&d, Some(&array_guid)).await.unwrap(),
            )
        });
        assert!(slots[0].is_none(), "{label} must reject Slot A");
        assert_eq!(best.expect("fallback to Slot B").seqno, 1);
    }

    let m0 = valid_meta.members[0].meta_part_uuid.unwrap();
    let m1 = valid_meta.members[1].meta_part_uuid.unwrap();
    let overflow_pairs = [
        (u64::MAX, 1u64),
        (u64::MAX, u64::MAX),
        (u64::MAX - 1, u64::MAX),
        (10, u64::MAX),
    ];
    for (seq, ep) in overflow_pairs {
        let frame = DecodedConfigPage::encode_slot(&valid_meta, seq, ep, Hash128::ZERO).unwrap();
        let d = dev.clone();
        let d_stale = SimDev::new(CONFIG_MIN_BYTES, substream(seq ^ ep, "stale"));
        let res = drive(&mut ex, async move {
            write_aligned_durable(&d, 0, frame.as_slice()).await;
            let reps = vec![(d, ReplicaId::Disk(m0)), (d_stale, ReplicaId::Disk(m1))];
            let mut m = ConfigMirror::read_agree(reps, Some(&array_guid)).await?;
            let pre_seq = m.seqno();
            m.roll_forward().await?;
            for _ in 0..2 {
                let next_s = m
                    .update(|mm| mm.array_name = PoolName::new("bump").unwrap())
                    .await?;
                assert!(next_s > pre_seq);
            }
            Ok(())
        });
        assert!(matches!(res, Err(ConfigStoreError::CounterOverflow)));
    }
}
