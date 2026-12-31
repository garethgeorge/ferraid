//! Pure, panic-free `&[u8]` parser fuzz entrypoints and deterministic
//! `ChaCha8Rng` parser fuzz driver for v2 `FERRAID\0` metadata formats.
//!
//! All seven `fuzz_*_bytes` functions serve BOTH coverage-guided libFuzzer
//! (Bolero targets in `crates/ferraid-fuzz`) and host-native deterministic
//! fuzzing via [`fuzz_parsers_one`].
//!
//! Determinism: `fuzz_parsers_one` uses strictly `ChaCha8Rng` via
//! [`crate::substream`]; zero wall clock, zero OS entropy, zero `SmallRng`.

use std::panic::{AssertUnwindSafe, catch_unwind};

use arbitrary::Unstructured;
use ferraid_core::array::status::{JobTerminalState, LastSweepSummary, OpKind};
use ferraid_core::array::{ArrayStats, DiskHealth};
use ferraid_core::blockdev::AlignedBuf;
use ferraid_core::checkpoints::{
    CLEAR_PHASE_PARITY_TAIL, DecodedTaskCheckpoints, TaskCheckpoint, TaskCheckpoints, TaskKind,
    compute_resume_plan,
};
use ferraid_core::config_store::{ConfigMirror, ReplicaId, read_best, read_both_slots};
use ferraid_core::disk::DiskMetrics;
use ferraid_core::disk_ref::DiskRef;
use ferraid_core::format::config_page::{
    CONFIG_MIN_BYTES, CONFIG_SLOT_BYTES, DecodedConfigPage, canonical_meta_hash,
    inspect_config_device,
};
use ferraid_core::format::sealed::{PAGE_SIZE, PageRole, SEALED_HEADER_LEN};
use ferraid_core::intent::{
    IntentBitmapBody, IntentLog, IntentParams, decode_intent_bitmap_page,
    decode_intent_header_page, encode_intent_bitmap_page, encode_intent_header_page,
};
use ferraid_core::meta::{
    ARRAY_META_FORMAT_VERSION, ArrayMeta, ConfigPlacement, DEFAULT_IO_ALIGN, Guid, Hash128,
    IntentPartUuid, MemberMeta, MemberRole, MemberState, MetaPartUuid, PayloadPartUuid, PoolGuid,
    PoolName,
};
use ferraid_core::parity::{DataSlot, ParityKind};
use ferraid_proto::rpc::{
    ArrayEvent, ConfirmFlags, JobAction, JobHandle, LatencyHist, PlanAction, RpcErrorCode,
    RpcRequest, RpcResponse, StatusInfo, VdevStatus, WireHeader, WireRequest, WireResponse,
};
use ferraid_proto::status::{ArrayState, ArrayStatus, MemberStatus, MetadataStatus};
use ferraid_proto::telemetry::{ArrayLiveTotals, DiskLiveRates, DiskOsRates, MetricsSample};
use rand::Rng;
use rand_chacha::ChaCha8Rng;

use crate::fuzz::Failure;
use crate::testkit::{drive, mutate_bytes};
use crate::{SimDev, SimExecutor, substream};

use structured::write_aligned_durable;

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

fn sample_guid(seed: u8) -> Guid {
    Guid(std::array::from_fn(|i| seed.wrapping_add(i as u8)))
}

fn sample_meta() -> ArrayMeta {
    let pu = |s| PayloadPartUuid::try_new(sample_guid(s)).unwrap();
    let mu = |s| Some(MetaPartUuid::try_new(sample_guid(s)).unwrap());
    let iu = |s| Some(IntentPartUuid::try_new(sample_guid(s)).unwrap());
    ArrayMeta {
        format_version: ARRAY_META_FORMAT_VERSION,
        config_placement: ConfigPlacement::OnDisk,
        array_guid: PoolGuid::try_new(sample_guid(0xAA)).unwrap(),
        array_name: PoolName::new("tank").unwrap(),
        region_size: 16384,
        io_align: DEFAULT_IO_ALIGN,
        members: vec![
            MemberMeta::new_data(
                pu(0x10),
                DataSlot::new(0).unwrap(),
                MemberState::Ok,
                1 << 20,
                mu(0x50),
            ),
            MemberMeta::new_data(
                pu(0x20),
                DataSlot::new(1).unwrap(),
                MemberState::Ok,
                1 << 20,
                mu(0x60),
            ),
            MemberMeta::new_parity(
                pu(0x30),
                ParityKind::P,
                MemberState::Ok,
                1 << 20,
                0,
                mu(0x70),
                iu(0x80),
            ),
        ],
    }
}

fn sample_last_sweep(op: OpKind) -> LastSweepSummary {
    LastSweepSummary {
        op,
        finished_at_unix_ms: 1_700_000_000_000,
        duration_ms: 12_345,
        clean_bytes: 1 << 20,
        mismatched_bytes: 0,
        repaired_parity: 0,
        repaired_bytes: 0,
        terminal: JobTerminalState::Succeeded,
    }
}

struct SampleFrames {
    meta_json: Vec<u8>,
    cfg_slot: AlignedBuf,
    cp_rebuild: AlignedBuf,
    cp_sync_clear: AlignedBuf,
    cp_empty_sweep: AlignedBuf,
    ih_page: AlignedBuf,
    bm_page: AlignedBuf,
}

fn sample_frames() -> SampleFrames {
    let meta = sample_meta();
    let enc_cp = |epoch, entries, last_sweep| {
        DecodedTaskCheckpoints {
            epoch,
            state: TaskCheckpoints {
                array_guid: meta.array_guid,
                entries,
                last_sweep,
            },
        }
        .encode_slot()
        .unwrap()
    };
    let (m0, m1, m2) = (&meta.members[0], &meta.members[1], &meta.members[2]);
    let mk_cp = |task_kind, clean_pause, phase, old, new, mu, iu, cursor_bytes| TaskCheckpoint {
        task_kind,
        clean_pause,
        phase,
        old_part_uuid: old,
        new_part_uuid: new,
        new_meta_part_uuid: mu,
        new_intent_part_uuid: iu,
        cursor_bytes,
        parity_epoch: 0,
    };
    let ih_params = IntentParams::new(
        *meta.array_guid.as_bytes(),
        *m1.part_uuid.as_bytes(),
        16384,
        16,
    );
    let new_pu = PayloadPartUuid::try_new(sample_guid(0x77)).unwrap();
    let new_mu = Some(MetaPartUuid::try_new(sample_guid(0x88)).unwrap());
    let cp_rebuild = enc_cp(
        1,
        vec![mk_cp(
            TaskKind::RebuildData,
            false,
            0,
            m0.part_uuid,
            new_pu,
            new_mu,
            None,
            2 * 4096,
        )],
        None,
    );
    let cp_sync_clear = enc_cp(
        2,
        vec![
            mk_cp(
                TaskKind::SyncParity,
                true,
                0,
                m2.part_uuid,
                m2.part_uuid,
                m2.meta_part_uuid,
                m2.intent_part_uuid(),
                4 * 4096,
            ),
            mk_cp(
                TaskKind::ClearData,
                false,
                CLEAR_PHASE_PARITY_TAIL,
                m1.part_uuid,
                m1.part_uuid,
                m1.meta_part_uuid,
                None,
                8 * 4096,
            ),
        ],
        Some(sample_last_sweep(OpKind::Verify)),
    );
    let cp_empty_sweep = enc_cp(3, Vec::new(), Some(sample_last_sweep(OpKind::Scrub)));
    SampleFrames {
        meta_json: serde_json::to_vec(&meta).unwrap(),
        cfg_slot: DecodedConfigPage::encode_slot(&meta, 1, 1, Hash128::ZERO).unwrap(),
        cp_rebuild,
        cp_sync_clear,
        cp_empty_sweep,
        ih_page: encode_intent_header_page(&ih_params, 1, true).unwrap(),
        bm_page: encode_intent_bitmap_page(*meta.array_guid.as_bytes(), 2, &[0x01, 0x04, 0xFF]),
    }
}

fn flip_guid_bytes(mut b: [u8; 16]) -> [u8; 16] {
    b[0] ^= 0xFF;
    if b == [0u8; 16] {
        b[1] = 1;
    }
    b
}

fn exercise_resume_plan(doc: &TaskCheckpoints) {
    let (dirty, extreme) = ([0u64, 2, 5], [0u64, 1, u64::MAX]);
    for st in &doc.entries {
        let role = st.task_kind.member_role();
        for ms in [
            MemberState::Ok,
            MemberState::Failed,
            MemberState::Clearing,
            MemberState::Syncing,
        ] {
            let _ = compute_resume_plan(st, role, ms, st.parity_epoch, Some(&dirty), 16384);
            let _ = compute_resume_plan(st, role, ms, st.parity_epoch.wrapping_add(1), None, 0);
        }
        let _ = compute_resume_plan(
            st,
            role,
            MemberState::Failed,
            u64::MAX,
            Some(&extreme),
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
    }
}

fn check_config_slot(buf: &[u8]) {
    if let Ok(dec) = DecodedConfigPage::decode_slot(buf, None) {
        assert_eq!(canonical_meta_hash(&dec.meta).ok(), Some(dec.payload_hash));
        let _ = DecodedConfigPage::decode_slot(buf, Some(dec.meta.array_guid));
        let other =
            PoolGuid::try_new(Guid(flip_guid_bytes(*dec.meta.array_guid.as_bytes()))).unwrap();
        assert!(DecodedConfigPage::decode_slot(buf, Some(other)).is_err());
    }
}

fn decode_all_roles(buf: &[u8]) {
    check_config_slot(buf);
    let _ = (
        decode_intent_header_page(buf, 6 * PAGE),
        decode_intent_bitmap_page(buf, DEFAULT_UUID),
    );
    if let Some(dec) = DecodedTaskCheckpoints::decode_slot(buf, None) {
        let re = dec.encode_slot().expect("decoded checkpoints encode");
        assert_eq!(
            DecodedTaskCheckpoints::decode_slot(re.as_slice(), None),
            Some(dec)
        );
    }
}

/// Fuzz target 1: v2 `SealedFrame` across all 4 `PageRole`s, header/padding
/// mutations, torn frames, and `IntentBitmapCodec` round-trip.
pub fn fuzz_sealed_page_bytes(data: &[u8]) {
    decode_all_roles(data);

    let mut u = Unstructured::new(data);
    let payload = structured::draw_payload_bytes(&mut u, 2 * PAGE_SIZE - SEALED_HEADER_LEN);
    let mut_mode = u.arbitrary::<u8>().unwrap_or(0) % 8;
    for role in [
        PageRole::Config,
        PageRole::IntentHeader,
        PageRole::IntentBitmap,
        PageRole::TaskCheckpoints,
    ] {
        let mut frame = structured::stamp_sealed_frame(role, &payload);
        decode_all_roles(frame.as_slice());
        structured::mutate_sealed_header(frame.as_mut_slice(), mut_mode);
        decode_all_roles(frame.as_slice());
    }

    let bm = IntentBitmapBody::new(DEFAULT_UUID, 1, data);
    let sealed_bm = encode_intent_bitmap_page(DEFAULT_UUID, 1, data);
    assert_eq!(
        decode_intent_bitmap_page(sealed_bm.as_slice(), DEFAULT_UUID),
        Some(bm)
    );

    if data.len() >= PAGE_SIZE {
        let frame_len = data.len().min(2 * PAGE_SIZE).next_multiple_of(PAGE_SIZE);
        let split = u
            .int_in_range(1..=(data.len().min(frame_len) - 1))
            .unwrap_or(PAGE_SIZE / 2);
        let mut torn = vec![0u8; frame_len];
        torn[..split].copy_from_slice(&data[..split]);
        if !u.arbitrary().unwrap_or(true) {
            torn[split..].fill(u.arbitrary().unwrap_or(0xA5));
        }
        decode_all_roles(&torn);
    }
}

/// Fuzz target 2: v2 `DecodedConfigPage::decode_slot`, `inspect_config_device`,
/// positive round-trip on `Unstructured`-drawn `ArrayMeta`, and A/B fallback.
pub fn fuzz_config_page_bytes(data: &[u8]) {
    check_config_slot(data);

    let mut u = Unstructured::new(data);
    let payload = structured::draw_payload_bytes(&mut u, 2 * PAGE_SIZE - SEALED_HEADER_LEN);
    let frame = structured::stamp_sealed_frame(PageRole::Config, &payload);
    check_config_slot(frame.as_slice());

    let meta = structured::draw_valid_array_meta(&mut u);
    let seqno = 1 + u.int_in_range(0..=32u64).unwrap_or(0);
    let epoch = u.int_in_range(1..=1024u64).unwrap_or(1);
    let slot = DecodedConfigPage::encode_slot(&meta, seqno, epoch, Hash128::ZERO).unwrap();
    let dec = DecodedConfigPage::decode_slot(slot.as_slice(), Some(meta.array_guid)).unwrap();
    assert_eq!((&dec.meta, dec.seqno, dec.epoch), (&meta, seqno, epoch));

    let corrupt =
        structured::draw_corrupt_higher_epoch_config_slot(&mut u, &meta, seqno + 1, epoch + 1);
    structured::assert_config_ab_corrupt_higher_epoch_fallback(
        &meta,
        seqno,
        epoch,
        corrupt.as_slice(),
    );

    let mut ex = SimExecutor::from_seed(0xC06F_1001);
    let dev = SimDev::new(CONFIG_MIN_BYTES, substream(0x41, "inspect-fuzz"));
    drive(&mut ex, async move {
        write_aligned_durable(&dev, 0, frame.as_slice()).await;
        write_aligned_durable(&dev, CONFIG_SLOT_BYTES, corrupt.as_slice()).await;
        let _ = inspect_config_device(&dev).await;
    });
}

/// Fuzz target 3: v2 `DecodedTaskCheckpoints::decode_slot`, `last_sweep`
/// validation (`Scrub`/`Verify` + empty `entries`), A/B fallback, and `compute_resume_plan`.
pub fn fuzz_task_checkpoints_bytes(data: &[u8]) {
    if let Some(raw) = DecodedTaskCheckpoints::decode_slot(data, None) {
        exercise_resume_plan(&raw.state);
    }
    let mut u = Unstructured::new(data);
    let payload = structured::draw_payload_bytes(&mut u, 2 * PAGE_SIZE - SEALED_HEADER_LEN);
    let frame = structured::stamp_sealed_frame(PageRole::TaskCheckpoints, &payload);
    if let Some(dec) = DecodedTaskCheckpoints::decode_slot(frame.as_slice(), None) {
        let re = dec.encode_slot().expect("decoded checkpoints encode");
        assert_eq!(
            DecodedTaskCheckpoints::decode_slot(re.as_slice(), None).as_ref(),
            Some(&dec)
        );
        exercise_resume_plan(&dec.state);
    }

    let epoch = u.int_in_range(1..=1024u64).unwrap_or(1);
    let valid = DecodedTaskCheckpoints {
        epoch,
        state: structured::draw_valid_task_checkpoints(&mut u),
    };
    let enc = valid.encode_slot().expect("valid checkpoints encode");
    let rt =
        DecodedTaskCheckpoints::decode_slot(enc.as_slice(), Some(valid.state.array_guid)).unwrap();
    assert_eq!(rt, valid);
    exercise_resume_plan(&rt.state);

    let corrupt =
        structured::draw_corrupt_higher_epoch_checkpoints_slot(&mut u, &valid.state, epoch + 1);
    structured::assert_checkpoints_ab_corrupt_higher_epoch_fallback(&valid, corrupt.as_slice());

    let mut extreme = rt.state;
    for e in &mut extreme.entries {
        (e.cursor_bytes, e.parity_epoch) = (u64::MAX, u64::MAX);
    }
    exercise_resume_plan(&extreme);
}

/// Fuzz target 4: v2 `IntentLog::open` on raw + structured pages AND corrupt-higher-epoch
/// A/B fallback for both header (`0` vs `PAGE`) and bitmap (`2*PAGE` vs `3*PAGE`).
pub fn fuzz_intent_log_bytes(data: &[u8]) {
    const WIN_PAGES: usize = 6;
    const WIN_LEN: u64 = (WIN_PAGES as u64) * PAGE;

    let _ = (
        decode_intent_header_page(data, WIN_LEN),
        decode_intent_bitmap_page(data, DEFAULT_UUID),
    );
    let mut ex = SimExecutor::from_seed(0x147E_0001);
    let dev = SimDev::new(WIN_LEN, substream(0x22, "intent-fuzz"));
    let raw = data.to_vec();
    if let Ok(opened) = drive(&mut ex, async move {
        for p in 0..WIN_PAGES {
            let mut page = [0u8; PAGE_SIZE];
            let start = p * PAGE_SIZE;
            if start < raw.len() {
                let take = (raw.len() - start).min(PAGE_SIZE);
                page[..take].copy_from_slice(&raw[start..start + take]);
            }
            write_aligned_durable(&dev, (p as u64) * PAGE, &page).await;
        }
        IntentLog::open(dev).await
    }) {
        assert!(opened.stats().dirty_count <= opened.params().region_count());
        let _ = (opened.was_clean_shutdown(), opened.dirty_regions());
    }

    let mut u = Unstructured::new(data);
    let (guid, parity_uuid) = (
        structured::draw_nonzero_guid(&mut u).0,
        structured::draw_nonzero_guid(&mut u).0,
    );
    let epoch = u.int_in_range(1..=1000u64).unwrap_or(2);
    let clean = u.arbitrary().unwrap_or(true);
    let region_count = u.int_in_range(1..=64u64).unwrap_or(16);
    let region_size = 4096u64 << u.int_in_range(0..=4u32).unwrap_or(0);
    let params = IntentParams::new(guid, parity_uuid, region_size, region_count)
        .with_epoch(u.int_in_range(0..=100u64).unwrap_or(0));
    let bm_take = u.int_in_range(0..=64usize.min(u.len())).unwrap_or(0);
    let bm = IntentBitmapBody::new(guid, epoch + 1, u.bytes(bm_take).unwrap_or(&[]));

    let bad_hdr = structured::draw_corrupt_higher_epoch_intent_header(
        &mut u,
        &params,
        epoch + 1,
        clean,
        WIN_LEN,
    );
    let bad_bm = structured::draw_corrupt_higher_epoch_intent_bitmap(&mut u, &bm, epoch + 2);
    structured::assert_intent_ab_corrupt_higher_epoch_fallback(
        &params,
        epoch,
        clean,
        bad_hdr.as_slice(),
        &bm,
        WIN_LEN,
    );
    structured::assert_intent_bitmap_ab_corrupt_higher_epoch_fallback(
        &params,
        epoch,
        clean,
        &bm,
        bad_bm.as_slice(),
        WIN_LEN,
    );
}

/// Fuzz target 5: `ArrayMeta` JSON deserialization + `validate()` +
/// round-trip + `canonical_meta_hash()` + `DecodedConfigPage::encode_slot()`.
pub fn fuzz_array_meta_bytes(data: &[u8]) {
    if let Ok(meta) = serde_json::from_slice::<ArrayMeta>(data) {
        if meta.validate().is_ok() {
            let _ = meta.to_layout();
            let h1 = canonical_meta_hash(&meta).unwrap();
            let rt: ArrayMeta =
                serde_json::from_slice(&serde_json::to_vec(&meta).unwrap()).unwrap();
            assert_eq!((&rt, canonical_meta_hash(&rt).ok()), (&meta, Some(h1)));
            let enc = DecodedConfigPage::encode_slot(&meta, 1, 1, Hash128::ZERO).unwrap();
            let dec =
                DecodedConfigPage::decode_slot(enc.as_slice(), Some(meta.array_guid)).unwrap();
            assert_eq!(dec.meta, meta);
            meta.members.iter().for_each(|m| {
                let _ = m.label();
            });
        }
        if let Ok(s) = std::str::from_utf8(data) {
            let _ = meta.resolve_member_spec(s);
        }
    }
    let mut u = Unstructured::new(data);
    let generated = structured::draw_valid_array_meta(&mut u);
    assert_eq!(generated.validate(), Ok(()));
    let rt: ArrayMeta = serde_json::from_slice(&serde_json::to_vec(&generated).unwrap()).unwrap();
    assert_eq!(rt, generated);
    if let Ok(s) = std::str::from_utf8(data) {
        let _ = (
            Guid::parse(s),
            Hash128::parse(s),
            generated.resolve_member_spec(s),
        );
    }
}

/// Fuzz target 6: JSON deserialization + round-trip of control-plane RPC wire envelopes.
pub fn fuzz_rpc_json_bytes(data: &[u8]) {
    let _ = (
        serde_json::from_slice::<WireHeader>(data),
        serde_json::from_slice::<WireResponse>(data),
        serde_json::from_slice::<RpcResponse>(data),
    );
    if let Ok(v) = serde_json::from_slice::<WireRequest>(data) {
        let _: WireRequest = serde_json::from_slice(&serde_json::to_vec(&v).unwrap()).unwrap();
    }
    if let Ok(v) = serde_json::from_slice::<RpcRequest>(data) {
        let _: RpcRequest = serde_json::from_slice(&serde_json::to_vec(&v).unwrap()).unwrap();
    }
    if let Ok(v) = serde_json::from_slice::<ArrayEvent>(data) {
        let _: ArrayEvent = serde_json::from_slice(&serde_json::to_vec(&v).unwrap()).unwrap();
    }
}

/// Fuzz target 7: `read_best`, `read_both_slots`, and `ConfigMirror::read_agree`
/// over 2 Disk + 1 Host `CONFIG_MIN_BYTES` (`1 MiB`) `SimDev`s (`0` vs `CONFIG_SLOT_BYTES`).
pub fn fuzz_config_slots_bytes(data: &[u8]) {
    let mut ex = SimExecutor::from_seed(0xC06F_0001);
    let base = sample_meta();
    let bm0 = base.members[0].meta_part_uuid.unwrap();
    let bm1 = base.members[1].meta_part_uuid.unwrap();
    let d0 = SimDev::new(CONFIG_MIN_BYTES, substream(0x31, "cfg-slot-d0"));
    let d1 = SimDev::new(CONFIG_MIN_BYTES, substream(0x32, "cfg-slot-d1"));
    let h0 = SimDev::new(CONFIG_MIN_BYTES, substream(0x33, "cfg-slot-h0"));

    let raw = data.to_vec();
    drive(&mut ex, {
        let (d0c, d1c, h0c, bg) = (d0.clone(), d1.clone(), h0.clone(), base.array_guid);
        async move {
            for (p, off) in [(0usize, 0u64), (1, CONFIG_SLOT_BYTES)] {
                let mut page = [0u8; PAGE_SIZE];
                if p * PAGE_SIZE < raw.len() {
                    let take = (raw.len() - p * PAGE_SIZE).min(PAGE_SIZE);
                    page[..take].copy_from_slice(&raw[p * PAGE_SIZE..p * PAGE_SIZE + take]);
                }
                let mut rev = page;
                rev.reverse();
                for (dev, buf) in [(&d0c, &page), (&d1c, &rev), (&h0c, &page)] {
                    write_aligned_durable(dev, off, buf).await;
                }
            }
            let _ = (
                read_best(&d0c, None).await,
                read_both_slots(&d1c, Some(&bg)).await,
                inspect_config_device(&d1c).await,
            );
            let reps = vec![
                (d0c, ReplicaId::Disk(bm0)),
                (d1c, ReplicaId::Disk(bm1)),
                (h0c, ReplicaId::Host(0)),
            ];
            let _ = ConfigMirror::read_agree(reps, None).await;
        }
    });

    let mut u = Unstructured::new(data);
    let meta = structured::draw_valid_array_meta(&mut u);
    let seqno = 1 + u.int_in_range(0..=32u64).unwrap_or(0);
    let epoch = u.int_in_range(1..=1000u64).unwrap_or(1);
    let hdr_guid = meta.array_guid;
    let m0 = meta.members[0]
        .meta_part_uuid
        .unwrap_or_else(|| MetaPartUuid::try_new(sample_guid(0x50)).unwrap());
    let m1 = meta
        .members
        .get(1)
        .and_then(|m| m.meta_part_uuid)
        .unwrap_or_else(|| MetaPartUuid::try_new(sample_guid(0x60)).unwrap());
    let s0 = DecodedConfigPage::encode_slot(&meta, seqno, epoch, Hash128::ZERO).unwrap();
    let s1 = structured::draw_corrupt_higher_epoch_config_slot(&mut u, &meta, seqno + 1, epoch + 1);

    drive(&mut ex, async move {
        for (dev, a, b) in [(&d0, &s0, &s1), (&d1, &s1, &s0), (&h0, &s0, &s1)] {
            write_aligned_durable(dev, 0, a.as_slice()).await;
            write_aligned_durable(dev, CONFIG_SLOT_BYTES, b.as_slice()).await;
        }
        for dev in [&d0, &d1] {
            let best = read_best(dev, Some(&hdr_guid)).await.unwrap().unwrap();
            assert_eq!((best.seqno, best.epoch, &best.meta), (seqno, epoch, &meta));
        }
        let best_u = read_best(&d0, None).await.unwrap().unwrap();
        if DecodedConfigPage::decode_slot(s1.as_slice(), None).is_ok() {
            assert_ne!(best_u.meta.array_guid, hdr_guid);
        } else {
            assert_eq!(
                (best_u.seqno, best_u.epoch, &best_u.meta),
                (seqno, epoch, &meta)
            );
        }
        let reps = vec![
            (d0, ReplicaId::Disk(m0)),
            (d1, ReplicaId::Disk(m1)),
            (h0, ReplicaId::Host(0)),
        ];
        let mirror = ConfigMirror::read_agree(reps, Some(&hdr_guid))
            .await
            .expect("read_agree converges");
        assert_eq!((mirror.seqno(), mirror.current()), (seqno, meta));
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

fn rand_bytes_up_to(rng: &mut ChaCha8Rng, max_len: usize) -> Vec<u8> {
    let len = rng.random_range(0..=max_len);
    rand_bytes(rng, len)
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

#[rustfmt::skip]
fn sample_rpc_payloads() -> Vec<Vec<u8>> {
    let status_sample = StatusInfo {
        version: "0.1.0".into(), pid: 1234, boot_id: 99, uptime_ms: 42_000,
        status: ArrayStatus {
            array_name: "tank".into(), array_guid: sample_guid(0xAA), config_seqno: 1,
            state: ArrayState::Healthy, stats: ArrayStats::default(), dirty_regions: 0,
            members: vec![MemberStatus {
                guid: sample_guid(0x10), role: MemberRole::Data, state: MemberState::Ok,
                dref: DiskRef::Data(0), dev_path: "/dev/loop0".into(), health: DiskHealth::Healthy,
                size_bytes: 65536, metrics: DiskMetrics::default(), slot: 0, failure_reason: None,
            }],
            ops: vec![], recent_jobs: vec![], region_size: 16384, parity_cover: 65536,
            metadata: MetadataStatus::default(), read_only: false,
            intent_degraded_members: Vec::new(), warnings: Vec::new(),
        },
        disk_os: Vec::new(),
        vdevs: vec![VdevStatus {
            dref: DiskRef::Data(0), label: "data-0".into(), dev_id: 0, bdev_path: "/dev/ublkb0".into(),
            symlink_path: None, size_bytes: 65536, mounts: Vec::new(),
            guest_lat: LatencyHist::default(), guest_read_lat: LatencyHist::default(),
            guest_write_lat: LatencyHist::default(),
        }],
        recent_events: Vec::new(), last_sweep: None,
    };

    let reqs = [
        RpcRequest::Ping, RpcRequest::Status,
        RpcRequest::Events { since_seq: Some(0), limit: Some(16), wait_ms: None },
        RpcRequest::Scrub { verify_only: true }, RpcRequest::Scrub { verify_only: false },
        RpcRequest::JobControl { op: OpKind::Scrub, action: JobAction::Cancel },
        RpcRequest::JobControl { op: OpKind::Scrub, action: JobAction::Pause },
        RpcRequest::Stop { force: false, timeout_ms: 30_000 },
        RpcRequest::PreviewPlan { action: PlanAction::DiskFail { disk: "d0".into() } },
        RpcRequest::PreviewPlan { action: PlanAction::DiskReplace { disk: "d0".into(), new_dev: "/dev/null".into() } },
        RpcRequest::PreviewPlan { action: PlanAction::DiskReattach { disk: "p0".into() } },
        RpcRequest::Execute {
            action: PlanAction::DiskFail { disk: "data-0".into() },
            expected_fingerprint: "aa".repeat(32), expected_seqno: 1, confirm: ConfirmFlags::default(),
        },
    ];
    let mut out: Vec<Vec<u8>> = reqs.into_iter().map(|r| serde_json::to_vec(&WireRequest::new(r)).unwrap()).collect();

    for resp in [
        RpcResponse::Pong, RpcResponse::Status(status_sample),
        RpcResponse::Accepted { job: Some(JobHandle::new(OpKind::Scrub, 99, 2)) },
        RpcResponse::Ok, RpcResponse::Error { code: RpcErrorCode::Internal, message: "boom".into() },
    ] {
        out.push(serde_json::to_vec(&WireResponse::new(Some(1), resp)).unwrap());
    }
    for req in [
        RpcRequest::TelemetryHistory { since_uptime_ms: None, limit: None },
        RpcRequest::TelemetryHistory { since_uptime_ms: Some(10_000), limit: Some(60) },
    ] {
        out.push(serde_json::to_vec(&WireRequest::new(req)).unwrap());
    }
    let telem = RpcResponse::TelemetryHistory {
        boot_id: 99,
        samples: vec![MetricsSample {
            uptime_ms: 42_000, dirty_regions: 2,
            array_totals: ArrayLiveTotals {
                guest_read_iops: 100, guest_write_iops: 50, guest_read_bps: 409_600,
                guest_write_bps: 204_800, dev_read_iops: 150, dev_write_iops: 100,
                dev_read_bps: 614_400, dev_write_bps: 409_600, intent_writes_per_sec: 8,
                intent_bps: 32_768, write_amp_x100: Some(216), guest_p50_us: Some(500),
                guest_p99_us: Some(4_000), dev_p50_us: Some(250), dev_p99_us: Some(2_000),
            },
            disk_rates: vec![DiskOsRates {
                io: DiskLiveRates {
                    read_iops: 100, write_iops: 50, read_bps: 409_600, write_bps: 204_800,
                    read_p50_us: Some(250), read_p99_us: Some(1_500),
                    write_p50_us: Some(300), write_p99_us: Some(2_000),
                },
                intent_writes_per_sec: 8, intent_bps: 32_768, intent_p99_us: Some(600),
            }],
            vdev_rates: Vec::new(),
        }],
    };
    out.push(serde_json::to_vec(&WireResponse::new(Some(1), telem)).unwrap());
    out
}

fn mutate_frame_input(base: &[u8], round: usize, max_rand: usize, rng: &mut ChaCha8Rng) -> Vec<u8> {
    match round % 4 {
        0 => mutate_bytes(base, rng),
        1 => {
            let mut c = base.to_vec();
            structured::mutate_sealed_header(&mut c, rng.random_range(0..8u8));
            c
        }
        2 => {
            let mut p = base.to_vec();
            let split = rng.random_range(1..PAGE_SIZE);
            if rng.random_bool(0.5) {
                p[split..].fill(0);
            } else {
                rng.fill(&mut p[split..]);
            }
            p
        }
        _ => rand_bytes_up_to(rng, max_rand),
    }
}

/// Run one seeded deterministic parser fuzz iteration across all 7 entrypoints via `ChaCha8Rng`.
pub fn fuzz_parsers_one(seed: u64, rounds_per_parser: usize) -> Result<ParserFuzzSummary, Failure> {
    let mut rng = substream(seed, "parser-fuzz");
    let mut summary = ParserFuzzSummary::default();
    let sf = sample_frames();
    let rpc_samples = sample_rpc_payloads();
    let baselines = [
        sf.cfg_slot.as_slice(),
        sf.ih_page.as_slice(),
        sf.bm_page.as_slice(),
        sf.cp_sync_clear.as_slice(),
    ];

    for round in 0..rounds_per_parser {
        let base = baselines[(round / 4) % baselines.len()];
        let sealed_buf = mutate_frame_input(base, round, PAGE_SIZE + 512, &mut rng);
        let cfg_buf = mutate_frame_input(sf.cfg_slot.as_slice(), round, PAGE_SIZE, &mut rng);
        let tc_buf =
            mutate_frame_input(sf.cp_sync_clear.as_slice(), round, PAGE_SIZE + 64, &mut rng);
        let intent_buf = if round % 3 == 1 {
            let mut bad_bm = sf.bm_page.as_slice().to_vec();
            structured::mutate_sealed_header(&mut bad_bm, rng.random_range(0..8u8));
            [
                sf.ih_page.as_slice(),
                &[0u8; PAGE_SIZE],
                &bad_bm,
                sf.bm_page.as_slice(),
            ]
            .concat()
        } else {
            mutate_frame_input(sf.ih_page.as_slice(), round, 2 * PAGE_SIZE, &mut rng)
        };
        let meta_buf = match round % 3 {
            0 => mutate_bytes(&sf.meta_json, &mut rng),
            1 => rand_bytes_up_to(&mut rng, 512),
            _ => {
                let d = rng.random_range(1..=500usize);
                if rng.random_bool(0.5) {
                    format!("{}{}", "{\"a\":".repeat(d), "0}".repeat(d)).into_bytes()
                } else {
                    format!("{}{}", "[".repeat(d), "]".repeat(d)).into_bytes()
                }
            }
        };
        let rpc_pick = &rpc_samples[rng.random_range(0..rpc_samples.len())];
        let rpc_buf = match round % 3 {
            0 => mutate_bytes(rpc_pick, &mut rng),
            1 => rand_bytes_up_to(&mut rng, 512),
            _ => [rpc_pick.as_slice(), &[0xFF, 0, b'}']].concat(),
        };
        let slot_buf = mutate_frame_input(sf.cfg_slot.as_slice(), round, PAGE_SIZE + 128, &mut rng);

        type TargetEntry<'a> = (&'static str, fn(&[u8]), &'a [u8]);
        let targets: [TargetEntry<'_>; 7] = [
            ("sealed_page", fuzz_sealed_page_bytes, &sealed_buf),
            ("config_page", fuzz_config_page_bytes, &cfg_buf),
            ("task_checkpoints", fuzz_task_checkpoints_bytes, &tc_buf),
            ("intent_log", fuzz_intent_log_bytes, &intent_buf),
            ("array_meta", fuzz_array_meta_bytes, &meta_buf),
            ("rpc_json", fuzz_rpc_json_bytes, &rpc_buf),
            ("config_slots", fuzz_config_slots_bytes, &slot_buf),
        ];
        for (name, func, input) in targets {
            run_guarded(seed, name, round, || func(input))?;
        }
        summary.sealed_page_inputs += 1;
        summary.config_page_inputs += 1;
        summary.task_checkpoints_inputs += 1;
        summary.intent_log_inputs += 1;
        summary.array_meta_inputs += 1;
        summary.rpc_json_inputs += 1;
        summary.config_slot_inputs += 1;
        summary.total_inputs += 7;
    }
    Ok(summary)
}

/// Emit compact, deterministic v2 curated seed files for all 11 host-native
/// libFuzzer targets under `out_dir/<target>/corpus/`.
pub fn emit_host_seeds(out_dir: &std::path::Path) -> std::io::Result<usize> {
    let mut total = 0usize;
    let sf = sample_frames();
    let cbor = structured::extract_frame_payload(sf.cfg_slot.as_slice());
    let mut cfg_structured = Vec::with_capacity(3 + cbor.len());
    cfg_structured.push(0u8);
    cfg_structured.extend_from_slice(&(cbor.len() as u16).to_le_bytes());
    cfg_structured.extend_from_slice(cbor);
    let deep_arr = format!("{}{}", "[".repeat(500), "]".repeat(500));
    let deep_obj = format!("{}{}", "{\"a\":".repeat(500), "0}".repeat(500));

    let rpc_payloads = sample_rpc_payloads();
    let rpc_names: Vec<String> = (0..rpc_payloads.len())
        .map(|i| format!("seed_rpc_{i:02}.json"))
        .collect();
    let rpc_refs: Vec<(&str, &[u8])> = rpc_names
        .iter()
        .zip(&rpc_payloads)
        .map(|(n, b)| (n.as_str(), b.as_slice()))
        .collect();

    type SeedEntry<'a> = (&'a str, &'a [u8]);
    #[rustfmt::skip]
    let table: &[(&str, &[SeedEntry<'_>])] = &[
        ("fuzz_sealed_page", &[
            ("seed_config", sf.cfg_slot.as_slice()), ("seed_rebuild", sf.cp_rebuild.as_slice()),
            ("seed_intent_hdr", sf.ih_page.as_slice()), ("seed_intent_bm", sf.bm_page.as_slice()), ("seed_empty", &[]),
        ]),
        ("fuzz_config_page", &[
            ("seed_valid", sf.cfg_slot.as_slice()), ("seed_structured", &cfg_structured),
            ("seed_compact", b"\x01\x02\x03\x04\x05\x06\x07\x08"), ("seed_empty", &[]),
        ]),
        ("fuzz_task_checkpoints", &[
            ("seed_valid_rebuild", sf.cp_rebuild.as_slice()), ("seed_valid_sync_clear", sf.cp_sync_clear.as_slice()),
            ("seed_valid_empty_sweep", sf.cp_empty_sweep.as_slice()),
            ("seed_compact", b"\x00\x01\x02\x03\x04\x05\x06\x07"), ("seed_empty", &[]),
        ]),
        ("fuzz_intent_log", &[
            ("seed_header", sf.ih_page.as_slice()), ("seed_bitmap", sf.bm_page.as_slice()), ("seed_empty", &[]),
        ]),
        ("fuzz_array_meta", &[
            ("seed_valid_json", &sf.meta_json), ("seed_empty_obj", b"{}"), ("seed_empty", &[]),
            ("seed_len31", b"0102030405060708090a0b0c0d0e0f1"), ("seed_len32", b"0102030405060708090a0b0c0d0e0f10"),
            ("seed_uuid", b"01020304-0506-0708-090a-0b0c0d0e0f10"), ("seed_unicode", "é🦀-data-0-01020304-é🦀".as_bytes()),
            ("seed_deep_array", deep_arr.as_bytes()), ("seed_deep_object", deep_obj.as_bytes()),
        ]),
        ("fuzz_rpc_json", &rpc_refs),
        ("fuzz_config_slots", &[("seed_page", sf.cfg_slot.as_slice()), ("seed_empty", &[])]),
        ("fuzz_parity", &[
            ("seed_zero_len", b"\x00\x00\x00\x00\x00\x00"),
            ("seed_pqr_dense", b"\x01\x02\x01\x06\x01\x16\x03\x05\x07\x0b\x0d\x11\x13\x17\x1d\x1f"),
            ("seed_word_boundary", b"\x05\xff\x00\x06\x01\x0e\x01\x02\x03\x04\x05\x06\x07\x08\x09\x0a"),
            ("seed_wide_255", b"\x09\x00\x00\x06\x01\x18\x01\x02\x03\x04\x05\x06\x07\x08\x09\x0a\x0b\x0c"),
        ]),
        ("fuzz_config_2pc", &[
            ("seed_ondisk", b"\x00\x00\x00\x00\x00\x00\x00\x00\x00\x01\x00\x00\x02\x01\x03\x05"),
            ("seed_host", b"\x01\x00\x00\x00\x00\x00\x00\x00\x01\x01\x00\x01\x02\x03\x05\x05"),
        ]),
        ("fuzz_sync_reentrant", &[
            ("seed_contend", b"\x01\x02\x03\x04\x05\x06\x07\x08\x00\x01\x02\x03\x04\x05\x06\x07\x08\x09"),
            ("seed_mixed", b"\xaa\x55\x11\x22\x33\x44\x55\x66\x03\x04\x02\x01\x00\x02\x03\x01"),
        ]),
        ("fuzz_array_core", &[
            ("seed_ondisk", b"\x01\x02\x03\x04\x05\x06\x07\x08\x00\x00\x00\x01\x02\x03\x05\x07\x08\x05\x00"),
            ("seed_external", b"\x09\x08\x07\x06\x05\x04\x03\x02\x01\x01\x01\x00\x01\x03\x04\x06\x07\x05\x00"),
        ]),
    ];
    for &(target, seeds) in table {
        let dir = out_dir.join(target).join("corpus");
        std::fs::create_dir_all(&dir)?;
        for &(name, bytes) in seeds {
            std::fs::write(dir.join(name), bytes)?;
            total += 1;
        }
    }
    Ok(total)
}

/// Structured v2 `Unstructured` generators, shared `SealedHeader` / CBOR
/// mutation helpers, and corrupt-higher-epoch A/B fallback verifiers.
pub mod structured {
    use ciborium::Value;
    use ferraid_core::blockdev::BlockDev;
    use ferraid_core::checkpoints::{
        CHECKPOINTS_LAYOUT, CHECKPOINTS_MIN_BYTES, CLEAR_PHASE_PAYLOAD, read_checkpoints_dev,
    };
    use ferraid_core::format::ab_slot::Slot;
    use ferraid_core::format::sealed::FORMAT_VERSION;
    use ferraid_core::intent::REGIONS_PER_PAGE;
    use xxhash_rust::xxh3::Xxh3;

    use super::*;

    /// Write `bytes` (zero-padded to a 4 KiB multiple) at `off` and flush.
    pub async fn write_aligned_durable(dev: &SimDev, off: u64, bytes: &[u8]) {
        let aligned_len = bytes.len().max(PAGE_SIZE).next_multiple_of(PAGE_SIZE);
        let mut buf = AlignedBuf::new(aligned_len);
        buf.as_mut_slice()[..bytes.len()].copy_from_slice(bytes);
        dev.write_at(off, &buf).await.expect("durable write");
        dev.flush().await.expect("durable flush");
    }

    fn compute_frame_checksum(hdr_prefix: &[u8], payload: &[u8]) -> [u8; 16] {
        let mut h = Xxh3::new();
        h.update(hdr_prefix);
        h.update(payload);
        h.digest128().to_le_bytes()
    }

    fn header_payload_len(frame: &[u8]) -> usize {
        u32::from_le_bytes(frame[12..16].try_into().expect("4-byte payload_len")) as usize
    }

    /// Seal arbitrary `payload` bytes into a 4 KiB-aligned v2 `SealedHeader` frame
    /// via the production `SealedFrame::seal_payload_to_aligned` helper.
    pub fn stamp_sealed_frame(role: PageRole, payload: &[u8]) -> AlignedBuf {
        let max_slot = (SEALED_HEADER_LEN + payload.len()).next_multiple_of(PAGE_SIZE);
        ferraid_core::format::sealed::SealedFrame::seal_payload_to_aligned::<()>(
            role, payload, max_slot,
        )
        .expect("payload seals into v2 SealedFrame")
    }

    /// Extract logical payload slice `[32..32 + payload_len)` from a valid sealed frame.
    pub fn extract_frame_payload(frame: &[u8]) -> &[u8] {
        let plen = header_payload_len(frame);
        &frame[SEALED_HEADER_LEN..SEALED_HEADER_LEN + plen]
    }

    /// Apply framing/header defect `0..=7`: bad magic, bad version, wrong role,
    /// non-zero pad, oversize `payload_len`, checksum flip, non-zero trailing pad,
    /// or `payload_len` mismatch (re-checksummed).
    pub fn mutate_sealed_header(frame: &mut [u8], mode: u8) {
        assert!(frame.len() >= PAGE_SIZE);
        let plen = header_payload_len(frame);
        match mode % 8 {
            0 => frame[0] ^= 0xFF,
            1 => frame[8..10].copy_from_slice(&(FORMAT_VERSION + 1).to_le_bytes()),
            2 => {
                frame[10] = if frame[10] == PageRole::Config as u8 {
                    PageRole::TaskCheckpoints as u8
                } else {
                    PageRole::Config as u8
                };
            }
            3 => frame[11] = 1,
            4 => frame[12..16].copy_from_slice(&(CONFIG_SLOT_BYTES as u32).to_le_bytes()),
            5 => frame[16] ^= 0xFF,
            6 if SEALED_HEADER_LEN + plen < frame.len() => frame[frame.len() - 1] = 0xAA,
            6 => frame[16] ^= 0xFF,
            _ => {
                let new_plen = if plen > 0 { plen - 1 } else { 1 };
                if SEALED_HEADER_LEN + new_plen <= frame.len() {
                    frame[12..16].copy_from_slice(&(new_plen as u32).to_le_bytes());
                    let ck = compute_frame_checksum(
                        &frame[..16],
                        &frame[SEALED_HEADER_LEN..SEALED_HEADER_LEN + new_plen],
                    );
                    frame[16..SEALED_HEADER_LEN].copy_from_slice(&ck);
                } else {
                    frame[16] ^= 0xFF;
                }
            }
        }
    }

    /// Decode a CBOR map via `ciborium`, mutate its entries, and re-encode.
    pub fn mutate_cbor_map(
        cbor_bytes: &[u8],
        mutate: impl FnOnce(&mut Vec<(Value, Value)>),
    ) -> Vec<u8> {
        let mut val: Value = ciborium::from_reader(cbor_bytes).expect("valid CBOR payload");
        mutate(val.as_map_mut().expect("CBOR root is map"));
        let mut out = Vec::new();
        ciborium::into_writer(&val, &mut out).expect("re-encode mutated CBOR");
        out
    }

    /// Insert or replace string key `key` inside a CBOR map's entries.
    pub fn set_cbor_field(entries: &mut Vec<(Value, Value)>, key: &str, val: Value) {
        if let Some((_, existing)) = entries.iter_mut().find(|(k, _)| k.as_text() == Some(key)) {
            *existing = val;
        } else {
            entries.push((Value::Text(key.into()), val));
        }
    }

    /// Mutate a nested CBOR map under `key`.
    pub fn mutate_cbor_submap(
        entries: &mut [(Value, Value)],
        key: &str,
        f: impl FnOnce(&mut Vec<(Value, Value)>),
    ) {
        let sub = entries
            .iter_mut()
            .find(|(k, _)| k.as_text() == Some(key))
            .unwrap()
            .1
            .as_map_mut()
            .unwrap();
        f(sub);
    }

    fn seal_field(role: PageRole, orig: &[u8], key: &str, val: Value) -> AlignedBuf {
        stamp_sealed_frame(
            role,
            &mutate_cbor_map(orig, |m| set_cbor_field(m, key, val)),
        )
    }

    fn seal_sub_field(role: PageRole, orig: &[u8], sub: &str, key: &str, val: Value) -> AlignedBuf {
        let cbor = mutate_cbor_map(orig, |m| {
            mutate_cbor_submap(m, sub, |sm| set_cbor_field(sm, key, val));
        });
        stamp_sealed_frame(role, &cbor)
    }

    /// Draw payload bytes from `u` (mode 0 = exact length-prefixed slice for structured seeds).
    pub fn draw_payload_bytes(u: &mut Unstructured<'_>, max_len: usize) -> Vec<u8> {
        match u.arbitrary::<u8>().unwrap_or(0) % 3 {
            0 => {
                let take = usize::from(u.arbitrary::<u16>().unwrap_or(0))
                    .min(max_len)
                    .min(u.len());
                u.bytes(take).unwrap_or(&[]).to_vec()
            }
            mode => {
                let mut out = if mode == 1 {
                    let len = u.int_in_range(0..=max_len.min(512)).unwrap_or(0);
                    vec![u.arbitrary::<u8>().unwrap_or(0); len]
                } else {
                    let take = u.int_in_range(0..=256usize.min(u.len())).unwrap_or(0);
                    u.bytes(take).unwrap_or(&[]).to_vec()
                };
                for _ in 0..u.int_in_range(0..=8usize).unwrap_or(0) {
                    if !out.is_empty() {
                        let off = u.int_in_range(0..=(out.len() - 1)).unwrap_or(0);
                        out[off] ^= u.arbitrary().unwrap_or(0xFF);
                    }
                }
                out
            }
        }
    }

    /// Draw a non-zero [`Guid`] from `u`.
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

    fn opt_mu(u: &mut Unstructured<'_>, cond: bool) -> Option<MetaPartUuid> {
        cond.then(|| MetaPartUuid::try_new(draw_nonzero_guid(u)).unwrap())
    }

    fn opt_iu(u: &mut Unstructured<'_>, cond: bool) -> Option<IntentPartUuid> {
        cond.then(|| IntentPartUuid::try_new(draw_nonzero_guid(u)).unwrap())
    }

    /// Draw a guaranteed-valid [`ArrayMeta`] from `u`.
    pub fn draw_valid_array_meta(u: &mut Unstructured<'_>) -> ArrayMeta {
        let on_disk = u.arbitrary().unwrap_or(true);
        let io_align = if u.arbitrary().unwrap_or(false) {
            4096
        } else {
            512
        };
        let step = [4096u64, 8192, 16384, 65536][u.int_in_range(0..=3usize).unwrap_or(0)];
        let region_size = step * [1u64, 4, 8, 16][u.int_in_range(0..=3usize).unwrap_or(1)];
        let n_data = u.int_in_range(1..=6usize).unwrap_or(2);
        let n_parity = u.int_in_range(1..=3usize).unwrap_or(1);
        let name: String = (0..u.int_in_range(1..=24usize).unwrap_or(4))
            .map(|i| match u.int_in_range(0..=35usize).unwrap_or(i % 26) {
                idx if idx < 26 => (b'a' + idx as u8) as char,
                idx => (b'0' + (idx - 26) as u8) as char,
            })
            .collect();

        let base_tag = u.arbitrary::<u8>().unwrap_or(1).max(1);
        let mut counter = 1u64;
        let mut next_g = || -> Guid {
            let mut b = [0u8; 16];
            b[0] = base_tag;
            b[8..16].copy_from_slice(&counter.to_le_bytes());
            counter += 1;
            Guid(b)
        };
        let array_guid = PoolGuid::try_new(next_g()).unwrap();
        let mut members = Vec::with_capacity(n_data + n_parity);
        let mut max_data = 0u64;
        for i in 0..n_data {
            let usable = u.int_in_range(1..=16u64).unwrap_or(4) * step;
            max_data = max_data.max(usable);
            let st = match u.int_in_range(0..=5u8).unwrap_or(0) {
                0 => MemberState::Failed,
                1 if i > 0 => MemberState::Clearing,
                _ => MemberState::Ok,
            };
            let mu = (on_disk && u.arbitrary().unwrap_or(true))
                .then(|| MetaPartUuid::try_new(next_g()).unwrap());
            let pu = PayloadPartUuid::try_new(next_g()).unwrap();
            members.push(MemberMeta::new_data(
                pu,
                DataSlot::new(i as u8).unwrap(),
                st,
                usable,
                mu,
            ));
        }
        let parity_min = ferraid_core::layout::align_up(max_data, u64::from(io_align));
        let on_disk_intent = on_disk && u.arbitrary().unwrap_or(true);
        for j in 0..n_parity {
            let usable = parity_min + u.int_in_range(0..=4u64).unwrap_or(0) * step;
            let st = match u.int_in_range(0..=5u8).unwrap_or(0) {
                0 => MemberState::Failed,
                1 => MemberState::Syncing,
                _ => MemberState::Ok,
            };
            let mu = on_disk.then(|| MetaPartUuid::try_new(next_g()).unwrap());
            let iu = on_disk_intent.then(|| IntentPartUuid::try_new(next_g()).unwrap());
            let pu = PayloadPartUuid::try_new(next_g()).unwrap();
            let ep = u.int_in_range(0..=100u64).unwrap_or(0);
            members.push(MemberMeta::new_parity(
                pu,
                ParityKind::try_from(j as u8).unwrap(),
                st,
                usable,
                ep,
                mu,
                iu,
            ));
        }
        ArrayMeta {
            format_version: ARRAY_META_FORMAT_VERSION,
            config_placement: if on_disk {
                ConfigPlacement::OnDisk
            } else {
                ConfigPlacement::Host
            },
            array_guid,
            array_name: PoolName::new(name).unwrap(),
            region_size,
            io_align,
            members,
        }
    }

    /// Draw a guaranteed-valid [`TaskCheckpoints`] covering empty+`last_sweep`,
    /// `Rebuild*`, and multi-entry `SyncParity`/`ClearData` tables.
    pub fn draw_valid_task_checkpoints(u: &mut Unstructured<'_>) -> TaskCheckpoints {
        let array_guid = PoolGuid::try_new(draw_nonzero_guid(u)).unwrap();
        let last_sweep = u.arbitrary().unwrap_or(true).then(|| {
            let op = if u.arbitrary().unwrap_or(true) {
                OpKind::Scrub
            } else {
                OpKind::Verify
            };
            let mut s = sample_last_sweep(op);
            s.clean_bytes = u.arbitrary().unwrap_or(4096);
            s.terminal = match u.int_in_range(0..=3u8).unwrap_or(0) {
                0 => JobTerminalState::Succeeded,
                1 => JobTerminalState::Cancelled,
                2 => JobTerminalState::Interrupted,
                _ => JobTerminalState::Failed {
                    message: "simulated eio".into(),
                },
            };
            s
        });
        let entries = match u.int_in_range(0..=2u8).unwrap_or(0) {
            0 => Vec::new(),
            1 => {
                let is_par = u.arbitrary().unwrap_or(false);
                let (has_mu, has_iu) = (
                    u.arbitrary().unwrap_or(false),
                    is_par && u.arbitrary().unwrap_or(false),
                );
                vec![TaskCheckpoint {
                    task_kind: if is_par {
                        TaskKind::ReplaceParity
                    } else {
                        TaskKind::RebuildData
                    },
                    clean_pause: u.arbitrary().unwrap_or(false),
                    phase: 0,
                    old_part_uuid: PayloadPartUuid::try_new(draw_nonzero_guid(u)).unwrap(),
                    new_part_uuid: PayloadPartUuid::try_new(draw_nonzero_guid(u)).unwrap(),
                    new_meta_part_uuid: opt_mu(u, has_mu),
                    new_intent_part_uuid: opt_iu(u, has_iu),
                    cursor_bytes: u.arbitrary().unwrap_or(0),
                    parity_epoch: if is_par {
                        u.arbitrary().unwrap_or(0)
                    } else {
                        0
                    },
                }]
            }
            _ => {
                let base_tag = u.arbitrary::<u8>().unwrap_or(1).max(1);
                (0..u.int_in_range(1..=8usize).unwrap_or(1))
                    .map(|i| {
                        let mut raw = [0u8; 16];
                        raw[0] = base_tag;
                        raw[8..16].copy_from_slice(&((i as u64) + 1).to_le_bytes());
                        let pu = PayloadPartUuid::try_new(Guid(raw)).unwrap();
                        let is_sync = u.arbitrary().unwrap_or(false);
                        let (has_mu, has_iu) = (
                            u.arbitrary().unwrap_or(false),
                            is_sync && u.arbitrary().unwrap_or(false),
                        );
                        let phase = if !is_sync && u.arbitrary().unwrap_or(false) {
                            CLEAR_PHASE_PARITY_TAIL
                        } else {
                            CLEAR_PHASE_PAYLOAD
                        };
                        TaskCheckpoint {
                            task_kind: if is_sync {
                                TaskKind::SyncParity
                            } else {
                                TaskKind::ClearData
                            },
                            clean_pause: u.arbitrary().unwrap_or(false),
                            phase,
                            old_part_uuid: pu,
                            new_part_uuid: pu,
                            new_meta_part_uuid: opt_mu(u, has_mu),
                            new_intent_part_uuid: opt_iu(u, has_iu),
                            cursor_bytes: u.arbitrary().unwrap_or(0),
                            parity_epoch: if is_sync {
                                u.arbitrary().unwrap_or(0)
                            } else {
                                0
                            },
                        }
                    })
                    .collect()
            }
        };
        TaskCheckpoints {
            array_guid,
            entries,
            last_sweep,
        }
    }

    /// Build a higher-epoch v2 config slot carrying framing (`0..=6`) or CBOR/semantic (`7..=18`) defects.
    pub fn draw_corrupt_higher_epoch_config_slot(
        u: &mut Unstructured<'_>,
        base_meta: &ArrayMeta,
        higher_seqno: u64,
        higher_epoch: u64,
    ) -> AlignedBuf {
        let mut frame =
            DecodedConfigPage::encode_slot(base_meta, higher_seqno, higher_epoch, Hash128::ZERO)
                .unwrap();
        let mode = u.int_in_range(0..=18u8).unwrap_or(0);
        if mode <= 6 {
            mutate_sealed_header(frame.as_mut_slice(), mode);
            return frame;
        }
        let orig = extract_frame_payload(frame.as_slice());
        let r = PageRole::Config;
        let flipped = flip_guid_bytes(*base_meta.array_guid.as_bytes()).to_vec();
        match mode {
            7 => seal_field(r, orig, "seqno", Value::from(0u64)),
            8 => seal_field(r, orig, "epoch", Value::from(0u64)),
            9 => seal_sub_field(r, orig, "meta", "array_guid", Value::Bytes(flipped)),
            10 => seal_field(r, orig, "extra", Value::Bool(true)),
            11 => seal_field(r, orig, "seqno", Value::Text("bad".into())),
            12 => stamp_sealed_frame(r, &[orig, &[0x00]].concat()),
            13 => seal_sub_field(r, orig, "meta", "format_version", Value::from(99u32)),
            14 => seal_sub_field(r, orig, "meta", "region_size", Value::from(0u64)),
            15 => {
                let cbor = mutate_cbor_map(orig, |m| {
                    mutate_cbor_submap(m, "meta", |mm| {
                        let mem = mm
                            .iter_mut()
                            .find(|(k, _)| k.as_text() == Some("members"))
                            .unwrap()
                            .1
                            .as_array_mut()
                            .unwrap();
                        mutate_cbor_submap(mem[0].as_map_mut().unwrap(), "role", |rm| {
                            set_cbor_field(
                                rm[0].1.as_map_mut().unwrap(),
                                "slot",
                                Value::from(255u8),
                            );
                        });
                    });
                });
                stamp_sealed_frame(r, &cbor)
            }
            16 => seal_sub_field(r, orig, "meta", "array_name", Value::Text(String::new())),
            17 => seal_sub_field(
                r,
                orig,
                "meta",
                "config_placement",
                Value::Text("bad".into()),
            ),
            _ => seal_sub_field(r, orig, "meta", "array_guid", Value::Bytes(vec![0u8; 16])),
        }
    }

    /// Build a higher-epoch v2 `TaskCheckpoints` slot carrying framing (`0..=6`) or CBOR (`7..=12`) defects.
    pub fn draw_corrupt_higher_epoch_checkpoints_slot(
        u: &mut Unstructured<'_>,
        base: &TaskCheckpoints,
        higher_epoch: u64,
    ) -> AlignedBuf {
        let mut st = base.clone();
        st.last_sweep
            .get_or_insert_with(|| sample_last_sweep(OpKind::Scrub));
        let mut frame = DecodedTaskCheckpoints {
            epoch: higher_epoch,
            state: st,
        }
        .encode_slot()
        .unwrap();
        let mode = u.int_in_range(0..=12u8).unwrap_or(0);
        if mode <= 6 {
            mutate_sealed_header(frame.as_mut_slice(), mode);
            return frame;
        }
        let orig = extract_frame_payload(frame.as_slice());
        let r = PageRole::TaskCheckpoints;
        let flipped = flip_guid_bytes(*base.array_guid.as_bytes()).to_vec();
        match mode {
            7 => seal_field(r, orig, "epoch", Value::from(0u64)),
            8 => seal_field(r, orig, "array_guid", Value::Bytes(vec![0u8; 16])),
            9 => seal_field(r, orig, "array_guid", Value::Bytes(flipped)),
            10 => seal_field(r, orig, "extra", Value::from(1u8)),
            11 => seal_sub_field(r, orig, "last_sweep", "op", Value::Text("resync".into())),
            _ => seal_field(r, orig, "entries", Value::Text("bad".into())),
        }
    }

    /// Build a higher-epoch v2 `IntentHeader` page carrying framing (`0..=6`) or CBOR (`7..=13`) defects.
    pub fn draw_corrupt_higher_epoch_intent_header(
        u: &mut Unstructured<'_>,
        base: &IntentParams,
        higher_epoch: u64,
        clean_shutdown: bool,
        dev_len: u64,
    ) -> AlignedBuf {
        let mut frame = encode_intent_header_page(base, higher_epoch, clean_shutdown).unwrap();
        let mode = u.int_in_range(0..=13u8).unwrap_or(0);
        if mode <= 6 {
            mutate_sealed_header(frame.as_mut_slice(), mode);
            return frame;
        }
        let orig = extract_frame_payload(frame.as_slice());
        let r = PageRole::IntentHeader;
        match mode {
            7 => seal_field(r, orig, "epoch", Value::from(0u64)),
            8 => seal_field(r, orig, "array_guid", Value::Bytes(vec![0u8; 16])),
            9 => seal_field(r, orig, "parity_part_uuid", Value::Bytes(vec![0u8; 16])),
            10 => seal_field(r, orig, "region_count", Value::from(0u64)),
            11 => seal_field(r, orig, "region_size", Value::from(6000u64)),
            12 => {
                let oversize =
                    ((dev_len / PAGE).max(2).saturating_sub(2) / 2 + 1) * REGIONS_PER_PAGE + 64;
                seal_field(r, orig, "region_count", Value::from(oversize))
            }
            _ => seal_field(r, orig, "extra", Value::from(42u8)),
        }
    }

    /// Build a higher-epoch v2 `IntentBitmap` page carrying framing (`0..=6`) or raw-body (`7..=10`) defects.
    pub fn draw_corrupt_higher_epoch_intent_bitmap(
        u: &mut Unstructured<'_>,
        base_bm: &IntentBitmapBody,
        higher_epoch: u64,
    ) -> AlignedBuf {
        let mode = u.int_in_range(0..=10u8).unwrap_or(0);
        if mode <= 6 {
            let mut frame =
                encode_intent_bitmap_page(base_bm.array_guid, higher_epoch, &base_bm.bits);
            mutate_sealed_header(frame.as_mut_slice(), mode);
            return frame;
        }
        match mode {
            7 => encode_intent_bitmap_page(base_bm.array_guid, 0, &base_bm.bits),
            8 => encode_intent_bitmap_page([0u8; 16], higher_epoch, &base_bm.bits),
            9 => encode_intent_bitmap_page(
                flip_guid_bytes(base_bm.array_guid),
                higher_epoch,
                &base_bm.bits,
            ),
            _ => stamp_sealed_frame(PageRole::IntentBitmap, &[0u8; 32]),
        }
    }

    fn run_both_ab_orientations(
        seed_base: u64,
        label: &str,
        dev_len: u64,
        offs: (u64, u64),
        slots: (&[u8], &[u8]),
        verify: impl Fn(&mut SimExecutor, SimDev),
    ) {
        for swap in [false, true] {
            let mut ex = SimExecutor::from_seed(seed_base + u64::from(swap));
            let dev = SimDev::new(dev_len, substream(seed_base, label));
            let (first, second) = if swap {
                (slots.1.to_vec(), slots.0.to_vec())
            } else {
                (slots.0.to_vec(), slots.1.to_vec())
            };
            drive(&mut ex, {
                let d = dev.clone();
                async move {
                    write_aligned_durable(&d, offs.0, &first).await;
                    write_aligned_durable(&d, offs.1, &second).await;
                }
            });
            verify(&mut ex, dev);
        }
    }

    /// Valid config slot + corrupt higher-epoch slot MUST fall back in BOTH `(0, 512 KiB)` orientations.
    pub fn assert_config_ab_corrupt_higher_epoch_fallback(
        valid_meta: &ArrayMeta,
        seqno: u64,
        epoch: u64,
        corrupt_higher_slot: &[u8],
    ) {
        let valid_p =
            DecodedConfigPage::encode_slot(valid_meta, seqno, epoch, Hash128::ZERO).unwrap();
        let guid = valid_meta.array_guid;
        run_both_ab_orientations(
            0xAB20_0001,
            "config-ab",
            CONFIG_MIN_BYTES,
            (0, CONFIG_SLOT_BYTES),
            (valid_p.as_slice(), corrupt_higher_slot),
            |ex, dev| {
                let best = drive(ex, async move { read_best(&dev, Some(&guid)).await })
                    .unwrap()
                    .unwrap();
                assert_eq!(
                    (best.seqno, best.epoch, &best.meta),
                    (seqno, epoch, valid_meta)
                );
            },
        );
    }

    /// Valid `TaskCheckpoints` slot + corrupt higher-epoch slot MUST fall back in BOTH orientations.
    pub fn assert_checkpoints_ab_corrupt_higher_epoch_fallback(
        valid: &DecodedTaskCheckpoints,
        corrupt_higher_slot: &[u8],
    ) {
        let valid_p = valid.encode_slot().unwrap();
        let guid = valid.state.array_guid;
        let off_b = CHECKPOINTS_LAYOUT.slot_off(Slot::B);
        run_both_ab_orientations(
            0xAB30_0001,
            "cp-ab",
            CHECKPOINTS_MIN_BYTES,
            (0, off_b),
            (valid_p.as_slice(), corrupt_higher_slot),
            |ex, dev| {
                let (_, dec) = drive(
                    ex,
                    async move { read_checkpoints_dev(&dev, Some(guid)).await },
                )
                .unwrap()
                .unwrap();
                assert_eq!(&dec, valid);
            },
        );
    }

    /// Valid `IntentHeader` + corrupt higher-epoch header MUST fall back in BOTH `(0, PAGE)` orientations.
    pub fn assert_intent_ab_corrupt_higher_epoch_fallback(
        valid_params: &IntentParams,
        valid_epoch: u64,
        clean_shutdown: bool,
        corrupt_hdr_slot: &[u8],
        valid_bm: &IntentBitmapBody,
        dev_len: u64,
    ) {
        let valid_p = encode_intent_header_page(valid_params, valid_epoch, clean_shutdown).unwrap();
        let bm_bytes =
            encode_intent_bitmap_page(valid_bm.array_guid, valid_bm.epoch.get(), &valid_bm.bits)
                .as_slice()
                .to_vec();
        run_both_ab_orientations(
            0xAB10_0001,
            "intent-ab",
            dev_len,
            (0, PAGE),
            (valid_p.as_slice(), corrupt_hdr_slot),
            |ex, dev| {
                let bm_c = bm_bytes.clone();
                let opened = drive(ex, async move {
                    write_aligned_durable(&dev, 2 * PAGE, &bm_c).await;
                    IntentLog::open(dev).await
                })
                .expect("IntentLog::open falls back past corrupt header");
                assert_eq!(
                    (opened.params(), opened.was_clean_shutdown()),
                    (valid_params, clean_shutdown)
                );
            },
        );
    }

    /// Valid `IntentBitmap` + corrupt higher-epoch bitmap MUST fall back in BOTH
    /// `(2*PAGE, 3*PAGE)` orientations, and both-corrupt MUST fail closed all-dirty.
    pub fn assert_intent_bitmap_ab_corrupt_higher_epoch_fallback(
        valid_params: &IntentParams,
        hdr_epoch: u64,
        clean_shutdown: bool,
        valid_bm: &IntentBitmapBody,
        corrupt_bm: &[u8],
        dev_len: u64,
    ) {
        let hdr = encode_intent_header_page(valid_params, hdr_epoch, clean_shutdown)
            .unwrap()
            .as_slice()
            .to_vec();
        let bm_p =
            encode_intent_bitmap_page(valid_bm.array_guid, valid_bm.epoch.get(), &valid_bm.bits);
        let rc = valid_params.region_count();
        let expected: Vec<u64> = (0..rc)
            .filter(|&r| (valid_bm.bits[(r / 8) as usize] & (1u8 << (r % 8))) != 0)
            .collect();

        run_both_ab_orientations(
            0xAB15_0001,
            "intent-bm-ab",
            dev_len,
            (2 * PAGE, 3 * PAGE),
            (bm_p.as_slice(), corrupt_bm),
            |ex, dev| {
                let h = hdr.clone();
                let opened = drive(ex, async move {
                    write_aligned_durable(&dev, 0, &h).await;
                    write_aligned_durable(&dev, PAGE, &h).await;
                    IntentLog::open(dev).await
                })
                .expect("IntentLog::open falls back to intact bitmap slot");
                assert_eq!(
                    (
                        opened.stats().invalid_page_pairs_seen,
                        opened.dirty_regions()
                    ),
                    (0, expected.clone())
                );
            },
        );

        let mut ex = SimExecutor::from_seed(0xAB15_0003);
        let dev = SimDev::new(dev_len, substream(0xAB15, "intent-bm-both-corrupt"));
        let corrupt_vec = corrupt_bm.to_vec();
        let opened = drive(&mut ex, async move {
            for (off, b) in [
                (0, &hdr),
                (PAGE, &hdr),
                (2 * PAGE, &corrupt_vec),
                (3 * PAGE, &corrupt_vec),
            ] {
                write_aligned_durable(&dev, off, b).await;
            }
            IntentLog::open(dev).await
        })
        .expect("both bitmap slots corrupt succeeds conservatively");
        assert!(opened.stats().invalid_page_pairs_seen >= 1);
        if rc <= REGIONS_PER_PAGE {
            assert_eq!(opened.stats().dirty_count, rc);
        }
    }
}

/// Verify that `fuzz_config_page/corpus/seed_structured` produces a valid v2
/// sealed `Config` slot when passed through `draw_payload_bytes` + `stamp_sealed_frame`.
pub fn assert_valid_structured_config_page_seed(bytes: &[u8]) {
    let mut u = Unstructured::new(bytes);
    let payload = structured::draw_payload_bytes(&mut u, 2 * PAGE_SIZE - SEALED_HEADER_LEN);
    let frame = structured::stamp_sealed_frame(PageRole::Config, &payload);
    DecodedConfigPage::decode_slot(frame.as_slice(), None)
        .expect("fuzz_config_page/seed_structured must decode Ok");
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use ferraid_core::format::config_page::ConfigDecodeError;
    use ferraid_core::format::sealed::{FrameError, SealedHeader};

    use super::*;

    #[test]
    fn structured_generators_roundtrip_and_last_sweep_validity() {
        assert_eq!(core::mem::size_of::<SealedHeader>(), SEALED_HEADER_LEN);
        let mut rng = substream(0xF6_0001, "structured-parsers");
        for round in 0..64usize {
            let raw = rand_bytes_up_to(&mut rng, 256);
            let mut u = Unstructured::new(&raw);

            let meta = structured::draw_valid_array_meta(&mut u);
            meta.validate()
                .unwrap_or_else(|e| panic!("round {round}: {e}"));
            let enc = DecodedConfigPage::encode_slot(&meta, 1, 10, Hash128::ZERO).unwrap();
            assert_eq!(
                DecodedConfigPage::decode_slot(enc.as_slice(), Some(meta.array_guid))
                    .unwrap()
                    .meta,
                meta
            );
            assert_eq!(
                serde_json::from_slice::<ArrayMeta>(&serde_json::to_vec(&meta).unwrap()).unwrap(),
                meta
            );

            let tc = DecodedTaskCheckpoints {
                epoch: 1 + round as u64,
                state: structured::draw_valid_task_checkpoints(&mut u),
            };
            let tc_slot = tc.encode_slot().expect("generated checkpoints encode");
            assert_eq!(
                DecodedTaskCheckpoints::decode_slot(tc_slot.as_slice(), Some(tc.state.array_guid)),
                Some(tc)
            );
        }

        let guid = sample_meta().array_guid;
        for op in OpKind::ALL {
            let tc = DecodedTaskCheckpoints {
                epoch: 5,
                state: TaskCheckpoints {
                    array_guid: guid,
                    entries: Vec::new(),
                    last_sweep: Some(sample_last_sweep(op)),
                },
            };
            assert_eq!(
                tc.encode_slot().is_some(),
                matches!(op, OpKind::Scrub | OpKind::Verify),
                "op={op:?}"
            );
        }
    }

    #[test]
    fn ab_slot_corrupt_higher_epoch_fallback_invariants_hold() {
        use structured::*;
        let dev_len = 6 * PAGE;
        let params = IntentParams::new(DEFAULT_UUID, [0x55; 16], 16384, 64).with_epoch(3);
        let bm = IntentBitmapBody::new(DEFAULT_UUID, 5, &[0x05, 0xA0, 0x00, 0x11]);
        let meta = sample_meta();
        let base_cp = DecodedTaskCheckpoints {
            epoch: 5,
            state: TaskCheckpoints {
                array_guid: meta.array_guid,
                entries: Vec::new(),
                last_sweep: Some(sample_last_sweep(OpKind::Scrub)),
            },
        };
        let (mut frame_errs, mut decode_errs) = (BTreeSet::new(), BTreeSet::new());

        for seed_b in 0..64u8 {
            let inp = [seed_b, 7, 13, 19, 23];
            let hdr = draw_corrupt_higher_epoch_intent_header(
                &mut Unstructured::new(&inp),
                &params,
                99,
                true,
                dev_len,
            );
            assert_intent_ab_corrupt_higher_epoch_fallback(
                &params,
                5,
                true,
                hdr.as_slice(),
                &bm,
                dev_len,
            );

            let bad_bm =
                draw_corrupt_higher_epoch_intent_bitmap(&mut Unstructured::new(&inp), &bm, 99);
            assert_intent_bitmap_ab_corrupt_higher_epoch_fallback(
                &params,
                5,
                true,
                &bm,
                bad_bm.as_slice(),
                dev_len,
            );

            let cfg =
                draw_corrupt_higher_epoch_config_slot(&mut Unstructured::new(&inp), &meta, 9, 99);
            let err =
                DecodedConfigPage::decode_slot(cfg.as_slice(), Some(meta.array_guid)).unwrap_err();
            frame_errs.insert(format!("{:?}", std::mem::discriminant(&err)));
            if let FrameError::Payload(ref ce) = err {
                decode_errs.insert(format!("{:?}", std::mem::discriminant(ce)));
            }
            assert_config_ab_corrupt_higher_epoch_fallback(&meta, 3, 5, cfg.as_slice());

            let cp = draw_corrupt_higher_epoch_checkpoints_slot(
                &mut Unstructured::new(&inp),
                &base_cp.state,
                99,
            );
            assert_checkpoints_ab_corrupt_higher_epoch_fallback(&base_cp, cp.as_slice());
        }

        let _: fn(ConfigDecodeError) = |_| {};
        assert_eq!(decode_errs.len(), 6, "all 6 ConfigDecodeError variants");
        assert!(frame_errs.len() >= 8, "framing + payload errors");
    }

    #[test]
    fn fuzz_parsers_one_exercises_all_roles_and_sub_arms() {
        const ROUNDS: usize = 20;
        let mut agg = ParserFuzzSummary::default();
        for seed in [0x5EED_0001u64, 0x5EED_0002u64] {
            let s = fuzz_parsers_one(seed, ROUNDS).unwrap_or_else(|f| panic!("{f}"));
            assert_eq!(s.total_inputs, (ROUNDS * 7) as u64);
            agg += s;
        }
        assert_eq!(agg.total_inputs, (2 * ROUNDS * 7) as u64);
    }
}
