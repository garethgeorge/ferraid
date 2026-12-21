//! Structure-aware deterministic byte-mutation parser chaos fuzzer.
//!
//! Uses `ChaCha8Rng` only (reproducible across runs and platforms) to hammer
//! every on-disk and control-plane parser boundary with random bytes, bit-flipped
//! valid images, truncations, extreme integer payloads (`u64::MAX`/`usize::MAX`),
//! trailing garbage, wrong roles/UUIDs, invalid UTF-8, deeply nested/oversized
//! JSON, and **valid-checksum (XXH3-128) hostile payloads**:
//!
//! 1. `format::sealed::SealedPage::{seal_to_bytes, seal_into, open}` across all 4 `PageRole`s
//! 2. `rebuild_state::{RebuildState, compute_resume_plan}` + `inspect_config_device`
//! 3. `intent::IntentLog::open` (with valid-`SealedPage` hostile headers & bitmaps)
//! 4. `meta::{ArrayMeta, Guid}` JSON deserialization + `validate()` + `resolve_member_spec()`
//! 5. `rpc::{RpcRequest, RpcResponse}` JSON deserialization
//! 6. `config_store::{read_both_slots, read_best, ConfigMirror::read_agree}` (torn slots,
//!    valid-`SealedPage` hostile headers, and valid-`payload_hash` hostile `ConfigPayload`s)

use ferraid_core::array::{ArrayStats, DiskHealth};
use ferraid_core::blockdev::{AlignedBuf, BlockDev};
use ferraid_core::config_store::{
    CommitPhase, ConfigMirror, ConfigStoreError, ReplicaId, read_best, read_both_slots, write_slot,
};
use ferraid_core::disk::DiskMetrics;
use ferraid_core::disk_ref::DiskRef;
use ferraid_core::format::config_page::{
    CONFIG_MIN_BYTES, CONFIG_PAYLOAD_LEN, ConfigDecodeError, ConfigPage, SlotInspectStatus,
    inspect_config_device,
};
use ferraid_core::format::sealed::{
    FORMAT_MAGIC, FORMAT_VERSION, PAGE_SIZE, PageRole, SEALED_BODY_LEN, SealedPage,
};
use ferraid_core::intent::{
    IntentBitmapPage, IntentError, IntentHeaderPage, IntentLog, IntentParams, REGIONS_PER_PAGE,
};
use ferraid_core::meta::{
    ARRAY_META_FORMAT_VERSION, ArrayMeta, ConfigPlacement, DEFAULT_IO_ALIGN, Guid, Hash128,
    MAX_ARRAY_NAME_LEN, MAX_LINEAGE_ENTRIES, MAX_MEMBERS, MemberMeta, MemberRole, MemberState,
    PoolGuid, PoolName,
};
use ferraid_core::parity::{DataSlot, ParityKind};
use ferraid_core::rebuild_state::{RebuildState, RebuildStatePage, compute_resume_plan};
use ferraid_proto::rpc::{
    ArrayEvent, ConfirmFlags, JobAction, LatencyHist, PlanAction, RpcErrorCode, RpcRequest,
    RpcResponse, StatusInfo, VdevStatus, WireRequest, WireResponse,
};
use ferraid_proto::status::{ArrayState, ArrayStatus, MemberStatus, MetadataStatus};
use ferraid_sim::testkit::drive;
use ferraid_sim::{SimDev, SimExecutor, sim_test_seed, substream};
use rand::Rng;
use rand_chacha::ChaCha8Rng;

const PAGE: u64 = PAGE_SIZE as u64;
const CONFIG_BYTES: u64 = CONFIG_MIN_BYTES;

fn sample_guid(seed: u8) -> Guid {
    let mut b = [0u8; 16];
    for (i, byte) in b.iter_mut().enumerate() {
        *byte = seed.wrapping_add(i as u8);
    }
    Guid(b)
}

fn sample_meta() -> ArrayMeta {
    ArrayMeta {
        format_version: ARRAY_META_FORMAT_VERSION,
        array_guid: PoolGuid::try_new(sample_guid(0xAA)).expect("non-zero pool guid"),
        array_name: PoolName::new("tank").expect("valid pool name"),
        granule_size: 4096,
        region_size: 16384,
        io_align: DEFAULT_IO_ALIGN,
        expected_host_replicas: 0,
        config_placement: ConfigPlacement::All,
        members: vec![
            MemberMeta::new_data(
                ferraid_core::meta::PayloadPartUuid::try_new(sample_guid(0x10)).unwrap(),
                DataSlot::new(0).expect("valid data slot"),
                MemberState::Ok,
                1 << 20,
                Some(ferraid_core::meta::MetaPartUuid::try_new(sample_guid(0x11)).unwrap()),
            ),
            MemberMeta::new_data(
                ferraid_core::meta::PayloadPartUuid::try_new(sample_guid(0x20)).unwrap(),
                DataSlot::new(1).expect("valid data slot"),
                MemberState::Ok,
                1 << 20,
                Some(ferraid_core::meta::MetaPartUuid::try_new(sample_guid(0x21)).unwrap()),
            ),
            MemberMeta::new_parity(
                ferraid_core::meta::PayloadPartUuid::try_new(sample_guid(0x30)).unwrap(),
                ParityKind::P,
                MemberState::Ok,
                1 << 20,
                0,
                Some(ferraid_core::meta::MetaPartUuid::try_new(sample_guid(0x31)).unwrap()),
                None,
            ),
        ],
        lineage: vec![],
    }
}

fn sample_rebuild_state() -> RebuildState {
    RebuildState {
        array_guid: ferraid_core::meta::PoolGuid::try_new(sample_guid(0xAA)).unwrap(),
        member_role: MemberRole::Data,
        clean_pause: false,
        old_part_uuid: ferraid_core::meta::PayloadPartUuid::try_new(sample_guid(0x10)).unwrap(),
        new_part_uuid: ferraid_core::meta::PayloadPartUuid::try_new(sample_guid(0x40)).unwrap(),
        new_meta_part_uuid: Some(
            ferraid_core::meta::MetaPartUuid::try_new(sample_guid(0x41)).unwrap(),
        ),
        new_intent_part_uuid: None,
        cursor_granule: 128,
        parity_epoch: 7,
    }
}

/// Stamp a valid XXH3-128 SealedPage trailer onto an arbitrary 4096-byte page buffer.
fn stamp_sealed_trailer(page: &mut [u8]) {
    ferraid_sim::parser_fuzz::structured::stamp_sealed_trailer(page);
}

/// Mutate a byte buffer with deterministic structure-unaware perturbations
/// (bit flips, byte overwrites, truncations, trailing garbage, invalid UTF-8).
fn mutate_bytes(base: &[u8], rng: &mut ChaCha8Rng) -> Vec<u8> {
    let mut out = base.to_vec();
    let ops = rng.random_range(1..=4usize);
    for _ in 0..ops {
        let mode: u8 = rng.random_range(0..7);
        match mode {
            // Single bit flip
            0 if !out.is_empty() => {
                let idx = rng.random_range(0..out.len());
                let bit = rng.random_range(0..8u32);
                out[idx] ^= 1u8 << bit;
            }
            // Random burst overwrite
            1 if !out.is_empty() => {
                let start = rng.random_range(0..out.len());
                let max_len = (out.len() - start).min(64);
                let len = rng.random_range(1..=max_len);
                for b in &mut out[start..start + len] {
                    *b = rng.random();
                }
            }
            // Truncation
            2 if !out.is_empty() => {
                let new_len = rng.random_range(0..out.len());
                out.truncate(new_len);
            }
            // Append trailing garbage (including NULs and invalid UTF-8)
            3 => {
                let extra = rng.random_range(1..=64usize);
                for _ in 0..extra {
                    out.push(rng.random());
                }
            }
            // Inject invalid UTF-8 bytes
            4 if !out.is_empty() => {
                const BAD_UTF8: &[u8] = &[0xFF, 0xFE, 0xC0, 0xAF, 0xED, 0xA0, 0x80, 0x80, 0x00];
                let idx = rng.random_range(0..out.len());
                out[idx] = BAD_UTF8[rng.random_range(0..BAD_UTF8.len())];
            }
            // Splice extreme decimal integer string into JSON-like text
            5 if out.len() > 4 => {
                const EXTREMES: &[&[u8]] = &[
                    b"18446744073709551615",
                    b"18446744073709551616",
                    b"9223372036854775808",
                    b"18446744073709547520",
                    b"-1",
                    b"0",
                    b"1e309",
                ];
                let pos = rng.random_range(0..out.len());
                let tok = EXTREMES[rng.random_range(0..EXTREMES.len())];
                out.splice(pos..pos, tok.iter().copied());
            }
            // Delete slice (or no-op if buffer is tiny)
            _ => {
                if out.len() > 2 {
                    let a = rng.random_range(0..out.len());
                    let b = rng.random_range(a..=out.len());
                    out.drain(a..b);
                }
            }
        }
    }
    out
}

async fn write_page_durable(dev: &SimDev, off: u64, page: &[u8]) {
    let mut buf = AlignedBuf::new(PAGE_SIZE);
    buf.as_mut_slice().copy_from_slice(page);
    dev.write_at(off, &buf).await.unwrap();
    dev.flush().await.unwrap();
}

// ============================================================================
// 1. SealedPage parser fuzzer (`SealedPage::open`, `ConfigPage`, `RebuildState`)
// ============================================================================

#[test]
fn fuzz_sealed_page_parser() {
    let seed = sim_test_seed("fuzz_sealed_page_parser");
    let mut rng = substream(seed.get(), "parser_chaos.sealed");
    let meta = sample_meta();
    let guid = meta.array_guid;
    let other_guid = PoolGuid::try_new(sample_guid(0xBB)).expect("non-zero pool guid");

    let cfg_page =
        ConfigPage::try_from_meta(&meta, 7, 11, CommitPhase::Committed, Hash128::ZERO).unwrap();
    let valid_cfg_bytes = SealedPage::seal_to_bytes(&cfg_page);

    let hdr_page = IntentHeaderPage::new(
        &IntentParams::new(guid.as_guid().0, [0x77; 16], 4096, 64),
        5,
        true,
    );
    let valid_hdr_bytes = SealedPage::seal_to_bytes(&hdr_page);

    let bm_page = IntentBitmapPage::new(guid.as_guid().0, 5, &[0x5A; 16]);
    let valid_bm_bytes = SealedPage::seal_to_bytes(&bm_page);

    let valid_rb_bytes = sample_rebuild_state().encode_page();

    let baselines = [
        valid_cfg_bytes,
        valid_hdr_bytes,
        valid_bm_bytes,
        valid_rb_bytes,
    ];

    // All-zeros page MUST fail open across every typed SealedPage::open.
    let zeros = [0u8; PAGE_SIZE];
    assert!(SealedPage::open::<ConfigPage>(&zeros).is_none());
    assert!(SealedPage::open::<IntentHeaderPage>(&zeros).is_none());
    assert!(SealedPage::open::<IntentBitmapPage>(&zeros).is_none());
    assert!(SealedPage::open::<RebuildStatePage>(&zeros).is_none());

    // 2,500 random / length-mutated / bit-flipped / torn / mutated buffers.
    for i in 0..2_500usize {
        let base = &baselines[i % baselines.len()];
        let buf: Vec<u8> = match i % 5 {
            // Pure random bytes of varied lengths (0..=8192)
            0 => {
                let len = match i % 25 {
                    0 => 0,
                    5 => PAGE_SIZE - 1,
                    10 => PAGE_SIZE,
                    15 => PAGE_SIZE + 1,
                    _ => rng.random_range(0..=PAGE_SIZE + 512),
                };
                let mut v = vec![0u8; len];
                rng.fill(v.as_mut_slice());
                v
            }
            // Bit-flipped valid page (guaranteed SealedPage::open -> None when non-equal)
            1 => {
                let mut p = base.to_vec();
                let flips = rng.random_range(1..=8usize);
                for _ in 0..flips {
                    let pos = rng.random_range(0..PAGE_SIZE);
                    let bit = rng.random_range(0..8u32);
                    p[pos] ^= 1u8 << bit;
                }
                if p.as_slice() != base.as_slice() {
                    assert!(SealedPage::open::<ConfigPage>(&p).is_none());
                    assert!(SealedPage::open::<IntentHeaderPage>(&p).is_none());
                    assert!(SealedPage::open::<IntentBitmapPage>(&p).is_none());
                    assert!(SealedPage::open::<RebuildStatePage>(&p).is_none());
                }
                p
            }
            // Truncation / extension of valid page
            2 => {
                let len = if rng.random_bool(0.5) {
                    rng.random_range(0..PAGE_SIZE)
                } else {
                    rng.random_range((PAGE_SIZE + 1)..=(PAGE_SIZE * 2))
                };
                let mut p = base.to_vec();
                p.resize(len, rng.random());
                assert!(SealedPage::open::<ConfigPage>(&p).is_none());
                p
            }
            // Torn half-page (first half valid, second half zeros/random)
            3 => {
                let mut p = base.to_vec();
                let split = rng.random_range(1..PAGE_SIZE);
                if rng.random_bool(0.5) {
                    p[split..].fill(0);
                } else {
                    rng.fill(&mut p[split..]);
                }
                p
            }
            // Mutated valid page via generic mutator
            _ => mutate_bytes(base, &mut rng),
        };

        if let Some(cp) = SealedPage::open::<ConfigPage>(&buf) {
            let _ = cp.decode_and_verify(Some(&guid));
            let _ = cp.decode_and_verify(Some(&other_guid));
            let _ = cp.decode_and_verify(None);
        }
        if let Some(rb) = SealedPage::open::<RebuildStatePage>(&buf) {
            let _ = RebuildState::try_from_wire(rb);
        }
        let _ = RebuildState::decode_page(&buf);
        let _ = SealedPage::open::<IntentHeaderPage>(&buf);
        let _ = SealedPage::open::<IntentBitmapPage>(&buf);
    }

    // 500 VALID-CHECKSUM hostile SealedPage buffers (forging XXH3-128 trailer directly!).
    for i in 0..500usize {
        let mut page = vec![0u8; PAGE_SIZE];
        rng.fill(page.as_mut_slice());
        let valid_magic = i % 5 != 0;
        let valid_ver = i % 5 != 1;
        if valid_magic {
            page[0..8].copy_from_slice(&FORMAT_MAGIC);
        } else {
            let mut bad = *b"BADMAGIC";
            if i % 2 == 0 {
                rng.fill(&mut bad);
                if bad == FORMAT_MAGIC {
                    bad[0] ^= 0xFF;
                }
            }
            page[0..8].copy_from_slice(&bad);
        }
        if valid_ver {
            page[8..12].copy_from_slice(&FORMAT_VERSION.to_le_bytes());
        } else {
            let bad_ver: u32 = match i % 3 {
                0 => 0,
                1 => 1,
                _ => u32::MAX,
            };
            page[8..12].copy_from_slice(&bad_ver.to_le_bytes());
        }
        let roles = [
            PageRole::Config as u8,
            PageRole::IntentHeader as u8,
            PageRole::IntentBitmap as u8,
            PageRole::RebuildState as u8,
            0,
            5,
            255,
        ];
        page[12] = roles[i % roles.len()];
        if i % 2 == 0 {
            page[16..32].copy_from_slice(&guid.as_guid().0);
        }
        stamp_sealed_trailer(&mut page);

        if let Some(cp) = SealedPage::open::<ConfigPage>(&page) {
            if !valid_magic {
                assert_eq!(
                    cp.decode_and_verify(Some(&guid)),
                    Err(ConfigDecodeError::BadMagic)
                );
            } else if !valid_ver {
                assert!(matches!(
                    cp.decode_and_verify(Some(&guid)),
                    Err(ConfigDecodeError::UnsupportedFormatVersion(_))
                ));
            } else if page[12] != PageRole::Config as u8 {
                assert_eq!(
                    cp.decode_and_verify(Some(&guid)),
                    Err(ConfigDecodeError::BadRole(page[12]))
                );
            } else {
                let _ = cp.decode_and_verify(Some(&guid));
            }
        }
        if let Some(rb) = SealedPage::open::<RebuildStatePage>(&page) {
            if !valid_magic || !valid_ver || page[12] != PageRole::RebuildState as u8 {
                assert!(RebuildState::try_from_wire(rb).is_none());
            } else {
                let _ = RebuildState::try_from_wire(rb);
            }
        }
    }

    // `seal_into` buffer boundary checks.
    let mut exact_out = AlignedBuf::new(PAGE_SIZE);
    SealedPage::seal_into(&cfg_page, &mut exact_out);
    assert!(SealedPage::open::<ConfigPage>(exact_out.as_slice()).is_some());
    assert_eq!(SEALED_BODY_LEN + 16, PAGE_SIZE);
}

// ============================================================================
// 2. RebuildStatePage & inspect_config_device fuzzer
// ============================================================================

#[test]
fn fuzz_rebuild_state_and_inspect_config_parser() {
    let seed = sim_test_seed("fuzz_rebuild_state_and_inspect_config_parser");
    let mut rng = substream(seed.get(), "parser_chaos.rebuild_inspect");
    let mut ex = SimExecutor::from_seed(seed.get());
    let meta = sample_meta();
    let array_guid = meta.array_guid;

    // Sub-8KiB & odd-sized devices must never panic or error in inspect_config_device.
    for &dev_len in &[0u64, 512, 1024, 3584, 4096, 4096 + 512, 8192] {
        let dev = SimDev::new(dev_len, substream(dev_len, "tiny-inspect"));
        let d = dev.clone();
        let report = drive(&mut ex, async move { inspect_config_device(&d).await }).unwrap();
        assert_eq!(report.device_len_bytes, dev_len);
        for (slot_idx, slot) in report.slots.iter().enumerate() {
            let slot_end = ((slot_idx as u64) + 1) * PAGE;
            if dev_len < slot_end {
                assert!(matches!(slot, SlotInspectStatus::OutOfRange));
            } else {
                assert!(matches!(slot, SlotInspectStatus::Blank));
            }
        }
    }

    // RebuildState baseline roundtrip + resume plan sanity.
    let valid_rb = sample_rebuild_state();
    let valid_rb_page = valid_rb.encode_page();
    assert_eq!(
        RebuildState::decode_page(&valid_rb_page),
        Some(valid_rb.clone())
    );

    // 400 random / bit-flipped / torn raw pages fed to RebuildState::decode_page & inspect_config_device.
    let cfg_dev = SimDev::new(CONFIG_BYTES, substream(1, "inspect-fuzz-dev"));
    for i in 0..400usize {
        let mut page = if i % 2 == 0 {
            let mut p = vec![0u8; PAGE_SIZE];
            rng.fill(p.as_mut_slice());
            p
        } else {
            let mut p = valid_rb_page.to_vec();
            let pos = rng.random_range(0..PAGE_SIZE);
            p[pos] ^= 1u8 << rng.random_range(0..8u32);
            p
        };
        if i % 10 == 0 {
            let cut = rng.random_range(1..PAGE_SIZE);
            page[cut..].fill(0);
        }
        assert!(RebuildState::decode_page(&page).is_none());

        let d = cfg_dev.clone();
        let rep = drive(&mut ex, async move {
            write_page_durable(&d, 0, &page).await;
            write_page_durable(&d, PAGE, &page).await;
            inspect_config_device(&d).await
        })
        .expect("inspect_config_device must not IO-error on corrupt pages");
        for s in rep.slots {
            assert!(!matches!(s, SlotInspectStatus::Valid(_)));
        }
    }

    // 500 VALID-SealedPage hostile RebuildStatePage payloads.
    for i in 0..500usize {
        let mut wire = valid_rb.to_wire();
        let mut expect_none = false;

        match i % 7 {
            // Bad magic
            0 => {
                wire.magic = *b"BADMAGIC";
                expect_none = true;
            }
            // Bad format version
            1 => {
                wire.format_version = (FORMAT_VERSION + 1).into();
                expect_none = true;
            }
            // Wrong PageRole (e.g. Config instead of RebuildState)
            2 => {
                wire.role = PageRole::Config as u8;
                expect_none = true;
            }
            // Invalid member_role byte (2..=255)
            3 => {
                wire.member_role = rng.random_range(2..=255u8);
                expect_none = true;
            }
            // Invalid clean_pause byte (2..=255)
            4 => {
                wire.clean_pause = rng.random_range(2..=255u8);
                expect_none = true;
            }
            // Hostile extreme cursor / epoch values
            5 => {
                wire.cursor_granule = match i % 3 {
                    0 => 0u64.into(),
                    1 => u64::MAX.into(),
                    _ => (1u64 << 62).into(),
                };
                wire.parity_epoch = u64::MAX.into();
            }
            // Zero GUIDs or wrong array GUID
            _ => {
                if i % 2 == 0 {
                    wire.array_guid = [0u8; 16];
                } else {
                    wire.new_part_uuid = [0u8; 16];
                }
            }
        }

        let sealed = SealedPage::seal_to_bytes(&wire);
        let decoded = RebuildState::decode_page(&sealed);
        if expect_none {
            assert_eq!(
                decoded, None,
                "hostile rebuild_state iter {i} must fail decode"
            );
        }
        if let Some(st) = decoded {
            // Feeding any decoded hostile RebuildState into compute_resume_plan must never panic.
            let _ = compute_resume_plan(&st, MemberRole::Data, true, 0, Some(&[0, 1, u64::MAX]), 4);
            let _ = compute_resume_plan(&st, MemberRole::Parity, true, u64::MAX, None, 0);
        }

        // Also inspect via inspect_config_device (wrong role/magic must yield Invalid, never Valid).
        let d = cfg_dev.clone();
        let rep = drive(&mut ex, async move {
            write_page_durable(&d, 0, &sealed).await;
            inspect_config_device(&d).await
        })
        .unwrap();
        assert!(!matches!(rep.slots[0], SlotInspectStatus::Valid(_)));
        let _ = array_guid;
    }
}

// ============================================================================
// 3. IntentLog::open fuzzer with VALID-SealedPage hostile headers & corrupt bitmaps
// ============================================================================

#[test]
fn fuzz_intent_log_open_hostile_valid_sealed_headers() {
    let seed = sim_test_seed("fuzz_intent_log_open_hostile_valid_sealed_headers");
    let mut rng = substream(seed.get(), "parser_chaos.intent");
    let mut ex = SimExecutor::from_seed(seed.get());
    let uuid = sample_guid(0xCC).0;

    // 8-page simulated intent window (header A/B + up to 3 bitmap pairs = 96_960 regions max).
    let win_len = 8 * PAGE;
    let dev = SimDev::new(win_len, substream(1, "intent-fuzz-dev"));

    let make_hdr = |u: &[u8; 16], epoch: u64, rc: u64, rs: u64, clean: u8| -> IntentHeaderPage {
        IntentHeaderPage {
            magic: FORMAT_MAGIC,
            format_version: FORMAT_VERSION.into(),
            role: PageRole::IntentHeader as u8,
            clean_shutdown: clean,
            reserved: 0u16.into(),
            array_guid: *u,
            epoch: epoch.into(),
            region_count: rc.into(),
            region_size: rs.into(),
            parity_epoch: 0u64.into(),
            parity_part_uuid: [0x77; 16],
            reserved_tail: [0u8; 4000],
        }
    };

    // Part A: Explicit matrix of extreme / invalid (region_count, region_size)
    // sealed with VALID XXH3-128 checksums — must return clean Err, NEVER panic/overflow/OOM!
    let hostile_pairs: &[(u64, u64)] = &[
        (0, 0),
        (0, 4096),
        (0, u64::MAX),
        (1, 0),
        (1, 3),
        (4, 4097),
        (16, 12288),
        (u64::MAX, 0),
        (u64::MAX, 1),
        (u64::MAX, 2),
        (u64::MAX, 4096),
        (u64::MAX, u64::MAX),
        (u64::MAX - 1, 1),
        (u64::MAX / 2, 4),
        (usize::MAX as u64, 1),
        (usize::MAX as u64, 4096),
        (1u64 << 63, 1),
        (1u64 << 63, 2),
        (1u64 << 60, 16),
        (1u64 << 48, 4096),
        (1u64 << 32, 4096),
        // Exceeds our 8-page window (max 3 pairs = 3 * 32_320 = 96_960 regions):
        (3 * REGIONS_PER_PAGE + 1, 4096),
        (1_000_000, 4096),
        (REGIONS_PER_PAGE * 1000, 65536),
    ];

    for (idx, &(rc, rs)) in hostile_pairs.iter().enumerate() {
        let hdr = make_hdr(&uuid, (idx as u64) + 10, rc, rs, (idx % 2) as u8);
        let page = SealedPage::seal_to_bytes(&hdr);

        let d = dev.clone();
        let blank = [0u8; PAGE_SIZE];
        let res = drive(&mut ex, async move {
            write_page_durable(&d, 0, &page).await;
            write_page_durable(&d, PAGE, &blank).await;
            IntentLog::open(d).await
        });
        match res {
            Err(IntentError::NoValidHeader) => {}
            Ok(_) => panic!("hostile intent header ({rc}, {rs}) MUST fail open"),
            Err(other) => panic!("hostile intent header ({rc}, {rs}): unexpected err {other:?}"),
        }
    }

    // Part B: Valid-checksum malformed header payloads (bad magic, bad version,
    // wrong role, invalid clean_shutdown, zero epoch).
    for i in 0..240usize {
        let mut hdr = make_hdr(&uuid, 100 + i as u64, 64, 4096, 1);
        match i % 5 {
            0 => {
                hdr.magic = *b"BADMAGIC";
            }
            1 => {
                hdr.format_version = match i % 3 {
                    0 => 0u32.into(),
                    1 => 1u32.into(),
                    _ => (FORMAT_VERSION + 1).into(),
                };
            }
            2 => {
                hdr.role = match i % 4 {
                    0 => PageRole::IntentBitmap as u8,
                    1 => PageRole::Config as u8,
                    2 => 0,
                    _ => 255,
                };
            }
            3 => {
                hdr.clean_shutdown = rng.random_range(2..=255u8);
            }
            _ => {
                hdr.epoch = 0u64.into();
            }
        }
        let page = SealedPage::seal_to_bytes(&hdr);
        let blank = [0u8; PAGE_SIZE];
        let d = dev.clone();
        let res = drive(&mut ex, async move {
            write_page_durable(&d, 0, &page).await;
            write_page_durable(&d, PAGE, &blank).await;
            IntentLog::open(d).await
        });
        assert!(
            matches!(res, Err(IntentError::NoValidHeader)),
            "malformed header iter {i} must yield NoValidHeader, got {:?}",
            res.err()
        );
    }

    // Part C: 300 randomized full-window mutations (random/torn/hostile headers +
    // wrong-role/wrong-version/wrong-GUID/corrupt bitmap pages across both A/B slots).
    for i in 0..300usize {
        let rc: u64 = rng.random_range(1..=2 * REGIONS_PER_PAGE);
        let rs: u64 = 4096;
        let d = dev.clone();
        let params = IntentParams::new(uuid, [0x77; 16], rs, rc);
        let log = drive(&mut ex, async move { IntentLog::create(d, params).await }).unwrap();
        drop(log);

        let muts = rng.random_range(1..=4usize);
        for m in 0..muts {
            let pno = rng.random_range(0..8u64);
            let mut page = [0u8; PAGE_SIZE];
            match rng.random_range(0..5u8) {
                0 => rng.fill(page.as_mut_slice()),
                1 => {
                    let mut raw_bits = [0u8; 64];
                    rng.fill(raw_bits.as_mut_slice());
                    let mut bm = IntentBitmapPage::new(uuid, 1000 + m as u64, &raw_bits);
                    match m % 3 {
                        0 => bm.role = PageRole::IntentHeader as u8,
                        1 => bm.format_version = (FORMAT_VERSION + 1).into(),
                        _ => bm.epoch = 0u64.into(),
                    }
                    page = SealedPage::seal_to_bytes(&bm);
                }
                2 => {
                    let mut wrong = uuid;
                    wrong[0] ^= 0xFF;
                    let bm = IntentBitmapPage::new(wrong, 1000 + m as u64, &[0xFF; 8]);
                    page = SealedPage::seal_to_bytes(&bm);
                }
                3 => {
                    let bad = make_hdr(&uuid, 1000 + m as u64, u64::MAX, 4096, 1);
                    page = SealedPage::seal_to_bytes(&bad);
                }
                _ => {}
            }
            let d2 = dev.clone();
            drive(&mut ex, async move {
                write_page_durable(&d2, pno * PAGE, &page).await;
            });
        }

        let d = dev.clone();
        let res = drive(&mut ex, async move { IntentLog::open(d).await });
        if let Ok(opened) = res {
            let st = opened.stats();
            assert!(
                st.dirty_count <= opened.params().region_count(),
                "iter {i}: dirty_count exceeds region_count"
            );
            let _ = opened.dirty_regions();
        }
    }
}

// ============================================================================
// 4. ArrayMeta JSON + validate() + ConfigPage encode + Guid::parse fuzzer
// ============================================================================

#[test]
fn fuzz_array_meta_json_and_validate() {
    let seed = sim_test_seed("fuzz_array_meta_json_and_validate");
    let mut rng = substream(seed.get(), "parser_chaos.meta");
    let valid_meta = sample_meta();
    let valid_json = serde_json::to_vec(&valid_meta).unwrap();
    assert_eq!(
        serde_json::from_slice::<ArrayMeta>(&valid_json).unwrap(),
        valid_meta
    );
    assert_eq!(valid_meta.validate(), Ok(()));

    let g_arr = sample_guid(0xAA).to_string();
    let g_d0 = sample_guid(0x10).to_string();
    let g_d0_m = sample_guid(0x11).to_string();
    let g_p0 = sample_guid(0x30).to_string();
    let g_p0_m = sample_guid(0x31).to_string();

    let mut hostile_docs: Vec<Vec<u8>> = vec![
        b"".to_vec(),
        b"{}".to_vec(),
        b"null".to_vec(),
        b"[]".to_vec(),
        b"\xff\xfe\xfd\x00".to_vec(),
        format!("{}{}", "[".repeat(500), "]".repeat(500)).into_bytes(),
        format!("{}{}", "{\"a\":".repeat(500), "0}".repeat(500)).into_bytes(),
        format!(
            r#"{{"format_version":2,"array_guid":"{g_arr}","array_name":"{}","granule_size":4096,"region_size":16384,"config_placement":"all","members":[]}}"#,
            "A".repeat(128 * 1024)
        )
        .into_bytes(),
        // Valid-looking except has_config=true with Guid::ZERO meta_part_uuid
        format!(
            r#"{{"format_version":2,"array_guid":"{g_arr}","array_name":"bad-cfg","granule_size":4096,"region_size":16384,"config_placement":"all","members":[
                {{"part_uuid":"{g_d0}","role":"data","state":"ok","usable_bytes":1048576,"slot":0,"parity_epoch":0,"has_config":true,"meta_part_uuid":"00000000-0000-0000-0000-000000000000","intent_part_uuid":"00000000-0000-0000-0000-000000000000"}},
                {{"part_uuid":"{g_p0}","role":"parity","state":"ok","usable_bytes":1048576,"slot":0,"parity_epoch":0,"has_config":true,"meta_part_uuid":"{g_p0_m}","intent_part_uuid":"00000000-0000-0000-0000-000000000000"}}
            ]}}"#
        )
        .into_bytes(),
        // Data member carrying non-zero intent_part_uuid or non-zero parity_epoch
        format!(
            r#"{{"format_version":2,"array_guid":"{g_arr}","array_name":"bad-data-intent","granule_size":4096,"region_size":16384,"config_placement":"all","members":[
                {{"part_uuid":"{g_d0}","role":"data","state":"ok","usable_bytes":1048576,"slot":0,"parity_epoch":1,"has_config":true,"meta_part_uuid":"{g_d0_m}","intent_part_uuid":"{g_p0_m}"}},
                {{"part_uuid":"{g_p0}","role":"parity","state":"ok","usable_bytes":1048576,"slot":0,"parity_epoch":0,"has_config":true,"meta_part_uuid":"{g_p0_m}","intent_part_uuid":"00000000-0000-0000-0000-000000000000"}}
            ]}}"#
        )
        .into_bytes(),
    ];
    for &gs in &[0u64, 1, 511, 512, 4095, 4096, 1 << 63, u64::MAX] {
        for &rs in &[0u64, 1, 4096, 1 << 63, u64::MAX] {
            hostile_docs.push(
                format!(
                    r#"{{"format_version":2,"array_guid":"{g_arr}","array_name":"sz","granule_size":{gs},"region_size":{rs},"config_placement":"all","members":[
                        {{"part_uuid":"{g_d0}","role":"data","state":"ok","usable_bytes":1048576,"slot":0,"meta_part_uuid":"{g_d0_m}"}},
                        {{"part_uuid":"{g_p0}","role":"parity","state":"ok","usable_bytes":1048576,"slot":0,"parity_epoch":0,"meta_part_uuid":"{g_p0_m}"}}
                    ]}}"#
                )
                .into_bytes(),
            );
        }
    }

    for doc in &hostile_docs {
        if let Ok(meta) = serde_json::from_slice::<ArrayMeta>(doc)
            && meta.validate().is_ok()
        {
            assert!(meta.to_layout().is_ok());
            assert!(
                ConfigPage::try_from_meta(&meta, 1, 1, CommitPhase::Committed, Hash128::ZERO)
                    .is_ok()
            );
            for m in &meta.members {
                let _ = m.label();
            }
        }
    }

    // Part B: 2,500 random & mutated JSON buffers.
    for i in 0..2_500usize {
        let bytes = match i % 4 {
            0 => mutate_bytes(&valid_json, &mut rng),
            1 => {
                let len = rng.random_range(0..=512usize);
                let mut v = vec![0u8; len];
                rng.fill(v.as_mut_slice());
                v
            }
            2 => {
                let mut v = valid_json.clone();
                let extra = rng.random_range(1..=32usize);
                for _ in 0..extra {
                    v.push(rng.random());
                }
                v
            }
            _ => {
                let cut = rng.random_range(0..valid_json.len());
                valid_json[..cut].to_vec()
            }
        };
        if let Ok(meta) = serde_json::from_slice::<ArrayMeta>(&bytes)
            && meta.validate().is_ok()
        {
            assert!(meta.to_layout().is_ok());
            assert!(
                ConfigPage::try_from_meta(&meta, 1, 1, CommitPhase::Committed, Hash128::ZERO)
                    .is_ok()
            );
            for m in &meta.members {
                let _ = m.label();
            }
        }
    }

    // Part C: Fuzz `Guid::parse` and `ArrayMeta::resolve_member_spec`.
    for i in 0..1_000usize {
        let len = match i % 5 {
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
        let _ = Guid::parse(&s);
        let _ = valid_meta.resolve_member_spec(&s);
    }
}

// ============================================================================
// 5. RPC JSON deserialization fuzzer (`RpcRequest` & `RpcResponse`)
// ============================================================================

#[test]
fn fuzz_rpc_json_deserialization() {
    let seed = sim_test_seed("fuzz_rpc_json_deserialization");
    let mut rng = substream(seed.get(), "parser_chaos.rpc");

    let req_samples: Vec<Vec<u8>> = vec![
        RpcRequest::Ping,
        RpcRequest::Status,
        RpcRequest::Events {
            since_seq: Some(0),
            limit: Some(16),
            wait_ms: None,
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
            action: PlanAction::DiskFail { disk: "d0".into() },
            expected_fingerprint: "aa".repeat(32),
            expected_seqno: 1,
            confirm: ConfirmFlags::default(),
        },
        RpcRequest::Scrub { verify_only: false },
        RpcRequest::Scrub { verify_only: true },
        RpcRequest::JobControl {
            op: ferraid_core::array::OpKind::Scrub,
            action: JobAction::Pause,
        },
    ]
    .into_iter()
    .map(|r| serde_json::to_vec(&WireRequest::new(r)).unwrap())
    .collect();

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
            granule_size: 4096,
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
    };

    let resp_samples: Vec<Vec<u8>> = vec![
        RpcResponse::Pong,
        RpcResponse::Status(status_sample),
        RpcResponse::Accepted {
            job: Some(ferraid_core::array::OpKind::Scrub),
        },
        RpcResponse::Ok,
        RpcResponse::Error {
            code: RpcErrorCode::Internal,
            message: "boom".into(),
        },
    ]
    .into_iter()
    .map(|r| serde_json::to_vec(&WireResponse::new(Some(1), r)).unwrap())
    .collect();

    for b in &req_samples {
        assert!(serde_json::from_slice::<WireRequest>(b).is_ok());
    }
    for b in &resp_samples {
        assert!(serde_json::from_slice::<WireResponse>(b).is_ok());
    }

    let mut hostile: Vec<Vec<u8>> = vec![
        b"".to_vec(),
        b"null".to_vec(),
        b"{}".to_vec(),
        b"[]".to_vec(),
        b"\"UnknownVariant\"".to_vec(),
        b"{\"Fail\":{}}".to_vec(),
        b"{\"Replace\":{\"disk\":123,\"path\":null}}".to_vec(),
        b"{\"Status\":{\"version\":\"\",\"uptime_ms\":18446744073709551615}}".to_vec(),
        b"{\"Status\":{\"version\":\"\",\"uptime_ms\":-1}}".to_vec(),
        b"\"Ping\" trailing".to_vec(),
        b"\x80\x81\xfe\xff".to_vec(),
        format!("{}{}", "[".repeat(500), "]".repeat(500)).into_bytes(),
        format!("{}{}", "{\"x\":".repeat(500), "1}".repeat(500)).into_bytes(),
        format!(r#"{{"Error":{{"message":"{}"}}}}"#, "X".repeat(128 * 1024)).into_bytes(),
    ];

    for i in 0..3_000usize {
        let buf = match i % 4 {
            0 => mutate_bytes(&req_samples[i % req_samples.len()], &mut rng),
            1 => mutate_bytes(&resp_samples[i % resp_samples.len()], &mut rng),
            2 => {
                let len = rng.random_range(0..=512usize);
                let mut v = vec![0u8; len];
                rng.fill(v.as_mut_slice());
                v
            }
            _ => {
                let mut v = resp_samples[i % resp_samples.len()].clone();
                v.extend_from_slice(&[0xFF, 0x00, b'}']);
                v
            }
        };
        hostile.push(buf);
    }

    for buf in &hostile {
        let _ = serde_json::from_slice::<RpcRequest>(buf);
        let _ = serde_json::from_slice::<RpcResponse>(buf);
        let _ = serde_json::from_slice::<WireRequest>(buf);
        let _ = serde_json::from_slice::<WireResponse>(buf);
        let _ = serde_json::from_slice::<ArrayEvent>(buf);
    }
}

// ============================================================================
// 6. ConfigPage + 8 KiB config-slot chaos (valid-SealedPage & valid-payload_hash)
// ============================================================================

#[test]
fn fuzz_config_store_slots_and_hostile_valid_checksum_blobs() {
    let seed = sim_test_seed("fuzz_config_store_slots_and_hostile_valid_checksum_blobs");
    let mut rng = substream(seed.get(), "parser_chaos.config_store");
    let mut ex = SimExecutor::from_seed(seed.get());

    let valid_meta = sample_meta();
    let array_guid = valid_meta.array_guid;
    let dev = SimDev::new(CONFIG_BYTES, substream(1, "cfg-slot-fuzz"));

    // Write valid seqno 1 into Slot B (Page 1) so we also verify fallback from hostile Slot A.
    {
        let d = dev.clone();
        let m = valid_meta.clone();
        drive(&mut ex, async move {
            write_slot(&d, 1, 1, 1, CommitPhase::Committed, Hash128::ZERO, &m).await
        })
        .unwrap();
    }

    let valid_page =
        ConfigPage::try_from_meta(&valid_meta, 50, 50, CommitPhase::Committed, Hash128::ZERO)
            .unwrap();

    // Part A: Valid-XXH3-128 hostile ConfigPageHeader variants written to Slot A (Page 0).
    for variant in 0..10usize {
        let mut p = valid_page;
        match variant {
            0 => p.header.magic = *b"BADMAGIC",
            1 => p.header.format_version = (FORMAT_VERSION + 1).into(),
            2 => p.header.role = PageRole::RebuildState as u8,
            3 => p.header.phase = 7,
            4 => p.header.seqno = 0u64.into(),
            5 => p.header.epoch = 0u64.into(),
            6 => p.header.array_guid = sample_guid(0x99).0,
            7 => p.header.payload_len = (CONFIG_PAYLOAD_LEN as u16 + 1).into(),
            8 => p.header.payload_hash[0] ^= 0xFF,
            _ => p.header.reserved1[3] = 0xAA,
        }
        assert!(p.decode_and_verify(Some(&array_guid)).is_err());

        let sealed = SealedPage::seal_to_bytes(&p);
        let d = dev.clone();
        let (slots, best) = drive(&mut ex, async move {
            write_page_durable(&d, 0, &sealed).await;
            let slots = read_both_slots(&d, Some(&array_guid)).await.unwrap();
            let best = read_best(&d, Some(&array_guid)).await.unwrap();
            (slots, best)
        });
        assert!(
            slots[0].is_none(),
            "hostile header variant {variant} must yield None"
        );
        assert_eq!(best.expect("must fall back to Slot B").seqno, 1);
    }

    // Part B: Valid-XXH3-128 AND VALID `payload_hash` hostile ConfigPayload mutations!
    // Every variant recomputes `p.header.payload_hash = p.payload.hash().0`, hitting
    // deep structural validation inside `ConfigPage::decode_and_verify`.
    for variant in 0..11usize {
        let mut p = valid_page;
        match variant {
            0 => p.payload.reserved_tail[0] = 0x01,
            1 => p.payload.meta_header.reserved[17] = 0x42,
            2 => p.payload.meta_header.array_name_len = (MAX_ARRAY_NAME_LEN as u8) + 1,
            3 => {
                // Valid len, invalid UTF-8 bytes in array_name
                p.payload.meta_header.array_name_len = 4;
                p.payload.meta_header.array_name[0..4].copy_from_slice(&[0xFF, 0xFE, 0x80, 0x81]);
            }
            4 => {
                // Non-zero trailing byte past array_name_len
                let n = p.payload.meta_header.array_name_len as usize;
                p.payload.meta_header.array_name[n] = 0x20;
            }
            5 => p.payload.meta_header.config_placement = 99,
            6 => p.payload.meta_header.member_count = (MAX_MEMBERS as u16 + 1).into(),
            7 => p.payload.meta_header.lineage_len = (MAX_LINEAGE_ENTRIES as u8) + 1,
            8 => p.payload.members[0].flags = 0x8000_0000u32.into(),
            9 => p.payload.members[2].slot = 9, // invalid parity slot
            _ => p.payload.members[63].usable_bytes = 4096u64.into(), // non-zero unused slot entry
        }
        p.header.payload_hash = p.payload.hash().0;
        assert!(
            p.decode_and_verify(Some(&array_guid)).is_err(),
            "hostile valid-hash payload variant {variant} must fail decode_and_verify"
        );

        let sealed = SealedPage::seal_to_bytes(&p);
        let d = dev.clone();
        let (slots, best) = drive(&mut ex, async move {
            write_page_durable(&d, 0, &sealed).await;
            let slots = read_both_slots(&d, Some(&array_guid)).await.unwrap();
            let best = read_best(&d, Some(&array_guid)).await.unwrap();
            (slots, best)
        });
        assert!(
            slots[0].is_none(),
            "hostile payload variant {variant} must yield None"
        );
        assert_eq!(best.expect("must fall back to Slot B").seqno, 1);
    }

    // Part C: Valid-SealedPage + valid-hash docs at `seqno = u64::MAX` / `u64::MAX - 1`
    // and `epoch = u64::MAX` via `read_agree` + `roll_forward` + `update`!
    // Must NEVER overflow/panic or wrap `next_seqno`/`next_epoch` to 0.
    for &(hostile_seqno, hostile_epoch) in &[
        (u64::MAX, 1u64),
        (u64::MAX, u64::MAX),
        (u64::MAX - 1, u64::MAX),
        (10, u64::MAX),
    ] {
        let p = ConfigPage::try_from_meta(
            &valid_meta,
            hostile_seqno,
            hostile_epoch,
            CommitPhase::Committed,
            Hash128::ZERO,
        )
        .unwrap();
        let sealed = SealedPage::seal_to_bytes(&p);

        let d = dev.clone();
        let d_stale = SimDev::new(
            CONFIG_BYTES,
            substream(hostile_seqno ^ hostile_epoch, "stale"),
        );
        let m0 = valid_meta.members[0].meta_part_uuid.expect("m0 meta uuid");
        let m1 = valid_meta.members[1].meta_part_uuid.expect("m1 meta uuid");
        let res = drive(&mut ex, async move {
            write_page_durable(&d, 0, &sealed).await;
            match ConfigMirror::read_agree(
                vec![(d, ReplicaId::Disk(m0)), (d_stale, ReplicaId::Disk(m1))],
                Some(&array_guid),
            )
            .await
            {
                Ok(mut m) => {
                    let pre_seq = m.seqno();
                    let rf = m.roll_forward().await;
                    let mut upd = Ok(pre_seq);
                    for _ in 0..2 {
                        match m
                            .update(|mm| {
                                mm.array_name = PoolName::new("bump").expect("valid pool name")
                            })
                            .await
                        {
                            Ok(next_s) => {
                                assert!(
                                    next_s > pre_seq,
                                    "seqno wrapped backwards: {next_s} <= {pre_seq}"
                                );
                                upd = Ok(next_s);
                            }
                            Err(e) => {
                                upd = Err(e);
                                break;
                            }
                        }
                    }
                    rf.and_then(|_| upd.map(|_| ()))
                }
                Err(e) => Err(e),
            }
        });
        assert!(
            matches!(res, Err(ConfigStoreError::CounterOverflow)),
            "hostile (seqno={hostile_seqno}, epoch={hostile_epoch}) must cleanly fail with CounterOverflow, got {res:?}"
        );
    }

    // Part D: 300 randomized mutated/torn 8 KiB slot containers fed to `read_best`,
    // `inspect_config_device`, and `ConfigMirror::read_agree`.
    let dev2 = SimDev::new(CONFIG_BYTES, substream(2, "cfg-slot-fuzz-2"));
    let host_dev = SimDev::new(CONFIG_BYTES, substream(3, "cfg-slot-fuzz-host"));
    let valid_sealed = SealedPage::seal_to_bytes(&valid_page);
    for i in 0..300usize {
        let d1 = dev.clone();
        let d2 = dev2.clone();
        let hd = host_dev.clone();
        let m = valid_meta.clone();

        let p0 = if i % 3 == 0 {
            let mutated = mutate_bytes(&valid_sealed, &mut rng);
            let mut fixed = vec![0u8; PAGE_SIZE];
            let n = mutated.len().min(PAGE_SIZE);
            fixed[..n].copy_from_slice(&mutated[..n]);
            stamp_sealed_trailer(&mut fixed);
            fixed
        } else {
            let mut p = vec![0u8; PAGE_SIZE];
            rng.fill(p.as_mut_slice());
            p
        };
        let mut p1 = vec![0u8; PAGE_SIZE];
        rng.fill(p1.as_mut_slice());

        let m0 = m.members[0].meta_part_uuid.expect("m0 meta uuid");
        let m1 = m.members[1].meta_part_uuid.expect("m1 meta uuid");
        drive(&mut ex, async move {
            write_slot(&d1, 1, 1, 1, CommitPhase::Committed, Hash128::ZERO, &m)
                .await
                .unwrap();
            write_page_durable(&d1, 0, &p0).await;
            write_page_durable(&d2, 0, &p0).await;
            write_page_durable(&d2, PAGE, &p1).await;
            write_page_durable(&hd, 0, &p1).await;

            let _ = read_best(&d1, Some(&array_guid)).await;
            let _ = read_best(&d2, Some(&array_guid)).await;
            let _ = inspect_config_device(&d2).await;
            let _ = ConfigMirror::read_agree(
                vec![
                    (d1, ReplicaId::Disk(m0)),
                    (d2, ReplicaId::Disk(m1)),
                    (hd, ReplicaId::Host(0)),
                ],
                Some(&array_guid),
            )
            .await;
        });
    }
}

// ============================================================================
// 7. `ferraid_sim::parser_fuzz` byte-slice entrypoints & deterministic driver
// ============================================================================

#[test]
fn parser_fuzz_entrypoints_handle_empty_short_valid_and_seeded_inputs() {
    use ferraid_core::meta::Hash128;
    use ferraid_sim::parser_fuzz::{
        ParserFuzzSummary, fuzz_array_meta_bytes, fuzz_config_page_bytes, fuzz_config_slots_bytes,
        fuzz_intent_log_bytes, fuzz_parsers_one, fuzz_rebuild_state_bytes, fuzz_rpc_json_bytes,
        fuzz_sealed_page_bytes,
    };

    let meta = sample_meta();
    let meta_json = serde_json::to_vec(&meta).unwrap();
    let cfg_page =
        ConfigPage::encode_page(&meta, 1, 1, CommitPhase::Committed, Hash128::ZERO).unwrap();
    let rb_page = sample_rebuild_state().encode_page();
    let req_json = serde_json::to_vec(&WireRequest::new(RpcRequest::Ping)).unwrap();

    let oversized_zero = vec![0u8; 2 * PAGE_SIZE];
    let page_ff = vec![0xFFu8; PAGE_SIZE];

    let corpus: &[&[u8]] = &[
        b"",
        b"{}",
        &[0u8; 1],
        &[0xFFu8; 13],
        &[0u8; 41],
        &[0u8; 96],
        &meta_json,
        &req_json,
        &cfg_page,
        &rb_page,
        &page_ff,
        &oversized_zero,
    ];

    for input in corpus {
        fuzz_sealed_page_bytes(input);
        fuzz_config_page_bytes(input);
        fuzz_rebuild_state_bytes(input);
        fuzz_intent_log_bytes(input);
        fuzz_array_meta_bytes(input);
        fuzz_rpc_json_bytes(input);
        fuzz_config_slots_bytes(input);
    }

    let _seed = sim_test_seed("parser_fuzz_entrypoints_handle_empty_short_valid_and_seeded_inputs");
    let mut agg = ParserFuzzSummary::default();
    for i in 0..8u64 {
        let seed = _seed.derived(i);
        let s = fuzz_parsers_one(seed, 16).unwrap_or_else(|f| panic!("{f}"));
        agg += s;
    }
    assert!(agg.sealed_page_inputs > 0);
    assert!(agg.config_page_inputs > 0);
    assert!(agg.rebuild_state_inputs > 0);
    assert!(agg.intent_log_inputs > 0);
    assert!(agg.array_meta_inputs > 0);
    assert!(agg.rpc_json_inputs > 0);
    assert!(agg.config_slot_inputs > 0);
    assert_eq!(agg.total_inputs, 8 * 16 * 7);
}
