//! Structure-aware deterministic byte-mutation parser chaos fuzzer.
//!
//! Uses `ChaCha8Rng` only (reproducible across runs and platforms) to hammer
//! every on-disk and control-plane parser boundary with random bytes, bit-flipped
//! valid images, truncations, extreme integer payloads (`u64::MAX`/`usize::MAX`),
//! trailing garbage, wrong roles/UUIDs, invalid UTF-8, deeply nested/oversized
//! JSON, and **valid-checksum (XXH3-128) hostile payloads**:
//!
//! 1. `format::svp::{read_page, open_page, seal_page}`
//! 2. `meta_region::{probe_anchor, MetaGeometry}` (exercising private `decode_anchor`)
//! 3. `intent::IntentLog::open` (with valid-SVP hostile `region_count`/`region_size`)
//! 4. `meta::{ArrayMeta, Guid}` JSON deserialization + `validate()` + `resolve_member_spec()`
//! 5. `rpc::{RpcRequest, RpcResponse}` JSON deserialization
//! 6. `config_store::{read_slot, read_best, ConfigMirror::read_agree}` (torn windows,
//!    valid-SVP hostile headers, and valid-SVP + valid-XXH3-128 hostile JSON blobs)

use ferraid_core::array::{ArrayStats, DiskHealth};
use ferraid_core::blockdev::{AlignedBuf, BlockDev};
use ferraid_core::config_store::{
    ConfigMirror, ConfigStoreError, NoHost, read_best, read_slot, write_slot,
};
use ferraid_core::disk::DiskMetrics;
use ferraid_core::disk_ref::DiskRef;
use ferraid_core::format::svp::{
    HEADER_LEN, PAGE_SIZE, PAYLOAD_CAPACITY, PageRole, SVP_MAGIC, SVP_VERSION, SvpError,
    TRAILER_LEN, open_page, read_page, seal_page,
};
use ferraid_core::intent::{IntentError, IntentLog, IntentParams};
use ferraid_core::meta::{
    ARRAY_META_FORMAT_VERSION, ArrayMeta, Guid, MemberMeta, MemberRole, MemberState, MetadataMode,
    ParityScheme,
};
use ferraid_core::meta_region::{
    Anchor, META_FORMAT_VERSION, MetaGeometry, MetaParams, probe_anchor,
};
use ferraid_proto::rpc::{
    ArrayEvent, ArrayState, ConfirmFlags, JobAction, LatencyHist, MemberStatus, MetadataStatus,
    PlanAction, RpcErrorCode, RpcRequest, RpcResponse, StatusInfo, VdevStatus, WireRequest,
    WireResponse,
};
use ferraid_proto::status::ArrayStatus;
use ferraid_sim::testkit::drive;
use ferraid_sim::{SimDev, SimExecutor, substream};
use rand::Rng;
use rand_chacha::ChaCha8Rng;
use xxhash_rust::xxh3::{Xxh3, xxh3_128};

const PAGE: u64 = PAGE_SIZE as u64;

fn sample_guid(seed: u8) -> Guid {
    let mut b = [0u8; 32];
    for (i, byte) in b.iter_mut().enumerate() {
        *byte = seed.wrapping_add(i as u8);
    }
    Guid(b)
}

fn sample_geom() -> MetaGeometry {
    MetaGeometry::for_data(
        16 * PAGE,
        MetaParams {
            config_slot_bytes: 2 * PAGE,
        },
    )
    .unwrap()
}

fn sample_meta() -> ArrayMeta {
    ArrayMeta {
        format_version: ARRAY_META_FORMAT_VERSION,
        metadata_mode: MetadataMode::Gpt,
        parity_scheme: ParityScheme::Native,
        array_guid: sample_guid(0xAA),
        array_name: "tank".into(),
        granule_size: 4096,
        region_size: 16384,
        members: vec![
            MemberMeta {
                guid: sample_guid(0x10),
                name: "d0".into(),
                role: MemberRole::Data,
                state: MemberState::Ok,
                usable_bytes: 1 << 20,
                io_offset: 0,
                slot: None,
                parity_epoch: 0,
                tail_geom: Some(sample_geom()),
                identity: None,
            },
            MemberMeta {
                guid: sample_guid(0x20),
                name: "d1".into(),
                role: MemberRole::Data,
                state: MemberState::Ok,
                usable_bytes: 1 << 20,
                io_offset: 0,
                slot: None,
                parity_epoch: 0,
                tail_geom: Some(sample_geom()),
                identity: None,
            },
            MemberMeta {
                guid: sample_guid(0x30),
                name: "p0".into(),
                role: MemberRole::Parity,
                state: MemberState::Ok,
                usable_bytes: 1 << 20,
                io_offset: 0,
                slot: None,
                parity_epoch: 0,
                tail_geom: Some(sample_geom()),
                identity: None,
            },
        ],
        replacements: vec![],
        lineage: vec![],
    }
}

/// Stamp a valid XXH3-128 SVP trailer onto an arbitrary 4096-byte page buffer.
fn stamp_svp_trailer(page: &mut [u8]) {
    assert_eq!(page.len(), PAGE_SIZE);
    let mut h = Xxh3::new();
    h.update(&page[..PAGE_SIZE - TRAILER_LEN]);
    h.update(&[0u8; TRAILER_LEN]);
    page[PAGE_SIZE - TRAILER_LEN..].copy_from_slice(&h.digest128().to_le_bytes());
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
// 1. SVP page parser fuzzer (`read_page`, `open_page`, `seal_page`)
// ============================================================================

#[test]
fn fuzz_svp_page_parser() {
    let mut rng = substream(0x5F90_0001, "parser_chaos.svp");
    let uuid = sample_guid(0xAA).uuid16();
    let other_uuid = sample_guid(0xBB).uuid16();
    let roles = [
        PageRole::IntentLog,
        PageRole::IntentBitmap,
        PageRole::MetaAnchor,
        PageRole::ConfigHeader,
    ];

    // Valid baseline page for mutation.
    let mut valid_page = vec![0u8; PAGE_SIZE];
    seal_page(
        PageRole::ConfigHeader,
        &uuid,
        7,
        b"hello-ferraid",
        &mut valid_page,
    )
    .unwrap();

    // 2,500 random / length-mutated / bit-flipped buffers.
    for i in 0..2_500usize {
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
            // Bit-flipped valid page (guaranteed BadHash when still PAGE_SIZE)
            1 => {
                let mut p = valid_page.clone();
                let flips = rng.random_range(1..=8usize);
                for _ in 0..flips {
                    let pos = rng.random_range(0..PAGE_SIZE);
                    let bit = rng.random_range(0..8u32);
                    p[pos] ^= 1u8 << bit;
                }
                if p != valid_page {
                    assert_eq!(read_page(&p), Err(SvpError::BadHash));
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
                let mut p = valid_page.clone();
                p.resize(len, rng.random());
                assert_eq!(read_page(&p), Err(SvpError::BadLength));
                p
            }
            // Torn half-page (first half valid, second half zeros/random)
            3 => {
                let mut p = valid_page.clone();
                let split = rng.random_range(1..PAGE_SIZE);
                if rng.random_bool(0.5) {
                    p[split..].fill(0);
                } else {
                    rng.fill(&mut p[split..]);
                }
                p
            }
            // Mutated valid page via generic mutator
            _ => mutate_bytes(&valid_page, &mut rng),
        };

        let _ = read_page(&buf);
        for &role in &roles {
            let _ = open_page(role, &uuid, &buf);
            let _ = open_page(role, &other_uuid, &buf);
        }
    }

    // 500 VALID-CHECKSUM hostile SVP pages (explicitly forging XXH3-128 trailer!).
    for i in 0..500usize {
        let mut page = vec![0u8; PAGE_SIZE];
        rng.fill(page.as_mut_slice());
        // Start with valid magic & version for most cases so we reach deep checks.
        let valid_magic = i % 5 != 0;
        let valid_ver = i % 5 != 1;
        if valid_magic {
            page[0..8].copy_from_slice(&SVP_MAGIC.to_le_bytes());
        } else {
            let bad_magic: u64 = rng.random();
            if bad_magic != SVP_MAGIC {
                page[0..8].copy_from_slice(&bad_magic.to_le_bytes());
            } else {
                page[0..8].copy_from_slice(&0u64.to_le_bytes());
            }
        }
        if valid_ver {
            page[8..10].copy_from_slice(&SVP_VERSION.to_le_bytes());
        } else {
            let bad_ver: u16 = match i % 3 {
                0 => 0,
                1 => 2,
                _ => u16::MAX,
            };
            page[8..10].copy_from_slice(&bad_ver.to_le_bytes());
        }

        // Exercise extreme payload_len (> PAYLOAD_CAPACITY, u16::MAX), extreme epoch,
        // unknown roles, and non-zero reserved bytes.
        let hostile_plen: u16 = match i % 6 {
            0 => 0,
            1 => PAYLOAD_CAPACITY as u16,
            2 => (PAYLOAD_CAPACITY + 1) as u16,
            3 => PAGE_SIZE as u16,
            4 => u16::MAX,
            _ => rng.random(),
        };
        page[36..38].copy_from_slice(&hostile_plen.to_le_bytes());
        let hostile_epoch: u64 = match i % 4 {
            0 => 0,
            1 => u64::MAX,
            2 => u64::MAX - 1,
            _ => rng.random(),
        };
        page[28..36].copy_from_slice(&hostile_epoch.to_le_bytes());
        page[10] = match i % 7 {
            0 => 0,
            1 => 5,
            2 => 255,
            _ => roles[i % roles.len()].as_u8(),
        };
        if i % 2 == 0 {
            page[12..28].copy_from_slice(&uuid);
        }
        stamp_svp_trailer(&mut page);

        let res = read_page(&page);
        if !valid_magic {
            assert_eq!(res, Err(SvpError::BadMagic));
        } else if !valid_ver {
            assert_eq!(res, Err(SvpError::BadVersion));
        } else {
            let (hdr, payload) = res.expect("valid trailer + magic + version must read_page");
            assert!(payload.len() <= PAYLOAD_CAPACITY);
            assert_eq!(hdr.epoch, hostile_epoch);
            assert_eq!(hdr.payload_len, hostile_plen);
            // If role is invalid (not in 1..=4), open_page must fail with BadRole.
            if PageRole::from_u8(hdr.role).is_none() {
                for &role in &roles {
                    assert_eq!(open_page(role, &uuid, &page), Err(SvpError::BadRole));
                }
            }
        }
    }

    // `seal_page` boundary error checks.
    let mut short_out = vec![0u8; PAGE_SIZE - 1];
    assert_eq!(
        seal_page(PageRole::MetaAnchor, &uuid, 1, b"", &mut short_out),
        Err(SvpError::BadLength)
    );
    let mut ok_out = vec![0u8; PAGE_SIZE];
    let too_big = vec![0xAAu8; PAYLOAD_CAPACITY + 1];
    assert_eq!(
        seal_page(PageRole::MetaAnchor, &uuid, 1, &too_big, &mut ok_out),
        Err(SvpError::PayloadTooLarge)
    );
    assert_eq!(HEADER_LEN + PAYLOAD_CAPACITY + TRAILER_LEN, PAGE_SIZE);
}

// ============================================================================
// 2. Anchor probe & decode fuzzer (`probe_anchor` / private `decode_anchor`)
// ============================================================================

#[test]
fn fuzz_anchor_probe_and_decode() {
    let mut rng = substream(0xA4C0_0002, "parser_chaos.anchor");
    let mut ex = SimExecutor::from_seed(0xA4C0_0002);
    let array_guid = sample_guid(0xAA);
    let disk_guid = sample_guid(0x11);

    // Sub-page & odd-sized devices must never panic or error.
    for &dev_len in &[0u64, 512, 1024, 3584, 4096, 4096 + 512, 3 * 4096 + 1536] {
        let dev = SimDev::new(dev_len, substream(dev_len, "tiny-anchor"));
        let d = dev.clone();
        let res = drive(&mut ex, async move { probe_anchor(&d).await });
        assert_eq!(res, Ok(None), "blank device len {dev_len} -> Ok(None)");
    }

    // Valid anchor baseline page.
    let dev = SimDev::new(4 * PAGE, substream(1, "anchor-fuzz-dev"));
    let g = MetaGeometry::for_data(
        4 * PAGE,
        MetaParams {
            config_slot_bytes: PAGE,
        },
    )
    .unwrap();
    let valid_anchor = Anchor::new(array_guid, disk_guid, MemberRole::Data, 4 * PAGE, PAGE);
    {
        let d = dev.clone();
        drive(&mut ex, async move {
            g.write_anchor(&d, array_guid, disk_guid, MemberRole::Data)
                .await
        })
        .unwrap();
    }
    let valid_page = dev.durable_snapshot()[(3 * PAGE) as usize..(4 * PAGE) as usize].to_vec();
    {
        let d = dev.clone();
        assert_eq!(
            drive(&mut ex, async move { probe_anchor(&d).await }),
            Ok(Some(valid_anchor))
        );
    }

    // 400 random / bit-flipped / torn raw pages written to the anchor slot.
    for i in 0..400usize {
        let mut page = if i % 2 == 0 {
            let mut p = vec![0u8; PAGE_SIZE];
            rng.fill(p.as_mut_slice());
            p
        } else {
            let mut p = valid_page.clone();
            let pos = rng.random_range(0..PAGE_SIZE);
            p[pos] ^= 1u8 << rng.random_range(0..8u32);
            p
        };
        if i % 10 == 0 {
            // Torn half-page
            let cut = rng.random_range(1..PAGE_SIZE);
            page[cut..].fill(0);
        }
        let d = dev.clone();
        let res = drive(&mut ex, async move {
            write_page_durable(&d, 3 * PAGE, &page).await;
            probe_anchor(&d).await
        });
        assert_eq!(
            res,
            Ok(None),
            "corrupt anchor iter {i} must return Ok(None)"
        );
    }

    // 500 VALID-SVP-sealed hostile anchor payloads directly exercising `decode_anchor`.
    let extreme_meta_lens = [
        0u64,
        1,
        4095,
        4096,
        3 * PAGE,
        1u64 << 62,
        1u64 << 63,
        u64::MAX - 4095,
        u64::MAX,
    ];
    for i in 0..500usize {
        let mut payload = vec![0u8; 96];
        payload[0..32].copy_from_slice(&array_guid.0);
        payload[32..64].copy_from_slice(&disk_guid.0);
        let meta_len = extreme_meta_lens[(i / 9) % extreme_meta_lens.len()];
        payload[64..72].copy_from_slice(&meta_len.to_le_bytes());
        payload[72] = (i % 2) as u8;
        payload[73] = 0;
        payload[76..80].copy_from_slice(&META_FORMAT_VERSION.to_le_bytes());
        payload[80..88].copy_from_slice(&PAGE.to_le_bytes());

        let mut svp_uuid = array_guid.uuid16();
        let mut role = PageRole::MetaAnchor;
        let mut expect_none = false;

        match i % 10 {
            // Truncated payload (< 96 bytes)
            0 => {
                let len = rng.random_range(0..96usize);
                payload.truncate(len);
                expect_none = true;
            }
            // Mismatched SVP uuid vs payload array_guid[0..16]
            1 => {
                svp_uuid[rng.random_range(0..16)] ^= 0xFF;
                expect_none = true;
            }
            // Invalid role byte (2..=255)
            2 => {
                payload[72] = rng.random_range(2..=255u8);
                expect_none = true;
            }
            // Invalid format version
            3 => {
                let bad_ver: u32 = match i % 3 {
                    0 => 0,
                    1 => META_FORMAT_VERSION + 1,
                    _ => u32::MAX,
                };
                payload[76..80].copy_from_slice(&bad_ver.to_le_bytes());
                expect_none = true;
            }
            // Wrong SVP PageRole with valid anchor payload
            4 => {
                role = PageRole::ConfigHeader;
                expect_none = true;
            }
            // Trailing garbage beyond 96 bytes (up to PAYLOAD_CAPACITY)
            5 => {
                let extra = rng.random_range(1..=512usize);
                for _ in 0..extra {
                    payload.push(rng.random());
                }
                expect_none = true;
            }
            // Non-zero reserved byte [73] must be rejected
            6 => {
                payload[73] = rng.random_range(1..=255u8);
                expect_none = true;
            }
            // Non-zero reserved bytes [74..76) and [88..96)
            7 => {
                rng.fill(&mut payload[74..76]);
                rng.fill(&mut payload[88..96]);
            }
            // Random payload of arbitrary length <= PAYLOAD_CAPACITY
            8 => {
                let len = rng.random_range(0..=256usize);
                payload.resize(len, 0);
                rng.fill(payload.as_mut_slice());
            }
            // Valid anchor carrying extreme `meta_len`
            _ => {}
        }

        let mut page = vec![0u8; PAGE_SIZE];
        seal_page(role, &svp_uuid, (i as u64) + 1, &payload, &mut page).unwrap();

        let d = dev.clone();
        let res = drive(&mut ex, async move {
            write_page_durable(&d, 3 * PAGE, &page).await;
            probe_anchor(&d).await
        });
        let anchor_opt = res.expect("probe_anchor must not IO-error");
        if expect_none {
            assert_eq!(anchor_opt, None, "hostile anchor iter {i} must be rejected");
        }
        if let Some(a) = anchor_opt {
            // Reconstructing geometry from untrusted anchor `meta_len` must NEVER panic
            // or integer-overflow (even for `meta_len = u64::MAX - 4095`!).
            let _ = MetaGeometry::from_parts(4 * PAGE, a.meta_len, a.config_slot_bytes);
        }
    }
}

// ============================================================================
// 3. IntentLog::open fuzzer with VALID-SVP hostile headers & corrupt bitmaps
// ============================================================================

#[test]
fn fuzz_intent_log_open_hostile_valid_svp_headers() {
    let mut rng = substream(0x147E_0003, "parser_chaos.intent");
    let mut ex = SimExecutor::from_seed(0x147E_0003);
    let uuid = sample_guid(0xCC).uuid16();

    // 8-page simulated intent window (header A/B + up to 3 bitmap pairs = 96_384 regions max).
    let win_len = 8 * PAGE;
    let dev = SimDev::new(win_len, substream(1, "intent-fuzz-dev"));

    let encode_raw_hdr = |u: &[u8; 16], rc: u64, rs: u64, clean: u8| -> Vec<u8> {
        let mut b = vec![0u8; 41];
        b[0..16].copy_from_slice(u);
        b[16..24].copy_from_slice(&rc.to_le_bytes());
        b[24..32].copy_from_slice(&rs.to_le_bytes());
        b[32] = clean;
        b[33..41].copy_from_slice(&0u64.to_le_bytes());
        b
    };

    // Part A: Explicit matrix of extreme (region_count, region_size) sealed with
    // VALID XXH3-128 SVP checksums — must return clean Err, NEVER panic/overflow/OOM!
    let hostile_pairs: &[(u64, u64)] = &[
        (0, 0),
        (0, 4096),
        (0, u64::MAX),
        (1, 0),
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
        // Exceeds our 8-page window (max 3 pairs = 3 * 32_128 = 96_384 regions):
        (96_385, 4096),
        (1_000_000, 4096),
        (32_128 * 1000, 65536),
    ];

    for (idx, &(rc, rs)) in hostile_pairs.iter().enumerate() {
        let payload = encode_raw_hdr(&uuid, rc, rs, (idx % 3) as u8);
        let mut page = vec![0u8; PAGE_SIZE];
        seal_page(
            PageRole::IntentLog,
            &uuid,
            (idx as u64) + 10,
            &payload,
            &mut page,
        )
        .unwrap();

        let d = dev.clone();
        let blank = vec![0u8; PAGE_SIZE];
        let res = drive(&mut ex, async move {
            write_page_durable(&d, 0, &page).await;
            write_page_durable(&d, PAGE, &blank).await;
            IntentLog::open(d).await
        });
        match res {
            Err(IntentError::CorruptHeader | IntentError::DeviceTooSmall) => {}
            Ok(_) => panic!("hostile intent header ({rc}, {rs}) MUST fail open"),
            Err(other) => panic!("hostile intent header ({rc}, {rs}): unexpected err {other:?}"),
        }
    }

    // Part B: Valid-SVP malformed header payloads (truncated, UUID mismatch, wrong role).
    for i in 0..200usize {
        let mut payload = encode_raw_hdr(&uuid, 64, 4096, rng.random());
        let mut svp_uuid = uuid;
        let mut role = PageRole::IntentLog;
        match i % 4 {
            0 => {
                // Truncated (< 33 bytes)
                let len = rng.random_range(0..33usize);
                payload.truncate(len);
            }
            1 => {
                // Mismatched UUID in payload vs SVP header
                svp_uuid[rng.random_range(0..16)] ^= 0x55;
            }
            2 => {
                // Wrong SVP role
                role = PageRole::IntentBitmap;
            }
            _ => {
                // Pure random short payload (< 33 bytes)
                let len = rng.random_range(0..33usize);
                payload.resize(len, 0);
                rng.fill(payload.as_mut_slice());
            }
        }
        let mut page = vec![0u8; PAGE_SIZE];
        seal_page(role, &svp_uuid, 100 + i as u64, &payload, &mut page).unwrap();
        let blank = vec![0u8; PAGE_SIZE];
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
    // random/short/wrong-role/corrupt bitmap pages across both A/B slots).
    for i in 0..300usize {
        let rc: u64 = rng.random_range(1..=64_256); // spans 1..=2 bitmap pairs (fits in 6 pages)
        let rs: u64 = 4096;
        let d = dev.clone();
        let params = IntentParams::new(uuid, rs, rc);
        let log = drive(&mut ex, async move { IntentLog::create(d, params).await }).unwrap();
        drop(log);

        // Mutate 1..=4 pages in the 8-page window with random bytes, torn pages,
        // short-payload valid SVP bitmap pages, or wrong-UUID/wrong-role SVP pages.
        let muts = rng.random_range(1..=4usize);
        for m in 0..muts {
            let pno = rng.random_range(0..8u64);
            let mut page = vec![0u8; PAGE_SIZE];
            match rng.random_range(0..5u8) {
                0 => rng.fill(page.as_mut_slice()),
                1 => {
                    // Valid SVP bitmap with truncated payload (< pair byte len)
                    let plen = rng.random_range(0..64usize);
                    let mut pl = vec![0u8; plen];
                    rng.fill(pl.as_mut_slice());
                    seal_page(
                        PageRole::IntentBitmap,
                        &uuid,
                        1000 + m as u64,
                        &pl,
                        &mut page,
                    )
                    .unwrap();
                }
                2 => {
                    // Valid SVP bitmap with wrong UUID
                    let mut wrong = uuid;
                    wrong[0] ^= 0xFF;
                    seal_page(
                        PageRole::IntentBitmap,
                        &wrong,
                        1000 + m as u64,
                        &[0xFF; 8],
                        &mut page,
                    )
                    .unwrap();
                }
                3 => {
                    // Valid SVP header with hostile extreme region_count
                    let bad = encode_raw_hdr(&uuid, u64::MAX, 4096, 1);
                    seal_page(PageRole::IntentLog, &uuid, 1000 + m as u64, &bad, &mut page)
                        .unwrap();
                }
                _ => {
                    // Blank zeros
                }
            }
            let d2 = dev.clone();
            drive(&mut ex, async move {
                write_page_durable(&d2, pno * PAGE, &page).await;
            });
        }

        // Open must either succeed with valid stats/regions or return a clean IntentError.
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
// 4. ArrayMeta JSON + validate() + MetaGeometry::check() + Guid::parse fuzzer
// ============================================================================

#[test]
fn fuzz_array_meta_json_and_validate() {
    let mut rng = substream(0x4E7A_0004, "parser_chaos.meta");
    let valid_meta = sample_meta();
    let valid_json = serde_json::to_vec(&valid_meta).unwrap();
    assert_eq!(
        serde_json::from_slice::<ArrayMeta>(&valid_json).unwrap(),
        valid_meta
    );
    assert_eq!(valid_meta.validate(), Ok(()));

    // Part A: Explicit hostile JSON templates targeting integer overflows,
    // invalid geometry, deeply nested JSON, oversized payloads, invalid UTF-8.
    let g_arr = sample_guid(0xAA).to_hex();
    let g_d0 = sample_guid(0x10).to_hex();
    let g_p0 = sample_guid(0x30).to_hex();

    let hostile_geoms = [
        r#"{"len":0,"config_slot_bytes":0}"#,
        r#"{"len":4096,"config_slot_bytes":4096}"#,
        r#"{"len":12288,"config_slot_bytes":100}"#,
        r#"{"len":12288,"config_slot_bytes":9223372036854775808}"#, // 1<<63!
        r#"{"len":18446744073709551615,"config_slot_bytes":4096}"#, // u64::MAX!
        r#"{"len":18446744073709547520,"config_slot_bytes":18446744073709547520}"#,
        r#"{"len":8192,"config_slot_bytes":4096}"#,
        r#"{"len":12289,"config_slot_bytes":4096}"#,
        r#"{"len":16384,"config_slot_bytes":8192}"#,
    ];

    for (idx, geom_json) in hostile_geoms.iter().enumerate() {
        let doc = format!(
            r#"{{"array_guid":"{g_arr}","array_name":"hostile-{idx}","granule_size":4096,"region_size":16384,"members":[
                {{"guid":"{g_d0}","name":"d0","role":"data","state":"ok","usable_bytes":1048576,"tail_geom":{geom_json}}},
                {{"guid":"{g_p0}","name":"p0","role":"parity","state":"ok","usable_bytes":1048576,"tail_geom":{geom_json}}}
            ]}}"#
        );
        if let Ok(meta) = serde_json::from_str::<ArrayMeta>(&doc) {
            let v = meta.validate();
            assert!(
                v.is_err(),
                "hostile geom #{idx} ({geom_json}) MUST fail validate(), got Ok!"
            );
        }
    }

    // Extreme granule_size / region_size / huge / deeply nested JSON.
    let mut hostile_docs: Vec<Vec<u8>> = vec![
        b"".to_vec(),
        b"{}".to_vec(),
        b"null".to_vec(),
        b"[]".to_vec(),
        b"\xff\xfe\xfd\x00".to_vec(),
        format!("{}{}", "[".repeat(500), "]".repeat(500)).into_bytes(),
        format!("{}{}", "{\"a\":".repeat(500), "0}".repeat(500)).into_bytes(),
        format!(
            r#"{{"array_guid":"{g_arr}","array_name":"{}","members":[]}}"#,
            "A".repeat(128 * 1024)
        )
        .into_bytes(),
    ];
    for &gs in &[0u64, 1, 511, 512, 4095, 4096, 1 << 63, u64::MAX] {
        for &rs in &[0u64, 1, 4096, 1 << 63, u64::MAX] {
            let g = r#"{"len":20480,"config_slot_bytes":8192}"#;
            hostile_docs.push(
                format!(
                    r#"{{"array_guid":"{g_arr}","array_name":"sz","granule_size":{gs},"region_size":{rs},"members":[
                        {{"guid":"{g_d0}","name":"d0","role":"data","state":"ok","usable_bytes":1048576,"tail_geom":{g}}},
                        {{"guid":"{g_p0}","name":"p0","role":"parity","state":"ok","usable_bytes":1048576,"tail_geom":{g}}}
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
            for m in &meta.members {
                if let Some(g) = m.tail_geom {
                    assert!(g.check_for_mode(meta.metadata_mode).is_ok());
                }
                let _ = m.effective_usable();
            }
        }
    }

    // Part B: 2,500 random & mutated JSON buffers.
    for i in 0..2_500usize {
        let bytes = match i % 4 {
            0 => mutate_bytes(&valid_json, &mut rng),
            1 => {
                // Random byte soup (invalid UTF-8 heavy)
                let len = rng.random_range(0..=512usize);
                let mut v = vec![0u8; len];
                rng.fill(v.as_mut_slice());
                v
            }
            2 => {
                // Valid JSON prefix + trailing garbage
                let mut v = valid_json.clone();
                let extra = rng.random_range(1..=32usize);
                for _ in 0..extra {
                    v.push(rng.random());
                }
                v
            }
            _ => {
                // Truncated valid JSON
                let cut = rng.random_range(0..valid_json.len());
                valid_json[..cut].to_vec()
            }
        };
        if let Ok(meta) = serde_json::from_slice::<ArrayMeta>(&bytes)
            && meta.validate().is_ok()
        {
            assert!(meta.to_layout().is_ok());
            for m in &meta.members {
                if let Some(g) = m.tail_geom {
                    assert!(g.check_for_mode(meta.metadata_mode).is_ok());
                }
                let _ = m.effective_usable();
            }
        }
    }

    // Part C: Fuzz `Guid::parse` and `ArrayMeta::resolve_member_spec`.
    for i in 0..1_000usize {
        let len = match i % 5 {
            0 => 0,
            1 => 63,
            2 => 64,
            3 => 65,
            _ => rng.random_range(1..=128usize),
        };
        let s: String = (0..len)
            .map(|_| {
                let c: u8 = rng.random_range(0..80);
                match c {
                    0..=9 => (b'0' + c) as char,
                    10..=15 => (b'a' + (c - 10)) as char,
                    16..=21 => (b'A' + (c - 16)) as char,
                    22..=25 => 'é',
                    26..=29 => '🦀',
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
    let mut rng = substream(0x89C0_0005, "parser_chaos.rpc");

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
        uptime_secs: 42,
        uptime_ms: 0,
        status: ArrayStatus {
            array_name: "tank".into(),
            array_guid: sample_guid(0xAA),
            config_seqno: 1,
            state: ArrayState::Healthy,
            stats: ArrayStats::default(),
            dirty_regions: 0,
            members: vec![MemberStatus {
                name: "d0".into(),
                guid: sample_guid(0x10),
                role: MemberRole::Data,
                state: MemberState::Ok,
                dref: DiskRef::Data(0),
                dev_path: "/dev/loop0".into(),
                health: DiskHealth::Healthy,
                size_bytes: 65536,
                metrics: DiskMetrics::default(),
                slot: None,
                io_offset: 0,
                failure_reason: None,
            }],
            ops: vec![],
            recent_jobs: vec![],
            granule_size: 4096,
            region_size: 16384,
            parity_cover: 65536,
            metadata_mode: Default::default(),
            metadata: MetadataStatus::default(),
            parity_scheme: Default::default(),
            read_only: false,
            intent_degraded: false,
            intent_degraded_members: Vec::new(),
            warnings: Vec::new(),
        },
        disk_os: Vec::new(),
        vdevs: vec![VdevStatus {
            name: "d0".into(),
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

    // Sanity roundtrip on every valid variant.
    for b in &req_samples {
        assert!(serde_json::from_slice::<WireRequest>(b).is_ok());
    }
    for b in &resp_samples {
        assert!(serde_json::from_slice::<WireResponse>(b).is_ok());
    }

    // Explicit hostile payloads: deep nesting, oversized strings, extreme numbers,
    // unknown variants, invalid UTF-8, trailing garbage.
    let mut hostile: Vec<Vec<u8>> = vec![
        b"".to_vec(),
        b"null".to_vec(),
        b"{}".to_vec(),
        b"[]".to_vec(),
        b"\"UnknownVariant\"".to_vec(),
        b"{\"Fail\":{}}".to_vec(),
        b"{\"Replace\":{\"disk\":123,\"path\":null}}".to_vec(),
        b"{\"Status\":{\"version\":\"\",\"uptime_secs\":18446744073709551615}}".to_vec(),
        b"{\"Status\":{\"version\":\"\",\"uptime_secs\":-1}}".to_vec(),
        b"\"Ping\" trailing".to_vec(),
        b"\x80\x81\xfe\xff".to_vec(),
        format!("{}{}", "[".repeat(500), "]".repeat(500)).into_bytes(),
        format!("{}{}", "{\"x\":".repeat(500), "1}".repeat(500)).into_bytes(),
        format!(r#"{{"Error":{{"message":"{}"}}}}"#, "X".repeat(128 * 1024)).into_bytes(),
    ];

    // 3,000 mutated & random byte payloads.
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
                // Cross-feed response JSON into request parser and vice versa, plus garbage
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
// 6. config_store slot & header chaos (torn windows + valid-SVP/XXH3 hostile blobs)
// ============================================================================

#[test]
fn fuzz_config_store_slots_and_hostile_valid_checksum_blobs() {
    let mut rng = substream(0xC06F_0006, "parser_chaos.config_store");
    let mut ex = SimExecutor::from_seed(0xC06F_0006);

    let g = sample_geom();
    let valid_meta = sample_meta();
    let array_guid = valid_meta.array_guid;
    let dev = SimDev::new(16 * PAGE, substream(1, "cfg-slot-fuzz"));
    let slot_cap = (2 * PAGE) - PAGE; // 1 blob page = 4096 bytes

    let make_cfg_hdr_payload = |guid: &Guid, seqno: u64, blob_len: u64, hash: u128| -> Vec<u8> {
        let mut b = vec![0u8; 96];
        b[0..32].copy_from_slice(&guid.0);
        b[32..40].copy_from_slice(&seqno.to_le_bytes());
        b[40..48].copy_from_slice(&blob_len.to_le_bytes());
        b[48..64].copy_from_slice(&hash.to_le_bytes());
        b[80] = 1; // CommitPhase::Committed
        b
    };

    // Write valid seqno 1 into slot 1 so we can also test fallback from hostile slot 0.
    {
        let d = dev.clone();
        let m = valid_meta.clone();
        drive(&mut ex, async move {
            let win1 = g.config_slot(&d, 1).unwrap();
            write_slot(&win1, 1, 1, &m).await
        })
        .unwrap();
    }

    // Part A: Valid-SVP hostile ConfigHeader pages in slot 0 (extreme blob_len,
    // extreme seqno/epoch, short header payload, UUID mismatch, wrong role).
    let extreme_blob_lens = [0u64, 1, slot_cap, slot_cap + 1, usize::MAX as u64, u64::MAX];
    for (idx, &blen) in extreme_blob_lens.iter().enumerate() {
        let payload = make_cfg_hdr_payload(&array_guid, 2 + idx as u64, blen, 0);
        let mut page = vec![0u8; PAGE_SIZE];
        seal_page(
            PageRole::ConfigHeader,
            &array_guid.uuid16(),
            10 + idx as u64,
            &payload,
            &mut page,
        )
        .unwrap();

        let d = dev.clone();
        let (slot0_res, best_res) = drive(&mut ex, async move {
            let win0 = g.config_slot(&d, 0).unwrap();
            let mut buf = AlignedBuf::new(PAGE_SIZE);
            buf.as_mut_slice().copy_from_slice(&page);
            win0.write_at(0, &buf).await.unwrap();
            win0.flush().await.unwrap();
            let s0 = read_slot(&win0, Some(&array_guid)).await.unwrap();
            let best = read_best(&d, &g, Some(&array_guid)).await.unwrap();
            (s0, best)
        });
        assert_eq!(slot0_res, None, "hostile blob_len {blen} must yield None");
        let best = best_res.expect("must fall back to valid slot 1");
        assert_eq!(best.seqno, 1);
    }

    // Part B: Valid-SVP + VALID-XXH3-128 hostile JSON blobs in slot 0!
    // These pass BOTH SVP verification AND blob hash verification, directly hitting
    // `serde_json::from_slice::<ArrayMeta>` and `meta.validate()` inside `read_slot`.
    let valid_blob = serde_json::to_vec(&valid_meta).unwrap();
    let mut wrong_guid_meta = valid_meta.clone();
    wrong_guid_meta.array_guid = sample_guid(0x99);
    let mut invalid_meta = valid_meta.clone();
    invalid_meta.members.clear(); // fails validate() (NoDataMembers)

    let hostile_blobs: Vec<Vec<u8>> = vec![
        b"\xff\xfe\xfd\x00".to_vec(),
        b"{not json".to_vec(),
        b"{}".to_vec(),
        b"null".to_vec(),
        serde_json::to_vec(&wrong_guid_meta).unwrap(),
        serde_json::to_vec(&invalid_meta).unwrap(),
        // Hostile JSON with extreme MetaGeometry values inside a valid-hash config blob!
        format!(
            r#"{{"array_guid":"{}","array_name":"bad-geom","granule_size":4096,"region_size":16384,"members":[
                {{"guid":"{}","name":"d0","role":"data","state":"ok","usable_bytes":1048576,"tail_geom":{{"len":18446744073709551615,"config_slot_bytes":4096}}}},
                {{"guid":"{}","name":"p0","role":"parity","state":"ok","usable_bytes":1048576,"tail_geom":{{"len":20480,"config_slot_bytes":8192}}}}
            ]}}"#,
            array_guid.to_hex(),
            sample_guid(0x10).to_hex(),
            sample_guid(0x30).to_hex(),
        )
        .into_bytes(),
    ];

    for (idx, blob) in hostile_blobs.iter().enumerate() {
        assert!(!blob.is_empty() && (blob.len() as u64) <= slot_cap);
        let payload = make_cfg_hdr_payload(
            &array_guid,
            50 + idx as u64,
            blob.len() as u64,
            xxh3_128(blob),
        );
        let mut hdr_page = vec![0u8; PAGE_SIZE];
        seal_page(
            PageRole::ConfigHeader,
            &array_guid.uuid16(),
            50 + idx as u64,
            &payload,
            &mut hdr_page,
        )
        .unwrap();
        let mut blob_page = vec![0u8; PAGE_SIZE];
        blob_page[..blob.len()].copy_from_slice(blob);

        let d = dev.clone();
        let (s0, best) = drive(&mut ex, async move {
            let win0 = g.config_slot(&d, 0).unwrap();
            let mut b = AlignedBuf::new(PAGE_SIZE);
            b.as_mut_slice().copy_from_slice(&blob_page);
            win0.write_at(PAGE, &b).await.unwrap();
            b.as_mut_slice().copy_from_slice(&hdr_page);
            win0.write_at(0, &b).await.unwrap();
            win0.flush().await.unwrap();
            let s0 = read_slot(&win0, Some(&array_guid)).await.unwrap();
            let best = read_best(&d, &g, Some(&array_guid)).await.unwrap();
            (s0, best)
        });
        assert_eq!(
            s0, None,
            "valid-hash hostile blob #{idx} must return Ok(None)"
        );
        assert_eq!(best.unwrap().seqno, 1, "must fall back to valid slot 1");
    }

    // Part C: Valid-SVP + valid-hash docs at `seqno = u64::MAX` / `u64::MAX - 1`
    // and `epoch = u64::MAX` via `read_agree` + `roll_forward` + `update`!
    // Must NEVER overflow/panic or wrap `next_seqno`/`next_epoch` to 0.
    for &(hostile_seqno, hostile_epoch) in &[
        (u64::MAX, 1u64),
        (u64::MAX, u64::MAX),
        (u64::MAX - 1, u64::MAX),
        (10, u64::MAX),
    ] {
        let payload = make_cfg_hdr_payload(
            &array_guid,
            hostile_seqno,
            valid_blob.len() as u64,
            xxh3_128(&valid_blob),
        );
        let mut hdr_page = vec![0u8; PAGE_SIZE];
        seal_page(
            PageRole::ConfigHeader,
            &array_guid.uuid16(),
            hostile_epoch,
            &payload,
            &mut hdr_page,
        )
        .unwrap();
        let mut blob_page = vec![0u8; PAGE_SIZE];
        blob_page[..valid_blob.len()].copy_from_slice(&valid_blob);

        let d = dev.clone();
        let d_stale = SimDev::new(16 * PAGE, substream(hostile_seqno ^ hostile_epoch, "stale"));
        let res = drive(&mut ex, async move {
            let win0 = g.config_slot(&d, 0).unwrap();
            let mut b = AlignedBuf::new(PAGE_SIZE);
            b.as_mut_slice().copy_from_slice(&blob_page);
            win0.write_at(PAGE, &b).await.unwrap();
            b.as_mut_slice().copy_from_slice(&hdr_page);
            win0.write_at(0, &b).await.unwrap();
            win0.flush().await.unwrap();
            match ConfigMirror::read_agree(
                vec![(d, g), (d_stale, g)],
                Vec::<NoHost>::new(),
                Some(&array_guid),
            )
            .await
            {
                Ok(m) => {
                    let pre_seq = m.seqno();
                    let rf = m.roll_forward().await;
                    let mut upd = Ok(pre_seq);
                    for _ in 0..2 {
                        match m.update(|mm| mm.array_name = "bump".into()).await {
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

    // Part D: 300 randomized mutated/torn slot windows fed to `read_best` + `read_agree`.
    let dev2 = SimDev::new(16 * PAGE, substream(2, "cfg-slot-fuzz-2"));
    for i in 0..300usize {
        // Re-seed valid slot 1 on dev, randomly scribble on slot 0 and/or dev2.
        let d1 = dev.clone();
        let d2 = dev2.clone();
        let m = valid_meta.clone();
        let mut p0 = vec![0u8; PAGE_SIZE];
        let mut p1 = vec![0u8; PAGE_SIZE];
        if i % 3 == 0 {
            // Mutated valid JSON sealed with matching hash & header!
            let mutated = mutate_bytes(&valid_blob, &mut rng);
            let blen = mutated.len().min(PAGE_SIZE);
            p1[..blen].copy_from_slice(&mutated[..blen]);
            let hdr_pl = make_cfg_hdr_payload(
                &array_guid,
                100 + i as u64,
                blen as u64,
                xxh3_128(&p1[..blen]),
            );
            seal_page(
                PageRole::ConfigHeader,
                &array_guid.uuid16(),
                100 + i as u64,
                &hdr_pl,
                &mut p0,
            )
            .unwrap();
        } else {
            rng.fill(p0.as_mut_slice());
            rng.fill(p1.as_mut_slice());
        }

        drive(&mut ex, async move {
            let win1 = g.config_slot(&d1, 1).unwrap();
            write_slot(&win1, 1, 1, &m).await.unwrap();
            let win0 = g.config_slot(&d1, 0).unwrap();
            let mut b = AlignedBuf::new(PAGE_SIZE);
            b.as_mut_slice().copy_from_slice(&p0);
            win0.write_at(0, &b).await.unwrap();
            b.as_mut_slice().copy_from_slice(&p1);
            win0.write_at(PAGE, &b).await.unwrap();
            win0.flush().await.unwrap();

            let win2 = g.config_slot(&d2, 0).unwrap();
            b.as_mut_slice().copy_from_slice(&p0);
            win2.write_at(0, &b).await.unwrap();
            win2.flush().await.unwrap();

            let _ = read_best(&d1, &g, Some(&array_guid)).await;
            let _ = read_best(&d2, &g, Some(&array_guid)).await;
            let _ = ConfigMirror::read_agree(
                vec![(d1, g), (d2, g)],
                Vec::<NoHost>::new(),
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
    use ferraid_core::config_store::{CommitPhase, ConfigEnvelope};
    use ferraid_core::meta::Hash128;
    use ferraid_sim::parser_fuzz::{
        ParserFuzzSummary, fuzz_anchor_bytes, fuzz_array_meta_bytes, fuzz_config_slots_bytes,
        fuzz_intent_log_bytes, fuzz_parsers_one, fuzz_rpc_json_bytes, fuzz_svp_page_bytes,
    };

    let meta = sample_meta();
    let meta_json = serde_json::to_vec(&meta).unwrap();
    let env_json = serde_json::to_vec(
        &ConfigEnvelope::new(1, 1, CommitPhase::Committed, Hash128::ZERO, meta).unwrap(),
    )
    .unwrap();
    let req_json = serde_json::to_vec(&WireRequest::new(RpcRequest::Ping)).unwrap();

    let mut sealed_page = vec![0u8; PAGE_SIZE];
    seal_page(
        PageRole::ConfigHeader,
        &sample_guid(0xAA).uuid16(),
        1,
        b"valid",
        &mut sealed_page,
    )
    .unwrap();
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
        &env_json,
        &req_json,
        &sealed_page,
        &page_ff,
        &oversized_zero,
    ];

    for input in corpus {
        fuzz_svp_page_bytes(input);
        fuzz_anchor_bytes(input);
        fuzz_intent_log_bytes(input);
        fuzz_array_meta_bytes(input);
        fuzz_rpc_json_bytes(input);
        fuzz_config_slots_bytes(input);
    }

    let mut agg = ParserFuzzSummary::default();
    for seed in 0..8u64 {
        let s = fuzz_parsers_one(seed, 16).unwrap_or_else(|f| panic!("{f}"));
        agg += s;
    }
    assert!(agg.svp_inputs > 0);
    assert!(agg.anchor_inputs > 0);
    assert!(agg.intent_log_inputs > 0);
    assert!(agg.array_meta_inputs > 0);
    assert!(agg.rpc_json_inputs > 0);
    assert!(agg.config_slot_inputs > 0);
    assert_eq!(agg.total_inputs, 8 * 16 * 6);
}
