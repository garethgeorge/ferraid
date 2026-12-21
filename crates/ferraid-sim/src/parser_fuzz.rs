//! Pure, panic-free `&[u8]` parser fuzz entrypoints and deterministic
//! `ChaCha8Rng` parser fuzz driver.
//!
//! All seven `fuzz_*_bytes` functions are designed for BOTH:
//! - Coverage-guided libFuzzer (`cargo-fuzz` targets in `/fuzz/`), and
//! - Host-native deterministic fuzzing via [`fuzz_parsers_one`].
//!
//! Determinism: `fuzz_parsers_one` uses strictly `ChaCha8Rng` via
//! [`crate::substream`]; zero wall clock, zero OS entropy, zero `SmallRng`.

use std::panic::{AssertUnwindSafe, catch_unwind};

use ferraid_core::array::{ArrayStats, DiskHealth};
use ferraid_core::blockdev::{AlignedBuf, BlockDev};
use ferraid_core::config_store::{
    CommitPhase, ConfigMirror, ReplicaId, read_best, read_both_slots,
};
use ferraid_core::disk::DiskMetrics;
use ferraid_core::disk_ref::DiskRef;
use ferraid_core::format::config_page::{
    CONFIG_MIN_BYTES, ConfigPage, canonical_meta_hash, inspect_config_device,
};
use ferraid_core::format::sealed::{
    FORMAT_MAGIC, FORMAT_VERSION, PAGE_SIZE, PageRole, SEALED_BODY_LEN, SealedPage,
};
use ferraid_core::intent::{
    IntentBitmapPage, IntentHeaderPage, IntentLog, IntentParams, REGIONS_PER_PAGE,
};
use ferraid_core::meta::{
    ARRAY_META_FORMAT_VERSION, ArrayMeta, ConfigPlacement, DEFAULT_IO_ALIGN, Guid, Hash128,
    IntentPartUuid, MemberMeta, MemberRole, MemberState, MetaPartUuid, PayloadPartUuid, PoolGuid,
    PoolName,
};
use ferraid_core::parity::{DataSlot, ParityKind};
use ferraid_core::rebuild_state::{RebuildState, RebuildStatePage, compute_resume_plan};
use ferraid_proto::rpc::{
    ArrayEvent, ConfirmFlags, JobAction, LatencyHist, PlanAction, RpcErrorCode, RpcRequest,
    RpcResponse, StatusInfo, VdevStatus, WireHeader, WireRequest, WireResponse,
};
use ferraid_proto::status::{ArrayState, ArrayStatus, MemberStatus, MetadataStatus};
use rand::Rng;
use rand_chacha::ChaCha8Rng;
use xxhash_rust::xxh3::xxh3_128;

use crate::fuzz::Failure;
use crate::testkit::drive;
use crate::{SimDev, SimExecutor, substream};

const PAGE: u64 = PAGE_SIZE as u64;
const DEFAULT_UUID: [u8; 16] = [0xAA; 16];

/// Aggregate counters produced by [`fuzz_parsers_one`].
#[derive(Debug, Default, Clone, Copy)]
pub struct ParserFuzzSummary {
    pub sealed_page_inputs: u64,
    pub config_page_inputs: u64,
    pub rebuild_state_inputs: u64,
    pub intent_log_inputs: u64,
    pub array_meta_inputs: u64,
    pub rpc_json_inputs: u64,
    pub config_slot_inputs: u64,
    pub total_inputs: u64,
}

impl std::ops::AddAssign for ParserFuzzSummary {
    fn add_assign(&mut self, rhs: Self) {
        self.sealed_page_inputs += rhs.sealed_page_inputs;
        self.config_page_inputs += rhs.config_page_inputs;
        self.rebuild_state_inputs += rhs.rebuild_state_inputs;
        self.intent_log_inputs += rhs.intent_log_inputs;
        self.array_meta_inputs += rhs.array_meta_inputs;
        self.rpc_json_inputs += rhs.rpc_json_inputs;
        self.config_slot_inputs += rhs.config_slot_inputs;
        self.total_inputs += rhs.total_inputs;
    }
}

fn stamp_sealed_trailer(page: &mut [u8; PAGE_SIZE]) {
    let trailer = xxh3_128(&page[..SEALED_BODY_LEN]).to_le_bytes();
    page[SEALED_BODY_LEN..PAGE_SIZE].copy_from_slice(&trailer);
}

fn le_u64_padded(data: &[u8], off: usize, default: u64) -> u64 {
    if off >= data.len() {
        return default;
    }
    let mut buf = default.to_le_bytes();
    let take = (data.len() - off).min(8);
    buf[..take].copy_from_slice(&data[off..off + take]);
    u64::from_le_bytes(buf)
}

async fn write_page_durable(dev: &SimDev, off: u64, page: &[u8]) {
    let mut buf = AlignedBuf::new(PAGE_SIZE);
    buf.as_mut_slice().copy_from_slice(page);
    let _ = dev.write_at(off, &buf).await;
    let _ = dev.flush().await;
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
        config_placement: ConfigPlacement::All,
        array_guid: PoolGuid::try_new(sample_guid(0xAA)).expect("non-zero pool guid"),
        array_name: PoolName::new("tank").expect("valid pool name"),
        granule_size: 4096,
        region_size: 16384,
        io_align: DEFAULT_IO_ALIGN,
        expected_host_replicas: 0,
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
        lineage: vec![],
    }
}

/// Fuzz target 1: `SealedPage::open` on raw bytes AND 4096-byte pages stamped
/// with valid XXH3-128 trailers across all four v2 page body types.
pub fn fuzz_sealed_page_bytes(data: &[u8]) {
    // 1. Raw arbitrary-length slice across all 4 zerocopy page schemas.
    let _ = SealedPage::open::<ConfigPage>(data);
    let _ = SealedPage::open::<IntentHeaderPage>(data);
    let _ = SealedPage::open::<IntentBitmapPage>(data);
    let _ = SealedPage::open::<RebuildStatePage>(data);

    // 2. 4096-byte page carrying raw `data` prefix with valid XXH3-128 trailer.
    let mut page = [0u8; PAGE_SIZE];
    let take = data.len().min(SEALED_BODY_LEN);
    page[..take].copy_from_slice(&data[..take]);
    stamp_sealed_trailer(&mut page);

    if let Some(cp) = SealedPage::open::<ConfigPage>(&page) {
        let _ = cp.decode_and_verify(None);
        let default_pool = PoolGuid::try_new(Guid(DEFAULT_UUID)).expect("non-zero pool guid");
        let _ = cp.decode_and_verify(Some(&default_pool));
    }
    let _ = SealedPage::open::<IntentHeaderPage>(&page);
    let _ = SealedPage::open::<IntentBitmapPage>(&page);
    if let Some(rsp) = SealedPage::open::<RebuildStatePage>(&page) {
        let _ = RebuildState::try_from_wire(rsp);
    }

    // 3. Seal/open round-trip for IntentBitmapPage derived from `data`.
    let bm = IntentBitmapPage::new(DEFAULT_UUID, 1, data);
    let sealed_bm = SealedPage::seal_to_bytes(&bm);
    let opened = SealedPage::open::<IntentBitmapPage>(&sealed_bm).expect("valid sealed bitmap");
    assert_eq!(opened, &bm);
}

/// Fuzz target 2: `ConfigPage::decode_and_verify` and `inspect_config_device`
/// on raw bytes, stamped pages with valid magic/version/role/XXH3-128, and
/// stamped payload_hash.
pub fn fuzz_config_page_bytes(data: &[u8]) {
    // 1. Direct decode attempt on raw bytes.
    if let Some(cp) = SealedPage::open::<ConfigPage>(data) {
        let _ = cp.decode_and_verify(None);
    }

    // 2. Build a 4096-byte page with valid SealedPage trailer + magic/version/role.
    let mut page = [0u8; PAGE_SIZE];
    let take = data.len().min(SEALED_BODY_LEN);
    page[..take].copy_from_slice(&data[..take]);
    page[0..8].copy_from_slice(&FORMAT_MAGIC);
    page[8..12].copy_from_slice(&FORMAT_VERSION.to_le_bytes());
    page[12] = PageRole::Config as u8;
    stamp_sealed_trailer(&mut page);

    if let Some(cp) = SealedPage::open::<ConfigPage>(&page) {
        let _ = cp.decode_and_verify(None);
    }

    // 3. Also stamp a matching `payload_hash` and `payload_len` so strict
    //    field/padding/ArrayMeta::validate() checks are deeply exercised.
    let mut page_hashed = page;
    let phash = xxh3_128(&page_hashed[96..SEALED_BODY_LEN]).to_le_bytes();
    page_hashed[64..80].copy_from_slice(&phash);
    page_hashed[80..82].copy_from_slice(&((SEALED_BODY_LEN - 96) as u16).to_le_bytes());
    stamp_sealed_trailer(&mut page_hashed);

    if let Some(cp) = SealedPage::open::<ConfigPage>(&page_hashed) {
        if let Ok(decoded) = cp.decode_and_verify(None) {
            assert!(decoded.meta.validate().is_ok());
            assert_eq!(
                canonical_meta_hash(&decoded.meta).ok(),
                Some(decoded.payload_hash)
            );
        }
        if let Some(guid) = PoolGuid::try_new(Guid(cp.header.array_guid)) {
            let _ = cp.decode_and_verify(Some(&guid));
        }
    }

    // 4. Drive `inspect_config_device` on a 2-page SimDev.
    let mut ex = SimExecutor::from_seed(0xC06F_1001);
    let dev = SimDev::new(CONFIG_MIN_BYTES, substream(0x41, "inspect-fuzz"));
    drive(&mut ex, {
        let d = dev.clone();
        async move {
            write_page_durable(&d, 0, &page).await;
            write_page_durable(&d, PAGE, &page_hashed).await;
            let _ = inspect_config_device(&d).await;
        }
    });
}

/// Fuzz target 3: `RebuildState::decode_page`, `try_from_wire`, and
/// `compute_resume_plan` on raw and valid-sealed bytes.
pub fn fuzz_rebuild_state_bytes(data: &[u8]) {
    let _ = RebuildState::decode_page(data);

    let mut page = [0u8; PAGE_SIZE];
    let take = data.len().min(SEALED_BODY_LEN);
    page[..take].copy_from_slice(&data[..take]);
    page[0..8].copy_from_slice(&FORMAT_MAGIC);
    page[8..12].copy_from_slice(&FORMAT_VERSION.to_le_bytes());
    page[12] = PageRole::RebuildState as u8;
    stamp_sealed_trailer(&mut page);

    if let Some(decoded) = RebuildState::decode_page(&page) {
        let reencoded = decoded.encode_page();
        assert_eq!(
            RebuildState::decode_page(&reencoded).as_ref(),
            Some(&decoded)
        );
        let dirty = [0u64, 2, 5];
        let _ = compute_resume_plan(
            &decoded,
            decoded.member_role,
            true,
            decoded.parity_epoch,
            Some(&dirty),
            4,
        );
        let _ = compute_resume_plan(
            &decoded,
            decoded.member_role,
            false,
            decoded.parity_epoch.wrapping_add(1),
            None,
            0,
        );
    }
}

/// Fuzz target 4: `IntentLog::open` on a small `SimDev` populated with raw AND
/// `SealedPage`-framed `IntentHeaderPage` + `IntentBitmapPage` pages derived from `data`.
pub fn fuzz_intent_log_bytes(data: &[u8]) {
    const WIN_PAGES: usize = 6;
    const WIN_LEN: u64 = (WIN_PAGES as u64) * PAGE;

    let _ = SealedPage::open::<IntentHeaderPage>(data);
    let _ = SealedPage::open::<IntentBitmapPage>(data);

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

    // 2. Valid-SealedPage header + bitmap pages derived from `data`.
    let mut guid = DEFAULT_UUID;
    if data.len() >= 16 {
        guid.copy_from_slice(&data[0..16]);
    }
    let mut parity_uuid = guid;
    parity_uuid[15] ^= 0x5A;
    let hdr = IntentHeaderPage {
        magic: FORMAT_MAGIC,
        format_version: FORMAT_VERSION.into(),
        role: PageRole::IntentHeader as u8,
        clean_shutdown: data.get(16).copied().unwrap_or(1),
        reserved: 0u16.into(),
        array_guid: guid,
        epoch: le_u64_padded(data, 17, 2).into(),
        region_count: le_u64_padded(data, 25, 64).into(),
        region_size: le_u64_padded(data, 33, 4096).into(),
        parity_epoch: le_u64_padded(data, 41, 0).into(),
        parity_part_uuid: parity_uuid,
        reserved_tail: [0u8; 4000],
    };
    let p0 = SealedPage::seal_to_bytes(&hdr);

    // Slot B: raw `data` prefix stamped with a valid SealedPage XXH3-128 trailer.
    let mut p1 = [0u8; PAGE_SIZE];
    let take = data.len().min(SEALED_BODY_LEN);
    p1[..take].copy_from_slice(&data[..take]);
    stamp_sealed_trailer(&mut p1);

    let bm_start = 49.min(data.len());
    let bm_end = (bm_start + 4040).min(data.len());
    let bm = IntentBitmapPage::new(guid, 3, &data[bm_start..bm_end]);
    let p2 = SealedPage::seal_to_bytes(&bm);
    let p3 = [0u8; PAGE_SIZE];

    drive(&mut ex, {
        let d = dev.clone();
        async move {
            write_page_durable(&d, 0, &p0).await;
            write_page_durable(&d, PAGE, &p1).await;
            write_page_durable(&d, 2 * PAGE, &p2).await;
            write_page_durable(&d, 3 * PAGE, &p3).await;
        }
    });
    if let Ok(opened) = drive(&mut ex, {
        let d = dev.clone();
        async move { IntentLog::open(d).await }
    }) {
        let st = opened.stats();
        assert!(st.dirty_count <= opened.params().region_count());
        let _ = opened.was_clean_shutdown();
        let _ = opened.dirty_regions();
    }
}

/// Fuzz target 5: `ArrayMeta` JSON deserialization + `validate()` +
/// `ConfigPage::encode_page()` + `canonical_meta_hash()`.
pub fn fuzz_array_meta_bytes(data: &[u8]) {
    if let Ok(meta) = serde_json::from_slice::<ArrayMeta>(data) {
        if meta.validate().is_ok() {
            let _ = meta.to_layout();
            let _ = canonical_meta_hash(&meta);
            let _ = ConfigPage::encode_page(&meta, 1, 1, CommitPhase::Committed, Hash128::ZERO);
            for m in &meta.members {
                let _ = m.usable_bytes;
                let _ = m.label();
            }
        }
        if let Ok(s) = std::str::from_utf8(data) {
            let _ = meta.resolve_member_spec(s);
        }
    }
    if let Ok(s) = std::str::from_utf8(data) {
        let _ = Guid::parse(s);
        let _ = Hash128::parse(s);
    }
}

/// Fuzz target 6: JSON deserialization of control-plane RPC wire envelopes
/// (`WireHeader`, `WireRequest`, `WireResponse`, `RpcRequest`, `RpcResponse`, `ArrayEvent`).
pub fn fuzz_rpc_json_bytes(data: &[u8]) {
    let _ = serde_json::from_slice::<WireHeader>(data);
    let _ = serde_json::from_slice::<WireRequest>(data);
    let _ = serde_json::from_slice::<WireResponse>(data);
    let _ = serde_json::from_slice::<RpcRequest>(data);
    let _ = serde_json::from_slice::<RpcResponse>(data);
    let _ = serde_json::from_slice::<ArrayEvent>(data);
}

/// Fuzz target 7: `read_best`, `read_both_slots`, and `ConfigMirror::read_agree`
/// over 2 Disk + 1 Host 8 KiB `SimDev`s populated with raw AND `SealedPage`
/// `ConfigPage` bytes derived from `data`.
pub fn fuzz_config_slots_bytes(data: &[u8]) {
    let mut ex = SimExecutor::from_seed(0xC06F_0001);
    let baseline = sample_meta();
    let baseline_guid = baseline.array_guid;

    let d0 = SimDev::new(CONFIG_MIN_BYTES, substream(0x31, "cfg-slot-d0"));
    let d1 = SimDev::new(CONFIG_MIN_BYTES, substream(0x32, "cfg-slot-d1"));
    let h0 = SimDev::new(CONFIG_MIN_BYTES, substream(0x33, "cfg-slot-h0"));

    // 1. Raw page bytes across all 3 replicas.
    for p in 0..2usize {
        let mut p0 = [0u8; PAGE_SIZE];
        let start = p * PAGE_SIZE;
        if start < data.len() {
            let take = (data.len() - start).min(PAGE_SIZE);
            p0[..take].copy_from_slice(&data[start..start + take]);
        }
        let mut p1 = p0;
        p1.reverse();
        let d0c = d0.clone();
        let d1c = d1.clone();
        let h0c = h0.clone();
        drive(&mut ex, async move {
            write_page_durable(&d0c, (p as u64) * PAGE, &p0).await;
            write_page_durable(&d1c, (p as u64) * PAGE, &p1).await;
            write_page_durable(&h0c, (p as u64) * PAGE, &p0).await;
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

    // 2. Valid-SealedPage `ConfigPage` bytes + stamped mutated slots derived from `data`.
    let seqno = le_u64_padded(data, 0, 1).max(1);
    let epoch = le_u64_padded(data, 8, 1).max(1);
    let phase = if data.get(16).copied().unwrap_or(1) & 1 == 1 {
        CommitPhase::Committed
    } else {
        CommitPhase::Tentative
    };
    let parsed_meta = serde_json::from_slice::<ArrayMeta>(data).ok();
    let meta = parsed_meta
        .as_ref()
        .filter(|m| m.validate().is_ok())
        .cloned()
        .unwrap_or(baseline);
    let hdr_guid = meta.array_guid;

    let m0 = meta.members[0]
        .meta_part_uuid
        .unwrap_or_else(|| sample_meta_uuid(0x50));
    let m1 = meta.members[1]
        .meta_part_uuid
        .unwrap_or_else(|| sample_meta_uuid(0x60));
    let slot0_page = ConfigPage::encode_page(&meta, seqno, epoch, phase, Hash128::ZERO)
        .expect("baseline/validated meta encodes cleanly");
    let mut slot1_page = [0u8; PAGE_SIZE];
    let take = data.len().min(SEALED_BODY_LEN);
    slot1_page[..take].copy_from_slice(&data[..take]);
    stamp_sealed_trailer(&mut slot1_page);

    drive(&mut ex, {
        let d0c = d0.clone();
        let d1c = d1.clone();
        let h0c = h0.clone();
        async move {
            write_page_durable(&d0c, 0, &slot0_page).await;
            write_page_durable(&d0c, PAGE, &slot1_page).await;
            write_page_durable(&d1c, 0, &slot1_page).await;
            write_page_durable(&d1c, PAGE, &slot0_page).await;
            write_page_durable(&h0c, 0, &slot0_page).await;

            let _ = read_best(&d0c, Some(&hdr_guid)).await;
            let _ = read_best(&d0c, None).await;
            let _ = read_best(&d1c, Some(&hdr_guid)).await;
            let _ = ConfigMirror::read_agree(
                vec![
                    (d0c, ReplicaId::Disk(m0)),
                    (d1c, ReplicaId::Disk(m1)),
                    (h0c, ReplicaId::Host(0)),
                ],
                Some(&hdr_guid),
            )
            .await;
        }
    });
}

/// Deterministic structure-unaware byte mutator (bit flips, overwrites,
/// truncations, trailing garbage, invalid UTF-8, extreme integer tokens).
fn mutate_bytes(base: &[u8], rng: &mut ChaCha8Rng) -> Vec<u8> {
    let mut out = base.to_vec();
    let ops = rng.random_range(1..=4usize);
    for _ in 0..ops {
        if out.is_empty() {
            let n = rng.random_range(1..=16usize);
            out = vec![0u8; n];
            rng.fill(out.as_mut_slice());
            break;
        }
        match rng.random_range(0..5u8) {
            0 => {
                // Bit flip.
                let idx = rng.random_range(0..out.len());
                let bit = rng.random_range(0..8u8);
                out[idx] ^= 1u8 << bit;
            }
            1 => {
                // Random slice overwrite.
                let start = rng.random_range(0..out.len());
                let max_len = (out.len() - start).min(64);
                let len = rng.random_range(1..=max_len);
                rng.fill(&mut out[start..start + len]);
            }
            2 => {
                // Truncate at an arbitrary boundary (splits UTF-8 too).
                let new_len = rng.random_range(0..=out.len());
                out.truncate(new_len);
            }
            3 => {
                // Append trailing garbage or invalid UTF-8 / extreme numeric tokens.
                let suffix: &[u8] = match rng.random_range(0..4u8) {
                    0 => b"\xff\xfe\xfd",
                    1 => b"18446744073709551615",
                    2 => b"null,\"extra\":{}",
                    _ => b"\x00\x00\x00\x00",
                };
                out.extend_from_slice(suffix);
            }
            _ => {
                // Splice/overwrite an interior ASCII digit sequence with extreme token.
                let tok = if rng.random_bool(0.5) {
                    b"18446744073709551615".as_slice()
                } else {
                    b"-9223372036854775808".as_slice()
                };
                let start = rng.random_range(0..out.len());
                let take = tok.len().min(out.len() - start);
                out[start..start + take].copy_from_slice(&tok[..take]);
            }
        }
    }
    out
}

fn run_guarded<F: FnOnce()>(seed: u64, parser: &str, round: usize, f: F) -> Result<(), Failure> {
    catch_unwind(AssertUnwindSafe(f)).map_err(|_| {
        Failure::parsers(
            seed,
            None,
            format!("parser '{parser}' panicked at round {round}"),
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

    let mut out: Vec<Vec<u8>> = vec![
        RpcRequest::Ping,
        RpcRequest::Status,
        RpcRequest::Events {
            since_seq: Some(0),
            limit: Some(16),
            wait_ms: None,
        },
        RpcRequest::Scrub { verify_only: true },
        RpcRequest::JobControl {
            op: ferraid_core::array::OpKind::Scrub,
            action: JobAction::Cancel,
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
        RpcResponse::Error {
            code: RpcErrorCode::Internal,
            message: "boom".into(),
        },
    ] {
        out.push(serde_json::to_vec(&WireResponse::new(Some(1), resp)).expect("serialize resp"));
    }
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
    let valid_config_page =
        ConfigPage::encode_page(&meta, 1, 7, CommitPhase::Committed, Hash128::ZERO)
            .expect("encode sample config page")
            .to_vec();
    let valid_rebuild_page = RebuildState {
        array_guid: meta.array_guid,
        member_role: MemberRole::Parity,
        clean_pause: true,
        old_part_uuid: sample_payload_uuid(0x30),
        new_part_uuid: sample_payload_uuid(0x31),
        new_meta_part_uuid: Some(sample_meta_uuid(0x71)),
        new_intent_part_uuid: Some(sample_intent_uuid(0x81)),
        cursor_granule: 42,
        parity_epoch: 3,
    }
    .encode_page()
    .to_vec();
    let rpc_samples = sample_rpc_payloads();

    let valid_intent_params = IntentParams::new(DEFAULT_UUID, [0x77; 16], 4096, 64);
    let valid_intent_hdr = IntentHeaderPage::new(&valid_intent_params, 2, true);
    let valid_intent_page = SealedPage::seal_to_bytes(&valid_intent_hdr).to_vec();

    for round in 0..rounds_per_parser {
        // 1. SealedPage across all 4 v2 page schemas
        let sealed_buf = match round % 3 {
            0 => mutate_bytes(&valid_config_page, &mut rng),
            1 => {
                let len = rng.random_range(0..=PAGE_SIZE + 128);
                let mut v = vec![0u8; len];
                rng.fill(v.as_mut_slice());
                v
            }
            _ => {
                let mut p = valid_intent_page.clone();
                let split = rng.random_range(1..PAGE_SIZE);
                rng.fill(&mut p[split..]);
                p
            }
        };
        run_guarded(seed, "sealed_page", round, || {
            fuzz_sealed_page_bytes(&sealed_buf)
        })?;
        summary.sealed_page_inputs += 1;
        summary.total_inputs += 1;

        // 2. ConfigPage + inspect_config_device
        let cfg_buf = match round % 3 {
            0 => mutate_bytes(&valid_config_page, &mut rng),
            1 => {
                let mut c = valid_config_page.clone();
                let idx = rng.random_range(0..SEALED_BODY_LEN);
                c[idx] ^= rng.random_range(1..=u8::MAX);
                c
            }
            _ => {
                let len = rng.random_range(0..=PAGE_SIZE);
                let mut v = vec![0u8; len];
                rng.fill(v.as_mut_slice());
                v
            }
        };
        run_guarded(seed, "config_page", round, || {
            fuzz_config_page_bytes(&cfg_buf)
        })?;
        summary.config_page_inputs += 1;
        summary.total_inputs += 1;

        // 3. RebuildStatePage
        let rb_buf = match round % 3 {
            0 => mutate_bytes(&valid_rebuild_page, &mut rng),
            1 => {
                let mut r = valid_rebuild_page.clone();
                let off = rng.random_range(0..SEALED_BODY_LEN);
                r[off] = rng.random();
                r
            }
            _ => {
                let len = rng.random_range(0..=PAGE_SIZE + 64);
                let mut v = vec![0u8; len];
                rng.fill(v.as_mut_slice());
                v
            }
        };
        run_guarded(seed, "rebuild_state", round, || {
            fuzz_rebuild_state_bytes(&rb_buf)
        })?;
        summary.rebuild_state_inputs += 1;
        summary.total_inputs += 1;

        // 4. IntentLog
        let intent_buf = match round % 3 {
            0 => {
                let mut hdr = valid_intent_hdr;
                let rc: u64 = match round % 5 {
                    0 => 0,
                    1 => 2 * REGIONS_PER_PAGE,
                    2 => 2 * REGIONS_PER_PAGE + 1,
                    3 => u64::MAX,
                    _ => rng.random(),
                };
                let rs: u64 = match round % 4 {
                    0 => 0,
                    1 => 12288, // non-power-of-two
                    _ => rng.random(),
                };
                hdr.region_count = rc.into();
                hdr.region_size = rs.into();
                SealedPage::seal_to_bytes(&hdr).to_vec()
            }
            1 => mutate_bytes(&valid_intent_page, &mut rng),
            _ => {
                let len = rng.random_range(0..=2 * PAGE_SIZE);
                let mut v = vec![0u8; len];
                rng.fill(v.as_mut_slice());
                v
            }
        };
        run_guarded(seed, "intent_log", round, || {
            fuzz_intent_log_bytes(&intent_buf)
        })?;
        summary.intent_log_inputs += 1;
        summary.total_inputs += 1;

        // 5. ArrayMeta JSON
        let meta_buf = match round % 3 {
            0 => mutate_bytes(&valid_meta_json, &mut rng),
            1 => {
                let len = rng.random_range(0..=512usize);
                let mut v = vec![0u8; len];
                rng.fill(v.as_mut_slice());
                v
            }
            _ => {
                let depth = rng.random_range(1..=128usize);
                format!("{}{}", "{\"a\":".repeat(depth), "0}".repeat(depth)).into_bytes()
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
                let mut v = vec![0u8; len];
                rng.fill(v.as_mut_slice());
                v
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

        // 7. Config slots (ConfigMirror::read_agree + read_best)
        let slot_buf = match round % 3 {
            0 => mutate_bytes(&valid_meta_json, &mut rng),
            1 => mutate_bytes(&valid_config_page, &mut rng),
            _ => {
                let len = rng.random_range(0..=PAGE_SIZE + 128);
                let mut v = vec![0u8; len];
                rng.fill(v.as_mut_slice());
                v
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

// ============================================================================
// F6 / F-12b: `arbitrary::Unstructured` structured parser fuzz helpers and
// `AbPair::open_parsed` corrupt-higher-epoch fallback invariant verifiers
// ============================================================================

/// Structured `arbitrary::Unstructured` generators and positive/differential
/// invariant helpers for upgrading all 7 parser targets in Step `4E` (`F6`,
/// `P0-2`, `F-12b`).
pub mod structured {
    use arbitrary::Unstructured;
    use ferraid_core::blockdev::BlockDev;
    use ferraid_core::config_store::{CommitPhase, read_best};
    use ferraid_core::format::config_page::{CONFIG_MIN_BYTES, ConfigPage};
    use ferraid_core::format::sealed::{
        FORMAT_VERSION, PAGE_SIZE, PageRole, SEALED_BODY_LEN, SealedPage,
    };
    use ferraid_core::intent::{IntentBitmapPage, IntentHeaderPage, IntentLog};
    use ferraid_core::meta::{
        ARRAY_META_FORMAT_VERSION, ArrayMeta, ConfigPlacement, Guid, Hash128, IntentPartUuid,
        LineageEntry, MAX_LINEAGE_ENTRIES, MemberMeta, MemberRole, MemberState, MetaPartUuid,
        PayloadPartUuid, PoolGuid, PoolName,
    };
    use ferraid_core::parity::{DataSlot, ParityKind};
    use ferraid_core::rebuild_state::RebuildState;

    use super::{PAGE, stamp_sealed_trailer, write_page_durable};
    use crate::testkit::drive;
    use crate::{SimDev, SimExecutor, substream};

    /// Stamp an XXH3-128 trailer onto a 4080-byte body to form a 4096-byte
    /// [`SealedPage`].
    pub fn stamp_sealed_page(body: &[u8; SEALED_BODY_LEN]) -> [u8; PAGE_SIZE] {
        let mut page = [0u8; PAGE_SIZE];
        page[..SEALED_BODY_LEN].copy_from_slice(body);
        stamp_sealed_trailer(&mut page);
        page
    }

    /// Draw a 4080-byte page body from `u` without consuming 4 KiB of fuzzer
    /// entropy per slot (supports prefix raw bytes, tiled patterns, and sparse
    /// byte patches).
    pub fn draw_page_body(u: &mut Unstructured<'_>) -> [u8; SEALED_BODY_LEN] {
        let mut body = [0u8; SEALED_BODY_LEN];
        let mode = u.int_in_range(0..=2u8).unwrap_or(0);
        match mode {
            0 => {
                // Raw prefix from fuzzer bytes.
                let take = u
                    .int_in_range(0..=SEALED_BODY_LEN.min(u.len()))
                    .unwrap_or(0);
                if let Ok(raw) = u.bytes(take) {
                    body[..take].copy_from_slice(raw);
                }
            }
            1 => {
                // Compact repeated pattern.
                let fill: u8 = u.arbitrary().unwrap_or(0);
                body.fill(fill);
                let patches = u.int_in_range(0..=16usize).unwrap_or(0);
                for _ in 0..patches {
                    let off = u.int_in_range(0..=(SEALED_BODY_LEN - 1)).unwrap_or(0);
                    body[off] = u.arbitrary().unwrap_or(0);
                }
            }
            _ => {
                // Prefix + sparse tail patches (targets reserved_tail fields!).
                let prefix_len = u.int_in_range(0..=256usize.min(u.len())).unwrap_or(0);
                if let Ok(raw) = u.bytes(prefix_len) {
                    body[..prefix_len].copy_from_slice(raw);
                }
                let patches = u.int_in_range(0..=8usize).unwrap_or(0);
                for _ in 0..patches {
                    let off = u.int_in_range(0..=(SEALED_BODY_LEN - 1)).unwrap_or(0);
                    body[off] = u.arbitrary().unwrap_or(0xFF);
                }
            }
        }
        body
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

    /// Draw a guaranteed-valid [`ArrayMeta`] from `u` covering `All`/`Parity`/
    /// `Host` placements, `1..=6` data + `1..=3` parity members, `512`/`4096`
    /// `io_align`, unique non-zero member GUIDs, and bounded lineage entries.
    pub fn draw_valid_array_meta(u: &mut Unstructured<'_>) -> ArrayMeta {
        let placement = match u.int_in_range(0..=2u8).unwrap_or(0) {
            0 => ConfigPlacement::All,
            1 => ConfigPlacement::Parity,
            _ => ConfigPlacement::Host,
        };
        let io_align = if u.arbitrary().unwrap_or(false) {
            4096u32
        } else {
            512u32
        };
        let granule_size = *[4096u64, 8192, 16384, 65536]
            .get(u.int_in_range(0..=3usize).unwrap_or(0))
            .unwrap();
        let region_mult = *[1u64, 4, 8, 16]
            .get(u.int_in_range(0..=3usize).unwrap_or(1))
            .unwrap();
        let region_size = granule_size * region_mult;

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
            let granules = u.int_in_range(1..=16u64).unwrap_or(4);
            let usable_bytes = granules * granule_size;
            max_data_usable = max_data_usable.max(usable_bytes);
            let state = match u.int_in_range(0..=5u8).unwrap_or(0) {
                0 => MemberState::Failed,
                _ => MemberState::Ok,
            };
            let meta_uuid = match placement {
                ConfigPlacement::All => {
                    Some(MetaPartUuid::try_new(next_guid()).expect("non-zero meta uuid"))
                }
                ConfigPlacement::Parity | ConfigPlacement::Host => None,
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
            let extra = u.int_in_range(0..=4u64).unwrap_or(0) * granule_size;
            let state = match u.int_in_range(0..=5u8).unwrap_or(0) {
                0 => MemberState::Failed,
                _ => MemberState::Ok,
            };
            let parity_epoch: u64 = u.int_in_range(0..=100u64).unwrap_or(0);
            let meta_uuid = match placement {
                ConfigPlacement::All | ConfigPlacement::Parity => {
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

        let expected_host_replicas = match placement {
            ConfigPlacement::Host => u.int_in_range(1..=4u16).unwrap_or(2),
            ConfigPlacement::All | ConfigPlacement::Parity => u.int_in_range(0..=2u16).unwrap_or(0),
        };

        let lineage_len = u.int_in_range(0..=MAX_LINEAGE_ENTRIES.min(6)).unwrap_or(0);
        let mut lineage = Vec::with_capacity(lineage_len);
        let mut seq = 1u64;
        for _ in 0..lineage_len {
            let mut h = [0u8; 16];
            for byte in &mut h {
                *byte = u.arbitrary().unwrap_or(0x42);
            }
            lineage.push(LineageEntry {
                seqno: seq,
                blob_hash: Hash128(h),
            });
            seq += u.int_in_range(1..=3u64).unwrap_or(1);
        }

        ArrayMeta {
            format_version: ARRAY_META_FORMAT_VERSION,
            config_placement: placement,
            array_guid,
            array_name,
            granule_size,
            region_size,
            io_align,
            expected_host_replicas,
            members,
            lineage,
        }
    }

    /// Draw a guaranteed-valid [`RebuildState`] from `u` (all GUIDs non-zero,
    /// valid `Data`/`Parity` role).
    pub fn draw_valid_rebuild_state(u: &mut Unstructured<'_>) -> RebuildState {
        let array_guid = PoolGuid::try_new(draw_nonzero_guid(u)).expect("non-zero pool guid");
        let old_part_uuid =
            PayloadPartUuid::try_new(draw_nonzero_guid(u)).expect("non-zero old part uuid");
        let new_part_uuid =
            PayloadPartUuid::try_new(draw_nonzero_guid(u)).expect("non-zero new part uuid");
        let member_role = if u.arbitrary().unwrap_or(false) {
            MemberRole::Parity
        } else {
            MemberRole::Data
        };
        let new_meta_part_uuid = if u.arbitrary().unwrap_or(false) {
            Some(MetaPartUuid::try_new(draw_nonzero_guid(u)).expect("non-zero meta part uuid"))
        } else {
            None
        };
        let new_intent_part_uuid = if member_role == MemberRole::Parity
            && u.arbitrary().unwrap_or(false)
        {
            Some(IntentPartUuid::try_new(draw_nonzero_guid(u)).expect("non-zero intent part uuid"))
        } else {
            None
        };
        RebuildState {
            array_guid,
            member_role,
            clean_pause: u.arbitrary().unwrap_or(false),
            old_part_uuid,
            new_part_uuid,
            new_meta_part_uuid,
            new_intent_part_uuid,
            cursor_granule: u.arbitrary().unwrap_or(0),
            parity_epoch: u.arbitrary().unwrap_or(0),
        }
    }

    /// Build a **validly-sealed** higher-epoch `IntentHeaderPage` containing a
    /// fuzzer-selected semantic defect (`P0-2` / `F-12b`): bad magic, version,
    /// role, `clean_shutdown`, non-zero `reserved` / `reserved_tail`, zero
    /// `array_guid` / `parity_part_uuid`, zero/oversize `region_count`, or
    /// non-power-of-two `region_size`.
    pub fn draw_corrupt_higher_epoch_intent_header(
        u: &mut Unstructured<'_>,
        base: &IntentHeaderPage,
        higher_epoch: u64,
        dev_len: u64,
    ) -> [u8; PAGE_SIZE] {
        let mut corrupt = *base;
        corrupt.epoch = higher_epoch.into();
        let mode = u.int_in_range(0..=10u8).unwrap_or(0);
        match mode {
            0 => corrupt.magic[0] ^= 0xFF,
            1 => corrupt.format_version = (FORMAT_VERSION + 1).into(),
            2 => corrupt.role = PageRole::Config as u8,
            3 => corrupt.clean_shutdown = u.int_in_range(2..=255u8).unwrap_or(2),
            4 => corrupt.reserved = u.int_in_range(1..=u16::MAX).unwrap_or(1).into(),
            5 => {
                let idx = u
                    .int_in_range(0..=(corrupt.reserved_tail.len() - 1))
                    .unwrap_or(0);
                corrupt.reserved_tail[idx] = u.int_in_range(1..=255u8).unwrap_or(1);
            }
            6 => corrupt.array_guid = [0u8; 16],
            7 => corrupt.parity_part_uuid = [0u8; 16],
            8 => corrupt.region_count = 0u64.into(),
            9 => corrupt.region_size = 6000u64.into(), // non-power-of-two
            _ => {
                // Oversize region_count exceeding `dev_len`'s bitmap capacity.
                let dev_pages = (dev_len / PAGE).max(2);
                let oversize_regions = (dev_pages.saturating_sub(2) / 2 + 1)
                    * ferraid_core::intent::REGIONS_PER_PAGE
                    + 64;
                corrupt.region_count = oversize_regions.into();
            }
        }
        SealedPage::seal_to_bytes(&corrupt)
    }

    /// Build a **validly-sealed** higher-epoch `ConfigPage` containing a
    /// fuzzer-selected semantic defect (`P0-2` / `F-12b`): bad magic/version/
    /// role/phase, non-zero reserved header or meta-header bytes, mismatched
    /// `payload_hash`, invalid `payload_len`, or zero `array_guid`.
    pub fn draw_corrupt_higher_epoch_config_page(
        u: &mut Unstructured<'_>,
        base_meta: &ArrayMeta,
        higher_seqno: u64,
        higher_epoch: u64,
    ) -> [u8; PAGE_SIZE] {
        let mut page = ConfigPage::encode_page(
            base_meta,
            higher_seqno,
            higher_epoch,
            CommitPhase::Committed,
            Hash128::ZERO,
        )
        .expect("valid base_meta encodes");
        let mode = u.int_in_range(0..=8u8).unwrap_or(0);
        match mode {
            0 => page[0] ^= 0xFF,                                                  // magic
            1 => page[8..12].copy_from_slice(&(FORMAT_VERSION + 1).to_le_bytes()), // version
            2 => page[12] = PageRole::IntentHeader as u8,                          // role
            3 => page[13] = u.int_in_range(3..=255u8).unwrap_or(3),                // phase
            4 => page[14] = u.int_in_range(1..=255u8).unwrap_or(1),                // reserved0
            5 => page[16..32].fill(0), // zero array_guid
            6 => page[64] ^= 0xFF,     // payload_hash mismatch
            7 => page[82] = u.int_in_range(1..=255u8).unwrap_or(1), // reserved1
            _ => {
                // Non-zero byte in `ArrayMetaHeader::reserved` (offset 96 + 91 = 187).
                page[96 + 91] = u.int_in_range(1..=255u8).unwrap_or(1);
                // Recompute payload_hash so only the reserved-byte rule trips.
                let plen = u16::from_le_bytes([page[80], page[81]]) as usize;
                let phash = xxhash_rust::xxh3::xxh3_128(&page[96..96 + plen]).to_le_bytes();
                page[64..80].copy_from_slice(&phash);
            }
        }
        stamp_sealed_trailer(&mut page);
        page
    }

    /// `P0-2` / `F-12b` positive invariant for `IntentLog::open`:
    /// valid Slot A + validly-sealed higher-epoch semantically-corrupt Slot B
    /// MUST fall back to Slot A in BOTH `(A=valid, B=corrupt)` and
    /// `(A=corrupt, B=valid)` orientations.
    pub fn assert_intent_ab_corrupt_higher_epoch_fallback(
        valid_hdr_a: &IntentHeaderPage,
        corrupt_slot_b: &[u8; PAGE_SIZE],
        valid_bitmap: &IntentBitmapPage,
        dev_len: u64,
    ) {
        let valid_p = SealedPage::seal_to_bytes(valid_hdr_a);
        let bm_p = SealedPage::seal_to_bytes(valid_bitmap);
        let empty_p = [0u8; PAGE_SIZE];

        for swap in [false, true] {
            let mut ex = SimExecutor::from_seed(0xAB10_0001 + u64::from(swap));
            let dev = SimDev::new(dev_len, substream(0xAB10, "intent-ab-fallback"));
            let (p0, p1) = if swap {
                (*corrupt_slot_b, valid_p)
            } else {
                (valid_p, *corrupt_slot_b)
            };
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
            .expect(
                "AbPair::open_parsed must fall back to intact slot past corrupt higher-epoch slot",
            );
            assert_eq!(opened.params().array_uuid(), &valid_hdr_a.array_guid);
            assert_eq!(
                opened.params().parity_part_uuid(),
                &valid_hdr_a.parity_part_uuid
            );
            assert_eq!(opened.params().region_size(), valid_hdr_a.region_size.get());
            assert_eq!(
                opened.params().region_count(),
                valid_hdr_a.region_count.get()
            );
            assert_eq!(opened.was_clean_shutdown(), valid_hdr_a.clean_shutdown == 1);
        }
    }

    /// Minimum `ConfigPage` header `seqno` valid for `meta` (strictly greater
    /// than every entry in `meta.lineage`, or `1` when lineage is empty).
    pub fn min_valid_page_seqno(meta: &ArrayMeta) -> u64 {
        meta.lineage.last().map_or(1, |e| e.seqno.saturating_add(1))
    }

    /// `P0-2` / `F-12b` positive invariant for `ConfigPage` / `read_best`:
    /// valid Slot A + validly-sealed higher-epoch semantically-corrupt Slot B
    /// MUST fall back to Slot A in BOTH slot orientations.
    pub fn assert_config_ab_corrupt_higher_epoch_fallback(
        valid_meta: &ArrayMeta,
        seqno: u64,
        epoch: u64,
        phase: CommitPhase,
        corrupt_higher_slot: &[u8; PAGE_SIZE],
    ) {
        let valid_p = ConfigPage::encode_page(valid_meta, seqno, epoch, phase, Hash128::ZERO)
            .expect("valid_meta encodes");
        let guid = valid_meta.array_guid;

        for swap in [false, true] {
            let mut ex = SimExecutor::from_seed(0xAB20_0001 + u64::from(swap));
            let dev = SimDev::new(CONFIG_MIN_BYTES, substream(0xAB20, "config-ab-fallback"));
            let (p0, p1) = if swap {
                (*corrupt_higher_slot, valid_p)
            } else {
                (valid_p, *corrupt_higher_slot)
            };
            drive(&mut ex, {
                let d = dev.clone();
                async move {
                    write_page_durable(&d, 0, &p0).await;
                    write_page_durable(&d, PAGE, &p1).await;
                }
            });
            let best = drive(&mut ex, {
                let d = dev.clone();
                async move { read_best(&d, Some(&guid)).await }
            })
            .expect("read_best succeeds")
            .expect("AbPair::open_parsed must fall back to intact config slot");
            assert_eq!(best.seqno, seqno);
            assert_eq!(best.epoch, epoch);
            assert_eq!(best.phase, phase);
            assert_eq!(&best.meta, valid_meta);
        }
    }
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
            let page_seqno = structured::min_valid_page_seqno(&meta);
            let encoded = ConfigPage::encode_page(
                &meta,
                page_seqno,
                10,
                CommitPhase::Committed,
                Hash128::ZERO,
            )
            .expect("generated ArrayMeta encodes");
            let cp = SealedPage::open::<ConfigPage>(&encoded).expect("sealed ConfigPage opens");
            let decoded = cp
                .decode_and_verify(Some(&meta.array_guid))
                .expect("ConfigPage round-trip verifies");
            assert_eq!(decoded.meta, meta);
            let json = serde_json::to_vec(&meta).expect("ArrayMeta serializes to JSON");
            let from_json: ArrayMeta =
                serde_json::from_slice(&json).expect("ArrayMeta deserializes from JSON");
            assert_eq!(from_json, meta);

            let rs = structured::draw_valid_rebuild_state(&mut u);
            let rs_page = rs.encode_page();
            assert_eq!(RebuildState::decode_page(&rs_page), Some(rs));
        }
    }

    #[test]
    fn ab_pair_corrupt_higher_epoch_fallback_invariants_hold() {
        let dev_len = 6 * PAGE;
        let base_hdr = IntentHeaderPage {
            magic: FORMAT_MAGIC,
            format_version: FORMAT_VERSION.into(),
            role: PageRole::IntentHeader as u8,
            clean_shutdown: 1,
            reserved: 0u16.into(),
            array_guid: DEFAULT_UUID,
            epoch: 5u64.into(),
            region_count: 64u64.into(),
            region_size: 16384u64.into(),
            parity_epoch: 3u64.into(),
            parity_part_uuid: [0x55; 16],
            reserved_tail: [0u8; 4000],
        };
        let bm = IntentBitmapPage::new(DEFAULT_UUID, 5, &[0u8; 8]);

        // Sweep across 0..64 input bytes so every corruption mode (0..=10) fires.
        for seed_b in 0..64u8 {
            let input = [seed_b, 7, 13, 19, 23];
            let mut u = Unstructured::new(&input);
            let corrupt_b =
                structured::draw_corrupt_higher_epoch_intent_header(&mut u, &base_hdr, 99, dev_len);
            structured::assert_intent_ab_corrupt_higher_epoch_fallback(
                &base_hdr, &corrupt_b, &bm, dev_len,
            );
        }

        // Sweep across 0..64 input bytes so every corruption mode (0..=8) fires.
        let meta = sample_meta();
        for seed_b in 0..64u8 {
            let input = [seed_b, 7, 13, 19, 23];
            let mut u = Unstructured::new(&input);
            let corrupt_b = structured::draw_corrupt_higher_epoch_config_page(&mut u, &meta, 9, 99);
            structured::assert_config_ab_corrupt_higher_epoch_fallback(
                &meta,
                3,
                5,
                CommitPhase::Committed,
                &corrupt_b,
            );
        }
    }
}
