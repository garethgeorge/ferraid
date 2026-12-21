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
    catch_unwind(AssertUnwindSafe(f)).map_err(|_| Failure {
        seed,
        context: format!("parser '{parser}' panicked at round {round}"),
    })
}

fn sample_rpc_payloads() -> Vec<Vec<u8>> {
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
            config_placement: ConfigPlacement::All,
            metadata: MetadataStatus::default(),
            read_only: false,
            intent_degraded: false,
            intent_degraded_members: Vec::new(),
            warnings: Vec::new(),
        },
        disk_os: Vec::new(),
        vdevs: vec![VdevStatus {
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
