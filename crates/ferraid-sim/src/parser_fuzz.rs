//! Pure, panic-free `&[u8]` parser fuzz entrypoints and deterministic
//! `ChaCha8Rng` parser fuzz driver.
//!
//! All six `fuzz_*_bytes` functions are designed for BOTH:
//! - Coverage-guided libFuzzer (`cargo-fuzz` targets in `/fuzz/`), and
//! - Host-native deterministic fuzzing via [`fuzz_parsers_one`].
//!
//! Determinism: `fuzz_parsers_one` uses strictly `ChaCha8Rng` via
//! [`crate::substream`]; zero wall clock, zero OS entropy, zero `SmallRng`.

use std::panic::{AssertUnwindSafe, catch_unwind};

use ferraid_core::array::{ArrayStats, DiskHealth};
use ferraid_core::blockdev::{AlignedBuf, BlockDev};
use ferraid_core::config_store::{CommitPhase, ConfigEnvelope, ConfigMirror, read_best};
use ferraid_core::disk::DiskMetrics;
use ferraid_core::disk_ref::DiskRef;
use ferraid_core::format::svp::{
    PAGE_SIZE, PAYLOAD_CAPACITY, PageRole, SVP_MAGIC, SVP_VERSION, TRAILER_LEN, open_page,
    read_page, seal_page,
};
use ferraid_core::intent::IntentLog;
use ferraid_core::meta::{
    ARRAY_META_FORMAT_VERSION, ArrayMeta, Guid, Hash128, MemberMeta, MemberRole, MemberState,
    MetadataMode, ParityScheme,
};
use ferraid_core::meta_region::{META_FORMAT_VERSION, MetaGeometry, MetaParams, probe_anchor};
use ferraid_proto::rpc::{
    ArrayEvent, ArrayState, ConfirmFlags, JobAction, LatencyHist, MemberStatus, MetadataStatus,
    PlanAction, RpcErrorCode, RpcRequest, RpcResponse, StatusInfo, VdevStatus, WireHeader,
    WireRequest, WireResponse,
};
use ferraid_proto::status::ArrayStatus;
use rand::Rng;
use rand_chacha::ChaCha8Rng;
use xxhash_rust::xxh3::{Xxh3, xxh3_128};

use crate::fuzz::Failure;
use crate::testkit::drive;
use crate::{SimDev, SimExecutor, SimHostStore, substream};

const PAGE: u64 = PAGE_SIZE as u64;
const DEFAULT_UUID: [u8; 16] = [0xAA; 16];

/// Aggregate counters produced by [`fuzz_parsers_one`].
#[derive(Debug, Default, Clone, Copy)]
pub struct ParserFuzzSummary {
    pub svp_inputs: u64,
    pub anchor_inputs: u64,
    pub intent_log_inputs: u64,
    pub array_meta_inputs: u64,
    pub rpc_json_inputs: u64,
    pub config_slot_inputs: u64,
    pub total_inputs: u64,
}

impl std::ops::AddAssign for ParserFuzzSummary {
    fn add_assign(&mut self, rhs: Self) {
        self.svp_inputs += rhs.svp_inputs;
        self.anchor_inputs += rhs.anchor_inputs;
        self.intent_log_inputs += rhs.intent_log_inputs;
        self.array_meta_inputs += rhs.array_meta_inputs;
        self.rpc_json_inputs += rhs.rpc_json_inputs;
        self.config_slot_inputs += rhs.config_slot_inputs;
        self.total_inputs += rhs.total_inputs;
    }
}

fn stamp_svp_trailer(page: &mut [u8]) {
    assert_eq!(page.len(), PAGE_SIZE);
    let mut h = Xxh3::new();
    h.update(&page[..PAGE_SIZE - TRAILER_LEN]);
    h.update(&[0u8; TRAILER_LEN]);
    page[PAGE_SIZE - TRAILER_LEN..].copy_from_slice(&h.digest128().to_le_bytes());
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
    let mut b = [0u8; 32];
    for (i, byte) in b.iter_mut().enumerate() {
        *byte = seed.wrapping_add(i as u8);
    }
    Guid(b)
}

fn sample_geom() -> MetaGeometry {
    MetaGeometry::for_data(
        5 * PAGE,
        MetaParams {
            config_slot_bytes: 2 * PAGE,
        },
    )
    .expect("valid sample geom")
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

/// Fuzz target 1: `svp::read_page` and `svp::open_page` on raw bytes AND
/// 4096-byte pages stamped with valid SVP checksum trailers derived from `data`.
pub fn fuzz_svp_page_bytes(data: &[u8]) {
    let roles = [
        PageRole::IntentLog,
        PageRole::IntentBitmap,
        PageRole::MetaAnchor,
        PageRole::ConfigHeader,
    ];

    // 1. Raw arbitrary-length slice.
    let _ = read_page(data);
    for &role in &roles {
        let _ = open_page(role, &DEFAULT_UUID, data);
    }

    // 2. 4096-byte page carrying raw `data` prefix with valid XXH3-128 trailer.
    let mut page = [0u8; PAGE_SIZE];
    let take = data.len().min(PAGE_SIZE);
    page[..take].copy_from_slice(&data[..take]);
    stamp_svp_trailer(&mut page);
    if let Ok((hdr, payload)) = read_page(&page) {
        assert!(payload.len() <= PAYLOAD_CAPACITY);
        for &role in &roles {
            let _ = open_page(role, &hdr.uuid, &page);
            let _ = open_page(role, &DEFAULT_UUID, &page);
        }
    }

    // 3. Valid magic + version + stamped trailer so header/payload bounds are
    //    always exercised on arbitrary input.
    page[0..8].copy_from_slice(&SVP_MAGIC.to_le_bytes());
    page[8..10].copy_from_slice(&SVP_VERSION.to_le_bytes());
    stamp_svp_trailer(&mut page);
    if let Ok((hdr, payload)) = read_page(&page) {
        assert!(payload.len() <= PAYLOAD_CAPACITY);
        for &role in &roles {
            let _ = open_page(role, &hdr.uuid, &page);
        }
    }

    // 4. Seal/open round-trip when `data` fits in payload capacity.
    if data.len() <= PAYLOAD_CAPACITY {
        let role = roles[data.first().copied().unwrap_or(0) as usize % roles.len()];
        let mut sealed = [0u8; PAGE_SIZE];
        seal_page(role, &DEFAULT_UUID, 1, data, &mut sealed).expect("fits in payload");
        let (epoch, got) = open_page(role, &DEFAULT_UUID, &sealed).expect("valid seal round-trip");
        assert_eq!(epoch, 1);
        assert_eq!(got, data);
    }
}

/// Fuzz target 2: `probe_anchor` on raw bytes AND a valid-SVP-trailer
/// `MetaAnchor` page carrying arbitrary `data` payload, verifying
/// `MetaGeometry::from_parts` safety whenever an anchor decodes.
pub fn fuzz_anchor_bytes(data: &[u8]) {
    let mut ex = SimExecutor::from_seed(0xA4C0_0001);

    // 1. Sub-page device check when input is shorter than a page.
    if data.len() < PAGE_SIZE {
        let aligned_len = ((data.len() as u64) / 512) * 512;
        let sub_dev = SimDev::new(aligned_len, substream(aligned_len, "anchor-sub"));
        if aligned_len > 0 {
            let mut buf = AlignedBuf::new(aligned_len as usize);
            buf.as_mut_slice()
                .copy_from_slice(&data[..aligned_len as usize]);
            let d = sub_dev.clone();
            drive(&mut ex, async move {
                let _ = d.write_at(0, &buf).await;
                let _ = d.flush().await;
            });
        }
        let d = sub_dev.clone();
        let _ = drive(&mut ex, async move { probe_anchor(&d).await });
    }

    // 2. Raw full-page bytes at the end of a 1-page device.
    let dev = SimDev::new(PAGE, substream(0x11, "anchor-raw"));
    let mut raw_page = [0u8; PAGE_SIZE];
    let take = data.len().min(PAGE_SIZE);
    raw_page[..take].copy_from_slice(&data[..take]);
    {
        let d = dev.clone();
        drive(&mut ex, async move {
            write_page_durable(&d, 0, &raw_page).await
        });
    }
    if let Ok(Some(anchor)) = drive(&mut ex, {
        let d = dev.clone();
        async move { probe_anchor(&d).await }
    }) {
        let _ = MetaGeometry::from_parts(PAGE, anchor.meta_len, anchor.config_slot_bytes);
        let _ =
            MetaGeometry::from_parts(anchor.meta_len, anchor.meta_len, anchor.config_slot_bytes);
    }

    // 3. Valid-SVP-trailer `MetaAnchor` page carrying `data` as payload.
    let payload = &data[..data.len().min(PAYLOAD_CAPACITY)];
    let mut svp_uuid = DEFAULT_UUID;
    if payload.len() >= 16 {
        svp_uuid.copy_from_slice(&payload[0..16]);
    }
    let mut sealed = [0u8; PAGE_SIZE];
    seal_page(PageRole::MetaAnchor, &svp_uuid, 1, payload, &mut sealed)
        .expect("payload capped at PAYLOAD_CAPACITY");
    {
        let d = dev.clone();
        drive(
            &mut ex,
            async move { write_page_durable(&d, 0, &sealed).await },
        );
    }
    if let Ok(Some(anchor)) = drive(&mut ex, {
        let d = dev.clone();
        async move { probe_anchor(&d).await }
    }) {
        let _ = MetaGeometry::from_parts(PAGE, anchor.meta_len, anchor.config_slot_bytes);
        if let Ok(geom) =
            MetaGeometry::from_parts(anchor.meta_len, anchor.meta_len, anchor.config_slot_bytes)
        {
            let _ = geom.check_for_mode(MetadataMode::Gpt);
        }
    }
}

/// Fuzz target 3: `IntentLog::open` on a small `SimDev` populated with raw AND
/// SVP-sealed header + bitmap pages derived from `data`.
pub fn fuzz_intent_log_bytes(data: &[u8]) {
    const WIN_PAGES: usize = 6;
    const WIN_LEN: u64 = (WIN_PAGES as u64) * PAGE;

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

    // 2. Valid-SVP-sealed header + bitmap pages derived from `data`.
    let mut svp_uuid = DEFAULT_UUID;
    if data.len() >= 16 {
        svp_uuid.copy_from_slice(&data[0..16]);
    }
    let mut hdr_payload = [0u8; 41];
    let h_take = data.len().min(41);
    hdr_payload[..h_take].copy_from_slice(&data[..h_take]);
    hdr_payload[0..16].copy_from_slice(&svp_uuid);

    let mut p0 = [0u8; PAGE_SIZE];
    let raw_hdr_slice = &data[..data.len().min(PAYLOAD_CAPACITY)];
    // Seal slot A with exact 41-byte derived header and slot B with raw length.
    seal_page(PageRole::IntentLog, &svp_uuid, 2, &hdr_payload, &mut p0).unwrap();
    let mut p1 = [0u8; PAGE_SIZE];
    seal_page(PageRole::IntentLog, &svp_uuid, 1, raw_hdr_slice, &mut p1).unwrap();

    let bm_start = 41.min(data.len());
    let bm_end = (bm_start + PAYLOAD_CAPACITY).min(data.len());
    let mut p2 = [0u8; PAGE_SIZE];
    seal_page(
        PageRole::IntentBitmap,
        &svp_uuid,
        3,
        &data[bm_start..bm_end],
        &mut p2,
    )
    .unwrap();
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

/// Fuzz target 4: `ArrayMeta` JSON deserialization + `validate()` +
/// `ConfigEnvelope::verify_detailed()`.
pub fn fuzz_array_meta_bytes(data: &[u8]) {
    if let Ok(meta) = serde_json::from_slice::<ArrayMeta>(data) {
        if meta.validate().is_ok() {
            let _ = meta.to_layout();
            for m in &meta.members {
                if let Some(g) = m.tail_geom {
                    let _ = g.check_for_mode(meta.metadata_mode);
                }
                let _ = m.effective_usable();
            }
        }
        if let Ok(s) = std::str::from_utf8(data) {
            let _ = meta.resolve_member_spec(s);
        }
    }
    if let Ok(env) = serde_json::from_slice::<ConfigEnvelope>(data) {
        let _ = env.verify_detailed();
    }
    if let Ok(s) = std::str::from_utf8(data) {
        let _ = Guid::parse(s);
        let _ = Hash128::parse(s);
    }
}

/// Fuzz target 5: JSON deserialization of control-plane RPC wire envelopes
/// (`WireHeader`, `WireRequest`, `WireResponse`, `RpcRequest`, `RpcResponse`, `ArrayEvent`).
pub fn fuzz_rpc_json_bytes(data: &[u8]) {
    let _ = serde_json::from_slice::<WireHeader>(data);
    let _ = serde_json::from_slice::<WireRequest>(data);
    let _ = serde_json::from_slice::<WireResponse>(data);
    let _ = serde_json::from_slice::<RpcRequest>(data);
    let _ = serde_json::from_slice::<RpcResponse>(data);
    let _ = serde_json::from_slice::<ArrayEvent>(data);
}

fn build_cfg_hdr_payload(
    guid: &Guid,
    seqno: u64,
    blob_len: u64,
    blob_hash: u128,
    parent_hash: u128,
    phase: u8,
) -> [u8; 96] {
    let mut b = [0u8; 96];
    b[0..32].copy_from_slice(&guid.0);
    b[32..40].copy_from_slice(&seqno.to_le_bytes());
    b[40..48].copy_from_slice(&blob_len.to_le_bytes());
    b[48..64].copy_from_slice(&blob_hash.to_le_bytes());
    b[64..80].copy_from_slice(&parent_hash.to_le_bytes());
    b[80] = phase;
    b
}

/// Fuzz target 6: `read_best` and `ConfigMirror::read_agree` over 2 `SimDev`
/// disks + 1 `SimHostStore` populated with raw AND valid-SVP/valid-XXH3
/// config slot bytes derived from `data`.
pub fn fuzz_config_slots_bytes(data: &[u8]) {
    let mut ex = SimExecutor::from_seed(0xC06F_0001);
    let g = sample_geom();
    let baseline = sample_meta();
    let baseline_guid = baseline.array_guid;

    let d0 = SimDev::new(5 * PAGE, substream(0x31, "cfg-slot-d0"));
    let d1 = SimDev::new(5 * PAGE, substream(0x32, "cfg-slot-d1"));
    let host = SimHostStore::new(substream(0x33, "cfg-slot-host"));

    // 1. Raw slot bytes across both disks + optional host JSON envelope.
    for p in 0..4usize {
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
        drive(&mut ex, async move {
            write_page_durable(&d0c, (p as u64) * PAGE, &p0).await;
            write_page_durable(&d1c, (p as u64) * PAGE, &p1).await;
        });
    }
    if let Ok(env) = serde_json::from_slice::<ConfigEnvelope>(data) {
        host.set_durable_committed(Some(env));
    }
    drive(&mut ex, {
        let d0c = d0.clone();
        let d1c = d1.clone();
        let hc = host.clone();
        async move {
            let _ = read_best(&d0c, &g, None).await;
            let _ = read_best(&d1c, &g, Some(&baseline_guid)).await;
            let _ = ConfigMirror::read_agree(vec![(d0c, g), (d1c, g)], vec![hc], None).await;
        }
    });

    // 2. Valid-SVP + valid-XXH3-header config slot bytes derived from `data`.
    let blob = &data[..data.len().min(PAGE_SIZE)];
    let parsed_meta = serde_json::from_slice::<ArrayMeta>(blob).ok();
    let hdr_guid = parsed_meta
        .as_ref()
        .map(|m| m.array_guid)
        .unwrap_or(baseline_guid);
    let seqno = le_u64_padded(data, 0, 1);
    let epoch = le_u64_padded(data, 8, 1);
    let phase = data.get(16).copied().unwrap_or(1) & 1;

    let hdr_payload = build_cfg_hdr_payload(
        &hdr_guid,
        seqno,
        blob.len() as u64,
        xxh3_128(blob),
        0,
        phase,
    );
    let mut hdr_page = [0u8; PAGE_SIZE];
    seal_page(
        PageRole::ConfigHeader,
        &hdr_guid.uuid16(),
        epoch,
        &hdr_payload,
        &mut hdr_page,
    )
    .expect("96-byte header fits");
    let mut blob_page = [0u8; PAGE_SIZE];
    blob_page[..blob.len()].copy_from_slice(blob);

    // Also seal a hostile ConfigHeader on d1 slot 0 using raw `data` header bytes.
    let raw_hdr_slice = &data[..data.len().min(96)];
    let mut d1_hdr_page = [0u8; PAGE_SIZE];
    seal_page(
        PageRole::ConfigHeader,
        &hdr_guid.uuid16(),
        epoch.wrapping_add(1),
        raw_hdr_slice,
        &mut d1_hdr_page,
    )
    .expect("96 bytes fits");

    if let Some(ref m) = parsed_meta
        && m.validate().is_ok()
        && let Ok(env) = ConfigEnvelope::new(
            seqno.max(1),
            epoch.max(1),
            CommitPhase::Committed,
            Hash128::ZERO,
            m.clone(),
        )
    {
        host.set_durable_committed(Some(env));
    }

    drive(&mut ex, {
        let d0c = d0.clone();
        let d1c = d1.clone();
        let hc = host.clone();
        async move {
            write_page_durable(&d0c, 0, &hdr_page).await;
            write_page_durable(&d0c, PAGE, &blob_page).await;
            write_page_durable(&d1c, 0, &d1_hdr_page).await;
            write_page_durable(&d1c, PAGE, &blob_page).await;

            let _ = read_best(&d0c, &g, Some(&hdr_guid)).await;
            let _ = read_best(&d0c, &g, None).await;
            let _ = read_best(&d1c, &g, Some(&hdr_guid)).await;
            let _ =
                ConfigMirror::read_agree(vec![(d0c, g), (d1c, g)], vec![hc], Some(&hdr_guid)).await;
        }
    });
}

/// Deterministic structure-unaware byte mutator (bit flips, overwrites,
/// truncations, trailing garbage, invalid UTF-8, extreme integer tokens).
fn mutate_bytes(base: &[u8], rng: &mut ChaCha8Rng) -> Vec<u8> {
    let mut out = base.to_vec();
    let ops = rng.random_range(1..=4usize);
    for _ in 0..ops {
        let mode: u8 = rng.random_range(0..7);
        match mode {
            0 if !out.is_empty() => {
                let idx = rng.random_range(0..out.len());
                let bit = rng.random_range(0..8u32);
                out[idx] ^= 1u8 << bit;
            }
            1 if !out.is_empty() => {
                let start = rng.random_range(0..out.len());
                let max_len = (out.len() - start).min(64);
                let len = rng.random_range(1..=max_len);
                for b in &mut out[start..start + len] {
                    *b = rng.random();
                }
            }
            2 if !out.is_empty() => {
                let new_len = rng.random_range(0..out.len());
                out.truncate(new_len);
            }
            3 => {
                let extra = rng.random_range(1..=64usize);
                for _ in 0..extra {
                    out.push(rng.random());
                }
            }
            4 if !out.is_empty() => {
                const BAD_UTF8: &[u8] = &[0xFF, 0xFE, 0xC0, 0xAF, 0xED, 0xA0, 0x80, 0x80, 0x00];
                let idx = rng.random_range(0..out.len());
                out[idx] = BAD_UTF8[rng.random_range(0..BAD_UTF8.len())];
            }
            5 if out.len() > 4 => {
                const EXTREMES: &[&[u8]] = &[
                    b"18446744073709551615",
                    b"18446744073709551616",
                    b"9223372036854775808",
                    b"-1",
                    b"0",
                    b"1e309",
                ];
                let pos = rng.random_range(0..out.len());
                let tok = EXTREMES[rng.random_range(0..EXTREMES.len())];
                out.splice(pos..pos, tok.iter().copied());
            }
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
            action: PlanAction::DiskFail { disk: "d0".into() },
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

/// Run one seeded deterministic parser fuzz iteration across all 6 entrypoints,
/// generating both structured/mutated images and raw byte slices via
/// `ChaCha8Rng`.
pub fn fuzz_parsers_one(seed: u64, rounds_per_parser: usize) -> Result<ParserFuzzSummary, Failure> {
    let mut rng = substream(seed, "parser-fuzz");
    let mut summary = ParserFuzzSummary::default();

    let mut valid_svp = vec![0u8; PAGE_SIZE];
    seal_page(
        PageRole::ConfigHeader,
        &DEFAULT_UUID,
        7,
        b"hello-ferraid",
        &mut valid_svp,
    )
    .expect("seal valid svp");

    let meta = sample_meta();
    let valid_meta_json = serde_json::to_vec(&meta).expect("serialize sample meta");
    let valid_env_json = serde_json::to_vec(
        &ConfigEnvelope::new(1, 1, CommitPhase::Committed, Hash128::ZERO, meta.clone())
            .expect("seal envelope"),
    )
    .expect("serialize sample envelope");
    let rpc_samples = sample_rpc_payloads();

    let mut valid_anchor = vec![0u8; 96];
    valid_anchor[0..32].copy_from_slice(&meta.array_guid.0);
    valid_anchor[32..64].copy_from_slice(&sample_guid(0x11).0);
    valid_anchor[64..72].copy_from_slice(&(5 * PAGE).to_le_bytes());
    valid_anchor[72] = 0;
    valid_anchor[76..80].copy_from_slice(&META_FORMAT_VERSION.to_le_bytes());
    valid_anchor[80..88].copy_from_slice(&(2 * PAGE).to_le_bytes());

    let mut valid_intent_hdr = vec![0u8; 41];
    valid_intent_hdr[0..16].copy_from_slice(&DEFAULT_UUID);
    valid_intent_hdr[16..24].copy_from_slice(&64u64.to_le_bytes());
    valid_intent_hdr[24..32].copy_from_slice(&4096u64.to_le_bytes());
    valid_intent_hdr[32] = 1;

    for round in 0..rounds_per_parser {
        // 1. SVP page
        let svp_buf = match round % 3 {
            0 => mutate_bytes(&valid_svp, &mut rng),
            1 => {
                let len = rng.random_range(0..=PAGE_SIZE + 128);
                let mut v = vec![0u8; len];
                rng.fill(v.as_mut_slice());
                v
            }
            _ => {
                let mut p = valid_svp.clone();
                let split = rng.random_range(1..PAGE_SIZE);
                rng.fill(&mut p[split..]);
                p
            }
        };
        run_guarded(seed, "svp_page", round, || fuzz_svp_page_bytes(&svp_buf))?;
        summary.svp_inputs += 1;
        summary.total_inputs += 1;

        // 2. Anchor
        let anchor_buf = match round % 3 {
            0 => mutate_bytes(&valid_anchor, &mut rng),
            1 => {
                let mut a = valid_anchor.clone();
                let extreme = match round % 4 {
                    0 => 0u64,
                    1 => u64::MAX - 4095,
                    2 => u64::MAX,
                    _ => rng.random(),
                };
                a[64..72].copy_from_slice(&extreme.to_le_bytes());
                a
            }
            _ => {
                let len = rng.random_range(0..=PAGE_SIZE);
                let mut v = vec![0u8; len];
                rng.fill(v.as_mut_slice());
                v
            }
        };
        run_guarded(seed, "anchor", round, || fuzz_anchor_bytes(&anchor_buf))?;
        summary.anchor_inputs += 1;
        summary.total_inputs += 1;

        // 3. IntentLog
        let intent_buf = match round % 3 {
            0 => {
                let mut v = valid_intent_hdr.clone();
                let rc: u64 = match round % 5 {
                    0 => 0,
                    1 => 64_256,
                    2 => 64_257,
                    3 => u64::MAX,
                    _ => rng.random(),
                };
                let rs: u64 = if round % 4 == 0 { 0 } else { rng.random() };
                v[16..24].copy_from_slice(&rc.to_le_bytes());
                v[24..32].copy_from_slice(&rs.to_le_bytes());
                let extra = rng.random_range(0..=256usize);
                v.resize(41 + extra, 0);
                rng.fill(&mut v[41..]);
                v
            }
            1 => mutate_bytes(&valid_intent_hdr, &mut rng),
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

        // 4. ArrayMeta & ConfigEnvelope JSON
        let meta_buf = match round % 4 {
            0 => mutate_bytes(&valid_meta_json, &mut rng),
            1 => mutate_bytes(&valid_env_json, &mut rng),
            2 => {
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

        // 5. RPC JSON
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

        // 6. Config slots
        let slot_buf = match round % 3 {
            0 => mutate_bytes(&valid_meta_json, &mut rng),
            1 => mutate_bytes(&valid_env_json, &mut rng),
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
