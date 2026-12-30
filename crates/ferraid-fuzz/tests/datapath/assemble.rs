use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};

use arbitrary::Unstructured;
use ferraid_core::format::config_page::{
    CONFIG_MIN_BYTES, CONFIG_SLOT_BYTES, DecodedConfigPage, canonical_meta_hash,
};
use ferraid_core::meta::{
    ARRAY_META_FORMAT_VERSION, ArrayMeta, ConfigPlacement, DEFAULT_IO_ALIGN, Guid, Hash128,
    MemberMeta, MemberState, MetaPartUuid, PayloadPartUuid, PoolGuid, PoolName,
};
use ferraid_core::parity::{DataSlot, ParityKind};
use ferraid_datapath::disk::assemble::{OpenPoolOptions, open_offline_pool};
use ferraid_datapath::disk::gpt::{
    FERRAID_META_TYPE_GUID_BYTES, FERRAID_PARITY_TYPE_GUID_BYTES, GptPartition,
    LINUX_FILESYSTEM_TYPE_GUID_BYTES, write_gpt_to_slice,
};
use ferraid_datapath::disk::host_config::CONFIG_IMG_FILENAME;
use ferraid_datapath::disk::probe::{ScanConfig, probe_pools};
use ferraid_datapath::disk::select::{SelectPoolOptions, select_pool};

const LBS: u64 = 512;
const TOTAL_LBAS: u64 = 2176; // 1088 KiB (40-LBA header + 16-LBA payload + 2048-LBA 1 MiB meta + backup GPT)
const DISK_BYTES: usize = (TOTAL_LBAS * LBS) as usize;
const PAYLOAD_FIRST_LBA: u64 = 40;
const PAYLOAD_LAST_LBA: u64 = 55; // 16 LBAs = 8 KiB
const PAYLOAD_BYTES: u64 = (PAYLOAD_LAST_LBA - PAYLOAD_FIRST_LBA + 1) * LBS;
const META_FIRST_LBA: u64 = 64;
const META_LAST_LBA: u64 = META_FIRST_LBA + (CONFIG_MIN_BYTES / LBS) - 1; // 2048 LBAs = 1 MiB
const META_OFF: usize = (META_FIRST_LBA * LBS) as usize;

pub struct AssembleScratch {
    _base: tempfile::TempDir,
    scan_dir: PathBuf,
    scan_dir_rev: PathBuf,
    host_dir: PathBuf,
}

impl AssembleScratch {
    pub fn new() -> Self {
        let base = tempfile::Builder::new()
            .prefix("ferraid-fuzz-asm-")
            .tempdir()
            .expect("create assemble scratch tempdir");
        let scan_dir = base.path().join("scan");
        let scan_dir_rev = base.path().join("scan_rev");
        let host_dir = base.path().join("host");
        fs::create_dir_all(&scan_dir).expect("create scan dir");
        fs::create_dir_all(&scan_dir_rev).expect("create rev scan dir");
        fs::create_dir_all(&host_dir).expect("create host dir");
        Self {
            _base: base,
            scan_dir,
            scan_dir_rev,
            host_dir,
        }
    }
}

fn non_zero_guid(mut b: [u8; 16], fallback: u8) -> Guid {
    if b == [0u8; 16] {
        b[0] = fallback;
    }
    Guid(b)
}

fn make_member_guid(tag: u8, idx: u8) -> Guid {
    let mut b = [0u8; 16];
    b[0] = tag;
    b[1] = idx;
    b[15] = idx.wrapping_add(1);
    Guid(b)
}

fn encode_ab_config(meta: &ArrayMeta, seq_a: u64, seq_b: u64) -> Vec<u8> {
    let mut buf = vec![0u8; CONFIG_MIN_BYTES as usize];
    let mut hash_a = Hash128::ZERO;
    if seq_a > 0
        && let Ok(slot_a) = DecodedConfigPage::encode_slot(meta, seq_a, 1, Hash128::ZERO)
    {
        buf[..slot_a.len()].copy_from_slice(slot_a.as_slice());
        hash_a = canonical_meta_hash(meta).unwrap_or(Hash128::ZERO);
    }
    let parent_b = if seq_a > 0 && seq_b == seq_a.saturating_add(1) {
        hash_a
    } else {
        Hash128::ZERO
    };
    if seq_b > 0
        && let Ok(slot_b) = DecodedConfigPage::encode_slot(meta, seq_b, 2, parent_b)
    {
        let off = CONFIG_SLOT_BYTES as usize;
        buf[off..off + slot_b.len()].copy_from_slice(slot_b.as_slice());
    }
    buf
}

fn reset_dir(dir: &Path) {
    if let Ok(entries) = fs::read_dir(dir) {
        for e in entries.flatten() {
            let p = e.path();
            if p.is_dir() {
                let _ = fs::remove_dir_all(&p);
            } else {
                let _ = fs::remove_file(&p);
            }
        }
    }
}

fn assert_no_misbind(pool: &ferraid_datapath::disk::assemble::OfflinePool) {
    let mut seen_payloads = BTreeSet::new();
    for (&k, od) in &pool.disks {
        assert_eq!(od.member.part_uuid.as_guid(), k);
        assert!(
            pool.meta.member(od.member.part_uuid).is_some(),
            "bound disk {k} missing from pool.meta.members"
        );
        assert!(
            seen_payloads.insert(od.member.part_uuid),
            "duplicate PayloadPartUuid bound: {}",
            od.member.part_uuid
        );
    }
}

pub fn fuzz_assemble_bytes(sc: &AssembleScratch, data: &[u8]) {
    let _ = fuzz_assemble_bytes_inner(sc, data);
}

pub fn fuzz_assemble_bytes_opens_pool(sc: &AssembleScratch, data: &[u8]) -> bool {
    fuzz_assemble_bytes_inner(sc, data)
}

fn fuzz_assemble_bytes_inner(sc: &AssembleScratch, data: &[u8]) -> bool {
    reset_dir(&sc.scan_dir);
    reset_dir(&sc.scan_dir_rev);
    reset_dir(&sc.host_dir);

    let mut u = Unstructured::new(data);
    let raw_mode = u.int_in_range(0..=3u8).unwrap_or(0) == 0;
    let read_only = u.arbitrary().unwrap_or(true);
    let mut paths = Vec::new();

    if raw_mode {
        // 1. Raw arbitrary byte images (<= 128 KiB each, up to 3 files).
        let n_files = u.int_in_range(0..=3usize).unwrap_or(0);
        for i in 0..n_files {
            let take = u.int_in_range(0..=u.len().min(DISK_BYTES)).unwrap_or(0);
            let bytes = u.bytes(take).unwrap_or(&[]);
            let p = sc.scan_dir.join(format!("raw{i}.img"));
            fs::write(&p, bytes).expect("write raw img");
            paths.push(p);
        }
    } else {
        // 2. Structured-then-mutated GPT disks with ConfigPage P2, duplicate
        //    part_uuids, foreign GUIDs, stale P2 spares, and host/disk mismatches.
        let pool_guid = PoolGuid::try_new(non_zero_guid(u.arbitrary().unwrap_or([0xA1; 16]), 0xA1))
            .expect("non-zero pool guid");
        let mut fg_bytes = *non_zero_guid(u.arbitrary().unwrap_or([0xB2; 16]), 0xB2).as_bytes();
        if fg_bytes == *pool_guid.as_bytes() {
            fg_bytes[0] ^= 0xFF;
            if fg_bytes == [0u8; 16] {
                fg_bytes[1] = 1;
            }
        }
        let foreign_guid = PoolGuid::try_new(Guid(fg_bytes)).expect("non-zero foreign guid");

        let d0_pu = PayloadPartUuid::try_new(make_member_guid(0xD0, 0)).unwrap();
        let d1_pu = PayloadPartUuid::try_new(make_member_guid(0xD0, 1)).unwrap();
        let p0_pu = PayloadPartUuid::try_new(make_member_guid(0xE0, 0)).unwrap();
        let d0_mu = MetaPartUuid::try_new(make_member_guid(0xF0, 0)).unwrap();
        let d1_mu = MetaPartUuid::try_new(make_member_guid(0xF0, 1)).unwrap();
        let p0_mu = MetaPartUuid::try_new(make_member_guid(0xF1, 0)).unwrap();

        let p0_state = if u.arbitrary().unwrap_or(false) {
            MemberState::Failed
        } else {
            MemberState::Ok
        };
        let meta = ArrayMeta {
            format_version: ARRAY_META_FORMAT_VERSION,
            config_placement: ConfigPlacement::OnDisk,
            array_guid: pool_guid,
            array_name: PoolName::new("fuzzpool").unwrap(),
            region_size: 4096,
            io_align: DEFAULT_IO_ALIGN,
            members: vec![
                MemberMeta::new_data(
                    d0_pu,
                    DataSlot::new(0).unwrap(),
                    MemberState::Ok,
                    PAYLOAD_BYTES,
                    Some(d0_mu),
                ),
                MemberMeta::new_data(
                    d1_pu,
                    DataSlot::new(1).unwrap(),
                    MemberState::Ok,
                    PAYLOAD_BYTES,
                    Some(d1_mu),
                ),
                MemberMeta::new_parity(
                    p0_pu,
                    ParityKind::P,
                    p0_state,
                    PAYLOAD_BYTES,
                    0,
                    Some(p0_mu),
                    None,
                ),
            ],
        };
        let mut foreign_meta = meta.clone();
        foreign_meta.array_guid = foreign_guid;
        foreign_meta.array_name = PoolName::new("foreign").unwrap();

        let specs = [
            (
                "d0.img",
                d0_pu.as_guid(),
                d0_mu.as_guid(),
                LINUX_FILESYSTEM_TYPE_GUID_BYTES,
            ),
            (
                "d1.img",
                d1_pu.as_guid(),
                d1_mu.as_guid(),
                LINUX_FILESYSTEM_TYPE_GUID_BYTES,
            ),
            (
                "p0.img",
                p0_pu.as_guid(),
                p0_mu.as_guid(),
                FERRAID_PARITY_TYPE_GUID_BYTES,
            ),
        ];

        let dup_d1_to_d0 = u.arbitrary().unwrap_or(false);
        let add_stale_spare = u.arbitrary().unwrap_or(false);
        let write_host = u.arbitrary().unwrap_or(true);
        let base_seq = u.int_in_range(1..=10u64).unwrap_or(1);

        for (idx, (fname, mut pay_g, meta_g, pay_type)) in specs.into_iter().enumerate() {
            if u.int_in_range(0..=5u8).unwrap_or(1) == 0 {
                continue; // omit disk
            }
            if idx == 1 && dup_d1_to_d0 {
                pay_g = d0_pu.as_guid();
            }
            let mut img = vec![0u8; DISK_BYTES];
            let disk_guid = non_zero_guid(u.arbitrary().unwrap_or([idx as u8 + 1; 16]), 0x33);
            let parts = [
                GptPartition {
                    part_num: 1,
                    type_guid: pay_type,
                    part_uuid: *pay_g.as_bytes(),
                    first_lba: PAYLOAD_FIRST_LBA,
                    last_lba: PAYLOAD_LAST_LBA,
                    attributes: 0,
                    name: format!("pay-{idx}"),
                },
                GptPartition {
                    part_num: 2,
                    type_guid: FERRAID_META_TYPE_GUID_BYTES,
                    part_uuid: *meta_g.as_bytes(),
                    first_lba: META_FIRST_LBA,
                    last_lba: META_LAST_LBA,
                    attributes: 0,
                    name: format!("meta-{idx}"),
                },
            ];
            let _ = write_gpt_to_slice(&mut img, LBS, *disk_guid.as_bytes(), &parts);

            let use_foreign = u.int_in_range(0..=7u8).unwrap_or(0) == 0;
            let seq_off = u.int_in_range(0..=2u64).unwrap_or(0);
            let doc = if use_foreign { &foreign_meta } else { &meta };
            let cfg = encode_ab_config(doc, base_seq, base_seq + seq_off);
            img[META_OFF..META_OFF + cfg.len()].copy_from_slice(&cfg);

            // Optional byte mutation anywhere in the disk image.
            if u.int_in_range(0..=2u8).unwrap_or(0) == 0 {
                let off = u.int_in_range(0..=(DISK_BYTES - 1)).unwrap_or(0);
                img[off] ^= u.arbitrary().unwrap_or(0xFF);
            }

            let p = sc.scan_dir.join(fname);
            fs::write(&p, &img).expect("write gpt img");
            paths.push(p);
        }

        if add_stale_spare {
            let mut img = vec![0u8; DISK_BYTES];
            let sp_pu = make_member_guid(0xD9, 9);
            let sp_mu = make_member_guid(0xF9, 9);
            let parts = [
                GptPartition {
                    part_num: 1,
                    type_guid: LINUX_FILESYSTEM_TYPE_GUID_BYTES,
                    part_uuid: *sp_pu.as_bytes(),
                    first_lba: PAYLOAD_FIRST_LBA,
                    last_lba: PAYLOAD_LAST_LBA,
                    attributes: 0,
                    name: "spare-pay".into(),
                },
                GptPartition {
                    part_num: 2,
                    type_guid: FERRAID_META_TYPE_GUID_BYTES,
                    part_uuid: *sp_mu.as_bytes(),
                    first_lba: META_FIRST_LBA,
                    last_lba: META_LAST_LBA,
                    attributes: 0,
                    name: "spare-meta".into(),
                },
            ];
            let _ = write_gpt_to_slice(&mut img, LBS, [0x77; 16], &parts);
            let cfg = encode_ab_config(&meta, base_seq.saturating_sub(1), 0);
            img[META_OFF..META_OFF + cfg.len()].copy_from_slice(&cfg);
            let p = sc.scan_dir.join("spare.img");
            fs::write(&p, &img).expect("write spare img");
            paths.push(p);
        }

        let host_seq_a = u.int_in_range(0..=12u64).unwrap_or(base_seq);
        let host_seq_b = u.int_in_range(0..=12u64).unwrap_or(0);
        if write_host {
            let pdir = sc.host_dir.join(pool_guid.to_hex());
            fs::create_dir_all(&pdir).expect("create host pool dir");
            let mut cfg = encode_ab_config(&meta, host_seq_a, host_seq_b);
            if u.int_in_range(0..=4u8).unwrap_or(0) == 0 {
                let off = u.int_in_range(0..=(cfg.len() - 1)).unwrap_or(0);
                cfg[off] ^= 0xA5;
            }
            fs::write(pdir.join(CONFIG_IMG_FILENAME), cfg).expect("write host config");
        }
    }

    for (i, p) in paths.iter().rev().enumerate() {
        let _ = std::os::unix::fs::symlink(p, sc.scan_dir_rev.join(format!("rev_{i:02}.img")));
    }
    let scan_fwd = ScanConfig::only_dir(&sc.scan_dir);
    let scan_rev = ScanConfig::only_dir(&sc.scan_dir_rev);

    // 1. Order independence for probe_pools.
    let p_fwd = probe_pools(&scan_fwd);
    let p_rev = probe_pools(&scan_rev);
    if let (Ok(m_fwd), Ok(m_rev)) = (&p_fwd, &p_rev) {
        assert_eq!(
            m_fwd.len(),
            m_rev.len(),
            "probe_pools order-dependent count"
        );
        for (g, pool_fwd) in m_fwd {
            let pool_rev = m_rev.get(g).expect("probe_pools missing guid in rev scan");
            assert_eq!(
                pool_fwd.seqno, pool_rev.seqno,
                "probe_pools order-dependent seqno"
            );
            assert_eq!(
                pool_fwd.meta, pool_rev.meta,
                "probe_pools order-dependent meta"
            );
        }
    }

    // 2. select_pool must never panic.
    let sel_opts = SelectPoolOptions {
        scan: scan_fwd.clone(),
        host_config_dir: Some(sc.host_dir.clone()),
        include_host_configs: true,
    };
    let _ = select_pool("fuzzpool", &sel_opts);

    // 3. open_offline_pool differential check (forward vs reversed scan dir order).
    let make_opts = |scan: ScanConfig| {
        let mut opts = OpenPoolOptions::for_pool("fuzzpool");
        opts.scan = scan;
        opts.allow_foreign = true;
        opts.read_only = read_only;
        opts.host_config_dir = Some(sc.host_dir.clone());
        opts
    };
    let summary_fwd = open_offline_pool(&make_opts(scan_fwd)).ok().map(|p| {
        assert_no_misbind(&p);
        (p.meta.array_guid, p.seqno, p.meta.clone())
    });
    let summary_rev = open_offline_pool(&make_opts(scan_rev)).ok().map(|p| {
        assert_no_misbind(&p);
        (p.meta.array_guid, p.seqno, p.meta.clone())
    });
    let opened = summary_fwd.is_some();
    if let (Some((g1, s1, m1)), Some((g2, s2, m2))) = (summary_fwd, summary_rev) {
        assert_eq!(g1, g2, "open_offline_pool order-dependent pool guid");
        assert_eq!(s1, s2, "open_offline_pool order-dependent seqno");
        assert_eq!(m1, m2, "open_offline_pool order-dependent meta");
    }
    opened
}
