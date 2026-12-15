use std::fs::{File, OpenOptions};
use std::io::Read;
use std::os::unix::fs::FileExt;
use std::path::Path;
use tempfile::TempDir;

use ferraid_core::array::{ArrayStats, DiskHealth};
use ferraid_core::disk::DiskMetrics;
use ferraid_core::disk_ref::DiskRef;
use ferraid_core::meta::{Guid, MemberRole, MemberState, MetadataMode, ParityScheme};
use ferraid_datapath::disk::gpt::{MbrTable, write_test_mbr_p1};
use ferraid_datapath::disk::pool_lock::{RuntimeMeta, meta_json_path, write_runtime_meta};
use ferraid_proto::rpc::{LatencyHist, PROTOCOL_VERSION, StatusInfo, VdevStatus};
use ferraid_proto::status::{ArrayState, ArrayStatus, MemberStatus, MetadataStatus};

const LINUX_FS_GPT_TYPE: [u8; 16] = [
    0xAF, 0x3D, 0xC6, 0x0F, 0x83, 0x84, 0x72, 0x47, 0x8E, 0x79, 0x3D, 0x69, 0xD8, 0x47, 0x7D, 0xE4,
];

pub(crate) fn tempdir() -> TempDir {
    tempfile::tempdir().unwrap()
}

/// Short directory under `/tmp` so `<run_dir>/pools/<64-hex-guid>/admin.sock`
/// stays strictly under Linux's 108-byte `SUN_LEN` limit.
pub(crate) fn short_tempdir() -> TempDir {
    tempfile::Builder::new()
        .prefix("fr-")
        .tempdir_in("/tmp")
        .unwrap()
}

pub(crate) fn make_disk(path: &Path, len: u64) {
    let f = File::create(path).unwrap();
    f.set_len(len).unwrap();
}

pub(crate) fn make_mbr_disk(path: &Path, len: u64, disk_sig: u32) -> MbrTable {
    make_disk(path, len);
    write_test_mbr_p1(path, disk_sig).unwrap()
}

pub(crate) fn stamp_xfs_magic(path: &Path, offset: u64, uuid: &[u8; 16]) {
    let f = OpenOptions::new()
        .read(true)
        .write(true)
        .open(path)
        .unwrap();
    f.write_all_at(b"XFSB", offset).unwrap();
    f.write_all_at(uuid, offset + 32).unwrap();
    f.sync_data().unwrap();
}

pub(crate) fn write_test_runtime_meta(run_dir: &Path, guid: Guid, pool_name: &str, pid: u32) {
    write_runtime_meta(
        &meta_json_path(run_dir, guid),
        &RuntimeMeta {
            pool_guid: guid.to_hex(),
            pool_name: pool_name.into(),
            pid,
            boot_id: 1,
            protocol_version: PROTOCOL_VERSION,
            started_at_unix: 1_700_000_000,
        },
    )
    .unwrap();
}

fn crc32_ieee(data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &b in data {
        crc ^= u32::from(b);
        for _ in 0..8 {
            crc = if (crc & 1) != 0 {
                0xEDB8_8320 ^ (crc >> 1)
            } else {
                crc >> 1
            };
        }
    }
    !crc
}

fn random_gpt_uuid() -> [u8; 16] {
    let mut raw = [0u8; 16];
    File::open("/dev/urandom")
        .unwrap()
        .read_exact(&mut raw)
        .unwrap();
    raw[7] = (raw[7] & 0x0F) | 0x40;
    raw[8] = (raw[8] & 0x3F) | 0x80;
    raw
}

fn format_gpt_uuid(bytes: &[u8; 16]) -> String {
    let mut g = *bytes;
    g[0..4].reverse();
    g[4..6].reverse();
    g[6..8].reverse();
    let mut out = String::with_capacity(36);
    for (i, byte) in g.iter().enumerate() {
        if matches!(i, 4 | 6 | 8 | 10) {
            out.push('-');
        }
        out.push_str(&format!("{byte:02x}"));
    }
    out
}

/// Write a valid single-partition (Linux filesystem) UEFI GPT on a 512-byte
/// LBS regular file for `--keep-existing-data` tests.
/// Returns `(disk_guid_str, p1_part_uuid_str, p1_entry_bytes)`.
pub(crate) fn write_test_gpt_p1(
    path: &Path,
    dev_len: u64,
    first_lba: u64,
    last_lba: u64,
    attributes: u64,
    name: &str,
) -> (String, String, [u8; 128]) {
    const LBS: u64 = 512;
    const ENTRIES: u32 = 128;
    const ENTRY_SIZE: u32 = 128;
    let total_lbas = dev_len / LBS;
    let disk_guid = random_gpt_uuid();
    let p1_uuid = random_gpt_uuid();

    let mut entry = [0u8; 128];
    entry[0..16].copy_from_slice(&LINUX_FS_GPT_TYPE);
    entry[16..32].copy_from_slice(&p1_uuid);
    entry[32..40].copy_from_slice(&first_lba.to_le_bytes());
    entry[40..48].copy_from_slice(&last_lba.to_le_bytes());
    entry[48..56].copy_from_slice(&attributes.to_le_bytes());
    for (i, cu) in name.encode_utf16().take(36).enumerate() {
        entry[56 + i * 2..58 + i * 2].copy_from_slice(&cu.to_le_bytes());
    }

    let mut entries_buf = vec![0u8; (ENTRIES * ENTRY_SIZE) as usize];
    entries_buf[0..128].copy_from_slice(&entry);
    let entries_crc = crc32_ieee(&entries_buf);

    let build_hdr = |my_lba: u64, alt_lba: u64, entries_lba: u64| -> [u8; 512] {
        let mut h = [0u8; 512];
        h[0..8].copy_from_slice(b"EFI PART");
        h[8..12].copy_from_slice(&0x0001_0000u32.to_le_bytes());
        h[12..16].copy_from_slice(&92u32.to_le_bytes());
        h[24..32].copy_from_slice(&my_lba.to_le_bytes());
        h[32..40].copy_from_slice(&alt_lba.to_le_bytes());
        h[40..48].copy_from_slice(&34u64.to_le_bytes());
        h[48..56].copy_from_slice(&(total_lbas - 34).to_le_bytes());
        h[56..72].copy_from_slice(&disk_guid);
        h[72..80].copy_from_slice(&entries_lba.to_le_bytes());
        h[80..84].copy_from_slice(&ENTRIES.to_le_bytes());
        h[84..88].copy_from_slice(&ENTRY_SIZE.to_le_bytes());
        h[88..92].copy_from_slice(&entries_crc.to_le_bytes());
        let hcrc = crc32_ieee(&h[0..92]);
        h[16..20].copy_from_slice(&hcrc.to_le_bytes());
        h
    };

    let mut mbr = [0u8; 512];
    mbr[446..450].copy_from_slice(&[0x00, 0x02, 0x00, 0xEE]);
    mbr[450..454].copy_from_slice(&[0xFF, 0xFF, 0xFF, 0x01]);
    mbr[454..458].copy_from_slice(&1u32.to_le_bytes());
    mbr[458..462].copy_from_slice(&((total_lbas - 1).min(u32::MAX as u64) as u32).to_le_bytes());
    mbr[510..512].copy_from_slice(&[0x55, 0xAA]);

    let backup_lba = total_lbas - 1;
    let backup_entries_lba = total_lbas - 33;
    let pri_hdr = build_hdr(1, backup_lba, 2);
    let bak_hdr = build_hdr(backup_lba, 1, backup_entries_lba);

    let f = OpenOptions::new()
        .read(true)
        .write(true)
        .open(path)
        .unwrap();
    f.write_all_at(&mbr, 0).unwrap();
    f.write_all_at(&pri_hdr, LBS).unwrap();
    f.write_all_at(&entries_buf, 2 * LBS).unwrap();
    f.write_all_at(&entries_buf, backup_entries_lba * LBS)
        .unwrap();
    f.write_all_at(&bak_hdr, backup_lba * LBS).unwrap();
    f.sync_data().unwrap();

    (
        format_gpt_uuid(&disk_guid),
        format_gpt_uuid(&p1_uuid),
        entry,
    )
}

pub(crate) fn sample_member_status(
    name: &str,
    guid_byte: u8,
    role: MemberRole,
    idx: u32,
    dev_path: &str,
    size_bytes: u64,
) -> MemberStatus {
    let dref = match role {
        MemberRole::Data => DiskRef::Data(idx),
        MemberRole::Parity => DiskRef::Parity(idx),
    };
    MemberStatus {
        name: name.into(),
        guid: Guid([guid_byte; 32]),
        role,
        state: MemberState::Ok,
        dref,
        dev_path: dev_path.into(),
        health: DiskHealth::Healthy,
        size_bytes,
        metrics: DiskMetrics::default(),
        slot: None,
        io_offset: 0,
        failure_reason: None,
    }
}

pub(crate) fn sample_array_status(name: &str, guid: Guid) -> ArrayStatus {
    ArrayStatus {
        array_name: name.into(),
        array_guid: guid,
        config_seqno: 1,
        state: ArrayState::Healthy,
        stats: ArrayStats::default(),
        dirty_regions: 0,
        members: Vec::new(),
        ops: Vec::new(),
        recent_jobs: Vec::new(),
        granule_size: 4096,
        region_size: 65536,
        parity_cover: 65536,
        metadata_mode: MetadataMode::Gpt,
        metadata: MetadataStatus::default(),
        parity_scheme: ParityScheme::Native,
        read_only: false,
        intent_degraded: false,
        intent_degraded_members: Vec::new(),
        warnings: Vec::new(),
    }
}

pub(crate) fn sample_status_info() -> StatusInfo {
    let mut guest_read_lat = LatencyHist::default();
    guest_read_lat.record_us(120);
    let mut guest_write_lat = LatencyHist::default();
    guest_write_lat.record_us(240);
    let guest_lat = guest_read_lat.merge(&guest_write_lat);

    let mut status = sample_array_status("arr", Guid([0u8; 32]));
    status.stats = ArrayStats {
        dev_reads: 10,
        dev_writes: 5,
        ..Default::default()
    };
    status.dirty_regions = 3;
    status.metadata_mode = Default::default();
    status.parity_scheme = Default::default();

    StatusInfo {
        version: "test".into(),
        pid: std::process::id(),
        boot_id: 1,
        uptime_secs: 10,
        uptime_ms: 10_000,
        status,
        disk_os: Vec::new(),
        vdevs: vec![VdevStatus {
            name: "d0".into(),
            dev_id: 0,
            bdev_path: "/dev/ublkb0".into(),
            symlink_path: None,
            size_bytes: 65536,
            mounts: Vec::new(),
            guest_lat,
            guest_read_lat,
            guest_write_lat,
        }],
        recent_events: Vec::new(),
    }
}
