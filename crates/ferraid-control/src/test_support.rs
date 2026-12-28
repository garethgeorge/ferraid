#[cfg(test)]
use std::fs::{File, OpenOptions};
#[cfg(test)]
use std::os::unix::fs::FileExt;
#[cfg(test)]
use std::path::Path;
use tempfile::TempDir;

use ferraid_core::array::{ArrayStats, DiskHealth};
use ferraid_core::disk::DiskMetrics;
use ferraid_core::disk_ref::DiskRef;
use ferraid_core::meta::{Guid, MemberRole, MemberState};
#[cfg(test)]
use ferraid_datapath::disk::gpt::{
    GptPartition, LINUX_FILESYSTEM_TYPE_GUID_BYTES, generate_gpt_uuid, write_gpt_layout,
};
#[cfg(test)]
use ferraid_datapath::disk::pool_lock::{RuntimeMeta, meta_json_path, write_runtime_meta};
#[cfg(test)]
use ferraid_proto::rpc::PROTOCOL_VERSION;
use ferraid_proto::rpc::{LatencyHist, StatusInfo, VdevStatus};
use ferraid_proto::status::{ArrayState, ArrayStatus, MemberStatus, MetadataStatus};

#[cfg(test)]
pub(crate) fn tempdir() -> TempDir {
    tempfile::tempdir().unwrap()
}

/// Short directory under `/tmp` so `<run_dir>/pools/<32-hex-guid>/admin.sock`
/// stays strictly under Linux's 108-byte `SUN_LEN` limit.
pub fn short_tempdir() -> TempDir {
    tempfile::Builder::new()
        .prefix("fr-")
        .tempdir_in("/tmp")
        .unwrap()
}

#[cfg(test)]
pub(crate) fn make_disk(path: &Path, len: u64) {
    let f = File::create(path).unwrap();
    f.set_len(len).unwrap();
}

#[cfg(test)]
pub(crate) fn make_gpt_disk(path: &Path, len: u64, label: &str) -> (String, String, [u8; 128]) {
    make_disk(path, len);
    let total_lbas = len / 512;
    let first_lba = 2048u64;
    let last_lba = total_lbas.saturating_sub(2049).max(first_lba + 1);
    write_test_gpt_p1(path, len, first_lba, last_lba, 0, label)
}

#[cfg(test)]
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

#[cfg(test)]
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

/// Write a valid single-partition (Linux filesystem) UEFI GPT on a 512-byte
/// LBS regular file for `--keep-existing-data` tests.
/// Returns `(disk_guid_str, p1_part_uuid_str, p1_entry_bytes)`.
#[cfg(test)]
pub(crate) fn write_test_gpt_p1(
    path: &Path,
    dev_len: u64,
    first_lba: u64,
    last_lba: u64,
    attributes: u64,
    name: &str,
) -> (String, String, [u8; 128]) {
    const LBS: u64 = 512;
    let disk_guid = generate_gpt_uuid().unwrap();
    let p1_uuid = generate_gpt_uuid().unwrap();
    let p1 = GptPartition {
        part_num: 1,
        type_guid: LINUX_FILESYSTEM_TYPE_GUID_BYTES,
        part_uuid: p1_uuid,
        first_lba,
        last_lba,
        attributes,
        name: name.into(),
    };
    let p1_guid = p1.part_uuid_guid();
    let f = OpenOptions::new()
        .read(true)
        .write(true)
        .open(path)
        .unwrap();
    let table = write_gpt_layout(&f, dev_len, LBS, disk_guid, &[p1]).unwrap();
    let mut entry = [0u8; 128];
    f.read_exact_at(&mut entry, 2 * LBS).unwrap();
    (
        table.disk_guid_str(),
        table.find_by_part_uuid(p1_guid).unwrap().part_uuid_str(),
        entry,
    )
}

pub fn sample_member_status(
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
        guid: Guid([guid_byte; 16]),
        role,
        state: MemberState::Ok,
        dref,
        dev_path: dev_path.into(),
        health: DiskHealth::Healthy,
        size_bytes,
        metrics: DiskMetrics::default(),
        slot: idx as u8,
        failure_reason: None,
    }
}

pub fn sample_array_status(name: &str, guid: Guid) -> ArrayStatus {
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
        region_size: 65536,
        parity_cover: 65536,
        metadata: MetadataStatus::default(),
        read_only: false,
        intent_degraded_members: Vec::new(),
        warnings: Vec::new(),
    }
}

/// Isolated temporary scan directory populated with symlinks to an exact
/// attached subset of test backing files, paired with `ScanConfig::only_dir`.
pub struct AttachedSet {
    dir: TempDir,
    scan: ferraid_datapath::disk::probe::ScanConfig,
}

impl AttachedSet {
    pub fn new<P: AsRef<std::path::Path>>(paths: &[P]) -> Self {
        let dir = tempfile::tempdir().unwrap();
        let mut used_names = std::collections::BTreeSet::new();
        for (i, p) in paths.iter().enumerate() {
            let p = p.as_ref();
            let base = p
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_else(|| format!("dev_{i:02}.img"));
            let name = if used_names.insert(base.clone()) {
                base
            } else {
                let unique = format!("{i:02}_{base}");
                used_names.insert(unique.clone());
                unique
            };
            std::os::unix::fs::symlink(p, dir.path().join(name)).expect("symlink attached device");
        }
        let scan = ferraid_datapath::disk::probe::ScanConfig::only_dir(dir.path());
        Self { dir, scan }
    }

    pub fn dir(&self) -> &std::path::Path {
        self.dir.path()
    }

    pub fn scan(&self) -> ferraid_datapath::disk::probe::ScanConfig {
        self.scan.clone()
    }
}

pub fn sample_status_info() -> StatusInfo {
    let mut guest_read_lat = LatencyHist::default();
    guest_read_lat.record_us(120);
    let mut guest_write_lat = LatencyHist::default();
    guest_write_lat.record_us(240);
    let guest_lat = guest_read_lat.merge(&guest_write_lat);

    let mut status = sample_array_status("arr", Guid([0u8; 16]));
    status.stats = ArrayStats {
        dev_reads: 10,
        dev_writes: 5,
        ..Default::default()
    };
    status.dirty_regions = 3;

    StatusInfo {
        version: "test".into(),
        pid: std::process::id(),
        boot_id: 1,
        uptime_ms: 10_000,
        status,
        disk_os: Vec::new(),
        vdevs: vec![VdevStatus {
            dref: ferraid_core::disk_ref::DiskRef::Data(0),
            label: "data-0".into(),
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
        last_sweep: None,
    }
}
