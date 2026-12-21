//! Metadata & Discovery Linux VM Conformance Tests: Symmetric GPT Metadata,
//! Zero-Touch Adoption, Pre-Flight Safety Guards, Foreign Import, Degraded
//! Stale-Parity Epoch Fencing vs `--read-only`, and External Secondary Backup
//! Recovery.
//!
//! The 6 root VM conformance tests are `#[ignore]` and require Linux root +
//! `ublk_drv` + `losetup` + `sfdisk` + `mkfs.xfs` + `dmsetup` (run in the VM
//! via `just conformance`):
//!
//! 1. [`doc1_gpt_symmetric_partition_verification`]
//! 2. [`doc1_zero_touch_xfs_adopt_conformance`]
//! 3. [`doc1_preflight_blocks_mounted_and_held_disks`]
//! 4. [`doc1_foreign_import_roundtrip`]
//! 5. [`doc1_degraded_rw_stale_parity_fence_vs_read_only`]
//! 6. [`doc1_external_secondary_mirror_recovery`]
//!
//! Two additional non-root smoke tests verify symmetric `--config-placement all`
//! partitioning + surviving data-disk discovery (with `sfdisk --verify` when
//! available) and `--config-placement host` zero-touch + equal multi-directory
//! host config recovery during ordinary `cargo test --workspace`.

use std::fs::{self, File, OpenOptions};
use std::future::Future;
use std::io::Write;
use std::os::unix::fs::{FileExt, symlink};
use std::path::{Path, PathBuf};
use std::pin::pin;
use std::process::Command;
use std::task::{Context as TaskContext, Poll, Waker};

use anyhow::{Context, Result, ensure};
use ferraid_control::admin::pool_create::{CreateOptions, DataInitMode, format_pool_with_options};
use ferraid_control::control::pool_service::discover_all_pools;
use ferraid_core::array::DiskHealth;
use ferraid_core::blockdev::BlockDev;
use ferraid_core::config_store::{ConfigMirror, ReplicaId, read_best};
use ferraid_core::file_dev::FileDev;
use ferraid_core::format::sealed::PAGE_SIZE;
use ferraid_core::layout::{DEFAULT_GRANULE_SIZE, align_up};
use ferraid_core::meta::{
    ARRAY_META_FORMAT_VERSION, ArrayMeta, ConfigPlacement, DEFAULT_IO_ALIGN, FsKind, Guid,
    MemberMeta, MemberRole, MemberState, PoolGuid, PoolName,
};
use ferraid_core::parity::{DataSlot, ParityKind};
use ferraid_datapath::coordinator::StartOptions;
use ferraid_datapath::disk::device::ReadOnly;
use ferraid_datapath::disk::gpt::{
    DEFAULT_META_PARTITION_BYTES, FERRAID_META_TYPE_GUID, FERRAID_META_TYPE_GUID_BYTES,
    FERRAID_PARITY_TYPE_GUID, FERRAID_PARITY_TYPE_GUID_BYTES, GptPartition,
    LINUX_FILESYSTEM_TYPE_GUID, LINUX_FILESYSTEM_TYPE_GUID_BYTES, generate_gpt_uuid,
    plan_append_meta_partition, plan_member_gpt, read_gpt_at, write_gpt_layout,
};
use ferraid_datapath::disk::host_config::{
    CONFIG_IMG_FILENAME, create_or_ensure_config_img, host_config_paths_for_pool, pool_intent_path,
    read_verified_config_img,
};
use ferraid_datapath::disk::member_format::{
    format_host_intent_file, generate_guid, intent_params_with_epoch, open_parity_intent,
};
use ferraid_datapath::disk::preflight::{
    ForeignSignature, PlannedAction, PreflightOpts, TargetRole, dedup_canonical_devices,
    preflight_and_lock,
};
use ferraid_datapath::disk::probe::probe_pools_in;
use ferraid_datapath::disk::select::{PoolLocality, classify_pool_locality};
use ferraid_datapath::ublk::array_target::start_array_with_options;
use ferraid_test::array_rig::{RIG_REGION_SIZE, create_sized_file};
use ferraid_test::fs::{self as test_fs, FsType};
use ferraid_test::harness::{
    DmDevice, LoopDev, blockdev_getsz, flush_bufs, read_dev, unique_name, write_marker,
};
use ferraid_test::workload::{self, WorkloadConfig};

/// Minimum whole-disk size (MiB) whose GPT Partition 1 easily fits `mkfs.xfs`
/// (modern `xfsprogs` requires >= 300 MiB).
const XFS_DISK_BYTES: u64 = 400 << 20;
/// Fast raw-disk size (MiB) for GPT / marker / External conformance tests.
const RAW_DISK_BYTES: u64 = 64 << 20;
/// Marker offset inside data payload (granule-aligned, inside region 0).
const MARK_OFF: u64 = 4 << 20;
const MARK_LEN: usize = 128 << 10;

/// Synchronously drive `FileDev` futures (which never yield `Poll::Pending`)
/// without pulling an async runtime into `ferraid-test`.
fn block_on<F: Future>(fut: F) -> F::Output {
    let mut fut = pin!(fut);
    let waker = Waker::noop();
    let mut cx = TaskContext::from_waker(waker);
    loop {
        if let Poll::Ready(out) = fut.as_mut().poll(&mut cx) {
            return out;
        }
    }
}

use ferraid_test::harness::run_cmd_stdout;

fn sfdisk_verify(target: &Path) -> Result<String> {
    run_cmd_stdout(Command::new("sfdisk").arg("--verify").arg(target))
}

fn sfdisk_json(target: &Path) -> Result<serde_json::Value> {
    let raw = run_cmd_stdout(Command::new("sfdisk").arg("--json").arg(target))?;
    serde_json::from_str(&raw)
        .with_context(|| format!("parse sfdisk --json for {}", target.display()))
}

fn xfs_repair_check(dev: &Path) -> Result<()> {
    test_fs::xfs_repair_check(dev)
}

fn sha256_path(path: &Path) -> Result<[u8; 32]> {
    ferraid_test::harness::file_sha256(path)
}

fn read_range(path: &Path, off: u64, len: usize) -> Result<Vec<u8>> {
    read_dev(path, off, len)
}

fn marker(salt: u8) -> Vec<u8> {
    workload::marker_xor(MARK_LEN, salt, 0x5A)
}

fn small_workload(seed: u64) -> WorkloadConfig {
    workload::small_workload(seed, 16, 4096)
}

/// Write a symmetric GPT table to a regular backing file, verify Primary &
/// Backup GPT via [`read_gpt_at`], and return the parsed table.
fn write_and_verify_gpt_file(
    path: &Path,
    dev_len: u64,
    logical_bs: u64,
    specs: &[ferraid_datapath::disk::gpt::GptPartition],
) -> Result<ferraid_datapath::disk::gpt::GptTable> {
    let file = OpenOptions::new()
        .read(true)
        .write(true)
        .open(path)
        .with_context(|| format!("open {} for GPT write", path.display()))?;
    let disk_guid = generate_gpt_uuid()?;
    let written = write_gpt_layout(&file, dev_len, logical_bs, disk_guid, specs)?;
    let primary = read_gpt_at(&file, dev_len, logical_bs, 1)?
        .ok_or_else(|| anyhow::anyhow!("primary GPT missing after write"))?;
    let backup_lba = dev_len / logical_bs - 1;
    let backup = read_gpt_at(&file, dev_len, logical_bs, backup_lba)?
        .ok_or_else(|| anyhow::anyhow!("backup GPT missing at LBA {backup_lba}"))?;
    ensure!(primary == written, "primary GPT differs from written table");
    ensure!(backup == written, "backup GPT differs from written table");
    Ok(written)
}

/// Helper: plan a 1-partition Linux GPT disk with `tail_free_bytes` unallocated
/// at the tail (representing a pre-existing user disk before `--keep-existing-data`).
fn plan_existing_single_part_gpt(
    dev_len: u64,
    logical_bs: u64,
    label: &str,
    tail_free_bytes: u64,
) -> Result<Vec<GptPartition>> {
    let p1_start = 1u64 << 20;
    let backup_end = (dev_len / logical_bs - 34) * logical_bs;
    let p1_end = ((backup_end - tail_free_bytes) / (1 << 20)) * (1 << 20);
    ensure!(p1_end > p1_start, "disk too small for single partition");
    Ok(vec![GptPartition {
        part_num: 1,
        type_guid: LINUX_FILESYSTEM_TYPE_GUID_BYTES,
        part_uuid: generate_gpt_uuid()?,
        first_lba: p1_start / logical_bs,
        last_lba: p1_end / logical_bs - 1,
        attributes: 0,
        name: label.to_string(),
    }])
}

struct DataLoopSpec {
    p1_len: u64,
    part_uuid: Guid,
    meta_part_uuid: Guid,
    p2_dev_path: PathBuf,
}

struct ParityLoopSpec {
    p1_len: u64,
    part_uuid: Guid,
    meta_part_uuid: Guid,
    p2_dev_path: PathBuf,
}

/// Corrupt both A/B 4 KiB slots of `config.img` in place while preserving its
/// 8 KiB file length.
fn corrupt_config_img_in_place(path: &Path) -> Result<()> {
    let f = OpenOptions::new()
        .write(true)
        .open(path)
        .with_context(|| format!("open {} for in-place corruption", path.display()))?;
    let garbage = [0x5Au8; 64];
    f.write_all_at(&garbage, 0)?;
    f.write_all_at(&garbage, PAGE_SIZE as u64)?;
    f.sync_all()?;
    Ok(())
}

/// Format a symmetric `ConfigPlacement::All` pool directly onto EVERY member's
/// Partition 2 (data AND parity) plus host `config.img`, touching ZERO bytes on
/// any Partition 1 payload!
fn format_gpt_on_p2(
    pool_name: &str,
    pools_dir: &Path,
    intent_dir: &Path,
    data_specs: &[DataLoopSpec],
    parity_specs: &[ParityLoopSpec],
    region_size: u64,
) -> Result<(Guid, Vec<Guid>)> {
    ensure!(!data_specs.is_empty() && !parity_specs.is_empty());
    let array_guid = generate_guid()?;
    let mut members = Vec::with_capacity(data_specs.len() + parity_specs.len());
    let mut replicas: Vec<(FileDev, ReplicaId)> =
        Vec::with_capacity(data_specs.len() + parity_specs.len() + 1);

    for (i, d) in data_specs.iter().enumerate() {
        let d2_fdev = FileDev::open(&d.p2_dev_path, true)
            .with_context(|| format!("open data P2 {}", d.p2_dev_path.display()))?;
        let d_meta_uuid = ferraid_core::meta::MetaPartUuid::try_new(d.meta_part_uuid)
            .context("data meta_part_uuid must be non-zero")?;
        replicas.push((d2_fdev, ReplicaId::Disk(d_meta_uuid)));
        members.push(MemberMeta::new_data(
            ferraid_core::meta::PayloadPartUuid::try_new(d.part_uuid)
                .context("data part_uuid must be non-zero")?,
            DataSlot::new(i as u8).map_err(|e| anyhow::anyhow!("invalid data slot: {e}"))?,
            MemberState::Ok,
            d.p1_len,
            Some(d_meta_uuid),
        ));
    }

    let mut parity_guids = Vec::with_capacity(parity_specs.len());
    let max_data_len = data_specs.iter().map(|d| d.p1_len).max().unwrap_or(0);
    let parity_cover = align_up(max_data_len, 4096);

    for (j, p) in parity_specs.iter().enumerate() {
        let p2_fdev = FileDev::open(&p.p2_dev_path, true)
            .with_context(|| format!("open parity P2 {}", p.p2_dev_path.display()))?;
        let iparams =
            intent_params_with_epoch(array_guid.0, p.part_uuid.0, region_size, parity_cover, 0);
        let ipath = pool_intent_path(intent_dir, &array_guid.to_hex(), &p.part_uuid.to_hex());
        format_host_intent_file(&ipath, &iparams)
            .with_context(|| format!("format host intent file {}", ipath.display()))?;

        parity_guids.push(p.part_uuid);
        let p_meta_uuid = ferraid_core::meta::MetaPartUuid::try_new(p.meta_part_uuid)
            .context("parity meta_part_uuid must be non-zero")?;
        replicas.push((p2_fdev, ReplicaId::Disk(p_meta_uuid)));
        members.push(MemberMeta::new_parity(
            ferraid_core::meta::PayloadPartUuid::try_new(p.part_uuid)
                .context("parity part_uuid must be non-zero")?,
            ParityKind::try_from(j as u8)
                .map_err(|e| anyhow::anyhow!("invalid parity kind: {e}"))?,
            MemberState::Ok,
            p.p1_len,
            0,
            Some(p_meta_uuid),
            None,
        ));
    }

    let meta = ArrayMeta {
        format_version: ARRAY_META_FORMAT_VERSION,
        config_placement: ConfigPlacement::All,
        array_guid: PoolGuid::try_new(array_guid).context("array_guid must be non-zero")?,
        array_name: PoolName::new(pool_name)
            .map_err(|e| anyhow::anyhow!("invalid pool name: {e}"))?,
        granule_size: DEFAULT_GRANULE_SIZE,
        region_size,
        io_align: DEFAULT_IO_ALIGN,
        expected_host_replicas: 0,
        members,
        lineage: Vec::new(),
    };
    meta.validate()
        .map_err(|e| anyhow::anyhow!("ArrayMeta::validate: {e}"))?;

    for (host_idx, cfg_path) in host_config_paths_for_pool(&[pools_dir.to_path_buf()], array_guid)
        .into_iter()
        .enumerate()
    {
        create_or_ensure_config_img(&cfg_path)?;
        let hdev = FileDev::open(&cfg_path, true)
            .with_context(|| format!("open host config {}", cfg_path.display()))?;
        replicas.push((hdev, ReplicaId::Host(host_idx)));
    }

    block_on(ConfigMirror::format(replicas, meta))
        .map_err(|e| anyhow::anyhow!("ConfigMirror::format: {e}"))?;

    Ok((array_guid, parity_guids))
}

// ============================================================================
// Non-root smoke tests (run during ordinary `cargo test --workspace`)
// ============================================================================

/// Non-root verification of symmetric `plan_member_gpt`,
/// `plan_append_meta_partition`, full `format_pool_with_options(ConfigPlacement::All)`
/// Partition 2 ConfigPage on every data & parity disk, surviving data-disk
/// `ArrayMeta` discovery when `parity-0` is omitted and host `pools_dir` is deleted,
/// `--keep-existing-data` Partition 2 append leaving Partition 1 bytes untouched,
/// and `sfdisk --verify` (when `sfdisk` is on PATH).
#[test]
fn doc1_gpt_sfdisk_verify_nonroot() {
    let dir = tempfile::tempdir().expect("tempdir");
    let lbs = 512u64;

    // 1. Fresh symmetric data + parity 2-partition GPT on identical 64 MiB images.
    let d_a = dir.path().join("sym_data.img");
    let p_a = dir.path().join("sym_parity.img");
    create_sized_file(&d_a, RAW_DISK_BYTES).unwrap();
    create_sized_file(&p_a, RAW_DISK_BYTES).unwrap();

    let d_a_specs = plan_member_gpt(
        RAW_DISK_BYTES,
        lbs,
        MemberRole::Data,
        "ferraid-data-sym",
        "sym",
        true,
        DEFAULT_META_PARTITION_BYTES,
    )
    .unwrap()
    .partitions();
    let p_a_specs = plan_member_gpt(
        RAW_DISK_BYTES,
        lbs,
        MemberRole::Parity,
        "ferraid-parity-sym",
        "sym",
        true,
        DEFAULT_META_PARTITION_BYTES,
    )
    .unwrap()
    .partitions();
    let d_a_tbl = write_and_verify_gpt_file(&d_a, RAW_DISK_BYTES, lbs, &d_a_specs).unwrap();
    let p_a_tbl = write_and_verify_gpt_file(&p_a, RAW_DISK_BYTES, lbs, &p_a_specs).unwrap();

    let d_a_p1 = d_a_tbl
        .find_unique_by_type(&LINUX_FILESYSTEM_TYPE_GUID_BYTES)
        .unwrap();
    let d_a_p2 = d_a_tbl.find_by_type(&FERRAID_META_TYPE_GUID_BYTES)[0];
    let p_a_p1 = p_a_tbl.find_by_type(&FERRAID_PARITY_TYPE_GUID_BYTES)[0];
    let p_a_p2 = p_a_tbl.find_by_type(&FERRAID_META_TYPE_GUID_BYTES)[0];
    assert_eq!(d_a_p1.len_bytes(lbs), p_a_p1.len_bytes(lbs));
    assert_eq!(d_a_p2.len_bytes(lbs), DEFAULT_META_PARTITION_BYTES);
    assert_eq!(p_a_p2.len_bytes(lbs), DEFAULT_META_PARTITION_BYTES);
    assert_eq!(
        d_a_p1.type_guid_str(),
        LINUX_FILESYSTEM_TYPE_GUID.to_ascii_lowercase()
    );
    assert_eq!(
        p_a_p1.type_guid_str(),
        FERRAID_PARITY_TYPE_GUID.to_ascii_lowercase()
    );
    assert_eq!(
        d_a_p2.type_guid_str(),
        FERRAID_META_TYPE_GUID.to_ascii_lowercase()
    );
    assert_eq!(
        p_a_p2.type_guid_str(),
        FERRAID_META_TYPE_GUID.to_ascii_lowercase()
    );

    // 2. End-to-end `format_pool_with_options(ConfigPlacement::All)` writes Partition 2
    //    ConfigPage on EVERY data and parity disk; deleting host `pools_dir` AND
    //    omitting `parity-0` still discovers `ArrayMeta` from surviving data disk(s).
    let pools_dir = dir.path().join("pools");
    let run_dir = dir.path().join("run");
    fs::create_dir_all(&run_dir).unwrap();
    let sym_d0 = dir.path().join("pool_d0.img");
    let sym_d1 = dir.path().join("pool_d1.img");
    let sym_p0 = dir.path().join("pool_p0.img");
    for p in [&sym_d0, &sym_d1, &sym_p0] {
        create_sized_file(p, RAW_DISK_BYTES).unwrap();
    }
    let report = format_pool_with_options(
        "sym-nonroot",
        &[sym_d0.clone(), sym_d1.clone()],
        std::slice::from_ref(&sym_p0),
        DEFAULT_GRANULE_SIZE,
        RIG_REGION_SIZE,
        &CreateOptions {
            config_placement: ConfigPlacement::All,
            data_init: DataInitMode::Fresh,
            host_config_dirs: vec![pools_dir.clone()],
            ..Default::default()
        },
    )
    .expect("format symmetric pool");

    for path in [&sym_d0, &sym_d1, &sym_p0] {
        let f = File::open(path).unwrap();
        let gpt = read_gpt_at(&f, RAW_DISK_BYTES, lbs, 1).unwrap().unwrap();
        let p2 = gpt.find_by_type(&FERRAID_META_TYPE_GUID_BYTES)[0];
        let fdev = FileDev::open(path, false).unwrap();
        let p2_win = fdev.slice(p2.start_bytes(lbs), p2.len_bytes(lbs)).unwrap();
        let expect_guid = PoolGuid::try_new(report.array_guid).unwrap();
        let doc = block_on(read_best(&p2_win, Some(&expect_guid)))
            .unwrap()
            .expect("Partition 2 config missing");
        assert_eq!(doc.meta.array_name, "sym-nonroot");
        assert_eq!(doc.meta.config_placement, ConfigPlacement::All);
        assert_eq!(doc.meta.members.len(), 3);
    }

    // Delete host pools_dir AND omit p0 completely: surviving data disk P2 still yields ArrayMeta!
    fs::remove_dir_all(&pools_dir).unwrap();
    let surviving_dir = dir.path().join("surviving_only_data");
    fs::create_dir_all(&surviving_dir).unwrap();
    symlink(&sym_d0, surviving_dir.join("d0.img")).unwrap();
    let groups = probe_pools_in(Some(&surviving_dir)).expect("scan surviving data disk");
    let grp = groups
        .get(&report.array_guid)
        .expect("pool discovered from surviving d0 Partition 2 alone");
    assert_eq!(grp.meta.array_name, "sym-nonroot");
    assert_eq!(grp.meta.members.len(), 3);

    let discovered = discover_all_pools(
        &run_dir,
        std::slice::from_ref(&pools_dir),
        Some(&surviving_dir),
        false,
    )
    .expect("discover_all_pools without host config or p0");
    let kp = discovered
        .iter()
        .find(|p| p.pool_guid == report.array_guid)
        .expect("pool present in discover_all_pools");
    assert_eq!(kp.pool_name, "sym-nonroot");
    assert_eq!(kp.locality, PoolLocality::Foreign);
    assert_eq!(kp.meta.as_ref().unwrap().members.len(), 3);

    // 3. Keep-existing-data: `format_pool_with_options(DataInitMode::Adopt)` appends
    //    Partition 2 onto an existing 1-partition GPT image without altering Partition 1.
    let d_b = dir.path().join("append_data.img");
    let p_b = dir.path().join("append_parity.img");
    create_sized_file(&d_b, RAW_DISK_BYTES).unwrap();
    create_sized_file(&p_b, RAW_DISK_BYTES).unwrap();
    let d_b_init_specs = plan_existing_single_part_gpt(
        RAW_DISK_BYTES,
        lbs,
        "existing-data",
        DEFAULT_META_PARTITION_BYTES,
    )
    .unwrap();
    let d_b_before = write_and_verify_gpt_file(&d_b, RAW_DISK_BYTES, lbs, &d_b_init_specs).unwrap();
    let d_b_p1 = d_b_before
        .find_unique_by_type(&LINUX_FILESYSTEM_TYPE_GUID_BYTES)
        .unwrap();
    {
        let f = OpenOptions::new().write(true).open(&d_b).unwrap();
        f.write_all_at(&marker(0xD1), d_b_p1.start_bytes(lbs) + MARK_OFF)
            .unwrap();
        f.sync_data().unwrap();
    }
    let p1_before = read_range(
        &d_b,
        d_b_p1.start_bytes(lbs),
        d_b_p1.len_bytes(lbs) as usize,
    )
    .unwrap();

    let pools_dir_b = dir.path().join("pools_adopt");
    format_pool_with_options(
        "adopt-nonroot",
        std::slice::from_ref(&d_b),
        std::slice::from_ref(&p_b),
        DEFAULT_GRANULE_SIZE,
        RIG_REGION_SIZE,
        &CreateOptions {
            config_placement: ConfigPlacement::All,
            data_init: DataInitMode::Adopt,
            host_config_dirs: vec![pools_dir_b],
            ..Default::default()
        },
    )
    .expect("format All --keep-existing-data");

    let d_b_after = read_gpt_at(&File::open(&d_b).unwrap(), RAW_DISK_BYTES, lbs, 1)
        .unwrap()
        .unwrap();
    assert_eq!(d_b_after.disk_guid, d_b_before.disk_guid);
    assert_eq!(
        d_b_after.find_by_part_uuid(d_b_p1.part_uuid_guid()),
        Some(d_b_p1)
    );
    assert_eq!(
        d_b_after.find_by_type(&FERRAID_META_TYPE_GUID_BYTES)[0].len_bytes(lbs),
        DEFAULT_META_PARTITION_BYTES
    );
    let p1_after = read_range(
        &d_b,
        d_b_p1.start_bytes(lbs),
        d_b_p1.len_bytes(lbs) as usize,
    )
    .unwrap();
    assert_eq!(
        p1_after, p1_before,
        "Partition 1 bytes must remain bit-for-bit identical after --keep-existing-data"
    );

    // If sfdisk is available on this host, verify GPT images with util-linux sfdisk.
    if Command::new("sfdisk").arg("--version").output().is_ok() {
        for img in [&d_a, &p_a, &sym_d0, &sym_p0, &d_b, &p_b] {
            sfdisk_verify(img).expect("sfdisk --verify on GPT image");
        }
        let json = sfdisk_json(&p_a).expect("sfdisk --json on symmetric parity");
        assert_eq!(json["partitiontable"]["label"], "gpt");
        assert_eq!(
            json["partitiontable"]["partitions"]
                .as_array()
                .unwrap()
                .len(),
            2
        );
    }
}

/// Non-root smoke test for `--config-placement host`: verifies zero bytes written
/// to adopted data member disk, equal multi-directory `--host-config-dir` 2PC
/// writes, corrupt `config.img` detection in one directory, and automatic 2PC
/// recovery from the surviving equal directory.
#[test]
fn doc1_external_secondary_mirror_recovery_nonroot() {
    let dir = tempfile::tempdir().expect("tempdir");
    let host_dir_a = dir.path().join("host_a");
    let host_dir_b = dir.path().join("host_b");
    fs::create_dir_all(&host_dir_a).unwrap();
    fs::create_dir_all(&host_dir_b).unwrap();
    let host_dirs = vec![host_dir_a.clone(), host_dir_b.clone()];

    let d0 = dir.path().join("d0.img");
    let p0 = dir.path().join("p0.img");
    let len = 8 << 20;
    create_sized_file(&d0, len).unwrap();
    create_sized_file(&p0, len).unwrap();
    let d0_specs = plan_existing_single_part_gpt(len, 512, "ext-d0", 0).unwrap();
    let d0_tbl = write_and_verify_gpt_file(&d0, len, 512, &d0_specs).unwrap();
    let d0_p1 = d0_tbl
        .find_unique_by_type(&LINUX_FILESYSTEM_TYPE_GUID_BYTES)
        .unwrap();
    {
        let f = OpenOptions::new().write(true).open(&d0).unwrap();
        f.write_all_at(&marker(0xE1), d0_p1.start_bytes(512) + (1 << 20))
            .unwrap();
        f.sync_data().unwrap();
    }
    let sha_d0_before = sha256_path(&d0).unwrap();

    let report = format_pool_with_options(
        "external-mirror-smoke",
        std::slice::from_ref(&d0),
        std::slice::from_ref(&p0),
        4096,
        64 << 10,
        &CreateOptions {
            config_placement: ConfigPlacement::Host,
            data_init: DataInitMode::Adopt,
            host_config_dirs: host_dirs.clone(),
            ..Default::default()
        },
    )
    .expect("format Host pool with two equal host config dirs");
    let array_guid = report.array_guid;
    assert_eq!(report.config_redundancy_warning, None);

    // Adopted data disk MUST be byte-for-byte untouched by `--config-placement host`,
    // and parity disk carries only its GPT parity partition (zero Partition 2 config).
    assert_eq!(
        sha256_path(&d0).unwrap(),
        sha_d0_before,
        "Host-config adopt format must not modify data disk bytes"
    );
    let p0_gpt = read_gpt_at(&File::open(&p0).unwrap(), len, 512, 1)
        .unwrap()
        .expect("parity GPT present");
    assert!(
        p0_gpt
            .find_by_type(&FERRAID_META_TYPE_GUID_BYTES)
            .is_empty()
    );

    let cfg_paths = host_config_paths_for_pool(&host_dirs, array_guid);
    assert_eq!(cfg_paths.len(), 2);

    let cfg_a = &cfg_paths[0];
    let cfg_b = &cfg_paths[1];
    assert_eq!(
        cfg_b,
        &host_dir_b
            .join(array_guid.to_hex())
            .join(CONFIG_IMG_FILENAME)
    );
    let doc_a = read_verified_config_img(cfg_a).expect("host_a config.img valid");
    let doc_b = read_verified_config_img(cfg_b).expect("host_b config.img valid");
    assert_eq!(doc_b.meta, doc_a.meta);
    assert_eq!(doc_b.payload_hash, doc_a.payload_hash);

    // Corrupt host_a config.img in place -> verification MUST reject it, while
    // locality remains Local via host_b and assemble recovers cleanly.
    corrupt_config_img_in_place(cfg_a).unwrap();
    assert!(read_verified_config_img(cfg_a).is_none());
    assert_eq!(
        classify_pool_locality(array_guid, &host_dirs),
        PoolLocality::Local
    );

    let host_devs: Vec<(FileDev, ReplicaId)> = cfg_paths
        .iter()
        .enumerate()
        .map(|(idx, p)| (FileDev::open(p, true).unwrap(), ReplicaId::Host(idx)))
        .collect();
    let expect_guid = PoolGuid::try_new(array_guid).unwrap();
    let (mirror, assemble_report) =
        block_on(ConfigMirror::assemble(host_devs, Some(&expect_guid))).unwrap();
    assert_eq!(mirror.current(), doc_a.meta);
    assert_eq!(mirror.seqno(), 1);
    assert_eq!(assemble_report.repropagated, vec![0]);
    let repaired = read_verified_config_img(cfg_a).expect("repaired host_a config.img");
    assert_eq!(repaired.seqno, doc_a.seqno);
    assert_eq!(repaired.payload_hash, doc_a.payload_hash);
    assert_eq!(repaired.meta, doc_a.meta);
    assert!(repaired.epoch > doc_a.epoch);

    // Deleting host_a config.img completely still reports Local (via host_b),
    // and recreating blank 8 KiB file discovers and heals from host_b.
    fs::remove_file(cfg_a).unwrap();
    assert_eq!(
        classify_pool_locality(array_guid, &host_dirs),
        PoolLocality::Local
    );
    let cfg_paths2 = host_config_paths_for_pool(&host_dirs, array_guid);
    create_or_ensure_config_img(&cfg_paths2[0]).unwrap();
    let host_devs2: Vec<(FileDev, ReplicaId)> = cfg_paths2
        .iter()
        .enumerate()
        .map(|(idx, p)| (FileDev::open(p, true).unwrap(), ReplicaId::Host(idx)))
        .collect();
    let (mirror2, assemble_report2) =
        block_on(ConfigMirror::assemble(host_devs2, Some(&expect_guid))).unwrap();
    assert_eq!(mirror2.current(), doc_a.meta);
    assert_eq!(assemble_report2.repropagated, vec![0]);
    assert!(read_verified_config_img(cfg_a).is_some());
}

// ============================================================================
// 1. Symmetric `--config-placement all` Partition Verification & Surviving-Data Discovery
// ============================================================================

#[test]
#[ignore]
fn doc1_gpt_symmetric_partition_verification() {
    env_logger::try_init().ok();
    let dir = tempfile::Builder::new()
        .prefix("ferraid-doc1-gpt-")
        .tempdir_in(ferraid_test::scratch_base())
        .expect("scratch dir");
    let pools_dir = dir.path().join("pools");
    let run_dir = dir.path().join("run");
    fs::create_dir_all(&run_dir).unwrap();
    let lbs = 512u64;

    // ---- Part 1: Real symmetric `--config-placement all` pool on loopback disks ----
    let d0_img = dir.path().join("sym_d0.img");
    let d1_img = dir.path().join("sym_d1.img");
    let p0_img = dir.path().join("sym_p0.img");
    for img in [&d0_img, &d1_img, &p0_img] {
        create_sized_file(img, RAW_DISK_BYTES).unwrap();
    }

    let loop_d0 = LoopDev::attach_partscan(&d0_img).expect("losetup sym d0");
    let loop_d1 = LoopDev::attach_partscan(&d1_img).expect("losetup sym d1");
    let loop_p0 = LoopDev::attach_partscan(&p0_img).expect("losetup sym p0");

    let report = format_pool_with_options(
        "sympool",
        &[loop_d0.path().to_path_buf(), loop_d1.path().to_path_buf()],
        &[loop_p0.path().to_path_buf()],
        DEFAULT_GRANULE_SIZE,
        RIG_REGION_SIZE,
        &CreateOptions {
            config_placement: ConfigPlacement::All,
            data_init: DataInitMode::Fresh,
            host_config_dirs: vec![pools_dir.clone()],
            ..Default::default()
        },
    )
    .expect("format symmetric Gpt pool on loopbacks");

    let d0_p1_dev = loop_d0.wait_part(1).expect("loop d0 p1");
    let d0_p2_dev = loop_d0.wait_part(2).expect("loop d0 p2");
    let d1_p1_dev = loop_d1.wait_part(1).expect("loop d1 p1");
    let d1_p2_dev = loop_d1.wait_part(2).expect("loop d1 p2");
    let p0_p1_dev = loop_p0.wait_part(1).expect("loop p0 p1");
    let p0_p2_dev = loop_p0.wait_part(2).expect("loop p0 p2");

    // Verify all 3 loopback disks with util-linux `sfdisk --verify` and `sfdisk --json`.
    for dev in [loop_d0.path(), loop_d1.path(), loop_p0.path()] {
        sfdisk_verify(dev).expect("sfdisk --verify symmetric member");
    }
    for data_dev in [loop_d0.path(), loop_d1.path()] {
        let json = sfdisk_json(data_dev).expect("sfdisk --json symmetric data");
        assert_eq!(json["partitiontable"]["label"], "gpt");
        let parts = json["partitiontable"]["partitions"].as_array().unwrap();
        assert_eq!(parts.len(), 2);
        assert_eq!(
            parts[0]["type"].as_str().unwrap().to_ascii_lowercase(),
            LINUX_FILESYSTEM_TYPE_GUID.to_ascii_lowercase()
        );
        assert_eq!(
            parts[1]["type"].as_str().unwrap().to_ascii_lowercase(),
            FERRAID_META_TYPE_GUID.to_ascii_lowercase()
        );
    }
    let pa_json = sfdisk_json(loop_p0.path()).expect("sfdisk --json symmetric parity");
    assert_eq!(pa_json["partitiontable"]["label"], "gpt");
    let pa_parts = pa_json["partitiontable"]["partitions"].as_array().unwrap();
    assert_eq!(pa_parts.len(), 2);
    assert_eq!(
        pa_parts[0]["type"].as_str().unwrap().to_ascii_lowercase(),
        FERRAID_PARITY_TYPE_GUID.to_ascii_lowercase()
    );
    assert_eq!(
        pa_parts[1]["type"].as_str().unwrap().to_ascii_lowercase(),
        FERRAID_META_TYPE_GUID.to_ascii_lowercase()
    );

    // Confirm Partition 1 lengths match symmetrically and carry zero ferraid ConfigPages;
    // Partition 2 on EVERY data & parity disk carries valid ConfigPage v2 + ArrayMeta!
    let d0_p1_fdev = FileDev::open(&d0_p1_dev, false).unwrap();
    let d1_p1_fdev = FileDev::open(&d1_p1_dev, false).unwrap();
    let p0_p1_fdev = FileDev::open(&p0_p1_dev, false).unwrap();
    assert!(block_on(read_best(&d0_p1_fdev, None)).unwrap().is_none());
    assert!(block_on(read_best(&d1_p1_fdev, None)).unwrap().is_none());
    assert_eq!(d0_p1_fdev.len_bytes(), d1_p1_fdev.len_bytes());
    assert_eq!(p0_p1_fdev.len_bytes(), d0_p1_fdev.len_bytes());

    for (p2_dev, expected_role) in [
        (&d0_p2_dev, MemberRole::Data),
        (&d1_p2_dev, MemberRole::Data),
        (&p0_p2_dev, MemberRole::Parity),
    ] {
        let p2_fdev = FileDev::open(p2_dev, false).unwrap();
        assert_eq!(p2_fdev.len_bytes(), DEFAULT_META_PARTITION_BYTES);
        let expect_guid = PoolGuid::try_new(report.array_guid).unwrap();
        let doc = block_on(read_best(&p2_fdev, Some(&expect_guid)))
            .unwrap()
            .expect("Partition 2 ConfigMirror doc missing");
        assert_eq!(doc.meta.array_name, "sympool");
        assert_eq!(doc.meta.config_placement, ConfigPlacement::All);
        assert_eq!(doc.meta.members.len(), 3);
        assert!(
            doc.meta
                .members
                .iter()
                .any(|m| m.role() == expected_role && m.has_config())
        );
    }

    // ---- Delete host `pools_dir` AND omit `p0` (P=1): surviving data disks MUST still
    //      yield the complete `ArrayMeta` from their Partition 2! ----
    fs::remove_dir_all(&pools_dir).expect("delete host pools_dir");
    assert_eq!(
        classify_pool_locality(report.array_guid, std::slice::from_ref(&pools_dir)),
        PoolLocality::Foreign
    );

    let surviving_scan = dir.path().join("surviving_by_id");
    fs::create_dir_all(&surviving_scan).unwrap();
    symlink(loop_d0.path(), surviving_scan.join("disk-d0")).unwrap();
    symlink(&d0_p1_dev, surviving_scan.join("disk-d0-part1")).unwrap();
    symlink(&d0_p2_dev, surviving_scan.join("disk-d0-part2")).unwrap();
    symlink(loop_d1.path(), surviving_scan.join("disk-d1")).unwrap();
    symlink(&d1_p1_dev, surviving_scan.join("disk-d1-part1")).unwrap();
    symlink(&d1_p2_dev, surviving_scan.join("disk-d1-part2")).unwrap();

    let discovered = discover_all_pools(
        &run_dir,
        std::slice::from_ref(&pools_dir),
        Some(&surviving_scan),
        false,
    )
    .expect("discover_all_pools with p0 omitted and host pools_dir deleted");
    let kp = discovered
        .iter()
        .find(|p| p.pool_guid == report.array_guid)
        .expect("sympool discovered from surviving data disks without p0 or host config");
    assert_eq!(kp.pool_name, "sympool");
    assert_eq!(kp.locality, PoolLocality::Foreign);
    let disc_meta = kp.meta.as_ref().expect("discovered ArrayMeta");
    assert_eq!(disc_meta.config_placement, ConfigPlacement::All);
    assert_eq!(disc_meta.members.len(), 3);

    // Even a SINGLE surviving data disk whole-device symlink (no p0, no d1, no host store)
    // still recovers the full ArrayMeta!
    let single_d0_scan = dir.path().join("single_d0_scan");
    fs::create_dir_all(&single_d0_scan).unwrap();
    symlink(loop_d0.path(), single_d0_scan.join("disk-d0")).unwrap();
    let single_groups = probe_pools_in(Some(&single_d0_scan)).expect("probe_pools_in on single d0");
    let single_grp = single_groups
        .get(&report.array_guid)
        .expect("sympool discovered from single surviving d0");
    assert_eq!(single_grp.meta.array_name, "sympool");
    assert_eq!(single_grp.meta.members.len(), 3);

    drop((loop_d0, loop_d1, loop_p0));

    // ---- Part 2: Keep-existing-data Partition 2 append without touching Partition 1 ----
    let db_img = dir.path().join("append_data.img");
    create_sized_file(&db_img, RAW_DISK_BYTES).unwrap();

    let db_specs = plan_existing_single_part_gpt(
        RAW_DISK_BYTES,
        lbs,
        "adopted-p1",
        DEFAULT_META_PARTITION_BYTES,
    )
    .unwrap();
    let db_tbl_before = write_and_verify_gpt_file(&db_img, RAW_DISK_BYTES, lbs, &db_specs).unwrap();
    let db_p1 = db_tbl_before
        .find_unique_by_type(&LINUX_FILESYSTEM_TYPE_GUID_BYTES)
        .unwrap();

    // Write sentinel payload inside data P1 and record its bytes before appending P2.
    let sentinel = marker(0xB1);
    {
        let f = OpenOptions::new().write(true).open(&db_img).unwrap();
        f.write_all_at(&sentinel, db_p1.start_bytes(lbs) + MARK_OFF)
            .unwrap();
        f.sync_data().unwrap();
    }
    let p1_bytes_before = read_range(
        &db_img,
        db_p1.start_bytes(lbs),
        db_p1.len_bytes(lbs) as usize,
    )
    .unwrap();

    let appended = plan_append_meta_partition(&db_tbl_before, "sym").unwrap();
    let db_f = OpenOptions::new()
        .read(true)
        .write(true)
        .open(&db_img)
        .unwrap();
    let db_tbl_after = write_gpt_layout(
        &db_f,
        RAW_DISK_BYTES,
        lbs,
        db_tbl_before.disk_guid,
        &appended.all_partitions,
    )
    .unwrap();
    assert_eq!(db_tbl_after.disk_guid, db_tbl_before.disk_guid);
    assert_eq!(
        db_tbl_after.find_by_part_uuid(db_p1.part_uuid_guid()),
        Some(db_p1)
    );

    let loop_db = LoopDev::attach_partscan(&db_img).expect("losetup appended data");
    let _db_p1_dev = loop_db.wait_part(1).expect("loop appended p1");
    let db_p2_dev = loop_db.wait_part(2).expect("loop appended p2");
    sfdisk_verify(loop_db.path()).expect("sfdisk --verify appended GPT");
    assert_eq!(
        FileDev::open(&db_p2_dev, false).unwrap().len_bytes(),
        DEFAULT_META_PARTITION_BYTES
    );

    drop(loop_db);
    let p1_bytes_after = read_range(
        &db_img,
        db_p1.start_bytes(lbs),
        db_p1.len_bytes(lbs) as usize,
    )
    .unwrap();
    assert_eq!(
        p1_bytes_after, p1_bytes_before,
        "Partition 1 payload must be byte-for-byte untouched after appending Partition 2"
    );
}

// ============================================================================
// 2. Keep-Existing-Data XFS Adoption Conformance (`--config-placement all --keep-existing-data`)
// ============================================================================

#[test]
#[ignore]
fn doc1_zero_touch_xfs_adopt_conformance() {
    env_logger::try_init().ok();
    let dir = tempfile::Builder::new()
        .prefix("ferraid-doc1-adopt-")
        .tempdir_in(ferraid_test::scratch_base())
        .expect("scratch dir");
    let pools_dir = dir.path().join("pools");
    let lbs = 512u64;

    // 1. Create a pre-populated 400 MiB GPT XFS data disk with 16 MiB free tail space.
    let data_img = dir.path().join("existing_xfs.img");
    create_sized_file(&data_img, XFS_DISK_BYTES).unwrap();
    let d_init_specs = plan_existing_single_part_gpt(
        XFS_DISK_BYTES,
        lbs,
        "existing-xfs",
        DEFAULT_META_PARTITION_BYTES,
    )
    .unwrap();
    let d_tbl_before =
        write_and_verify_gpt_file(&data_img, XFS_DISK_BYTES, lbs, &d_init_specs).unwrap();
    let d_p1_before = d_tbl_before
        .find_unique_by_type(&LINUX_FILESYSTEM_TYPE_GUID_BYTES)
        .unwrap();
    let d_p1_len = d_p1_before.len_bytes(lbs);

    let loop_d = LoopDev::attach_partscan(&data_img).expect("attach data loop");
    let d_p1_dev = loop_d.wait_part(1).expect("data p1");

    let wl_initial = small_workload(0xAD01);
    test_fs::mkfs(&d_p1_dev, FsType::Xfs).expect("mkfs.xfs on existing disk");
    {
        let mp = tempfile::tempdir().unwrap();
        let mnt = test_fs::mount(&d_p1_dev, mp.path()).expect("mount initial XFS");
        workload::run_workload(mnt.path(), &wl_initial).expect("populate initial XFS");
        mnt.unmount().expect("unmount initial XFS");
    }
    xfs_repair_check(&d_p1_dev).expect("initial xfs_repair -n");
    let sha_p1_before = sha256_path(&d_p1_dev).unwrap();

    // 2. Format via real `format_pool_with_options(ConfigPlacement::All, DataInitMode::Adopt)`
    //    (the backing path of `ferraid pool create --config-placement all --keep-existing-data`)
    //    paired with an equal-sized 400 MiB blank parity disk.
    let parity_img = dir.path().join("parity_adopt.img");
    create_sized_file(&parity_img, XFS_DISK_BYTES).unwrap();
    let loop_p = LoopDev::attach_partscan(&parity_img).expect("attach parity loop");

    let report = format_pool_with_options(
        "adoptpool",
        &[loop_d.path().to_path_buf()],
        &[loop_p.path().to_path_buf()],
        DEFAULT_GRANULE_SIZE,
        RIG_REGION_SIZE,
        &CreateOptions {
            config_placement: ConfigPlacement::All,
            data_init: DataInitMode::Adopt,
            host_config_dirs: vec![pools_dir.clone()],
            ..Default::default()
        },
    )
    .expect("format All pool with --keep-existing-data");

    let d_p2_dev = loop_d.wait_part(2).expect("adopted data p2");
    let p_p1_dev = loop_p.wait_part(1).expect("parity p1");
    let p_p2_dev = loop_p.wait_part(2).expect("parity p2");

    // Verify DiskGUID + Partition 1 bounds preserved, GPT passes sfdisk, and P1 bytes
    // are bit-for-bit identical immediately after Partition 2 append!
    let d_tbl_after = read_gpt_at(&File::open(loop_d.path()).unwrap(), XFS_DISK_BYTES, lbs, 1)
        .unwrap()
        .unwrap();
    assert_eq!(d_tbl_after.disk_guid, d_tbl_before.disk_guid);
    assert_eq!(
        d_tbl_after.find_by_part_uuid(d_p1_before.part_uuid_guid()),
        Some(d_p1_before)
    );
    assert_eq!(
        FileDev::open(&p_p1_dev, false).unwrap().len_bytes(),
        d_p1_len
    );
    sfdisk_verify(loop_d.path()).expect("sfdisk --verify adopted data disk");
    sfdisk_verify(loop_p.path()).expect("sfdisk --verify parity disk");

    flush_bufs(&d_p1_dev).expect("flushbufs d_p1_dev");
    assert_eq!(
        sha256_path(&d_p1_dev).unwrap(),
        sha_p1_before,
        "Partition 1 bytes MUST be bit-for-bit identical after --keep-existing-data"
    );
    let expect_guid = PoolGuid::try_new(report.array_guid).unwrap();
    assert!(
        block_on(read_best(
            &FileDev::open(&d_p2_dev, false).unwrap(),
            Some(&expect_guid)
        ))
        .unwrap()
        .is_some_and(|doc| {
            doc.meta
                .members
                .iter()
                .any(|m| m.role() == MemberRole::Data && m.has_config())
        }),
        "adopted data disk must carry Partition 2 ConfigPage"
    );
    assert!(
        block_on(read_best(
            &FileDev::open(&p_p2_dev, false).unwrap(),
            Some(&expect_guid)
        ))
        .unwrap()
        .is_some_and(|doc| {
            doc.meta
                .members
                .iter()
                .any(|m| m.role() == MemberRole::Parity && m.has_config())
        }),
        "parity disk must carry Partition 2 ConfigPage"
    );

    // Direct ejected read-only mount BEFORE even starting ublk works cleanly!
    {
        let mp = tempfile::tempdir().unwrap();
        let mnt = test_fs::mount_ro_norecovery(&d_p1_dev, mp.path())
            .expect("direct RO ejected mount after --keep-existing-data");
        assert_eq!(
            workload::verify_workload(mnt.path(), &wl_initial).unwrap(),
            wl_initial.num_files
        );
        mnt.unmount().expect("unmount direct RO ejected");
    }

    let devices = vec![loop_d.path().to_path_buf(), loop_p.path().to_path_buf()];

    // 3. Phase A: Read-only ublk boot -> verify initial XFS -> raw P1 SHA-256 unchanged!
    {
        let mut opts = StartOptions::for_pool("adoptpool");
        opts.host_config_dirs = vec![pools_dir.clone()];
        opts.read_only = true;
        let handle =
            start_array_with_options(&devices, opts).expect("start adopted pool read-only");
        assert!(handle.read_only);
        let vdev0 = handle.vdevs()[0].bdev_path.clone();
        let mp = tempfile::tempdir().unwrap();
        let mnt = test_fs::mount_ro_norecovery(&vdev0, mp.path()).expect("mount RO ublk");
        let verified = workload::verify_workload(mnt.path(), &wl_initial).expect("verify initial");
        assert_eq!(verified, wl_initial.num_files);
        mnt.unmount().expect("unmount RO ublk");
        handle.stop().expect("stop RO");
    }

    assert_eq!(
        sha256_path(&d_p1_dev).unwrap(),
        sha_p1_before,
        "adopted XFS Partition 1 SHA-256 MUST be byte-for-byte identical after RO adopt"
    );
    xfs_repair_check(&d_p1_dev).expect("xfs_repair -n after RO adopt");
    assert!(
        block_on(read_best(&FileDev::open(&d_p1_dev, false).unwrap(), None))
            .unwrap()
            .is_none()
    );

    // 4. Phase B: R/W boot (initial sync computes parity from adopted XFS) ->
    //    verify existing files + write new files -> rebuild parity -> degrade d0
    //    and prove parity reconstructs all XFS files!
    let wl_extra = WorkloadConfig {
        seed: 0xAD02,
        num_files: 10,
        min_file_size: 4096,
        max_file_size: 64 * 1024,
    };
    {
        let mut opts = StartOptions::for_pool("adoptpool");
        opts.host_config_dirs = vec![pools_dir.clone()];
        let handle = start_array_with_options(&devices, opts).expect("start adopted pool R/W");
        assert!(!handle.was_clean, "first R/W boot runs initial parity sync");
        assert!(handle.recovered_regions > 0);

        let vdev0 = handle.vdevs()[0].bdev_path.clone();
        {
            let mp = tempfile::tempdir().unwrap();
            let mnt = test_fs::mount(&vdev0, mp.path()).expect("mount adopted XFS R/W");
            assert_eq!(
                workload::verify_workload(mnt.path(), &wl_initial).unwrap(),
                wl_initial.num_files
            );
            let extra_dir = mnt.path().join("post_adopt");
            fs::create_dir_all(&extra_dir).unwrap();
            workload::run_workload(&extra_dir, &wl_extra).expect("write post-adopt files");
            mnt.unmount().expect("unmount R/W");
        }

        // Fail & rebuild parity disk parity-0, then fail data-0 to prove parity holds full XFS truth!
        handle.fail("parity-0").expect("fail parity-0");
        handle.reattach("parity-0").expect("reattach parity-0");
        let rep = handle.wait_rebuild().expect("rebuild parity-0");
        assert!(rep.ok(), "rebuild parity-0 failed: {rep:?}");

        handle
            .fail("data-0")
            .expect("fail data-0 for degraded XFS read");
        flush_bufs(&vdev0).expect("flushbufs vdev0");
        {
            let mp = tempfile::tempdir().unwrap();
            let mnt = test_fs::mount_ro_norecovery(&vdev0, mp.path())
                .expect("mount degraded XFS from rebuilt parity");
            assert_eq!(
                workload::verify_workload(mnt.path(), &wl_initial).unwrap(),
                wl_initial.num_files
            );
            assert_eq!(
                workload::verify_workload(&mnt.path().join("post_adopt"), &wl_extra).unwrap(),
                wl_extra.num_files
            );
            mnt.unmount().expect("unmount degraded XFS");
        }

        handle.stop().expect("stop R/W");
    }

    // 5. Verify direct raw mount of Partition 1 without ferraid sees both initial & new files!
    assert!(
        block_on(read_best(&FileDev::open(&d_p1_dev, false).unwrap(), None))
            .unwrap()
            .is_none()
    );
    xfs_repair_check(&d_p1_dev).expect("xfs_repair -n after R/W adopt");
    {
        let mp = tempfile::tempdir().unwrap();
        let mnt = test_fs::mount_ro_norecovery(&d_p1_dev, mp.path())
            .expect("direct raw mount without ferraid");
        assert_eq!(
            workload::verify_workload(mnt.path(), &wl_initial).unwrap(),
            wl_initial.num_files
        );
        assert_eq!(
            workload::verify_workload(&mnt.path().join("post_adopt"), &wl_extra).unwrap(),
            wl_extra.num_files
        );
        mnt.unmount().expect("unmount direct raw XFS");
    }
}

// ============================================================================
// 3. Pre-Flight Guards Block Mounted, Held, Duplicate & Foreign Disks
// ============================================================================

#[test]
#[ignore]
fn doc1_preflight_blocks_mounted_and_held_disks() {
    env_logger::try_init().ok();
    let dir = tempfile::Builder::new()
        .prefix("ferraid-doc1-preflight-")
        .tempdir_in(ferraid_test::scratch_base())
        .expect("scratch dir");
    let lbs = 512u64;

    // Disk 1: 400 MiB GPT disk with formatted XFS Partition 1.
    let mnt_img = dir.path().join("mounted_xfs.img");
    create_sized_file(&mnt_img, XFS_DISK_BYTES).unwrap();
    let specs = plan_existing_single_part_gpt(XFS_DISK_BYTES, lbs, "pf-xfs", 0).unwrap();
    write_and_verify_gpt_file(&mnt_img, XFS_DISK_BYTES, lbs, &specs).unwrap();

    let loop_m = LoopDev::attach_partscan(&mnt_img).expect("attach mounted disk loop");
    let loop_m_p1 = loop_m.wait_part(1).expect("mounted disk p1");
    test_fs::mkfs(&loop_m_p1, FsType::Xfs).expect("mkfs.xfs");

    // Disk 2: 64 MiB blank disk for dm-linear holder guard.
    let held_img = dir.path().join("held_dm.img");
    create_sized_file(&held_img, RAW_DISK_BYTES).unwrap();
    let loop_h = LoopDev::attach_raw(&held_img).expect("attach held disk loop");

    // (a) Duplicate canonical device & parent+child rejection.
    assert!(
        dedup_canonical_devices(&[loop_h.path().to_path_buf(), loop_h.path().to_path_buf()])
            .is_err(),
        "duplicate block device must be rejected"
    );
    assert!(
        dedup_canonical_devices(&[loop_m.path().to_path_buf(), loop_m_p1.clone()]).is_err(),
        "parent whole-disk paired with child partition must be rejected"
    );

    // (b) Mounted partition & parent whole disk unconditionally refused EVEN WITH force=true!
    {
        let mp = tempfile::tempdir().unwrap();
        let mnt = test_fs::mount(&loop_m_p1, mp.path()).expect("mount XFS");

        let force_opts = PreflightOpts {
            force: true,
            ..Default::default()
        };
        assert!(
            preflight_and_lock::<ReadOnly>(&loop_m_p1, TargetRole::DataAdd, force_opts).is_err(),
            "mounted partition MUST be refused even with --force"
        );
        assert!(
            preflight_and_lock::<ReadOnly>(&loop_m_p1, TargetRole::Parity, force_opts).is_err(),
            "mounted partition as parity MUST be refused even with --force"
        );
        assert!(
            preflight_and_lock::<ReadOnly>(loop_m.path(), TargetRole::Parity, force_opts).is_err(),
            "parent whole disk of mounted partition MUST be refused even with --force"
        );

        mnt.unmount().expect("unmount XFS");
    }

    // (c) Device-mapper linear holder unconditionally refused EVEN WITH force=true!
    {
        let sectors = blockdev_getsz(loop_h.path()).expect("blockdev --getsz");
        let dm_name = unique_name("ferraid-pf");
        let linear_table = format!("0 {sectors} linear {} 0", loop_h.path().display());
        let dm = DmDevice::create(&dm_name, &linear_table).expect("dmsetup create");
        let force_opts = PreflightOpts {
            force: true,
            ..Default::default()
        };
        assert!(
            preflight_and_lock::<ReadOnly>(loop_h.path(), TargetRole::Parity, force_opts).is_err(),
            "dm-held disk MUST be refused as parity even with --force"
        );
        assert!(
            preflight_and_lock::<ReadOnly>(loop_h.path(), TargetRole::DataReplace, force_opts)
                .is_err(),
            "dm-held disk MUST be refused as replace target even with --force"
        );
        drop(dm);
    }

    // Once dm holder is removed, blank disk passes cleanly.
    let blank_rep =
        preflight_and_lock::<ReadOnly>(loop_h.path(), TargetRole::Parity, PreflightOpts::default())
            .expect("blank unheld disk must pass preflight")
            .into_parts()
            .1;
    assert_eq!(blank_rep.action, PlannedAction::FormatTarget);
    assert!(blank_rep.signatures.is_empty());

    // (d) Unmounted XFS partition: refused without adopt/force, permitted with adopt=true!
    assert!(
        preflight_and_lock::<ReadOnly>(&loop_m_p1, TargetRole::DataAdd, PreflightOpts::default())
            .is_err(),
        "unmounted XFS must be refused with adopt=false, force=false"
    );
    assert!(
        preflight_and_lock::<ReadOnly>(&loop_m_p1, TargetRole::Parity, PreflightOpts::default())
            .is_err(),
        "unmounted XFS must be refused as parity without force"
    );
    let adopt_rep = preflight_and_lock::<ReadOnly>(
        &loop_m_p1,
        TargetRole::DataAdd,
        PreflightOpts {
            adopt: true,
            ..Default::default()
        },
    )
    .expect("unmounted XFS must be permitted with adopt=true")
    .into_parts()
    .1;
    assert_eq!(adopt_rep.action, PlannedAction::AdoptZeroTouch);
    assert_eq!(
        adopt_rep.fs_sig.as_ref().map(|f| &f.kind),
        Some(&FsKind::Xfs)
    );
    assert!(
        adopt_rep
            .signatures
            .iter()
            .any(|s| matches!(s, ForeignSignature::Filesystem(f) if f.kind == FsKind::Xfs))
    );
    let force_rep = preflight_and_lock::<ReadOnly>(
        &loop_m_p1,
        TargetRole::DataAdd,
        PreflightOpts {
            force: true,
            ..Default::default()
        },
    )
    .expect("unmounted XFS with force=true must permit wipe")
    .into_parts()
    .1;
    assert_eq!(force_rep.action, PlannedAction::CreateFreshGpt);
}

// ============================================================================
// 4. Foreign Pool Import Round-Trip
// ============================================================================

#[test]
#[ignore]
fn doc1_foreign_import_roundtrip() {
    env_logger::try_init().ok();
    let dir = tempfile::Builder::new()
        .prefix("ferraid-doc1-foreign-")
        .tempdir_in(ferraid_test::scratch_base())
        .expect("scratch dir");
    let pools_dir = dir.path().join("pools");
    let lbs = 512u64;

    let d0_img = dir.path().join("d0.img");
    let d1_img = dir.path().join("d1.img");
    let p0_img = dir.path().join("p0.img");
    for p in [&d0_img, &d1_img, &p0_img] {
        create_sized_file(p, RAW_DISK_BYTES).unwrap();
    }

    let d0_tbl = write_and_verify_gpt_file(
        &d0_img,
        RAW_DISK_BYTES,
        lbs,
        &plan_member_gpt(
            RAW_DISK_BYTES,
            lbs,
            MemberRole::Data,
            "ferraid-data-f",
            "foreignpool",
            true,
            DEFAULT_META_PARTITION_BYTES,
        )
        .unwrap()
        .partitions(),
    )
    .unwrap();
    let d1_tbl = write_and_verify_gpt_file(
        &d1_img,
        RAW_DISK_BYTES,
        lbs,
        &plan_member_gpt(
            RAW_DISK_BYTES,
            lbs,
            MemberRole::Data,
            "ferraid-data-f",
            "foreignpool",
            true,
            DEFAULT_META_PARTITION_BYTES,
        )
        .unwrap()
        .partitions(),
    )
    .unwrap();
    let p0_tbl = write_and_verify_gpt_file(
        &p0_img,
        RAW_DISK_BYTES,
        lbs,
        &plan_member_gpt(
            RAW_DISK_BYTES,
            lbs,
            MemberRole::Parity,
            "ferraid-parity-f",
            "foreignpool",
            true,
            DEFAULT_META_PARTITION_BYTES,
        )
        .unwrap()
        .partitions(),
    )
    .unwrap();

    let loop_d0 = LoopDev::attach_partscan(&d0_img).unwrap();
    let loop_d1 = LoopDev::attach_partscan(&d1_img).unwrap();
    let loop_p0 = LoopDev::attach_partscan(&p0_img).unwrap();
    let d0_p1 = loop_d0.wait_part(1).unwrap();
    let _ = d0_p1;
    let d0_p2 = loop_d0.wait_part(2).unwrap();
    let d1_p1 = loop_d1.wait_part(1).unwrap();
    let _ = d1_p1;
    let d1_p2 = loop_d1.wait_part(2).unwrap();
    let p0_p1 = loop_p0.wait_part(1).unwrap();
    let _ = p0_p1;
    let p0_p2 = loop_p0.wait_part(2).unwrap();

    let p0_p1_part = p0_tbl.find_by_type(&FERRAID_PARITY_TYPE_GUID_BYTES)[0];
    let p1_len = p0_p1_part.len_bytes(lbs);

    let intent_dir = dir.path().join("intents");
    let (array_guid, p_guids) = format_gpt_on_p2(
        "foreignpool",
        &pools_dir,
        &intent_dir,
        &[
            DataLoopSpec {
                p1_len,
                part_uuid: d0_tbl
                    .find_unique_by_type(&LINUX_FILESYSTEM_TYPE_GUID_BYTES)
                    .unwrap()
                    .part_uuid_guid(),
                meta_part_uuid: d0_tbl.find_by_type(&FERRAID_META_TYPE_GUID_BYTES)[0]
                    .part_uuid_guid(),
                p2_dev_path: d0_p2.clone(),
            },
            DataLoopSpec {
                p1_len,
                part_uuid: d1_tbl
                    .find_unique_by_type(&LINUX_FILESYSTEM_TYPE_GUID_BYTES)
                    .unwrap()
                    .part_uuid_guid(),
                meta_part_uuid: d1_tbl.find_by_type(&FERRAID_META_TYPE_GUID_BYTES)[0]
                    .part_uuid_guid(),
                p2_dev_path: d1_p2.clone(),
            },
        ],
        &[ParityLoopSpec {
            p1_len,
            part_uuid: p0_p1_part.part_uuid_guid(),
            meta_part_uuid: p0_tbl.find_by_type(&FERRAID_META_TYPE_GUID_BYTES)[0].part_uuid_guid(),
            p2_dev_path: p0_p2.clone(),
        }],
        RIG_REGION_SIZE,
    )
    .unwrap();

    let devices = vec![
        loop_d0.path().to_path_buf(),
        loop_d1.path().to_path_buf(),
        loop_p0.path().to_path_buf(),
    ];
    let m0 = marker(0x41);
    let m1 = marker(0x42);

    // 1. Initial boot, write markers, clean stop (parity clean at epoch 0).
    {
        let mut opts = StartOptions::for_pool("foreignpool");
        opts.host_config_dirs = vec![pools_dir.clone()];
        opts.intent_log_dir = Some(intent_dir.clone());
        let handle = start_array_with_options(&devices, opts).expect("initial local boot");
        write_marker(&handle.vdevs()[0].bdev_path, MARK_OFF, &m0).unwrap();
        write_marker(&handle.vdevs()[1].bdev_path, MARK_OFF, &m1).unwrap();
        handle.stop().expect("clean stop");
    }

    // 2. Wipe host config dir -> pool is now Foreign!
    let pool_host_dir = pools_dir.join(array_guid.to_hex());
    fs::remove_dir_all(&pool_host_dir).expect("delete host pool config dir");
    assert_eq!(
        classify_pool_locality(array_guid, std::slice::from_ref(&pools_dir)),
        PoolLocality::Foreign
    );

    // Default start MUST refuse Foreign pool without creating local config.img.
    let mut foreign_opts = StartOptions::for_pool("foreignpool");
    foreign_opts.host_config_dirs = vec![pools_dir.clone()];
    foreign_opts.intent_log_dir = Some(intent_dir.clone());
    foreign_opts.allow_foreign = false;
    let err = match start_array_with_options(&devices, foreign_opts) {
        Ok(_) => panic!("foreign pool MUST be refused when allow_foreign=false"),
        Err(e) => e,
    };
    assert!(
        format!("{err:#}").contains("FOREIGN"),
        "expected FOREIGN refusal, got {err:#}"
    );
    assert!(
        !pool_host_dir.join(CONFIG_IMG_FILENAME).exists(),
        "refused foreign boot must not materialize local config.img"
    );

    // 3. Explicit foreign import: materialize host config.img + bump_all_parity_epochs + commit!
    {
        let host_cfg = pool_host_dir.join(CONFIG_IMG_FILENAME);
        create_or_ensure_config_img(&host_cfg).unwrap();
        let d0_p2_fdev = FileDev::open(&d0_p2, true).unwrap();
        let d1_p2_fdev = FileDev::open(&d1_p2, true).unwrap();
        let p0_p2_fdev = FileDev::open(&p0_p2, true).unwrap();
        let host_fdev = FileDev::open(&host_cfg, true).unwrap();
        let expect_guid = PoolGuid::try_new(array_guid).unwrap();
        let d0_meta_uuid = d0_tbl.find_by_type(&FERRAID_META_TYPE_GUID_BYTES)[0]
            .meta_part_uuid()
            .unwrap();
        let d1_meta_uuid = d1_tbl.find_by_type(&FERRAID_META_TYPE_GUID_BYTES)[0]
            .meta_part_uuid()
            .unwrap();
        let p0_meta_uuid = p0_tbl.find_by_type(&FERRAID_META_TYPE_GUID_BYTES)[0]
            .meta_part_uuid()
            .unwrap();
        let (mut mirror, _rep) = block_on(ConfigMirror::assemble(
            vec![
                (d0_p2_fdev, ReplicaId::Disk(d0_meta_uuid)),
                (d1_p2_fdev, ReplicaId::Disk(d1_meta_uuid)),
                (p0_p2_fdev, ReplicaId::Disk(p0_meta_uuid)),
                (host_fdev, ReplicaId::Host(0)),
            ],
            Some(&expect_guid),
        ))
        .expect("assemble foreign Partition 2s into host config.img");
        let seq = block_on(mirror.update(|m| {
            let bumped = m.bump_all_parity_epochs().expect("bump_all_parity_epochs");
            assert_eq!(bumped, 1);
        }))
        .expect("commit bumped parity_epoch for foreign import");
        assert_eq!(seq, 2);
    }

    assert_eq!(
        classify_pool_locality(array_guid, std::slice::from_ref(&pools_dir)),
        PoolLocality::Local
    );
    let imported_cfg = read_verified_config_img(&pool_host_dir.join(CONFIG_IMG_FILENAME))
        .expect("imported host config.img valid");
    assert_eq!(imported_cfg.seqno, 2);
    assert_eq!(
        imported_cfg
            .meta
            .members
            .iter()
            .find(|m| m.label() == "parity-0")
            .unwrap()
            .parity_epoch(),
        1
    );

    // Layer 2 check: prior clean epoch-0 IntentLog is now rejected when expecting epoch 1.
    {
        let ipath = pool_intent_path(&intent_dir, &array_guid.to_hex(), &p_guids[0].to_hex());
        let idev = FileDev::open(&ipath, false).unwrap();
        let exp1 = intent_params_with_epoch(array_guid.0, p_guids[0].0, RIG_REGION_SIZE, p1_len, 1);
        assert!(
            block_on(open_parity_intent(idev, array_guid.0, Some(&exp1)))
                .unwrap()
                .is_none(),
            "prior epoch-0 clean log must be rejected after foreign import epoch bump"
        );
    }

    // 4. Local boot succeeds with allow_foreign=false, triggers forced resync, and preserves data!
    {
        let mut opts = StartOptions::for_pool("foreignpool");
        opts.host_config_dirs = vec![pools_dir.clone()];
        opts.intent_log_dir = Some(intent_dir.clone());
        opts.allow_foreign = false;
        let handle =
            start_array_with_options(&devices, opts).expect("local boot after foreign import");
        assert!(
            !handle.was_clean && handle.recovered_regions > 0,
            "foreign import with bumped parity_epoch MUST force full parity resync"
        );
        assert_eq!(
            read_dev(&handle.vdevs()[0].bdev_path, MARK_OFF, MARK_LEN).unwrap(),
            m0
        );
        assert_eq!(
            read_dev(&handle.vdevs()[1].bdev_path, MARK_OFF, MARK_LEN).unwrap(),
            m1
        );
        let scrub = handle.scrub().expect("scrub after import resync");
        assert_eq!(scrub.scrub_report().unwrap().repaired_parity, 0);
        handle.stop().expect("clean stop after import");
    }

    // 5. Subsequent local reboot is clean with 0 regions recovered.
    {
        let mut opts = StartOptions::for_pool("foreignpool");
        opts.host_config_dirs = vec![pools_dir];
        opts.intent_log_dir = Some(intent_dir);
        opts.allow_foreign = false;
        let handle = start_array_with_options(&devices, opts).expect("clean local reboot");
        assert!(handle.was_clean);
        assert_eq!(handle.recovered_regions, 0);
        handle.stop().expect("clean stop");
    }
}

// ============================================================================
// 5. Degraded R/W Stale-Parity Fence vs `--read-only`
// ============================================================================

#[test]
#[ignore]
fn doc1_degraded_rw_stale_parity_fence_vs_read_only() {
    env_logger::try_init().ok();
    let dir = tempfile::Builder::new()
        .prefix("ferraid-doc1-fence-")
        .tempdir_in(ferraid_test::scratch_base())
        .expect("scratch dir");
    let pools_dir = dir.path().join("pools");
    let lbs = 512u64;

    // 400 MiB symmetric GPT disks (P1 = 382 MiB, plenty for real XFS).
    let d0_img = dir.path().join("d0.img");
    let p0_img = dir.path().join("p0.img");
    create_sized_file(&d0_img, XFS_DISK_BYTES).unwrap();
    create_sized_file(&p0_img, XFS_DISK_BYTES).unwrap();

    let d0_tbl = write_and_verify_gpt_file(
        &d0_img,
        XFS_DISK_BYTES,
        lbs,
        &plan_member_gpt(
            XFS_DISK_BYTES,
            lbs,
            MemberRole::Data,
            "ferraid-data-fp",
            "fencepool",
            true,
            DEFAULT_META_PARTITION_BYTES,
        )
        .unwrap()
        .partitions(),
    )
    .unwrap();
    let p0_tbl = write_and_verify_gpt_file(
        &p0_img,
        XFS_DISK_BYTES,
        lbs,
        &plan_member_gpt(
            XFS_DISK_BYTES,
            lbs,
            MemberRole::Parity,
            "ferraid-parity-fp",
            "fencepool",
            true,
            DEFAULT_META_PARTITION_BYTES,
        )
        .unwrap()
        .partitions(),
    )
    .unwrap();

    let loop_d0 = LoopDev::attach_partscan(&d0_img).unwrap();
    let loop_p0 = LoopDev::attach_partscan(&p0_img).unwrap();
    let d0_p1 = loop_d0.wait_part(1).unwrap();
    let _ = d0_p1;
    let d0_p2 = loop_d0.wait_part(2).unwrap();
    let p0_p1 = loop_p0.wait_part(1).unwrap();
    let _ = p0_p1;
    let p0_p2 = loop_p0.wait_part(2).unwrap();

    let p0_p1_part = p0_tbl.find_by_type(&FERRAID_PARITY_TYPE_GUID_BYTES)[0];
    let p1_len = p0_p1_part.len_bytes(lbs);

    let (array_guid, p_guids) = format_gpt_on_p2(
        "fencepool",
        &pools_dir,
        &pools_dir,
        &[DataLoopSpec {
            p1_len,
            part_uuid: d0_tbl
                .find_unique_by_type(&LINUX_FILESYSTEM_TYPE_GUID_BYTES)
                .unwrap()
                .part_uuid_guid(),
            meta_part_uuid: d0_tbl.find_by_type(&FERRAID_META_TYPE_GUID_BYTES)[0].part_uuid_guid(),
            p2_dev_path: d0_p2.clone(),
        }],
        &[ParityLoopSpec {
            p1_len,
            part_uuid: p0_p1_part.part_uuid_guid(),
            meta_part_uuid: p0_tbl.find_by_type(&FERRAID_META_TYPE_GUID_BYTES)[0].part_uuid_guid(),
            p2_dev_path: p0_p2.clone(),
        }],
        RIG_REGION_SIZE,
    )
    .unwrap();

    let all_devs = vec![loop_d0.path().to_path_buf(), loop_p0.path().to_path_buf()];
    let degraded_devs = vec![loop_d0.path().to_path_buf()];
    let cfg_path = pools_dir
        .join(array_guid.to_hex())
        .join(CONFIG_IMG_FILENAME);
    let wl_v1 = small_workload(0xFE01);
    let wl_post = WorkloadConfig {
        seed: 0xFE02,
        num_files: 12,
        min_file_size: 4096,
        max_file_size: 64 * 1024,
    };

    // 1. Initial boot: mkfs.xfs + populate wl_v1 + clean stop.
    {
        let mut opts = StartOptions::for_pool("fencepool");
        opts.host_config_dirs = vec![pools_dir.clone()];
        let handle = start_array_with_options(&all_devs, opts).expect("initial boot");
        let vdev0 = handle.vdevs()[0].bdev_path.clone();
        test_fs::mkfs(&vdev0, FsType::Xfs).expect("mkfs.xfs");
        let mp = tempfile::tempdir().unwrap();
        let mnt = test_fs::mount(&vdev0, mp.path()).expect("mount v1");
        workload::run_workload(mnt.path(), &wl_v1).expect("run wl_v1");
        mnt.unmount().expect("unmount v1");
        handle.stop().expect("clean stop #1");
    }

    // One healthy reboot to verify clean restart after mkfs.xfs.
    {
        let mut opts = StartOptions::for_pool("fencepool");
        opts.host_config_dirs = vec![pools_dir.clone()];
        let handle =
            start_array_with_options(&all_devs, opts).expect("healthy reboot after mkfs.xfs");
        assert!(handle.was_clean);
        assert_eq!(handle.recovered_regions, 0);
        handle.stop().expect("clean stop #2");
    }

    let base_cfg = read_verified_config_img(&cfg_path).expect("base config.img");
    let seqno_base = base_cfg.seqno;
    let base_p0 = base_cfg
        .meta
        .members
        .iter()
        .find(|m| m.label() == "parity-0")
        .unwrap();
    assert_eq!(base_p0.state, MemberState::Ok);
    assert_eq!(base_p0.parity_epoch(), 0);

    // ---- Part A: Degraded `--read-only` boot with sole parity parity-0 ABSENT ----
    {
        let mut opts = StartOptions::for_pool("fencepool");
        opts.allow_degraded = true;
        opts.read_only = true;
        opts.host_config_dirs = vec![pools_dir.clone()];
        let handle = start_array_with_options(&degraded_devs, opts).expect("degraded RO boot");
        assert!(handle.read_only);
        assert_eq!(handle.recovered_regions, 0);

        let st = handle.status().unwrap();
        assert!(st.read_only);
        assert_eq!(st.config_seqno, seqno_base);
        let p0_st = st.members.iter().find(|m| m.label() == "parity-0").unwrap();
        assert_eq!(p0_st.state, MemberState::Ok);
        assert_eq!(p0_st.health, DiskHealth::Absent);

        // Verify write rejection on the read-only ublk block device.
        // Because `UBLK_ATTR_READ_ONLY` causes Linux 6.x `bdev_open()` to
        // reject write opens with `EPERM` before userspace `vd_io_task` (which
        // returns `-EROFS`) runs, accept EROFS, EPERM, or EACCES.
        let vdev0 = handle.vdevs()[0].bdev_path.clone();
        let write_attempt = OpenOptions::new()
            .write(true)
            .open(&vdev0)
            .and_then(|mut f| {
                f.write_all(&[0xEE; 4096])?;
                f.sync_all()
            });
        let err = write_attempt
            .expect_err("write to --read-only ublk vdev MUST fail with EROFS/EPERM/EACCES");
        assert!(
            matches!(
                err.raw_os_error(),
                Some(libc::EROFS | libc::EPERM | libc::EACCES)
            ),
            "expected EROFS/EPERM/EACCES on read-only vdev write, got {err}"
        );

        // Mount read-only and verify wl_v1.
        let mp = tempfile::tempdir().unwrap();
        let mnt = test_fs::mount_ro_norecovery(&vdev0, mp.path()).expect("mount RO degraded");
        assert_eq!(
            workload::verify_workload(mnt.path(), &wl_v1).unwrap(),
            wl_v1.num_files
        );
        mnt.unmount().expect("unmount RO degraded");
        handle.stop().expect("stop RO degraded");
    }

    // Host config untouched: still seqno_base, parity-0 Ok at parity_epoch == 0.
    let ro_after_cfg = read_verified_config_img(&cfg_path).expect("config.img after RO");
    assert_eq!(ro_after_cfg.seqno, seqno_base);
    let ro_p0 = ro_after_cfg
        .meta
        .members
        .iter()
        .find(|m| m.label() == "parity-0")
        .unwrap();
    assert_eq!(ro_p0.state, MemberState::Ok);
    assert_eq!(ro_p0.parity_epoch(), 0);

    // Replug p0 after RO degraded boot -> ZERO resync!
    {
        let mut opts = StartOptions::for_pool("fencepool");
        opts.host_config_dirs = vec![pools_dir.clone()];
        let handle =
            start_array_with_options(&all_devs, opts).expect("replug p0 after RO degraded");
        assert!(
            handle.was_clean && handle.recovered_regions == 0,
            "replug after --read-only degraded boot MUST require 0 resync"
        );
        handle.stop().expect("stop after RO replug");
    }

    // ---- Part B: Degraded R/W boot with p0 ABSENT -> fence -> XFS writes -> stale replug ----
    {
        let mut opts = StartOptions::for_pool("fencepool");
        opts.allow_degraded = true;
        opts.read_only = false;
        opts.host_config_dirs = vec![pools_dir.clone()];
        let handle = start_array_with_options(&degraded_devs, opts).expect("degraded R/W boot");

        // Pre-write fence MUST already be durable in host config.img!
        let fenced_cfg = read_verified_config_img(&cfg_path).expect("fenced host config.img");
        assert_eq!(fenced_cfg.seqno, seqno_base + 1);
        let fenced_p0 = fenced_cfg
            .meta
            .members
            .iter()
            .find(|m| m.label() == "parity-0")
            .unwrap();
        assert_eq!(fenced_p0.state, MemberState::Failed);
        assert_eq!(fenced_p0.parity_epoch(), 1);

        // Land fresh guest XFS writes while p0 is absent (making stale p0 obsolete).
        let vdev0 = handle.vdevs()[0].bdev_path.clone();
        let mp = tempfile::tempdir().unwrap();
        let mnt = test_fs::mount(&vdev0, mp.path()).expect("mount degraded R/W XFS");
        let post_dir = mnt.path().join("after_fence");
        fs::create_dir_all(&post_dir).unwrap();
        workload::run_workload(&post_dir, &wl_post).expect("write wl_post while p0 absent");
        mnt.unmount().expect("unmount degraded R/W XFS");
        handle.stop().expect("stop degraded R/W");
    }

    // Layer 2 check: stale p0's epoch-0 intent log is rejected when expecting epoch 1.
    {
        let ipath = pool_intent_path(&pools_dir, &array_guid.to_hex(), &p_guids[0].to_hex());
        let idev = FileDev::open(&ipath, false).unwrap();
        let exp1 = intent_params_with_epoch(array_guid.0, p_guids[0].0, RIG_REGION_SIZE, p1_len, 1);
        assert!(
            block_on(open_parity_intent(idev, array_guid.0, Some(&exp1)))
                .unwrap()
                .is_none(),
            "stale epoch-0 intent log MUST be rejected when expecting epoch 1"
        );
    }

    // Replug stale p0: assembly adopts seqno_base + 1 and keeps p0 Failed!
    {
        let mut opts = StartOptions::for_pool("fencepool");
        opts.host_config_dirs = vec![pools_dir.clone()];
        let handle =
            start_array_with_options(&all_devs, opts).expect("boot with replugged stale p0");
        let st = handle.status().unwrap();
        assert_eq!(st.config_seqno, seqno_base + 1);
        let p0_st = st.members.iter().find(|m| m.label() == "parity-0").unwrap();
        assert_eq!(p0_st.state, MemberState::Failed);
        assert_eq!(p0_st.health, DiskHealth::Failed);

        // Reattach parity-0 -> rebuilds full parity at parity_epoch == 1.
        handle.reattach("parity-0").expect("reattach parity-0");
        let rep = handle.wait_rebuild().expect("wait parity-0 rebuild");
        assert!(rep.ok(), "parity-0 rebuild failed: {rep:?}");

        // Fail data-0 and prove degraded XFS read reconstructs BOTH wl_v1 and wl_post!
        handle.fail("data-0").expect("fail data-0");
        let vdev0 = handle.vdevs()[0].bdev_path.clone();
        flush_bufs(&vdev0).expect("flushbufs vdev0");
        let mp = tempfile::tempdir().unwrap();
        let mnt = test_fs::mount_ro_norecovery(&vdev0, mp.path())
            .expect("mount degraded XFS after p0 rebuild");
        assert_eq!(
            workload::verify_workload(mnt.path(), &wl_v1).unwrap(),
            wl_v1.num_files
        );
        assert_eq!(
            workload::verify_workload(&mnt.path().join("after_fence"), &wl_post).unwrap(),
            wl_post.num_files
        );
        mnt.unmount().expect("unmount degraded XFS");
        handle.stop().expect("clean stop");
    }
}

// ============================================================================
// 6. External Mode Zero-Touch & Equal Multi-Dir Host Config Recovery
// ============================================================================

#[test]
#[ignore]
fn doc1_external_secondary_mirror_recovery() {
    env_logger::try_init().ok();
    let dir = tempfile::Builder::new()
        .prefix("ferraid-doc1-external-")
        .tempdir_in(ferraid_test::scratch_base())
        .expect("scratch dir");
    let host_dir_a = dir.path().join("host_a");
    let host_dir_b = dir.path().join("host_b");
    fs::create_dir_all(&host_dir_a).unwrap();
    fs::create_dir_all(&host_dir_b).unwrap();
    let host_dirs = vec![host_dir_a.clone(), host_dir_b.clone()];
    let lbs = 512u64;

    // 3 pre-existing 64 MiB 1-partition GPT disks with ZERO free tail space
    // and sentinel payloads: `--config-placement host` MUST leave every disk untouched!
    let d0_img = dir.path().join("d0.img");
    let d1_img = dir.path().join("d1.img");
    let p0_img = dir.path().join("p0.img");
    for p in [&d0_img, &d1_img, &p0_img] {
        create_sized_file(p, RAW_DISK_BYTES).unwrap();
    }

    let s0 = marker(0x31);
    let s1 = marker(0x32);
    let sp = marker(0x33);
    for (img, label, sentinel) in [
        (&d0_img, "ext-d0", &s0),
        (&d1_img, "ext-d1", &s1),
        (&p0_img, "ext-p0", &sp),
    ] {
        let specs = plan_existing_single_part_gpt(RAW_DISK_BYTES, lbs, label, 0).unwrap();
        let tbl = write_and_verify_gpt_file(img, RAW_DISK_BYTES, lbs, &specs).unwrap();
        let p1 = tbl
            .find_unique_by_type(&LINUX_FILESYSTEM_TYPE_GUID_BYTES)
            .unwrap();
        let f = OpenOptions::new().write(true).open(img).unwrap();
        f.write_all_at(sentinel, p1.start_bytes(lbs) + MARK_OFF)
            .unwrap();
        f.sync_data().unwrap();
    }

    let sha_d0_before = sha256_path(&d0_img).unwrap();
    let sha_d1_before = sha256_path(&d1_img).unwrap();
    let sha_p0_before = sha256_path(&p0_img).unwrap();

    let loop_d0 = LoopDev::attach_partscan(&d0_img).unwrap();
    let loop_d1 = LoopDev::attach_partscan(&d1_img).unwrap();
    let loop_p0 = LoopDev::attach_partscan(&p0_img).unwrap();
    let d0_p1 = loop_d0.wait_part(1).unwrap();
    let d1_p1 = loop_d1.wait_part(1).unwrap();
    let p0_p1 = loop_p0.wait_part(1).unwrap();

    // Format via real `format_pool_with_options(ConfigPlacement::Host)` with two equal host config dirs.
    let report = format_pool_with_options(
        "external-vm-pool",
        &[d0_p1.clone(), d1_p1.clone()],
        std::slice::from_ref(&p0_p1),
        DEFAULT_GRANULE_SIZE,
        RIG_REGION_SIZE,
        &CreateOptions {
            config_placement: ConfigPlacement::Host,
            data_init: DataInitMode::Adopt,
            host_config_dirs: host_dirs.clone(),
            ..Default::default()
        },
    )
    .expect("format Host pool with two equal host config dirs");
    let array_guid = report.array_guid;
    assert_eq!(report.config_redundancy_warning, None);

    // Verify ALL 3 member disks are byte-for-byte untouched after `--config-placement host` format!
    assert_eq!(
        sha256_path(&d0_img).unwrap(),
        sha_d0_before,
        "Host-config format must not write any bytes to d0"
    );
    assert_eq!(
        sha256_path(&d1_img).unwrap(),
        sha_d1_before,
        "Host-config format must not write any bytes to d1"
    );
    assert_eq!(
        sha256_path(&p0_img).unwrap(),
        sha_p0_before,
        "Host-config format must not write any bytes to p0"
    );

    let cfg_a = host_dir_a
        .join(array_guid.to_hex())
        .join(CONFIG_IMG_FILENAME);
    let cfg_b = host_dir_b
        .join(array_guid.to_hex())
        .join(CONFIG_IMG_FILENAME);
    let cfg_doc = read_verified_config_img(&cfg_a).expect("host_a config.img valid");
    let p0_id = cfg_doc
        .meta
        .members
        .iter()
        .find(|m| m.role() == MemberRole::Parity)
        .expect("parity member")
        .part_uuid
        .to_hex();
    let intent_p0 = pool_intent_path(&host_dir_a, &array_guid.to_hex(), &p0_id);
    assert!(read_verified_config_img(&cfg_b).is_some());
    assert!(intent_p0.is_file());

    let devices = vec![d0_p1.clone(), d1_p1.clone(), p0_p1.clone()];
    let mut base_opts = StartOptions::for_pool("external-vm-pool");
    base_opts.host_config_dirs = host_dirs.clone();

    // 1a. Read-only boot verifies pre-existing sentinels and leaves ALL 3 disks untouched.
    {
        let mut ro_opts = base_opts.clone();
        ro_opts.read_only = true;
        let handle = start_array_with_options(&devices, ro_opts).expect("External RO boot");
        assert!(handle.read_only);
        assert_eq!(
            read_dev(&handle.vdevs()[0].bdev_path, MARK_OFF, MARK_LEN).unwrap(),
            s0
        );
        assert_eq!(
            read_dev(&handle.vdevs()[1].bdev_path, MARK_OFF, MARK_LEN).unwrap(),
            s1
        );
        handle.stop().expect("clean RO stop");
    }
    assert_eq!(sha256_path(&d0_img).unwrap(), sha_d0_before);
    assert_eq!(sha256_path(&d1_img).unwrap(), sha_d1_before);
    assert_eq!(sha256_path(&p0_img).unwrap(), sha_p0_before);

    let m0 = marker(0x61);
    let m1 = marker(0x62);

    // 1b. First R/W boot: initial sync populates parity, zero redundancy warning, write markers.
    {
        let handle =
            start_array_with_options(&devices, base_opts.clone()).expect("External boot #1");
        assert!(!handle.was_clean && handle.recovered_regions > 0);
        let st = handle.status().unwrap();
        assert_eq!(st.metadata.config_placement, ConfigPlacement::Host);
        assert!(st.warnings.is_empty());
        assert!(intent_p0.is_file());

        write_marker(&handle.vdevs()[0].bdev_path, MARK_OFF, &m0).unwrap();
        write_marker(&handle.vdevs()[1].bdev_path, MARK_OFF, &m1).unwrap();
        handle.stop().expect("clean stop #1");
    }

    // Confirm zero ferraid ConfigPage / IntentHeaderPage on ALL three disks (partition nodes AND whole disks).
    for dev in [
        &d0_p1,
        &d1_p1,
        &p0_p1,
        &loop_d0.path().to_path_buf(),
        &loop_d1.path().to_path_buf(),
        &loop_p0.path().to_path_buf(),
    ] {
        let fdev = FileDev::open(dev, false).unwrap();
        assert!(block_on(read_best(&fdev, None)).unwrap().is_none());
        assert!(
            block_on(open_parity_intent(fdev, array_guid.0, None))
                .unwrap()
                .is_none()
        );
    }

    // 2. Corrupt host_a `config.img`, then boot with equal `[host_dir_a, host_dir_b]`:
    //    locality remains Local via host_dir_b, 2PC boot recovery repairs host_a
    //    automatically, and preserves 0 resync + markers + scrub!
    corrupt_config_img_in_place(&cfg_a).unwrap();
    assert!(read_verified_config_img(&cfg_a).is_none());
    assert_eq!(
        classify_pool_locality(array_guid, &host_dirs),
        PoolLocality::Local
    );

    {
        let handle = start_array_with_options(&devices, base_opts.clone())
            .expect("boot recovery from equal host_dir_b");
        assert!(
            handle.was_clean && handle.recovered_regions == 0,
            "boot after equal host dir recovery with intact intent_p0.img must be clean"
        );
        assert!(
            read_verified_config_img(&cfg_a).is_some(),
            "roll_forward must automatically repair host_a config.img"
        );
        assert_eq!(
            read_dev(&handle.vdevs()[0].bdev_path, MARK_OFF, MARK_LEN).unwrap(),
            m0
        );
        assert_eq!(
            read_dev(&handle.vdevs()[1].bdev_path, MARK_OFF, MARK_LEN).unwrap(),
            m1
        );
        let scrub = handle.scrub().expect("scrub after equal host dir recovery");
        assert_eq!(scrub.scrub_report().unwrap().repaired_parity, 0);
        handle.stop().expect("clean stop #2");
    }

    // 3. Delete host_a `config.img` completely and reboot with equal `[host_dir_a, host_dir_b]`:
    //    locality remains Local via host_dir_b, and boot recreates host_a `config.img`.
    fs::remove_file(&cfg_a).expect("delete host_a config.img");
    assert_eq!(
        classify_pool_locality(array_guid, &host_dirs),
        PoolLocality::Local
    );
    {
        let handle = start_array_with_options(&devices, base_opts.clone())
            .expect("boot recovery after deleting host_a config.img");
        assert!(handle.was_clean && handle.recovered_regions == 0);
        assert!(read_verified_config_img(&cfg_a).is_some());
        handle.stop().expect("clean stop #3");
    }

    // 4. Delete `intent_<member>.img` -> next boot recreates all-dirty with 0 data loss!
    fs::remove_file(&intent_p0).expect("delete host intent file");
    {
        let handle =
            start_array_with_options(&devices, base_opts).expect("boot after deleted intent file");
        assert!(!handle.was_clean && handle.recovered_regions > 0);
        assert!(intent_p0.is_file());
        assert_eq!(
            read_dev(&handle.vdevs()[0].bdev_path, MARK_OFF, MARK_LEN).unwrap(),
            m0
        );
        assert_eq!(
            read_dev(&handle.vdevs()[1].bdev_path, MARK_OFF, MARK_LEN).unwrap(),
            m1
        );
        handle.stop().expect("clean stop #4");
    }
}

/// Clean 2-mode disk contract: kernel partition leaves on shared multi-partition
/// disks must be payload-only (`--config-placement host` + external host
/// `intent_*.img`); `--config-placement all` on a partition leaf is rejected.
/// Covers auto-discovery (`/dev/disk/by-partuuid/`), live markers, replace onto
/// a fresh partition-leaf spare, rebuild to 100%, scrub clean, and offline
/// `disk wipe` on a partition leaf.
#[test]
#[ignore]
fn partition_leaf_host_config_full_lifecycle() {
    use ferraid_proto::rpc::PlanAction;
    use ferraid_test::harness::{
        admin_plan_exec, cli_with_var_dir, ferraid_binary, os, scrub_assert_zero,
        wait_rpc_rebuild_done,
    };

    let scratch = tempfile::tempdir().unwrap();
    let var_dir = scratch.path().join("var");
    let host_dir = var_dir.join("pools");
    let run_dir = ferraid_test::harness::create_short_run_dir().unwrap();
    fs::create_dir_all(&host_dir).unwrap();

    // Helper: create a shared disk with dummy P1 (4 MiB) + payload P2 leaf (64 MiB).
    let make_shared_disk =
        |name: &str, pay_type: [u8; 16]| -> Result<(LoopDev, PathBuf, PathBuf)> {
            let img = scratch.path().join(name);
            create_sized_file(&img, 76 << 20)?;
            let lbs = 512u64;
            let parts = [
                GptPartition {
                    part_num: 1,
                    type_guid: LINUX_FILESYSTEM_TYPE_GUID_BYTES,
                    part_uuid: generate_gpt_uuid()?,
                    first_lba: (1 << 20) / lbs,
                    last_lba: (5 << 20) / lbs - 1,
                    attributes: 0,
                    name: "dummy-p1".into(),
                },
                GptPartition {
                    part_num: 2,
                    type_guid: pay_type,
                    part_uuid: generate_gpt_uuid()?,
                    first_lba: (8 << 20) / lbs,
                    last_lba: (72 << 20) / lbs - 1,
                    attributes: 0,
                    name: "payload-p2".into(),
                },
            ];
            {
                let f = OpenOptions::new().read(true).write(true).open(&img)?;
                write_gpt_layout(&f, 76 << 20, lbs, generate_gpt_uuid()?, &parts)?;
                f.sync_all()?;
            }
            let ld = LoopDev::attach_partscan(&img)?;
            let p1 = ld.wait_part(1)?;
            let p2 = ld.wait_part(2)?;
            Ok((ld, p1, p2))
        };

    let (_ld0, _d0_p1, d0_p2) =
        make_shared_disk("shared_d0.img", LINUX_FILESYSTEM_TYPE_GUID_BYTES).unwrap();
    let (_ld1, _d1_p1, d1_p2) =
        make_shared_disk("shared_d1.img", LINUX_FILESYSTEM_TYPE_GUID_BYTES).unwrap();
    let (_lp0, _p0_p1, p0_p2) =
        make_shared_disk("shared_p0.img", FERRAID_PARITY_TYPE_GUID_BYTES).unwrap();
    let (_lsp, _sp_p1, sp_p2) =
        make_shared_disk("shared_sp.img", LINUX_FILESYSTEM_TYPE_GUID_BYTES).unwrap();

    let binary = ferraid_binary().unwrap();

    // 1. Wave B invariant: `--config-placement all` on a partition leaf MUST fail.
    let bad = Command::new(&binary)
        .env("FERRAID_VAR_DIR", &var_dir)
        .args([
            "pool",
            "create",
            "badpart",
            "--yes",
            "--config-placement",
            "all",
            "--data",
            d0_p2.to_str().unwrap(),
            "--parity",
            p0_p2.to_str().unwrap(),
            "--host-config-dir",
            host_dir.to_str().unwrap(),
            "--run-dir",
            run_dir.path().to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        !bad.status.success(),
        "expected --config-placement all on partition leaf to be rejected"
    );

    // 2. Format cleanly with `--config-placement host` on payload P2 leaves only.
    cli_with_var_dir(
        &binary,
        &var_dir,
        &[
            os("pool"),
            os("create"),
            os("partpool"),
            os("--yes"),
            os("--config-placement"),
            os("host"),
            os("--data"),
            d0_p2.as_os_str(),
            os("--data"),
            d1_p2.as_os_str(),
            os("--parity"),
            p0_p2.as_os_str(),
            os("--run-dir"),
            run_dir.path().as_os_str(),
        ],
    )
    .unwrap();

    // 3. Boot via auto-discovery (empty devices -> /dev/disk/by-partuuid/<uuid>).
    let _ = Command::new("udevadm")
        .args(["settle", "--timeout=5"])
        .status();
    let daemon = ferraid_test::harness::DaemonChild::spawn(ferraid_test::harness::DaemonOpts {
        var_dir: Some(&var_dir),
        ..ferraid_test::harness::DaemonOpts::new(
            &binary,
            "partpool",
            &[],
            run_dir.path(),
            &host_dir,
            2,
        )
    })
    .unwrap();
    let sock = daemon.socket_path.clone().unwrap();

    let m0 = marker(0x71);
    let m1 = marker(0x72);
    write_marker(Path::new(&daemon.vdev_paths[0]), MARK_OFF, &m0).unwrap();
    write_marker(Path::new(&daemon.vdev_paths[1]), MARK_OFF, &m1).unwrap();

    // 4. Fail data-1 and replace onto fresh partition-leaf spare (`PartitionNode` path).
    admin_plan_exec(
        &sock,
        PlanAction::DiskFail {
            disk: "data-1".into(),
        },
    )
    .unwrap();
    admin_plan_exec(
        &sock,
        PlanAction::DiskReplace {
            disk: "data-1".into(),
            new_dev: sp_p2.display().to_string(),
        },
    )
    .unwrap();
    let rb = wait_rpc_rebuild_done(&sock, std::time::Duration::from_secs(120)).unwrap();
    assert_eq!(
        rb.terminal,
        ferraid_proto::status::JobTerminalState::Succeeded
    );

    assert_eq!(
        read_dev(Path::new(&daemon.vdev_paths[0]), MARK_OFF, MARK_LEN).unwrap(),
        m0
    );
    assert_eq!(
        read_dev(Path::new(&daemon.vdev_paths[1]), MARK_OFF, MARK_LEN).unwrap(),
        m1
    );
    scrub_assert_zero(&sock, "partition leaf rebuild").unwrap();

    daemon.stop().unwrap();

    // 5. Payload-only partition leaves carry zero config/intent header, so
    //    unforced `disk wipe` cleanly refuses per the Wave B 2-mode contract.
    let (wipe_code, _, wipe_out) = ferraid_test::harness::cli_run(
        &binary,
        &[
            os("--host-config-dir"),
            host_dir.as_os_str(),
            os("disk"),
            os("wipe"),
            os("--confirm-pool"),
            os("partpool"),
            os("--yes"),
            p0_p2.as_os_str(),
            os("--run-dir"),
            run_dir.path().as_os_str(),
        ],
    )
    .unwrap();
    assert_ne!(wipe_code, Some(0), "wipe on headerless leaf must refuse");
    assert!(
        wipe_out.contains("carries no authenticated ferraid config or intent header"),
        "unexpected wipe output:\n{wipe_out}"
    );
}
