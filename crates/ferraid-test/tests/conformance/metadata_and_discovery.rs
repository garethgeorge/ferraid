//! Metadata & Discovery Linux VM Conformance Tests: Symmetric GPT Metadata,
//! Zero-Touch Adoption, Pre-Flight Safety Guards, Foreign Import, Degraded
//! Stale-Parity Epoch Fencing vs `--read-only`, and External Secondary Backup
//! Recovery.
//!
//! The 6 root VM conformance tests are `#[ignore]` and require Linux root +
//! `ublk_drv` + `losetup` + `sfdisk` + `mkfs.xfs` + `dmsetup` (run in the VM
//! via `just conformance`):
//!
//! 1. [`gpt_symmetric_partition_verification`]
//! 2. [`zero_touch_xfs_adopt_conformance`]
//! 3. [`preflight_blocks_mounted_and_held_disks`]
//! 4. [`foreign_import_roundtrip`]
//! 5. [`degraded_rw_stale_parity_fence_vs_read_only`]
//! 6. [`external_secondary_mirror_recovery`]
//!
//! Two additional non-root smoke tests verify symmetric `--config-placement all`
//! partitioning + surviving data-disk discovery (with `sfdisk --verify` when
//! available) and `--config-placement host` zero-touch + equal multi-directory
//! host config recovery during ordinary `cargo test --workspace`.

use std::collections::BTreeSet;
use std::ffi::CString;
use std::fs::{self, File, OpenOptions};
use std::future::Future;
use std::io::Write;
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
use std::os::unix::ffi::OsStrExt;
use std::os::unix::fs::{FileExt, symlink};
use std::path::{Path, PathBuf};
use std::pin::pin;
use std::process::Command;
use std::rc::Rc;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::task::{Context as TaskContext, Poll, Waker};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail, ensure};
use ferraid_control::admin::pool_create::{CreateOptions, DataInitMode, format_pool_with_options};
use ferraid_control::control::pool_service::discover_all_pools;
use ferraid_core::array::{DiskHealth, IntentLocation};
use ferraid_core::blockdev::BlockDev;
use ferraid_core::config_store::{ConfigMirror, ReplicaId, read_best};
use ferraid_core::file_dev::FileDev;
use ferraid_core::format::sealed::PAGE_SIZE;
use ferraid_core::intent::IntentLog;
use ferraid_core::layout::{DEFAULT_GRANULE_SIZE, align_up};
use ferraid_core::meta::{
    ARRAY_META_FORMAT_VERSION, ArrayMeta, ConfigPlacement, DEFAULT_IO_ALIGN, FsKind, Guid,
    IntentPartUuid, MemberMeta, MemberRole, MemberState, MetaPartUuid, PartUuid, PayloadPartUuid,
    PoolGuid, PoolName,
};
use ferraid_core::parity::{DataSlot, ParityKind};
use ferraid_datapath::coordinator::StartOptions;
use ferraid_datapath::disk::assemble::{
    AssembleError, OpenPoolOptions, assemble_for_daemon, open_offline_pool,
};
use ferraid_datapath::disk::device::{
    BackingOpenError, ReadOnly, ReadWrite, open_exclusive_backing,
};
use ferraid_datapath::disk::gpt::{
    DEFAULT_META_PARTITION_BYTES, FERRAID_INTENT_TYPE_GUID, FERRAID_INTENT_TYPE_GUID_BYTES,
    FERRAID_META_TYPE_GUID, FERRAID_META_TYPE_GUID_BYTES, FERRAID_PARITY_TYPE_GUID,
    FERRAID_PARITY_TYPE_GUID_BYTES, GptPartition, GptTable, LINUX_FILESYSTEM_TYPE_GUID,
    LINUX_FILESYSTEM_TYPE_GUID_BYTES, generate_gpt_uuid, plan_append_meta_partition,
    plan_member_gpt, read_gpt_at, write_gpt_layout,
};
use ferraid_datapath::disk::host_config::{
    CONFIG_IMG_FILENAME, create_or_ensure_config_img, host_config_paths_for_pool, pool_intent_path,
    read_verified_config_img,
};
use ferraid_datapath::disk::member_format::{
    WipeScope, format_host_intent_file, format_parity_intent, generate_guid,
    intent_params_with_epoch, open_parity_intent, wipe_member_slices_locked,
};
use ferraid_datapath::disk::planner::PlanError;
use ferraid_datapath::disk::preflight::{
    ForeignSignature, PlannedAction, PreflightOpts, TargetRole, dedup_canonical_devices,
    preflight_and_lock,
};
use ferraid_datapath::disk::probe::probe_pools_in;
use ferraid_datapath::disk::select::{PoolLocality, classify_pool_locality};
use ferraid_datapath::io::uring_dev::UringReactor;
use ferraid_datapath::ublk::array_target::start_array_with_options;
use ferraid_proto::status::JobTerminalState;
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
fn gpt_sfdisk_verify_nonroot() {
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
fn external_secondary_mirror_recovery_nonroot() {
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
fn gpt_symmetric_partition_verification() {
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
fn zero_touch_xfs_adopt_conformance() {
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
fn preflight_blocks_mounted_and_held_disks() {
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

    let assert_preflight_failed = |err: anyhow::Error, needle: &str, ctx: &str| {
        let matched = err.chain().any(|cause| {
            matches!(
                cause.downcast_ref::<PlanError>(),
                Some(PlanError::PreFlightFailed(msg)) if msg.contains(needle)
            )
        });
        assert!(
            matched,
            "{ctx}: expected PlanError::PreFlightFailed containing {needle:?}, got {err:#}"
        );
    };
    let assert_kernel_busy = |err: anyhow::Error, expected_path: &Path, ctx: &str| {
        let matched = err.chain().any(|cause| {
            matches!(
                cause.downcast_ref::<BackingOpenError>(),
                Some(BackingOpenError::KernelExclusiveBusy { path }) if path == expected_path
            )
        });
        assert!(
            matched,
            "{ctx}: expected BackingOpenError::KernelExclusiveBusy for {}, got {err:#}",
            expected_path.display()
        );
    };

    // (a) Duplicate canonical device & parent+child rejection.
    let dup_err =
        dedup_canonical_devices(&[loop_h.path().to_path_buf(), loop_h.path().to_path_buf()])
            .expect_err("duplicate block device must be rejected");
    assert_preflight_failed(dup_err, "duplicate device", "duplicate block device");
    let conflict_err = dedup_canonical_devices(&[loop_m.path().to_path_buf(), loop_m_p1.clone()])
        .expect_err("parent whole-disk paired with child partition must be rejected");
    assert_preflight_failed(
        conflict_err,
        "conflicting whole-disk and partition",
        "parent whole-disk + child partition",
    );

    // (b) Mounted partition & parent whole disk unconditionally refused EVEN WITH force=true!
    {
        let mp = tempfile::tempdir().unwrap();
        let mnt = test_fs::mount(&loop_m_p1, mp.path()).expect("mount XFS");

        let force_opts = PreflightOpts {
            force: true,
            ..Default::default()
        };
        let err_mnt_data =
            preflight_and_lock::<ReadOnly>(&loop_m_p1, TargetRole::DataAdd, force_opts)
                .err()
                .expect("mounted partition MUST be refused even with --force");
        assert_kernel_busy(err_mnt_data, &loop_m_p1, "mounted partition as data");

        let err_mnt_parity =
            preflight_and_lock::<ReadOnly>(&loop_m_p1, TargetRole::Parity, force_opts)
                .err()
                .expect("mounted partition as parity MUST be refused even with --force");
        assert_kernel_busy(err_mnt_parity, &loop_m_p1, "mounted partition as parity");

        let err_mnt_parent =
            preflight_and_lock::<ReadOnly>(loop_m.path(), TargetRole::Parity, force_opts)
                .err()
                .expect("parent whole disk of mounted partition MUST be refused even with --force");
        assert_kernel_busy(
            err_mnt_parent,
            loop_m.path(),
            "parent whole disk of mounted partition",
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
        let err_dm_parity =
            preflight_and_lock::<ReadOnly>(loop_h.path(), TargetRole::Parity, force_opts)
                .err()
                .expect("dm-held disk MUST be refused as parity even with --force");
        assert_kernel_busy(err_dm_parity, loop_h.path(), "dm-held disk as parity");

        let err_dm_replace =
            preflight_and_lock::<ReadOnly>(loop_h.path(), TargetRole::DataReplace, force_opts)
                .err()
                .expect("dm-held disk MUST be refused as replace target even with --force");
        assert_kernel_busy(
            err_dm_replace,
            loop_h.path(),
            "dm-held disk as replace target",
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
    let err_xfs_data =
        preflight_and_lock::<ReadOnly>(&loop_m_p1, TargetRole::DataAdd, PreflightOpts::default())
            .err()
            .expect("unmounted XFS must be refused with adopt=false, force=false");
    assert_preflight_failed(err_xfs_data, "Xfs filesystem", "unmounted XFS as data");

    let err_xfs_parity =
        preflight_and_lock::<ReadOnly>(&loop_m_p1, TargetRole::Parity, PreflightOpts::default())
            .err()
            .expect("unmounted XFS must be refused as parity without force");
    assert_preflight_failed(
        err_xfs_parity,
        "refusing parity target without --force",
        "unmounted XFS as parity",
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
fn foreign_import_roundtrip() {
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
        err.chain().any(|cause| matches!(
            cause.downcast_ref::<AssembleError>(),
            Some(AssembleError::ForeignPool {
                pool_name,
                pool_guid,
                ..
            }) if pool_name == "foreignpool" && *pool_guid == array_guid
        )),
        "expected AssembleError::ForeignPool for 'foreignpool' ({array_guid}), got {err:#}"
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
fn degraded_rw_stale_parity_fence_vs_read_only() {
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
fn external_secondary_mirror_recovery() {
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

    let d0 = make_shared_loop_disk(
        scratch.path(),
        "shared_d0.img",
        LINUX_FILESYSTEM_TYPE_GUID_BYTES,
        4,
        64,
        0,
    )
    .unwrap();
    let d1 = make_shared_loop_disk(
        scratch.path(),
        "shared_d1.img",
        LINUX_FILESYSTEM_TYPE_GUID_BYTES,
        4,
        64,
        0,
    )
    .unwrap();
    let p0 = make_shared_loop_disk(
        scratch.path(),
        "shared_p0.img",
        FERRAID_PARITY_TYPE_GUID_BYTES,
        4,
        64,
        0,
    )
    .unwrap();
    let sp = make_shared_loop_disk(
        scratch.path(),
        "shared_sp.img",
        LINUX_FILESYSTEM_TYPE_GUID_BYTES,
        4,
        64,
        0,
    )
    .unwrap();
    let (d0_p2, d1_p2, p0_p2, sp_p2) = (&d0.p2, &d1.p2, &p0.p2, &sp.p2);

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
    let bad_stderr = String::from_utf8_lossy(&bad.stderr);
    assert_eq!(
        bad.status.code(),
        Some(1),
        "expected ExitClass::Error (1) for --config-placement all on partition leaf, got {:?}:\nstderr: {bad_stderr}",
        bad.status.code()
    );
    assert!(
        bad_stderr.contains("is a partition node")
            && bad_stderr.contains("--config-placement all")
            && bad_stderr.contains("--config-placement host"),
        "expected partition leaf / config-placement refusal in stderr, got:\n{bad_stderr}"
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

// ============================================================================
// Shared helpers for kernel partition-leaf & external-intent VM tests
// ============================================================================

struct SharedLoopDisk {
    ld: LoopDev,
    img: PathBuf,
    p1: PathBuf,
    p2: PathBuf,
    total_bytes: u64,
    p2_off: u64,
    p2_len: u64,
    disk_guid: [u8; 16],
    table: GptTable,
}

fn make_shared_loop_disk(
    dir: &Path,
    name: &str,
    pay_type: [u8; 16],
    dummy_mb: u64,
    payload_mb: u64,
    tail_spare_mb: u64,
) -> Result<SharedLoopDisk> {
    let lbs = 512u64;
    let p1_off = 1u64 << 20;
    let p1_len = dummy_mb << 20;
    let p2_off = align_up(p1_off + p1_len + (1 << 20), 1 << 20);
    let p2_len = payload_mb << 20;
    let total_bytes = p2_off + p2_len + ((tail_spare_mb + 2) << 20);

    let img = dir.join(name);
    create_sized_file(&img, total_bytes)?;
    let disk_guid = generate_gpt_uuid()?;
    let parts = [
        GptPartition {
            part_num: 1,
            type_guid: LINUX_FILESYSTEM_TYPE_GUID_BYTES,
            part_uuid: generate_gpt_uuid()?,
            first_lba: p1_off / lbs,
            last_lba: (p1_off + p1_len) / lbs - 1,
            attributes: 0,
            name: "dummy-p1".into(),
        },
        GptPartition {
            part_num: 2,
            type_guid: pay_type,
            part_uuid: generate_gpt_uuid()?,
            first_lba: p2_off / lbs,
            last_lba: (p2_off + p2_len) / lbs - 1,
            attributes: 0,
            name: "payload-p2".into(),
        },
    ];
    let table = {
        let f = OpenOptions::new().read(true).write(true).open(&img)?;
        let tbl = write_gpt_layout(&f, total_bytes, lbs, disk_guid, &parts)?;
        f.sync_all()?;
        tbl
    };
    let ld = LoopDev::attach_partscan(&img)?;
    let p1 = ld.wait_part(1)?;
    let p2 = ld.wait_part(2)?;
    Ok(SharedLoopDisk {
        ld,
        img,
        p1,
        p2,
        total_bytes,
        p2_off,
        p2_len,
        disk_guid,
        table,
    })
}

fn wait_by_partuuid(guid: Guid) -> Result<PathBuf> {
    let _ = Command::new("udevadm")
        .args(["settle", "--timeout=5"])
        .status();
    let link = PathBuf::from(format!("/dev/disk/by-partuuid/{guid}"));
    let deadline = Instant::now() + Duration::from_secs(5);
    while !link.exists() {
        ensure!(
            Instant::now() < deadline,
            "udev by-partuuid symlink {} did not appear",
            link.display()
        );
        std::thread::sleep(Duration::from_millis(50));
    }
    Ok(link)
}

fn zero_gpt_headers(img: &Path, dev_len: u64, lbs: u64) -> Result<()> {
    let f = OpenOptions::new()
        .read(true)
        .write(true)
        .open(img)
        .with_context(|| format!("open {} to zero GPT headers", img.display()))?;
    let zeros = vec![0u8; (34 * lbs) as usize];
    f.write_all_at(&zeros, lbs)?;
    let backup_off = dev_len.saturating_sub(34 * lbs);
    f.write_all_at(&zeros, backup_off)?;
    f.sync_all()?;
    Ok(())
}

/// Resize a live kernel partition slot in-place via Linux `BLKPG_RESIZE_PARTITION`
/// without tearing down the partition node or changing its `(major, minor)`.
fn blkpg_resize_partition(
    parent_loop: &Path,
    part_num: i32,
    start_bytes: i64,
    length_bytes: i64,
) -> Result<()> {
    #[repr(C)]
    struct BlkpgIoctlArg {
        op: libc::c_int,
        flags: libc::c_int,
        datalen: libc::c_int,
        data: *mut libc::c_void,
    }
    #[repr(C)]
    struct BlkpgPartition {
        start: i64,
        length: i64,
        pno: libc::c_int,
        devname: [libc::c_char; 64],
        volname: [libc::c_char; 64],
    }
    const BLKPG: libc::c_ulong = 0x1269;
    const BLKPG_RESIZE_PARTITION: libc::c_int = 3;

    let f = File::open(parent_loop)
        .with_context(|| format!("open {} for BLKPG resize", parent_loop.display()))?;
    let mut part = BlkpgPartition {
        start: start_bytes,
        length: length_bytes,
        pno: part_num,
        devname: [0; 64],
        volname: [0; 64],
    };
    let mut arg = BlkpgIoctlArg {
        op: BLKPG_RESIZE_PARTITION,
        flags: 0,
        datalen: std::mem::size_of::<BlkpgPartition>() as libc::c_int,
        data: (&raw mut part).cast(),
    };
    let rc = unsafe { libc::ioctl(f.as_raw_fd(), BLKPG as _, &mut arg) };
    if rc != 0 {
        let err = std::io::Error::last_os_error();
        bail!(
            "BLKPG_RESIZE_PARTITION on {} part {part_num} failed: {err}",
            parent_loop.display()
        );
    }
    Ok(())
}

/// Deterministically pause `open_offline_pool` inside Phase 2's udev-tolerant
/// `flock` retry window on `leaf_path` (holding a shared `LOCK_SH` without
/// `O_EXCL`), apply `mutate` once `inotify` confirms Phase 2 opened `leaf_path`,
/// and then release `LOCK_SH` so `verify_claimed_slice` observes the mutation.
fn run_with_phase2_leaf_mutation<R, FOp, FMut>(
    leaf_path: &Path,
    wait_for_probe_close: bool,
    op: FOp,
    mutate: FMut,
) -> R
where
    R: Send,
    FOp: FnOnce() -> R + Send,
    FMut: FnOnce(),
{
    let _ = Command::new("udevadm")
        .args(["settle", "--timeout=5"])
        .status();

    let lock_file = File::open(leaf_path)
        .unwrap_or_else(|e| panic!("open {} for LOCK_SH gate: {e}", leaf_path.display()));
    let rc = unsafe { libc::flock(lock_file.as_raw_fd(), libc::LOCK_SH) };
    assert_eq!(
        rc,
        0,
        "flock(LOCK_SH) on {} failed: {}",
        leaf_path.display(),
        std::io::Error::last_os_error()
    );

    let raw_ifd = unsafe { libc::inotify_init1(libc::IN_CLOEXEC | libc::IN_NONBLOCK) };
    assert!(
        raw_ifd >= 0,
        "inotify_init1 failed: {}",
        std::io::Error::last_os_error()
    );
    let ifd = unsafe { OwnedFd::from_raw_fd(raw_ifd) };
    let c_leaf = CString::new(leaf_path.as_os_str().as_bytes()).expect("CString leaf path");
    let wd = unsafe {
        libc::inotify_add_watch(
            ifd.as_raw_fd(),
            c_leaf.as_ptr(),
            libc::IN_OPEN | libc::IN_CLOSE_NOWRITE,
        )
    };
    assert!(
        wd >= 0,
        "inotify_add_watch({}) failed: {}",
        leaf_path.display(),
        std::io::Error::last_os_error()
    );

    let op_done = Arc::new(AtomicBool::new(false));
    let op_done_worker = Arc::clone(&op_done);

    std::thread::scope(|s| {
        let worker = s.spawn(move || {
            let res = op();
            op_done_worker.store(true, Ordering::Release);
            res
        });

        let mut saw_close = !wait_for_probe_close;
        let mut hit_phase2_open = false;
        let deadline = Instant::now() + Duration::from_secs(10);
        let mut buf = [0u8; 4096];

        while !hit_phase2_open && Instant::now() < deadline {
            let mut pfd = libc::pollfd {
                fd: ifd.as_raw_fd(),
                events: libc::POLLIN,
                revents: 0,
            };
            let prc = unsafe { libc::poll(&mut pfd, 1, 50) };
            if prc > 0 && (pfd.revents & libc::POLLIN) != 0 {
                let n = unsafe { libc::read(ifd.as_raw_fd(), buf.as_mut_ptr().cast(), buf.len()) };
                if n > 0 {
                    let mut pos = 0usize;
                    let ev_hdr = std::mem::size_of::<libc::inotify_event>();
                    while pos + ev_hdr <= n as usize {
                        let ev = unsafe {
                            std::ptr::read_unaligned(
                                buf.as_ptr().add(pos).cast::<libc::inotify_event>(),
                            )
                        };
                        if (ev.mask & libc::IN_CLOSE_NOWRITE) != 0 {
                            saw_close = true;
                        }
                        if saw_close && (ev.mask & libc::IN_OPEN) != 0 {
                            hit_phase2_open = true;
                            break;
                        }
                        pos += ev_hdr + ev.len as usize;
                    }
                }
            } else if op_done.load(Ordering::Acquire) {
                break;
            }
        }

        if hit_phase2_open {
            mutate();
        }
        drop(lock_file);
        let res = worker.join().expect("phase2 mutation worker panicked");
        assert!(
            hit_phase2_open,
            "never observed Phase 2 IN_OPEN on {} (saw_close={saw_close})",
            leaf_path.display()
        );
        res
    })
}

struct ExternalIntentPoolFixture {
    _dir: tempfile::TempDir,
    pools_dir: PathBuf,
    intent_dir: PathBuf,
    pool_name: String,
    array_guid: Guid,
    loop_d0: LoopDev,
    loop_p0: LoopDev,
    loop_ext: LoopDev,
    ext_img: PathBuf,
    ext_p1: PathBuf,
    ext_len: u64,
    ext_disk_guid: [u8; 16],
    ext_p1_off: u64,
    ext_p1_len: u64,
    ext_raw_uuid: [u8; 16],
    intent_uuid: IntentPartUuid,
    by_partuuid: PathBuf,
    p0_part_uuid: PayloadPartUuid,
    usable_bytes: u64,
}

fn create_external_intent_pool(pool_name: &str) -> Result<ExternalIntentPoolFixture> {
    let dir = tempfile::Builder::new()
        .prefix("ferraid-ext-intent-")
        .tempdir_in(ferraid_test::scratch_base())
        .context("scratch dir")?;
    let pools_dir = dir.path().join("pools");
    let intent_dir = dir.path().join("intents");
    fs::create_dir_all(&pools_dir)?;
    fs::create_dir_all(&intent_dir)?;

    let lbs = 512u64;
    let member_bytes = 32u64 << 20;
    let d0_img = dir.path().join("d0.img");
    let p0_img = dir.path().join("p0.img");
    create_sized_file(&d0_img, member_bytes)?;
    create_sized_file(&p0_img, member_bytes)?;

    let d0_tbl = write_and_verify_gpt_file(
        &d0_img,
        member_bytes,
        lbs,
        &plan_member_gpt(
            member_bytes,
            lbs,
            MemberRole::Data,
            "ferraid-data-ext",
            pool_name,
            true,
            DEFAULT_META_PARTITION_BYTES,
        )?
        .partitions(),
    )?;
    let p0_tbl = write_and_verify_gpt_file(
        &p0_img,
        member_bytes,
        lbs,
        &plan_member_gpt(
            member_bytes,
            lbs,
            MemberRole::Parity,
            "ferraid-parity-ext",
            pool_name,
            true,
            DEFAULT_META_PARTITION_BYTES,
        )?
        .partitions(),
    )?;

    let ext_len = 8u64 << 20;
    let ext_p1_off = 1u64 << 20;
    let ext_p1_len = 4u64 << 20;
    let ext_img = dir.path().join("ext_intent.img");
    create_sized_file(&ext_img, ext_len)?;
    let ext_disk_guid = generate_gpt_uuid()?;
    let ext_raw_uuid = generate_gpt_uuid()?;
    let ext_tbl = {
        let f = OpenOptions::new().read(true).write(true).open(&ext_img)?;
        let tbl = write_gpt_layout(
            &f,
            ext_len,
            lbs,
            ext_disk_guid,
            &[GptPartition {
                part_num: 1,
                type_guid: FERRAID_INTENT_TYPE_GUID_BYTES,
                part_uuid: ext_raw_uuid,
                first_lba: ext_p1_off / lbs,
                last_lba: (ext_p1_off + ext_p1_len) / lbs - 1,
                attributes: 0,
                name: "ferraid-ext-intent".into(),
            }],
        )?;
        f.sync_all()?;
        tbl
    };
    let intent_guid = ext_tbl.find_by_type(&FERRAID_INTENT_TYPE_GUID_BYTES)[0].part_uuid_guid();
    let intent_uuid = IntentPartUuid::try_new(intent_guid).context("non-zero intent uuid")?;

    let loop_d0 = LoopDev::attach_partscan(&d0_img)?;
    let loop_p0 = LoopDev::attach_partscan(&p0_img)?;
    let loop_ext = LoopDev::attach_partscan(&ext_img)?;
    let d0_p2 = loop_d0.wait_part(2)?;
    let p0_p2 = loop_p0.wait_part(2)?;
    let ext_p1 = loop_ext.wait_part(1)?;
    let by_partuuid = wait_by_partuuid(intent_guid)?;

    let d0_p1_part = d0_tbl
        .find_unique_by_type(&LINUX_FILESYSTEM_TYPE_GUID_BYTES)
        .context("d0 payload partition")?;
    let p0_p1_part = p0_tbl.find_by_type(&FERRAID_PARITY_TYPE_GUID_BYTES)[0];
    let usable_bytes = d0_p1_part.len_bytes(lbs).min(p0_p1_part.len_bytes(lbs));
    let d0_pu = PayloadPartUuid::try_new(d0_p1_part.part_uuid_guid()).unwrap();
    let p0_pu = PayloadPartUuid::try_new(p0_p1_part.part_uuid_guid()).unwrap();
    let d0_meta = d0_tbl.find_by_type(&FERRAID_META_TYPE_GUID_BYTES)[0]
        .meta_part_uuid()
        .unwrap();
    let p0_meta = p0_tbl.find_by_type(&FERRAID_META_TYPE_GUID_BYTES)[0]
        .meta_part_uuid()
        .unwrap();

    let array_guid = generate_guid()?;
    let meta = ArrayMeta {
        format_version: ARRAY_META_FORMAT_VERSION,
        config_placement: ConfigPlacement::All,
        array_guid: PoolGuid::try_new(array_guid).unwrap(),
        array_name: PoolName::new(pool_name).map_err(|e| anyhow::anyhow!("{e}"))?,
        granule_size: DEFAULT_GRANULE_SIZE,
        region_size: RIG_REGION_SIZE,
        io_align: DEFAULT_IO_ALIGN,
        expected_host_replicas: 1,
        members: vec![
            MemberMeta::new_data(
                d0_pu,
                DataSlot::new(0).unwrap(),
                MemberState::Ok,
                usable_bytes,
                Some(d0_meta),
            ),
            MemberMeta::new_parity(
                p0_pu,
                ParityKind::P,
                MemberState::Ok,
                usable_bytes,
                0,
                Some(p0_meta),
                Some(intent_uuid),
            ),
        ],
        lineage: Vec::new(),
    };
    meta.validate().map_err(|e| anyhow::anyhow!("{e}"))?;

    let host_cfg = host_config_paths_for_pool(std::slice::from_ref(&pools_dir), array_guid)
        .into_iter()
        .next()
        .unwrap();
    create_or_ensure_config_img(&host_cfg)?;
    let replicas = vec![
        (FileDev::open(&d0_p2, true)?, ReplicaId::Disk(d0_meta)),
        (FileDev::open(&p0_p2, true)?, ReplicaId::Disk(p0_meta)),
        (FileDev::open(&host_cfg, true)?, ReplicaId::Host(0)),
    ];
    block_on(ConfigMirror::format(replicas, meta)).map_err(|e| anyhow::anyhow!("{e}"))?;

    Ok(ExternalIntentPoolFixture {
        _dir: dir,
        pools_dir,
        intent_dir,
        pool_name: pool_name.to_string(),
        array_guid,
        loop_d0,
        loop_p0,
        loop_ext,
        ext_img,
        ext_p1,
        ext_len,
        ext_disk_guid,
        ext_p1_off,
        ext_p1_len,
        ext_raw_uuid,
        intent_uuid,
        by_partuuid,
        p0_part_uuid: p0_pu,
        usable_bytes,
    })
}

fn list_host_intent_files(intent_dir: &Path, array_guid: Guid) -> Vec<PathBuf> {
    let dir = intent_dir.join(array_guid.to_hex());
    let Ok(entries) = fs::read_dir(&dir) else {
        return Vec::new();
    };
    let mut files: Vec<PathBuf> = entries
        .flatten()
        .map(|e| e.path())
        .filter(|p| {
            p.file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.starts_with("intent_") && n.ends_with(".img"))
        })
        .collect();
    files.sort();
    files
}

// ============================================================================
// 7. Kernel Partition-Leaf EBUSY Fallback, Guards, Drift & Scoped Wipe Tests
// ============================================================================

/// Shared loop disk hosting a mounted sibling `dummy-p1` alongside a
/// `--config-placement host` payload `p2`: verifies explicit whole-disk
/// `O_EXCL EBUSY` fallback and auto-scan boot succeed without locking the whole
/// disk, and verifies `try_open_partition_leaf_for_member` rejects both
/// `intent_part_uuid.is_some()` and undersized partition leaves with
/// `AssembleError::InvalidMemberBacking`.
#[test]
#[ignore]
fn dm_partition_leaf_ebusy_fallback_with_mounted_sibling() {
    env_logger::try_init().ok();
    let scratch = tempfile::Builder::new()
        .prefix("ferraid-leaf-ebusy-")
        .tempdir_in(ferraid_test::scratch_base())
        .expect("scratch dir");
    let host_dir = scratch.path().join("pools");
    let empty_scan_dir = scratch.path().join("empty_scan");
    fs::create_dir_all(&host_dir).unwrap();
    fs::create_dir_all(&empty_scan_dir).unwrap();

    let d0 = make_shared_loop_disk(
        scratch.path(),
        "ebusy_d0.img",
        LINUX_FILESYSTEM_TYPE_GUID_BYTES,
        8,
        64,
        0,
    )
    .expect("shared d0");
    let d1 = make_shared_loop_disk(
        scratch.path(),
        "ebusy_d1.img",
        LINUX_FILESYSTEM_TYPE_GUID_BYTES,
        8,
        64,
        0,
    )
    .expect("shared d1");
    let p0 = make_shared_loop_disk(
        scratch.path(),
        "ebusy_p0.img",
        FERRAID_PARITY_TYPE_GUID_BYTES,
        8,
        64,
        0,
    )
    .expect("shared p0");

    // Mount dummy-p1 on both d0 and p0 so whole-disk O_EXCL returns EBUSY.
    test_fs::mkfs(&d0.p1, FsType::Ext4).expect("mkfs.ext4 d0 dummy-p1");
    test_fs::mkfs(&p0.p1, FsType::Ext4).expect("mkfs.ext4 p0 dummy-p1");
    let mp_d0 = tempfile::tempdir().unwrap();
    let mp_p0 = tempfile::tempdir().unwrap();
    let mnt_d0 = test_fs::mount(&d0.p1, mp_d0.path()).expect("mount d0 dummy-p1");
    let mnt_p0 = test_fs::mount(&p0.p1, mp_p0.path()).expect("mount p0 dummy-p1");
    let sibling_file = mnt_d0.path().join("sibling.txt");
    fs::write(&sibling_file, b"mounted-sibling-intact").unwrap();

    // Confirm whole disk really rejects O_EXCL with EBUSY while p1 is mounted.
    let busy_err = open_exclusive_backing::<ReadOnly>(d0.ld.path())
        .err()
        .expect("whole disk with mounted sibling must fail O_EXCL");
    assert!(
        busy_err.chain().any(|c| matches!(
            c.downcast_ref::<BackingOpenError>(),
            Some(BackingOpenError::KernelExclusiveBusy { .. })
        )),
        "expected KernelExclusiveBusy on whole disk, got {busy_err:#}"
    );

    // Format `--config-placement host` pool on payload p2 leaves.
    let report = format_pool_with_options(
        "ebusypool",
        &[d0.p2.clone(), d1.p2.clone()],
        std::slice::from_ref(&p0.p2),
        DEFAULT_GRANULE_SIZE,
        RIG_REGION_SIZE,
        &CreateOptions {
            config_placement: ConfigPlacement::Host,
            data_init: DataInitMode::Adopt,
            host_config_dirs: vec![host_dir.clone()],
            ..Default::default()
        },
    )
    .expect("format host-config pool on p2 leaves while p1 is mounted");

    let d0_p2_guid = d0.table.partitions[1].part_uuid_guid();
    let p0_p2_guid = p0.table.partitions[1].part_uuid_guid();
    wait_by_partuuid(d0_p2_guid).unwrap();
    wait_by_partuuid(d1.table.partitions[1].part_uuid_guid()).unwrap();
    wait_by_partuuid(p0_p2_guid).unwrap();

    let whole_disks = vec![
        d0.ld.path().to_path_buf(),
        d1.ld.path().to_path_buf(),
        p0.ld.path().to_path_buf(),
    ];
    let leaf_disks = vec![d0.p2.clone(), d1.p2.clone(), p0.p2.clone()];

    // 1. Explicit whole-disk assembly hits EBUSY fallback -> opens p2 kernel leaves.
    {
        let mut opts = OpenPoolOptions::for_pool("ebusypool");
        opts.host_config_dirs = vec![host_dir.clone()];
        let off = open_offline_pool(&whole_disks, &opts)
            .expect("explicit whole-disk open must fall back to p2 leaves on EBUSY");
        assert_eq!(off.disks[&d0_p2_guid].path, d0.p2);
        assert_eq!(off.disks[&p0_p2_guid].path, p0.p2);
    }

    // 2. Auto-scan with /sys/block (EBUSY fallback) AND with empty scan_dir
    //    (direct `auto_scanned` leaf fallback) both succeed.
    {
        let mut opts = OpenPoolOptions::for_pool("ebusypool");
        opts.host_config_dirs = vec![host_dir.clone()];
        let off = open_offline_pool(&[], &opts).expect("auto-scan EBUSY fallback");
        assert_eq!(off.disks[&d0_p2_guid].path, d0.p2);
        assert_eq!(off.disks[&p0_p2_guid].path, p0.p2);
    }
    {
        let mut opts = OpenPoolOptions::for_pool("ebusypool");
        opts.host_config_dirs = vec![host_dir.clone()];
        opts.scan_dir = Some(empty_scan_dir.clone());
        let off = open_offline_pool(&[], &opts).expect("auto-scan direct leaf fallback");
        assert_eq!(off.disks[&d0_p2_guid].path, d0.p2);
        assert_eq!(off.disks[&p0_p2_guid].path, p0.p2);
    }

    // 3. Live boot works both via explicit leaf paths and via auto-scan with mounted sibling.
    let m0 = marker(0x81);
    let m1 = marker(0x82);
    {
        let mut opts = StartOptions::for_pool("ebusypool");
        opts.host_config_dirs = vec![host_dir.clone()];
        let handle = start_array_with_options(&leaf_disks, opts).expect("explicit leaf boot");
        write_marker(&handle.vdevs()[0].bdev_path, MARK_OFF, &m0).unwrap();
        write_marker(&handle.vdevs()[1].bdev_path, MARK_OFF, &m1).unwrap();
        handle.stop().expect("stop after explicit leaf boot");
    }
    {
        let mut opts = StartOptions::for_pool("ebusypool");
        opts.host_config_dirs = vec![host_dir.clone()];
        let handle = start_array_with_options(&[], opts).expect("auto-scan EBUSY fallback boot");
        assert_eq!(
            read_dev(&handle.vdevs()[0].bdev_path, MARK_OFF, MARK_LEN).unwrap(),
            m0
        );
        assert_eq!(
            read_dev(&handle.vdevs()[1].bdev_path, MARK_OFF, MARK_LEN).unwrap(),
            m1
        );
        handle.stop().expect("stop after auto-scan boot");
    }
    assert_eq!(
        fs::read(&sibling_file).unwrap(),
        b"mounted-sibling-intact",
        "mounted sibling dummy-p1 must remain intact"
    );

    // Helper: mutate the host config.img in place via ConfigMirror::update.
    let host_cfg = host_dir
        .join(report.array_guid.to_hex())
        .join(CONFIG_IMG_FILENAME);
    let update_host_meta = |f: Box<dyn FnOnce(&mut ArrayMeta)>| {
        let expect_guid = PoolGuid::try_new(report.array_guid).unwrap();
        let hdev = FileDev::open(&host_cfg, true).unwrap();
        let (mut mirror, _) = block_on(ConfigMirror::assemble(
            vec![(hdev, ReplicaId::Host(0))],
            Some(&expect_guid),
        ))
        .unwrap();
        block_on(mirror.update(f)).unwrap();
    };

    // 4. Partition leaf with `intent_part_uuid.is_some()` is rejected with InvalidMemberBacking.
    let bogus_intent = IntentPartUuid::from_bytes([0x77; 16]).unwrap();
    update_host_meta(Box::new(move |m| {
        let p = m
            .members
            .iter_mut()
            .find(|mm| mm.role() == MemberRole::Parity)
            .unwrap();
        *p = MemberMeta::new_parity(
            p.part_uuid,
            ParityKind::P,
            p.state,
            p.usable_bytes,
            p.parity_epoch(),
            p.meta_part_uuid,
            Some(bogus_intent),
        );
    }));
    {
        let mut opts = OpenPoolOptions::for_pool("ebusypool");
        opts.host_config_dirs = vec![host_dir.clone()];
        let err = open_offline_pool(&whole_disks, &opts)
            .err()
            .expect("partition leaf with intent_part_uuid must be rejected");
        assert!(
            err.chain().any(|c| matches!(
                c.downcast_ref::<AssembleError>(),
                Some(AssembleError::InvalidMemberBacking { detail })
                    if detail.contains("is a kernel partition leaf")
                        && detail.contains("cannot use a dedicated GPT intent partition")
            )),
            "expected InvalidMemberBacking for intent_part_uuid on leaf, got {err:#}"
        );
    }

    // 5. Undersized partition leaf (`usable > dev_len`) via `try_open_partition_leaf_for_member`
    //    (auto-scan leaf path with empty `scan_dir` bypasses whole-disk `bind_array_members`
    //    size gating and hits `resolve.rs` `usable > dev_len` directly).
    update_host_meta(Box::new(move |m| {
        let p = m
            .members
            .iter_mut()
            .find(|mm| mm.role() == MemberRole::Parity)
            .unwrap();
        *p = MemberMeta::new_parity(
            p.part_uuid,
            ParityKind::P,
            p.state,
            d0.p2_len + (1 << 20),
            p.parity_epoch(),
            p.meta_part_uuid,
            None,
        );
        let d = m
            .members
            .iter_mut()
            .find(|mm| mm.label() == "data-0")
            .unwrap();
        d.usable_bytes = d0.p2_len + (1 << 20);
    }));
    {
        let mut opts = OpenPoolOptions::for_pool("ebusypool");
        opts.host_config_dirs = vec![host_dir.clone()];
        opts.scan_dir = Some(empty_scan_dir.clone());
        let err = open_offline_pool(&[], &opts)
            .err()
            .expect("undersized partition leaf must be rejected");
        assert!(
            err.chain().any(|c| matches!(
                c.downcast_ref::<AssembleError>(),
                Some(AssembleError::InvalidMemberBacking { detail })
                    if detail.contains("partition leaf") && detail.contains("too small")
            )),
            "expected InvalidMemberBacking for undersized leaf, got {err:#}"
        );
    }

    mnt_p0.unmount().expect("unmount p0 dummy-p1");
    mnt_d0.unmount().expect("unmount d0 dummy-p1");
}

/// Passing a standalone `FERRAID_META_TYPE_GUID` kernel partition leaf to
/// `open_offline_pool` or `assemble_for_daemon` must fail with
/// `AssembleError::InvalidMemberBacking` naming `"standalone metadata partition leaf"`.
#[test]
#[ignore]
fn dm_assemble_rejects_standalone_meta_partition_leaf() {
    env_logger::try_init().ok();
    let scratch = tempfile::Builder::new()
        .prefix("ferraid-meta-leaf-")
        .tempdir_in(ferraid_test::scratch_base())
        .expect("scratch dir");
    let host_dir = scratch.path().join("pools");
    fs::create_dir_all(&host_dir).unwrap();

    let d0_img = scratch.path().join("d0.img");
    let p0_img = scratch.path().join("p0.img");
    create_sized_file(&d0_img, 16 << 20).unwrap();
    create_sized_file(&p0_img, 16 << 20).unwrap();

    format_pool_with_options(
        "metaleaf",
        std::slice::from_ref(&d0_img),
        std::slice::from_ref(&p0_img),
        DEFAULT_GRANULE_SIZE,
        RIG_REGION_SIZE,
        &CreateOptions {
            config_placement: ConfigPlacement::All,
            data_init: DataInitMode::Fresh,
            host_config_dirs: vec![host_dir.clone()],
            ..Default::default()
        },
    )
    .expect("format All pool");

    let loop_d0 = LoopDev::attach_partscan(&d0_img).unwrap();
    let loop_p0 = LoopDev::attach_partscan(&p0_img).unwrap();
    let d0_p1 = loop_d0.wait_part(1).unwrap();
    let d0_p2 = loop_d0.wait_part(2).unwrap();
    let p0_p1 = loop_p0.wait_part(1).unwrap();
    let p0_p2 = loop_p0.wait_part(2).unwrap();

    let mut opts = OpenPoolOptions::for_pool("metaleaf");
    opts.host_config_dirs = vec![host_dir];

    // Sanity check: whole disks open cleanly.
    let whole_ok = open_offline_pool(
        &[loop_d0.path().to_path_buf(), loop_p0.path().to_path_buf()],
        &opts,
    )
    .expect("whole disks must assemble cleanly");
    drop(whole_ok);

    let leaf_devs = vec![d0_p1, d0_p2, p0_p1, p0_p2];
    let assert_meta_leaf_rejected = |err: anyhow::Error, api: &str| {
        assert!(
            err.chain().any(|c| matches!(
                c.downcast_ref::<AssembleError>(),
                Some(AssembleError::InvalidMemberBacking { detail })
                    if detail.contains("standalone metadata partition leaf")
            )),
            "{api}: expected InvalidMemberBacking naming 'standalone metadata partition leaf', got {err:#}"
        );
    };

    let off_err = open_offline_pool(&leaf_devs, &opts)
        .err()
        .expect("open_offline_pool must reject standalone meta partition leaf");
    assert_meta_leaf_rejected(off_err, "open_offline_pool");

    let reactor = Rc::new(UringReactor::new(16).expect("UringReactor"));
    let daemon_err = assemble_for_daemon(&leaf_devs, &opts, &reactor)
        .err()
        .expect("assemble_for_daemon must reject standalone meta partition leaf");
    assert_meta_leaf_rejected(daemon_err, "assemble_for_daemon");
}

/// Phase-2 `verify_claimed_slice` on kernel partition leaves detects post-probe
/// drift across all four failure modes (`MissingParentGpt`, `PartUuidMismatch`,
/// changed bounds, and `TypeMismatch`) and returns `AssembleError::DeviceDrift`.
#[test]
#[ignore]
fn dm_verify_claimed_kernel_partition_drift() {
    env_logger::try_init().ok();
    let lbs = 512u64;

    let assert_device_drift = |err: anyhow::Error, needle: &str, case: &str| {
        assert!(
            err.chain().any(|c| matches!(
                c.downcast_ref::<AssembleError>(),
                Some(AssembleError::DeviceDrift { detail, .. }) if detail.contains(needle)
            )),
            "{case}: expected AssembleError::DeviceDrift containing {needle:?}, got {err:#}"
        );
    };

    // Part A: Payload kernel partition leaf drift (MissingParentGpt, PartUuidMismatch, bounds).
    {
        let scratch = tempfile::Builder::new()
            .prefix("ferraid-leaf-drift-")
            .tempdir_in(ferraid_test::scratch_base())
            .expect("scratch dir");
        let host_dir = scratch.path().join("pools");
        fs::create_dir_all(&host_dir).unwrap();

        // 8 MiB dummy-p1 + 60 MiB payload-p2 + 8 MiB tail headroom so Case 3 can grow p2 to 64 MiB.
        let d0 = make_shared_loop_disk(
            scratch.path(),
            "drift_d0.img",
            LINUX_FILESYSTEM_TYPE_GUID_BYTES,
            8,
            60,
            8,
        )
        .expect("shared d0");
        let p0_img = scratch.path().join("drift_p0.img");
        create_sized_file(&p0_img, 68 << 20).unwrap();
        let loop_p0 = LoopDev::attach_raw(&p0_img).unwrap();

        format_pool_with_options(
            "driftpool",
            std::slice::from_ref(&d0.p2),
            &[loop_p0.path().to_path_buf()],
            DEFAULT_GRANULE_SIZE,
            RIG_REGION_SIZE,
            &CreateOptions {
                config_placement: ConfigPlacement::Host,
                data_init: DataInitMode::Adopt,
                host_config_dirs: vec![host_dir.clone()],
                ..Default::default()
            },
        )
        .expect("format host pool for leaf drift");

        let p1_orig = d0.table.partitions[0].clone();
        let p2_orig = d0.table.partitions[1].clone();
        let rewrite_d0_gpt = |p2: &GptPartition| {
            let f = OpenOptions::new()
                .read(true)
                .write(true)
                .open(&d0.img)
                .unwrap();
            write_gpt_layout(
                &f,
                d0.total_bytes,
                lbs,
                d0.disk_guid,
                &[p1_orig.clone(), p2.clone()],
            )
            .unwrap();
            f.sync_all().unwrap();
            flush_bufs(d0.ld.path()).unwrap();
        };

        let devs = vec![d0.p2.clone(), loop_p0.path().to_path_buf()];
        let mut opts = OpenPoolOptions::for_pool("driftpool");
        opts.host_config_dirs = vec![host_dir];

        // Case 1: MissingParentGpt between Phase 1 probe and Phase 2 claim.
        let err_missing = run_with_phase2_leaf_mutation(
            &d0.p2,
            true,
            || open_offline_pool(&devs, &opts).map(|_| ()),
            || {
                zero_gpt_headers(&d0.img, d0.total_bytes, lbs).unwrap();
                flush_bufs(d0.ld.path()).unwrap();
            },
        )
        .expect_err("wiped parent GPT must fail with DeviceDrift");
        assert_device_drift(
            err_missing,
            "lost verified parent GPT entry",
            "MissingParentGpt",
        );

        // Restore original GPT for Case 2.
        rewrite_d0_gpt(&p2_orig);

        // Case 2: PartUuidMismatch between Phase 1 probe and Phase 2 claim.
        let mut p2_wrong_uuid = p2_orig.clone();
        p2_wrong_uuid.part_uuid = generate_gpt_uuid().unwrap();
        let err_pu = run_with_phase2_leaf_mutation(
            &d0.p2,
            true,
            || open_offline_pool(&devs, &opts).map(|_| ()),
            || rewrite_d0_gpt(&p2_wrong_uuid),
        )
        .expect_err("mutated PARTUUID must fail with DeviceDrift");
        assert_device_drift(err_pu, "PARTUUID changed after probe", "PartUuidMismatch");

        // Restore original GPT for Case 3.
        rewrite_d0_gpt(&p2_orig);

        // Case 3: Bounds changed (grow p2 from 60 MiB to 64 MiB in BOTH parent GPT and kernel
        // partition slot so `verified_kernel_partition` passes and `dev_len != expected_len` fires).
        let grown_len = 64u64 << 20;
        let mut p2_grown = p2_orig.clone();
        p2_grown.last_lba = (d0.p2_off + grown_len) / lbs - 1;
        let err_bounds = run_with_phase2_leaf_mutation(
            &d0.p2,
            true,
            || open_offline_pool(&devs, &opts).map(|_| ()),
            || {
                rewrite_d0_gpt(&p2_grown);
                blkpg_resize_partition(d0.ld.path(), 2, d0.p2_off as i64, grown_len as i64)
                    .unwrap();
                flush_bufs(d0.ld.path()).unwrap();
            },
        )
        .expect_err("resized kernel partition bounds must fail with DeviceDrift");
        assert_device_drift(err_bounds, "bounds changed after probe", "changed bounds");
    }

    // Part B: External intent kernel partition leaf `TypeMismatch` in Phase 2 `verify_claimed_slice`
    // (`open_parity_intent_part` resolves via `/dev/disk/by-partuuid`, then claims `ext_p1`).
    {
        let fx = create_external_intent_pool("driftext").expect("external intent pool");
        let devs = vec![
            fx.loop_d0.path().to_path_buf(),
            fx.loop_p0.path().to_path_buf(),
        ];
        let mut opts = OpenPoolOptions::for_pool(&fx.pool_name);
        opts.host_config_dirs = vec![fx.pools_dir.clone()];
        opts.intent_log_dir = Some(fx.intent_dir.clone());

        let err_type = run_with_phase2_leaf_mutation(
            &fx.ext_p1,
            false,
            || open_offline_pool(&devs, &opts).map(|_| ()),
            || {
                let f = OpenOptions::new()
                    .read(true)
                    .write(true)
                    .open(&fx.ext_img)
                    .unwrap();
                write_gpt_layout(
                    &f,
                    fx.ext_len,
                    lbs,
                    fx.ext_disk_guid,
                    &[GptPartition {
                        part_num: 1,
                        type_guid: LINUX_FILESYSTEM_TYPE_GUID_BYTES,
                        part_uuid: fx.ext_raw_uuid,
                        first_lba: fx.ext_p1_off / lbs,
                        last_lba: (fx.ext_p1_off + fx.ext_p1_len) / lbs - 1,
                        attributes: 0,
                        name: "mutated-type".into(),
                    }],
                )
                .unwrap();
                f.sync_all().unwrap();
                flush_bufs(fx.loop_ext.path()).unwrap();
            },
        )
        .expect_err("mutated GPT type on intent leaf must fail with DeviceDrift");
        assert_device_drift(err_type, "GPT type changed after probe", "TypeMismatch");
    }
}

/// `resolve_by_partuuid_link` `if is_block` verification against parent GPT:
/// verifies healthy resolution to `IntentLocation::External`, then verifies
/// `TypeMismatch`, `PartUuidMismatch`, and `MissingParentGpt` refusals.
#[test]
#[ignore]
fn dm_resolve_by_partuuid_link_verifies_parent_gpt() {
    env_logger::try_init().ok();
    let fx = create_external_intent_pool("partuuidchk").expect("external intent fixture");
    let lbs = 512u64;

    // Pass ONLY d0 + p0 (omit loop_ext) so `resolve_from_probed_disks` falls through to
    // `resolve_by_partuuid_link` (`/dev/disk/by-partuuid/<intent_uuid>`).
    let devs = vec![
        fx.loop_d0.path().to_path_buf(),
        fx.loop_p0.path().to_path_buf(),
    ];
    let mut opts = OpenPoolOptions::for_pool(&fx.pool_name);
    opts.host_config_dirs = vec![fx.pools_dir.clone()];
    opts.intent_log_dir = Some(fx.intent_dir.clone());

    // 1. Positive control: valid parent GPT resolves to IntentLocation::External.
    {
        let off = open_offline_pool(&devs, &opts)
            .expect("valid external intent partition must resolve via by-partuuid");
        let p0_disk = &off.disks[&fx.p0_part_uuid.as_guid()];
        assert!(
            matches!(p0_disk.intent_part, Some((_, IntentLocation::External))),
            "expected External intent location"
        );
    }

    let rewrite_ext_gpt = |type_guid: [u8; 16], part_uuid: [u8; 16]| {
        let f = OpenOptions::new()
            .read(true)
            .write(true)
            .open(&fx.ext_img)
            .unwrap();
        write_gpt_layout(
            &f,
            fx.ext_len,
            lbs,
            fx.ext_disk_guid,
            &[GptPartition {
                part_num: 1,
                type_guid,
                part_uuid,
                first_lba: fx.ext_p1_off / lbs,
                last_lba: (fx.ext_p1_off + fx.ext_p1_len) / lbs - 1,
                attributes: 0,
                name: "ferraid-ext-intent".into(),
            }],
        )
        .unwrap();
        f.sync_all().unwrap();
        flush_bufs(fx.loop_ext.path()).unwrap();
    };

    // 2. TypeMismatch: parent GPT type changed from FERRAID_INTENT_TYPE_GUID to Linux FS.
    rewrite_ext_gpt(LINUX_FILESYSTEM_TYPE_GUID_BYTES, fx.ext_raw_uuid);
    assert!(
        fx.by_partuuid.exists(),
        "by-partuuid symlink must still exist for TypeMismatch check"
    );
    let err_type = open_offline_pool(&devs, &opts)
        .err()
        .expect("TypeMismatch must fail");
    let msg_type = format!("{err_type:#}");
    assert!(
        msg_type.contains("has GPT type") && msg_type.contains(FERRAID_INTENT_TYPE_GUID),
        "unexpected TypeMismatch error: {msg_type}"
    );

    // 3. PartUuidMismatch: parent GPT PARTUUID changed while by-partuuid link still points here.
    let wrong_raw_uuid = generate_gpt_uuid().unwrap();
    rewrite_ext_gpt(FERRAID_INTENT_TYPE_GUID_BYTES, wrong_raw_uuid);
    assert!(
        fx.by_partuuid.exists(),
        "by-partuuid symlink must still exist for PartUuidMismatch check"
    );
    let err_pu = open_offline_pool(&devs, &opts)
        .err()
        .expect("PartUuidMismatch must fail");
    let msg_pu = format!("{err_pu:#}");
    assert!(
        msg_pu.contains("has verified PARTUUID") && msg_pu.contains(&fx.intent_uuid.to_string()),
        "unexpected PartUuidMismatch error: {msg_pu}"
    );

    // 4. MissingParentGpt: primary + backup GPT headers wiped on parent loop disk.
    zero_gpt_headers(&fx.ext_img, fx.ext_len, lbs).unwrap();
    flush_bufs(fx.loop_ext.path()).unwrap();
    assert!(
        fx.by_partuuid.exists(),
        "by-partuuid symlink must still exist for MissingParentGpt check"
    );
    let err_missing = open_offline_pool(&devs, &opts)
        .err()
        .expect("MissingParentGpt must fail");
    let msg_missing = format!("{err_missing:#}");
    assert!(
        msg_missing.contains("could not be verified against its parent GPT partition table"),
        "unexpected MissingParentGpt error: {msg_missing}"
    );
}

/// Parity self-replace (`reattach`) reusing an external dedicated
/// `FERRAID_INTENT_TYPE_GUID` partition resolved via `/dev/disk/by-partuuid/<uuid>`
/// (`FoundPart::ExternalDev`): rejects foreign intent owner before claim, then
/// reuses the blank/owned external partition without creating host `intent_*.img`.
#[test]
#[ignore]
fn dm_replace_parity_reuses_external_intent_partition() {
    env_logger::try_init().ok();
    let fx = create_external_intent_pool("repextintent").expect("external intent fixture");
    let devs = vec![
        fx.loop_d0.path().to_path_buf(),
        fx.loop_p0.path().to_path_buf(),
    ];
    let mut start_opts = StartOptions::for_pool(&fx.pool_name);
    start_opts.host_config_dirs = vec![fx.pools_dir.clone()];
    start_opts.intent_log_dir = Some(fx.intent_dir.clone());

    let handle = start_array_with_options(&devs, start_opts).expect("boot with external intent");
    let m0 = marker(0x93);
    write_marker(&handle.vdevs()[0].bdev_path, MARK_OFF, &m0).unwrap();
    assert!(
        list_host_intent_files(&fx.intent_dir, fx.array_guid).is_empty(),
        "dedicated external intent partition must not materialize host intent_*.img"
    );

    // Fail parity-0 (atomically releases both parity-0 dev and external intent handles).
    handle.fail("parity-0").expect("fail parity-0");
    assert_eq!(
        handle
            .status()
            .unwrap()
            .members
            .iter()
            .find(|m| m.label() == "parity-0")
            .unwrap()
            .health,
        DiskHealth::Failed
    );

    // 1. Format external intent partition with a foreign parity owner -> reattach MUST refuse.
    let foreign_pu = PayloadPartUuid::try_new(generate_guid().unwrap()).unwrap();
    {
        let backing = open_exclusive_backing::<ReadWrite>(&fx.ext_p1)
            .expect("ext_p1 must be unlocked after parity-0 fail");
        let fdev = backing.into_file_dev().unwrap();
        let foreign_ip = intent_params_with_epoch(
            *fx.array_guid.as_bytes(),
            *foreign_pu.as_bytes(),
            RIG_REGION_SIZE,
            fx.usable_bytes,
            0,
        );
        block_on(format_parity_intent(fdev, &foreign_ip)).expect("format foreign intent");
    }
    let foreign_err = handle
        .reattach("parity-0")
        .expect_err("reattach with foreign-owned external intent partition must fail");
    assert!(
        format!("{foreign_err:#}").contains("is owned by parity member"),
        "unexpected foreign owner error: {foreign_err:#}"
    );
    assert!(
        list_host_intent_files(&fx.intent_dir, fx.array_guid).is_empty(),
        "failed external intent owner check must not fall back to creating host intent_*.img"
    );
    assert_eq!(
        handle
            .status()
            .unwrap()
            .members
            .iter()
            .find(|m| m.label() == "parity-0")
            .unwrap()
            .health,
        DiskHealth::Failed
    );

    // 2. Zero A/B intent headers so ext_p1 is cleanly reusable, then reattach parity-0.
    {
        let backing = open_exclusive_backing::<ReadWrite>(&fx.ext_p1)
            .expect("open ext_p1 to clear foreign header");
        let fdev = backing.into_file_dev().unwrap();
        let zero = ferraid_core::blockdev::AlignedBuf::new(PAGE_SIZE);
        block_on(async {
            fdev.write_at(0, &zero).await.unwrap();
            fdev.write_at(PAGE_SIZE as u64, &zero).await.unwrap();
            fdev.flush().await.unwrap();
        });
    }
    let job = handle
        .reattach("parity-0")
        .expect("reattach parity-0 reusing external intent partition");
    let done = handle.wait_job(job).expect("wait for parity-0 rebuild");
    assert_eq!(done.terminal, JobTerminalState::Succeeded);
    assert_eq!(
        handle
            .status()
            .unwrap()
            .members
            .iter()
            .find(|m| m.label() == "parity-0")
            .unwrap()
            .health,
        DiskHealth::Healthy
    );
    assert!(
        list_host_intent_files(&fx.intent_dir, fx.array_guid).is_empty(),
        "successful ExternalDev reuse must not create host intent_*.img"
    );

    // Committed config preserves parity-0's dedicated `intent_part_uuid`.
    let cfg_path = host_config_paths_for_pool(std::slice::from_ref(&fx.pools_dir), fx.array_guid)
        .into_iter()
        .next()
        .unwrap();
    let committed = read_verified_config_img(&cfg_path).expect("verified host config.img");
    let p0_meta = committed
        .meta
        .members
        .iter()
        .find(|m| m.label() == "parity-0")
        .unwrap();
    assert_eq!(p0_meta.intent_part_uuid(), Some(fx.intent_uuid));
    assert_eq!(
        read_dev(&handle.vdevs()[0].bdev_path, MARK_OFF, MARK_LEN).unwrap(),
        m0
    );

    let scrub = handle.scrub().expect("scrub after external intent rebuild");
    assert_eq!(scrub.scrub_report().unwrap().repaired_parity, 0);
    handle
        .stop()
        .expect("clean stop after external intent reuse");

    // Verify ext_p1 carries a clean-shutdown IntentLog owned by (array_guid, p0_part_uuid).
    let ext_fdev = FileDev::open(&fx.ext_p1, false).expect("open ext_p1 RO");
    let opened = block_on(IntentLog::open(ext_fdev)).expect("ext_p1 must hold a valid IntentLog");
    assert!(opened.was_clean_shutdown());
    assert_eq!(opened.params().array_uuid(), fx.array_guid.as_bytes());
    assert_eq!(
        opened.params().parity_part_uuid(),
        fx.p0_part_uuid.as_bytes()
    );
}

/// Scoped wipe (`wipe_member_slices_locked`) directly on kernel partition leaves:
/// matching `target_part_uuids` wiped (`Ok(true)`), `keep_part_uuids` untouched
/// (`Ok(false)`), non-meta/intent leaf untouched (`Ok(false)`), and
/// `allow_unowned_pool_headers` controls unowned pool-matching leaves.
#[test]
#[ignore]
fn dm_wipe_member_slices_kernel_partition_leaf() {
    env_logger::try_init().ok();
    let scratch = tempfile::Builder::new()
        .prefix("ferraid-wipe-leaf-")
        .tempdir_in(ferraid_test::scratch_base())
        .expect("scratch dir");
    let lbs = 512u64;
    let total_bytes = 24u64 << 20;
    let img = scratch.path().join("wipe_leaves.img");
    create_sized_file(&img, total_bytes).unwrap();

    let p_spec = |num: u32, ty: [u8; 16], start_mb: u64, len_mb: u64, name: &str| GptPartition {
        part_num: num,
        type_guid: ty,
        part_uuid: generate_gpt_uuid().unwrap(),
        first_lba: (start_mb << 20) / lbs,
        last_lba: ((start_mb + len_mb) << 20) / lbs - 1,
        attributes: 0,
        name: name.into(),
    };
    let tbl = write_and_verify_gpt_file(
        &img,
        total_bytes,
        lbs,
        &[
            p_spec(1, LINUX_FILESYSTEM_TYPE_GUID_BYTES, 1, 4, "leaf-payload"),
            p_spec(2, FERRAID_META_TYPE_GUID_BYTES, 6, 4, "leaf-meta"),
            p_spec(3, FERRAID_INTENT_TYPE_GUID_BYTES, 11, 4, "leaf-intent"),
            p_spec(4, FERRAID_META_TYPE_GUID_BYTES, 16, 4, "leaf-corrupt"),
        ],
    )
    .expect("write 4-partition GPT");

    let ld = LoopDev::attach_partscan(&img).unwrap();
    let p1 = ld.wait_part(1).unwrap();
    let p2 = ld.wait_part(2).unwrap();
    let p3 = ld.wait_part(3).unwrap();
    let p4 = ld.wait_part(4).unwrap();

    let pu1 = tbl.partitions[0].part_uuid_typed().unwrap();
    let pu2 = tbl.partitions[1].part_uuid_typed().unwrap();
    let pu3 = tbl.partitions[2].part_uuid_typed().unwrap();
    let pu4 = tbl.partitions[3].part_uuid_typed().unwrap();

    let array_guid = generate_guid().unwrap();
    let other_guid = generate_guid().unwrap();
    let sample_meta = ArrayMeta {
        format_version: ARRAY_META_FORMAT_VERSION,
        config_placement: ConfigPlacement::All,
        array_guid: PoolGuid::try_new(array_guid).unwrap(),
        array_name: PoolName::new("wipeleaf").unwrap(),
        granule_size: DEFAULT_GRANULE_SIZE,
        region_size: RIG_REGION_SIZE,
        io_align: DEFAULT_IO_ALIGN,
        expected_host_replicas: 0,
        members: vec![
            MemberMeta::new_data(
                PayloadPartUuid::try_new(generate_guid().unwrap()).unwrap(),
                DataSlot::new(0).unwrap(),
                MemberState::Ok,
                4 << 20,
                Some(MetaPartUuid::try_new(pu2.as_guid()).unwrap()),
            ),
            MemberMeta::new_parity(
                PayloadPartUuid::try_new(generate_guid().unwrap()).unwrap(),
                ParityKind::P,
                MemberState::Ok,
                4 << 20,
                0,
                None,
                None,
            ),
        ],
        lineage: Vec::new(),
    };
    sample_meta.validate().unwrap();

    // Stamp valid ConfigPage on p1 (non-meta leaf) and p2 (meta leaf).
    for leaf in [&p1, &p2] {
        let fdev = FileDev::open(leaf, true).unwrap();
        block_on(ConfigMirror::format(
            vec![(fdev, ReplicaId::Host(0))],
            sample_meta.clone(),
        ))
        .unwrap();
    }
    // Stamp valid IntentLog on p3 (intent leaf).
    {
        let fdev = FileDev::open(&p3, true).unwrap();
        let ip = intent_params_with_epoch(
            *array_guid.as_bytes(),
            *generate_guid().unwrap().as_bytes(),
            RIG_REGION_SIZE,
            4 << 20,
            0,
        );
        block_on(format_parity_intent(fdev, &ip)).unwrap();
    }
    // Stamp non-zero corrupt bytes on p4 (meta leaf).
    {
        let backing = open_exclusive_backing::<ReadWrite>(&p4).unwrap();
        let fdev = backing.into_file_dev().unwrap();
        let mut garbage = ferraid_core::blockdev::AlignedBuf::new(PAGE_SIZE);
        garbage.as_mut_slice().fill(0xDE);
        block_on(async {
            fdev.write_at(0, &garbage).await.unwrap();
            fdev.flush().await.unwrap();
        });
    }

    let make_scope =
        |guid: Guid, targets: &[PartUuid], keeps: &[PartUuid], allow_unowned: bool| -> WipeScope {
            WipeScope {
                array_guid: guid,
                target_part_uuids: targets.iter().copied().collect::<BTreeSet<_>>(),
                keep_part_uuids: keeps.iter().copied().collect::<BTreeSet<_>>(),
                allow_unowned_pool_headers: allow_unowned,
            }
        };

    // 1. Non-meta/intent leaf (p1) is NEVER wiped, even when explicitly targeted + allow_unowned.
    {
        let b1 = open_exclusive_backing::<ReadWrite>(&p1).unwrap();
        assert!(
            !wipe_member_slices_locked(&b1, &make_scope(array_guid, &[pu1], &[], true)).unwrap()
        );
        let fdev = b1.clone_file_dev().unwrap();
        assert!(block_on(read_best(&fdev, None)).unwrap().is_some());
    }

    // 2. Meta leaf (p2) in keep_part_uuids is untouched even when allow_unowned=true.
    {
        let b2 = open_exclusive_backing::<ReadWrite>(&p2).unwrap();
        assert!(
            !wipe_member_slices_locked(&b2, &make_scope(array_guid, &[], &[pu2], true)).unwrap()
        );
        // 3. Unowned meta leaf with allow_unowned=false is untouched.
        assert!(!wipe_member_slices_locked(&b2, &make_scope(array_guid, &[], &[], false)).unwrap());
        // 4a. Unowned meta leaf with allow_unowned=true but wrong array_guid is untouched.
        assert!(!wipe_member_slices_locked(&b2, &make_scope(other_guid, &[], &[], true)).unwrap());
        let fdev = b2.clone_file_dev().unwrap();
        assert!(block_on(read_best(&fdev, None)).unwrap().is_some());
        drop(fdev);
        // 4b. Unowned meta leaf with allow_unowned=true and matching array_guid IS wiped.
        assert!(wipe_member_slices_locked(&b2, &make_scope(array_guid, &[], &[], true)).unwrap());
        let fdev = b2.clone_file_dev().unwrap();
        assert!(block_on(read_best(&fdev, None)).unwrap().is_none());
        assert_eq!(
            read_dev(&p2, 0, PAGE_SIZE * 2).unwrap(),
            vec![0u8; PAGE_SIZE * 2]
        );
    }

    // 5. Intent leaf (p3) matching target_part_uuids IS wiped even with allow_unowned=false,
    //    and a second wipe returns Ok(false) once A/B pages are zeroed.
    {
        let b3 = open_exclusive_backing::<ReadWrite>(&p3).unwrap();
        let scope = make_scope(array_guid, &[pu3], &[], false);
        assert!(wipe_member_slices_locked(&b3, &scope).unwrap());
        assert_eq!(
            read_dev(&p3, 0, PAGE_SIZE * 2).unwrap(),
            vec![0u8; PAGE_SIZE * 2]
        );
        assert!(!wipe_member_slices_locked(&b3, &scope).unwrap());
    }

    // 6. Corrupt non-zero meta leaf (p4) matching target_part_uuids IS wiped cleanly.
    {
        let b4 = open_exclusive_backing::<ReadWrite>(&p4).unwrap();
        let scope = make_scope(array_guid, &[pu4], &[], false);
        assert!(wipe_member_slices_locked(&b4, &scope).unwrap());
        assert_eq!(
            read_dev(&p4, 0, PAGE_SIZE * 2).unwrap(),
            vec![0u8; PAGE_SIZE * 2]
        );
    }
}
