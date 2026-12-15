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
//! Two additional non-root smoke tests verify symmetric `--mode gpt`
//! partitioning + surviving data-disk discovery (with `sfdisk --verify` when
//! available) and `--mode external` zero-touch + secondary `--config-backup`
//! recovery during ordinary `cargo test --workspace`.

use std::fs::{self, File, OpenOptions};
use std::future::Future;
use std::io::{Read, Seek, SeekFrom, Write};
use std::os::unix::fs::{FileExt, symlink};
use std::path::{Path, PathBuf};
use std::pin::pin;
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};
use std::task::{Context as TaskContext, Poll, Waker};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail, ensure};
use ferraid_control::admin::pool_create::{CreateOptions, DataInitMode, format_pool_with_options};
use ferraid_control::control::pool_service::discover_all_pools;
use ferraid_core::array::DiskHealth;
use ferraid_core::blockdev::BlockDev;
use ferraid_core::config_store::{ConfigMirror, read_best};
use ferraid_core::dev_adapters::WindowedDev;
use ferraid_core::file_dev::FileDev;
use ferraid_core::layout::{DEFAULT_GRANULE_SIZE, align_up};
use ferraid_core::meta::{
    ARRAY_META_FORMAT_VERSION, ArrayMeta, DataDiskIdentity, FsKind, Guid, MemberMeta, MemberRole,
    MemberState, MetadataMode, ParityScheme,
};
use ferraid_core::meta_region::{MEMBER_META_TAIL_BYTES, MetaGeometry, probe_anchor};
use ferraid_datapath::coordinator::StartOptions;
use ferraid_datapath::disk::discovery::{PoolLocality, classify_pool_locality, scan_groups};
use ferraid_datapath::disk::gpt::{
    FERRAID_META_TYPE_GUID, FERRAID_META_TYPE_GUID_BYTES, FERRAID_PARITY_TYPE_GUID,
    FERRAID_PARITY_TYPE_GUID_BYTES, GptPartition, LINUX_FILESYSTEM_TYPE_GUID,
    LINUX_FILESYSTEM_TYPE_GUID_BYTES, generate_gpt_uuid, plan_append_meta_partition,
    plan_member_gpt, read_gpt_at, write_gpt_layout,
};
use ferraid_datapath::disk::host_config::{
    CONFIG_FILENAME, PosixHostConfigStore, host_stores_for_pool, read_verified_config_file,
};
use ferraid_datapath::disk::member_format::{
    data_meta_geometry, external_intent_path, format_parity_intent, generate_guid,
    geometry_from_anchor, intent_params_with_epoch, open_parity_intent, parity_meta_geometry,
    write_member_anchor,
};
use ferraid_datapath::disk::preflight::{
    ForeignSignature, PlannedAction, PreflightOpts, TargetRole, dedup_canonical_devices,
    preflight_check_target,
};
use ferraid_datapath::ublk::array_target::start_array_with_options;
use ferraid_test::array_rig::{RIG_REGION_SIZE, create_sized_file};
use ferraid_test::fs::{self as test_fs, FsType};
use ferraid_test::workload::{self, WorkloadConfig};
use sha2::{Digest, Sha256};

/// Minimum whole-disk size (MiB) whose GPT Partition 1 easily fits `mkfs.xfs`
/// (modern `xfsprogs` requires >= 300 MiB).
const XFS_DISK_BYTES: u64 = 400 << 20;
/// Fast raw-disk size (MiB) for GPT / marker / External conformance tests.
const RAW_DISK_BYTES: u64 = 64 << 20;
/// Marker offset inside data payload (granule-aligned, inside region 0).
const MARK_OFF: u64 = 4 << 20;
const MARK_LEN: usize = 128 << 10;

/// Synchronously drive `FileDev` and `PosixHostConfigStore` futures (which
/// never yield `Poll::Pending`) without pulling an async runtime into
/// `ferraid-test`.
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

fn run_cmd_stdout(cmd: &mut Command) -> Result<String> {
    let out = cmd
        .output()
        .with_context(|| format!("failed to spawn {cmd:?}"))?;
    ensure!(
        out.status.success(),
        "{cmd:?} failed (status {:?}): stdout={} stderr={}",
        out.status.code(),
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr),
    );
    Ok(String::from_utf8_lossy(&out.stdout).trim().to_string())
}

/// RAII loopback block device (`losetup --find --show [--partscan]`), detached
/// with retries on drop so panics never leak loop nodes.
struct LoopDev {
    path: PathBuf,
}

impl LoopDev {
    fn attach(backing: &Path, partscan: bool) -> Result<Self> {
        let mut cmd = Command::new("losetup");
        cmd.arg("--find").arg("--show");
        if partscan {
            cmd.arg("--partscan");
        }
        cmd.arg(backing);
        let raw = run_cmd_stdout(&mut cmd)?;
        ensure!(!raw.is_empty(), "losetup returned empty device path");
        let _ = Command::new("udevadm")
            .args(["settle", "--timeout=5"])
            .status();
        Ok(Self {
            path: PathBuf::from(raw),
        })
    }

    fn attach_partscan(backing: &Path) -> Result<Self> {
        Self::attach(backing, true)
    }

    fn attach_raw(backing: &Path) -> Result<Self> {
        Self::attach(backing, false)
    }

    fn path(&self) -> &Path {
        &self.path
    }

    /// Wait for kernel partition node `<loop>p<n>` to appear after `--partscan`.
    fn wait_part(&self, part_num: u32) -> Result<PathBuf> {
        let p = PathBuf::from(format!("{}p{part_num}", self.path.display()));
        let _ = Command::new("udevadm").arg("settle").status();
        let deadline = Instant::now() + Duration::from_secs(5);
        while !p.exists() {
            if Instant::now() >= deadline {
                bail!(
                    "partition node {} did not appear after losetup --partscan",
                    p.display()
                );
            }
            std::thread::sleep(Duration::from_millis(50));
        }
        Ok(p)
    }
}

impl Drop for LoopDev {
    fn drop(&mut self) {
        for _ in 0..20 {
            let ok = Command::new("losetup")
                .arg("-d")
                .arg(&self.path)
                .status()
                .map(|s| s.success())
                .unwrap_or(false);
            if ok {
                return;
            }
            std::thread::sleep(Duration::from_millis(150));
        }
        log::warn!("failed to detach loop device {}", self.path.display());
    }
}

/// RAII device-mapper linear holder (`dmsetup create` / `dmsetup remove`).
struct DmLinearGuard {
    name: String,
}

impl DmLinearGuard {
    fn create(prefix: &str, backing_dev: &Path) -> Result<Self> {
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let id = SEQ.fetch_add(1, Ordering::Relaxed);
        let name = format!("{prefix}-{}-{id}", std::process::id());
        let sectors = run_cmd_stdout(Command::new("blockdev").arg("--getsz").arg(backing_dev))?;
        let table = format!("0 {sectors} linear {} 0", backing_dev.display());
        run_cmd_stdout(
            Command::new("dmsetup")
                .arg("create")
                .arg(&name)
                .arg("--table")
                .arg(&table),
        )?;
        let node = PathBuf::from(format!("/dev/mapper/{name}"));
        let deadline = Instant::now() + Duration::from_secs(5);
        while !node.exists() {
            if Instant::now() >= deadline {
                let _ = Command::new("dmsetup").args(["remove", &name]).status();
                bail!("dm node {} did not appear", node.display());
            }
            std::thread::sleep(Duration::from_millis(50));
        }
        Ok(Self { name })
    }
}

impl Drop for DmLinearGuard {
    fn drop(&mut self) {
        for _ in 0..20 {
            let ok = Command::new("dmsetup")
                .args(["remove", &self.name])
                .status()
                .map(|s| s.success())
                .unwrap_or(false);
            if ok {
                return;
            }
            std::thread::sleep(Duration::from_millis(150));
        }
        log::warn!("failed to remove dm device {}", self.name);
    }
}

/// RAII read-only mount (`mount -o ro,norecovery`) so cleanly-unmounted XFS
/// devices can be mounted without writing to the XFS log.
struct RoMountGuard {
    mount_point: PathBuf,
    unmounted: bool,
}

impl RoMountGuard {
    fn mount_ro_norecovery(dev: &Path, mount_point: &Path) -> Result<Self> {
        run_cmd_stdout(
            Command::new("mount")
                .arg("-o")
                .arg("ro,norecovery")
                .arg(dev)
                .arg(mount_point),
        )?;
        Ok(Self {
            mount_point: mount_point.to_path_buf(),
            unmounted: false,
        })
    }

    fn path(&self) -> &Path {
        &self.mount_point
    }

    fn unmount(mut self) -> Result<()> {
        self.do_unmount()
    }

    fn do_unmount(&mut self) -> Result<()> {
        if self.unmounted {
            return Ok(());
        }
        self.unmounted = true;
        run_cmd_stdout(Command::new("umount").arg(&self.mount_point))?;
        Ok(())
    }
}

impl Drop for RoMountGuard {
    fn drop(&mut self) {
        if !self.unmounted {
            let _ = self.do_unmount();
        }
    }
}

fn sfdisk_verify(target: &Path) -> Result<String> {
    run_cmd_stdout(Command::new("sfdisk").arg("--verify").arg(target))
}

fn sfdisk_json(target: &Path) -> Result<serde_json::Value> {
    let raw = run_cmd_stdout(Command::new("sfdisk").arg("--json").arg(target))?;
    serde_json::from_str(&raw)
        .with_context(|| format!("parse sfdisk --json for {}", target.display()))
}

fn xfs_repair_check(dev: &Path) -> Result<()> {
    let _ = run_cmd_stdout(Command::new("xfs_repair").arg("-n").arg(dev))?;
    Ok(())
}

fn flush_bufs(dev: &Path) -> Result<()> {
    let _ = run_cmd_stdout(Command::new("blockdev").arg("--flushbufs").arg(dev))?;
    Ok(())
}

fn sha256_path(path: &Path) -> Result<[u8; 32]> {
    let mut f = File::open(path).with_context(|| format!("open {} for sha256", path.display()))?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 1 << 20];
    loop {
        let n = f
            .read(&mut buf)
            .with_context(|| format!("read {} for sha256", path.display()))?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hasher.finalize().into())
}

fn read_range(path: &Path, off: u64, len: usize) -> Result<Vec<u8>> {
    let f = File::open(path).with_context(|| format!("open {}", path.display()))?;
    let mut buf = vec![0u8; len];
    f.read_exact_at(&mut buf, off)
        .with_context(|| format!("read {} bytes @ {off} from {}", len, path.display()))?;
    Ok(buf)
}

fn marker(salt: u8) -> Vec<u8> {
    (0..MARK_LEN).map(|i| (i as u8) ^ salt ^ 0x5A).collect()
}

fn write_marker(dev: &Path, off: u64, data: &[u8]) -> Result<()> {
    let mut f = OpenOptions::new()
        .write(true)
        .open(dev)
        .with_context(|| format!("open {} for write", dev.display()))?;
    f.seek(SeekFrom::Start(off)).context("seek")?;
    f.write_all(data).context("write marker")?;
    f.sync_all().context("sync_all (ublk FLUSH)")?;
    Ok(())
}

fn read_dev(dev: &Path, off: u64, len: usize) -> Result<Vec<u8>> {
    let mut f = File::open(dev).with_context(|| format!("open {}", dev.display()))?;
    f.seek(SeekFrom::Start(off)).context("seek")?;
    let mut buf = vec![0u8; len];
    f.read_exact(&mut buf).context("read marker")?;
    Ok(buf)
}

fn small_workload(seed: u64) -> WorkloadConfig {
    WorkloadConfig {
        seed,
        num_files: 16,
        min_file_size: 4096,
        max_file_size: 128 * 1024,
    }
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
    name: String,
    p1_len: u64,
    p2_len: u64,
    part_uuid: String,
    disk_guid: String,
    p2_dev_path: PathBuf,
}

struct ParityLoopSpec {
    name: String,
    p1_len: u64,
    p2_len: u64,
    p1_uuid: String,
    disk_guid: String,
    p2_dev_path: PathBuf,
}

/// Format a symmetric `MetadataMode::Gpt` pool directly onto EVERY member's
/// Partition 2 (data AND parity) plus `PosixHostConfigStore`, touching ZERO
/// bytes on any Partition 1 payload!
fn format_gpt_on_p2(
    pool_name: &str,
    pools_dir: &Path,
    data_specs: &[DataLoopSpec],
    parity_specs: &[ParityLoopSpec],
    region_size: u64,
) -> Result<(Guid, Vec<Guid>, MetaGeometry)> {
    ensure!(!data_specs.is_empty() && !parity_specs.is_empty());
    let array_guid = generate_guid()?;
    let mut members = Vec::with_capacity(data_specs.len() + parity_specs.len());
    let mut p2_pairs: Vec<(FileDev, MetaGeometry)> =
        Vec::with_capacity(data_specs.len() + parity_specs.len());

    for d in data_specs {
        let d_guid = generate_guid()?;
        let d2_geom =
            data_meta_geometry(d.p2_len).map_err(|e| anyhow::anyhow!("data_meta_geometry: {e}"))?;
        let d2_fdev = FileDev::open(&d.p2_dev_path, true)
            .with_context(|| format!("open data P2 {}", d.p2_dev_path.display()))?;
        block_on(write_member_anchor(
            &d2_fdev,
            &d2_geom,
            array_guid,
            d_guid,
            MemberRole::Data,
        ))
        .map_err(|e| anyhow::anyhow!("write_member_anchor (data): {e}"))?;
        p2_pairs.push((d2_fdev, d2_geom));
        members.push(MemberMeta {
            guid: d_guid,
            name: d.name.clone(),
            role: MemberRole::Data,
            state: MemberState::Ok,
            usable_bytes: d.p1_len,
            io_offset: 0,
            slot: None,
            parity_epoch: 0,
            tail_geom: Some(d2_geom),
            identity: Some(DataDiskIdentity {
                part_uuid: Some(d.part_uuid.clone()),
                disk_guid: Some(d.disk_guid.clone()),
            }),
        });
    }

    let mut parity_guids = Vec::with_capacity(parity_specs.len());
    let mut first_geom = None;

    let max_data_len = data_specs.iter().map(|d| d.p1_len).max().unwrap_or(0);
    let parity_cover = align_up(max_data_len, 4096);

    for p in parity_specs {
        let p_guid = generate_guid()?;
        let p2_geom = parity_meta_geometry(p.p2_len, p.p1_len, region_size)
            .map_err(|e| anyhow::anyhow!("parity_meta_geometry: {e}"))?;
        if first_geom.is_none() {
            first_geom = Some(p2_geom);
        }
        let p2_fdev = FileDev::open(&p.p2_dev_path, true)
            .with_context(|| format!("open parity P2 {}", p.p2_dev_path.display()))?;
        let intent_win = p2_geom
            .intent_window(p2_fdev.clone())
            .map_err(|e| anyhow::anyhow!("intent window: {e}"))?;
        let iparams = intent_params_with_epoch(array_guid.uuid16(), region_size, parity_cover, 0);
        block_on(format_parity_intent(intent_win, &iparams))
            .map_err(|e| anyhow::anyhow!("format_parity_intent: {e}"))?;
        block_on(write_member_anchor(
            &p2_fdev,
            &p2_geom,
            array_guid,
            p_guid,
            MemberRole::Parity,
        ))
        .map_err(|e| anyhow::anyhow!("write_member_anchor (parity): {e}"))?;

        parity_guids.push(p_guid);
        p2_pairs.push((p2_fdev, p2_geom));
        members.push(MemberMeta {
            guid: p_guid,
            name: p.name.clone(),
            role: MemberRole::Parity,
            state: MemberState::Ok,
            usable_bytes: p.p1_len,
            io_offset: 0,
            slot: None,
            parity_epoch: 0,
            tail_geom: Some(p2_geom),
            identity: Some(DataDiskIdentity {
                part_uuid: Some(p.p1_uuid.clone()),
                disk_guid: Some(p.disk_guid.clone()),
            }),
        });
    }

    let meta = ArrayMeta {
        format_version: ARRAY_META_FORMAT_VERSION,
        metadata_mode: MetadataMode::Gpt,
        parity_scheme: ParityScheme::Native,
        array_guid,
        array_name: pool_name.to_string(),
        granule_size: DEFAULT_GRANULE_SIZE,
        region_size,
        members,
        replacements: Vec::new(),
        lineage: Vec::new(),
    };
    meta.validate()
        .map_err(|e| anyhow::anyhow!("ArrayMeta::validate: {e}"))?;

    let store = PosixHostConfigStore::in_base_dir(pools_dir, array_guid);
    block_on(ConfigMirror::format(p2_pairs, vec![store], meta))
        .map_err(|e| anyhow::anyhow!("ConfigMirror::format: {e}"))?;

    Ok((array_guid, parity_guids, first_geom.unwrap()))
}

// ============================================================================
// Non-root smoke tests (run during ordinary `cargo test --workspace`)
// ============================================================================

/// Non-root verification of symmetric `plan_member_gpt`,
/// `plan_append_meta_partition`, full `format_pool_with_options(MetadataMode::Gpt)`
/// Partition 2 Anchor+Config on every data & parity disk, surviving data-disk
/// `ArrayMeta` discovery when `p0` is omitted and host `pools_dir` is deleted,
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
        MEMBER_META_TAIL_BYTES,
    )
    .unwrap();
    let p_a_specs = plan_member_gpt(
        RAW_DISK_BYTES,
        lbs,
        MemberRole::Parity,
        "ferraid-parity-sym",
        "sym",
        MEMBER_META_TAIL_BYTES,
    )
    .unwrap();
    let d_a_tbl = write_and_verify_gpt_file(&d_a, RAW_DISK_BYTES, lbs, &d_a_specs).unwrap();
    let p_a_tbl = write_and_verify_gpt_file(&p_a, RAW_DISK_BYTES, lbs, &p_a_specs).unwrap();

    let d_a_p1 = d_a_tbl.partition(1).unwrap();
    let d_a_p2 = d_a_tbl.find_by_type(&FERRAID_META_TYPE_GUID_BYTES)[0];
    let p_a_p1 = p_a_tbl.find_by_type(&FERRAID_PARITY_TYPE_GUID_BYTES)[0];
    let p_a_p2 = p_a_tbl.find_by_type(&FERRAID_META_TYPE_GUID_BYTES)[0];
    assert_eq!(d_a_p1.len_bytes(lbs), p_a_p1.len_bytes(lbs));
    assert_eq!(d_a_p2.len_bytes(lbs), MEMBER_META_TAIL_BYTES);
    assert_eq!(p_a_p2.len_bytes(lbs), MEMBER_META_TAIL_BYTES);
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

    // 2. End-to-end `format_pool_with_options(MetadataMode::Gpt)` writes Partition 2
    //    Anchor + Config on EVERY data and parity disk; deleting host `pools_dir` AND
    //    omitting `p0` still discovers `ArrayMeta` from surviving data disk(s).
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
            metadata_mode: MetadataMode::Gpt,
            data_init: DataInitMode::Fresh,
            host_config_dir: Some(pools_dir.clone()),
            ..Default::default()
        },
    )
    .expect("format symmetric Gpt pool");

    for (path, expected_role) in [
        (&sym_d0, MemberRole::Data),
        (&sym_d1, MemberRole::Data),
        (&sym_p0, MemberRole::Parity),
    ] {
        let f = File::open(path).unwrap();
        let gpt = read_gpt_at(&f, RAW_DISK_BYTES, lbs, 1).unwrap().unwrap();
        let p2 = gpt.find_by_type(&FERRAID_META_TYPE_GUID_BYTES)[0];
        let fdev = FileDev::open(path, false).unwrap();
        let p2_win = WindowedDev::new(fdev, p2.start_bytes(lbs), p2.len_bytes(lbs)).unwrap();
        let anchor = block_on(probe_anchor(&p2_win))
            .unwrap()
            .expect("Partition 2 anchor missing");
        assert_eq!(anchor.array_guid, report.array_guid);
        assert_eq!(anchor.role, expected_role);
        let geom = geometry_from_anchor(p2.len_bytes(lbs), &anchor).unwrap();
        let doc = block_on(read_best(&p2_win, &geom, Some(&report.array_guid)))
            .unwrap()
            .expect("Partition 2 config missing");
        assert_eq!(doc.meta.array_name, "sym-nonroot");
        assert_eq!(doc.meta.metadata_mode, MetadataMode::Gpt);
        assert_eq!(doc.meta.members.len(), 3);
    }

    // Delete host pools_dir AND omit p0 completely: surviving data disk P2 still yields ArrayMeta!
    fs::remove_dir_all(&pools_dir).unwrap();
    let surviving_dir = dir.path().join("surviving_only_data");
    fs::create_dir_all(&surviving_dir).unwrap();
    symlink(&sym_d0, surviving_dir.join("d0.img")).unwrap();
    let groups = scan_groups(&surviving_dir).expect("scan surviving data disk");
    let grp = groups
        .get(&report.array_guid)
        .expect("pool discovered from surviving d0 Partition 2 alone");
    let found_meta = grp.meta.as_ref().expect("ArrayMeta recovered from d0 P2");
    assert_eq!(found_meta.array_name, "sym-nonroot");
    assert_eq!(found_meta.members.len(), 3);

    let discovered = discover_all_pools(&run_dir, Some(&pools_dir), Some(&surviving_dir), false)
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
    let d_b_init_specs =
        plan_existing_single_part_gpt(RAW_DISK_BYTES, lbs, "existing-data", MEMBER_META_TAIL_BYTES)
            .unwrap();
    let d_b_before = write_and_verify_gpt_file(&d_b, RAW_DISK_BYTES, lbs, &d_b_init_specs).unwrap();
    let d_b_p1 = d_b_before.partition(1).unwrap();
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
            metadata_mode: MetadataMode::Gpt,
            data_init: DataInitMode::Adopt,
            host_config_dir: Some(pools_dir_b),
            ..Default::default()
        },
    )
    .expect("format Gpt --keep-existing-data");

    let d_b_after = read_gpt_at(&File::open(&d_b).unwrap(), RAW_DISK_BYTES, lbs, 1)
        .unwrap()
        .unwrap();
    assert_eq!(d_b_after.disk_guid, d_b_before.disk_guid);
    assert_eq!(d_b_after.partition(1), d_b_before.partition(1));
    assert_eq!(
        d_b_after.find_by_type(&FERRAID_META_TYPE_GUID_BYTES)[0].len_bytes(lbs),
        MEMBER_META_TAIL_BYTES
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

/// Non-root smoke test for `--mode external`: verifies zero bytes written to
/// member disks, peer `--config-backup` directory 2PC writes, corrupt primary
/// detection, and automatic 2PC recovery from the peer backup directory.
#[test]
fn doc1_external_secondary_mirror_recovery_nonroot() {
    let dir = tempfile::tempdir().expect("tempdir");
    let pools_dir = dir.path().join("pools");
    let backup_mirror = dir.path().join("backup_mirror");
    fs::create_dir_all(&backup_mirror).unwrap();

    let d0 = dir.path().join("d0.img");
    let p0 = dir.path().join("p0.img");
    let len = 2 << 20;
    create_sized_file(&d0, len).unwrap();
    create_sized_file(&p0, len).unwrap();
    ferraid_datapath::disk::gpt::write_test_mbr_p1(&d0, 0xE100_0001).unwrap();
    ferraid_datapath::disk::gpt::write_test_mbr_p1(&p0, 0xE100_0002).unwrap();
    {
        let f = OpenOptions::new().write(true).open(&d0).unwrap();
        f.write_all_at(&marker(0xE1), (1 << 20) + (64 << 10))
            .unwrap();
        f.sync_data().unwrap();
    }
    let sha_d0_before = sha256_path(&d0).unwrap();
    let sha_p0_before = sha256_path(&p0).unwrap();

    let report = format_pool_with_options(
        "external-mirror-smoke",
        std::slice::from_ref(&d0),
        std::slice::from_ref(&p0),
        4096,
        64 << 10,
        &CreateOptions {
            metadata_mode: MetadataMode::External,
            data_init: DataInitMode::Fresh,
            host_config_dir: Some(pools_dir.clone()),
            config_mirrors: vec![backup_mirror.clone()],
            ..Default::default()
        },
    )
    .expect("format External pool with --config-backup");
    let array_guid = report.array_guid;
    assert_eq!(report.config_redundancy_warning, None);

    // Member disks MUST be byte-for-byte untouched by `--mode external`.
    assert_eq!(
        sha256_path(&d0).unwrap(),
        sha_d0_before,
        "External format must not modify data disk bytes"
    );
    assert_eq!(
        sha256_path(&p0).unwrap(),
        sha_p0_before,
        "External format must not modify parity disk bytes"
    );

    let stores = host_stores_for_pool(
        Some(&pools_dir),
        array_guid,
        std::slice::from_ref(&backup_mirror),
    )
    .unwrap();
    assert_eq!(stores.len(), 2);

    let primary_cfg = stores[0].config_path();
    let backup_cfg = stores[1].config_path();
    assert_eq!(
        backup_cfg,
        backup_mirror
            .join(array_guid.to_hex())
            .join(CONFIG_FILENAME)
    );
    let primary_env = read_verified_config_file(&primary_cfg).expect("primary config valid");
    let backup_env = read_verified_config_file(&backup_cfg).expect("peer backup valid");
    assert_eq!(backup_env, primary_env);

    // Corrupt primary config.json -> verification MUST reject it, while assemble
    // across uniform peer host replicas recovers cleanly and repairs primary.
    fs::write(&primary_cfg, b"{corrupt primary config json\n").unwrap();
    assert!(read_verified_config_file(&primary_cfg).is_none());

    let (mirror, assemble_report) = block_on(ConfigMirror::assemble(
        Vec::<(FileDev, MetaGeometry)>::new(),
        stores,
        Some(&array_guid),
    ))
    .unwrap();
    assert_eq!(mirror.current(), primary_env.meta);
    assert_eq!(mirror.seqno(), 1);
    assert_eq!(assemble_report.hosts_repropagated, vec![0]);
    let repaired = read_verified_config_file(&primary_cfg).expect("repaired primary config");
    assert_eq!(repaired.seqno, primary_env.seqno);
    assert_eq!(repaired.blob_hash, primary_env.blob_hash);
    assert_eq!(repaired.meta, primary_env.meta);
    assert!(repaired.epoch > primary_env.epoch);

    // Deleting primary config.json completely also discovers and heals from backup_mirror.
    fs::remove_file(&primary_cfg).unwrap();
    let stores2 = host_stores_for_pool(Some(&pools_dir), array_guid, &[backup_mirror]).unwrap();
    let (mirror2, assemble_report2) = block_on(ConfigMirror::assemble(
        Vec::<(FileDev, MetaGeometry)>::new(),
        stores2,
        Some(&array_guid),
    ))
    .unwrap();
    assert_eq!(mirror2.current(), primary_env.meta);
    assert_eq!(assemble_report2.hosts_repropagated, vec![0]);
    assert!(read_verified_config_file(&primary_cfg).is_some());
}

// ============================================================================
// 1. Symmetric `--mode gpt` Partition Verification & Surviving-Data Discovery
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

    // ---- Part 1: Real symmetric `--mode gpt` pool on loopback disks ----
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
            metadata_mode: MetadataMode::Gpt,
            data_init: DataInitMode::Fresh,
            host_config_dir: Some(pools_dir.clone()),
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

    // Confirm Partition 1 lengths match symmetrically and carry zero ferraid anchors;
    // Partition 2 on EVERY data & parity disk carries valid Anchor v2 + ArrayMeta!
    let d0_p1_fdev = FileDev::open(&d0_p1_dev, false).unwrap();
    let d1_p1_fdev = FileDev::open(&d1_p1_dev, false).unwrap();
    let p0_p1_fdev = FileDev::open(&p0_p1_dev, false).unwrap();
    assert!(block_on(probe_anchor(&d0_p1_fdev)).unwrap().is_none());
    assert!(block_on(probe_anchor(&d1_p1_fdev)).unwrap().is_none());
    assert_eq!(d0_p1_fdev.len_bytes(), d1_p1_fdev.len_bytes());
    assert_eq!(p0_p1_fdev.len_bytes(), d0_p1_fdev.len_bytes());

    for (p2_dev, expected_role) in [
        (&d0_p2_dev, MemberRole::Data),
        (&d1_p2_dev, MemberRole::Data),
        (&p0_p2_dev, MemberRole::Parity),
    ] {
        let p2_fdev = FileDev::open(p2_dev, false).unwrap();
        assert_eq!(p2_fdev.len_bytes(), MEMBER_META_TAIL_BYTES);
        let anchor = block_on(probe_anchor(&p2_fdev))
            .unwrap()
            .expect("Partition 2 anchor missing");
        assert_eq!(anchor.array_guid, report.array_guid);
        assert_eq!(anchor.role, expected_role);
        let geom = geometry_from_anchor(p2_fdev.len_bytes(), &anchor).unwrap();
        let doc = block_on(read_best(&p2_fdev, &geom, Some(&report.array_guid)))
            .unwrap()
            .expect("Partition 2 ConfigMirror doc missing");
        assert_eq!(doc.meta.array_name, "sympool");
        assert_eq!(doc.meta.metadata_mode, MetadataMode::Gpt);
        assert_eq!(doc.meta.members.len(), 3);
    }

    // ---- Delete host `pools_dir` AND omit `p0` (P=1): surviving data disks MUST still
    //      yield the complete `ArrayMeta` from their Partition 2! ----
    fs::remove_dir_all(&pools_dir).expect("delete host pools_dir");
    assert_eq!(
        classify_pool_locality(report.array_guid, &pools_dir),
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

    let discovered = discover_all_pools(&run_dir, Some(&pools_dir), Some(&surviving_scan), false)
        .expect("discover_all_pools with p0 omitted and host pools_dir deleted");
    let kp = discovered
        .iter()
        .find(|p| p.pool_guid == report.array_guid)
        .expect("sympool discovered from surviving data disks without p0 or host config");
    assert_eq!(kp.pool_name, "sympool");
    assert_eq!(kp.locality, PoolLocality::Foreign);
    let disc_meta = kp.meta.as_ref().expect("discovered ArrayMeta");
    assert_eq!(disc_meta.metadata_mode, MetadataMode::Gpt);
    assert_eq!(disc_meta.members.len(), 3);

    // Even a SINGLE surviving data disk whole-device symlink (no p0, no d1, no host store)
    // still recovers the full ArrayMeta!
    let single_d0_scan = dir.path().join("single_d0_scan");
    fs::create_dir_all(&single_d0_scan).unwrap();
    symlink(loop_d0.path(), single_d0_scan.join("disk-d0")).unwrap();
    let single_groups = scan_groups(&single_d0_scan).expect("scan_groups on single d0");
    let single_grp = single_groups
        .get(&report.array_guid)
        .expect("sympool discovered from single surviving d0");
    let single_meta = single_grp.meta.as_ref().expect("ArrayMeta from single d0");
    assert_eq!(single_meta.array_name, "sympool");
    assert_eq!(single_meta.members.len(), 3);

    drop((loop_d0, loop_d1, loop_p0));

    // ---- Part 2: Keep-existing-data Partition 2 append without touching Partition 1 ----
    let db_img = dir.path().join("append_data.img");
    create_sized_file(&db_img, RAW_DISK_BYTES).unwrap();

    let db_specs =
        plan_existing_single_part_gpt(RAW_DISK_BYTES, lbs, "adopted-p1", MEMBER_META_TAIL_BYTES)
            .unwrap();
    let db_tbl_before = write_and_verify_gpt_file(&db_img, RAW_DISK_BYTES, lbs, &db_specs).unwrap();
    let db_p1 = db_tbl_before.partition(1).unwrap();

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

    let appended =
        plan_append_meta_partition(&db_tbl_before, MEMBER_META_TAIL_BYTES, "sym").unwrap();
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
        &appended,
    )
    .unwrap();
    assert_eq!(db_tbl_after.disk_guid, db_tbl_before.disk_guid);
    assert_eq!(db_tbl_after.partition(1), db_tbl_before.partition(1));

    let loop_db = LoopDev::attach_partscan(&db_img).expect("losetup appended data");
    let _db_p1_dev = loop_db.wait_part(1).expect("loop appended p1");
    let db_p2_dev = loop_db.wait_part(2).expect("loop appended p2");
    sfdisk_verify(loop_db.path()).expect("sfdisk --verify appended GPT");
    assert_eq!(
        FileDev::open(&db_p2_dev, false).unwrap().len_bytes(),
        MEMBER_META_TAIL_BYTES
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
// 2. Keep-Existing-Data XFS Adoption Conformance (`--mode gpt --keep-existing-data`)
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
    let d_init_specs =
        plan_existing_single_part_gpt(XFS_DISK_BYTES, lbs, "existing-xfs", MEMBER_META_TAIL_BYTES)
            .unwrap();
    let d_tbl_before =
        write_and_verify_gpt_file(&data_img, XFS_DISK_BYTES, lbs, &d_init_specs).unwrap();
    let d_p1_len = d_tbl_before.partition(1).unwrap().len_bytes(lbs);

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

    // 2. Format via real `format_pool_with_options(MetadataMode::Gpt, DataInitMode::Adopt)`
    //    (the backing path of `ferraid pool create --mode gpt --keep-existing-data`) paired
    //    with an equal-sized 400 MiB blank parity disk.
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
            metadata_mode: MetadataMode::Gpt,
            data_init: DataInitMode::Adopt,
            host_config_dir: Some(pools_dir.clone()),
            ..Default::default()
        },
    )
    .expect("format Gpt pool with --keep-existing-data");

    let d_p2_dev = loop_d.wait_part(2).expect("adopted data p2");
    let p_p1_dev = loop_p.wait_part(1).expect("parity p1");
    let p_p2_dev = loop_p.wait_part(2).expect("parity p2");

    // Verify DiskGUID + Partition 1 bounds preserved, GPT passes sfdisk, and P1 bytes
    // are bit-for-bit identical immediately after Partition 2 append!
    let d_tbl_after = read_gpt_at(&File::open(loop_d.path()).unwrap(), XFS_DISK_BYTES, lbs, 1)
        .unwrap()
        .unwrap();
    assert_eq!(d_tbl_after.disk_guid, d_tbl_before.disk_guid);
    assert_eq!(d_tbl_after.partition(1), d_tbl_before.partition(1));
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
        "Partition 1 bytes MUST be bit-for-bit identical after --mode gpt --keep-existing-data"
    );
    assert!(
        block_on(probe_anchor(&FileDev::open(&d_p2_dev, false).unwrap()))
            .unwrap()
            .is_some_and(|a| a.array_guid == report.array_guid && a.role == MemberRole::Data),
        "adopted data disk must carry Partition 2 Data anchor"
    );
    assert!(
        block_on(probe_anchor(&FileDev::open(&p_p2_dev, false).unwrap()))
            .unwrap()
            .is_some_and(|a| a.array_guid == report.array_guid && a.role == MemberRole::Parity),
        "parity disk must carry Partition 2 Parity anchor"
    );

    // Direct ejected read-only mount BEFORE even starting ublk works cleanly!
    {
        let mp = tempfile::tempdir().unwrap();
        let mnt = RoMountGuard::mount_ro_norecovery(&d_p1_dev, mp.path())
            .expect("direct RO ejected mount after --keep-existing-data");
        assert_eq!(
            workload::verify_workload(mnt.path(), &wl_initial).unwrap(),
            wl_initial.num_files
        );
        mnt.unmount().expect("unmount direct RO ejected");
    }

    let devices = vec![
        d_p1_dev.clone(),
        d_p2_dev.clone(),
        p_p1_dev.clone(),
        p_p2_dev.clone(),
    ];

    // 3. Phase A: Read-only ublk boot -> verify initial XFS -> raw P1 SHA-256 unchanged!
    {
        let handle = start_array_with_options(
            &devices,
            StartOptions {
                host_config_dir: Some(pools_dir.clone()),
                read_only: true,
                ..Default::default()
            },
        )
        .expect("start adopted pool read-only");
        assert!(handle.read_only);
        let vdev0 = handle.vdevs()[0].bdev_path.clone();
        let mp = tempfile::tempdir().unwrap();
        let mnt = RoMountGuard::mount_ro_norecovery(&vdev0, mp.path()).expect("mount RO ublk");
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
        block_on(probe_anchor(&FileDev::open(&d_p1_dev, false).unwrap()))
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
        let handle = start_array_with_options(
            &devices,
            StartOptions {
                host_config_dir: Some(pools_dir.clone()),
                ..Default::default()
            },
        )
        .expect("start adopted pool R/W");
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

        // Fail & rebuild parity disk p0, then fail d0 to prove parity holds full XFS truth!
        handle.fail("p0").expect("fail p0");
        handle.reattach("p0").expect("reattach p0");
        let rep = handle.wait_rebuild().expect("rebuild p0");
        assert_eq!(rep.error, None);

        handle.fail("d0").expect("fail d0 for degraded XFS read");
        flush_bufs(&vdev0).expect("flushbufs vdev0");
        {
            let mp = tempfile::tempdir().unwrap();
            let mnt = RoMountGuard::mount_ro_norecovery(&vdev0, mp.path())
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
        block_on(probe_anchor(&FileDev::open(&d_p1_dev, false).unwrap()))
            .unwrap()
            .is_none()
    );
    xfs_repair_check(&d_p1_dev).expect("xfs_repair -n after R/W adopt");
    {
        let mp = tempfile::tempdir().unwrap();
        let mnt = RoMountGuard::mount_ro_norecovery(&d_p1_dev, mp.path())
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
            preflight_check_target(&loop_m_p1, TargetRole::DataAdd, force_opts).is_err(),
            "mounted partition MUST be refused even with --force"
        );
        assert!(
            preflight_check_target(&loop_m_p1, TargetRole::Parity, force_opts).is_err(),
            "mounted partition as parity MUST be refused even with --force"
        );
        assert!(
            preflight_check_target(loop_m.path(), TargetRole::Parity, force_opts).is_err(),
            "parent whole disk of mounted partition MUST be refused even with --force"
        );

        mnt.unmount().expect("unmount XFS");
    }

    // (c) Device-mapper linear holder unconditionally refused EVEN WITH force=true!
    {
        let dm = DmLinearGuard::create("ferraid-pf", loop_h.path()).expect("dmsetup create");
        let force_opts = PreflightOpts {
            force: true,
            ..Default::default()
        };
        assert!(
            preflight_check_target(loop_h.path(), TargetRole::Parity, force_opts).is_err(),
            "dm-held disk MUST be refused as parity even with --force"
        );
        assert!(
            preflight_check_target(loop_h.path(), TargetRole::DataReplace, force_opts).is_err(),
            "dm-held disk MUST be refused as replace target even with --force"
        );
        drop(dm);
    }

    // Once dm holder is removed, blank disk passes cleanly.
    let blank_rep =
        preflight_check_target(loop_h.path(), TargetRole::Parity, PreflightOpts::default())
            .expect("blank unheld disk must pass preflight");
    assert_eq!(blank_rep.action, PlannedAction::FormatTarget);
    assert!(blank_rep.signatures.is_empty());

    // (d) Unmounted XFS partition: refused without adopt/force, permitted with adopt=true!
    assert!(
        preflight_check_target(&loop_m_p1, TargetRole::DataAdd, PreflightOpts::default()).is_err(),
        "unmounted XFS must be refused with adopt=false, force=false"
    );
    assert!(
        preflight_check_target(&loop_m_p1, TargetRole::Parity, PreflightOpts::default()).is_err(),
        "unmounted XFS must be refused as parity without force"
    );
    let adopt_rep = preflight_check_target(
        &loop_m_p1,
        TargetRole::DataAdd,
        PreflightOpts {
            adopt: true,
            ..Default::default()
        },
    )
    .expect("unmounted XFS must be permitted with adopt=true");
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
    let force_rep = preflight_check_target(
        &loop_m_p1,
        TargetRole::DataAdd,
        PreflightOpts {
            force: true,
            ..Default::default()
        },
    )
    .expect("unmounted XFS with force=true must permit wipe");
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
            MEMBER_META_TAIL_BYTES,
        )
        .unwrap(),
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
            MEMBER_META_TAIL_BYTES,
        )
        .unwrap(),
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
            MEMBER_META_TAIL_BYTES,
        )
        .unwrap(),
    )
    .unwrap();

    let loop_d0 = LoopDev::attach_partscan(&d0_img).unwrap();
    let loop_d1 = LoopDev::attach_partscan(&d1_img).unwrap();
    let loop_p0 = LoopDev::attach_partscan(&p0_img).unwrap();
    let d0_p1 = loop_d0.wait_part(1).unwrap();
    let d0_p2 = loop_d0.wait_part(2).unwrap();
    let d1_p1 = loop_d1.wait_part(1).unwrap();
    let d1_p2 = loop_d1.wait_part(2).unwrap();
    let p0_p1 = loop_p0.wait_part(1).unwrap();
    let p0_p2 = loop_p0.wait_part(2).unwrap();

    let p0_p1_part = p0_tbl.find_by_type(&FERRAID_PARITY_TYPE_GUID_BYTES)[0];
    let p0_p2_part = p0_tbl.find_by_type(&FERRAID_META_TYPE_GUID_BYTES)[0];
    let p1_len = p0_p1_part.len_bytes(lbs);
    let p2_len = p0_p2_part.len_bytes(lbs);

    let (array_guid, _p_guids, p2_geom) = format_gpt_on_p2(
        "foreignpool",
        &pools_dir,
        &[
            DataLoopSpec {
                name: "d0".into(),
                p1_len,
                p2_len,
                part_uuid: d0_tbl.partition(1).unwrap().part_uuid_str(),
                disk_guid: d0_tbl.disk_guid_str(),
                p2_dev_path: d0_p2.clone(),
            },
            DataLoopSpec {
                name: "d1".into(),
                p1_len,
                p2_len,
                part_uuid: d1_tbl.partition(1).unwrap().part_uuid_str(),
                disk_guid: d1_tbl.disk_guid_str(),
                p2_dev_path: d1_p2.clone(),
            },
        ],
        &[ParityLoopSpec {
            name: "p0".into(),
            p1_len,
            p2_len,
            p1_uuid: p0_p1_part.part_uuid_str(),
            disk_guid: p0_tbl.disk_guid_str(),
            p2_dev_path: p0_p2.clone(),
        }],
        RIG_REGION_SIZE,
    )
    .unwrap();

    let devices = vec![
        d0_p1.clone(),
        d0_p2.clone(),
        d1_p1.clone(),
        d1_p2.clone(),
        p0_p1.clone(),
        p0_p2.clone(),
    ];
    let m0 = marker(0x41);
    let m1 = marker(0x42);

    // 1. Initial boot, write markers, clean stop (parity clean at epoch 0).
    {
        let handle = start_array_with_options(
            &devices,
            StartOptions {
                host_config_dir: Some(pools_dir.clone()),
                ..Default::default()
            },
        )
        .expect("initial local boot");
        write_marker(&handle.vdevs()[0].bdev_path, MARK_OFF, &m0).unwrap();
        write_marker(&handle.vdevs()[1].bdev_path, MARK_OFF, &m1).unwrap();
        handle.stop().expect("clean stop");
    }

    // 2. Wipe host config dir -> pool is now Foreign!
    let pool_host_dir = pools_dir.join(array_guid.to_hex());
    fs::remove_dir_all(&pool_host_dir).expect("delete host pool config dir");
    assert_eq!(
        classify_pool_locality(array_guid, &pools_dir),
        PoolLocality::Foreign
    );

    // Default start MUST refuse Foreign pool without creating local config.json.
    let err = match start_array_with_options(
        &devices,
        StartOptions {
            host_config_dir: Some(pools_dir.clone()),
            allow_foreign: false,
            ..Default::default()
        },
    ) {
        Ok(_) => panic!("foreign pool MUST be refused when allow_foreign=false"),
        Err(e) => e,
    };
    assert!(
        format!("{err:#}").contains("FOREIGN"),
        "expected FOREIGN refusal, got {err:#}"
    );
    assert!(
        !pool_host_dir.join(CONFIG_FILENAME).exists(),
        "refused foreign boot must not materialize local config.json"
    );

    // 3. Explicit foreign import: materialize host store + bump_all_parity_epochs + commit!
    {
        let d2_geom = data_meta_geometry(p2_len).unwrap();
        let d0_p2_fdev = FileDev::open(&d0_p2, true).unwrap();
        let d1_p2_fdev = FileDev::open(&d1_p2, true).unwrap();
        let p0_p2_fdev = FileDev::open(&p0_p2, true).unwrap();
        let store = PosixHostConfigStore::in_base_dir(&pools_dir, array_guid);
        let (mirror, _rep) = block_on(ConfigMirror::assemble(
            vec![
                (d0_p2_fdev, d2_geom),
                (d1_p2_fdev, d2_geom),
                (p0_p2_fdev, p2_geom),
            ],
            vec![store],
            Some(&array_guid),
        ))
        .expect("assemble foreign Partition 2s into host store");
        let seq = block_on(mirror.update(|m| {
            let bumped = m.bump_all_parity_epochs().expect("bump_all_parity_epochs");
            assert_eq!(bumped, 1);
        }))
        .expect("commit bumped parity_epoch for foreign import");
        assert_eq!(seq, 2);
    }

    assert_eq!(
        classify_pool_locality(array_guid, &pools_dir),
        PoolLocality::Local
    );
    let imported_cfg = read_verified_config_file(&pool_host_dir.join(CONFIG_FILENAME))
        .expect("imported host config.json valid");
    assert_eq!(imported_cfg.seqno, 2);
    assert_eq!(
        imported_cfg
            .meta
            .members
            .iter()
            .find(|m| m.name == "p0")
            .unwrap()
            .parity_epoch,
        1
    );

    // Layer 2 check: prior clean epoch-0 IntentLog is now rejected when expecting epoch 1.
    {
        let p2_fdev = FileDev::open(&p0_p2, false).unwrap();
        let win = p2_geom.intent_window(p2_fdev).unwrap();
        let exp1 = intent_params_with_epoch(array_guid.uuid16(), RIG_REGION_SIZE, p1_len, 1);
        assert!(
            block_on(open_parity_intent(win, array_guid.uuid16(), Some(&exp1)))
                .unwrap()
                .is_none(),
            "prior epoch-0 clean log must be rejected after foreign import epoch bump"
        );
    }

    // 4. Local boot succeeds with allow_foreign=false, triggers forced resync, and preserves data!
    {
        let handle = start_array_with_options(
            &devices,
            StartOptions {
                host_config_dir: Some(pools_dir.clone()),
                allow_foreign: false,
                ..Default::default()
            },
        )
        .expect("local boot after foreign import");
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
        let handle = start_array_with_options(
            &devices,
            StartOptions {
                host_config_dir: Some(pools_dir),
                allow_foreign: false,
                ..Default::default()
            },
        )
        .expect("clean local reboot");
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
            MEMBER_META_TAIL_BYTES,
        )
        .unwrap(),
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
            MEMBER_META_TAIL_BYTES,
        )
        .unwrap(),
    )
    .unwrap();

    let loop_d0 = LoopDev::attach_partscan(&d0_img).unwrap();
    let loop_p0 = LoopDev::attach_partscan(&p0_img).unwrap();
    let d0_p1 = loop_d0.wait_part(1).unwrap();
    let d0_p2 = loop_d0.wait_part(2).unwrap();
    let p0_p1 = loop_p0.wait_part(1).unwrap();
    let p0_p2 = loop_p0.wait_part(2).unwrap();

    let p0_p1_part = p0_tbl.find_by_type(&FERRAID_PARITY_TYPE_GUID_BYTES)[0];
    let p0_p2_part = p0_tbl.find_by_type(&FERRAID_META_TYPE_GUID_BYTES)[0];
    let p1_len = p0_p1_part.len_bytes(lbs);
    let p2_len = p0_p2_part.len_bytes(lbs);

    let (array_guid, _p_guids, p2_geom) = format_gpt_on_p2(
        "fencepool",
        &pools_dir,
        &[DataLoopSpec {
            name: "d0".into(),
            p1_len,
            p2_len,
            part_uuid: d0_tbl.partition(1).unwrap().part_uuid_str(),
            disk_guid: d0_tbl.disk_guid_str(),
            p2_dev_path: d0_p2.clone(),
        }],
        &[ParityLoopSpec {
            name: "p0".into(),
            p1_len,
            p2_len,
            p1_uuid: p0_p1_part.part_uuid_str(),
            disk_guid: p0_tbl.disk_guid_str(),
            p2_dev_path: p0_p2.clone(),
        }],
        RIG_REGION_SIZE,
    )
    .unwrap();

    let all_devs = vec![d0_p1.clone(), d0_p2.clone(), p0_p1.clone(), p0_p2.clone()];
    let degraded_devs = vec![d0_p1.clone(), d0_p2.clone()];
    let cfg_path = pools_dir.join(array_guid.to_hex()).join(CONFIG_FILENAME);
    let wl_v1 = small_workload(0xFE01);
    let wl_post = WorkloadConfig {
        seed: 0xFE02,
        num_files: 12,
        min_file_size: 4096,
        max_file_size: 64 * 1024,
    };

    // 1. Initial boot: mkfs.xfs + populate wl_v1 + clean stop.
    {
        let handle = start_array_with_options(
            &all_devs,
            StartOptions {
                host_config_dir: Some(pools_dir.clone()),
                pool_hint: Some("fencepool".into()),
                ..Default::default()
            },
        )
        .expect("initial boot");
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
        let handle = start_array_with_options(
            &all_devs,
            StartOptions {
                host_config_dir: Some(pools_dir.clone()),
                pool_hint: Some("fencepool".into()),
                ..Default::default()
            },
        )
        .expect("healthy reboot after mkfs.xfs");
        assert!(handle.was_clean);
        assert_eq!(handle.recovered_regions, 0);
        handle.stop().expect("clean stop #2");
    }

    let base_cfg = read_verified_config_file(&cfg_path).expect("base config");
    let seqno_base = base_cfg.seqno;
    let base_p0 = base_cfg
        .meta
        .members
        .iter()
        .find(|m| m.name == "p0")
        .unwrap();
    assert_eq!(base_p0.state, MemberState::Ok);
    assert_eq!(base_p0.parity_epoch, 0);

    // ---- Part A: Degraded `--read-only` boot with sole parity p0 ABSENT ----
    {
        let handle = start_array_with_options(
            &degraded_devs,
            StartOptions {
                allow_degraded: true,
                read_only: true,
                host_config_dir: Some(pools_dir.clone()),
                pool_hint: Some("fencepool".into()),
                ..Default::default()
            },
        )
        .expect("degraded RO boot");
        assert!(handle.read_only);
        assert_eq!(handle.recovered_regions, 0);

        let st = handle.status().unwrap();
        assert!(st.read_only);
        assert_eq!(st.config_seqno, seqno_base);
        let p0_st = st.members.iter().find(|m| m.name == "p0").unwrap();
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
        let mnt = RoMountGuard::mount_ro_norecovery(&vdev0, mp.path()).expect("mount RO degraded");
        assert_eq!(
            workload::verify_workload(mnt.path(), &wl_v1).unwrap(),
            wl_v1.num_files
        );
        mnt.unmount().expect("unmount RO degraded");
        handle.stop().expect("stop RO degraded");
    }

    // Host config untouched: still seqno_base, p0 Ok at parity_epoch == 0.
    let ro_after_cfg = read_verified_config_file(&cfg_path).expect("config after RO");
    assert_eq!(ro_after_cfg.seqno, seqno_base);
    let ro_p0 = ro_after_cfg
        .meta
        .members
        .iter()
        .find(|m| m.name == "p0")
        .unwrap();
    assert_eq!(ro_p0.state, MemberState::Ok);
    assert_eq!(ro_p0.parity_epoch, 0);

    // Replug p0 after RO degraded boot -> ZERO resync!
    {
        let handle = start_array_with_options(
            &all_devs,
            StartOptions {
                host_config_dir: Some(pools_dir.clone()),
                pool_hint: Some("fencepool".into()),
                ..Default::default()
            },
        )
        .expect("replug p0 after RO degraded");
        assert!(
            handle.was_clean && handle.recovered_regions == 0,
            "replug after --read-only degraded boot MUST require 0 resync"
        );
        handle.stop().expect("stop after RO replug");
    }

    // ---- Part B: Degraded R/W boot with p0 ABSENT -> fence -> XFS writes -> stale replug ----
    {
        let handle = start_array_with_options(
            &degraded_devs,
            StartOptions {
                allow_degraded: true,
                read_only: false,
                host_config_dir: Some(pools_dir.clone()),
                pool_hint: Some("fencepool".into()),
                ..Default::default()
            },
        )
        .expect("degraded R/W boot");

        // Pre-write fence MUST already be durable in host config.json!
        let fenced_cfg = read_verified_config_file(&cfg_path).expect("fenced host config");
        assert_eq!(fenced_cfg.seqno, seqno_base + 1);
        let fenced_p0 = fenced_cfg
            .meta
            .members
            .iter()
            .find(|m| m.name == "p0")
            .unwrap();
        assert_eq!(fenced_p0.state, MemberState::Failed);
        assert_eq!(fenced_p0.parity_epoch, 1);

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
        let p2_fdev = FileDev::open(&p0_p2, false).unwrap();
        let win = p2_geom.intent_window(p2_fdev).unwrap();
        let exp1 = intent_params_with_epoch(array_guid.uuid16(), RIG_REGION_SIZE, p1_len, 1);
        assert!(
            block_on(open_parity_intent(win, array_guid.uuid16(), Some(&exp1)))
                .unwrap()
                .is_none(),
            "stale epoch-0 intent log MUST be rejected when expecting epoch 1"
        );
    }

    // Replug stale p0: assembly adopts seqno_base + 1 and keeps p0 Failed!
    {
        let handle = start_array_with_options(
            &all_devs,
            StartOptions {
                host_config_dir: Some(pools_dir.clone()),
                pool_hint: Some("fencepool".into()),
                ..Default::default()
            },
        )
        .expect("boot with replugged stale p0");
        let st = handle.status().unwrap();
        assert_eq!(st.config_seqno, seqno_base + 1);
        let p0_st = st.members.iter().find(|m| m.name == "p0").unwrap();
        assert_eq!(p0_st.state, MemberState::Failed);
        assert_eq!(p0_st.health, DiskHealth::Failed);

        // Reattach p0 -> rebuilds full parity at parity_epoch == 1.
        handle.reattach("p0").expect("reattach p0");
        let rep = handle.wait_rebuild().expect("wait p0 rebuild");
        assert_eq!(rep.error, None);

        // Fail d0 and prove degraded XFS read reconstructs BOTH wl_v1 and wl_post!
        handle.fail("d0").expect("fail d0");
        let vdev0 = handle.vdevs()[0].bdev_path.clone();
        flush_bufs(&vdev0).expect("flushbufs vdev0");
        let mp = tempfile::tempdir().unwrap();
        let mnt = RoMountGuard::mount_ro_norecovery(&vdev0, mp.path())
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
// 6. External Mode Zero-Touch & Secondary `--config-backup` Recovery
// ============================================================================

#[test]
#[ignore]
fn doc1_external_secondary_mirror_recovery() {
    env_logger::try_init().ok();
    let dir = tempfile::Builder::new()
        .prefix("ferraid-doc1-external-")
        .tempdir_in(ferraid_test::scratch_base())
        .expect("scratch dir");
    let pools_dir = dir.path().join("pools");
    let backup_mirror = dir.path().join("backup_mirror");
    fs::create_dir_all(&backup_mirror).unwrap();
    let lbs = 512u64;

    // 3 pre-existing 64 MiB 1-partition GPT disks with ZERO free tail space
    // and sentinel payloads: `--mode external` MUST leave every disk untouched!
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
        let p1 = tbl.partition(1).unwrap();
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

    // Format via real `format_pool_with_options(MetadataMode::External)` + `--config-backup`.
    let report = format_pool_with_options(
        "external-vm-pool",
        &[d0_p1.clone(), d1_p1.clone()],
        std::slice::from_ref(&p0_p1),
        DEFAULT_GRANULE_SIZE,
        RIG_REGION_SIZE,
        &CreateOptions {
            metadata_mode: MetadataMode::External,
            data_init: DataInitMode::Adopt,
            host_config_dir: Some(pools_dir.clone()),
            config_mirrors: vec![backup_mirror.clone()],
            ..Default::default()
        },
    )
    .expect("format External pool with --config-backup");
    let array_guid = report.array_guid;
    assert_eq!(report.config_redundancy_warning, None);

    // Verify ALL 3 member disks are byte-for-byte untouched after `--mode external` format!
    assert_eq!(
        sha256_path(&d0_img).unwrap(),
        sha_d0_before,
        "External format must not write any bytes to d0"
    );
    assert_eq!(
        sha256_path(&d1_img).unwrap(),
        sha_d1_before,
        "External format must not write any bytes to d1"
    );
    assert_eq!(
        sha256_path(&p0_img).unwrap(),
        sha_p0_before,
        "External format must not write any bytes to p0"
    );

    let pool_dir = pools_dir.join(array_guid.to_hex());
    let primary_cfg = pool_dir.join(CONFIG_FILENAME);
    let backup_cfg = backup_mirror
        .join(array_guid.to_hex())
        .join(CONFIG_FILENAME);
    assert!(read_verified_config_file(&primary_cfg).is_some());
    assert!(read_verified_config_file(&backup_cfg).is_some());
    assert!(external_intent_path(&pool_dir, 0).is_file());

    let devices = vec![d0_p1.clone(), d1_p1.clone(), p0_p1.clone()];
    let base_opts = StartOptions {
        host_config_dir: Some(pools_dir.clone()),
        pool_hint: Some("external-vm-pool".into()),
        ..Default::default()
    };

    // 1a. Read-only boot verifies pre-existing sentinels and leaves ALL 3 disks untouched.
    {
        let handle = start_array_with_options(
            &devices,
            StartOptions {
                read_only: true,
                ..base_opts.clone()
            },
        )
        .expect("External RO boot");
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
        assert_eq!(st.metadata_mode, MetadataMode::External);
        assert!(st.warnings.is_empty());
        assert!(external_intent_path(&pool_dir, 0).is_file());

        write_marker(&handle.vdevs()[0].bdev_path, MARK_OFF, &m0).unwrap();
        write_marker(&handle.vdevs()[1].bdev_path, MARK_OFF, &m1).unwrap();
        handle.stop().expect("clean stop #1");
    }

    // Confirm zero ferraid anchors on ALL three disks (partition nodes AND whole disks).
    for dev in [
        &d0_p1,
        &d1_p1,
        &p0_p1,
        &loop_d0.path().to_path_buf(),
        &loop_d1.path().to_path_buf(),
        &loop_p0.path().to_path_buf(),
    ] {
        let fdev = FileDev::open(dev, false).unwrap();
        assert!(block_on(probe_anchor(&fdev)).unwrap().is_none());
    }

    // 2. Corrupt primary `config.json`, then boot directly with `--config-backup <backup_mirror>`:
    //    2PC boot recovery MUST recover automatically from the peer backup directory,
    //    roll primary `config.json` forward cleanly, and preserve 0 resync + markers + scrub!
    fs::write(&primary_cfg, b"{corrupt primary config json!\n").unwrap();
    assert!(read_verified_config_file(&primary_cfg).is_none());

    {
        let recovery_opts = StartOptions {
            extra_config_mirrors: vec![backup_mirror.clone()],
            ..base_opts.clone()
        };
        let handle = start_array_with_options(&devices, recovery_opts)
            .expect("boot recovery from peer --config-backup directory");
        assert!(
            handle.was_clean && handle.recovered_regions == 0,
            "boot after peer config backup recovery with intact intent_p0.img must be clean"
        );
        assert!(
            read_verified_config_file(&primary_cfg).is_some(),
            "roll_forward must automatically repair primary config.json"
        );
        assert_eq!(
            read_dev(&handle.vdevs()[0].bdev_path, MARK_OFF, MARK_LEN).unwrap(),
            m0
        );
        assert_eq!(
            read_dev(&handle.vdevs()[1].bdev_path, MARK_OFF, MARK_LEN).unwrap(),
            m1
        );
        let scrub = handle.scrub().expect("scrub after backup recovery");
        assert_eq!(scrub.scrub_report().unwrap().repaired_parity, 0);
        handle.stop().expect("clean stop #2");
    }

    // 3. Delete primary `config.json` completely and reboot with `--config-backup <backup_mirror>`:
    //    must also discover from peer backup directory and recreate primary `config.json`.
    fs::remove_file(&primary_cfg).expect("delete primary config.json");
    {
        let recovery_opts = StartOptions {
            extra_config_mirrors: vec![backup_mirror],
            ..base_opts.clone()
        };
        let handle = start_array_with_options(&devices, recovery_opts)
            .expect("boot recovery after deleting primary config.json");
        assert!(handle.was_clean && handle.recovered_regions == 0);
        assert!(read_verified_config_file(&primary_cfg).is_some());
        handle.stop().expect("clean stop #3");
    }

    // 4. Delete `intent_p0.img` -> next boot recreates all-dirty with 0 data loss!
    let intent_p0 = external_intent_path(&pool_dir, 0);
    fs::remove_file(&intent_p0).expect("delete intent_p0.img");
    {
        let handle =
            start_array_with_options(&devices, base_opts).expect("boot after deleted intent_p0");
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
        handle.stop().expect("clean stop #3");
    }
}
