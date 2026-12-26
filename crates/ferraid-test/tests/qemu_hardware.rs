//! Guest phases for QEMU hardware-failure conformance tests, invoked exclusively
//! by `nix/run-hardware-tests.py` inside the ephemeral NixOS VM:
//!
//! 1. [`qemu_powercut_boot1_setup_and_load`] — Boot 1: create pool on 3 QEMU
//!    virtio-scsi disks, start systemd `ferraid-hw@<guid>.service`, write
//!    committed XFS + ext4 files to `/run/vmrun/oracle.jsonl` under concurrent
//!    un-fsynced dirty churn until host `SIGKILL`s QEMU.
//! 2. [`qemu_powercut_boot2_verify_and_mid_rebuild_yank`] — Boot 2: auto-scan
//!    cold boot with 4 MiB rebuild checkpoints (`FERRAID_REBUILD_CHECKPOINT_BYTES`),
//!    assert dirty recovery, journal-replay + fsck + SHA-256 verify all Boot-1
//!    oracle entries + `verify_assert_zero`, fail `data-1` (with `vdev1` ext4
//!    cleanly unmounted), start `dm-delay`-throttled rebuild onto
//!    `FERRAID_SPARE0`, wait for durable `rebuild.state` with
//!    `cursor_granule > 0`, commit Boot-2 XFS files, signal
//!    `/run/vmrun/rebuild_active`, and keep writing until host `SIGKILL`s QEMU
//!    mid-rebuild.
//! 3. [`qemu_powercut_boot3_resume_and_final_verify`] — Boot 3: verify
//!    on-disk `rebuild.state` survived `SIGKILL` with `cursor_granule > 0`,
//!    auto-scan cold boot with `--allow-degraded` and raw `FERRAID_SPARE0`,
//!    wait for automatic checkpointed rebuild resume to finish, assert
//!    `journalctl` logs resuming `data-1` from the persisted non-zero granule,
//!    replay + fsck + verify all Boot-1 & Boot-2 oracle entries +
//!    `verify_assert_zero`, and cleanly stop the systemd service.
//! 4. [`qemu_hotplug_scsi_cable_yank_and_replug`] — Single-boot QMP virtio-scsi
//!    hot-remove / hot-replug: live `D1` cable yank under concurrent RW XFS AND
//!    RW ext4 IO (confirming clean `EIO`/`EROFS` on failed `vdev1` + degraded
//!    `ro,noload` ext4 reconstruction via `d0 + p0`), stale `D1` replug
//!    fencing, hot-add `SPARE0` + live replace/rebuild + aborted ext4 journal
//!    replay + fsck + full verification, live `P0` cable yank + degraded
//!    writes, stale `P0` replug fencing without `--allow-degraded`, and
//!    in-place `DiskReattach` rebuild + full verification.

use std::fs::{self, File, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail, ensure};
use ferraid_core::array::{DiskHealth, OpKind};
use ferraid_core::disk_ref::DiskRef;
use ferraid_core::meta::MemberState;
use ferraid_datapath::disk::rebuild_state::{read_rebuild_state, rebuild_state_path};
use ferraid_proto::rpc::{PlanAction, StatusInfo};
use ferraid_proto::status::CompletedJob;
use ferraid_test::fs::{
    FsType, XfsMount, e2fsck_check, force_unmount, mkfs, mount, mount_ro, mount_ro_norecovery,
    xfs_repair_check,
};
use ferraid_test::harness::{
    DaemonChild, DaemonOpts, DmDevice, admin_plan_exec, blockdev_getsz, cli_with_var_dir,
    create_short_run_dir, ferraid_binary, file_sha256_hex, os, rpc_status, run_cmd_stdout,
    unique_name, verify_assert_zero, wait_devices_gone, wait_for_ping, wait_rpc_rebuild_done,
    wait_status,
};
use rand::{RngCore, SeedableRng};
use rand_chacha::ChaCha8Rng;
use sha2::{Digest, Sha256};

const ORACLE_PATH: &str = "/run/vmrun/oracle.jsonl";
const REBUILD_MARKER_PATH: &str = "/run/vmrun/rebuild_active";
const POOL_GUID_PATH: &str = "/run/vmrun/pool_guid";
const QMP_REQ_PATH: &str = "/run/vmrun/qmp_req.json";
const QMP_ACK_PATH: &str = "/run/vmrun/qmp_ack.json";

const POWERCUT_VAR_DIR: &str = "/var/lib/ferraid";
const POWERCUT_RUN_DIR: &str = "/run/ferraid";
const POWERCUT_POOL: &str = "hwpool";
const HOTPLUG_POOL: &str = "hpool";
const HW_UNIT_TEMPLATE_PATH: &str = "/run/systemd/system/ferraid-hw@.service";

const SERIAL_D0: &str = "FERRAID_D0";
const SERIAL_D1: &str = "FERRAID_D1";
const SERIAL_P0: &str = "FERRAID_P0";
const SERIAL_SPARE0: &str = "FERRAID_SPARE0";
const SERIAL_D1_STALE: &str = "FERRAID_D1_STALE";
const SERIAL_P0_STALE: &str = "FERRAID_P0_STALE";

const TX_FILE_BYTES: usize = 64 * 1024;
const BASE_FILE_BYTES: usize = 256 * 1024;
const DIRTY_SLOT_COUNT: u64 = 256;
const POWERCUT_WAIT_TIMEOUT: Duration = Duration::from_secs(120);

// ---------------------------------------------------------------------------
// Shared device, systemd, filesystem, oracle & QMP helpers
// ---------------------------------------------------------------------------

fn scsi_by_id(serial: &str) -> PathBuf {
    PathBuf::from(format!("/dev/disk/by-id/scsi-0QEMU_QEMU_HARDDISK_{serial}"))
}

fn udev_settle() -> Result<()> {
    run_cmd_stdout(Command::new("udevadm").args(["settle", "--timeout=30"]))?;
    Ok(())
}

fn wait_path_exists(path: &Path, should_exist: bool, timeout: Duration) -> Result<()> {
    let deadline = Instant::now() + timeout;
    while path.exists() != should_exist {
        ensure!(
            Instant::now() < deadline,
            "timed out waiting for {} exists={should_exist}",
            path.display()
        );
        std::thread::sleep(Duration::from_millis(50));
    }
    Ok(())
}

fn write_atomic(path: &Path, bytes: &[u8]) -> Result<()> {
    let tmp = PathBuf::from(format!("{}.tmp", path.display()));
    {
        let mut f = OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(true)
            .open(&tmp)
            .with_context(|| format!("create {}", tmp.display()))?;
        f.write_all(bytes)
            .with_context(|| format!("write {}", tmp.display()))?;
        f.flush()
            .with_context(|| format!("flush {}", tmp.display()))?;
        f.sync_all()
            .with_context(|| format!("sync {}", tmp.display()))?;
    }
    fs::rename(&tmp, path)
        .with_context(|| format!("rename {} -> {}", tmp.display(), path.display()))?;
    if let Some(parent) = path.parent() {
        let _ = fsync_dir(parent);
    }
    Ok(())
}

fn fsync_dir(dir: &Path) -> Result<()> {
    File::open(dir)
        .with_context(|| format!("open dir {} for fsync", dir.display()))?
        .sync_all()
        .with_context(|| format!("fsync dir {}", dir.display()))
}

fn hex_encode(bytes: &[u8]) -> String {
    let mut s = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        use std::fmt::Write as _;
        let _ = write!(&mut s, "{b:02x}");
    }
    s
}

fn deterministic_bytes(tag: &str, len: usize) -> Vec<u8> {
    let seed: [u8; 32] = Sha256::digest(tag.as_bytes()).into();
    let mut rng = ChaCha8Rng::from_seed(seed);
    let mut buf = vec![0u8; len];
    rng.fill_bytes(&mut buf);
    buf
}

fn write_committed_file(dir: &Path, name: &str, len: usize) -> Result<String> {
    let bytes = deterministic_bytes(name, len);
    let sha_hex = hex_encode(&Sha256::digest(&bytes));
    let path = dir.join(name);
    let mut f = File::create(&path).with_context(|| format!("create {}", path.display()))?;
    f.write_all(&bytes)
        .with_context(|| format!("write {}", path.display()))?;
    f.sync_all()
        .with_context(|| format!("sync {}", path.display()))?;
    fsync_dir(dir)?;
    Ok(sha_hex)
}

/// Like [`write_committed_file`], returning raw `std::io::Result` so callers
/// driving a live disk failure can inspect `raw_os_error()` (`EIO`/`EROFS`)
/// without string matching and record `(name, sha)` strictly after all writes
/// and fsyncs succeed.
fn try_write_committed_file_io(dir: &Path, name: &str, len: usize) -> std::io::Result<String> {
    let bytes = deterministic_bytes(name, len);
    let sha_hex = hex_encode(&Sha256::digest(&bytes));
    let path = dir.join(name);
    let mut f = File::create(&path)?;
    f.write_all(&bytes)?;
    f.sync_all()?;
    File::open(dir)?.sync_all()?;
    Ok(sha_hex)
}

fn is_disk_fail_io_err(e: &std::io::Error) -> bool {
    matches!(e.raw_os_error(), Some(libc::EIO | libc::EROFS))
}

fn parse_resumed_rebuild_granule(journal: &str, disk_label: &str) -> Option<u64> {
    let prefix = format!("resuming checkpointed rebuild for {disk_label} from granule ");
    journal.lines().find_map(|line| {
        let tail = line.split_once(&prefix)?.1;
        tail.split_whitespace().next()?.parse::<u64>().ok()
    })
}

fn append_oracle_entry(fs_label: &str, name: &str, sha256_hex: &str) -> Result<()> {
    let line = format!(
        "{}\n",
        serde_json::json!({
            "fs": fs_label,
            "name": name,
            "sha256": sha256_hex,
        })
    );
    let mut f = OpenOptions::new()
        .create(true)
        .append(true)
        .open(ORACLE_PATH)
        .context("open oracle.jsonl")?;
    f.write_all(line.as_bytes()).context("write oracle.jsonl")?;
    f.flush().context("flush oracle.jsonl")?;
    f.sync_all().context("sync oracle.jsonl")?;
    Ok(())
}

fn load_oracle_entries() -> Result<Vec<(String, String, String)>> {
    let raw = fs::read_to_string(ORACLE_PATH).context("read oracle.jsonl")?;
    let mut parts: Vec<&str> = raw.split('\n').collect();
    // Ignore any trailing slice not terminated by '\n' (matches host counter).
    parts.pop();
    let mut out = Vec::with_capacity(parts.len());
    for (idx, line) in parts.into_iter().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let val: serde_json::Value = serde_json::from_str(trimmed)
            .with_context(|| format!("parse oracle.jsonl line {}: {trimmed:?}", idx + 1))?;
        let fs_kind = val["fs"]
            .as_str()
            .with_context(|| format!("oracle line {} missing 'fs'", idx + 1))?
            .to_string();
        let name = val["name"]
            .as_str()
            .with_context(|| format!("oracle line {} missing 'name'", idx + 1))?
            .to_string();
        let sha = val["sha256"]
            .as_str()
            .with_context(|| format!("oracle line {} missing 'sha256'", idx + 1))?
            .to_string();
        out.push((fs_kind, name, sha));
    }
    Ok(out)
}

fn verify_oracle_entries(xfs_mp: &Path, ext4_mp: &Path, min_entries: usize) -> Result<usize> {
    let entries = load_oracle_entries()?;
    ensure!(
        entries.len() >= min_entries,
        "expected >= {min_entries} entries in {ORACLE_PATH}, found {}",
        entries.len()
    );
    for (fs_kind, name, expected) in &entries {
        let dir = match fs_kind.as_str() {
            "xfs" => xfs_mp,
            "ext4" => ext4_mp,
            other => bail!("unexpected fs kind {other:?} in oracle.jsonl"),
        };
        let path = dir.join(name);
        let got = file_sha256_hex(&path)?;
        ensure!(
            got == *expected,
            "SHA-256 mismatch for {fs_kind}:{name}: got {got}, expected {expected}"
        );
    }
    Ok(entries.len())
}

fn find_pool_guid_in(var_dir: &Path) -> Result<String> {
    let pools_dir = var_dir.join("pools");
    for entry in
        fs::read_dir(&pools_dir).with_context(|| format!("read {}", pools_dir.display()))?
    {
        let de = entry?;
        if de.path().is_dir() && de.path().join("config.img").is_file() {
            let name = de.file_name().to_string_lossy().into_owned();
            ensure!(
                name.len() == 32 && name.bytes().all(|b| b.is_ascii_hexdigit()),
                "unexpected pool guid dir name {name:?}"
            );
            return Ok(name);
        }
    }
    bail!("no pool config.img found under {}", pools_dir.display())
}

fn read_pool_guid() -> Result<String> {
    let raw = fs::read_to_string(POOL_GUID_PATH).context("read /run/vmrun/pool_guid")?;
    let guid = raw.trim().to_string();
    ensure!(!guid.is_empty(), "/run/vmrun/pool_guid is empty");
    Ok(guid)
}

fn install_and_start_hw_unit(
    ferraid_bin: &Path,
    pool_guid: &str,
    extra_env: &[(&str, &str)],
    extra_args: &[&str],
) -> Result<(String, PathBuf)> {
    ensure!(
        Path::new("/run/systemd/system").is_dir(),
        "hardware tests require systemd as PID 1 (/run/systemd/system missing)"
    );
    let mut env_lines = String::new();
    for (k, v) in extra_env {
        use std::fmt::Write as _;
        let _ = writeln!(&mut env_lines, "Environment={k}={v}");
    }
    let mut exec_args = String::new();
    for arg in extra_args {
        use std::fmt::Write as _;
        let _ = write!(&mut exec_args, " {arg}");
    }
    let unit_body = format!(
        "[Unit]\n\
         Description=Ferraid hardware-failure test pool %i\n\
         \n\
         [Service]\n\
         Type=notify\n\
         NotifyAccess=main\n\
         RuntimeDirectory=ferraid\n\
         RuntimeDirectoryPreserve=yes\n\
         Environment=FERRAID_VAR_DIR={POWERCUT_VAR_DIR}\n\
         Environment=RUST_LOG=info\n\
         {env_lines}\
         ExecStart={bin} serve %i --run-dir {POWERCUT_RUN_DIR}{exec_args}\n\
         KillMode=process\n\
         TimeoutStartSec=120\n",
        bin = ferraid_bin.display(),
    );
    fs::write(HW_UNIT_TEMPLATE_PATH, unit_body)
        .with_context(|| format!("write {HW_UNIT_TEMPLATE_PATH}"))?;
    run_cmd_stdout(Command::new("systemctl").arg("daemon-reload"))?;

    let instance = format!("ferraid-hw@{pool_guid}.service");
    run_cmd_stdout(Command::new("systemctl").args(["start", &instance]))
        .with_context(|| format!("systemctl start {instance}"))?;

    let sock = PathBuf::from(format!("{POWERCUT_RUN_DIR}/pools/{pool_guid}/admin.sock"));
    wait_for_ping(&sock, Duration::from_secs(30))?;
    Ok((instance, sock))
}

fn stop_hw_unit(instance: &str) -> Result<()> {
    run_cmd_stdout(Command::new("systemctl").args(["stop", instance]))
        .with_context(|| format!("systemctl stop {instance}"))?;
    Ok(())
}

/// RAII guard for a transient `ferraid-hw@<guid>.service` systemd unit.
///
/// Stops the unit on `Drop` if still active so an early `?` or panic unwind
/// stops the daemon before outer `DmDevice` or backing-device resources drop.
struct HwUnitGuard {
    unit: String,
    socket: PathBuf,
    active: bool,
}

impl HwUnitGuard {
    fn start(
        ferraid_bin: &Path,
        pool_guid: &str,
        extra_env: &[(&str, &str)],
        extra_args: &[&str],
    ) -> Result<Self> {
        let (unit, socket) =
            install_and_start_hw_unit(ferraid_bin, pool_guid, extra_env, extra_args)?;
        Ok(Self {
            unit,
            socket,
            active: true,
        })
    }

    fn unit_name(&self) -> &str {
        &self.unit
    }

    fn socket(&self) -> &Path {
        &self.socket
    }

    fn stop(mut self) -> Result<()> {
        if !self.active {
            return Ok(());
        }
        stop_hw_unit(&self.unit)?;
        self.active = false;
        Ok(())
    }
}

impl Drop for HwUnitGuard {
    fn drop(&mut self) {
        if self.active {
            self.active = false;
            let _ = stop_hw_unit(&self.unit);
        }
    }
}

/// RAII guard for the background un-fsynced dirty writer thread; signals stop
/// and joins on `Drop` so early errors never leave open handles on mounts.
struct DirtyWriterGuard {
    stop: Arc<AtomicBool>,
    handle: Option<std::thread::JoinHandle<()>>,
}

impl DirtyWriterGuard {
    fn spawn(dirs: Vec<PathBuf>, prefix: &'static str) -> Self {
        let stop = Arc::new(AtomicBool::new(false));
        let handle = spawn_dirty_writer(dirs, prefix, Arc::clone(&stop));
        Self {
            stop,
            handle: Some(handle),
        }
    }

    fn stop(mut self) {
        self.stop_inner();
    }

    fn stop_inner(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

impl Drop for DirtyWriterGuard {
    fn drop(&mut self) {
        self.stop_inner();
    }
}

fn vdevs_from_status(info: &StatusInfo) -> Result<(PathBuf, PathBuf)> {
    let find = |idx: u32| -> Result<PathBuf> {
        info.vdevs
            .iter()
            .find(|v| v.dref == DiskRef::Data(idx))
            .map(|v| PathBuf::from(&v.bdev_path))
            .with_context(|| format!("vdev data-{idx} missing from status: {:?}", info.vdevs))
    };
    Ok((find(0)?, find(1)?))
}

fn member_is(info: &StatusInfo, label: &str, health: DiskHealth, state: MemberState) -> bool {
    info.status
        .members
        .iter()
        .find(|m| m.label() == label)
        .is_some_and(|m| m.health == health && m.state == state)
}

/// Replay XFS and ext4 journals via mount + clean unmount, then verify both
/// filesystems offline (`xfs_repair -n` and `e2fsck -fn`).
fn replay_and_fsck(v0: &Path, v1: &Path, scratch: &Path) -> Result<()> {
    let mp_xfs = scratch.join("replay_xfs");
    let mp_ext4 = scratch.join("replay_ext4");
    fs::create_dir_all(&mp_ext4)?;
    {
        let mx = XfsMount::mount_retry(v0, mp_xfs, Duration::from_secs(30))?;
        let me = mount(v1, &mp_ext4)?;
        mx.unmount()?;
        me.unmount()?;
    }
    xfs_repair_check(v0)?;
    e2fsck_check(v1)?;
    Ok(())
}

/// Mount `v0` (XFS, `ro,norecovery,nouuid`) and `v1` (ext4, `ro`), verify every
/// entry in `/run/vmrun/oracle.jsonl` (asserting `>= min_entries`), and unmount.
fn verify_oracle_ro(v0: &Path, v1: &Path, scratch: &Path, min_entries: usize) -> Result<usize> {
    let mp_xfs = scratch.join("ro_xfs");
    let mp_ext4 = scratch.join("ro_ext4");
    fs::create_dir_all(&mp_xfs)?;
    fs::create_dir_all(&mp_ext4)?;
    let mx = mount_ro_norecovery(v0, &mp_xfs)?;
    let me = mount_ro(v1, &mp_ext4)?;
    let count = verify_oracle_entries(&mp_xfs, &mp_ext4, min_entries)?;
    me.unmount()?;
    mx.unmount()?;
    Ok(count)
}

/// Mount `v0` (XFS, `ro,norecovery,nouuid`) and `v1` (ext4, `ro`) and verify explicit
/// `(filename, expected_sha256_hex)` lists on each filesystem.
fn verify_files_ro(
    v0: &Path,
    v1: &Path,
    scratch: &Path,
    xfs_files: &[(String, String)],
    ext4_files: &[(String, String)],
) -> Result<()> {
    let mp_xfs = scratch.join("verify_ro_xfs");
    let mp_ext4 = scratch.join("verify_ro_ext4");
    fs::create_dir_all(&mp_xfs)?;
    fs::create_dir_all(&mp_ext4)?;
    let mx = mount_ro_norecovery(v0, &mp_xfs)?;
    let me = mount_ro(v1, &mp_ext4)?;
    for (name, expected) in xfs_files {
        let got = file_sha256_hex(&mp_xfs.join(name))?;
        ensure!(
            got == *expected,
            "XFS SHA-256 mismatch for {name}: got {got}, expected {expected}"
        );
    }
    for (name, expected) in ext4_files {
        let got = file_sha256_hex(&mp_ext4.join(name))?;
        ensure!(
            got == *expected,
            "ext4 SHA-256 mismatch for {name}: got {got}, expected {expected}"
        );
    }
    me.unmount()?;
    mx.unmount()?;
    Ok(())
}

/// Spawn a background dirty writer continuously writing un-fsynced 64 KiB
/// files (`<prefix>_{n}.bin`, `n % DIRTY_SLOT_COUNT`) into `dirs` until `stop`
/// is set.
fn spawn_dirty_writer(
    dirs: Vec<PathBuf>,
    prefix: &'static str,
    stop: Arc<AtomicBool>,
) -> std::thread::JoinHandle<()> {
    std::thread::spawn(move || {
        let mut buf = vec![0xD5u8; TX_FILE_BYTES];
        let mut n = 0u64;
        while !stop.load(Ordering::Relaxed) {
            let slot = n % DIRTY_SLOT_COUNT;
            buf[0] = (n & 0xFF) as u8;
            buf[TX_FILE_BYTES - 1] = ((n >> 8) & 0xFF) as u8;
            for dir in &dirs {
                if stop.load(Ordering::Relaxed) {
                    break;
                }
                let p = dir.join(format!("{prefix}_{slot}.bin"));
                if let Ok(mut f) = File::create(&p) {
                    let _ = f.write_all(&buf);
                }
            }
            n = n.wrapping_add(1);
            std::thread::sleep(Duration::from_millis(10));
        }
    })
}

fn drop_caches() -> Result<()> {
    fs::write("/proc/sys/vm/drop_caches", b"3\n").context("write /proc/sys/vm/drop_caches")
}

/// RAII guard for an ext4 `mount -o ro,noload` mount so a dirty/aborted ext4
/// filesystem on a failed write-rejecting vdev can be inspected strictly
/// read-only via parity reconstruction without triggering journal replay writes.
struct RoNoloadMount {
    mount_point: PathBuf,
    active: bool,
}

impl RoNoloadMount {
    fn mount(device: &Path, mount_point: &Path) -> Result<Self> {
        log::info!(
            "Mounting {} read-only (noload) at {}",
            device.display(),
            mount_point.display()
        );
        let out = Command::new("mount")
            .args(["-o", "ro,noload"])
            .arg(device)
            .arg(mount_point)
            .output()
            .with_context(|| format!("failed to run mount -o ro,noload {}", device.display()))?;
        ensure!(
            out.status.success(),
            "mount -o ro,noload {} at {} failed: {}",
            device.display(),
            mount_point.display(),
            String::from_utf8_lossy(&out.stderr).trim()
        );
        Ok(Self {
            mount_point: mount_point.to_path_buf(),
            active: true,
        })
    }

    fn unmount(mut self) -> Result<()> {
        if !self.active {
            return Ok(());
        }
        let out = Command::new("umount")
            .arg(&self.mount_point)
            .output()
            .context("failed to run umount")?;
        ensure!(
            out.status.success(),
            "umount {} failed: {}",
            self.mount_point.display(),
            String::from_utf8_lossy(&out.stderr).trim()
        );
        self.active = false;
        Ok(())
    }
}

impl Drop for RoNoloadMount {
    fn drop(&mut self) {
        if self.active {
            self.active = false;
            force_unmount(&self.mount_point);
        }
    }
}

/// Send one QMP request to `nix/run-hardware-tests.py` via `/run/vmrun/qmp_req.json`
/// and wait for `/run/vmrun/qmp_ack.json`.
fn qmp_request(req: &serde_json::Value) -> Result<()> {
    let ack_path = Path::new(QMP_ACK_PATH);
    let _ = fs::remove_file(ack_path);

    let payload = format!("{req}\n");
    write_atomic(Path::new(QMP_REQ_PATH), payload.as_bytes())?;

    let deadline = Instant::now() + Duration::from_secs(60);
    loop {
        if ack_path.is_file()
            && let Ok(text) = fs::read_to_string(ack_path)
            && let Ok(val) = serde_json::from_str::<serde_json::Value>(text.trim())
        {
            let _ = fs::remove_file(ack_path);
            if val["ok"].as_bool() == Some(true) {
                return Ok(());
            }
            bail!("QMP request {req} failed: {:?}", val["error"]);
        }
        ensure!(
            Instant::now() < deadline,
            "timed out waiting for {QMP_ACK_PATH} after sending {req}"
        );
        std::thread::sleep(Duration::from_millis(50));
    }
}

// ---------------------------------------------------------------------------
// Scenario 1: 3-boot QEMU power-cut (SIGKILL) tests
// ---------------------------------------------------------------------------

#[test]
#[ignore]
fn qemu_powercut_boot1_setup_and_load() -> Result<()> {
    env_logger::try_init().ok();
    udev_settle()?;

    let d0 = scsi_by_id(SERIAL_D0);
    let d1 = scsi_by_id(SERIAL_D1);
    let p0 = scsi_by_id(SERIAL_P0);
    for dev in [&d0, &d1, &p0] {
        wait_path_exists(dev, true, Duration::from_secs(30))?;
    }

    let binary = ferraid_binary()?;
    fs::create_dir_all(Path::new(POWERCUT_VAR_DIR).join("pools"))?;
    cli_with_var_dir(
        &binary,
        Path::new(POWERCUT_VAR_DIR),
        &[
            os("pool"),
            os("create"),
            os(POWERCUT_POOL),
            os("--data"),
            d0.as_os_str(),
            os("--data"),
            d1.as_os_str(),
            os("--parity"),
            p0.as_os_str(),
            os("--config-placement"),
            os("all"),
            os("--run-dir"),
            os(POWERCUT_RUN_DIR),
            os("--yes"),
        ],
    )?;

    // Flush root ext4 directory metadata for `/var/lib/ferraid` before any SIGKILL.
    run_cmd_stdout(&mut Command::new("sync"))?;

    let pool_guid = find_pool_guid_in(Path::new(POWERCUT_VAR_DIR))?;
    write_atomic(
        Path::new(POOL_GUID_PATH),
        format!("{pool_guid}\n").as_bytes(),
    )?;

    let unit = HwUnitGuard::start(&binary, &pool_guid, &[], &[])?;
    let sock = unit.socket().to_path_buf();
    let (v0, v1) = vdevs_from_status(&rpc_status(&sock)?)?;

    mkfs(&v0, FsType::Xfs)?;
    mkfs(&v1, FsType::Ext4)?;

    let mp_xfs = tempfile::tempdir()?;
    let mp_ext4 = tempfile::tempdir()?;
    let m_xfs = mount(&v0, mp_xfs.path())?;
    let m_ext4 = mount(&v1, mp_ext4.path())?;

    let dirty = DirtyWriterGuard::spawn(
        vec![mp_xfs.path().to_path_buf(), mp_ext4.path().to_path_buf()],
        "dirty",
    );

    let start = Instant::now();
    for seq in 0..200u64 {
        if start.elapsed() >= POWERCUT_WAIT_TIMEOUT {
            break;
        }
        let name = format!("tx_b1_{seq}.bin");
        let sha_xfs = write_committed_file(mp_xfs.path(), &name, TX_FILE_BYTES)?;
        append_oracle_entry("xfs", &name, &sha_xfs)?;

        let sha_ext4 = write_committed_file(mp_ext4.path(), &name, TX_FILE_BYTES)?;
        append_oracle_entry("ext4", &name, &sha_ext4)?;

        std::thread::sleep(Duration::from_millis(50));
    }

    // Keep dirty churn active until host SIGKILLs QEMU or 120s deadline expires.
    while start.elapsed() < POWERCUT_WAIT_TIMEOUT {
        std::thread::sleep(Duration::from_millis(100));
    }

    dirty.stop();
    let _ = m_xfs.unmount();
    let _ = m_ext4.unmount();
    let _ = unit.stop();
    bail!("boot 1 timed out after {POWERCUT_WAIT_TIMEOUT:?} waiting for host power-cut SIGKILL")
}

#[test]
#[ignore]
fn qemu_powercut_boot2_verify_and_mid_rebuild_yank() -> Result<()> {
    env_logger::try_init().ok();
    udev_settle()?;

    let spare_path = scsi_by_id(SERIAL_SPARE0);
    for dev in [
        scsi_by_id(SERIAL_D0),
        scsi_by_id(SERIAL_D1),
        scsi_by_id(SERIAL_P0),
        spare_path.clone(),
    ] {
        wait_path_exists(&dev, true, Duration::from_secs(30))?;
    }

    let pool_guid = read_pool_guid()?;
    let binary = ferraid_binary()?;
    // Declared BEFORE `unit` so reverse drop order stops `unit` before removing
    // `/dev/mapper/pc_spare-*` on early error or panic unwind.
    let mut dm_spare: Option<DmDevice> = None;
    let unit = HwUnitGuard::start(
        &binary,
        &pool_guid,
        &[("FERRAID_REBUILD_CHECKPOINT_BYTES", "4194304")],
        &[],
    )?;
    let sock = unit.socket().to_path_buf();

    let info = rpc_status(&sock)?;
    let rec = info
        .status
        .last_job(OpKind::Recovery)
        .and_then(CompletedJob::recovery_report)
        .context("boot 2 missing completed Recovery job")?;
    ensure!(
        !rec.was_clean && rec.progress.total > 0,
        "expected dirty boot-2 recovery (!was_clean && total > 0), got {rec:?}"
    );
    let (v0, v1) = vdevs_from_status(&info)?;

    let scratch = tempfile::tempdir()?;
    replay_and_fsck(&v0, &v1, scratch.path())?;
    let verified = verify_oracle_ro(&v0, &v1, scratch.path(), 10)?;
    log::info!("boot 2 verified {verified} committed Boot-1 oracle files");
    verify_assert_zero(&sock, "boot2 post-recovery")?;

    // `v1` (ext4) is now cleanly unmounted; keep only `v0` (XFS) mounted RW so
    // failing & rebuilding `data-1` exercises non-zero data rebuild checkpoint
    // resume across powercut while `vdev0` takes concurrent live writes.
    let m_xfs = XfsMount::mount_retry(&v0, scratch.path().join("rw_xfs"), Duration::from_secs(30))?;

    admin_plan_exec(
        &sock,
        PlanAction::DiskFail {
            disk: "data-1".into(),
        },
    )?;

    let s_spare = blockdev_getsz(&spare_path)?;
    let dm_spare_path = dm_spare
        .insert(DmDevice::delay(
            &unique_name("pc_spare"),
            &spare_path,
            s_spare,
            0,
            5,
        )?)
        .path();

    admin_plan_exec(
        &sock,
        PlanAction::DiskReplace {
            disk: "data-1".into(),
            new_dev: dm_spare_path.display().to_string(),
        },
    )?;

    // Poll on-disk `rebuild.state` until a real durable non-zero checkpoint
    // (`cursor_granule > 0`, triggered at 4 MiB = 64 granules) has landed.
    let rstate_path = rebuild_state_path(&Path::new(POWERCUT_VAR_DIR).join("pools"), &pool_guid);
    let rebuild_deadline = Instant::now() + Duration::from_secs(60);
    let ckpt_granule = loop {
        if let Some(rstate) = read_rebuild_state(&rstate_path)?
            && rstate.cursor_granule > 0
        {
            log::info!(
                "boot 2 durable rebuild checkpoint landed at {}: cursor_granule={}",
                rstate_path.display(),
                rstate.cursor_granule
            );
            break rstate.cursor_granule;
        }
        let st = rpc_status(&sock)?;
        if let Some(last) = st.status.last_job(OpKind::Rebuild)
            && st.status.op(OpKind::Rebuild).is_none()
        {
            bail!(
                "boot 2 rebuild finished before a non-zero rebuild.state checkpoint landed at {} (last={last:?})",
                rstate_path.display()
            );
        }
        ensure!(
            Instant::now() < rebuild_deadline,
            "timed out waiting for non-zero rebuild.state checkpoint at {} (ops={:?}, last={:?})",
            rstate_path.display(),
            st.status.ops,
            st.status.last_job(OpKind::Rebuild)
        );
        std::thread::sleep(Duration::from_millis(50));
    };
    ensure!(ckpt_granule > 0);
    if let Some(parent) = rstate_path.parent() {
        fsync_dir(parent)?;
    }

    let dirty = DirtyWriterGuard::spawn(vec![m_xfs.path().to_path_buf()], "dirty_b2");

    for seq in 0..=2u64 {
        let name = format!("tx_b2_{seq}.bin");
        let sha = write_committed_file(m_xfs.path(), &name, TX_FILE_BYTES)?;
        append_oracle_entry("xfs", &name, &sha)?;
    }

    ensure!(
        rpc_status(&sock)?.status.op(OpKind::Rebuild).is_some(),
        "boot 2 rebuild completed before powercut yank"
    );
    write_atomic(Path::new(REBUILD_MARKER_PATH), b"1\n")?;

    let start = Instant::now();
    for seq in 3..200u64 {
        if start.elapsed() >= POWERCUT_WAIT_TIMEOUT {
            break;
        }
        let name = format!("tx_b2_{seq}.bin");
        let sha = write_committed_file(m_xfs.path(), &name, TX_FILE_BYTES)?;
        append_oracle_entry("xfs", &name, &sha)?;
        std::thread::sleep(Duration::from_millis(50));
    }
    while start.elapsed() < POWERCUT_WAIT_TIMEOUT {
        std::thread::sleep(Duration::from_millis(100));
    }

    dirty.stop();
    let _ = m_xfs.unmount();
    let _ = unit.stop();
    drop(dm_spare);
    bail!(
        "boot 2 timed out after {POWERCUT_WAIT_TIMEOUT:?} waiting for host mid-rebuild power-cut SIGKILL"
    )
}

#[test]
#[ignore]
fn qemu_powercut_boot3_resume_and_final_verify() -> Result<()> {
    env_logger::try_init().ok();
    udev_settle()?;

    for dev in [
        scsi_by_id(SERIAL_D0),
        scsi_by_id(SERIAL_D1),
        scsi_by_id(SERIAL_P0),
        scsi_by_id(SERIAL_SPARE0),
    ] {
        wait_path_exists(&dev, true, Duration::from_secs(30))?;
    }

    let pool_guid = read_pool_guid()?;
    let rstate_path = rebuild_state_path(&Path::new(POWERCUT_VAR_DIR).join("pools"), &pool_guid);
    let pre_boot_state = read_rebuild_state(&rstate_path)?
        .with_context(|| format!("boot 3 missing rebuild.state at {}", rstate_path.display()))?;
    ensure!(
        pre_boot_state.cursor_granule > 0,
        "boot 3 rebuild.state at {} had cursor_granule == 0 (checkpoint did not survive SIGKILL): {pre_boot_state:?}",
        rstate_path.display()
    );
    log::info!(
        "boot 3 verified persisted rebuild.state before start: cursor_granule={}",
        pre_boot_state.cursor_granule
    );

    let binary = ferraid_binary()?;
    // `--allow-degraded` is required on cold boot because `data-1` is
    // `MemberState::Failed` while its checkpointed rebuild resumes onto SPARE0.
    let unit = HwUnitGuard::start(&binary, &pool_guid, &[], &["--allow-degraded"])?;
    let sock = unit.socket().to_path_buf();

    // Do NOT assert `op(OpKind::Rebuild).is_some()` immediately after READY=1:
    // `start_resumed_rebuild` runs asynchronously on `smol::unblock`. Poll up
    // to 180s until all members are Healthy+Ok, no rebuild is active, and the
    // completed Rebuild job succeeded.
    let deadline = Instant::now() + Duration::from_secs(180);
    let info = loop {
        let st = rpc_status(&sock)?;
        if let Some(last) = st.status.last_job(OpKind::Rebuild) {
            ensure!(
                last.ok(),
                "boot 3 resumed rebuild terminated unsuccessfully: {last:?}"
            );
            if st.status.op(OpKind::Rebuild).is_none()
                && !st.status.members.is_empty()
                && st
                    .status
                    .members
                    .iter()
                    .all(|m| m.health == DiskHealth::Healthy && m.state == MemberState::Ok)
            {
                break st;
            }
        }
        ensure!(
            Instant::now() < deadline,
            "boot 3 resumed rebuild did not complete within 180s (state={:?}, ops={:?}, members={:?}, last={:?})",
            st.status.state,
            st.status.ops,
            st.status.members,
            st.status.last_job(OpKind::Rebuild),
        );
        std::thread::sleep(Duration::from_millis(200));
    };

    let unit_name = unit.unit_name().to_string();
    let journal =
        run_cmd_stdout(Command::new("journalctl").args(["-b", "-u", &unit_name, "--no-pager"]))
            .with_context(|| format!("read systemd journal for {unit_name}"))?;
    let resumed_granule = parse_resumed_rebuild_granule(&journal, "data-1").with_context(|| {
        format!(
            "boot 3 journal for {unit_name} missing `resuming checkpointed rebuild for data-1 from granule <N>`:\n{journal}"
        )
    })?;
    ensure!(
        resumed_granule > 0 && resumed_granule == pre_boot_state.cursor_granule,
        "boot 3 expected resumed rebuild for data-1 from granule {} (> 0), journal reported {resumed_granule}:\n{journal}",
        pre_boot_state.cursor_granule
    );
    log::info!(
        "boot 3 confirmed checkpointed rebuild resume for data-1 from granule {resumed_granule}"
    );

    let (v0, v1) = vdevs_from_status(&info)?;
    let scratch = tempfile::tempdir()?;
    replay_and_fsck(&v0, &v1, scratch.path())?;
    let verified = verify_oracle_ro(&v0, &v1, scratch.path(), 13)?;
    log::info!("boot 3 verified {verified} committed Boot-1 + Boot-2 oracle files");
    verify_assert_zero(&sock, "boot3 post-resume")?;

    unit.stop()?;
    Ok(())
}

// ---------------------------------------------------------------------------
// Scenario 2: Single-boot QMP virtio-scsi cable-yank & hot-replug test
// ---------------------------------------------------------------------------

#[test]
#[ignore]
fn qemu_hotplug_scsi_cable_yank_and_replug() -> Result<()> {
    env_logger::try_init().ok();
    udev_settle()?;

    let d0 = scsi_by_id(SERIAL_D0);
    let d1 = scsi_by_id(SERIAL_D1);
    let p0 = scsi_by_id(SERIAL_P0);
    let spare0 = scsi_by_id(SERIAL_SPARE0);
    for dev in [&d0, &d1, &p0] {
        wait_path_exists(dev, true, Duration::from_secs(30))?;
    }
    ensure!(
        !spare0.exists(),
        "SPARE0 must NOT be attached at hotplug test start"
    );

    let scratch = tempfile::Builder::new()
        .prefix("ferraid-hw-hotplug-")
        .tempdir_in(ferraid_test::scratch_base())
        .context("create hotplug scratch dir")?;
    let var_dir = scratch.path().join("var");
    let host_dir = var_dir.join("pools");
    fs::create_dir_all(&host_dir)?;
    let run_dir = create_short_run_dir()?;
    let binary = ferraid_binary()?;

    cli_with_var_dir(
        &binary,
        &var_dir,
        &[
            os("pool"),
            os("create"),
            os(HOTPLUG_POOL),
            os("--data"),
            d0.as_os_str(),
            os("--data"),
            d1.as_os_str(),
            os("--parity"),
            p0.as_os_str(),
            os("--config-placement"),
            os("all"),
            os("--run-dir"),
            run_dir.path().as_os_str(),
            os("--yes"),
        ],
    )?;

    let initial_devs = vec![d0.clone(), d1.clone(), p0.clone()];
    let mp_xfs = scratch.path().join("mp_xfs");
    let mp_ext4 = scratch.path().join("mp_ext4");
    fs::create_dir_all(&mp_xfs)?;
    fs::create_dir_all(&mp_ext4)?;

    let mut xfs_expected: Vec<(String, String)> = Vec::new();
    let mut ext4_expected: Vec<(String, String)> = Vec::new();

    // ---- Phase 1: Initial format, baseline writes, live D1 cable yank ------
    {
        let daemon = DaemonChild::spawn(DaemonOpts {
            var_dir: Some(&var_dir),
            ..DaemonOpts::new(
                &binary,
                HOTPLUG_POOL,
                &initial_devs,
                run_dir.path(),
                &host_dir,
                2,
            )
        })?;
        let sock = daemon.socket_path.clone().context("daemon socket_path")?;
        wait_for_ping(&sock, Duration::from_secs(30))?;
        let (v0, v1) = vdevs_from_status(&rpc_status(&sock)?)?;
        let dev_ids = daemon.dev_ids();

        mkfs(&v0, FsType::Xfs)?;
        mkfs(&v1, FsType::Ext4)?;

        let m_xfs = mount(&v0, &mp_xfs)?;
        let m_ext4 = mount(&v1, &mp_ext4)?;

        let sha_base_xfs = write_committed_file(&mp_xfs, "base_xfs.bin", BASE_FILE_BYTES)?;
        let sha_base_ext4 = write_committed_file(&mp_ext4, "base_ext4.bin", BASE_FILE_BYTES)?;
        xfs_expected.push(("base_xfs.bin".into(), sha_base_xfs.clone()));
        ext4_expected.push(("base_ext4.bin".into(), sha_base_ext4.clone()));

        // Checkpoint `base_ext4.bin` out of the jbd2 journal into ext4 home
        // blocks, then remount `vdev1` READ-WRITE so `D1` is yanked under real
        // live RW ext4 writes while `base_ext4.bin` stays inspectable under
        // `ro,noload` before journal replay.
        m_ext4.unmount()?;
        let m_ext4 = mount(&v1, &mp_ext4)?;

        // Concurrent writers across the live D1 yank:
        // 1. Healthy vdev0 (XFS): must keep committing & reading with 0 errors.
        // 2. Failing vdev1 (ext4, RW): commits unique files until D1 fails and
        //    breaks cleanly on EIO/EROFS without hanging.
        let stop = Arc::new(AtomicBool::new(false));
        let stop_xfs = Arc::clone(&stop);
        let bg_xfs_dir = mp_xfs.clone();
        let bg_sha = sha_base_xfs.clone();
        let live_xfs = std::thread::spawn(move || -> Result<u64> {
            let mut n = 0u64;
            while !stop_xfs.load(Ordering::Relaxed) {
                let name = format!("live_xfs_{}.bin", n % 64);
                let _ = write_committed_file(&bg_xfs_dir, &name, TX_FILE_BYTES)?;
                let got = file_sha256_hex(&bg_xfs_dir.join("base_xfs.bin"))?;
                ensure!(
                    got == bg_sha,
                    "base_xfs.bin mismatch during D1 yank: got {got}, expected {bg_sha}"
                );
                n += 1;
                std::thread::sleep(Duration::from_millis(20));
            }
            Ok(n)
        });

        let stop_ext4 = Arc::clone(&stop);
        let ext4_committed_count = Arc::new(AtomicU64::new(0));
        let ext4_committed_bg = Arc::clone(&ext4_committed_count);
        let bg_ext4_dir = mp_ext4.clone();
        let live_ext4 = std::thread::spawn(move || -> Result<(Vec<(String, String)>, bool)> {
            let mut committed = Vec::new();
            let mut saw_io_err = false;
            let mut n = 0u64;
            while !stop_ext4.load(Ordering::Relaxed) {
                let name = format!("live_ext4_{n}.bin");
                match try_write_committed_file_io(&bg_ext4_dir, &name, TX_FILE_BYTES) {
                    Ok(sha) => {
                        committed.push((name, sha));
                        ext4_committed_bg.fetch_add(1, Ordering::Release);
                    }
                    Err(e) if is_disk_fail_io_err(&e) => {
                        log::info!(
                            "live RW ext4 writer observed expected disk-failure error on {name}: {e}"
                        );
                        saw_io_err = true;
                        break;
                    }
                    Err(e) => {
                        return Err(anyhow::Error::new(e)
                            .context(format!("unexpected ext4 write error on {name}")));
                    }
                }
                n += 1;
                std::thread::sleep(Duration::from_millis(20));
            }
            Ok((committed, saw_io_err))
        });

        let yank_res = (|| -> Result<()> {
            // Ensure the live RW ext4 writer has committed >= 1 file before yanking D1.
            let pre_yank_deadline = Instant::now() + Duration::from_secs(15);
            while ext4_committed_count.load(Ordering::Acquire) == 0 && !live_ext4.is_finished() {
                ensure!(
                    Instant::now() < pre_yank_deadline,
                    "timed out waiting for live RW ext4 writer to commit >= 1 file before D1 yank"
                );
                std::thread::sleep(Duration::from_millis(10));
            }

            qmp_request(&serde_json::json!({
                "op": "device_del",
                "id": "hd1",
                "node": "d1",
            }))?;
            wait_path_exists(&d1, false, Duration::from_secs(30))?;

            wait_status(
                &sock,
                "data-1 failed and persisted",
                Duration::from_secs(30),
                |i| member_is(i, "data-1", DiskHealth::Failed, MemberState::Failed),
            )?;
            Ok(())
        })();

        stop.store(true, Ordering::Relaxed);
        let live_xfs_res = live_xfs
            .join()
            .map_err(|_| anyhow::anyhow!("live XFS writer thread panicked during D1 yank"))?;
        let live_ext4_res = live_ext4
            .join()
            .map_err(|_| anyhow::anyhow!("live ext4 writer thread panicked during D1 yank"))?;
        yank_res?;
        let live_iters = live_xfs_res?;
        ensure!(
            live_iters > 0,
            "live XFS writer completed 0 iterations across D1 yank"
        );
        log::info!("live XFS writer completed {live_iters} iterations cleanly across D1 yank");

        let (committed_ext4, mut saw_ext4_io_err) = live_ext4_res?;
        ensure!(
            !committed_ext4.is_empty(),
            "live RW ext4 writer committed 0 files before D1 yank"
        );
        if !saw_ext4_io_err {
            // Edge case: yank landed between writer iterations before stop took
            // effect; confirm one post-yank RW write fails cleanly with EIO/EROFS.
            match try_write_committed_file_io(&mp_ext4, "post_yank_probe.bin", TX_FILE_BYTES) {
                Ok(_) => bail!(
                    "post-yank RW write on failed vdev1 unexpectedly succeeded after data-1 failed"
                ),
                Err(e) if is_disk_fail_io_err(&e) => {
                    log::info!(
                        "post-yank RW ext4 write probe failed cleanly with expected error: {e}"
                    );
                    saw_ext4_io_err = true;
                }
                Err(e) => {
                    return Err(anyhow::Error::new(e)
                        .context("post-yank RW ext4 write probe returned unexpected error"));
                }
            }
        }
        ensure!(
            saw_ext4_io_err,
            "expected EIO/EROFS on RW ext4 mount after live D1 cable yank"
        );
        log::info!(
            "live RW ext4 writer committed {} files before cleanly hitting EIO/EROFS on D1 yank",
            committed_ext4.len()
        );
        ext4_expected.extend(committed_ext4);

        // Detach the aborted RW ext4 mount cleanly without double-unmount.
        std::mem::forget(m_ext4);
        force_unmount(&mp_ext4);

        // Remount vdev1 strictly read-only without journal replay (`ro,noload`,
        // avoiding journal replay writes onto failed `vdev1`), evict caches,
        // and verify `base_ext4.bin` reconstructs via `d0 + p0`. All committed
        // `live_ext4_*.bin` files in the aborted journal are verified after
        // journal replay in Phase 2 once `SPARE0` completes rebuilding `data-1`.
        let m_ext4_ro = RoNoloadMount::mount(&v1, &mp_ext4)?;
        drop_caches()?;
        let got_ext4 = file_sha256_hex(&mp_ext4.join("base_ext4.bin"))?;
        ensure!(
            got_ext4 == sha_base_ext4,
            "degraded RO ext4 read mismatch after D1 yank: got {got_ext4}, expected {sha_base_ext4}"
        );

        for seq in 0..=3u64 {
            let name = format!("div_xfs_{seq}.bin");
            let sha = write_committed_file(&mp_xfs, &name, TX_FILE_BYTES)?;
            xfs_expected.push((name, sha));
        }

        m_xfs.unmount()?;
        m_ext4_ro.unmount()?;
        daemon.stop()?;
        wait_devices_gone(&dev_ids, Duration::from_secs(15));
    }

    // ---- Phase 2: Stale D1 replug fencing + SPARE0 hot-add & replace -------
    qmp_request(&serde_json::json!({
        "op": "device_add",
        "id": "hd1_stale",
        "node": "d1_stale",
        "disk": "disk1.img",
        "serial": SERIAL_D1_STALE,
    }))?;
    udev_settle()?;
    wait_path_exists(&scsi_by_id(SERIAL_D1_STALE), true, Duration::from_secs(30))?;

    let seqno_before_p0 = {
        let daemon = DaemonChild::spawn(DaemonOpts {
            var_dir: Some(&var_dir),
            extra_args: &["--allow-degraded"],
            ..DaemonOpts::new(&binary, HOTPLUG_POOL, &[], run_dir.path(), &host_dir, 2)
        })?;
        let sock = daemon.socket_path.clone().context("daemon socket_path")?;
        wait_for_ping(&sock, Duration::from_secs(30))?;
        let info = rpc_status(&sock)?;
        ensure!(
            member_is(&info, "data-1", DiskHealth::Failed, MemberState::Failed),
            "stale D1 must stay fenced as Failed on auto-scan restart: {:?}",
            info.status.members
        );
        let (v0, v1) = vdevs_from_status(&info)?;
        let dev_ids = daemon.dev_ids();

        // Hot-add fresh SPARE0 and rebuild data-1 under concurrent XFS writes.
        // Do NOT call global `udevadm settle` while DaemonChild holds
        // `flock(LOCK_EX)` on live backing disks (lock-contended events stay
        // queued in systemd-udevd); wait directly for SPARE0's by-id symlink.
        qmp_request(&serde_json::json!({
            "op": "device_add",
            "id": "hd3",
            "node": "d3",
            "disk": "disk3.img",
            "serial": SERIAL_SPARE0,
        }))?;
        wait_path_exists(&spare0, true, Duration::from_secs(30))?;

        {
            let m_xfs = XfsMount::mount_retry(&v0, mp_xfs.clone(), Duration::from_secs(30))?;
            let stop = Arc::new(AtomicBool::new(false));
            let stop_bg = Arc::clone(&stop);
            let bg_xfs_dir = mp_xfs.clone();
            let rebuild_writer = std::thread::spawn(move || -> Result<u64> {
                let mut n = 0u64;
                while !stop_bg.load(Ordering::Relaxed) {
                    let name = format!("rebuild_xfs_{}.bin", n % 64);
                    let _ = write_committed_file(&bg_xfs_dir, &name, TX_FILE_BYTES)?;
                    n += 1;
                    std::thread::sleep(Duration::from_millis(20));
                }
                Ok(n)
            });

            let replace_res = (|| -> Result<CompletedJob> {
                admin_plan_exec(
                    &sock,
                    PlanAction::DiskReplace {
                        disk: "data-1".into(),
                        new_dev: spare0.display().to_string(),
                    },
                )?;
                wait_rpc_rebuild_done(&sock, Duration::from_secs(180))
            })();
            stop.store(true, Ordering::Relaxed);
            let writer_res = rebuild_writer
                .join()
                .map_err(|_| anyhow::anyhow!("rebuild XFS writer thread panicked"))?;
            let job = replace_res?;
            let iters = writer_res?;
            ensure!(
                iters > 0,
                "rebuild XFS writer completed 0 iterations during data-1 rebuild onto SPARE0"
            );
            log::info!(
                "rebuild XFS writer completed {iters} iterations cleanly during data-1 rebuild"
            );
            ensure!(job.ok(), "data-1 rebuild onto SPARE0 failed: {job:?}");
            m_xfs.unmount()?;
        }

        wait_status(
            &sock,
            "all members healthy after data-1 replace",
            Duration::from_secs(30),
            |i| {
                i.status
                    .members
                    .iter()
                    .all(|m| m.health == DiskHealth::Healthy && m.state == MemberState::Ok)
            },
        )?;

        // Replay the aborted ext4 journal on rebuilt `data-1` before `e2fsck -fn`
        // so all committed `live_ext4_*.bin` transactions are recovered cleanly.
        {
            let m_ext4_replay = mount(&v1, &mp_ext4)?;
            m_ext4_replay.unmount()?;
        }

        xfs_repair_check(&v0)?;
        e2fsck_check(&v1)?;
        verify_files_ro(&v0, &v1, scratch.path(), &xfs_expected, &ext4_expected)?;
        verify_assert_zero(&sock, "hotplug post-data1-replace")?;

        // ---- Phase 3: Live P0 cable yank & degraded writes -----------------
        let seqno_before = rpc_status(&sock)?.status.config_seqno;
        {
            let m_xfs = XfsMount::mount_retry(&v0, mp_xfs.clone(), Duration::from_secs(30))?;
            qmp_request(&serde_json::json!({
                "op": "device_del",
                "id": "hd2",
                "node": "d2",
            }))?;
            wait_path_exists(&p0, false, Duration::from_secs(30))?;

            for seq in 0..=3u64 {
                let name = format!("post_p0_yank_{seq}.bin");
                let sha = write_committed_file(&mp_xfs, &name, TX_FILE_BYTES)?;
                xfs_expected.push((name, sha));
            }

            wait_status(
                &sock,
                "parity-0 failed and config_seqno incremented",
                Duration::from_secs(30),
                |i| {
                    member_is(i, "parity-0", DiskHealth::Failed, MemberState::Failed)
                        && i.status.config_seqno > seqno_before
                },
            )?;
            m_xfs.unmount()?;
        }

        daemon.stop()?;
        wait_devices_gone(&dev_ids, Duration::from_secs(15));
        seqno_before
    };

    // ---- Phase 4: Stale P0 replug fencing (no --allow-degraded) & reattach -
    qmp_request(&serde_json::json!({
        "op": "device_add",
        "id": "hd2_stale",
        "node": "d2_stale",
        "disk": "disk2.img",
        "serial": SERIAL_P0_STALE,
    }))?;
    udev_settle()?;
    wait_path_exists(&scsi_by_id(SERIAL_P0_STALE), true, Duration::from_secs(30))?;

    let daemon = DaemonChild::spawn(DaemonOpts {
        var_dir: Some(&var_dir),
        ..DaemonOpts::new(&binary, HOTPLUG_POOL, &[], run_dir.path(), &host_dir, 2)
    })?;
    let sock = daemon.socket_path.clone().context("daemon socket_path")?;
    wait_for_ping(&sock, Duration::from_secs(30))?;
    let info = rpc_status(&sock)?;
    ensure!(
        member_is(&info, "parity-0", DiskHealth::Failed, MemberState::Failed)
            && info.status.config_seqno > seqno_before_p0,
        "stale P0 must remain Failed with config_seqno > {seqno_before_p0}: seqno={}, members={:?}",
        info.status.config_seqno,
        info.status.members,
    );
    let (v0, v1) = vdevs_from_status(&info)?;

    admin_plan_exec(
        &sock,
        PlanAction::DiskReattach {
            disk: "parity-0".into(),
        },
    )?;
    let job = wait_rpc_rebuild_done(&sock, Duration::from_secs(180))?;
    ensure!(job.ok(), "parity-0 reattach rebuild failed: {job:?}");
    wait_status(
        &sock,
        "all members healthy after parity-0 reattach",
        Duration::from_secs(30),
        |i| {
            i.status
                .members
                .iter()
                .all(|m| m.health == DiskHealth::Healthy && m.state == MemberState::Ok)
        },
    )?;

    xfs_repair_check(&v0)?;
    e2fsck_check(&v1)?;
    verify_files_ro(&v0, &v1, scratch.path(), &xfs_expected, &ext4_expected)?;
    verify_assert_zero(&sock, "hotplug post-p0-reattach")?;

    daemon.stop()?;
    Ok(())
}
