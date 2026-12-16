//! Pool discovery and assembly across [`MetadataMode::Gpt`] and
//! [`MetadataMode::External`]: probe member Partition 2 anchors (or resolve
//! host config in `External` mode), agree on the mirrored config document, and
//! classify each config member against the devices actually present.
//!
//! Monomorphized over [`DiskOpener<D>`] (zero `dyn Trait`):
//! - Online daemon boot uses [`UringOpener`], returning [`PoolAssembly<UringDev>`]
//!   with async futures parked on the coordinator's reactor ring.
//! - Offline administration (`ferraid_control::admin::pool_admin`) uses
//!   [`FileOpener`], returning [`PoolAssembly<FileDev>`] over synchronous
//!   locked files without duplicating discovery/mirroring logic.
//!
//! Start policy (enforced here so the coordinator can trust the result):
//!
//! - Every anchored member must belong to ONE array. Extraneous member paths
//!   (stale/ejected disks of this array) are warned about and excluded.
//! - By default (`allow_degraded == false`) any missing or failed DATA member
//!   (or missing `Ok` PARITY member) is a hard error pointing at
//!   `--allow-degraded`.
//! - With `allow_degraded == true`, a missing or failed member is held failed:
//!   a present-but-failed disk is attached held failed (for `reattach`), and an
//!   absent disk gets a sparse inert stand-in sized from its recorded geometry
//!   (when `create_standins == true`).
//! - A `state: failed` PARITY member may be absent even without
//!   `--allow-degraded` (it gets an inert stand-in until replaced).

use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::os::unix::fs::{FileTypeExt, MetadataExt};
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::sync::atomic::{AtomicU64, Ordering};

use anyhow::{Context, Result, bail};
use ferraid_core::blockdev::{BLOCK_ALIGN, BlockDev};
use ferraid_core::config_store::{AssembleReport, ConfigMirror, read_best};
use ferraid_core::dev_adapters::WindowedDev;
use ferraid_core::disk_ref::DiskRef;
use ferraid_core::file_dev::FileDev;
use ferraid_core::format::svp::PAGE_SIZE;
use ferraid_core::layout::align_up;
use ferraid_core::meta::{ArrayMeta, Guid, MemberMeta, MemberRole, MemberState, MetadataMode};
use ferraid_core::meta_region::{Anchor, MetaGeometry, probe_anchor};

use crate::disk::device::{
    DEFAULT_PARTTYPEUUID_DIR, DEFAULT_PARTUUID_DIR, DEFAULT_SCAN_DIR, DeviceKey, device_key_for,
    enumerate_child_partitions, lookup_kernel_partition_table, open_locked_ro, open_locked_rw,
    resolve_parent_dev_num,
};
use crate::disk::gpt::{
    FERRAID_META_TYPE_GUID, FERRAID_META_TYPE_GUID_BYTES, FERRAID_PARITY_TYPE_GUID, parse_gpt_guid,
    try_read_gpt_any_lbs, try_read_mbr_any_lbs,
};
use crate::disk::host_config::{
    PosixHostConfigStore, find_host_pool, host_pools_dir, host_stores_for_pool,
    matches_pool_selector, read_mirrors_conf, resolve_intent_log_dir, scan_host_configs,
    scan_host_configs_in_dirs,
};
use crate::disk::identity_bind::{
    self, CandidateDevice, MemberBinding, bind_array_members, format_candidate, guid_eq,
    opt_guid_eq,
};
use crate::disk::member_format::geometry_from_anchor;
use crate::io::backing_geometry;
use crate::io::uring_dev::{UringDev, UringReactor};

fn is_lock_contention(err: &anyhow::Error) -> bool {
    let msg = format!("{err:#}");
    msg.contains("locked by another running ferraid process")
}

/// A clonable byte-range descriptor on an open block device `D`, used to build
/// [`WindowedDev<D>`] views on demand without requiring `WindowedDev: Clone`.
#[derive(Clone)]
pub struct DeviceSlice<D> {
    pub dev: D,
    pub base: u64,
    pub len: u64,
}

/// Coordinator-thread `UringDev` slice alias.
pub type UringSlice = DeviceSlice<UringDev>;

impl<D> DeviceSlice<D> {
    /// Sub-slice `[base, base + len)` on `dev`.
    pub fn new(dev: D, base: u64, len: u64) -> Self {
        Self { dev, base, len }
    }
}

impl<D: BlockDev + Clone> DeviceSlice<D> {
    /// Whole-device slice `[0, dev.len_bytes())`.
    pub fn whole(dev: D) -> Self {
        let len = dev.len_bytes();
        Self { dev, base: 0, len }
    }

    /// Construct a [`WindowedDev<D>`] over `[self.base, self.base + self.len)`.
    pub fn to_window(&self) -> Result<WindowedDev<D>> {
        WindowedDev::new(self.dev.clone(), self.base, self.len).map_err(|e| {
            anyhow::anyhow!(
                "window slice [{}..{}): {e}",
                self.base,
                self.base.saturating_add(self.len)
            )
        })
    }
}

/// Monomorphized device-open and future-driving strategy for [`assemble_pool`].
/// Zero `dyn Trait` in core/datapath hot or assembly paths.
pub trait DiskOpener<D: BlockDev> {
    /// Open (or reuse cached) Partition 2 metadata container R/W with advisory lock.
    fn open_meta(&mut self, key: DeviceKey, path: &Path) -> Result<D>;
    /// Open (or reuse cached) member payload backing device.
    fn open_payload(&mut self, key: DeviceKey, path: &Path, external: bool) -> Result<D>;
    /// Materialize an inert zero-backed sparse stand-in device of at least `min_len` bytes.
    fn make_standin(&mut self, tag: &str, min_len: u64) -> Result<D>;
    /// Required IO alignment in bytes.
    fn io_align(dev: &D) -> u64;
    /// Optional `(st_dev, st_ino)` for self-exclusion during resume matching.
    fn dev_inode(dev: &D) -> Option<(u64, u64)>;
    /// Drive an async metadata future to completion on the opener's execution context.
    fn drive<T: 'static>(&self, fut: impl std::future::Future<Output = T> + 'static) -> Result<T>;
}

/// Online coordinator [`DiskOpener`] opening `UringDev`s on one io_uring reactor.
pub struct UringOpener {
    exe: Rc<smol::LocalExecutor<'static>>,
    reactor: Rc<UringReactor>,
    devs: BTreeMap<DeviceKey, UringDev>,
}

impl UringOpener {
    pub fn new(reactor: Rc<UringReactor>) -> Self {
        Self {
            exe: Rc::new(smol::LocalExecutor::new()),
            reactor,
            devs: BTreeMap::new(),
        }
    }

    fn open_cached(&mut self, key: DeviceKey, path: &Path) -> Result<UringDev> {
        if let Some(dev) = self.devs.get(&key) {
            return Ok(dev.clone());
        }
        let dev = UringDev::open(path, (*self.reactor).clone())?;
        self.devs.insert(key, dev.clone());
        Ok(dev)
    }
}

impl DiskOpener<UringDev> for UringOpener {
    fn open_meta(&mut self, key: DeviceKey, path: &Path) -> Result<UringDev> {
        self.open_cached(key, path)
    }

    fn open_payload(&mut self, key: DeviceKey, path: &Path, _external: bool) -> Result<UringDev> {
        self.open_cached(key, path)
    }

    fn make_standin(&mut self, tag: &str, min_len: u64) -> Result<UringDev> {
        let path = create_standin_file(tag, min_len)?;
        let dev = UringDev::open(&path, (*self.reactor).clone())
            .with_context(|| format!("open stand-in {}", path.display()))?;
        let _ = std::fs::remove_file(&path);
        Ok(dev)
    }

    fn io_align(dev: &UringDev) -> u64 {
        dev.io_align() as u64
    }

    fn dev_inode(dev: &UringDev) -> Option<(u64, u64)> {
        dev.dev_inode()
    }

    fn drive<T: 'static>(&self, fut: impl std::future::Future<Output = T> + 'static) -> Result<T> {
        crate::coordinator::drive_to_completion(&self.exe, self.reactor.as_ref(), fut)
    }
}

/// Offline CLI [`DiskOpener`] opening `FileDev`s with explicit advisory `flock`s
/// kept alive in [`Self::into_locks`].
#[derive(Default)]
pub struct FileOpener {
    devs: BTreeMap<(DeviceKey, bool), FileDev>,
    locks: Vec<File>,
}

impl FileOpener {
    pub fn new() -> Self {
        Self::default()
    }

    /// Consume the opener and return all held advisory `flock` file handles.
    pub fn into_locks(self) -> Vec<File> {
        self.locks
    }
}

impl DiskOpener<FileDev> for FileOpener {
    fn open_meta(&mut self, key: DeviceKey, path: &Path) -> Result<FileDev> {
        if let Some(dev) = self.devs.get(&(key, true)) {
            return Ok(dev.clone());
        }
        let lock = open_locked_rw(path)?;
        let dev = FileDev::open(path, true).with_context(|| format!("open {}", path.display()))?;
        self.locks.push(lock);
        self.devs.insert((key, true), dev.clone());
        Ok(dev)
    }

    fn open_payload(&mut self, key: DeviceKey, path: &Path, external: bool) -> Result<FileDev> {
        // Reuse an already-open RW whole-disk handle (e.g. `.img` GPT file).
        if let Some(dev) = self.devs.get(&(key, true)) {
            return Ok(dev.clone());
        }
        if let Some(dev) = self.devs.get(&(key, false)) {
            return Ok(dev.clone());
        }
        if external {
            let lock = open_locked_ro(path)?;
            self.locks.push(lock);
        }
        let dev = FileDev::open(path, false)
            .with_context(|| format!("open {} read-only", path.display()))?;
        self.devs.insert((key, false), dev.clone());
        Ok(dev)
    }

    fn make_standin(&mut self, tag: &str, min_len: u64) -> Result<FileDev> {
        let path = create_standin_file(tag, min_len)?;
        let dev = FileDev::open(&path, true)
            .with_context(|| format!("open stand-in {}", path.display()))?;
        let _ = std::fs::remove_file(&path);
        Ok(dev)
    }

    fn io_align(_dev: &FileDev) -> u64 {
        BLOCK_ALIGN as u64
    }

    fn dev_inode(_dev: &FileDev) -> Option<(u64, u64)> {
        None
    }

    fn drive<T: 'static>(&self, fut: impl std::future::Future<Output = T> + 'static) -> Result<T> {
        Ok(smol::block_on(fut))
    }
}

fn create_standin_file(tag: &str, min_len: u64) -> Result<PathBuf> {
    static STANDIN_SEQ: AtomicU64 = AtomicU64::new(0);
    let seq = STANDIN_SEQ.fetch_add(1, Ordering::Relaxed);
    let len = align_up(min_len.max(PAGE_SIZE as u64), PAGE_SIZE as u64);
    let path = std::env::temp_dir().join(format!(
        "ferraid-standin-{}-{}-{seq}.img",
        std::process::id(),
        tag
    ));
    let f = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(true)
        .open(&path)
        .with_context(|| format!("create stand-in {}", path.display()))?;
    f.set_len(len)
        .with_context(|| format!("size stand-in {}", path.display()))?;
    Ok(path)
}

/// Options governing [`assemble_pool`] and [`assemble_with_options`] across
/// [`MetadataMode::Gpt`] and [`MetadataMode::External`] pools.
#[derive(Debug, Clone)]
pub struct AssembleOptions {
    /// Permit degraded assembly when data or parity members are missing/failed.
    pub allow_degraded: bool,
    /// Strictly read-only assembly: skips config roll-forward writes so zero
    /// bytes are written to disks or host config.
    pub read_only: bool,
    /// Permit assembling a `PoolLocality::Foreign` pool without prior
    /// `ferraidd import <pool>`. Defaults to `false`.
    pub allow_foreign: bool,
    /// Optional pool name or 64-hex GUID hint used to resolve the pool from
    /// `HostConfigStore` (or filter multi-pool scans).
    pub pool_hint: Option<String>,
    /// Override base directory for `PosixHostConfigStore` (defaults to
    /// `host_config::host_pools_dir(None)`).
    pub host_config_dir: Option<PathBuf>,
    /// Extra secondary config mirror targets appended to `mirrors.conf`.
    pub extra_config_mirrors: Vec<PathBuf>,
    /// Override directory for external parity intent logs.
    pub intent_log_dir: Option<PathBuf>,
    /// Optional `ScanDirs` override used when `devices` is empty or to enrich
    /// block-device `part_uuid` / `gpt_type_guid`.
    pub scan_dirs: Option<ScanDirs>,
    /// When `true` and `devices` is empty, auto-scan `scan_dirs` (or
    /// `ScanDirs::default()`). Offline `pool_admin` sets this `false`.
    pub auto_scan_when_empty: bool,
    /// When `true`, synthesize inert sparse stand-in devices for absent
    /// members (needed by daemon coordinator; offline `pool_admin` sets `false`).
    pub create_standins: bool,
    /// When `true` and `pool_hint` is `Some`, verify even GPT-anchored assemblies
    /// match `pool_hint` via `matches_pool_selector`.
    pub require_pool_match: bool,
    /// When `true`, allow GPT Partition 2 replicas without a paired Partition 1
    /// payload device (sufficient for offline config/intent updates).
    pub allow_missing_payloads: bool,
    /// When `true`, tolerate partial/failed `External` identity binding errors
    /// (used by `rebind` before re-binding disks).
    pub allow_bind_errors: bool,
    /// When `true`, skip `ConfigMirror::roll_forward` inside [`finalize_assembly`]
    /// so the caller (e.g. coordinator boot) can drive
    /// [`ConfigMirror::roll_forward_reporting_failed`] and drop unreachable host
    /// peer replicas when survivors remain.
    pub defer_roll_forward: bool,
}

impl Default for AssembleOptions {
    fn default() -> Self {
        Self {
            allow_degraded: false,
            read_only: false,
            allow_foreign: false,
            pool_hint: None,
            host_config_dir: None,
            extra_config_mirrors: Vec::new(),
            intent_log_dir: None,
            scan_dirs: None,
            auto_scan_when_empty: true,
            create_standins: true,
            require_pool_match: false,
            allow_missing_payloads: false,
            allow_bind_errors: false,
            defer_roll_forward: false,
        }
    }
}

/// One assembled member slot across [`MetadataMode::Gpt`] and
/// [`MetadataMode::External`].
pub struct MemberDisk<D> {
    pub member: MemberMeta,
    /// Open backing device carrying this member's payload (data vdev or parity payload).
    pub dev: D,
    /// Byte offset inside `dev` where payload begins (`0` for kernel partitions
    /// / raw `External`, `p1_start + io_offset` for whole-disk GPT `.img` files,
    /// `io_offset` for raw offset adoption).
    pub payload_offset: u64,
    /// Logical payload length in bytes exposed to `ArrayCore`.
    pub payload_len: u64,
    /// On-disk Partition 2 metadata container slice and geometry when this
    /// member carries ferraid metadata (`Gpt`: Partition 2 on EVERY present
    /// member — data and parity alike; `External`: `None`).
    pub meta: Option<(DeviceSlice<D>, MetaGeometry)>,
    /// Backing payload device path (empty for stand-ins).
    pub path: PathBuf,
    /// Separate metadata partition path when Partition 2 is a distinct kernel
    /// partition node (e.g. `/dev/loopXp2`), `None` for whole-disk GPT or `External`.
    pub meta_path: Option<PathBuf>,
    /// True when `dev` is a sparse inert stand-in for an absent member.
    pub standin: bool,
    /// True when this member was `MemberState::Ok` in the adopted config but
    /// absent on disk (drives R/W degraded parity fencing vs `--read-only`
    /// zero-fence semantics in `coordinator::boot`).
    pub absent_ok: bool,
}

/// A matched in-flight `ReplacementMeta` spare discovered on boot, queued to
/// resume from `cursor_granule` via `ArrayCore::replace_disk_at_cursor` once
/// dirty-region recovery finishes.
#[derive(Debug, Clone)]
pub struct MatchedResumeSpare {
    pub member_name: String,
    pub dref: DiskRef,
    pub role: MemberRole,
    pub old_guid: Guid,
    pub spare_guid: Guid,
    pub cursor_granule: u64,
    pub spare_path: PathBuf,
}

/// Everything needed to run a pool online (`PoolAssembly<UringDev>`) or administer
/// it offline (`PoolAssembly<FileDev>`) in [`MetadataMode::Gpt`] or
/// [`MetadataMode::External`] using a single monomorphized
/// `ConfigMirror<WindowedDev<D>, PosixHostConfigStore>` (zero `dyn Trait`).
pub struct PoolAssembly<D: BlockDev> {
    pub meta: ArrayMeta,
    pub seqno: u64,
    pub assemble_report: AssembleReport,
    pub locality: PoolLocality,
    /// Data members in role-local config order (`DiskRef::Data(i)`).
    pub data: Vec<MemberDisk<D>>,
    /// Parity members in role-local config order (`DiskRef::Parity(j)`).
    pub parity: Vec<MemberDisk<D>>,
    /// Unified monomorphized config mirror (`Gpt` uses Partition 2 windows on
    /// ALL active members — data and parity alike — plus `Vec<PosixHostConfigStore>`;
    /// `External` uses `disks = []` + `Vec<PosixHostConfigStore>`).
    pub mirror: ConfigMirror<WindowedDev<D>, PosixHostConfigStore>,
    /// Disk GUIDs aligned 1:1 with `mirror`'s disk replicas (`Vec::new()` in `External` mode).
    pub mirror_guids: Vec<Guid>,
    /// Per-pool directories aligned 1:1 with `mirror.hosts()`.
    pub host_paths: Vec<PathBuf>,
    /// Resolved directory for external intent logs (`intent_p{j}.img`).
    pub intent_log_dir: Option<PathBuf>,
    /// Present replacement spare matching an in-flight `ReplacementMeta` entry
    /// (populated only in `Gpt` when `!opts.read_only` and `create_standins`).
    pub resume_rebuild: Option<MatchedResumeSpare>,
}

/// Candidate payload source produced by [`inspect_candidate_sources`].
pub struct CandidateSource {
    pub key: DeviceKey,
    pub cand: CandidateDevice,
    /// Byte offset inside `cand.path` where this candidate slice starts.
    pub slice_offset: u64,
    /// If this candidate is a whole-disk/regular file that has a GPT or MBR
    /// Partition 1, record `(p1_start, p1_len)` for whole-disk `External` mapping.
    pub gpt_p1: Option<(u64, u64)>,
}

/// Probed Partition 2 metadata replica produced by [`inspect_candidate_sources`].
pub struct AnchoredReplica {
    pub key: DeviceKey,
    pub path: PathBuf,
    pub anchor: Anchor,
    pub geom: MetaGeometry,
    pub meta_slice_off: u64,
    pub meta_slice_len: u64,
    /// Candidate snapshot representing the metadata partition (used by
    /// `pair_member_meta_partition` for both kernel Partition 2 nodes and
    /// whole-disk GPT Partition 2 slices).
    pub meta_cand: CandidateDevice,
}

/// Options controlling [`inspect_candidate_sources`].
#[derive(Debug, Clone, Default)]
pub struct InspectOptions {
    /// Skip unreadable, unstatable, unsupported, invalid-geometry, zero-size,
    /// or invalid-anchor-geometry paths instead of failing.
    pub skip_unreadable: bool,
    /// Optional udev directory overrides when auto-scanning or enriching block
    /// devices.
    pub scan_dirs: Option<ScanDirs>,
    /// When `true` and `devices` is empty, scan `scan_dirs` (or
    /// [`ScanDirs::default`]) for candidate devices.
    pub auto_scan_when_empty: bool,
    /// When `true`, collect `udev_map` when auto-scanning or when block devices
    /// are present; when `false` and a path is a block device, fetch GPT/MBR
    /// partition info via `lookup_kernel_partition_table` without scanning
    /// `/dev/disk/by-*`.
    pub use_udev_map_for_blocks: bool,
}

struct ProbedPathSet {
    sources: Vec<CandidateSource>,
    anchored: Vec<AnchoredReplica>,
    candidates: Vec<CandidateDevice>,
    configs: BTreeMap<Guid, (u64, ArrayMeta)>,
}

/// Unified udev-directory walker over `by_id`, `by_partuuid`, and
/// `by_parttypeuuid` (`ScanDirs`), deduplicated by [`DeviceKey`].
fn walk_udev_dirs(
    dirs: &ScanDirs,
    strict_by_id: bool,
    filter_parttype_guid: Option<&str>,
) -> Result<BTreeMap<DeviceKey, CandidateAcc>> {
    let mut accs: BTreeMap<DeviceKey, CandidateAcc> = BTreeMap::new();

    if let Some(ref by_id_dir) = dirs.by_id {
        match std::fs::read_dir(by_id_dir) {
            Ok(entries) => {
                for entry in entries.flatten() {
                    let _ = upsert_candidate_path(&mut accs, &entry.path());
                }
            }
            Err(e) if strict_by_id => {
                return Err(e).with_context(|| format!("scan directory {}", by_id_dir.display()));
            }
            Err(e) => log::debug!("scan: skipping by-id {}: {e}", by_id_dir.display()),
        }
    }

    if let Some(ref by_partuuid_dir) = dirs.by_partuuid {
        match std::fs::read_dir(by_partuuid_dir) {
            Ok(entries) => {
                for entry in entries.flatten() {
                    let name = entry.file_name().to_string_lossy().into_owned();
                    if let Some(acc) = upsert_candidate_path(&mut accs, &entry.path()) {
                        acc.part_uuid = Some(name.to_ascii_lowercase());
                    }
                }
            }
            Err(e) => {
                log::debug!(
                    "scan: skipping by-partuuid {}: {e}",
                    by_partuuid_dir.display()
                );
            }
        }
    }

    if let Some(ref by_parttypeuuid_dir) = dirs.by_parttypeuuid {
        collect_parttypeuuid_dir(by_parttypeuuid_dir, filter_parttype_guid, &mut accs);
    }

    Ok(accs)
}

fn expand_explicit_input_paths_with<M, P, C>(
    devices: &[PathBuf],
    mut inspect_meta: M,
    mut parent_of: P,
    mut child_parts: C,
) -> Vec<PathBuf>
where
    M: FnMut(&Path) -> Option<(DeviceKey, (u32, u32), bool)>,
    P: FnMut(u32, u32) -> Option<(u32, u32)>,
    C: FnMut(u32, u32) -> Vec<PathBuf>,
{
    let mut seen_keys: BTreeSet<DeviceKey> = BTreeSet::new();
    let mut seen_canon: BTreeSet<PathBuf> = BTreeSet::new();
    let mut input_paths: Vec<PathBuf> = Vec::new();
    let mut push_dedup = |path: PathBuf| -> Option<((u32, u32), bool)> {
        let canon = std::fs::canonicalize(&path).unwrap_or_else(|_| path.clone());
        let md_info = inspect_meta(&canon);
        let is_new = match md_info {
            Some((key, _, _)) => seen_keys.insert(key),
            None => seen_canon.insert(canon),
        };
        if is_new {
            input_paths.push(path);
        }
        md_info.map(|(_, dev_num, is_block)| (dev_num, is_block))
    };

    for path in devices {
        if let Some((dev_num, true)) = push_dedup(path.clone())
            && parent_of(dev_num.0, dev_num.1).is_none()
        {
            for child in child_parts(dev_num.0, dev_num.1) {
                let _ = push_dedup(child);
            }
        }
    }
    input_paths
}

/// Deduplicate explicit device arguments and expand any whole block device to
/// include its kernel child partitions so explicit `--device /dev/loopX` opens
/// and `flock`s the exact same partition nodes as udev auto-scan.
fn expand_explicit_input_paths(devices: &[PathBuf]) -> Vec<PathBuf> {
    expand_explicit_input_paths_with(
        devices,
        |canon| {
            std::fs::metadata(canon)
                .ok()
                .and_then(|md| device_key_for(&md))
        },
        resolve_parent_dev_num,
        enumerate_child_partitions,
    )
}

fn inspect_paths_core(
    devices: &[PathBuf],
    pre_udev: Option<BTreeMap<DeviceKey, CandidateAcc>>,
    opts: &InspectOptions,
    emit_virtual_slices: bool,
    read_configs: bool,
) -> Result<ProbedPathSet> {
    let from_pre_udev = pre_udev.is_some();
    let auto_scanned = !from_pre_udev && opts.auto_scan_when_empty && devices.is_empty();
    if !from_pre_udev && devices.is_empty() && !auto_scanned {
        return Ok(ProbedPathSet {
            sources: Vec::new(),
            anchored: Vec::new(),
            candidates: Vec::new(),
            configs: BTreeMap::new(),
        });
    }
    let skip_unreadable = opts.skip_unreadable;

    let udev_map: BTreeMap<DeviceKey, CandidateAcc> = if let Some(accs) = pre_udev {
        accs
    } else {
        let has_block = devices
            .iter()
            .any(|p| std::fs::metadata(p).is_ok_and(|m| m.file_type().is_block_device()));
        if auto_scanned || (opts.use_udev_map_for_blocks && (opts.scan_dirs.is_some() || has_block))
        {
            let dirs = opts.scan_dirs.clone().unwrap_or_default();
            walk_udev_dirs(&dirs, false, None)?
        } else {
            BTreeMap::new()
        }
    };

    let input_paths: Vec<PathBuf> = if from_pre_udev || auto_scanned {
        let mut seen_keys: BTreeSet<DeviceKey> = BTreeSet::new();
        let mut paths = Vec::new();
        for acc in udev_map.values() {
            let key = std::fs::metadata(&acc.path)
                .ok()
                .and_then(|m| device_key_for(&m))
                .map(|(k, _, _)| k)
                .unwrap_or(DeviceKey::File(0, 0));
            if seen_keys.insert(key) {
                paths.push(acc.path.clone());
            }
        }
        paths
    } else {
        expand_explicit_input_paths(devices)
    };

    // Collect real block parent_dev_nums whose kernel partition nodes are
    // already present in input so we never synthesize duplicate virtual GPT
    // slices or duplicate AnchoredReplicas for the parent whole disk.
    let mut parents_with_kernel_parts: BTreeSet<(u32, u32)> = BTreeSet::new();
    for path in &input_paths {
        if let Ok(canon) = std::fs::canonicalize(path)
            && let Ok(md) = std::fs::metadata(&canon)
            && let Some((_, dev_num, true)) = device_key_for(&md)
            && let Some(parent) = resolve_parent_dev_num(dev_num.0, dev_num.1)
        {
            parents_with_kernel_parts.insert(parent);
        }
    }

    let mut sources: Vec<CandidateSource> = Vec::new();
    let mut anchored: Vec<AnchoredReplica> = Vec::new();
    let mut candidates: Vec<CandidateDevice> = Vec::new();
    let mut configs: BTreeMap<Guid, (u64, ArrayMeta)> = BTreeMap::new();

    let log_skip = |msg: std::fmt::Arguments<'_>| {
        if auto_scanned || from_pre_udev {
            log::debug!("auto-scan: {msg}");
        } else {
            log::warn!("degraded probe: {msg}");
        }
    };

    for path in &input_paths {
        let canon = match std::fs::canonicalize(path) {
            Ok(c) => c,
            Err(e) if skip_unreadable => {
                log_skip(format_args!(
                    "skipping unreadable path {}: {e}",
                    path.display()
                ));
                continue;
            }
            Err(e) => return Err(e).with_context(|| format!("resolve {}", path.display())),
        };
        let file = match File::open(&canon) {
            Ok(f) => f,
            Err(e) if skip_unreadable => {
                log_skip(format_args!(
                    "skipping unreadable device {}: {e}",
                    canon.display()
                ));
                continue;
            }
            Err(e) => return Err(e).with_context(|| format!("open {}", canon.display())),
        };
        let md = match file.metadata() {
            Ok(md) => md,
            Err(e) if skip_unreadable => {
                log_skip(format_args!(
                    "skipping unstatable device {}: {e}",
                    canon.display()
                ));
                continue;
            }
            Err(e) => return Err(e).with_context(|| format!("stat {}", canon.display())),
        };
        let Some((key, dev_num, is_block)) = device_key_for(&md) else {
            if skip_unreadable {
                log_skip(format_args!(
                    "skipping unsupported device type {}",
                    canon.display()
                ));
                continue;
            }
            bail!(
                "unsupported device type {} (expected block device or regular file)",
                canon.display()
            );
        };
        let geo = match backing_geometry(&file) {
            Ok(g) => g,
            Err(e) if skip_unreadable => {
                log_skip(format_args!(
                    "skipping {} geometry error: {e:#}",
                    canon.display()
                ));
                continue;
            }
            Err(e) => return Err(e).with_context(|| format!("geometry {}", canon.display())),
        };
        if geo.size_bytes == 0 && skip_unreadable {
            log_skip(format_args!(
                "skipping zero-size device {}",
                canon.display()
            ));
            continue;
        }
        let dev_len = geo.size_bytes;
        let logical_bs = 1u64 << geo.logical_bs_shift;
        let parent_dev_num = if is_block {
            resolve_parent_dev_num(dev_num.0, dev_num.1)
        } else {
            None
        };

        let udev = udev_map.get(&key);
        let mut part_uuid = udev.and_then(|u| u.part_uuid.clone());
        let mut gpt_type_guid = udev.and_then(|u| u.gpt_type_guid.clone());
        let mut disk_guid: Option<String> = None;

        if is_block
            && let Some(parent) = parent_dev_num
            && (part_uuid.is_none() || gpt_type_guid.is_none())
            && let Some((pu, tg, dg)) = lookup_kernel_partition_table(dev_num.0, dev_num.1, parent)
        {
            if part_uuid.is_none() {
                part_uuid = Some(pu);
            }
            if gpt_type_guid.is_none() {
                gpt_type_guid = tg;
            }
            disk_guid = Some(dg);
        }

        let fdev = match FileDev::open(&canon, false) {
            Ok(d) => d,
            Err(e) if skip_unreadable => {
                log_skip(format_args!("skipping {}: {e}", canon.display()));
                continue;
            }
            Err(e) => return Err(e).with_context(|| format!("open {}", canon.display())),
        };

        // 1. Direct tail anchor check (kernel Partition 2 node).
        let direct_anchor = match smol::block_on(probe_anchor(&fdev)) {
            Ok(a) => a,
            Err(e) if skip_unreadable => {
                log_skip(format_args!(
                    "skipping {} after anchor IO error: {e}",
                    canon.display()
                ));
                continue;
            }
            Err(e) => bail!("probe {}: {e}", canon.display()),
        };

        if let Some(anchor) = direct_anchor {
            let geom = match geometry_from_anchor(fdev.len_bytes(), &anchor) {
                Ok(g) => g,
                Err(e) if skip_unreadable => {
                    log_skip(format_args!(
                        "skipping {} invalid anchor meta_len {}: {e}",
                        canon.display(),
                        anchor.meta_len
                    ));
                    continue;
                }
                Err(e) => {
                    bail!(
                        "{}: anchor meta_len {} invalid: {e}",
                        canon.display(),
                        anchor.meta_len
                    );
                }
            };
            if read_configs
                && let Ok(Some(doc)) =
                    smol::block_on(read_best(&fdev, &geom, Some(&anchor.array_guid)))
                && configs
                    .get(&anchor.array_guid)
                    .is_none_or(|(s, _)| doc.seqno > *s)
            {
                configs.insert(anchor.array_guid, (doc.seqno, doc.meta));
            }
            let cand = CandidateDevice {
                path: canon.clone(),
                dev_len_bytes: dev_len,
                dev_num,
                parent_dev_num,
                part_uuid,
                disk_guid,
                gpt_type_guid,
                anchor: Some(anchor),
            };
            candidates.push(cand.clone());
            anchored.push(AnchoredReplica {
                key,
                path: canon.clone(),
                anchor,
                geom,
                meta_slice_off: 0,
                meta_slice_len: fdev.len_bytes(),
                meta_cand: cand.clone(),
            });
            sources.push(CandidateSource {
                key,
                cand,
                slice_offset: 0,
                gpt_p1: None,
            });
            continue;
        }

        // 2. No direct anchor: check if this is a whole-disk / regular `.img`
        // carrying a valid UEFI GPT table.
        let gpt_opt = if parent_dev_num.is_none() {
            try_read_gpt_any_lbs(&file, dev_len, logical_bs, is_block)
        } else {
            None
        };

        if let Some(gpt) = gpt_opt {
            let disk_guid_str = gpt.disk_guid_str();
            let lbs = gpt.logical_bs;
            let has_kernel_children = is_block && parents_with_kernel_parts.contains(&dev_num);

            // 2a. Check for symmetric `MetadataMode::Gpt` Partition 2 inside
            // this GPT disk/image (when kernel partition children are not already
            // present in input). Also emit virtual non-meta partition slices so
            // `resolve_gpt_member` pairs Partition 1 via `pair_member_meta_partition`
            // identically to kernel partition nodes!
            let mut found_gpt_meta_anchor = false;
            let mut invalid_gpt_meta_anchor = false;
            if !has_kernel_children {
                for p2 in gpt.find_by_type(&FERRAID_META_TYPE_GUID_BYTES) {
                    let p2_start = p2.start_bytes(lbs);
                    let p2_len = p2.len_bytes(lbs);
                    let Some(p2_end) = p2_start.checked_add(p2_len) else {
                        continue;
                    };
                    if p2_end > fdev.len_bytes() {
                        continue;
                    }
                    let Ok(p2_win) = WindowedDev::new(&fdev, p2_start, p2_len) else {
                        continue;
                    };
                    if let Ok(Some(anchor)) = smol::block_on(probe_anchor(&p2_win)) {
                        let geom = match geometry_from_anchor(p2_len, &anchor) {
                            Ok(g) => g,
                            Err(e) if skip_unreadable => {
                                log_skip(format_args!(
                                    "skipping {} GPT part {} invalid anchor meta_len {}: {e}",
                                    canon.display(),
                                    p2.part_num,
                                    anchor.meta_len
                                ));
                                invalid_gpt_meta_anchor = true;
                                continue;
                            }
                            Err(e) => {
                                bail!(
                                    "{} GPT part {}: anchor meta_len {} invalid: {e}",
                                    canon.display(),
                                    p2.part_num,
                                    anchor.meta_len
                                );
                            }
                        };
                        if read_configs
                            && let Ok(Some(doc)) =
                                smol::block_on(read_best(&p2_win, &geom, Some(&anchor.array_guid)))
                            && configs
                                .get(&anchor.array_guid)
                                .is_none_or(|(s, _)| doc.seqno > *s)
                        {
                            configs.insert(anchor.array_guid, (doc.seqno, doc.meta));
                        }
                        let meta_cand = CandidateDevice {
                            path: canon.clone(),
                            dev_len_bytes: p2_len,
                            dev_num: (dev_num.0, dev_num.1.wrapping_add(p2.part_num)),
                            parent_dev_num: Some(dev_num),
                            part_uuid: Some(p2.part_uuid_str()),
                            disk_guid: Some(disk_guid_str.clone()),
                            gpt_type_guid: Some(FERRAID_META_TYPE_GUID.to_ascii_lowercase()),
                            anchor: Some(anchor),
                        };
                        anchored.push(AnchoredReplica {
                            key,
                            path: canon.clone(),
                            anchor,
                            geom,
                            meta_slice_off: p2_start,
                            meta_slice_len: p2_len,
                            meta_cand,
                        });
                        if !found_gpt_meta_anchor {
                            candidates.push(CandidateDevice {
                                path: canon.clone(),
                                dev_len_bytes: dev_len,
                                dev_num,
                                parent_dev_num,
                                part_uuid: part_uuid.clone(),
                                disk_guid: Some(disk_guid_str.clone()),
                                gpt_type_guid: gpt_type_guid.clone(),
                                anchor: Some(anchor),
                            });
                        }
                        found_gpt_meta_anchor = true;
                    }
                }
            }
            if found_gpt_meta_anchor {
                if emit_virtual_slices {
                    for part in &gpt.partitions {
                        if part.type_guid == FERRAID_META_TYPE_GUID_BYTES {
                            continue;
                        }
                        let p_start = part.start_bytes(lbs);
                        let p_len = part.len_bytes(lbs);
                        if p_start.checked_add(p_len).is_some_and(|e| e <= dev_len) {
                            sources.push(CandidateSource {
                                key,
                                cand: CandidateDevice {
                                    path: canon.clone(),
                                    dev_len_bytes: p_len,
                                    dev_num: (dev_num.0, dev_num.1.wrapping_add(part.part_num)),
                                    parent_dev_num: Some(dev_num),
                                    part_uuid: Some(part.part_uuid_str()),
                                    disk_guid: Some(disk_guid_str.clone()),
                                    gpt_type_guid: Some(part.type_guid_str()),
                                    anchor: None,
                                },
                                slice_offset: p_start,
                                gpt_p1: Some((p_start, p_len)),
                            });
                        }
                    }
                }
                continue;
            }
            if invalid_gpt_meta_anchor {
                continue;
            }

            // 2b. Non-anchored GPT disk/image (`External` mode or parent of kernel parts).
            let gpt_p1 = gpt
                .partition(1)
                .map(|p1| (p1.start_bytes(lbs), p1.len_bytes(lbs)));
            let whole_cand = CandidateDevice {
                path: canon.clone(),
                dev_len_bytes: dev_len,
                dev_num,
                parent_dev_num: None,
                part_uuid: None,
                disk_guid: Some(disk_guid_str.clone()),
                gpt_type_guid: None,
                anchor: None,
            };
            candidates.push(whole_cand.clone());
            sources.push(CandidateSource {
                key,
                cand: whole_cand,
                slice_offset: 0,
                gpt_p1,
            });
            if emit_virtual_slices && !has_kernel_children {
                for part in &gpt.partitions {
                    let p_start = part.start_bytes(lbs);
                    let p_len = part.len_bytes(lbs);
                    if p_start.checked_add(p_len).is_some_and(|e| e <= dev_len) {
                        sources.push(CandidateSource {
                            key,
                            cand: CandidateDevice {
                                path: canon.clone(),
                                dev_len_bytes: p_len,
                                dev_num: (dev_num.0, dev_num.1.wrapping_add(part.part_num)),
                                parent_dev_num: Some(dev_num),
                                part_uuid: Some(part.part_uuid_str()),
                                disk_guid: Some(disk_guid_str.clone()),
                                gpt_type_guid: Some(part.type_guid_str()),
                                anchor: None,
                            },
                            slice_offset: p_start,
                            gpt_p1: Some((p_start, p_len)),
                        });
                    }
                }
            }
            continue;
        }

        // 2c. Non-anchored signed MBR disk/image (`External` mode or parent of kernel parts).
        let mbr_opt = if parent_dev_num.is_none() {
            try_read_mbr_any_lbs(&file, dev_len, logical_bs, is_block)
        } else {
            None
        };

        if let Some(mbr) = mbr_opt {
            let disk_guid_str = mbr.disk_guid_str();
            let lbs = mbr.logical_bs;
            let has_kernel_children = is_block && parents_with_kernel_parts.contains(&dev_num);
            let p1_bounds = mbr
                .partition(1)
                .map(|p1| (p1.start_bytes(lbs), p1.len_bytes(lbs)))
                .filter(|&(s, l)| s.checked_add(l).is_some_and(|e| e <= dev_len));
            let whole_cand = CandidateDevice {
                path: canon.clone(),
                dev_len_bytes: dev_len,
                dev_num,
                parent_dev_num: None,
                part_uuid: None,
                disk_guid: Some(disk_guid_str.clone()),
                gpt_type_guid: None,
                anchor: None,
            };
            candidates.push(whole_cand.clone());
            sources.push(CandidateSource {
                key,
                cand: whole_cand,
                slice_offset: 0,
                gpt_p1: p1_bounds,
            });
            if emit_virtual_slices && !has_kernel_children {
                for part in &mbr.partitions {
                    let p_start = part.start_bytes(lbs);
                    let p_len = part.len_bytes(lbs);
                    if p_start.checked_add(p_len).is_some_and(|e| e <= dev_len) {
                        sources.push(CandidateSource {
                            key,
                            cand: CandidateDevice {
                                path: canon.clone(),
                                dev_len_bytes: p_len,
                                dev_num: (dev_num.0, dev_num.1.wrapping_add(part.part_num)),
                                parent_dev_num: Some(dev_num),
                                part_uuid: Some(mbr.part_uuid_str(part.part_num)),
                                disk_guid: Some(disk_guid_str.clone()),
                                gpt_type_guid: None,
                                anchor: None,
                            },
                            slice_offset: p_start,
                            gpt_p1: Some((p_start, p_len)),
                        });
                    }
                }
            }
            continue;
        }

        // 3. Plain unpartitioned device or non-anchored kernel partition node.
        let cand = CandidateDevice {
            path: canon,
            dev_len_bytes: dev_len,
            dev_num,
            parent_dev_num,
            part_uuid,
            disk_guid,
            gpt_type_guid,
            anchor: None,
        };
        candidates.push(cand.clone());
        sources.push(CandidateSource {
            key,
            cand,
            slice_offset: 0,
            gpt_p1: None,
        });
    }

    // Deduplicate anchored replicas by `disk_guid`, preferring direct kernel
    // Partition 2 nodes (`meta_slice_off == 0`) over whole-disk virtual slices.
    let mut deduped_anchored: Vec<AnchoredReplica> = Vec::with_capacity(anchored.len());
    let mut seen_disk_guids: BTreeMap<Guid, usize> = BTreeMap::new();
    for rep in anchored {
        if let Some(&idx) = seen_disk_guids.get(&rep.anchor.disk_guid) {
            if deduped_anchored[idx].meta_slice_off > 0 && rep.meta_slice_off == 0 {
                deduped_anchored[idx] = rep;
            }
        } else {
            seen_disk_guids.insert(rep.anchor.disk_guid, deduped_anchored.len());
            deduped_anchored.push(rep);
        }
    }

    Ok(ProbedPathSet {
        sources,
        anchored: deduped_anchored,
        candidates,
        configs,
    })
}

/// Strictly read-only inspection of `devices` (zero writes) producing candidate
/// payload sources (whole disks, kernel partitions, and virtual GPT slices)
/// and probed Partition 2 anchors (supporting both kernel Partition 2 nodes
/// and whole-disk/regular `.img` GPT disks for BOTH data and parity members).
pub fn inspect_candidate_sources(
    devices: &[PathBuf],
    opts: &InspectOptions,
) -> Result<(Vec<CandidateSource>, Vec<AnchoredReplica>)> {
    let probed = inspect_paths_core(devices, None, opts, true, false)?;
    Ok((probed.sources, probed.anchored))
}

#[cfg(test)]
fn inspect_devices_readonly(
    devices: &[PathBuf],
    opts: &AssembleOptions,
) -> Result<(Vec<CandidateSource>, Vec<AnchoredReplica>)> {
    let auto_scanned = opts.auto_scan_when_empty && devices.is_empty();
    inspect_candidate_sources(
        devices,
        &InspectOptions {
            skip_unreadable: opts.allow_degraded || auto_scanned,
            scan_dirs: opts.scan_dirs.clone(),
            auto_scan_when_empty: opts.auto_scan_when_empty,
            use_udev_map_for_blocks: true,
        },
    )
}

fn find_source_for_binding<'a>(
    sources: &'a [CandidateSource],
    binding: &MemberBinding,
) -> Result<&'a CandidateSource> {
    sources
        .iter()
        .find(|s| {
            s.cand.dev_num == binding.candidate.dev_num && s.cand.path == binding.candidate.path
        })
        .ok_or_else(|| {
            anyhow::anyhow!(
                "bound device {} for member {} missing from candidate source list",
                binding.candidate.path.display(),
                binding.member_name
            )
        })
}

fn select_host_config<'a>(
    host_configs: &'a [(PathBuf, ferraid_core::config_store::ConfigEnvelope)],
    pool_hint: Option<&str>,
    all_cands: &[CandidateDevice],
) -> Result<&'a ferraid_core::config_store::ConfigEnvelope> {
    if host_configs.is_empty() {
        bail!("no ferraid anchors found on devices and no local host pool configs exist");
    }
    if let Some(hint) = pool_hint {
        return find_host_pool(host_configs, hint)?.ok_or_else(|| {
            let available: Vec<String> = host_configs
                .iter()
                .map(|(_, e)| {
                    format!(
                        "{} ({}…)",
                        e.meta.array_name,
                        &e.meta.array_guid.to_hex()[..12]
                    )
                })
                .collect();
            anyhow::anyhow!(
                "no local host pool named '{hint}'; available: {}",
                available.join(", ")
            )
        });
    }
    if host_configs.len() == 1 {
        return Ok(&host_configs[0].1);
    }

    let mut matching: Vec<&ferraid_core::config_store::ConfigEnvelope> = Vec::new();
    for (_, env) in host_configs {
        if env.meta.metadata_mode != MetadataMode::External {
            continue;
        }
        let res = bind_array_members(&env.meta, all_cands);
        if res.is_ok() && !res.bindings.is_empty() {
            matching.push(env);
        }
    }
    match matching.len() {
        1 => Ok(matching[0]),
        _ => {
            let available: Vec<String> = host_configs
                .iter()
                .map(|(_, e)| {
                    format!(
                        "{} ({}…)",
                        e.meta.array_name,
                        &e.meta.array_guid.to_hex()[..12]
                    )
                })
                .collect();
            bail!(
                "multiple local host pool configs exist ({}); specify pool name or GUID",
                available.join(", ")
            )
        }
    }
}

fn payload_window_for_source(
    src: &CandidateSource,
    m: &MemberMeta,
    dev_len: u64,
) -> Result<(u64, u64)> {
    let usable = m.effective_usable();
    let offset = if src.slice_offset > 0 {
        src.slice_offset
            .checked_add(m.io_offset)
            .ok_or_else(|| anyhow::anyhow!("member {} payload offset overflow", m.name))?
    } else if m.io_offset > 0 {
        m.io_offset
    } else if let Some((p1_start, p1_len)) = src.gpt_p1
        && p1_len >= usable
        && m.identity.as_ref().is_some_and(|id| id.disk_guid.is_some())
    {
        p1_start
    } else {
        0
    };
    let end = offset
        .checked_add(usable)
        .ok_or_else(|| anyhow::anyhow!("member {} payload range overflow", m.name))?;
    anyhow::ensure!(
        end <= dev_len,
        "member {} ({}) backing device {} too small: need [{}..{}), have {} bytes",
        m.name,
        m.guid,
        src.cand.path.display(),
        offset,
        end,
        dev_len
    );
    Ok((offset, usable))
}

fn format_bind_errors(errors: &[identity_bind::BindError]) -> String {
    errors
        .iter()
        .map(ToString::to_string)
        .collect::<Vec<_>>()
        .join("; ")
}

fn zero_write_report(seqno: u64) -> AssembleReport {
    AssembleReport {
        adopted_seqno: seqno,
        repropagated: Vec::new(),
        torn_adopted: false,
        hosts_repropagated: Vec::new(),
        tentative_discarded: false,
        tentative_rolled_forward: false,
    }
}

/// Online pool assembly returning [`PoolAssembly<UringDev>`] on `reactor`.
pub fn assemble_with_options(
    devices: &[PathBuf],
    opts: &AssembleOptions,
    reactor: &Rc<UringReactor>,
) -> Result<PoolAssembly<UringDev>> {
    let mut opener = UringOpener::new(reactor.clone());
    assemble_pool(devices, opts, &mut opener)
}

/// Monomorphized mode-aware pool assembly across [`MetadataMode::Gpt`] and
/// [`MetadataMode::External`] parameterized over [`DiskOpener<D>`] (zero `dyn Trait`).
pub fn assemble_pool<D, O>(
    devices: &[PathBuf],
    opts: &AssembleOptions,
    opener: &mut O,
) -> Result<PoolAssembly<D>>
where
    D: BlockDev + Clone + 'static,
    O: DiskOpener<D>,
{
    let auto_scanned = opts.auto_scan_when_empty && devices.is_empty();
    let probed = inspect_candidate_sources(
        devices,
        &InspectOptions {
            skip_unreadable: opts.allow_degraded || auto_scanned,
            scan_dirs: opts.scan_dirs.clone(),
            auto_scan_when_empty: opts.auto_scan_when_empty,
            use_udev_map_for_blocks: true,
        },
    )?;
    let sources = probed.0;
    let mut anchored = probed.1;

    // Fast-path fallback when zero explicit devices were passed and auto-scan
    // is disabled (e.g. offline `pool_admin` invoked with pool name only).
    if devices.is_empty()
        && !opts.auto_scan_when_empty
        && let Some(ref hint) = opts.pool_hint
    {
        let host_base = host_pools_dir(opts.host_config_dir.as_deref());
        let host_configs = scan_host_configs(&host_base);
        if let Ok(Some(env)) = find_host_pool(&host_configs, hint)
            && env.meta.metadata_mode == MetadataMode::Gpt
        {
            let target_guid = env.meta.array_guid;
            let ptype_dir = Path::new(DEFAULT_PARTTYPEUUID_DIR);
            if ptype_dir.is_dir()
                && let Ok(cands) = scan_gpt_meta_fast_path(ptype_dir)
            {
                let p2_paths: Vec<PathBuf> = cands
                    .into_iter()
                    .filter(|c| c.anchor.is_some_and(|a| a.array_guid == target_guid))
                    .map(|c| c.path)
                    .collect();
                if !p2_paths.is_empty()
                    && let Ok((_, found_anc)) = inspect_candidate_sources(
                        &p2_paths,
                        &InspectOptions {
                            skip_unreadable: true,
                            scan_dirs: None,
                            auto_scan_when_empty: false,
                            use_udev_map_for_blocks: false,
                        },
                    )
                {
                    anchored = found_anc;
                }
            }
        }
    }

    if !anchored.is_empty() {
        let filtered_anchored = if let Some(ref hint) = opts.pool_hint {
            let distinct: BTreeSet<Guid> = anchored.iter().map(|a| a.anchor.array_guid).collect();
            if distinct.len() > 1 {
                let host_base = host_pools_dir(opts.host_config_dir.as_deref());
                let host_configs = scan_host_configs(&host_base);
                let target_guid = host_configs
                    .iter()
                    .find(|(_, env)| {
                        matches_pool_selector(hint, &env.meta.array_name, &env.meta.array_guid)
                    })
                    .map(|(_, env)| env.meta.array_guid);
                if let Some(g) = target_guid {
                    anchored
                        .into_iter()
                        .filter(|a| a.anchor.array_guid == g)
                        .collect()
                } else {
                    anchored
                }
            } else {
                anchored
            }
        } else {
            anchored
        };

        if !filtered_anchored.is_empty() {
            let array_guid = filtered_anchored[0].anchor.array_guid;
            if let Some(other) = filtered_anchored
                .iter()
                .find(|a| a.anchor.array_guid != array_guid)
            {
                let mut groups: BTreeMap<Guid, Vec<&Path>> = BTreeMap::new();
                for a in &filtered_anchored {
                    groups.entry(a.anchor.array_guid).or_default().push(&a.path);
                }
                let mut msg = format!(
                    "the given devices belong to different arrays ({} carries {}):",
                    other.path.display(),
                    other.anchor.array_guid
                );
                for (g, paths) in &groups {
                    msg.push_str(&format!(
                        "\n  array {g}: {}",
                        paths
                            .iter()
                            .map(|p| p.display().to_string())
                            .collect::<Vec<_>>()
                            .join(", ")
                    ));
                }
                bail!("{msg}");
            }
            return assemble_gpt(array_guid, sources, filtered_anchored, opts, opener);
        }
    }

    // Zero on-disk anchors: resolve pool from PosixHostConfigStore peers (`External` mode).
    let host_base = host_pools_dir(opts.host_config_dir.as_deref());
    let mut scan_dirs = vec![host_base.clone()];
    for dir in &opts.extra_config_mirrors {
        if !scan_dirs.contains(dir) {
            scan_dirs.push(dir.clone());
        }
    }
    if let Ok(entries) = std::fs::read_dir(&host_base) {
        for entry in entries.flatten() {
            if entry.path().is_dir()
                && let Ok(conf_dirs) = read_mirrors_conf(&entry.path())
            {
                for dir in conf_dirs {
                    if !scan_dirs.contains(&dir) {
                        scan_dirs.push(dir);
                    }
                }
            }
        }
    }
    let host_configs = scan_host_configs_in_dirs(&scan_dirs);
    let all_cands: Vec<CandidateDevice> = sources.iter().map(|s| s.cand.clone()).collect();
    let chosen_env = select_host_config(&host_configs, opts.pool_hint.as_deref(), &all_cands)?;
    let array_guid = chosen_env.meta.array_guid;
    anyhow::ensure!(
        chosen_env.meta.metadata_mode == MetadataMode::External,
        "pool '{}' ({}) uses GPT metadata mode and requires at least one present member disk \
         carrying a valid ferraid Partition 2 metadata container",
        chosen_env.meta.array_name,
        array_guid
    );

    let host_stores = host_stores_for_pool(
        opts.host_config_dir.as_deref(),
        array_guid,
        &opts.extra_config_mirrors,
    )?;
    let host_paths: Vec<PathBuf> = host_stores
        .iter()
        .map(|s| s.pool_dir().to_path_buf())
        .collect();
    let intent_log_dir = resolve_intent_log_dir(
        MetadataMode::External,
        host_stores[0].pool_dir(),
        opts.intent_log_dir.as_deref(),
    )?;

    let mirror = opener
        .drive(async move {
            ConfigMirror::read_agree(
                Vec::<(WindowedDev<D>, MetaGeometry)>::new(),
                host_stores,
                Some(&array_guid),
            )
            .await
        })?
        .map_err(|e| anyhow::anyhow!("assemble External config: {e}"))?;
    let meta = mirror.current();
    anyhow::ensure!(
        meta.metadata_mode == MetadataMode::External,
        "expected MetadataMode::External, found {:?}",
        meta.metadata_mode
    );

    let bind_res = bind_array_members(&meta, &all_cands);
    if !bind_res.is_ok() && !opts.allow_bind_errors {
        bail!(
            "member identity binding failed for External pool '{}': {}",
            meta.array_name,
            format_bind_errors(&bind_res.errors)
        );
    }

    let mut present: BTreeMap<Guid, ResolvedDisk<D>> = BTreeMap::new();
    for m in meta
        .members_of(MemberRole::Data)
        .chain(meta.members_of(MemberRole::Parity))
    {
        if let Some(b) = bind_res.binding_for(m.guid) {
            let src = find_source_for_binding(&sources, b)?;
            let dev = opener.open_payload(src.key, &src.cand.path, true)?;
            let (payload_offset, payload_len) = payload_window_for_source(src, m, dev.len_bytes())?;
            present.insert(
                m.guid,
                ResolvedDisk {
                    dev,
                    payload_offset,
                    payload_len,
                    meta: None,
                    path: src.cand.path.clone(),
                    meta_path: None,
                },
            );
        }
    }

    finalize_assembly(
        meta,
        PoolLocality::Local,
        mirror,
        Vec::new(),
        host_paths,
        present,
        intent_log_dir,
        None,
        opts,
        opener,
    )
}

struct ResolvedDisk<D> {
    dev: D,
    payload_offset: u64,
    payload_len: u64,
    meta: Option<(DeviceSlice<D>, MetaGeometry)>,
    path: PathBuf,
    meta_path: Option<PathBuf>,
}

/// Match a `MetadataMode::Gpt` dedicated Partition 2 (`FERRAID_META_TYPE_GUID`)
/// to its sibling payload Partition 1 on the same parent whole disk
/// (`parent_dev_num`), for EITHER `MemberRole::Data` or `MemberRole::Parity`.
///
/// External repartitioning & growth of Partition 1 are allowed: `member.identity.part_uuid`
/// is used only to disambiguate when `siblings.len() > 1` on a data disk, while
/// the shrink-only check (`payload.dev_len_bytes >= required_bytes`) remains enforced.
pub fn pair_member_meta_partition(
    candidates: &[CandidateDevice],
    meta_cand: &CandidateDevice,
    member: &MemberMeta,
) -> anyhow::Result<CandidateDevice> {
    let is_meta_type = meta_cand
        .gpt_type_guid
        .as_deref()
        .is_some_and(|g| guid_eq(g, FERRAID_META_TYPE_GUID));
    if !is_meta_type {
        anyhow::bail!(
            "invalid GPT Partition 2 {}: expected GPT type GUID {}, found {:?}",
            meta_cand.path.display(),
            FERRAID_META_TYPE_GUID,
            meta_cand.gpt_type_guid
        );
    }
    let Some(parent) = meta_cand.parent_dev_num else {
        anyhow::bail!(
            "invalid GPT Partition 2 {}: metadata partition has no parent whole-disk (major, minor)",
            meta_cand.path.display()
        );
    };

    let mut siblings: Vec<&CandidateDevice> = candidates
        .iter()
        .filter(|c| {
            if c.dev_num == meta_cand.dev_num || c.parent_dev_num != Some(parent) {
                return false;
            }
            match member.role {
                MemberRole::Parity => c
                    .gpt_type_guid
                    .as_deref()
                    .is_some_and(|g| guid_eq(g, FERRAID_PARITY_TYPE_GUID)),
                MemberRole::Data => !c.gpt_type_guid.as_deref().is_some_and(|g| {
                    guid_eq(g, FERRAID_META_TYPE_GUID) || guid_eq(g, FERRAID_PARITY_TYPE_GUID)
                }),
            }
        })
        .collect();

    if member.role == MemberRole::Data
        && siblings.len() > 1
        && let Some(expected_uuid) = member
            .identity
            .as_ref()
            .and_then(|id| id.part_uuid.as_deref())
    {
        let exact: Vec<&CandidateDevice> = siblings
            .iter()
            .copied()
            .filter(|c| opt_guid_eq(Some(expected_uuid), c.part_uuid.as_deref()))
            .collect();
        if !exact.is_empty() {
            siblings = exact;
        }
    }

    let role_label = match member.role {
        MemberRole::Data => "data",
        MemberRole::Parity => "parity",
    };
    let part_desc = match member.role {
        MemberRole::Data => "data",
        MemberRole::Parity => "FERRAID_PARITY_TYPE_GUID",
    };

    let payload = match siblings.len() {
        0 => {
            anyhow::bail!(
                "{role_label} member '{}' ({}) Partition 2 ({}) has no sibling \
                 {part_desc} Partition 1 on parent {}:{}",
                member.name,
                member.guid,
                meta_cand.path.display(),
                parent.0,
                parent.1
            );
        }
        1 => siblings[0],
        _ => {
            let cands = siblings
                .iter()
                .copied()
                .map(format_candidate)
                .collect::<Vec<_>>()
                .join(", ");
            anyhow::bail!(
                "{role_label} member '{}' ({}) Partition 2 ({}) has {} sibling \
                 {part_desc} partitions on the same parent: [{}]",
                member.name,
                member.guid,
                meta_cand.path.display(),
                siblings.len(),
                cands
            );
        }
    };

    // Shrink-only byte-size gate against `io_offset + usable_bytes`.
    let (required_bytes, end_overflow) =
        member.io_offset.overflowing_add(member.effective_usable());
    if end_overflow || payload.dev_len_bytes < required_bytes {
        let required_bytes = if end_overflow {
            u64::MAX
        } else {
            required_bytes
        };
        anyhow::bail!(
            "{role_label} member '{}' ({}) sibling Partition 1 ({}) is too small: \
             need {} bytes, found {} bytes",
            member.name,
            member.guid,
            payload.path.display(),
            required_bytes,
            payload.dev_len_bytes
        );
    }

    Ok(payload.clone())
}

fn resolve_gpt_member<D: BlockDev + Clone, O: DiskOpener<D>>(
    m: &MemberMeta,
    rep: &AnchoredReplica,
    meta_slice: &DeviceSlice<D>,
    sources: &[CandidateSource],
    all_cands: &[CandidateDevice],
    allow_missing_payloads: bool,
    opener: &mut O,
) -> Result<ResolvedDisk<D>> {
    match pair_member_meta_partition(all_cands, &rep.meta_cand, m) {
        Ok(p1_cand) => {
            let p1_src = sources
                .iter()
                .find(|s| s.cand.dev_num == p1_cand.dev_num && s.cand.path == p1_cand.path)
                .ok_or_else(|| {
                    anyhow::anyhow!(
                        "paired Partition 1 {} for member '{}' missing from source list",
                        p1_cand.path.display(),
                        m.name
                    )
                })?;
            let payload_dev = opener.open_payload(p1_src.key, &p1_src.cand.path, false)?;
            let (payload_off, payload_len) =
                payload_window_for_source(p1_src, m, payload_dev.len_bytes())?;
            let meta_path =
                (rep.meta_slice_off == 0 && p1_src.key != rep.key).then(|| rep.path.clone());
            Ok(ResolvedDisk {
                dev: payload_dev,
                payload_offset: payload_off,
                payload_len,
                meta: Some((meta_slice.clone(), rep.geom)),
                path: p1_src.cand.path.clone(),
                meta_path,
            })
        }
        Err(_) if allow_missing_payloads => Ok(ResolvedDisk {
            dev: meta_slice.dev.clone(),
            payload_offset: 0,
            payload_len: m.effective_usable(),
            meta: Some((meta_slice.clone(), rep.geom)),
            path: rep.path.clone(),
            meta_path: (rep.meta_slice_off == 0).then(|| rep.path.clone()),
        }),
        Err(e) => Err(e),
    }
}

fn assemble_gpt<D, O>(
    array_guid: Guid,
    sources: Vec<CandidateSource>,
    anchored: Vec<AnchoredReplica>,
    opts: &AssembleOptions,
    opener: &mut O,
) -> Result<PoolAssembly<D>>
where
    D: BlockDev + Clone + 'static,
    O: DiskOpener<D>,
{
    let host_base = host_pools_dir(opts.host_config_dir.as_deref());
    let locality = classify_pool_locality(array_guid, &host_base);

    let mut opened_meta: Vec<(AnchoredReplica, DeviceSlice<D>)> =
        Vec::with_capacity(anchored.len());
    for rep in anchored {
        match opener.open_meta(rep.key, &rep.path) {
            Ok(dev) => {
                let slice = DeviceSlice::new(dev, rep.meta_slice_off, rep.meta_slice_len);
                opened_meta.push((rep, slice));
            }
            Err(e) if opts.allow_degraded && !is_lock_contention(&e) => {
                log::warn!(
                    "degraded probe: skipping unreadable GPT Partition 2 {}: {e:#}",
                    rep.path.display()
                );
            }
            Err(e) => return Err(e),
        }
    }
    anyhow::ensure!(
        !opened_meta.is_empty(),
        "no readable GPT metadata partitions found"
    );

    let host_stores = if locality == PoolLocality::Local || opts.allow_foreign {
        host_stores_for_pool(
            opts.host_config_dir.as_deref(),
            array_guid,
            &opts.extra_config_mirrors,
        )?
    } else {
        Vec::new()
    };
    let host_paths: Vec<PathBuf> = host_stores
        .iter()
        .map(|s| s.pool_dir().to_path_buf())
        .collect();

    let mut mirror_input: Vec<(WindowedDev<D>, MetaGeometry)> =
        Vec::with_capacity(opened_meta.len());
    for (rep, slice) in &opened_meta {
        mirror_input.push((slice.to_window()?, rep.geom));
    }
    let mut mirror = opener
        .drive(async move {
            ConfigMirror::read_agree(mirror_input, host_stores, Some(&array_guid)).await
        })?
        .map_err(|e| anyhow::anyhow!("assemble GPT config: {e}"))?;
    let meta = mirror.current();

    if opts.require_pool_match
        && let Some(ref hint) = opts.pool_hint
        && !matches_pool_selector(hint, &meta.array_name, &meta.array_guid)
    {
        bail!(
            "the given devices belong to pool '{}', not '{hint}'",
            meta.array_name
        );
    }

    if locality == PoolLocality::Foreign && !opts.allow_foreign {
        bail!(
            "pool '{}' ({}) is FOREIGN (no local host config in {}); \
             run `ferraidd import {}` to import it before starting",
            meta.array_name,
            array_guid,
            host_base.display(),
            meta.array_name
        );
    }

    anyhow::ensure!(
        meta.metadata_mode == MetadataMode::Gpt,
        "expected MetadataMode::Gpt for Partition 2 anchors, found {:?}",
        meta.metadata_mode
    );

    let all_cands: Vec<CandidateDevice> = sources.iter().map(|s| s.cand.clone()).collect();
    let by_meta_guid: BTreeMap<Guid, usize> = opened_meta
        .iter()
        .enumerate()
        .map(|(i, (r, _))| (r.anchor.disk_guid, i))
        .collect();

    for (r, _) in &opened_meta {
        if let Some(m) = meta.member(r.anchor.disk_guid)
            && m.role != r.anchor.role
        {
            log::warn!(
                "{}: anchor role hint {:?} disagrees with config role {:?} for member {}; \
                 trusting the config",
                r.path.display(),
                r.anchor.role,
                m.role,
                m.name
            );
        }
        let g = r.anchor.disk_guid;
        let known =
            meta.member(g).is_some() || meta.replacements.iter().any(|x| x.old == g || x.new == g);
        if !known {
            log::warn!(
                "{}: carries this array's anchor but is not in config (stale/ejected?) — excluding",
                r.path.display()
            );
        }
    }

    let mut present: BTreeMap<Guid, ResolvedDisk<D>> = BTreeMap::new();
    for m in meta
        .members_of(MemberRole::Data)
        .chain(meta.members_of(MemberRole::Parity))
    {
        if let Some(&idx) = by_meta_guid.get(&m.guid) {
            let (rep, meta_slice) = &opened_meta[idx];
            let rd = resolve_gpt_member(
                m,
                rep,
                meta_slice,
                &sources,
                &all_cands,
                opts.allow_missing_payloads,
                opener,
            )?;
            present.insert(m.guid, rd);
        }
    }

    // Narrow ConfigMirror to ALL `MemberState::Ok` present Partition 2 replicas
    // (BOTH data AND parity!).
    let active_guids: BTreeSet<Guid> = meta
        .members
        .iter()
        .filter(|m| m.state == MemberState::Ok && present.contains_key(&m.guid))
        .map(|m| m.guid)
        .collect();
    let mirror_guids: Vec<Guid> = opened_meta
        .iter()
        .filter(|(rep, _)| active_guids.contains(&rep.anchor.disk_guid))
        .map(|(rep, _)| rep.anchor.disk_guid)
        .collect();
    mirror.retain_disks(|i| active_guids.contains(&opened_meta[i].0.anchor.disk_guid));
    debug_assert_eq!(mirror.disk_count(), mirror_guids.len());
    anyhow::ensure!(
        !active_guids.is_empty() || mirror.host_count() > 0,
        "no active config replicas remain for pool '{}'",
        meta.array_name
    );

    let intent_log_dir = if let Some(host) = mirror.hosts().next() {
        resolve_intent_log_dir(
            MetadataMode::Gpt,
            host.pool_dir(),
            opts.intent_log_dir.as_deref(),
        )?
    } else {
        opts.intent_log_dir.clone()
    };

    let resume_spare_ctx =
        if !opts.read_only && opts.create_standins && !meta.replacements.is_empty() {
            Some(ResumeContext {
                opened_meta,
                by_meta_guid,
                sources,
            })
        } else {
            drop(opened_meta);
            None
        };

    finalize_assembly(
        meta,
        locality,
        mirror,
        mirror_guids,
        host_paths,
        present,
        intent_log_dir,
        resume_spare_ctx,
        opts,
        opener,
    )
}

struct ResumeContext<D> {
    opened_meta: Vec<(AnchoredReplica, DeviceSlice<D>)>,
    by_meta_guid: BTreeMap<Guid, usize>,
    sources: Vec<CandidateSource>,
}

#[allow(clippy::too_many_arguments)]
fn finalize_assembly<D, O>(
    meta: ArrayMeta,
    locality: PoolLocality,
    mirror: ConfigMirror<WindowedDev<D>, PosixHostConfigStore>,
    mirror_guids: Vec<Guid>,
    host_paths: Vec<PathBuf>,
    mut present: BTreeMap<Guid, ResolvedDisk<D>>,
    intent_log_dir: Option<PathBuf>,
    resume_ctx: Option<ResumeContext<D>>,
    opts: &AssembleOptions,
    opener: &mut O,
) -> Result<PoolAssembly<D>>
where
    D: BlockDev + Clone + 'static,
    O: DiskOpener<D>,
{
    let seqno = mirror.seqno();

    let mut data: Vec<MemberDisk<D>> = Vec::new();
    for m in meta.members_of(MemberRole::Data) {
        match (m.state, present.remove(&m.guid)) {
            (MemberState::Ok, Some(rd)) => {
                data.push(MemberDisk {
                    member: m.clone(),
                    dev: rd.dev,
                    payload_offset: rd.payload_offset,
                    payload_len: rd.payload_len,
                    meta: rd.meta,
                    path: rd.path,
                    meta_path: rd.meta_path,
                    standin: false,
                    absent_ok: false,
                });
            }
            (MemberState::Failed, Some(rd)) if opts.allow_degraded => {
                log::warn!(
                    "data member {} ({}) is marked failed; attaching it held failed \
                     (reads reconstruct via parity) — `replace`/`reattach` it to restore redundancy",
                    m.name,
                    m.guid
                );
                data.push(MemberDisk {
                    member: m.clone(),
                    dev: rd.dev,
                    payload_offset: rd.payload_offset,
                    payload_len: rd.payload_len,
                    meta: rd.meta,
                    path: rd.path,
                    meta_path: rd.meta_path,
                    standin: false,
                    absent_ok: false,
                });
            }
            (_, None) if !opts.create_standins => {}
            (_, None) if opts.allow_degraded => {
                let len = m.effective_usable();
                let dev = opener.make_standin(&format!("data-{}", m.name), len)?;
                log::warn!(
                    "data member {} ({}) is absent; attaching an inert stand-in held failed",
                    m.name,
                    m.guid
                );
                data.push(MemberDisk {
                    member: m.clone(),
                    dev,
                    payload_offset: 0,
                    payload_len: len,
                    meta: None,
                    path: PathBuf::new(),
                    meta_path: None,
                    standin: true,
                    absent_ok: m.state == MemberState::Ok,
                });
            }
            (MemberState::Failed, _) => bail!(
                "data member {} ({}) is marked failed; re-run with --allow-degraded",
                m.name,
                m.guid
            ),
            (MemberState::Ok, None) => bail!(
                "data member {} ({}) is missing; re-run with --allow-degraded",
                m.name,
                m.guid
            ),
        }
    }

    let layout = meta
        .to_layout()
        .map_err(|e| anyhow::anyhow!("config geometry: {e}"))?;
    let io_align = data
        .iter()
        .map(|d| O::io_align(&d.dev))
        .chain(
            meta.members_of(MemberRole::Parity)
                .filter_map(|m| present.get(&m.guid))
                .map(|rd| O::io_align(&rd.dev)),
        )
        .max()
        .unwrap_or(BLOCK_ALIGN as u64)
        .max(2);
    let parity_cover =
        layout.required_parity_len_aligned(data.iter().map(|d| d.payload_len), io_align);

    let mut parity: Vec<MemberDisk<D>> = Vec::new();
    for m in meta.members_of(MemberRole::Parity) {
        match (m.state, present.remove(&m.guid)) {
            (MemberState::Ok, Some(rd)) | (MemberState::Failed, Some(rd)) => {
                if m.state == MemberState::Failed {
                    log::warn!(
                        "parity member {} ({}) is marked failed; attaching it held failed until replaced",
                        m.name,
                        m.guid
                    );
                }
                parity.push(MemberDisk {
                    member: m.clone(),
                    dev: rd.dev,
                    payload_offset: rd.payload_offset,
                    payload_len: rd.payload_len,
                    meta: rd.meta,
                    path: rd.path,
                    meta_path: rd.meta_path,
                    standin: false,
                    absent_ok: false,
                });
            }
            (_, None) if !opts.create_standins => {}
            (MemberState::Failed, None) => {
                let len = parity_cover.max(m.effective_usable());
                let dev = opener.make_standin(&format!("parity-{}", m.name), len)?;
                log::warn!(
                    "parity member {} ({}) is failed and absent; attaching an inert stand-in",
                    m.name,
                    m.guid
                );
                parity.push(MemberDisk {
                    member: m.clone(),
                    dev,
                    payload_offset: 0,
                    payload_len: len,
                    meta: None,
                    path: PathBuf::new(),
                    meta_path: None,
                    standin: true,
                    absent_ok: false,
                });
            }
            (MemberState::Ok, None) if opts.allow_degraded => {
                let len = parity_cover.max(m.effective_usable());
                let dev = opener.make_standin(&format!("parity-{}", m.name), len)?;
                log::warn!(
                    "parity member {} ({}) is absent; attaching an inert stand-in held failed",
                    m.name,
                    m.guid
                );
                parity.push(MemberDisk {
                    member: m.clone(),
                    dev,
                    payload_offset: 0,
                    payload_len: len,
                    meta: None,
                    path: PathBuf::new(),
                    meta_path: None,
                    standin: true,
                    absent_ok: true,
                });
            }
            (MemberState::Ok, None) => bail!(
                "parity member {} ({}) is missing; re-run with --allow-degraded",
                m.name,
                m.guid
            ),
        }
    }

    // Detect any present replacement spare matching an in-flight `ReplacementMeta`
    // using already-scanned metadata (zero extra disk IO), then drop spare handles
    // before `roll_forward`.
    let resume_rebuild = if let Some(ResumeContext {
        opened_meta,
        by_meta_guid,
        sources,
    }) = resume_ctx
    {
        let mut used_inodes: BTreeSet<(u64, u64)> = BTreeSet::new();
        let mut used_keys: BTreeSet<DeviceKey> = BTreeSet::new();
        let mut used_paths: BTreeSet<PathBuf> = BTreeSet::new();
        for md in data.iter().chain(parity.iter()).filter(|md| !md.standin) {
            if let Some(ino) = O::dev_inode(&md.dev) {
                used_inodes.insert(ino);
            }
            for p in std::iter::once(&md.path).chain(md.meta_path.iter()) {
                let canon = std::fs::canonicalize(p).unwrap_or_else(|_| p.clone());
                if let Ok(m) = std::fs::metadata(&canon) {
                    used_inodes.insert((m.dev(), m.ino()));
                    if let Some((k, _, _)) = device_key_for(&m) {
                        used_keys.insert(k);
                    }
                }
                used_paths.insert(canon);
            }
        }
        let mut found = None;
        for r in &meta.replacements {
            let Some((old_m, dref)) = meta.members_with_refs().find(|(m, _)| m.guid == r.old)
            else {
                continue;
            };
            let Some(&idx) = by_meta_guid.get(&r.new) else {
                continue;
            };
            let rep = &opened_meta[idx].0;
            let spare_path = if rep.meta_slice_off == 0
                && let Some(parent) = rep.meta_cand.parent_dev_num
                && let Some(s) = sources.iter().find(|s| s.cand.dev_num == parent)
            {
                s.cand.path.clone()
            } else {
                rep.path.clone()
            };
            let canon = std::fs::canonicalize(&spare_path).unwrap_or_else(|_| spare_path.clone());
            let in_use = used_paths.contains(&canon)
                || std::fs::metadata(&canon).is_ok_and(|m| {
                    used_inodes.contains(&(m.dev(), m.ino()))
                        || device_key_for(&m).is_some_and(|(k, _, _)| used_keys.contains(&k))
                });
            if in_use {
                continue;
            }
            found = Some(MatchedResumeSpare {
                member_name: old_m.name.clone(),
                dref,
                role: r.role,
                old_guid: r.old,
                spare_guid: r.new,
                cursor_granule: r.cursor_granule,
                spare_path,
            });
            break;
        }
        drop(opened_meta);
        found
    } else {
        None
    };

    let (mirror, assemble_report) = if opts.read_only || opts.defer_roll_forward {
        (mirror, zero_write_report(seqno))
    } else {
        let mode_label = match meta.metadata_mode {
            MetadataMode::Gpt => "GPT",
            MetadataMode::External => "External",
        };
        opener
            .drive(async move {
                let rep = mirror.roll_forward().await?;
                Ok::<_, ferraid_core::config_store::ConfigStoreError>((mirror, rep))
            })?
            .map_err(|e| anyhow::anyhow!("roll forward {mode_label} config: {e}"))?
    };

    Ok(PoolAssembly {
        meta,
        seqno,
        assemble_report,
        locality,
        data,
        parity,
        mirror,
        mirror_guids,
        host_paths,
        intent_log_dir,
        resume_rebuild,
    })
}

/// Whether this machine already has a local `HostConfigStore` record for `array_guid`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PoolLocality {
    /// `<host_config_dir>/<array_guid>/config.json` exists locally.
    Local,
    /// No local `config.json` exists for `array_guid` on this host.
    Foreign,
}

/// Classify whether `array_guid` is registered locally under `host_config_dir`
/// (`<dir>/<guid>/config.json`). Strictly read-only.
pub fn classify_pool_locality(array_guid: Guid, host_config_dir: &Path) -> PoolLocality {
    let cfg = host_config_dir
        .join(array_guid.to_hex())
        .join("config.json");
    if cfg.is_file() {
        PoolLocality::Local
    } else {
        PoolLocality::Foreign
    }
}

/// Directories consulted by [`scan_candidates_in`].
#[derive(Debug, Clone)]
pub struct ScanDirs {
    /// `/dev/disk/by-id`-style directory whose entries are enumerated as
    /// block-device candidates.
    pub by_id: Option<PathBuf>,
    /// Optional `/dev/disk/by-partuuid`-style directory whose entry basenames
    /// populate `CandidateDevice::part_uuid`.
    pub by_partuuid: Option<PathBuf>,
    /// Optional `/dev/disk/by-parttypeuuid`-style directory populating
    /// `CandidateDevice::gpt_type_guid` (and `part_uuid` when encoded as
    /// `<type_guid>.<part_uuid>` or `<type_guid>/<part_uuid>`).
    pub by_parttypeuuid: Option<PathBuf>,
}

impl Default for ScanDirs {
    fn default() -> Self {
        Self {
            by_id: Some(PathBuf::from(DEFAULT_SCAN_DIR)),
            by_partuuid: Some(PathBuf::from(DEFAULT_PARTUUID_DIR)),
            by_parttypeuuid: Some(PathBuf::from(DEFAULT_PARTTYPEUUID_DIR)),
        }
    }
}

struct CandidateAcc {
    path: PathBuf,
    part_uuid: Option<String>,
    gpt_type_guid: Option<String>,
}

fn upsert_candidate_path<'a>(
    map: &'a mut BTreeMap<DeviceKey, CandidateAcc>,
    path: &Path,
) -> Option<&'a mut CandidateAcc> {
    let canon = match std::fs::canonicalize(path) {
        Ok(c) => c,
        Err(_) => {
            log::debug!("scan: cannot resolve {}", path.display());
            return None;
        }
    };
    let md = std::fs::metadata(&canon).ok()?;
    let (key, _, _) = device_key_for(&md)?;
    Some(map.entry(key).or_insert_with(|| CandidateAcc {
        path: canon,
        part_uuid: None,
        gpt_type_guid: None,
    }))
}

fn parse_parttypeuuid_entry_name(name: &str) -> Option<(String, Option<String>)> {
    if let Some((type_part, uuid_part)) = name.split_once('.') {
        if parse_gpt_guid(type_part).is_some() {
            let part_uuid = parse_gpt_guid(uuid_part).map(|_| uuid_part.to_ascii_lowercase());
            return Some((type_part.to_ascii_lowercase(), part_uuid));
        }
        return None;
    }
    parse_gpt_guid(name).map(|_| (name.to_ascii_lowercase(), None))
}

fn collect_parttypeuuid_dir(
    dir: &Path,
    filter_type_guid: Option<&str>,
    accs: &mut BTreeMap<DeviceKey, CandidateAcc>,
) {
    let entries = match std::fs::read_dir(dir) {
        Ok(e) => e,
        Err(e) => {
            log::debug!("scan: skipping by-parttypeuuid {}: {e}", dir.display());
            return;
        }
    };
    for entry in entries.flatten() {
        let name = entry.file_name().to_string_lossy().into_owned();
        let entry_path = entry.path();
        if entry_path.is_dir() && parse_gpt_guid(&name).is_some() {
            if let Some(wanted) = filter_type_guid
                && !name.eq_ignore_ascii_case(wanted)
            {
                continue;
            }
            let type_guid = name.to_ascii_lowercase();
            let Ok(children) = std::fs::read_dir(&entry_path) else {
                continue;
            };
            for child in children.flatten() {
                let child_name = child.file_name().to_string_lossy().into_owned();
                if let Some(acc) = upsert_candidate_path(accs, &child.path()) {
                    acc.gpt_type_guid = Some(type_guid.clone());
                    if acc.part_uuid.is_none() && parse_gpt_guid(&child_name).is_some() {
                        acc.part_uuid = Some(child_name.to_ascii_lowercase());
                    }
                }
            }
            continue;
        }
        if let Some((type_guid, opt_part_uuid)) = parse_parttypeuuid_entry_name(&name) {
            if let Some(wanted) = filter_type_guid
                && !type_guid.eq_ignore_ascii_case(wanted)
            {
                continue;
            }
            if let Some(acc) = upsert_candidate_path(accs, &entry_path) {
                acc.gpt_type_guid = Some(type_guid);
                if acc.part_uuid.is_none() {
                    acc.part_uuid = opt_part_uuid;
                }
            }
        }
    }
}

/// Read-only partition-aware candidate scan across [`ScanDirs`].
pub fn scan_candidates_in(dirs: &ScanDirs) -> Result<Vec<CandidateDevice>> {
    let accs = walk_udev_dirs(dirs, true, None)?;
    let opts = InspectOptions {
        skip_unreadable: true,
        use_udev_map_for_blocks: true,
        ..InspectOptions::default()
    };
    Ok(inspect_paths_core(&[], Some(accs), &opts, false, false)?.candidates)
}

/// Read-only partition-aware scan of a single `by-id`-style directory.
pub fn scan_candidates(dir: &Path) -> Result<Vec<CandidateDevice>> {
    scan_candidates_in(&ScanDirs {
        by_id: Some(dir.to_path_buf()),
        by_partuuid: None,
        by_parttypeuuid: None,
    })
}

/// Fast-path GPT Partition 2 discovery: scans ONLY entries under
/// `parttypeuuid_dir` matching `FERRAID_META_TYPE_GUID`.
pub fn scan_gpt_meta_fast_path(parttypeuuid_dir: &Path) -> Result<Vec<CandidateDevice>> {
    let accs = walk_udev_dirs(
        &ScanDirs {
            by_id: None,
            by_partuuid: None,
            by_parttypeuuid: Some(parttypeuuid_dir.to_path_buf()),
        },
        false,
        Some(FERRAID_META_TYPE_GUID),
    )?;
    let opts = InspectOptions {
        skip_unreadable: true,
        use_udev_map_for_blocks: true,
        ..InspectOptions::default()
    };
    Ok(inspect_paths_core(&[], Some(accs), &opts, false, false)?.candidates)
}

/// Read-only device scan: probe every entry under `dir` for a ferraid anchor.
pub fn scan(dir: &Path) -> Result<Vec<(PathBuf, Anchor)>> {
    Ok(scan_candidates(dir)?
        .into_iter()
        .filter_map(|c| c.anchor.map(|a| (c.path, a)))
        .collect())
}

/// One pool found by [`scan_groups`] or [`scan_pool_anchors`]: the member
/// paths carrying its anchors plus a best-effort read of its mirrored config.
pub struct ScanGroup {
    /// Best config document found (highest-seqno valid slot across all located
    /// disks); `None` if no located disk holds a readable config.
    pub meta: Option<ArrayMeta>,
    /// The seqno of `meta` (0 when `meta` is `None`).
    pub seqno: u64,
    /// Member devices found, with their anchors.
    pub members: Vec<(PathBuf, Anchor)>,
}

fn group_probed_anchors(probed: ProbedPathSet) -> BTreeMap<Guid, ScanGroup> {
    let mut configs = probed.configs;
    let mut groups: BTreeMap<Guid, ScanGroup> = BTreeMap::new();
    for rep in probed.anchored {
        let guid = rep.anchor.array_guid;
        let group = groups.entry(guid).or_insert_with(|| {
            let (seqno, meta) = configs
                .remove(&guid)
                .map_or((0, None), |(s, m)| (s, Some(m)));
            ScanGroup {
                meta,
                seqno,
                members: Vec::new(),
            }
        });
        group.members.push((rep.path, rep.anchor));
    }
    groups
}

/// Probe explicit `devices` read-only and group every discovered Partition 2
/// anchor by array GUID with its highest-seqno config document.
pub fn scan_pool_anchors(
    devices: &[PathBuf],
    skip_unreadable: bool,
) -> Result<BTreeMap<Guid, ScanGroup>> {
    let opts = InspectOptions {
        skip_unreadable,
        use_udev_map_for_blocks: false,
        ..InspectOptions::default()
    };
    let probed = inspect_paths_core(devices, None, &opts, false, true)?;
    Ok(group_probed_anchors(probed))
}

/// Best-effort read-only config probe over explicit `devices`: returns the
/// `(array_guid, ArrayMeta)` of the highest-seqno Partition 2 anchor found,
/// without taking advisory locks.
pub fn probe_device_anchors(devices: &[PathBuf]) -> Option<(Guid, ArrayMeta)> {
    let groups = scan_pool_anchors(devices, true).ok()?;
    groups
        .into_iter()
        .filter_map(|(guid, g)| g.meta.map(|m| (guid, g.seqno, m)))
        .max_by_key(|(_, seqno, _)| *seqno)
        .map(|(guid, _, meta)| (guid, meta))
}

/// Scan `dir` and group all anchors found by array GUID, attaching each
/// group's highest-seqno config document in a single read-only pass.
pub fn scan_groups(dir: &Path) -> Result<BTreeMap<Guid, ScanGroup>> {
    let accs = walk_udev_dirs(
        &ScanDirs {
            by_id: Some(dir.to_path_buf()),
            by_partuuid: None,
            by_parttypeuuid: None,
        },
        true,
        None,
    )?;
    let opts = InspectOptions {
        skip_unreadable: true,
        use_udev_map_for_blocks: true,
        ..InspectOptions::default()
    };
    let probed = inspect_paths_core(&[], Some(accs), &opts, false, true)?;
    Ok(group_probed_anchors(probed))
}

/// Scan `dir` and pick the one pool whose config `array_name` is `pool`.
pub fn select_pool(dir: &Path, pool: &str) -> Result<ScanGroup> {
    let groups = scan_groups(dir)?;
    let names: Vec<String> = groups
        .iter()
        .map(|(guid, g)| match &g.meta {
            Some(m) => format!("{} ({}…)", m.array_name, &guid.to_hex()[..12]),
            None => format!("<unreadable config> ({}…)", &guid.to_hex()[..12]),
        })
        .collect();
    let mut matches: Vec<(Guid, ScanGroup)> = groups
        .into_iter()
        .filter(|(_, g)| g.meta.as_ref().is_some_and(|m| m.array_name == pool))
        .collect();
    match matches.len() {
        1 => Ok(matches.pop().expect("len checked").1),
        0 => {
            if names.is_empty() {
                bail!(
                    "no pool named '{pool}' found (no ferraid members under {})",
                    dir.display()
                );
            }
            bail!(
                "no pool named '{pool}' found under {}; available pools: {}",
                dir.display(),
                names.join(", ")
            );
        }
        n => bail!(
            "pool name '{pool}' is ambiguous: {n} distinct arrays carry it ({}); \
             pass the member devices explicitly with --device",
            matches
                .iter()
                .map(|(g, _)| format!("{}…", &g.to_hex()[..12]))
                .collect::<Vec<_>>()
                .join(", ")
        ),
    }
}

/// The scan directory: `--scan-dir` or the by-id default.
pub fn scan_dir_or_default(scan_dir: Option<PathBuf>) -> PathBuf {
    scan_dir.unwrap_or_else(|| PathBuf::from(DEFAULT_SCAN_DIR))
}

/// Member device paths for name-addressed verbs: explicit `--device` paths,
/// or the scanned member set of the pool named `pool`.
pub fn locate_pool_devices(
    pool: &str,
    devices: &[PathBuf],
    scan_dir: Option<PathBuf>,
) -> Result<Vec<PathBuf>> {
    if !devices.is_empty() {
        return Ok(devices.to_vec());
    }
    let dir = scan_dir_or_default(scan_dir);
    let group = select_pool(&dir, pool)?;
    let paths: Vec<PathBuf> = group.members.into_iter().map(|(p, _)| p).collect();
    log::info!(
        "scanned {}: found {} member device(s) for pool '{pool}'",
        dir.display(),
        paths.len()
    );
    Ok(paths)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::disk::device::parse_sysfs_dev_num;
    use crate::disk::gpt::{
        FERRAID_PARITY_TYPE_GUID, FERRAID_PARITY_TYPE_GUID_BYTES, GptPartition,
        LINUX_FILESYSTEM_TYPE_GUID_BYTES, generate_gpt_uuid, plan_member_gpt, read_gpt,
        write_gpt_layout, write_test_mbr_p1,
    };
    use crate::disk::member_format::{
        data_meta_geometry, format_parity_intent, generate_guid, intent_params_with_epoch,
        parity_meta_geometry, write_member_anchor,
    };
    use crate::test_support::{make_sparse, tempdir};
    use ferraid_core::file_dev::FileDev;
    use ferraid_core::meta::{ARRAY_META_FORMAT_VERSION, DataDiskIdentity, ParityScheme};
    use ferraid_core::meta_region::MEMBER_META_TAIL_BYTES;
    use std::fs::OpenOptions;

    fn format_gpt_pool_fixture(
        name: &str,
        data_paths: &[PathBuf],
        parity_path: &Path,
        host_config_dir: &Path,
    ) -> Guid {
        let disk_len: u64 = 20 << 20;
        let lbs: u64 = 512;
        let granule: u64 = 4096;
        let region: u64 = 64 << 10;

        for p in data_paths
            .iter()
            .chain(std::iter::once(&parity_path.to_path_buf()))
        {
            make_sparse(p, disk_len);
        }

        let array_guid = generate_guid().unwrap();
        let mut members = Vec::new();
        let mut mirror_disks = Vec::new();

        for (i, path) in data_paths.iter().enumerate() {
            let mguid = generate_guid().unwrap();
            let f = OpenOptions::new()
                .read(true)
                .write(true)
                .open(path)
                .unwrap();
            let specs = plan_member_gpt(
                disk_len,
                lbs,
                MemberRole::Data,
                &format!("ferraid-data-{name}"),
                name,
                MEMBER_META_TAIL_BYTES,
            )
            .unwrap();
            let tbl =
                write_gpt_layout(&f, disk_len, lbs, generate_gpt_uuid().unwrap(), &specs).unwrap();
            let p1 = tbl.partition(1).unwrap();
            let p2 = tbl.find_by_type(&FERRAID_META_TYPE_GUID_BYTES)[0];
            let p1_len = p1.len_bytes(lbs);
            let p2_geom = data_meta_geometry(p2.len_bytes(lbs)).unwrap();
            let fdev = FileDev::open(path, true).unwrap();
            let p2_win = WindowedDev::new(fdev, p2.start_bytes(lbs), p2.len_bytes(lbs)).unwrap();
            smol::block_on(write_member_anchor(
                &p2_win,
                &p2_geom,
                array_guid,
                mguid,
                MemberRole::Data,
            ))
            .unwrap();
            mirror_disks.push((p2_win, p2_geom));
            members.push(MemberMeta {
                guid: mguid,
                name: format!("d{i}"),
                role: MemberRole::Data,
                state: MemberState::Ok,
                usable_bytes: p1_len,
                io_offset: 0,
                slot: None,
                parity_epoch: 0,
                tail_geom: Some(p2_geom),
                identity: Some(DataDiskIdentity {
                    part_uuid: Some(p1.part_uuid_str()),
                    disk_guid: Some(tbl.disk_guid_str()),
                }),
            });
        }

        let p0_guid = generate_guid().unwrap();
        let pf = OpenOptions::new()
            .read(true)
            .write(true)
            .open(parity_path)
            .unwrap();
        let p_specs = plan_member_gpt(
            disk_len,
            lbs,
            MemberRole::Parity,
            &format!("ferraid-parity-{name}"),
            name,
            MEMBER_META_TAIL_BYTES,
        )
        .unwrap();
        let p_tbl =
            write_gpt_layout(&pf, disk_len, lbs, generate_gpt_uuid().unwrap(), &p_specs).unwrap();
        let p1 = p_tbl.find_by_type(&FERRAID_PARITY_TYPE_GUID_BYTES)[0];
        let p2 = p_tbl.find_by_type(&FERRAID_META_TYPE_GUID_BYTES)[0];
        let p1_len = p1.len_bytes(lbs);
        let p2_start = p2.start_bytes(lbs);
        let p2_len = p2.len_bytes(lbs);
        let p2_geom = parity_meta_geometry(p2_len, p1_len, region).unwrap();
        let p0_fdev = FileDev::open(parity_path, true).unwrap();
        let p2_win = WindowedDev::new(p0_fdev.clone(), p2_start, p2_len).unwrap();
        let intent_win = WindowedDev::new(p0_fdev, p2_start, p2_geom.intent_window_len()).unwrap();
        let iparams = intent_params_with_epoch(array_guid.uuid16(), region, p1_len, 0);
        smol::block_on(format_parity_intent(intent_win, &iparams)).unwrap();
        smol::block_on(write_member_anchor(
            &p2_win,
            &p2_geom,
            array_guid,
            p0_guid,
            MemberRole::Parity,
        ))
        .unwrap();
        mirror_disks.push((p2_win, p2_geom));
        members.push(MemberMeta {
            guid: p0_guid,
            name: "p0".into(),
            role: MemberRole::Parity,
            state: MemberState::Ok,
            usable_bytes: p1_len,
            io_offset: 0,
            slot: None,
            parity_epoch: 0,
            tail_geom: Some(p2_geom),
            identity: Some(DataDiskIdentity {
                part_uuid: Some(p1.part_uuid_str()),
                disk_guid: Some(p_tbl.disk_guid_str()),
            }),
        });

        let meta = ArrayMeta {
            format_version: ARRAY_META_FORMAT_VERSION,
            metadata_mode: MetadataMode::Gpt,
            parity_scheme: ParityScheme::Native,
            array_guid,
            array_name: name.to_string(),
            granule_size: granule,
            region_size: region,
            members,
            replacements: Vec::new(),
            lineage: Vec::new(),
        };
        meta.validate().unwrap();

        let store = PosixHostConfigStore::in_base_dir(host_config_dir, array_guid);
        smol::block_on(ConfigMirror::format(mirror_disks, vec![store], meta)).unwrap();
        array_guid
    }

    #[test]
    fn scan_groups_picks_highest_seqno_across_gpt_disks() {
        let dir = tempdir();
        let pools_dir = dir.path().join("pools");
        let stale = dir.path().join("00_stale.img");
        let fresh = dir.path().join("zz_fresh.img");
        let parity = dir.path().join("mm_parity.img");
        let disk_len = 20u64 << 20;
        let array_guid = format_gpt_pool_fixture(
            "tank-old",
            &[stale.clone(), fresh.clone()],
            &parity,
            &pools_dir,
        );

        // Advance seqno ONLY on `zz_fresh.img`'s Partition 2 to seqno 2 with a
        // renamed array_name. `00_stale.img` and `mm_parity.img` stay at seqno 1.
        {
            let f = File::open(&fresh).unwrap();
            let gpt = read_gpt(&f, disk_len, 512).unwrap().unwrap();
            let p2 = gpt
                .find_by_type(&FERRAID_META_TYPE_GUID_BYTES)
                .into_iter()
                .next()
                .unwrap();
            let dev = FileDev::open(&fresh, true).unwrap();
            let win = WindowedDev::new(dev, p2.start_bytes(512), p2.len_bytes(512)).unwrap();
            let anchor = smol::block_on(probe_anchor(&win)).unwrap().unwrap();
            let geom = geometry_from_anchor(p2.len_bytes(512), &anchor).unwrap();
            let (mirror, _) = smol::block_on(ConfigMirror::assemble(
                vec![(win, geom)],
                Vec::<ferraid_core::config_store::NoHost>::new(),
                Some(&array_guid),
            ))
            .unwrap();
            let seq = smol::block_on(mirror.update(|m| {
                m.array_name = "tank-new".into();
            }))
            .unwrap();
            assert_eq!(seq, 2);
        }

        let groups = scan_groups(dir.path()).unwrap();
        let group = groups.get(&array_guid).expect("array found");
        assert_eq!(group.seqno, 2, "must adopt highest seqno across all disks");
        assert_eq!(
            group.meta.as_ref().unwrap().array_name,
            "tank-new",
            "must adopt metadata from highest-seqno data Partition 2"
        );
        assert_eq!(group.members.len(), 3, "all 3 symmetric members found");
    }

    #[test]
    fn gpt_recovers_full_config_from_data_disks_when_parity_and_host_config_are_lost() {
        let dir = tempdir();
        let pools_dir = dir.path().join("pools");
        let d0 = dir.path().join("d0.img");
        let d1 = dir.path().join("d1.img");
        let p0 = dir.path().join("p0.img");
        let array_guid =
            format_gpt_pool_fixture("survive", &[d0.clone(), d1.clone()], &p0, &pools_dir);

        // Wipe the entire host config store AND lose the sole parity disk p0!
        std::fs::remove_dir_all(&pools_dir).unwrap();
        std::fs::remove_file(&p0).unwrap();

        let reactor = Rc::new(UringReactor::new(64).unwrap());
        // With allow_foreign = false, discovery refuses cleanly pointing at import.
        let err = assemble_with_options(
            &[d0.clone(), d1.clone()],
            &AssembleOptions {
                allow_degraded: true,
                allow_foreign: false,
                host_config_dir: Some(pools_dir.clone()),
                ..Default::default()
            },
            &reactor,
        )
        .err()
        .expect("foreign refusal expected");
        assert!(format!("{err:#}").contains("FOREIGN"), "got: {err:#}");

        // With allow_foreign = true + allow_degraded = true, data Partition 2s
        // recover the FULL config and assemble degraded with stand-in for p0!
        let asm = assemble_with_options(
            &[d0, d1],
            &AssembleOptions {
                allow_degraded: true,
                allow_foreign: true,
                host_config_dir: Some(pools_dir),
                ..Default::default()
            },
            &reactor,
        )
        .expect("must recover full pool config from data Partition 2s alone");
        assert_eq!(asm.meta.array_guid, array_guid);
        assert_eq!(asm.meta.array_name, "survive");
        assert_eq!(asm.locality, PoolLocality::Foreign);
        assert_eq!(asm.data.len(), 2);
        assert!(asm.data.iter().all(|d| !d.standin && d.meta.is_some()));
        assert_eq!(asm.parity.len(), 1);
        assert!(asm.parity[0].standin && asm.parity[0].absent_ok);
    }

    #[test]
    fn assemble_pool_file_opener_offline_works_without_standins() {
        let dir = tempdir();
        let pools_dir = dir.path().join("pools");
        let d0 = dir.path().join("d0.img");
        let d1 = dir.path().join("d1.img");
        let p0 = dir.path().join("p0.img");
        let array_guid =
            format_gpt_pool_fixture("offline", &[d0.clone(), d1.clone()], &p0, &pools_dir);

        // Omit p0 offline: FileOpener + create_standins: false skips p0 without creating temp files.
        let mut opener = FileOpener::new();
        let asm = assemble_pool(
            &[d0, d1],
            &AssembleOptions {
                allow_degraded: true,
                create_standins: false,
                require_pool_match: true,
                allow_missing_payloads: true,
                pool_hint: Some("offline".into()),
                host_config_dir: Some(pools_dir),
                auto_scan_when_empty: false,
                ..Default::default()
            },
            &mut opener,
        )
        .unwrap();
        assert_eq!(asm.meta.array_guid, array_guid);
        assert_eq!(asm.data.len(), 2);
        assert!(asm.parity.is_empty(), "offline must not create stand-ins");
        assert!(asm.resume_rebuild.is_none());
        assert_eq!(opener.into_locks().len(), 2);
    }

    #[test]
    fn scan_includes_partn_entries_and_deduplicates_symlinks() {
        use std::os::unix::fs::symlink;

        let root = tempdir();
        let backing = root.path().join("backing");
        let by_id = root.path().join("by-id");
        let by_partuuid = root.path().join("by-partuuid");
        let by_parttypeuuid = root.path().join("by-parttypeuuid");
        std::fs::create_dir_all(&backing).unwrap();
        std::fs::create_dir_all(&by_id).unwrap();
        std::fs::create_dir_all(&by_partuuid).unwrap();
        std::fs::create_dir_all(&by_parttypeuuid).unwrap();

        let p2_file = backing.join("sda2.img");
        make_sparse(&p2_file, MEMBER_META_TAIL_BYTES);
        let dev = FileDev::open(&p2_file, true).unwrap();
        let geom = parity_meta_geometry(dev.len_bytes(), 16 << 20, 16384).unwrap();
        let array_guid = generate_guid().unwrap();
        let disk_guid = generate_guid().unwrap();
        smol::block_on(write_member_anchor(
            &dev,
            &geom,
            array_guid,
            disk_guid,
            MemberRole::Parity,
        ))
        .unwrap();
        drop(dev);

        let other_file = backing.join("sdb1.img");
        make_sparse(&other_file, 4 << 20);

        symlink(&p2_file, by_id.join("wwn-0x5000-part2")).unwrap();
        symlink(&p2_file, by_id.join("ata-WDC_PARITY-part2")).unwrap();
        symlink(&p2_file, by_id.join("scsi-35000-part2")).unwrap();
        symlink(&other_file, by_id.join("ata-DATA0-part1")).unwrap();

        let p2_partuuid = "12345678-1234-4123-8123-123456789abc";
        symlink(&p2_file, by_partuuid.join(p2_partuuid)).unwrap();
        symlink(
            &p2_file,
            by_parttypeuuid.join(format!("{}.{p2_partuuid}", FERRAID_META_TYPE_GUID)),
        )
        .unwrap();
        symlink(
            &other_file,
            by_parttypeuuid
                .join("0fc63daf-8483-4772-8e79-3d69d8477de4.aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa"),
        )
        .unwrap();

        let hits = scan(&by_id).unwrap();
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].1.array_guid, array_guid);
        assert_eq!(hits[0].1.disk_guid, disk_guid);

        let cands = scan_candidates_in(&ScanDirs {
            by_id: Some(by_id.clone()),
            by_partuuid: Some(by_partuuid),
            by_parttypeuuid: Some(by_parttypeuuid.clone()),
        })
        .unwrap();
        assert_eq!(cands.len(), 2);
        let p2_cand = cands.iter().find(|c| c.anchor.is_some()).unwrap();
        assert_eq!(p2_cand.part_uuid.as_deref(), Some(p2_partuuid));
        assert_eq!(
            p2_cand.gpt_type_guid.as_deref(),
            Some(FERRAID_META_TYPE_GUID.to_ascii_lowercase().as_str())
        );

        let fast = scan_gpt_meta_fast_path(&by_parttypeuuid).unwrap();
        assert_eq!(fast.len(), 1);
        assert_eq!(fast[0].anchor.unwrap().array_guid, array_guid);
        assert_eq!(fast[0].part_uuid.as_deref(), Some(p2_partuuid));

        let nested_dir = root.path().join("by-parttypeuuid-nested");
        let meta_subdir = nested_dir.join(FERRAID_META_TYPE_GUID.to_ascii_lowercase());
        std::fs::create_dir_all(&meta_subdir).unwrap();
        symlink(&p2_file, meta_subdir.join(p2_partuuid)).unwrap();
        let fast_nested = scan_gpt_meta_fast_path(&nested_dir).unwrap();
        assert_eq!(fast_nested.len(), 1);
        assert_eq!(fast_nested[0].anchor.unwrap().disk_guid, disk_guid);
    }

    #[test]
    fn classify_pool_locality_distinguishes_local_vs_foreign() {
        let dir = tempdir();
        let local_guid = generate_guid().unwrap();
        let foreign_guid = generate_guid().unwrap();

        assert_eq!(
            classify_pool_locality(local_guid, &dir.path().join("nonexistent")),
            PoolLocality::Foreign
        );
        let pool_dir = dir.path().join(local_guid.to_hex());
        std::fs::create_dir_all(&pool_dir).unwrap();
        assert_eq!(
            classify_pool_locality(local_guid, dir.path()),
            PoolLocality::Foreign
        );
        std::fs::write(pool_dir.join("config.json"), "{}").unwrap();
        assert_eq!(
            classify_pool_locality(local_guid, dir.path()),
            PoolLocality::Local
        );
        assert_eq!(
            classify_pool_locality(foreign_guid, dir.path()),
            PoolLocality::Foreign
        );
    }

    #[test]
    fn scan_groups_reads_gpt_meta_partition_behind_partn_symlink() {
        use std::os::unix::fs::symlink;

        let root = tempdir();
        let backing = root.path().join("backing");
        let by_id = root.path().join("by-id");
        std::fs::create_dir_all(&backing).unwrap();
        std::fs::create_dir_all(&by_id).unwrap();

        let p2_file = backing.join("loop0p2.img");
        make_sparse(&p2_file, MEMBER_META_TAIL_BYTES);
        let dev = FileDev::open(&p2_file, true).unwrap();
        let data_geom = data_meta_geometry(dev.len_bytes()).unwrap();
        let parity_geom = parity_meta_geometry(dev.len_bytes(), 16 << 20, 16384).unwrap();
        let array_guid = generate_guid().unwrap();
        let data_guid = generate_guid().unwrap();
        let parity_guid = generate_guid().unwrap();
        let meta = ArrayMeta {
            format_version: ARRAY_META_FORMAT_VERSION,
            metadata_mode: MetadataMode::Gpt,
            parity_scheme: ParityScheme::Native,
            array_guid,
            array_name: "sym-gpt".into(),
            granule_size: 4096,
            region_size: 16384,
            members: vec![
                MemberMeta {
                    guid: data_guid,
                    name: "d0".into(),
                    role: MemberRole::Data,
                    state: MemberState::Ok,
                    usable_bytes: 16 << 20,
                    io_offset: 0,
                    slot: None,
                    parity_epoch: 0,
                    tail_geom: Some(data_geom),
                    identity: Some(DataDiskIdentity {
                        part_uuid: Some("11111111-1111-4111-8111-111111111111".into()),
                        disk_guid: None,
                    }),
                },
                MemberMeta {
                    guid: parity_guid,
                    name: "p0".into(),
                    role: MemberRole::Parity,
                    state: MemberState::Ok,
                    usable_bytes: 16 << 20,
                    io_offset: 0,
                    slot: None,
                    parity_epoch: 0,
                    tail_geom: Some(parity_geom),
                    identity: Some(DataDiskIdentity {
                        part_uuid: Some("22222222-2222-4222-8222-222222222222".into()),
                        disk_guid: None,
                    }),
                },
            ],
            replacements: vec![],
            lineage: vec![],
        };
        meta.validate().unwrap();
        smol::block_on(ConfigMirror::format(
            vec![(dev.clone(), data_geom)],
            Vec::<ferraid_core::config_store::NoHost>::new(),
            meta.clone(),
        ))
        .unwrap();
        smol::block_on(write_member_anchor(
            &dev,
            &data_geom,
            array_guid,
            data_guid,
            MemberRole::Data,
        ))
        .unwrap();
        drop(dev);

        symlink(&p2_file, by_id.join("ata-D0-part2")).unwrap();
        symlink(&p2_file, by_id.join("wwn-0x9999-part2")).unwrap();

        let groups = scan_groups(&by_id).unwrap();
        let group = groups.get(&array_guid).expect("pool found");
        assert_eq!(group.seqno, 1);
        assert_eq!(group.members.len(), 1);
        assert_eq!(group.meta.as_ref().unwrap().array_name, "sym-gpt");
        assert_eq!(
            group.meta.as_ref().unwrap().metadata_mode,
            MetadataMode::Gpt
        );

        let probed = probe_device_anchors(&[p2_file]).expect("probe_device_anchors");
        assert_eq!(probed.0, array_guid);
        assert_eq!(probed.1.array_name, "sym-gpt");
    }

    #[test]
    fn parse_sysfs_dev_num_handles_valid_and_invalid_strings() {
        assert_eq!(parse_sysfs_dev_num("8:0"), Some((8, 0)));
        assert_eq!(parse_sysfs_dev_num("259:12"), Some((259, 12)));
        assert_eq!(parse_sysfs_dev_num("bad"), None);
        assert_eq!(parse_sysfs_dev_num("8:"), None);
    }

    #[test]
    fn inspect_devices_readonly_auto_scan_skips_bad_candidates() {
        use std::ffi::CString;
        use std::os::unix::ffi::OsStrExt;
        use std::os::unix::fs::{PermissionsExt, symlink};

        let root = tempdir();
        let backing = root.path().join("backing");
        let by_id = root.path().join("by-id");
        std::fs::create_dir_all(&backing).unwrap();
        std::fs::create_dir_all(&by_id).unwrap();

        let good = backing.join("good.img");
        make_sparse(&good, 1 << 20);
        symlink(&good, by_id.join("ata-GOOD")).unwrap();

        let empty = backing.join("empty.img");
        make_sparse(&empty, 0);
        symlink(&empty, by_id.join("ata-EMPTY")).unwrap();

        symlink(backing.join("missing.img"), by_id.join("ata-DANGLING")).unwrap();

        let fifo = backing.join("pipe.fifo");
        let c_fifo = CString::new(fifo.as_os_str().as_bytes()).unwrap();
        let rc = unsafe { libc::mkfifo(c_fifo.as_ptr(), 0o600) };
        assert_eq!(rc, 0, "mkfifo failed: {}", std::io::Error::last_os_error());
        symlink(&fifo, by_id.join("ata-FIFO")).unwrap();

        let unreadable = backing.join("unreadable.img");
        make_sparse(&unreadable, 1 << 20);
        std::fs::set_permissions(&unreadable, std::fs::Permissions::from_mode(0o000)).unwrap();
        symlink(&unreadable, by_id.join("ata-UNREADABLE")).unwrap();

        let opts = AssembleOptions {
            scan_dirs: Some(ScanDirs {
                by_id: Some(by_id),
                by_partuuid: None,
                by_parttypeuuid: None,
            }),
            ..AssembleOptions::default()
        };
        let (sources, anchored) = inspect_devices_readonly(&[], &opts)
            .expect("auto-scan must skip unopenable, unsupported, and zero-size entries");

        let _ = std::fs::set_permissions(&unreadable, std::fs::Permissions::from_mode(0o600));

        let good_canon = std::fs::canonicalize(&good).unwrap();
        let empty_canon = std::fs::canonicalize(&empty).unwrap();
        assert!(anchored.is_empty());
        assert!(sources.iter().any(|s| s.cand.path == good_canon));
        assert!(!sources.iter().any(|s| s.cand.path == empty_canon));
        let is_root = unsafe { libc::geteuid() } == 0;
        if !is_root {
            assert_eq!(sources.len(), 1);
        }
    }

    #[test]
    fn inspect_devices_readonly_explicit_devices_fails_without_allow_degraded() {
        use std::os::unix::fs::PermissionsExt;

        let root = tempdir();
        let good = root.path().join("good.img");
        make_sparse(&good, 1 << 20);

        let missing = root.path().join("does_not_exist.img");
        let unsupported = root.path().join("dir_not_a_blockdev");
        std::fs::create_dir_all(&unsupported).unwrap();

        let empty = root.path().join("empty.img");
        make_sparse(&empty, 0);

        let unreadable = root.path().join("unreadable.img");
        make_sparse(&unreadable, 1 << 20);
        std::fs::set_permissions(&unreadable, std::fs::Permissions::from_mode(0o000)).unwrap();

        let strict = AssembleOptions::default();
        assert!(inspect_devices_readonly(std::slice::from_ref(&missing), &strict).is_err());
        assert!(inspect_devices_readonly(std::slice::from_ref(&unsupported), &strict).is_err());
        assert!(inspect_devices_readonly(&[good.clone(), missing.clone()], &strict).is_err());

        let is_root = unsafe { libc::geteuid() } == 0;
        if !is_root {
            assert!(inspect_devices_readonly(std::slice::from_ref(&unreadable), &strict).is_err());
        }

        let degraded = AssembleOptions {
            allow_degraded: true,
            ..AssembleOptions::default()
        };
        let (sources, anchored) = inspect_devices_readonly(
            &[
                good.clone(),
                missing,
                unsupported,
                empty,
                unreadable.clone(),
            ],
            &degraded,
        )
        .expect("allow_degraded must skip bad explicit devices");

        let _ = std::fs::set_permissions(&unreadable, std::fs::Permissions::from_mode(0o600));

        let good_canon = std::fs::canonicalize(&good).unwrap();
        assert!(anchored.is_empty());
        assert!(sources.iter().any(|s| s.cand.path == good_canon));
        if !is_root {
            assert_eq!(sources.len(), 1);
        }
    }

    #[test]
    fn inspect_candidate_sources_emits_whole_disk_and_virtual_gpt_slices_for_non_anchored_image() {
        use crate::disk::gpt::{
            GptPartition, LINUX_FILESYSTEM_TYPE_GUID, LINUX_FILESYSTEM_TYPE_GUID_BYTES,
            format_gpt_guid,
        };

        let dir = tempdir();
        let img = dir.path().join("ext_gpt.img");
        let disk_len: u64 = 4 << 20;
        let lbs: u64 = 512;
        let f = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(true)
            .open(&img)
            .unwrap();
        f.set_len(disk_len).unwrap();

        let disk_guid = generate_gpt_uuid().unwrap();
        let p1_uuid = generate_gpt_uuid().unwrap();
        let p2_uuid = generate_gpt_uuid().unwrap();
        let custom_type_guid: [u8; 16] = [
            0xaa, 0xbb, 0xcc, 0xdd, 0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88, 0x99, 0x00,
            0xaa, 0xbb,
        ];
        let specs = vec![
            GptPartition {
                part_num: 1,
                type_guid: LINUX_FILESYSTEM_TYPE_GUID_BYTES,
                part_uuid: p1_uuid,
                first_lba: (1 << 20) / lbs,
                last_lba: ((2 << 20) / lbs) - 1,
                attributes: 0,
                name: "data-p1".into(),
            },
            GptPartition {
                part_num: 2,
                type_guid: custom_type_guid,
                part_uuid: p2_uuid,
                first_lba: (2 << 20) / lbs,
                last_lba: ((3 << 20) / lbs) - 1,
                attributes: 0,
                name: "extra-p2".into(),
            },
        ];
        let tbl = write_gpt_layout(&f, disk_len, lbs, disk_guid, &specs).unwrap();
        drop(f);

        let (sources, anchored) =
            inspect_candidate_sources(std::slice::from_ref(&img), &InspectOptions::default())
                .unwrap();
        assert!(anchored.is_empty(), "non-anchored GPT must emit 0 anchors");
        assert_eq!(
            sources.len(),
            3,
            "expected whole-disk source + 2 virtual GPT slices"
        );

        let canon = std::fs::canonicalize(&img).unwrap();
        let disk_guid_str = tbl.disk_guid_str();
        let whole = sources
            .iter()
            .find(|s| s.slice_offset == 0)
            .expect("whole-disk source");
        assert_eq!(whole.cand.path, canon);
        assert_eq!(whole.cand.dev_len_bytes, disk_len);
        assert_eq!(whole.cand.parent_dev_num, None);
        assert_eq!(whole.cand.part_uuid, None);
        assert_eq!(
            whole.cand.disk_guid.as_deref(),
            Some(disk_guid_str.as_str())
        );
        assert_eq!(whole.cand.gpt_type_guid, None);
        assert_eq!(whole.gpt_p1, Some((1 << 20, 1 << 20)));

        let s1 = sources
            .iter()
            .find(|s| s.slice_offset == (1 << 20))
            .expect("virtual slice 1");
        assert_eq!(s1.cand.path, canon);
        assert_eq!(s1.cand.dev_len_bytes, 1 << 20);
        assert_eq!(s1.cand.parent_dev_num, Some(whole.cand.dev_num));
        assert_eq!(
            s1.cand.dev_num,
            (whole.cand.dev_num.0, whole.cand.dev_num.1.wrapping_add(1))
        );
        assert_eq!(
            s1.cand.part_uuid.as_deref(),
            Some(format_gpt_guid(&p1_uuid).as_str())
        );
        assert_eq!(s1.cand.disk_guid.as_deref(), Some(disk_guid_str.as_str()));
        assert_eq!(
            s1.cand.gpt_type_guid.as_deref(),
            Some(LINUX_FILESYSTEM_TYPE_GUID.to_ascii_lowercase().as_str())
        );

        let s2 = sources
            .iter()
            .find(|s| s.slice_offset == (2 << 20))
            .expect("virtual slice 2");
        assert_eq!(s2.cand.path, canon);
        assert_eq!(s2.cand.dev_len_bytes, 1 << 20);
        assert_eq!(s2.cand.parent_dev_num, Some(whole.cand.dev_num));
        assert_eq!(
            s2.cand.dev_num,
            (whole.cand.dev_num.0, whole.cand.dev_num.1.wrapping_add(2))
        );
        assert_eq!(
            s2.cand.part_uuid.as_deref(),
            Some(format_gpt_guid(&p2_uuid).as_str())
        );
        assert_eq!(s2.cand.disk_guid.as_deref(), Some(disk_guid_str.as_str()));
        assert_eq!(
            s2.cand.gpt_type_guid.as_deref(),
            Some(format_gpt_guid(&custom_type_guid).as_str())
        );

        let _ = FERRAID_PARITY_TYPE_GUID;
    }

    #[test]
    fn select_pool_handles_single_empty_missing_and_ambiguous_pools() {
        let dir = tempdir();
        let empty_scan = dir.path().join("empty_scan");
        std::fs::create_dir_all(&empty_scan).unwrap();
        let err = select_pool(&empty_scan, "alpha").err().unwrap();
        let msg = format!("{err:#}");
        assert!(
            msg.contains("no ferraid members under"),
            "empty dir error mismatch: {msg}"
        );

        let scan_one = dir.path().join("scan_one");
        let pools_one = dir.path().join("pools_one");
        std::fs::create_dir_all(&scan_one).unwrap();
        let d0 = scan_one.join("d0.img");
        let p0 = scan_one.join("p0.img");
        let g1 = format_gpt_pool_fixture("alpha", std::slice::from_ref(&d0), &p0, &pools_one);

        let grp = select_pool(&scan_one, "alpha").unwrap();
        assert_eq!(grp.meta.as_ref().unwrap().array_guid, g1);
        assert_eq!(grp.meta.as_ref().unwrap().array_name, "alpha");
        assert_eq!(grp.members.len(), 2);

        let err = select_pool(&scan_one, "beta").err().unwrap();
        let msg = format!("{err:#}");
        assert!(
            msg.contains("no pool named 'beta'")
                && msg.contains("available pools:")
                && msg.contains("alpha"),
            "missing pool error mismatch: {msg}"
        );

        let d0_dup = scan_one.join("dup_d0.img");
        let p0_dup = scan_one.join("dup_p0.img");
        let pools_two = dir.path().join("pools_two");
        let g2 = format_gpt_pool_fixture("alpha", &[d0_dup], &p0_dup, &pools_two);
        assert_ne!(g1, g2);

        let err = select_pool(&scan_one, "alpha").err().unwrap();
        let msg = format!("{err:#}");
        assert!(
            msg.contains("pool name 'alpha' is ambiguous: 2 distinct arrays carry it"),
            "ambiguous pool error mismatch: {msg}"
        );
    }

    #[test]
    fn locate_pool_devices_passes_explicit_devices_and_discovers_via_scan_dir() {
        let dir = tempdir();
        let explicit = vec![
            dir.path().join("explicit_a.img"),
            dir.path().join("explicit_b.img"),
        ];
        let got_explicit = locate_pool_devices("anypool", &explicit, None).unwrap();
        assert_eq!(got_explicit, explicit);

        let scan_dir = dir.path().join("scan");
        let pools_dir = dir.path().join("pools");
        std::fs::create_dir_all(&scan_dir).unwrap();
        let d0 = scan_dir.join("d0.img");
        let d1 = scan_dir.join("d1.img");
        let p0 = scan_dir.join("p0.img");
        format_gpt_pool_fixture("tank", &[d0.clone(), d1.clone()], &p0, &pools_dir);

        let found = locate_pool_devices("tank", &[], Some(scan_dir)).unwrap();
        let found_set: BTreeSet<PathBuf> = found
            .into_iter()
            .map(|p| std::fs::canonicalize(&p).unwrap_or(p))
            .collect();
        let expected_set: BTreeSet<PathBuf> = [d0, d1, p0]
            .into_iter()
            .map(|p| std::fs::canonicalize(&p).unwrap())
            .collect();
        assert_eq!(found_set, expected_set);
    }

    #[test]
    fn pair_member_meta_partition_allows_repartition_and_growth_and_reports_role_errors() {
        const DISK_LEN: u64 = 100 << 20;
        let cand = |path: &str, dev_num: (u32, u32)| CandidateDevice {
            path: PathBuf::from(path),
            dev_len_bytes: DISK_LEN,
            dev_num,
            parent_dev_num: None,
            part_uuid: None,
            disk_guid: None,
            gpt_type_guid: None,
            anchor: None,
        };

        let p1_uuid = "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa";
        let parity_member = MemberMeta {
            guid: Guid([10; 32]),
            name: "p0".into(),
            role: MemberRole::Parity,
            state: MemberState::Ok,
            usable_bytes: DISK_LEN,
            io_offset: 0,
            slot: None,
            parity_epoch: 0,
            tail_geom: None,
            identity: Some(DataDiskIdentity::from_part_uuid(p1_uuid)),
        };

        let mut p1 = cand("/dev/sda1", (8, 1));
        p1.parent_dev_num = Some((8, 0));
        p1.part_uuid = Some(p1_uuid.to_uppercase());
        p1.gpt_type_guid = Some(FERRAID_PARITY_TYPE_GUID.to_uppercase());

        let mut p2 = cand("/dev/sda2", (8, 2));
        p2.dev_len_bytes = 16 << 20;
        p2.parent_dev_num = Some((8, 0));
        p2.gpt_type_guid = Some(FERRAID_META_TYPE_GUID.to_lowercase());

        let mut other_p1 = cand("/dev/sdb1", (8, 17));
        other_p1.parent_dev_num = Some((8, 16));
        other_p1.gpt_type_guid = Some(FERRAID_PARITY_TYPE_GUID.into());

        // Happy path.
        let paired = pair_member_meta_partition(
            &[other_p1.clone(), p2.clone(), p1.clone()],
            &p2,
            &parity_member,
        )
        .unwrap();
        assert_eq!(paired.path, PathBuf::from("/dev/sda1"));

        // External repartitioning (new PARTUUID) + grown Partition 1 SUCCEEDS!
        let mut p1_repart_grown = p1.clone();
        p1_repart_grown.part_uuid = Some("bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbbbbb".into());
        p1_repart_grown.dev_len_bytes = DISK_LEN + (16 << 20);
        let paired_grown =
            pair_member_meta_partition(&[p1_repart_grown, p2.clone()], &p2, &parity_member)
                .unwrap();
        assert_eq!(paired_grown.dev_len_bytes, DISK_LEN + (16 << 20));

        // Missing sibling for parity vs data reports accurate role-specific message.
        let err_p =
            pair_member_meta_partition(&[other_p1, p2.clone()], &p2, &parity_member).unwrap_err();
        assert!(err_p.to_string().contains("parity member"), "err: {err_p}");
        assert!(
            err_p.to_string().contains("FERRAID_PARITY_TYPE_GUID"),
            "err: {err_p}"
        );

        let data_m = MemberMeta {
            guid: Guid([11; 32]),
            name: "d0".into(),
            role: MemberRole::Data,
            state: MemberState::Ok,
            usable_bytes: DISK_LEN,
            io_offset: 0,
            slot: None,
            parity_epoch: 0,
            tail_geom: None,
            identity: Some(DataDiskIdentity::from_part_uuid(
                "cccccccc-cccc-4ccc-8ccc-cccccccccccc",
            )),
        };
        let err_d = pair_member_meta_partition(&[p2.clone()], &p2, &data_m).unwrap_err();
        assert!(err_d.to_string().contains("data member"), "err: {err_d}");
        assert!(!err_d.to_string().contains("parity"), "err: {err_d}");

        // Ambiguous parity siblings on same parent.
        let mut p1_dup = p1.clone();
        p1_dup.path = PathBuf::from("/dev/sda3");
        p1_dup.dev_num = (8, 3);
        let err_amb =
            pair_member_meta_partition(&[p1.clone(), p1_dup, p2.clone()], &p2, &parity_member)
                .unwrap_err();
        assert!(
            err_amb
                .to_string()
                .contains("sibling FERRAID_PARITY_TYPE_GUID partitions"),
            "err: {err_amb}"
        );

        // Undersized Partition 1 rejected for both data and parity with accurate role prefix.
        let mut p1_small = p1.clone();
        p1_small.dev_len_bytes = DISK_LEN - 4096;
        let err_small_p =
            pair_member_meta_partition(&[p1_small, p2.clone()], &p2, &parity_member).unwrap_err();
        assert!(
            err_small_p.to_string().contains("parity member")
                && err_small_p.to_string().contains("is too small"),
            "err: {err_small_p}"
        );

        let mut d_p1 = cand("/dev/sda1", (8, 1));
        d_p1.parent_dev_num = Some((8, 0));
        d_p1.part_uuid = Some("cccccccc-cccc-4ccc-8ccc-cccccccccccc".into());
        let mut d_small = d_p1.clone();
        d_small.dev_len_bytes = DISK_LEN - 4096;
        let err_small_d =
            pair_member_meta_partition(&[d_small, p2.clone()], &p2, &data_m).unwrap_err();
        assert!(
            err_small_d.to_string().contains("data member")
                && err_small_d.to_string().contains("is too small"),
            "err: {err_small_d}"
        );

        // Multi-partition data disk disambiguates by PARTUUID.
        let mut d_p3 = cand("/dev/sda3", (8, 3));
        d_p3.parent_dev_num = Some((8, 0));
        d_p3.part_uuid = Some("dddddddd-dddd-4ddd-8ddd-dddddddddddd".into());
        let paired_data =
            pair_member_meta_partition(&[d_p3.clone(), d_p1, p2.clone()], &p2, &data_m).unwrap();
        assert_eq!(paired_data.path, PathBuf::from("/dev/sda1"));

        // Ambiguous data siblings when neither matches PARTUUID reports "data member" error.
        let mut d_p4 = cand("/dev/sda4", (8, 4));
        d_p4.parent_dev_num = Some((8, 0));
        d_p4.part_uuid = Some("eeeeeeee-eeee-4eee-8eee-eeeeeeeeeeee".into());
        let err_d_amb =
            pair_member_meta_partition(&[d_p3, d_p4, p2.clone()], &p2, &data_m).unwrap_err();
        assert!(
            err_d_amb.to_string().contains("data member")
                && err_d_amb.to_string().contains("sibling data partitions"),
            "err: {err_d_amb}"
        );

        // Wrong GPT type GUID on meta_cand.
        let mut not_meta = p2;
        not_meta.gpt_type_guid = Some(FERRAID_PARITY_TYPE_GUID.into());
        let err = pair_member_meta_partition(&[p1, not_meta.clone()], &not_meta, &parity_member)
            .unwrap_err();
        assert!(
            err.to_string().contains("invalid GPT Partition 2"),
            "err: {err}"
        );
    }

    #[test]
    fn mbr_external_assembly_binds_and_exposes_partition_1_payload() {
        use std::os::unix::fs::FileExt;

        let dir = tempdir();
        let pools_dir = dir.path().join("pools");
        let d0 = dir.path().join("d0_mbr.img");
        let p0 = dir.path().join("p0_mbr.img");
        let disk_len: u64 = 4 << 20;
        for p in [&d0, &p0] {
            make_sparse(p, disk_len);
        }
        let d0_mbr = write_test_mbr_p1(&d0, 0x1234_5678).unwrap();
        let p0_mbr = write_test_mbr_p1(&p0, 0x9ABC_DEF0).unwrap();
        let p1_start = d0_mbr.partition(1).unwrap().start_bytes(512);
        let p1_len = d0_mbr.partition(1).unwrap().len_bytes(512);
        assert_eq!(p1_start, 1 << 20);
        assert_eq!(p1_len, 3 << 20);

        // Stamp recognizable payload inside d0 Partition 1.
        {
            let f = OpenOptions::new().write(true).open(&d0).unwrap();
            f.write_all_at(b"MBR-PAYLOAD-OK", p1_start + 4096).unwrap();
            f.sync_data().unwrap();
        }

        // Verify inspect_candidate_sources emits whole-disk + virtual MBR partition slice.
        let (sources, anchored) =
            inspect_candidate_sources(&[d0.clone(), p0.clone()], &InspectOptions::default())
                .unwrap();
        assert!(anchored.is_empty());
        let d0_canon = std::fs::canonicalize(&d0).unwrap();
        let whole_d0 = sources
            .iter()
            .find(|s| s.cand.path == d0_canon && s.slice_offset == 0)
            .expect("MBR whole disk source");
        assert_eq!(whole_d0.cand.disk_guid.as_deref(), Some("12345678"));
        assert_eq!(whole_d0.gpt_p1, Some((p1_start, p1_len)));
        let slice_d0 = sources
            .iter()
            .find(|s| s.cand.path == d0_canon && s.slice_offset == p1_start)
            .expect("MBR virtual slice 1");
        assert_eq!(slice_d0.cand.part_uuid.as_deref(), Some("12345678-01"));
        assert_eq!(slice_d0.cand.disk_guid.as_deref(), Some("12345678"));
        assert_eq!(slice_d0.cand.gpt_type_guid, None);

        let array_guid = generate_guid().unwrap();
        let d0_guid = generate_guid().unwrap();
        let p0_guid = generate_guid().unwrap();
        let meta = ArrayMeta {
            format_version: ARRAY_META_FORMAT_VERSION,
            metadata_mode: MetadataMode::External,
            parity_scheme: ParityScheme::Native,
            array_guid,
            array_name: "mbrext".into(),
            granule_size: 4096,
            region_size: 64 << 10,
            members: vec![
                MemberMeta {
                    guid: d0_guid,
                    name: "d0".into(),
                    role: MemberRole::Data,
                    state: MemberState::Ok,
                    usable_bytes: p1_len,
                    io_offset: 0,
                    slot: None,
                    parity_epoch: 0,
                    tail_geom: None,
                    identity: Some(DataDiskIdentity {
                        part_uuid: Some(d0_mbr.part_uuid_str(1)),
                        disk_guid: Some(d0_mbr.disk_guid_str()),
                    }),
                },
                MemberMeta {
                    guid: p0_guid,
                    name: "p0".into(),
                    role: MemberRole::Parity,
                    state: MemberState::Ok,
                    usable_bytes: p1_len,
                    io_offset: 0,
                    slot: None,
                    parity_epoch: 0,
                    tail_geom: None,
                    identity: Some(DataDiskIdentity {
                        part_uuid: Some(p0_mbr.part_uuid_str(1)),
                        disk_guid: Some(p0_mbr.disk_guid_str()),
                    }),
                },
            ],
            replacements: Vec::new(),
            lineage: Vec::new(),
        };
        meta.validate().unwrap();
        let store = PosixHostConfigStore::in_base_dir(&pools_dir, array_guid);
        smol::block_on(ConfigMirror::format(
            Vec::<(FileDev, MetaGeometry)>::new(),
            vec![store],
            meta,
        ))
        .unwrap();

        let mut opener = FileOpener::new();
        let asm = assemble_pool(
            &[d0, p0],
            &AssembleOptions {
                pool_hint: Some("mbrext".into()),
                host_config_dir: Some(pools_dir),
                auto_scan_when_empty: false,
                ..Default::default()
            },
            &mut opener,
        )
        .unwrap();
        assert_eq!(asm.data.len(), 1);
        assert_eq!(asm.parity.len(), 1);
        assert_eq!(asm.data[0].payload_offset, p1_start);
        assert_eq!(asm.data[0].payload_len, p1_len);
        assert_eq!(asm.parity[0].payload_offset, p1_start);
        assert_eq!(asm.parity[0].payload_len, p1_len);

        let mut buf = ferraid_core::blockdev::AlignedBuf::new(4096);
        smol::block_on(asm.data[0].dev.read_at(p1_start + 4096, &mut buf)).unwrap();
        assert_eq!(&buf.as_slice()[..14], b"MBR-PAYLOAD-OK");
    }

    #[test]
    fn gpt_repartitioned_and_grown_p1_assembles_via_p2_anchor() {
        let dir = tempdir();
        let pools_dir = dir.path().join("pools");
        let d0 = dir.path().join("d0.img");
        let p0 = dir.path().join("p0.img");
        let d0_len: u64 = 24 << 20;
        let p0_len: u64 = 24 << 20;
        let lbs: u64 = 512;
        let region: u64 = 64 << 10;

        for (p, len) in [(&d0, d0_len), (&p0, p0_len)] {
            make_sparse(p, len);
        }

        // Build d0 with 2 MiB Partition 1 ([1..3) MiB) and 16 MiB Partition 2 ([7..23) MiB),
        // leaving 4 MiB gap so Partition 1 can later be externally repartitioned & grown.
        let orig_d0_disk_guid = generate_gpt_uuid().unwrap();
        let orig_d0_p1_uuid = generate_gpt_uuid().unwrap();
        let orig_p1_len: u64 = 2 << 20;
        let p2_start: u64 = 7 << 20;
        let d0_specs = vec![
            GptPartition {
                part_num: 1,
                type_guid: LINUX_FILESYSTEM_TYPE_GUID_BYTES,
                part_uuid: orig_d0_p1_uuid,
                first_lba: (1 << 20) / lbs,
                last_lba: ((3 << 20) / lbs) - 1,
                attributes: 0,
                name: "d0-orig".into(),
            },
            GptPartition {
                part_num: 2,
                type_guid: FERRAID_META_TYPE_GUID_BYTES,
                part_uuid: generate_gpt_uuid().unwrap(),
                first_lba: p2_start / lbs,
                last_lba: ((p2_start + MEMBER_META_TAIL_BYTES) / lbs) - 1,
                attributes: 0,
                name: "ferraid-meta-repart".into(),
            },
        ];
        let d0_file = OpenOptions::new().read(true).write(true).open(&d0).unwrap();
        let d0_tbl = write_gpt_layout(&d0_file, d0_len, lbs, orig_d0_disk_guid, &d0_specs).unwrap();
        let d0_p2 = d0_tbl.partition(2).unwrap();
        let d0_geom = data_meta_geometry(d0_p2.len_bytes(lbs)).unwrap();

        let p0_specs = plan_member_gpt(
            p0_len,
            lbs,
            MemberRole::Parity,
            "ferraid-parity-repart",
            "repart",
            MEMBER_META_TAIL_BYTES,
        )
        .unwrap();
        let p0_file = OpenOptions::new().read(true).write(true).open(&p0).unwrap();
        let p0_tbl = write_gpt_layout(
            &p0_file,
            p0_len,
            lbs,
            generate_gpt_uuid().unwrap(),
            &p0_specs,
        )
        .unwrap();
        let p0_p1 = p0_tbl.partition(1).unwrap();
        let p0_p2 = p0_tbl.partition(2).unwrap();
        let p0_p1_len = p0_p1.len_bytes(lbs);
        let p0_geom = parity_meta_geometry(p0_p2.len_bytes(lbs), p0_p1_len, region).unwrap();

        let array_guid = generate_guid().unwrap();
        let d0_guid = generate_guid().unwrap();
        let p0_guid = generate_guid().unwrap();

        let d0_fdev = FileDev::open(&d0, true).unwrap();
        let d0_p2_win =
            WindowedDev::new(d0_fdev, d0_p2.start_bytes(lbs), d0_p2.len_bytes(lbs)).unwrap();
        smol::block_on(write_member_anchor(
            &d0_p2_win,
            &d0_geom,
            array_guid,
            d0_guid,
            MemberRole::Data,
        ))
        .unwrap();

        let p0_fdev = FileDev::open(&p0, true).unwrap();
        let p0_p2_win = WindowedDev::new(
            p0_fdev.clone(),
            p0_p2.start_bytes(lbs),
            p0_p2.len_bytes(lbs),
        )
        .unwrap();
        let p0_intent_win =
            WindowedDev::new(p0_fdev, p0_p2.start_bytes(lbs), p0_geom.intent_window_len()).unwrap();
        let iparams = intent_params_with_epoch(array_guid.uuid16(), region, orig_p1_len, 0);
        smol::block_on(format_parity_intent(p0_intent_win, &iparams)).unwrap();
        smol::block_on(write_member_anchor(
            &p0_p2_win,
            &p0_geom,
            array_guid,
            p0_guid,
            MemberRole::Parity,
        ))
        .unwrap();

        let meta = ArrayMeta {
            format_version: ARRAY_META_FORMAT_VERSION,
            metadata_mode: MetadataMode::Gpt,
            parity_scheme: ParityScheme::Native,
            array_guid,
            array_name: "repart".into(),
            granule_size: 4096,
            region_size: region,
            members: vec![
                MemberMeta {
                    guid: d0_guid,
                    name: "d0".into(),
                    role: MemberRole::Data,
                    state: MemberState::Ok,
                    usable_bytes: orig_p1_len,
                    io_offset: 0,
                    slot: None,
                    parity_epoch: 0,
                    tail_geom: Some(d0_geom),
                    identity: Some(DataDiskIdentity {
                        part_uuid: Some(d0_tbl.partition(1).unwrap().part_uuid_str()),
                        disk_guid: Some(d0_tbl.disk_guid_str()),
                    }),
                },
                MemberMeta {
                    guid: p0_guid,
                    name: "p0".into(),
                    role: MemberRole::Parity,
                    state: MemberState::Ok,
                    usable_bytes: p0_p1_len,
                    io_offset: 0,
                    slot: None,
                    parity_epoch: 0,
                    tail_geom: Some(p0_geom),
                    identity: Some(DataDiskIdentity {
                        part_uuid: Some(p0_p1.part_uuid_str()),
                        disk_guid: Some(p0_tbl.disk_guid_str()),
                    }),
                },
            ],
            replacements: Vec::new(),
            lineage: Vec::new(),
        };
        meta.validate().unwrap();
        let store = PosixHostConfigStore::in_base_dir(&pools_dir, array_guid);
        smol::block_on(ConfigMirror::format(
            vec![(d0_p2_win, d0_geom), (p0_p2_win, p0_geom)],
            vec![store],
            meta,
        ))
        .unwrap();

        // Externally repartition d0 Partition 1 (new PARTUUID AND new DiskGUID) and grow it from 2 MiB -> 6 MiB,
        // leaving Partition 2 untouched!
        let new_p1_uuid = generate_gpt_uuid().unwrap();
        assert_ne!(new_p1_uuid, orig_d0_p1_uuid);
        let new_specs = vec![
            GptPartition {
                part_num: 1,
                type_guid: LINUX_FILESYSTEM_TYPE_GUID_BYTES,
                part_uuid: new_p1_uuid,
                first_lba: (1 << 20) / lbs,
                last_lba: ((7 << 20) / lbs) - 1, // grown 2 MiB -> 6 MiB
                attributes: 0,
                name: "d0-repart".into(),
            },
            d0_p2.clone(),
        ];
        write_gpt_layout(
            &d0_file,
            d0_len,
            lbs,
            generate_gpt_uuid().unwrap(),
            &new_specs,
        )
        .unwrap();

        let mut opener = FileOpener::new();
        let asm = assemble_pool(
            &[d0, p0],
            &AssembleOptions {
                host_config_dir: Some(pools_dir),
                auto_scan_when_empty: false,
                ..Default::default()
            },
            &mut opener,
        )
        .expect(
            "repartitioned and grown GPT Partition 1 must assemble cleanly via Partition 2 Anchor",
        );
        assert_eq!(asm.data.len(), 1);
        assert_eq!(asm.data[0].payload_offset, 1 << 20);
        assert_eq!(asm.data[0].payload_len, orig_p1_len);
    }

    #[test]
    fn expand_explicit_input_paths_expands_whole_block_children_and_dedups() {
        let dev0 = PathBuf::from("/dev/loop0");
        let dev0_alias = PathBuf::from("/dev/disk/by-id/loop0");
        let dev0p1 = PathBuf::from("/dev/loop0p1");
        let dev0p2 = PathBuf::from("/dev/loop0p2");
        let dm0 = PathBuf::from("/dev/dm-0");
        let img = PathBuf::from("/tmp/disk.img");

        let expanded = expand_explicit_input_paths_with(
            &[
                dev0.clone(),
                dev0p2.clone(),
                dev0_alias,
                dm0.clone(),
                img.clone(),
            ],
            |p| match p.to_str() {
                Some("/dev/loop0") | Some("/dev/disk/by-id/loop0") => {
                    Some((DeviceKey::Block(7, 0), (7, 0), true))
                }
                Some("/dev/loop0p1") => Some((DeviceKey::Block(259, 0), (259, 0), true)),
                Some("/dev/loop0p2") => Some((DeviceKey::Block(259, 1), (259, 1), true)),
                Some("/dev/dm-0") => Some((DeviceKey::Block(253, 0), (253, 0), true)),
                Some("/tmp/disk.img") => Some((DeviceKey::File(1, 42), (1, 42), false)),
                _ => None,
            },
            |maj, min| match (maj, min) {
                (259, 0) | (259, 1) => Some((7, 0)),
                _ => None,
            },
            |maj, min| match (maj, min) {
                (7, 0) => vec![dev0p1.clone(), dev0p2.clone()],
                (253, 0) => Vec::new(),
                _ => panic!("unexpected child_parts lookup for ({maj}, {min})"),
            },
        );

        assert_eq!(expanded, vec![dev0, dev0p1, dev0p2, dm0, img]);
    }
}
