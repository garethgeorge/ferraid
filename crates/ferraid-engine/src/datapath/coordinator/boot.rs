//! One-shot boot/assembly: turns member device paths into a live [`ArrayCore`]
//! wrapped in [`MeteredUringDev`]s plus coordinator-owned config, intent,
//! offload pool, and lock-free atomic telemetry state, run once on the
//! coordinator thread before the service loop starts.

use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, mpsc};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result};
use ferraid_core::array::{ArrayCore, IntentLocation, OffArrayIntentErrorPolicy};
use ferraid_core::blockdev::{BLOCK_ALIGN, BlockDev};
use ferraid_core::config_store::ConfigMirror;
use ferraid_core::dev_adapters::WindowedDev;
use ferraid_core::disk_ref::DiskRef;
use ferraid_core::file_dev::FileDev;
use ferraid_core::format::svp::PAGE_SIZE;
use ferraid_core::intent::{IntentLog, IntentParams};
use ferraid_core::layout::align_up;
use ferraid_core::meta::{ArrayMeta, Guid, MemberRole, MemberState, MetadataMode};
use ferraid_core::meta_region::{FERRAID_META_TYPE_GUID_BYTES, MetaGeometry, probe_anchor};
use ferraid_proto::status::FailureReason;
use ferraid_proto::telemetry::IoClass;

use super::mailbox::{CoordHandle, CoordMsg, DoorbellChannel, wake_doorbell};
use super::peek::PeekHandle;
use super::{Core, Dev};
use crate::datapath::io::metered_dev::{AtomicDiskTelemetry, MeteredUringDev};
use crate::datapath::io::uring_dev::{UringDev, UringReactor};
use crate::datapath::ublk::passthrough::backing_geometry;
use crate::offload::{DEFAULT_OFFLOAD_WORKERS, OffloadPool};
use crate::storage::discovery::identity_bind::BindPolicy;
use crate::storage::discovery::{AssembleOptions, ScanDirs, UringSlice};
use crate::storage::gpt::read_gpt;
use crate::storage::host_config::{PosixHostConfigStore, mark_dirty_for_boot, read_clean_state};
use crate::storage::member_format::{
    ensure_offarray_intent_file, format_parity_intent, intent_params, intent_params_with_epoch,
    offarray_intent_path, open_parity_intent,
};

/// Default bytes written between durable rebuild `cursor_granule` checkpoints (1 GiB).
pub const DEFAULT_REBUILD_CHECKPOINT_BYTES: u64 = 1 << 30;
/// Default wall-clock seconds between durable rebuild `cursor_granule` checkpoints (60 s).
pub const DEFAULT_REBUILD_CHECKPOINT_INTERVAL_SECS: u64 = 60;

/// Options controlling pool assembly, degraded parity fencing, `--read-only`
/// enforcement, `OffArray` runtime behavior, symlink rotation, and rebuild
/// checkpointing in [`super::spawn_with_options`].
#[derive(Debug, Clone, Default)]
pub struct StartOptions {
    /// Allow degraded assembly when data or parity members are missing/failed.
    pub allow_degraded: bool,
    /// Mount/serve the array strictly read-only (zero disk writes, zero
    /// degraded parity fencing, zero recovery resync).
    pub read_only: bool,
    /// Permit starting a `PoolLocality::Foreign` pool without prior import.
    pub allow_foreign: bool,
    /// Trust `HostConfigStore` over `MemberDisk` on equal-seqno divergence.
    pub trust_host_config: bool,
    /// Optional pool name or 64-hex GUID hint for host-store-only resolution.
    pub pool_hint: Option<String>,
    /// Override base directory for `PosixHostConfigStore`.
    pub host_config_dir: Option<PathBuf>,
    /// Extra secondary config mirror paths appended to `mirrors.conf`.
    pub extra_config_mirrors: Vec<PathBuf>,
    /// Override metadata directory for `OffArray` intent logs / `clean_state.json`.
    pub offarray_meta_dir: Option<PathBuf>,
    /// Policy overrides for layered `DataDiskIdentity` binding.
    pub bind_policy: BindPolicy,
    /// Optional `ScanDirs` override for candidate scanning.
    pub scan_dirs: Option<ScanDirs>,
    /// `OffArray` intent-log IO error policy (`DegradeIntent` default, or `FailClosed`).
    pub offarray_policy: OffArrayIntentErrorPolicy,
    /// Omit `intent_p*.img` bitmaps in `OffArray` mode and track clean shutdown
    /// via atomic `clean_state.json`.
    pub clean_flag_only: bool,
    /// Optional base directory for `/dev/disk/by-ferraid/<pool>/<member>`
    /// symlink updates on online `DiskRename`.
    pub symlink_base_dir: Option<PathBuf>,
    /// Override bytes threshold between persisted rebuild checkpoints (defaults
    /// to [`DEFAULT_REBUILD_CHECKPOINT_BYTES`], 1 GiB).
    pub rebuild_checkpoint_bytes: Option<u64>,
    /// Override wall-clock seconds between persisted rebuild checkpoints
    /// (defaults to [`DEFAULT_REBUILD_CHECKPOINT_INTERVAL_SECS`], 60 s).
    pub rebuild_checkpoint_interval_secs: Option<u64>,
}

impl StartOptions {
    pub(crate) fn to_assemble_options(&self) -> AssembleOptions {
        AssembleOptions {
            allow_degraded: self.allow_degraded,
            read_only: self.read_only,
            allow_foreign: self.allow_foreign,
            trust_host_config: self.trust_host_config,
            pool_hint: self.pool_hint.clone(),
            host_config_dir: self.host_config_dir.clone(),
            extra_config_mirrors: self.extra_config_mirrors.clone(),
            offarray_meta_dir: self.offarray_meta_dir.clone(),
            bind_policy: self.bind_policy,
            scan_dirs: self.scan_dirs.clone(),
        }
    }
}

pub struct CoordinatorBoot {
    pub handle: CoordHandle,
    /// Narrow non-blocking storage snapshot / telemetry / transition handle
    /// passed to `ferraid-obs` (`Observer::spawn(boot.peek.clone())`).
    pub peek: PeekHandle,
    pub join: std::thread::JoinHandle<Result<()>>,
    /// vdev sizes = each data member's logical USABLE length, in `DiskRef::Data` order.
    pub vdev_sizes: Vec<u64>,
    /// Effective logical IO alignment per data vdev, in `DiskRef::Data` order.
    pub vdev_io_aligns: Vec<u32>,
    /// Data member names from the config, matching `vdev_sizes`.
    pub vdev_names: Vec<String>,
    /// Data member GUIDs from the config, matching `vdev_sizes` (for `ublk.json`).
    pub vdev_guids: Vec<Guid>,
    /// Unique per-boot identifier matching `StatusInfo.boot_id` and `ArrayEvent.boot_id`.
    pub boot_id: u64,
    /// The adopted (and post-fence, if applicable) config document.
    pub meta: ArrayMeta,
    /// Its committed seqno at boot.
    pub seqno: u64,
    /// True when the array was started strictly read-only.
    pub read_only: bool,
    /// Yields once crash recovery completes.
    pub waiter: BootWaiter,
}

pub(super) struct AssembledInfo {
    pub(super) vdev_sizes: Vec<u64>,
    pub(super) vdev_io_aligns: Vec<u32>,
    pub(super) vdev_names: Vec<String>,
    pub(super) vdev_guids: Vec<Guid>,
    pub(super) boot_id: u64,
    pub(super) meta: ArrayMeta,
    pub(super) seqno: u64,
    pub(super) read_only: bool,
}

#[derive(Debug, Clone, Copy)]
pub struct RecoveryOutcome {
    pub recovered_regions: u64,
    pub was_clean: bool,
}

pub struct BootWaiter {
    pub(super) rx: mpsc::Receiver<Result<RecoveryOutcome, String>>,
}

impl BootWaiter {
    pub fn wait(&self) -> Result<RecoveryOutcome> {
        match self.rx.recv() {
            Ok(res) => res.map_err(|e| anyhow::anyhow!("{e}")),
            Err(_) => Err(anyhow::anyhow!("coordinator died during recovery")),
        }
    }

    pub fn wait_timeout(&self, timeout: std::time::Duration) -> Option<Result<RecoveryOutcome>> {
        match self.rx.recv_timeout(timeout) {
            Ok(res) => Some(res.map_err(|e| anyhow::anyhow!("{e}"))),
            Err(mpsc::RecvTimeoutError::Timeout) => None,
            Err(mpsc::RecvTimeoutError::Disconnected) => {
                Some(Err(anyhow::anyhow!("coordinator died during recovery")))
            }
        }
    }
}

/// A matched in-flight `ReplacementMeta` spare discovered on boot, queued to
/// resume from `cursor_granule` via `ArrayCore::replace_disk_at_cursor` once
/// dirty-region recovery finishes.
#[derive(Debug, Clone)]
pub(super) struct PendingResumeRebuild {
    pub(super) member_name: String,
    pub(super) dref: DiskRef,
    pub(super) role: MemberRole,
    pub(super) old_guid: Guid,
    pub(super) spare_guid: Guid,
    pub(super) cursor_granule: u64,
    pub(super) spare_path: PathBuf,
}

pub(super) struct BootAssembly {
    pub(super) core: Rc<Core>,
    pub(super) info: AssembledInfo,
    pub(super) started_at: Instant,
    pub(super) offload: OffloadPool,
    pub(super) mirror: ConfigMirror<WindowedDev<UringDev>, PosixHostConfigStore>,
    pub(super) fanout: BTreeMap<Guid, (UringSlice, MetaGeometry)>,
    pub(super) dev_paths: BTreeMap<Guid, String>,
    pub(super) meta_paths: BTreeMap<Guid, PathBuf>,
    pub(super) dev_inodes: BTreeMap<Guid, (u64, u64)>,
    pub(super) dev_telemetry: BTreeMap<DiskRef, Arc<AtomicDiskTelemetry>>,
    pub(super) failure_reasons: BTreeMap<Guid, FailureReason>,
    pub(super) iparams: IntentParams,
    pub(super) parity_cover: u64,
    pub(super) scrub_total_granules: u64,
    pub(super) read_only: bool,
    pub(super) read_only_was_clean: bool,
    pub(super) offarray_meta_dir: Option<PathBuf>,
    pub(super) clean_flag_only: bool,
    pub(super) offarray_policy: OffArrayIntentErrorPolicy,
    pub(super) config_redundancy_warning: Option<String>,
    pub(super) offarray_intent_inodes: BTreeMap<u16, (u64, u64)>,
    pub(super) resume_rebuild: Option<PendingResumeRebuild>,
}

/// Generate a unique monotonic per-boot identifier (epoch millis mixed with a
/// process-local counter so rapid test boots never collide).
pub(super) fn generate_boot_id() -> u64 {
    static BOOT_SEQ: AtomicU64 = AtomicU64::new(0);
    let now_ms = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as u64;
    let seq = BOOT_SEQ.fetch_add(1, Ordering::Relaxed);
    now_ms.wrapping_add(seq)
}

/// Ephemeral unlinked backing file for `OffArray --clean-flag-only` intent logs.
pub(super) fn make_ephemeral_intent_dev(min_len: u64, reactor: &UringReactor) -> Result<UringDev> {
    static EPHEMERAL_SEQ: AtomicU64 = AtomicU64::new(0);
    let seq = EPHEMERAL_SEQ.fetch_add(1, Ordering::Relaxed);
    let len = align_up(min_len.max(PAGE_SIZE as u64), PAGE_SIZE as u64);
    let path = std::env::temp_dir().join(format!(
        "ferraid-cleanflag-intent-{}-{seq}.img",
        std::process::id()
    ));
    let f = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(true)
        .open(&path)
        .with_context(|| format!("create ephemeral intent file {}", path.display()))?;
    f.set_len(len)
        .with_context(|| format!("size ephemeral intent file {}", path.display()))?;
    drop(f);
    let dev = UringDev::open(&path, reactor.clone())
        .with_context(|| format!("open ephemeral intent file {}", path.display()))?;
    let _ = std::fs::remove_file(&path);
    Ok(dev)
}

/// Scan `devices` (excluding paths already opened as assembled members) for a
/// present replacement spare matching one of `meta.replacements` by its anchor
/// `(array_guid, disk_guid == r.new)` (whole-disk or GPT Partition 2).
fn detect_present_resume_rebuild(
    devices: &[PathBuf],
    meta: &ArrayMeta,
    used_inodes: &BTreeSet<(u64, u64)>,
) -> Option<PendingResumeRebuild> {
    if meta.replacements.is_empty() {
        return None;
    }

    let mut unused_paths = Vec::new();
    for path in devices {
        let Ok(canon) = std::fs::canonicalize(path) else {
            continue;
        };
        let Ok(md) = std::fs::metadata(&canon) else {
            continue;
        };
        if used_inodes.contains(&(md.dev(), md.ino())) {
            continue;
        }
        unused_paths.push(canon);
    }
    if unused_paths.is_empty() {
        return None;
    }

    for r in &meta.replacements {
        let Some((old_m, dref)) = meta.members_with_refs().find(|(m, _)| m.guid == r.old) else {
            continue;
        };
        for spare_path in &unused_paths {
            if path_carries_spare_anchor(spare_path, meta.array_guid, r.new) {
                return Some(PendingResumeRebuild {
                    member_name: old_m.name.clone(),
                    dref,
                    role: r.role,
                    old_guid: r.old,
                    spare_guid: r.new,
                    cursor_granule: r.cursor_granule,
                    spare_path: spare_path.clone(),
                });
            }
        }
    }
    None
}

fn path_carries_spare_anchor(path: &Path, array_guid: Guid, spare_guid: Guid) -> bool {
    let Ok(fdev) = FileDev::open(path, false) else {
        return false;
    };
    if let Ok(Some(anchor)) = smol::block_on(probe_anchor(&fdev))
        && anchor.array_guid == array_guid
        && anchor.disk_guid == spare_guid
    {
        return true;
    }
    // Also check ParityMeta GPT Partition 2 inside whole-disk / `.img` spares.
    let Ok(file) = File::open(path) else {
        return false;
    };
    let Ok(geo) = backing_geometry(&file) else {
        return false;
    };
    let lbs = 1u64 << geo.logical_bs_shift;
    let gpt = read_gpt(&file, geo.size_bytes, lbs)
        .ok()
        .flatten()
        .or_else(|| {
            if lbs == 512 {
                read_gpt(&file, geo.size_bytes, 4096).ok().flatten()
            } else {
                None
            }
        });
    if let Some(table) = gpt {
        for p2 in table.find_by_type(&FERRAID_META_TYPE_GUID_BYTES) {
            let p2_start = p2.start_bytes(table.logical_bs);
            let p2_len = p2.len_bytes(table.logical_bs);
            if p2_start.saturating_add(p2_len) <= fdev.len_bytes()
                && let Ok(win) = WindowedDev::new(&fdev, p2_start, p2_len)
                && let Ok(Some(anchor)) = smol::block_on(probe_anchor(&win))
                && anchor.array_guid == array_guid
                && anchor.disk_guid == spare_guid
            {
                return true;
            }
        }
    }
    false
}

/// Assemble the pool across `TailAll`, `ParityMeta`, or `OffArray`, construct
/// the per-array [`OffloadPool`] wired into [`PosixHostConfigStore::with_offload`],
/// wrap every member and intent log in [`MeteredUringDev`] sharing one
/// `Arc<AtomicDiskTelemetry>` per physical disk, and build the live [`Core`].
///
/// Leaves `channel`'s eventfd armed on `reactor` with `doorbell_buf` so the
/// coordinator service loop can enter immediately upon return.
pub(super) fn assemble_core(
    devices: &[PathBuf],
    opts: &StartOptions,
    reactor: &UringReactor,
    exe: &Rc<smol::LocalExecutor<'static>>,
    channel: &Arc<DoorbellChannel<CoordMsg>>,
    doorbell_buf: &mut Box<u64>,
) -> Result<BootAssembly> {
    let started_at = Instant::now();
    let boot_id = generate_boot_id();
    let offload =
        OffloadPool::new(DEFAULT_OFFLOAD_WORKERS).context("create coordinator offload pool")?;
    let reactor_rc = Rc::new(reactor.clone());
    let mut assembly = crate::storage::discovery::assemble_with_options(
        devices,
        &opts.to_assemble_options(),
        &reactor_rc,
    )?;

    // Arm the coordinator's wakeup eventfd now so offloaded host-config futures
    // driven during boot wake `UringReactor::submit_and_drain` immediately.
    reactor.arm_doorbell(
        channel.eventfd_raw(),
        &mut **doorbell_buf as *mut u64 as *mut u8,
    )?;

    let mut meta = assembly.meta.clone();
    let mut seqno = assembly.seqno;
    let initial_seqno = seqno;

    // Wire the bounded OffloadPool into PosixHostConfigStore so all runtime
    // host config reads/writes and secondary mirror fan-out run off the
    // coordinator event loop.
    let mirror = if assembly.mirror.host().is_enabled() {
        let offloaded_host = assembly.mirror.host().clone().with_offload(offload.clone());
        let active_disks: Vec<(WindowedDev<UringDev>, MetaGeometry)> = assembly
            .data
            .iter()
            .chain(assembly.parity.iter())
            .filter(|md| md.member.state == MemberState::Ok && !md.standin)
            .filter_map(|md| {
                let (slice, geom) = md.meta.as_ref()?;
                if meta.metadata_mode == MetadataMode::ParityMeta
                    && md.member.role == MemberRole::Data
                {
                    return None;
                }
                Some((slice.clone(), *geom))
            })
            .map(|(slice, geom)| {
                slice
                    .to_window()
                    .map(|w| (w, geom))
                    .map_err(|e| anyhow::anyhow!("config window build failed: {e}"))
            })
            .collect::<Result<Vec<_>>>()?;
        let expected_guid = meta.array_guid;
        let trust_host = opts.trust_host_config;
        let rebuilt =
            drive_to_completion_with_doorbell(exe, reactor, channel, doorbell_buf, async move {
                ConfigMirror::read_agree_with_host(
                    active_disks,
                    offloaded_host,
                    Some(&expected_guid),
                    trust_host,
                )
                .await
                .map_err(|e| anyhow::anyhow!("re-bind offloaded host config mirror: {e}"))
            })??;
        debug_assert_eq!(rebuilt.seqno(), seqno);
        rebuilt
    } else {
        assembly.mirror
    };

    let clean_flag_pre_clean =
        if meta.metadata_mode == MetadataMode::OffArray && opts.clean_flag_only {
            let meta_dir = assembly
                .offarray_meta_dir
                .as_ref()
                .ok_or_else(|| anyhow::anyhow!("OffArray assembly missing offarray_meta_dir"))?;
            matches!(
                read_clean_state(meta_dir)?,
                Some(st) if st.clean && st.seqno == initial_seqno
            )
        } else {
            false
        };

    // ---- Pre-write degraded parity fencing & pending identity refreshes ----
    // When starting R/W degraded with an absent parity member, durably mark it
    // Failed and increment its `parity_epoch` before any guest write can occur,
    // preventing a stale replugged parity disk from later claiming a clean log.
    let absent_ok_parity: Vec<Guid> = if opts.allow_degraded {
        assembly
            .parity
            .iter()
            .filter(|md| md.absent_ok && md.member.state == MemberState::Ok)
            .map(|md| md.member.guid)
            .collect()
    } else {
        Vec::new()
    };
    let has_fence = !absent_ok_parity.is_empty();
    let has_refreshes = !assembly.pending_identity_refreshes.is_empty();

    let mirror = if !opts.read_only && (has_refreshes || has_fence) {
        if has_fence {
            let mut preview = mirror.current();
            preview
                .fence_absent_parity_for_rw_degraded(&absent_ok_parity)
                .map_err(|e| anyhow::anyhow!("fence absent parity members: {e}"))?;
        }
        let refreshes = assembly.pending_identity_refreshes.clone();
        let fence_guids = absent_ok_parity.clone();
        let (mirror, new_seqno) =
            drive_to_completion_with_doorbell(exe, reactor, channel, doorbell_buf, async move {
                let s = mirror
                    .update(|m| {
                        for binding in &refreshes {
                            if let Some(mm) =
                                m.members.iter_mut().find(|x| x.guid == binding.member_guid)
                                && let Some(ref mut id) = mm.identity
                            {
                                binding.apply_refresh(id);
                            }
                        }
                        if !fence_guids.is_empty() {
                            let _ = m.fence_absent_parity_for_rw_degraded(&fence_guids);
                        }
                    })
                    .await
                    .map_err(|e| anyhow::anyhow!("pre-write boot config commit failed: {e}"))?;
                Ok::<_, anyhow::Error>((mirror, s))
            })??;
        meta = mirror.current();
        seqno = new_seqno;
        if has_fence {
            log::warn!(
                "fenced {} absent parity member(s) for degraded R/W boot (committed config seqno {seqno})",
                absent_ok_parity.len()
            );
        }
        for md in &mut assembly.data {
            if let Some(updated) = meta.member(md.member.guid) {
                md.member = updated.clone();
            }
        }
        for md in &mut assembly.parity {
            if let Some(updated) = meta.member(md.member.guid) {
                md.member = updated.clone();
                if md.member.state == MemberState::Failed {
                    md.absent_ok = false;
                }
            }
        }
        mirror
    } else {
        if opts.read_only && (has_fence || has_refreshes) {
            log::info!(
                "read-only boot: skipping degraded parity fencing ({} absent) and {} pending identity refresh(es)",
                absent_ok_parity.len(),
                assembly.pending_identity_refreshes.len()
            );
        }
        mirror
    };

    let layout = meta
        .to_layout()
        .map_err(|e| anyhow::anyhow!("config geometry: {e}"))?;
    let array_guid = meta.array_guid;
    let uuid = array_guid.uuid16();

    // Per-member lock-free OS latency blocks (keyed by DiskRef, shared across
    // payload + intent + config handles for each physical disk and peeked by
    // `ferraid-obs` across threads).
    let mut dev_telemetry: BTreeMap<DiskRef, Arc<AtomicDiskTelemetry>> = BTreeMap::new();

    // Data members: payload windows wrapped in MeteredUringDev(IoClass::Data).
    let mut data: Vec<Dev> = Vec::with_capacity(assembly.data.len());
    let mut vdev_names: Vec<String> = Vec::with_capacity(assembly.data.len());
    let mut vdev_guids: Vec<Guid> = Vec::with_capacity(assembly.data.len());
    for (i, md) in assembly.data.iter().enumerate() {
        let telem = Arc::new(AtomicDiskTelemetry::new(started_at));
        dev_telemetry.insert(DiskRef::Data(i as u32), Arc::clone(&telem));
        let mdev = MeteredUringDev::with_telemetry(md.dev.clone(), telem, IoClass::Data);
        data.push(
            WindowedDev::new(mdev, md.payload_offset, md.payload_len)
                .map_err(|e| anyhow::anyhow!("data window {}: {e}", md.member.name))?,
        );
        vdev_names.push(md.member.name.clone());
        vdev_guids.push(md.member.guid);
    }
    let vdev_sizes: Vec<u64> = data.iter().map(BlockDev::len_bytes).collect();

    // Parity members: payload windows wrapped in MeteredUringDev(IoClass::Parity).
    let mut parity: Vec<Dev> = Vec::with_capacity(assembly.parity.len());
    let mut parity_telems: Vec<Arc<AtomicDiskTelemetry>> =
        Vec::with_capacity(assembly.parity.len());
    for (j, md) in assembly.parity.iter().enumerate() {
        let telem = Arc::new(AtomicDiskTelemetry::new(started_at));
        dev_telemetry.insert(DiskRef::Parity(j as u32), Arc::clone(&telem));
        parity_telems.push(Arc::clone(&telem));
        let mdev = MeteredUringDev::with_telemetry(md.dev.clone(), telem, IoClass::Parity);
        parity.push(
            WindowedDev::new(mdev, md.payload_offset, md.payload_len)
                .map_err(|e| anyhow::anyhow!("parity window {}: {e}", md.member.name))?,
        );
    }

    let io_align = data
        .iter()
        .chain(parity.iter())
        .map(|d| d.io_align() as u64)
        .max()
        .unwrap_or(BLOCK_ALIGN as u64)
        .max(2);
    let parity_cover = layout.required_parity_len_aligned(vdev_sizes.iter().copied(), io_align);

    enum IntentOpenPlan {
        Skip {
            name: String,
            reason: &'static str,
        },
        OnDiskSlice {
            slice: UringSlice,
            telem: Arc<AtomicDiskTelemetry>,
            expected: IntentParams,
            name: String,
        },
        OffArrayFile {
            path: PathBuf,
            telem: Arc<AtomicDiskTelemetry>,
            expected: IntentParams,
            name: String,
        },
        OffArrayCleanFlag {
            telem: Arc<AtomicDiskTelemetry>,
            expected: IntentParams,
            was_clean: bool,
            name: String,
        },
    }

    let mut plans: Vec<IntentOpenPlan> = Vec::with_capacity(assembly.parity.len());
    for (j, md) in assembly.parity.iter().enumerate() {
        let telem = Arc::clone(&parity_telems[j]);
        let expected = intent_params_with_epoch(
            uuid,
            layout.region_size(),
            parity_cover,
            md.member.parity_epoch,
        );
        if md.member.state == MemberState::Failed || md.standin {
            plans.push(IntentOpenPlan::Skip {
                name: md.member.name.clone(),
                reason: if md.standin {
                    "inert stand-in"
                } else {
                    "config failed"
                },
            });
            continue;
        }
        match meta.metadata_mode {
            MetadataMode::TailAll | MetadataMode::ParityMeta => {
                let (meta_slice, meta_geom) = md.meta.as_ref().ok_or_else(|| {
                    anyhow::anyhow!(
                        "parity member {} missing metadata container geometry",
                        md.member.name
                    )
                })?;
                let intent_off =
                    meta_slice
                        .base
                        .checked_add(meta_geom.usable())
                        .ok_or_else(|| {
                            anyhow::anyhow!("intent window offset overflow for {}", md.member.name)
                        })?;
                let intent_len = meta_geom.intent_window_len();
                plans.push(IntentOpenPlan::OnDiskSlice {
                    slice: UringSlice::new(meta_slice.dev.clone(), intent_off, intent_len),
                    telem,
                    expected,
                    name: md.member.name.clone(),
                });
            }
            MetadataMode::OffArray => {
                let meta_dir = assembly
                    .offarray_meta_dir
                    .as_ref()
                    .ok_or_else(|| anyhow::anyhow!("OffArray missing offarray_meta_dir"))?;
                if opts.clean_flag_only {
                    plans.push(IntentOpenPlan::OffArrayCleanFlag {
                        telem,
                        expected,
                        was_clean: clean_flag_pre_clean && !has_fence,
                        name: md.member.name.clone(),
                    });
                } else {
                    plans.push(IntentOpenPlan::OffArrayFile {
                        path: offarray_intent_path(meta_dir, j),
                        telem,
                        expected,
                        name: md.member.name.clone(),
                    });
                }
            }
        }
    }

    struct OpenedIntents {
        intents: Vec<Option<IntentLog<Dev>>>,
        read_only_was_clean: bool,
        offarray_intent_inodes: BTreeMap<u16, (u64, u64)>,
    }

    let read_only = opts.read_only;
    let reactor_for_intents = reactor.clone();
    let OpenedIntents {
        intents,
        read_only_was_clean,
        offarray_intent_inodes,
    } = drive_to_completion_with_doorbell(exe, reactor, channel, doorbell_buf, async move {
        let mut intents = Vec::with_capacity(plans.len());
        let mut ro_clean = true;
        let mut intent_inodes: BTreeMap<u16, (u64, u64)> = BTreeMap::new();
        for (j, plan) in plans.into_iter().enumerate() {
            match plan {
                IntentOpenPlan::Skip { name, reason } => {
                    log::warn!(
                        "holding parity member {name} inactive ({reason}) — skipping intent-log IO"
                    );
                    intents.push(None);
                }
                IntentOpenPlan::OnDiskSlice {
                    slice,
                    telem,
                    expected,
                    name,
                } => {
                    let mk_win = || -> Result<Dev> {
                        let mdev = MeteredUringDev::with_telemetry(
                            slice.dev.clone(),
                            Arc::clone(&telem),
                            IoClass::Intent,
                        );
                        WindowedDev::new(mdev, slice.base, slice.len)
                            .map_err(|e| anyhow::anyhow!("intent window {name}: {e}"))
                    };
                    match open_parity_intent(mk_win()?, uuid, Some(&expected)).await? {
                        Some(log) => {
                            if !log.was_clean_shutdown() || !log.dirty_regions().is_empty() {
                                ro_clean = false;
                            }
                            intents.push(Some(log));
                        }
                        None if read_only => {
                            log::warn!(
                                "read-only boot: parity member {name} has missing/stale intent log \
                                 (expected parity_epoch={}); holding parity failed without modifying disk",
                                expected.parity_epoch()
                            );
                            ro_clean = false;
                            intents.push(None);
                        }
                        None => {
                            log::warn!(
                                "parity disk {name}: no valid intent log; recreating all-dirty \
                                 at parity_epoch={}",
                                expected.parity_epoch()
                            );
                            let log = format_parity_intent(mk_win()?, &expected)
                                .await
                                .with_context(|| format!("recreate intent log {name}"))?;
                            intents.push(Some(log));
                        }
                    }
                }
                IntentOpenPlan::OffArrayFile {
                    path,
                    telem,
                    expected,
                    name,
                } => {
                    let req_len = expected.device_len_required();
                    if read_only {
                        let existing_ok = std::fs::metadata(&path)
                            .ok()
                            .is_some_and(|m| m.is_file() && m.len() >= req_len);
                        if !existing_ok {
                            log::warn!(
                                "read-only boot: off-array intent file {} for {name} missing or \
                                 too small; holding parity failed without creating file",
                                path.display()
                            );
                            ro_clean = false;
                            intents.push(None);
                            continue;
                        }
                        let idev = UringDev::open(&path, reactor_for_intents.clone())
                            .with_context(|| {
                                format!("open off-array intent file {}", path.display())
                            })?;
                        let len = idev.len_bytes();
                        let mdev = MeteredUringDev::with_telemetry(idev, telem, IoClass::Intent);
                        let win = WindowedDev::new(mdev, 0, len)
                            .map_err(|e| anyhow::anyhow!("intent window {name}: {e}"))?;
                        match open_parity_intent(win, uuid, Some(&expected)).await? {
                            Some(log) => {
                                if !log.was_clean_shutdown() || !log.dirty_regions().is_empty() {
                                    ro_clean = false;
                                }
                                intents.push(Some(log));
                            }
                            None => {
                                log::warn!(
                                    "read-only boot: off-array intent file {} for {name} is \
                                     invalid/stale; holding parity failed without mutating file",
                                    path.display()
                                );
                                ro_clean = false;
                                intents.push(None);
                            }
                        }
                    } else {
                        ensure_offarray_intent_file(&path, req_len)?;
                        let idev = UringDev::open(&path, reactor_for_intents.clone())
                            .with_context(|| {
                                format!("open off-array intent file {}", path.display())
                            })?;
                        let idev_ino = idev.dev_inode();
                        let len = idev.len_bytes();
                        let mk_win = || -> Result<Dev> {
                            let mdev = MeteredUringDev::with_telemetry(
                                idev.clone(),
                                Arc::clone(&telem),
                                IoClass::Intent,
                            );
                            WindowedDev::new(mdev, 0, len)
                                .map_err(|e| anyhow::anyhow!("intent window {name}: {e}"))
                        };
                        match open_parity_intent(mk_win()?, uuid, Some(&expected)).await? {
                            Some(log) => {
                                if let Some(ino) = idev_ino {
                                    intent_inodes.insert(j as u16, ino);
                                }
                                intents.push(Some(log));
                            }
                            None => {
                                log::warn!(
                                    "off-array parity {name}: recreating {} all-dirty at parity_epoch={}",
                                    path.display(),
                                    expected.parity_epoch()
                                );
                                let log = format_parity_intent(mk_win()?, &expected)
                                    .await
                                    .with_context(|| {
                                        format!("format off-array intent file {}", path.display())
                                    })?;
                                if let Some(ino) = idev_ino {
                                    intent_inodes.insert(j as u16, ino);
                                }
                                intents.push(Some(log));
                            }
                        }
                    }
                }
                IntentOpenPlan::OffArrayCleanFlag {
                    telem,
                    expected,
                    was_clean,
                    name,
                } => {
                    let req_len = expected.device_len_required();
                    let edev = make_ephemeral_intent_dev(req_len, &reactor_for_intents)?;
                    let len = edev.len_bytes();
                    let mdev = MeteredUringDev::with_telemetry(edev, telem, IoClass::Intent);
                    let win = WindowedDev::new(mdev, 0, len)
                        .map_err(|e| anyhow::anyhow!("ephemeral intent window {name}: {e}"))?;
                    if was_clean {
                        let log = IntentLog::create(win, expected)
                            .await
                            .with_context(|| format!("init clean-flag intent {name}"))?;
                        intents.push(Some(log));
                    } else {
                        ro_clean = false;
                        let log = format_parity_intent(win, &expected)
                            .await
                            .with_context(|| format!("init dirty clean-flag intent {name}"))?;
                        intents.push(Some(log));
                    }
                }
            }
        }
        Ok::<_, anyhow::Error>(OpenedIntents {
            intents,
            read_only_was_clean: ro_clean,
            offarray_intent_inodes: intent_inodes,
        })
    })??;

    let intent_missing: Vec<bool> = intents.iter().map(Option::is_none).collect();
    let core: Rc<Core> = ArrayCore::new_with_optional_intents(layout, data, parity, intents)
        .map_err(|e| anyhow::anyhow!("array assembly failed: {e}"))?;

    if meta.metadata_mode == MetadataMode::OffArray {
        for j in 0..assembly.parity.len() {
            core.set_parity_intent_location(j, IntentLocation::OffArray, opts.offarray_policy);
        }
    }

    let mut failure_reasons: BTreeMap<Guid, FailureReason> = BTreeMap::new();
    for (i, md) in assembly.data.iter().enumerate() {
        let dref = DiskRef::Data(i as u32);
        if md.standin {
            log::warn!(
                "data member {} is absent (inert stand-in) — reads reconstruct via parity; \
                 `replace` it to restore redundancy",
                md.member.name
            );
            core.mark_absent(dref);
            failure_reasons.insert(md.member.guid, FailureReason::AbsentOnBoot);
        } else if md.member.state == MemberState::Failed {
            log::warn!(
                "holding data member {} failed — reads reconstruct via parity; \
                 `replace`/`reattach` it to restore redundancy",
                md.member.name
            );
            core.fail_disk(dref);
            failure_reasons.insert(md.member.guid, FailureReason::ConfigFailed);
        }
    }
    for (j, md) in assembly.parity.iter().enumerate() {
        let dref = DiskRef::Parity(j as u32);
        if md.standin && md.member.state == MemberState::Ok && opts.read_only {
            core.mark_absent(dref);
            failure_reasons.insert(md.member.guid, FailureReason::AbsentOnBoot);
        } else if md.member.state == MemberState::Failed || md.standin || intent_missing[j] {
            core.fail_disk(dref);
            let reason = if md.standin {
                FailureReason::AbsentOnBoot
            } else {
                FailureReason::ConfigFailed
            };
            failure_reasons.insert(md.member.guid, reason);
        }
    }

    if meta.metadata_mode == MetadataMode::OffArray
        && opts.clean_flag_only
        && !opts.read_only
        && let Some(ref meta_dir) = assembly.offarray_meta_dir
    {
        mark_dirty_for_boot(meta_dir, seqno)?;
    }

    let parity_cover = core.parity_cover();
    let scrub_total_granules = parity_cover.div_ceil(core.layout().granule_size());
    let iparams = intent_params(uuid, layout.region_size(), parity_cover);

    let vdev_io_aligns: Vec<u32> = (0..vdev_sizes.len())
        .map(|i| core.vdev_io_align(i).unwrap_or(512))
        .collect();

    let fanout: BTreeMap<Guid, (UringSlice, MetaGeometry)> = assembly
        .data
        .iter()
        .chain(assembly.parity.iter())
        .filter(|md| md.member.state == MemberState::Ok && !md.standin)
        .filter_map(|md| {
            let (slice, geom) = md.meta.as_ref()?;
            if meta.metadata_mode == MetadataMode::ParityMeta && md.member.role == MemberRole::Data
            {
                return None;
            }
            Some((md.member.guid, (slice.clone(), *geom)))
        })
        .collect();
    let dev_paths: BTreeMap<Guid, String> = assembly
        .data
        .iter()
        .chain(assembly.parity.iter())
        .map(|md| (md.member.guid, md.path.display().to_string()))
        .collect();
    let meta_paths: BTreeMap<Guid, PathBuf> = assembly
        .data
        .iter()
        .chain(assembly.parity.iter())
        .filter_map(|md| md.meta_path.as_ref().map(|p| (md.member.guid, p.clone())))
        .collect();
    let dev_inodes: BTreeMap<Guid, (u64, u64)> = assembly
        .data
        .iter()
        .chain(assembly.parity.iter())
        .filter(|md| !md.standin)
        .filter_map(|md| md.dev.dev_inode().map(|ino| (md.member.guid, ino)))
        .collect();

    // Check if any in-flight ReplacementMeta has a present matching spare to
    // resume from `cursor_granule` after boot recovery finishes.
    let resume_rebuild = if !opts.read_only {
        let used_inodes: BTreeSet<(u64, u64)> = dev_inodes.values().copied().collect();
        detect_present_resume_rebuild(devices, &meta, &used_inodes)
    } else {
        None
    };

    let info = AssembledInfo {
        vdev_sizes,
        vdev_io_aligns,
        vdev_names,
        vdev_guids,
        boot_id,
        meta,
        seqno,
        read_only: opts.read_only,
    };

    Ok(BootAssembly {
        core,
        info,
        started_at,
        offload,
        mirror,
        fanout,
        dev_paths,
        meta_paths,
        dev_inodes,
        dev_telemetry,
        failure_reasons,
        iparams,
        parity_cover,
        scrub_total_granules,
        read_only: opts.read_only,
        read_only_was_clean,
        offarray_meta_dir: assembly.offarray_meta_dir,
        clean_flag_only: opts.clean_flag_only,
        offarray_policy: opts.offarray_policy,
        config_redundancy_warning: assembly.config_redundancy_warning,
        offarray_intent_inodes,
        resume_rebuild,
    })
}

/// Drive one pure-io_uring future to completion on the (otherwise idle)
/// executor+reactor.
pub(crate) fn drive_to_completion<T: 'static>(
    exe: &Rc<smol::LocalExecutor<'static>>,
    reactor: &UringReactor,
    fut: impl std::future::Future<Output = T> + 'static,
) -> Result<T> {
    let slot: Rc<std::cell::RefCell<Option<T>>> = Rc::new(std::cell::RefCell::new(None));
    {
        let slot = slot.clone();
        exe.spawn(async move {
            *slot.borrow_mut() = Some(fut.await);
        })
        .detach();
    }
    loop {
        while exe.try_tick() {}
        if let Some(v) = slot.borrow_mut().take() {
            return Ok(v);
        }
        if !reactor.has_inflight() {
            anyhow::bail!("stalled with no in-flight IO");
        }
        if let Err(e) = reactor.submit_and_drain() {
            reactor.cancel_and_drain();
            return Err(e);
        }
    }
}

/// Drive one future that may await both io_uring ops and offloaded `OffloadPool`
/// tasks to completion while the coordinator doorbell eventfd is armed on
/// `reactor`.
fn drive_to_completion_with_doorbell<T: 'static>(
    exe: &Rc<smol::LocalExecutor<'static>>,
    reactor: &UringReactor,
    channel: &Arc<DoorbellChannel<CoordMsg>>,
    doorbell_buf: &mut Box<u64>,
    fut: impl std::future::Future<Output = T> + 'static,
) -> Result<T> {
    let slot: Rc<std::cell::RefCell<Option<T>>> = Rc::new(std::cell::RefCell::new(None));
    let wrapped = wake_doorbell(channel.doorbell(), fut);
    {
        let slot = slot.clone();
        exe.spawn(async move {
            *slot.borrow_mut() = Some(wrapped.await);
        })
        .detach();
    }
    loop {
        while exe.try_tick() {}
        if let Some(v) = slot.borrow_mut().take() {
            return Ok(v);
        }
        match reactor.submit_and_drain() {
            Ok(doorbell_fired) => {
                if doorbell_fired {
                    reactor.arm_doorbell(
                        channel.eventfd_raw(),
                        &mut **doorbell_buf as *mut u64 as *mut u8,
                    )?;
                }
            }
            Err(e) => {
                reactor.cancel_and_drain();
                return Err(e);
            }
        }
    }
}
