//! One-shot boot/assembly: turns member device paths into a live [`ArrayCore`]
//! wrapped in [`MeteredUringDev`]s plus coordinator-owned config, intent, and
//! lock-free atomic telemetry state, run once on the coordinator thread before
//! the service loop starts.

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::rc::Rc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, mpsc};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result};
use ferraid_core::array::{ArrayCore, ExternalIntentErrorPolicy, IntentLocation};
use ferraid_core::blockdev::{BLOCK_ALIGN, BlockDev};
use ferraid_core::dev_adapters::WindowedDev;
use ferraid_core::disk_ref::DiskRef;
use ferraid_core::intent::{IntentLog, IntentParams};
use ferraid_core::meta::{ArrayMeta, Guid, MemberState, MetadataMode};
use ferraid_proto::status::FailureReason;
use ferraid_proto::telemetry::IoClass;

use super::BootContext;
use super::config::{ConfigManager, MemberRuntime};
use super::mailbox::{CoordHandle, CoordMsg, DoorbellChannel, wake_doorbell};
use super::peek::PeekHandle;
use super::{Core, Dev};
use crate::disk::discovery::identity_bind::BindPolicy;
use crate::disk::discovery::{AssembleOptions, MatchedResumeSpare, ScanDirs, UringSlice};
use crate::disk::member_format::{
    ensure_external_intent_file, external_intent_path, format_parity_intent, intent_params,
    intent_params_with_epoch, open_parity_intent,
};
use crate::io::metered_dev::{AtomicDiskTelemetry, MeteredUringDev};
use crate::io::uring_dev::{UringDev, UringReactor};

/// Default bytes written between durable rebuild `cursor_granule` checkpoints (1 GiB).
pub const DEFAULT_REBUILD_CHECKPOINT_BYTES: u64 = 1 << 30;
/// Default wall-clock seconds between durable rebuild `cursor_granule` checkpoints (60 s).
pub const DEFAULT_REBUILD_CHECKPOINT_INTERVAL_SECS: u64 = 60;

/// Options controlling pool assembly, degraded parity fencing, `--read-only`
/// enforcement, external intent runtime behavior, and rebuild checkpointing in
/// [`super::spawn_with_options`].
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
    /// Override directory for external intent logs (`intent_p*.img`)
    /// (supported in both `Gpt` via `--intent-log-dir` and `External`).
    pub intent_log_dir: Option<PathBuf>,
    /// Policy overrides for stable-ID `DataDiskIdentity` binding.
    pub bind_policy: BindPolicy,
    /// Optional `ScanDirs` override for candidate scanning.
    pub scan_dirs: Option<ScanDirs>,
    /// External intent-log IO error policy (`DegradeIntent` default, or `FailClosed`).
    pub external_intent_policy: ExternalIntentErrorPolicy,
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
            intent_log_dir: self.intent_log_dir.clone(),
            bind_policy: self.bind_policy,
            scan_dirs: self.scan_dirs.clone(),
            ..AssembleOptions::default()
        }
    }
}

/// Per-data-vdev geometry and identity established at boot, in `DiskRef::Data` order.
#[derive(Debug, Clone)]
pub struct VdevSpec {
    pub name: String,
    pub guid: Guid,
    pub size_bytes: u64,
    pub io_align: u32,
}

pub struct CoordinatorBoot {
    pub handle: CoordHandle,
    /// Narrow non-blocking storage snapshot / telemetry / event handle
    /// passed directly to `ferraid-ipc`.
    pub peek: PeekHandle,
    pub join: std::thread::JoinHandle<Result<()>>,
    /// Data vdevs in `DiskRef::Data` order.
    pub vdevs: Vec<VdevSpec>,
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
    pub(super) vdevs: Vec<VdevSpec>,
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

pub(super) struct BootAssembly {
    pub(super) core: Rc<Core>,
    pub(super) config: Rc<ConfigManager>,
    pub(super) boot_ctx: BootContext,
    pub(super) info: AssembledInfo,
    pub(super) dev_telemetry: Rc<RefCell<BTreeMap<DiskRef, Arc<AtomicDiskTelemetry>>>>,
    pub(super) read_only_was_clean: bool,
    pub(super) resume_rebuild: Option<MatchedResumeSpare>,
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

/// Assemble the pool across [`MetadataMode::Gpt`] or [`MetadataMode::External`],
/// enable offloaded host-config execution on [`PosixHostConfigStore`], wrap
/// every member and intent log in [`MeteredUringDev`] sharing one
/// `Arc<AtomicDiskTelemetry>` per physical disk, and build the live [`Core`],
/// [`ConfigManager`], and [`BootContext`].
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
    let reactor_rc = Rc::new(reactor.clone());
    let mut assembly = crate::disk::discovery::assemble_with_options(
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

    // Probe external config redundancy before enabling offloaded host-config
    // execution (once enabled, `PosixHostConfigStore::check_external_redundancy`
    // avoids synchronous fs probes).
    let boot_single_config_copy = assembly.meta.metadata_mode == MetadataMode::External
        && assembly.mirror.host().check_external_redundancy().is_some();

    // Enable offloaded host-config execution on PosixHostConfigStore so runtime
    // host config reads/writes and secondary mirror fan-out never block the
    // coordinator event loop.
    if assembly.mirror.host().is_enabled() {
        assembly.mirror.host_mut().enable_offload();
    }
    let mirror = assembly.mirror;

    // ---- Pre-write degraded parity fencing & grown-disk length refreshes ----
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
        let (mirror, new_seqno) = drive_to_completion_with_doorbell(
            exe,
            reactor,
            Some((channel, doorbell_buf)),
            async move {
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
            },
        )??;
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
    for (i, md) in assembly.data.iter().enumerate() {
        let telem = Arc::new(AtomicDiskTelemetry::new(started_at));
        dev_telemetry.insert(DiskRef::Data(i as u32), Arc::clone(&telem));
        let mdev = MeteredUringDev::with_telemetry(md.dev.clone(), telem, IoClass::Data);
        data.push(
            WindowedDev::new(mdev, md.payload_offset, md.payload_len)
                .map_err(|e| anyhow::anyhow!("data window {}: {e}", md.member.name))?,
        );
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
        ExternalFile {
            path: PathBuf,
            telem: Arc<AtomicDiskTelemetry>,
            expected: IntentParams,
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
        if let Some(ref meta_dir) = assembly.intent_log_dir {
            plans.push(IntentOpenPlan::ExternalFile {
                path: external_intent_path(meta_dir, j),
                telem,
                expected,
                name: md.member.name.clone(),
            });
        } else {
            let (meta_slice, meta_geom) = md.meta.as_ref().ok_or_else(|| {
                anyhow::anyhow!(
                    "parity member {} missing Partition 2 metadata container geometry",
                    md.member.name
                )
            })?;
            let intent_off = meta_slice.base;
            let intent_len = meta_geom.intent_window_len();
            plans.push(IntentOpenPlan::OnDiskSlice {
                slice: UringSlice::new(meta_slice.dev.clone(), intent_off, intent_len),
                telem,
                expected,
                name: md.member.name.clone(),
            });
        }
    }

    struct OpenedIntents {
        intents: Vec<Option<IntentLog<Dev>>>,
        read_only_was_clean: bool,
    }

    let read_only = opts.read_only;
    let reactor_for_intents = reactor.clone();
    let OpenedIntents {
        intents,
        read_only_was_clean,
    } = drive_to_completion_with_doorbell(
        exe,
        reactor,
        Some((channel, doorbell_buf)),
        async move {
            let mut intents = Vec::with_capacity(plans.len());
            let mut ro_clean = true;
            for plan in plans {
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
                    IntentOpenPlan::ExternalFile {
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
                                    "read-only boot: external intent file {} for {name} missing or \
                                     too small; holding parity failed without creating file",
                                    path.display()
                                );
                                ro_clean = false;
                                intents.push(None);
                                continue;
                            }
                        } else {
                            ensure_external_intent_file(&path, req_len)?;
                        }
                        let idev = UringDev::open(&path, reactor_for_intents.clone())
                            .with_context(|| {
                                format!("open external intent file {}", path.display())
                            })?;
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
                                if !log.was_clean_shutdown() || !log.dirty_regions().is_empty() {
                                    ro_clean = false;
                                }
                                intents.push(Some(log));
                            }
                            None if read_only => {
                                log::warn!(
                                    "read-only boot: external intent file {} for {name} is \
                                     invalid/stale; holding parity failed without mutating file",
                                    path.display()
                                );
                                ro_clean = false;
                                intents.push(None);
                            }
                            None => {
                                log::warn!(
                                    "external parity intent {name}: recreating {} all-dirty at parity_epoch={}",
                                    path.display(),
                                    expected.parity_epoch()
                                );
                                let log = format_parity_intent(mk_win()?, &expected)
                                    .await
                                    .with_context(|| {
                                        format!("format external intent file {}", path.display())
                                    })?;
                                intents.push(Some(log));
                            }
                        }
                    }
                }
            }
            Ok::<_, anyhow::Error>(OpenedIntents {
                intents,
                read_only_was_clean: ro_clean,
            })
        },
    )??;

    let intent_missing: Vec<bool> = intents.iter().map(Option::is_none).collect();
    let core: Rc<Core> = ArrayCore::new_with_optional_intents(layout, data, parity, intents)
        .map_err(|e| anyhow::anyhow!("array assembly failed: {e}"))?;

    if assembly.intent_log_dir.is_some() {
        for j in 0..assembly.parity.len() {
            core.set_parity_intent_location(
                j,
                IntentLocation::External,
                opts.external_intent_policy,
            );
        }
    }

    // Symmetric per-member runtime table (EVERY member: data and parity alike;
    // fanout holds present Ok non-standin Partition 2 replicas).
    let mut members: BTreeMap<Guid, MemberRuntime> = assembly
        .data
        .iter()
        .chain(assembly.parity.iter())
        .map(|md| {
            let fanout = (md.member.state == MemberState::Ok && !md.standin)
                .then(|| md.meta.as_ref().map(|(s, g)| (s.clone(), *g)))
                .flatten();
            (
                md.member.guid,
                MemberRuntime {
                    dev_path: md.path.display().to_string(),
                    meta_path: md.meta_path.clone(),
                    dev_inode: (!md.standin).then(|| md.dev.dev_inode()).flatten(),
                    fanout,
                    failure_reason: None,
                },
            )
        })
        .collect();

    for (i, md) in assembly.data.iter().enumerate() {
        let dref = DiskRef::Data(i as u32);
        if md.standin {
            log::warn!(
                "data member {} is absent (inert stand-in) — reads reconstruct via parity; \
                 `replace` it to restore redundancy",
                md.member.name
            );
            core.mark_absent(dref);
            if let Some(rt) = members.get_mut(&md.member.guid) {
                rt.failure_reason = Some(FailureReason::AbsentOnBoot);
            }
        } else if md.member.state == MemberState::Failed {
            log::warn!(
                "holding data member {} failed — reads reconstruct via parity; \
                 `replace`/`reattach` it to restore redundancy",
                md.member.name
            );
            core.fail_disk(dref);
            if let Some(rt) = members.get_mut(&md.member.guid) {
                rt.failure_reason = Some(FailureReason::ConfigFailed);
            }
        }
    }
    for (j, md) in assembly.parity.iter().enumerate() {
        let dref = DiskRef::Parity(j as u32);
        if md.standin && md.member.state == MemberState::Ok && opts.read_only {
            core.mark_absent(dref);
            if let Some(rt) = members.get_mut(&md.member.guid) {
                rt.failure_reason = Some(FailureReason::AbsentOnBoot);
            }
        } else if md.member.state == MemberState::Failed || md.standin || intent_missing[j] {
            core.fail_disk(dref);
            let reason = if md.standin {
                FailureReason::AbsentOnBoot
            } else {
                FailureReason::ConfigFailed
            };
            if let Some(rt) = members.get_mut(&md.member.guid) {
                rt.failure_reason = Some(reason);
            }
        }
    }

    let parity_cover = core.parity_cover();
    let granule_size = core.layout().granule_size();
    let scrub_total_granules = parity_cover.div_ceil(granule_size);
    let iparams = intent_params(uuid, layout.region_size(), parity_cover);

    let vdevs: Vec<VdevSpec> = assembly
        .data
        .iter()
        .enumerate()
        .map(|(i, md)| VdevSpec {
            name: md.member.name.clone(),
            guid: md.member.guid,
            size_bytes: vdev_sizes[i],
            io_align: core.vdev_io_align(i).unwrap_or(512),
        })
        .collect();

    let dev_telemetry = Rc::new(RefCell::new(dev_telemetry));
    let config = Rc::new(ConfigManager::new(
        mirror,
        meta.clone(),
        seqno,
        members,
        boot_single_config_copy,
        assembly.intent_log_dir.clone(),
        Some(channel.doorbell()),
    ));
    config.attach_telemetry(Rc::clone(&dev_telemetry));

    let checkpoint_bytes = opts
        .rebuild_checkpoint_bytes
        .unwrap_or(DEFAULT_REBUILD_CHECKPOINT_BYTES)
        .max(granule_size);
    let checkpoint_interval = Duration::from_secs(
        opts.rebuild_checkpoint_interval_secs
            .unwrap_or(DEFAULT_REBUILD_CHECKPOINT_INTERVAL_SECS)
            .max(1),
    );
    let boot_ctx = BootContext {
        array_guid,
        boot_id,
        started_at,
        vdevs: vdevs.clone(),
        iparams,
        parity_cover,
        scrub_total_granules,
        read_only: opts.read_only,
        intent_log_dir: assembly.intent_log_dir,
        rebuild_checkpoint_bytes: checkpoint_bytes,
        rebuild_checkpoint_interval: checkpoint_interval,
    };

    let info = AssembledInfo {
        vdevs,
        boot_id,
        meta,
        seqno,
        read_only: opts.read_only,
    };

    Ok(BootAssembly {
        core,
        config,
        boot_ctx,
        info,
        dev_telemetry,
        read_only_was_clean,
        resume_rebuild: assembly.resume_rebuild,
    })
}

/// Drive one pure-io_uring future to completion on the (otherwise idle)
/// executor+reactor.
pub(crate) fn drive_to_completion<T: 'static>(
    exe: &Rc<smol::LocalExecutor<'static>>,
    reactor: &UringReactor,
    fut: impl std::future::Future<Output = T> + 'static,
) -> Result<T> {
    drive_to_completion_with_doorbell(exe, reactor, None, fut)
}

/// Drive one future to completion on `exe` + `reactor`, optionally waking and
/// re-arming the coordinator doorbell eventfd for offloaded blocking tasks.
fn drive_to_completion_with_doorbell<T: 'static>(
    exe: &Rc<smol::LocalExecutor<'static>>,
    reactor: &UringReactor,
    mut doorbell: Option<(&Arc<DoorbellChannel<CoordMsg>>, &mut Box<u64>)>,
    fut: impl std::future::Future<Output = T> + 'static,
) -> Result<T> {
    let slot: Rc<std::cell::RefCell<Option<T>>> = Rc::new(std::cell::RefCell::new(None));
    {
        let slot = slot.clone();
        let db = doorbell.as_ref().map(|(ch, _)| ch.doorbell());
        exe.spawn(async move {
            let val = match db {
                Some(d) => wake_doorbell(d, fut).await,
                None => fut.await,
            };
            *slot.borrow_mut() = Some(val);
        })
        .detach();
    }
    loop {
        while exe.try_tick() {}
        if let Some(v) = slot.borrow_mut().take() {
            return Ok(v);
        }
        if doorbell.is_none() && !reactor.has_inflight() {
            anyhow::bail!("stalled with no in-flight IO");
        }
        match reactor.submit_and_drain() {
            Ok(doorbell_fired) => {
                if doorbell_fired && let Some((channel, doorbell_buf)) = doorbell.as_mut() {
                    reactor.arm_doorbell(
                        channel.eventfd_raw(),
                        doorbell_buf.as_mut() as *mut u64 as *mut u8,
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
