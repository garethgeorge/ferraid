//! One-shot boot/assembly: the sequence that turns a set of member device
//! PATHS into a live [`ArrayCore`] plus its coordinator-owned config/intent
//! state, run once on the coordinator thread before the service loop starts.
//!
//! The pool is assembled from the disks themselves — anchors give geometry,
//! the mirrored config gives membership/roles/state (the authority). Data
//! members get a zero-based USABLE-prefix window; each parity disk contributes
//! both its parity member (usable prefix) and its own write-intent log (tail
//! metadata window of the same disk). Every parity disk's intent log is opened
//! or, when it is missing / damaged / geometry-stale, recreated ALL-DIRTY so
//! the initial `recover()` rebuilds that disk's parity in full. The config's
//! durable Failed states are then applied to the core before recovery runs.
//!
//! All of this IO parks on the coordinator's own ring via
//! [`drive_to_completion`]; assembly MUST happen on the coordinator thread
//! because `UringDev` handles are `Rc`-based and cannot cross threads (which is
//! why only the paths reach this module). [`assemble_core`] performs the whole
//! sequence and returns a [`BootAssembly`]; the coordinator's `run` then reports
//! [`AssembledInfo`] back to the caller and builds its live state from the rest.

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::rc::Rc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc;

use anyhow::{Context, Result};
use ferraid_common::array::{ArrayCore, IntentLocation, OffArrayIntentErrorPolicy};
use ferraid_common::blockdev::{BLOCK_ALIGN, BlockDev};
use ferraid_common::config_store::ConfigMirror;
use ferraid_common::dev_adapters::WindowedDev;
use ferraid_common::disk_ref::DiskRef;
use ferraid_common::format::svp::PAGE_SIZE;
use ferraid_common::intent::{IntentLog, IntentParams};
use ferraid_common::layout::align_up;
use ferraid_common::meta::{ArrayMeta, Guid, MemberRole, MemberState, MetadataMode};
use ferraid_common::meta_region::MetaGeometry;

use super::{CoordHandle, Core, Dev};
use crate::discovery::identity_bind::BindPolicy;
use crate::discovery::{AssembleOptions, ScanDirs, UringSlice};
use crate::host_config::{PosixHostConfigStore, mark_dirty_for_boot, read_clean_state};
use crate::member_format::{
    ensure_offarray_intent_file, format_parity_intent, intent_params, intent_params_with_epoch,
    offarray_intent_path, open_parity_intent,
};
use crate::uring_dev::{UringDev, UringReactor};

/// Options controlling pool assembly, degraded parity fencing, `--read-only`
/// enforcement, and `OffArray` runtime behavior in
/// [`super::spawn_with_options`] / `array_target::start_array_with_options`.
#[derive(Debug, Clone, Default)]
pub struct StartOptions {
    /// Allow degraded assembly when data or parity members are missing/failed.
    pub allow_degraded: bool,
    /// Mount/serve the array strictly read-only (Design 01 §4.1):
    /// - No degraded parity fencing or `parity_epoch` bump.
    /// - No config roll-forward, identity refresh, or runtime-failure commits.
    /// - No intent-log recreation/mutation or boot recovery writes.
    /// - Guest writes (`WRITE`/`DISCARD`/`WRITE_ZEROES`) fail with `-EROFS`.
    /// - Mutating RPCs (`Fail`, `Replace`, `Reattach`, `Scrub`) are rejected.
    pub read_only: bool,
    /// Permit starting a `PoolLocality::Foreign` pool without prior
    /// `ferraidd import <pool>`. Defaults to `false`.
    pub allow_foreign: bool,
    /// Trust `HostConfigStore` over `MemberDisk` on equal-seqno divergence.
    pub trust_host_config: bool,
    /// Optional pool name or 64-hex GUID hint for host-store-only resolution
    /// (`OffArray` or `P=1` `ParityMeta` sole-parity-absent degraded boot).
    pub pool_hint: Option<String>,
    /// Override base directory for `PosixHostConfigStore` (defaults to
    /// `host_config::host_pools_dir(None)`).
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
    /// via atomic `clean_state.json` (Design 01 §2.3 item 3).
    pub clean_flag_only: bool,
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
    pub join: std::thread::JoinHandle<Result<()>>,
    /// vdev sizes = each data member's logical USABLE length (clamped to its
    /// recorded `MemberMeta::effective_usable()` so larger spares never
    /// silently grow a vdev or `parity_cover`), in `DiskRef::Data` order.
    pub vdev_sizes: Vec<u64>,
    /// Effective logical IO alignment per data vdev (`max(vdev_align,
    /// max_parity_align)`), in `DiskRef::Data` order — advertised via ublk
    /// `logical_bs_shift` so 4Kn / mixed block-size backing disks work cleanly.
    pub vdev_io_aligns: Vec<u32>,
    /// Data member names from the config, matching `vdev_sizes`.
    pub vdev_names: Vec<String>,
    /// The adopted (and post-fence, if applicable) config document.
    pub meta: ArrayMeta,
    /// Its committed seqno at boot.
    pub seqno: u64,
    /// True when the array was started strictly read-only.
    pub read_only: bool,
    /// Yields once crash recovery (which may be a multi-hour initial or
    /// post-grow parity sync) completes. `Status`/`Settle`-free admin
    /// traffic — `CoordMsg::Status` in particular — is served meanwhile.
    pub waiter: BootWaiter,
}

/// What the coordinator thread reports back once assembly succeeded and the
/// service loop is about to start (recovery still pending).
pub(super) struct AssembledInfo {
    pub(super) vdev_sizes: Vec<u64>,
    pub(super) vdev_io_aligns: Vec<u32>,
    pub(super) vdev_names: Vec<String>,
    pub(super) meta: ArrayMeta,
    pub(super) seqno: u64,
    pub(super) read_only: bool,
}

/// What the recovery driver reports once crash recovery completes.
#[derive(Debug, Clone, Copy)]
pub struct RecoveryOutcome {
    pub recovered_regions: u64,
    pub was_clean: bool,
}

/// One-shot waiter for recovery completion (a wrapper over the boot mpsc so
/// callers can poll `CoordHandle::status` for progress while they wait).
pub struct BootWaiter {
    pub(super) rx: mpsc::Receiver<Result<RecoveryOutcome, String>>,
}

impl BootWaiter {
    /// Block until recovery completes (or fails / is shut down mid-flight).
    pub fn wait(&self) -> Result<RecoveryOutcome> {
        match self.rx.recv() {
            Ok(res) => res.map_err(|e| anyhow::anyhow!("{e}")),
            Err(_) => Err(anyhow::anyhow!("coordinator died during recovery")),
        }
    }

    /// Wait up to `timeout`; `None` means recovery is still running.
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

/// Everything [`assemble_core`] produces that the coordinator's `run` still
/// needs after assembly: the built core, the [`AssembledInfo`] report (which
/// carries the data-member usable sizes), the config mirror, the live
/// fan-out and device-path maps, the intent params, the parity cover, and
/// the scrub granule total.
pub(super) struct BootAssembly {
    pub(super) core: Rc<Core>,
    pub(super) info: AssembledInfo,
    pub(super) mirror: ConfigMirror<WindowedDev<UringDev>, PosixHostConfigStore>,
    pub(super) fanout: BTreeMap<Guid, (UringSlice, MetaGeometry)>,
    pub(super) dev_paths: BTreeMap<Guid, String>,
    pub(super) meta_paths: BTreeMap<Guid, PathBuf>,
    pub(super) dev_inodes: BTreeMap<Guid, (u64, u64)>,
    pub(super) iparams: IntentParams,
    /// Parity cover in bytes: every parity member's usable prefix must be at
    /// least this (the replace pre-validation's size requirement for a
    /// parity spare).
    pub(super) parity_cover: u64,
    pub(super) scrub_total_granules: u64,
    pub(super) read_only: bool,
    pub(super) read_only_was_clean: bool,
    pub(super) offarray_meta_dir: Option<PathBuf>,
    pub(super) clean_flag_only: bool,
    pub(super) offarray_policy: OffArrayIntentErrorPolicy,
    pub(super) config_redundancy_warning: Option<String>,
    pub(super) offarray_intent_inodes: BTreeMap<u16, (u64, u64)>,
}

/// Ephemeral unlinked backing file for `OffArray --clean-flag-only` intent logs
/// (keeps `ArrayCore` uniform with zero `intent_p*.img` files in `meta_dir`).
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

/// Assemble the pool across `TailAll`, `ParityMeta`, or `OffArray`, apply
/// boot-time identity refreshes & degraded R/W parity fencing (when
/// `!opts.read_only`), open/prepare parity intent logs (respecting
/// `parity_epoch`, `--read-only`, `OffArray`, and `clean_flag_only`), and build
/// the live [`ArrayCore`].
/// One-shot, runs on the coordinator thread before the service loop.
pub(super) fn assemble_core(
    devices: &[PathBuf],
    opts: &StartOptions,
    reactor: &UringReactor,
    exe: &Rc<smol::LocalExecutor<'static>>,
) -> Result<BootAssembly> {
    let reactor_rc = Rc::new(reactor.clone());
    let mut assembly =
        crate::discovery::assemble_with_options(devices, &opts.to_assemble_options(), &reactor_rc)?;
    let mut meta = assembly.meta.clone();
    let mut seqno = assembly.seqno;
    let initial_seqno = seqno;

    // Sample `OffArray --clean-flag-only` state BEFORE any boot-time identity
    // refresh commit advances `seqno`.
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

    // ---- Boot fencing & pending identity refreshes (Doc 1 §4.1 Layer 1) ----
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
        // Pre-validate fence overflow before issuing any replica writes.
        if has_fence {
            let mut preview = assembly.mirror.current();
            preview
                .fence_absent_parity_for_rw_degraded(&absent_ok_parity)
                .map_err(|e| anyhow::anyhow!("fence absent parity members: {e}"))?;
        }
        let refreshes = assembly.pending_identity_refreshes.clone();
        let fence_guids = absent_ok_parity.clone();
        let mirror = assembly.mirror;
        let (mirror, new_seqno) = drive_to_completion(exe, reactor, async move {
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
        // Sync updated `MemberMeta` (including `Failed` state, bumped
        // `parity_epoch`, and refreshed identities) onto assembled descriptors.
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
        assembly.mirror
    };

    let layout = meta
        .to_layout()
        .map_err(|e| anyhow::anyhow!("config geometry: {e}"))?;
    let array_guid = meta.array_guid;
    let uuid = array_guid.uuid16();

    // Data members: payload windows `[payload_offset .. payload_offset + payload_len)`.
    let mut data: Vec<Dev> = Vec::with_capacity(assembly.data.len());
    let mut vdev_names: Vec<String> = Vec::with_capacity(assembly.data.len());
    for md in &assembly.data {
        data.push(
            WindowedDev::new(md.dev.clone(), md.payload_offset, md.payload_len)
                .map_err(|e| anyhow::anyhow!("data window {}: {e}", md.member.name))?,
        );
        vdev_names.push(md.member.name.clone());
    }
    let vdev_sizes: Vec<u64> = data.iter().map(BlockDev::len_bytes).collect();

    // Parity members: payload windows `[payload_offset .. payload_offset + payload_len)`.
    let mut parity: Vec<Dev> = Vec::with_capacity(assembly.parity.len());
    for md in &assembly.parity {
        parity.push(
            WindowedDev::new(md.dev.clone(), md.payload_offset, md.payload_len)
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

    // Prepare intent-log opening plan per parity member, binding each member's
    // own `md.member.parity_epoch`.
    enum IntentOpenPlan {
        Skip {
            name: String,
            reason: &'static str,
        },
        OnDiskSlice {
            slice: UringSlice,
            expected: IntentParams,
            name: String,
        },
        OffArrayFile {
            path: PathBuf,
            expected: IntentParams,
            name: String,
        },
        OffArrayCleanFlag {
            expected: IntentParams,
            was_clean: bool,
            name: String,
        },
    }

    let mut plans: Vec<IntentOpenPlan> = Vec::with_capacity(assembly.parity.len());
    for (j, md) in assembly.parity.iter().enumerate() {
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
                        expected,
                        was_clean: clean_flag_pre_clean && !has_fence,
                        name: md.member.name.clone(),
                    });
                } else {
                    plans.push(IntentOpenPlan::OffArrayFile {
                        path: offarray_intent_path(meta_dir, j),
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
    } = drive_to_completion(exe, reactor, async move {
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
                    expected,
                    name,
                } => {
                    let win = slice
                        .to_window()
                        .with_context(|| format!("intent window {name}"))?;
                    match open_parity_intent(win, uuid, Some(&expected)).await? {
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
                            let win = slice
                                .to_window()
                                .with_context(|| format!("intent window {name}"))?;
                            let log = format_parity_intent(win, &expected)
                                .await
                                .with_context(|| format!("recreate intent log {name}"))?;
                            intents.push(Some(log));
                        }
                    }
                }
                IntentOpenPlan::OffArrayFile {
                    path,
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
                        let win = UringSlice::whole(idev).to_window()?;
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
                        let win = UringSlice::whole(idev.clone()).to_window()?;
                        match open_parity_intent(win, uuid, Some(&expected)).await? {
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
                                let win = UringSlice::whole(idev).to_window()?;
                                let log = format_parity_intent(win, &expected).await.with_context(
                                    || format!("format off-array intent file {}", path.display()),
                                )?;
                                if let Some(ino) = idev_ino {
                                    intent_inodes.insert(j as u16, ino);
                                }
                                intents.push(Some(log));
                            }
                        }
                    }
                }
                IntentOpenPlan::OffArrayCleanFlag {
                    expected,
                    was_clean,
                    name,
                } => {
                    let req_len = expected.device_len_required();
                    let edev = make_ephemeral_intent_dev(req_len, &reactor_for_intents)?;
                    let win = UringSlice::whole(edev).to_window()?;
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

    // Wire `IntentLocation::OffArray` + policy for every OffArray parity slot.
    if meta.metadata_mode == MetadataMode::OffArray {
        for j in 0..assembly.parity.len() {
            core.set_parity_intent_location(j, IntentLocation::OffArray, opts.offarray_policy);
        }
    }

    // Apply Failed/Absent states for data members BEFORE recovery.
    for (i, md) in assembly.data.iter().enumerate() {
        let dref = DiskRef::Data(i as u32);
        if md.standin {
            log::warn!(
                "data member {} is absent (inert stand-in) — reads reconstruct via parity; \
                 `replace` it to restore redundancy",
                md.member.name
            );
            core.mark_absent(dref);
        } else if md.member.state == MemberState::Failed {
            log::warn!(
                "holding data member {} failed — reads reconstruct via parity; \
                 `replace`/`reattach` it to restore redundancy",
                md.member.name
            );
            core.fail_disk(dref);
        }
    }
    // Apply Absent (for read-only absent Ok parity) or Failed for parity members.
    for (j, md) in assembly.parity.iter().enumerate() {
        let dref = DiskRef::Parity(j as u32);
        if md.standin && md.member.state == MemberState::Ok && opts.read_only {
            // Doc 1 §4.1: in --read-only degraded boot, missing parity stays
            // MemberState::Ok in config and DiskHealth::Absent in RAM.
            core.mark_absent(dref);
        } else if md.member.state == MemberState::Failed || md.standin || intent_missing[j] {
            core.fail_disk(dref);
        }
    }

    // For `OffArray --clean-flag-only`, durably mark `clean_state.json` dirty
    // BEFORE serving guest writes (when `!opts.read_only`).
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

    // Live config fan-out set: ONLY Ok, real disks that carry an on-disk
    // metadata container (`TailAll`: all Ok members; `ParityMeta`: Ok parity
    // Partition 2s only; `OffArray`: empty — host store is the config replica).
    let fanout: BTreeMap<Guid, (UringSlice, MetaGeometry)> = assembly
        .data
        .iter()
        .chain(assembly.parity.iter())
        .filter(|md| md.member.state == MemberState::Ok && !md.standin)
        .filter_map(|md| {
            let (slice, geom) = md.meta.as_ref()?;
            // Double-check ParityMeta never adds data disks to fanout.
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

    let info = AssembledInfo {
        vdev_sizes,
        vdev_io_aligns,
        vdev_names,
        meta,
        seqno,
        read_only: opts.read_only,
    };

    Ok(BootAssembly {
        core,
        info,
        mirror,
        fanout,
        dev_paths,
        meta_paths,
        dev_inodes,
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
    })
}

/// Drive one future to completion on the (otherwise idle) executor+reactor.
/// Shared with pre-serving discovery/assembly, which runs on the same
/// thread and reactor.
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
        // Stalled: must be waiting on ring IO (ALL IO, intent-log metadata
        // included, goes through UringDev on this ring).
        if !reactor.has_inflight() {
            anyhow::bail!("stalled with no in-flight IO");
        }
        if let Err(e) = reactor.submit_and_drain() {
            // Cancel and drain all in-flight SQEs BEFORE returning so `exe`
            // never drops futures while kernel ops still reference their
            // `AlignedBuf`s.
            reactor.cancel_and_drain();
            return Err(e);
        }
    }
}
