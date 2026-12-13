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
use std::sync::mpsc;

use anyhow::Result;
use ferraid_common::array::ArrayCore;
use ferraid_common::blockdev::BlockDev;
use ferraid_common::config_store::ConfigMirror;
use ferraid_common::dev_adapters::WindowedDev;
use ferraid_common::disk_ref::DiskRef;
use ferraid_common::intent::{IntentLog, IntentParams};
use ferraid_common::meta::{ArrayMeta, Guid, MemberState};
use ferraid_common::meta_region::MetaGeometry;

use super::{CoordHandle, Core, Dev};
use crate::uring_dev::{UringDev, UringReactor};

pub struct CoordinatorBoot {
    pub handle: CoordHandle,
    pub join: std::thread::JoinHandle<Result<()>>,
    /// vdev sizes = each data member's logical USABLE length (clamped to its
    /// recorded `MemberMeta.geom.usable()` so larger spares never silently
    /// grow a vdev or `parity_cover`), in `DiskRef::Data` order.
    pub vdev_sizes: Vec<u64>,
    /// Effective logical IO alignment per data vdev (`max(vdev_align,
    /// max_parity_align)`), in `DiskRef::Data` order — advertised via ublk
    /// `logical_bs_shift` so 4Kn / mixed block-size backing disks work cleanly.
    pub vdev_io_aligns: Vec<u32>,
    /// Data member names from the config, matching `vdev_sizes`.
    pub vdev_names: Vec<String>,
    /// The adopted config document.
    pub meta: ArrayMeta,
    /// Its committed seqno at boot.
    pub seqno: u64,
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
    pub(super) mirror: ConfigMirror<UringDev>,
    pub(super) fanout: BTreeMap<Guid, (UringDev, MetaGeometry)>,
    pub(super) dev_paths: BTreeMap<Guid, String>,
    pub(super) dev_inodes: BTreeMap<Guid, (u64, u64)>,
    pub(super) iparams: IntentParams,
    /// Parity cover in bytes: every parity member's usable prefix must be at
    /// least this (the replace pre-validation's size requirement for a
    /// parity spare).
    pub(super) parity_cover: u64,
    pub(super) scrub_total_granules: u64,
}

/// Assemble the pool and build the core: anchors + mirrored config give
/// membership, data members get usable-prefix windows, each parity disk's
/// intent log is opened (or recreated ALL-DIRTY when invalid/geometry-stale),
/// and the config's durable Failed states are applied to the core.
/// One-shot, runs on the coordinator thread before the service loop.
pub(super) fn assemble_core(
    devices: &[PathBuf],
    allow_degraded: bool,
    reactor: &UringReactor,
    exe: &Rc<smol::LocalExecutor<'static>>,
) -> Result<BootAssembly> {
    // Assemble the pool from the disks themselves: anchors give geometry,
    // the mirrored config gives membership/roles/state (the authority).
    let assembly = crate::discovery::assemble(devices, allow_degraded, reactor)?;
    let meta = assembly.meta.clone();
    let layout = meta
        .to_layout()
        .map_err(|e| anyhow::anyhow!("config geometry: {e}"))?;
    let array_guid = meta.array_guid;
    let uuid = array_guid.uuid16();

    // Data members: expose the logical USABLE prefix clamped to the member's
    // recorded `MemberMeta.geom.usable()`. A larger replacement spare still
    // carries its tail config slots at `md.geom` (actual physical tail), while
    // its exposed vdev size and `parity_cover` stay invariant across reboots.
    let mut data: Vec<Dev> = Vec::with_capacity(assembly.data.len());
    let mut vdev_names: Vec<String> = Vec::with_capacity(assembly.data.len());
    for md in &assembly.data {
        let recorded_usable = md.member.effective_usable();
        anyhow::ensure!(
            md.geom.usable() >= recorded_usable,
            "data member {} shrank below its recorded usable size ({} < {})",
            md.member.name,
            md.geom.usable(),
            recorded_usable
        );
        data.push(
            WindowedDev::new(md.dev.clone(), 0, recorded_usable)
                .map_err(|e| anyhow::anyhow!("window {}: {e}", md.member.name))?,
        );
        vdev_names.push(md.member.name.clone());
    }
    let vdev_sizes: Vec<u64> = data.iter().map(BlockDev::len_bytes).collect();

    // Parity members: the usable prefix is the parity member; the tail
    // window carries that disk's own write-intent log. Same UringDev handle
    // (cheap clone) — every byte of IO goes through the one ring.
    // Skip opening/formatting intent logs for parity members that are ALREADY
    // `Failed` (including inert stand-ins): zero IO reaches dead parity disks
    // or `/tmp` stand-ins during boot.
    let parity_cover = layout.required_parity_len(vdev_sizes.iter().copied());
    let iparams = crate::member_format::intent_params(uuid, layout.region_size(), parity_cover);
    let mut parity: Vec<Dev> = Vec::with_capacity(assembly.parity.len());
    let mut parity_meta: Vec<Option<(UringDev, MetaGeometry, String)>> =
        Vec::with_capacity(assembly.parity.len());
    for md in &assembly.parity {
        parity.push(
            md.geom
                .parity_data(md.dev.clone())
                .map_err(|e| anyhow::anyhow!("parity window {}: {e}", md.member.name))?,
        );
        if md.member.state == MemberState::Failed || md.standin {
            log::warn!(
                "holding parity member {} failed per the config{} — skipping intent-log IO",
                md.member.name,
                if md.standin { " (inert stand-in)" } else { "" }
            );
            parity_meta.push(None);
        } else {
            parity_meta.push(Some((md.dev.clone(), md.geom, md.member.name.clone())));
        }
    }

    // Open each live parity disk's own intent log, or recreate it ALL-DIRTY
    // when it is missing / damaged / geometry-stale. Failed/stand-in parity
    // slots stay `None` and start `Failed` in `ArrayCore`.
    let intents: Vec<Option<IntentLog<Dev>>> = drive_to_completion(exe, reactor, {
        let iparams = iparams.clone();
        async move {
            let mut intents = Vec::with_capacity(parity_meta.len());
            for entry in parity_meta {
                match entry {
                    Some((dev, geom, name)) => {
                        intents.push(Some(
                            crate::member_format::open_or_recreate_parity_intent(
                                dev, &geom, &iparams, &name,
                            )
                            .await?,
                        ));
                    }
                    None => intents.push(None),
                }
            }
            Ok::<_, anyhow::Error>(intents)
        }
    })??;

    let core: Rc<Core> = ArrayCore::new_with_optional_intents(layout, data, parity, intents)
        .map_err(|e| anyhow::anyhow!("array assembly failed: {e}"))?;

    // Apply Failed/Absent states for data members BEFORE recovery (failed
    // parity slots already started Failed via `new_with_optional_intents`).
    for (i, md) in assembly.data.iter().enumerate() {
        let dref = DiskRef::Data(i as u32);
        if md.standin {
            // Absent: reconstruct its regions in recovery, never read the
            // zero stand-in (which would fold garbage into parity).
            log::warn!(
                "data member {} is absent (inert stand-in) — reads reconstruct via parity; \
                 `replace` it to restore redundancy",
                md.member.name
            );
            core.mark_absent(dref);
        } else if md.member.state == MemberState::Failed {
            // Present but config-failed: its device may hold frozen bytes, so
            // recovery attempts a direct read and falls back to reconstruction
            // on fatal IO errors; live reads route through reconstruction.
            log::warn!(
                "holding data member {} failed — reads reconstruct via parity; \
                 `replace`/`reattach` it to restore redundancy",
                md.member.name
            );
            core.fail_disk(dref);
        }
    }
    // Idempotent backstop for parity members.
    for (j, md) in assembly.parity.iter().enumerate() {
        if md.member.state == MemberState::Failed || md.standin {
            core.fail_disk(DiskRef::Parity(j as u32));
        }
    }

    let vdev_io_aligns: Vec<u32> = (0..vdev_sizes.len())
        .map(|i| core.vdev_io_align(i).unwrap_or(512))
        .collect();

    // The live fan-out set (only Ok, real disks are ever written), the
    // member GUID -> device-path map, and the member GUID -> (st_dev, st_ino)
    // map (for self-replace `flock` detection).
    let fanout: BTreeMap<Guid, (UringDev, MetaGeometry)> = assembly
        .data
        .iter()
        .chain(assembly.parity.iter())
        .filter(|md| md.member.state == MemberState::Ok && !md.standin)
        .map(|md| (md.member.guid, (md.dev.clone(), md.geom)))
        .collect();
    // Stand-ins map to "" — the real disk is absent.
    let dev_paths: BTreeMap<Guid, String> = assembly
        .data
        .iter()
        .chain(assembly.parity.iter())
        .map(|md| (md.member.guid, md.path.display().to_string()))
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
        seqno: assembly.seqno,
    };

    Ok(BootAssembly {
        core: core.clone(),
        info,
        mirror: assembly.mirror,
        fanout,
        dev_paths,
        dev_inodes,
        iparams,
        parity_cover,
        // Scrub totals for the acceptance-time progress placeholder.
        scrub_total_granules: parity_cover / core.layout().granule_size(),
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
