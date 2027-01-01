//! Shared test scaffolding for the sim tier.
//!
//! Both the integration tests (`tests/*`) and the in-crate fuzz harness
//! (`fuzz.rs`) assemble the same rig: an [`ArrayCore<SimDev>`] whose members
//! are [`SimDev`]s — data members are standalone data devices, parity members
//! represent the usable parity partition, and each parity member's write-intent
//! log lives on its own standalone [`SimDev`] (`intents`). This module is the
//! single source of truth for building that rig, driving futures on the
//! deterministic executor, and the pure durable-image audits.
//!
//! # Determinism contract
//!
//! Every consumer relies on seed-replay: a master seed reproduces the exact
//! schedule and durable image. Two rules keep that intact and MUST be
//! preserved by anything added here:
//!
//! - **Substream labels and draw order.** [`SimRig::build`] draws device
//!   substreams labelled `data{i}` then `parity{j}` in that order; callers
//!   draw `pay-*`, `plan*`, `spare-*`, etc. Renaming a label or reordering a
//!   draw re-baselines every fuzz seed.
//! - **Executor step sequence.** The async operations a builder/driver
//!   performs (device IO, `yield_now`s) are the crash-point coordinates. The
//!   pure audits ([`check_parity`]) touch only durable snapshots and never
//!   the executor, so they are always safe to call.

use std::cell::RefCell;
use std::future::Future;
use std::rc::Rc;

use ferraid_core::array::{
    ArrayCore, ArrayError, DataMemberInit, DiskHealth, IntentLocation, ParityMemberInit,
};
use ferraid_core::blockdev::{AlignedBuf, BlockDev, MaybeFilled};
use ferraid_core::disk::DiskMetrics;
use ferraid_core::disk_ref::DiskRef;
use ferraid_core::intent::{IntentError, IntentLog, IntentParams};
use ferraid_core::layout::{ArrayLayout, SWEEP_CHUNK_BYTES};
use ferraid_core::meta::{Guid, IntentPartUuid, MetaPartUuid, PayloadPartUuid, PoolGuid};
use ferraid_core::parity::{
    DataShard, DataSlot, Parities, ParityCode, ParityKind, ShardRole, SolveRequest,
};
use rand::Rng;
use rand_chacha::ChaCha8Rng;

use crate::{FaultAction, OpKind, RunOutcome, SimDev, SimExecutor, substream};

/// Geometry + identity knobs shared by every rig builder. `region` is a fixed
/// constant in the integration tests and randomized in the fuzz harness; `uuid`
/// is stamped into each intent-log header (it is part of the durable image, so
/// distinct suites keep distinct uuids).
#[derive(Clone, Copy)]
pub struct RigParams {
    pub region: u64,
    pub uuid: [u8; 16],
}

impl RigParams {
    pub fn new(region: u64, uuid: [u8; 16]) -> Self {
        Self { region, uuid }
    }
}

/// Bytes of parity coverage: the largest data disk rounded up to `io_align`.
pub fn pcover(data_lens: &[u64], io_align: u64) -> u64 {
    ferraid_core::layout::align_up(data_lens.iter().copied().max().unwrap(), io_align)
}

/// Smallest parity `SimDev` length covering at least `pcover` parity bytes.
pub fn parity_dev_len(pcover: u64, _region: u64) -> u64 {
    ferraid_core::layout::align_up(pcover.max(4096), 4096)
}

/// Standalone intent `SimDev` size required for `pcover` bytes @ `region` bytes.
pub fn intent_dev_len(pcover: u64, region: u64) -> u64 {
    let rc = pcover.div_ceil(region).max(1);
    ferraid_core::intent::device_len_required(rc)
}

/// Format a fresh intent log on standalone `dev` with an explicit `region_count`;
/// `all_dirty` marks every region (the spare-replacement / recreate-after-damage
/// path).
pub async fn create_intent_with_regions(
    dev: &SimDev,
    region: u64,
    region_count: u64,
    uuid: [u8; 16],
    all_dirty: bool,
) -> Result<IntentLog<SimDev>, String> {
    let rc = region_count.max(1);
    let mut parity_uuid = uuid;
    parity_uuid[15] ^= 0x5A;
    if parity_uuid == [0u8; 16] {
        parity_uuid[0] = 1;
    }
    let log = IntentLog::create(
        dev.clone(),
        IntentParams::new(uuid, parity_uuid, region, rc),
    )
    .await
    .map_err(|e| format!("intent create: {e}"))?;
    if all_dirty {
        log.mark_dirty(0..rc)
            .await
            .map_err(|e| format!("mark all dirty: {e}"))?;
    }
    Ok(log)
}

/// Format a fresh intent log on standalone `dev`; `all_dirty` marks every
/// region (the spare-replacement / recreate-after-damage path).
pub async fn create_intent(
    dev: &SimDev,
    region: u64,
    pcover: u64,
    uuid: [u8; 16],
    all_dirty: bool,
) -> Result<IntentLog<SimDev>, String> {
    let rc = pcover.div_ceil(region).max(1);
    create_intent_with_regions(dev, region, rc, uuid, all_dirty).await
}

/// Reopen one parity disk's standalone intent log with an explicit `region_count`
/// fallback, recreating all-dirty when no valid A/B header exists.
pub async fn open_or_recreate_intent_with_regions(
    dev: &SimDev,
    region: u64,
    region_count: u64,
    uuid: [u8; 16],
) -> Result<IntentLog<SimDev>, String> {
    match IntentLog::open(dev.clone()).await {
        Ok(log) => Ok(log),
        Err(IntentError::NoValidHeader) => {
            create_intent_with_regions(dev, region, region_count, uuid, true).await
        }
        Err(e) => Err(format!("intent open: {e}")),
    }
}

/// Reopen one parity disk's standalone intent log, mirroring the daemon: a log
/// with no valid header (torn beyond both A/B slots) is recreated ALL-DIRTY —
/// full recovery for that disk, the safe direction.
pub async fn open_or_recreate_intent(
    dev: &SimDev,
    region: u64,
    pcover: u64,
    uuid: [u8; 16],
) -> Result<IntentLog<SimDev>, String> {
    let rc = pcover.div_ceil(region).max(1);
    open_or_recreate_intent_with_regions(dev, region, rc, uuid).await
}

/// An `ArrayCore` plus handles to the underlying SimDevs (the durable images
/// the oracle inspects). Cheap-clone handles: reconstructing the struct after
/// a spare swap is just cloning the vecs.
pub struct SimRig {
    pub core: Rc<ArrayCore<SimDev>>,
    pub data: Vec<SimDev>,
    pub parity: Vec<SimDev>,
    pub intents: Vec<SimDev>,
}

impl SimRig {
    /// Fresh build from a master seed: data disks draw `data{i}`, parity disks
    /// draw `parity{j}`, and standalone intent devices draw `intent{j}`; each
    /// parity gets a clean intent log (SimDevs are zeroed, so the codeword is
    /// trivially consistent — no initial sync needed).
    pub async fn build(
        seed: u64,
        data_lens: &[u64],
        n_parity: u32,
        p: RigParams,
    ) -> Result<SimRig, String> {
        Self::assemble(seed, data_lens, n_parity, p, None).await
    }

    /// Reassemble from existing (possibly post-crash) devices, reopening each
    /// parity disk's own intent log (recreating all-dirty on a destroyed header).
    pub async fn reopen(
        data: Vec<SimDev>,
        parity: Vec<SimDev>,
        intents: Vec<SimDev>,
        data_lens: &[u64],
        n_parity: u32,
        p: RigParams,
    ) -> Result<SimRig, String> {
        Self::assemble(0, data_lens, n_parity, p, Some((data, parity, intents))).await
    }

    async fn assemble(
        seed: u64,
        data_lens: &[u64],
        n_parity: u32,
        p: RigParams,
        devs: Option<(Vec<SimDev>, Vec<SimDev>, Vec<SimDev>)>,
    ) -> Result<SimRig, String> {
        let n_data = data_lens.len() as u32;
        let layout =
            ArrayLayout::new(p.region, n_data, n_parity).map_err(|e| format!("layout: {e}"))?;
        let io_align = match &devs {
            Some((d, pp, _)) => d
                .iter()
                .chain(pp.iter())
                .map(|dev| u64::from(dev.io_align()))
                .max()
                .unwrap_or(512),
            None => 512,
        };
        let pc = pcover(data_lens, io_align);

        let (data, parity, intent_devs, fresh) = match devs {
            Some((d, pp, ii)) => (d, pp, ii, false),
            None => {
                let data: Vec<SimDev> = data_lens
                    .iter()
                    .enumerate()
                    .map(|(i, &l)| SimDev::new(l, substream(seed, &format!("data{i}"))))
                    .collect();
                let parity: Vec<SimDev> = (0..n_parity)
                    .map(|j| {
                        SimDev::new(
                            parity_dev_len(pc, p.region),
                            substream(seed, &format!("parity{j}")),
                        )
                    })
                    .collect();
                let intent_devs: Vec<SimDev> = (0..n_parity)
                    .map(|j| {
                        SimDev::new(
                            intent_dev_len(pc, p.region),
                            substream(seed, &format!("intent{j}")),
                        )
                    })
                    .collect();
                (data, parity, intent_devs, true)
            }
        };

        let mut intents: Vec<IntentLog<SimDev>> = Vec::with_capacity(intent_devs.len());
        for dev in &intent_devs {
            let log = if fresh {
                create_intent(dev, p.region, pc, p.uuid, false).await?
            } else {
                open_or_recreate_intent(dev, p.region, pc, p.uuid).await?
            };
            intents.push(log);
        }

        let core = open_sim_core(layout, data.clone(), parity.clone(), intents)
            .map_err(|e| format!("assemble: {e}"))?;

        Ok(SimRig {
            core,
            data,
            parity,
            intents: intent_devs,
        })
    }
}

/// Wrap healthy data [`SimDev`]s as [`DataMemberInit::Healthy`] with contiguous slots.
pub fn data_inits(devs: Vec<SimDev>) -> Vec<DataMemberInit<SimDev>> {
    devs.into_iter()
        .enumerate()
        .map(|(i, dev)| DataMemberInit::Healthy {
            slot: DataSlot::new(i as u8).expect("valid data slot"),
            dev,
        })
        .collect()
}

/// Wrap healthy parity [`SimDev`]s + [`IntentLog`]s as [`ParityMemberInit::Healthy`].
pub fn parity_inits(
    devs: Vec<SimDev>,
    intents: Vec<IntentLog<SimDev>>,
) -> Vec<ParityMemberInit<SimDev>> {
    devs.into_iter()
        .zip(intents)
        .enumerate()
        .map(|(j, (dev, intent))| ParityMemberInit::Healthy {
            kind: ParityKind::try_from(j as u8).expect("valid parity kind"),
            dev,
            intent,
        })
        .collect()
}

/// Maximum `io_align` across all init members (minimum `512`).
pub fn max_io_align(data: &[DataMemberInit<SimDev>], parity: &[ParityMemberInit<SimDev>]) -> u32 {
    data.iter()
        .map(DataMemberInit::io_align)
        .chain(parity.iter().map(ParityMemberInit::io_align))
        .max()
        .unwrap_or(512)
}

/// Assemble a healthy [`ArrayCore<SimDev>`] with `io_align` inferred as the
/// max member alignment (so both 512B-only tail tests and 4Kn/mixed tests match).
pub fn open_sim_core(
    layout: ArrayLayout,
    data: Vec<SimDev>,
    parity: Vec<SimDev>,
    intents: Vec<IntentLog<SimDev>>,
) -> Result<Rc<ArrayCore<SimDev>>, ArrayError> {
    let d_inits = data_inits(data);
    let p_inits = parity_inits(parity, intents);
    let io_align = max_io_align(&d_inits, &p_inits);
    ArrayCore::new(layout, io_align, d_inits, p_inits)
}

/// Intent-log placement for a simulated parity member (`F10` / `F11`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum SimIntentMode {
    /// Dedicated GPT intent partition on the parity disk (`IntentLocation::OnDisk`).
    #[default]
    OnDisk,
    /// Off-array host intent file (`IntentLocation::External`); fatal errors
    /// latch `intent_degraded` while keeping the parity disk healthy.
    External,
}

/// How a healthy parity member's intent log should be initialized on assembly.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IntentInitMode {
    /// Format a fresh clean intent log (`all_dirty = false`).
    CreateClean,
    /// Open an existing intent log, recreating all-dirty on `NoValidHeader`.
    OpenOrRecreate,
}

/// Declarative boot descriptor for one simulated data slot (`F11`).
///
/// Maps directly onto [`DataMemberInit<SimDev>`] without fake stand-in
/// [`SimDev`]s: `Absent` and `Failed` carry only geometry (`len_bytes`,
/// `io_align`) and hold zero backing device handle.
#[derive(Clone, Debug)]
pub enum DataSlotSpec {
    /// Present, healthy data device (optionally clamped to `usable_len` via
    /// `SimDev::slice(0, usable_len)` for ragged or larger-spare cases).
    Healthy {
        dev: SimDev,
        usable_len: Option<u64>,
    },
    /// Present newly added data device undergoing online background clearing
    /// (withheld from ublk; treated as implicit zero in parity math).
    Clearing {
        dev: SimDev,
        usable_len: Option<u64>,
    },
    /// Failed or absent clearing data disk with zero backing device handle
    /// (never consumes a parity tolerance slot).
    ClearingFailed { len_bytes: u64, io_align: u32 },
    /// Permanently failed data disk with no open device handle (parity is
    /// authoritative).
    Failed { len_bytes: u64, io_align: u32 },
    /// Vanished/absent data disk with no open device handle.
    Absent { len_bytes: u64, io_align: u32 },
}

impl DataSlotSpec {
    pub fn healthy(dev: SimDev) -> Self {
        Self::Healthy {
            dev,
            usable_len: None,
        }
    }

    pub fn healthy_clamped(dev: SimDev, usable_len: u64) -> Self {
        Self::Healthy {
            dev,
            usable_len: Some(usable_len),
        }
    }

    pub fn clearing(dev: SimDev) -> Self {
        Self::Clearing {
            dev,
            usable_len: None,
        }
    }

    pub fn clearing_failed(len_bytes: u64, io_align: u32) -> Self {
        Self::ClearingFailed {
            len_bytes,
            io_align,
        }
    }

    pub fn failed(len_bytes: u64, io_align: u32) -> Self {
        Self::Failed {
            len_bytes,
            io_align,
        }
    }

    pub fn absent(len_bytes: u64, io_align: u32) -> Self {
        Self::Absent {
            len_bytes,
            io_align,
        }
    }

    /// Convert into a typed [`DataMemberInit<SimDev>`] for `slot`.
    pub fn into_init(self, slot: DataSlot) -> Result<DataMemberInit<SimDev>, String> {
        let clamp = |dev: SimDev, usable_len: Option<u64>| -> Result<SimDev, String> {
            match usable_len {
                Some(len) if len != dev.len_bytes() => {
                    dev.slice(0, len).map_err(|e| format!("data slice: {e}"))
                }
                _ => Ok(dev),
            }
        };
        match self {
            Self::Healthy { dev, usable_len } => Ok(DataMemberInit::Healthy {
                slot,
                dev: clamp(dev, usable_len)?,
            }),
            Self::Clearing { dev, usable_len } => Ok(DataMemberInit::Clearing {
                slot,
                dev: clamp(dev, usable_len)?,
            }),
            Self::ClearingFailed {
                len_bytes,
                io_align,
            } => Ok(DataMemberInit::ClearingFailed {
                slot,
                len_bytes,
                io_align,
            }),
            Self::Failed {
                len_bytes,
                io_align,
            } => Ok(DataMemberInit::Failed {
                slot,
                len_bytes,
                io_align,
            }),
            Self::Absent {
                len_bytes,
                io_align,
            } => Ok(DataMemberInit::Absent {
                slot,
                len_bytes,
                io_align,
            }),
        }
    }
}

/// Declarative boot descriptor for one simulated parity slot (`F11`).
///
/// Maps directly onto [`ParityMemberInit<SimDev>`] with zero stand-in handles
/// for `Failed` / `Absent` parity slots, and records [`SimIntentMode`] so
/// [`assemble_sim_core`] configures on-disk vs external intent policy cleanly.
#[derive(Clone, Debug)]
pub enum ParitySlotSpec {
    Healthy {
        dev: SimDev,
        intent_dev: SimDev,
        intent_init: IntentInitMode,
        intent_mode: SimIntentMode,
        intent_regions: Option<u64>,
    },
    /// Newly added `MemberState::Syncing` parity disk: starts in
    /// `ParitySlotState::Syncing` with an all-dirty intent log and is
    /// excluded from `healthy_dirty_region_union()` and reconstruction reads
    /// until promoted.
    Syncing {
        dev: SimDev,
        intent_dev: SimDev,
        intent_mode: SimIntentMode,
    },
    Failed {
        len_bytes: u64,
        io_align: u32,
    },
    Absent {
        len_bytes: u64,
        io_align: u32,
    },
}

impl ParitySlotSpec {
    pub fn healthy(dev: SimDev, intent_dev: SimDev, intent_init: IntentInitMode) -> Self {
        Self::Healthy {
            dev,
            intent_dev,
            intent_init,
            intent_mode: SimIntentMode::OnDisk,
            intent_regions: None,
        }
    }

    pub fn healthy_with_mode(
        dev: SimDev,
        intent_dev: SimDev,
        intent_init: IntentInitMode,
        intent_mode: SimIntentMode,
    ) -> Self {
        Self::Healthy {
            dev,
            intent_dev,
            intent_init,
            intent_mode,
            intent_regions: None,
        }
    }

    pub fn with_intent_regions(mut self, regions: Option<u64>) -> Self {
        if let Self::Healthy { intent_regions, .. } = &mut self {
            *intent_regions = regions;
        }
        self
    }

    pub fn syncing(dev: SimDev, intent_dev: SimDev) -> Self {
        Self::Syncing {
            dev,
            intent_dev,
            intent_mode: SimIntentMode::OnDisk,
        }
    }

    pub fn failed(len_bytes: u64, io_align: u32) -> Self {
        Self::Failed {
            len_bytes,
            io_align,
        }
    }

    pub fn io_align(&self) -> u32 {
        match self {
            Self::Healthy { dev, .. } | Self::Syncing { dev, .. } => dev.io_align(),
            Self::Failed { io_align, .. } | Self::Absent { io_align, .. } => *io_align,
        }
    }
}

/// Convert contiguous [`DataSlotSpec`]s (`0..n`) into [`DataMemberInit<SimDev>`]s.
fn data_inits_from_specs(specs: Vec<DataSlotSpec>) -> Result<Vec<DataMemberInit<SimDev>>, String> {
    specs
        .into_iter()
        .enumerate()
        .map(|(i, spec)| {
            let slot = DataSlot::new(i as u8).map_err(|e| format!("data slot {i}: {e}"))?;
            spec.into_init(slot)
        })
        .collect()
}

/// Convert contiguous [`ParitySlotSpec`]s (`0..p`) into [`ParityMemberInit<SimDev>`]s
/// plus their configured [`SimIntentMode`]s.
async fn parity_inits_from_specs(
    specs: Vec<ParitySlotSpec>,
    pcover: u64,
    params: RigParams,
) -> Result<(Vec<ParityMemberInit<SimDev>>, Vec<Option<SimIntentMode>>), String> {
    let min_rc = pcover.div_ceil(params.region).max(1);
    let mut inits = Vec::with_capacity(specs.len());
    let mut modes = Vec::with_capacity(specs.len());
    for (j, spec) in specs.into_iter().enumerate() {
        let kind = ParityKind::try_from(j as u8).map_err(|e| format!("parity kind {j}: {e}"))?;
        match spec {
            ParitySlotSpec::Healthy {
                dev,
                intent_dev,
                intent_init,
                intent_mode,
                intent_regions,
            } => {
                let rc = intent_regions.map_or(min_rc, |ov| ov.max(min_rc));
                let intent = match intent_init {
                    IntentInitMode::CreateClean => {
                        create_intent_with_regions(
                            &intent_dev,
                            params.region,
                            rc,
                            params.uuid,
                            false,
                        )
                        .await?
                    }
                    IntentInitMode::OpenOrRecreate => {
                        open_or_recreate_intent_with_regions(
                            &intent_dev,
                            params.region,
                            rc,
                            params.uuid,
                        )
                        .await?
                    }
                };
                inits.push(ParityMemberInit::Healthy { kind, dev, intent });
                modes.push(Some(intent_mode));
            }
            ParitySlotSpec::Syncing {
                dev,
                intent_dev,
                intent_mode,
            } => {
                let intent = create_intent_with_regions(
                    &intent_dev,
                    params.region,
                    min_rc,
                    params.uuid,
                    true,
                )
                .await?;
                inits.push(ParityMemberInit::Syncing { kind, dev, intent });
                modes.push(Some(intent_mode));
            }
            ParitySlotSpec::Failed {
                len_bytes,
                io_align,
            } => {
                inits.push(ParityMemberInit::Failed {
                    kind,
                    len_bytes,
                    io_align,
                });
                modes.push(None);
            }
            ParitySlotSpec::Absent {
                len_bytes,
                io_align,
            } => {
                inits.push(ParityMemberInit::Absent {
                    kind,
                    len_bytes,
                    io_align,
                });
                modes.push(None);
            }
        }
    }
    Ok((inits, modes))
}

/// Assemble an [`ArrayCore<SimDev>`] from declarative per-member descriptors
/// (`DataSlotSpec` / `ParitySlotSpec`) with zero fake stand-in devices for
/// `Absent` / `Failed` members (`F11`).
///
/// `io_align` is derived via `max_io_align(&d_inits, &p_inits)` (which
/// preserves `parity_cover` even when a 4Kn disk is `Absent`). Any healthy
/// parity member configured with [`SimIntentMode::External`] has its location
/// and policy applied immediately on the assembled core.
pub async fn assemble_sim_core(
    params: RigParams,
    data_specs: Vec<DataSlotSpec>,
    parity_specs: Vec<ParitySlotSpec>,
) -> Result<Rc<ArrayCore<SimDev>>, String> {
    let n_data = data_specs.len() as u32;
    let n_parity = parity_specs.len() as u32;
    let layout =
        ArrayLayout::new(params.region, n_data, n_parity).map_err(|e| format!("layout: {e}"))?;
    let d_inits = data_inits_from_specs(data_specs)?;
    let io_align = d_inits
        .iter()
        .map(DataMemberInit::io_align)
        .chain(parity_specs.iter().map(ParitySlotSpec::io_align))
        .max()
        .unwrap_or(512);
    let pc = layout.required_parity_len_aligned(
        d_inits.iter().map(DataMemberInit::len_bytes),
        u64::from(io_align),
    );
    let (p_inits, p_modes) = parity_inits_from_specs(parity_specs, pc, params).await?;
    let core =
        ArrayCore::new(layout, io_align, d_inits, p_inits).map_err(|e| format!("assemble: {e}"))?;
    for (j, mode) in p_modes.into_iter().enumerate() {
        if let Some(SimIntentMode::External) = mode {
            core.set_parity_intent_location(j, IntentLocation::External);
        }
    }
    Ok(core)
}

/// Power-cut every device (data, parity, and standalone intent logs).
pub fn power_cut_all(rig: &SimRig) {
    for d in rig
        .data
        .iter()
        .chain(rig.parity.iter())
        .chain(rig.intents.iter())
    {
        d.power_cut();
    }
}

/// Spawn `fut` and step the executor until it completes, returning its output
/// (or the terminal [`RunOutcome`] if it stalled / exceeded the 10M budget).
pub fn try_drive<T: 'static>(
    ex: &mut SimExecutor,
    fut: impl Future<Output = T> + 'static,
) -> Result<T, RunOutcome> {
    let slot: Rc<RefCell<Option<T>>> = Rc::new(RefCell::new(None));
    {
        let slot = slot.clone();
        ex.spawn(async move {
            *slot.borrow_mut() = Some(fut.await);
        });
    }
    let probe = slot.clone();
    let out = ex.run_until(move || probe.borrow().is_some(), 10_000_000);
    if !matches!(out, RunOutcome::PredicateMet) {
        return Err(out);
    }
    Ok(slot.borrow_mut().take().unwrap())
}

/// Drive a future to completion, panicking if the executor stalls or exceeds
/// the budget. The everyday integration-test driver.
pub fn drive<T: 'static>(ex: &mut SimExecutor, fut: impl Future<Output = T> + 'static) -> T {
    match try_drive(ex, fut) {
        Ok(v) => v,
        Err(out) => panic!("executor stalled or exceeded budget: {out:?}"),
    }
}

/// Read every vdev fully through the core and compare with `shadow`; returns
/// `Err(context)` on the first mismatch. Pure over the read path (no direct
/// RNG), and issues reads in a fixed order, so it is schedule-stable.
pub async fn verify_all(
    core: &ArrayCore<SimDev>,
    data_lens: &[u64],
    shadow: &[Vec<u8>],
) -> Result<(), String> {
    for (v, &vlen) in data_lens.iter().enumerate() {
        let mut off = 0u64;
        while off < vlen {
            let chunk = SWEEP_CHUNK_BYTES.min(vlen - off) as usize;
            let mut buf = MaybeFilled::new_unfilled(chunk);
            let filled = core
                .read(v, off, &mut buf)
                .await
                .map_err(|e| format!("read vdev {v} off {off}: {e}"))?;
            if filled.as_slice() != &shadow[v][off as usize..off as usize + chunk] {
                return Err(format!("content mismatch vdev {v} off {off}"));
            }
            off += chunk as u64;
        }
    }
    Ok(())
}

/// Allocate a new `len`-byte [`AlignedBuf`] filled with random bytes from `rng`.
pub fn make_buf(len: usize, rng: &mut impl Rng) -> AlignedBuf {
    let mut b = AlignedBuf::new(len);
    rng.fill(b.as_mut_slice());
    b
}

/// Deterministic 128-bit test GUID with a configurable tail multiplier `mul`.
pub fn make_guid_with_mul(tag: u8, idx: u8, salt: u64, mul: u8) -> Guid {
    let mut b = [0u8; 16];
    b[0] = tag;
    b[1] = idx;
    b[2..10].copy_from_slice(&salt.to_le_bytes());
    for (k, byte) in b[10..].iter_mut().enumerate() {
        *byte = tag
            .wrapping_mul(mul)
            .wrapping_add(idx)
            .wrapping_add(k as u8);
    }
    Guid(b)
}

/// Deterministic 128-bit test GUID (default multiplier `37`).
pub fn make_guid(tag: u8, idx: u8, salt: u64) -> Guid {
    make_guid_with_mul(tag, idx, salt, 37)
}

pub fn make_payload_uuid(tag: u8, idx: u8, salt: u64) -> PayloadPartUuid {
    PayloadPartUuid::try_new(make_guid(tag, idx, salt)).expect("non-zero payload part uuid")
}

pub fn make_meta_uuid(tag: u8, idx: u8, salt: u64) -> MetaPartUuid {
    MetaPartUuid::try_new(make_guid(tag, idx, salt)).expect("non-zero meta part uuid")
}

pub fn make_intent_uuid(tag: u8, idx: u8, salt: u64) -> IntentPartUuid {
    IntentPartUuid::try_new(make_guid(tag, idx, salt)).expect("non-zero intent part uuid")
}

pub fn make_pool_guid(tag: u8, idx: u8, salt: u64) -> PoolGuid {
    PoolGuid::try_new(make_guid(tag, idx, salt)).expect("non-zero pool guid")
}

/// Arm persistent write and flush `ErrIo` traps on `dev`.
pub fn arm_write_trap(dev: &SimDev) {
    dev.set_fault_all(OpKind::Write, FaultAction::ErrIo { transient: false });
    dev.set_fault_all(OpKind::Flush, FaultAction::ErrIo { transient: false });
}

/// Clear persistent write and flush traps on `dev`.
pub fn clear_write_trap(dev: &SimDev) {
    dev.clear_fault_all(OpKind::Write);
    dev.clear_fault_all(OpKind::Flush);
}

/// Look up the current [`DiskHealth`] for `disk` in `core`.
pub fn health_for<D: BlockDev>(core: &ArrayCore<D>, disk: DiskRef) -> DiskHealth {
    core.health()
        .into_iter()
        .find(|&(d, _)| d == disk)
        .expect("disk exists")
        .1
}

/// Look up the current [`DiskMetrics`] for `disk` in `core`.
pub fn metrics_for<D: BlockDev>(core: &ArrayCore<D>, disk: DiskRef) -> DiskMetrics {
    core.disk_metrics()
        .into_iter()
        .find(|&(d, _)| d == disk)
        .expect("disk exists")
        .1
}

/// Deterministic structure-unaware byte mutator (bit flips, burst overwrites,
/// truncations, trailing garbage, invalid UTF-8, extreme decimal integer
/// tokens, and slice deletions).
pub fn mutate_bytes(base: &[u8], rng: &mut ChaCha8Rng) -> Vec<u8> {
    let mut out = base.to_vec();
    let ops = rng.random_range(1..=4usize);
    for _ in 0..ops {
        let mode: u8 = rng.random_range(0..7);
        match mode {
            // Single bit flip
            0 if !out.is_empty() => {
                let idx = rng.random_range(0..out.len());
                let bit = rng.random_range(0..8u32);
                out[idx] ^= 1u8 << bit;
            }
            // Random burst overwrite
            1 if !out.is_empty() => {
                let start = rng.random_range(0..out.len());
                let max_len = (out.len() - start).min(64);
                let len = rng.random_range(1..=max_len);
                for b in &mut out[start..start + len] {
                    *b = rng.random();
                }
            }
            // Truncation
            2 if !out.is_empty() => {
                let new_len = rng.random_range(0..out.len());
                out.truncate(new_len);
            }
            // Append trailing garbage (including NULs and invalid UTF-8)
            3 => {
                let extra = rng.random_range(1..=64usize);
                for _ in 0..extra {
                    out.push(rng.random());
                }
            }
            // Inject invalid UTF-8 bytes
            4 if !out.is_empty() => {
                const BAD_UTF8: &[u8] = &[0xFF, 0xFE, 0xC0, 0xAF, 0xED, 0xA0, 0x80, 0x80, 0x00];
                let idx = rng.random_range(0..out.len());
                out[idx] = BAD_UTF8[rng.random_range(0..BAD_UTF8.len())];
            }
            // Splice extreme decimal integer string into JSON-like text
            5 if out.len() > 4 => {
                const EXTREMES: &[&[u8]] = &[
                    b"18446744073709551615",
                    b"18446744073709551616",
                    b"9223372036854775808",
                    b"18446744073709547520",
                    b"-1",
                    b"0",
                    b"1e309",
                ];
                let pos = rng.random_range(0..out.len());
                let tok = EXTREMES[rng.random_range(0..EXTREMES.len())];
                out.splice(pos..pos, tok.iter().copied());
            }
            // Delete slice (or no-op if buffer is tiny)
            _ => {
                if out.len() > 2 {
                    let a = rng.random_range(0..out.len());
                    let b = rng.random_range(a..=out.len());
                    out.drain(a..b);
                }
            }
        }
    }
    out
}

/// Parity codeword audit comparing raw expected data byte images (e.g. durable
/// snapshots OR a harness shadow when one or more data disks are `Absent` and
/// have no physical device) against surviving parity durable snapshots over
/// `[0, parity_cover)`.
///
/// Pure over snapshots/slices: no executor, no RNG. Safe to call at any time.
pub fn check_parity_against_images(
    data_images: &[&[u8]],
    parity: &[SimDev],
    io_align: u32,
    n_parity: u32,
    live: Option<&[usize]>,
) -> Result<(), String> {
    let align = (io_align as u64).max(2);
    let max_data = data_images
        .iter()
        .map(|s| s.len() as u64)
        .max()
        .unwrap_or(0);
    let pc = ferraid_core::layout::align_up(max_data, align);
    check_parity_against_images_with_cover(data_images, parity, pc, n_parity, live)
}

fn check_parity_against_images_with_cover(
    data_images: &[&[u8]],
    parity: &[SimDev],
    parity_cover: u64,
    n_parity: u32,
    live: Option<&[usize]>,
) -> Result<(), String> {
    let chunk = SWEEP_CHUNK_BYTES as usize;
    let pc = parity_cover as usize;
    let n_parity = n_parity as usize;
    let all: Vec<usize> = (0..n_parity).collect();
    let indices: &[usize] = live.unwrap_or(&all);
    let psnaps: Vec<Option<Vec<u8>>> = (0..n_parity)
        .map(|j| {
            if indices.contains(&j) {
                Some(parity[j].durable_snapshot())
            } else {
                None
            }
        })
        .collect();
    let code = ParityCode::new(data_images.len(), n_parity).unwrap();
    let mut off = 0usize;
    while off < pc {
        let span = (pc - off).min(chunk);
        let shards: Vec<Vec<u8>> = data_images
            .iter()
            .map(|s| {
                let mut v = vec![0u8; span];
                if off < s.len() {
                    let n = (s.len() - off).min(span);
                    v[..n].copy_from_slice(&s[off..off + n]);
                }
                v
            })
            .collect();
        let mut data_shards: Vec<DataShard<ShardRole<'_>>> = shards
            .iter()
            .enumerate()
            .map(|(i, v)| {
                DataShard::new(
                    DataSlot::new(i as u8).unwrap(),
                    ShardRole::Input(v.as_slice()),
                )
            })
            .collect();
        let mut pout: Vec<Vec<u8>> = (0..n_parity).map(|_| vec![0u8; span]).collect();
        let parity: Parities<ShardRole<'_>> = pout
            .iter_mut()
            .enumerate()
            .map(|(j, v)| {
                (
                    ParityKind::try_from(j as u8).unwrap(),
                    ShardRole::Output(v.as_mut_slice()),
                )
            })
            .collect();
        code.solve(SolveRequest {
            data: &mut data_shards,
            parity,
        })
        .unwrap();
        for &j in indices {
            let psnap = psnaps[j].as_ref().expect("live parity snapshot present");
            if pout[j].as_slice() != &psnap[off..off + span] {
                return Err(format!(
                    "parity {j} inconsistent at offset {off} (span {span})"
                ));
            }
        }
        off += span;
    }
    Ok(())
}

/// Pure durable parity audit over exact `[0, parity_cover)`.
pub fn check_parity_exact(
    data: &[SimDev],
    parity: &[SimDev],
    data_lens: &[u64],
    parity_cover: u64,
    live: Option<&[usize]>,
) -> Result<(), String> {
    debug_assert_eq!(data.len(), data_lens.len());
    let dsnaps: Vec<Vec<u8>> = data.iter().map(|d| d.durable_snapshot()).collect();
    let slices: Vec<&[u8]> = dsnaps.iter().map(Vec::as_slice).collect();
    check_parity_against_images_with_cover(&slices, parity, parity_cover, parity.len() as u32, live)
}

/// Parity codeword audit on durable snapshots over `[0, parity_cover)` —
/// where `parity_cover = align_up(max_data_len, max_io_align)`.
/// Everything above `parity_cover` (including the tail metadata window) is not
/// parity. When `live` is `Some`, only those parity indices are checked (a
/// failed member's bytes prove nothing). Returns `Err(context)` on the first
/// inconsistency.
///
/// Pure over durable images: no executor, no RNG. Safe to call at any time.
pub fn check_parity(
    data: &[SimDev],
    parity: &[SimDev],
    data_lens: &[u64],
    n_parity: u32,
    live: Option<&[usize]>,
) -> Result<(), String> {
    let dsnaps: Vec<Vec<u8>> = data.iter().map(|d| d.durable_snapshot()).collect();
    let slices: Vec<&[u8]> = dsnaps
        .iter()
        .zip(data_lens)
        .map(|(s, &len)| &s[..s.len().min(len as usize)])
        .collect();
    let io_align = data
        .iter()
        .chain(parity.iter())
        .map(|d| d.io_align())
        .max()
        .unwrap_or(ferraid_core::blockdev::BLOCK_ALIGN as u32);
    check_parity_against_images(&slices, parity, io_align, n_parity, live)
}

/// `'static`-friendly interior-mutable test wrapper over [`ferraid_core::config_store::ConfigMirror`] for
/// deterministic simulator tests whose executor requires `'static` futures.
pub struct SimMirror(
    std::rc::Rc<std::cell::RefCell<Option<ferraid_core::config_store::ConfigMirror<SimDev>>>>,
);

impl Clone for SimMirror {
    fn clone(&self) -> Self {
        Self(std::rc::Rc::clone(&self.0))
    }
}

impl SimMirror {
    pub fn new(mirror: ferraid_core::config_store::ConfigMirror<SimDev>) -> Self {
        Self(std::rc::Rc::new(std::cell::RefCell::new(Some(mirror))))
    }

    pub fn into_inner(self) -> ferraid_core::config_store::ConfigMirror<SimDev> {
        let mut slot = self.0.borrow_mut();
        slot.take().expect("SimMirror inner missing")
    }

    pub fn current(&self) -> ferraid_core::meta::ArrayMeta {
        self.0
            .borrow()
            .as_ref()
            .expect("SimMirror in use")
            .current()
    }

    pub fn seqno(&self) -> u64 {
        self.0.borrow().as_ref().expect("SimMirror in use").seqno()
    }

    async fn with_mut<R>(
        &self,
        f: impl AsyncFnOnce(&mut ferraid_core::config_store::ConfigMirror<SimDev>) -> R,
    ) -> R {
        struct Restore<'a>(
            &'a std::cell::RefCell<Option<ferraid_core::config_store::ConfigMirror<SimDev>>>,
            Option<ferraid_core::config_store::ConfigMirror<SimDev>>,
        );
        impl Drop for Restore<'_> {
            fn drop(&mut self) {
                if let Some(m) = self.1.take() {
                    *self.0.borrow_mut() = Some(m);
                }
            }
        }
        let mut guard = Restore(
            &self.0,
            Some(
                self.0
                    .borrow_mut()
                    .take()
                    .expect("SimMirror already borrowed"),
            ),
        );
        f(guard.1.as_mut().unwrap()).await
    }

    pub async fn update(
        &self,
        edit: impl FnOnce(&mut ferraid_core::meta::ArrayMeta),
    ) -> Result<u64, ferraid_core::config_store::ConfigStoreError> {
        self.with_mut(async move |m| m.update(edit).await).await
    }

    pub async fn update_reporting_failed(
        &self,
        edit: impl FnOnce(&mut ferraid_core::meta::ArrayMeta),
    ) -> ferraid_core::config_store::ConfigUpdateOutcome<()> {
        self.with_mut(async move |m| m.update_reporting_failed(edit).await)
            .await
    }

    pub async fn roll_forward(
        &self,
    ) -> Result<
        ferraid_core::config_store::AssembleReport,
        ferraid_core::config_store::ConfigStoreError,
    > {
        self.with_mut(async move |m| m.roll_forward().await).await
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ferraid_core::array::DiskHealth;
    use ferraid_core::disk_ref::DiskRef;

    #[test]
    fn assemble_sim_core_supports_absent_ragged_external_intent_and_shadow_audit() {
        const REGION: u64 = 64 * 1024;
        let params = RigParams::new(REGION, [0x77; 16]);
        let mut ex = SimExecutor::from_seed(0xF11_0001);

        // Ragged sizes with mixed 4Kn + 512e atomic units:
        // - data[0]: 20 KiB @ 4096 B (will later boot Absent with zero stand-in SimDev!)
        // - data[1]: 40 KiB @ 512 B (backed by an oversized 64 KiB SimDev clamped to 40 KiB)
        let d0 = SimDev::with_atomic_unit(20 * 1024, 4096, substream(1, "d0"));
        let d1_raw = SimDev::with_atomic_unit(64 * 1024, 512, substream(1, "d1"));
        let pc = pcover(&[20 * 1024, 40 * 1024], 4096);
        let p0 = SimDev::with_atomic_unit(parity_dev_len(pc, REGION), 512, substream(1, "p0"));
        let p1 = SimDev::with_atomic_unit(parity_dev_len(pc, REGION), 4096, substream(1, "p1"));
        let i0 = SimDev::new(intent_dev_len(pc, REGION), substream(1, "i0"));
        let i1 = SimDev::new(intent_dev_len(pc, REGION), substream(1, "i1"));

        // Boot 1: all healthy, p0 uses External, p1 uses OnDisk.
        let core = {
            let (d0, d1_raw, p0, p1, i0, i1) = (
                d0.clone(),
                d1_raw.clone(),
                p0.clone(),
                p1.clone(),
                i0.clone(),
                i1.clone(),
            );
            drive(&mut ex, async move {
                assemble_sim_core(
                    params,
                    vec![
                        DataSlotSpec::healthy(d0),
                        DataSlotSpec::healthy_clamped(d1_raw, 40 * 1024),
                    ],
                    vec![
                        ParitySlotSpec::healthy_with_mode(
                            p0,
                            i0,
                            IntentInitMode::CreateClean,
                            SimIntentMode::External,
                        ),
                        ParitySlotSpec::healthy(p1, i1, IntentInitMode::CreateClean),
                    ],
                )
                .await
            })
            .expect("boot 1 assemble")
        };

        assert_eq!(core.vdev_io_align(0), Some(4096));
        assert_eq!(core.vdev_io_align(1), Some(4096));
        assert!(!core.parity_intent_degraded(0));
        assert!(!core.parity_intent_degraded(1));

        // Write known data to both ragged disks and settle.
        let mut shadow0 = vec![0u8; 20 * 1024];
        let mut shadow1 = vec![0u8; 40 * 1024];
        shadow0[0..4096].fill(0xA1);
        shadow0[16 * 1024..20 * 1024].fill(0xA2);
        shadow1[0..4096].fill(0xB1);
        shadow1[36 * 1024..40 * 1024].fill(0xB2);

        {
            let c = core.clone();
            drive(&mut ex, async move {
                let mut b0a = AlignedBuf::new(4096);
                b0a.as_mut_slice().fill(0xA1);
                c.write(0, 0, &b0a).await.unwrap();
                let mut b0b = AlignedBuf::new(4096);
                b0b.as_mut_slice().fill(0xA2);
                c.write(0, 16 * 1024, &b0b).await.unwrap();

                let mut b1a = AlignedBuf::new(4096);
                b1a.as_mut_slice().fill(0xB1);
                c.write(1, 0, &b1a).await.unwrap();
                let mut b1b = AlignedBuf::new(4096);
                b1b.as_mut_slice().fill(0xB2);
                c.write(1, 36 * 1024, &b1b).await.unwrap();

                c.settle().await.unwrap();
            });
        }

        // Verify SimIntentMode::External was wired onto parity 0:
        // a fatal intent write error degrades intent without failing parity 0.
        i0.push_fault(
            crate::OpKind::Write,
            crate::FaultAction::ErrIo { transient: false },
        );
        shadow1[4096..8192].fill(0xB3);
        {
            let c = core.clone();
            drive(&mut ex, async move {
                let mut b1c = AlignedBuf::new(4096);
                b1c.as_mut_slice().fill(0xB3);
                c.write(1, 4096, &b1c).await.unwrap();
                c.settle().await.unwrap();
            });
        }
        assert!(
            core.parity_intent_degraded(0),
            "External parity 0 must latch intent_degraded on fatal intent EIO"
        );
        let h1 = core.health();
        assert!(
            h1.contains(&(DiskRef::Parity(0), DiskHealth::Healthy)),
            "External must keep parity 0 Healthy: {h1:?}"
        );
        drop(core);

        // Boot 2: data[0] is Absent (no stand-in SimDev!), parity[1] is Failed
        // (no stand-in SimDev!). Pool io_align stays 4096 via Absent metadata.
        let core2 = {
            let (d1_raw, p0, i0) = (d1_raw.clone(), p0.clone(), i0.clone());
            drive(&mut ex, async move {
                assemble_sim_core(
                    params,
                    vec![
                        DataSlotSpec::absent(20 * 1024, 4096),
                        DataSlotSpec::healthy_clamped(d1_raw, 40 * 1024),
                    ],
                    vec![
                        ParitySlotSpec::healthy_with_mode(
                            p0,
                            i0,
                            IntentInitMode::OpenOrRecreate,
                            SimIntentMode::External,
                        ),
                        ParitySlotSpec::failed(parity_dev_len(pc, REGION), 4096),
                    ],
                )
                .await
            })
            .expect("boot 2 degraded assemble")
        };

        let h2 = core2.health();
        assert!(h2.contains(&(DiskRef::Data(0), DiskHealth::Absent)));
        assert!(h2.contains(&(DiskRef::Parity(1), DiskHealth::Failed)));
        assert_eq!(core2.vdev_io_align(1), Some(4096));

        // Degraded read reconstructs absent data[0] exactly without any stand-in SimDev.
        {
            let c = core2.clone();
            drive(&mut ex, async move {
                let mut back = MaybeFilled::new_unfilled(4096);
                let filled = c.read(0, 16 * 1024, &mut back).await.unwrap();
                assert!(filled.as_slice().iter().all(|&b| b == 0xA2));
            });
        }

        // Shadow-based surviving parity audit works unconditionally even when
        // data[0] is Absent and parity[1] is Failed.
        check_parity_against_images(
            &[shadow0.as_slice(), shadow1.as_slice()],
            &[p0, p1],
            4096,
            2,
            Some(&[0]),
        )
        .expect("shadow-based survivor parity audit must pass");
    }
}
