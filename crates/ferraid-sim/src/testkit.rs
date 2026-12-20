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

use ferraid_core::array::{ArrayCore, ArrayError, DataMemberInit, ParityMemberInit};
use ferraid_core::blockdev::{AlignedBuf, BlockDev};
use ferraid_core::intent::{IntentError, IntentLog, IntentParams};
use ferraid_core::layout::ArrayLayout;
use ferraid_core::parity::{DataShard, DataSlot, ParityCode, ParityKind, ParityShardMut};

use crate::{RunOutcome, SimDev, SimExecutor, substream};

/// Geometry + identity knobs shared by every rig builder. `granule`/`region`
/// are fixed constants in the integration tests and randomized in the fuzz
/// harness; `uuid` is stamped into each intent-log header (it is part of the
/// durable image, so distinct suites keep distinct uuids).
#[derive(Clone, Copy)]
pub struct RigParams {
    pub granule: u64,
    pub region: u64,
    pub uuid: [u8; 16],
}

impl RigParams {
    pub fn new(granule: u64, region: u64, uuid: [u8; 16]) -> Self {
        Self {
            granule,
            region,
            uuid,
        }
    }
}

/// Granule count covering `len`.
pub fn granules(len: u64, granule: u64) -> u64 {
    len.div_ceil(granule)
}

/// Bytes of parity coverage: the largest data disk rounded up to a granule.
pub fn pcover(data_lens: &[u64], granule: u64) -> u64 {
    granules(data_lens.iter().copied().max().unwrap(), granule) * granule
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

/// Reopen one parity disk's standalone intent log, mirroring the daemon: a log
/// with no valid header (torn beyond both A/B slots) is recreated ALL-DIRTY —
/// full recovery for that disk, the safe direction.
pub async fn open_or_recreate_intent(
    dev: &SimDev,
    region: u64,
    pcover: u64,
    uuid: [u8; 16],
) -> Result<IntentLog<SimDev>, String> {
    match IntentLog::open(dev.clone()).await {
        Ok(log) => Ok(log),
        Err(IntentError::NoValidHeader) => create_intent(dev, region, pcover, uuid, true).await,
        Err(e) => Err(format!("intent open: {e}")),
    }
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
        let layout = ArrayLayout::new(p.granule, p.region, n_data, n_parity)
            .map_err(|e| format!("layout: {e}"))?;
        let pc = pcover(data_lens, p.granule);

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
    granule: u64,
) -> Result<(), String> {
    for (v, &vlen) in data_lens.iter().enumerate() {
        let mut off = 0u64;
        while off < vlen {
            let chunk = granule.min(vlen - off) as usize;
            let mut buf = AlignedBuf::new(chunk);
            core.read(v, off, &mut buf)
                .await
                .map_err(|e| format!("read vdev {v} off {off}: {e}"))?;
            if buf.as_slice() != &shadow[v][off as usize..off as usize + chunk] {
                return Err(format!("content mismatch vdev {v} off {off}"));
            }
            off += chunk as u64;
        }
    }
    Ok(())
}

/// Parity codeword audit on durable snapshots over `[0, parity_cover)` —
/// where `parity_cover = align_up(max_data_len, max_io_align)` and the final
/// partial granule is clamped to `(parity_cover - gstart).min(granule)`.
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
    granule: u64,
    live: Option<&[usize]>,
) -> Result<(), String> {
    let dsnaps: Vec<Vec<u8>> = data.iter().map(|d| d.durable_snapshot()).collect();
    let psnaps: Vec<Vec<u8>> = parity.iter().map(|p| p.durable_snapshot()).collect();
    let gsize = granule as usize;
    let io_align = data
        .iter()
        .chain(parity.iter())
        .map(|d| d.io_align() as u64)
        .max()
        .unwrap_or(ferraid_core::blockdev::BLOCK_ALIGN as u64)
        .max(2);
    let max_data = data_lens.iter().copied().max().unwrap_or(0);
    let pc = ferraid_core::layout::align_up(max_data, io_align) as usize;
    let n_parity = n_parity as usize;
    let all: Vec<usize> = (0..n_parity).collect();
    let indices: &[usize] = live.unwrap_or(&all);
    let code = ParityCode::new(data_lens.len(), n_parity).unwrap();
    for gpos in 0..pc.div_ceil(gsize) {
        let gs = gpos * gsize;
        let span = (pc - gs).min(gsize);
        let shards: Vec<Vec<u8>> = dsnaps
            .iter()
            .map(|s| {
                let mut v = vec![0u8; span];
                if gs < s.len() {
                    let n = (s.len() - gs).min(span);
                    v[..n].copy_from_slice(&s[gs..gs + n]);
                }
                v
            })
            .collect();
        let data_shards: Vec<DataShard<'_>> = shards
            .iter()
            .enumerate()
            .map(|(i, v)| DataShard::new(DataSlot::new(i as u8).unwrap(), v.as_slice()))
            .collect();
        let mut pout: Vec<Vec<u8>> = (0..n_parity).map(|_| vec![0u8; span]).collect();
        let mut par_shards: Vec<ParityShardMut<'_>> = pout
            .iter_mut()
            .enumerate()
            .map(|(j, v)| {
                ParityShardMut::new(ParityKind::try_from(j as u8).unwrap(), v.as_mut_slice())
            })
            .collect();
        code.encode(&data_shards, &mut par_shards).unwrap();
        for &j in indices {
            if pout[j].as_slice() != &psnaps[j][gs..gs + span] {
                return Err(format!("parity {j} inconsistent at granule {gpos}"));
            }
        }
    }
    Ok(())
}

/// `'static`-friendly interior-mutable test wrapper over [`ConfigMirror`] for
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
    ) -> Result<
        u64,
        (
            Option<ferraid_core::config_store::FailedReplica>,
            ferraid_core::config_store::ConfigStoreError,
        ),
    > {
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
