//! Shared test scaffolding for the sim tier.
//!
//! Both the integration tests (`tests/*`) and the in-crate fuzz harness
//! (`fuzz.rs`) assemble the same rig: an [`ArrayCore`] whose members are
//! `WindowedDev<SimDev>` views — data members are zero-based full windows;
//! each parity member is the usable prefix of its disk, whose tail metadata
//! window carries that disk's own intent log. This module is the single
//! source of truth for building that rig, driving futures on the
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

use ferraid_core::array::ArrayCore;
use ferraid_core::blockdev::{AlignedBuf, BlockDev};
use ferraid_core::dev_adapters::WindowedDev;
use ferraid_core::intent::{IntentError, IntentLog, IntentParams};
use ferraid_core::layout::ArrayLayout;
use ferraid_core::meta_region::{MetaGeometry, MetaParams};
use ferraid_core::parity::ParityCode;

use crate::{RunOutcome, SimDev, SimExecutor, substream};

/// All members are windowed views over `SimDev`s, mirroring production where
/// everything is `WindowedDev<UringDev>`.
pub type Wdev = WindowedDev<SimDev>;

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

/// Dedicated Partition 2 length used at sim scale (1 anchor + 2 config slots +
/// 4 intent pages = 28 KiB).
pub const SMALL_META_PART_BYTES: u64 = 28 * 1024;

/// Sim-scale Partition 2 metadata params (production uses `MetaParams::default()`;
/// the geometry formula is the contract, the constants are scale).
pub fn small_meta() -> MetaParams {
    MetaParams {
        config_slot_bytes: 4096,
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

/// Smallest parity SimDev length whose Partition 1 payload prefix + dedicated
/// Partition 2 tail (`SMALL_META_PART_BYTES`) leaves at least `pcover` usable
/// parity bytes.
pub fn parity_dev_len(pcover: u64, region: u64) -> u64 {
    let usable = ferraid_core::layout::align_up(pcover.max(4096), 4096);
    assert!(
        MetaGeometry::dedicated_partition(SMALL_META_PART_BYTES, usable, region, small_meta())
            .is_ok(),
        "sim parity pcover={pcover} region={region} exceeds SMALL_META_PART_BYTES"
    );
    usable + SMALL_META_PART_BYTES
}

/// The parity-data member view (Partition 1 prefix) of one parity SimDev.
pub fn parity_member(dev: &SimDev, region: u64) -> Result<Wdev, String> {
    let payload_len = dev
        .len_bytes()
        .checked_sub(SMALL_META_PART_BYTES)
        .ok_or_else(|| "parity SimDev shorter than SMALL_META_PART_BYTES".to_string())?;
    let _geom =
        MetaGeometry::dedicated_partition(SMALL_META_PART_BYTES, payload_len, region, small_meta())
            .map_err(|e| format!("meta geometry: {e}"))?;
    WindowedDev::new(dev.clone(), 0, payload_len).map_err(|e| format!("parity window: {e}"))
}

/// The intent-log window inside Partition 2 of one parity SimDev.
pub fn parity_intent_window(dev: &SimDev, region: u64) -> Result<Wdev, String> {
    let payload_len = dev
        .len_bytes()
        .checked_sub(SMALL_META_PART_BYTES)
        .ok_or_else(|| "parity SimDev shorter than SMALL_META_PART_BYTES".to_string())?;
    let geom =
        MetaGeometry::dedicated_partition(SMALL_META_PART_BYTES, payload_len, region, small_meta())
            .map_err(|e| format!("meta geometry: {e}"))?;
    WindowedDev::new(dev.clone(), payload_len, geom.intent_window_len())
        .map_err(|e| format!("intent window: {e}"))
}

/// Format a fresh intent log on `dev`'s Partition 2 window; `all_dirty` marks
/// every region (the spare-replacement / recreate-after-damage path).
pub async fn create_intent(
    dev: &SimDev,
    region: u64,
    pcover: u64,
    uuid: [u8; 16],
    all_dirty: bool,
) -> Result<IntentLog<Wdev>, String> {
    let window = parity_intent_window(dev, region)?;
    let rc = pcover.div_ceil(region);
    let log = IntentLog::create(window, IntentParams::new(uuid, region, rc))
        .await
        .map_err(|e| format!("intent create: {e}"))?;
    if all_dirty {
        log.mark_dirty(0..rc)
            .await
            .map_err(|e| format!("mark all dirty: {e}"))?;
    }
    Ok(log)
}

/// Reopen one parity disk's own intent log from its Partition 2 window,
/// mirroring the daemon: a window with no valid header (torn beyond both A/B
/// slots) is recreated ALL-DIRTY — full recovery for that disk, the safe
/// direction.
pub async fn open_or_recreate_intent(
    dev: &SimDev,
    region: u64,
    pcover: u64,
    uuid: [u8; 16],
) -> Result<IntentLog<Wdev>, String> {
    let window = parity_intent_window(dev, region)?;
    match IntentLog::open(window).await {
        Ok(log) => Ok(log),
        Err(IntentError::NoValidHeader) => create_intent(dev, region, pcover, uuid, true).await,
        Err(e) => Err(format!("intent open: {e}")),
    }
}

/// An `ArrayCore` plus handles to the underlying SimDevs (the durable images
/// the oracle inspects). Cheap-clone handles: reconstructing the struct after
/// a spare swap is just cloning the vecs.
pub struct SimRig {
    pub core: Rc<ArrayCore<Wdev>>,
    pub data: Vec<SimDev>,
    pub parity: Vec<SimDev>,
}

impl SimRig {
    /// Fresh build from a master seed: data disks draw `data{i}`, parity disks
    /// draw `parity{j}`; each parity gets a clean intent log on its tail
    /// window (SimDevs are zeroed, so the codeword is trivially consistent —
    /// no initial sync needed).
    pub async fn build(
        seed: u64,
        data_lens: &[u64],
        n_parity: u32,
        p: RigParams,
    ) -> Result<SimRig, String> {
        Self::assemble(seed, data_lens, n_parity, p, None).await
    }

    /// Reassemble from existing (possibly post-crash) devices, reopening each
    /// parity disk's own log (recreating all-dirty on a destroyed header).
    pub async fn reopen(
        data: Vec<SimDev>,
        parity: Vec<SimDev>,
        data_lens: &[u64],
        n_parity: u32,
        p: RigParams,
    ) -> Result<SimRig, String> {
        Self::assemble(0, data_lens, n_parity, p, Some((data, parity))).await
    }

    async fn assemble(
        seed: u64,
        data_lens: &[u64],
        n_parity: u32,
        p: RigParams,
        devs: Option<(Vec<SimDev>, Vec<SimDev>)>,
    ) -> Result<SimRig, String> {
        let n_data = data_lens.len() as u32;
        let layout = ArrayLayout::new(p.granule, p.region, n_data, n_parity)
            .map_err(|e| format!("layout: {e}"))?;
        let pc = pcover(data_lens, p.granule);

        let (data, parity, fresh) = match devs {
            Some((d, pp)) => (d, pp, false),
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
                (data, parity, true)
            }
        };

        let mut intents: Vec<IntentLog<Wdev>> = Vec::with_capacity(parity.len());
        for dev in &parity {
            let log = if fresh {
                create_intent(dev, p.region, pc, p.uuid, false).await?
            } else {
                open_or_recreate_intent(dev, p.region, pc, p.uuid).await?
            };
            intents.push(log);
        }

        let data_members: Vec<Wdev> = data
            .iter()
            .map(|d| {
                WindowedDev::new(d.clone(), 0, d.len_bytes())
                    .map_err(|e| format!("data window: {e}"))
            })
            .collect::<Result<_, String>>()?;
        let parity_members: Vec<Wdev> = parity
            .iter()
            .map(|pp| parity_member(pp, p.region))
            .collect::<Result<_, String>>()?;

        let core = ArrayCore::new(layout, data_members, parity_members, intents)
            .map_err(|e| format!("assemble: {e}"))?;

        Ok(SimRig { core, data, parity })
    }
}

/// Power-cut every device: the intent logs live ON the parity disks, so one
/// cut tears each parity disk's data and its own log together — the real
/// production failure mode.
pub fn power_cut_all(rig: &SimRig) {
    for d in rig.data.iter().chain(rig.parity.iter()) {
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
    core: &ArrayCore<Wdev>,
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
    let mut code = ParityCode::new(data_lens.len(), n_parity).unwrap();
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
        let refs: Vec<&[u8]> = shards.iter().map(|v| v.as_slice()).collect();
        let mut pout: Vec<Vec<u8>> = (0..n_parity).map(|_| vec![0u8; span]).collect();
        let mut prefs: Vec<&mut [u8]> = pout.iter_mut().map(|v| v.as_mut_slice()).collect();
        code.encode(&refs, &mut prefs).unwrap();
        for &j in indices {
            if pout[j].as_slice() != &psnaps[j][gs..gs + span] {
                return Err(format!("parity {j} inconsistent at granule {gpos}"));
            }
        }
    }
    Ok(())
}
