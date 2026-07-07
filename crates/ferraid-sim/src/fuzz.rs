//! The fault-injection fuzz harness (M9).
//!
//! One `fuzz_one(seed, cfg)` call runs a full array lifetime: random
//! geometry, then a sequence of adversarial phases —
//!
//! - **workload**: concurrent unique-lane writes + flushes, then settle
//! - **crash**: cut power to every device (torn per-sector loss) at a
//!   random executor step mid-workload, reopen, recover, then check the
//!   block-contract oracle: committed lanes read back exactly; uncommitted
//!   lanes are per-sector either old or new; recovery closes every write
//!   hole (full parity codeword audit)
//! - **corrupt**: silent bit flips on a random PARITY disk, then a scrub
//!   that must detect the inconsistency and rewrite parity from data
//!   (UNRAID-style: data disks are trusted, there is no attribution)
//! - **fail**: kill a disk mid-life, verify degraded reads against the
//!   shadow, replace and rebuild to completion
//!
//! Every phase boundary re-verifies the full array against the shadow
//! model, and the run ends with a settle + total audit. Determinism: a
//! failing seed reproduces bit-identically.
//!
//! NOTE: oracle re-baselined twice; pre-refactor repro seeds are not
//! comparable. First the blocksum removal (the blocksum store and its
//! "ssd-sums" device are gone), then the M2 per-disk intent refactor: the
//! write-intent log moved from a dedicated "ssd-intent" SimDev into the tail
//! metadata window of EACH parity disk (one log per parity disk), so the
//! same seed explores a different schedule and workload than pre-M2 runs.
//! A power cut now tears a parity disk's data and its own intent log
//! together — exactly the production failure mode.
//!
//! Lanes are written at most once per epoch (an epoch ends at every settle
//! or recovery), which keeps the post-crash legal-state set per lane to
//! {baseline, payload} per sector; after recovery the harness *adopts*
//! whichever legal outcome materialized into the shadow and moves on.

use std::cell::RefCell;
use std::rc::Rc;

use ferraid_common::array::ArrayCore;
use ferraid_common::blockdev::{AlignedBuf, BlockDev};
use ferraid_common::dev_adapters::WindowedDev;
use ferraid_common::disk_ref::DiskRef;
use ferraid_common::intent::{IntentError, IntentLog, IntentParams};
use ferraid_common::layout::ArrayLayout;
use ferraid_common::meta_region::{MetaGeometry, MetaParams};
use ferraid_common::parity::ParityCode;
use rand::Rng;
use rand::seq::{IndexedRandom, SliceRandom};
use rand_chacha::ChaCha8Rng;

use crate::{RunOutcome, SimDev, SimExecutor, substream};

#[derive(Debug, Clone)]
pub struct FuzzConfig {
    pub phases: u32,
    pub lanes_per_epoch: u32,
    /// Crash phases sample larger step cuts and more of them.
    pub adversarial: bool,
}

impl FuzzConfig {
    pub fn small() -> Self {
        Self {
            phases: 4,
            lanes_per_epoch: 10,
            adversarial: false,
        }
    }
    pub fn default_cfg() -> Self {
        Self {
            phases: 8,
            lanes_per_epoch: 16,
            adversarial: false,
        }
    }
    pub fn adversarial() -> Self {
        Self {
            phases: 14,
            lanes_per_epoch: 24,
            adversarial: true,
        }
    }
}

#[derive(Debug)]
pub struct Failure {
    pub seed: u64,
    pub context: String,
}

impl std::fmt::Display for Failure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "fuzz failure (repro: FERRAID_FUZZ_SEED={:#x}): {}",
            self.seed, self.context
        )
    }
}

#[derive(Debug, Default, Clone, Copy)]
pub struct FuzzSummary {
    pub phases: u32,
    pub crashes: u32,
    pub corruptions: u32,
    pub fail_rebuilds: u32,
    pub workloads: u32,
}

struct Geometry {
    data_lens: Vec<u64>,
    n_parity: u32,
    granule: u64,
    region: u64,
}

fn pick_geometry(seed: u64) -> Geometry {
    let mut rng = substream(seed, "geometry");
    let granule = *[8 * 1024u64, 16 * 1024].choose(&mut rng).unwrap();
    let n_data = rng.random_range(2..=4usize);
    let n_parity = rng.random_range(1..=2u32);
    let data_lens = (0..n_data)
        .map(|_| {
            let gc = rng.random_range(3..=6u64);
            // Sometimes a ragged tail (512-aligned) for zero-extension.
            let tail: u64 = if rng.random_bool(0.4) {
                rng.random_range(1..=(granule / 512 - 1)) * 512
            } else {
                granule
            };
            (gc - 1) * granule + tail
        })
        .collect();
    Geometry {
        data_lens,
        n_parity,
        granule,
        region: granule * 4,
    }
}

/// All members are windowed views over `SimDev`s (mirroring production,
/// where everything is `WindowedDev<UringDev>`): a data member is a
/// zero-based full window; a parity member is the usable prefix of its disk,
/// whose tail metadata window carries that disk's own intent log.
type Wdev = WindowedDev<SimDev>;

const FUZZ_UUID: [u8; 16] = [0xFA; 16];

/// Sim-scale tail-metadata params (production uses `MetaParams::default()`;
/// the geometry formula is the contract, the constants are scale).
fn small_meta() -> MetaParams {
    MetaParams {
        config_slot_bytes: 4096,
        headroom: 0,
        align: 4096,
    }
}

/// Smallest parity SimDev length whose tail metadata geometry leaves at
/// least `pcover` usable parity bytes (converges immediately at sim scale).
fn parity_dev_len(pcover: u64, region: u64) -> u64 {
    let mut len = pcover + 8 * 4096;
    loop {
        if let Ok(g) = MetaGeometry::parity(len, region, small_meta())
            && g.usable() >= pcover
        {
            return len;
        }
        len += 4096;
    }
}

/// Format a fresh intent log on `dev`'s tail window; `all_dirty` marks every
/// region (the spare-replacement / recreate-after-damage path).
async fn create_intent(
    dev: &SimDev,
    region: u64,
    pcover: u64,
    all_dirty: bool,
) -> Result<IntentLog<Wdev>, String> {
    let geom = MetaGeometry::parity(dev.len_bytes(), region, small_meta())
        .map_err(|e| format!("meta geometry: {e}"))?;
    let window = geom
        .intent_window(dev.clone())
        .map_err(|e| format!("intent window: {e}"))?;
    let rc = pcover.div_ceil(region);
    let log = IntentLog::create(window, IntentParams::new(FUZZ_UUID, region, rc))
        .await
        .map_err(|e| format!("intent create: {e}"))?;
    if all_dirty {
        log.mark_dirty(0..rc)
            .await
            .map_err(|e| format!("mark all dirty: {e}"))?;
    }
    Ok(log)
}

/// Reopen one parity disk's own intent log from its tail window, mirroring
/// the daemon: a window with no valid header (torn beyond both A/B slots) is
/// recreated ALL-DIRTY — full recovery for that disk, the safe direction.
async fn open_or_recreate_intent(
    dev: &SimDev,
    region: u64,
    pcover: u64,
) -> Result<IntentLog<Wdev>, String> {
    let geom = MetaGeometry::parity(dev.len_bytes(), region, small_meta())
        .map_err(|e| format!("meta geometry: {e}"))?;
    let window = geom
        .intent_window(dev.clone())
        .map_err(|e| format!("intent window: {e}"))?;
    match IntentLog::open(window).await {
        Ok(log) => Ok(log),
        Err(IntentError::NoValidHeader) => create_intent(dev, region, pcover, true).await,
        Err(e) => Err(format!("intent open: {e}")),
    }
}

/// The parity-data member view of one parity SimDev.
fn parity_member(dev: &SimDev, region: u64) -> Result<Wdev, String> {
    let geom = MetaGeometry::parity(dev.len_bytes(), region, small_meta())
        .map_err(|e| format!("meta geometry: {e}"))?;
    geom.parity_data(dev.clone())
        .map_err(|e| format!("parity window: {e}"))
}

struct Rig {
    core: Rc<ArrayCore<Wdev>>,
    data: Vec<SimDev>,
    parity: Vec<SimDev>,
}

struct Harness {
    seed: u64,
    geo: Geometry,
    exe: SimExecutor,
    rig: Rig,
    shadow: Vec<Vec<u8>>,
    epoch: u64,
    summary: FuzzSummary,
}

macro_rules! ensure {
    ($h:expr, $cond:expr, $($arg:tt)*) => {
        if !$cond {
            return Err(Failure { seed: $h.seed, context: format!($($arg)*) });
        }
    };
}

impl Harness {
    fn granules(&self, len: u64) -> u64 {
        len.div_ceil(self.geo.granule)
    }

    fn pcover(&self) -> u64 {
        let max = self.geo.data_lens.iter().copied().max().unwrap();
        self.granules(max) * self.geo.granule
    }

    fn drive<T: 'static>(
        &mut self,
        fut: impl std::future::Future<Output = T> + 'static,
        what: &str,
    ) -> Result<T, Failure> {
        let slot: Rc<RefCell<Option<T>>> = Rc::new(RefCell::new(None));
        {
            let slot = slot.clone();
            self.exe.spawn(async move {
                *slot.borrow_mut() = Some(fut.await);
            });
        }
        let s = slot.clone();
        let out = self.exe.run_until(move || s.borrow().is_some(), 10_000_000);
        if !matches!(out, RunOutcome::PredicateMet) {
            return Err(Failure {
                seed: self.seed,
                context: format!("{what}: executor stalled/budget ({out:?})"),
            });
        }
        let taken = slot.borrow_mut().take();
        Ok(taken.unwrap())
    }

    /// Full read-back of every vdev through the core vs the shadow.
    fn verify_shadow(&mut self, what: &str) -> Result<(), Failure> {
        let core = self.rig.core.clone();
        let lens = self.geo.data_lens.clone();
        let shadow = self.shadow.clone();
        let granule = self.geo.granule;
        let res = self.drive(
            async move {
                for (v, &vlen) in lens.iter().enumerate() {
                    let mut off = 0u64;
                    while off < vlen {
                        let chunk = granule.min(vlen - off) as usize;
                        let mut buf = AlignedBuf::new(chunk);
                        if let Err(e) = core.read(v, off, &mut buf).await {
                            return Err(format!("read vdev {v} off {off}: {e}"));
                        }
                        if buf.as_slice() != &shadow[v][off as usize..off as usize + chunk] {
                            return Err(format!("content mismatch vdev {v} off {off}"));
                        }
                        off += chunk as u64;
                    }
                }
                Ok(())
            },
            what,
        )?;
        res.map_err(|context| Failure {
            seed: self.seed,
            context: format!("{what}: {context}"),
        })
    }

    /// Parity codeword audit on durable snapshots. Call only when settled.
    /// Audits parity bytes [0, pcover) only: the parity-data window is based
    /// at 0, and everything above `usable()` is the tail metadata window
    /// (the intent log), which is not parity.
    fn audit_durable(&mut self, what: &str) -> Result<(), Failure> {
        let dsnaps: Vec<Vec<u8>> = self.rig.data.iter().map(|d| d.durable_snapshot()).collect();
        let psnaps: Vec<Vec<u8>> = self
            .rig
            .parity
            .iter()
            .map(|p| p.durable_snapshot())
            .collect();
        let gsize = self.geo.granule as usize;
        let pcover = self.pcover() as usize;
        let n_parity = self.geo.n_parity as usize;
        let mut code = ParityCode::new(self.geo.data_lens.len(), n_parity).unwrap();
        for gpos in 0..pcover / gsize {
            let gs = gpos * gsize;
            let shards: Vec<Vec<u8>> = dsnaps
                .iter()
                .map(|s| {
                    let mut v = vec![0u8; gsize];
                    if gs < s.len() {
                        let n = (s.len() - gs).min(gsize);
                        v[..n].copy_from_slice(&s[gs..gs + n]);
                    }
                    v
                })
                .collect();
            let refs: Vec<&[u8]> = shards.iter().map(|v| v.as_slice()).collect();
            let mut pout: Vec<Vec<u8>> = (0..n_parity).map(|_| vec![0u8; gsize]).collect();
            let mut prefs: Vec<&mut [u8]> = pout.iter_mut().map(|v| v.as_mut_slice()).collect();
            code.encode(&refs, &mut prefs).unwrap();
            for (j, expect) in pout.iter().enumerate() {
                ensure!(
                    self,
                    expect.as_slice() == &psnaps[j][gs..gs + gsize],
                    "{what}: write hole — parity {j} inconsistent at granule {gpos}"
                );
            }
        }
        Ok(())
    }
}

/// Per-epoch write plan: unique (vdev, lane) targets.
struct Lane {
    vdev: usize,
    off: u64,
    payload: Vec<u8>,
}

fn plan_lanes(seed: u64, epoch: u64, geo: &Geometry, count: u32) -> Vec<Lane> {
    let mut rng = substream(seed, &format!("lanes-{epoch}"));
    let lane_size = 4096u64.min(geo.granule / 2);
    let mut slots: Vec<(usize, u64)> = Vec::new();
    for (v, &vlen) in geo.data_lens.iter().enumerate() {
        let mut off = 0;
        while off + lane_size <= vlen {
            slots.push((v, off));
            off += lane_size;
        }
    }
    slots.shuffle(&mut rng);
    slots
        .into_iter()
        .take(count as usize)
        .enumerate()
        .map(|(k, (vdev, off))| {
            let mut prng = substream(seed, &format!("pay-{epoch}-{k}"));
            let payload: Vec<u8> = (0..lane_size as usize).map(|_| prng.random()).collect();
            Lane { vdev, off, payload }
        })
        .collect()
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Ev {
    Acked { lane: usize },
    FlushIssued { vdev: usize, fid: usize },
    FlushDone { fid: usize },
}

fn committed(events: &[Ev], lanes: &[Lane]) -> Vec<usize> {
    let mut out = Vec::new();
    for (idx, ev) in events.iter().enumerate() {
        if let Ev::FlushIssued { vdev, fid } = *ev
            && events[idx..].contains(&Ev::FlushDone { fid })
        {
            for prior in &events[..idx] {
                if let Ev::Acked { lane } = *prior
                    && lanes[lane].vdev == vdev
                    && !out.contains(&lane)
                {
                    out.push(lane);
                }
            }
        }
    }
    out
}

async fn build_rig_inner(
    seed: u64,
    epoch_tag: &str,
    geo_data: Vec<u64>,
    n_parity: u32,
    granule: u64,
    region: u64,
    devs: Option<(Vec<SimDev>, Vec<SimDev>)>,
) -> Result<Rig, String> {
    let n_data = geo_data.len() as u32;
    let layout =
        ArrayLayout::new(granule, region, n_data, n_parity).map_err(|e| format!("layout: {e}"))?;
    let max_len = geo_data.iter().copied().max().unwrap();
    let pcover = max_len.div_ceil(granule) * granule;

    let (data, parity, fresh) = match devs {
        Some((d, p)) => (d, p, false),
        None => {
            let data: Vec<SimDev> = geo_data
                .iter()
                .enumerate()
                .map(|(i, &l)| SimDev::new(l, substream(seed, &format!("data{i}"))))
                .collect();
            let parity: Vec<SimDev> = (0..n_parity)
                .map(|j| {
                    SimDev::new(
                        parity_dev_len(pcover, region),
                        substream(seed, &format!("parity{j}")),
                    )
                })
                .collect();
            (data, parity, true)
        }
    };

    // One intent log per parity disk, on its own tail window. Fresh logs are
    // clean (SimDevs are zeroed, so the codeword is trivially consistent —
    // no initial sync needed); reopen mirrors the daemon's fallback.
    let mut intents: Vec<IntentLog<Wdev>> = Vec::with_capacity(parity.len());
    for dev in &parity {
        let log = if fresh {
            create_intent(dev, region, pcover, false).await?
        } else {
            open_or_recreate_intent(dev, region, pcover)
                .await
                .map_err(|e| format!("({epoch_tag}) {e}"))?
        };
        intents.push(log);
    }

    let data_members: Vec<Wdev> = data
        .iter()
        .map(|d| {
            WindowedDev::new(d.clone(), 0, d.len_bytes()).map_err(|e| format!("data window: {e}"))
        })
        .collect::<Result<_, String>>()?;
    let parity_members: Vec<Wdev> = parity
        .iter()
        .map(|p| parity_member(p, region))
        .collect::<Result<_, String>>()?;

    let core = ArrayCore::new(layout, data_members, parity_members, intents)
        .map_err(|e| format!("assemble: {e}"))?;

    Ok(Rig { core, data, parity })
}

pub fn fuzz_one(seed: u64, cfg: &FuzzConfig) -> Result<FuzzSummary, Failure> {
    let geo = pick_geometry(seed);
    let mut exe = SimExecutor::from_seed(seed);

    let rig = {
        let (dl, np, g, r) = (geo.data_lens.clone(), geo.n_parity, geo.granule, geo.region);
        let slot: Rc<RefCell<Option<Result<Rig, String>>>> = Rc::new(RefCell::new(None));
        let s2 = slot.clone();
        exe.spawn(async move {
            *s2.borrow_mut() = Some(build_rig_inner(seed, "create", dl, np, g, r, None).await);
        });
        exe.run_until_stalled();
        let taken = slot.borrow_mut().take();
        taken
            .expect("rig future completed")
            .map_err(|context| Failure { seed, context })?
    };

    let shadow = geo
        .data_lens
        .iter()
        .map(|&l| vec![0u8; l as usize])
        .collect();
    let mut h = Harness {
        seed,
        geo,
        exe,
        rig,
        shadow,
        epoch: 0,
        summary: FuzzSummary::default(),
    };

    let mut phase_rng = substream(seed, "phases");
    for phase in 0..cfg.phases {
        h.summary.phases = phase + 1;
        match phase_rng.random_range(0..4u32) {
            0 => workload_phase(&mut h, cfg)?,
            1 => crash_phase(&mut h, cfg, &mut phase_rng)?,
            2 => corrupt_phase(&mut h, &mut phase_rng)?,
            _ => fail_rebuild_phase(&mut h, &mut phase_rng)?,
        }
        h.verify_shadow(&format!("phase {phase} read-back"))?;
    }

    // Final settle + total audit.
    let core = h.rig.core.clone();
    h.drive(
        async move { core.settle().await.map_err(|e| e.to_string()) },
        "final settle",
    )?
    .map_err(|context| Failure { seed, context })?;
    h.audit_durable("final audit")?;
    Ok(h.summary)
}

/// Plain writes + flushes, then settle (commits everything).
fn workload_phase(h: &mut Harness, cfg: &FuzzConfig) -> Result<(), Failure> {
    h.summary.workloads += 1;
    h.epoch += 1;
    let lanes = plan_lanes(h.seed, h.epoch, &h.geo, cfg.lanes_per_epoch);
    let core = h.rig.core.clone();
    let payloads: Vec<(usize, u64, Vec<u8>)> = lanes
        .iter()
        .map(|l| (l.vdev, l.off, l.payload.clone()))
        .collect();
    let res = h.drive(
        async move {
            for (vdev, off, pay) in &payloads {
                let mut buf = AlignedBuf::new(pay.len());
                buf.as_mut_slice().copy_from_slice(pay);
                core.write(*vdev, *off, &buf)
                    .await
                    .map_err(|e| format!("write: {e}"))?;
            }
            core.settle().await.map_err(|e| format!("settle: {e}"))
        },
        "workload phase",
    )?;
    res.map_err(|context| Failure {
        seed: h.seed,
        context,
    })?;
    for l in &lanes {
        h.shadow[l.vdev][l.off as usize..l.off as usize + l.payload.len()]
            .copy_from_slice(&l.payload);
    }
    h.audit_durable("workload settle audit")
}

/// Concurrent writes cut short by a power cut at a random step, then
/// recovery + the block-contract oracle.
fn crash_phase(h: &mut Harness, cfg: &FuzzConfig, rng: &mut ChaCha8Rng) -> Result<(), Failure> {
    h.summary.crashes += 1;
    h.epoch += 1;
    let lanes = Rc::new(plan_lanes(h.seed, h.epoch, &h.geo, cfg.lanes_per_epoch));
    let events: Rc<RefCell<Vec<Ev>>> = Rc::new(RefCell::new(Vec::new()));

    // Two writer tasks split the lanes; flush every third write.
    let fid = Rc::new(RefCell::new(0usize));
    for t in 0..2usize {
        let core = h.rig.core.clone();
        let lanes = lanes.clone();
        let events = events.clone();
        let fid = fid.clone();
        h.exe.spawn(async move {
            let mut k = t;
            while k < lanes.len() {
                let l = &lanes[k];
                let mut buf = AlignedBuf::new(l.payload.len());
                buf.as_mut_slice().copy_from_slice(&l.payload);
                if core.write(l.vdev, l.off, &buf).await.is_ok() {
                    events.borrow_mut().push(Ev::Acked { lane: k });
                    if k % 3 == 2 {
                        let id = {
                            let mut f = fid.borrow_mut();
                            *f += 1;
                            *f
                        };
                        events.borrow_mut().push(Ev::FlushIssued {
                            vdev: l.vdev,
                            fid: id,
                        });
                        if core.flush(l.vdev).await.is_ok() {
                            events.borrow_mut().push(Ev::FlushDone { fid: id });
                        }
                    }
                }
                k += 2;
            }
        });
    }

    let max_cut = if cfg.adversarial { 4000 } else { 1500 };
    let cut = rng.random_range(1..max_cut);
    let _ = h.exe.run_until(|| false, cut);
    let events: Vec<Ev> = events.borrow().clone();

    // The intent log lives ON each parity disk, so this tears parity data
    // and its own log together — the real production failure mode.
    for d in h.rig.data.iter().chain(h.rig.parity.iter()) {
        d.power_cut();
    }
    h.exe.clear_tasks();

    // Reassemble + recover.
    let devs = (h.rig.data.clone(), h.rig.parity.clone());
    let (dl, np, g, r) = (
        h.geo.data_lens.clone(),
        h.geo.n_parity,
        h.geo.granule,
        h.geo.region,
    );
    let seed = h.seed;
    let rig = h
        .drive(
            async move { build_rig_inner(seed, "crash-reopen", dl, np, g, r, Some(devs)).await },
            "crash reopen",
        )?
        .map_err(|context| Failure { seed, context })?;
    h.rig = rig;
    let core = h.rig.core.clone();
    h.drive(
        async move { core.recover().await.map_err(|e| e.to_string()) },
        "recover",
    )?
    .map_err(|context| Failure { seed, context })?;

    // Oracle: committed lanes exact; all lanes legal per-sector; adopt.
    let committed_set = committed(&events, &lanes);
    let core = h.rig.core.clone();
    let lanes2 = lanes.clone();
    let shadow_baseline = h.shadow.clone();
    let read_back: Vec<Vec<u8>> = h
        .drive(
            async move {
                let mut out = Vec::new();
                for l in lanes2.iter() {
                    let mut buf = AlignedBuf::new(l.payload.len());
                    core.read(l.vdev, l.off, &mut buf)
                        .await
                        .map_err(|e| format!("post-recovery read: {e}"))?;
                    out.push(buf.as_slice().to_vec());
                }
                Ok::<_, String>(out)
            },
            "post-recovery reads",
        )?
        .map_err(|context| Failure { seed, context })?;

    for (k, l) in lanes.iter().enumerate() {
        let got = &read_back[k];
        let baseline = &shadow_baseline[l.vdev][l.off as usize..l.off as usize + l.payload.len()];
        if committed_set.contains(&k) {
            ensure!(
                h,
                got == &l.payload,
                "committed lane {k} lost (vdev {}, off {})",
                l.vdev,
                l.off
            );
        } else {
            for (s, sector) in got.chunks(512).enumerate() {
                let want_new = &l.payload[s * 512..s * 512 + sector.len()];
                let want_old = &baseline[s * 512..s * 512 + sector.len()];
                ensure!(
                    h,
                    sector == want_new || sector == want_old,
                    "lane {k} sector {s} holds a third value"
                );
            }
        }
        // Adopt the materialized outcome.
        h.shadow[l.vdev][l.off as usize..l.off as usize + got.len()].copy_from_slice(got);
    }

    // Recovery must have closed every write hole.
    let core = h.rig.core.clone();
    h.drive(
        async move { core.settle().await.map_err(|e| e.to_string()) },
        "post-crash settle",
    )?
    .map_err(|context| Failure { seed, context })?;
    h.audit_durable("post-recovery audit")
}

/// Silent PARITY corruption then a scrub that must restore consistency.
///
/// Data-disk corruption is no longer a recoverable event: with no content
/// hashes scrub cannot attribute a mismatch, trusts data, and rewrites
/// parity to match whatever the data disks hold (see the trust model in
/// `ArrayCore`). Only parity corruption is a repairable fault, so that is
/// the only arm this phase exercises.
fn corrupt_phase(h: &mut Harness, rng: &mut ChaCha8Rng) -> Result<(), Failure> {
    h.summary.corruptions += 1;
    let core = h.rig.core.clone();
    h.drive(
        async move { core.settle().await.map_err(|e| e.to_string()) },
        "pre-corrupt settle",
    )?
    .map_err(|context| Failure {
        seed: h.seed,
        context,
    })?;

    // Pick a range of PARITY DATA on one parity disk: offsets stay within
    // [0, pcover), which the parity-data window maps at base 0 — never the
    // tail metadata window (intent-log damage is a different fault, and
    // corrupting it here would invalidate the scrub assertions below).
    // After the settle above the codeword is consistent at every granule
    // position, so flipping bits is guaranteed to differ from the
    // recomputed parity.
    let j = rng.random_range(0..h.rig.parity.len());
    let dev = &h.rig.parity[j];
    let granule = rng.random_range(0..h.pcover() / h.geo.granule);
    let gstart = granule * h.geo.granule;
    let span = h.geo.granule;
    let len = rng.random_range(64..=span.min(2048));
    let off = gstart + rng.random_range(0..=(span - len));
    let mut crng = substream(h.seed, &format!("corrupt-{}", h.summary.corruptions));
    dev.corrupt_durable(off, len, &mut crng);

    // Data disks must come through the scrub byte-identical.
    let data_before: Vec<Vec<u8>> = h.rig.data.iter().map(|d| d.durable_snapshot()).collect();

    let core = h.rig.core.clone();
    let report = h
        .drive(
            async move {
                loop {
                    let r = core.scrub_step(16).await.map_err(|e| e.to_string())?;
                    if r.done {
                        return Ok::<_, String>(r);
                    }
                }
            },
            "scrub",
        )?
        .map_err(|context| Failure {
            seed: h.seed,
            context,
        })?;
    // Deterministic (not a soft check): the array was settled-consistent
    // before the bit flips, so the corrupted granule mismatches and scrub
    // must have rewritten it.
    ensure!(
        h,
        report.repaired_parity >= 1,
        "parity corruption not repaired by scrub: {report:?}"
    );

    // Post-scrub the durable codeword must be green again, and the data
    // disks untouched (scrub only ever writes parity).
    h.audit_durable("post-scrub audit")?;
    let data_after: Vec<Vec<u8>> = h.rig.data.iter().map(|d| d.durable_snapshot()).collect();
    ensure!(
        h,
        data_before == data_after,
        "scrub modified a data disk (must only rewrite parity)"
    );
    Ok(())
}

/// Kill a disk, verify degraded reads, replace and rebuild.
fn fail_rebuild_phase(h: &mut Harness, rng: &mut ChaCha8Rng) -> Result<(), Failure> {
    h.summary.fail_rebuilds += 1;
    let core = h.rig.core.clone();
    h.drive(
        async move { core.settle().await.map_err(|e| e.to_string()) },
        "pre-fail settle",
    )?
    .map_err(|context| Failure {
        seed: h.seed,
        context,
    })?;

    let n = h.rig.data.len();
    let victim = rng.random_range(0..n + h.rig.parity.len());
    let (target, spare_len) = if victim < n {
        (DiskRef::Data(victim as u32), h.geo.data_lens[victim])
    } else {
        // A parity spare is a parity-shaped disk: usable prefix >= pcover
        // plus its own tail metadata window.
        (
            DiskRef::Parity((victim - n) as u32),
            parity_dev_len(h.pcover(), h.geo.region),
        )
    };
    match target {
        DiskRef::Data(i) => h.rig.data[i as usize].kill(),
        DiskRef::Parity(j) => h.rig.parity[j as usize].kill(),
    }
    h.rig.core.fail_disk(target);

    // Degraded correctness before the rebuild.
    h.verify_shadow("degraded read-back")?;

    let spare = SimDev::new(
        spare_len,
        substream(h.seed, &format!("spare-{}", h.summary.fail_rebuilds)),
    );
    match target {
        DiskRef::Data(i) => {
            let member =
                WindowedDev::new(spare.clone(), 0, spare.len_bytes()).map_err(|e| Failure {
                    seed: h.seed,
                    context: format!("spare window: {e}"),
                })?;
            h.rig
                .core
                .replace_disk(target, member, None)
                .map_err(|e| Failure {
                    seed: h.seed,
                    context: format!("replace: {e}"),
                })?;
            h.rig.data[i as usize] = spare;
        }
        DiskRef::Parity(j) => {
            // Parity spare: fresh ALL-DIRTY log on its own tail window (the
            // old log died with the old disk).
            let (region, pcover) = (h.geo.region, h.pcover());
            let sp = spare.clone();
            let log = h
                .drive(
                    async move { create_intent(&sp, region, pcover, true).await },
                    "spare intent",
                )?
                .map_err(|context| Failure {
                    seed: h.seed,
                    context,
                })?;
            let member = parity_member(&spare, region).map_err(|context| Failure {
                seed: h.seed,
                context,
            })?;
            h.rig
                .core
                .replace_disk(target, member, Some(log))
                .map_err(|e| Failure {
                    seed: h.seed,
                    context: format!("replace: {e}"),
                })?;
            h.rig.parity[j as usize] = spare;
        }
    }

    let core = h.rig.core.clone();
    h.drive(
        async move {
            loop {
                let p = core.rebuild_step(8).await.map_err(|e| e.to_string())?;
                if p.done {
                    return Ok::<_, String>(());
                }
            }
        },
        "rebuild",
    )?
    .map_err(|context| Failure {
        seed: h.seed,
        context,
    })?;

    let core = h.rig.core.clone();
    h.drive(
        async move { core.settle().await.map_err(|e| e.to_string()) },
        "post-rebuild settle",
    )?
    .map_err(|context| Failure {
        seed: h.seed,
        context,
    })?;
    h.audit_durable("post-rebuild audit")
}
