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
//!   hole (full parity + blocksum audit)
//! - **corrupt**: silent bit flips on a random disk, then a scrub that must
//!   detect, attribute, and repair them
//! - **fail**: kill a disk mid-life, verify degraded reads against the
//!   shadow, replace and rebuild to completion
//!
//! Every phase boundary re-verifies the full array against the shadow
//! model, and the run ends with a settle + total audit. Determinism: a
//! failing seed reproduces bit-identically.
//!
//! Lanes are written at most once per epoch (an epoch ends at every settle
//! or recovery), which keeps the post-crash legal-state set per lane to
//! {baseline, payload} per sector; after recovery the harness *adopts*
//! whichever legal outcome materialized into the shadow and moves on.

use std::cell::RefCell;
use std::rc::Rc;

use ferraid_common::array::{ArrayCore, VerifyMode};
use ferraid_common::blockdev::{AlignedBuf, BlockDev};
use ferraid_common::blocksum::{BlocksumParams, BlocksumStore, DiskRef, hash_granule};
use ferraid_common::intent::{IntentLog, IntentParams};
use ferraid_common::layout::ArrayLayout;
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

struct Rig {
    core: Rc<ArrayCore<SimDev>>,
    data: Vec<SimDev>,
    parity: Vec<SimDev>,
    ssd_sums: SimDev,
    ssd_intent: SimDev,
}

struct Harness {
    seed: u64,
    geo: Geometry,
    exe: SimExecutor,
    rig: Rig,
    shadow: Vec<Vec<u8>>,
    /// Granule indices known to carry hashes (acked writes), per vdev.
    written: Vec<std::collections::BTreeSet<u64>>,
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

    /// Parity + blocksum audit on durable snapshots. Call only when settled.
    fn audit_durable(&mut self, what: &str) -> Result<(), Failure> {
        let dsnaps: Vec<Vec<u8>> = self.rig.data.iter().map(|d| d.durable_snapshot()).collect();
        let psnaps: Vec<Vec<u8>> = self
            .rig
            .parity
            .iter()
            .map(|p| p.durable_snapshot())
            .collect();
        let gsize = self.geo.granule as usize;
        let n_parity = self.geo.n_parity as usize;
        let mut code = ParityCode::new(self.geo.data_lens.len(), n_parity).unwrap();
        for gpos in 0..psnaps[0].len() / gsize {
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

        // Blocksums vs durable content.
        let core = self.rig.core.clone();
        let lens = self.geo.data_lens.clone();
        let granule = self.geo.granule;
        let res = self.drive(
            async move {
                let seed = core.blocksums().params().array_seed();
                for (i, snap) in dsnaps.iter().enumerate() {
                    for g in 0..lens[i].div_ceil(granule) {
                        let stored = match core.blocksums().get(DiskRef::Data(i as u32), g).await {
                            Ok(s) => s,
                            Err(e) => return Err(format!("sums get: {e}")),
                        };
                        let gs = (g * granule) as usize;
                        let mut content = vec![0u8; granule as usize];
                        let n = (snap.len() - gs).min(granule as usize);
                        content[..n].copy_from_slice(&snap[gs..gs + n]);
                        if stored == ferraid_common::blocksum::HASH_UNKNOWN {
                            if content.iter().any(|&b| b != 0) {
                                return Err(format!("data {i} granule {g}: UNKNOWN, nonzero"));
                            }
                        } else if hash_granule(seed, &content) != stored {
                            return Err(format!("data {i} granule {g}: hash mismatch"));
                        }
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
    devs: Option<(Vec<SimDev>, Vec<SimDev>, SimDev, SimDev)>,
) -> Result<Rig, String> {
    let n_data = geo_data.len() as u32;
    let layout =
        ArrayLayout::new(granule, region, n_data, n_parity).map_err(|e| format!("layout: {e}"))?;
    let max_len = geo_data.iter().copied().max().unwrap();
    let pcover = max_len.div_ceil(granule) * granule;

    let (data, parity, ssd_sums, ssd_intent, fresh) = match devs {
        Some((d, p, s, i)) => (d, p, s, i, false),
        None => {
            let data: Vec<SimDev> = geo_data
                .iter()
                .enumerate()
                .map(|(i, &l)| SimDev::new(l, substream(seed, &format!("data{i}"))))
                .collect();
            let parity: Vec<SimDev> = (0..n_parity)
                .map(|j| SimDev::new(pcover, substream(seed, &format!("parity{j}"))))
                .collect();
            let total: u64 = geo_data.iter().map(|&l| l.div_ceil(granule)).sum::<u64>()
                + n_parity as u64 * (pcover / granule);
            let ssd_sums = SimDev::new((16 + total) * 4096, substream(seed, "ssd-sums"));
            let ssd_intent = SimDev::new(64 * 4096, substream(seed, "ssd-intent"));
            (data, parity, ssd_sums, ssd_intent, true)
        }
    };

    let (sums, intent) = if fresh {
        let mut disks = Vec::new();
        for (i, &l) in geo_data.iter().enumerate() {
            disks.push((DiskRef::Data(i as u32), l.div_ceil(granule)));
        }
        for j in 0..n_parity {
            disks.push((DiskRef::Parity(j), pcover / granule));
        }
        let sums = BlocksumStore::create(
            ssd_sums.clone(),
            BlocksumParams::new([0xFA; 16], seed ^ 0xF422, granule, disks),
        )
        .await
        .map_err(|e| format!("sums create: {e}"))?;
        let intent = IntentLog::create(
            ssd_intent.clone(),
            IntentParams::new([0xFA; 16], region, pcover.div_ceil(region)),
        )
        .await
        .map_err(|e| format!("intent create: {e}"))?;
        ssd_sums.flush().await.map_err(|e| format!("{e}"))?;
        ssd_intent.flush().await.map_err(|e| format!("{e}"))?;
        (sums, intent)
    } else {
        let sums = BlocksumStore::open(ssd_sums.clone())
            .await
            .map_err(|e| format!("sums open ({epoch_tag}): {e}"))?;
        let intent = IntentLog::open(ssd_intent.clone())
            .await
            .map_err(|e| format!("intent open ({epoch_tag}): {e}"))?;
        (sums, intent)
    };

    let core = ArrayCore::new(
        layout,
        data.clone(),
        parity.clone(),
        sums,
        intent,
        VerifyMode::Aligned,
    )
    .map_err(|e| format!("assemble: {e}"))?;

    Ok(Rig {
        core,
        data,
        parity,
        ssd_sums,
        ssd_intent,
    })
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
    let written = geo.data_lens.iter().map(|_| Default::default()).collect();
    let mut h = Harness {
        seed,
        geo,
        exe,
        rig,
        shadow,
        written,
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
        h.written[l.vdev].insert(l.off / h.geo.granule);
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

    for d in h.rig.data.iter().chain(h.rig.parity.iter()) {
        d.power_cut();
    }
    h.rig.ssd_sums.power_cut();
    h.rig.ssd_intent.power_cut();
    h.exe.clear_tasks();

    // Reassemble + recover.
    let devs = (
        h.rig.data.clone(),
        h.rig.parity.clone(),
        h.rig.ssd_sums.clone(),
        h.rig.ssd_intent.clone(),
    );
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
        if events.contains(&Ev::Acked { lane: k }) {
            h.written[l.vdev].insert(l.off / h.geo.granule);
        }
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

/// Silent corruption then a scrub that must repair it.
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

    // One victim disk, one range inside a granule that carries a hash —
    // corruption of never-written (hash-UNKNOWN) space is legitimately
    // unattributable, and scrub reporting it unrecoverable is correct.
    let n = h.rig.data.len();
    let mut candidates: Vec<(usize, u64)> = Vec::new();
    for (v, set) in h.written.iter().enumerate() {
        for &g in set {
            candidates.push((v, g));
        }
    }
    // Parity carries a hash wherever any vdev wrote.
    let parity_granules: std::collections::BTreeSet<u64> =
        h.written.iter().flatten().copied().collect();
    for j in 0..h.rig.parity.len() {
        for &g in &parity_granules {
            candidates.push((n + j, g));
        }
    }
    if candidates.is_empty() {
        // Nothing hash-covered yet; corruption would be unattributable.
        return workload_phase(h, &FuzzConfig::small());
    }
    let &(victim, granule) = candidates
        .get(rng.random_range(0..candidates.len()))
        .unwrap();
    let dev = if victim < n {
        &h.rig.data[victim]
    } else {
        &h.rig.parity[victim - n]
    };
    let gstart = granule * h.geo.granule;
    let span = h.geo.granule.min(dev.len_bytes() - gstart);
    let len = rng.random_range(64..=span.min(2048));
    let off = gstart + rng.random_range(0..=(span - len));
    let mut crng = substream(h.seed, &format!("corrupt-{}", h.summary.corruptions));
    dev.corrupt_durable(off, len, &mut crng);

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
    ensure!(
        h,
        report.unrecoverable == 0,
        "single-disk corruption must be recoverable: {report:?}"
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
        (DiskRef::Parity((victim - n) as u32), h.pcover())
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
    h.rig
        .core
        .replace_disk(target, spare.clone())
        .map_err(|e| Failure {
            seed: h.seed,
            context: format!("replace: {e}"),
        })?;
    match target {
        DiskRef::Data(i) => h.rig.data[i as usize] = spare,
        DiskRef::Parity(j) => h.rig.parity[j as usize] = spare,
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
