//! The fault-injection fuzz harness (M9).
//!
//! One `fuzz_one(seed, cfg)` call runs a full array lifetime: random
//! geometry, then a sequence of adversarial phases —
//!
//! - **workload**: concurrent unique-lane writes + flushes, then settle; a
//!   seeded ~25% sub-branch also runs a full scrub concurrently with the
//!   writers (must find nothing to repair — see [`workload_phase`])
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
//! - **fault**: arm a device fault (transient/fatal `ErrIo`, the lying
//!   `DropWrite` cache, or `DelaySteps` reordering) on one member, then run
//!   the crash workload so the same block-contract oracle judges the
//!   result (see [`fault_phase`]/[`crash_workload`])
//! - **degraded crash**: fail one member, keep guest IO running degraded
//!   (plus, for a data victim, degraded READS of the failed vdev racing the
//!   surviving writers at shared stripe offsets), power-cut mid-window,
//!   reopen, RE-FAIL the member BEFORE recovery, audit on the survivors,
//!   then replace + rebuild (see [`degraded_crash_phase`])
//!
//! Every phase boundary re-verifies the full array against the shadow
//! model, and the run ends with a settle + total audit. Determinism: a
//! failing seed reproduces bit-identically.
//!
//! NOTE: oracle re-baselined three times; pre-refactor repro seeds are not
//! comparable. First the blocksum removal (the blocksum store and its
//! "ssd-sums" device are gone), then the M2 per-disk intent refactor: the
//! write-intent log moved from a dedicated "ssd-intent" SimDev into the tail
//! metadata window of EACH parity disk (one log per parity disk), so the
//! same seed explores a different schedule and workload than pre-M2 runs.
//! A power cut now tears a parity disk's data and its own intent log
//! together — exactly the production failure mode. Third, adding the fault
//! phase widened the phase draw from `0..4` to `0..5`, shifting every
//! subsequent draw — expected and accepted (repro seeds are re-baselined per
//! harness change). The workload phase's concurrent-scrub sub-branch draws
//! from its own substream (`wl-scrub-{epoch}`), so it perturbs no existing
//! draw sequence — but runs where it fires schedule extra scrub tasks, so
//! those seeds explore a different interleaving than pre-branch runs.
//! Fourth: adding the degraded-crash phase widened the phase draw from
//! `0..5` to `0..6` — the same accepted re-baseline. The new phase draws
//! everything else from its own fresh substreams (`degraded-crash-{n}`,
//! `dg-spare-{n}`), never from `phase_rng`, so the phase-selection stream
//! itself is perturbed only by the widened range.
//!
//! Lanes are written at most once per epoch (an epoch ends at every settle
//! or recovery), which keeps the post-crash legal-state set per lane to
//! {baseline, payload} per sector; after recovery the harness *adopts*
//! whichever legal outcome materialized into the shadow and moves on.

use std::cell::RefCell;
use std::rc::Rc;

use ferraid_common::array::DiskHealth;
use ferraid_common::blockdev::{AlignedBuf, BlockDev};
use ferraid_common::dev_adapters::WindowedDev;
use ferraid_common::disk_ref::DiskRef;
use rand::Rng;
use rand::seq::{IndexedRandom, SliceRandom};
use rand_chacha::ChaCha8Rng;

use crate::testkit::{self, RigParams, SimRig};
use crate::{FaultAction, OpKind, RunOutcome, SimDev, SimExecutor, substream};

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
    pub faults: u32,
    // --- fault/oracle liveness counters (G7) ---
    /// Times a transient-EIO fault actually fired on the victim disk.
    pub transient_eio_fires: u64,
    /// Times a fatal-EIO fault actually fired.
    pub fatal_eio_fires: u64,
    /// Times a `DropWrite` (lying cache) fault actually fired.
    pub drop_write_fires: u64,
    /// Times a `DelaySteps` fault actually fired.
    pub delay_fires: u64,
    /// Crash workloads that demoted the committed-set oracle (DropWrite phases).
    pub demote_committed: u32,
    /// Crash workloads whose committed set was non-empty (the exact-read-back
    /// half of the oracle actually judged something).
    pub committed_nonempty: u32,
    /// Crash workloads where the power cut landed while writer ops were still
    /// in flight (a genuine mid-flight crash, not a post-quiesce one).
    pub cut_in_flight: u32,
    /// Workload phases that ran a full scrub concurrently with the writer
    /// lanes (the seeded ~25% sub-branch) to completion.
    pub workload_scrubs: u32,
    /// Degraded-window crash phases run (member failed, IO continuing on the
    /// survivors, then a power cut; re-failed before recovery on reopen).
    pub degraded_crashes: u32,
    /// Degraded reads of a failed DATA member issued — and shadow-verified —
    /// concurrently with the surviving writers inside degraded_crash phases
    /// (reconstruct-under-the-stripe-lock racing live RMW).
    pub degraded_reads_raced: u64,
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
    // P up to 3: the RS codec is proptested to 3 but P=3 never reached
    // `ArrayCore` before this — now it composes through every phase.
    let n_parity = rng.random_range(1..=3u32);
    // Region size = granule * {4,8,16} (all powers of two, so `region` stays a
    // power-of-two multiple of `granule`, as `ArrayLayout` requires). Varying
    // it slides the intent region boundaries so wide lanes (see `plan_lanes`)
    // sometimes straddle a region edge.
    let region_mult = *[4u64, 8, 16].choose(&mut rng).unwrap();
    // Occasionally make ONE data disk much deeper than its peers: its granule
    // count drives `pcover`, so the array gains several intent regions (>= 4-8
    // when paired with a smaller region multiplier) and the shallow peers are
    // deeply zero-extended for parity — exercising the region state machine and
    // the zero-extension read path far past their own lengths.
    let deep = rng.random_bool(0.25);
    let deep_idx = if deep {
        rng.random_range(0..n_data)
    } else {
        usize::MAX
    };
    let data_lens = (0..n_data)
        .map(|i| {
            let gc = if i == deep_idx {
                rng.random_range(16..=40u64)
            } else {
                rng.random_range(3..=6u64)
            };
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
        region: granule * region_mult,
    }
}

const FUZZ_UUID: [u8; 16] = [0xFA; 16];

/// Rig knobs for the fuzz geometry: parity members are the usable prefix of
/// each disk (data members are zero-based full windows), and each parity
/// disk's tail metadata window carries its own intent log.
fn rig_params(geo: &Geometry) -> RigParams {
    RigParams::new(geo.granule, geo.region, FUZZ_UUID)
}

struct Harness {
    seed: u64,
    geo: Geometry,
    exe: SimExecutor,
    rig: SimRig,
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
        testkit::try_drive(&mut self.exe, fut).map_err(|out| Failure {
            seed: self.seed,
            context: format!("{what}: executor stalled/budget ({out:?})"),
        })
    }

    /// Full read-back of every vdev through the core vs the shadow.
    fn verify_shadow(&mut self, what: &str) -> Result<(), Failure> {
        let core = self.rig.core.clone();
        let lens = self.geo.data_lens.clone();
        let shadow = self.shadow.clone();
        let granule = self.geo.granule;
        self.drive(
            async move { testkit::verify_all(&core, &lens, &shadow, granule).await },
            what,
        )?
        .map_err(|context| Failure {
            seed: self.seed,
            context: format!("{what}: {context}"),
        })
    }

    /// Parity codeword audit on durable snapshots. Call only when settled.
    /// Audits parity bytes [0, pcover) only: the parity-data window is based
    /// at 0, and everything above `usable()` is the tail metadata window
    /// (the intent log), which is not parity.
    fn audit_durable(&mut self, what: &str) -> Result<(), Failure> {
        testkit::check_parity(
            &self.rig.data,
            &self.rig.parity,
            &self.geo.data_lens,
            self.geo.n_parity,
            self.geo.granule,
            None,
        )
        .map_err(|e| Failure {
            seed: self.seed,
            context: format!("{what}: write hole — {e}"),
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
    // Baseline sub-granule lane (the historical size), and a "wide" lane that
    // deliberately spans 1.5-2.5 granules so a seeded fraction (~1/3) of writes
    // cross a granule boundary — exercising multi-granule stripe locking,
    // multi-granule RMW and one-call multi-region `mark_regions_dirty` (and,
    // with a larger region multiplier, occasionally a region boundary too).
    let small = 4096u64.min(geo.granule / 2);
    // Walk each disk left-to-right, choosing a size per slot and advancing the
    // cursor by exactly that size, so lanes stay DISJOINT (the oracle's
    // per-lane read-back / adopt logic requires non-overlap). Sizes are
    // 512-aligned, so every offset stays 512-aligned (`io_align`).
    let mut slots: Vec<(usize, u64, u64)> = Vec::new();
    for (v, &vlen) in geo.data_lens.iter().enumerate() {
        let mut off = 0;
        while off + small <= vlen {
            let mut size = if rng.random_bool(1.0 / 3.0) {
                // 1.5-2.5 granules, 512-aligned; always >= 2 granules of span.
                let lo = geo.granule * 3 / 2;
                let hi = geo.granule * 5 / 2;
                (rng.random_range(lo..=hi) / 512) * 512
            } else {
                small
            };
            // A wide lane that overruns the disk tail falls back to `small`
            // (which always fits — the loop guard guarantees it).
            if off + size > vlen {
                size = small;
            }
            slots.push((v, off, size));
            off += size;
        }
    }
    slots.shuffle(&mut rng);
    slots
        .into_iter()
        .take(count as usize)
        .enumerate()
        .map(|(k, (vdev, off, size))| {
            let mut prng = substream(seed, &format!("pay-{epoch}-{k}"));
            let payload: Vec<u8> = (0..size as usize).map(|_| prng.random()).collect();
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

pub fn fuzz_one(seed: u64, cfg: &FuzzConfig) -> Result<FuzzSummary, Failure> {
    let geo = pick_geometry(seed);
    let mut exe = SimExecutor::from_seed(seed);

    let rig = {
        let (dl, params) = (geo.data_lens.clone(), rig_params(&geo));
        let np = geo.n_parity;
        let slot: Rc<RefCell<Option<Result<SimRig, String>>>> = Rc::new(RefCell::new(None));
        let s2 = slot.clone();
        exe.spawn(async move {
            *s2.borrow_mut() = Some(SimRig::build(seed, &dl, np, params).await);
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
        match phase_rng.random_range(0..6u32) {
            0 => workload_phase(&mut h, cfg)?,
            1 => crash_phase(&mut h, cfg, &mut phase_rng)?,
            2 => corrupt_phase(&mut h, &mut phase_rng)?,
            3 => fail_rebuild_phase(&mut h, &mut phase_rng)?,
            4 => fault_phase(&mut h, cfg, &mut phase_rng)?,
            _ => degraded_crash_phase(&mut h, cfg)?,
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

/// Plain writes + flushes, then settle (commits everything). A seeded ~25%
/// of these phases additionally run a full scrub CONCURRENTLY with the
/// writer lanes (the scrub-vs-live-RMW stripe-lock interaction).
///
/// Why the existing oracles stay valid with the scrub in the mix: every
/// phase exits through a settle (or scrub-done flush) + `audit_durable`, so
/// a workload phase always *starts* with the live view a consistent codeword
/// everywhere, and each `ArrayCore::write` preserves live consistency under
/// its stripe lock. `scrub_step` inspects each granule under that same lock,
/// so it can only ever observe a consistent live codeword — it repairs
/// nothing and writes nothing, leaving the shadow, the durable data images,
/// and `audit_durable`'s expectations untouched. A `repaired_parity > 0`
/// here would mean a live write hole visible under the stripe lock — a real
/// core bug — so it is asserted `== 0` rather than tolerated. The scrub is
/// also driven to DONE within the phase: `ArrayCore` keeps the scrub cursor
/// between steps, and a leftover mid-array cursor would make `corrupt_phase`
/// resume past its corrupted granule and fail falsely (done resets the
/// cursor and flushes parity). The array is always all-healthy at workload
/// entry (fail/rebuild completes its rebuild; crash/fault phases reopen a
/// fresh core), so scrub's healthy-array gate cannot trip.
///
/// Determinism note: the sub-branch draw comes from a dedicated substream
/// (`wl-scrub-{epoch}`), NOT `phase_rng`, so every existing consumer's draw
/// sequence is unperturbed (substream non-perturbation, seed.rs); only runs
/// where the branch fires explore a different executor schedule.
fn workload_phase(h: &mut Harness, cfg: &FuzzConfig) -> Result<(), Failure> {
    h.summary.workloads += 1;
    h.epoch += 1;
    let lanes = plan_lanes(h.seed, h.epoch, &h.geo, cfg.lanes_per_epoch);
    let concurrent_scrub = {
        let mut rng = substream(h.seed, &format!("wl-scrub-{}", h.epoch));
        rng.random_bool(0.25)
    };
    let core = h.rig.core.clone();
    let payloads: Vec<(usize, u64, Vec<u8>)> = lanes
        .iter()
        .map(|l| (l.vdev, l.off, l.payload.clone()))
        .collect();

    if concurrent_scrub {
        // Writers and a scrub-to-completion task run concurrently; the
        // settle happens only after BOTH finish (settle requires quiescence).
        let wres: Rc<RefCell<Option<Result<(), String>>>> = Rc::new(RefCell::new(None));
        {
            let core = core.clone();
            let wres = wres.clone();
            h.exe.spawn(async move {
                let mut out = Ok(());
                for (vdev, off, pay) in &payloads {
                    let mut buf = AlignedBuf::new(pay.len());
                    buf.as_mut_slice().copy_from_slice(pay);
                    if let Err(e) = core.write(*vdev, *off, &buf).await {
                        out = Err(format!("write: {e}"));
                        break;
                    }
                }
                *wres.borrow_mut() = Some(out);
            });
        }
        let sres: Rc<RefCell<Option<Result<u64, String>>>> = Rc::new(RefCell::new(None));
        {
            let core = core.clone();
            let sres = sres.clone();
            h.exe.spawn(async move {
                let out = loop {
                    match core.scrub_step(4).await {
                        Ok(r) if r.progress.done => break Ok(r.repaired_parity),
                        Ok(_) => {}
                        Err(e) => break Err(format!("concurrent scrub: {e}")),
                    }
                };
                *sres.borrow_mut() = Some(out);
            });
        }
        let (w2, s2) = (wres.clone(), sres.clone());
        let out = h.exe.run_until(
            move || w2.borrow().is_some() && s2.borrow().is_some(),
            10_000_000,
        );
        if !matches!(out, RunOutcome::PredicateMet) {
            return Err(Failure {
                seed: h.seed,
                context: format!("workload+scrub phase: executor stalled/budget ({out:?})"),
            });
        }
        let werr = wres.borrow_mut().take().unwrap();
        let repaired = sres.borrow_mut().take().unwrap();
        werr.map_err(|context| Failure {
            seed: h.seed,
            context,
        })?;
        let repaired = repaired.map_err(|context| Failure {
            seed: h.seed,
            context,
        })?;
        ensure!(
            h,
            repaired == 0,
            "concurrent scrub repaired {repaired} granules in a consistent \
             array (live write hole under the stripe lock)"
        );
        h.summary.workload_scrubs += 1;
        let core = h.rig.core.clone();
        h.drive(
            async move { core.settle().await.map_err(|e| format!("settle: {e}")) },
            "workload+scrub settle",
        )?
        .map_err(|context| Failure {
            seed: h.seed,
            context,
        })?;
    } else {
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
    }
    for l in &lanes {
        h.shadow[l.vdev][l.off as usize..l.off as usize + l.payload.len()]
            .copy_from_slice(&l.payload);
    }
    h.audit_durable("workload settle audit")
}

/// A fault armed on one member's underlying `SimDev` for the duration of a
/// faulted crash workload.
struct FaultSpec {
    /// Which underlying SimDev to arm: a data disk or a parity disk.
    disk: DiskRef,
    /// Op class the fault targets.
    op: OpKind,
    action: FaultAction,
    /// When set, the committed-set (exact read-back) half of the crash oracle
    /// is dropped — only per-sector `{baseline, payload}` legality is asserted.
    /// Required for `DropWrite`: a lying write cache legally reverts an
    /// acked-and-"flushed" sector to its baseline, so the flush watermark no
    /// longer implies durability and the committed oracle would false-positive.
    demote_committed: bool,
}

impl FaultSpec {
    fn simdev<'a>(&self, rig: &'a SimRig) -> &'a SimDev {
        match self.disk {
            DiskRef::Data(i) => &rig.data[i as usize],
            DiskRef::Parity(j) => &rig.parity[j as usize],
        }
    }
}

/// Concurrent writes cut short by a power cut at a random step, then
/// recovery + the block-contract oracle.
fn crash_phase(h: &mut Harness, cfg: &FuzzConfig, rng: &mut ChaCha8Rng) -> Result<(), Failure> {
    h.summary.crashes += 1;
    crash_workload(h, cfg, rng, None)
}

/// The shared crash body: optionally arm a device fault, run two concurrent
/// writer tasks (flush every third write), power-cut every device at a random
/// step, reopen, recover, and judge with the block-contract oracle. Both
/// `crash_phase` (no fault) and `fault_phase` (a fault) route through here so
/// there is a single crash oracle.
///
/// Why a fault is always *resolved by a crash + recovery* rather than a clean
/// settle: after a mid-stripe write error the covered region is still durably
/// marked dirty (the mark precedes every data/parity write), so recovery
/// recomputes it — exactly the machinery a normal power cut relies on. A clean
/// settle, by contrast, would flush the partial write durable and clear the
/// intent bit assuming RMW kept parity consistent, which a failed parity write
/// violates; steering every fault through recovery keeps the phase inside the
/// well-defined `{dirty region ⇒ recomputed}` regime.
///
/// Oracle soundness per fault, given the fault is cleared before recovery so
/// the recovery/read paths are clean:
/// - **Transient `ErrIo`** (disk not failed): an errored op is never `Acked`,
///   so it is excluded from the committed set and only the per-sector
///   `{baseline, payload}` rule applies to it. The one partial that survives a
///   single op is "data acked, parity not" — a parity-data write that fails
///   after the data write on an already-dirty region (the intent mark was
///   skipped because the region was marked by an earlier write this epoch).
///   That region is dirty, so recovery recomputes parity from the data,
///   closing the codeword; the data sector reads back payload-or-baseline.
/// - **Fatal `ErrIo`** (member self-fails via `ManagedDisk`): guarded so at
///   least one writable parity always survives (a parity victim is only chosen
///   when `n_parity >= 2`), so every written region is still marked dirty and
///   recovery — which recomputes *all* parity disks for each dirty region —
///   self-heals the failed member's stale parity on reopen. Reopen rebuilds a
///   fresh `ArrayCore`, so the in-memory Failed state is reset and the array
///   composes into later phases healthy, exactly like `crash_phase`.
/// - **`DropWrite`**: `demote_committed` drops the exact-read-back assertion;
///   the write-hole audit stays full strength. A dropped data sector reverts
///   to baseline on the cut, its region is dirty, recovery recomputes parity
///   from the baseline data — consistent codeword, per-sector-legal read-back.
/// - **`DelaySteps`**: never errors; pure schedule/reorder pressure, so the
///   full committed oracle stays valid.
fn crash_workload(
    h: &mut Harness,
    cfg: &FuzzConfig,
    rng: &mut ChaCha8Rng,
    fault: Option<FaultSpec>,
) -> Result<(), Failure> {
    h.epoch += 1;
    let lanes = Rc::new(plan_lanes(h.seed, h.epoch, &h.geo, cfg.lanes_per_epoch));
    let events: Rc<RefCell<Vec<Ev>>> = Rc::new(RefCell::new(Vec::new()));

    // Arm the fault before any writer runs (sticky: it persists across the
    // whole workload; cleared below before reopen). Snapshot the victim disk's
    // fault-fire tallies first so we can measure how many times THIS phase's
    // fault actually fired (the counters are monotonic across phases).
    let fires_before = fault.as_ref().map(|f| f.simdev(&h.rig).fault_fires());
    if let Some(f) = &fault {
        f.simdev(&h.rig).set_fault_all(f.op, f.action);
    }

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
    // `BudgetExceeded` means the executor still had runnable writer work when
    // the budget ran out — i.e. the cut lands mid-flight. `Stalled` means the
    // workload had already quiesced before the cut (every future self-wakes, so
    // a stall can only mean all writers finished).
    let cut_outcome = h.exe.run_until(|| false, cut);
    if matches!(cut_outcome, RunOutcome::BudgetExceeded) {
        h.summary.cut_in_flight += 1;
    }
    let events: Vec<Ev> = events.borrow().clone();

    // Fold in how many times this phase's fault actually fired.
    if let (Some(f), Some(before)) = (&fault, fires_before) {
        let after = f.simdev(&h.rig).fault_fires();
        match f.action {
            FaultAction::ErrIo { transient: true } => {
                h.summary.transient_eio_fires += after.transient_eio - before.transient_eio;
            }
            FaultAction::ErrIo { transient: false } => {
                h.summary.fatal_eio_fires += after.fatal_eio - before.fatal_eio;
            }
            FaultAction::DropWrite => {
                h.summary.drop_write_fires += after.drop_write - before.drop_write;
            }
            FaultAction::DelaySteps(_) => {
                h.summary.delay_fires += after.delay - before.delay;
            }
            FaultAction::SilentCorruptRead => {}
        }
    }

    // Clear the fault before reopen: the fault plan lives in the SimDev State
    // (it survives the power cut), so a sticky fault left armed would poison
    // recovery IO and the post-recovery oracle reads. Clearing every op class
    // covers whichever one was armed.
    let demote_committed = fault.as_ref().is_some_and(|f| f.demote_committed);
    if let Some(f) = &fault {
        let dev = f.simdev(&h.rig);
        for op in [OpKind::Read, OpKind::Write, OpKind::Flush] {
            dev.clear_fault_all(op);
        }
    }

    // The intent log lives ON each parity disk, so this tears parity data
    // and its own log together — the real production failure mode.
    testkit::power_cut_all(&h.rig);
    h.exe.clear_tasks();

    // Reassemble + recover.
    let (data, parity) = (h.rig.data.clone(), h.rig.parity.clone());
    let (dl, np, params) = (h.geo.data_lens.clone(), h.geo.n_parity, rig_params(&h.geo));
    let seed = h.seed;
    let rig = h
        .drive(
            async move { SimRig::reopen(data, parity, &dl, np, params).await },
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

    // Oracle: committed lanes exact (unless demoted); all lanes legal
    // per-sector; adopt.
    if demote_committed {
        h.summary.demote_committed += 1;
    }
    let committed_set = if demote_committed {
        Vec::new()
    } else {
        committed(&events, &lanes)
    };
    if !committed_set.is_empty() {
        h.summary.committed_nonempty += 1;
    }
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

/// Fault-injection phase: deterministically pick a member and a fault from a
/// weighted set, arm it on that member's underlying `SimDev`, then run the
/// shared crash workload so the existing block-contract oracle judges the
/// result. All choices draw ONLY from the seeded `phases` substream (the same
/// stream `crash_phase`/`fail_rebuild_phase` draw their cut/victim from) — no
/// wall clock, no OS entropy.
///
/// Weighted fault set:
/// | fault | weight | why |
/// |---|---|---|
/// | transient `ErrIo` (read or write) | 3 | request-level EIO that never fails the disk; errored ops are excluded from the committed set |
/// | fatal `ErrIo` (read or write) | 2 | drives `ManagedDisk` self-failing + degraded operation + recovery self-heal |
/// | `DropWrite` (data disk, write) | 2 | the lying write cache: write→flush→crash→recover, resolved by per-sector legality |
/// | `DelaySteps` (read/write/flush) | 3 | pure latency / reordering schedule pressure |
///
/// The full per-fault oracle reasoning lives on [`crash_workload`]. Two victim
/// guards live here:
/// - **fatal `ErrIo`** never targets the *sole* parity: failing it would leave
///   later writes unmarked (zero writable parity), which the reopen path cannot
///   recover. A parity victim is chosen only when `n_parity >= 2`; otherwise it
///   is redirected to a data disk.
/// - **`DropWrite`** only targets a data disk: a parity disk also hosts that
///   disk's intent log, and a lying cache there would drop the *dirty-bit*
///   write itself — defeating recovery's work list. That is a lie on the
///   journal's own medium, which no journaling scheme can defend, so blaming
///   the core would be a false positive.
fn fault_phase(h: &mut Harness, cfg: &FuzzConfig, rng: &mut ChaCha8Rng) -> Result<(), Failure> {
    h.summary.faults += 1;
    let n_data = h.geo.data_lens.len();
    let n_par = h.rig.parity.len();

    // Weighted fault-kind pick (total weight 10).
    let kind = rng.random_range(0..10u32);
    // Victim member index over [data.. , ..parity].
    let mut vi = rng.random_range(0..n_data + n_par);
    let rw = |rng: &mut ChaCha8Rng| {
        if rng.random_bool(0.5) {
            OpKind::Read
        } else {
            OpKind::Write
        }
    };

    let (op, action, demote_committed) = match kind {
        0..=2 => (rw(rng), FaultAction::ErrIo { transient: true }, false),
        3..=4 => {
            // Fatal: guard against failing the only parity.
            if vi >= n_data && n_par < 2 {
                vi = rng.random_range(0..n_data);
            }
            (rw(rng), FaultAction::ErrIo { transient: false }, false)
        }
        5..=6 => {
            // Lying write cache: data disk only (see the doc comment).
            vi = rng.random_range(0..n_data);
            (OpKind::Write, FaultAction::DropWrite, true)
        }
        _ => {
            let op = match rng.random_range(0..3u32) {
                0 => OpKind::Read,
                1 => OpKind::Write,
                _ => OpKind::Flush,
            };
            (
                op,
                FaultAction::DelaySteps(rng.random_range(1..=4u32)),
                false,
            )
        }
    };

    let disk = if vi < n_data {
        DiskRef::Data(vi as u32)
    } else {
        DiskRef::Parity((vi - n_data) as u32)
    };
    let spec = FaultSpec {
        disk,
        op,
        action,
        demote_committed,
    };
    crash_workload(h, cfg, rng, Some(spec))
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
                    if r.progress.done {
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
            testkit::parity_dev_len(h.pcover(), h.geo.region),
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
                    async move { testkit::create_intent(&sp, region, pcover, FUZZ_UUID, true).await },
                    "spare intent",
                )?
                .map_err(|context| Failure {
                    seed: h.seed,
                    context,
                })?;
            let member = testkit::parity_member(&spare, region).map_err(|context| Failure {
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
                if p.progress.done {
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

/// DEGRADED-window crash exploration: fail one member, keep the guest IO
/// running degraded, then cut power mid-window — the state every other
/// phase only ever verified quiescently.
///
/// Flow: settle (drains every volatile cache — the untouched-victim oracle
/// below depends on it), administratively fail one seeded member via
/// `fail_disk`. The underlying SimDev deliberately stays ALIVE: a buggy
/// write to a Failed member must LAND so the byte-exact oracle can see it
/// (a dead device would mask the bug with an error), reopen must be able to
/// read a parity victim's intent log (production attaches held-failed
/// parity members at boot), and `recover()` must be able to read a data
/// victim's frozen bytes (see below).
///
/// The crash workload then runs on the SURVIVING vdevs only — a DATA
/// victim's vdev rejects guest writes at the health gate (EIO), so its
/// lanes are excluded from the plan and the committed-set oracle. For a
/// DATA victim a concurrent reader additionally issues degraded reads of
/// the failed vdev at the same granule positions the surviving writers hit:
/// reconstruct-under-the-stripe-lock racing live RMW on shared parity
/// stripes. That race is decidable, not merely legal: the victim's content
/// is frozen (its writes are rejected) and both reconstruction and RMW run
/// under the stripe lock, so a reconstructing read can only observe a
/// consistent live codeword — every degraded read must equal the victim's
/// shadow EXACTLY, regardless of concurrent writes to other vdevs.
///
/// Power cut at a seeded step, reopen, then RE-FAIL the same member BEFORE
/// `recover()`: reopen builds a fresh core (RAM health resets to Healthy),
/// but in production the config's `state: failed` persists across restart
/// and boot re-applies it before recovery. For a PARITY victim this mirrors
/// production exactly (`coordinator/boot.rs`: failed states applied, then
/// recovery completes on the survivors, never trusting or writing the
/// failed member). For a DATA victim the restart leg is AHEAD of what
/// production allows today — boot refuses to start with a failed data
/// member ("replace the failed data disk first"), precisely because
/// `recover()` must read every data disk. At the core level that contract
/// is satisfied here: the victim is failed-but-readable, recovery reads its
/// frozen bytes directly (the data-codeword path is health-agnostic by
/// design) and recomputes consistent parity from ground truth. The sim pins
/// that core-level behavior now, so a future degraded-start daemon inherits
/// it already verified.
///
/// Oracles after recovery:
/// - committed-set exactness + per-sector `{baseline, payload}` legality
///   for the surviving writers (the standard crash oracle — flushes touch
///   only writable members, so the block contract is unchanged);
/// - shadow-exact reads while STILL degraded (`verify_shadow`: a data
///   victim's vdev is served by reconstruction, post-recovery);
/// - survivor-restricted parity audit (`check_parity` with the live filter
///   — a failed parity member's bytes prove nothing);
/// - the victim byte-identical to its at-failure durable snapshot with an
///   empty volatile cache, checked BOTH just before the cut and at the end:
///   nothing — guest writes, intent marks, recovery, settle — may ever
///   write a Failed member. The settle-then-fail ordering makes the pre-cut
///   check complete: any volatile sector on the victim is already a
///   violation, so torn-on-cut writes cannot hide.
///
/// The phase always exits through replace + rebuild-to-completion + a full
/// parity audit: every other phase assumes all-healthy entry (scrub gates
/// on it; `workload_phase` documents it), so leaving the member Failed
/// would break phase composition.
///
/// Determinism: all intra-phase draws come from fresh substreams
/// (`degraded-crash-{n}`, `dg-spare-{n}`), never `phase_rng` — the phase
/// SELECTION stream is perturbed only by the widened `0..6` draw range
/// (the accepted seed re-baseline; see the module NOTE).
fn degraded_crash_phase(h: &mut Harness, cfg: &FuzzConfig) -> Result<(), Failure> {
    h.summary.degraded_crashes += 1;
    let phase_no = h.summary.degraded_crashes;
    let mut drng = substream(h.seed, &format!("degraded-crash-{phase_no}"));

    // Phase-composition invariant: every phase leaves the array all-healthy,
    // so a failure here is a harness bug, not a core bug — but it must be
    // loud (failing an extra member could exceed the parity tolerance and
    // produce unattributable downstream failures).
    ensure!(
        h,
        h.rig
            .core
            .health()
            .iter()
            .all(|(_, hl)| *hl == DiskHealth::Healthy),
        "degraded_crash entered with a non-healthy array (phase composition broken)"
    );

    // Clean starting point: consistent durable codeword, all volatile caches
    // (including the future victim's) drained.
    let core = h.rig.core.clone();
    h.drive(
        async move { core.settle().await.map_err(|e| e.to_string()) },
        "pre-degraded settle",
    )?
    .map_err(|context| Failure {
        seed: h.seed,
        context,
    })?;

    // Seeded victim: either role. One failure never exceeds the parity
    // tolerance (P >= 1), and even the sole-parity case is well-defined:
    // writes then proceed with zero intent marking (nothing left to
    // protect), data-disk flushes still commit, and the all-dirty spare log
    // at replace time drives a full parity rebuild.
    let n_data = h.geo.data_lens.len();
    let n_par = h.rig.parity.len();
    let vi = drng.random_range(0..n_data + n_par);
    let target = if vi < n_data {
        DiskRef::Data(vi as u32)
    } else {
        DiskRef::Parity((vi - n_data) as u32)
    };
    let victim_dev = match target {
        DiskRef::Data(i) => h.rig.data[i as usize].clone(),
        DiskRef::Parity(j) => h.rig.parity[j as usize].clone(),
    };
    h.rig.core.fail_disk(target);
    ensure!(
        h,
        victim_dev.volatile_sector_count() == 0,
        "victim {target:?} volatile cache not drained by the pre-fail settle"
    );
    let at_failure = victim_dev.durable_snapshot();

    // Degraded workload: writers on the surviving vdevs only.
    h.epoch += 1;
    let mut lanes = plan_lanes(h.seed, h.epoch, &h.geo, cfg.lanes_per_epoch);
    if let DiskRef::Data(i) = target {
        lanes.retain(|l| l.vdev != i as usize);
    }
    let lanes = Rc::new(lanes);
    let events: Rc<RefCell<Vec<Ev>>> = Rc::new(RefCell::new(Vec::new()));

    // Two writer tasks split the lanes; flush every third write (the same
    // shape as `crash_workload`, sharing its `Ev`/`committed` oracle).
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

    // DATA victim: a reader task racing the writers with degraded reads of
    // the failed vdev, targeted at the granule positions the surviving
    // lanes hit (shared parity stripes => shared stripe locks). Each read
    // must equal the victim's frozen shadow exactly (see the doc comment).
    let degraded_reads = Rc::new(RefCell::new(0u64));
    let read_err: Rc<RefCell<Option<String>>> = Rc::new(RefCell::new(None));
    if let DiskRef::Data(i) = target {
        let vd = i as usize;
        let vlen = h.geo.data_lens[vd];
        let granule = h.geo.granule;
        let vgran = h.granules(vlen);
        let plan: Vec<(u64, usize)> = lanes
            .iter()
            .map(|l| {
                let off = ((l.off / granule) % vgran) * granule;
                // vlen and granule-aligned offsets are 512-aligned, so the
                // clamped tail length stays request-legal.
                (off, granule.min(vlen - off) as usize)
            })
            .collect();
        let core = h.rig.core.clone();
        let vshadow = h.shadow[vd].clone();
        let (dr, rerr) = (degraded_reads.clone(), read_err.clone());
        h.exe.spawn(async move {
            for (off, len) in plan {
                let mut buf = AlignedBuf::new(len);
                match core.read(vd, off, &mut buf).await {
                    Ok(()) => {
                        if buf.as_slice() != &vshadow[off as usize..off as usize + len] {
                            *rerr.borrow_mut() = Some(format!(
                                "degraded read of failed vdev {vd} off {off} diverged from \
                                 the frozen shadow under concurrent survivor writes"
                            ));
                            return;
                        }
                    }
                    Err(e) => {
                        *rerr.borrow_mut() =
                            Some(format!("degraded read of failed vdev {vd} off {off}: {e}"));
                        return;
                    }
                }
                *dr.borrow_mut() += 1;
            }
        });
    }

    // Power cut at a seeded step (same sampling as `crash_workload`, from
    // this phase's own substream).
    let max_cut = if cfg.adversarial { 4000 } else { 1500 };
    let cut = drng.random_range(1..max_cut);
    let cut_outcome = h.exe.run_until(|| false, cut);
    if matches!(cut_outcome, RunOutcome::BudgetExceeded) {
        h.summary.cut_in_flight += 1;
    }
    let events: Vec<Ev> = events.borrow().clone();
    h.summary.degraded_reads_raced += *degraded_reads.borrow();
    if let Some(context) = read_err.borrow_mut().take() {
        return Err(Failure {
            seed: h.seed,
            context,
        });
    }

    // Untouched-victim oracle, first check — BEFORE the cut, where the
    // volatile-empty assertion makes the durable comparison complete.
    ensure!(
        h,
        victim_dev.volatile_sector_count() == 0,
        "a write reached the failed member {target:?} during the degraded window \
         (volatile cache non-empty at the cut)"
    );
    ensure!(
        h,
        victim_dev.durable_snapshot() == at_failure,
        "the failed member {target:?}'s durable image changed during the degraded window"
    );

    testkit::power_cut_all(&h.rig);
    h.exe.clear_tasks();

    // Reassemble; RE-FAIL the victim BEFORE recover() (production: the
    // config's state:failed persists across restart and boot re-applies it
    // before recovery runs); recovery then completes on the survivors.
    let (data, parity) = (h.rig.data.clone(), h.rig.parity.clone());
    let (dl, np, params) = (h.geo.data_lens.clone(), h.geo.n_parity, rig_params(&h.geo));
    let seed = h.seed;
    let rig = h
        .drive(
            async move { SimRig::reopen(data, parity, &dl, np, params).await },
            "degraded-crash reopen",
        )?
        .map_err(|context| Failure { seed, context })?;
    h.rig = rig;
    h.rig.core.fail_disk(target);
    let core = h.rig.core.clone();
    h.drive(
        async move { core.recover().await.map_err(|e| e.to_string()) },
        "degraded-crash recover",
    )?
    .map_err(|context| Failure { seed, context })?;

    // Standard crash oracle on the surviving writers: committed lanes exact,
    // every lane per-sector legal; adopt the materialized outcome.
    let committed_set = committed(&events, &lanes);
    if !committed_set.is_empty() {
        h.summary.committed_nonempty += 1;
    }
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
            "degraded post-recovery reads",
        )?
        .map_err(|context| Failure { seed, context })?;
    for (k, l) in lanes.iter().enumerate() {
        let got = &read_back[k];
        let baseline = &shadow_baseline[l.vdev][l.off as usize..l.off as usize + l.payload.len()];
        if committed_set.contains(&k) {
            ensure!(
                h,
                got == &l.payload,
                "committed lane {k} lost (vdev {}, off {}) in the degraded window",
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
                    "lane {k} sector {s} holds a third value (degraded window)"
                );
            }
        }
        h.shadow[l.vdev][l.off as usize..l.off as usize + got.len()].copy_from_slice(got);
    }

    // Shadow-exact reads while STILL degraded: a data victim's vdev is
    // served by reconstruction here, over the parity recovery just rebuilt.
    h.verify_shadow("degraded post-recovery read-back")?;

    // Recovery must have closed every write hole ON THE SURVIVORS (settle
    // skips the failed member; a failed parity's stale bytes prove nothing).
    let core = h.rig.core.clone();
    h.drive(
        async move { core.settle().await.map_err(|e| e.to_string()) },
        "degraded post-crash settle",
    )?
    .map_err(|context| Failure { seed, context })?;
    let live: Vec<usize> = (0..n_par)
        .filter(|&j| target != DiskRef::Parity(j as u32))
        .collect();
    testkit::check_parity(
        &h.rig.data,
        &h.rig.parity,
        &h.geo.data_lens,
        h.geo.n_parity,
        h.geo.granule,
        Some(&live),
    )
    .map_err(|e| Failure {
        seed: h.seed,
        context: format!("degraded post-recovery audit (survivors): write hole — {e}"),
    })?;

    // Untouched-victim oracle, final check: reopen (which read the victim's
    // intent log — read-only), recovery, and settle are all done; the
    // victim's durable image must still be the at-failure snapshot, byte
    // for byte, with nothing pending in its cache.
    ensure!(
        h,
        victim_dev.durable_snapshot() == at_failure,
        "the failed member {target:?}'s durable image changed across reopen/recovery"
    );
    ensure!(
        h,
        victim_dev.volatile_sector_count() == 0,
        "a write reached the failed member {target:?} during reopen/recovery"
    );

    // Replace with a fresh spare + rebuild to completion so the phase
    // composes (every phase assumes all-healthy entry). Same machinery as
    // `fail_rebuild_phase`, spare seeded from this phase's own substream.
    let spare_len = match target {
        DiskRef::Data(i) => h.geo.data_lens[i as usize],
        DiskRef::Parity(_) => testkit::parity_dev_len(h.pcover(), h.geo.region),
    };
    let spare = SimDev::new(
        spare_len,
        substream(h.seed, &format!("dg-spare-{phase_no}")),
    );
    match target {
        DiskRef::Data(i) => {
            let member =
                WindowedDev::new(spare.clone(), 0, spare.len_bytes()).map_err(|e| Failure {
                    seed: h.seed,
                    context: format!("dg spare window: {e}"),
                })?;
            h.rig
                .core
                .replace_disk(target, member, None)
                .map_err(|e| Failure {
                    seed: h.seed,
                    context: format!("dg replace: {e}"),
                })?;
            h.rig.data[i as usize] = spare;
        }
        DiskRef::Parity(j) => {
            // Parity spare: fresh ALL-DIRTY log on its own tail window.
            let (region, pcover) = (h.geo.region, h.pcover());
            let sp = spare.clone();
            let log = h
                .drive(
                    async move { testkit::create_intent(&sp, region, pcover, FUZZ_UUID, true).await },
                    "dg spare intent",
                )?
                .map_err(|context| Failure {
                    seed: h.seed,
                    context,
                })?;
            let member =
                testkit::parity_member(&spare, h.geo.region).map_err(|context| Failure {
                    seed: h.seed,
                    context,
                })?;
            h.rig
                .core
                .replace_disk(target, member, Some(log))
                .map_err(|e| Failure {
                    seed: h.seed,
                    context: format!("dg replace: {e}"),
                })?;
            h.rig.parity[j as usize] = spare;
        }
    }
    let core = h.rig.core.clone();
    h.drive(
        async move {
            loop {
                let p = core.rebuild_step(8).await.map_err(|e| e.to_string())?;
                if p.progress.done {
                    return Ok::<_, String>(());
                }
            }
        },
        "degraded-crash rebuild",
    )?
    .map_err(|context| Failure { seed, context })?;
    let core = h.rig.core.clone();
    h.drive(
        async move { core.settle().await.map_err(|e| e.to_string()) },
        "degraded-crash post-rebuild settle",
    )?
    .map_err(|context| Failure { seed, context })?;
    h.audit_durable("degraded-crash post-rebuild audit")
}
