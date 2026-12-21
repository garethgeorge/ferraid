use ferraid_core::array::ArrayCore;
use rand::Rng;
use rand::seq::SliceRandom;

use crate::testkit::{self, SimRig};
use crate::{SimDev, SimExecutor, substream};

use super::geometry::Geometry;
use super::types::{Failure, FuzzSummary};

pub(super) struct Harness {
    pub(super) seed: u64,
    pub(super) geo: Geometry,
    pub(super) exe: SimExecutor,
    pub(super) rig: SimRig,
    pub(super) shadow: Vec<Vec<u8>>,
    pub(super) epoch: u64,
    pub(super) summary: FuzzSummary,
}

macro_rules! ensure {
    ($h:expr, $cond:expr, $($arg:tt)*) => {
        if !$cond {
            return Err($h.fail(format!($($arg)*)));
        }
    };
}
pub(crate) use ensure;

impl Harness {
    pub(super) fn fail(&self, context: impl Into<String>) -> Failure {
        Failure::array(self.seed, None, context)
    }

    pub(super) fn granules(&self, len: u64) -> u64 {
        len.div_ceil(self.geo.granule)
    }

    pub(super) fn pcover(&self) -> u64 {
        let max = self.geo.data_lens.iter().copied().max().unwrap();
        self.granules(max) * self.geo.granule
    }

    pub(super) fn drive<T: 'static>(
        &mut self,
        fut: impl std::future::Future<Output = T> + 'static,
        what: &str,
    ) -> Result<T, Failure> {
        testkit::try_drive(&mut self.exe, fut).map_err(|out| {
            Failure::array(
                self.seed,
                None,
                format!("{what}: executor stalled/budget ({out:?})"),
            )
        })
    }

    /// Full read-back of every vdev through the core vs the shadow.
    pub(super) fn verify_shadow(&mut self, what: &str) -> Result<(), Failure> {
        let core = self.rig.core.clone();
        let lens = self.geo.data_lens.clone();
        let shadow = self.shadow.clone();
        let granule = self.geo.granule;
        self.drive(
            async move { testkit::verify_all(&core, &lens, &shadow, granule).await },
            what,
        )?
        .map_err(|context| Failure::array(self.seed, None, format!("{what}: {context}")))
    }

    /// Parity codeword audit on durable snapshots. Call only when settled.
    /// Audits parity bytes [0, pcover) only: the parity-data window is based
    /// at 0, and everything above `usable()` is the tail metadata window
    /// (the intent log), which is not parity.
    pub(super) fn audit_durable(&mut self, what: &str) -> Result<(), Failure> {
        testkit::check_parity(
            &self.rig.data,
            &self.rig.parity,
            &self.geo.data_lens,
            self.geo.n_parity,
            self.geo.granule,
            None,
        )
        .map_err(|e| Failure::array(self.seed, None, format!("{what}: write hole — {e}")))
    }
}

/// Per-epoch write plan: unique (vdev, lane) targets.
pub(super) struct Lane {
    pub(super) vdev: usize,
    pub(super) off: u64,
    pub(super) payload: Vec<u8>,
}

pub(super) fn plan_lanes(
    seed: u64,
    epoch: u64,
    geo: &Geometry,
    core: &ArrayCore<SimDev>,
    count: u32,
) -> Vec<Lane> {
    let mut rng = substream(seed, &format!("lanes-{epoch}"));
    // Baseline sub-granule lane (the historical size), and a "wide" lane that
    // deliberately spans 1.5-2.5 granules so a seeded fraction (~1/3) of writes
    // cross a granule boundary — exercising multi-granule stripe locking,
    // multi-granule RMW and one-call multi-region `mark_regions_dirty` (and,
    // with a larger region multiplier, occasionally a region boundary too).
    let small = 4096u64.min(geo.granule / 2);
    // Walk each disk left-to-right, choosing a size per slot and advancing the
    // cursor by exactly that size, so lanes stay DISJOINT (the oracle's
    // per-lane read-back / adopt logic requires non-overlap). Sizes and offsets
    // are aligned to each vdev's `core.vdev_io_align(v)`.
    let mut slots: Vec<(usize, u64, u64)> = Vec::new();
    for (v, &vlen) in geo.data_lens.iter().enumerate() {
        let align = core.vdev_io_align(v).unwrap_or(512) as u64;
        let small_v = small.max(align).min(geo.granule);
        let mut off = 0;
        while off + small_v <= vlen {
            let mut size = if rng.random_bool(1.0 / 3.0) {
                // 1.5-2.5 granules, aligned to `vdev_io_align(v)`; always >= 2 granules of span.
                let lo = geo.granule * 3 / 2;
                let hi = geo.granule * 5 / 2;
                ((rng.random_range(lo..=hi) / align) * align).max(small_v)
            } else {
                small_v
            };
            // A wide lane that overruns the disk tail falls back to `small_v`
            // (which always fits — the loop guard guarantees it).
            if off + size > vlen {
                size = small_v;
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
pub(super) enum Ev {
    Acked { lane: usize },
    FlushIssued { vdev: usize, fid: usize },
    FlushDone { fid: usize },
}

pub(super) fn committed(events: &[Ev], lanes: &[Lane]) -> Vec<usize> {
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
