//! Scrub: sweep every granule position checking codeword consistency and, on
//! mismatch, trusting the data disks and rewriting parity to match (never the
//! reverse — there is no attribution). Requires an all-healthy array. Resumable
//! via `scrub_step`; state in `ArrayCore::scrub`.

use serde::{Deserialize, Serialize};

use crate::blockdev::{AlignedBuf, BlockDev};

use super::status::{BoundedSample, OpKind, OpReport, OpUnit, Progress};
use super::{ArrayCore, ArrayError};

/// How many repaired granule indices a scrub report keeps verbatim; further
/// repairs only increment `repairs.dropped`.
pub const SCRUB_REPAIR_SAMPLE_CAP: usize = 16;

/// Progress + cumulative counters of a scrub, returned by every
/// [`ArrayCore::scrub_step`] and snapshottable in flight via
/// [`ArrayCore::scrub_report`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScrubReport {
    /// Granule cursor over the parity extent.
    pub progress: Progress,
    /// Codeword-consistent granule positions.
    pub clean: u64,
    /// Inconsistent positions where parity was rewritten from data.
    pub repaired_parity: u64,
    /// The granule indices repaired, capped at [`SCRUB_REPAIR_SAMPLE_CAP`]
    /// (so an operator can see WHERE, without unbounded growth).
    pub repairs: BoundedSample<u64>,
    /// True when the scrub was cancelled before completion.
    #[serde(default)]
    pub aborted: bool,
}

impl OpReport for ScrubReport {
    fn progress(&self) -> Progress {
        self.progress
    }
}

impl<D: BlockDev, M: BlockDev> ArrayCore<D, M> {
    /// Advance a scrub by up to `max_granules` granule positions.
    ///
    /// Starts implicitly at position zero; resumable and executor-agnostic.
    /// Requires an all-healthy array (degraded arrays should rebuild first).
    ///
    /// UNRAID-style policy: per granule position, check codeword consistency
    /// (parity recomputed from data == stored parity). On mismatch, the data
    /// disks are trusted and parity is rewritten to match them. With no
    /// content hashes there is no attribution: a silently-corrupt DATA disk
    /// is indistinguishable from stale parity, and scrub will adopt the
    /// corrupt data as truth. This is the accepted trade of the design.
    ///
    /// Failure policy: a fatal IO error on any member marks that disk
    /// Failed (ManagedDisk self-marks inside its IO methods) and aborts the
    /// scrub with the error; the healthy-array gate then refuses further
    /// steps until the disk is replaced and rebuilt. Scrub is a maintenance
    /// sweep — unlike recovery it has no reason to limp on degraded.
    pub async fn scrub_step(&self, max_granules: u64) -> Result<ScrubReport, ArrayError> {
        if self.all_disks().any(|m| !m.healthy()) {
            return Err(ArrayError::Geometry("scrub requires a healthy array"));
        }

        let g = self.layout.granule_size();
        let gsize = g as usize;
        let total = self.parity_cover.div_ceil(g);
        // The report IS the resumable state: mutated in place, stored back
        // after every granule so a status snapshot always sees the truth.
        let mut report = self.scrub.borrow().clone().unwrap_or(ScrubReport {
            progress: Progress {
                kind: OpKind::Scrub,
                unit: OpUnit::Granules,
                cursor: 0,
                total,
                done: false,
            },
            clean: 0,
            repaired_parity: 0,
            repairs: BoundedSample::default(),
            aborted: false,
        });

        let n = self.data.len();
        let p = self.parity.len();
        let mut shards: Vec<AlignedBuf> = (0..n).map(|_| AlignedBuf::new(gsize)).collect();
        let mut stored_parity: Vec<AlignedBuf> = (0..p).map(|_| AlignedBuf::new(gsize)).collect();
        let mut parity_out: Vec<AlignedBuf> = (0..p).map(|_| AlignedBuf::new(gsize)).collect();

        for _ in 0..max_granules {
            if report.progress.cursor >= total {
                break;
            }
            let granule = report.progress.cursor;
            let gstart = self.layout.granule_start(granule);
            let span = (self.parity_cover - gstart).min(g) as usize;
            for s in &mut shards {
                s.set_len(span);
            }
            for sp in &mut stored_parity {
                sp.set_len(span);
            }
            for po in &mut parity_out {
                po.set_len(span);
            }
            // The lock serializes against live RMW writes over the same
            // parity bytes; without it a read-check-rewrite could clobber a
            // concurrent write's parity delta.
            let _guard = self.locks.lock(granule..granule + 1).await;

            self.read_data_codeword(gstart, &mut shards).await?;
            for (j, m) in self.parity.iter().enumerate() {
                m.read_at(gstart, &mut stored_parity[j]).await?;
            }

            let codeword_ok = {
                let refs: Vec<&[u8]> = shards.iter().map(|b| b.as_slice()).collect();
                let prefs: Vec<&[u8]> = stored_parity.iter().map(|b| b.as_slice()).collect();
                let mut code = self.code.borrow_mut();
                code.verify(&refs, &prefs)?
            };

            if codeword_ok {
                report.clean += 1;
            } else {
                log::warn!(
                    "scrub: inconsistent stripe at granule {granule}; rewriting parity from data"
                );
                self.encode_parity(&shards, &mut parity_out)?;
                for (j, m) in self.parity.iter().enumerate() {
                    m.write_at(gstart, &parity_out[j]).await?;
                }
                report.repaired_parity += 1;
                report.repairs.push(SCRUB_REPAIR_SAMPLE_CAP, granule);
            }

            report.progress.cursor += 1;
            *self.scrub.borrow_mut() = Some(report.clone());
        }

        report.progress.done = report.progress.cursor >= total;
        if report.progress.done {
            // Make repairs durable.
            for m in self.parity.iter() {
                m.flush().await?;
            }
            *self.scrub.borrow_mut() = None;
        }
        Ok(report)
    }

    /// Live snapshot of the in-flight scrub, if one is running (equal to
    /// what the last `scrub_step` returned, with `done == false`).
    pub fn scrub_report(&self) -> Option<ScrubReport> {
        self.scrub.borrow().clone()
    }

    /// Cancel an in-flight scrub, clearing the core's scrub cursor and
    /// returning the partial report with `aborted = true`. Returns `None` if
    /// no scrub is currently in flight.
    pub fn cancel_scrub(&self) -> Option<ScrubReport> {
        let mut report = self.scrub.borrow_mut().take()?;
        report.aborted = true;
        Some(report)
    }
}
