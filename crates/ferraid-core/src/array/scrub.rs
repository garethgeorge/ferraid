//! Scrub: sweep the parity extent checking codeword consistency and, on
//! mismatch, trusting the data disks and rewriting parity to match (never the
//! reverse — there is no attribution). Requires an all-healthy array. Resumable
//! via `scrub_step`; state in `ArrayCore::scrub`.

use serde::{Deserialize, Serialize};

use crate::blockdev::BlockDev;

use super::status::{BoundedSample, OpKind, OpUnit, Progress};
use super::sweep::ConsistencyReport;
use super::{ArrayCore, ArrayError};

/// How many repaired byte offsets a scrub report keeps verbatim; further
/// repairs only increment `repairs.dropped`.
pub const SCRUB_REPAIR_SAMPLE_CAP: usize = 16;

/// Progress + cumulative counters of a scrub, returned by every
/// [`ArrayCore::scrub_step`] and snapshottable in flight via
/// [`ArrayCore::scrub_report`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScrubReport {
    /// Byte cursor over the parity extent (`parity_cover`).
    pub progress: Progress,
    /// Codeword-consistent bytes checked.
    pub clean_bytes: u64,
    /// Number of inconsistent sweep chunks where parity was rewritten from data.
    pub repaired_parity: u64,
    /// Total bytes in inconsistent sweep chunks where parity was rewritten from data.
    #[serde(default)]
    pub repaired_bytes: u64,
    /// Byte offsets repaired, capped at [`SCRUB_REPAIR_SAMPLE_CAP`]
    /// (so an operator can see WHERE, without unbounded growth).
    pub repairs: BoundedSample<u64>,
    /// True when the scrub was cancelled before completion.
    #[serde(default)]
    pub aborted: bool,
}

impl ConsistencyReport for ScrubReport {
    const REPAIRS_PARITY: bool = true;
    const ALLOWS_DEGRADED: bool = false;
    const HEALTHY_ERR: &'static str = "scrub requires a healthy array";

    fn new_report(total_bytes: u64) -> Self {
        Self {
            progress: Progress {
                kind: OpKind::Scrub,
                unit: OpUnit::Bytes,
                cursor: 0,
                total: total_bytes,
                done: false,
            },
            clean_bytes: 0,
            repaired_parity: 0,
            repaired_bytes: 0,
            repairs: BoundedSample::default(),
            aborted: false,
        }
    }

    fn progress(&self) -> &Progress {
        &self.progress
    }

    fn progress_mut(&mut self) -> &mut Progress {
        &mut self.progress
    }

    fn note_clean(&mut self, bytes: u64) {
        self.clean_bytes = self.clean_bytes.saturating_add(bytes);
    }

    fn note_mismatch(&mut self, offset: u64, bytes: u64) {
        self.repaired_parity += 1;
        self.repaired_bytes = self.repaired_bytes.saturating_add(bytes);
        self.repairs.push(SCRUB_REPAIR_SAMPLE_CAP, offset);
    }
}

impl<D: BlockDev> ArrayCore<D> {
    /// Advance a scrub by up to `max_bytes` bytes (streaming in
    /// [`crate::layout::SWEEP_CHUNK_BYTES`] chunks, rounding positive budgets
    /// up to `io_align`).
    ///
    /// Starts implicitly at offset zero; resumable and executor-agnostic.
    /// Requires an all-healthy array (degraded arrays should rebuild first).
    ///
    /// UNRAID-style policy: per sweep chunk, check codeword consistency
    /// (parity recomputed from data == stored parity). On mismatch, the data
    /// disks are trusted and parity is rewritten to match them. With no
    /// content hashes there is no attribution: a silently-corrupt DATA disk
    /// is indistinguishable from stale parity, and scrub will adopt the
    /// corrupt data as truth. This is the accepted trade of the design.
    ///
    /// Failure policy: a fatal IO error on any member marks that disk
    /// Failed (self-marked by the disk manager) and aborts the
    /// scrub with the error; the healthy-array gate then refuses further
    /// steps until the disk is replaced and rebuilt. Scrub is a maintenance
    /// sweep — unlike recovery it has no reason to limp on degraded.
    pub async fn scrub_step(&self, max_bytes: u64) -> Result<ScrubReport, ArrayError> {
        self.consistency_sweep_step(&self.scrub, max_bytes).await
    }

    /// Live snapshot of the in-flight scrub, if one is running (equal to
    /// what the last `scrub_step` returned, with `done == false`).
    pub fn scrub_report(&self) -> Option<ScrubReport> {
        self.scrub.with_state(Clone::clone)
    }

    /// Cancel an in-flight scrub, clearing the core's scrub cursor and
    /// returning the partial report with `aborted = true`. Returns `None` if
    /// no scrub is currently in flight.
    pub fn cancel_scrub(&self) -> Option<ScrubReport> {
        let mut report = self.scrub.cancel()?;
        report.aborted = true;
        Some(report)
    }
}
