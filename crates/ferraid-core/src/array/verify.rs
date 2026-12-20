//! Read-only parity verification: sweep every granule position checking
//! codeword consistency and reporting any mismatches WITHOUT ever modifying
//! data or parity disks. Requires an all-healthy array. Resumable via
//! `verify_step`; state in `ArrayCore::verify`.

use serde::{Deserialize, Serialize};

use crate::blockdev::BlockDev;

use super::status::{BoundedSample, OpKind, OpUnit, Progress};
use super::sweep::ConsistencyReport;
use super::{ArrayCore, ArrayError};

/// How many mismatched granule indices a verify report keeps verbatim; further
/// mismatches only increment `mismatches.dropped`.
pub const VERIFY_MISMATCH_SAMPLE_CAP: usize = 16;

/// Progress + cumulative counters of a read-only parity verification sweep,
/// returned by every [`ArrayCore::verify_step`] and snapshottable in flight
/// via [`ArrayCore::verify_report`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VerifyReport {
    /// Granule cursor over the parity extent.
    pub progress: Progress,
    /// Codeword-consistent granule positions.
    pub clean_granules: u64,
    /// Codeword-inconsistent granule positions observed (never rewritten).
    pub mismatched_granules: u64,
    /// The granule indices with mismatches, capped at
    /// [`VERIFY_MISMATCH_SAMPLE_CAP`].
    pub mismatches: BoundedSample<u64>,
    /// True when verification was cancelled before completion.
    #[serde(default)]
    pub aborted: bool,
}

impl ConsistencyReport for VerifyReport {
    const REPAIRS_PARITY: bool = false;
    const HEALTHY_ERR: &'static str = "verify requires a healthy array";

    fn new_report(total: u64) -> Self {
        Self {
            progress: Progress {
                kind: OpKind::Verify,
                unit: OpUnit::Granules,
                cursor: 0,
                total,
                done: false,
            },
            clean_granules: 0,
            mismatched_granules: 0,
            mismatches: BoundedSample::default(),
            aborted: false,
        }
    }

    fn progress(&self) -> &Progress {
        &self.progress
    }

    fn progress_mut(&mut self) -> &mut Progress {
        &mut self.progress
    }

    fn note_clean(&mut self) {
        self.clean_granules += 1;
    }

    fn note_mismatch(&mut self, granule: u64) {
        self.mismatched_granules += 1;
        self.mismatches.push(VERIFY_MISMATCH_SAMPLE_CAP, granule);
    }
}

impl<D: BlockDev> ArrayCore<D> {
    /// Advance a read-only parity verification sweep by up to `max_granules`
    /// granule positions.
    ///
    /// Starts implicitly at position zero; resumable and executor-agnostic.
    /// Requires an all-healthy array. NEVER writes to or flushes any data or
    /// parity disk — mismatches are counted and sampled in [`VerifyReport`]
    /// only.
    ///
    /// Uses the same stripe locking (`locks.lock`) and partial-final-granule
    /// clamping (`parity_cover`) as [`Self::scrub_step`].
    pub async fn verify_step(&self, max_granules: u64) -> Result<VerifyReport, ArrayError> {
        self.consistency_sweep_step(&self.verify, max_granules)
            .await
    }

    /// Live snapshot of the in-flight verify sweep, if one is running (equal
    /// to what the last `verify_step` returned, with `done == false`).
    pub fn verify_report(&self) -> Option<VerifyReport> {
        self.verify.with_state(Clone::clone)
    }

    /// Cancel an in-flight verify sweep, clearing the core's verify cursor and
    /// returning the partial report with `aborted = true`. Returns `None` if
    /// no verify sweep is currently in flight.
    pub fn cancel_verify(&self) -> Option<VerifyReport> {
        let mut report = self.verify.cancel()?;
        report.aborted = true;
        Some(report)
    }
}
