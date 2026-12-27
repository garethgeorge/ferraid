//! Read-only parity verification: sweep the parity extent checking
//! codeword consistency and reporting any mismatches WITHOUT ever modifying
//! data or parity disks. Permitted whenever `healthy_parity >= missing_data + 1`
//! (all-healthy arrays, or degraded `P >= 2` arrays with at least one spare
//! parity syndrome after reconstructing missing data). Resumable via
//! `verify_step`; state in `ArrayCore::verify`.

use serde::{Deserialize, Serialize};

use crate::blockdev::BlockDev;

use super::status::{BoundedSample, OpKind, OpUnit, Progress};
use super::sweep::ConsistencyReport;
use super::{ArrayCore, ArrayError};

/// How many mismatched byte offsets a verify report keeps verbatim; further
/// mismatches only increment `mismatches.dropped`.
pub const VERIFY_MISMATCH_SAMPLE_CAP: usize = 16;

/// Progress + cumulative counters of a read-only parity verification sweep,
/// returned by every [`ArrayCore::verify_step`] and snapshottable in flight
/// via [`ArrayCore::verify_report`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VerifyReport {
    /// Byte cursor over the parity extent (`parity_cover`).
    pub progress: Progress,
    /// Codeword-consistent bytes checked.
    pub clean_bytes: u64,
    /// Bytes in codeword-inconsistent chunks observed (never rewritten).
    pub mismatched_bytes: u64,
    /// Byte offsets with mismatches, capped at [`VERIFY_MISMATCH_SAMPLE_CAP`].
    pub mismatches: BoundedSample<u64>,
    /// True when verification was cancelled before completion.
    #[serde(default)]
    pub aborted: bool,
}

impl ConsistencyReport for VerifyReport {
    const REPAIRS_PARITY: bool = false;
    const ALLOWS_DEGRADED: bool = true;
    const HEALTHY_ERR: &'static str =
        "verify requires at least missing_data + 1 healthy parity disks";

    fn new_report(total_bytes: u64) -> Self {
        Self {
            progress: Progress {
                kind: OpKind::Verify,
                unit: OpUnit::Bytes,
                cursor: 0,
                total: total_bytes,
                done: false,
            },
            clean_bytes: 0,
            mismatched_bytes: 0,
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

    fn note_clean(&mut self, bytes: u64) {
        self.clean_bytes = self.clean_bytes.saturating_add(bytes);
    }

    fn note_mismatch(&mut self, offset: u64, bytes: u64) {
        self.mismatched_bytes = self.mismatched_bytes.saturating_add(bytes);
        self.mismatches.push(VERIFY_MISMATCH_SAMPLE_CAP, offset);
    }
}

impl<D: BlockDev> ArrayCore<D> {
    /// Advance a read-only parity verification sweep by up to `max_bytes`
    /// bytes (streaming in [`crate::layout::SWEEP_CHUNK_BYTES`] chunks,
    /// rounding positive budgets up to `io_align`).
    ///
    /// Starts implicitly at offset zero; resumable and executor-agnostic.
    /// Permitted whenever `healthy_parity >= missing_data + 1` (reconstructing
    /// missing data from surviving data + `missing_data` healthy parities and
    /// checking the remaining healthy parity syndromes). NEVER writes to or
    /// flushes any data or parity disk — mismatches are counted and sampled in
    /// [`VerifyReport`] only.
    ///
    /// Uses the same stripe locking (`locks.lock`) and tail clamping
    /// (`parity_cover`) as [`Self::scrub_step`].
    pub async fn verify_step(&self, max_bytes: u64) -> Result<VerifyReport, ArrayError> {
        self.consistency_sweep_step(&self.verify, max_bytes).await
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
