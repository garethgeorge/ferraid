//! Read-only parity verification: sweep every granule position checking
//! codeword consistency and reporting any mismatches WITHOUT ever modifying
//! data or parity disks. Requires an all-healthy array. Resumable via
//! `verify_step`; state in `ArrayCore::verify`.

use serde::{Deserialize, Serialize};

use crate::blockdev::{AlignedBuf, BlockDev};
use crate::parity::{DataShard, ParityShard};

use super::status::{BoundedSample, OpKind, OpUnit, Progress};
use super::{ArrayCore, ArrayError};

/// How many mismatched granule indices a verify report keeps verbatim; further
/// mismatches only increment `mismatches.dropped`.
pub const VERIFY_MISMATCH_SAMPLE_CAP: usize = 16;

/// Reusable `N + P` granule buffers retained inside [`VerifyState`] across
/// `verify_step` calls and released when verification finishes or is cancelled.
pub(super) struct VerifyBufs {
    shards: Vec<AlignedBuf>,
    stored_parity: Vec<AlignedBuf>,
}

impl VerifyBufs {
    fn new(n: usize, p: usize, gsize: usize) -> Self {
        Self {
            shards: (0..n).map(|_| AlignedBuf::new(gsize)).collect(),
            stored_parity: (0..p).map(|_| AlignedBuf::new(gsize)).collect(),
        }
    }
}

/// In-flight read-only verify bookkeeping (see [`ArrayCore::verify_step`]).
pub(super) struct VerifyState {
    report: VerifyReport,
    /// Temporarily taken out while a step executes so no `RefCell` borrow is
    /// held across `.await`, then restored on exit unless completed/cancelled.
    bufs: Option<VerifyBufs>,
}

#[cfg(test)]
impl VerifyState {
    pub(super) fn buf_ptrs(&self) -> Vec<*const u8> {
        let Some(b) = self.bufs.as_ref() else {
            return Vec::new();
        };
        b.shards
            .iter()
            .chain(b.stored_parity.iter())
            .map(AlignedBuf::as_ptr)
            .collect()
    }
}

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
        if self.all_disks().any(|m| !m.healthy()) {
            return Err(ArrayError::Geometry("verify requires a healthy array"));
        }

        let g = self.layout.granule_size();
        let gsize = g as usize;
        let total = self.parity_cover.div_ceil(g);
        let n = self.data.len();
        let p = self.parity.len();

        let (mut report, bufs) = {
            let mut slot = self.verify.borrow_mut();
            let st = slot.get_or_insert_with(|| VerifyState {
                report: VerifyReport {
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
                },
                bufs: None,
            });
            let need_bufs = max_granules > 0 && st.report.progress.cursor < total;
            let bufs = st
                .bufs
                .take()
                .or_else(|| need_bufs.then(|| VerifyBufs::new(n, p, gsize)));
            (st.report.clone(), bufs)
        };

        struct RestoreVerifyBufs<'a, D: BlockDev> {
            core: &'a ArrayCore<D>,
            bufs: Option<VerifyBufs>,
        }
        impl<D: BlockDev> Drop for RestoreVerifyBufs<'_, D> {
            fn drop(&mut self) {
                if let Some(bufs) = self.bufs.take()
                    && let Ok(mut slot) = self.core.verify.try_borrow_mut()
                    && let Some(st) = slot.as_mut()
                {
                    st.bufs = Some(bufs);
                }
            }
        }
        let mut buf_guard = RestoreVerifyBufs { core: self, bufs };

        if let Some(bufs) = buf_guard.bufs.as_mut() {
            for _ in 0..max_granules {
                if report.progress.cursor >= total {
                    break;
                }
                let granule = report.progress.cursor;
                let gstart = self.layout.granule_start(granule);
                let span = (self.parity_cover - gstart).min(g) as usize;
                for s in &mut bufs.shards {
                    s.set_len(span);
                }
                for sp in &mut bufs.stored_parity {
                    sp.set_len(span);
                }
                // Serialize against live RMW writes over the same parity bytes so
                // verify never observes a half-applied data/parity pair.
                let _guard = self.locks.lock(granule..granule + 1).await;

                self.read_data_codeword(gstart, &mut bufs.shards).await?;
                for (j, m) in self.parity.iter().enumerate() {
                    m.read_at(gstart, &mut bufs.stored_parity[j]).await?;
                }

                let codeword_ok = {
                    let data_shards: Vec<DataShard<'_>> = self
                        .data
                        .iter()
                        .zip(bufs.shards.iter())
                        .map(|(d, b)| DataShard::new(d.slot(), b.as_slice()))
                        .collect();
                    let parity_shards: Vec<ParityShard<'_>> = self
                        .parity
                        .iter()
                        .zip(bufs.stored_parity.iter())
                        .map(|(p, b)| ParityShard::new(p.kind(), b.as_slice()))
                        .collect();
                    let mut code = self.code.borrow_mut();
                    code.verify(&data_shards, &parity_shards)?
                };

                if codeword_ok {
                    report.clean_granules += 1;
                } else {
                    log::warn!("verify: inconsistent stripe at granule {granule} (read-only)");
                    report.mismatched_granules += 1;
                    report.mismatches.push(VERIFY_MISMATCH_SAMPLE_CAP, granule);
                }

                report.progress.cursor += 1;
                if let Some(st) = self.verify.borrow_mut().as_mut() {
                    st.report = report.clone();
                }
            }
        }

        report.progress.done = report.progress.cursor >= total;
        if report.progress.done {
            *self.verify.borrow_mut() = None;
        }
        Ok(report)
    }

    /// Live snapshot of the in-flight verify sweep, if one is running (equal
    /// to what the last `verify_step` returned, with `done == false`).
    pub fn verify_report(&self) -> Option<VerifyReport> {
        self.verify.borrow().as_ref().map(|st| st.report.clone())
    }

    /// Cancel an in-flight verify sweep, clearing the core's verify cursor and
    /// returning the partial report with `aborted = true`. Returns `None` if
    /// no verify sweep is currently in flight.
    pub fn cancel_verify(&self) -> Option<VerifyReport> {
        let mut st = self.verify.borrow_mut().take()?;
        st.report.aborted = true;
        Some(st.report)
    }
}
