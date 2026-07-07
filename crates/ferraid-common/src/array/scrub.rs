//! Scrub: sweep every granule position checking codeword consistency and, on
//! mismatch, trusting the data disks and rewriting parity to match (never the
//! reverse — there is no attribution). Requires an all-healthy array. Resumable
//! via `scrub_step`; state in `ArrayCore::scrub`.

use crate::blockdev::{AlignedBuf, BlockDev};

use super::{ArrayCore, ArrayError};

/// Cumulative scrub counters (also the progress report).
#[derive(Debug, Clone, Copy, Default)]
pub struct ScrubReport {
    pub cursor_granule: u64,
    pub total_granules: u64,
    pub done: bool,
    /// Codeword-consistent granule positions.
    pub clean: u64,
    /// Inconsistent positions where parity was rewritten from data.
    pub repaired_parity: u64,
}

#[derive(Clone, Copy)]
pub(super) struct ScrubState {
    cursor: u64,
    report: ScrubReport,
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
        let total = self.parity_cover / g;
        let mut st = self.scrub.borrow().unwrap_or(ScrubState {
            cursor: 0,
            report: ScrubReport {
                total_granules: total,
                ..Default::default()
            },
        });

        let n = self.data.len();
        let p = self.parity.len();
        let mut shards: Vec<AlignedBuf> = (0..n).map(|_| AlignedBuf::new(gsize)).collect();
        let mut stored_parity: Vec<AlignedBuf> = (0..p).map(|_| AlignedBuf::new(gsize)).collect();
        let mut parity_out: Vec<AlignedBuf> = (0..p).map(|_| AlignedBuf::new(gsize)).collect();

        for _ in 0..max_granules {
            if st.cursor >= total {
                break;
            }
            let granule = st.cursor;
            let gstart = self.layout.granule_start(granule);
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
                st.report.clean += 1;
            } else {
                log::warn!(
                    "scrub: inconsistent stripe at granule {granule}; rewriting parity from data"
                );
                self.encode_parity(&shards, &mut parity_out)?;
                for (j, m) in self.parity.iter().enumerate() {
                    m.write_at(gstart, &parity_out[j]).await?;
                }
                st.report.repaired_parity += 1;
            }

            st.cursor += 1;
            *self.scrub.borrow_mut() = Some(st);
        }

        st.report.cursor_granule = st.cursor;
        st.report.done = st.cursor >= total;
        if st.report.done {
            // Make repairs durable.
            for m in self.parity.iter() {
                m.flush().await?;
            }
            *self.scrub.borrow_mut() = None;
        } else {
            *self.scrub.borrow_mut() = Some(st);
        }
        Ok(st.report)
    }
}
