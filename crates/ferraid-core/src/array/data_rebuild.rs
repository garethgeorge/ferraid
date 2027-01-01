//! Online single-disk data rebuild (`ArrayCore::data_rebuild`):
//! swap a fresh spare in for a `Failed`/`Absent` data member via
//! [`ArrayCore::replace_data_disk_at_cursor`], refill its extent from the
//! surviving data + healthy parity disks one bounded [`ArrayCore::data_rebuild_step`]
//! at a time, and promote `Rebuilding -> Healthy` after a durable flush.

use serde::{Deserialize, Serialize};

use crate::blockdev::{BlockDev, DevError};
use crate::disk_ref::DiskRef;
use crate::layout::{SWEEP_CHUNK_BYTES, align_up};

use super::status::{OpKind, OpUnit, Progress};
use super::sweep::{MemberCodewordBufs, SweepStepGuard, SweepToken};
use super::{ArrayCore, ArrayError, DiskHealth, ParityMask};

/// Progress + counters of an in-flight or completed data-disk rebuild,
/// returned by every [`ArrayCore::data_rebuild_step`] and snapshottable in
/// flight via [`ArrayCore::data_rebuild_report`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct DataRebuildReport {
    /// The data member being rebuilt.
    pub target: DiskRef,
    /// Byte cursor over the data member's extent.
    pub progress: Progress,
    /// Array-wide read errors observed since this rebuild started.
    pub read_errors: u64,
}

/// In-flight data-rebuild state (buffers and generation lifecycle are managed
/// by [`super::sweep::SweepSlot`]).
#[derive(Clone, Copy)]
pub(super) struct DataRebuildState {
    report: DataRebuildReport,
    data_idx: usize,
    /// `stats().read_errors` when the rebuild began, so the report carries
    /// the errors attributable to this rebuild's lifetime as a delta.
    read_errors_base: u64,
}

impl<D: BlockDev> ArrayCore<D> {
    /// Clear any stale `self.data_rebuild` whose target left `Rebuilding`.
    pub(super) fn clear_stale_dead_data_rebuild(&self) {
        self.data_rebuild
            .clear_if(|st| self.data[st.data_idx].health() != DiskHealth::Rebuilding);
    }

    /// Swap a fresh device in for a `Failed`/`Absent` data member and begin
    /// rebuilding from byte offset `0`. Delegates to
    /// [`Self::replace_data_disk_at_cursor`].
    #[cfg(any(test, feature = "test-utils"))]
    pub fn replace_data_disk(&self, data_idx: usize, new_dev: D) -> Result<(), ArrayError> {
        self.replace_data_disk_at_cursor(data_idx, new_dev, 0)
    }

    /// Swap a device in for a `Failed`/`Absent` data member and start or resume
    /// rebuilding at byte offset `start_bytes` (for resuming from a flushed
    /// `checkpoints.state` entry after crash/restart).
    ///
    /// Rejects `start_bytes > total` or an unaligned `start_bytes < total`
    /// (must be a multiple of `self.io_align`) without mutating any disk state.
    /// [`Self::data_rebuild_step`] reconstructs all bytes in `start_bytes..total`,
    /// flushes the spare, and promotes it to `Healthy` upon completion.
    pub fn replace_data_disk_at_cursor(
        &self,
        data_idx: usize,
        new_dev: D,
        start_bytes: u64,
    ) -> Result<(), ArrayError> {
        let target = self.data.get(data_idx).ok_or(ArrayError::NoSuchDevice)?;
        match target.health() {
            DiskHealth::Failed | DiskHealth::Absent => {}
            DiskHealth::Healthy
            | DiskHealth::Rebuilding
            | DiskHealth::Syncing
            | DiskHealth::Clearing
            | DiskHealth::ClearingFailed => {
                return Err(ArrayError::Geometry("replace target is not failed"));
            }
        }
        self.clear_stale_dead_data_rebuild();
        self.clear_stale_dead_parity_sync();
        if self.data_rebuild.is_active() || self.parity_sync.is_active() {
            return Err(ArrayError::Geometry(
                "another rebuild or parity sync is in progress",
            ));
        }

        let total = target.len();
        self.validate_replacement_dev(&new_dev, total)?;
        if !total.is_multiple_of(u64::from(new_dev.io_align())) {
            return Err(ArrayError::Geometry(
                "data member length is not aligned to replacement io_align",
            ));
        }
        self.validate_aligned_cursor(
            start_bytes,
            total,
            "rebuild start_bytes exceeds total bytes",
            "rebuild start_bytes is not aligned to array io_align",
        )?;

        let evicted_metrics = target.install_rebuilding(new_dev);
        self.archive_retired_metrics(evicted_metrics);
        let bufs = (start_bytes < total).then(|| {
            MemberCodewordBufs::new(self.data.len() + self.parity.len(), self.sweep_buf_len())
        });
        self.data_rebuild.install(
            DataRebuildState {
                report: DataRebuildReport {
                    target: DiskRef::Data(data_idx as u32),
                    progress: Progress {
                        kind: OpKind::Rebuild,
                        unit: OpUnit::Bytes,
                        cursor: start_bytes,
                        total,
                        done: false,
                    },
                    read_errors: 0,
                },
                data_idx,
                read_errors_base: self.stats().read_errors,
            },
            bufs,
        );
        Ok(())
    }

    /// Live snapshot of the in-flight data rebuild, if one is running.
    pub fn data_rebuild_report(&self) -> Option<DataRebuildReport> {
        self.data_rebuild
            .with_state(|st| self.refresh_data_rebuild_report(st.report, st.read_errors_base))
    }

    /// Cancel an in-flight data rebuild, clearing the core's rebuild state,
    /// returning the target data member from `Rebuilding` back to `Failed`
    /// (without inflating `disks_failed`), immediately releasing the spare
    /// device handle, and returning the partial [`DataRebuildReport`].
    pub fn cancel_data_rebuild(&self) -> Option<DataRebuildReport> {
        let st = self.data_rebuild.cancel()?;
        let report = self.refresh_data_rebuild_report(st.report, st.read_errors_base);
        self.data[st.data_idx].cancel_rebuilding();
        Some(report)
    }

    fn refresh_data_rebuild_report(
        &self,
        mut report: DataRebuildReport,
        read_errors_base: u64,
    ) -> DataRebuildReport {
        report.read_errors = self.stats().read_errors.saturating_sub(read_errors_base);
        report
    }

    fn cleanup_dead_data_rebuild(
        &self,
        step: &mut SweepStepGuard<'_, DataRebuildState, MemberCodewordBufs>,
    ) {
        if !step.is_current() {
            return;
        }
        let is_dead = step
            .read_state(|st| self.data[st.data_idx].health() != DiskHealth::Rebuilding)
            .unwrap_or(false);
        if is_dead {
            let _ = step.abort_if_current();
        }
    }

    /// Reconstruct `[off, off + rec_span)` and write `write_len` bytes onto
    /// `self.data[data_idx]` under the `io_align`-unit stripe lock, checking
    /// generation liveness (`tok`) and `DiskHealth::Rebuilding` around every
    /// `.await`.
    async fn data_rebuild_one_chunk(
        &self,
        tok: SweepToken<'_, DataRebuildState, MemberCodewordBufs>,
        data_idx: usize,
        off: u64,
        rec_span: usize,
        write_len: usize,
        bufs: &mut MemberCodewordBufs,
    ) -> Result<(), ArrayError> {
        let target = &self.data[data_idx];
        let _guard = self
            .locks
            .lock(self.lock_range(off, off + rec_span as u64))
            .await;
        tok.ensure_current()?;
        if target.health() != DiskHealth::Rebuilding {
            return Err(ArrayError::Dev(DevError::Dead));
        }
        let rec_res = self
            .reconstruct_span_into(
                off,
                rec_span,
                ParityMask::NONE,
                None,
                None,
                &mut bufs.members,
                &mut bufs.reconstructed,
            )
            .await;
        tok.ensure_current()?;
        rec_res?;
        if target.health() != DiskHealth::Rebuilding {
            return Err(ArrayError::Dev(DevError::Dead));
        }
        if !bufs.reconstructed[data_idx] {
            return Err(ArrayError::Geometry("rebuild target not missing"));
        }

        // Write the reconstructed chunk directly (no staging copy), clamped to
        // the device end for a ragged data disk's tail.
        let content = bufs.members[data_idx]
            .as_filled_mut()
            .expect("reconstructed rebuild target must be filled");
        content.truncate(write_len);
        let write_res = target.write_rebuilding(off, content).await;
        tok.ensure_current()?;
        write_res?;
        Ok(())
    }

    /// Advance the in-flight data rebuild by up to `max_bytes` bytes
    /// (streaming in [`SWEEP_CHUNK_BYTES`] chunks, rounding positive budgets
    /// up to `io_align`). Resumable and executor-agnostic; coexists with live
    /// IO via stripe locks.
    pub async fn data_rebuild_step(&self, max_bytes: u64) -> Result<DataRebuildReport, ArrayError> {
        let (mut step, st) = self
            .data_rebuild
            .begin_existing(
                ArrayError::Geometry("no rebuild in progress"),
                |st| *st,
                |st, _| max_bytes > 0 && st.report.progress.cursor < st.report.progress.total,
                || {
                    MemberCodewordBufs::new(
                        self.data.len() + self.parity.len(),
                        self.sweep_buf_len(),
                    )
                },
            )
            .await?;
        let res = self.data_rebuild_step_inner(&mut step, st, max_bytes).await;
        if res.is_err() {
            self.cleanup_dead_data_rebuild(&mut step);
        }
        res
    }

    async fn data_rebuild_step_inner(
        &self,
        step: &mut SweepStepGuard<'_, DataRebuildState, MemberCodewordBufs>,
        st: DataRebuildState,
        max_bytes: u64,
    ) -> Result<DataRebuildReport, ArrayError> {
        let data_idx = st.data_idx;
        let read_errors_base = st.read_errors_base;
        let mut report = st.report;
        let target = &self.data[data_idx];
        let total = report.progress.total;

        step.ensure_current()?;
        if target.health() != DiskHealth::Rebuilding {
            return Err(ArrayError::Dev(DevError::Dead));
        }

        if let (tok, Some(bufs)) = step.split_mut() {
            let mut remaining = max_bytes;
            while remaining > 0 && report.progress.cursor < total {
                let off = report.progress.cursor;
                let raw_span = self.clamp_step_span(self.parity_cover - off, remaining);
                let rec_span = self.clamp_to_unhealthy_data_boundary(off, raw_span);
                let write_len = (total - off).min(rec_span as u64) as usize;
                self.data_rebuild_one_chunk(tok, data_idx, off, rec_span, write_len, bufs)
                    .await?;
                report.progress.cursor += write_len as u64;
                remaining = remaining.saturating_sub(write_len as u64);
                report = self.refresh_data_rebuild_report(report, read_errors_base);
                tok.update_state(|s| s.report = report)?;
            }
        }

        report = self.refresh_data_rebuild_report(report, read_errors_base);
        report.progress.done = report.progress.cursor >= total;
        if report.progress.done {
            step.ensure_current()?;
            if target.health() != DiskHealth::Rebuilding {
                return Err(ArrayError::Dev(DevError::Dead));
            }
            let flush_res = target.flush_rebuilding().await;
            step.ensure_current()?;
            flush_res?;
            // Re-check after the flush await: an admin `fail` during flush
            // must never be overwritten back to `Healthy`.
            if target.health() != DiskHealth::Rebuilding {
                return Err(ArrayError::Dev(DevError::Dead));
            }
            step.finish()?;
            let promoted = target.promote_rebuilding_to_healthy();
            debug_assert!(promoted);
            log::info!(
                "data rebuild of {:?} complete ({total} bytes)",
                report.target
            );
        }
        Ok(report)
    }

    /// Recompute every stripe in `regions` strictly below the current rebuild
    /// cursor (`off < cursor`) onto the active `Rebuilding` data member under
    /// `io_align`-unit stripe locks, then flush the spare. Used before
    /// resuming a crashed rebuild whose `checkpoints.state` entry had
    /// `clean_pause == false`.
    pub async fn data_rebuild_regions(&self, regions: &[u64]) -> Result<(), ArrayError> {
        let (mut step, (data_idx, cursor)) = self
            .data_rebuild
            .begin_existing(
                ArrayError::Geometry("no rebuild in progress"),
                |st| (st.data_idx, st.report.progress.cursor),
                |st, _| !regions.is_empty() && st.report.progress.cursor > 0,
                || {
                    MemberCodewordBufs::new(
                        self.data.len() + self.parity.len(),
                        self.sweep_buf_len(),
                    )
                },
            )
            .await?;
        if regions.is_empty() {
            return Ok(());
        }
        let res = self
            .data_rebuild_regions_inner(&mut step, data_idx, cursor, regions)
            .await;
        if res.is_err() {
            self.cleanup_dead_data_rebuild(&mut step);
        }
        res
    }

    async fn data_rebuild_regions_inner(
        &self,
        step: &mut SweepStepGuard<'_, DataRebuildState, MemberCodewordBufs>,
        data_idx: usize,
        cursor: u64,
        regions: &[u64],
    ) -> Result<(), ArrayError> {
        let region_size = self.layout.region_size();
        let align = u64::from(self.io_align);
        let target = &self.data[data_idx];
        let total = target.len();

        step.ensure_current()?;
        if target.health() != DiskHealth::Rebuilding {
            return Err(ArrayError::Dev(DevError::Dead));
        }

        let mut sorted = regions.to_vec();
        sorted.sort_unstable();
        sorted.dedup();

        if let (tok, Some(bufs)) = step.split_mut() {
            for r in sorted {
                let rstart = r.saturating_mul(region_size);
                let rend = rstart.saturating_add(region_size).min(total).min(cursor);
                let mut off = rstart;
                while off < rend {
                    let region_rem = rend - off;
                    let raw_span = align_up(region_rem, align)
                        .min(self.parity_cover - off)
                        .min(SWEEP_CHUNK_BYTES) as usize;
                    let rec_span = self.clamp_to_unhealthy_data_boundary(off, raw_span);
                    let write_len = region_rem.min(rec_span as u64) as usize;
                    self.data_rebuild_one_chunk(tok, data_idx, off, rec_span, write_len, bufs)
                        .await?;
                    off += write_len as u64;
                }
            }
        }
        let flush_res = target.flush_rebuilding().await;
        step.ensure_current()?;
        flush_res?;
        if target.health() != DiskHealth::Rebuilding {
            return Err(ArrayError::Dev(DevError::Dead));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;
    use std::future::Future;
    use std::pin::Pin;
    use std::rc::Rc;
    use std::task::{Context, Poll};

    use super::*;
    use crate::array::{DataMemberInit, ParityMemberInit};
    use crate::blockdev::{AlignedBuf, DevResult};
    use crate::intent::{IntentLog, IntentParams};
    use crate::layout::ArrayLayout;
    use crate::meta::DEFAULT_IO_ALIGN;
    use crate::parity::{DataSlot, ParityKind};
    use crate::test_support::{MemDev, block_on, poll_once};

    #[derive(Clone)]
    struct RebuildGatedDev {
        inner: MemDev,
        gate_reads: Rc<Cell<bool>>,
        gate_writes: Rc<Cell<bool>>,
        gate_flush: Rc<Cell<bool>>,
    }

    impl RebuildGatedDev {
        fn new(len: usize) -> Self {
            Self {
                inner: MemDev::with_align(len, 4096),
                gate_reads: Rc::new(Cell::new(false)),
                gate_writes: Rc::new(Cell::new(false)),
                gate_flush: Rc::new(Cell::new(false)),
            }
        }

        async fn wait_gate(gate: Rc<Cell<bool>>) {
            struct Wait(Rc<Cell<bool>>);
            impl Future for Wait {
                type Output = ();
                fn poll(self: Pin<&mut Self>, _cx: &mut Context<'_>) -> Poll<()> {
                    if self.0.get() {
                        Poll::Pending
                    } else {
                        Poll::Ready(())
                    }
                }
            }
            Wait(gate).await;
        }
    }

    impl BlockDev for RebuildGatedDev {
        fn len_bytes(&self) -> u64 {
            self.inner.len_bytes()
        }

        fn io_align(&self) -> u32 {
            self.inner.io_align()
        }

        async fn read_at(&self, off: u64, buf: &mut crate::blockdev::UnfilledBuf) -> DevResult<()> {
            Self::wait_gate(Rc::clone(&self.gate_reads)).await;
            self.inner.read_at(off, buf).await
        }

        async fn write_at(&self, off: u64, buf: &AlignedBuf) -> DevResult<()> {
            Self::wait_gate(Rc::clone(&self.gate_writes)).await;
            self.inner.write_at(off, buf).await
        }

        async fn flush(&self) -> DevResult<()> {
            Self::wait_gate(Rc::clone(&self.gate_flush)).await;
            self.inner.flush().await
        }
    }

    fn make_rebuild_array() -> (Rc<ArrayCore<RebuildGatedDev>>, Vec<RebuildGatedDev>, u64) {
        let region = 8192u64;
        let disk_len = 32 * 1024usize;
        let region_count = disk_len as u64 / region;
        let layout = ArrayLayout::new(region, 2, 1).unwrap();
        let d0 = RebuildGatedDev::new(disk_len);
        let d1 = RebuildGatedDev::new(disk_len);
        let p0 = RebuildGatedDev::new(disk_len);
        let params = IntentParams::new([0x42; 16], [0x51; 16], region, region_count);
        let idev = RebuildGatedDev::new(params.device_len_required() as usize);
        let intent = block_on(IntentLog::create(idev, params)).unwrap();
        let core = ArrayCore::new(
            layout,
            DEFAULT_IO_ALIGN,
            vec![
                DataMemberInit::Healthy {
                    slot: DataSlot::new(0).unwrap(),
                    dev: d0.clone(),
                },
                DataMemberInit::Healthy {
                    slot: DataSlot::new(1).unwrap(),
                    dev: d1.clone(),
                },
            ],
            vec![ParityMemberInit::Healthy {
                kind: ParityKind::P,
                dev: p0,
                intent,
            }],
        )
        .unwrap();

        let mut w = AlignedBuf::new(4096);
        w.as_mut_slice().fill(0x5A);
        block_on(core.write(0, 0, &w)).unwrap();
        block_on(core.settle()).unwrap();

        (core, vec![d0, d1], disk_len as u64)
    }

    #[test]
    fn data_rebuild_aborts_if_target_fails_while_suspended_on_lock_reconstruct_write_or_flush() {
        let (core, data_devs, disk_len) = make_rebuild_array();
        core.fail_disk(DiskRef::Data(0));

        // 1. Fail rebuilding spare while suspended waiting on stripe RangeLock.
        let sp1 = RebuildGatedDev::new(disk_len as usize);
        core.replace_data_disk_at_cursor(0, sp1, 0).unwrap();
        let lock_guard = block_on(core.locks.lock(0..1));
        let mut step_fut = Box::pin(core.data_rebuild_step(4096));
        assert!(poll_once(step_fut.as_mut()).is_pending());

        core.fail_disk(DiskRef::Data(0));
        drop(lock_guard);
        let err = block_on(step_fut).unwrap_err();
        assert!(
            matches!(err, ArrayError::Dev(DevError::Dead)),
            "expected Dead after lock-wait fail, got {err:?}"
        );
        assert_eq!(core.data[0].health(), DiskHealth::Failed);
        assert!(!core.data_rebuild.is_active());

        // 2. Fail rebuilding spare while suspended inside chunk reconstruction.
        let sp2 = RebuildGatedDev::new(disk_len as usize);
        core.replace_data_disk_at_cursor(0, sp2, 0).unwrap();
        data_devs[1].gate_reads.set(true);
        let mut step_fut = Box::pin(core.data_rebuild_step(4096));
        assert!(poll_once(step_fut.as_mut()).is_pending());

        core.fail_disk(DiskRef::Data(0));
        data_devs[1].gate_reads.set(false);
        let err = block_on(step_fut).unwrap_err();
        assert!(
            matches!(err, ArrayError::Dev(DevError::Dead)),
            "expected Dead after mid-reconstruct fail, got {err:?}"
        );
        assert_eq!(core.data[0].health(), DiskHealth::Failed);
        assert!(!core.data_rebuild.is_active());

        // 3. Fail rebuilding spare while suspended inside the final chunk write
        //    (completing Ok): must abort before flush_rebuilding() and never promote.
        let sp3 = RebuildGatedDev::new(disk_len as usize);
        let sp3_flushes_before = sp3.inner.flushes.get();
        sp3.gate_writes.set(true);
        core.replace_data_disk_at_cursor(0, sp3.clone(), disk_len - 4096)
            .unwrap();
        let mut step_fut = Box::pin(core.data_rebuild_step(4096));
        assert!(poll_once(step_fut.as_mut()).is_pending());

        core.fail_disk(DiskRef::Data(0));
        sp3.gate_writes.set(false);
        let err = block_on(step_fut).unwrap_err();
        assert!(
            matches!(err, ArrayError::Dev(DevError::Dead)),
            "expected Dead before final flush after mid-write fail, got {err:?}"
        );
        assert_eq!(core.data[0].health(), DiskHealth::Failed);
        assert_eq!(sp3.inner.flushes.get(), sp3_flushes_before);
        assert!(!core.data_rebuild.is_active());

        // 4. Fail rebuilding spare while suspended inside final flush_rebuilding().await
        //    (completing Ok): must never promote to Healthy.
        let sp4 = RebuildGatedDev::new(disk_len as usize);
        sp4.gate_flush.set(true);
        core.replace_data_disk_at_cursor(0, sp4.clone(), disk_len)
            .unwrap();
        let mut step_fut = Box::pin(core.data_rebuild_step(0));
        assert!(poll_once(step_fut.as_mut()).is_pending());

        core.fail_disk(DiskRef::Data(0));
        sp4.gate_flush.set(false);
        let err = block_on(step_fut).unwrap_err();
        assert!(
            matches!(err, ArrayError::Dev(DevError::Dead)),
            "expected Dead after mid-flush fail, got {err:?}"
        );
        assert_eq!(core.data[0].health(), DiskHealth::Failed);
        assert!(!core.data_rebuild.is_active());
    }

    #[test]
    fn data_rebuild_regions_handles_empty_slice_and_cleans_up_dead_target() {
        let (core, _data_devs, disk_len) = make_rebuild_array();
        core.fail_disk(DiskRef::Data(0));

        // 1. Empty slice returns Ok(()) immediately without flushing or clearing the slot.
        let sp1 = RebuildGatedDev::new(disk_len as usize);
        core.replace_data_disk_at_cursor(0, sp1.clone(), 16384)
            .unwrap();
        let flushes_before = sp1.inner.flushes.get();
        block_on(core.data_rebuild_regions(&[])).unwrap();
        assert_eq!(sp1.inner.flushes.get(), flushes_before);
        assert_eq!(core.data[0].health(), DiskHealth::Rebuilding);
        assert!(core.data_rebuild.is_active());

        // 2. Target already dead at data_rebuild_regions entry returns Dead
        //    and cleanup_dead_data_rebuild clears the active rebuild slot.
        core.fail_disk(DiskRef::Data(0));
        let err = block_on(core.data_rebuild_regions(&[0])).unwrap_err();
        assert!(
            matches!(err, ArrayError::Dev(DevError::Dead)),
            "expected Dead for already-failed target, got {err:?}"
        );
        assert_eq!(core.data[0].health(), DiskHealth::Failed);
        assert!(!core.data_rebuild.is_active());

        // 3. Target fails while suspended inside data_rebuild_regions' final
        //    flush_rebuilding().await: returns Dead and clears the active slot.
        let sp2 = RebuildGatedDev::new(disk_len as usize);
        sp2.gate_flush.set(true);
        core.replace_data_disk_at_cursor(0, sp2.clone(), 16384)
            .unwrap();
        let mut reg_fut = Box::pin(core.data_rebuild_regions(&[0]));
        assert!(poll_once(reg_fut.as_mut()).is_pending());

        core.fail_disk(DiskRef::Data(0));
        sp2.gate_flush.set(false);
        let err = block_on(reg_fut).unwrap_err();
        assert!(
            matches!(err, ArrayError::Dev(DevError::Dead)),
            "expected Dead after mid-flush fail in data_rebuild_regions, got {err:?}"
        );
        assert_eq!(core.data[0].health(), DiskHealth::Failed);
        assert!(!core.data_rebuild.is_active());
    }
}
