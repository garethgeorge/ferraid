//! Rebuild: swap a fresh device in for a Failed member and refill it from the
//! survivors, one bounded `rebuild_step` at a time. `replace_disk` /
//! `replace_disk_at_cursor` (which starts or resumes the rebuild from a
//! flushed byte checkpoint) live here too.

use serde::{Deserialize, Serialize};

use crate::blockdev::{AlignedBuf, BlockDev, DevError};
use crate::disk_ref::DiskRef;
use crate::intent::IntentLog;
use crate::layout::{SWEEP_CHUNK_BYTES, align_up};

use super::status::{OpKind, OpUnit, Progress};
use super::sweep::{SweepStepGuard, SweepToken};
use super::{ArrayCore, ArrayError, DiskHealth, ReconstructNeed};

/// Progress + counters of a rebuild, returned by every [`ArrayCore::rebuild_step`]
/// and snapshottable in flight via [`ArrayCore::rebuild_report`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct RebuildReport {
    /// The member being refilled.
    pub target: DiskRef,
    /// Byte cursor over the rebuild extent.
    pub progress: Progress,
    /// Array-wide read errors observed since this rebuild started (survivor
    /// gather retries, plus any concurrent guest IO — during a rebuild
    /// nearly all reads serve it or reconstruct around the same failure).
    pub read_errors: u64,
}

/// Reusable `N + P` sweep buffers retained inside `ArrayCore::rebuild` across
/// `rebuild_step` calls (released on completion, cancellation, or spare failure)
/// so rebuild reconstruction neither allocates per chunk nor contends with
/// live guest RMW writes in `ArrayCore::scratch`.
pub(super) struct RebuildBufs {
    members: Vec<AlignedBuf>,
    reconstructed: Vec<bool>,
}

impl RebuildBufs {
    fn new(total_members: usize, buf_len: usize) -> Self {
        Self {
            members: (0..total_members)
                .map(|_| AlignedBuf::new(buf_len))
                .collect(),
            reconstructed: vec![false; total_members],
        }
    }

    #[cfg(test)]
    pub(super) fn buf_ptrs(&self) -> Vec<*const u8> {
        self.members.iter().map(AlignedBuf::as_ptr).collect()
    }
}

/// In-flight rebuild state: report + error baseline (buffers and generation
/// lifecycle are managed by [`super::sweep::SweepSlot`]).
pub(super) struct RebuildState {
    report: RebuildReport,
    /// `stats().read_errors` when the rebuild began, so the report carries
    /// the errors attributable to this rebuild's lifetime as a delta.
    read_errors_base: u64,
}

impl<D: BlockDev> ArrayCore<D> {
    /// Swap a fresh device in for a Failed/Absent member and begin rebuilding
    /// from byte offset `0`. Delegates to [`Self::replace_disk_at_cursor`].
    ///
    /// For a PARITY member the caller must supply `new_intent`: a freshly
    /// formatted, ALL-DIRTY intent log on the spare's own metadata window (the
    /// old log died with the old disk and described nothing else). All-dirty
    /// is what makes a crash mid-/post-rebuild safe: every region of the new
    /// disk is recovery-suspect until the standard settle/dwell clearing
    /// certifies it. `new_intent` must be `None` for a data member.
    #[cfg(any(test, feature = "test-utils"))]
    pub fn replace_disk(
        &self,
        disk: DiskRef,
        new_dev: D,
        new_intent: Option<IntentLog<D>>,
    ) -> Result<(), ArrayError> {
        self.replace_disk_at_cursor(disk, new_dev, new_intent, 0)
    }

    /// Swap a device in for a Failed/Absent member and start or resume
    /// rebuilding at byte offset `start_bytes` (for resuming from a flushed
    /// `rebuild.state` checkpoint after crash/restart).
    ///
    /// Rejects `start_bytes > total` or an unaligned `start_bytes < total`
    /// (must be a multiple of `self.io_align`) without mutating any disk state.
    /// `rebuild_step` reconstructs all bytes in `start_bytes..total`, flushes
    /// the target, and promotes it to `Healthy` upon completion.
    pub fn replace_disk_at_cursor(
        &self,
        disk: DiskRef,
        new_dev: D,
        new_intent: Option<IntentLog<D>>,
        start_bytes: u64,
    ) -> Result<(), ArrayError> {
        let m = self.member_mut(disk);
        // The target must be out of service: Failed (present but bad) or Absent
        // (a degraded start's vanished disk). Rebuild reconstructs onto the new
        // device either way; swapping in a real device clears the Absent state.
        match m.health() {
            DiskHealth::Failed | DiskHealth::Absent => {}
            DiskHealth::Healthy | DiskHealth::Rebuilding => {
                return Err(ArrayError::Geometry("replace target is not failed"));
            }
        }
        // A rebuild whose target has since gone Failed or Absent (a fatal spare
        // error self-marked it, an admin failed it, or the spare vanished) can
        // never finish; discard the stale state so it doesn't block this replace.
        self.rebuild
            .clear_if(|st| match self.member_mut(st.report.target).health() {
                DiskHealth::Failed | DiskHealth::Absent => true,
                DiskHealth::Rebuilding | DiskHealth::Healthy => false,
            });
        if self.rebuild.is_active() {
            return Err(ArrayError::Geometry("another rebuild is in progress"));
        }
        let dev_align = new_dev.io_align();
        if !dev_align.is_power_of_two()
            || dev_align < crate::meta::MIN_IO_ALIGN
            || dev_align > self.io_align
        {
            return Err(ArrayError::Geometry(
                "replacement device io_align exceeds array io_align",
            ));
        }
        if !new_dev.len_bytes().is_multiple_of(u64::from(dev_align)) {
            return Err(ArrayError::Geometry(
                "replacement device length is not aligned to its io_align",
            ));
        }
        if matches!(disk, DiskRef::Data(_)) && !m.len().is_multiple_of(u64::from(dev_align)) {
            return Err(ArrayError::Geometry(
                "data member length is not aligned to replacement io_align",
            ));
        }
        let total = match disk {
            DiskRef::Data(_) => m.len(),
            DiskRef::Parity(_) => self.parity_cover,
        };
        if new_dev.len_bytes() < total {
            return Err(ArrayError::Geometry("replacement device too small"));
        }
        if start_bytes > total {
            return Err(ArrayError::Geometry(
                "rebuild start_bytes exceeds total bytes",
            ));
        }
        if start_bytes < total && !start_bytes.is_multiple_of(u64::from(self.io_align)) {
            return Err(ArrayError::Geometry(
                "rebuild start_bytes is not aligned to array io_align",
            ));
        }
        // Validate intent geometry BEFORE mutating any disk state so the
        // algebraic state transition below is atomic.
        let parity_swap = match (disk, new_intent) {
            (DiskRef::Data(_), None) => None,
            (DiskRef::Data(_), Some(_)) => {
                return Err(ArrayError::Geometry("data replace takes no intent log"));
            }
            (DiskRef::Parity(_), None) => {
                return Err(ArrayError::Geometry(
                    "parity replace requires an intent log",
                ));
            }
            (DiskRef::Parity(j), Some(intent)) => {
                if intent.params().region_size() != self.layout.region_size()
                    || intent.params().region_count()
                        < self.parity_cover.div_ceil(self.layout.region_size())
                {
                    return Err(ArrayError::Geometry("replacement intent log geometry"));
                }
                Some((j as usize, intent))
            }
        };
        // Atomically install the spare, reset its physical counters (preserving
        // vdev-scoped guest counters), archive the evicted physical counters
        // into `retired_stats` so `ArrayCore::stats()` stays strictly monotonic
        // (including `read_errors_base` below), and transition directly into
        // `Rebuilding` (no `RefCell` borrow is ever held across `.await`).
        let evicted_metrics = match (disk, parity_swap) {
            (DiskRef::Data(i), None) => self.data[i as usize].install_rebuilding(new_dev),
            (DiskRef::Parity(_), Some((j, intent))) => {
                self.parity[j].install_rebuilding(new_dev, intent)
            }
            _ => unreachable!("validated above"),
        };
        let mut retired = self.retired_stats.get();
        retired.add_disk(&evicted_metrics);
        self.retired_stats.set(retired);
        let bufs = (start_bytes < total)
            .then(|| RebuildBufs::new(self.data.len() + self.parity.len(), self.sweep_buf_len()));
        self.rebuild.install(
            RebuildState {
                report: RebuildReport {
                    target: disk,
                    progress: Progress {
                        kind: OpKind::Rebuild,
                        unit: OpUnit::Bytes,
                        cursor: start_bytes,
                        total,
                        done: false,
                    },
                    read_errors: 0,
                },
                read_errors_base: self.stats().read_errors,
            },
            bufs,
        );
        Ok(())
    }

    /// Live snapshot of the in-flight rebuild, if one is running (equal to
    /// what the last `rebuild_step` returned, with `done == false`).
    pub fn rebuild_report(&self) -> Option<RebuildReport> {
        self.rebuild
            .with_state(|st| self.refresh_report(st.report, st.read_errors_base))
    }

    /// Cancel an in-flight rebuild, clearing the core's rebuild state,
    /// returning the target member from `Rebuilding` back to `Failed` (without
    /// inflating `disks_failed`), immediately releasing the spare device handle
    /// (and parity intent handle, if any), and returning the partial
    /// [`RebuildReport`]. Returns `None` if no rebuild is currently in progress.
    pub fn cancel_rebuild(&self) -> Option<RebuildReport> {
        let st = self.rebuild.cancel()?;
        let report = self.refresh_report(st.report, st.read_errors_base);
        self.member_mut(report.target).cancel_rebuilding();
        Some(report)
    }

    /// Fold the volatile error delta into the rebuild report.
    fn refresh_report(&self, mut report: RebuildReport, read_errors_base: u64) -> RebuildReport {
        report.read_errors = self.stats().read_errors.saturating_sub(read_errors_base);
        report
    }

    /// Reconstruct `[off, off + rec_span)` and write `write_len` bytes onto
    /// `target_ref` under the `io_align`-unit stripe lock, checking both
    /// generation liveness (`tok`) and `DiskHealth::Rebuilding` around every
    /// `.await`.
    #[allow(clippy::too_many_arguments)]
    async fn rebuild_one_chunk(
        &self,
        tok: SweepToken<'_, RebuildState, RebuildBufs>,
        target_ref: DiskRef,
        target_idx: usize,
        off: u64,
        rec_span: usize,
        write_len: usize,
        bufs: &mut RebuildBufs,
    ) -> Result<(), ArrayError> {
        let target = self.member_mut(target_ref);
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
                ReconstructNeed::Single(target_ref),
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
        if !bufs.reconstructed[target_idx] {
            return Err(ArrayError::Geometry("rebuild target not missing"));
        }

        // Write the reconstructed chunk directly (no staging copy), its
        // visible length clamped to the device end for a ragged data disk's
        // tail or `parity_cover` for a parity disk.
        let content = &mut bufs.members[target_idx];
        content.set_len(write_len);
        let write_res = target.write_rebuilding(off, content).await;
        tok.ensure_current()?;
        write_res?;
        Ok(())
    }

    /// If `step` is STILL the active rebuild generation and `target` left
    /// `Rebuilding` (spare died or admin failed it), clear the dead rebuild
    /// state. Dead slots already drop handles by construction.
    fn cleanup_dead_rebuild(
        &self,
        step: &mut SweepStepGuard<'_, RebuildState, RebuildBufs>,
        target: DiskRef,
    ) {
        if step.is_current() && self.member_mut(target).health() != DiskHealth::Rebuilding {
            let _ = step.abort_if_current();
        }
    }

    /// Advance the in-flight rebuild by up to `max_bytes` bytes (streaming in
    /// [`SWEEP_CHUNK_BYTES`] chunks, rounding positive budgets up to
    /// `io_align`). Resumable and executor-agnostic: the caller (coordinator,
    /// sim, or CLI-driven loop) decides pacing. Coexists with live IO via the
    /// stripe locks.
    ///
    /// Failure policy: a fatal IO error on the SPARE marks it Failed
    /// (self-marked by the disk manager) and the step returns the error; the dead
    /// rebuild state is dropped so a fresh `replace_disk` with a new spare
    /// can start cleanly. A fatal error on a survivor mid-reconstruction
    /// follows `reconstruct_span_into`'s mark-and-retry policy; other errors
    /// leave the rebuild resumable. If `cancel_rebuild` fires while a step is
    /// suspended at an `.await`, the step returns [`ArrayError::Cancelled`]
    /// without mutating any restarted run.
    pub async fn rebuild_step(&self, max_bytes: u64) -> Result<RebuildReport, ArrayError> {
        let (mut step, (report, read_errors_base)) = self
            .rebuild
            .begin_existing(
                ArrayError::Geometry("no rebuild in progress"),
                |st| (st.report, st.read_errors_base),
                |st, _| max_bytes > 0 && st.report.progress.cursor < st.report.progress.total,
                || RebuildBufs::new(self.data.len() + self.parity.len(), self.sweep_buf_len()),
            )
            .await?;
        let target = report.target;
        let res = self
            .rebuild_step_inner(&mut step, report, read_errors_base, max_bytes)
            .await;
        if res.is_err() {
            self.cleanup_dead_rebuild(&mut step, target);
        }
        res
    }

    async fn rebuild_step_inner(
        &self,
        step: &mut SweepStepGuard<'_, RebuildState, RebuildBufs>,
        mut report: RebuildReport,
        read_errors_base: u64,
        max_bytes: u64,
    ) -> Result<RebuildReport, ArrayError> {
        let target = self.member_mut(report.target);
        let total = report.progress.total;
        let target_idx = match report.target {
            DiskRef::Data(i) => i as usize,
            DiskRef::Parity(j) => self.data.len() + j as usize,
        };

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
                self.rebuild_one_chunk(
                    tok,
                    report.target,
                    target_idx,
                    off,
                    rec_span,
                    write_len,
                    bufs,
                )
                .await?;
                report.progress.cursor += write_len as u64;
                remaining = remaining.saturating_sub(write_len as u64);
                report = self.refresh_report(report, read_errors_base);
                tok.update_state(|st| st.report = report)?;
            }
        }

        report = self.refresh_report(report, read_errors_base);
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
            log::info!("rebuild of {:?} complete ({total} bytes)", report.target);
        }
        Ok(report)
    }

    /// Recompute every stripe in the listed dirty `regions` onto an active
    /// `Rebuilding` member (data or parity) under `io_align`-unit stripe locks,
    /// then flush the target spare. Used before resuming a crashed rebuild
    /// whose `rebuild.state` checkpoint had `clean_pause == false`.
    pub async fn rebuild_regions(&self, regions: &[u64]) -> Result<(), ArrayError> {
        let (mut step, target_ref) = self
            .rebuild
            .begin_existing(
                ArrayError::Geometry("no rebuild in progress"),
                |st| st.report.target,
                |_, _| !regions.is_empty(),
                || RebuildBufs::new(self.data.len() + self.parity.len(), self.sweep_buf_len()),
            )
            .await?;
        if regions.is_empty() {
            return Ok(());
        }
        let res = self
            .rebuild_regions_inner(&mut step, target_ref, regions)
            .await;
        if res.is_err() {
            self.cleanup_dead_rebuild(&mut step, target_ref);
        }
        res
    }

    async fn rebuild_regions_inner(
        &self,
        step: &mut SweepStepGuard<'_, RebuildState, RebuildBufs>,
        target_ref: DiskRef,
        regions: &[u64],
    ) -> Result<(), ArrayError> {
        let region_size = self.layout.region_size();
        let align = u64::from(self.io_align);
        let target = self.member_mut(target_ref);
        let (target_idx, total) = match target_ref {
            DiskRef::Data(i) => (i as usize, target.len()),
            DiskRef::Parity(j) => (self.data.len() + j as usize, self.parity_cover),
        };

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
                let rend = rstart.saturating_add(region_size).min(total);
                let mut off = rstart;
                while off < rend {
                    let region_rem = rend - off;
                    let raw_span = align_up(region_rem, align)
                        .min(self.parity_cover - off)
                        .min(SWEEP_CHUNK_BYTES) as usize;
                    let rec_span = self.clamp_to_unhealthy_data_boundary(off, raw_span);
                    let write_len = region_rem.min(rec_span as u64) as usize;
                    self.rebuild_one_chunk(
                        tok, target_ref, target_idx, off, rec_span, write_len, bufs,
                    )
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
