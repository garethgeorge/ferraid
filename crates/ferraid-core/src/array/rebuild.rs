//! Rebuild: swap a fresh device in for a Failed member and refill it from the
//! survivors, one bounded `rebuild_step` at a time. `replace_disk` /
//! `replace_disk_at_cursor` (which starts or resumes the rebuild from a
//! flushed checkpoint) live here too.

use serde::{Deserialize, Serialize};

use crate::blockdev::{AlignedBuf, BlockDev, DevError};
use crate::disk_ref::DiskRef;
use crate::intent::IntentLog;

use super::status::{OpKind, OpUnit, Progress};
use super::{ArrayCore, ArrayError, DiskHealth};

/// Progress + counters of a rebuild, returned by every [`ArrayCore::rebuild_step`]
/// and snapshottable in flight via [`ArrayCore::rebuild_report`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct RebuildReport {
    /// The member being refilled.
    pub target: DiskRef,
    /// Granule cursor over the rebuild extent.
    pub progress: Progress,
    /// Array-wide read errors observed since this rebuild started (survivor
    /// gather retries, plus any concurrent guest IO — during a rebuild
    /// nearly all reads serve it or reconstruct around the same failure).
    pub read_errors: u64,
}

/// Reusable `N + P` granule buffers retained inside [`RebuildState`] across
/// `rebuild_step` calls (released on completion, cancellation, or spare failure)
/// so rebuild reconstruction neither allocates per granule nor contends with
/// live guest RMW writes in `ArrayCore::scratch`.
pub(super) struct RebuildBufs {
    members: Vec<AlignedBuf>,
    is_present: Vec<bool>,
}

impl RebuildBufs {
    fn new(total_members: usize, gsize: usize) -> Self {
        Self {
            members: (0..total_members).map(|_| AlignedBuf::new(gsize)).collect(),
            is_present: vec![false; total_members],
        }
    }
}

/// In-flight rebuild state: report + error baseline + retained reconstruction
/// buffers.
pub(super) struct RebuildState {
    report: RebuildReport,
    /// `stats().read_errors` when the rebuild began, so the report carries
    /// the errors attributable to this rebuild's lifetime as a delta.
    read_errors_base: u64,
    /// Temporarily taken out while a step executes so no `RefCell` borrow is
    /// held across `.await`, then restored on exit unless cleared.
    bufs: Option<RebuildBufs>,
}

#[cfg(test)]
impl RebuildState {
    pub(super) fn buf_ptrs(&self) -> Vec<*const u8> {
        self.bufs
            .as_ref()
            .map(|b| b.members.iter().map(AlignedBuf::as_ptr).collect())
            .unwrap_or_default()
    }
}

impl<D: BlockDev> ArrayCore<D> {
    /// Swap a fresh device in for a Failed/Absent member and begin rebuilding
    /// from granule `0`. Delegates to [`Self::replace_disk_at_cursor`].
    ///
    /// For a PARITY member the caller must supply `new_intent`: a freshly
    /// formatted, ALL-DIRTY intent log on the spare's own metadata window (the
    /// old log died with the old disk and described nothing else). All-dirty
    /// is what makes a crash mid-/post-rebuild safe: every region of the new
    /// disk is recovery-suspect until the standard settle/dwell clearing
    /// certifies it. `new_intent` must be `None` for a data member.
    pub fn replace_disk(
        &self,
        disk: DiskRef,
        new_dev: D,
        new_intent: Option<IntentLog<D>>,
    ) -> Result<(), ArrayError> {
        self.replace_disk_at_cursor(disk, new_dev, new_intent, 0)
    }

    /// Swap a device in for a Failed/Absent member and start or resume
    /// rebuilding at `start_granule` (for resuming from a flushed
    /// `rebuild.state` checkpoint after crash/restart).
    ///
    /// Rejects `start_granule > total` without mutating any disk state.
    /// `rebuild_step` reconstructs all granules in `start_granule..total`,
    /// flushes the target, and promotes it to `Healthy` upon completion.
    pub fn replace_disk_at_cursor(
        &self,
        disk: DiskRef,
        new_dev: D,
        new_intent: Option<IntentLog<D>>,
        start_granule: u64,
    ) -> Result<(), ArrayError> {
        let m = self.member(disk);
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
        let stale = self.rebuild.borrow().as_ref().is_some_and(|st| {
            match self.member(st.report.target).health() {
                DiskHealth::Failed | DiskHealth::Absent => true,
                DiskHealth::Rebuilding | DiskHealth::Healthy => false,
            }
        });
        if stale {
            *self.rebuild.borrow_mut() = None;
        }
        if self.rebuild.borrow().is_some() {
            return Err(ArrayError::Geometry("another rebuild is in progress"));
        }
        let required = match disk {
            DiskRef::Data(_) => m.len(),
            DiskRef::Parity(_) => self.parity_cover,
        };
        if new_dev.len_bytes() < required {
            return Err(ArrayError::Geometry("replacement device too small"));
        }
        let total = match disk {
            DiskRef::Data(_) => m.len().div_ceil(self.layout.granule_size()),
            DiskRef::Parity(_) => self.parity_cover.div_ceil(self.layout.granule_size()),
        };
        if start_granule > total {
            return Err(ArrayError::Geometry(
                "rebuild start_granule exceeds total granules",
            ));
        }
        // Validate intent geometry BEFORE mutating any disk state so the
        // intent + device swap below is atomic.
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
        // Both `replace_log` and `replace_dev` are infallible `Rc` swaps
        // (no `RefCell` borrow is ever held across `.await`).
        if let Some((j, intent)) = parity_swap {
            self.parity[j].replace_log(intent);
        }
        m.replace_dev(new_dev);
        m.set_health(DiskHealth::Rebuilding);
        let bufs = (start_granule < total).then(|| {
            RebuildBufs::new(
                self.data.len() + self.parity.len(),
                self.layout.granule_size() as usize,
            )
        });
        *self.rebuild.borrow_mut() = Some(RebuildState {
            report: RebuildReport {
                target: disk,
                progress: Progress {
                    kind: OpKind::Rebuild,
                    unit: OpUnit::Granules,
                    cursor: start_granule,
                    total,
                    done: false,
                },
                read_errors: 0,
            },
            read_errors_base: self.stats().read_errors,
            bufs,
        });
        Ok(())
    }

    /// Live snapshot of the in-flight rebuild, if one is running (equal to
    /// what the last `rebuild_step` returned, with `done == false`).
    pub fn rebuild_report(&self) -> Option<RebuildReport> {
        self.rebuild
            .borrow()
            .as_ref()
            .map(|st| self.refresh_report(st.report, st.read_errors_base))
    }

    /// Cancel an in-flight rebuild, clearing the core's rebuild state,
    /// returning the target member from `Rebuilding` back to `Failed` (without
    /// inflating `disks_failed`), immediately releasing the spare device handle
    /// (and parity intent handle, if any), and returning the partial
    /// [`RebuildReport`]. Returns `None` if no rebuild is currently in progress.
    pub fn cancel_rebuild(&self) -> Option<RebuildReport> {
        let st = self.rebuild.borrow_mut().take()?;
        let report = self.refresh_report(st.report, st.read_errors_base);
        let target = self.member(report.target);
        if target.health() == DiskHealth::Rebuilding {
            target.set_health(DiskHealth::Failed);
        }
        target.drop_dev();
        if let DiskRef::Parity(j) = report.target {
            self.parity[j as usize].drop_intent();
        }
        Some(report)
    }

    /// Fold the volatile error delta into the rebuild report.
    fn refresh_report(&self, mut report: RebuildReport, read_errors_base: u64) -> RebuildReport {
        report.read_errors = self.stats().read_errors.saturating_sub(read_errors_base);
        report
    }

    /// Advance the in-flight rebuild by up to `max_granules` granules.
    /// Resumable and executor-agnostic: the caller (coordinator, sim, or
    /// CLI-driven loop) decides pacing. Coexists with live IO via the
    /// stripe locks.
    ///
    /// Failure policy: a fatal IO error on the SPARE marks it Failed
    /// (ManagedDisk self-marks) and the step returns the error; the dead
    /// rebuild state is dropped so a fresh `replace_disk` with a new spare
    /// can start cleanly. A fatal error on a survivor mid-reconstruction
    /// follows `reconstruct_missing_into`'s mark-and-retry policy; other errors
    /// leave the rebuild resumable.
    pub async fn rebuild_step(&self, max_granules: u64) -> Result<RebuildReport, ArrayError> {
        let (report, read_errors_base, bufs) = {
            let mut slot = self.rebuild.borrow_mut();
            let Some(st) = slot.as_mut() else {
                return Err(ArrayError::Geometry("no rebuild in progress"));
            };
            let need_bufs =
                max_granules > 0 && st.report.progress.cursor < st.report.progress.total;
            let bufs = st.bufs.take().or_else(|| {
                need_bufs.then(|| {
                    RebuildBufs::new(
                        self.data.len() + self.parity.len(),
                        self.layout.granule_size() as usize,
                    )
                })
            });
            (st.report, st.read_errors_base, bufs)
        };
        let target = report.target;
        let res = self
            .rebuild_step_inner(report, read_errors_base, bufs, max_granules)
            .await;
        if res.is_err() && self.member(target).health() != DiskHealth::Rebuilding {
            // The spare died (or was administratively failed): this rebuild
            // can never complete. Clear the state and release spare handles so
            // replace can run again.
            *self.rebuild.borrow_mut() = None;
            self.member(target).drop_dev();
            if let DiskRef::Parity(j) = target {
                self.parity[j as usize].drop_intent();
            }
        }
        res
    }

    async fn rebuild_step_inner(
        &self,
        mut report: RebuildReport,
        read_errors_base: u64,
        bufs: Option<RebuildBufs>,
        max_granules: u64,
    ) -> Result<RebuildReport, ArrayError> {
        struct RestoreRebuildBufs<'a, D: BlockDev> {
            core: &'a ArrayCore<D>,
            bufs: Option<RebuildBufs>,
        }
        impl<D: BlockDev> Drop for RestoreRebuildBufs<'_, D> {
            fn drop(&mut self) {
                if let Some(bufs) = self.bufs.take()
                    && let Ok(mut slot) = self.core.rebuild.try_borrow_mut()
                    && let Some(st) = slot.as_mut()
                {
                    st.bufs = Some(bufs);
                }
            }
        }
        let mut buf_guard = RestoreRebuildBufs { core: self, bufs };

        let g = self.layout.granule_size();
        let target = self.member(report.target);
        let total = report.progress.total;
        let target_idx = match report.target {
            DiskRef::Data(i) => i as usize,
            DiskRef::Parity(j) => self.data.len() + j as usize,
        };

        if target.health() != DiskHealth::Rebuilding {
            *self.rebuild.borrow_mut() = None;
            return Err(ArrayError::Dev(DevError::Dead));
        }

        if let Some(bufs) = buf_guard.bufs.as_mut() {
            for _ in 0..max_granules {
                if report.progress.cursor >= total {
                    break;
                }
                let granule = report.progress.cursor;
                let gstart = self.layout.granule_start(granule);
                {
                    let _guard = self.locks.lock(granule..granule + 1).await;
                    if target.health() != DiskHealth::Rebuilding {
                        *self.rebuild.borrow_mut() = None;
                        return Err(ArrayError::Dev(DevError::Dead));
                    }
                    self.reconstruct_missing_into(granule, &mut bufs.members, &mut bufs.is_present)
                        .await?;
                    if target.health() != DiskHealth::Rebuilding {
                        *self.rebuild.borrow_mut() = None;
                        return Err(ArrayError::Dev(DevError::Dead));
                    }
                    if bufs.is_present[target_idx] {
                        return Err(ArrayError::Geometry("rebuild target not missing"));
                    }

                    // Write the reconstructed granule directly (no staging
                    // copy), its visible length clamped to the device end for a
                    // data disk's tail granule or `parity_cover` for a parity
                    // disk's partial final granule.
                    let write_len = match report.target {
                        DiskRef::Data(_) => (target.len() - gstart).min(g) as usize,
                        DiskRef::Parity(_) => (self.parity_cover - gstart).min(g) as usize,
                    };
                    let content = &mut bufs.members[target_idx];
                    content.set_len(write_len);
                    target.write_at(gstart, content).await?;
                }
                report.progress.cursor += 1;
                report = self.refresh_report(report, read_errors_base);
                if let Some(st) = self.rebuild.borrow_mut().as_mut() {
                    st.report = report;
                }
            }
        }

        report = self.refresh_report(report, read_errors_base);
        report.progress.done = report.progress.cursor >= total;
        if report.progress.done {
            if target.health() != DiskHealth::Rebuilding {
                *self.rebuild.borrow_mut() = None;
                return Err(ArrayError::Dev(DevError::Dead));
            }
            target.flush().await?;
            // Re-check after the flush await: an admin `fail` during flush
            // must never be overwritten back to `Healthy`.
            if target.health() != DiskHealth::Rebuilding {
                *self.rebuild.borrow_mut() = None;
                return Err(ArrayError::Dev(DevError::Dead));
            }
            target.set_health(DiskHealth::Healthy);
            *self.rebuild.borrow_mut() = None;
            log::info!("rebuild of {:?} complete ({total} granules)", report.target,);
        }
        Ok(report)
    }

    /// Recompute every granule in the listed dirty `regions` onto an active
    /// `Rebuilding` parity member under per-granule stripe locks, then flush
    /// the target spare. Used before resuming a crashed parity rebuild whose
    /// `rebuild.state` checkpoint had `clean_pause == false`.
    pub async fn rebuild_regions(&self, regions: &[u64]) -> Result<(), ArrayError> {
        let target_ref = {
            let slot = self.rebuild.borrow();
            let Some(st) = slot.as_ref() else {
                return Err(ArrayError::Geometry("no rebuild in progress"));
            };
            st.report.target
        };
        let DiskRef::Parity(j) = target_ref else {
            return Err(ArrayError::Geometry(
                "rebuild_regions applies only to parity rebuilds",
            ));
        };
        if regions.is_empty() {
            return Ok(());
        }
        let target = self.member(target_ref);
        if target.health() != DiskHealth::Rebuilding {
            *self.rebuild.borrow_mut() = None;
            target.drop_dev();
            self.parity[j as usize].drop_intent();
            return Err(ArrayError::Dev(DevError::Dead));
        }

        let res = self.rebuild_regions_inner(target_ref, j, regions).await;
        if res.is_err() && self.member(target_ref).health() != DiskHealth::Rebuilding {
            *self.rebuild.borrow_mut() = None;
            self.member(target_ref).drop_dev();
            self.parity[j as usize].drop_intent();
        }
        res
    }

    async fn rebuild_regions_inner(
        &self,
        target_ref: DiskRef,
        parity_slot: u32,
        regions: &[u64],
    ) -> Result<(), ArrayError> {
        let g = self.layout.granule_size();
        let gpr = self.layout.granules_per_region();
        let total = self.parity_cover.div_ceil(g);
        let target = self.member(target_ref);
        let target_idx = self.data.len() + parity_slot as usize;

        let mut sorted = regions.to_vec();
        sorted.sort_unstable();
        sorted.dedup();

        let mut bufs = RebuildBufs::new(self.data.len() + self.parity.len(), g as usize);
        for r in sorted {
            let start_g = r.saturating_mul(gpr);
            let end_g = start_g.saturating_add(gpr).min(total);
            for granule in start_g..end_g {
                let gstart = self.layout.granule_start(granule);
                let _guard = self.locks.lock(granule..granule + 1).await;
                if target.health() != DiskHealth::Rebuilding {
                    *self.rebuild.borrow_mut() = None;
                    return Err(ArrayError::Dev(DevError::Dead));
                }
                self.reconstruct_missing_into(granule, &mut bufs.members, &mut bufs.is_present)
                    .await?;
                if target.health() != DiskHealth::Rebuilding {
                    *self.rebuild.borrow_mut() = None;
                    return Err(ArrayError::Dev(DevError::Dead));
                }
                if bufs.is_present[target_idx] {
                    return Err(ArrayError::Geometry("rebuild target not missing"));
                }
                let write_len = (self.parity_cover - gstart).min(g) as usize;
                let content = &mut bufs.members[target_idx];
                content.set_len(write_len);
                target.write_at(gstart, content).await?;
            }
        }
        target.flush().await?;
        if target.health() != DiskHealth::Rebuilding {
            *self.rebuild.borrow_mut() = None;
            return Err(ArrayError::Dev(DevError::Dead));
        }
        Ok(())
    }
}
