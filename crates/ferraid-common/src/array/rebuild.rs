//! Rebuild: swap a fresh device in for a Failed member and refill it from the
//! survivors, one bounded `rebuild_step` at a time. `replace_disk` /
//! `replace_disk_at_cursor` (which starts or resumes the rebuild from a
//! flushed checkpoint) live here too.

use serde::{Deserialize, Serialize};

use crate::blockdev::{BlockDev, DevError};
use crate::disk_ref::DiskRef;
use crate::intent::IntentLog;

use super::status::{OpKind, OpReport, OpUnit, Progress};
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

impl OpReport for RebuildReport {
    fn progress(&self) -> Progress {
        self.progress
    }
}

/// In-flight state: the report IS the state — steps mutate it in place, the
/// getter and each step's return value are clones of the same object. The
/// only extra field is the error baseline the report's delta derives from.
#[derive(Clone, Copy)]
pub(super) struct RebuildState {
    report: RebuildReport,
    /// `stats().read_errors` when the rebuild began, so the report carries
    /// the errors attributable to this rebuild's lifetime as a delta.
    read_errors_base: u64,
}

impl<D: BlockDev, M: BlockDev> ArrayCore<D, M> {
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
        new_intent: Option<IntentLog<M>>,
    ) -> Result<(), ArrayError> {
        self.replace_disk_at_cursor(disk, new_dev, new_intent, 0)
    }

    /// Swap a device in for a Failed/Absent member and start or resume
    /// rebuilding at `start_granule` (for resuming from a flushed
    /// `ReplacementMeta::cursor_granule` checkpoint after crash/restart).
    ///
    /// Rejects `start_granule > total` without mutating any disk state.
    /// `rebuild_step` reconstructs all granules in `start_granule..total`,
    /// flushes the target, and promotes it to `Healthy` upon completion.
    pub fn replace_disk_at_cursor(
        &self,
        disk: DiskRef,
        new_dev: D,
        new_intent: Option<IntentLog<M>>,
        start_granule: u64,
    ) -> Result<(), ArrayError> {
        let m = self.member(disk);
        // The target must be out of service: Failed (present but bad) or Absent
        // (a degraded start's vanished disk). Rebuild reconstructs onto the new
        // device either way; swapping in a real device clears the Absent state.
        if !matches!(m.health(), DiskHealth::Failed | DiskHealth::Absent) {
            return Err(ArrayError::Geometry("replace target is not failed"));
        }
        // A rebuild whose target has since gone Failed (a fatal spare error
        // self-marked it, or an admin failed it) can never finish; discard
        // the stale state so it doesn't block this replace.
        let stale = (*self.rebuild.borrow())
            .is_some_and(|st| self.member(st.report.target).health() == DiskHealth::Failed);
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
            let swapped = self.parity[j].replace_log(intent);
            debug_assert!(swapped);
        }
        m.replace_dev(new_dev);
        m.set_health(DiskHealth::Rebuilding);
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
        });
        Ok(())
    }

    /// Live snapshot of the in-flight rebuild, if one is running (equal to
    /// what the last `rebuild_step` returned, with `done == false`).
    pub fn rebuild_report(&self) -> Option<RebuildReport> {
        self.rebuild.borrow().map(|st| self.refresh(st).report)
    }

    /// Cancel an in-flight rebuild, clearing the core's rebuild state,
    /// returning the target member from `Rebuilding` back to `Failed` (without
    /// inflating `disks_failed`), and returning the partial [`RebuildReport`].
    /// Returns `None` if no rebuild is currently in progress.
    pub fn cancel_rebuild(&self) -> Option<RebuildReport> {
        let st = self.rebuild.borrow_mut().take()?;
        let st = self.refresh(st);
        let target = self.member(st.report.target);
        if target.health() == DiskHealth::Rebuilding {
            target.set_health(DiskHealth::Failed);
        }
        Some(st.report)
    }

    /// Fold the volatile error delta into the state's embedded report.
    fn refresh(&self, mut st: RebuildState) -> RebuildState {
        st.report.read_errors = self.stats().read_errors.saturating_sub(st.read_errors_base);
        st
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
    /// follows `reconstruct_missing`'s mark-and-retry policy; other errors
    /// leave the rebuild resumable.
    pub async fn rebuild_step(&self, max_granules: u64) -> Result<RebuildReport, ArrayError> {
        let Some(st) = *self.rebuild.borrow() else {
            return Err(ArrayError::Geometry("no rebuild in progress"));
        };
        let target = st.report.target;
        let res = self.rebuild_step_inner(st, max_granules).await;
        if res.is_err() && self.member(target).health() != DiskHealth::Rebuilding {
            // The spare died (or was administratively failed): this rebuild
            // can never complete. Clear the state so replace can run again.
            *self.rebuild.borrow_mut() = None;
        }
        res
    }

    async fn rebuild_step_inner(
        &self,
        mut st: RebuildState,
        max_granules: u64,
    ) -> Result<RebuildReport, ArrayError> {
        let g = self.layout.granule_size();
        let target = self.member(st.report.target);
        let total = st.report.progress.total;

        if target.health() != DiskHealth::Rebuilding {
            *self.rebuild.borrow_mut() = None;
            return Err(ArrayError::Dev(DevError::Dead));
        }

        for _ in 0..max_granules {
            if st.report.progress.cursor >= total {
                break;
            }
            let granule = st.report.progress.cursor;
            let gstart = self.layout.granule_start(granule);
            {
                let _guard = self.locks.lock(granule..granule + 1).await;
                if target.health() != DiskHealth::Rebuilding {
                    *self.rebuild.borrow_mut() = None;
                    return Err(ArrayError::Dev(DevError::Dead));
                }
                let mut rebuilt = self.reconstruct_missing(granule).await?;
                if target.health() != DiskHealth::Rebuilding {
                    self.recycle_reconstructed(rebuilt);
                    *self.rebuild.borrow_mut() = None;
                    return Err(ArrayError::Dev(DevError::Dead));
                }
                let idx = rebuilt
                    .iter()
                    .position(|(d, _)| *d == st.report.target)
                    .ok_or(ArrayError::Geometry("rebuild target not missing"))?;
                let (_, mut content) = rebuilt.swap_remove(idx);

                // Write the reconstructed granule directly (no staging
                // copy), its visible length clamped to the device end for a
                // data disk's tail granule or `parity_cover` for a parity
                // disk's partial final granule.
                let write_len = match st.report.target {
                    DiskRef::Data(_) => (target.len() - gstart).min(g) as usize,
                    DiskRef::Parity(_) => (self.parity_cover - gstart).min(g) as usize,
                };
                content.set_len(write_len);
                target.write_at(gstart, &content).await?;
                self.recycle_scratch(content);
                self.recycle_reconstructed(rebuilt);
            }
            st.report.progress.cursor += 1;
            st = self.refresh(st);
            *self.rebuild.borrow_mut() = Some(st);
        }

        st = self.refresh(st);
        st.report.progress.done = st.report.progress.cursor >= total;
        if st.report.progress.done {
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
            log::info!(
                "rebuild of {:?} complete ({total} granules)",
                st.report.target,
            );
        }
        Ok(st.report)
    }
}
