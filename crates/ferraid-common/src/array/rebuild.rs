//! Rebuild: swap a fresh device in for a Failed member and refill it from the
//! survivors, one bounded `rebuild_step` at a time. `replace_disk` (which
//! starts the rebuild) lives here too. State is RAM-only (`ArrayCore::rebuild`):
//! a crash mid-rebuild restarts from zero.

use crate::blockdev::BlockDev;
use crate::disk_ref::DiskRef;
use crate::intent::IntentLog;

use super::{ArrayCore, ArrayError, DiskHealth};

/// Progress of an in-flight rebuild.
#[derive(Debug, Clone, Copy)]
pub struct RebuildProgress {
    pub target: DiskRef,
    pub cursor_granule: u64,
    pub total_granules: u64,
    pub done: bool,
}

#[derive(Clone, Copy)]
pub(super) struct RebuildState {
    target: DiskRef,
    cursor: u64,
    total: u64,
}

impl<D: BlockDev, M: BlockDev> ArrayCore<D, M> {
    /// Swap a fresh device in for a Failed member and begin rebuilding.
    /// Rebuild state is in-memory only: a crash mid-rebuild requires the
    /// operator to run replace again (rebuild restarts from zero).
    ///
    /// For a PARITY member the caller must supply `new_intent`: a freshly
    /// formatted, ALL-DIRTY intent log on the spare's own tail window (the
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
        let m = self.member(disk);
        if m.health() != DiskHealth::Failed {
            return Err(ArrayError::Geometry("replace target is not failed"));
        }
        // A rebuild whose target has since gone Failed (a fatal spare error
        // self-marked it, or an admin failed it) can never finish; discard
        // the stale state so it doesn't block this replace.
        let stale = (*self.rebuild.borrow())
            .is_some_and(|st| self.member(st.target).health() == DiskHealth::Failed);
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
        match (disk, new_intent) {
            (DiskRef::Data(_), None) => {}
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
                // The member is Failed, so `mark_regions_dirty` skips it —
                // but a mark that was already mid-flight on the dying disk
                // may still hold a borrow; surface that as a retryable
                // error instead of panicking.
                if !self.parity[j as usize].replace_log(intent) {
                    return Err(ArrayError::Geometry(
                        "intent log busy (in-flight IO on the failed disk); retry",
                    ));
                }
            }
        }
        // Safe: the member is Failed, so no IO holds a borrow on its dev.
        m.replace_dev(new_dev);
        m.set_health(DiskHealth::Rebuilding);
        let total = match disk {
            DiskRef::Data(_) => m.len().div_ceil(self.layout.granule_size()),
            DiskRef::Parity(_) => self.parity_cover / self.layout.granule_size(),
        };
        *self.rebuild.borrow_mut() = Some(RebuildState {
            target: disk,
            cursor: 0,
            total,
        });
        Ok(())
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
    pub async fn rebuild_step(&self, max_granules: u64) -> Result<RebuildProgress, ArrayError> {
        let Some(st) = *self.rebuild.borrow() else {
            return Err(ArrayError::Geometry("no rebuild in progress"));
        };
        let res = self.rebuild_step_inner(st, max_granules).await;
        if res.is_err() && self.member(st.target).health() == DiskHealth::Failed {
            // The spare itself died: this rebuild can never complete.
            // Clear the state so replace can run again with a new spare.
            *self.rebuild.borrow_mut() = None;
        }
        res
    }

    async fn rebuild_step_inner(
        &self,
        mut st: RebuildState,
        max_granules: u64,
    ) -> Result<RebuildProgress, ArrayError> {
        let g = self.layout.granule_size();
        let target = self.member(st.target);

        for _ in 0..max_granules {
            if st.cursor >= st.total {
                break;
            }
            let granule = st.cursor;
            let gstart = self.layout.granule_start(granule);
            {
                let _guard = self.locks.lock(granule..granule + 1).await;
                let mut rebuilt = self.reconstruct_missing(granule).await?;
                let idx = rebuilt
                    .iter()
                    .position(|(d, _)| *d == st.target)
                    .ok_or(ArrayError::Geometry("rebuild target not missing"))?;
                let (_, mut content) = rebuilt.swap_remove(idx);

                // Write the reconstructed granule directly (no staging
                // copy), its visible length clamped to the device end for a
                // data disk's tail granule.
                let write_len = match st.target {
                    DiskRef::Data(_) => (target.len() - gstart).min(g) as usize,
                    DiskRef::Parity(_) => g as usize,
                };
                content.set_len(write_len);
                target.write_at(gstart, &content).await?;
                self.recycle_scratch(content);
                self.recycle_reconstructed(rebuilt);
            }
            st.cursor += 1;
            *self.rebuild.borrow_mut() = Some(st);
        }

        let done = st.cursor >= st.total;
        if done {
            target.flush().await?;
            target.set_health(DiskHealth::Healthy);
            *self.rebuild.borrow_mut() = None;
            log::info!(
                "rebuild of {:?} complete ({} granules)",
                st.target,
                st.total
            );
        }
        Ok(RebuildProgress {
            target: st.target,
            cursor_granule: st.cursor,
            total_granules: st.total,
            done,
        })
    }
}
