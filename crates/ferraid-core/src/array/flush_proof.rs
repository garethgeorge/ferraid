//! Unforgeable zero-sized flush and write-intent proof tokens.
//!
//! Keeping the token types and the ONLY methods that mint them inside a private
//! submodule ensures neither sibling submodules (`write`, `clear`, `recover`,
//! `data_rebuild`, `parity_sync`, `scrub`, `verify`, `settle`) nor other
//! methods in `array` can forge a proof without actually awaiting the covering
//! device flushes or durable dirty-intent marks under held locks.

use std::marker::PhantomData;

use crate::blockdev::BlockDev;
use crate::layout::RegionRange;
use crate::sync::join::{join_opt_array, join2};
use crate::sync::range_lock::RangeGuard;

use super::dirty_tracker::RegionWriteGuard;
use super::{ArrayCore, ArrayError, DATA_IO_BATCH, MarkDirtyOutcome};

/// Zero-sized proof that every writable parity disk has completed `flush()`
/// (with the degrade-and-continue parity error policy).
#[must_use]
pub(super) struct ParityFlushedProof(());

/// Zero-sized proof that every writable data disk and every writable parity
/// disk has completed `flush()`.
#[must_use]
pub(super) struct AllWritableFlushedProof(());

/// Zero-sized proof tying durable write-intent dirty marks to held
/// [`RegionWriteGuard`] and [`RangeGuard`] leases (enforcing
/// `IdleClearGate -> RangeLockTable -> mark_dirty`).
#[must_use]
#[derive(Clone, Copy)]
pub(super) struct DirtyRegionsProof<'a>(PhantomData<&'a ()>);

const _: () = assert!(std::mem::size_of::<DirtyRegionsProof<'_>>() == 0);

impl<D: BlockDev> ArrayCore<D> {
    /// Flush every writable parity disk concurrently (degrade-and-continue
    /// on fatal parity errors) and mint a [`ParityFlushedProof`].
    ///
    /// Used by crash recovery, which never writes data disks (data disks'
    /// durable bytes are ground truth).
    pub(super) async fn flush_writable_parity(&self) -> Result<ParityFlushedProof, ArrayError> {
        self.join_writable_parity(|_, p| p.flush()).await?;
        Ok(ParityFlushedProof(()))
    }

    /// Flush every writable data disk and every writable parity disk
    /// concurrently (whole devices — no ranged barrier exists) and mint an
    /// [`AllWritableFlushedProof`]. This is the FIRST half of the
    /// settlement ordering invariant: dirty intent bits may only be cleared
    /// once the data and parity they cover are durable, so a torn clear can
    /// only ever re-run recovery (the safe direction). Preserves data-first
    /// error checking and parity degrade-and-continue semantics so one
    /// dying parity disk on `P>=2` never blocks settling survivors.
    pub(super) async fn flush_all_writable(&self) -> Result<AllWritableFlushedProof, ArrayError> {
        let data_flushes = async {
            for chunk in self.data.chunks(DATA_IO_BATCH) {
                let mut futs = [const { None }; DATA_IO_BATCH];
                for (k, d) in chunk.iter().enumerate() {
                    if d.writable() {
                        futs[k] = Some(d.flush_writable());
                    }
                }
                let results = join_opt_array(futs).await;
                for res in results.into_iter().flatten() {
                    res?;
                }
            }
            Ok::<(), ArrayError>(())
        };
        let (data_res, parity_res) =
            join2(data_flushes, self.join_writable_parity(|_, p| p.flush())).await;
        data_res?;
        parity_res?;
        Ok(AllWritableFlushedProof(()))
    }

    /// Durably mark `regions` dirty on every WRITABLE parity member's own
    /// log under held `_write_gate` and `_stripe_lock`, returning a
    /// zero-sized [`DirtyRegionsProof`] only when each mark is durable on its
    /// own disk. Fatal `OnDisk` errors or concurrent parity replacement return
    /// [`MarkDirtyOutcome::ParityFailedOrReplaced`], while fatal `External`
    /// errors latch `intent_degraded` and return
    /// [`MarkDirtyOutcome::ExternalDegraded`]; only transient errors and
    /// out-of-range regions propagate. Zero writable parity members ⇒ nothing
    /// to protect, no IO.
    pub(super) async fn mark_regions_dirty<'a>(
        &self,
        _write_gate: &'a RegionWriteGuard<'_>,
        _stripe_lock: &'a RangeGuard<'_>,
        regions: RegionRange,
    ) -> Result<DirtyRegionsProof<'a>, ArrayError> {
        debug_assert_eq!(
            _write_gate.regions(),
            regions,
            "mark_regions_dirty range must match RegionWriteGuard"
        );
        for p in self.writable_parity() {
            match p.mark_dirty(regions.as_u64_range()).await? {
                MarkDirtyOutcome::Marked
                | MarkDirtyOutcome::ParityFailedOrReplaced
                | MarkDirtyOutcome::ExternalDegraded => {}
            }
        }
        Ok(DirtyRegionsProof(PhantomData))
    }

    /// CANARY ONLY: skips durable dirty-intent marking so the fuzz harness
    /// proves it catches an opened write hole. Never ships enabled.
    #[cfg(feature = "canary-skip-intent")]
    pub(super) fn canary_skip_mark_regions_dirty<'a>(
        &self,
        _write_gate: &'a RegionWriteGuard<'_>,
        _stripe_lock: &'a RangeGuard<'_>,
    ) -> DirtyRegionsProof<'a> {
        DirtyRegionsProof(PhantomData)
    }

    /// CANARY ONLY: skips the pre-clear whole-device flush in `clear_idle`
    /// so the fuzz harness proves it catches a `clear_idle` write hole.
    /// Never ships enabled.
    #[cfg(feature = "canary-clear-idle-no-flush")]
    pub(super) fn canary_skip_all_writable_flush(&self) -> AllWritableFlushedProof {
        AllWritableFlushedProof(())
    }
}
