//! Unforgeable zero-sized flush proof tokens.
//!
//! Keeping the token types and the ONLY methods that mint them inside a private
//! submodule ensures neither sibling submodules (`recover`, `data_rebuild`,
//! `parity_sync`, `scrub`, `verify`, `settle`) nor other methods in `array`
//! can forge a proof without actually awaiting the covering device flushes.

use crate::blockdev::BlockDev;
use crate::sync::join::{join_opt_array, join2};

use super::{ArrayCore, ArrayError, DATA_IO_BATCH};

/// Zero-sized proof that every writable parity disk has completed `flush()`
/// (with the degrade-and-continue parity error policy).
#[must_use]
pub(super) struct ParityFlushedProof(());

/// Zero-sized proof that every writable data disk and every writable parity
/// disk has completed `flush()`.
#[must_use]
pub(super) struct AllWritableFlushedProof(());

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

    /// CANARY ONLY: skips the pre-clear whole-device flush in `clear_idle`
    /// so the fuzz harness proves it catches a `clear_idle` write hole.
    /// Never ships enabled.
    #[cfg(feature = "canary-clear-idle-no-flush")]
    pub(super) fn canary_skip_all_writable_flush(&self) -> AllWritableFlushedProof {
        AllWritableFlushedProof(())
    }
}
