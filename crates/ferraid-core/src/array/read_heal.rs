//! Guest read, parity-backed sector self-healing, and degraded reconstruction
//! read paths for [`ArrayCore`].

use crate::blockdev::{AlignedBuf, BlockDev, DevError, MaybeFilled, ScratchPool};
use crate::disk::data::HealthyData;

use super::{ArrayCore, ArrayError, VdevIdx};

impl<D: BlockDev> ArrayCore<D> {
    /// Read `buf.len()` bytes at `off` on vdev. Healthy reads are plain
    /// passthrough (no lock: readers never affect parity consistency, and
    /// with no hashes there is no data-landed/hash-not-yet-updated window to
    /// protect against). On a fatal read error on a healthy disk, attempts
    /// parity-backed sector self-healing (reconstruct, rewrite, flush, verify
    /// read) under the stripe lock before failing the disk. Unhealthy vdevs
    /// are served by reconstruction.
    pub async fn read<'b>(
        &self,
        vdev: usize,
        off: u64,
        buf: &'b mut MaybeFilled,
    ) -> Result<&'b AlignedBuf, ArrayError> {
        let len = buf.len();
        buf.reset_unfilled(len);
        let vdev = self.check_request(vdev, off, len)?;
        self.data[vdev].note_guest_read(len as u64);

        let Some(lease) = self.data[vdev].as_healthy() else {
            return Box::pin(self.degraded_read(vdev, off, buf)).await;
        };

        match lease.read_no_fail(off, buf).await {
            Ok(()) => Ok(buf.as_filled().expect("read_no_fail returned Ok")),
            Err(e) if e.is_fatal() => {
                Box::pin(self.heal_or_degraded_read(vdev, lease, off, buf, e)).await
            }
            Err(e) => Err(e.into()),
        }
    }

    /// Attempt parity-backed sector self-healing after a fatal read error on a
    /// healthy data disk. Reconstructs `[off, off + len)` from surviving disks
    /// and parity under the stripe lock, rewrites `buf`, flushes, and performs
    /// a verify read. Only marks `vdev` `Failed` if reconstruction cannot cover
    /// it or if the rewrite/flush/verify-read/equality check fails — and when
    /// reconstruction succeeded, still returns the reconstructed bytes.
    async fn heal_or_degraded_read<'b>(
        &self,
        vdev: VdevIdx,
        lease: HealthyData<'_, D>,
        off: u64,
        buf: &'b mut MaybeFilled,
        orig_err: DevError,
    ) -> Result<&'b AlignedBuf, ArrayError> {
        let end = off + buf.len() as u64;
        let _guard = self.locks.lock(self.lock_range(off, end)).await;
        if !lease.is_valid() {
            return self.degraded_read_locked(vdev, off, buf).await;
        }
        self.heal_vdev_locked(vdev, lease, off, buf, orig_err).await
    }

    async fn heal_vdev_locked<'b>(
        &self,
        vdev: VdevIdx,
        lease: HealthyData<'_, D>,
        off: u64,
        buf: &'b mut MaybeFilled,
        orig_err: DevError,
    ) -> Result<&'b AlignedBuf, ArrayError> {
        let filled = match self
            .reconstruct_vdev_range_into(vdev, off, buf, Some(vdev))
            .await
        {
            Ok(filled) => filled,
            Err(e) => {
                // Keep `vdev` healthy if reconstruction only hit a transient
                // survivor error so a retry can still heal; otherwise fail `vdev`
                // on its original fatal read error.
                if !matches!(&e, ArrayError::Dev(de) if !de.is_fatal()) {
                    lease.mark_failed_if_valid(&orig_err);
                }
                return Err(e);
            }
        };
        self.data[vdev].note_degraded_read();

        // In `--read-only` mode, never write to any member (backing fds may be
        // `O_RDONLY` and pre-crash parity may be dirty/unrecovered): fail the
        // disk with its original fatal read error and return the reconstructed
        // bytes with zero device writes.
        if self.read_only.get() {
            lease.mark_failed_if_valid(&orig_err);
            return Ok(filled);
        }

        // IdleClearGate is unnecessary here: under RangeLockTable, the bytes
        // being rewritten are identical to what parity already encodes.
        if lease.is_valid() {
            let mut verify_buf = ScratchPool::take_pooled(&self.scratch, filled.len());
            let healed = match lease.write(off, filled).await {
                Ok(()) => match lease.flush().await {
                    Ok(()) => match lease.read_no_fail(off, &mut verify_buf).await {
                        Ok(()) => {
                            verify_buf
                                .as_filled()
                                .expect("read_no_fail returned Ok")
                                .as_slice()
                                == filled.as_slice()
                        }
                        Err(_) => false,
                    },
                    Err(_) => false,
                },
                Err(_) => false,
            };
            if healed {
                log::info!(
                    "self-healed bad sector on {:?} at off={off} len={}",
                    self.data[vdev].id(),
                    filled.len()
                );
            } else {
                lease.mark_failed_if_valid(&orig_err);
            }
        }
        Ok(filled)
    }

    /// Serve a read on an unhealthy vdev by reconstruction. Takes the stripe
    /// lock: reconstruction reads survivors + parity, and must not interleave
    /// with a concurrent write's data-landed/parity-not-yet-landed window.
    async fn degraded_read<'b>(
        &self,
        vdev: VdevIdx,
        off: u64,
        buf: &'b mut MaybeFilled,
    ) -> Result<&'b AlignedBuf, ArrayError> {
        let end = off + buf.len() as u64;
        let _guard = self.locks.lock(self.lock_range(off, end)).await;
        self.degraded_read_locked(vdev, off, buf).await
    }

    /// Degraded read body; the caller holds the stripe lock for the range.
    async fn degraded_read_locked<'b>(
        &self,
        vdev: VdevIdx,
        off: u64,
        buf: &'b mut MaybeFilled,
    ) -> Result<&'b AlignedBuf, ArrayError> {
        if let Some(lease) = self.data[vdev].as_healthy() {
            match lease.read_no_fail(off, buf).await {
                Ok(()) => return Ok(buf.as_filled().expect("read_no_fail returned Ok")),
                Err(e) if e.is_fatal() && lease.is_valid() => {
                    return self.heal_vdev_locked(vdev, lease, off, buf, e).await;
                }
                Err(e) if e.is_fatal() => {}
                Err(e) => return Err(e.into()),
            }
        }
        self.data[vdev].note_degraded_read();
        self.reconstruct_vdev_range_into(vdev, off, buf, None).await
    }
}
