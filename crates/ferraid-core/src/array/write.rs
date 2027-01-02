//! Guest write orchestration for [`ArrayCore`]: healthy RMW writes
//! (data-first) and degraded/rebuilding reconstruct-writes (parity-first),
//! including transient parity rollback.
//!
//! `write_healthy_locked` and `degraded_write_locked` are deliberately kept
//! distinct: on a healthy target write, the healthy data disk is ground truth
//! and a fatal parity write error MUST degrade the dying parity disk and
//! return `Ok(())` even when remaining healthy parities drop below
//! `missing_data_count()` (unlike a degraded write to a missing data disk,
//! which requires `wrote_healthy >= missing_data_count()` so the write lands
//! durably on covering parity).

use crate::blockdev::{
    AlignedBuf, BlockDev, DevError, MaybeFilled, PooledBuf, parity_update_in_place,
};
use crate::disk::WritableParity;
use crate::disk::data::HealthyData;
use crate::disk::shard::{ShardKind, ShardMeta, ShardSlot, SlotId};
use crate::layout::RegionRange;
use crate::parity::{MAX_PARITY, Parities};
use crate::sync::join::{join2, opt_future};

use super::flush_proof::DirtyRegionsProof;
use super::reconstruct::ParityMask;
use super::{ArrayCore, ArrayError, VdevIdx, join_parity_mut, join_parity_opt};

/// RAII guard stamping `regions` on every exit path from a write (dropped
/// strictly BEFORE the stripe lock and `IdleClearGate` write guard).
///
/// Stores the zero-sized [`DirtyRegionsProof<'lock>`] directly so dropck
/// statically enforces `_stamp_guard` drops before `guard` and `write_gate`,
/// and even code inside `write.rs` cannot construct it without durable dirty
/// marks.
pub(super) struct WriteStampGuard<'a, 'lock, D: BlockDev> {
    core: &'a ArrayCore<D>,
    regions: RegionRange,
    _proof: DirtyRegionsProof<'lock>,
}

impl<D: BlockDev> Drop for WriteStampGuard<'_, '_, D> {
    fn drop(&mut self) {
        self.core.stamp_regions(self.regions);
    }
}

impl<D: BlockDev> ArrayCore<D> {
    /// Stamp `regions` immediately on entry and again on drop (strictly
    /// before `guard` releases the stripe lock and `write_gate` releases the
    /// clear gate), requiring proof that `regions` are durably marked dirty.
    pub(super) fn enter_stamped_write<'a, 'lock>(
        &'a self,
        regions: RegionRange,
        proof: DirtyRegionsProof<'lock>,
    ) -> WriteStampGuard<'a, 'lock, D> {
        self.stamp_regions(regions);
        WriteStampGuard {
            core: self,
            regions,
            _proof: proof,
        }
    }
}

/// Outcome of the healthy RMW path ([`ArrayCore::write_healthy_locked`]).
///
/// Returning [`Self::FailoverToDegraded`] drops all healthy-path scratch
/// buffers and `WriteStampGuard` by lexical scope before [`ArrayCore::write`]
/// invokes [`ArrayCore::degraded_write_locked`].
enum HealthyWriteOutcome {
    Committed,
    FailoverToDegraded,
}

/// Pooled stripe-scoped shard slot used by RMW and degraded writes.
type PooledShardSlot<'a> = ShardSlot<PooledBuf<'a, ShardMeta>>;
type ActiveParity<'a, D> = [Option<(WritableParity<'a, D>, PooledShardSlot<'a>)>; MAX_PARITY];
type ParityWriteTargets<'a, D> =
    [Option<(WritableParity<'a, D>, &'a PooledShardSlot<'a>)>; MAX_PARITY];

/// Classified result of a concurrent parity write fan-out.
struct ParityWriteBatch {
    wrote: [bool; MAX_PARITY],
    wrote_healthy: usize,
    first_transient_err: Option<DevError>,
}

/// Mark every still-valid parity lease in `leases` matching `predicate(slot)`
/// as `Failed` with `err`.
fn fail_parity_leases<D: BlockDev>(
    leases: &[Option<WritableParity<'_, D>>; MAX_PARITY],
    err: &DevError,
    mut predicate: impl FnMut(usize) -> bool,
) {
    for (k, slot) in leases.iter().enumerate() {
        if predicate(k)
            && let Some(p_lease) = slot
        {
            p_lease.mark_failed_if_valid(err);
        }
    }
}

impl<D: BlockDev> ArrayCore<D> {
    /// Write `data.len()` bytes at `off` on vdev, maintaining parity.
    ///
    /// - Healthy `vdev`: RMW over `[off, off + len)` (data written strictly
    ///   first, then parity). If a fatal read or write error fails `vdev` and
    ///   healthy parity still covers all missing data disks, seamlessly fails
    ///   over to degraded reconstruct-write within the same request.
    /// - Non-healthy `vdev` (`Failed`, `Absent`, or `Rebuilding`): unified
    ///   reconstruct-write whenever `missing_data <= num_healthy_parity`
    ///   (parity written first; if `Rebuilding`, spare written only after
    ///   parity succeeds).
    ///
    /// Returns when writes have completed (accepted, not durable — see `flush`).
    pub async fn write(&self, vdev: usize, off: u64, data: &AlignedBuf) -> Result<(), ArrayError> {
        let vdev = self.check_request(vdev, off, data.len())?;
        let disk = &self.data[vdev];
        let len = data.len();
        if !disk.healthy() && !self.can_cover_missing_data() {
            return Err(ArrayError::Dev(DevError::Dead));
        }
        disk.note_guest_write(len as u64);
        let end = off + len as u64;

        let regions = self.layout.region_range(off, end);
        // Wait until no `clear_idle` is actively clearing any covered region
        // and atomically register `in_flight_writes[r]` via RAII guard BEFORE
        // `mark_regions_dirty`. Acquired before `self.locks` so a writer
        // waiting on an intent-log clear does not hold stripe locks, and
        // dropped AFTER `WriteStampGuard` so `write_gen += 1` always precedes
        // decrementing `in_flight_writes[r]`.
        let write_gate = self.idle_clear_gate.enter_write(regions).await;

        let guard = self.locks.lock(self.lock_range(off, end)).await;

        // Re-check after waiting on clear gate / stripe lock: if non-healthy
        // and parity cannot cover missing data, reject before dirtying regions.
        if !disk.healthy() && !self.can_cover_missing_data() {
            return Err(ArrayError::Dev(DevError::Dead));
        }

        // Write-hole protection: the covered regions must be durably marked
        // dirty on every writable parity member's own log BEFORE any
        // data/parity write below lands (already-durable regions cost no IO).
        // CANARY: the feature deliberately opens the write hole so the fuzz
        // harness can prove it detects one. Never ships enabled.
        #[cfg(not(feature = "canary-skip-intent"))]
        let dirty_proof = self
            .mark_regions_dirty(&write_gate, &guard, regions)
            .await?;
        #[cfg(feature = "canary-skip-intent")]
        let dirty_proof = self.canary_skip_mark_regions_dirty(&write_gate, &guard);

        // Acquire a generation-stamped `Healthy` capability lease; if `vdev`
        // is `Failed`, `Absent`, or `Rebuilding` (or fails fatally mid-RMW
        // while healthy parity still covers missing data), run unified
        // reconstruct-write after releasing all healthy-path buffers/guards.
        let healthy_outcome = match disk.as_healthy() {
            Some(data_lease) => {
                self.write_healthy_locked(vdev, data_lease, off, data, regions, dirty_proof)
                    .await?
            }
            None => HealthyWriteOutcome::FailoverToDegraded,
        };
        match healthy_outcome {
            HealthyWriteOutcome::Committed => Ok(()),
            HealthyWriteOutcome::FailoverToDegraded => {
                Box::pin(self.degraded_write_locked(vdev, off, data, regions, dirty_proof)).await
            }
        }
    }

    /// Write prepared parity buffers concurrently across every still-valid
    /// parity lease, classifying results identically for healthy RMW and
    /// degraded reconstruct-writes.
    ///
    /// Fatal parity errors have already self-marked the slot `Failed` and are
    /// skipped here; the first non-fatal (transient) error is returned in slot
    /// index order after all in-flight parity writes finish draining.
    async fn write_parities_concurrently<'a>(
        &'a self,
        off: u64,
        targets: ParityWriteTargets<'a, D>,
    ) -> ParityWriteBatch {
        let parity_write_res = join_parity_opt(self.parity.len(), |j| {
            targets[j]
                .filter(|(p_lease, _)| p_lease.is_valid())
                .map(|(p_lease, slot)| p_lease.write_encoded(off, slot))
        })
        .await;

        let mut wrote = [false; MAX_PARITY];
        let mut wrote_healthy = 0usize;
        let mut first_transient_err: Option<DevError> = None;
        for (j, res) in parity_write_res.into_iter().enumerate() {
            match res {
                None => {}
                Some(Ok(())) => {
                    wrote[j] = true;
                    if self.parity[j].healthy() {
                        wrote_healthy += 1;
                    }
                }
                Some(Err(e)) if e.is_fatal() => {}
                Some(Err(e)) => {
                    first_transient_err.get_or_insert(e);
                }
            }
        }
        ParityWriteBatch {
            wrote,
            wrote_healthy,
            first_transient_err,
        }
    }

    /// Healthy RMW write path under held `write_gate`, stripe lock `guard`,
    /// and durable dirty intent marks (`dirty_proof`).
    ///
    /// Writes new data strictly first, then concurrent new parity writes. A
    /// fatal parity error degrades that parity disk and returns
    /// [`HealthyWriteOutcome::Committed`] (the healthy data disk is ground
    /// truth). A fatal data read/write error or mid-read lease invalidation
    /// returns [`HealthyWriteOutcome::FailoverToDegraded`] when healthy parity
    /// still covers all missing data disks.
    async fn write_healthy_locked(
        &self,
        vdev: VdevIdx,
        data_lease: HealthyData<'_, D>,
        off: u64,
        data: &AlignedBuf,
        regions: RegionRange,
        dirty_proof: DirtyRegionsProof<'_>,
    ) -> Result<HealthyWriteOutcome, ArrayError> {
        let disk = &self.data[vdev];
        let len = data.len();

        // Concurrently read old data and old parity over the exact write range
        // (strictly drain-all, zero heap allocations). Failed/non-writable
        // parity slots stay `None` and are never read, written, or rolled back.
        // Scratch buffers come from the recycle pool via RAII `PooledBuf`;
        // full reads overwrite any reused contents.
        let mut old_data = ShardSlot::new_data(disk.slot(), PooledBuf::take(&self.scratch, len));
        let mut active_parity: ActiveParity<'_, D> = [const { None }; MAX_PARITY];
        for (j, p) in self.parity.iter().enumerate() {
            if let Some(p_lease) = p.as_writable() {
                let buf =
                    ShardSlot::new_parity(p_lease.kind(), PooledBuf::take(&self.scratch, len));
                active_parity[j] = Some((p_lease, buf));
            }
        }
        let (data_read_res, parity_read_res) = join2(
            old_data.read_data(data_lease, off, len),
            join_parity_mut(&mut active_parity[..self.parity.len()], |_, slot| {
                slot.as_mut()
                    .map(|(p_lease, buf)| buf.read_parity(*p_lease, off, len))
            }),
        )
        .await;
        // Check data read first (a fatal error self-marked the data disk Failed).
        // If fatal and healthy parity still covers all missing data disks,
        // seamlessly fail over to degraded reconstruct-write in this request.
        if let Err(e) = data_read_res {
            if e.is_fatal() && self.can_cover_missing_data() {
                return Ok(HealthyWriteOutcome::FailoverToDegraded);
            }
            return Err(e.into());
        }
        let mut parity_read_err: Option<ArrayError> = None;
        for (j, res) in parity_read_res.into_iter().enumerate() {
            match res {
                None | Some(Ok(())) => {}
                Some(Err(e)) if e.is_fatal() => {
                    // Already self-marked Failed; drop lease and recycle buffer.
                    active_parity[j] = None;
                }
                Some(Err(e)) => {
                    active_parity[j] = None;
                    parity_read_err.get_or_insert_with(|| e.into());
                }
            }
        }
        if let Some(e) = parity_read_err {
            return Err(e);
        }

        // Re-verify the data lease before computing deltas or issuing any
        // write: if it died or was replaced while reading parity, fail over to
        // degraded reconstruct-write when covered, else abort cleanly.
        if !data_lease.is_valid() {
            if self.can_cover_missing_data() {
                return Ok(HealthyWriteOutcome::FailoverToDegraded);
            }
            return Err(ArrayError::Dev(DevError::Dead));
        }

        // Fold `old ^ new` directly into every leased writable parity buffer
        // in one register-fused pass without mutating `old_data` (preserving
        // it intact for cold rollback if a parity write fails transiently).
        let old = old_data
            .survivor_buf(SlotId::Data(disk.slot()), off, len)
            .expect("data read succeeded");
        let mut parity_targets: Parities<Option<(&mut MaybeFilled<ShardMeta>, ShardMeta)>> =
            Parities::default();
        for (p_lease, p_slot) in active_parity.iter_mut().flatten() {
            parity_targets[p_lease.kind()] = Some(p_slot.into_parity_update_target(
                p_lease.kind(),
                off,
                len,
                ShardKind::Survivor,
                ShardKind::Encoded,
            ));
        }
        parity_update_in_place(
            &self.code,
            disk.slot(),
            old.as_slice(),
            data.as_slice(),
            parity_targets,
        )?;
        // Stamp regions BEFORE issuing `data_lease.write` and again on every
        // exit path (via `_stamp_guard`, whose `DirtyRegionsProof` enforces
        // drop before `guard` releases the stripe lock and strictly before
        // `write_gate`): guarantees `clear_idle` never clears a region whose
        // write overlapped or followed its flush, even on transient errors or
        // when `dwell_ticks == 0`.
        let _stamp_guard = self.enter_stamped_write(regions, dirty_proof);

        // Write new data STRICTLY FIRST, then concurrent new parity writes
        // (exact range). On a FATAL data write failure the disk self-marks
        // Failed before any parity is written; if healthy parity still covers
        // all missing data disks, seamlessly fail over to reconstruct-write
        // within the same request (zero -EIO to the guest). A transient data
        // error never fails over and propagates before parity is touched.
        // A FATAL parity write failure only degrades redundancy — the write
        // still succeeds.
        // CANARY: swallow the data-write error (treat a failed write as
        // acked). Only reachable when a write actually errors, so the fuzz
        // harness can only trip it via the fault-injection phase — proving
        // that coverage catches a bug the crash-only phases cannot. Never
        // ships enabled.
        #[cfg(not(feature = "canary-ignore-write-error"))]
        if let Err(e) = data_lease.write(off, data).await {
            if e.is_fatal() && self.can_cover_missing_data() {
                return Ok(HealthyWriteOutcome::FailoverToDegraded);
            }
            return Err(e.into());
        }
        #[cfg(feature = "canary-ignore-write-error")]
        let _ = data_lease.write(off, data).await;

        let mut targets: ParityWriteTargets<'_, D> = [const { None }; MAX_PARITY];
        for (j, slot) in active_parity.iter().enumerate() {
            if let Some((p_lease, p_slot)) = slot {
                targets[j] = Some((*p_lease, p_slot));
            }
        }
        let batch = self.write_parities_concurrently(off, targets).await;
        if let Some(e) = batch.first_transient_err {
            return Box::pin(self.rollback_healthy_write(
                vdev,
                data_lease,
                off,
                data,
                regions,
                old_data,
                active_parity,
                batch.wrote,
                e,
            ))
            .await;
        }
        // `old_data` and `active_parity` return to `self.scratch` automatically via `PooledBuf::drop`.

        Ok(HealthyWriteOutcome::Committed)
    }

    /// Cold rollback path after a transient parity write error on a healthy
    /// RMW write. Kept out-of-line and boxed so healthy writes do not carry
    /// rollback `join2`/`join_parity_opt` state in their async frame.
    #[allow(clippy::too_many_arguments)]
    async fn rollback_healthy_write<'a>(
        &'a self,
        vdev: VdevIdx,
        data_lease: HealthyData<'a, D>,
        off: u64,
        data: &AlignedBuf,
        regions: RegionRange,
        orig_data: PooledShardSlot<'a>,
        mut active_parity: ActiveParity<'a, D>,
        wrote: [bool; MAX_PARITY],
        err: DevError,
    ) -> Result<HealthyWriteOutcome, ArrayError> {
        let disk = &self.data[vdev];
        let len = data.len();
        // Data write and EVERY parity slot `k in 0..MAX_PARITY` where
        // `wrote[k]` is true landed, while at least one parity write failed
        // transiently. Because parity writes ran concurrently, a higher-index
        // parity (e.g. `k = 1`) may have succeeded even when `k = 0` failed
        // transiently — so iterate ALL `k in 0..MAX_PARITY` (never `..failed_j`),
        // roll back data + every written parity concurrently (drain-all!) under
        // the held stripe lock, and pin `regions` in `parity_unsettled` so
        // `clear_idle` preserves dirty bits across crashes if rollback itself
        // hits a fault.
        let orig = orig_data
            .survivor_buf(SlotId::Data(disk.slot()), off, len)
            .expect("orig_data filled");
        let mut parity_targets: Parities<Option<(&mut MaybeFilled<ShardMeta>, ShardMeta)>> =
            Parities::default();
        for (k, slot) in active_parity.iter_mut().enumerate() {
            if wrote[k]
                && let Some((p_lease, p_slot)) = slot
            {
                parity_targets[p_lease.kind()] = Some(p_slot.into_parity_update_target(
                    p_lease.kind(),
                    off,
                    len,
                    ShardKind::Encoded,
                    ShardKind::Survivor,
                ));
            }
        }
        let rb_update_res = parity_update_in_place(
            &self.code,
            disk.slot(),
            data.as_slice(),
            orig.as_slice(),
            parity_targets,
        );
        debug_assert_eq!(rb_update_res, Ok(()));
        let parity_rb_ok = rb_update_res.is_ok();
        if !parity_rb_ok {
            log::error!("healthy write rollback parity update failed: {rb_update_res:?}");
            for (k, slot) in active_parity.iter().enumerate() {
                if wrote[k]
                    && let Some((p_lease, _)) = slot
                {
                    p_lease.mark_failed_if_valid(&DevError::Dead);
                }
            }
        }

        let (data_rb_res, parity_rb_res) = join2(
            opt_future(
                data_lease
                    .is_valid()
                    .then(|| data_lease.write_survivor(off, &orig_data)),
            ),
            join_parity_opt(self.parity.len(), |k| {
                if !wrote[k] || !parity_rb_ok {
                    return None;
                }
                active_parity[k]
                    .as_ref()
                    .filter(|(p_lease, _)| p_lease.is_valid())
                    .map(|(p_lease, p_slot)| p_lease.write_survivor(off, p_slot))
            }),
        )
        .await;
        if let Some(Err(de)) = data_rb_res {
            // Fatal errors already self-marked `disk` Failed; transient
            // rollback errors leave `disk` out of sync with parity, so fail
            // it explicitly to prevent silent degraded-read / RMW corruption.
            data_lease.mark_failed_if_valid(&de);
        }
        for (k, res) in parity_rb_res.into_iter().enumerate() {
            if let Some(Err(pe)) = res
                && let Some((p_lease, _)) = &active_parity[k]
            {
                p_lease.mark_failed_if_valid(&pe);
            }
        }
        self.dirty.borrow_mut().pin_unsettled_range(regions);
        Err(err.into())
    }

    /// Roll back every parity slot in `wrote_parity` to the old parity encoded
    /// from `member_slots[..n]`, failing any parity slot whose rollback write
    /// errors (fatal or transient) so surviving parities never diverge online.
    async fn rollback_degraded_parities(
        &self,
        off: u64,
        span: usize,
        member_slots: &mut [PooledShardSlot<'_>],
        writable_leases: &[Option<WritableParity<'_, D>>; MAX_PARITY],
        wrote_parity: &[bool; MAX_PARITY],
    ) {
        let n = self.data.len();
        let (data_slots, parity_slots) = member_slots.split_at_mut(n);
        if self
            .encode_parity_with_override(off, span, data_slots, None, parity_slots)
            .is_err()
        {
            fail_parity_leases(writable_leases, &DevError::Dead, |k| wrote_parity[k]);
            return;
        }
        let parity_rb_res = join_parity_opt(self.parity.len(), |k| {
            if !wrote_parity[k] {
                return None;
            }
            writable_leases[k]
                .filter(|p_lease| p_lease.is_valid())
                .map(|p_lease| p_lease.write_encoded(off, &parity_slots[k]))
        })
        .await;
        for (k, res) in parity_rb_res.into_iter().enumerate() {
            if let Some(Err(pe)) = res
                && let Some(p_lease) = &writable_leases[k]
            {
                p_lease.mark_failed_if_valid(&pe);
            }
        }
    }

    /// Unified reconstruct-write for a non-`Healthy` (`Failed`, `Absent`, or
    /// `Rebuilding`) target `vdev`. Caller holds `write_gate`, stripe lock
    /// `guard`, and has already durably marked `regions` dirty (`dirty_proof`).
    ///
    /// - `missing == 1`: reads `N - 1` healthy data disks (`read_zero_extended`)
    ///   over `[off, off + len)` (zero parity reads), plugs `data` at `vdev`,
    ///   encodes parities, writes all writable parities.
    /// - `missing >= 2`: reads `N - missing` healthy data disks + `missing`
    ///   healthy parities, reconstructs the old data shards via `solve`, plugs
    ///   `data` at `vdev`, encodes parities,
    ///   writes all writable parities (rolling back any written parities from
    ///   the preserved old codeword on transient partial parity write error).
    /// - Parity-first ordering for `Rebuilding` `vdev`: writes parities FIRST,
    ///   and writes `data` onto the rebuilding spare only after surviving
    ///   healthy parity writes succeed (calling `mark_failed_if_valid` if the
    ///   post-parity spare write fails even transiently).
    async fn degraded_write_locked(
        &self,
        vdev: VdevIdx,
        off: u64,
        data: &AlignedBuf,
        regions: RegionRange,
        dirty_proof: DirtyRegionsProof<'_>,
    ) -> Result<(), ArrayError> {
        if !self.can_cover_missing_data() {
            return Err(ArrayError::Dev(DevError::Dead));
        }
        let len = data.len();
        let n = self.data.len();
        let p = self.parity.len();

        // Capture a generation-pinned `WritableData` lease if `vdev` is
        // `Rebuilding` (returns `None` for `Failed` / `Absent`; preserved if
        // `data_rebuild_step` concurrently promotes `Rebuilding -> Healthy`).
        let spare_lease = self.data[vdev].as_writable();

        let mut member_slots = self.take_pooled_member_slots(len);
        let reconstructed_count = self
            .reconstruct_span_into(
                off,
                len,
                ParityMask::NONE,
                Some(vdev),
                Some(vdev),
                &mut member_slots,
            )
            .await?;

        if !self.can_cover_missing_data() {
            return Err(ArrayError::Dev(DevError::Dead));
        }

        {
            let (data_slots, parity_slots) = member_slots.split_at_mut(n);
            self.encode_parity_with_override(
                off,
                len,
                data_slots,
                Some((vdev, data.as_slice())),
                parity_slots,
            )?;
        }

        // Stamp regions BEFORE issuing parity writes and again on every exit
        // path (before `guard` and `write_gate` drop).
        let _stamp_guard = self.enter_stamped_write(regions, dirty_proof);

        let mut writable_leases: [Option<WritableParity<'_, D>>; MAX_PARITY] =
            [const { None }; MAX_PARITY];
        let mut targets: ParityWriteTargets<'_, D> = [const { None }; MAX_PARITY];
        for (j, pm) in self.parity.iter().enumerate() {
            if let Some(p_lease) = pm.as_writable() {
                writable_leases[j] = Some(p_lease);
                targets[j] = Some((p_lease, &member_slots[n + j]));
            }
        }
        let batch = self.write_parities_concurrently(off, targets).await;

        if let Some(dev_err) = batch.first_transient_err {
            if batch.wrote.iter().any(|&w| w) {
                if reconstructed_count > 0 {
                    // `missing >= 2`: `member_slots[..n]` still holds the complete
                    // reconstructed old data codeword; roll back every written
                    // parity so surviving parities stay mutually consistent.
                    self.rollback_degraded_parities(
                        off,
                        len,
                        &mut member_slots,
                        &writable_leases,
                        &batch.wrote,
                    )
                    .await;
                } else {
                    // `missing == 1`: we skipped parity reads on the fast path.
                    // Try reading one unwritten strictly-Healthy parity `u`
                    // (stamping `Survivor` while other parities remain `Encoded`,
                    // which `into_parity_solve_role` treats as `Absent`) to
                    // recover `old_vdev` and roll back every written parity.
                    let mut recovered_old = false;
                    for u in 0..p {
                        if batch.wrote[u] {
                            continue;
                        }
                        let Some(u_lease) = self.parity[u].as_healthy() else {
                            continue;
                        };
                        if member_slots[n + u]
                            .read_parity(u_lease, off, len)
                            .await
                            .is_ok()
                            && self
                                .reconstruct_codeword_sync(
                                    off,
                                    len,
                                    &mut member_slots,
                                    ParityMask::NONE,
                                )
                                .is_ok()
                        {
                            recovered_old = true;
                            break;
                        }
                    }
                    if recovered_old {
                        self.rollback_degraded_parities(
                            off,
                            len,
                            &mut member_slots,
                            &writable_leases,
                            &batch.wrote,
                        )
                        .await;
                    } else if (0..p).any(|u| !batch.wrote[u] && self.parity[u].healthy()) {
                        // Healthy parities are split between NEW (`batch.wrote`)
                        // and OLD (unwritten healthy parity `u` whose read failed):
                        // fail every written parity so surviving healthy parity
                        // stays consistent with OLD (and any `Rebuilding` `vdev`).
                        fail_parity_leases(&writable_leases, &dev_err, |k| batch.wrote[k]);
                    } else {
                        // Every surviving Healthy parity holds NEW (only a
                        // Rebuilding parity failed transiently, or the unwritten
                        // Healthy parity failed fatally during rollback read):
                        // fail every unwritten writable parity AND fail any
                        // unwritten `Rebuilding` `vdev` spare so it cannot later
                        // promote stale OLD bytes against NEW parity.
                        fail_parity_leases(&writable_leases, &dev_err, |j| !batch.wrote[j]);
                        if let Some(spare) = &spare_lease {
                            spare.mark_failed_if_valid(&dev_err);
                        }
                    }
                }
            }
            self.dirty.borrow_mut().pin_unsettled_range(regions);
            return Err(dev_err.into());
        }

        if batch.wrote_healthy < self.missing_data_count() {
            if batch.wrote.iter().any(|&w| w) {
                if reconstructed_count > 0 {
                    self.rollback_degraded_parities(
                        off,
                        len,
                        &mut member_slots,
                        &writable_leases,
                        &batch.wrote,
                    )
                    .await;
                } else {
                    fail_parity_leases(&writable_leases, &DevError::Dead, |k| batch.wrote[k]);
                }
            }
            self.dirty.borrow_mut().pin_unsettled_range(regions);
            return Err(ArrayError::Dev(DevError::Dead));
        }

        // Parity-first ordering for `Rebuilding` `vdev`: only mirror `data` to
        // the spare AFTER surviving parity writes succeed. Any error (even
        // transient) fails the spare so it can never silently diverge from
        // parity; the write still succeeds because parity holds `data`.
        if let Some(spare_lease) = spare_lease
            && spare_lease.is_valid()
            && let Err(e) = spare_lease.write(off, data).await
        {
            spare_lease.mark_failed_if_valid(&e);
        }

        Ok(())
    }
}
