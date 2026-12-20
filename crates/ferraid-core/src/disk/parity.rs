//! A managed parity disk: a [`ManagedDisk`] (the parity-data device window)
//! plus this disk's own write-intent log.
//!
//! The write gate is [`ParityDiskManager::accepts_writes`] == not-Failed: a
//! **Rebuilding** parity disk KEEPS receiving RMW delta writes (behind the
//! rebuild cursor they keep the rebuilt region current; ahead of it they
//! scribble on garbage the rebuild overwrites anyway). This is the deliberate
//! OTHER half of the rebuild asymmetry from [`super::DataDiskManager`] — do not
//! unify them.
//!
//! The intent-log operations are exposed as a thin façade over the embedded
//! `RefCell<Option<Rc<IntentLog<IntentMeteredDev<D>>>>>`; shared
//! device/health/metric/IO methods are reached through `Deref` to the embedded
//! [`ManagedDisk`]. Every intent-log IO flows through [`IntentMeteredDev`],
//! sharing `Rc<Cell<DiskMetrics>>` with `disk` so `intent_*` counters,
//! `inflight`, `intent_errors`, `transient_errors`, and `last_error` update
//! automatically without any `RefCell` borrow across `.await`.

use std::cell::{Cell, RefCell};
use std::ops::{Deref, Range};
use std::rc::Rc;

use crate::array::DiskHealth;
use crate::bitset::Bitset;
use crate::blockdev::{AlignedBuf, BlockDev, DevError, DevResult};
use crate::disk::ManagedDisk;
use crate::disk::managed::InflightGuard;
use crate::disk::metrics::{CoreDiskError, DiskMetrics, IoOpKind};
use crate::disk_ref::DiskRef;
use crate::intent::{IntentError, IntentLog};
use crate::parity::ParityKind;

/// Zero-cost monomorphized [`BlockDev`] adapter wrapping a parity member's
/// intent-log device `D` and sharing `Rc<Cell<DiskMetrics>>` with its
/// [`ManagedDisk`]. Every `read_at`/`write_at`/`flush` updates `intent_*`
/// counters, RAII-guarded `inflight`, `intent_errors`, `transient_errors`,
/// and `last_error` (`IoOpKind::Intent*`).
pub struct IntentMeteredDev<D: BlockDev> {
    inner: D,
    metrics: Rc<Cell<DiskMetrics>>,
}

impl<D: BlockDev> IntentMeteredDev<D> {
    pub fn new(inner: D, metrics: Rc<Cell<DiskMetrics>>) -> Self {
        Self { inner, metrics }
    }

    fn bump(&self, f: impl FnOnce(&mut DiskMetrics)) {
        let mut m = self.metrics.get();
        f(&mut m);
        self.metrics.set(m);
    }

    fn record_error(&self, op: IoOpKind, offset: u64, err: &DevError) {
        let core_err = CoreDiskError::from_dev_error(op, offset, err);
        self.bump(|m| {
            m.intent_errors += 1;
            if core_err.class.is_transient() {
                m.transient_errors += 1;
            }
            m.last_error = Some(core_err);
        });
    }
}

impl<D: BlockDev> BlockDev for IntentMeteredDev<D> {
    fn len_bytes(&self) -> u64 {
        self.inner.len_bytes()
    }

    fn io_align(&self) -> u32 {
        self.inner.io_align()
    }

    async fn read_at(&self, off: u64, buf: &mut AlignedBuf) -> DevResult<()> {
        let _inflight = InflightGuard::enter(&self.metrics);
        let len = buf.len() as u64;
        self.bump(|m| {
            m.intent_reads += 1;
            m.intent_bytes = m.intent_bytes.saturating_add(len);
        });
        let res = self.inner.read_at(off, buf).await;
        if let Err(ref e) = res {
            self.record_error(IoOpKind::IntentRead, off, e);
        }
        res
    }

    async fn write_at(&self, off: u64, buf: &AlignedBuf) -> DevResult<()> {
        let _inflight = InflightGuard::enter(&self.metrics);
        let len = buf.len() as u64;
        self.bump(|m| {
            m.intent_writes += 1;
            m.intent_bytes = m.intent_bytes.saturating_add(len);
        });
        let res = self.inner.write_at(off, buf).await;
        if let Err(ref e) = res {
            self.record_error(IoOpKind::IntentWrite, off, e);
        }
        res
    }

    async fn flush(&self) -> DevResult<()> {
        let _inflight = InflightGuard::enter(&self.metrics);
        self.bump(|m| m.intent_flushes += 1);
        let res = self.inner.flush().await;
        if let Err(ref e) = res {
            self.record_error(IoOpKind::IntentFlush, 0, e);
        }
        res
    }
}

/// Where this parity disk's write-intent log physically resides.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum IntentLocation {
    /// Intent log lives in a dedicated GPT Partition 2 (`intent_part_uuid != 0`)
    /// on the parity disk itself. Fatal intent IO errors record a disk IO error
    /// and fail the parity disk.
    #[default]
    OnDisk,
    /// Intent log lives externally in a host file (`intent_part_uuid == 0`).
    /// Intent IO errors never fail the healthy parity disk; they latch
    /// `intent_degraded` instead.
    External,
}

/// Write-path failure policy when an [`IntentLocation::External`] intent log
/// encounters a device IO error (`EIO` / `ENOSPC` / `Dead`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum ExternalIntentErrorPolicy {
    /// Latch `intent_degraded = true`, treat all regions as conservatively
    /// dirty, suppress clears and clean-shutdown writes, and allow guest writes
    /// to continue updating data + parity (an unclean crash triggers a full
    /// parity resync).
    #[default]
    DegradeIntent,
    /// Latch `intent_degraded = true`, suppress clears and clean-shutdown
    /// writes, and propagate `IntentError::Dev(e)` to fail guest writes whose
    /// region is not yet durable-dirty while keeping the parity disk `Healthy`.
    FailClosed,
}

pub struct ParityDiskManager<D: BlockDev> {
    disk: ManagedDisk<D>,
    kind: ParityKind,
    /// This disk's own write-intent log, `Rc`-wrapped inside a `RefCell` so
    /// every async intent method clones the `Rc` and drops the `RefCell`
    /// borrow BEFORE `.await` — `replace_log` is therefore infallible and no
    /// borrow ever crosses a suspension point. `None` is only used for parity
    /// slots booted already `Failed` or `Absent` (avoiding IO to dead disks or
    /// stand-ins).
    intent: RefCell<Option<Rc<IntentLog<IntentMeteredDev<D>>>>>,
    intent_location: Cell<IntentLocation>,
    external_policy: Cell<ExternalIntentErrorPolicy>,
    intent_degraded: Cell<bool>,
}

impl<D: BlockDev> ParityDiskManager<D> {
    pub fn with_kind(id: DiskRef, kind: ParityKind, dev: D, intent: IntentLog<D>) -> Self {
        let disk = ManagedDisk::new(id, dev);
        let metrics = disk.shared_metrics();
        let metered = intent.map_dev(|m| IntentMeteredDev::new(m, metrics));
        Self {
            disk,
            kind,
            intent: RefCell::new(Some(Rc::new(metered))),
            intent_location: Cell::new(IntentLocation::OnDisk),
            external_policy: Cell::new(ExternalIntentErrorPolicy::DegradeIntent),
            intent_degraded: Cell::new(false),
        }
    }

    /// Construct a failed parity slot with an explicit [`ParityKind`] and NO
    /// opened intent log (used for parity members that are already `Failed` at
    /// boot — including dead drives and inert stand-ins — so boot issues zero
    /// IO to them). Starts `Failed` immediately so no IO path can touch it
    /// until replaced.
    pub fn new_failed_without_intent_with_kind(id: DiskRef, kind: ParityKind, dev: D) -> Self {
        let disk = ManagedDisk::new(id, dev);
        disk.fail();
        Self {
            disk,
            kind,
            intent: RefCell::new(None),
            intent_location: Cell::new(IntentLocation::OnDisk),
            external_policy: Cell::new(ExternalIntentErrorPolicy::DegradeIntent),
            intent_degraded: Cell::new(false),
        }
    }

    /// Construct an absent parity slot with an explicit [`ParityKind`] and NO
    /// backing device or intent log handle. Starts in [`DiskHealth::Absent`]
    /// with `failed == 1` so zero IO touches it until replaced or reattached.
    pub fn new_absent_without_intent_with_kind(
        id: DiskRef,
        kind: ParityKind,
        len: u64,
        io_align: u32,
    ) -> Self {
        Self {
            disk: ManagedDisk::new_absent(id, len, io_align),
            kind,
            intent: RefCell::new(None),
            intent_location: Cell::new(IntentLocation::OnDisk),
            external_policy: Cell::new(ExternalIntentErrorPolicy::DegradeIntent),
            intent_degraded: Cell::new(false),
        }
    }

    pub fn kind(&self) -> ParityKind {
        self.kind
    }

    /// Administratively fail this parity disk and release its intent log handle.
    pub fn fail(&self) {
        self.disk.fail();
        self.drop_intent();
    }

    /// Mark this parity disk absent and release its intent log handle.
    pub fn mark_absent(&self) {
        self.disk.mark_absent();
        self.drop_intent();
    }

    /// True if an intent log handle is currently installed on this slot.
    pub fn has_intent(&self) -> bool {
        self.intent.borrow().is_some()
    }

    /// Configure whether this parity disk's intent log resides on the parity
    /// disk itself or externally on host storage, and the external error policy.
    pub fn set_intent_location(&self, loc: IntentLocation, policy: ExternalIntentErrorPolicy) {
        self.intent_location.set(loc);
        self.external_policy.set(policy);
    }

    /// True if an [`IntentLocation::External`] intent log experienced a device
    /// IO error and latched degraded mode (all regions conservatively dirty;
    /// clears and clean-shutdown markers suppressed until [`Self::replace_log`]).
    pub fn intent_degraded(&self) -> bool {
        self.intent_degraded.get()
    }

    /// Parity delta writes are accepted while the disk is not Failed (a
    /// Rebuilding parity disk keeps taking them).
    pub fn accepts_writes(&self) -> bool {
        self.disk.writable()
    }

    // ---- intent-log façade ------------------------------------------------

    pub fn region_count(&self) -> u64 {
        self.intent
            .borrow()
            .as_ref()
            .map_or(0, |l| l.params().region_count())
    }

    pub fn was_clean_shutdown(&self) -> bool {
        if self.intent_degraded.get() {
            return false;
        }
        self.intent
            .borrow()
            .as_ref()
            .is_some_and(|l| l.was_clean_shutdown())
    }

    pub fn is_dirty(&self, region: u64) -> bool {
        if self.intent_degraded.get() {
            return region < self.region_count();
        }
        self.intent
            .borrow()
            .as_ref()
            .is_some_and(|l| l.is_dirty(region))
    }

    pub fn dirty_regions(&self) -> Vec<u64> {
        if self.intent_degraded.get() {
            return (0..self.region_count()).collect();
        }
        self.intent
            .borrow()
            .as_ref()
            .map_or_else(Vec::new, |l| l.dirty_regions())
    }

    pub fn union_dirty_into(&self, acc: &mut Bitset) {
        if self.intent_degraded.get() {
            acc.set_range(0..self.region_count());
            return;
        }
        if let Some(log) = self.intent.borrow().as_ref() {
            log.union_dirty_into(acc);
        }
    }

    /// Apply intent-location failure policy after an `IntentLog` operation.
    ///
    /// `IntentMeteredDev` has already recorded `intent_errors`,
    /// `transient_errors` (if transient), and `last_error` (`IoOpKind::Intent*`
    /// with the exact byte offset) on the shared `DiskMetrics`.
    /// - `OnDisk`: a fatal device error marks this parity disk `Failed`.
    /// - `External`: a fatal device error latches `intent_degraded = true`
    ///   WITHOUT failing the healthy parity disk (leaving `write_errors == 0`
    ///   and `failed == 0`); transient errors leave `intent_degraded`
    ///   unchanged and propagate so callers can retry.
    fn classify_intent_result(
        &self,
        res: Result<(), IntentError>,
        is_mark: bool,
    ) -> Result<(), IntentError> {
        if let Err(IntentError::Dev(e)) = &res {
            match self.intent_location.get() {
                IntentLocation::OnDisk => {
                    if e.is_fatal() {
                        self.disk.mark_failed(e);
                        self.drop_intent();
                    }
                }
                IntentLocation::External => {
                    // CANARY: erroneously propagate external intent EIO to the
                    // parity disk itself, falsely failing a healthy parity HDD.
                    // Never ships enabled.
                    #[cfg(feature = "canary-offarray-fail-parity-on-intent-eio")]
                    if e.is_fatal() {
                        self.disk.mark_failed(e);
                        self.drop_intent();
                    }

                    if !e.is_fatal() {
                        log::warn!(
                            "parity disk {:?} transient external intent log IO error ({e}); \
                             leaving intent_degraded={} (parity disk stays {:?})",
                            self.disk.id(),
                            self.intent_degraded.get(),
                            self.disk.health(),
                        );
                        return res;
                    }

                    if !self.intent_degraded.replace(true) {
                        log::warn!(
                            "parity disk {:?} external intent log IO error ({e}); \
                             latching intent_degraded (policy={:?}); parity disk stays {:?}",
                            self.disk.id(),
                            self.external_policy.get(),
                            self.disk.health(),
                        );
                    }
                    if !is_mark
                        || self.external_policy.get() == ExternalIntentErrorPolicy::DegradeIntent
                    {
                        return Ok(());
                    }
                }
            }
        }
        res
    }

    pub async fn mark_dirty(&self, regions: Range<u64>) -> Result<(), IntentError> {
        let Some(log) = self.intent.borrow().clone() else {
            return Err(IntentError::Dev(DevError::Dead));
        };
        if self.intent_degraded.get()
            && self.intent_location.get() == IntentLocation::External
            && self.external_policy.get() == ExternalIntentErrorPolicy::DegradeIntent
        {
            if regions.start < regions.end && regions.end > log.params().region_count() {
                return Err(IntentError::RegionOutOfRange {
                    region: regions.end - 1,
                });
            }
            return Ok(());
        }
        let res = log.mark_dirty(regions).await;
        self.classify_intent_result(res, true)
    }

    pub async fn clear_dirty(&self, regions: &[u64]) -> Result<(), IntentError> {
        if self.intent_degraded.get() {
            return Ok(());
        }
        let Some(log) = self.intent.borrow().clone() else {
            return Err(IntentError::Dev(DevError::Dead));
        };
        let res = log.clear_dirty(regions).await;
        self.classify_intent_result(res, false)
    }

    pub async fn set_clean_shutdown(&self) -> Result<(), IntentError> {
        if self.intent_degraded.get() {
            return Ok(());
        }
        let Some(log) = self.intent.borrow().clone() else {
            return Err(IntentError::Dev(DevError::Dead));
        };
        let res = log.set_clean_shutdown().await;
        self.classify_intent_result(res, false)
    }

    /// Swap in a fresh intent log during parity replace, wrapping it in
    /// [`IntentMeteredDev`] bound to this disk's shared metrics cell. Always
    /// succeeds because no async intent method holds a `RefCell` borrow across
    /// `.await`. Clears any latched `intent_degraded` flag.
    pub fn replace_log(&self, new: IntentLog<D>) {
        let metrics = self.disk.shared_metrics();
        let metered = new.map_dev(|m| IntentMeteredDev::new(m, metrics));
        *self.intent.borrow_mut() = Some(Rc::new(metered));
        self.intent_degraded.set(false);
    }

    /// Release any opened intent log handle so its underlying device (and OS
    /// `flock`, if any) is closed immediately once a parity disk fails.
    pub fn drop_intent(&self) {
        *self.intent.borrow_mut() = None;
    }

    pub async fn read_at(&self, off: u64, buf: &mut AlignedBuf) -> DevResult<()> {
        let res = self.disk.read_at(off, buf).await;
        if res.is_err() && self.disk.health() == DiskHealth::Failed {
            self.drop_intent();
        }
        res
    }

    pub async fn write_at(&self, off: u64, buf: &AlignedBuf) -> DevResult<()> {
        let res = self.disk.write_at(off, buf).await;
        if res.is_err() && self.disk.health() == DiskHealth::Failed {
            self.drop_intent();
        }
        res
    }

    pub async fn flush(&self) -> DevResult<()> {
        let res = self.disk.flush().await;
        if res.is_err() && self.disk.health() == DiskHealth::Failed {
            self.drop_intent();
        }
        res
    }
}

impl<D: BlockDev> Deref for ParityDiskManager<D> {
    type Target = ManagedDisk<D>;
    fn deref(&self) -> &ManagedDisk<D> {
        &self.disk
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::intent::IntentParams;
    use crate::test_support::{MemDev, block_on};

    fn make_external_parity(
        policy: ExternalIntentErrorPolicy,
    ) -> (ParityDiskManager<MemDev>, MemDev) {
        let params = IntentParams::new([0x42; 16], [0x51; 16], 16 * 1024, 64);
        let intent_dev = MemDev::new(params.device_len_required() as usize);
        let log = block_on(IntentLog::create(intent_dev.clone(), params)).unwrap();
        let parity_dev = MemDev::new(64 * 1024);
        let mgr = ParityDiskManager::with_kind(DiskRef::Parity(0), ParityKind::P, parity_dev, log);
        mgr.set_intent_location(IntentLocation::External, policy);
        (mgr, intent_dev)
    }

    #[test]
    fn external_intent_transient_eagain_does_not_degrade() {
        for policy in [
            ExternalIntentErrorPolicy::DegradeIntent,
            ExternalIntentErrorPolicy::FailClosed,
        ] {
            let (mgr, intent_dev) = make_external_parity(policy);
            let eagain = DevError::Io {
                errno: 11,
                transient: true,
            };

            intent_dev.set_fail_write(Some(eagain));
            let err = block_on(mgr.mark_dirty(0..1)).unwrap_err();
            assert_eq!(err, IntentError::Dev(eagain));
            assert!(
                !mgr.intent_degraded(),
                "transient EAGAIN must not latch intent_degraded (policy={policy:?})"
            );
            assert_eq!(mgr.health(), DiskHealth::Healthy);

            // Clearing the transient error allows normal intent operations to succeed.
            intent_dev.set_fail_write(None);
            block_on(mgr.mark_dirty(0..1)).unwrap();
            assert!(!mgr.intent_degraded());
            assert!(mgr.is_dirty(0));

            intent_dev.set_fail_write(Some(eagain));
            let err = block_on(mgr.clear_dirty(&[0])).unwrap_err();
            assert_eq!(err, IntentError::Dev(eagain));
            assert!(!mgr.intent_degraded());
            assert_eq!(mgr.health(), DiskHealth::Healthy);
        }
    }

    #[test]
    fn external_intent_fatal_eio_latches_degraded() {
        let eio = DevError::Io {
            errno: 5,
            transient: false,
        };

        // DegradeIntent: latches intent_degraded and returns Ok(()) on mark_dirty.
        let (mgr, intent_dev) = make_external_parity(ExternalIntentErrorPolicy::DegradeIntent);
        intent_dev.set_fail_write(Some(eio));
        block_on(mgr.mark_dirty(0..1)).unwrap();
        assert!(mgr.intent_degraded());
        assert_eq!(mgr.health(), DiskHealth::Healthy);

        // FailClosed: latches intent_degraded and propagates the error on mark_dirty.
        let (mgr, intent_dev) = make_external_parity(ExternalIntentErrorPolicy::FailClosed);
        intent_dev.set_fail_write(Some(eio));
        let err = block_on(mgr.mark_dirty(0..1)).unwrap_err();
        assert_eq!(err, IntentError::Dev(eio));
        assert!(mgr.intent_degraded());
        assert_eq!(mgr.health(), DiskHealth::Healthy);
    }
}
