//! A managed parity disk owning an algebraic [`ParitySlotState`] and a shared
//! `Rc<Cell<DiskMetrics>>` cell.
//!
//! The write gate is [`ParityDiskManager::accepts_writes`] == `Healthy | Rebuilding`:
//! a **Rebuilding** parity disk KEEPS receiving RMW delta writes (behind the
//! rebuild cursor they keep the rebuilt region current; ahead of it they
//! scribble on garbage the rebuild overwrites anyway). This is the deliberate
//! OTHER half of the rebuild asymmetry from [`super::DataDiskManager`] — do not
//! unify them.
//!
//! # Structural handle-drop invariant (`P1-2`, `P2-C11`)
//!
//! Backing device (`dev`) and write-intent log (`intent`) handles live ONLY
//! inside [`ParitySlotState::Healthy`] and [`ParitySlotState::Rebuilding`].
//! `ParityDiskManager` does **not** implement `Deref<Target = ManagedDisk>` and
//! exposes no raw `set_health`: every transition into `Failed` or `Absent`
//! replaces `self.state` with [`ParitySlotState::Failed`] or
//! [`ParitySlotState::Absent`], atomically dropping BOTH `dev` and `intent`
//! handles.
//!
//! `metrics: Rc<Cell<DiskMetrics>>` lives directly on `ParityDiskManager`
//! **outside** `RefCell<ParitySlotState<D>>`, so [`IntentMeteredDev`] updates
//! `intent_*` counters, `inflight`, `intent_errors`, `transient_errors`, and
//! `last_error` with zero `RefCell` borrow conflicts across `.await`.

use std::cell::{Cell, RefCell};
use std::ops::Range;
use std::rc::Rc;

use crate::array::DiskHealth;
use crate::bitset::Bitset;
use crate::blockdev::{AlignedBuf, BlockDev, DevError, DevResult};
use crate::disk::managed::InflightGuard;
use crate::disk::metrics::{CoreDiskError, DiskMetrics, IoOpKind};
use crate::disk_ref::DiskRef;
use crate::intent::{IntentError, IntentLog};
use crate::parity::ParityKind;

/// Zero-cost monomorphized [`BlockDev`] adapter wrapping a parity member's
/// intent-log device `D` and sharing `Rc<Cell<DiskMetrics>>` with its
/// [`ParityDiskManager`]. Every `read_at`/`write_at`/`flush` updates `intent_*`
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
    /// Intent log lives in a dedicated GPT intent partition
    /// (`intent_part_uuid.is_some()`) on the parity disk itself. Fatal intent
    /// IO errors record a disk IO error and fail the parity disk.
    #[default]
    OnDisk,
    /// Intent log lives externally in a host file (`intent_part_uuid.is_none()`).
    /// Intent IO errors never fail the healthy parity disk; fatal errors latch
    /// `intent_degraded` instead.
    External,
}

/// Write-path failure policy when an [`IntentLocation::External`] intent log
/// encounters a fatal device IO error (`EIO` / `ENOSPC` / `Dead`).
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

/// Algebraic state of one parity slot.
///
/// Only [`Self::Healthy`] and [`Self::Rebuilding`] hold `(dev, intent)`
/// handles; [`Self::Failed`] and [`Self::Absent`] carry zero handles by
/// construction so no parity failure, absence, or rebuild-cancel transition can
/// ever leak either handle.
pub enum ParitySlotState<D: BlockDev> {
    /// Active, consistent parity member paired with its write-intent log.
    Healthy {
        dev: Rc<D>,
        intent: Rc<IntentLog<IntentMeteredDev<D>>>,
    },
    /// Replacement parity spare being refilled from survivors (continues
    /// accepting RMW delta writes and intent marks; keeps its all-dirty log
    /// until promoted to [`Self::Healthy`]).
    Rebuilding {
        dev: Rc<D>,
        intent: Rc<IntentLog<IntentMeteredDev<D>>>,
    },
    /// Failed parity slot — both `dev` and `intent` handles dropped.
    Failed,
    /// Absent parity slot — both `dev` and `intent` handles dropped.
    Absent,
}

impl<D: BlockDev> ParitySlotState<D> {
    const fn health(&self) -> DiskHealth {
        match self {
            Self::Healthy { .. } => DiskHealth::Healthy,
            Self::Rebuilding { .. } => DiskHealth::Rebuilding,
            Self::Failed => DiskHealth::Failed,
            Self::Absent => DiskHealth::Absent,
        }
    }

    fn dev(&self) -> Option<&Rc<D>> {
        match self {
            Self::Healthy { dev, .. } | Self::Rebuilding { dev, .. } => Some(dev),
            Self::Failed | Self::Absent => None,
        }
    }

    fn intent(&self) -> Option<&Rc<IntentLog<IntentMeteredDev<D>>>> {
        match self {
            Self::Healthy { intent, .. } | Self::Rebuilding { intent, .. } => Some(intent),
            Self::Failed | Self::Absent => None,
        }
    }
}

pub struct ParityDiskManager<D: BlockDev> {
    id: DiskRef,
    kind: ParityKind,
    len: Cell<u64>,
    io_align: Cell<u32>,
    /// Kept OUTSIDE `RefCell<ParitySlotState<D>>` so [`IntentMeteredDev`]
    /// updates intent metrics during `.await` with zero `RefCell` conflict.
    metrics: Rc<Cell<DiskMetrics>>,
    /// Algebraic state owning `(dev, intent)` strictly in `Healthy` /
    /// `Rebuilding`. Async methods clone the needed `Rc` and release the borrow
    /// BEFORE `.await`.
    state: RefCell<ParitySlotState<D>>,
    intent_location: Cell<IntentLocation>,
    external_policy: Cell<ExternalIntentErrorPolicy>,
    intent_degraded: Cell<bool>,
}

impl<D: BlockDev> ParityDiskManager<D> {
    /// Construct a healthy parity slot with its backing device and write-intent
    /// log (wrapped in [`IntentMeteredDev`] bound to `self.metrics`).
    pub fn new_healthy(id: DiskRef, kind: ParityKind, dev: D, intent: IntentLog<D>) -> Self {
        let len = dev.len_bytes();
        let io_align = dev.io_align();
        let metrics = Rc::new(Cell::new(DiskMetrics::default()));
        let metered = intent.map_dev(|m| IntentMeteredDev::new(m, Rc::clone(&metrics)));
        Self {
            id,
            kind,
            len: Cell::new(len),
            io_align: Cell::new(io_align),
            metrics,
            state: RefCell::new(ParitySlotState::Healthy {
                dev: Rc::new(dev),
                intent: Rc::new(metered),
            }),
            intent_location: Cell::new(IntentLocation::OnDisk),
            external_policy: Cell::new(ExternalIntentErrorPolicy::DegradeIntent),
            intent_degraded: Cell::new(false),
        }
    }

    /// Construct an already-failed parity slot with NO backing device or intent
    /// log handle (`P2-C11`). Starts in [`DiskHealth::Failed`] with
    /// `metrics.failed == 1`.
    pub fn new_failed(id: DiskRef, kind: ParityKind, len: u64, io_align: u32) -> Self {
        Self {
            id,
            kind,
            len: Cell::new(len),
            io_align: Cell::new(io_align),
            metrics: Rc::new(Cell::new(DiskMetrics {
                failed: 1,
                ..DiskMetrics::default()
            })),
            state: RefCell::new(ParitySlotState::Failed),
            intent_location: Cell::new(IntentLocation::OnDisk),
            external_policy: Cell::new(ExternalIntentErrorPolicy::DegradeIntent),
            intent_degraded: Cell::new(false),
        }
    }

    /// Construct an absent parity slot with NO backing device or intent log
    /// handle. Starts in [`DiskHealth::Absent`] with `metrics.failed == 1`.
    pub fn new_absent(id: DiskRef, kind: ParityKind, len: u64, io_align: u32) -> Self {
        Self {
            id,
            kind,
            len: Cell::new(len),
            io_align: Cell::new(io_align),
            metrics: Rc::new(Cell::new(DiskMetrics {
                failed: 1,
                ..DiskMetrics::default()
            })),
            state: RefCell::new(ParitySlotState::Absent),
            intent_location: Cell::new(IntentLocation::OnDisk),
            external_policy: Cell::new(ExternalIntentErrorPolicy::DegradeIntent),
            intent_degraded: Cell::new(false),
        }
    }

    pub fn id(&self) -> DiskRef {
        self.id
    }

    pub fn kind(&self) -> ParityKind {
        self.kind
    }

    /// The disk's length in bytes (a device size, not a collection length).
    #[allow(clippy::len_without_is_empty)]
    pub fn len(&self) -> u64 {
        self.len.get()
    }

    pub fn io_align(&self) -> u32 {
        self.io_align.get()
    }

    pub fn health(&self) -> DiskHealth {
        self.state.borrow().health()
    }

    pub fn healthy(&self) -> bool {
        self.health() == DiskHealth::Healthy
    }

    pub fn is_absent(&self) -> bool {
        self.health() == DiskHealth::Absent
    }

    /// Parity delta writes are accepted while `Healthy` or `Rebuilding`.
    pub fn accepts_writes(&self) -> bool {
        matches!(self.health(), DiskHealth::Healthy | DiskHealth::Rebuilding)
    }

    /// True if a backing device handle is currently installed (`Healthy` or
    /// `Rebuilding`). Always equals [`Self::has_intent`].
    pub fn has_dev(&self) -> bool {
        self.state.borrow().dev().is_some()
    }

    /// True if an intent log handle is currently installed (`Healthy` or
    /// `Rebuilding`). Always equals [`Self::has_dev`].
    pub fn has_intent(&self) -> bool {
        self.state.borrow().intent().is_some()
    }

    pub fn metrics(&self) -> DiskMetrics {
        self.metrics.get()
    }

    fn bump(&self, f: impl FnOnce(&mut DiskMetrics)) {
        let mut m = self.metrics.get();
        f(&mut m);
        self.metrics.set(m);
    }

    pub fn note_reconstructed(&self) {
        self.bump(|m| m.reconstructed_granules += 1);
    }

    fn note_dev_read(&self, bytes: u64) {
        self.bump(|m| {
            m.dev_reads += 1;
            m.dev_read_bytes = m.dev_read_bytes.saturating_add(bytes);
        });
    }

    fn note_dev_write(&self, bytes: u64) {
        self.bump(|m| {
            m.dev_writes += 1;
            m.dev_write_bytes = m.dev_write_bytes.saturating_add(bytes);
        });
    }

    fn note_dev_flush(&self) {
        self.bump(|m| m.dev_flushes += 1);
    }

    /// Mark this parity disk `Failed` and atomically drop BOTH `dev` and
    /// `intent` handles. Idempotent: only the first live -> `Failed` edge
    /// increments `metrics.failed` (never double-counting from `Absent`).
    pub fn mark_failed(&self, err: &DevError) {
        let evicted = {
            let mut st = self.state.borrow_mut();
            let prev = st.health();
            if prev != DiskHealth::Failed {
                log::error!("disk {:?} failed: {err}", self.id);
                if prev != DiskHealth::Absent {
                    self.bump(|m| m.failed += 1);
                }
            }
            std::mem::replace(&mut *st, ParitySlotState::Failed)
        };
        drop(evicted);
    }

    /// Administratively fail this parity disk and release both `dev` and
    /// `intent` handles.
    pub fn fail(&self) {
        self.mark_failed(&DevError::Dead);
    }

    /// Mark this parity disk `Absent` and atomically release both `dev` and
    /// `intent` handles.
    pub fn mark_absent(&self) {
        let evicted = {
            let mut st = self.state.borrow_mut();
            let prev = st.health();
            if prev != DiskHealth::Absent {
                if prev != DiskHealth::Failed {
                    self.bump(|m| m.failed += 1);
                }
                log::warn!(
                    "disk {:?} is absent; reconstructing from survivors",
                    self.id
                );
            }
            std::mem::replace(&mut *st, ParitySlotState::Absent)
        };
        drop(evicted);
    }

    /// Atomically install a replacement parity spare and its fresh intent log,
    /// entering [`ParitySlotState::Rebuilding`], updating cached `len`/`io_align`,
    /// and clearing any latched `intent_degraded` flag.
    pub fn install_rebuilding(&self, new_dev: D, new_intent: IntentLog<D>) {
        self.io_align.set(new_dev.io_align());
        self.len.set(new_dev.len_bytes());
        let metrics = Rc::clone(&self.metrics);
        let metered = new_intent.map_dev(|m| IntentMeteredDev::new(m, metrics));
        self.intent_degraded.set(false);
        let evicted = std::mem::replace(
            &mut *self.state.borrow_mut(),
            ParitySlotState::Rebuilding {
                dev: Rc::new(new_dev),
                intent: Rc::new(metered),
            },
        );
        drop(evicted);
    }

    /// Promote a `Rebuilding` parity disk to [`ParitySlotState::Healthy`] once
    /// rebuild has flushed durably. Returns `true` iff it was `Rebuilding`.
    pub fn promote_rebuilding_to_healthy(&self) -> bool {
        let mut st = self.state.borrow_mut();
        let cur = std::mem::replace(&mut *st, ParitySlotState::Failed);
        match cur {
            ParitySlotState::Rebuilding { dev, intent } => {
                *st = ParitySlotState::Healthy { dev, intent };
                true
            }
            other => {
                *st = other;
                false
            }
        }
    }

    /// Cancel an active parity rebuild: transition `Rebuilding -> Failed`
    /// without inflating `metrics.failed` and atomically drop both `dev` and
    /// `intent` handles.
    pub fn cancel_rebuilding(&self) {
        let evicted = {
            let mut st = self.state.borrow_mut();
            if matches!(*st, ParitySlotState::Rebuilding { .. }) {
                Some(std::mem::replace(&mut *st, ParitySlotState::Failed))
            } else {
                None
            }
        };
        drop(evicted);
    }

    /// Configure whether this parity disk's intent log resides on the parity
    /// disk itself or externally on host storage, and the external error policy.
    pub fn set_intent_location(&self, loc: IntentLocation, policy: ExternalIntentErrorPolicy) {
        self.intent_location.set(loc);
        self.external_policy.set(policy);
    }

    /// True if an [`IntentLocation::External`] intent log experienced a fatal
    /// device IO error and latched degraded mode (all regions conservatively
    /// dirty; clears and clean-shutdown markers suppressed until replaced).
    pub fn intent_degraded(&self) -> bool {
        self.intent_degraded.get()
    }

    // ---- intent-log façade ------------------------------------------------

    pub fn region_count(&self) -> u64 {
        self.state
            .borrow()
            .intent()
            .map_or(0, |l| l.params().region_count())
    }

    pub fn was_clean_shutdown(&self) -> bool {
        if self.intent_degraded.get() {
            return false;
        }
        self.state
            .borrow()
            .intent()
            .is_some_and(|l| l.was_clean_shutdown())
    }

    pub fn is_dirty(&self, region: u64) -> bool {
        if self.intent_degraded.get() {
            return region < self.region_count();
        }
        self.state
            .borrow()
            .intent()
            .is_some_and(|l| l.is_dirty(region))
    }

    pub fn dirty_regions(&self) -> Vec<u64> {
        if self.intent_degraded.get() {
            return (0..self.region_count()).collect();
        }
        self.state
            .borrow()
            .intent()
            .map_or_else(Vec::new, |l| l.dirty_regions())
    }

    pub fn union_dirty_into(&self, acc: &mut Bitset) {
        if self.intent_degraded.get() {
            acc.set_range(0..self.region_count());
            return;
        }
        if let Some(log) = self.state.borrow().intent() {
            log.union_dirty_into(acc);
        }
    }

    /// Apply intent-location failure policy after an `IntentLog` operation.
    ///
    /// `IntentMeteredDev` has already recorded `intent_errors`,
    /// `transient_errors` (if transient), and `last_error` (`IoOpKind::Intent*`
    /// with the exact byte offset) on the shared `DiskMetrics`.
    /// - `OnDisk`: a fatal device error marks this parity disk `Failed`
    ///   (dropping both `dev` and `intent`), unless the intent handle has
    ///   already been replaced by a newer spare.
    /// - `External`: a fatal device error latches `intent_degraded = true`
    ///   WITHOUT failing the healthy parity disk; transient errors leave
    ///   `intent_degraded` unchanged and propagate so callers can retry.
    fn classify_intent_result(
        &self,
        log: &Rc<IntentLog<IntentMeteredDev<D>>>,
        res: Result<(), IntentError>,
        is_mark: bool,
    ) -> Result<(), IntentError> {
        if let Err(IntentError::Dev(e)) = &res {
            let replaced = self
                .state
                .borrow()
                .intent()
                .is_some_and(|cur| !Rc::ptr_eq(cur, log));
            if replaced {
                return res;
            }
            match self.intent_location.get() {
                IntentLocation::OnDisk => {
                    if e.is_fatal() {
                        self.mark_failed(e);
                    }
                }
                IntentLocation::External => {
                    // CANARY: erroneously propagate external intent EIO to the
                    // parity disk itself, falsely failing a healthy parity HDD.
                    // Never ships enabled.
                    #[cfg(feature = "canary-offarray-fail-parity-on-intent-eio")]
                    if e.is_fatal() {
                        self.mark_failed(e);
                    }

                    if !e.is_fatal() {
                        log::warn!(
                            "parity disk {:?} transient external intent log IO error ({e}); \
                             leaving intent_degraded={} (parity disk stays {:?})",
                            self.id,
                            self.intent_degraded.get(),
                            self.health(),
                        );
                        return res;
                    }

                    if !self.intent_degraded.replace(true) {
                        log::warn!(
                            "parity disk {:?} external intent log IO error ({e}); \
                             latching intent_degraded (policy={:?}); parity disk stays {:?}",
                            self.id,
                            self.external_policy.get(),
                            self.health(),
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
        let Some(log) = self.state.borrow().intent().cloned() else {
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
        self.classify_intent_result(&log, res, true)
    }

    pub async fn clear_dirty(&self, regions: &[u64]) -> Result<(), IntentError> {
        if self.intent_degraded.get() {
            return Ok(());
        }
        let Some(log) = self.state.borrow().intent().cloned() else {
            return Err(IntentError::Dev(DevError::Dead));
        };
        let res = log.clear_dirty(regions).await;
        self.classify_intent_result(&log, res, false)
    }

    pub async fn set_clean_shutdown(&self) -> Result<(), IntentError> {
        if self.intent_degraded.get() {
            return Ok(());
        }
        let Some(log) = self.state.borrow().intent().cloned() else {
            return Err(IntentError::Dev(DevError::Dead));
        };
        let res = log.set_clean_shutdown().await;
        self.classify_intent_result(&log, res, false)
    }

    // ---- payload IO -------------------------------------------------------

    fn record_io_error(&self, err: &DevError, op: IoOpKind, offset: u64) {
        let core_err = CoreDiskError::from_dev_error(op, offset, err);
        self.bump(|m| {
            match op {
                IoOpKind::Read => m.read_errors += 1,
                IoOpKind::Write | IoOpKind::Flush => m.write_errors += 1,
                IoOpKind::IntentRead | IoOpKind::IntentWrite | IoOpKind::IntentFlush => {
                    unreachable!("intent IO errors are recorded by IntentMeteredDev");
                }
            }
            if core_err.class.is_transient() {
                m.transient_errors += 1;
            }
            m.last_error = Some(core_err);
        });
        if core_err.class.is_fatal() {
            self.mark_failed(err);
        }
    }

    fn fail_on_fatal(
        &self,
        dev: &Rc<D>,
        res: DevResult<()>,
        op: IoOpKind,
        offset: u64,
    ) -> DevResult<()> {
        if let Err(e) = &res {
            let replaced = self
                .state
                .borrow()
                .dev()
                .is_some_and(|cur| !Rc::ptr_eq(cur, dev));
            if !replaced {
                self.record_io_error(e, op, offset);
            }
        }
        res
    }

    pub async fn read_at(&self, off: u64, buf: &mut AlignedBuf) -> DevResult<()> {
        let Some(dev) = self.state.borrow().dev().cloned() else {
            return Err(DevError::Dead);
        };
        let _inflight = InflightGuard::enter(&self.metrics);
        self.note_dev_read(buf.len() as u64);
        let res = dev.read_at(off, buf).await;
        self.fail_on_fatal(&dev, res, IoOpKind::Read, off)
    }

    pub async fn write_at(&self, off: u64, buf: &AlignedBuf) -> DevResult<()> {
        let Some(dev) = self.state.borrow().dev().cloned() else {
            return Err(DevError::Dead);
        };
        let _inflight = InflightGuard::enter(&self.metrics);
        self.note_dev_write(buf.len() as u64);
        let res = dev.write_at(off, buf).await;
        self.fail_on_fatal(&dev, res, IoOpKind::Write, off)
    }

    pub async fn flush(&self) -> DevResult<()> {
        let Some(dev) = self.state.borrow().dev().cloned() else {
            return Err(DevError::Dead);
        };
        let _inflight = InflightGuard::enter(&self.metrics);
        self.note_dev_flush();
        let res = dev.flush().await;
        self.fail_on_fatal(&dev, res, IoOpKind::Flush, 0)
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
        let mgr =
            ParityDiskManager::new_healthy(DiskRef::Parity(0), ParityKind::P, parity_dev, log);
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

    /// `BlockDev` holding a sentinel `Rc<()>` so tests can verify exact
    /// handle ownership via `Rc::strong_count == 1`.
    struct TokenDev {
        inner: MemDev,
        _token: Rc<()>,
    }

    impl BlockDev for TokenDev {
        fn len_bytes(&self) -> u64 {
            self.inner.len_bytes()
        }
        fn io_align(&self) -> u32 {
            self.inner.io_align()
        }
        async fn read_at(&self, off: u64, buf: &mut AlignedBuf) -> DevResult<()> {
            self.inner.read_at(off, buf).await
        }
        async fn write_at(&self, off: u64, buf: &AlignedBuf) -> DevResult<()> {
            self.inner.write_at(off, buf).await
        }
        async fn flush(&self) -> DevResult<()> {
            self.inner.flush().await
        }
    }

    fn make_token_pair() -> (TokenDev, Rc<()>, IntentLog<TokenDev>, Rc<()>, MemDev) {
        let params = IntentParams::new([0x42; 16], [0x51; 16], 16 * 1024, 4);
        let dev_tok = Rc::new(());
        let intent_tok = Rc::new(());
        let p_inner = MemDev::with_align(64 * 1024, 4096);
        let i_inner = MemDev::with_align(params.device_len_required() as usize, 4096);
        let p_dev = TokenDev {
            inner: p_inner.clone(),
            _token: Rc::clone(&dev_tok),
        };
        let i_dev = TokenDev {
            inner: i_inner,
            _token: Rc::clone(&intent_tok),
        };
        let log = block_on(IntentLog::create(i_dev, params)).unwrap();
        (p_dev, dev_tok, log, intent_tok, p_inner)
    }

    #[test]
    fn every_parity_fail_absent_and_cancel_drops_dev_and_intent_handles_to_rc_1() {
        // 1. Healthy -> fail() drops both handles to strong_count == 1.
        let (p_dev, dev_tok, log, intent_tok, _) = make_token_pair();
        let mgr = ParityDiskManager::new_healthy(DiskRef::Parity(0), ParityKind::P, p_dev, log);
        assert_eq!(Rc::strong_count(&dev_tok), 2);
        assert_eq!(Rc::strong_count(&intent_tok), 2);
        mgr.fail();
        assert_eq!(mgr.health(), DiskHealth::Failed);
        assert!(!mgr.has_dev());
        assert!(!mgr.has_intent());
        assert_eq!(Rc::strong_count(&dev_tok), 1);
        assert_eq!(Rc::strong_count(&intent_tok), 1);

        // 2. Rebuilding -> cancel_rebuilding() drops both spare handles without bumping failed.
        let failed_before = mgr.metrics().failed;
        let (sp_dev, sp_dev_tok, sp_log, sp_intent_tok, _) = make_token_pair();
        mgr.install_rebuilding(sp_dev, sp_log);
        assert_eq!(mgr.health(), DiskHealth::Rebuilding);
        assert_eq!(Rc::strong_count(&sp_dev_tok), 2);
        assert_eq!(Rc::strong_count(&sp_intent_tok), 2);
        mgr.cancel_rebuilding();
        assert_eq!(mgr.health(), DiskHealth::Failed);
        assert_eq!(mgr.metrics().failed, failed_before);
        assert_eq!(Rc::strong_count(&sp_dev_tok), 1);
        assert_eq!(Rc::strong_count(&sp_intent_tok), 1);

        // 3. Rebuilding -> promote -> mark_absent() drops both handles.
        let (sp2_dev, sp2_dev_tok, sp2_log, sp2_intent_tok, _) = make_token_pair();
        mgr.install_rebuilding(sp2_dev, sp2_log);
        assert!(mgr.promote_rebuilding_to_healthy());
        assert_eq!(mgr.health(), DiskHealth::Healthy);
        mgr.mark_absent();
        assert_eq!(mgr.health(), DiskHealth::Absent);
        assert_eq!(Rc::strong_count(&sp2_dev_tok), 1);
        assert_eq!(Rc::strong_count(&sp2_intent_tok), 1);

        // 4. Fatal payload write error transitions to Failed and drops both handles.
        let (f_dev, f_dev_tok, f_log, f_intent_tok, f_inner) = make_token_pair();
        let mgr2 = ParityDiskManager::new_healthy(DiskRef::Parity(0), ParityKind::Q, f_dev, f_log);
        f_inner.set_fail_write(Some(DevError::Io {
            errno: 5,
            transient: false,
        }));
        let buf = AlignedBuf::new(4096);
        assert!(block_on(mgr2.write_at(0, &buf)).is_err());
        assert_eq!(mgr2.health(), DiskHealth::Failed);
        assert_eq!(Rc::strong_count(&f_dev_tok), 1);
        assert_eq!(Rc::strong_count(&f_intent_tok), 1);

        // 5. Failed / Absent constructors start with zero handles and metrics.failed == 1.
        let failed = ParityDiskManager::<MemDev>::new_failed(
            DiskRef::Parity(0),
            ParityKind::P,
            64 * 1024,
            4096,
        );
        assert_eq!(failed.health(), DiskHealth::Failed);
        assert!(!failed.has_dev() && !failed.has_intent());
        assert_eq!(failed.metrics().failed, 1);

        let absent = ParityDiskManager::<MemDev>::new_absent(
            DiskRef::Parity(1),
            ParityKind::Q,
            64 * 1024,
            4096,
        );
        assert_eq!(absent.health(), DiskHealth::Absent);
        assert!(!absent.has_dev() && !absent.has_intent());
        assert_eq!(absent.metrics().failed, 1);
    }
}
