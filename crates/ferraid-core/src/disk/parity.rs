//! A managed parity disk owning an algebraic `ParitySlotState` and a shared
//! `Rc<Cell<DiskMetrics>>` cell.
//!
//! The write gate is `ParityDiskManager::accepts_writes` == `Healthy | Syncing`:
//! a **Syncing** parity disk (whether a replacement parity spare or a newly
//! added parity member) KEEPS receiving RMW delta writes (behind the cursor
//! they keep the populated region current; ahead of it they scribble on
//! garbage the sweep overwrites anyway). This is the deliberate OTHER half of
//! the rebuild/sync asymmetry from `DataDiskManager` — do not unify them.
//!
//! # Structural handle-drop & capability-lease invariants
//!
//! Backing device (`dev`) and write-intent log (`intent`) handles live ONLY
//! inside `ParitySlotState::Healthy` and `ParitySlotState::Syncing`.
//! `ParityDiskManager` exposes no raw `set_health` and no state-blind
//! `read_at`/`write_at`/`flush`: every transition into `Failed` or `Absent`
//! replaces `self.state` with `ParitySlotState::Failed` or
//! `ParitySlotState::Absent`, atomically dropping BOTH `dev` and `intent`
//! handles. Payload I/O goes through generation-stamped `WritableParity` /
//! `HealthyParity` leases or `ParityDiskManager::{write_syncing, flush_syncing}`.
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
use crate::blockdev::{
    AlignedBuf, BlockDev, DevError, DevResult, MaybeFilled, UnfilledBuf, ZeroedBuf,
};
use crate::disk::managed::{
    InflightGuard, run_metered_pinned_io, run_metered_pinned_read, update_metrics,
};
use crate::disk::metrics::{DiskMetrics, IoOpKind};
use crate::disk::shard::{ShardMeta, ShardSlot, SlotId};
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
    /// When bound to a [`ParityDiskManager`], `(expected_gen, current_gen)`
    /// suppresses late error attribution after the slot advances to a newer
    /// `install_gen` (e.g., `fail -> install_replacement(B) -> cancel_syncing`).
    install_gen: Option<(u64, Rc<Cell<u64>>)>,
}

impl<D: BlockDev> IntentMeteredDev<D> {
    pub fn new(inner: D, metrics: Rc<Cell<DiskMetrics>>) -> Self {
        Self {
            inner,
            metrics,
            install_gen: None,
        }
    }

    fn with_install_gen(
        inner: D,
        metrics: Rc<Cell<DiskMetrics>>,
        expected_gen: u64,
        current_gen: Rc<Cell<u64>>,
    ) -> Self {
        Self {
            inner,
            metrics,
            install_gen: Some((expected_gen, current_gen)),
        }
    }

    fn is_current_gen(&self) -> bool {
        self.install_gen
            .as_ref()
            .is_none_or(|(expected, current)| current.get() == *expected)
    }

    fn bump(&self, f: impl FnOnce(&mut DiskMetrics)) {
        update_metrics(&self.metrics, f);
    }

    fn record_error(&self, op: IoOpKind, offset: u64, err: &DevError) {
        if self.is_current_gen() {
            self.bump(|m| {
                m.record_io_error(op, offset, err);
            });
        }
    }
}

impl<D: BlockDev> BlockDev for IntentMeteredDev<D> {
    fn len_bytes(&self) -> u64 {
        self.inner.len_bytes()
    }

    fn io_align(&self) -> u32 {
        self.inner.io_align()
    }

    async fn read_at(&self, off: u64, buf: &mut UnfilledBuf) -> DevResult<()> {
        let _inflight = InflightGuard::enter(&self.metrics);
        let len = buf.len() as u64;
        self.bump(|m| m.record_intent_read(len));
        let res = self.inner.read_at(off, buf).await;
        if let Err(ref e) = res {
            self.record_error(IoOpKind::IntentRead, off, e);
        }
        res
    }

    async fn write_at(&self, off: u64, buf: &AlignedBuf) -> DevResult<()> {
        let _inflight = InflightGuard::enter(&self.metrics);
        let len = buf.len() as u64;
        self.bump(|m| m.record_intent_write(len));
        let res = self.inner.write_at(off, buf).await;
        if let Err(ref e) = res {
            self.record_error(IoOpKind::IntentWrite, off, e);
        }
        res
    }

    async fn flush(&self) -> DevResult<()> {
        let _inflight = InflightGuard::enter(&self.metrics);
        self.bump(DiskMetrics::record_intent_flush);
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

/// Outcome of [`ParityDiskManager::mark_dirty`].
///
/// Propagates `Err(IntentError)` strictly for errors that MUST fail the guest
/// write (transient device errors or out-of-range regions). Fatal errors on an
/// [`IntentLocation::OnDisk`] log fail the parity disk and return
/// [`Self::ParityFailedOrReplaced`]; fatal errors on an
/// [`IntentLocation::External`] log latch `intent_degraded = true` and return
/// [`Self::ExternalDegraded`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MarkDirtyOutcome {
    /// Regions were durably marked dirty on this parity member's intent log.
    Marked,
    /// This parity member failed fatally or was replaced by a newer spare
    /// before/during the `mark_dirty` I/O; guest writes degrade around this
    /// parity slot rather than failing closed.
    ParityFailedOrReplaced,
    /// An [`IntentLocation::External`] intent log latched `intent_degraded`
    /// (or was already degraded); all regions are conservatively dirty and the
    /// parity disk remains healthy.
    ExternalDegraded,
}

/// Algebraic state of one parity slot.
///
/// Only [`Self::Healthy`] and [`Self::Syncing`] hold `(dev, intent)` handles;
/// [`Self::Failed`] and [`Self::Absent`] carry zero handles by construction so
/// no parity failure, absence, or replacement-cancel transition can ever leak
/// either handle.
pub(crate) enum ParitySlotState<D: BlockDev> {
    /// Active, consistent parity member paired with its write-intent log.
    Healthy {
        dev: Rc<D>,
        intent: Rc<IntentLog<IntentMeteredDev<D>>>,
    },
    /// Parity disk (either a replacement spare or a newly added parity member)
    /// being populated online via `parity_sync` (accepts live parity delta
    /// writes and intent marks; keeps its all-dirty log and is never read for
    /// reconstruction until promoted to [`Self::Healthy`]).
    Syncing {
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
            Self::Syncing { .. } => DiskHealth::Syncing,
            Self::Failed => DiskHealth::Failed,
            Self::Absent => DiskHealth::Absent,
        }
    }

    fn dev(&self) -> Option<&Rc<D>> {
        match self {
            Self::Healthy { dev, .. } | Self::Syncing { dev, .. } => Some(dev),
            Self::Failed | Self::Absent => None,
        }
    }

    fn intent(&self) -> Option<&Rc<IntentLog<IntentMeteredDev<D>>>> {
        match self {
            Self::Healthy { intent, .. } | Self::Syncing { intent, .. } => Some(intent),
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
    /// `Syncing`. Async methods clone the needed `Rc` and release the borrow
    /// BEFORE `.await`.
    state: RefCell<ParitySlotState<D>>,
    /// Monotonic generation incremented ONLY on [`Self::install_replacement`]
    /// (never on [`Self::promote_syncing_to_healthy`], so a syncing parity
    /// disk that promotes mid-write seamlessly stays on the same generation).
    /// Shared with [`IntentMeteredDev`] so retired intent handles never
    /// pollute a newer spare's metrics.
    install_gen: Rc<Cell<u64>>,
    intent_location: Cell<IntentLocation>,
    intent_degraded: Cell<bool>,
    /// Shared monotonic health-transition generation owned by [`ArrayCore`],
    /// bumped on every `DiskHealth` change.
    health_gen: Rc<Cell<u64>>,
    /// Shared monotonic intent-degraded transition generation owned by
    /// [`ArrayCore`], bumped whenever `intent_degraded` flips.
    intent_degraded_gen: Rc<Cell<u64>>,
}

/// Zero-cost borrowed capability lease proving a [`ParityDiskManager`] was
/// writable (`REQUIRE_HEALTHY == false`: `Healthy | Syncing`) or strictly
/// healthy (`REQUIRE_HEALTHY == true`: `Healthy`) at `install_gen` when
/// acquired.
///
/// Every I/O method re-verifies the slot state and `install_gen ==
/// self.install_gen` before issuing device I/O. Because
/// [`ParityDiskManager::promote_syncing_to_healthy`] preserves `install_gen`,
/// a [`WritableParity`] lease acquired while `Syncing` stays valid across
/// promotion to `Healthy`.
pub(crate) struct ParityLease<'a, D: BlockDev, const REQUIRE_HEALTHY: bool> {
    disk: &'a ParityDiskManager<D>,
    install_gen: u64,
}

/// Borrowed capability lease requiring `Healthy | Syncing` on the same
/// `install_gen`.
pub(crate) type WritableParity<'a, D> = ParityLease<'a, D, false>;

/// Borrowed capability lease requiring strictly `Healthy` on the same
/// `install_gen` (used by scrub, verify, and reconstruction survivor reads).
pub(crate) type HealthyParity<'a, D> = ParityLease<'a, D, true>;

impl<D: BlockDev, const REQUIRE_HEALTHY: bool> Clone for ParityLease<'_, D, REQUIRE_HEALTHY> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<D: BlockDev, const REQUIRE_HEALTHY: bool> Copy for ParityLease<'_, D, REQUIRE_HEALTHY> {}

impl<D: BlockDev, const REQUIRE_HEALTHY: bool> ParityLease<'_, D, REQUIRE_HEALTHY> {
    fn dev_if_valid(&self) -> Option<Rc<D>> {
        if self.disk.install_gen.get() != self.install_gen {
            return None;
        }
        match &*self.disk.state.borrow() {
            ParitySlotState::Healthy { dev, .. } => Some(Rc::clone(dev)),
            ParitySlotState::Syncing { dev, .. } if !REQUIRE_HEALTHY => Some(Rc::clone(dev)),
            ParitySlotState::Syncing { .. } | ParitySlotState::Failed | ParitySlotState::Absent => {
                None
            }
        }
    }

    /// True iff this parity slot still satisfies this lease's health contract
    /// on the same `install_gen` as when the lease was acquired.
    pub(crate) fn is_valid(&self) -> bool {
        if self.disk.install_gen.get() != self.install_gen {
            return false;
        }
        match &*self.disk.state.borrow() {
            ParitySlotState::Healthy { .. } => true,
            ParitySlotState::Syncing { .. } => !REQUIRE_HEALTHY,
            ParitySlotState::Failed | ParitySlotState::Absent => false,
        }
    }

    pub(crate) fn kind(&self) -> ParityKind {
        self.disk.kind
    }

    pub(super) fn read_with<M>(
        self,
        off: u64,
        buf: &mut MaybeFilled<M>,
        meta: M,
    ) -> impl std::future::Future<Output = DevResult<()>> {
        self.disk
            .read_pinned_dev(self.install_gen, self.dev_if_valid(), off, buf, meta)
    }

    #[cfg(test)]
    pub(crate) fn read(
        self,
        off: u64,
        buf: &mut MaybeFilled,
    ) -> impl std::future::Future<Output = DevResult<()>> {
        self.read_with(off, buf, ())
    }

    async fn write_checked(self, off: u64, buf: &AlignedBuf) -> DevResult<()> {
        let Some(dev) = self.dev_if_valid() else {
            return Err(DevError::Dead);
        };
        self.disk
            .write_pinned_dev(self.install_gen, dev, off, buf)
            .await
    }

    #[cfg(test)]
    pub(crate) async fn write(self, off: u64, buf: &AlignedBuf) -> DevResult<()> {
        self.write_checked(off, buf).await
    }

    pub(crate) async fn write_encoded<B: AsRef<MaybeFilled<ShardMeta>>>(
        self,
        off: u64,
        slot: &ShardSlot<B>,
    ) -> DevResult<()> {
        let buf = slot
            .encoded_buf(self.kind(), off, slot.len())
            .unwrap_or_else(|| {
                panic!(
                    "write_encoded requires Encoded shard for {:?} at off {off}",
                    self.kind()
                )
            });
        self.write_checked(off, buf).await
    }

    pub(crate) async fn write_survivor<B: AsRef<MaybeFilled<ShardMeta>>>(
        self,
        off: u64,
        slot: &ShardSlot<B>,
    ) -> DevResult<()> {
        let buf = slot
            .survivor_buf(SlotId::Parity(self.kind()), off, slot.len())
            .unwrap_or_else(|| {
                panic!(
                    "write_survivor requires Survivor shard for {:?} at off {off}",
                    self.kind()
                )
            });
        self.write_checked(off, buf).await
    }

    pub(crate) async fn write_zeros(self, off: u64, buf: &ZeroedBuf) -> DevResult<()> {
        self.write_checked(off, buf.as_aligned()).await
    }

    pub(crate) async fn flush(self) -> DevResult<()> {
        let Some(dev) = self.dev_if_valid() else {
            return Err(DevError::Dead);
        };
        self.disk.flush_pinned_dev(self.install_gen, dev).await
    }
}

impl<D: BlockDev> WritableParity<'_, D> {
    /// Mark this parity disk `Failed` ONLY if this lease is still valid (never
    /// failing a replacement spare installed at a newer `install_gen`).
    pub(crate) fn mark_failed_if_valid(&self, err: &DevError) {
        if self.is_valid() {
            self.disk.mark_failed(err);
        }
    }
}

impl<D: BlockDev> ParityDiskManager<D> {
    fn from_state(
        id: DiskRef,
        kind: ParityKind,
        len: u64,
        io_align: u32,
        metrics: Rc<Cell<DiskMetrics>>,
        install_gen: Rc<Cell<u64>>,
        state: ParitySlotState<D>,
    ) -> Self {
        Self {
            id,
            kind,
            len: Cell::new(len),
            io_align: Cell::new(io_align),
            metrics,
            state: RefCell::new(state),
            install_gen,
            intent_location: Cell::new(IntentLocation::OnDisk),
            intent_degraded: Cell::new(false),
            health_gen: Rc::new(Cell::new(0)),
            intent_degraded_gen: Rc::new(Cell::new(0)),
        }
    }

    pub(crate) fn with_transition_gens(
        mut self,
        health_gen: Rc<Cell<u64>>,
        intent_degraded_gen: Rc<Cell<u64>>,
    ) -> Self {
        self.health_gen = health_gen;
        self.intent_degraded_gen = intent_degraded_gen;
        self
    }

    fn bump_health_gen(&self) {
        self.health_gen.set(self.health_gen.get().wrapping_add(1));
    }

    fn bump_intent_degraded_gen(&self) {
        self.intent_degraded_gen
            .set(self.intent_degraded_gen.get().wrapping_add(1));
    }

    /// Construct a healthy parity slot with its backing device and write-intent
    /// log (wrapped in [`IntentMeteredDev`] bound to `self.metrics`).
    pub(crate) fn new_healthy(id: DiskRef, kind: ParityKind, dev: D, intent: IntentLog<D>) -> Self {
        let len = dev.len_bytes();
        let io_align = dev.io_align();
        let metrics = Rc::new(Cell::new(DiskMetrics::default()));
        let install_gen = Rc::new(Cell::new(0u64));
        let metered = intent.map_dev(|m| {
            IntentMeteredDev::with_install_gen(m, Rc::clone(&metrics), 0, Rc::clone(&install_gen))
        });
        Self::from_state(
            id,
            kind,
            len,
            io_align,
            metrics,
            install_gen,
            ParitySlotState::Healthy {
                dev: Rc::new(dev),
                intent: Rc::new(metered),
            },
        )
    }

    /// Construct a syncing parity slot starting directly in
    /// [`ParitySlotState::Syncing`] with `metrics.failed == 0` and
    /// `install_gen == 0` (used for newly added `MemberState::Syncing` parity
    /// members). Accepts live parity writes and intent marks, but is never
    /// read for reconstruction until promoted to `Healthy`.
    pub(crate) fn new_syncing(id: DiskRef, kind: ParityKind, dev: D, intent: IntentLog<D>) -> Self {
        let len = dev.len_bytes();
        let io_align = dev.io_align();
        let metrics = Rc::new(Cell::new(DiskMetrics::default()));
        let install_gen = Rc::new(Cell::new(0u64));
        let metered = intent.map_dev(|m| {
            IntentMeteredDev::with_install_gen(m, Rc::clone(&metrics), 0, Rc::clone(&install_gen))
        });
        Self::from_state(
            id,
            kind,
            len,
            io_align,
            metrics,
            install_gen,
            ParitySlotState::Syncing {
                dev: Rc::new(dev),
                intent: Rc::new(metered),
            },
        )
    }

    /// Construct an already-failed parity slot with NO backing device or intent
    /// log handle. Starts in [`DiskHealth::Failed`] with
    /// `metrics.failed == 1`.
    pub(crate) fn new_failed(id: DiskRef, kind: ParityKind, len: u64, io_align: u32) -> Self {
        Self::from_state(
            id,
            kind,
            len,
            io_align,
            Rc::new(Cell::new(DiskMetrics {
                failed: 1,
                ..DiskMetrics::default()
            })),
            Rc::new(Cell::new(0)),
            ParitySlotState::Failed,
        )
    }

    /// Construct an absent parity slot with NO backing device or intent log
    /// handle. Starts in [`DiskHealth::Absent`] with `metrics.failed == 1`.
    pub(crate) fn new_absent(id: DiskRef, kind: ParityKind, len: u64, io_align: u32) -> Self {
        Self::from_state(
            id,
            kind,
            len,
            io_align,
            Rc::new(Cell::new(DiskMetrics {
                failed: 1,
                ..DiskMetrics::default()
            })),
            Rc::new(Cell::new(0)),
            ParitySlotState::Absent,
        )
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

    /// Parity delta writes are accepted while `Healthy` or `Syncing`.
    pub(crate) fn accepts_writes(&self) -> bool {
        matches!(self.health(), DiskHealth::Healthy | DiskHealth::Syncing)
    }

    /// True if a backing device handle is currently installed (`Healthy` or
    /// `Syncing`). Always equals [`Self::has_intent`].
    #[cfg(test)]
    pub(crate) fn has_dev(&self) -> bool {
        self.state.borrow().dev().is_some()
    }

    /// True if an intent log handle is currently installed (`Healthy` or
    /// `Syncing`). Always equals [`Self::has_dev`].
    #[cfg(test)]
    pub(crate) fn has_intent(&self) -> bool {
        self.state.borrow().intent().is_some()
    }

    #[cfg(test)]
    pub(crate) fn install_gen(&self) -> u64 {
        self.install_gen.get()
    }

    pub fn metrics(&self) -> DiskMetrics {
        self.metrics.get()
    }

    fn bump(&self, f: impl FnOnce(&mut DiskMetrics)) {
        update_metrics(&self.metrics, f);
    }

    pub(crate) fn note_reconstructed(&self, bytes: u64) {
        self.bump(|m| m.reconstructed_bytes = m.reconstructed_bytes.saturating_add(bytes));
    }

    /// Mark this parity disk `Failed` and atomically drop BOTH `dev` and
    /// `intent` handles. Idempotent: only the first live -> `Failed` edge
    /// increments `metrics.failed` (never double-counting from `Absent`).
    fn mark_failed(&self, err: &DevError) {
        let (evicted, changed) = {
            let mut st = self.state.borrow_mut();
            let prev = st.health();
            let changed = prev != DiskHealth::Failed;
            if changed {
                log::error!("disk {} failed: {err}", self.id);
                if prev != DiskHealth::Absent {
                    self.bump(|m| m.failed += 1);
                }
            }
            (
                std::mem::replace(&mut *st, ParitySlotState::Failed),
                changed,
            )
        };
        if changed {
            self.bump_health_gen();
        }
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
        let (evicted, changed) = {
            let mut st = self.state.borrow_mut();
            let prev = st.health();
            let changed = prev != DiskHealth::Absent;
            if changed {
                if prev != DiskHealth::Failed {
                    self.bump(|m| m.failed += 1);
                }
                log::warn!(
                    "disk {:?} is absent; reconstructing from survivors",
                    self.id
                );
            }
            (
                std::mem::replace(&mut *st, ParitySlotState::Absent),
                changed,
            )
        };
        if changed {
            self.bump_health_gen();
        }
        drop(evicted);
    }

    /// Atomically install a replacement parity spare and its fresh intent log,
    /// entering [`ParitySlotState::Syncing`], incrementing `install_gen`,
    /// updating cached `len`/`io_align`, clearing any latched `intent_degraded`
    /// flag, and resetting physical-disk counters (returning the evicted
    /// physical metrics for archival into `ArrayCore::retired_stats`).
    pub(crate) fn install_replacement(&self, new_dev: D, new_intent: IntentLog<D>) -> DiskMetrics {
        self.io_align.set(new_dev.io_align());
        self.len.set(new_dev.len_bytes());
        let next_gen = self
            .install_gen
            .get()
            .checked_add(1)
            .expect("parity slot install_gen overflow");
        self.install_gen.set(next_gen);
        let mut evicted_metrics = DiskMetrics::default();
        self.bump(|m| evicted_metrics = m.take_physical_metrics());
        let metrics = Rc::clone(&self.metrics);
        let current_gen = Rc::clone(&self.install_gen);
        let metered = new_intent
            .map_dev(|m| IntentMeteredDev::with_install_gen(m, metrics, next_gen, current_gen));
        if self.intent_degraded.replace(false) {
            self.bump_intent_degraded_gen();
        }
        let evicted = std::mem::replace(
            &mut *self.state.borrow_mut(),
            ParitySlotState::Syncing {
                dev: Rc::new(new_dev),
                intent: Rc::new(metered),
            },
        );
        self.bump_health_gen();
        drop(evicted);
        evicted_metrics
    }

    /// Promote a `Syncing` parity disk to [`ParitySlotState::Healthy`] once
    /// population has flushed durably. Returns `true` iff it was `Syncing`.
    pub(crate) fn promote_syncing_to_healthy(&self) -> bool {
        let promoted = {
            let mut st = self.state.borrow_mut();
            let cur = std::mem::replace(&mut *st, ParitySlotState::Failed);
            match cur {
                ParitySlotState::Syncing { dev, intent } => {
                    *st = ParitySlotState::Healthy { dev, intent };
                    true
                }
                other => {
                    *st = other;
                    false
                }
            }
        };
        if promoted {
            self.bump_health_gen();
        }
        promoted
    }

    /// Cancel an active parity replacement sync: transition
    /// `Syncing -> Failed` without inflating `metrics.failed` and atomically
    /// drop both `dev` and `intent` handles.
    pub(crate) fn cancel_syncing(&self) {
        let evicted = {
            let mut st = self.state.borrow_mut();
            if matches!(*st, ParitySlotState::Syncing { .. }) {
                Some(std::mem::replace(&mut *st, ParitySlotState::Failed))
            } else {
                None
            }
        };
        if evicted.is_some() {
            self.bump_health_gen();
        }
        drop(evicted);
    }

    /// Configure whether this parity disk's intent log resides on the parity
    /// disk itself or externally on host storage.
    pub(crate) fn set_intent_location(&self, loc: IntentLocation) {
        self.intent_location.set(loc);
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

    pub(crate) fn has_dirty_regions(&self) -> bool {
        if self.intent_degraded.get() {
            return self.region_count() > 0;
        }
        self.state
            .borrow()
            .intent()
            .is_some_and(|l| l.has_dirty_regions())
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

    pub(crate) fn union_dirty_into(&self, acc: &mut Bitset) {
        if self.intent_degraded.get() {
            acc.set_range(0..self.region_count());
            return;
        }
        if let Some(log) = self.state.borrow().intent() {
            log.union_dirty_into(acc);
        }
    }

    /// Apply intent-location failure policy after an `IntentLog` operation
    /// captured at `install_gen`.
    ///
    /// `IntentMeteredDev` has already recorded `intent_errors`,
    /// `transient_errors` (if transient), and `last_error` (`IoOpKind::Intent*`
    /// with the exact byte offset) on the shared `DiskMetrics` (guarded by
    /// `install_gen` so retired handles never pollute a newer spare's metrics).
    /// - Stale generation (`self.install_gen.get() != install_gen`): never fail
    ///   or degrade the newer slot (even if that spare was subsequently
    ///   cancelled back to `Failed`). On `mark_dirty`, returns
    ///   `Ok(MarkDirtyOutcome::ParityFailedOrReplaced)`.
    /// - `OnDisk`: a fatal device error marks this parity disk `Failed`
    ///   (dropping both `dev` and `intent`); on `mark_dirty`, returns
    ///   `Ok(MarkDirtyOutcome::ParityFailedOrReplaced)`.
    /// - `External`: a fatal device error latches `intent_degraded = true`
    ///   WITHOUT failing the healthy parity disk; transient errors leave
    ///   `intent_degraded` unchanged and propagate so callers can retry.
    fn classify_intent_result(
        &self,
        install_gen: u64,
        res: Result<(), IntentError>,
        is_mark: bool,
    ) -> Result<MarkDirtyOutcome, IntentError> {
        match res {
            Ok(()) => Ok(MarkDirtyOutcome::Marked),
            Err(IntentError::Dev(e)) => {
                if self.install_gen.get() != install_gen {
                    return if is_mark {
                        Ok(MarkDirtyOutcome::ParityFailedOrReplaced)
                    } else {
                        Err(IntentError::Dev(e))
                    };
                }
                match self.intent_location.get() {
                    IntentLocation::OnDisk => {
                        if e.is_fatal() {
                            self.mark_failed(&e);
                            if is_mark {
                                return Ok(MarkDirtyOutcome::ParityFailedOrReplaced);
                            }
                        }
                        Err(IntentError::Dev(e))
                    }
                    IntentLocation::External => {
                        // CANARY: erroneously propagate external intent EIO to the
                        // parity disk itself, falsely failing a healthy parity HDD.
                        // Never ships enabled.
                        #[cfg(feature = "canary-offarray-fail-parity-on-intent-eio")]
                        if e.is_fatal() {
                            self.mark_failed(&e);
                        }

                        if !e.is_fatal() {
                            log::warn!(
                                "parity disk {:?} transient external intent log IO error ({e}); \
                                 leaving intent_degraded={} (parity disk stays {:?})",
                                self.id,
                                self.intent_degraded.get(),
                                self.health(),
                            );
                            return Err(IntentError::Dev(e));
                        }

                        if !self.intent_degraded.replace(true) {
                            self.bump_intent_degraded_gen();
                            log::warn!(
                                "parity disk {:?} external intent log IO error ({e}); \
                                 latching intent_degraded; parity disk stays {:?}",
                                self.id,
                                self.health(),
                            );
                        }
                        Ok(MarkDirtyOutcome::ExternalDegraded)
                    }
                }
            }
            Err(other) => Err(other),
        }
    }

    pub async fn mark_dirty(&self, regions: Range<u64>) -> Result<MarkDirtyOutcome, IntentError> {
        let install_gen = self.install_gen.get();
        let Some(log) = self.state.borrow().intent().cloned() else {
            return Ok(MarkDirtyOutcome::ParityFailedOrReplaced);
        };
        if self.intent_degraded.get() && self.intent_location.get() == IntentLocation::External {
            if regions.start < regions.end && regions.end > log.params().region_count() {
                return Err(IntentError::RegionOutOfRange {
                    region: regions.end - 1,
                });
            }
            return Ok(MarkDirtyOutcome::ExternalDegraded);
        }
        let res = log.mark_dirty(regions).await;
        self.classify_intent_result(install_gen, res, true)
    }

    pub async fn clear_dirty(&self, regions: &[u64]) -> Result<(), IntentError> {
        if self.intent_degraded.get() {
            return Ok(());
        }
        let install_gen = self.install_gen.get();
        let Some(log) = self.state.borrow().intent().cloned() else {
            return Err(IntentError::Dev(DevError::Dead));
        };
        let res = log.clear_dirty(regions).await;
        self.classify_intent_result(install_gen, res, false)
            .map(|_| ())
    }

    pub async fn set_clean_shutdown(&self) -> Result<(), IntentError> {
        if self.intent_degraded.get() {
            return Ok(());
        }
        let install_gen = self.install_gen.get();
        let Some(log) = self.state.borrow().intent().cloned() else {
            return Err(IntentError::Dev(DevError::Dead));
        };
        let res = log.set_clean_shutdown().await;
        self.classify_intent_result(install_gen, res, false)
            .map(|_| ())
    }

    // ---- payload IO -------------------------------------------------------

    /// Acquire a borrowed [`WritableParity`] capability lease iff this parity
    /// slot is currently `Healthy` or `Syncing`.
    pub(crate) fn as_writable(&self) -> Option<WritableParity<'_, D>> {
        if self.state.borrow().dev().is_some() {
            Some(WritableParity {
                disk: self,
                install_gen: self.install_gen.get(),
            })
        } else {
            None
        }
    }

    /// Acquire a borrowed [`HealthyParity`] capability lease iff this parity
    /// slot is currently strictly `Healthy`.
    pub(crate) fn as_healthy(&self) -> Option<HealthyParity<'_, D>> {
        if matches!(&*self.state.borrow(), ParitySlotState::Healthy { .. }) {
            Some(HealthyParity {
                disk: self,
                install_gen: self.install_gen.get(),
            })
        } else {
            None
        }
    }

    /// Write a synced chunk onto a `Syncing` parity slot.
    pub(crate) async fn write_syncing<B: AsRef<MaybeFilled<ShardMeta>>>(
        &self,
        off: u64,
        slot: &ShardSlot<B>,
    ) -> DevResult<()> {
        let buf = slot
            .reconstructed_buf(SlotId::Parity(self.kind), off, slot.len())
            .unwrap_or_else(|| {
                panic!(
                    "write_syncing requires Reconstructed shard for {:?} at off {off}",
                    self.kind
                )
            });
        let install_gen = self.install_gen.get();
        let dev = match &*self.state.borrow() {
            ParitySlotState::Syncing { dev, .. } => Rc::clone(dev),
            ParitySlotState::Healthy { .. } | ParitySlotState::Failed | ParitySlotState::Absent => {
                return Err(DevError::Dead);
            }
        };
        self.write_pinned_dev(install_gen, dev, off, buf).await
    }

    /// Flush a `Syncing` parity slot before promoting it to `Healthy`.
    pub(crate) async fn flush_syncing(&self) -> DevResult<()> {
        let install_gen = self.install_gen.get();
        let dev = match &*self.state.borrow() {
            ParitySlotState::Syncing { dev, .. } => Rc::clone(dev),
            ParitySlotState::Healthy { .. } | ParitySlotState::Failed | ParitySlotState::Absent => {
                return Err(DevError::Dead);
            }
        };
        self.flush_pinned_dev(install_gen, dev).await
    }

    fn read_pinned_dev<M>(
        &self,
        install_gen: u64,
        dev: Option<Rc<D>>,
        off: u64,
        buf: &mut MaybeFilled<M>,
        meta: M,
    ) -> impl std::future::Future<Output = DevResult<()>> {
        run_metered_pinned_read(
            &self.metrics,
            off,
            dev,
            install_gen,
            &self.install_gen,
            buf,
            meta,
            |e| self.mark_failed(e),
        )
    }

    fn write_pinned_dev(
        &self,
        install_gen: u64,
        dev: Rc<D>,
        off: u64,
        buf: &AlignedBuf,
    ) -> impl std::future::Future<Output = DevResult<()>> {
        run_metered_pinned_io(
            &self.metrics,
            IoOpKind::Write,
            off,
            buf.len() as u64,
            dev,
            install_gen,
            &self.install_gen,
            |e| self.mark_failed(e),
            async move |d| d.write_at(off, buf).await,
        )
    }

    fn flush_pinned_dev(
        &self,
        install_gen: u64,
        dev: Rc<D>,
    ) -> impl std::future::Future<Output = DevResult<()>> {
        run_metered_pinned_io(
            &self.metrics,
            IoOpKind::Flush,
            0,
            0,
            dev,
            install_gen,
            &self.install_gen,
            |e| self.mark_failed(e),
            async |d| d.flush().await,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::intent::IntentParams;
    use crate::test_support::{MemDev, TokenDev, block_on};

    fn make_external_parity() -> (ParityDiskManager<MemDev>, MemDev) {
        let params = IntentParams::new([0x42; 16], [0x51; 16], 16 * 1024, 64);
        let intent_dev = MemDev::new(params.device_len_required() as usize);
        let log = block_on(IntentLog::create(intent_dev.clone(), params)).unwrap();
        let parity_dev = MemDev::new(64 * 1024);
        let mgr =
            ParityDiskManager::new_healthy(DiskRef::Parity(0), ParityKind::P, parity_dev, log);
        mgr.set_intent_location(IntentLocation::External);
        (mgr, intent_dev)
    }

    #[test]
    fn external_intent_transient_eagain_does_not_degrade() {
        let (mgr, intent_dev) = make_external_parity();
        let eagain = DevError::Io {
            errno: 11,
            transient: true,
        };

        intent_dev.set_fail_write(Some(eagain));
        let err = block_on(mgr.mark_dirty(0..1)).unwrap_err();
        assert_eq!(err, IntentError::Dev(eagain));
        assert!(
            !mgr.intent_degraded(),
            "transient EAGAIN must not latch intent_degraded"
        );
        assert_eq!(mgr.health(), DiskHealth::Healthy);

        // Clearing the transient error allows normal intent operations to succeed.
        intent_dev.set_fail_write(None);
        assert_eq!(
            block_on(mgr.mark_dirty(0..1)).unwrap(),
            MarkDirtyOutcome::Marked
        );
        assert!(!mgr.intent_degraded());
        assert!(mgr.is_dirty(0));

        intent_dev.set_fail_write(Some(eagain));
        let err = block_on(mgr.clear_dirty(&[0])).unwrap_err();
        assert_eq!(err, IntentError::Dev(eagain));
        assert!(!mgr.intent_degraded());
        assert_eq!(mgr.health(), DiskHealth::Healthy);
    }

    #[test]
    fn external_intent_fatal_eio_latches_degraded() {
        let eio = DevError::Io {
            errno: 5,
            transient: false,
        };

        // External fatal EIO latches intent_degraded and returns ExternalDegraded on mark_dirty.
        let (mgr, intent_dev) = make_external_parity();
        assert!(!mgr.has_dirty_regions());
        intent_dev.set_fail_write(Some(eio));
        assert_eq!(
            block_on(mgr.mark_dirty(0..1)).unwrap(),
            MarkDirtyOutcome::ExternalDegraded
        );
        assert!(mgr.intent_degraded());
        assert!(mgr.has_dirty_regions());
        assert!(!mgr.was_clean_shutdown());
        let rc = mgr.region_count();
        assert!(rc > 0);
        assert!(mgr.is_dirty(0));
        assert!(!mgr.is_dirty(rc));
        assert_eq!(mgr.dirty_regions(), (0..rc).collect::<Vec<_>>());
        assert_eq!(
            block_on(mgr.mark_dirty(rc..rc + 1)),
            Err(IntentError::RegionOutOfRange { region: rc })
        );
        assert_eq!(block_on(mgr.clear_dirty(&[0])), Ok(()));
        assert_eq!(block_on(mgr.set_clean_shutdown()), Ok(()));
        assert!(!mgr.was_clean_shutdown());
        assert!(mgr.has_dirty_regions());
        assert_eq!(mgr.health(), DiskHealth::Healthy);
    }

    fn make_token_pair() -> (TokenDev, Rc<()>, IntentLog<TokenDev>, Rc<()>, MemDev) {
        let params = IntentParams::new([0x42; 16], [0x51; 16], 16 * 1024, 4);
        let dev_tok = Rc::new(());
        let intent_tok = Rc::new(());
        let p_inner = MemDev::with_align(64 * 1024, 4096);
        let i_inner = MemDev::with_align(params.device_len_required() as usize, 4096);
        let p_dev = TokenDev::new(p_inner.clone(), Rc::clone(&dev_tok));
        let i_dev = TokenDev::new(i_inner, Rc::clone(&intent_tok));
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

        // 2. Syncing (replacement) -> cancel_syncing() drops both spare handles without bumping failed.
        let (sp_dev, sp_dev_tok, sp_log, sp_intent_tok, _) = make_token_pair();
        let evicted = mgr.install_replacement(sp_dev, sp_log);
        assert_eq!(evicted.failed, 1);
        assert_eq!(mgr.metrics().failed, 0);
        assert_eq!(mgr.health(), DiskHealth::Syncing);
        assert_eq!(Rc::strong_count(&sp_dev_tok), 2);
        assert_eq!(Rc::strong_count(&sp_intent_tok), 2);
        mgr.cancel_syncing();
        assert_eq!(mgr.health(), DiskHealth::Failed);
        assert_eq!(mgr.metrics().failed, 0);
        assert_eq!(Rc::strong_count(&sp_dev_tok), 1);
        assert_eq!(Rc::strong_count(&sp_intent_tok), 1);

        // 3. Syncing (replacement) -> promote -> mark_absent() drops both handles.
        let (sp2_dev, sp2_dev_tok, sp2_log, sp2_intent_tok, _) = make_token_pair();
        mgr.install_replacement(sp2_dev, sp2_log);
        assert!(mgr.promote_syncing_to_healthy());
        assert_eq!(mgr.health(), DiskHealth::Healthy);
        mgr.mark_absent();
        assert_eq!(mgr.health(), DiskHealth::Absent);
        assert_eq!(Rc::strong_count(&sp2_dev_tok), 1);
        assert_eq!(Rc::strong_count(&sp2_intent_tok), 1);

        // 3b. Syncing (newly added) -> promote preserves install_gen; new_syncing -> fail drops both handles.
        let (sy_dev, sy_dev_tok, sy_log, sy_intent_tok, _) = make_token_pair();
        let sync_mgr =
            ParityDiskManager::new_syncing(DiskRef::Parity(1), ParityKind::Q, sy_dev, sy_log);
        assert_eq!(sync_mgr.health(), DiskHealth::Syncing);
        assert_eq!(sync_mgr.install_gen(), 0);
        assert!(sync_mgr.promote_syncing_to_healthy());
        assert_eq!(sync_mgr.health(), DiskHealth::Healthy);
        assert_eq!(sync_mgr.install_gen(), 0);
        sync_mgr.fail();
        assert_eq!(sync_mgr.health(), DiskHealth::Failed);
        assert!(!sync_mgr.has_dev());
        assert!(!sync_mgr.has_intent());
        assert_eq!(Rc::strong_count(&sy_dev_tok), 1);
        assert_eq!(Rc::strong_count(&sy_intent_tok), 1);

        // 4. Fatal payload write error transitions to Failed and drops both handles.
        let (f_dev, f_dev_tok, f_log, f_intent_tok, f_inner) = make_token_pair();
        let mgr2 = ParityDiskManager::new_healthy(DiskRef::Parity(0), ParityKind::Q, f_dev, f_log);
        let eio = DevError::Io {
            errno: 5,
            transient: false,
        };
        f_inner.set_fail_write(Some(eio));
        let buf = AlignedBuf::new(4096);
        let lease = mgr2.as_writable().expect("writable lease");
        assert_eq!(block_on(lease.write(0, &buf)), Err(eio));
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

    #[test]
    fn parity_install_gen_preserves_across_promote_and_invalidates_across_replace() {
        let (p0, _, log0, _, _) = make_token_pair();
        let mgr = ParityDiskManager::new_healthy(DiskRef::Parity(0), ParityKind::P, p0, log0);
        assert_eq!(mgr.install_gen(), 0);

        let w0 = mgr.as_writable().expect("gen-0 writable");
        let h0 = mgr.as_healthy().expect("gen-0 healthy");
        assert!(w0.is_valid() && h0.is_valid());

        // Fail + install replacement spare increments install_gen and invalidates gen-0 leases.
        mgr.fail();
        assert_eq!(mgr.install_gen(), 0);
        assert!(!w0.is_valid() && !h0.is_valid());

        let (sp1, _, sp1_log, _, _) = make_token_pair();
        mgr.install_replacement(sp1, sp1_log);
        assert_eq!(mgr.install_gen(), 1);
        assert!(!w0.is_valid() && !h0.is_valid());
        assert!(mgr.as_healthy().is_none());

        // WritableParity acquired while Syncing stays valid across promote_syncing_to_healthy.
        let w1 = mgr.as_writable().expect("gen-1 writable");
        assert!(w1.is_valid());
        assert!(mgr.promote_syncing_to_healthy());
        assert_eq!(mgr.install_gen(), 1);
        assert!(w1.is_valid());
        assert!(!w0.is_valid() && !h0.is_valid());
        assert_eq!(
            block_on(w0.write(0, &AlignedBuf::new(4096))),
            Err(DevError::Dead)
        );
        block_on(w1.write(0, &AlignedBuf::new(4096))).unwrap();
    }

    #[test]
    fn late_parity_payload_and_intent_eio_after_replace_and_cancel_leaves_metrics_clean() {
        use crate::disk::managed::test_helpers::{IoGate, ParkedTokenDev};
        use crate::test_support::poll_once;

        let make_parked_pair = || {
            let params = IntentParams::new([0x42; 16], [0x51; 16], 16 * 1024, 4);
            let dev_tok = Rc::new(());
            let intent_tok = Rc::new(());
            let p_inner = MemDev::with_align(64 * 1024, 4096);
            let i_inner = MemDev::with_align(params.device_len_required() as usize, 4096);
            let p_read_gate = IoGate::new();
            let p_write_gate = IoGate::new();
            let i_write_gate = IoGate::new();
            let p_dev = ParkedTokenDev {
                inner: TokenDev::new(p_inner, Rc::clone(&dev_tok)),
                read_gate: Rc::clone(&p_read_gate),
                write_gate: Rc::clone(&p_write_gate),
            };
            let i_dev = ParkedTokenDev {
                inner: TokenDev::new(i_inner, Rc::clone(&intent_tok)),
                read_gate: IoGate::new(),
                write_gate: Rc::clone(&i_write_gate),
            };
            let log = block_on(IntentLog::create(i_dev, params)).unwrap();
            (
                p_dev,
                dev_tok,
                log,
                intent_tok,
                p_read_gate,
                p_write_gate,
                i_write_gate,
            )
        };

        let (p_a, dev_tok_a, log_a, intent_tok_a, p_rg, p_wg, i_wg) = make_parked_pair();
        let mgr = ParityDiskManager::new_healthy(DiskRef::Parity(0), ParityKind::P, p_a, log_a);
        mgr.set_intent_location(IntentLocation::External);

        // Arm gates and park a payload read, payload write, and intent mark_dirty on A.
        p_rg.arm();
        p_wg.arm();
        i_wg.arm();
        let lease_a = mgr.as_writable().expect("writable lease for A");
        let mut rbuf = MaybeFilled::new_unfilled(4096);
        let wbuf = AlignedBuf::new(4096);
        let mut r_fut = Box::pin(lease_a.read(0, &mut rbuf));
        let mut w_fut = Box::pin(lease_a.write(0, &wbuf));
        let mut m_fut = Box::pin(mgr.mark_dirty(0..1));
        assert!(poll_once(r_fut.as_mut()).is_pending());
        assert!(poll_once(w_fut.as_mut()).is_pending());
        assert!(poll_once(m_fut.as_mut()).is_pending());
        assert!(p_rg.parked.get() && p_wg.parked.get() && i_wg.parked.get());

        // Transition: fail -> install_replacement(B) -> cancel_syncing (current dev/intent are None!).
        mgr.fail();
        let (p_b, _, log_b, _, _, _, _) = make_parked_pair();
        mgr.install_replacement(p_b, log_b);
        mgr.cancel_syncing();
        assert_eq!(mgr.health(), DiskHealth::Failed);
        assert!(!mgr.has_dev() && !mgr.has_intent());
        assert_eq!(mgr.install_gen(), 1);

        // Release all retired A ops with fatal EIO.
        let eio = DevError::Io {
            errno: 5,
            transient: false,
        };
        p_rg.release(Err(eio));
        p_wg.release(Err(eio));
        i_wg.release(Err(eio));
        assert_eq!(block_on(r_fut), Err(eio));
        assert_eq!(block_on(w_fut), Err(eio));
        assert_eq!(
            block_on(m_fut).unwrap(),
            MarkDirtyOutcome::ParityFailedOrReplaced
        );

        let m = mgr.metrics();
        assert_eq!(m.read_errors, 0, "retired A read error leaked into metrics");
        assert_eq!(
            m.write_errors, 0,
            "retired A write error leaked into metrics"
        );
        assert_eq!(
            m.intent_errors, 0,
            "retired A intent error leaked into metrics"
        );
        assert_eq!(m.failed, 0, "retired A error must not bump failed counter");
        assert!(
            m.last_error.is_none(),
            "retired A error polluted last_error"
        );
        assert!(
            !mgr.intent_degraded(),
            "retired A external intent EIO must not latch intent_degraded"
        );
        assert_eq!(Rc::strong_count(&dev_tok_a), 1);
        assert_eq!(Rc::strong_count(&intent_tok_a), 1);
    }

    #[test]
    fn invalidated_parity_leases_reject_read_write_and_flush_with_dead() {
        let (p0, _, log0, _, _) = make_token_pair();
        let mgr = ParityDiskManager::new_healthy(DiskRef::Parity(0), ParityKind::P, p0, log0);
        let h0 = mgr.as_healthy().expect("gen-0 healthy lease");
        let w0 = mgr.as_writable().expect("gen-0 writable lease");

        let mut rbuf = MaybeFilled::new_unfilled(4096);
        let wbuf = AlignedBuf::new(4096);

        // 1. After fail(), read/write/flush all return DevError::Dead on both leases.
        mgr.fail();
        assert_eq!(block_on(h0.read(0, &mut rbuf)), Err(DevError::Dead));
        assert_eq!(block_on(h0.write(0, &wbuf)), Err(DevError::Dead));
        assert_eq!(block_on(h0.flush()), Err(DevError::Dead));
        assert_eq!(block_on(w0.read(0, &mut rbuf)), Err(DevError::Dead));
        assert_eq!(block_on(w0.write(0, &wbuf)), Err(DevError::Dead));
        assert_eq!(block_on(w0.flush()), Err(DevError::Dead));

        // 2. After installing and promoting a replacement (install_gen == 1),
        //    stale gen-0 leases still return DevError::Dead without polluting metrics.
        let (p1, _, log1, _, _) = make_token_pair();
        mgr.install_replacement(p1, log1);
        assert!(mgr.promote_syncing_to_healthy());
        assert_eq!(block_on(h0.read(0, &mut rbuf)), Err(DevError::Dead));
        assert_eq!(block_on(h0.write(0, &wbuf)), Err(DevError::Dead));
        assert_eq!(block_on(h0.flush()), Err(DevError::Dead));
        assert_eq!(block_on(w0.read(0, &mut rbuf)), Err(DevError::Dead));
        assert_eq!(block_on(w0.write(0, &wbuf)), Err(DevError::Dead));
        assert_eq!(block_on(w0.flush()), Err(DevError::Dead));

        let m = mgr.metrics();
        assert_eq!(m.read_errors, 0);
        assert_eq!(m.write_errors, 0);
        assert!(m.last_error.is_none());
    }

    #[test]
    fn stale_gen_clear_dirty_and_clean_shutdown_propagate_error_without_affecting_replacement() {
        use crate::disk::managed::test_helpers::{IoGate, ParkedTokenDev};
        use crate::test_support::poll_once;

        let make_parked = || {
            let params = IntentParams::new([0x42; 16], [0x51; 16], 16 * 1024, 4);
            let dev_tok = Rc::new(());
            let intent_tok = Rc::new(());
            let p_inner = MemDev::with_align(64 * 1024, 4096);
            let i_inner = MemDev::with_align(params.device_len_required() as usize, 4096);
            let i_write_gate = IoGate::new();
            let p_dev = ParkedTokenDev {
                inner: TokenDev::new(p_inner, Rc::clone(&dev_tok)),
                read_gate: IoGate::new(),
                write_gate: IoGate::new(),
            };
            let i_dev = ParkedTokenDev {
                inner: TokenDev::new(i_inner, Rc::clone(&intent_tok)),
                read_gate: IoGate::new(),
                write_gate: Rc::clone(&i_write_gate),
            };
            let log = block_on(IntentLog::create(i_dev, params)).unwrap();
            (p_dev, dev_tok, log, intent_tok, i_write_gate)
        };

        let eio = DevError::Io {
            errno: 5,
            transient: false,
        };

        // 1. Stale-gen `clear_dirty` returning EIO propagates `Err(IntentError::Dev(eio))`
        //    without failing or degrading the replacement spare at install_gen == 1.
        let (p_a, dev_tok_a, log_a, intent_tok_a, i_wg_a) = make_parked();
        let mgr = ParityDiskManager::new_healthy(DiskRef::Parity(0), ParityKind::P, p_a, log_a);
        assert_eq!(
            block_on(mgr.mark_dirty(0..1)).unwrap(),
            MarkDirtyOutcome::Marked
        );
        i_wg_a.arm();
        let mut clear_fut = Box::pin(mgr.clear_dirty(&[0]));
        assert!(poll_once(clear_fut.as_mut()).is_pending());
        assert!(i_wg_a.parked.get());

        mgr.fail();
        let (p_b, _, log_b, _, _) = make_parked();
        mgr.install_replacement(p_b, log_b);
        assert_eq!(mgr.install_gen(), 1);
        assert_eq!(mgr.health(), DiskHealth::Syncing);

        i_wg_a.release(Err(eio));
        assert_eq!(block_on(clear_fut), Err(IntentError::Dev(eio)));
        assert_eq!(mgr.health(), DiskHealth::Syncing);
        assert!(!mgr.intent_degraded());
        assert_eq!(mgr.metrics().intent_errors, 0);
        assert_eq!(mgr.metrics().failed, 0);
        assert_eq!(Rc::strong_count(&dev_tok_a), 1);
        assert_eq!(Rc::strong_count(&intent_tok_a), 1);

        // 2. Stale-gen `set_clean_shutdown` returning EIO likewise propagates
        //    `Err(IntentError::Dev(eio))` without affecting the replacement spare.
        let (p_c, dev_tok_c, log_c, intent_tok_c, i_wg_c) = make_parked();
        let mgr2 = ParityDiskManager::new_healthy(DiskRef::Parity(1), ParityKind::Q, p_c, log_c);
        i_wg_c.arm();
        let mut clean_fut = Box::pin(mgr2.set_clean_shutdown());
        assert!(poll_once(clean_fut.as_mut()).is_pending());
        assert!(i_wg_c.parked.get());

        mgr2.fail();
        let (p_d, _, log_d, _, _) = make_parked();
        mgr2.install_replacement(p_d, log_d);
        i_wg_c.release(Err(eio));
        assert_eq!(block_on(clean_fut), Err(IntentError::Dev(eio)));
        assert_eq!(mgr2.health(), DiskHealth::Syncing);
        assert!(!mgr2.intent_degraded());
        assert_eq!(mgr2.metrics().intent_errors, 0);
        assert_eq!(mgr2.metrics().failed, 0);
        assert_eq!(Rc::strong_count(&dev_tok_c), 1);
        assert_eq!(Rc::strong_count(&intent_tok_c), 1);
    }

    #[test]
    fn parity_accessors_report_len_io_align_and_absent_state() {
        let params = IntentParams::new([0x42; 16], [0x51; 16], 16 * 1024, 8);
        let make_log = || {
            let idev = MemDev::with_align(params.device_len_required() as usize, 4096);
            block_on(IntentLog::create(idev, params.clone())).unwrap()
        };

        let healthy = ParityDiskManager::new_healthy(
            DiskRef::Parity(0),
            ParityKind::P,
            MemDev::with_align(64 * 1024, 4096),
            make_log(),
        );
        assert_eq!(healthy.len(), 64 * 1024);
        assert_eq!(healthy.io_align(), 4096);
        assert!(healthy.healthy());
        assert!(!healthy.is_absent());

        healthy.mark_absent();
        assert!(!healthy.healthy());
        assert!(healthy.is_absent());
        assert_eq!(healthy.len(), 64 * 1024);
        assert_eq!(healthy.io_align(), 4096);

        healthy.install_replacement(MemDev::with_align(128 * 1024, 512), make_log());
        assert!(!healthy.is_absent());
        assert!(!healthy.healthy());
        assert_eq!(healthy.health(), DiskHealth::Syncing);
        assert_eq!(healthy.len(), 128 * 1024);
        assert_eq!(healthy.io_align(), 512);

        let absent =
            ParityDiskManager::<MemDev>::new_absent(DiskRef::Parity(1), ParityKind::Q, 32768, 4096);
        assert_eq!(absent.len(), 32768);
        assert_eq!(absent.io_align(), 4096);
        assert!(absent.is_absent());
        assert!(!absent.healthy());

        let failed =
            ParityDiskManager::<MemDev>::new_failed(DiskRef::Parity(2), ParityKind::R, 16384, 512);
        assert_eq!(failed.len(), 16384);
        assert_eq!(failed.io_align(), 512);
        assert!(!failed.is_absent());
        assert!(!failed.healthy());
    }

    #[test]
    fn write_zeros_writes_zeroed_buf() {
        let (p0, _, log0, _, _) = make_token_pair();
        let mgr = ParityDiskManager::new_healthy(DiskRef::Parity(0), ParityKind::P, p0, log0);
        let lease = mgr.as_writable().expect("writable lease");
        let zeros = ZeroedBuf::new(4096);
        block_on(lease.write_zeros(0, &zeros)).unwrap();
    }
}
