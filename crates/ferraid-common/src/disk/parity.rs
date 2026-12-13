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
//! `RefCell<IntentLog>`; shared device/health/metric/IO methods are reached
//! through `Deref` to the embedded [`ManagedDisk`].

use std::cell::RefCell;
use std::ops::{Deref, Range};
use std::rc::Rc;

use crate::bitset::Bitset;
use crate::blockdev::{BlockDev, DevError};
use crate::disk::ManagedDisk;
use crate::disk_ref::DiskRef;
use crate::intent::{IntentError, IntentLog};

pub struct ParityDiskManager<D: BlockDev, M: BlockDev = D> {
    disk: ManagedDisk<D>,
    /// This disk's own write-intent log, `Rc`-wrapped inside a `RefCell` so
    /// every async intent method clones the `Rc` and drops the `RefCell`
    /// borrow BEFORE `.await` — `replace_log` is therefore infallible and no
    /// borrow ever crosses a suspension point. `None` is only used for parity
    /// slots booted already `Failed` (avoiding IO to dead disks or stand-ins).
    intent: RefCell<Option<Rc<IntentLog<M>>>>,
}

impl<D: BlockDev, M: BlockDev> ParityDiskManager<D, M> {
    pub fn new(id: DiskRef, dev: D, intent: IntentLog<M>) -> Self {
        Self {
            disk: ManagedDisk::new(id, dev),
            intent: RefCell::new(Some(Rc::new(intent))),
        }
    }

    /// Construct a parity slot with NO opened intent log (used for parity
    /// members that are already `Failed` at boot — including dead drives and
    /// inert stand-ins — so boot issues zero IO to them). Starts `Failed`
    /// immediately so no IO path can touch it until replaced.
    pub fn new_failed_without_intent(id: DiskRef, dev: D) -> Self {
        let disk = ManagedDisk::new(id, dev);
        disk.fail();
        Self {
            disk,
            intent: RefCell::new(None),
        }
    }

    pub fn disk(&self) -> &ManagedDisk<D> {
        &self.disk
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
        self.intent
            .borrow()
            .as_ref()
            .is_some_and(|l| l.was_clean_shutdown())
    }

    pub fn is_dirty(&self, region: u64) -> bool {
        self.intent
            .borrow()
            .as_ref()
            .is_some_and(|l| l.is_dirty(region))
    }

    pub fn dirty_regions(&self) -> Vec<u64> {
        self.intent
            .borrow()
            .as_ref()
            .map_or_else(Vec::new, |l| l.dirty_regions())
    }

    pub fn union_dirty_into(&self, acc: &mut Bitset) {
        if let Some(log) = self.intent.borrow().as_ref() {
            log.union_dirty_into(acc);
        }
    }

    fn classify_intent_result(&self, res: Result<(), IntentError>) -> Result<(), IntentError> {
        if let Err(IntentError::Dev(e)) = &res {
            self.disk.record_io_error(e, true);
        }
        res
    }

    pub async fn mark_dirty(&self, regions: Range<u64>) -> Result<(), IntentError> {
        let Some(log) = self.intent.borrow().clone() else {
            return Err(IntentError::Dev(DevError::Dead));
        };
        let res = log.mark_dirty(regions).await;
        self.classify_intent_result(res)
    }

    pub async fn clear_dirty(&self, regions: &[u64]) -> Result<(), IntentError> {
        let Some(log) = self.intent.borrow().clone() else {
            return Err(IntentError::Dev(DevError::Dead));
        };
        let res = log.clear_dirty(regions).await;
        self.classify_intent_result(res)
    }

    pub async fn set_clean_shutdown(&self) -> Result<(), IntentError> {
        let Some(log) = self.intent.borrow().clone() else {
            return Err(IntentError::Dev(DevError::Dead));
        };
        let res = log.set_clean_shutdown().await;
        self.classify_intent_result(res)
    }

    /// Swap in a fresh intent log during parity replace. Always succeeds
    /// because no async intent method holds a `RefCell` borrow across `.await`.
    #[must_use]
    pub fn replace_log(&self, new: IntentLog<M>) -> bool {
        *self.intent.borrow_mut() = Some(Rc::new(new));
        true
    }
}

impl<D: BlockDev, M: BlockDev> Deref for ParityDiskManager<D, M> {
    type Target = ManagedDisk<D>;
    fn deref(&self) -> &ManagedDisk<D> {
        &self.disk
    }
}
