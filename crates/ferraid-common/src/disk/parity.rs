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

use crate::bitset::Bitset;
use crate::blockdev::BlockDev;
use crate::disk::ManagedDisk;
use crate::disk_ref::DiskRef;
use crate::intent::{IntentError, IntentLog};

pub struct ParityDiskManager<D: BlockDev, M: BlockDev = D> {
    disk: ManagedDisk<D>,
    /// This disk's own write-intent log. `RefCell` so `replace_log` can swap in
    /// a fresh log during replace; the only `borrow_mut` is that swap, gated on
    /// the disk being Failed and using `try_borrow_mut` (an in-flight mark on
    /// the dying disk surfaces as a retryable error, never a panic).
    intent: RefCell<IntentLog<M>>,
}

// The intent `Ref` is held across awaits in the mark/clear methods: the same
// single-threaded cooperative soundness argument as `ManagedDisk::dev` (the
// only `borrow_mut`, `replace_log`, is gated Failed + `try_borrow_mut`).
#[allow(clippy::await_holding_refcell_ref)]
impl<D: BlockDev, M: BlockDev> ParityDiskManager<D, M> {
    pub fn new(id: DiskRef, dev: D, intent: IntentLog<M>) -> Self {
        Self {
            disk: ManagedDisk::new(id, dev),
            intent: RefCell::new(intent),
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
        self.intent.borrow().params().region_count()
    }

    pub fn was_clean_shutdown(&self) -> bool {
        self.intent.borrow().was_clean_shutdown()
    }

    pub fn is_dirty(&self, region: u64) -> bool {
        self.intent.borrow().is_dirty(region)
    }

    pub fn dirty_regions(&self) -> Vec<u64> {
        self.intent.borrow().dirty_regions()
    }

    pub fn union_dirty_into(&self, acc: &mut Bitset) {
        self.intent.borrow().union_dirty_into(acc)
    }

    pub async fn mark_dirty(&self, regions: Range<u64>) -> Result<(), IntentError> {
        self.intent.borrow().mark_dirty(regions).await
    }

    pub async fn clear_dirty(&self, regions: &[u64]) -> Result<(), IntentError> {
        self.intent.borrow().clear_dirty(regions).await
    }

    pub async fn set_clean_shutdown(&self) -> Result<(), IntentError> {
        self.intent.borrow().set_clean_shutdown().await
    }

    /// Swap in a fresh intent log during parity replace. Returns `false`
    /// (retryable) if an in-flight mark on the dying disk still holds the
    /// borrow; `true` once the swap is done.
    #[must_use]
    pub fn replace_log(&self, new: IntentLog<M>) -> bool {
        let Ok(mut slot) = self.intent.try_borrow_mut() else {
            return false;
        };
        *slot = new;
        true
    }
}

impl<D: BlockDev, M: BlockDev> Deref for ParityDiskManager<D, M> {
    type Target = ManagedDisk<D>;
    fn deref(&self) -> &ManagedDisk<D> {
        &self.disk
    }
}
