//! A managed data disk: a [`ManagedDisk`] plus the data-role write policy.
//!
//! The guest-write gate is [`DataDiskManager::accepts_guest_writes`] == healthy:
//! a Failed **or Rebuilding** data vdev REJECTS guest writes (an RMW old-data
//! read from an unfilled rebuilding spare would fold garbage into shared parity
//! — permanent damage). There is deliberately no parity-style "keep taking
//! delta writes while rebuilding" method here: that asymmetry (see
//! [`super::ParityDiskManager::accepts_writes`]) must never be unified, and the
//! type system now enforces it — the parity rule is unspeakable on a data disk.
//!
//! Shared device/health/metric/IO methods are reached through `Deref` to the
//! embedded [`ManagedDisk`].

use std::ops::Deref;

use crate::blockdev::BlockDev;
use crate::disk::ManagedDisk;
use crate::disk_ref::DiskRef;
use crate::parity::DataSlot;

pub(crate) struct DataDiskManager<D: BlockDev> {
    disk: ManagedDisk<D>,
    slot: DataSlot,
}

impl<D: BlockDev> DataDiskManager<D> {
    pub(crate) fn with_slot(id: DiskRef, slot: DataSlot, dev: D) -> Self {
        Self {
            disk: ManagedDisk::new(id, dev),
            slot,
        }
    }

    /// Construct a permanently failed data slot with no backing device handle.
    /// Starts in [`DiskHealth::Failed`](crate::array::DiskHealth::Failed) with
    /// `failed == 1`.
    pub(crate) fn new_failed(id: DiskRef, slot: DataSlot, len: u64, io_align: u32) -> Self {
        Self {
            disk: ManagedDisk::new_failed(id, len, io_align),
            slot,
        }
    }

    /// Construct a present-but-`Failed` data slot whose device handle is
    /// retained solely for `recover()` to read frozen bytes before dropping it.
    pub(crate) fn new_failed_for_recovery(id: DiskRef, slot: DataSlot, dev: D) -> Self {
        Self {
            disk: ManagedDisk::new_failed_for_recovery(id, dev),
            slot,
        }
    }

    /// Construct an absent data slot with no backing device handle. Starts in
    /// [`DiskHealth::Absent`](crate::array::DiskHealth::Absent) with
    /// `failed == 1` so recovery reconstructs it from survivors.
    pub(crate) fn new_absent(id: DiskRef, slot: DataSlot, len: u64, io_align: u32) -> Self {
        Self {
            disk: ManagedDisk::new_absent(id, len, io_align),
            slot,
        }
    }

    pub fn slot(&self) -> DataSlot {
        self.slot
    }

    /// Guest writes are accepted only while healthy — a Failed or Rebuilding
    /// data vdev rejects them.
    pub(crate) fn accepts_guest_writes(&self) -> bool {
        self.disk.healthy()
    }
}

impl<D: BlockDev> Deref for DataDiskManager<D> {
    type Target = ManagedDisk<D>;
    fn deref(&self) -> &ManagedDisk<D> {
        &self.disk
    }
}
