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

pub struct DataDiskManager<D: BlockDev> {
    disk: ManagedDisk<D>,
}

impl<D: BlockDev> DataDiskManager<D> {
    pub fn new(id: DiskRef, dev: D) -> Self {
        Self {
            disk: ManagedDisk::new(id, dev),
        }
    }

    pub fn disk(&self) -> &ManagedDisk<D> {
        &self.disk
    }

    /// Guest writes are accepted only while healthy — a Failed or Rebuilding
    /// data vdev rejects them.
    pub fn accepts_guest_writes(&self) -> bool {
        self.disk.healthy()
    }
}

impl<D: BlockDev> Deref for DataDiskManager<D> {
    type Target = ManagedDisk<D>;
    fn deref(&self) -> &ManagedDisk<D> {
        &self.disk
    }
}
