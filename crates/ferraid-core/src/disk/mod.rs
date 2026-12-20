//! Disk-centric managers for the array core.
//!
//! Each physical disk of the array owns its device, cached length, health
//! state, and per-disk metrics, and classifies its own IO failures:
//! - [`DataDiskManager`] embeds [`ManagedDisk`] and enforces the data-role
//!   write policy (`accepts_guest_writes` == `Healthy`).
//! - [`ParityDiskManager`] owns an algebraic [`ParitySlotState`] (so `Failed`
//!   and `Absent` parity slots hold zero `dev` or `intent` handles by
//!   construction) and keeps `Rc<Cell<DiskMetrics>>` outside its `RefCell` for
//!   zero-conflict [`IntentMeteredDev`] metering.
//! - `ArrayCore` orchestrates across the two typed vectors and sums per-disk
//!   metrics on demand.

pub mod data;
pub mod managed;
pub mod metrics;
pub mod parity;

pub use data::DataDiskManager;
pub use managed::ManagedDisk;
pub use metrics::{CoreDiskError, DevErrorClass, DiskMetrics, IoOpKind};
pub use parity::{
    ExternalIntentErrorPolicy, IntentLocation, IntentMeteredDev, ParityDiskManager, ParitySlotState,
};
