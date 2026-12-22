//! Disk-centric managers for the array core.
//!
//! Each physical disk of the array owns its device, cached length, algebraic
//! slot state, monotonic `install_gen`, and per-disk metrics, and classifies
//! its own IO failures:
//! - `DataDiskManager` owns an algebraic `DataSlotState` (so `Failed` and
//!   `Absent` slots hold zero handles by construction, while
//!   `FailedForRecovery` retains a handle only until recovery completes) and
//!   enforces the data-role write policy (`accepts_guest_writes` == `Healthy`)
//!   via borrowed `HealthyData` leases and role-specific I/O methods.
//! - [`ParityDiskManager`] owns an algebraic `ParitySlotState` (so `Failed`
//!   and `Absent` parity slots hold zero `dev` or `intent` handles by
//!   construction), keeps `Rc<Cell<DiskMetrics>>` outside its `RefCell` for
//!   zero-conflict [`IntentMeteredDev`] metering, and gates payload I/O via
//!   borrowed `WritableParity` and `HealthyParity` leases.
//! - `ArrayCore` orchestrates across the two typed vectors and sums per-disk
//!   metrics on demand.

pub mod data;
pub mod managed;
pub mod metrics;
pub mod parity;

pub(crate) use data::DataDiskManager;
pub use metrics::{CoreDiskError, DevErrorClass, DiskMetrics, IoOpKind};
pub use parity::{ExternalIntentErrorPolicy, IntentLocation, IntentMeteredDev, ParityDiskManager};
pub(crate) use parity::{HealthyParity, WritableParity};
