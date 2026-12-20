//! Disk-centric managers for the array core.
//!
//! Each physical disk of the array is an object that owns its device, cached
//! length, health state, and per-disk metrics, and that classifies its own IO
//! failures. [`ManagedDisk`] is the shared base (device + health + metrics +
//! guarded IO); `DataDiskManager` and `ParityDiskManager` embed one by
//! composition and add role-specific behavior. `ArrayCore` orchestrates across
//! the two typed vectors and sums per-disk metrics on demand.

pub mod data;
pub mod managed;
pub mod metrics;
pub mod parity;

pub use data::DataDiskManager;
pub use managed::ManagedDisk;
pub use metrics::{CoreDiskError, DevErrorClass, DiskMetrics, IoOpKind};
pub use parity::{ExternalIntentErrorPolicy, IntentLocation, IntentMeteredDev, ParityDiskManager};
