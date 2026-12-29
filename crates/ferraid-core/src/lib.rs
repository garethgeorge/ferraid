//! Pure, deterministic RAID engine, cooperative async primitives, and sealed
//! metadata formats for Ferraid.
//!
//! All I/O is monomorphized over [`blockdev::BlockDev`] with zero `dyn Trait` on
//! the hot path and strict single-threaded purity (no task spawning, no wall
//! clock, no OS entropy, no `HashMap` order dependence, and no `Drop` durability
//! side effects), allowing the same engine to drive Linux `io_uring` in
//! production and seed-reproducible simulation in `ferraid-sim`.
//!
//! Module map: [`mod@array`] (RMW datapath, recovery, rebuild, scrub, verify),
//! [`disk`] (algebraic slot managers and metrics), [`blockdev`] / [`file_dev`]
//! (I/O trait, aligned buffer pools, cold-path file backend), [`layout`] /
//! [`disk_ref`] / [`parity`] (positional geometry and `GF(2^8)` P/Q/R codec),
//! [`sync`] (clock-free `AsyncMutex`, FIFO `RangeLockTable`, drain-all `join`),
//! and [`mod@format`] / [`meta`] / [`config_store`] / [`intent`] / [`checkpoints`]
//! (v2 `SealedFrame` XXH3-128 containers, `ciborium` CBOR schemas, generalized
//! `AbSlot` A/B pairs, 1-phase config mirror, write-intent logs, and unified
//! resumable task checkpoints).

#![allow(async_fn_in_trait)]

pub mod array;
pub(crate) mod bitset;
pub mod blockdev;
pub mod checkpoints;
pub mod config_store;
pub mod disk;
pub mod disk_ref;
pub mod file_dev;
pub mod format;
pub mod intent;
pub mod layout;
pub mod meta;
pub use ferraid_parity as parity;
pub mod sync;
#[cfg(any(test, feature = "test-utils"))]
pub mod test_seed;
#[cfg(test)]
pub(crate) mod test_support;
