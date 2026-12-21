//! Deterministic simulation harness for ferraid.
//!
//! Provides in-memory mock block devices with fault injection (`SimDev`), a
//! seeded single-threaded deterministic executor (`SimExecutor`), and seed
//! utilities. The fuzz workload generator and oracle build on these later.
//!
//! Determinism rules: no wall clock, no OS entropy, no thread pools. All
//! randomness flows from a master seed through labeled sub-streams
//! (ChaCha8Rng); `SmallRng` is banned in this crate.

pub mod config_2pc_fuzz;
pub mod dev;
pub mod exec;
pub mod fuzz;
pub mod parity_fuzz;
pub mod parser_fuzz;
pub mod seed;
pub mod sim_fuzz;
pub mod summary;
pub mod testkit;

pub use dev::{
    CorruptionRecord, DEFAULT_ATOMIC_UNIT, FaultAction, FaultFires, OpKind, SimDev, SimDevSnapshot,
};
pub use exec::{
    MAX_INLINE_REENTRANT_DEPTH, RunOutcome, SimExecutor, StepOutcome, TaskId, YieldNow, yield_now,
};
pub use fuzz::FuzzProfile;
pub use seed::{TestSeed, fresh_entropy_seed, sim_test_seed, substream};
