//! Linux userspace datapath, `ublk` device shell, and storage discovery engine
//! for Ferraid.
//!
//! Bridges kernel `/dev/ublkb*` block queues ([`ublk`]) to a single-threaded
//! `io_uring` coordinator ([`coordinator`], [`io`]) running monomorphized
//! `ArrayCore<MeteredUringDev>` with zero `dyn Trait` on the I/O hot path,
//! edge-triggered eventfd mailboxes, lock-free status/telemetry peeking
//! (`PeekHandle`), and `UBLK_F_USER_RECOVERY` crash reattach.
//!
//! Also owns Linux storage mechanics ([`disk`]): centralized `O_DIRECT | O_EXCL`
//! with `flock` backing opens, pure-Rust UEFI GPT slicing/formatting/adoption,
//! equal host `config.img` replicas, dedicated/external parity intent logs,
//! `checkpoints.state` checkpoints, mountinfo tracking, preflight/planning, and
//! two-phase lockless-consensus to exclusive-claim pool assembly.

#![allow(async_fn_in_trait)]

pub mod coordinator;
pub mod disk;
pub mod io;
#[cfg(any(test, feature = "test-utils"))]
pub mod test_support;
#[cfg(any(test, feature = "test-utils"))]
pub use test_support::extract_production_lines;
pub mod ublk;
