//! Control-plane orchestration, offline pool administration, and dual-socket
//! Unix IPC for Ferraid.
//!
//! Bridges `ferraid-datapath` and `ferraid-proto` into:
//! - [`admin`]: uniform `OfflineOp` (`preview -> confirm -> lock & apply`)
//!   workflows for pool creation, import, grow, remove, rename, recover,
//!   rebind, and metadata wipe.
//! - [`control`]: `PoolService` worker lifecycle (`ferraid serve <PoolGuid>`,
//!   `up`, mount-aware phased `down`, orphan cleanup, `udev-link`,
//!   `WatchdogGuard`, pure-Rust `sd_notify`), the dual-socket NDJSON IPC reactor
//!   (`admin.sock` `0600` / `mon.sock` `0660 root:ferraid-mon`), embedded
//!   systemd/udev/tmpfiles installation, and `downcast_ref`-only error
//!   classification (`ExitClass`, `CliExitError`, `classify_error`).

#![allow(async_fn_in_trait)]

pub mod admin;
pub mod control;
#[cfg(any(test, feature = "test-utils"))]
pub mod test_support;
