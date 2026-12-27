//! Guest data path handlers (`on_io`, `handle_io`, `on_settle`) on
//! `ferraid-coord`.
//!
//! Zero-allocation guest buffer contract:
//! - Both `VdevOp::Read { off, buf }` and `VdevOp::Write { off, data }` arrive
//!   carrying a caller-pooled `AlignedBuf` checked out from the ublk queue
//!   thread's `ScratchPool`.
//! - `handle_io` serves `VdevOp::Read` directly into `buf` (zero
//!   `AlignedBuf::new` per guest READ) and ALWAYS returns `Some(buf)` in
//!   `IoReply::data` on BOTH success and error so the queue recycles it
//!   immediately.
//! - Normal healthy reads/writes/flushes perform zero `CoreSnapshot`
//!   publications; only rare fault/intent-degraded transitions, degraded-mode
//!   reconstructions, errors, and explicit `Settle` barriers refresh the
//!   published snapshot immediately.

use std::rc::Rc;
use std::sync::Arc;
use std::sync::mpsc;

use ferraid_core::array::{ArrayError, DiskHealth};
use ferraid_core::blockdev::AlignedBuf;

use super::mailbox::{IoReply, QueueBridge, VdevOp};
use super::{CoordState, Core};

fn err_to_result(e: &ArrayError) -> i32 {
    match e {
        ArrayError::InvalidRequest | ArrayError::NoSuchDevice => -libc::EINVAL,
        _ => -libc::EIO,
    }
}

pub(super) async fn handle_io(core: &Core, vdev: usize, op: VdevOp) -> (i32, Option<AlignedBuf>) {
    match op {
        VdevOp::Read { off, mut buf } => {
            let len = buf.len() as i32;
            let result = match core.read(vdev, off, &mut buf).await {
                Ok(()) => len,
                Err(e) => {
                    log::warn!("read vdev {vdev} off {off}: {e}");
                    err_to_result(&e)
                }
            };
            (result, Some(buf))
        }
        VdevOp::Write { off, data } => {
            let result = match core.write(vdev, off, &data).await {
                Ok(()) => data.len() as i32,
                Err(e) => {
                    log::warn!("write vdev {vdev} off {off}: {e}");
                    err_to_result(&e)
                }
            };
            (result, Some(data))
        }
        VdevOp::Flush => match core.flush(vdev).await {
            Ok(()) => (0, None),
            Err(e) => {
                log::warn!("flush vdev {vdev}: {e}");
                (err_to_result(&e), None)
            }
        },
    }
}

impl CoordState {
    pub(super) fn on_io(
        self: &Rc<Self>,
        vdev: usize,
        tag: u16,
        op: VdevOp,
        reply: Arc<QueueBridge>,
    ) {
        if self.jobs.recovery.running() {
            debug_assert!(false, "guest IO during recovery (no vdevs should exist)");
            let data = match op {
                VdevOp::Read { buf, .. } => Some(buf),
                VdevOp::Write { data, .. } => Some(data),
                VdevOp::Flush => None,
            };
            reply.complete(IoReply {
                tag,
                result: -libc::EIO,
                data,
            });
            return;
        }
        if self.boot.read_only {
            match op {
                VdevOp::Write { data, .. } => {
                    reply.complete(IoReply {
                        tag,
                        result: -libc::EROFS,
                        data: Some(data),
                    });
                    return;
                }
                VdevOp::Flush => {
                    reply.complete(IoReply {
                        tag,
                        result: 0,
                        data: None,
                    });
                    return;
                }
                VdevOp::Read { .. } => {}
            }
        }
        let is_flush = matches!(op, VdevOp::Flush);
        let is_degraded_read = matches!(op, VdevOp::Read { .. })
            && self
                .core
                .data_health(vdev)
                .is_some_and(|h| h != DiskHealth::Healthy);
        let guest_io_guard = self.jobs.enter_guest_io();
        let state = Rc::clone(self);
        self.spawn(async move {
            let _guest_io_guard = guest_io_guard;
            let (mut result, data) = handle_io(&state.core, vdev, op).await;
            if is_flush
                && result == 0
                && let Err(e) = state.ensure_failed_data_persisted().await
            {
                log::warn!("flush vdev {vdev} failed-member persistence barrier: {e}");
                result = -libc::EIO;
            }
            // On normal healthy reads/writes/flushes, avoid snapshot
            // allocations; only sync transitions and publish immediately on
            // degraded-read reconstructions, errors, or any newly failed disk /
            // degraded intent transition (even when parity redundancy absorbed
            // the fault and `result > 0`).
            let health_changed = state
                .transitions
                .health_gen_changed(state.core.health_transition_gen());
            let intent_changed = state
                .transitions
                .intent_degraded_gen_changed(state.core.intent_degraded_gen());
            if health_changed || result < 0 {
                state.sync_array_state();
            }
            if intent_changed {
                state.sync_intent_degraded();
            }
            if is_degraded_read || result < 0 || health_changed || intent_changed {
                state.publish_snapshot();
            }
            reply.complete(IoReply { tag, result, data });
        });
    }

    pub(super) fn on_settle(self: &Rc<Self>, done: mpsc::Sender<Result<(), String>>) {
        if self.jobs.recovery.running() {
            let _ = done.send(Err("array is recovering".into()));
            return;
        }
        if self.boot.read_only {
            let _ = done.send(Ok(()));
            return;
        }
        let state = Rc::clone(self);
        self.spawn(async move {
            // Persist any runtime-failed data member to `ConfigMirror` BEFORE
            // `core.settle()` clears dirty bits and writes `clean_shutdown = 1`,
            // so a clean reboot with the failed disk still attached cannot boot
            // "Healthy" with stale data and clean parity.
            let res = match state.ensure_failed_data_persisted().await {
                Ok(()) => state.core.settle().await.map_err(|e| e.to_string()),
                Err(e) => Err(e),
            };
            state.publish_snapshot();
            let _ = done.send(res);
        });
    }
}
