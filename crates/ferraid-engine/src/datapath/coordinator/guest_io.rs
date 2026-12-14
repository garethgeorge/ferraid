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
//! - Normal healthy reads/writes perform zero `CoreStateSnapshot` publications
//!   or transition pushes; only rare fault/intent-degraded transitions,
//!   degraded-mode reconstructions, and explicit `Flush` / `Settle` barriers
//!   refresh the published snapshot immediately.

use std::rc::Rc;
use std::sync::Arc;
use std::sync::mpsc;

use ferraid_core::array::{ArrayError, DiskHealth};
use ferraid_core::blockdev::AlignedBuf;
use ferraid_core::meta::MemberRole;

use super::mailbox::{IoReply, QueueBridge, VdevOp};
use super::{CoordState, Core};
use crate::storage::host_config::DEFAULT_MIRROR_DRAIN_TIMEOUT;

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
        if self.recovery.running() {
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
        if self.read_only {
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
        let state = Rc::clone(self);
        self.spawn(async move {
            let (result, data) = handle_io(&state.core, vdev, op).await;
            // On normal healthy reads/writes, avoid heap allocations or snapshot
            // publications; only inspect transitions and publish immediately on
            // barriers (Flush), degraded-read reconstructions, errors, or any
            // newly failed disk / degraded intent transition (even when parity
            // redundancy absorbed the fault and `result > 0`).
            let health_changed = state.core.failed_disk_count() != state.last_failed_count.get();
            let intent_changed =
                state.core.intent_degraded_count() != state.last_intent_degraded_count.get();
            if health_changed || result < 0 {
                state.check_state_transition();
            }
            if intent_changed {
                state.check_intent_degraded_transitions();
            }
            if is_flush || is_degraded_read || result < 0 || health_changed || intent_changed {
                state.publish_core_snapshot();
            }
            reply.complete(IoReply { tag, result, data });
        });
    }

    pub(super) fn on_settle(self: &Rc<Self>, done: mpsc::Sender<Result<(), String>>) {
        if self.recovery.running() {
            let _ = done.send(Err("array is recovering".into()));
            return;
        }
        if self.read_only {
            let _ = done.send(Ok(()));
            return;
        }
        let state = Rc::clone(self);
        self.spawn(async move {
            let res = state.core.settle().await.map_err(|e| e.to_string());
            let res = match res {
                Ok(()) => {
                    // Drain any queued background secondary config mirrors so a
                    // settled array has consistent host + secondary replicas.
                    let _ = state
                        .config
                        .drain_mirrors_async(DEFAULT_MIRROR_DRAIN_TIMEOUT)
                        .await;
                    if state.clean_flag_only {
                        let meta_dir = state
                            .intent_log_dir
                            .clone()
                            .unwrap_or_else(|| state.config.host_pool_dir());
                        let (doc, seqno) = state.config.current();
                        let n_parity = doc.members_of(MemberRole::Parity).count();
                        let any_intent_degraded =
                            (0..n_parity).any(|j| state.core.parity_intent_degraded(j));
                        if !any_intent_degraded && state.core.dirty_region_union().is_empty() {
                            let mark_res = state
                                .run_offload(move || {
                                    crate::storage::host_config::mark_clean_on_shutdown(
                                        &meta_dir, seqno,
                                    )
                                    .map_err(|e| {
                                        format!("mark clean_state.json clean on shutdown: {e:#}")
                                    })
                                })
                                .await;
                            match mark_res {
                                Ok(Ok(())) => {}
                                Ok(Err(msg)) => {
                                    state.publish_core_snapshot();
                                    let _ = done.send(Err(msg));
                                    return;
                                }
                                Err(e) => {
                                    state.publish_core_snapshot();
                                    let _ = done.send(Err(format!(
                                        "offload mark_clean_on_shutdown failed: {e}"
                                    )));
                                    return;
                                }
                            }
                        } else {
                            log::warn!(
                                "skipping clean_state.json clean mark (intent_degraded={} dirty={})",
                                any_intent_degraded,
                                state.core.dirty_region_union().count_ones()
                            );
                        }
                    }
                    Ok(())
                }
                Err(e) => Err(e),
            };
            state.publish_core_snapshot();
            let _ = done.send(res);
        });
    }
}
