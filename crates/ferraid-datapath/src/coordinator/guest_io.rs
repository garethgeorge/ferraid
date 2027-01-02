//! Guest data path handlers (`on_io`, `handle_io`, `on_settle`) on
//! `ferraid-coord`.
//!
//! Zero-allocation guest buffer contract:
//! - `VdevOp::Read { off, buf }` carries a caller-pooled write-only
//!   `UnfilledBuf` and `VdevOp::Write { off, data }` carries a filled
//!   `AlignedBuf`, both checked out from the ublk queue thread's `ScratchPool`.
//! - `handle_io` wraps `buf` into `MaybeFilled::from_unfilled(buf)`, serves
//!   `VdevOp::Read` directly into it (zero `AlignedBuf::new` per guest READ),
//!   and ALWAYS returns `Some(mf)` in `IoReply::data` on BOTH success and error
//!   so the queue recycles it immediately.
//! - Normal healthy reads/writes/flushes perform zero `CoreSnapshot`
//!   publications; only rare fault/intent-degraded transitions, degraded-mode
//!   reconstructions, errors, and explicit `Settle` barriers refresh the
//!   published snapshot immediately.

use std::rc::Rc;
use std::sync::Arc;
use std::sync::mpsc;

use ferraid_core::array::{ArrayError, DiskHealth};
use ferraid_core::blockdev::{AlignedBuf, MaybeFilled};

use super::faults::FailedDataPersistedProof;
use super::mailbox::{IoReply, QueueBridge, VdevOp};
use super::{CoordState, Core};

fn err_to_result(e: &ArrayError) -> i32 {
    match e {
        ArrayError::InvalidRequest | ArrayError::NoSuchDevice => -libc::EINVAL,
        _ => -libc::EIO,
    }
}

async fn exec_read(
    core: &Core,
    vdev: usize,
    off: u64,
    mut buf: MaybeFilled,
) -> (i32, Option<MaybeFilled>) {
    let len = buf.len() as i32;
    let result = match core.read(vdev, off, &mut buf).await {
        Ok(_) => len,
        Err(e) => {
            log::warn!("read vdev {vdev} off {off}: {e}");
            err_to_result(&e)
        }
    };
    (result, Some(buf))
}

async fn exec_write(
    core: &Core,
    vdev: usize,
    off: u64,
    data: AlignedBuf,
) -> (i32, Option<MaybeFilled>) {
    let result = match core.write(vdev, off, &data).await {
        Ok(()) => data.len() as i32,
        Err(e) => {
            log::warn!("write vdev {vdev} off {off}: {e}");
            err_to_result(&e)
        }
    };
    (result, Some(MaybeFilled::recycle(data)))
}

async fn exec_flush(core: &Core, vdev: usize) -> i32 {
    match core.flush(vdev).await {
        Ok(()) => 0,
        Err(e) => {
            log::warn!("flush vdev {vdev}: {e}");
            err_to_result(&e)
        }
    }
}

#[cfg(test)]
pub(super) async fn handle_io(core: &Core, vdev: usize, op: VdevOp) -> (i32, Option<MaybeFilled>) {
    match op {
        VdevOp::Read { off, buf } => {
            exec_read(core, vdev, off, MaybeFilled::from_unfilled(buf)).await
        }
        VdevOp::Write { off, data } => exec_write(core, vdev, off, data).await,
        VdevOp::Flush => (exec_flush(core, vdev).await, None),
    }
}

impl CoordState {
    fn finish_guest_io(
        &self,
        tag: u16,
        result: i32,
        data: Option<MaybeFilled>,
        is_degraded_read: bool,
        reply: &QueueBridge,
    ) {
        // On normal healthy reads/writes/flushes, avoid snapshot
        // allocations; only sync transitions and publish immediately on
        // degraded-read reconstructions, errors, or any newly failed disk /
        // degraded intent transition (even when parity redundancy absorbed
        // the fault and `result > 0`).
        let health_changed = self
            .transitions
            .health_gen_changed(self.core.health_transition_gen());
        let intent_changed = self
            .transitions
            .intent_degraded_gen_changed(self.core.intent_degraded_gen());
        if health_changed || result < 0 {
            self.sync_array_state();
        }
        if intent_changed {
            self.sync_intent_degraded();
        }
        if is_degraded_read || result < 0 || health_changed || intent_changed {
            self.publish_snapshot();
        }
        reply.complete(IoReply { tag, result, data });
    }

    fn finish_rw_guest_flush_ok(
        &self,
        tag: u16,
        _proof: FailedDataPersistedProof,
        reply: &QueueBridge,
    ) {
        self.finish_guest_io(tag, 0, None, false, reply);
    }

    async fn settle_core_after_persist(
        &self,
        _proof: FailedDataPersistedProof,
    ) -> Result<(), ArrayError> {
        self.core.settle().await
    }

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
                VdevOp::Read { buf, .. } => Some(MaybeFilled::from_unfilled(buf)),
                VdevOp::Write { data, .. } => Some(MaybeFilled::recycle(data)),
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
                        data: Some(MaybeFilled::recycle(data)),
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
        let guest_io_guard = self.jobs.enter_guest_io();
        let state = Rc::clone(self);
        match op {
            VdevOp::Read { off, buf } => {
                let is_degraded_read = self
                    .core
                    .data_health(vdev)
                    .is_some_and(|h| h != DiskHealth::Healthy);
                self.spawn(async move {
                    let _guest_io_guard = guest_io_guard;
                    let (result, data) =
                        exec_read(&state.core, vdev, off, MaybeFilled::from_unfilled(buf)).await;
                    state.finish_guest_io(tag, result, data, is_degraded_read, &reply);
                });
            }
            VdevOp::Write { off, data } => {
                self.spawn(async move {
                    let _guest_io_guard = guest_io_guard;
                    let (result, data) = exec_write(&state.core, vdev, off, data).await;
                    state.finish_guest_io(tag, result, data, false, &reply);
                });
            }
            VdevOp::Flush => {
                self.spawn(async move {
                    let _guest_io_guard = guest_io_guard;
                    let result = exec_flush(&state.core, vdev).await;
                    if result == 0 {
                        match state.ensure_failed_data_persisted().await {
                            Ok(proof) => {
                                state.finish_rw_guest_flush_ok(tag, proof, &reply);
                                return;
                            }
                            Err(e) => {
                                log::warn!(
                                    "flush vdev {vdev} failed-member persistence barrier: {e}"
                                );
                                state.finish_guest_io(tag, -libc::EIO, None, false, &reply);
                                return;
                            }
                        }
                    }
                    state.finish_guest_io(tag, result, None, false, &reply);
                });
            }
        }
    }

    pub(super) fn on_settle(self: &Rc<Self>, done: mpsc::Sender<Result<(), String>>) {
        if self.jobs.recovery.running() {
            let _ = done.send(Err("array is resyncing".into()));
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
                Ok(proof) => state
                    .settle_core_after_persist(proof)
                    .await
                    .map_err(|e| e.to_string()),
                Err(e) => Err(e),
            };
            state.publish_snapshot();
            let _ = done.send(res);
        });
    }
}

#[cfg(test)]
mod tests {
    use std::future::Future;

    use super::*;

    fn future_size<'a, A, F: Future>(_: fn(&'a Core, usize, A) -> F) -> usize {
        std::mem::size_of::<F>()
    }

    fn read_fut_size<'a, F: Future>(_: fn(&'a Core, usize, u64, MaybeFilled) -> F) -> usize {
        std::mem::size_of::<F>()
    }

    fn write_fut_size<'a, F: Future>(_: fn(&'a Core, usize, u64, AlignedBuf) -> F) -> usize {
        std::mem::size_of::<F>()
    }

    fn flush_fut_size<'a, F: Future>(_: fn(&'a Core, usize) -> F) -> usize {
        std::mem::size_of::<F>()
    }

    #[test]
    fn guest_io_future_sizes_stay_compact() {
        let read_sz = read_fut_size(exec_read);
        let write_sz = write_fut_size(exec_write);
        let flush_sz = flush_fut_size(exec_flush);
        let handle_sz = future_size(handle_io);
        println!(
            "guest_io future sizes (bytes): exec_read={read_sz}, exec_write={write_sz}, \
             exec_flush={flush_sz}, handle_io={handle_sz}"
        );
        assert!(read_sz <= 768, "exec_read future grew to {read_sz} bytes");
        assert!(
            flush_sz <= 1792,
            "exec_flush future grew to {flush_sz} bytes"
        );
        assert!(
            write_sz <= 2816,
            "exec_write future grew to {write_sz} bytes"
        );
    }
}
