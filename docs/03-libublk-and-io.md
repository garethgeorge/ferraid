# libublk usage and the IO layer

How ferraid talks to the ublk kernel driver and to backing devices. Code:
`crates/ferraidd/src/{ramdisk.rs,passthrough.rs,uring_dev.rs,coordinator.rs,
array_target.rs,coordinator_spike.rs}`; library source worth reading:
`~/.cargo/registry/src/*/libublk-0.4.5/` (especially `examples/loop.rs`,
`src/uring_async.rs`, `src/io.rs`).

## 1. Why libublk 0.4.5 + smol (and why not monoio)

libublk is hard-wired to **smol**: its async helpers take a
`smol::LocalExecutor` and it maintains **one thread-local io_uring per queue
thread** (`QUEUE_RING` in its `io.rs`). The original design document (DESIGN.md, in git history) called for
monoio; that was investigated and rejected:

- monoio insists on owning its thread and its own ring (`monoio::start`
  blocks in its own `io_uring_enter`) — irreconcilable with libublk's loop
  owning the same thread;
- the two pin **incompatible `io-uring` crate versions** (monoio 0.2 → 0.6.4;
  libublk 0.4.5 → =0.7.9), so SQE/opcode types cannot be shared.

The adopted model is libublk's own (its `loop.rs` example): per queue thread,
one shared ring for *both* ublk command traffic and any backing IO, submitted
as raw `io-uring` 0.7 opcodes.

## 2. Device lifecycle pattern (all targets)

Every ublk device in the codebase follows the same proven skeleton
(established in `ramdisk.rs`; **do not rewrite it — wrap it**):

```rust
let ctrl = UblkCtrlBuilder::default()
    .name("...").id(-1).nr_queues(1).depth(D)
    .dev_flags(UblkFlags::UBLK_DEV_F_ADD_DEV).build()?;
ctrl.run_target(tgt_init, q_handler, device_fn)?;   // blocks until device dies
```

- `tgt_init(dev)` sets `dev.tgt.dev_size` + `ublk_params` and (for
  pass-through) registers backing fds in `dev.tgt.fds[..]` (fixed-file table,
  **max 32 slots**; slot 0 is always the ublk char device).
- `run_target` spawns one OS thread per queue calling `q_handler(qid, dev)`,
  starts the device, runs `device_fn(ctrl)` (we signal readiness through an
  mpsc there), then joins.
- Teardown from outside: `UblkCtrl::new_simple(dev_id)?.kill_dev()` →
  queue loops unwind with `UblkError::QueueIsDown` → `run_target` returns.
  Each device struct (`RamdiskDevice`, `PassthroughDevice`, `ArrayHandle`)
  does this in `shutdown()`/`Drop`.

### The queue loop

```rust
fn q_fn(qid, dev) {
    let q   = Rc::new(UblkQueue::new(qid, dev)?);      // inits the thread-local ring
    let exe = Rc::new(smol::LocalExecutor::new());
    for tag in 0..depth { exe.spawn(io_task(q, tag)); }  // one task per tag
    smol::block_on(exe.run(async {
        libublk::wait_and_handle_io_events(&q, Some(20),
            || while exe.try_tick() {},                  // run woken tasks
            || all_tag_tasks_finished()).await
    }));
}
```

Each tag task: `submit_io_prep_cmd(tag, BufDesc::Slice(buf), 0, Some(&buf))`
once (registers a per-tag `IoBuf`, page-aligned, `max_io_buf_bytes` big —
512 KiB default), then loops `{ handle op; submit_io_commit_cmd(tag, ..., res) }`.
`wait_and_handle_io_events` is the single pump: it `submit_and_wait`s the
thread-local ring and routes **every** CQE — ublk command completions *and*
target IO completions — back to task wakers by slab key.

## 3. Same-ring backing IO (passthrough.rs)

The single-disk pass-through target does its disk IO on the queue ring:

```rust
let sqe = match op {
    READ  => opcode::Read ::new(types::Fixed(1), buf, bytes).offset(off).build(),
    WRITE => opcode::Write::new(types::Fixed(1), buf, bytes).offset(off).build(),
    FLUSH => opcode::Fsync::new(types::Fixed(1))
                 .flags(types::FsyncFlags::DATASYNC).build(),
}.flags(squeue::Flags::FIXED_FILE);
let res = ublk_submit_sqe_async(sqe, UblkUringData::Target as u64).await;
```

`UblkUringData::Target` (bit 63 of user_data) is how libublk distinguishes
target IO CQEs from ublk command CQEs on the shared ring. EAGAIN is retried
a bounded 4 times (mirroring libublk's loop target).

**Footgun (upstream):** libublk's own `loop.rs` maps FLUSH to
`opcode::SyncFileRange` with default (zero) flags — which is literally a
no-op syscall, and `sync_file_range` never flushes the device write cache
anyway. ferraid uses `Fsync + DATASYNC` everywhere a durability barrier is
meant. If you crib from upstream examples, keep this correction.

Backing geometry (`passthrough.rs::backing_geometry`): regular files expose
`len & !511` with 512/4096 logical/physical block sizes; block devices are
queried via `BLKGETSIZE64`/`BLKSSZGET`/`BLKPBSZGET` ioctls (hand-rolled
constants — libc has no bindings). O_DIRECT is the default for pass-through
backing stores; guest IO granularity ≥ exposed logical block size keeps the
alignment contract.

## 4. Array vdevs: forwarding instead of same-ring IO (array_target.rs)

Array vdev queue threads do **no disk IO at all**. Their per-tag tasks
forward ops to the coordinator (see docs/02 §4) and park on a per-tag future
(`ReplyRouter`: per-tag `Option<IoReply>` + waker). The interesting ublk
integration is the **pump task**: it keeps

```rust
opcode::Read::new(types::Fd(bridge.eventfd_raw()), &mut counter as *mut u64 as *mut u8, 8)
```

armed via `ublk_submit_sqe_async` on the queue's own ring (a plain `Fd`, not
a fixed file — that works fine). When the coordinator writes the eventfd, the
CQE wakes the queue thread out of `io_uring_enter`, the pump drains the
bridge and wakes tag tasks. Without this, coordinator completions could not
wake a queue thread blocked in the kernel.

vdev ublk params: `logical_bs_shift=9`, `physical_bs_shift=12`, size = data
disk size (512-truncated), `nr_queues=1`, `depth=64`. **DISCARD is not
advertised** (no discard params set); an unexpected discard op returns
EINVAL. Guests should mount XFS with `nodiscard` (default behavior — XFS
only trims with `-o discard` or `fstrim`, and `fstrim` will get EOPNOTSUPP).

## 5. The coordinator's ring: `UringReactor` + `UringDev` (uring_dev.rs)

The coordinator is **not** a ublk queue thread, so it owns a plain
`io_uring::IoUring` (depth 256) wrapped in a minimal reactor:

- `submit_op(build_sqe)` allocates a slot (user_data = slot index), pushes the
  SQE (on a full SQ: `submit()` then retry once), returns an `OpFuture`;
- the coordinator loop calls `submit_and_drain()` which blocks in
  `submit_and_wait(1)` and then routes CQEs: doorbell sentinel
  (`user_data == u64::MAX`) sets a flag; op CQEs store the result and wake;
- `arm_doorbell(eventfd, buf)` must be re-armed after every fire (the loop
  does this).

`UringDev` implements `BlockDev` over the reactor with plain `types::Fd`
opcodes (Read/Write/Fsync-DATASYNC). Short reads/writes within bounds are
surfaced as hard EIO rather than looped (v1 simplification — fine for block
devices and preallocated files, revisit if sparse-file backing ever matters).

**The cancellation contract (critical):** an `OpFuture` dropped mid-flight
leaves the kernel op running against a buffer the caller may free — the
classic io_uring borrowed-buffer hazard. The reactor logs and orphans the
slot (the CQE reclaims it), but buffer safety is the *caller's* contract:

> IO futures must be polled to completion. Task teardown may only happen
> after ring quiescence.

This holds today because `ArrayCore` always awaits its IO and the coordinator
loop only exits when `inflight == 0 && !reactor.has_inflight()`. If you ever
add timeouts/cancellation to coordinator ops, you must add
`ASYNC_CANCEL`-and-drain to the reactor first. (libublk's own
`ublk_submit_sqe_async` has the same property; this is not unusual for
io_uring code, just easy to forget.)

## 6. The spike (coordinator_spike.rs)

A standalone, synchronous-reactor validation of the coordinator architecture
(second ring on a non-ublk thread + eventfd doorbell + mailbox + backpressure
via a deferred queue). Kept because it's a useful minimal repro environment
for ring-level experiments (`ferraidd spike-coordinator --file F --requests N`).
Its slot-exhaustion backpressure lesson is baked into the real coordinator
(the executor + inflight counter fill that role there).

## 7. Known limitations in this layer

- **One queue per vdev, depth 64.** Multi-queue is supported by libublk
  (per-queue threads + CPU affinity handled by `run_target`) but unused; the
  coordinator would become the bottleneck first anyway.
- **Two buffer copies per IO** (queue→coordinator AlignedBuf, and
  coordinator→queue on reads). Shared-buffer schemes (registered buffers,
  UBLK_F_SUPPORT_ZERO_COPY) are future work.
- **`UBLK_F_USER_RECOVERY` not used**: a daemon crash leaves `/dev/ublkbN`
  orphaned and erroring; a restarted daemon gets *new* device ids. See
  docs/06 for the operational consequences.
- Intent-log metadata IO is ring IO like everything else (a `WindowedDev`
  tail view of each parity disk's `UringDev`), so an intent-mark fdatasync
  on a clean→dirty transition parks only the marking op's task — other
  coordinator tasks keep running.
