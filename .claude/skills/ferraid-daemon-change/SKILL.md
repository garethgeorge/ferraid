---
name: ferraid-daemon-change
description: Use when modifying ferraidd (coordinator, ublk targets, UringReactor, RPC/IPC, CLI) - e.g. adding an admin command, changing the IO forwarding path, or touching daemon lifecycle. Covers the liveness rules that prevent hangs, the end-to-end recipe for a new admin verb, and the manual VM smoke procedure.
---

# Changing ferraidd (the Linux daemon)

Jargon (vdev, granule, region, intent log, settle) is defined in the
glossary of `.claude/skills/ferraid-onboarding/SKILL.md`. Why-explanations live
in `docs/`; this skill is the how.

## 1. Mental model in 10 lines

1. One ublk **queue thread** per data disk (`crates/ferraidd/src/array_target.rs`); its per-tag tasks do NO disk IO.
2. Each tag task packages the guest op as `CoordMsg::Io` (write payloads copied into an `AlignedBuf`), pushes it into the coordinator **mailbox** (`Arc<Mutex<VecDeque<CoordMsg>>>`), writes the **doorbell eventfd**, and parks on a per-tag future.
3. ONE **coordinator thread** (`crates/ferraidd/src/coordinator.rs::run`) owns everything stateful: `ArrayCore<WindowedDev<UringDev>>`, all disk fds, the per-parity-disk intent logs (tail windows of the same fds), stripe locks, stats.
4. Its loop: drain mailbox -> spawn op futures on a `smol::LocalExecutor` -> `try_tick` until stalled -> shutdown check -> `reactor.submit_and_drain()` (blocks in `submit_and_wait(1)`).
5. ALL IO — guest data, parity, and intent-log metadata — goes through `UringReactor`/`UringDev` (`crates/ferraidd/src/uring_dev.rs`, plain io_uring, depth 256) via `WindowedDev` clones of the same open handle per parity disk (usable-prefix member window + tail intent window). `FileDev` exists only in offline `create`; there is no synchronous metadata IO at runtime.
6. Replies travel back through per-queue `QueueBridge`s (`Mutex<VecDeque<IoReply>>` + eventfd, Arc-owned so late replies can't hit a dead fd).
7. A per-queue **pump task** (`array_target.rs::vd_pump_task`) keeps an eventfd read armed on the queue's own libublk ring - the coordinator's completion wakes the queue thread out of `io_uring_enter`.
8. Admin RPCs (`CoordHandle` methods) are sync mpsc round-trips into the same mailbox, safe from any thread.
9. Startup: open disks -> `member_format::open_or_recreate_parity_intent` per parity disk (uuid- and geometry-checked; no valid log in the tail window -> recreated ALL-DIRTY for full recovery of that disk) -> build core -> `recover()` to completion -> ready. On the FIRST start after `create`, `recover()` performs the initial parity sync (every region was marked dirty at create), so it may take a full-array read. A background **ticker thread** feeds `CoordMsg::Tick` every `TICK_MS` (2 s); the coordinator runs `core.clear_idle(now_ms, DWELL_MS)` (10 s dwell) to lazily clear write-idle dirty regions. Shutdown: kill ublk devs -> join queue threads -> `settle()` -> coordinator exit.
10. Reference: `docs/02-architecture.md` section 4 (thread model + liveness argument) and `docs/03-libublk-and-io.md` (ublk patterns, reactor).

## 2. The liveness rules (violating these hangs the daemon)

Check every box before merging a coordinator change:

- [ ] Anything `.await`ed on the coordinator parks on the reactor ring (`UringDev` IO — all member IO, intent metadata included, is ring IO). A future that parks on anything else stalls the executor with nothing to wake it.
- [ ] Never block the coordinator thread on a channel/mutex that a queue thread must fill. Queue threads block on the coordinator, never the reverse (mailbox and bridge locks are held only for push/drain).
- [ ] Background drivers (the rebuild/scrub pattern in `coordinator.rs`) increment the `inflight` counter before `exe.spawn(...)` and decrement at the end of the task, so a clean `Shutdown` waits for them (`shutting_down && inflight.get() == 0 && !reactor.has_inflight()`).
- [ ] The doorbell is re-armed after every fire: `submit_and_drain()` returns `true` when the doorbell CQE arrived and the loop must call `reactor.arm_doorbell(...)` again. Any new blocking path you add must preserve this.
- [ ] The liveness argument (stated at the top of `coordinator.rs`) requires every IO source to be a ring op or the doorbell. Any NEW device/IO backend you add must go through the reactor — otherwise a stalled executor has no in-flight ring op and no armed doorbell wake for it. (The `Tick` messages from the ticker thread arrive via the ordinary mailbox + doorbell, so they satisfy this for free.)

## 3. UringReactor cancellation contract

From `docs/03-libublk-and-io.md` section 5:

> IO futures must be polled to completion. Task teardown may only happen
> after ring quiescence.

A dropped-mid-flight `OpFuture` leaves the kernel op running against a buffer
the caller may free (the io_uring borrowed-buffer hazard). The reactor logs
`io op orphaned mid-flight (slot N)` and reclaims the slot on CQE, but buffer
safety is the caller's job. This holds today only because `ArrayCore` always
awaits its IO and the coordinator loop exits only at quiescence.

**If you add timeouts or cancellation to coordinator ops, first add
`ASYNC_CANCEL`-and-drain support to `UringReactor`** - cancel the SQE, then
drain until its CQE arrives, then release the buffer. There is no shortcut.

## 4. Recipe: add an admin verb end-to-end

Model: `Scrub` (reply on completion, spawned driver) and `Replace` (reply on
acceptance, driver runs on). Follow their code paths exactly.

0. **Check crate boundaries first.** This recipe only covers daemon-side
   wiring over an *existing* core capability - every example below
   (`Settle`, `Fail`, `Replace`, `Scrub`) calls a pre-existing
   `ArrayCore` method. If your verb needs logic `ArrayCore`
   (`crates/ferraid-common`) does not already expose, add that capability
   in `ferraid-common` first, with its own sim test - run the
   ferraid-core-change skill. Writing real array logic straight into a
   `coordinator.rs` handler arm bypasses the deterministic sim + fuzz
   correctness net.
1. **Wire types** - `crates/ferraid-common/src/rpc.rs`:
   - Add an `RpcRequest` variant (payloads as named fields, e.g. `Frob { disk: String }`).
   - Long-running verbs reply `RpcResponse::Ok` on ACCEPTANCE and serve progress + outcome via `Status` (the model: `Scrub` — its progress is a typed op in `ArrayStatus.ops`, its outcome an error-bearing `ScrubSummary` in `last_scrub`). Only add a response variant for data the status document cannot carry.
   - Status data belongs in `ferraid_common::status::ArrayStatus` (the ONE shared document; `StatusInfo` only wraps it with daemon process facts). Per-op metrics belong in that op's core report struct, embedded whole in its `*Summary`.
   - Evolution is **additive only** once released: never remove/rename existing variants; new fields on existing response structs get `#[serde(default)]`.
2. **Coordinator message** - `crates/ferraidd/src/coordinator.rs`:
   - Add a `CoordMsg` variant carrying a `done: mpsc::Sender<Result<T, String>>`
     (or a bare `mpsc::Sender<T>` if the operation cannot fail, as in `Status`).
   - Add a handler arm in `run()`'s `match msg`. Pick the pattern:

   | Situation | Pattern | Existing example |
   |---|---|---|
   | Pure state flip / snapshot, no `.await` | Compute inline, `done.send(...)` immediately | `Status`, `Fail` |
   | Awaits IO, caller waits for the result | `inflight` +1, `exe.spawn(async move { work; done.send(res); inflight -1 }).detach()` | `Settle`, `Scrub` |
   | Long background work, caller only needs acceptance | Validate + `done.send(Ok(()))` first, then spawn an `inflight`-counted driver looping a resumable `*_step(n)` | `Replace` (rebuild driver) |

   - Never `.await` before sending an acceptance reply the CLI is blocking on.
3. **Handle method** - same file: add a `CoordHandle` convenience method (`mpsc::channel()`, `self.send(CoordMsg::Frob { .. })`, `rx.recv().context("coordinator gone")?`). Mirror `scrub()`.
4. **ArrayHandle helper** - `crates/ferraidd/src/array_target.rs`: add a delegating method on `ArrayHandle` (like `ArrayHandle::scrub`). Conformance tests drive this, not the socket.
5. **CLI + IPC** - the CLI is split by concern, not all in one file (`crates/ferraidd/src/cli.rs` module doc explains the split):
   - Add a `Command` variant in `cli.rs` (clap derives kebab-case for flags, e.g. `--old`/`--new`; pool name is always a positional arg). If the verb is a live-daemon RPC (like `Fail`/`Replace`/`Scrub`), route it in `cli::dispatch` to a new `cmd_frob` in `cli_control.rs`; if it's assembly-time, route to `cli_daemon.rs`; if it's offline (no daemon allowed), route to `cli_offline.rs`.
   - For an RPC verb: add a handler arm in the `ipc::serve(...)` closure inside `cli_daemon.rs::cmd_start`, mapping `RpcRequest::Frob` -> `coord.frob(...)` -> `RpcResponse`.
   - Disk/member arguments (`--disk`, `--old`) resolve via `cli::resolve_member_spec(&meta, spec)` (member NAME first, then an unambiguous ≥8-hex-char GUID prefix) against the assembled/adopted `ArrayMeta`; reply `RpcResponse::Error` on an unknown/ambiguous spec.
   - If the daemon replies only on completion, the client must use `ipc::request_timeout(socket, &req, None)` like `cli_control::cmd_scrub` - the default `ipc::request` has a 5 s read timeout.
   - There is no config file and no `--config` flag anywhere: verbs take a pool *name*, and the socket is resolved by `cli::resolve_socket(pool, explicit_socket)` (an explicit `--socket` wins; otherwise whichever conventional path exists: `/run/ferraid/<pool>.sock` then `/tmp/ferraid-<pool>.sock`).
6. **Conformance test** - new or existing file under `crates/ferraid-test/tests/`, template `crates/ferraid-test/tests/degraded_scrub_conformance.rs`: `#[test] #[ignore]`, build a throwaway array with `ferraid_test::array_rig::ArrayRig::create_mb(&[64, 64], 1)`, `rig.start()` -> `ArrayHandle`, drive your new helper, assert on `handle.status()` / device reads. Pick a test-name substring you can pass to `just conformance`.
7. **Docs**: update `docs/02-architecture.md` section 5 (control plane) and, if user-facing, the root `README.md` section headed `### 4. Day-2 operations` (AGENTS.md requires docs to stay current).

Build and test (host repo root; recipes shell into the Lima VM):

```sh
just build                      # cargo build --workspace inside the VM
just test                       # cargo test --workspace inside the VM
just conformance frob           # sudo -E cargo test -p ferraid-test -- --ignored frob
just ci                         # fmt + build + test + clippy -D warnings (must be green)
```

Success = your `--ignored` test passes under `just conformance` and `just ci`
is green. Then run the ferraid-validate skill for the full pre-merge tier list.

## 5. Manual smoke procedure (root, inside the VM)

Prereq: `limactl list` shows VM `ferraid` Running (else `just vm-start`), and
`just build` has produced `target/debug/ferraidd`. From the host repo root run
`limactl shell ferraid` (the repo is mounted at the same absolute path and you
land in the same directory), then `sudo bash` (keeps the cwd, unlike
`sudo -i`). There is **no config file and no `--config` flag** — every verb
takes a pool name, and the daemon/CLI find members by explicit `--device`
paths or by scanning for anchors. The control-socket line prints *before*
the "online" banner: `status` answers (state `recovering`) while the
initial/crash recovery is still running, `scrub` is non-blocking (the CLI
polls and prints progress until done, or use `--no-wait`), and `status` has
an `ops:` section listing whatever's in flight (recovery/rebuild/scrub).

```sh
# --- setup: throwaway pool under /var/tmp (real fs; O_DIRECT fails on tmpfs) ---
REPO=$PWD                             # you are at the repo root, as root, in the VM
BIN=$REPO/target/debug/ferraidd
D=/var/tmp/ferraid-smoke
mkdir -p $D/mnt
truncate -s 400M $D/d0.img $D/d1.img $D/p0.img   # sparse zeros are safe; xfs needs >=300M

$BIN create smoke --data $D/d0.img --data $D/d1.img --parity $D/p0.img --region-size 67108864
# --region-size is REQUIRED at this scale: the production default (1 GiB)
# fails create on a 400M parity disk (DiskTooSmall — the tail geometry
# demands meta + one region of usable space; ferraid-test rigs pin
# 64 MiB via RIG_REGION_SIZE for the same reason).
# expect: "pool 'smoke' created:" + array guid + per-member usable/reserved
# byte counts + guid + parity cover + regions-marked-for-initial-sync count.
# create stamps every member with an anchor + mirrored config and writes
# NOTHING to the data area; it marks EVERY intent region dirty so the first
# start performs the initial parity sync.

# --- start in background; parse vdev paths from the log (ids are NOT stable) ---
RUST_LOG=info $BIN start smoke --device $D/d0.img --device $D/d1.img --device $D/p0.img \
  --socket $D/ctl.sock >$D/daemon.log 2>&1 &
DPID=$!
until grep -q 'd1 -> /dev/ublkb' $D/daemon.log; do sleep 0.2; done
grep ' -> /dev/ublkb' $D/daemon.log
# expect on the FIRST start after create: "array 'smoke' online (guid ...,
# config seqno 1, recovery: clean=false regions=N)" with N = every region —
# that is the initial parity sync, not a problem. Later clean starts report
# "recovery: clean=true regions=0". Then:
#         "  d0 -> /dev/ublkbN (419430400 bytes)" x2
DEV0=$(awk '$1=="d0"{print $3}' $D/daemon.log)

# --- real filesystem workload ---
mkfs.xfs -q $DEV0
mount $DEV0 $D/mnt
dd if=/dev/urandom of=$D/mnt/blob bs=1M count=32 conv=fsync
sha256sum $D/mnt/blob > $D/blob.sha
umount $D/mnt
$BIN status smoke --socket $D/ctl.sock
# expect: state healthy, writes > 0, members "d0 [data] healthy" etc. with guids
$BIN stop smoke --socket $D/ctl.sock      # expect: "stopped"; daemon exits
wait $DPID

# --- eject verify: the raw backing file is plain XFS ---
mount -o loop,ro $D/d0.img $D/mnt
sha256sum -c $D/blob.sha                  # expect: OK
umount $D/mnt
```

Crash-recovery variant (run after the above, same `$D`):

```sh
RUST_LOG=info $BIN start smoke --device $D/d0.img --device $D/d1.img --device $D/p0.img \
  --socket $D/ctl.sock >$D/daemon2.log 2>&1 &
DPID=$!
until grep -q 'd1 -> /dev/ublkb' $D/daemon2.log; do sleep 0.2; done
DEV0=$(awk '$1=="d0"{print $3}' $D/daemon2.log)
mount $DEV0 $D/mnt
dd if=/dev/urandom of=$D/mnt/blob2 bs=1M count=8 conv=fsync   # durable, region left dirty
kill -9 $DPID; wait $DPID 2>/dev/null
umount -l $D/mnt                          # XFS is dead (log IO errors) - lazy unmount
until [ ! -b $DEV0 ]; do sleep 0.2; done  # kernel reaps the orphaned vdevs

RUST_LOG=info $BIN start smoke --device $D/d0.img --device $D/d1.img --device $D/p0.img \
  --socket $D/ctl.sock >$D/daemon3.log 2>&1 &
DPID=$!
until grep -q "array 'smoke' online" $D/daemon3.log; do sleep 0.2; done
grep 'recovery' $D/daemon3.log
# REQUIRED: "recovery: clean=false regions=N" with N >= 1, and NEW /dev/ublkb ids
$BIN stop smoke --socket $D/ctl.sock && wait $DPID
rm -rf $D
```

Failure triage:

| If you see | Do |
|---|---|
| `start` hangs, no vdev lines in the log | `cat $D/daemon.log` - anchor/array-guid mismatch or member open failure aborts boot; recovery also runs to completion *before* vdevs appear |
| CLI: "connect to control socket ... " error | Daemon not up or died; check log. Socket is root-owned - run the CLI as root |
| mkfs/mount EIO | Check `daemon.log` for `write vdev ...` warnings; array errors map to guest EIO |
| Remount fails "duplicate UUID" after kill -9 | The lazily-unmounted old XFS still holds the fs UUID; wait for it to die or inspect with `mount -o loop,ro,nouuid` |
| Anything failed mid-script | Cleanup: `umount -l $D/mnt`; `pgrep -a ferraidd` and `kill -9` ONLY the pid whose command line shows `$D/ctl.sock` (never `pkill ferraidd` - other arrays may be running in the VM); `ls /sys/block | grep ublkb` to confirm your vdevs are gone; `rm -rf $D` |

## 6. Footguns

- **kill -9 orphans ublk devices; restarts get NEW ids.** No `UBLK_F_USER_RECOVERY` yet: `/dev/ublkbN` of a dead daemon errors until the kernel reaps it, and the next start allocates fresh ids (verified: b21 -> b23). Always re-parse device paths from the start output; never hardcode `/dev/ublkb0`. Stale `/dev/ublkcN` char nodes may linger after kill -9 - harmless; `/sys/block` is the truth. See `docs/06-footguns-and-future-work.md` section 1.
- **Lazily-unmounted XFS holds the filesystem UUID.** After a crash, `umount -l` detaches the mount but the fs instance survives until IO drains; remounting the same filesystem (via the new vdev) fails with duplicate-UUID errors until it dies.
- **The IPC socket is root-owned; stale sockets are unlinked on serve.** `ipc::serve` removes a pre-existing *socket* at the path before binding (never a regular file). One request/response per connection; scrub-style verbs hold that one connection until done.
- **RPC evolution must be additive** (`crates/ferraid-common/src/rpc.rs` header): old CLIs talk to new daemons and vice versa. New struct fields need `#[serde(default)]`; never reorder/rename/remove variants.
- **Two buffer copies per IO is by design** (queue->coordinator `AlignedBuf` on writes, coordinator->queue on reads; `docs/03-libublk-and-io.md` section 7). Buffer addresses must be stable across `.await` (io_uring requirement - `AlignedBuf` never reallocates). Zero-copy / registered buffers are a roadmap item (`docs/06-footguns-and-future-work.md` section 3); do not "optimize" this casually.
- **Never rewrite the proven ublk internals** (`crates/ferraidd/src/ramdisk.rs` and the queue-loop skeleton it established) - the lifecycle ordering is thread-local-io_uring-sensitive. Wrap the public API instead (AGENTS.md hard rule).
- **Daemon change => conformance test in the same PR** (root `README.md`, "Contributing" house rules); core (`ferraid-common`) changes belong in a different workflow - see step 0 of section 4 above, the ferraid-core-change skill, and the crate ownership map in the ferraid-onboarding skill.
