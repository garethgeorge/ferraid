# Architecture: components, threads, interfaces

How the pieces fit. Read `docs/01-raid-scheme.md` first for the data model.

## 1. Crate map

```
crates/
  ferraid-common   PURE core. Host-buildable (macOS included). All correctness-
                   critical logic lives here so it can run under deterministic
                   simulation. No dyn Trait anywhere; generics + monomorphization.
      blockdev.rs    BlockDev trait, AlignedBuf, BufPool, DevError
      layout.rs      ArrayLayout: granule/region math, alignment helpers
      parity.rs      ParityCode: XOR + RS encode/reconstruct/encode_delta/verify
      format/svp.rs  self-verifying 4 KiB page codec (all ferraid metadata)
      intent.rs      IntentLog<D>: durable dirty-region bitmap (one per parity disk)
      meta.rs        ArrayMeta/MemberMeta/Guid: the mirrored config document
                     (canonical member order, 256-bit GUIDs; daemon generates
                     GUIDs, this crate stays deterministic)
      meta_region.rs MetaGeometry/MetaParams: tail metadata-region layout of
                     member disks (anchor page + A/B config slots, both IN
                     USE since M3 — intent window on parity disks only)
      config_store.rs ConfigMirror<D>: the mirrored-config protocol (A/B
                     slots, seqno-mod-2 alternation, max-seqno-wins assembly
                     + roll-forward, single-writer `update`)
      dev_adapters.rs WindowedDev (BlockDev view of a device sub-range) +
                     &T / Rc<T> forwarding impls
      disk/          per-disk managers: ManagedDisk (device + health + metrics +
                     guarded IO), DataDiskManager / ParityDiskManager (role split;
                     the parity manager owns its intent log), DiskMetrics
      range_lock.rs  async exclusive granule-range locks (stripe locks)
      async_mutex.rs AsyncMutex: cooperative async mutex (serializes intent persists)
      waiters.rs     WaiterSet: shared waker-parking substrate for the two locks
      array/         ArrayCore<D, M>: THE orchestrator over Vec<DataDiskManager> +
                     Vec<ParityDiskManager> (write/read/flush/settle/clear_idle/
                     recover/degraded/rebuild/scrub); per-disk metrics summed on
                     demand. mod.rs + recover.rs / rebuild.rs / scrub.rs
      disk_ref.rs    DiskRef: the array-wide member identifier (role + index)
      file_dev.rs    FileDev: synchronous BlockDev (pread/pwrite/fdatasync);
                     used only by offline create/add/remove
      rpc.rs         control-plane request/response types (serde)

  ferraid-sim      Host-only deterministic simulator + fuzz harness.
      dev.rs         SimDev: mock disk with write-cache physics + fault plans
      exec.rs        SimExecutor: seeded single-thread executor
      seed.rs        substream(master, label) -> ChaCha8Rng
      fuzz.rs        fuzz_one(): multi-phase fault campaign + oracle
      bin/ferraid-fuzz.rs  seed-campaign runner
      tests/         the integration suites (see docs/05)

  ferraidd         Linux daemon (libublk shell). Thin by design.
      ramdisk.rs         original PoC ublk ramdisk (kept as baseline/test target)
      passthrough.rs     single-disk 1:1 ublk target (same-ring IO; M1 artifact,
                         still used by conformance tests)
      uring_dev.rs       UringReactor + UringDev (BlockDev over io_uring)
      coordinator/       the coordinator thread: mailbox loop + ArrayCore owner.
                         mod.rs + boot.rs / config.rs / jobs.rs / mailbox.rs /
                         replace.rs
      array_target.rs    N ublk vdev devices + ArrayHandle lifecycle
      pool_create.rs     the offline `create` verb (`format_pool`)
      member_format.rs   member-disk formatting primitives + reopen helpers;
                         the single home of the create-then-mark-ALL-dirty
                         pairing and the dirty-before-config-commit argument
      pool_admin.rs      offline `add`/`remove`: grow/shrink a stopped pool,
                         mark-all-dirty-then-commit ordering
      discovery.rs       anchor scan + `PoolAssembly`: probe, agree on the
                         mirrored config, classify members vs. devices present
      ipc.rs             unix-socket line-JSON control plane
      cli.rs             clap command tree + socket-path convention +
                         name-or-guid-prefix resolution; `dispatch()` routes
                         to the cli_* modules below
      cli_offline.rs     create/add/remove (no daemon may be running)
      cli_daemon.rs      start: assembly, serving loop, RPC server
      cli_control.rs     stop/status/fail/replace/reattach/scrub (RPC clients)
      main.rs            entry point: parse `Cli`, call `cli::dispatch`

  ferraid-test     VM-only conformance harness (root + ublk_drv required).
      array_rig.rs   builds throwaway real pools under /var/tmp (anchors +
                     mirrored config on every member, no JSON config file;
                     base overridable via FERRAID_TEST_TMPDIR, see scratch_base)
      device.rs, fs.rs, workload.rs, conformance.rs
      tests/         ramdisk/passthrough/array/degraded_scrub/dm_faults/
                     pool_cli suites
```

Workspace `default-members = [ferraid-common, ferraid-sim]`: a bare
`cargo test` on any host runs the whole correctness surface without a VM.

## 2. The core interface: `BlockDev`

Everything in the core is generic over one trait (`blockdev.rs`):

```rust
pub trait BlockDev {
    fn len_bytes(&self) -> u64;
    fn io_align(&self) -> u32;                       // 512 everywhere today
    async fn read_at(&self, off: u64, buf: &mut AlignedBuf) -> DevResult<()>;
    async fn write_at(&self, off: u64, buf: &AlignedBuf) -> DevResult<()>;
    async fn flush(&self) -> DevResult<()>;          // fdatasync semantics
}
```

Contract points that implementations and callers rely on:

- offsets and lengths are multiples of `io_align()`; violations are
  `DevError::InvalidRange`, not UB;
- `write_at` completion = accepted, durable only after `flush`;
- **buffer addresses are stable across the await** (io_uring requirement —
  `AlignedBuf` never reallocates, 4096-aligned, zero-initialized);
- `DevError::Io { transient }` distinguishes retryable from fatal;
  `DevError::is_fatal()` (blockdev.rs) is the health-machine trigger, applied
  at the IO boundary by `ManagedDisk` (disk/managed.rs), which marks itself
  Failed on a fatal error before propagating it.

Implementations: `SimDev` (sim), `FileDev` (sync, offline create only),
`UringDev` (coordinator ring), and the `WindowedDev<D>` adapter
(`dev_adapters.rs`) that exposes a sub-range of a device as a little device
of its own. `ArrayCore<D, M>` takes **two** device params: `D` for member
disks and `M` for the per-parity-disk intent logs. In production both are
windowed views of the *same* open `UringDev` per parity disk — `D =
WindowedDev<UringDev>` over the usable prefix, `M = WindowedDev<UringDev>`
over the tail metadata window. Sim uses `WindowedDev<SimDev>` for both
(`M = D` default). `ArrayCore::new` takes `intents: Vec<IntentLog<M>>`,
index-aligned with the parity devices.

## 3. `ArrayCore` — single-threaded cooperative async

`ArrayCore` is `Rc`-shared, `&self` everywhere, interior mutability via
`RefCell`/`Cell`. It is driven by exactly one thread: the **coordinator** in
production, the **SimExecutor** in tests. Hard rules (they make deterministic
simulation possible — breaking them breaks the fuzz harness silently):

1. never hold a `RefCell` borrow across an `.await` (audited exceptions:
   `ManagedDisk::dev` and `ParityDiskManager::intent` — see docs/06 §RefCell);
2. no task spawning inside the core — concurrency is the *caller's* job; long
   work (recover/rebuild/scrub/settle) is exposed as resumable `async fn`s
   the shell drives (`rebuild_step(n)`, `scrub_step(n)`);
3. no wall-clock, no OS entropy, no `HashMap` iteration affecting IO order
   (use `BTreeMap`/`Vec`);
4. no durability side effects in `Drop` (sim crash = dropping futures).

Concurrency inside one thread: multiple guest ops run as separate tasks; the
**stripe lock** (`range_lock.rs`) serializes writes touching the same granule
range — which, because parity is positional, includes writes to *different
vdevs* at the same offsets. Locks are exclusive, acquired all-or-nothing over
one contiguous range per op (no hold-and-wait ⇒ no deadlock), and
cancel-safe. Healthy reads are **lock-free passthrough** (readers never
affect parity consistency); degraded reads, rebuild, and scrub take the lock
because they read survivors + parity and must not interleave with a write's
data-landed/parity-not-yet-landed window.

## 4. Production thread model

```
 guest FS (XFS on /dev/ublkb0)         guest FS (/dev/ublkb1)
        │                                      │
   [vdev0 queue thread]                  [vdev1 queue thread]        ...one per data disk
   libublk ring, per-tag tasks           libublk ring, per-tag tasks
        │   ▲                                  │   ▲
   CoordMsg│   │IoReply (QueueBridge:          │   │
   +doorbell   │ Mutex<VecDeque> + eventfd)    │   │
        ▼   │                                  ▼   │
 ┌──────────────────────── coordinator thread ────────────────────────┐
 │ smol LocalExecutor + UringReactor (own io_uring)                   │
 │ owns: ArrayCore<WindowedDev<UringDev>>, all disk fds, the          │
 │       per-parity-disk intent logs (tail windows of the same fds),  │
 │       stripe locks, health, stats, rebuild/scrub driver tasks      │
 │ loop: drain mailbox → spawn op futures → tick until stalled →      │
 │       shutdown-check → ring.submit_and_wait(1) [IO CQEs ∨ doorbell]│
 └─────────────────────────────────────────────────────────────────---┘
        │ UringDev SQEs (data + parity disks + parity-tail intent metadata
        │                — ALL member IO is ring IO)
```

- **Forward path**: a queue thread's per-tag task packages the op (write
  payloads copied into an `AlignedBuf`), pushes `CoordMsg::Io` into the
  mailbox, writes the coordinator's **doorbell eventfd**, and parks on a
  per-tag future.
- **Reverse path**: the coordinator completes into that queue's `QueueBridge`
  (Arc-owned so late replies can't hit a dead fd) and writes the bridge's
  eventfd. A per-queue **pump task** keeps a read of that eventfd armed *on
  the queue's own libublk ring*, so the completion wakes the queue thread out
  of `io_uring_enter` — the "reverse doorbell". One buffer copy each way.
- **Liveness argument** (documented at the top of `coordinator/mod.rs`): when the
  executor stalls, either a ring op is in flight (its CQE resumes the loop) or
  the loop is idle with the doorbell read armed. This holds because ALL IO —
  guest data, parity, and intent-log metadata — goes through `UringDev`
  handles on the coordinator's own ring (`WindowedDev` clones of the same
  open handle; parity member = usable prefix window, intent = tail window).
  No `FileDev` exists at runtime.
- **Ticker**: a background thread sleeps `TICK_MS` (2 s) and feeds
  `CoordMsg::Tick` through the ordinary mailbox; the coordinator calls
  `ArrayCore::clear_idle(now_ms, DWELL_MS)` (dwell 10 s) to lazily clear
  write-idle dirty regions. Wall-clock time exists only in that thread —
  the core's time is caller-injected ticks.
- **Admin ops**: `Fail` flips health synchronously; `Replace` opens a spare
  `UringDev` and spawns a rebuild driver task (`loop { rebuild_step(16) }`);
  `Scrub` spawns a scrub driver and replies as soon as it's accepted (the CLI
  polls `Status` for progress and the outcome). Drivers count toward
  `inflight` so clean shutdown waits for them.

### 4.1 The lifecycle objects

- **`CoordinatorBoot`** (`coordinator/boot.rs`) — what `coordinator::spawn(paths)`
  returns: the `CoordHandle`, the thread's `JoinHandle`, the adopted config
  (`meta`, `seqno`), the data-vdev sizes/names (what `attach_vdevs` needs),
  and a **`BootWaiter`**.
- **`BootWaiter`** — a one-shot "recovery finished" wait. It exists because
  recovery can be a multi-hour initial/post-grow parity sync and the daemon
  is deliberately *up* during it: `Status` and a clean `Shutdown` are served,
  content-touching verbs are rejected, guest IO cannot exist yet.
- **`CoordHandle`** (`coordinator/mailbox.rs`) — the cloneable, thread-safe
  front door: sync mpsc round-trips carrying `CoordMsg`s, **every one
  time-bounded** (status 10 s, fail/replace/scrub 60 s, settle 300 s) so a
  dead coordinator can never wedge a caller — `stop` included.
- **`CoordState`** (private, `coordinator/mod.rs`) — the coordinator's own
  `Rc`/`Cell` bundle: the `ArrayCore`, executor, reactor, the `inflight`
  task counter (clean shutdown ⇔ mailbox drained ∧ inflight = 0 ∧ ring
  idle), plus the three extracted concerns: `ConfigManager` (single-flight
  mirrored-config commits + committed-doc cache + member→path map) and
  `BackgroundJob<O>` ×4 (recovery / rebuild / scrub / idle-clear — each
  enforcing at-most-one-running, publish-progress-*before*-acceptance-reply,
  and outcome-recorded-*before*-progress-clears). Progress is the core's
  typed `Progress` value published verbatim from each step's report; the
  recovery job is born running (`new_running`) and its `running()` IS the
  recovery gate (there is no separate flag). The `Status` handler builds
  the shared `ferraid_common::status::ArrayStatus` document inline — the
  one place config identity, core health, and per-disk metrics join — and
  every downstream layer (wire, CLI) carries that document as-is.
- **`ArrayHandle`** (`array_target.rs`) — the process-level object: the
  coordinator join handle plus one ublk device thread per data member
  (`VdevInfo`). Its `stop()`/`Drop` owns the teardown ordering.

### 4.2 Startup flow (`ferraidd start` → serving IO)

1. `cli_daemon::cmd_start` resolves the pool's member device *paths* and
   calls `coordinator::spawn(paths)`. Only paths cross the thread boundary —
   identity lives on the disks, and `UringDev` is `Rc`-based (`!Send`), so
   assembly *must* happen on the coordinator thread.
2. On that thread, `boot::assemble_core` runs once: open each path as a
   `UringDev` on the new ring → `discovery::assemble` (a thin layer over
   `probe_pool`: probe anchors, single-array check, adopt the max-seqno
   mirrored config, verify the name, classify present/missing, build
   stand-ins for missing failed parity) → data members become usable-prefix
   `WindowedDev`s; each parity disk contributes *two* windows of the same
   handle (parity prefix + tail intent window) → each intent log opens via
   `member_format::open_or_recreate_parity_intent` (missing / damaged /
   geometry-stale ⇒ recreated ALL-DIRTY, so recovery rebuilds that disk's
   parity in full) → the config's durable Failed states are applied to the
   core last.
3. The coordinator reports `AssembledInfo` back, spawns the **recovery
   driver** as an ordinary inflight-counted task (`loop { recover_step }`),
   and enters the service loop. `Status` answers (state `"recovering"`, a
   typed recovery op in `ops`) while this runs; `Fail`/`Replace`/`Scrub` are
   rejected until it finishes. On a freshly-created array this pass *is* the
   initial parity sync (create marks every region dirty), so the first boot
   reports `was_clean=false`.
4. `cmd_start` waits on the `BootWaiter` (signal-aware), then
   `attach_vdevs`: one ublk device per data member, yielding the
   `ArrayHandle`. Only now can guest IO exist. It then publishes the vdev
   list, starts the RPC socket server, and installs the 2 s ticker thread
   (the only place wall-clock exists).

### 4.3 Replace flow (the most choreographed admin verb)

`on_replace` claims `rebuild.try_begin()` (at-most-one; a second concurrent
replace is cleanly rejected) and **pre-validates** — target member Failed, no
rebuild in flight, spare geometry lays out a sufficient window — *before any
durable write*. `reattach` (the bad-cable verb: rebuild a failed member onto
its OWN recorded device) is a thin front on this same flow — it resolves the
member's recorded path and funnels into the identical claim/validate/job
machinery, so there is no second replace code path to keep correct. Runtime
(IO-induced) member failures are persisted to the mirrored config by a
tick-driven reconciler (`reconcile_failed_members`), so a failure survives a
daemon restart — which is what makes a post-restart `reattach` possible at
all. Then `ReplaceJob`: format the spare's intent log ALL-DIRTY →
write its anchor → commit a `ReplacementMeta` row (crash-visibility: a crash
mid-rebuild is discoverable at the next assembly; the commit supersedes any
prior row for the same member) → `core.replace_disk` (if this backstop still
rejects, the row is rolled back) → publish the zero-cursor progress → *then*
the acceptance reply → drive `rebuild_step` to completion (each step's
`RebuildReport` is published verbatim) → the completing config commit
atomically swaps the spare's GUID into the member slot and drops the row.
A fatal spare error records an error-bearing `RebuildSummary` (embedding the
high-water report), and — because the spare self-marked Failed and the core
dropped the dead rebuild state — a fresh `replace` is immediately accepted.

### 4.4 Shutdown flow (`ArrayHandle::stop`, also its `Drop`)

Kill the ublk devices → join queue threads (no more guest IO can arrive) →
`settle()` (bounded, 300 s: flush everything, clear own intent bits, set the
clean-shutdown flag) → **always** send `Shutdown` and join, even when settle
errored or timed out — regions that did not settle simply stay dirty and the
next boot's recovery covers them; the error is still reported. The service
loop exits only when the mailbox is drained, `inflight` is zero, and the
ring is idle. The unclean-crash story is the same machinery with no clean
flag: recovery recomputes exactly the durably-dirty regions (pinned
end-to-end by `array_unclean_restart_recovers`, a real `kill -9`).

## 5. Control plane

The CLI is **pool-oriented**, not config-file-oriented: every verb takes a
pool *name* as its first argument, never a path to a document. `main.rs` is
just `cli::dispatch(Cli::parse())`; the clap command tree and shared
plumbing (socket-path convention, `--device`/`--scan-dir` resolution,
name-or-GUID-prefix parsing) live in `cli.rs`, and each verb group has its
own sibling module:

- **`cli_offline.rs`** — `create`/`add`/`remove`. These run with **no
  daemon** for the pool (refused otherwise): `create` calls
  `pool_create::format_pool` (anchors + mirrored config + intent logs on
  every member disk, writing nothing to the data area); `add`/`remove`
  delegate to `pool_admin.rs`.
- **`pool_admin.rs`** — the offline grow/shrink logic. `add_data_disks`
  (fresh data disks) and `remove_disk` (drop a parity or failed member) both
  open the pool synchronously via `FileDev` (`smol::block_on`), and both
  follow the same crash-safety ordering when N (the data-disk count)
  changes: **mark every writable parity disk's intent log ALL-DIRTY before
  committing the config update** — a crash between the two leaves the OLD
  config with all-dirty parity (safe, just re-run the verb); the reverse
  order would let a new-N config trust old-N parity (silent corruption). The
  next `start`'s `recover()` performs the resulting full parity resync.
- **`cli_daemon.rs`** — `start`: assembles the pool (`discovery::assemble`
  when no `--device` is given, otherwise the explicit list), serves the
  vdevs, and runs the control-socket RPC server until a signal or a `stop`
  request. This is where the RPC handler closure lives (see below).
- **`cli_control.rs`** — `stop`/`status`/`fail`/`replace`/`reattach`/`scrub`: RPC
  clients that connect to a pool's socket and print its reply.
  `status` with **no pool name** instead calls `discovery::scan_groups` and
  prints an offline listing (members found vs. configured, daemon liveness
  per pool) — no RPC involved.
- **`discovery.rs`** — pool assembly and scanning, shared by `start` and the
  offline listing. `assemble(paths, reactor)` probes every given disk's
  anchor page, requires they all belong to one array, runs
  `ConfigMirror::assemble` to agree on the mirrored config (adopting the
  highest seqno and rolling it forward to stale disks), then classifies each
  config member against the disks actually present (missing `ok` member =
  hard error; missing failed parity member = an inert, immediately-unlinked
  stand-in file so `ArrayCore`'s positional member lists stay satisfied,
  with the coordinator failing it before recovery so no IO ever reaches it).
  `scan`/`scan_groups`/`select_pool` are the read-only directory-scan side
  used when no `--device` is given.

Sockets: `/run/ferraid/<pool>.sock`, falling back to
`/tmp/ferraid-<pool>.sock` when `/run/ferraid` isn't creatable/writable.
**Stale-socket handling is liveness-aware, not blind:** `cmd_start` first
probes the pool's conventional sockets (plus any explicit `--socket`) with a
`Ping` — a reply means a daemon already serves this pool, so `start` refuses
*before opening any member disk*, closing the double-start hole where a second
process would open the same disks read-write and steal the control socket.
`ipc::serve` re-checks the exact bind path as a backstop: it reclaims a
pre-existing socket only when a connect is definitively *refused* (a crashed
daemon's leftover inode); a socket that still accepts a connection is treated
as live and `serve` errors rather than unlinking it. The
two conventional paths come from a single `cli::candidate_sockets(pool)`
helper that the bind-side default (`cli::default_socket`), the client-side
resolver (`cli::resolve_socket`), and the offline liveness probe
(`pool_admin::pool_daemon_running`) all derive from; a client resolves the
same way unless `--socket` is given. **Remaining footgun (bounded):** the
offline `add`/`remove` liveness check only *knows* the conventional paths, so
a daemon started with a custom `--socket` is not found by default. The offline
verbs now take their own `--socket` flag, which is threaded into the liveness
probe's `extra` set — pass it (matching the daemon's `--socket`) and the
refusal fires. It stays best-effort: if the operator runs an off-convention
daemon and omits `--socket` on `add`/`remove`, the change is still not
refused.

Inside `start`, `ipc::serve` (`cli_daemon.rs`) maps
`RpcRequest::{Ping,Status,Stop,Fail,Replace,Scrub}` onto `CoordHandle`
calls; `CoordHandle` methods are sync mpsc round-trips into the coordinator
mailbox (safe from any thread). Member *names* (or GUID hex prefixes)
resolve against the config's `ArrayMeta` via `cli::resolve_member_spec`.
`ferraidd scrub` returns as soon as the daemon accepts the scrub, then polls
`Status` itself and prints progress until it's done. There is no
`Create`/`Add`/`Remove` RPC — those verbs are offline-only and never touch a
running daemon.

## 6. Lifecycle of a byte (worked example)

Guest writes 4 KiB at offset 0x5000 of `/dev/ublkb0` (granule 64 KiB):

1. vdev0 tag task copies payload, sends `Io{vdev:0, Write{off:0x5000}}`,
   rings doorbell, parks.
2. Coordinator spawns `handle_io` → `ArrayCore::write`:
   locks granule range `[0..1)`; marks region 0 dirty on every writable
   parity member's own log (first write to the region: one intent page
   write + fdatasync in each parity disk's tail metadata window, all ring
   IO; later writes: free); reads old data `[0x5000..0x6000)` from disk0 and old parity
   `[0x5000..0x6000)` from each parity disk via UringDev SQEs — the **exact
   write range**, no granule expansion; computes delta + sparse-encodes
   parity deltas; writes new data `[0x5000..0x6000)` and new parity
   `[0x5000..0x6000)`; acks.
3. Reply lands in vdev0's bridge; eventfd CQE wakes the pump; tag task commits
   the ublk completion.
4. Guest later issues FLUSH → `ArrayCore::flush(0)`: fdatasync disk0 + all
   parity disks. The intent logs stay lazy (recovery covers them).
5. Eventually the dirty bit is cleared lazily: `clear_idle` (ticker-driven,
   once the region has been write-idle past the dwell) or `settle()` (clean
   stop, which also sets each log's clean-shutdown flag) — always flush
   data + parity first, clear bits last.

## 7. Where to add things

| You want to… | Touch |
|---|---|
| new per-op behavior on the IO path | the `array/` module (+ sim test first) |
| new device backend | implement `BlockDev`; wire in coordinator |
| new admin verb | `CoordMsg` + `CoordHandle` + `rpc.rs` + `main.rs` handler (+ conformance test) |
| new on-disk metadata structure | build on `format/svp.rs`; follow the intent-log pattern (A/B slots + recompute story); place it via `meta_region.rs` + `WindowedDev`; document in docs/04 |
| new invariant/fault | `ferraid-sim` (see docs/05 §extending) |

Always: core change ⇒ sim test in the same PR; daemon change ⇒ conformance
test. The fuzz smoke runs in the default host suite and will veto many
mistakes for free.
