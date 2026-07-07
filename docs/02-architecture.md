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
      range_lock.rs  async exclusive granule-range locks (stripe locks)
      array.rs       ArrayCore<D, M>: THE orchestrator (write/read/flush/settle/
                     clear_idle/recover/degraded/rebuild/scrub) — the heart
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
      coordinator.rs     the coordinator thread: mailbox loop + ArrayCore owner
      array_target.rs    N ublk vdev devices + ArrayHandle lifecycle
      create_cmd.rs      offline pool formatting (anchors + mirrored config +
                         intent logs) + store reopen helpers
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
      cli_control.rs     stop/status/fail/replace/scrub (RPC clients)
      main.rs            entry point: parse `Cli`, call `cli::dispatch`
      coordinator_spike.rs  standalone reactor spike (validation artifact)

  ferraid-test     VM-only conformance harness (root + ublk_drv required).
      array_rig.rs   builds throwaway real pools under /var/tmp (anchors +
                     mirrored config on every member, no JSON config file)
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
  `is_fatal()` in array.rs is the health-machine trigger.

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

1. never hold a `RefCell` borrow across an `.await` (one audited exception:
   `Member::dev` — see docs/06 §RefCell);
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
- **Liveness argument** (documented at the top of `coordinator.rs`): when the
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
  `Scrub` spawns a scrub driver, replying only on completion. Drivers count
  toward `inflight` so clean shutdown waits for them.

Startup order (`coordinator::spawn` → `run`): open disks → open each parity
disk's own intent log from its tail window (uuid-checked; an unreadable log
is recreated all-dirty — full recovery for that disk) → build `ArrayCore`
→ **`recover()` to completion** →
signal ready → serve. The array never serves IO before recovery finishes.
On a freshly-created array this first `recover()` *is* the initial parity
sync (create marks every region dirty), so the first boot reports
`was_clean=false`.

Shutdown order (`ArrayHandle::stop`): kill ublk devices (guest IO drains) →
join queue threads → `settle()` (flush all + clear intent + clean flag) →
coordinator shutdown → join.

## 5. Control plane

The CLI is **pool-oriented**, not config-file-oriented: every verb takes a
pool *name* as its first argument, never a path to a document. `main.rs` is
just `cli::dispatch(Cli::parse())`; the clap command tree and shared
plumbing (socket-path convention, `--device`/`--scan-dir` resolution,
name-or-GUID-prefix parsing) live in `cli.rs`, and each verb group has its
own sibling module:

- **`cli_offline.rs`** — `create`/`add`/`remove`. These run with **no
  daemon** for the pool (refused otherwise): `create` calls
  `create_cmd::format_pool` (anchors + mirrored config + intent logs on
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
- **`cli_control.rs`** — `stop`/`status`/`fail`/`replace`/`scrub`: RPC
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
`/tmp/ferraid-<pool>.sock` when `/run/ferraid` isn't creatable/writable
(`cli::default_socket`); a client resolves the same way unless `--socket` is
given (`cli::resolve_socket`). **Footgun:** an explicit `--socket` bypasses
`pool_admin::pool_daemon_running`'s liveness check (which only probes the
two conventional paths) — pointing `add`/`remove` at a pool whose daemon was
started with a custom `--socket` will not be refused.

Inside `start`, `ipc::serve` (`cli_daemon.rs`) maps
`RpcRequest::{Ping,Status,Stop,Fail,Replace,Scrub}` onto `CoordHandle`
calls; `CoordHandle` methods are sync mpsc round-trips into the coordinator
mailbox (safe from any thread). Member *names* (or GUID hex prefixes)
resolve against the config's `ArrayMeta` via `cli::resolve_member_spec`.
`ferraidd scrub` blocks until the scrub completes (uses an
unbounded-timeout request variant). There is no `Create`/`Add`/`Remove` RPC
— those verbs are offline-only and never touch a running daemon.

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
| new per-op behavior on the IO path | `array.rs` (+ sim test first) |
| new device backend | implement `BlockDev`; wire in coordinator |
| new admin verb | `CoordMsg` + `CoordHandle` + `rpc.rs` + `main.rs` handler (+ conformance test) |
| new on-disk metadata structure | build on `format/svp.rs`; follow the intent-log pattern (A/B slots + recompute story); place it via `meta_region.rs` + `WindowedDev`; document in docs/04 |
| new invariant/fault | `ferraid-sim` (see docs/05 §extending) |

Always: core change ⇒ sim test in the same PR; daemon change ⇒ conformance
test. The fuzz smoke runs in the default host suite and will veto many
mistakes for free.
