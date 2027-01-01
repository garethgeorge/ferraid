# Ferraid Architecture

> **Scope:** Workspace crate layering, feature flags, pure-core boundary, production runtime threading, and end-to-end I/O and lifecycle dataflows.  
> **Owned Crates / Entry Points:** `Cargo.toml`, `crates/ferraid-parity`, `crates/ferraid-core`, `crates/ferraid-proto`, `crates/ferraid-datapath`, `crates/ferraid-control`, `crates/ferraid-cli`.  
> **Related Docs:** [invariants.md](invariants.md) · [formats-and-metadata.md](formats-and-metadata.md) · [contracts.md](contracts.md) · [reusable-components.md](reusable-components.md) · [testing.md](testing.md)

## 1. Workspace Layering & Crate Dependency DAG

Ferraid is a 9-crate Linux-only Cargo workspace (`edition = "2024"`, `resolver = "3"`, `license = "GPL-3.0-or-later"`). All 9 crates build and test together via plain `cargo build` / `cargo test`.

```mermaid
flowchart TD
    parity["ferraid-parity\nGF(2^8) P/Q/R codec"]
    core["ferraid-core\nPure ArrayCore, sync, formats, config"]
    proto["ferraid-proto\nNDJSON RPC, StatusInfo, telemetry"]
    datapath["ferraid-datapath\nublk, io_uring, GPT, assemble, coord"]
    control["ferraid-control\nPoolService, OfflineOp, IPC, systemd"]
    cli["ferraid-cli\nferraid binary & ratatui TUI"]

    sim["ferraid-sim\nSimDev, SimExecutor, fuzzers, canaries"]
    test["ferraid-test\nKVM VM conformance harness"]
    fuzz["ferraid-fuzz\n14 Bolero byte targets (publish=false)"]

    core --> parity
    proto --> core
    datapath --> core
    datapath --> proto
    control --> core
    control --> proto
    control --> datapath
    cli --> core
    cli --> proto
    cli --> datapath
    cli --> control

    sim --> core
    sim --> proto
    test --> core
    test --> proto
    test --> datapath
    test --> control
    fuzz -. dev-dep .-> core
    fuzz -. dev-dep .-> datapath
    fuzz -. dev-dep .-> sim
```

Production layering flows strictly bottom-up: `ferraid-parity` → `ferraid-core` → `ferraid-proto` → `ferraid-datapath` → `ferraid-control` → `ferraid-cli`.

| Crate | Normal Workspace Deps | Feature Flags | Key External Deps | Ownership Summary |
|---|---|---|---|---|
| `ferraid-parity` | *(none)* | *(none)* | `fearless_simd` | `#![forbid(unsafe_code)]` positional `GF(2^8)` P/Q/R codec, runtime-dispatched SIMD kernels, erasure reconstruction, Intel ISA-L C oracle tests |
| `ferraid-core` | `ferraid-parity` | `test-utils`, 7 `canary-*` flags | `xxhash-rust`, `zerocopy`, `serde`, `ciborium` | Pure deterministic RAID engine (`ArrayCore<D>`), `BlockDev` / `AlignedBuf` / pools, clock-free `sync/` primitives, v2 (`FERRAID\0`) `SealedFrame` / `AbSlot`, CBOR `Config` (`512 KiB` A/B) & `TaskCheckpoints` (`checkpoints.state`, incl. `LastSweepSummary`), `ArrayMeta` (`MAX_MEMBERS = 258`, `ConfigPlacement` & derived `IntentPlacement`), `ConfigMirror`, `IntentLog` (CBOR header + raw `zerocopy` bitmap), `JobTerminalState` / `LastSweepSummary`, parallel `Clear` & single-pass parallel `SyncParity`, cold-path `FileDev`, `test_seed` |
| `ferraid-proto` | `ferraid-core` | `test-utils` | `serde` | Clock-free wire protocol (`WireRequest` / `WireResponse`, `RpcRequest` / `RpcResponse`), `ActionPlan` / `PlanAction`, shared `StatusInfo` / `ArrayStatus` / `VdevStatus`, `LatencyHist`, `RateWindow`, `write_amp_x100`, `TelemetrySampler` |
| `ferraid-datapath` | `ferraid-core`, `ferraid-proto` | `test-utils` | `libublk`, `io-uring`, `smol`, `event-listener`, `libc`, `xxhash-rust`, `serde`, `serde_json`, `anyhow`, `thiserror` | Linux `ublk` device shell & `UBLK_F_USER_RECOVERY`, `UringReactor` / `UringDev` / `MeteredUringDev`, coordinator thread & mailbox/peek/jobs/replace/admin/config, centralized backing opens, UEFI GPT codec/planners, host config/intent/rebuild persistence, `mountinfo`, discovery, two-phase assembly, preflight & planning |
| `ferraid-control` | `ferraid-core`, `ferraid-proto`, `ferraid-datapath` | `test-utils` (`dep:tempfile`) | `smol`, `event-listener`, `libc`, `serde`, `serde_json`, `anyhow`, `thiserror` | `OfflineOp` admin verbs (`pool create`, `add`, `remove`, `import`, `rebind`, `rename`, `recover`, `wipe`), `PoolService` (`serve`, `up`, `down`, orphan cleanup, `udev-link`), dual-socket NDJSON IPC reactor/client, `sd_notify` & `WatchdogGuard`, embedded systemd/udev/tmpfiles installer, `downcast_ref`-only error classification |
| `ferraid-cli` | `ferraid-core`, `ferraid-proto`, `ferraid-datapath`, `ferraid-control` | `default = ["tui"]`, `tui` (`dep:ratatui`, `dep:crossterm`) | `clap`, `clap_complete`, `env_logger`, `serde`, `serde_json`, `anyhow`, optional `ratatui` / `crossterm` | `ferraid` binary dispatch (`cli`, `cli_control`, `cli_offline`, `cli_daemon`, `inspect_config`), nested `--json` envelopes (`output`), `NO_COLOR`/`--plain`-safe `render`, `ferraid top` dashboard (`tui`) |
| `ferraid-sim` | `ferraid-core` (`test-utils`), `ferraid-proto` | forwards all 7 `canary-*` flags to `ferraid-core` | `rand`, `rand_chacha`, `arbitrary`, `xxhash-rust`, `serde_json` | Deterministic `SimDev` / `SimExecutor`, `ChaCha8Rng` substreams, workload harness & oracle (`fuzz/`), `ferraid-sim` CLI binary, `sim`, `sim_soak`, and `sim_canaries` test binaries |
| `ferraid-test` | `ferraid-core`, `ferraid-proto`, `ferraid-datapath`, `ferraid-control` (all `test-utils`) | *(none)* | `anyhow`, `libc`, `rand`, `sha2` | Root KVM VM conformance harness (`ArrayRig`, `DaemonChild`, `DmDevice`, `LoopDev`, `fs`, `workload`) and `conformance`, `dm_faults`, `dm_soak` binaries |
| `ferraid-fuzz` | *(empty `[dependencies]`)* | *(none)* | dev-deps: `bolero`, `arbitrary`, plus `core`, `datapath`, `sim` | Pure Bolero crate (`publish = false`, zero `[[bin]]`) housing all 14 `fuzz_*` byte targets and checked-in `tests/__fuzz__/` corpora & dictionaries |

The 7 `canary-*` feature flags on `ferraid-core` (re-exported by `ferraid-sim`) inject deliberate bugs strictly for simulation falsifiability proofs; see [invariants.md](invariants.md#6-7-canary-falsifiability-matrix).

## 2. Pure Core & Monomorphization Boundary

### `ferraid-parity`
- Compiles with `#![forbid(unsafe_code)]` and is re-exported from `ferraid-core` as `ferraid_core::parity`.
- Positional `GF(2^8)` arithmetic over polynomial `0x11d` with generator `g = 0x02`: `ParityKind::P` (`1`), `ParityKind::Q` (`2^{s_i}`), `ParityKind::R` (`4^{s_i}`).
- Bounds: `MAX_PARITY = 3`, `MAX_DATA_SLOT = 254` (`DataSlot(255)` is rejected because `2^255 == 2^0 == 1`), `MAX_DATA_DISKS = 255`.
- Portable SIMD dispatch via `fearless_simd` with zero steady-state heap allocations; `encode` and `verify` fuse `P`/`Q`/`R` passes over L1-resident `FUSE_CHUNK_BYTES = 4096` slices via shared `encode_chunk` (bounding `verify` scratch per parity to `min(shard_bytes, 4096)`). Every `ParityCode` method tags buffers explicitly (`DataShard`, `ParityShard`, `ParityShardMut`, `Shard`, `ShardMut`). See [crates/ferraid-parity/README.md](../crates/ferraid-parity/README.md) for the full math specification.

### `ferraid-core`
- **Monomorphized hot path:** All core types (`ArrayCore<D>`, `IntentLog<D>`, `ConfigMirror<D, T>`, `DataDiskManager<D>`, `ParityDiskManager<D>`, `IntentMeteredDev<D>`) are generic over `D: BlockDev` (`crates/ferraid-core/src/blockdev.rs`). There is zero `dyn BlockDev` on the I/O hot path.
- **Single-threaded cooperative async:** Interior mutability uses `Cell` / `RefCell`, and all `ArrayCore` / `IntentLog` methods take `&self`. A `RefCell` borrow is never held across `.await` or `Waker::wake()`.
- **Strict purity rules:**
  - No thread/task `spawn`.
  - No wall clock / ambient time (`ArrayCore::now_ticks` is caller-injected via `set_now_ticks` / `clear_idle`).
  - No OS entropy (GUIDs and `boot_id` are generated outside `ferraid-core`).
  - No dependence on `HashMap` iteration order (uses `BTreeMap`, `BTreeSet`, and fixed arrays).
  - No durability side effects in `Drop` (`Drop` only releases locks, wakes waiters, returns pooled buffers, decrements `inflight`, stamps write generations, or drops handles).
- **Sole cold-path OS adapter:** `crates/ferraid-core/src/file_dev.rs` (`FileDev`, blocking `pread`/`pwrite`/`sync_data` plus `flock_exclusive_nonblocking_udev_tolerant`). None of the RAID, intent, config, or `sync/` logic depends on OS time or threads.
- **Geometry (`crates/ferraid-core/src/layout.rs`):** Positional 1:1 mapping where virtual byte `X` of data vdev `i` equals byte `X` of data disk `i`. `ArrayLayout` enforces power-of-two `region_size >= BLOCK_ALIGN` (`DEFAULT_REGION_SIZE = 1 GiB`), `num_data >= 1`, and `num_parity >= 1` (`ArrayMeta::validate` checks `io_align <= region_size`). Internal sweeps use `SWEEP_CHUNK_BYTES = 256 * 1024` (with buffers clamped via `ArrayCore::sweep_buf_len()` to `SWEEP_CHUNK_BYTES.min(parity_cover.max(io_align))`). Shorter data disks implicitly zero-pad up to `parity_cover = align_up(max_data_len, meta.io_align)`.

## 3. Production Runtime Threading & Async Model

A running pool daemon (`ferraid serve <PoolGuid>` or `ferraid up --foreground`) separates kernel `ublk` queues, the single-threaded RAID/`io_uring` coordinator, blocking cold offloads, read-only IPC observation, and systemd watchdog checks:

```mermaid
flowchart LR
    kernel["Linux kernel\n/dev/ublkbN (per data vdev)"]
    vd["ferraid-vd{vdev} (1 per data vdev)\nnr_queues=1, queue_depth=64 (SQ=128, CQ=256)\nUblkQueue + LocalExecutor\nReplyRouter + ScratchPool + vd_pump_task"]
    coord["ferraid-coord (1 thread)\nLocalExecutor<'static>\nUringReactor (SQ=1024, CQ=8192)\nRc<ArrayCore<MeteredUringDev>>\nRc<ConfigManager<UringDev>>\nJobRegistry + 1s housekeeping"]
    unblock["smol::unblock pool\nConfigManager host commits,\nspare prep, checkpoints.state,\nublk.json hash sync, Execute preflight"]
    service["PoolService main loop\n2-fd poll([wake_fd, late_attach_fd])\nattach_late_vdev + symlink + AddVdev"]
    disks["Backing devices\nO_DIRECT | O_EXCL + flock"]
    peek["PeekHandle\nRwLock<Arc<CoreSnapshot>>\nAtomicDiskTelemetry / AtomicIoClassHist\nEventLog (256) + Telemetry ring (120)"]
    ipc["ferraid-ipc (smol reactor)\nadmin.sock (0600)\nmon.sock (0660 root:ferraid-mon)"]
    wd["ferraid-watchdog\nWatchdogGuard"]

    kernel <-->|"ublk io_cmd / commit"| vd
    vd -->|"DoorbellChannel<CoordMsg>\n(EventfdDoorbell)"| coord
    coord -->|"QueueBridge / DoorbellChannel<IoReply>"| vd
    coord -->|"DoorbellChannel<LateAttachRequest>"| service
    service -->|"CoordMsg::AddVdev"| coord
    coord <-->|"CoordState::run_offload\n+ wake_doorbell"| unblock
    coord <-->|"io_uring Read/Write/Fsync"| disks
    coord -->|"publish on transitions\n& 1s tick"| peek
    ipc -->|"read-only RPCs inline\n(zero mailbox hop)"| peek
    ipc -->|"mutating RPCs\nvia smol::unblock"| coord
    wd -->|"CoordHandle::heartbeat"| coord
```

### Transport & Wakeup Mechanics
- **`DoorbellChannel<T>` (`crates/ferraid-datapath/src/coordinator/mailbox.rs`):** A closed-aware `Mutex<ChannelState<T>>` (`VecDeque<T>` + `closed`) paired with an edge-triggered `EventfdDoorbell` (`eventfd(0, EFD_CLOEXEC)`). Only the empty → non-empty push rings the eventfd, coalescing bursts into a single wakeup. `CloseOnDrop<T>` closes and drains the channel on exit or panic unwind so waiting RPC callers disconnect immediately.
- **Queue → Coordinator:** `ferraid-coord` keeps an 8-byte `opcode::Read` armed on its mailbox eventfd (`DOORBELL_USER_DATA = u64::MAX`) inside `UringReactor`.
- **Coordinator → Queue:** Each `ferraid-vd{vdev}` spawns an auxiliary `vd_pump_task` via `UblkIoHandler::spawn_aux` that keeps an 8-byte `opcode::Read` of `bridge.eventfd_raw()` armed on the queue's own `ublk` `io_uring` (`UblkUringData::Target`). Replies wake parked per-tag `Waker`s in the thread-local `ReplyRouter`. On `UblkQueue` idle transitions, `UblkIoHandler::on_idle` clears the queue-local `ScratchPool` alongside `libublk`'s `MADV_DONTNEED`, while both `ferraid-vd{vdev}` and `ferraid-coord` (via `on_housekeeping_tick`) periodically decay unused low-watermark buffers inside RAM-/cgroup-sized byte budgets (`io/mem_budget.rs`).
- **Offload Wakeup:** Blocking cold operations (`CoordState::run_offload`) run on `smol::unblock` wrapped in `wake_doorbell` (`DoorbellWakeFuture`), ensuring the task is marked runnable on `smol::LocalExecutor` *before* ringing the coordinator's eventfd.
- **Lock-Free Peeking (`crates/ferraid-datapath/src/coordinator/peek.rs`):** Read-only RPCs (`Ping`, `Status`, `Events`, `TelemetryHistory`) run inline on `ferraid-ipc` against `PeekHandle` without entering the coordinator mailbox. Healthy I/O never allocates or publishes a `CoreSnapshot`; snapshots publish only on degraded reads, errors, health/intent transitions, job state changes, or the 1 s housekeeping tick.
- **Per-I/O Metering (`crates/ferraid-datapath/src/io/metered_dev.rs`):** `MeteredUringDev` wraps `UringDev`, timing each op with `Instant::now()` and recording microseconds via `Relaxed` atomics into shared `Arc<AtomicDiskTelemetry>` (`IoClass::{Data, Parity, Intent, Config}`, 24 log2-µs buckets).

## 4. End-to-End I/O & Lifecycle Dataflows

### Guest Read (`ArrayCore::read`)
1. `VdQueueHandler::handle_io` (`crates/ferraid-datapath/src/ublk/array_target/queue_pump.rs`) checks `bytes <= io_buf.len()`, checks out an `AlignedBuf` from the queue-local `ScratchPool`, sends `CoordMsg::Io { vdev, tag, op: VdevOp::Read { off, buf }, reply }`, and awaits `TagReply`.
2. `ArrayCore::read` (`crates/ferraid-core/src/array/read_heal.rs`):
   - **Healthy fast path:** Lock-free passthrough via `HealthyData::read` (no `RangeLockTable`). On a fatal error, `heal_vdev_locked` locks the range in `RangeLockTable`, re-checks `lease.is_valid()`, and reconstructs via `reconstruct_vdev_range_into(..., skip_healthy_vdev: Some(vdev))`. If `ArrayCore::is_read_only()` is false, it attempts sector self-healing (`lease.write`, `lease.flush`, verify-read via `HealthyData::read_no_fail` → `read_pinned_no_fail`, byte equality check), calling `lease.mark_failed_if_valid` only if heal fails (and always returning reconstructed bytes). If `is_read_only()` is true, it skips all writes/flushes, fails the disk preserving `IoOpKind::Read`, and returns reconstructed bytes.
   - **Degraded path (`degraded_read`):** Locks exact `[off, end)` aligned to `io_align` via `ArrayCore::lock_range`, re-checks `as_healthy()`, increments `degraded_reads`, and reconstructs exact bytes via `reconstruct_vdev_range_into` / `reconstruct_span_into` (chunking at `SWEEP_CHUNK_BYTES` and `clamp_to_unhealthy_data_boundary`, avoiding read amplification on small I/O).
3. **Minimal-parity concurrent reconstruction (`try_reconstruct_span_into` / `reconstruct_span_into`, `crates/ferraid-core/src/array/reconstruct.rs`):** Zero-fills shorter disks past `m.len()` (counted as present). Takes `ParityMask(u8)` (selecting `0` parities when all data disks are healthy, e.g. parity sync) and `SurvivorDataPolicy::{FallbackToParity, AbortOnFatalData}`, returning `ReconstructOutcome::{Ready, InsufficientParity}` (`reconstruct_span_into` wraps `FallbackToParity` and maps `InsufficientParity` to `DevError::Dead`). Selects only `initial_missing_data` healthy parities in `P → Q → R` order. Reads healthy data disks in drain-all waves of `DATA_IO_BATCH = 16` alongside selected parities (using non-`async` `join_parity_opt` / `join_parity_mut` fan-out helpers); on a fatal survivor read error under `FallbackToParity`, preserves already-read shards and fetches only the minimum additional unread healthy parities. Decodes via `ParityCode::reconstruct_subset`.
4. Coordinator always returns `Some(buf)` in `IoReply` (on both success and error); `VdQueueHandler::handle_io` re-wraps it in `PooledBuf::from_buf` for recycling, copies `returned[..copy_len]` into `io_buf`, records end-to-end latency in `AtomicIoClassHist`, and commits via `q.submit_io_commit_cmd`.

### Guest Write (`ArrayCore::write`, `crates/ferraid-core/src/array/write.rs`) — RMW & Degraded `reconstruct_write`
There is no separate full-stripe write path; every write covers the exact aligned `[off, off + len)` span:
1. `VdQueueHandler::handle_io` rejects writes with `-EROFS` when `read_only`, copies `io_buf[..bytes]` into a pooled `AlignedBuf`, and sends `VdevOp::Write` to `ferraid-coord`.
2. `check_request` validates `len > 0`, `io_align` alignment, and bounds; non-healthy `vdev`s (`Failed`/`Absent`/`Rebuilding`) require `missing_data <= num_healthy_parity` (else `DevError::Dead`).
3. Acquires `IdleClearGate::enter_write(regions)` (`ArrayCore::idle_clear_gate`) **before** stripe locks (waits if any region is `clearing`, then increments `in_flight_writes[r]` via `RegionWriteGuard`).
4. Acquires exclusive `io_align`-unit range lock in `RangeLockTable` via `ArrayCore::lock_range` (conflict-ordered range-FIFO).
5. Calls `mark_regions_dirty(regions)` on every `writable_parity()` member — blocks until durable on each parity disk's intent log (elided in RAM fast path when already dirty).
6. **Healthy fast path (`write_healthy_locked`):** Acquires generation-stamped `HealthyData` lease, reads `old_data` and each `WritableParity`'s old parity concurrently (`join2` + `join_opt_array`), computes `delta = old_data ^ new_data`, applies `ParityCode::apply_delta`, writes new data **strictly first** (`data_lease.write`), and writes all still-valid `active_parity` leases concurrently (`write_parities_concurrently`).
   - Fatal parity read/write errors degrade-and-continue (`HealthyWriteOutcome::Committed` — healthy data is ground truth).
   - Fatal data read/write errors self-mark the disk `Failed`; if `missing_data <= num_healthy_parity`, `write_healthy_locked` returns `HealthyWriteOutcome::FailoverToDegraded` (dropping scratch buffers and `WriteStampGuard` by lexical scope) and `ArrayCore::write` seamlessly falls back to `degraded_write_locked` within the same request (zero `-EIO` to guest FS; transient errors never fail over).
   - **Transient parity write rollback:** Reverses `apply_delta` across written parities, restores `orig_data`, rolls back concurrently (failing any disk whose rollback write fails), pins `regions` in `RegionDirtyTracker::unsettled`, and returns `Err`.
7. **Degraded / `Rebuilding` path (`degraded_write_locked`):**
   - `missing_data == 1`: reads `N - 1` healthy data disks (`read_zero_extended`), plugs `new_data` at `vdev`, runs `ParityCode::encode` (zero parity reads), and writes writable parities via `write_parities_concurrently`.
   - `missing_data >= 2`: reads `N - missing_data` healthy data + `missing_data` healthy parities → `ParityCode::reconstruct_subset` → plugs `new_data` at `vdev` → `encode_parity_with_override` (preserving old shards for rollback) → writes writable parities.
   - **Parity-first for `Rebuilding` `vdev`:** Writes all writable parities first (including `Syncing` `Q` when `P = Healthy, Q = Syncing` and `missing_data == 1`), and writes `new_data` to the `WritableData` spare only after parities succeed (calling `mark_failed_if_valid` even on transient post-parity spare write failure).
   - **Transient partial-parity rollback (`rollback_degraded_parities`):** On `missing_data == 1` (`P >= 2`), tries reading an unwritten strictly-`Healthy` parity to reconstruct `old_vdev` and roll back written parities; if rollback cannot recover `old_vdev`, fails either the split written parities (keeping surviving healthy parity + `Rebuilding` `vdev` consistent on `OLD`) or unwritten writable parities + `Rebuilding` `spare_lease` (preventing stale promotion against `NEW` parity) via `fail_parity_leases`, and pins `regions` unsettled.
8. `WriteStampGuard` (dropped *before* `_guard` and `_write_gate`) guarantees `write_gen += 1` precedes `in_flight_writes` decrement. Ack means **accepted** (may reside in volatile disk write cache), not durable.

### Flush, `settle`, and `clear_idle` (`crates/ferraid-core/src/array/{flush_proof,settle}.rs`)
- **`flush(vdev)`:** Concurrent drain-all flush across all writable parities (plus the `WritableData` spare if `Rebuilding`); fails only if the data disk errors (while still healthy) or surviving writable parities drop below `missing_data`. On `VdevOp::Flush` (`coordinator/guest_io.rs`) and clean-shutdown `CoordState::on_settle`, `ensure_failed_data_persisted` commits any unpersisted runtime `Failed` data disks to `ConfigMirror` **strictly before** replying `0` or calling `core.settle()` (returning `-EIO` / `Err` if persistence fails while `total_replica_count() > 0`).
- **`settle()`:** Refuses while `ArrayCore::recovery.is_active()`. Calls `flush_all_writable()` (producing a private zero-sized unforgeable `AllWritableFlushedProof`), skips `settle_parity_logs` if `has_unflushed_failed_data()` (`DataDiskManager::{write_epoch, flushed_epoch}`), otherwise clears non-`unsettled` dirty bits on `healthy_parity()` only and sets `clean_shutdown = 1` only when non-degraded, zero `unsettled`, and bitmap empty.
- **`clear_idle(now_ticks, dwell_ticks)`:** Driven on the 1 s housekeeping tick with `DWELL_MS = 10_000 ms` (guarded by `idle_clear_running`, and held off in `on_housekeeping_tick` while `unpersisted_failed_data_guids()` is non-empty). Collects idle, non-`unsettled`, non-busy candidates strictly from `healthy_dirty_region_union()` (never `Syncing` parity). Issues one whole-device `flush_all_writable()`, groups candidates by bitmap page (`candidates.chunk_by(|a, b| a / REGIONS_PER_PAGE == b / REGIONS_PER_PAGE)`), acquires non-blocking `IdleClearGuard`s (backed by `BTreeSet<u64>` in `IdleClearGateState::clearing`), calls `p.clear_dirty(&p_batch)` once per eligible parity per page (`clear_idle_page_on_parity`), and calls `on_region_cleared` strictly when zero parities returned transient `Err` — decoupled from full-region `RangeLockTable` locks.
- **Hot-path pooling & lock wake batching:** `ArrayCore::scratch` scales to `((data.len() + parity.len()) * 4).max(64)` to avoid churn on concurrent RMW / wide degraded reads. `RangeLockTable` (`crates/ferraid-core/src/sync/range_lock.rs`) reuses `earlier_ranges` and `wake_overflow` (capped at `MAX_RETAINED_SCRATCH = 256`) with stack-inline `RangeWakeBatch` (`INLINE_WAKERS = 4`), avoiding per-unlock heap allocations while keeping wake strictly after `RefCell` drop.

### Boot, Recovery & `UBLK_F_USER_RECOVERY` Attach
Orchestrated by `PoolService::run_with_progress` (`crates/ferraid-control/src/control/pool_service/worker.rs`), `coordinator/boot/{mod,intents,assemble}.rs`, and `ublk/array_target/{mod,queue_pump,recovery,attach}.rs`:
1. Acquire `PoolLockGuard` **strictly before** any host-config scan or disk open.
2. `coordinator::spawn_with_options` runs `boot::assemble_core`: generates `boot_id` via `getrandom(2)`, executes two-phase assembly (`disk::assemble::assemble_for_daemon`), and arms the coordinator eventfd doorbell on `UringReactor`.
3. If R/W: runs `ConfigMirror::roll_forward_reporting_failed` (dropping unreachable host replica only when disk replicas remain) and `fence_absent_parity_at_boot` (if `--allow-missing-disks` and any `Ok | Syncing` parity is absent, bumps its `parity_epoch` and marks it `Failed`; `ConfigUpdateOutcome::InDoubt` aborts boot).
4. Immediately drops handles for already-committed `MemberState::Failed` data disks (parity is authoritative during recovery), constructs `DataMemberInit::Clearing` / `DataMemberInit::ClearingFailed` for `MemberState::Clearing` data slots and `ParityMemberInit::Syncing` (`ParitySlotState::Syncing`) for `MemberState::Syncing` parity slots, wraps present data/parity `UringDev`s in `MeteredUringDev`, derives `parity_cover` from persisted `meta.io_align`, opens/recreates per-parity `IntentLog`s (`open_boot_parity_intents`), constructs `ArrayCore::new(...)` (calling `set_read_only(opts.read_only)`), and resolves off-array `checkpoints.state` entries against `healthy_dirty_region_union()` (`boot_dirty_regions`). On R/W boot, clears `clean_pause = false` on disk for every active `RebuildData` / `ReplaceParity` / `SyncParity` entry strictly before enabling guest I/O.
5. Writes atomic `meta.json`, installs signal handlers (`SIGINT`/`SIGTERM` → `eventfd`, 3rd signal `_exit(130)`), binds `admin.sock` and `mon.sock` immediately (so `Ping`/`Status`/`Events`/`Stop` work during recovery via `PeekHandle`), and starts `WatchdogGuard` when `$NOTIFY_SOCKET` and `$WATCHDOG_USEC` are configured.
6. Drives `recover_step_bytes(RECOVERY_STEP_BYTES)` (`RECOVERY_STEP_BYTES = SWEEP_CHUNK_BYTES`) strictly across `healthy_dirty_region_union()` (checking `healthy_parity().all(|p| p.was_clean_shutdown())`, so `Syncing` parity disks with all-dirty intent logs never trigger a blocking full-array boot recovery!) to completion (`boot.waiter`), publishing `InProgressRegion` byte progress (`OpUnit::Bytes`) and sending systemd `STATUS=` updates. On shutdown interruption (`Ok(None)`) or fatal recovery error (`Err(e)`), `start_boot_recovery` intentionally keeps `jobs.recovery` active until coordinator teardown (setting `shutdown_flag.set(true)` on fatal error) so housekeeping and online admin RPCs stay gated during `abort_boot`. (Read-only boot skips all writes, marks `was_clean = read_only_was_clean`, and logs/surfaces `PoolWarning::ReadOnlyDirtyDegraded { dirty_regions }` when `(!read_only_was_clean || dirty_regions > 0)` with degraded data.)
7. **Strictly after recovery:** Calls `attach_or_recover_vdevs` — reattaches quiesced `ublk` devices from validated `ublk.json` (`UBLK_F_USER_RECOVERY | UBLK_F_USER_RECOVERY_REISSUE`) or creates fresh devices strictly for `VdevSpec.expose_at_boot == true` slots (withholding `MemberState::Clearing` data disks; writing `ublk.json` strictly *before* `UBLK_U_CMD_START_DEV`), creates `/dev/disk/by-ferraid/<pool>/<member>` symlinks, and sends `CoordMsg::SetVdevs`.
8. Sends systemd `READY=1`, then enters the post-ready `libc::poll([wake_fd, late_attach_fd])` loop in `PoolService::run_with_progress` (prioritizing shutdown signals on every wakeup) to handle cold-path `ublk` late-attach requests.

### Background Jobs, Job Chaining, Live Replace & `ublk` Late-Attach
- **`JobRegistry` (`crates/ferraid-datapath/src/coordinator/jobs/`):** Tracks `recovery` (`OpKind::Resync`, non-cancellable, `job_id = 1`; driven by `coordinator/recovery.rs`), `clear` (`OpKind::Clear`, pause/resume-only, non-cancellable), `sync_parity` (`OpKind::SyncParity`, pause/resume-only by default, dynamically cancellable when claimed for a parity replacement, mutually exclusive with `rebuild`), `rebuild` (`OpKind::Rebuild`, data-only, cancellable), `scrub`, and `verify` (cancellable; driven by `coordinator/sweep.rs`), plus `idle_clear_running` and `JobHistory`. Encapsulates `GuestIoActivity`/`JobPacer` (`jobs/pacer.rs`), `TestRebuildGate` (`jobs/test_gate.rs`), and the cooperative step/checkpoint drivers (`jobs/stepper.rs`).
  - *Strict role-first job slot claiming & dynamic cancellability:* `replace_job_slot` maps `MemberRole::Data => jobs.rebuild` and `MemberRole::Parity => jobs.sync_parity` (mutually exclusive). `BackgroundJob::cancellable: Cell<bool>` flips to `true` for parity replacement (`set_cancellable(true)`) and resets to `default_cancellable` inside `reset_tokens()` on `clear_active()` / `abort()`, so cancelling a newly added `sync` returns `InvalidRequest`.
  - *Acceptance & outcome symmetry:* `CoordState::publish_job_started` mirrors `finish_job` — recording `JobTarget { disk, guid: Option<Guid> }` (`guid: Some` for single-target jobs, `None` for multi-target jobs), calling `job.publish_snapshot()` and `state.publish_snapshot()`, and emitting `EventKind::JobStarted` *before* returning `Ok(JobHandle)`. `finish_job` pushes `CompletedJob` into `history` *before* calling `job.clear_active()`.
  - *Boot job chaining (`maybe_start_next_pending_boot_job`):* After boot recovery finishes, queued background tasks auto-chain strictly in priority order: `resume_rebuild -> Clear -> SyncParity`. If an urgent online `ReplaceJob` starts while `ClearJob` is running, `preempt_clear_for_replace` cooperatively preempts `ClearJob`, detaches `ArrayCore::clear` without overwriting `checkpoints.state`, re-queues remaining `Clearing` targets at their durably flushed phase/cursor, and automatically resumes `ClearJob` (followed by any queued `SyncParity`) once `ReplaceJob` exits.
- **Core sweep module split, batching, pacing & ABA protection:** `SweepSlot<S, B>` (`crates/ferraid-core/src/array/sweep.rs`) pairs `AsyncMutex` with a monotonic `SweepGen(u64)` so cancel+restart cannot corrupt buffers or let a stale task cancel a successor sweep; `recovery`, `data_rebuild`, and `parity_sync` share `MemberCodewordBufs`. Data rebuild lives in `crates/ferraid-core/src/array/data_rebuild.rs` (`ArrayCore::data_rebuild`, `replace_data_disk_at_cursor`, `data_rebuild_step`, `data_rebuild_regions`, `data_rebuild_report`, `cancel_data_rebuild`, `DataRebuildReport`). All parity generation (replacement and newly added) lives in `crates/ferraid-core/src/array/parity_sync.rs` (`ArrayCore::parity_sync`, `replace_parity_disk_at_cursor`, `start_parity_sync_at_cursor`, `parity_sync_step`, `parity_sync_regions`, `parity_sync_report`, `parity_sync_cursors`, `flush_syncing_parities`, `cancel_parity_sync` guarded on `is_replacement`, `detach_parity_sync` guarded on `!is_replacement`, `ParitySyncReport` with `active_slot_mask: u8`, `is_slot_active(u8)`, and `includes_target(DiskRef)`). Both `data_rebuild_regions` and `parity_sync_regions` clamp to `off < cursor`. Batches run `recover_step_bytes(SWEEP_CHUNK_BYTES)`, `clear_step(SWEEP_CHUNK_BYTES)`, `scrub_step(SWEEP_CHUNK_BYTES)`, `verify_step(SWEEP_CHUNK_BYTES)`, `data_rebuild_step(SWEEP_CHUNK_BYTES)`, and `parity_sync_step(SWEEP_CHUNK_BYTES)` (`clamp_step_span`). For `clear`, `data_rebuild`, `parity_sync`, `scrub`, and `verify`, `GuestIoActivity` / `GuestIoGuard` / `JobPacer` (owned by `JobRegistry`, wired into `CoordState::on_io`, stateless `drive_step_job` for `scrub`/`verify`, and monomorphized `CheckpointedStepper` / `drive_checkpointed_steps` for `clear`/`data_rebuild`/`parity_sync`) keep full 256 KiB steps with zero clock/timer overhead when idle; while foreground guest I/O is active or within `GUEST_ACTIVITY_WINDOW = 100 ms`, they throttle steps to `THROTTLED_STEP_BYTES = 64 KiB` with a `GUEST_ACTIVE_STEP_PAUSE = 2 ms` wait via `wake_doorbell(smol::Timer)` strictly before `post_step` and `cadence.evaluate` (immediately interruptible on `Pause`/`Cancel`/`Preempt`/`Shutdown`, keeping `ferraid-core` clock-free). Cooperative pause/resume/cancel checks run strictly between batches (never holding a stripe lock).
- **Checkpoint cadence & failure retry:** `drive_checkpointed_steps` evaluates `CheckpointCadence` (`1 GiB` or `60 s`) **strictly after** `CheckpointedStepper::post_step` (so a `Pause`, `Preempt`, or `Shutdown` arriving during a slow config-commit promotion is honored immediately on the same step) and feeds `CheckpointFlushResult` into `CheckpointCadence::record_flush`. `mark_attempt_failed()` keeps `last_ckpt_cursor` untouched and imposes a bounded retry cooldown (`time_threshold.min(5 s)`) so failed flushes retry promptly without storming `flush()` per step; `mark_paused()` records that at least one target wrote `clean_pause = true` even if a sibling or `checkpoints.state` `fdatasync` failed, ensuring resume still flips `clean_pause = false` before stepping.
- **Outcome persistence:** Completed `scrub` and `verify` sweeps persist `LastSweepSummary` via `disk::checkpoints::write_last_sweep` into the unified `1 MiB` A/B container `<intent_dir>/<pool_guid_hex>/checkpoints.state` (outside `Config`, kept for the pool's lifetime even when `entries` is empty) and reload it on boot into `StatusInfo::last_sweep`.
- **`ClearJob` (`crates/ferraid-datapath/src/coordinator/clear.rs`, `crates/ferraid-core/src/array/clear.rs`):** Tracks `Cell`-based `ClearTarget` state and clears all `MemberState::Clearing` data disks concurrently in `DATA_IO_BATCH` waves sharing one 256 KiB zeroed `AlignedBuf` (`ClearPhase::Payload`, zero stripe locks), then zeroes any expanded parity tail `[existing_cover..target_cover)` once along a shared monotonic `parity_tail_cursor` across `writable_parity()` (`ClearPhase::ParityTail`). Persists checkpoints to `checkpoints.state` via `CheckpointCadence` (flushing target disks/parity only) plus a mandatory checkpoint on `Payload -> ParityTail`. Enforces `ClearJob::ensure_parity_tail_fenced` (`ensure_failed_parity_persisted`) before advancing any `ParityTail` checkpoint past `existing_cover`. Promotes each disk individually as its payload + required tail complete via `commit_config_adding_replica` (activating blank GPT Partition 2, setting `Clearing -> Ok`, and atomically fencing any runtime-failed parity `Failed` + `parity_epoch += 1` in the same commit), removes its checkpoint strictly *after* commit, and pushes a `LateAttachRequest` (carrying the freshly committed `ArrayMeta` and `config_hash_hex`) onto `DoorbellChannel<LateAttachRequest>`.
- **`ublk` late-attach (`PoolService::run_with_progress`, `ArrayHandle::attach_late_vdev`):** Woken via `late_attach_fd` in the 2-fd `poll([wake_fd, late_attach_fd])`, `PoolService` calls `handle.attach_late_vdev(req)` (which spawns the `ublk` device, atomically updates `ublk.json` sorted by numeric slot index with the fresh `config_hash_hex` strictly before `UBLK_U_CMD_START_DEV`, and unconditionally appends `(VdevInfo, JoinHandle)` if shutdown raced in-flight), creates `/dev/disk/by-ferraid/<pool>/<member>`, and notifies `ferraid-coord` via `CoordMsg::AddVdev(AttachedVdevBinding)`.
- **`SyncParityJob` (`crates/ferraid-datapath/src/coordinator/sync_parity.rs`):** Tracks `Cell`-based `SyncParityTarget` state and populates all `MemberState::Syncing` parity disks (`Q` and/or `R`) online in a **single** data-read pass via `ParityMask(u8)` and `ArrayCore::start_parity_sync_at_cursor`, supporting asymmetric per-parity resume cursors and `checkpoints.state` persistence (`clean_pause` + `boot_dirty_regions` fencing). Promotes each completed parity disk individually via `commit_config_adding_replica` (`Syncing -> Ok`, activating blank GPT Partition 2), removing its checkpoint strictly *after* commit.
- **`ReplaceJob` (`crates/ferraid-datapath/src/coordinator/replace/{mod,launch}.rs`):** Preempts any active `ClearJob` (`preempt_clear_for_replace`), runs single-pass `prepare_spare_disk` on the held `VerifiedTarget<ReadWrite>`, performs zero intermediate config commits (persists `Failed` on fresh start, writes `checkpoints.state` with `clean_pause = false`, swaps into `ArrayCore`, drops old replica, runs `ArrayCore::data_rebuild_regions` or `ArrayCore::parity_sync_regions` if resuming a crashed data rebuild or parity replacement, checkpoints every `1 GiB` or `60 s` tracking `flushed_cursor: Cell<u64>` so a failed spare flush holds the durable checkpoint cursor across periodic, clean-pause, resume, and shutdown checkpoints, flushes & sets `clean_pause = true` on clean pause/shutdown via `flush_all_for_pause`, commits one config update on completion via `commit_config_adding_replica` — updating parity `usable_bytes` to `align_down(new_payload_len, io_align).max(required_len)` while keeping data `usable_bytes` fixed at `required_len` — then removes its checkpoint entry and stale old host intent file, and chains into any re-queued `ClearJob` / `SyncParityJob`).

### Phased Shutdown
`ArrayHandle::do_stop_with_phases` (`crates/ferraid-datapath/src/ublk/array_target/mod.rs`) emits `EventKind::StopPhase` across:
1. **`DrainingUblk`:** Two-phase `teardown_attached_vdevs` — Pass 1 `kill_dev` on all vdevs → join all `ferraid-vd{vdev}` threads → Pass 2 `del_dev` on all vdevs.
2. **`SettlingParity`:** `coord.settle()` flushes member disks and settles intent logs.
3. **`SyncingMetadata`:** `coord.shutdown()` cancels housekeeping, wakes parked jobs, drains `inflight == 0 && !reactor.has_inflight()`, marks `peek.mark_stopped()`, closes mailbox, and joins `ferraid-coord`.
4. **`RemovingLinks`:** Unlinks `ublk.json` *only if* `teardown_del_errors` is empty (preserving it for retry otherwise) and removes `/dev/disk/by-ferraid/<pool>` symlinks guarded by `.pool_guid`.
5. **`Complete`:** `PoolService` sleeps briefly so `WaitEvents` pollers observe `Complete`, then `RuntimeLifecycleGuard::teardown()` unlinks sockets, removes `meta.json`, releases `PoolLockGuard`, and restores signals.
