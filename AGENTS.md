# Ferraid — Agent & Contributor Guide

Ferraid is a userspace parity RAID on Linux ublk: each data disk (typically GPT
Partition 1) is passed through 1:1 as its own ublk device (plain XFS/ext4, zero
ferraid metadata inside the mounted area), with redundancy in daemon-internal
positional `GF(2^8)` P/Q/R parity disks implemented by `ferraid-parity`.
Array membership and configuration (`ArrayMeta` in v2 `FERRAID\0` CBOR `Config`
slots, `512 KiB` contiguous A/B slots in `1 MiB` containers, 1-phase monotonic
commit) are replicated across GPT Partition 2
(`FERRAID_META_TYPE_GUID`) and the host config directory
(`<dir>/<pool_guid_hex>/config.img`, default `/var/lib/ferraid/pools`,
overridable via `--host-config-dir <DIR>`), controlled by `ConfigPlacement`
(`OnDisk` by default, or `Host` via `--host-only-config`). Parity write-intent
logs are controlled pool-wide by `IntentPlacement` (`OnDisk` by default:
symmetric `8 MiB` same-disk `FERRAID_INTENT_TYPE_GUID` GPT Partition 3 on
parity disks with matching `8 MiB` tail slack on data disks, `11 MiB` total GPT
overhead; or `Host` via `--host-only-intent`, `--intent-log-dir`, or
`--host-only-config`: off-array `<intent_dir>/<pool_id>/intent_<member_id>.img`
(`intent_*.img`)), alongside `<intent_dir>/<pool_id>/checkpoints.state`
(`TaskCheckpoints` + `LastSweepSummary` in a `1 MiB` A/B container, kept for the
pool's lifetime) for resumable rebuilds, online parity syncs (`SyncParity`),
and online data-disk clearing (`OpKind::Clear`). Members have deterministic
labels (`MemberMeta::label()`, e.g. `data-0`, `parity-0`) and committed states
`MemberState::{Ok, Failed, Clearing, Syncing}` (with runtime
`DataSlotState::{Clearing, ClearingFailed}` fault isolation). The CLI (`ferraid`)
is pool-oriented (`ferraid pool create <pool> --data ... --parity ...`,
`ferraid disk add <pool> --data ...` defaulting to zero-invalidation online
parallel clearing + `ublk` late-attach, `ferraid disk add <pool> --parity ...`
running online single-pass parallel parity sync, `ferraid up <pool>`,
`ferraid serve <pool_guid>` for the systemd `ferraid@.service` worker taking a
canonical non-zero 128-bit pool GUID — 32 hex chars or 36-char UUID —
`ferraid down --force`, `ferraid top` replacing removed `status -w`,
`ferraid inspect-config <target>`, and separated confirmation flags `--yes`,
`--keep-existing-data`, `--allow-parity-invalidation`, `--force`, and
`--confirm-pool`). Trust model: data disks are always ground truth (no content
hashes); scrub rewrites parity from data on inconsistency.

## Engineering knowledge base (`docs/`)

See [`docs/README.md`](docs/README.md) for the full as-built technical reference.
Load only the doc matching your task:

| Change area | Read |
|---|---|
| Crate layering, threading, `ublk` ⇄ coordinator, read/write/recovery/shutdown flows | [`docs/architecture.md`](docs/architecture.md) |
| Load-bearing correctness, durability, config commit, lock-order invariants, and 7-canary matrix | [`docs/invariants.md`](docs/invariants.md) |
| `SealedFrame`/`AbSlot` (v2 `FERRAID\0`), `Config`/`ArrayMeta`, 1-phase `ConfigMirror`, `IntentLog`, `TaskCheckpoints`, GPT, host/runtime files | [`docs/formats-and-metadata.md`](docs/formats-and-metadata.md) |
| `BlockDev`/`UringDev`, `ublk`, `ExclusiveBacking`, assembly, `TargetAssessment`/`fingerprint_plan`/`OfflineOp`, NDJSON IPC, CLI/TUI, systemd/udev | [`docs/contracts.md`](docs/contracts.md) |
| Existing helpers, pools, sync primitives, test rigs, and VM harnesses (reuse first) | [`docs/reusable-components.md`](docs/reusable-components.md) |
| Test tiers, `SimDev`/`SimExecutor`, 14 `fuzz_*` & 15 `prop_*` targets, `bolero.sh`, VM conformance, coverage, benchmarks | [`docs/testing.md`](docs/testing.md) |
| Severity rubric (`S0`–`S3`), plain-English reporting guardrails, and right-sizing / anti-bloat rules | [`docs/triage.md`](docs/triage.md) |
| `GF(2^8)` field math, MDS proof, upstream `lib/raid6` / Unraid / OpenZFS mappings | [`crates/ferraid-parity/README.md`](crates/ferraid-parity/README.md) |

## Dev environment (Nix)

The entire workspace targets **Linux** (all 9 crates build and test together via plain `cargo build` / `cargo test` — no `default-members` split). Use `nix-shell` (`shell.nix`) for all development (e.g. `nix-shell --run "just test"`). It pins:
- Single stable Rust `1.100.1` (`clippy`, `rustfmt`, `rust-analyzer`, `rust-src`, `llvm-tools-preview`) as default `rustc`/`cargo` (no `rustup` or nightly toolchain required)
- `cargo-bolero` (`0.13.4`) paired with `./scripts/bolero.sh` for coverage-guided libFuzzer fuzzing on stable Rust (pure stable default; opt-in ASan via `--asan` / `RUSTC_BOOTSTRAP=1` + `-Zsanitizer=address`)
- `cargo-llvm-cov` with version-matched `LLVM_COV` / `LLVM_PROFDATA`
- `just`, `pkg-config`, `clang`, `python3`, `liburing`, and `LIBCLANG_PATH` / `BINDGEN_EXTRA_CLANG_ARGS`

## Build & test by tier

| Tier | Command | Where |
|------|---------|-------|
| Inner loop (fast workspace tests) | `cargo test` | `nix-shell` on Linux host (~44s warm; skips `#[ignore]` soaks & VM tests) |
| Tier 1: Default gate | `just test` (alias: `just ci`) | `nix-shell` (~2.5–3 min warm / ~3.4 min cold `test-opt`; `fmt` + `clippy --all-targets` + `doc` + `cargo test --workspace` + `test-opt` `sim-smoke` ~29–41s, `sim_soak` ~78s, `sim_pool_lifecycle`) |
| Parity C oracle (SIMD + scalar) | `just parity-test` | `nix-shell` (Intel ISA-L `BSD-3-Clause`) |
| Tier 2a: Deep Fuzz (Bolero / libFuzzer) | `just fuzz` / `just fuzz-list` / `just fuzz-target` / `just fuzz-asan` / `just fuzz-explore` / `just fuzz-explore-asan` / `just fuzz-cov` / `just fuzz-reduce` / `just fuzz-novel` / `just fuzz-minimize` / `just fuzz-minimize-asan` | `nix-shell` (via `./scripts/bolero.sh`; all 14 byte targets + crate `prop_*` targets) |
| Tier 2b: Deep Sim (Seeded `ChaCha8Rng`) | `just sim` / `just sim-smoke` / `just sim-explore` / `just sim-deep` / `just sim-repro <seed>` / `just sim-canaries` / `just sim-emit-seeds` | `nix-shell` (via `ferraid-sim` CLI + 7 falsifiability canaries) |
| Tier 3: Root VM conformance | `just conformance` / `just conformance-faults` / `just conformance-soak` / `just conformance-all` / `just conformance-qemu` / `just conformance-powercut` / `just conformance-hotplug` | Ephemeral NixOS KVM VM (`nix/vm.nix`), as root (including QEMU `SIGKILL` multi-boot power-cord yank + QMP `virtio-scsi` hotplug) |
| Coverage (`opt-level = 0`) | `just coverage` / `just coverage-full` | Host / combined Host + VM (skips `sim_soak` & `dm_soak` by default; pass `--include-soak` for `dm_soak`) |

Regular fuzz and simulation testing is expected for changes to parity, metadata codecs, recovery, assembly, or config replication. Do most development with `cargo test` and `just test` on the Linux host — they exercise the full workspace and deterministic simulation without booting a VM.

Keep this file and the affected `docs/*.md` files current when you change a
module interface, format, invariant, contract, reusable primitive, or add a
crate.

## Hard coding rules

- **No `dyn Trait` on the I/O hot path.** Core (`ferraid-core` datapath, `ublk`
  queues, `io_uring` reactor) is generic over `BlockDev` (`T: BlockDev`) and
  monomorphized; trait objects (`dyn Trait` / `Box<dyn ...>` / `Arc<dyn ...>`)
  are fine on cold control-plane, CLI, discovery, and test paths.
- **Minimize hot-path allocations.** Reuse pooled, 4096-aligned `AlignedBuf`s
  via write-only `UnfilledBuf`, `MaybeFilled<M>` (no `as_filled_mut`), `BufPool`
  + transactional `encode_sealed_page`, and `ScratchPool` / `PooledBuf`; their
  backing allocation must not move (`io_uring` requirement).
- **Never rewrite the proven async ublk internals** in
  `crates/ferraid-datapath/src/ublk/ramdisk.rs` (the ublk lifecycle ordering is
  thread-local-`io_uring`-sensitive). Add features by **wrapping** its public
  API, following the same `libublk` `loop.rs` same-ring pattern.
- **Core crate (`ferraid-core`) purity:** no `spawn`, no wall clock / ambient
  time, no OS entropy, no dependence on `HashMap` iteration order, no `Drop`
  durability side effects. Express concurrency with drain-all `sync::join`
  (`join2`, `join_array`, `join_opt_array`); make long-running work a resumable
  `async fn step()`. This is what makes deterministic host simulation possible.
- **Randomness:** `ChaCha8Rng` only inside `ferraid-sim` (`SmallRng` is banned)
  so runs are reproducible across platforms.
- **Centralized backing-device opens:** in `ferraid-datapath` and
  `ferraid-control`, all live/offline backing opens must go through
  `ferraid-datapath::disk::device`: `ExclusiveBacking<M: AccessKind>`
  (`open_exclusive_backing<M: AccessKind>`, sorted multi-target
  `open_exclusive_sorted<M: AccessKind>` / `open_exclusive_sorted_any`, and
  runtime-mode `open_exclusive_backing_any` returning `AnyExclusiveBacking`:
  `O_CLOEXEC | O_DIRECT | O_EXCL` plus udev-tolerant `flock(LOCK_EX | LOCK_NB)`
  on Linux block devices), `ClaimSession<L>` (`ferraid-datapath::disk::assemble`:
  type-enforced `store -> host_staging -> pool_lock` drop order for claiming
  GPT config slices and staging host `config.img`/`intent_*.img`), or
  `InspectBacking` (`open_inspect_backing`: strictly lockless
  `O_RDONLY | O_CLOEXEC | O_DIRECT` on block devices). Direct
  `FileDev::open` / `FileDev::open_locked` calls in non-test
  `ferraid-datapath` / `ferraid-control` code are blocked by the
  `no_unwrapped_file_dev_opens_in_production` unit test; direct
  `as_mut_slice_for_io` calls in production code are guarded by
  `no_unwrapped_unfilled_buf_io_slice_in_production` (see
  `docs/invariants.md` §5 for allowlists).
- **Typed error classification (no string matching):** error classification
  walks `anyhow::Error::chain` via `downcast_ref` only; enforced across
  `ferraid-proto`, `ferraid-datapath`, `ferraid-control`, and `ferraid-cli` by
  the `no_error_string_matching_in_production` unit test.
- **Whole-disk GPT slicing & partition-leaf discovery:** prefer whole-disk
  userspace GPT slicing (no child-partition expansion or 3-tree udev merging).
  Kernel partition-leaf members (`is_partition() == true`) are strictly
  restricted to `--host-only-config` (`ConfigPlacement::Host` +
  `IntentPlacement::Host`) payload-only pools (`ensure_partition_leaf_allowed`).
  Unified `ScanConfig` always scans whole block devices from `/sys/block`
  **UNION** `extra_dirs` (global repeatable `--scan-dir` + `:`-separated
  `FERRAID_SCAN_DIRS`; test-only `include_sys_block` gated under
  `#[cfg(any(test, feature = "test-utils"))]`), suppressing shadowed held
  backing disks (`suppress_shadowed_held_disks` via `ProbedDisk.has_holders`)
  while preserving unshadowed held pool disks. Direct
  `/dev/disk/by-partuuid/<uuid>` lookups are used only for `--host-only-config`
  partition-leaf payload binding (when `includes_sys_block()` is true); on-disk
  `intent_part_uuid` always resolves strictly on the parity member's own
  physical disk (zero cross-disk external GPT intent).
- **Test taxonomy & naming rules:**
  - `fuzz_<target>`: Bolero raw `&[u8]` byte targets (`crates/ferraid-fuzz`
    only, for untrusted/on-disk parsing and protocol boundaries).
  - `prop_<invariant>`: Bolero structured property tests (default choice for
    new algorithms, codecs, planners, and invariants; always use explicit
    `bolero::check!(name = "prop_...")`).
  - `sim_<scope>`: seeded `ChaCha8Rng` simulation tests (faults, power cuts,
    concurrent interleavings, lifecycle).
  - `canary_<bug>`: simulation falsifiability mutations
    (`crates/ferraid-sim/tests/sim_canaries.rs`).
  - `dm_<scenario>`: root NixOS VM device-mapper fault/lifecycle/soak
    conformance tests (`crates/ferraid-test/tests/dm_faults/`, `dm_soak.rs`).
  - `qemu_<scenario>`: host-orchestrated QEMU hardware conformance tests
    (`crates/ferraid-test/tests/qemu_hardware.rs`, driven by
    `nix/run-hardware-tests.py`).
  - **No ephemeral ticket/audit/doc prefixes:** strictly ban `p0_*`, `p1_10_*`,
    `f1_*`, `doc1_*`, etc. on `#[test]` functions; names must describe the
    tested behavior or invariant only.
- **Mandatory fuzz & simulation failure workflow:**
  - When encountering any Bolero failure (`fuzz_*` or `prop_*`), generate the
    minimal reproducer with
    `just fuzz-minimize <target> <crash_file> <descriptive_name> [--pkg <pkg>]`
    (or `just fuzz-minimize-asan` for ASan-only crashes; both delegate to
    `./scripts/bolero.sh`), verify `cargo test` fails before the fix and passes
    after it, and commit the minimized file under `__fuzz__/<target>/crashes/`
    alongside the fix. Never ignore a failure, never call `cargo bolero reduce`
    directly (it mutates git-tracked `__fuzz__/<target>/corpus/` in place; use
    `just fuzz-reduce` / `just fuzz-novel` instead), and never leave
    un-minimized artifacts in `target/fuzz-crashes/`.
  - When encountering any `sim_*` failure, reproduce bit-identically with
    `just sim-repro 0xHEX --suite <suite> --profile <profile>` (or
    `FERRAID_TEST_SEED=0xHEX`) and append one `(seed, note)` entry to
    `REGRESSION_SEEDS` in `crates/ferraid-sim/tests/sim/array/fuzz_smoke.rs` alongside
    the fix.
- **Semantic commit messages (Conventional Commits):** every commit uses
  `<type>[optional (scope)][!]: <imperative lowercase summary>` (`feat`, `fix`,
  `refactor`, `perf`, `test`, `docs`, `build`, `chore`, `ci`), `<= 72` chars on
  the subject line, with no trailing period. Describe the concrete user- or
  system-visible change for a future reader of `git log` — strictly ban
  meaningless internal process prefixes or labels (`Phase 0:`, `Wave 2:`,
  `Step 3:`, `P0:`, ticket/plan IDs). Non-trivial commits include a blank line
  followed by a concise body explaining *what* changed and *why* (bulleted
  highlights for multi-area changes, noting any breaking format/CLI shifts).

## Crate ownership map

- `ferraid-parity` — `GF(2^8)` P/Q/R positional parity codec
  (`ParityCode::{solve, verify, update}`, `Parities<T>`, replacing `xor_into`
  and legacy delta/subset helpers), SIMD kernels, and erasure reconstruction
  (`c_reference_compat` validated).
- `ferraid-core` — pure core library: `BlockDev`/`AlignedBuf`/`UnfilledBuf`/
  `ZeroedBuf`/`MaybeFilled<M>`/`BufPool`/`encode_sealed_page`/
  `parity_solve_into`/`parity_update_in_place`, `disk/shard.rs`
  (`ShardSlot`/`ShardMeta`/`ShardKind`/`SlotId`), layout,
  `src/sync/{waiters,async_mutex,range_lock,join}.rs` (`LockUnit` / `RangeLockTable`), v2 (`FERRAID\0`)
  `SealedFrame`/`AbSlot` formats (`512 KiB` CBOR `Config` & `TaskCheckpoints`
  incl. `LastSweepSummary`, `4 KiB` CBOR `IntentHeader` + raw `zerocopy`
  `IntentBitmap`, `MAX_MEMBERS = 258`), `ConfigMirror`,
  `ConfigPlacement::{OnDisk, Host}`, `IntentPlacement::{OnDisk, Host}`,
  `MemberState::{Ok, Failed, Clearing, Syncing}`, typed GUID newtypes
  (`PoolGuid`, `PartUuid`, `PayloadPartUuid`, `MetaPartUuid`, `IntentPartUuid`)
  and `ShortHex`/`ShortGuidEllipsis`,
  `DataSlotState::{Healthy, Failed, Absent, Rebuilding, Clearing, ClearingFailed}` /
  `ParitySlotState::{Healthy, Syncing, Failed, Absent}`, `DataMemberInit`/`ParityMemberInit`,
  `DiskHealth` / `JobTerminalState` / `LastSweepSummary` (`array::status`),
  pure `reconcile_boot_checkpoints` (`checkpoints.rs`),
  `OpKind::{Rebuild, SyncParity, Clear}` (`Rebuild` data-only, `SyncParity` all parity),
  `TaskKind::ReplaceParity` (serde alias `"rebuild_parity"`),
  `io_align`/`parity_cover`, `RegionIdx`/`RegionRange`, recovery, split
  `array/{flush_proof,read_heal,write,settle,reconstruct,data_rebuild,parity_sync,clear,recover,scrub,verify,sweep,dirty_tracker,status}`
  (`DirtyRegionsProof`, `VdevIdx`/`DataMembers<D>`, `DataRebuildReport`, `ParitySyncReport`, parallel `OpKind::Clear`,
  single-pass parallel `SyncParity`, scrub/verify, `ArrayCore` orchestrator),
  cold-path `FileDev`, and shared deterministic `test_seed` helpers (`test-utils`).
- `ferraid-proto` — wire protocol (`RpcRequest`/`RpcResponse`, `WireRequest`/
  `WireResponse`, `RpcErrorCode`), status snapshots (re-exporting
  `DiskHealth`, `JobTerminalState` & `LastSweepSummary` from `ferraid-core::array::status`,
  `OpKind::{Resync, Rebuild, SyncParity, Clear}`, `OpKind::ALL`, `label()`/`name()`,
  `ArrayState::{Resyncing, derive}` (taking `(MemberState, DiskHealth)`),
  `ArrayDisplayState` / `MemberDisplayState` (`ArrayStatus::{display_state, has_failed_member, data_parity_counts, member_display_state}`, `MemberStatus::{role_label, is_clearing, has_config_failed_mismatch, display_state}`),
  `LiveJobSnapshot::{Rebuild(DataRebuildReport), SyncParity(ParitySyncReport)}`,
  `JobOutcome::SyncParity` (optional `guid`/`dev_path`),
  `PlanImpact::OnlineParitySync`, required `VdevStatus.dref`), and `DiskRef`-keyed telemetry
  (`write_amp_x100`).
- `ferraid-datapath` — Linux datapath & storage discovery: ublk passthrough and
  array targets (`ublk/array_target/{mod,queue_pump,recovery,attach}.rs`) with
  cold-path `ublk` late-attach (keeps `ublk/ramdisk.rs` async lifecycle
  untouched; `handle_io` bounds-hardened), `io_uring` `UringReactor` /
  `UringDev` / `MeteredUringDev` (SQ=1024 / CQ=8192 coordinator ring, CQE-draining
  `push_sqe` with `EBUSY` retry, transient `EAGAIN`/`EINTR`/`ENOMEM`/`EBUSY`
  classification, OS block/SCSI timeouts — no userspace `LinkTimeout`),
  `disk/{probe,select,assemble/,member_format/,gpt/,fs_atomic,intent_resolve,mountinfo,planner,pool_lock,checkpoints,identity_bind,preflight,device,host_config,config_inspect}`
  (with `PoolLockGuard` in `disk::pool_lock`, non-truncating `fallocate`
  preallocation in `disk::fs_atomic`, and crash-safe GPT writes in
  `disk::gpt::codec` syncing Backup GPT before Primary GPT), and
  `coordinator/{boot/,guest_io,jobs/,recovery,sweep,faults,mailbox,peek,replace/,clear,sync_parity,admin_ops,config}`
  (with `FailedDataPersistedProof` / `FailedParityFencedProof` barrier proofs in `coordinator/faults.rs`).
- `ferraid-control` — daemon service orchestration: `admin/{member_plan,pool_create,pool_admin/}`,
  `control/{pool_service/,ipc/,errors,systemd}`, `serve <PoolGuid>` worker
  orchestration, `CliExitError`/`ExitClass`, Unix IPC server/roles, systemd
  notify, and `test-utils` feature.
- `ferraid-cli` — the `ferraid` binary: CLI (`clap`), `output.rs`,
  `cli_control/`, `cli_offline.rs`, `cli_daemon.rs`, `render/`,
  `inspect-config`, and `tui/` (`ratatui` `ferraid top`).
- `ferraid-sim` — deterministic simulator library (`SimDev`, `SimExecutor`,
  `FuzzProfile`, `sim_test_seed` / `FERRAID_TEST_SEED`, `fuzz/`, `summary.rs`
  `define_fuzz_summary!`, `sim_fuzz.rs`, `parser_fuzz.rs`, `parity_fuzz.rs`,
  `emit_host_seeds`, oracle), the `ferraid-sim` CLI binary
  (`src/bin/ferraid-sim.rs`, supporting `--jobs` and suffix-aware
  `--duration`), and 3 test binaries (`sim`, `sim_soak`, `sim_canaries`).
- `ferraid-fuzz` — pure Bolero byte-fuzz crate (`publish = false`, 1-line
  doc-only `src/lib.rs`, empty `[dependencies]`, zero `[[bin]]`): all 14
  `fuzz_*` coverage-guided byte targets (including `fuzz_task_checkpoints` and
  datapath harnesses in `tests/datapath/`, registered in
  `tests/bolero_targets.rs`) and curated seeds/dicts/crashes under
  `tests/__fuzz__/<target>/{corpus/,crashes/,dict}` (replayed automatically on
  every `cargo test`).
- `ferraid-test` — root VM conformance harness (`ArrayRig`, `DaemonChild`/
  `DaemonOpts`, `DmDevice`, `LoopDev`, `log_writes.rs`) and 4 VM conformance
  binaries (`conformance`, `dm_faults` including the 5 `dm_hardware.rs` tests:
  `dm_log_writes_reordered_and_torn_xfs_ext4_crash_consistency`,
  `dm_log_writes_4kn_crash_consistency`,
  `dm_gpt_adopt_crash_consistency_via_log_writes`,
  `dm_hung_drive_liveness_and_timeout_degrade`, and
  `dm_multidisk_high_qd_uring_backpressure`; `dm_soak`; `qemu_hardware`).
