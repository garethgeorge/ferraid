# Ferraid — Agent & Contributor Guide

Ferraid is a userspace parity RAID on Linux ublk: each data disk (typically GPT
Partition 1) is passed through 1:1 as its own ublk device (plain XFS/ext4, zero
ferraid metadata inside the mounted area), with redundancy in daemon-internal
positional `GF(2^8)` P/Q/R parity disks implemented by `ferraid-parity`.
Array membership and configuration (`ArrayMeta` / `ConfigPage`, sealed A/B
slots) are replicated across GPT Partition 2 (`FERRAID_META_TYPE_GUID`) and/or
equal host config directories (`<dir>/<pool_guid_hex>/config.img`, default
`/var/lib/ferraid/pools`, repeatable via `--host-config-dir <DIR>` with no
primary/secondary hierarchy), controlled by `ConfigPlacement`
(`--config-placement all|parity|host`, default `all`). Parity write-intent logs
live either in dedicated `FERRAID_INTENT_TYPE_GUID` GPT partitions or off-array
in `<intent_dir>/<pool_id>/intent_<member_id>.img` (`intent_*.img`), alongside
`<intent_dir>/<pool_id>/rebuild.state` for resumable rebuilds. Each member has
a deterministic label (`MemberMeta::label()`, e.g. `data-0`, `parity-0`). The
CLI (`ferraid`) is pool-oriented (`ferraid pool create <pool> --data ...
--parity ...`, `ferraid up <pool>`, `ferraid serve <pool_guid>` for the systemd
`ferraid@.service` worker taking a canonical non-zero 128-bit pool GUID — 32
hex chars or 36-char UUID — `ferraid down --force`, `ferraid top` replacing
removed `status -w`, `ferraid inspect-config <target>`, and separated
confirmation flags `--yes`, `--keep-existing-data`, and `--confirm-pool`).
Trust model: data disks are always ground truth (no content hashes); scrub
rewrites parity from data on inconsistency.

## Dev environment (Nix)

Use `nix-shell` (`shell.nix`) for all development (e.g. `nix-shell --run "just ci"`). It pins:
- Stable Rust `1.100.1` (`clippy`, `rustfmt`, `rust-analyzer`, `rust-src`, `llvm-tools-preview`) as default `rustc`/`cargo`
- Nightly `2026-12-18` wrapped behind `cargo-fuzz` (plus `cargo-nightly` / `rustc-nightly`) so `cargo fuzz run <target>` works with no `rustup`
- `cargo-llvm-cov` with version-matched `LLVM_COV` / `LLVM_PROFDATA`
- `just`, `pkg-config`, `clang`, `python3`, `liburing`, and `LIBCLANG_PATH` / `BINDGEN_EXTRA_CLANG_ARGS`

## Build & test by tier

| Tier | Command | Where |
|------|---------|-------|
| Host (parity + core + proto + sim) | `cargo test` or `just host-test` | `nix-shell` (any host, no VM) |
| Parity C oracle (SIMD + scalar) | `just parity-test` | `nix-shell` (Intel ISA-L `BSD-3-Clause`) |
| Full workspace build/test | `just build` / `just test` / `just ci` | `nix-shell` on Linux host |
| Fuzzing (deterministic + libFuzzer) | `just fuzz-smoke` / `just fuzz-all` / `just fuzz-deep` / `just libfuzz <target>` / `just libfuzz-smoke` / `just fuzz-canaries` | `nix-shell` |
| Coverage (host / full workspace) | `just coverage` / `just coverage-full` | `nix-shell` |
| Root conformance | `just conformance` / `just conformance-faults` | Ephemeral NixOS nested VM (`nix/vm.nix`), as root |

Regular fuzz testing is expected for changes to parity, metadata codecs, recovery, or config 2PC. Do most development on the host tier — it is seconds-fast and exercises the core fully in simulation. `cargo test` covers `ferraid-parity`, `ferraid-core`, `ferraid-proto`, and `ferraid-sim` via the workspace `default-members`; full workspace recipes use `--workspace`.

Keep this file current when you change a module interface, a format, or add a
crate.

## Hard coding rules

- **No `dyn Trait` on the I/O hot path.** Core (`ferraid-core` datapath, `ublk`
  queues, `io_uring` reactor) is generic over `BlockDev` (`T: BlockDev`) and
  monomorphized; trait objects (`dyn Trait` / `Box<dyn ...>` / `Arc<dyn ...>`)
  are fine on cold control-plane, CLI, discovery, and test paths.
- **Minimize hot-path allocations.** Reuse pooled, 4096-aligned `AlignedBuf`s
  (`BufPool`, `ScratchPool`); their backing allocation must not move (`io_uring`
  requirement).
- **Never rewrite the proven async ublk internals** in
  `crates/ferraid-datapath/src/ublk/ramdisk.rs` (the ublk lifecycle ordering is
  thread-local-`io_uring`-sensitive). Add features by **wrapping** its public
  API, following the same `libublk` `loop.rs` same-ring pattern.
- **Core crate (`ferraid-core`) purity:** no `spawn`, no wall clock / ambient
  time, no OS entropy, no dependence on `HashMap` iteration order, no `Drop`
  durability side effects. Express concurrency with `join!` /
  `FuturesUnordered`; make long-running work a resumable `async fn step()`. This
  is what makes deterministic host simulation possible.
- **Randomness:** `ChaCha8Rng` only inside `ferraid-sim` (`SmallRng` is banned)
  so runs are reproducible across platforms.
- **Centralized backing-device opens:** in `ferraid-datapath` and
  `ferraid-control`, all live/offline backing opens must go through
  `ferraid-datapath::disk::device`: `ExclusiveBacking<M: AccessKind>`
  (`open_exclusive_backing<M: AccessKind>` and runtime-mode
  `open_exclusive_backing_any` returning `AnyExclusiveBacking`:
  `O_CLOEXEC | O_DIRECT | O_EXCL` plus udev-tolerant `flock(LOCK_EX | LOCK_NB)`
  on Linux block devices) or `InspectBacking` (`open_inspect_backing`: strictly
  lockless `O_RDONLY | O_CLOEXEC | O_DIRECT` on block devices). Direct
  `FileDev::open` / `FileDev::open_locked` calls in non-test
  `ferraid-datapath` / `ferraid-control` code are blocked by the
  `no_unwrapped_file_dev_opens_in_production` unit test.
- **Typed error classification (no string matching):** error classification
  walks `anyhow::Error::chain` via `downcast_ref` only; enforced across
  `ferraid-proto`, `ferraid-datapath`, `ferraid-control`, and `ferraid-cli` by
  the `no_error_string_matching_in_production` unit test.
- **Whole-disk GPT slicing & partition-leaf discovery:** prefer whole-disk
  userspace GPT slicing with explicit kernel partition-leaf support (no
  child-partition expansion or 3-tree udev merging). Auto-scan enumerates whole
  block devices from `/sys/block`, and direct `/dev/disk/by-partuuid/<uuid>`
  lookups are used only for partition-leaf / external intent binding.

## Crate ownership map

- `ferraid-parity` — `GF(2^8)` P/Q/R positional parity codec (`ParityCode`),
  SIMD kernels, and erasure reconstruction (`c_reference_compat` validated).
- `ferraid-core` — pure core library: `BlockDev`/`AlignedBuf`, layout,
  `src/sync/{waiters,async_mutex,range_lock}.rs`, sealed formats (`ConfigPage`,
  `IntentLog`, `RebuildState`), `ConfigMirror`, typed GUID newtypes (`PoolGuid`,
  `PartUuid`, `PayloadPartUuid`, `MetaPartUuid`, `IntentPartUuid`) and
  `ShortHex`/`ShortGuidEllipsis`, `ParitySlotState`, `DataMemberInit`/
  `ParityMemberInit`, `ManagedDisk::new_absent`, `io_align`/`parity_cover`,
  recovery, rebuild, scrub/verify, `ArrayCore` orchestrator, and cold-path
  `FileDev`.
- `ferraid-proto` — wire protocol (`RpcRequest`/`RpcResponse`, `WireRequest`/
  `WireResponse`, `RpcErrorCode`), status snapshots (`JobTerminalState`,
  required `VdevStatus.dref`), and `DiskRef`-keyed telemetry (`write_amp_x100`).
- `ferraid-datapath` — Linux datapath & storage discovery: ublk passthrough and
  array targets (keeps `ublk/ramdisk.rs` async lifecycle untouched; `handle_io` bounds-hardened), `io_uring` `UringDev` /
  `MeteredUringDev`, `disk/{probe,select,assemble/,member_format/,gpt/,fs_atomic,intent_resolve,mountinfo,planner,pool_lock,rebuild_state,identity_bind,preflight,device,host_config,config_inspect}`
  (with `PoolLockGuard` in `disk::pool_lock`), and
  `coordinator/{boot,guest_io,jobs,mailbox,peek,replace,admin_ops,config}`.
- `ferraid-control` — daemon service orchestration: `admin/{pool_create,pool_admin/}`,
  `control/{pool_service/,ipc/,errors,systemd}`, `serve <PoolGuid>` worker
  orchestration, `CliExitError`/`ExitClass`, Unix IPC server/roles, systemd
  notify, and `test-utils` feature.
- `ferraid-cli` — the `ferraid` binary: CLI (`clap`), `output.rs`, `sampler.rs`,
  `cli_control/`, `cli_offline.rs`, `cli_daemon.rs`, `render/`,
  `inspect-config`, and `tui/` (`ratatui` `ferraid top`).
- `ferraid-sim` — host-only deterministic simulator + fuzz harness (`SimDev`,
  `SimExecutor`, `FuzzProfile`, `sim_test_seed` / `FERRAID_TEST_SEED` for
  randomized reproducible tests, `fuzz/`, `summary.rs` `define_fuzz_summary!`,
  `sim_fuzz.rs`, `ferraid-fuzz` CLI, `emit_host_seeds`, oracle, canary tests),
  paired with the workspace-excluded 14-target `fuzz/` libFuzzer crate.
- `ferraid-test` — VM conformance harness (`ArrayRig`, `DaemonChild`/
  `DaemonOpts`, `DmDevice`, `LoopDev`) and real-filesystem / `dm-*` / `ublk`
  suites split across `conformance` and `conformance-faults` (`dm-dust`
  fail-closed).
