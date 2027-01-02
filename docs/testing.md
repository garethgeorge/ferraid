# Testing Plan & Verification Guide

> **Scope:** Verification tiers, Cargo profiles, test-type taxonomy, deterministic simulation, Bolero fuzzing & property tests, root KVM VM conformance, combined LLVM coverage, and benchmarks.  
> **Owned Crates / Entry Points:** `justfile`, `Cargo.toml`, `scripts/bolero.sh`, `nix/`, `crates/ferraid-sim`, `crates/ferraid-fuzz`, `crates/ferraid-test`, `crates/ferraid-core/benches/`.  
> **Related Docs:** [invariants.md](invariants.md) · [reusable-components.md](reusable-components.md) · [architecture.md](architecture.md)

## 1. Test Tiers & Cargo Profiles

Run all commands inside `nix-shell` (`shell.nix` pins stable Rust `1.100.1`, `cargo-bolero 0.13.4`, `cargo-llvm-cov`, `llvm-tools-preview`, `just`, `clang`, `liburing`, and `python3`), except `just coverage-full` which invokes `./nix/run-coverage.sh` from the host shell.

| Tier | Command | Profile | What It Proves | What It Does *Not* Prove |
|---|---|---|---|---|
| Inner loop | `cargo test` | `dev` | Unit, contract, matrix, guard tests, Intel ISA-L C oracle, all 14 Bolero seed+PRNG replays, all 15 `prop_*` tests, `sim_regression_seeds`, host tests in `ferraid-test`, installer/bundler integration tests (`crates/ferraid-cli/tests/installer.rs`, `just test-installer`) | `#[ignore]` soaks, deep fuzzing, real kernel `ublk`/`dm`/XFS |
| Tier 1 (`ci`) | `just test` | `dev` + `test-opt` | `fmt --check`, `clippy --all-targets -D warnings`, `just doc` (`RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps`), `cargo test --workspace`, `sim-smoke`, `sim_soak`, `sim_pool_lifecycle` | Multi-minute libFuzzer exploration, real kernel `ublk`/`dm`/XFS |
| Parity C oracle | `just parity-test` | `dev` | SIMD/scalar `ferraid-parity` matches vendored Intel ISA-L bit-for-bit (mandatory unless `FERRAID_SKIP_C_ORACLE=1`) | Upper RAID/IO layers |
| Tier 2a (Fuzz) | `just fuzz` (and `fuzz-*`) | `fuzz` (`opt-level = 3`) | Coverage-guided libFuzzer across all 14 byte targets (pure stable + opt-in ASan via `RUSTC_BOOTSTRAP=1`) | Multi-process/kernel interactions |
| Tier 2b (Sim) | `just sim` (and `sim-*`) | `release` + `test-opt` | Standard `ferraid-sim` sweep + parity 2000 + `sim_assemble_for_daemon_and_resume_candidates` (`150` iters) + all 7 `sim_canaries` | Real Linux `io_uring`/`ublk`/`dm`/XFS timing |
| Tier 3 (VM) | `just conformance`, `conformance-faults`, `conformance-soak`, `conformance-all` | `dev` | Ephemeral KVM NixOS VM as root: `ublk_drv`, `io_uring`, `O_DIRECT \| O_EXCL` + `flock`, `UBLK_F_USER_RECOVERY`, `dm-flakey`/`dm-dust`/`dm-delay`, real XFS/ext4, `kill -9`, `systemd` watchdog, `mon.sock` permissions | Cross-machine hardware controllers, long-term SSD burn-in |
| Coverage | `just coverage` / `just coverage-full` | `dev` (`opt-level = 0`) | Line/region coverage across the 6 production crates (`--host-only` or combined Host + VM) | `sim_soak` (skipped to avoid `__profc_*` contention) and `dm_soak` (opt-in `--include-soak`) |
| Benches | `cargo bench -p ferraid-core --bench alloc_counts` / `hot_paths` | `release` / bench | Steady-state allocation counts (diagnostic table, not an assertion) and Criterion throughput | Not run in `just test` |

Cargo custom profiles (`Cargo.toml`): `fuzz` (`dev`, `opt-level = 3`, `incremental = false`, `codegen-units = 1`), `test-opt` (`dev`, `opt-level = 2`, `debug = "line-tables-only"`), and `fuzz-cov` (`dev`, `codegen-units = 1`).

---

## 2. Test-Type Decision Matrix & Naming Rules

| Change Type | Preferred Test Kind | Naming Pattern & Where |
|---|---|---|
| Pure algorithm, codec, planner, histogram, selector | Bolero structured property test | `prop_<invariant>` using explicit `bolero::check!(name = "prop_...")` in the owning crate |
| Untrusted / on-disk parser, wire JSON, GPT, mountinfo, assembly | Bolero raw `&[u8]` byte target | `fuzz_<target>` strictly in `crates/ferraid-fuzz/tests/` |
| Faults, power cuts, concurrent interleavings, config commit, lifecycle | Seeded `ChaCha8Rng` simulation test | `sim_<scope>` in `crates/ferraid-sim/tests/sim/` or `crates/ferraid-control/tests/` |
| Proving a core write-hole or config monotonicity invariant is catchable | Mutation canary | `canary_<bug>` in `crates/ferraid-sim/tests/sim_canaries.rs` + `canary-*` feature |
| Real kernel `ublk`, `dm-*`, `O_DIRECT`, XFS/ext4, `systemd`, sockets | Root NixOS VM conformance | `dm_<scenario>` (`crates/ferraid-test/tests/dm_faults/`, `dm_soak.rs`) or `tests/conformance/` |

Ephemeral ticket/audit/doc prefixes (`p0_*`, `p1_10_*`, `f1_*`, `doc1_*`, etc.) are strictly forbidden on `#[test]` functions by `no_ephemeral_ticket_prefixes_in_test_names` (`crates/ferraid-control/src/control/errors.rs`).

---

## 3. Deterministic Simulation (`ferraid-sim` & `sim_pool_lifecycle`)

- **`SimDev` physics (`crates/ferraid-sim/src/dev.rs`):**
  - Sparse `durable` vs acked-but-unflushed `volatile` `BTreeMap`s with configurable `atomic_unit` (`DEFAULT_ATOMIC_UNIT = 512`; fuzzing uses `{512, 4096}`).
  - `flush()` captures `watermark = next_ack_seq` at issue and persists only sectors with `ack_seq < watermark && !drop_on_flush`.
  - Crash semantics: `power_cut()` (independent 50/50 per-sector coin flips simulating torn writes), `power_cut_deterministic(keep)`, `power_cut_reordered(rng)` (drops oldest prefix, keeps newer suffix), `spontaneous_destage()`, `kill()`, `replace()`, `corrupt_durable()` (tracked in `ledger`).
  - `FaultAction`: `ErrIo { transient }`, `SilentCorruptRead`, `DropWrite`, `DelaySteps(u32)`, `PhantomWrite`, `MisdirectedWrite { target_off }`. `FaultFires` powers liveness assertions; `MarkovFaultModel` generates transient/fatal storms; `SimDevSnapshot` supports OS/VM rollback chaos.
- **`SimExecutor` (`crates/ferraid-sim/src/exec.rs`):**
  - Single-threaded `BTreeMap`-ordered task scheduler driven by `ChaCha8Rng`.
  - Inline re-entrant waking enabled by default (`INLINE_WAKE_PROBABILITY = 0.5`, `MAX_INLINE_REENTRANT_DEPTH = 4`) to expose `RefCell` borrows held across `wake()` immediately.
  - `clear_tasks()` drops every in-flight task future immediately to simulate crashes.
- **Deterministic seeding:** `ferraid_core::test_seed` (`crates/ferraid-core/src/test_seed.rs`) provides pure FNV-1a + SplitMix64 derivation and panic-only `SeedGuard` (`FERRAID_TEST_SEED=0xHEX`; malformed non-empty env vars panic strictly). `ferraid_sim::seed::substream` derives independent `ChaCha8Rng` streams per label.
- **`FuzzProfile` (`crates/ferraid-sim/src/fuzz/types.rs`):** Every tier enables the full adversarial surface and varies only depth: `Smoke` (`6` phases, `12` lanes/epoch), `Standard` (`12`, `20`), `Deep` (`18`, `28`). Geometries (`ShapeKind`): `Baseline`, `SingleData`, `WideMultiPage`, `TripleParity`, `ExtremeRagged`, `TinySubRegion`, plus mixed `512`/`4096` sector sizes.
- **Suites under `crates/ferraid-sim/tests/sim/`:** `array/`, `config/`, `intent/`, `recovery/` (incl. `degraded_rw_and_self_heal.rs`), `sweep/`, and `parser_contracts.rs`.
- **`sim_soak.rs` (`#[ignore]`, run in `just test`):** Smoke & standard liveness sweeps (asserts every phase/fault/oracle/shape counter > 0), clean canary seed range without canary features, and adversarial/chaos verify-cancel-resume sweeps.
- **`sim_pool_lifecycle.rs` (`#[ignore]`, `crates/ferraid-control/tests/sim_pool_lifecycle.rs`):** Deterministic `ChaCha8Rng` lifecycle fuzzer over real sparse files, `host_config_dir`, `pool.lock`/`meta.json`/`ublk.json`, `by-ferraid` symlinks, `ferraid-coord`, and `MockUblkKernel` across `Live`, `CrashedQuiesced`, and `Stopped`.
- **`coordinator_control_integration.rs` (`crates/ferraid-control/tests/`):** Fast non-ignored tests wiring real `ferraid-coord`, `PeekHandle`, `build_status_info`, and `IpcServer`/`IpcClient`.
- **`ferraid-sim` CLI (`crates/ferraid-sim/src/bin/ferraid-sim.rs`):** Supports `--suite <array|config-2pc|parsers|parity|sim-bytes|all>`, `--profile <smoke|standard|deep>`, `--seed 0xHEX`, `--iters N` (`0` = unlimited), `--duration <ms|s|m|h|secs>`, `--jobs N`, and `--emit-seeds <DIR>`.
- **`REGRESSION_SEEDS` (`crates/ferraid-sim/tests/sim/array/fuzz_smoke.rs`):** Every fixed `sim_*` failure appends `(seed, note)` here and replays automatically on every `cargo test`.
- **Canaries:** See the 7-canary falsifiability matrix in [invariants.md](invariants.md#6-7-canary-falsifiability-matrix).

---

## 4. Bolero Fuzzing & Property Tests

### All 14 `fuzz_*` Byte Targets (`crates/ferraid-fuzz/tests/bolero_targets.rs`)
`all_bolero_seeds_present_and_replay` verifies every target exists, host-emitted seeds match `emit_host_seeds` (allowing promoted `reg_*` seeds alongside), required `dict` files are non-empty, and replays every file under `tests/__fuzz__/<target>/{corpus,crashes}/` during `cargo test`.

| Target | Dict | Boundary / State Machine Tested |
|---|:-:|---|
| `fuzz_sealed_page` | Yes | `SealedFrame::inspect_header` / `decode_aligned`, torn frames, `XXH3-128` + zero-padding order |
| `fuzz_config_page` | Yes | `DecodedConfigPage::decode_slot`, `inspect_config_device`, v2 CBOR schema, A/B fallback |
| `fuzz_task_checkpoints` | No | `DecodedTaskCheckpoints::decode_slot`, `read_checkpoints_dev`, `LastSweepSummary`, `compute_resume_plan` |
| `fuzz_intent_log` | Yes | `IntentLog::open` on raw + structured v2 CBOR header & `zerocopy` bitmap pages, A/B fallback |
| `fuzz_array_meta` | Yes | `ArrayMeta` JSON deserialization, `validate()`, `canonical_meta_hash()` |
| `fuzz_rpc_json` | Yes | `WireHeader`, `WireRequest`, `WireResponse`, `RpcRequest`, `RpcResponse`, `ArrayEvent` JSON |
| `fuzz_config_slots` | No | `read_best`, `read_both_slots`, `ConfigMirror::read_agree` over 2 Disk + 1 Host `SimDev`s |
| `fuzz_parity` | No | `ParityCode::{solve, verify, update}` and `Parities<T>` across dense/sparse topologies, unaligned offsets, shuffled orders, delta updates, and reconstruction |
| `fuzz_config_2pc` | No | 1-phase uniform `ConfigMirror` state machine under `SimDev` faults, power cuts, `InDoubt` barrier, and snapshot rollback |
| `fuzz_sync_reentrant` | No | `RangeLockTable` & `AsyncMutex` under inline re-entrant waking & cancel-drop |
| `fuzz_array_core` | No | Compact `ArrayCore<SimDev>` op interpreter (shadow + durable parity oracle) |
| `fuzz_gpt` | Yes | `read_gpt_from`, `probe_gpt_from`, `read_gpt_at_from` (512/4096 B), backup fallback (`tests/datapath/gpt.rs`) |
| `fuzz_mountinfo` | Yes | `unescape_mountinfo`, `parse_mountinfo_for_dev{,s}` (`tests/datapath/mountinfo.rs`) |
| `fuzz_assemble` | No | `probe_pools`, `select_pool`, forward-vs-reversed `open_offline_pool` (`tests/datapath/assemble.rs`) |

### All 15 `prop_*` Property Tests
- `ferraid-core` (`crates/ferraid-core/src/checkpoints.rs`): `prop_boot_checkpoint_reconcile`.
- `ferraid-proto` (`crates/ferraid-proto/src/telemetry.rs`): `prop_latency_hist_invariants_and_monotonic_quantiles`, `prop_rate_window_monotonic_eta_and_pause_invariance`.
- `ferraid-datapath`: `prop_select_by_pool_selector_precedence` (`disk/select.rs`), `prop_identity_bind_randomized_topology` (`disk/identity_bind.rs`), `prop_gpt_planner_and_structural_mutation` (`disk/gpt/tests.rs`).
- `ferraid-parity`: `prop_dense_and_sparse_encode_matches_isal`, `prop_all_subsets_recovery_matches_isal`, `prop_apply_delta_matches_isal_encode`, `prop_encode_delta_matches_isal` (`tests/c_reference_compat.rs`); `prop_roundtrip`, `prop_encode_is_linear`, `prop_delta_equals_reencode`, `prop_multi_delta_composition`, `prop_beyond_tolerance_is_clean_error` (`tests/parity_suite.rs`).

### `./scripts/bolero.sh` Wrapper
Subcommands: `list`, `run [--asan]`, `explore [--asan]`, `minimize [--asan]`, `reduce [--novel]`, `cov [--html DIR] [--checked-in-only]`. Default `--pkg ferraid-fuzz`. Always use `just fuzz-*` / `./scripts/bolero.sh` rather than calling `cargo bolero` directly because it prevents key `cargo-bolero 0.13.4` traps:
1. Compiles only the owning `--lib` / `--test` / `--bin` target with libFuzzer `sancov-module` flags.
2. Clears `BOLERO_LIBTEST_HARNESS` / `BOLERO_TEST_NAME` (`env -u`) for non-harnessed targets.
3. Rejects whitespace in `BOLERO_LIBFUZZER_ARGS`.
4. Isolates grown corpora, crashes, and logs under `target/fuzz-{corpus,crashes,logs}/` (checked-in `__fuzz__/` stays read-only).
5. `reduce` / `--novel` never mutates git-tracked `__fuzz__/<target>/corpus/` in place (`--novel` exports only SHA-256-novel seeds to `target/fuzz-novel/`).
6. Supports pure stable default (`target/fuzz/stable`), opt-in ASan (`RUSTC_BOOTSTRAP=1` + `-Zsanitizer=address` in `target/fuzz/asan`), and `fuzz-cov` LLVM coverage.

### Mandatory Failure Workflows
- **Bolero (`fuzz_*` / `prop_*`):** Run `just fuzz-minimize <target> <crash_file> <descriptive_name> [--pkg <pkg>]` (or `just fuzz-minimize-asan`), verify `cargo test` fails before the fix and passes after, and commit the minimized file under `__fuzz__/<target>/crashes/` alongside the fix. Never leave un-minimized artifacts in `target/fuzz-crashes/`.
- **Simulation (`sim_*`):** Reproduce bit-identically with `just sim-repro 0xHEX --suite <suite> --profile <profile>` (or `FERRAID_TEST_SEED=0xHEX`) and append `(seed, note)` to `REGRESSION_SEEDS` in `crates/ferraid-sim/tests/sim/array/fuzz_smoke.rs` alongside the fix.

### Intel ISA-L C Reference Oracle
`crates/ferraid-parity/tests/c_reference_compat.rs` compiles vendored upstream Intel ISA-L (`tests/vendor/isa-l/ec_base.c`, `BSD-3-Clause`) plus `tests/vendor/oracle_driver.c` via `CC`/`cc` into an external subprocess oracle communicating over binary stdin/stdout (zero `unsafe`, zero `build.rs`). Missing C compiler panics unless `FERRAID_SKIP_C_ORACLE=1` is set.

---

## 5. Tier 3 Root VM Conformance & Combined Coverage

- **Ephemeral KVM NixOS VM (`nix/vm.nix`, `nix/run-vm.sh`):** Headless guest with 6144 MiB RAM, 4 vCPUs, 16 GiB disk, kernel modules `ublk_drv`, `dm_mod`, `dm_flakey`, `dm_dust`, `dm_delay`, groups `ferraid` / `ferraid-mon`, shared repo mount, and ephemeral 9p `vmrun` directory cleaned up on exit. Guest `ferraid-runner` writes exit code back to the host; `just vm-shell` opens an interactive shell.
- **Conformance runner (`nix/run-conformance.sh`):** Profiles `core` (`tests/conformance`), `faults` (`tests/dm_faults`), `soak` (`tests/dm_soak`), `all`. Pre-filters binaries on the host before booting the VM, copies `ferraid` to `/run/ferraid-bin/ferraid` (`FERRAID_BIN`), forwards `FERRAID_SOAK_*`, and runs serialized with `--ignored --test-threads=1`.
- **The 4 VM test binaries (`crates/ferraid-test/tests/`):**
  - `conformance`: core ramdisk/passthrough/array/degraded/scrub/geometry-4Kn-PQR suites (`core/`), `control_plane.rs` (flock, mount-aware down, `UBLK_F_USER_RECOVERY`, stale fallback, dual-socket auth via subprocess helper, systemd unit/watchdog, stop during recovery, `O_EXCL`), `metadata_and_discovery.rs` (GPT, zero-touch adopt, preflight mounts/holders, foreign import, stale parity fence, partition-leaf lifecycle & drift, intent reuse, scoped wipe), and `pool_cli.rs`. Also contains a small set of non-ignored host tests run by `cargo test`.
  - `dm_faults`: `dm_faults.rs` (`dm-flakey` seamless degraded R/W failover & `drop_writes`, `dm-dust` sector self-healing + `--read-only` zero-write gate, random corruption scrub, runtime `linear`↔`error` swap + reattach), `dm_lifecycle.rs` (mounted XFS crash story, `kill -9` during initial recovery, 10 s `clear_idle` ticker), and `dm_hardware.rs` (5 tests including `dm-log-writes` XFS/ext4 & 4Kn crash consistency, Option 3B strict zero-touch `dm_gpt_adopt_crash_consistency_via_log_writes`, hung-drive seamless write failover/degrade, and high-QD `io_uring` backpressure).
  - `dm_soak.rs`: continuous `O_DIRECT` 64 KiB random-walk soak behind `dm` `linear`/`error` (weighted deck: `scrub`, `fail_data`, `dm_error`, `kill9`, `kill9_user_recovery`, `clean_restart`, `toggle_add_remove`). Env knobs: `FERRAID_SOAK_SECS`, `FERRAID_SOAK_OPS`, `FERRAID_SOAK_SEED`, `FERRAID_SOAK_OPS_FILTER`.
  - `qemu_hardware.rs` (`just conformance-qemu`, `conformance-powercut`, `conformance-hotplug`): host-orchestrated QEMU hardware conformance including `SIGKILL` multi-boot power-cord yank and QMP `virtio-scsi` live hotplug keeping ext4 mounted R/W across `D1` yank, degraded writes, stale replug, and `SPARE0` rebuild.
- **Combined LLVM coverage (`nix/run-coverage.sh`):**
  - Measures strictly the 6 production crates (`ferraid-parity`, `ferraid-core`, `ferraid-proto`, `ferraid-datapath`, `ferraid-control`, `ferraid-cli`), ignoring `/(tests|test_support|test_seed|[^/]*_tests)(\.rs$|/)`.
  - Runs at default `dev` profile (`opt-level = 0`); `--host-only` runs `cargo llvm-cov --workspace` + `sim_pool_lifecycle`; default combined mode builds with `RUSTFLAGS="-C instrument-coverage"` in `target/cov-target`, collects host + VM `.profraw`s, merges via `llvm-profdata merge -sparse`, and reports via `llvm-cov` (`--html <DIR>`, `--keep`).
  - Skips `sim_soak` (avoids `__profc_*` thread contention) and `dm_soak` (opt-in via `--include-soak`).

---

## 6. Performance & Allocation Benchmarks

Both benches live in `crates/ferraid-core/benches/` (`harness = false`) and share `benches/support/mod.rs` (synchronous in-memory `MemDev` over `smol::block_on` — deliberately not `SimDev` — across `2d1p_p`, `4d2p_pq`, `4d3p_pqr`).

- **`alloc_counts.rs`** (`cargo bench -p ferraid-core --bench alloc_counts`): Wraps `std::alloc::System` in a counting allocator outside Criterion, measuring `allocs/op`, `bytes/op`, and rough `ns/op` across `parity/*`, `array_write/*`, `array_read/*`, and `sweep_step/{scrub,verify,rebuild}_step_chunk`. Prints a diagnostic table; it does **not** hard-assert zero allocations.
- **`hot_paths.rs`** (`cargo bench -p ferraid-core --bench hot_paths`): Criterion `Throughput::Bytes` benchmarks covering the same groups (except `verify_step_chunk`, which is only in `alloc_counts.rs`).
- **`bench-ramdisk`** (`just bench-ramdisk`, driven by `nix/run-bench-ramdisk.sh` + `scripts/bench-ramdisk.py`): End-to-end ramdisk filesystem benchmark & `perf` profiler inside the NixOS KVM VM (`12 GiB` RAM, `8` vCPUs by default via `FERRAID_VM_MEM` / `FERRAID_VM_CORES`). Creates `memory_backed=1` `null_blk` devices via configfs, mounts XFS/ext4 over `/dev/ublkb*`, runs `fio` (`io_uring` / `psync`) across configurable topologies and workloads, records per-thread `ferraid-coord` / `ferraid-vd*` CPU% and `write_amp_x100`, and emits `perf report --stdio` summaries with `--profile`.
