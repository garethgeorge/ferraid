---
name: ferraid-validate
description: Use when asked to validate ferraid, run its tests, check that a change is safe, or interpret test failures. Covers the full test ladder from host unit tests to VM conformance and fuzzing, and which tiers a given change type requires.
---

# ferraid-validate: run the test ladder, pick the right tiers, read the failures

All host commands run from the repo root. VM-tier `just` recipes shell into the
Lima VM named `ferraid` for you — run them from the repo root on the host too.
Check VM state first if you need a VM tier:

```sh
limactl list          # expect a row: ferraid  Running ...
just vm-start         # only if ferraid is absent/stopped; boots lima/ferraid.yaml
```

Jargon (granule, region, lane, vdev, intent log, settle) is defined in
the glossary of the `ferraid-onboarding` skill. Test-design "why" lives in
`docs/05-simulation-and-testing.md`; this skill is the "how".

## 1. The ladder

Host times below were measured in this repo on a warm build (Apple silicon).
VM times are estimates from the "Full validation from scratch" block in
`docs/05-simulation-and-testing.md` section 5 and depend on the VM; treat them
as order-of-magnitude.

| Tier | Exact command | Runs on | Wall-clock | Proves | Required when |
|---|---|---|---|---|---|
| Host unit + sim | `cargo test` (alias `just host-test`) | host (macOS ok, no root) | ~5 s warm | `ferraid-common` + `ferraid-sim` (workspace `default-members`): core algebra, SimDev physics, crash sweeps (sampled), rebuild, scrub | every code change |
| VM workspace test | `just test` | VM | est. 1–3 min | whole workspace (incl. `ferraidd`, `ferraid-test` lib) compiles and non-ignored tests pass on Linux | any change touching `ferraidd`/`ferraid-test`, or before merge |
| VM merge gate | `just ci` | VM | est. 1–3 min | `cargo fmt --check` + build + `cargo test --workspace` + `cargo clippy --workspace -- -D warnings` | before any merge |
| Conformance | `just conformance` | VM, root (sudo is inside the recipe) | est. 3–8 min (all suites) | daemon engine code (in-process) over real ublk devices + real ext4/XFS: ramdisk, passthrough, array, degraded_scrub — the array suite additionally spawns and `kill -9`s the real `ferraidd` binary; `pool_cli` drives the real pool-oriented CLI binary end-to-end; with no filter, also the `dm_` fault suites | `ferraidd` changes; release validation |
| Fault conformance | `just conformance-faults` | VM, root | est. 1–3 min | dm-flakey EIO handling, dm-dust bad sectors, backing-file corruption + scrub. Nightly tier, timing-dependent. `dm_dust_silent_bad_sectors` prints `SKIP` and passes on kernels without the dm-dust module (e.g. Lima 6.8 arm64) — that is expected | nightly; fault/error-path changes |
| Fuzz (default) | `just fuzz` | host | ~1 s for the default 200 iters (+ release build first time) | full array lifetimes: random geometry, crash/corrupt/fail-rebuild phases (corrupt phase is parity-only), audited by parity consistency + committed-write oracle + shadow model | see change table below |
| Fuzz (pinned) | `just fuzz --iters N --seed 0xHEX` | host | ~N/200 s | same, reproducibly. Unseeded runs use wall-clock entropy — always record the printed seeds. NOTE: seeds recorded before the blocksum-removal refactor no longer replay the same runs — treat them as invalidated | reproducible campaigns |
| Soak | `just soak` | host | ~4 min (50 000 adversarial iters, the default) | long adversarial campaign (more phases per run, more lanes per epoch, larger crash step-cuts; array geometry is unchanged from the default config) | nightly; ordering-sensitive changes |
| Fuzz repro | `just fuzz-repro 0xSEED` | host | ~seconds | replays exactly one failing seed (`--iters 1`) | debugging a fuzz failure |
| Canary | `just fuzz-canary` | host | ~2 s warm (first run rebuilds the core with the canary feature: minutes) | falsifiability: a deliberately bugged core (skipped intent marking) MUST be caught within 200 seeds, else the audits are blind | whenever the harness or core write path changes |

## 2. What each host suite proves

All commands run on the host from the repo root. Everything here is inside
`cargo test`'s default run unless marked otherwise.

| Suite | Proves | Run just it |
|---|---|---|
| `crates/ferraid-common/src/*` inline `mod tests` (layout, parity incl. proptest, intent, meta_region, dev_adapters, config, range_lock, file_dev, blockdev, format/svp) | parity algebra (XOR/RS encode/reconstruct roundtrips, property-tested), layout math, on-disk format encode/decode, range-lock exclusion | `cargo test -p ferraid-common` |
| `crates/ferraid-sim/src/dev.rs` unit tests | SimDev physics self-tests the oracle depends on: flush watermark, torn writes, DropWrite lost despite flush, silent corruption, determinism | `cargo test -p ferraid-sim dev::` |
| `crates/ferraid-sim/src/exec.rs` unit tests | seed-deterministic interleaving, budget/stall outcomes, `clear_tasks` crash primitive | `cargo test -p ferraid-sim exec::` |
| `crates/ferraid-sim/src/seed.rs` unit tests | substream purity; new labels never perturb existing streams (repro stability) | `cargo test -p ferraid-sim seed::` |
| `crates/ferraid-sim/tests/array_consistency.rs` (3 tests) | concurrent RS-3p2 / XOR-2p1 workloads leave parity consistent; same seed is byte-identical | `cargo test -p ferraid-sim --test array_consistency` |
| `crates/ferraid-sim/tests/crash_recovery_sweep.rs` (4 run by default) | sampled crash sweeps (`crash_sweep_xor_sampled`, `crash_sweep_rs_3p2_sampled`): cut power at sampled steps, recovery closes every write hole; `crash_during_recovery_is_idempotent`; `crash_after_settle_is_clean` | `cargo test -p ferraid-sim --test crash_recovery_sweep` |
| ↳ exhaustive variant `crash_sweep_xor_exhaustive` (`#[ignore]`) | power cut at EVERY executor step, not a sample | `cargo test -p ferraid-sim --test crash_recovery_sweep -- --ignored` — expect `1 passed; ... 4 filtered out`, ~10 s |
| `crates/ferraid-sim/tests/degraded_rebuild.rs` (4 tests) | degraded reads reconstruct through ≤P failures; >P fails cleanly (never returns wrong data); rebuild restores data and parity disks | `cargo test -p ferraid-sim --test degraded_rebuild` |
| `crates/ferraid-sim/tests/scrub_consistency.rs` (4 tests) | UNRAID-style scrub policy: parity corruption detected and repaired from data; data corruption ADOPTED into parity (data disks never written); small steps == one big pass; scrub refuses a degraded array | `cargo test -p ferraid-sim --test scrub_consistency` |
| `crates/ferraid-sim/tests/intent_persistence.rs` (8 tests) | intent-log durability; completed mark survives a keep-none power cut; concurrent same-region marks all durable (64 seeds); crash-mid-clear never corrupts; a windowed tail log survives a power cut of its underlying disk | `cargo test -p ferraid-sim --test intent_persistence` |
| `crates/ferraid-sim/tests/intent_per_disk.rs` (5 tests) | M2 per-disk intent semantics: `dwell_clear_semantics`, `clear_idle_skips_regions_written_after_flush`, `failed_parity_skipped_and_replaced`, `zero_writable_parity_writes_proceed`, `crash_mid_rebuild_all_dirty_recovers` | `cargo test -p ferraid-sim --test intent_per_disk` |
| `crates/ferraid-sim/tests/fuzz_smoke.rs` (1 test) | 8 small-config fuzz seeds pass AND every phase kind ran at least once | `cargo test -p ferraid-sim --test fuzz_smoke` |
| `crates/ferraid-sim/tests/fuzz_canary.rs` | NOT built without `--features canary-skip-intent` (`#![cfg]`-gated); absent from plain `cargo test` | `just fuzz-canary` |

### Conformance suite map (VM + root)

For targeting individual suites (the filter is a test-NAME substring — see
section 6). Test files live in `crates/ferraid-test/tests/`.

| Suite file | Filter to run it | Tests |
|---|---|---|
| `ramdisk_conformance.rs` | `just conformance conformance_` | `conformance_ext4_default`, `conformance_xfs_default`, `conformance_ext4_large_files` |
| `passthrough_conformance.rs` | `just conformance passthrough` | `passthrough_ext4_default`, `passthrough_xfs_default`, `passthrough_ext4_buffered`, `passthrough_durability_smoke` |
| `array_conformance.rs` | `just conformance array` | `array_xfs_multidev`, `array_restart_reverify`, `array_eject_readable`, `array_unclean_restart_recovers` (real `ferraidd`, `kill -9`, restart must recover) |
| `degraded_scrub_conformance.rs` | `just conformance degraded_scrub` | `degraded_scrub_read_and_rebuild`, `degraded_scrub_adopts_backing_corruption` (silent data-disk corruption is detected as inconsistency and ADOPTED — parity rewritten to match the data, which is never repaired) |
| `pool_cli_conformance.rs` | `just conformance pool_cli` | `pool_cli_end_to_end` (M4): the real pool-oriented `ferraidd` binary through `create`/offline scan `status`/child-daemon `start`/`status <pool>`/`add` refused while running/`stop` |
| `dm_faults_conformance.rs` | `just conformance-faults` (filter `dm_`) | `dm_flakey_transient_eio`, `dm_dust_silent_bad_sectors` (may SKIP), `dm_fallback_random_corruption_scrub` (corruption is adopted, not repaired) |

17 conformance tests total across these six files (3 ramdisk + 4 passthrough
+ 4 array + 2 degraded_scrub + 1 pool_cli + 3 dm_faults) — see each row
above for the exact fns.

## 3. Required validation by change type

"host" = `cargo test`. Run every listed tier before calling the change safe.

| Change type | Required tiers |
|---|---|
| docs-only (`docs/`, `README.md`, `AGENTS.md`, comments) | none |
| `ferraid-sim` harness change (dev/exec/seed/fuzz/oracle) | host + `just fuzz --iters 1000` + `just fuzz-canary` (the canary proves you did not blind the audits) |
| `ferraid-common` core change | host + exhaustive sweep (`cargo test -p ferraid-sim --test crash_recovery_sweep -- --ignored`) + `just fuzz --iters 1000` (or more) + `just fuzz-canary`; then `just ci` in the VM before merge |
| write-path / recovery / scrub ordering change (anything touching `crates/ferraid-common/src/array.rs` or `intent.rs` ordering) | all of the previous row + `just soak` strongly recommended |
| `ferraidd` change | `just ci` + full `just conformance` (no filter) |
| `ferraid-test` change | `just ci` + the conformance suites the change affects (filter by name, section 6) |
| on-disk / RPC format change | all core-change tiers, then follow the `ferraid-format-change` skill |

## 4. Full validation from scratch

Copy-paste in order from the repo root. Total realistic time: ~10–20 min
(dominated by VM tiers; add ~30–60 s if the VM needs to boot, minutes for cold
release/VM builds).

1. `limactl list` — if `ferraid` is not `Running`: `just vm-start`.
2. `cargo test` — expect every suite `test result: ok`, 0 failed; ~5 s warm (minutes on a cold build).
3. `just ci` — expect fmt check silent, build + `cargo test --workspace` all ok, clippy clean under `-D warnings`; est. 1–3 min warm.
4. `just conformance` — expect every `--ignored` ferraid-test test `ok` (a `SKIP dm_dust...` line counts as ok); est. 3–8 min.
5. `just fuzz --iters 200` — expect final line like `fuzz PASS: 200 seeds in 0.5s — ... crash phases, ... corruptions, ... fail/rebuilds, ... workloads`.
6. `just fuzz-canary` — expect `test canary_write_hole_is_caught ... ok`. If it FAILS, the fuzzer can no longer detect an open write hole — treat as a harness regression, not a pass.

Reference outputs for the host steps (formats verified in this repo; counts may
grow as tests are added):

```text
# step 2 (cargo test): one block per suite, all like
test result: ok. 7 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.02s

# step 5 (just fuzz --iters 200): progress lines then
fuzz PASS: 200 seeds in 0.5s — 426 crash phases, 428 corruptions, 373 fail/rebuilds, 451 workloads

# any fuzz FAILURE instead prints the seed and the repro command:
repro: just fuzz-repro 0x<seed>
```

Success criterion for the whole sequence: every step exits 0 and no step
printed `FAILED` (a `SKIP dm_dust...` line is fine).

## 5. Interpreting failures

Failure messages below are the literal formats from
`crates/ferraid-sim/src/fuzz.rs`, `crates/ferraid-sim/tests/crash_recovery_sweep.rs`,
and `crates/ferraid-common/src/array.rs`.

| Symptom | Meaning | Next step |
|---|---|---|
| `write hole — parity {j} inconsistent at granule {gpos}` (or `parity inconsistent at granule {gpos}, parity {j}`) | recovery left a write hole: data and parity disagree at that codeword position. Suspect intent-log ordering (mark-dirty must be durable BEFORE data/parity writes) or the recovery path | run the `ferraid-debug-fuzz` skill with the printed seed |
| `committed lane {k} lost (vdev …, off …)` | durability bug: a write that was acked before a completed flush did not survive the crash — flush/watermark handling is broken | `ferraid-debug-fuzz` skill; inspect flush paths in `crates/ferraid-common/src/array.rs` and SimDev watermark semantics |
| `lane {k} sector {s} holds a third value` / `op {op_id} sector {s} holds a third value` | tear-legality violation: a sector reads back neither the old nor the new value — impossible under correct 512-byte-atomic semantics; write path or harness bug | `ferraid-debug-fuzz` skill |
| conformance test hangs, or later runs fail with device/mount errors | leaked ublk/dm/loop device or mount from a previous unclean run | follow section 6 (Cleanup and debugging) of the `ferraid-vm-conformance` skill (check `ls /sys/block \| grep ublkb`, `pgrep -a ferraidd`, `sudo dmsetup ls`, `losetup -a`, stale mounts) |
| fuzz run prints `FERRAID_FUZZ_SEED=0x…` and `repro: just fuzz-repro 0x…` | a real invariant failure with a deterministic repro token | run `just fuzz-repro 0xSEED`, then the `ferraid-debug-fuzz` skill |
| `just ci` clippy fails in the VM on code that is clean on the host | toolchain skew: the VM toolchain is newer than the host's (at time of writing host rustc 1.94 vs VM 1.96 — environment-dependent), and there is no host clippy recipe | fix the lint to satisfy the VM clippy; the VM is the merge gate |
| `RunOutcome::BudgetExceeded` / stall in a sim test | recovery/scrub/rebuild loop stopped making bounded progress per `step()` | check the resumable-step rules in `docs/05-simulation-and-testing.md` section 1 |

## 6. Footguns

- **The conformance filter is a libtest substring match on test NAMES, not
  files.** The ramdisk suite's tests are named `conformance_ext4_default`,
  `conformance_xfs_default`, `conformance_ext4_large_files` — no "ramdisk" in
  the name, so `just conformance ramdisk` matches nothing. Working filters:
  `just conformance passthrough`, `just conformance array`,
  `just conformance degraded_scrub`, `just conformance pool_cli`,
  `just conformance conformance_` (ramdisk suite). Bare `just conformance`
  runs the ENTIRE `--ignored` set, including the timing-dependent `dm_`
  fault tests.
- **`/var/tmp`, not `/tmp`, for backing files.** `/tmp` is tmpfs and `O_DIRECT`
  fails on tmpfs, breaking ublk backing IO. The providers already use
  `/var/tmp` (`crates/ferraid-test/src/device.rs`); keep any manual scratch
  files there too.
- **Do not prefix conformance runs with `sudo` yourself.** The recipe already
  runs `sudo -E $(which cargo) test -p ferraid-test -- --ignored` inside the
  VM; run `just conformance` as your normal user on the host.
- **A leaked ublk/dm/loop device breaks every subsequent run.** Teardown is
  RAII, but a `kill -9`'d run can leave devices momentarily. Before retrying,
  confirm inside the VM that `ls /sys/block | grep ublkb` prints nothing.
  Cleanup order (inside the VM): `sudo kill` each owner from `pgrep -a ferraidd`
  — the kernel auto-deletes a ublk node when its owner dies (no
  `UBLK_F_USER_RECOVERY`) — then `sudo dmsetup remove --retry <name>` per
  leaked `ferraid-*` target, then `sudo losetup -d /dev/loopN`. Full
  walkthrough: section 6 of the `ferraid-vm-conformance` skill.
- **Unseeded `just fuzz` uses wall-clock entropy.** A green unseeded run is not
  reproducible evidence. Pin `--seed 0xHEX` or record the `last seed` lines it
  prints.
- **A green fuzzer is only meaningful if `just fuzz-canary` also passes.** If
  you touched audits, oracles, or the write path, run the canary — it is the
  only test that proves the fuzzer can still fail.
