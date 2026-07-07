---
name: ferraid-debug-fuzz
description: Use when a ferraid fuzz seed fails, a deterministic simulation test fails (crash_recovery_sweep, degraded_rebuild, scrub_consistency, array_consistency, fuzz_smoke, intent persistence), or you need to localize a correctness bug found by the ferraid-sim deterministic harness.
---

# Debugging fuzz and simulation failures

Everything here runs on the HOST (macOS or Linux, no VM, no root) from the repo
root. The sim (`crates/ferraid-sim`) is a pure function of one `u64` seed; a
failure is a seed and a seed is a repro. Jargon (granule, region, lane, epoch,
intent log, settle) is defined in the glossary of the
ferraid-onboarding skill (`.claude/skills/ferraid-onboarding/SKILL.md`).
Reference theory: `docs/05-simulation-and-testing.md` (harness design),
`docs/01-raid-scheme.md` (why the invariants hold).

## 1. Reproduce first

1. From the repo root, replay the failing seed:

   ```sh
   just fuzz-repro 0xSEED
   ```

   Expands to `cargo run --release -p ferraid-sim --bin ferraid-fuzz -- --seed 0xSEED --iters 1`.
   Reruns exactly ONE seed, bit-identically: same schedule, same tear pattern,
   same durable bytes. Success prints `fuzz PASS: 1 seeds in ...`; failure
   prints the `Failure` context and exits 1.

2. Gotchas before you trust the repro:

   | Gotcha | Rule |
   |---|---|
   | Seed is ALWAYS parsed as hex | `--seed` strips an optional `0x` then does `from_str_radix(.., 16)`. Never pass a decimal seed. |
   | `FERRAID_FUZZ_SEED=0x…` in the failure message | Display string only — no env var is read anywhere. The real repro command is the `repro: just fuzz-repro 0x…` line the runner prints. |
   | Config must match the original run | `just fuzz-repro` uses the DEFAULT config. A failure from `just soak` (adversarial config) will NOT reproduce with it. Use: `cargo run --release -p ferraid-sim --bin ferraid-fuzz -- --seed 0xSEED --iters 1 --config adversarial` |
   | Cargo features must match too | `just fuzz-repro` builds with default features. A failure produced with `--features canary-skip-intent` (or any other feature-gated code path) will NOT reproduce with it — it silently prints `fuzz PASS`. Rebuild with the same `--features` flags as the original run. |
   | Unseeded runs are unreproducible | `just fuzz` without `--seed` uses wall-clock entropy; only the per-failure printed seed is the repro token. |

3. **CRITICAL — determinism is per code version.** The schedule is a function
   of (seed, code). ANY change to `crates/ferraid-common` or
   `crates/ferraid-sim` that adds/removes/reorders an `.await`, changes an RNG
   draw, or changes task spawn order changes executor step counts — the same
   seed then explores a DIFFERENT schedule. (Concretely: every seed recorded
   before the blocksum-removal refactor was invalidated, and the M2
   per-disk-intent refactor invalidated them again — old seeds still run,
   but they no longer reproduce the runs they were recorded against.)
   Consequences:
   - Re-run the failing seed after EVERY edit; "still red" only means
     *something* fails on the new schedule.
   - If the seed goes green after your fix, that alone proves little. Also run
     a few hundred fresh seeds before declaring victory:
     `just fuzz --iters 500` (expect `fuzz PASS: 500 seeds ...`).
   - `eprintln!` / `log::` lines are schedule-neutral (no RNG, no awaits) —
     instrument freely. New `.await` points are NOT neutral.

## 2. Read the failure

`Failure.context` strings come from `crates/ferraid-sim/src/fuzz.rs`. Exact
formats (note the literal em dash in the write-hole row):

| Context string (format) | Meaning | Prime suspects |
|---|---|---|
| `committed lane {k} lost (vdev {v}, off {o})` | A write acked before an issued-and-completed flush on its vdev did not read back after recovery — durability contract broken | `ArrayCore::flush`/`settle` ordering in `crates/ferraid-common/src/array.rs`; SimDev flush-watermark physics only if you touched `crates/ferraid-sim/src/dev.rs` |
| `lane {k} sector {s} holds a third value` | Uncommitted lane: a 512-byte sector is neither baseline nor payload — torn-write legality violated | Write path (RMW delta wrote wrong bytes / wrong offset); or the ORACLE, if a harness change broke lanes-once-per-epoch (see §6) |
| `post-recovery audit: write hole — parity {j} inconsistent at granule {g}` | After crash + `recover()`, data⊕parity is not a valid codeword on durable snapshots | Intent ordering (region must be durably marked dirty BEFORE any data/parity write) or `recover()` recompute, both in `array.rs` |
| same string prefixed `workload settle audit:` / `post-rebuild audit:` / `final audit:` | Write hole outside the crash path | `write()` delta math, rebuild/scrub write-backs in `array.rs` |
| `parity corruption not repaired by scrub: {report:?}` | The corrupt phase flipped bits on a PARITY disk (the only corruption the corrupt phase injects — data corruption is adopted by design, not repairable, so it is not a fuzz fault) and the follow-up scrub did not restore codeword consistency | Scrub policy in `ArrayCore::scrub_step` (`array.rs`) — consistency check + parity rewrite from data |
| `{what}: executor stalled/budget (Stalled)` | Executor ran out of runnable tasks before `{what}` finished — a deadlock | A future parked without registering a waker; a range-lock cycle. `RangeLockTable` (`crates/ferraid-common/src/range_lock.rs`) is NOT re-entrant: a task re-locking a granule range it already holds parks forever (the degraded-read fallback deliberately reuses the held lock via `degraded_read_locked` instead) |
| `{what}: executor stalled/budget (BudgetExceeded)` | 10,000,000 steps burned without finishing — a livelock | If `{what}` is `scrub`/`rebuild`: `ArrayCore::scrub_step`/`rebuild_step` cursor advancement in `array.rs` (the fuzz phase loops spin until `.done`). Otherwise no specific pointer — use §3(b)/(c) instrumentation to find which task re-wakes without progress |
| `degraded read-back: content mismatch vdev {v} off {off}` | Read through the core on a failed-disk array returned wrong bytes | Reconstruction: `degraded_read_locked` + `ParityCode::reconstruct` |
| `phase {n} read-back: content mismatch vdev {v} off {off}` | End-of-phase full read-back diverged from the shadow model | Whatever the phase touched; check the phase sequence (§3b) |
| `intent open: {e}` (also `intent window:` / `intent create:`) | A parity disk's own tail intent log failed to reopen after the crash with something other than `NoValidHeader` (which is handled: the log is recreated all-dirty) | `IntentLog::open` torn-page handling (`intent.rs`); `MetaGeometry` window math (`meta_region.rs`) if `intent window:` |

This table covers the harness's own oracle assertions. Any other
`Failure.context` is a plain propagated `ArrayError` (Display impl in
`crates/ferraid-common/src/array.rs`) bubbled through fuzz.rs — either behind a
`.map_err(|e| format!("<op>: {e}"))` prefix (`write:`, `settle:`, `assemble:`,
`replace:`, `post-recovery read:`, `read vdev {v} off {off}:`) or
bare via `.map_err(|e| e.to_string())` (the settle/recover/scrub/rebuild
drives). Grep fuzz.rs for the literal prefix to
find the call site, then read the matching `ArrayError` variant.

`Stalled` vs `BudgetExceeded` is the first fork in any hang investigation:
`Stalled` = nothing runnable (deadlock), `BudgetExceeded` = running but not
converging (livelock). Both come from `RunOutcome` in
`crates/ferraid-sim/src/exec.rs`.

## 3. Localize

Work down this list; stop when you have a minimal deterministic repro.

### (a) Shrink: retry the seed under `FuzzConfig::small()`

`small()` = 4 phases / 10 lanes (vs default 8/16). Same seed keeps the same
geometry (`pick_geometry` uses only the seed) and the same phase-kind sequence
prefix, but fewer lanes and phases — a different run, so the bug may NOT
reproduce. If it does, you just cut the search space substantially.

Create `crates/ferraid-sim/tests/scratch_repro.rs` (delete before commit):

```rust
use ferraid_sim::fuzz::{FuzzConfig, fuzz_one};

#[test]
fn repro() {
    // Try FuzzConfig::small() first; fall back to the original config
    // (default_cfg() / adversarial()) if small() goes green.
    fuzz_one(0xYOUR_SEED_HERE, &FuzzConfig::small()).unwrap_or_else(|f| panic!("{f}"));
}
```

Run: `cargo test -p ferraid-sim --test scratch_repro -- --nocapture`
(release optional; debug is fine for one seed). `fuzz_one(seed, cfg)` is a pure
function of its arguments, so this test reproduces the exact bin-runner failure
when `cfg` matches.

### (b) Instrument the HARNESS (always safe)

`eprintln!` in `crates/ferraid-sim/src/fuzz.rs` does not affect determinism.
Log the run shape:

- In the phase loop in `fuzz_one` (the `match phase_rng.random_range(0..4u32)`),
  print the phase index and arm taken.
- In `pick_geometry`, print the fields (no `Debug` derive on `Geometry` — print
  `data_lens`, `n_parity`, `granule`, `region` manually).
- In `crash_phase`, print `cut` (the crash step) and the event log length.

Run with `-- --nocapture` (tests) or plainly (the bin prints stderr as-is).

### (c) Instrument the CORE (temporarily)

`ferraid-common` already has `log::warn!`/`log::error!` lines at the scrub
repair decision points in `array.rs` — gold for corrupt-phase failures.
**But ferraid-sim installs no logger: `RUST_LOG` does nothing in sim tests by
default** (`env_logger` is not a ferraid-sim dependency; verified). Options:

1. Temporary `eprintln!` in core code — zero setup, schedule-neutral.
2. Wire up env_logger: add to `crates/ferraid-sim/Cargo.toml`:
   `[dev-dependencies] env_logger = { workspace = true }` (the workspace pins
   `env_logger = "0.11"` in the root `Cargo.toml`), then at the top of your
   scratch test: `let _ = env_logger::builder().is_test(true).try_init();`
   and run `RUST_LOG=debug cargo test -p ferraid-sim --test scratch_repro -- --nocapture`.

Revert both before committing.

### (d) Convert to a targeted sim test

Once (b) tells you the phase sequence and geometry, script the exact scenario
as a standalone deterministic test. Copy the `Rig`/`build_rig` pattern from:

- `crates/ferraid-sim/tests/degraded_rebuild.rs` — fail/degraded-read/rebuild rigs
- `crates/ferraid-sim/tests/scrub_consistency.rs` — corruption + scrub rigs

The pattern: `build_rig(master, &data_lens, n_parity)` builds
`ArrayCore<SimDev>` + the intent-log SimDev; spawn futures on `SimExecutor::from_seed`;
drive with `exe.run_until(pred, budget)` and assert
`matches!(res, RunOutcome::PredicateMet)`. Pin the geometry from (b), issue the
same ops, and use `power_cut_deterministic(|sector| ...)` instead of
`power_cut()` to pin the exact tear pattern once you know which sectors matter.

### (e) Crash bugs: the crash-point sweep is a scalpel

`crates/ferraid-sim/tests/crash_recovery_sweep.rs` cuts an identical seeded
run at EXACTLY step `k`. Its helpers (`crash_at`, `measure_run`,
`xor_geometry`) are file-private, so add a scratch `#[test]` inside that file:

```rust
#[test]
fn scratch_crash_at_k() {
    let master = 0xc4a5;                    // or your own workload seed
    let lens = xor_geometry();              // vec![192*1024, 184*1024]
    let total = measure_run(master, &lens, 1, 12);
    eprintln!("total steps = {total}");
    crash_at(master, &lens, 1, 12, 137, None);  // crash at step k=137
}
```

Run: `cargo test -p ferraid-sim --test crash_recovery_sweep scratch_crash_at_k -- --nocapture`.
Bisect `k` over `0..=total` to find the narrowest failing window. Pass
`Some(j)` as the last arg to also crash the recovery itself at step `j`
(idempotence bugs). The full sampled sweeps
(`cargo test -p ferraid-sim --test crash_recovery_sweep`, ~1-2 s, 4 pass /
1 ignored) and the exhaustive variant (append `-- --ignored`) are the
regression gate for any write-path ordering change.

## 4. Common root causes seen before

Real bugs this harness has caught. Check these before inventing a new theory.

| Symptom pattern | Root cause | Where the fix lives now |
|---|---|---|
| Parity write-hole rows after a fail/rebuild phase; stale parity only in regions behind the rebuild cursor | Delta (RMW) writes skipped the rebuilding PARITY member, so already-rebuilt regions went stale | `Member::writable()` in `crates/ferraid-common/src/array.rs`: `Failed` takes no writes, `Rebuilding` DOES. Asymmetry is deliberate — writes to a rebuilding DATA vdev are rejected (RMW old-data from an unfilled spare poisons shared parity). Do not "unify" the two cases. See `docs/06-footguns-and-future-work.md` §2 "Rebuilding asymmetry" |
| Daemon-side stall when in-flight ops exceed ring capacity (conformance tier, not sim) | Slot exhaustion under backpressure in the io_uring reactor | Deferred-queue backpressure in `crates/ferraidd/src/coordinator_spike.rs` (`fn pump`: requests beyond the slot table wait in `deferred` and drain as completions free slots); the lesson is baked into the real coordinator (`crates/ferraidd/src/coordinator.rs`, executor + inflight counter). See `docs/03-libublk-and-io.md` §6. Sim analog: a `Stalled` outcome where every task waits on a resource nothing will free |

## 5. SimDev physics cheat sheet

You will need these constantly while reasoning about an oracle verdict. Source
of truth: `crates/ferraid-sim/src/dev.rs` (each rule is pinned by a unit test
there); full prose in `docs/05-simulation-and-testing.md` §2.

| Physics | Rule |
|---|---|
| Ack ≠ durable | `write_at` completion = accepted into the volatile cache only. Each 512-byte sector gets a fresh `ack_seq` |
| Flush watermark at ISSUE | `flush()` captures `next_ack_seq` before its first await; on completion it destages only sectors with `ack_seq < watermark`. Writes acked after the flush was issued are NOT covered |
| `power_cut()` | `drop_on_flush` sectors always lost; every other volatile sector survives by an independent per-sector 50/50 coin from the device RNG; cache cleared. Tears at 512-byte `atomic_unit` — torn writes emerge naturally |
| `power_cut_deterministic(keep)` | Same, but `keep(sector)` decides — use to pin exact tear patterns in targeted tests |
| `process_kill()` | No-op on the device: the drive cache OUTLIVES the daemon. Pair with `SimExecutor::clear_tasks()` (drops in-flight futures) |
| `DropWrite` fault | The lying cache: write acks OK, flush reports OK, data is never durable and always lost on power cut |
| `spontaneous_destage()` | Drive drains on its own: each non-`drop_on_flush` cached sector becomes durable by an independent per-sector 50/50 coin (a random subset, expected half) with NO flush — an unflushed write may legally survive |
| Reads | Volatile cache overlays durable (cache wins); absent sectors read as zeros |
| `corrupt_durable(off, len, rng)` | Oracle backdoor: flips one bit per byte in the durable image, records the range in the ledger |
| `durable_snapshot()` | Ground truth after a crash — what the audits compare against |

## 6. Is the ORACLE wrong or is the CODE wrong?

The harness is code too. Before "fixing" the core, run this checklist:

- [ ] **Does the claimed-lost lane really satisfy `committed()`?** Read
      `fuzz.rs::committed`: a lane is committed iff its `Acked` event precedes
      a `FlushIssued { vdev }` ON THE SAME VDEV whose matching
      `FlushDone { fid }` also appears in the PRE-CRASH event log. A completed
      flush on a different vdev commits nothing. (The sweep's `committed_ops`
      additionally treats a completed `settle` as committing everything.)
- [ ] **Is the assertion stronger than the block contract?** Legal post-crash
      state is per-512-byte-SECTOR `{baseline, payload}` — never per-lane.
      Historical example: the sweep's durability oracle checks per-sector
      legality precisely because a whole-lane assertion is false — an
      acked-but-unflushed write legally tears at sector granularity (see the
      comment above the per-sector loop in
      `crates/ferraid-sim/tests/crash_recovery_sweep.rs::audit_durability`).
- [ ] **Did a harness change break lanes-once-per-epoch?** If any lane can be
      written twice within one epoch, the legal set is no longer
      `{baseline, payload}` and "third value" verdicts are meaningless. Bump
      `h.epoch` on any writing phase you add.
- [ ] **Is `audit_durable` running on unsettled state?** It is valid ONLY
      after a completed `settle()`/recovery ("Call only when settled" in
      `fuzz.rs`) — acked-but-unflushed data legitimately fails a durable audit.
- [ ] **Cache view vs platter view confused?** `verify_shadow` reads through
      the core (sees the volatile cache); `audit_durable` reads
      `durable_snapshot()` (platter only). Disagreement between them usually
      means an ack-vs-durable mix-up in your reasoning, not a bug.
- [ ] **Does your physics assumption have a `dev.rs` self-test?** If your
      mental model contradicts a pinned test
      (e.g. `flush_covers_only_pre_issue_acks`), the model is wrong.

If the verdict is "oracle wrong": fix the oracle, then prove the harness can
still catch real bugs — run `just fuzz-canary` (compiles a deliberate
write-hole bug via the `canary-skip-intent` feature; the test REQUIRES the
fuzzer to find a failure within 200 seeds). A green canary after an oracle
change is mandatory.

## After the fix

1. `just fuzz-repro 0xSEED` — original seed green (with the original config).
2. `just fuzz --iters 500` — fresh seeds green (schedule changed with your code).
3. `cargo test` from the repo root — full host suite (ferraid-common +
   ferraid-sim; ~5 s warm).
4. Write-path or ordering change? Also run the exhaustive sweep:
   `cargo test -p ferraid-sim --test crash_recovery_sweep -- --ignored`.
5. Delete scratch tests and instrumentation, then run the ferraid-validate
   skill for the full validation ladder (VM + conformance tiers).
