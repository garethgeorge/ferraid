# Simulation and testing

Engineer-facing. How to **run and validate the entire test surface**, and how to
**extend the simulation / fuzz framework**. Code anchors:
`crates/ferraid-sim/src/{seed.rs,exec.rs,dev.rs,fuzz.rs,bin/ferraid-fuzz.rs}`,
`crates/ferraid-sim/tests/*`, `crates/ferraid-test/{src,tests}/*`, `justfile`.
(The original PLAN.md — removed, in git history — is background only.)

The strategy has two layers. **Sim** (`ferraid-sim`, host-native, no root) runs
the real `ferraid-common` core against an in-memory mock disk with exact
crash/tear physics under a deterministic executor — bit-reproducible from one
seed, so any failure replays. **Conformance** (`ferraid-test`, Linux VM + root)
runs the real daemon over real ublk/device-mapper devices. Sim proves the
*algebra* of crash recovery; conformance proves the *plumbing*.

---

## 1. Determinism model

Everything in `ferraid-sim` is a pure function of one `master: u64`. Replaying a
seed reproduces the identical schedule, the identical per-sector tear pattern,
the identical durable image — byte for byte. That is the whole point: a fuzz
failure is a seed, and a seed is a repro.

### Seed → labeled substreams (`seed.rs`)

```
substream(master: u64, label: &str) -> ChaCha8Rng
    h     = fnv1a(label)                     // 64-bit, dependency-free
    state = master ^ h
    for lane i in 0..4:  state = splitmix64(state ^ i*(h|1)); seed[i*8..] = state
    ChaCha8Rng::from_seed(seed)              // 256-bit seed
```

Guarantees (asserted in `seed.rs` tests): `substream(m,l)` is a pure function of
`(m,l)`; distinct labels **and** distinct masters give unrelated streams; and —
critically — **introducing a new label anywhere never perturbs the streams
existing labels already produce.** That last property is why you can add a new
consumer (a new device, a new phase) without invalidating every existing repro.

Labels seen in-tree: `executor.scheduler`, `geometry`, `phases`, `lanes-{epoch}`,
`pay-{epoch}-{k}`, `data{i}`, `parity{j}`, `corrupt-{n}`,
`spare-{n}`. Each device owns its own stream, so its power-cut coin flips are
deterministic and independent of scheduling. (There is no `ssd-intent` device
since M2: each intent log is a `WindowedDev` tail view of its parity disk's
own `SimDev`, so a power cut tears parity data and its own log together —
production-faithful.)

### The ChaCha8Rng-only rule

`SmallRng` is **banned** in `ferraid-sim` (`lib.rs` module docs). `SmallRng`'s
algorithm/seeding is not a stability contract across `rand` versions;
`ChaCha8Rng::from_seed` is. Every random draw in the sim flows from a master seed
through a labeled `ChaCha8Rng`. (Note: `ferraid-test/src/workload.rs` *does* use
`SmallRng` — that is host conformance, not the deterministic sim, and it only
needs run-local reproducibility, not cross-version stability.)

### Core-crate constraints that make simulation possible

These are **hard rules for all future `ferraid-common` code**. Break one and the
sim silently stops being able to replay, or stops modeling reality.

| Rule | Why it exists |
|---|---|
| **No thread spawn / no thread pools** | The `SimExecutor` is the *only* scheduler. A real thread runs outside the step counter, so its interleaving is neither reproducible nor a valid crash coordinate. |
| **No wall clock** | Time-based branches diverge on replay. Latency/reordering is modeled by `DelaySteps` (logical polls), never real time. Wall clock lives *only* in the fuzz **bin** (seed entropy) and in host conformance. |
| **No OS entropy** | The master seed is the sole randomness source; anything else is unreproducible. |
| **No HashMap iteration order dependence** | `HashMap` iteration order is randomized per process. Any logic that iterates a map and *acts on the order* replays differently. The sim uses `BTreeMap` everywhere order matters (executor task set, fault plan, durable/volatile images). |
| **No Drop side effects** | A crash is modeled by *dropping* in-flight futures (`clear_tasks`). If `Drop` performed IO or mutated durable state, an abandoned op would leave effects a real power cut never would. |
| **Resumable step functions** | `recover` / `scrub_step` / `rebuild_step` must make bounded progress per call and **converge even if interrupted and restarted** (idempotence). Proven by `crash_during_recovery_is_idempotent`. |

The SimDev-side corollary of "no Drop side effects": **never hold a `RefCell`
borrow across an `await`** (`dev.rs` module docs). Every device method is split
into a synchronous *issue* phase and a synchronous *completion* phase around its
await points, so a future dropped at any `await` leaves state consistent.

---

## 2. SimDev physics (`dev.rs`)

`SimDev` models a real drive's volatile write cache exactly, so the oracle can
reason about which writes survive a crash. It is a cheap-clone handle
(`Rc<RefCell<State>>`); many tasks share one device.

- **Durable image** (`BTreeMap<sector, bytes>`): what is truly on the platter;
  survives power loss. Absent sector reads as zeros.
- **Volatile cache** (`BTreeMap<sector, VolatileSector>`): acked-but-not-durable
  sectors, each tagged with a monotonic `ack_seq`; latest write wins per sector.
- **`atomic_unit`** (default `512`, `DEFAULT_ATOMIC_UNIT`): the tear granularity
  **and** the required IO alignment (`io_align`). Writes split into units of this
  size; a power cut keeps or drops each unit independently.

### Ack and durability semantics

- `write_at` completion == **accepted into the cache, not durable**. Each written
  sector gets a fresh `ack_seq`.
- `read_at` overlays durable with the cache (**cache wins**); absent = zeros.
- `flush` captures a **watermark = `next_ack_seq` at the moment the flush is
  *issued*** (before its first await). On completion it moves to durable exactly
  the volatile sectors with `ack_seq < watermark` (and not `drop_on_flush`).
  Sectors acked *after* the flush was issued are explicitly **not** covered — the
  kernel block-layer contract. (`flush_covers_only_pre_issue_acks`.)

### Crash / cache dynamics

| Call | Effect |
|---|---|
| `power_cut()` | `drop_on_flush` sectors always lost; every other volatile sector survives to durable or vanishes by an **independent per-sector 50/50 coin** from the device RNG; cache cleared. Torn multi-sector writes emerge naturally. |
| `power_cut_deterministic(keep)` | Same, but `keep(sector)` decides survival — for targeted tests (e.g. keep-none proves a flush landed). |
| `process_kill()` | **No-op on device state** — the drive's cache outlives the daemon. The harness drops in-flight futures separately via `SimExecutor::clear_tasks`. |
| `spontaneous_destage()` | Drive draining on its own: move a random (0.5) subset of non-`drop_on_flush` volatile sectors to durable. Models an un-flushed write becoming durable anyway. |

### Fault plan (`push_fault` / `set_fault_all`)

Per-`OpKind` (`Read`/`Write`/`Flush`) schedule: a FIFO queue of one-shot faults
(`push_fault`) plus an optional sticky "all" fault applied after the queue drains
(`set_fault_all`). `take(kind)` pops queued-first, else the sticky.

| `FaultAction` | Behavior |
|---|---|
| `ErrIo { transient }` | Return `DevError::Io{errno: EIO(5), transient}` instead of performing the op. |
| `SilentCorruptRead` | Return correct-length but one-bit-flipped data; **durable image untouched** (models silent read-path corruption). |
| `DropWrite` | Accept into cache but mark `drop_on_flush`: never made durable, lost on power cut, **even though `write` and `flush` report success** — the lying write cache. (`drop_write_is_lost_despite_flush`.) |
| `DelaySteps(n)` | Keep the op's future pending for `n` *extra* polls (beyond the 1 baseline `yield_now`) before completing normally — latency / reordering pressure. |

### Corruption ledger & backdoors (oracle-only)

- `corrupt_durable(off, len, rng)`: flip a random bit per byte across the range,
  materializing absent sectors, and record `CorruptionRecord{off,len}` in the
  **ledger**. "Step-free": names only bytes, not any executor step.
- `durable_snapshot() -> Vec<u8>`: full durable image, zero-filled for absent
  sectors — the ground truth the oracle compares against after a crash.
- `kill()` / `is_dead()`: mark the device permanently `Dead`.
- `replace(new_len)`: swap in a fresh zeroed disk; durable/volatile/dead reset,
  **ledger preserved**.
- `ledger()`, `atomic_unit()`, `volatile_sector_count()`: inspection.

### Real drive → SimDev mechanism

| Real-drive behavior | SimDev mechanism |
|---|---|
| Volatile write cache (ack ≠ durable) | `volatile` map; `write_at` completion = accepted |
| FLUSH/FUA barrier semantics | `flush()` watermark-captured-at-issue |
| Torn write across sectors on power loss | `power_cut` per-sector 50/50 coin over `atomic_unit` |
| Broken cache that ignores flush | `DropWrite` → `drop_on_flush` |
| Background destage to platter | `spontaneous_destage()` |
| Silent read-path corruption | `SilentCorruptRead` |
| Bit rot on the platter | `corrupt_durable` (+ ledger) |
| Transient / hard IO error | `ErrIo { transient }` |
| Latency, request reordering | `DelaySteps(n)` |
| Dead drive | `kill()` → `DevError::Dead` |
| Drive swap for rebuild | `replace(new_len)` |
| Power cut | `power_cut` / `power_cut_deterministic` |
| Daemon `kill -9` (cache survives) | `process_kill()` (no-op) + `clear_tasks` |

---

## 3. SimExecutor (`exec.rs`)

A single-threaded deterministic executor that runs **exactly one poll per
`step()`** and picks *which* runnable task to poll with a seeded RNG.

- **Seeded random task-pick.** `step()` collects runnable tasks in sorted
  `TaskId` order (`BTreeMap`), then `rng.random_range(0..n)` chooses one. This
  random pick is what **actively explores interleavings**: same seed → identical
  schedule; different seed → different ordering of concurrent device ops.
  (`interleaving_is_seed_deterministic`.)
- **Step counter = the crash-point coordinate.** `step` increments on every poll
  (an `Idle` step does *not* advance it). To crash at point `k`, run exactly `k`
  steps then cut power — sweep `k` across the whole run to hit every mid-flight
  window. `step_count()` reads it.
- **`run_until(pred, budget) -> RunOutcome`.** Checks `pred` before each step;
  distinguishes `PredicateMet`, `Stalled` (ran out of runnable work), and
  `BudgetExceeded`. The budget is the termination guard for recovery loops
  (`RECOVERY_BUDGET = 500_000` in the sweep; `10_000_000` in the fuzz `drive`).
  `run_until_stalled()` steps until nothing is runnable.
- **`clear_tasks()` = the crash primitive.** Drops every task future without
  completing it — models a process kill / power cut where in-flight ops simply
  vanish. Paired with `power_cut()` on the devices, it is the sim's crash.
- **`yield_now()` = the await-point primitive.** Pending exactly once (wakes
  itself), then Ready. Every `SimDev` op awaits it at least once, so **every op
  has ≥1 interruptible point** — that is what makes crash sweeps and interleaving
  exploration meaningful.

---

## 4. The fuzz harness (`fuzz.rs`)

`fuzz_one(seed, cfg) -> Result<FuzzSummary, Failure>` runs one full array
lifetime: random geometry, then a sequence of adversarial phases, each of which
re-verifies the whole array against a shadow model, ending in a settle + total
audit. A `Failure` carries the seed and a context string (`Display` prints
`FERRAID_FUZZ_SEED=0x…`).

### Phase structure

`phases` (`substream "phases"`) picks each phase from `0..5`:

| Phase | What it does | Oracle at its boundary |
|---|---|---|
| **workload** | writes all lanes + `settle()` | shadow read-back + full durable audit |
| **crash** | 2 writer tasks (flush every 3rd write), power-cut all devices at a random step, reopen + `recover()` | committed-set oracle + per-sector legality + write-hole audit |
| **corrupt** | settle, `corrupt_durable` a range on one PARITY disk, then `scrub_step` to done | `repaired_parity >= 1`, post-scrub parity audit green, data-disk snapshots byte-identical across the scrub |
| **fail/rebuild** | `kill` + `fail_disk` a member, verify degraded reads, `replace_disk` + `rebuild_step` to done | shadow read-back + durable audit |
| **fault** | arm a device fault on one member (weighted: transient `ErrIo` w3, fatal `ErrIo` w2, `DropWrite` w2, `DelaySteps` w3), then run the crash workload (clearing the fault before reopen) | same crash oracle; `DropWrite` demotes the committed half to per-sector legality only |

`fault` is the `_ =>` arm (`0`..`3` are matched explicitly), so all five phases
draw **1/5** each. After every phase: `verify_shadow`. After all phases: final
`settle()` + `audit_durable`.

The **fault** phase closes the gap where the `dev.rs` fault primitives
(`ErrIo{transient}`, `DropWrite`, `DelaySteps`) were self-tested but never
injected through `ArrayCore` end-to-end. All faults are *resolved by a crash +
recovery* rather than a clean settle: a mid-stripe write error still leaves the
region durably marked dirty (the mark precedes every data/parity write), so
recovery recomputes it — the same machinery a plain power cut relies on. Two
victim guards: a **fatal** `ErrIo` never targets the *sole* parity (failing it
leaves later writes unmarked, unrecoverable on reopen) — parity victims need
`n_parity >= 2`; **`DropWrite`** only targets a *data* disk (a parity disk also
hosts that disk's intent log, and a lying cache there would drop the dirty-bit
write itself, which no journal can defend). Reopen builds a fresh `ArrayCore`,
so a fatally-failed member's in-memory `Failed` state resets and the phase
composes into later phases healthy, exactly like **crash**.

### Lanes-once-per-epoch discipline (and why)

An **epoch** ends at every `settle` or recovery. A lane (a unique `(vdev, off)`
target, `plan_lanes`) is written **at most once per epoch**. This bounds the
post-crash legal-state set: for each 512-byte sector of a lane the only legal
durable outcomes are `{baseline, payload}` — the old value or the new one, never
a third. That is exactly what makes the crash oracle decidable. After recovery
the harness **adopts** whichever legal outcome materialized into the shadow and
moves on. (No overwrite-within-epoch ⇒ no ambiguous "which write won".)

### The committed-set oracle (`committed`)

A lane is **committed** iff it was `Acked` before a `FlushIssued{vdev}` whose
matching `FlushDone{fid}` also appears in the pre-crash log, on the same vdev
(flush-issued watermark + completion). After `recover()`:

- **committed** lanes must read back **exactly** the payload;
- **uncommitted** lanes: each 512-byte sector must be **payload or baseline**
  (per-sector tear legality) — anything else is "a third value" and fails.

Then the harness adopts the materialized bytes into the shadow, runs a
post-crash `settle`, and audits: **recovery must have closed every write hole**.

### Audits

| Audit | Checks |
|---|---|
| `verify_shadow` | Full read-back of every vdev *through the core* equals the shadow model. |
| `audit_durable` | `data ⊕ parity` is a valid `ParityCode` codeword at every granule position (no write hole). Call **only when settled**. |

Note: the blocksum half of `audit_durable` was removed with the blocksum
store, and M2 moved the intent logs onto the parity-disk tails (changing
device wiring and stream consumption); the oracle/harness was re-baselined
each time, so pre-M2 repro seeds are not comparable to current ones.

### Geometry randomization (`pick_geometry`)

| Field | Range |
|---|---|
| `granule` | `{8 KiB, 16 KiB}` |
| `n_data` | `2..=4` |
| `n_parity` | `1..=2` |
| per data-disk length | `(gc-1)*granule + tail`, `gc ∈ 3..=6`; 40% chance of a ragged 512-aligned `tail` (exercises zero-extension), else full granule |
| `region` | `granule * 4` |

### Configs

| Config | phases | lanes/epoch | adversarial (bigger + more cuts) |
|---|---|---|---|
| `small()` | 4 | 10 | no |
| `default_cfg()` | 8 | 16 | no |
| `adversarial()` | 14 | 24 | yes (crash `cut ∈ 1..4000` vs `1..1500`) |

### The canaries — proving falsifiability

A green fuzzer that cannot fail is worthless. The `canary-skip-intent` cargo
feature compiles a **deliberate bug** into `ferraid-common`
(`array.rs::write`): it **skips `intent.mark_dirty(regions)` before writing
data/parity**, opening the write hole recovery relies on. With that bug in,
`fuzz_canary::canary_write_hole_is_caught` requires `fuzz_one` to find a failure
within 200 seeds — else it panics ("unfalsifiable"). Run via `just fuzz-canary`
(builds `--features canary-skip-intent`); it is **compiled out of the normal
host suite** (`#![cfg(feature = "canary-skip-intent")]`). This is the "test the
tester" keystone: it proves the audits above actually catch an opened hole.

A second canary, `canary-ignore-write-error`, proves the **fault phase** is
falsifiable — a phase that injects faults but whose oracle cannot catch a bug
those faults expose would be worthless. It makes `array.rs::write` **swallow a
failed data write** (treat it as acked). That bug is invisible to every
crash-only phase: a data write only errors when a fault is armed, and only the
fault phase arms faults. So only the fault phase reaches it — with a transient
write EIO on a data disk the harness records the lane as committed while the
data never lands, and the committed-set oracle fires `committed lane … lost`.
`fuzz_canary_write::canary_swallowed_write_error_is_caught` requires a failure
within 400 seeds. Run via `just fuzz-canary-write`
(`--features canary-ignore-write-error`, also `#![cfg]`d out of the host
suite).

### Runner CLI (`bin/ferraid-fuzz.rs`, via `just fuzz`)

| Flag | Meaning |
|---|---|
| `--seed 0xHEX` | Base seed. **Omitted ⇒ wall-clock-nanosecond entropy** (fresh every run). |
| `--iters N` | Iterations (default `200`). Per-iter seed `= base + i·0x9E37…7C15`. |
| `--config small\|default\|adversarial` | Default `default`. |

On the first failure it prints the `Failure` and `repro: just fuzz-repro
0xSEED`, then exits 1. Wall-clock and OS entropy live **only here**, never in
`fuzz_one`.

**Footgun:** the fuzz bin uses wall-clock entropy unless `--seed` is pinned. A
"passing" un-seeded run tells you nothing reproducible; always record the seed
(or pin it) when you want to re-run the exact same seeds.

### Known harness limitations

- **No overwrites within an epoch** (lanes are one-shot per epoch) — the
  many-writers-to-one-sector race is out of scope by construction.
- **No schedule minimization / ddmin.** There is no delta-debugger; the **seed is
  the repro token** (`just fuzz-repro SEED` runs it as `--iters 1`). Shrinking a
  failing schedule is manual.
- **No `cargo-fuzz` / structured parser targets yet** — this is a host-native
  seed-iterating runner, not a coverage-guided libFuzzer target.

---

## 5. Complete test inventory + validation walkthrough

Four tiers. The **host** tier is the everyday gate (no VM, no root). The rest
need the Lima VM `ferraid` (ublk_drv) and, for conformance, root.

### Tier: host — `cargo test` / `just host-test`

`default-members` is `ferraid-common + ferraid-sim`, so bare `cargo test` on the
host builds and runs exactly these (macOS/Linux, no root). ~5 s wall on a warm
build; each suite runs in well under a second.

| File / suite | What it proves | Command | Expect |
|---|---|---|---|
| `dev.rs` unit tests (×12) | SimDev physics self-tests: ack/flush watermark, torn writes, DropWrite, spontaneous destage, silent corruption, ledger, delay, `BlockDev` contract, determinism | `cargo test -p ferraid-sim dev::` | all pass, <1 s |
| `exec.rs` unit tests (×4) | seed-deterministic interleaving, budget/stall reporting, `clear_tasks` | `cargo test -p ferraid-sim exec::` | pass |
| `seed.rs` unit tests (×2) | substream purity + non-perturbation | `cargo test -p ferraid-sim seed::` | pass |
| `tests/array_consistency.rs` (×3) | M4: concurrent RS-3p2 / XOR-2p1 workload → parity consistent; same seed byte-identical | `cargo test -p ferraid-sim --test array_consistency` | pass |
| `tests/intent_persistence.rs` (×8) | Intent log durability; completed mark survives keep-none cut; concurrent same-region marks all durable (64 seeds); crash-mid-clear never corrupt; a windowed tail log survives a power cut of its underlying disk (`windowed_tail_log_survives_underlying_power_cut`) | `cargo test -p ferraid-sim --test intent_persistence` | pass |
| `tests/intent_per_disk.rs` (×5) | M2 per-disk intent semantics: dwell-based `clear_idle` (clears idle, skips post-flush writers); a Failed parity's log is skipped and its replacement starts all-dirty; zero writable parity ⇒ writes proceed unmarked; crash mid-rebuild with an all-dirty log recovers | `cargo test -p ferraid-sim --test intent_per_disk` | pass |
| `tests/crash_recovery_sweep.rs` (sampled) | M5 signature: `crash_sweep_xor_sampled` (k+=7), `crash_sweep_rs_3p2_sampled` (k+=13), `crash_during_recovery_is_idempotent`, `crash_after_settle_is_clean` | `cargo test -p ferraid-sim --test crash_recovery_sweep` | pass, ~1 s |
| ↳ exhaustive variant | `crash_sweep_xor_exhaustive` cuts at **every** step `0..=total` | `cargo test -p ferraid-sim --test crash_recovery_sweep -- --ignored` | pass, slower |
| `tests/degraded_rebuild.rs` (×4) | M7: degraded reads reconstruct ≤P failures; >P fails cleanly (never wrong data); rebuild data + parity disks | `cargo test -p ferraid-sim --test degraded_rebuild` | pass |
| `tests/scrub_consistency.rs` (×4) | UNRAID-style scrub: parity corruption repaired (`repaired_parity`, data untouched); data corruption ADOPTED into parity (pins the trust-model policy); resumable steps ≡ one pass; refuses degraded arrays | `cargo test -p ferraid-sim --test scrub_consistency` | pass |
| `tests/fuzz_smoke.rs` (×1) | 8 small-config seeds pass **and** every phase kind ran ≥1× | `cargo test -p ferraid-sim --test fuzz_smoke` | pass |
| `tests/fuzz_canary.rs` | **Not built** without the feature (`#![cfg]`d out) | see `just fuzz-canary` below | n/a in host-test |

`cargo test` also compiles and runs `ferraid-common`'s own unit tests (it is a
default member).

### Tier: VM — `just test`, `just ci`

Run inside the Lima VM (Linux 6.x + ublk_drv). These build the **whole
workspace** including `ferraidd` (Linux-only ublk) and `ferraid-test`'s library.
`#[ignore]`d conformance tests are **skipped** here (no root, and ignored).

| Recipe | Expands to | Proves |
|---|---|---|
| `just test` | `cargo test --workspace` (in VM) | whole workspace compiles + all non-ignored tests pass |
| `just ci` | `fmt --check` → `build --workspace` → `test --workspace` → `clippy --workspace -- -D warnings` | the merge gate: format, build, test, lint-clean |

### Tier: VM + root conformance — `just conformance [filter]`

Expands to `sudo -E cargo test -p ferraid-test -- --ignored [filter]`. **Requires
the Lima VM `ferraid` to be started** (`just vm-start`) and root for ublk. The
filter is a libtest **test-name substring**; with no filter the whole `--ignored`
set runs. The recipe does **not** pass `--test-threads=1` — tests are written for
the default parallel harness (kernel-allocated `/dev/ublkbN` ids, process-unique
dm/loop names, RAII teardown), so parallelism is safe.

| Suite (file) | Run | Tests / purpose |
|---|---|---|
| ramdisk (`ramdisk_conformance.rs`) | `just conformance` | `conformance_ext4_default`, `conformance_xfs_default` (512 MB, XFS needs >300 MB), `conformance_ext4_large_files`: ramdisk-backed ublk → mkfs → randomized workload → SHA-256 verify. *(Names lack "ramdisk"; run the whole set or filter `conformance_`.)* |
| passthrough (`passthrough_conformance.rs`) | `just conformance passthrough` | `passthrough_ext4_default`, `passthrough_xfs_default`, `passthrough_ext4_buffered` (page-cache path), `passthrough_durability_smoke` (raw marker → sync → marker present in backing **file**: proves 1:1 + FLUSH→fdatasync) |
| array (`array_conformance.rs`) | `just conformance array` | `array_xfs_multidev` (concurrent 2-vdev workload), `array_restart_reverify` (first start performs the initial parity sync — `was_clean == false`; clean stop → SECOND start recovers clean, re-verify), `array_eject_readable` (ejected data disk mounts as plain XFS), `array_unclean_restart_recovers` (spawns real `ferraidd`, `kill -9`, in-process restart must report non-clean + `recovered_regions>0` + marker survives), replace/reattach contract tests (healthy-member + concurrent + foreign-anchor rejections with zero-side-effect oracles; reattach happy path), `array_kill9_mid_*_rebuild_*` (ReplacementMeta crash-visibility for parity; the failed-data restart trap pinned), missing-member assembly (`array_missing_ok_member_rejected`, `array_missing_failed_parity_standin` — drives `make_standin`) |
| degraded_scrub (`degraded_scrub_conformance.rs`) | `just conformance degraded_scrub` | `degraded_scrub_read_and_rebuild` (M7: fail disk, reconstruct, replace+rebuild, scrub consistent), `degraded_scrub_adopts_backing_corruption` (corrupt a backing file behind ferraid → scrub ADOPTS the corruption: `repaired_parity>=1`, garbage bytes served, second scrub clean — pins the no-hashes trust model) |
| pool CLI (`pool_cli_conformance.rs`) | `just conformance pool_cli` | `pool_cli_end_to_end` (M4): drives the real `ferraidd` binary through `create`/offline `status` scan/`start` (child daemon, conventional socket resolved by name)/`status <pool>`/RPC `fail` (by name AND GUID prefix)/`replace`/`reattach`/`add` refused while running/`stop`, with a raw-marker data oracle across the post-add resync; `remove_end_to_end` (both remove branches + the ok-data refusal); `add_custom_socket_guard`; `double_start_refused` |

### Tier: nightly — faults, fuzz, soak, canary

| Recipe | Expands to | Notes |
|---|---|---|
| `just conformance-faults` | `sudo -E cargo test -p ferraid-test -- --ignored dm_` | dm-flakey / dm-dust fault injection; **timing-dependent**. `dm_flakey_transient_eio`, `dm_dust_silent_bad_sectors`, `dm_fallback_random_corruption_scrub`, `dm_error_runtime_failure_persisted_then_reattached` (runtime failure → tick-reconciler persistence across restart → reattach). |
| ↳ soak fuzzer (`dm_soak_conformance.rs`) | same tier | `dm_soak_random_walk`: seeded random walk of safe ops (scrub/fail/replace/reattach/dm-error+heal/kill-9/stop-start/add-remove) against a real daemon with CONTINUOUS O_DIRECT IO; flush-watermark shadow oracle + scrub-repairs-zero write-hole detector. `FERRAID_SOAK_SECS`/`_OPS`/`_SEED` knobs; seed + op trace printed for diagnosis (kernel timing is not replayable). Found the volatile-cache flush bug on its first run. |
| ↳ lifecycle (`dm_lifecycle_conformance.rs`) | same tier | `dm_mounted_xfs_daemon_crash_story` (docs/06 §1 operator story: dead mount → umount → restart → remount → full re-verify), `dm_kill9_during_initial_recovery` (+ stop-during-recovery leg), `dm_clear_idle_ticker` (tick+dwell clears dirty regions; post-idle kill -9 recovers ~0 regions — wall-clock wiring the sim cannot reach). |
| ↳ dm-dust SKIP | | `dm_dust_silent_bad_sectors` prints `SKIP` and returns Ok when the **dm-dust module is absent** (`modprobe dm-dust` fails / target not in `dmsetup targets` — e.g. Lima 6.8 arm64 generic). The bad-sector contract is then carried by `dm_fallback_random_corruption_scrub`. |
| `just fuzz [args]` | `cargo run --release -p ferraid-sim --bin ferraid-fuzz -- [args]` | host-native; default 200 iters / `default` config. |
| `just fuzz-repro SEED` | `… --seed SEED --iters 1` | replay one failing seed. |
| `just soak [iters=50000]` | `… --config adversarial --iters 50000` | long adversarial run. |
| `just fuzz-canary` | `cargo test -p ferraid-sim --release --features canary-skip-intent --test fuzz_canary` | proves the fuzzer catches an opened write hole. |
| `just fuzz-canary-write` | `cargo test -p ferraid-sim --release --features canary-ignore-write-error --test fuzz_canary_write` | proves the fault phase catches a swallowed write error. |

### Full validation from scratch

Copy-pasteable. Host recipes run locally; `test`/`ci`/`conformance*` run inside
the VM. Times are **rough, machine-dependent** (measured host times below are
from an Apple-silicon dev box; VM/conformance are order-of-magnitude estimates).

```sh
just vm-start                       # boot the Lima 'ferraid' VM (ublk_drv). once. ~30-60s first boot
just host-test                      # host: ferraid-common + ferraid-sim.        ~5s (warm build)
just ci                             # VM: fmt + build + test --workspace + clippy. ~1-3 min
just conformance                    # VM+root: ramdisk suite.                     ~1-2 min
just conformance passthrough        # VM+root.                                    ~1-2 min
just conformance array              # VM+root (incl. real-daemon kill -9 test).   ~1-2 min
just conformance degraded_scrub     # VM+root (rebuild + scrub).                  ~1-3 min
just conformance-faults             # VM+root nightly; dm faults, timing-dep.     ~1-3 min
just fuzz --iters 200               # host fuzz, default config.                  ~1s run (+~2.5s build)
just fuzz-canary                    # host: proves the fuzzer is falsifiable.     ~seconds
# optional deep soak:
just soak                           # host: 50000 adversarial iters.             ~4 min
```

Measured host anchors (warm builds, this repo): `just host-test` ≈ 5 s; `fuzz
--iters 200` default ≈ 1 s of fuzzing; `soak` (50 000 adversarial) ≈ 4 min. VM
`ci`/`conformance` times depend on the VM and are dominated by ublk bring-up +
`mkfs.xfs` on the larger disks.

**Footguns for the runs above:**

- **`/var/tmp`, not `/tmp`.** All backing files (`device.rs`, `array_rig.rs`,
  `dm_faults_conformance.rs`) live under `/var/tmp` — a real on-disk fs — via the
  `ferraid_test::scratch_base()` helper (override the base with
  `FERRAID_TEST_TMPDIR`, but only to another real-disk fs). `/tmp`
  is tmpfs, and **`O_DIRECT` fails on tmpfs**, breaking ublk backing IO.
- **Leaked ublk/dm/loop devices break later runs.** Every provider/rig uses RAII
  guards (`ArrayHandle::{stop,drop}`, `MountGuard`, `LoopDev`, `DmDevice`) that
  tear down on *every* path including panic, and declare them so the array drops
  its `/dev/mapper` fd **first**. A leaked target survives into the next run and
  fails it.
- **`kill -9` of the daemon leaves orphaned ublk devices** momentarily. There is
  no `UBLK_F_USER_RECOVERY`, so the kernel auto-deletes a vdev when its server
  dies; `array_unclean_restart_recovers` explicitly `wait_devices_gone(...)`
  before restarting. If a run dies uncleanly, confirm `/dev/ublkb*` are gone
  before retrying.
- **XFS needs >300 MB.** Suites that `mkfs.xfs` size disks ≥400–512 MB
  accordingly; shrinking them makes `mkfs.xfs` fail.

---

## 6. Extending the framework

### Add a new fault type

1. Add a variant to `FaultAction` (`dev.rs`).
2. Handle it in the op methods (`read_at`/`write_at`/`flush`) **within the
   synchronous issue/completion borrows** — never across `await`. Consume it via
   `faults.take(kind)` like the existing arms.
3. If it draws randomness, use `st.rng` (the device substream) so it stays
   reproducible.
4. Add a `dev.rs` self-test that pins the behavior (issue → cut → assert).

### Add a new fuzz phase

1. Write `fn my_phase(h: &mut Harness, …) -> Result<(), Failure>` using
   `h.drive(...)` to run futures on the executor and the `ensure!` macro to fail
   with the seed attached.
2. Register it in the `match phase_rng.random_range(0..N)` dispatch in
   `fuzz_one` (bump the range).
3. **Respect lanes-once-per-epoch**: bump `h.epoch` if you write, and only assert
   `{baseline, payload}` legality per sector unless you `settle` first.
4. Update the shadow (`h.shadow`) and `h.written` for anything you make durable,
   and end at a `verify_shadow`/`audit_durable` boundary.
5. Extend `fuzz_smoke` if the phase must be *proven to run*.

### Add a new invariant

Add it to `audit_durable` (durable parity truth, post-settle) or
`verify_shadow` (read-back through the core). Keep audits **pure over durable
snapshots** so they hold regardless of scheduling. Mirror it in
`crash_recovery_sweep.rs::audit` if it is a recovery invariant.

### The "test the tester" principle

Two mechanisms keep the harness honest, and any new invariant should extend
them:

- **SimDev self-tests** (`dev.rs` `#[cfg(test)]`): every physics rule the oracle
  relies on (torn writes, flush watermark, DropWrite, silent corruption,
  determinism) is pinned by a unit test. The oracle is only as trustworthy as
  these.
- **Canaries** (`canary-skip-intent`, `fuzz_canary`): a deliberately-broken core
  the fuzzer **must** catch. When you add an invariant strong enough to matter,
  add a canary feature that violates it and a test asserting the fuzzer fails —
  otherwise you cannot distinguish "invariant holds" from "audit is blind".
