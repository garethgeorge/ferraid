---
name: ferraid-core-change
description: "Use before and while modifying ferraid-common (the array core: write/read paths, recovery, scrub, rebuild, locks, parity, intent). Provides the invariant checklist, code conventions, sim-test template, and mandatory validation gates."
---

# Changing the ferraid array core (ferraid-common)

`crates/ferraid-common` is the correctness-critical crate: every line runs under
deterministic simulation, and several behaviors that look redundant or asymmetric
are load-bearing (fuzz-found). Jargon (granule, region, stripe lock, intent log,
settle, vdev) is defined in the glossary of the
`ferraid-onboarding` skill and in `docs/01-raid-scheme.md`.

## 1. Before you touch anything

1. Read `docs/01-raid-scheme.md` — the data model and correctness contracts (positional parity, granule/region units, the trust model (data disks are ground truth), the ack-vs-durability contract, the intent discipline). Note: docs occasionally cite `PLAN.md`/`DESIGN.md` (e.g. the `fast-ack` note in `docs/01-raid-scheme.md` section 4) — those files are removed; recover them with `git log --follow -- PLAN.md` from the repo root.
2. Read `docs/06-footguns-and-future-work.md` sections 2 ("Semantics and edge cases") and 4 ("Rules for future core code"). Items marked `[INVARIANT]` there will not always fail loudly if broken.
3. Internalize the write-path ordering contract (`crates/ferraid-common/src/array.rs::write`). Each step is ordered for a reason:

| # | Step | Why it must come exactly here |
|---|---|---|
| 1 | Take the stripe lock over the write's granule range | Serializes against writes to the same granules on ANY vdev (they share parity bytes) and against background steps (recovery/rebuild/scrub) over the same positions. Healthy-path reads are lock-free. |
| 2 | `mark_regions_dirty(regions)` — marks on EVERY writable parity member's own tail log, returning only when each mark is DURABLE on its own disk | Write-hole protection: if any data/parity byte could land before the dirty mark is durable, a crash there leaves an inconsistent stripe that recovery does not know to recompute. Failed members are skipped (their log died with them); zero writable parity ⇒ no marking (nothing to protect). |
| 3 | Read old data + old parity over the EXACT request range (zero-extended) | Needed for the RMW delta (`delta = old XOR new`). No granule-aligned expansion — parity is bytewise, so the write touches exactly its own byte range. Must happen under the lock, after the mark. |
| 4 | Write new data (exact range), then new parity (exact range) | Both may tear in a crash — that is legal precisely because step 2 already marked the region dirty. A data-write failure fails the request (nothing acked, old parity still consistent); a FATAL parity-write failure only degrades redundancy (member marked failed, write still succeeds), while a transient parity-write error fails the request — `is_fatal` decides, and the same split applies to the old-parity read in step 3. |
| 5 | Return = ack | Ack only after data AND all parity writes completed: an acked write must survive immediate whole-disk death. Durability is `flush`'s job, not ack's. |

## 2. Load-bearing invariants checklist

Re-verify each of these after your change (all in `crates/ferraid-common/` unless noted):

- [ ] **Intent mark is durable on every WRITABLE parity member's own log before any write lands** (`array.rs::mark_regions_dirty`, called by `write` step 2). This includes the concurrent-marker semantics in `intent.rs::mark_dirty`: a region's RAM bit is set only AFTER the flush that made it durable completes (`Clean -> MarkingInFlight -> DirtyDurable`); a concurrent marker of the same region must WAIT for the in-flight persist, never trust a premature RAM bit. Per-disk scope: a log speaks only for its own disk — never add cross-disk bitmap reconciliation.
- [ ] **Ack only after data AND parity writes complete** (`array.rs::write` steps 4-6).
- [ ] **Settle order** (`array.rs::settle`): flush every data disk and every parity disk FIRST; only then each writable member's log clears its own dirty bits and sets its clean-shutdown flag. A torn clear must only ever re-run recovery (the safe direction).
- [ ] **`clear_idle` ordering** (`array.rs::clear_idle`): flush data + parity FIRST, then re-check the region's write-idleness UNDER its stripe lock (a write that landed after the flush re-stamped it and must be skipped), then clear per-disk bits. Time is caller-injected ticks — no wall clock in the core. Pinned by `crates/ferraid-sim/tests/intent_per_disk.rs`.
- [ ] **Recovery never writes data disks and is idempotent** (`array.rs::recover`): data is ground truth; parity is recomputed to match it; a crash mid-recovery leaves regions dirty and the next recovery redoes them.
- [ ] **Rebuilding asymmetry** — do not unify. Now type-enforced by two distinct methods: a rebuilding DATA vdev rejects guest writes (`DataDiskManager::accepts_guest_writes()` == healthy — RMW old-data from an unfilled spare would fold garbage into shared parity, permanent damage); a rebuilding PARITY member keeps RECEIVING delta writes (`ParityDiskManager::accepts_writes()` == not-Failed — skipping them leaves regions behind the rebuild cursor permanently stale; sim-found). There is no shared `writable()` gate to collapse.
- [ ] **Scrub never writes data disks** (`array.rs::scrub_step`): its only repair is rewriting parity from data. `crates/ferraid-sim/tests/scrub_consistency.rs` pins BOTH directions — parity corruption is repaired, data corruption is adopted into parity. Any branch that writes a data disk needs attribution evidence the format no longer carries — don't add one.
- [ ] **Initial sync stays**: `create` marks ALL regions dirty and the first start's `recover()` builds parity. Never remove or "optimize away" the create-time all-dirty marking — without it, a degraded read of never-written space would reconstruct garbage.
- [ ] **Zero-extension convention is consistent** across the write path's old-data read (`ManagedDisk::read_zero_extended`), recovery's recompute, `reconstruct_missing`, and scrub: a data disk shorter than the offset contributes implicit zeros. The sim parity audits catch drift.

## 3. Code conventions in ferraid-common

| Rule | Detail / why |
|---|---|
| No `dyn Trait` | Core is generic over `T: BlockDev` and monomorphized. No trait objects, no `Box<dyn ...>` (see `AGENTS.md`). |
| `&self` + `RefCell`/`Cell` interior mutability | Everything runs cooperatively on one thread. **Never hold a `RefCell` borrow across an `.await`.** Audited exceptions: `ManagedDisk::dev` and `ParityDiskManager::intent` (`crates/ferraid-common/src/disk/`, marked `#[allow(clippy::await_holding_refcell_ref)]`) — sound only because the single `borrow_mut` on each (`replace_dev` / `replace_log`, via `ArrayCore::replace_disk`) is gated on the disk being `Failed`, when no IO path touches it. If you add a new path that mutably borrows either, you must re-prove this. NB: `ArrayCore` now holds `Vec<DataDiskManager>` + `Vec<ParityDiskManager>` (each parity manager owns its intent log); per-disk metrics live on `ManagedDisk` and are summed on demand by `stats()`. |
| No spawn / wall clock / OS entropy / HashMap-iteration-order dependence | The deterministic sim (`ferraid-sim`) is the only scheduler and randomness source; any of these makes seeds non-replayable. Express concurrency with `join!` / `FuturesUnordered`; use `BTreeMap` where order matters. See `docs/05-simulation-and-testing.md` section 1. |
| Long-running work = resumable step functions | `scrub_step(max_granules)` / `rebuild_step(max_granules)` / `recover_step(max_regions)` make bounded progress per call (`recover()` is now a thin wrapper looping `recover_step` to completion, tracked by `recovery_progress()`); all three converge even if interrupted and restarted. New long work must follow the bounded-step shape. |
| Errors via the enums | `ArrayError` (`array.rs`) wrapping `DevError` / `IntentError` / `ParityError`. No panics on IO paths; `is_fatal(&DevError)` decides disk failure. |
| `AlignedBuf` for all IO buffers | 4096-aligned, backing allocation never moves (io_uring requirement — "Buffer addresses are stable across the await", `blockdev.rs`). Never pass `Vec<u8>` to a `BlockDev`. |

## 4. Add a sim test (required for any behavior change)

Best copy-source per scenario, in `crates/ferraid-sim/tests/`:

| Scenario | Copy from |
|---|---|
| Concurrent workload -> parity consistency audit | `array_consistency.rs` |
| Crash-point sweep + recovery + committed-oracle audit | `crash_recovery_sweep.rs` |
| Disk failure, degraded reads, replace + rebuild | `degraded_rebuild.rs` |
| Corruption, scrub consistency check + parity rewrite | `scrub_consistency.rs` |
| Per-disk intent semantics, dwell clearing, parity replace | `intent_per_disk.rs` |

If none of the four fit (e.g. `crates/ferraid-common/src/layout.rs` granule/region math, a `crates/ferraid-common/src/range_lock.rs` refactor, new degenerate-input handling): extend the in-crate `#[cfg(test)]` unit tests next to the code for pure math/locking, AND — if the change is observable through `ArrayCore` — copy `array_consistency.rs` (shadow-model concurrent workload ending in a read-back audit) as the template. A genuinely new scenario shape is an author-judgment call: say so in the PR and get reviewer sign-off on the test design. Instrumentation-only changes (recipes 6(a)/6(b)) are exempt from this section entirely.

Steps:

1. Create `crates/ferraid-sim/tests/<name>.rs`.
2. Paste the rig below (distilled from `intent_per_disk.rs`, the post-M2 wiring: every member is a `WindowedDev<SimDev>`, and each parity disk carries its own intent log in its tail metadata window).
3. Derive ALL randomness from one `master: u64` via `substream(master, "label")` — new labels never perturb existing streams, so existing repro seeds stay valid. Never use `SmallRng`, wall clock, or OS entropy.
4. Drive futures with `drive(&mut exe, ...)`; end with an audit (shadow read-back, `audit_parity`, or a durable-snapshot check).
5. Run it: `cargo test -p ferraid-sim --test <name>` from the repo root (host, no VM). Expect `test result: ok`.

```rust
use std::cell::RefCell;
use std::rc::Rc;

use ferraid_common::array::ArrayCore;
use ferraid_common::blockdev::{AlignedBuf, BlockDev};
use ferraid_common::dev_adapters::WindowedDev;
use ferraid_common::intent::{IntentLog, IntentParams};
use ferraid_common::layout::ArrayLayout;
use ferraid_common::meta_region::{MetaGeometry, MetaParams};
use ferraid_sim::{RunOutcome, SimDev, SimExecutor, substream};
// If you need to name a member (e.g. fail/replace verbs):
// use ferraid_common::disk_ref::DiskRef;

const GRANULE: u64 = 16 * 1024; // sim-scale units (production: 64 KiB / 1 GiB)
const REGION: u64 = 64 * 1024;
const UUID: [u8; 16] = [8u8; 16];

/// All members are windowed views over `SimDev`s (mirroring production):
/// each parity disk's tail metadata window carries its own intent log.
type Wdev = WindowedDev<SimDev>;

fn granules(len: u64) -> u64 {
    len.div_ceil(GRANULE)
}

/// Sim-scale tail-metadata params (production uses `MetaParams::default()`).
fn small_meta() -> MetaParams {
    MetaParams { config_slot_bytes: 4096, headroom: 0, align: 4096 }
}

/// Smallest parity SimDev length whose tail geometry leaves >= `pcover`
/// usable parity bytes.
fn parity_dev_len(pcover: u64) -> u64 {
    let mut len = pcover + 8 * 4096;
    loop {
        if let Ok(g) = MetaGeometry::parity(len, REGION, small_meta())
            && g.usable() >= pcover
        {
            return len;
        }
        len += 4096;
    }
}

/// The parity-data member view of one parity SimDev.
fn parity_member(dev: &SimDev) -> Wdev {
    let geom = MetaGeometry::parity(dev.len_bytes(), REGION, small_meta()).unwrap();
    geom.parity_data(dev.clone()).unwrap()
}

/// A fresh intent log on `dev`'s tail window.
async fn create_intent(dev: &SimDev, pc: u64) -> IntentLog<Wdev> {
    let geom = MetaGeometry::parity(dev.len_bytes(), REGION, small_meta()).unwrap();
    let window = geom.intent_window(dev.clone()).unwrap();
    let rc = pc.div_ceil(REGION);
    IntentLog::create(window, IntentParams::new(UUID, REGION, rc))
        .await
        .unwrap()
}

struct Rig {
    core: Rc<ArrayCore<Wdev>>,
    data: Vec<SimDev>,
    parity: Vec<SimDev>,
}

async fn build_rig(master: u64, data_lens: &[u64], n_parity: u32) -> Rig {
    let layout = ArrayLayout::new(GRANULE, REGION, data_lens.len() as u32, n_parity).unwrap();
    let data: Vec<SimDev> = data_lens
        .iter()
        .enumerate()
        .map(|(i, &l)| SimDev::new(l, substream(master, &format!("data{i}"))))
        .collect();
    let pcover = granules(data_lens.iter().copied().max().unwrap()) * GRANULE;
    let parity: Vec<SimDev> = (0..n_parity)
        .map(|j| SimDev::new(parity_dev_len(pcover), substream(master, &format!("parity{j}"))))
        .collect();

    let mut intents: Vec<IntentLog<Wdev>> = Vec::with_capacity(parity.len());
    for dev in &parity {
        intents.push(create_intent(dev, pcover).await);
    }
    let data_members: Vec<Wdev> = data
        .iter()
        .map(|d| WindowedDev::new(d.clone(), 0, d.len_bytes()).unwrap())
        .collect();
    let parity_members: Vec<Wdev> = parity.iter().map(parity_member).collect();
    let core = ArrayCore::new(layout, data_members, parity_members, intents).unwrap();
    Rig { core, data, parity }
}

/// Run one future to completion on the deterministic executor.
fn drive<T: 'static>(exe: &mut SimExecutor, fut: impl std::future::Future<Output = T> + 'static) -> T {
    let slot: Rc<RefCell<Option<T>>> = Rc::new(RefCell::new(None));
    {
        let slot = slot.clone();
        exe.spawn(async move {
            *slot.borrow_mut() = Some(fut.await);
        });
    }
    let s = slot.clone();
    let out = exe.run_until(move || s.borrow().is_some(), 5_000_000);
    assert!(matches!(out, RunOutcome::PredicateMet), "stalled: {out:?}");
    let taken = slot.borrow_mut().take();
    taken.unwrap()
}

#[test]
fn my_new_invariant() {
    let master = 0xd00d1; // any constant; the seed IS the repro token
    let lens = vec![128 * 1024, 120 * 1024];
    let mut exe = SimExecutor::from_seed(master);
    let rig = {
        let l = lens.clone();
        drive(&mut exe, async move { build_rig(master, &l, 2).await })
    };
    // ... write via rig.core.write(vdev, off, &AlignedBuf), settle, crash
    // (exe.clear_tasks() + dev.power_cut()), corrupt (dev.corrupt_durable),
    // recover, scrub_step/rebuild_step loops ... then audit.
    let _ = rig;
}
```

Useful oracle backdoors on `SimDev` (see `docs/05-simulation-and-testing.md` section 2): `durable_snapshot()`, `power_cut()`, `corrupt_durable(off, len, &mut rng)`, `kill()`, `replace(new_len)`, `push_fault`/`set_fault_all`. Crash = `exe.clear_tasks()` + `power_cut()` on every device.

## 5. Mandatory validation (in this order)

All host commands run from the repo root. See the `ferraid-validate` skill for the full validation matrix.

| # | Command (where) | Success criterion |
|---|---|---|
| 1 | `cargo test` (host) | All suites pass (`ferraid-common` + `ferraid-sim`, ~5 s warm). |
| 2 | `cargo test -p ferraid-sim --test crash_recovery_sweep --release -- --ignored` (host) | `crash_sweep_xor_exhaustive ... ok` — a torn power cut at EVERY executor step, then recovery + full audit. Sub-second in release. |
| 3 | `just fuzz --iters 1000` (host; runs release automatically) | Prints `fuzz PASS: 1000 seeds ...` with phase counts. On failure it prints `FERRAID_FUZZ_SEED=0x...` and `repro: just fuzz-repro 0xSEED` — the seed is a complete repro. |
| 4 | `just fuzz-canary` (host) | `canary_write_hole_is_caught ... ok` — compiles a deliberate write hole (`canary-skip-intent` feature skips `mark_dirty`) and proves the harness still catches it AFTER your change. A green fuzzer that cannot fail proves nothing. |
| 5 | `just ci` (Lima VM `ferraid`; start with `just vm-start` if `limactl list` shows it stopped) | fmt + whole-workspace build + test + `clippy -- -D warnings`, all clean. |

Steps 1, 2, and 5 are mandatory for EVERY ferraid-common change. Steps 3 and 4 are mandatory for any change that can affect array behavior — write/read path, recovery, scrub, rebuild, intent, locking; only the instrumentation-only recipes 6(a)/6(b) may skip them. **A write-path or recovery change that skips the fuzz steps (3 and 4) is an automatic review reject.** When in doubt, run them. Scrub-policy changes must additionally pass `cargo test -p ferraid-sim --test scrub_consistency`.

## 6. Recipes for common changes

### (a) Add a stat / counter

1. Add the field to `ArrayStats` in `crates/ferraid-common/src/array.rs` (plain `u64`, `#[derive(Default)]` covers init); bump it via `self.stats.borrow_mut().<field> += 1;` at the event site.
2. It flows out through the coordinator snapshot: `CoordMsg::Status` handler in `crates/ferraidd/src/coordinator.rs` (`StatusSnapshot { stats: core.stats(), .. }`).
3. Add a matching field to the WIRE struct `ArrayStats` in `crates/ferraid-common/src/rpc.rs` — additive only, annotated `#[serde(default)]` so old CLIs / daemons interop.
4. Map core -> wire in the `RpcRequest::Status` handler in `crates/ferraidd/src/main.rs` (explicit field-by-field copy), and add it to the `ferraidd status` printout in `main.rs` (`cmd_status`, the `println!` block).

Instrumentation-only: exempt from section 4's sim-test requirement and section 5 steps 3-4 (no array behavior changes). Section 5 steps 1, 2, and 5 still apply; call out the `#[serde(default)]` interop in the PR.

### (b) Add an `ArrayError` variant

1. Add the variant in `crates/ferraid-common/src/array.rs` + its `Display` arm.
2. Map it in `err_to_result` in `crates/ferraidd/src/coordinator.rs`. Default is `-libc::EIO`; only `InvalidRequest | NoSuchDevice` map to `-libc::EINVAL`. If EIO is right for your variant, the `_` arm already covers it — state that in the PR rather than leaving it implicit.

The variant + errno mapping alone is instrumentation-only (exempt as in (a)). But any NEW code path that returns the variant is a behavior change: sim-test its refusal side (section 4) and run the full section 5 ladder.

### (c) Change scrub policy

The gates, from `crates/ferraid-common/src/array.rs` (`scrub_step`) — re-read them before touching the logic:

1. Healthy-array gate: `"Requires an all-healthy array (degraded arrays should rebuild first)."` — enforced by the `ArrayError::Geometry("scrub requires a healthy array")` check.
2. Data disks are NEVER written: the only repair is re-encoding parity from data and rewriting the parity disks. There is no attribution, no data repair, and no `unrecoverable` outcome.

The policy (doc comment on `scrub_step`): per granule position, recompute parity from data and compare to stored parity; match -> `clean`, mismatch -> trust data, rewrite parity (`repaired_parity`). A silently-corrupt data disk is adopted as truth — that is the accepted design trade, pinned by test.

**Every scrub-policy change requires test coverage in `crates/ferraid-sim/tests/scrub_consistency.rs`**, which pins both directions (parity corruption repaired; data corruption adopted) plus resumability and the healthy-array refusal — extend it rather than weakening it, and run a fuzz pass (section 5).

### (d) Touch intent-log internals

`crates/ferraid-common/src/intent.rs` has an on-disk format (A/B slot pairs, SVP pages, epoch rules — `docs/04-on-disk-formats.md`). Any change to its persistence layout, page roles, or open/create paths must ALSO follow the `ferraid-format-change` skill (compat rules, format version gates). Pure in-RAM changes still re-verify the mark-durability contract (section 2, first checkbox) via `cargo test -p ferraid-sim --test intent_persistence`.

## 7. PR checklist

- [ ] Sim test(s) added or extended for the new behavior (section 4), including the failure/refusal side — or the change is instrumentation-only per recipe 6(a)/6(b) and the PR says so.
- [ ] Section 2 invariant checklist re-verified line by line against the diff.
- [ ] Full validation ladder from section 5 run in order, all green (steps 3-4 skippable ONLY for instrumentation-only recipes 6(a)/6(b)).
- [ ] `docs/` updated if behavior changed: scheme/contracts -> `docs/01-raid-scheme.md`; coordinator/daemon interfaces -> `docs/02-architecture.md`; ublk/io_uring layer -> `docs/03-libublk-and-io.md`; on-disk formats -> `docs/04-on-disk-formats.md`; sim/fuzz harness -> `docs/05-simulation-and-testing.md`; new invariants, gaps, or footguns -> `docs/06-footguns-and-future-work.md`. Keep `AGENTS.md` current for interface changes.
- [ ] `just clippy -- -D warnings` clean on the VM toolchain (covered by `just ci`).
- [ ] Commit message explains WHY (which invariant/contract motivated the change), not just what.
