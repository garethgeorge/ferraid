---
name: ferraid-onboarding
description: "Use FIRST in any session working on ferraid: orients you, routes your task to the right skill and docs, defines all project jargon, and states the hard rules that must never be broken."
---

# ferraid onboarding

## 1. 60-second orientation

ferraid is a userspace parity RAID on Linux ublk. Each data disk is exposed 1:1
as its own block device (`/dev/ublkbN`) with **zero metadata written to it**
(eject a disk, mount it anywhere). Redundancy lives in daemon-internal parity
disks (positional XOR / Reed-Solomon: parity byte X is a codeword over byte X
of every data disk); each parity disk carries its own write-intent
dirty-region log in a reserved tail metadata region — that log closes the
write hole, and there is no SSD or separate metadata device. The trust model
is UNRAID-style: **data disks are
always ground truth** — there are no content hashes; scrub detects codeword
inconsistency and rewrites parity from data, never the reverse. All
correctness-critical logic is in the pure
crate `crates/ferraid-common` and runs under deterministic simulation on any
host; the Linux daemon `crates/ferraidd` is a thin shell around it.

**Status:** the engine is fully working — all milestones M0–M10 plus the
on-disk-metadata refactor (M1 blocksum removal, M2 per-parity-disk intent
logs + dwell-based lazy clearing, M3 mirrored config + GUID anchors on every
member, M4 the pool-oriented CLI) landed; the host suite, fuzz campaigns,
and VM conformance are green. There is **no host config file of any kind**
— every member disk is self-describing (identity anchor + mirrored config
in its tail region), and `ferraidd create <pool> --data ... --parity ...` /
`start <pool>` / `status`/`fail`/`replace`/`scrub`/offline `add`/`remove`
take a pool name, not a path. It is still **experimental**: real operational
gaps (rebuild progress is RAM-only so an interrupted `replace` must be
re-run rather than auto-resumed; `add`/`remove` are offline-only and always
trigger a full parity resync; no `wipe` command yet; daemon-crash device
recovery unused) are honestly cataloged in
`docs/06-footguns-and-future-work.md` §1. Initial sync is CLOSED: `create`
marks every region dirty and the first start's `recover()` builds parity, so
pre-populated data disks are adoptable.

**Golden rule:** `docs/` is the source of truth for *why* (design, contracts,
formats); `.claude/skills/` are procedures for *how*. Root `README.md` is the
end-user manual; `AGENTS.md` is the one-page contributor guide. When a skill
and a doc disagree, the doc wins — then fix the skill.

## 2. Route your task

To load a routed skill: if it is not in your available-skills list, read
`.claude/skills/<name>/SKILL.md` directly by path (every skill below lives
there).

| Your task | Use skill | Background docs |
|---|---|---|
| Validate the work / run any test tier | ferraid-validate | `docs/05-simulation-and-testing.md` §5 |
| A fuzz seed or sim test is failing | ferraid-debug-fuzz | `docs/05-simulation-and-testing.md` §1–§4 |
| Change core logic (`crates/ferraid-common`) | ferraid-core-change | `docs/01`, `docs/02`, `docs/06` |
| Change daemon / CLI / RPC (`crates/ferraidd`) | ferraid-daemon-change | `docs/02` §4–§5, `docs/03` |
| Change or add a persisted format | ferraid-format-change | `docs/04-on-disk-formats.md` |
| Write/run VM conformance tests or a manual smoke | ferraid-vm-conformance | `docs/05-simulation-and-testing.md` §5 |
| Pick up a roadmap / deferred feature | ferraid-roadmap | `docs/06-footguns-and-future-work.md` §1 + §3 |
| Understand WHY something is designed some way | read docs (table below) | — |

Which doc answers which "why":

| Topic | Doc |
|---|---|
| Parity math, granules/regions, the trust model (data disks as ground truth), ack/flush contract, write hole + intent discipline, degraded/rebuild/scrub policy | `docs/01-raid-scheme.md` |
| Crate map, `BlockDev` trait, `ArrayCore` cooperative-async rules, queue-thread ⇄ coordinator model, control plane, where to add things | `docs/02-architecture.md` |
| libublk 0.4.5 usage, same-ring IO, reverse-doorbell pump, `UringReactor` cancellation contract, ublk params | `docs/03-libublk-and-io.md` |
| SVP pages, tail metadata region (identity anchor + mirrored config + intent log), RPC wire protocol, format evolution rules | `docs/04-on-disk-formats.md` |
| SimDev physics, SimExecutor, fuzz harness + oracle, full test inventory, validation walkthrough | `docs/05-simulation-and-testing.md` |
| Operational gaps, load-bearing invariants, deferred features, rules for new core code | `docs/06-footguns-and-future-work.md` |

## 3. Environment check

Run these before touching anything. All host commands run from the repo root.

1. **Host tests** (no VM, no root; works on macOS):

   ```sh
   cargo test
   ```

   Success: every suite passes with **0 failed; 2 ignored**, each suite
   under ~2 s (most sub-second), whole run ~5 s on a warm build. (Exact
   suite/test counts drifted with the blocksum-removal refactor; more tests
   is fine, any failure is not.) The 2 ignored are a parity throughput
   smoke (`crates/ferraid-common/src/parity.rs`) and the exhaustive crash
   sweep (`crates/ferraid-sim/tests/crash_recovery_sweep.rs`).
   This runs only `ferraid-common` + `ferraid-sim` (workspace
   `default-members`) — the entire correctness surface, no Linux needed.

2. **VM present and running** (needed only for daemon/conformance work):

   ```sh
   limactl list
   ```

   Success: a row `ferraid    Running ...`. The VM is a Lima Linux guest with
   `ublk_drv`; its definition is `lima/ferraid.yaml`.

3. **VM workspace build** (from the repo root on the host — the recipe shells
   into the VM and runs `cargo build --workspace` in the same directory):

   ```sh
   just build
   ```

   Success: whole workspace compiles, including the Linux-only `ferraidd` and
   `ferraid-test`. First run compiles from scratch (minutes); later runs are
   incremental.

If something is off:

| If you see | Do |
|---|---|
| `cargo: command not found` | Install Rust via rustup, retry step 1 |
| `just: command not found` | `brew install just` (macOS), retry |
| Host tests fail on a clean checkout of `master` | Real regression or broken env — do not build on top; if it is a sim/fuzz test, run the ferraid-debug-fuzz skill |
| `limactl: command not found` | `brew install lima` (macOS), retry step 2 |
| `ferraid` VM missing or `Stopped` | `just vm-start` (first boot provisions the VM, allow ~30–60 s+) |
| `just build` fails with an ssh/connection or "not running" error | VM is down — `just vm-start`, retry |
| `just build` compile errors only in `ferraidd`/`ferraid-test` | Linux-only code broke; it never compiles on the host, so host-green does not cover it |

## 4. Hard rules (breaking these corrupts data or breaks the fuzzer)

Distilled from `docs/06-footguns-and-future-work.md` §4 and `AGENTS.md`. These
are load-bearing; violations often do NOT fail loudly.

1. **No `dyn Trait` anywhere in the core.** Everything is generic over
   `T: BlockDev` and monomorphized — this is what lets the identical code run
   under `SimDev` in tests and `UringDev` in production.
2. **Core purity (`crates/ferraid-common`):** no thread spawn, no wall clock,
   no OS entropy, no IO behavior depending on `HashMap` iteration order (use
   `BTreeMap`/`Vec`), no durability side effects in `Drop`. Why: the sim
   crashes by dropping futures and replays from a seed — any of these makes
   replay silently non-deterministic. Long work must be a resumable
   `async fn step()` (like `rebuild_step`/`scrub_step`).
3. **Never hold a `RefCell` borrow across an `.await`.** One audited
   exception: `Member::dev` in `crates/ferraid-common/src/array.rs`, sound
   only because the single `borrow_mut` (in `replace_disk`) is gated on the
   member being Failed, when no IO path touches it. Any new path that mutably
   borrows a member's device must re-prove this.
4. **`UringDev` futures must be polled to completion**
   (`crates/ferraidd/src/uring_dev.rs`, `docs/03-libublk-and-io.md` §5). Why:
   a dropped in-flight op leaves the kernel writing through a buffer the
   caller may free. No timeouts/cancellation without adding
   ASYNC_CANCEL-and-drain to the reactor first.
5. **`ChaCha8Rng` only in `ferraid-sim`; `SmallRng` is banned there.** Seeds
   and substream labels are stability-sensitive: adding a label is safe,
   changing one invalidates every recorded repro seed.
6. **Never rewrite the ublk internals in `crates/ferraidd/src/ramdisk.rs`** —
   the lifecycle ordering is thread-local-io_uring-sensitive and proven. Add
   features by wrapping its public API, following the same-ring pattern.
7. **Core change ⇒ sim test in the same change; daemon change ⇒ conformance
   test** (`docs/02-architecture.md` §7). Additionally: any write-path
   ordering change must survive `crash_recovery_sweep` (including the
   `--ignored` exhaustive variant) **and** a fuzz run; any scrub-policy change
   must survive `scrub_consistency` + fuzz + the canary (`just fuzz-canary`).
8. **Do not "simplify" the rebuild asymmetry** (`docs/06` §2): writes to a
   rebuilding *data* vdev are rejected, but a rebuilding *parity* member must
   keep receiving delta writes — unifying the two silently corrupts parity.

## 5. Glossary

All ferraid jargon, alphabetical. Other skills defer here.

| Term | Meaning |
|---|---|
| ack vs durable | WRITE completion = *accepted* (data + all parity writes done), not durable. Durable only after guest FLUSH → `fdatasync` of the whole data disk + every parity disk. `docs/01-raid-scheme.md` §4. |
| anchor | A member disk's write-once identity page (`PageRole::MetaAnchor`), written once at `create`/`add` time: `array_guid`, `disk_guid`, `meta_len`, a role hint. `probe_anchor` returns `Ok(None)` for any disk that isn't a ferraid member — never fatal, which is what makes directory scanning safe. The mirrored config, not the anchor's role hint, is the assembly-time authority. `crates/ferraid-common/src/meta_region.rs`, `docs/04` §3.1. |
| canary | The `canary-skip-intent` cargo feature compiles a deliberate write-hole bug into the core; `crates/ferraid-sim/tests/fuzz_canary.rs` requires the fuzzer to catch it. Proves the fuzzer is falsifiable. Run: `just fuzz-canary`. `docs/05` §4. |
| codeword | The N data bytes + P parity bytes at one byte position, treated as one unit of the Reed-Solomon erasure code. A stripe is "codeword-consistent" when parity recomputed from its data bytes matches the stored parity. `docs/01` §3. |
| config slot / seqno | The mirrored array-config document (`ArrayMeta`, `crates/ferraid-common/src/meta.rs`) lives in two A/B slots in every member disk's tail region (`config_store.rs`); `slot(seqno) = seqno % 2`, so consecutive commits never touch the slot holding the currently-live version. Assembly adopts the highest seqno found on any disk and rolls it forward to stale disks (never a majority vote — see `docs/04` §3.2 for why). There is no host config file: this IS the array's identity and membership record. |
| coordinator | The single thread that owns `ArrayCore<WindowedDev<UringDev>>`, all disk fds, the per-parity-disk intent logs, and its own io_uring; every vdev op and admin verb funnels to it via mailbox (including 2 s `Tick`s from a background ticker thread, driving `clear_idle`). ALL member IO — data, parity, intent metadata — is ring IO. `crates/ferraidd/src/coordinator.rs`, `docs/02` §4. |
| data disk | A user disk exposed 1:1 as a ublk device. The mounted/usable area carries zero ferraid metadata (eject it, mount it anywhere); a small fixed tail reserve (`DATA_META_BYTES`, 64 MiB) below that holds only its identity anchor + mirrored config slots — no intent log (data disks are never dirty-tracked). |
| degraded read | Read on a Failed/Rebuilding data vdev: reconstruct from survivors. UNVERIFIED — exact when the survivors are intact; a silently-corrupt survivor is undetectable. `array.rs::degraded_read`. |
| dirty region | A region whose bit is durably set in a parity disk's own intent log ("this parity disk may be inconsistent with the data disks here"). Recovery works on the union of all writable members' dirty lists (`dirty_region_union`) and recomputes each region's parity in full; divergent per-disk bitmaps are normal. See intent log. |
| dwell / clear_idle | Dwell-based lazy intent clearing: `ArrayCore::clear_idle(now_ticks, dwell_ticks)` durably clears regions write-idle for ≥ the dwell — flush data+parity first, re-check idleness under the region's stripe lock, then clear per-disk bits. Time is caller-injected (daemon ticker: `TICK_MS`=2 s, `DWELL_MS`=10 s; no wall clock in the core). Keeps long-running arrays from converging to "everything dirty". `crates/ferraid-common/src/array.rs::clear_idle`. |
| doorbell / reverse doorbell (pump) | Doorbell: eventfd a queue thread writes to wake the coordinator's ring. Reverse doorbell: a per-queue *pump task* keeps an eventfd read armed on the queue's own libublk ring so coordinator completions wake the queue thread out of `io_uring_enter`. `docs/02` §4, `docs/03` §4. |
| epoch (fuzz sense) | Interval between settles/recoveries in the fuzz harness; each lane is written at most once per epoch, keeping post-crash legality per sector to {baseline, payload}. `crates/ferraid-sim/src/fuzz.rs`. (Unrelated: SVP pages also carry a monotonic `epoch` field used for A/B slot picking, `docs/04` §1.) |
| erasure vs error | Erasure = corruption at a *known* position: RS repairs up to P per stripe. Error = unknown position: only ⌊P/2⌋ locatable blindly (not implemented). With no content hashes, only known-failure erasures (Failed/Rebuilding members) are locatable — silent corruption stays an unattributable error. `docs/01` §3. |
| fuzz seed / substream | Every sim run is a pure function of one `u64` master seed; `substream(master, label)` derives an independent `ChaCha8Rng` per consumer. A failing seed is a complete repro: `just fuzz-repro 0xSEED`. `crates/ferraid-sim/src/seed.rs`, `docs/05` §1. |
| granule | Stripe-lock granularity and the step unit for background sweeps (recovery, rebuild, scrub). Parity is bytewise, so granules never affect parity math; writes touch exactly their own byte range. Default 64 KiB; 8–16 KiB in sim tests. `crates/ferraid-common/src/layout.rs`, `docs/01` §2. |
| intent log | Durable dirty-region bitmap (mdraid-style), one in each parity disk's tail metadata region, describing ONLY that disk's own consistency — per-disk scope, not a mirror; no cross-disk reconciliation; an unreadable log is recreated all-dirty. Iron rule: a region's dirty bit is durable on every writable member's own log *before* the first write lands inside it (zero writable parity ⇒ marks are vacuous, writes proceed). `crates/ferraid-common/src/intent.rs`, `docs/01` §5. |
| lane | Fuzz-harness term: one unique `(vdev, offset)` write target, written at most once per epoch. `crates/ferraid-sim/src/fuzz.rs` (`struct Lane`, `plan_lanes`). |
| member | One physical device of the array (data or parity) plus its health state (Healthy/Failed/Rebuilding), as wrapped by `ArrayCore`. `struct Member` in `crates/ferraid-common/src/array.rs`. Also the config-side identity: `MemberMeta { guid, name, role, state }` in the mirrored `ArrayMeta` — the `state: ok\|failed` field is the durable form of the RAM health machine's Failed state. |
| offline (ops) | `create`, `add`, `remove` run with **no daemon serving the pool** — synchronous `FileDev` IO via `smol::block_on`, refused if a daemon answers a `Ping` on the pool's conventional socket (`pool_admin::pool_daemon_running`, checked only for the two conventional paths — a custom `--socket` escapes this guard). `add`/`remove` always change N when touching a data disk, invalidating all parity; both mark every parity intent log ALL-DIRTY *before* committing the config, so a crash between the two is safe (just re-run the verb) and the next `start` performs a full resync. `crates/ferraidd/src/cli_offline.rs`, `pool_admin.rs`. |
| parity disk | Daemon-internal disk (no ublk device) holding positional parity starting at byte 0 (there is still no parity superblock — `PageRole::ParitySuperblock` is defined but never written, `docs/04` As-built divergences), plus its own identity anchor, mirrored config slots, and write-intent log, all in its tail metadata region. |
| pool | The user-facing unit `ferraidd` operates on, named at `create` and addressed by that name thereafter (`ferraidd start tank`, `status tank`, ...). A pool has no host-side record — its name lives in the mirrored config on its own member disks — so `start`/`status` with no `--device` find it by scanning a directory (default `/dev/disk/by-id`) for matching anchors. `crates/ferraidd/src/cli.rs`, `discovery.rs`. |
| QueueBridge | The Arc-owned mailbox (`Mutex<VecDeque>` + eventfd) through which the coordinator delivers `IoReply` completions back to one vdev queue thread. `crates/ferraidd/src/coordinator.rs`, used by `array_target.rs`. |
| rebuild cursor | Progress offset (in granules) of a running rebuild; reads/writes behind vs. ahead of it are treated differently. RAM-only today — not persisted (`docs/06` §1). Reported as `RebuildInfo.cursor_granules` (`crates/ferraid-common/src/rpc.rs`). |
| reconstruction | Recomputing a known-missing member's bytes at a stripe position from the survivors (`ParityCode::reconstruct`). Exact when the survivors are intact; never verified. `array.rs::reconstruct_missing`. |
| recover / recovery | `ArrayCore::recover()`, run to completion before serving any IO: trusts data disks and recomputes parity for every dirty region; idempotent under crashes. Also performs the initial parity sync on first start (create marks every region dirty). Returns `RecoveryReport {was_clean, regions_recovered, granules_rewritten}`. `docs/01` §5. |
| region | Dirty-tracking unit of the intent log. Default 1 GiB (sized for HDD tail-seek amortization); tiny in sim tests, 64 MiB in ferraid-test rigs. `crates/ferraid-common/src/layout.rs`, `docs/01` §2 (why granule ≠ region). |
| rig | `ferraid-test` helper that builds a complete throwaway *real* pool (backing files carrying their own anchors + mirrored config, no JSON config file; parity files sized to include the tail metadata reserve) under `/var/tmp` and starts/stops it. `crates/ferraid-test/src/array_rig.rs`. |
| scan | Read-only directory walk (`crates/ferraidd/src/discovery.rs::scan`/`scan_groups`/`select_pool`) that probes every entry under a directory (default `/dev/disk/by-id`) for a ferraid anchor, groups hits by array GUID, and attaches each group's best-effort mirrored config. Used when `start`/`status`/`add`/`remove` are given no explicit `--device` list, and by `status` with no pool name (offline listing). Never writes. |
| scrub | Resumable `scrub_step()` sweep checking codeword consistency per granule position; on mismatch, trusts the data disks and rewrites parity to match them (never writes data, no attribution, no unrecoverable verdict). Refuses non-healthy arrays (rebuild first). Returns `ScrubReport {cursor_granule, total_granules, done, clean, repaired_parity}`. `crates/ferraid-common/src/array.rs::scrub_step`. |
| settle | The clean-stop path: flush every data + parity disk **first**, only then each writable member's log clears its own dirty bits and sets its clean-shutdown flag. A torn settle just re-runs recovery. (Dwell-based `clear_idle` is the background sibling — see dwell.) `ArrayCore::settle`, `docs/01` §5. |
| tail metadata region | The reserved region at the END of every member disk (`meta_region.rs::MetaGeometry`): anchor page, two config slots, then — parity disks only — the intent window, sized so the log could cover the whole disk at the array's region size (growth never relocates it). Formatting derives the geometry from `(dev_len, region_size, MetaParams)`; *opening* trusts the anchor's recorded `meta_len` instead (`MetaGeometry::from_meta_len`), so changing `MetaParams` defaults can't mis-place an already-formatted disk's window. Parity production reserve ~5–6 MiB; data disks use a fixed 64 MiB (`DATA_META_BYTES`, no intent window). The disk's usable/parity-data area is the prefix `[0, usable)`. `docs/04` §3. |
| shadow (test model) | The fuzz harness's in-RAM copy of every vdev's expected contents; `verify_shadow` reads everything back through the core and compares. `crates/ferraid-sim/src/fuzz.rs`. |
| SimDev | Deterministic mock disk with real write-cache physics: volatile cache, flush-issue watermark, per-sector torn power cuts, injectable faults, corruption ledger. `crates/ferraid-sim/src/dev.rs`, `docs/05` §2. |
| SimExecutor | Seeded single-thread executor: exactly one poll per `step()`, RNG picks which runnable task; the step counter is the crash-point coordinate; `clear_tasks()` is the crash primitive. `crates/ferraid-sim/src/exec.rs`, `docs/05` §3. |
| stripe (positional) | The set of bytes at the *same offset* across all members. No striping map, no chunk rotation — "stripe" always means this positional sense. `docs/01` §1. |
| stripe lock | Async exclusive lock over a granule range serializing writes (and background steps) touching the same positional offsets — including writes to *different* vdevs at the same offset. Healthy-path reads are lock-free. `crates/ferraid-common/src/range_lock.rs`, `docs/02` §3. |
| SVP (self-verifying page) | The universal 4 KiB metadata container: 64-byte header, payload, XXH3-128 trailer over the whole page. Any bit change ⇒ `BadHash`. `crates/ferraid-common/src/format/svp.rs`, `docs/04` §1. |
| ublk | The Linux kernel driver (`ublk_drv`) that lets a userspace daemon serve a generic block device (`/dev/ublkbN`); ferraid drives it via the `libublk` 0.4.5 crate. `docs/03-libublk-and-io.md`. |
| vdev | One ublk virtual block device (`/dev/ublkbN`) exposing one data disk 1:1 to the guest. Parity disks have no vdev. |
| WindowedDev | `BlockDev` adapter exposing `[base, base+len)` of an inner device as a little device starting at offset 0; `flush()` is whole-underlying-device. How intent logs live on parity-disk tails (and how members expose their usable prefix) while `IntentLog` stays single-device. `crates/ferraid-common/src/dev_adapters.rs`. |

## 6. Repo map

```
README.md                  user manual: setup, CLI, choosing disks
AGENTS.md                  contributor quick-guide (rules recap + tier table)
docs/                      engineering source of truth: README.md (index) + 01..06
justfile                   every build/test/fuzz/VM recipe (host + Lima VM)
lima/ferraid.yaml          Lima VM definition (Linux + ublk_drv)
crates/ferraid-common/     PURE core: blockdev, layout, parity, format/svp,
                           intent, meta (ArrayMeta/MemberMeta/Guid),
                           meta_region (anchor + tail-region geometry),
                           config_store (mirrored-config A/B slots),
                           dev_adapters (WindowedDev), range_lock,
                           array (ArrayCore), disk_ref, file_dev, rpc
crates/ferraid-sim/        deterministic sim + fuzz: dev.rs (SimDev), exec.rs
                           (SimExecutor), seed.rs, fuzz.rs, bin/ferraid-fuzz.rs,
                           tests/ (the host integration suites)
crates/ferraidd/           Linux daemon: ramdisk.rs (do NOT rewrite),
                           passthrough.rs, uring_dev.rs, coordinator.rs,
                           array_target.rs, coordinator_spike.rs (validation
                           spike, docs/03 §6), pool_create.rs (offline format),
                           pool_admin.rs (offline add/remove),
                           discovery.rs (anchor scan + assembly),
                           ipc.rs, cli.rs + cli_offline/cli_daemon/
                           cli_control.rs (pool-oriented CLI), main.rs
crates/ferraid-test/       VM conformance: array_rig.rs (no JSON config file;
                           anchors + mirrored config on every member),
                           conformance.rs, device.rs, fs.rs, workload.rs,
                           tests/ (ramdisk / passthrough / array /
                           degraded_scrub / pool_cli / dm_faults)
.claude/skills/            procedures (this skill + siblings)
```

Next step: go back to section 2 and follow the row that matches your task.
