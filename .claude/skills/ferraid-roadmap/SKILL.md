---
name: ferraid-roadmap
description: Use when asked to implement a deferred/roadmap feature for ferraid (persistent rebuild cursor, UBLK_F_USER_RECOVERY daemon-crash recovery, virtual-slot parity width for online grow/shrink, multi-queue, rate limiting, RS error location) or asked "what should be built next" - contains per-feature design briefs with constraints and acceptance criteria from the original architect, plus as-built notes for finished milestones (M2 per-disk intent logs + dwell-based settlement, M3 mirrored config + GUID anchors, M4 pool CLI).
---

# ferraid roadmap: design briefs for deferred features

Each brief below records the original architect's design intent: constraints, recommended approach, explicit non-goals, and the tests that define "done". Do not silently redesign; if you must deviate, say so and why. Jargon (granule, region, parity cover, SVP, intent log, settle) is defined in the glossary of the ferraid-onboarding skill. Read `docs/06-footguns-and-future-work.md` before starting anything here, and validate every change with the ferraid-validate skill.

All commands run from the repo root on the host unless marked VM. The Lima VM `ferraid` must be running for conformance (`limactl list` to check, `just vm-start` to boot).

## What to build next (priority order)

| # | Feature | Why it matters | Difficulty |
|---|---|---|---|
| 1 | Persistent rebuild cursor + auto-resume onto an attached spare | Crash mid-rebuild loses all progress and does not auto-resume even when the spare is still attached (`docs/06` §1) | M |
| 2 | UBLK_F_USER_RECOVERY | Daemon kill -9 currently kills mounted filesystems on the vdevs | L |
| 3 | Virtual-slot parity width (online grow/shrink without a full resync) | Today `add`/`remove` of a data disk always triggers a full parity resync; a fixed virtual width would make growth mostly-incremental | L |
| 4 | `wipe` command for ejected/removed members | Small UX gap, no design complexity | S |
| 5 | Smaller items (multi-queue, buffer pools, rate limiting, fuzz polish, RS error location) | Quality/perf; see one-paragraph briefs | S each |

Done since this skill was first written: **initial sync / adoption** (§1),
**M2 — intent logs on parity-disk tails** (§3, with as-built notes),
**M3 — mirrored on-disk config + GUID anchors on every member** (§3),
**M4 — pool-oriented CLI** (§3), and **background settlement** (§5, landed
as M2's `clear_idle`). Superseded: the old "SSD metadata mirroring" and
"parity-disk superblock" briefs (see §3). Removed: the old "verify=always"
brief — with the blocksum store deleted there are no hashes to verify
against (§6 note).

## 1. Initial sync / adoption — DONE

Landed with the blocksum-removal refactor; no `sync` verb was needed. How it
works as-built: `ferraidd create` formats the intent log with **every region
marked dirty** (`CreateReport.regions_to_sync` reports the count), and the
first `start`'s ordinary `ArrayCore::recover()` performs the initial parity
sync — read all data, encode, write parity — before serving IO. Fresh arrays
therefore boot `was_clean=false` with `regions_recovered == all`, and
pre-populated data disks are adoptable: point the config at them, `create`,
`start`, and the first boot builds their parity. See the `[CLOSED]` entry in
`docs/06-footguns-and-future-work.md` §1 and the "Initial sync" section of the
`array.rs` module doc. Do not remove the create-time all-dirty marking — the
core-change skill lists it as a load-bearing invariant.

## 2. Persistent rebuild cursor + auto-resume

> **Status update:** M3 already solved the config-update half of the
> original "persistent member/rebuild state" brief — `ReplacementMeta {
> old, new, role }` in the mirrored `ArrayMeta` durably records that a
> replacement is in flight, on every member disk, from the moment `replace`
> starts. What remains is narrower: the rebuild **progress cursor** is still
> RAM-only, and discovery does not auto-resume onto an attached spare.

### Problem
`ferraidd replace` records the replacement in the mirrored config but the
rebuild cursor itself lives only in the coordinator's RAM
(`RebuildInfo.cursor_granules` is a live snapshot, not a durable value).
Crash/stop mid-rebuild restarts the rebuild **from scratch** even though the
spare is often still attached and partially populated, and discovery
explicitly does not try to resume it (`crates/ferraidd/src/discovery.rs`
logs a warning per in-flight `ReplacementMeta` and leaves the old member's
classification standing — see the module doc's numbered policy list, item
"In-flight replacements"). `docs/06-footguns-and-future-work.md` §1.

### Design sketch
- Add a durable cursor to `ReplacementMeta` (or a small parallel structure
  keyed by the same `(old, new)` pair) in `crates/ferraid-common/src/meta.rs`
  — it already rides the mirrored config's existing A/B-slot + seqno
  machinery (`config_store.rs`), so no new SVP page role or format is
  needed; this is an additive field on an existing config-committed struct.
- Cursor writes go through `ConfigMirror::update` like anything else in the
  config — but do NOT commit a config update on every `rebuild_step` (16
  granules per call today); checkpoint every N granules (a few hundred) to
  keep commit overhead bounded, matching the intent-log dwell philosophy of
  "pay durability cost occasionally, not per-op".
- **The persisted cursor must be ≤ actual durable spare content**: flush the
  spare device BEFORE committing a cursor advance. A cursor ahead of
  durable content would let a resumed rebuild skip re-writing bytes that
  never landed — recreating exactly the garbage-serving hazard this
  feature exists to kill.
- Resume path: `discovery::assemble` sees a `ReplacementMeta` whose `new`
  is among the probed disks (anchored, so its identity is already known) and
  — instead of only warning — attaches it as the rebuild target and starts
  the rebuild driver from the persisted cursor. This needs a new core entry
  point (e.g. `ArrayCore::resume_rebuild(disk, dev, cursor)`), since
  `replace_disk` always starts at cursor 0.

### Files to touch
`crates/ferraid-common/src/meta.rs` (cursor field), `crates/ferraid-common/src/array.rs` (resume entry point), `crates/ferraidd/src/discovery.rs` (resume instead of warn-and-exclude), `crates/ferraidd/src/coordinator.rs` (periodic cursor checkpoint via `ConfigMirror::update`), `docs/04-on-disk-formats.md` (§3.2 `ArrayMeta` schema), `docs/06-footguns-and-future-work.md` (close the two related gaps).

### Acceptance criteria
- [ ] Sim test: start a rebuild, step partway, drop the core + `exe.clear_tasks()` (crash primitive), reopen all stores from the same SimDevs, resume — assert the rebuild resumes from the persisted checkpoint (cursor > 0, strictly less than total), completes, and the full parity audit is green.
- [ ] Sim test: checkpoint honesty — crash immediately after a checkpoint commits, resume, audit green (proves cursor never runs ahead of durable content).
- [ ] Conformance test (VM): kill -9 the daemon mid-rebuild (pattern: `array_unclean_restart_recovers` in `crates/ferraid-test/tests/array_conformance.rs`, which spawns a real `ferraidd` and kills it), restart with the spare still attached, assert the rebuild resumes (not restarts) and finishes, scrub clean.

### Traps
- Cursor commits are config commits: they go to every live member disk (`ConfigMirror::update` fans out), so make them infrequent — a cursor write on every granule would be a durability write storm on every member, not just the spare.
- The core must stay executor-agnostic: cursor persistence is coordinator-driven (the driver reads progress and calls into the mirror), never wall-clock- or thread-based (`docs/05-simulation-and-testing.md` §1 core rules).
- Don't conflate this with the `wipe`/auto-resume-classification gap in `docs/06` §1 — auto-resume needs this cursor to exist first; build them together or in this order.

## 3. On-disk-metadata plan (M2/M3/M4) — all DONE

The original "SSD metadata mirroring" and "parity-disk superblock" briefs
were **superseded and replaced** by this plan: move all ferraid metadata
onto the array's own member disks instead of adding more host-side files.
All four milestones have landed (`git log`: `bb53c6a` M1, `58990c8` M2,
`63d4011` M3, `7728d6b` M4 — see `docs/README.md` for the full commit map).
As-built notes, in case a future feature needs to build on or revisit any
of them:

- **M1 — blocksum store removed: DONE.** Adopted the UNRAID-style
  data-is-ground-truth trust model (`docs/01-raid-scheme.md` §3); no content
  hashes anywhere.
- **M2 — intent bitmap on parity-disk tails: DONE.** Each parity disk
  carries its OWN intent log in a tail metadata region (`meta_region.rs`,
  `docs/04-on-disk-formats.md` §3.3) — deliberately **per-disk, NOT
  mirrored** (disk j's log speaks only for disk j's consistency; recovery
  unions the per-disk dirty lists; an unreadable log recreates all-dirty;
  no cross-disk reconciliation — do not add any). `DEFAULT_REGION_SIZE` is
  1 GiB; dwell-based lazy clearing landed as `ArrayCore::clear_idle` (§5).
- **M3 — mirrored on-disk config + GUID anchors: DONE.** Every member disk
  (data AND parity) carries a write-once identity anchor page
  (`PageRole::MetaAnchor`, `docs/04` §3.1: `array_guid`, `disk_guid`,
  `meta_len`, a role hint) plus a mirrored `ArrayMeta` document in A/B config
  slots (`config_store.rs`, `docs/04` §3.2: seqno-mod-2 slot alternation,
  max-seqno-wins assembly with roll-forward, never majority vote). The host
  JSON config is gone entirely — there is no config file of any kind.
  `MemberMeta.state: ok|failed` is the durable form of failed-member state
  (previously RAM-only). Mis-wiring across arrays or declared roles is now
  a hard error at assembly (`crates/ferraidd/src/discovery.rs`); a disk
  anchored to this array but absent from the config is excluded with a
  warning (stale/ejected member), never silently trusted. `MetaGeometry`
  open now trusts the anchor's recorded `meta_len` rather than
  re-deriving it, so changing `MetaParams` defaults can't mis-place an
  already-formatted disk's window (`docs/04` §3 intro).
- **M4 — pool-oriented CLI: DONE.** `crates/ferraidd/src/cli.rs` +
  `cli_offline.rs`/`cli_daemon.rs`/`cli_control.rs` + `pool_admin.rs` +
  `discovery.rs`. Every verb takes a pool *name*; `start`/`status` with no
  `--device` assemble by scanning a directory (default `/dev/disk/by-id`)
  for anchors. `add`/`remove` are **offline-only** (refuse if a daemon
  answers on the pool's conventional socket) and, for a data-disk change,
  mark every parity intent log ALL-DIRTY before committing the new config
  (N changed ⇒ RS coefficients changed ⇒ all existing parity is stale) —
  the next `start` performs a full resync. See `docs/02-architecture.md`
  §5 for the module split and `docs/06-footguns-and-future-work.md` §1 for
  what M4 still leaves open (`wipe`, auto-resume, the `--socket` guard
  footgun, offline-only add/remove).

Data disks stay metadata-free in their usable/mounted area throughout (the
1:1 eject guarantee is untouched); they now carry a small fixed
`DATA_META_BYTES` (64 MiB) tail reserve for their own anchor + config slots
(no intent window — data disks are never dirty-tracked).

## 4. UBLK_F_USER_RECOVERY (daemon crash with mounted filesystems)

### Problem
kill -9 of `ferraidd` leaves `/dev/ublkbN` dead; the kernel auto-deletes it, a mounted XFS shuts down, and a restarted daemon gets NEW device ids (`docs/06-footguns-and-future-work.md` §1 "Daemon crash + mounted filesystems").

### Design sketch
- Library support is **already present** — verified in `~/.cargo/registry/src/index.crates.io-*/libublk-0.4.5/src/`: `sys::UBLK_F_USER_RECOVERY` and `UBLK_F_USER_RECOVERY_REISSUE` are accepted ctrl flags (`ctrl.rs`), `UblkFlags::UBLK_DEV_F_RECOVER_DEV` exists (`lib.rs`), `UblkCtrl::start_user_recover()` is public, and `run_target` routes the recover path (ends with END_USER_RECOVERY instead of start_dev). The builder is `#[derive(Setters)]`, so `.ctrl_flags(...)` is available even though `crates/ferraidd/src/array_target.rs::run_vdev_device` doesn't set it today. **No libublk upgrade needed.**
- Flow: (a) create devices with `.ctrl_flags(libublk::sys::UBLK_F_USER_RECOVERY as u64)`; (b) persist per-vdev dev ids (natural home: a small additive field on the mirrored `ArrayMeta`/`MemberMeta`, or a separate lightweight runtime record in the same tail region — coordinate with §2's cursor field if both land around the same time, since both want a small durable per-member value); (c) on daemon start, if recorded devices still exist, rebuild each `UblkCtrl` with `.id(recorded_id)` + `.dev_flags(UblkFlags::UBLK_DEV_F_RECOVER_DEV)` and drive `start_user_recover()` + the recover lifecycle instead of ADD_DEV; else fall back to fresh creation.
- Sequencing: the coordinator must finish crash recovery (`recover()`) before queues start serving reissued IO — keep the existing `coordinator::spawn`-before-devices order in `array_target.rs::start_array`.

### Files to touch
`crates/ferraidd/src/array_target.rs`, `crates/ferraidd/src/cli_daemon.rs`, dev-id persistence (§2's cursor field or a new small record), conformance test, `docs/03-libublk-and-io.md` + `docs/06`.

### Acceptance criteria
- [ ] Conformance test (VM, root): start array, mkfs.xfs + mount a vdev, `kill -9` the daemon (see `DaemonChild::kill9` in `crates/ferraid-test/tests/array_conformance.rs`), restart the daemon, assert the SAME `/dev/ublkbN` comes back and the mounted filesystem resumes IO without remount (write + fsync a file post-recovery).
- [ ] Existing suites unaffected: `just conformance array` still green (note `array_unclean_restart_recovers` currently asserts devices *disappear* after kill -9 via `wait_devices_gone` — it must be updated to the new contract).

### Traps
- The recovery flow requires queue count, depth, and params to match the dead device **exactly** — today's values are `nr_queues(1)`, `depth(64)` and the `ublk_param_basic` block in `run_vdev_device`; derive both create and recover paths from one shared constant/params fn so they cannot drift.
- Stale state: recorded dev ids may refer to devices that no longer exist (machine rebooted) — probe and fall back to ADD_DEV cleanly.

## 5. Background settlement (lazy intent clear) — DONE

Landed with M2 as **dwell-based `clear_idle`**, following the brief's
mechanism/policy split. As built:

- Core mechanism (`crates/ferraid-common/src/array.rs::clear_idle(now_ticks,
  dwell_ticks)`): a per-region last-write tick map (`RefCell<BTreeMap<u64,
  u64>>`, stamped by `write()`), with **caller-injected logical time** — no
  wall clock in the core (the sim passes arbitrary ticks). Candidate pass:
  dirty on any writable log AND idle past the dwell. Then flush ALL data +
  parity once for the whole batch, and per region: take its stripe lock,
  **re-check idleness under the lock** (a write that landed after the flush
  re-stamped it and is skipped — its data may be unflushed), clear each
  writable member's own bit. Returns the count cleared.
- Daemon policy (`crates/ferraidd/src/coordinator.rs`): a background ticker
  thread sleeps `TICK_MS` (2 s) and feeds `CoordMsg::Tick` through the
  ordinary mailbox + doorbell (no ring timer needed); the handler calls
  `core.clear_idle(now_ms, DWELL_MS)` (10 s dwell). Wall-clock time exists
  only in that thread.
- Pinned by `crates/ferraid-sim/tests/intent_per_disk.rs`
  (`dwell_clear_semantics`, `clear_idle_skips_regions_written_after_flush`).

Ordering is still load-bearing if you touch it: flushes BEFORE clears (same
direction as `settle()` — clearing first reopens the write hole), and the
under-lock idleness re-check is what makes the flush cover everything that
gets cleared. Any change here is a write-path-ordering change: crash sweep +
fuzz + canary gates apply (ferraid-core-change skill §2/§5).

## 6. Smaller items (one-paragraph briefs)

**verify=always — REMOVED.** The old brief added a stricter read-verification mode against the per-granule blocksums. With the blocksum store deleted there are no hashes to verify against, and `VerifyMode` itself is gone from the core; reads are unverified by design (`docs/01-raid-scheme.md` §3). If read-time attribution ever matters again, RS error location (below) is the only remaining path — do not reintroduce a hash store in passing.

**Multi-queue vdevs.** `run_vdev_device` (`crates/ferraidd/src/array_target.rs`) pins `nr_queues(1u16)`. Bumping it requires per-queue `QueueBridge`s (today one bridge per vdev; replies are routed by tag only, and tags are per-queue, so >1 queue on one bridge would misroute). The coordinator is queue-count-agnostic — unchanged. Measure single-queue throughput first (fio against a vdev); do not bother without evidence the queue thread is the bottleneck.

**Zero-copy / buffer pools on the IO path.** `BufPool` exists (`crates/ferraid-common/src/blockdev.rs`) but nothing on the hot path uses it: `ArrayCore::write` allocates several per-op `AlignedBuf`s and `vd_io_task` copies every guest write into a fresh one. Measure copies/allocations first (perf or a counting allocator); then thread a pool through the coordinator's op handling. Do not change `AlignedBuf` semantics — io_uring needs stable addresses.

**Scrub/rebuild rate limiting.** Only step-budget pacing exists (`run_rebuild` steps 16 granules per call, `run_scrub` 32, back-to-back). Add a token bucket in the coordinator drivers (`crates/ferraidd/src/coordinator.rs`) — time lives in the daemon, so this must NOT go into core step functions. Config knob: granules/sec.

**ddmin schedule minimization + cargo-fuzz parser targets.** Harness polish (`docs/05-simulation-and-testing.md` §4 "Known harness limitations"): seeds are already tiny repro tokens, so ddmin is nice-to-have. Higher value: coverage-guided `cargo-fuzz` targets for the pure parsers — `svp.rs::open_page`, intent header decode (`intent.rs`), anchor decode (`meta_region.rs::probe_anchor`/`decode_anchor`), mirrored-config slot decode (`config_store.rs::read_slot`, including the embedded `serde_json` blob), and RPC line decode (`rpc.rs` / line-delimited JSON in `ipc.rs`) — each takes `&[u8]` and must never panic.

**RS single-error location for P=2.** With no content hashes, this is now the ONLY possible attribution path for silent corruption. For one corrupt member, hypothesize each member in turn as the liar, erasure-decode with it erased, re-encode, and accept the unique hypothesis consistent with the spare parity equation — the math and why it's sound (unique for t ≤ ⌊P/2⌋) is in `docs/01-raid-scheme.md` §3 "Why P erasures but only ⌊P/2⌋ unknown errors?". `reed-solomon-simd` exposes only encode + erasure-decode, so build the check from re-encoding. Costs an O(N+P) decode+re-encode per hypothesis per stripe position and helps only at P≥2 (P=1 stays fundamentally unattributable) — low priority; it would slot into `scrub_step`'s inconsistent-codeword branch as evidence BEFORE the default trust-data-rewrite-parity policy, and any such change is a scrub-policy change (scrub_consistency + fuzz + canary gates).

## 7. Virtual-slot parity width (grow/shrink without full resync)

### Problem
Today, adding or removing a *data* disk changes N (the data-disk count),
and because RS parity coefficients depend on N, that invalidates **every**
existing parity byte: `pool_admin.rs` marks every parity intent log
ALL-DIRTY and the next `start` performs a full parity resync (reads every
data disk in full). That's correct but expensive, and it means an operator
can't casually add one disk to a large array without paying for a full
resync of everything.

### Design sketch
- Construct `ParityCode` at a **fixed virtual width** (e.g. 16 data slots)
  chosen at `create` time, independent of how many data disks are actually
  populated. Members carry an explicit **slot index** in `ArrayMeta`
  (new field on `MemberMeta`, alongside `guid`/`name`/`role`/`state`);
  empty slots are implicit all-zero shards — no disk backs them, no IO, no
  memory (a shared static zero buffer serves every empty slot in encode and
  reconstruct paths).
- **Adding a disk into an already-zeroed slot is free**: a zero shard
  contributes nothing to any parity byte (XOR/RS linearity), so occupying a
  previously-empty slot with a fresh (all-zero) disk changes no parity byte
  anywhere — no resync needed, only a config commit recording the new
  member's slot.
- **Adding a disk with pre-existing content is an incremental fold-in**:
  `parity ^= encode_delta(slot, content)`, done region-by-region under the
  existing stripe locks + intent marks so a crash recovers with the same
  machinery recovery already uses (mark region dirty, apply the delta,
  clear when durable) — cost is O(new disk), not O(whole array). Removing a
  *readable* disk is the mirror fold-out: subtract its contribution the
  same way, then its slot becomes implicitly zero again.
- A durable **per-member fold cursor** in the mirrored config (conservatively
  lagging behind actual progress, same durability discipline as §2's
  rebuild cursor) tells degraded reads whether a given slot is folded in
  below a given offset — needed because a fold-in is itself a resumable
  background sweep, and reads/rebuilds/scrub must know which regions of the
  new disk's contribution are already reflected in parity vs. still
  pending.
- Cost analysis for full-encode sweeps (recovery/scrub/full reconstruct):
  they now process `width/N` more bytes of zeros for the unoccupied slots —
  CPU-only (empty slots have no disks, so no IO), using the shared static
  zero buffer (no extra memory). Those sweeps are HDD-bound (~200 MB/s)
  vs. GB/s SIMD encode, so the wall-clock impact of processing the extra
  zero slots is ~nil. If it ever matters, encode-delta linearity
  (`parity.rs`, pinned by the `encode_is_linear` proptest) lets a full
  encode be composed from per-occupied-slot sparse encodes instead of a
  dense N-wide one.

### Limits (be upfront about these — don't oversell the feature)
- **Changing P (parity-disk count) still requires a full recompute.**
  Parity shards are real content, not implicit zero, and Reed-Solomon
  coefficients depend on the *recovery* count (how many parity members
  exist), not just the virtual width. Adding/removing a parity disk is
  unaffected by this design — it's still the existing full-resync path.
- **Benchmark `reed-solomon-simd` at the chosen virtual width (e.g. 16)
  before committing.** The `parity_throughput` `#[ignore]`d smoke in
  `crates/ferraid-common/src/parity.rs` already exists for this — extend it
  to a fixed-16-slot mostly-empty configuration and confirm throughput
  doesn't regress before building the rest of this feature.

### Prerequisites
- `slot: u32` (or similar) field on `MemberMeta`, validated in
  `ArrayMeta::validate` (unique per role, `< width`).
- Geometry checks: `ArrayLayout`/`required_parity_len` need a width concept
  distinct from populated-member count.
- The fold cursor (durable, mirrored-config-backed, same pattern as §2).

### Constraint (do not violate)
The write path (`ParityCode::encode_delta`) is **already width-independent**
— it operates on whatever data/parity slices it's given, with no assumption
that all N slots are populated. Keep it that way: this feature is additive
on top of the existing write path, not a rewrite of it. Any change here
that touches `encode`/`encode_delta`/`reconstruct` needs the full
`ferraid-core-change` skill treatment (sim tests, crash sweep, fuzz,
canary) — this is squarely a write-path and recovery-affecting change.

## Definition of done (every feature above)

- [ ] Sim test(s) in `crates/ferraid-sim/tests/` proving the feature AND its crash behavior; `cargo test` green on the host (repo root, ~5 s warm; expect `test result: ok` for every suite).
- [ ] Conformance test in `crates/ferraid-test/tests/` if the feature is daemon-visible; `just conformance <filter>` green (VM + root).
- [ ] `docs/04-on-disk-formats.md` updated for any format/config change; the corresponding `docs/06-footguns-and-future-work.md` gap entry removed or amended.
- [ ] The ferraid-validate skill ladder run for the change class (core / daemon / format).
- [ ] If core-touching: `just fuzz --iters 200` green (record the seed), plus the crash sweep (`cargo test -p ferraid-sim --test crash_recovery_sweep`) for any write-path ordering change — see `docs/06` §4 rules.
- [ ] Core rules held: no `RefCell` borrow across `.await`, no spawn/wall-clock/OS entropy/HashMap-order dependence in `ferraid-common`, long work is a resumable `step()` function.
