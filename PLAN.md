# ferraid: Reed-Solomon parity RAID with pass-through data disks — implementation plan

## Context

ferraid today has a proven ublk ramdisk (`crates/ferraidd/src/ramdisk.rs`, libublk 0.4.5 + smol) and pure
geometry math, but no parity, no checksums, no config, no multi-disk anything. This iteration builds the full
system around a **pivot from DESIGN.md's striping scheme** to a SnapRAID-style-but-realtime design:

- **Data disks**: each exposed 1:1 as its own ublk device (`/dev/ublkbN`), formatted XFS by the user, IO passed
  through unmodified. **Zero ferraid metadata on data disks** — an ejected disk mounts normally anywhere.
- **Parity disks**: daemon-internal (no ublk device). Parity is **positional**: parity byte at offset X is an
  XOR/Reed-Solomon codeword over byte X of every data disk (shorter disks zero-extended; parity disks must be
  ≥ the largest data disk). Parity disks carry ferraid superblocks (they are wholly ours).
- **SSDs** (1..N, mirrored): XXH3-128 **blocksum files** (per-granule hashes covering data AND parity disks)
  plus a **write-intent log** (dirty-region bitmap) for crash recovery.

Key findings that shape the plan (verified against libublk 0.4.5 source):
- **monoio is out.** libublk is hard-wired to smol + one thread-local io_uring per queue thread; monoio wants to
  own its thread and pins an incompatible `io-uring` crate (0.6.4 vs 0.7.9). The dead `IoUringBlockDevice` gets
  deleted. Backing-disk IO uses libublk's own blessed pattern (its `examples/loop.rs`): backing fds registered as
  fixed files in `dev.tgt.fds`, raw `io_uring` opcodes submitted on the **same ring** via
  `ublk_submit_sqe_async(sqe, UblkUringData::Target as u64)`.
- **Project rule (memory)**: never rewrite the working async ublk internals — wrap/extend the ramdisk.rs pattern.
- Parity is bytewise-linear, so a 4 KiB write needs only a 4 KiB parity RMW (encode-the-delta, XOR onto old
  parity). Hashes are NOT bytewise — sub-granule writes must read the rest of the granule to rehash. Writes to
  *different* data disks at the *same* offset contend on the same parity bytes → cross-device serialization is
  the central concurrency problem.

## Locked decisions (user-confirmed)

1. **Write hole**: intent log (mdraid-bitmap style) now; full SSD data journal later as opt-in write-back mode
   (ack once mirrored on 2+ SSDs). Design interfaces so the journal slots in; do not build it now.
2. **Hash granule**: configurable at create time (power of 2), **default 64 KiB**.
3. **Data disks metadata-free**; identity via config (`/dev/disk/by-id`) + XFS UUID content check.
4. **Scope**: full feature set — pass-through → parity → blocksums → intent-log recovery → degraded reads +
   rebuild → scrub → deterministic fault-injection fuzz harness.
5. Hashing: **XXH3-128** (`xxhash-rust`), supersedes DESIGN.md's BLAKE3. RS via `reed-solomon-simd` (P≥2),
   XOR fast path (P=1).
6. Coding rules (kept from DESIGN.md): no `dyn Trait`, generics + monomorphization; minimal allocations on hot
   paths (pooled aligned buffers); few purposeful traits.

## Architecture

### Threading & coordination (the central design)

- **Per data disk**: one ublk device = 1 control thread + 1 queue thread (nr_queues=1 for v1), structured
  exactly like `ramdisk.rs`/loop.rs: per-tag smol tasks + `wait_and_handle_io_events`, backing fd as fixed file.
- **One coordinator thread** owns all shared mutable state: parity-disk fds, SSD fds (intent log + blocksum
  store), blocksum RAM cache, intent-log RAM state, stripe-range lock table, device health. It runs its own
  io_uring (created via libublk's thread-local ring helpers on a non-ublk thread) + smol LocalExecutor, and is
  woken by an **eventfd doorbell** polled on its ring; queue threads send requests via SPSC mailboxes
  (e.g. crossbeam `ArrayQueue`) + doorbell write, and receive completions the same way (per-queue return
  mailbox + eventfd, or completion routed through the tag task's waker).
- **Fast path split**: healthy READs execute entirely on the owning queue thread (own ring, own fd). WRITEs,
  FLUSHes, verified reads' hash lookups, degraded reads, rebuild, and scrub all route through the coordinator.
  Rationale: one serialization point makes intent-log ordering, parity RMW locking, and crash reasoning
  tractable; archival workloads don't need a sharded write path in v1 (sharding is a later optimization).

### Write path (data disk i, range R)

1. Queue thread forwards the write (buffer + off/len) to the coordinator.
2. Coordinator acquires the **stripe-range lock(s)** covering R (sharded async range locks; granularity =
   hash granule).
3. **Intent mark**: if any containing region (default 64 MiB) is clean → set dirty in RAM, write the intent-log
   page to every SSD, `fdatasync` them, then proceed. Already-dirty regions cost zero IO (steady state).
4. Read **old data** at the granule-aligned expansion of R from disk i (needed for parity delta AND rehash).
   Read **old parity** at R from each parity disk.
5. Write new data to disk i; compute `delta = old ⊕ new`; for each parity disk j write
   `P_j ⊕ RS_coef(j,i) ⊗ delta` at R. Data + parity writes issue concurrently.
6. Update XXH3 blocksums for touched granules (data disk i + all parity disks) in the RAM cache (dirty-tracked;
   persisted lazily / at settlement — NOT per write).
7. **Ack** to ublk when data AND parity writes have completed (not fsynced — durability is FLUSH's job).
   Conservative choice: an acked write survives immediate whole-disk death. (A `fast-ack` mode acking after the
   data write alone is a possible later option; the write-back journal milestone supersedes it anyway.)
8. Release locks. **Settlement** (background, lazy): when a region has been write-idle, fdatasync data+parity
   disks, flush that region's dirty blocksum pages to SSDs, then clear the region's dirty bit (lazily batched).

### Read path

- Pass-through read on the queue thread. **Verify modes**: `off` | `aligned` (default — verify only granules the
  read fully covers; zero read amplification) | `always` (expand every read to granule boundaries and verify;
  paranoid). Hash lookups go to the coordinator; mismatch escalates to the arbitration path (below).

### FLUSH (guest fsync on device i)

- Routed through the coordinator: `fdatasync(data disk i)` only, plus any not-yet-durable parity writes for
  stripes written on disk i are fdatasync'd on the parity disks too (both are cheap fan-out fsyncs on the
  coordinator ring). Blocksum/intent SSD state does NOT need flushing here — dirty regions already cover
  crash recompute. This honors the block contract (acked writes durable after FLUSH) without SSD IO per flush.

### Degraded mode, rebuild

- Health state machine per disk: `healthy → suspect → failed → rebuilding`. Read/write IO errors mark failed
  (configurable thresholds for suspect).
- **Degraded read** (failed data disk d, range R): coordinator reads R from all surviving data disks + parity,
  RS-reconstructs d's bytes (erasure decode, position known), verifies against blocksum, returns. Writes to a
  failed disk's device: fail with EIO in v1 (array serves other disks; the failed device goes read-only... 
  actually simplest v1: the ublk device for a failed disk serves reconstructed reads, rejects writes).
- **Rebuild** (`ferraid replace`): background resumable cursor; per granule: reconstruct from peers + parity,
  verify blocksum, write to replacement, update blocksums; takes stripe-range locks so live IO coexists;
  rate-limit hook.
- \>P failures: array-wide read-only + loud status.

### Crash recovery at assembly

1. Validate parity-disk superblocks, SSD file headers, intent-log pages (self-verifying; mirror-reconcile by
   epoch/seqno across SSDs — newest valid wins).
2. Clean-shutdown flag set → fast path, done.
3. Else: union of dirty regions (from SSD fine bitmap; fall back to the coarse on-parity-disk bitmap if all SSDs
   are dead; worst case = full resync). For each dirty region: read all data disks' region contents, recompute +
   rewrite parity, recompute + rewrite blocksums, fdatasync, clear bit. Report (never auto-widen) any
   discrepancy found *outside* dirty regions.

## On-SSD / on-parity-disk formats

All ferraid metadata uses **self-verifying pages (SVP)**: 4 KiB pages, header = magic, format version, page role,
array UUID, monotonic epoch/seqno, payload; trailer = XXH3-128 of the whole page (seed 0). A torn page simply
fails validation → fall back to mirror copy / A-B slot / recompute-from-disks; corruption of metadata is thereby
always attributed to the metadata file itself, never confused with disk corruption.

- **Blocksum file** (one per SSD, identical mirrors): superblock page (geometry, granule size, per-disk table
  offsets, disk UUID table, feature flags reserving journal bits) in **A/B slots** (write alternating, pick
  newest valid). Then per-disk tables: flat arrays of 16-byte XXH3-128 entries, one per granule, packed into SVP
  pages (~253 entries/page). Tables append on disk-add; entries never move. Special hash value reserved for
  "unknown/never-written". RAM: budgeted cache (default ~1-2 GiB, LRU on clean pages, dirty pages pinned until
  settlement flush) — full residency optional for small arrays. 8×20 TB + 2 parity @ 64 KiB ≈ 50 GB on SSD.
- **Intent log** (per SSD, mirrored): dirty-region bitmap, region default 64 MiB (≈ recovery recompute of
  ~64 MiB × N_data reads per region; ~40 KiB bitmap per 20 TB disk — trivially cacheable, whole bitmap
  rewritten via A/B page slots on transition batches). Clean-shutdown flag lives here. Ordering contract:
  mark-dirty durable on all SSDs **before** the first data/parity write into a clean region lands; clear only
  after data+parity+blocksums for the region are durable.
- **Parity-disk superblock** (4 KiB SVP at offset 0 of each parity disk; parity data region starts at 1 MiB):
  array UUID, disk UUID, role/slot, geometry, generation counter, pointer/size of the **coarse intent bitmap**
  (super-regions, ~16 GiB units, small enough that its writes are rare) that survives total SSD loss.
- **Config file** (JSON, host filesystem): array UUID, data disks (by-id path + XFS UUID), parity disks, SSD
  paths, granule size, parity mode, verify mode, tunables.

### Corruption arbitration (read/scrub hash mismatch decision tree)

1. Blocksum page fails self-validation → **blocksum file corrupt**: reconcile from SSD mirror; else recompute
   that page's hashes from disks (after checking parity consistency), rewrite. Log.
2. Region dirty in intent log → **expected crash residue**, not corruption: recompute via recovery path.
3. Clean region, valid page, data-granule hash mismatch on disk d → treat d as erasure, RS-reconstruct from
   peers + parity, hash the reconstruction:
   - matches stored blocksum → **disk d corrupt**; rewrite reconstructed data; log + count.
   - doesn't match → hypothesis-test (P≥2: try each single-erasure hypothesis; use other disks' blocksums as
     locators). Undecidable / beyond tolerance → report, mark region suspect, never "repair" ambiguously.
4. All data blocksums verify but parity granule hash mismatches / stripe inconsistent → **parity corrupt**:
   recompute parity from data, rewrite.
5. Whole-disk systematic divergence (ejected disk written elsewhere & reinserted — many mismatches, disk
   internally consistent) → flag disk `diverged`, array read-only for that disk; operator chooses
   `ferraid resync --trust-data <disk>` (recompute parity/blocksums from disk) or `--trust-array` (rebuild disk).

RS capability facts the code must respect: with P parity disks and blocksums as **error locators**, up to P
located corruptions are correctable (erasure decode). Without location, XOR (P=1) only detects; blocksums are
what make P=1 repair sound.

## Crate & module layout

- **`ferraid-common`** — becomes the pure core library (host-buildable, no Linux deps):
  - `blockdev.rs`: the one core trait (async fns, no dyn):
    `BlockDev { len_bytes(); read_at(&self, off, &mut AlignedBuf); write_at(&self, off, &AlignedBuf); flush(&self) }`
    + `DevError { Io{transient}, Dead, ... }` + pooled `AlignedBuf` (stable address across await — io_uring-safe).
  - `layout.rs`: granule/region/stripe math (replaces striping `geometry.rs`).
  - `parity.rs`: XOR + RS encode/reconstruct/**delta** APIs.
  - `blocksum.rs`, `intent.rs`, `format/` (SVP pages, superblocks, headers), `arbitrate.rs`, `recovery.rs`,
    `scrub.rs`, `array.rs` (write orchestrator + range locks + health), `config.rs`. Keep `rpc.rs`, `DeviceId`.
  - **No `spawn`, no wall clock, no ambient time** in core: concurrency via `join!`/`FuturesUnordered`;
    long-running work (recovery/rebuild/scrub/settlement) exposed as resumable `async fn step()` driven by the
    shell — this is what makes deterministic host simulation possible.
- **`ferraid-sim`** (new, host-only): `SimDev` (durable/volatile split, fault plans, power-cut/process-kill),
  deterministic `SimExecutor` (seeded task-pick, step counter, logical timers), workload generator, oracle,
  fuzz runner binary, canary features.
- **`ferraidd`** (Linux shell): keeps `ramdisk.rs` untouched; adds `passthrough.rs` (loop.rs-pattern target),
  `uring_dev.rs` (Linux `BlockDev` impl via same-ring SQEs), `coordinator.rs` (mailboxes + doorbell + reactor),
  `array_target.rs` (N ublk devices → core), CLI (`create/start/stop/status/scrub/fail/replace`).
- **`ferraid-test`** (VM conformance): extend `DeviceProvider` (`crates/ferraid-test/src/device.rs`) with
  `PassthroughProvider`, `ArrayProvider`; reuse `fs.rs`/`workload.rs`/`conformance.rs` as-is.
- **Delete**: `ferraid-common/src/array/device_iouring.rs`, `DataDevice`/`ParityDevice` traits, striping math in
  `geometry.rs`, `monoio` + direct `io-uring` + `futures` workspace deps.
- **Workspace**: add `default-members = ["crates/ferraid-common", "crates/ferraid-sim"]` so bare `cargo test`
  works on the macOS host; VM recipes use `--workspace`.

## Milestones

Each ends runnable + verifiable. Sizes S/M/L. Fan-out notes: M0 ∥ M1 immediately; M2 ∥ M3 after M0; M7/M8 partly
parallel; M10 ∥ M9 after M8. Use Sonnet subagents for code-reading subtasks during execution.

- **M0 — Core+sim foundations, purge, docs (M)**: `BlockDev` trait + `AlignedBuf`; `ferraid-sim` primitives
  (SimDev + SimExecutor + seed-splitting, ChaCha8Rng — `SmallRng` banned in sim); delete dead code/deps; rewrite
  DESIGN.md to this scheme; workspace `default-members`. **Test**: SimDev physics self-tests (ack-then-crash
  loses, ack-flush-crash keeps, torn-write subsets, seeded determinism); host `cargo test` green on macOS.
- **M1 — Single-disk ublk pass-through with real same-ring IO (M)** *(the biggest unknown — de-risk first)*:
  `passthrough.rs` + `uring_dev.rs` (READ/WRITE/FSYNC SQEs, fixed files); `ferraidd test-passthrough`;
  **spike**: standalone coordinator reactor (ring on non-ublk thread + eventfd doorbell round-trip).
  **Test**: existing ext4/xfs conformance via `PassthroughProvider` in VM; durability smoke (write, sync,
  stop, scan backing file).
- **M2 — Parity engine (S)**: XOR + `reed-solomon-simd` + delta-update API. **Risk**: if the crate exposes no
  per-shard coefficients for deltas, fall back to hand-rolled GF(2^8) mul tables or `reed-solomon-erasure` for
  the RMW path (full encode stays on reed-solomon-simd). **Test** (host): proptest — erase ≤P shards ↔
  reconstruct roundtrip; delta ≡ full re-encode; shard-size constraints pinned; criterion bench recorded.
- **M3 — Blocksum store + SVP formats (M)**: hashing, cache w/ dirty tracking, SVP page codec, A/B headers.
  **Test** (host): granule edge math; persist→crash-mid-write→reload never accepts garbage (sim SSD);
  fuzz-corpus seeds saved.
- **M4 — Array core: multi-device write orchestration (L)**: orchestrator entry points (`read/write/flush` per
  vdev), range locks, parity RMW, blocksum updates, zero-extension for unequal sizes; intent log stubbed.
  **Test** (host sim): seeded random workloads incl. cross-vdev same-offset conflicts, 3+1 & 4+2; full-array
  verifier (backdoor: recompute parity+hashes from durable snapshots) + model read-back. Clean-shutdown only.
- **M5 — Intent log + crash recovery (M)**: dirty-region marking/clearing per ordering contract; recovery as
  resumable steps; clean-shutdown flag. **Test** (host): **exhaustive crash-point sweep** — fixed ~40-op
  workload, power-cut at every executor step k, recover, assert invariants 1–3, 6 (below).
- **M6 — ublk array shell + config + CLI (L)**: N ublk devices → coordinator → core; JSON config; `ferraid
  create/start/stop/status` (status via unix-socket RPC using existing `rpc.rs`); README quickstart.
  **Test** (VM): `ArrayProvider` conformance — mkfs+mount+workload on all N devices concurrently, clean
  restart, re-verify; **eject test**: stop daemon, loop-mount a backing file directly, files readable as plain
  XFS. Unclean-restart recovery test (needs M5).
- **M7 — Degraded reads + rebuild (M)**: health state machine, reconstructing reads, `ferraid fail/replace`,
  resumable rebuild. **Test**: host sim — kill ≤P disks mid-workload, reads stay model-correct; kill P+1 →
  clean read-only failure, never wrong data; rebuild → full verify. VM — fail backing device mid-workload via
  debug RPC, verify, replace, re-verify.
- **M8 — Scrub + repair (M)**: full-pass resumable scrub using the arbitration tree; rate limit; status
  integration; `ferraid scrub`. **Test**: host sim — injected silent corruption (within tolerance) detected,
  attributed to the right device, repaired; beyond tolerance reported not "repaired". VM — `dd` garbage into a
  backing file, scrub detects+repairs, files verify.
- **M9 — Fault-injection fuzz harness, capstone (L)**: full schedule generator (IO bursts, crashes, corruption,
  disk fail/replace, scrubs, fault plans incl. lying write cache), oracle + invariants, runner binary
  (`--seed/--iters/--duration/--config`), **schedule-level ddmin shrinking** (serialize `Vec<Event>`, replay,
  minimize), **canary bugs** behind `--features canary` (skip intent mark; wrong RS coef; ack before parity;
  skip rehash) each provably caught; cargo-fuzz targets for pure parsers (SVP pages, headers, config, RPC).
  **Test**: `just fuzz` (200 seeds/60 s) green; ~25-seed smoke inside `cargo test -p ferraid-sim`.
- **M10 — VM end-to-end fault tests + docs (M)**: kill-recover (SIGKILL daemon mid-workload w/ fsync manifest;
  lazy-umount caveat), degraded/eject/scrub-repair CI tests; dm-flakey EIO-storm + dm-dust bad-sector tests
  (nightly tier — check dm-dust module availability in the Lima kernel); final README/DESIGN pass.

### Fuzz oracle invariants (checked after every crash→recover cycle)

1. **Durability**: every sector-value committed by a completed FLUSH (flush watermark = acks at flush *issue*)
   reads back exactly, or a legally-later acked value — or the disk is reported failed. Never anything else.
2. **Parity consistency** everywhere outside dirty regions (dirty set empty after recovery).
3. **Blocksums match durable data** under the same qualifier.
4. **Injected corruption** within tolerance: detected on read/scrub, correctly attributed, repaired to
   pre-corruption bytes; beyond tolerance: reported unrecoverable, no fabrication.
5. **Degraded**: ≤P dead disks — invariant 1 still holds via reconstruction; >P — clean failure.
6. **Recovery terminates** (step budget) and **never widens damage** (post-recovery diffs confined to
   dirty-regions ∪ logged repairs). Needs a small `#[cfg(feature = "sim-introspect")]` surface on core
   (dirty-region enumeration, repair event log) — built in from M4, not retrofitted.

SimDev model (M0): per-sector volatile cache with ack seqnos; flush moves acks<watermark to durable;
spontaneous destage between steps; power-cut keeps a random per-sector subset (torn writes emerge naturally);
process-kill keeps the cache; `DropWrite` fault = lying cache. Payloads derived as `hash(op_id, sector)` so the
oracle stores only op ids. Discard/TRIM: **not advertised** on ublk devices in v1 (XFS `nodiscard` guidance).

## Test pyramid & justfile

- `just host-test` *(new)*: macOS host, seconds — core unit+proptest, sim self-tests, array sim suites, crash
  sweep, fuzz smoke w/ canaries.
- `just test` / `just ci`: VM — workspace build + all host tests + clippy + fmt.
- `just conformance`: VM+root — ramdisk, passthrough, array, eject, kill-recover, degraded, scrub-repair.
- Nightly: `just soak` (hours, adversarial sim config), `just fuzz-formats` (cargo-fuzz), `just
  conformance-faults` (dm-flakey/dm-dust). Plus `fuzz`, `fuzz-repro <seed>`, `fuzz-min <case>` recipes.

## Risks / open questions (tracked, not blocking)

1. Same-ring backing IO at depth under real load — M1 exists to retire this first.
2. RS delta coefficients from `reed-solomon-simd` — M2 fallback plan stated above.
3. Coordinator single-thread throughput — acceptable for archival v1; shard later if benchmarks demand.
4. `UBLK_F_USER_RECOVERY` (daemon crash while mounted → reattach) — out of scope; M6 shell must not preclude it.
5. Blocksum RAM budget vs huge arrays — budgeted cache from M3 avoids the trap.
6. Write-back journal (later milestone) reserves format feature flags + ack-path hooks now (M3/M4 interfaces).

## Verification (end-to-end)

1. Every milestone's listed tests green at its close; `just host-test` stays seconds-fast.
2. After M6: full VM demo — `ferraid create` (2 data + 1 parity on loop devices + 1 SSD file), `start`, mkfs.xfs
   both devices, run workload, `stop`, eject-mount one data disk read-only on the host VM, verify files.
3. After M9: `just fuzz` 200 seeds green; all canaries caught; a deliberately-broken invariant (e.g. comment out
   intent mark) is caught within the smoke budget.
4. After M10: kill-recover + degraded + scrub-repair conformance green in CI tier; dm-* suite green nightly.
