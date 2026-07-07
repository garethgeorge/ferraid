# Ferraid Design Overview

Ferraid is a userspace parity RAID for Linux, built on the **ublk** kernel
interface. Unlike traditional striped RAID, ferraid keeps each data disk a
plain, independently mountable filesystem and holds redundancy in
daemon-internal parity disks — a SnapRAID-style layout made real-time. It
targets large archival arrays of spinning disks and integrates with the
[Backrest](https://github.com/garethgeorge/backrest) backup ecosystem.

This document is the stable architecture reference. For the build-out roadmap
and current status see **PLAN.md** and **TASKS.md**.

## Overview

Ferraid presents each **data disk** 1:1 as its own ublk device
(`/dev/ublkbN`). The user formats that device however they like (XFS is the
tested default) and ferraid passes IO through unmodified. There is **zero
ferraid metadata on data disks**: an ejected disk is a complete, ordinary
filesystem that mounts normally on any machine. This "eject-and-mount-anywhere"
property is a core design goal — losing the daemon never traps your data.

Redundancy lives in **parity disks**, which are daemon-internal (no ublk device
is exposed for them) and wholly owned by ferraid. Parity is **positional**: the
parity byte at offset `X` is a codeword (XOR for one parity disk, Reed-Solomon
for two or more) computed over byte `X` of *every* data disk. Data disks of
unequal size are **zero-extended** to the length of the largest; parity disks
must be at least as large as the largest data disk. Because the code is
byte-position aligned across disks, a small write touches only the same small
range of parity — no stripe geometry, no round-robin remapping.

A pool of **SSDs** (one or more, mirrored) holds the fast-changing metadata:

- **Blocksum files** — per-granule XXH3-128 hashes covering *both* data and
  parity disks, used for silent-corruption detection and as erasure locators.
- A **write-intent log** — a coarse dirty-region bitmap recording which regions
  may have in-flight parity, so a crash can be repaired by recomputing only
  those regions instead of the whole array.

### Planned: write-back SSD journal

The current write-hole strategy is the intent log (mdraid-bitmap style): cheap,
but a crash can require recomputing dirty regions. A later, opt-in **write-back
journal** mode will instead land each write in a mirrored SSD journal (acked
once durable on two or more SSDs) and settle to spinning disks in the
background, closing the write hole fully and improving small-write latency. It
is **not built yet**; the on-SSD formats and the write-path ack hooks reserve
feature flags and interfaces so it slots in without a format break.

## Architecture

Ferraid runs entirely in userspace via Linux **ublk** (kernel ≥ 6.0,
`ublk_drv` module) and uses **io_uring** for all backing-disk IO.

```
        data disk A            data disk B            data disk C
      /dev/ublkb0            /dev/ublkb1            /dev/ublkb2
      (plain XFS)            (plain XFS)            (plain XFS)
          │                      │                      │
      ublk_drv ← io_uring passthrough → ferraidd (queue thread per device)
          │                      │                      │
          └──────────────┬───────┴──────────────────────┘
                         ▼
              coordinator thread (single)
              owns: parity fds, SSD fds, blocksum cache,
                    intent-log state, stripe-range locks, health
                         │
        ┌────────────────┼─────────────────────┐
     parity disk(s)   SSD(s): blocksums    (no ublk device
     (ferraid-owned)  + intent log          for parity/SSD)
```

### Key technology choices

- **ublk** — mainline since Linux 6.0, io_uring-native, needs no custom kernel.
- **libublk 0.4.5 + smol**, with **one thread-local io_uring per queue thread**.
  Backing-disk IO is submitted on the **same ring** as the ublk commands, using
  libublk's own blessed pattern (its `examples/loop.rs`): backing fds are
  registered as fixed files in `dev.tgt.fds`, and raw io_uring opcodes are
  submitted via `ublk_submit_sqe_async(sqe, UblkUringData::Target as u64)` — the
  `Target` user_data bit distinguishes our completions from ublk's on the shared
  ring. The proven ublk lifecycle in `ramdisk.rs` is wrapped, never rewritten.
- **monoio is explicitly rejected.** libublk is hard-wired to smol and to one
  thread-local io_uring per queue thread; monoio insists on owning its own
  thread and runtime and pins an incompatible `io-uring` crate version (0.6.4 vs
  libublk's 0.7.9). The two cannot share a ring or a thread, so monoio is out.
- **XXH3-128** via `xxhash-rust` for blocksums, replacing the earlier BLAKE3
  choice. It is far faster than a cryptographic hash and 128 bits is ample for
  collision-safe corruption detection; ferraid's checksums are integrity
  locators, not a security primitive.
- **reed-solomon-simd** for the parity code when there are two or more parity
  disks (P ≥ 2), with a hand-tuned **XOR fast path** for the single-parity case
  (P = 1).

### Coding Guidelines

These rules keep the hot IO path tight and the core deterministically testable.

- **No dynamic dispatch.** Avoid `dyn Trait` and vtable indirection; use generic
  type parameters (`T: BlockDev`) and monomorphization. Core code is written
  against the `BlockDev` trait generically — never as trait objects — so the
  compiler inlines across the device boundary. `Box<dyn ...>` is doubly
  discouraged (allocation *and* dynamic dispatch).
- **Minimize allocations on hot paths.** Prefer reusable, pre-allocated buffers.
  IO buffers come from a per-thread `BufPool` of fixed-capacity, `BLOCK_ALIGN`
  (4096) aligned `AlignedBuf`s whose backing allocation never moves — a
  hard requirement for io_uring, whose buffers must stay put across the await.
- **Focused trait design.** Keep traits few and purposeful, each a clear
  abstraction boundary (a device; a parity engine) rather than fine-grained
  capability mixins. The core has essentially one device trait, `BlockDev`.

## Threading & coordination

This is the heart of the design. The concurrency hazard is that writes to
*different* data disks at the *same* offset contend on the *same* parity bytes,
so cross-device serialization is unavoidable somewhere. Ferraid concentrates it
in one place rather than distributing it.

- **Per data disk: one ublk device = one control thread + one queue thread**
  (`nr_queues = 1` in v1), structured exactly like `ramdisk.rs`/`loop.rs`:
  per-tag smol tasks driven by `wait_and_handle_io_events`, backing fd as a
  fixed file on that thread's ring.
- **One coordinator thread owns all shared mutable state**: parity-disk fds, SSD
  fds (intent log + blocksum store), the blocksum RAM cache, the intent-log RAM
  state, the stripe-range lock table, and per-disk health. It runs its own
  io_uring (created with libublk's thread-local ring helpers on a non-ublk
  thread) plus a smol `LocalExecutor`, and is woken by an **eventfd doorbell**
  polled on its ring. Queue threads submit requests over SPSC **mailboxes**
  (e.g. a crossbeam `ArrayQueue`) and ring the doorbell; completions travel back
  the same way (a per-queue return mailbox + eventfd, or routed to the waiting
  tag task's waker).
- **Fast-path split.** Healthy **reads execute entirely on the owning queue
  thread** (its own ring, its own fd — no coordinator hop). Everything that
  touches parity or shared state — **writes, flushes, verified-read hash
  lookups, degraded reads, rebuild, and scrub** — routes through the
  coordinator. A single serialization point makes intent-log ordering, parity
  RMW locking, and crash reasoning tractable. Archival workloads do not need a
  sharded write path in v1; sharding the coordinator is a later optimization if
  benchmarks demand it.

### Write path (data disk *i*, byte range *R*)

1. The queue thread forwards the write (buffer + offset/length) to the
   coordinator.
2. The coordinator acquires the **stripe-range lock(s)** covering *R* (sharded
   async range locks; granularity = the hash granule).
3. **Intent mark.** If any containing region (default 64 MiB) is clean, set it
   dirty in RAM, write the intent-log page to *every* SSD, `fdatasync` them, then
   proceed. Regions already dirty cost zero IO — the steady state.
4. Read **old data** at the granule-aligned expansion of *R* from disk *i*
   (needed both for the parity delta and to rehash the full granule), and read
   **old parity** at *R* from each parity disk.
5. Write new data to disk *i*. Compute `delta = old ⊕ new`. For each parity disk
   *j*, write `P_j ⊕ RS_coef(j, i) ⊗ delta` at *R*. Parity is byte-linear, so a
   4 KiB data write needs only a 4 KiB parity RMW. Data and parity writes issue
   concurrently.
6. Update the XXH3-128 blocksums for the touched granules (data disk *i* plus
   all parity disks) in the RAM cache, dirty-tracked. Blocksums are persisted
   **lazily at settlement**, not per write.
7. **Ack** to ublk once data **and** parity writes have completed — *not*
   fsynced. Durability is FLUSH's job (see below). This conservative ack means
   an acked write survives immediate whole-disk death. (A `fast-ack` mode that
   acks after the data write alone is a possible future option; the write-back
   journal supersedes it anyway.)
8. Release locks. **Settlement** runs lazily in the background: when a region has
   gone write-idle, `fdatasync` the data and parity disks, flush that region's
   dirty blocksum pages to the SSDs, then clear the region's dirty bit (batched).

**Ack contract:** an ack means *accepted*, not *durable*. Hashes are not
byte-linear, so a sub-granule write must read the rest of the granule before
rehashing — this is why step 4 expands to granule boundaries.

### Read path

Pass-through read served on the queue thread. **Verify modes:**

- `off` — no inline verification (rely on background scrub).
- `aligned` (default) — verify only the granules a read *fully* covers; zero
  read amplification.
- `always` — expand every read to granule boundaries and verify; paranoid.

Hash lookups go to the coordinator; a mismatch escalates to the corruption
arbitration path below.

### FLUSH (guest fsync on device *i*)

Routed through the coordinator: `fdatasync` data disk *i*, plus `fdatasync` on
the parity disks for any not-yet-durable parity writes belonging to stripes
written on disk *i*. Both are cheap fan-out fsyncs on the coordinator ring.
Blocksum and intent-log SSD state do **not** need flushing here — the dirty
regions already cover crash recompute. This honors the block contract (writes
acked before a FLUSH are durable once that FLUSH completes) without paying SSD
IO per flush.

## On-SSD / on-parity-disk formats

All ferraid metadata uses **self-verifying pages (SVP)**: 4 KiB pages whose
header carries a magic number, format version, page role, array UUID, and a
monotonic epoch/seqno, followed by the payload, with a trailer holding the
XXH3-128 (seed 0) of the whole page. A torn or corrupt page simply fails
validation, so metadata corruption is *always* attributed to the metadata file
itself and never confused with disk corruption — recovery falls back to a mirror
copy, the other A/B slot, or recompute-from-disks.

- **Blocksum file** (one per SSD, identical mirrors). A superblock page
  (geometry, granule size, per-disk table offsets, disk-UUID table, feature
  flags — including bits reserved for the journal) written into **A/B slots**
  (alternate on write, pick the newest valid). Then per-disk tables: flat arrays
  of 16-byte XXH3-128 entries, one per granule, packed into SVP pages
  (~253 entries per page). Tables append when a disk is added; existing entries
  never move. A reserved hash value means "unknown / never written". In RAM the
  cache is **budgeted** (default ~1–2 GiB, LRU over clean pages, dirty pages
  pinned until settlement flush); full residency is optional for small arrays.
  An 8×20 TB + 2 parity array at a 64 KiB granule is ≈ 50 GB of blocksums.
- **Intent log** (per SSD, mirrored). A dirty-region bitmap; region default
  64 MiB (recovery then recomputes ≈ 64 MiB × N_data reads per dirty region;
  the bitmap is ≈ 40 KiB per 20 TB disk — trivially cacheable, rewritten via A/B
  page slots on transition batches). The **clean-shutdown flag** lives here.
  **Ordering contract:** the mark-dirty must be durable on all SSDs *before* the
  first data/parity write into a clean region lands; the bit is cleared only
  *after* the region's data, parity, and blocksums are all durable.
- **Parity-disk superblock.** A 4 KiB SVP at offset 0 of each parity disk (the
  parity data region starts at 1 MiB): array UUID, disk UUID, role/slot,
  geometry, a generation counter, and the pointer/size of a **coarse intent
  bitmap** (super-regions of ~16 GiB, so its writes are rare). This coarse
  bitmap survives total SSD loss — worst case a full resync.
- **Config file** (JSON, host filesystem): array UUID; data disks (each a
  `/dev/disk/by-id` path plus its XFS UUID for a content identity check); parity
  disks; SSD paths; granule size; parity mode; verify mode; and tunables.

### Corruption arbitration (read/scrub hash-mismatch decision tree)

When a hash does not match, ferraid decides *what* is wrong before touching
anything:

1. **Blocksum page fails self-validation** → the blocksum *file* is corrupt.
   Reconcile from the SSD mirror; failing that, recompute the page's hashes from
   the disks (after checking parity consistency) and rewrite. Log.
2. **Region is dirty in the intent log** → this is *expected crash residue*, not
   corruption. Recompute via the recovery path.
3. **Clean region, valid page, data-granule hash mismatch on disk *d*** → treat
   *d* as an erasure at a known position, RS-reconstruct it from peers + parity,
   and hash the reconstruction:
   - matches the stored blocksum → **disk *d* is corrupt**; rewrite the
     reconstructed data; log and count.
   - does not match → hypothesis-test (with P ≥ 2, try each single-erasure
     hypothesis, using other disks' blocksums as locators). If undecidable or
     beyond tolerance → report, mark the region suspect, and **never "repair"
     ambiguously**.

   Members whose stored hash is still UNKNOWN (a granule never written) may
   serve as *present shards* in the reconstruction rather than blocking it —
   every repair stays gated on the reconstruction matching the mismatched
   member's **stored** hash, so a corrupt unknown shard poisons the result
   detectably (2⁻¹²⁸ false-accept) and the stripe falls through to
   *unrecoverable* rather than being "repaired" wrongly.
4. **All data blocksums verify but a parity granule's hash mismatches / the
   stripe is inconsistent** → **parity is corrupt**; recompute parity from the
   data and rewrite.
5. **Whole-disk systematic divergence** (an ejected disk written elsewhere and
   reinserted — many mismatches, yet the disk is internally consistent) → flag
   the disk `diverged` and make the array read-only for it. The operator chooses
   `ferraid resync --trust-data <disk>` (recompute parity/blocksums from the
   disk) or `--trust-array` (rebuild the disk from the array).

**Reed-Solomon capability facts the code must respect.** With P parity disks and
blocksums acting as **error locators**, up to P *located* corruptions are
correctable (erasure decoding, where the error positions are known). Without
location information, XOR (P = 1) can only *detect* a mismatch, not repair it —
it is the blocksums that make single-parity repair sound by identifying which
disk is wrong.

## Degraded mode, rebuild, scrub, recovery

### Degraded reads and rebuild

Each disk runs a health state machine: `healthy → suspect → failed →
rebuilding`. Read/write IO errors mark a disk failed (suspect thresholds are
configurable).

- **Degraded read** (failed data disk *d*, range *R*): the coordinator reads *R*
  from all surviving data disks and the parity disks, RS-reconstructs *d*'s
  bytes by erasure decode (position known), verifies against the blocksum, and
  returns. In v1, the ublk device for a failed data disk serves reconstructed
  reads and **rejects writes** with EIO — the rest of the array keeps serving.
- **Rebuild** (`ferraid replace`): a background, resumable cursor. Per granule:
  reconstruct from peers + parity, verify the blocksum, write to the
  replacement, update blocksums. It takes stripe-range locks so live IO
  coexists, and has a rate-limit hook.
- **More than P concurrent failures** → the array goes read-only array-wide with
  a loud status, rather than ever returning fabricated data.

### Scrub

A full-pass, resumable background scrub reads every granule, verifies its
blocksum, checks stripe/parity consistency, and drives any mismatch through the
arbitration tree above — repairing what is safely attributable and *reporting*
(never fabricating) what is not. It is rate-limited and reflected in status.

### Crash recovery at assembly

On start-up ferraid reconstructs a consistent array:

1. Validate parity-disk superblocks, SSD file headers, and intent-log pages
   (all self-verifying). Reconcile SSD mirrors by epoch/seqno — newest valid
   wins.
2. If the **clean-shutdown flag** is set → fast path, done.
3. Otherwise take the **union of dirty regions** (from the SSD fine bitmap;
   fall back to the coarse on-parity-disk bitmap if all SSDs are dead; worst
   case a full resync). For each dirty region: read every data disk's region
   contents, recompute and rewrite parity, recompute and rewrite blocksums,
   `fdatasync`, and clear the bit. Any discrepancy found **outside** the dirty
   regions is *reported*, never auto-widened into a repair.

Recovery additionally **heals blocksum entries lost to torn table pages**: a
self-invalidating blocksum page covers many intent regions, so a torn page can
drop hashes for granules in otherwise *clean* regions too. A `scan_invalid` pass
re-hashes exactly those granules straight from the (by-now-consistent) disk
content — this never widens damage, because every stripe is already consistent
at that point.

## Crate & module architecture

Ferraid is split so that the correctness-critical logic is host-buildable and
deterministically testable, with the Linux/ublk specifics quarantined in a thin
shell.

- **`ferraid-common`** — the **pure core library** (host-buildable, no Linux
  deps). All array logic lives here, written generically over `BlockDev`.
  - `blockdev.rs`: the one core trait — `BlockDev { len_bytes(); io_align();
    read_at(&self, off, &mut AlignedBuf); write_at(&self, off, &AlignedBuf);
    flush(&self) }` (async fns, no `dyn`) — plus `DevError { Io { transient },
    Dead, InvalidRange }`, the pooled `AlignedBuf`, and `BufPool`.
  - `layout.rs`: granule / region / stripe math.
  - `parity.rs`: XOR and Reed-Solomon encode / reconstruct / **delta** APIs.
  - `blocksum.rs`, `intent.rs`, `format/` (SVP pages, superblocks, headers),
    `arbitrate.rs`, `recovery.rs`, `scrub.rs`, `array.rs` (the write
    orchestrator, range locks, and health), and `config.rs`, plus `rpc.rs` and
    `DeviceId`.
  - **Core purity rules — and why:** **no `spawn`, no wall clock, no ambient
    time** in core. Concurrency is expressed with `join!` / `FuturesUnordered`;
    long-running work (recovery, rebuild, scrub, settlement) is exposed as a
    resumable `async fn step()` that the shell drives. There is **no dependence
    on `HashMap` iteration order**. These constraints are exactly what let
    `ferraid-sim` replay the entire core deterministically on the host — every
    scheduling and timing decision is externalized.
- **`ferraid-sim`** — host-only deterministic simulator and (future) fuzz
  harness. `SimDev` (a `BlockDev` with a durable/volatile split modeling
  power-cut, torn writes, and process-kill via a lying cache), a deterministic
  `SimExecutor` (seeded task-pick, step counter, logical timers), a workload
  generator, an oracle, and the fault-injection fuzz runner. Randomness is
  **ChaCha8Rng only** (`SmallRng` is banned in sim) so runs are reproducible
  across platforms.
- **`ferraidd`** — the Linux **ublk shell**. Keeps `ramdisk.rs` untouched and
  adds `passthrough.rs` (the `loop.rs`-pattern target), `uring_dev.rs` (the
  Linux `BlockDev` impl via same-ring SQEs), `coordinator.rs` (mailboxes +
  doorbell + reactor), `array_target.rs` (wiring N ublk devices to the core),
  and the CLI (`create / start / stop / status / scrub / fail / replace`).
- **`ferraid-test`** — VM conformance harness. A `DeviceProvider` abstraction
  (`crates/ferraid-test/src/device.rs`) with providers for the ramdisk,
  pass-through, and full array, reusing `fs.rs` / `workload.rs` /
  `conformance.rs` to mkfs, mount, and exercise real filesystems.

### Test tiers

- **host-test** (seconds, macOS or Linux, no VM): core unit + proptest, sim
  self-tests, array sim suites, the crash-point sweep, and a fuzz smoke run.
  Bare `cargo test` covers it via the workspace `default-members`.
- **VM `test` / `ci`**: full workspace build + all host tests + clippy + fmt
  inside the Lima VM.
- **VM conformance (root)**: ramdisk, pass-through, array, eject, kill-recover,
  degraded, and scrub-repair against real filesystems.
- **Nightly**: soak (long adversarial sim), format fuzzing (cargo-fuzz), and
  fault-injection conformance (dm-flakey / dm-dust).

## Implementation status

**Implemented and verified — M0 through M9 plus the daemon wiring.** The whole
pipeline is built and exercised: the `BlockDev` trait with the pooled
`AlignedBuf`; the deterministic `ferraid-sim` (SimDev fault model + seeded
executor); the XOR / Reed-Solomon parity engine with the sparse-delta RMW; the
blocksum store and self-verifying-page formats; the intent log and crash
recovery; the multi-device write orchestrator with stripe-range locks; degraded
reads and a resumable rebuild; scrub with hash-evidence-gated arbitration; and
the fault-injection fuzz harness with provably-caught canaries. The Linux shell
(`ferraidd`) wires N ublk devices through the coordinator to the core, exposing
`create / start / stop / status / scrub / fail / replace`. Verification spans
host simulation (unit + proptest, exhaustive crash-point sweeps, thousands of
adversarial fuzz seeds), VM conformance against real filesystems (multi-device
XFS, restart recovery, eject, kill-recover, degraded read + rebuild,
scrub-repair), and a nightly device-mapper fault tier (dm-flakey EIO storm; the
dm-dust bad-sector path where the kernel ships that target, with a
direct-corruption fallback otherwise). See **PLAN.md** for the roadmap and
**TASKS.md** for per-milestone status.

**Explicitly deferred** (not built in v1; interfaces or feature flags reserve
room where noted):

- the **SSD write-back data journal** — an opt-in low-latency mode acked once
  mirrored on 2+ SSDs; the on-SSD feature flags and the write-path ack hooks are
  reserved for it, but it is not implemented;
- **mirrored multi-SSD metadata** — v1 uses a single blocksum store + intent
  log; the SVP page formats are already written to be identical-mirror-ready;
- **`UBLK_F_USER_RECOVERY`** — a daemon crash while a vdev is mounted tears the
  ublk devices down (the shell does not preclude adding it later);
- a **persistent rebuild cursor** — the rebuild cursor is in-memory, so an
  interrupted rebuild restarts from the beginning;
- **schedule-level ddmin minimization** of fuzz failures (seeds are already
  tiny, reproducible tokens) and **cargo-fuzz parser targets** for the
  SVP / header / config / RPC codecs (nightly toolchain);
- **multi-queue vdevs** — `nr_queues = 1` in v1; the single coordinator thread is
  the one serialization point (sharding is a later optimization);
- **discard / TRIM** — not advertised on the ublk devices (XFS `nodiscard`
  guidance).
