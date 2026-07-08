# Footguns, edge cases, and future work

The honest ledger. Read this before changing the core or operating an array.
Items marked **[GAP]** are missing functionality; **[INVARIANT]** are rules
that existing correctness proofs depend on — breaking them will not always
fail loudly.

## 1. Operational gaps (the big ones)

### [CLOSED] Initial sync — `create` marks everything dirty, first start syncs
Formerly the top gap ("create does not build parity"). Now: `ferraidd create`
formats the intent log with **every region marked dirty**, and the first
`start`'s `recover()` performs the initial parity sync (read all data,
encode, write parity) before serving IO. Consequences:

- **Pre-populated data disks are safe to adopt**: their parity is built on
  first start. Expect the first start of a large array to take a full-array
  read (this is the deliberate trade for a fast `create`).
- A parity disk with stale garbage (e.g. reused disk) is likewise rewritten
  by the initial sync.
- The first start reports `was_clean=false` and `recovered_regions == all`.
  Tests and tooling must not assume a fresh array boots clean.

### [ACCEPTED LIMITATION] Silent data corruption is unrepairable by design
With the blocksum store removed (see docs/01 §3), the array keeps no content
hashes. Scrub detects stripe inconsistency but cannot attribute it: **data
disks are always trusted and parity is rewritten to match them**. A
silently-corrupt data disk is adopted as truth; a silently-corrupt survivor
poisons reconstructions undetectably. This is the UNRAID-style trade the
project chose for simplicity. What still holds absolutely: the write hole is
closed, known-failed members are reconstructed exactly (when survivors are
intact), and unclean shutdown never requires a full-disk scan. If attribution
ever matters again, RS error-location (⌊P/2⌋ unknown errors, §3) is the only
remaining path.

### [GAP] Replace/rebuild progress is RAM-only; the config records only *that* a replacement is in flight
`ferraidd replace --old X --new P` opens the spare, records a `ReplacementMeta`
in the mirrored config (so every member disk agrees a replacement is in
flight), and rebuilds in the background. What is **not** persisted is the
rebuild's progress cursor:

- Crash/stop mid-rebuild ⇒ on restart, discovery logs a warning for every
  in-flight `ReplacementMeta` it finds ("rebuild state is RAM-only, re-run
  `replace` after start") and does **not** auto-resume onto the spare — the
  OLD member's classification stands (failed, if it was). Operator action:
  re-run `replace` after `start`. This is annoying (the rebuild restarts
  from scratch) but safe: the config still names the old member until the
  rebuild's completing commit swaps the spare in, so nothing serves a
  half-built disk automatically.
- **[GAP] No auto-resume of an interrupted replacement.** The spare may
  already be attached (present among the scanned/given devices) when
  `start` runs, but v1 does not try to detect "this spare is mid-rebuild,
  resume it" — it is simply excluded like any other non-member disk until
  the operator re-runs `replace`. Fixing this needs a persisted rebuild
  cursor (see the deferred-features table).

### [CLOSED] On-disk member identity — anchors + mirrored config (M3)
Every member disk now carries a write-once identity anchor page
(`meta_region.rs`, `PageRole::MetaAnchor`) plus a mirrored copy of the
array's configuration document (`config_store.rs`, `meta.rs`) in its tail
region — the host JSON config is gone entirely. Consequences of the old gap
that are now resolved:

- **Mis-wiring is caught at assembly.** Every disk `start`/`add`/`remove`
  touches must carry a valid anchor of the target array; anchors belonging
  to other arrays are hard errors, and disks that carry this array's anchor
  but aren't in the config (stale/ejected members) are excluded with a
  warning rather than silently trusted.
- **A mis-typed online `replace`/`reattach` target cannot destroy another
  pool.** Offline `add` already refuses any disk carrying an anchor; the
  online `replace`/`reattach` path now matches it. Before any durable write,
  `ReplaceJob::check_spare_anchor` probes the spare and refuses a disk that
  carries a *different* array's anchor, or *this* array's anchor for a
  *different* member — naming the anchor's array/disk GUID and telling the
  operator to wipe the disk first. The one allowed anchored disk is the
  self-replace case (`reattach`, or `replace` onto the same device): this
  array's anchor for the very member being rebuilt.
- **The array is self-describing.** `status` with no pool name and `start`
  with no `--device` both work by scanning `/dev/disk/by-id` for anchors —
  no file on the host is required to find or assemble a pool.

What is still open:

- **[GAP] `wipe` command TODO.** `remove`ing a parity member leaves its old
  anchor and stale parity bytes on the ejected disk — `ferraidd remove`
  prints a reminder to wipe it manually before reuse; a future scan would
  otherwise still list it as a member of the old pool. No automated `wipe`
  verb exists yet.
- **[FOOTGUN] A custom `--socket` escapes the running-daemon guard.**
  `pool_admin::pool_daemon_running` (used by `add`/`remove` to refuse
  running against a live pool) only probes the two *conventional* socket
  paths (`/run/ferraid/<pool>.sock`, `/tmp/ferraid-<pool>.sock`). A pool
  whose daemon was started with an explicit `--socket` elsewhere is
  invisible to that check — `add`/`remove` will proceed against its member
  disks while it is still running.
- **[GAP] `add`/`remove` are offline-only (v1).** Both refuse to run while a
  daemon answers on the pool's conventional socket, and both are all-or-
  nothing: adding or removing a *data* disk changes N (the RS coefficient
  count), which invalidates every existing parity byte, so both mark every
  parity intent log ALL-DIRTY before committing the new config and the next
  `start` performs a full parity resync. There is no incremental/online
  grow or shrink (see the roadmap brief on virtual-slot parity width for a
  design that would make some of this free).

### [GAP] Daemon crash + mounted filesystems (`UBLK_F_USER_RECOVERY` unused)
kill -9 of `ferraidd` leaves `/dev/ublkbN` present but dead. A mounted XFS on
it shuts down with log I/O errors (observed; expected). Restarting the daemon
allocates **new** device ids (b2, b3, ...), and the *old* lazily-unmounted
XFS instance may still hold the filesystem UUID, making remount fail with
"duplicate UUID"-class errors until it fully dies. Recovery of the *array* is
clean (verified extensively); recovery of the *mount* requires umount + new
device path. `UBLK_F_USER_RECOVERY` (reattach a new daemon to existing
devices) is the intended fix and the shell was written not to preclude it.

### [CLOSED] Degraded start with a missing/failed data member (`--allow-degraded`)
Formerly "[GAP] Recovery requires all data disks present". `ferraidd start
--allow-degraded` now brings an array online with any number of data members
missing or failed:

- **Assembly** (`discovery::assemble`): a present-but-failed data member is
  attached held failed; an ABSENT one gets an inert stand-in sized from its
  RECORDED geometry (`MemberMeta.geom`, stored in the mirrored config so an
  unreadable disk's size is still known). The coordinator marks each before
  recovery — an absent one as the new health state `DiskHealth::Absent`, a
  present-failed one as `Failed`.
- **Recovery** (`recover_step` → `recover_gather_codeword`): a dirty region
  whose data set includes an `Absent` disk RECONSTRUCTS that disk's shard from
  the survivors + parity instead of reading its placeholder (reading zeros/
  garbage would fold into parity and destroy the real data's
  reconstructability). A `Failed`-but-PRESENT disk is still READ — its device
  holds the frozen truth, and reconstructing it would corrupt torn regions
  (this asymmetry is why `Absent` is a distinct health state, and why the fuzz
  harness — which only ever `Failed`s present disks — keeps passing). Regions
  with more members missing than parity can absorb are counted
  `unrecoverable_granules` and skipped, so start never wedges; their data is
  lost regardless (a double fault). Pinned by `tests/degraded_start.rs`.
- **Recovery of the missing data is a `replace`/`reattach`** away: the member
  stays degraded (reads reconstruct via parity) until a new disk is rebuilt in
  or the original is returned and reattached. `Absent` is deliberately NOT
  reconciled into the durable config as `Failed`, so replugging the disk and
  restarting normally still works.

Default (`--allow-degraded` omitted) still refuses, pointing at the flag.
`scrub_step` still refuses a non-healthy array by design (rebuild first). The
**parity** side was already closed: a parity member that dies mid-recovery is
marked Failed and skipped (docs/01 §6, pinned by `sweep_fault_policy.rs`).

## 2. Semantics and edge cases worth knowing

- **Ack ≠ durable.** A write is acked after data + parity writes complete,
  durable only after guest FLUSH. The fuzz oracle enforces exactly this; if
  you "optimize" the flush path, run the crash sweep + fuzz first.
- **Rebuilding asymmetry [INVARIANT]:** writes to a rebuilding **data** vdev
  are rejected (RMW old-data from an unfilled spare would fold garbage into
  *shared* parity — permanent damage). A rebuilding **parity** member *must*
  keep receiving delta writes; skipping them leaves regions behind the rebuild
  cursor permanently stale (sim caught this). This is now **type-enforced**:
  the write gates are different methods on different types —
  `DataDiskManager::accepts_guest_writes()` (== healthy) vs
  `ParityDiskManager::accepts_writes()` (== not-Failed) — so there is no
  single `writable()` to "unify". Keep it that way.
- **Scrub trusts data [INVARIANT]:** scrub never writes a data disk. Its only
  repair is rewriting parity from data (`scrub_step`), and
  `tests/scrub_consistency.rs` pins both directions (parity corruption
  repaired; data corruption adopted). If you add any branch that writes data
  disks, it needs hash-grade evidence that does not currently exist — don't.
- **Reconstruction is unverified.** `reconstruct_missing` is exact when the
  survivors are intact and silently wrong when one is corrupt. Never present
  a reconstruction as "verified" in UI/logs.
- **Intent-mark latency spike:** the first write into a clean region pays,
  for each of the P writable parity disks, a seek to its tail metadata
  region + a page write + fdatasync (async ring IO — only the marking op
  waits). Steady-state writes to dirty regions pay nothing. The cost is
  amortized by 1 GiB regions and by dwell-based lazy clearing
  (`clear_idle`, ticker-driven, 10 s dwell): regions are cleared once
  write-idle, so long-running arrays no longer converge to "everything
  dirty" and crash-recovery cost stays bounded by the recent write set.
- **The intent log shares fate with its disk BY DESIGN [INVARIANT]:** disk
  `j`'s log speaks only for disk `j`'s consistency, and dies with it. Do
  not add cross-disk reconciliation ("repair" one disk's bitmap from
  another's): a stale bitmap never speaks for anyone else, divergent
  bitmaps are normal, and recovery's union-recompute is wasteful at worst,
  never wrong.
- **`MetaGeometry` open trusts the anchor's `meta_len`, not a recomputation:**
  formatting derives the tail-window placement from `(dev_len, region_size,
  MetaParams)`, but *opening* an existing disk uses the anchor's recorded
  `meta_len` (`MetaGeometry::from_meta_len`) as authority — so changing
  `MetaParams` defaults is safe for already-formatted disks. Changing an
  *existing* array's `region_size` still moves the intent window and breaks
  opening it (nothing re-derives a changed `region_size` at open).
- **`ArrayError → errno` mapping is coarse:** everything non-request-shaped
  becomes EIO to the guest (`coordinator.rs::err_to_result`).
- **A mis-wired *data* disk still serves the wrong bytes silently.** The
  anchor + mirrored config catch a data disk assigned to the wrong *array*
  or the wrong *role*, but they carry no content hashes: swapping which
  physical disk backs a given data-member GUID (e.g. two identical drives
  physically re-cabled but each still anchored correctly to its own slot) is
  not something an anchor can catch — it authenticates identity, not
  content. Use `/dev/disk/by-id/` paths, which are stable across reboots.
- **FileDev/UringDev length rules:** regular files are truncated to 512-byte
  multiples; `create_sized` re-derives length so `open` agrees. A backing
  file that shrinks underneath a running array is UB-ish (InvalidRange errors
  at best).
- **Sim-only physics:** SimDev tears at 512-byte `atomic_unit`; real disks
  may tear differently (sector-atomic assumption). The sim's
  `power_cut` models per-sector independent survival — deliberately
  adversarial vs. real drive FIFO caches.

## 3. Deferred features (from the original plan, still wanted)

| Item | Notes |
|---|---|
| On-disk metadata plan M2: intent bitmap on parity-disk tails + dwell-based lazy clear | **DONE** — as built the logs are per-disk (NOT mirrored; see docs/04 §3.3) and `clear_idle` is the background settlement |
| On-disk metadata plan M3: mirrored config + GUID anchors on every member | **DONE** — every member carries a write-once anchor + mirrored `ArrayMeta` (docs/04 §3.1–3.2); the host config file is gone, mis-wiring across arrays/roles is caught at assembly |
| On-disk metadata plan M4: pool CLI (`create/add/replace/remove/status`) | **DONE** — pool-oriented CLI (`cli.rs` + `cli_offline.rs`/`cli_daemon.rs`/`cli_control.rs`); `add`/`remove` are offline-only, config rewrite + mark-all-dirty resync (RS coefficients depend on N) |
| Virtual-slot parity width (grow/shrink without full resync) | see the roadmap design brief; would make adding a zeroed disk free and adding a populated disk an O(new disk) fold-in instead of a full resync |
| Auto-resume an interrupted `replace` onto an already-attached spare | see §1 gap; needs a persisted rebuild cursor to know where to resume |
| `wipe` command for ejected/removed members | see §1 gap |
| SSD write-back journal | ack after 2-SSD mirror; changes the ack contract; format feature-flag space reserved |
| Persistent rebuild cursor + config rewrite on replace | see §1 |
| `UBLK_F_USER_RECOVERY` | daemon crash with mounted fs |
| Multi-queue vdevs, zero-copy buffers, buffer pools on the write path | perf; `BufPool` exists but the write path allocates per-op `AlignedBuf`s |
| Scrub/rebuild rate limiting + scheduling | only step-budget pacing exists |
| RS error-location (P=2, single unknown error) | with hashes gone this is the ONLY possible attribution for silent corruption; needs syndrome decoding not exposed by reed-solomon-simd |
| ddmin schedule minimization; cargo-fuzz parser targets | harness polish (seeds are already tiny repro tokens) |
| Discard/TRIM | rejected in v1; would need parity zeroing semantics |
| IPC hardening | root-owned socket, no auth; fine for a root daemon, revisit if unprivileged mode arrives |

## 4. Rules for future core code (recap)

1. No `RefCell` borrow across `.await` — audited exceptions: `ManagedDisk::dev`
   and `ParityDiskManager::intent` (`disk/`), sound only because the single
   `borrow_mut` on each (`replace_dev` / `replace_log`, both driven by
   `ArrayCore::replace_disk`) is gated on the disk being Failed, when no IO path
   touches it. If you add a new path that mutably borrows either, re-prove this.
2. No spawn / wall-clock / OS entropy / HashMap-order-dependent IO in
   `ferraid-common`. Long work = resumable `step()` functions.
3. Every write-path ordering change must survive `crash_recovery_sweep`
   (including the `--ignored` exhaustive variant) **and** a fuzz run; every
   scrub-policy change must survive `scrub_consistency` + fuzz + the canary.
4. `UringDev` futures must be polled to completion (docs/03 §5).
5. ChaCha8Rng only in sim; seeds/labels are stability-sensitive.
