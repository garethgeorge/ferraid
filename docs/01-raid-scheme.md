# The RAID scheme

Engineer-facing. Defines the data model and the correctness contracts everything
else is built on. Code anchors: `crates/ferraid-common/src/{layout.rs,parity.rs,
array.rs,intent.rs}`.

## 1. Positional parity over pass-through disks

ferraid is *not* a striping RAID. Each **data disk** is exposed 1:1 as its own
ublk block device (`/dev/ublkbN`): byte X of the virtual device is byte X of
the backing disk, and ferraid writes **zero metadata** to data disks. The
consequences are the point of the design:

- an ejected data disk mounts anywhere as a plain filesystem, bit-identical to
  what the guest FS wrote;
- disks can have different sizes and each carries its own independent
  filesystem;
- losing more disks than parity tolerates loses only the *failed* disks'
  filesystems — the survivors remain complete, mountable filesystems.

**Parity disks** are internal to the daemon (no ublk device). Parity is
**positional**: for each byte offset X,

```
parity_j[X] = RS_j(data_0[X], data_1[X], ..., data_{N-1}[X])      j in 0..P
```

with XOR as the P=1 fast path and GF(2^16) Reed-Solomon (`reed-solomon-simd`)
for P≥2 (`parity.rs::ParityCode`). A "stripe" is therefore the set of bytes at
the same offset across all members — there is no striping map, no chunk
rotation.

### Zero-extension convention

Disks differ in length. Parity must cover `parity_cover =
align_up(max(data disk lengths), granule)`, and every parity disk must be at
least that long. A data disk shorter than the offset being computed contributes
**implicit zeros**. This convention appears in three places that must agree:
the write path's old-data read (`Member::read_zero_extended`), recovery's
recompute, and scrub/reconstruction. If you touch any of these,
keep them consistent — the sim's parity audits will catch drift.

### Incremental RMW via RS linearity

A write of range R to data disk i does **not** read the other data disks.
Because RS encoding is linear with fixed coefficients:

```
delta        = old_data[R] XOR new_data[R]
parity_delta = encode(0, ..., delta at position i, ..., 0)     -- sparse encode
new_parity_j[R] = old_parity_j[R] XOR parity_delta_j
```

`ParityCode::encode_delta` implements the sparse encode. Linearity
(`E(a) XOR E(b) == E(a XOR b)`) is *proven by property test*
(`parity.rs` proptests: `encode_is_linear`, `delta_equals_reencode`), not
assumed — `reed-solomon-simd`'s coefficients depend only on (N, P), which are
fixed per `ParityCode`. A write therefore touches: 1 data disk (read+write) +
P parity disks (read+write), regardless of N.

## 2. Units: granules and regions

Two power-of-two units quantize the array (`layout.rs::ArrayLayout`):

| Unit | Default | Role |
|---|---|---|
| **granule** | 64 KiB (16 KiB in most sim tests) | The stripe-lock granularity and the step unit for background sweeps (recovery, rebuild, scrub). |
| **region** | 1 GiB (64 KiB in sim tests) | The write-intent dirty-tracking unit. Marked durable-dirty before any write inside it lands; recovery recomputes whole regions. |

Parity is bytewise, so granules never affect parity math — a write reads and
patches exactly its own byte range (there is no granule-aligned expansion).
Granules only bound how much one lock acquisition covers and how much work
one resumable background step (`recover`'s inner loop, `rebuild_step`,
`scrub_step`) does per position.

### Why two units instead of one?

Because the two mechanisms want different sizes:

**Granule size trades lock/step granularity against per-op overhead.**
Smaller granules = finer stripe locking (less false serialization between
writers at nearby offsets) and finer-grained resumable sweeps; larger
granules = chunkier, more efficient sweep IO and fewer lock-range entries
per large write. 64 KiB is a comfortable middle for archival-style
workloads; it's a create-time config knob.

**Region size trades write-path latency against crash-recovery time.** The
intent rule is "durable dirty bit *before* the first write into the region"
— that durable mark is a page write + fdatasync in the tail metadata region
of every writable parity disk, on the hot path. On spinning rust that is a
seek away from the parity write stream, so each clean→dirty transition
pulls the head to the disk's tail and back. The whole design only works
because it's paid **once per region per dirty period**: after the first
write, every subsequent write into the same region sees the RAM bit and
pays *zero* intent IO. Bigger regions ⇒ fewer clean→dirty transitions ⇒ the
steady state is effectively free. The counter-pressure is recovery: after a
crash, every dirty region is recomputed in full (read the region from *all*
data disks, re-encode parity), so bigger regions ⇒ more IO per crash. 1 GiB
sizes for the HDD tail-seek amortization (see `layout.rs::
DEFAULT_REGION_SIZE`); recovery is still seconds per region, nowhere near a
full-disk scan.

Intent tracking at granule (64 KiB) size would mean a durable
tail-seek round-trip on the first touch of every 64 KiB of the array —
write latency destroyed, bitmap churn enormous — to buy recovery precision
nobody needs.

Hence: **granule = lock/step resolution, region = crash-tracking resolution**,
related only by the constraint `region_size % granule_size == 0`.

The **stripe lock** is granule-granular (not region) because the lock's job
is to serialize the RMW read-old/patch/write-new window over shared parity
bytes: writes at the same offsets on *different* vdevs share parity, and
interleaving their RMW sequences (or a reconstruction, or a scrub
check-and-rewrite) would clobber a parity delta. That hazard exists at write
granularity, so a small unit fits — locking whole regions would serialize
unrelated writers 1000× more coarsely for no correctness gain.

## 3. The trust model: data disks are ground truth

ferraid keeps **no per-granule content hashes** (the blocksum store of
earlier milestones was removed — see git history). The trust model is
UNRAID-style and deliberately simple:

- **Data disks are always ground truth.** Scrub checks codeword consistency
  (recompute parity from data, compare to stored parity) and, on mismatch,
  rewrites parity to match the data. Data disks are never written by scrub.
- **Silent corruption is detectable but not attributable.** A parity
  inconsistency says "something in this stripe is wrong" but not *which*
  member; a silently-corrupt data disk is indistinguishable from stale
  parity, and scrub will adopt the corrupt data as truth.
- **Reconstruction is erasure repair of known-missing members.** Degraded
  reads and rebuild reconstruct exactly the members known to be Failed or
  Rebuilding, and the result is exact whenever the survivors are intact.
  There is no way to detect a silently-corrupt survivor.

What the design still guarantees absolutely: the **write hole is closed**
(intent log, §5), and an unclean shutdown recovers by recomputing only the
dirty regions — never a full-disk scan.

The erasure/error math below is the background that explains *why* the
unattributable case cannot be safely repaired — it now motivates the
accepted hole rather than a hash design:

- With P parity members, RS can correct up to **P erasures** (corruptions at
  *known* positions) per stripe position.
- Without position knowledge, RS can only *detect* inconsistency (P=1) or
  locate ⌊P/2⌋ errors (not implemented — see below for both the math and the
  implementation note).

### Why P erasures but only ⌊P/2⌋ unknown errors?

The N data + P parity members at one byte position form a codeword of an
**MDS code** with parameters [n = N+P, k = N, minimum distance d = P+1]
(Reed–Solomon meets the Singleton bound; XOR is the P=1 instance). Two
classical facts follow, and it's worth seeing *why* rather than citing them:

**Erasures (positions known) — up to P.** If you know *which* e members are
wrong, correcting them is just linear algebra: the codeword satisfies P
independent parity equations, and you have e unknowns. Solvable exactly when
e ≤ P. There's no ambiguity to resolve — you're told where the holes are and
the equations fill them in. This is `ParityCode::reconstruct`.

**Unknown-position errors — up to ⌊P/2⌋.** Now the decoder must *find* the
liars before it can fix them, and redundancy gets spent twice: roughly one
parity symbol's worth of information to locate each error and one to correct
it. The clean argument is via distance: suppose t members are corrupt. The
received word sits within Hamming distance t of the true codeword. For
decoding to be *unambiguous*, no other codeword may also sit within t —
otherwise two hypotheses explain the observation equally well. Codewords are
pairwise ≥ d = P+1 apart, so uniqueness needs 2t < P+1, i.e. **t ≤ ⌊P/2⌋**.

Concretely for **XOR (P=1, d=2)**: if the parity equation fails, *any single
member* could be flipped to restore consistency — there are N+1
equally-plausible single-error explanations. XOR can therefore detect ("this
stripe is inconsistent") but never attribute. Blindly "repairing" a data
disk from an inconsistent stripe would be a guess; guessing wrong destroys
good data. So the policy is the only safe one available without external
evidence: **trust the data disks, rewrite parity** (`array.rs::scrub_step`).
Repairing *data* would require attribution the format no longer carries.

**Why ⌊P/2⌋ location isn't implemented.** For P=2 a single unknown error *is*
locatable in principle, and you don't even need Berlekamp–Massey syndrome
decoding: hypothesize each member in turn as the liar, erasure-decode with
that member erased, and check the result against the one spare parity
equation — the distance argument above guarantees exactly one hypothesis
survives. Without content hashes this ⌊P/2⌋ blind location is the **only**
possible attribution path, so it stays on the future-work list (docs/06).
It's unimplemented because (a) it costs an O(N+P) decode+re-encode per
hypothesis per stripe position, (b) `reed-solomon-simd` exposes only encode +
erasure-decode, so the check must be built from re-encoding, and (c) it
helps only at P≥2 — a P=1 array remains fundamentally unattributable.

Rules built on this (see `array.rs::scrub_step` and `reconstruct_missing`):

- Scrub only ever writes **parity**. On a codeword mismatch, parity is
  re-encoded from the data disks and rewritten; the data bytes are never
  touched (pinned by `scrub_consistency.rs`, including the "corrupt data is
  adopted" case).
- Reconstruction targets are exactly the **known-missing** members (Failed /
  Rebuilding). Survivors are trusted as-is; a clean error is returned when
  more than P members are missing — data is never fabricated.
- A failed disk's *logical* content is still well-defined: writes to other
  members never change disk i's bytes, so reconstruction of disk i from
  survivors + parity reproduces exactly what it held.

## 4. The block-device contract (ack vs durability)

vdevs promise exactly the kernel block-layer contract:

- **WRITE completion = accepted**, not durable. ferraid acks a write only
  after **both** the data write and all parity writes complete (conservative:
  an acked write survives immediate whole-disk death; see PLAN's `fast-ack`
  note for the rejected alternative).
- **FLUSH completion** guarantees durability of every write that completed
  before the flush was *issued*. See the subsection below for exactly what
  gets flushed and why.
- Torn writes are legal for unflushed data, at 512-byte sector granularity.

### Flush scope: whole devices, never ranges

`ArrayCore::flush(vdev)` issues `fdatasync` on **the whole data disk** and
on **every parity disk, whole-device** (`Fsync + FsyncFlags::DATASYNC` SQEs
via `UringDev`). Three separate "why"s:

**Why whole-device and not byte ranges?** Because no range-scoped durability
primitive actually exists for this job. `sync_file_range(2)` looks like one
but only schedules/waits on *page-cache writeback* — it never issues the
device cache-flush command, so data can still sit in the drive's volatile
write cache afterward (and with zero flags it is literally a no-op; libublk's
own loop example has this bug — see docs/03 §3). The real barrier,
fdatasync/REQ_PREFLUSH, is device-wide by nature. Note the guest's own FLUSH
is device-wide too (the kernel block layer has no ranged flush), so
whole-device semantics on our side exactly mirror what the guest asked for.

**Why flush the parity disks on a data-vdev flush?** Because the durability
promise must extend to the *redundancy* of the flushed data. Consider the
alternative: guest fsyncs, we fdatasync only the data disk, then the machine
crashes (parity writes lost from the parity disks' caches) and the data disk
dies before recovery completes. The guest was promised that data survives a
crash; reconstruction now runs against stale parity and produces garbage —
a broken promise triggered by a single disk failure. Flushing parity closes
it. We flush *all* parity members rather than tracking which parity extents
this vdev dirtied because (a) there is no ranged barrier anyway (above),
(b) an fdatasync on a device with nothing outstanding is near-free, and
(c) the bookkeeping would buy zero correctness.

**Why NOT flush the intent logs on guest FLUSH?** This is the entire
payoff of the intent-log design. The guest contract covers *guest data*;
dirty regions are recovery's problem **by construction** — a region stays
marked dirty until its data and parity are durable, and recovery recomputes
parity for dirty regions from the (flushed) data. Making guest fsyncs pay
for metadata IO (a page write + fsync in each parity disk's tail region)
would add latency to every fsync to protect state that never needed
protecting. Dirty bits are cleared lazily — at *settlement*
(`ArrayCore::settle`: clean stop) and by dwell-based background clearing
(`ArrayCore::clear_idle`: regions write-idle past a dwell) — and crucially,
always in the order flush-everything-first, clear-dirty-bits-last, so a
torn clear merely re-runs recovery.

Side effect worth knowing: because barriers are whole-device and parity
disks are shared, one vdev's FLUSH incidentally makes *other* vdevs'
recent writes durable too. That's harmless — early durability is always a
legal outcome under the block contract (an unflushed write *may* survive; it
just isn't guaranteed to).

The fuzz oracle (`ferraid-sim/src/fuzz.rs::committed`) encodes this contract
literally: committed = acked before an issued-and-completed flush on that
vdev; everything else may be old or new per sector.

## 5. The write hole and the intent discipline

The hazard: a crash between the data write and the parity write leaves the
stripe inconsistent; a later disk loss would then "reconstruct" garbage.
The defense is mdraid-style dirty-region tracking with one non-negotiable
ordering rule:

```
WRITE PATH (array.rs::write):
 1. take stripe lock over the write's granule range
 2. mark regions dirty on EVERY writable parity member's own log
    -- returns ONLY when each mark is DURABLE on its own disk
 3. read old data + old parity over the EXACT write range
 4. compute deltas, patch RAM copies
 5. write new data, write new parity           (either may land, crash-wise)
 6. ack
```

**Per-disk scope (not a mirror).** One intent log lives in the tail
metadata region of *each parity disk* (`meta_region.rs`), and it describes
only that disk's own consistency: region `r` clean in disk `j`'s log means
"parity disk `j` is consistent with the data disks over `r`". The core
(`ArrayCore::mark_regions_dirty`) marks on every writable member's log
before any write; a Failed member is simply skipped (its log died with it,
and the disk will be rebuilt in full anyway). Zero writable parity members
⇒ nothing to protect, writes proceed with no marking. Open is per-disk with
**no cross-disk reconciliation**; a disk whose log is unreadable
(NoValidHeader) gets a fresh **all-dirty** log — full recovery for that
disk. Divergent per-disk bitmaps are normal (torn marks/clears);
union-recompute is wasteful at worst, never wrong.

`IntentLog::mark_dirty` enforces the subtle half of the rule: a *concurrent*
marker of the same region must also wait until the first marker's flush
completes (region state machine `Clean → MarkingInFlight → DirtyDurable`; the
RAM bit is set only **after** the flush returns, so an observed bit always
means durable). Steady state costs zero intent IO — regions stay dirty and are
cleared lazily.

**Recovery** (`ArrayCore::recover`, run before serving any IO) trusts data
disks as ground truth: its work list is the RAM-level **union** of every
writable parity member's dirty list (`dirty_region_union`). For every
region in it, recovery recomputes parity *from whatever data landed*,
writes every writable parity member, flushes, then **each log clears its
own bits** and records its own clean shutdown. It never modifies data
disks. It is idempotent (crash mid-recovery ⇒ regions still dirty ⇒ full
redo).

**Initial sync rides the same path.** A fresh array's parity has never been
computed, and nothing else in the format records that. `ferraidd create`
therefore marks **every** intent region dirty at format time; the first
`start`'s `recover()` performs the initial parity sync using the ordinary
dirty-region machinery (so a fresh array's first boot reports
`was_clean=false`). Never skip this: without it, a degraded read of
never-written space would "reconstruct" garbage.

**Clearing order** (`ArrayCore::settle` and `ArrayCore::clear_idle`): flush
data ∧ parity **first**, only then clear dirty bits (and, on settle, set the
clean flag). `clear_idle` additionally re-checks the region's write-idleness
under its stripe lock after the flush — a write that landed post-flush
re-stamped it and is skipped. A torn clear merely re-runs recovery (safe
direction).

Verified by: the crash-point sweep (`crash_recovery_sweep.rs` — every executor
step k gets a torn power cut of **all** devices — a parity disk's cut tears
its own intent log with it — then recovery, then a full
parity/committed-oracle audit) and thousands of fuzz crash phases.

## 6. Degraded operation, rebuild, scrub — policy summary

| Situation | Policy | Where |
|---|---|---|
| Fatal IO error (`Dead`, or `Io{transient:false}`) | the disk marks **itself** Failed at the IO boundary (every path — guest IO and background sweeps — inherits the policy); reads reroute, writes to that vdev fail | `ManagedDisk` guarded IO (`disk/managed.rs`), `DevError::is_fatal` (`blockdev.rs`) |
| Read on a healthy data vdev | lock-free passthrough to the backing disk (readers never affect parity consistency) | `array.rs::read` |
| Read on Failed/Rebuilding data vdev | reconstruct from survivors under the stripe lock; exact when survivors are intact (no way to detect a silently-corrupt survivor) | `degraded_read` → `reconstruct_missing` |
| Peer dies mid-reconstruction | mark + retry with remaining survivors (bounded) | `reconstruct_missing` retry loop |
| Write to Failed/Rebuilding **data** vdev | rejected (EIO). RMW old-data from an unfilled spare would fold garbage into shared parity | `array.rs::write` health gate |
| Write while a **parity** member is Rebuilding | parity spare **receives** the delta writes (`Member::writable`) — behind the rebuild cursor this keeps rebuilt regions current; ahead of it, garbage that rebuild overwrites | fuzz/sim-found; do not "simplify" this asymmetry away |
| Parity member write/read fails | redundancy degrades, the guest write still succeeds | `array.rs::write` |
| **Zero writable parity** members | guest writes proceed with no intent marking (no parity left to keep consistent — marks are vacuous) | `array.rs::mark_regions_dirty` |
| > P members unavailable at a stripe | clean error; never fabricated data | `reconstruct_missing` |
| Rebuild | `replace_disk` (Failed members only) + resumable `rebuild_step` under stripe locks, coexists with live IO | `array/rebuild.rs` |
| Fatal error on the spare mid-rebuild | spare ends Failed and the dead rebuild state is dropped — a fresh `replace_disk` is immediately accepted (no manual `fail` needed) | `array/rebuild.rs` |
| Fatal **parity** error mid-recovery | member Failed, skipped for every later granule and at settle; recovery **completes on survivors** (one flaky parity disk must not wedge boot). A fatal **data**-read error still aborts — data is ground truth | `array/recover.rs` |
| Fatal error mid-scrub | disk marks itself Failed, scrub aborts with the error; the healthy-arrays-only gate refuses further steps | `array/scrub.rs` |
| Scrub | resumable `scrub_step`, healthy arrays only; UNRAID-style consistency policy (see §3) | `array/scrub.rs` |

Scrub's consistency policy, per granule position (under the stripe lock):
recompute parity from the data disks and compare against stored parity.
Consistent ⇒ count `clean`. Inconsistent ⇒ trust the data disks, rewrite
parity to match them, count `repaired_parity`. There is no attribution and
data is never repaired — a silently-corrupt data disk is *adopted* into
parity (the accepted trade of the design, pinned by
`scrub_consistency.rs::scrub_adopts_data_corruption_into_parity`). The
report is `ScrubReport { cursor_granule, total_granules, done, clean,
repaired_parity }`.
