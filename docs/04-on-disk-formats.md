# 04 — On-disk formats (reference)

Code-verified layouts for every persistent ferraid structure. Every constant,
offset, and size below is taken from the source cited under each section, not
from the original `PLAN.md`/`DESIGN.md` (removed, in git history; they had
drifted — see **As-built divergences** at
the end). Multi-byte integers are **little-endian** unless noted.

Source-of-truth map (note: paths differ from older docs):

| Format | Defining file |
|---|---|
| Self-verifying page (SVP) | `crates/ferraid-common/src/format/svp.rs` |
| Member identity anchor + tail metadata region | `crates/ferraid-common/src/meta_region.rs` |
| Mirrored config document + GUIDs | `crates/ferraid-common/src/meta.rs` |
| Mirrored config store (A/B slots, agreement protocol) | `crates/ferraid-common/src/config_store.rs` |
| Intent log (within the tail window) | `crates/ferraid-common/src/intent.rs` |
| Windowed device views | `crates/ferraid-common/src/dev_adapters.rs` |
| RPC wire types | `crates/ferraid-common/src/rpc.rs` |
| RPC transport | `crates/ferraidd/src/ipc.rs` |
| Create/grow/shrink | `crates/ferraidd/src/member_format.rs` (formatting primitives), `crates/ferraidd/src/pool_create.rs`, `crates/ferraidd/src/pool_admin.rs` |
| Discovery / assembly | `crates/ferraidd/src/discovery.rs` |
| Block-device contract | `crates/ferraid-common/src/blockdev.rs` |

---

## 1. SVP — self-verifying page

`crates/ferraid-common/src/format/svp.rs`. The universal 4 KiB metadata
container: a fixed 64-byte header, a payload, and a 16-byte XXH3-128 trailer
over the *whole page with the trailer zeroed*. Every intent-log record is an
SVP page (as was every record of the retired blocksum store — see §2).

Geometry constants:

| Const | Value | Meaning |
|---|---|---|
| `PAGE_SIZE` | `4096` | page = metadata IO unit |
| `HEADER_LEN` | `64` | fixed header |
| `TRAILER_LEN` | `16` | XXH3-128 trailer |
| `PAYLOAD_CAPACITY` | `4016` | `PAGE_SIZE - HEADER_LEN - TRAILER_LEN` |
| `SVP_MAGIC` | `u64::from_le_bytes(*b"FERSVP01")` | on-disk bytes `46 45 52 53 56 50 30 31` = ASCII `FERSVP01` |
| `SVP_VERSION` | `1` | current format version |

Header + page layout:

| Offset | Size | Type | Field |
|---|---|---|---|
| 0 | 8 | u64 LE | magic (`FERSVP01`) |
| 8 | 2 | u16 LE | format version (`1`) |
| 10 | 1 | u8 | page role (`PageRole` discriminant) |
| 11 | 1 | u8 | reserved (zero, hash-covered) |
| 12 | 16 | `[u8;16]` | array UUID |
| 28 | 8 | u64 LE | epoch (monotonic, stamped at seal) |
| 36 | 2 | u16 LE | payload length (valid prefix) |
| 38 | 26 | — | reserved (zero, hash-covered) |
| 64 | 4016 | bytes | payload (unused tail zeroed) |
| 4080 | 16 | u128 LE | trailer = XXH3-128 of page, trailer zeroed |

### PageRole (`u8` discriminant)

| Name | Disc. | Status |
|---|---|---|
| `IntentLog` (header) | 1 | in use |
| `IntentBitmap` | 2 | in use |
| `MetaAnchor` | 3 | in use (§3.1: member identity anchor) |
| `ConfigHeader` | 4 | in use (§3.2: mirrored config slot header) |

`from_u8` returns `None` for any other byte (incl. 0 and 255).

The discriminants 1/2 were previously assigned to the now-removed blocksum
store (`BlocksumSuperblock`/`BlocksumTable`); the current scheme reclaims them.
See §5 for why that pre-1.0 renumbering was safe and why the never-reuse rule
binds from here on.

### Trailer computation

`page_hash()` = XXH3-128, **seed 0**, over `page[..4080]` followed by 16 zero
bytes (= the whole page with the trailer treated as zero); stored LE at 4080.
`seal_page` zeroes the entire page first, so reserved bytes and the unused
payload tail are deterministic and hash-covered.

### Validation order (hash-first)

`read_page(page)`:
1. length == 4096 → else `BadLength`
2. recomputed hash == stored trailer → else `BadHash`
3. magic == `SVP_MAGIC` → else `BadMagic`
4. version == 1 → else `BadVersion`
5. returns `(SvpHeader{role,uuid,epoch,payload_len}, payload)` where the
   payload slice is `payload_len` clamped to `PAYLOAD_CAPACITY`.

`open_page(expected_role, expected_uuid, page)` calls `read_page`, then:
6. `header.role == expected_role` → else `BadRole`
7. `header.uuid == expected_uuid` → else `BadUuid`
8. returns `(epoch, payload)`.

**The hash is checked before anything else is trusted.** A valid `Ok` means
every byte is exactly as sealed.

### Errors (`SvpError`)

| Variant | Meaning |
|---|---|
| `BadLength` | page not exactly 4096 bytes |
| `BadHash` | trailer mismatch: torn or corrupt (catch-all for any bit change) |
| `BadMagic` | not an SVP page |
| `BadVersion` | version ≠ 1 |
| `BadRole` | valid page, wrong role |
| `BadUuid` | valid page, different array |
| `PayloadTooLarge` | `seal_page` given payload > 4016 |

### What a torn write looks like to `open_page`

A torn write mixes old and new bytes → recomputed hash ≠ stored trailer →
**`BadHash`**. An all-zero (never-written) region likewise fails as `BadHash`.
So metadata corruption is *always* attributable to the metadata file and never
confused with data-disk corruption. Test `bit_flip_at_every_position_fails`
proves a single flipped bit anywhere fails `open_page`.

**Footgun:** `PAGE_SIZE` (4096) = 8 × 512-byte sim/logical sectors — the
tearing granularity. A "torn page" is any subset of its 8 sectors surviving;
the whole-page trailer collapses all such cases to one `BadHash`. Treat
`BadHash` as "slot gone, fall back", never as fatal.

---

## 2. Retired formats: the blocksum store

The blocksum store (per-granule XXH3-128 content hashes on the SSD,
`blocksum.rs`) was **removed** along with verified reads; the trust model is
now UNRAID-style (data disks are ground truth — see docs/01 §3). The format
details live in git history.

What survives it:

- **PageRole discriminants 1 (`BlocksumSuperblock`) and 2 (`BlocksumTable`)
  were reclaimed.** They now mean `IntentLog` and `IntentBitmap`. This one-time
  pre-1.0 reuse was safe — no deployed arrays existed to hold stale blocksum
  pages, and roles are validated positionally so a stale byte at an old offset
  cannot be misread (see §1 PageRole and §5). The never-reuse rule binds for
  real from here on: no *currently* claimed discriminant may be reassigned.
- `DiskRef` (formerly defined in `blocksum.rs`) moved to its own module,
  `crates/ferraid-common/src/disk_ref.rs`.
- The config field `blocksum_path` is gone. So is the host config file it
  lived in: array identity and membership moved entirely onto the member
  disks (§3.2) in the on-disk-metadata refactor.

---

## 3. Tail metadata region: identity, mirrored config, intent log

Every member disk (data AND parity) reserves a region at its **end**; the
disk's usable/data area is the prefix `[0, usable)`. Addressing is top-down
from `aligned_end = align_down(dev_len, PAGE_SIZE)` (the sub-page slack
above it is never touched). `crates/ferraid-common/src/meta_region.rs`
computes the geometry; the anchor page and both config slots are laid out
and **in use** on every member (data and parity):

```
aligned_end − PAGE                       ANCHOR page      (in use — §3.1)
… − PAGE − 1*config_slot_bytes           CONFIG slot B    (in use — §3.2)
… − PAGE − 2*config_slot_bytes           CONFIG slot A    (in use — §3.2)
aligned_end − meta_len … slot A start    INTENT WINDOW    (parity disks only — §3.3)
```

The reserve is a **fixed** size on every member, data and parity alike
(production `META_RESERVE_BYTES = 512 MiB`, from `MetaParams::default`;
`config_slot_bytes = 256 KiB`). The geometry is therefore *identical* for
data and parity disks — the only difference is the use of the space below
the config slots: a parity disk fills it with its intent window (§3.3), a
data disk leaves it reserved (data disks carry no dirty-region tracking —
recovery reads them, never marks them). Because backing files are sparse,
the fixed reserve costs no real bytes until written.

Constructors: `MetaGeometry::data(dev_len, meta_len, config_slot_bytes)`
lays out a data disk; `MetaGeometry::parity(dev_len, region_size, params)`
lays out a parity disk from `params.reserve_bytes` and then **verifies** the
resulting intent window can cover `rc_cap = ceil(aligned_end / region_size)`
regions (the WHOLE disk at the array's region size — the upper bound on any
future parity cover this disk can serve). A fixed reserve makes this a
*check*, not a computation, and the window can never need relocating as the
array grows. `DiskTooSmall` if the disk cannot hold the reserve plus at
least one `region_size` (parity) / one page (data) of usable space below it,
or if the fixed window is too small for `rc_cap` (only reachable with an
absurd disk-size / region-size ratio; the 512 MiB window covers a 20 TB disk
down to ~64 KiB regions). `InvalidParams` for a zero/unaligned config slot,
a `meta_len` too small for the anchor + both slots, or a zero region size.

At *open* time the authority is the anchor's recorded `meta_len`
(`MetaGeometry::from_meta_len`) — so later changes to `META_RESERVE_BYTES`
can never mis-place an already-formatted disk's window. `::data`/`::parity`
(format) and `::from_meta_len` (reopen) share one private `assemble`
primitive, so they agree bit-for-bit on any `meta_len` the format side
could have produced.

### 3.1 Identity anchor page

One SVP page (role `MetaAnchor`) at `aligned_end - PAGE_SIZE`, written
**once** at `create`/`add` time and never rewritten at runtime — a torn
create simply leaves the disk unrecognized (re-run `create`/`add`). Fixed
little-endian payload, NOT JSON (must be decodable before any config
exists):

| Offset | Size | Type | Field |
|---|---|---|---|
| 0 | 32 | `[u8;32]` | `array_guid` (full 256-bit; bytes 0..16 must equal the SVP header uuid) |
| 32 | 32 | `[u8;32]` | `disk_guid` |
| 64 | 8 | u64 LE | `meta_len` (this disk's total tail-region bytes, incl. this page — lets discovery find a disk's windows without recomputing the sizing formula) |
| 72 | 1 | u8 | role hint (0 data / 1 parity; the **mirrored config is the authority** — this is a discovery cross-check only, logged loudly on disagreement, never fatal) |
| 73..76 | 3 | — | reserved (zero) |
| 76 | 4 | u32 LE | format version (`META_FORMAT_VERSION = 1`) |
| 80..96 | 16 | — | reserved (zero) |

`probe_anchor` reads the last aligned page and tries to decode it;
`Ok(None)` covers every "not a ferraid member" case (blank, foreign, torn) —
never fatal, that's what makes directory scanning safe. Discovery
(`crates/ferraidd/src/discovery.rs`) probes every candidate path's anchor,
requires they all agree on one `array_guid`, and excludes (with a warning)
any anchor that isn't a config member or replacement spare (a stale/ejected
disk of this array).

### 3.2 Mirrored config store (A/B slots)

`crates/ferraid-common/src/config_store.rs`. [`ArrayMeta`](#array-meta) (see
below) persisted in the two config slots reserved on **every** member disk —
the array's identity and membership now live entirely on the member disks
themselves; there is no host config file of any kind.

```
page 0    ConfigHeader SVP page: array_guid, seqno, blob_len, XXH3-128(blob)
page 1..  raw serde_json blob of the ArrayMeta, zero-padded to pages
```

Blob pages are deliberately NOT SVPs: the header's blob hash covers every
blob byte, so a torn write anywhere in the slot (header or blob) invalidates
the WHOLE slot atomically and the reader falls back to the other slot.
Write order within a slot: blob pages first, header page last, then flush —
a header can never validate against unwritten blob bytes even before the
flush.

Header payload (fixed little-endian, `HDR_LEN = 80`):

| Offset | Size | Type | Field |
|---|---|---|---|
| 0 | 32 | `[u8;32]` | `array_guid` (bytes 0..16 must equal the SVP header uuid) |
| 32 | 8 | u64 LE | `seqno` |
| 40 | 8 | u64 LE | `blob_len` |
| 48 | 16 | `[u8;16]` LE | XXH3-128 of the exact blob bytes (seed 0) |
| 64..80 | 16 | — | reserved (zero) |

**Versioning:** the version counter (`seqno`) lives in the header, not the
JSON blob, so the pick key is fixed-offset and codec-independent.
**`slot(seqno) = seqno % 2`** — consecutive seqnos alternate slots, so
writing version N+1 never touches the slot holding live version N; the
fallback a torn write lands on is always the previous committed version.

**Agreement protocol (assembly time):** single writer (the daemon). A
*committed* update wrote seqno N+1 to every live member and flushed them all
before the writer proceeded, so any future assembly whose disk set
intersects the old live set sees it. Assembly (`ConfigMirror::assemble`)
therefore adopts **the highest valid seqno found on any disk** and rolls it
forward (re-writes it) to every disk missing it:

- A seqno present on only some disks is a torn admin update; completing it
  and never-having-started are both consistent outcomes, and roll-forward
  is monotone — a returning stale disk can never override. Rolling *back*
  is the dangerous direction (an offline disk could "resurrect" a
  rolled-back doc later), so majority voting is deliberately not used here:
  a legal degraded subset could out-vote the newest committed doc.
- Two disks presenting the SAME seqno with DIFFERENT content is impossible
  under the single-writer discipline ⇒ `ConfigStoreError::Diverged`, manual
  intervention, never guessed at.

### `ArrayMeta` (the config document itself)

`crates/ferraid-common/src/meta.rs`. Serde JSON, validated
(`ArrayMeta::validate`) before every write:

| Field | Type | Notes |
|---|---|---|
| `array_guid` | `Guid` (64 hex chars) | array identity |
| `array_name` | string | the pool name (`ferraidd create <name>`); changeable |
| `granule_size` | u64 | `#[serde(default)]` (64 KiB); stripe-lock / background-step unit |
| `region_size` | u64 | `#[serde(default)]` (1 GiB); write-intent dirty-region unit |
| `members` | `Vec<MemberMeta>` | **canonical order**: `Data(i)`/`Parity(j)` = the i-th/j-th entry of that role — reordering is forbidden, RS coefficients and parity content are positional |
| `replacements` | `Vec<ReplacementMeta>` | `#[serde(default)]`; in-flight rebuild records (`old`, `new`, `role`) |

`MemberMeta { guid: Guid, name: String, role: MemberRole (data\|parity),
state: MemberState (ok\|failed), geom: MetaGeometry }`. `Guid` is a 256-bit id,
serialized as 64 lowercase hex characters; `Guid::uuid16()` gives the 16-byte
prefix used as the SVP header uuid (a routing hint only — the full GUID in the
payload is the authority). `geom` is the member's tail-region geometry
(`{aligned_end, meta_len, config_slot_bytes}`, all u64), recorded so a member
that is physically ABSENT at start (a degraded start — see docs/06) can still
be placed in the array's positional geometry and sized without reading the
disk; it is a **required** field (a document missing it is rejected, and
`ArrayMeta::validate` re-checks each member's `geom` via `MetaGeometry::check`).
Validation requires ≥1 data and ≥1 parity member, unique GUIDs/names,
well-formed member geometry, well-formed replacements, and a geometry that
passes `ArrayLayout::new`.

### 3.3 Intent log (per parity-disk tail window)

`crates/ferraid-common/src/intent.rs`. Durable dirty-region bitmap over the
array's positional offset space (mdraid-style write-intent log). One log
lives in the **intent window** of each parity disk's tail region (§ above)
and describes only that disk's own consistency (region `r` clean in disk
`j`'s log = "parity disk `j` is consistent with the data disks over `r`").
The logs are **not mirrors** of each other: divergent bitmaps are normal,
recovery works on their union, and each log clears its own bits.
`IntentLog` itself is a single-device structure; it runs over a
`WindowedDev` (`dev_adapters.rs`) view of the intent window, so all offsets
below are window-relative. Data disks have no intent window and no log.

### Window page map

```
page 0          header slot A   (IntentLog role, epoch 1)
page 1          header slot B   (IntentLog role, epoch 2)
page 2+2k       bitmap pair k, slot A   (IntentBitmap role)
page 3+2k       bitmap pair k, slot B
```

Page-number formulas: `header_page_no(slot) = slot`;
`bitmap_page_no(pair, slot) = 2 + 2*pair + slot` (slot 0=A, 1=B).

| Const | Value | Meaning |
|---|---|---|
| `REGIONS_PER_PAGE` | `32128` | `PAYLOAD_CAPACITY * 8` — regions per bitmap *pair* |
| `PAIR_BYTES` | `4016` | bitmap bytes per pair (== payload len) |
| `HDR_LEN` | `33` | header payload length |
| `BUF_POOL_CAP` | `4` | retained page-IO scratch buffers |

`num_pairs(rc) = ceil(rc / 32128)`;
`device_len_required(rc) = (2 + 2*num_pairs(rc)) × 4096`.

### Header payload layout (role `IntentLog`)

| Offset | Size | Type | Field |
|---|---|---|---|
| 0 | 16 | `[u8;16]` | array_uuid (cross-checked vs SVP header UUID) |
| 16 | 8 | u64 LE | region_count |
| 24 | 8 | u64 LE | region_size |
| 32 | 1 | u8 | clean_shutdown (0/1) |

### Bitmap payload (role `IntentBitmap`)

Raw bytes of a flat bitmap. Region `r` lives in pair `r / 32128`, at bit
`1 << (r % 8)` of byte `r / 8` of the global bitmap (`bit_index(r) = (r/8,
1<<(r%8))`). The last pair may be partial (`pair_byte_range` clamps to
`ceil(region_count/8)`).

### Slot / epoch pick rules

Every persist writes the **non-live** slot of a pair (or the header) with a
bumped epoch. `open` picks the newer valid slot per pair via `pick_newer(a, b)`:
higher epoch wins; if only one validated, take it; ties resolve to slot A
(unreachable with unique epochs). The next write then targets `1 - live`.

`pair_live` and `header_live` track the live slot; `next_epoch` is initialized
to the max epoch seen across the header and all bitmap slots at open.

### Both-slots-invalid fallback

If **both** slots of a bitmap pair fail SVP validation, that page's regions are
conservatively treated as **all dirty** (set every bit in `[k*32128,
min((k+1)*32128, region_count))`), `pair_live[k]` is set to 1 (so the next
write targets slot A), and `invalid_page_pairs_seen` is incremented. Neither
header slot valid → `NoValidHeader` (the log cannot open); the daemon then
**recreates that disk's log all-dirty** (full recovery for that disk — open
is per-disk, there is deliberately no cross-disk reconciliation).
Dirty-in-the-safe-direction: recovery does extra, never-wrong work.

### Mark-durability state machine

The invariant: **a region's RAM bit is set only after the flush that made it
durable completes.** A set bit therefore *always* means durable-dirty. Three
states fall out of this plus a single global persist slot (`persisting: bool`):

| State | Bit | Persist slot |
|---|---|---|
| `Clean` | unset | idle |
| `MarkingInFlight` | unset | held (this region's batch or another's) — callers **wait** (waker-parked, `range_lock`-style) |
| `DirtyDurable` | set (post-flush) | — re-marking is zero IO |

`mark_dirty(range)`:
1. Fast path: if every region already has its bit set → zero IO, `marks_elided++`, return.
2. `acquire_slot().await` (waits for any in-flight batch — the single slot also
   serializes read-modify-writes of the same 4 KiB bitmap page so concurrent
   updates cannot clobber each other's bits).
3. Re-decide under the slot (some regions may have gone durable while waiting);
   build page images = current durable bitmap + this batch's bits; the first
   mark after a clean period also clears the clean-shutdown flag in the same
   header write.
4. `write_jobs` seals+writes every affected page once, then one `dev.flush()`.
5. **On success:** set the RAM bits, advance `pair_live`/`header_live`,
   `marks_persisted++`, release slot, wake waiters.
6. **On failure:** revert (nothing committed — `bits`/live left untouched),
   release slot, wake waiters, propagate the error.

`clear_dirty(&[regions])` is the mirror (caller guarantees quiescence);
`set_clean_shutdown()` requires `dirty_count == 0` (else `DirtyRegionsPresent`)
and durably writes a header with `clean_shutdown = true`.

### Safety asymmetry (why A/B fallback is always safe)

- **Lost mark** (torn mark write) reads back **clean** — but the flush precedes
  return, so the caller never proceeded and nothing was written into the region.
  Recovery isn't even needed. Safe.
- **Lost clear** (torn clear write) reads back **still-dirty** — recovery
  recomputes that region unnecessarily. Wasteful, never wrong. Safe.

### Stats / errors

`IntentStats{dirty_count, invalid_page_pairs_seen, marks_persisted,
marks_elided}`. `IntentError`: `Dev`, `NoValidHeader`, `CorruptHeader`,
`DeviceTooSmall`, `InvalidParams` (zero region count/size or bad alignment),
`RegionOutOfRange{region}`, `DirtyRegionsPresent`.

---

## 4. RPC wire protocol

Types: `crates/ferraid-common/src/rpc.rs`. Transport: `crates/ferraidd/src/ipc.rs`.

**Transport:** line-delimited JSON over a **unix socket**, **one request per
connection** — client connects, writes one JSON line (`\n`-terminated), reads
one JSON line, closes. Server runs a single-threaded background accept loop
(nonblocking listener, `ACCEPT_POLL = 10 ms`). Per-connection read/write
timeout `IO_TIMEOUT = 5 s` on both ends; `request_timeout(None)` waits
indefinitely for the reply (used for long ops like `scrub`). A malformed request
line yields `RpcResponse::Error{message}` rather than a dropped connection. On
`serve`, a **stale socket inode** at the path is unlinked first — but only if it
is actually a socket (never a real file).

### `RpcRequest` (externally tagged enum)

| Variant | Payload | Meaning |
|---|---|---|
| `Ping` | — | liveness check |
| `Status` | — | request `StatusInfo` |
| `Stop` | — | clean shutdown |
| `Fail` | `{ disk: String }` | administratively fail a member (by config name) |
| `Replace` | `{ disk: String, path: String }` | swap failed member, start background rebuild |
| `Reattach` | `{ disk: String }` | rebuild a failed member onto its own recorded device |
| `Scrub` | — | start a background scrub (replies `Ok` on acceptance; poll `Status`) |

### `RpcResponse`

| Variant | Payload | Meaning |
|---|---|---|
| `Pong` | — | reply to `Ping` |
| `Status` | `StatusInfo` | reply to `Status` |
| `Stopping` | — | `Stop` accepted |
| `Ok` | — | no-payload success (Fail/Replace/Reattach/Scrub acceptance) |
| `Error` | `{ message: String }` | request could not be handled |

### Payload structs

`StatusInfo` is a thin wrapper over the ONE shared status document,
`ferraid_common::status::ArrayStatus` — the same serde value type the
coordinator builds inline in its `Status` handler and the CLI renders.
There is no daemon-internal snapshot type and no wire mirror; the wrapper
adds only the process/OS facts the daemon alone knows:

`StatusInfo { version: String, uptime_secs: u64, status: ArrayStatus,
vdevs: Vec<VdevInfo>, vdev_mounts: Vec<String> }` — `vdevs` is the
published ublk node list (empty until recovery completes) and
`vdev_mounts` its best-effort mountpoints from `/proc/self/mounts`
(parallel to `vdevs`, empty string = not mounted).

`VdevInfo { name: String, bdev_path: String (empty for internal parity, no ublk
node), size_bytes: u64 }`

`ArrayStatus { array_name, array_guid: Guid (64 hex), config_seqno: u64,
state: ArrayState ("healthy"|"degraded"|"rebuilding"|"recovering"),
stats: ArrayStats, dirty_regions: u64, members: Vec<MemberStatus>,
ops: Vec<OpProgress>, last_rebuild/last_scrub/last_recovery/last_idle_clear:
Option<*Summary>, granule_size, region_size, parity_cover: u64 }` (see
`crates/ferraid-common/src/status.rs`).

`ArrayStats` is the CORE struct carried verbatim (`reads, writes,
degraded_reads, reconstructed_granules, disks_failed, read_errors,
write_errors: u64`) — sums of every member's own `DiskMetrics`.

`MemberStatus { name, guid: Guid, role: MemberRole, state: MemberState (the
durable config state), dref: DiskRef, dev_path: String (empty for a missing
failed member's stand-in), health: DiskHealth (live RAM health),
size_bytes: u64, metrics: DiskMetrics }`.

`OpProgress { progress: Progress, elapsed_ms: u64 }` where `Progress { kind:
"recovery"|"rebuild"|"scrub"|"idle_clear", unit: "granules"|"regions",
cursor, total: u64, done: bool }` is the core's own typed progress value,
published verbatim from each step's report.

Each `*Summary` embeds the core's report struct whole plus the facts only
the daemon can stamp: `ScrubSummary { report: ScrubReport, duration_ms: u64,
error: Option<String> }`, `RebuildSummary { disk, dev_path: String, report:
RebuildReport, duration_ms, error }`, `RecoverySummary { report:
RecoveryReport, duration_ms, error }`, `IdleClearSummary { cleared_regions,
duration_ms, error }`. A failed operation records an error-BEARING summary
(never a bare log line); `ScrubReport.repairs` is a bounded sample of the
granule indices scrub rewrote, so status can say WHERE. There is no
attribution field (`adopted`/`repaired_data`/`unrecoverable`) — those
verdicts don't exist without content hashes (docs/01 §3).

### Additive-evolution convention

Payloads are **named structs, never bare tuples**, so fields can be added over
time. New fields added to a released wire struct carry `#[serde(default)]`
so an old peer's message missing them still deserializes. (Pre-release the
project ships CLI+daemon together and has restructured the wire freely —
the `ArrayStatus` consolidation dropped the v1 shims; the additive rule
binds from the first release onward.) Enum variants are externally tagged: sending a
**new request variant to an old daemon** fails to deserialize →
`Error{message}` (forward-incompatible for the tag itself; only *field*
additions are safe). There is no `Create`/`Add`/`Remove` request variant —
those verbs run entirely offline against the member disks and never talk to
a daemon.

---

## 5. Format evolution rules

- **SVP version.** `SVP_VERSION = 1`; `read_page` rejects any other version with
  `BadVersion`. Bumping the version is a **hard break**, not additive — old code
  will refuse new pages and vice-versa.
- **Page roles.** Discriminants 1–4 are claimed (`IntentLog`, `IntentBitmap`,
  `MetaAnchor`, `ConfigHeader`). Discriminants 1/2 previously belonged to the
  now-removed blocksum store; the current compact scheme deliberately reclaims
  them. This one-time pre-1.0 renumbering was safe because **no deployed arrays
  existed** when it happened, so no on-disk page carried a stale blocksum role,
  and because page roles are validated *positionally* — every role is read at a
  fixed, known device offset and checked against the role expected there, so a
  stale role byte at an old offset cannot be misread as a valid page of the new
  meaning. From NOW on the never-reuse rule applies for real: retired
  discriminants are NEVER reused — a reused discriminant would silently
  reinterpret old pages. New roles take new discriminants (5+); `from_u8`
  returns `None` for unknown bytes, so an old reader treats a future role as
  `BadRole` (a clean, non-corrupting rejection).
- **Reserved header space.** 27 header bytes are reserved and zeroed today:
  byte 11 (1) and bytes 38..64 (26). They are hash-covered, so a future reader
  can add fields there; an old reader still validates the page (it hashes the
  whole thing) but ignores the new bytes. Changing the *version* is the signal
  to interpret them.
- **Payload codecs** (the intent header, the anchor, the config-slot header)
  are fixed little-endian with explicit reserved gaps. Additions must consume
  reserved space or extend the tail and ride an SVP version bump.
- **Mirrored config document (`ArrayMeta`, JSON).** New optional fields must
  carry `#[serde(default)]` to stay backward-compatible; required fields
  (`array_guid`, `array_name`, `members`) cannot be dropped without a break.
- **Tail-region geometry.** `MetaGeometry` is recomputed from `(dev_len,
  region_size, MetaParams)` at *format* time, but *open* uses the anchor's
  recorded `meta_len` as authority (`MetaGeometry::from_meta_len`) — so
  changing `MetaParams` defaults or the layout formula is safe for opening
  already-formatted disks as long as `from_meta_len` still agrees with what
  the old formula could have produced. Changing an *existing* array's
  `region_size` still moves the intent window and breaks opening it: treat
  that as a format change.
- **RPC.** Adding a struct field with `#[serde(default)]` is additive-safe in
  both directions for messages that omit it. Adding an **enum variant** is only
  safe newer→same/older if the older peer never receives the new variant (it
  cannot decode an unknown tag).

---

## As-built divergences from PLAN.md / DESIGN.md

The original `PLAN.md`/`DESIGN.md` (git history; line refs below are to their
final revisions) are superseded; these are the concrete mismatches
found while verifying the code:

1. **Parity-disk superblock — NOT implemented.** `DESIGN.md:221` and
   `PLAN.md:132` describe a 4 KiB SVP at offset 0 of each parity disk with the
   parity data region starting at 1 MiB. As built, there is no parity
   superblock at all — `PageRole::ParitySuperblock` was never sealed or read and
   has since been **removed from the enum** entirely. `pool_create.rs` only
   *size-checks* parity disks and writes nothing to them; parity content is
   positional starting at **byte 0**. There is no 1 MiB offset.
2. **On-parity-disk intent bitmap — BUILT (M2), but per-disk, not mirrored.**
   `PLAN.md:109/133` and `DESIGN.md:223` describe a bitmap living on the
   parity disks, *mirrored* across them. As built (§3), each parity disk's
   tail log describes only that disk's own consistency — deliberately not a
   mirror (recovery unions the per-disk dirty lists; no cross-disk
   reconciliation). The SSD intent file (`intent_path`) is gone.
3. **Metadata "identical mirrors, one per SSD".** `PLAN.md:121` /
   `DESIGN.md:204` describe SSD metadata mirrored across SSDs. No SSD
   metadata exists anymore; each intent log's redundancy is its internal
   **A/B slots** plus the fact that losing a parity disk loses only that
   disk's own log (which a full rebuild replaces anyway).
4. **Doc path drift.** Older docs place `intent.rs` under `format/`; it lives
   at `crates/ferraid-common/src/intent.rs`. Only `svp.rs` is under `format/`.
