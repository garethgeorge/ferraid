---
name: ferraid-format-change
description: Use when adding or evolving any persisted ferraid format - SVP-based metadata (the intent log or a new page store), the parity-disk tail metadata region layout, the JSON array config schema, or the JSON-over-unix-socket RPC wire protocol. Covers the crash-safety design decision tree, the new-page-type recipe, mandatory sim tests, and evolution/migration rules.
---

# ferraid-format-change: adding or evolving a persisted format

Every command below runs on the **host** (no VM needed) from the repo root
`/path/to/ferraid` unless noted. Format reference ("why" + exact field tables):
`docs/04-on-disk-formats.md`. Jargon (granule, region, SimDev, SimExecutor,
...) is defined in the glossary of the ferraid-onboarding skill
(`.claude/skills/ferraid-onboarding/SKILL.md`). One term used below that is
NOT in that glossary: `DiskRef`, the member-disk identifier enum
(`Data(u32)` | `Parity(u32)`, defined in
`crates/ferraid-common/src/disk_ref.rs`); its derived `Ord` sorts all
`Data(i)` before all `Parity(j)`, ascending index within each.

An "SVP" (self-verifying page) is the universal 4 KiB metadata container:
64-byte header (magic, version, role, array UUID, epoch, payload length) +
payload + 16-byte XXH3-128 trailer over the whole page with the trailer
zeroed. Defined in `crates/ferraid-common/src/format/svp.rs`; spec in
`docs/04-on-disk-formats.md` section 1.

## 1. Non-negotiables

- [ ] **Every persisted page is an SVP.** No raw structs on disk. Seal with
      `seal_page`, open with `open_page` (both in
      `crates/ferraid-common/src/format/svp.rs`). A single flipped bit anywhere
      in the page must fail validation (`SvpError::BadHash`).
- [ ] **A torn write must degrade to a DETECTABLE state with a defined recovery
      story.** A crash that lands only some of a page's 8 sectors must never
      produce a page that validates with mixed old/new content. SVP's
      whole-page trailer gives detectability for free; *you* must define what
      the caller does on `BadHash` (fall back to the other slot? recompute?
      treat as all-dirty?). "Return an error and give up" is not a story.
- [ ] **Formats carry version fields.** SVP pages carry `SVP_VERSION` (currently
      `1`); `read_page` rejects any other version with `BadVersion`. Payload
      codecs that may grow should keep explicit reserved/zero gaps.
- [ ] **No silent reinterpretation.** Changing the meaning of existing on-disk
      bytes requires an explicit migration, a new `PageRole`, or a version
      bump (concrete recipes: section 3, "Evolving an existing payload").
      Old pages must either still decode correctly or be cleanly
      rejected - never misread.
- [ ] **Treat `BadHash` as "slot gone, fall back", never as fatal.** It is the
      expected post-crash state, not an anomaly.

## 2. Design decision tree for new metadata

Ask, in order:

| Question | Answer | Shape to use | Existing exemplar |
|---|---|---|---|
| Does a **stale-but-valid** fallback keep the system SAFE (correct, possibly doing extra work)? | Yes | **A/B page pair with epoch pick**: every write goes to the non-live slot with a bumped epoch; open picks the higher-epoch slot that validates. A torn write loses at most the newest update and falls back to the previous durable state. | Intent-log header + bitmap pairs (`crates/ferraid-common/src/intent.rs`) |
| No - but can the content be **recomputed from other durable state**? | Yes | **Single-slot page + recompute-on-invalid**: a torn page fails validation, all its entries degrade to a sentinel, and a defined recovery pass recomputes them. | No live exemplar since the blocksum store's removal — its table pages used this shape (torn page read as all-unknown, healed by a recovery scan); recover the pattern with `git log -- crates/ferraid-common/src/blocksum.rs` |
| Neither stale-safe nor recomputable? | - | **Redesign.** ferraid has no journal/WAL primitive; do not invent one ad hoc. Restructure so the data fits one of the two shapes above. | - |

Why each exemplar chose its shape (full reasoning: `docs/04-on-disk-formats.md`
sections 2-3):

- **Intent log = A/B, because staleness is asymmetrically safe.** A torn *mark*
  write reads back clean - but `mark_dirty` flushes before returning, so the
  caller never proceeded to write data; nothing needs recovery. A torn *clear*
  reads back still-dirty - recovery recomputes that region unnecessarily.
  Wasteful, never wrong. If **both** slots of a bitmap pair are invalid, the
  log conservatively treats all of that pair's regions as dirty.
- The removed blocksum store exercised both other shapes (single-slot
  recomputable tables; A/B geometry superblock) — its code is a worked example
  in git history if you need the patterns.

## 3. Recipe: new SVP page type

1. **Reserve a `PageRole` discriminant** in
   `crates/ferraid-common/src/format/svp.rs`. Discriminants 1-7 are taken
   (`BlocksumSuperblock=1` and `BlocksumTable=2` are RETIRED with the blocksum
   store, `IntentLog=3`, `ParitySuperblock=4` reserved-but-never-written,
   `IntentBitmap=5`, `MetaAnchor=6`, `ConfigHeader=7`). Take the next free
   value (8+). Additive only - never renumber, and **never reuse a retired
   discriminant**: roles 1-2 stay reserved forever so any surviving old page
   is cleanly rejected instead of silently misread. Update **both** the enum
   and `PageRole::from_u8` (it is an exhaustive match returning `None` for
   unknown bytes), plus the `role_roundtrips_through_u8` test's role list.
2. **Design the payload codec**: fixed little-endian offsets, explicit reserved
   (zeroed) gaps for future fields, payload <= `PAYLOAD_CAPACITY` (4016 bytes).
   Include the array UUID in superblock/header-style payloads and cross-check
   it against the SVP header UUID on decode (see `decode_header` in
   `crates/ferraid-common/src/intent.rs` for the pattern, including its
   geometry cross-checks).
3. **Build a store module** in `crates/ferraid-common/src/` (NOT under
   `format/` - only `svp.rs` lives there), following
   `crates/ferraid-common/src/intent.rs` conventions:
   - Generic over `D: BlockDev` so it runs identically on `SimDev` (tests)
     and `UringDev` (daemon). Stores that live on a member disk get a
     `WindowedDev` view of their reserved range
     (`crates/ferraid-common/src/dev_adapters.rs`) — the store's code sees an
     ordinary little device starting at offset 0 (pattern: the intent log in
     each parity disk's tail window, `meta_region.rs::intent_window`).
   - Every public method takes `&self`; all mutable state lives in one
     `struct State` behind a single `RefCell`. Hard rule of the
     single-threaded cooperative model: **never hold a `RefCell` borrow across
     an `.await`** - copy out, drop the borrow, await IO, re-borrow.
   - Page IO through `AlignedBuf` (from `crates/ferraid-common/src/blockdev.rs`)
     with a small reuse pool (`take_buf`/`return_buf`, capacity ~4-8; intent
     uses `BUF_POOL_CAP = 4`).
   - `BTreeMap` (never `HashMap`) for any iterated collection - deterministic
     order is required for sim reproducibility.
   - Provide `Params` with a `device_len_required()` sizing method, plus
     `create(dev, params)` and `open(dev)` constructors and a
     `DeviceTooSmall` check.
4. **Epoch discipline.** `create` seals A/B slots with epochs 1 then 2
   (deterministic pick of B). Keep one `next_epoch: u64` counter for the whole
   store; on `open`, initialize it to the **max epoch seen across every slot
   you will later A/B-compare** (see `IntentLog::open` in
   `crates/ferraid-common/src/intent.rs`, which maxes over the header and all
   bitmap slots). Bump before every seal. For A/B pairs, write the non-live
   slot and only advance the live pointer after the write **and** `dev.flush()`
   succeed; on error, revert in-RAM state so a retry is clean (see the
   error-path state reverts in `intent.rs`, pinned by
   `write_error_leaves_region_clean_then_retry_succeeds`).
5. **Wire creation-time formatting** into `crates/ferraidd/src/pool_create.rs`
   if the store is created at array-create time (see step list in section 6).

### Evolving an existing payload (already-shipped store)

Never bump `SVP_VERSION` (hard break, see Footguns). Pick the first row that
applies:

| Situation | Approach | Verified detail |
|---|---|---|
| The new field fits an existing **reserved (zeroed) gap** in the payload, and zero is a safe "absent/default" value | Claim the gap bytes; decode zero as the default. Old pages already carry zeros there (`seal_page` zeroes the whole page before writing). | The SVP header's reserved bytes (offset 11 and 38..64, layout comment in `crates/ferraid-common/src/format/svp.rs`) follow the same rule at the container level |
| No gap, but the field can be **appended at the payload tail** and the old decoder tolerates longer payloads | Append; gate decode on payload length - shorter payload means field absent, use the default. First CHECK the old decoder only errors on too-short (`decode_header` in `intent.rs` checks `payload.len() < HDR_LEN` and ignores trailing bytes). | `decode_header` in `crates/ferraid-common/src/intent.rs` |
| Neither (zero unsafe as default, or the layout must be repacked) | **New `PageRole` carrying the superset payload.** `open()` tries `open_page(NewRole, ...)`; on `SvpError::BadRole` (a *valid* page of the wrong role - hash is checked first, so corruption still surfaces as `BadHash`) fall back to `open_page(OldRole, ...)` and decode the legacy layout with defaults. Every subsequent seal writes the new role, so the store upgrades on first flush. For A/B stores the epoch-pick loop must accept BOTH roles during the transition. | `open_page` role check in `crates/ferraid-common/src/format/svp.rs` |

Whichever row you pick, add one test: seal a page with the OLD encoder
(copy the old `encode_*` into the test as a fixture) and assert the NEW
`open()` decodes it with defaults. The section 4 crash sweep must still pass -
a torn upgrade write may leave one old-role and one new-role slot.

## 4. Mandatory tests

Copy the existing templates - do not write these from scratch.

| Test | Template to copy | What it must assert |
|---|---|---|
| Unit roundtrip | `seal_open_roundtrip` in `crates/ferraid-common/src/format/svp.rs` tests + `header_roundtrip` in `intent.rs` tests | encode -> seal -> open -> decode reproduces every field |
| Reject wrong role / UUID | `role_mismatch`, `uuid_mismatch` in `svp.rs` tests | opening with the wrong expected role/UUID fails with `BadRole`/`BadUuid`, not garbage |
| Bit-flip sweep | `bit_flip_at_every_position_fails` in `svp.rs` tests | flip every bit at every byte position of a sealed page; `open_page` fails for all 4096*8 flips |
| Sim persistence suite | `crates/ferraid-sim/tests/intent_persistence.rs` (whole file) | the four REQUIRED cases below |

REQUIRED sim persistence cases (new file under `crates/ferraid-sim/tests/`):

- [ ] **create -> write -> reopen roundtrip**: create on a `SimDev`, write
      entries, flush, drop the store, `open` on a *fresh* `SimExecutor`, read
      everything back (durability, not cache - template:
      `mark_ranges_persist_across_reopen`).
- [ ] **crash-mid-flush sweep**: for each cut point `k`, establish an all-old
      durable baseline, write new values, spawn the flush, `ex.step()` exactly
      `k` times, `dev.power_cut()`, reopen, and assert every page reads back
      **all-old, all-new, or all-invalid-sentinel - never mixed**. Assert the
      sweep actually saw both all-old and all-new outcomes (template:
      `crash_mid_clear_is_never_corrupt`).
- [ ] **ErrIo fault**: `dev.push_fault(OpKind::Write, FaultAction::ErrIo {
      transient: true })`; the operation returns the device error, in-RAM
      state stays consistent (region still clean / live slot unchanged), and
      a retry succeeds and persists (template:
      `write_error_leaves_region_clean_then_retry_succeeds`).
- [ ] **Same-seed determinism**: the same master seed reproduces a
      byte-identical `dev.durable_snapshot()` after a partial flush +
      power cut; a different seed diverges (template:
      `same_seed_reproduces_durable_image`).

Run them (host, repo root):

```
cargo test -p ferraid-common svp
```
Expected: `test result: ok` (all SVP unit tests pass; more after you add tests).

```
cargo test -p ferraid-sim --test intent_persistence
```
Expected: `test result: ok. 8 passed` (count as of the M2 refactor, which
added `windowed_tail_log_survives_underlying_power_cut`; your new
`--test <your_store>_persistence` file gets its own line).

## 5. Mirrored config and RPC evolution rules

**Mirrored config document** (`ArrayMeta`/`MemberMeta`/`ReplacementMeta` in
`crates/ferraid-common/src/meta.rs`, JSON via `serde_json`, persisted in the
A/B config slots on every member disk by `crates/ferraid-common/src/
config_store.rs`; schema table in `docs/04-on-disk-formats.md` §3.2). There
is no host config file — this document, mirrored across disks, is the
array's only identity/membership record.

| Rule | How |
|---|---|
| New fields must be optional | `#[serde(default)]` or `#[serde(default = "fn_name")]` (existing examples: `ArrayMeta.granule_size`/`region_size`, `ArrayMeta.replacements`) so an older document (adopted from a disk formatted by older code) still deserializes |
| Validate every new field | add checks to `ArrayMeta::validate` (and `ArrayLayout::new`/`to_layout` for geometry); a document that decodes but is nonsense must fail validation with a specific `MetaError` variant. `write_slot`/`ConfigMirror::update`/`format` all call `validate` before committing — a new field's validation runs on every future commit, not just at format time |
| Never remove/rename required fields | `array_guid`, `array_name`, `members` (and each `MemberMeta`'s `guid`/`name`/`role`/`state`) are load-bearing; renames break every deployed pool. (The blocksum-removal and on-disk-metadata refactors deleted the entire old host-config schema — `array_uuid`/`data_disks`/`parity_disks`/`control_socket`/`verify`/`blocksum_path`/`intent_path` — as a one-time, pre-approved break, not a precedent for casual removal now) |
| Document | update the schema table in `docs/04-on-disk-formats.md` §3.2 in the same PR |

A new path/identity field lives on `MemberMeta`, not as a top-level
`ArrayMeta` field, if it's per-member (e.g. a future rebuild-cursor field —
see the ferraid-roadmap skill §2). `ArrayMeta::validate` already checks
GUID/name uniqueness across members; extend those checks, don't bypass them.

**RPC** (`crates/ferraid-common/src/rpc.rs`; transport
`crates/ferraidd/src/ipc.rs`):

| Rule | Why |
|---|---|
| Enum variants: **additive only**, never remove or repurpose | `RpcRequest`/`RpcResponse` are externally tagged serde enums; an old peer receiving an unknown tag fails to deserialize (server replies `Error{message}`, it does not crash) - acceptable for new features, fatal for renames |
| New struct fields: `#[serde(default)]` | existing examples: `ArrayStats.degraded_reads/reconstructed_granules/disks_failed`, `StatusInfo.members/rebuild` - old messages missing them still decode |
| Payloads are named structs, never bare tuples | tuples cannot grow fields compatibly |
| Never change a field's meaning or type | silent reinterpretation ban applies to the wire too |

Transport facts you must not break: line-delimited JSON over a unix socket,
**one request per connection** (connect, write one `\n`-terminated line, read
one line, close), 5 s read/write timeout (`IO_TIMEOUT`), long-running requests
use `request_timeout(path, req, None)`. There is no framing header to version -
compatibility lives entirely in the serde rules above.

## 6. After the change

- [ ] Update `docs/04-on-disk-formats.md` **in the same PR**. It is the format
      source of truth: add the exact field-offset table, page map, constants,
      error variants, and the torn-write/recovery story for your format, in
      the same style as the existing sections. Add a row to the
      source-of-truth map at the top.
- [ ] If the store lives on a member disk and is created at array-create
      time: implement `device_len_required()` on your params (pattern:
      `IntentParams::device_len_required`, now consumed by
      `MetaGeometry::parity`), carve its window out of the tail region via
      `crates/ferraid-common/src/meta_region.rs` (the headroom below the
      intent window is the reserved slack for future structures), and wire
      sizing + `create` into `crates/ferraidd/src/pool_create.rs` (which
      reports per-member reserve/usable sizes in
      `FormatReport`/`FormatDiskReport`, printed by `cli_offline::cmd_create`).
- [ ] **`MetaGeometry` is itself a format surface.** *Formatting* derives the
      tail-window layout from `(dev_len, region_size, MetaParams)`, but
      *opening* an already-formatted disk uses its anchor's recorded
      `meta_len` as authority (`MetaGeometry::from_meta_len`) — so changing
      `MetaParams` defaults is safe going forward, but changing the layout
      formula itself, or an existing array's `region_size`, still moves the
      window and breaks opening existing arrays: treat either as an on-disk
      layout change. The anchor page and two mirrored-config slots at the
      very top of the region are already claimed (M3, in use on every
      member) — do not repurpose them.
- [ ] If recovery/scrub must react to your format's invalid pages, wire the
      recovery story into `crates/ferraid-common/src/array.rs`
      (pattern: the intent log's conservative both-slots-invalid ⇒ all-dirty
      fallback). For fuzz coverage, extend `build_rig_inner`
      in `crates/ferraid-sim/src/fuzz.rs`: add your store to the `Rig` struct,
      the `devs` reuse tuple, and both the fresh-create and reopen branches.
      No new phase is needed - the existing workload/crash/corrupt/fail phases
      power-cut every device, rebuild the rig, and call `core.recover()`, so
      anything wired into `ArrayCore` recovery is exercised automatically.
- [ ] Any change under `crates/ferraid-common/` is a core change: run the full
      validation ladder in the **ferraid-validate** skill (host `cargo test`,
      then VM `just ci`, then `just fuzz` / `just conformance` as that skill
      prescribes). Minimum host gate: `cargo test` from the repo root
      (covers ferraid-common + ferraid-sim; passes on macOS, no VM).

## 7. Footguns

| Footgun | Detail |
|---|---|
| Tearing granularity is 8 sectors per page | `PAGE_SIZE` (4096) = 8 x 512-byte sectors (`DEFAULT_ATOMIC_UNIT` in `crates/ferraid-sim/src/dev.rs`). `power_cut` keeps a random per-sector subset, so a "torn page" is any of the 2^8 survival patterns - your crash sweep relies on this physics. |
| `PAYLOAD_CAPACITY = 4016` bounds entries-per-page | Intent fits `REGIONS_PER_PAGE = 32128` bits per pair. Compute your per-page entry count from `PAYLOAD_CAPACITY`, assert it in a unit test, and handle the partial last page. |
| Retired `PageRole` discriminants are reserved forever | `BlocksumSuperblock=1` and `BlocksumTable=2` belong to the deleted blocksum store. Never reuse them for a new format: a surviving old SSD page would validate under the new role and be silently misread. Discriminants 6 (`MetaAnchor`) and 7 (`ConfigHeader`) are also taken; new roles take 8+. |
| A never-written region reads as zeros and must fail validation | The SVP trailer guarantees an all-zero page fails as `BadHash` (test `all_zero_page_fails_as_bad_hash`). Do not add any code path that treats an all-zero page as "empty but valid". |
| `SVP_VERSION` bump is a hard break | `read_page` rejects other versions outright; there is no multi-version reader today. Prefer new roles / reserved header bytes (27 zeroed, hash-covered bytes exist: offset 11 and 38..64) over a version bump. |
| `ParitySuperblock` (role 4) is reserved but never written | Parity disks as-built carry no superblock; parity data is positional from byte 0. Do not "fix" this in passing - it is a documented divergence (`docs/04-on-disk-formats.md`, divergence 1). |
| Parity-disk tail layout is spoken for | Each parity disk's tail metadata region holds, in order, the intent window (M2), then two mirrored-config slots and an identity anchor page (M3) — all in use, none of it free space. Data disks carry a smaller fixed tail reserve (anchor + config slots only, no intent window). Coordinate with the ferraid-roadmap skill before touching any tail-region layout, and never move the intent window (see the `MetaGeometry` checklist item in section 6). |
