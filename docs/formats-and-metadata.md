# On-Disk Formats, Metadata & Config Replication Protocol

> **Scope:** Exact code-verified layouts for sealed metadata pages, pool configuration, 1-phase uniform `ConfigMirror` replication, write-intent logs, rebuild checkpoints, GPT partitions, host directory, and runtime files.  
> **Owned Crates / Entry Points:** `crates/ferraid-core/src/{format/,meta.rs,config_store.rs,intent.rs,bitset.rs,checkpoints.rs}`, `crates/ferraid-datapath/src/disk/{gpt/,member_format/,host_config.rs,intent_resolve.rs,checkpoints.rs,pool_lock.rs,config_inspect.rs}`.  
> **Related Docs:** [architecture.md](architecture.md) · [invariants.md](invariants.md) · [contracts.md](contracts.md)

## 1. `SealedFrame` & `AbSlot`

Defined in `crates/ferraid-core/src/format/sealed.rs` and `crates/ferraid-core/src/format/ab_slot.rs`.

- **4 KiB-aligned frame layout (`SealedFrame`):** Every persistent v2 record is a contiguous `PAGE_SIZE = 4096`-aligned frame: `[SealedHeader (32 B) | payload (payload_len B) | zero padding to 4 KiB]`.
  - **`SealedHeader`** (`SEALED_HEADER_LEN = 32`, `zerocopy` `repr(C)`, `align_of == 1`): `magic: [u8; 8]` (`FORMAT_MAGIC = *b"FERRAID\0"`), `version: U16` (`FORMAT_VERSION = 2`), `role: u8` (`PageRole::{Config = 1, IntentHeader = 2, IntentBitmap = 3, TaskCheckpoints = 4}`), `pad: u8` (must be `0`), `payload_len: U32`, `checksum: [u8; 16]` (`XXH3-128` LE over `header[0..16] || payload[0..payload_len]`).
- **Single `Codec` trait (2 implementations):** `Cbor<T>` (`ciborium`, rejecting trailing CBOR bytes with `CborError::TrailingBytes`) for `Config`, `TaskCheckpoints`, and `IntentHeader`; raw `zerocopy` `IntentBitmapCodec` (zero codec allocations) for `IntentBitmap`.
- **Decode & anti-OOM contract:** `SealedFrame::inspect_header` validates magic/version/role/pad and enforces `payload_len <= max_slot_bytes - 32` strictly before allocation. `SealedFrame::decode_aligned` authenticates `XXH3-128` strictly **before** checking trailing final-page zero-padding (`is_all_zero`), then calls `C::decode`.
- **Unified contiguous A/B state machine (`AbLayout` & `AbSlot`):**
  - Strictly two slots (`Slot::{A = 0, B = 1}`): `Slot A = [base_off .. base_off + slot_bytes)`, `Slot B = [base_off + slot_bytes .. base_off + 2 * slot_bytes)`.
  - **`Config` & `TaskCheckpoints`** use `AbLayout::meta(role)` (`base_off = 0`, `slot_bytes = META_SLOT_BYTES = 512 KiB`, `1 MiB` total container == `DEFAULT_META_PARTITION_BYTES`). **`IntentHeader` & `IntentBitmap(k)`** use `AbLayout::single_page(role, base_off)` (`slot_bytes = PAGE_SIZE = 4 KiB`).
  - `read_slots` completes single-page records in 1 `read_at`, and multi-page records in 2 `read_at`s (page 0 header check → contiguous tail read strictly after `payload_len` and `dev_len` bounds checks).
  - `open` reads both slots and runs the semantic `validate` closure on every `SlotRead::Valid` value **before** comparing epochs (`>= 1`); highest valid epoch wins and equal-epoch ties break to `Slot::A` (an invalid higher-epoch slot falls back to the intact older slot). `open_lockless` / `read_slots_lockless` add 1 bounded retry if both slots report `FrameError::ChecksumMismatch` (closing the 2-commit ABA race against a concurrent writer).
  - `init_both` / `init_both_unflushed` write `Slot::A` at `epoch = 1` and `Slot::B` at `epoch = 2`, returning `AbSlot { live_slot: Slot::B, epoch: 2 }`.
  - `next_write_slot()` returns `Some((live_slot.other(), slot_off, epoch + 1))` without mutating `self` (`None` on `u64::MAX` overflow); `commit_flip(slot, new_epoch)` is called strictly *after* `dev.flush()` succeeds.
  - `write_slot` / `write_frame` return `AbSlotWriteError::{DevWrite, DevFlush, Frame, DeviceTooSmall}`, separating pre-flush write errors from post-write flush errors (`InDoubt`).

---

## 2. `Config` Slots & `ArrayMeta`

Defined in `crates/ferraid-core/src/format/config_page.rs` and `crates/ferraid-core/src/meta.rs`.

The exact same `1 MiB` contiguous A/B layout (`CONFIG_LAYOUT = AbLayout::meta(PageRole::Config)`, `CONFIG_SLOT_BYTES = META_SLOT_BYTES = 512 KiB`, `CONFIG_MIN_BYTES = 1 MiB`: Slot A @ `0`, Slot B @ `512 KiB`) lives on both GPT Partition 2 (`FERRAID_META_TYPE_GUID`) and the host `config.img` file.

### Frozen v2 CBOR Storage Schema (`*Doc` Isolation)

Every persistent schema uses private `*Doc` structs with `#[serde(deny_unknown_fields)]` so domain refactors cannot silently alter on-disk CBOR (`ConfigSlotEncodeRef` borrows `&ArrayMetaDoc` during commits to avoid cloning across replicas):

- **`ConfigSlotDoc`:** `{ epoch: u64 (> 0), seqno: u64 (> 0), parent_hash: Hash128, meta: ArrayMetaDoc }`.
- **`ArrayMetaDoc`:** `{ format_version: u32 (== 2), config_placement: ConfigPlacement, array_guid: PoolGuid, array_name: PoolName, region_size: u64, io_align: u32, members: Vec<MemberDoc> }`. `payload_hash` (`canonical_meta_hash`) is `XXH3-128` over the canonical CBOR encoding of `ArrayMetaDoc`, independent of `seqno`, `epoch`, and `parent_hash`.
- **`MemberDoc`:** `{ part_uuid: PayloadPartUuid, role: MemberRoleDoc, state: MemberState, usable_bytes: u64, meta_part_uuid?: MetaPartUuid }`. `MemberRoleDoc` is **externally tagged** (`Data { slot: u8 }` | `Parity { slot: u8, parity_epoch: u64, intent_part_uuid?: IntentPartUuid }`), avoiding `serde`'s `ContentDeserializer` `is_human_readable()` bug on binary `bstr(16)` fields and keeping `ferraid-parity` `serde`-free. On-disk config-replica presence is encoded directly by `meta_part_uuid: Some(...)`.
- **Binary CBOR vs JSON encoding:** `Guid` (inherited by all `define_nonzero_guid!` wrappers) and `Hash128` inspect `is_human_readable()` to serialize as compact 16-byte `bstr(16)` in CBOR on disk and canonical hyphenated UUID / 32-hex strings in JSON / RPC / CLI.

### `ArrayMeta` Schema & Typed Identity
- **Limits:** `ARRAY_META_FORMAT_VERSION = 2`, `MAX_MEMBERS = 258` (`255` `GF(2^8)` data slots + `3` parity slots; worst-case 258-member CBOR fits comfortably inside `512 KiB`), `MAX_ARRAY_NAME_LEN = 63`, `MIN_IO_ALIGN = 512`, `MAX_IO_ALIGN = 65536`, `DEFAULT_IO_ALIGN = 4096`.
- **`ConfigPlacement` & `IntentPlacement`:**
  - `ConfigPlacement::OnDisk` *(default)*: GPT Partition 2 on freshly formatted whole disks + host `config.img` (adopted `--keep-existing-data` whole data disks remain zero-touch with `meta_part_uuid = None`).
  - `ConfigPlacement::Host` (`--host-only-config`): host `config.img` only (zero on-disk Partition 2 or Partition 3; sole mode allowing kernel partition-leaf payload members).
  - `IntentPlacement::{OnDisk, Host}` (`#[default] OnDisk`, derived via `ArrayMeta::intent_placement()` from parity members' `intent_part_uuid` with zero duplicate CBOR field): `OnDisk` stores each parity member's write-intent log in its own `8 MiB` same-disk GPT Partition 3 (`intent_part_uuid = Some(...)`, zero host `intent_*.img` files); `Host` (`--host-only-intent`, `--intent-log-dir`, or `--host-only-config`) stores write-intent logs off-array in `<intent_dir>/<pool_guid_hex>/intent_<member_uuid_hex>.img` (`intent_part_uuid = None`).
- **Typed UUIDs (`define_nonzero_guid!`):** `Guid([u8; 16])` allows zero; `PoolGuid`, `PartUuid`, `PayloadPartUuid`, `MetaPartUuid`, and `IntentPartUuid` reject all-zero values on parse, construct, and deserialize. `Hash128` holds XXH3-128 digests. Zero-alloc display helpers: `ShortHex` (first 12 hex chars) and `ShortGuidEllipsis` (`xxxx...yyyy`).
- **`PoolName`:** Matches `^[A-Za-z0-9][A-Za-z0-9._-]{0,62}$` and rejects `".."`.
- **`MemberMeta`:** `part_uuid: PayloadPartUuid`, `role_spec: MemberRoleSpec::{Data { slot: DataSlot }, Parity { kind: ParityKind, parity_epoch: u64, intent_part_uuid: Option<IntentPartUuid> }}`, `state: MemberState::{Ok, Failed, Clearing, Syncing}` (`Clearing` data-only, `Syncing` parity-only; no retired/tombstone state), `usable_bytes` (non-zero; `MIN_IO_ALIGN` (512 B)-aligned for data members to support mixed 512e+4Kn pools, `ArrayMeta::io_align`-aligned for parity members), `meta_part_uuid: Option<MetaPartUuid>`. Deterministic label via `MemberMeta::label()`: `"data-{slot}"` or `"parity-{slot}"` (`0 = P`, `1 = Q`, `2 = R`).
- **`ArrayMeta::validate()`:** Enforces global UUID uniqueness across `array_guid`, `part_uuid`, `meta_part_uuid`, and `intent_part_uuid`, unique per-role `GF(2^8)` slots, `1..=3` parity (allowing 0 non-`Syncing` parities so a surviving `Syncing` parity can finish if `P0` is removed), `>= 1` non-`Clearing` data member, role-valid `Clearing`/`Syncing` states, `io_align <= region_size`, **uniform pool-wide `intent_part_uuid` presence across all parity members** (`MetaError::MixedIntentPlacement`), and **zero on-disk `meta_part_uuid`/`intent_part_uuid` when `config_placement == ConfigPlacement::Host`** (`MetaError::HostConfigForbidsOnDiskPartitions`).
- **Offline inspector:** `inspect_config_device` (`crates/ferraid-core/src/format/config_page.rs`) inspects Slot A (`0`) and Slot B (`512 KiB`), returning `SlotInspectStatus::{OutOfRange, Blank, ChecksumMismatch, Invalid { reason }, Valid(DecodedConfigPage)}` and selecting `active_slot` maximizing `(seqno, epoch)`.

---

## 3. `ConfigMirror` 1-Phase Uniform Commit Protocol

Defined in `crates/ferraid-core/src/config_store.rs`.

- **Replica identifiers:** `ReplicaId::Disk(MetaPartUuid)` (always `meta_part_uuid`, never payload `part_uuid`) or `ReplicaId::Host(usize)` (`Host(0)`).
- **Serialization & write order:** Single-writer enforced at compile time via `&mut self` (behind `AsyncMutex` in `coordinator/config.rs`). Canonical write order (`disk_then_host_indices`): all `Disk` replicas first, then `Host`.

### Update Flow (`try_update_reporting_failed`)
1. **Pre-flight (zero I/O):** Clones `current`, applies `edit`, sets `parent_hash = committed_hash`, validates and builds `EncodedConfigMeta` (hashing `&ArrayMetaDoc` once), checks `next_epoch` / `next_seqno` overflow, verifies `dev.len_bytes() >= CONFIG_MIN_BYTES` (recording `ConfigStoreError::ReplicaTooSmall` per undersized replica), and lazily probes any `ab == None` replica. Per-replica probe/size errors are recorded into `failed` (`target_slots[i] = None`) so surviving replicas still commit; returns `ConfigUpdateOutcome::Aborted` without advancing `next_seqno` only when zero replicas probe cleanly.
2. **1-Phase Monotonic Commit:** Advances `next_seqno` strictly before writing, then writes `(seqno, parent_hash)` with bumped `epoch` directly into `live_slot.other()` + `flush()` via `AbSlot::write_frame` across all probed replicas (disks first, then host), continuing past individual peer errors. Advances `rep.ab` strictly after `flush()` succeeds; **on `AbSlotWriteError::DevFlush`, `rep.ab` remains at the last confirmed-durable slot** so the next retry overwrites the same unconfirmed volatile slot and never clobbers the only confirmed-durable fallback slot.
3. **Outcomes (`ConfigUpdateOutcome<R>`):**
   - `Committed { seqno, value, durable_replicas, failed }` when `durable_replicas >= 1` (advances in-RAM `current`/`seqno`).
   - `InDoubt { seqno, failed }` when `durable_replicas == 0 && any_written` (in-RAM `current`/`seqno` unchanged; `next_seqno` stays past `seqno`).
   - `Aborted { failed }` when zero probes or zero `write_at`s succeeded.

### Assembly Consensus & Crash/Fork Recovery
1. **`read_agree_tagged` (strictly read-only, uniform replicas):** Reads both slots (`Slot::A @ 0`, `Slot::B @ 512 KiB`) on every replica uniformly (no disk-vs-host precedence or silent host overwrite). A read `EIO` on `ReplicaId::Host` is tolerated (marked for roll-forward) only when at least one disk replica (or another host replica) exists; it is fatal on a sole host replica (`Host`-only placement).
2. **Retired disk exclusion:** Picks the highest readable `seqno` (`best`). Any disk replica whose `meta_part_uuid` is not in `best.meta`'s active `MemberState::Ok` config-bearing members (failed, removed, or stale spare disks) is warned and **excluded** from `ConfigMirror::replicas` so `total_replicas()`, `disk_count()`, `roll_forward()`, and subsequent `update()` only touch active replicas.
3. **Conflict & single `parent_hash` rule:**
   - Equal `best.seqno` with differing content on any two replicas → `ConfigStoreError::Diverged { seqno, replicas }`.
   - Active replica (disk OR host) at `older.seqno < best.seqno`: auto roll-forward **only** when `older.seqno + 1 == best.seqno && older.payload_hash == best.parent_hash`. Any `parent_hash` mismatch or active lag `>= 2` seqnos → `ConfigStoreError::LineageDiverged { older_seq, newer_seq, replicas }`.
   - Both variants carry structured `Vec<ReplicaSummary>` (`conflict_replicas()`) so operators can resolve conflicts via `ferraid pool recover --accept-replica <target>`.
4. **`roll_forward_reporting_failed` (`ReplicaRepair`):**
   - `Clean`: issues `dev.flush()` (flushing any volatile slot left by a prior flush EIO).
   - `Commit`: writes the agreed `best` slot to `live_slot.other()` (or both `[Slot::A, Slot::B]` when `ab.is_none()`), preserving `rep.ab` on flush EIO.
5. **Operator conflict recovery (`read_best` & `ConfigMirror::force_adopt`):** `read_best` / `read_best_with_slot` / `read_best_lockless` read a single replica without running `read_agree`. `force_adopt` commits the operator-selected replica document across all active replicas at `seqno = max(min_seqno, max_observed_seqno) + 1` with `parent_hash = accepted.payload_hash`.

---

## 4. `IntentLog` (Per-Parity Write-Intent Bitmap)

Defined in `crates/ferraid-core/src/intent.rs`, `crates/ferraid-core/src/bitset.rs`, and `crates/ferraid-core/src/disk/parity.rs`. Never shared across parity disks.

- **Layout (v2 `FERRAID\0`, contiguous `4 KiB` A/B pairs via `AbLayout::single_page`):**
  - Pages `0, 1` (`INTENT_HEADER_LAYOUT`, `base_off = 0`): `Cbor<IntentHeaderDoc>` (`#[serde(deny_unknown_fields)]`: `{ array_guid: PoolGuid, epoch: u64 (> 0), clean_shutdown: bool, region_count: u64, region_size: u64, parity_epoch: u64, parity_part_uuid: PayloadPartUuid }`) inside a 4 KiB `SealedFrame` (`PageRole::IntentHeader = 2`). Validated against geometry and backing `dev_len` (`ParsedIntentHeader::try_from_doc`) before epoch comparison.
  - Pages `2 + 2k, 3 + 2k` (`base_off = (2 + 2k) * 4096`): raw `zerocopy` `IntentBitmapCodec` over `IntentBitmapBody` (`4,064 B` = `array_guid[16] + epoch: U64 + bits[4040]`, `+ 32 B SealedHeader = 4,096 B`, `PageRole::IntentBitmap = 3`). Both bitmap and header pages are sealed directly into pooled write-only 4 KiB `UnfilledBuf`s via `BufPool` + transactional `encode_sealed_page` (`0` codec heap allocations, zero extra memset).
  - Constants: `PAIR_BYTES = 4040`, `REGIONS_PER_PAGE = 32_320`, `device_len_required(rc) = (2 + 2 * ceil(rc / 32_320)) * 4096`.
  - Bits (`bitset.rs`): LSB-first (`byte = r / 8`, `mask = 1 << (r % 8)`); tail bits `>= len` masked to `0`; O(1) running popcount.
- **Mark/clear durability state machine:** `Clean` → `MarkingInFlight` (holds `persist_lock: AsyncMutex`, RAM bit remains `0`) → `DirtyDurable` (RAM bit set strictly after `dev.flush()` succeeds). Already-dirty RAM bits elide outside `persist_lock` with zero I/O. The first mark after a clean period updates `clean_shutdown = false` in the same flush. `set_clean_shutdown()` fails with `IntentError::DirtyRegionsPresent` if any bit is set.
- **All-dirty representation:** There is no on-disk "all-dirty" header bit. Initial creation, parity replacement, and double-corrupt bitmap pairs (`invalid_page_pairs_seen += 1`, `AbSlot` reset to `live_slot = Slot::B, epoch = 0`) represent all-dirty by setting all bitmap bits (`0xFF`). Missing/unreadable header pairs return `IntentError::NoValidHeader`, prompting callers to recreate all-dirty.
- **Failure policy:** `IntentLocation::OnDisk` (same-disk GPT Partition 3 `FERRAID_INTENT_TYPE_GUID`) fails the parity disk on fatal intent I/O error; `IntentLocation::External` (host `intent_*.img`) always degrades gracefully by latching RAM-only `intent_degraded = true` while keeping the parity disk `Healthy` and allowing writes to continue. Transient errors propagate for retry without degrading or failing.

---

## 5. `TaskCheckpoints` (`checkpoints.state` — Unified Off-Array Checkpoints & Last Sweep)

Defined in `crates/ferraid-core/src/checkpoints.rs` and persisted by `crates/ferraid-datapath/src/disk/checkpoints.rs`.

- **Layout:** Preallocated `1 MiB` contiguous A/B container (`CHECKPOINTS_LAYOUT = AbLayout::meta(PageRole::TaskCheckpoints)`, `CHECKPOINTS_MIN_BYTES = 1 MiB`: Slot A @ `0`, Slot B @ `512 KiB`, `PageRole::TaskCheckpoints = 4`), encoded via `AbSlot` + `Cbor<CheckpointsDoc>`. Kept on disk for the pool's lifetime (never unlinked when `entries` is empty so `last_sweep` persists). Same-process RMW updates are serialized by `CHECKPOINTS_FILE_LOCK: Mutex<()>` (`upsert_checkpoints`, `remove_checkpoint_for_member`, `write_last_sweep`); lockless readers use `AbSlot::open_lockless` (1 bounded ABA retry).
- **Frozen v2 CBOR schema (`CheckpointsDoc`, `#[serde(deny_unknown_fields)]`):**
  - Top-level: `{ epoch: u64 (> 0), array_guid: PoolGuid, entries: Vec<CheckpointEntryDoc> (0..=MAX_MEMBERS), last_sweep?: LastSweepDoc }`.
  - **`CheckpointEntryDoc`:** `{ task_kind: TaskKind (snake_case: rebuild_data | replace_parity | sync_parity | clear_data; #[serde(alias = "rebuild_parity")] on ReplaceParity for non-breaking v2 decode), clean_pause: bool, phase: u8 (0 for RebuildData/ReplaceParity/SyncParity; 0 = CLEAR_PHASE_PAYLOAD, 1 = CLEAR_PHASE_PARITY_TAIL for ClearData), old_part_uuid: PayloadPartUuid, new_part_uuid: PayloadPartUuid, new_meta_part_uuid?: MetaPartUuid, new_intent_part_uuid?: IntentPartUuid, cursor_bytes: u64, parity_epoch: u64 }`.
  - **`LastSweepDoc`:** Absorbs the removed `last_sweep.json` (`JobTerminalState` & `LastSweepSummary` live in `ferraid-core::array::status`, re-exported by `ferraid-proto::status`): `{ op: OpKind (Scrub | Verify), finished_at_unix_ms, duration_ms, clean_bytes, mismatched_bytes, repaired_parity, repaired_bytes, terminal: TerminalStateDoc (externally tagged: Succeeded | Cancelled | Interrupted | Failed { message }) }`.
- **Strict decode invariants:** `epoch > 0`, `entries.len() <= MAX_MEMBERS` (`258`, `entries: []` valid), non-zero typed GUIDs, `old_part_uuid == new_part_uuid` for `ClearData` and `SyncParity`, `new_intent_part_uuid.is_none()` and `parity_epoch == 0` for `RebuildData` and `ClearData`, no duplicate `old_part_uuid`, replacement tasks (`TaskKind::is_replacement()`: `RebuildData` / `ReplaceParity`) mutually exclusive with `ClearData` / `SyncParity`, and `last_sweep.op` restricted to `Scrub | Verify`. Missing, blank, or double-corrupt files load as `Ok(None)` (fail-safe because `Config` persists `MemberState::{Clearing, Syncing}` on disk).

| `TaskKind` | Condition | `compute_resume_plan` (`ResumeDecision`) |
|---|---|---|
| Any | Invalid entry, role mismatch, or unexpected `member_state` (`is_replacement()` requires `Failed`, `SyncParity` requires `Syncing`, `ClearData` requires `Clearing`) | `Invalid` |
| `ClearData` | `member_state == MemberState::Clearing` (zeroing is idempotent; no guest/degraded writes touch clearing disks or unpromoted tails) | `ResumeAt(cursor_bytes)` |
| `ReplaceParity` / `SyncParity` | `entry.parity_epoch != current_parity_epoch` | `RestartFromZero` |
| `RebuildData` / `ReplaceParity` / `SyncParity` | `clean_pause == true` | `ResumeAt(cursor_bytes)` |
| `RebuildData` / `ReplaceParity` / `SyncParity` | Crashed (`!clean_pause`), missing `boot_dirty_regions` or `region_size == 0` | `RestartFromZero` |
| `RebuildData` / `ReplaceParity` / `SyncParity` | Crashed, dirty regions with `r * region_size < cursor_bytes` empty | `ResumeAt(cursor_bytes)` |
| `RebuildData` / `ReplaceParity` / `SyncParity` | Crashed, sorted/deduped dirty regions with `r * region_size < cursor_bytes` non-empty | `RecomputeRegionsThenResume { regions, cursor_bytes }` |

Boot-time reconciliation across all entries, foreign `array_guid` rejection, `LastSweepSummary` preservation, `RestartFromZero` cursor/`clean_pause`/`parity_epoch` rewinding, R/W `clean_pause = false` clearing, spare/self-replace matching, and aligned `ClearData`/`SyncParity` cursor clamping is implemented purely in `reconcile_boot_checkpoints` (`crates/ferraid-core/src/checkpoints.rs`) and property-tested by `prop_boot_checkpoint_reconcile`.

---

## 6. UEFI GPT Layout & Member Partition Conventions

Defined in `crates/ferraid-datapath/src/disk/gpt/` (`mod.rs`, `codec.rs`, `plan.rs`) and `crates/ferraid-datapath/src/disk/member_format/`.

- **Codec (`gpt/codec.rs`):** Pure-Rust IEEE 802.3 CRC32 (`0xEDB8_8320`), Protective MBR (LBA 0, type `0xEE`), Primary GPT (LBA 1 + 128 × 128 B entries), Backup GPT (last LBAs). Validates `"EFI PART"`, revision `0x0001_0000`, CRCs, non-zero unique `part_uuid`s, non-overlapping bounds, and `MAX_ENTRY_ARRAY_BYTES = 4 MiB`. Falls back to Backup GPT when Primary is corrupt. Writes Backup → Primary → PMBR → `sync_data()`.
- **GPT Type GUIDs (`gpt/mod.rs`):**

| Constant | GUID | Purpose |
|---|---|---|
| `LINUX_FILESYSTEM_TYPE_GUID` | `0FC63DAF-8483-4772-8E79-3D69D8477DE4` | Fresh Data payload (Partition 1) |
| `FERRAID_PARITY_TYPE_GUID` | `66657272-6169-4470-8000-706172697479` | Parity payload (Partition 1) |
| `FERRAID_META_TYPE_GUID` | `66657272-6169-446D-8000-6D6574610001` | Replicated v2 `Config` A/B slots (Partition 2, `1 MiB`) |
| `FERRAID_INTENT_TYPE_GUID` | `66657272-6169-4469-8000-696e74656e74` | Same-disk parity write-intent log (Partition 3, `8 MiB`, default under `IntentPlacement::OnDisk`) |

Non-adoptable types (`is_non_adoptable_gpt_type`): `FERRAID_PARITY`, `FERRAID_META`, `FERRAID_INTENT`, EFI System (`C12A7328-...`), BIOS Boot (`21686148-...`), Microsoft Reserved (`E3C9E316-...`), and Linux Swap (`0657FD6D-...`).

- **Fresh layout (`gpt/plan.rs::plan_member_gpt`, `GPT_ALIGN_1MIB = 1 MiB`, `DEFAULT_META_PARTITION_BYTES = 1 MiB`, `DEFAULT_INTENT_PARTITION_BYTES = 8 MiB`):**
  - Partition 1 (Payload): `[1 MiB .. payload_end)`, label `"ferraid-data-{pool}"` or `"ferraid-parity-{pool}"`.
  - Partition 2 (Config Meta, when `has_config`): `[payload_end .. meta_end)` (`1 MiB` == `CONFIG_MIN_BYTES`), label `"ferraid-meta-{pool}"`.
  - Partition 3 (Write-Intent, when `has_disk_intent` on `MemberRole::Parity`): `[meta_end .. tail_end)` (`8 MiB`), `FERRAID_INTENT_TYPE_GUID`, label `"ferraid-intent-{pool}"`. When `has_disk_intent == true` on `MemberRole::Data`, the same `8 MiB` tail is reserved as unallocated slack after Partition 2 so identical physical drives formatted for data and parity get identical `usable_bytes` (`11 MiB` total GPT overhead when `has_config && has_disk_intent`, `3 MiB` when `has_config && !has_disk_intent`, `2 MiB` when `!has_config && !has_disk_intent`).
- **Adoption (`--keep-existing-data`):** Strictly **zero-touch** on adopted whole data disks (Option 3B): rejects raw/MBR disks, preserves the unique non-system, non-Ferraid GPT partition and `DiskGUID` verbatim with zero writes and `meta_part_uuid = None` (config replicas live on parity Partition 2 + host `config.img` under `OnDisk`, or host `config.img` only under `Host`). `zero_touch_usable_bytes` aligns `ZeroTouch` usable capacity down to `io_align` for `MemberRole::Parity` only, keeping exact partition length for adopted `MemberRole::Data` (`parity_cover` zero-extends the tail; boot-time ublk attachment exposes `align_down(usable_bytes, meta.io_align)` and logs a warning via `aligned_vdev_size_or_warn` if unaligned tail bytes are hidden).
- **Whole-disk slicing vs kernel partition leaves:** Whole disks are sliced virtually in userspace (`UringDev::slice` / `FileDev::slice`). Kernel partition leaves (`is_partition() == true`) are strictly restricted to `--host-only-config` (`ConfigPlacement::Host` + `IntentPlacement::Host`) payload-only pools (`ensure_partition_leaf_allowed`), verified against the parent disk's GPT using `SYSFS_SECTOR_BYTES = 512` (even on 4Kn disks).
- **Dedicated intent partitions (`disk/intent_resolve.rs`):** Resolved strictly on the parity member's own physical disk (`resolve_same_disk_intent_slice`, `SameDiskIntentSlice`; always `IntentLocation::OnDisk`, sharing the parity disk's `ExclusiveBacking`, zero cross-disk external GPT intent; spare reuse validated via `member_format::prepare_spare_disk`), and verified by `verify_intent_header_owner` (accepts all-zero blank or matching v2 `IntentHeader` validated against `dev_len`; fails closed otherwise).
- **Scoped wipe (`member_format/wipe.rs`):** `wipe_member_slices_locked` zeroes A/B header pages strictly inside authorized `WipeScope` targets (`[0, 512 KiB]` for `FERRAID_META_TYPE_GUID` / `zero_config_ab_headers`, `[0, 4 KiB]` for `FERRAID_INTENT_TYPE_GUID`, and `[0, 4 KiB, 512 KiB]` via `zero_ab_header_pages` for untyped raw containers) so sibling pools/members on shared disks are never clobbered.

---

## 7. Host Directories & Runtime Files

### Host Metadata (`crates/ferraid-datapath/src/disk/host_config.rs`, `checkpoints.rs`, `fs_atomic.rs`)
Single host config directory (`--host-config-dir`; default `$FERRAID_VAR_DIR/pools` or `/var/lib/ferraid/pools`). `effective_intent_dir` picks `--intent-log-dir` if set, else the resolved host config directory. Every file in `<pools_dir>/<pool_guid_hex>/` is a preallocated `AbSlot` container ensured via `ensure_sized_regular_file(path, min_size)` (`fallocate`, never truncates larger existing files; zero `.json` or `.tmp` rename files).

| Path | Size / Mode | Purpose |
|---|---|---|
| `<host_dir>/<pool_guid_hex>/config.img` | `>= 1 MiB` (`CONFIG_MIN_BYTES`), `0640 root:ferraid-mon` (dir `0750`) | Host v2 `Config` A/B replica (`O_NOFOLLOW`, `CONFIG_IMG_FILENAME`) |
| `<intent_dir>/<pool_guid_hex>/intent_<member_uuid_hex>.img` | `>= device_len_required`, `0600` (dir `0750`) | External per-parity `IntentLog` (never truncated on reopen) |
| `<intent_dir>/<pool_guid_hex>/checkpoints.state` | `>= 1 MiB` (`CHECKPOINTS_MIN_BYTES`), `0640 root:ferraid-mon` (dir `0750`) | Unified v2 `TaskCheckpoints` + `LastSweepSummary` A/B container (kept for pool lifetime with `entries: []`, never unlinked on empty `entries`) |

### Runtime Directory (`crates/ferraid-datapath/src/disk/pool_lock.rs`)
Base: `--run-dir` → `$FERRAID_RUN_DIR` → `/run/ferraid`. Per-pool directory: `<run_dir>/pools/<pool_guid_hex>/` (`0750 root:ferraid-mon`, fallback `0755`).

| Path | Mode / Schema | Purpose |
|---|---|---|
| `pool.lock` | `0600` | Exclusive non-blocking `flock` held by daemon or offline mutating op |
| `meta.json` | `0644` | Atomic `RuntimeMeta { pool_guid, pool_name, pid, boot_id, protocol_version, started_at_unix }` |
| `ublk.json` | `0600`, `UBLK_TABLE_SCHEMA_VERSION = 3` | Atomic `UblkRecoveryTable` (`pool_guid`, `config_hash`, per-vdev `{ label, dev_id, size_bytes }`) |
| `admin.sock` | `0600` | Root-only NDJSON IPC socket (`SocketRole::Admin`) |
| `mon.sock` | `0660 root:ferraid-mon` (fallback `0600`) | Read-only NDJSON IPC socket (`SocketRole::Observer`) |
| `/dev/disk/by-ferraid/<pool>/<member>` | symlink + `.pool_guid` (`0644`) | Stable vdev symlink directory; `.pool_guid` prevents same-name collisions |

---

## 8. Format Evolution Rules

- **Strict framing & wire isolation:** Every v2 frame enforces `pad == 0`, checksum authentication before trailing final-page zero-padding verification (`is_all_zero`), and `#[serde(deny_unknown_fields)]` on private `*Doc` structs (wire names pinned by golden-bytes CBOR tests in `ferraid-core`).
- **Hardcoded per-version slot spacing & resizing safety:** Slot B offsets are fixed constants per `FORMAT_VERSION` (`512 KiB` for v2 `Config`/`TaskCheckpoints`, `4 KiB` for v2 `Intent*`), never derived from `dev.len_bytes() / 2` — no interleaved striding, no anchor page, and no compression. Expanding a `1 MiB` Partition 2 (e.g. `gparted` or `truncate`) leaves both v2 slots untouched; shrinking to `512 KiB` leaves Slot A readable and Slot B `OutOfRange`.
- **Future v3 size-up contract:** Each `FORMAT_VERSION` owns one fixed Slot B offset (e.g. a future v3 could use `2 MiB` slots / `4 MiB` container). A v3 reader checks `SealedHeader.version` at offset `0` and, if Slot A is corrupted, probes the known version-keyed Slot B offsets (`[512 KiB (v2), 2 MiB (v3)]`) picking the highest authenticated `(seqno, epoch)`. In-place v2 → v3 upgrades extend the container → write + flush v3 Slot B → write + flush v3 Slot A → zero + flush old v2 Slot B (zero SPOF); v2 binaries reject `version == 3` with `FrameError::UnsupportedVersion(3)`.
- **Breaking layout changes:** Any incompatible v2 schema/header change must bump `FORMAT_VERSION` and add decoder tests in `crates/ferraid-sim/tests/sim/parser_contracts.rs` and `crates/ferraid-fuzz`.
- **Runtime & wire schema versions:** `ublk.json` is versioned independently by `UBLK_TABLE_SCHEMA_VERSION = 3` (mismatched tables trigger clean teardown and fresh vdev attach); IPC framing is versioned by `PROTOCOL_VERSION = 1` (checked pre-decode via `WireHeader`).
- **Offline inspection:** `ferraid inspect-config <target>` (`crates/ferraid-datapath/src/disk/config_inspect.rs`, `crates/ferraid-cli/src/inspect_config.rs`) scans `/sys/block` UNION `scan.extra_dirs` by default for pool targets (`resolve_config_replica_locations` → `ResolvedConfigReplicas`), opens targets strictly locklessly via `open_inspect_backing`, deduplicates replicas by payload, filters `MemberState::Ok` in `annotate_retired_replicas` to tag retired/failed/corrupt slots, and warns non-fatally with the standardized missing-member lines / JSON `missing_members` when `Ok` members are absent.
