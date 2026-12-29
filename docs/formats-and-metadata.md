# On-Disk Formats, Metadata & Config Replication Protocol

> **Scope:** Exact code-verified layouts for sealed metadata pages, pool configuration, 1-phase uniform `ConfigMirror` replication, write-intent logs, rebuild checkpoints, GPT partitions, host directory, and runtime files.  
> **Owned Crates / Entry Points:** `crates/ferraid-core/src/{format/,meta.rs,config_store.rs,intent.rs,bitset.rs,checkpoints.rs}`, `crates/ferraid-datapath/src/disk/{gpt/,member_format/,host_config.rs,intent_resolve.rs,checkpoints.rs,pool_lock.rs,config_inspect.rs}`.  
> **Related Docs:** [architecture.md](architecture.md) · [invariants.md](invariants.md) · [contracts.md](contracts.md)

## 1. `SealedFrame`, `cbor` & `AbSlot`

Defined in `crates/ferraid-core/src/format/{sealed.rs,cbor.rs,ab_slot.rs}`.

- **Universal 32-byte header (`SealedHeader`, `zerocopy`, `repr(C)`, `align_of == 1`):**
  - `[0..8)` `magic: [u8; 8]` — `FORMAT_MAGIC = *b"FERRAID\0"`
  - `[8..10)` `version: U16` — `FORMAT_VERSION = 2`
  - `[10..11)` `role: u8` — `PageRole`: `Config = 1`, `IntentHeader = 2`, `IntentBitmap = 3`, `TaskCheckpoints = 4`
  - `[11..12)` `pad: u8` — must be `0`
  - `[12..16)` `payload_len: U32` — exact payload byte length
  - `[16..32)` `checksum: [u8; 16]` — single streaming `XXH3-128` LE over `header[0..16] || payload[0..payload_len]`
- **Two framing modes (`SealedFrame`):**
  - **Unpadded host POSIX files** (`encode_bytes` / `decode_bytes`): exact `32 + payload_len` bytes (used by `checkpoints.state`). Trailing bytes fail closed with `FrameError::NonZeroPadding`.
  - **4 KiB-aligned block-device slots** (`encode_into_aligned` / `encode_to_aligned` / `decode_aligned`): zero-padded to `align_up(32 + payload_len, 4096)`. Any non-zero byte in `[32 + payload_len .. aligned_len)` fails closed with `FrameError::NonZeroPadding`.
- **Error taxonomy (`FrameError<E>`):** `BadMagic`, `UnsupportedVersion(u16)`, `BadRole(u8)`, `NonZeroPad`, `PayloadTooLarge(u32)`, `Truncated`, `ChecksumMismatch`, `NonZeroPadding`, `Payload(E)`.
- **Strict CBOR (`format/cbor.rs`):** Backed by `ciborium` with frozen private `#[serde(deny_unknown_fields)]` wire DTOs (no `#[serde(flatten)]`). `encode_into` writes into `&mut [u8]` with zero heap allocations; `decode_exact` rejects trailing bytes; `bytes16` / `opt_bytes16` encode 16-byte identifiers as CBOR `bstr(16)` (`opt_bytes16` rejects `Some([0; 16])`). `CborSchema` blanket-implements `PayloadCodec`.
- **A/B slot state machine (`AbSlot`):**
  - Generalized over variable-length `SealedFrame` slots (4 KiB single-page intent pairs or 64 KiB multi-page config slots).
  - `read_slots` reads Page 0 of each slot first; single-page records finish with zero extra I/O, while multi-page records pre-check `SealedHeader` on Page 0 before issuing one contiguous read for `[4096..aligned_len)`.
  - `open` validates header, checksum, zero-padding tail, **and** domain payload on **both** slots before comparing `epoch()` (must be `> 0`). The higher valid epoch wins; **equal-epoch ties break to slot `0` (A)**. A multi-page torn write or semantically invalid higher-epoch slot fails validation and falls back cleanly to the intact older slot.
  - `init_both` / `init_both_unflushed` write slot A at `epoch = 1` and slot B at `epoch = 2`, returning `AbSlot { live_slot: 1, epoch: 2 }`.
  - `next_write_slot()` returns `Some((1 - live_slot, byte_off, epoch + 1))` without mutating `self` (`None` on `u64::MAX` overflow).
  - `commit_flip(slot, new_epoch)` is called strictly *after* `dev.flush()` succeeds.

---

## 2. `DecodedConfigPage` & `ArrayMeta`

Defined in `crates/ferraid-core/src/format/config_page.rs` and `crates/ferraid-core/src/meta.rs`.

The exact same `128 KiB` dual-slot layout (`CONFIG_SLOT_STRIDE = 64 KiB`, `CONFIG_MAX_SLOT_BYTES = 64 KiB`, `CONFIG_MIN_BYTES = 128 KiB`: Slot A at offset `0x00000`, Slot B at offset `0x10000`) lives on both GPT Partition 2 (`FERRAID_META_TYPE_GUID`, typically `1 MiB`) and the host `config.img` file (`128 KiB`). Small pools occupy a single 4 KiB page per slot (zero extra reads on open); maximum-size `GF(2^8)` pools (255 data + 3 parity = 258 members) grow transparently across multiple 4 KiB pages within the 64 KiB slot stride.

### `DecodedConfigPage` CBOR Wire Payload (`PageRole::Config = 1`)

Frozen private `#[serde(deny_unknown_fields)]` DTO (`ConfigSlotWire`, implemented via `CborSchema` + `EpochPayload`):
- `epoch: u64` (`>= 1`), `seqno: u64` (`>= 1`), `parent_hash: bstr(16)` (`[0; 16]` permitted for `seqno == 1`).
- `meta: ArrayMetaWire`: `array_guid: bstr(16)`, `array_name: String`, `region_size: u64`, `io_align: u32`, `config_placement: "on_disk" | "host"`, `members: Vec<MemberWire>`.
- `MemberWire` (tagged by `role = "data" | "parity"`, `deny_unknown_fields`):
  - `Data`: `part_uuid: bstr(16)`, `slot: u8`, `state: "ok" | "failed" | "clearing"`, `usable_bytes: u64`, optional non-zero `meta_part_uuid`.
  - `Parity`: `part_uuid: bstr(16)`, `kind: "p" | "q" | "r"`, `state: "ok" | "failed" | "syncing"`, `usable_bytes: u64`, `parity_epoch: u64`, optional non-zero `meta_part_uuid`, optional non-zero `intent_part_uuid`.
- `canonical_meta_hash(meta)` computes `XXH3-128` over the canonical CBOR encoding of `ArrayMetaWire`, independent of per-replica `epoch`, `seqno`, and `parent_hash`.
- On-disk config-replica presence is encoded directly by non-zero `meta_part_uuid` (no separate `HAS_CONFIG` flag).
- **`ConfigDecodeError`:** `Cbor(CborError)`, `ZeroSeqno`, `ZeroEpoch`, `UnexpectedArrayGuid { expected, found }`, `InvalidMemberSlot(u8)`, `InvalidMeta(MetaError)`.

### `ArrayMeta` Schema & Typed Identity
- **Limits:** `ARRAY_META_FORMAT_VERSION = 2`, `MAX_MEMBERS = 258`, `MAX_ARRAY_NAME_LEN = 63`, `MIN_IO_ALIGN = 512`, `MAX_IO_ALIGN = 65536`, `DEFAULT_IO_ALIGN = 4096`.
- **`ConfigPlacement`:** `OnDisk` (default; GPT Partition 2 on freshly formatted disks + host `config.img`; adopted `--keep-existing-data` disks and kernel partition leaves remain zero-touch with `meta_part_uuid = None`), `Host` (host `config.img` only via `--host-only-config`).
- **Typed UUIDs (`define_nonzero_guid!`):** `Guid([u8; 16])` allows zero; `PoolGuid`, `PartUuid`, `PayloadPartUuid`, `MetaPartUuid`, and `IntentPartUuid` reject all-zero values on parse, construct, and deserialize. `Hash128` holds XXH3-128 digests. Zero-alloc display helpers: `ShortHex` (first 12 hex chars) and `ShortGuidEllipsis` (`xxxx...yyyy`).
- **`PoolName`:** Matches `^[A-Za-z0-9][A-Za-z0-9._-]{0,62}$` and rejects `".."`.
- **`MemberMeta`:** `part_uuid: PayloadPartUuid`, `role_spec: MemberRoleSpec::{Data { slot: DataSlot }, Parity { kind: ParityKind, parity_epoch: u64, intent_part_uuid: Option<IntentPartUuid> }}`, `state: MemberState::{Ok, Failed, Clearing, Syncing}` (`Clearing` data-only, `Syncing` parity-only; no retired/tombstone state), `usable_bytes` (non-zero; `MIN_IO_ALIGN` (512 B)-aligned for data members to support mixed 512e+4Kn pools, `ArrayMeta::io_align`-aligned for parity members), `meta_part_uuid: Option<MetaPartUuid>`. Deterministic label via `MemberMeta::label()`: `"data-{slot}"` or `"parity-{slot}"` (`0 = P`, `1 = Q`, `2 = R`).
- **`ArrayMeta::validate()`:** Enforces global UUID uniqueness across `array_guid`, `part_uuid`, `meta_part_uuid`, and `intent_part_uuid`, unique per-role `GF(2^8)` slots, `1..=3` parity (allowing 0 non-`Syncing` parities so a surviving `Syncing` parity can finish if `P0` is removed), `>= 1` non-`Clearing` data member, role-valid `Clearing`/`Syncing` states, and `io_align <= region_size`.
- **Offline inspector:** `inspect_config_device` (`crates/ferraid-core/src/format/config_page.rs`) returns `SlotInspectStatus::{OutOfRange, Blank, ChecksumMismatch, Invalid { reason }, Valid(DecodedConfigPage)}` and selects `active_slot` maximizing `(seqno, epoch)`.

---

## 3. `ConfigMirror` 1-Phase Uniform Commit Protocol

Defined in `crates/ferraid-core/src/config_store.rs`.

- **Replica identifiers:** `ReplicaId::Disk(MetaPartUuid)` (always `meta_part_uuid`, never payload `part_uuid`) or `ReplicaId::Host(usize)` (`Host(0)`).
- **Serialization & write order:** Single-writer enforced at compile time via `&mut self` (behind `AsyncMutex` in `coordinator/config.rs`). Canonical write order (`disk_then_host_indices`): all `Disk` replicas first, then `Host`.

### Update Flow (`try_update_reporting_failed`)
1. **Pre-flight (zero I/O):** Clones `current`, applies `edit`, sets `parent_hash = committed_hash`, validates and encodes `EncodedConfigMeta`, checks `next_epoch` / `next_seqno` overflow, and lazily probes any `ab == None` replica. Per-replica probe errors are recorded into `failed` (`target_slots[i] = None`) so surviving replicas still commit; returns `ConfigUpdateOutcome::Aborted` without advancing `next_seqno` only when zero replicas probe cleanly.
2. **1-Phase Monotonic Commit:** Advances `next_seqno` strictly before writing, then writes `(seqno, parent_hash)` with bumped `epoch` directly into `1 - live_slot` + `flush()` across all probed replicas (disks first, then host), continuing past individual peer errors. Advances `rep.ab` strictly after `flush()` succeeds; if `write_at` succeeded but `flush()` failed, leaves `rep.ab` unchanged at the last confirmed-durable slot so subsequent writes/retries target `1 - live_slot` and never overwrite the durable copy.
3. **Outcomes (`ConfigUpdateOutcome<R>`):**
   - `Committed { seqno, value, durable_replicas, failed }` when `durable_replicas >= 1` (advances in-RAM `current`/`seqno`).
   - `InDoubt { seqno, failed }` when `durable_replicas == 0 && any_written` (in-RAM `current`/`seqno` unchanged; `next_seqno` stays past `seqno`).
   - `Aborted { failed }` when zero probes or zero `write_at`s succeeded.

### Assembly Consensus & Crash/Fork Recovery
1. **`read_agree_tagged` (strictly read-only, uniform replicas):** Reads both slots `[0, 1]` on every replica uniformly (no disk-vs-host precedence or silent host overwrite). A read `EIO` on `ReplicaId::Host` is tolerated (marked for roll-forward) only when at least one disk replica (or another host replica) exists; it is fatal on a sole host replica (`Host`-only placement).
2. **Retired disk exclusion:** Picks the highest readable `seqno` (`best`). Any disk replica whose `meta_part_uuid` is not in `best.meta`'s active `MemberState::Ok` config-bearing members (failed, removed, or stale spare disks) is warned and **excluded** from `ConfigMirror::replicas` so `total_replicas()`, `disk_count()`, `roll_forward()`, and subsequent `update()` only touch active replicas.
3. **Conflict & single `parent_hash` rule:**
   - Equal `best.seqno` with differing content on any two replicas → `ConfigStoreError::Diverged { seqno, replicas }`.
   - Active replica (disk OR host) at `older.seqno < best.seqno`: auto roll-forward **only** when `older.seqno + 1 == best.seqno && older.payload_hash == best.parent_hash`. Any `parent_hash` mismatch or active lag `>= 2` seqnos → `ConfigStoreError::LineageDiverged { older_seq, newer_seq, replicas }`.
   - Both variants carry structured `Vec<ReplicaSummary>` (`conflict_replicas()`) so operators can resolve conflicts via `ferraid pool recover --accept-replica <target>`.
4. **`roll_forward_reporting_failed` (`ReplicaRepair`):**
   - `Clean`: issues `dev.flush()` (flushing any volatile page left by a prior flush EIO).
   - `Commit`: writes the agreed `best` page to `1 - live_slot` (or both slots when `ab.is_none()`).
5. **Operator conflict recovery (`read_best` & `ConfigMirror::force_adopt`):** `read_best` / `read_best_with_slot` read a single replica without running `read_agree`. `force_adopt` commits the operator-selected replica document across all active replicas at `seqno = max_observed_seqno + 1` with `parent_hash = accepted.payload_hash`.

---

## 4. `IntentLog` (Per-Parity Write-Intent Bitmap)

Defined in `crates/ferraid-core/src/intent.rs`, `crates/ferraid-core/src/bitset.rs`, and `crates/ferraid-core/src/disk/parity.rs`. Never shared across parity disks.

- **Layout:**
  - Pages `0, 1`: `IntentHeader` 4 KiB `AbSlot` pair (`PageRole::IntentHeader = 2`, strict CBOR `IntentHeaderWire`: `array_guid: bstr(16)`, `parity_part_uuid: bstr(16)`, `epoch: u64`, `region_count: u64`, `region_size: u64`, `parity_epoch: u64`, `clean_shutdown: bool`).
  - Pages `2 + 2k, 3 + 2k`: `IntentBitmap` 4 KiB `AbSlot` pairs (`PageRole::IntentBitmap = 3`, raw `zerocopy` `IntentBitmapBody` bypassing CBOR: `4064 B = PAGE_SIZE - SEALED_HEADER_LEN`, layout `array_guid[16]`, `epoch: U64`, `bits[4040]`).
  - Constants: `PAIR_BYTES = 4040`, `INTENT_BITMAP_BODY_LEN = 4064`, `REGIONS_PER_PAGE = 32_320`, `device_len_required(rc) = (2 + 2 * ceil(rc / 32_320)) * 4096`.
  - Bits (`bitset.rs`): LSB-first (`byte = r / 8`, `mask = 1 << (r % 8)`); tail bits `>= len` masked to `0`; O(1) running popcount.
- **Mark/clear durability state machine:** `Clean` → `MarkingInFlight` (holds `persist_lock: AsyncMutex`, RAM bit remains `0`) → `DirtyDurable` (RAM bit set strictly after `dev.flush()` succeeds). Already-dirty RAM bits elide outside `persist_lock` with zero I/O. The first mark after a clean period updates `clean_shutdown = false` in the same flush. `set_clean_shutdown()` fails with `IntentError::DirtyRegionsPresent` if any bit is set.
- **All-dirty representation:** There is no on-disk "all-dirty" header bit. Initial creation, parity replacement, and double-corrupt bitmap pairs (`invalid_page_pairs_seen += 1`, `AbSlot` reset to `live = 1, epoch = 0`) represent all-dirty by setting all bitmap bits (`0xFF`). Missing/unreadable header pairs return `IntentError::NoValidHeader`, prompting callers to recreate all-dirty.
- **Failure policy:** `IntentLocation::OnDisk` (dedicated GPT `FERRAID_INTENT_TYPE_GUID` partition) fails the parity disk on fatal intent I/O error; `IntentLocation::External` (`intent_*.img`) latches RAM-only `intent_degraded = true` and honors `ExternalIntentErrorPolicy::{DegradeIntent, FailClosed}`. Transient errors propagate for retry without degrading or failing.

---

## 5. `TaskCheckpoints` (`checkpoints.state` — Unified Off-Array Task Checkpoints)

Defined in `crates/ferraid-core/src/checkpoints.rs` and persisted by `crates/ferraid-datapath/src/disk/checkpoints.rs`.

- **Layout:** Unpadded variable-length v2 `SealedFrame` (`32 + cbor_len` bytes, `PageRole::TaskCheckpoints = 4`, max `TASK_CHECKPOINTS_MAX_BYTES = 64 KiB`, no A/B pair — atomically replaced on host via `atomic_write_with_group`, unlinked when empty), encoded/decoded via `TaskCheckpoints::{encode_bytes, decode_bytes}`:
  - Frozen private `#[serde(deny_unknown_fields)]` CBOR DTO (`TaskCheckpointsWire`): `array_guid: bstr(16)`, `entries: Vec<TaskCheckpointWire>`.
  - `MAX_CHECKPOINT_SLOTS = 258` (matches `MAX_MEMBERS`).
  - `TaskCheckpointWire` (tagged by `kind = "rebuild_data" | "rebuild_parity" | "sync_parity" | "clear_data"`, `deny_unknown_fields`; `5 = Scrub`, `6 = Verify` reserved):
    - `RebuildData`: `clean_pause`, `old_part_uuid`, `new_part_uuid`, optional `new_meta_part_uuid`, `cursor_bytes`.
    - `RebuildParity`: `clean_pause`, `old_part_uuid`, `new_part_uuid`, optional `new_meta_part_uuid`, optional `new_intent_part_uuid`, `cursor_bytes`, `parity_epoch`.
    - `SyncParity`: `clean_pause`, `part_uuid`, optional `meta_part_uuid`, optional `intent_part_uuid`, `cursor_bytes`, `parity_epoch`.
    - `ClearData`: `clean_pause`, `phase = "payload" | "parity_tail"`, `part_uuid`, optional `meta_part_uuid`, `cursor_bytes`.
  - **Strict decode invariants (`CheckpointDecodeError`):** non-empty `entries` (`<= 258`), non-zero `array_guid` and member/optional UUIDs, no duplicate `old_part_uuid`, `Rebuild*` mutually exclusive with `ClearData`/`SyncParity`, and single-entry structural checks (`TaskCheckpoint::is_valid`). Missing or corrupt files load as `Ok(None)` (fail-safe because `DecodedConfigPage` persists `MemberState::{Clearing, Syncing}` on disk).

| `TaskKind` | Condition | `compute_resume_plan` (`ResumeDecision`) |
|---|---|---|
| Any | Invalid entry, role mismatch, or unexpected `member_state` (`Rebuild*` requires `Failed`, `SyncParity` requires `Syncing`, `ClearData` requires `Clearing`) | `Invalid` |
| `ClearData` | `member_state == MemberState::Clearing` (zeroing is idempotent; no guest/degraded writes touch clearing disks or unpromoted tails) | `ResumeAt(cursor_bytes)` |
| `RebuildParity` / `SyncParity` | `entry.parity_epoch != current_parity_epoch` | `RestartFromZero` |
| `Rebuild*` / `SyncParity` | `clean_pause == true` | `ResumeAt(cursor_bytes)` |
| `Rebuild*` / `SyncParity` | Crashed (`!clean_pause`), missing `boot_dirty_regions` or `region_size == 0` | `RestartFromZero` |
| `Rebuild*` / `SyncParity` | Crashed, dirty regions with `r * region_size < cursor_bytes` empty | `ResumeAt(cursor_bytes)` |
| `Rebuild*` / `SyncParity` | Crashed, sorted/deduped dirty regions with `r * region_size < cursor_bytes` non-empty | `RecomputeRegionsThenResume { regions, cursor_bytes }` |

---

## 6. UEFI GPT Layout & Member Partition Conventions

Defined in `crates/ferraid-datapath/src/disk/gpt/` (`mod.rs`, `codec.rs`, `plan.rs`) and `crates/ferraid-datapath/src/disk/member_format/`.

- **Codec (`gpt/codec.rs`):** Pure-Rust IEEE 802.3 CRC32 (`0xEDB8_8320`), Protective MBR (LBA 0, type `0xEE`), Primary GPT (LBA 1 + 128 × 128 B entries), Backup GPT (last LBAs). Validates `"EFI PART"`, revision `0x0001_0000`, CRCs, non-zero unique `part_uuid`s, non-overlapping bounds, and `MAX_ENTRY_ARRAY_BYTES = 4 MiB`. Falls back to Backup GPT when Primary is corrupt. Writes Backup → Primary → PMBR → `sync_data()`.
- **GPT Type GUIDs (`gpt/mod.rs`):**

| Constant | GUID | Purpose |
|---|---|---|
| `LINUX_FILESYSTEM_TYPE_GUID` | `0FC63DAF-8483-4772-8E79-3D69D8477DE4` | Fresh Data payload (Partition 1) |
| `FERRAID_PARITY_TYPE_GUID` | `66657272-6169-4470-8000-706172697479` | Parity payload (Partition 1) |
| `FERRAID_META_TYPE_GUID` | `66657272-6169-446D-8000-6D6574610001` | Replicated v2 `Config` 64 KiB A/B slots (Partition 2) |
| `FERRAID_INTENT_TYPE_GUID` | `66657272-6169-4469-8000-696e74656e74` | Dedicated parity write-intent partition (operator-provisioned) |

Non-adoptable types (`is_non_adoptable_gpt_type`): `FERRAID_PARITY`, `FERRAID_META`, `FERRAID_INTENT`, EFI System (`C12A7328-...`), BIOS Boot (`21686148-...`), Microsoft Reserved (`E3C9E316-...`), and Linux Swap (`0657FD6D-...`).

- **Fresh layout (`gpt/plan.rs::plan_member_gpt`, `GPT_ALIGN_1MIB = 1 MiB`, `DEFAULT_META_PARTITION_BYTES = 1 MiB`):**
  - Partition 1 (Payload): `[1 MiB .. payload_end)`, label `"ferraid-data-{pool}"` or `"ferraid-parity-{pool}"`.
  - Partition 2 (Config Meta, when `has_config`): `[payload_end .. tail_end)` (1 MiB), label `"ferraid-meta-{pool}"`.
  - When `config_placement == ConfigPlacement::OnDisk`, freshly formatted member disks set `has_config = true` (creating Partition 2 and reserving 1 MiB); `ConfigPlacement::Host` sets `has_config = false` (no tail reserved).
- **Adoption (`--keep-existing-data`):** Strictly **zero-touch** on adopted data disks (Option 3B): rejects raw/MBR disks, preserves the unique non-system, non-Ferraid GPT partition and `DiskGUID` verbatim with zero writes and `meta_part_uuid = None` (config replicas live on parity Partition 2 + host `config.img` under `OnDisk`, or host `config.img` only under `Host`). `zero_touch_usable_bytes` aligns `ZeroTouch` usable capacity down to `io_align` for `MemberRole::Parity` only, keeping exact partition length for adopted `MemberRole::Data` (`parity_cover` zero-extends the tail; boot-time ublk attachment exposes `align_down(usable_bytes, meta.io_align)` and logs a warning via `aligned_vdev_size_or_warn` if unaligned tail bytes are hidden).
- **Whole-disk slicing vs kernel partition leaves:** Whole disks use `SliceOrigin::GptVirtual` (`UringDev::slice` / `FileDev::slice`). Kernel partition leaves (`SliceOrigin::KernelPartitionLeaf`) are payload-only (`!has_config && intent_part_uuid.is_none()`) and verified against the parent disk's GPT using `SYSFS_SECTOR_BYTES = 512` (even on 4Kn disks).
- **Dedicated intent partitions (`disk/intent_resolve.rs`):** Resolved via `FERRAID_INTENT_TYPE_GUID` or `/dev/disk/by-partuuid/`, classified `OnDisk` vs `External` by `ParityDiskAnchor`, and verified by `verify_intent_header_owner` (accepts all-zero blank or matching v2 `IntentHeader`; fails closed otherwise).
- **Scoped wipe (`member_format/wipe.rs`):** `wipe_member_slices_locked` zeroes A/B header pages (`0` and `64 KiB` for `FERRAID_META`; `0` and `4 KiB` for `FERRAID_INTENT`; all three `[0, 4 KiB, 64 KiB]` on authorized raw containers) strictly inside `WipeScope::target_part_uuids` so sibling pools/members on shared disks are never clobbered.

---

## 7. Host Directories & Runtime Files

### Host Metadata (`crates/ferraid-datapath/src/disk/host_config.rs`, `checkpoints.rs`)
Single host config directory (`--host-config-dir`; default `$FERRAID_VAR_DIR/pools` or `/var/lib/ferraid/pools`). `effective_intent_dir` picks `--intent-log-dir` if set, else the resolved host config directory.

| Path | Size / Mode | Purpose |
|---|---|---|
| `<host_dir>/<pool_guid_hex>/config.img` | 128 KiB, `0640 root:ferraid-mon` (dir `0750`) | Host `Config` 64 KiB A/B replica (`O_NOFOLLOW`, `CONFIG_IMG_FILENAME`) |
| `<intent_dir>/<pool_guid_hex>/intent_<member_uuid_hex>.img` | `>= device_len_required`, `0600` (dir `0750`) | External per-parity `IntentLog` (never truncated on reopen) |
| `<intent_dir>/<pool_guid_hex>/checkpoints.state` | `32 + cbor_len` (<= 64 KiB), `0640` (dir `0750`) | Unpadded sealed `TaskCheckpoints` (`MAX_CHECKPOINT_SLOTS = 258`, atomic replace, unlinked when empty) |
| `<intent_dir>/<pool_guid_hex>/last_sweep.json` | JSON, `0640 root:ferraid-mon` (dir `0750`) | Last completed `scrub`/`verify` summary (`LastSweepSummary`, atomic replace outside `DecodedConfigPage`; corrupt JSON loads as `Ok(None)`) |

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

- **Strict zero-padding & unknown-field rejection:** Every `SealedHeader` zeroes `pad` on encode and rejects non-zero `pad` on decode. Aligned `SealedFrame` records zero-fill trailing page bytes and reject non-zero tails. All CBOR DTOs derive `#[serde(deny_unknown_fields)]` and reject trailing bytes via `decode_exact`.
- **On-disk version bumps:** `FORMAT_MAGIC = *b"FERRAID\0"` / `FORMAT_VERSION = 2` covers all v2 `SealedFrame` records (`Config`, `IntentHeader`, `IntentBitmap`, `TaskCheckpoints`). Breaking schema changes bump `FORMAT_VERSION` (and/or `ARRAY_META_FORMAT_VERSION`) and add decoder tests in `crates/ferraid-sim/tests/sim/parser_contracts.rs` and `crates/ferraid-fuzz`.
- **Runtime & wire schema versions:** `ublk.json` is versioned independently by `UBLK_TABLE_SCHEMA_VERSION = 3` (mismatched tables trigger clean teardown and fresh vdev attach); IPC framing is versioned by `PROTOCOL_VERSION = 1` (checked pre-decode via `WireHeader`).
- **Offline inspection:** `ferraid inspect-config <target>` (`crates/ferraid-datapath/src/disk/config_inspect.rs`, `crates/ferraid-cli/src/inspect_config.rs`) scans `/sys/block` UNION `scan.extra_dirs` by default for pool targets (`resolve_config_replica_locations` → `ResolvedConfigReplicas`), opens targets strictly locklessly via `open_inspect_backing`, deduplicates replicas by payload, filters `MemberState::is_active()` (`Ok | Clearing | Syncing`) in `annotate_retired_replicas` to tag retired/failed/corrupt slots, and warns non-fatally with the standardized missing-member lines / JSON `missing_members` when `Ok` members are absent.
