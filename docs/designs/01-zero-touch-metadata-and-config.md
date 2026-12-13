# Design 01 — Zero-Touch Metadata, GPT Partitioning, and Hybrid Config Store

**Status:** Approved design specification (baseline: `master` @ `a3ddeca`)  
**Scope:** On-disk metadata layout, GPT-aware partitioning, `MetadataMode::{ParityMeta, OffArray}`, 2PC `ConfigMirror<D, H>`, stale-parity epoch fencing, `DataDiskIdentity` binding, pre-flight guards, and partial-final-granule lifting.  
**Sibling specs:**
- [02-control-plane-telemetry-and-cli.md](02-control-plane-telemetry-and-cli.md) — per-pool `systemd` workers, `pool.sock` privilege rings, `ArrayStatus` telemetry, ZFS-style `ferraid` CLI, and `ferraid-web`.
- [03-nonraid-compat-mode.md](03-nonraid-compat-mode.md) — `ParityScheme::NonraidPq`, `super.dat`/`nmdctl` import, read-only parity verification, and lossless rollback over `MetadataMode::OffArray`.

---

## 1. Problem Statement, Baseline, and Core Invariants

### Why the v1 tail reserve cannot ship for real data disks

As built on `master` (`a3ddeca`), every member disk — data and parity alike — reserves a raw unmarked `META_RESERVE_BYTES = 512 MiB` region at its tail (`crates/ferraid-common/src/meta_region.rs`), writing a write-once `MetaAnchor` SVP page and A/B `ConfigHeader` slots into the last `516 KiB` and exposing `dev_len - 512 MiB` through `/dev/ublkbN`.

This breaks three foundational requirements:
1. **Zero-copy adoption is impossible:** Writing `516 KiB` to a pre-populated data disk's tail clobbers its Backup GPT header and trailing filesystem extents, failing XFS/ext4/btrfs mount-time size validation. XFS cannot shrink, so there is no in-place workaround.
2. **Unmarked disk space is hazardous:** Raw tail metadata outside any partition table looks like free space to `fdisk`/`parted`/OS installers and breaks GPT Backup Header compliance on whole disks.
3. **Lossless `nonraid-compat` is blocked:** Moving an existing `qvr/nonraid` / Unraid array onto ferraid with guaranteed rollback requires writing **0 bytes** outside Partition 1's payload on **both** data and parity disks (see [03-nonraid-compat-mode.md](03-nonraid-compat-mode.md)).

### What already landed on `master` (`a3ddeca`)

The hardening pass on `master` already fixed several config-store foundations that this spec builds directly upon:
- `ConfigMirror` already tracks per-disk `live_slot` (`1 - live_slot` alternation rather than `seqno % 2`), allocates `next_seqno` monotonically before IO (guarded by `canary-config-reuse-seqno`), checks `CounterOverflow` on `seqno`/`epoch`, and splits assembly into read-only `read_agree()` -> `retain_disks()` -> `roll_forward()`.
- `ArrayCore::new_with_optional_intents` already accepts `None` intent logs for parity slots booted `Failed`.

What remains to build (this spec):
- Zero-touch data disks + explicit GPT-aware metadata partitions (`ParityMeta`) and off-array metadata (`OffArray`).
- Human-readable, pure-core `HostConfigStore` + 2-phase `Tentative -> Committed` `ConfigMirror<D, H = NoHostStore>` with `parent_hash` lineage.
- Stale-parity `parity_epoch` fencing on degraded R/W boot + ZFS-style explicit `ferraid pool import`.
- Layered `DataDiskIdentity` matching, partition-aware discovery, and destructive-op pre-flight guards.
- Lifting `layout.rs`'s `64 KiB` `required_parity_len` rounding to `io_align`.

### Non-negotiable invariants

1. **Zero unmarked disk space anywhere.** Every byte ferraid claims on a partitioned disk belongs to an explicit GPT partition entry with intact Primary and Backup GPT headers.
2. **Zero ferraid bytes on data disks.** Neither `ParityMeta` nor `OffArray` ever writes ferraid anchors, config slots, or intent logs to any data disk. Every data disk remains a plain, directly mountable Linux disk/partition if removed from the array.
3. **Host portability without `P=1` fragility.** Pools in `ParityMeta` remain self-describing across OS reinstalls and host moves whenever >= 1 parity disk survives, while a local `HostConfigStore` survives sole-parity loss (`P=1`) and enables `OffArray`.
4. **`ferraid-common` purity.** Zero `std::fs`, zero `dyn Trait`, zero wall clock, zero `HashMap` iteration dependence. All new config/identity/epoch logic stays monomorphized over `BlockDev` and `HostConfigStore` so `ferraid-sim` exercises it deterministically.

---

## 2. GPT-Aware Disk Layouts and Metadata Modes

Ferraid replaces v1's implicit whole-disk `512 MiB` tail reserve (`MetadataMode::TailAll`, retained read/open-only for backward compatibility) with **two first-class metadata modes**:

| Mode | Data disk metadata | Parity disk metadata | Host `/var/lib/ferraid/pools/<guid>/` | Self-describing on new host? | Primary use case |
|---|---|---|---|---|---|
| `ParityMeta` | **0 bytes** | Explicit GPT Partition 2 (`Anchor` + Config A/B + `IntentLog`) | `config.json` (2PC replica) | **Yes** (via `ferraid pool import`) | Default native pools; adopted Linux disks with 1 MiB head gap |
| `OffArray` | **0 bytes** | **0 bytes** | `config.json` + `intent_p{j}.img` (optional multi-path config mirror) | Requires `config.json` (or mirror backup) | `nonraid-compat` (Doc 3); equal-sized full disks without head gap (e.g. sector-64 GPT) |
| `TailAll` *(legacy v1)* | `512 MiB` raw tail | `512 MiB` raw tail | Optional cache only | Yes | Existing v1 arrays (`format_version == 1`); never created by new `pool create` |

### 2.1 Data disk layout (0 bytes of ferraid metadata)

- **Fresh blank data disks (default `--partition=gpt`):** `ferraid pool create` writes a standard UEFI-compliant GPT with a single 1 MiB-aligned `Linux filesystem` partition (`0FC63DAF-8483-4772-8E79-3D69D8477DE4`, optional GPT label `ferraid-data-<pool>` or user-supplied label).
  - Creating a standard GPT takes < 1 ms, keeps the disk 100% plain-mountable on any Linux kernel, and immediately assigns an immutable, HBA-independent, `mkfs`-independent `PARTUUID` + `gpt_disk_guid` before any filesystem exists.
  - When creating a fresh `ParityMeta` pool using the default `16 MiB` tail metadata partition on parity disks, fresh data Partition 1 stops **`16 MiB` shy of the 1 MiB-aligned ceiling below Backup GPT** so identical-size drives have bit-for-bit identical `data_part1_len == parity_part1_len`. **Zero ferraid bytes are written into that trailing 16 MiB unallocated GPT slack.**
- **Pre-populated data disks (`--adopt`):** **Never repartitioned, never modified.** The operator passes either a partition (`/dev/disk/by-partuuid/...` or `/dev/sdX1`) or a whole disk; ferraid records its existing `DataDiskIdentity` (`PARTUUID`, `gpt_disk_guid`, `fs_sig`, `hw_ids`, `dev_len_bytes`) and exposes `[io_offset, io_offset + usable_bytes)` read/write through ublk untouched.
- **Unpartitioned escape hatch (`--raw`):** Permitted only with explicit `--raw`. No GPT is written; identity initially relies on `hw_ids + dev_len_bytes` until a filesystem is created (§5.2).

### 2.2 `MetadataMode::ParityMeta` — Dual-Partition GPT Parity Disks

Every `ParityMeta` parity disk carries a **100% valid GPT** (intact Primary GPT at `LBA 0..33` on 512 B or `LBA 0..5` on 4Kn, AND intact Backup GPT at the last 33 or 5 logical sectors) containing two explicit partitions with newly assigned Ferraid Partition Type GUIDs:

| Constant | Partition Type GUID (RFC 4122 v4 / variant 1) | Default GPT Name | Purpose |
|---|---|---|---|
| `FERRAID_PARITY_TYPE_GUID` | `66657272-6169-4470-8000-706172697479` | `ferraid-parity-<pool>` | Positional parity payload `[0..parity_len)` (Partition 1) |
| `FERRAID_META_TYPE_GUID` | `66657272-6169-446D-8000-6D6574610001` | `ferraid-meta-<pool>` | Dedicated metadata container: IntentLog + Config A/B + Anchor (Partition 2) |

*(Both GUIDs satisfy RFC 4122 version 4 / variant 1 bit constraints in GPT mixed-endian encoding, enabling instant udev discovery via `/dev/disk/by-parttypeuuid/` without scanning data disks.)*

#### Variant A: Default Tail Partition 2 (`16 MiB`, fresh pools)

```text
512 B / 4Kn Parity Disk (total size D)
┌──────────────┬──────────────────────────────────────────┬──────────────────────┬─────────────┐
│ Primary GPT  │ Partition 1: FERRAID_PARITY_TYPE_GUID    │ Partition 2:         │ Backup GPT  │
│ LBA 0..33    │ [1 MiB .. P2_start)                      │ FERRAID_META_TYPE    │ last 33/5   │
│ (+ align pad)│ label: ferraid-parity-<pool>             │ [P2_start .. P2_end) │ sectors     │
│              │                                          │ exact size: 16 MiB   │ (INTACT)    │
└──────────────┴──────────────────────────────────────────┴──────────────────────┴─────────────┘
where:
  P2_end   = align_down((last_usable_lba + 1) * lbs, 1 MiB)
  P2_start = P2_end - 16 MiB
  P1_start = 1 MiB   (LBA 2048 @ 512 B; LBA 256 @ 4Kn)
  P1_len   = P2_start - 1 MiB   (exact 1 MiB multiple)

Matching Fresh Blank Data Disk (same size D):
┌──────────────┬──────────────────────────────────────────┬──────────────────────┬─────────────┐
│ Primary GPT  │ Partition 1: Linux filesystem            │ (16 MiB unallocated  │ Backup GPT  │
│ LBA 0..33    │ [1 MiB .. P2_start)                      │  GPT slack — 0 bytes │ (INTACT)    │
│ (+ align pad)│ P1_len == parity P1_len to the exact byte│  written by ferraid) │             │
└──────────────┴──────────────────────────────────────────┴──────────────────────┴─────────────┘
```

**Why `16 MiB` replaces `512 MiB`:** Inside Partition 2 (`4096` × 4 KiB pages):
- Anchor: `1` page (`4 KiB`)
- Config slots A + B (`2 × 256 KiB`): `128` pages (`512 KiB`)
- IntentLog window: `3,967` pages (`15.496 MiB`) -> `2` header pages + `1,982` bitmap pairs = `63,677,696` regions = **`60.73 PiB`** at `1 GiB` regions (or **`60.73 TiB`** even at `1 MiB` regions), while reclaiming `496 MiB` per disk over v1.

#### Variant B: Opportunistic Head Partition 2 (`LBA 40..=2047`, ~960–1004 KiB, equal-sized adoption)

When adopting pre-existing full-capacity Linux data disks that already use standard 1 MiB-aligned GPT (`Partition 1` spanning `[1 MiB .. end_of_usable_gpt)`), a parity disk of identical physical capacity cannot sacrifice `16 MiB` at the tail without shrinking Partition 1 below the adopted data disks. Instead, `pool create --adopt` (when the parity disk is blank or `--force`) can place **explicit Partition 2 inside the standard 1 MiB GPT head alignment gap**:

```text
512 B Parity Disk (equal size D to adopted 1 MiB-aligned full-capacity data disk)
┌─────────────┬──────────────────────────────┬───────────────────────────────────┬─────────────┐
│ Primary GPT │ Partition 2: FERRAID_META    │ Partition 1: FERRAID_PARITY       │ Backup GPT  │
│ LBA 0..33   │ LBA 40..=2047 (512 B)        │ [1 MiB .. align_down(usable,4K))  │ last 33/5   │
│ (LBA 0..5   │ or LBA 6..=255 (4Kn)         │ P1_len == adopted full data P1    │ sectors     │
│  on 4Kn)    │ label: ferraid-meta-<pool>   │                                   │ (INTACT)    │
└─────────────┴──────────────────────────────┴───────────────────────────────────┴─────────────┘
```

Exact sector & capacity verification (zero unmarked space — Partition 2 is a normal GPT partition entry):

| Logical sector size | Primary GPT ends | Partition 2 LBA range (inclusive) | Byte offset range | Exact size | 4 KiB pages | IntentLog window (`2×256 KiB` config) | Max regions covered | Max disk at `1 GiB` / `64 MiB` regions |
|---|---|---|---|---|---|---|---|---|
| `512 B` (512n/512e) | `LBA 33` (`17 KiB`) | `LBA 40..=2047` | `[20 KiB, 1024 KiB)` | `1,004 KiB` (`1,028,096 B`) | `251` | `122` pages (`60` pairs) | `1,927,680` | `1.84 PiB` / `117.7 TiB` |
| `4096 B` (4Kn) | `LBA 5` (`24 KiB`) | `LBA 6..=255` | `[24 KiB, 1024 KiB)` | `1,000 KiB` (`1,024,000 B`) | `250` | `121` pages (`59` pairs) | `1,895,552` | `1.81 PiB` / `115.7 TiB` |
| `512 B` (64 KiB-aligned alt.) | `LBA 33` | `LBA 128..=2047` | `[64 KiB, 1024 KiB)` | `960 KiB` (`983,040 B`) | `240` | `111` pages (`54` pairs) | `1,734,912` | `1.65 PiB` / `105.9 TiB` |

- `LBA 40` (`20 KiB`) and `LBA 6` (`24 KiB`) are exact 4 KiB (`PAGE_SIZE`) boundaries, matching SVP and `O_DIRECT` alignment without wasting the 44 KiB gap to 64 KiB.
- **When head Partition 2 cannot be used:** If the adopted data disks start at sector 64 (`32 KiB`, e.g., `qvr/nonraid` / Unraid), only `12 KiB` sits between `LBA 40` and `LBA 64`, which cannot hold `Anchor + Config + IntentLog`. `pool create --adopt` detects this automatically and requires either a slightly larger parity disk (using Tail Partition 2) or `MetadataMode::OffArray`.

#### Partition 2 internal layout and `Anchor` v2 (`meta_region.rs`)

Because Partition 2 is opened as its own `BlockDev` (`/dev/disk/by-partuuid/<meta_part_uuid>`), its **entire** aligned span `[0, aligned_end)` IS the metadata region (`meta_len == aligned_end`, zero payload prefix inside Partition 2):

```text
Partition 2 (BlockDev of length P2_len, aligned_end = align_down(P2_len, 4096))
  aligned_end - 4 KiB                      ANCHOR page  (SVP PageRole::MetaAnchor, write-once)
  ... - 4 KiB - 1 * config_slot_bytes      CONFIG slot B
  ... - 4 KiB - 2 * config_slot_bytes      CONFIG slot A
  0 .. config_a.off                        INTENT WINDOW (SVP IntentLog + IntentBitmap pairs)
```

This preserves `probe_anchor(&dev)` verbatim: reading the last 4 KiB page of Partition 2 locates `Anchor` regardless of whether Partition 2 is `16 MiB` at the tail or `1,004 KiB` at the head.

`Anchor` payload evolution (`META_FORMAT_VERSION = 2`, `ANCHOR_LEN = 96`, backward-compatible with v1):

| Offset | Size | Type | Field | v1 (`version == 1`) | v2 (`version == 2`) |
|---|---|---|---|---|---|
| `0..32` | 32 | `[u8; 32]` | `array_guid` | full 256-bit GUID | unchanged |
| `32..64` | 32 | `[u8; 32]` | `disk_guid` | member GUID | unchanged |
| `64..72` | 8 | `u64 LE` | `meta_len` | tail reserve bytes (`< aligned_end`) | total meta partition bytes (`== aligned_end`) |
| `72` | 1 | `u8` | `role` | `0` data / `1` parity | `1` parity (`0` unused in v2) |
| `73` | 1 | `u8` | `layout_flags` | `0` (legacy whole-disk tail) | bit `0` (`0x01`): `DEDICATED_PARTITION` (`usable == 0` in meta dev) |
| `74..76` | 2 | — | reserved | zero | zero |
| `76..80` | 4 | `u32 LE` | `format_version` | `1` | `2` |
| `80..88` | 8 | `u64 LE` | `config_slot_bytes` | `0` (implies frozen `256 KiB` default) | explicit slot size (default `256 KiB`; fixes v1's frozen-default footgun) |
| `88..96` | 8 | — | reserved | zero | zero |

`MetaGeometry` adds constructor `MetaGeometry::dedicated_partition(part_len, parity_usable_len, region_size, params)` which validates `aligned_end == meta_len` (setting `min_usable = 0` inside the meta container) and checks `intent_window_len() >= intent::device_len_required(ceil(parity_usable_len / region_size))`. `MetaGeometry::check_for_mode(mode)` enforces `aligned_end >= meta_len + PAGE_SIZE` for legacy `TailAll` and `aligned_end == meta_len` for `ParityMeta`.

---

### 2.3 `MetadataMode::OffArray` and Single Non-Redundant OS Disk Resilience

`MetadataMode::OffArray` writes **0 bytes of ferraid metadata to data disks AND 0 bytes to parity disks**. It is mandatory for `nonraid-compat` (Doc 3) and available for adopting equal-sized full disks whose parity disk has no room for a metadata partition.

All persistent metadata lives as ordinary POSIX files under `/var/lib/ferraid/pools/<pool_guid>/` (or an operator-specified `--meta-dir <path>` recorded in `/var/lib/ferraid/pools/<pool_guid>/meta_dir.link` or pool registry):

```text
/var/lib/ferraid/pools/<pool_guid>/    (0750 root:ferraid-mon)
├── config.json                        (0640 root:ferraid-mon — ConfigEnvelope JSON, Committed)
├── config.tentative.json              (0640 root:ferraid-mon — present only during 2PC Phase 1)
├── intent_p0.img                      (0600 root:root — binary SVP IntentLog for Parity(0))
└── intent_p1.img                      (0600 root:root — binary SVP IntentLog for Parity(1), if P>=2)
```

`intent_p{j}.img` uses the **exact same binary SVP `IntentLog` format** (`crates/ferraid-common/src/intent.rs`) opened via `FileDev` (offline) / `UringDev` (online) and preallocated (`fallocate`) to `intent::device_len_required(rc_cap)` — typically only `16–32 KiB` for a 20 TB drive at `1 GiB` regions.

#### Failure analysis: single non-redundant OS disk

Because `OffArray` puts `config.json` and `intent_p*.img` on the host OS disk (often a single non-redundant SSD or USB boot drive), ferraid explicitly separates the failure semantics of **intent logs** vs **configuration**:

1. **Loss or corruption of `intent_p*.img` (boot time):**
   - **Data loss: 0 bytes.** Data disks are always ground truth.
   - If `intent_p*.img` is missing, truncated, or fails SVP header verification on `ferraid up`, `open_or_recreate_parity_intent` recreates it **ALL-DIRTY** at the member's `parity_epoch`, triggering a standard full parity resync from data disks before serving IO.
2. **Live `EIO` / `ENOSPC` on off-array `intent_p*.img` (runtime):**
   - **Bug to prevent:** On `master` (`a3ddeca`), `ParityDiskManager::classify_intent_result` unconditionally calls `self.disk.record_io_error(e, true)` on any `IntentError::Dev(e)`. In `ParityMeta` / `TailAll`, the intent window IS on the parity HDD, so failing the parity disk is correct. In `OffArray`, `intent_p*.img` lives on the **OS disk** — propagating its `EIO`/`ENOSPC` to `self.disk` would **falsely fail a healthy 20 TB parity HDD** and trigger an unnecessary rebuild!
   - **Fix (`IntentLocation` policy in `ParityDiskManager`):**
     ```rust
     #[derive(Debug, Clone, Copy, PartialEq, Eq)]
     pub enum IntentLocation {
         /// Intent log lives on the parity disk itself (TailAll / ParityMeta).
         /// Fatal intent IO errors fail the parity disk.
         OnParityDisk,
         /// Intent log lives off-array on host storage (OffArray).
         /// Fatal intent IO errors NEVER fail the parity HDD; they latch
         /// `intent_degraded` instead.
         OffArray,
     }
     ```
     When `IntentLocation::OffArray` encounters an `IntentError::Dev(e)`:
     - Do **not** call `self.disk.record_io_error`.
     - Latch `intent_degraded = true` on the `ParityDiskManager` (surfaced in `ArrayStatus` / `ferraid status` and an `ArrayEvent::IntentDegraded` event; see [02-control-plane-telemetry-and-cli.md](02-control-plane-telemetry-and-cli.md)).
     - Treat all regions of that parity disk as conservatively dirty in RAM (suppress `clear_dirty` and `set_clean_shutdown`), and **refuse to mark `clean_shutdown = true`** on shutdown.
     - Configurable write policy (`OffArrayIntentErrorPolicy`, default `DegradeIntent`):
       - `DegradeIntent` (default): guest writes continue updating both data and parity disks normally, accepting that an unclean crash while `intent_degraded == true` will require a full parity resync on next boot (identical to `qvr/nonraid` without a bitmap).
       - `FailClosed` (strict opt-in): return `EIO` to guest writes whose region is not yet durable-dirty in `intent_p*.img`, preserving zero-full-resync guarantee at the cost of write availability.
3. **Stateless / ephemeral hosts (clean-flag / no-bitmap fallback):**
   - Hosts running off read-only root / RAM `tmpfs` (e.g., PXE / embedded NAS images) can opt into `intent_mode = "clean_flag_only"` for `OffArray`: `intent_p*.img` is omitted (no per-region bitmap), `config.json` (or its external mirror) carries `clean_shutdown: bool` flipped to `false` before attaching writable ublk vdevs and back to `true` only after `ArrayCore::settle_parity_logs()` completes on clean `ferraid down`. Any crash or unclean reboot sees `clean_shutdown == false` and runs a full parity resync (matching traditional md/Unraid behavior with zero host-FS write amplification).
4. **Loss of `config.json` (`HostConfigStore` multi-target mirroring):**
   - For `P = 1`, losing `config.json` loses **0 bytes of user data** (every data disk is a standalone mountable filesystem; the pool can be recreated with `--adopt` + parity resync).
   - For **`P >= 2`** (native RS or `NonraidPq` Q), losing `config.json` loses the canonical `d0..dN` slot ordering needed to reconstruct a simultaneously failed data disk from Q/RS!
   - **Solution — Multi-Target Config Mirroring:** `PosixHostConfigStore` supports an explicit list of secondary atomic mirror targets configured per pool (stored in `ArrayMeta.config_mirrors: Vec<String>` or host-local `mirrors.conf` so host paths do not pollute portable parity configs):
     - **Host external targets:** e.g. USB flash key, `/boot/ferraid/<pool_guid>/config.json`, or a second OS SSD (`--config-mirror /boot/ferraid`).
     - **Opt-in mounted-FS mirrors (`--config-mirror-on-data`):** Strictly **opt-in** (never enabled by default, preserving zero-touch). When enabled, the per-pool worker uses its `/proc/self/mountinfo` mount map (Doc 2) to atomically mirror `.ferraid-<pool_guid>.config.json` onto each mounted R/W data filesystem after every `commit()` (and upon detecting a new R/W mount). This yields full **`P`-disk fault tolerance for `config.json`** even on a single-OS-disk host, because at least `N - P` data disks (and therefore their config copies) survive any recoverable failure!
   - **Non-fatal redundancy warning:** Whenever `metadata_mode == MetadataMode::OffArray && num_parity >= 2 && reachable_config_copies < 2`, `ArrayStatus` emits a persistent non-fatal warning (`ConfigRedundancyWarning::SingleOffArrayCopy`) surfaced prominently by `ferraid status` and `ferraid-web` (Doc 2), advising the operator to attach a secondary mirror target.

---

## 3. Hardened Hybrid Config Store: Pure `HostConfigStore` and 2PC `ConfigMirror`

### 3.1 Human-readable `ConfigEnvelope` JSON and canonical hashing

The host replica is a single human-readable, self-verifying JSON file at `/var/lib/ferraid/pools/<pool_guid>/config.json` (`0640 root:ferraid-mon`, directory `0750 root:ferraid-mon`). Mode `0640 root:ferraid-mon` lets unprivileged Ring-1 observers (`ferraid status`, `ferraid-web`) inspect stopped pools directly without a root daemon (see [02-control-plane-telemetry-and-cli.md](02-control-plane-telemetry-and-cli.md)).

```rust
/// 2PC commit state of a config version across all replicas.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CommitPhase {
    Tentative = 0,
    Committed = 1,
}

/// Self-verifying JSON envelope persisted by `HostConfigStore`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ConfigEnvelope {
    pub format_version: u32,
    pub seqno: u64,
    pub epoch: u64,
    pub phase: CommitPhase,
    /// 32 lowercase hex chars = 16-byte XXH3-128 of parent committed ArrayMeta.
    pub parent_hash: Hash128,
    /// 32 lowercase hex chars = 16-byte XXH3-128 of canonical `meta` JSON.
    pub blob_hash: Hash128,
    /// 32 lowercase hex chars = 16-byte XXH3-128 over
    /// `(format_version, seqno, epoch, phase, parent_hash, blob_hash)`
    /// to detect corruption/tampering of envelope headers too.
    pub envelope_hash: Hash128,
    pub meta: ArrayMeta,
}
```

**Canonical hash consistency between binary parity slots and pretty-printed `config.json`:**
- `Hash128(pub [u8; 16])` serializes as 32 lowercase hex chars in JSON and 16 raw LE bytes in `ConfigHeader`.
- `canonical_meta_bytes(meta: &ArrayMeta) -> Result<Vec<u8>, ConfigStoreError>` runs `serde_json::to_vec(meta)`. Because `ArrayMeta` contains **zero `HashMap`s** (structs, `Vec`, `Option`, primitives, and `String` only) and all v2+ additive optional fields carry `#[serde(default, skip_serializing_if = ...)]`, the compact JSON byte representation is 100% deterministic.
- `blob_hash = Hash128(xxh3_128(&canonical_meta_bytes).to_le_bytes())` is identical on parity disks (`ConfigHeader`) and in `ConfigEnvelope` (`config.json`, which itself is pretty-printed via `serde_json::to_vec_pretty` for `cat`/`jq`).
- On `read_committed()` / `read_tentative()`, `PosixHostConfigStore` verifies **both** `envelope_hash` and `blob_hash == canonical_meta_hash(&env.meta)` plus `env.meta.validate()`. A corrupt or hand-mangled `config.json` fails validation cleanly (returning `Ok(None)` with a loud `error!` log so parity replicas can take over and roll it forward, or prompting operator recovery if `OffArray`). Same-seqno equality comparison during assembly compares decoded `ArrayMeta` values (`a.meta == b.meta`) so cross-version struct evolution never triggers a false hash mismatch.

### 3.2 Pure monomorphized `HostConfigStore` trait

Defined in `crates/ferraid-common/src/config_store.rs` (zero `std::fs`, zero `dyn Trait`, mirroring `ArrayCore<D: BlockDev, M: BlockDev = D>`):

```rust
/// Host-side config replica storage abstraction.
/// Monomorphized into `ConfigMirror<D, H = NoHostStore>`.
pub trait HostConfigStore {
    /// True if this store is an active host replica (false for `NoHostStore`).
    fn is_enabled(&self) -> bool {
        true
    }
    /// Read the durable committed envelope (`config.json`), if present and valid.
    async fn read_committed(&self) -> Result<Option<ConfigEnvelope>, DevError>;
    /// Read an in-flight Phase-1 tentative envelope (`config.tentative.json`), if any.
    async fn read_tentative(&self) -> Result<Option<ConfigEnvelope>, DevError>;
    /// Phase 1: durably stage a Tentative envelope without touching Committed.
    async fn write_tentative(&self, env: &ConfigEnvelope) -> Result<(), DevError>;
    /// Phase 2: atomically promote `env` (`phase == Committed`) to `config.json`
    /// and remove any staged tentative file. Also fans out to optional secondary
    /// backup mirrors on a best-effort basis (warnings surfaced, never fatal).
    async fn commit(&self, env: &ConfigEnvelope) -> Result<(), DevError>;
    /// Abort cleanup: remove `config.tentative.json` when discarding a Phase-1 crash.
    async fn discard_tentative(&self) -> Result<(), DevError>;
}

/// Zero-sized no-op host store (default type parameter for legacy/disk-only tests).
#[derive(Debug, Default, Clone, Copy)]
pub struct NoHostStore;
```

**Implementations:**
- **`PosixHostConfigStore` (`crates/ferraidd/src/host_config.rs`):**
  - `write_tentative`: write `config.tentative.tmp` (`0640`, `O_CREAT | O_TRUNC | O_WRONLY`) -> `fchmod(0640)` + `fchown(0, ferraid_mon_gid)` -> `fsync(fd)` -> `rename("config.tentative.tmp", "config.tentative.json")` -> `fsync(dir_fd)`.
  - `commit`: write `config.tmp` -> `fsync(fd)` -> `rename("config.tmp", "config.json")` -> `fsync(dir_fd)` -> `unlink("config.tentative.json")` (ignore `ENOENT`) -> `fsync(dir_fd)`. Then sequentially update any configured secondary mirror paths using the same `tmp -> fsync -> rename -> fsync(dir)` sequence (logging and recording a non-fatal warning in mirror status if a secondary target such as an unplugged USB stick fails).
  - `discard_tentative`: `unlink("config.tentative.json")` (ignore `ENOENT`) -> `fsync(dir_fd)`.
- **`SimHostStore` (`crates/ferraid-sim/src/host_store.rs`):**
  - Pure in-memory model with separate `committed`, `tentative`, and `unflushed` staging slots, deterministic crash (drops unflushed writes), `EIO` injection on any method, and **OS-snapshot rollback** (`snapshot()` / `restore()` to simulate VM snapshot revert or stale disk image).

### 3.3 `ConfigHeader` v2 on-disk layout (`crates/ferraid-common/src/config_store.rs`)

Consumes the existing reserved `[64..80)` bytes plus 16 trailing bytes (`HDR_LEN`: `80 -> 96`, well inside SVP's `PAYLOAD_CAPACITY = 4016`):

| Offset | Size | Type | Field | Notes |
|---|---|---|---|---|
| `0..32` | 32 | `[u8; 32]` | `array_guid` | Full 256-bit GUID (bytes `0..16` must match SVP header UUID) |
| `32..40` | 8 | `u64 LE` | `seqno` | Strictly monotonic config sequence number |
| `40..48` | 8 | `u64 LE` | `blob_len` | Byte length of compact `ArrayMeta` JSON in pages `1..` |
| `48..64` | 16 | `[u8; 16]` | `blob_hash` | `XXH3-128(blob)` (seed 0) |
| `64..80` | 16 | `[u8; 16]` | `parent_hash` | `XXH3-128` of the parent `Committed` `ArrayMeta` blob (`[0; 16]` at `seqno == 1` or legacy v1) |
| `80` | 1 | `u8` | `phase` | `0` = `Tentative`, `1` = `Committed` |
| `81..96` | 15 | — | reserved | zero (hash-covered by SVP trailer) |

**Backward compatibility with v1 80-byte headers:** `decode_header` accepts `payload.len() >= 80`:
- If `payload.len() == 80`: decodes `parent_hash = Hash128([0; 16])`, `phase = CommitPhase::Committed`.
- If `payload.len() >= 96`: decodes `parent_hash` from `[64..80)` and `phase` from `payload[80]` (rejecting values `> 1` as corrupt slot).

**Bounded lineage ring in `ArrayMeta`:** `ArrayMeta` carries `#[serde(default, skip_serializing_if = "Vec::is_empty")] pub lineage: Vec<LineageEntry>` (capped at the last **8** committed `{ seqno: u64, blob_hash: Hash128 }` entries, `< 400 bytes` JSON) so assembly detects **multi-step forks** (e.g. `S -> S+1_A -> S+2_A` vs `S -> S+1_B -> S+3_B`), not only single-step forks.

### 3.4 Two-Phase Commit Protocol (`ConfigMirror<D, H = NoHostStore>`)

```rust
pub struct ConfigMirror<D: BlockDev, H: HostConfigStore = NoHostStore> {
    disks: Vec<(D, MetaGeometry)>,
    /// Per-disk `(committed_seqno, committed_slot)` so every write targets
    /// `1 - committed_slot` and NEVER clobbers the disk's prior committed slot.
    disk_slots: RefCell<Vec<Option<(u64, u8)>>>,
    host: H,
    /// Latest fully committed `(seqno, blob_hash)`.
    seqno: RefCell<u64>,
    committed_hash: RefCell<Hash128>,
    /// Strictly monotonic allocator bumped BEFORE Phase-1 IO; never decremented.
    next_seqno: RefCell<u64>,
    next_epoch: RefCell<u64>,
    current: RefCell<ArrayMeta>,
}
```

**`update(edit)` protocol** (admin/control path only, never on the hot data IO path):
1. **Validate & pre-check counters:** Clone `current`, apply `edit`, push `(current_seqno, committed_hash)` into `next.lineage` (truncating to last 8), run `next.validate()`. Compute `blob = canonical_meta_bytes(&next)` and `blob_hash = xxh3_128(&blob)`. Check `next_seqno.checked_add(1)` AND `next_epoch.checked_add(2 * (disks.len() + usize::from(host.is_enabled())) as u64)` (2PC needs 2 epochs per active replica) -> else fail fast with `ConfigStoreError::CounterOverflow` before touching any replica.
2. **Allocate `seqno` monotonically:** `seqno = next_seqno; next_seqno += 1;` *before* issuing any IO. Set `parent_hash = committed_hash`.
3. **Phase 1 — Prepare (`Tentative`):**
   - For each active `MemberDisk` replica `i`: determine `target_slot = 1 - committed_slot` (probing lazily if `None`). Write blob pages `1..` + header page `0` with `phase = Tentative`, bumped `epoch`, then `flush()`. (`committed_slot` remains completely untouched!)
   - If `host.is_enabled()`: call `host.write_tentative(&tentative_env)`.
   - **If any replica fails in Phase 1:** Return `(Some(idx), err)` immediately. `committed_slot` on every replica still holds the prior `Committed` version; `next_seqno` has already advanced so no later edit can ever collide on `seqno`.
4. **Phase 2 — Commit (`Committed`):**
   - Only entered after **every** active replica (`MemberDisk`s + `HostConfigStore`) has durably flushed Phase 1!
   - For each active `MemberDisk` replica `i`: overwrite **only page 0** (`ConfigHeader`) of `target_slot` with `phase = Committed` and a newly bumped `epoch`, then `flush()`. (Blob pages `1..` are already durable from Phase 1 and verified by `blob_hash`; if page 0 tears, SVP `BadHash` invalidates `target_slot` and the disk falls back to `committed_slot`, while peers still hold `Tentative`/`Committed` of `seqno`!) Update `disk_slots[i] = Some((seqno, target_slot))`.
   - If `host.is_enabled()`: call `host.commit(&committed_env)` (atomic rename to `config.json` + remove `config.tentative.json` + best-effort secondary mirror fan-out).
5. **Commit in RAM:** Update `self.seqno = seqno`, `self.committed_hash = blob_hash`, `self.current = next`.

### 3.5 Assembly Resolution & Complete Failure Matrix

Assembly remains strictly two-phase (`read_agree()` is **zero-write** -> caller classifies members and drops `Failed`/absent/ejected replicas via `retain_disks()` -> `roll_forward()` writes the already-decided `Committed` document directly into `1 - committed_slot` on each stale active replica, consuming 1 epoch per stale replica, plus `host.commit()` / `host.discard_tentative()` as needed).

During `read_agree()`, each `MemberDisk` returns **both** valid slots (`(Option<SlotDoc>, Option<SlotDoc>)`, separated into highest `Committed` and any higher `Tentative`), and `HostConfigStore` returns `(read_committed(), read_tentative())`.

| # | Scenario / Fault | What replicas hold at `read_agree()` | Deterministic Resolution | Why it is safe |
|---|---|---|---|---|
| 1 | **Clean steady state** | All replicas hold `Committed(S, H_S)` | Adopt `S`. Zero writes in `roll_forward()`. | All replicas agree. |
| 2 | **Phase 1 crash, all members of `meta_S` present** | Subset holds `Tentative(S+1, H_A)` + `Committed(S)`; rest hold `Committed(S)`. Zero replicas hold `Committed(S+1)`. | **Discard `Tentative(S+1)`**; adopt `Committed(S)`. `roll_forward()` calls `host.discard_tentative()` (disk tentative slots are harmlessly overwritten on next `update`). | Since all members of `meta_S` are present and none reached `Committed(S+1)`, Phase 2 never started and no caller observed `S+1` as committed. |
| 3 | **Phase 1 crash, `p0` vanishes, survivors commit different `S+1`, `p0` returns** | `p0` holds `Tentative(S+1, H_A)` + `Committed(S)`; `{p1, host}` hold `Committed(S+1, H_B)`. | **`Committed(S+1, H_B)` strictly outranks `Tentative(<= S+1)`** -> adopt `Committed(S+1, H_B)`. Zero false `Diverged`! | Phase 1 never committed `H_A`; `p0`'s prior committed slot is `S`, which is an ancestor of `H_B`. |
| 4 | **Phase 2 crash, `Committed(S+1)` visible on >= 1 replica** | `p0` holds `Committed(S+1, H_A)`; `{p1, host}` hold `Tentative(S+1, H_A)` + `Committed(S)`. | Adopt `Committed(S+1, H_A)`. `roll_forward()` promotes `{p1, host}` to `Committed(S+1, H_A)` into `1 - committed_slot`. | Phase 2 had begun; roll-forward is monotone. |
| 5 | **Phase 2 crash, `p0` flipped to `Committed(S+1, H_A)` and vanished before `p1`/`host` flipped** | Present replicas `{p1, host}` hold `Tentative(S+1, H_A)` + `Committed(S)`, and at least one member declared in `meta_S` is **absent**. | **Roll `Tentative(S+1, H_A)` forward to `Committed(S+1, H_A)`!** | Because Phase 2 only begins after *every* replica flushed Phase 1, the vanished `p0` may already hold `Committed(S+1, H_A)`. Rolling `Tentative(S+1)` forward guarantees `p0` and `{p1, host}` agree if `p0` returns. |
| 6 | **Phase 1 crash, `p0` vanished before receiving `Tentative(S+1, H_A)` (only `p1` got `Tentative`), `p0` is absent at boot** | `p1` holds `Tentative(S+1, H_A)` + `Committed(S)`; `p0` is absent. | Same rule as #5: roll `Tentative(S+1, H_A)` forward to `Committed(S+1, H_A)`. | `H_A` was a valid requested admin edit (`validate()` passed); completing it is indistinguishable from a Phase 2 crash and strictly monotone if `p0` later returns holding `Committed(S)`. |
| 7 | **Stale `HostReplica` (OS VM snapshot rollback, `host.seqno < member.seqno`)** | `MemberDisk` holds `Committed(S+k)`; `HostReplica` holds `Committed(S)`. | Adopt `Committed(S+k)` after lineage check; `roll_forward()` overwrites stale `config.json`. | Parity disks are portable authority; host catches up cleanly. |
| 8 | **Equal-`seqno` `MemberDisk` vs divergent `HostReplica` (OS rollback + colliding edit)** | `MemberDisk` holds `Committed(S, H_M)`; `HostReplica` holds `Committed(S, H_H)` with `meta_M != meta_H`. | **`MemberDisk` wins** (log loud `ERROR`/`WARN`, overwrite `HostReplica` on `roll_forward()`). Operator may invert only with explicit `--trust-host-config`. | A VM snapshot restore can rewind `/var/lib/ferraid`, whereas physical parity disks reflect actual array transitions. |
| 9 | **True split-brain: two `MemberDisk`s diverge at equal `Committed` `seqno`** | `p0` holds `Committed(S, H_A)`; `p1` holds `Committed(S, H_B)` with `meta_A != meta_B`. | Hard error: **`ConfigStoreError::Diverged { seqno: S }`** — refuse assembly; require explicit operator resolution (`ferraid pool recover`). | Impossible under single-writer 2PC unless two hosts mutated disjoint subsets concurrently. |
| 10 | **Cross-`seqno` lineage fork (`Committed(S+1, H_B)` vs `Committed(S+2, parent=H_A != H_B)`)** | Replica A has `Committed(S+1, H_B)`; Replica B has `Committed(S+2, H_C)` whose `parent_hash` (and `lineage` ring) does NOT contain `(S+1, H_B)`. | Check ancestry for every present `Committed(seq < max_seq)` replica against `best`'s `(parent_hash, lineage)`: if `seq` is within the lineage window (last 8 commits) and its `(seq, blob_hash)` disagrees -> hard error **`ConfigStoreError::LineageDiverged { older_seq, newer_seq }`**! (If `older` is `HostReplica` and `newer` is `MemberDisk`, warn and let `MemberDisk` win unless `--strict-lineage`.) | Prevents a diverged higher-seqno branch from silently steamrolling an independently committed branch. |
| 11 | **Missing parity on `P=1` degraded boot** | Zero `MemberDisk` replicas present; `HostReplica` holds `Committed(S)`. | Adopt `HostReplica`'s `Committed(S)` (requires `--allow-degraded`; triggers §4.1 epoch fencing if R/W). | Sole survival path when the single parity disk dies. |

---

## 4. Stale `P=1` Parity Re-Arrival and Explicit Foreign Pool Import

### 4.1 The asymmetry hazard and two-layer defense-in-depth

An `Absent` **data** disk receives no guest writes (`accepts_guest_writes() == false`), so leaving it `Ok` in config (RAM `Absent`) is safe while parity stays live. An `Absent` **parity** disk (`p_j`) is fundamentally asymmetric: the instant *any* guest write lands on a data disk while `p_j` is absent, `p_j` becomes stale, yet `p_j`'s on-disk `IntentLog` still records `clean_shutdown = true, dirty_count = 0`! If `p_j` is later replugged, blindly trusting its clean log would silently serve corrupt reconstructed data on the next data-disk failure.

Ferraid defeats this with **two independent layers**:

#### Layer 1 — Mandatory pre-write config commit on R/W `--allow-degraded` boot

- **`ferraid up <pool> --allow-degraded --read-only`:** No guest writes can land. Missing parity `p_j` stays `MemberState::Ok` in config (RAM `DiskHealth::Absent`), and `p_j.parity_epoch` is **not** incremented. Replugging `p_j` later resumes with zero resync.
- **`ferraid up <pool> --allow-degraded` (R/W) with any missing parity `p_j`:** **Before attaching any writable ublk vdev**, the worker MUST commit a 2PC config update across all surviving replicas (`HostConfigStore` + any surviving parity disks) that:
  1. Sets `p_j.state = MemberState::Failed`, AND
  2. Increments `p_j.parity_epoch = p_j.parity_epoch.checked_add(1)?`.
- If that pre-write config commit fails (e.g., `HostConfigStore` is read-only and no parity disk is present), `ferraid up` **aborts** — writable vdevs are never attached without a durable fence.
- When `p_j` later returns: surviving replicas carry `seqno = S+1 > p_j.seqno = S`. `read_agree()` adopts `S+1` without writing to `p_j` (`retain_disks` excludes `Failed` members), keeping `p_j` `Failed` until the operator runs `ferraid disk reattach` or `ferraid disk replace`, which formats a fresh all-dirty `IntentLog` at `p_j.parity_epoch` and rebuilds `p_j` in full.

#### Layer 2 — Epoch-bound `IntentLog` SVP header (`crates/ferraid-common/src/intent.rs`)

Even if an operator re-enables a stale parity disk out of band or recovers a partial config, the `IntentLog` itself enforces epoch matching:

- Extend `IntentLog` header payload from `HDR_LEN = 33` to **`HDR_LEN = 41`** (`PAYLOAD_CAPACITY = 4016`):

| Offset | Size | Type | Field | Notes |
|---|---|---|---|---|
| `0..16` | 16 | `[u8; 16]` | `array_uuid` | Cross-checked against SVP header UUID |
| `16..24` | 8 | `u64 LE` | `region_count` | Number of tracked regions |
| `24..32` | 8 | `u64 LE` | `region_size` | Region size in bytes |
| `32` | 1 | `u8` | `clean_shutdown` | `0` or `1` |
| `33..41` | 8 | `u64 LE` | `parity_epoch` | **New.** Must equal `MemberMeta.parity_epoch`. Legacy 33-byte payloads decode as `0`. |

- `IntentParams` gains `parity_epoch: u64` (default `0` for existing constructors; `IntentParams::with_epoch(...)` for callers).
- `open_parity_intent` (`crates/ferraidd/src/member_format.rs`) validates `intent.params().parity_epoch() == expected.parity_epoch()` alongside `array_uuid`, `region_size`, and `region_count`. Any mismatch logs a loud warning and returns `Ok(None)` -> `open_or_recreate_parity_intent` unconditionally recreates `p_j`'s log **ALL-DIRTY** at the new epoch, forcing full parity recomputation before serving IO.

### 4.2 Honest information-theoretic boundary & ZFS-style `ferraid pool import`

**The boundary:** In a `P = 1` pool where data disks carry 0 bytes of ferraid metadata, if `p0` is removed -> the operator runs degraded R/W writes -> **and then wipes/reinstalls the host OS (destroying `/var/lib/ferraid/`)** before replugging the stale `p0`, no metadata byte anywhere on Earth remembers the degraded writes.

**Operational defense — Explicit Foreign Pool Import:**
1. **Discovery classification (`PoolLocality`):**
   - `PoolLocality::Local`: matching `/var/lib/ferraid/pools/<pool_guid>/config.json` exists locally.
   - `PoolLocality::Foreign`: discovered on disk via `FERRAID_META_TYPE_GUID` partitions (or legacy v1 anchors), with **no** matching local `config.json`.
2. **Read-only visibility:** `ferraid status` and `ferraid pool list` display both `Local` and `Foreign` pools (clearly tagged `FOREIGN (not imported)` — see [02-control-plane-telemetry-and-cli.md](02-control-plane-telemetry-and-cli.md)), issuing **zero writes** to foreign disks.
3. **Refusal to auto-boot foreign pools:** `ferraid up <pool>` (and `ferraid@<pool>.service`) **refuses** to start any `Foreign` pool with a clear error directing the operator to `ferraid pool import <pool>`.
4. **Safe import default:** `ferraid pool import <pool>` (requires `Plan -> Execute`, Doc 2):
   - Validates all member identities and config lineage (`read_agree()`),
   - Materializes local `/var/lib/ferraid/pools/<pool_guid>/config.json` (`0640 root:ferraid-mon`),
   - **By default, increments every parity member's `parity_epoch += 1`** (forcing all-dirty parity resync / verification on first `ferraid up`), closing the `P=1` + wiped-OS stale-parity window!
   - An operator moving a known-clean array between hosts may opt out explicitly via `ferraid pool import <pool> --assume-clean` (which preserves existing `parity_epoch` and clean bitmaps, and still prints a notice recommending `ferraid scrub --verify-only`).

---

## 5. Core Schema (`ArrayMeta` v2), `DataDiskIdentity`, Discovery, and Pre-Flight Guards

### 5.1 Exact Rust types (`crates/ferraid-common/src/meta.rs`)

All new fields carry `#[serde(default)]` (and `skip_serializing_if` where appropriate) so existing v1 `TailAll` JSON documents deserialize cleanly without migration.

```rust
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MetadataMode {
    /// Legacy v1: raw 512 MiB tail reserve on all members. Read/open compat only.
    #[default]
    TailAll,
    /// Native v2: 0 bytes on data disks; explicit GPT Partition 2 on parity disks
    /// + local HostConfigStore replica.
    ParityMeta,
    /// Zero-touch on BOTH data and parity disks; config.json + intent_p*.img
    /// off-array under /var/lib/ferraid/pools/<guid>/ (required for nonraid-compat).
    OffArray,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ParityScheme {
    /// Native: XOR for P=1, reed-solomon-simd GF(2^16) for P>=2.
    #[default]
    Native,
    /// qvr/nonraid / Unraid compatible: XOR for P=1, GF(2^8) 0x11d Q for P=2
    /// keyed by fixed sparse MemberMeta.slot (see Doc 03).
    NonraidPq,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FsKind {
    Xfs,
    Ext4,
    Btrfs,
    Zfs,
    Luks,
    Other(String),
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FsSignature {
    pub kind: FsKind,
    /// Filesystem UUID (e.g. XFS sb_uuid, ext4 s_uuid, btrfs fsid).
    pub uuid: String,
}

/// Zero-touch hardware + partition + filesystem fingerprint used to bind
/// data disks (and OffArray parity disks) without writing ferraid bytes to them.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DataDiskIdentity {
    /// Exact raw block device or partition byte length (fast-reject gate).
    pub dev_len_bytes: u64,
    /// GPT partition entry UniquePartitionGUID (stable across HBA swaps & mkfs).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub part_uuid: Option<String>,
    /// GPT header DiskGUID at LBA 1 (for whole-disk adoption or parent check).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gpt_disk_guid: Option<String>,
    /// Stable /dev/disk/by-id basenames (ata-/nvme-/scsi-/wwn-), sorted & deduped.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub hw_ids: Vec<String>,
    /// Read-only superblock signature (present once formatted).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fs_sig: Option<FsSignature>,
    /// Loopback / regular-file path hint (dev & ferraid-test only).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub file_hint: Option<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct LineageEntry {
    pub seqno: u64,
    pub blob_hash: Hash128,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MemberMeta {
    pub guid: Guid,
    pub name: String,
    pub role: MemberRole,
    pub state: MemberState,
    /// Authoritative exposed payload length in bytes (0 in legacy v1 JSON ->
    /// falls back to `tail_geom.unwrap().usable()`).
    #[serde(default)]
    pub usable_bytes: u64,
    /// Byte offset where payload starts on the opened backing device:
    /// 0 for native partitions/raw disks; 32 KiB / 1 MiB for whole-disk NonRAID import.
    #[serde(default)]
    pub io_offset: u64,
    /// Fixed sparse slot index (NonraidPq: 0=P, 1..=28=Data, 29=Q; None for Native).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub slot: Option<u32>,
    /// Monotonic epoch incremented whenever this parity member is fenced after
    /// degraded R/W writes or foreign import; must match IntentLog header.
    #[serde(default)]
    pub parity_epoch: u64,
    /// Metadata container geometry: `Some` for ParityMeta parity Partition 2
    /// (`aligned_end == meta_len`) and legacy TailAll members; `None` for
    /// zero-touch data disks and OffArray parity disks.
    /// `alias = "geom"` preserves direct deserialization of v1 JSON.
    #[serde(default, alias = "geom", skip_serializing_if = "Option::is_none")]
    pub tail_geom: Option<MetaGeometry>,
    /// Zero-touch binding identity: `Some` for all v2 data disks, OffArray parity
    /// disks, and ParityMeta Partition 1 cross-checking; `None` for legacy v1.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub identity: Option<DataDiskIdentity>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ArrayMeta {
    /// 1 for legacy TailAll JSON (default when absent); 2 for v2 schemas.
    #[serde(default = "default_format_v1")]
    pub format_version: u32,
    #[serde(default)]
    pub metadata_mode: MetadataMode,
    #[serde(default)]
    pub parity_scheme: ParityScheme,
    pub array_guid: Guid,
    pub array_name: String,
    #[serde(default = "default_granule")]
    pub granule_size: u64,
    #[serde(default = "default_region")]
    pub region_size: u64,
    pub members: Vec<MemberMeta>,
    #[serde(default)]
    pub replacements: Vec<ReplacementMeta>,
    /// Last <= 8 committed `(seqno, blob_hash)` ancestors for fork detection.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub lineage: Vec<LineageEntry>,
}
```

**`ArrayMeta::validate()` v2 invariants:**
- `format_version == 1` requires `metadata_mode == TailAll`, `parity_scheme == Native`, and `tail_geom.is_some()` on every member.
- `MetadataMode::ParityMeta` requires `tail_geom.is_none()` on all `Data` members, `tail_geom.is_some()` (validated as dedicated partition) on all `Parity` members, `identity.is_some()` on all `Data` members, and `usable_bytes > 0` on all members.
- `MetadataMode::OffArray` requires `tail_geom.is_none()` and `identity.is_some()` on **all** members (data and parity).
- `ParityScheme::NonraidPq` requires `metadata_mode == OffArray`, `num_parity <= 2`, and unique valid `slot` values (`0` for `P`, `29` for `Q`, `1..=28` for data; see [03-nonraid-compat-mode.md](03-nonraid-compat-mode.md)).
- Every member satisfies `usable_bytes > 0`, `io_offset.checked_add(usable_bytes).is_some()`, and `usable_bytes` aligned to `BLOCK_ALIGN` for `ParityScheme::Native` (or `512` B for `ParityScheme::NonraidPq` partitions — §6).

### 5.2 Layered `DataDiskIdentity` Binding Protocol

For each zero-touch member `m` (`identity = Some(id)`), `discovery.rs` evaluates every scanned candidate device `c` (**strictly read-only**):

1. **Exact byte-size gate:**
   - Reject immediately if `c.dev_len_bytes < m.io_offset + m.usable_bytes`.
   - For native disks, require `c.dev_len_bytes == id.dev_len_bytes` unless the operator passes `--allow-grown` (e.g. expanded LUN/partition).
2. **Tiered match precedence:**

| Tier | Condition | Action | Edge case handled |
|---|---|---|---|
| **1 — Strong match** | `part_uuid` matches (partitions), OR (`hw_ids` intersects AND `fs_sig` matches when both `Some`), OR (`gpt_disk_guid` matches on whole-disk adoption AND `hw_ids` intersects) | **Auto-bind.** | Normal boot, swapped SATA ports / `/dev/sdX` shuffle, fresh blank GPT disk. |
| **2 — Post-`create` `mkfs` / reformat** | `hw_ids` (or `part_uuid`) matches uniquely AND `id.fs_sig` was `None` (blank at create, later formatted via `/dev/ublkbN`) | **Auto-bind** and commit refreshed `fs_sig` into `ArrayMeta`. | User ran `mkfs.xfs /dev/disk/by-ferraid/<pool>/d0` after `pool create`. |
| **2b — Unexpected `fs_sig` change** | `hw_ids` or `part_uuid` matches uniquely, `id.fs_sig` was `Some(old)` and `c.fs_sig != Some(old)` | **Refuse** unless `--accept-fs-change` (or `ferraid disk refresh-id`); warn loudly. | Guards against a disk wiped out-of-band or reused on the same port. |
| **3 — HBA / USB enclosure swap** | `hw_ids` is disjoint (`ata-...` -> `usb-...`), *but* `part_uuid`, `gpt_disk_guid`, or `fs_sig` matches uniquely (and no conflicting device holds old `hw_ids`) | **Auto-bind** and commit refreshed `hw_ids` into `ArrayMeta`. | Moving disks to a new SAS HBA or USB JBOD; blank GPT disks survive because `part_uuid` is already set! |
| **4 — `dd`-cloned replacement guard** | `fs_sig` matches (without `part_uuid` or with cloned `part_uuid`), `hw_ids` is disjoint, and the old `hw_ids` disk is absent | Require explicit `--allow-cloned-disk` (or `ferraid disk rebind`) if `part_uuid` is absent/duplicated; auto-allowed only when operator explicitly authorizes clone substitution. | Prevents silent accidental attachment of an outdated `dd` backup drive. |
| **5 — `--raw` blank disk moved across HBA before `mkfs`** | `part_uuid`, `gpt_disk_guid`, and `fs_sig` are all `None` AND `hw_ids` changed | **Never guess.** Refuse assembly with clear diagnostic instructing `ferraid disk rebind <pool> --map d0=<path> --map d1=<path>`. | Swapping two identical-size blank raw disks silently corrupts `P>=2` RS/Q parity. |
| **Ambiguity / Duplicate (Hard Error)** | **>= 2** present devices match the same member (e.g. original + `dd` clone both plugged in), OR **1** device matches >= 2 members | **Hard error — refuse assembly.** Print every conflicting `(path, major:minor, hw_ids, part_uuid, fs_sig)`. | Eliminates split-identity data corruption unconditionally. |

### 5.3 Partition-Aware Discovery (`crates/ferraidd/src/discovery.rs`)

Replace the whole-disk-only `is_partition_name` exclusion with a unified, deduplicated block-topology scanner:

1. **Candidate enumeration:**
   - Fast path for `ParityMeta`: scan `/dev/disk/by-parttypeuuid/<FERRAID_META_TYPE_GUID>` to find parity metadata partitions directly in $O(P)$ opens without touching unrelated disks.
   - General candidate pool: scan `/dev/disk/by-partuuid/*` and `/dev/disk/by-id/*` (**including** `-partN` symlinks), plus local `/var/lib/ferraid/pools/*/config.json`.
   - Canonicalize every path via `stat()` and deduplicate by **`(major(st_rdev), minor(st_rdev))`**, collecting all `/dev/disk/by-id/*` basenames pointing to the same `(major, minor)` into `cand.hw_ids` (sorted, deduplicated).
2. **Parent/child exclusion invariant:**
   - Resolve each block node's parent via `/sys/dev/block/<maj>:<min>/partition` and `../dev`.
   - **Whole-disk owns children:** If a whole disk `/dev/sdX` is anchored (legacy `TailAll`) or bound (`--raw` / whole-disk `--adopt`), exclude all its child partitions `/dev/sdXN` from unowned scanning and administrative selection.
   - **Partition owns parent:** If any partition `/dev/sdXN` is bound to a pool (including `ParityMeta` Partition 1/2), exclude its parent whole disk `/dev/sdX` from `pool create`, `disk add`, and `disk replace`!
3. **Pairing `ParityMeta` Partition 2 with Partition 1:**
   - Once `probe_anchor(part2)` succeeds and `read_agree()` yields `ArrayMeta`, locate Partition 1 by finding the sibling partition on the **same parent `(major, minor)`** whose GPT type GUID is `FERRAID_PARITY_TYPE_GUID` (cross-checked against `member.identity.part_uuid` and `member.usable_bytes`).
4. **Legacy v1 `TailAll` compatibility:**
   - Whole disks that are neither parents of a `FERRAID_META_TYPE_GUID` partition nor bound in any v2 pool are still probed via `probe_anchor(whole_disk)` so existing v1 `TailAll` arrays boot unchanged.

### 5.4 Pre-Flight Safety Guards (`pool create`, `disk add`, `disk replace`, `pool import`)

Every destructive or topology-mutating command executes this pre-flight pipeline **before opening any target R/W** (integrated with Doc 2's `ActionPlan -> Execute` confirmation):

1. **Canonical `(major, minor)` deduplication:** Reject if any device appears twice across `--data`, `--parity`, and existing pool members, or if a parent whole disk and one of its partitions appear together.
2. **Kernel exclusivity, mount, and holder guard (unconditional — NOT bypassable by `--force`):**
   - Check `/proc/self/mountinfo` by matching `st_rdev` (`major:minor` column 3) against the target AND all its parent/child block devices.
   - Check `/sys/dev/block/<maj>:<min>/holders/` is empty (blocks dm-crypt, LVM, mdraid, zfs/bcache, and active ublk/loop holders) on target AND parent/child devices.
   - Acquire non-blocking `flock(LOCK_EX | LOCK_NB)` on every candidate fd (cooperating with live `ferraid serve` workers and Doc 2's `pool.lock`) and probe `open(..., O_RDWR | O_EXCL)` (for block devices, catches active kernel mounts/swaps/md).
3. **Read-only signature probe (`probe_foreign_signatures`):**
   Reads only fixed small offsets (zero writes) to classify existing on-disk signatures:

| Signature | Probe offset(s) | Magic |
|---|---|---|
| Ferraid Anchor | `aligned_end - 4096` (or child `FERRAID_META_TYPE_GUID`) | SVP `FERSVP01`, `PageRole::MetaAnchor` |
| Protective / Legacy MBR | `510` | `0x55 0xAA` |
| GPT Primary & Backup | `LBA 1` and `last_lba` | `"EFI PART"` |
| XFS | `0` | `"XFSB"` (+ `sb_uuid` @ `32..48`) |
| ext2/3/4 | `1080` | `0xEF53` LE (+ `s_uuid` @ `104..120` of superblock @ `1024`) |
| btrfs | `65600` | `"_BHRfS_M"` (+ `fsid` @ `65568..65584`) |
| LUKS1 / LUKS2 | `0` | `"LUKS\xba\xbe"` |
| ZFS label / LVM2 PV / mdadm | `0..256 KiB` / `512` / `4096` | ZFS uberblock / `"LABELONE"` / `0xA92B4EFC` |

4. **Enforcement policy:**

| Target role | Blank (all-zero probed offsets) | Existing FS / GPT / foreign signature | Existing Ferraid member anchor |
|---|---|---|---|
| Data disk (`create` / `add`) | Default: create 1 MiB-aligned single GPT Partition 1 (or `--raw`) | **Refuse** unless `--adopt` (zero-touch, never repartitions, marks parity all-dirty) OR `--force` (fresh GPT wipe) | **Refuse** unless `--force` (and never if pool is active) |
| Parity disk (`create` / `add` / `replace`) | Allowed (writes GPT P1+P2 in `ParityMeta`, or binds in `OffArray`) | **Refuse** unless `--force` (except `OffArray` `--adopt` / `nonraid import` with explicit verified parity!) | **Refuse** unless `--force` |
| Data `replace` target | Allowed (rebuilt from parity) | **Refuse** unless `--force` | **Refuse** unless `--force` |

---

## 6. Lifting the 64 KiB `parity_cover` Alignment Constraint

### The bug on `master` (`a3ddeca`)

Currently:
- `ArrayLayout::required_parity_len` (`crates/ferraid-common/src/layout.rs`) and `ArrayCore::new_with_optional_intents` (`crates/ferraid-common/src/array/mod.rs`) compute `parity_cover = align_up(max_data_len, granule_size)` (`64 KiB`).
- `scrub_step` (`array/scrub.rs`) and `rebuild_step` (`array/rebuild.rs`) compute `total = self.parity_cover / g` and issue full `g`-byte IO to parity disks.

This breaks equal-sized partitions whose byte length is `4 KiB`- (or `512 B`-) aligned but **not** `64 KiB`-aligned — notably `qvr/nonraid` Partition 1 layouts (`sgdisk -o -a 8 -n 1:32K:0` on standard HDD sector counts) and adopted Linux partitions, where `align_up(max_data_len, 64 KiB)` exceeds the parity partition by up to **`60 KiB`** and fails assembly with `ArrayError::Geometry`.

### Exact fix across `ferraid-common`

1. **`layout.rs`:** Add `ArrayLayout::required_parity_len_aligned(data_lens, io_align)` returning `align_up(max_data_len, io_align.max(2))` (where `io_align` is `max(dev.io_align())` across array devices, typically `4096` or `512`; `ParityCode` only requires even shard lengths, `len % 2 == 0`). Deprecate/retain `required_parity_len` as a `granule_size`-aligned wrapper only for legacy callers if needed, and switch `ArrayCore::new_with_optional_intents` to:
   ```rust
   let io_align = data_devs.iter().chain(parity_devs.iter())
       .map(|d| d.io_align() as u64)
       .max()
       .unwrap_or(BLOCK_ALIGN as u64)
       .max(2);
   let parity_cover = align_up(max_data_len, io_align);
   ```
2. **Clamping the final partial granule:**
   - Replace `self.parity_cover / g` with `self.parity_cover.div_ceil(g)` in `scrub_step`, `rebuild_step` (for parity targets), and `recover_step`.
   - For any granule `granule` starting at `gstart = layout.granule_start(granule)`, define:
     ```rust
     let span = (self.parity_cover - gstart).min(g) as usize;
     ```
     Because `gstart` is a multiple of `g` (which is a multiple of `io_align`) and `parity_cover` is a multiple of `io_align`, `span` is **always** a non-zero, even multiple of `io_align` (`<= g`).
   - On the final granule (`span < g`):
     - `read_data_codeword` reads/zero-pads exactly `span` bytes per shard (never issuing an IO past `parity_cover`).
     - Parity `read_at` / `write_at` uses an `AlignedBuf` of exact length `span` (allocated once if `parity_cover % g != 0`, zero hot-path overhead for full granules).
     - `ParityCode::{encode, verify, reconstruct}` operates on `&[u8]` slices of length `span`.
   - Guest RMW writes and degraded reads already clamp per-disk ranges to each disk's `len()` and `io_align`, and `region_count = parity_cover.div_ceil(region_size)` remains unchanged.
   - Cross-reference [03-nonraid-compat-mode.md](03-nonraid-compat-mode.md) for how this enables exact equal-sized `nonraid` Partition 1 binding without shrinking data or growing parity.

---

## 7. Verification Plan: Simulation, Canaries, and VM Conformance

### 7.1 Deterministic simulation suites (`crates/ferraid-sim`)

All new suites use `ChaCha8Rng` and `SimHostStore` — zero `std::fs`, zero wall clock, runnable on any host via `cargo test`:

1. **2PC power-cut sweep (`config_2pc_chaos`):**
   - Exhaustively inject power cuts before/after every blob write, header write, `flush()`, `write_tentative()`, and `commit()` across `P in {1, 2, 3}` parity `SimDev`s + `SimHostStore`.
   - Inject member disappearance mid-Phase 1 and mid-Phase 2, followed by surviving-set commit, followed by returning vanished member.
   - Assert **all 11 rows** of §3.5's Failure-Resolution Matrix: zero false `Diverged`, monotone roll-forward, and exact `LineageDiverged` rejection on synthetic cross-`seqno` forks.
2. **Stale `HostReplica` OS-snapshot rollback:**
   - Snapshot `SimHostStore` at `seqno = S`, advance parity disks to `S+1` (and `S+3`), restore `SimHostStore` snapshot, also test colliding edit at `S+1` -> verify `MemberDisk` outranks stale `HostReplica` and rolls it forward cleanly.
3. **Stale `P=1` parity re-arrival suite (`stale_parity_epoch`):**
   - Boot `P=1` pool degraded R/W from `SimHostStore` (`p0` absent) -> assert pre-write commit marks `p0` `Failed` and bumps `parity_epoch` -> land guest writes -> replug stale `p0` (whose `IntentLog` still claims `clean_shutdown = true, dirty = 0`) -> verify assembly refuses to trust `p0` AND `open_parity_intent` rejects stale `parity_epoch`, recreating `p0`'s log ALL-DIRTY on reattach.
   - Companion test: boot degraded `--read-only` -> verify `p0` stays `Ok`, `parity_epoch` unchanged, replug needs 0 resync.
4. **Off-array resilience & `intent_degraded` suite:**
   - Run `MetadataMode::OffArray` with `IntentLocation::OffArray`; inject fatal `EIO` on `intent_p0` `SimDev` mid-workload -> assert healthy parity `SimDev` stays `DiskHealth::Healthy` (NOT `Failed`), `intent_degraded == true`, subsequent crash triggers full resync and recovers 100% consistent parity.
5. **Zero-byte-diff assertion (the core zero-touch proof):**
   - Snapshot every byte of every data `SimDev` outside the guest write span (in `ParityMeta`), and every byte of **both** data and parity `SimDev`s outside payload bounds (in `OffArray`), across pool format, config updates, crash sweeps, recovery, and scrub -> assert **0 modified bytes**.
6. **Partial final granule sweep:**
   - Test `data_lens = [132 KiB, 68 KiB]`, `parity_len = 132 KiB`, `granule_size = 64 KiB`, `io_align = 4 KiB` (final granule `span = 4 KiB`) across RMW writes, degraded reads, crash recovery, rebuild, and scrub.

### 7.2 Falsifiability canaries (`Cargo.toml` feature flags, never enabled in release)

| Canary feature | Injected defect | Suite that MUST fail |
|---|---|---|
| `canary-config-reuse-seqno` *(existing)* | Reuse `committed_seqno + 1` on partial failure | `config_chaos` |
| `canary-stale-parity-epoch` *(new)* | Skip `parity_epoch` bump on degraded R/W boot OR skip epoch check in `open_parity_intent` | `stale_parity_epoch` |
| `canary-2pc-skip-prepare` *(new)* | Write `Committed` directly without Phase-1 `Tentative` barrier | `config_2pc_chaos` (Phase-1 vanish + return) |
| `canary-offarray-fail-parity-on-intent-eio` *(new)* | Call `disk.record_io_error` on `OffArray` intent `EIO` | `offarray_intent_resilience` |

### 7.3 VM / Linux conformance tests (`crates/ferraid-test`)

Run via `just conformance` in the Lima VM over real loopback devices + ublk + real XFS:
1. **GPT integrity (`ParityMeta` tail `16 MiB` and head `LBA 40..=2047`):** Create pools on loopback disks, run `sgdisk --verify` and `partx --show` on both data and parity disks, assert zero GPT errors, intact Backup GPT, exact `FERRAID_PARITY_TYPE_GUID` / `FERRAID_META_TYPE_GUID`, and `data_p1_len == parity_p1_len`.
2. **Zero-copy XFS adoption (`--adopt`):** Create and populate an XFS filesystem on `/dev/loopXp1`, record SHA-256 of the raw partition, run `ferraid pool create --adopt` + `ferraid up --read-only` + `ferraid down`, assert raw partition SHA-256 is **byte-for-byte identical**, `xfs_repair -n` passes, and direct raw mount works without ferraid.
3. **Pre-flight guard tests:** Verify unconditional refusal on mounted partitions, dm-linear held devices, duplicate `(major, minor)` paths, and unflagged foreign signatures; verify `--force` and `--adopt` unlock only their permitted paths.
4. **Foreign pool import round-trip:** Create a `ParityMeta` pool, delete `/var/lib/ferraid/pools/<guid>/`, verify `ferraid status` reports `FOREIGN`, `ferraid up` refuses, and `ferraid pool import` succeeds and triggers parity verification/resync.
5. **Multi-target `HostConfigStore` recovery (`OffArray`):** Delete primary `/var/lib/ferraid/pools/<guid>/config.json`, recover pool cleanly from secondary mirror file (`--config-mirror`).

---

## 8. Phased Rollout Plan

| Phase | Crates touched | Deliverables | Unblocks |
|---|---|---|---|
| **Phase 1 — Core Foundations & Safety** | `ferraid-common`, `ferraid-sim` | Lift 64 KiB `parity_cover` rounding to `io_align` + partial-final-granule clamping; `IntentLog` `HDR_LEN 33 -> 41` (`parity_epoch`); `IntentLocation` (`intent_degraded` on `OffArray`); `ArrayMeta` v2 + `DataDiskIdentity` types (with v1 `TailAll` compat); `ConfigHeader` v2 (`parent_hash` + `phase`) + `HostConfigStore` trait + 2PC `ConfigMirror<D, H>` + `SimHostStore` chaos suites & new canaries. | Doc 3 Phase 1 (`P=1` `nonraid-compat` math/layout) & Doc 2 `ArrayStatus` metadata fields. |
| **Phase 2 — GPT Partitioning, `PosixHostConfigStore` & Guards** | `ferraidd`, `ferraid-common` | `Anchor` v2 + `MetaGeometry::dedicated_partition`; GPT creator/validator (`ParityMeta` tail `16 MiB` + head `LBA 40..=2047` + blank data P1); `PosixHostConfigStore` (`0640 root:ferraid-mon` + secondary mirror fan-out); partition-aware `discovery.rs` (`/dev/disk/by-parttypeuuid/`, `(major, minor)` dedup, parent/child exclusion); `O_EXCL`/`flock`/`mountinfo`/`holders`/`probe_foreign_signatures` pre-flight guards. | Zero-touch native `pool create --adopt` and stopped-pool visibility in Doc 2 (`ferraid status` / `ferraid-web`). |
| **Phase 3 — Degraded Fencing, Foreign Import & `OffArray` Runtime** | `ferraidd`, `ferraid-test` | Pre-write R/W degraded parity fence (`Failed` + `parity_epoch += 1`); `ferraid pool import` (`Local` vs `Foreign`, `--assume-clean`); `ferraid disk rebind` / `refresh-id`; `OffArray` `intent_p*.img` + `clean_flag_only` + `--config-mirror-on-data` mount hook; full VM conformance suite (§7.3). | Production zero-touch pools & Doc 3 full `nonraid-compat` import/verify/rollback. |
| **Phase 4 — Legacy v1 Sunset** | `ferraidd`, `docs/` | Keep v1 `TailAll` open/read/scrub/rebuild working cleanly; update `docs/04-on-disk-formats.md` and `docs/06-footguns-and-future-work.md` once code lands; document offline adopt/recreate path for any pre-v2 test pools. | Clean v2-default release. |
