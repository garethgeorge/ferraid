# Design 03 — `qvr/nonraid` Compatibility and Migration Mode

Decision-complete engineering specification for adopting, operating, and
losslessly rolling back existing `qvr/nonraid` and Unraid parity arrays under
ferraid.

**Companion design specs (locked architectural dependencies):**

- [`01-zero-touch-metadata-and-config.md`](01-zero-touch-metadata-and-config.md) —
  defines `MetadataMode::OffArray`, `ParityScheme`, `MemberMeta` v2 (`usable_bytes`,
  `io_offset`, `slot`, `parity_epoch`, `identity`), `HostConfigStore` with
  multi-target mirroring, off-array `intent_degraded` semantics, pre-flight
  device guards, and the `io_align` partial-final-granule relaxation.
- [`02-control-plane-telemetry-and-cli.md`](02-control-plane-telemetry-and-cli.md) —
  defines the per-pool `ferraid serve <pool>` worker, `ActionPlan` -> `Execute`
  confirmation flow, `ferraid status` presentation, and the `ferraid nonraid`
  CLI namespace.

**Core code anchors (`master` @ `a3ddeca`):** `crates/ferraid-common/src/{parity.rs,
layout.rs, meta.rs, dev_adapters.rs, array/{mod.rs, recover.rs, rebuild.rs,
scrub.rs}}`.

---

## 1. Goals, invariants, and non-goals

### Goals

1. **Zero-copy adoption of existing `qvr/nonraid` and Unraid arrays** (both
   `P = 1` XOR and `P = 2` P+Q) without reformatting data disks or rebuilding
   existing parity.
2. **100% lossless rollback back to `qvr/nonraid` / Unraid.** While a pool runs
   in `nonraid-compat` mode, ferraid writes **zero bytes** outside the
   Partition 1 payload window on every data disk *and* every parity disk.
3. **Immediate operational upgrade while staying rollback-safe.** Users keep
   exact `nonraid` on-disk parity compatibility while gaining ferraid's region
   write-intent log (seconds-fast dirty-region crash recovery instead of a
   full-array parity check), `UBLK_F_USER_RECOVERY`, live per-disk telemetry,
   and the ZFS-style `ferraid` CLI/WebUI.
4. **Mandatory read-only proof before first write.** No R/W mount is allowed
   on an imported array until read-only verification confirms bit-exact parity
   and offset alignment against the existing parity disk(s).
5. **Explicit one-way exit ramp.** Operators who decide not to roll back can
   explicitly migrate to native `MetadataMode::ParityMeta` and/or
   `ParityScheme::Native`.

### Non-goals

- Implementing Unraid's FUSE mergerfs/shfs union layer (`/mnt/user`), cache
  pools, or mover — ferraid exposes 1:1 per-disk `/dev/ublkbN` devices (and
  `/dev/disk/by-ferraid/<pool>/<member>` symlinks) exactly as in native mode.
- Mutating `/nonraid.dat` or `/boot/config/super.dat` in place. Ferraid treats
  external superblock files as **read-only import sources**; host state lives
  in `PosixHostConfigStore` (`config.json`).
- Running simultaneously with `md_nonraid` on the same physical disks. Import
  and boot refuse any device held by `md_nonraid` or mounted by the kernel.

---

## 2. Verified `qvr/nonraid` and Unraid reference model

`qvr/nonraid` (GPLv2 DKMS port of Unraid's `md_unraid` driver for mainline
Debian/Ubuntu/Arch Linux) isolates its kernel code into two standalone modules
so it never collides with mainline `md` or `raid6_pq`:

- **`md_nonraid`** — array driver exposing `/dev/nmdXp1`, procfs status at
  `/proc/nmdstat`, and control interface at `/proc/nmdcmd`.
- **`nonraid6_pq`** — standalone RAID-6 P+Q syndrome/recovery module derived
  from Linux `lib/raid6/`.
- **`nmdctl`** — userspace CLI driving `/proc/nmdcmd`, reading `/proc/nmdstat`,
  and managing `/nonraid.dat` (default superblock path; copied from Unraid's
  `/boot/config/super.dat` on migration).

### 2.1 Disk and partition geometry

Neither Unraid nor `qvr/nonraid` stores array metadata on member disks:

```text
Whole disk (512e or 4Kn):
[ LBA 0: Protective MBR ][ LBA 1..33: Primary GPT ] [ slack ] [ Partition 1 payload (data or parity) ] [ Backup GPT: last 33 LBAs ]
                                                      ^                                                  ^
                          sector 64 (32 KiB)  ────────┘  15 KiB slack (LBA 34..63), 0 bytes at tail  ────┘
                          or sector 2048 (1 MiB)         ~1007 KiB slack (LBA 34..2047)
```

- **Recommended `qvr/nonraid` partitioning:**
  `sgdisk -o -a 8 -n 1:32K:0 /dev/sdX` — creates a single GPT partition starting
  at **32 KiB (sector 64)** with **8-sector (4 KiB)** alignment extending to
  `last_usable_lba`. Modern Unraid (v6+) and standard Linux `parted`/`gdisk`
  commonly start Partition 1 at **1 MiB (sector 2048)**.
- **Payload window convention:**
  - `qvr/nonraid` (`nmdctl`) typically imports **Partition 1** (`/dev/sdX1`)
    with `rdevOffset = 0`, exposing `/dev/nmdXp1`.
  - Upstream Unraid (`emhttpd` -> `mdcmd import`) historically imports the
    **whole disk** (`/dev/sdX`) with `rdevOffset = 64` (or `2048`) 512-byte
    sectors, skipping the partition table.
  - In **both** cases, parity covers only the Partition 1 payload bytes
    `[0 .. rdevSize * 1024)` (excluding MBR, Primary GPT, and Backup GPT).
- **Size rule:** Every parity partition must satisfy
  `parity_usable_bytes >= max(data_usable_bytes)`. Mixing a sector-2048 parity
  disk with a sector-64 data disk of the same nominal capacity makes the parity
  partition 992 KiB shorter and triggers NonRAID's *"Parity is not biggest"*
  error.
- **No on-disk tail space:** Partition 1 runs flush to Backup GPT (0 bytes
  reserved at tail), and sector-64 disks have only 15 KiB of head slack
  (`LBA 34..63`), which is far too small for ferraid's anchor + dual config
  slots + intent log.

### 2.2 Fixed 30-slot topology and Q-syndrome math

Unraid and `qvr/nonraid` assign every member to a fixed slot in `0..=29`:

| NonRAID slot | Role | Ferraid `DiskRef` | Q-syndrome exponent $e(\text{slot})$ |
|---|---|---|---|
| `0` | Parity 1 (**P**, XOR) | `Parity(0)` | — |
| `1` | Data disk 1 (`disk1`) | `Data(i)` (dense) | $e(1) = 0 \implies g^0 = \text{0x01}$ |
| `2` | Data disk 2 (`disk2`) | `Data(i)` (dense) | $e(2) = 1 \implies g^1 = \text{0x02}$ |
| $\vdots$ | $\vdots$ | $\vdots$ | $e(s) = s - 1$ |
| `28` | Data disk 28 (`disk28`) | `Data(i)` (dense) | $e(28) = 27 \implies g^{27}$ |
| `29` | Parity 2 (**Q**, RS) | `Parity(1)` (or `Parity(0)` if Q-only) | — |

**Parity math provenance:**

- **P (slot 0):** Bitwise XOR across all active data partitions at identical
  byte offset — **100% bit-for-bit identical** to ferraid's existing
  `Coder::Xor` fast path (`crates/ferraid-common/src/parity.rs`).
- **Q (slot 29):** Byte-wise Reed-Solomon syndrome over $\text{GF}(2^8)$ with
  primitive polynomial $p(x) = x^8 + x^4 + x^3 + x^2 + 1$ (`0x11d`, overflow
  reduction mask `0x1d`) and generator $g = x = \text{0x02}$, matching Linux
  `lib/raid6/` (`int.uc` / `recov.c`, H. Peter Anvin):
  - Verified directly from Linux `lib/raid6/int.uc`: `gen_syndrome` sets
    `z0 = disks - 3` (`p = dptr[z0+1]`, `q = dptr[z0+2]`) and evaluates Horner's
    rule from `z = z0` down to `0`, multiplying `q` by `g = 0x02` (shift left 1,
    conditional XOR `0x1d`) on each step before XORing `dptr[z]`. That yields
    **ascending** exponents $Q = \bigoplus_{z=0}^{z_0} g^z \cdot \text{dptr}[z]$
    (`dptr[0]` gets $g^0 = 1$, `dptr[1]` gets $g^1 = 2$, …, `dptr[z0]` gets
    $g^{z_0}$).
  - Verified from Unraid (`limetech`) dual-parity specification: an array
    containing **only Disk 1 (slot 1)** with Parity 1 (P) and Parity 2 (Q)
    produces **bit-identical** P and Q (acting as a 3-way mirror of Disk 1),
    whereas placing that same disk in Disk 2 (slot 2) produces $Q \neq P$.
    Since $g^{e(1)} \cdot D_1 = D_1 \iff g^{e(1)} = 1 \iff e(1) = 0$, data
    slot $s \in 1..=28$ maps to `dptr[s - 1]` with exponent $e(s) = s - 1$.
  - **Incompatibility with ferraid native `P >= 2`:** Native `Coder::Rs` uses
    `reed-solomon-simd` (Leopard-RS over $\text{GF}(2^{16})$), which is
    completely incompatible with `nonraid6_pq` $\text{GF}(2^8)$.
  - **Sparse slots:** Empty slots between active disks (e.g. slots `{1, 3, 5}`)
    contribute implicit zeros ($g^{s-1} \cdot 0 = 0$). Moving a disk to a
    different slot changes $e(s)$ and invalidates Q (while leaving P valid);
    adding an all-zero disk to an empty slot keeps both P and Q valid.

### 2.3 Host-side `super.dat` / `nonraid.dat` and `/proc/nmdstat`

- **Binary superblock (`/nonraid.dat` or Unraid `/boot/config/super.dat`):**
  - Stored on the host (passed via `modprobe md_nonraid super=/nonraid.dat`),
    never on array disks.
  - Derived from Linux `include/uapi/linux/raid/md_p.h` (`mdp_superblock_t` /
    `mdp_disk_t`, `MD_SB_MAGIC = 0xa92b4efc`, 4096-byte little-endian layout):
    header (`magic`, `major_version`/`minor_version`/`patch_version` e.g.
    `2.9.x`, `sb_csum`, `sbClean`/state flags, `sbNumDisks`, `sbEvents`,
    `sbSynced`) followed by a 30-entry fixed slot descriptor array (`slot 0` =
    P, `slots 1..28` = Data, `slot 29` = Q) recording per-slot device ID
    (`model` + `serial`), 1 KiB block size (`rdevSize`), start offset, and
    disk state flags (`DISK_OK`, `DISK_NP`, `DISK_NP_DSBL`, `DISK_DSBL`,
    `DISK_INVALID`, `DISK_NEW`, `DISK_WRONG`).
  - **No write-intent bitmap:** Unclean shutdown leaves only a single global
    unclean flag (`sbClean == 0`), forcing a full-array parity check
    (`nmdctl check`) on next boot.
- **Procfs status (`/proc/nmdstat`) and `nmdctl status --output json`:**
  - `/proc/nmdstat` exposes line-oriented `key=value` pairs:
    `mdState` (`STARTED`, `STOPPED`, `NEW_ARRAY`), `mdNumDisks`, `mdResync`,
    `mdResyncPos`, `sbName`, `sbVersion`, `sbClean`, `sbSynced`, plus per-slot
    indexed keys `rdevName.<slot>`, `rdevStatus.<slot>`, `rdevSize.<slot>`,
    `rdevOffset.<slot>`, `rdevModel.<slot>`, `rdevSerial.<slot>`.
  - `nmdctl status --output json` emits a structured JSON view of array state,
    sync progress, and per-slot `{slot, role, device, nmd_device, status,
    size, id, fs_type, mountpoint}`.

### 2.4 Verification status ledger (gate before Phase 2 R/W)

Upstream Unraid does not publish a formal ABI specification for `super.dat` or
`md_unraid`'s `dptr` assembly. Every detail below is tagged by verification
status so implementation does not rely on unverified assumptions:

| Item | Status | Action required before R/W enablement |
|---|---|---|
| P parity = bitwise XOR across active data partitions | **Verified** | Already identical to `Coder::Xor`; confirm via Phase 1 VM round-trip. |
| GF(2⁸) polynomial `0x11d` (`x^8+x^4+x^3+x^2+1`), $g = \text{0x02}$ | **Verified** (`lib/raid6/int.uc`) | Cross-check in Phase 2 golden vector test. |
| Slot-to-exponent $e(\text{slot}) = \text{slot} - 1$ for slots `1..=28` | **High-confidence; MUST byte-vector verify** | Generate golden P+Q vectors from real `md_nonraid` + `nonraid6_pq` in VM for `{slot 1}`, `{slot 2}`, and sparse `{1, 3, 28}` to rule out $e(s) = s$ or reversed `dptr` order (§7.2). |
| Exact `super.dat` v2.9.x binary struct field offsets & `sb_csum` algorithm | **Requires direct header/binary verification** | Inspect `qvr/nonraid`'s `md_nonraid` C header (`md_p.h` / `md_unraid.h`) directly when implementing `--super`; gate `--super` behind golden `nonraid.dat` fixture tests. `--from-nmdctl` and `--slot` have zero dependence on binary struct offsets. |
| `rdevSize` unit in `/proc/nmdstat` vs `super.dat` (1 KiB blocks vs 512 B sectors) | **Requires direct verification** | Verify against live `nmdctl` + `/proc/nmdstat` output on loopback devices; always cross-check declared size against `BLKGETSIZE64` of the bound partition/window before accepting import. |
| `mdcmd` / `nmdctl` exact JSON schema keys for `nmdctl status --output json` | **Requires direct verification** | Pin fixture tests against the target `nmdctl` version; support raw `/proc/nmdstat` `key=value` parsing as the kernel-stable fallback. |

---

## 3. Zero-touch architecture and lossless rollback (`MetadataMode::OffArray`)

`nonraid-compat` pools run **strictly** in Doc 1's `MetadataMode::OffArray`.

### 3.1 Why `OffArray` is mandatory

- **Data disks:** Zero bytes of ferraid metadata (same as native Doc 1).
- **Parity disks:** Putting Doc 1's `MetadataMode::ParityMeta` GPT Partition 2
  on an existing NonRAID parity disk would either overwrite the tail 16 MiB of
  valid P/Q parity (breaking rollback and shrinking parity below equal-sized
  data disks) or fail on sector-64 disks (which only have 15 KiB of head slack).
- **Zero-touch invariant:** In `MetadataMode::OffArray`, ferraid opens member
  devices and wraps every data and parity disk in a `WindowedDev` covering
  exactly `[io_offset, io_offset + usable_bytes)`. No code path ever reads or
  writes outside that window on any array disk:
  - Primary GPT (`LBA 0..33`) and Backup GPT (last 33 LBAs) are untouched.
  - On Partition 1 binding (`io_offset = 0`), ferraid opens `/dev/sdX1` (or
    `PARTUUID`) directly, so the kernel enforces partition boundaries in
    addition to `WindowedDev`.

### 3.2 Host metadata layout and single-OS-disk resilience

All ferraid metadata for a `nonraid-compat` pool lives under the host state
directory defined in Doc 1:

```text
/var/lib/ferraid/pools/<pool_guid>/
├── config.json              # PosixHostConfigStore ConfigEnvelope (0640 root:ferraid-mon)
├── config.tentative.json    # Transient 2PC prepare file (unlinked on commit)
├── intent_p0.img            # SVP IntentLog for slot 0 (P) — ~16 KiB..1 MiB sparse/fixed file
└── intent_p1.img            # SVP IntentLog for slot 29 (Q), if P=2
```

(Operators may override the base directory via `--meta-dir /path` to place
intent logs on a dedicated mirrored SSD or persistent volume.)

**Single non-redundant OS disk resilience (inherited from Doc 1):**

1. **Losing `intent_p{0,1}.img` loses zero user data.** On next start, missing
   or corrupt off-array intent files recreate ALL-DIRTY, triggering a full
   parity recompute (equivalent to NonRAID's unclean parity check).
2. **Live `EIO` on `intent_p*.img` never fails a healthy parity HDD.** In
   `OffArray` mode, `ParityDiskManager` separates the metadata device error
   boundary from the parity payload device: a fatal `EIO` on `intent_p*.img`
   latches `intent_degraded = true` (surfaced loudly in `ferraid status` and
   `ArrayEvent`), keeps the parity HDD `Healthy`, and forces a full recovery on
   next boot instead of falsely ejecting a healthy HDD.
3. **Config durability for `P >= 2` (`config.json` mirroring):** Losing the sole
   `config.json` on a `P = 2` `NonraidPq` array loses the fixed slot map
   (though data disks remain 100% intact plain filesystems, and slots can be
   re-imported from a saved `nonraid.dat` or verified by `nonraid verify`).
   Operators on a single non-redundant OS disk SHOULD configure Doc 1's
   multi-target `HostConfigStore` mirrors (`--config-mirror /boot/ferraid/` or
   an opt-in `.ferraid-config.json` copy on mounted data filesystems / USB
   flash). When `MetadataMode::OffArray` + `P >= 2` has only 1 config target,
   `ferraid status` emits a non-fatal warning (exit code `0`, advisory line).

### 3.3 Operational upgrade over `qvr/nonraid`

| Property | `qvr/nonraid` (`md_nonraid`) | Ferraid `nonraid-compat` (`OffArray`) |
|---|---|---|
| On-disk data/parity format | Plain Partition 1 + raw P/Q | **Bit-for-bit identical** |
| Unclean shutdown recovery | Global `sbClean` -> full-array parity check (hours/days) | Per-region `IntentLog` -> recompute dirty 1 GiB regions only (seconds) |
| Daemon crash with mounted FS | Kernel driver (no userspace crash) | `UBLK_F_USER_RECOVERY` via `systemd` (`ferraid@<pool>.service`, Doc 2) |
| Telemetry & CLI | `/proc/nmdstat` + `nmdctl` | Live latency histograms, per-disk IOPS/BW, JSON/NDJSON events, Prometheus, WebUI |
| Rollback to `qvr/nonraid` | N/A | **100% lossless** after clean `ferraid down` (§6.3) |

---

## 4. Parity math and sparse fixed slots (`ParityScheme::NonraidPq`)

### 4.1 Finite field $\text{GF}(2^8)$ specification

All Q-syndrome operations operate byte-wise in $\text{GF}(2^8) \cong
\text{GF}(2)[x] / (p(x))$ with:

- **Primitive polynomial:** $p(x) = x^8 + x^4 + x^3 + x^2 + 1$ (`0x11d`; low-byte
  reduction mask `GF_POLY = 0x1d`).
- **Primitive generator:** $g = x = \text{0x02}$ (order $255$; $g^{255} = 1$).
- **Addition / subtraction:** $a + b = a - b = a \oplus b$.
- **Multiplication by $g$ (`xtime`):**
  ```rust
  const fn gf_xtime(x: u8) -> u8 {
      let shifted = x << 1;
      if (x & 0x80) != 0 { shifted ^ 0x1d } else { shifted }
  }
  ```
- **Compile-time tables (`const` generated in `parity.rs`, zero runtime init):**
  - `GF_EXP: [u8; 510]` — `GF_EXP[e] = g^(e mod 255)` (doubled to 510 entries so
    `GF_EXP[log_a + log_b]` needs no modulo; `GF_EXP[0] = 0x01`,
    `GF_EXP[1] = 0x02`, `GF_EXP[7] = 0x80`, `GF_EXP[8] = 0x1d`,
    `GF_EXP[254] = 0x8e`, `gf_xtime(0x8e) == 0x01`).
  - `GF_LOG: [u8; 256]` — `GF_LOG[GF_EXP[e]] = e` for $e \in 0..255$ (`GF_LOG[0]`
    unused; zero operands short-circuit to `0`).
  - `GF_INV: [u8; 256]` — `GF_INV[0] = 0`, `GF_INV[x] = GF_EXP[255 - GF_LOG[x]]`.
  - **Nibble-split multiplication tables (8 KiB total, L1d-resident):**
    `GF_MUL_LO: [[u8; 16]; 256]` where `GF_MUL_LO[c][n] = gf_mul(c, n)` and
    `GF_MUL_HI: [[u8; 16]; 256]` where `GF_MUL_HI[c][n] = gf_mul(c, n << 4)`.
    For any constant coefficient $c$ and input byte $x$:
    $$c \cdot x = \text{GF\_MUL\_LO}[c][x \mathbin{\&} \text{0x0f}] \oplus \text{GF\_MUL\_HI}[c][x \gg 4]$$

### 4.2 Slot-to-exponent mapping and codeword equations

Let the array's active data members occupy distinct fixed NonRAID slots
$s_0, s_1, \dots, s_{N-1} \in \{1, 2, \dots, 28\}$ ($1 \le N \le 28$). Each
dense data index $i \in 0..N$ carries fixed exponent:

$$e_i = e(s_i) = s_i - 1 \in \{0, 1, \dots, 27\}, \qquad c_i = g^{e_i} = \text{GF\_EXP}[e_i]$$

Because slots are distinct and $e_i \in 0..28 \subset 0..255$, all coefficients
$c_i$ are nonzero and pairwise distinct ($c_a \oplus c_b \neq 0$ for all
$a \neq b$).

#### Full-stripe `encode`

For every byte offset $x \in 0..\text{shard\_len}$:

$$P[x] = \bigoplus_{i=0}^{N-1} D_i[x]$$
$$Q[x] = \bigoplus_{i=0}^{N-1} c_i \cdot D_i[x] = \bigoplus_{i=0}^{N-1} g^{s_i - 1} \cdot D_i[x]$$

Empty slots $s \notin \{s_0, \dots, s_{N-1}\}$ and past-EOF bytes of shorter
data disks contribute $0$ ($0 \oplus 0 = 0$ and $g^{s-1} \cdot 0 = 0$).

Note on algorithm choice: unlike Linux `lib/raid6`'s Horner loop over all 28
slots (which pays 28 iterations even when only slots `{1, 28}` are populated),
accumulating `xor_mul_into(q, d_i, c_i)` over the $N$ **active** shards touches
only the $N$ populated disks and is strictly $O(N)$ regardless of slot sparsity.

#### Sparse RMW `encode_delta`

For a write to dense data member `data_index = i` (slot $s_i$, coefficient
$c_i = g^{s_i - 1}$), given $\Delta D = D_i^{\text{old}} \oplus D_i^{\text{new}}$:

$$\Delta P[x] = \Delta D[x]$$
$$\Delta Q[x] = c_i \cdot \Delta D[x]$$

Then $P^{\text{new}} = P^{\text{old}} \oplus \Delta P$ and
$Q^{\text{new}} = Q^{\text{old}} \oplus \Delta Q$. Cost: **zero** reads of
other data disks and **one** constant-coefficient GF-multiply pass over `delta`
(strictly $O(1)$ in $N$, faster than `RsCoder::encode_delta`'s $O(N)$
zero-padded pass).

### 4.3 All 7 single- and dual-erasure `reconstruct` cases

Let $S = \{0, \dots, N-1\}$ be the dense data indices and $S_{\text{ok}} \subseteq S$
the surviving data shards. Define the partial syndromes over surviving data:

$$P_{\text{part}}[x] = \bigoplus_{i \in S_{\text{ok}}} D_i[x], \qquad Q_{\text{part}}[x] = \bigoplus_{i \in S_{\text{ok}}} c_i \cdot D_i[x]$$

For a `P = 2` (`[P, Q]`) array, `reconstruct` handles `0` erasures as a no-op
and all 7 non-empty erasure subsets of size $\le 2$ exactly:

| # | Missing set | Required survivors | Exact byte-wise recovery equations |
|---|---|---|---|
| 1 | `{P}` | all $D_i$ | $P = P_{\text{part}}$ |
| 2 | `{Q}` | all $D_i$ | $Q = Q_{\text{part}}$ |
| 3 | `{P, Q}` | all $D_i$ | $P = P_{\text{part}},\;\; Q = Q_{\text{part}}$ |
| 4 | `{D_a}` | $D_{S \setminus \{a\}}, P$ | $D_a = P \oplus P_{\text{part}}$ (pure XOR; Q unused) |
| 5 | `{D_a, Q}` | $D_{S \setminus \{a\}}, P$ | $D_a = P \oplus P_{\text{part}};\;\; Q = Q_{\text{part}} \oplus c_a \cdot D_a$ |
| 6 | `{D_a, P}` | $D_{S \setminus \{a\}}, Q$ | $D_a = c_a^{-1} \cdot (Q \oplus Q_{\text{part}});\;\; P = P_{\text{part}} \oplus D_a$ |
| 7 | `{D_a, D_b}` ($a \neq b$) | $D_{S \setminus \{a,b\}}, P, Q$ | See 2×2 Vandermonde solve below |

**Case 7 (`{D_a, D_b}` dual data erasure):**

1. Compute syndrome residuals over the surviving data set $S_{\text{ok}} = S \setminus \{a, b\}$:
   $$P_\Delta = P \oplus P_{\text{part}} = D_a \oplus D_b$$
   $$Q_\Delta = Q \oplus Q_{\text{part}} = c_a \cdot D_a \oplus c_b \cdot D_b$$
2. Precompute two scalar field constants **once per call** (valid for any
   $a \neq b$, no ordering requirement since $c_a \oplus c_b \neq 0$):
   $$\text{inv} = \text{GF\_INV}[c_a \oplus c_b], \qquad A = \text{gf\_mul}(c_b, \text{inv}), \qquad B = \text{inv}$$
3. Recover both missing shards in one linear pass:
   $$D_a[x] = A \cdot P_\Delta[x] \oplus B \cdot Q_\Delta[x]$$
   $$D_b[x] = P_\Delta[x] \oplus D_a[x]$$

*Algebraic check:*
- $D_a \oplus D_b = D_a \oplus (P_\Delta \oplus D_a) = P_\Delta = D_a^{\text{true}} \oplus D_b^{\text{true}}$.
- $c_a D_a \oplus c_b D_b = (c_a \oplus c_b) D_a \oplus c_b P_\Delta = (c_a \oplus c_b)\bigl((c_a \oplus c_b)^{-1}(c_b P_\Delta \oplus Q_\Delta)\bigr) \oplus c_b P_\Delta = Q_\Delta$.

**Q-only Unraid arrays (`[Q]` without slot 0):** Unraid allows assigning only
Parity 2 (slot 29) with slot 0 empty. `NonraidPqCoder` handles this cleanly
with zero extra machinery: `encode` computes $Q$, `encode_delta` computes
$\Delta Q = c_i \cdot \Delta D$, and single-erasure `reconstruct` handles `{Q}`
via Case 2 and `{D_a}` via the first half of Case 6
($D_a = c_a^{-1} \cdot (Q \oplus Q_{\text{part}})$).

### 4.4 Rust types and static dispatch (`crates/ferraid-common`)

Zero `dyn Trait` — `Coder` remains a closed static enum inside `ParityCode`,
and `ArrayMeta` / `MemberMeta` carry the scheme and fixed slot numbers
(matching Doc 1's `MemberMeta` v2):

```rust
/// Parity coding scheme recorded in `ArrayMeta` (`crates/ferraid-common/src/meta.rs`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ParityScheme {
    /// Ferraid native: XOR for P=1, reed-solomon-simd GF(2^16) for P>=2.
    #[default]
    Native,
    /// qvr/nonraid & Unraid compatible: XOR for P (slot 0), GF(2^8) 0x11d for Q (slot 29),
    /// keyed by fixed sparse MemberMeta.slot in 1..=28.
    NonraidPq,
}

/// Which NonRAID parity function a parity shard implements (`parity.rs`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NonraidParityKind {
    /// NonRAID slot 0: bitwise XOR.
    P,
    /// NonRAID slot 29: GF(2^8) 0x11d Vandermonde syndrome, e(slot) = slot - 1.
    Q,
}

/// Maximum data slot number in Unraid / qvr/nonraid (`1..=28`).
pub const NONRAID_MAX_DATA_SLOT: u8 = 28;
pub const NONRAID_SLOT_P: u32 = 0;
pub const NONRAID_SLOT_Q: u32 = 29;

/// Parameters constructing a `NonraidPq` coder (`parity.rs`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NonraidPqSpec {
    /// Fixed NonRAID data slot (`1..=28`, strictly unique) for each dense `Data(i)`.
    pub data_slots: Vec<u8>,
    /// Parity role(s) for dense `Parity(j)`: `[P]`, `[Q]`, or `[P, Q]`.
    pub parity_kinds: Vec<NonraidParityKind>,
}
```

Inside `crates/ferraid-common/src/parity.rs`:

```rust
enum Coder {
    Xor,
    Rs(Box<RsCoder>),
    NonraidPq(Box<NonraidPqCoder>),
}

struct NonraidPqCoder {
    /// Precomputed GF(2^8) coefficients c_i = GF_EXP[slot_i - 1], indexed by dense Data(i).
    coeffs: Vec<u8>,
    /// Inverse coefficients c_i^{-1} = GF_INV[coeffs[i]], indexed by dense Data(i).
    inv_coeffs: Vec<u8>,
    /// Dense Parity(j) -> NonraidParityKind (`[P]`, `[Q]`, or `[P, Q]`).
    parity_kinds: [Option<NonraidParityKind>; 2],
    num_parity: usize,
    /// Reusable granule-sized scratch for Case 6/7 partial syndromes (never allocated on hot RMW).
    p_scratch: Vec<u8>,
    q_scratch: Vec<u8>,
}
```

**Constructor & validation contract:**

- `ParityCode::new(num_data, num_parity)` continues to construct `ParityScheme::Native`
  (unchanged for all existing callers and tests).
- `ParityCode::new_nonraid(spec: &NonraidPqSpec) -> Result<Self, ParityError>`:
  - Rejects `data_slots.is_empty()` (`NoDataDisks`), `data_slots.len() > 28`
    (`UnsupportedShardCount`), any slot outside `1..=28` or duplicate slot
    (new `ParityError::InvalidNonraidSlot { slot: u8 }` / `DuplicateNonraidSlot { slot: u8 }`).
  - Rejects invalid `parity_kinds` (must be `[P]`, `[Q]`, or `[P, Q]`).
  - When `parity_kinds == [P]`, dispatches directly to `Coder::Xor` (so `is_xor()`
    remains `true`, preserving `ArrayCore::write`'s zero-copy XOR fast path!).
  - When `parity_kinds` contains `Q`, constructs `Coder::NonraidPq`.
- **`ArrayMeta::validate()` rules for `ParityScheme::NonraidPq`:**
  - Every `MemberRole::Data` member MUST have `slot: Some(1..=28)`, pairwise distinct.
  - Every `MemberRole::Parity` member MUST have `slot: Some(0)` (P) or
    `slot: Some(29)` (Q), pairwise distinct; if both are present, slot `0` MUST
    precede slot `29` in `members` (canonical `Parity(0) = P, Parity(1) = Q`).
  - `MetadataMode::OffArray` is required for rollback-safe `nonraid-compat`
    imports (though `NonraidPq` itself is mathematically orthogonal to
    `MetadataMode` and remains valid if an operator converts only metadata to
    `ParityMeta`, §6.5); `ParityScheme::Native` requires every
    `member.slot == None`.
- **Shard-length rule:** `NonraidPq` operates byte-wise over $\text{GF}(2^8)$,
  so mathematically any non-zero length is valid. `ParityCode::validate_shard_len`
  still requires `len > 0 && len.is_multiple_of(2)` uniformly (all block IOs
  are multiples of `io_align >= 512`, hence always even).

### 4.5 SIMD acceleration path

The hot kernels are two tiny slice primitives:
- `gf_mul_slice(dst: &mut [u8], src: &[u8], coeff: u8)` — `dst[k] = coeff * src[k]`
- `gf_mul_xor_into(dst: &mut [u8], src: &[u8], coeff: u8)` — `dst[k] ^= coeff * src[k]`

Implementation tiers (all sharing one compile-time `GF_MUL_LO`/`GF_MUL_HI` table):

1. **Portable baseline (ships first in Phase 2, zero `unsafe`):**
   Processes 8-byte chunks via `GF_MUL_LO[coeff]` / `GF_MUL_HI[coeff]` (two
   16-byte tables per coefficient = 32 bytes in L1 cache / registers) with a
   fast path when `coeff == 1` (`copy_from_slice` / `xor_into`, hitting Disk 1
   every time!) and `coeff == 0` (no-op / zero).
2. **`x86_64` SIMD (`#[target_feature]`, runtime `is_x86_feature_detected!`):**
   - **SSSE3 / AVX2 (`pshufb`):** Load `lo_tbl` and `hi_tbl` (16 bytes each,
     broadcast to 256 bits on AVX2) once outside the loop; split each 16/32-byte
     vector with `and 0x0f` and `srli_epi16(4) & 0x0f`; two `pshufb` + one `xor`
     processes **32 bytes per 3 instructions** (~15–30 GB/s per core, far above
     HDD/NVMe parity write bandwidth).
   - **AVX-512 + GFNI (`vgf2p8mulb`):** Single-instruction native GF(2⁸)
     multiply — *caveat*: Intel GFNI `vgf2p8mulb` hardcodes the AES polynomial
     `0x11b`, NOT `0x11d`! For `0x11d`, use `vgf2p8affineqb` with the
     precomputed $8 \times 8$ bit-matrix for multiplication by `coeff` modulo
     `0x11d` (1 matrix byte-quadword per coefficient, 1 instruction per 64 bytes).
3. **`aarch64` NEON (`vqtbl1q_u8`):** Identical 4-bit nibble-split algorithm
   using NEON table lookup (`vqtbl1q_u8`) — 16 bytes per 3 instructions, no
   special ISA extension needed beyond baseline ARMv8-A.

All SIMD kernels must pass bit-for-bit equality against the portable kernel and
the independent scalar Vandermonde oracle across all 256 coefficients and
unaligned/partial tail lengths.

---

## 5. Partial final granule and partition window binding

### 5.1 Lifting the 64 KiB `granule_size` parity-length floor

Today (`master` @ `a3ddeca`), `ArrayLayout::required_parity_len` rounds
`max(data_len)` **up to `granule_size` (64 KiB)** (`layout.rs`), and
`ArrayCore::new_with_optional_intents` enforces `parity.len_bytes() >=
align_up(max_data_len, granule_size)`.

**Why this breaks NonRAID:** Two identical disks partitioned with
`sgdisk -o -a 8 -n 1:32K:0` have equal Partition 1 lengths that are aligned to
4 KiB (or 1 KiB), **not** 64 KiB. Whenever `part_len % 65536 != 0` (15 out of
16 disk models), ferraid currently rejects the equal-sized parity disk by up to
60 KiB.

**Fix (shared with Doc 1 — benefits both native equal-sized adoption and
`nonraid-compat`):**

1. **`crates/ferraid-common/src/layout.rs`:**
   Replace `required_parity_len`'s granule rounding with `io_align` rounding:
   ```rust
   /// Minimum parity-disk length required to protect data disks of the given
   /// lengths under parity device alignment `io_align` (power of two >= 512).
   pub fn required_parity_len(
       &self,
       data_lens: impl IntoIterator<Item = u64>,
       io_align: u64,
   ) -> u64 {
       let max = data_lens.into_iter().max().unwrap_or(0);
       align_up(max, io_align)
   }
   ```
   `granule_size` remains strictly the stripe-lock and background-sweep step
   unit — never a parity-length floor. Parity is bytewise; only the **final
   granule** `[last_gstart, parity_cover)` may have length `span < granule_size`
   (still guaranteed `span > 0`, `span % io_align == 0`, and `span % 2 == 0`).

2. **Exact audit of every `ArrayCore` site that must clamp the final granule:**

   | File & function | Current bug when `parity_cover % g != 0` | Required change |
   |---|---|---|
   | `array/mod.rs` (`new_with_optional_intents`) | `parity_cover = align_up(max_data_len, g)` | `let p_align = parity_devs.iter().map(|p| p.io_align() as u64).max().unwrap_or(BLOCK_ALIGN as u64);` `parity_cover = align_up(max_data_len, p_align);` |
   | `array/mod.rs` (`reconstruct_missing`) | Reads full `gsize` from every parity disk (`m.read_at(gstart, &mut buf)` -> `InvalidRange` on partial final granule) | Compute `span = (self.parity_cover - gstart).min(g) as usize`; allocate/resize `present_bufs` and `missing_bufs` to `span`; `read_zero_extended` reads/pads to `span`; pass `span` to `code.reconstruct(span, ...)` |
   | `array/mod.rs` (`degraded_read_locked`) | `to = end.min(gstart + g)` | Already safe because `end <= vdev.len() <= parity_cover`, so `to - gstart <= span` |
   | `array/recover.rs` (`recover_step` + `recover_gather_codeword`) | `shards`/`parity_out` stay fixed at `gsize`; `p.write_at(gstart, &parity_out[j])` writes past `parity_cover` -> `InvalidRange` | Per granule, compute `span = (rend - gstart).min(g) as usize` (where `rend = (rstart + region_size).min(self.parity_cover)`); call `buf.set_len(span)` on `shards` and `parity_out` before gather/encode/write |
   | `array/scrub.rs` (`scrub_step`) | `total = self.parity_cover / g` **silently skips the partial final granule!** And reads/writes full `gsize` | `total = self.parity_cover.div_ceil(g)`; per granule, `span = (self.parity_cover - gstart).min(g) as usize`; `set_len(span)` on `shards`, `stored_parity`, `parity_out` |
   | `array/rebuild.rs` (`replace_disk` + `rebuild_step_inner`) | `DiskRef::Parity(_) => self.parity_cover / g` **skips the partial final parity granule!** And `write_len = g` overflows `parity_cover` | `total = self.parity_cover.div_ceil(g)`; `write_len = (self.parity_cover - gstart).min(g) as usize` for `DiskRef::Parity(_)`, and `(target.len() - gstart).min(g) as usize` for `DiskRef::Data(_)` |
   | `array/mod.rs` (`write`) | Already reads/writes exact guest `[off, off + len)` | Already safe (`off + len <= disk.len() <= parity_cover` and `off, len` are `vdev_io_align`-aligned) |

   **Note on `AlignedBuf::set_len`:** `AlignedBuf` allocates capacity rounded up
   to `BLOCK_ALIGN` (4096) and exposes `set_len(span)` with zero reallocation,
   keeping backing addresses pinned for `io_uring`. Because `span % io_align == 0`,
   every `O_DIRECT` read/write of `span` bytes is valid.

### 5.2 1 KiB NonRAID `rdevSize` vs `io_align` (`512e` vs `4Kn`)

NonRAID records `rdevSize` in 1 KiB (1024-byte) blocks:

- **512-byte logical sector devices (`io_align = 512`, including 512e HDDs):**
  `1024 % 512 == 0`, so `usable_bytes = rdevSize * 1024` is **always**
  `io_align`-aligned. Zero adjustment needed.
- **4096-byte native sector devices (`io_align = 4096`, 4Kn):**
  On 4Kn drives, GPT partition boundaries and sizes are already multiples of
  4096 bytes, so `usable_bytes % 4096 == 0` naturally. If a crafted/migrated
  image has `usable_bytes % io_align != 0` (e.g. a 1 KiB-multiple file opened
  with `io_align = 4096`), `WindowedDev::new` rejects it with a clear diagnostic
  rather than silently truncating or over-reading past EOF.
- **Mixed `512e` + `4Kn` arrays:** `ArrayCore::vdev_io_align` already reports
  `max(data_align, max(parity_align))` (4096) to ublk. When a 4Kn parity disk
  protects a 512e data disk whose partition length is `4096k + 1024`,
  `parity_cover = align_up(max_data_len, 4096)` requires the 4Kn parity disk
  to be at least `4096(k + 1)` bytes (which is already true on any 4Kn disk of
  equal or larger size), and the final `3072` bytes of the data disk are
  zero-extended inside `read_zero_extended` (which clamps the actual read to
  `data_disk.len()` using the data disk's own `512`-byte alignment!).

### 5.3 Partition binding (`WindowedDev`) and offset-mismatch detection

Ferraid supports both NonRAID/Unraid binding styles via `MemberMeta.{io_offset, usable_bytes}`:

| Binding mode | Backing path stored/matched | `io_offset` | `usable_bytes` | When used |
|---|---|---|---|---|
| **Partition 1 (default, `qvr/nonraid`)** | `/dev/disk/by-partuuid/<uuid>` (`/dev/sdX1`) | `0` | `part_size_bytes` (validated `== rdevSize * 1024`) | `qvr/nonraid` (`nmdctl`), GPT-partitioned Unraid disks |
| **Whole-disk windowed (legacy Unraid)** | `/dev/disk/by-id/<id>` (`/dev/sdX`) | `rdevOffset * 512` (`32768` or `1048576`) | `rdevSize * 1024` | Raw whole-disk Unraid `mdcmd import` or MBR/custom-offset disks |

**Mandatory import-time offset & size validation:**

1. **Cross-check partition table vs `rdevOffset`:** When importing from
   `--super` or `--from-nmdctl`, inspect the disk's GPT/MBR Partition 1 start
   LBA and size:
   - If the source names a partition (`sdd1`, `rdevOffset = 0`), bind
     Partition 1 with `io_offset = 0` and verify
     `part_bytes >= rdevSize * 1024` (if `part_bytes > rdevSize * 1024` by
     `< 1024` bytes due to 1 KiB rounding, clamp `usable_bytes = rdevSize * 1024`
     provided it is `io_align`-aligned; if discrepancy is larger, warn and
     require `--use-partition-size` or reject).
   - If the source names a whole disk (`sdd`, `rdevOffset = 64` or `2048`),
     verify Partition 1 starts at `rdevOffset` sectors! Prefer binding
     Partition 1 (`io_offset = 0`, gaining kernel partition bounds + `PARTUUID`
     identity) whenever Partition 1's `[start, len)` matches `[rdevOffset*512,
     rdevSize*1024)` exactly; otherwise bind whole-disk `WindowedDev` with
     `io_offset = rdevOffset * 512`.
   - **Never guess between sector 64 and sector 2048:** If the disk's Partition
     1 starts at sector 2048 while `super.dat` claims `rdevOffset = 64` (or vice
     versa), refuse import immediately with an explicit offset-mismatch error.
2. **"Parity is not biggest" check:** Validate
   `parity.usable_bytes >= align_up(max(data.usable_bytes), parity.io_align)`
   for every parity slot. When this fails by exactly `992 KiB` (`(2048 - 64) *
   512`), print a dedicated hint diagnosing a sector-64 vs sector-2048
   partitioning mismatch.

---

## 6. Import, pre-flight verification, operational lifecycle, and conversion

All mutating verbs below follow Doc 2's unified two-step `ActionPlan -> Execute`
protocol (`--dry-run` / interactive summary + confirmation / `--yes`), exit
codes (`0` ok, `1` error, `2` needs attention, `3` busy/conflict), and Doc 1's
pre-flight device guards (`flock(LOCK_EX | LOCK_NB)`, `/proc/self/mountinfo`,
`/sys/block/.../holders`, and active `md_nonraid` check).

### 6.1 Three import paths (`ferraid nonraid import`)

```text
ferraid nonraid import <pool> --super <path>       [--meta-dir <dir>] [--dry-run | --yes]
ferraid nonraid import <pool> --from-nmdctl [path] [--meta-dir <dir>] [--dry-run | --yes]
ferraid nonraid import <pool> --slot 0=<dev> --slot 1=<dev> ... [--slot 29=<dev>]
                              [--offset-sectors <N>] [--meta-dir <dir>] [--dry-run | --yes]
```

| Path | Input parsed | Device resolution | When to use |
|---|---|---|---|
| **1. `--super <path>`** | Binary `/nonraid.dat` or `/boot/config/super.dat` (read-only) | Matches `rdevId` (`model_serial`) against `/dev/disk/by-id` + Partition 1; verifies magic, version, `sb_csum`, `rdevSize`, `rdevOffset`, disk state, `sbClean` | Migrating an Unraid flash drive or stopped NonRAID host |
| **2. `--from-nmdctl [path\|-]`** | `nmdctl status --output json` OR raw `/proc/nmdstat` text (reads live `/proc/nmdstat` if path omitted) | Maps `rdevName.<slot>` / `rdevModel`+`rdevSerial` -> `/dev/disk/by-partuuid` + `by-id` | Version-resilient path unaffected by Unraid `super.dat` struct revisions |
| **3. `--slot K=<dev>`** | Explicit CLI mapping (`0` = P, `1..=28` = Data, `29` = Q) | Opens specified partition (or whole disk with `--offset-sectors`) directly | Lost/corrupt `super.dat`, custom scripts, or VM tests |

**Import safety rules:**

- **Active `md_nonraid` guard:** Before creating config, check `/proc/nmdstat`
  (if present) and `/sys/block/*/holders` + `O_EXCL`. If `md_nonraid` currently
  holds *any* target member disk or reports `mdState=STARTED`, refuse with exit
  code `3` (`Busy`) and instruct the operator to run `nmdctl unmount && nmdctl stop`
  (and disable `nonraid.service`) first.
- **Member naming & identity:** Default member names match NonRAID conventions:
  `parity` (slot 0), `parity2` (slot 29), `disk1`..`disk28` (slots 1..28).
  Each member records Doc 1's `DataDiskIdentity` (`part_uuid`, `gpt_disk_guid`,
  `hw_ids`, read-only `fs_sig`, `dev_len_bytes`) so subsequent boots survive
  `/dev/sdX` renumbering and HBA swaps.
- **Handling `DISK_DSBL` / `DISK_INVALID` / missing slots on import:**
  - `DISK_OK` -> `MemberState::Ok`.
  - `DISK_DSBL` / `DISK_INVALID` / `DISK_NP_DSBL` -> imported as
    `MemberState::Failed` (allowing degraded recovery/rebuild under ferraid
    only if the operator explicitly confirms in the `ActionPlan`).
  - `DISK_NP` (unassigned empty slot) -> omitted from `ArrayMeta.members`
    (its slot index stays unused and preserved as a gap).
- **Initial intent log state:**
  - Writes `/var/lib/ferraid/pools/<pool_guid>/config.json` with
    `metadata_mode = OffArray`, `parity_scheme = NonraidPq`, and
    `nonraid_verify_state = Some(Unverified)`.
  - Creates `intent_p{0,1}.img`: initialized **clean** (`dirty = 0`,
    `clean_shutdown = true`) *only* when `--super`/`--from-nmdctl` explicitly
    reports `sbClean == 1` and all parity disks are `DISK_OK`; initialized
    **ALL-DIRTY** when `sbClean == 0`, when using explicit `--slot` (unknown
    clean state), or when `--mark-dirty` is passed.
  - **Zero writes to any array disk** during `import`.

### 6.2 Mandatory pre-flight read-only verification (`ferraid nonraid verify`)

Importing an array with a single wrong slot index (swapping `disk1` and `disk2`
on `P = 2`), a wrong partition offset (sector 64 vs 2048), or stale parity
would silently corrupt parity or produce garbage on the next degraded read if
mounted R/W blindly. Ferraid enforces a hard state-machine gate in `ArrayMeta`:

```rust
/// Recorded on `ArrayMeta` when `parity_scheme == ParityScheme::NonraidPq`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NonraidVerifyState {
    /// Freshly imported; R/W `ferraid up` is refused until verified.
    Unverified,
    /// Full 100% read-only parity verification passed with 0 mismatches.
    Verified,
    /// Operator explicitly bypassed verification (`--skip-verify`).
    Bypassed,
}
```

**Gate behavior:**

- While `nonraid_verify_state == Unverified`:
  - `ferraid up <pool> --read-only` is **allowed** (so the operator can mount
    data filesystems read-only and inspect files immediately).
  - `ferraid up <pool>` (R/W) is **refused** with exit code `2`
    (`NeedsAttention`), directing the operator to run `ferraid nonraid verify <pool>`
    (with `ferraid up <pool> --skip-verify` as the sole explicit emergency
    override, permanently recorded as `Bypassed` and warned in `ferraid status`).

**`ferraid nonraid verify <pool>` execution:**

```text
ferraid nonraid verify <pool> [--sample <N|pct%>] [--max-mismatches <K>] [--json]
```

- Opens **all** member disks strictly `O_RDONLY` (zero writes to data disks,
  parity disks, or intent logs — safe even on a suspect array).
- Sweeps `0..parity_cover.div_ceil(granule_size)` (respecting partial final
  granule clamping, §5.1) calling `ParityCode::verify(&data_shards, &parity_shards)`:
  - **Default (full 100% scan):** verifies every granule. If `mismatches == 0`:
    commits `nonraid_verify_state = Verified` to `HostConfigStore` and marks
    `intent_p{0,1}.img` clean (since 100% of stripes were just proven
    consistent!). Exit code `0`.
  - **`--sample <N|pct%>`:** deterministic fast check (first 64 granules + last
    64 granules + `N` evenly-spaced non-zero stripes) for quick offset/slot
    sanity checking during setup. **Does NOT flip `Unverified` -> `Verified`**
    (reports sample result and advises running the full pass).
- **Actionable mismatch diagnostics:** On mismatch, `verify` independently
  checks P (`xor_ok`) and Q (`q_ok`) for the granule and reports the diagnosis:
  - `P matches, Q mismatches` -> **Wrong data slot assignment** (data disks are
    present and offset-aligned, but two or more slots are permuted or shifted)
    or stale Parity 2.
  - `Both P and Q mismatch starting at granule 0` -> **Partition offset
    mismatch** (e.g. sector 64 vs sector 2048) or unsynced parity.
  - `Localized mismatches in a small range` -> Unclean shutdown drift; offer
    either `ferraid nonraid verify --mark-dirty` (which marks parity dirty so
    next `ferraid up` resyncs parity from data, **warning** that this modifies
    parity) or running `nmdctl check` first.

### 6.3 Clean rollback checklist (Ferraid -> `qvr/nonraid` / Unraid)

Rolling back a `nonraid-compat` pool to `qvr/nonraid` (or Unraid) requires zero
data conversion and zero disk re-partitioning:

1. **Unmount all data filesystems** mounted from
   `/dev/disk/by-ferraid/<pool>/*` (or `/dev/ublkbN`).
2. **Cleanly stop the pool:** `ferraid down <pool>`.
   - Refuses with exit `3` if any vdev is still mounted (Doc 2).
   - Runs `ArrayCore::settle()`: flushes all writable data and parity disks,
     verifies `parity_unsettled` is empty, clears all dirty bits in
     `intent_p{0,1}.img`, stamps `clean_shutdown = true`, tears down ublk
     devices, and releases all `flock` locks.
3. **Confirm clean state:** `ferraid status <pool>` must report `stopped`,
   `clean_shutdown = true`, `dirty_regions = 0`, `intent_degraded = false`, and
   all members `healthy`.
   - *If ferraid suffered a crash or transient parity write error before
     rollback:* bring the pool up once (`ferraid up <pool> --read-only` or
     normal `up` to finish `recover()`), then run `ferraid down <pool>` so
     parity on disk is 100% synced before handoff.
4. **Disable ferraid auto-start:** `systemctl disable ferraid@<pool>.service`
   (and optionally archive `/var/lib/ferraid/pools/<pool_guid>/`).
5. **Re-import into `qvr/nonraid` / Unraid:**
   - **If topology did not change under ferraid** (same disks in same slots)
     and the saved `/nonraid.dat` (`super.dat`) had `sbClean = 1`: re-enable
     `nonraid.service`, run `nmdctl import && nmdctl start && nmdctl mount`.
     Run a non-correcting `nmdctl check` to confirm `0` sync errors.
   - **If topology changed under ferraid** (disk replaced, added, or removed)
     or `/nonraid.dat` had `sbClean = 0`: ferraid never mutated `/nonraid.dat`,
     so the old file has stale serials/state. In `qvr/nonraid`, recreate the
     superblock with `nmdctl create` / `newconfig` preserving the exact slot
     assignments shown by `ferraid status <pool>` (or in Unraid, *Tools -> New
     Config -> Preserve assignments* + *"Parity is already valid"*), then run a
     non-correcting parity check to confirm `0` errors.

### 6.4 Sparse-slot zeroed-disk addition and removal

Because `ParityScheme::NonraidPq` binds each data disk to an explicit fixed
slot `1..=28` (and empty slots contribute implicit zeros), adding or removing a
zeroed disk preserves both P and Q with **zero parity resync**:

```text
ferraid disk add <pool> --slot <K> --zeroed [--zero-now] <dev>
ferraid disk remove <pool> <member> [--zeroed]
```

- **Adding a zeroed disk (`--slot K --zeroed`):**
  1. Pool must be stopped (acquires `pool.lock`; offline-only in Phase 1–2).
  2. Validates `K ∈ 1..=28` is currently unoccupied, `<dev>` passes Doc 1's
     pre-flight guards (not mounted, no holders, no foreign filesystem/anchor
     unless `--force`), and `usable_bytes <= min(parity.usable_bytes)`.
     If `<dev>` is a blank whole disk, optionally prepares a standard Partition 1
     (`sgdisk -o -a 8 -n 1:32K:0` or 1 MiB aligned, matching the pool's existing
     alignment so rollback remains seamless).
  3. **Zero guarantee (never trusted on faith):**
     - With `--zero-now`: writes all-zero buffers across `[io_offset, io_offset
       + usable_bytes)`, calls `flush()`, and verifies.
     - With `--zeroed` alone (e.g. a pre-cleared Unraid disk): streams a full
       read pass verifying every byte in `[io_offset, io_offset + usable_bytes)`
       is `0x00` (aborting immediately on the first non-zero byte; no `--assume-zeroed`
       footgun unless `--force-assume-zeroed` is explicitly given).
  4. Commits `MemberMeta { slot: Some(K), state: Ok, .. }` to `HostConfigStore`
     **without** marking `intent_p{0,1}.img` dirty. Because $P \oplus 0 = P$
     and $Q \oplus g^{K-1} \cdot 0 = Q$, parity remains 100% valid immediately.
- **Adding a pre-populated disk (`--slot K --adopt <dev>`):**
  - Records `slot: Some(K)`, marks `intent_p{0,1}.img` **ALL-DIRTY**, and
    commits `config.json`. Next `ferraid up` recomputes P and Q over all
    regions without touching the new disk's data.
- **Removing a data disk (`ferraid disk remove <pool> <member>`):**
  - Leaves the removed member's slot `K` **unoccupied** (a gap); higher slots
    keep their fixed slot numbers and Q exponents!
  - With `--zeroed`: verifies the member window is all-zero before removing,
    keeping parity clean (zero resync).
  - Without `--zeroed`: marks `intent_p{0,1}.img` **ALL-DIRTY** before
    committing the updated `config.json`, so next `ferraid up` recomputes P+Q
    over the remaining slots.

### 6.5 Explicit one-way conversion (`ferraid nonraid convert --to-native`)

Operators who no longer need rollback to `qvr/nonraid` can convert an offline
pool along two orthogonal axes:

```text
ferraid nonraid convert <pool> --to-native [--metadata parity-meta|keep-off-array]
                                           [--parity native|keep-nonraid-pq]
                                           [--dry-run | --yes]
```

| Conversion axis | What changes | Data disks touched? | Parity rewrite required? | Reversible? |
|---|---|---|---|---|
| **Metadata: `OffArray` -> `ParityMeta`** | Adds explicit GPT Partition 2 (`FERRAID_META_TYPE_GUID`, Doc 1) to parity disks (Anchor + A/B ConfigMirror + IntentLog) and migrates `config.json` + intent state | **No (0 bytes)** | Only if parity disk must be replaced/re-partitioned for 16 MiB tail; **none** if 1 MiB-aligned parity disk uses Doc 1's ~960 KiB head Partition 2 (`LBA 40..2047`) | **No** (writes GPT Partition 2 on parity disks) |
| **Parity: `NonraidPq` -> `Native`** | Drops fixed `slot` field (`slot = None`), switches `parity_scheme` to `Native` (enables `P >= 3` and `reed-solomon-simd` GF(2¹⁶)) | **No (0 bytes)** | **`P = 1`: None!** (XOR is identical.) **`P = 2`: Full parity resync** (marks all regions dirty; first `up` recomputes P+Q in GF(2¹⁶)) | **No** (`P = 2` overwrites GF(2⁸) Q with GF(2¹⁶) RS) |

**Crash-safety protocol for conversion:**

1. Pool must be stopped and `clean_shutdown == true` (refuse dirty/degraded
   pools unless repaired first).
2. Archive a timestamped snapshot `config.pre-convert.json` in the pool's host
   state directory (human-readable audit trail).
3. If converting `NonraidPq -> Native` with `P = 2`: format/mark the target
   intent log(s) **ALL-DIRTY** and flush **before** committing the new
   `ArrayMeta` (`parity_scheme = Native`) via 2PC.
   - Crash before 2PC commit -> old `OffArray` + `NonraidPq` config is intact
     and parity has not been modified.
   - Crash after 2PC commit -> next `ferraid up` sees `parity_scheme = Native`
     with ALL-DIRTY intent logs and deterministically builds native parity from
     untouched data disks. There is never a mixed GF(2⁸)/GF(2¹⁶) state.

---

## 7. Verification plan and phased rollout

### 7.1 Phased rollout

| Phase | Scope | Prerequisite | Deliverable |
|---|---|---|---|
| **Phase 1: `P = 1` XOR compat** | Partial final granule (`layout.rs`, `array/{mod,recover,scrub,rebuild}.rs`), `MemberMeta.slot` + `NonraidVerifyState`, `ferraid nonraid import` (`--from-nmdctl`, `--slot`, `--super`), read-only `ferraid nonraid verify`, zeroed-disk `--slot` add/remove | Doc 1 `MetadataMode::OffArray` + `HostConfigStore` | Full lossless adoption & rollback for all single-parity `qvr/nonraid` / Unraid arrays (reuses existing `Coder::Xor` unchanged) |
| **Phase 2: `P = 2` `NonraidPq` + Conversion** | `Coder::NonraidPq` (GF(2⁸) `0x11d` portable nibble-table + SIMD `pshufb`/NEON), Q-only support, `ferraid nonraid convert --to-native`, VM `md_nonraid` golden vectors, differential fuzzing, `canary-nonraid-q-coeff` | Phase 1 | Full lossless adoption, R/W operation, dual-erasure recovery, rollback, and one-way exit ramp for dual-parity `qvr/nonraid` / Unraid arrays |

### 7.2 Verification suite (gates before shipping)

1. **Independent Scalar Vandermonde GF(2⁸) Oracle (`ferraid-common` unit/proptest + `ferraid-sim`):**
   - Implement a tiny, deliberately naive reference oracle in test code:
     Russian-peasant shift-and-XOR multiply mod `0x11d` (no lookup tables) +
     generic $2 \times 2$ / $k \times k$ Gaussian elimination over $\text{GF}(2^8)$.
   - Property-test `ParityCode::new_nonraid` across:
     - All sparse slot subsets of `1..=28` (including single slot `{1}`, single
       slot `{28}`, maximally sparse `{1, 14, 28}`, and full 28-disk dense).
     - `[P]`, `[Q]`, and `[P, Q]` parity configurations.
     - Exact agreement on `encode`, linearity of `encode_delta` vs full
       re-encode, `verify` (clean + single-bit flip detection in data/P/Q), and
       all 7 erasure subsets (`{P}`, `{Q}`, `{P,Q}`, `{D_a}`, `{D_a,Q}`,
       `{D_a,P}`, `{D_a,D_b}`) across odd-sized even lengths (`512`, `1024`,
       `4096`, `61440`, `65536`).
     - SIMD kernels (`pshufb` / `GFNI` / NEON) asserted bit-for-bit identical
       to the portable kernel and scalar oracle on every coefficient `0..=255`.

2. **Deterministic Chaos Simulation (`crates/ferraid-sim`):**
   - Add `FuzzConfig::nonraid()` exercising `ParityScheme::NonraidPq` +
     `SimHostStore` (`OffArray`) with:
     - Sparse slots (e.g. `{1, 4, 19, 28}`), ragged partition sizes, and
       **non-64KiB-aligned** partition lengths (e.g. `128 KiB + 4 KiB`,
       `64 KiB + 512 B` on `512e`) where `parity_len == max_data_len`!
     - Full crash/power-cut/reordered-flush recovery, dual simultaneous failures
       (all 7 patterns), degraded reads, rebuilds of data and P/Q parity, scrub,
       `clear_idle`, zeroed-disk slot additions/removals, and off-array intent
       `EIO` (`intent_degraded` latch).
   - **Zero-touch byte-diff assertion:** Wrap `SimDev` disks containing a real
     synthetic GPT header + Partition 1 + Backup GPT in `WindowedDev`. Hash all
     bytes outside `[io_offset, io_offset + usable_bytes)` on every data and
     parity disk before and after a full R/W + crash + recovery + rebuild +
     scrub + `settle` run, asserting **0 changed bytes**.

3. **Real `qvr/nonraid` VM Golden Vectors and Bidirectional Conformance (`ferraid-test`):**
   - In the Linux VM with `md_nonraid` + `nonraid6_pq` + `nmdctl` installed
     over loopback images (partitioned via `sgdisk -o -a 8 -n 1:32K:0`):
     - **Vector generation (resolves §2.4 ledger):** Generate deterministic
       PRNG arrays for:
       1. `P = 1` (slots `{0, 1, 2, 5}`),
       2. `P = 2` single disk (`{0, 1, 29}` — confirms `P == Q == D_1`),
       3. `P = 2` single disk in slot 2 (`{0, 2, 29}` — confirms `Q == g^1 * D_2`),
       4. `P = 2` sparse ragged (`{0, 1, 3, 28, 29}`, non-64KiB-aligned lengths),
       5. Q-only (`{1, 3, 29}`),
       plus capture the corresponding `/nonraid.dat`, `/proc/nmdstat`, and
       `nmdctl status --output json` outputs as checked-in fixtures for host
       unit tests!
     - **Bidirectional round-trip test (root conformance):**
       1. Create & populate an XFS-on-loopback `P = 2` array under `md_nonraid`,
          run `nmdctl check` (0 errors), stop `md_nonraid`.
       2. Record SHA-256 of GPT Primary/Backup sectors on every loopback image.
       3. Run `ferraid nonraid import` -> `ferraid nonraid verify` (asserts 0
          mismatches across 100% of stripes) -> `ferraid up` -> mount XFS,
          write/modify files across multiple disks, verify degraded read with
          2 disks failed (`{D_1, D_3}`, `{D_1, P}`), then `ferraid down`.
       4. Assert GPT Primary/Backup SHA-256s are **unchanged** on all data and
          parity images.
       5. Re-import into `md_nonraid` (`nmdctl import && nmdctl start`) and run
          non-correcting `nmdctl check`: assert **0 sync errors** and intact XFS
          file checksums.

4. **Falsifiability Canary (`canary-nonraid-q-coeff`):**
   - Add a `#[cfg(feature = "canary-nonraid-q-coeff")]` Cargo feature in
     `ferraid-common` (integrated into `just fuzz-canaries`) that deliberately
     shifts `NonraidPqCoder`'s exponent from `slot - 1` to `slot`.
   - A dedicated release canary test MUST fail immediately under
     `canary-nonraid-q-coeff` (caught by both the `md_nonraid` golden vector
     check and the independent Vandermonde oracle) and pass without it — proving
     our Q-coefficient verification cannot silently go stale.
