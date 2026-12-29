# ferraid

> [!CAUTION]
> **Experimental software — do NOT use with production or irreplaceable data.**
> `ferraid` is a greenfield prototype under active development. On-disk metadata
> formats, CLI flags, and operational semantics may change incompatibly at any
> time, and the project has not been burn-in tested on production hardware. Use
> disposable test disks, virtual machines, or backed-up scratch data only.

`ferraid` is a Linux userspace parity RAID built on
[`ublk`](https://docs.kernel.org/block/ublk.html) and `io_uring` with one core
design twist: **your data disks stay plain, independently mountable disks**.
Each data disk (typically GPT Partition 1) is exposed 1:1 as its own block
device (`/dev/ublkbN`, symlinked at `/dev/disk/by-ferraid/<pool>/<member>`)
with **zero `ferraid` metadata inside the mounted area**. You format and mount
each disk with plain XFS or ext4; redundancy and array metadata live outside
the payload partition.

## Feature set

- **Plain data disks (1:1 `ublk` passthrough).** Mixed disk sizes and
  independent XFS/ext4 filesystems per disk. Pull a data disk out, plug it into
  another Linux machine, and mount its payload partition directly. Losing more
  disks than parity tolerates loses only *those* disks — every surviving disk
  remains a complete, intact filesystem.
- **Positional `GF(2^8)` parity (`P` / `Q` / `R`).** Up to 3 parity disks
  (`ferraid-parity`, `#![forbid(unsafe_code)]`), SIMD-accelerated via
  `fearless_simd` and differential-tested against Intel ISA-L C reference
  routines. Byte `X` on each parity disk is a Reed-Solomon codeword over byte
  `X` of every data disk, so any `P` whole-disk failures can be tolerated.
- **Write-intent logs (no parity write hole).** Each parity disk maintains a
  durable dirty-region bitmap — either in a dedicated `FERRAID_INTENT_TYPE_GUID`
  GPT partition on the parity disk or off-array at
  `<intent_dir>/<pool_guid>/intent_<member_id>.img` — so an unclean crash
  recomputes parity only for regions that had writes in flight.
- **Replicated A/B config metadata.** Pool membership and layout live in
  A/B `SealedPage` (XXH3-128) configuration pages written via 1-phase monotonic
  commit across GPT Partition 2 (`FERRAID_META_TYPE_GUID`) and the host config
  file (`<dir>/<pool_guid>/config.img`, default `/var/lib/ferraid/pools`,
  overridable via `--host-config-dir`), controlled by `ConfigPlacement`
  (`OnDisk` by default, or `Host` via `--host-only-config`).
- **Crash recovery & resumable background tasks.** Workers recover dirty
  regions before reattaching quiesced `ublk` devices (`UBLK_F_USER_RECOVERY`).
  Online rebuilds, parity syncs, and data-disk clears checkpoint progress
  off-array (`<intent_dir>/<pool_guid>/checkpoints.state`) so interrupted tasks
  resume safely across restarts.
- **Safe operator controls.** Mutating commands follow a stateless
  `PreviewPlan -> Execute` confirmation model (`--dry-run`, interactive TTY
  prompt, `--yes`, plus separated `--keep-existing-data`,
  `--allow-parity-invalidation`, `--force`, and `--confirm-pool` flags).
  Running pools enforce mount-aware shutdown, exclusive `O_DIRECT | O_EXCL` +
  `flock` device ownership, dual-socket auth (`admin.sock` for root mutations,
  read-only `mon.sock` for observability), `systemd` (`ferraid@.service`) +
  `udev` (`90-ferraid.rules`) integration, a live `ratatui` dashboard
  (`ferraid top`), and `--json` / `--plain` output.
- **Trust model (UNRAID-style).** **Data disks are always ground truth.**
  There are no content checksums: `scrub` detects parity mismatches and
  rewrites parity from data; it cannot determine *which* disk suffered silent
  bit-rot. Whole-disk failures are reconstructed exactly from survivors.

## Requirements, build & system integration

### Requirements

- **Linux 6.0+** with the `ublk_drv` kernel module and `io_uring` enabled.
- Root privileges for live device access, pool creation/administration, and
  running the daemon.
- For development: [Nix](https://nixos.org/) (`shell.nix`) and KVM (for the
  ephemeral nested-VM conformance tests).

### Build

Enter the pinned development shell (`rustc` `1.100.1`, `clippy`, `rustfmt`,
`cargo-bolero`, `cargo-llvm-cov`, `just`, `liburing`, `clang`, `python3`):

```sh
nix-shell
```

Build the workspace:

```sh
cargo build                  # full Linux workspace (debug) -> target/debug/ferraid
just build --release         # full workspace (release) -> target/release/ferraid
```

### Install

Use the unified POSIX installer [`install.sh`](install.sh) to install the
`ferraid` binary along with the systemd units, udev rule, `tmpfiles.d`, and
`sysusers.d` integration files:

```sh
# From a local checkout (builds release binary as your user, uses sudo only to install)
./install.sh

# Prebuilt GitHub Release tarball (downloads & verifies SHA256SUMS)
curl -fsSL https://raw.githubusercontent.com/garethgeorge/ferraid/master/install.sh | sh

# Build from source via 1-liner (git clone + cargo build --release)
curl -fsSL https://raw.githubusercontent.com/garethgeorge/ferraid/master/install.sh | sh -s -- --from-source

# Preview / stage into a directory without touching host paths or running reloads
./install.sh --dry-run --destdir /tmp/ferraid-stage

# Uninstall (preserves /var/lib/ferraid and /etc/default/ferraid)
./install.sh --uninstall
```

`just install`, `just uninstall`, and `just bundle` wrap `./install.sh` and
[`packaging/bundle.sh`](packaging/bundle.sh) (which builds the release tarball,
standalone `install.sh` copy, and `SHA256SUMS` under `target/dist/`).

- For non-root read-only monitoring (`ferraid status`, `events`, `top`), add
  your user to the `ferraid-mon` group created by `sysusers.d`:
  `sudo usermod -aG ferraid-mon $USER` (re-login to pick up group membership).

### Systemd, udev & default paths

Installable unit, udev, `tmpfiles.d`, and `sysusers.d` templates live in `packaging/`:

- [`packaging/systemd/ferraid@.service`](packaging/systemd/ferraid@.service) —
  runs `/usr/bin/ferraid serve %i` (where `%i` is the canonical 128-bit pool
  GUID: 32 hex chars or 36-char UUID) with `Type=notify`,
  `After=local-fs.target systemd-udev-settle.service`,
  `EnvironmentFile=-/etc/default/ferraid`, `WatchdogSec=30s`, and
  `KillMode=process`.
- [`packaging/systemd/ferraid-scrub@.service`](packaging/systemd/ferraid-scrub@.service)
  & [`ferraid-scrub@.timer`](packaging/systemd/ferraid-scrub@.timer) — monthly
  `ferraid scrub --verify-only %i` (loads `/etc/default/ferraid`; background
  I/O pacing runs inside `ferraid-coord`, not this CLI client).
- [`packaging/systemd/ferraid-notify.service`](packaging/systemd/ferraid-notify.service)
  & [`ferraid-notify.timer`](packaging/systemd/ferraid-notify.timer) — 5-minute
  health monitor executing `FERRAID_NOTIFY_CMD` (`/etc/default/ferraid`) on
  `ferraid status --all --plain` exit-code transitions with debounced
  `/run/ferraid/notify.state`.
- [`packaging/udev/90-ferraid.rules`](packaging/udev/90-ferraid.rules) — calls
  `/usr/bin/ferraid internal udev-link %k` to populate stable
  `/dev/disk/by-ferraid/<pool>/<member>` symlinks.
- [`packaging/tmpfiles.d/ferraid.conf`](packaging/tmpfiles.d/ferraid.conf) &
  [`packaging/sysusers.d/ferraid.conf`](packaging/sysusers.d/ferraid.conf) —
  declares `/run/ferraid`, `/var/lib/ferraid`, and the `ferraid-mon` system
  group for read-only `mon.sock` monitoring.

Default host directories:

- **Host config store:** `/var/lib/ferraid/pools/<pool_guid>/config.img`
  (override base with `$FERRAID_VAR_DIR` or pass `--host-config-dir <DIR>`).
- **Runtime state, locks & sockets:** `/run/ferraid/pools/<pool_guid>/`
  (`pool.lock`, `meta.json`, `ublk.json`, `admin.sock`, `mon.sock`; override
  with `--run-dir` or `$FERRAID_RUN_DIR`).
- **External write-intent logs & task checkpoints:**
  `<intent_dir>/<pool_guid>/intent_<member_id>.img` and `checkpoints.state`
  (defaults to the host config directory; override with `--intent-log-dir`).

---

## Operating ferraid

All operations go through the single `ferraid` binary.

### Conventions & safety model

- **Global flags** (accepted before or after any subcommand):
  - `--run-dir <DIR>` — override `/run/ferraid` (`$FERRAID_RUN_DIR`).
  - `--host-config-dir <DIR>` — override the host config directory
    (defaults to `$FERRAID_VAR_DIR/pools` or `/var/lib/ferraid/pools`).
  - `--scan-dir <DIR>` — repeatable additional directory scanned in union with
    `/sys/block` (merged with `:`-separated `FERRAID_SCAN_DIRS`; explicit
    missing/unreadable directories fail loudly, while `ferraid up` without
    `--foreground` refuses CLI `--scan-dir` and points to `FERRAID_SCAN_DIRS`
    in `/etc/default/ferraid` or `--foreground`).
  - `--json` — machine-readable JSON envelope (`"data"` holds the payload).
  - `--plain` — ASCII-only output with no ANSI escapes or Unicode glyphs.
  - `--color auto|always|never` — control ANSI colors.
- **Confirmation flow (`PreviewPlan -> Execute`):** Mutating verbs preview
  affected devices and required flags before changing anything. Pass
  `--dry-run` to inspect without modifying disks, confirm interactively on a
  TTY (`Proceed? [y/N]:`), or pass `--yes` for non-interactive scripts.
- **Member selectors:** Address pool members by deterministic label
  (`data-0`, `data-1`, `parity-0`, ...), an unambiguous `>= 8`-char hex
  PARTUUID prefix, or the exact recorded device path.
- **Pool selectors:** Daily pool commands take a pool name or unique
  `>= 4`-char hex GUID prefix (read-only/status commands auto-select when
  only one pool exists).
- **Exit codes:** `0` ok / healthy, `1` error, `2` attention needed (degraded,
  failed member, cancelled/interrupted job, or mismatch/read error), `3`
  conflict (mounted vdevs, stale plan, foreign pool, or locked pool).

---

### 1. Create a pool

Always pick **stable `/dev/disk/by-id/...` paths** (whole disks recommended;
kernel names like `/dev/sdX` can shift across boots):

```sh
lsblk -o NAME,SIZE,TYPE,MODEL,SERIAL,MOUNTPOINTS
ls -l /dev/disk/by-id/ | grep -v -- -part
```

- **Data disks** (`--data`, repeatable): order sets deterministic labels
  (`data-0`, `data-1`, ...). Sizes may differ freely.
- **Parity disks** (`--parity`, repeatable, up to 3): each parity disk must be
  at least as large as the **largest** data disk plus metadata overhead.

Preview and create a fresh pool:

```sh
# Preview without touching disks
ferraid pool create tank \
  --data   /dev/disk/by-id/ata-DATA_A \
  --data   /dev/disk/by-id/ata-DATA_B \
  --parity /dev/disk/by-id/ata-PARITY_0 \
  --dry-run

# Create (default on-disk Partition 2 + host config.img)
ferraid pool create tank \
  --data   /dev/disk/by-id/ata-DATA_A \
  --data   /dev/disk/by-id/ata-DATA_B \
  --parity /dev/disk/by-id/ata-PARITY_0
```

Common creation options:

- `--keep-existing-data` — adopt pre-populated GPT data disks strictly
  zero-touch (leaves the existing GPT and payload partition untouched;
  conflicts with `--force`).
- `--force` — overwrite existing foreign signatures on target disks (conflicts
  with `--keep-existing-data`).
- `--host-only-config` — store A/B `ConfigPage` slots only in the host
  `config.img` (no GPT Partition 2 replicas on disks).
- `--host-config-dir <DIR>` — override the host config directory.
- `--intent-log-dir <DIR>` — override directory for off-array
  `intent_<member_id>.img` files.
- `--region-size <BYTES>` — write-intent dirty-region unit (default 1 GiB).

All validation and host directory checks run before any GPT headers are
written, and initial parity sync is marked dirty so it builds on first `up`.

---

### 2. Bring a pool online, format/mount & stop

Start the pool via `systemd` (`ferraid@<guid>.service`), or in-process with
`--foreground` for development/containers:

```sh
ferraid up tank                  # via systemd template unit
ferraid up tank --foreground     # run directly in the current terminal
```

Useful runtime flags (shared by `up` and `serve`):

- `--allow-missing-disks` — bring the pool online even when one or more
  expected `MemberState::Ok` data or parity disks are missing (all missing
  members are listed on refusal; already-committed `Failed` members start
  held-failed without this flag).
- `--read-only` — serve strictly read-only (zero metadata or intent-log writes).
- `--intent-log-dir <DIR>` — override external write-intent directory.
- `--by-ferraid-dir <DIR>` — override `/dev/disk/by-ferraid` symlink base.
- `--intent-error-policy degrade-log|fail-writes` — behavior when an external
  `intent_*.img` hits `EIO`/`ENOSPC` (default `degrade-log`).

The **first** start performs the initial parity sync across every data disk.
Once online, format and mount each data vdev independently:

```sh
mkfs.xfs /dev/disk/by-ferraid/tank/data-0
mount /dev/disk/by-ferraid/tank/data-0 /mnt/data-0

mkfs.xfs /dev/disk/by-ferraid/tank/data-1
mount /dev/disk/by-ferraid/tank/data-1 /mnt/data-1
```

Because `ferraid@.service` orders `After=local-fs.target systemd-udev-settle.service`
(and loads optional environment overrides from `/etc/default/ferraid`), any
`/etc/fstab` entry for a ferraid vdev must include explicit systemd ordering
options so boot waits for the pool unit rather than racing `local-fs.target`:

```text
/dev/disk/by-ferraid/tank/data-0 /mnt/data-0 xfs defaults,x-systemd.requires=ferraid@<guid>.service,x-systemd.after=ferraid@<guid>.service,nofail 0 2
```

To stop cleanly, unmount guest filesystems first and run `down`:

```sh
umount /mnt/data-0 /mnt/data-1
ferraid down tank
```

`down` is mount- and holder-aware: it exits `3` if any vdev is still mounted
or has active stacked block holders (such as dm-crypt/LUKS, LVM, or md). Pass
`--force` to override mount/holder checks or clean up orphaned quiesced `ublk`
devices after a crash loop (still guarded by `pool.lock`).

---

### 3. Monitor status, live TUI, events & config

```sh
ferraid status tank                  # one-shot operator view (alias: st)
ferraid status tank --json           # structured JSON envelope
ferraid status tank --plain          # ASCII-only output for logs/scripts
ferraid status --all                 # summary across all local & discovered pools
                                     # (silently skips EACCES when unprivileged)

ferraid pool list                    # list local & discovered foreign pools
ferraid events tank --follow         # stream bounded event ring (also --since, --limit)
ferraid inspect-config <target>      # inspect A/B ConfigPage slots on a device,
                                     # partition, config.img, or pool name/GUID
                                     # (scans /sys/block + --scan-dir/FERRAID_SCAN_DIRS;
                                     # warns non-fatally if Ok members are missing)
```

Interactive full-screen dashboard (replaces the removed `status -w` flag):

```sh
ferraid top tank --interval 1        # interval 1..=60s (default 1)
```

Inside `ferraid top`:

- `Up`/`Down` or `j`/`k` — select member; `Enter` — open drill-down view.
- `1` / `2` / `3` — switch main views; `e` — toggle events; `Tab` — cycle pools.
- `s` — start scrub; `v` — start verify-only; `p` — pause/resume job;
  `c` — cancel job (action keys require `admin.sock` and prompt confirmation;
  `Enter` in the modal cancels).
- `q` / `Esc` — back or quit.

---

### 4. Scrub, verify & job control

```sh
ferraid scrub tank                # repair parity from data; watches until done
ferraid scrub tank --verify-only  # read-only parity check (does not write parity)
ferraid scrub tank --no-wait      # start in background and return immediately

ferraid pause  tank scrub         # also works for: verify, rebuild, clear
ferraid resume tank scrub
ferraid cancel tank scrub         # scrub, verify, rebuild (clear/sync-parity are pause/resume-only)
```

Scrub/verify/rebuild exit `0` only when clean; cancelled or interrupted jobs,
mismatches, and read errors exit `2`, and fatal failures exit `1`.

---

### 5. Disk failure, online replacement, reattach & crash recovery

When a member hits fatal runtime I/O errors, `ferraid` marks it `failed`,
drops its handle, and serves reads via parity reconstruction (writes to a
failed data vdev fail). You can also fail a member manually:

```sh
ferraid disk fail tank data-1
```

Replace a failed data or parity member **online** with a spare (rebuilds in the
background with periodic `checkpoints.state` checkpoints):

```sh
ferraid disk replace tank data-1 /dev/disk/by-id/ata-SPARE_1
# Add --force to overwrite foreign signatures, or --no-wait to detach early
```

If a temporarily disconnected/healed member comes back, rebuild it back onto
its own recorded device:

```sh
ferraid disk reattach tank data-1
```

If a disk is missing at boot time, bring the pool up degraded (or strictly
read-only for inspection):

```sh
ferraid up tank --allow-missing-disks
ferraid up tank --read-only
```

**After a crash or `kill -9`:** run `ferraid up tank` (or let systemd restart
`ferraid@<guid>.service`). The worker replays dirty regions from the
write-intent logs before reattaching quiesced `ublk` devices; data disks are
never modified by recovery.

---

### 6. Growing, shrinking & offline maintenance

Stop the pool first (`umount ... && ferraid down tank`) before running offline
structural commands (`disk add`, `disk remove`, `pool rename`, and `disk rebind`
require all expected `MemberState::Ok` members present — excluding any
removed/rebound target — and hard-refuse with reconnect / `ferraid disk fail` /
`ferraid disk replace` guidance when any are missing):

```sh
# Add one or more blank data disks (default: commits as `Clearing` with zero
# parity invalidation; next `ferraid up` brings existing vdevs online
# immediately, zeroes the new disk(s) + any expanded parity tail in parallel,
# and late-attaches `/dev/disk/by-ferraid/<pool>/data-N` on completion).
# Pass `--precleared` only if the disk is already all-zero, or `--force` to
# wipe detected foreign filesystems/partitions before online clearing.
ferraid disk add tank --data /dev/disk/by-id/ata-DATA_C

# Adopt a pre-populated GPT data disk into an existing pool (invalidates all
# existing parity until the next full resync; requires BOTH flags explicitly)
ferraid disk add tank --data /dev/disk/by-id/ata-DATA_POPULATED \
  --keep-existing-data --allow-parity-invalidation

# Upgrade parity redundancy (P -> P+Q -> P+Q+R): commits new parity as `Syncing`,
# leaves existing parities clean & healthy, and populates new parity disk(s)
# online in a single parallel data-read pass after `ferraid up`
ferraid disk add tank --parity /dev/disk/by-id/ata-PARITY_1

# Remove a parity member, a `Clearing` data member, or an already-failed member
# (cannot remove the last non-clearing data or last parity member; removing
# parity or a `Clearing` data member leaves surviving parity clean with zero
# resync; removing a failed data member triggers a full resync)
ferraid disk remove tank parity-1 --wipe-metadata

# Safely erase ferraid metadata from stopped member device(s)
ferraid disk wipe /dev/disk/by-id/ata-OLD_PARITY --confirm-pool tank
# Pass --force only if wiping devices from an unregistered/foreign pool

# Import a foreign pool discovered on another host
ferraid pool import tank
# Add --trust-existing-parity to keep existing parity epochs instead of resyncing

# Rename a stopped pool
ferraid pool rename tank archive

# Rebind an HBA-swapped or external member path/identity
ferraid disk rebind tank data-1 /dev/disk/by-id/ata-DATA_B_NEW

# Attempt offline ConfigMirror roll-forward repair (or adopt a chosen replica on conflict)
ferraid pool recover tank
ferraid pool recover tank --accept-replica host
```

To inspect a data disk standalone on any Linux machine, stop the pool (or fail
the member) and mount its payload partition:

```sh
mount -o ro /dev/disk/by-id/ata-DATA_A-part1 /mnt/inspect
```

---

### Command quick reference

| Command | Mode | Purpose |
|---|---|---|
| `ferraid pool create <pool> --data ... --parity ...` | offline | Create a new pool (`--host-only-config`, `--keep-existing-data`, `--force`) |
| `ferraid pool list` | offline / live | List local pools and any foreign pools discovered on disk |
| `ferraid pool import <pool_or_guid> [--allow-missing-disks]` | offline | Import a foreign pool onto this host (`--trust-existing-parity`) |
| `ferraid pool rename <pool> <new_name>` | offline | Rename a stopped pool |
| `ferraid pool recover <pool> [--allow-missing-disks] [--accept-replica <target>]` | offline | Repair lagging / forked `ConfigMirror` state |
| `ferraid up <pool> [--foreground]` | lifecycle | Start a pool via `ferraid@.service` or in-process (`--allow-missing-disks`) |
| `ferraid serve <pool_guid>` | daemon | Systemd template unit worker (canonical 32-hex / UUID GUID) |
| `ferraid down <pool> [--force]` | lifecycle | Mount- and holder-aware phased stop (exits `3` if mounted or held unless `--force`) |
| `ferraid status [pool] [--all]` | read-only | One-shot status snapshot (alias `st`; `--format prometheus` for OpenMetrics; exits `0`/`1`/`2`/`3`) |
| `ferraid top [pool] [--interval N]` | interactive | Live `ratatui` dashboard (graphs, latency, events, jobs) |
| `ferraid events [pool] [--follow]` | read-only | Show or tail the pool's bounded event ring |
| `ferraid scrub [pool] [--verify-only] [--no-wait]` | online | Scrub (rewrite parity from data) or read-only verify |
| `ferraid pause\|resume\|cancel <pool> <job>` | online | Control running `scrub`, `verify`, `rebuild`, or `clear` jobs (`clear` and `SyncParity` are pause/resume-only) |
| `ferraid disk fail <pool> <disk>` | online | Administratively fail a member (R/W continues via parity while covered; refused on `Clearing` disks) |
| `ferraid disk replace <pool> <old> <new_dev>` | online | Replace failed member with checkpointed background rebuild (preempts active `clear`) |
| `ferraid disk reattach <pool> <disk>` | online | Rebuild failed member onto its own recorded device |
| `ferraid disk add <pool> --data <dev>` | offline | Grow pool: defaults to zero-invalidation online parallel `Clearing` + `ublk` late-attach (`--precleared` skips zeroing; `--keep-existing-data --allow-parity-invalidation` adopts with full resync), or add online-synced parity (`--parity <dev>`, up to `P+Q+R`) |
| `ferraid disk remove <pool> <disk> [--wipe-metadata]` | offline | Remove a parity or `Clearing` data member (zero resync) or a failed data member (triggers full resync) |
| `ferraid disk wipe <dev>... --confirm-pool <pool>` | offline | Safely erase ferraid metadata from stopped member(s) |
| `ferraid disk rebind <pool> <disk> <dev>` | offline | Rebind a member identity in a stopped pool |
| `ferraid inspect-config <target>` | read-only | Inspect A/B `ConfigPage` slots on a file, device, partition, or pool |

---

## Known limitations & operational cautions

- **Completely experimental.** Do not store irreplaceable or production data
  on `ferraid` without full independent backups.
- **No silent-corruption / bit-rot attribution.** There are no per-block data
  checksums. Scrub detects parity mismatches and rewrites parity from data, so
  silently corrupted data is treated as truth.
- **Offline structural commit; online bulk I/O.** `ferraid disk add` and
  `ferraid disk remove` require the pool to be stopped for the fast metadata
  commit, while multi-hour zeroing (`disk add --data`, default online
  `Clearing`) and parity population (`disk add --parity`, online `SyncParity`)
  run online in the background after `ferraid up` with zero invalidation of
  existing parity and resumable `checkpoints.state` progress. `disk remove` of
  a parity or `Clearing` data disk also leaves surviving parity clean; only
  removing a failed data disk or adopting an existing disk via
  `disk add --data --keep-existing-data --allow-parity-invalidation` invalidates
  existing parity for a full resync.
- **Raw-disk mount / `zfs-import-cache` hazard.** **Never** mount, fsck, or
  auto-import raw backing disks directly while a pool is managed by `ferraid`
  — always access data exclusively through `/dev/ublkb*` or
  `/dev/disk/by-ferraid/<pool>/<member>`. Writes directly to a backing
  partition bypass parity and silently corrupt redundancy. If you run ZFS on
  top of `ferraid` vdevs, disable `zfs-import-cache.service` (or set
  `cachefile=none` on the zpool) so systemd boot scripts cannot auto-import
  the underlying raw partitions before `ferraid@.service` starts.
- **No discard/TRIM passthrough** on array `ublk` vdevs.
- **Removed parity disks retain ferraid metadata** until wiped via
  `--wipe-metadata` or `ferraid disk wipe`.
- **Host metadata directory.** If you store config replicas or external
  intent logs on host paths (`--host-only-config`, default external
  `intent_*.img`), back that directory up with standard backup tooling (or
  omit `--host-only-config` to keep on-disk GPT Partition 2 replicas alongside
  `config.img`).

---

## Development, testing & coverage

All development commands run inside `nix-shell` (`shell.nix`), except
`just coverage-full` which invokes `./nix/run-coverage.sh` from your host shell
(it enters `nix-shell` and boots `./nix/run-vm.sh` internally).

| Command | Tier | What it runs |
|---|---|---|
| `cargo test` | Inner loop (~44s warm) | Full Linux workspace fast tests (unit, matrix, contract, C-oracle, Bolero seed+PRNG replays, `prop_*`; skips `#[ignore]` soaks & VM tests) |
| `just test` (alias: `just ci`) | Tier 1 (~2.5–3m warm / ~3.4m cold `test-opt`) | `cargo fmt --check`, `clippy --all-targets -D warnings`, `just doc` (`RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps`), `cargo test --workspace`, plus `test-opt` `sim-smoke` (~29–41s), `sim_soak` (~78s), and `sim_pool_lifecycle` |
| `just parity-test` | Tier 1 | `ferraid-parity` SIMD kernels validated against Intel ISA-L C oracle |
| `just fuzz` | Tier 2a (Bolero) | All 14 Bolero byte targets via `./scripts/bolero.sh` (pure stable + ASan) |
| `just fuzz-list [--pkg <pkg>]` | Tier 2a (Bolero) | List discovered Bolero `fuzz_*` / `prop_*` targets and their `__fuzz__` dirs |
| `just fuzz-target` / `just fuzz-asan <target>` | Tier 2a (Bolero) | Run an individual Bolero target via `./scripts/bolero.sh` (pure stable, or ASan via `RUSTC_BOOTSTRAP=1` + `-Zsanitizer=address`) |
| `just fuzz-explore` / `just fuzz-explore-asan <target>` | Tier 2a (Bolero) | Timed multi-core exploration (defaults `--time 5m --jobs 4`) |
| `just fuzz-cov <target> [--html <dir>]` | Tier 2a (Bolero) | `opt-level = 0` LLVM coverage for grown + checked-in corpus (`--checked-in-only` for deterministic CI seeds only) |
| `just fuzz-minimize` / `just fuzz-minimize-asan <target> <crash> <name>` | Tier 2a (Bolero) | Minimize a crash directly into `__fuzz__/<target>/crashes/<name>` |
| `just fuzz-reduce` / `just fuzz-novel <target>` | Tier 2a (Bolero) | Merge working corpus (`target/fuzz-corpus/`) or extract strictly novel seeds (`target/fuzz-novel/`) without modifying checked-in seeds |
| `just sim` | Tier 2b (Sim) | Standard `ferraid-sim` sweep + parity 2000 + `sim_assemble` 150 + all 7 falsifiability canaries |
| `just sim-smoke` / `just sim-explore` / `just sim-deep` | Tier 2b (Sim) | Fast smoke, multi-core timed exploration (`--duration 10m --jobs 4`), or deep soak via `ferraid-sim` |
| `just sim-repro <seed>` / `just sim-canaries` | Tier 2b (Sim) | Bit-identical seed reproduction / 7 mutation canaries proving fuzzers catch injected write-hole & config monotonicity bugs |
| `just conformance` | Tier 3 (VM, root) | Core VM conformance suite (`tests/conformance`) in ephemeral NixOS KVM VM |
| `just conformance-faults` / `just conformance-soak` / `just conformance-all` | Tier 3 (VM, root) | Device-mapper fault/lifecycle suite (`tests/dm_faults`), live-traffic soak (`tests/dm_soak`), or all VM suites |
| `just coverage` | Coverage | Host workspace coverage (`opt-level = 0`, includes `sim_pool_lifecycle`, skips `sim_soak`) |
| `just coverage-full` | Coverage | Combined Host + Nested-VM LLVM coverage across all 6 production crates (`--include-soak` to include `dm_soak`) |

See [`AGENTS.md`](AGENTS.md) for hard coding rules (no `dyn Trait` on the hot
path, pure `ferraid-core`, centralized `ExclusiveBacking` / `InspectBacking`
opens, typed error chains, test naming rules, and crash-minimization workflow),
and [`docs/README.md`](docs/README.md) for the engineering knowledge base
(architecture, invariants, formats, contracts, reusable components, and testing
plan).

## Project layout

```text
ferraid/
├── Cargo.toml            # Linux workspace (9 crates; profiles: dev, release, fuzz, test-opt, fuzz-cov)
├── install.sh            # unified POSIX installer (local source, tarball, curl | sh release/source)
├── justfile              # build, install, bundle, CI, fuzz, sim, conformance & coverage recipes
├── shell.nix             # pinned Rust 1.100.1 + cargo-bolero + llvm-cov + liburing
├── AGENTS.md             # architecture rules, invariants, test taxonomy & crate map
├── docs/                 # as-built engineering knowledge base (see docs/README.md)
├── scripts/              # developer scripts (bolero.sh wrapper for Bolero / libFuzzer)
├── nix/                  # ephemeral NixOS VM (vm.nix, run-vm.sh, run-conformance.sh, run-coverage.sh)
├── packaging/            # bundle.sh, systemd units/timers, udev rule, tmpfiles.d & sysusers.d
└── crates/
    ├── ferraid-parity/   # safe GF(2^8) P/Q/R positional parity codec + ISA-L oracle & prop_* tests
    ├── ferraid-core/     # pure async RAID engine, SealedPage, ConfigMirror, IntentLog, sync/, test_seed
    ├── ferraid-proto/    # wire RPC protocol, ActionPlan, StatusInfo, telemetry histograms + prop_* tests
    ├── ferraid-datapath/ # ublk, io_uring, GPT, ExclusiveBacking, assembly, planner, coordinator
    ├── ferraid-control/  # PoolService, Unix IPC server/client, systemd, pool create/admin, sim_pool_lifecycle
    ├── ferraid-cli/      # `ferraid` binary, output/JSON envelope, render/prometheus, ratatui TUI
    ├── ferraid-sim/      # deterministic simulator (SimDev/SimExecutor), `ferraid-sim` CLI & 3 test bins (sim, sim_soak, sim_canaries)
    ├── ferraid-fuzz/     # pure Bolero 14-target byte-fuzz crate (zero [[bin]]) & checked-in seeds/dicts/crashes
    └── ferraid-test/     # root NixOS VM conformance harness & 4 test bins (conformance, dm_faults, dm_soak, qemu_hardware)
```
