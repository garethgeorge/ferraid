# ferraid

A Linux userspace parity RAID with a twist: **your data disks stay plain
disks**. ferraid exposes each data disk 1:1 as its own block device
(`/dev/ublkbN`, via the kernel's [ublk](https://docs.kernel.org/block/ublk.html)
interface) that you format and mount like any ordinary disk — ferraid writes
**zero metadata** to data disks. Redundancy lives elsewhere:

- **parity disks** (internal to the daemon) hold positional XOR/Reed-Solomon
  parity — the parity byte at offset X is a codeword over byte X of every
  data disk, so any P disks in the pool can fail without data loss;
- each parity disk also reserves a few MiB at its tail for a **write-intent
  log** (crash recovery with no parity write hole — an unclean shutdown
  never needs a full-disk scan). No other device or metadata file is needed.

What that buys you, compared to striped RAID:

- **Eject-and-mount-anywhere.** Pull a data disk, plug it into any Linux
  box, mount it. Its bytes are exactly what your filesystem wrote.
- **Independent filesystems per disk.** Disks can differ in size; each
  carries its own XFS/ext4. Losing more disks than parity tolerates loses
  only *those* disks' filesystems — every survivor is still complete.
- **Fast crash recovery.** The write-intent log means an unclean shutdown
  recomputes parity only for regions with writes in flight — minutes, not
  the hours-long full-parity check some systems need.

The trust model is deliberately simple (UNRAID-style): **data disks are
always ground truth**. Scrub detects stripe inconsistency (parity mismatch)
and repairs it by rewriting parity from data; it cannot tell *which* member
was silently corrupted, so a silently-corrupt data disk is adopted as truth.
Whole-disk failures (the common case) are fully covered: failed members are
reconstructed exactly from the survivors.

> **Status: experimental.** The full engine (parity, crash
> recovery, degraded reads, rebuild, scrub) is implemented and heavily
> tested — see [Testing](#running-the-tests) — but several operational
> features are still missing. Read
> [Operational cautions](#operational-cautions) before trusting it with
> data you care about, and
> [docs/06-footguns-and-future-work.md](docs/06-footguns-and-future-work.md)
> for the complete list.

Engineering documentation (architecture, on-disk formats, the simulation
framework) lives in [docs/](docs/README.md).

## Getting started

### Requirements

Running ferraid requires **Linux 6.0+** with the `ublk_drv` kernel module.
Development works on Linux (with Nix + KVM for ephemeral nested-VM conformance
testing) driven by [`just`](https://github.com/casey/just).

### Development shell (Nix)

Enter a reproducible development environment from the repository root with:

```sh
nix-shell
```

[`shell.nix`](shell.nix) provides:

- **Rust toolchain**: `rustc`, `cargo`, `clippy`, `rustfmt`, `rust-analyzer`, and `RUST_SRC_PATH`.
- **Linux / bindgen wiring**: `liburing`, `linuxHeaders`, `glibc.dev`, `clang`, `pkg-config`, `LIBCLANG_PATH`, and `BINDGEN_EXTRA_CLANG_ARGS` for Linux UAPI bindings.
- **Task & coverage tooling**: `just`, `python3`, `cargo-llvm-cov`, and version-matched `llvm-cov` / `llvm-profdata` (`rustc.llvmPackages.llvm`, exported as `LLVM_COV` and `LLVM_PROFDATA`).

### Ephemeral NixOS conformance VM

Root conformance tests (`ferraid-test`) run inside an ephemeral NixOS QEMU VM
(`nix/vm.nix`) backed by `/dev/kvm` with `ublk_drv`, `dm-flakey`, `dm-dust`,
`xfsprogs`, `e2fsprogs`, and `dmsetup` preloaded:

```sh
just conformance          # build locally & run conformance tests in ephemeral NixOS VM
just conformance-faults   # run device-mapper fault conformance tests (dm_*)
just vm-shell             # boot an interactive root shell in an ephemeral NixOS VM
```

The VM mounts the repository read-write at the same path and discards its disk
image on exit.

### Build

```sh
cargo build                  # host: core + simulator crates only
just build                   # whole workspace, incl. the daemon
just build --release
```

The daemon binary is `target/debug/ferraidd`.

## Using ferraid

All array operations go through `ferraidd` (run as root). There is **no
config file of any kind**: every member disk carries its own identity
(a write-once anchor page) plus a mirrored copy of the array's configuration
document in a small reserved region at its tail, so the array is
self-describing from the disks alone — `start`/`status` can find a pool by
scanning `/dev/disk/by-id` for its anchors. Data disks stay otherwise
metadata-free (only a small fixed tail reserve, no ferraid bytes in the
area you mount).

### 1. Pick your devices

A pool is **N data disks + P parity disks** — nothing else. Any
block device works as a member (a whole disk, a partition, or — mainly for
testing — a regular file).

First, find the disks and their *stable* identifiers:

```sh
lsblk -o NAME,SIZE,TYPE,MODEL,SERIAL,MOUNTPOINTS   # what's in the machine
ls -l /dev/disk/by-id/ | grep -v -- -part          # stable id -> /dev/sdX map
```

Always pass `/dev/disk/by-id/...` paths, never `/dev/sdX`: kernel names can
shuffle across boots. Unlike earlier designs, a mis-wired disk is no longer
silent — every member's anchor records which array and role it belongs to,
so an unexpected disk is rejected at assembly (or excluded, with a warning,
by a directory scan) instead of serving wrong bytes under a wrong name.

Choosing roles:

- **Data disks** — the disks whose contents you will mount. Each becomes its
  own independent vdev; sizes may differ freely. The member `name` (`d0`,
  `d1`, ...) is your handle for `status`/`fail`/`replace`, and `--data` order
  at `create` determines it.
- **Parity disks** — each must be at least as large as the **largest** data
  disk plus a few MiB of tail metadata (`create` verifies this and refuses
  otherwise). Tolerance is one whole-disk failure per parity disk: 1 parity
  ≈ RAID5, 2 ≈ RAID6. Parity disks are wholly owned by ferraid and get
  overwritten as the array is used; each carries its own write-intent log
  plus the mirrored config in its tail region.

Data disks may be empty or already contain data: the first `start` builds
parity from whatever the data disks hold (initial sync).

### 2. Create the pool

```sh
ferraidd create tank \
  --data   /dev/disk/by-id/ata-WDC_WD40EFRX-abc123 \
  --data   /dev/disk/by-id/ata-WDC_WD40EFRX-def456 \
  --parity /dev/disk/by-id/ata-WDC_WD40EFRX-ghi789
#   pool 'tank' created:
#     array guid: <64 hex chars>
#     data disk d0 (.../ata-WDC_WD40EFRX-abc123): 4000787030016 usable bytes, 67108864 reserved for tail metadata
#       guid <64 hex chars>
#     data disk d1 (.../ata-WDC_WD40EFRX-def456): 4000787030016 usable bytes, 67108864 reserved for tail metadata
#       guid <64 hex chars>
#     parity disk p0 (.../ata-WDC_WD40EFRX-ghi789): ... usable bytes, ... reserved for tail metadata
#       guid <64 hex chars>
#     parity cover: 4000787030016 bytes
#     N region(s) marked for initial parity sync (runs on first start)
```

Optional flags: `--granule-size` (lock/step unit, default 64 KiB) and
`--region-size` (crash-tracking unit, default 1 GiB). See
[docs/01](docs/01-raid-scheme.md) for what those trade off.

`create` stamps every member with an identity anchor and a mirrored config
document, formats each parity disk's tail intent log with every region
marked for sync, and **writes nothing to the data area**. The pool name
(`tank`) lives in the mirrored config, not in any file on the host.

### 3. Start it and make filesystems

```sh
ferraidd start tank
#   array 'tank' online (guid ..., config seqno 1, recovery: clean=false regions=N)
#     d0 -> /dev/ublkb0 (4000787030016 bytes)
#     d1 -> /dev/ublkb1 (4000787030016 bytes)
#   control socket: /run/ferraid/tank.sock
```

With no `--device`, `start` scans `/dev/disk/by-id` (or `--scan-dir`) for
`tank`'s members by anchor; pass explicit `--device` paths to skip the scan
(every member must be listed). The control socket defaults to
`/run/ferraid/tank.sock`, falling back to `/tmp/ferraid-tank.sock` when
`/run/ferraid` isn't writable (e.g. not root); override with `--socket`.

The **first** start performs the initial parity sync (reads every data disk
in full — plan for that on big arrays); later starts of a cleanly-stopped
array boot instantly (`clean=true regions=0`). The control socket comes up
*before* recovery finishes, so `ferraidd status tank` works right away
(state `recovering`) and `start` itself prints `recovering: X/Y regions
(NN%)` every few seconds while the initial sync (or post-crash/post-add
resync) runs; Ctrl-C during this window stops cleanly and the next start
resumes where it left off. Admin verbs (`scrub`/`fail`/`replace`) are
refused until recovery finishes. `start` still runs crash recovery to
completion before exposing devices, then serves until stopped
(SIGTERM/SIGINT, or `stop`). Each vdev is an independent block device:

```sh
mkfs.xfs /dev/ublkb0 && mount /dev/ublkb0 /mnt/d0
mkfs.xfs /dev/ublkb1 && mount /dev/ublkb1 /mnt/d1
```

Every write through a vdev updates parity transparently. Run `ferraidd
start tank` under your process supervisor of choice.

### 4. Day-2 operations

```sh
ferraidd status tank           # the full operator view (below)
ferraidd status tank --json    # the same document as JSON, for scripts
ferraidd scrub  tank           # full consistency pass, watches until done
ferraidd stop   tank           # unmount filesystems first!
```

`status <pool>` prints the whole operator view: a header (state, uptime,
config seqno, layout), a **disks** table (per-member health, size,
read/write counters, IO errors, guid, device path), a **volumes** table
(ublk node + mountpoint), an **operations** section (every in-flight
recovery/rebuild/scrub with a progress bar, average rate, and ETA), the
lifetime IO/error counters, and a **recent** section with the last
recovery/scrub/rebuild summaries — including WHERE a scrub repaired parity
and any error a failed operation recorded. The exit code is a monitoring
contract: **0** healthy, **2** needs attention (degraded, failed member, or
a recorded operation error), so `ferraidd status tank || alert` works in
cron without parsing text.

`scrub` kicks the pass off in the background and the CLI watches it — an
in-place progress bar with rate and ETA on a terminal, plain periodic
`scrub: X/Y granules (NN%)` lines when piped — then prints the summary;
pass `--no-wait` to just start it and return immediately. `replace` and
`reattach` watch their rebuild the same way (Ctrl-C detaches; the work
keeps running in the daemon).

`ferraidd status` with **no pool name** scans and lists every pool found
(members vs. devices present, whether a daemon answers), useful when you
don't remember what's assembled. Stop is clean: it drains IO, flushes
everything, and marks a clean shutdown (next start skips recovery).

**When a disk fails:** ferraid notices fatal IO errors on its own (the
member is marked `failed`; reads of that vdev are served by reconstruction
from the survivors; writes to that vdev return errors). You can also fail a
member administratively, addressing it by name or by an unambiguous GUID
hex prefix (≥ 8 characters, handy when a name collides or you're reading a
GUID off `status`):

```sh
ferraidd fail    tank --disk d1
ferraidd replace tank --old d1 --new /dev/disk/by-id/ata-NEWDISK
                                 # watches the rebuild: bar, rate, ETA
ferraidd scrub   tank            # consistency-check the rebuilt array
```

`replace` swaps in the new device and rebuilds it in the background,
coexisting with live IO. Works for parity members too.

**When a disk is missing at start** (physically pulled, cable dropped, dead on
boot): a plain `start` refuses, because the array would be degraded before it
is even online. Bring it up degraded with:

```sh
ferraidd start tank --allow-degraded
```

The array comes online with the missing/failed data disk held out of service:
reads of its vdev reconstruct from the survivors (up to P missing at once),
writes to it are rejected, and the surviving vdevs work normally. Then
`replace` it with a new disk (or, if the original comes back, stop and `start`
again normally, or `reattach` it) to rebuild redundancy. Missing **parity**
disks never need the flag — the array already starts degraded around them.
(Reconstruction is best-effort: for regions that had writes in flight during a
crash *and* lost a disk — a genuine double fault — that disk's data in those
regions is gone. The survivors are unaffected.)

**After a crash** (power loss, daemon killed): just `start tank` again.
Recovery reports `clean=false regions=N` and recomputes parity for exactly
the regions that had writes in flight. Data disks are never modified by
recovery — whatever your filesystems' journals expect to find is there.

### Growing or shrinking a pool (offline)

`add` and `remove` are **offline-only**: the daemon must not be serving the
pool (both refuse with "stop the pool first" if it answers a ping on its
conventional socket).

```sh
ferraidd add    tank --data /dev/disk/by-id/ata-NEWDISK4
ferraidd remove tank --disk p1   # only a parity member, or any failed member
```

**Adding or removing a *data* disk changes N** (the data-disk count), and
because RS parity coefficients depend on N, **that invalidates every byte of
existing parity**: both commands mark every parity disk's intent log
ALL-DIRTY before committing the new config, and the next `start` performs a
full parity resync (reads every data disk in full) before serving IO —
budget for that on large arrays. `remove` v1 only drops a parity member or an
already-failed member outright; removing a healthy data member would orphan
its contents, so `fail` it first if you accept losing them. A removed
parity disk still carries its old anchor and parity bytes — wipe it before
reusing it elsewhere (`ferraidd status` with no pool would otherwise still
list it as a stale member of `tank`).

### Ejecting a disk

Stop the array (or fail the member), then mount the raw disk anywhere:

```sh
mount -o ro /dev/disk/by-id/ata-DISK0 /mnt/inspect   # plain XFS, as written
```

### Operational cautions

These are real, current limitations — the full list with reasoning is in
[docs/06](docs/06-footguns-and-future-work.md):

- **No silent-corruption attribution.** There are no content checksums:
  scrub can detect that a stripe is inconsistent but not which member is
  wrong, and it resolves by trusting the data disks (a silently-corrupt
  data disk is adopted as truth). Use filesystems with their own checksums
  (or verify backups) if bit-rot detection matters to you.
- **`replace` is not persisted until it completes.** If the daemon dies
  mid-rebuild, restart and re-run `replace` — the config still names the old
  disk until the rebuild finishes, so a crash mid-rebuild is safe, just
  restarted from scratch.
- **Ejected parity disks are not plain-anything.** Data disks stay mostly
  metadata-free (a small fixed tail reserve), but parity disks carry a
  ferraid tail region (write-intent log + mirrored config) in addition to
  positional parity — don't repurpose one without wiping it. Losing a
  parity disk loses only that disk's own log; the replacement is rebuilt in
  full regardless.
- **Kill -9 / crash with mounted filesystems**: mounted XFS on the dead
  vdevs will shut down with IO errors (expected); unmount them, restart the
  daemon (devices get *new* ublk ids), remount. Array state recovers cleanly.
- **`add`/`remove` are offline-only (v1)** and a data-disk change always
  triggers a full parity resync — there is no incremental grow/shrink yet.
- Discard/TRIM through vdevs is not supported.

## Development and testing guide

### Running the tests

Three tiers, from seconds to nightly. The complete inventory and a
copy-pasteable validation walkthrough live in
[docs/05-simulation-and-testing.md](docs/05-simulation-and-testing.md).

| Command | Where | What |
|---|---|---|
| `cargo test` / `just host-test` | any host, seconds | The whole correctness surface under deterministic simulation: unit + property tests, crash-point sweeps, degraded/rebuild/scrub suites, fuzz smoke |
| `just test` | Linux host | `cargo test --workspace` (host simulation + daemon crates) |
| `just ci` | Linux host | fmt + workspace build + test + `clippy --workspace -- -D warnings` |
| `just conformance` | VM, root | Real filesystems on real ublk devices: mkfs/mount/workload, restart recovery, eject, kill -9 crash recovery, degraded + rebuild, scrub consistency |
| `just conformance-faults` | VM, root, **nightly** | Device-mapper fault injection (dm-flakey EIO storms, bad-sector tests) |
| `just fuzz` / `just soak` | host, **nightly** | Deterministic fault-injection fuzzing: random arrays through crash/corrupt/fail-rebuild campaigns with full audits (~200 seeds/s) |
| `just fuzz-repro <seed>` | host | Bit-identical replay of a failing fuzz seed |
| `just fuzz-canary` | host | Prove the fuzzer catches a deliberately-introduced write hole |

### Code coverage

Coverage recipes enter [`shell.nix`](shell.nix) automatically so `cargo-llvm-cov`,
`llvm-cov`, and `llvm-profdata` match the Nix `rustc` LLVM version:

```sh
just coverage                              # fast host summary (cargo llvm-cov --workspace --summary-only)
just coverage -p ferraid-core              # host coverage for a single crate
just coverage --html                       # host HTML report via cargo-llvm-cov
just coverage-full                         # merged Host + Nested-VM (ublk/dm) coverage report
just coverage-full --html target/cov-html  # merged Host + Nested-VM HTML report
```

- `just coverage` runs `nix/run-coverage.sh --host-only`, forwarding extra
  arguments to `cargo llvm-cov`.
- `just coverage-full` runs `nix/run-coverage.sh` from your host shell (outside
  `nix-shell`, so Nix `stdenv` variables do not interfere with `nix-build`/QEMU):
  it builds an instrumented workspace and `ferraid` binary in `target/cov-target`,
  runs `cargo test --workspace` on the host, runs every `ferraid-test`
  conformance binary (`--ignored --test-threads=1`) inside the ephemeral NixOS VM
  against real kernel `ublk`/`dm` devices, merges the host and VM `.profraw` files
  with `llvm-profdata`, and prints an `llvm-cov report` across the five
  production crates (`ferraid-core`, `ferraid-proto`, `ferraid-datapath`,
  `ferraid-control`, `ferraid-cli`).
- Pass `--keep` (`just coverage-full --keep`) to preserve `target/cov-target` and
  `target/cov-data` (including `host.profdata`, `vm.profdata`, and
  `combined.profdata`); otherwise they are removed on exit.

## Contributing

Start with [docs/README.md](docs/README.md) — it has a reading order.
Architecture and rationale: [docs/01](docs/01-raid-scheme.md) +
[docs/02](docs/02-architecture.md). **Before changing anything**, read
[docs/06-footguns-and-future-work.md](docs/06-footguns-and-future-work.md)
(load-bearing invariants, plus a ranked list of missing features if you
want something to pick up).

House rules (enforced by review and, mostly, by the test suite):

- Correctness logic lives in `ferraid-common` and must stay simulation-pure:
  no `dyn Trait`, no spawning, no wall clock, no `HashMap`-order dependence
  — this is what lets the fuzzer run thousands of deterministic
  crash/recovery cycles per minute.
- Core changes ship with a `ferraid-sim` test; daemon changes ship with a
  conformance test. Write-path or recovery changes must pass the crash-point
  sweep (including the `--ignored` exhaustive variant) and a fuzz run.
- `just ci` must be green (`clippy -D warnings` included).
- Agent/LLM contributors: see [AGENTS.md](AGENTS.md).

## Project layout

```
ferraid/
├── Cargo.toml          # workspace (default-members = core + sim → host `cargo test`)
├── justfile            # build/test/fuzz recipes (host + ephemeral NixOS VM)
├── docs/               # engineering docs — source of truth
├── nix/                # ephemeral NixOS nested VM (vm.nix, run-vm.sh, run-conformance.sh)
└── crates/
    ├── ferraid-common/ # pure core: parity, intent log, array engine
    ├── ferraid-sim/    # deterministic simulator + fault-injection fuzzer
    ├── ferraidd/       # the daemon: ublk devices, io_uring, CLI
    └── ferraid-test/   # VM conformance harness (real filesystems, root)
```
