# ferraid

A Linux userspace parity RAID built on [libublk](https://github.com/ublk-org/libublk-rs) (the ublk kernel interface). ferraid exposes **each data disk 1:1 as its own ublk device** (`/dev/ublkbN`) that you format and mount like any plain disk — there is **zero ferraid metadata on data disks**, so an ejected disk mounts normally anywhere. Redundancy lives in daemon-internal **parity disks** using positional XOR/Reed-Solomon parity (the parity byte at offset X is a codeword over byte X of every data disk), while SSDs hold XXH3-128 blocksums and a write-intent log for corruption detection and crash recovery. See [DESIGN.md](DESIGN.md) for the full architecture.

## Crates

| Crate | Description |
|-------|-------------|
| `ferraid-common` | Pure core library: the `BlockDev` trait, layout/parity math, blocksums, intent log, arbitration, and the array orchestrator — host-buildable, no Linux deps |
| `ferraid-sim` | Deterministic host-only simulator (`SimDev` fault injection + seeded executor) and fuzz harness |
| `ferraidd` | Linux daemon: the ublk shell that drives data-disk pass-through devices and the parity coordinator |
| `ferraid-test` | VM conformance harness — mkfs/mount/workload against real filesystems |

## Requirements

The core (`ferraid-common`) and simulator (`ferraid-sim`) crates build and test **natively on any host, including macOS — no VM needed**. Only the ublk-facing crates (`ferraidd`, `ferraid-test`) require **Linux 6.0+** with the `ublk_drv` kernel module; those run inside a [Lima](https://lima-vm.io/) VM, so the same workflow works on macOS and Linux.

### Install dependencies

**macOS:**

```sh
brew install lima just
```

**Linux (Debian/Ubuntu):**

```sh
# Lima
curl -fsSL https://lima-vm.io/install | bash

# just
cargo install just
# or: https://github.com/casey/just#installation
```

### Set up the VM

```sh
just vm-start    # boots Ubuntu 24.04, installs Rust + build tools + ublk_drv
```

This takes a few minutes on first run. The VM mounts your home directory read-write, so edits on the host are immediately visible inside the VM.

## Building

### Host tier (no VM)

The core and sim crates are the workspace `default-members`, so a bare cargo run
covers them natively on your host:

```sh
cargo test          # runs ferraid-common + ferraid-sim (seconds, no VM)
just host-test      # same, plus proptest/crash-sweep/fuzz-smoke suites
```

Do most development here — it is fast and the core is fully exercised in
simulation.

### VM tier (ublk)

```sh
just build          # cargo build --workspace inside the VM
just test           # cargo test --workspace
just clippy         # cargo clippy --workspace
just fmt            # cargo fmt --check
just fmt-fix        # cargo fmt
just ci             # fmt + build + test + clippy
just conformance    # root-only VM conformance tests (ramdisk/passthrough/array/...)
```

Pass extra arguments through to cargo:

```sh
just build --release
just test -p ferraid-common
```

### Recipe reference

The test/fuzz recipes and the tier each belongs to (VM lifecycle helpers
`vm-start` / `vm-stop` / `vm-shell` / `vm-delete`, and `build` / `clippy` /
`fmt` / `fmt-fix`, also exist):

| Recipe | Tier | What it runs |
|--------|------|--------------|
| `just host-test [args]` | host (seconds, no VM) | Core unit + proptest, sim self-tests, array sim suites, the crash-point sweep, and a fuzz smoke run |
| `just test [args]` | VM | `cargo test --workspace` — all host tests plus the ublk crates, inside the VM |
| `just ci` | VM (gate) | `fmt` + build + test + `clippy -D warnings` across the whole workspace |
| `just conformance [filter]` | VM + root | Real-filesystem conformance: ramdisk, passthrough, array, eject, kill-recover, degraded, scrub-repair |
| `just conformance-faults [args]` | VM + root — **nightly** | Device-mapper fault injection (dm-flakey EIO storm, dm-dust bad sectors / corruption fallback); timing-dependent |
| `just fuzz [args]` | host — **nightly** | Deterministic fault-injection fuzz runner (`--seed/--iters/--duration/--config`) |
| `just fuzz-repro <seed>` | host | Replay a single fuzz seed (one iteration) for debugging |
| `just soak [iters]` | host — **nightly** | Long adversarial fuzz soak (default 50 000 iterations) |
| `just fuzz-canary` | host | Assert a deliberately-broken invariant (write-hole canary) is caught |

### VM management

```sh
just vm-shell       # drop into a shell in the VM
just vm-stop        # stop the VM (preserves state)
just vm-start       # restart it
just vm-delete      # remove the VM entirely
```

To verify ublk is working inside the VM:

```sh
just vm-shell
sudo modprobe ublk_drv
ls /dev/ublk-control
```

## Quickstart (inside the VM, as root)

Write a config describing the array — data disks are exposed 1:1 and never
carry ferraid metadata; parity disks and the SSD metadata files are wholly
ferraid's:

```sh
ferraidd gen-uuid   # paste into array_uuid below
cat > array.json <<EOF
{
  "array_uuid": "<uuid>",
  "array_name": "tank",
  "data_disks":   [ {"name": "d0", "path": "/dev/disk/by-id/..."},
                    {"name": "d1", "path": "/dev/disk/by-id/..."} ],
  "parity_disks": [ {"name": "p0", "path": "/dev/disk/by-id/..."} ],
  "blocksum_path": "/ssd/tank.sums",
  "intent_path":   "/ssd/tank.intent",
  "control_socket": "/run/ferraid-tank.sock"
}
EOF

ferraidd create --config array.json   # formats SSD metadata; data disks untouched
ferraidd start  --config array.json   # runs crash recovery, exposes /dev/ublkbN per data disk
mkfs.xfs /dev/ublkb0 && mount /dev/ublkb0 /mnt/d0    # each vdev is an independent filesystem
ferraidd status --config array.json
ferraidd stop   --config array.json   # settles: flush, clear intent, clean-shutdown flag
```

A data disk detached from the array mounts anywhere as plain XFS — its bytes
are exactly what the guest filesystem wrote.

## Plan & status

The project pivoted to this pass-through-data-disk + positional-parity scheme.
[DESIGN.md](DESIGN.md) is the stable architecture reference, [PLAN.md](PLAN.md)
holds the milestone roadmap, and [TASKS.md](TASKS.md) tracks per-milestone status.

**All milestones M0–M10 are built and verified.** The array daemon runs end to
end — `create / start / stop / status / scrub / fail / replace`, RMW parity,
blocksums, intent-log crash recovery, degraded reads + rebuild, and a
corruption-repairing scrub. It is verified by **host simulation** (unit +
proptest, exhaustive crash-point sweeps, and thousands of adversarial
fault-injection fuzz seeds with provably-caught canaries), by **VM conformance**
against real filesystems (multi-device XFS, restart recovery, eject-and-mount-
anywhere, kill-recover, degraded read + rebuild, scrub-repair), and by a
**nightly device-mapper fault tier** (dm-flakey EIO storm; dm-dust bad sectors
where the kernel ships that target, with a direct-corruption scrub fallback
otherwise). See DESIGN.md's *Implementation status* for what is explicitly
deferred (write-back journal, mirrored multi-SSD metadata, `UBLK_F_USER_RECOVERY`,
persistent rebuild cursor, and others).

## Project layout

```
ferraid/
├── Cargo.toml          # workspace root (default-members = core + sim)
├── justfile            # build recipes (VM tiers + host-test)
├── DESIGN.md           # architecture reference
├── PLAN.md             # milestone roadmap
├── TASKS.md            # live status
├── lima/
│   └── ferraid.yaml    # Lima VM definition
└── crates/
    ├── ferraid-common/ # pure core library (host-buildable)
    ├── ferraid-sim/    # deterministic simulator + fuzz harness (host)
    ├── ferraidd/       # Linux ublk daemon
    └── ferraid-test/   # VM conformance harness
```
