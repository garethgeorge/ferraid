# Ferraid — Agent & Contributor Guide

Ferraid is a userspace parity RAID on Linux ublk: each data disk is passed
through 1:1 as its own ublk device (plain XFS, zero ferraid metadata), with
redundancy in daemon-internal positional-parity disks and XXH3-128 blocksums +
a write-intent log on SSDs.

## Where truth lives

- **DESIGN.md** — the stable architecture reference. Read it first.
- **PLAN.md** — the milestone roadmap and locked decisions.
- **TASKS.md** — live status. **Only the orchestrating session updates TASKS.md**;
  worker agents do not edit it.

Keep this file and DESIGN.md current when you change a module interface or add a
crate.

## Build & test by tier

| Tier | Command | Where |
|------|---------|-------|
| Host (core + sim) | `cargo test` or `just host-test` | any host, incl. macOS, no VM |
| VM build/test | `just build` / `just test` / `just ci` | Lima VM |
| Root conformance | `just conformance` | Lima VM, as root |

Do most development on the host tier — it is seconds-fast and exercises the core
fully in simulation. `cargo test` covers `ferraid-common` + `ferraid-sim` via the
workspace `default-members`; VM recipes use `--workspace`.

## Hard coding rules

- **No `dyn Trait`.** Core is generic over `BlockDev` (`T: BlockDev`) and
  monomorphized; no trait objects, no `Box<dyn ...>`.
- **Minimize hot-path allocations.** Reuse pooled, 4096-aligned `AlignedBuf`s
  (`BufPool`); their backing allocation must not move (io_uring requirement).
- **Never rewrite the proven async ublk internals** in `ferraidd/src/ramdisk.rs`
  (the ublk lifecycle ordering is thread-local-io_uring-sensitive). Add features
  by **wrapping** its public API, following the same `loop.rs` same-ring pattern.
- **Core crate (`ferraid-common`) purity:** no `spawn`, no wall clock / ambient
  time, no dependence on `HashMap` iteration order. Express concurrency with
  `join!` / `FuturesUnordered`; make long-running work a resumable
  `async fn step()`. This is what makes deterministic host simulation possible.
- **Randomness:** `ChaCha8Rng` only inside `ferraid-sim` (`SmallRng` is banned)
  so runs are reproducible across platforms.

## Crate ownership map

- `ferraid-common` — pure core library: `BlockDev`/`AlignedBuf`, layout, parity,
  blocksums, intent log, arbitration, recovery, scrub, array orchestrator.
- `ferraid-sim` — host-only deterministic simulator + fuzz harness (`SimDev`,
  `SimExecutor`, workloads, oracle).
- `ferraidd` — Linux ublk shell: pass-through target, same-ring `BlockDev`,
  coordinator, array wiring, CLI. Keeps `ramdisk.rs` untouched.
- `ferraid-test` — VM conformance: `DeviceProvider`s over real filesystems.
