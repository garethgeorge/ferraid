# Ferraid — Agent & Contributor Guide

Ferraid is a userspace parity RAID on Linux ublk: each data disk is passed
through 1:1 as its own ublk device (plain XFS, zero ferraid metadata in the
mounted area), with redundancy in daemon-internal positional-parity disks.
Every member disk carries a write-once identity anchor plus a mirrored copy
of the array's config document in a reserved tail metadata region — there is
no host config file of any kind; parity disks additionally carry their own
write-intent log there (no SSD or separate metadata device). The CLI is
pool-oriented (`ferraidd create <pool> --data ... --parity ...`, `start
<pool>`, ...); see the root `README.md`. Trust model: data disks are always
ground truth (no content hashes); scrub rewrites parity from data on
inconsistency.

## Where truth lives

- **`.claude/skills/`** — procedural skills for common tasks. Start every
  session with `ferraid-onboarding` (it routes tasks to the right skill and
  defines all jargon); the others cover validation, fuzz debugging, core /
  daemon / format changes, VM conformance, and roadmap design briefs.

- **[docs/](docs/README.md)** — the engineering docs are the source of truth:
  RAID scheme + correctness contracts (01), architecture/interfaces (02),
  libublk/IO layer (03), on-disk formats (04), simulation & test guide (05),
  and — read before changing anything — footguns/invariants/future work (06).
- The former root `DESIGN.md` / `PLAN.md` / `TASKS.md` were removed; their
  text is preserved in git history.

Keep this file and the relevant `docs/` page current when you change a module
interface, a format, or add a crate.

## Build & test by tier

| Tier | Command | Where |
|------|---------|-------|
| Host (core + sim) | `cargo test` or `just host-test` | any host, incl. macOS, no VM |
| Full workspace build/test | `just build` / `just test` / `just ci` | Linux host |
| Root conformance | `just conformance` | Ephemeral NixOS nested VM (`nix/vm.nix`), as root |

Do most development on the host tier — it is seconds-fast and exercises the core
fully in simulation. `cargo test` covers `ferraid-common` + `ferraid-sim` via the
workspace `default-members`; VM recipes use `--workspace`.

## Hard coding rules

- **No `dyn Trait` on the I/O hot path.** Core (`ferraid-core` datapath, `ublk`
  queues, `io_uring` reactor) is generic over `BlockDev` (`T: BlockDev`) and
  monomorphized; trait objects (`dyn Trait` / `Box<dyn ...>` / `Arc<dyn ...>`)
  are fine on cold control-plane, CLI, discovery, and test paths.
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
  intent log, recovery, scrub, array orchestrator.
- `ferraid-sim` — host-only deterministic simulator + fuzz harness (`SimDev`,
  `SimExecutor`, workloads, oracle).
- `ferraidd` — Linux ublk shell: pass-through target, same-ring `BlockDev`,
  coordinator, array wiring, CLI. Keeps `ramdisk.rs` untouched.
- `ferraid-test` — VM conformance: `DeviceProvider`s over real filesystems.
