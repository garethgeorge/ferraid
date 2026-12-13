# ferraid engineering docs

**This directory is the source of truth** for architecture, formats, and
testing. The former root-level `DESIGN.md` / `PLAN.md` / `TASKS.md` have been
removed; their full text (original design, the approved M0-M10 plan, and the
execution work log) is preserved in git history:
`git log --follow -- DESIGN.md PLAN.md TASKS.md`.

Audience: engineers (human or LLM) validating or continuing the work — not
end users. The root `README.md` covers user-facing setup and the CLI.

## Reading order

| Doc | What it gives you |
|---|---|
| [01-raid-scheme.md](01-raid-scheme.md) | The data model and correctness contracts: positional parity, granules/regions, the data-is-ground-truth trust model, ack/flush semantics, the write hole and the intent discipline, degraded/rebuild/scrub policy |
| [02-architecture.md](02-architecture.md) | Crate map, the `BlockDev` interface, `ArrayCore`'s cooperative-async rules, the production thread model (queue threads ⇄ coordinator), control plane, lifecycle of a byte, where to add things |
| [03-libublk-and-io.md](03-libublk-and-io.md) | How libublk 0.4.5 is used (and why not monoio), the same-ring pattern, the reverse-doorbell pump, `UringReactor` and its cancellation contract, ublk params, upstream footguns |
| [04-on-disk-formats.md](04-on-disk-formats.md) | Code-verified layouts: SVP pages, parity-disk tail metadata region, intent log, config schema, RPC wire protocol, retired formats, format evolution rules |
| [05-simulation-and-testing.md](05-simulation-and-testing.md) | SimDev physics, the deterministic executor, the fuzz harness + oracle, the complete test inventory, and a copy-pasteable full-validation walkthrough |
| [06-footguns-and-future-work.md](06-footguns-and-future-work.md) | **Read before changing anything.** Operational gaps (RAM-only rebuild state; no on-disk identity), the accepted no-attribution limitation, load-bearing invariants, deferred features, rules for future core code |

Fast paths:
- *"I want to validate the work"* → 05 §validation walkthrough, then skim 01.
- *"I want to continue the work"* → 01 → 02 → 06, then 03/04 as needed.
  Pick a gap from 06 §1/§3; the conventions in 02 §7 say where code goes.

## Next-phase design specs (`docs/designs/`)

Approved architectural specs for upcoming phases (not yet implemented unless noted):

| Doc | Scope |
|---|---|
| [designs/01-zero-touch-metadata-and-config.md](designs/01-zero-touch-metadata-and-config.md) | Zero-touch data disks, native GPT `ParityMeta` (explicit Partition 1/2 Type GUIDs) & `OffArray` modes, pure `HostConfigStore`, 2PC `ConfigMirror`, stale-parity `parity_epoch` fencing, foreign `pool import`, and partial-final-granule lifting |
| [designs/02-control-plane-telemetry-and-cli.md](designs/02-control-plane-telemetry-and-cli.md) | Per-pool `systemd` workers (`ferraid serve`), `/run/ferraid/pools/<guid>/pool.sock` + `ublk.json` (`UBLK_F_USER_RECOVERY`), `SO_PEERCRED` rings of trust, pure/OS telemetry split, separate `crates/ferraid-web` bridge, ZFS-style `ferraid` CLI, and live `ferraid top` / `status --watch` TUI |
| [designs/03-nonraid-compat-mode.md](designs/03-nonraid-compat-mode.md) | `qvr/nonraid` / Unraid compatibility (`P=1` XOR + `P=2` `NonraidPq` GF(2⁸) `0x11d` sparse fixed slots), `OffArray` lossless rollback, `super.dat` / `--from-nmdctl` / `--slot` import, read-only `nonraid verify`, and one-way `--to-native` conversion |

## Milestone → commit map (archaeology)

Built in one planned campaign (see `git log`); each commit message is a
detailed changelog. Milestone labels M0–M10 appear throughout history.
(Note: the blocksum store built in M3–M4/M8 was later **removed** by the
on-disk-metadata simplification — see docs/01 §3 for the current trust
model; M-numbers below are the original build order, and the same M1–M4
labels are reused by the newer simplification plan.)

| Commit | Contents |
|---|---|
| `013d824` | M0–M2: BlockDev/AlignedBuf, layout math, parity engine (XOR/RS/delta), SimDev + SimExecutor, ublk pass-through with same-ring IO, coordinator spike, docs pivot |
| `267ca16` | M3–M4: SVP pages, blocksum store, stripe range locks, `ArrayCore` write orchestration + sim consistency suites |
| `5398e1b` | M5: intent log (mark-durability state machine), crash recovery, crash-point sweeps |
| `5538626` | M6: coordinator, ublk array shell, config/FileDev/RPC/IPC/create, CLI; end-to-end VM verification incl. eject property |
| `6334409` | M7: health states, degraded reads, rebuild (+ M6 conformance suite landed alongside) |
| `65c771c` | M8: scrub with hash-evidence arbitration + array conformance suite |
| `f4eeaaf` | M9: fuzz harness (found + fixed torn-page hash loss and over-strict scrub attribution), canary, fuzz recipes |
| `cafa343` | M7/M8 daemon wiring: fail/replace/scrub RPC + CLI, degraded/scrub conformance |
| `a05df76` | M10: dm-flakey/dm-dust nightly tier, docs finalization |

A second, later campaign (the **on-disk-metadata refactor**) removed the
blocksum store and rebuilt array identity from scratch, reusing the M1–M4
labels for its own four steps:

| Commit | Contents |
|---|---|
| `bb53c6a` | M1: delete the blocksum store; adopt the data-is-ground-truth trust model |
| `58990c8` | M2: per-disk intent logs on parity-disk tails; the SSD metadata requirement is removed |
| `63d4011` | M3: on-disk mirrored config + GUID anchors on every member; the host config file is gone |
| `7728d6b` | M4: pool-oriented CLI (`create`/`start`/`stop`/`status`/`fail`/`replace`/`scrub`/offline `add`/`remove`); scan-based discovery |

## Invariants in one breath

Data disks are byte-exact pass-through and metadata-free; parity is a
positional RS codeword updated by linear deltas; nothing is acked before data
*and* parity accepted it; nothing inside a region is written before the
region's dirty bit is durable; recovery and scrub trust data disks and
rebuild parity to match them (never the reverse); and every one of those
sentences has a deterministic test that fails if you break it.
