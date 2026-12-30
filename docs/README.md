# Ferraid Engineering Knowledge Base

> **Scope:** Cross-cutting, as-built technical reference for engineers and AI agents modifying Ferraid.  
> **Owned Crates / Entry Points:** Workspace-wide (`crates/ferraid-*`, `nix/`, `packaging/`, `scripts/`).  
> **Related Docs:** [README.md](../README.md) (operator/CLI manual) · [AGENTS.md](../AGENTS.md) (always-loaded hard rules & routing table) · [crates/ferraid-parity/README.md](../crates/ferraid-parity/README.md) (GF(2^8) math & MDS proof)

This directory is the **source of truth** for Ferraid's as-built architecture, load-bearing invariants, on-disk formats, runtime contracts, reusable primitives, and multi-tier verification strategy.

It intentionally complements rather than duplicates:
- [README.md](../README.md) — user-facing setup, CLI workflows, and operational cautions.
- [AGENTS.md](../AGENTS.md) — compact, always-loaded coding rules, test taxonomy, failure workflows, and routing table.
- [crates/ferraid-parity/README.md](../crates/ferraid-parity/README.md) — self-contained `GF(2^8)` arithmetic specification, MDS proof, upstream `lib/raid6` / Unraid / OpenZFS mappings, and doctest-verified API examples.

## Document Map

| Document | Covers |
|---|---|
| [architecture.md](architecture.md) | 9-crate dependency DAG, feature flags, pure-core monomorphization boundary, production threading (`ferraid-vd{vdev}` ⇄ `ferraid-coord` ⇄ `ferraid-ipc` / `ferraid-watchdog`), and end-to-end read/write/flush/recovery/rebuild/shutdown dataflows |
| [invariants.md](invariants.md) | Load-bearing correctness, durability, config commit, concurrency, memory, ownership, and code-hygiene invariants as **Invariant → Why → Code Anchor → Enforcer**, plus the 7-canary falsifiability matrix |
| [formats-and-metadata.md](formats-and-metadata.md) | v2 `SealedFrame` / `AbSlot`, CBOR config slots & `ArrayMeta`, 1-phase uniform `ConfigMirror` protocol, `IntentLog`, `TaskCheckpoints`, UEFI GPT partition conventions, Type GUIDs, host directory, runtime files, and format evolution rules |
| [contracts.md](contracts.md) | `BlockDev` / `AlignedBuf` / `UringDev`, `ublk` target & `UBLK_F_USER_RECOVERY`, centralized device opens & discovery/assembly, unified planning/preflight/confirmation (`TargetAssessment`, `fingerprint_plan`, `OfflineOp`), dual-socket NDJSON IPC & telemetry, CLI output / `ExitClass`, TUI keybindings, and `systemd` / `udev` / `tmpfiles.d` integration |
| [reusable-components.md](reusable-components.md) | "Reuse, don't reinvent" catalog of canonical shared primitives, test utilities, and VM harnesses across all 9 crates, paired with forbidden alternatives |
| [testing.md](testing.md) | Verification tiers and Cargo profiles, test-type decision matrix, `SimDev` / `SimExecutor` physics, `ferraid-sim` suites and regression seeds, all 14 `fuzz_*` and 15 `prop_*` targets, `./scripts/bolero.sh` wrapper traps, Tier 3 KVM VM conformance (`ferraid-test`), combined coverage (`nix/run-coverage.sh`), and benchmarks |
| [triage.md](triage.md) | Severity rubric (`S0`–`S3`), plain-English reporting guardrails, and right-sizing / anti-bloat rules for bugs, audit findings, and proposed fixes |

## Reading Paths by Task

Start with the minimal set of docs relevant to your change:

- **Parity math, `ArrayCore`, `sync/`, recovery, rebuild, scrub, or verify:**
  1. [architecture.md](architecture.md) (pure core boundary & I/O dataflows)
  2. [invariants.md](invariants.md) (trust model, write-hole, durability, and `RefCell` rules)
  3. [reusable-components.md](reusable-components.md) (`AlignedBuf`, `ScratchPool`, `sync::join`, `AsyncMutex`, `RangeLockTable`)
  4. [crates/ferraid-parity/README.md](../crates/ferraid-parity/README.md) when modifying `GF(2^8)` encoding/reconstruction
- **On-disk formats, GPT layout, `ConfigMirror` commit, `IntentLog`, or `TaskCheckpoints`:**
  1. [formats-and-metadata.md](formats-and-metadata.md)
  2. [invariants.md](invariants.md) (`parent_hash` rule, `parity_epoch`, and evolution rules)
  3. [testing.md](testing.md) (`fuzz_*` byte targets, `prop_*` tests, `fuzz_config_2pc`, and canaries)
- **`ublk`, `io_uring`, coordinator, backing opens, discovery, or pool assembly:**
  1. [architecture.md](architecture.md) (threading & doorbell mailbox model)
  2. [contracts.md](contracts.md) (`UringDev`, `ublk` recovery, `ExclusiveBacking`, two-phase assembly)
  3. [reusable-components.md](reusable-components.md) (`disk::device`, `disk::fs_atomic`, `disk::pool_lock`, `disk::mountinfo`)
- **Planning, preflight, `OfflineOp`, IPC protocol, telemetry, CLI, TUI, or packaging:**
  1. [contracts.md](contracts.md) (`TargetAssessment`, `fingerprint_plan`, NDJSON dual-socket IPC, `ExitClass`, `ferraid top`, `systemd` / `udev`)
  2. [reusable-components.md](reusable-components.md) (`ferraid-proto`, `planner`, `preflight`, `classify_error`, `RenderStyle`)
- **Writing tests, debugging a fuzzer/sim failure, or running VM conformance / coverage:**
  1. [testing.md](testing.md)
  2. [invariants.md](invariants.md) (canary matrix & architectural guard tests)
  3. [reusable-components.md](reusable-components.md) (`test_seed`, `SimRig`, `define_fuzz_summary!`, `ArrayRig`, `DaemonChild`, `DmDevice`, `LoopDev`)
- **Triaging bugs, audit findings, or scoping proposed fixes:**
  1. [triage.md](triage.md) (`S0`–`S3` rubric, plain-English reporting, and anti-bloat rules)
  2. [invariants.md](invariants.md) (when checking whether a finding violates a load-bearing invariant)
  3. [reusable-components.md](reusable-components.md) (to keep fixes minimal via existing helpers)

## Persistent `/etc/fstab` Mounts

Because [`packaging/systemd/ferraid@.service`](../packaging/systemd/ferraid@.service) defaults to `After=local-fs.target systemd-udev-settle.service`, `/etc/fstab` entries for ferraid vdevs require explicit systemd mount dependencies (see [contracts.md](contracts.md) and [README.md](../README.md)):

```text
/dev/disk/by-ferraid/<pool>/<member> /mnt/<member> xfs defaults,x-systemd.requires=ferraid@<guid>.service,x-systemd.after=ferraid@<guid>.service,nofail 0 2
```

## Maintenance Rules

1. **Strictly as-built.** Document only behavior implemented in the current repository. Do not add speculative design proposals, roadmaps, or unimplemented RFCs to `docs/` — future agents must be able to trust every statement here as current reality.
2. **Update in the same commit.** When changing an on-disk/wire format, invariant, runtime contract, CLI/IPC surface, test tier, or reusable primitive, update the matching `docs/*.md` file (and `AGENTS.md` if a hard rule or routing entry changed) alongside the code.
3. **Anchor to symbols, not volatile numbers.** Cite canonical file paths, module paths, type names, function names, constants, and feature flags. Avoid source line numbers and exact test counts that silently drift on routine PRs.
4. **Verify links and paths.** Before finishing a documentation change, ensure every relative Markdown link and every repo-relative `crates/`, `docs/`, `nix/`, `packaging/`, or `scripts/` path resolves on disk.
