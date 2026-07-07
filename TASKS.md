# ferraid execution tracker

Full plan: [PLAN.md](PLAN.md). Statuses: `pending` | `in-progress` | `blocked` | `done`.
This file is updated by the orchestrating session between milestones — single writer, do not edit from parallel tasks.

## Milestones

| ID  | Milestone                                              | Size | Depends on     | Status      | Verified by |
|-----|--------------------------------------------------------|------|----------------|-------------|-------------|
| M0  | Core + sim foundations, dead-code purge, DESIGN.md     | M    | —              | done        | host `cargo test`: 38 pass (20 common + 18 sim physics/determinism), clippy clean |
| M1  | Single-disk ublk pass-through, same-ring IO + spike    | M    | —              | done        | VM `just conformance passthrough`: 4/4 pass (ext4, xfs, buffered, durability) |
| M2  | Parity engine (XOR + RS + delta API)                   | S    | M0             | done        | proptests: roundtrip, linearity, delta ≡ re-encode; 8.1 GiB/s RS, 27.5 GiB/s XOR |
| M3  | Blocksum store + SVP formats                           | M    | M0             | done        | 59 host tests incl. all-position bit-flip + crash-mid-flush sweep (no mixed pages) |
| M4  | Array core: multi-device write orchestration           | L    | M0, M2, M3     | done        | sim suites: RS 3+2 + XOR 2+1 workloads w/ full verifier, bit-exact determinism |
| M5  | Intent log + crash recovery                            | M    | M4             | done        | crash-point sweeps (sampled default, exhaustive on demand) + idempotence, all green |
| M6  | ublk array shell + config + CLI                        | L    | M1, M4, M5     | done        | VM conformance 4/4 (multidev XFS, restart, eject, kill -9 recovery + Status IPC) in 14.5s |
| M7  | Degraded reads + rebuild                               | M    | M4, M6         | done        | sim suites + VM degraded conformance (fail/replace/rebuild via RPC) green (cafa343) |
| M8  | Scrub + corruption repair                              | M    | M3, M4, M7     | done        | sim suites + VM scrub-repairs-backing-corruption green (cafa343) |
| M9  | Fault-injection fuzz harness (capstone)                | L    | M5, M7, M8     | done        | 5000 adversarial seeds green in 25s (~17.5k crash/corrupt/rebuild cycles); write-hole canary caught |
| M10 | VM end-to-end fault tests + docs finalization          | M    | M6, M7, M8     | done        | dm-flakey EIO storm PASS, dm-dust gated-SKIP (kernel lacks module) + corruption fallback PASS; docs finalized |

## Work log

- 2026-07-03: Plan approved (PLAN.md). Lima VM `ferraid` provisioning started. M0 and M1 launched in parallel.
- 2026-07-03: M0 partial — `BlockDev` trait + `AlignedBuf`/`BufPool` landed; monoio dead code purged; positional
  `ArrayLayout` (layout.rs) replaced striping geometry (20 host tests green, clippy clean); justfile gained
  `host-test`, VM recipes now `--workspace`; DESIGN.md/README/AGENTS.md rewritten for the new scheme.
  Remaining: ferraid-sim crate (in progress).
- 2026-07-03: M1 core verified — pass-through device online in VM, 4 MiB O_DIRECT write+fsync round-trip OK,
  backing file byte-identical (eject property). FLUSH maps to Fsync/DATASYNC (fixed a durability gap vs the
  libublk loop example, which uses a no-op SyncFileRange). Coordinator spike PASS: 2048 round-trips through a
  standalone reactor ring with eventfd doorbell + backpressure (found+fixed slot-exhaustion panic).
  Remaining: passthrough conformance tests (in progress).
- 2026-07-03: M1 DONE — `PassthroughProvider` + 4 conformance tests all pass in VM (ext4/xfs/buffered/durability,
  1.07s). M2 (parity engine) launched.
- 2026-07-03: M0 DONE — ferraid-sim landed: `SimDev` (durable/volatile split, watermark flush, torn-write
  power-cut, fault plans, oracle backdoors), deterministic `SimExecutor` (seeded task-pick, crash = drop tasks),
  labeled seed substreams. 38 host tests green in ~4s, clippy clean.
- 2026-07-03: M2 DONE (commit 013d824) — ParityCode: XOR fast path + reed-solomon-simd; sparse-delta RMW proven
  exact by linearity proptests (PLAN risk #2 retired). M3 DONE — SVP pages + blocksum store with A/B superblock,
  crash-mid-flush sweep green. M4 DONE (commit 267ca16) — ArrayCore RMW orchestration + stripe range locks;
  signature sim suites green first run (shadow read-back, full parity codeword audit, blocksum audit, bit-exact
  determinism). 85 host tests total. M5 (intent log + crash recovery) started: intent store delegated, ArrayCore
  wiring + recovery + crash-point sweep done by main session.
- 2026-07-03: M5 DONE (commit 5398e1b) — intent log with the mark-durability state machine (RAM bit set only
  after flush completes); write path marks-before-write; recover() rebuilds parity+blocksums for dirty regions,
  idempotent. Crash-point sweeps green: sampled XOR/RS in default suite, exhaustive sweep on demand (0.19s
  release), crash-during-recovery, clean-shutdown fast path. 103 host tests. M6 (array shell + CLI) started.
- 2026-07-03: M6 CORE DONE (commit 5538626) — coordinator (own ring + doorbell), ublk array shell (reverse
  doorbell pump), config/FileDev/RPC/IPC/create, CLI. VM end-to-end verified: XFS on 2 vdevs through RMW parity,
  status RPC, clean stop, EJECT-PASS (backing file loop-mounts as plain XFS, identical SHA-256), kill -9 →
  recovery recomputes dirty regions, data intact. Conformance tests in progress (agent).
- 2026-07-03: M7 CORE DONE (commit 6334409) — health states, degraded reads via verified reconstruction with
  mark-and-retry, data/parity rebuild under live IO (sim caught the rebuilding-parity-must-take-deltas bug).
  4 new sim suites green; 130 host tests total.
- 2026-07-03: M8 CORE DONE (65c771c) — scrub with hash-evidence-gated arbitration; sim suites green.
- 2026-07-03: M9 DONE — deterministic fuzz harness (`fuzz_one`: random geometry + crash/corrupt/fail-rebuild/
  workload phases, adopting block-contract oracle, full audits at every phase boundary). Found and fixed two
  REAL gaps: (1) recovery now heals blocksum entries lost to torn table pages (a page spans many intent
  regions, so clean-region hashes were collateral of dirty-page tears); (2) scrub now lets UNKNOWN-hash members
  serve as present shards, since repairs are gated on reconstruction matching the mismatched member's stored
  hash. 5000 adversarial seeds pass in 25s. Canary (deliberate write hole via `canary-skip-intent` feature) is
  provably caught. justfile: fuzz / fuzz-repro / soak / fuzz-canary. Deferred to backlog: schedule-level ddmin
  minimization (seeds are already tiny repro tokens) and cargo-fuzz parser targets (nightly toolchain; M10 tier).
- 2026-07-03: M7+M8 DONE (cafa343) — fail/replace/scrub wired through coordinator (background rebuild/scrub
  drivers on the executor, counted as inflight), RPC + CLI + status extensions; VM degraded/scrub conformance
  2/2 green, array regression 4/4. M10 launched (dm-flakey/dm-dust nightly tier + docs finalization).
- 2026-07-03: M10 DONE — nightly dm fault tier: dm-flakey EIO storm (member fails as designed, replace +
  rebuild + scrub 0-unrecoverable) PASS; dm-dust SKIPs with a clear message (6.8 arm64 kernel ships no dust
  module; test body gated for kernels that do) with a direct-corruption scrub fallback PASS; no leaked dm/loop
  resources. DESIGN.md implementation status rewritten to as-built + explicit deferred list; README recipe
  table + final status. ALL MILESTONES M0-M10 COMPLETE.
