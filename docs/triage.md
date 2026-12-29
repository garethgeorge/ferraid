# Issue Triage & Right-Sizing Rules

> **Scope:** Severity rubric (`S0`–`S3`), plain-English reporting standards, and anti-bloat right-sizing rules for bugs, audit findings, and proposed fixes.  
> **Owned Crates / Entry Points:** Workspace-wide (reviews, audits, bug reports, PR planning).  
> **Related Docs:** [README.md](README.md) · [invariants.md](invariants.md) · [reusable-components.md](reusable-components.md) · [AGENTS.md](../AGENTS.md)

Every audit finding, bug report, and fix proposal in Ferraid is ranked strictly by **Real-World Blast Radius × Trigger Likelihood** — never by how intricate a code path looks or how interesting an edge case sounds.

## 1. Severity Rubric (`S0`–`S3`)

| Level | Name | Plain-English Bar | Action |
|---|---|---|---|
| **S0** | **Data Loss / Silent Corruption** | Can silently corrupt user data or parity, wipe the wrong disk (without `--force`), or lose writes the OS confirmed were saved to disk (`fsync`) during normal use or any realistic single fault (power cut, dead drive, daemon crash). | **Stop-ship / fix immediately.** Must land with a regression test or automated bug-injection self-test (canary). |
| **S1** | **Broken Core Workflow / Avoidable Downtime** | Breaks a primary documented workflow (create, adopt, boot, read/write, rebuild, scrub, grow, replace), breaks default systemd boot ordering (`ferraid@.service` failing `systemd-analyze verify`), returns bogus I/O errors to a healthy filesystem under normal load, or strands a pool in manual recovery after a common single fault. | **Fix before calling a milestone or release done.** |
| **S2** | **Secondary Tooling, Extra Safety Guards & Operational Bugs** | Bugs in diagnostics (`inspect-config`), optional systemd timers/alerts, best-effort CLI safety guards (such as catching encryption/volume layers like LUKS, LVM, or ZFS before `down`), wasted work (such as an unnecessary full resync), or rare multi-fault recovery friction — **zero data loss**. Always include **Likelihood** (`High`/`Medium`/`Low`/`Rare`) to separate everyday bugs from edge cases. | **Normal backlog**, ordered by effort vs. user pain. |
| **S3** | **Hygiene, Refactor Hazards & Optional Enhancements** | Code simplification, comment/doc drift, test-only `.img` edge cases, harmless internal cleanup ordering, or optional unbuilt future features (such as `Parity Swap`, hot `disk add` over IPC, or turbo write). | **Batch opportunistically** or defer. |

## 2. Classification Guardrails

1. **Best-effort / extra CLI safety guards are at most `S2`.** Missing checks on explicit stop or destructive commands (for example, `ferraid down` not noticing stacked LUKS/ZFS layers) are never `S0` unless a normal non-`--force` happy path silently destroys user data.
2. **Default service units vs. optional timers differ.** Default boot/service units (such as `ferraid@.service`) failing `systemd-analyze verify` or breaking boot ordering are `S1`; optional timers and alert hooks (`ferraid-notify.timer`, `ferraid-scrub@.timer`) stay `S2`.
3. **Conservative fail-safes are never `S0`.** Refusing to auto-sync and asking the operator to pick which config copy to trust (`pool recover --accept-replica`), or marking a parity disk failed rather than leaving parities silently inconsistent under stacked temporary errors, prevents silent corruption — classify any resulting friction as `S2` or `S3` based on likelihood.
4. **Diagnostics, optional timers/alerts, and perf tuning are at most `S2`** unless they break or corrupt the core I/O datapath.
5. **Plain-English impact first.** Every issue or audit entry must open with a 1–2 sentence explanation of what actually happens to a user or operator — understandable without reading the source — before referencing symbols, file paths, or internal terms.

## 3. Right-Sizing & Anti-Bloat Rules

Adding large amounts of new code, state, or heuristics to close a narrow gap often introduces *more* bug surface than the original gap.

1. **Match fix complexity to severity.** Do not add saved/network message fields, new tracking logic inside the main read/write path, or external subprocess/parsing dependencies for `S2` or `S3` items.
2. **Verify ripples and live signatures before estimating LOC.** Every proposed fix must name the actual files touched, confirm live helper signatures and return types, and list existing tests it invalidates. Any `S2` fix exceeding ~30 net prod LOC or touching more than 2 crates triggers an explicit **Shrink / Defer** check.
3. **Do not weaken tested fail-safes for `S2`/`S3` friction.** Never relax a verified consensus or durability invariant (such as strict sequence-number checks) just to avoid a rare operator prompt.
4. **Reuse before writing.** Check [reusable-components.md](reusable-components.md) first; prefer shrinking, deleting duplicate paths, or passing existing flags over introducing new helpers.
5. **Prefer fixes that delete more code than they add.** When two code paths drift apart, collapse them onto a single source of truth rather than patching both.
6. **Allow explicit "Defer / Won't Fix".** If a fix's complexity, fragility, or regression risk exceeds the real-world risk of the gap, record it as deferred or won't-fix with a one-line rationale instead of forcing a speculative patch.
7. **Keep regression tests proportional.** Only `S0`/`S1` fixes justify new always-on invariants or automated bug-injection self-tests (canaries); keep `S2`/`S3` tests compact and scoped to the diff. *(Exception: `AGENTS.md`'s mandatory minimized crash files and `REGRESSION_SEEDS` entries for any `fuzz_*` or `sim_*` failure always apply.)*
