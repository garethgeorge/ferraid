# Runtime, Planning, IPC & System Contracts

> **Scope:** Cross-crate and external contracts governing `BlockDev` / `UringDev`, `ublk`, device ownership & assembly, unified planning/preflight, dual-socket NDJSON IPC & telemetry, CLI/TUI output & errors, and `systemd` / `udev` / `tmpfiles.d` integration.  
> **Owned Crates / Entry Points:** `crates/ferraid-core/src/blockdev.rs`, `crates/ferraid-proto`, `crates/ferraid-datapath/src/{io/,ublk/,disk/}`, `crates/ferraid-control`, `crates/ferraid-cli`, `packaging/`.  
> **Related Docs:** [architecture.md](architecture.md) · [invariants.md](invariants.md) · [formats-and-metadata.md](formats-and-metadata.md) · [reusable-components.md](reusable-components.md)

## 1. `BlockDev`, `AlignedBuf` & `UringDev` Contract

- **`BlockDev` (`crates/ferraid-core/src/blockdev.rs`):**
  - Methods: `len_bytes() -> u64`, `io_align() -> u32`, `async fn read_at(&self, off, &mut AlignedBuf)`, `async fn write_at(&self, off, &AlignedBuf)`, `async fn flush(&self)`.
  - `off` and `buf.len()` must be multiples of `io_align()` (`DevError::InvalidRange` otherwise).
  - `write_at` returning `Ok` means **accepted** (possibly in volatile write cache); durability requires a subsequent `flush()` completing.
  - `DevError::is_fatal()` is `true` strictly for `Dead | Io { transient: false, .. }`. Transient `Io { transient: true, .. }` (e.g., `EAGAIN`, `EINTR`) is retryable and never fails a disk.
- **`AlignedBuf` / `BufPool` / `ScratchPool`:**
  - `BLOCK_ALIGN = 4096`; backing allocation never reallocates or moves (stable pointer for `io_uring`).
  - Reused buffers from `BufPool` / `ScratchPool` have **undefined** (previously initialized) contents — callers must fully overwrite before reading or submitting partial writes.
  - `PooledBuf<'a>` returns buffers to `ScratchPool` on `Drop` via `try_borrow_mut()`.
- **`UringDev` (`crates/ferraid-datapath/src/io/uring_dev.rs`):**
  - Constructible only from `AnyExclusiveBacking` (`UringDev::from_exclusive`, `open`, `open_exclusive`), making live `O_DIRECT | O_EXCL` + `flock` impossible to bypass.
  - `slice(base, len)` shares `Rc<File>` and `UringReactor` without reopening; validates `io_align` multiples and bounds.
  - `io_align = backing.logical_bs().max(512)` (block geometry validated by `io::backing_geometry` for power-of-two `512..=65536`; regular files default to `512`/`4096`).
  - Short I/O (`want != 0 && res != want`) maps to fatal `DevError::Io { errno: EIO, transient: false }`.
  - Futures must be polled to completion; dropped mid-flight slots become `OpSlot::Orphaned`, and early teardown calls `UringReactor::cancel_and_drain()` before dropping buffers.

---

## 2. `ublk` Target & Recovery Contract

- **Same-ring wrapper (`crates/ferraid-datapath/src/ublk/{mod,ramdisk,passthrough,array_target}.rs`):**
  - `ublk/ramdisk.rs` (gated `test-utils`) preserves the proven `libublk` lifecycle ordering; production `array_target.rs` and `passthrough.rs` wrap `run_ublk_queue` rather than rewriting it.
  - `basic_ublk_params` always sets `UBLK_PARAM_TYPE_BASIC` and `UBLK_ATTR_VOLATILE_CACHE` (plus `UBLK_ATTR_READ_ONLY` when read-only).
  - **No discard/TRIM:** `UBLK_PARAM_TYPE_DISCARD` is omitted; `array_target` and `passthrough` reject `UBLK_IO_OP_DISCARD` and `UBLK_IO_OP_WRITE_ZEROES` (`-EROFS` if read-only in `array_target`, else `-EINVAL`).
  - **Bounds hardening:** `checked_io_range` (ramdisk) and `handle_io` (array/passthrough) validate checked byte math and `bytes <= io_buf.len()`, clamping read copy lengths. `FLUSH` succeeds even with `start_sector = u64::MAX`.
- **`UBLK_F_USER_RECOVERY` crash reattach:**
  - Uses `USER_RECOVERY_FLAGS = UBLK_F_USER_RECOVERY | UBLK_F_USER_RECOVERY_REISSUE`; if rejected by kernel, falls back to basic `ADD_DEV`, surfaces `PoolWarning::UserRecoveryUnavailable`, and removes `ublk.json`.
  - Writes `ublk.json` via `on_pre_start` **strictly before** `UBLK_U_CMD_START_DEV` so udev never races vdev startup.
  - On restart (strictly after recovery finishes), `validate_recovery_table` checks `schema_version == 3`, `pool_guid`, `config_hash_hex()`, vdev count, labels, sizes, and distinct non-negative `dev_id`s; `verify_quiesced_vdev_params` verifies `UBLK_S_DEV_QUIESCED`, exact size, `UBLK_ATTR_READ_ONLY`, and `logical_bs_shift`.
  - On stale/corrupt/partial table or reattach failure, runs two-phase `kill_dev` → `del_dev_async_with_fallback` (sync `del_dev` fallback only on `EOPNOTSUPP` / `EINVAL` / `-524`). Non-`ENODEV`/`ENOENT` errors keep `ublk.json` intact and fail; otherwise `ublk.json` is removed and fresh vdevs attach.
  - Cold seam `UblkCtrlBackend` (`KernelUblkBackend` vs `MockUblkKernel` in `crates/ferraid-datapath/src/ublk/mock.rs`) enables full host-tier lifecycle testing.

---

## 3. Device Ownership, Discovery & Assembly Contract

- **Centralized opens (`crates/ferraid-datapath/src/disk/device.rs`):**
  - `ExclusiveBacking<M: AccessKind>` (`ReadOnly` / `ReadWrite`) and `AnyExclusiveBacking` (`Ro` / `Rw`): on block devices, `O_CLOEXEC | O_DIRECT | O_EXCL` plus udev-tolerant `flock(LOCK_EX | LOCK_NB)`; on regular files, `O_CLOEXEC` + `flock`. Post-open `fstat` guards against path swaps (`BackingOpenError::DeviceChanged`). Destructive APIs require `ExclusiveBacking<ReadWrite>` at compile time.
  - `InspectBacking`: strictly lockless `O_RDONLY | O_CLOEXEC | O_DIRECT` on block devices (`O_RDONLY | O_CLOEXEC` on files) — zero `flock`, zero `O_EXCL`.
  - `BackingRef<'a>`: read-only handle view borrowed from `InspectBacking` or `ExclusiveBacking`, exposing `as_file`, `identity`, `key` (`DeviceKey::{Block(maj, min), File(dev, ino)}`), and `dev_num`.
- **Discovery (`disk/probe.rs`, `disk/device.rs`):**
  - Unified `ScanConfig` (`extra_dirs`, `FERRAID_SCAN_DIRS_ENV = "FERRAID_SCAN_DIRS"`, test-only `include_sys_block` gated under `#[cfg(any(test, feature = "test-utils"))]`) always scans `/sys/block` whole block devices **UNION** `extra_dirs` (filtering `ram*`, `zram*`, `ublkb*`, `fd*`, `sr*`, and zero-sector devices), resolving safe `dm/name` → `/dev/mapper/<name>` verified by `DeviceKey`, and deduplicating by `DeviceKey`. Explicitly supplied `extra_dirs` fail loudly when missing/unreadable (`ScanConfig::validate_extra_dirs` / `probe_disks`); individual unreadable or zero-size entries (e.g. `EACCES` when unprivileged) are skipped consistently at `debug` level.
  - Three probe branches: kernel partition leaf (never parses inner GPT or locks parent; `verify_kernel_partition_in_gpt` returns `KernelPartitionIdentity` including verified `len_bytes`), whole disk/image GPT (`read_gpt_any_lbs` / `try_read_gpt_any_lbs`, `SliceOrigin::GptVirtual`), or raw `config.img`. Direct `/dev/disk/by-partuuid/<uuid>` lookups are restricted to partition-leaf fallback (only when `scan.includes_sys_block()` is true) and dedicated intent-partition resolution.
  - **Shadowed held-disk suppression (`suppress_shadowed_held_disks`, `ProbedDisk.has_holders`):** Drops slices and config replicas on held backing block devices (`has_holders == true`, e.g. `loop0` underneath `dm-0`) whenever the exact same GPT `part_uuid` or `meta_part_uuid` is already exposed by an unheld upper device (`!has_holders`). Unshadowed held pool disks are preserved so Phase 2 surfaces `O_EXCL` / `KernelExclusiveBusy` instead of misreporting them as missing. Held backing devices (`disk.has_holders`) are also excluded from `ResumeCandidate` rebuild spares (`disk/assemble/resume.rs`).
- **Pool selection & locality (`disk/select.rs`):**
  - `select_by_pool_selector` enforces 3 strict tiers: (1) exact `array_name`, (2) exact full GUID (dashed or hex, case-insensitive), (3) unique `>= 4`-char hex GUID prefix. Empty selectors always return `PoolSelectError::NotFound`.
  - `classify_pool_locality`: `Local` (`>= 1` valid authenticated `config.img` matching `array_guid`), `LocalCorrupt` (file(s) present, zero valid), or `Foreign` (no file).
- **Pure identity binding (`disk/identity_bind.rs`):** Zero-I/O 1-to-1 bijection matching `MemberMeta::part_uuid` against `CandidateDevice::part_uuid`. Rejects `FERRAID_META` / `FERRAID_INTENT` for all roles and `FERRAID_PARITY` for data; rejects shrunk devices (`dev_len_bytes < usable_bytes`); rejects duplicate candidates and ambiguous members.
- **Two-phase assembly (`disk/assemble/`):**
  - `phase1_lockless_consensus` → `open_pool_locked` → `open_offline_pool` / `open_offline_pool_with_lock` (returns `OfflinePool` carrying `FileDev` + `locks`, runs `roll_forward` if R/W), `assemble_for_daemon` (upgrades to `UringDev`, checks `--allow-missing-disks` — already-committed `MemberState::Failed` data or parity members assemble held-failed without `--allow-missing-disks` whether present or absent, while absent `MemberState::Ok` members are all collected via `collect_missing_ok_members` and fail closed with overridable `AssembleError::MissingMembers { overridable: true, .. }` — collects `ResumeCandidate`s excluding `disk.has_holders`), or `inspect_pool_readonly` (lockless inspection / import preview).
  - **Missing-member policy (`AssembleError::MissingMembers`):**
    - `up` / `serve` / `pool import` / `pool recover`: list **all** missing `MemberState::Ok` members (in canonical data-then-parity order), overridable via `--allow-missing-disks` (`overridable: true`).
    - Offline mutations (`disk add`, `disk remove`, `pool rename`, `disk rebind`): list all missing `MemberState::Ok` members (excluding removed/rebound target) via `PoolView::require_ok_members_present` / `require_ok_members_present_excluding` and **hard-refuse** (`overridable: false`) with `MISSING_MEMBERS_HARD_RESOLUTION` guidance (reconnect, `ferraid disk fail`, or `ferraid disk replace`).
  - Operator conflict recovery (`disk/assemble/recovery.rs`): `inspect_replicas_for_recovery` / `open_replicas_for_recovery` share lockless RO `collect_recovery_replicas` (rejecting duplicate `MetaPartUuid`s before opening), bypassing `ConfigMirror::read_agree` for `ferraid pool recover --accept-replica <target>` (accepting member label, `host`/`host:0`/`config.img`, `disk:<uuid>`, UUID, or device path; binds `(accepted_id, accepted_doc.payload_hash)` into plan fingerprint; commits via `ConfigMirror::force_adopt` at `max_observed_seqno + 1` with `parent_hash = accepted.payload_hash`).
  - If whole-disk `O_EXCL` hits `EBUSY` on a `!has_config` member, `assemble/resolve.rs` falls back to `/dev/disk/by-partuuid/<uuid>` (`try_open_partition_leaf_for_member`).
  - **`RebindDiskOp::apply` lock reuse (`crates/ferraid-control/src/admin/pool_admin/rebind.rs`):** Reuses already-held `OfflinePool::locks` handles (via `RebindTargetLock::PoolLock`) when a rebind target matches a locked pool member's `DeviceKey`, avoiding self-`flock` deadlock on swap/chain rebinds.

---

## 4. Unified Planning, Preflight & Confirmation Contract

- **Preflight (`crates/ferraid-datapath/src/disk/preflight.rs`):**
  - `probe_foreign_signatures` is strictly read-only (`pread`), detecting Ferraid metadata, MBR, GPT, filesystems (XFS, ext2/3/4, btrfs, LUKS1/2, ZFS), LVM2 PV, and mdadm.
  - `assess_target_policy(inspected, role: TargetRole, opts: PreflightOpts) -> TargetAssessment` returns `{ impacts: Vec<PlanImpact>, required: ConfirmFlags, outcome: Result<PlannedAction, PlanError> }` (`TargetRole::{DataAdd, Parity, DataReplace}`; `PlannedAction::{CreateFreshGpt, AdoptZeroTouch, FormatTarget}`).
  - `SignatureSummary::blocks_adopt()` blocks `--keep-existing-data` on `has_ferraid || has_lvm2 || has_mdadm || has_legacy_mbr`.
  - `ensure_unmounted_and_unheld` / `check_mounts_and_holders_for_backing` enforce active mounts/holders unconditionally — **never overridable by `--force`**.
  - `ensure_not_pool_member` (called by `grow.rs::plan_add` in both `AddDisksOp::preview` and `apply`) inspects GPT partition UUIDs (Primary/Backup + 4096 B fallback on regular files) and kernel partition UUID (`lookup_kernel_partition_for_dev` when `backing.is_partition()`) against `part_uuid`, `meta_part_uuid`, and `intent_part_uuid()` in `ArrayMeta::members`, refusing with `PlanError::PreFlightFailed` unconditionally — **never overridable by `--force`**, even when `extra_dirs` is empty.
  - `VerifiedTarget<M: AccessKind>` is the single-open capability token returned by `preflight_and_lock<M>`, `preflight_locked_backing`, and `verify_locked_inspected`.
- **Stateless plan fingerprinting (`crates/ferraid-datapath/src/disk/planner.rs`):**
  - `fingerprint_plan` hashes domain tag `b"ferraid-plan-fp-v2\0"`, `Option<Guid>`, `config_seqno`, and `FingerprintTarget` (`Devices` sorted/deduped by `DeviceKey`, `Member`, `MissingPath`, or `PoolAction`) with XXH3-128 into 32 lowercase hex chars. Never hashes freshly generated GPT UUIDs.
  - `PlanError`: `StalePlan(ConflictReason)`, `MissingConfirmation(String)`, `InvalidAction(String)`, `PreFlightFailed(String)`, `ForeignMember { device, detail }`.
- **Error precedence:**
  - `verify_stateless_plan`: checks `target_fingerprint` and `config_seqno` **first** (`StalePlan`), then `check_confirmations` (`--keep-existing-data`/`--force`, then `--force`, then case-insensitive `--confirm-pool`).
  - `verify_plan_and_outcomes` (`crates/ferraid-control/src/admin/op.rs`): with `expected: Some(&plan)`, runs `verify_expected_plan` (`StalePlan` then `MissingConfirmation`) *before* `enforce()`; with `expected: None`, runs `enforce()` *before* `check_confirmations`.
  - `ImportPoolOp::apply` (`LocalCorrupt`, `!force`, `expected.is_some()`): checks `StalePlan` locklessly *before* taking RW locks or staging host files.
- **Online vs offline mutations:**
  - **Online (`admin.sock` `PreviewPlan -> Execute`):** `PlanAction` (`crates/ferraid-proto/src/rpc.rs`) accepts strictly `DiskFail { disk }`, `DiskReplace { disk, new_dev }`, and `DiskReattach { disk }`; offline actions fail deserialization.
  - **Offline (`OfflineOp`, `crates/ferraid-control/src/admin/op.rs`):** `preview() -> confirm -> apply(Some(&plan))` (or single-pass `op.apply(None)` in `run_offline_op` when `--yes && !--dry-run`, keeping all lock-held guards, `ensure_not_pool_member`, and confirmation checks enforced; `--dry-run` always runs `preview()`) implemented by all 8 offline mutating commands: `CreatePoolOp`, `AddDisksOp`, `RemoveDiskOp`, `ImportPoolOp`, `RebindDiskOp`, `RenamePoolOp`, `RecoverPoolOp`, `WipeDisksOp`.
  - **Raw-disk / `zfs-import-cache` hazard:** Never mount or auto-import raw backing disks directly while managed by ferraid — route all filesystem/pool access through `/dev/ublkb*` or `/dev/disk/by-ferraid/<pool>/<member>`. When running ZFS atop ferraid vdevs, disable `zfs-import-cache.service` or use `cachefile=none` so raw backing partitions are never auto-imported underneath parity.
- **Confirmation & discovery flags (`crates/ferraid-cli/src/cli.rs`):** Global repeatable `--scan-dir <DIR>` merged with `:`-separated `FERRAID_SCAN_DIRS` (`status` and `pool list` always scan, silently skipping `EACCES` when unprivileged, while live local `status <pool>` fast-paths via `discover_local_pools` after `ScanConfig::validate_extra_dirs()`). Action flags: `--dry-run`, `-y`/`--yes`, `--force` (only on verbs consuming it; conflicts with `--keep-existing-data` on `pool create` and `disk add`), `--keep-existing-data`, `--allow-missing-disks` (`up`/`serve`/`pool import`/`pool recover`), `--clear`/`--precleared` (`disk add --data`; mutually exclusive, `--precleared` conflicts with `--keep-existing-data` and warns in plan impact), `--parity` (`disk add --parity`), `--host-only-config` (`pool create`), `--accept-replica <target>` (`pool recover`), `--confirm-pool` (`disk wipe`), `--trust-existing-parity` (`pool import`), `--wipe-metadata` (`disk remove`).

---

## 5. Dual-Socket Unix IPC, Wire Protocol & Telemetry Contract

Defined in `crates/ferraid-proto/src/{rpc,status,telemetry,sampler}.rs` and `crates/ferraid-control/src/control/ipc/`.

- **Framing & limits:**
  - `PROTOCOL_VERSION = 1`.
  - **NDJSON** (one newline-delimited JSON object per request and reply — **not** length-prefixed binary framing), strictly **single-request / single-reply**.
  - Pre-decode `WireHeader { protocol_version, id? }` check returns `RpcErrorCode::UnsupportedVersion` before deserializing `WireRequest`.
  - `MAX_FRAME_BYTES = 1 MiB` (enforced incrementally by `CappedLineAcc` on both server and client).
  - Independent budgets: `MAX_ADMIN_CONNS = 16`, `MAX_MON_CONNS = 48`.
  - Timeouts: `IO_TIMEOUT = 5 s` (client `execute` uses `60 s`; `events` uses `wait_ms + 5 s`), `MAX_LONG_POLL_WAIT = 30 s`, `PROBE_TIMEOUT = 500 ms`, `CACHED_STREAM_TTL = 2 s`.
- **Dual-socket authorization (filesystem permissions, NO `SO_PEERCRED`):**
  - Authorization is enforced by kernel Unix-socket permissions at `connect(2)` time plus a dispatch-time role allowlist — Ferraid does **not** use `SO_PEERCRED`.
  - `admin.sock` (`0600`) → `SocketRole::Admin` (all RPCs).
  - `mon.sock` (`0660 root:ferraid-mon`; falls back to `0600` with a warning if the group is missing or `chown` fails) → `SocketRole::Observer` (only `req.is_read_only()`; everything else returns `RpcErrorCode::PermissionDenied`).
  - `IpcClient::read_only` / `connect_read_only` try `admin.sock` first and fall back to `mon.sock` on `PermissionDenied` or `NotFound`.
  - `prepare_socket_path` refuses non-sockets and probes existing sockets with `Ping` (only `ConnectionRefused` counts as stale).
- **RPC operations:**
  - Read-only (inline on `ferraid-ipc` against `PeekHandle`): `Ping`, `Status`, `Events { since_seq, limit, wait_ms }` (stateless `WaitEvents` parking on `PeekHandle::listen_events()`), `TelemetryHistory { since_uptime_ms, limit }`.
  - Admin (offloaded via `smol::unblock`): `Scrub { verify_only }`, `JobControl { target_op, action: Cancel|Pause|Resume }`, `Stop { force, timeout_ms }`, `PreviewPlan { action }`, `Execute { action, expected_fingerprint, expected_seqno, confirm }`.
- **Responses, errors & conflicts:**
  - `RpcResponse`: `Pong`, `Status(StatusInfo)`, `Events`, `TelemetryHistory`, `Plan(ActionPlan)`, `Accepted { job }`, `Ok`, `Conflict(ConflictReason)`, `Error { code: RpcErrorCode, message }`.
  - `RpcErrorCode`: `InvalidRequest`, `PermissionDenied`, `UnsupportedVersion`, `NotFound`, `AlreadyRunning`, `Conflict`, `InvalidState`, `IoError`, `Internal`.
  - `ConflictReason`: `MountedVdevs`, `PoolLocked`, `StalePlan`, `ForeignPoolNotImported`.
- **Status & telemetry:**
  - `StatusInfo`: `{ version, pid, boot_id, uptime_ms, status: ArrayStatus, disk_os, vdevs: Vec<VdevStatus>, recent_events, last_sweep: Option<LastSweepSummary> }` (capped to `RECENT_EVENTS_COUNT = 10`; `last_sweep` persisted off-array in `last_sweep.json` with `ScrubReport::repaired_bytes`). `VdevStatus` always requires `dref: DiskRef`.
  - `JobHandle { kind, boot_id, job_id }` polled via `ArrayStatus::poll_job`; `JobTerminalState`: `Succeeded | Cancelled | Interrupted | Failed { message }`.
  - Bounded rings (`coordinator/peek.rs`): `EVENT_RING_CAP = 256` (tracks `missed`), `TELEMETRY_RING_CAP = 120` (1 s samples, response capped at `TELEMETRY_FRAME_BUDGET_BYTES = 512 KiB`).
  - Pure math (`ferraid-proto/src/{telemetry,sampler}.rs`, zero wall clock / `std::fs`): `LatencyHist` (24 log2-µs buckets, `u128` interpolated `p50_us` / `p99_us`), `DevIoClassHist`, `write_amp_x100` (`None` if `guest_write == 0`), `RateWindow` (`WINDOW = 8`, drops anchor on `pause()`), and `TelemetrySampler` (resets cleanly on `boot_id` / vdev-set / replacement changes). OS-side `build_status_info` (`pool_service/lifecycle.rs`) supplies `Instant::now()` and single-pass `/proc/self/mountinfo` reads.

---

## 6. CLI Output, Error Classification, TUI & System Integration

- **Exit codes & error classification (`crates/ferraid-control/src/control/errors.rs`):**
  - `ExitClass`: `Ok = 0`, `Error = 1`, `Attention = 2` (degraded, rebuilding, warnings, mismatch, rebuild read errors, cancelled/interrupted job — `classify_completed_job` delegates directly to `CompletedJob::is_failed()` / `is_attention_worthy()`), `Conflict = 3` (mounted vdevs, locked pool, stale plan, foreign pool).
  - `classify_error` walks `anyhow::Error::chain` via `downcast_ref` **only** (Pass 1: typed domain errors; Pass 2: `std::io::Error`; default `(Error, Internal)`), producing `(ExitClass, RpcErrorCode)` and `StructuredError`.
- **JSON envelope (`crates/ferraid-cli/src/output.rs`):**
  - Never uses `#[serde(flatten)]` on the outer envelope (avoids colliding with `StatusInfo::status`).
  - `0`/`2`: `CliJsonEnvelope<T>` = `{ "status": "ok"|"attention", "exit_code": 0|2, "data": <T> }`.
  - `1`/`3`: `CliJsonErrorEnvelope` = `{ "status": "error"|"conflict", "exit_code": 1|3, "error": StructuredError }` (emitted to stdout under `--json`; human errors go to stderr, rendering `error: {missing_err}` via `format_missing_members_error_body` on `AssembleError::MissingMembers` and a `Table`-formatted conflict replica table with `--accept-replica` hint on `ConfigStoreError::conflict_replicas()`).
  - For `AssembleError::MissingMembers`, `StructuredError` populates `reason: "missing_members"`, `pool`, `missing_members`, and either `override_flag: "--allow-missing-disks"` (when `overridable` is `true`) or `resolution: MISSING_MEMBERS_HARD_RESOLUTION` (when `overridable` is `false`).
- **Terminal & Prometheus rendering (`crates/ferraid-cli/src/render/`):** `RenderStyle` honors `NO_COLOR`, `--color=never`, `--plain`, `!isatty(1)`, and `TERM=dumb`/empty with clean ASCII fallback (`[OK]`, `[WARN]`, `[RUN]`, `[FAIL]`, and deduplicated newline progress in `ProgressReporter` without `\r` or Unicode blocks). `Table` aligns columns with ANSI-aware `visible_len`. `ProgressReporter` uses `RateWindow`. `ferraid status --format prometheus` (`render/prometheus.rs`) emits OpenMetrics/Prometheus text across sole-pool and `--all` with `# HELP`/`# TYPE` once per metric family, escaped label values (`disk_labels`), cumulative `LatencyHist::bucket_upper_bound_us` histograms (`+Inf`, `_sum`, `_count`), and byte-based intra-region recovery progress ratio (leaving `--json` untouched).
- **Member display & event payloads:** Canonical `format_member_display` / `format_member_display_opt` (`crates/ferraid-core/src/meta.rs`), `MemberMeta::display_name`, and `MemberStatus::display_name` format member identities as `<label> (<12-hex>)` (e.g. `data-1 (56bd782a408e)`, directly usable in follow-up member selectors). Optional backwards-compatible `guid` (and `disk` on job lifecycle events) fields carry member identity on `EventKind::{DiskFailed, FailurePersisted, IntentDegraded, JobStarted, JobPaused, JobResumed, JobFinished}` and `JobOutcome::Rebuild`.
- **Interactive TUI (`ferraid top`, feature `tui`, `crates/ferraid-cli/src/tui/`):**
  - Per-pool pollers seed up to 120 samples from `telemetry_history` and reconnect with 500 ms backoff (`200 ms` long-poll slices). Pure `AppState` / `render_dashboard` (tested with `ratatui::backend::TestBackend`).
  - Keybindings: `q` / `Ctrl+C` quit, `Esc` close drawer or quit, `Up`/`k` & `Down`/`j` select disk, `Enter` toggle latency drill-down, `1`/`2`/`3` window (`30s`/`60s`/`120s`), `e` toggle events filter, `Tab` switch pool.
  - Admin keys (`s` scrub, `v` verify, `p` pause/resume, `c` cancel) are blocked with `READ_ONLY_NOTICE` on `mon.sock` or `PermissionDenied` and open `ConfirmModal` where **only `y`/`Y` confirms** (`n`, `N`, `Esc`, and `Enter` cancel; auto-dismisses below `20x10`).
- **System integration (`packaging/`):**
  - `packaging/systemd/ferraid@.service`: `Type=notify`, `After=local-fs.target systemd-udev-settle.service`, `EnvironmentFile=-/etc/default/ferraid`, `ExecStart=/usr/bin/ferraid serve %i`, `RuntimeDirectory=ferraid`, `RuntimeDirectoryPreserve=yes`, `Restart=on-failure`, `WatchdogSec=30s`, `TimeoutStartSec=infinity`, `TimeoutStopSec=330s`, `KillMode=process`, `OOMScoreAdjust=-500`. Pure-Rust `sd_notify` (`crates/ferraid-control/src/control/systemd.rs`, supports filesystem and `@abstract` sockets); `WatchdogGuard` pings `CoordHandle::heartbeat` every `(WATCHDOG_USEC / 3000).clamp(100, 10_000)` ms. Because of `After=local-fs.target`, `/etc/fstab` entries for ferraid vdevs must specify `x-systemd.requires=ferraid@<guid>.service,x-systemd.after=ferraid@<guid>.service,nofail`.
  - `packaging/systemd/ferraid-scrub@.service` & `ferraid-scrub@.timer`: monthly `ferraid scrub --verify-only %i` with `EnvironmentFile=-/etc/default/ferraid` (background I/O pacing runs inside `ferraid-coord`, not this CLI client).
  - `packaging/systemd/ferraid-notify.service` & `ferraid-notify.timer`: 5-minute health monitor executing user-configured `FERRAID_NOTIFY_CMD` (`/etc/default/ferraid`) on `ferraid status --all --plain` exit-code transitions (`1`/`2`/`3` alert, `0` recovery), debounced via atomic `/run/ferraid/notify.state` (with `prev=${prev:-0}` empty-file guard).
  - `packaging/tmpfiles.d/ferraid.conf`: creates `/run/ferraid` (`0755`), `/run/ferraid/pools` (`0755`), `/var/lib/ferraid` (`0750 root:ferraid-mon`), `/var/lib/ferraid/pools` (`0750 root:ferraid-mon`).
  - `packaging/sysusers.d/ferraid.conf`: declares the `ferraid-mon` system group (`g ferraid-mon -`).
  - `packaging/udev/90-ferraid.rules`: triggers `/usr/bin/ferraid internal udev-link %k` on `ublkb*` `add|change`; `udev-link` performs zero block-device I/O (reads only `<run_dir>/pools/*/ublk.json` and `meta.json`).
  - **Unit installation & missing-unit detection:** Root-level POSIX `install.sh` runs Plan → Preflight (`preflight_dest_dirs` checks writability of all target parent directories before building, downloading, or writing any files) → Execute to install the binary and all `packaging/` templates across local source checkouts, extracted release tarballs, and piped `curl | sh` GitHub Release / `--from-source` flows (verifying `SHA256SUMS` before extraction, refusing to shadow distro units under `/usr/lib/systemd/system` or `/lib/systemd/system` without `--force`, falling back from read-only `/etc/{udev/rules.d,tmpfiles.d,sysusers.d}` to `/usr/local/lib/...`, rewriting `/usr/bin/ferraid` to `${PREFIX}/bin/ferraid`, and skipping `sudo`/reloads under `--destdir`), and `packaging/bundle.sh` builds the release tarball, standalone `install.sh` copy, and `SHA256SUMS` (there is no built-in installer subcommand in `ferraid`). `crates/ferraid-control/src/control/systemd.rs` provides stat-only `unit_installed_in` / `is_ferraid_service_unit_installed()` checking `SYSTEMD_UNIT_SEARCH_PATHS` (all 5 standard paths, following symlinks via `is_file()`, zero subprocesses) plus shared `missing_service_unit_remediation(pool, pool_guid)` pointing to `./install.sh`, `packaging/systemd/ferraid@.service`, and `--foreground` / `ferraid serve`. Post-`pool create` and post-`pool import` append a human-only missing-unit hint via `append_missing_systemd_unit_hint` (`crates/ferraid-cli/src/cli_offline.rs`) without changing `--json` envelopes.
- **`ferraid up`, `ferraid down` & access-denied diagnostics:** Default `up` (without `--foreground`) fast-paths already running/unreachable local pools via `discover_local_pools` (falling back to `discover_all_pools` for stopped local or foreign pools), delegates to `systemctl start ferraid@<pool_guid_hex>.service`, refuses explicit CLI `--scan-dir` (pointing to `FERRAID_SCAN_DIRS` in `/etc/default/ferraid` or `--foreground`), and rejects runtime override flags (`--allow-missing-disks`, `--read-only`, `--intent-log-dir`, `--by-ferraid-dir`, `--intent-error-policy`); exit `5` `UNIT_NOT_FOUND` calls `format_systemctl_start_error` → `missing_service_unit_remediation` advising `./install.sh` (`packaging/systemd/ferraid@.service` + udev/tmpfiles/sysusers rules) or `ferraid up --foreground <pool>` / `ferraid serve <pool_guid>`. `down` checks mounted vdevs (exit `3` unless `--force`) and active stacked block holders via `sysfs_holders` (returning `RpcErrorCode::Conflict` / exit `3` unless `--force`), waits for `StopPhaseKind::Complete` and then waits for `pool.lock` release (`wait_for_pool_lock_release`) so back-to-back `down && up` or offline commands do not race exiting workers, probes `pool.lock` + `ublk.json` on premature disconnect (`StopOutcomeUnknown`), and supports `--force` orphan cleanup strictly under `PoolLockGuard`. When local pool discovery finds no match due to `EACCES` on `<run_dir>/pools` or `<host_config_dir>`, `match_pool_in_list_or_access_denied` / `resolve_live_pool` return typed `LocalPoolAccessDenied` (`RpcErrorCode::PermissionDenied`, exit `1`) pointing to `sudo` or `sudo usermod -aG ferraid-mon $USER` (matching `RpcClientError::PermissionDenied`).
- **Shared byte formatting:** `ferraid_control::control::pool_service::human_bytes` is the canonical formatter (re-exported by `crates/ferraid-cli/src/render/units.rs`).
