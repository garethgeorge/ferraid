# Reusable Components Catalog

> **Scope:** Canonical shared primitives, helpers, and test harnesses across all 9 crates — check here before writing a new helper.  
> **Owned Crates / Entry Points:** All workspace crates (`crates/ferraid-*`).  
> **Related Docs:** [architecture.md](architecture.md) · [invariants.md](invariants.md) · [contracts.md](contracts.md) · [testing.md](testing.md)

## 1. Buffers, Parity & Cooperative Sync (`ferraid-parity`, `ferraid-core`)

| Component & Canonical Path | Purpose / When to Use | Anti-Pattern / Forbidden Alternative |
|---|---|---|
| `ParityCode`, `DataSlot`, `ParityKind`, `xor_into` (`crates/ferraid-parity/src/lib.rs`, `codec.rs`) | Positional `GF(2^8)` P/Q/R encoding, `encode_delta`, `apply_delta`, `verify`, `reconstruct`, `reconstruct_subset` with zero steady-state allocs | Re-implementing XOR/RS loops or accepting unvalidated raw slot `u8`s (`255` is singular) |
| `BlockDev`, `AlignedBuf`, `BufPool`, `ScratchPool`, `PooledBuf`, `DevError` (`crates/ferraid-core/src/blockdev.rs`) | Monomorphized async I/O trait, 4096-aligned fixed-address buffers, and RAII variable-size pooling | `dyn BlockDev` on hot paths; reallocating I/O buffers; assuming reused `PooledBuf` bytes are zeroed |
| `sync::join::{join2, join_array, join_opt_array, opt_future}` (`crates/ferraid-core/src/sync/join.rs`) | Zero-alloc, stack-allocated, strictly **drain-all** concurrent future combinators for device I/O | Short-circuiting `try_join` / `select!` on `io_uring` futures (drops pending SQEs borrowing `AlignedBuf`) |
| `sync::async_mutex::AsyncMutex` (`crates/ferraid-core/src/sync/async_mutex.rs`) | Clock-free, cooperative, cancel-safe critical-section mutex (payload-free) | `smol` / `async-lock::Mutex` inside `ferraid-core` (calls `Instant::now()`, breaking deterministic sim) |
| `sync::range_lock::RangeLockTable` (`crates/ferraid-core/src/sync/range_lock.rs`) | Conflict-ordered FIFO exclusive interval lock over `Range<u64>` | Nesting two range locks, passing empty ranges, or rolling ad-hoc stripe lock maps |
| `sync::waiters::{WaiterSet, WakeBatch, WaitCell}` (`crates/ferraid-core/src/sync/waiters.rs`) | Borrow-safe waiter parking that guarantees `RefCell` borrows drop before `Waker::wake()` | Calling `waker.wake()` while holding a `RefCell` borrow |

## 2. Sealed Persistence, Identity & 2PC (`ferraid-core`)

| Component & Canonical Path | Purpose / When to Use | Anti-Pattern / Forbidden Alternative |
|---|---|---|
| `SealedPage`, `AbPair`, `PageRole` (`crates/ferraid-core/src/format/sealed.rs`, `ab_pair.rs`) | 4 KiB `[4080 B body \| 16 B XXH3-128]` page codec and validate-before-compare A/B slot manager | Reading metadata without `parse_wire` validation or comparing epochs before validating both slots |
| `ConfigPage`, `ConfigPayload`, `inspect_config_device` (`crates/ferraid-core/src/format/config_page.rs`) | Wire encoding/decoding and lockless read-only inspection of A/B config slots | Mutating `ConfigPayload` offsets without bumping `FORMAT_VERSION` |
| `ArrayMeta`, `MemberMeta`, `ConfigPlacement`, `Guid`, `PoolGuid`, `PartUuid`, `PayloadPartUuid`, `MetaPartUuid`, `IntentPartUuid`, `PoolName`, `ShortHex`, `ShortGuidEllipsis` (`crates/ferraid-core/src/meta.rs`) | Validated pool schema, canonical positional member ordering, non-zero typed UUIDs, zero-alloc short hex display | Reordering `ArrayMeta::members`; passing `PayloadPartUuid` where `MetaPartUuid` is required (`ReplicaId::Disk`) |
| `ConfigMirror`, `ReplicaId`, `ConfigUpdateOutcome`, `AssembleReport` (`crates/ferraid-core/src/config_store.rs`) | Two-phase commit replication with disk authority, lineage fork detection, and roll-forward recovery | Custom ad-hoc multi-replica writes; cancelling after Phase 2 begins; ignoring `InDoubt` |
| `IntentLog`, `IntentParams`, `IntentError`, `Bitset` (`crates/ferraid-core/src/intent.rs`, `bitset.rs`) | Per-parity durable-before-write dirty-region bitmap with LSB-first `Bitset` and O(1) popcount | Sharing one `IntentLog` across parity disks; calling `set_clean_shutdown` with dirty bits set |
| `RebuildState`, `RebuildResumeDecision`, `compute_resume_plan` (`crates/ferraid-core/src/rebuild_state.rs`) | Sealed off-array rebuild checkpoint and `(parity_epoch, clean_pause)` crash-resume fence | Resuming parity rebuilds without running `compute_resume_plan` against boot dirty regions |
| `ArrayLayout`, `align_up`, `align_down`, `required_parity_len_aligned` (`crates/ferraid-core/src/layout.rs`) | Pure integer positional geometry and alignment helpers | Recomputing `parity_cover` from live present disks instead of persisted `ArrayMeta::io_align` |
| `DataDiskManager`, `ParityDiskManager`, `IntentMeteredDev`, `DiskMetrics`, `CoreDiskError` (`crates/ferraid-core/src/disk/`) | Algebraic slot handle ownership, generation-gated self-failing I/O metering, external-intent policy | Storing wall-clock timestamps inside `ferraid-core` or letting stale handles mutate new spares |
| `ArrayCore`, `DataMemberInit`, `ParityMemberInit`, `SweepSlot`, `BoundedSample` (`crates/ferraid-core/src/array/`) | Pure RAID engine, ABA-safe resumable sweep slot, bounded mismatch/repair sample collector | Serving guest I/O before recovery completes; calling `settle()` during active recovery |
| `FileDev`, `flock_exclusive_nonblocking_udev_tolerant` (`crates/ferraid-core/src/file_dev.rs`) | Cold-path synchronous `BlockDev` over `File` + udev-tolerant `flock` | Using `FileDev` on ublk hot paths or calling `FileDev::open*` directly in `datapath`/`control` |

## 3. Device Ownership, Atomic FS & Storage Mechanics (`ferraid-datapath`)

| Component & Canonical Path | Purpose / When to Use | Anti-Pattern / Forbidden Alternative |
|---|---|---|
| `open_exclusive_backing`, `open_exclusive_backing_any`, `open_inspect_backing`, `ExclusiveBacking<M>`, `AnyExclusiveBacking`, `InspectBacking`, `BackingRef` (`crates/ferraid-datapath/src/disk/device.rs`) | Centralized `O_CLOEXEC \| O_DIRECT \| O_EXCL` + `flock` (or lockless RO) opens with compile-time RW gating | Direct `FileDev::open*`, `File::open`, `OpenOptions::new`, or `fs::write` (blocked by guard test) |
| `atomic_write`, `atomic_write_with_group`, `ensure_sized_regular_file`, `CreatedPathsGuard`, `remove_file_synced`, `read_json_opt`, `write_json_atomic`, `fsync_dir`, `mon_group_gid` (`crates/ferraid-datapath/src/disk/fs_atomic.rs`) | Crash-safe temp+fsync+rename writes, race-free `O_CREAT \| O_EXCL` creation with RAII rollback, zero-`unsafe` `/etc/group` lookup | Raw `fs::write`; `.exists()` TOCTOU pre-checks; `libc::getgrnam` |
| `PoolLockGuard`, `ensure_member_symlink`, `remove_pool_symlinks_for_pool`, `validate_safe_name`, `resolve_run_dir`, `write_ublk_table`, `read_ublk_table`, `update_ublk_table_config_hash` (`crates/ferraid-datapath/src/disk/pool_lock.rs`) | Per-pool `pool.lock` exclusivity, `/run/ferraid/pools/<guid>/` paths, `meta.json` / `ublk.json` schemas, `.pool_guid`-guarded symlinks | Ad-hoc PID files; unguarded symlink deletion; hardcoding `/run/ferraid` |
| `find_mounts_for_devs`, `parse_mountinfo_for_dev`, `parse_mountinfo_for_devs`, `stat_rdev`, `unescape_mountinfo` (`crates/ferraid-datapath/src/disk/mountinfo.rs`) | Kernel `(major, minor)` mount lookup with full octal unescaping and btrfs `/dev/` fallback | String matching `/proc/self/mounts` |
| `read_gpt`, `probe_gpt`, `try_read_gpt_any_lbs`, `write_gpt_layout`, `plan_member_gpt`, `plan_append_meta_partition`, `reread_partition_table` (`crates/ferraid-datapath/src/disk/gpt/`) | Pure-Rust UEFI GPT codec, CRC32 validation, Backup fallback, and layout planners | Shelling out to `sgdisk` / `parted` |
| `plan_gpt_member`, `commit_gpt_member`, `probe_zero_touch_member`, `prepare_spare_disk`, `format_parity_intent`, `open_parity_intent`, `wipe_member_slices_locked` (`crates/ferraid-datapath/src/disk/member_format/`) | Crash-safe member formatting, adoption, single-pass spare prep, all-dirty intent creation, and scoped wipe | Formatting an intent log without durable mark-all-dirty; bypassing `WipeScope` |
| `resolve_from_probed_disks`, `resolve_on_held_spare_or_partuuid`, `resolve_by_partuuid_link`, `verify_intent_header_owner`, `ParityDiskAnchor` (`crates/ferraid-datapath/src/disk/intent_resolve.rs`) | Unified `FERRAID_INTENT_TYPE_GUID` resolution, `OnDisk`/`External` classification, and header ownership verification | Opening `/dev/disk/by-partuuid/` without GPT type + header owner check |
| `probe_disks`, `probe_pools_in`, `select_pool`, `select_by_pool_selector`, `classify_pool_locality`, `bind_array_members` (`crates/ferraid-datapath/src/disk/{probe,select,identity_bind}.rs`) | Lockless `/sys/block` discovery, 3-tier selector resolution, locality classification, pure 1-to-1 identity binding | Child-partition expansion; 3-tree udev merging; auto-picking on empty selector |
| `assemble_for_daemon`, `open_offline_pool`, `inspect_pool_readonly`, `phase1_lockless_consensus` (`crates/ferraid-datapath/src/disk/assemble/`) | Two-phase lockless-consensus → exclusive-claim assembly with slice drift & config drift checks | Opening member disks individually or double-opening `O_EXCL` block devices |

## 4. Datapath I/O, Coordinator & `ublk` (`ferraid-datapath`)

| Component & Canonical Path | Purpose / When to Use | Anti-Pattern / Forbidden Alternative |
|---|---|---|
| `UringReactor`, `UringDev`, `MeteredUringDev`, `AtomicDiskTelemetry`, `AtomicIoClassHist`, `backing_geometry` (`crates/ferraid-datapath/src/io/`) | Coordinator `io_uring` reactor, windowed `BlockDev`, lock-free `IoClass` latency histograms, validated geometry ioctls | Blocking syscalls on `ferraid-coord`; `FileDev` on hot paths; mutexes on latency recording |
| `DoorbellChannel`, `EventfdDoorbell`, `QueueBridge`, `CoordHandle`, `wake_doorbell`, `PeekHandle`, `CoreSnapshot`, `BackgroundJob`, `JobRegistry`, `drive_step_job_with_hook` (`crates/ferraid-datapath/src/coordinator/`) | Edge-triggered eventfd IPC, offload wakeup, lock-free snapshot/event/telemetry peeking, cooperative pause/cancel step driver | Routing read-only status/events through the coordinator mailbox; polling loops; holding stripe locks across pause |
| `run_ublk_queue`, `UblkIoHandler`, `basic_ublk_params`, `spawn_ublk_device_with_teardown`, `del_dev_async_with_fallback`, `ArrayHandle`, `UblkCtrlBackend`, `MockUblkKernel`, `attach_or_recover_vdevs`, `force_delete_quiesced_vdevs_checked` (`crates/ferraid-datapath/src/ublk/`) | Monomorphized `libublk` queue wrapper, `UBLK_F_USER_RECOVERY` attach/reattach, deadlock-free two-phase teardown, host-tier mock kernel | Rewriting `ublk/ramdisk.rs`; synchronous `del_dev` on mounted vdevs; omitting `UBLK_ATTR_VOLATILE_CACHE` |

## 5. Planning, Wire Protocol, Control Plane & CLI (`ferraid-proto`, `ferraid-datapath`, `ferraid-control`, `ferraid-cli`)

| Component & Canonical Path | Purpose / When to Use | Anti-Pattern / Forbidden Alternative |
|---|---|---|
| `inspect_backing`, `assess_target_policy`, `TargetAssessment`, `VerifiedTarget`, `ensure_unmounted_and_unheld`, `ensure_not_pool_member` (`crates/ferraid-datapath/src/disk/preflight.rs`) | Single-probe signature/mount/holder inspection, Role×Signature policy matrix, and unconditional active-member UUID wipe guard | Ad-hoc signature probing or bypassing mount/holder/active-member checks with `--force` |
| `fingerprint_plan`, `verify_stateless_plan`, `check_confirmations`, `PlanError` (`crates/ferraid-datapath/src/disk/planner.rs`) | Stateless XXH3-128 anti-TOCTOU CAS and confirmation flag validation | Server-side plan sessions; checking confirmations before `StalePlan`; hashing fresh UUIDs |
| `OfflineOp`, `verify_plan_and_outcomes` (`crates/ferraid-control/src/admin/op.rs`) | Uniform `preview() -> confirm -> apply(Some(&plan))` trait for offline mutating verbs | Mutating disk/config outside `PoolLockGuard` + `ExclusiveBacking` |
| `WireRequest`, `WireResponse`, `RpcRequest`, `RpcResponse`, `RpcErrorCode`, `ConflictReason`, `PlanAction`, `ActionPlan`, `ConfirmFlags` (`crates/ferraid-proto/src/rpc.rs`) | Versioned pure NDJSON wire contract and online `PreviewPlan -> Execute` schemas | Adding offline actions to `PlanAction` or skipping pre-decode `WireHeader` version check |
| `StatusInfo`, `ArrayStatus`, `VdevStatus`, `JobHandle`, `JobTerminalState` (`crates/ferraid-proto/src/status.rs`) | Single shared status document and typed job outcome matching (`ArrayStatus::poll_job`) | Separate internal vs wire status structs; parsing job failure strings |
| `LatencyHist`, `RateWindow`, `TelemetrySampler`, `write_amp_x100` (`crates/ferraid-proto/src/telemetry.rs`, `sampler.rs`) | Clock-free histograms, pause-invariant windowed ETA, delta rate sampler | Mixing `Instant::now()` into `ferraid-proto` or duplicating rate math in `ferraid-cli` |
| `IpcClient`, `ipc::serve`, `CappedLineAcc` (`crates/ferraid-control/src/control/ipc/`) | Dual-socket NDJSON server (`admin.sock`/`mon.sock`) and fallback read-only client | Bypassing the 1 MiB frame cap or running mutations on the reactor thread |
| `classify_error`, `CliExitError`, `ExitClass`, `StructuredError` (`crates/ferraid-control/src/control/errors.rs`) | Typed `downcast_ref`-only error → `(ExitClass, RpcErrorCode, StructuredError)` mapping | Substring matching on `anyhow::Error` messages (blocked by guard test) |
| `CliJsonEnvelope`, `CliJsonErrorEnvelope`, `CommandOutcome`, `confirm_action_plan` (`crates/ferraid-cli/src/output.rs`, `cli.rs`) | Uniform nested `--json` envelopes and TTY-safe plan confirmation prompt | `#[serde(flatten)]` on outer JSON envelope; prompting on stdout |
| `RenderStyle`, `Table`, `ProgressReporter`, `units` (`crates/ferraid-cli/src/render/`) | `NO_COLOR`/`--plain`/ASCII-safe terminal formatting and ANSI-aware column widths | Hardcoding ANSI escapes or Unicode glyphs; skipping `visible_len` |

## 6. Deterministic Simulation & Host Test Utilities (`ferraid-core`, `ferraid-datapath`, `ferraid-control`, `ferraid-sim`)

| Component & Canonical Path | Purpose / When to Use | Anti-Pattern / Forbidden Alternative |
|---|---|---|
| `try_parse_seed_str`, `parse_seed_str`, `env_seed`, `env_u64`, `fnv1a_64`, `splitmix64`, `derive_stream_seed`, `SeedGuard` (`crates/ferraid-core/src/test_seed.rs`, `test-utils`) | Pure deterministic seed parsing (strict panic on malformed env var), substream derivation, panic-only `[seed-repro]` drop guard | Custom env seed parsers or silently falling back on malformed `FERRAID_TEST_SEED` |
| `extract_production_lines` (`crates/ferraid-datapath/src/test_support.rs`, `test-utils`) | Comment/char/lifetime/string-aware stripper for `#[cfg(test)]` items | Naive line-splitting at `#[cfg(test)]` (truncates later production code) |
| `short_tempdir`, `sample_member_status`, `sample_array_status`, `sample_status_info` (`crates/ferraid-control/src/test_support.rs`, `test-utils`) | `/tmp/fr-*` short tempdirs below Linux's 108-byte `SUN_LEN` for Unix sockets; status fixture builders | Creating Unix IPC sockets under deep `tempfile::tempdir()` paths |
| `SimDev`, `SimExecutor`, `substream`, `sim_test_seed`, `TestSeed`, `FuzzProfile` (`crates/ferraid-sim/src/`) | Deterministic fault-injecting block device, inline re-entrant executor, labeled `ChaCha8Rng` substreams | Using `SmallRng` or wall-clock time inside `ferraid-sim` |
| `define_fuzz_summary!` (`crates/ferraid-sim/src/summary.rs`) | Generates fuzz summary structs with `AddAssign` (sum or `[max]`) and labeled `Display` | Hand-rolled summary structs that silently drop new counters from output |
| `SimRig`, `assemble_sim_core`, `power_cut_all`, `try_drive`, `drive`, `check_parity`, `SimMirror` (`crates/ferraid-sim/src/testkit.rs`) | Single source of truth for assembling `ArrayCore<SimDev>` rigs (including `Absent`/`Failed`/`External`), driving futures, and auditing durable snapshots | Duplicating ad-hoc `ArrayCore<SimDev>` setup across `sim/` tests |

## 7. Root VM Conformance Harness (`ferraid-test`)

| Component & Canonical Path | Purpose / When to Use | Anti-Pattern / Forbidden Alternative |
|---|---|---|
| `scratch_base()` (`crates/ferraid-test/src/lib.rs`) | Returns `FERRAID_TEST_TMPDIR` or `/var/tmp` (real on-disk FS for `O_DIRECT` backing images) | Using `/tmp` (may be tmpfs in VMs and reject `O_DIRECT`) |
| `ArrayRig` (`crates/ferraid-test/src/array_rig.rs`) | Throwaway `ConfigPlacement::All` pool (`RIG_REGION_SIZE = 64 MiB`) with isolated `host_config_dir` and short `/tmp/fr-*` run dir | Sharing global `/var/lib/ferraid/pools` or `/run/ferraid` across tests |
| `DaemonChild`, `DaemonOpts` (`crates/ferraid-test/src/harness.rs`) | Spawns real `ferraid up --foreground`, parses socket/ublk output, supports graceful `stop()`, `kill9()`, and `kill9_preserve_quiesced()` | Raw `Command::spawn` without RAII teardown or quiesced-ublk cleanup |
| `LoopDev`, `DmDevice`, `dm_target_available`, `dm_flakey_drop_writes_table` (`crates/ferraid-test/src/harness.rs`) | RAII `losetup` (with `--partscan` / `--sector-size`) and `dmsetup` wrappers with retry loops on reload/drop | Leaking loop or device-mapper devices on test panic |
| `fs::{mkfs, mount, mount_loop_ro_slice, mount_ro_norecovery, xfs_repair_check, e2fsck_check, force_unmount}` (`crates/ferraid-test/src/fs.rs`) | RAII `MountGuard`, filesystem creation/checks, and post-`SIGKILL` cleanup | Manual `mount`/`umount` without drop guard |
| `workload::{run_workload, verify_workload, small_workload, exercise_vdev}` (`crates/ferraid-test/src/workload.rs`) | Write → `sync` → SHA-256 verification and post-restart byte-exact replay | Ad-hoc partial file checks without `sync` |
| `RamdiskProvider`, `PassthroughProvider`, `run_conformance_test` (`crates/ferraid-test/src/{device,conformance}.rs`) | Shared `mkfs` → `mount` → `run_workload` → `unmount` runner for ramdisk and passthrough targets | Duplicating filesystem conformance scaffolding |
