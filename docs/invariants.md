# Ferraid Invariants & Falsifiability Matrix

> **Scope:** Load-bearing correctness, durability, config replication, concurrency, memory, ownership, and hygiene invariants across the workspace.  
> **Owned Crates / Entry Points:** `crates/ferraid-parity`, `crates/ferraid-core`, `crates/ferraid-datapath`, `crates/ferraid-control`, `crates/ferraid-sim`.  
> **Related Docs:** [architecture.md](architecture.md) · [formats-and-metadata.md](formats-and-metadata.md) · [contracts.md](contracts.md) · [testing.md](testing.md)

Every invariant below is structured as **Invariant → Why / Failure Mode → Code Anchor → Enforcer** so changes to a module immediately surface what must hold and which test, canary, or static guard verifies it.

---

## 1. Data, Parity & Trust Model

### Data disks are always ground truth
- **Invariant:** Ferraid stores no per-block content hashes. Recovery and `scrub` never modify data disks to match parity; on inconsistency, `scrub` rewrites parity from data (refused while degraded). `verify` never writes or flushes, and runs while degraded when `healthy_parity > missing_data` (`ArrayCore::can_verify`, `ParityCode::verify_subset`, e.g. `P >= 2` with 1 failed data disk).
- **Why / Failure Mode:** Plain independently mountable data disks cannot carry inline checksums; overwriting healthy data from stale/corrupt parity would destroy user filesystems.
- **Code Anchor:** `crates/ferraid-core/src/array/{scrub,verify,sweep}.rs`, `crates/ferraid-core/src/array/mod.rs` (`can_verify`), `crates/ferraid-core/src/array/recover.rs` (`flush_writable_parity` never flushes data), `crates/ferraid-parity/src/codec.rs` (`verify_subset`).
- **Enforcer:** `crates/ferraid-sim/tests/sim/recovery/scrub_consistency.rs` (incl. `sim_degraded_verify_checks_remaining_syndromes_read_only_on_p_ge_2`, `sim_mid_sweep_geometry_failure_clears_slot_so_next_sweep_starts_at_zero`), `crates/ferraid-test/tests/conformance/core/degraded_scrub_conformance.rs` (`degraded_scrub_adopts_backing_corruption`).

### Positional `GF(2^8)` slot stability & persisted `io_align`
- **Invariant:** `DataSlot` is strictly `0..=254` (`MAX_DATA_SLOT = 254`; slot `255` rejected because `2^255 == 2^0 == 1`). `ArrayMeta::members` order is canonical and positional. Shorter data disks contribute implicit zeros past `len_bytes()` up to `parity_cover = align_up(max_data_len, meta.io_align)`. `required_parity_len_aligned` rounds up to `io_align.max(1)` (bytewise `GF(2^8)` parity). Final partial sweep chunks clamp via `ArrayCore::clamp_step_span` and `clamp_to_unhealthy_data_boundary`. `ArrayMeta::validate` requires parity `usable_bytes` to align to `meta.io_align` while keeping `MIN_IO_ALIGN` (512 B) alignment for data members (preserving mixed 512e+4Kn pools). `ArrayCore::new` requires live members' lengths to align to each member's `io_align()` (and `MIN_IO_ALIGN` for absent/failed slots); `replace_disk_at_cursor` requires the replacement length (and fixed data member length) to align to the replacement's `io_align()`.
- **Why / Failure Mode:** Reordering slots or deriving `io_align` from currently attached disks (e.g., booting degraded without a 4Kn disk) changes parity coefficients or `parity_cover` and silently corrupts reconstruction; unaligned live member lengths fail `O_DIRECT` tail reads.
- **Code Anchor:** `crates/ferraid-parity/src/lib.rs`, `crates/ferraid-core/src/meta.rs` (`ArrayMeta::io_align`, `validate`), `crates/ferraid-core/src/layout.rs` (`SWEEP_CHUNK_BYTES`, `required_parity_len_aligned`), `crates/ferraid-core/src/array/mod.rs` (`ArrayCore::new`, `clamp_step_span`, `clamp_to_unhealthy_data_boundary`, `lock_range`), `crates/ferraid-core/src/array/rebuild.rs` (`replace_disk_at_cursor`).
- **Enforcer:** `crates/ferraid-parity/tests/c_reference_compat.rs` (`prop_*` against Intel ISA-L), `crates/ferraid-parity/tests/parity_suite.rs` (`prop_*`), `fuzz_parity`, `crates/ferraid-test/tests/conformance/core/geometry_and_multiparity_conformance.rs`.

### Data-first write, parity-first rebuilding & transient parity rollback
- **Invariant:** On healthy writes, `ArrayCore::write` writes the data disk strictly before writing any parity disk; on degraded/rebuilding writes (`degraded_write_locked`), parities are written strictly *before* any `Rebuilding` data spare (failing the spare on any post-parity write error, even transient). If a parity write fails with a transient error, healthy writes reverse `apply_delta` across written parities and roll back concurrently, while `missing_data == 1` (`P >= 2`) degraded writes run `rollback_degraded_parities` (trying an unwritten strictly-`Healthy` parity to reconstruct `old_vdev`, else failing either split written parities or unwritten writable parities + `Rebuilding` spare to prevent silent online divergence), pinning `regions` in `RegionDirtyTracker::unsettled` and returning `Err`.
- **Why / Failure Mode:** Writing parity before healthy data, writing a `Rebuilding` spare before parity, or leaving surviving parities split between `OLD` and `NEW` silently corrupts data or parity after partial failures.
- **Code Anchor:** `crates/ferraid-core/src/array/mod.rs` (`ArrayCore::write`, `degraded_write_locked`, `rollback_degraded_parities`), `crates/ferraid-core/src/array/dirty_tracker.rs` (`unsettled`).
- **Enforcer:** `crates/ferraid-sim/tests/sim/array/array_consistency.rs`, `crates/ferraid-sim/tests/sim/recovery/degraded_rw_and_self_heal.rs`, `crates/ferraid-sim/tests/sim/sweep/sweep_fault_policy.rs`, `fuzz_array_core`, `REGRESSION_SEEDS` (`crates/ferraid-sim/tests/sim/array/fuzz_smoke.rs`).

---

## 2. Write-Hole & Durability Ordering

### Mark-dirty durable before write
- **Invariant:** Every `writable_parity()` member's `IntentLog` must have all covered regions durably marked dirty (`flush()` completed) *before* `ArrayCore::write` issues any data or parity write.
- **Why / Failure Mode:** A power cut mid-RMW without a durable dirty bit skips that region during crash recovery, creating a silent parity write hole.
- **Code Anchor:** `crates/ferraid-core/src/array/mod.rs` (`mark_regions_dirty`), `crates/ferraid-core/src/intent.rs` (`mark_dirty`, `persist`).
- **Enforcer:** Canary `canary-skip-intent` (`canary_write_hole_is_caught`), `crates/ferraid-sim/tests/sim/sweep/crash_recovery_sweep.rs`, `crates/ferraid-test/tests/dm_soak.rs`.

### Data write errors are never swallowed (seamless failover only when parity covers)
- **Invariant:** A failed `data_lease.write` in `ArrayCore::write` aborts immediately before any parity disk is written and fails the disk on fatal errors; it seamlessly falls back to `degraded_write_locked` only when the error is fatal *and* `missing_data <= num_healthy_parity`, otherwise propagating `Err` to the caller.
- **Why / Failure Mode:** Returning `Ok` after a failed data write without durably updating covering parity causes silent data loss once the caller assumes acceptance.
- **Code Anchor:** `crates/ferraid-core/src/array/mod.rs` (`data_lease.write`, `degraded_write_locked`).
- **Enforcer:** Canary `canary-ignore-write-error` (`canary_swallowed_write_error_is_caught`).

### Flush-before-clear via unforgeable proof, failed-data persistence barrier & unflushed-failed-data fence
- **Invariant:** Dirty intent bits may only be cleared by `settle()` or `clear_idle()` after `flush_all_writable()` succeeds (minting the private zero-sized `AllWritableFlushedProof`), and never when `has_unflushed_failed_data()` is true (`DataDiskManager::{write_epoch, flushed_epoch}`). `VdevOp::Flush` and clean-shutdown `CoordState::on_settle` call `ensure_failed_data_persisted` strictly *before* replying `0` or running `core.settle()`, and `on_housekeeping_tick` holds off `run_idle_clear` while `unpersisted_failed_data_guids()` is non-empty. `clear_idle()` also re-checks `write_gen` and `RegionClearGate::try_begin_clear(r)` before clearing each region.
- **Why / Failure Mode:** Clearing a dirty bit while data/parity writes sit in volatile cache or before a runtime-failed data disk is durably marked `MemberState::Failed` in `ConfigMirror` creates a silent write hole or lets the next boot falsely mount the stale disk as `Healthy`.
- **Code Anchor:** `crates/ferraid-core/src/array/mod.rs` (`AllWritableFlushedProof`, `settle`, `clear_idle`, `clear_idle_page_on_parity`), `crates/ferraid-core/src/disk/data.rs` (`write_epoch`, `flushed_epoch`), `crates/ferraid-core/src/array/dirty_tracker.rs` (`RegionClearGate`), `crates/ferraid-datapath/src/coordinator/{admin_ops,guest_io,mod}.rs` (`ensure_failed_data_persisted`, `unpersisted_failed_data_guids`).
- **Enforcer:** Canary `canary-clear-idle-no-flush` (`canary_clear_idle_write_hole_is_caught`), `clear_idle_batches_per_bitmap_page_and_preserves_eligibility_on_partial_transient_err` (`crates/ferraid-core/src/array/mod.rs`), `crates/ferraid-datapath/src/coordinator/tests.rs` (`on_settle_persistence_barrier_persists_runtime_failed_data_before_clearing_dirty_bits`), `crates/ferraid-test/tests/dm_faults/dm_lifecycle.rs` (`dm_clear_idle_ticker`).

### Never clear dirty bits on a `Rebuilding` parity disk
- **Invariant:** `clear_idle()` and `settle()` collect candidates and clear dirty bits strictly on `healthy_parity()` (`Healthy && !intent_degraded`), never on `Rebuilding` parity disks.
- **Why / Failure Mode:** A rebuilding parity disk still lacks consistent parity in un-rebuilt regions; clearing its dirty bits prematurely hides inconsistent regions across a crash.
- **Code Anchor:** `crates/ferraid-core/src/array/mod.rs` (`healthy_dirty_region_union`, `clear_idle_region_on_parity`).
- **Enforcer:** Canary `canary-rebuilding-parity-clear` (`canary_rebuilding_parity_clear_is_caught`).

### External intent-log `EIO` never fails a healthy parity disk
- **Invariant:** Fatal I/O errors on an `IntentLocation::External` (`intent_*.img`) latch RAM-only `intent_degraded = true` (reporting all regions dirty, forcing `was_clean_shutdown() == false`, turning clears/clean-shutdown into no-ops) without failing the parity disk. Under `ExternalIntentErrorPolicy::DegradeIntent` writes continue; under `FailClosed` clean-region writes fail while parity stays `Healthy`. By contrast, `IntentLocation::OnDisk` fatal intent errors *do* fail the parity disk (dropping both `dev` and `intent`).
- **Why / Failure Mode:** Failing a healthy parity disk due to host-filesystem `EIO`/`ENOSPC` needlessly degrades array redundancy.
- **Code Anchor:** `crates/ferraid-core/src/disk/parity.rs` (`IntentLocation`, `ExternalIntentErrorPolicy`).
- **Enforcer:** Canary `canary-offarray-fail-parity-on-intent-eio` (`canary_offarray_fail_parity_on_intent_eio_is_caught`), `crates/ferraid-sim/src/fuzz/phases/intent_and_recover.rs`.

### Absent-parity `parity_epoch` fencing on degraded R/W boot
- **Invariant:** Booting R/W with `--allow-degraded` when an `MemberState::Ok` parity member is absent must durably commit `ArrayMeta::fence_absent_parity_for_rw_degraded` (marking it `Failed` and bumping its `parity_epoch`) *before* any guest write runs. `ConfigUpdateOutcome::InDoubt` (0 durable replicas) fails boot. `IntentParams::matches_expected` rejects mismatched `parity_epoch` on reopen, and `compute_resume_plan` restarts parity rebuild from zero on epoch mismatch.
- **Why / Failure Mode:** Replugging a stale parity disk that missed degraded writes would pass identity checks and silently serve corrupted reconstruction.
- **Code Anchor:** `crates/ferraid-core/src/meta.rs` (`fence_absent_parity_for_rw_degraded`, `bump_all_parity_epochs`), `crates/ferraid-core/src/intent.rs` (`IntentParams::matches_expected`), `crates/ferraid-core/src/rebuild_state.rs` (`compute_resume_plan`), `crates/ferraid-datapath/src/coordinator/boot.rs` (`fence_absent_parity_at_boot`).
- **Enforcer:** Canary `canary-stale-parity-epoch` (`canary_stale_parity_epoch_is_caught`), `crates/ferraid-sim/tests/sim/intent/stale_parity_epoch.rs`, `prop_compute_resume_plan_invariants`, `crates/ferraid-test/tests/conformance/metadata_and_discovery.rs` (`degraded_rw_stale_parity_fence_vs_read_only`).

### Recovery strictly precedes guest I/O & clears only the allowlist
- **Invariant:** `attach_or_recover_vdevs` runs strictly after `boot.waiter` reports recovery completion; guest I/O during recovery triggers `debug_assert!` and returns `-EIO`. Recovery recomputes dirty-union regions across all writable parities (protecting against pre-persist parity self-fail or external `intent_degraded` across power cuts — e.g. `disk add --parity` marks only the new parity all-dirty while existing clean parities receive identical bytes from ground-truth data), flushes writable parity (`ParityFlushedProof`), and clears only the positive `recovered_clean` allowlist (excluding regions pinned in `unsettled` due to unrecoverable bytes).
- **Why / Failure Mode:** Serving guest I/O against unrecovered dirty regions or clearing an unrecoverable region's dirty bit hides parity inconsistency.
- **Code Anchor:** `crates/ferraid-control/src/control/pool_service/lifecycle.rs`, `crates/ferraid-datapath/src/coordinator/boot.rs`, `crates/ferraid-core/src/array/recover.rs`.
- **Enforcer:** `crates/ferraid-sim/tests/sim/recovery/recovery_unsettled_dirty.rs`, `crates/ferraid-sim/tests/sim/intent/intent_and_partial_boot.rs`, `crates/ferraid-test/tests/dm_faults/dm_lifecycle.rs` (`dm_kill9_during_initial_recovery`).

---

## 3. Config Replication & Assembly Safety

### Monotonic `next_seqno` advanced before write
- **Invariant:** `ConfigMirror::try_update_reporting_failed` advances `next_seqno` strictly before writing `1 - live_slot` and never reuses a sequence number after an `InDoubt` or partial commit.
- **Why / Failure Mode:** Reusing a seqno lets a volatile page from an earlier `InDoubt` attempt collide with a later transaction carrying divergent content across replicas.
- **Code Anchor:** `crates/ferraid-core/src/config_store.rs` (`ConfigMirror::try_update_reporting_failed`).
- **Enforcer:** Canary `canary-config-reuse-seqno` (`canary_config_reuse_seqno_is_caught`), `fuzz_config_2pc`, `crates/ferraid-sim/tests/sim/config/config_2pc_chaos.rs`.

### 1-phase uniform commit, lazy-probe resilience & `InDoubt` barrier
- **Invariant:** Writes go directly to `1 - live_slot` + `flush()` across all active replicas (disks first, then host), advancing `rep.ab` strictly after `flush()` succeeds (setting `rep.ab = None` on write-ok / flush-err so subsequent updates re-probe). Per-replica lazy-probe errors on `ab == None` skip only that replica (`target_slots[i] = None`) so surviving peers still commit; `Aborted` (preserving `next_seqno`) occurs only when zero replicas probe or write cleanly. `InDoubt` (0 durable replicas, `>= 1` written) never advances in-RAM `current` / `seqno` and leaves `next_seqno` advanced.
- **Why / Failure Mode:** Advancing `rep.ab` before `flush()` risks overwriting the sole durable slot on power loss; aborting on a single dead `ab == None` replica unnecessarily fails degraded boots.
- **Code Anchor:** `crates/ferraid-core/src/config_store.rs` (`ConfigMirror::try_update_reporting_failed`, `roll_forward_reporting_failed`).
- **Enforcer:** `fuzz_config_2pc`, `crates/ferraid-sim/tests/sim/config/config_2pc_chaos.rs`, `lazy_probe_error_and_post_probe_epoch_overflow_preserve_next_seqno`.

### Uniform consensus, retired exclusion & single `parent_hash` rule
- **Invariant:** Disk and host replicas are treated uniformly (no disk-vs-host precedence or silent host overwrite). Disk replicas not in `best.meta`'s active `MemberState::Ok` config-bearing set are warned and **excluded** from `ConfigMirror::replicas`. Any equal-`seqno` hash divergence returns `ConfigStoreError::Diverged { seqno, replicas }`. An active replica (disk OR host) at `older.seqno < best.seqno` auto rolls forward **only** when `older.seqno + 1 == best.seqno && older.payload_hash == best.parent_hash`; any `parent_hash` mismatch or active lag `>= 2` seqnos returns `ConfigStoreError::LineageDiverged { older_seq, newer_seq, replicas }`. `Host(0)` read `EIO` is tolerated only when at least one disk replica (or another host replica) exists.
- **Why / Failure Mode:** Overwriting a lagging or divergent replica without proof of direct ancestry risks silently reverting a newer decision or masking split-brain; retaining retired/failed disks in `mirror_replicas` would mutate them on subsequent updates and mask `SingleConfigCopy`.
- **Code Anchor:** `crates/ferraid-core/src/config_store.rs` (`read_agree_tagged`, `ConfigStoreError::conflict_replicas`, `ConfigMirror::force_adopt`).
- **Enforcer:** `fuzz_config_2pc`, `fuzz_config_slots`, `crates/ferraid-sim/tests/sim/config/config_chaos.rs`, `crates/ferraid-sim/tests/sim/config/config_store.rs`, `crates/ferraid-sim/tests/sim/parser_contracts.rs`.

### Two-phase assembly TOCTOU verification & `--accept-replica` lock order
- **Invariant:** Phase 1 is strictly lockless and never creates `config.img`. Phase 2 claims only active `Ok` replicas (`phase1_allowed_disk_meta_uuids`), re-reads GPT or kernel partition metadata directly from each held exclusive fd (`BackingStore::verify_claimed_slice` → `AssembleError::DeviceDrift`), and verifies Phase 2 `(seqno, meta)` matches Phase 1 (`check_phase_drift` → `AssembleError::ConfigDrift`). Recovery via `--accept-replica` (`disk/assemble/recovery.rs`) acquires `PoolLockGuard`, inspects candidates locklessly RO via `collect_recovery_replicas` (rejecting duplicate `MetaPartUuid`s before opening), locks only the required disk set (active RW; non-active accepted RO) in ascending `DeviceKey` order with slice + TOCTOU re-read checks, and stages/locks host `config.img` strictly last.
- **Why / Failure Mode:** Hot-swapped devices, stale kernel partition tables, or out-of-order RW opens between scan and open would bind the wrong member, violate global lock order, or mutate retired disks.
- **Code Anchor:** `crates/ferraid-datapath/src/disk/assemble/{phase1,backing_store,resolve,recovery}.rs`.
- **Enforcer:** `fuzz_assemble`, `sim_assemble_for_daemon_and_resume_candidates`, `crates/ferraid-test/tests/conformance/metadata_and_discovery.rs` (`dm_verify_claimed_kernel_partition_drift`, `dm_assemble_rejects_standalone_meta_partition_leaf`), `crates/ferraid-control/src/admin/pool_admin/tests.rs`.

### Validate `SealedPage` semantics before comparing A/B epochs
- **Invariant:** `AbPair::open_parsed` validates the XXH3-128 trailer *and* full `SealedRecord::parse_wire` invariants (magic, version, role, zeroed reserved bytes, non-zero GUIDs, geometry, bounds) on *both* slots before comparing epochs. Ties break to slot `0` (A).
- **Why / Failure Mode:** A corrupted or maliciously crafted higher-epoch page with a valid checksum would otherwise mask the intact older slot.
- **Code Anchor:** `crates/ferraid-core/src/format/sealed.rs`, `crates/ferraid-core/src/format/ab_pair.rs`.
- **Enforcer:** `fuzz_sealed_page`, `fuzz_config_page`, `fuzz_intent_log`, `fuzz_rebuild_state`, `crates/ferraid-sim/tests/sim/parser_contracts.rs`.

---

## 4. Concurrency, Memory, `ublk` & `io_uring` Safety

### `ferraid-core` purity & no `RefCell` borrow across `.await` or `wake()`
- **Invariant:** Zero `spawn`, wall clock, OS entropy, `HashMap` order dependence, or `Drop` durability side effects inside `ferraid-core`. Never hold a `RefCell` borrow across `.await` or `Waker::wake()`.
- **Why / Failure Mode:** Ambient time/entropy breaks bit-identical deterministic simulation; borrows held across `wake()` panic with `BorrowMutError` on inline re-entrant wakes.
- **Code Anchor:** `crates/ferraid-core/src/sync/waiters.rs` (`WaitCell`, `WakeBatch`), `crates/ferraid-core/src/sync/range_lock.rs` (`RangeWakeBatch`, `MAX_RETAINED_SCRATCH`), `crates/ferraid-core/src/sync/async_mutex.rs`, `crates/ferraid-sim/src/exec.rs` (`MAX_INLINE_REENTRANT_DEPTH = 4`).
- **Enforcer:** `fuzz_sync_reentrant`, `fuzz_array_core`, all `ferraid-sim` suites (re-entrant waking enabled by default).

### Drain-all I/O futures & fixed-address `AlignedBuf`
- **Invariant:** `AlignedBuf` never reallocates or moves its 4096-aligned backing memory. Once polled, every device I/O future must be polled to completion using drain-all combinators (`sync::join::{join2, join_array, join_opt_array}`) — never short-circuiting `try_join` or `select!`. On early teardown, `UringReactor::cancel_and_drain()` submits `AsyncCancel` and waits for all `Submitted`/`Orphaned` slots and doorbell reads before dropping buffers.
- **Why / Failure Mode:** Kernel `io_uring` holds raw pointers to borrowed buffers; dropping an active future causes use-after-free.
- **Code Anchor:** `crates/ferraid-core/src/blockdev.rs`, `crates/ferraid-core/src/sync/join.rs`, `crates/ferraid-datapath/src/io/uring_dev.rs` (`OpSlot::Orphaned`, `cancel_and_drain`).
- **Enforcer:** `crates/ferraid-datapath/src/coordinator/tests.rs`, `crates/ferraid-test/tests/dm_faults/` and `dm_soak.rs`.

### Global lock ordering
- **Invariant:**
  - **Control/disk locks:** `PoolLockGuard` → `ExclusiveBacking` sorted by `DeviceKey` → host files.
  - **Core async locks:** `RegionClearGate` → `RangeLockTable` (all-or-nothing, never nested) → `IntentLog::persist_lock`.
  - **Shutdown/teardown:** Always two-phase `kill_dev` on all vdevs → join threads → `del_dev` (`del_dev_async_with_fallback`) to prevent AB-BA D-state deadlocks on mounted vdevs.
- **Why / Failure Mode:** Violating lock or teardown order causes deadlocks across concurrent admins, mounted filesystems, or quiesced `ublk` queues.
- **Code Anchor:** `crates/ferraid-control/src/control/pool_service/lifecycle.rs`, `crates/ferraid-core/src/array/mod.rs`, `crates/ferraid-core/src/sync/range_lock.rs`, `crates/ferraid-datapath/src/ublk/array_target.rs`.
- **Enforcer:** `crates/ferraid-control/tests/sim_pool_lifecycle.rs`, `crates/ferraid-test/tests/conformance/control_plane.rs` (`conformance_flock_exclusivity`, `conformance_ublk_user_recovery`).

### Zero writes on `--read-only` fatal read (sector self-healing gated off)
- **Invariant:** When `ArrayCore::is_read_only()` is true (set by `boot.rs` from `opts.read_only`), `heal_vdev_locked` skips rewrite/flush/verify-read sector self-healing, fails the disk preserving its original `IoOpKind::Read` error, and returns reconstructed bytes with zero device writes.
- **Why / Failure Mode:** Rewriting reconstructed sectors during `--read-only` boot violates zero-write semantics, could overwrite data from dirty unrecovered parity, and masks `Read(EIO)` with `Write(EBADF)` on `O_RDONLY` handles.
- **Code Anchor:** `crates/ferraid-core/src/array/mod.rs` (`ArrayCore::set_read_only`, `heal_vdev_locked`), `crates/ferraid-datapath/src/coordinator/boot.rs`.
- **Enforcer:** `crates/ferraid-sim/tests/sim/recovery/degraded_rw_and_self_heal.rs` (`sim_read_only_fatal_read_never_writes_and_preserves_read_error`), `crates/ferraid-test/tests/dm_faults/dm_faults.rs` (`dm_dust_silent_bad_sectors`).

### `SweepSlot` abort/cancel on failed or interrupted sweeps
- **Invariant:** `consistency_sweep_step` clears/aborts `SweepSlot` on `ArrayError::Geometry(_)` (while preserving transient `ArrayError::Dev` for core-level retries), and `resolve_sweep_outcome` calls `cancel_scrub()` / `cancel_verify()` on `StepJobOutcome::Failed` and `StepJobOutcome::Interrupted`.
- **Why / Failure Mode:** Leaving a stale `SweepSlot` cursor/counters after a terminated sweep would cause the next `verify`/`scrub` to silently skip `[0..cursor)` and carry over stale counts.
- **Code Anchor:** `crates/ferraid-core/src/array/sweep.rs` (`consistency_sweep_step`), `crates/ferraid-datapath/src/coordinator/admin_ops.rs` (`resolve_sweep_outcome`).
- **Enforcer:** `crates/ferraid-sim/tests/sim/recovery/scrub_consistency.rs` (`sim_mid_sweep_geometry_failure_clears_slot_so_next_sweep_starts_at_zero`).

### Algebraic slot handle ownership & `install_gen` lease gating
- **Invariant:** `DataSlotState::Failed`/`Absent` hold zero device handles (parity is authoritative; `FailedForRecovery` does not exist); `ParitySlotState::Failed`/`Absent` atomically drop both `dev` and `intent`. `DataLease<'a, D, const REQUIRE_HEALTHY: bool>` (`HealthyData` / `WritableData`) mirrors `ParityLease`. `install_gen` bumps only on `install_rebuilding` (preserved across `promote_rebuilding_to_healthy`).
- **Why / Failure Mode:** Prevents stale in-flight I/O completions or late errors from a retired handle from failing or corrupting metrics on a newly installed replacement spare.
- **Code Anchor:** `crates/ferraid-core/src/disk/data.rs`, `crates/ferraid-core/src/disk/parity.rs`, `crates/ferraid-core/src/disk/managed.rs`.
- **Enforcer:** `crates/ferraid-sim/tests/sim/recovery/degraded_rebuild.rs`, `crates/ferraid-sim/src/fuzz/phases/rebuild.rs`.

### `ublk/ramdisk.rs` preservation & `UBLK_ATTR_VOLATILE_CACHE`
- **Invariant:** Never rewrite the proven `libublk` same-ring lifecycle in `crates/ferraid-datapath/src/ublk/ramdisk.rs`; wrap it. `basic_ublk_params` always sets `UBLK_ATTR_VOLATILE_CACHE` (omitting it causes the kernel to treat the device as write-through and suppress guest `FLUSH` commands).
- **Why / Failure Mode:** Reordering `libublk` queue/ring calls breaks thread-local `io_uring` assumptions; missing `UBLK_ATTR_VOLATILE_CACHE` silently bypasses flush durability.
- **Code Anchor:** `crates/ferraid-datapath/src/ublk/ramdisk.rs`, `crates/ferraid-datapath/src/ublk/mod.rs` (`basic_ublk_params`), `crates/ferraid-datapath/src/ublk/array_target.rs`.
- **Enforcer:** `crates/ferraid-test/tests/conformance/core/ramdisk_conformance.rs`, `crates/ferraid-test/tests/conformance/core/passthrough_conformance.rs` (`passthrough_durability_smoke`), `crates/ferraid-test/tests/dm_faults/`.

---

## 5. Ownership, Planning & Code-Hygiene Guardrails

| Invariant | Code Anchor | Enforcer (Automated Guard Test) |
|---|---|---|
| All live/offline backing opens in `ferraid-datapath` and `ferraid-control` go through `disk::device::{ExclusiveBacking, AnyExclusiveBacking, InspectBacking}` (no raw `FileDev::open*`, `File::open`, `OpenOptions::new`, or `fs::write` outside explicit allowlist `device.rs`, `fs_atomic.rs`, `pool_lock.rs`, `ublk/passthrough.rs`) | `crates/ferraid-datapath/src/disk/device.rs` | `disk::device::tests::no_unwrapped_file_dev_opens_in_production` |
| Error classification walks `anyhow::Error::chain` via `downcast_ref` only — zero string matching on error messages across `proto`, `datapath`, `control`, `cli` (`NON_ERROR_VALIDATION_ALLOWLIST` is empty) | `crates/ferraid-control/src/control/errors.rs` (`classify_error`) | `control::errors::tests::no_error_string_matching_in_production` |
| No ephemeral ticket/audit/doc prefixes (`p0_`, `p1_10_`, `f1_`, `doc1_`, etc.) on `#[test]` / `#[tokio::test]` names | Workspace-wide `src/` and `tests/` | `control::errors::tests::no_ephemeral_ticket_prefixes_in_test_names` |
| Active mounts and sysfs holders block mutating target operations unconditionally — `--force` cannot bypass `ensure_unmounted_and_unheld` | `crates/ferraid-datapath/src/disk/preflight.rs` | `crates/ferraid-test/tests/conformance/metadata_and_discovery.rs` (`preflight_blocks_mounted_and_held_disks`) |
| Active pool member partition UUIDs (`part_uuid`, `meta_part_uuid`, `intent_part_uuid()`) block `disk add` unconditionally (GPT Primary/Backup + 4096 B regular-file fallback and kernel partition UUID), even under `--force` or empty `member_devices` | `crates/ferraid-datapath/src/disk/preflight.rs` (`ensure_not_pool_member`), `crates/ferraid-control/src/admin/pool_admin/grow.rs` (`plan_add`) | `ensure_not_pool_member_matches_payload_meta_intent_and_4kn_backup_gpt` (`crates/ferraid-datapath/src/disk/preflight.rs`), `add_data_disks_force_refuses_active_members_on_host_and_on_disk_placement` (`crates/ferraid-control/src/admin/pool_admin/tests.rs`) |
| `canary_*` tests in `sim_canaries.rs` must invoke only the default fuzzers (never call `ArrayCore::`, `ConfigMirror::`, or `SimDev::` directly) | `crates/ferraid-sim/tests/sim_canaries.rs` | `canary_tests_use_default_fuzzer_only` (`crates/ferraid-sim/tests/sim/array/fuzz_smoke.rs`) |
| `ChaCha8Rng` only inside `ferraid-sim` (`SmallRng` banned for cross-platform deterministic replay) | `crates/ferraid-sim/src/seed.rs` | Review & `sim_regression_seeds` bit-identical replay |

---

## 6. 7-Canary Falsifiability Matrix

Each feature flag in `crates/ferraid-core/Cargo.toml` (forwarded by `crates/ferraid-sim/Cargo.toml`) injects one deliberate mutation into production code. `just sim-canaries` compiles and runs each flag independently against `crates/ferraid-sim/tests/sim_canaries.rs` starting at seed `0xCA4A_0000` to prove the default fuzzers reliably catch every regression.

| Feature Flag | Test in `sim_canaries.rs` | Production Mutation Location | Invariant Violated |
|---|---|---|---|
| `canary-skip-intent` | `canary_write_hole_is_caught` | `crates/ferraid-core/src/array/mod.rs` (`ArrayCore::write`) — skips `mark_regions_dirty` | Write-hole mark-before-write |
| `canary-ignore-write-error` | `canary_swallowed_write_error_is_caught` | `crates/ferraid-core/src/array/mod.rs` (`ArrayCore::write`) — swallows `data_lease.write` error | Data write error propagation |
| `canary-clear-idle-no-flush` | `canary_clear_idle_write_hole_is_caught` | `crates/ferraid-core/src/array/mod.rs` (`clear_idle`) — mints fake `AllWritableFlushedProof` without flushing | Flush-before-clear ordering |
| `canary-rebuilding-parity-clear` | `canary_rebuilding_parity_clear_is_caught` | `crates/ferraid-core/src/array/mod.rs` (`clear_idle`, `clear_idle_region_on_parity`) — uses `writable_parity()` instead of `healthy_parity()` | Never clear `Rebuilding` parity dirty bits |
| `canary-config-reuse-seqno` | `canary_config_reuse_seqno_is_caught` | `crates/ferraid-core/src/config_store.rs` (`try_update_reporting_failed`) — reuses `seqno + 1` instead of `next_seqno` | Strictly monotonic config seqnos |
| `canary-offarray-fail-parity-on-intent-eio` | `canary_offarray_fail_parity_on_intent_eio_is_caught` | `crates/ferraid-core/src/disk/parity.rs` (`IntentLocation::External` fatal branch) — calls `mark_failed` on parity disk | External intent `EIO` degrades intent, never fails parity |
| `canary-stale-parity-epoch` | `canary_stale_parity_epoch_is_caught` | `crates/ferraid-core/src/meta.rs` (`fence_absent_parity_for_rw_degraded`) & `crates/ferraid-core/src/intent.rs` (`IntentParams::matches_expected`) — skips bump and check | Degraded R/W absent-parity epoch fence & stale replug rejection |

Additionally, `crates/ferraid-test/tests/dm_soak.rs` documents falsifiability under `--features ferraid-core/canary-skip-intent` with `FERRAID_SOAK_OPS_FILTER=kill9`.
