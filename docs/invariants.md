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
- **Invariant:** `DataSlot` is strictly `0..=254` (`MAX_DATA_SLOT = 254`; slot `255` rejected because `2^255 == 2^0 == 1`). `ArrayMeta::members` order is canonical and positional. Shorter data disks contribute implicit zeros past `len_bytes()` up to `parity_cover = align_up(max_data_len, meta.io_align)`. `required_parity_len_aligned` rounds up to `io_align.max(1)` (bytewise `GF(2^8)` parity). Final partial sweep chunks clamp via `ArrayCore::clamp_step_span` and `clamp_to_unhealthy_data_boundary`. `ArrayMeta::validate` requires parity `usable_bytes` to align to `meta.io_align` while keeping `MIN_IO_ALIGN` (512 B) alignment for data members (preserving mixed 512e+4Kn pools). `ArrayCore::new` requires live members' lengths to align to each member's `io_align()` (and `MIN_IO_ALIGN` for absent/failed slots); `replace_data_disk_at_cursor` and `replace_parity_disk_at_cursor` require the replacement length (and fixed data member length) to align to the replacement's `io_align()`.
- **Why / Failure Mode:** Reordering slots or deriving `io_align` from currently attached disks (e.g., booting degraded without a 4Kn disk) changes parity coefficients or `parity_cover` and silently corrupts reconstruction; unaligned live member lengths fail `O_DIRECT` tail reads.
- **Code Anchor:** `crates/ferraid-parity/src/lib.rs`, `crates/ferraid-core/src/meta.rs` (`ArrayMeta::io_align`, `validate`), `crates/ferraid-core/src/layout.rs` (`SWEEP_CHUNK_BYTES`, `required_parity_len_aligned`), `crates/ferraid-core/src/array/mod.rs` (`ArrayCore::new`, `clamp_step_span`, `clamp_to_unhealthy_data_boundary`, `lock_range`), `crates/ferraid-core/src/array/{data_rebuild,parity_sync}.rs` (`replace_data_disk_at_cursor`, `replace_parity_disk_at_cursor`).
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
- **Invariant:** Dirty intent bits may only be cleared by `settle()` or `clear_idle()` after `flush_all_writable()` succeeds (minting the private zero-sized `AllWritableFlushedProof`), and never when `has_unflushed_failed_data()` is true (`DataDiskManager::{write_epoch, flushed_epoch}`). `VdevOp::Flush` and clean-shutdown `CoordState::on_settle` call `ensure_failed_data_persisted` strictly *before* replying `0` or running `core.settle()`, and `on_housekeeping_tick` holds off `run_idle_clear` while `unpersisted_failed_data_guids()` is non-empty. `clear_idle()` also re-checks `write_gen` and `IdleClearGate::try_begin_clear(r)` before clearing each region.
- **Why / Failure Mode:** Clearing a dirty bit while data/parity writes sit in volatile cache or before a runtime-failed data disk is durably marked `MemberState::Failed` in `ConfigMirror` creates a silent write hole or lets the next boot falsely mount the stale disk as `Healthy`.
- **Code Anchor:** `crates/ferraid-core/src/array/mod.rs` (`AllWritableFlushedProof`, `settle`, `clear_idle`, `clear_idle_page_on_parity`), `crates/ferraid-core/src/disk/data.rs` (`write_epoch`, `flushed_epoch`), `crates/ferraid-core/src/array/dirty_tracker.rs` (`IdleClearGate`), `crates/ferraid-datapath/src/coordinator/{admin_ops,guest_io,mod}.rs` (`ensure_failed_data_persisted`, `unpersisted_failed_data_guids`).
- **Enforcer:** Canary `canary-clear-idle-no-flush` (`canary_clear_idle_write_hole_is_caught`), `clear_idle_batches_per_bitmap_page_and_preserves_eligibility_on_partial_transient_err` (`crates/ferraid-core/src/array/mod.rs`), `crates/ferraid-datapath/src/coordinator/tests.rs` (`on_settle_persistence_barrier_persists_runtime_failed_data_before_clearing_dirty_bits`), `crates/ferraid-test/tests/dm_faults/dm_lifecycle.rs` (`dm_clear_idle_ticker`).

### Never clear dirty bits on a `Syncing` parity disk
- **Invariant:** `clear_idle()` and `settle()` collect candidates and clear dirty bits strictly on `healthy_parity()` (`Healthy && !intent_degraded`), never on `ParitySlotState::Syncing` parity disks (replacement or newly added).
- **Why / Failure Mode:** A syncing parity disk still lacks consistent parity in un-synced regions; clearing its dirty bits prematurely hides inconsistent regions across a crash.
- **Code Anchor:** `crates/ferraid-core/src/array/mod.rs` (`healthy_dirty_region_union`, `clear_idle_page_on_parity`).
- **Enforcer:** Canary `canary-rebuilding-parity-clear` (`canary_rebuilding_parity_clear_is_caught`).

### External intent-log `EIO` never fails a healthy parity disk
- **Invariant:** Fatal I/O errors on an `IntentLocation::External` (host `intent_*.img`) always degrade gracefully by latching RAM-only `intent_degraded = true` (reporting all regions dirty, forcing `was_clean_shutdown() == false`, turning clears/clean-shutdown into no-ops) while keeping the parity disk `Healthy` and allowing writes to continue. By contrast, `IntentLocation::OnDisk` (same-disk GPT Partition 3) fatal intent errors *do* fail the parity disk (dropping both `dev` and `intent`).
- **Why / Failure Mode:** Failing a healthy parity disk due to host-filesystem `EIO`/`ENOSPC` needlessly degrades array redundancy.
- **Code Anchor:** `crates/ferraid-core/src/disk/parity.rs` (`IntentLocation`).
- **Enforcer:** Canary `canary-offarray-fail-parity-on-intent-eio` (`canary_offarray_fail_parity_on_intent_eio_is_caught`), `crates/ferraid-sim/src/fuzz/phases/intent_and_recover.rs`.

### Absent-parity `parity_epoch` fencing on degraded R/W boot (`Ok | Syncing`)
- **Invariant:** Booting R/W with `--allow-missing-disks` when any `MemberState::Ok` or `MemberState::Syncing` parity member is absent must durably commit `ArrayMeta::fence_absent_parity_for_rw_degraded` (marking it `Failed` and bumping its `parity_epoch`) *before* any guest write runs. `ConfigUpdateOutcome::InDoubt` (0 durable replicas) fails boot. `IntentParams::matches_expected` rejects mismatched `parity_epoch` on reopen, and `compute_resume_plan` restarts parity rebuild/sync from zero on epoch mismatch.
- **Why / Failure Mode:** Replugging a stale `Ok` or paused `Syncing` parity disk that missed degraded writes would otherwise pass identity checks (or resume at a stale cursor) and silently serve corrupted reconstruction.
- **Code Anchor:** `crates/ferraid-core/src/meta.rs` (`fence_absent_parity_for_rw_degraded`, `bump_all_parity_epochs`, `bump_syncing_parity_epochs`, `fail_parity_members_bumping_epoch`), `crates/ferraid-core/src/intent.rs` (`IntentParams::matches_expected`), `crates/ferraid-core/src/checkpoints.rs` (`compute_resume_plan`), `crates/ferraid-datapath/src/coordinator/boot.rs` (`fence_absent_parity_at_boot`).
- **Enforcer:** Canary `canary-stale-parity-epoch` (`canary_stale_parity_epoch_is_caught`), `crates/ferraid-sim/tests/sim/intent/stale_parity_epoch.rs`, `crates/ferraid-sim/tests/sim/recovery/sync_parity.rs`, `compute_resume_plan_covers_all_fencing_cases` (`crates/ferraid-core/src/checkpoints.rs`), `crates/ferraid-datapath/src/coordinator/tests.rs` (`sync_parity_absent_rw_degraded_fences_and_runtime_failure_persists_failed`), `crates/ferraid-test/tests/conformance/metadata_and_discovery.rs` (`degraded_rw_stale_parity_fence_vs_read_only`).

### Boot recovery uses `healthy_dirty_region_union` & isolates `Syncing` parity
- **Invariant:** `recover_step_inner()`, `boot_dirty_regions`, and `read_only_dirty_degraded_warning` compute boot dirty state strictly from `healthy_dirty_region_union()` and `healthy_parity().all(|p| p.was_clean_shutdown())` (ignoring `ParitySlotState::Syncing` / `MemberState::Syncing` parities). Any genuinely dirty region on a `Healthy` parity still writes to `join_writable_parity` (including `Syncing` parities). Uninitialized `Syncing` parity is never read during degraded reconstruction until promoted `Syncing -> Ok`.
- **Why / Failure Mode:** Including a newly added `Syncing` parity's all-dirty intent log in boot recovery would trigger a blocking full-array offline recovery on every `disk add --parity` and emit false dirty-degraded warnings; reading an uninitialized `Syncing` parity during degraded reads would silently return garbage.
- **Code Anchor:** `crates/ferraid-core/src/array/mod.rs` (`healthy_dirty_region_union`), `crates/ferraid-core/src/array/recover.rs` (`recover_step_inner`), `crates/ferraid-datapath/src/coordinator/{boot,peek}.rs`.
- **Enforcer:** `crates/ferraid-sim/tests/sim/recovery/sync_parity.rs` (`sim_sync_parity_p_stays_healthy_and_recovers_failed_data_without_reading_syncing_q`), `crates/ferraid-datapath/src/coordinator/tests.rs` (`sync_parity_parallel_qr_boots_clean_pauses_rejects_cancel_and_promotes_p2`), `crates/ferraid-test/tests/conformance/control_plane.rs` (`conformance_online_parity_add_sync_and_verify`).

### `Clearing` / `ClearingFailed` fault isolation & `write_epoch` exclusion
- **Invariant:** `DataSlotState::{Clearing, ClearingFailed}` are treated as implicit `0` across all reads, recovery, rebuilds, and parity encodes, excluded from `missing_data_count()`, `has_unflushed_failed_data()`, and `write_epoch` updates (`write_clearing` never bumps `write_epoch`). Guest `read`/`write`/`flush` targeting `Clearing | ClearingFailed` immediately fail with `ArrayError::InvalidRequest`; `can_verify()` returns `false` while any disk is clearing. A fatal error on a `Clearing` disk transitions strictly to `ClearingFailed` in RAM (dropping its handle immediately) while keeping `MemberState::Clearing` in `ConfigMirror` (NEVER `MemberState::Failed`), and `ferraid disk fail` refuses `Clearing` members.
- **Why / Failure Mode:** Marking a bad newly added `Clearing` disk as `Failed` would consume a `P = 1` parity tolerance slot and needlessly leave the pool vulnerable to a real data-disk failure; bumping `write_epoch` or including `ClearingFailed` in `has_unflushed_failed_data()` would freeze `clear_idle()` and `settle()` for the duration of a multi-hour clear.
- **Code Anchor:** `crates/ferraid-core/src/disk/data.rs` (`DataSlotState::{Clearing, ClearingFailed}`, `write_clearing`, `flush_clearing`, `promote_clearing_to_healthy`), `crates/ferraid-core/src/array/{clear,mod}.rs`, `crates/ferraid-datapath/src/coordinator/clear.rs`.
- **Enforcer:** `crates/ferraid-core/src/array/clear.rs` (`clearing_slot_isolation_write_epoch_handle_drop_and_request_rejection`), `crates/ferraid-sim/tests/sim/recovery/online_clear.rs` (`sim_online_clear_live_data_failure_on_p1_preserves_parity_tolerance`, `sim_online_clear_clearing_failed_isolates_fault_and_preserves_p1_and_settle`).

### `ParityTail` failed-parity fencing barrier
- **Invariant:** Growing a pool with a larger `Clearing` disk cleanly resizes `Ok` parity intent logs (`expand_parity_intent_clean` via `resize_parity_intent_clean`) while keeping expanded tail regions clean (safe because no non-`Clearing` disk reaches `>= existing_cover`). During `ClearPhase::ParityTail`:
  1. Before advancing any `ParityTail` checkpoint past `existing_cover`, `ClearJob::ensure_parity_tail_fenced` synchronously runs `ensure_failed_parity_persisted()` (`MemberState::Failed` + `parity_epoch += 1` for every runtime-failed `Ok | Syncing` parity).
  2. In the single atomic `ConfigMirror` commit promoting `Clearing -> Ok` (`commit_config_adding_replica`, strictly after `flush_clearing()` + `flush_writable_parity()`), `ClearJob::promote_target` atomically persists `MemberState::Failed` + `checked_add(1)` `parity_epoch` (`fail_parity_members_bumping_epoch`) for every runtime-failed parity member.
- **Why / Failure Mode:** Without the fencing barrier, a parity disk that failed mid-`ParityTail` (leaving stale non-zero garbage in `[existing_cover..new_cover)`) could return on reboot with `MemberState::Ok` and a clean intent log, silently corrupting post-promotion writes and degraded reconstruction in the grown tail.
- **Code Anchor:** `crates/ferraid-datapath/src/coordinator/{clear,admin_ops}.rs` (`ClearJob::ensure_parity_tail_fenced`, `ensure_failed_parity_persisted`, `ClearJob::promote_target`), `crates/ferraid-control/src/admin/pool_admin/mod.rs` (`resize_parity_intent_clean`).
- **Enforcer:** `crates/ferraid-sim/tests/sim/recovery/online_clear.rs` (`sim_online_clear_grow_over_nonzero_parity_tail_crash_p0_death_and_tail_reconstruct`, `sim_online_clear_shrink_then_grow_over_stale_nonzero_parity_tail`, `sim_online_clear_mixed_size_parallel_over_nonzero_parity_tail_garbage`), `crates/ferraid-datapath/src/coordinator/tests.rs` (`clear_job_p0_fatal_error_during_parity_tail_atomically_fences_p0_on_promotion`, `clear_job_p0_failure_mid_parity_tail_fences_p0_before_checkpoint_advances`), `crates/ferraid-control/src/admin/pool_admin/tests.rs` (`shrink_then_grow_clearing_cleans_stale_nonzero_parity_tail`), `crates/ferraid-test/tests/conformance/control_plane.rs` (`conformance_online_clear_grow_over_nonzero_parity_tail_and_late_attach`).

### R/W boot `clean_pause = false` clearing & durable checkpoint cursor invariants
- **Invariant:** On R/W boot, strictly before enabling guest I/O or attaching vdevs, the coordinator rewrites `clean_pause = false` on disk in `checkpoints.state` for every active `RebuildData`, `ReplaceParity`, and `SyncParity` entry whose `clean_pause` was `true`. During `ReplaceJob`, `flushed_cursor` advances strictly after `prepared.dev.flush()` succeeds so failed spare flushes never advance periodic, clean-pause, resume, or shutdown checkpoint cursors; `CheckpointCadence::mark_attempt_failed()` bounds retry cooldown to `<= 5 s` and `mark_paused()` forces `clean_pause = false` on resume even if a sibling or `checkpoints.state` `fdatasync` failed.
- **Why / Failure Mode:** If a cleanly paused `RebuildData`, `ReplaceParity`, or `SyncParity` task sits queued behind `ClearData` (or runs before its first periodic checkpoint) while live guest writes modify stripes below `cursor_bytes`, a subsequent power cut would otherwise observe `clean_pause == true` and skip `boot_dirty_regions` fencing on the next restart; advancing a checkpoint past an unflushed spare write risks skipping unpersisted replacement data after a crash.
- **Code Anchor:** `crates/ferraid-core/src/checkpoints.rs` (`TaskKind::needs_boot_clean_pause_clear`), `crates/ferraid-datapath/src/coordinator/boot.rs`, `crates/ferraid-datapath/src/coordinator/replace.rs` (`ReplaceJob::flushed_cursor`), `crates/ferraid-datapath/src/coordinator/jobs.rs` (`CheckpointCadence::{mark_attempt_failed, mark_paused}`).
- **Enforcer:** `crates/ferraid-datapath/src/coordinator/tests.rs` (`rw_boot_flips_clean_pause_false_before_guest_io_and_corrupt_checkpoints_fallback`), `crates/ferraid-datapath/src/coordinator/replace.rs` (`replace_job_failed_spare_flush_holds_flushed_cursor_across_pause_resume_and_shutdown`).

### Recovery strictly precedes guest I/O & clears only the allowlist
- **Invariant:** `attach_or_recover_vdevs` runs strictly after `boot.waiter` reports recovery completion; guest I/O during recovery triggers `debug_assert!` and returns `-EIO`. Recovery recomputes `healthy_dirty_region_union()` regions across all writable parities, flushes writable parity (`ParityFlushedProof`), and clears only the positive `recovered_clean` allowlist (excluding regions pinned in `unsettled` due to unrecoverable bytes).
- **Why / Failure Mode:** Serving guest I/O against unrecovered dirty regions or clearing an unrecoverable region's dirty bit hides parity inconsistency.
- **Code Anchor:** `crates/ferraid-control/src/control/pool_service/lifecycle.rs`, `crates/ferraid-datapath/src/coordinator/boot.rs`, `crates/ferraid-core/src/array/recover.rs`.
- **Enforcer:** `crates/ferraid-sim/tests/sim/recovery/recovery_unsettled_dirty.rs`, `crates/ferraid-sim/tests/sim/intent/intent_and_partial_boot.rs`, `crates/ferraid-test/tests/dm_faults/dm_lifecycle.rs` (`dm_kill9_during_initial_recovery`).

---

## 3. Config Replication & Assembly Safety

### Monotonic `next_seqno` advanced before write
- **Invariant:** `ConfigMirror::try_update_reporting_failed` advances `next_seqno` strictly before writing `live_slot.other()` and never reuses a sequence number after an `InDoubt` or partial commit.
- **Why / Failure Mode:** Reusing a seqno lets a volatile page from an earlier `InDoubt` attempt collide with a later transaction carrying divergent content across replicas.
- **Code Anchor:** `crates/ferraid-core/src/config_store.rs` (`ConfigMirror::try_update_reporting_failed`).
- **Enforcer:** Canary `canary-config-reuse-seqno` (`canary_config_reuse_seqno_is_caught`), `fuzz_config_2pc`, `crates/ferraid-sim/tests/sim/config/config_2pc_chaos.rs`.

### 1-phase uniform commit, lazy-probe resilience & flush-EIO durability
- **Invariant:** Writes go directly to `live_slot.other()` + `flush()` via `AbSlot::write_frame` across all active replicas (disks first, then host), advancing `rep.ab` strictly after `flush()` succeeds. On `AbSlotWriteError::DevFlush`, `rep.ab` remains at the last confirmed-durable slot so the next retry overwrites the same unconfirmed volatile slot and never clobbers the only confirmed-durable fallback slot. Pre-flight verifies `dev.len_bytes() >= CONFIG_MIN_BYTES` (`1 MiB` → `ConfigStoreError::ReplicaTooSmall`) and lazily probes `ab == None` replicas; per-replica size/probe errors skip only that replica (`target_slots[i] = None`) so surviving peers still commit, while `Aborted` (preserving `next_seqno`) occurs only when zero replicas probe or write cleanly. `InDoubt` (0 durable replicas, `>= 1` written) never advances in-RAM `current` / `seqno` and leaves `next_seqno` advanced.
- **Why / Failure Mode:** Advancing `rep.ab` before `flush()` — or clearing `rep.ab = None` and re-probing volatile cache after flush `EIO` — risks overwriting the sole confirmed-durable slot on power loss; aborting on a single dead `ab == None` replica unnecessarily fails degraded boots.
- **Code Anchor:** `crates/ferraid-core/src/config_store.rs` (`ConfigMirror::try_update_reporting_failed`, `roll_forward_reporting_failed`), `crates/ferraid-core/src/format/ab_slot.rs` (`AbSlot::write_frame`, `AbSlotWriteError`).
- **Enforcer:** `fuzz_config_2pc`, `crates/ferraid-sim/tests/sim/config/config_2pc_chaos.rs`, `crates/ferraid-sim/tests/sim/config/config_store.rs`, `lazy_probe_error_and_post_probe_epoch_overflow_preserve_next_seqno`.

### Uniform consensus, `Ok`-only `ConfigMirror` replicas & single `parent_hash` rule
- **Invariant:** Disk and host replicas are treated uniformly (no disk-vs-host precedence or silent host overwrite). `ConfigMirror::replicas` contains strictly active `MemberState::Ok` config-bearing replicas — `Failed`, `Clearing`, and `Syncing` disks are **excluded** (newly added `Clearing`/`Syncing` disks format a blank zeroed GPT Partition 2 and activate their replica atomically on promotion via `CoordState::commit_config_adding_replica`). Any equal-`seqno` hash divergence returns `ConfigStoreError::Diverged { seqno, replicas }`. An active replica (disk OR host) at `older.seqno < best.seqno` auto rolls forward **only** when `older.seqno + 1 == best.seqno && older.payload_hash == best.parent_hash`; any `parent_hash` mismatch or active lag `>= 2` seqnos returns `ConfigStoreError::LineageDiverged { older_seq, newer_seq, replicas }`. `Host(0)` read `EIO` is tolerated only when at least one disk replica (or another host replica) exists.
- **Why / Failure Mode:** Including `Clearing`/`Syncing` disks in `ConfigMirror` before promotion causes `CoordCommitHooks::unhealthy_disk_guids` to evict them on intermediate commits, triggering `LineageDiverged` on reboot after `>= 2` commits; overwriting a lagging or divergent replica without proof of direct ancestry risks silently reverting a newer decision or masking split-brain.
- **Code Anchor:** `crates/ferraid-core/src/config_store.rs` (`read_agree_tagged`, `ConfigStoreError::conflict_replicas`, `ConfigMirror::force_adopt`), `crates/ferraid-datapath/src/coordinator/mod.rs` (`commit_config_adding_replica`, `CoordCommitHooks::unhealthy_disk_guids`), `crates/ferraid-datapath/src/disk/member_format/wipe.rs` (`zero_config_ab_headers`, `zero_ab_header_pages`).
- **Enforcer:** `fuzz_config_2pc`, `fuzz_config_slots`, `crates/ferraid-sim/tests/sim/config/config_chaos.rs`, `crates/ferraid-sim/tests/sim/config/config_store.rs`, `crates/ferraid-sim/tests/sim/parser_contracts.rs`, `crates/ferraid-control/src/admin/pool_admin/tests.rs` (`add_parity_commits_syncing_with_blank_p2_checks_cover_and_removes_zero_resync`).

### Two-phase assembly TOCTOU verification & `--accept-replica` lock order
- **Invariant:** Phase 1 is strictly lockless and never creates `config.img`. Phase 2 claims only active `Ok` replicas (`phase1_allowed_disk_meta_uuids`), re-reads GPT or kernel partition metadata directly from each held exclusive fd (`BackingStore::verify_claimed_slice` → `AssembleError::DeviceDrift`), and verifies Phase 2 `(seqno, meta)` matches Phase 1 (`check_phase_drift` → `AssembleError::ConfigDrift`). Recovery via `--accept-replica` (`disk/assemble/recovery.rs`) acquires `PoolLockGuard`, inspects candidates locklessly RO via `collect_recovery_replicas` (rejecting duplicate `MetaPartUuid`s before opening), locks only the required disk set (active RW; non-active accepted RO) in ascending `DeviceKey` order with slice + TOCTOU re-read checks, and stages/locks host `config.img` strictly last.
- **Why / Failure Mode:** Hot-swapped devices, stale kernel partition tables, or out-of-order RW opens between scan and open would bind the wrong member, violate global lock order, or mutate retired disks.
- **Code Anchor:** `crates/ferraid-datapath/src/disk/assemble/{phase1,backing_store,resolve,recovery}.rs`.
- **Enforcer:** `fuzz_assemble`, `sim_assemble_for_daemon_and_resume_candidates`, `crates/ferraid-test/tests/conformance/metadata_and_discovery.rs` (`dm_verify_claimed_kernel_partition_drift`, `dm_assemble_rejects_standalone_meta_partition_leaf`), `crates/ferraid-control/src/admin/pool_admin/tests.rs`.

### Validate `SealedFrame` semantics before comparing A/B epochs
- **Invariant:** `AbSlot::open` and `AbSlot::open_lockless` enforce `SealedHeader` (`FERRAID\0`, `version = 2`, `role`, `pad = 0`, `payload_len <= slot_bytes - 32` strictly before allocation), `XXH3-128` authentication strictly **before** trailing zero-padding verification, `#[serde(deny_unknown_fields)]` CBOR / raw `zerocopy` decoding, and full semantic `validate` invariants on *both* slots before comparing epochs (`>= 1`). Equal-epoch ties break to `Slot::A`.
- **Why / Failure Mode:** A corrupted or maliciously crafted higher-epoch slot with a valid checksum would otherwise mask the intact older slot or trigger OOM allocation on bogus `payload_len`.
- **Code Anchor:** `crates/ferraid-core/src/format/sealed.rs`, `crates/ferraid-core/src/format/ab_slot.rs`.
- **Enforcer:** `fuzz_sealed_page`, `fuzz_config_page`, `fuzz_intent_log`, `fuzz_task_checkpoints`, `crates/ferraid-sim/tests/sim/parser_contracts.rs`.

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
  - **Core async locks:** `IdleClearGate` → `RangeLockTable` (all-or-nothing, never nested) → `IntentLog::persist_lock`.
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
- **Invariant:** `DataSlotState::Failed`/`Absent` hold zero device handles (parity is authoritative; `FailedForRecovery` does not exist); `ParitySlotState::Failed`/`Absent` atomically drop both `dev` and `intent`. `DataLease<'a, D, const REQUIRE_HEALTHY: bool>` (`HealthyData` / `WritableData`) mirrors `ParityLease`. `install_gen` bumps only on `install_rebuilding` (data) / `install_replacement` (parity), preserved across `promote_rebuilding_to_healthy` / `promote_syncing_to_healthy`.
- **Why / Failure Mode:** Prevents stale in-flight I/O completions or late errors from a retired handle from failing or corrupting metrics on a newly installed replacement spare.
- **Code Anchor:** `crates/ferraid-core/src/disk/data.rs`, `crates/ferraid-core/src/disk/parity.rs`, `crates/ferraid-core/src/disk/managed.rs`.
- **Enforcer:** `crates/ferraid-sim/tests/sim/recovery/degraded_rebuild.rs`, `crates/ferraid-sim/src/fuzz/phases/rebuild.rs`.

### `ublk/ramdisk.rs` preservation, `UBLK_ATTR_VOLATILE_CACHE` & late-attach rollback/hash monotonicity
- **Invariant:** Never rewrite the proven `libublk` same-ring lifecycle in `crates/ferraid-datapath/src/ublk/ramdisk.rs`; wrap it. `basic_ublk_params` always sets `UBLK_ATTR_VOLATILE_CACHE` (omitting it causes the kernel to treat the device as write-through and suppress guest `FLUSH` commands). On cold-path `ublk` late-attach (`ArrayHandle::attach_late_vdev`):
  1. `LateAttachRequest` carries the freshly committed `config_hash_hex` and `ArrayMeta` so `ublk.json` is updated monotonically without reverting to the stale boot-time hash, and `ublk.json.devices` stays sorted by numeric slot index (`data-2 < data-10`, never lexicographic).
  2. If `UBLK_U_CMD_START_DEV` fails after `on_pre_start` wrote `ublk.json`, the failed entry is rolled back cleanly from `ublk.json` so subsequent `UBLK_F_USER_RECOVERY` does not see a ghost device.
  3. If shutdown races with an in-flight `spawn_vdev_device`, `PoolService` unconditionally appends `(VdevInfo, JoinHandle)` into `ArrayHandle` so two-phase `kill_dev -> join -> del_dev` tears down every device with zero leaks.
- **Why / Failure Mode:** Reordering `libublk` queue/ring calls breaks thread-local `io_uring` assumptions; missing `UBLK_ATTR_VOLATILE_CACHE` silently bypasses flush durability; stale `config_hash`, lexicographic sort, unrolled-back `START_DEV` entries, or leaked in-flight devices break `UBLK_F_USER_RECOVERY` or leak `/dev/ublkb*` across restarts/shutdowns.
- **Code Anchor:** `crates/ferraid-datapath/src/ublk/ramdisk.rs`, `crates/ferraid-datapath/src/ublk/mod.rs` (`basic_ublk_params`), `crates/ferraid-datapath/src/ublk/array_target.rs` (`attach_late_vdev`, `make_pre_start_hook`), `crates/ferraid-control/src/control/pool_service/lifecycle.rs`.
- **Enforcer:** `crates/ferraid-datapath/src/ublk/array_target.rs` (unit tests), `crates/ferraid-control/src/control/pool_service/tests.rs`, `crates/ferraid-test/tests/conformance/control_plane.rs` (`conformance_ublk_user_recovery_during_clear_and_after_late_attach`), `crates/ferraid-test/tests/conformance/core/ramdisk_conformance.rs`, `crates/ferraid-test/tests/conformance/core/passthrough_conformance.rs`, `crates/ferraid-test/tests/dm_faults/`.

---

## 5. Ownership, Planning & Code-Hygiene Guardrails

| Invariant | Code Anchor | Enforcer (Automated Guard Test) |
|---|---|---|
| All live/offline backing opens in `ferraid-datapath` and `ferraid-control` go through `disk::device::{ExclusiveBacking, AnyExclusiveBacking, InspectBacking}` (no raw `FileDev::open*`, `File::open`, `OpenOptions::new`, or `fs::write` outside explicit allowlist `device.rs`, `fs_atomic.rs`, `pool_lock.rs`, `ublk/passthrough.rs`) | `crates/ferraid-datapath/src/disk/device.rs` | `disk::device::tests::no_unwrapped_file_dev_opens_in_production` |
| Error classification walks `anyhow::Error::chain` via `downcast_ref` only — zero string matching on error messages across `proto`, `datapath`, `control`, `cli` (`NON_ERROR_VALIDATION_ALLOWLIST` is empty) | `crates/ferraid-control/src/control/errors.rs` (`classify_error`) | `control::errors::tests::no_error_string_matching_in_production` |
| No ephemeral ticket/audit/doc prefixes (`p0_`, `p1_10_`, `f1_`, `doc1_`, etc.) on `#[test]` / `#[tokio::test]` names | Workspace-wide `src/` and `tests/` | `control::errors::tests::no_ephemeral_ticket_prefixes_in_test_names` |
| Active mounts and sysfs holders block mutating target operations unconditionally — `--force` cannot bypass `ensure_unmounted_and_unheld` | `crates/ferraid-datapath/src/disk/preflight.rs` | `crates/ferraid-test/tests/conformance/metadata_and_discovery.rs` (`preflight_blocks_mounted_and_held_disks`) |
| Active pool member partition UUIDs (`part_uuid`, `meta_part_uuid`, `intent_part_uuid()`) block `disk add` unconditionally (GPT Primary/Backup + 4096 B regular-file fallback and kernel partition UUID), even under `--force` or empty `extra_dirs` | `crates/ferraid-datapath/src/disk/preflight.rs` (`ensure_not_pool_member`), `crates/ferraid-control/src/admin/pool_admin/grow.rs` (`plan_add`) | `ensure_not_pool_member_matches_payload_meta_intent_and_4kn_backup_gpt` (`crates/ferraid-datapath/src/disk/preflight.rs`), `add_data_disks_force_refuses_active_members_on_host_and_on_disk_placement` (`crates/ferraid-control/src/admin/pool_admin/tests.rs`) |
| Uniform pool-wide `IntentPlacement::{OnDisk, Host}` and same-disk-only GPT P3 intent: all parity members agree on `intent_part_uuid.is_some()` vs `None`, `ConfigPlacement::Host` forbids on-disk `meta_part_uuid`/`intent_part_uuid`, and `Some(intent_uuid)` resolves strictly on the parity member's own physical disk (zero cross-disk external GPT intent) | `crates/ferraid-core/src/meta.rs` (`ArrayMeta::validate`, `IntentPlacement`), `crates/ferraid-datapath/src/disk/intent_resolve.rs`, `crates/ferraid-datapath/src/disk/assemble/resolve.rs` | `intent_placement_uniformity_and_host_config_on_disk_partition_guards` (`crates/ferraid-core/src/meta.rs`), `inspect_pool_readonly_handles_p2_only_and_rejects_cross_disk_intent` (`crates/ferraid-datapath/src/disk/assemble/tests.rs`), `replace_parity_reuses_same_spare_intent_partition_and_rejects_foreign_owner` (`crates/ferraid-datapath/src/coordinator/replace.rs`) |
| Kernel partition-leaf members (`is_partition() == true`) are restricted strictly to `--host-only-config` (`ConfigPlacement::Host` + `IntentPlacement::Host`) payload-only pools across create/add/rebind/replace and assembly (`by-partuuid` gated strictly on `ConfigPlacement::Host`) | `crates/ferraid-datapath/src/disk/planner.rs` (`ensure_partition_leaf_allowed`), `crates/ferraid-datapath/src/disk/assemble/{phase1,resolve}.rs` | `partition_leaf_targets_require_host_only_config_and_effective_intent_placement_rules` (`crates/ferraid-control/src/admin/pool_create.rs`), `plan_online_replace_rejects_partition_leaf_under_on_disk_and_allows_host` (`crates/ferraid-datapath/src/disk/planner.rs`), `partition_spare_refuses_ondisk_config_or_intent_even_on_self_replace` (`crates/ferraid-datapath/src/disk/member_format/tests.rs`) |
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
| `canary-rebuilding-parity-clear` | `canary_rebuilding_parity_clear_is_caught` | `crates/ferraid-core/src/array/mod.rs` (`clear_idle`, `clear_idle_page_on_parity`) — uses `writable_parity()` instead of `healthy_parity()` | Never clear `Syncing` parity dirty bits |
| `canary-config-reuse-seqno` | `canary_config_reuse_seqno_is_caught` | `crates/ferraid-core/src/config_store.rs` (`try_update_reporting_failed`) — reuses `seqno + 1` instead of `next_seqno` | Strictly monotonic config seqnos |
| `canary-offarray-fail-parity-on-intent-eio` | `canary_offarray_fail_parity_on_intent_eio_is_caught` | `crates/ferraid-core/src/disk/parity.rs` (`IntentLocation::External` fatal branch) — calls `mark_failed` on parity disk | External intent `EIO` degrades intent, never fails parity |
| `canary-stale-parity-epoch` | `canary_stale_parity_epoch_is_caught` | `crates/ferraid-core/src/meta.rs` (`fence_absent_parity_for_rw_degraded`) & `crates/ferraid-core/src/intent.rs` (`IntentParams::matches_expected`) — skips bump and check | Degraded R/W absent-parity epoch fence & stale replug rejection |

Additionally, `crates/ferraid-test/tests/dm_soak.rs` documents falsifiability under `--features ferraid-core/canary-skip-intent` with `FERRAID_SOAK_OPS_FILTER=kill9`.
