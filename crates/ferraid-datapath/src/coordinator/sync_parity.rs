//! Online single-pass parallel parity sync (`SyncParity`) for newly added
//! `MemberState::Syncing` parity disks (`ferraid disk add --parity`).
//!
//! Contracts & invariants:
//! - Runs online after boot recovery completes, paced by [`super::jobs::JobPacer`]
//!   while existing data vdevs serve guest I/O immediately and existing `Ok`
//!   parities remain `Healthy` and untouched.
//! - Uses [`ferraid_core::array::ArrayCore::start_parity_sync_at_cursor`] so
//!   multiple `Syncing` parities (`Q` + `R`) share a single data-read pass with
//!   per-parity start cursors and concurrent `join_opt_array::<MAX_PARITY>`
//!   writes and flushes.
//! - Pause/resume-only online (`BackgroundJob::new_pause_only`);
//!   operators abandon an unwanted syncing parity via offline `ferraid disk remove`.
//! - Checkpoints to `<intent_dir>/<pool_id>/checkpoints.state` at
//!   `rebuild_checkpoint_bytes` / `rebuild_checkpoint_interval` (flushing
//!   rebuilding parities only, zero guest stall) and on clean pause / graceful
//!   shutdown (`core.flush_all()` + `core.flush_syncing_parities()`).
//! - Promotes each finished parity atomically via
//!   [`CoordState::commit_config_adding_replica`] (`Syncing -> Ok`, activating
//!   its blank GPT Partition 2), removing its `checkpoints.state` entry strictly
//!   AFTER the config commit succeeds.
//! - If a syncing parity fails fatally at runtime, persists `Syncing -> Failed`
//!   with `parity_epoch += 1` and removes its `checkpoints.state` entry while
//!   allowing any healthy sibling syncing parity to finish.

use std::cell::{Cell, RefCell};
use std::path::PathBuf;
use std::rc::Rc;

use ferraid_core::array::{DiskHealth, OpKind, OpUnit, ParitySyncReport, Progress};
use ferraid_core::checkpoints::{TaskCheckpoint, TaskKind};
use ferraid_core::meta::{MemberState, PoolGuid, format_member_display};
use ferraid_core::parity::MAX_PARITY;
use ferraid_proto::status::{JobOutcome, JobTerminalState, LiveJobSnapshot};

use super::CoordState;
use super::boot::SyncParityTargetPlan;
use super::jobs::{
    CheckpointAction, CheckpointCadence, JobTarget, StepJobOutcome, TargetResolution,
    drive_step_job_with_hook, reconcile_target_transitions, resolve_extra_replica,
    resolve_multi_target_terminal,
};
use crate::disk::checkpoints::checkpoints_path;

struct SyncParityTarget {
    plan: SyncParityTargetPlan,
    resolution: Cell<TargetResolution>,
    persisted_cursor: Cell<u64>,
}

struct SyncParityJob {
    state: Rc<CoordState>,
    targets: Vec<SyncParityTarget>,
    array_guid: PoolGuid,
    checkpoints_file: PathBuf,
    total_bytes: u64,
    disk_label: String,
    initial_min_cursor: u64,
    recompute_regions: Vec<u64>,
    commit_errors: RefCell<Vec<String>>,
}

impl SyncParityJob {
    fn new(state: Rc<CoordState>, plans: Vec<SyncParityTargetPlan>) -> Self {
        debug_assert!(!plans.is_empty());
        let array_guid =
            PoolGuid::try_new(state.boot.array_guid).expect("boot array_guid must be non-zero");
        let checkpoints_file =
            checkpoints_path(&state.boot.intent_log_dir, &state.boot.array_guid.to_hex());
        let total_bytes = state.boot.parity_cover;
        let disk_label = plans
            .iter()
            .map(|t| t.label.as_str())
            .collect::<Vec<_>>()
            .join(",");
        let initial_min_cursor = plans
            .iter()
            .map(|t| t.start_bytes)
            .min()
            .unwrap_or(0)
            .min(total_bytes);
        let mut recompute_regions: Vec<u64> = plans
            .iter()
            .flat_map(|t| t.recompute_regions.iter().copied())
            .collect();
        recompute_regions.sort_unstable();
        recompute_regions.dedup();
        let targets = plans
            .into_iter()
            .map(|plan| {
                let start = plan.start_bytes;
                SyncParityTarget {
                    plan,
                    resolution: Cell::new(TargetResolution::Active),
                    persisted_cursor: Cell::new(start),
                }
            })
            .collect();

        Self {
            state,
            targets,
            array_guid,
            checkpoints_file,
            total_bytes,
            disk_label,
            initial_min_cursor,
            recompute_regions,
            commit_errors: RefCell::new(Vec::new()),
        }
    }

    fn initial_report(&self) -> ParitySyncReport {
        let mut active_slot_mask = 0u8;
        for t in &self.targets {
            if t.plan.parity_idx < MAX_PARITY {
                active_slot_mask |= 1u8 << t.plan.parity_idx;
            }
        }
        ParitySyncReport {
            progress: Progress {
                kind: OpKind::SyncParity,
                unit: OpUnit::Bytes,
                cursor: self.initial_min_cursor,
                total: self.total_bytes,
                done: false,
            },
            read_errors: 0,
            active_disks: self.targets.len() as u32,
            promoted_disks: 0,
            failed_disks: 0,
            active_slot_mask,
        }
    }

    fn min_active_persisted_cursor(&self, fallback: u64) -> u64 {
        self.targets
            .iter()
            .filter(|t| t.resolution.get() == TargetResolution::Active)
            .map(|t| t.persisted_cursor.get())
            .min()
            .unwrap_or(fallback)
    }

    fn build_checkpoint_entry(
        &self,
        t: &SyncParityTarget,
        cursor_bytes: u64,
        clean_pause: bool,
    ) -> TaskCheckpoint {
        TaskCheckpoint {
            task_kind: TaskKind::SyncParity,
            clean_pause,
            phase: 0,
            old_part_uuid: t.plan.part_uuid,
            new_part_uuid: t.plan.part_uuid,
            new_meta_part_uuid: t.plan.meta_part_uuid,
            new_intent_part_uuid: t.plan.intent_part_uuid,
            cursor_bytes,
            parity_epoch: t.plan.parity_epoch,
        }
    }

    async fn upsert_entries(&self, entries: Vec<TaskCheckpoint>) -> bool {
        self.state
            .persist_checkpoints_offload(
                &self.checkpoints_file,
                self.array_guid,
                entries,
                &self.disk_label,
            )
            .await
            .is_ok()
    }

    async fn remove_entry(&self, idx: usize) {
        let t = &self.targets[idx].plan;
        self.state
            .remove_checkpoint_offload(
                &self.checkpoints_file,
                self.array_guid,
                t.part_uuid,
                &t.label,
            )
            .await;
    }

    fn current_live_cursors(&self) -> Vec<u64> {
        let core_cursors = self.state.core.parity_sync_cursors();
        self.targets
            .iter()
            .map(|t| {
                core_cursors
                    .and_then(|c| c.get(t.plan.parity_idx).copied().flatten())
                    .unwrap_or_else(|| t.persisted_cursor.get())
            })
            .collect()
    }

    async fn promote_target(&self, idx: usize) {
        let target = &self.targets[idx];
        let t = &target.plan;
        let part_uuid = t.part_uuid;
        let extra = resolve_extra_replica(
            part_uuid,
            t.meta_dev.as_ref(),
            t.meta_part_uuid,
            &t.label,
            "parity",
        );

        let display = format_member_display(&t.label, part_uuid.as_guid());
        match extra {
            Err(e) => {
                log::error!("parity sync of {display} complete but replica setup failed: {e}");
                self.commit_errors
                    .borrow_mut()
                    .push(format!("{}: {e}", t.label));
            }
            Ok(extra_replica) => {
                let commit = self
                    .state
                    .commit_config_adding_replica(extra_replica, |m| {
                        if let Some(mm) = m.members.iter_mut().find(|mm| mm.part_uuid == part_uuid)
                        {
                            mm.state = MemberState::Ok;
                        }
                    })
                    .await;
                match commit {
                    Ok(seqno) => {
                        target.resolution.set(TargetResolution::Promoted);
                        self.remove_entry(idx).await;
                        self.state.sync_array_state();
                        self.state.publish_snapshot();
                        log::info!("parity sync of {display} complete (config seqno {seqno})");
                    }
                    Err(e) => {
                        log::error!(
                            "parity sync of {display} complete but config commit failed: {e}"
                        );
                        self.commit_errors
                            .borrow_mut()
                            .push(format!("{}: config commit failed: {e}", t.label));
                    }
                }
            }
        }
    }

    async fn persist_failed_target(&self, idx: usize) {
        let target = &self.targets[idx];
        let t = &target.plan;
        let guid = t.part_uuid.as_guid();
        let display = format_member_display(&t.label, guid);
        self.state.record_runtime_disk_failures(&[guid]);
        match self.state.persist_failed_members(vec![guid], true).await {
            Ok(_) => {
                log::warn!(
                    "persisted runtime failure of syncing parity {display} (parity_epoch bumped)"
                );
            }
            Err((_, e)) => {
                self.state.transitions.set_pending_failure_persist(true);
                log::warn!(
                    "could not persist runtime failure of syncing parity {display}: {e} \
                     (housekeeping will retry)"
                );
            }
        }
        target.resolution.set(TargetResolution::Failed);
        self.remove_entry(idx).await;
        self.state.sync_array_state();
        self.state.publish_snapshot();
    }

    /// Reconcile any target parity that has transitioned out of `Syncing`
    /// (either promoted to `Healthy` or fatally marked `Failed`).
    async fn reconcile_target_transitions(&self) {
        reconcile_target_transitions(
            &self.targets,
            |t| t.plan.dref,
            |t| t.resolution.get(),
            |dref| self.state.core.disk_health(dref),
            |idx| self.promote_target(idx),
            |idx| self.persist_failed_target(idx),
        )
        .await;
    }

    async fn clear_clean_pause_on_resume(&self) {
        let entries: Vec<TaskCheckpoint> = self
            .targets
            .iter()
            .filter(|t| t.resolution.get() == TargetResolution::Active)
            .map(|t| self.build_checkpoint_entry(t, t.persisted_cursor.get(), false))
            .collect();
        let _ = self.upsert_entries(entries).await;
    }

    async fn flush_targets_and_checkpoint(&self) -> bool {
        let live_cursors = self.current_live_cursors();
        #[cfg(not(test))]
        let flush_res = self.state.core.flush_syncing_parities().await;
        #[cfg(test)]
        let flush_res = apply_test_sync_flush_fault(self.state.core.flush_syncing_parities().await);
        self.reconcile_target_transitions().await;

        let mut all_flushed = true;
        let mut entries = Vec::new();
        for (idx, t) in self.targets.iter().enumerate() {
            if t.resolution.get() != TargetResolution::Active {
                continue;
            }
            match flush_res.get(t.plan.parity_idx).and_then(|o| o.as_ref()) {
                Some(Ok(())) => {
                    t.persisted_cursor.set(live_cursors[idx]);
                    entries.push(self.build_checkpoint_entry(t, live_cursors[idx], false));
                }
                Some(Err(e)) => {
                    all_flushed = false;
                    log::warn!(
                        "SyncParity checkpoint flush of {} at offset {} failed: {e}",
                        t.plan.label,
                        live_cursors[idx]
                    );
                }
                None => {
                    all_flushed = false;
                }
            }
        }
        self.upsert_entries(entries).await && all_flushed
    }

    async fn flush_all_and_checkpoint_clean_pause(&self) -> (bool, bool) {
        let live_cursors = self.current_live_cursors();
        let core_ok = self.state.flush_all_for_pause(&self.disk_label).await;
        #[cfg(not(test))]
        let target_flushes: [Option<ferraid_core::blockdev::DevResult<()>>; MAX_PARITY] =
            self.state.core.flush_syncing_parities().await;
        #[cfg(test)]
        let target_flushes: [Option<ferraid_core::blockdev::DevResult<()>>; MAX_PARITY] =
            apply_test_sync_flush_fault(self.state.core.flush_syncing_parities().await);
        self.reconcile_target_transitions().await;

        let mut all_flushed = true;
        let mut any_clean = false;
        let mut entries = Vec::new();
        for (idx, t) in self.targets.iter().enumerate() {
            if t.resolution.get() != TargetResolution::Active {
                continue;
            }
            let target_ok = matches!(
                target_flushes
                    .get(t.plan.parity_idx)
                    .and_then(|o| o.as_ref()),
                Some(Ok(()))
            );
            let (cursor, clean) = if target_ok {
                t.persisted_cursor.set(live_cursors[idx]);
                if core_ok {
                    any_clean = true;
                }
                (live_cursors[idx], core_ok)
            } else {
                // Target flush failed: never advance durable cursor beyond
                // last known flushed offset, and mark unclean.
                all_flushed = false;
                (t.persisted_cursor.get(), false)
            };
            entries.push(self.build_checkpoint_entry(t, cursor, clean));
        }
        let persisted = self.upsert_entries(entries).await;
        (persisted && all_flushed, any_clean)
    }

    async fn drive_sync(&self) -> StepJobOutcome<ParitySyncReport> {
        let cadence = CheckpointCadence::new(
            self.initial_min_cursor,
            self.state.boot.rebuild_checkpoint_bytes,
            self.state.boot.rebuild_checkpoint_interval,
        );
        let pacer = self.state.job_pacer();
        drive_step_job_with_hook(
            &self.state.jobs.sync_parity,
            &self.state.shutdown_flag,
            Some(&pacer),
            |step_bytes| {
                let cadence = &cadence;
                async move {
                    if cadence.take_resumed_from_pause() {
                        self.clear_clean_pause_on_resume().await;
                    }
                    self.state.core.parity_sync_step(step_bytes).await
                }
            },
            || None,
            |r| LiveJobSnapshot::SyncParity(*r),
            |r| r.progress.done,
            |r| {
                let cursor = r.progress.cursor;
                let action = cadence.evaluate(
                    cursor,
                    &self.state.jobs.sync_parity,
                    &self.state.shutdown_flag,
                );
                let cadence = &cadence;
                async move {
                    self.reconcile_target_transitions().await;
                    match action {
                        CheckpointAction::DeferShutdown | CheckpointAction::None => {}
                        CheckpointAction::Pause => {
                            let (all_ok, any_clean) =
                                self.flush_all_and_checkpoint_clean_pause().await;
                            if all_ok {
                                cadence.mark_checkpointed(
                                    self.min_active_persisted_cursor(cursor),
                                    any_clean,
                                );
                            } else {
                                if any_clean {
                                    cadence.mark_paused();
                                }
                                cadence.mark_attempt_failed();
                            }
                        }
                        CheckpointAction::Periodic => {
                            if self.flush_targets_and_checkpoint().await {
                                cadence.mark_checkpointed(
                                    self.min_active_persisted_cursor(cursor),
                                    false,
                                );
                            } else {
                                cadence.mark_attempt_failed();
                            }
                        }
                    }
                }
            },
        )
        .await
    }

    async fn run(self) {
        // Persist initial checkpoint entries (`clean_pause = false`) before
        // stepping so a crash before the first periodic checkpoint is visible.
        {
            let init_entries: Vec<TaskCheckpoint> = self
                .targets
                .iter()
                .map(|t| self.build_checkpoint_entry(t, t.plan.start_bytes, false))
                .collect();
            let _ = self.upsert_entries(init_entries).await;
        }

        let fallback_report = self.initial_report();
        let outcome = if !self.recompute_regions.is_empty() {
            match self
                .state
                .core
                .parity_sync_regions(&self.recompute_regions)
                .await
            {
                Ok(()) => {
                    self.reconcile_target_transitions().await;
                    self.drive_sync().await
                }
                Err(e) => {
                    self.reconcile_target_transitions().await;
                    StepJobOutcome::Failed(Some(fallback_report), e)
                }
            }
        } else {
            self.drive_sync().await
        };

        let (report, terminal) = match outcome {
            StepJobOutcome::Done(report) => {
                self.reconcile_target_transitions().await;
                let terminal = resolve_multi_target_terminal(
                    "parity sync",
                    self.targets
                        .iter()
                        .map(|t| (t.plan.label.as_str(), t.resolution.get())),
                    &self.commit_errors.borrow(),
                );
                (report, terminal)
            }
            StepJobOutcome::Interrupted(last) => {
                let _ = self.flush_all_and_checkpoint_clean_pause().await;
                let _ = self.state.core.detach_parity_sync();
                log::info!(
                    "parity sync of {} interrupted by shutdown; resumes from checkpoints.state on next start",
                    self.disk_label
                );
                (
                    last.unwrap_or(fallback_report),
                    JobTerminalState::Interrupted,
                )
            }
            StepJobOutcome::Cancelled(last) => {
                let _ = self.state.core.detach_parity_sync();
                (last.unwrap_or(fallback_report), JobTerminalState::Cancelled)
            }
            StepJobOutcome::Failed(last, e) => {
                self.reconcile_target_transitions().await;
                let _ = self.state.core.detach_parity_sync();
                log::error!("parity sync of {} failed: {e}", self.disk_label);
                (
                    last.unwrap_or(fallback_report),
                    JobTerminalState::Failed {
                        message: e.to_string(),
                    },
                )
            }
        };

        let completed = self.state.jobs.sync_parity.complete(
            JobOutcome::SyncParity {
                disks: self.disk_label.clone(),
                guid: None,
                dev_path: None,
                report,
            },
            terminal,
        );
        self.state
            .finish_job(&self.state.jobs.sync_parity, completed);
    }
}

impl CoordState {
    /// Launch any boot-queued `SyncParity` targets that deferred while a
    /// checkpointed `ReplaceJob` (`Rebuild*`) was running.
    pub(super) fn maybe_start_pending_sync_parity(self: &Rc<Self>) {
        if self.boot.read_only
            || self.shutdown_flag.get()
            || self.jobs.rebuild.running()
            || self.jobs.sync_parity.running()
        {
            return;
        }
        let queued = std::mem::take(&mut *self.pending_sync_parity.borrow_mut());
        if queued.is_empty() {
            return;
        }
        let (doc, _) = self.config.current();
        let active: Vec<SyncParityTargetPlan> = queued
            .into_iter()
            .filter_map(|mut t| {
                let live_syncing = self.core.disk_health(t.dref) == Some(DiskHealth::Syncing);
                let cfg_m = doc.member(t.part_uuid)?;
                if live_syncing && cfg_m.state == MemberState::Syncing {
                    t.parity_epoch = cfg_m.parity_epoch();
                    Some(t)
                } else {
                    None
                }
            })
            .collect();
        if !active.is_empty() {
            self.start_sync_parity(active);
        }
    }

    /// Auto-launch background online single-pass parallel parity sync for all
    /// present `MemberState::Syncing` parity slots (`ParitySlotState::Syncing`).
    pub(super) fn start_sync_parity(self: &Rc<Self>, targets: Vec<SyncParityTargetPlan>) {
        if self.boot.read_only || self.shutdown_flag.get() || targets.is_empty() {
            return;
        }
        if self.jobs.rebuild.running() || self.jobs.try_begin(&self.jobs.sync_parity).is_none() {
            log::warn!("skipping boot parity sync: another rebuild/sync job is already running");
            return;
        }

        let core_targets: Vec<(usize, u64)> = targets
            .iter()
            .map(|t| (t.parity_idx, t.start_bytes))
            .collect();
        if let Err(e) = self.core.start_parity_sync_at_cursor(&core_targets) {
            self.jobs.sync_parity.abort();
            log::error!("could not initialize online parity sync: {e}");
            return;
        }

        let job = SyncParityJob::new(Rc::clone(self), targets);
        self.publish_job_started(
            &self.jobs.sync_parity,
            Some(JobTarget {
                disk: job.disk_label.clone(),
                guid: (job.targets.len() == 1).then_some(job.targets[0].plan.part_uuid.as_guid()),
            }),
            LiveJobSnapshot::SyncParity(job.initial_report()),
        );
        log::info!(
            "starting online parity sync for {} (min start offset {})",
            job.disk_label,
            job.initial_min_cursor
        );

        self.spawn(async move {
            job.run().await;
        });
    }
}

#[cfg(test)]
#[derive(Clone, Copy)]
pub(super) enum TestSyncParityFlushFault {
    TransientErr(usize),
    MissingSlot(usize),
}

#[cfg(test)]
thread_local! {
    static TEST_SYNC_PARITY_FLUSH_FAULT: Cell<Option<TestSyncParityFlushFault>> =
        const { Cell::new(None) };
}

#[cfg(test)]
pub(super) struct TestSyncParityFlushFaultGuard;

#[cfg(test)]
impl Drop for TestSyncParityFlushFaultGuard {
    fn drop(&mut self) {
        TEST_SYNC_PARITY_FLUSH_FAULT.with(|c| c.set(None));
    }
}

#[cfg(test)]
pub(super) fn inject_test_sync_parity_flush_fault(
    fault: TestSyncParityFlushFault,
) -> TestSyncParityFlushFaultGuard {
    TEST_SYNC_PARITY_FLUSH_FAULT.with(|c| c.set(Some(fault)));
    TestSyncParityFlushFaultGuard
}

#[cfg(test)]
fn apply_test_sync_flush_fault(
    mut flushes: [Option<ferraid_core::blockdev::DevResult<()>>; MAX_PARITY],
) -> [Option<ferraid_core::blockdev::DevResult<()>>; MAX_PARITY] {
    if let Some(fault) = TEST_SYNC_PARITY_FLUSH_FAULT.with(|c| c.take()) {
        match fault {
            TestSyncParityFlushFault::TransientErr(idx) if idx < MAX_PARITY => {
                flushes[idx] = Some(Err(ferraid_core::blockdev::DevError::Io {
                    errno: libc::EAGAIN,
                    transient: true,
                }));
            }
            TestSyncParityFlushFault::MissingSlot(idx) if idx < MAX_PARITY => {
                flushes[idx] = None;
            }
            _ => {}
        }
    }
    flushes
}
