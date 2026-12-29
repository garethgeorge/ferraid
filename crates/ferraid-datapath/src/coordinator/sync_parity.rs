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
//!   shutdown (`core.flush_all()` + `core.flush_rebuilding_parities()`).
//! - Promotes each finished parity atomically via
//!   [`CoordState::commit_config_adding_replica`] (`Syncing -> Ok`, activating
//!   its blank GPT Partition 2), removing its `checkpoints.state` entry strictly
//!   AFTER the config commit succeeds.
//! - If a syncing parity fails fatally at runtime, persists `Syncing -> Failed`
//!   with `parity_epoch += 1` and removes its `checkpoints.state` entry while
//!   allowing any healthy sibling syncing parity to finish.

use std::cell::RefCell;
use std::path::PathBuf;
use std::rc::Rc;

use ferraid_core::array::{DiskHealth, OpKind, OpUnit, Progress, RebuildReport};
use ferraid_core::checkpoints::{TaskCheckpoint, TaskKind};
use ferraid_core::disk_ref::DiskRef;
use ferraid_core::meta::{MemberState, PoolGuid, format_member_display};
use ferraid_core::parity::MAX_PARITY;
use ferraid_proto::status::{EventKind, JobOutcome, JobTerminalState, LiveJobSnapshot, Severity};

use super::CoordState;
use super::boot::SyncParityTargetPlan;
use super::jobs::{
    CheckpointAction, CheckpointCadence, StepJobOutcome, drive_step_job_with_hook,
    resolve_extra_replica,
};
use crate::disk::checkpoints::checkpoints_path;

#[derive(Clone, Copy, PartialEq, Eq)]
enum TargetResolution {
    Active,
    Promoted,
    Failed,
}

struct SyncParityJob {
    state: Rc<CoordState>,
    targets: Vec<SyncParityTargetPlan>,
    array_guid: PoolGuid,
    checkpoints_file: PathBuf,
    total_bytes: u64,
    disk_label: String,
    primary_dref: DiskRef,
    primary_guid: ferraid_core::meta::Guid,
    initial_min_cursor: u64,
    recompute_regions: Vec<u64>,
    resolutions: RefCell<Vec<TargetResolution>>,
    persisted_cursors: RefCell<Vec<u64>>,
    commit_errors: RefCell<Vec<String>>,
}

impl SyncParityJob {
    fn new(state: Rc<CoordState>, targets: Vec<SyncParityTargetPlan>) -> Self {
        debug_assert!(!targets.is_empty());
        let array_guid =
            PoolGuid::try_new(state.boot.array_guid).expect("boot array_guid must be non-zero");
        let checkpoints_file =
            checkpoints_path(&state.boot.intent_log_dir, &state.boot.array_guid.to_hex());
        let total_bytes = state.boot.parity_cover;
        let disk_label = targets
            .iter()
            .map(|t| t.label.as_str())
            .collect::<Vec<_>>()
            .join(",");
        let primary_dref = targets[0].dref;
        let primary_guid = targets[0].part_uuid.as_guid();
        let initial_min_cursor = targets
            .iter()
            .map(|t| t.start_bytes)
            .min()
            .unwrap_or(0)
            .min(total_bytes);
        let mut recompute_regions: Vec<u64> = targets
            .iter()
            .flat_map(|t| t.recompute_regions.iter().copied())
            .collect();
        recompute_regions.sort_unstable();
        recompute_regions.dedup();
        let persisted_cursors = targets.iter().map(|t| t.start_bytes).collect();
        let resolutions = vec![TargetResolution::Active; targets.len()];

        Self {
            state,
            targets,
            array_guid,
            checkpoints_file,
            total_bytes,
            disk_label,
            primary_dref,
            primary_guid,
            initial_min_cursor,
            recompute_regions,
            resolutions: RefCell::new(resolutions),
            persisted_cursors: RefCell::new(persisted_cursors),
            commit_errors: RefCell::new(Vec::new()),
        }
    }

    fn initial_report(&self) -> RebuildReport {
        RebuildReport {
            target: self.primary_dref,
            progress: Progress {
                kind: OpKind::SyncParity,
                unit: OpUnit::Bytes,
                cursor: self.initial_min_cursor,
                total: self.total_bytes,
                done: false,
            },
            read_errors: 0,
        }
    }

    fn build_checkpoint_entry(
        &self,
        idx: usize,
        cursor_bytes: u64,
        clean_pause: bool,
    ) -> TaskCheckpoint {
        let t = &self.targets[idx];
        TaskCheckpoint {
            task_kind: TaskKind::SyncParity,
            clean_pause,
            phase: 0,
            old_part_uuid: t.part_uuid,
            new_part_uuid: t.part_uuid,
            new_meta_part_uuid: t.meta_part_uuid,
            new_intent_part_uuid: t.intent_part_uuid,
            cursor_bytes,
            parity_epoch: t.parity_epoch,
        }
    }

    async fn upsert_entries(&self, entries: Vec<TaskCheckpoint>) {
        let _ = self
            .state
            .persist_checkpoints_offload(
                &self.checkpoints_file,
                self.array_guid,
                entries,
                &self.disk_label,
            )
            .await;
    }

    async fn remove_entry(&self, idx: usize) {
        self.state
            .remove_checkpoint_offload(
                &self.checkpoints_file,
                self.array_guid,
                self.targets[idx].part_uuid,
                &self.targets[idx].label,
            )
            .await;
    }

    fn current_live_cursors(&self) -> Vec<u64> {
        let core_cursors = self.state.core.rebuild_parity_cursors();
        let persisted = self.persisted_cursors.borrow();
        self.targets
            .iter()
            .enumerate()
            .map(|(idx, t)| {
                core_cursors
                    .and_then(|c| c.get(t.parity_idx).copied().flatten())
                    .unwrap_or(persisted[idx])
            })
            .collect()
    }

    async fn promote_target(&self, idx: usize) {
        let t = &self.targets[idx];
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
                        self.resolutions.borrow_mut()[idx] = TargetResolution::Promoted;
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
        let t = &self.targets[idx];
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
        self.resolutions.borrow_mut()[idx] = TargetResolution::Failed;
        self.remove_entry(idx).await;
        self.state.sync_array_state();
        self.state.publish_snapshot();
    }

    /// Reconcile any target parity that has transitioned out of `Syncing`
    /// (either promoted to `Healthy` or fatally marked `Failed`).
    async fn reconcile_target_transitions(&self) {
        let health = self.state.core.health();
        for idx in 0..self.targets.len() {
            if self.resolutions.borrow()[idx] != TargetResolution::Active {
                continue;
            }
            let dref = self.targets[idx].dref;
            let h = health
                .iter()
                .find(|&&(d, _)| d == dref)
                .map(|&(_, h)| h)
                .unwrap_or(DiskHealth::Failed);
            match h {
                DiskHealth::Healthy => self.promote_target(idx).await,
                DiskHealth::Failed | DiskHealth::Absent => self.persist_failed_target(idx).await,
                DiskHealth::Syncing
                | DiskHealth::Rebuilding
                | DiskHealth::Clearing
                | DiskHealth::ClearingFailed => {}
            }
        }
    }

    async fn write_active_checkpoints(
        &self,
        cursors: &[u64],
        clean_flags: &[bool],
        write_mask: &[bool],
    ) {
        let mut entries = Vec::new();
        {
            let res = self.resolutions.borrow();
            let mut persisted = self.persisted_cursors.borrow_mut();
            for idx in 0..self.targets.len() {
                if res[idx] != TargetResolution::Active {
                    continue;
                }
                if write_mask[idx] {
                    persisted[idx] = cursors[idx];
                    entries.push(self.build_checkpoint_entry(idx, cursors[idx], clean_flags[idx]));
                }
            }
        }
        self.upsert_entries(entries).await;
    }

    async fn flush_targets_and_checkpoint(&self) {
        let live_cursors = self.current_live_cursors();
        let flush_res = self.state.core.flush_rebuilding_parities().await;
        self.reconcile_target_transitions().await;

        let mut write_mask = vec![false; self.targets.len()];
        let clean_flags = vec![false; self.targets.len()];
        {
            let res = self.resolutions.borrow();
            for (idx, t) in self.targets.iter().enumerate() {
                if res[idx] != TargetResolution::Active {
                    continue;
                }
                match flush_res.get(t.parity_idx).and_then(|o| o.as_ref()) {
                    Some(Ok(())) => write_mask[idx] = true,
                    Some(Err(e)) => {
                        log::warn!(
                            "SyncParity checkpoint flush of {} at offset {} failed: {e}",
                            t.label,
                            live_cursors[idx]
                        );
                    }
                    None => {}
                }
            }
        }
        self.write_active_checkpoints(&live_cursors, &clean_flags, &write_mask)
            .await;
    }

    async fn flush_all_and_checkpoint_clean_pause(&self) {
        let live_cursors = self.current_live_cursors();
        let core_ok = self.state.flush_all_for_pause(&self.disk_label).await;
        let target_flushes: [Option<ferraid_core::blockdev::DevResult<()>>; MAX_PARITY] =
            self.state.core.flush_rebuilding_parities().await;
        self.reconcile_target_transitions().await;

        let mut write_mask = vec![false; self.targets.len()];
        let mut clean_flags = vec![false; self.targets.len()];
        let mut effective_cursors = live_cursors;
        {
            let res = self.resolutions.borrow();
            let persisted = self.persisted_cursors.borrow();
            for (idx, t) in self.targets.iter().enumerate() {
                if res[idx] != TargetResolution::Active {
                    continue;
                }
                let target_ok = matches!(
                    target_flushes.get(t.parity_idx).and_then(|o| o.as_ref()),
                    Some(Ok(()))
                );
                write_mask[idx] = true;
                if target_ok {
                    clean_flags[idx] = core_ok;
                } else {
                    // Target flush failed: never advance durable cursor beyond
                    // last known flushed offset, and mark unclean.
                    effective_cursors[idx] = persisted[idx];
                    clean_flags[idx] = false;
                }
            }
        }
        self.write_active_checkpoints(&effective_cursors, &clean_flags, &write_mask)
            .await;
    }

    async fn drive_sync(&self) -> StepJobOutcome<RebuildReport> {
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
                        let cursors = self.persisted_cursors.borrow().clone();
                        let clean = vec![false; self.targets.len()];
                        let mask = vec![true; self.targets.len()];
                        self.write_active_checkpoints(&cursors, &clean, &mask).await;
                    }
                    self.state.core.rebuild_step(step_bytes).await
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
                            self.flush_all_and_checkpoint_clean_pause().await;
                            cadence.mark_checkpointed(cursor, true);
                        }
                        CheckpointAction::Periodic => {
                            self.flush_targets_and_checkpoint().await;
                            cadence.mark_checkpointed(cursor, false);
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
            let init_cursors: Vec<u64> = self.targets.iter().map(|t| t.start_bytes).collect();
            let clean = vec![false; self.targets.len()];
            let mask = vec![true; self.targets.len()];
            self.write_active_checkpoints(&init_cursors, &clean, &mask)
                .await;
        }

        let fallback_report = self.initial_report();
        let outcome = if !self.recompute_regions.is_empty() {
            match self
                .state
                .core
                .rebuild_regions(&self.recompute_regions)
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
                let failed_labels: Vec<String> = self
                    .targets
                    .iter()
                    .enumerate()
                    .filter(|(i, _)| self.resolutions.borrow()[*i] == TargetResolution::Failed)
                    .map(|(_, t)| t.label.clone())
                    .collect();
                let commit_errs = self.commit_errors.borrow().clone();
                let terminal = if !commit_errs.is_empty() {
                    JobTerminalState::Failed {
                        message: format!(
                            "parity sync completed but promotion failed: {}",
                            commit_errs.join("; ")
                        ),
                    }
                } else if !failed_labels.is_empty() {
                    JobTerminalState::Failed {
                        message: format!(
                            "parity sync completed for surviving parity; failed on {}",
                            failed_labels.join(", ")
                        ),
                    }
                } else {
                    JobTerminalState::Succeeded
                };
                (report, terminal)
            }
            StepJobOutcome::Interrupted(last) => {
                self.flush_all_and_checkpoint_clean_pause().await;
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
        let health = self.core.health();
        let (doc, _) = self.config.current();
        let active: Vec<SyncParityTargetPlan> = queued
            .into_iter()
            .filter_map(|mut t| {
                let live_syncing = health
                    .iter()
                    .find(|&&(d, _)| d == t.dref)
                    .is_some_and(|&(_, h)| h == DiskHealth::Syncing);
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
        self.jobs
            .sync_parity
            .set_target_disk(job.disk_label.clone(), job.primary_guid);
        self.jobs
            .sync_parity
            .publish_snapshot(LiveJobSnapshot::SyncParity(job.initial_report()));
        self.sync_array_state();
        self.publish_snapshot();
        self.peek.emit_event(
            Severity::Info,
            EventKind::JobStarted {
                op: OpKind::SyncParity,
                disk: Some(job.disk_label.clone()),
                guid: (job.targets.len() == 1).then_some(job.primary_guid),
            },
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
