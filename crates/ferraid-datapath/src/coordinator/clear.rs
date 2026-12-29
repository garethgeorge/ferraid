//! Online parallel data-disk clearing (`ClearJob`) for newly added
//! `MemberState::Clearing` data disks (`ferraid disk add --data`).
//!
//! Contracts & invariants:
//! - Runs online after boot recovery completes, paced by [`super::jobs::JobPacer`]
//!   while existing data vdevs serve guest I/O immediately and existing `Ok`
//!   parities remain `Healthy` and clean.
//! - Uses [`ferraid_core::array::ArrayCore::start_clear_at_cursor`] so multiple
//!   `Clearing` data disks clear concurrently with a single shared zero buffer
//!   (`SWEEP_CHUNK_BYTES`, zero stripe locks in `Payload`), then zero any
//!   expanded parity tail `[existing_cover..target_cover)` once across
//!   `writable_parity()`.
//! - Pause/resume-only online (`JobRegistry::clear` has `pauseable: true`,
//!   `cancellable: false`); operators abandon an unwanted clearing disk via
//!   offline `ferraid disk remove` (zero resync).
//! - Checkpoints to `<intent_dir>/<pool_id>/checkpoints.state`:
//!   - Periodic (`rebuild_checkpoint_bytes` / `rebuild_checkpoint_interval`):
//!     flushes clearing disks (in `Payload`) or writable parity (in
//!     `ParityTail`) without calling `core.flush_all()`.
//!   - Mandatory immediately on `Payload -> ParityTail` transition (strictly
//!     after `clear_step` flushed the disk's full payload).
//!   - Pause / graceful shutdown: target-only flush (`flush_clearing_disks` /
//!     `flush_clear_parity_tail`) + checkpoint (no `core.flush_all()` needed).
//! - On each clearing disk completion: promotes `Clearing -> Healthy`, calls
//!   `commit_config_adding_replica` (`Clearing -> Ok`, activating its blank GPT
//!   Partition 2, AND atomically persisting `MemberState::Failed` +
//!   `checked_add(1)` `parity_epoch` for every runtime-failed `Ok | Syncing`
//!   parity member in that same commit), strictly AFTER commit removes that
//!   disk's entry from `checkpoints.state`, and pushes a [`LateAttachRequest`]
//!   carrying the freshly committed `ArrayMeta` + `config_hash_hex`.
//! - Fatal I/O errors on a clearing disk keep `MemberState::Clearing` in
//!   `ConfigMirror` (NEVER `MemberState::Failed`, preserving `P = 1` parity
//!   tolerance), emit `DiskFailed`, and remove its `checkpoints.state` entry.
//! - On exit (completion or early exit), drains into
//!   [`CoordState::maybe_start_next_pending_boot_job`] so queued `SyncParity`
//!   targets always start cleanly.

use std::cell::RefCell;
use std::path::PathBuf;
use std::rc::Rc;

use ferraid_core::array::{
    ClearDiskSnapshot, ClearPhase, ClearReport, ClearTargetInit, DiskHealth, OpKind, OpUnit,
    Progress,
};
use ferraid_core::checkpoints::{TaskCheckpoint, TaskKind};
use ferraid_core::meta::{
    MemberRole, MemberState, PayloadPartUuid, PoolGuid, format_member_display,
};
use ferraid_proto::status::{EventKind, JobOutcome, JobTerminalState, LiveJobSnapshot, Severity};

use super::CoordState;
use super::boot::{ClearTargetPlan, VdevSpec};
use super::jobs::{
    CheckpointAction, CheckpointCadence, StepJobOutcome, check_parity_epoch_overflow,
    drive_step_job_with_hook, resolve_extra_replica,
};
use super::mailbox::LateAttachRequest;
use crate::disk::checkpoints::checkpoints_path;

#[derive(Clone, Copy, PartialEq, Eq)]
enum TargetResolution {
    Active,
    Promoted,
    Failed,
}

struct ClearJob {
    state: Rc<CoordState>,
    targets: Vec<ClearTargetPlan>,
    existing_cover: u64,
    array_guid: PoolGuid,
    checkpoints_file: PathBuf,
    disk_label: String,
    primary_guid: ferraid_core::meta::Guid,
    resolutions: RefCell<Vec<TargetResolution>>,
    persisted_phases: RefCell<Vec<ClearPhase>>,
    persisted_cursors: RefCell<Vec<u64>>,
    commit_errors: RefCell<Vec<String>>,
}

impl ClearJob {
    fn new(state: Rc<CoordState>, targets: Vec<ClearTargetPlan>) -> Self {
        debug_assert!(!targets.is_empty());
        let array_guid =
            PoolGuid::try_new(state.boot.array_guid).expect("boot array_guid must be non-zero");
        let checkpoints_file =
            checkpoints_path(&state.boot.intent_log_dir, &state.boot.array_guid.to_hex());
        let disk_label = targets
            .iter()
            .map(|t| t.label.as_str())
            .collect::<Vec<_>>()
            .join(",");
        let primary_guid = targets[0].part_uuid.as_guid();
        let existing_cover = state.core.existing_data_cover();
        let persisted_phases = targets.iter().map(|t| t.start_phase).collect();
        let persisted_cursors = targets.iter().map(|t| t.start_cursor_bytes).collect();
        let resolutions = vec![TargetResolution::Active; targets.len()];

        Self {
            state,
            targets,
            existing_cover,
            array_guid,
            checkpoints_file,
            disk_label,
            primary_guid,
            resolutions: RefCell::new(resolutions),
            persisted_phases: RefCell::new(persisted_phases),
            persisted_cursors: RefCell::new(persisted_cursors),
            commit_errors: RefCell::new(Vec::new()),
        }
    }

    fn initial_report(&self) -> ClearReport {
        self.state
            .core
            .clear_report()
            .unwrap_or_else(|| ClearReport {
                progress: Progress {
                    kind: OpKind::Clear,
                    unit: OpUnit::Bytes,
                    cursor: 0,
                    total: self.targets.iter().map(|t| t.vdev_size_bytes).sum(),
                    done: false,
                },
                active_disks: self.targets.len() as u32,
                promoted_disks: 0,
                failed_disks: 0,
            })
    }

    fn build_checkpoint_entry(
        &self,
        idx: usize,
        phase: ClearPhase,
        cursor_bytes: u64,
        clean_pause: bool,
    ) -> TaskCheckpoint {
        let t = &self.targets[idx];
        TaskCheckpoint {
            task_kind: TaskKind::ClearData,
            clean_pause,
            phase: phase.to_wire(),
            old_part_uuid: t.part_uuid,
            new_part_uuid: t.part_uuid,
            new_meta_part_uuid: t.meta_part_uuid,
            new_intent_part_uuid: None,
            cursor_bytes,
            parity_epoch: 0,
        }
    }

    fn live_snapshots(&self) -> Vec<Option<ClearDiskSnapshot>> {
        let snaps = self.state.core.clear_disk_snapshots();
        self.targets
            .iter()
            .map(|t| {
                snaps
                    .as_ref()
                    .and_then(|list| list.iter().find(|s| s.data_idx == t.data_idx).copied())
            })
            .collect()
    }

    async fn write_entries(&self, entries: Vec<TaskCheckpoint>) {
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

    async fn promote_target(&self, idx: usize) {
        let t = &self.targets[idx];
        let part_uuid = t.part_uuid;
        let extra = resolve_extra_replica(
            part_uuid,
            t.meta_dev.as_ref(),
            t.meta_part_uuid,
            &t.label,
            "clearing disk",
        );

        let display = format_member_display(&t.label, part_uuid.as_guid());
        let extra_replica = match extra {
            Ok(r) => r,
            Err(e) => {
                log::error!("online clear of {display} complete but replica setup failed: {e}");
                self.commit_errors
                    .borrow_mut()
                    .push(format!("{}: {e}", t.label));
                return;
            }
        };

        // Pre-check `parity_epoch.checked_add(1)` overflow for any active
        // parity member before entering `commit_config_adding_replica` so the
        // atomic edit closure below can never panic.
        {
            let (doc, _) = self.state.config.current();
            let active_parity_pus: Vec<PayloadPartUuid> = doc
                .members_of(MemberRole::Parity)
                .filter(|m| matches!(m.state, MemberState::Ok | MemberState::Syncing))
                .map(|m| m.part_uuid)
                .collect();
            if let Err(msg) = check_parity_epoch_overflow(&doc, &active_parity_pus) {
                log::error!("online clear of {display} complete but commit aborted: {msg}");
                self.commit_errors
                    .borrow_mut()
                    .push(format!("{}: {msg}", t.label));
                return;
            }
        }

        // CRITICAL S0 invariant: in the single `ConfigMirror` commit promoting
        // `Clearing -> Ok`, atomically persist `MemberState::Failed` +
        // `checked_add(1)` `parity_epoch` for EVERY runtime-failed parity
        // member (preventing a parity disk that failed mid-`ParityTail` from
        // returning on reboot with `state = Ok` and a clean, unzeroed tail).
        let fenced_parities: RefCell<Vec<(String, PayloadPartUuid, bool)>> =
            RefCell::new(Vec::new());
        let core = Rc::clone(&self.state.core);
        let commit = self
            .state
            .commit_config_adding_replica(extra_replica, |m| {
                let health = core.health();
                let failed_parity_pus: Vec<PayloadPartUuid> = m
                    .members_with_refs()
                    .filter(|(mm, dref)| {
                        mm.role() == MemberRole::Parity
                            && matches!(mm.state, MemberState::Ok | MemberState::Syncing)
                            && health.iter().any(|&(d, h)| {
                                d == *dref && matches!(h, DiskHealth::Failed | DiskHealth::Absent)
                            })
                    })
                    .map(|(mm, _)| mm.part_uuid)
                    .collect();

                let mut fenced_info = Vec::new();
                for mm in &m.members {
                    if failed_parity_pus.contains(&mm.part_uuid) {
                        fenced_info.push((
                            mm.label(),
                            mm.part_uuid,
                            mm.state == MemberState::Syncing,
                        ));
                    }
                }
                if !failed_parity_pus.is_empty() {
                    m.fail_parity_members_bumping_epoch(&failed_parity_pus)
                        .expect("pre-checked parity_epoch overflow");
                }
                *fenced_parities.borrow_mut() = fenced_info;

                if let Some(mm) = m.members.iter_mut().find(|mm| mm.part_uuid == part_uuid) {
                    mm.state = MemberState::Ok;
                }
            })
            .await;

        match commit {
            Ok(seqno) => {
                self.resolutions.borrow_mut()[idx] = TargetResolution::Promoted;
                let fenced = fenced_parities.into_inner();
                if !fenced.is_empty() {
                    let guids: Vec<_> = fenced.iter().map(|(_, pu, _)| pu.as_guid()).collect();
                    self.state.record_runtime_disk_failures(&guids);
                    for (label, pu, was_syncing) in &fenced {
                        self.state.peek.emit_event(
                            Severity::Info,
                            EventKind::FailurePersisted {
                                disk: label.clone(),
                                guid: Some(pu.as_guid()),
                                seqno,
                            },
                        );
                        if *was_syncing {
                            self.state
                                .remove_checkpoint_offload(
                                    &self.checkpoints_file,
                                    self.array_guid,
                                    *pu,
                                    label,
                                )
                                .await;
                        }
                    }
                }

                // Strictly AFTER config commit succeeds, remove this disk's
                // checkpoint entry from `checkpoints.state`.
                self.state
                    .remove_checkpoint_offload(
                        &self.checkpoints_file,
                        self.array_guid,
                        part_uuid,
                        &t.label,
                    )
                    .await;

                // Send cold-path `LateAttachRequest` carrying the freshly
                // committed `ArrayMeta` and `config_hash_hex`.
                let (committed_meta, committed_seqno) = self.state.config.current();
                match committed_meta.config_hash_hex() {
                    Ok(config_hash_hex) => {
                        self.state.late_attach_tx.push(LateAttachRequest {
                            vdev: VdevSpec {
                                dref: t.dref,
                                label: t.label.clone(),
                                guid: part_uuid.as_guid(),
                                size_bytes: t.vdev_size_bytes,
                                io_align: t.io_align,
                                expose_at_boot: true,
                            },
                            config_hash_hex,
                            meta: committed_meta,
                            seqno: committed_seqno,
                        });
                    }
                    Err(e) => {
                        log::error!(
                            "online clear of {display} committed (seqno {seqno}) but computing \
                             config_hash for late-attach failed: {e}"
                        );
                        self.commit_errors
                            .borrow_mut()
                            .push(format!("{}: config_hash failed: {e}", t.label));
                    }
                }

                self.state.sync_array_state();
                self.state.publish_snapshot();
                log::info!("online clear of {display} complete (config seqno {seqno})");
            }
            Err(e) => {
                log::error!("online clear of {display} complete but config commit failed: {e}");
                self.commit_errors
                    .borrow_mut()
                    .push(format!("{}: config commit failed: {e}", t.label));
            }
        }
    }

    async fn record_failed_target(&self, idx: usize) {
        let t = &self.targets[idx];
        let guid = t.part_uuid.as_guid();
        let display = format_member_display(&t.label, guid);

        // CRITICAL failure-isolation invariant: NEVER persist `MemberState::Failed`
        // into `ConfigMirror` for a `Clearing` disk (keeping `MemberState::Clearing`
        // preserves `P = 1` parity tolerance; operator removes offline with zero resync).
        self.state.record_runtime_disk_failures(&[guid]);
        self.resolutions.borrow_mut()[idx] = TargetResolution::Failed;
        self.state
            .remove_checkpoint_offload(
                &self.checkpoints_file,
                self.array_guid,
                t.part_uuid,
                &t.label,
            )
            .await;
        self.state.sync_array_state();
        self.state.publish_snapshot();
        log::warn!(
            "clearing disk {display} failed (ClearingFailed); keeping MemberState::Clearing in \
             config to preserve parity tolerance — run offline `ferraid disk remove` to drop it"
        );
    }

    /// Reconcile any clearing target that transitioned out of `Clearing`
    /// (either promoted `Clearing -> Healthy` or fatally marked `ClearingFailed`).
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
                .unwrap_or(DiskHealth::ClearingFailed);
            match h {
                DiskHealth::Healthy => self.promote_target(idx).await,
                DiskHealth::ClearingFailed | DiskHealth::Failed | DiskHealth::Absent => {
                    self.record_failed_target(idx).await;
                }
                DiskHealth::Clearing | DiskHealth::Rebuilding | DiskHealth::Syncing => {}
            }
        }
    }

    /// Persist mandatory `Payload -> ParityTail` transition checkpoints for any
    /// active target whose phase flipped to `ParityTail` (strictly after
    /// `clear_step` already flushed that disk's full payload).
    async fn checkpoint_payload_to_tail_transitions(&self) {
        let snaps = self.live_snapshots();
        let needs_parity_fence = snaps.iter().enumerate().any(|(idx, s)| {
            self.resolutions.borrow()[idx] == TargetResolution::Active
                && self.persisted_phases.borrow()[idx] == ClearPhase::Payload
                && s.is_some_and(|sn| {
                    sn.phase == ClearPhase::ParityTail
                        && sn.flushed_tail_cursor > self.existing_cover
                })
        });
        let parity_fenced = if needs_parity_fence {
            match self.state.ensure_failed_parity_persisted().await {
                Ok(()) => true,
                Err(e) => {
                    log::warn!(
                        "refusing to advance ParityTail transition checkpoint past {} for {}: {e}",
                        self.existing_cover,
                        self.disk_label
                    );
                    false
                }
            }
        } else {
            true
        };

        let mut entries = Vec::new();
        {
            let res = self.resolutions.borrow();
            let mut phases = self.persisted_phases.borrow_mut();
            let mut cursors = self.persisted_cursors.borrow_mut();
            for idx in 0..self.targets.len() {
                if res[idx] != TargetResolution::Active {
                    continue;
                }
                if let Some(snap) = snaps[idx]
                    && snap.phase == ClearPhase::ParityTail
                    && phases[idx] == ClearPhase::Payload
                {
                    let tail_cur = if parity_fenced {
                        snap.flushed_tail_cursor
                    } else {
                        snap.flushed_tail_cursor.min(self.existing_cover)
                    };
                    phases[idx] = ClearPhase::ParityTail;
                    cursors[idx] = tail_cur;
                    entries.push(self.build_checkpoint_entry(
                        idx,
                        ClearPhase::ParityTail,
                        tail_cur,
                        false,
                    ));
                }
            }
        }
        self.write_entries(entries).await;
    }

    /// Flush active `Payload` clearing disks and/or `ParityTail` writable
    /// parities (NO `core.flush_all()` needed — zeroing is idempotent) and
    /// persist checkpoints for every flushed active target.
    async fn flush_targets_and_checkpoint(&self, clean_pause: bool) {
        let pre_snaps = self.live_snapshots();
        let has_payload = pre_snaps.iter().enumerate().any(|(idx, s)| {
            self.resolutions.borrow()[idx] == TargetResolution::Active
                && s.is_some_and(|sn| sn.phase == ClearPhase::Payload)
        });
        let has_tail = pre_snaps.iter().enumerate().any(|(idx, s)| {
            self.resolutions.borrow()[idx] == TargetResolution::Active
                && s.is_some_and(|sn| sn.phase == ClearPhase::ParityTail)
        });

        let payload_flushes = if has_payload {
            self.state.core.flush_clearing_disks().await
        } else {
            Vec::new()
        };
        let mut tail_flushed = if has_tail {
            match self.state.core.flush_clear_parity_tail().await {
                Ok(flushed_cursor) => Some(flushed_cursor),
                Err(e) => {
                    log::warn!(
                        "ClearJob ParityTail flush for {} failed: {e}",
                        self.disk_label
                    );
                    None
                }
            }
        } else {
            None
        };

        // CRITICAL S0 invariant: before advancing any `ParityTail` checkpoint
        // past `existing_cover`, synchronously persist `MemberState::Failed` +
        // `parity_epoch += 1` for every runtime-failed `Ok | Syncing` parity so
        // a power cut cannot let an unzeroed parity return `Ok` with a clean tail.
        if let Some(cur) = tail_flushed
            && cur > self.existing_cover
            && let Err(e) = self.state.ensure_failed_parity_persisted().await
        {
            log::warn!(
                "refusing to advance ParityTail checkpoint to {cur} for {} until failed parity is persisted: {e}",
                self.disk_label
            );
            tail_flushed = None;
        }

        self.reconcile_target_transitions().await;
        let post_snaps = self.live_snapshots();

        let mut entries = Vec::new();
        {
            let res = self.resolutions.borrow();
            let mut phases = self.persisted_phases.borrow_mut();
            let mut cursors = self.persisted_cursors.borrow_mut();
            for (idx, t) in self.targets.iter().enumerate() {
                if res[idx] != TargetResolution::Active {
                    continue;
                }
                let Some(snap) = post_snaps[idx] else {
                    continue;
                };
                match snap.phase {
                    ClearPhase::Payload => {
                        let flushed_ok = payload_flushes
                            .iter()
                            .find(|&&(d_idx, _)| d_idx == t.data_idx)
                            .is_some_and(|(_, r)| r.is_ok());
                        if flushed_ok {
                            let cur = pre_snaps[idx].map_or(snap.cursor_bytes, |s| s.cursor_bytes);
                            phases[idx] = ClearPhase::Payload;
                            cursors[idx] = cur;
                            entries.push(self.build_checkpoint_entry(
                                idx,
                                ClearPhase::Payload,
                                cur,
                                clean_pause,
                            ));
                        } else if clean_pause {
                            entries.push(self.build_checkpoint_entry(
                                idx,
                                phases[idx],
                                cursors[idx],
                                false,
                            ));
                        }
                    }
                    ClearPhase::ParityTail => {
                        if tail_flushed.is_some() {
                            phases[idx] = ClearPhase::ParityTail;
                            cursors[idx] = snap.flushed_tail_cursor;
                            entries.push(self.build_checkpoint_entry(
                                idx,
                                ClearPhase::ParityTail,
                                snap.flushed_tail_cursor,
                                clean_pause,
                            ));
                        } else if clean_pause {
                            entries.push(self.build_checkpoint_entry(
                                idx,
                                phases[idx],
                                cursors[idx],
                                false,
                            ));
                        }
                    }
                }
            }
        }
        self.write_entries(entries).await;
    }

    async fn clear_clean_pause_on_resume(&self) {
        let mut entries = Vec::new();
        {
            let res = self.resolutions.borrow();
            let phases = self.persisted_phases.borrow();
            let cursors = self.persisted_cursors.borrow();
            for idx in 0..self.targets.len() {
                if res[idx] == TargetResolution::Active {
                    entries.push(self.build_checkpoint_entry(
                        idx,
                        phases[idx],
                        cursors[idx],
                        false,
                    ));
                }
            }
        }
        self.write_entries(entries).await;
    }

    async fn drive_clear(&self) -> StepJobOutcome<ClearReport> {
        let init_cursor = self.initial_report().progress.cursor;
        let cadence = CheckpointCadence::new(
            init_cursor,
            self.state.boot.rebuild_checkpoint_bytes,
            self.state.boot.rebuild_checkpoint_interval,
        );
        let pacer = self.state.job_pacer();
        drive_step_job_with_hook(
            &self.state.jobs.clear,
            &self.state.shutdown_flag,
            Some(&pacer),
            |step_bytes| {
                let cadence = &cadence;
                async move {
                    if cadence.take_resumed_from_pause() {
                        self.clear_clean_pause_on_resume().await;
                    }
                    self.state.core.clear_step(step_bytes).await
                }
            },
            || None,
            |r| LiveJobSnapshot::Clear(*r),
            |r| r.progress.done,
            |r| {
                let cursor = r.progress.cursor;
                let action =
                    cadence.evaluate(cursor, &self.state.jobs.clear, &self.state.shutdown_flag);
                let cadence = &cadence;
                async move {
                    self.reconcile_target_transitions().await;
                    if !self.state.jobs.clear.is_preempted() {
                        self.checkpoint_payload_to_tail_transitions().await;
                    }
                    match action {
                        CheckpointAction::DeferShutdown | CheckpointAction::None => {}
                        CheckpointAction::Pause => {
                            self.flush_targets_and_checkpoint(true).await;
                            cadence.mark_checkpointed(cursor, true);
                        }
                        CheckpointAction::Periodic => {
                            self.flush_targets_and_checkpoint(false).await;
                            cadence.mark_checkpointed(cursor, false);
                        }
                    }
                }
            },
        )
        .await
    }

    async fn run(self) {
        // Persist initial checkpoint entries before stepping so an immediate
        // crash is reflected consistently in `checkpoints.state`.
        {
            let init_entries: Vec<TaskCheckpoint> = (0..self.targets.len())
                .map(|idx| {
                    self.build_checkpoint_entry(
                        idx,
                        self.targets[idx].start_phase,
                        self.targets[idx].start_cursor_bytes,
                        false,
                    )
                })
                .collect();
            self.write_entries(init_entries).await;
        }

        let fallback_report = self.initial_report();
        let outcome = self.drive_clear().await;

        let preempted = self.state.jobs.clear.is_preempted();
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
                            "online clear completed but promotion failed: {}",
                            commit_errs.join("; ")
                        ),
                    }
                } else if !failed_labels.is_empty() {
                    JobTerminalState::Failed {
                        message: format!(
                            "online clear failed on {}; remaining clearing disks completed",
                            failed_labels.join(", ")
                        ),
                    }
                } else {
                    JobTerminalState::Succeeded
                };
                (report, terminal)
            }
            StepJobOutcome::Interrupted(last) if preempted => {
                // Preempted by an urgent online `ReplaceJob`: do NOT write
                // `checkpoints.state` (preventing mutual `TaskCheckpoints`
                // overwrite); re-queue remaining active clearing targets at
                // their durably flushed phase/cursor so `ReplaceJob` chains
                // back into `ClearJob` via `maybe_start_next_pending_boot_job`.
                let mut requeued = Vec::new();
                {
                    let res = self.resolutions.borrow();
                    let phases = self.persisted_phases.borrow();
                    let cursors = self.persisted_cursors.borrow();
                    for (idx, t) in self.targets.iter().enumerate() {
                        if res[idx] == TargetResolution::Active {
                            let mut next = t.clone();
                            next.start_phase = phases[idx];
                            next.start_cursor_bytes = cursors[idx];
                            requeued.push(next);
                        }
                    }
                }
                if !requeued.is_empty() {
                    let mut pending = self.state.pending_clear_data.borrow_mut();
                    for t in requeued {
                        if !pending.iter().any(|p| p.part_uuid == t.part_uuid) {
                            pending.push(t);
                        }
                    }
                }
                let _ = self.state.core.detach_clear();
                log::info!(
                    "online clear of {} suspended for urgent rebuild; will resume automatically once rebuild finishes",
                    self.disk_label
                );
                (
                    last.unwrap_or(fallback_report),
                    JobTerminalState::Interrupted,
                )
            }
            StepJobOutcome::Interrupted(last) => {
                self.flush_targets_and_checkpoint(true).await;
                let _ = self.state.core.detach_clear();
                log::info!(
                    "online clear of {} interrupted by shutdown; resumes from checkpoints.state on next start",
                    self.disk_label
                );
                (
                    last.unwrap_or(fallback_report),
                    JobTerminalState::Interrupted,
                )
            }
            StepJobOutcome::Cancelled(last) => {
                let _ = self.state.core.detach_clear();
                (last.unwrap_or(fallback_report), JobTerminalState::Cancelled)
            }
            StepJobOutcome::Failed(last, e) => {
                self.reconcile_target_transitions().await;
                let _ = self.state.core.detach_clear();
                log::error!("online clear of {} failed: {e}", self.disk_label);
                (
                    last.unwrap_or(fallback_report),
                    JobTerminalState::Failed {
                        message: e.to_string(),
                    },
                )
            }
        };

        let completed = self.state.jobs.clear.complete(
            JobOutcome::Clear {
                disks: self.disk_label.clone(),
                report,
            },
            terminal,
        );
        self.state.finish_job(&self.state.jobs.clear, completed);
        if !preempted {
            self.state.maybe_start_next_pending_boot_job();
        }
    }
}

impl CoordState {
    /// Preempt any in-flight `ClearJob` and wait until it has detached and
    /// re-queued its remaining targets into `pending_clear_data`, ensuring
    /// `ReplaceJob` has exclusive ownership of `checkpoints.state`.
    pub(super) async fn preempt_clear_for_replace(&self) {
        if self.jobs.clear.request_preempt() {
            self.jobs.clear.wait_idle().await;
        }
    }
    /// Drain any boot-queued `ClearData` targets and start parallel online
    /// `ClearJob`. Returns `true` iff a `ClearJob` was successfully spawned.
    pub(super) fn maybe_start_pending_clear_data(self: &Rc<Self>) -> bool {
        if self.boot.read_only || self.shutdown_flag.get() || self.jobs.clear.running() {
            return false;
        }
        let queued = std::mem::take(&mut *self.pending_clear_data.borrow_mut());
        if queued.is_empty() {
            return false;
        }
        let health = self.core.health();
        let (doc, _) = self.config.current();
        let active: Vec<ClearTargetPlan> = queued
            .into_iter()
            .filter(|t| {
                let live_clearing = health
                    .iter()
                    .find(|&&(d, _)| d == t.dref)
                    .is_some_and(|&(_, h)| h == DiskHealth::Clearing);
                let cfg_clearing = doc
                    .member(t.part_uuid)
                    .is_some_and(|m| m.state == MemberState::Clearing);
                live_clearing && cfg_clearing
            })
            .collect();
        if active.is_empty() {
            return false;
        }
        self.start_clear_data(active)
    }

    /// Auto-launch background online parallel clearing for all present
    /// `MemberState::Clearing` data slots (`DataSlotState::Clearing`).
    pub(super) fn start_clear_data(self: &Rc<Self>, targets: Vec<ClearTargetPlan>) -> bool {
        if self.boot.read_only || self.shutdown_flag.get() || targets.is_empty() {
            return false;
        }
        if self.jobs.try_begin(&self.jobs.clear).is_none() {
            log::warn!("skipping boot online clear: another clear job is already running");
            return false;
        }

        let core_targets: Vec<ClearTargetInit> = targets
            .iter()
            .map(|t| ClearTargetInit {
                data_idx: t.data_idx,
                phase: t.start_phase,
                cursor_bytes: t.start_cursor_bytes,
            })
            .collect();
        if let Err(e) = self.core.start_clear_at_cursor(&core_targets) {
            self.jobs.clear.abort();
            log::error!("could not initialize online data clear: {e}");
            return false;
        }

        let job = ClearJob::new(Rc::clone(self), targets);
        self.jobs
            .clear
            .set_target_disk(job.disk_label.clone(), job.primary_guid);
        self.jobs
            .clear
            .publish_snapshot(LiveJobSnapshot::Clear(job.initial_report()));
        self.sync_array_state();
        self.publish_snapshot();
        self.peek.emit_event(
            Severity::Info,
            EventKind::JobStarted {
                op: OpKind::Clear,
                disk: Some(job.disk_label.clone()),
                guid: Some(job.primary_guid),
            },
        );
        log::info!("starting online parallel clear for {}", job.disk_label);

        self.spawn(async move {
            job.run().await;
        });
        true
    }
}
