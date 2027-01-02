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

use std::cell::{Cell, RefCell};
use std::rc::Rc;

use ferraid_core::array::{
    ArrayError, ClearDiskSnapshot, ClearPhase, ClearReport, ClearTargetInit, DiskHealth, OpKind,
    OpUnit, Progress,
};
use ferraid_core::checkpoints::{TaskCheckpoint, TaskKind};
use ferraid_core::meta::{MemberRole, MemberState, PayloadPartUuid, format_member_display};
use ferraid_proto::status::{EventKind, JobOutcome, JobTerminalState, LiveJobSnapshot, Severity};

use super::CoordState;
use super::boot::{ClearTargetPlan, VdevSpec};
use super::faults::{
    FailedParityFencedProof, check_parity_epoch_overflow, unpersisted_failed_parity_pus,
};
use super::jobs::{
    CheckpointFlushResult, CheckpointedStepper, JobTarget, StepJobOutcome, TargetResolution,
    reconcile_target_transitions, resolve_extra_replica, resolve_multi_target_terminal,
};
use super::mailbox::LateAttachRequest;

mod checkpoint_spec {
    use ferraid_core::array::ClearPhase;

    use super::FailedParityFencedProof;

    /// Checked checkpoint descriptor ensuring no `ClearPhase::ParityTail`
    /// cursor advances past `existing_cover` without a
    /// [`FailedParityFencedProof`]. Inner variants are private so callers can
    /// only construct instances through the checked constructors below.
    #[derive(Clone, Copy)]
    pub(super) struct ClearCheckpointSpec(Inner);

    #[derive(Clone, Copy)]
    enum Inner {
        Payload(u64),
        ParityTailWithinCover(u64),
        ParityTailFenced(u64, FailedParityFencedProof),
    }

    impl ClearCheckpointSpec {
        pub(super) fn payload(cursor: u64) -> Self {
            Self(Inner::Payload(cursor))
        }

        pub(super) fn parity_tail_within_cover(cursor: u64, existing_cover: u64) -> Self {
            assert!(
                cursor <= existing_cover,
                "ParityTail checkpoint {cursor} exceeds existing_cover {existing_cover} \
                 without FailedParityFencedProof"
            );
            Self(Inner::ParityTailWithinCover(cursor))
        }

        pub(super) fn parity_tail_fenced(cursor: u64, proof: FailedParityFencedProof) -> Self {
            Self(Inner::ParityTailFenced(cursor, proof))
        }

        pub(super) fn into_phase_cursor(self) -> (ClearPhase, u64) {
            match self.0 {
                Inner::Payload(cursor) => (ClearPhase::Payload, cursor),
                Inner::ParityTailWithinCover(cursor) => (ClearPhase::ParityTail, cursor),
                Inner::ParityTailFenced(cursor, _proof) => (ClearPhase::ParityTail, cursor),
            }
        }
    }
}

use checkpoint_spec::ClearCheckpointSpec;

struct ClearTarget {
    plan: ClearTargetPlan,
    resolution: Cell<TargetResolution>,
    persisted_phase: Cell<ClearPhase>,
    persisted_cursor: Cell<u64>,
}

struct ClearJob {
    state: Rc<CoordState>,
    targets: Vec<ClearTarget>,
    existing_cover: u64,
    disk_label: String,
    commit_errors: RefCell<Vec<String>>,
}

impl ClearJob {
    fn new(state: Rc<CoordState>, plans: Vec<ClearTargetPlan>) -> Self {
        debug_assert!(!plans.is_empty());
        let disk_label = plans
            .iter()
            .map(|t| t.label.as_str())
            .collect::<Vec<_>>()
            .join(",");
        let existing_cover = state.core.existing_data_cover();
        let targets = plans
            .into_iter()
            .map(|plan| {
                let start_phase = plan.start_phase;
                let start_cursor = plan.start_cursor_bytes;
                ClearTarget {
                    plan,
                    resolution: Cell::new(TargetResolution::Active),
                    persisted_phase: Cell::new(start_phase),
                    persisted_cursor: Cell::new(start_cursor),
                }
            })
            .collect();

        Self {
            state,
            targets,
            existing_cover,
            disk_label,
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
                    total: self
                        .targets
                        .iter()
                        .map(|t| self.state.boot.vdevs[t.plan.data_idx].size_bytes)
                        .sum(),
                    done: false,
                },
                active_disks: self.targets.len() as u32,
                promoted_disks: 0,
                failed_disks: 0,
            })
    }

    fn build_checkpoint_entry(
        &self,
        t: &ClearTarget,
        spec: ClearCheckpointSpec,
        clean_pause: bool,
    ) -> TaskCheckpoint {
        let (phase, cursor_bytes) = spec.into_phase_cursor();
        TaskCheckpoint {
            task_kind: TaskKind::ClearData,
            clean_pause,
            phase: phase.to_wire(),
            old_part_uuid: t.plan.part_uuid,
            new_part_uuid: t.plan.part_uuid,
            new_meta_part_uuid: t.plan.meta_part_uuid,
            new_intent_part_uuid: None,
            cursor_bytes,
            parity_epoch: 0,
        }
    }

    fn parity_tail_spec(
        &self,
        cursor: u64,
        proof: Option<FailedParityFencedProof>,
    ) -> Option<ClearCheckpointSpec> {
        if cursor <= self.existing_cover {
            Some(ClearCheckpointSpec::parity_tail_within_cover(
                cursor,
                self.existing_cover,
            ))
        } else {
            proof.map(|p| ClearCheckpointSpec::parity_tail_fenced(cursor, p))
        }
    }

    fn max_persisted_parity_tail(&self) -> u64 {
        self.targets
            .iter()
            .filter(|t| {
                t.resolution.get() == TargetResolution::Active
                    && t.persisted_phase.get() == ClearPhase::ParityTail
            })
            .map(|t| t.persisted_cursor.get())
            .max()
            .unwrap_or(self.existing_cover)
    }

    fn persisted_checkpoint_spec(
        &self,
        t: &ClearTarget,
        proof: Option<FailedParityFencedProof>,
    ) -> Option<ClearCheckpointSpec> {
        match t.persisted_phase.get() {
            ClearPhase::Payload => Some(ClearCheckpointSpec::payload(t.persisted_cursor.get())),
            ClearPhase::ParityTail => self.parity_tail_spec(t.persisted_cursor.get(), proof),
        }
    }

    fn live_snapshots(&self) -> Vec<Option<ClearDiskSnapshot>> {
        let snaps = self.state.core.clear_disk_snapshots();
        self.targets
            .iter()
            .map(|t| {
                snaps
                    .as_ref()
                    .and_then(|list| list.iter().find(|s| s.data_idx == t.plan.data_idx).copied())
            })
            .collect()
    }

    async fn write_entries(&self, entries: Vec<TaskCheckpoint>) -> bool {
        self.state
            .persist_checkpoints_offload(entries, &self.disk_label)
            .await
            .is_ok()
    }

    /// CRITICAL S0 barrier: before advancing any `ParityTail` checkpoint past
    /// `existing_cover`, synchronously persist `MemberState::Failed` +
    /// `parity_epoch += 1` for every runtime-failed `Ok | Syncing` parity so a
    /// power cut cannot let an unzeroed parity return `Ok` with a clean tail.
    async fn ensure_parity_tail_fenced(
        &self,
        target_cursor: u64,
        context: &str,
    ) -> Result<Option<FailedParityFencedProof>, ()> {
        if target_cursor <= self.existing_cover {
            return Ok(None);
        }
        match self.state.ensure_failed_parity_persisted().await {
            Ok(proof) => Ok(Some(proof)),
            Err(e) => {
                log::warn!(
                    "refusing to advance {context} checkpoint to {target_cursor} for {} \
                     until failed parity is persisted: {e}",
                    self.disk_label
                );
                Err(())
            }
        }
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
                let failed_parity_pus = unpersisted_failed_parity_pus(m, &core);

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
                target.resolution.set(TargetResolution::Promoted);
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
                            self.state.remove_checkpoint_offload(*pu, label).await;
                        }
                    }
                }

                // Strictly AFTER config commit succeeds, remove this disk's
                // checkpoint entry from `checkpoints.state`.
                self.state
                    .remove_checkpoint_offload(part_uuid, &t.label)
                    .await;

                // Send cold-path `LateAttachRequest` carrying the freshly
                // committed `ArrayMeta` and `config_hash_hex`.
                let (committed_meta, committed_seqno) = self.state.config.current();
                match committed_meta.config_hash_hex() {
                    Ok(config_hash_hex) => {
                        let vdev_spec = &self.state.boot.vdevs[t.data_idx];
                        self.state.late_attach_tx.push(LateAttachRequest {
                            vdev: VdevSpec {
                                dref: t.dref(),
                                label: t.label.clone(),
                                guid: part_uuid.as_guid(),
                                size_bytes: vdev_spec.size_bytes,
                                io_align: vdev_spec.io_align,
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
        let target = &self.targets[idx];
        let t = &target.plan;
        let guid = t.part_uuid.as_guid();
        let display = format_member_display(&t.label, guid);

        // CRITICAL failure-isolation invariant: NEVER persist `MemberState::Failed`
        // into `ConfigMirror` for a `Clearing` disk (keeping `MemberState::Clearing`
        // preserves `P = 1` parity tolerance; operator removes offline with zero resync).
        self.state.record_runtime_disk_failures(&[guid]);
        target.resolution.set(TargetResolution::Failed);
        self.state
            .remove_checkpoint_offload(t.part_uuid, &t.label)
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
        reconcile_target_transitions(
            &self.targets,
            |t| t.plan.dref(),
            |t| t.resolution.get(),
            |dref| self.state.core.disk_health(dref),
            |idx| self.promote_target(idx),
            |idx| self.record_failed_target(idx),
        )
        .await;
    }

    /// Persist mandatory `Payload -> ParityTail` transition checkpoints for any
    /// active target whose phase flipped to `ParityTail` (strictly after
    /// `clear_step` already flushed that disk's full payload).
    async fn checkpoint_payload_to_tail_transitions(&self) {
        let snaps = self.live_snapshots();
        let max_transition_tail = self
            .targets
            .iter()
            .zip(snaps.iter())
            .filter(|(t, _)| {
                t.resolution.get() == TargetResolution::Active
                    && t.persisted_phase.get() == ClearPhase::Payload
            })
            .filter_map(|(_, s)| {
                s.filter(|sn| sn.phase == ClearPhase::ParityTail)
                    .map(|sn| sn.flushed_tail_cursor)
            })
            .max()
            .unwrap_or(self.existing_cover);
        let parity_proof = self
            .ensure_parity_tail_fenced(max_transition_tail, "ParityTail transition")
            .await
            .ok()
            .flatten();

        let mut entries = Vec::new();
        for (t, snap) in self.targets.iter().zip(snaps.iter()) {
            if t.resolution.get() != TargetResolution::Active {
                continue;
            }
            if let Some(snap) = *snap
                && snap.phase == ClearPhase::ParityTail
                && t.persisted_phase.get() == ClearPhase::Payload
            {
                let spec = if let Some(proof) = parity_proof {
                    ClearCheckpointSpec::parity_tail_fenced(snap.flushed_tail_cursor, proof)
                } else {
                    ClearCheckpointSpec::parity_tail_within_cover(
                        snap.flushed_tail_cursor.min(self.existing_cover),
                        self.existing_cover,
                    )
                };
                let (phase, tail_cur) = spec.into_phase_cursor();
                t.persisted_phase.set(phase);
                t.persisted_cursor.set(tail_cur);
                entries.push(self.build_checkpoint_entry(t, spec, false));
            }
        }
        let _ = self.write_entries(entries).await;
    }

    /// Flush active `Payload` clearing disks and/or `ParityTail` writable
    /// parities (NO `core.flush_all()` needed — zeroing is idempotent) and
    /// persist checkpoints for every flushed active target.
    ///
    /// Returns `(all_ok, any_clean_attempted)`: `all_ok` is `true` iff every
    /// active target's flush AND the `checkpoints.state` write succeeded;
    /// `any_clean_attempted` is `true` iff at least one entry was submitted
    /// with `clean_pause = true` (even if `fdatasync` returned `Err`, so resume
    /// always overwrites `clean_pause = false`).
    async fn flush_targets_and_checkpoint(&self, clean_pause: bool) -> (bool, bool) {
        let pre_snaps = self.live_snapshots();
        let has_payload = self.targets.iter().zip(pre_snaps.iter()).any(|(t, s)| {
            t.resolution.get() == TargetResolution::Active
                && s.is_some_and(|sn| sn.phase == ClearPhase::Payload)
        });
        let has_tail = self.targets.iter().zip(pre_snaps.iter()).any(|(t, s)| {
            t.resolution.get() == TargetResolution::Active
                && s.is_some_and(|sn| sn.phase == ClearPhase::ParityTail)
        });

        let payload_flushes = if has_payload {
            #[cfg(not(test))]
            let flushes = self.state.core.flush_clearing_disks().await;
            #[cfg(test)]
            let flushes =
                apply_test_payload_flush_fault(self.state.core.flush_clearing_disks().await);
            flushes
        } else {
            Vec::new()
        };
        let mut tail_flushed = if has_tail {
            #[cfg(not(test))]
            let tail_res = self.state.core.flush_clear_parity_tail().await;
            #[cfg(test)]
            let tail_res =
                apply_test_parity_tail_flush_fault(self.state.core.flush_clear_parity_tail().await);
            match tail_res {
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

        let mut tail_fence_attempted = false;
        let mut tail_proof: Option<FailedParityFencedProof> = None;
        if let Some(cur) = tail_flushed {
            tail_fence_attempted = true;
            match self.ensure_parity_tail_fenced(cur, "ParityTail").await {
                Ok(proof) => tail_proof = proof,
                Err(()) => tail_flushed = None,
            }
        }

        self.reconcile_target_transitions().await;
        let post_snaps = self.live_snapshots();

        // If `clean_pause` needs to downgrade an already-fenced `ParityTail`
        // checkpoint (`persisted_cursor > existing_cover`) after a parity flush
        // error, attempt fencing once so the downgrade entry carries a fresh
        // proof without ever advancing past `persisted_cursor`.
        if clean_pause && tail_flushed.is_none() && !tail_fence_attempted {
            let max_persisted_tail = self.max_persisted_parity_tail();
            if let Ok(proof) = self
                .ensure_parity_tail_fenced(max_persisted_tail, "ParityTail pause")
                .await
            {
                tail_proof = proof;
            }
        }

        let mut all_flushed = true;
        let mut any_clean = false;
        let mut entries = Vec::new();
        for (idx, t) in self.targets.iter().enumerate() {
            if t.resolution.get() != TargetResolution::Active {
                continue;
            }
            let Some(snap) = post_snaps[idx] else {
                continue;
            };
            let new_spec = match snap.phase {
                ClearPhase::Payload => payload_flushes
                    .iter()
                    .find(|&&(d_idx, _)| d_idx == t.plan.data_idx)
                    .is_some_and(|(_, r)| r.is_ok())
                    .then(|| {
                        let cur = pre_snaps[idx].map_or(snap.cursor_bytes, |s| s.cursor_bytes);
                        ClearCheckpointSpec::payload(cur)
                    }),
                ClearPhase::ParityTail => tail_flushed.and_then(|flushed_cur| {
                    self.parity_tail_spec(snap.flushed_tail_cursor.min(flushed_cur), tail_proof)
                }),
            };
            if let Some(spec) = new_spec {
                let (phase, cur) = spec.into_phase_cursor();
                t.persisted_phase.set(phase);
                t.persisted_cursor.set(cur);
                any_clean |= clean_pause;
                entries.push(self.build_checkpoint_entry(t, spec, clean_pause));
            } else {
                all_flushed = false;
                if clean_pause && let Some(spec) = self.persisted_checkpoint_spec(t, tail_proof) {
                    entries.push(self.build_checkpoint_entry(t, spec, false));
                }
            }
        }
        let persisted = self.write_entries(entries).await;
        (all_flushed && persisted, any_clean)
    }

    async fn run(self) {
        // Persist initial checkpoint entries (`clean_pause = false`) before
        // stepping so an immediate crash is reflected consistently on disk.
        self.clear_clean_pause_on_resume().await;

        let fallback_report = self.initial_report();
        let outcome = self
            .state
            .drive_checkpointed(
                &self,
                &self.state.jobs.clear,
                fallback_report.progress.cursor,
            )
            .await;

        let preempted = self.state.jobs.clear.is_preempted();
        let (report, terminal) = match outcome {
            StepJobOutcome::Done(report) => {
                self.reconcile_target_transitions().await;
                let terminal = resolve_multi_target_terminal(
                    "online clear",
                    self.targets
                        .iter()
                        .map(|t| (t.plan.label.as_str(), t.resolution.get())),
                    &self.commit_errors.borrow(),
                );
                (report, terminal)
            }
            StepJobOutcome::Interrupted(last) if preempted => {
                // Preempted by an urgent online `ReplaceJob`: do NOT write
                // `checkpoints.state` (preventing mutual `TaskCheckpoints`
                // overwrite); re-queue remaining active clearing targets at
                // their durably flushed phase/cursor so `ReplaceJob` chains
                // back into `ClearJob` via `maybe_start_next_pending_boot_job`.
                let requeued: Vec<ClearTargetPlan> = self
                    .targets
                    .iter()
                    .filter(|t| t.resolution.get() == TargetResolution::Active)
                    .map(|t| {
                        let mut next = t.plan.clone();
                        next.start_phase = t.persisted_phase.get();
                        next.start_cursor_bytes = t.persisted_cursor.get();
                        next
                    })
                    .collect();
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
                let _ = self.flush_targets_and_checkpoint(true).await;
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

impl CheckpointedStepper for ClearJob {
    type Report = ClearReport;

    fn to_snapshot(&self, report: &ClearReport) -> LiveJobSnapshot {
        LiveJobSnapshot::Clear(*report)
    }

    async fn clear_clean_pause_on_resume(&self) {
        // Intentionally fence failed parities eagerly before resuming a
        // `ParityTail` cursor already past `existing_cover`.
        let max_tail = self.max_persisted_parity_tail();
        let tail_proof = self
            .ensure_parity_tail_fenced(max_tail, "ParityTail resume")
            .await
            .ok()
            .flatten();

        let entries = self
            .targets
            .iter()
            .filter(|t| t.resolution.get() == TargetResolution::Active)
            .filter_map(|t| {
                let spec = self.persisted_checkpoint_spec(t, tail_proof)?;
                Some(self.build_checkpoint_entry(t, spec, false))
            })
            .collect();
        let _ = self.write_entries(entries).await;
    }

    async fn step_core(&self, step_bytes: u64) -> Result<ClearReport, ArrayError> {
        self.state.core.clear_step(step_bytes).await
    }

    async fn post_step(&self, _cursor: u64) {
        self.reconcile_target_transitions().await;
        if !self.state.jobs.clear.is_preempted() {
            self.checkpoint_payload_to_tail_transitions().await;
        }
    }

    async fn flush_and_checkpoint(&self, cursor: u64, clean_pause: bool) -> CheckpointFlushResult {
        let (persisted_all_targets, wrote_clean_pause) =
            self.flush_targets_and_checkpoint(clean_pause).await;
        CheckpointFlushResult {
            persisted_all_targets,
            cadence_cursor: cursor,
            wrote_clean_pause,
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
        let (doc, _) = self.config.current();
        let active: Vec<ClearTargetPlan> = queued
            .into_iter()
            .filter(|t| {
                let live_clearing = self.core.disk_health(t.dref()) == Some(DiskHealth::Clearing);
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
        self.publish_job_started(
            &self.jobs.clear,
            Some(JobTarget {
                disk: job.disk_label.clone(),
                guid: (job.targets.len() == 1).then_some(job.targets[0].plan.part_uuid.as_guid()),
            }),
            LiveJobSnapshot::Clear(job.initial_report()),
        );
        log::info!("starting online parallel clear for {}", job.disk_label);

        self.spawn(async move {
            job.run().await;
        });
        true
    }
}

#[cfg(test)]
#[derive(Clone, Copy)]
pub(super) enum TestClearFlushFault {
    Payload(usize),
    ParityTail,
}

#[cfg(test)]
thread_local! {
    static TEST_CLEAR_FLUSH_FAULT: Cell<Option<TestClearFlushFault>> = const { Cell::new(None) };
}

#[cfg(test)]
pub(super) struct TestClearFlushFaultGuard;

#[cfg(test)]
impl Drop for TestClearFlushFaultGuard {
    fn drop(&mut self) {
        TEST_CLEAR_FLUSH_FAULT.with(|c| c.set(None));
    }
}

#[cfg(test)]
pub(super) fn inject_test_clear_flush_fault(
    fault: TestClearFlushFault,
) -> TestClearFlushFaultGuard {
    TEST_CLEAR_FLUSH_FAULT.with(|c| c.set(Some(fault)));
    TestClearFlushFaultGuard
}

#[cfg(test)]
pub(super) fn has_pending_test_clear_flush_fault() -> bool {
    TEST_CLEAR_FLUSH_FAULT.with(|c| c.get().is_some())
}

#[cfg(test)]
fn apply_test_payload_flush_fault(
    mut flushes: Vec<(usize, ferraid_core::blockdev::DevResult<()>)>,
) -> Vec<(usize, ferraid_core::blockdev::DevResult<()>)> {
    let fault = TEST_CLEAR_FLUSH_FAULT.with(|c| match c.get() {
        Some(TestClearFlushFault::Payload(idx)) => {
            c.set(None);
            Some(idx)
        }
        _ => None,
    });
    if let Some(fail_idx) = fault {
        for (d_idx, res) in &mut flushes {
            if *d_idx == fail_idx {
                *res = Err(ferraid_core::blockdev::DevError::Io {
                    errno: libc::EAGAIN,
                    transient: true,
                });
            }
        }
    }
    flushes
}

#[cfg(test)]
fn apply_test_parity_tail_flush_fault(
    res: Result<u64, ferraid_core::array::ArrayError>,
) -> Result<u64, ferraid_core::array::ArrayError> {
    let fail = TEST_CLEAR_FLUSH_FAULT.with(|c| {
        if matches!(c.get(), Some(TestClearFlushFault::ParityTail)) {
            c.set(None);
            true
        } else {
            false
        }
    });
    if fail {
        Err(ferraid_core::array::ArrayError::Dev(
            ferraid_core::blockdev::DevError::Io {
                errno: libc::EAGAIN,
                transient: true,
            },
        ))
    } else {
        res
    }
}
