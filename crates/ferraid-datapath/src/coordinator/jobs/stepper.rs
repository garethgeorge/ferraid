//! Cooperative async step drivers, shared checkpoint cadence & multi-target
//! transition helpers, and `CoordState` `checkpoints.state` offload methods.

use std::cell::Cell;
use std::future::Future;
use std::path::PathBuf;
use std::time::{Duration, Instant};

use ferraid_core::array::{ArrayError, DiskHealth};
use ferraid_core::checkpoints::TaskCheckpoint;
use ferraid_core::disk_ref::DiskRef;
use ferraid_core::layout::SWEEP_CHUNK_BYTES;
use ferraid_core::meta::{MetaPartUuid, PayloadPartUuid, PoolGuid};
use ferraid_proto::status::{JobTerminalState, LastSweepSummary, LiveJobSnapshot};

use super::super::CoordState;
use super::{BackgroundJob, JobPacer};
use crate::io::uring_dev::UringDev;

/// Outcome of driving a cooperative step-based background job: completed,
/// cancelled, interrupted by shutdown, or errored.
#[derive(Debug)]
pub(crate) enum StepJobOutcome<R> {
    Done(R),
    Cancelled(Option<R>),
    Interrupted(Option<R>),
    Failed(Option<R>, ArrayError),
}

/// Shared cooperative step loop backing [`drive_step_job`] and
/// [`drive_checkpointed_steps`]. Checks pause/test-gate/cancel/preempt/shutdown
/// strictly between batches and derives `(done, cursor)` from the published
/// [`LiveJobSnapshot::progress`].
#[allow(clippy::too_many_arguments)]
async fn drive_step_loop<R, PreFut, StepFut, PostFut>(
    job: &BackgroundJob,
    shutdown: &Cell<bool>,
    pacer: Option<&JobPacer>,
    mut pre_step: impl FnMut() -> PreFut,
    mut step_fn: impl FnMut(u64) -> StepFut,
    mut cancel_fn: impl FnMut() -> Option<R>,
    mut to_snapshot: impl FnMut(&R) -> LiveJobSnapshot,
    mut post_step: impl FnMut(u64) -> PostFut,
) -> StepJobOutcome<R>
where
    PreFut: Future<Output = ()>,
    StepFut: Future<Output = Result<R, ArrayError>>,
    PostFut: Future<Output = ()>,
{
    let mut last: Option<R> = None;
    loop {
        job.wait_if_paused(shutdown).await;
        #[cfg(any(test, feature = "test-utils"))]
        if !job.is_cancelled() && !job.is_preempted() && !shutdown.get() {
            job.wait_if_test_gated(shutdown).await;
            if job.is_paused() && !job.is_cancelled() && !job.is_preempted() && !shutdown.get() {
                continue;
            }
        }
        if job.is_cancelled() {
            return StepJobOutcome::Cancelled(cancel_fn().or(last));
        }
        if job.is_preempted() || shutdown.get() {
            return StepJobOutcome::Interrupted(last);
        }
        pre_step().await;
        let step_bytes = pacer.map_or(SWEEP_CHUNK_BYTES, JobPacer::step_bytes);
        match step_fn(step_bytes).await {
            Ok(r) => {
                let snap = to_snapshot(&r);
                let prog = snap.progress();
                job.publish_snapshot(snap);
                if prog.done {
                    return StepJobOutcome::Done(r);
                }
                if let Some(pacer) = pacer {
                    pacer.wait_if_busy(job, shutdown).await;
                }
                post_step(prog.cursor).await;
                last = Some(r);
            }
            // `ArrayError::Cancelled` means this step's SweepGen was already
            // cancelled (and possibly superseded by a restarted run); never
            // invoke `cancel_fn()` here or we could cancel the successor run.
            Err(ArrayError::Cancelled) => return StepJobOutcome::Cancelled(last),
            Err(e) => return StepJobOutcome::Failed(last, e),
        }
    }
}

/// Cooperative async driver for stateless background sweeps (`Scrub`, `Verify`)
/// with optional guest-activity-aware pacing.
pub(crate) async fn drive_step_job<R, StepFut>(
    job: &BackgroundJob,
    shutdown: &Cell<bool>,
    pacer: Option<&JobPacer>,
    step_fn: impl FnMut(u64) -> StepFut,
    cancel_fn: impl FnMut() -> Option<R>,
    to_snapshot: impl FnMut(&R) -> LiveJobSnapshot,
) -> StepJobOutcome<R>
where
    StepFut: Future<Output = Result<R, ArrayError>>,
{
    drive_step_loop(
        job,
        shutdown,
        pacer,
        || std::future::ready(()),
        step_fn,
        cancel_fn,
        to_snapshot,
        |_| std::future::ready(()),
    )
    .await
}

/// Outcome of flushing and persisting checkpoint state for one checkpointed
/// step driver (`ReplaceJob`, `ClearJob`, or `SyncParityJob`).
pub(in crate::coordinator) struct CheckpointFlushResult {
    /// True iff every active target's device flush AND `checkpoints.state`
    /// persistence succeeded (independent of `core.flush_all()`).
    pub(in crate::coordinator) persisted_all_targets: bool,
    /// Cursor recorded into `CheckpointCadence` (same units as `evaluate`).
    pub(in crate::coordinator) cadence_cursor: u64,
    /// True iff any entry wrote/attempted `clean_pause = true`.
    pub(in crate::coordinator) wrote_clean_pause: bool,
}

/// Monomorphized cold-path adapter for checkpointed background jobs
/// (`ReplaceJob`, `ClearJob`, `SyncParityJob`) driven by
/// [`drive_checkpointed_steps`].
pub(in crate::coordinator) trait CheckpointedStepper {
    type Report;

    fn cancel_core(&self) -> Option<Self::Report> {
        None
    }
    fn to_snapshot(&self, report: &Self::Report) -> LiveJobSnapshot;
    async fn clear_clean_pause_on_resume(&self);
    async fn step_core(&self, step_bytes: u64) -> Result<Self::Report, ArrayError>;
    async fn post_step(&self, _cursor: u64) {}
    async fn flush_and_checkpoint(&self, cursor: u64, clean_pause: bool) -> CheckpointFlushResult;
}

/// Monomorphized cooperative async driver for checkpointed background jobs.
/// Evaluates `cadence` **strictly after** [`CheckpointedStepper::post_step`] so
/// `Pause`, `Preempt`, or `Shutdown` arriving mid-promotion is honored on the
/// same step.
pub(in crate::coordinator) async fn drive_checkpointed_steps<S: CheckpointedStepper>(
    stepper: &S,
    job: &BackgroundJob,
    shutdown: &Cell<bool>,
    pacer: Option<&JobPacer>,
    cadence: &CheckpointCadence,
) -> StepJobOutcome<S::Report> {
    drive_step_loop(
        job,
        shutdown,
        pacer,
        || async {
            if cadence.take_resumed_from_pause() {
                stepper.clear_clean_pause_on_resume().await;
            }
        },
        |step_bytes| stepper.step_core(step_bytes),
        || stepper.cancel_core(),
        |r| stepper.to_snapshot(r),
        |cursor| async move {
            stepper.post_step(cursor).await;
            match cadence.evaluate(cursor, job, shutdown) {
                CheckpointAction::DeferShutdown | CheckpointAction::None => {}
                CheckpointAction::Pause => {
                    cadence.record_flush(stepper.flush_and_checkpoint(cursor, true).await);
                }
                CheckpointAction::Periodic => {
                    cadence.record_flush(stepper.flush_and_checkpoint(cursor, false).await);
                }
            }
        },
    )
    .await
}

/// Action decided by [`CheckpointCadence::evaluate`] on each non-terminal step
/// hook across `ReplaceJob`, `SyncParityJob`, and `ClearJob`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::coordinator) enum CheckpointAction {
    /// Shutdown is in progress; defer final checkpoint to the post-loop
    /// `StepJobOutcome::Interrupted` handler (prevents shutdown double-flush).
    DeferShutdown,
    /// Job just paused (not cancelling); flush and persist a pause checkpoint.
    Pause,
    /// Periodic byte or wall-clock threshold reached; flush target(s) and
    /// persist an unclean checkpoint.
    Periodic,
    /// No checkpoint due on this step.
    None,
}

/// Shared periodic / pause-transition checkpoint cadence tracker reused by
/// `ReplaceJob`, `SyncParityJob`, and `ClearJob`.
pub(in crate::coordinator) struct CheckpointCadence {
    last_ckpt_cursor: Cell<u64>,
    last_ckpt_at: Cell<Instant>,
    retry_after: Cell<Option<Instant>>,
    was_paused: Cell<bool>,
    bytes_threshold: u64,
    time_threshold: Duration,
}

impl CheckpointCadence {
    pub(in crate::coordinator) fn new(
        initial_cursor: u64,
        bytes_threshold: u64,
        time_threshold: Duration,
    ) -> Self {
        Self {
            last_ckpt_cursor: Cell::new(initial_cursor),
            last_ckpt_at: Cell::new(Instant::now()),
            retry_after: Cell::new(None),
            was_paused: Cell::new(false),
            bytes_threshold,
            time_threshold,
        }
    }

    /// Bounded backoff after a failed flush or checkpoint write: prevents both
    /// deferring retry for a full `bytes_threshold`/`time_threshold` window and
    /// hammering `flush()` on every 256 KiB step.
    pub(super) fn retry_cooldown(&self) -> Duration {
        self.time_threshold.min(Duration::from_secs(5))
    }

    /// Returns `true` once on the first step executed after resuming from a
    /// pause (so callers flip `clean_pause = false` on disk before stepping).
    pub(in crate::coordinator) fn take_resumed_from_pause(&self) -> bool {
        self.was_paused.replace(false)
    }

    /// Evaluate whether the post-step hook should write a pause or periodic
    /// checkpoint (or defer for shutdown).
    pub(in crate::coordinator) fn evaluate(
        &self,
        cursor: u64,
        job: &BackgroundJob,
        shutdown: &Cell<bool>,
    ) -> CheckpointAction {
        if shutdown.get() || job.is_preempted() {
            return CheckpointAction::DeferShutdown;
        }
        if job.is_paused() && !job.is_cancelled() {
            return CheckpointAction::Pause;
        }
        if let Some(until) = self.retry_after.get()
            && Instant::now() < until
        {
            return CheckpointAction::None;
        }
        let prev_cursor = self.last_ckpt_cursor.get();
        let should_ckpt = cursor > prev_cursor
            && (cursor.saturating_sub(prev_cursor) >= self.bytes_threshold
                || self.last_ckpt_at.get().elapsed() >= self.time_threshold);
        if should_ckpt {
            CheckpointAction::Periodic
        } else {
            CheckpointAction::None
        }
    }

    /// Record a durable checkpoint at `cursor`, clearing retry cooldown.
    pub(super) fn mark_checkpointed(&self, cursor: u64, paused: bool) {
        self.last_ckpt_cursor.set(cursor);
        self.last_ckpt_at.set(Instant::now());
        self.retry_after.set(None);
        if paused {
            self.was_paused.set(true);
        }
    }

    /// Record a failed flush/write, imposing bounded retry cooldown without
    /// advancing `last_ckpt_cursor`.
    pub(super) fn mark_attempt_failed(&self) {
        self.retry_after
            .set(Some(Instant::now() + self.retry_cooldown()));
    }

    /// Mark that at least one target attempted `clean_pause = true` so resume
    /// clears `clean_pause = false` even after a partial pause failure.
    fn mark_paused(&self) {
        self.was_paused.set(true);
    }

    /// Apply a completed [`CheckpointFlushResult`] to the cadence tracker.
    pub(in crate::coordinator) fn record_flush(&self, res: CheckpointFlushResult) {
        if res.persisted_all_targets {
            self.mark_checkpointed(res.cadence_cursor, res.wrote_clean_pause);
        } else {
            if res.wrote_clean_pause {
                self.mark_paused();
            }
            self.mark_attempt_failed();
        }
    }
}

/// Per-target resolution state for multi-target background jobs (`ClearJob`
/// and `SyncParityJob`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::coordinator) enum TargetResolution {
    Active,
    Promoted,
    Failed,
}

/// Reconcile any still-`Active` target in a multi-target background job
/// (`ClearJob` or `SyncParityJob`) that has transitioned out of its in-progress
/// health state into `Healthy` (promote) or a fatal state (fail).
pub(in crate::coordinator) async fn reconcile_target_transitions<T, PromoteFut, FailFut>(
    targets: &[T],
    dref_of: impl Fn(&T) -> DiskRef,
    resolution_of: impl Fn(&T) -> TargetResolution,
    disk_health: impl Fn(DiskRef) -> Option<DiskHealth>,
    mut on_promote: impl FnMut(usize) -> PromoteFut,
    mut on_fail: impl FnMut(usize) -> FailFut,
) where
    PromoteFut: Future<Output = ()>,
    FailFut: Future<Output = ()>,
{
    for (idx, target) in targets.iter().enumerate() {
        if resolution_of(target) != TargetResolution::Active {
            continue;
        }
        match disk_health(dref_of(target)) {
            Some(DiskHealth::Healthy) => on_promote(idx).await,
            None | Some(DiskHealth::Failed | DiskHealth::Absent | DiskHealth::ClearingFailed) => {
                on_fail(idx).await;
            }
            Some(DiskHealth::Clearing | DiskHealth::Rebuilding | DiskHealth::Syncing) => {}
        }
    }
}

/// Compute the terminal state for a multi-target background job (`ClearJob` or
/// `SyncParityJob`) once stepping finishes, giving promotion commit errors
/// precedence over per-target runtime failures.
pub(in crate::coordinator) fn resolve_multi_target_terminal<'a>(
    op_label: &str,
    targets: impl IntoIterator<Item = (&'a str, TargetResolution)>,
    commit_errors: &[String],
) -> JobTerminalState {
    if !commit_errors.is_empty() {
        return JobTerminalState::Failed {
            message: format!(
                "{op_label} completed but promotion failed: {}",
                commit_errors.join("; ")
            ),
        };
    }
    let mut failed_labels = Vec::new();
    let mut any_promoted = false;
    for (label, res) in targets {
        match res {
            TargetResolution::Promoted => any_promoted = true,
            TargetResolution::Failed => failed_labels.push(label),
            TargetResolution::Active => {}
        }
    }
    if !failed_labels.is_empty() {
        let suffix = if any_promoted {
            "; remaining targets completed"
        } else {
            ""
        };
        return JobTerminalState::Failed {
            message: format!("{op_label} failed on {}{suffix}", failed_labels.join(", ")),
        };
    }
    JobTerminalState::Succeeded
}

/// Resolve an optional newly activated Partition 2 replica tuple for
/// `commit_config_adding_replica` when promoting a `Clearing` data disk,
/// `Syncing` parity disk, or completed replacement.
pub(in crate::coordinator) fn resolve_extra_replica(
    part_uuid: PayloadPartUuid,
    meta_dev: Option<&UringDev>,
    meta_part_uuid: Option<MetaPartUuid>,
    label: &str,
    noun: &str,
) -> Result<Option<(PayloadPartUuid, MetaPartUuid, UringDev)>, String> {
    match (meta_dev, meta_part_uuid) {
        (Some(dev), Some(meta_pu)) => Ok(Some((part_uuid, meta_pu, dev.clone()))),
        (None, None) => Ok(None),
        (None, Some(_)) => Err(format!(
            "missing Partition 2 device slice for promoted {noun} {label}"
        )),
        (Some(_), None) => Err(format!(
            "missing meta_part_uuid for promoted {noun} {label}"
        )),
    }
}

impl CoordState {
    /// Path to `<intent_dir>/<pool_id>/checkpoints.state` for this pool.
    pub(in crate::coordinator) fn checkpoints_file(&self) -> PathBuf {
        crate::disk::checkpoints::checkpoints_path(
            &self.boot.intent_log_dir,
            &self.boot.array_guid.to_hex(),
        )
    }

    /// Drive a checkpointed background job (`ReplaceJob`, `ClearJob`, or
    /// `SyncParityJob`) using this pool's configured cadence and guest pacer.
    pub(in crate::coordinator) async fn drive_checkpointed<S: CheckpointedStepper>(
        &self,
        stepper: &S,
        job: &BackgroundJob,
        initial_cursor: u64,
    ) -> StepJobOutcome<S::Report> {
        let cadence = CheckpointCadence::new(
            initial_cursor,
            self.boot.rebuild_checkpoint_bytes,
            self.boot.rebuild_checkpoint_interval,
        );
        let pacer = self.job_pacer();
        drive_checkpointed_steps(stepper, job, &self.shutdown_flag, Some(&pacer), &cadence).await
    }

    /// Atomically upsert `entries` into `<intent_dir>/<pool_id>/checkpoints.state`
    /// via `smol::unblock`, logging any failure and publishing a fresh snapshot.
    pub(in crate::coordinator) async fn persist_checkpoints_offload(
        &self,
        entries: Vec<TaskCheckpoint>,
        context_label: &str,
    ) -> Result<(), String> {
        if entries.is_empty() {
            return Ok(());
        }
        let array_guid =
            PoolGuid::try_new(self.boot.array_guid).expect("boot array_guid must be non-zero");
        let path = self.checkpoints_file();
        let res = self
            .run_offload(move || {
                crate::disk::checkpoints::upsert_checkpoints(&path, array_guid, &entries)
                    .map_err(|e| format!("{e:#}"))
            })
            .await;
        let out = match res {
            Ok(Ok(())) => Ok(()),
            Ok(Err(e)) => {
                log::warn!("persisting checkpoints.state for {context_label} failed: {e}");
                Err(e)
            }
            Err(e) => {
                let msg = format!("offload checkpoint write failed: {e}");
                log::warn!("persisting checkpoints.state for {context_label} failed: {msg}");
                Err(msg)
            }
        };
        self.publish_snapshot();
        out
    }

    /// Atomically remove `member_part_uuid` from `checkpoints.state` via
    /// `smol::unblock`, logging any failure.
    pub(in crate::coordinator) async fn remove_checkpoint_offload(
        &self,
        member_part_uuid: PayloadPartUuid,
        context_label: &str,
    ) {
        let Some(array_guid) = PoolGuid::try_new(self.boot.array_guid) else {
            return;
        };
        let path = self.checkpoints_file();
        let res = self
            .run_offload(move || {
                crate::disk::checkpoints::remove_checkpoint_for_member(
                    &path,
                    array_guid,
                    member_part_uuid,
                )
                .map_err(|e| format!("{e:#}"))
            })
            .await;
        match res {
            Ok(Ok(_)) => {}
            Ok(Err(e)) => {
                log::warn!("removing checkpoint for {context_label} failed: {e}");
            }
            Err(e) => {
                log::warn!("offload checkpoint removal for {context_label} failed: {e}");
            }
        }
    }

    /// Atomically persist `summary` into `<intent_dir>/<pool_id>/checkpoints.state`
    /// via `smol::unblock`, logging any failure without aborting sweep completion.
    pub(in crate::coordinator) async fn persist_last_sweep_offload(
        &self,
        summary: LastSweepSummary,
    ) {
        let Ok(pool_guid) = PoolGuid::try_from(self.boot.array_guid) else {
            return;
        };
        let path = self.checkpoints_file();
        match self
            .run_offload(move || {
                crate::disk::checkpoints::write_last_sweep(&path, pool_guid, &summary)
                    .map_err(|e| format!("{e:#}"))
            })
            .await
        {
            Ok(Ok(())) => {}
            Ok(Err(e)) => {
                log::warn!("failed to persist last_sweep in checkpoints.state: {e}");
            }
            Err(e) => {
                log::warn!("failed to persist last_sweep in checkpoints.state: {e}");
            }
        }
    }

    /// Flush all writable members in `ArrayCore` for clean-pause checkpointing,
    /// logging any error and returning whether the flush succeeded.
    pub(in crate::coordinator) async fn flush_all_for_pause(&self, label: &str) -> bool {
        match self.core.flush_all().await {
            Ok(()) => true,
            Err(e) => {
                log::warn!("clean-pause array flush for {label} failed: {e}");
                false
            }
        }
    }
}
