//! Reusable bookkeeping cell for background storage work (`Recovery`,
//! `Rebuild`, `Scrub`, `Verify`, `IdleClear`), cooperative `Cancel`/`Pause`
//! tokens, guest-activity-aware pacing, and the async step drivers.
//!
//! Sliding-window rate/ETA calculation (`RateWindow`) runs client-side in
//! `ferraid-cli`; snapshots published here carry cumulative average rates.
//!
//! Preserves the two load-bearing publication orderings:
//! 1. **Acceptance before reply:** call [`BackgroundJob::publish_snapshot`]
//!    (and publish [`super::peek::CoreSnapshot`]) BEFORE replying acceptance so
//!    a racing status read never sees an accepted job as absent.
//! 2. **Outcome before progress clears:** [`JobRegistry::finish_job`] records
//!    the [`CompletedJob`] into `history` FIRST, then clears the in-flight
//!    snapshot and running flag so "progress gone" always implies "outcome
//!    visible".

use std::cell::{Cell, RefCell};
use std::future::Future;
use std::pin::Pin;
use std::rc::Rc;
use std::sync::Arc;
use std::task::{Context, Poll, Waker};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use ferraid_core::array::{OpKind, OpUnit, Progress, RecoveryReport};
use ferraid_proto::rpc::{JobAction, RpcErrorCode};
use ferraid_proto::status::{
    CompletedJob, EventKind, JobHistory, JobOutcome, JobTerminalState, LiveJobSnapshot, OpProgress,
    Severity, WindowedRate,
};

use super::faults::FailedDataPersistedProof;
use super::mailbox::{CoordRpcError, EventfdDoorbell};
use super::peek::PeekHandle;
use super::{CoordState, Core};

mod pacer;
mod stepper;
#[cfg(any(test, feature = "test-utils"))]
mod test_gate;
#[cfg(test)]
mod tests;

#[cfg(test)]
use pacer::THROTTLED_STEP_BYTES;
pub(crate) use pacer::{GuestIoActivity, GuestIoGuard, JobPacer};
#[cfg(test)]
use stepper::{CheckpointAction, CheckpointCadence, drive_checkpointed_steps};
pub(super) use stepper::{
    CheckpointFlushResult, CheckpointedStepper, TargetResolution, reconcile_target_transitions,
    resolve_extra_replica, resolve_multi_target_terminal,
};
pub(crate) use stepper::{StepJobOutcome, drive_step_job};
#[cfg(any(test, feature = "test-utils"))]
pub use test_gate::TestRebuildGate;

/// Current wall-clock timestamp in Unix milliseconds.
pub(crate) fn now_unix_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as u64
}

/// Target disk metadata for a disk-scoped background job (`Rebuild`,
/// `SyncParity`, `Clear`). `guid` is `Some` for single-target jobs and `None`
/// for multi-target jobs so `JobStarted`/`JobPaused`/`JobResumed`/
/// `JobFinished` never leak one member's GUID onto a multi-disk event.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct JobTarget {
    pub(crate) disk: String,
    pub(crate) guid: Option<ferraid_core::meta::Guid>,
}

/// Bookkeeping for one class of background work: an at-most-one-running flag,
/// its current [`LiveJobSnapshot`], and cooperative `Cancel` / `Pause` /
/// `Resume` control cells.
///
/// Control flags are checked strictly between `*_step()` batches (never while
/// holding a stripe lock). Pausing parks the driver future on a single
/// `Cell<Option<Waker>>` until resumed, cancelled, or shut down.
pub(crate) struct BackgroundJob {
    boot_id: u64,
    job_id: Cell<u64>,
    running: Cell<bool>,
    default_cancellable: bool,
    cancellable: Cell<bool>,
    pauseable: bool,
    snapshot: RefCell<Option<LiveJobSnapshot>>,
    target_disk: RefCell<Option<JobTarget>>,
    cancelled: Cell<bool>,
    paused: Cell<bool>,
    preempted: Cell<bool>,
    waker: Cell<Option<Waker>>,
    idle_waiter: Cell<Option<Waker>>,
    started: Cell<Option<Instant>>,
    #[cfg(any(test, feature = "test-utils"))]
    test_step_gate: RefCell<Option<(TestRebuildGate, Arc<EventfdDoorbell>)>>,
}

impl BackgroundJob {
    fn new_with(
        boot_id: u64,
        job_id: u64,
        running: bool,
        snapshot: Option<LiveJobSnapshot>,
        started: Option<Instant>,
        cancellable: bool,
        pauseable: bool,
    ) -> Self {
        Self {
            boot_id,
            job_id: Cell::new(job_id),
            running: Cell::new(running),
            default_cancellable: cancellable,
            cancellable: Cell::new(cancellable),
            pauseable,
            snapshot: RefCell::new(snapshot),
            target_disk: RefCell::new(None),
            cancelled: Cell::new(false),
            paused: Cell::new(false),
            preempted: Cell::new(false),
            waker: Cell::new(None),
            idle_waiter: Cell::new(None),
            started: Cell::new(started),
            #[cfg(any(test, feature = "test-utils"))]
            test_step_gate: RefCell::new(None),
        }
    }

    pub(crate) fn new(boot_id: u64, cancellable: bool) -> Self {
        Self::new_with(boot_id, 0, false, None, None, cancellable, cancellable)
    }

    /// A pauseable/resumable job that is non-cancellable online (e.g. `Clear`, `SyncParity`).
    pub(crate) fn new_pause_only(boot_id: u64) -> Self {
        Self::new_with(boot_id, 0, false, None, None, false, true)
    }

    /// A job born already running (boot resync driver).
    pub(crate) fn new_running(
        boot_id: u64,
        job_id: u64,
        initial: LiveJobSnapshot,
        cancellable: bool,
    ) -> Self {
        Self::new_with(
            boot_id,
            job_id,
            true,
            Some(initial),
            Some(Instant::now()),
            cancellable,
            cancellable,
        )
    }

    /// Initial boot-time dirty-region resync job, born running before the first step.
    pub(crate) fn new_boot_recovery(boot_id: u64, job_id: u64) -> Self {
        Self::new_running(
            boot_id,
            job_id,
            LiveJobSnapshot::Resync(RecoveryReport {
                progress: Progress {
                    kind: OpKind::Resync,
                    unit: OpUnit::Regions,
                    cursor: 0,
                    total: 0,
                    done: false,
                },
                bytes_rewritten: 0,
                unrecoverable_bytes: 0,
                total_bytes: 0,
                was_clean: false,
            }),
            false,
        )
    }

    fn reset_tokens(&self) {
        self.cancellable.set(self.default_cancellable);
        self.cancelled.set(false);
        self.paused.set(false);
        self.preempted.set(false);
        let _ = self.waker.take();
        let _ = self.target_disk.take();
    }

    pub(crate) fn set_cancellable(&self, cancellable: bool) {
        self.cancellable.set(cancellable);
    }

    pub(crate) fn set_target_disk(&self, target: JobTarget) {
        *self.target_disk.borrow_mut() = Some(target);
    }

    pub(crate) fn target_disk(&self) -> Option<JobTarget> {
        self.target_disk.borrow().clone()
    }

    /// Claim the single running slot with monotonic `job_id` and reset control
    /// tokens.
    pub(crate) fn try_begin(&self, job_id: u64) -> bool {
        if self.running.get() {
            return false;
        }
        debug_assert!(job_id > 0, "job_id must be non-zero");
        self.job_id.set(job_id);
        self.running.set(true);
        self.reset_tokens();
        self.started.set(Some(Instant::now()));
        true
    }

    /// Active monotonic per-boot job identifier (`0` while idle).
    pub(crate) fn job_id(&self) -> u64 {
        self.job_id.get()
    }

    /// Construct the [`CompletedJob`] stamped with this job's `(boot_id, job_id)`
    /// and elapsed wall-clock duration.
    pub(crate) fn complete(&self, outcome: JobOutcome, terminal: JobTerminalState) -> CompletedJob {
        CompletedJob {
            boot_id: self.boot_id,
            job_id: self.job_id.get(),
            outcome,
            terminal,
            duration_ms: self.elapsed_ms(),
            finished_at_unix_ms: now_unix_ms(),
        }
    }

    /// Roll back a [`Self::try_begin`] rejected by a pre-flight check without
    /// disturbing recorded job history.
    pub(crate) fn abort(&self) {
        self.reset_tokens();
        self.running.set(false);
        self.job_id.set(0);
        if let Some(w) = self.idle_waiter.take() {
            w.wake();
        }
    }

    pub(crate) fn running(&self) -> bool {
        self.running.get()
    }

    pub(crate) fn is_cancelled(&self) -> bool {
        self.cancelled.get()
    }

    pub(crate) fn is_paused(&self) -> bool {
        self.paused.get()
    }

    pub(crate) fn is_preempted(&self) -> bool {
        self.preempted.get()
    }

    /// Preempt a running job (e.g. suspending `ClearJob` so an urgent online
    /// `ReplaceJob` can own `checkpoints.state` exclusively). Wakes any parked
    /// pause/throttle/test-gate waiter immediately.
    pub(crate) fn request_preempt(&self) -> bool {
        if !self.running.get() {
            return false;
        }
        self.preempted.set(true);
        self.paused.set(false);
        self.wake_for_shutdown();
        true
    }

    /// Park until this job's `running` flag clears (finished or aborted).
    pub(crate) async fn wait_idle(&self) {
        struct IdleWait<'a> {
            job: &'a BackgroundJob,
        }
        impl Future for IdleWait<'_> {
            type Output = ();

            fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<()> {
                if !self.job.running.get() {
                    return Poll::Ready(());
                }
                self.job.idle_waiter.set(Some(cx.waker().clone()));
                Poll::Pending
            }
        }
        IdleWait { job: self }.await;
    }

    pub(crate) fn request_cancel(&self) -> bool {
        if !self.running.get() || !self.cancellable.get() {
            return false;
        }
        self.cancelled.set(true);
        self.paused.set(false);
        self.wake_for_shutdown();
        true
    }

    /// Returns `true` if transitioned from running -> paused.
    pub(crate) fn request_pause(&self) -> bool {
        if !self.running.get()
            || !self.pauseable
            || self.paused.get()
            || self.cancelled.get()
            || self.preempted.get()
        {
            return false;
        }
        self.paused.set(true);
        self.wake_for_shutdown();
        true
    }

    /// Returns `true` if transitioned from paused -> running.
    pub(crate) fn request_resume(&self) -> bool {
        if !self.running.get() || !self.pauseable || !self.paused.get() {
            return false;
        }
        self.paused.set(false);
        self.wake_for_shutdown();
        true
    }

    /// Wake any parked paused task (e.g. on resume, cancel, or shutdown).
    pub(crate) fn wake_for_shutdown(&self) {
        if let Some(w) = self.waker.take() {
            w.wake();
        }
    }

    /// Park cleanly while paused until resumed, cancelled, or `shutdown` flips
    /// to `true`. Never holds a stripe lock.
    pub(crate) async fn wait_if_paused(&self, shutdown: &Cell<bool>) {
        struct PauseWait<'a> {
            job: &'a BackgroundJob,
            shutdown: &'a Cell<bool>,
        }
        impl Future for PauseWait<'_> {
            type Output = ();

            fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<()> {
                if !self.job.paused.get()
                    || self.job.cancelled.get()
                    || self.job.preempted.get()
                    || self.shutdown.get()
                {
                    return Poll::Ready(());
                }
                self.job.waker.set(Some(cx.waker().clone()));
                Poll::Pending
            }
        }
        PauseWait {
            job: self,
            shutdown,
        }
        .await;
    }

    /// Update the in-flight [`LiveJobSnapshot`].
    pub(crate) fn publish_snapshot(&self, snap: LiveJobSnapshot) {
        *self.snapshot.borrow_mut() = Some(snap);
    }

    /// Clear active snapshot, reset control tokens, and release the running slot.
    fn clear_active(&self) {
        *self.snapshot.borrow_mut() = None;
        self.reset_tokens();
        self.running.set(false);
        self.job_id.set(0);
        if let Some(w) = self.idle_waiter.take() {
            w.wake();
        }
    }

    /// Snapshot active [`OpProgress`] for [`super::peek::CoreSnapshot`], or
    /// `None` when idle.
    pub(crate) fn op_progress(&self, region_size: u64) -> Option<OpProgress> {
        let snapshot = self.snapshot.borrow().clone()?;
        let elapsed_ms = self.elapsed_ms();
        let paused = self.paused.get();
        let rate = if elapsed_ms > 0 && !paused {
            let (done_bytes, total_bytes) = snapshot.byte_progress(region_size);
            let remaining_bytes = total_bytes.saturating_sub(done_bytes);
            let bytes_per_sec = done_bytes.saturating_mul(1000) / elapsed_ms;
            let eta_ms = remaining_bytes
                .saturating_mul(1000)
                .checked_div(bytes_per_sec);
            WindowedRate {
                bytes_per_sec,
                eta_ms,
            }
        } else {
            WindowedRate::default()
        };
        Some(OpProgress {
            boot_id: self.boot_id,
            job_id: self.job_id.get(),
            snapshot,
            elapsed_ms,
            rate,
            paused,
            cancellable: self.cancellable.get(),
        })
    }

    pub(crate) fn elapsed_ms(&self) -> u64 {
        self.started
            .get()
            .map(|t| t.elapsed().as_millis() as u64)
            .unwrap_or(0)
    }
}

/// Centralized owner of all coordinator background job slots (`rebuild`,
/// `sync_parity`, `clear`, `scrub`, `verify`, `recovery`, plus
/// `idle_clear_running`), unified completed-job [`JobHistory`], shutdown
/// wakeup, active-progress collection, and cooperative job control dispatch.
pub(crate) struct JobRegistry {
    pub(crate) rebuild: BackgroundJob,
    pub(crate) sync_parity: BackgroundJob,
    pub(crate) clear: BackgroundJob,
    pub(crate) scrub: BackgroundJob,
    pub(crate) verify: BackgroundJob,
    pub(crate) recovery: BackgroundJob,
    guest_activity: Rc<GuestIoActivity>,
    boot_id: u64,
    region_size: u64,
    next_job_id: Cell<u64>,
    idle_clear_running: Cell<bool>,
    history: RefCell<JobHistory>,
}

impl JobRegistry {
    pub(crate) fn new(boot_id: u64, region_size: u64) -> Self {
        Self {
            rebuild: BackgroundJob::new(boot_id, true),
            sync_parity: BackgroundJob::new_pause_only(boot_id),
            clear: BackgroundJob::new_pause_only(boot_id),
            scrub: BackgroundJob::new(boot_id, true),
            verify: BackgroundJob::new(boot_id, true),
            recovery: BackgroundJob::new_boot_recovery(boot_id, 1),
            guest_activity: Rc::new(GuestIoActivity::new()),
            boot_id,
            region_size,
            next_job_id: Cell::new(2),
            idle_clear_running: Cell::new(false),
            history: RefCell::new(JobHistory::default()),
        }
    }

    /// Record an in-flight foreground guest I/O request via RAII guard.
    pub(crate) fn enter_guest_io(&self) -> GuestIoGuard {
        self.guest_activity.enter()
    }

    /// Construct a [`JobPacer`] tied to this registry's foreground guest I/O
    /// activity tracker and the coordinator's `io_uring` wakeup doorbell.
    pub(crate) fn pacer(&self, doorbell: Arc<EventfdDoorbell>) -> JobPacer {
        JobPacer::new(Rc::clone(&self.guest_activity), doorbell)
    }

    fn alloc_job_id(&self) -> u64 {
        let id = self.next_job_id.get();
        self.next_job_id
            .set(id.checked_add(1).expect("per-boot job_id overflow"));
        id
    }

    /// Claim `job` with a fresh monotonic per-boot `job_id`, returning `None`
    /// if it is already running.
    pub(crate) fn try_begin(&self, job: &BackgroundJob) -> Option<u64> {
        if job.running() {
            return None;
        }
        let id = self.alloc_job_id();
        let started = job.try_begin(id);
        debug_assert!(started);
        Some(id)
    }

    /// Claim the single background `IdleClear` pass slot if idle.
    ///
    /// Does not allocate a `job_id` up front so no-op 1 s housekeeping ticks
    /// that clear zero regions never burn IDs; a monotonic `job_id` is
    /// allocated centrally in [`Self::finish_idle_clear`] only when a real
    /// clear or error is recorded into `history`.
    pub(crate) fn try_begin_idle_clear(&self) -> bool {
        if self.idle_clear_running.get() {
            return false;
        }
        self.idle_clear_running.set(true);
        true
    }

    /// Release the background `IdleClear` pass slot without recording a no-op
    /// pass into `history` or advancing `next_job_id`.
    pub(crate) fn release_idle_clear(&self) {
        self.idle_clear_running.set(false);
    }

    /// Allocate a monotonic per-boot `job_id`, stamp and record the completed
    /// `IdleClear` pass into `history`, and release the slot.
    pub(crate) fn finish_idle_clear(
        &self,
        cleared_regions: u64,
        terminal: JobTerminalState,
        duration_ms: u64,
    ) -> CompletedJob {
        let completed = CompletedJob {
            boot_id: self.boot_id,
            job_id: self.alloc_job_id(),
            outcome: JobOutcome::IdleClear { cleared_regions },
            terminal,
            duration_ms,
            finished_at_unix_ms: now_unix_ms(),
        };
        self.history.borrow_mut().push(completed.clone());
        self.idle_clear_running.set(false);
        completed
    }

    /// Complete a run preserving "outcome visible BEFORE progress clears":
    /// record `completed` into `self.history` FIRST, then clear the active
    /// snapshot, reset control tokens, and clear the running flag.
    pub(crate) fn finish_job(&self, job: &BackgroundJob, completed: CompletedJob) {
        self.history.borrow_mut().push(completed);
        job.clear_active();
    }

    /// Clone the newest-first completed job history for snapshot publication.
    pub(crate) fn history_snapshot(&self) -> Vec<CompletedJob> {
        self.history.borrow().snapshot()
    }

    /// Wake any cooperatively paused background jobs so shutdown drains cleanly
    /// instead of wedging on `inflight > 0`.
    pub(crate) fn wake_all_for_shutdown(&self) {
        self.rebuild.wake_for_shutdown();
        self.sync_parity.wake_for_shutdown();
        self.clear.wake_for_shutdown();
        self.scrub.wake_for_shutdown();
        self.verify.wake_for_shutdown();
    }

    /// Collect active [`OpProgress`] snapshots for every currently running
    /// user-visible background job.
    pub(crate) fn collect_active_progress(&self) -> Vec<OpProgress> {
        let rs = self.region_size;
        [
            self.recovery.op_progress(rs),
            self.rebuild.op_progress(rs),
            self.sync_parity.op_progress(rs),
            self.clear.op_progress(rs),
            self.scrub.op_progress(rs),
            self.verify.op_progress(rs),
        ]
        .into_iter()
        .flatten()
        .collect()
    }

    /// Apply a cooperative `Pause` / `Resume` / `Cancel` control action to the
    /// named background job, emitting `JobPaused`/`JobResumed` transitions.
    pub(crate) fn apply_control(
        &self,
        op: OpKind,
        action: JobAction,
        peek: &PeekHandle,
    ) -> Result<(), CoordRpcError> {
        match op {
            OpKind::Resync | OpKind::IdleClear => Err(CoordRpcError::err(
                RpcErrorCode::InvalidRequest,
                format!("{} cannot be paused or cancelled", op.name()),
            )),
            OpKind::Scrub => apply_job_control_to(op, action, &self.scrub, peek),
            OpKind::Verify => apply_job_control_to(op, action, &self.verify, peek),
            OpKind::Rebuild => apply_job_control_to(op, action, &self.rebuild, peek),
            OpKind::SyncParity => apply_job_control_to(op, action, &self.sync_parity, peek),
            OpKind::Clear => apply_job_control_to(op, action, &self.clear, peek),
        }
    }
}

fn apply_job_control_to(
    op: OpKind,
    action: JobAction,
    job: &BackgroundJob,
    peek: &PeekHandle,
) -> Result<(), CoordRpcError> {
    if !job.running() {
        return Err(CoordRpcError::err(
            RpcErrorCode::NotFound,
            format!("no {} job is currently running", op.name()),
        ));
    }
    match action {
        JobAction::Pause => {
            if job.request_pause() {
                let (disk, guid) = match job.target_disk() {
                    Some(t) => (Some(t.disk), t.guid),
                    None => (None, None),
                };
                peek.emit_event(Severity::Info, EventKind::JobPaused { op, disk, guid });
                Ok(())
            } else {
                Err(CoordRpcError::err(
                    RpcErrorCode::InvalidState,
                    format!("{} job is already paused or cancelling", op.name()),
                ))
            }
        }
        JobAction::Resume => {
            if job.request_resume() {
                let (disk, guid) = match job.target_disk() {
                    Some(t) => (Some(t.disk), t.guid),
                    None => (None, None),
                };
                peek.emit_event(Severity::Info, EventKind::JobResumed { op, disk, guid });
                Ok(())
            } else {
                Err(CoordRpcError::err(
                    RpcErrorCode::InvalidState,
                    format!("{} job is not paused", op.name()),
                ))
            }
        }
        JobAction::Cancel => {
            if job.request_cancel() {
                Ok(())
            } else {
                let msg = if op == OpKind::SyncParity {
                    "sync job for newly added parity is not cancellable online \
                     (stop the pool and run `ferraid disk remove` to drop it)"
                        .to_string()
                } else {
                    format!("{} job is not cancellable", op.name())
                };
                Err(CoordRpcError::err(RpcErrorCode::InvalidRequest, msg))
            }
        }
    }
}

/// Drive one dwell-based lazy intent-clear pass (`core.clear_idle`) strictly
/// after proving all runtime-failed data members are persisted in
/// `ConfigMirror`, returning `(cleared_regions, terminal, duration_ms)`.
pub(super) async fn run_idle_clear(
    core: &Core,
    _proof: FailedDataPersistedProof,
    now_ms: u64,
    dwell_ms: u64,
) -> (u64, JobTerminalState, u64) {
    let started = Instant::now();
    let (cleared_regions, terminal) = match core.clear_idle(now_ms, dwell_ms).await {
        Ok(0) => (0, JobTerminalState::Succeeded),
        Ok(n) => {
            log::debug!("cleared {n} idle intent region(s)");
            (n, JobTerminalState::Succeeded)
        }
        Err(e) => {
            log::warn!("clear_idle failed: {e}");
            (
                0,
                JobTerminalState::Failed {
                    message: e.to_string(),
                },
            )
        }
    };
    (
        cleared_regions,
        terminal,
        started.elapsed().as_millis() as u64,
    )
}

impl CoordState {
    /// Advance the boot background job chain:
    /// `resume_rebuild` -> `ClearJob` (all `Clearing` data disks in parallel) ->
    /// `SyncParityJob` (all `Syncing` parity disks in parallel).
    pub(super) fn maybe_start_next_pending_boot_job(self: &Rc<Self>) {
        if self.boot.read_only || self.shutdown_flag.get() {
            return;
        }
        if self.jobs.rebuild.running()
            || self.jobs.sync_parity.running()
            || self.jobs.clear.running()
        {
            return;
        }
        if self.maybe_start_pending_clear_data() {
            return;
        }
        self.maybe_start_pending_sync_parity();
    }

    /// Publish the start of a background job symmetrically to [`Self::finish_job`]:
    /// record optional target metadata, install the initial live snapshot, sync
    /// array state, publish a fresh [`super::peek::CoreSnapshot`], and emit
    /// `EventKind::JobStarted`.
    pub(super) fn publish_job_started(
        &self,
        job: &BackgroundJob,
        target: Option<JobTarget>,
        initial: LiveJobSnapshot,
    ) {
        let op = initial.kind();
        let (disk, guid) = match &target {
            Some(t) => (Some(t.disk.clone()), t.guid),
            None => (None, None),
        };
        if let Some(target) = target {
            job.set_target_disk(target);
        }
        job.publish_snapshot(initial);
        self.sync_array_state();
        self.publish_snapshot();
        self.peek
            .emit_event(Severity::Info, EventKind::JobStarted { op, disk, guid });
    }

    /// Complete a background job with the load-bearing publication ordering:
    /// record `completed` into `self.jobs.history` BEFORE clearing active
    /// progress, sync array state, publish a fresh [`super::peek::CoreSnapshot`],
    /// and emit `EventKind::JobFinished`.
    pub(super) fn finish_job(&self, job: &BackgroundJob, completed: CompletedJob) {
        let op = completed.kind();
        let aborted = completed.is_aborted();
        let event_err = completed.error_message().map(str::to_string);
        let (disk, guid) = match &completed.outcome {
            // Preserve `ReplaceJob`'s `new_part_guid` override on `Succeeded`
            // (both data rebuild and parity replacement).
            JobOutcome::Rebuild { disk, guid, .. } => (Some(disk.clone()), *guid),
            JobOutcome::SyncParity {
                disks,
                guid: Some(g),
                ..
            } => (Some(disks.clone()), Some(*g)),
            _ => match job.target_disk() {
                Some(t) => (Some(t.disk), t.guid),
                None => (None, None),
            },
        };
        self.jobs.finish_job(job, completed);
        self.sync_array_state();
        self.publish_snapshot();
        self.peek.emit_event(
            if event_err.is_some() {
                Severity::Error
            } else if aborted {
                Severity::Warn
            } else {
                Severity::Info
            },
            EventKind::JobFinished {
                op,
                disk,
                guid,
                error: event_err,
                aborted,
            },
        );
    }
}
