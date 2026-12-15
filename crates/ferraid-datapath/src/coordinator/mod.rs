//! The array coordinator (`ferraid-coord`): one thread owning the `ArrayCore`
//! and all stateful storage mechanics — member-disk io_uring IO wrapped in
//! [`MeteredUringDev`], per-parity write-intent logs, mirrored config commits
//! (offloaded via `smol::unblock`), stripe locks, stateless `PreviewPlan ->
//! Execute` mutations, and cooperative background storage jobs.
//!
//! Read-only observability (`Status`, `Events`) never travels through this
//! thread's mailbox — `ferraid-ipc` reads [`PeekHandle`] directly.

use std::cell::{Cell, RefCell};
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::rc::Rc;
use std::sync::{Arc, mpsc};
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use ferraid_core::array::ArrayCore;
use ferraid_core::dev_adapters::WindowedDev;
use ferraid_core::disk_ref::DiskRef;
use ferraid_core::meta::{Guid, MemberRole};
use ferraid_proto::status::{ArrayState, EventKind, JobOutcome, Severity};

use crate::io::metered_dev::{AtomicDiskTelemetry, MeteredUringDev};
use crate::io::uring_dev::UringReactor;
use crate::offload::OffloadError;

mod admin_ops;
mod boot;
mod config;
mod guest_io;
mod jobs;
mod mailbox;
pub mod peek;
mod replace;
#[cfg(test)]
mod tests;

pub(crate) use boot::drive_to_completion;
use boot::{AssembledInfo, assemble_core};
pub use boot::{BootWaiter, CoordinatorBoot, RecoveryOutcome, StartOptions, VdevSpec};
use config::ConfigManager;
use jobs::{JobRegistry, run_idle_clear};
pub use mailbox::{
    AttachedVdevBinding, CoordHandle, CoordMsg, CoordRpcError, ExecuteOutcome, IoReply,
    QueueBridge, VdevOp,
};
use mailbox::{DoorbellChannel, EventfdDoorbell, wake_doorbell};
use peek::TransitionTracker;
pub use peek::{CoreSnapshot, PeekHandle};

type Dev = WindowedDev<MeteredUringDev>;
type Core = ArrayCore<Dev>;

/// Dwell before an idle dirty region is durably cleared.
const DWELL_MS: u64 = 10_000;
/// Fixed storage-only housekeeping cadence (failure reconciliation, idle intent
/// clearing, and [`CoreSnapshot`] refresh).
const HOUSEKEEPING_INTERVAL: Duration = Duration::from_secs(1);

// ---- Public Spawn API ------------------------------------------------------

/// Spawn the coordinator with default options (`allow_degraded` only).
pub fn spawn(devices: Vec<PathBuf>, allow_degraded: bool) -> Result<CoordinatorBoot> {
    spawn_with_options(
        devices,
        StartOptions {
            allow_degraded,
            ..Default::default()
        },
    )
}

/// Spawn the coordinator with full [`StartOptions`].
pub fn spawn_with_options(devices: Vec<PathBuf>, opts: StartOptions) -> Result<CoordinatorBoot> {
    let channel = Arc::new(DoorbellChannel::<CoordMsg>::new()?);
    let thread_channel = Arc::clone(&channel);

    let (assembled_tx, assembled_rx) =
        mpsc::channel::<Result<(AssembledInfo, PeekHandle), String>>();
    let (ready_tx, ready_rx) = mpsc::channel::<Result<RecoveryOutcome, String>>();

    let join = std::thread::Builder::new()
        .name("ferraid-coord".into())
        .spawn(move || {
            let res = run(
                devices,
                opts,
                thread_channel,
                assembled_tx.clone(),
                ready_tx.clone(),
            );
            if let Err(e) = &res {
                let msg = format!("{e:#}");
                let _ = assembled_tx.send(Err(msg.clone()));
                let _ = ready_tx.send(Err(msg));
            }
            res
        })
        .context("spawn coordinator thread")?;

    match assembled_rx.recv() {
        Ok(Ok((info, peek))) => {
            let handle = CoordHandle::from_parts(channel, peek.clone());
            Ok(CoordinatorBoot {
                handle,
                peek,
                join,
                vdevs: info.vdevs,
                boot_id: info.boot_id,
                meta: info.meta,
                seqno: info.seqno,
                read_only: info.read_only,
                waiter: BootWaiter { rx: ready_rx },
            })
        }
        Ok(Err(e)) => Err(anyhow::anyhow!("coordinator failed to start: {e}")),
        Err(_) => Err(anyhow::anyhow!("coordinator died before ready")),
    }
}

// ---- Coordinator State -----------------------------------------------------

/// Immutable boot-time parameters established once during `assemble_core`.
pub(crate) struct BootContext {
    pub(crate) array_guid: Guid,
    pub(crate) boot_id: u64,
    pub(crate) started_at: Instant,
    pub(crate) vdevs: Vec<VdevSpec>,
    pub(crate) iparams: ferraid_core::intent::IntentParams,
    pub(crate) parity_cover: u64,
    pub(crate) scrub_total_granules: u64,
    pub(crate) read_only: bool,
    pub(crate) intent_log_dir: Option<PathBuf>,
    pub(crate) rebuild_checkpoint_bytes: u64,
    pub(crate) rebuild_checkpoint_interval: Duration,
}

pub(crate) struct CoordState {
    pub(crate) core: Rc<Core>,
    exe: Rc<smol::LocalExecutor<'static>>,
    pub(crate) reactor: UringReactor,
    doorbell: Arc<EventfdDoorbell>,
    inflight: Rc<Cell<usize>>,
    pub(crate) config: Rc<ConfigManager>,
    pub(crate) jobs: JobRegistry,
    pub(crate) transitions: TransitionTracker,
    pub(crate) boot: BootContext,
    pub(crate) peek: PeekHandle,
    pub(crate) dev_telemetry: Rc<RefCell<BTreeMap<DiskRef, Arc<AtomicDiskTelemetry>>>>,
    pub(crate) shutdown_flag: Rc<Cell<bool>>,
    pub(crate) attached_vdevs: RefCell<Vec<AttachedVdevBinding>>,
    pub(crate) user_recovery_unavailable: Cell<bool>,
}

impl CoordState {
    pub(super) fn spawn(&self, fut: impl std::future::Future<Output = ()> + 'static) {
        self.inflight.set(self.inflight.get() + 1);
        let inflight = self.inflight.clone();
        self.exe
            .spawn(async move {
                fut.await;
                inflight.set(inflight.get() - 1);
            })
            .detach();
    }

    /// Run a blocking closure via `smol::unblock` with panic containment while
    /// automatically waking the coordinator's `io_uring` doorbell upon
    /// completion.
    pub(super) async fn run_offload<F, R>(&self, f: F) -> Result<R, OffloadError>
    where
        F: FnOnce() -> R + Send + 'static,
        R: Send + 'static,
    {
        wake_doorbell(
            Arc::clone(&self.doorbell),
            smol::unblock(|| {
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(f))
                    .map_err(|_| OffloadError::Panicked)
            }),
        )
        .await
    }

    fn handle(self: &Rc<Self>, msg: CoordMsg, shutting_down: &mut bool) {
        match msg {
            CoordMsg::Io {
                vdev,
                tag,
                op,
                reply,
            } => self.on_io(vdev, tag, op, reply),
            CoordMsg::Heartbeat { done } => {
                let _ = done.send(());
            }
            CoordMsg::Settle { done } => self.on_settle(done),
            CoordMsg::SetVdevs {
                vdevs,
                user_recovery_unavailable,
                reattached_count,
            } => self.on_set_vdevs(vdevs, user_recovery_unavailable, reattached_count),
            CoordMsg::Fail { disk, done } => {
                self.on_disk_fail(disk, move |res| {
                    let _ = done.send(res);
                });
            }
            CoordMsg::Replace { disk, path, done } => {
                self.on_replace(disk, path, move |res| {
                    let _ = done.send(res);
                });
            }
            CoordMsg::Reattach { disk, done } => {
                self.on_disk_reattach(disk, move |res| {
                    let _ = done.send(res);
                });
            }
            CoordMsg::Scrub { verify_only, done } => self.on_scrub(verify_only, done),
            CoordMsg::JobControl { op, action, done } => self.on_job_control(op, action, done),
            CoordMsg::Execute {
                action,
                expected_fingerprint,
                expected_seqno,
                confirm,
                done,
            } => self.on_execute(action, expected_fingerprint, expected_seqno, confirm, done),
            CoordMsg::Shutdown => {
                if !*shutting_down {
                    *shutting_down = true;
                    self.shutdown_flag.set(true);
                    self.jobs.wake_all_for_shutdown();
                }
            }
        }
    }

    fn on_set_vdevs(
        &self,
        vdevs: Vec<AttachedVdevBinding>,
        user_recovery_unavailable: bool,
        reattached_count: usize,
    ) {
        *self.attached_vdevs.borrow_mut() = vdevs;
        self.user_recovery_unavailable
            .set(user_recovery_unavailable);
        self.publish_snapshot();
        if reattached_count > 0 {
            self.peek.emit_event(
                Severity::Info,
                EventKind::WorkerRecovered {
                    reattached_vdevs: reattached_count,
                },
            );
        }
    }

    /// Storage-only 1 s housekeeping pass: failure reconciliation, dwell-based
    /// idle intent clearing, and atomic [`CoreSnapshot`] publication.
    fn on_housekeeping_tick(self: &Rc<Self>, now_ms: u64) {
        self.sync_array_state();
        self.sync_intent_degraded();
        self.sync_mirror_degraded();

        if !self.boot.read_only {
            self.reconcile_failed_members();

            if !self.jobs.recovery.running() && self.jobs.try_begin_idle_clear() {
                let state = Rc::clone(self);
                self.spawn(async move {
                    let completed = run_idle_clear(&state.core, now_ms, DWELL_MS).await;
                    let cleared = match completed.outcome {
                        JobOutcome::IdleClear { cleared_regions } => cleared_regions,
                        _ => 0,
                    };
                    let error = completed.error.clone();
                    state.jobs.finish_idle_clear(completed);
                    if let Some(msg) = error {
                        state
                            .peek
                            .emit_event(Severity::Warn, EventKind::IdleClearFailed { error: msg });
                    }
                    if cleared > 0 {
                        state.publish_snapshot();
                    }
                });
            }
        }

        self.publish_snapshot();
    }
}

// ---- Coordinator Main Loop -------------------------------------------------

fn run(
    devices: Vec<PathBuf>,
    opts: StartOptions,
    channel: Arc<DoorbellChannel<CoordMsg>>,
    assembled_tx: mpsc::Sender<Result<(AssembledInfo, PeekHandle), String>>,
    ready_tx: mpsc::Sender<Result<RecoveryOutcome, String>>,
) -> Result<()> {
    // Declare `doorbell_buf` before `reactor` so `reactor` drops first on early
    // error teardown, keeping the armed eventfd read buffer valid until the ring
    // closes.
    let mut doorbell_buf = Box::new(0u64);
    let reactor = UringReactor::new(256)?;
    let exe = Rc::new(smol::LocalExecutor::new());

    let boot = assemble_core(&devices, &opts, &reactor, &exe, &channel, &mut doorbell_buf)?;
    let n_parity = boot.info.meta.members_of(MemberRole::Parity).count();
    let granule_size = boot.core.layout().granule_size();
    let region_size = boot.core.layout().region_size();
    let read_only = boot.boot_ctx.read_only;
    let read_only_was_clean = boot.read_only_was_clean;
    let resume_rebuild = boot.resume_rebuild;
    let started_at = boot.boot_ctx.started_at;

    let peek = PeekHandle::new(CoreSnapshot::placeholder(
        boot.boot_ctx.boot_id,
        started_at,
        &boot.info.meta,
        boot.info.seqno,
        boot.core.stats(),
        granule_size,
        region_size,
        boot.boot_ctx.parity_cover,
        boot.config.metadata_status(),
        read_only,
    ));

    let transitions = TransitionTracker::new(
        ArrayState::Recovering,
        boot.core.failed_disk_count(),
        n_parity,
        boot.core.intent_degraded_count(),
    );

    let state = Rc::new(CoordState {
        core: boot.core,
        exe: Rc::clone(&exe),
        reactor: reactor.clone(),
        doorbell: channel.doorbell(),
        inflight: Rc::new(Cell::new(0usize)),
        config: boot.config,
        jobs: JobRegistry::new(granule_size, region_size),
        transitions,
        boot: boot.boot_ctx,
        peek: peek.clone(),
        dev_telemetry: boot.dev_telemetry,
        shutdown_flag: Rc::new(Cell::new(false)),
        attached_vdevs: RefCell::new(Vec::new()),
        user_recovery_unavailable: Cell::new(false),
    });
    state.publish_snapshot();

    let _ = assembled_tx.send(Ok((boot.info, peek.clone())));

    let mut shutting_down = false;
    state.start_boot_recovery(read_only, read_only_was_clean, resume_rebuild, ready_tx);

    let mut hk_task = Some(exe.spawn({
        let state = Rc::clone(&state);
        let doorbell = channel.doorbell();
        async move {
            loop {
                wake_doorbell(
                    Arc::clone(&doorbell),
                    smol::Timer::after(HOUSEKEEPING_INTERVAL),
                )
                .await;
                if state.shutdown_flag.get() {
                    break;
                }
                let now_ms = started_at.elapsed().as_millis() as u64;
                state.on_housekeeping_tick(now_ms);
            }
        }
    }));

    let loop_res = loop {
        for msg in channel.drain() {
            state.handle(msg, &mut shutting_down);
        }
        if shutting_down {
            hk_task.take();
        }

        while exe.try_tick() {}

        if shutting_down && state.inflight.get() == 0 && !reactor.has_inflight() {
            log::info!("coordinator shutting down");
            break Ok(());
        }

        match reactor.submit_and_drain() {
            Ok(true) => {
                if let Err(e) = reactor.arm_doorbell(
                    channel.eventfd_raw(),
                    &mut *doorbell_buf as *mut u64 as *mut u8,
                ) {
                    break Err(e);
                }
            }
            Ok(false) => {}
            Err(e) => break Err(e),
        }
    };

    drop(hk_task);
    peek.mark_stopped();
    loop_res
}
