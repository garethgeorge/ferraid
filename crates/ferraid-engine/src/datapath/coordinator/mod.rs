//! The array coordinator (`ferraid-coord`): one thread owning the `ArrayCore`
//! and all stateful storage mechanics — member-disk io_uring IO wrapped in
//! [`MeteredUringDev`], per-parity write-intent logs, mirrored config commits
//! (offloaded onto [`OffloadPool`]), stripe locks, stateless `PreviewPlan ->
//! Execute` mutations, and cooperative background storage jobs.
//!
//! All QoL observability (`EventBus`, `SubscriberQueue`, `RateWindow`, rolling
//! delta calculations, `/proc/self/mountinfo` polling, and `StatusInfo` /
//! `MetricsTick` assembly) lives off this thread in
//! [`crate::control::observer`], communicating strictly through [`PeekHandle`].

use std::cell::{Cell, RefCell};
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::rc::Rc;
use std::sync::{Arc, mpsc};
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use ferraid_core::array::{ArrayCore, ExternalIntentErrorPolicy};
use ferraid_core::dev_adapters::WindowedDev;
use ferraid_core::disk_ref::DiskRef;
use ferraid_core::meta::{Guid, MemberRole};
use ferraid_proto::status::{
    ArrayState, EventKind, FailureReason, IdleClearSummary, RebuildSummary, RecoverySummary,
    ScrubSummary, Severity, VerifySummary,
};

use crate::datapath::io::metered_dev::{AtomicDiskTelemetry, MeteredUringDev};
use crate::datapath::io::uring_dev::UringReactor;
use crate::offload::{OffloadError, OffloadPool};
use crate::storage::host_config::DEFAULT_MIRROR_DRAIN_TIMEOUT;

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
use boot::{
    AssembledInfo, DEFAULT_REBUILD_CHECKPOINT_BYTES, DEFAULT_REBUILD_CHECKPOINT_INTERVAL_SECS,
    assemble_core,
};
pub use boot::{BootWaiter, CoordinatorBoot, RecoveryOutcome, StartOptions};
use config::ConfigManager;
use jobs::{BackgroundJob, HousekeepingTimer, run_idle_clear};
pub use mailbox::{
    AttachedVdevBinding, CoordHandle, CoordMsg, CoordRpcError, ExecuteOutcome, IoReply,
    QueueBridge, VdevOp,
};
use mailbox::{DoorbellChannel, EventfdDoorbell, wake_doorbell};
pub use peek::{CoreStateSnapshot, PeekHandle, RawJobProgress, TransitionEvent};

type Dev = WindowedDev<MeteredUringDev>;
type Core = ArrayCore<Dev>;

/// Dwell before an idle dirty region is durably cleared.
const DWELL_MS: u64 = 10_000;
/// Fixed storage-only housekeeping cadence (failure reconciliation, idle intent
/// clearing, and `CoreStateSnapshot` refresh for `ferraid-obs`).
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
                vdev_sizes: info.vdev_sizes,
                vdev_io_aligns: info.vdev_io_aligns,
                vdev_names: info.vdev_names,
                vdev_guids: info.vdev_guids,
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

pub(crate) struct CoordState {
    pub(crate) core: Rc<Core>,
    exe: Rc<smol::LocalExecutor<'static>>,
    pub(crate) reactor: UringReactor,
    doorbell: Arc<EventfdDoorbell>,
    pub(crate) offload: OffloadPool,
    inflight: Rc<Cell<usize>>,
    pub(crate) config: Rc<ConfigManager>,
    pub(crate) rebuild: Rc<BackgroundJob<RebuildSummary>>,
    pub(crate) scrub: Rc<BackgroundJob<ScrubSummary>>,
    pub(crate) verify: Rc<BackgroundJob<VerifySummary>>,
    pub(crate) recovery: Rc<BackgroundJob<RecoverySummary>>,
    pub(crate) idle_clear: Rc<BackgroundJob<IdleClearSummary>>,
    pub(crate) peek: PeekHandle,
    pub(crate) dev_telemetry: Rc<RefCell<BTreeMap<DiskRef, Arc<AtomicDiskTelemetry>>>>,
    pub(crate) failure_reasons: Rc<RefCell<BTreeMap<Guid, FailureReason>>>,
    pub(crate) shutdown_flag: Rc<Cell<bool>>,
    pub(crate) attached_vdevs: RefCell<Vec<AttachedVdevBinding>>,
    pub(crate) user_recovery_unavailable: Cell<bool>,
    pub(crate) last_array_state: Cell<ArrayState>,
    pub(crate) last_failed_count: Cell<usize>,
    pub(crate) last_intent_degraded: RefCell<Vec<bool>>,
    pub(crate) last_intent_degraded_count: Cell<usize>,
    pub(crate) last_mirror_failures: RefCell<Vec<(PathBuf, String)>>,
    pub(crate) snapshot_version: Cell<u64>,
    pub(crate) vdev_sizes: Vec<u64>,
    pub(crate) iparams: ferraid_core::intent::IntentParams,
    pub(crate) array_guid: Guid,
    pub(crate) boot_id: u64,
    pub(crate) started_at: Instant,
    pub(crate) parity_cover: u64,
    pub(crate) scrub_total_granules: u64,
    pub(crate) read_only: bool,
    pub(crate) intent_log_dir: Option<PathBuf>,
    pub(crate) clean_flag_only: bool,
    #[allow(dead_code)]
    external_intent_policy: ExternalIntentErrorPolicy,
    pub(crate) symlink_base_dir: Option<PathBuf>,
    pub(crate) rebuild_checkpoint_bytes: u64,
    pub(crate) rebuild_checkpoint_interval: Duration,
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

    /// Run a blocking closure on `OffloadPool` while automatically waking the
    /// coordinator's `io_uring` doorbell upon completion.
    pub(super) async fn run_offload<F, R>(&self, f: F) -> Result<R, OffloadError>
    where
        F: FnOnce() -> R + Send + 'static,
        R: Send + 'static,
    {
        wake_doorbell(Arc::clone(&self.doorbell), self.offload.run(f)).await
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
            CoordMsg::DiskRename {
                disk,
                new_name,
                done,
            } => {
                self.on_disk_rename(disk, new_name, move |res| {
                    let _ = done.send(res);
                });
            }
            CoordMsg::PreviewPlan { action, done } => self.on_preview_plan(action, done),
            CoordMsg::Execute {
                action,
                expected_fingerprint,
                expected_seqno,
                confirm,
                done,
            } => self.on_execute(action, expected_fingerprint, expected_seqno, confirm, done),
            CoordMsg::HousekeepingTick { now_ms } => self.on_housekeeping_tick(now_ms),
            CoordMsg::Shutdown => {
                if !*shutting_down {
                    *shutting_down = true;
                    self.shutdown_flag.set(true);
                    // Wake any cooperatively paused background jobs so shutdown
                    // drains cleanly instead of wedging on `inflight > 0`.
                    self.scrub.wake_for_shutdown();
                    self.verify.wake_for_shutdown();
                    self.rebuild.wake_for_shutdown();
                    // Flush any queued coalesced secondary config mirrors before exit.
                    let config = Rc::clone(&self.config);
                    self.spawn(async move {
                        let _ = config
                            .drain_mirrors_async(DEFAULT_MIRROR_DRAIN_TIMEOUT)
                            .await;
                    });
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
        self.publish_core_snapshot();
        if reattached_count > 0 {
            self.peek.record_transition(
                Severity::Info,
                EventKind::WorkerRecovered {
                    reattached_vdevs: reattached_count,
                },
                true,
            );
        } else {
            self.peek.notify_snapshot_changed();
        }
    }

    /// Storage-only 1 s housekeeping pass: failure reconciliation, dwell-based
    /// idle intent clearing, and atomic [`CoreStateSnapshot`] publication.
    fn on_housekeeping_tick(self: &Rc<Self>, now_ms: u64) {
        self.check_state_transition();
        self.check_intent_degraded_transitions();
        self.check_mirror_degraded();

        if !self.read_only {
            self.reconcile_failed_members();

            if !self.recovery.running() && !self.clean_flag_only && self.idle_clear.try_begin() {
                let state = Rc::clone(self);
                self.spawn(async move {
                    let (summary, error) =
                        run_idle_clear(&state.core, &state.idle_clear, now_ms, DWELL_MS).await;
                    let cleared = summary.cleared_regions;
                    state.idle_clear.finish(Some(summary));
                    if let Some(msg) = error {
                        state.peek.record_transition(
                            Severity::Warn,
                            EventKind::IdleClearFailed { error: msg },
                            false,
                        );
                    }
                    if cleared > 0 {
                        state.publish_core_snapshot();
                    }
                });
            }
        }

        self.publish_core_snapshot();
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
    let meta = boot.info.meta.clone();
    let seqno = boot.info.seqno;
    let boot_id = boot.info.boot_id;
    let started_at = boot.started_at;
    let array_guid = meta.array_guid;
    let vdev_sizes = boot.info.vdev_sizes.clone();
    let read_only = boot.read_only;
    let read_only_was_clean = boot.read_only_was_clean;
    let n_parity = meta.members_of(MemberRole::Parity).count();
    let granule_size = boot.core.layout().granule_size();
    let region_size = boot.core.layout().region_size();
    let resume_rebuild = boot.resume_rebuild;

    let dev_telemetry = Rc::new(RefCell::new(boot.dev_telemetry));
    let doorbell = channel.doorbell();
    let config = Rc::new(ConfigManager::new(
        boot.mirror,
        meta,
        seqno,
        boot.fanout,
        boot.dev_paths,
        boot.meta_paths,
        boot.dev_inodes,
        boot.config_redundancy_warning,
        boot.intent_log_dir.clone(),
        Some(Arc::clone(&doorbell)),
    ));
    config.set_external_intent_inodes(boot.external_intent_inodes);
    config.attach_telemetry(Rc::clone(&dev_telemetry));

    let checkpoint_bytes = opts
        .rebuild_checkpoint_bytes
        .unwrap_or(DEFAULT_REBUILD_CHECKPOINT_BYTES)
        .max(granule_size);
    let checkpoint_interval = Duration::from_secs(
        opts.rebuild_checkpoint_interval_secs
            .unwrap_or(DEFAULT_REBUILD_CHECKPOINT_INTERVAL_SECS)
            .max(1),
    );

    let initial_recovery = BackgroundJob::new_boot_recovery(region_size);

    let peek = PeekHandle::new(CoreStateSnapshot::placeholder(
        boot_id,
        started_at,
        &boot.info.meta,
        seqno,
        boot.core.stats(),
        granule_size,
        region_size,
        boot.parity_cover,
        config.metadata_status(),
        read_only,
    ));

    let state = Rc::new(CoordState {
        core: boot.core.clone(),
        exe: Rc::clone(&exe),
        reactor: reactor.clone(),
        doorbell,
        offload: boot.offload,
        inflight: Rc::new(Cell::new(0usize)),
        config,
        rebuild: Rc::new(BackgroundJob::new(granule_size, true)),
        scrub: Rc::new(BackgroundJob::new(granule_size, true)),
        verify: Rc::new(BackgroundJob::new(granule_size, true)),
        recovery: Rc::new(initial_recovery),
        idle_clear: Rc::new(BackgroundJob::new(region_size, false)),
        peek: peek.clone(),
        dev_telemetry,
        failure_reasons: Rc::new(RefCell::new(boot.failure_reasons)),
        shutdown_flag: Rc::new(Cell::new(false)),
        attached_vdevs: RefCell::new(Vec::new()),
        user_recovery_unavailable: Cell::new(false),
        last_array_state: Cell::new(ArrayState::Recovering),
        last_failed_count: Cell::new(boot.core.failed_disk_count()),
        last_intent_degraded: RefCell::new(vec![false; n_parity]),
        last_intent_degraded_count: Cell::new(boot.core.intent_degraded_count()),
        last_mirror_failures: RefCell::new(Vec::new()),
        snapshot_version: Cell::new(0),
        vdev_sizes,
        iparams: boot.iparams,
        array_guid,
        boot_id,
        started_at,
        parity_cover: boot.parity_cover,
        scrub_total_granules: boot.scrub_total_granules,
        read_only,
        intent_log_dir: boot.intent_log_dir,
        clean_flag_only: boot.clean_flag_only,
        external_intent_policy: boot.external_intent_policy,
        symlink_base_dir: opts.symlink_base_dir,
        rebuild_checkpoint_bytes: checkpoint_bytes,
        rebuild_checkpoint_interval: checkpoint_interval,
    });
    state.publish_core_snapshot();

    let _ = assembled_tx.send(Ok((boot.info, peek.clone())));

    let mut shutting_down = false;
    state.start_boot_recovery(read_only, read_only_was_clean, resume_rebuild, ready_tx);

    let _hk_timer =
        HousekeepingTimer::spawn(Arc::clone(&channel), started_at, HOUSEKEEPING_INTERVAL)?;

    let loop_res = loop {
        for msg in channel.drain() {
            state.handle(msg, &mut shutting_down);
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

    drop(_hk_timer);
    peek.mark_stopped();
    loop_res
}
