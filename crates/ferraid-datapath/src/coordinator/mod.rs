//! The array coordinator (`ferraid-coord`): one thread owning the `ArrayCore`
//! and all stateful storage mechanics — member-disk io_uring IO wrapped in
//! [`MeteredUringDev`], per-parity write-intent logs, mirrored config commits
//! (offloaded via `smol::unblock`), stripe locks, stateless `PreviewPlan ->
//! Execute` mutations, and cooperative background storage jobs.
//!
//! Read-only observability (`Status`, `Events`) never travels through this
//! thread's mailbox — `ferraid-ipc` reads [`PeekHandle`] directly.

use std::cell::{Cell, RefCell};
use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;
use std::rc::Rc;
use std::sync::{Arc, mpsc};
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use ferraid_core::array::{ArrayCore, DiskHealth};
use ferraid_core::disk_ref::DiskRef;
use ferraid_core::meta::{ArrayMeta, Guid, MemberRole, MemberState};
use ferraid_proto::status::{
    ArrayState, EventKind, FailureReason, LastSweepSummary, MetadataStatus, Severity,
};
use ferraid_proto::telemetry::{
    DevIoClassHist, IoClass, LatencyHist, ObserveOutcome, TelemetrySampler,
};

use crate::io::metered_dev::{AtomicDiskTelemetry, MeteredUringDev};
use crate::io::uring_dev::{UringDev, UringReactor};

mod admin_ops;
mod boot;
mod clear;
mod config;
mod faults;
#[cfg(test)]
mod fuzz_tests;
mod guest_io;
mod jobs;
mod mailbox;
pub mod peek;
mod recovery;
mod replace;
mod sweep;
mod sync_parity;
#[cfg(test)]
mod tests;

#[cfg(test)]
pub(crate) use boot::drive_to_completion;
use boot::{AssembledInfo, BootReadySender, assemble_core, boot_ready_channel};
pub use boot::{
    BootError, BootPhase, BootWaitEvent, BootWaiter, CoordinatorBoot, RecoveryOutcome,
    StartOptions, VdevSpec,
};
#[cfg(any(test, feature = "test-utils"))]
pub use boot::{TestBootReadySender, test_boot_waiter_pair};
use config::ConfigManager;
#[cfg(any(test, feature = "test-utils"))]
pub use jobs::TestRebuildGate;
use jobs::{JobRegistry, run_idle_clear};
pub use mailbox::{
    AttachedVdevBinding, CoordHandle, CoordMsg, CoordRpcError, ExecuteOutcome, IoReply,
    LateAttachReceiver, LateAttachRequest, QueueBridge, VdevOp,
};
use mailbox::{CloseOnDrop, DoorbellChannel, EventfdDoorbell, wake_doorbell};
use peek::TransitionTracker;
pub use peek::{CoreSnapshot, PeekHandle, TELEMETRY_RING_CAP};

type Dev = MeteredUringDev;
type Core = ArrayCore<Dev>;

/// Dwell before an idle dirty region is durably cleared.
const DWELL_MS: u64 = 10_000;
/// Cadence for trimming unused low-watermark buffers in `ArrayCore::scratch`.
const SCRATCH_TRIM_INTERVAL_MS: u64 = 10_000;
/// Fixed storage-only housekeeping cadence (failure reconciliation, idle intent
/// clearing, and [`CoreSnapshot`] refresh).
const HOUSEKEEPING_INTERVAL: Duration = Duration::from_secs(1);
/// Fixed coordinator `io_uring` SQ depth.
const COORDINATOR_RING_SQ_DEPTH: u32 = 1024;
/// Fixed coordinator `io_uring` CQ depth (sized to absorb high-QD multi-disk
/// RMW and degraded bursts without spilling into kernel CQ overflow).
const COORDINATOR_RING_CQ_DEPTH: u32 = 8192;

// ---- Public Spawn API ------------------------------------------------------

/// Spawn the coordinator with full [`StartOptions`].
pub fn spawn_with_options(opts: StartOptions) -> Result<CoordinatorBoot> {
    let channel = Arc::new(DoorbellChannel::<CoordMsg>::new()?);
    let thread_channel = Arc::clone(&channel);
    let late_attach_ch = Arc::new(DoorbellChannel::<LateAttachRequest>::new_nonblock()?);
    let thread_late_attach = Arc::clone(&late_attach_ch);

    let (assembled_tx, assembled_rx) =
        mpsc::channel::<Result<(AssembledInfo, PeekHandle), BootError>>();
    let (ready_tx, waiter) = boot_ready_channel()?;

    let join = std::thread::Builder::new()
        .name("ferraid-coord".into())
        .spawn(move || {
            let _close_guard = CloseOnDrop::new(Arc::clone(&thread_channel));
            let _late_attach_close = CloseOnDrop::new(Arc::clone(&thread_late_attach));
            let res = run(
                opts,
                thread_channel,
                thread_late_attach,
                assembled_tx.clone(),
                ready_tx.clone(),
            );
            match res {
                Ok(()) => Ok(()),
                Err(e) => {
                    let shared = Arc::new(e);
                    let _ = assembled_tx.send(Err(BootError::from_arc(
                        BootPhase::Assemble,
                        Arc::clone(&shared),
                    )));
                    ready_tx.send(Err(BootError::from_arc(
                        BootPhase::Runtime,
                        Arc::clone(&shared),
                    )));
                    Err(BootError::from_arc(BootPhase::Runtime, shared).into())
                }
            }
        })
        .context("spawn coordinator thread")?;

    match assembled_rx.recv() {
        Ok(Ok((info, peek))) => {
            let handle = CoordHandle::from_parts(channel, peek.clone());
            let late_attach_rx = LateAttachReceiver::from_channel(late_attach_ch);
            Ok(CoordinatorBoot {
                handle,
                peek,
                join,
                vdevs: info.vdevs,
                boot_id: info.boot_id,
                meta: info.meta,
                seqno: info.seqno,
                read_only: info.read_only,
                waiter,
                late_attach_rx,
            })
        }
        Ok(Err(e)) => Err(e.into()),
        Err(_) => Err(BootError::new(
            BootPhase::Assemble,
            anyhow::anyhow!("coordinator died before ready"),
        )
        .into()),
    }
}

// ---- Coordinator State -----------------------------------------------------

/// Immutable boot-time parameters established once during `assemble_core`.
pub(crate) struct BootContext {
    pub(crate) array_guid: Guid,
    pub(crate) boot_id: u64,
    pub(crate) started_at: Instant,
    pub(crate) vdevs: Vec<VdevSpec>,
    pub(crate) region_size: u64,
    pub(crate) parity_cover: u64,
    pub(crate) read_only: bool,
    pub(crate) read_only_was_clean: bool,
    pub(crate) intent_log_dir: PathBuf,
    pub(crate) rebuild_checkpoint_bytes: u64,
    pub(crate) rebuild_checkpoint_interval: Duration,
    #[cfg(any(test, feature = "test-utils"))]
    pub(crate) test_rebuild_gate: Option<TestRebuildGate>,
}

/// Error returned by [`CoordState::run_offload`] when the offloaded blocking
/// closure panics on the `smol::unblock` worker thread.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct OffloadPanicked;

impl std::fmt::Display for OffloadPanicked {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("offloaded blocking task panicked")
    }
}

/// Resolve a member selector (`data-0` / `parity-0`, 8..=32-hex GUID prefix
/// with optional hyphens, or exact recorded device path) against a slice of
/// member records.
pub(super) fn resolve_member_by_spec<'a, T>(
    items: &'a [T],
    spec: &str,
    label: impl Fn(&T) -> String,
    guid: impl Fn(&T) -> Guid,
    dev_path: impl Fn(&T) -> &str,
) -> Result<&'a T, String> {
    if let Some(m) = items.iter().find(|m| label(m) == spec) {
        return Ok(m);
    }
    let hex_err = if spec.is_ascii() {
        let hex: String = spec
            .bytes()
            .filter(|&b| b != b'-')
            .map(|b| b.to_ascii_lowercase() as char)
            .collect();
        if hex.len() >= 8 && hex.len() <= 32 && hex.bytes().all(|b| b.is_ascii_hexdigit()) {
            let hits: Vec<&T> = items
                .iter()
                .filter(|m| guid(m).to_hex().starts_with(&hex))
                .collect();
            match hits.len() {
                1 => return Ok(hits[0]),
                0 => Some(format!("no member with label or part_uuid prefix '{spec}'")),
                n => {
                    return Err(format!(
                        "part_uuid prefix '{spec}' is ambiguous ({n} members match); give more characters"
                    ));
                }
            }
        } else {
            None
        }
    } else {
        None
    };
    if !spec.is_empty() {
        let path_hits: Vec<&T> = items
            .iter()
            .filter(|m| {
                let p = dev_path(m);
                !p.is_empty() && p == spec
            })
            .collect();
        match path_hits.len() {
            1 => return Ok(path_hits[0]),
            n if n > 1 => {
                return Err(format!(
                    "device path '{spec}' matches {n} members; address by name or GUID"
                ));
            }
            _ => {}
        }
    }
    Err(hex_err.unwrap_or_else(|| {
        format!(
            "no member labelled '{spec}' (to address by PARTUUID, give at least 8 hex \
             characters of its prefix)"
        )
    }))
}

/// One config member as the committed document records it (identity + layout +
/// runtime dev path / failure reason — live health and per-disk metrics are
/// joined in by [`CoordState::build_snapshot`]).
pub(super) struct ConfigMember {
    pub(super) guid: Guid,
    pub(super) role: MemberRole,
    pub(super) state: MemberState,
    pub(super) dref: DiskRef,
    pub(super) dev_path: String,
    pub(super) slot: u8,
    pub(super) failure_reason: Option<FailureReason>,
}

impl ConfigMember {
    pub(super) fn label(&self) -> String {
        match self.role {
            MemberRole::Data => format!("data-{}", self.slot),
            MemberRole::Parity => format!("parity-{}", self.slot),
        }
    }
}

/// Per-member runtime tracking owned by [`CoordState`].
#[derive(Clone, Default)]
pub(super) struct MemberRuntime {
    pub(super) dev_path: String,
    pub(super) dev_inode: Option<(u64, u64)>,
    pub(super) failure_reason: Option<FailureReason>,
}

pub(crate) struct CoordState {
    pub(crate) core: Rc<Core>,
    exe: Rc<smol::LocalExecutor<'static>>,
    pub(crate) reactor: UringReactor,
    doorbell: Arc<EventfdDoorbell>,
    inflight: Rc<Cell<usize>>,
    pub(crate) config: Rc<ConfigManager>,
    pub(super) members: RefCell<BTreeMap<Guid, MemberRuntime>>,
    pub(crate) jobs: JobRegistry,
    pub(crate) transitions: TransitionTracker,
    pub(crate) boot: BootContext,
    pub(crate) peek: PeekHandle,
    pub(crate) dev_telemetry: Rc<RefCell<BTreeMap<DiskRef, Arc<AtomicDiskTelemetry>>>>,
    pub(crate) shutdown_flag: Rc<Cell<bool>>,
    pub(crate) attached_vdevs: RefCell<Vec<AttachedVdevBinding>>,
    pub(crate) user_recovery_unavailable: Cell<bool>,
    pub(crate) ublk_json_path: RefCell<Option<PathBuf>>,
    pub(super) late_attach_tx: Arc<DoorbellChannel<LateAttachRequest>>,
    pub(super) telemetry_sampler: RefCell<TelemetrySampler>,
    pub(super) rebuild_target: RefCell<Option<(DiskRef, String)>>,
    pending_clear_data: RefCell<Vec<boot::ClearTargetPlan>>,
    pending_sync_parity: RefCell<Vec<boot::SyncParityTargetPlan>>,
    pub(super) last_sweep: RefCell<Option<LastSweepSummary>>,
    last_scratch_trim_ms: Cell<u64>,
}

struct CoordCommitHooks<'a>(&'a CoordState);

impl config::CommitHooks for CoordCommitHooks<'_> {
    fn doorbell(&self) -> Option<&Arc<EventfdDoorbell>> {
        Some(&self.0.doorbell)
    }

    fn unhealthy_disk_guids(
        &mut self,
        doc: &ArrayMeta,
    ) -> BTreeSet<ferraid_core::meta::PayloadPartUuid> {
        doc.members_with_refs()
            .filter(|(_, dref)| {
                self.0
                    .core
                    .disk_health(*dref)
                    .is_none_or(|h| h != DiskHealth::Healthy)
            })
            .map(|(m, _)| m.part_uuid)
            .collect()
    }

    fn on_timing(
        &mut self,
        doc: &ArrayMeta,
        active_guids: &[Guid],
        elapsed_us: u64,
        failed_guid: Option<Guid>,
    ) {
        self.0
            .record_config_io_timing(doc, active_guids, elapsed_us, failed_guid);
    }

    fn on_disk_fatal(&mut self, doc: &ArrayMeta, dead_guid: ferraid_core::meta::PayloadPartUuid) {
        if let Some((_, dref)) = doc
            .members_with_refs()
            .find(|(m, _)| m.part_uuid == dead_guid)
        {
            self.0.core.fail_disk(dref);
        }
    }

    fn on_host_degraded(&mut self, _path: &std::path::Path, _detail: &str) {
        self.0.sync_mirror_degraded();
    }

    fn on_committed(&mut self, doc: &ArrayMeta, _seqno: u64) {
        self.0.prune_members(doc);
    }
}

/// Deferred boot plans returned alongside [`CoordState`] by
/// [`CoordState::from_boot_assembly`] so production `run()` hands them to
/// `start_boot_recovery` while in-process tests can inspect or queue them
/// directly.
struct BootStartupPlans {
    info: AssembledInfo,
    resume_rebuild: Option<replace::ReplaceParams>,
    clear_data_plans: Vec<boot::ClearTargetPlan>,
    sync_parity_plans: Vec<boot::SyncParityTargetPlan>,
}

impl CoordState {
    /// Construct a [`CoordState`] from an assembled [`boot::BootAssembly`],
    /// shared by production `run()` and in-process coordinator tests.
    fn from_boot_assembly(
        boot: boot::BootAssembly,
        exe: Rc<smol::LocalExecutor<'static>>,
        reactor: UringReactor,
        doorbell: Arc<EventfdDoorbell>,
        late_attach_tx: Arc<DoorbellChannel<LateAttachRequest>>,
        initial_state: ArrayState,
    ) -> (Rc<Self>, BootStartupPlans) {
        let n_parity = boot.info.meta.members_of(MemberRole::Parity).count();
        let region_size = boot.core.layout().region_size();
        let boot_host_path = boot.config.host_path();
        let placeholder_metadata = config::compute_metadata_status(
            boot.info.meta.config_placement,
            boot.config.disk_replica_count(),
            boot_host_path.as_deref(),
            &boot.boot_ctx.intent_log_dir,
        );
        let peek = PeekHandle::new(CoreSnapshot::placeholder(
            boot.boot_ctx.boot_id,
            boot.boot_ctx.started_at,
            &boot.info.meta,
            boot.info.seqno,
            boot.core.stats(),
            region_size,
            boot.boot_ctx.parity_cover,
            placeholder_metadata,
            boot.boot_ctx.read_only,
        ));
        let transitions =
            TransitionTracker::new(initial_state, boot.core.failed_disk_count(), n_parity);
        let jobs = JobRegistry::new(boot.boot_ctx.boot_id, region_size);
        #[cfg(any(test, feature = "test-utils"))]
        if let Some(gate) = boot.boot_ctx.test_rebuild_gate.clone() {
            jobs.rebuild
                .set_test_step_gate(Some((gate.clone(), Arc::clone(&doorbell))));
            jobs.sync_parity
                .set_test_step_gate(Some((gate.clone(), Arc::clone(&doorbell))));
            jobs.clear
                .set_test_step_gate(Some((gate, Arc::clone(&doorbell))));
        }

        let state = Rc::new(Self {
            core: boot.core,
            exe,
            reactor,
            doorbell,
            inflight: Rc::new(Cell::new(0usize)),
            config: boot.config,
            members: RefCell::new(boot.members),
            jobs,
            transitions,
            boot: boot.boot_ctx,
            peek,
            dev_telemetry: boot.dev_telemetry,
            shutdown_flag: Rc::new(Cell::new(false)),
            attached_vdevs: RefCell::new(Vec::new()),
            user_recovery_unavailable: Cell::new(false),
            ublk_json_path: RefCell::new(None),
            late_attach_tx,
            telemetry_sampler: RefCell::new(TelemetrySampler::new()),
            rebuild_target: RefCell::new(None),
            pending_clear_data: RefCell::new(Vec::new()),
            pending_sync_parity: RefCell::new(Vec::new()),
            last_sweep: RefCell::new(boot.last_sweep),
            last_scratch_trim_ms: Cell::new(0),
        });
        let plans = BootStartupPlans {
            info: boot.info,
            resume_rebuild: boot.resume_rebuild,
            clear_data_plans: boot.clear_data_plans,
            sync_parity_plans: boot.sync_parity_plans,
        };
        (state, plans)
    }

    #[cfg(test)]
    fn from_boot_assembly_for_test(
        boot: boot::BootAssembly,
        exe: Rc<smol::LocalExecutor<'static>>,
        reactor: UringReactor,
        doorbell: Arc<EventfdDoorbell>,
        initial_state: ArrayState,
    ) -> (Rc<Self>, BootStartupPlans) {
        let late_attach_tx = Arc::new(DoorbellChannel::new_nonblock().unwrap());
        Self::from_boot_assembly(boot, exe, reactor, doorbell, late_attach_tx, initial_state)
    }

    /// Update `ublk.json`'s canonical `ArrayMeta` `config_hash` centrally under
    /// `RUNTIME_FILES_LOCK` (no-op if `ublk_json_path` is unset or unchanged).
    /// Errors warn and emit `ConfigMirrorDegraded` without failing an
    /// already-committed config update.
    ///
    /// Taking `_guard` enforces at compile time that callers hold the
    /// coordinator's config-commit lock while computing and persisting the hash.
    async fn sync_ublk_config_hash(&self, _guard: &config::ConfigCommitGuard<'_, UringDev>) {
        let Some(path) = self.ublk_json_path.borrow().clone() else {
            return;
        };
        let pool_guid_hex = self.boot.array_guid.to_hex();
        let outcome: Result<bool, String> = match self.config.current().0.config_hash_hex() {
            Ok(config_hash) => match self
                .run_offload(move || {
                    crate::disk::pool_lock::update_ublk_table_config_hash(
                        &path,
                        &pool_guid_hex,
                        &config_hash,
                    )
                })
                .await
            {
                Ok(Ok(updated)) => Ok(updated),
                Ok(Err(e)) => Err(format!("{e:#}")),
                Err(e) => Err(e.to_string()),
            },
            Err(e) => Err(e.to_string()),
        };
        match outcome {
            Ok(true) => {
                log::debug!(
                    "updated ublk.json config_hash for pool {}",
                    self.boot.array_guid.short_hex()
                );
            }
            Ok(false) => {}
            Err(err) => {
                let detail = format!("failed to update ublk.json config_hash: {err}");
                log::warn!("{detail}");
                self.peek
                    .emit_event(Severity::Warn, EventKind::ConfigMirrorDegraded { detail });
            }
        }
    }

    pub(super) async fn commit_config_locked(
        &self,
        guard: &mut config::ConfigCommitGuard<'_, UringDev>,
        edit: impl FnMut(&mut ArrayMeta),
    ) -> Result<u64, String> {
        let mut hooks = CoordCommitHooks(self);
        let res = guard.commit(&mut hooks, edit).await;
        // Keep `config_hash` update ordered under the config lock (including
        // after partial-commit errors where `config.current()` may have moved).
        self.sync_ublk_config_hash(guard).await;
        res
    }

    #[cfg(test)]
    pub(super) async fn commit_config(
        &self,
        edit: impl FnMut(&mut ArrayMeta),
    ) -> Result<u64, String> {
        let mut guard = self.config.lock().await;
        self.commit_config_locked(&mut guard, edit).await
    }

    pub(super) async fn commit_config_adding_replica(
        &self,
        extra: Option<(
            ferraid_core::meta::PayloadPartUuid,
            ferraid_core::meta::MetaPartUuid,
            UringDev,
        )>,
        edit: impl FnMut(&mut ArrayMeta),
    ) -> Result<u64, String> {
        let mut guard = self.config.lock().await;
        let mut hooks = CoordCommitHooks(self);
        let res = guard.commit_adding_replica(extra, &mut hooks, edit).await;
        self.sync_ublk_config_hash(&guard).await;
        res
    }

    fn record_config_io_timing(
        &self,
        doc: &ArrayMeta,
        guids: &[Guid],
        us: u64,
        failed_guid: Option<Guid>,
    ) {
        let telem_map = self.dev_telemetry.borrow();
        let now = Instant::now();
        for (m, dref) in doc.members_with_refs() {
            if guids.contains(&m.part_uuid.as_guid())
                && let Some(telem) = telem_map.get(&dref)
            {
                telem.record_write_us(IoClass::Config, us);
                if failed_guid == Some(m.part_uuid.as_guid()) {
                    telem.record_error(now);
                }
            }
        }
    }

    fn prune_members(&self, doc: &ArrayMeta) {
        self.members
            .borrow_mut()
            .retain(|g, _| doc.members.iter().any(|m| m.part_uuid.as_guid() == *g));
    }

    pub(super) fn metadata_status(&self) -> MetadataStatus {
        let doc = self.config.current().0;
        let host_path = self.config.host_path();
        config::compute_metadata_status(
            doc.config_placement,
            self.config.disk_replica_count(),
            host_path.as_deref(),
            &self.boot.intent_log_dir,
        )
    }

    pub(super) fn dev_path(&self, guid: Guid) -> Option<String> {
        self.members
            .borrow()
            .get(&guid)
            .map(|m| &m.dev_path)
            .filter(|p| !p.is_empty())
            .cloned()
    }

    pub(super) fn dev_inode(&self, guid: Guid) -> Option<(u64, u64)> {
        self.members.borrow().get(&guid).and_then(|m| m.dev_inode)
    }

    pub(super) fn failure_reason(&self, guid: Guid) -> Option<FailureReason> {
        self.members
            .borrow()
            .get(&guid)
            .and_then(|m| m.failure_reason)
    }

    pub(super) fn set_failure_reason(&self, guid: Guid, reason: FailureReason) {
        self.members
            .borrow_mut()
            .entry(guid)
            .or_default()
            .failure_reason = Some(reason);
    }

    pub(super) fn replace_member_runtime(
        &self,
        old: Guid,
        new: Guid,
        dev_path: String,
        dev_inode: Option<(u64, u64)>,
    ) {
        let mut members = self.members.borrow_mut();
        members.remove(&old);
        let entry = members.entry(new).or_default();
        entry.dev_path = dev_path;
        entry.dev_inode = dev_inode;
        entry.failure_reason = None;
    }

    pub(super) fn resolve(&self, spec: &str) -> Result<(DiskRef, Guid, MemberRole), String> {
        let statuses = self.member_statuses();
        let m = resolve_member_by_spec(
            &statuses,
            spec,
            ConfigMember::label,
            |m| m.guid,
            |m| m.dev_path.as_str(),
        )?;
        Ok((m.dref, m.guid, m.role))
    }

    pub(super) fn member_statuses(&self) -> Vec<ConfigMember> {
        let (doc, _) = self.config.current();
        let members = self.members.borrow();
        doc.members_with_refs()
            .map(|(m, dref)| {
                let rt = members.get(&m.part_uuid.as_guid());
                ConfigMember {
                    guid: m.part_uuid.as_guid(),
                    role: m.role(),
                    state: m.state,
                    dref,
                    dev_path: rt.map(|r| r.dev_path.clone()).unwrap_or_default(),
                    slot: m.slot(),
                    failure_reason: rt.and_then(|r| r.failure_reason),
                }
            })
            .collect()
    }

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

    /// Construct a guest-activity-aware pacer for cooperative background sweeps
    /// (`rebuild`, `scrub`, `verify`) wired to this coordinator's doorbell.
    pub(super) fn job_pacer(&self) -> jobs::JobPacer {
        self.jobs.pacer(Arc::clone(&self.doorbell))
    }

    /// Run a blocking closure via `smol::unblock` with panic containment while
    /// automatically waking the coordinator's `io_uring` doorbell upon
    /// completion.
    pub(super) async fn run_offload<F, R>(&self, f: F) -> Result<R, OffloadPanicked>
    where
        F: FnOnce() -> R + Send + 'static,
        R: Send + 'static,
    {
        wake_doorbell(
            Arc::clone(&self.doorbell),
            smol::unblock(|| {
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(f))
                    .map_err(|_| OffloadPanicked)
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
                ublk_json_path,
            } => self.on_set_vdevs(
                vdevs,
                user_recovery_unavailable,
                reattached_count,
                ublk_json_path,
            ),
            CoordMsg::AddVdev(vdev) => self.on_add_vdev(vdev),
            CoordMsg::Action {
                action,
                force,
                done,
            } => self.dispatch_action(action, force, done),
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
        self: &Rc<Self>,
        vdevs: Vec<AttachedVdevBinding>,
        user_recovery_unavailable: bool,
        reattached_count: usize,
        ublk_json_path: Option<PathBuf>,
    ) {
        *self.attached_vdevs.borrow_mut() = vdevs;
        self.user_recovery_unavailable
            .set(user_recovery_unavailable);
        let has_ublk_path = ublk_json_path.is_some();
        *self.ublk_json_path.borrow_mut() = ublk_json_path;
        self.publish_snapshot();
        if has_ublk_path {
            let state = Rc::clone(self);
            self.spawn(async move {
                let guard = state.config.lock().await;
                state.sync_ublk_config_hash(&guard).await;
            });
        }
        if reattached_count > 0 {
            self.peek.emit_event(
                Severity::Info,
                EventKind::WorkerRecovered {
                    reattached_vdevs: reattached_count,
                },
            );
        }
    }

    fn on_add_vdev(self: &Rc<Self>, vdev: AttachedVdevBinding) {
        {
            let mut attached = self.attached_vdevs.borrow_mut();
            if let Some(existing) = attached.iter_mut().find(|v| v.dref == vdev.dref) {
                *existing = vdev;
            } else {
                attached.push(vdev);
                attached.sort_by_key(|v| match v.dref {
                    DiskRef::Data(i) => i,
                    DiskRef::Parity(j) => j,
                });
            }
        }
        self.publish_snapshot();
        if self.ublk_json_path.borrow().is_some() {
            let state = Rc::clone(self);
            self.spawn(async move {
                let guard = state.config.lock().await;
                state.sync_ublk_config_hash(&guard).await;
            });
        }
    }

    pub(super) fn now_ticks_ms(&self) -> u64 {
        u64::try_from(self.boot.started_at.elapsed().as_millis()).unwrap_or(u64::MAX)
    }

    /// Storage-only 1 s housekeeping pass: logical clock refresh, failure
    /// reconciliation, dwell-based idle intent clearing, and atomic
    /// [`CoreSnapshot`] publication.
    fn on_housekeeping_tick(self: &Rc<Self>, now_ms: u64) {
        self.core.set_now_ticks(now_ms);
        self.sync_array_state();
        self.sync_intent_degraded();
        self.sync_mirror_degraded();

        if !self.boot.read_only {
            self.reconcile_failed_members();

            // Hold off lazy intent-log clearing while any runtime-failed data
            // member has not yet been durably persisted to `ConfigMirror`:
            // degraded writes update parity without touching the failed disk,
            // so clearing dirty bits before `MemberState::Failed` is durable
            // could leave parity ahead of a stale returning disk on power cut.
            if !self.jobs.recovery.running()
                && self.unpersisted_failed_data_guids().is_empty()
                && self.jobs.try_begin_idle_clear()
            {
                let state = Rc::clone(self);
                self.spawn(async move {
                    // Re-verify immediately before running `clear_idle` so no
                    // runtime failure appearing between spawn and first poll
                    // slips past the failed-data persistence barrier.
                    let Some(proof) = state.try_prove_failed_data_persisted() else {
                        state.jobs.release_idle_clear();
                        return;
                    };
                    let (cleared, terminal, duration_ms) =
                        run_idle_clear(&state.core, proof, now_ms, DWELL_MS).await;
                    let error = terminal.error_message().map(str::to_string);
                    let has_error = error.is_some();
                    if cleared > 0 || has_error {
                        state.jobs.finish_idle_clear(cleared, terminal, duration_ms);
                    } else {
                        state.jobs.release_idle_clear();
                    }
                    if let Some(msg) = error {
                        state
                            .peek
                            .emit_event(Severity::Warn, EventKind::IdleClearFailed { error: msg });
                    }
                    if cleared > 0 {
                        state.sync_mirror_degraded();
                    }
                    if cleared > 0 || has_error {
                        state.publish_snapshot();
                    }
                });
            }
        }

        if now_ms.saturating_sub(self.last_scratch_trim_ms.get()) >= SCRATCH_TRIM_INTERVAL_MS {
            self.last_scratch_trim_ms.set(now_ms);
            let freed = self.core.trim_scratch();
            if freed > 0 {
                log::trace!(
                    "coordinator ScratchPool trimmed {} KiB (retained {} KiB)",
                    freed / 1024,
                    self.core.scratch_retained_bytes() / 1024
                );
            }
        }

        self.publish_snapshot();
        self.sample_telemetry_tick(now_ms);
    }

    /// Sample one 1 s delta telemetry tick from the latest published snapshot
    /// and push genuine positive-dt samples into [`PeekHandle`]'s bounded ring.
    pub(super) fn sample_telemetry_tick(&self, now_ms: u64) {
        let snap = self.peek.snapshot();
        let disk_hists: Vec<DevIoClassHist> = snap
            .disk_telemetry
            .iter()
            .map(|t| t.hists_snapshot())
            .collect();
        let vdevs: Vec<(DiskRef, LatencyHist, LatencyHist, LatencyHist)> = snap
            .vdevs
            .iter()
            .map(|v| {
                let h = v.guest_telemetry.snapshot();
                (v.dref, h.combined(), h.read, h.write)
            })
            .collect();
        let outcome = self.telemetry_sampler.borrow_mut().observe_raw(
            snap.boot_id,
            now_ms,
            snap.status.stats,
            snap.status.dirty_regions,
            &snap.status.members,
            &disk_hists,
            &vdevs,
            false,
        );
        if let ObserveOutcome::Sampled(sample) = outcome {
            self.peek.push_telemetry_sample(sample);
        }
    }
}

// ---- Coordinator Main Loop -------------------------------------------------

fn run(
    opts: StartOptions,
    channel: Arc<DoorbellChannel<CoordMsg>>,
    late_attach_tx: Arc<DoorbellChannel<LateAttachRequest>>,
    assembled_tx: mpsc::Sender<Result<(AssembledInfo, PeekHandle), BootError>>,
    ready_tx: BootReadySender,
) -> Result<()> {
    // Declare `doorbell_buf` before `reactor` so `reactor` drops first on early
    // error teardown, keeping the armed eventfd read buffer valid until the ring
    // closes.
    let mut doorbell_buf = Box::new(0u64);
    let reactor = UringReactor::with_depths(COORDINATOR_RING_SQ_DEPTH, COORDINATOR_RING_CQ_DEPTH)?;
    let exe = Rc::new(smol::LocalExecutor::new());

    let boot = assemble_core(&opts, &reactor, &exe, &channel, &mut doorbell_buf)?;
    let read_only = boot.boot_ctx.read_only;
    let read_only_was_clean = boot.boot_ctx.read_only_was_clean;
    let (state, plans) = CoordState::from_boot_assembly(
        boot,
        Rc::clone(&exe),
        reactor.clone(),
        channel.doorbell(),
        late_attach_tx,
        ArrayState::Resyncing,
    );
    let peek = state.peek.clone();
    state.sync_mirror_degraded();
    state.publish_snapshot();
    state.sample_telemetry_tick(0);

    let _ = assembled_tx.send(Ok((plans.info, peek.clone())));

    let mut shutting_down = false;
    state.start_boot_recovery(
        read_only,
        read_only_was_clean,
        plans.resume_rebuild,
        plans.clear_data_plans,
        plans.sync_parity_plans,
        ready_tx,
    );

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
                let now_ms = state.now_ticks_ms();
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
                    reactor.cancel_and_drain();
                    break Err(e);
                }
            }
            Ok(false) => {}
            Err(e) => {
                reactor.cancel_and_drain();
                break Err(e);
            }
        }
    };

    drop(hk_task);
    peek.mark_stopped();
    channel.close();
    loop_res
}
