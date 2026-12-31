//! One-shot boot/assembly: turns member device paths into a live [`ArrayCore`]
//! wrapped in [`MeteredUringDev`]s plus coordinator-owned config, intent, and
//! lock-free atomic telemetry state, run once on the coordinator thread before
//! the service loop starts.

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::rc::Rc;
use std::sync::{Arc, mpsc};
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use ferraid_core::array::{
    ArrayCore, ClearPhase, DataMemberInit, DiskHealth, ExternalIntentErrorPolicy, IntentLocation,
    ParityMemberInit,
};
use ferraid_core::checkpoints::{
    ResumeDecision, TaskCheckpoint, TaskCheckpoints, TaskKind, compute_resume_plan,
};
use ferraid_core::config_store::{
    ConfigMirror, ConfigStoreError, ConfigUpdateOutcome, FailedReplica, ReplicaId,
};
use ferraid_core::disk_ref::DiskRef;
use ferraid_core::intent::{IntentLog, IntentParams};
use ferraid_core::layout::align_down;
use ferraid_core::meta::{
    ArrayMeta, Guid, IntentPartUuid, MemberRole, MemberState, MetaPartUuid, PayloadPartUuid,
};
use ferraid_core::parity::{DataSlot, ParityKind};
use ferraid_proto::status::{FailureReason, LastSweepSummary};
use ferraid_proto::telemetry::IoClass;

use super::BootContext;
use super::MemberRuntime;
use super::config::{
    ConfigManager, EjectedReplica, MirrorOutcomeAction, host_path_or_unknown,
    resolve_config_update_outcome,
};
use super::mailbox::{
    CoordHandle, CoordMsg, DoorbellChannel, EventfdDoorbell, LateAttachReceiver, wake_doorbell,
};
use super::peek::PeekHandle;
use super::{Core, Dev};
use crate::disk::assemble::{
    MemberDisk, MirrorReplicaTag, OpenPoolOptions, ResumeCandidate, assemble_for_daemon,
};
use crate::disk::checkpoints::{
    checkpoints_path, read_checkpoints, remove_checkpoints, write_checkpoints,
};
use crate::disk::device::AccessMode;
use crate::disk::host_config::pool_intent_path;
use crate::disk::member_format::{
    ensure_external_intent_file, format_parity_intent, intent_params_with_epoch, open_parity_intent,
};
use crate::disk::probe::ScanConfig;
use crate::io::metered_dev::{AtomicDiskTelemetry, MeteredUringDev};
use crate::io::uring_dev::{UringDev, UringReactor};

/// Default bytes written between durable rebuild `cursor_bytes` checkpoints (1 GiB).
pub(crate) const DEFAULT_REBUILD_CHECKPOINT_BYTES: u64 = 1 << 30;
/// Default wall-clock seconds between durable rebuild `cursor_bytes` checkpoints (60 s).
pub(crate) const DEFAULT_REBUILD_CHECKPOINT_INTERVAL_SECS: u64 = 60;
const FERRAID_REBUILD_CHECKPOINT_BYTES_ENV: &str = "FERRAID_REBUILD_CHECKPOINT_BYTES";
const FERRAID_REBUILD_CHECKPOINT_INTERVAL_SECS_ENV: &str =
    "FERRAID_REBUILD_CHECKPOINT_INTERVAL_SECS";

fn resolve_u64_opt_with_env(
    explicit: Option<u64>,
    env_name: &str,
    env_val: Option<std::ffi::OsString>,
    default: u64,
    min: u64,
) -> u64 {
    let raw = match explicit {
        Some(v) => v,
        None => match env_val {
            Some(s) => match s.to_str().and_then(|t| t.trim().parse::<u64>().ok()) {
                Some(v) => v,
                None => {
                    log::warn!(
                        "ignoring invalid {env_name}={s:?}; falling back to default {default}"
                    );
                    default
                }
            },
            None => default,
        },
    };
    raw.max(min)
}

/// Options controlling pool assembly, degraded parity fencing, `--read-only`
/// enforcement, external intent runtime behavior, and rebuild checkpointing in
/// [`super::spawn_with_options`].
#[derive(Debug, Clone)]
pub struct StartOptions {
    /// Required non-empty pool name, full GUID, or unique `>= 4`-char hex prefix.
    pub pool: String,
    /// Allow degraded assembly when expected `MemberState::Ok` data or parity
    /// members are missing.
    pub allow_missing_disks: bool,
    /// Mount/serve the array strictly read-only (zero disk writes, zero
    /// degraded parity fencing, zero recovery resync).
    pub read_only: bool,
    /// Permit starting a `PoolLocality::Foreign` pool without prior import.
    pub allow_foreign: bool,
    /// Optional host config directory holding `<dir>/<pool_guid>/config.img`
    /// (defaults to `default_host_pools_dir()` when `None`).
    pub host_config_dir: Option<PathBuf>,
    /// Override directory for external intent logs (`intent_*.img`).
    pub intent_log_dir: Option<PathBuf>,
    /// Unified disk discovery configuration (`/sys/block` UNION `extra_dirs`).
    pub scan: ScanConfig,
    /// External intent-log IO error policy (`DegradeIntent` default, or `FailClosed`).
    pub external_intent_policy: ExternalIntentErrorPolicy,
    /// Override bytes threshold between persisted rebuild checkpoints (defaults
    /// to `DEFAULT_REBUILD_CHECKPOINT_BYTES`, 1 GiB).
    pub rebuild_checkpoint_bytes: Option<u64>,
    /// Override wall-clock seconds between persisted rebuild checkpoints
    /// (defaults to `DEFAULT_REBUILD_CHECKPOINT_INTERVAL_SECS`, 60 s).
    pub rebuild_checkpoint_interval_secs: Option<u64>,
    /// Test-only deterministic step gate for background rebuilds.
    #[cfg(any(test, feature = "test-utils"))]
    pub test_rebuild_gate: Option<super::jobs::TestRebuildGate>,
}

impl StartOptions {
    /// Construct default boot options targeting required `pool`.
    pub fn for_pool(pool: impl Into<String>) -> Self {
        Self {
            pool: pool.into(),
            allow_missing_disks: false,
            read_only: false,
            allow_foreign: false,
            host_config_dir: None,
            intent_log_dir: None,
            scan: ScanConfig::default(),
            external_intent_policy: ExternalIntentErrorPolicy::default(),
            rebuild_checkpoint_bytes: None,
            rebuild_checkpoint_interval_secs: None,
            #[cfg(any(test, feature = "test-utils"))]
            test_rebuild_gate: None,
        }
    }

    pub(crate) fn to_open_pool_options(&self) -> OpenPoolOptions {
        let mut opts = OpenPoolOptions::for_pool(self.pool.clone());
        opts.allow_missing_disks = self.allow_missing_disks;
        opts.read_only = self.read_only;
        opts.allow_foreign = self.allow_foreign;
        opts.host_config_dir = self.host_config_dir.clone();
        opts.intent_log_dir = self.intent_log_dir.clone();
        opts.scan = self.scan.clone();
        opts
    }
}

/// Per-data-vdev geometry and identity established at boot, in `DiskRef::Data` order.
#[derive(Debug, Clone)]
pub struct VdevSpec {
    pub dref: DiskRef,
    pub label: String,
    pub guid: Guid,
    pub size_bytes: u64,
    pub io_align: u32,
    /// `false` iff the member is `MemberState::Clearing` at boot (withheld
    /// from ublk exposure until online clearing completes and late-attaches).
    pub expose_at_boot: bool,
}

pub struct CoordinatorBoot {
    pub handle: CoordHandle,
    /// Narrow non-blocking storage snapshot / telemetry / event handle
    /// passed directly to `ferraid-ipc`.
    pub peek: PeekHandle,
    pub join: std::thread::JoinHandle<Result<()>>,
    /// Data vdevs in `DiskRef::Data` order (including withheld `Clearing`
    /// slots with `expose_at_boot == false`).
    pub vdevs: Vec<VdevSpec>,
    /// Unique per-boot identifier matching `StatusInfo.boot_id` and `ArrayEvent.boot_id`.
    pub boot_id: u64,
    /// The adopted (and post-fence, if applicable) config document.
    pub meta: ArrayMeta,
    /// Its committed seqno at boot.
    pub seqno: u64,
    /// True when the array was started strictly read-only.
    pub read_only: bool,
    /// Yields once crash recovery completes.
    pub waiter: BootWaiter,
    /// Cold-path receiver for ublk late-attach requests emitted as `Clearing`
    /// data disks complete online zeroing and promote to `Ok`.
    pub late_attach_rx: LateAttachReceiver,
}

pub(super) struct AssembledInfo {
    pub(super) vdevs: Vec<VdevSpec>,
    pub(super) boot_id: u64,
    pub(super) meta: ArrayMeta,
    pub(super) seqno: u64,
    pub(super) read_only: bool,
}

#[derive(Debug, Clone, Copy)]
pub struct RecoveryOutcome {
    pub recovered_regions: u64,
    pub was_clean: bool,
}

/// Coordinator lifecycle phase in which a [`BootError`] occurred.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BootPhase {
    /// Early pool assembly / backing open / config consensus (before `assembled_tx`).
    Assemble,
    /// Boot-time dirty-region crash recovery (before `ready_tx`).
    Recovery,
    /// Coordinator thread exited or failed after assembly.
    Runtime,
}

impl std::fmt::Display for BootPhase {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Assemble => f.write_str("start"),
            Self::Recovery => f.write_str("recovery"),
            Self::Runtime => f.write_str("runtime"),
        }
    }
}

/// Cloneable coordinator startup/recovery error carrying an `Arc<anyhow::Error>`
/// across `assembled_tx` / `ready_tx` channels so callers (`pool_service`, CLI)
/// can inspect typed lower-crate errors (`BackingOpenError`, `PoolSelectError`,
/// `AssembleError`, `ArrayError`, etc.) via `err.chain()` / `downcast_ref`
/// without string matching.
#[derive(Debug, Clone)]
pub struct BootError {
    pub phase: BootPhase,
    pub source: Arc<anyhow::Error>,
}

impl BootError {
    pub fn new(phase: BootPhase, err: impl Into<anyhow::Error>) -> Self {
        Self {
            phase,
            source: Arc::new(err.into()),
        }
    }

    pub(crate) fn from_arc(phase: BootPhase, source: Arc<anyhow::Error>) -> Self {
        Self { phase, source }
    }

    /// Walk the underlying `anyhow::Error` chain for the first error of type `E`.
    #[cfg(test)]
    pub(crate) fn find_source<E: std::error::Error + Send + Sync + 'static>(&self) -> Option<&E> {
        self.source.chain().find_map(|e| e.downcast_ref::<E>())
    }
}

impl std::fmt::Display for BootError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self.phase {
            BootPhase::Assemble => f.write_str("coordinator failed to start"),
            BootPhase::Recovery => f.write_str("coordinator recovery failed"),
            BootPhase::Runtime => f.write_str("coordinator failed"),
        }
    }
}

impl std::error::Error for BootError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        Some(self.source.as_ref().as_ref())
    }
}

struct BootReadyDropRing {
    doorbell: Arc<EventfdDoorbell>,
}

impl Drop for BootReadyDropRing {
    fn drop(&mut self) {
        self.doorbell.ring();
    }
}

/// Sender half of [`BootWaiter`] pairing an `mpsc::Sender` with an
/// [`EventfdDoorbell`] so `poll(2)` wakes immediately on send OR on last-sender
/// drop (e.g. coordinator panic).
#[derive(Clone)]
pub(super) struct BootReadySender {
    tx: mpsc::Sender<Result<RecoveryOutcome, BootError>>,
    ring_on_drop: Arc<BootReadyDropRing>,
}

impl BootReadySender {
    pub(super) fn send(&self, res: Result<RecoveryOutcome, BootError>) {
        let _ = self.tx.send(res);
        self.ring_on_drop.doorbell.ring();
    }
}

pub(super) fn boot_ready_channel() -> Result<(BootReadySender, BootWaiter)> {
    let (tx, rx) = mpsc::channel();
    let doorbell = Arc::new(EventfdDoorbell::new()?);
    let sender = BootReadySender {
        tx,
        ring_on_drop: Arc::new(BootReadyDropRing {
            doorbell: Arc::clone(&doorbell),
        }),
    };
    let waiter = BootWaiter { rx, doorbell };
    Ok((sender, waiter))
}

/// Result returned by [`BootWaiter::wait_timeout_or_wake`].
pub enum BootWaitEvent {
    /// Boot recovery completed, failed, or the coordinator thread exited.
    Ready(Result<RecoveryOutcome>),
    /// External `wake_fd` became readable (or `poll(2)` was interrupted by a signal).
    Woken,
    /// `timeout` elapsed without recovery completion or wake.
    Timeout,
}

pub struct BootWaiter {
    pub(super) rx: mpsc::Receiver<Result<RecoveryOutcome, BootError>>,
    pub(super) doorbell: Arc<EventfdDoorbell>,
}

impl BootWaiter {
    pub fn wait(&self) -> Result<RecoveryOutcome> {
        match self.rx.recv() {
            Ok(res) => res.map_err(anyhow::Error::from),
            Err(_) => Err(BootError::new(
                BootPhase::Recovery,
                anyhow::anyhow!("coordinator died during recovery"),
            )
            .into()),
        }
    }

    /// Block up to `timeout` waiting for EITHER boot recovery completion OR
    /// readability on `wake_fd` (e.g. a signal / IPC `Stop` eventfd).
    pub fn wait_timeout_or_wake(&self, timeout: Duration, wake_fd: i32) -> BootWaitEvent {
        match self.rx.try_recv() {
            Ok(res) => return BootWaitEvent::Ready(res.map_err(anyhow::Error::from)),
            Err(mpsc::TryRecvError::Disconnected) => {
                return BootWaitEvent::Ready(Err(BootError::new(
                    BootPhase::Recovery,
                    anyhow::anyhow!("coordinator died during recovery"),
                )
                .into()));
            }
            Err(mpsc::TryRecvError::Empty) => {}
        }

        let timeout_ms = i32::try_from(timeout.as_millis()).unwrap_or(i32::MAX);
        let mut pfds = [
            libc::pollfd {
                fd: self.doorbell.as_raw_fd(),
                events: libc::POLLIN,
                revents: 0,
            },
            libc::pollfd {
                fd: wake_fd,
                events: libc::POLLIN,
                revents: 0,
            },
        ];
        // Safety: stack-allocated 2-element `pollfd` array with open fds.
        let rc = unsafe { libc::poll(pfds.as_mut_ptr(), 2, timeout_ms) };
        if rc < 0 {
            let err = std::io::Error::last_os_error();
            if err.kind() == std::io::ErrorKind::Interrupted {
                return BootWaitEvent::Woken;
            }
            return BootWaitEvent::Timeout;
        }
        if rc == 0 {
            return BootWaitEvent::Timeout;
        }
        if (pfds[0].revents & libc::POLLIN) != 0 {
            match self.rx.try_recv() {
                Ok(res) => return BootWaitEvent::Ready(res.map_err(anyhow::Error::from)),
                Err(mpsc::TryRecvError::Disconnected) => {
                    return BootWaitEvent::Ready(Err(BootError::new(
                        BootPhase::Recovery,
                        anyhow::anyhow!("coordinator died during recovery"),
                    )
                    .into()));
                }
                Err(mpsc::TryRecvError::Empty) => {}
            }
        }
        if (pfds[1].revents & libc::POLLIN) != 0 {
            return BootWaitEvent::Woken;
        }
        BootWaitEvent::Timeout
    }
}

/// Test-only sender half for unit-testing [`BootWaiter::wait_timeout_or_wake`].
#[cfg(any(test, feature = "test-utils"))]
pub struct TestBootReadySender(BootReadySender);

#[cfg(any(test, feature = "test-utils"))]
impl TestBootReadySender {
    pub fn send(&self, res: Result<RecoveryOutcome, BootError>) {
        self.0.send(res);
    }
}

/// Construct a standalone `(TestBootReadySender, BootWaiter)` pair for tests.
#[cfg(any(test, feature = "test-utils"))]
pub fn test_boot_waiter_pair() -> Result<(TestBootReadySender, BootWaiter)> {
    let (tx, rx) = boot_ready_channel()?;
    Ok((TestBootReadySender(tx), rx))
}

/// Matched interrupted replacement resolved from `<intent_dir>/<pool_id>/checkpoints.state`
/// during coordinator boot.
#[derive(Debug, Clone)]
pub(super) struct MatchedResumeSpare {
    pub(super) member_label: String,
    pub(super) dref: DiskRef,
    pub(super) role: MemberRole,
    pub(super) old_guid: Guid,
    pub(super) expected_payload_uuid: PayloadPartUuid,
    pub(super) expected_meta_uuid: Option<MetaPartUuid>,
    pub(super) cursor_bytes: u64,
    pub(super) recompute_regions: Vec<u64>,
    pub(super) new_intent_part_uuid: Option<IntentPartUuid>,
    pub(super) self_replace: bool,
    pub(super) spare_path: PathBuf,
}

/// Present `MemberState::Syncing` parity target scheduled for background
/// single-pass parallel `SyncParity` after boot recovery completes.
#[derive(Clone)]
pub(super) struct SyncParityTargetPlan {
    pub(super) parity_idx: usize,
    pub(super) dref: DiskRef,
    pub(super) label: String,
    pub(super) part_uuid: PayloadPartUuid,
    pub(super) meta_part_uuid: Option<MetaPartUuid>,
    pub(super) meta_dev: Option<UringDev>,
    pub(super) intent_part_uuid: Option<IntentPartUuid>,
    pub(super) parity_epoch: u64,
    pub(super) start_bytes: u64,
    pub(super) recompute_regions: Vec<u64>,
}

/// Present `MemberState::Clearing` data target scheduled for background
/// parallel online `Clear` after boot recovery completes.
#[derive(Clone)]
pub(super) struct ClearTargetPlan {
    pub(super) data_idx: usize,
    pub(super) dref: DiskRef,
    pub(super) label: String,
    pub(super) part_uuid: PayloadPartUuid,
    pub(super) meta_part_uuid: Option<MetaPartUuid>,
    pub(super) meta_dev: Option<UringDev>,
    pub(super) vdev_size_bytes: u64,
    pub(super) io_align: u32,
    pub(super) start_phase: ClearPhase,
    pub(super) start_cursor_bytes: u64,
}

pub(super) struct BootAssembly {
    pub(super) core: Rc<Core>,
    pub(super) config: Rc<ConfigManager>,
    pub(super) members: BTreeMap<Guid, MemberRuntime>,
    pub(super) boot_ctx: BootContext,
    pub(super) info: AssembledInfo,
    pub(super) dev_telemetry: Rc<RefCell<BTreeMap<DiskRef, Arc<AtomicDiskTelemetry>>>>,
    pub(super) resume_rebuild: Option<MatchedResumeSpare>,
    pub(super) clear_data_plans: Vec<ClearTargetPlan>,
    pub(super) sync_parity_plans: Vec<SyncParityTargetPlan>,
    pub(super) last_sweep: Option<LastSweepSummary>,
}

/// Generate a random non-zero per-boot identifier from `getrandom(2)` so
/// rapid restarts or backward wall-clock jumps never collide.
pub(super) fn generate_boot_id() -> Result<u64> {
    let mut buf = [0u8; 8];
    crate::disk::device::fill_random_bytes(&mut buf).context("generate random boot_id")?;
    let id = u64::from_ne_bytes(buf);
    Ok(if id == 0 { 1 } else { id })
}

fn record_degraded_boot_host(
    boot_degraded_host: &mut Option<String>,
    path: &std::path::Path,
    op_label: &str,
    err: &dyn std::fmt::Display,
    remaining: usize,
) {
    log::warn!(
        "dropping unreachable/failed config host replica {} during {op_label} ({err}); \
         continuing with {remaining} active replica(s)",
        path.display(),
    );
    if boot_degraded_host.is_none() {
        *boot_degraded_host = Some(format!("{}: {err}", path.display()));
    }
}

/// Drive boot-time `roll_forward_reporting_failed` on `exe` + `reactor`,
/// dropping an unreachable/failed host replica while at least one disk replica
/// survives.
#[allow(clippy::too_many_arguments)]
fn drive_boot_roll_forward<T, F, Fut>(
    exe: &Rc<smol::LocalExecutor<'static>>,
    reactor: &UringReactor,
    channel: &Arc<DoorbellChannel<CoordMsg>>,
    doorbell_buf: &mut Box<u64>,
    mut mirror: ConfigMirror<UringDev, MirrorReplicaTag>,
    boot_degraded_host: &mut Option<String>,
    op_label: &str,
    mut run_op: F,
) -> Result<(ConfigMirror<UringDev, MirrorReplicaTag>, T)>
where
    T: 'static,
    F: FnMut(ConfigMirror<UringDev, MirrorReplicaTag>) -> Fut,
    Fut: std::future::Future<
            Output = (
                ConfigMirror<UringDev, MirrorReplicaTag>,
                Result<T, (Option<FailedReplica>, ConfigStoreError)>,
            ),
        > + 'static,
{
    loop {
        let (m, res) =
            drive_to_completion_with_doorbell(exe, reactor, channel, doorbell_buf, run_op(mirror))?;
        mirror = m;
        match res {
            Ok(val) => return Ok((mirror, val)),
            Err((
                Some(FailedReplica {
                    id: id @ ReplicaId::Host(_),
                    ..
                }),
                ConfigStoreError::Dev(e),
            )) if mirror.total_replicas() > 1 => {
                let path = host_path_or_unknown(mirror.remove_replica_by_id(id));
                record_degraded_boot_host(
                    boot_degraded_host,
                    &path,
                    op_label,
                    &e,
                    mirror.total_replicas(),
                );
            }
            Err((_, err)) => anyhow::bail!("{op_label}: {err}"),
        }
    }
}

/// Drive a boot-time [`ConfigMirror`] update (`ConfigUpdateOutcome`) on
/// `exe` + `reactor` using [`resolve_config_update_outcome`].
#[allow(clippy::too_many_arguments)]
fn drive_boot_update<T, F, Fut>(
    exe: &Rc<smol::LocalExecutor<'static>>,
    reactor: &UringReactor,
    channel: &Arc<DoorbellChannel<CoordMsg>>,
    doorbell_buf: &mut Box<u64>,
    mut mirror: ConfigMirror<UringDev, MirrorReplicaTag>,
    boot_degraded_host: &mut Option<String>,
    op_label: &str,
    mut run_op: F,
) -> Result<(ConfigMirror<UringDev, MirrorReplicaTag>, T)>
where
    T: 'static,
    F: FnMut(ConfigMirror<UringDev, MirrorReplicaTag>) -> Fut,
    Fut: std::future::Future<
            Output = (
                ConfigMirror<UringDev, MirrorReplicaTag>,
                ConfigUpdateOutcome<T>,
            ),
        > + 'static,
{
    loop {
        let (m, outcome) =
            drive_to_completion_with_doorbell(exe, reactor, channel, doorbell_buf, run_op(mirror))?;
        mirror = m;
        match resolve_config_update_outcome(&mut mirror, op_label, outcome, |mirror, ejected| {
            match ejected {
                EjectedReplica::Disk { id, err, .. } => {
                    log::warn!(
                        "{op_label}: dropped fatally failed disk config replica {id:?} ({err}), \
                         {} active replica(s) remaining",
                        mirror.total_replicas()
                    );
                }
                EjectedReplica::Host { path, err } => {
                    record_degraded_boot_host(
                        boot_degraded_host,
                        path,
                        op_label,
                        err,
                        mirror.total_replicas(),
                    );
                }
            }
        }) {
            Ok(MirrorOutcomeAction::Committed { value, .. }) => return Ok((mirror, value)),
            Ok(MirrorOutcomeAction::Retry) => continue,
            Err(msg) => anyhow::bail!("{msg}"),
        }
    }
}

struct OpenedIntents {
    intents: Vec<Option<IntentLog<Dev>>>,
    locations: Vec<Option<IntentLocation>>,
    read_only_was_clean: bool,
}

struct FenceBootOutcome {
    mirror: ConfigMirror<UringDev, MirrorReplicaTag>,
    meta: Option<ArrayMeta>,
    seqno: Option<u64>,
}

struct BootMemberInits {
    data: Vec<DataMemberInit<Dev>>,
    parity: Vec<ParityMemberInit<Dev>>,
}

#[allow(clippy::too_many_arguments)]
fn fence_absent_parity_at_boot(
    exe: &Rc<smol::LocalExecutor<'static>>,
    reactor: &UringReactor,
    channel: &Arc<DoorbellChannel<CoordMsg>>,
    doorbell_buf: &mut Box<u64>,
    mirror: ConfigMirror<UringDev, MirrorReplicaTag>,
    data: &mut [MemberDisk<UringDev>],
    parity: &mut [MemberDisk<UringDev>],
    opts: &StartOptions,
    boot_degraded_host: &mut Option<String>,
) -> Result<FenceBootOutcome> {
    // When starting R/W degraded with an absent `Ok` or `Syncing` parity member,
    // durably mark it Failed and increment its `parity_epoch` before any guest
    // write can occur, preventing a stale replugged parity disk from later
    // claiming a clean log or resuming a stale sync cursor.
    let absent_active_parity: Vec<PayloadPartUuid> = if opts.allow_missing_disks {
        parity
            .iter()
            .filter(|md| {
                md.absent_ok && matches!(md.member.state, MemberState::Ok | MemberState::Syncing)
            })
            .map(|md| md.member.part_uuid)
            .collect()
    } else {
        Vec::new()
    };
    if absent_active_parity.is_empty() {
        return Ok(FenceBootOutcome {
            mirror,
            meta: None,
            seqno: None,
        });
    }
    if opts.read_only {
        log::info!(
            "read-only boot: skipping degraded parity fencing ({} absent)",
            absent_active_parity.len()
        );
        return Ok(FenceBootOutcome {
            mirror,
            meta: None,
            seqno: None,
        });
    }

    let mut preview = mirror.current();
    preview
        .fence_absent_parity_for_rw_degraded(&absent_active_parity)
        .context("fence absent parity members")?;
    let (mirror, _) = drive_boot_update(
        exe,
        reactor,
        channel,
        doorbell_buf,
        mirror,
        boot_degraded_host,
        "pre-write boot config commit",
        |mut mirror| {
            let fence_guids = absent_active_parity.clone();
            async move {
                let res = mirror
                    .try_update_reporting_failed(|m| {
                        m.fence_absent_parity_for_rw_degraded(&fence_guids)
                    })
                    .await;
                (mirror, res)
            }
        },
    )?;
    let meta = mirror.current();
    let seqno = mirror.seqno();
    log::warn!(
        "fenced {} absent parity member(s) for degraded R/W boot (committed config seqno {seqno})",
        absent_active_parity.len()
    );
    for md in data.iter_mut() {
        if let Some(updated) = meta.member(md.member.part_uuid) {
            md.member = updated.clone();
        }
    }
    for md in parity.iter_mut() {
        if let Some(updated) = meta.member(md.member.part_uuid) {
            md.member = updated.clone();
            if md.member.state == MemberState::Failed {
                md.absent_ok = false;
            }
        }
    }
    Ok(FenceBootOutcome {
        mirror,
        meta: Some(meta),
        seqno: Some(seqno),
    })
}

/// Policy controlling how [`open_or_format_intent_dev`] handles missing or
/// mismatched parity intent logs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum IntentOpenMode {
    /// Strictly read-only: open an existing matching log or return `Ok(None)`
    /// with zero writes.
    ReadOnly,
    /// Open an existing matching log if present, otherwise format a fresh
    /// all-dirty log at `expected`.
    OpenOrFormat,
    /// Always format a fresh all-dirty log at `expected` (skipping open).
    FormatFresh,
}

/// Open and/or format a metered parity [`IntentLog`] over an already-sliced
/// `UringDev` window according to `mode`, shared by boot intent opening and
/// online parity replacement.
pub(super) async fn open_or_format_intent_dev(
    dev: UringDev,
    telem: Arc<AtomicDiskTelemetry>,
    uuid: [u8; 16],
    expected: &IntentParams,
    label: &str,
    mode: IntentOpenMode,
) -> Result<Option<IntentLog<Dev>>> {
    let mk_dev =
        || MeteredUringDev::with_telemetry(dev.clone(), Arc::clone(&telem), IoClass::Intent);
    if matches!(
        mode,
        IntentOpenMode::ReadOnly | IntentOpenMode::OpenOrFormat
    ) {
        if let Some(log) = open_parity_intent(mk_dev(), uuid, Some(expected))
            .await
            .with_context(|| format!("open {label}"))?
        {
            return Ok(Some(log));
        }
        if mode == IntentOpenMode::ReadOnly {
            log::warn!(
                "intent log ({label}): missing/stale (expected parity_epoch={}) on read-only \
                 boot; holding parity failed without modifying backing",
                expected.parity_epoch()
            );
            return Ok(None);
        }
        log::warn!(
            "intent log ({label}): recreating all-dirty at parity_epoch={}",
            expected.parity_epoch()
        );
    }
    let log = format_parity_intent(mk_dev(), expected)
        .await
        .with_context(|| format!("format {label}"))?;
    Ok(Some(log))
}

#[allow(clippy::too_many_arguments)]
fn open_boot_parity_intents(
    exe: &Rc<smol::LocalExecutor<'static>>,
    reactor: &UringReactor,
    channel: &Arc<DoorbellChannel<CoordMsg>>,
    doorbell_buf: &mut Box<u64>,
    parity: &[MemberDisk<UringDev>],
    intent_log_dir: &std::path::Path,
    parity_telems: &[Arc<AtomicDiskTelemetry>],
    layout: &ferraid_core::layout::ArrayLayout,
    array_guid: Guid,
    parity_cover: u64,
    read_only: bool,
) -> Result<OpenedIntents> {
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum ParitySkipReason {
        AbsentSlot,
        ConfigFailed,
        DedicatedIntentPartitionMissing,
    }
    impl ParitySkipReason {
        const fn as_str(self) -> &'static str {
            match self {
                Self::AbsentSlot => "absent slot",
                Self::ConfigFailed => "config failed",
                Self::DedicatedIntentPartitionMissing => "dedicated intent partition missing",
            }
        }
    }
    enum ParityIntentTarget {
        Partition {
            dev: UringDev,
            location: IntentLocation,
        },
        HostFile {
            path: PathBuf,
        },
    }
    struct ParityIntentPlan {
        name: String,
        expected: IntentParams,
        telem: Arc<AtomicDiskTelemetry>,
        target: Option<ParityIntentTarget>,
        skip_reason: Option<ParitySkipReason>,
        is_ok_parity: bool,
    }

    let uuid = *array_guid.as_bytes();
    let array_guid_hex = array_guid.to_hex();
    let mut plans: Vec<ParityIntentPlan> = Vec::with_capacity(parity.len());
    for (j, md) in parity.iter().enumerate() {
        let telem = Arc::clone(&parity_telems[j]);
        let label = md.member.label();
        let is_ok_parity = md.member.state == MemberState::Ok;
        let expected = intent_params_with_epoch(
            uuid,
            *md.member.part_uuid.as_bytes(),
            layout.region_size(),
            parity_cover,
            md.member.parity_epoch(),
        );
        if md.member.state == MemberState::Failed || md.dev.is_none() {
            plans.push(ParityIntentPlan {
                name: label,
                expected,
                telem,
                target: None,
                skip_reason: Some(if md.dev.is_none() {
                    ParitySkipReason::AbsentSlot
                } else {
                    ParitySkipReason::ConfigFailed
                }),
                is_ok_parity,
            });
            continue;
        }
        let target = if md.member.intent_part_uuid().is_some() {
            md.intent_part
                .as_ref()
                .map(|(dev, loc)| ParityIntentTarget::Partition {
                    dev: dev.clone(),
                    location: *loc,
                })
        } else {
            Some(ParityIntentTarget::HostFile {
                path: pool_intent_path(
                    intent_log_dir,
                    &array_guid_hex,
                    &md.member.part_uuid.to_hex(),
                ),
            })
        };
        let skip_reason = target
            .is_none()
            .then_some(ParitySkipReason::DedicatedIntentPartitionMissing);
        plans.push(ParityIntentPlan {
            name: label,
            expected,
            telem,
            target,
            skip_reason,
            is_ok_parity,
        });
    }

    let reactor_for_intents = reactor.clone();
    drive_to_completion_with_doorbell(exe, reactor, channel, doorbell_buf, async move {
        let mut intents = Vec::with_capacity(plans.len());
        let mut locations = Vec::with_capacity(plans.len());
        let mut ro_clean = true;
        for plan in plans {
            let Some(target) = plan.target else {
                let reason = plan.skip_reason.map_or("skipped", ParitySkipReason::as_str);
                log::warn!(
                    "holding parity member {} inactive ({reason}) — skipping intent-log IO",
                    plan.name
                );
                if plan.is_ok_parity
                    && plan.skip_reason == Some(ParitySkipReason::DedicatedIntentPartitionMissing)
                {
                    ro_clean = false;
                }
                intents.push(None);
                locations.push(None);
                continue;
            };
            let (intent_dev, loc) = match target {
                ParityIntentTarget::Partition { dev, location } => (dev, location),
                ParityIntentTarget::HostFile { path } => {
                    let req_len = plan.expected.device_len_required();
                    if read_only {
                        let existing_ok = std::fs::metadata(&path)
                            .ok()
                            .is_some_and(|m| m.is_file() && m.len() >= req_len);
                        if !existing_ok {
                            log::warn!(
                                "read-only boot: host intent file {} for {} missing or too small; \
                                 holding parity failed without creating file",
                                path.display(),
                                plan.name
                            );
                            if plan.is_ok_parity {
                                ro_clean = false;
                            }
                            intents.push(None);
                            locations.push(Some(IntentLocation::External));
                            continue;
                        }
                    } else {
                        ensure_external_intent_file(&path, req_len)?;
                    }
                    let idev = UringDev::open_exclusive(
                        &path,
                        if read_only {
                            AccessMode::ReadOnly
                        } else {
                            AccessMode::ReadWrite
                        },
                        reactor_for_intents.clone(),
                    )
                    .with_context(|| format!("open host intent file {}", path.display()))?;
                    (idev, IntentLocation::External)
                }
            };
            let mode = if read_only {
                IntentOpenMode::ReadOnly
            } else {
                IntentOpenMode::OpenOrFormat
            };
            let log = open_or_format_intent_dev(
                intent_dev,
                plan.telem,
                uuid,
                &plan.expected,
                &plan.name,
                mode,
            )
            .await?;
            if plan.is_ok_parity
                && log
                    .as_ref()
                    .is_none_or(|l| !l.was_clean_shutdown() || !l.dirty_regions().is_empty())
            {
                ro_clean = false;
            }
            intents.push(log);
            locations.push(Some(loc));
        }
        Ok::<_, anyhow::Error>(OpenedIntents {
            intents,
            locations,
            read_only_was_clean: ro_clean,
        })
    })?
}

fn build_boot_member_inits(
    data: &[MemberDisk<UringDev>],
    parity: &[MemberDisk<UringDev>],
    data_devs: Vec<Option<Dev>>,
    parity_devs: Vec<Option<Dev>>,
    intents: Vec<Option<IntentLog<Dev>>>,
    io_align: u32,
    read_only: bool,
) -> Result<BootMemberInits> {
    let mut data_inits: Vec<DataMemberInit<Dev>> = Vec::with_capacity(data.len());
    for (md, dev) in data.iter().zip(data_devs) {
        let slot = DataSlot::new(md.member.slot())
            .map_err(|e| anyhow::anyhow!("invalid data member slot {}: {e}", md.member.slot()))?;
        let init = match (md.member.state, dev) {
            (MemberState::Clearing, Some(dev)) => DataMemberInit::Clearing { slot, dev },
            (MemberState::Clearing, None) => DataMemberInit::ClearingFailed {
                slot,
                len_bytes: md.payload_len,
                io_align,
            },
            (MemberState::Failed, _) => DataMemberInit::Failed {
                slot,
                len_bytes: md.payload_len,
                io_align,
            },
            (_, None) => DataMemberInit::Absent {
                slot,
                len_bytes: md.payload_len,
                io_align,
            },
            (_, Some(dev)) => DataMemberInit::Healthy { slot, dev },
        };
        data_inits.push(init);
    }

    let mut parity_inits: Vec<ParityMemberInit<Dev>> = Vec::with_capacity(parity.len());
    for ((md, dev), intent) in parity.iter().zip(parity_devs).zip(intents) {
        let kind = ParityKind::try_from(md.member.slot())
            .map_err(|e| anyhow::anyhow!("invalid parity member slot {}: {e}", md.member.slot()))?;
        let is_absent = md.dev.is_none();
        let init = if is_absent
            && matches!(md.member.state, MemberState::Ok | MemberState::Syncing)
            && read_only
        {
            ParityMemberInit::Absent {
                kind,
                len_bytes: md.payload_len,
                io_align,
            }
        } else if md.member.state == MemberState::Failed || is_absent {
            ParityMemberInit::Failed {
                kind,
                len_bytes: md.payload_len,
                io_align,
            }
        } else if md.member.state == MemberState::Syncing {
            match (dev, intent) {
                (Some(dev), Some(intent)) => ParityMemberInit::Syncing { kind, dev, intent },
                _ => ParityMemberInit::Failed {
                    kind,
                    len_bytes: md.payload_len,
                    io_align,
                },
            }
        } else {
            match (dev, intent) {
                (Some(dev), Some(intent)) => ParityMemberInit::Healthy { kind, dev, intent },
                _ => ParityMemberInit::Failed {
                    kind,
                    len_bytes: md.payload_len,
                    io_align,
                },
            }
        };
        parity_inits.push(init);
    }
    Ok(BootMemberInits {
        data: data_inits,
        parity: parity_inits,
    })
}

fn aligned_vdev_size_or_warn(label: &str, raw_size: u64, vdev_align: u32) -> (u64, Option<String>) {
    debug_assert!(vdev_align.is_power_of_two());
    let size_bytes = ferraid_core::layout::align_down(raw_size, u64::from(vdev_align));
    let warning = (size_bytes < raw_size).then(|| {
        format!(
            "vdev {label}: hiding {} trailing unaligned byte(s) \
             (raw={raw_size}, exposed={size_bytes}, io_align={vdev_align})",
            raw_size - size_bytes
        )
    });
    (size_bytes, warning)
}

/// Assemble the pool across GPT Partition 2 and host `config.img` replicas,
/// wrap every member and intent log in [`MeteredUringDev`] sharing one
/// `Arc<AtomicDiskTelemetry>` per physical disk, and build the live [`Core`],
/// [`ConfigManager`], and [`BootContext`].
///
/// Leaves `channel`'s eventfd armed on `reactor` with `doorbell_buf` so the
/// coordinator service loop can enter immediately upon return.
pub(super) fn assemble_core(
    opts: &StartOptions,
    reactor: &UringReactor,
    exe: &Rc<smol::LocalExecutor<'static>>,
    channel: &Arc<DoorbellChannel<CoordMsg>>,
    doorbell_buf: &mut Box<u64>,
) -> Result<BootAssembly> {
    let started_at = Instant::now();
    let boot_id = generate_boot_id()?;
    let reactor_rc = Rc::new(reactor.clone());
    let mut assembly = assemble_for_daemon(&opts.to_open_pool_options(), &reactor_rc)?;

    // Arm the coordinator's wakeup eventfd now so offloaded host-config futures
    // driven during boot wake `UringReactor::submit_and_drain` immediately.
    reactor.arm_doorbell(
        channel.eventfd_raw(),
        &mut **doorbell_buf as *mut u64 as *mut u8,
    )?;

    let mut meta = assembly.meta.clone();
    let mut seqno = assembly.seqno;
    let mut mirror = assembly.mirror;
    let mut boot_degraded_host: Option<String> = None;

    if !opts.read_only {
        let (m, _) = drive_boot_roll_forward(
            exe,
            reactor,
            channel,
            doorbell_buf,
            mirror,
            &mut boot_degraded_host,
            "roll forward config",
            |mut mirror| async move {
                let res = mirror.roll_forward_reporting_failed().await;
                (mirror, res)
            },
        )?;
        mirror = m;
    }

    let FenceBootOutcome {
        mirror,
        meta: fenced_meta,
        seqno: fenced_seqno,
    } = fence_absent_parity_at_boot(
        exe,
        reactor,
        channel,
        doorbell_buf,
        mirror,
        &mut assembly.data,
        &mut assembly.parity,
        opts,
        &mut boot_degraded_host,
    )?;
    if let (Some(m), Some(s)) = (fenced_meta, fenced_seqno) {
        meta = m;
        seqno = s;
    }

    let layout = meta.to_layout().context("config geometry")?;
    let array_guid = meta.array_guid.as_guid();

    // Per-member lock-free OS latency blocks (keyed by DiskRef, shared across
    // payload + intent + config handles for each physical disk and peeked by
    // `ferraid-obs` across threads).
    let mut dev_telemetry: BTreeMap<DiskRef, Arc<AtomicDiskTelemetry>> = BTreeMap::new();

    // Data members: pre-sliced payload devices wrapped in MeteredUringDev(IoClass::Data).
    let mut data_devs: Vec<Option<Dev>> = Vec::with_capacity(assembly.data.len());
    for (i, md) in assembly.data.iter().enumerate() {
        let telem = Arc::new(AtomicDiskTelemetry::new(started_at));
        dev_telemetry.insert(DiskRef::Data(i as u32), Arc::clone(&telem));
        let dev = md
            .dev
            .as_ref()
            .map(|d| MeteredUringDev::with_telemetry(d.clone(), telem, IoClass::Data));
        data_devs.push(dev);
    }
    let vdev_sizes: Vec<u64> = assembly.data.iter().map(|md| md.payload_len).collect();

    // Parity members: pre-sliced payload devices wrapped in MeteredUringDev(IoClass::Parity).
    let mut parity_devs: Vec<Option<Dev>> = Vec::with_capacity(assembly.parity.len());
    let mut parity_telems: Vec<Arc<AtomicDiskTelemetry>> =
        Vec::with_capacity(assembly.parity.len());
    for (j, md) in assembly.parity.iter().enumerate() {
        let telem = Arc::new(AtomicDiskTelemetry::new(started_at));
        dev_telemetry.insert(DiskRef::Parity(j as u32), Arc::clone(&telem));
        parity_telems.push(Arc::clone(&telem));
        let dev = md
            .dev
            .as_ref()
            .map(|d| MeteredUringDev::with_telemetry(d.clone(), telem, IoClass::Parity));
        parity_devs.push(dev);
    }

    // Derive parity coverage from the persisted `ArrayMeta.io_align` so a
    // degraded 512 B boot can never shrink coverage below a 4 KiB member's tail.
    let io_align = meta.io_align;
    let parity_cover =
        layout.required_parity_len_aligned(vdev_sizes.iter().copied(), u64::from(io_align));

    let OpenedIntents {
        intents,
        locations,
        read_only_was_clean,
    } = open_boot_parity_intents(
        exe,
        reactor,
        channel,
        doorbell_buf,
        &assembly.parity,
        &assembly.intent_log_dir,
        &parity_telems,
        &layout,
        array_guid,
        parity_cover,
        opts.read_only,
    )?;

    let intent_missing: Vec<bool> = intents.iter().map(Option::is_none).collect();
    let BootMemberInits {
        data: data_inits,
        parity: parity_inits,
    } = build_boot_member_inits(
        &assembly.data,
        &assembly.parity,
        data_devs,
        parity_devs,
        intents,
        io_align,
        opts.read_only,
    )?;

    let core: Rc<Core> = ArrayCore::new(layout, io_align, data_inits, parity_inits)
        .context("array assembly failed")?;
    core.set_read_only(opts.read_only);

    for (j, loc) in locations.into_iter().enumerate() {
        if let Some(loc) = loc {
            core.set_parity_intent_location(j, loc, opts.external_intent_policy);
        }
    }

    // Symmetric per-member runtime table owned by CoordState (EVERY member).
    let mut members: BTreeMap<Guid, MemberRuntime> = assembly
        .data
        .iter()
        .chain(assembly.parity.iter())
        .map(|md| {
            (
                md.member.part_uuid.as_guid(),
                MemberRuntime {
                    dev_path: md.path.display().to_string(),
                    dev_inode: md.dev.as_ref().and_then(UringDev::dev_inode),
                    failure_reason: None,
                },
            )
        })
        .collect();

    for md in &assembly.data {
        if md.member.state == MemberState::Clearing && md.dev.is_none() {
            log::warn!(
                "clearing data member {} is absent — keeping it ClearingFailed without \
                 consuming parity tolerance (reconnect it or run offline `disk remove`)",
                md.member.label()
            );
            if let Some(rt) = members.get_mut(&md.member.part_uuid.as_guid()) {
                rt.failure_reason = Some(FailureReason::AbsentOnBoot);
            }
        } else if md.dev.is_none() {
            log::warn!(
                "data member {} is absent — reads reconstruct via parity; \
                 `replace` it to restore redundancy",
                md.member.label()
            );
            if let Some(rt) = members.get_mut(&md.member.part_uuid.as_guid()) {
                rt.failure_reason = Some(FailureReason::AbsentOnBoot);
            }
        } else if md.member.state == MemberState::Failed {
            log::warn!(
                "holding data member {} failed — reads reconstruct via parity; \
                 `replace`/`reattach` it to restore redundancy",
                md.member.label()
            );
            if let Some(rt) = members.get_mut(&md.member.part_uuid.as_guid()) {
                rt.failure_reason = Some(FailureReason::ConfigFailed);
            }
        }
    }
    for (j, md) in assembly.parity.iter().enumerate() {
        let is_absent = md.dev.is_none();
        if is_absent
            && matches!(md.member.state, MemberState::Ok | MemberState::Syncing)
            && opts.read_only
        {
            if let Some(rt) = members.get_mut(&md.member.part_uuid.as_guid()) {
                rt.failure_reason = Some(FailureReason::AbsentOnBoot);
            }
        } else if md.member.state == MemberState::Failed || is_absent || intent_missing[j] {
            let reason = if is_absent {
                FailureReason::AbsentOnBoot
            } else {
                FailureReason::ConfigFailed
            };
            if let Some(rt) = members.get_mut(&md.member.part_uuid.as_guid()) {
                rt.failure_reason = Some(reason);
            }
        }
    }

    let has_parity_witness = (0..assembly.parity.len())
        .any(|j| core.disk_health(DiskRef::Parity(j as u32)) == Some(DiskHealth::Healthy));
    let boot_dirty_regions: Option<Vec<u64>> =
        has_parity_witness.then(|| core.healthy_dirty_region_union().ones().collect());

    let region_size = layout.region_size();
    let parity_cover = core.parity_cover();
    let existing_cover = core.existing_data_cover();
    let data_clearing: Vec<bool> = (0..assembly.data.len())
        .map(|i| core.disk_health(DiskRef::Data(i as u32)) == Some(DiskHealth::Clearing))
        .collect();
    let parity_syncing: Vec<bool> = (0..assembly.parity.len())
        .map(|j| core.disk_health(DiskRef::Parity(j as u32)) == Some(DiskHealth::Syncing))
        .collect();
    let vdevs: Vec<VdevSpec> = assembly
        .data
        .iter()
        .enumerate()
        .map(|(i, md)| {
            let label = md.member.label();
            let vdev_align = core.vdev_io_align(i).unwrap_or(512);
            let (size_bytes, trunc_warn) =
                aligned_vdev_size_or_warn(&label, vdev_sizes[i], vdev_align);
            if let Some(msg) = trunc_warn {
                log::warn!("{msg}");
            }
            VdevSpec {
                dref: DiskRef::Data(i as u32),
                label,
                guid: md.member.part_uuid.as_guid(),
                size_bytes,
                io_align: vdev_align,
                expose_at_boot: md.member.state != MemberState::Clearing,
            }
        })
        .collect();
    let cp_path = checkpoints_path(&assembly.intent_log_dir, &array_guid.to_hex());
    let loaded_checkpoints = match read_checkpoints(&cp_path) {
        Ok(Some(cp)) if cp.array_guid != meta.array_guid => {
            log::warn!(
                "discarding task checkpoints {} with mismatched array_guid",
                cp_path.display()
            );
            if !opts.read_only {
                let _ = remove_checkpoints(&cp_path);
            }
            None
        }
        Ok(opt) => opt,
        Err(e) if opts.read_only => {
            log::warn!("failed to read {}: {e:#}", cp_path.display());
            None
        }
        Err(e) => return Err(e),
    };
    let last_sweep = loaded_checkpoints
        .as_ref()
        .and_then(|cp| cp.last_sweep.clone());

    let (resume_rebuild, clear_data_plans, sync_parity_plans) = if !opts.read_only {
        resolve_boot_checkpoints_loaded(
            &cp_path,
            loaded_checkpoints,
            &meta,
            boot_dirty_regions.as_deref(),
            region_size,
            u64::from(core.io_align()),
            existing_cover,
            parity_cover,
            &assembly.resume_candidates,
            &assembly.data,
            &vdevs,
            &data_clearing,
            &assembly.parity,
            &parity_syncing,
        )?
    } else {
        (None, Vec::new(), Vec::new())
    };

    let dev_telemetry = Rc::new(RefCell::new(dev_telemetry));
    let config = Rc::new(ConfigManager::new(
        mirror,
        boot_degraded_host,
        meta.clone(),
        seqno,
    ));

    let checkpoint_bytes = resolve_u64_opt_with_env(
        opts.rebuild_checkpoint_bytes,
        FERRAID_REBUILD_CHECKPOINT_BYTES_ENV,
        std::env::var_os(FERRAID_REBUILD_CHECKPOINT_BYTES_ENV),
        DEFAULT_REBUILD_CHECKPOINT_BYTES,
        u64::from(core.io_align()),
    );
    let checkpoint_interval = Duration::from_secs(resolve_u64_opt_with_env(
        opts.rebuild_checkpoint_interval_secs,
        FERRAID_REBUILD_CHECKPOINT_INTERVAL_SECS_ENV,
        std::env::var_os(FERRAID_REBUILD_CHECKPOINT_INTERVAL_SECS_ENV),
        DEFAULT_REBUILD_CHECKPOINT_INTERVAL_SECS,
        1,
    ));

    let boot_ctx = BootContext {
        array_guid,
        boot_id,
        started_at,
        vdevs: vdevs.clone(),
        region_size,
        parity_cover,
        read_only: opts.read_only,
        read_only_was_clean,
        intent_log_dir: assembly.intent_log_dir,
        external_intent_policy: opts.external_intent_policy,
        rebuild_checkpoint_bytes: checkpoint_bytes,
        rebuild_checkpoint_interval: checkpoint_interval,
        #[cfg(any(test, feature = "test-utils"))]
        test_rebuild_gate: opts.test_rebuild_gate.clone(),
    };

    let info = AssembledInfo {
        vdevs,
        boot_id,
        meta,
        seqno,
        read_only: opts.read_only,
    };

    Ok(BootAssembly {
        core,
        config,
        members,
        boot_ctx,
        info,
        dev_telemetry,
        resume_rebuild,
        clear_data_plans,
        sync_parity_plans,
        last_sweep,
    })
}

#[cfg(test)]
#[allow(clippy::too_many_arguments)]
fn resolve_boot_checkpoints(
    intent_dir: &std::path::Path,
    meta: &ArrayMeta,
    boot_dirty_regions: Option<&[u64]>,
    region_size: u64,
    io_align: u64,
    existing_cover: u64,
    parity_cover: u64,
    resume_candidates: &[ResumeCandidate],
    data: &[MemberDisk<UringDev>],
    vdevs: &[VdevSpec],
    data_clearing: &[bool],
    parity: &[MemberDisk<UringDev>],
    parity_syncing: &[bool],
) -> Result<(
    Option<MatchedResumeSpare>,
    Vec<ClearTargetPlan>,
    Vec<SyncParityTargetPlan>,
)> {
    let cp_path = checkpoints_path(intent_dir, &meta.array_guid.to_hex());
    let loaded = match read_checkpoints(&cp_path)? {
        Some(cp) if cp.array_guid != meta.array_guid => {
            let _ = remove_checkpoints(&cp_path);
            None
        }
        other => other,
    };
    resolve_boot_checkpoints_loaded(
        &cp_path,
        loaded,
        meta,
        boot_dirty_regions,
        region_size,
        io_align,
        existing_cover,
        parity_cover,
        resume_candidates,
        data,
        vdevs,
        data_clearing,
        parity,
        parity_syncing,
    )
}

#[allow(clippy::too_many_arguments)]
fn resolve_boot_checkpoints_loaded(
    cp_path: &std::path::Path,
    loaded: Option<TaskCheckpoints>,
    meta: &ArrayMeta,
    boot_dirty_regions: Option<&[u64]>,
    region_size: u64,
    io_align: u64,
    existing_cover: u64,
    parity_cover: u64,
    resume_candidates: &[ResumeCandidate],
    data: &[MemberDisk<UringDev>],
    vdevs: &[VdevSpec],
    data_clearing: &[bool],
    parity: &[MemberDisk<UringDev>],
    parity_syncing: &[bool],
) -> Result<(
    Option<MatchedResumeSpare>,
    Vec<ClearTargetPlan>,
    Vec<SyncParityTargetPlan>,
)> {
    let mut resume_rebuild: Option<MatchedResumeSpare> = None;
    let mut clear_resumes: BTreeMap<PayloadPartUuid, (ClearPhase, u64)> = BTreeMap::new();
    let mut sync_resumes: BTreeMap<PayloadPartUuid, (u64, Vec<u64>)> = BTreeMap::new();

    if let Some(cp) = loaded {
        let mut retained_entries: Vec<TaskCheckpoint> = Vec::with_capacity(cp.entries.len());
        let mut dirty_rewrite = false;

        for entry in &cp.entries {
            let Some((old_m, dref)) = meta
                .members_with_refs()
                .find(|(m, _)| m.part_uuid == entry.old_part_uuid)
            else {
                log::warn!(
                    "discarding stale checkpoint entry in {}: target member no longer exists in config",
                    cp_path.display()
                );
                dirty_rewrite = true;
                continue;
            };

            let decision = compute_resume_plan(
                entry,
                old_m.role(),
                old_m.state,
                old_m.parity_epoch(),
                boot_dirty_regions,
                region_size,
            );
            let restart_from_zero = matches!(decision, ResumeDecision::RestartFromZero);
            let old_label = old_m.label();
            let (cursor_bytes, recompute_regions) = match decision {
                ResumeDecision::Invalid => {
                    log::warn!(
                        "discarding stale checkpoint entry in {} for member '{}'",
                        cp_path.display(),
                        old_label
                    );
                    dirty_rewrite = true;
                    continue;
                }
                ResumeDecision::RestartFromZero => {
                    log::info!(
                        "restarting interrupted {:?} for '{}' from offset 0 after fencing check",
                        entry.task_kind,
                        old_label
                    );
                    (0, Vec::new())
                }
                ResumeDecision::ResumeAt(c) => (c, Vec::new()),
                ResumeDecision::RecomputeRegionsThenResume {
                    regions,
                    cursor_bytes,
                } => {
                    log::info!(
                        "resuming crashed {:?} for '{}' from offset {cursor_bytes} after recomputing {} dirty region(s)",
                        entry.task_kind,
                        old_label,
                        regions.len()
                    );
                    (cursor_bytes, regions)
                }
            };

            // CRITICAL R/W boot invariants strictly BEFORE enabling guest I/O:
            // 1. On `RestartFromZero`, atomically rewind `cursor_bytes = 0`,
            //    `clean_pause = false`, and (for parity tasks) update
            //    `parity_epoch` on disk so a crash before the first periodic
            //    checkpoint (after boot recovery cleans witness parity) can
            //    never re-read the stale cursor and silently skip `[0..cursor)`.
            // 2. For every active `Rebuild*` / `SyncParity` entry, flip
            //    `clean_pause = false` on disk so guest writes arriving before
            //    the first periodic checkpoint can never skip `boot_dirty_regions`
            //    fencing on a subsequent power cut.
            let mut updated = entry.clone();
            if restart_from_zero {
                if updated.cursor_bytes != 0 {
                    updated.cursor_bytes = 0;
                    dirty_rewrite = true;
                }
                if updated.clean_pause {
                    updated.clean_pause = false;
                    dirty_rewrite = true;
                }
                if matches!(
                    updated.task_kind,
                    TaskKind::ReplaceParity | TaskKind::SyncParity
                ) && updated.parity_epoch != old_m.parity_epoch()
                {
                    updated.parity_epoch = old_m.parity_epoch();
                    dirty_rewrite = true;
                }
            } else if updated.task_kind.needs_boot_clean_pause_clear() && updated.clean_pause {
                updated.clean_pause = false;
                dirty_rewrite = true;
            }
            retained_entries.push(updated);

            match entry.task_kind {
                TaskKind::RebuildData | TaskKind::ReplaceParity => {
                    if resume_rebuild.is_some() {
                        continue;
                    }
                    let matched = if let Some(cand) = resume_candidates
                        .iter()
                        .find(|c| c.part_uuid == Some(entry.new_part_uuid.as_guid()))
                    {
                        Some((
                            entry.new_part_uuid,
                            entry.new_meta_part_uuid,
                            false,
                            cand.spare_path.clone(),
                        ))
                    } else if entry.old_part_uuid == entry.new_part_uuid {
                        let target_md = match dref {
                            DiskRef::Data(i) => data.get(i as usize),
                            DiskRef::Parity(j) => parity.get(j as usize),
                        };
                        target_md
                            .filter(|md| md.dev.is_some() && !md.path.as_os_str().is_empty())
                            .map(|md| {
                                (
                                    old_m.part_uuid,
                                    entry.new_meta_part_uuid.or(old_m.meta_part_uuid),
                                    true,
                                    md.path.clone(),
                                )
                            })
                    } else {
                        None
                    };
                    if let Some((
                        expected_payload_uuid,
                        expected_meta_uuid,
                        self_replace,
                        spare_path,
                    )) = matched
                    {
                        resume_rebuild = Some(MatchedResumeSpare {
                            member_label: old_label,
                            dref,
                            role: old_m.role(),
                            old_guid: old_m.part_uuid.as_guid(),
                            expected_payload_uuid,
                            expected_meta_uuid,
                            cursor_bytes,
                            recompute_regions,
                            new_intent_part_uuid: entry.new_intent_part_uuid,
                            self_replace,
                            spare_path,
                        });
                    } else {
                        log::warn!(
                            "spare device for interrupted rebuild of '{}' is not currently present; leaving member failed and retaining {}",
                            old_label,
                            cp_path.display()
                        );
                    }
                }
                TaskKind::SyncParity => {
                    sync_resumes.insert(old_m.part_uuid, (cursor_bytes, recompute_regions));
                }
                TaskKind::ClearData => {
                    let phase = ClearPhase::from_wire(entry.phase).unwrap_or(ClearPhase::Payload);
                    clear_resumes.insert(old_m.part_uuid, (phase, cursor_bytes));
                }
            }
        }

        if dirty_rewrite || retained_entries.len() != cp.entries.len() {
            write_checkpoints(
                cp_path,
                &TaskCheckpoints {
                    array_guid: meta.array_guid,
                    entries: retained_entries,
                    last_sweep: cp.last_sweep,
                },
            )
            .context("update checkpoints.state on boot")?;
        }
    }

    // Schedule online parallel Clear across every present `MemberState::Clearing`
    // data member that booted into `DiskHealth::Clearing`.
    let mut clear_data_plans = Vec::new();
    for (i, md) in data.iter().enumerate() {
        if md.member.state != MemberState::Clearing
            || md.dev.is_none()
            || !data_clearing.get(i).copied().unwrap_or(false)
        {
            continue;
        }
        let disk_len = md.payload_len;
        let tail_end = if io_align > 0 {
            ferraid_core::layout::align_up(disk_len, io_align)
        } else {
            disk_len
        };
        let (start_phase, start_cursor_bytes) = match clear_resumes.remove(&md.member.part_uuid) {
            Some((ClearPhase::Payload, raw)) => {
                let cur = if raw >= disk_len {
                    disk_len
                } else if io_align > 0 {
                    align_down(raw, io_align)
                } else {
                    raw
                };
                (ClearPhase::Payload, cur)
            }
            Some((ClearPhase::ParityTail, raw)) => {
                let eff_end = tail_end.max(existing_cover);
                let clamped = raw.max(existing_cover);
                let cur = if clamped >= eff_end {
                    eff_end
                } else if io_align > 0 {
                    align_down(clamped, io_align).max(existing_cover)
                } else {
                    clamped
                };
                (ClearPhase::ParityTail, cur)
            }
            None => (ClearPhase::Payload, 0),
        };
        let vspec = &vdevs[i];
        clear_data_plans.push(ClearTargetPlan {
            data_idx: i,
            dref: DiskRef::Data(i as u32),
            label: md.member.label(),
            part_uuid: md.member.part_uuid,
            meta_part_uuid: md.member.meta_part_uuid,
            meta_dev: md.meta_dev.clone(),
            vdev_size_bytes: vspec.size_bytes,
            io_align: vspec.io_align,
            start_phase,
            start_cursor_bytes,
        });
    }

    // Schedule online single-pass parallel SyncParity across every present
    // `MemberState::Syncing` parity member that booted into `DiskHealth::Syncing`.
    let mut sync_parity_plans = Vec::new();
    for (j, md) in parity.iter().enumerate() {
        if md.member.state != MemberState::Syncing
            || md.dev.is_none()
            || !parity_syncing.get(j).copied().unwrap_or(false)
        {
            continue;
        }
        let (raw_cursor, recompute_regions) = sync_resumes
            .remove(&md.member.part_uuid)
            .unwrap_or((0, Vec::new()));
        let start_bytes = if raw_cursor >= parity_cover {
            parity_cover
        } else if io_align > 0 {
            align_down(raw_cursor, io_align)
        } else {
            raw_cursor
        };
        sync_parity_plans.push(SyncParityTargetPlan {
            parity_idx: j,
            dref: DiskRef::Parity(j as u32),
            label: md.member.label(),
            part_uuid: md.member.part_uuid,
            meta_part_uuid: md.member.meta_part_uuid,
            meta_dev: md.meta_dev.clone(),
            intent_part_uuid: md.member.intent_part_uuid(),
            parity_epoch: md.member.parity_epoch(),
            start_bytes,
            recompute_regions,
        });
    }

    Ok((resume_rebuild, clear_data_plans, sync_parity_plans))
}

/// Drive one future (mixing io_uring IO and offloaded `smol::unblock` tasks)
/// to completion on `exe` + `reactor`, using `doorbell` to wake the ring from
/// worker threads.
///
/// When `disarm_on_return` is true, any armed doorbell SQE is rung and drained
/// before returning so a locally owned `doorbell_buf` can safely drop. When
/// false, the doorbell is guaranteed to be armed on return for subsequent loop
/// iterations.
fn drive_with_doorbell_loop<T: 'static>(
    exe: &Rc<smol::LocalExecutor<'static>>,
    reactor: &UringReactor,
    doorbell: Arc<EventfdDoorbell>,
    doorbell_buf: &mut Box<u64>,
    mut armed: bool,
    disarm_on_return: bool,
    fut: impl std::future::Future<Output = T> + 'static,
) -> Result<T> {
    let slot: Rc<RefCell<Option<T>>> = Rc::new(RefCell::new(None));
    {
        let slot = slot.clone();
        let db = Arc::clone(&doorbell);
        exe.spawn(async move {
            let val = wake_doorbell(db, fut).await;
            *slot.borrow_mut() = Some(val);
        })
        .detach();
    }
    loop {
        while exe.try_tick() {}
        if let Some(v) = slot.borrow_mut().take() {
            if disarm_on_return {
                while armed {
                    doorbell.ring();
                    match reactor.submit_and_drain() {
                        Ok(true) => armed = false,
                        Ok(false) => {}
                        Err(e) => {
                            reactor.cancel_and_drain();
                            return Err(e);
                        }
                    }
                }
            } else if !armed
                && let Err(e) = reactor.arm_doorbell(
                    doorbell.as_raw_fd(),
                    doorbell_buf.as_mut() as *mut u64 as *mut u8,
                )
            {
                reactor.cancel_and_drain();
                return Err(e);
            }
            return Ok(v);
        }
        if !armed {
            if let Err(e) = reactor.arm_doorbell(
                doorbell.as_raw_fd(),
                doorbell_buf.as_mut() as *mut u64 as *mut u8,
            ) {
                reactor.cancel_and_drain();
                return Err(e);
            }
            armed = true;
        }
        match reactor.submit_and_drain() {
            Ok(doorbell_fired) => {
                if doorbell_fired {
                    armed = false;
                }
            }
            Err(e) => {
                reactor.cancel_and_drain();
                return Err(e);
            }
        }
    }
}

/// Drive one future (mixing io_uring IO and offloaded `smol::unblock` tasks)
/// to completion on an otherwise-idle executor+reactor.
#[cfg(test)]
pub(crate) fn drive_to_completion<T: 'static>(
    exe: &Rc<smol::LocalExecutor<'static>>,
    reactor: &UringReactor,
    fut: impl std::future::Future<Output = T> + 'static,
) -> Result<T> {
    let local_db = Arc::new(EventfdDoorbell::new()?);
    let mut local_buf = Box::new(0u64);
    let res = drive_with_doorbell_loop(exe, reactor, local_db, &mut local_buf, false, true, fut);
    if res.is_err() {
        std::mem::forget(local_buf);
    }
    res
}

/// Drive one future to completion on `exe` + `reactor`, waking and re-arming the
/// coordinator doorbell eventfd (already armed on `reactor`) for offloaded tasks.
fn drive_to_completion_with_doorbell<T: 'static>(
    exe: &Rc<smol::LocalExecutor<'static>>,
    reactor: &UringReactor,
    channel: &Arc<DoorbellChannel<CoordMsg>>,
    doorbell_buf: &mut Box<u64>,
    fut: impl std::future::Future<Output = T> + 'static,
) -> Result<T> {
    drive_with_doorbell_loop(
        exe,
        reactor,
        channel.doorbell(),
        doorbell_buf,
        true,
        false,
        fut,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn aligned_vdev_size_or_warn_reports_hidden_unaligned_tail() {
        assert_eq!(
            aligned_vdev_size_or_warn("data-0", 8192, 4096),
            (8192, None)
        );

        let (exposed, warn) = aligned_vdev_size_or_warn("data-0", 8192 + 512, 4096);
        assert_eq!(exposed, 8192);
        let msg = warn.expect("unaligned tail must emit warning");
        assert!(msg.contains("data-0"), "got: {msg}");
        assert!(msg.contains("512"), "got: {msg}");
        assert!(msg.contains("8704"), "got: {msg}");
        assert!(msg.contains("8192"), "got: {msg}");
        assert!(msg.contains("4096"), "got: {msg}");
    }

    #[test]
    fn generate_boot_id_returns_distinct_nonzero_random_values() {
        let mut seen = std::collections::BTreeSet::new();
        for _ in 0..32 {
            let id = generate_boot_id().expect("getrandom / fill_random_bytes for boot_id");
            assert_ne!(id, 0, "boot_id must never be zero");
            assert!(seen.insert(id), "random 64-bit boot_ids must not collide");
        }
    }

    #[test]
    fn boot_waiter_covers_ready_err_disconnect_timeout_and_wake_fd() {
        // 1. wait() Ok(Ok), Ok(Err), and sender-dropped Disconnected.
        let (tx, waiter) = test_boot_waiter_pair().unwrap();
        tx.send(Ok(RecoveryOutcome {
            was_clean: true,
            recovered_regions: 0,
        }));
        assert!(waiter.wait().unwrap().was_clean);

        let (tx, waiter) = test_boot_waiter_pair().unwrap();
        tx.send(Err(BootError::new(
            BootPhase::Recovery,
            anyhow::anyhow!("rec fail"),
        )));
        let rec_err = waiter.wait().unwrap_err();
        let boot_err = rec_err
            .downcast_ref::<BootError>()
            .expect("expected BootError");
        assert_eq!(boot_err.phase, BootPhase::Recovery);
        assert!(
            format!("{rec_err:#}").contains("rec fail"),
            "unexpected BootError: {rec_err:#}"
        );

        let (tx, waiter) = test_boot_waiter_pair().unwrap();
        drop(tx);
        let disc_err = waiter.wait().unwrap_err();
        let disc_boot_err = disc_err
            .downcast_ref::<BootError>()
            .expect("expected BootError on disconnect");
        assert_eq!(disc_boot_err.phase, BootPhase::Recovery);
        assert!(
            format!("{disc_err:#}").contains("coordinator died during recovery"),
            "unexpected disconnect BootError: {disc_err:#}"
        );

        // 2. wait_timeout_or_wake(): fast-path Ready & Disconnected, Timeout,
        //    poll Ready, poll Woken via pipe, bad wake_fd POLLNVAL.
        let (tx, waiter) = test_boot_waiter_pair().unwrap();
        tx.send(Ok(RecoveryOutcome {
            was_clean: true,
            recovered_regions: 0,
        }));
        assert!(matches!(
            waiter.wait_timeout_or_wake(Duration::from_millis(50), -1),
            BootWaitEvent::Ready(Ok(_))
        ));

        let (tx, waiter) = test_boot_waiter_pair().unwrap();
        drop(tx);
        assert!(matches!(
            waiter.wait_timeout_or_wake(Duration::from_millis(50), -1),
            BootWaitEvent::Ready(Err(_))
        ));

        let (_tx, waiter) = test_boot_waiter_pair().unwrap();
        assert!(matches!(
            waiter.wait_timeout_or_wake(Duration::from_millis(20), -1),
            BootWaitEvent::Timeout
        ));

        // Pipe wake_fd triggers Woken.
        let mut fds = [0i32; 2];
        assert_eq!(unsafe { libc::pipe2(fds.as_mut_ptr(), libc::O_CLOEXEC) }, 0);
        assert_eq!(
            unsafe { libc::write(fds[1], [1u8].as_ptr() as *const libc::c_void, 1) },
            1
        );
        assert!(matches!(
            waiter.wait_timeout_or_wake(Duration::from_secs(1), fds[0]),
            BootWaitEvent::Woken
        ));
        unsafe {
            libc::close(fds[0]);
            libc::close(fds[1]);
        }

        // Delayed sender wakes poll(2) on doorbell.
        let (tx, waiter) = test_boot_waiter_pair().unwrap();
        let bg = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(25));
            tx.send(Ok(RecoveryOutcome {
                was_clean: false,
                recovered_regions: 1,
            }));
        });
        assert!(matches!(
            waiter.wait_timeout_or_wake(Duration::from_secs(2), -1),
            BootWaitEvent::Ready(Ok(out)) if !out.was_clean
        ));
        bg.join().unwrap();

        // Closed/bad wake_fd returns Timeout rather than looping forever.
        let (_tx, waiter) = test_boot_waiter_pair().unwrap();
        assert!(matches!(
            waiter.wait_timeout_or_wake(Duration::from_millis(20), 9999),
            BootWaitEvent::Timeout
        ));
    }

    #[test]
    fn drive_boot_mirror_op_handles_host_eject_seqno_advance_and_fatal() {
        use crate::disk::member_format::generate_guid;
        use ferraid_core::config_store::ConfigMirror;
        use ferraid_core::meta::{
            ARRAY_META_FORMAT_VERSION, ConfigPlacement, DEFAULT_IO_ALIGN, MemberMeta, MemberState,
            PoolGuid, PoolName,
        };
        use ferraid_core::parity::{DataSlot, ParityKind};

        let dir = crate::test_support::tempdir();
        let d0_cfg = dir.path().join("d0_cfg.img");
        let h0_cfg = dir.path().join("h0_cfg.img");
        let h1_cfg = dir.path().join("h1_cfg.img");
        for p in [&d0_cfg, &h0_cfg, &h1_cfg] {
            crate::test_support::make_sparse(
                p,
                ferraid_core::format::config_page::CONFIG_MIN_BYTES,
            );
        }

        let reactor = UringReactor::new(16).unwrap();
        let exe = Rc::new(smol::LocalExecutor::new());
        let channel = Arc::new(DoorbellChannel::<CoordMsg>::new().unwrap());
        let mut doorbell_buf = Box::new(0u64);

        let array_guid = PoolGuid::try_from(generate_guid().unwrap()).unwrap();
        let d0_pu = PayloadPartUuid::try_from(generate_guid().unwrap()).unwrap();
        let p0_pu = PayloadPartUuid::try_from(generate_guid().unwrap()).unwrap();
        let d0_mu = ferraid_core::meta::MetaPartUuid::try_from(generate_guid().unwrap()).unwrap();
        let meta = ArrayMeta {
            format_version: ARRAY_META_FORMAT_VERSION,
            config_placement: ConfigPlacement::OnDisk,
            array_guid,
            array_name: PoolName::new("bootmir").unwrap(),
            region_size: 16384,
            io_align: DEFAULT_IO_ALIGN,
            members: vec![
                MemberMeta::new_data(
                    d0_pu,
                    DataSlot::new(0).unwrap(),
                    MemberState::Ok,
                    4096,
                    Some(d0_mu),
                ),
                MemberMeta::new_parity(p0_pu, ParityKind::P, MemberState::Ok, 4096, 0, None, None),
            ],
        };

        let open_u = |p: &std::path::Path| UringDev::open(p, reactor.clone()).unwrap();
        drive_to_completion_with_doorbell(
            &exe,
            &reactor,
            &channel,
            &mut doorbell_buf,
            ConfigMirror::format(
                vec![
                    (open_u(&d0_cfg), ReplicaId::Disk(d0_mu)),
                    (open_u(&h0_cfg), ReplicaId::Host(0)),
                    (open_u(&h1_cfg), ReplicaId::Host(1)),
                ],
                meta,
            ),
        )
        .unwrap()
        .unwrap();
        let d0_dev = open_u(&d0_cfg);
        let h0_dev = open_u(&h0_cfg);
        let h1_dev = open_u(&h1_cfg);
        let h0_tag = h0_cfg.clone();
        let h1_tag = h1_cfg.clone();
        let (mirror, _rep) = drive_to_completion_with_doorbell(
            &exe,
            &reactor,
            &channel,
            &mut doorbell_buf,
            async move {
                ConfigMirror::assemble_tagged(
                    vec![
                        (
                            d0_dev,
                            ReplicaId::Disk(d0_mu),
                            MirrorReplicaTag::Disk(d0_pu),
                        ),
                        (h0_dev, ReplicaId::Host(0), MirrorReplicaTag::Host(h0_tag)),
                        (h1_dev, ReplicaId::Host(1), MirrorReplicaTag::Host(h1_tag)),
                    ],
                    Some(&array_guid),
                )
                .await
            },
        )
        .unwrap()
        .unwrap();

        let dev_err = |index, id, errno, transient| {
            (
                Some(FailedReplica { index, id }),
                ConfigStoreError::Dev(ferraid_core::blockdev::DevError::Io { errno, transient }),
            )
        };

        // 0. Transient host error on Committed/Aborted keeps all replicas intact.
        let mut mirror = mirror;
        assert!(matches!(
            resolve_config_update_outcome(
                &mut mirror,
                "transient-committed",
                ConfigUpdateOutcome::Committed {
                    seqno: 1,
                    value: 11u32,
                    durable_replicas: 2,
                    failed: vec![dev_err(1, ReplicaId::Host(0), libc::EAGAIN, true)],
                },
                |_, _| panic!("transient error must not eject"),
            ),
            Ok(MirrorOutcomeAction::Committed {
                seqno: 1,
                value: 11
            })
        ));
        assert!(
            resolve_config_update_outcome::<UringDev, u32>(
                &mut mirror,
                "transient-aborted",
                ConfigUpdateOutcome::Aborted {
                    failed: vec![dev_err(1, ReplicaId::Host(0), libc::EAGAIN, true)],
                },
                |_, _| panic!("transient error must not eject"),
            )
            .is_err()
        );
        assert_eq!(mirror.total_replicas(), 3);

        // 1. Aborted with fatal host Dev error drops h0 and succeeds on retry.
        let mut degraded: Option<String> = None;
        let mut attempts = 0usize;
        let (mirror, val) = drive_boot_update(
            &exe,
            &reactor,
            &channel,
            &mut doorbell_buf,
            mirror,
            &mut degraded,
            "eject-test",
            move |m| {
                attempts += 1;
                let a = attempts;
                async move {
                    if a == 1 {
                        (
                            m,
                            ConfigUpdateOutcome::Aborted {
                                failed: vec![(
                                    Some(FailedReplica {
                                        index: 1,
                                        id: ReplicaId::Host(0),
                                    }),
                                    ConfigStoreError::Dev(ferraid_core::blockdev::DevError::Io {
                                        errno: libc::EIO,
                                        transient: false,
                                    }),
                                )],
                            },
                        )
                    } else {
                        (
                            m,
                            ConfigUpdateOutcome::Committed {
                                seqno: 2,
                                value: 42u32,
                                durable_replicas: 2,
                                failed: Vec::new(),
                            },
                        )
                    }
                }
            },
        )
        .unwrap();
        assert_eq!(val, 42);
        assert!(
            degraded
                .as_deref()
                .is_some_and(|s| s.contains(&h0_cfg.display().to_string()))
        );

        // 2. Committed with durable_replicas >= 1 and a failed host drops h1 without retrying.
        let mut degraded2: Option<String> = None;
        let (mirror, val) = drive_boot_update::<u32, _, _>(
            &exe,
            &reactor,
            &channel,
            &mut doorbell_buf,
            mirror,
            &mut degraded2,
            "committed-drop",
            move |mut m| async move {
                let seqno = m
                    .update(|doc| doc.array_name = PoolName::new("bootmir2").unwrap())
                    .await
                    .unwrap();
                (
                    m,
                    ConfigUpdateOutcome::Committed {
                        seqno,
                        value: 7,
                        durable_replicas: 1,
                        failed: vec![(
                            Some(FailedReplica {
                                index: 1,
                                id: ReplicaId::Host(1),
                            }),
                            ConfigStoreError::Dev(ferraid_core::blockdev::DevError::Io {
                                errno: libc::EIO,
                                transient: false,
                            }),
                        )],
                    },
                )
            },
        )
        .unwrap();
        assert_eq!(val, 7);
        assert!(
            degraded2
                .as_deref()
                .is_some_and(|s| s.contains(&h1_cfg.display().to_string()))
        );

        // 3. InDoubt (durable_replicas == 0) MUST fail boot fencing rather than returning Ok.
        let Err(err) = drive_boot_update::<u32, _, _>(
            &exe,
            &reactor,
            &channel,
            &mut doorbell_buf,
            mirror,
            &mut degraded,
            "in-doubt-op",
            |m| async move {
                (
                    m,
                    ConfigUpdateOutcome::InDoubt {
                        seqno: 3,
                        failed: vec![(
                            Some(FailedReplica {
                                index: 0,
                                id: ReplicaId::Disk(d0_mu),
                            }),
                            ConfigStoreError::Dev(ferraid_core::blockdev::DevError::Io {
                                errno: libc::EIO,
                                transient: false,
                            }),
                        )],
                    },
                )
            },
        ) else {
            panic!("expected InDoubt to return Err");
        };
        assert!(err.to_string().contains("in-doubt-op"));
        assert!(err.to_string().contains("zero durable replicas"));

        // 4. roll_forward fatal error bails cleanly with op_label.
        let d0_dev2 = open_u(&d0_cfg);
        let (mirror2, _) = drive_to_completion_with_doorbell(
            &exe,
            &reactor,
            &channel,
            &mut doorbell_buf,
            async move {
                ConfigMirror::assemble_tagged(
                    vec![(
                        d0_dev2,
                        ReplicaId::Disk(d0_mu),
                        MirrorReplicaTag::Disk(d0_pu),
                    )],
                    Some(&array_guid),
                )
                .await
            },
        )
        .unwrap()
        .unwrap();
        let Err(err) = drive_boot_roll_forward::<u32, _, _>(
            &exe,
            &reactor,
            &channel,
            &mut doorbell_buf,
            mirror2,
            &mut degraded,
            "fatal-op",
            |m| async move { (m, Err((None, ConfigStoreError::NoValidConfig))) },
        ) else {
            panic!("expected fatal-op error");
        };
        assert!(err.to_string().contains("fatal-op"));

        // 5. Aborted with fatal disk + transient host ejects only the dead disk and retries.
        let (d0_dev3, h0_dev3) = (open_u(&d0_cfg), open_u(&h0_cfg));
        let (mirror3, _) = drive_to_completion_with_doorbell(
            &exe,
            &reactor,
            &channel,
            &mut doorbell_buf,
            async move {
                ConfigMirror::assemble_tagged(
                    vec![
                        (
                            d0_dev3,
                            ReplicaId::Disk(d0_mu),
                            MirrorReplicaTag::Disk(d0_pu),
                        ),
                        (h0_dev3, ReplicaId::Host(0), MirrorReplicaTag::Host(h0_cfg)),
                    ],
                    Some(&array_guid),
                )
                .await
            },
        )
        .unwrap()
        .unwrap();
        let mut degraded3: Option<String> = None;
        let mut disk_attempts = 0usize;
        let (mirror3, val3) = drive_boot_update::<u32, _, _>(
            &exe,
            &reactor,
            &channel,
            &mut doorbell_buf,
            mirror3,
            &mut degraded3,
            "disk-eject-aborted",
            move |m| {
                disk_attempts += 1;
                let a = disk_attempts;
                async move {
                    let out = if a == 1 {
                        ConfigUpdateOutcome::Aborted {
                            failed: vec![
                                dev_err(0, ReplicaId::Disk(d0_mu), libc::EIO, false),
                                dev_err(1, ReplicaId::Host(0), libc::EAGAIN, true),
                            ],
                        }
                    } else {
                        ConfigUpdateOutcome::Committed {
                            seqno: 3,
                            value: 99,
                            durable_replicas: 1,
                            failed: Vec::new(),
                        }
                    };
                    (m, out)
                }
            },
        )
        .unwrap();
        assert_eq!(val3, 99);
        assert!(degraded3.is_none());
        assert_eq!((mirror3.total_replicas(), mirror3.host_count()), (1, 1));
        reactor.cancel_and_drain();
    }

    #[test]
    fn resolve_boot_checkpoints_handles_missing_mismatch_invalid_clean_pause_clear_and_sync_parity()
    {
        use crate::disk::checkpoints::{checkpoints_path, read_checkpoints, write_checkpoints};
        use crate::disk::member_format::generate_guid;
        use ferraid_core::checkpoints::{TaskCheckpoint, TaskCheckpoints, TaskKind};
        use ferraid_core::meta::{
            ARRAY_META_FORMAT_VERSION, ConfigPlacement, DEFAULT_IO_ALIGN, MemberMeta, MemberState,
            PoolGuid, PoolName,
        };
        use ferraid_core::parity::{DataSlot, ParityKind};

        let dir = crate::test_support::tempdir();
        let intent_dir = dir.path().join("intents");
        let array_guid = PoolGuid::try_from(generate_guid().unwrap()).unwrap();
        let other_guid = PoolGuid::try_from(generate_guid().unwrap()).unwrap();
        let d0_pu = PayloadPartUuid::try_from(generate_guid().unwrap()).unwrap();
        let sp_pu = PayloadPartUuid::try_from(generate_guid().unwrap()).unwrap();
        let p0_pu = PayloadPartUuid::try_from(generate_guid().unwrap()).unwrap();
        let meta = ArrayMeta {
            format_version: ARRAY_META_FORMAT_VERSION,
            config_placement: ConfigPlacement::Host,
            array_guid,
            array_name: PoolName::new("respool").unwrap(),
            region_size: 16384,
            io_align: DEFAULT_IO_ALIGN,
            members: vec![
                MemberMeta::new_data(
                    d0_pu,
                    DataSlot::new(0).unwrap(),
                    MemberState::Ok,
                    4096,
                    None,
                ),
                MemberMeta::new_parity(p0_pu, ParityKind::P, MemberState::Ok, 4096, 0, None, None),
            ],
        };
        let cp_path = checkpoints_path(&intent_dir, &array_guid.to_hex());

        // 1. No checkpoints.state -> Ok((None, [], [])).
        let (rb, cl, sp) = resolve_boot_checkpoints(
            &intent_dir,
            &meta,
            None,
            16384,
            4096,
            65536,
            65536,
            &[],
            &[],
            &[],
            &[],
            &[],
            &[],
        )
        .unwrap();
        assert!(rb.is_none() && cl.is_empty() && sp.is_empty());

        // 2. Mismatched array_guid -> unlinks checkpoints.state.
        let mut entry = TaskCheckpoint {
            task_kind: TaskKind::RebuildData,
            clean_pause: false,
            phase: 0,
            old_part_uuid: d0_pu,
            new_part_uuid: sp_pu,
            new_meta_part_uuid: None,
            new_intent_part_uuid: None,
            cursor_bytes: 0,
            parity_epoch: 0,
        };
        write_checkpoints(
            &cp_path,
            &TaskCheckpoints::single(other_guid, entry.clone()),
        )
        .unwrap();
        assert!(
            resolve_boot_checkpoints(
                &intent_dir,
                &meta,
                None,
                16384,
                4096,
                65536,
                65536,
                &[],
                &[],
                &[],
                &[],
                &[],
                &[],
            )
            .unwrap()
            .0
            .is_none()
        );
        assert!(
            read_checkpoints(&cp_path)
                .unwrap()
                .is_none_or(|c| c.entries.is_empty())
        );

        // 3. Missing old_part_uuid -> clears checkpoints.state entries.
        entry.old_part_uuid = PayloadPartUuid::try_from(generate_guid().unwrap()).unwrap();
        write_checkpoints(
            &cp_path,
            &TaskCheckpoints::single(array_guid, entry.clone()),
        )
        .unwrap();
        assert!(
            resolve_boot_checkpoints(
                &intent_dir,
                &meta,
                None,
                16384,
                4096,
                65536,
                65536,
                &[],
                &[],
                &[],
                &[],
                &[],
                &[],
            )
            .unwrap()
            .0
            .is_none()
        );
        assert!(
            read_checkpoints(&cp_path)
                .unwrap()
                .is_none_or(|c| c.entries.is_empty())
        );

        // 4. Target member is Ok (Invalid) -> clears checkpoints.state entries.
        entry.old_part_uuid = d0_pu;
        write_checkpoints(
            &cp_path,
            &TaskCheckpoints::single(array_guid, entry.clone()),
        )
        .unwrap();
        assert!(
            resolve_boot_checkpoints(
                &intent_dir,
                &meta,
                None,
                16384,
                4096,
                65536,
                65536,
                &[],
                &[],
                &[],
                &[],
                &[],
                &[],
            )
            .unwrap()
            .0
            .is_none()
        );
        assert!(
            read_checkpoints(&cp_path)
                .unwrap()
                .is_none_or(|c| c.entries.is_empty())
        );

        // 5. Failed target with missing spare candidate + clean_pause == true ->
        //    retains checkpoints.state AND flips clean_pause = false on disk!
        let mut failed_meta = meta.clone();
        failed_meta.members[0].state = MemberState::Failed;
        entry.clean_pause = true;
        write_checkpoints(
            &cp_path,
            &TaskCheckpoints::single(array_guid, entry.clone()),
        )
        .unwrap();
        assert!(
            resolve_boot_checkpoints(
                &intent_dir,
                &failed_meta,
                None,
                16384,
                4096,
                65536,
                65536,
                &[],
                &[],
                &[],
                &[],
                &[],
                &[],
            )
            .unwrap()
            .0
            .is_none()
        );
        let reloaded = read_checkpoints(&cp_path)
            .unwrap()
            .expect("missing spare must keep checkpoints.state");
        assert!(
            !reloaded.entries[0].clean_pause,
            "R/W boot must flip clean_pause = false on disk before guest I/O"
        );

        // 6. self_replace (new_part_uuid == old_part_uuid) matches the already-opened
        //    Failed member in `data`/`parity` (not `resume_candidates`), setting self_replace=true.
        let mut self_entry = TaskCheckpoint {
            task_kind: TaskKind::RebuildData,
            clean_pause: false,
            phase: 0,
            old_part_uuid: d0_pu,
            new_part_uuid: d0_pu,
            new_meta_part_uuid: None,
            new_intent_part_uuid: None,
            cursor_bytes: 8192,
            parity_epoch: 0,
        };
        write_checkpoints(
            &cp_path,
            &TaskCheckpoints::single(array_guid, self_entry.clone()),
        )
        .unwrap();
        let self_path = dir.path().join("d0.img");
        crate::test_support::make_sparse(&self_path, 4096);
        let reactor = UringReactor::new(4).unwrap();
        let self_dev = UringDev::open(&self_path, reactor.clone()).unwrap();
        let self_member = MemberDisk {
            member: failed_meta.members[0].clone(),
            path: self_path.clone(),
            dev: Some(self_dev),
            meta_dev: None,
            intent_part: None,
            payload_len: 4096,
            absent_ok: false,
        };
        let self_vspec = VdevSpec {
            dref: DiskRef::Data(0),
            label: "data-0".into(),
            guid: d0_pu.as_guid(),
            size_bytes: 4096,
            io_align: 4096,
            expose_at_boot: true,
        };
        let self_plan_no_witness = resolve_boot_checkpoints(
            &intent_dir,
            &failed_meta,
            None,
            16384,
            4096,
            65536,
            65536,
            &[],
            std::slice::from_ref(&self_member),
            std::slice::from_ref(&self_vspec),
            &[false],
            &[],
            &[],
        )
        .unwrap()
        .0
        .expect("self_replace checkpoint with matching member disk must resume");
        assert!(self_plan_no_witness.self_replace);
        assert_eq!(self_plan_no_witness.old_guid, d0_pu.as_guid());
        assert_eq!(
            self_plan_no_witness.cursor_bytes, 0,
            "unclean data rebuild without boot_dirty_regions witness must RestartFromZero"
        );
        assert!(self_plan_no_witness.recompute_regions.is_empty());
        assert_eq!(self_plan_no_witness.spare_path, self_path);
        assert_eq!(
            read_checkpoints(&cp_path).unwrap().unwrap().entries[0].cursor_bytes,
            0,
            "RestartFromZero without witness must atomically rewind cursor_bytes to 0 on disk"
        );

        // Restore cursor_bytes = 8192 before exercising witness-present resume paths.
        write_checkpoints(
            &cp_path,
            &TaskCheckpoints::single(array_guid, self_entry.clone()),
        )
        .unwrap();

        let self_plan_dirty = resolve_boot_checkpoints(
            &intent_dir,
            &failed_meta,
            Some(&[0, 1]),
            16384,
            4096,
            65536,
            65536,
            &[],
            std::slice::from_ref(&self_member),
            std::slice::from_ref(&self_vspec),
            &[false],
            &[],
            &[],
        )
        .unwrap()
        .0
        .expect("self_replace checkpoint with dirty witness must recompute then resume");
        assert!(self_plan_dirty.self_replace);
        assert_eq!(self_plan_dirty.cursor_bytes, 8192);
        assert_eq!(self_plan_dirty.recompute_regions, vec![0]);

        let self_plan_clean = resolve_boot_checkpoints(
            &intent_dir,
            &failed_meta,
            Some(&[]),
            16384,
            4096,
            65536,
            65536,
            &[],
            &[self_member],
            &[self_vspec],
            &[false],
            &[],
            &[],
        )
        .unwrap()
        .0
        .expect("self_replace checkpoint with empty dirty witness must resume at cursor");
        assert!(self_plan_clean.self_replace);
        assert_eq!(self_plan_clean.cursor_bytes, 8192);
        assert!(self_plan_clean.recompute_regions.is_empty());

        // self_replace without the device present retains checkpoints.state.
        self_entry.cursor_bytes = 12288;
        write_checkpoints(&cp_path, &TaskCheckpoints::single(array_guid, self_entry)).unwrap();
        assert!(
            resolve_boot_checkpoints(
                &intent_dir,
                &failed_meta,
                None,
                16384,
                4096,
                65536,
                65536,
                &[],
                &[],
                &[],
                &[],
                &[],
                &[],
            )
            .unwrap()
            .0
            .is_none()
        );
        assert!(
            cp_path.exists(),
            "missing self_replace disk must keep checkpoints.state"
        );

        // 7. SyncParity entry with clean_pause == true resumes at cursor AND
        //    clears clean_pause = false on disk; missing checkpoint falls back to 0.
        let q_pu = PayloadPartUuid::try_from(generate_guid().unwrap()).unwrap();
        let mut sync_meta = meta.clone();
        sync_meta.members.push(MemberMeta::new_parity(
            q_pu,
            ParityKind::Q,
            MemberState::Syncing,
            65536,
            0,
            None,
            None,
        ));
        let q_path = dir.path().join("q.img");
        crate::test_support::make_sparse(&q_path, 65536);
        let q_dev = UringDev::open(&q_path, reactor.clone()).unwrap();
        let p0_path = dir.path().join("p0.img");
        crate::test_support::make_sparse(&p0_path, 65536);
        let p0_dev = UringDev::open(&p0_path, reactor).unwrap();
        let parity_disks = vec![
            MemberDisk {
                member: sync_meta.members[1].clone(),
                path: p0_path,
                dev: Some(p0_dev),
                meta_dev: None,
                intent_part: None,
                payload_len: 65536,
                absent_ok: false,
            },
            MemberDisk {
                member: sync_meta.members[2].clone(),
                path: q_path,
                dev: Some(q_dev),
                meta_dev: None,
                intent_part: None,
                payload_len: 65536,
                absent_ok: false,
            },
        ];
        let sync_entry = TaskCheckpoint {
            task_kind: TaskKind::SyncParity,
            clean_pause: true,
            phase: 0,
            old_part_uuid: q_pu,
            new_part_uuid: q_pu,
            new_meta_part_uuid: None,
            new_intent_part_uuid: None,
            cursor_bytes: 32768,
            parity_epoch: 0,
        };
        write_checkpoints(&cp_path, &TaskCheckpoints::single(array_guid, sync_entry)).unwrap();
        let (_, _, plans) = resolve_boot_checkpoints(
            &intent_dir,
            &sync_meta,
            Some(&[0, 1]),
            16384,
            4096,
            65536,
            65536,
            &[],
            &[],
            &[],
            &[],
            &parity_disks,
            &[false, true],
        )
        .unwrap();
        assert_eq!(plans.len(), 1);
        assert_eq!(plans[0].parity_idx, 1);
        assert_eq!(plans[0].start_bytes, 32768);
        assert!(plans[0].recompute_regions.is_empty());
        let after = read_checkpoints(&cp_path).unwrap().unwrap();
        assert!(
            !after.entries[0].clean_pause,
            "SyncParity clean_pause must be flipped false on R/W boot"
        );

        // RestartFromZero (parity_epoch mismatch) MUST atomically rewind
        // `cursor_bytes = 0`, `clean_pause = false`, and update `parity_epoch`
        // on disk strictly before boot recovery / guest I/O.
        let stale_epoch_entry = TaskCheckpoint {
            task_kind: TaskKind::SyncParity,
            clean_pause: true,
            phase: 0,
            old_part_uuid: q_pu,
            new_part_uuid: q_pu,
            new_meta_part_uuid: None,
            new_intent_part_uuid: None,
            cursor_bytes: 32768,
            parity_epoch: 99,
        };
        write_checkpoints(
            &cp_path,
            &TaskCheckpoints::single(array_guid, stale_epoch_entry),
        )
        .unwrap();
        let (_, _, reset_plans) = resolve_boot_checkpoints(
            &intent_dir,
            &sync_meta,
            Some(&[0, 1]),
            16384,
            4096,
            65536,
            65536,
            &[],
            &[],
            &[],
            &[],
            &parity_disks,
            &[false, true],
        )
        .unwrap();
        assert_eq!(reset_plans.len(), 1);
        assert_eq!(reset_plans[0].start_bytes, 0);
        let rewound = read_checkpoints(&cp_path).unwrap().unwrap();
        assert_eq!(rewound.entries.len(), 1);
        assert_eq!(
            rewound.entries[0].cursor_bytes, 0,
            "RestartFromZero must rewind stale cursor_bytes to 0 on disk"
        );
        assert!(
            !rewound.entries[0].clean_pause,
            "RestartFromZero must clear clean_pause on disk"
        );
        assert_eq!(
            rewound.entries[0].parity_epoch, 0,
            "RestartFromZero must update persisted parity_epoch on disk"
        );

        // Missing/corrupt checkpoints.state falls back safely to start_bytes = 0.
        std::fs::write(&cp_path, b"corrupt-bytes").unwrap();
        let (_, _, fallback_plans) = resolve_boot_checkpoints(
            &intent_dir,
            &sync_meta,
            Some(&[0, 1]),
            16384,
            4096,
            65536,
            65536,
            &[],
            &[],
            &[],
            &[],
            &parity_disks,
            &[false, true],
        )
        .unwrap();
        assert_eq!(fallback_plans.len(), 1);
        assert_eq!(fallback_plans[0].start_bytes, 0);
    }

    #[test]
    fn resolve_rebuild_checkpoint_opts_precedence_and_validation() {
        let g = 1 << 20;
        // Explicit overrides env and clamps to min.
        assert_eq!(
            resolve_u64_opt_with_env(
                Some(2 << 20),
                FERRAID_REBUILD_CHECKPOINT_BYTES_ENV,
                Some("8388608".into()),
                DEFAULT_REBUILD_CHECKPOINT_BYTES,
                g,
            ),
            2 << 20
        );
        assert_eq!(
            resolve_u64_opt_with_env(
                Some(0),
                FERRAID_REBUILD_CHECKPOINT_BYTES_ENV,
                Some("8388608".into()),
                DEFAULT_REBUILD_CHECKPOINT_BYTES,
                g,
            ),
            g
        );
        // Env applies when explicit is None (with whitespace trimming and min clamp).
        assert_eq!(
            resolve_u64_opt_with_env(
                None,
                FERRAID_REBUILD_CHECKPOINT_BYTES_ENV,
                Some(" 4194304 \n".into()),
                DEFAULT_REBUILD_CHECKPOINT_BYTES,
                g,
            ),
            4 << 20
        );
        assert_eq!(
            resolve_u64_opt_with_env(
                None,
                FERRAID_REBUILD_CHECKPOINT_INTERVAL_SECS_ENV,
                Some("0".into()),
                DEFAULT_REBUILD_CHECKPOINT_INTERVAL_SECS,
                1,
            ),
            1
        );
        // Invalid or missing env falls back to default.
        assert_eq!(
            resolve_u64_opt_with_env(
                None,
                FERRAID_REBUILD_CHECKPOINT_BYTES_ENV,
                Some("not-a-number".into()),
                DEFAULT_REBUILD_CHECKPOINT_BYTES,
                g,
            ),
            DEFAULT_REBUILD_CHECKPOINT_BYTES
        );
        assert_eq!(
            resolve_u64_opt_with_env(
                None,
                FERRAID_REBUILD_CHECKPOINT_INTERVAL_SECS_ENV,
                None,
                DEFAULT_REBUILD_CHECKPOINT_INTERVAL_SECS,
                1,
            ),
            DEFAULT_REBUILD_CHECKPOINT_INTERVAL_SECS
        );
    }

    #[test]
    fn boot_roll_forward_drops_failed_host_replica_while_disk_replica_survives() {
        use crate::coordinator::mailbox::{CoordMsg, DoorbellChannel};
        use crate::disk::host_config::create_or_ensure_config_img;
        use crate::disk::member_format::generate_guid;
        use ferraid_core::config_store::{
            ConfigMirror, ConfigStoreError, FailedReplica, ReplicaId,
        };
        use ferraid_core::file_dev::FileDev;
        use ferraid_core::meta::{
            ARRAY_META_FORMAT_VERSION, ConfigPlacement, DEFAULT_IO_ALIGN, MemberMeta, MemberState,
            MetaPartUuid, PayloadPartUuid, PoolGuid, PoolName,
        };
        use ferraid_core::parity::{DataSlot, ParityKind};
        use std::sync::Arc;

        let dir = crate::test_support::tempdir();
        let d0_cfg = dir.path().join("d0_rf.img");
        let h0_cfg = dir.path().join("h0_rf.img");
        create_or_ensure_config_img(&d0_cfg).unwrap();
        create_or_ensure_config_img(&h0_cfg).unwrap();

        let array_guid = PoolGuid::try_from(generate_guid().unwrap()).unwrap();
        let d0_pu = PayloadPartUuid::try_from(generate_guid().unwrap()).unwrap();
        let d0_mu = MetaPartUuid::try_from(generate_guid().unwrap()).unwrap();
        let p0_pu = PayloadPartUuid::try_from(generate_guid().unwrap()).unwrap();
        let p0_mu = MetaPartUuid::try_from(generate_guid().unwrap()).unwrap();
        let meta = ArrayMeta {
            format_version: ARRAY_META_FORMAT_VERSION,
            config_placement: ConfigPlacement::OnDisk,
            array_guid,
            array_name: PoolName::new("rfdrop").unwrap(),
            region_size: 64 << 10,
            io_align: DEFAULT_IO_ALIGN,
            members: vec![
                MemberMeta::new_data(
                    d0_pu,
                    DataSlot::new(0).unwrap(),
                    MemberState::Ok,
                    1 << 20,
                    Some(d0_mu),
                ),
                MemberMeta::new_parity(
                    p0_pu,
                    ParityKind::P,
                    MemberState::Ok,
                    1 << 20,
                    0,
                    Some(p0_mu),
                    None,
                ),
            ],
        };
        smol::block_on(ConfigMirror::format(
            vec![
                (
                    FileDev::open_locked(&d0_cfg).unwrap(),
                    ReplicaId::Disk(d0_mu),
                ),
                (FileDev::open_locked(&h0_cfg).unwrap(), ReplicaId::Host(0)),
            ],
            meta,
        ))
        .unwrap();

        let reactor = UringReactor::new(64).unwrap();
        let exe = Rc::new(smol::LocalExecutor::new());
        let channel = Arc::new(DoorbellChannel::<CoordMsg>::new().unwrap());
        let mut doorbell_buf = Box::new(0u64);
        reactor
            .arm_doorbell(
                channel.eventfd_raw(),
                &mut *doorbell_buf as *mut u64 as *mut u8,
            )
            .unwrap();

        let d0_dev = UringDev::open(&d0_cfg, reactor.clone()).unwrap();
        let h0_dev = UringDev::open(&h0_cfg, reactor.clone()).unwrap();
        let h0_tag_path = h0_cfg.clone();
        let (mirror, _) = drive_to_completion_with_doorbell(
            &exe,
            &reactor,
            &channel,
            &mut doorbell_buf,
            async move {
                ConfigMirror::assemble_tagged(
                    vec![
                        (
                            d0_dev,
                            ReplicaId::Disk(d0_mu),
                            MirrorReplicaTag::Disk(d0_pu),
                        ),
                        (
                            h0_dev,
                            ReplicaId::Host(0),
                            MirrorReplicaTag::Host(h0_tag_path),
                        ),
                    ],
                    Some(&array_guid),
                )
                .await
            },
        )
        .unwrap()
        .unwrap();
        assert_eq!(mirror.total_replicas(), 2);

        let mut degraded: Option<String> = None;
        let mut attempts = 0usize;
        let (mirror, val) = drive_boot_roll_forward::<u32, _, _>(
            &exe,
            &reactor,
            &channel,
            &mut doorbell_buf,
            mirror,
            &mut degraded,
            "roll forward config",
            move |m| {
                attempts += 1;
                let a = attempts;
                async move {
                    if a == 1 {
                        (
                            m,
                            Err((
                                Some(FailedReplica {
                                    index: 1,
                                    id: ReplicaId::Host(0),
                                }),
                                ConfigStoreError::Dev(ferraid_core::blockdev::DevError::Io {
                                    errno: libc::EIO,
                                    transient: false,
                                }),
                            )),
                        )
                    } else {
                        (m, Ok(123))
                    }
                }
            },
        )
        .unwrap();

        assert_eq!(val, 123);
        assert_eq!(mirror.total_replicas(), 1);
        assert_eq!(mirror.host_count(), 0);
        assert!(
            degraded
                .as_deref()
                .is_some_and(|s| s.contains(&h0_cfg.display().to_string())),
            "expected degraded host path in {degraded:?}"
        );
        reactor.cancel_and_drain();
    }
}
