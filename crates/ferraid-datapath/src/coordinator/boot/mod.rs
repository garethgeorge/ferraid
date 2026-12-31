//! One-shot boot/assembly: turns member device paths into a live `ArrayCore`
//! wrapped in `MeteredUringDev`s plus coordinator-owned config, intent, and
//! lock-free atomic telemetry state, run once on the coordinator thread before
//! the service loop starts.

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::rc::Rc;
use std::sync::{Arc, mpsc};
use std::time::Duration;

use anyhow::Result;
use ferraid_core::array::ClearPhase;
use ferraid_core::disk_ref::DiskRef;
use ferraid_core::meta::{ArrayMeta, Guid, IntentPartUuid, MetaPartUuid, PayloadPartUuid};
use ferraid_proto::status::LastSweepSummary;

use super::config::ConfigManager;
use super::mailbox::{
    CoordHandle, CoordMsg, DoorbellChannel, EventfdDoorbell, LateAttachReceiver, wake_doorbell,
};
use super::peek::PeekHandle;
use super::replace::ReplaceParams;
use super::{BootContext, Core, MemberRuntime};
use crate::disk::assemble::OpenPoolOptions;
use crate::disk::probe::ScanConfig;
use crate::io::metered_dev::AtomicDiskTelemetry;
use crate::io::uring_dev::{UringDev, UringReactor};

mod assemble;
mod intents;
#[cfg(test)]
mod tests;

pub(super) use assemble::assemble_core;
pub(super) use intents::{IntentOpenMode, open_or_format_intent_dev};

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

/// Present `MemberState::Syncing` parity target scheduled for background
/// single-pass parallel `SyncParity` after boot recovery completes.
#[derive(Clone)]
pub(super) struct SyncParityTargetPlan {
    pub(super) parity_idx: usize,
    pub(super) label: String,
    pub(super) part_uuid: PayloadPartUuid,
    pub(super) meta_part_uuid: Option<MetaPartUuid>,
    pub(super) meta_dev: Option<UringDev>,
    pub(super) intent_part_uuid: Option<IntentPartUuid>,
    pub(super) parity_epoch: u64,
    pub(super) start_bytes: u64,
    pub(super) recompute_regions: Vec<u64>,
}

impl SyncParityTargetPlan {
    pub(super) const fn dref(&self) -> DiskRef {
        DiskRef::Parity(self.parity_idx as u32)
    }
}

/// Present `MemberState::Clearing` data target scheduled for background
/// parallel online `Clear` after boot recovery completes.
#[derive(Clone)]
pub(super) struct ClearTargetPlan {
    pub(super) data_idx: usize,
    pub(super) label: String,
    pub(super) part_uuid: PayloadPartUuid,
    pub(super) meta_part_uuid: Option<MetaPartUuid>,
    pub(super) meta_dev: Option<UringDev>,
    pub(super) start_phase: ClearPhase,
    pub(super) start_cursor_bytes: u64,
}

impl ClearTargetPlan {
    pub(super) const fn dref(&self) -> DiskRef {
        DiskRef::Data(self.data_idx as u32)
    }
}

pub(super) struct BootAssembly {
    pub(super) core: Rc<Core>,
    pub(super) config: Rc<ConfigManager>,
    pub(super) members: BTreeMap<Guid, MemberRuntime>,
    pub(super) boot_ctx: BootContext,
    pub(super) info: AssembledInfo,
    pub(super) dev_telemetry: Rc<RefCell<BTreeMap<DiskRef, Arc<AtomicDiskTelemetry>>>>,
    pub(super) resume_rebuild: Option<ReplaceParams>,
    pub(super) clear_data_plans: Vec<ClearTargetPlan>,
    pub(super) sync_parity_plans: Vec<SyncParityTargetPlan>,
    pub(super) last_sweep: Option<LastSweepSummary>,
}

/// Bundles the coordinator executor, `io_uring` reactor, and armed doorbell
/// buffer needed to drive async futures to completion during one-shot boot.
pub(super) struct BootDriver<'a> {
    pub(super) exe: &'a Rc<smol::LocalExecutor<'static>>,
    pub(super) reactor: &'a UringReactor,
    pub(super) channel: &'a Arc<DoorbellChannel<CoordMsg>>,
    pub(super) doorbell_buf: &'a mut Box<u64>,
}

impl BootDriver<'_> {
    pub(super) fn drive<T: 'static>(
        &mut self,
        fut: impl std::future::Future<Output = T> + 'static,
    ) -> Result<T> {
        drive_to_completion_with_doorbell(
            self.exe,
            self.reactor,
            self.channel,
            self.doorbell_buf,
            fut,
        )
    }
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
