//! The ublk array shell: one pass-through-style ublk device per data disk,
//! all IO forwarded to the coordinator.
//!
//! Each vdev's queue thread runs the proven libublk pattern (per-tag smol
//! tasks + `wait_and_handle_io_events`) with:
//! - lock-free end-to-end guest request latency recording into
//!   [`AtomicIoClassHist`] (Read/Write/Flush);
//! - `UBLK_F_USER_RECOVERY | UBLK_F_USER_RECOVERY_REISSUE` attach (with
//!   automatic fallback on older kernels, surfacing `user_recovery_unavailable`);
//! - `attach_or_recover_vdevs` seamlessly reattaching `UBLK_S_DEV_QUIESCED`
//!   devices from `ublk.json` STRICTLY AFTER dirty-region recovery finishes,
//!   or cleaning up stale/partial quiesced devices and falling back to fresh
//!   creation.

use std::cell::{Cell, RefCell};
#[cfg(any(test, feature = "test-utils"))]
use std::collections::BTreeMap;
use std::collections::BTreeSet;
use std::future::Future;
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::rc::Rc;
use std::sync::Arc;
#[cfg(any(test, feature = "test-utils"))]
use std::sync::Mutex;
use std::task::{Context as TaskContext, Poll, Waker};
use std::thread::JoinHandle;
use std::time::Instant;

use anyhow::{Context, Result};
use ferraid_core::array::OpKind;
use ferraid_core::blockdev::{PooledBuf, ScratchPool};
use ferraid_core::meta::ArrayMeta;
use ferraid_proto::rpc::{EventKind, Severity, StopPhaseKind};
use ferraid_proto::status::{CompletedJob, JobOutcome, OpProgress};
use io_uring::{opcode, types};
use libublk::ctrl::UblkCtrl;
use libublk::io::{UblkDev, UblkQueue};
use libublk::uring_async::ublk_submit_sqe_async;

use crate::coordinator::{
    self, AttachedVdevBinding, CoordHandle, CoordMsg, IoReply, QueueBridge, VdevOp,
};
use crate::disk::pool_lock::{
    RUNTIME_FILES_LOCK, UBLK_TABLE_SCHEMA_VERSION, UblkDeviceEntry, UblkRecoveryTable,
    ensure_member_symlink, read_ublk_table, remove_pool_symlinks, remove_ublk_table,
    write_ublk_table,
};
use crate::io::metered_dev::AtomicIoClassHist;

/// Queue-thread-local completion router: per-tag parked wakers + results.
struct ReplyRouter {
    results: RefCell<Vec<Option<IoReply>>>,
    wakers: RefCell<Vec<Option<Waker>>>,
    pump_failed: Cell<bool>,
}

impl ReplyRouter {
    fn new(depth: usize) -> Rc<Self> {
        Rc::new(Self {
            results: RefCell::new((0..depth).map(|_| None).collect()),
            wakers: RefCell::new((0..depth).map(|_| None).collect()),
            pump_failed: Cell::new(false),
        })
    }

    fn is_failed(&self) -> bool {
        self.pump_failed.get()
    }

    fn deliver(&self, reply: IoReply) {
        let tag = reply.tag as usize;
        self.results.borrow_mut()[tag] = Some(reply);
        let waker = self.wakers.borrow_mut()[tag].take();
        if let Some(w) = waker {
            w.wake();
        }
    }

    /// Mark the completion pump permanently dead and wake every parked tag
    /// without an already-delivered reply using `errno` (typically `-EIO`).
    fn fail_parked(&self, errno: i32) {
        self.pump_failed.set(true);
        let mut to_wake = Vec::new();
        {
            let mut results = self.results.borrow_mut();
            let mut wakers = self.wakers.borrow_mut();
            for (tag, (res_slot, waker_slot)) in
                results.iter_mut().zip(wakers.iter_mut()).enumerate()
            {
                if let Some(w) = waker_slot.take() {
                    if res_slot.is_none() {
                        *res_slot = Some(IoReply {
                            tag: tag as u16,
                            result: errno,
                            data: None,
                        });
                    }
                    to_wake.push(w);
                }
            }
        }
        for w in to_wake {
            w.wake();
        }
    }
}

struct TagReply<'a> {
    router: &'a ReplyRouter,
    tag: u16,
}

impl Future for TagReply<'_> {
    type Output = IoReply;

    fn poll(self: Pin<&mut Self>, cx: &mut TaskContext<'_>) -> Poll<IoReply> {
        if let Some(r) = self.router.results.borrow_mut()[self.tag as usize].take() {
            return Poll::Ready(r);
        }
        if self.router.pump_failed.get() {
            return Poll::Ready(IoReply {
                tag: self.tag,
                result: -libc::EIO,
                data: None,
            });
        }
        self.router.wakers.borrow_mut()[self.tag as usize] = Some(cx.waker().clone());
        Poll::Pending
    }
}

struct VdQueueHandler {
    vdev: usize,
    read_only: bool,
    coord: CoordHandle,
    bridge: Arc<QueueBridge>,
    router: Rc<ReplyRouter>,
    pool: Rc<RefCell<ScratchPool>>,
    guest_telemetry: Arc<AtomicIoClassHist>,
}

impl super::UblkIoHandler for VdQueueHandler {
    fn spawn_aux<'dev>(&self, exe: &smol::LocalExecutor<'dev>) {
        exe.spawn(vd_pump_task(self.bridge.clone(), self.router.clone()))
            .detach();
    }

    async fn handle_io(&self, q: &UblkQueue<'_>, tag: u16, io_buf: &mut [u8]) -> i32 {
        let iod = q.get_iod(tag);
        let t0 = Instant::now();
        let op = iod.op_flags & 0xff;
        let off = iod.start_sector << 9;
        let bytes = iod.nr_sectors << 9;

        if self.read_only
            && matches!(
                op,
                libublk::sys::UBLK_IO_OP_WRITE
                    | libublk::sys::UBLK_IO_OP_DISCARD
                    | libublk::sys::UBLK_IO_OP_WRITE_ZEROES
            )
        {
            return -libc::EROFS;
        }

        if self.router.is_failed() {
            return -libc::EIO;
        }

        let vop = if bytes as usize > io_buf.len() {
            log::warn!(
                "ublk op {op} len {} exceeds max_io_buf_bytes {}",
                bytes,
                io_buf.len()
            );
            None
        } else {
            match op {
                libublk::sys::UBLK_IO_OP_READ => {
                    let pooled = ScratchPool::take_pooled(&self.pool, bytes as usize);
                    Some(VdevOp::Read {
                        off,
                        buf: pooled.into_inner(),
                    })
                }
                libublk::sys::UBLK_IO_OP_WRITE => {
                    let mut pooled = ScratchPool::take_pooled(&self.pool, bytes as usize);
                    pooled
                        .as_mut_slice()
                        .copy_from_slice(&io_buf[..bytes as usize]);
                    Some(VdevOp::Write {
                        off,
                        data: pooled.into_inner(),
                    })
                }
                libublk::sys::UBLK_IO_OP_FLUSH => Some(VdevOp::Flush),
                _ => None,
            }
        };

        match vop {
            None => {
                log::warn!("unsupported ublk op: {op}");
                -libc::EINVAL
            }
            Some(vop) => {
                let is_read = matches!(vop, VdevOp::Read { .. });
                self.coord.send(CoordMsg::Io {
                    vdev: self.vdev,
                    tag,
                    op: vop,
                    reply: self.bridge.clone(),
                });
                let reply = TagReply {
                    router: &self.router,
                    tag,
                }
                .await;
                if let Some(data) = reply.data {
                    // Guard guarantees immediate ScratchPool recycling on BOTH
                    // READ and WRITE and across BOTH success and error replies.
                    let returned = PooledBuf::from_buf(&self.pool, data);
                    if is_read && reply.result > 0 {
                        let copy_len = (reply.result as usize)
                            .min(io_buf.len())
                            .min(returned.as_slice().len());
                        io_buf[..copy_len].copy_from_slice(&returned.as_slice()[..copy_len]);
                    }
                }
                let elapsed_us = t0.elapsed().as_micros() as u64;
                match op {
                    libublk::sys::UBLK_IO_OP_READ => {
                        self.guest_telemetry.record_read_us(elapsed_us)
                    }
                    libublk::sys::UBLK_IO_OP_WRITE => {
                        self.guest_telemetry.record_write_us(elapsed_us)
                    }
                    libublk::sys::UBLK_IO_OP_FLUSH => {
                        self.guest_telemetry.record_flush_us(elapsed_us)
                    }
                    _ => {}
                }
                reply.result
            }
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PumpReadAction {
    Deliver,
    Retry,
    Fatal,
}

fn classify_pump_read(res: &std::result::Result<i32, libublk::UblkError>) -> PumpReadAction {
    match res {
        Ok(8) => PumpReadAction::Deliver,
        Ok(r) if *r == -libc::EINTR || *r == -libc::EAGAIN => PumpReadAction::Retry,
        Err(libublk::UblkError::UringIOError(r) | libublk::UblkError::OtherError(r))
            if *r == -libc::EINTR || *r == -libc::EAGAIN =>
        {
            PumpReadAction::Retry
        }
        Err(libublk::UblkError::IOError(e))
            if matches!(e.raw_os_error(), Some(libc::EINTR | libc::EAGAIN)) =>
        {
            PumpReadAction::Retry
        }
        _ => PumpReadAction::Fatal,
    }
}

/// Pump: keep an eventfd read armed on this queue's ring; on completion,
/// route everything the coordinator delivered and re-arm. Retries transient
/// `-EINTR`/`-EAGAIN` completions and fails parked tags with `-EIO` on fatal
/// errors so queue tasks never hang indefinitely.
async fn vd_pump_task(bridge: Arc<QueueBridge>, router: Rc<ReplyRouter>) {
    let mut counter = Box::new(0u64);
    loop {
        let sqe = opcode::Read::new(
            types::Fd(bridge.eventfd_raw()),
            &mut *counter as *mut u64 as *mut u8,
            8,
        )
        .build();
        let res = ublk_submit_sqe_async(sqe, libublk::UblkUringData::Target as u64).await;
        match classify_pump_read(&res) {
            PumpReadAction::Deliver | PumpReadAction::Retry => {
                for reply in bridge.drain() {
                    router.deliver(reply);
                }
            }
            PumpReadAction::Fatal => {
                log::warn!("queue pump eventfd read ended: {res:?}");
                for reply in bridge.drain() {
                    router.deliver(reply);
                }
                router.fail_parked(-libc::EIO);
                return;
            }
        }
    }
}

fn vd_queue_fn(
    qid: u16,
    dev: &UblkDev,
    vdev: usize,
    read_only: bool,
    coord: CoordHandle,
    bridge: Arc<QueueBridge>,
    guest_telemetry: Arc<AtomicIoClassHist>,
) {
    let depth = dev.dev_info.queue_depth as usize;
    let handler = Rc::new(VdQueueHandler {
        vdev,
        read_only,
        coord,
        bridge,
        router: ReplyRouter::new(depth),
        pool: Rc::new(RefCell::new(ScratchPool::new(depth))),
        guest_telemetry,
    });
    super::run_ublk_queue(qid, dev, "vd_io_task", handler);
}

/// Metadata + lock-free guest latency handle for one attached ublk data vdev.
pub struct VdevInfo {
    pub dref: ferraid_core::disk_ref::DiskRef,
    pub label: String,
    pub dev_id: i32,
    pub bdev_path: PathBuf,
    pub symlink_path: Option<PathBuf>,
    pub size_bytes: u64,
    pub guest_telemetry: Arc<AtomicIoClassHist>,
    reattached: bool,
}

/// Optional runtime context for `UBLK_F_USER_RECOVERY` (`ublk.json`) and
/// `/dev/disk/by-ferraid/<pool>/<member>` symlink management passed to
/// [`attach_or_recover_vdevs`].
#[derive(Debug, Clone, Default)]
pub struct UblkRecoveryContext {
    /// Path to `/run/ferraid/pools/<pool_guid>/ublk.json`.
    pub ublk_json_path: Option<PathBuf>,
    /// Base directory for `/dev/disk/by-ferraid/<pool>/<member>` symlinks.
    pub symlink_base_dir: Option<PathBuf>,
}

/// Expected per-vdev identity checked against a persisted [`UblkRecoveryTable`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ExpectedVdev {
    pub label: String,
    pub size_bytes: u64,
}

/// Result of pure structural validation of a [`UblkRecoveryTable`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum RecoveryTableCheck {
    Valid(Vec<i32>),
    Invalid(String),
}

/// Atomically record or update one vdev entry in `ublk.json` under
/// [`RUNTIME_FILES_LOCK`]. Called right after `UblkCtrlBuilder::build()` and
/// strictly BEFORE `UBLK_U_CMD_START_DEV` exposes `/dev/ublkb<dev_id>` so
/// `ferraid internal udev-link` never races with vdev startup.
fn record_vdev_in_ublk_table(
    path: &Path,
    pool_guid_hex: &str,
    config_hash: &str,
    entry: UblkDeviceEntry,
) -> Result<()> {
    let _serial = RUNTIME_FILES_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut table = match read_ublk_table(path)? {
        Some(mut t)
            if t.pool_guid == pool_guid_hex && t.schema_version == UBLK_TABLE_SCHEMA_VERSION =>
        {
            t.config_hash = config_hash.to_string();
            t
        }
        _ => UblkRecoveryTable {
            schema_version: UBLK_TABLE_SCHEMA_VERSION,
            pool_guid: pool_guid_hex.to_string(),
            config_hash: config_hash.to_string(),
            recovery_reissue: true,
            devices: Vec::new(),
        },
    };
    if let Some(existing) = table.devices.iter_mut().find(|d| d.label == entry.label) {
        *existing = entry;
    } else {
        table.devices.push(entry);
    }
    write_ublk_table(path, &table)
}

fn remove_ublk_table_locked(path: &Path) -> Result<()> {
    let _serial = RUNTIME_FILES_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    remove_ublk_table(path)
}

/// Pure validation of a persisted [`UblkRecoveryTable`] against the assembled
/// pool's GUID, canonical `ArrayMeta` `config_hash`, and expected data vdevs
/// (schema version, pool GUID, config hash, exact count, per-slot logical label
/// + byte length, non-negative distinct `dev_id`s).
///
/// A mismatched `config_hash` fails recovery (forcing clean teardown + fresh
/// vdevs) while remaining readable for `down --force` orphan cleanup.
pub(crate) fn validate_recovery_table(
    table: &UblkRecoveryTable,
    expected_pool_guid: &str,
    expected_config_hash: &str,
    expected_vdevs: &[ExpectedVdev],
) -> RecoveryTableCheck {
    if table.schema_version != UBLK_TABLE_SCHEMA_VERSION {
        return RecoveryTableCheck::Invalid(format!(
            "unsupported ublk.json schema_version {} (expected {})",
            table.schema_version, UBLK_TABLE_SCHEMA_VERSION
        ));
    }
    if table.pool_guid != expected_pool_guid {
        return RecoveryTableCheck::Invalid(format!(
            "ublk.json pool_guid {} does not match assembled pool {}",
            table.pool_guid, expected_pool_guid
        ));
    }
    if table.config_hash != expected_config_hash {
        return RecoveryTableCheck::Invalid(format!(
            "ublk.json config_hash {:?} != expected {}",
            table.config_hash, expected_config_hash
        ));
    }
    if table.devices.len() != expected_vdevs.len() {
        return RecoveryTableCheck::Invalid(format!(
            "ublk.json has {} device(s) but pool has {} data vdev(s)",
            table.devices.len(),
            expected_vdevs.len()
        ));
    }
    let mut seen_ids = BTreeSet::new();
    let mut ids = Vec::with_capacity(expected_vdevs.len());
    for (idx, (entry, exp)) in table.devices.iter().zip(expected_vdevs.iter()).enumerate() {
        if entry.dev_id < 0 {
            return RecoveryTableCheck::Invalid(format!(
                "ublk.json entry {idx} ({}) has negative dev_id {}",
                entry.label, entry.dev_id
            ));
        }
        if !seen_ids.insert(entry.dev_id) {
            return RecoveryTableCheck::Invalid(format!(
                "ublk.json contains duplicate dev_id {}",
                entry.dev_id
            ));
        }
        if entry.label != exp.label {
            return RecoveryTableCheck::Invalid(format!(
                "ublk.json slot {idx} label {} != expected {}",
                entry.label, exp.label
            ));
        }
        if entry.size_bytes != exp.size_bytes {
            return RecoveryTableCheck::Invalid(format!(
                "ublk.json slot {idx} ({}) size_bytes {} != expected {}",
                entry.label, entry.size_bytes, exp.size_bytes
            ));
        }
        ids.push(entry.dev_id);
    }
    RecoveryTableCheck::Valid(ids)
}

fn logical_bs_shift_for_io_align(io_align: u32) -> u8 {
    io_align.max(512).trailing_zeros() as u8
}

/// Pure validation of a quiesced kernel ublk device's state and basic params
/// against expected byte size, `UBLK_ATTR_READ_ONLY` bit, and logical block
/// size (`logical_bs_shift`).
fn verify_quiesced_vdev_params(
    dev_id: i32,
    state: u16,
    params: &libublk::sys::ublk_params,
    expected_size_bytes: u64,
    expected_read_only: bool,
    expected_io_align: u32,
) -> Result<(), String> {
    if state != libublk::sys::UBLK_S_DEV_QUIESCED as u16 {
        return Err(format!(
            "ublk {dev_id} is in state {state} (expected UBLK_S_DEV_QUIESCED={})",
            libublk::sys::UBLK_S_DEV_QUIESCED
        ));
    }
    let kernel_size = params.basic.dev_sectors << 9;
    if kernel_size != expected_size_bytes {
        return Err(format!(
            "ublk {dev_id} kernel size {kernel_size} != expected {expected_size_bytes}"
        ));
    }
    let kernel_read_only = (params.basic.attrs & libublk::sys::UBLK_ATTR_READ_ONLY) != 0;
    if kernel_read_only != expected_read_only {
        return Err(format!(
            "ublk {dev_id} read_only={kernel_read_only} != expected {expected_read_only}"
        ));
    }
    let expected_lbs_shift = logical_bs_shift_for_io_align(expected_io_align);
    if params.basic.logical_bs_shift != expected_lbs_shift {
        return Err(format!(
            "ublk {dev_id} logical_bs_shift {} ({} bytes) != expected {} ({} bytes)",
            params.basic.logical_bs_shift,
            1u64.checked_shl(params.basic.logical_bs_shift as u32)
                .unwrap_or(0),
            expected_lbs_shift,
            1u64 << expected_lbs_shift
        ));
    }
    Ok(())
}

/// Parameters for spawning or user-recovering one ublk data vdev through
/// [`UblkCtrlBackend`].
pub struct UblkVdevSpawnParams {
    pub vdev: usize,
    pub size_bytes: u64,
    pub io_align: u32,
    pub read_only: bool,
    pub recover_dev_id: Option<i32>,
    pub coord: CoordHandle,
    pub bridge: Arc<QueueBridge>,
    pub guest_telemetry: Arc<AtomicIoClassHist>,
}

/// Result of spawning or recovering one ublk data vdev through
/// [`UblkCtrlBackend::spawn_vdev`].
pub struct SpawnedUblkVdev {
    pub dev_id: i32,
    pub user_recovery_unavailable: bool,
    pub thread: Option<JoinHandle<()>>,
}

/// Cold control-plane seam abstracting kernel `ublk_drv` control operations
/// (`read_dev_info` / `get_params`, device attach / user-recovery, and
/// two-phase `kill_dev` + `del_dev_async` teardown).
///
/// Never used on the I/O hot path (`VdQueueHandler` and `run_ublk_queue`
/// remain strictly monomorphized).
pub trait UblkCtrlBackend: Send + Sync {
    /// Query a kernel ublk device's current state (`UBLK_S_DEV_*`) and basic
    /// geometry/attribute params.
    fn read_dev_state_and_params(
        &self,
        dev_id: i32,
    ) -> std::result::Result<(u16, libublk::sys::ublk_params), String>;

    /// Spawn a fresh ublk data vdev or reattach a quiesced device via
    /// `UBLK_F_USER_RECOVERY`, invoking `on_pre_start(dev_id)` strictly BEFORE
    /// exposing `/dev/ublkb<dev_id>` when user recovery is available.
    fn spawn_vdev(
        &self,
        params: UblkVdevSpawnParams,
        on_pre_start: Box<dyn FnOnce(i32) + Send>,
    ) -> Result<SpawnedUblkVdev>;

    /// Pass 1 of two-phase teardown: stop queue / unblock quiesced I/O.
    fn kill_dev(&self, dev_id: i32) -> std::result::Result<(), libublk::UblkError>;

    /// Pass 2 of two-phase teardown: asynchronously delete the ublk device.
    fn del_dev(&self, dev_id: i32) -> std::result::Result<(), libublk::UblkError>;
}

/// Production [`UblkCtrlBackend`] talking directly to `/dev/ublk-control`.
#[derive(Debug, Default, Clone, Copy)]
pub struct KernelUblkBackend;

impl UblkCtrlBackend for KernelUblkBackend {
    fn read_dev_state_and_params(
        &self,
        dev_id: i32,
    ) -> std::result::Result<(u16, libublk::sys::ublk_params), String> {
        let ctrl = UblkCtrl::new_simple(dev_id)
            .map_err(|e| format!("open ublk control for id {dev_id}: {e}"))?;
        ctrl.read_dev_info()
            .map_err(|e| format!("read_dev_info for ublk {dev_id}: {e}"))?;
        let state = ctrl.dev_info().state;
        let mut params = libublk::sys::ublk_params::default();
        ctrl.get_params(&mut params)
            .map_err(|e| format!("get_params for ublk {dev_id}: {e}"))?;
        Ok((state, params))
    }

    fn spawn_vdev(
        &self,
        params: UblkVdevSpawnParams,
        on_pre_start: Box<dyn FnOnce(i32) + Send>,
    ) -> Result<SpawnedUblkVdev> {
        let ((dev_id, user_recovery_unavailable), thread) = spawn_vdev_device(
            params.vdev,
            params.size_bytes,
            params.io_align,
            params.read_only,
            params.recover_dev_id,
            params.coord,
            params.bridge,
            params.guest_telemetry,
            on_pre_start,
        )?;
        Ok(SpawnedUblkVdev {
            dev_id,
            user_recovery_unavailable,
            thread: Some(thread),
        })
    }

    fn kill_dev(&self, dev_id: i32) -> std::result::Result<(), libublk::UblkError> {
        let ctrl = UblkCtrl::new_simple(dev_id)?;
        ctrl.kill_dev().map(|_| ())
    }

    fn del_dev(&self, dev_id: i32) -> std::result::Result<(), libublk::UblkError> {
        let ctrl = UblkCtrl::new_simple(dev_id)?;
        super::del_dev_async_with_fallback(&ctrl, dev_id).map(|_| ())
    }
}

/// Lifecycle state of a simulated kernel ublk device inside [`MockUblkKernel`].
#[cfg(any(test, feature = "test-utils"))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MockUblkDevState {
    Live,
    Quiesced,
    /// `kill_dev` has unblocked the device; awaiting Pass 2 `del_dev`.
    Killed,
}

/// Snapshot of one simulated kernel ublk device inside [`MockUblkKernel`].
#[cfg(any(test, feature = "test-utils"))]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MockUblkDev {
    pub dev_id: i32,
    pub state: MockUblkDevState,
    pub size_bytes: u64,
    pub read_only: bool,
    pub io_align: u32,
    pub reattached: bool,
    pub user_recovery: bool,
}

#[cfg(any(test, feature = "test-utils"))]
#[derive(Debug, Default)]
struct MockUblkState {
    next_dev_id: i32,
    devices: BTreeMap<i32, MockUblkDev>,
    deleted_count: usize,
    user_recovery_unavailable: bool,
    fail_recover_dev_id: Option<i32>,
    fail_del_once: Option<(i32, i32)>,
}

/// Deterministic in-memory mock of Linux `ublk_drv` control state for
/// host-tier pool lifecycle testing and fuzzing without root or `/dev/ublk*`.
#[cfg(any(test, feature = "test-utils"))]
#[derive(Debug, Default)]
pub struct MockUblkKernel {
    inner: Mutex<MockUblkState>,
}

#[cfg(any(test, feature = "test-utils"))]
impl MockUblkKernel {
    pub fn new() -> Arc<Self> {
        Arc::new(Self::default())
    }

    /// Simulate `SIGKILL` of the worker serving this pool: every `Live`
    /// user-recovery vdev transitions to `Quiesced` (leaving runtime files and
    /// symlinks on disk untouched); non-recovery vdevs are dropped by the
    /// kernel.
    pub fn sigkill_pool(&self) {
        let mut st = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let mut to_remove = Vec::new();
        for (&id, dev) in st.devices.iter_mut() {
            if dev.state == MockUblkDevState::Live {
                if dev.user_recovery {
                    dev.state = MockUblkDevState::Quiesced;
                } else {
                    to_remove.push(id);
                }
            }
        }
        for id in to_remove {
            st.devices.remove(&id);
            st.deleted_count += 1;
        }
    }

    /// Fault injection: remove a single `Quiesced` device out-of-band (leaving
    /// `ublk.json` stale/partial on disk).
    pub fn drop_quiesced_device(&self, dev_id: i32) -> bool {
        let mut st = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if st
            .devices
            .get(&dev_id)
            .is_some_and(|d| d.state == MockUblkDevState::Quiesced)
        {
            st.devices.remove(&dev_id);
            true
        } else {
            false
        }
    }

    /// Fault injection: cause the next `UBLK_DEV_F_RECOVER_DEV` attempt on
    /// `dev_id` to fail without transitioning the device out of `Quiesced`.
    pub fn inject_fail_recover_for(&self, dev_id: i32) {
        let mut st = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        st.fail_recover_dev_id = Some(dev_id);
    }

    /// Fault injection: cause the next `del_dev(dev_id)` call to fail once
    /// with negative `errno` (e.g. `-libc::EBUSY` or `-libc::EPERM`).
    pub fn inject_fail_del_once(&self, dev_id: i32, neg_errno: i32) {
        let mut st = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        st.fail_del_once = Some((dev_id, neg_errno));
    }

    /// Fault injection: simulate an older kernel lacking `UBLK_F_USER_RECOVERY`.
    pub fn set_user_recovery_unavailable(&self, unavailable: bool) {
        let mut st = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        st.user_recovery_unavailable = unavailable;
    }

    pub fn get(&self, dev_id: i32) -> Option<MockUblkDev> {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .devices
            .get(&dev_id)
            .cloned()
    }

    pub fn devices(&self) -> Vec<MockUblkDev> {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .devices
            .values()
            .cloned()
            .collect()
    }

    pub fn live_count(&self) -> usize {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .devices
            .values()
            .filter(|d| d.state == MockUblkDevState::Live)
            .count()
    }

    pub fn quiesced_count(&self) -> usize {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .devices
            .values()
            .filter(|d| d.state == MockUblkDevState::Quiesced)
            .count()
    }

    pub fn total_device_count(&self) -> usize {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .devices
            .len()
    }

    pub fn deleted_count(&self) -> usize {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .deleted_count
    }
}

#[cfg(any(test, feature = "test-utils"))]
impl UblkCtrlBackend for MockUblkKernel {
    fn read_dev_state_and_params(
        &self,
        dev_id: i32,
    ) -> std::result::Result<(u16, libublk::sys::ublk_params), String> {
        let st = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let dev = st
            .devices
            .get(&dev_id)
            .ok_or_else(|| format!("mock ublk {dev_id} not found (ENODEV)"))?;
        let state = match dev.state {
            MockUblkDevState::Live => libublk::sys::UBLK_S_DEV_LIVE as u16,
            MockUblkDevState::Quiesced => libublk::sys::UBLK_S_DEV_QUIESCED as u16,
            MockUblkDevState::Killed => libublk::sys::UBLK_S_DEV_DEAD as u16,
        };
        let lbs_shift = logical_bs_shift_for_io_align(dev.io_align);
        let pbs_shift = lbs_shift.max(12);
        let extra_attrs = if dev.read_only {
            libublk::sys::UBLK_ATTR_READ_ONLY
        } else {
            0
        };
        let params = super::basic_ublk_params(
            dev.size_bytes,
            524_288,
            lbs_shift,
            pbs_shift,
            pbs_shift,
            extra_attrs,
        );
        Ok((state, params))
    }

    fn spawn_vdev(
        &self,
        params: UblkVdevSpawnParams,
        on_pre_start: Box<dyn FnOnce(i32) + Send>,
    ) -> Result<SpawnedUblkVdev> {
        if let Some(dev_id) = params.recover_dev_id {
            {
                let mut st = self.inner.lock().unwrap_or_else(|e| e.into_inner());
                if st.fail_recover_dev_id == Some(dev_id) {
                    st.fail_recover_dev_id = None;
                    anyhow::bail!("injected UBLK_DEV_F_RECOVER_DEV failure for ublk {dev_id}");
                }
                let dev = st
                    .devices
                    .get(&dev_id)
                    .ok_or_else(|| anyhow::anyhow!("mock ublk {dev_id} not found for recovery"))?;
                anyhow::ensure!(
                    dev.state == MockUblkDevState::Quiesced,
                    "mock ublk {dev_id} is not quiesced ({:?})",
                    dev.state
                );
            }
            on_pre_start(dev_id);
            let mut st = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            let dev = st
                .devices
                .get_mut(&dev_id)
                .ok_or_else(|| anyhow::anyhow!("mock ublk {dev_id} vanished during recovery"))?;
            dev.state = MockUblkDevState::Live;
            dev.reattached = true;
            return Ok(SpawnedUblkVdev {
                dev_id,
                user_recovery_unavailable: false,
                thread: None,
            });
        }

        let (dev_id, unavail) = {
            let mut st = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            let id = st.next_dev_id;
            st.next_dev_id += 1;
            (id, st.user_recovery_unavailable)
        };
        if !unavail {
            on_pre_start(dev_id);
        }
        let mut st = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        st.devices.insert(
            dev_id,
            MockUblkDev {
                dev_id,
                state: MockUblkDevState::Live,
                size_bytes: params.size_bytes,
                read_only: params.read_only,
                io_align: params.io_align,
                reattached: false,
                user_recovery: !unavail,
            },
        );
        Ok(SpawnedUblkVdev {
            dev_id,
            user_recovery_unavailable: unavail,
            thread: None,
        })
    }

    fn kill_dev(&self, dev_id: i32) -> std::result::Result<(), libublk::UblkError> {
        let mut st = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let Some(dev) = st.devices.get_mut(&dev_id) else {
            return Err(libublk::UblkError::UringIOError(-libc::ENODEV));
        };
        // Mirrors `spawn_ublk_device`: clean kill of a live fresh (`ADD_DEV`)
        // device unwinds `run_target` and deletes the device before the queue
        // thread joins; quiesced or `RECOVER_DEV` devices stay until Pass 2
        // `del_dev`.
        if dev.state == MockUblkDevState::Live && !dev.reattached {
            st.devices.remove(&dev_id);
            st.deleted_count += 1;
        } else {
            dev.state = MockUblkDevState::Killed;
        }
        Ok(())
    }

    fn del_dev(&self, dev_id: i32) -> std::result::Result<(), libublk::UblkError> {
        let mut st = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((target, neg_errno)) = st.fail_del_once
            && target == dev_id
        {
            st.fail_del_once = None;
            return Err(libublk::UblkError::UringIOError(neg_errno));
        }
        if st.devices.remove(&dev_id).is_some() {
            st.deleted_count += 1;
            Ok(())
        } else {
            Err(libublk::UblkError::UringIOError(-libc::ENODEV))
        }
    }
}

/// Probe a single kernel ublk device `dev_id` and confirm it is currently
/// `UBLK_S_DEV_QUIESCED` with byte size, `UBLK_ATTR_READ_ONLY` flag, and
/// `logical_bs_shift` matching the expected vdev geometry and mode.
fn probe_quiesced_vdev(
    backend: &dyn UblkCtrlBackend,
    dev_id: i32,
    expected_size_bytes: u64,
    expected_read_only: bool,
    expected_io_align: u32,
) -> Result<(), String> {
    let (state, params) = backend.read_dev_state_and_params(dev_id)?;
    verify_quiesced_vdev_params(
        dev_id,
        state,
        &params,
        expected_size_bytes,
        expected_read_only,
        expected_io_align,
    )
}

/// Two-phase ublk teardown to prevent kernel AB-BA D-state deadlocks:
/// 1. Pass 1: `kill_dev()` across ALL `kill_ids` so every queue unblocks.
/// 2. Run `between_kill_and_del()` (e.g. joining `dev_threads`, which already
///    deletes fresh `UBLK_DEV_F_ADD_DEV` devices asynchronously before drop).
/// 3. Pass 2: `del_dev()` across `del_ids`.
///
/// Returns `(killed, deleted, del_errors)` where `del_errors` collects any
/// non-`ENODEV`/`ENOENT` deletion failures (e.g., `EPERM`, `EBUSY`).
fn teardown_ublk_devices(
    backend: &dyn UblkCtrlBackend,
    kill_ids: &[i32],
    del_ids: &[i32],
    between_kill_and_del: impl FnOnce(),
) -> (usize, usize, Vec<(i32, libublk::UblkError)>) {
    let mut killed = 0usize;
    for &dev_id in kill_ids {
        if dev_id < 0 {
            continue;
        }
        match backend.kill_dev(dev_id) {
            Ok(()) => killed += 1,
            Err(e) => log::debug!("teardown ublk {dev_id}: kill_dev: {e}"),
        }
    }

    between_kill_and_del();

    let mut deleted = 0usize;
    let mut del_errors: Vec<(i32, libublk::UblkError)> = Vec::new();
    for &dev_id in del_ids {
        if dev_id < 0 {
            continue;
        }
        match backend.del_dev(dev_id) {
            Ok(()) => deleted += 1,
            Err(e) => {
                log::debug!("teardown ublk {dev_id}: del_dev: {e}");
                if !super::is_ublk_not_found(&e) {
                    del_errors.push((dev_id, e));
                }
            }
        }
    }
    (killed, deleted, del_errors)
}

fn teardown_attached_vdevs(
    backend: &dyn UblkCtrlBackend,
    vdevs: &[VdevInfo],
    dev_threads: &mut Vec<JoinHandle<()>>,
) {
    let kill_ids: Vec<i32> = vdevs.iter().map(|v| v.dev_id).collect();
    // Fresh (`UBLK_DEV_F_ADD_DEV`) devices already ran `del_dev_async_with_fallback`
    // inside `spawn_ublk_device` before `UblkCtrl` dropped; only reattached
    // (`UBLK_DEV_F_RECOVER_DEV`) devices require explicit deletion after joining.
    let del_ids: Vec<i32> = vdevs
        .iter()
        .filter(|v| v.reattached)
        .map(|v| v.dev_id)
        .collect();
    teardown_ublk_devices(backend, &kill_ids, &del_ids, || {
        for t in dev_threads.drain(..) {
            let _ = t.join();
        }
    });
}

/// Force-delete every orphaned or quiesced ublk device recorded in `table` in
/// two passes:
/// 1. Pass 1: `kill_dev()` across ALL devices first so every quiesced queue
///    unblocks immediately (preventing AB-BA deadlocks when a multi-vdev client
///    holds an open fd on one `/dev/ublkb*` while blocked in D-state on another).
/// 2. Pass 2: `del_dev_async()` across ALL devices (falling back to `del_dev()`
///    only on `EOPNOTSUPP`/`EINVAL`).
///
/// Requires a held [`crate::disk::pool_lock::PoolLockGuard`] proving no worker
/// is concurrently starting or recovering this pool (`P0-6`).
///
/// Returns the number of devices successfully deleted.
#[cfg(any(test, feature = "test-utils"))]
pub fn force_delete_quiesced_vdevs(
    table: &UblkRecoveryTable,
    _lock: &crate::disk::pool_lock::PoolLockGuard,
) -> usize {
    force_delete_quiesced_vdevs_inner(&KernelUblkBackend, table)
}

/// Like [`force_delete_quiesced_vdevs`], returning an error if any device
/// deletion failed for a reason other than `ENODEV`/`ENOENT` (e.g. `EPERM` or
/// `EBUSY`), so callers keep `ublk.json` intact for retry (`F-6`).
pub fn force_delete_quiesced_vdevs_checked(
    table: &UblkRecoveryTable,
    lock: &crate::disk::pool_lock::PoolLockGuard,
) -> Result<usize> {
    force_delete_quiesced_vdevs_checked_with_backend(table, lock, &KernelUblkBackend)
}

/// Backend-parameterized implementation of [`force_delete_quiesced_vdevs_checked`].
pub fn force_delete_quiesced_vdevs_checked_with_backend(
    table: &UblkRecoveryTable,
    _lock: &crate::disk::pool_lock::PoolLockGuard,
    backend: &dyn UblkCtrlBackend,
) -> Result<usize> {
    let (deleted, mut del_errors) = force_delete_quiesced_vdevs_report(backend, table);
    if !del_errors.is_empty() {
        let failed_count = del_errors.len();
        let detail = del_errors
            .iter()
            .map(|(id, e)| format!("ublk {id}: {e}"))
            .collect::<Vec<_>>()
            .join("; ");
        let (_, first_err) = del_errors.remove(0);
        let err: anyhow::Error = match first_err {
            libublk::UblkError::IOError(io_err) => io_err.into(),
            other => other.into(),
        };
        return Err(err).with_context(|| {
            format!(
                "failed to delete {failed_count} quiesced ublk device(s) for pool {} ({detail}); \
                 keeping ublk.json intact for retry",
                table.pool_guid
            )
        });
    }
    Ok(deleted)
}

fn force_delete_quiesced_vdevs_inner(
    backend: &dyn UblkCtrlBackend,
    table: &UblkRecoveryTable,
) -> usize {
    force_delete_quiesced_vdevs_report(backend, table).0
}

fn force_delete_quiesced_vdevs_report(
    backend: &dyn UblkCtrlBackend,
    table: &UblkRecoveryTable,
) -> (usize, Vec<(i32, libublk::UblkError)>) {
    let ids: Vec<i32> = table
        .devices
        .iter()
        .filter(|e| e.dev_id >= 0)
        .map(|e| e.dev_id)
        .collect();
    let (killed, deleted, del_errors) = teardown_ublk_devices(backend, &ids, &ids, || {});

    if !table.devices.is_empty() {
        log::info!(
            "force-deleted quiesced ublk vdevs for pool {}: killed={killed}, deleted={deleted} (of {})",
            table.pool_guid,
            table.devices.len()
        );
    }
    (deleted, del_errors)
}

/// A running array: the coordinator plus one ublk device per data disk.
pub struct ArrayHandle {
    coord: CoordHandle,
    coord_join: Option<JoinHandle<Result<()>>>,
    vdevs: Vec<VdevInfo>,
    dev_threads: Vec<JoinHandle<()>>,
    pub recovered_regions: u64,
    pub was_clean: bool,
    /// The adopted config document at boot.
    pub meta: ArrayMeta,
    /// Its committed seqno at boot.
    pub seqno: u64,
    /// True when the array is served strictly read-only.
    pub read_only: bool,
    /// True when the kernel lacked `UBLK_F_USER_RECOVERY` and vdevs fell back
    /// to standard non-recovery ublk attachment.
    pub user_recovery_unavailable: bool,
    /// Number of quiesced ublk vdevs seamlessly reattached via
    /// `UBLK_F_USER_RECOVERY` on this boot.
    pub reattached_vdevs: usize,
    ublk_json_path: Option<PathBuf>,
    symlink_base_dir: Option<PathBuf>,
    backend: Arc<dyn UblkCtrlBackend>,
}

/// Poll a background job of `op_kind` until it leaves `ArrayStatus::ops` and
/// return its [`CompletedJob`] outcome (bailing on a recorded job error).
pub(crate) fn poll_job_to_completion(
    op_kind: OpKind,
    interval: std::time::Duration,
    mut poll_status: impl FnMut() -> Result<(Option<OpProgress>, Option<CompletedJob>)>,
    mut on_progress: impl FnMut(OpProgress),
) -> Result<CompletedJob> {
    loop {
        std::thread::sleep(interval);
        let (active, last) = poll_status()?;
        match active {
            Some(p) => on_progress(p),
            None => {
                let last = last.ok_or_else(|| {
                    anyhow::anyhow!(
                        "{} ended without a summary (see the daemon log)",
                        op_kind.name()
                    )
                })?;
                if let Some(e) = last.error_message() {
                    match &last.outcome {
                        JobOutcome::Rebuild { disk, .. } => {
                            anyhow::bail!("rebuild of {disk} failed: {e}");
                        }
                        JobOutcome::Scrub { report } => {
                            anyhow::bail!(
                                "scrub failed after {} of {} granules: {e}",
                                report.progress.cursor,
                                report.progress.total
                            );
                        }
                        JobOutcome::Verify { report } => {
                            anyhow::bail!(
                                "verify failed after {} of {} granules: {e}",
                                report.progress.cursor,
                                report.progress.total
                            );
                        }
                        _ => anyhow::bail!("{} failed: {e}", op_kind.name()),
                    }
                }
                return Ok(last);
            }
        }
    }
}

impl ArrayHandle {
    pub fn vdevs(&self) -> &[VdevInfo] {
        &self.vdevs
    }

    pub fn coord(&self) -> &CoordHandle {
        &self.coord
    }

    /// Current array status document.
    pub fn status(&self) -> Result<ferraid_proto::status::ArrayStatus> {
        self.coord.status()
    }

    /// Administratively fail the member named `disk`.
    pub fn fail(&self, disk: &str) -> Result<()> {
        self.coord.fail(disk.to_string())
    }

    /// Replace the failed member named `disk` with a fresh backing device at
    /// `path`; the rebuild runs in the background.
    pub fn replace(&self, disk: &str, path: &Path) -> Result<()> {
        self.coord.replace(disk.to_string(), path.to_path_buf())
    }

    /// Rebuild the failed member named `disk` onto its OWN recorded device.
    pub fn reattach(&self, disk: &str) -> Result<()> {
        self.coord.reattach(disk.to_string())
    }

    /// Wait for the in-flight rebuild to complete.
    #[cfg(any(test, feature = "test-utils"))]
    pub fn wait_rebuild(&self) -> Result<CompletedJob> {
        poll_job_to_completion(
            OpKind::Rebuild,
            std::time::Duration::from_millis(50),
            || {
                let snap = self.coord.status()?;
                Ok((
                    snap.op(OpKind::Rebuild).cloned(),
                    snap.last_job(OpKind::Rebuild).cloned(),
                ))
            },
            |_progress| {},
        )
    }

    /// Start a background scrub.
    pub(crate) fn scrub_start(&self) -> Result<()> {
        self.coord.scrub()
    }

    /// Run a scrub to completion.
    pub fn scrub(&self) -> Result<CompletedJob> {
        self.scrub_start()?;
        poll_job_to_completion(
            OpKind::Scrub,
            std::time::Duration::from_millis(50),
            || {
                let snap = self.coord.status()?;
                Ok((
                    snap.op(OpKind::Scrub).cloned(),
                    snap.last_job(OpKind::Scrub).cloned(),
                ))
            },
            |_progress| {},
        )
    }

    /// Clean stop: tear down the ublk devices (deleting both fresh and
    /// user-recovered devices), settle parity/intent logs, stop coordinator,
    /// and clean up runtime symlinks + `ublk.json`.
    pub fn stop(mut self) -> Result<()> {
        self.do_stop_with_phases(|_, _| {})
    }

    /// Clean stop emitting structured [`StopPhaseKind`] lifecycle callbacks
    /// for phased streaming `RpcRequest::Stop`.
    pub fn stop_with_phases(mut self, on_phase: impl FnMut(StopPhaseKind, &str)) -> Result<()> {
        self.do_stop_with_phases(on_phase)
    }

    /// Simulate an abrupt `SIGKILL` of the worker in host-tier tests: shut down
    /// the coordinator thread WITHOUT settling parity/intent logs, WITHOUT
    /// tearing down ublk devices, and WITHOUT removing `ublk.json` or symlinks.
    #[cfg(any(test, feature = "test-utils"))]
    pub fn simulate_sigkill_for_test(mut self) {
        self.vdevs.clear();
        self.dev_threads.clear();
        self.ublk_json_path = None;
        self.symlink_base_dir = None;
        if let Some(join) = self.coord_join.take() {
            self.coord.shutdown();
            let _ = join.join();
        }
    }

    fn do_stop_with_phases(&mut self, mut on_phase: impl FnMut(StopPhaseKind, &str)) -> Result<()> {
        if self.coord_join.is_none() && self.dev_threads.is_empty() {
            return Ok(());
        }

        // Capture live pool name (may have been renamed online!) before shutdown.
        let live_pool_name = self
            .coord
            .status()
            .map(|s| s.array_name)
            .unwrap_or_else(|_| self.meta.array_name.as_str().to_string());

        if !self.vdevs.is_empty() {
            on_phase(
                StopPhaseKind::DrainingUblk,
                &format!("draining {} ublk device(s)", self.vdevs.len()),
            );
            log::info!("stop: draining ublk queue threads");
            teardown_attached_vdevs(&*self.backend, &self.vdevs, &mut self.dev_threads);
        }

        if let Some(join) = self.coord_join.take() {
            on_phase(
                StopPhaseKind::SettlingParity,
                "flushing member disks and settling write-intent logs",
            );
            log::info!("stop: settling members");
            let settled = self.coord.settle().context("settle on stop");

            on_phase(
                StopPhaseKind::SyncingMetadata,
                "shutting down array coordinator",
            );
            log::info!("stop: draining the coordinator");
            self.coord.shutdown();
            join.join()
                .map_err(|_| anyhow::anyhow!("coordinator panicked"))?
                .context("coordinator error")?;

            on_phase(
                StopPhaseKind::RemovingLinks,
                "removing runtime symlinks and ublk recovery table",
            );
            if let Some(ref ublk_path) = self.ublk_json_path
                && let Err(e) = remove_ublk_table_locked(ublk_path)
            {
                log::warn!("failed to remove {}: {e:#}", ublk_path.display());
            }
            if let Some(ref sym_base) = self.symlink_base_dir
                && let Err(e) = remove_pool_symlinks(sym_base, &live_pool_name)
            {
                log::warn!(
                    "failed to remove pool symlinks for {}: {e:#}",
                    live_pool_name
                );
            }

            settled?;
            on_phase(StopPhaseKind::Complete, "pool stopped cleanly");
        }
        Ok(())
    }
}

impl Drop for ArrayHandle {
    fn drop(&mut self) {
        if let Err(e) = self.do_stop_with_phases(|_, _| {}) {
            log::error!("error stopping array: {e:#}");
        }
    }
}

/// Assemble and start the array with full [`coordinator::StartOptions`].
#[cfg(any(test, feature = "test-utils"))]
pub fn start_array_with_options(
    devices: &[PathBuf],
    opts: coordinator::StartOptions,
) -> Result<ArrayHandle> {
    let boot = coordinator::spawn_with_options(devices.to_vec(), opts)?;
    let outcome = match boot.waiter.wait() {
        Ok(o) => o,
        Err(e) => {
            boot.handle.shutdown();
            let _ = boot.join.join();
            return Err(e);
        }
    };
    attach_vdevs(boot, outcome)
}

/// Create the ublk vdevs for an already-booted coordinator whose recovery
/// has completed (`boot.waiter` yielded `outcome`), without `ublk.json`
/// recovery persistence.
#[cfg(any(test, feature = "test-utils"))]
pub(crate) fn attach_vdevs(
    boot: coordinator::CoordinatorBoot,
    outcome: coordinator::RecoveryOutcome,
) -> Result<ArrayHandle> {
    attach_or_recover_vdevs(boot, outcome, None)
}

/// Attach or seamlessly recover (`UBLK_F_USER_RECOVERY`) the ublk data vdevs
/// for an already-booted coordinator STRICTLY AFTER dirty-region recovery has
/// completed (`outcome` received from `boot.waiter`).
///
/// - When `recovery_ctx.ublk_json_path` contains a valid table whose devices
///   are all `UBLK_S_DEV_QUIESCED` with matching sizes, runs
///   `start_user_recover()` -> queue setup -> `end_user_recover()` for each
///   vdev so mounted filesystems survive worker restarts.
/// - When `ublk.json` is stale, corrupt, or partially matched, cleans up any
///   orphaned quiesced devices via [`force_delete_quiesced_vdevs`], removes
///   `ublk.json`, emits a warning event, and falls back to fresh ublk creation.
/// - Registers all attached vdevs + lock-free guest latency handles with the
///   coordinator via `CoordHandle::set_vdevs`.
pub fn attach_or_recover_vdevs(
    boot: coordinator::CoordinatorBoot,
    outcome: coordinator::RecoveryOutcome,
    recovery_ctx: Option<UblkRecoveryContext>,
) -> Result<ArrayHandle> {
    attach_or_recover_vdevs_with_backend(boot, outcome, recovery_ctx, Arc::new(KernelUblkBackend))
}

/// Backend-parameterized implementation of [`attach_or_recover_vdevs`]. Both
/// production [`KernelUblkBackend`] and host-tier [`MockUblkKernel`] execute
/// this exact function with zero duplicated recovery, table, or symlink logic.
pub fn attach_or_recover_vdevs_with_backend(
    boot: coordinator::CoordinatorBoot,
    outcome: coordinator::RecoveryOutcome,
    recovery_ctx: Option<UblkRecoveryContext>,
    backend: Arc<dyn UblkCtrlBackend>,
) -> Result<ArrayHandle> {
    let pool_guid_hex = boot.meta.array_guid.to_hex();
    let config_hash_hex = boot
        .meta
        .config_hash_hex()
        .context("computing canonical ArrayMeta config_hash")?;
    let expected_vdevs: Vec<ExpectedVdev> = boot
        .vdevs
        .iter()
        .map(|v| ExpectedVdev {
            label: v.label.clone(),
            size_bytes: v.size_bytes,
        })
        .collect();

    let ublk_json_path = recovery_ctx.as_ref().and_then(|c| c.ublk_json_path.clone());
    let symlink_base_dir = recovery_ctx
        .as_ref()
        .and_then(|c| c.symlink_base_dir.clone());

    // 1. Check for a valid quiesced `ublk.json` recovery table.
    let mut recover_state: Option<(UblkRecoveryTable, Vec<i32>)> = None;
    let mut stale_table_to_clean: Option<(Option<UblkRecoveryTable>, String)> = None;
    if let Some(ref path) = ublk_json_path {
        match read_ublk_table(path) {
            Ok(Some(table)) => {
                match validate_recovery_table(
                    &table,
                    &pool_guid_hex,
                    &config_hash_hex,
                    &expected_vdevs,
                ) {
                    RecoveryTableCheck::Valid(ids) => {
                        let mut probe_err = None;
                        for (i, (&dev_id, exp)) in ids.iter().zip(expected_vdevs.iter()).enumerate()
                        {
                            let io_align = boot.vdevs.get(i).map(|v| v.io_align).unwrap_or(512);
                            if let Err(e) = probe_quiesced_vdev(
                                &*backend,
                                dev_id,
                                exp.size_bytes,
                                boot.read_only,
                                io_align,
                            ) {
                                probe_err = Some(e);
                                break;
                            }
                        }
                        if let Some(err) = probe_err {
                            stale_table_to_clean = Some((Some(table), err));
                        } else {
                            recover_state = Some((table, ids));
                        }
                    }
                    RecoveryTableCheck::Invalid(reason) => {
                        stale_table_to_clean = Some((Some(table), reason));
                    }
                }
            }
            Ok(None) => {}
            Err(e) => {
                stale_table_to_clean = Some((None, format!("corrupt ublk.json: {e:#}")));
            }
        }
    }

    if let Some((maybe_table, reason)) = stale_table_to_clean {
        let deleted = maybe_table
            .as_ref()
            .map(|table| force_delete_quiesced_vdevs_inner(&*backend, table))
            .unwrap_or(0);
        if let Some(ref path) = ublk_json_path {
            let _ = remove_ublk_table_locked(path);
        }
        let msg = format!(
            "stale/partial ublk.json ({reason}); cleaned {deleted} orphaned device(s) and falling back to fresh vdevs"
        );
        log::warn!("{msg}");
        boot.handle.emit_event(
            Severity::Warn,
            EventKind::ConfigMirrorDegraded { detail: msg },
        );
    }

    // 2. Attempt user-recovery attach if all quiesced devices matched; on any
    //    mid-recovery failure, clean up using the already-parsed table and
    //    fall back to fresh creation.
    let mut attach_result = if let Some((ref table, ref ids)) = recover_state {
        match spawn_all_vdevs(
            &*backend,
            &boot,
            Some(ids),
            &expected_vdevs,
            &pool_guid_hex,
            &config_hash_hex,
            ublk_json_path.as_deref(),
        ) {
            Ok(attached) => Some(attached),
            Err(e) => {
                log::warn!(
                    "UBLK_F_USER_RECOVERY reattach failed ({e:#}); deleting quiesced devices and falling back to fresh vdevs"
                );
                let _ = force_delete_quiesced_vdevs_inner(&*backend, table);
                if let Some(ref path) = ublk_json_path {
                    let _ = remove_ublk_table_locked(path);
                }
                boot.handle.emit_event(
                    Severity::Warn,
                    EventKind::ConfigMirrorDegraded {
                        detail: format!("ublk user-recovery failed: {e:#}; created fresh vdevs"),
                    },
                );
                None
            }
        }
    } else {
        None
    };

    let (mut vdevs, dev_threads, user_recovery_unavailable, reattached_vdevs) =
        if let Some((v, t, unavail)) = attach_result.take() {
            let n = v.len();
            (v, t, unavail, n)
        } else {
            match spawn_all_vdevs(
                &*backend,
                &boot,
                None,
                &expected_vdevs,
                &pool_guid_hex,
                &config_hash_hex,
                ublk_json_path.as_deref(),
            ) {
                Ok((v, t, unavail)) => (v, t, unavail, 0),
                Err(e) => {
                    boot.handle.shutdown();
                    let _ = boot.join.join();
                    return Err(e);
                }
            }
        };

    // 3. Create/refresh `/dev/disk/by-ferraid/<pool>/<member>` symlinks.
    if let Some(ref base) = symlink_base_dir {
        for v in &mut vdevs {
            match ensure_member_symlink(base, &boot.meta.array_name, &v.label, &v.bdev_path) {
                Ok(link) => v.symlink_path = Some(link),
                Err(e) => log::warn!(
                    "failed to create member symlink for {}/{}: {e:#}",
                    boot.meta.array_name,
                    v.label
                ),
            }
        }
    }

    // 4. Each vdev was already recorded into `ublk.json` pre-start; remove any
    //    partial table only if the kernel lacked `UBLK_F_USER_RECOVERY`.
    if user_recovery_unavailable && let Some(ref path) = ublk_json_path {
        let _ = remove_ublk_table_locked(path);
    }

    // 5. Register vdevs & guest telemetry handles with the coordinator.
    let bindings: Vec<AttachedVdevBinding> = vdevs
        .iter()
        .map(|v| AttachedVdevBinding {
            dref: v.dref,
            label: v.label.clone(),
            dev_id: v.dev_id,
            bdev_path: v.bdev_path.display().to_string(),
            symlink_path: v.symlink_path.as_ref().map(|p| p.display().to_string()),
            size_bytes: v.size_bytes,
            guest_telemetry: v.guest_telemetry.clone(),
        })
        .collect();
    let active_ublk_path = (!user_recovery_unavailable)
        .then(|| ublk_json_path.clone())
        .flatten();
    boot.handle.set_vdevs(
        bindings,
        user_recovery_unavailable,
        reattached_vdevs,
        active_ublk_path,
    );

    log::info!(
        "array online: {} vdevs (reattached={}), read_only={}, user_recovery_available={}, recovery clean={} regions={}",
        vdevs.len(),
        reattached_vdevs,
        boot.read_only,
        !user_recovery_unavailable,
        outcome.was_clean,
        outcome.recovered_regions
    );

    Ok(ArrayHandle {
        coord: boot.handle,
        coord_join: Some(boot.join),
        vdevs,
        dev_threads,
        recovered_regions: outcome.recovered_regions,
        was_clean: outcome.was_clean,
        meta: boot.meta,
        seqno: boot.seqno,
        read_only: boot.read_only,
        user_recovery_unavailable,
        reattached_vdevs,
        ublk_json_path,
        symlink_base_dir,
        backend,
    })
}

fn cleanup_failed_fresh_ublk_table(recover_ids: Option<&[i32]>, ublk_json_path: Option<&Path>) {
    if recover_ids.is_none()
        && let Some(path) = ublk_json_path
    {
        let _ = remove_ublk_table_locked(path);
    }
}

fn spawn_all_vdevs(
    backend: &dyn UblkCtrlBackend,
    boot: &coordinator::CoordinatorBoot,
    recover_ids: Option<&[i32]>,
    expected_vdevs: &[ExpectedVdev],
    pool_guid_hex: &str,
    config_hash_hex: &str,
    ublk_json_path: Option<&Path>,
) -> Result<(Vec<VdevInfo>, Vec<JoinHandle<()>>, bool)> {
    let mut vdevs = Vec::with_capacity(boot.vdevs.len());
    let mut dev_threads = Vec::with_capacity(boot.vdevs.len());
    let mut user_recovery_unavailable = false;
    let read_only = boot.read_only;

    for (i, vspec) in boot.vdevs.iter().enumerate() {
        let label = &vspec.label;
        let size = vspec.size_bytes;
        let io_align = vspec.io_align;
        let recover_dev_id = recover_ids.map(|ids| ids[i]);
        let bridge = match QueueBridge::new() {
            Ok(b) => b,
            Err(e) => {
                teardown_attached_vdevs(backend, &vdevs, &mut dev_threads);
                cleanup_failed_fresh_ublk_table(recover_ids, ublk_json_path);
                return Err(e);
            }
        };
        let coord = boot.handle.clone();
        let guest_telemetry = Arc::new(AtomicIoClassHist::new());
        let thread_telem = guest_telemetry.clone();

        let pre_start_path = ublk_json_path.map(Path::to_path_buf);
        let pre_start_pool = pool_guid_hex.to_string();
        let pre_start_hash = config_hash_hex.to_string();
        let pre_start_expected = expected_vdevs[i].clone();
        let on_pre_start = Box::new(move |dev_id: i32| {
            if let Some(ref path) = pre_start_path {
                let entry = UblkDeviceEntry {
                    label: pre_start_expected.label.clone(),
                    dev_id,
                    size_bytes: pre_start_expected.size_bytes,
                };
                if let Err(e) =
                    record_vdev_in_ublk_table(path, &pre_start_pool, &pre_start_hash, entry)
                {
                    log::warn!(
                        "failed to pre-record vdev {} (dev_id={dev_id}) in {}: {e:#}",
                        pre_start_expected.label,
                        path.display()
                    );
                }
            }
        });

        let SpawnedUblkVdev {
            dev_id,
            user_recovery_unavailable: unavail,
            thread,
        } = match backend.spawn_vdev(
            UblkVdevSpawnParams {
                vdev: i,
                size_bytes: size,
                io_align,
                read_only,
                recover_dev_id,
                coord,
                bridge,
                guest_telemetry: thread_telem,
            },
            on_pre_start,
        ) {
            Ok(res) => res,
            Err(e) => {
                teardown_attached_vdevs(backend, &vdevs, &mut dev_threads);
                cleanup_failed_fresh_ublk_table(recover_ids, ublk_json_path);
                return Err(e);
            }
        };
        user_recovery_unavailable |= unavail;

        vdevs.push(VdevInfo {
            dref: vspec.dref,
            label: label.clone(),
            dev_id,
            bdev_path: PathBuf::from(format!("/dev/ublkb{dev_id}")),
            symlink_path: None,
            size_bytes: size,
            guest_telemetry,
            reattached: recover_dev_id.is_some(),
        });
        if let Some(t) = thread {
            dev_threads.push(t);
        }
    }

    Ok((vdevs, dev_threads, user_recovery_unavailable))
}

#[allow(clippy::too_many_arguments)]
fn spawn_vdev_device<F: FnOnce(i32) + Send + 'static>(
    vdev: usize,
    size: u64,
    io_align: u32,
    read_only: bool,
    recover_dev_id: Option<i32>,
    coord: CoordHandle,
    bridge: Arc<QueueBridge>,
    guest_telemetry: Arc<AtomicIoClassHist>,
    on_pre_start: F,
) -> Result<((i32, bool), JoinHandle<()>)> {
    let lbs_shift = logical_bs_shift_for_io_align(io_align);
    let pbs_shift = lbs_shift.max(12);
    let extra_attrs = if read_only {
        libublk::sys::UBLK_ATTR_READ_ONLY
    } else {
        0
    };
    let mode = match recover_dev_id {
        Some(dev_id) => super::UblkCtrlMode::Recover(dev_id),
        None => super::UblkCtrlMode::FreshWithUserRecovery,
    };
    let spec = super::UblkSpawnSpec {
        thread_name: format!("ferraid-vd{vdev}"),
        dev_name: "ferraid",
        queue_depth: 64,
        mode,
    };
    super::spawn_ublk_device(
        spec,
        move || {
            let tgt_init = move |dev: &mut UblkDev| {
                let tgt = &mut dev.tgt;
                tgt.dev_size = size;
                tgt.params = super::basic_ublk_params(
                    size,
                    dev.dev_info.max_io_buf_bytes,
                    lbs_shift,
                    pbs_shift,
                    pbs_shift,
                    extra_attrs,
                );
                Ok(())
            };
            Ok(super::PreparedUblkTarget {
                tgt_init,
                guard: (),
            })
        },
        move |dev_id, user_recovery_unavailable| {
            // Persist this vdev's `dev_id` into `ublk.json` strictly BEFORE
            // `ctrl.run_target(...)` issues `UBLK_U_CMD_START_DEV` and triggers
            // udev (`ferraid internal udev-link`).
            if !user_recovery_unavailable {
                on_pre_start(dev_id);
            }
        },
        move |qid: u16, dev: &UblkDev| {
            vd_queue_fn(
                qid,
                dev,
                vdev,
                read_only,
                coord.clone(),
                bridge.clone(),
                guest_telemetry.clone(),
            );
        },
        move |_ctrl, dev_id, user_recovery_unavailable| {
            log::info!(
                "vdev {} online as ublk device {} (recovered={}, user_recovery_unavailable={})",
                vdev,
                dev_id,
                recover_dev_id.is_some(),
                user_recovery_unavailable
            );
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_expected() -> Vec<ExpectedVdev> {
        vec![
            ExpectedVdev {
                label: "data-0".into(),
                size_bytes: 16 << 20,
            },
            ExpectedVdev {
                label: "data-1".into(),
                size_bytes: 32 << 20,
            },
        ]
    }

    fn sample_hash() -> String {
        "cc".repeat(16)
    }

    fn sample_table(pool_guid: &str) -> UblkRecoveryTable {
        UblkRecoveryTable {
            schema_version: UBLK_TABLE_SCHEMA_VERSION,
            pool_guid: pool_guid.into(),
            config_hash: sample_hash(),
            recovery_reissue: true,
            devices: vec![
                UblkDeviceEntry {
                    label: "data-0".into(),
                    dev_id: 2,
                    size_bytes: 16 << 20,
                },
                UblkDeviceEntry {
                    label: "data-1".into(),
                    dev_id: 5,
                    size_bytes: 32 << 20,
                },
            ],
        }
    }

    #[test]
    fn validate_recovery_table_accepts_exact_match_and_logical_slot_roundtrip() {
        let dir = crate::test_support::tempdir();
        let ublk_path = dir.path().join("ublk.json");
        let pool_guid = "11".repeat(32);
        let cfg_hash = sample_hash();
        let initial = sample_table(&pool_guid);
        assert_eq!(initial.schema_version, UBLK_TABLE_SCHEMA_VERSION);
        assert_eq!(
            validate_recovery_table(&initial, &pool_guid, &cfg_hash, &sample_expected()),
            RecoveryTableCheck::Valid(vec![2, 5])
        );

        // v3 ublk.json persists logical slot identity + canonical config_hash
        // without denormalizing physical member_guid.
        write_ublk_table(&ublk_path, &initial).unwrap();
        let raw_json = std::fs::read_to_string(&ublk_path).unwrap();
        assert!(
            !raw_json.contains("member_guid"),
            "v3 ublk.json must not denormalize member_guid: {raw_json}"
        );
        let reloaded = read_ublk_table(&ublk_path).unwrap().unwrap();
        assert_eq!(reloaded, initial);
        assert_eq!(
            validate_recovery_table(&reloaded, &pool_guid, &cfg_hash, &sample_expected()),
            RecoveryTableCheck::Valid(vec![initial.devices[0].dev_id, initial.devices[1].dev_id])
        );
        assert_eq!(
            std::fs::read_to_string(&ublk_path).unwrap(),
            raw_json,
            "ublk.json bytes must remain completely unchanged"
        );
    }

    #[test]
    fn validate_recovery_table_rejects_all_invalid_cases() {
        let pool_guid = "11".repeat(32);
        let cfg_hash = sample_hash();
        let exp = sample_expected();

        // Wrong schema version
        let mut t = sample_table(&pool_guid);
        t.schema_version = 99;
        assert!(matches!(
            validate_recovery_table(&t, &pool_guid, &cfg_hash, &exp),
            RecoveryTableCheck::Invalid(_)
        ));

        // Legacy v1 schema (carrying denormalized member_guid) deserializes cleanly
        // so orphan cleanup can still delete quiesced devices, but fails validation.
        let v1_json = serde_json::json!({
            "schema_version": 1,
            "pool_guid": pool_guid,
            "recovery_reissue": true,
            "devices": [
                {
                    "member_guid": "aa".repeat(16),
                    "label": "data-0",
                    "dev_id": 2,
                    "size_bytes": 16u64 << 20,
                },
                {
                    "member_guid": "bb".repeat(16),
                    "label": "data-1",
                    "dev_id": 5,
                    "size_bytes": 32u64 << 20,
                },
            ],
        });
        let v1_table: UblkRecoveryTable = serde_json::from_value(v1_json).unwrap();
        assert_eq!(v1_table.schema_version, 1);
        assert!(matches!(
            validate_recovery_table(&v1_table, &pool_guid, &cfg_hash, &exp),
            RecoveryTableCheck::Invalid(msg) if msg.contains("schema_version 1")
        ));

        // Legacy v2 schema (omitting `config_hash` in JSON) deserializes cleanly
        // so orphan cleanup can still delete quiesced devices, but fails validation.
        let v2_json = serde_json::json!({
            "schema_version": 2,
            "pool_guid": pool_guid,
            "recovery_reissue": true,
            "devices": [
                {
                    "label": "data-0",
                    "dev_id": 2,
                    "size_bytes": 16u64 << 20,
                },
                {
                    "label": "data-1",
                    "dev_id": 5,
                    "size_bytes": 32u64 << 20,
                },
            ],
        });
        let v2_table: UblkRecoveryTable = serde_json::from_value(v2_json).unwrap();
        assert_eq!(v2_table.schema_version, 2);
        assert!(v2_table.config_hash.is_empty());
        assert_eq!(v2_table.devices.len(), 2);
        assert!(matches!(
            validate_recovery_table(&v2_table, &pool_guid, &cfg_hash, &exp),
            RecoveryTableCheck::Invalid(msg) if msg.contains("schema_version 2")
        ));

        // v3 schema omitting `config_hash` in JSON deserializes cleanly for
        // cleanup (`config_hash` defaults to empty), but fails recovery validation.
        let v3_missing_hash_json = serde_json::json!({
            "schema_version": UBLK_TABLE_SCHEMA_VERSION,
            "pool_guid": pool_guid,
            "recovery_reissue": true,
            "devices": [
                {
                    "label": "data-0",
                    "dev_id": 2,
                    "size_bytes": 16u64 << 20,
                },
                {
                    "label": "data-1",
                    "dev_id": 5,
                    "size_bytes": 32u64 << 20,
                },
            ],
        });
        let v3_missing_hash: UblkRecoveryTable =
            serde_json::from_value(v3_missing_hash_json).unwrap();
        assert_eq!(v3_missing_hash.schema_version, UBLK_TABLE_SCHEMA_VERSION);
        assert!(v3_missing_hash.config_hash.is_empty());
        assert_eq!(v3_missing_hash.devices.len(), 2);
        assert!(matches!(
            validate_recovery_table(&v3_missing_hash, &pool_guid, &cfg_hash, &exp),
            RecoveryTableCheck::Invalid(msg) if msg.contains("config_hash \"\"")
        ));

        // Config hash mismatch rejected cleanly.
        let mut t = sample_table(&pool_guid);
        t.config_hash = "dd".repeat(16);
        assert!(matches!(
            validate_recovery_table(&t, &pool_guid, &cfg_hash, &exp),
            RecoveryTableCheck::Invalid(msg) if msg.contains("config_hash")
        ));

        // Wrong pool GUID
        let t = sample_table(&"22".repeat(32));
        assert!(matches!(
            validate_recovery_table(&t, &pool_guid, &cfg_hash, &exp),
            RecoveryTableCheck::Invalid(_)
        ));

        // Partial table (missing second vdev)
        let mut t = sample_table(&pool_guid);
        t.devices.pop();
        assert!(matches!(
            validate_recovery_table(&t, &pool_guid, &cfg_hash, &exp),
            RecoveryTableCheck::Invalid(_)
        ));

        // Label mismatch
        let mut t = sample_table(&pool_guid);
        t.devices[1].label = "data-2".into();
        assert!(matches!(
            validate_recovery_table(&t, &pool_guid, &cfg_hash, &exp),
            RecoveryTableCheck::Invalid(msg) if msg.contains("slot 1 label")
        ));

        // Size mismatch
        let mut t = sample_table(&pool_guid);
        t.devices[1].size_bytes += 4096;
        assert!(matches!(
            validate_recovery_table(&t, &pool_guid, &cfg_hash, &exp),
            RecoveryTableCheck::Invalid(_)
        ));

        // Duplicate dev_id
        let mut t = sample_table(&pool_guid);
        t.devices[1].dev_id = t.devices[0].dev_id;
        assert!(matches!(
            validate_recovery_table(&t, &pool_guid, &cfg_hash, &exp),
            RecoveryTableCheck::Invalid(_)
        ));

        // Negative dev_id
        let mut t = sample_table(&pool_guid);
        t.devices[0].dev_id = -1;
        assert!(matches!(
            validate_recovery_table(&t, &pool_guid, &cfg_hash, &exp),
            RecoveryTableCheck::Invalid(_)
        ));
    }

    #[test]
    fn verify_quiesced_vdev_params_checks_state_size_ro_and_lbs() {
        let quiesced = libublk::sys::UBLK_S_DEV_QUIESCED as u16;
        let live = libublk::sys::UBLK_S_DEV_LIVE as u16;
        let size = 16u64 << 20;

        let make_params = |dev_bytes: u64, ro: bool, lbs_shift: u8| {
            let mut attrs = libublk::sys::UBLK_ATTR_VOLATILE_CACHE;
            if ro {
                attrs |= libublk::sys::UBLK_ATTR_READ_ONLY;
            }
            libublk::sys::ublk_params {
                types: libublk::sys::UBLK_PARAM_TYPE_BASIC,
                basic: libublk::sys::ublk_param_basic {
                    attrs,
                    logical_bs_shift: lbs_shift,
                    dev_sectors: dev_bytes >> 9,
                    ..Default::default()
                },
                ..Default::default()
            }
        };

        // Exact matches (R/W 512 and R/O 4096) succeed.
        let rw_512 = make_params(size, false, 9);
        assert!(verify_quiesced_vdev_params(0, quiesced, &rw_512, size, false, 512).is_ok());

        let ro_4k = make_params(size, true, 12);
        assert!(verify_quiesced_vdev_params(1, quiesced, &ro_4k, size, true, 4096).is_ok());

        // Non-quiesced state rejected.
        assert!(
            verify_quiesced_vdev_params(0, live, &rw_512, size, false, 512)
                .unwrap_err()
                .contains("UBLK_S_DEV_QUIESCED")
        );

        // Size mismatch rejected.
        assert!(
            verify_quiesced_vdev_params(0, quiesced, &rw_512, size + 4096, false, 512)
                .unwrap_err()
                .contains("kernel size")
        );

        // Read-only mismatch rejected in both directions.
        assert!(
            verify_quiesced_vdev_params(0, quiesced, &rw_512, size, true, 512)
                .unwrap_err()
                .contains("read_only")
        );
        assert!(
            verify_quiesced_vdev_params(1, quiesced, &ro_4k, size, false, 4096)
                .unwrap_err()
                .contains("read_only")
        );

        // Logical block size mismatch rejected in both directions.
        assert!(
            verify_quiesced_vdev_params(0, quiesced, &rw_512, size, false, 4096)
                .unwrap_err()
                .contains("logical_bs_shift")
        );
        assert!(
            verify_quiesced_vdev_params(1, quiesced, &ro_4k, size, true, 512)
                .unwrap_err()
                .contains("logical_bs_shift")
        );
    }

    #[test]
    fn record_vdev_in_ublk_table_records_incrementally_and_preserves_siblings() {
        let dir = crate::test_support::tempdir();
        let ublk_path = dir.path().join("ublk.json");
        let pool_guid = "11".repeat(32);
        let cfg_hash = sample_hash();

        // First vdev recorded before START_DEV creates the table immediately.
        let e0 = UblkDeviceEntry {
            label: "data-0".into(),
            dev_id: 2,
            size_bytes: 16 << 20,
        };
        record_vdev_in_ublk_table(&ublk_path, &pool_guid, &cfg_hash, e0.clone()).unwrap();
        let t1 = read_ublk_table(&ublk_path).unwrap().unwrap();
        assert_eq!(t1.config_hash, cfg_hash);
        assert_eq!(t1.devices, vec![e0.clone()]);

        // Second vdev appends while preserving the first.
        let e1 = UblkDeviceEntry {
            label: "data-1".into(),
            dev_id: 5,
            size_bytes: 32 << 20,
        };
        record_vdev_in_ublk_table(&ublk_path, &pool_guid, &cfg_hash, e1.clone()).unwrap();
        let t2 = read_ublk_table(&ublk_path).unwrap().unwrap();
        assert_eq!(t2.devices, vec![e0.clone(), e1.clone()]);

        // Upserting data-0 by label updates it in place and preserves sibling data-1.
        let e0_updated = UblkDeviceEntry {
            label: "data-0".into(),
            dev_id: 9,
            size_bytes: 24 << 20,
        };
        record_vdev_in_ublk_table(&ublk_path, &pool_guid, &cfg_hash, e0_updated.clone()).unwrap();
        let t3 = read_ublk_table(&ublk_path).unwrap().unwrap();
        assert_eq!(t3.devices, vec![e0_updated, e1]);

        // Cleanup on fresh failure removes partial table; recovery leaves it intact.
        cleanup_failed_fresh_ublk_table(Some(&[2, 5]), Some(&ublk_path));
        assert!(ublk_path.exists());
        cleanup_failed_fresh_ublk_table(None, Some(&ublk_path));
        assert!(!ublk_path.exists());
    }

    #[test]
    fn classify_pump_read_retries_eintr_eagain_and_fails_fatal() {
        use libublk::UblkError;
        assert_eq!(classify_pump_read(&Ok(8)), PumpReadAction::Deliver);
        assert_eq!(classify_pump_read(&Ok(-libc::EINTR)), PumpReadAction::Retry);
        assert_eq!(
            classify_pump_read(&Ok(-libc::EAGAIN)),
            PumpReadAction::Retry
        );
        assert_eq!(
            classify_pump_read(&Err(UblkError::UringIOError(-libc::EINTR))),
            PumpReadAction::Retry
        );
        assert_eq!(
            classify_pump_read(&Err(UblkError::OtherError(-libc::EAGAIN))),
            PumpReadAction::Retry
        );
        assert_eq!(
            classify_pump_read(&Err(UblkError::IOError(std::io::Error::from_raw_os_error(
                libc::EINTR
            )))),
            PumpReadAction::Retry
        );
        assert_eq!(classify_pump_read(&Ok(0)), PumpReadAction::Fatal);
        assert_eq!(classify_pump_read(&Ok(4)), PumpReadAction::Fatal);
        assert_eq!(classify_pump_read(&Ok(-libc::EBADF)), PumpReadAction::Fatal);
        assert_eq!(
            classify_pump_read(&Err(UblkError::QueueIsDown)),
            PumpReadAction::Fatal
        );
        assert_eq!(
            classify_pump_read(&Err(UblkError::UringIOError(-libc::EIO))),
            PumpReadAction::Fatal
        );
    }

    #[test]
    fn reply_router_fail_parked_wakes_pending_tags_with_eio_and_preserves_delivered() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::task::Wake;

        struct CountWake(AtomicUsize);
        impl Wake for CountWake {
            fn wake(self: Arc<Self>) {
                self.0.fetch_add(1, Ordering::SeqCst);
            }
        }

        let router = ReplyRouter::new(4);
        let w0 = Arc::new(CountWake(AtomicUsize::new(0)));
        let w1 = Arc::new(CountWake(AtomicUsize::new(0)));
        let waker0 = Waker::from(w0.clone());
        let waker1 = Waker::from(w1.clone());

        // Park tag 0 and tag 1; deliver a valid completion to tag 2 beforehand.
        let mut fut0 = Box::pin(TagReply {
            router: &router,
            tag: 0,
        });
        let mut fut1 = Box::pin(TagReply {
            router: &router,
            tag: 1,
        });
        let mut cx0 = TaskContext::from_waker(&waker0);
        let mut cx1 = TaskContext::from_waker(&waker1);
        assert!(matches!(fut0.as_mut().poll(&mut cx0), Poll::Pending));
        assert!(matches!(fut1.as_mut().poll(&mut cx1), Poll::Pending));

        router.deliver(IoReply {
            tag: 2,
            result: 4096,
            data: None,
        });

        // Fatal pump failure wakes parked tags 0 and 1 with -EIO while keeping
        // tag 2's already-delivered reply intact.
        router.fail_parked(-libc::EIO);
        assert!(router.is_failed());
        assert_eq!(w0.0.load(Ordering::SeqCst), 1);
        assert_eq!(w1.0.load(Ordering::SeqCst), 1);

        match fut0.as_mut().poll(&mut cx0) {
            Poll::Ready(r) => {
                assert_eq!(r.tag, 0);
                assert_eq!(r.result, -libc::EIO);
            }
            Poll::Pending => panic!("tag 0 should resolve with -EIO"),
        }
        match fut1.as_mut().poll(&mut cx1) {
            Poll::Ready(r) => {
                assert_eq!(r.tag, 1);
                assert_eq!(r.result, -libc::EIO);
            }
            Poll::Pending => panic!("tag 1 should resolve with -EIO"),
        }

        let mut fut2 = Box::pin(TagReply {
            router: &router,
            tag: 2,
        });
        match fut2.as_mut().poll(&mut cx0) {
            Poll::Ready(r) => assert_eq!(r.result, 4096),
            Poll::Pending => panic!("tag 2 should keep delivered reply"),
        }

        // Any tag polled after pump failure resolves immediately with -EIO.
        let mut fut3 = Box::pin(TagReply {
            router: &router,
            tag: 3,
        });
        match fut3.as_mut().poll(&mut cx0) {
            Poll::Ready(r) => {
                assert_eq!(r.tag, 3);
                assert_eq!(r.result, -libc::EIO);
            }
            Poll::Pending => panic!("tag 3 must not park on dead pump"),
        }
    }
}
