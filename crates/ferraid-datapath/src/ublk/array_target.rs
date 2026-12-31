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
use std::collections::{BTreeMap, BTreeSet};
use std::future::Future;
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::rc::Rc;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicI32, Ordering};
use std::task::{Context as TaskContext, Poll, Waker};
use std::thread::JoinHandle;
use std::time::Instant;

use anyhow::{Context, Result};
#[cfg(any(test, feature = "test-utils"))]
use ferraid_core::array::OpKind;
use ferraid_core::blockdev::{PooledBuf, ScratchPool};
use ferraid_core::disk_ref::DiskRef;
use ferraid_core::meta::ArrayMeta;
use ferraid_proto::rpc::{EventKind, Severity, StopPhaseKind};
use ferraid_proto::status::{
    ArrayStatus, CompletedJob, JobHandle, JobOutcome, JobPollStatus, OpProgress,
};
use io_uring::{opcode, types};
use libublk::ctrl::UblkCtrl;
use libublk::io::{UblkDev, UblkQueue};
use libublk::uring_async::ublk_submit_sqe_async;

use crate::coordinator::{
    self, AttachedVdevBinding, CoordHandle, CoordMsg, IoReply, QueueBridge, VdevOp,
};
use crate::disk::pool_lock::{
    UBLK_TABLE_SCHEMA_VERSION, UblkConfigHashMode, UblkDeviceEntry, UblkRecoveryTable,
    ensure_member_symlink, read_ublk_table, remove_pool_symlinks_for_pool,
    remove_ublk_device_locked, remove_ublk_table_locked, upsert_ublk_device_locked,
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

#[inline]
fn build_vdev_op_for_ublk(
    op: u32,
    off: u64,
    bytes: u64,
    read_only: bool,
    pump_failed: bool,
    io_buf: &[u8],
    pool: &Rc<RefCell<ScratchPool>>,
) -> std::result::Result<VdevOp, i32> {
    if read_only
        && matches!(
            op,
            libublk::sys::UBLK_IO_OP_WRITE
                | libublk::sys::UBLK_IO_OP_DISCARD
                | libublk::sys::UBLK_IO_OP_WRITE_ZEROES
        )
    {
        return Err(-libc::EROFS);
    }

    if pump_failed {
        return Err(-libc::EIO);
    }

    if bytes > io_buf.len() as u64 {
        log::warn!(
            "ublk op {op} len {} exceeds max_io_buf_bytes {}",
            bytes,
            io_buf.len()
        );
        return Err(-libc::EINVAL);
    }

    match op {
        libublk::sys::UBLK_IO_OP_READ => {
            let pooled = ScratchPool::take_pooled(pool, bytes as usize);
            Ok(VdevOp::Read {
                off,
                buf: pooled.into_inner(),
            })
        }
        libublk::sys::UBLK_IO_OP_WRITE => {
            let mut pooled = ScratchPool::take_pooled(pool, bytes as usize);
            pooled
                .as_mut_slice()
                .copy_from_slice(&io_buf[..bytes as usize]);
            Ok(VdevOp::Write {
                off,
                data: pooled.into_inner(),
            })
        }
        libublk::sys::UBLK_IO_OP_FLUSH => Ok(VdevOp::Flush),
        _ => {
            log::warn!("unsupported ublk op: {op}");
            Err(-libc::EINVAL)
        }
    }
}

impl super::UblkIoHandler for VdQueueHandler {
    fn spawn_aux<'dev>(&self, exe: &smol::LocalExecutor<'dev>) {
        exe.spawn(vd_pump_task(self.bridge.clone(), self.router.clone()))
            .detach();
    }

    async fn handle_io(&self, q: &UblkQueue<'_>, tag: u16, io_buf: &mut [u8]) -> i32 {
        let t0 = Instant::now();
        let (op, off, bytes) = super::decode_ublk_iod(q.get_iod(tag));

        let vop = match build_vdev_op_for_ublk(
            op,
            off,
            bytes,
            self.read_only,
            self.router.is_failed(),
            io_buf,
            &self.pool,
        ) {
            Ok(vop) => vop,
            Err(errno) => return errno,
        };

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
            libublk::sys::UBLK_IO_OP_READ => self.guest_telemetry.record_read_us(elapsed_us),
            libublk::sys::UBLK_IO_OP_WRITE => self.guest_telemetry.record_write_us(elapsed_us),
            libublk::sys::UBLK_IO_OP_FLUSH => self.guest_telemetry.record_flush_us(elapsed_us),
            _ => {}
        }
        reply.result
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

#[inline]
fn apply_pump_read_result(
    res: &std::result::Result<i32, libublk::UblkError>,
    bridge: &QueueBridge,
    router: &ReplyRouter,
) -> bool {
    match classify_pump_read(res) {
        PumpReadAction::Deliver | PumpReadAction::Retry => {
            for reply in bridge.drain() {
                router.deliver(reply);
            }
            true
        }
        PumpReadAction::Fatal => {
            log::warn!("queue pump eventfd read ended: {res:?}");
            for reply in bridge.drain() {
                router.deliver(reply);
            }
            router.fail_parked(-libc::EIO);
            false
        }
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
        if !apply_pump_read_result(&res, &bridge, &router) {
            return;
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
}

impl VdevInfo {
    fn to_binding(&self) -> AttachedVdevBinding {
        AttachedVdevBinding {
            dref: self.dref,
            label: self.label.clone(),
            dev_id: self.dev_id,
            bdev_path: self.bdev_path.display().to_string(),
            symlink_path: self.symlink_path.as_ref().map(|p| p.display().to_string()),
            size_bytes: self.size_bytes,
            guest_telemetry: self.guest_telemetry.clone(),
        }
    }
}

fn try_attach_member_symlink(
    symlink_base_dir: Option<&Path>,
    pool_name: &str,
    pool_guid_hex: &str,
    vdev: &mut VdevInfo,
) {
    let Some(base) = symlink_base_dir else {
        return;
    };
    match ensure_member_symlink(base, pool_name, &vdev.label, &vdev.bdev_path, pool_guid_hex) {
        Ok(link) => vdev.symlink_path = Some(link),
        Err(e) => log::warn!(
            "failed to create member symlink for {}/{}: {e:#}",
            pool_name,
            vdev.label
        ),
    }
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

/// Pure validation of a persisted [`UblkRecoveryTable`] against the assembled
/// pool's GUID, canonical `ArrayMeta` `config_hash`, and expected
/// `expose_at_boot` data vdevs (schema version, pool GUID, config hash, exact
/// count, label matching, byte length, non-negative distinct `dev_id`s).
///
/// Returns `dev_id`s ordered 1:1 with `expected_vdevs`. A mismatched
/// `config_hash` or device set fails recovery (forcing clean teardown + fresh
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
            "ublk.json has {} device(s) but pool has {} exposed data vdev(s)",
            table.devices.len(),
            expected_vdevs.len()
        ));
    }
    let mut seen_ids = BTreeSet::new();
    let mut by_label: BTreeMap<&str, &UblkDeviceEntry> = BTreeMap::new();
    for (idx, entry) in table.devices.iter().enumerate() {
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
        if by_label.insert(entry.label.as_str(), entry).is_some() {
            return RecoveryTableCheck::Invalid(format!(
                "ublk.json contains duplicate label {}",
                entry.label
            ));
        }
    }
    let mut ids = Vec::with_capacity(expected_vdevs.len());
    for (idx, exp) in expected_vdevs.iter().enumerate() {
        let Some(entry) = by_label.get(exp.label.as_str()).copied() else {
            return RecoveryTableCheck::Invalid(format!(
                "ublk.json missing expected vdev label {} (exposed slot {idx})",
                exp.label
            ));
        };
        if entry.size_bytes != exp.size_bytes {
            return RecoveryTableCheck::Invalid(format!(
                "ublk.json vdev {} size_bytes {} != expected {}",
                entry.label, entry.size_bytes, exp.size_bytes
            ));
        }
        ids.push(entry.dev_id);
    }
    RecoveryTableCheck::Valid(ids)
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
    let expected_lbs_shift = super::logical_bs_shift_for_io_align(expected_io_align);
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

#[cfg(any(test, feature = "test-utils"))]
pub use super::mock::{MockUblkDev, MockUblkDevState, MockUblkKernel};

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

type DelErrors = Vec<(i32, libublk::UblkError)>;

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
) -> (usize, usize, DelErrors) {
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
    let mut del_errors: DelErrors = Vec::new();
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

fn format_del_errors(pool_guid: &str, noun: &str, mut del_errors: DelErrors) -> anyhow::Error {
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
    err.context(format!(
        "failed to delete {failed_count} {noun} for pool {pool_guid} ({detail}); \
         keeping ublk.json intact for retry"
    ))
}

fn teardown_attached_vdevs(
    backend: &dyn UblkCtrlBackend,
    vdevs: &[VdevInfo],
    dev_threads: &mut Vec<JoinHandle<()>>,
) -> DelErrors {
    let kill_ids: Vec<i32> = vdevs.iter().map(|v| v.dev_id).collect();
    // Run Pass 2 `del_dev` across ALL vdevs after joining queue threads:
    // - Reattached (`UBLK_DEV_F_RECOVER_DEV`) devices require explicit deletion
    //   after joining.
    // - Fresh (`UBLK_DEV_F_ADD_DEV`) devices already ran `del_dev_async_with_fallback`
    //   inside `spawn_ublk_device_with_teardown`; if that succeeded, `del_dev`
    //   returns `-ENODEV`/`-ENOENT` (ignored as already gone), and if it failed
    //   (e.g. `EBUSY`/`EPERM`), Pass 2 retries and surfaces any remaining error so
    //   callers keep `ublk.json` intact.
    let (_, _, del_errors) = teardown_ublk_devices(backend, &kill_ids, &kill_ids, || {
        for t in dev_threads.drain(..) {
            let _ = t.join();
        }
    });
    del_errors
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
    force_delete_quiesced_vdevs_report(&KernelUblkBackend, table).0
}

/// Like `force_delete_quiesced_vdevs`, returning an error if any device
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
    let (deleted, del_errors) = force_delete_quiesced_vdevs_report(backend, table);
    if !del_errors.is_empty() {
        return Err(format_del_errors(
            &table.pool_guid,
            "quiesced ublk device(s)",
            del_errors,
        ));
    }
    Ok(deleted)
}

fn force_delete_quiesced_vdevs_report(
    backend: &dyn UblkCtrlBackend,
    table: &UblkRecoveryTable,
) -> (usize, DelErrors) {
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
    /// The adopted (or latest late-attached) config document.
    pub meta: ArrayMeta,
    /// Its committed seqno.
    pub seqno: u64,
    /// Canonical `ArrayMeta` `config_hash` matching `self.meta`.
    config_hash_hex: String,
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
    late_attach_rx: coordinator::LateAttachReceiver,
    backend: Arc<dyn UblkCtrlBackend>,
    #[cfg(any(test, feature = "test-utils"))]
    pending_rebuild: std::sync::Mutex<Option<JobHandle>>,
}

/// Poll a specific background job `handle` (`(kind, boot_id, job_id)`) until
/// it completes, returning its [`CompletedJob`].
///
/// Fails explicitly via [`ferraid_proto::status::JobPollError`] on `boot_id`
/// change or missing / superseded `job_id`. Terminal job failures are returned
/// in [`CompletedJob::terminal`] so callers can either bail (e.g.
/// [`ArrayHandle::wait_job`]) or map to CLI exit classes.
pub fn poll_job_to_completion(
    handle: JobHandle,
    interval: std::time::Duration,
    mut poll_status: impl FnMut() -> Result<(u64, ArrayStatus)>,
    mut on_progress: impl FnMut(&OpProgress),
) -> Result<CompletedJob> {
    loop {
        let (boot_id, status) = poll_status()?;
        match status.poll_job(boot_id, handle)? {
            JobPollStatus::Running(active) => {
                on_progress(active);
                if !interval.is_zero() {
                    std::thread::sleep(interval);
                }
            }
            JobPollStatus::Completed(completed) => {
                return Ok(completed.clone());
            }
        }
    }
}

fn ensure_job_succeeded(kind_name: &str, completed: CompletedJob) -> Result<CompletedJob> {
    if let Some(e) = completed.error_message() {
        match &completed.outcome {
            JobOutcome::Rebuild { disk, .. } => {
                anyhow::bail!("rebuild of {disk} failed: {e}");
            }
            JobOutcome::SyncParity { disks, .. } => {
                anyhow::bail!("parity sync of {disks} failed: {e}");
            }
            JobOutcome::Scrub { report } => {
                anyhow::bail!(
                    "scrub failed after {} of {} bytes: {e}",
                    report.progress.cursor,
                    report.progress.total
                );
            }
            JobOutcome::Verify { report } => {
                anyhow::bail!(
                    "verify failed after {} of {} bytes: {e}",
                    report.progress.cursor,
                    report.progress.total
                );
            }
            _ => anyhow::bail!("{kind_name} failed: {e}"),
        }
    }
    Ok(completed)
}

impl ArrayHandle {
    pub fn vdevs(&self) -> &[VdevInfo] {
        &self.vdevs
    }

    pub fn coord(&self) -> &CoordHandle {
        &self.coord
    }

    /// Raw file descriptor of the dedicated non-blocking late-attach eventfd
    /// (for `libc::poll` alongside the signal/stop `wake_fd` in `PoolService`).
    pub fn late_attach_fd(&self) -> i32 {
        self.late_attach_rx.eventfd_raw()
    }

    /// Non-blockingly drain the late-attach eventfd and return all queued
    /// [`coordinator::LateAttachRequest`]s in FIFO order.
    pub fn drain_late_attach_requests(&self) -> Vec<coordinator::LateAttachRequest> {
        self.late_attach_rx.drain_eventfd_and_recv()
    }

    /// Attach a single late-cleared data vdev from `req`, updating stored
    /// `meta`/`seqno`/`config_hash_hex`, persisting fresh `ublk.json` strictly
    /// before `START_DEV`, unconditionally registering `(VdevInfo, JoinHandle)`
    /// for stop-race teardown safety, and (when `!stopping`) creating its
    /// symlink and notifying `ferraid-coord` via `CoordMsg::AddVdev`.
    ///
    /// Returns `Ok(Some(vdev_idx))` when newly attached and published while
    /// `!stopping`, or `Ok(None)` when skipped (duplicate or stopping).
    pub fn attach_late_vdev(
        &mut self,
        req: coordinator::LateAttachRequest,
        stopping: &AtomicBool,
    ) -> Result<Option<usize>> {
        if req.seqno >= self.seqno {
            self.meta = req.meta;
            self.seqno = req.seqno;
            self.config_hash_hex = req.config_hash_hex;
        }

        if self.vdevs.iter().any(|v| v.dref == req.vdev.dref) {
            return Ok(None);
        }
        if stopping.load(Ordering::Acquire) {
            return Ok(None);
        }

        let pool_guid_hex = self.meta.array_guid.to_hex();
        let pre_start_path = (!self.user_recovery_unavailable)
            .then_some(self.ublk_json_path.as_deref())
            .flatten();
        let (vdev_info, thread, unavail) = spawn_one_vdev_with_rollback(
            &*self.backend,
            &self.coord,
            &req.vdev,
            self.read_only,
            None,
            pre_start_path,
            &pool_guid_hex,
            UblkConfigHashMode::PreserveOrInit(self.config_hash_hex.clone()),
        )
        .map_err(|(e, del_errors)| {
            if del_errors.is_empty() {
                e
            } else {
                let del_err = format_del_errors(&pool_guid_hex, "ublk device(s)", del_errors);
                log::warn!("{del_err:#}");
                e.context(format!("{del_err:#}"))
            }
        })?;
        self.user_recovery_unavailable |= unavail;

        // STOP-RACE GUARD: unconditionally append `(VdevInfo, JoinHandle)` into
        // `ArrayHandle::{vdevs, dev_threads}` BEFORE re-checking `stopping` so
        // `do_stop_with_phases()` always tears down every spawned ublk device
        // and queue thread cleanly in two-phase `kill_dev -> join -> del_dev` order.
        let dref = vdev_info.dref;
        let dev_id = vdev_info.dev_id;
        self.vdevs.push(vdev_info);
        self.vdevs.sort_by_key(|v| match v.dref {
            DiskRef::Data(i) => i,
            DiskRef::Parity(j) => j,
        });
        if let Some(t) = thread {
            self.dev_threads.push(t);
        }

        let idx = self
            .vdevs
            .iter()
            .position(|v| v.dref == dref)
            .expect("just inserted vdev");
        if stopping.load(Ordering::Acquire) {
            log::info!(
                "late-attach of {} (ublk {dev_id}) raced with stop; deferring teardown to stop path",
                self.vdevs[idx].label
            );
            return Ok(None);
        }

        try_attach_member_symlink(
            self.symlink_base_dir.as_deref(),
            &self.meta.array_name,
            &pool_guid_hex,
            &mut self.vdevs[idx],
        );

        self.coord.add_vdev(self.vdevs[idx].to_binding());
        log::info!(
            "late-attached vdev {} as {} (config seqno {})",
            self.vdevs[idx].label,
            self.vdevs[idx].bdev_path.display(),
            self.seqno
        );
        Ok(Some(idx))
    }

    /// Non-blockingly poll and attach any pending late-attach requests (helper
    /// for `ferraid-test`'s `ArrayRig` and host unit tests that bypass
    /// `PoolService`'s 2-fd poll loop).
    pub fn try_poll_late_attach(&mut self) -> Result<usize> {
        let not_stopping = AtomicBool::new(false);
        let mut attached = 0usize;
        for req in self.drain_late_attach_requests() {
            if self.attach_late_vdev(req, &not_stopping)?.is_some() {
                attached += 1;
            }
        }
        Ok(attached)
    }

    /// Current array status document.
    pub fn status(&self) -> Result<ArrayStatus> {
        self.coord.status()
    }

    /// Administratively fail the member named `disk`.
    pub fn fail(&self, disk: &str) -> Result<()> {
        self.coord.fail(disk.to_string())
    }

    /// Replace the failed member named `disk` with a fresh backing device at
    /// `path`; the rebuild runs in the background.
    pub fn replace(&self, disk: &str, path: &Path) -> Result<JobHandle> {
        let handle = self.coord.replace(disk.to_string(), path.to_path_buf())?;
        #[cfg(any(test, feature = "test-utils"))]
        {
            *self
                .pending_rebuild
                .lock()
                .unwrap_or_else(|e| e.into_inner()) = Some(handle);
        }
        Ok(handle)
    }

    /// Rebuild the failed member named `disk` onto its OWN recorded device.
    pub fn reattach(&self, disk: &str) -> Result<JobHandle> {
        let handle = self.coord.reattach(disk.to_string())?;
        #[cfg(any(test, feature = "test-utils"))]
        {
            *self
                .pending_rebuild
                .lock()
                .unwrap_or_else(|e| e.into_inner()) = Some(handle);
        }
        Ok(handle)
    }

    /// Wait for the specific background job identified by `handle` (`(kind,
    /// boot_id, job_id)`) to complete (bailing on a recorded job failure).
    pub fn wait_job(&self, handle: JobHandle) -> Result<CompletedJob> {
        #[cfg(any(test, feature = "test-utils"))]
        if matches!(handle.kind, OpKind::Rebuild | OpKind::SyncParity) {
            let mut pending = self
                .pending_rebuild
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            if *pending == Some(handle) {
                *pending = None;
            }
        }
        let completed = poll_job_to_completion(
            handle,
            std::time::Duration::from_millis(50),
            || Ok((self.coord.peek().boot_id(), self.coord.status()?)),
            |_progress| {},
        )?;
        ensure_job_succeeded(handle.kind.name(), completed)
    }

    /// Wait for the in-flight rebuild (or the unawaited rebuild started via
    /// [`Self::replace`] / [`Self::reattach`]) to complete.
    ///
    /// Returns `Err` when idle rather than returning a stale earlier
    /// [`CompletedJob`].
    #[cfg(any(test, feature = "test-utils"))]
    pub fn wait_rebuild(&self) -> Result<CompletedJob> {
        let handle = match self
            .pending_rebuild
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take()
        {
            Some(h) => h,
            None => {
                let snap = self.coord.status()?;
                let op = snap
                    .op(OpKind::Rebuild)
                    .or_else(|| snap.op(OpKind::SyncParity))
                    .ok_or_else(|| anyhow::anyhow!("no rebuild job is currently running"))?;
                op.handle()
            }
        };
        self.wait_job(handle)
    }

    /// Start a background scrub.
    pub(crate) fn scrub_start(&self) -> Result<JobHandle> {
        self.coord.scrub()
    }

    /// Run a scrub to completion.
    pub fn scrub(&self) -> Result<CompletedJob> {
        let handle = self.scrub_start()?;
        self.wait_job(handle)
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

        let mut teardown_del_errors = Vec::new();
        if !self.vdevs.is_empty() {
            on_phase(
                StopPhaseKind::DrainingUblk,
                &format!("draining {} ublk device(s)", self.vdevs.len()),
            );
            log::info!("stop: draining ublk queue threads");
            teardown_del_errors =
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
            let ublk_del_err = if teardown_del_errors.is_empty() {
                if let Some(ref ublk_path) = self.ublk_json_path
                    && let Err(e) = remove_ublk_table_locked(ublk_path)
                {
                    log::warn!("failed to remove {}: {e:#}", ublk_path.display());
                }
                None
            } else {
                let err = format_del_errors(
                    &self.meta.array_guid.to_hex(),
                    "ublk device(s)",
                    teardown_del_errors,
                );
                log::warn!("{err:#}");
                Some(err)
            };
            if let Some(ref sym_base) = self.symlink_base_dir
                && let Err(e) = remove_pool_symlinks_for_pool(
                    sym_base,
                    &live_pool_name,
                    &self.meta.array_guid.to_hex(),
                )
            {
                log::warn!(
                    "failed to remove pool symlinks for {}: {e:#}",
                    live_pool_name
                );
            }

            settled?;
            if let Some(err) = ublk_del_err {
                return Err(err);
            }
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
pub fn start_array_with_options(opts: coordinator::StartOptions) -> Result<ArrayHandle> {
    let boot = coordinator::spawn_with_options(opts)?;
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
///   orphaned quiesced devices via `force_delete_quiesced_vdevs`, removes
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
/// production [`KernelUblkBackend`] and host-tier `MockUblkKernel` execute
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
    let boot_exposed_vdevs: Vec<&coordinator::VdevSpec> =
        boot.vdevs.iter().filter(|v| v.expose_at_boot).collect();
    let expected_vdevs: Vec<ExpectedVdev> = boot_exposed_vdevs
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
                        for (&dev_id, vspec) in ids.iter().zip(boot_exposed_vdevs.iter()) {
                            if let Err(e) = probe_quiesced_vdev(
                                &*backend,
                                dev_id,
                                vspec.size_bytes,
                                boot.read_only,
                                vspec.io_align,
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
        let (deleted, del_errors) = maybe_table
            .as_ref()
            .map(|table| force_delete_quiesced_vdevs_report(&*backend, table))
            .unwrap_or_else(|| (0, Vec::new()));
        if !del_errors.is_empty() {
            let err = format_del_errors(&pool_guid_hex, "quiesced ublk device(s)", del_errors);
            log::error!("stale/partial ublk.json ({reason}): {err:#}");
            boot.handle.shutdown();
            let _ = boot.join.join();
            return Err(err);
        }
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
    //    fall back to fresh creation (retaining `ublk.json` and bailing if any
    //    quiesced device fails deletion with a non-`ENODEV`/`ENOENT` error).
    let mut attach_result = if let Some((ref table, ref ids)) = recover_state {
        match spawn_all_vdevs(
            &*backend,
            &boot,
            &boot_exposed_vdevs,
            Some(ids),
            &pool_guid_hex,
            &config_hash_hex,
            ublk_json_path.as_deref(),
        ) {
            Ok(attached) => Some(attached),
            Err(e) => {
                log::warn!(
                    "UBLK_F_USER_RECOVERY reattach failed ({e:#}); deleting quiesced devices and falling back to fresh vdevs"
                );
                let (_, del_errors) = force_delete_quiesced_vdevs_report(&*backend, table);
                if !del_errors.is_empty() {
                    let err =
                        format_del_errors(&pool_guid_hex, "quiesced ublk device(s)", del_errors);
                    log::error!("ublk user-recovery fallback cleanup failed: {err:#}");
                    boot.handle.shutdown();
                    let _ = boot.join.join();
                    return Err(err);
                }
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
                &boot_exposed_vdevs,
                None,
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
    for v in &mut vdevs {
        try_attach_member_symlink(
            symlink_base_dir.as_deref(),
            &boot.meta.array_name,
            &pool_guid_hex,
            v,
        );
    }

    // 4. Each vdev was already recorded into `ublk.json` pre-start; remove any
    //    partial table only if the kernel lacked `UBLK_F_USER_RECOVERY`.
    if user_recovery_unavailable && let Some(ref path) = ublk_json_path {
        let _ = remove_ublk_table_locked(path);
    }

    // 5. Register vdevs & guest telemetry handles with the coordinator.
    let bindings: Vec<AttachedVdevBinding> = vdevs.iter().map(VdevInfo::to_binding).collect();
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
        config_hash_hex,
        read_only: boot.read_only,
        user_recovery_unavailable,
        reattached_vdevs,
        ublk_json_path,
        symlink_base_dir,
        late_attach_rx: boot.late_attach_rx,
        backend,
        #[cfg(any(test, feature = "test-utils"))]
        pending_rebuild: std::sync::Mutex::new(None),
    })
}

fn cleanup_failed_fresh_ublk_table(recover_ids: Option<&[i32]>, ublk_json_path: Option<&Path>) {
    if recover_ids.is_none()
        && let Some(path) = ublk_json_path
    {
        let _ = remove_ublk_table_locked(path);
    }
}

type SpawnOneResult =
    std::result::Result<(VdevInfo, Option<JoinHandle<()>>, bool), (anyhow::Error, DelErrors)>;

/// Spawn or user-recover a single ublk data vdev, persisting `(label, dev_id,
/// size_bytes)` into `ublk.json` strictly before `UBLK_U_CMD_START_DEV` and
/// rolling back any freshly created device + dead `ublk.json` entry if
/// `START_DEV` fails after `on_pre_start`.
#[allow(clippy::too_many_arguments)]
fn spawn_one_vdev_with_rollback(
    backend: &dyn UblkCtrlBackend,
    coord: &CoordHandle,
    vspec: &coordinator::VdevSpec,
    read_only: bool,
    recover_dev_id: Option<i32>,
    ublk_json_path: Option<&Path>,
    pool_guid_hex: &str,
    hash_mode: UblkConfigHashMode,
) -> SpawnOneResult {
    let DiskRef::Data(core_idx) = vspec.dref else {
        return Err((
            anyhow::anyhow!("non-data vdev spec {:?}", vspec.dref),
            Vec::new(),
        ));
    };
    let bridge = QueueBridge::new().map_err(|e| (e, Vec::new()))?;
    let guest_telemetry = Arc::new(AtomicIoClassHist::new());
    let thread_telem = guest_telemetry.clone();

    let pre_started_dev_id = Arc::new(AtomicI32::new(-1));
    let pre_started_flag = Arc::clone(&pre_started_dev_id);
    let pre_start_path = ublk_json_path.map(Path::to_path_buf);
    let pre_start_guid = pool_guid_hex.to_string();
    let pre_start_label = vspec.label.clone();
    let pre_start_size = vspec.size_bytes;
    let on_pre_start: Box<dyn FnOnce(i32) + Send> = Box::new(move |dev_id: i32| {
        pre_started_flag.store(dev_id, Ordering::Release);
        if let Some(ref path) = pre_start_path {
            let entry = UblkDeviceEntry {
                label: pre_start_label.clone(),
                dev_id,
                size_bytes: pre_start_size,
            };
            if let Err(e) = upsert_ublk_device_locked(path, &pre_start_guid, &hash_mode, entry) {
                log::warn!(
                    "failed to pre-record vdev {pre_start_label} (dev_id={dev_id}) in {}: {e:#}",
                    path.display()
                );
            }
        }
    });

    let SpawnedUblkVdev {
        dev_id,
        user_recovery_unavailable,
        thread,
    } = match backend.spawn_vdev(
        UblkVdevSpawnParams {
            vdev: core_idx as usize,
            size_bytes: vspec.size_bytes,
            io_align: vspec.io_align,
            read_only,
            recover_dev_id,
            coord: coord.clone(),
            bridge,
            guest_telemetry: thread_telem,
        },
        on_pre_start,
    ) {
        Ok(res) => res,
        Err(e) => {
            let failed_id = pre_started_dev_id.load(Ordering::Acquire);
            if recover_dev_id.is_none() && failed_id >= 0 {
                let (_, _, del_errors) =
                    teardown_ublk_devices(backend, &[failed_id], &[failed_id], || {});
                if !del_errors.is_empty() {
                    return Err((e, del_errors));
                }
                // Kernel device deleted cleanly: roll back the dead
                // pre-recorded entry from `ublk.json` so future
                // `UBLK_F_USER_RECOVERY` restarts are never poisoned.
                if let Some(path) = ublk_json_path
                    && let Err(rm_err) =
                        remove_ublk_device_locked(path, pool_guid_hex, &vspec.label, failed_id)
                {
                    log::warn!(
                        "failed to remove failed vdev entry {} (dev_id={failed_id}) from {}: {rm_err:#}",
                        vspec.label,
                        path.display()
                    );
                }
            }
            return Err((e, Vec::new()));
        }
    };

    let info = VdevInfo {
        dref: vspec.dref,
        label: vspec.label.clone(),
        dev_id,
        bdev_path: PathBuf::from(format!("/dev/ublkb{dev_id}")),
        symlink_path: None,
        size_bytes: vspec.size_bytes,
        guest_telemetry,
    };
    Ok((info, thread, user_recovery_unavailable))
}

#[allow(clippy::too_many_arguments)]
fn spawn_all_vdevs(
    backend: &dyn UblkCtrlBackend,
    boot: &coordinator::CoordinatorBoot,
    exposed_vdevs: &[&coordinator::VdevSpec],
    recover_ids: Option<&[i32]>,
    pool_guid_hex: &str,
    config_hash_hex: &str,
    ublk_json_path: Option<&Path>,
) -> Result<(Vec<VdevInfo>, Vec<JoinHandle<()>>, bool)> {
    let mut vdevs = Vec::with_capacity(exposed_vdevs.len());
    let mut dev_threads = Vec::with_capacity(exposed_vdevs.len());
    let mut user_recovery_unavailable = false;

    for (exposed_idx, &vspec) in exposed_vdevs.iter().enumerate() {
        let recover_dev_id = recover_ids.map(|ids| ids[exposed_idx]);
        let (vdev_info, thread, unavail) = match spawn_one_vdev_with_rollback(
            backend,
            &boot.handle,
            vspec,
            boot.read_only,
            recover_dev_id,
            ublk_json_path,
            pool_guid_hex,
            UblkConfigHashMode::Overwrite(config_hash_hex.to_string()),
        ) {
            Ok(res) => res,
            Err((e, failed_del_errors)) => {
                let mut del_errors = teardown_attached_vdevs(backend, &vdevs, &mut dev_threads);
                del_errors.extend(failed_del_errors);
                if del_errors.is_empty() {
                    cleanup_failed_fresh_ublk_table(recover_ids, ublk_json_path);
                    return Err(e);
                }
                let del_err = format_del_errors(pool_guid_hex, "ublk device(s)", del_errors);
                log::warn!("{del_err:#}");
                return Err(e.context(format!("{del_err:#}")));
            }
        };
        user_recovery_unavailable |= unavail;
        vdevs.push(vdev_info);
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
    super::spawn_ublk_device_with_teardown(
        spec,
        move || {
            let tgt_init = move |dev: &mut UblkDev| {
                let tgt = &mut dev.tgt;
                tgt.dev_size = size;
                tgt.params = super::basic_ublk_params_for_io_align(
                    size,
                    dev.dev_info.max_io_buf_bytes,
                    io_align,
                    read_only,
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
        move |dev_id, err| {
            log::warn!("vdev {vdev} (ublk {dev_id}) async teardown delete failed: {err}");
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::disk::pool_lock::write_ublk_table;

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
            RecoveryTableCheck::Invalid(msg) if msg.contains("data-1")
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

        // Duplicate label (distinct dev_ids)
        let mut t = sample_table(&pool_guid);
        t.devices[1].label = t.devices[0].label.clone();
        assert!(matches!(
            validate_recovery_table(&t, &pool_guid, &cfg_hash, &exp),
            RecoveryTableCheck::Invalid(msg) if msg.contains("duplicate label data-0")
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
        upsert_ublk_device_locked(
            &ublk_path,
            &pool_guid,
            &UblkConfigHashMode::Overwrite(cfg_hash.clone()),
            e0.clone(),
        )
        .unwrap();
        let t1 = read_ublk_table(&ublk_path).unwrap().unwrap();
        assert_eq!(t1.config_hash, cfg_hash);
        assert_eq!(t1.devices, vec![e0.clone()]);

        // Second vdev appends while preserving the first.
        let e1 = UblkDeviceEntry {
            label: "data-1".into(),
            dev_id: 5,
            size_bytes: 32 << 20,
        };
        upsert_ublk_device_locked(
            &ublk_path,
            &pool_guid,
            &UblkConfigHashMode::Overwrite(cfg_hash.clone()),
            e1.clone(),
        )
        .unwrap();
        let t2 = read_ublk_table(&ublk_path).unwrap().unwrap();
        assert_eq!(t2.devices, vec![e0.clone(), e1.clone()]);

        // Upserting data-0 by label updates it in place and preserves sibling data-1.
        let e0_updated = UblkDeviceEntry {
            label: "data-0".into(),
            dev_id: 9,
            size_bytes: 24 << 20,
        };
        upsert_ublk_device_locked(
            &ublk_path,
            &pool_guid,
            &UblkConfigHashMode::Overwrite(cfg_hash),
            e0_updated.clone(),
        )
        .unwrap();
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

    #[test]
    fn del_dev_ebusy_retains_ublk_json_across_recovery_fallback_stop_and_spawn_rollback() {
        use crate::coordinator::{StartOptions, spawn_with_options};

        struct FailSecondSpawnBackend {
            inner: Arc<MockUblkKernel>,
        }

        impl UblkCtrlBackend for FailSecondSpawnBackend {
            fn read_dev_state_and_params(
                &self,
                dev_id: i32,
            ) -> std::result::Result<(u16, libublk::sys::ublk_params), String> {
                self.inner.read_dev_state_and_params(dev_id)
            }

            fn spawn_vdev(
                &self,
                params: UblkVdevSpawnParams,
                on_pre_start: Box<dyn FnOnce(i32) + Send>,
            ) -> Result<SpawnedUblkVdev> {
                if params.vdev == 1 {
                    anyhow::bail!("injected spawn_vdev failure on vdev 1");
                }
                self.inner.spawn_vdev(params, on_pre_start)
            }

            fn kill_dev(&self, dev_id: i32) -> std::result::Result<(), libublk::UblkError> {
                self.inner.kill_dev(dev_id)
            }

            fn del_dev(&self, dev_id: i32) -> std::result::Result<(), libublk::UblkError> {
                self.inner.del_dev(dev_id)
            }
        }

        let (dir, ublk_path, ctx, _devs, pools_dir, _pool_guid) = setup_mock_ublk_pool("ublkpool");
        let scan_dir = dir.path().to_path_buf();
        let boot_coord = || {
            let mut opts = StartOptions::for_pool("ublkpool");
            opts.host_config_dir = Some(pools_dir.clone());
            opts.scan = crate::disk::probe::ScanConfig::only_dir(&scan_dir);
            let boot = spawn_with_options(opts).unwrap();
            let outcome = boot.waiter.wait().unwrap();
            (boot, outcome)
        };
        let make_ctx = || UblkRecoveryContext {
            ublk_json_path: ctx.ublk_json_path.clone(),
            symlink_base_dir: ctx.symlink_base_dir.clone(),
        };
        let _ = dir;

        // 1. `spawn_all_vdevs` rollback with EBUSY on del_dev(0) MUST retain `ublk.json`.
        {
            let mock = MockUblkKernel::new();
            mock.inject_fail_del_once(0, -libc::EBUSY);
            let (boot, outcome) = boot_coord();
            let backend: Arc<dyn UblkCtrlBackend> = Arc::new(FailSecondSpawnBackend {
                inner: mock.clone(),
            });
            let err =
                attach_or_recover_vdevs_with_backend(boot, outcome, Some(make_ctx()), backend)
                    .err()
                    .expect("spawn_all_vdevs must fail on vdev 1");
            assert!(
                ublk_path.exists(),
                "spawn_all_vdevs rollback with EBUSY del_dev must retain ublk.json ({err:#})"
            );
            let tbl = read_ublk_table(&ublk_path).unwrap().unwrap();
            assert_eq!(tbl.devices.len(), 1);
            assert_eq!(tbl.devices[0].dev_id, 0);
            remove_ublk_table_locked(&ublk_path).unwrap();

            // Control: when rollback del_dev succeeds, fresh ublk.json IS cleaned up.
            let mock_ok = MockUblkKernel::new();
            let (boot, outcome) = boot_coord();
            let backend_ok: Arc<dyn UblkCtrlBackend> =
                Arc::new(FailSecondSpawnBackend { inner: mock_ok });
            assert!(
                attach_or_recover_vdevs_with_backend(boot, outcome, Some(make_ctx()), backend_ok)
                    .is_err()
            );
            assert!(
                !ublk_path.exists(),
                "clean fresh spawn_all_vdevs rollback should remove ublk.json"
            );
        }

        // 2. Stale/partial recovery table fallback with EBUSY on del_dev MUST retain `ublk.json`.
        {
            let mock = MockUblkKernel::new();
            let (boot, outcome) = boot_coord();
            let handle =
                attach_or_recover_vdevs_with_backend(boot, outcome, Some(make_ctx()), mock.clone())
                    .unwrap();
            let dev0 = handle.vdevs()[0].dev_id;
            let dev1 = handle.vdevs()[1].dev_id;
            let orig_json = std::fs::read_to_string(&ublk_path).unwrap();

            handle.simulate_sigkill_for_test();
            mock.sigkill_pool();
            assert!(mock.drop_quiesced_device(dev1));
            mock.inject_fail_del_once(dev0, -libc::EBUSY);

            let (boot2, outcome2) = boot_coord();
            let err = attach_or_recover_vdevs_with_backend(
                boot2,
                outcome2,
                Some(make_ctx()),
                mock.clone(),
            )
            .err()
            .expect("stale fallback with EBUSY del_dev must fail");
            assert!(
                ublk_path.exists(),
                "stale fallback EBUSY must retain ublk.json ({err:#})"
            );
            assert_eq!(std::fs::read_to_string(&ublk_path).unwrap(), orig_json);

            // Retry after EBUSY clears succeeds and cleans up the orphaned quiesced dev.
            let (boot3, outcome3) = boot_coord();
            let handle3 = attach_or_recover_vdevs_with_backend(
                boot3,
                outcome3,
                Some(make_ctx()),
                mock.clone(),
            )
            .unwrap();
            assert_eq!(mock.quiesced_count(), 0);
            handle3.stop().unwrap();
            assert!(!ublk_path.exists());
        }

        // 3. Mid-recovery failure fallback with EBUSY on del_dev MUST retain `ublk.json`.
        {
            let mock = MockUblkKernel::new();
            let (boot, outcome) = boot_coord();
            let handle =
                attach_or_recover_vdevs_with_backend(boot, outcome, Some(make_ctx()), mock.clone())
                    .unwrap();
            let dev1 = handle.vdevs()[1].dev_id;
            let orig_json = std::fs::read_to_string(&ublk_path).unwrap();

            handle.simulate_sigkill_for_test();
            mock.sigkill_pool();
            mock.inject_fail_recover_for(dev1);
            mock.inject_fail_del_once(dev1, -libc::EBUSY);

            let (boot2, outcome2) = boot_coord();
            let err = attach_or_recover_vdevs_with_backend(
                boot2,
                outcome2,
                Some(make_ctx()),
                mock.clone(),
            )
            .err()
            .expect("mid-recovery fallback with EBUSY del_dev must fail");
            assert!(
                ublk_path.exists(),
                "mid-recovery fallback EBUSY must retain ublk.json ({err:#})"
            );
            assert_eq!(std::fs::read_to_string(&ublk_path).unwrap(), orig_json);

            // Clean up before next scenario.
            let (boot3, outcome3) = boot_coord();
            let handle3 = attach_or_recover_vdevs_with_backend(
                boot3,
                outcome3,
                Some(make_ctx()),
                mock.clone(),
            )
            .unwrap();
            handle3.stop().unwrap();
            assert!(!ublk_path.exists());
        }

        // 4. `do_stop_with_phases` with EBUSY on del_dev MUST retain `ublk.json` and
        //    surface an error without emitting `StopPhaseKind::Complete` (both fresh & reattached).
        {
            let mock = MockUblkKernel::new();
            let (boot, outcome) = boot_coord();
            let handle =
                attach_or_recover_vdevs_with_backend(boot, outcome, Some(make_ctx()), mock.clone())
                    .unwrap();
            let dev0 = handle.vdevs()[0].dev_id;
            let orig_json = std::fs::read_to_string(&ublk_path).unwrap();

            // First test reattached stop path (`SIGKILL` -> seamless recover -> stop with EBUSY).
            handle.simulate_sigkill_for_test();
            mock.sigkill_pool();
            let (boot2, outcome2) = boot_coord();
            let recovered = attach_or_recover_vdevs_with_backend(
                boot2,
                outcome2,
                Some(make_ctx()),
                mock.clone(),
            )
            .unwrap();
            assert_eq!(recovered.reattached_vdevs, 2);
            mock.inject_fail_del_once(dev0, -libc::EBUSY);

            let mut phases = Vec::new();
            let err = recovered
                .stop_with_phases(|p, _| phases.push(p))
                .expect_err("stop_with_phases with EBUSY del_dev must fail");
            assert!(
                !phases.contains(&StopPhaseKind::Complete),
                "stop_with_phases must not emit Complete on del_dev EBUSY: {phases:?}"
            );
            assert!(
                ublk_path.exists(),
                "do_stop_with_phases EBUSY must retain ublk.json ({err:#})"
            );
            assert_eq!(std::fs::read_to_string(&ublk_path).unwrap(), orig_json);

            // Also test fresh-boot stop path with EBUSY del_dev.
            let mock_fresh = MockUblkKernel::new();
            remove_ublk_table_locked(&ublk_path).unwrap();
            let (boot3, outcome3) = boot_coord();
            let fresh = attach_or_recover_vdevs_with_backend(
                boot3,
                outcome3,
                Some(make_ctx()),
                mock_fresh.clone(),
            )
            .unwrap();
            let fdev0 = fresh.vdevs()[0].dev_id;
            let fresh_json = std::fs::read_to_string(&ublk_path).unwrap();
            mock_fresh.inject_fail_del_once(fdev0, -libc::EBUSY);

            let mut fresh_phases = Vec::new();
            let ferr = fresh
                .stop_with_phases(|p, _| fresh_phases.push(p))
                .expect_err("fresh stop_with_phases with EBUSY del_dev must fail");
            assert!(!fresh_phases.contains(&StopPhaseKind::Complete));
            assert!(
                ublk_path.exists(),
                "fresh do_stop_with_phases EBUSY must retain ublk.json ({ferr:#})"
            );
            assert_eq!(std::fs::read_to_string(&ublk_path).unwrap(), fresh_json);
        }
    }

    #[test]
    fn poll_job_to_completion_enforces_exact_boot_id_and_job_id() {
        use ferraid_core::array::{ArrayStats, OpUnit, Progress, ScrubReport};
        use ferraid_core::meta::Guid;
        use ferraid_proto::status::{
            ArrayState, JobTerminalState, LiveJobSnapshot, MetadataStatus, WindowedRate,
        };
        use std::collections::VecDeque;

        let mk_status = |ops: Vec<OpProgress>, recent_jobs: Vec<CompletedJob>| ArrayStatus {
            array_name: "tank".into(),
            array_guid: Guid([0x11; 16]),
            config_seqno: 1,
            state: ArrayState::Healthy,
            stats: ArrayStats::default(),
            dirty_regions: 0,
            members: Vec::new(),
            ops,
            recent_jobs,
            region_size: 65536,
            parity_cover: 65536,
            metadata: MetadataStatus::default(),
            read_only: false,
            intent_degraded_members: Vec::new(),
            warnings: Vec::new(),
        };
        let mk_scrub_op = |boot_id: u64, job_id: u64, cursor: u64| OpProgress {
            boot_id,
            job_id,
            snapshot: LiveJobSnapshot::Scrub(ScrubReport {
                progress: Progress {
                    kind: OpKind::Scrub,
                    unit: OpUnit::Bytes,
                    cursor,
                    total: 10 * 4096,
                    done: false,
                },
                clean_bytes: cursor,
                repaired_parity: 0,
                repaired_bytes: 0,
                repairs: Default::default(),
                aborted: false,
            }),
            elapsed_ms: 100,
            rate: WindowedRate::default(),
            paused: false,
            cancellable: true,
        };
        let mk_scrub_done = |boot_id: u64, job_id: u64, terminal: JobTerminalState| CompletedJob {
            boot_id,
            job_id,
            outcome: JobOutcome::Scrub {
                report: ScrubReport {
                    progress: Progress {
                        kind: OpKind::Scrub,
                        unit: OpUnit::Bytes,
                        cursor: 10 * 4096,
                        total: 10 * 4096,
                        done: terminal.is_ok(),
                    },
                    clean_bytes: 10 * 4096,
                    repaired_parity: 0,
                    repaired_bytes: 0,
                    repairs: Default::default(),
                    aborted: terminal.is_aborted(),
                },
            },
            terminal,
            duration_ms: 50,
            finished_at_unix_ms: 1_000,
        };

        let target = JobHandle::new(OpKind::Scrub, 10, 5);

        // 1. boot_id flip rejects even if new boot has a CompletedJob with job_id == 5.
        let mut polls = VecDeque::from([
            (10, mk_status(vec![mk_scrub_op(10, 5, 8192)], vec![])),
            (
                11,
                mk_status(
                    vec![],
                    vec![mk_scrub_done(11, 5, JobTerminalState::Succeeded)],
                ),
            ),
        ]);
        let mut seen = Vec::new();
        let err = poll_job_to_completion(
            target,
            std::time::Duration::ZERO,
            || Ok(polls.pop_front().expect("scripted poll")),
            |p| seen.push(p.progress().cursor),
        )
        .unwrap_err();
        assert_eq!(seen, vec![8192]);
        assert_eq!(
            err.downcast_ref::<ferraid_proto::status::JobPollError>(),
            Some(&ferraid_proto::status::JobPollError::BootIdChanged {
                handle: target,
                observed_boot_id: 11,
            })
        );

        // 2. Superseded job_id (job #6 running, job #5 absent, stale prior job #4 in recent_jobs)
        //    MUST reject instead of waiting for job #6 or returning stale job #4.
        let mut polls = VecDeque::from([(
            10,
            mk_status(
                vec![mk_scrub_op(10, 6, 4096)],
                vec![mk_scrub_done(10, 4, JobTerminalState::Succeeded)],
            ),
        )]);
        let err = poll_job_to_completion(
            target,
            std::time::Duration::ZERO,
            || Ok(polls.pop_front().expect("scripted poll")),
            |_| {},
        )
        .unwrap_err();
        assert_eq!(
            err.downcast_ref::<ferraid_proto::status::JobPollError>(),
            Some(&ferraid_proto::status::JobPollError::Superseded {
                handle: target,
                by_job_id: 6,
            })
        );

        // 3. Cancelled + restarted where job #5 IS recorded as Cancelled while job #6 runs
        //    returns exact job #5 (Cancelled), never waiting for or returning job #6.
        let mut polls = VecDeque::from([(
            10,
            mk_status(
                vec![mk_scrub_op(10, 6, 4096)],
                vec![mk_scrub_done(10, 5, JobTerminalState::Cancelled)],
            ),
        )]);
        let done = poll_job_to_completion(
            target,
            std::time::Duration::ZERO,
            || Ok(polls.pop_front().expect("scripted poll")),
            |_| {},
        )
        .unwrap();
        assert_eq!(done.handle(), target);
        assert_eq!(done.terminal, JobTerminalState::Cancelled);

        // 4. Idle with only a prior job #4 in recent_jobs MUST reject.
        let mut polls = VecDeque::from([(
            10,
            mk_status(
                vec![],
                vec![mk_scrub_done(10, 4, JobTerminalState::Succeeded)],
            ),
        )]);
        let err = poll_job_to_completion(
            target,
            std::time::Duration::ZERO,
            || Ok(polls.pop_front().expect("scripted poll")),
            |_| {},
        )
        .unwrap_err();
        assert_eq!(
            err.downcast_ref::<ferraid_proto::status::JobPollError>(),
            Some(&ferraid_proto::status::JobPollError::Missing { handle: target })
        );
    }

    #[test]
    fn array_handle_wait_rebuild_rejects_idle_after_earlier_completed_rebuild() {
        use crate::coordinator::{StartOptions, spawn_with_options};

        let (dir, _ublk_path, _ctx, _devs, pools_dir, _pool_guid) = setup_mock_ublk_pool("waitreb");
        let mut opts = StartOptions::for_pool("waitreb");
        opts.host_config_dir = Some(pools_dir);
        opts.scan = crate::disk::probe::ScanConfig::only_dir(dir.path());
        let boot = spawn_with_options(opts).unwrap();
        let boot_id = boot.boot_id;
        let outcome = boot.waiter.wait().unwrap();
        let handle =
            attach_or_recover_vdevs_with_backend(boot, outcome, None, MockUblkKernel::new())
                .unwrap();

        // 1. Fresh idle array: `wait_rebuild()` MUST fail explicitly.
        assert!(
            handle.wait_rebuild().is_err(),
            "wait_rebuild() must return Err when no rebuild has run"
        );

        // 2. Fail + reattach data-0 -> `wait_rebuild()` matches exact (boot_id, job_id).
        handle.fail("data-0").unwrap();
        let reb_handle = handle.reattach("data-0").unwrap();
        assert_eq!(reb_handle.kind, OpKind::Rebuild);
        assert_eq!(reb_handle.boot_id, boot_id);
        assert!(reb_handle.job_id >= 2);
        let completed = handle.wait_rebuild().unwrap();
        assert_eq!(completed.handle(), reb_handle);
        assert!(completed.ok());

        // 3. Array is now idle with the earlier completed rebuild in `recent_jobs`:
        //    calling `wait_rebuild()` again MUST return Err instead of the stale CompletedJob!
        let st = handle.status().unwrap();
        assert!(st.op(OpKind::Rebuild).is_none());
        assert_eq!(
            st.last_job(OpKind::Rebuild).map(CompletedJob::handle),
            Some(reb_handle)
        );
        let idle_err = handle
            .wait_rebuild()
            .expect_err("wait_rebuild() while idle after completed rebuild must return Err");
        assert!(
            format!("{idle_err:#}").contains("no rebuild job is currently running"),
            "unexpected idle wait_rebuild error: {idle_err:#}"
        );

        // 4. Scrub returns strictly higher monotonic job_id under same boot_id.
        let scrub_done = handle.scrub().unwrap();
        assert_eq!(scrub_done.boot_id, boot_id);
        assert!(scrub_done.job_id > reb_handle.job_id);
        assert!(scrub_done.ok());

        handle.stop().unwrap();
    }

    fn setup_mock_ublk_pool(
        name: &str,
    ) -> (
        tempfile::TempDir,
        PathBuf,
        UblkRecoveryContext,
        Vec<PathBuf>,
        PathBuf,
        ferraid_core::meta::PoolGuid,
    ) {
        use crate::disk::device::{ReadWrite, open_exclusive_backing};
        use crate::disk::host_config::{
            CONFIG_IMG_FILENAME, create_or_ensure_config_img, pool_intent_path,
        };
        use crate::disk::member_format::{
            commit_gpt_member, format_host_intent_file, generate_guid, intent_params_with_epoch,
            plan_gpt_member,
        };
        use crate::test_support::{make_sparse, tempdir};
        use ferraid_core::config_store::{ConfigMirror, ReplicaId};
        use ferraid_core::file_dev::FileDev;
        use ferraid_core::meta::{
            ARRAY_META_FORMAT_VERSION, ConfigPlacement, DEFAULT_IO_ALIGN, MemberMeta, MemberRole,
            MemberState, PoolGuid, PoolName,
        };
        use ferraid_core::parity::{DataSlot, ParityKind};

        let dir = tempdir();
        let pools_dir = dir.path().join("pools");
        let run_dir = dir.path().join("run");
        let sym_dir = dir.path().join("by-ferraid");
        std::fs::create_dir_all(&run_dir).unwrap();
        let ublk_path = run_dir.join("ublk.json");
        let disk_len = 4u64 << 20;
        let region_size = 16u64 << 10;
        let d0 = dir.path().join("d0.img");
        let d1 = dir.path().join("d1.img");
        let p0 = dir.path().join("p0.img");
        for p in [&d0, &d1, &p0] {
            make_sparse(p, disk_len);
        }
        let array_guid = generate_guid().unwrap();
        let mut members = Vec::with_capacity(3);
        let mut replicas = Vec::new();
        let has_cfg = ConfigPlacement::OnDisk.has_disk_config();
        for (i, path) in [&d0, &d1].iter().enumerate() {
            let lock = open_exclusive_backing::<ReadWrite>(path).unwrap();
            let plan = plan_gpt_member(
                path,
                lock.as_backing_ref(),
                MemberRole::Data,
                has_cfg,
                false,
                name,
            )
            .unwrap();
            let fmt = commit_gpt_member(path, &lock, &plan).unwrap();
            replicas.push((
                fmt.meta_slice.unwrap(),
                ReplicaId::Disk(fmt.meta_part_uuid.unwrap()),
            ));
            members.push(MemberMeta::new_data(
                fmt.part_uuid,
                DataSlot::new(i as u8).unwrap(),
                MemberState::Ok,
                fmt.usable_bytes,
                fmt.meta_part_uuid,
            ));
        }
        let parity_cover = members[0].usable_bytes;
        let p_lock = open_exclusive_backing::<ReadWrite>(&p0).unwrap();
        let p_plan = plan_gpt_member(
            &p0,
            p_lock.as_backing_ref(),
            MemberRole::Parity,
            has_cfg,
            false,
            name,
        )
        .unwrap();
        let p_fmt = commit_gpt_member(&p0, &p_lock, &p_plan).unwrap();
        drop(p_lock);
        format_host_intent_file(
            &pool_intent_path(&pools_dir, &array_guid.to_hex(), &p_fmt.part_uuid.to_hex()),
            &intent_params_with_epoch(
                *array_guid.as_bytes(),
                *p_fmt.part_uuid.as_bytes(),
                region_size,
                parity_cover,
                0,
            ),
        )
        .unwrap();
        replicas.push((
            p_fmt.meta_slice.unwrap(),
            ReplicaId::Disk(p_fmt.meta_part_uuid.unwrap()),
        ));
        members.push(MemberMeta::new_parity(
            p_fmt.part_uuid,
            ParityKind::P,
            MemberState::Ok,
            p_fmt.usable_bytes,
            0,
            p_fmt.meta_part_uuid,
            None,
        ));
        let pool_guid = PoolGuid::try_from(array_guid).unwrap();
        let meta = ArrayMeta {
            format_version: ARRAY_META_FORMAT_VERSION,
            config_placement: ConfigPlacement::OnDisk,
            array_guid: pool_guid,
            array_name: PoolName::new(name).unwrap(),
            region_size,
            io_align: DEFAULT_IO_ALIGN,
            members,
        };
        let cfg_img = pools_dir
            .join(array_guid.to_hex())
            .join(CONFIG_IMG_FILENAME);
        create_or_ensure_config_img(&cfg_img).unwrap();
        replicas.push((FileDev::open_locked(&cfg_img).unwrap(), ReplicaId::Host(0)));
        smol::block_on(ConfigMirror::format(replicas, meta)).unwrap();
        let ctx = UblkRecoveryContext {
            ublk_json_path: Some(ublk_path.clone()),
            symlink_base_dir: Some(sym_dir),
        };
        (dir, ublk_path, ctx, vec![d0, d1, p0], pools_dir, pool_guid)
    }

    #[test]
    fn user_recovery_unavailable_removes_ublk_json_clears_active_path_and_warns() {
        use crate::coordinator::{StartOptions, spawn_with_options};

        let (dir, ublk_path, ctx, _devs, pools_dir, _pool_guid) = setup_mock_ublk_pool("norecover");
        let mock = MockUblkKernel::new();
        mock.set_user_recovery_unavailable(true);

        let mut opts = StartOptions::for_pool("norecover");
        opts.host_config_dir = Some(pools_dir);
        opts.scan = crate::disk::probe::ScanConfig::only_dir(dir.path());
        let boot = spawn_with_options(opts).unwrap();
        let outcome = boot.waiter.wait().unwrap();
        let handle = attach_or_recover_vdevs_with_backend(boot, outcome, Some(ctx), mock).unwrap();

        assert!(handle.user_recovery_unavailable);
        assert!(
            !ublk_path.exists(),
            "user_recovery_unavailable must remove ublk.json"
        );
        handle.coord.settle().unwrap();
        let snap = handle.coord.peek().snapshot();
        assert!(snap.user_recovery_unavailable);
        assert!(
            snap.status.warnings.iter().any(|w| matches!(
                w,
                ferraid_proto::status::PoolWarning::UserRecoveryUnavailable
            )),
            "expected PoolWarning::UserRecoveryUnavailable, got {:?}",
            snap.status.warnings
        );
        handle.stop().unwrap();
    }

    #[test]
    fn force_delete_quiesced_vdevs_checked_with_backend_propagates_ebusy_error() {
        use crate::coordinator::{StartOptions, spawn_with_options};
        use crate::disk::pool_lock::PoolLockGuard;

        let (dir, ublk_path, ctx, _devs, pools_dir, pool_guid) = setup_mock_ublk_pool("forcedel");
        let mock = MockUblkKernel::new();
        let mut opts = StartOptions::for_pool("forcedel");
        opts.host_config_dir = Some(pools_dir);
        opts.scan = crate::disk::probe::ScanConfig::only_dir(dir.path());
        let boot = spawn_with_options(opts).unwrap();
        let outcome = boot.waiter.wait().unwrap();
        let handle =
            attach_or_recover_vdevs_with_backend(boot, outcome, Some(ctx), mock.clone()).unwrap();
        let dev0 = handle.vdevs()[0].dev_id;
        let tbl = read_ublk_table(&ublk_path).unwrap().unwrap();
        handle.simulate_sigkill_for_test();
        mock.sigkill_pool();

        let lock_dir = dir.path().join("locks");
        let lock = PoolLockGuard::acquire(&crate::disk::pool_lock::pool_lock_path(
            &lock_dir,
            pool_guid.as_guid(),
        ))
        .unwrap();
        mock.inject_fail_del_once(dev0, -libc::EBUSY);
        let err = force_delete_quiesced_vdevs_checked_with_backend(&tbl, &lock, &*mock)
            .expect_err("EBUSY del_dev must surface error from force_delete_quiesced_vdevs_checked_with_backend");
        assert!(
            format!("{err:#}").contains(&dev0.to_string()),
            "expected failing dev_id in error: {err:#}"
        );
        assert!(ublk_path.exists());
    }

    #[test]
    fn ublk_late_attach_middle_slot_withheld_numeric_sort_recovery_and_stop_race() {
        use crate::coordinator::{StartOptions, TestRebuildGate, spawn_with_options};
        use crate::disk::device::{ReadWrite, open_exclusive_backing};
        use crate::disk::host_config::{
            CONFIG_IMG_FILENAME, create_or_ensure_config_img, pool_intent_path,
        };
        use crate::disk::member_format::{
            commit_gpt_member, format_host_intent_file, generate_guid, intent_params_with_epoch,
            plan_gpt_member,
        };
        use crate::test_support::{make_sparse, tempdir};
        use ferraid_core::blockdev::{AlignedBuf, BlockDev};
        use ferraid_core::config_store::{ConfigMirror, ReplicaId};
        use ferraid_core::file_dev::FileDev;
        use ferraid_core::format::config_page::CONFIG_MIN_BYTES;
        use ferraid_core::meta::{
            ARRAY_META_FORMAT_VERSION, ConfigPlacement, DEFAULT_IO_ALIGN, MemberMeta, MemberRole,
            MemberState, PoolGuid, PoolName,
        };
        use ferraid_core::parity::{DataSlot, ParityKind};
        use std::sync::Mutex;

        // 1. Numeric slot sort check in `upsert_ublk_device_locked`:
        //    `data-10` must sort AFTER `data-2` (NOT lexicographically before it!).
        {
            let dir = tempdir();
            let ublk_path = dir.path().join("ublk.json");
            let pg = "aa".repeat(16);
            let h = sample_hash();
            for (lbl, id) in [("data-10", 10), ("data-2", 2), ("data-0", 0)] {
                upsert_ublk_device_locked(
                    &ublk_path,
                    &pg,
                    &UblkConfigHashMode::Overwrite(h.clone()),
                    UblkDeviceEntry {
                        label: lbl.into(),
                        dev_id: id,
                        size_bytes: 4096,
                    },
                )
                .unwrap();
            }
            let tbl = read_ublk_table(&ublk_path).unwrap().unwrap();
            let labels: Vec<&str> = tbl.devices.iter().map(|d| d.label.as_str()).collect();
            assert_eq!(
                labels,
                vec!["data-0", "data-2", "data-10"],
                "ublk.json devices must sort numerically by slot index, not lexicographically"
            );
        }

        // Wrapper backend recording every spawned `params.vdev` (canonical
        // `DiskRef::Data(core_idx)`) and optionally flipping `stopping` during
        // `spawn_vdev` to exercise the stop-race teardown guard.
        struct RecordingMockBackend {
            inner: Arc<MockUblkKernel>,
            spawned_vdevs: Mutex<Vec<usize>>,
            flip_stopping_on_vdev: Mutex<Option<(usize, Arc<AtomicBool>)>>,
        }
        impl RecordingMockBackend {
            fn new() -> Arc<Self> {
                Arc::new(Self {
                    inner: MockUblkKernel::new(),
                    spawned_vdevs: Mutex::new(Vec::new()),
                    flip_stopping_on_vdev: Mutex::new(None),
                })
            }
            fn take_spawned(&self) -> Vec<usize> {
                std::mem::take(&mut *self.spawned_vdevs.lock().unwrap())
            }
        }
        impl UblkCtrlBackend for RecordingMockBackend {
            fn read_dev_state_and_params(
                &self,
                dev_id: i32,
            ) -> std::result::Result<(u16, libublk::sys::ublk_params), String> {
                self.inner.read_dev_state_and_params(dev_id)
            }
            fn spawn_vdev(
                &self,
                params: UblkVdevSpawnParams,
                on_pre_start: Box<dyn FnOnce(i32) + Send>,
            ) -> Result<SpawnedUblkVdev> {
                let vdev = params.vdev;
                self.spawned_vdevs.lock().unwrap().push(vdev);
                let res = self.inner.spawn_vdev(params, on_pre_start)?;
                if let Some((target_vdev, flag)) = self.flip_stopping_on_vdev.lock().unwrap().take()
                {
                    if target_vdev == vdev {
                        flag.store(true, Ordering::Release);
                    } else {
                        *self.flip_stopping_on_vdev.lock().unwrap() = Some((target_vdev, flag));
                    }
                }
                Ok(res)
            }
            fn kill_dev(&self, dev_id: i32) -> std::result::Result<(), libublk::UblkError> {
                self.inner.kill_dev(dev_id)
            }
            fn del_dev(&self, dev_id: i32) -> std::result::Result<(), libublk::UblkError> {
                self.inner.del_dev(dev_id)
            }
        }

        // Helper building a 3-data + 1-parity pool where middle slot `data-1`
        // is `MemberState::Clearing` (blank P2) and `data-0`/`data-2` are `Ok`.
        let make_mid_clearing_pool = |pool_name: &str| {
            let dir = tempdir();
            let pools_dir = dir.path().join("pools");
            let run_dir = dir.path().join("run");
            let sym_dir = dir.path().join("by-ferraid");
            std::fs::create_dir_all(&run_dir).unwrap();
            let ublk_path = run_dir.join("ublk.json");
            let disk_len = 4u64 << 20;
            let region_size = 64u64 << 10;
            let d0 = dir.path().join("d0.img");
            let d1 = dir.path().join("d1.img");
            let d2 = dir.path().join("d2.img");
            let p0 = dir.path().join("p0.img");
            for p in [&d0, &d1, &d2, &p0] {
                make_sparse(p, disk_len);
            }
            let array_guid = generate_guid().unwrap();
            let mut members = Vec::new();
            let mut replicas = Vec::new();
            for (slot, path, clearing) in [(0u8, &d0, false), (1u8, &d1, true), (2u8, &d2, false)] {
                let lock = open_exclusive_backing::<ReadWrite>(path).unwrap();
                let plan = plan_gpt_member(
                    path,
                    lock.as_backing_ref(),
                    MemberRole::Data,
                    true,
                    false,
                    pool_name,
                )
                .unwrap();
                let fmt = commit_gpt_member(path, &lock, &plan).unwrap();
                if clearing {
                    let meta_slice = fmt.meta_slice.unwrap();
                    let zeros = AlignedBuf::new(CONFIG_MIN_BYTES as usize);
                    smol::block_on(meta_slice.write_at(0, &zeros)).unwrap();
                    smol::block_on(meta_slice.flush()).unwrap();
                } else {
                    replicas.push((
                        fmt.meta_slice.unwrap(),
                        ReplicaId::Disk(fmt.meta_part_uuid.unwrap()),
                    ));
                }
                members.push(MemberMeta::new_data(
                    fmt.part_uuid,
                    DataSlot::new(slot).unwrap(),
                    if clearing {
                        MemberState::Clearing
                    } else {
                        MemberState::Ok
                    },
                    fmt.usable_bytes,
                    fmt.meta_part_uuid,
                ));
            }
            let parity_cover = members[0].usable_bytes;
            let p_lock = open_exclusive_backing::<ReadWrite>(&p0).unwrap();
            let p_plan = plan_gpt_member(
                &p0,
                p_lock.as_backing_ref(),
                MemberRole::Parity,
                true,
                false,
                pool_name,
            )
            .unwrap();
            let p_fmt = commit_gpt_member(&p0, &p_lock, &p_plan).unwrap();
            drop(p_lock);
            format_host_intent_file(
                &pool_intent_path(&pools_dir, &array_guid.to_hex(), &p_fmt.part_uuid.to_hex()),
                &intent_params_with_epoch(
                    *array_guid.as_bytes(),
                    *p_fmt.part_uuid.as_bytes(),
                    region_size,
                    parity_cover,
                    0,
                ),
            )
            .unwrap();
            replicas.push((
                p_fmt.meta_slice.unwrap(),
                ReplicaId::Disk(p_fmt.meta_part_uuid.unwrap()),
            ));
            members.push(MemberMeta::new_parity(
                p_fmt.part_uuid,
                ParityKind::P,
                MemberState::Ok,
                p_fmt.usable_bytes,
                0,
                p_fmt.meta_part_uuid,
                None,
            ));
            let meta = ArrayMeta {
                format_version: ARRAY_META_FORMAT_VERSION,
                config_placement: ConfigPlacement::OnDisk,
                array_guid: PoolGuid::try_from(array_guid).unwrap(),
                array_name: PoolName::new(pool_name).unwrap(),
                region_size,
                io_align: DEFAULT_IO_ALIGN,
                members,
            };
            let cfg_img = pools_dir
                .join(array_guid.to_hex())
                .join(CONFIG_IMG_FILENAME);
            create_or_ensure_config_img(&cfg_img).unwrap();
            replicas.push((FileDev::open_locked(&cfg_img).unwrap(), ReplicaId::Host(0)));
            smol::block_on(ConfigMirror::format(replicas, meta)).unwrap();
            (dir, pools_dir, ublk_path, sym_dir)
        };

        // 2. Middle-slot `data-1` withheld at boot, `UBLK_F_USER_RECOVERY` mid-clear,
        //    late-attach of `data-1`, and `UBLK_F_USER_RECOVERY` post-late-attach!
        {
            let (dir, pools_dir, ublk_path, sym_dir) = make_mid_clearing_pool("midclear");
            let backend = RecordingMockBackend::new();
            let make_ctx = || UblkRecoveryContext {
                ublk_json_path: Some(ublk_path.clone()),
                symlink_base_dir: Some(sym_dir.clone()),
            };

            let gate1 = TestRebuildGate::new_with_steps(1);
            let mut opts1 = StartOptions::for_pool("midclear");
            opts1.host_config_dir = Some(pools_dir.clone());
            opts1.scan = crate::disk::probe::ScanConfig::only_dir(dir.path());
            opts1.test_rebuild_gate = Some(gate1.clone());

            let boot1 = spawn_with_options(opts1).unwrap();
            let out1 = boot1.waiter.wait().unwrap();
            gate1.wait_parked(1);
            let handle1 = attach_or_recover_vdevs_with_backend(
                boot1,
                out1,
                Some(make_ctx()),
                backend.clone(),
            )
            .unwrap();

            // ONLY data-0 (vdev=0) and data-2 (vdev=2, NOT 1!) were exposed at boot!
            assert_eq!(backend.take_spawned(), vec![0, 2]);
            let boot_labels: Vec<&str> = handle1.vdevs().iter().map(|v| v.label.as_str()).collect();
            assert_eq!(boot_labels, vec!["data-0", "data-2"]);
            let ids_mid: Vec<(String, i32)> = handle1
                .vdevs()
                .iter()
                .map(|v| (v.label.clone(), v.dev_id))
                .collect();

            // SIGKILL mid-clear -> `UBLK_F_USER_RECOVERY` seamlessly reattaches [data-0, data-2]!
            handle1.simulate_sigkill_for_test();
            backend.inner.sigkill_pool();

            let gate2 = TestRebuildGate::new_with_steps(1);
            let mut opts2 = StartOptions::for_pool("midclear");
            opts2.host_config_dir = Some(pools_dir.clone());
            opts2.scan = crate::disk::probe::ScanConfig::only_dir(dir.path());
            opts2.test_rebuild_gate = Some(gate2.clone());
            let boot2 = spawn_with_options(opts2).unwrap();
            let out2 = boot2.waiter.wait().unwrap();
            gate2.wait_parked(1);
            let mut handle2 = attach_or_recover_vdevs_with_backend(
                boot2,
                out2,
                Some(make_ctx()),
                backend.clone(),
            )
            .unwrap();
            assert_eq!(handle2.reattached_vdevs, 2);
            assert_eq!(backend.take_spawned(), vec![0, 2]);
            let reattached_mid: Vec<(String, i32)> = handle2
                .vdevs()
                .iter()
                .map(|v| (v.label.clone(), v.dev_id))
                .collect();
            assert_eq!(reattached_mid, ids_mid);

            // Release gate -> ClearJob promotes data-1 -> late-attach attaches data-1 (vdev=1)!
            gate2.release();
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(15);
            loop {
                assert!(std::time::Instant::now() < deadline);
                if handle2.try_poll_late_attach().unwrap() > 0 {
                    break;
                }
                std::thread::sleep(std::time::Duration::from_millis(10));
            }
            assert_eq!(backend.take_spawned(), vec![1]);
            let post_labels: Vec<&str> = handle2.vdevs().iter().map(|v| v.label.as_str()).collect();
            assert_eq!(post_labels, vec!["data-0", "data-1", "data-2"]);
            assert!(sym_dir.join("midclear").join("data-1").is_symlink());
            let tbl = read_ublk_table(&ublk_path).unwrap().unwrap();
            assert_eq!(
                tbl.devices
                    .iter()
                    .map(|d| d.label.as_str())
                    .collect::<Vec<_>>(),
                vec!["data-0", "data-1", "data-2"]
            );
            assert_eq!(
                tbl.config_hash,
                handle2.meta.config_hash_hex().unwrap(),
                "ublk.json config_hash must reflect the freshly promoted ArrayMeta"
            );
            handle2.coord.settle().unwrap();
            assert_eq!(handle2.coord.peek().snapshot().vdevs.len(), 3);

            // SIGKILL post-late-attach -> `UBLK_F_USER_RECOVERY` seamlessly reattaches all 3!
            let ids_post: Vec<(String, i32)> = handle2
                .vdevs()
                .iter()
                .map(|v| (v.label.clone(), v.dev_id))
                .collect();
            handle2.simulate_sigkill_for_test();
            backend.inner.sigkill_pool();

            let mut opts3 = StartOptions::for_pool("midclear");
            opts3.host_config_dir = Some(pools_dir);
            opts3.scan = crate::disk::probe::ScanConfig::only_dir(dir.path());
            let boot3 = spawn_with_options(opts3).unwrap();
            let out3 = boot3.waiter.wait().unwrap();
            let handle3 = attach_or_recover_vdevs_with_backend(
                boot3,
                out3,
                Some(make_ctx()),
                backend.clone(),
            )
            .unwrap();
            assert_eq!(handle3.reattached_vdevs, 3);
            let reattached_post: Vec<(String, i32)> = handle3
                .vdevs()
                .iter()
                .map(|v| (v.label.clone(), v.dev_id))
                .collect();
            assert_eq!(reattached_post, ids_post);
            handle3.stop().unwrap();
            assert_eq!(backend.inner.total_device_count(), 0);
            assert!(!ublk_path.exists());
        }

        // 3. Stop-race guard: `stopping` flips true while `spawn_vdev` is in
        //    flight -> `attach_late_vdev` STILL appends `(VdevInfo, JoinHandle)`
        //    for uniform stop teardown, skips symlink/AddVdev, and `stop()` leaves
        //    0 leaked mock devices!
        {
            let (dir, pools_dir, ublk_path, sym_dir) = make_mid_clearing_pool("stoprace");
            let backend = RecordingMockBackend::new();
            let ctx = UblkRecoveryContext {
                ublk_json_path: Some(ublk_path.clone()),
                symlink_base_dir: Some(sym_dir.clone()),
            };
            let mut opts = StartOptions::for_pool("stoprace");
            opts.host_config_dir = Some(pools_dir);
            opts.scan = crate::disk::probe::ScanConfig::only_dir(dir.path());
            let boot = spawn_with_options(opts).unwrap();
            let out = boot.waiter.wait().unwrap();
            let mut handle =
                attach_or_recover_vdevs_with_backend(boot, out, Some(ctx), backend.clone())
                    .unwrap();

            // Wait until ClearJob enqueues the LateAttachRequest for data-1.
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(15);
            let req = loop {
                assert!(std::time::Instant::now() < deadline);
                let mut reqs = handle.drain_late_attach_requests();
                if let Some(r) = reqs.pop() {
                    break r;
                }
                std::thread::sleep(std::time::Duration::from_millis(10));
            };

            let stopping = Arc::new(AtomicBool::new(false));
            *backend.flip_stopping_on_vdev.lock().unwrap() = Some((1, Arc::clone(&stopping)));
            let res = handle.attach_late_vdev(req, &stopping).unwrap();
            assert_eq!(
                res, None,
                "stop-raced attach_late_vdev must return Ok(None)"
            );
            assert_eq!(
                handle.vdevs().len(),
                3,
                "stop-raced vdev MUST still be registered in ArrayHandle::vdevs for teardown"
            );
            assert!(
                !sym_dir.join("stoprace").join("data-1").exists(),
                "stop-raced late-attach must skip creating member symlink"
            );

            handle.stop().unwrap();
            assert_eq!(
                backend.inner.total_device_count(),
                0,
                "stop() must tear down stop-raced late-attached vdev with zero leaks"
            );
            assert!(!ublk_path.exists());
        }

        // 4. Stale `config_hash` preservation & `START_DEV` failure rollback in
        //    `attach_late_vdev`:
        //    (a) If a newer config commit (`H_{N+1}`) already updated `ublk.json`,
        //        late-attaching an earlier `LateAttachRequest(seqno=N, H_N)` MUST
        //        preserve `H_{N+1}` (never clobbering back to `H_N`) and MUST NOT
        //        regress `handle.seqno`.
        //    (b) If `spawn_vdev` fails AFTER `on_pre_start` recorded `(data-1, dev_id)`
        //        in `ublk.json`, clean teardown removes that dead entry from
        //        `ublk.json` (preserving siblings), while `EBUSY` on `del_dev`
        //        intentionally retains it for `down --force` retry.
        {
            struct FailLateStartAfterPreStart {
                inner: Arc<MockUblkKernel>,
                fail_vdev: Mutex<Option<usize>>,
            }
            impl UblkCtrlBackend for FailLateStartAfterPreStart {
                fn read_dev_state_and_params(
                    &self,
                    dev_id: i32,
                ) -> std::result::Result<(u16, libublk::sys::ublk_params), String> {
                    self.inner.read_dev_state_and_params(dev_id)
                }
                fn spawn_vdev(
                    &self,
                    params: UblkVdevSpawnParams,
                    on_pre_start: Box<dyn FnOnce(i32) + Send>,
                ) -> Result<SpawnedUblkVdev> {
                    let target = *self.fail_vdev.lock().unwrap();
                    let vdev = params.vdev;
                    let spawned = self.inner.spawn_vdev(params, on_pre_start)?;
                    if target == Some(vdev) {
                        anyhow::bail!(
                            "injected START_DEV failure after on_pre_start on vdev {vdev}"
                        );
                    }
                    Ok(spawned)
                }
                fn kill_dev(&self, dev_id: i32) -> std::result::Result<(), libublk::UblkError> {
                    self.inner.kill_dev(dev_id)
                }
                fn del_dev(&self, dev_id: i32) -> std::result::Result<(), libublk::UblkError> {
                    self.inner.del_dev(dev_id)
                }
            }

            let (dir, pools_dir, ublk_path, sym_dir) = make_mid_clearing_pool("hashroll");
            let inner = MockUblkKernel::new();
            let backend = Arc::new(FailLateStartAfterPreStart {
                inner: inner.clone(),
                fail_vdev: Mutex::new(Some(1)),
            });
            let ctx = UblkRecoveryContext {
                ublk_json_path: Some(ublk_path.clone()),
                symlink_base_dir: Some(sym_dir),
            };
            let mut opts = StartOptions::for_pool("hashroll");
            opts.host_config_dir = Some(pools_dir);
            opts.scan = crate::disk::probe::ScanConfig::only_dir(dir.path());
            let boot = spawn_with_options(opts).unwrap();
            let out = boot.waiter.wait().unwrap();
            let mut handle =
                attach_or_recover_vdevs_with_backend(boot, out, Some(ctx), backend.clone())
                    .unwrap();

            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(15);
            let req = loop {
                assert!(std::time::Instant::now() < deadline);
                let mut reqs = handle.drain_late_attach_requests();
                if let Some(r) = reqs.pop() {
                    break r;
                }
                std::thread::sleep(std::time::Duration::from_millis(10));
            };

            let not_stopping = AtomicBool::new(false);
            // (b1) START_DEV failure with clean del_dev removes dead entry from ublk.json!
            let err = handle
                .attach_late_vdev(req.clone(), &not_stopping)
                .expect_err("injected START_DEV failure must return Err");
            assert!(format!("{err:#}").contains("START_DEV"));
            let tbl_after_fail = read_ublk_table(&ublk_path).unwrap().unwrap();
            assert_eq!(
                tbl_after_fail
                    .devices
                    .iter()
                    .map(|d| d.label.as_str())
                    .collect::<Vec<_>>(),
                vec!["data-0", "data-2"],
                "failed late-attach START_DEV must remove dead data-1 entry from ublk.json"
            );
            assert_eq!(
                inner.total_device_count(),
                2,
                "failed late-attach kernel device must be deleted cleanly"
            );

            // (a) Trigger a REAL newer config commit (`seqno N+1`, `H_{N+1}`) via
            //     `handle.fail("data-0")` BEFORE calling `attach_late_vdev` with
            //     the older `LateAttachRequest(seqno=N, hash=H_N)`:
            //     `on_pre_start` MUST preserve `H_{N+1}` in `ublk.json`, and
            //     `attach_late_vdev` MUST NOT regress `handle.seqno`!
            handle.fail("data-0").unwrap();
            let newer_seqno = handle.status().unwrap().config_seqno;
            assert!(newer_seqno > req.seqno);
            let deadline_hash = std::time::Instant::now() + std::time::Duration::from_secs(5);
            let newer_hash = loop {
                assert!(std::time::Instant::now() < deadline_hash);
                let h = read_ublk_table(&ublk_path).unwrap().unwrap().config_hash;
                if h != req.config_hash_hex {
                    break h;
                }
                std::thread::sleep(std::time::Duration::from_millis(10));
            };
            handle.seqno = newer_seqno;
            handle.config_hash_hex = newer_hash.clone();
            *backend.fail_vdev.lock().unwrap() = None;

            let attached = handle.attach_late_vdev(req.clone(), &not_stopping).unwrap();
            assert!(attached.is_some());
            assert_eq!(
                handle.seqno, newer_seqno,
                "older LateAttachRequest must not regress handle.seqno"
            );
            assert_eq!(handle.config_hash_hex, newer_hash);
            handle.coord.settle().unwrap();
            let tbl_after_ok = read_ublk_table(&ublk_path).unwrap().unwrap();
            assert_eq!(
                tbl_after_ok.config_hash, newer_hash,
                "late-attach on_pre_start must preserve newer config_hash in ublk.json"
            );
            assert_eq!(
                tbl_after_ok
                    .devices
                    .iter()
                    .map(|d| d.label.as_str())
                    .collect::<Vec<_>>(),
                vec!["data-0", "data-1", "data-2"]
            );

            handle.stop().unwrap();
            assert_eq!(inner.total_device_count(), 0);
            assert!(!ublk_path.exists());
        }
    }

    #[test]
    fn build_vdev_op_for_ublk_validates_ro_pump_failure_bounds_and_opcodes() {
        let pool = Rc::new(RefCell::new(ScratchPool::new(4)));
        let mut io_buf = vec![0xABu8; 4096];
        io_buf[0] = 0x12;
        io_buf[4095] = 0x34;

        // Read-only vdev rejects WRITE, DISCARD, and WRITE_ZEROES with -EROFS,
        // even before checking pump_failed or bounds.
        for op in [
            libublk::sys::UBLK_IO_OP_WRITE,
            libublk::sys::UBLK_IO_OP_DISCARD,
            libublk::sys::UBLK_IO_OP_WRITE_ZEROES,
        ] {
            assert_eq!(
                build_vdev_op_for_ublk(op, 0, 4096, true, false, &io_buf, &pool).err(),
                Some(-libc::EROFS),
                "read-only op {op} must return -EROFS"
            );
        }

        // Read-only vdev still permits READ and FLUSH when pump is healthy.
        match build_vdev_op_for_ublk(
            libublk::sys::UBLK_IO_OP_READ,
            8192,
            4096,
            true,
            false,
            &io_buf,
            &pool,
        )
        .unwrap()
        {
            VdevOp::Read { off, buf } => {
                assert_eq!(off, 8192);
                assert_eq!(buf.len(), 4096);
            }
            _ => panic!("expected VdevOp::Read"),
        }
        assert!(matches!(
            build_vdev_op_for_ublk(
                libublk::sys::UBLK_IO_OP_FLUSH,
                0,
                0,
                true,
                false,
                &io_buf,
                &pool,
            )
            .unwrap(),
            VdevOp::Flush
        ));

        // Dead completion pump short-circuits READ/WRITE/FLUSH with -EIO.
        for op in [
            libublk::sys::UBLK_IO_OP_READ,
            libublk::sys::UBLK_IO_OP_WRITE,
            libublk::sys::UBLK_IO_OP_FLUSH,
        ] {
            assert_eq!(
                build_vdev_op_for_ublk(op, 0, 4096, false, true, &io_buf, &pool).err(),
                Some(-libc::EIO),
                "failed pump must return -EIO for op {op}"
            );
        }

        // Oversize length (`bytes > io_buf.len()`) returns -EINVAL.
        assert_eq!(
            build_vdev_op_for_ublk(
                libublk::sys::UBLK_IO_OP_READ,
                0,
                8192,
                false,
                false,
                &io_buf,
                &pool,
            )
            .err(),
            Some(-libc::EINVAL)
        );

        // Writable WRITE copies guest payload into pooled AlignedBuf.
        match build_vdev_op_for_ublk(
            libublk::sys::UBLK_IO_OP_WRITE,
            4096,
            4096,
            false,
            false,
            &io_buf,
            &pool,
        )
        .unwrap()
        {
            VdevOp::Write { off, data } => {
                assert_eq!(off, 4096);
                assert_eq!(data.as_slice(), io_buf.as_slice());
            }
            _ => panic!("expected VdevOp::Write"),
        }

        // Unsupported opcodes on writable vdev return -EINVAL.
        for op in [
            libublk::sys::UBLK_IO_OP_DISCARD,
            libublk::sys::UBLK_IO_OP_WRITE_ZEROES,
            99,
        ] {
            assert_eq!(
                build_vdev_op_for_ublk(op, 0, 4096, false, false, &io_buf, &pool).err(),
                Some(-libc::EINVAL),
                "unsupported op {op} must return -EINVAL"
            );
        }
    }

    #[test]
    fn apply_pump_read_result_drains_bridge_and_fails_parked_tags_on_fatal() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::task::Wake;

        struct CountWake(AtomicUsize);
        impl Wake for CountWake {
            fn wake(self: Arc<Self>) {
                self.0.fetch_add(1, Ordering::SeqCst);
            }
        }

        let bridge = QueueBridge::new().unwrap();
        let router = ReplyRouter::new(4);
        let w0 = Arc::new(CountWake(AtomicUsize::new(0)));
        let w1 = Arc::new(CountWake(AtomicUsize::new(0)));
        let w2 = Arc::new(CountWake(AtomicUsize::new(0)));
        let waker0 = Waker::from(w0.clone());
        let waker1 = Waker::from(w1.clone());
        let waker2 = Waker::from(w2.clone());

        let mut fut0 = Box::pin(TagReply {
            router: &router,
            tag: 0,
        });
        let mut fut1 = Box::pin(TagReply {
            router: &router,
            tag: 1,
        });
        let mut fut2 = Box::pin(TagReply {
            router: &router,
            tag: 2,
        });
        assert!(matches!(
            fut0.as_mut().poll(&mut TaskContext::from_waker(&waker0)),
            Poll::Pending
        ));
        assert!(matches!(
            fut1.as_mut().poll(&mut TaskContext::from_waker(&waker1)),
            Poll::Pending
        ));
        assert!(matches!(
            fut2.as_mut().poll(&mut TaskContext::from_waker(&waker2)),
            Poll::Pending
        ));

        // 1. Deliver: drains queued reply for tag 0 and keeps pump running.
        bridge.complete(IoReply {
            tag: 0,
            result: 4096,
            data: None,
        });
        assert!(apply_pump_read_result(&Ok(8), &bridge, &router));
        assert!(!router.is_failed());
        assert_eq!(w0.0.load(Ordering::SeqCst), 1);
        match fut0.as_mut().poll(&mut TaskContext::from_waker(&waker0)) {
            Poll::Ready(r) => assert_eq!(r.result, 4096),
            Poll::Pending => panic!("tag 0 must be ready after Deliver"),
        }

        // 2. Retry (-EINTR): drains any queued replies and keeps pump running.
        assert!(apply_pump_read_result(&Ok(-libc::EINTR), &bridge, &router));
        assert!(!router.is_failed());

        // 3. Fatal: drains already-queued reply for tag 1 BEFORE failing remaining
        //    parked tag 2 with -EIO, marks router failed, and returns false.
        bridge.complete(IoReply {
            tag: 1,
            result: 8192,
            data: None,
        });
        assert!(!apply_pump_read_result(
            &Err(libublk::UblkError::QueueIsDown),
            &bridge,
            &router
        ));
        assert!(router.is_failed());
        assert_eq!(w1.0.load(Ordering::SeqCst), 1);
        assert_eq!(w2.0.load(Ordering::SeqCst), 1);
        match fut1.as_mut().poll(&mut TaskContext::from_waker(&waker1)) {
            Poll::Ready(r) => assert_eq!(r.result, 8192),
            Poll::Pending => panic!("tag 1 queued before Fatal must keep its delivered result"),
        }
        match fut2.as_mut().poll(&mut TaskContext::from_waker(&waker2)) {
            Poll::Ready(r) => assert_eq!(r.result, -libc::EIO),
            Poll::Pending => panic!("parked tag 2 must wake with -EIO on Fatal"),
        }
    }

    #[test]
    fn ensure_job_succeeded_formats_failure_messages_for_all_job_outcomes() {
        use ferraid_core::array::{
            DataRebuildReport, OpUnit, ParitySyncReport, Progress, RecoveryReport, ScrubReport,
            VerifyReport,
        };
        use ferraid_proto::status::JobTerminalState;

        let mk_progress = |kind: OpKind, cursor: u64, total: u64| Progress {
            kind,
            unit: OpUnit::Bytes,
            cursor,
            total,
            done: false,
        };
        let mk_done = |outcome: JobOutcome, terminal: JobTerminalState| CompletedJob {
            boot_id: 1,
            job_id: 2,
            outcome,
            terminal,
            duration_ms: 10,
            finished_at_unix_ms: 1_000,
        };

        // Succeeded returns Ok.
        let ok_job = mk_done(
            JobOutcome::Resync {
                report: RecoveryReport {
                    progress: Progress {
                        kind: OpKind::Resync,
                        unit: OpUnit::Regions,
                        cursor: 3,
                        total: 3,
                        done: true,
                    },
                    bytes_rewritten: 0,
                    unrecoverable_bytes: 0,
                    total_bytes: 0,
                    was_clean: false,
                },
            },
            JobTerminalState::Succeeded,
        );
        assert!(ensure_job_succeeded("resync", ok_job).is_ok());

        // Rebuild failure.
        let reb_err = ensure_job_succeeded(
            "rebuild",
            mk_done(
                JobOutcome::Rebuild {
                    disk: "data-0".into(),
                    guid: None,
                    dev_path: "/dev/null".into(),
                    report: DataRebuildReport {
                        progress: mk_progress(OpKind::Rebuild, 4096, 8192),
                        target: DiskRef::Data(0),
                        read_errors: 1,
                    },
                },
                JobTerminalState::Failed {
                    message: "disk died".into(),
                },
            ),
        )
        .unwrap_err();
        assert!(
            format!("{reb_err:#}").contains("rebuild of data-0 failed: disk died"),
            "got: {reb_err:#}"
        );

        // SyncParity failure.
        let sync_err = ensure_job_succeeded(
            "sync_parity",
            mk_done(
                JobOutcome::SyncParity {
                    disks: "parity-0".into(),
                    guid: None,
                    dev_path: None,
                    report: ParitySyncReport {
                        progress: mk_progress(OpKind::SyncParity, 4096, 8192),
                        read_errors: 0,
                        active_disks: 1,
                        promoted_disks: 0,
                        failed_disks: 1,
                        active_slot_mask: 1,
                    },
                },
                JobTerminalState::Failed {
                    message: "parity eio".into(),
                },
            ),
        )
        .unwrap_err();
        assert!(
            format!("{sync_err:#}").contains("parity sync of parity-0 failed: parity eio"),
            "got: {sync_err:#}"
        );

        // Scrub failure.
        let scrub_err = ensure_job_succeeded(
            "scrub",
            mk_done(
                JobOutcome::Scrub {
                    report: ScrubReport {
                        progress: mk_progress(OpKind::Scrub, 12288, 65536),
                        clean_bytes: 12288,
                        repaired_parity: 0,
                        repaired_bytes: 0,
                        repairs: Default::default(),
                        aborted: true,
                    },
                },
                JobTerminalState::Failed {
                    message: "unreadable stripe".into(),
                },
            ),
        )
        .unwrap_err();
        assert!(
            format!("{scrub_err:#}")
                .contains("scrub failed after 12288 of 65536 bytes: unreadable stripe"),
            "got: {scrub_err:#}"
        );

        // Verify failure.
        let verify_err = ensure_job_succeeded(
            "verify",
            mk_done(
                JobOutcome::Verify {
                    report: VerifyReport {
                        progress: mk_progress(OpKind::Verify, 8192, 65536),
                        clean_bytes: 8192,
                        mismatched_bytes: 0,
                        mismatches: Default::default(),
                        aborted: true,
                    },
                },
                JobTerminalState::Failed {
                    message: "degraded abort".into(),
                },
            ),
        )
        .unwrap_err();
        assert!(
            format!("{verify_err:#}")
                .contains("verify failed after 8192 of 65536 bytes: degraded abort"),
            "got: {verify_err:#}"
        );

        // Wildcard arm (e.g. Resync / Clear).
        let other_err = ensure_job_succeeded(
            "resync",
            mk_done(
                JobOutcome::Resync {
                    report: RecoveryReport {
                        progress: Progress {
                            kind: OpKind::Resync,
                            unit: OpUnit::Regions,
                            cursor: 0,
                            total: 4,
                            done: false,
                        },
                        bytes_rewritten: 0,
                        unrecoverable_bytes: 0,
                        total_bytes: 0,
                        was_clean: false,
                    },
                },
                JobTerminalState::Failed {
                    message: "intent read error".into(),
                },
            ),
        )
        .unwrap_err();
        assert!(
            format!("{other_err:#}").contains("resync failed: intent read error"),
            "got: {other_err:#}"
        );
    }

    #[test]
    fn mid_recovery_failure_falls_back_to_fresh_vdevs_with_event_and_preserves_table_on_del_error()
    {
        use crate::coordinator::{StartOptions, spawn_with_options};

        let (dir, ublk_path, ctx, _devs, pools_dir, _pool_guid) = setup_mock_ublk_pool("midrec");
        let scan_dir = dir.path().to_path_buf();
        let boot_coord = || {
            let mut opts = StartOptions::for_pool("midrec");
            opts.host_config_dir = Some(pools_dir.clone());
            opts.scan = crate::disk::probe::ScanConfig::only_dir(&scan_dir);
            let boot = spawn_with_options(opts).unwrap();
            let outcome = boot.waiter.wait().unwrap();
            (boot, outcome)
        };
        let make_ctx = || UblkRecoveryContext {
            ublk_json_path: ctx.ublk_json_path.clone(),
            symlink_base_dir: ctx.symlink_base_dir.clone(),
        };

        // 1. Mid-recovery failure with clean `force_delete_quiesced_vdevs_report`
        //    removes stale `ublk.json`, emits `ConfigMirrorDegraded`, and falls
        //    back to fresh vdevs (`reattached_vdevs == 0`).
        {
            let mock = MockUblkKernel::new();
            let (boot, outcome) = boot_coord();
            let handle =
                attach_or_recover_vdevs_with_backend(boot, outcome, Some(make_ctx()), mock.clone())
                    .unwrap();
            let dev0 = handle.vdevs()[0].dev_id;
            let dev1 = handle.vdevs()[1].dev_id;

            handle.simulate_sigkill_for_test();
            mock.sigkill_pool();
            mock.inject_fail_recover_for(dev1);

            let (boot2, outcome2) = boot_coord();
            let recovered = attach_or_recover_vdevs_with_backend(
                boot2,
                outcome2,
                Some(make_ctx()),
                mock.clone(),
            )
            .expect("clean mid-recovery fallback must create fresh vdevs");
            assert_eq!(recovered.reattached_vdevs, 0);
            assert_eq!(recovered.vdevs().len(), 2);
            assert_ne!(recovered.vdevs()[0].dev_id, dev0);
            assert_ne!(recovered.vdevs()[1].dev_id, dev1);
            assert_eq!(mock.quiesced_count(), 0);
            assert_eq!(mock.live_count(), 2);

            recovered.coord.settle().unwrap();
            let (events, _, _) = recovered.coord.peek().events(Some(0), None);
            assert!(
                events.iter().any(|ev| matches!(
                    &ev.kind,
                    EventKind::ConfigMirrorDegraded { detail }
                        if detail.contains("ublk user-recovery failed")
                )),
                "expected ConfigMirrorDegraded fallback event, got: {events:?}"
            );

            recovered.stop().unwrap();
            assert!(!ublk_path.exists());
            assert_eq!(mock.total_device_count(), 0);
        }

        // 2. Mid-recovery failure where `force_delete_quiesced_vdevs_report`
        //    encounters non-ENODEV/ENOENT (`EPERM`) preserves `ublk.json` and
        //    shuts down coordinator cleanly.
        {
            let mock = MockUblkKernel::new();
            let (boot, outcome) = boot_coord();
            let handle =
                attach_or_recover_vdevs_with_backend(boot, outcome, Some(make_ctx()), mock.clone())
                    .unwrap();
            let dev1 = handle.vdevs()[1].dev_id;
            let orig_json = std::fs::read_to_string(&ublk_path).unwrap();

            handle.simulate_sigkill_for_test();
            mock.sigkill_pool();
            mock.inject_fail_recover_for(dev1);
            mock.inject_fail_del_once(dev1, -libc::EPERM);

            let (boot2, outcome2) = boot_coord();
            let err = attach_or_recover_vdevs_with_backend(
                boot2,
                outcome2,
                Some(make_ctx()),
                mock.clone(),
            )
            .err()
            .expect("EPERM during mid-recovery cleanup must fail");
            assert!(
                format!("{err:#}").contains("keeping ublk.json intact"),
                "unexpected error: {err:#}"
            );
            assert!(ublk_path.exists());
            assert_eq!(std::fs::read_to_string(&ublk_path).unwrap(), orig_json);
            remove_ublk_table_locked(&ublk_path).unwrap();
        }
    }

    #[test]
    fn attach_late_vdev_handles_prestop_duplicate_del_error_and_stop_race_thread_join() {
        use crate::coordinator::{StartOptions, spawn_with_options};
        use crate::disk::device::{ReadWrite, open_exclusive_backing};
        use crate::disk::host_config::{
            CONFIG_IMG_FILENAME, create_or_ensure_config_img, pool_intent_path,
        };
        use crate::disk::member_format::{
            commit_gpt_member, format_host_intent_file, generate_guid, intent_params_with_epoch,
            plan_gpt_member,
        };
        use crate::test_support::{make_sparse, tempdir};
        use ferraid_core::blockdev::{AlignedBuf, BlockDev};
        use ferraid_core::config_store::{ConfigMirror, ReplicaId};
        use ferraid_core::file_dev::FileDev;
        use ferraid_core::format::config_page::CONFIG_MIN_BYTES;
        use ferraid_core::meta::{
            ARRAY_META_FORMAT_VERSION, ConfigPlacement, DEFAULT_IO_ALIGN, MemberMeta, MemberRole,
            MemberState, PoolGuid, PoolName,
        };
        use ferraid_core::parity::{DataSlot, ParityKind};
        use std::sync::Mutex;
        use std::sync::atomic::AtomicUsize;

        enum LateMode {
            Normal,
            FailAfterPreStart,
            StopRaceWithThread {
                stopping: Arc<AtomicBool>,
                thread_ran: Arc<AtomicBool>,
            },
        }

        struct ScriptedLateBackend {
            inner: Arc<MockUblkKernel>,
            spawn_count: AtomicUsize,
            late_mode: Mutex<LateMode>,
        }

        impl UblkCtrlBackend for ScriptedLateBackend {
            fn read_dev_state_and_params(
                &self,
                dev_id: i32,
            ) -> std::result::Result<(u16, libublk::sys::ublk_params), String> {
                self.inner.read_dev_state_and_params(dev_id)
            }
            fn spawn_vdev(
                &self,
                params: UblkVdevSpawnParams,
                on_pre_start: Box<dyn FnOnce(i32) + Send>,
            ) -> Result<SpawnedUblkVdev> {
                self.spawn_count.fetch_add(1, Ordering::SeqCst);
                let mode =
                    std::mem::replace(&mut *self.late_mode.lock().unwrap(), LateMode::Normal);
                let mut spawned = self.inner.spawn_vdev(params, on_pre_start)?;
                match mode {
                    LateMode::Normal => Ok(spawned),
                    LateMode::FailAfterPreStart => {
                        anyhow::bail!("injected late START_DEV failure")
                    }
                    LateMode::StopRaceWithThread {
                        stopping,
                        thread_ran,
                    } => {
                        stopping.store(true, Ordering::Release);
                        let ran = Arc::clone(&thread_ran);
                        spawned.thread = Some(std::thread::spawn(move || {
                            ran.store(true, Ordering::SeqCst);
                        }));
                        Ok(spawned)
                    }
                }
            }
            fn kill_dev(&self, dev_id: i32) -> std::result::Result<(), libublk::UblkError> {
                self.inner.kill_dev(dev_id)
            }
            fn del_dev(&self, dev_id: i32) -> std::result::Result<(), libublk::UblkError> {
                self.inner.del_dev(dev_id)
            }
        }

        // Build a 2-data + 1-parity pool where `data-1` starts `Clearing`.
        let dir = tempdir();
        let pools_dir = dir.path().join("pools");
        let run_dir = dir.path().join("run");
        let sym_dir = dir.path().join("by-ferraid");
        std::fs::create_dir_all(&run_dir).unwrap();
        let ublk_path = run_dir.join("ublk.json");
        let disk_len = 4u64 << 20;
        let region_size = 64u64 << 10;
        let d0 = dir.path().join("d0.img");
        let d1 = dir.path().join("d1.img");
        let p0 = dir.path().join("p0.img");
        for p in [&d0, &d1, &p0] {
            make_sparse(p, disk_len);
        }
        let array_guid = generate_guid().unwrap();
        let mut members = Vec::new();
        let mut replicas = Vec::new();
        for (slot, path, clearing) in [(0u8, &d0, false), (1u8, &d1, true)] {
            let lock = open_exclusive_backing::<ReadWrite>(path).unwrap();
            let plan = plan_gpt_member(
                path,
                lock.as_backing_ref(),
                MemberRole::Data,
                true,
                false,
                "lateedge",
            )
            .unwrap();
            let fmt = commit_gpt_member(path, &lock, &plan).unwrap();
            if clearing {
                let meta_slice = fmt.meta_slice.unwrap();
                let zeros = AlignedBuf::new(CONFIG_MIN_BYTES as usize);
                smol::block_on(meta_slice.write_at(0, &zeros)).unwrap();
                smol::block_on(meta_slice.flush()).unwrap();
            } else {
                replicas.push((
                    fmt.meta_slice.unwrap(),
                    ReplicaId::Disk(fmt.meta_part_uuid.unwrap()),
                ));
            }
            members.push(MemberMeta::new_data(
                fmt.part_uuid,
                DataSlot::new(slot).unwrap(),
                if clearing {
                    MemberState::Clearing
                } else {
                    MemberState::Ok
                },
                fmt.usable_bytes,
                fmt.meta_part_uuid,
            ));
        }
        let parity_cover = members[0].usable_bytes;
        let p_lock = open_exclusive_backing::<ReadWrite>(&p0).unwrap();
        let p_plan = plan_gpt_member(
            &p0,
            p_lock.as_backing_ref(),
            MemberRole::Parity,
            true,
            false,
            "lateedge",
        )
        .unwrap();
        let p_fmt = commit_gpt_member(&p0, &p_lock, &p_plan).unwrap();
        drop(p_lock);
        format_host_intent_file(
            &pool_intent_path(&pools_dir, &array_guid.to_hex(), &p_fmt.part_uuid.to_hex()),
            &intent_params_with_epoch(
                *array_guid.as_bytes(),
                *p_fmt.part_uuid.as_bytes(),
                region_size,
                parity_cover,
                0,
            ),
        )
        .unwrap();
        replicas.push((
            p_fmt.meta_slice.unwrap(),
            ReplicaId::Disk(p_fmt.meta_part_uuid.unwrap()),
        ));
        members.push(MemberMeta::new_parity(
            p_fmt.part_uuid,
            ParityKind::P,
            MemberState::Ok,
            p_fmt.usable_bytes,
            0,
            p_fmt.meta_part_uuid,
            None,
        ));
        let meta = ArrayMeta {
            format_version: ARRAY_META_FORMAT_VERSION,
            config_placement: ConfigPlacement::OnDisk,
            array_guid: PoolGuid::try_from(array_guid).unwrap(),
            array_name: PoolName::new("lateedge").unwrap(),
            region_size,
            io_align: DEFAULT_IO_ALIGN,
            members,
        };
        let cfg_img = pools_dir
            .join(array_guid.to_hex())
            .join(CONFIG_IMG_FILENAME);
        create_or_ensure_config_img(&cfg_img).unwrap();
        replicas.push((FileDev::open_locked(&cfg_img).unwrap(), ReplicaId::Host(0)));
        smol::block_on(ConfigMirror::format(replicas, meta)).unwrap();

        let inner = MockUblkKernel::new();
        let backend = Arc::new(ScriptedLateBackend {
            inner: inner.clone(),
            spawn_count: AtomicUsize::new(0),
            late_mode: Mutex::new(LateMode::Normal),
        });
        let ctx = UblkRecoveryContext {
            ublk_json_path: Some(ublk_path.clone()),
            symlink_base_dir: Some(sym_dir.clone()),
        };
        let mut opts = StartOptions::for_pool("lateedge");
        opts.host_config_dir = Some(pools_dir);
        opts.scan = crate::disk::probe::ScanConfig::only_dir(dir.path());
        let boot = spawn_with_options(opts).unwrap();
        let out = boot.waiter.wait().unwrap();
        let mut handle =
            attach_or_recover_vdevs_with_backend(boot, out, Some(ctx), backend.clone()).unwrap();
        assert_eq!(backend.spawn_count.load(Ordering::SeqCst), 1);

        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(15);
        let req = loop {
            assert!(std::time::Instant::now() < deadline);
            let mut reqs = handle.drain_late_attach_requests();
            if let Some(r) = reqs.pop() {
                break r;
            }
            std::thread::sleep(std::time::Duration::from_millis(10));
        };

        // 1. Pre-set `stopping == true` skips spawning immediately.
        let already_stopping = AtomicBool::new(true);
        assert_eq!(
            handle
                .attach_late_vdev(req.clone(), &already_stopping)
                .unwrap(),
            None
        );
        assert_eq!(backend.spawn_count.load(Ordering::SeqCst), 1);

        // 2. Duplicate `dref` (`data-0` already attached) skips spawning immediately.
        let not_stopping = AtomicBool::new(false);
        let mut dup_req = req.clone();
        dup_req.vdev.dref = DiskRef::Data(0);
        assert_eq!(
            handle.attach_late_vdev(dup_req, &not_stopping).unwrap(),
            None
        );
        assert_eq!(backend.spawn_count.load(Ordering::SeqCst), 1);

        // 3. `START_DEV` failure after `on_pre_start` with EBUSY `del_dev`
        //    surfaces combined del_errors and keeps `ublk.json` entry intact.
        *backend.late_mode.lock().unwrap() = LateMode::FailAfterPreStart;
        inner.inject_fail_del_once(1, -libc::EBUSY);
        let err = handle
            .attach_late_vdev(req.clone(), &not_stopping)
            .expect_err("failed late attach with EBUSY rollback must return Err");
        assert!(
            format!("{err:#}").contains("keeping ublk.json intact"),
            "expected del_errors context, got: {err:#}"
        );
        let tbl = read_ublk_table(&ublk_path).unwrap().unwrap();
        assert!(
            tbl.devices
                .iter()
                .any(|d| d.label == "data-1" && d.dev_id == 1),
            "EBUSY rollback must keep pre-recorded data-1 entry in ublk.json: {tbl:?}"
        );

        // 4. Stop-race during `spawn_vdev` with `thread: Some(JoinHandle)`
        //    registers BOTH `VdevInfo` and `JoinHandle`, skips symlink, and
        //    defers thread join + device deletion to `stop()`.
        let race_stopping = Arc::new(AtomicBool::new(false));
        let thread_ran = Arc::new(AtomicBool::new(false));
        *backend.late_mode.lock().unwrap() = LateMode::StopRaceWithThread {
            stopping: Arc::clone(&race_stopping),
            thread_ran: Arc::clone(&thread_ran),
        };
        assert_eq!(handle.attach_late_vdev(req, &race_stopping).unwrap(), None);
        assert_eq!(handle.vdevs().len(), 2);
        assert_eq!(handle.dev_threads.len(), 1);
        assert!(!sym_dir.join("lateedge").join("data-1").exists());

        handle.stop().unwrap();
        assert!(thread_ran.load(Ordering::SeqCst));
        assert_eq!(inner.total_device_count(), 0);
        assert!(!ublk_path.exists());
    }
}
