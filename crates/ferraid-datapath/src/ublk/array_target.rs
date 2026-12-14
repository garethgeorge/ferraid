//! The ublk array shell: one pass-through-style ublk device per data disk,
//! all IO forwarded to the coordinator.
//!
//! Each vdev's queue thread runs the proven libublk pattern (per-tag smol
//! tasks + `wait_and_handle_io_events`) with:
//! - lock-free end-to-end guest request latency recording into
//!   [`GuestVdevTelemetry`] (`Arc<AtomicLatencyHist>` per Read/Write/Flush);
//! - `UBLK_F_USER_RECOVERY | UBLK_F_USER_RECOVERY_REISSUE` attach (with
//!   automatic fallback on older kernels, surfacing `user_recovery_unavailable`);
//! - `attach_or_recover_vdevs` seamlessly reattaching `UBLK_S_DEV_QUIESCED`
//!   devices from `ublk.json` STRICTLY AFTER dirty-region recovery finishes,
//!   or cleaning up stale/partial quiesced devices and falling back to fresh
//!   creation;
//! - live `st_rdev`-matched mount enumeration via [`crate::disk::mountinfo`].

use std::cell::RefCell;
use std::collections::BTreeSet;
use std::future::Future;
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::rc::Rc;
use std::sync::Arc;
use std::sync::mpsc;
use std::task::{Context as TaskContext, Poll, Waker};
use std::thread::JoinHandle;
use std::time::Instant;

use anyhow::{Context, Result};
use ferraid_core::array::OpKind;
use ferraid_core::blockdev::{AlignedBuf, ScratchPool};
use ferraid_core::meta::ArrayMeta;
use ferraid_proto::rpc::{EventKind, Severity, StopPhaseKind, VdevMount};
use ferraid_proto::status::{CompletedJob, JobOutcome, OpProgress};
use io_uring::{opcode, types};
use libublk::ctrl::UblkCtrl;
use libublk::helpers::IoBuf;
use libublk::io::{UblkDev, UblkQueue};
use libublk::uring_async::ublk_submit_sqe_async;
use libublk::{BufDesc, UblkError, UblkFlags};

use crate::coordinator::{
    self, AttachedVdevBinding, CoordHandle, CoordMsg, IoReply, QueueBridge, VdevOp,
};
use crate::disk::mountinfo;
use crate::disk::pool_lock::{
    RUNTIME_FILES_LOCK, UBLK_TABLE_SCHEMA_VERSION, UblkDeviceEntry, UblkRecoveryTable,
    ensure_member_symlink, read_ublk_table, remove_pool_symlinks, remove_ublk_table,
    write_ublk_table,
};
use crate::io::metered_dev::GuestVdevTelemetry;

/// Kernel ublk feature flags enabling crash-surviving user recovery with
/// automatic kernel reissue of quiesced in-flight IOs after a worker restart.
const USER_RECOVERY_FLAGS: u64 =
    (libublk::sys::UBLK_F_USER_RECOVERY | libublk::sys::UBLK_F_USER_RECOVERY_REISSUE) as u64;

/// RAII scope guard that unconditionally returns a coordinator-returned
/// [`AlignedBuf`] back into the queue thread's [`ScratchPool`] on drop,
/// covering success, IO error, and early-unwind paths alike.
struct ReturnToPool<'a> {
    pool: &'a RefCell<ScratchPool>,
    buf: Option<AlignedBuf>,
}

impl<'a> ReturnToPool<'a> {
    fn new(pool: &'a RefCell<ScratchPool>, buf: AlignedBuf) -> Self {
        Self {
            pool,
            buf: Some(buf),
        }
    }

    fn as_slice(&self) -> &[u8] {
        self.buf
            .as_ref()
            .expect("ReturnToPool holds buffer until drop")
            .as_slice()
    }
}

impl Drop for ReturnToPool<'_> {
    fn drop(&mut self) {
        if let Some(buf) = self.buf.take()
            && let Ok(mut pool) = self.pool.try_borrow_mut()
        {
            pool.put(buf);
        }
    }
}

/// Queue-thread-local completion router: per-tag parked wakers + results.
struct ReplyRouter {
    results: RefCell<Vec<Option<IoReply>>>,
    wakers: RefCell<Vec<Option<Waker>>>,
}

impl ReplyRouter {
    fn new(depth: usize) -> Rc<Self> {
        Rc::new(Self {
            results: RefCell::new((0..depth).map(|_| None).collect()),
            wakers: RefCell::new((0..depth).map(|_| None).collect()),
        })
    }

    fn deliver(&self, reply: IoReply) {
        let tag = reply.tag as usize;
        self.results.borrow_mut()[tag] = Some(reply);
        if let Some(w) = self.wakers.borrow_mut()[tag].take() {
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
        self.router.wakers.borrow_mut()[self.tag as usize] = Some(cx.waker().clone());
        Poll::Pending
    }
}

#[allow(clippy::too_many_arguments)]
async fn vd_io_task(
    q: &UblkQueue<'_>,
    tag: u16,
    vdev: usize,
    read_only: bool,
    coord: &CoordHandle,
    bridge: &Arc<QueueBridge>,
    router: &ReplyRouter,
    pool: &RefCell<ScratchPool>,
    guest_telemetry: &GuestVdevTelemetry,
) -> Result<(), UblkError> {
    let mut buf = IoBuf::<u8>::new(q.dev.dev_info.max_io_buf_bytes as usize);

    q.submit_io_prep_cmd(tag, BufDesc::Slice(buf.as_slice()), 0, Some(&buf))
        .await?;

    loop {
        let iod = q.get_iod(tag);
        let t0 = Instant::now();
        let op = iod.op_flags & 0xff;
        let off = iod.start_sector << 9;
        let bytes = iod.nr_sectors << 9;

        if read_only
            && matches!(
                op,
                libublk::sys::UBLK_IO_OP_WRITE
                    | libublk::sys::UBLK_IO_OP_DISCARD
                    | libublk::sys::UBLK_IO_OP_WRITE_ZEROES
            )
        {
            q.submit_io_commit_cmd(tag, BufDesc::Slice(buf.as_slice()), -libc::EROFS)
                .await?;
            continue;
        }

        let vop = if bytes as usize > buf.len() {
            log::warn!(
                "ublk op {op} len {} exceeds max_io_buf_bytes {}",
                bytes,
                buf.len()
            );
            None
        } else {
            match op {
                libublk::sys::UBLK_IO_OP_READ => {
                    let pooled = ScratchPool::take_pooled(pool, bytes as usize);
                    Some(VdevOp::Read {
                        off,
                        buf: pooled.into_inner(),
                    })
                }
                libublk::sys::UBLK_IO_OP_WRITE => {
                    let mut pooled = ScratchPool::take_pooled(pool, bytes as usize);
                    pooled
                        .as_mut_slice()
                        .copy_from_slice(&buf.as_slice()[..bytes as usize]);
                    Some(VdevOp::Write {
                        off,
                        data: pooled.into_inner(),
                    })
                }
                libublk::sys::UBLK_IO_OP_FLUSH => Some(VdevOp::Flush),
                _ => None,
            }
        };

        let res = match vop {
            None => {
                log::warn!("unsupported ublk op: {op}");
                -libc::EINVAL
            }
            Some(vop) => {
                let is_read = matches!(vop, VdevOp::Read { .. });
                coord.send(CoordMsg::Io {
                    vdev,
                    tag,
                    op: vop,
                    reply: bridge.clone(),
                });
                let reply = TagReply { router, tag }.await;
                if let Some(data) = reply.data {
                    // Guard guarantees immediate ScratchPool recycling on BOTH
                    // READ and WRITE and across BOTH success and error replies.
                    let returned = ReturnToPool::new(pool, data);
                    if is_read && reply.result > 0 {
                        let copy_len = (reply.result as usize)
                            .min(buf.len())
                            .min(returned.as_slice().len());
                        buf.as_mut_slice()[..copy_len]
                            .copy_from_slice(&returned.as_slice()[..copy_len]);
                    }
                }
                let elapsed_us = t0.elapsed().as_micros() as u64;
                match op {
                    libublk::sys::UBLK_IO_OP_READ => guest_telemetry.read.record_us(elapsed_us),
                    libublk::sys::UBLK_IO_OP_WRITE => guest_telemetry.write.record_us(elapsed_us),
                    libublk::sys::UBLK_IO_OP_FLUSH => guest_telemetry.flush.record_us(elapsed_us),
                    _ => {}
                }
                reply.result
            }
        };

        q.submit_io_commit_cmd(tag, BufDesc::Slice(buf.as_slice()), res)
            .await?;
    }
}

/// Pump: keep an eventfd read armed on this queue's ring; on completion,
/// route everything the coordinator delivered and re-arm.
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
        match res {
            Ok(8) => {
                for reply in bridge.drain() {
                    router.deliver(reply);
                }
            }
            other => {
                log::warn!("queue pump eventfd read ended: {other:?}");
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
    guest_telemetry: Arc<GuestVdevTelemetry>,
) {
    let depth = dev.dev_info.queue_depth;
    let q_rc = Rc::new(UblkQueue::new(qid, dev).unwrap());
    let exe_rc = Rc::new(smol::LocalExecutor::new());
    let exe = exe_rc.clone();
    let router = ReplyRouter::new(depth as usize);
    let pool = Rc::new(RefCell::new(ScratchPool::new(depth as usize)));
    let mut f_vec = Vec::new();

    for tag in 0..depth {
        let q = q_rc.clone();
        let coord = coord.clone();
        let bridge = bridge.clone();
        let router = router.clone();
        let pool = pool.clone();
        let telem = guest_telemetry.clone();
        f_vec.push(exe.spawn(async move {
            match vd_io_task(
                &q, tag, vdev, read_only, &coord, &bridge, &router, &pool, &telem,
            )
            .await
            {
                Err(UblkError::QueueIsDown) | Ok(_) => {}
                Err(e) => log::error!("vd_io_task failed for tag {}: {}", tag, e),
            }
        }));
    }
    exe.spawn(vd_pump_task(bridge, router)).detach();

    smol::block_on(exe_rc.run(async move {
        let run_ops = || while exe.try_tick() {};
        let done = || f_vec.iter().all(|task| task.is_finished());

        if let Err(e) = libublk::wait_and_handle_io_events(&q_rc, Some(20), run_ops, done).await {
            log::error!("wait_and_handle_io_events failed: {}", e);
        }
    }));
}

/// Live `st_rdev`-matched mount entries for one block device path via
/// `/proc/self/mountinfo`.
pub fn vdev_mounts(bdev_path: &Path) -> Vec<VdevMount> {
    mountinfo::mounts_for_bdev(bdev_path)
        .unwrap_or_default()
        .into_iter()
        .map(|m| VdevMount {
            mountpoint: m.mountpoint,
            fstype: m.fstype,
            read_only: m.read_only,
            source: m.source,
        })
        .collect()
}

/// Metadata + lock-free guest latency handle for one attached ublk data vdev.
pub struct VdevInfo {
    pub name: String,
    pub dev_id: i32,
    pub bdev_path: PathBuf,
    pub symlink_path: Option<PathBuf>,
    pub size_bytes: u64,
    pub guest_telemetry: Arc<GuestVdevTelemetry>,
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
pub struct ExpectedVdev {
    pub member_guid: String,
    pub name: String,
    pub size_bytes: u64,
}

/// Result of pure structural validation of a [`UblkRecoveryTable`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RecoveryTableCheck {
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
    entry: UblkDeviceEntry,
) -> Result<()> {
    let _serial = RUNTIME_FILES_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut table = match read_ublk_table(path)? {
        Some(t)
            if t.pool_guid == pool_guid_hex && t.schema_version == UBLK_TABLE_SCHEMA_VERSION =>
        {
            t
        }
        _ => UblkRecoveryTable {
            schema_version: UBLK_TABLE_SCHEMA_VERSION,
            pool_guid: pool_guid_hex.to_string(),
            recovery_reissue: true,
            devices: Vec::new(),
        },
    };
    if let Some(existing) = table
        .devices
        .iter_mut()
        .find(|d| d.member_guid == entry.member_guid)
    {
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
/// pool's GUID and expected data vdevs (schema version, pool GUID, exact count,
/// per-slot member GUID + byte length, non-negative distinct `dev_id`s).
pub fn validate_recovery_table(
    table: &UblkRecoveryTable,
    expected_pool_guid: &str,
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
                entry.name, entry.dev_id
            ));
        }
        if !seen_ids.insert(entry.dev_id) {
            return RecoveryTableCheck::Invalid(format!(
                "ublk.json contains duplicate dev_id {}",
                entry.dev_id
            ));
        }
        if entry.member_guid != exp.member_guid {
            return RecoveryTableCheck::Invalid(format!(
                "ublk.json slot {idx} member_guid {} != expected {}",
                entry.member_guid, exp.member_guid
            ));
        }
        if entry.size_bytes != exp.size_bytes {
            return RecoveryTableCheck::Invalid(format!(
                "ublk.json slot {idx} ({}) size_bytes {} != expected {}",
                entry.name, entry.size_bytes, exp.size_bytes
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

/// Probe a single kernel ublk device `dev_id` and confirm it is currently
/// `UBLK_S_DEV_QUIESCED` with byte size, `UBLK_ATTR_READ_ONLY` flag, and
/// `logical_bs_shift` matching the expected vdev geometry and mode.
fn probe_quiesced_vdev(
    dev_id: i32,
    expected_size_bytes: u64,
    expected_read_only: bool,
    expected_io_align: u32,
) -> Result<(), String> {
    let ctrl = UblkCtrl::new_simple(dev_id)
        .map_err(|e| format!("open ublk control for id {dev_id}: {e}"))?;
    ctrl.read_dev_info()
        .map_err(|e| format!("read_dev_info for ublk {dev_id}: {e}"))?;
    let state = ctrl.dev_info().state;
    if state != libublk::sys::UBLK_S_DEV_QUIESCED as u16 {
        return Err(format!(
            "ublk {dev_id} is in state {state} (expected UBLK_S_DEV_QUIESCED={})",
            libublk::sys::UBLK_S_DEV_QUIESCED
        ));
    }
    let mut params = libublk::sys::ublk_params::default();
    ctrl.get_params(&mut params)
        .map_err(|e| format!("get_params for ublk {dev_id}: {e}"))?;
    verify_quiesced_vdev_params(
        dev_id,
        state,
        &params,
        expected_size_bytes,
        expected_read_only,
        expected_io_align,
    )
}

/// True when `UblkCtrl::del_dev_async()` failed solely because the running
/// kernel does not support `UBLK_U_CMD_DEL_DEV_ASYNC`.
fn is_del_dev_async_unsupported(err: &UblkError) -> bool {
    // Older Linux kernels return `-ENOTSUPP` (524), `-EOPNOTSUPP`, or `-EINVAL`
    // for unknown ublk io_uring_cmd ops.
    const ENOTSUPP: i32 = 524;
    match err {
        UblkError::UringIOError(res) | UblkError::OtherError(res) => {
            *res == -libc::EOPNOTSUPP || *res == -libc::EINVAL || *res == -ENOTSUPP
        }
        UblkError::IOError(io_err) => matches!(
            io_err.raw_os_error(),
            Some(e) if e == libc::EOPNOTSUPP || e == libc::EINVAL || e == ENOTSUPP
        ),
        _ => false,
    }
}

/// Delete a ublk device asynchronously (`UBLK_U_CMD_DEL_DEV_ASYNC`) so teardown
/// never deadlocks in kernel D-state waiting for open `/dev/ublkb*` fds or
/// mounts to close. Falls back to synchronous `del_dev()` ONLY when the kernel
/// reports `UBLK_U_CMD_DEL_DEV_ASYNC` is unsupported (`EOPNOTSUPP`/`EINVAL`).
fn del_dev_async_with_fallback(ctrl: &UblkCtrl, dev_id: i32) -> Result<i32, UblkError> {
    match ctrl.del_dev_async() {
        Ok(res) => Ok(res),
        Err(ref err) if is_del_dev_async_unsupported(err) => {
            log::debug!(
                "ublk {dev_id}: del_dev_async unsupported ({err}); falling back to sync del_dev"
            );
            ctrl.del_dev()
        }
        Err(err) => Err(err),
    }
}

/// Force-delete every orphaned or quiesced ublk device recorded in `table` in
/// two passes:
/// 1. Pass 1: `kill_dev()` across ALL devices first so every quiesced queue
///    unblocks immediately (preventing AB-BA deadlocks when a multi-vdev client
///    holds an open fd on one `/dev/ublkb*` while blocked in D-state on another).
/// 2. Pass 2: `del_dev_async()` across ALL devices (falling back to `del_dev()`
///    only on `EOPNOTSUPP`/`EINVAL`).
///
/// Returns the number of devices successfully deleted.
pub fn force_delete_quiesced_vdevs(table: &UblkRecoveryTable) -> usize {
    let mut ctrls: Vec<(i32, UblkCtrl)> = Vec::with_capacity(table.devices.len());
    let mut killed = 0usize;

    // Pass 1: kill ALL quiesced devices before issuing any delete.
    for entry in &table.devices {
        if entry.dev_id < 0 {
            continue;
        }
        match UblkCtrl::new_simple(entry.dev_id) {
            Ok(ctrl) => {
                match ctrl.kill_dev() {
                    Ok(_) => killed += 1,
                    Err(e) => log::debug!("force-delete ublk {}: kill_dev: {e}", entry.dev_id),
                }
                ctrls.push((entry.dev_id, ctrl));
            }
            Err(e) => {
                log::debug!("force-delete ublk {}: open ctrl: {e}", entry.dev_id);
            }
        }
    }

    // Pass 2: asynchronously delete ALL devices (fallback to sync only if unsupported).
    let mut deleted = 0usize;
    for (dev_id, ctrl) in &ctrls {
        match del_dev_async_with_fallback(ctrl, *dev_id) {
            Ok(_) => deleted += 1,
            Err(e) => log::debug!("force-delete ublk {dev_id}: del_dev_async: {e}"),
        }
    }

    if !table.devices.is_empty() {
        log::info!(
            "force-deleted quiesced ublk vdevs for pool {}: killed={killed}, deleted={deleted} (of {})",
            table.pool_guid,
            table.devices.len()
        );
    }
    deleted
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
}

/// Poll a background job of `op_kind` until it leaves `ArrayStatus::ops` and
/// return its [`CompletedJob`] outcome (bailing on a recorded job error).
pub fn poll_job_to_completion(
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
                if let Some(e) = &last.error {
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
    pub fn scrub_start(&self) -> Result<()> {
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

    fn do_stop_with_phases(&mut self, mut on_phase: impl FnMut(StopPhaseKind, &str)) -> Result<()> {
        if self.coord_join.is_none() && self.dev_threads.is_empty() {
            return Ok(());
        }

        // Capture live pool name (may have been renamed online!) before shutdown.
        let live_pool_name = self
            .coord
            .status()
            .map(|s| s.array_name)
            .unwrap_or_else(|_| self.meta.array_name.clone());

        if !self.vdevs.is_empty() {
            on_phase(
                StopPhaseKind::DrainingUblk,
                &format!("draining {} ublk device(s)", self.vdevs.len()),
            );
            for v in &self.vdevs {
                if let Ok(ctrl) = UblkCtrl::new_simple(v.dev_id) {
                    let _ = ctrl.kill_dev();
                }
            }
            log::info!("stop: draining ublk queue threads");
            for t in self.dev_threads.drain(..) {
                let _ = t.join();
            }
            // Ensure EVERY ublk device (including `UBLK_DEV_F_RECOVER_DEV`
            // devices whose `UblkCtrlInner::drop` skips `del()`) is cleanly
            // removed from the kernel on graceful stop without deadlocking on
            // open fds / mounted filesystems (e.g. `ferraid down --force`).
            for v in &self.vdevs {
                if let Ok(ctrl) = UblkCtrl::new_simple(v.dev_id) {
                    let _ = del_dev_async_with_fallback(&ctrl, v.dev_id);
                }
            }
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

/// Assemble and start the array from the given member device paths.
pub fn start_array(devices: &[PathBuf]) -> Result<ArrayHandle> {
    start_array_with_options(devices, coordinator::StartOptions::default())
}

/// Assemble and start the array with full [`coordinator::StartOptions`].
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
pub fn attach_vdevs(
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
    let pool_guid_hex = boot.meta.array_guid.to_hex();
    let expected_vdevs: Vec<ExpectedVdev> = boot
        .vdev_names
        .iter()
        .enumerate()
        .map(|(i, name)| ExpectedVdev {
            member_guid: boot
                .vdev_guids
                .get(i)
                .map(|g| g.to_hex())
                .unwrap_or_default(),
            name: name.clone(),
            size_bytes: boot.vdev_sizes[i],
        })
        .collect();

    let ublk_json_path = recovery_ctx.as_ref().and_then(|c| c.ublk_json_path.clone());
    let symlink_base_dir = recovery_ctx
        .as_ref()
        .and_then(|c| c.symlink_base_dir.clone());

    // 1. Check for a valid quiesced `ublk.json` recovery table.
    let mut recover_ids: Option<Vec<i32>> = None;
    let mut stale_table_to_clean: Option<(Option<UblkRecoveryTable>, String)> = None;
    if let Some(ref path) = ublk_json_path {
        match read_ublk_table(path) {
            Ok(Some(table)) => {
                match validate_recovery_table(&table, &pool_guid_hex, &expected_vdevs) {
                    RecoveryTableCheck::Valid(ids) => {
                        let mut probe_err = None;
                        for (i, (&dev_id, exp)) in ids.iter().zip(expected_vdevs.iter()).enumerate()
                        {
                            let io_align = boot.vdev_io_aligns.get(i).copied().unwrap_or(512);
                            if let Err(e) = probe_quiesced_vdev(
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
                            recover_ids = Some(ids);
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
            .map(force_delete_quiesced_vdevs)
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
    //    mid-recovery failure, clean up and fall back to fresh creation.
    let mut attach_result = if let Some(ref ids) = recover_ids {
        match spawn_all_vdevs(
            &boot,
            Some(ids),
            &expected_vdevs,
            &pool_guid_hex,
            ublk_json_path.as_deref(),
        ) {
            Ok(attached) => Some(attached),
            Err(e) => {
                log::warn!(
                    "UBLK_F_USER_RECOVERY reattach failed ({e:#}); deleting quiesced devices and falling back to fresh vdevs"
                );
                if let Some(ref path) = ublk_json_path {
                    if let Ok(Some(table)) = read_ublk_table(path) {
                        let _ = force_delete_quiesced_vdevs(&table);
                    }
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
                &boot,
                None,
                &expected_vdevs,
                &pool_guid_hex,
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
            match ensure_member_symlink(base, &boot.meta.array_name, &v.name, &v.bdev_path) {
                Ok(link) => v.symlink_path = Some(link),
                Err(e) => log::warn!(
                    "failed to create member symlink for {}/{}: {e:#}",
                    boot.meta.array_name,
                    v.name
                ),
            }
        }
    }

    // 4. Write canonical `ublk.json` under `RUNTIME_FILES_LOCK` when user
    //    recovery is supported (each vdev was already recorded pre-start), or
    //    remove any partial table if the kernel lacked `UBLK_F_USER_RECOVERY`.
    if let Some(ref path) = ublk_json_path {
        if !user_recovery_unavailable {
            let table = UblkRecoveryTable {
                schema_version: UBLK_TABLE_SCHEMA_VERSION,
                pool_guid: pool_guid_hex,
                recovery_reissue: true,
                devices: vdevs
                    .iter()
                    .enumerate()
                    .map(|(i, v)| UblkDeviceEntry {
                        member_guid: expected_vdevs[i].member_guid.clone(),
                        name: v.name.clone(),
                        dev_id: v.dev_id,
                        size_bytes: v.size_bytes,
                    })
                    .collect(),
            };
            let _serial = RUNTIME_FILES_LOCK.lock().unwrap_or_else(|e| e.into_inner());
            if let Err(e) = write_ublk_table(path, &table) {
                log::warn!("failed to persist {}: {e:#}", path.display());
            }
        } else {
            let _ = remove_ublk_table_locked(path);
        }
    }

    // 5. Register vdevs & guest telemetry handles with the coordinator.
    let bindings: Vec<AttachedVdevBinding> = vdevs
        .iter()
        .map(|v| AttachedVdevBinding {
            name: v.name.clone(),
            dev_id: v.dev_id,
            bdev_path: v.bdev_path.display().to_string(),
            symlink_path: v.symlink_path.as_ref().map(|p| p.display().to_string()),
            size_bytes: v.size_bytes,
            guest_telemetry: v.guest_telemetry.clone(),
        })
        .collect();
    boot.handle
        .set_vdevs(bindings, user_recovery_unavailable, reattached_vdevs);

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
    boot: &coordinator::CoordinatorBoot,
    recover_ids: Option<&[i32]>,
    expected_vdevs: &[ExpectedVdev],
    pool_guid_hex: &str,
    ublk_json_path: Option<&Path>,
) -> Result<(Vec<VdevInfo>, Vec<JoinHandle<()>>, bool)> {
    let mut vdevs = Vec::with_capacity(boot.vdev_names.len());
    let mut dev_threads = Vec::with_capacity(boot.vdev_names.len());
    let mut user_recovery_unavailable = false;
    let read_only = boot.read_only;

    for (i, name) in boot.vdev_names.iter().enumerate() {
        let size = boot.vdev_sizes[i];
        let io_align = boot.vdev_io_aligns.get(i).copied().unwrap_or(512);
        let recover_dev_id = recover_ids.map(|ids| ids[i]);
        let bridge = match QueueBridge::new() {
            Ok(b) => b,
            Err(e) => {
                cleanup_vdev_threads(&vdevs, &mut dev_threads);
                cleanup_failed_fresh_ublk_table(recover_ids, ublk_json_path);
                return Err(e);
            }
        };
        let coord = boot.handle.clone();
        let guest_telemetry = Arc::new(GuestVdevTelemetry::new());
        let thread_telem = guest_telemetry.clone();
        let (ready_tx, ready_rx) = mpsc::channel::<Result<(i32, bool), String>>();

        let pre_start_path = ublk_json_path.map(Path::to_path_buf);
        let pre_start_pool = pool_guid_hex.to_string();
        let pre_start_expected = expected_vdevs[i].clone();
        let on_pre_start = move |dev_id: i32| {
            if let Some(ref path) = pre_start_path {
                let entry = UblkDeviceEntry {
                    member_guid: pre_start_expected.member_guid.clone(),
                    name: pre_start_expected.name.clone(),
                    dev_id,
                    size_bytes: pre_start_expected.size_bytes,
                };
                if let Err(e) = record_vdev_in_ublk_table(path, &pre_start_pool, entry) {
                    log::warn!(
                        "failed to pre-record vdev {} (dev_id={dev_id}) in {}: {e:#}",
                        pre_start_expected.name,
                        path.display()
                    );
                }
            }
        };

        let thread = match std::thread::Builder::new()
            .name(format!("ferraid-vd{i}"))
            .spawn(move || {
                if let Err(e) = run_vdev_device(
                    i,
                    size,
                    io_align,
                    read_only,
                    recover_dev_id,
                    coord,
                    bridge,
                    thread_telem,
                    &ready_tx,
                    on_pre_start,
                ) {
                    log::error!("vdev {i} failed: {e:#}");
                    let _ = ready_tx.send(Err(format!("{e:#}")));
                }
            })
            .context("spawn vdev thread")
        {
            Ok(t) => t,
            Err(e) => {
                cleanup_vdev_threads(&vdevs, &mut dev_threads);
                cleanup_failed_fresh_ublk_table(recover_ids, ublk_json_path);
                return Err(e);
            }
        };

        let (dev_id, unavail) = match ready_rx
            .recv()
            .context("vdev thread died before ready")
            .and_then(|r| r.map_err(|e| anyhow::anyhow!(e)))
        {
            Ok(pair) => pair,
            Err(e) => {
                let _ = thread.join();
                cleanup_vdev_threads(&vdevs, &mut dev_threads);
                cleanup_failed_fresh_ublk_table(recover_ids, ublk_json_path);
                return Err(e);
            }
        };
        user_recovery_unavailable |= unavail;

        vdevs.push(VdevInfo {
            name: name.clone(),
            dev_id,
            bdev_path: PathBuf::from(format!("/dev/ublkb{dev_id}")),
            symlink_path: None,
            size_bytes: size,
            guest_telemetry,
        });
        dev_threads.push(thread);
    }

    Ok((vdevs, dev_threads, user_recovery_unavailable))
}

fn cleanup_vdev_threads(vdevs: &[VdevInfo], dev_threads: &mut Vec<JoinHandle<()>>) {
    for v in vdevs {
        if let Ok(ctrl) = UblkCtrl::new_simple(v.dev_id) {
            let _ = ctrl.kill_dev();
        }
    }
    for t in dev_threads.drain(..) {
        let _ = t.join();
    }
    for v in vdevs {
        if let Ok(ctrl) = UblkCtrl::new_simple(v.dev_id) {
            let _ = del_dev_async_with_fallback(&ctrl, v.dev_id);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn run_vdev_device<F: FnOnce(i32)>(
    vdev: usize,
    size: u64,
    io_align: u32,
    read_only: bool,
    recover_dev_id: Option<i32>,
    coord: CoordHandle,
    bridge: Arc<QueueBridge>,
    guest_telemetry: Arc<GuestVdevTelemetry>,
    ready_tx: &mpsc::Sender<Result<(i32, bool), String>>,
    on_pre_start: F,
) -> Result<()> {
    let lbs_shift = logical_bs_shift_for_io_align(io_align);
    let pbs_shift = lbs_shift.max(12);
    let attrs = if read_only {
        libublk::sys::UBLK_ATTR_VOLATILE_CACHE | libublk::sys::UBLK_ATTR_READ_ONLY
    } else {
        libublk::sys::UBLK_ATTR_VOLATILE_CACHE
    };

    let (ctrl, user_recovery_unavailable) = if let Some(dev_id) = recover_dev_id {
        let simple = UblkCtrl::new_simple(dev_id)
            .with_context(|| format!("open simple ublk ctrl for recovery id {dev_id}"))?;
        simple
            .start_user_recover()
            .with_context(|| format!("start_user_recover for ublk {dev_id}"))?;
        let ctrl = libublk::ctrl::UblkCtrlBuilder::default()
            .name("ferraid")
            .id(dev_id)
            .nr_queues(1u16)
            .depth(64u16)
            .ctrl_flags(USER_RECOVERY_FLAGS)
            .dev_flags(UblkFlags::UBLK_DEV_F_RECOVER_DEV)
            .build()
            .with_context(|| format!("build recovering ublk ctrl for id {dev_id}"))?;
        (ctrl, false)
    } else {
        match libublk::ctrl::UblkCtrlBuilder::default()
            .name("ferraid")
            .id(-1)
            .nr_queues(1u16)
            .depth(64u16)
            .ctrl_flags(USER_RECOVERY_FLAGS)
            .dev_flags(UblkFlags::UBLK_DEV_F_ADD_DEV)
            .build()
        {
            Ok(ctrl) => (ctrl, false),
            Err(first_err) => {
                log::warn!(
                    "kernel rejected UBLK_F_USER_RECOVERY flags ({first_err}); falling back to standard ublk attach"
                );
                let ctrl = libublk::ctrl::UblkCtrlBuilder::default()
                    .name("ferraid")
                    .id(-1)
                    .nr_queues(1u16)
                    .depth(64u16)
                    .dev_flags(UblkFlags::UBLK_DEV_F_ADD_DEV)
                    .build()
                    .context("build ublk control device (fallback)")?;
                (ctrl, true)
            }
        }
    };

    // Persist this vdev's `dev_id` into `ublk.json` strictly BEFORE
    // `ctrl.run_target(...)` issues `UBLK_U_CMD_START_DEV` and triggers udev
    // (`ferraid internal udev-link`).
    if !user_recovery_unavailable {
        on_pre_start(ctrl.dev_info().dev_id as i32);
    }

    let tgt_init = move |dev: &mut UblkDev| {
        let tgt = &mut dev.tgt;
        tgt.dev_size = size;
        tgt.params = libublk::sys::ublk_params {
            types: libublk::sys::UBLK_PARAM_TYPE_BASIC,
            basic: libublk::sys::ublk_param_basic {
                attrs,
                logical_bs_shift: lbs_shift,
                physical_bs_shift: pbs_shift,
                io_opt_shift: pbs_shift,
                io_min_shift: lbs_shift,
                max_sectors: dev.dev_info.max_io_buf_bytes >> 9,
                dev_sectors: size >> 9,
                ..Default::default()
            },
            ..Default::default()
        };
        Ok(())
    };

    let ready = ready_tx.clone();
    let device_fn = move |ctrl: &UblkCtrl| {
        let dev_id = ctrl.dev_info().dev_id as i32;
        log::info!(
            "vdev {} online as ublk device {} (recovered={}, user_recovery_unavailable={})",
            vdev,
            dev_id,
            recover_dev_id.is_some(),
            user_recovery_unavailable
        );
        let _ = ready.send(Ok((dev_id, user_recovery_unavailable)));
    };

    let q_handler = move |qid: u16, dev: &UblkDev| {
        vd_queue_fn(
            qid,
            dev,
            vdev,
            read_only,
            coord.clone(),
            bridge.clone(),
            guest_telemetry.clone(),
        );
    };

    let run_res = ctrl.run_target(tgt_init, q_handler, device_fn);
    // Delete freshly added (`UBLK_DEV_F_ADD_DEV`) devices asynchronously BEFORE
    // `UblkCtrlInner::drop` runs synchronous `UBLK_U_CMD_DEL_DEV`, so
    // `ferraid down --force` on a mounted/open vdev never deadlocks waiting for
    // `dev_threads` to join.
    if recover_dev_id.is_none() {
        let dev_id = ctrl.dev_info().dev_id as i32;
        let _ = del_dev_async_with_fallback(&ctrl, dev_id);
    }
    run_res.context("run_target")?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_expected() -> Vec<ExpectedVdev> {
        vec![
            ExpectedVdev {
                member_guid: "aa".repeat(32),
                name: "d0".into(),
                size_bytes: 16 << 20,
            },
            ExpectedVdev {
                member_guid: "bb".repeat(32),
                name: "d1".into(),
                size_bytes: 32 << 20,
            },
        ]
    }

    fn sample_table(pool_guid: &str) -> UblkRecoveryTable {
        UblkRecoveryTable {
            schema_version: UBLK_TABLE_SCHEMA_VERSION,
            pool_guid: pool_guid.into(),
            recovery_reissue: true,
            devices: vec![
                UblkDeviceEntry {
                    member_guid: "aa".repeat(32),
                    name: "d0".into(),
                    dev_id: 2,
                    size_bytes: 16 << 20,
                },
                UblkDeviceEntry {
                    member_guid: "bb".repeat(32),
                    name: "d1".into(),
                    dev_id: 5,
                    size_bytes: 32 << 20,
                },
            ],
        }
    }

    #[test]
    fn validate_recovery_table_accepts_exact_match() {
        let pool_guid = "11".repeat(32);
        let table = sample_table(&pool_guid);
        assert_eq!(
            validate_recovery_table(&table, &pool_guid, &sample_expected()),
            RecoveryTableCheck::Valid(vec![2, 5])
        );
    }

    #[test]
    fn validate_recovery_table_rejects_mismatches() {
        let pool_guid = "11".repeat(32);
        let exp = sample_expected();

        // Wrong schema version
        let mut t = sample_table(&pool_guid);
        t.schema_version = 99;
        assert!(matches!(
            validate_recovery_table(&t, &pool_guid, &exp),
            RecoveryTableCheck::Invalid(_)
        ));

        // Wrong pool GUID
        let t = sample_table(&"22".repeat(32));
        assert!(matches!(
            validate_recovery_table(&t, &pool_guid, &exp),
            RecoveryTableCheck::Invalid(_)
        ));

        // Partial table (missing second vdev)
        let mut t = sample_table(&pool_guid);
        t.devices.pop();
        assert!(matches!(
            validate_recovery_table(&t, &pool_guid, &exp),
            RecoveryTableCheck::Invalid(_)
        ));

        // Size mismatch
        let mut t = sample_table(&pool_guid);
        t.devices[1].size_bytes += 4096;
        assert!(matches!(
            validate_recovery_table(&t, &pool_guid, &exp),
            RecoveryTableCheck::Invalid(_)
        ));

        // Duplicate dev_id
        let mut t = sample_table(&pool_guid);
        t.devices[1].dev_id = t.devices[0].dev_id;
        assert!(matches!(
            validate_recovery_table(&t, &pool_guid, &exp),
            RecoveryTableCheck::Invalid(_)
        ));

        // Negative dev_id
        let mut t = sample_table(&pool_guid);
        t.devices[0].dev_id = -1;
        assert!(matches!(
            validate_recovery_table(&t, &pool_guid, &exp),
            RecoveryTableCheck::Invalid(_)
        ));
    }

    #[test]
    fn del_dev_async_fallback_triggers_only_on_unsupported_errnos() {
        assert!(is_del_dev_async_unsupported(&UblkError::UringIOError(
            -libc::EOPNOTSUPP
        )));
        assert!(is_del_dev_async_unsupported(&UblkError::UringIOError(
            -libc::EINVAL
        )));
        assert!(is_del_dev_async_unsupported(&UblkError::UringIOError(-524)));
        assert!(is_del_dev_async_unsupported(&UblkError::OtherError(
            -libc::EOPNOTSUPP
        )));
        assert!(is_del_dev_async_unsupported(&UblkError::IOError(
            std::io::Error::from_raw_os_error(libc::EINVAL)
        )));

        assert!(!is_del_dev_async_unsupported(&UblkError::UringIOError(
            -libc::ENOENT
        )));
        assert!(!is_del_dev_async_unsupported(&UblkError::UringIOError(
            -libc::EBUSY
        )));
        assert!(!is_del_dev_async_unsupported(&UblkError::UringIOError(
            -libc::EPERM
        )));
        assert!(!is_del_dev_async_unsupported(&UblkError::UringTimeout));
        assert!(!is_del_dev_async_unsupported(&UblkError::QueueIsDown));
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
    fn return_to_pool_recycles_read_and_write_buffers_with_zero_reallocation() {
        let pool = RefCell::new(ScratchPool::new(4));

        // First READ allocates one buffer and hands it to the coordinator.
        let read_buf = ScratchPool::take_pooled(&pool, 8192).into_inner();
        let first_ptr = read_buf.as_ptr();

        // Simulate a successful READ reply returning the same buffer.
        {
            let mut guest = vec![0u8; 8192];
            let returned = ReturnToPool::new(&pool, read_buf);
            guest.copy_from_slice(returned.as_slice());
        }

        // Next WRITE reuses the exact same backing allocation with zero alloc.
        let write_buf = ScratchPool::take_pooled(&pool, 4096).into_inner();
        assert_eq!(write_buf.as_ptr(), first_ptr);

        // Simulate an error reply: ReturnToPool still recycles the buffer.
        {
            let _returned = ReturnToPool::new(&pool, write_buf);
        }

        // Follow-up READ reuses the exact same allocation again.
        let read_buf2 = ScratchPool::take_pooled(&pool, 8192).into_inner();
        assert_eq!(read_buf2.as_ptr(), first_ptr);
    }

    #[test]
    fn record_vdev_in_ublk_table_records_incrementally_and_preserves_siblings() {
        let dir =
            std::env::temp_dir().join(format!("ferraid_ublk_prestart_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let ublk_path = dir.join("ublk.json");
        let pool_guid = "11".repeat(32);

        // First vdev recorded before START_DEV creates the table immediately.
        let e0 = UblkDeviceEntry {
            member_guid: "aa".repeat(32),
            name: "d0".into(),
            dev_id: 2,
            size_bytes: 16 << 20,
        };
        record_vdev_in_ublk_table(&ublk_path, &pool_guid, e0.clone()).unwrap();
        let t1 = read_ublk_table(&ublk_path).unwrap().unwrap();
        assert_eq!(t1.devices, vec![e0.clone()]);

        // Second vdev appends while preserving the first.
        let e1 = UblkDeviceEntry {
            member_guid: "bb".repeat(32),
            name: "d1".into(),
            dev_id: 5,
            size_bytes: 32 << 20,
        };
        record_vdev_in_ublk_table(&ublk_path, &pool_guid, e1.clone()).unwrap();
        let t2 = read_ublk_table(&ublk_path).unwrap().unwrap();
        assert_eq!(t2.devices, vec![e0.clone(), e1.clone()]);

        // Updating d0 in place (e.g. during user-recovery) preserves sibling d1.
        let e0_renamed = UblkDeviceEntry {
            name: "media0".into(),
            ..e0
        };
        record_vdev_in_ublk_table(&ublk_path, &pool_guid, e0_renamed.clone()).unwrap();
        let t3 = read_ublk_table(&ublk_path).unwrap().unwrap();
        assert_eq!(t3.devices, vec![e0_renamed, e1]);

        // Cleanup on fresh failure removes partial table; recovery leaves it intact.
        cleanup_failed_fresh_ublk_table(Some(&[2, 5]), Some(&ublk_path));
        assert!(ublk_path.exists());
        cleanup_failed_fresh_ublk_table(None, Some(&ublk_path));
        assert!(!ublk_path.exists());

        let _ = std::fs::remove_dir_all(&dir);
    }
}
