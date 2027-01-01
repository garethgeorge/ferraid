pub mod array_target;
#[cfg(any(test, feature = "test-utils"))]
mod mock;
#[cfg(any(test, feature = "test-utils"))]
pub mod passthrough;
#[cfg(any(test, feature = "test-utils"))]
pub mod ramdisk;

use std::rc::Rc;
use std::sync::mpsc;
use std::thread::JoinHandle;

use anyhow::{Context, Result};
use libublk::ctrl::UblkCtrl;
use libublk::helpers::IoBuf;
use libublk::io::{UblkDev, UblkQueue};
use libublk::{BufDesc, UblkError, UblkFlags};

/// Kernel ublk feature flags enabling crash-surviving user recovery with
/// automatic kernel reissue of quiesced in-flight IOs after a worker restart.
const USER_RECOVERY_FLAGS: u64 =
    (libublk::sys::UBLK_F_USER_RECOVERY | libublk::sys::UBLK_F_USER_RECOVERY_REISSUE) as u64;

/// Decode a ublk I/O descriptor into `(op, offset_bytes, len_bytes)`.
///
/// Widens `nr_sectors` to `u64` before shifting by 9 so large sector counts
/// cannot wrap a `u32` shift before bounds checking against the queue buffer.
#[inline]
pub(crate) fn decode_ublk_iod(iod: &libublk::sys::ublksrv_io_desc) -> (u32, u64, u64) {
    let op = iod.op_flags & 0xff;
    let off = iod.start_sector << 9;
    let bytes = u64::from(iod.nr_sectors) << 9;
    (op, off, bytes)
}

#[inline]
pub(crate) fn logical_bs_shift_for_io_align(io_align: u32) -> u8 {
    io_align.max(512).trailing_zeros() as u8
}

/// Build basic [`libublk::sys::ublk_params`] with `UBLK_PARAM_TYPE_BASIC` and
/// `UBLK_ATTR_VOLATILE_CACHE` (plus any `extra_attrs` such as
/// `UBLK_ATTR_READ_ONLY`).
///
/// `UBLK_ATTR_VOLATILE_CACHE` is mandatory: without it the kernel treats the
/// ublk device as write-through and never forwards guest `FLUSH` commands.
pub(crate) fn basic_ublk_params(
    size_bytes: u64,
    max_io_buf_bytes: u32,
    logical_bs_shift: u8,
    physical_bs_shift: u8,
    io_opt_shift: u8,
    extra_attrs: u32,
) -> libublk::sys::ublk_params {
    libublk::sys::ublk_params {
        types: libublk::sys::UBLK_PARAM_TYPE_BASIC,
        basic: libublk::sys::ublk_param_basic {
            attrs: libublk::sys::UBLK_ATTR_VOLATILE_CACHE | extra_attrs,
            logical_bs_shift,
            physical_bs_shift,
            io_opt_shift,
            io_min_shift: logical_bs_shift,
            max_sectors: max_io_buf_bytes >> 9,
            dev_sectors: size_bytes >> 9,
            ..Default::default()
        },
        ..Default::default()
    }
}

/// Build basic [`libublk::sys::ublk_params`] for an array data vdev given its
/// effective `io_align` and `read_only` flag (`physical_bs_shift = io_opt_shift
/// = logical_bs_shift.max(12)`).
pub(crate) fn basic_ublk_params_for_io_align(
    size_bytes: u64,
    max_io_buf_bytes: u32,
    io_align: u32,
    read_only: bool,
) -> libublk::sys::ublk_params {
    let lbs_shift = logical_bs_shift_for_io_align(io_align);
    let pbs_shift = lbs_shift.max(12);
    let extra_attrs = if read_only {
        libublk::sys::UBLK_ATTR_READ_ONLY
    } else {
        0
    };
    basic_ublk_params(
        size_bytes,
        max_io_buf_bytes,
        lbs_shift,
        pbs_shift,
        pbs_shift,
        extra_attrs,
    )
}

/// Monomorphized per-queue ublk IO handler (no `dyn Trait`).
pub(crate) trait UblkIoHandler: 'static {
    /// Spawn any auxiliary queue-thread tasks (e.g. a completion pump) onto
    /// `exe` alongside the per-tag IO workers.
    fn spawn_aux<'dev>(&self, _exe: &smol::LocalExecutor<'dev>) {}

    /// Called once when the underlying `UblkQueue` transitions into idle state.
    fn on_idle(&self) {}

    /// Execute one ublk IO request and return the ublk completion status
    /// (bytes transferred or negative errno).
    async fn handle_io(&self, q: &UblkQueue<'_>, tag: u16, io_buf: &mut [u8]) -> i32;
}

async fn run_ublk_tag_task<H: UblkIoHandler>(
    q: &UblkQueue<'_>,
    tag: u16,
    handler: &H,
) -> Result<(), UblkError> {
    let mut buf = IoBuf::<u8>::new(q.dev.dev_info.max_io_buf_bytes as usize);

    q.submit_io_prep_cmd(tag, BufDesc::Slice(buf.as_slice()), 0, Some(&buf))
        .await?;

    loop {
        let res = handler.handle_io(q, tag, buf.as_mut_slice()).await;
        q.submit_io_commit_cmd(tag, BufDesc::Slice(buf.as_slice()), res)
            .await?;
    }
}

/// Run one ublk queue event loop using the proven `UblkQueue` +
/// `smol::LocalExecutor` + `0..depth` per-tag `IoBuf` prep/commit loop +
/// `wait_and_handle_io_events`.
pub(crate) fn run_ublk_queue<H: UblkIoHandler>(
    qid: u16,
    dev: &UblkDev,
    task_name: &'static str,
    handler: Rc<H>,
) {
    let depth = dev.dev_info.queue_depth;
    let q_rc = Rc::new(UblkQueue::new(qid, dev).unwrap());
    let exe_rc = Rc::new(smol::LocalExecutor::new());
    let exe = exe_rc.clone();
    let mut f_vec = Vec::with_capacity(depth as usize);

    for tag in 0..depth {
        let q = q_rc.clone();
        let h = handler.clone();
        f_vec.push(exe.spawn(async move {
            match run_ublk_tag_task(&q, tag, &*h).await {
                Err(UblkError::QueueIsDown) | Ok(_) => {}
                Err(e) => log::error!("{task_name} failed for tag {tag}: {e}"),
            }
        }));
    }
    handler.spawn_aux(&exe);

    smol::block_on(exe_rc.run(async move {
        let was_idle = std::cell::Cell::new(false);
        let run_ops = || {
            while exe.try_tick() {}
            let is_idle = q_rc.is_idle();
            if is_idle && !was_idle.replace(true) {
                handler.on_idle();
            } else if !is_idle {
                was_idle.set(false);
            }
        };
        let done = || f_vec.iter().all(|task| task.is_finished());

        if let Err(e) = libublk::wait_and_handle_io_events(&q_rc, Some(20), run_ops, done).await {
            log::error!("wait_and_handle_io_events failed: {e}");
        }
    }));
}

#[derive(Clone, Copy, Debug)]
pub(crate) enum UblkCtrlMode {
    /// Fresh `UBLK_DEV_F_ADD_DEV` without `UBLK_F_USER_RECOVERY`.
    #[cfg(any(test, feature = "test-utils"))]
    FreshBasic,
    /// Fresh `UBLK_DEV_F_ADD_DEV` attempting `USER_RECOVERY_FLAGS`, falling back
    /// to basic `ADD_DEV` when the kernel rejects user recovery.
    FreshWithUserRecovery,
    /// Recover an existing quiesced device `dev_id` via `start_user_recover`
    /// + `UBLK_DEV_F_RECOVER_DEV`.
    Recover(i32),
}

pub(crate) struct UblkSpawnSpec {
    pub(crate) thread_name: String,
    pub(crate) dev_name: &'static str,
    pub(crate) queue_depth: u16,
    pub(crate) mode: UblkCtrlMode,
}

/// Result of preparing target-specific backing state inside [`spawn_ublk_device`].
pub(crate) struct PreparedUblkTarget<G, TgtInit> {
    pub(crate) tgt_init: TgtInit,
    /// Guard value kept alive until `ctrl.run_target` returns (e.g. open `File`).
    pub(crate) guard: G,
}

fn build_ctrl(
    name: &'static str,
    id: i32,
    depth: u16,
    ctrl_flags: u64,
    dev_flags: UblkFlags,
) -> std::result::Result<UblkCtrl, UblkError> {
    libublk::ctrl::UblkCtrlBuilder::default()
        .name(name)
        .id(id)
        .nr_queues(1u16)
        .depth(depth)
        .ctrl_flags(ctrl_flags)
        .dev_flags(dev_flags)
        .build()
}

fn build_ublk_ctrl(name: &'static str, depth: u16, mode: UblkCtrlMode) -> Result<(UblkCtrl, bool)> {
    match mode {
        #[cfg(any(test, feature = "test-utils"))]
        UblkCtrlMode::FreshBasic => {
            let ctrl = build_ctrl(name, -1, depth, 0, UblkFlags::UBLK_DEV_F_ADD_DEV)
                .context("build ublk control device")?;
            Ok((ctrl, false))
        }
        UblkCtrlMode::FreshWithUserRecovery => {
            match build_ctrl(
                name,
                -1,
                depth,
                USER_RECOVERY_FLAGS,
                UblkFlags::UBLK_DEV_F_ADD_DEV,
            ) {
                Ok(ctrl) => Ok((ctrl, false)),
                Err(first_err) => {
                    log::warn!(
                        "kernel rejected UBLK_F_USER_RECOVERY flags ({first_err}); \
                         falling back to standard ublk attach"
                    );
                    let ctrl = build_ctrl(name, -1, depth, 0, UblkFlags::UBLK_DEV_F_ADD_DEV)
                        .context("build ublk control device (fallback)")?;
                    Ok((ctrl, true))
                }
            }
        }
        UblkCtrlMode::Recover(dev_id) => {
            let simple = UblkCtrl::new_simple(dev_id)
                .with_context(|| format!("open simple ublk ctrl for recovery id {dev_id}"))?;
            simple
                .start_user_recover()
                .with_context(|| format!("start_user_recover for ublk {dev_id}"))?;
            let ctrl = build_ctrl(
                name,
                dev_id,
                depth,
                USER_RECOVERY_FLAGS,
                UblkFlags::UBLK_DEV_F_RECOVER_DEV,
            )
            .with_context(|| format!("build recovering ublk ctrl for id {dev_id}"))?;
            Ok((ctrl, false))
        }
    }
}

/// Spawn a ublk device thread, wait on its `mpsc` readiness channel, run
/// `ctrl.run_target`, and delete fresh `UBLK_DEV_F_ADD_DEV` devices
/// asynchronously before `UblkCtrl` drops.
///
/// Any non-`ENODEV`/`ENOENT` deletion error from `del_dev_async_with_fallback`
/// is surfaced to `on_del_err` (and attached to any startup `run_target` error)
/// instead of being silently discarded.
///
/// Returns `((dev_id, user_recovery_unavailable), JoinHandle)` once online,
/// joining the spawned thread before propagating any startup error.
pub(crate) fn spawn_ublk_device_with_teardown<G, Prep, TgtInit, PreStart, QFn, OnOnline, OnDelErr>(
    spec: UblkSpawnSpec,
    prepare: Prep,
    on_pre_start: PreStart,
    q_handler: QFn,
    on_online: OnOnline,
    on_del_err: OnDelErr,
) -> Result<((i32, bool), JoinHandle<()>)>
where
    G: 'static,
    Prep: FnOnce() -> Result<PreparedUblkTarget<G, TgtInit>> + Send + 'static,
    TgtInit: FnOnce(&mut UblkDev) -> std::result::Result<(), UblkError> + Send + 'static,
    PreStart: FnOnce(i32, bool) + Send + 'static,
    QFn: FnOnce(u16, &UblkDev) + Send + Sync + Clone + 'static,
    OnOnline: FnOnce(&UblkCtrl, i32, bool) + Send + Sync + 'static,
    OnDelErr: FnOnce(i32, UblkError) + Send + 'static,
{
    let (ready_tx, ready_rx) = mpsc::channel::<std::result::Result<(i32, bool), String>>();
    let thread_ready = ready_tx.clone();
    let thread = std::thread::Builder::new()
        .name(spec.thread_name)
        .spawn(move || {
            let res = (|| -> Result<()> {
                let prepared = prepare()?;
                let (ctrl, user_recovery_unavailable) =
                    build_ublk_ctrl(spec.dev_name, spec.queue_depth, spec.mode)?;
                let dev_id = ctrl.dev_info().dev_id as i32;
                on_pre_start(dev_id, user_recovery_unavailable);

                let ready_ok = thread_ready.clone();
                let device_fn = move |ctrl: &UblkCtrl| {
                    let dev_id = ctrl.dev_info().dev_id as i32;
                    on_online(ctrl, dev_id, user_recovery_unavailable);
                    let _ = ready_ok.send(Ok((dev_id, user_recovery_unavailable)));
                };

                let run_res = ctrl.run_target(prepared.tgt_init, q_handler, device_fn);
                // Delete freshly added (`UBLK_DEV_F_ADD_DEV`) devices
                // asynchronously BEFORE `UblkCtrlInner::drop` runs synchronous
                // `UBLK_U_CMD_DEL_DEV`, so forced teardown on a mounted/open
                // vdev never deadlocks waiting for queue threads to join.
                let mut del_err: Option<UblkError> = None;
                if !matches!(spec.mode, UblkCtrlMode::Recover(_))
                    && let Err(e) = del_dev_async_with_fallback(&ctrl, dev_id)
                    && !is_ublk_not_found(&e)
                {
                    del_err = Some(e);
                }
                drop(prepared.guard);
                match (run_res, del_err) {
                    (Ok(_), None) => Ok(()),
                    (Ok(_), Some(de)) => {
                        on_del_err(dev_id, de);
                        Ok(())
                    }
                    (Err(re), None) => Err(re).context("run_target"),
                    (Err(re), Some(de)) => {
                        let msg = format!(
                            "run_target failed ({re}); ublk {dev_id} del_dev also failed ({de})"
                        );
                        on_del_err(dev_id, de);
                        Err(anyhow::anyhow!(msg))
                    }
                }
            })();
            if let Err(e) = res {
                log::error!("{} device failed: {e:#}", spec.dev_name);
                let _ = thread_ready.send(Err(format!("{e:#}")));
            }
        })
        .context("spawn ublk device thread")?;

    match ready_rx
        .recv()
        .context("ublk device thread died before ready")
        .and_then(|r| r.map_err(|e| anyhow::anyhow!(e)))
    {
        Ok(pair) => Ok((pair, thread)),
        Err(e) => {
            let _ = thread.join();
            Err(e)
        }
    }
}

/// Convenience wrapper around [`spawn_ublk_device_with_teardown`] that logs
/// any non-`ENODEV`/`ENOENT` async deletion error.
#[cfg(any(test, feature = "test-utils"))]
pub(crate) fn spawn_ublk_device<G, Prep, TgtInit, PreStart, QFn, OnOnline>(
    spec: UblkSpawnSpec,
    prepare: Prep,
    on_pre_start: PreStart,
    q_handler: QFn,
    on_online: OnOnline,
) -> Result<((i32, bool), JoinHandle<()>)>
where
    G: 'static,
    Prep: FnOnce() -> Result<PreparedUblkTarget<G, TgtInit>> + Send + 'static,
    TgtInit: FnOnce(&mut UblkDev) -> std::result::Result<(), UblkError> + Send + 'static,
    PreStart: FnOnce(i32, bool) + Send + 'static,
    QFn: FnOnce(u16, &UblkDev) + Send + Sync + Clone + 'static,
    OnOnline: FnOnce(&UblkCtrl, i32, bool) + Send + Sync + 'static,
{
    spawn_ublk_device_with_teardown(
        spec,
        prepare,
        on_pre_start,
        q_handler,
        on_online,
        |dev_id, err| log::warn!("ublk {dev_id}: async teardown delete failed: {err}"),
    )
}

/// True when a `libublk` control operation failed because the target ublk
/// device (or `/dev/ublk-control`) does not exist (`-ENODEV` or `-ENOENT`).
pub(crate) fn is_ublk_not_found(err: &UblkError) -> bool {
    match err {
        UblkError::UringIOError(res) | UblkError::OtherError(res) => {
            *res == -libc::ENODEV || *res == -libc::ENOENT
        }
        UblkError::IOError(io_err) => matches!(
            io_err.raw_os_error(),
            Some(e) if e == libc::ENODEV || e == libc::ENOENT
        ),
        _ => false,
    }
}

/// True when `UblkCtrl::del_dev_async()` failed solely because the running
/// kernel does not support `UBLK_U_CMD_DEL_DEV_ASYNC`.
pub(crate) fn is_del_dev_async_unsupported(err: &UblkError) -> bool {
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
pub(crate) fn del_dev_async_with_fallback(
    ctrl: &UblkCtrl,
    dev_id: i32,
) -> std::result::Result<i32, UblkError> {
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decode_ublk_iod_widens_nr_sectors_without_u32_overflow() {
        let mut iod = libublk::sys::ublksrv_io_desc {
            op_flags: libublk::sys::UBLK_IO_OP_WRITE | (0xab << 8),
            nr_sectors: 8,
            start_sector: 16,
            addr: 0,
        };
        assert_eq!(
            decode_ublk_iod(&iod),
            (libublk::sys::UBLK_IO_OP_WRITE, 16 << 9, 8 << 9)
        );

        // A u32 shift `(nr_sectors << 9)` would silently wrap `(1 << 23) + 8`
        // down to 4096 bytes; widening to u64 preserves the true >4 GiB length.
        iod.nr_sectors = (1u32 << 23) + 8;
        let (_, _, bytes) = decode_ublk_iod(&iod);
        assert_eq!(bytes, ((1u64 << 23) + 8) << 9);
        assert!(u32::try_from(bytes).is_err());

        iod.nr_sectors = u32::MAX;
        assert_eq!(decode_ublk_iod(&iod).2, u64::from(u32::MAX) << 9);
    }

    #[test]
    fn basic_ublk_params_sets_volatile_cache_and_geometry() {
        let p = basic_ublk_params(
            16 << 20,
            524_288,
            9,
            12,
            12,
            libublk::sys::UBLK_ATTR_READ_ONLY,
        );
        assert_eq!(p.types, libublk::sys::UBLK_PARAM_TYPE_BASIC);
        assert_eq!(
            p.basic.attrs,
            libublk::sys::UBLK_ATTR_VOLATILE_CACHE | libublk::sys::UBLK_ATTR_READ_ONLY
        );
        assert_eq!(p.basic.logical_bs_shift, 9);
        assert_eq!(p.basic.physical_bs_shift, 12);
        assert_eq!(p.basic.io_opt_shift, 12);
        assert_eq!(p.basic.io_min_shift, 9);
        assert_eq!(p.basic.max_sectors, 524_288 >> 9);
        assert_eq!(p.basic.dev_sectors, (16 << 20) >> 9);

        let p_ro = basic_ublk_params_for_io_align(16 << 20, 524_288, 512, true);
        assert_eq!(p_ro.basic.attrs, p.basic.attrs);
        assert_eq!(p_ro.basic.logical_bs_shift, 9);
        assert_eq!(p_ro.basic.physical_bs_shift, 12);
        assert_eq!(p_ro.basic.io_opt_shift, 12);

        let p_4k = basic_ublk_params_for_io_align(16 << 20, 524_288, 4096, false);
        assert_eq!(p_4k.basic.attrs, libublk::sys::UBLK_ATTR_VOLATILE_CACHE);
        assert_eq!(p_4k.basic.logical_bs_shift, 12);
        assert_eq!(p_4k.basic.physical_bs_shift, 12);
        assert_eq!(p_4k.basic.io_opt_shift, 12);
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
    fn is_ublk_not_found_matches_only_enodev_and_enoent() {
        assert!(is_ublk_not_found(&UblkError::UringIOError(-libc::ENODEV)));
        assert!(is_ublk_not_found(&UblkError::UringIOError(-libc::ENOENT)));
        assert!(is_ublk_not_found(&UblkError::OtherError(-libc::ENODEV)));
        assert!(is_ublk_not_found(&UblkError::IOError(
            std::io::Error::from_raw_os_error(libc::ENOENT)
        )));

        assert!(!is_ublk_not_found(&UblkError::UringIOError(-libc::EPERM)));
        assert!(!is_ublk_not_found(&UblkError::UringIOError(-libc::EBUSY)));
        assert!(!is_ublk_not_found(&UblkError::UringIOError(-libc::EINVAL)));
        assert!(!is_ublk_not_found(&UblkError::IOError(
            std::io::Error::from_raw_os_error(libc::EACCES)
        )));
        assert!(!is_ublk_not_found(&UblkError::UringTimeout));
        assert!(!is_ublk_not_found(&UblkError::QueueIsDown));
    }
}
