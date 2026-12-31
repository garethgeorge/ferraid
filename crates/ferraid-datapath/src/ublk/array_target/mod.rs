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

mod attach;
mod queue_pump;
mod recovery;
#[cfg(test)]
mod tests;

#[cfg(any(test, feature = "test-utils"))]
pub use super::mock::{MockUblkDev, MockUblkDevState, MockUblkKernel};
#[cfg(any(test, feature = "test-utils"))]
pub(crate) use attach::attach_vdevs;
pub use attach::{attach_or_recover_vdevs, attach_or_recover_vdevs_with_backend};
#[cfg(any(test, feature = "test-utils"))]
pub use recovery::force_delete_quiesced_vdevs;
pub use recovery::{
    KernelUblkBackend, SpawnedUblkVdev, UblkCtrlBackend, UblkRecoveryContext, UblkVdevSpawnParams,
    force_delete_quiesced_vdevs_checked, force_delete_quiesced_vdevs_checked_with_backend,
};

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread::JoinHandle;

use anyhow::{Context, Result};
#[cfg(any(test, feature = "test-utils"))]
use ferraid_core::array::OpKind;
use ferraid_core::disk_ref::DiskRef;
use ferraid_core::meta::ArrayMeta;
use ferraid_proto::rpc::StopPhaseKind;
use ferraid_proto::status::{
    ArrayStatus, CompletedJob, JobHandle, JobOutcome, JobPollStatus, OpProgress,
};

use crate::coordinator::{self, AttachedVdevBinding, CoordHandle};
use crate::disk::pool_lock::{
    UblkConfigHashMode, remove_pool_symlinks_for_pool, remove_ublk_table_locked,
};
use crate::io::metered_dev::AtomicIoClassHist;

use attach::{spawn_one_vdev_with_rollback, try_attach_member_symlink};
use recovery::{DelErrors, attach_del_errors_context, format_del_errors, teardown_ublk_devices};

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
    pub(super) fn to_binding(&self) -> AttachedVdevBinding {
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

pub(super) fn teardown_attached_vdevs(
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
        .map_err(|(e, del_errors)| attach_del_errors_context(e, &pool_guid_hex, del_errors))?;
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
            attach::shutdown_boot(boot);
            return Err(e);
        }
    };
    attach_vdevs(boot, outcome)
}
