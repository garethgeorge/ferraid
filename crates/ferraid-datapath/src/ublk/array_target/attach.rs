//! Post-recovery vdev attach & `UBLK_F_USER_RECOVERY` orchestration,
//! pre-start `ublk.json` persistence with rollback, quiesced fallback cleanup,
//! and `/dev/disk/by-ferraid/<pool>/<member>` symlink attachment.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicI32, Ordering};
use std::thread::JoinHandle;

use anyhow::{Context, Result};
use ferraid_core::disk_ref::DiskRef;
use ferraid_proto::rpc::{EventKind, Severity};

use crate::coordinator::{self, AttachedVdevBinding, CoordHandle, QueueBridge};
use crate::disk::pool_lock::{
    UblkConfigHashMode, UblkDeviceEntry, UblkRecoveryTable, ensure_member_symlink, read_ublk_table,
    remove_ublk_device_locked, remove_ublk_table_locked, upsert_ublk_device_locked,
};
use crate::io::metered_dev::AtomicIoClassHist;

use super::recovery::{
    DelErrors, ExpectedVdev, KernelUblkBackend, RecoveryTableCheck, SpawnedUblkVdev,
    UblkCtrlBackend, UblkRecoveryContext, UblkVdevSpawnParams, attach_del_errors_context,
    force_delete_quiesced_vdevs_report, format_del_errors, probe_quiesced_vdev,
    teardown_ublk_devices, validate_recovery_table,
};
use super::{ArrayHandle, VdevInfo, teardown_attached_vdevs};

pub(super) fn try_attach_member_symlink(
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

pub(super) fn shutdown_boot(boot: coordinator::CoordinatorBoot) {
    boot.handle.shutdown();
    let _ = boot.join.join();
}

/// Clean up orphaned quiesced devices (if a parsed table is present), remove
/// `ublk.json` strictly when zero non-`ENODEV`/`ENOENT` deletion errors
/// occurred, and emit a `ConfigMirrorDegraded` warning event before falling
/// back to fresh vdevs.
fn cleanup_quiesced_for_fallback(
    backend: &dyn UblkCtrlBackend,
    coord: &CoordHandle,
    pool_guid_hex: &str,
    ublk_json_path: Option<&Path>,
    table: Option<&UblkRecoveryTable>,
    err_log_prefix: &str,
    make_event_detail: impl FnOnce(usize) -> String,
) -> Result<()> {
    let (deleted, del_errors) = table
        .map(|t| force_delete_quiesced_vdevs_report(backend, t))
        .unwrap_or_else(|| (0, Vec::new()));
    if !del_errors.is_empty() {
        let err = format_del_errors(pool_guid_hex, "quiesced ublk device(s)", del_errors);
        log::error!("{err_log_prefix}: {err:#}");
        return Err(err);
    }
    if let Some(path) = ublk_json_path {
        let _ = remove_ublk_table_locked(path);
    }
    let detail = make_event_detail(deleted);
    log::warn!("{detail}");
    coord.emit_event(Severity::Warn, EventKind::ConfigMirrorDegraded { detail });
    Ok(())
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
    let ublk_json_path = recovery_ctx.as_ref().and_then(|c| c.ublk_json_path.clone());
    let symlink_base_dir = recovery_ctx
        .as_ref()
        .and_then(|c| c.symlink_base_dir.clone());

    let attached = (|| -> Result<_> {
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
            cleanup_quiesced_for_fallback(
                &*backend,
                &boot.handle,
                &pool_guid_hex,
                ublk_json_path.as_deref(),
                maybe_table.as_ref(),
                &format!("stale/partial ublk.json ({reason})"),
                |deleted| {
                    format!(
                        "stale/partial ublk.json ({reason}); cleaned {deleted} orphaned device(s) and falling back to fresh vdevs"
                    )
                },
            )?;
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
                    cleanup_quiesced_for_fallback(
                        &*backend,
                        &boot.handle,
                        &pool_guid_hex,
                        ublk_json_path.as_deref(),
                        Some(table),
                        "ublk user-recovery fallback cleanup failed",
                        |_| format!("ublk user-recovery failed: {e:#}; created fresh vdevs"),
                    )?;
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
                let (v, t, unavail) = spawn_all_vdevs(
                    &*backend,
                    &boot,
                    &boot_exposed_vdevs,
                    None,
                    &pool_guid_hex,
                    &config_hash_hex,
                    ublk_json_path.as_deref(),
                )?;
                (v, t, unavail, 0)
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

        Ok((
            vdevs,
            dev_threads,
            user_recovery_unavailable,
            reattached_vdevs,
            config_hash_hex,
        ))
    })();

    let (vdevs, dev_threads, user_recovery_unavailable, reattached_vdevs, config_hash_hex) =
        match attached {
            Ok(v) => v,
            Err(e) => {
                shutdown_boot(boot);
                return Err(e);
            }
        };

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

pub(super) fn cleanup_failed_fresh_ublk_table(
    recover_ids: Option<&[i32]>,
    ublk_json_path: Option<&Path>,
) {
    if recover_ids.is_none()
        && let Some(path) = ublk_json_path
    {
        let _ = remove_ublk_table_locked(path);
    }
}

pub(super) type SpawnOneResult =
    std::result::Result<(VdevInfo, Option<JoinHandle<()>>, bool), (anyhow::Error, DelErrors)>;

/// Spawn or user-recover a single ublk data vdev, persisting `(label, dev_id,
/// size_bytes)` into `ublk.json` strictly before `UBLK_U_CMD_START_DEV` and
/// rolling back any freshly created device + dead `ublk.json` entry if
/// `START_DEV` fails after `on_pre_start`.
#[allow(clippy::too_many_arguments)]
pub(super) fn spawn_one_vdev_with_rollback(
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
                }
                return Err(attach_del_errors_context(e, pool_guid_hex, del_errors));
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
