//! `UBLK_F_USER_RECOVERY` table validation, kernel device control backend
//! (`UblkCtrlBackend` / `KernelUblkBackend`), and deadlock-free two-phase
//! `kill_dev` → `del_dev` teardown helpers.

use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;
use std::sync::Arc;
use std::thread::JoinHandle;

use anyhow::Result;
use libublk::ctrl::UblkCtrl;

use crate::coordinator::{CoordHandle, QueueBridge};
use crate::disk::pool_lock::{UBLK_TABLE_SCHEMA_VERSION, UblkDeviceEntry, UblkRecoveryTable};
use crate::io::metered_dev::AtomicIoClassHist;
use crate::ublk::{del_dev_async_with_fallback, is_ublk_not_found, logical_bs_shift_for_io_align};

use super::queue_pump::spawn_vdev_device;

/// Optional runtime context for `UBLK_F_USER_RECOVERY` (`ublk.json`) and
/// `/dev/disk/by-ferraid/<pool>/<member>` symlink management passed to
/// [`super::attach_or_recover_vdevs`].
#[derive(Debug, Clone, Default)]
pub struct UblkRecoveryContext {
    /// Path to `/run/ferraid/pools/<pool_guid>/ublk.json`.
    pub ublk_json_path: Option<PathBuf>,
    /// Base directory for `/dev/disk/by-ferraid/<pool>/<member>` symlinks.
    pub symlink_base_dir: Option<PathBuf>,
}

/// Expected per-vdev identity checked against a persisted [`UblkRecoveryTable`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct ExpectedVdev {
    pub(super) label: String,
    pub(super) size_bytes: u64,
}

/// Result of pure structural validation of a [`UblkRecoveryTable`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum RecoveryTableCheck {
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
pub(super) fn validate_recovery_table(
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
pub(super) fn verify_quiesced_vdev_params(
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
        del_dev_async_with_fallback(&ctrl, dev_id).map(|_| ())
    }
}

/// Probe a single kernel ublk device `dev_id` and confirm it is currently
/// `UBLK_S_DEV_QUIESCED` with byte size, `UBLK_ATTR_READ_ONLY` flag, and
/// `logical_bs_shift` matching the expected vdev geometry and mode.
pub(super) fn probe_quiesced_vdev(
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

pub(super) type DelErrors = Vec<(i32, libublk::UblkError)>;

/// Two-phase ublk teardown to prevent kernel AB-BA D-state deadlocks:
/// 1. Pass 1: `kill_dev()` across ALL `kill_ids` so every queue unblocks.
/// 2. Run `between_kill_and_del()` (e.g. joining `dev_threads`, which already
///    deletes fresh `UBLK_DEV_F_ADD_DEV` devices asynchronously before drop).
/// 3. Pass 2: `del_dev()` across `del_ids`.
///
/// Returns `(killed, deleted, del_errors)` where `del_errors` collects any
/// non-`ENODEV`/`ENOENT` deletion failures (e.g., `EPERM`, `EBUSY`).
pub(super) fn teardown_ublk_devices(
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
                if !is_ublk_not_found(&e) {
                    del_errors.push((dev_id, e));
                }
            }
        }
    }
    (killed, deleted, del_errors)
}

pub(super) fn format_del_errors(
    pool_guid: &str,
    noun: &str,
    mut del_errors: DelErrors,
) -> anyhow::Error {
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

pub(super) fn attach_del_errors_context(
    err: anyhow::Error,
    pool_guid_hex: &str,
    del_errors: DelErrors,
) -> anyhow::Error {
    if del_errors.is_empty() {
        return err;
    }
    let del_err = format_del_errors(pool_guid_hex, "ublk device(s)", del_errors);
    log::warn!("{del_err:#}");
    err.context(format!("{del_err:#}"))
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

pub(super) fn force_delete_quiesced_vdevs_report(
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
