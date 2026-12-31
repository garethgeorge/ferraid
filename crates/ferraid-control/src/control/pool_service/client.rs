//! Client-side pool lifecycle helpers: `ferraid up` (systemd start),
//! `ferraid down` (mount-aware phased stop + `--force` orphan cleanup), and
//! `ferraid internal udev-link` read-only runtime lookup.

use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};
use ferraid_core::meta::{Guid, PoolGuid, PoolName};
use ferraid_proto::rpc::{ConflictReason, RpcRequest, RpcResponse, StopPhaseKind};
use ferraid_proto::status::EventKind;

use crate::control::ipc::{self, RpcClientError};
use crate::control::systemd::missing_service_unit_remediation;
use ferraid_datapath::disk::pool_lock::{
    PoolLockGuard, PoolLockedError, admin_sock_path, meta_json_path, mon_sock_path, pool_lock_path,
    read_ublk_table, remove_pool_symlinks_for_pool, remove_runtime_meta, remove_ublk_table,
    resolve_run_dir, scan_runtime_pools, ublk_json_path,
};
use ferraid_datapath::ublk::array_target;

use super::discovery::{
    PoolLiveness, discover_all_pools, discover_local_pools, match_pool_in_list,
    match_pool_in_list_or_access_denied,
};
use super::{
    CliExitError, DownOutcome, MountedVdevsRefusal, PoolServiceConfig, UpOutcome,
    check_local_pool_locality, default_by_ferraid_dir,
};

/// Format an actionable error message when `systemctl start <unit>` fails.
///
/// Systemd exit code `5` indicates `UNIT_NOT_FOUND` (the `ferraid@.service`
/// template unit is not installed on the host).
pub(super) fn format_systemctl_start_error(
    unit: &str,
    pool: &str,
    pool_guid: PoolGuid,
    code: Option<i32>,
    status: &str,
) -> String {
    if code == Some(5) {
        format!(
            "`systemctl start {unit}` failed with exit code 5 (unit not installed); {}",
            missing_service_unit_remediation(pool, pool_guid)
        )
    } else {
        format!("`systemctl start {unit}` failed with {status}")
    }
}

/// Validate a local pool and start `ferraid@<pool_guid>.service` via
/// `systemctl start`, returning a structured [`UpOutcome`] without writing
/// directly to stdout.
pub fn cmd_up_with_outcome<F>(cfg: PoolServiceConfig, on_starting: F) -> Result<UpOutcome>
where
    F: FnOnce(&str, &str),
{
    cmd_up_with_outcome_and_runner(cfg, on_starting, |unit| {
        Ok(Command::new("systemctl").args(["start", unit]).status()?)
    })
}

pub(super) fn cmd_up_with_outcome_and_runner<F, R>(
    cfg: PoolServiceConfig,
    on_starting: F,
    run_systemctl: R,
) -> Result<UpOutcome>
where
    F: FnOnce(&str, &str),
    R: FnOnce(&str) -> Result<std::process::ExitStatus>,
{
    let run_dir = resolve_run_dir(cfg.run_dir.as_deref());

    // Fast-path already running/unreachable local pools without scanning
    // `/sys/block`, then fall back to `discover_all_pools` to resolve stopped
    // local or foreign pools (refusing foreign pools before touching systemd).
    let locals = discover_local_pools(&run_dir, cfg.host_config_dir.as_deref());
    let target = if let Ok(kp) = match_pool_in_list(&locals, Some(&cfg.pool), false)
        && !kp.liveness.is_stopped()
    {
        kp.clone()
    } else {
        let all = discover_all_pools(&run_dir, cfg.host_config_dir.as_deref(), &cfg.scan)?;
        match_pool_in_list_or_access_denied(
            &all,
            Some(&cfg.pool),
            false,
            &run_dir,
            cfg.host_config_dir.as_deref(),
        )?
        .clone()
    };
    check_local_pool_locality(target.locality, &target.pool_name, target.pool_guid)?;
    match &target.liveness {
        PoolLiveness::Live => {
            return Err(CliExitError::conflict(
                format!(
                    "pool '{}' is already running (socket {})",
                    target.pool_name,
                    target.admin_sock.display()
                ),
                Some(ConflictReason::PoolLocked {
                    holder_pid: target.runtime_meta.as_ref().map(|m| m.pid),
                }),
            )
            .into());
        }
        PoolLiveness::Unreachable(err) => {
            return Err(CliExitError::conflict(
                format!(
                    "pool '{}' appears to be running but its control socket {} is unreachable ({err})",
                    target.pool_name,
                    target.admin_sock.display()
                ),
                Some(ConflictReason::PoolLocked {
                    holder_pid: target.runtime_meta.as_ref().map(|m| m.pid),
                }),
            )
            .into());
        }
        PoolLiveness::Stopped => {}
    }

    if !cfg.cli_scan_dirs.is_empty() {
        let hint_dirs = if !cfg.scan.extra_dirs.is_empty() {
            &cfg.scan.extra_dirs
        } else {
            &cfg.cli_scan_dirs
        };
        let joined = hint_dirs
            .iter()
            .map(|p| p.display().to_string())
            .collect::<Vec<_>>()
            .join(":");
        bail!(
            "`--scan-dir` cannot be forwarded to systemd (`ferraid@{}.service`); \
             set `FERRAID_SCAN_DIRS={joined}` in /etc/default/ferraid or pass --foreground",
            target.pool_guid.to_hex()
        );
    }

    if cfg.allow_missing_disks
        || cfg.read_only
        || cfg.intent_log_dir.is_some()
        || cfg.by_ferraid_dir.is_some()
    {
        bail!(
            "runtime override flags (--allow-missing-disks/--read-only/--intent-log-dir/\
             --by-ferraid-dir) cannot be forwarded to systemd; pass \
             --foreground or configure a ferraid@{}.service drop-in",
            target.pool_guid.to_hex()
        );
    }

    let unit = format!("ferraid@{}.service", target.pool_guid.to_hex());
    on_starting(&unit, &target.pool_name);
    let status = run_systemctl(&unit).with_context(|| {
        format!("invoke `systemctl start {unit}` (use --foreground without systemd)")
    })?;
    if !status.success() {
        let pool_guid = PoolGuid::try_from(target.pool_guid)
            .context("pool GUID must be non-zero for systemd start error")?;
        bail!(
            "{}",
            format_systemctl_start_error(
                &unit,
                &target.pool_name,
                pool_guid,
                status.code(),
                &status.to_string(),
            )
        );
    }
    Ok(UpOutcome {
        pool: target.pool_name.clone(),
        array_guid: target.pool_guid,
        unit,
    })
}

/// Clean up orphaned runtime state (`ublk.json`, `meta.json`, stale sockets,
/// and `/dev/disk/by-ferraid` symlinks) strictly under a held [`PoolLockGuard`]
/// (`P0-6`). Returns `Ok(Some(deleted))` if `ublk.json` existed under the lock.
fn cleanup_orphan_runtime(
    run_dir: &Path,
    pool_guid: Guid,
    pool_name: &str,
    by_ferraid_dir: Option<&Path>,
    lock: &PoolLockGuard,
) -> Result<Option<usize>> {
    cleanup_orphan_runtime_with_backend(
        run_dir,
        pool_guid,
        pool_name,
        by_ferraid_dir,
        lock,
        &array_target::KernelUblkBackend,
    )
}

/// Backend-parameterized implementation of `cleanup_orphan_runtime` so
/// host-tier tests execute the exact same `down --force` orphan cleanup path
/// with [`array_target::MockUblkKernel`].
pub fn cleanup_orphan_runtime_with_backend(
    run_dir: &Path,
    pool_guid: Guid,
    pool_name: &str,
    by_ferraid_dir: Option<&Path>,
    lock: &PoolLockGuard,
    backend: &dyn array_target::UblkCtrlBackend,
) -> Result<Option<usize>> {
    let ublk_path = ublk_json_path(run_dir, pool_guid);
    let Some(table) = read_ublk_table(&ublk_path).with_context(|| {
        format!(
            "ublk.json at {} is unreadable/corrupt; inspect quiesced devices via \
             /dev/disk/by-ferraid/{pool_name} or `ublk list` and delete them \
             (`ublk del -n <id>`) before removing {} (if no quiesced devices remain, \
             `ferraid up` also clears the corrupt file and creates fresh vdevs)",
            ublk_path.display(),
            ublk_path.display()
        )
    })?
    else {
        return Ok(None);
    };
    let deleted =
        array_target::force_delete_quiesced_vdevs_checked_with_backend(&table, lock, backend)?;
    let _ = remove_ublk_table(&ublk_path);
    let _ = remove_runtime_meta(&meta_json_path(run_dir, pool_guid));
    let _ = std::fs::remove_file(admin_sock_path(run_dir, pool_guid));
    let _ = std::fs::remove_file(mon_sock_path(run_dir, pool_guid));
    if let Some(base) = default_by_ferraid_dir(by_ferraid_dir) {
        let _ = remove_pool_symlinks_for_pool(&base, pool_name, &pool_guid.to_hex());
    }
    Ok(Some(deleted))
}

/// Typed error returned by [`down_pool`] when the daemon's IPC socket
/// disconnects before [`StopPhaseKind::Complete`] is witnessed.
#[derive(Debug, thiserror::Error)]
pub enum StopOutcomeUnknown {
    /// The daemon still holds `pool.lock` after disconnecting its IPC socket.
    #[error(
        "stop outcome unknown for pool '{pool_name}': daemon disconnected before reporting \
         stop completion and still holds pool.lock{}",
        holder_pid.map(|p| format!(" (pid {p})")).unwrap_or_default()
    )]
    WorkerStillRunning {
        pool_name: String,
        holder_pid: Option<u32>,
    },
    /// `pool.lock` could not be probed non-blocking after the daemon disconnected.
    #[error(
        "stop outcome unknown for pool '{pool_name}': daemon disconnected before reporting \
         stop completion and pool.lock could not be verified ({detail})"
    )]
    LockProbeFailed { pool_name: String, detail: String },
    /// The daemon released `pool.lock`, but `ublk.json` is still present (or
    /// could not be verified absent), indicating orphaned quiesced ublk state.
    #[error(
        "stop outcome unknown for pool '{pool_name}': daemon disconnected before reporting \
         stop completion and orphaned runtime state remains at {} \
         (run `ferraid down {pool_name} --force` to clean up)",
        ublk_path.display()
    )]
    OrphanedRuntime {
        pool_name: String,
        ublk_path: PathBuf,
    },
    /// `pool.lock` is released and `ublk.json` is absent, but
    /// `StopPhaseKind::Complete` was never witnessed (e.g. worker crashed or
    /// emitted `StopFailed` and exited before the client polled).
    #[error(
        "stop outcome unknown for pool '{pool_name}': daemon disconnected before reporting \
         stop completion (pool.lock is released and ublk.json is absent, but clean shutdown \
         was not confirmed; check daemon logs or `ferraid status {pool_name}`)"
    )]
    DisconnectedWithoutComplete { pool_name: String },
}

fn verify_stop_disconnect(run_dir: &Path, pool_guid: Guid, pool_name: &str) -> StopOutcomeUnknown {
    let lock_path = pool_lock_path(run_dir, pool_guid);
    let _lock = match PoolLockGuard::acquire(&lock_path) {
        Ok(guard) => guard,
        Err(err) => {
            if let Some(locked) = err.downcast_ref::<PoolLockedError>() {
                return StopOutcomeUnknown::WorkerStillRunning {
                    pool_name: pool_name.to_string(),
                    holder_pid: locked.holder_pid,
                };
            }
            return StopOutcomeUnknown::LockProbeFailed {
                pool_name: pool_name.to_string(),
                detail: format!("{err:#}"),
            };
        }
    };

    let ublk_path = ublk_json_path(run_dir, pool_guid);
    match std::fs::symlink_metadata(&ublk_path) {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            StopOutcomeUnknown::DisconnectedWithoutComplete {
                pool_name: pool_name.to_string(),
            }
        }
        Ok(_) | Err(_) => StopOutcomeUnknown::OrphanedRuntime {
            pool_name: pool_name.to_string(),
            ublk_path,
        },
    }
}

fn wait_for_pool_lock_release(lock_path: &Path, pool_name: &str, deadline: Instant) -> Result<()> {
    if !lock_path.exists() {
        return Ok(());
    }
    loop {
        match PoolLockGuard::acquire(lock_path) {
            Ok(guard) => {
                drop(guard);
                return Ok(());
            }
            Err(err) if err.downcast_ref::<PoolLockedError>().is_some() => {
                let now = Instant::now();
                if now >= deadline {
                    return Err(CliExitError::error(format!(
                        "timed out waiting for pool '{pool_name}' worker to finish exiting"
                    ))
                    .into());
                }
                std::thread::sleep(Duration::from_millis(15).min(deadline - now));
            }
            Err(err)
                if err
                    .downcast_ref::<std::io::Error>()
                    .is_some_and(|ioe| ioe.kind() == std::io::ErrorKind::NotFound) =>
            {
                return Ok(());
            }
            Err(err) => return Err(err),
        }
    }
}

/// Mount-aware phased stop of a running pool, plus `--force` cleanup of
/// orphaned quiesced `ublk.json` devices after a crash loop when no worker is
/// running.
#[allow(clippy::too_many_arguments)]
pub fn down_pool<F>(
    pool: &str,
    force: bool,
    timeout_secs: u64,
    run_dir: Option<&Path>,
    host_config_dir: Option<&Path>,
    by_ferraid_dir: Option<&Path>,
    mut on_phase: F,
) -> Result<DownOutcome>
where
    F: FnMut(StopPhaseKind, &str),
{
    let run_dir = resolve_run_dir(run_dir);
    let pools = discover_local_pools(&run_dir, host_config_dir);
    let target =
        match_pool_in_list_or_access_denied(&pools, Some(pool), false, &run_dir, host_config_dir)?
            .clone();

    let non_live_err = match target.liveness {
        PoolLiveness::Live => None,
        PoolLiveness::Unreachable(err) => Some(anyhow::Error::from(err).context(format!(
            "pool '{}' control socket is unreachable",
            target.pool_name
        ))),
        PoolLiveness::Stopped => Some(
            anyhow::Error::from(RpcClientError::NotRunning {
                path: target.admin_sock.clone(),
                source: std::io::Error::new(std::io::ErrorKind::NotFound, "socket not live"),
            })
            .context(format!("pool '{}' is not running", target.pool_name)),
        ),
    };
    if let Some(err) = non_live_err {
        // Crash-loop cleanup path: acquire `PoolLockGuard` FIRST so a live or
        // booting worker holding `pool.lock` is never clobbered, then re-read
        // `ublk.json` under the lock (`P0-6`).
        if force {
            let lock_path = pool_lock_path(&run_dir, target.pool_guid);
            let lock = PoolLockGuard::acquire(&lock_path)?;
            if let Some(deleted) = cleanup_orphan_runtime(
                &run_dir,
                target.pool_guid,
                &target.pool_name,
                by_ferraid_dir,
                &lock,
            )? {
                return Ok(DownOutcome::ForceCleanedQuiesced {
                    pool_name: target.pool_name,
                    deleted_quiesced_vdevs: deleted,
                });
            }
        }
        return Err(err);
    }

    let timeout_ms = timeout_secs.saturating_mul(1000);
    let client = ipc::IpcClient::connect(&target.admin_sock)
        .with_context(|| format!("connect to pool '{}'", target.pool_name))?;
    let mut cursor = client
        .events(None, Some(0), None)
        .ok()
        .map(|e| e.latest_seq);

    match client.call(&RpcRequest::Stop { force, timeout_ms })? {
        RpcResponse::Accepted { .. } | RpcResponse::Ok => {}
        RpcResponse::Conflict(ConflictReason::MountedVdevs { vdevs }) => {
            return Ok(DownOutcome::MountedVdevs(MountedVdevsRefusal {
                pool_name: target.pool_name,
                vdevs,
            }));
        }
        RpcResponse::Conflict(other) => {
            return Err(
                CliExitError::conflict(format!("stop conflict: {other}"), Some(other)).into(),
            );
        }
        RpcResponse::Error { code, message } => {
            return Err(RpcClientError::Rpc { code, message }.into());
        }
        other => bail!(
            "unexpected RPC response to Stop: {}",
            ipc::response_kind(&other)
        ),
    }

    let wait_dur = Duration::from_millis(timeout_ms.max(1000));
    let deadline = Instant::now() + wait_dur;
    loop {
        let now = Instant::now();
        if now >= deadline {
            return Err(CliExitError::error(format!(
                "timed out after {timeout_secs}s waiting for pool '{}' to stop",
                target.pool_name
            ))
            .into());
        }
        let step_ms = (deadline - now).as_millis().clamp(1, 250) as u64;
        let reply = match client.events(cursor, None, Some(step_ms)) {
            Ok(r) => r,
            Err(e) if e.is_disconnected() => {
                return Err(
                    verify_stop_disconnect(&run_dir, target.pool_guid, &target.pool_name).into(),
                );
            }
            Err(e) => return Err(e.into()),
        };
        cursor = Some(reply.latest_seq);
        for ev in reply.events {
            match ev.kind {
                EventKind::StopPhase { phase, detail } => {
                    on_phase(phase, &detail);
                    if phase == StopPhaseKind::Complete {
                        drop(client);
                        wait_for_pool_lock_release(
                            &pool_lock_path(&run_dir, target.pool_guid),
                            &target.pool_name,
                            deadline,
                        )?;
                        return Ok(DownOutcome::Stopped {
                            pool_name: target.pool_name,
                        });
                    }
                }
                EventKind::StopFailed { error } => {
                    return Err(CliExitError::error(error).into());
                }
                _ => {}
            }
        }
    }
}

// ---- `ferraid internal udev-link` ------------------------------------------

/// Pure read-only lookup (zero block-device IO): inspect
/// `<run_dir>/pools/*/ublk.json` and `meta.json` to map `ublkbN` (or
/// `/dev/ublkbN`) to `(pool_name, member_name)`.
pub fn udev_link_lookup(devname: &str, run_dir: &Path) -> Result<Option<(String, String)>> {
    let base = devname.strip_prefix("/dev/").unwrap_or(devname).trim();
    let Some(num_str) = base.strip_prefix("ublkb") else {
        return Ok(None);
    };
    let Ok(dev_id) = num_str.parse::<i32>() else {
        return Ok(None);
    };
    if dev_id < 0 {
        return Ok(None);
    }

    let live_entries = scan_runtime_pools(run_dir)?;
    for (dir, rmeta) in live_entries {
        let ublk_path = dir.join(ferraid_datapath::disk::pool_lock::UBLK_JSON_FILENAME);
        let Ok(Some(table)) = read_ublk_table(&ublk_path) else {
            continue;
        };
        if let Some(entry) = table.devices.iter().find(|d| d.dev_id == dev_id)
            && PoolName::parse(&rmeta.pool_name).is_ok()
            && PoolName::parse(&entry.label).is_ok()
        {
            return Ok(Some((rmeta.pool_name, entry.label.clone())));
        }
    }
    Ok(None)
}

/// CLI entrypoint for `ferraid internal udev-link <ublkbN>`.
pub fn cmd_udev_link(devname: &str, run_dir: Option<&Path>) -> Result<()> {
    let run_dir = resolve_run_dir(run_dir);
    if let Some((pool, member)) = udev_link_lookup(devname, &run_dir)? {
        println!("ID_FERRAID_POOL={pool}");
        println!("ID_FERRAID_MEMBER={member}");
    }
    Ok(())
}
