//! Control-plane RPC clients: `status` (single-pool, `--all`, `--watch`),
//! `top`, `events` (snapshot + `--follow`), `scrub` / `--verify-only`,
//! cooperative job control (`cancel`/`pause`/`resume`), and Ring-2 online
//! `Plan -> Execute` mutations (`pool rename`, `disk fail`/`replace`/`reattach`/
//! `rename`).

use std::path::Path;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use anyhow::{Result, bail};
use ferraid_core::array::{DiskHealth, OpKind};
use ferraid_core::meta::{MemberRole, MetadataMode, ParityScheme};
use ferraid_proto::rpc::{
    ConfirmFlags, ConflictReason, JobAction, PlanAction, RpcRequest, RpcResponse, StatusInfo,
    StreamFrame,
};
use ferraid_proto::status::{ArrayState, OpProgress};
use serde::Serialize;

use crate::cli::{PlanConfirmArgs, confirm_action_plan};
use crate::render::{
    self, ColorMode, PoolHealthBadge, PoolTableRow, ProgressReporter, RenderStyle, human_bytes,
    human_duration_ms, human_rate, metadata_mode_str, scheme_with_parity, stdout_is_tty,
};
use ferraid_engine::control::ipc::{self, IpcClient};
use ferraid_engine::control::pool_service::{
    CliExitError, DownOutcome, EXIT_ATTENTION, EXIT_CONFLICT, EXIT_ERR, EXIT_OK, KnownPool,
    MountedVdevsRefusal, discover_all_pools, discover_local_pools, down_pool, resolve_live_pool,
    resolve_local_pool,
};
use ferraid_engine::storage::discovery::PoolLocality;
use ferraid_engine::storage::pool_lock::resolve_run_dir;

const VANISH_GRACE: Duration = Duration::from_secs(5);

fn fetch_status(socket: &Path) -> Result<StatusInfo> {
    match ipc::request(socket, &RpcRequest::Status)? {
        RpcResponse::Status(info) => Ok(info),
        RpcResponse::Conflict(reason) => {
            Err(CliExitError::conflict(format!("conflict: {reason:?}"), Some(reason)).into())
        }
        RpcResponse::Error { message, .. } => bail!("{message}"),
        other => bail!("unexpected response: {other:?}"),
    }
}

fn fetch_status_watch(socket: &Path) -> Result<StatusInfo> {
    let deadline = Instant::now() + VANISH_GRACE;
    loop {
        match ipc::request(socket, &RpcRequest::Status) {
            Ok(RpcResponse::Status(info)) => return Ok(info),
            Ok(RpcResponse::Error { message, .. }) => bail!("{message}"),
            Ok(other) => bail!("unexpected response: {other:?}"),
            Err(e) => {
                if Instant::now() >= deadline {
                    bail!(
                        "operation outcome unknown: the daemon stopped answering ({e:#}); \
                         the operation may still be running -- re-check with `ferraid status`"
                    );
                }
                eprintln!("daemon not responding, retrying...");
                std::thread::sleep(Duration::from_millis(500));
            }
        }
    }
}

fn poll_interval() -> Duration {
    if stdout_is_tty() {
        Duration::from_secs(1)
    } else {
        Duration::from_secs(2)
    }
}

// ---- `ferraid status` / `ferraid pool list` --------------------------------

/// Structured JSON item emitted by `ferraid status --all --json` and
/// `ferraid pool list --json`.
#[derive(Debug, Clone, Serialize)]
pub struct PoolListJsonItem {
    pub name: String,
    pub guid: String,
    pub status: String,
    pub locality: String,
    pub health: String,
    pub scheme: String,
    pub metadata_mode: String,
    pub disks: String,
    pub note: String,
    pub exit_code: u8,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub live: Option<StatusInfo>,
}

fn build_pool_list_entry(kp: &KnownPool) -> (PoolTableRow, PoolListJsonItem, u8) {
    if kp.is_live
        && let Ok(info) = fetch_status(&kp.pool_sock)
    {
        let st = &info.status;
        let outcome = render::status_outcome(st);
        let code = outcome.code();
        let data_cnt = st
            .members
            .iter()
            .filter(|m| m.role == MemberRole::Data)
            .count();
        let parity_cnt = st.members.len().saturating_sub(data_cnt);
        let ok_cnt = st
            .members
            .iter()
            .filter(|m| m.health == DiskHealth::Healthy)
            .count();
        let (badge, health_text) = match st.state {
            ArrayState::Healthy if st.warnings.is_empty() => {
                (PoolHealthBadge::Ok, "healthy".to_string())
            }
            ArrayState::Healthy => (PoolHealthBadge::Warn, "healthy (warn)".to_string()),
            ArrayState::Degraded => (PoolHealthBadge::Warn, "degraded".to_string()),
            ArrayState::Rebuilding => (PoolHealthBadge::Run, "rebuilding".to_string()),
            ArrayState::Recovering => (PoolHealthBadge::Run, "recovering".to_string()),
        };
        let note = if let Some(op) = st.ops.first() {
            format!(
                "{} {}% (pid {})",
                op.kind().name(),
                op.progress().pct(),
                info.pid
            )
        } else {
            format!("pid {}", info.pid)
        };
        let scheme = format!(
            "{} ({data_cnt}D+{parity_cnt}P)",
            scheme_with_parity(st.parity_scheme, parity_cnt)
        );
        let meta_mode = metadata_mode_str(st.metadata_mode).to_string();
        let disks = format!("{ok_cnt}/{} ok", st.members.len());
        let row = PoolTableRow {
            name: st.array_name.clone(),
            guid: st.array_guid,
            status: "online".into(),
            health_kind: badge,
            health_text: health_text.clone(),
            scheme: scheme.clone(),
            meta_mode: meta_mode.clone(),
            disks: disks.clone(),
            note: note.clone(),
        };
        let json_item = PoolListJsonItem {
            name: st.array_name.clone(),
            guid: st.array_guid.to_hex(),
            status: "online".into(),
            locality: "local".into(),
            health: health_text,
            scheme,
            metadata_mode: meta_mode,
            disks,
            note,
            exit_code: code,
            live: Some(info),
        };
        return (row, json_item, code);
    }

    let (scheme, meta_mode, total_disks) = if let Some(ref meta) = kp.meta {
        let d = meta
            .members
            .iter()
            .filter(|m| m.role == MemberRole::Data)
            .count();
        let p = meta.members.len().saturating_sub(d);
        (
            format!("{} ({d}D+{p}P)", scheme_with_parity(meta.parity_scheme, p)),
            metadata_mode_str(meta.metadata_mode).to_string(),
            meta.members.len(),
        )
    } else {
        ("unknown".into(), "unknown".into(), kp.raw_anchor_count)
    };
    let found = kp.member_paths.len().max(kp.raw_anchor_count);
    let disks = if found > 0 {
        format!("{found}/{total_disks} found")
    } else {
        format!("{total_disks} configured")
    };
    let (status_s, locality_s, badge, health_s, note, code) =
        if kp.locality == PoolLocality::Foreign {
            (
                "foreign".to_string(),
                "foreign".to_string(),
                PoolHealthBadge::Warn,
                "unimported".to_string(),
                format!("ferraid pool import {}", kp.pool_name),
                EXIT_OK,
            )
        } else {
            let warn_code = if kp.config_redundancy_warning.is_some()
                && kp
                    .meta
                    .as_ref()
                    .is_some_and(|m| m.metadata_mode == MetadataMode::OffArray)
            {
                EXIT_ATTENTION
            } else {
                EXIT_OK
            };
            let is_nonraid = kp
                .meta
                .as_ref()
                .is_some_and(|m| m.parity_scheme == ParityScheme::NonraidPq);
            (
                "stopped".to_string(),
                "local".to_string(),
                if warn_code == EXIT_ATTENTION || is_nonraid {
                    PoolHealthBadge::Warn
                } else {
                    PoolHealthBadge::Ok
                },
                if warn_code == EXIT_ATTENTION {
                    "stopped (warn)".to_string()
                } else {
                    "clean".to_string()
                },
                format!("ferraid up {}", kp.pool_name),
                warn_code,
            )
        };
    let display_name = if kp.pool_name.is_empty() {
        "<unreadable>".into()
    } else {
        kp.pool_name.clone()
    };

    let row = PoolTableRow {
        name: display_name.clone(),
        guid: kp.pool_guid,
        status: status_s.clone(),
        health_kind: badge,
        health_text: health_s.clone(),
        scheme: scheme.clone(),
        meta_mode: meta_mode.clone(),
        disks: disks.clone(),
        note: note.clone(),
    };
    let json_item = PoolListJsonItem {
        name: display_name,
        guid: kp.pool_guid.to_hex(),
        status: status_s,
        locality: locality_s,
        health: health_s,
        scheme,
        metadata_mode: meta_mode,
        disks,
        note,
        exit_code: code,
        live: None,
    };
    (row, json_item, code)
}

/// Multi-pool table listing (`ferraid status --all` / `ferraid pool list`).
/// Returns the highest attention exit code observed (`2` if any pool needs
/// attention, `0` otherwise).
pub fn cmd_pool_list(
    scan_dir: Option<&Path>,
    run_dir: Option<&Path>,
    host_config_dir: Option<&Path>,
    include_foreign: bool,
    json: bool,
    style: RenderStyle,
) -> Result<u8> {
    let run_dir = resolve_run_dir(run_dir);
    let is_root = unsafe { libc::geteuid() == 0 };
    let pools = discover_all_pools(
        &run_dir,
        host_config_dir,
        scan_dir,
        include_foreign && (is_root || scan_dir.is_some()),
    )?;

    let mut rows = Vec::with_capacity(pools.len());
    let mut json_items = Vec::with_capacity(pools.len());
    let mut worst_code = EXIT_OK;

    for kp in &pools {
        let (row, jitem, code) = build_pool_list_entry(kp);
        worst_code = worst_code.max(code);
        rows.push(row);
        json_items.push(jitem);
    }

    if json {
        println!("{}", serde_json::to_string_pretty(&json_items)?);
    } else {
        print!("{}", render::format_pools_table(&rows, style));
    }
    Ok(worst_code)
}

/// Plain-TTY / piped fallback for `ferraid status --watch --plain` and
/// `ferraid top --plain` (Design 02 §7.4).
fn run_watch_plain(sock: &Path, interval_ms: u64, json: bool) -> Result<u8> {
    let client = IpcClient::new(sock);
    let interval_ms = interval_ms.clamp(250, 5000);
    let mut current_state = ArrayState::Healthy;
    client.subscribe(None, Some(interval_ms), Some(10_000), None, |frame| {
        match frame {
            StreamFrame::Snapshot(info) => {
                current_state = info.status.state;
                if json {
                    println!("{}", serde_json::to_string(&StreamFrame::Snapshot(info))?);
                }
            }
            StreamFrame::MetricsTick(tick) => {
                if json {
                    println!(
                        "{}",
                        serde_json::to_string(&StreamFrame::MetricsTick(tick))?
                    );
                } else {
                    let ts = SystemTime::now()
                        .duration_since(UNIX_EPOCH)
                        .unwrap_or_default()
                        .as_secs();
                    println!(
                        "{}",
                        render::format_watch_plain_line(ts, current_state, &tick)
                    );
                }
            }
            StreamFrame::Event(ev) => {
                if json {
                    println!("{}", serde_json::to_string(&StreamFrame::Event(ev))?);
                }
            }
            StreamFrame::Lagged { skipped_events } => {
                if json {
                    println!(
                        "{}",
                        serde_json::to_string(&StreamFrame::Lagged { skipped_events })?
                    );
                } else {
                    eprintln!("warning: stream lagged ({skipped_events} frames skipped)");
                }
            }
            StreamFrame::Done { .. } => return Ok(false),
            StreamFrame::StopPhase { .. } => {}
        }
        Ok(true)
    })?;
    Ok(EXIT_OK)
}

/// Launch interactive TUI (when `tui` feature enabled and TTY + `!plain`) or
/// fall back cleanly to `run_watch_plain`.
pub fn cmd_top(
    pool: Option<&str>,
    interval_ms: u64,
    plain: bool,
    json: bool,
    run_dir: Option<&Path>,
    host_config_dir: Option<&Path>,
) -> Result<u8> {
    let run_dir = resolve_run_dir(run_dir);
    let target = resolve_live_pool(pool, true, &run_dir, host_config_dir)?;
    let all_live: Vec<KnownPool> = discover_local_pools(&run_dir, host_config_dir)
        .into_iter()
        .filter(|p| p.is_live)
        .collect();
    let initial_idx = all_live
        .iter()
        .position(|p| p.pool_guid == target.pool_guid)
        .unwrap_or(0);

    #[cfg(feature = "tui")]
    if !plain && !json && stdout_is_tty() {
        crate::tui::run_tui(&all_live, initial_idx, interval_ms)?;
        return Ok(EXIT_OK);
    }

    let _ = (all_live, initial_idx, plain);
    run_watch_plain(&target.pool_sock, interval_ms, json)
}

/// `ferraid status [pool] [-w|--watch] [--all] [--plain] [--color ...] [--json]`
#[allow(clippy::too_many_arguments)]
pub fn cmd_status(
    pool: Option<&str>,
    watch: bool,
    all: bool,
    plain: bool,
    color: ColorMode,
    json: bool,
    interval_ms: u64,
    scan_dir: Option<&Path>,
    run_dir: Option<&Path>,
    host_config_dir: Option<&Path>,
) -> Result<u8> {
    let style = RenderStyle::resolve(color, plain);
    if watch {
        return cmd_top(pool, interval_ms, plain, json, run_dir, host_config_dir);
    }

    let resolved_run_dir = resolve_run_dir(run_dir);
    if all || (pool.is_none() && scan_dir.is_some()) {
        return cmd_pool_list(
            scan_dir,
            Some(&resolved_run_dir),
            host_config_dir,
            true,
            json,
            style,
        );
    }

    if pool.is_none() {
        let locals = discover_local_pools(&resolved_run_dir, host_config_dir);
        if locals.len() != 1 {
            return cmd_pool_list(
                scan_dir,
                Some(&resolved_run_dir),
                host_config_dir,
                true,
                json,
                style,
            );
        }
    }

    let target = resolve_local_pool(pool, true, &resolved_run_dir, host_config_dir)?;
    if target.is_live {
        let info = fetch_status(&target.pool_sock)?;
        if json {
            println!("{}", serde_json::to_string_pretty(&info)?);
            return Ok(render::status_outcome(&info.status).code());
        }
        return Ok(render::render_status(&info, &target.pool_sock, style).code());
    }

    // Stopped local pool view.
    let (row, jitem, code) = build_pool_list_entry(&target);
    if json {
        println!("{}", serde_json::to_string_pretty(&jitem)?);
    } else if let Some(ref meta) = target.meta {
        print!(
            "{}",
            render::format_offline_pool(&render::OfflinePoolView {
                array_guid: target.pool_guid,
                meta,
                seqno: target.config_seqno,
                locality: target.locality,
                daemon: "stopped",
                config_redundancy_warning: target.config_redundancy_warning.as_deref(),
                member_paths: &target.member_paths,
            })
        );
    } else {
        print!("{}", render::format_pools_table(&[row], style));
    }
    Ok(code)
}

// ---- `ferraid events` ------------------------------------------------------

#[allow(clippy::too_many_arguments)]
pub fn cmd_events(
    pool: Option<&str>,
    follow: bool,
    since: Option<u64>,
    limit: Option<usize>,
    json: bool,
    style: RenderStyle,
    run_dir: Option<&Path>,
    host_config_dir: Option<&Path>,
) -> Result<u8> {
    let run_dir = resolve_run_dir(run_dir);
    let target = resolve_live_pool(pool, true, &run_dir, host_config_dir)?;

    if follow {
        let client = IpcClient::new(&target.pool_sock);
        client.subscribe(since, None, None, None, |frame| {
            match frame {
                StreamFrame::Event(ev) => {
                    if json {
                        println!("{}", serde_json::to_string(&ev)?);
                    } else {
                        println!("{}", render::format_event_line(&ev, None, style));
                    }
                }
                StreamFrame::Lagged { skipped_events } => {
                    if !json {
                        eprintln!("warning: lagged ({skipped_events} events skipped)");
                    }
                }
                StreamFrame::Done { .. } => return Ok(false),
                _ => {}
            }
            Ok(true)
        })?;
        return Ok(EXIT_OK);
    }

    match ipc::request(
        &target.pool_sock,
        &RpcRequest::Events {
            since_seq: since,
            limit,
        },
    )? {
        RpcResponse::Events { events, latest_seq } => {
            if json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&serde_json::json!({
                        "latest_seq": latest_seq,
                        "events": events,
                    }))?
                );
            } else if events.is_empty() {
                println!("(no events; latest seq #{latest_seq})");
            } else {
                for ev in &events {
                    println!("{}", render::format_event_line(ev, None, style));
                }
            }
            Ok(EXIT_OK)
        }
        RpcResponse::Error { message, .. } => bail!("{message}"),
        other => bail!("unexpected response: {other:?}"),
    }
}

// ---- `ferraid scrub` & `cancel|pause|resume` -------------------------------

pub fn cmd_scrub(
    pool: Option<&str>,
    verify_only: bool,
    no_wait: bool,
    run_dir: Option<&Path>,
    host_config_dir: Option<&Path>,
) -> Result<u8> {
    let run_dir = resolve_run_dir(run_dir);
    let target = resolve_live_pool(pool, true, &run_dir, host_config_dir)?;
    let socket = &target.pool_sock;

    match ipc::request(socket, &RpcRequest::Scrub { verify_only })? {
        RpcResponse::Ok | RpcResponse::Accepted { .. } => {}
        RpcResponse::Conflict(reason) => {
            return Err(
                CliExitError::conflict(format!("conflict: {reason:?}"), Some(reason)).into(),
            );
        }
        RpcResponse::Error { message, .. } => bail!("{message}"),
        other => bail!("unexpected response: {other:?}"),
    }

    let op_word = if verify_only { "verify" } else { "scrub" };
    println!("{op_word} started on pool '{}'", target.pool_name);
    if no_wait {
        println!(
            "poll `ferraid status {}` for progress and the outcome",
            target.pool_name
        );
        return Ok(EXIT_OK);
    }
    println!(
        "watching progress (Ctrl-C detaches; the {op_word} keeps running in the worker -- \
         re-check with `ferraid status {}`)",
        target.pool_name
    );

    let granule_size = fetch_status_watch(socket)?.status.granule_size;
    let mut reporter = ProgressReporter::new(op_word, granule_size);

    if verify_only {
        loop {
            std::thread::sleep(poll_interval());
            let info = fetch_status_watch(socket)?;
            if let Some(op) = info.status.op(OpKind::Verify) {
                reporter.update(op.progress());
            } else {
                reporter.finish();
                let summary = info.status.last_verify.ok_or_else(|| {
                    anyhow::anyhow!("verify ended without a summary (see worker log)")
                })?;
                if let Some(ref e) = summary.error {
                    bail!("verify failed: {e}");
                }
                println!("verify complete:");
                println!("  checked:    {} granules", summary.report.progress.total);
                println!("  clean:      {}", summary.report.clean_granules);
                println!("  mismatches: {}", summary.report.mismatched_granules);
                println!("  took:       {}", human_duration_ms(summary.duration_ms));
                return Ok(if summary.report.mismatched_granules > 0 {
                    EXIT_ATTENTION
                } else {
                    EXIT_OK
                });
            }
        }
    }

    let res = ferraid_engine::datapath::ublk::array_target::poll_scrub_to_completion(
        poll_interval(),
        || {
            let info = fetch_status_watch(socket)?;
            Ok((
                info.status.op(OpKind::Scrub).cloned(),
                info.status.last_scrub.clone(),
            ))
        },
        |s: OpProgress| reporter.update(s.progress()),
    );
    reporter.finish();
    let summary = res?;
    println!("scrub complete:");
    println!("  checked:   {} granules", summary.report.progress.total);
    println!("  clean:     {}", summary.report.clean);
    println!("  repaired:  {} parity", summary.report.repaired_parity);
    render::print_scrub_repairs("  ", &summary);
    println!("  took:      {}", human_duration_ms(summary.duration_ms));
    Ok(EXIT_OK)
}

pub fn cmd_job_control(
    pool: &str,
    op: OpKind,
    action: JobAction,
    run_dir: Option<&Path>,
    host_config_dir: Option<&Path>,
) -> Result<u8> {
    let run_dir = resolve_run_dir(run_dir);
    let target = resolve_live_pool(Some(pool), false, &run_dir, host_config_dir)?;
    match ipc::request(&target.pool_sock, &RpcRequest::JobControl { op, action })? {
        RpcResponse::Ok | RpcResponse::Accepted { .. } => {
            println!(
                "{action:?} {} on pool '{}': ok",
                op.name(),
                target.pool_name
            );
            Ok(EXIT_OK)
        }
        RpcResponse::Conflict(reason) => {
            Err(CliExitError::conflict(format!("conflict: {reason:?}"), Some(reason)).into())
        }
        RpcResponse::Error { message, .. } => bail!("{message}"),
        other => bail!("unexpected response: {other:?}"),
    }
}

// ---- Ring-2 online Plan -> Execute mutations -------------------------------

fn wait_for_rebuild_completion(
    socket: &Path,
    emit_progress: bool,
) -> Result<(ferraid_proto::status::RebuildSummary, u64)> {
    let granule_size = fetch_status_watch(socket)?.status.granule_size;
    let mut reporter = emit_progress.then(|| ProgressReporter::new("rebuild", granule_size));
    let res = ferraid_engine::datapath::ublk::array_target::poll_rebuild_to_completion(
        poll_interval(),
        || {
            let info = fetch_status_watch(socket)?;
            Ok((
                info.status.op(OpKind::Rebuild).cloned(),
                info.status.last_rebuild.clone(),
            ))
        },
        |r: OpProgress| {
            if let Some(rep) = reporter.as_mut() {
                rep.update(r.progress());
            }
        },
    );
    if let Some(rep) = reporter.as_mut() {
        rep.finish();
    }
    Ok((res?, granule_size))
}

fn watch_or_detach_rebuild(socket: &Path, pool_name: &str, no_wait: bool) -> Result<()> {
    if no_wait {
        println!("poll `ferraid status {pool_name}` for progress and the outcome");
        return Ok(());
    }
    println!(
        "watching progress (Ctrl-C detaches; the rebuild keeps running in the worker -- \
         re-check with `ferraid status {pool_name}`)"
    );
    let (s, granule_size) = wait_for_rebuild_completion(socket, true)?;
    let bytes = s.bytes_rebuilt(granule_size);
    println!("rebuild complete:");
    println!("  member:    {} (now on {})", s.disk, s.dev_path);
    println!(
        "  rebuilt:   {} granules, {}",
        s.report.progress.cursor,
        human_bytes(bytes)
    );
    if s.report.read_errors > 0 {
        println!(
            "  errors:    {} read error(s) on survivors during the rebuild \
             (reconstructed around; check `ferraid status` for per-disk counts)",
            s.report.read_errors
        );
    }
    println!(
        "  took:      {} ({})",
        human_duration_ms(s.duration_ms),
        human_rate(bytes, s.duration_ms)
    );
    Ok(())
}

fn rebuild_summary_json(
    summary: &ferraid_proto::status::RebuildSummary,
    granule_size: u64,
) -> serde_json::Value {
    serde_json::json!({
        "disk": summary.disk,
        "dev_path": summary.dev_path,
        "rebuilt_granules": summary.report.progress.cursor,
        "rebuilt_bytes": summary.bytes_rebuilt(granule_size),
        "read_errors": summary.report.read_errors,
        "duration_ms": summary.duration_ms,
    })
}

/// Shared two-step `Plan -> Execute` helper for all online Ring-2 verbs on
/// `pool.sock`. Returns `Ok(true)` if executed, `Ok(false)` if `--dry-run` or
/// user declined interactive confirmation.
pub fn execute_online_plan(
    socket: &Path,
    action: PlanAction,
    confirm: ConfirmFlags,
    args: PlanConfirmArgs,
) -> Result<bool> {
    let client = IpcClient::new(socket);
    let plan = match client.call(&RpcRequest::Plan { action })? {
        RpcResponse::Plan(p) => p,
        RpcResponse::Conflict(reason) => {
            return Err(
                CliExitError::conflict(format!("conflict: {reason:?}"), Some(reason)).into(),
            );
        }
        RpcResponse::Error { message, .. } => bail!("{message}"),
        other => bail!("unexpected plan response: {other:?}"),
    };

    if !confirm_action_plan(&plan, None, &confirm, args)? {
        return Ok(false);
    }

    match client.call_timeout(
        &RpcRequest::Execute {
            plan_token: plan.plan_token,
            confirm,
        },
        Some(Duration::from_secs(60)),
    )? {
        RpcResponse::Ok | RpcResponse::Accepted { .. } => Ok(true),
        RpcResponse::Conflict(reason) => {
            Err(CliExitError::conflict(format!("conflict: {reason:?}"), Some(reason)).into())
        }
        RpcResponse::Error { message, .. } => bail!("{message}"),
        other => bail!("unexpected execute response: {other:?}"),
    }
}

pub fn cmd_disk_fail(
    pool: &str,
    disk: &str,
    plan_args: PlanConfirmArgs,
    run_dir: Option<&Path>,
    host_config_dir: Option<&Path>,
) -> Result<u8> {
    let run_dir = resolve_run_dir(run_dir);
    let target = resolve_live_pool(Some(pool), false, &run_dir, host_config_dir)?;
    let ran = execute_online_plan(
        &target.pool_sock,
        PlanAction::DiskFail {
            disk: disk.to_string(),
        },
        ConfirmFlags::default(),
        plan_args,
    )?;
    if ran {
        if plan_args.json {
            println!(
                "{}",
                serde_json::to_string_pretty(&serde_json::json!({
                    "status": "ok",
                    "pool": target.pool_name,
                    "array_guid": target.pool_guid.to_hex(),
                    "disk": disk,
                }))?
            );
        } else {
            println!("disk {disk} marked failed in pool '{}'", target.pool_name);
            println!(
                "  the array is now degraded -- run `ferraid disk replace` or `ferraid disk reattach` to restore redundancy"
            );
        }
    }
    Ok(EXIT_OK)
}

#[allow(clippy::too_many_arguments)]
pub fn cmd_disk_replace(
    pool: &str,
    old: &str,
    new_dev: &Path,
    no_wait: bool,
    force: bool,
    plan_args: PlanConfirmArgs,
    run_dir: Option<&Path>,
    host_config_dir: Option<&Path>,
) -> Result<u8> {
    let run_dir = resolve_run_dir(run_dir);
    let target = resolve_live_pool(Some(pool), false, &run_dir, host_config_dir)?;
    let confirm = ConfirmFlags {
        force,
        ..Default::default()
    };
    let ran = execute_online_plan(
        &target.pool_sock,
        PlanAction::DiskReplace {
            disk: old.to_string(),
            new_dev: new_dev.display().to_string(),
        },
        confirm,
        plan_args,
    )?;
    if ran {
        if plan_args.json {
            if no_wait {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&serde_json::json!({
                        "status": "accepted",
                        "pool": target.pool_name,
                        "array_guid": target.pool_guid.to_hex(),
                        "disk": old,
                        "new_dev": new_dev.display().to_string(),
                        "job": "rebuild",
                        "waited": false,
                    }))?
                );
            } else {
                let (summary, granule_size) =
                    wait_for_rebuild_completion(&target.pool_sock, false)?;
                println!(
                    "{}",
                    serde_json::to_string_pretty(&serde_json::json!({
                        "status": "ok",
                        "pool": target.pool_name,
                        "array_guid": target.pool_guid.to_hex(),
                        "disk": old,
                        "new_dev": new_dev.display().to_string(),
                        "job": "rebuild",
                        "waited": true,
                        "rebuild": rebuild_summary_json(&summary, granule_size),
                    }))?
                );
            }
        } else {
            println!(
                "rebuild of {old} onto {} started in pool '{}'",
                new_dev.display(),
                target.pool_name
            );
            watch_or_detach_rebuild(&target.pool_sock, &target.pool_name, no_wait)?;
        }
    }
    Ok(EXIT_OK)
}

pub fn cmd_disk_reattach(
    pool: &str,
    disk: &str,
    no_wait: bool,
    plan_args: PlanConfirmArgs,
    run_dir: Option<&Path>,
    host_config_dir: Option<&Path>,
) -> Result<u8> {
    let run_dir = resolve_run_dir(run_dir);
    let target = resolve_live_pool(Some(pool), false, &run_dir, host_config_dir)?;
    let ran = execute_online_plan(
        &target.pool_sock,
        PlanAction::DiskReattach {
            disk: disk.to_string(),
        },
        ConfirmFlags::default(),
        plan_args,
    )?;
    if ran {
        if plan_args.json {
            if no_wait {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&serde_json::json!({
                        "status": "accepted",
                        "pool": target.pool_name,
                        "array_guid": target.pool_guid.to_hex(),
                        "disk": disk,
                        "job": "rebuild",
                        "waited": false,
                    }))?
                );
            } else {
                let (summary, granule_size) =
                    wait_for_rebuild_completion(&target.pool_sock, false)?;
                println!(
                    "{}",
                    serde_json::to_string_pretty(&serde_json::json!({
                        "status": "ok",
                        "pool": target.pool_name,
                        "array_guid": target.pool_guid.to_hex(),
                        "disk": disk,
                        "job": "rebuild",
                        "waited": true,
                        "rebuild": rebuild_summary_json(&summary, granule_size),
                    }))?
                );
            }
        } else {
            println!(
                "full rebuild of {disk} onto its recorded device started in pool '{}'",
                target.pool_name
            );
            watch_or_detach_rebuild(&target.pool_sock, &target.pool_name, no_wait)?;
        }
    }
    Ok(EXIT_OK)
}

/// `ferraid down <pool> [--force] [--timeout SECS]`: mount-aware phased stop,
/// plus `--force` cleanup of orphaned quiesced `ublk.json` devices after a
/// crash loop when no worker is running (Design 02 §2.4–§2.5).
#[allow(clippy::too_many_arguments)]
pub fn cmd_down(
    pool: &str,
    force: bool,
    timeout_secs: u64,
    run_dir: Option<&Path>,
    host_config_dir: Option<&Path>,
    by_ferraid_dir: Option<&Path>,
    json: bool,
    style: RenderStyle,
) -> Result<u8> {
    let outcome = down_pool(
        pool,
        force,
        timeout_secs,
        run_dir,
        host_config_dir,
        by_ferraid_dir,
        |phase, detail| {
            if !json {
                println!("  [{phase:?}] {detail}");
            }
        },
    )?;

    match outcome {
        DownOutcome::ForceCleanedQuiesced {
            pool_name,
            deleted_quiesced_vdevs,
        } => {
            if json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&serde_json::json!({
                        "status": "ok",
                        "pool": pool_name,
                        "deleted_quiesced_vdevs": deleted_quiesced_vdevs,
                    }))?
                );
            } else {
                println!(
                    "pool '{pool_name}': force-cleaned {deleted_quiesced_vdevs} orphaned quiesced ublk device(s)"
                );
            }
            Ok(EXIT_OK)
        }
        DownOutcome::Stopped { pool_name } => {
            if json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&serde_json::json!({
                        "status": "ok",
                        "pool": pool_name,
                        "exit_code": 0,
                    }))?
                );
            } else {
                println!("pool '{pool_name}' stopped");
            }
            Ok(EXIT_OK)
        }
        DownOutcome::Failed { exit_code, message } => {
            if json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&serde_json::json!({
                        "status": "error",
                        "message": message,
                        "exit_code": exit_code,
                    }))?
                );
                return Err(CliExitError::error_printed(message).into());
            }
            bail!("{message}");
        }
        DownOutcome::MountedVdevs(MountedVdevsRefusal { pool_name, vdevs }) => {
            if json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&serde_json::json!({
                        "status": "conflict",
                        "reason": "mounted_vdevs",
                        "pool": pool_name,
                        "vdevs": vdevs,
                        "exit_code": EXIT_CONFLICT,
                    }))?
                );
            } else {
                let text = render::format_mounted_vdevs_refusal(&pool_name, &vdevs, style);
                eprint!("{text}");
            }
            Err(CliExitError::conflict_printed(
                format!("pool '{pool_name}' has mounted volumes"),
                Some(ConflictReason::MountedVdevs { vdevs }),
            )
            .into())
        }
        DownOutcome::Conflict(other) => {
            let msg = format!("stop conflict: {other:?}");
            if json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&serde_json::json!({
                        "status": "conflict",
                        "conflict": other,
                        "exit_code": EXIT_CONFLICT,
                    }))?
                );
                return Err(CliExitError::conflict_printed(msg, Some(other)).into());
            }
            Err(CliExitError::conflict(msg, Some(other)).into())
        }
        DownOutcome::RpcError { code, message } => {
            if json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&serde_json::json!({
                        "status": "error",
                        "code": code,
                        "message": message,
                        "exit_code": EXIT_ERR,
                    }))?
                );
                return Err(CliExitError::error_printed(message).into());
            }
            bail!("{message}");
        }
    }
}

/// Helper kept for tests: render all discovered offline pools into a string.
#[cfg(test)]
pub(crate) fn render_status_offline_for_test(
    scan_dir: Option<std::path::PathBuf>,
    run_dir: Option<std::path::PathBuf>,
    host_config_dir: Option<std::path::PathBuf>,
) -> Result<String> {
    let rdir = resolve_run_dir(run_dir.as_deref());
    let pools = discover_all_pools(&rdir, host_config_dir.as_deref(), scan_dir.as_deref(), true)?;
    let mut out = String::new();
    for kp in pools {
        if let Some(ref meta) = kp.meta {
            out.push_str(&render::format_offline_pool(&render::OfflinePoolView {
                array_guid: kp.pool_guid,
                meta,
                seqno: kp.config_seqno,
                locality: kp.locality,
                daemon: if kp.is_live { "running" } else { "not running" },
                config_redundancy_warning: kp.config_redundancy_warning.as_deref(),
                member_paths: &kp.member_paths,
            }));
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ferraid_engine::storage::pool_create::{
        CreateOptions, DataInitMode, format_pool_with_options,
    };
    use std::fs::File;
    use std::sync::atomic::{AtomicU64, Ordering};

    use std::path::PathBuf;
    struct TmpDir {
        path: PathBuf,
    }

    impl TmpDir {
        fn new(tag: &str) -> Self {
            static N: AtomicU64 = AtomicU64::new(0);
            let id = N.fetch_add(1, Ordering::Relaxed);
            let mut path = std::env::temp_dir();
            path.push(format!("ferraid_ctl_{}_{}_{tag}", std::process::id(), id));
            std::fs::create_dir_all(&path).unwrap();
            Self { path }
        }

        fn short() -> Self {
            static N: AtomicU64 = AtomicU64::new(0);
            let id = N.fetch_add(1, Ordering::Relaxed);
            // Keep run_dir short enough for `<run_dir>/pools/<64-hex-guid>/pool.sock`
            // to stay strictly under Linux's 108-byte `SUN_LEN` limit.
            let mut path = PathBuf::from("/tmp");
            path.push(format!("fc{}_{id}", std::process::id()));
            std::fs::create_dir_all(&path).unwrap();
            Self { path }
        }

        fn join(&self, name: &str) -> PathBuf {
            self.path.join(name)
        }
    }

    impl Drop for TmpDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.path);
        }
    }

    fn make_disk(path: &Path, len: u64) {
        let f = File::create(path).unwrap();
        f.set_len(len).unwrap();
    }

    #[test]
    fn offline_status_shows_foreign_parity_meta_and_local_offarray_warning() {
        let dir = TmpDir::new("offline_status");
        let scan_dir = dir.join("devs");
        let orig_host = dir.join("orig_host");
        let local_host = dir.join("local_host");
        let run_dir = dir.join("run");
        std::fs::create_dir_all(&scan_dir).unwrap();
        std::fs::create_dir_all(&local_host).unwrap();
        std::fs::create_dir_all(&run_dir).unwrap();

        let pm_d0 = scan_dir.join("pm_d0.img");
        let pm_p0 = scan_dir.join("pm_p0.img");
        make_disk(&pm_d0, 20 << 20);
        make_disk(&pm_p0, 20 << 20);
        format_pool_with_options(
            "foreign_pm",
            std::slice::from_ref(&pm_d0),
            std::slice::from_ref(&pm_p0),
            4096,
            64 << 10,
            &CreateOptions {
                metadata_mode: MetadataMode::ParityMeta,
                data_init: DataInitMode::Fresh,
                host_config_dir: Some(orig_host),
                ..Default::default()
            },
        )
        .unwrap();

        let off_d0 = dir.join("off_d0.img");
        let off_p0 = dir.join("off_p0.img");
        make_disk(&off_d0, 2 << 20);
        make_disk(&off_p0, 2 << 20);
        format_pool_with_options(
            "local_off",
            std::slice::from_ref(&off_d0),
            std::slice::from_ref(&off_p0),
            4096,
            64 << 10,
            &CreateOptions {
                metadata_mode: MetadataMode::OffArray,
                data_init: DataInitMode::Raw,
                host_config_dir: Some(local_host.clone()),
                ..Default::default()
            },
        )
        .unwrap();

        let text = render_status_offline_for_test(Some(scan_dir), Some(run_dir), Some(local_host))
            .unwrap();
        assert!(text.contains("pool foreign_pm"), "got:\n{text}");
        assert!(
            text.contains("mode: parity-meta   scheme: native   locality: FOREIGN (not imported)"),
            "got:\n{text}"
        );
        assert!(
            text.contains("ferraid pool import foreign_pm"),
            "got:\n{text}"
        );
        assert!(text.contains("pool local_off"), "got:\n{text}");
        assert!(
            text.contains("mode: off-array   scheme: native   locality: local"),
            "got:\n{text}"
        );
        assert!(text.contains("SingleOffArrayCopy"), "got:\n{text}");
        assert!(text.contains("epoch=0"), "got:\n{text}");
    }

    #[test]
    fn status_json_and_down_mounted_vdevs_exit_codes_0_2_3() {
        use ferraid_core::array::ArrayStats;
        use ferraid_core::meta::Guid;
        use ferraid_proto::rpc::{ArrayLiveTotals, ConflictReason, PROTOCOL_VERSION, VdevMount};
        use ferraid_proto::status::{ArrayStatus, MetadataStatus};
        use std::sync::{Arc, Mutex};

        let run_dir_guard = TmpDir::short();
        let run_dir = run_dir_guard.path.clone();
        let dir = TmpDir::new("exit_codes");
        let var_dir = dir.join("var");
        std::fs::create_dir_all(&var_dir).unwrap();

        let guid = Guid([0x77; 32]);
        let sock = ferraid_engine::storage::pool_lock::pool_sock_path(&run_dir, guid);
        let meta_path = ferraid_engine::storage::pool_lock::meta_json_path(&run_dir, guid);
        ferraid_engine::storage::pool_lock::write_runtime_meta(
            &meta_path,
            &ferraid_engine::storage::pool_lock::RuntimeMeta {
                pool_guid: guid.to_hex(),
                pool_name: "mockpool".into(),
                pid: std::process::id(),
                boot_id: 1,
                protocol_version: PROTOCOL_VERSION,
                started_at_unix: 1_700_000_000,
            },
        )
        .unwrap();

        let state_slot = Arc::new(Mutex::new(ArrayState::Healthy));
        let state_bg = Arc::clone(&state_slot);
        let cur_gid = unsafe { libc::getegid() };
        let policy = ferraid_engine::control::peer_auth::GroupPolicy {
            admin_gid: Some(cur_gid),
            mon_gid: None,
        };
        let server = ipc::serve_with_policy(&sock, policy, move |req| match req {
            RpcRequest::Ping => RpcResponse::Pong,
            RpcRequest::Status => {
                let st = *state_bg.lock().unwrap();
                RpcResponse::Status(StatusInfo {
                    version: "0.1.0".into(),
                    pid: 1234,
                    boot_id: 1,
                    uptime_secs: 10,
                    status: ArrayStatus {
                        array_name: "mockpool".into(),
                        array_guid: guid,
                        config_seqno: 1,
                        state: st,
                        stats: ArrayStats::default(),
                        dirty_regions: 0,
                        members: Vec::new(),
                        ops: Vec::new(),
                        last_rebuild: None,
                        last_scrub: None,
                        last_verify: None,
                        last_recovery: None,
                        last_idle_clear: None,
                        granule_size: 4096,
                        region_size: 65536,
                        parity_cover: 1 << 20,
                        metadata_mode: MetadataMode::ParityMeta,
                        metadata: MetadataStatus::ParityMeta {
                            placement: "tail_16m".into(),
                            copies: 1,
                        },
                        parity_scheme: ParityScheme::Native,
                        read_only: false,
                        intent_degraded: false,
                        intent_degraded_members: Vec::new(),
                        warnings: Vec::new(),
                        config_redundancy_warning: None,
                    },
                    array_totals: ArrayLiveTotals::default(),
                    disk_os: Vec::new(),
                    vdevs: Vec::new(),
                    recent_events: Vec::new(),
                })
            }
            RpcRequest::Stop { force: false, .. } => {
                RpcResponse::Conflict(ConflictReason::MountedVdevs {
                    vdevs: vec![(
                        "d0".into(),
                        vec![VdevMount {
                            mountpoint: "/mnt/my pool".into(),
                            fstype: "xfs".into(),
                            read_only: false,
                            source: "/dev/ublkb0".into(),
                        }],
                    )],
                })
            }
            _ => RpcResponse::Ok,
        })
        .unwrap();

        // 1. Healthy -> exit 0 (using single-pool auto-selection + --json).
        let code0 = cmd_status(
            None,
            false,
            false,
            true,
            ColorMode::Never,
            true,
            500,
            None,
            Some(&run_dir),
            Some(&var_dir),
        )
        .unwrap();
        assert_eq!(code0, 0);

        // 2. Degraded -> exit 2 (using >=4-char GUID prefix + --json).
        *state_slot.lock().unwrap() = ArrayState::Degraded;
        let code2 = cmd_status(
            Some("7777"),
            false,
            false,
            true,
            ColorMode::Never,
            true,
            500,
            None,
            Some(&run_dir),
            Some(&var_dir),
        )
        .unwrap();
        assert_eq!(code2, 2);

        // 3. Mounted vdev on `down` without `--force` -> exit 3 (`CliExitError::conflict`).
        let down_err = cmd_down(
            "mockpool",
            false,
            30,
            Some(&run_dir),
            Some(&var_dir),
            None,
            true,
            RenderStyle::PLAIN,
        )
        .unwrap_err();
        assert_eq!(
            ferraid_engine::control::pool_service::classify_error_exit(&down_err).0,
            3
        );

        server.shutdown().unwrap();
    }

    #[test]
    fn online_disk_fail_replace_reattach_json_execution() {
        use ferraid_core::meta::Guid;
        use ferraid_proto::rpc::{ActionPlan, PROTOCOL_VERSION};

        let run_dir_guard = TmpDir::short();
        let run_dir = run_dir_guard.path.clone();
        let dir = TmpDir::new("online_json");
        let var_dir = dir.join("var");
        std::fs::create_dir_all(&var_dir).unwrap();

        let guid = Guid([0x88; 32]);
        let sock = ferraid_engine::storage::pool_lock::pool_sock_path(&run_dir, guid);
        let meta_path = ferraid_engine::storage::pool_lock::meta_json_path(&run_dir, guid);
        ferraid_engine::storage::pool_lock::write_runtime_meta(
            &meta_path,
            &ferraid_engine::storage::pool_lock::RuntimeMeta {
                pool_guid: guid.to_hex(),
                pool_name: "jsonpool".into(),
                pid: std::process::id(),
                boot_id: 1,
                protocol_version: PROTOCOL_VERSION,
                started_at_unix: 1_700_000_000,
            },
        )
        .unwrap();

        let cur_gid = unsafe { libc::getegid() };
        let policy = ferraid_engine::control::peer_auth::GroupPolicy {
            admin_gid: Some(cur_gid),
            mon_gid: None,
        };
        let server = ipc::serve_with_policy(&sock, policy, move |req| match req {
            RpcRequest::Ping => RpcResponse::Pong,
            RpcRequest::Plan { action } => RpcResponse::Plan(ActionPlan {
                plan_token: "a".repeat(64),
                ttl_secs: 120,
                summary: format!("plan {action:?}"),
                target_fingerprint: "b".repeat(64),
                impacts: Vec::new(),
                required_confirmations: ConfirmFlags::default(),
            }),
            RpcRequest::Execute { .. } => RpcResponse::Ok,
            _ => RpcResponse::Ok,
        })
        .unwrap();

        let json_yes = PlanConfirmArgs {
            dry_run: false,
            yes: true,
            json: true,
            style: RenderStyle::PLAIN,
        };

        assert_eq!(
            cmd_disk_fail("jsonpool", "d0", json_yes, Some(&run_dir), Some(&var_dir)).unwrap(),
            EXIT_OK
        );
        assert_eq!(
            cmd_disk_replace(
                "jsonpool",
                "d0",
                Path::new("/dev/null"),
                true,
                false,
                json_yes,
                Some(&run_dir),
                Some(&var_dir),
            )
            .unwrap(),
            EXIT_OK
        );
        assert_eq!(
            cmd_disk_reattach(
                "jsonpool",
                "d0",
                true,
                json_yes,
                Some(&run_dir),
                Some(&var_dir),
            )
            .unwrap(),
            EXIT_OK
        );

        server.shutdown().unwrap();
    }
}
