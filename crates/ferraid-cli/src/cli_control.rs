//! Control-plane RPC clients: `status` (single-pool, `--all`, `--watch`),
//! `top`, `events` (snapshot + `--follow`), `scrub` / `--verify-only`,
//! cooperative job control (`cancel`/`pause`/`resume`), and online
//! `PreviewPlan -> Execute` mutations (`disk fail`/`replace`/`reattach`/`rename`).

use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use anyhow::{Result, bail};
use ferraid_core::array::{DiskHealth, OpKind};
use ferraid_core::meta::{MemberRole, MemberState, MetadataMode};
use ferraid_proto::rpc::{
    ConfirmFlags, ConflictReason, JobAction, PlanAction, RpcRequest, RpcResponse, StatusInfo,
};
use ferraid_proto::status::{ArrayState, CompletedJob, JobOutcome};
use serde::Serialize;

use crate::cli::{PlanConfirmArgs, confirm_action_plan};
use crate::render::{
    self, ColorMode, PoolHealthBadge, PoolSummary, ProgressReporter, RenderStyle, human_bytes,
    human_duration_ms, human_rate, metadata_mode_str, scheme_with_parity, stdout_is_tty,
};
use crate::sampler::TelemetrySampler;
use ferraid_control::control::ipc::{self, IpcClient};
use ferraid_control::control::pool_service::{
    CliExitError, DownOutcome, EXIT_ATTENTION, EXIT_CONFLICT, EXIT_ERR, EXIT_OK, KnownPool,
    MountedVdevsRefusal, discover_all_pools, discover_local_pools, down_pool, match_pool_in_list,
    resolve_live_pool,
};
use ferraid_datapath::disk::discovery::PoolLocality;
use ferraid_datapath::disk::pool_lock::resolve_run_dir;

const VANISH_GRACE: Duration = Duration::from_secs(5);

fn fetch_status(admin_sock: &Path, mon_sock: &Path) -> Result<(StatusInfo, PathBuf)> {
    let client = IpcClient::connect_read_only(admin_sock, mon_sock)?;
    let chosen = client.path().to_path_buf();
    match client.call(&RpcRequest::Status)? {
        RpcResponse::Status(info) => Ok((info, chosen)),
        RpcResponse::Conflict(reason) => {
            Err(CliExitError::conflict(format!("conflict: {reason:?}"), Some(reason)).into())
        }
        RpcResponse::Error { message, .. } => bail!("{message}"),
        other => bail!("unexpected response: {other:?}"),
    }
}

fn fetch_status_watch(admin_sock: &Path, mon_sock: &Path) -> Result<StatusInfo> {
    let deadline = Instant::now() + VANISH_GRACE;
    loop {
        match ipc::request_read_only(admin_sock, mon_sock, &RpcRequest::Status) {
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

pub(crate) fn write_json<W: Write, T: Serialize>(out: &mut W, value: &T) -> Result<()> {
    writeln!(out, "{}", serde_json::to_string_pretty(value)?)?;
    Ok(())
}

pub(crate) fn print_json<T: Serialize>(value: &T) -> Result<()> {
    println!("{}", serde_json::to_string_pretty(value)?);
    Ok(())
}

// ---- `ferraid status` / `ferraid pool list` --------------------------------

#[derive(Clone, Copy)]
enum OfflineHealth {
    Foreign,
    Unreadable,
    Degraded { failed: usize, parity: usize },
    RebuildPending,
    ExternalWarn,
    Clean,
}

impl OfflineHealth {
    const fn exit_code(self) -> u8 {
        match self {
            Self::Foreign | Self::Clean => EXIT_OK,
            Self::Unreadable
            | Self::Degraded { .. }
            | Self::RebuildPending
            | Self::ExternalWarn => EXIT_ATTENTION,
        }
    }

    fn into_summary_fields(
        self,
        pool_name: &str,
    ) -> (String, String, PoolHealthBadge, String, String) {
        let default_note = || format!("ferraid up {pool_name}");
        match self {
            Self::Foreign => (
                "foreign".into(),
                "foreign".into(),
                PoolHealthBadge::Warn,
                "unimported".into(),
                format!("ferraid pool import {pool_name}"),
            ),
            Self::Unreadable => (
                "stopped".into(),
                "local".into(),
                PoolHealthBadge::Fail,
                "unreadable".into(),
                default_note(),
            ),
            Self::Degraded { failed, parity } => (
                "stopped".into(),
                "local".into(),
                if failed > parity {
                    PoolHealthBadge::Fail
                } else {
                    PoolHealthBadge::Warn
                },
                format!("degraded ({failed} failed)"),
                format!("ferraid up {pool_name} --allow-degraded"),
            ),
            Self::RebuildPending => (
                "stopped".into(),
                "local".into(),
                PoolHealthBadge::Warn,
                "rebuild pending".into(),
                default_note(),
            ),
            Self::ExternalWarn => (
                "stopped".into(),
                "local".into(),
                PoolHealthBadge::Warn,
                "stopped (warn)".into(),
                default_note(),
            ),
            Self::Clean => (
                "stopped".into(),
                "local".into(),
                PoolHealthBadge::Ok,
                "clean".into(),
                default_note(),
            ),
        }
    }
}

fn classify_offline_pool(kp: &KnownPool) -> OfflineHealth {
    if kp.locality == PoolLocality::Foreign {
        return OfflineHealth::Foreign;
    }
    let Some(ref meta) = kp.meta else {
        return OfflineHealth::Unreadable;
    };
    let failed = meta
        .members
        .iter()
        .filter(|m| m.state == MemberState::Failed)
        .count();
    if failed > 0 {
        let parity = meta
            .members
            .iter()
            .filter(|m| m.role == MemberRole::Parity)
            .count();
        return OfflineHealth::Degraded { failed, parity };
    }
    if !meta.replacements.is_empty() {
        return OfflineHealth::RebuildPending;
    }
    if kp.config_redundancy_warning.is_some() && meta.metadata_mode == MetadataMode::External {
        return OfflineHealth::ExternalWarn;
    }
    OfflineHealth::Clean
}

fn build_pool_summary(kp: &KnownPool) -> PoolSummary {
    if kp.is_live
        && let Ok((info, _chosen)) = fetch_status(&kp.admin_sock, &kp.mon_sock)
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
        let (badge, health) = match st.state {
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
        let metadata_mode = metadata_mode_str(st.metadata_mode).to_string();
        let disks = format!("{ok_cnt}/{} ok", st.members.len());
        return PoolSummary {
            name: st.array_name.clone(),
            guid: st.array_guid,
            status: "online".into(),
            locality: "local".into(),
            health_kind: badge,
            health,
            scheme,
            metadata_mode,
            disks,
            note,
            exit_code: code,
            live: Some(info),
        };
    }

    let (scheme, metadata_mode, total_disks) = if let Some(ref meta) = kp.meta {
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
    let offline = classify_offline_pool(kp);
    let exit_code = offline.exit_code();
    let (status, locality, health_kind, health, note) = offline.into_summary_fields(&kp.pool_name);
    let name = if kp.pool_name.is_empty() {
        "<unreadable>".into()
    } else {
        kp.pool_name.clone()
    };

    PoolSummary {
        name,
        guid: kp.pool_guid,
        status,
        locality,
        health_kind,
        health,
        scheme,
        metadata_mode,
        disks,
        note,
        exit_code,
        live: None,
    }
}

fn ensure_scan_disks_root_with_euid(scan_disks: bool, euid: libc::uid_t) -> Result<()> {
    if scan_disks && euid != 0 {
        bail!(
            "--scan-disks requires root privileges (uid == 0) to probe block devices; \
             omit --scan-disks to list known pools"
        );
    }
    Ok(())
}

fn ensure_scan_disks_root(scan_disks: bool) -> Result<()> {
    ensure_scan_disks_root_with_euid(scan_disks, unsafe { libc::geteuid() })
}

fn render_pool_list(pools: &[KnownPool], json: bool, style: RenderStyle) -> Result<u8> {
    let summaries: Vec<PoolSummary> = pools.iter().map(build_pool_summary).collect();
    let worst_code = summaries
        .iter()
        .map(|s| s.exit_code)
        .max()
        .unwrap_or(EXIT_OK);

    if json {
        print_json(&summaries)?;
    } else {
        print!("{}", render::format_pools_table(&summaries, style));
    }
    Ok(worst_code)
}

/// Multi-pool table listing (`ferraid status --all` / `ferraid pool list`).
/// Returns the highest attention exit code observed (`2` if any pool needs
/// attention, `0` otherwise).
pub fn cmd_pool_list(
    scan_dir: Option<&Path>,
    run_dir: Option<&Path>,
    host_config_dir: Option<&Path>,
    scan_disks: bool,
    json: bool,
    style: RenderStyle,
) -> Result<u8> {
    ensure_scan_disks_root(scan_disks)?;
    let run_dir = resolve_run_dir(run_dir);
    let pools = discover_all_pools(&run_dir, host_config_dir, scan_dir, scan_disks)?;
    render_pool_list(&pools, json, style)
}

fn is_socket_closed_err(err: &anyhow::Error, allow_connect_closed: bool) -> bool {
    let msg = format!("{err:#}");
    if msg.contains("closed the connection") {
        return true;
    }
    err.chain().any(|cause| {
        cause.downcast_ref::<std::io::Error>().is_some_and(|ioe| {
            matches!(
                ioe.kind(),
                std::io::ErrorKind::UnexpectedEof
                    | std::io::ErrorKind::ConnectionReset
                    | std::io::ErrorKind::BrokenPipe
            ) || (allow_connect_closed
                && matches!(
                    ioe.kind(),
                    std::io::ErrorKind::ConnectionRefused | std::io::ErrorKind::NotFound
                ))
        })
    })
}

/// Plain-TTY / piped fallback for `ferraid status --watch --plain` and
/// `ferraid top --plain`.
fn run_watch_plain_with_io<W: Write>(
    admin_sock: &Path,
    mon_sock: &Path,
    interval_ms: u64,
    json: bool,
    out: &mut W,
) -> Result<u8> {
    run_watch_plain_with_polls(admin_sock, mon_sock, interval_ms, json, None, out)
}

fn run_watch_plain_with_polls<W: Write>(
    admin_sock: &Path,
    mon_sock: &Path,
    interval_ms: u64,
    json: bool,
    max_polls: Option<usize>,
    out: &mut W,
) -> Result<u8> {
    let client = IpcClient::connect_read_only(admin_sock, mon_sock)?;
    let interval = Duration::from_millis(interval_ms.clamp(1_000, 60_000));
    let mut sampler = TelemetrySampler::default();
    let mut polls: usize = 0;

    loop {
        if let Some(max) = max_polls
            && polls >= max
        {
            break;
        }
        let mut info = match client.call(&RpcRequest::Status) {
            Ok(RpcResponse::Status(info)) => info,
            Ok(RpcResponse::Conflict(reason)) => {
                return Err(
                    CliExitError::conflict(format!("conflict: {reason:?}"), Some(reason)).into(),
                );
            }
            Ok(RpcResponse::Error { message, .. }) => bail!("{message}"),
            Ok(other) => bail!("unexpected response: {other:?}"),
            Err(e) if is_socket_closed_err(&e, polls > 0) => break,
            Err(e) => return Err(e),
        };
        polls += 1;

        let sample = sampler.observe(&mut info);
        if json {
            writeln!(out, "{}", serde_json::to_string(&info)?)?;
        } else {
            let ts = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap_or_default()
                .as_secs();
            writeln!(
                out,
                "{}",
                render::format_watch_plain_line(
                    ts,
                    info.status.state,
                    sample.dirty_regions,
                    &sample.array_totals,
                    &info.status.ops,
                )
            )?;
        }
        out.flush()?;

        if max_polls.is_some_and(|max| polls >= max) {
            break;
        }
        std::thread::sleep(interval);
    }
    Ok(EXIT_OK)
}

/// Launch interactive TUI (when `tui` feature enabled and TTY + `!plain`) or
/// fall back cleanly to `run_watch_plain`.
#[allow(clippy::too_many_arguments)]
pub fn cmd_top(
    pool: Option<&str>,
    interval_ms: u64,
    plain: bool,
    color: ColorMode,
    json: bool,
    run_dir: Option<&Path>,
    host_config_dir: Option<&Path>,
) -> Result<u8> {
    let mut out = std::io::stdout();
    cmd_top_with_io(
        pool,
        interval_ms,
        plain,
        color,
        json,
        run_dir,
        host_config_dir,
        &mut out,
    )
}

#[allow(clippy::too_many_arguments)]
fn cmd_top_with_io<W: Write>(
    pool: Option<&str>,
    interval_ms: u64,
    plain: bool,
    color: ColorMode,
    json: bool,
    run_dir: Option<&Path>,
    host_config_dir: Option<&Path>,
    out: &mut W,
) -> Result<u8> {
    let run_dir = resolve_run_dir(run_dir);
    let pools = discover_local_pools(&run_dir, host_config_dir);
    let target = match_pool_in_list(&pools, pool, true)?.clone();
    if !target.is_live {
        bail!(
            "pool '{}' is not running (run `ferraid up {}` first)",
            target.pool_name,
            target.pool_name
        );
    }

    #[cfg(feature = "tui")]
    if !plain && !json && stdout_is_tty() {
        let style = RenderStyle::resolve(color, plain);
        let all_live: Vec<KnownPool> = pools.into_iter().filter(|p| p.is_live).collect();
        let initial_idx = all_live
            .iter()
            .position(|p| p.pool_guid == target.pool_guid)
            .unwrap_or(0);
        crate::tui::run_tui(&all_live, initial_idx, interval_ms, style.color)?;
        return Ok(EXIT_OK);
    }
    #[cfg(not(feature = "tui"))]
    let _ = (plain, color);

    run_watch_plain_with_io(&target.admin_sock, &target.mon_sock, interval_ms, json, out)
}

/// `ferraid status [pool] [-w|--watch] [--all] [--scan-disks] [--plain] [--color ...] [--json]`
#[allow(clippy::too_many_arguments)]
pub fn cmd_status(
    pool: Option<&str>,
    watch: bool,
    all: bool,
    scan_disks: bool,
    plain: bool,
    color: ColorMode,
    json: bool,
    interval_ms: u64,
    scan_dir: Option<&Path>,
    run_dir: Option<&Path>,
    host_config_dir: Option<&Path>,
) -> Result<u8> {
    ensure_scan_disks_root(scan_disks)?;
    let style = RenderStyle::resolve(color, plain);
    if watch {
        return cmd_top(
            pool,
            interval_ms,
            plain,
            color,
            json,
            run_dir,
            host_config_dir,
        );
    }

    let resolved_run_dir = resolve_run_dir(run_dir);
    if all || (pool.is_none() && (scan_dir.is_some() || scan_disks)) {
        return cmd_pool_list(
            scan_dir,
            Some(&resolved_run_dir),
            host_config_dir,
            scan_disks,
            json,
            style,
        );
    }

    let target = if scan_disks || scan_dir.is_some() {
        let pools = discover_all_pools(&resolved_run_dir, host_config_dir, scan_dir, scan_disks)?;
        match_pool_in_list(&pools, pool, true)?.clone()
    } else {
        let locals = discover_local_pools(&resolved_run_dir, host_config_dir);
        if pool.is_none() && locals.len() != 1 {
            return render_pool_list(&locals, json, style);
        }
        match_pool_in_list(&locals, pool, true)?.clone()
    };
    if target.is_live {
        let (info, chosen_sock) = fetch_status(&target.admin_sock, &target.mon_sock)?;
        if json {
            print_json(&info)?;
            return Ok(render::status_outcome(&info.status).code());
        }
        return Ok(render::render_status(&info, &chosen_sock, style).code());
    }

    // Stopped local (or scanned foreign) pool view.
    if !json && let Some(ref meta) = target.meta {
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
                style,
            })
        );
        return Ok(classify_offline_pool(&target).exit_code());
    }

    let summary = build_pool_summary(&target);
    let code = summary.exit_code;
    if json {
        print_json(&summary)?;
    } else {
        print!("{}", render::format_pools_table(&[summary], style));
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
    let mut out = std::io::stdout();
    let mut err = std::io::stderr();
    cmd_events_with_io(
        pool,
        follow,
        since,
        limit,
        json,
        style,
        run_dir,
        host_config_dir,
        &mut out,
        &mut err,
    )
}

#[allow(clippy::too_many_arguments)]
fn cmd_events_with_io<W1: Write, W2: Write>(
    pool: Option<&str>,
    follow: bool,
    since: Option<u64>,
    limit: Option<usize>,
    json: bool,
    style: RenderStyle,
    run_dir: Option<&Path>,
    host_config_dir: Option<&Path>,
    out: &mut W1,
    err: &mut W2,
) -> Result<u8> {
    let run_dir = resolve_run_dir(run_dir);
    let target = resolve_live_pool(pool, true, &run_dir, host_config_dir)?;

    if follow {
        return cmd_events_follow_with_polls(
            &target.admin_sock,
            &target.mon_sock,
            since,
            json,
            style,
            None,
            out,
            err,
        );
    }

    match ipc::request_read_only(
        &target.admin_sock,
        &target.mon_sock,
        &RpcRequest::Events {
            since_seq: since,
            limit,
            wait_ms: None,
        },
    )? {
        RpcResponse::Events {
            events, latest_seq, ..
        } => {
            if json {
                write_json(
                    out,
                    &serde_json::json!({
                        "latest_seq": latest_seq,
                        "events": events,
                    }),
                )?;
            } else if events.is_empty() {
                writeln!(out, "(no events; latest seq #{latest_seq})")?;
            } else {
                for ev in &events {
                    writeln!(out, "{}", render::format_event_line(ev, None, style))?;
                }
            }
            Ok(EXIT_OK)
        }
        RpcResponse::Error { message, .. } => bail!("{message}"),
        other => bail!("unexpected response: {other:?}"),
    }
}

#[allow(clippy::too_many_arguments)]
fn cmd_events_follow_with_polls<W1: Write, W2: Write>(
    admin_sock: &Path,
    mon_sock: &Path,
    since: Option<u64>,
    json: bool,
    style: RenderStyle,
    max_polls: Option<usize>,
    out: &mut W1,
    err: &mut W2,
) -> Result<u8> {
    let client = IpcClient::connect_read_only(admin_sock, mon_sock)?;
    let mut cursor: Option<u64> = since;
    let mut last_boot_id: Option<u64> = None;
    let mut polls: usize = 0;

    loop {
        if let Some(max) = max_polls
            && polls >= max
        {
            break;
        }
        let reply = match client.events(cursor, None, Some(15_000)) {
            Ok(r) => r,
            Err(e) if is_socket_closed_err(&e, polls > 0) => break,
            Err(e) => return Err(e),
        };
        polls += 1;

        let boot_changed = last_boot_id.is_some_and(|prev| prev != reply.boot_id);
        last_boot_id = Some(reply.boot_id);
        if boot_changed && cursor.is_some() {
            cursor = None;
            continue;
        }

        if reply.missed > 0 && !json {
            writeln!(
                err,
                "warning: missed {} event(s) (event ring wrapped)",
                reply.missed
            )?;
            err.flush()?;
        }

        for ev in &reply.events {
            if json {
                writeln!(out, "{}", serde_json::to_string(ev)?)?;
            } else {
                writeln!(out, "{}", render::format_event_line(ev, None, style))?;
            }
        }
        out.flush()?;

        let max_event_seq = reply.events.last().map_or(0, |e| e.seq);
        let next_seq = reply.latest_seq.max(max_event_seq);
        cursor = Some(cursor.unwrap_or(0).max(next_seq));
    }
    Ok(EXIT_OK)
}

// ---- `ferraid scrub` & `cancel|pause|resume` -------------------------------

#[allow(clippy::too_many_arguments)]
pub fn cmd_scrub(
    pool: Option<&str>,
    verify_only: bool,
    no_wait: bool,
    json: bool,
    style: RenderStyle,
    run_dir: Option<&Path>,
    host_config_dir: Option<&Path>,
) -> Result<u8> {
    let run_dir = resolve_run_dir(run_dir);
    let target = resolve_live_pool(pool, true, &run_dir, host_config_dir)?;

    match ipc::request(&target.admin_sock, &RpcRequest::Scrub { verify_only })? {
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
    if no_wait {
        if json {
            print_json(&serde_json::json!({
                "status": "accepted",
                "pool": target.pool_name,
                "array_guid": target.pool_guid.to_hex(),
                "job": op_word,
                "waited": false,
            }))?;
        } else {
            println!("{op_word} started on pool '{}'", target.pool_name);
            println!(
                "poll `ferraid status {}` for progress and the outcome",
                target.pool_name
            );
        }
        return Ok(EXIT_OK);
    }
    if !json {
        println!("{op_word} started on pool '{}'", target.pool_name);
        println!(
            "watching progress (Ctrl-C detaches; the {op_word} keeps running in the worker -- \
             re-check with `ferraid status {}`)",
            target.pool_name
        );
    }

    let op_kind = if verify_only {
        OpKind::Verify
    } else {
        OpKind::Scrub
    };
    let (completed, _granule_size) =
        poll_socket_job(&target.admin_sock, &target.mon_sock, op_kind, style, !json)?;
    match &completed.outcome {
        JobOutcome::Verify { report } => {
            let code = if report.mismatched_granules > 0 {
                EXIT_ATTENTION
            } else {
                EXIT_OK
            };
            if json {
                print_json(&serde_json::json!({
                    "status": if code == EXIT_OK { "ok" } else { "attention" },
                    "pool": target.pool_name,
                    "array_guid": target.pool_guid.to_hex(),
                    "job": "verify",
                    "waited": true,
                    "checked_granules": report.progress.total,
                    "clean_granules": report.clean_granules,
                    "mismatched_granules": report.mismatched_granules,
                    "aborted": report.aborted,
                    "duration_ms": completed.duration_ms,
                    "exit_code": code,
                }))?;
            } else {
                println!("verify complete:");
                println!("  checked:    {} granules", report.progress.total);
                println!("  clean:      {}", report.clean_granules);
                println!("  mismatches: {}", report.mismatched_granules);
                println!("  took:       {}", human_duration_ms(completed.duration_ms));
            }
            Ok(code)
        }
        JobOutcome::Scrub { report } => {
            if json {
                print_json(&serde_json::json!({
                    "status": "ok",
                    "pool": target.pool_name,
                    "array_guid": target.pool_guid.to_hex(),
                    "job": "scrub",
                    "waited": true,
                    "checked_granules": report.progress.total,
                    "clean_granules": report.clean,
                    "repaired_parity": report.repaired_parity,
                    "aborted": report.aborted,
                    "duration_ms": completed.duration_ms,
                    "exit_code": EXIT_OK,
                }))?;
            } else {
                println!("scrub complete:");
                println!("  checked:   {} granules", report.progress.total);
                println!("  clean:     {}", report.clean);
                println!("  repaired:  {} parity", report.repaired_parity);
                render::print_scrub_repairs("  ", report);
                println!("  took:      {}", human_duration_ms(completed.duration_ms));
            }
            Ok(EXIT_OK)
        }
        other => bail!("unexpected outcome for {}: {other:?}", op_kind.name()),
    }
}

#[allow(clippy::too_many_arguments)]
pub fn cmd_job_control(
    pool: &str,
    op: OpKind,
    action: JobAction,
    json: bool,
    style: RenderStyle,
    run_dir: Option<&Path>,
    host_config_dir: Option<&Path>,
) -> Result<u8> {
    let run_dir = resolve_run_dir(run_dir);
    let target = resolve_live_pool(Some(pool), false, &run_dir, host_config_dir)?;
    match ipc::request(&target.admin_sock, &RpcRequest::JobControl { op, action })? {
        RpcResponse::Ok | RpcResponse::Accepted { .. } => {
            let action_word = match action {
                JobAction::Cancel => "cancel",
                JobAction::Pause => "pause",
                JobAction::Resume => "resume",
            };
            if json {
                print_json(&serde_json::json!({
                    "status": "ok",
                    "pool": target.pool_name,
                    "array_guid": target.pool_guid.to_hex(),
                    "job": op.name(),
                    "action": action_word,
                }))?;
            } else {
                println!(
                    "{action_word} {} on pool '{}': {}",
                    op.name(),
                    target.pool_name,
                    style.green("ok")
                );
            }
            Ok(EXIT_OK)
        }
        RpcResponse::Conflict(reason) => {
            Err(CliExitError::conflict(format!("conflict: {reason:?}"), Some(reason)).into())
        }
        RpcResponse::Error { message, .. } => bail!("{message}"),
        other => bail!("unexpected response: {other:?}"),
    }
}

// ---- Shared socket job polling & online mutations --------------------------

fn poll_socket_job(
    admin_sock: &Path,
    mon_sock: &Path,
    op_kind: OpKind,
    style: RenderStyle,
    emit_progress: bool,
) -> Result<(CompletedJob, u64)> {
    let granule_size = fetch_status_watch(admin_sock, mon_sock)?
        .status
        .granule_size;
    let mut reporter =
        emit_progress.then(|| ProgressReporter::with_style(op_kind.name(), granule_size, style));
    let res = ferraid_datapath::ublk::array_target::poll_job_to_completion(
        op_kind,
        poll_interval(),
        || {
            let info = fetch_status_watch(admin_sock, mon_sock)?;
            Ok((
                info.status.op(op_kind).cloned(),
                info.status.last_job(op_kind).cloned(),
            ))
        },
        |op| {
            if let Some(rep) = reporter.as_mut() {
                rep.update(op.progress());
            }
        },
    );
    if let Some(rep) = reporter.as_mut() {
        rep.finish();
    }
    Ok((res?, granule_size))
}

fn watch_or_detach_rebuild(
    admin_sock: &Path,
    mon_sock: &Path,
    pool_name: &str,
    no_wait: bool,
    style: RenderStyle,
) -> Result<()> {
    if no_wait {
        println!("poll `ferraid status {pool_name}` for progress and the outcome");
        return Ok(());
    }
    println!(
        "watching progress (Ctrl-C detaches; the rebuild keeps running in the worker -- \
         re-check with `ferraid status {pool_name}`)"
    );
    let (completed, granule_size) =
        poll_socket_job(admin_sock, mon_sock, OpKind::Rebuild, style, true)?;
    let JobOutcome::Rebuild {
        disk,
        dev_path,
        report,
    } = &completed.outcome
    else {
        bail!("unexpected outcome for rebuild: {:?}", completed.outcome);
    };
    let bytes = completed.bytes_rebuilt(granule_size).unwrap_or(0);
    println!("rebuild complete:");
    println!("  member:    {disk} (now on {dev_path})");
    println!(
        "  rebuilt:   {} granules, {}",
        report.progress.cursor,
        human_bytes(bytes)
    );
    if report.read_errors > 0 {
        println!(
            "  errors:    {} read error(s) on survivors during the rebuild \
             (reconstructed around; check `ferraid status` for per-disk counts)",
            report.read_errors
        );
    }
    println!(
        "  took:      {} ({})",
        human_duration_ms(completed.duration_ms),
        human_rate(bytes, completed.duration_ms)
    );
    Ok(())
}

fn rebuild_summary_json(completed: &CompletedJob, granule_size: u64) -> serde_json::Value {
    let JobOutcome::Rebuild {
        disk,
        dev_path,
        report,
    } = &completed.outcome
    else {
        return serde_json::Value::Null;
    };
    serde_json::json!({
        "disk": disk,
        "dev_path": dev_path,
        "rebuilt_granules": report.progress.cursor,
        "rebuilt_bytes": completed.bytes_rebuilt(granule_size).unwrap_or(0),
        "read_errors": report.read_errors,
        "duration_ms": completed.duration_ms,
    })
}

/// Shared stateless `PreviewPlan -> Execute` helper for online verbs on
/// `admin.sock`. Returns `Ok(true)` if executed, `Ok(false)` if `--dry-run` or
/// user declined interactive confirmation.
pub fn execute_online_plan(
    socket: &Path,
    action: PlanAction,
    confirm: ConfirmFlags,
    args: PlanConfirmArgs,
) -> Result<bool> {
    let client = IpcClient::new(socket);
    let plan = match client.call(&RpcRequest::PreviewPlan {
        action: action.clone(),
    })? {
        RpcResponse::Plan(p) => p,
        RpcResponse::Conflict(reason) => {
            return Err(
                CliExitError::conflict(format!("conflict: {reason:?}"), Some(reason)).into(),
            );
        }
        RpcResponse::Error { message, .. } => bail!("{message}"),
        other => bail!("unexpected plan response: {other:?}"),
    };

    if !confirm_action_plan(&plan, &confirm, args)? {
        return Ok(false);
    }

    match client.call_timeout(
        &RpcRequest::Execute {
            action,
            expected_fingerprint: plan.target_fingerprint,
            expected_seqno: plan.config_seqno,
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

fn finish_online_rebuild(
    target: &KnownPool,
    disk: &str,
    new_dev: Option<&Path>,
    no_wait: bool,
    plan_args: PlanConfirmArgs,
) -> Result<()> {
    if plan_args.json {
        let mut payload = serde_json::json!({
            "status": if no_wait { "accepted" } else { "ok" },
            "pool": target.pool_name,
            "array_guid": target.pool_guid.to_hex(),
            "disk": disk,
            "job": "rebuild",
            "waited": !no_wait,
        });
        if let Some(dev) = new_dev {
            payload["new_dev"] = serde_json::json!(dev.display().to_string());
        }
        if !no_wait {
            let (summary, granule_size) = poll_socket_job(
                &target.admin_sock,
                &target.mon_sock,
                OpKind::Rebuild,
                plan_args.style,
                false,
            )?;
            payload["rebuild"] = rebuild_summary_json(&summary, granule_size);
        }
        print_json(&payload)?;
    } else {
        match new_dev {
            Some(dev) => println!(
                "rebuild of {disk} onto {} started in pool '{}'",
                dev.display(),
                target.pool_name
            ),
            None => println!(
                "full rebuild of {disk} onto its recorded device started in pool '{}'",
                target.pool_name
            ),
        }
        watch_or_detach_rebuild(
            &target.admin_sock,
            &target.mon_sock,
            &target.pool_name,
            no_wait,
            plan_args.style,
        )?;
    }
    Ok(())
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
        &target.admin_sock,
        PlanAction::DiskFail {
            disk: disk.to_string(),
        },
        ConfirmFlags::default(),
        plan_args,
    )?;
    if ran {
        if plan_args.json {
            print_json(&serde_json::json!({
                "status": "ok",
                "pool": target.pool_name,
                "array_guid": target.pool_guid.to_hex(),
                "disk": disk,
            }))?;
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
        &target.admin_sock,
        PlanAction::DiskReplace {
            disk: old.to_string(),
            new_dev: new_dev.display().to_string(),
        },
        confirm,
        plan_args,
    )?;
    if ran {
        finish_online_rebuild(&target, old, Some(new_dev), no_wait, plan_args)?;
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
        &target.admin_sock,
        PlanAction::DiskReattach {
            disk: disk.to_string(),
        },
        ConfirmFlags::default(),
        plan_args,
    )?;
    if ran {
        finish_online_rebuild(&target, disk, None, no_wait, plan_args)?;
    }
    Ok(EXIT_OK)
}

/// `ferraid down <pool> [--force] [--timeout SECS]`: mount-aware phased stop,
/// plus `--force` cleanup of orphaned quiesced `ublk.json` devices after a
/// crash loop when no worker is running.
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
                print_json(&serde_json::json!({
                    "status": "ok",
                    "pool": pool_name,
                    "deleted_quiesced_vdevs": deleted_quiesced_vdevs,
                }))?;
            } else {
                println!(
                    "pool '{pool_name}': force-cleaned {deleted_quiesced_vdevs} orphaned quiesced ublk device(s)"
                );
            }
            Ok(EXIT_OK)
        }
        DownOutcome::Stopped { pool_name } => {
            if json {
                print_json(&serde_json::json!({
                    "status": "ok",
                    "pool": pool_name,
                    "exit_code": 0,
                }))?;
            } else {
                println!("pool '{pool_name}' stopped");
            }
            Ok(EXIT_OK)
        }
        DownOutcome::Failed { exit_code, message } => {
            if json {
                print_json(&serde_json::json!({
                    "status": "error",
                    "message": message,
                    "exit_code": exit_code,
                }))?;
                return Err(CliExitError::error_printed(message).into());
            }
            bail!("{message}");
        }
        DownOutcome::MountedVdevs(MountedVdevsRefusal { pool_name, vdevs }) => {
            if json {
                print_json(&serde_json::json!({
                    "status": "conflict",
                    "reason": "mounted_vdevs",
                    "pool": pool_name,
                    "vdevs": vdevs,
                    "exit_code": EXIT_CONFLICT,
                }))?;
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
                print_json(&serde_json::json!({
                    "status": "conflict",
                    "conflict": other,
                    "exit_code": EXIT_CONFLICT,
                }))?;
                return Err(CliExitError::conflict_printed(msg, Some(other)).into());
            }
            Err(CliExitError::conflict(msg, Some(other)).into())
        }
        DownOutcome::RpcError { code, message } => {
            if json {
                print_json(&serde_json::json!({
                    "status": "error",
                    "code": code,
                    "message": message,
                    "exit_code": EXIT_ERR,
                }))?;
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
                style: RenderStyle::PLAIN,
            }));
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ferraid_control::admin::pool_create::{
        CreateOptions, DataInitMode, format_pool_with_options,
    };
    use ferraid_control::control::ipc::EventsReply;
    use ferraid_core::meta::ParityScheme;
    use std::collections::VecDeque;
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
            // Keep run_dir short enough for `<run_dir>/pools/<64-hex-guid>/admin.sock`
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
    fn offline_status_shows_foreign_gpt_and_local_external_warning() {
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
                metadata_mode: MetadataMode::Gpt,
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
                metadata_mode: MetadataMode::External,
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
            text.contains("mode: gpt   scheme: native   locality: FOREIGN (not imported)"),
            "got:\n{text}"
        );
        assert!(
            text.contains("ferraid pool import foreign_pm"),
            "got:\n{text}"
        );
        assert!(text.contains("pool local_off"), "got:\n{text}");
        assert!(
            text.contains("mode: external   scheme: native   locality: local"),
            "got:\n{text}"
        );
        assert!(text.contains("SingleConfigCopy"), "got:\n{text}");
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
        let sock = ferraid_datapath::disk::pool_lock::admin_sock_path(&run_dir, guid);
        let meta_path = ferraid_datapath::disk::pool_lock::meta_json_path(&run_dir, guid);
        ferraid_datapath::disk::pool_lock::write_runtime_meta(
            &meta_path,
            &ferraid_datapath::disk::pool_lock::RuntimeMeta {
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
        let server = ipc::serve_fn(&sock, move |req| match req {
            RpcRequest::Ping => RpcResponse::Pong,
            RpcRequest::Status => {
                let st = *state_bg.lock().unwrap();
                RpcResponse::Status(StatusInfo {
                    version: "0.1.0".into(),
                    pid: 1234,
                    boot_id: 1,
                    uptime_secs: 10,
                    uptime_ms: 10_000,
                    status: ArrayStatus {
                        array_name: "mockpool".into(),
                        array_guid: guid,
                        config_seqno: 1,
                        state: st,
                        stats: ArrayStats::default(),
                        dirty_regions: 0,
                        members: Vec::new(),
                        ops: Vec::new(),
                        recent_jobs: Vec::new(),
                        granule_size: 4096,
                        region_size: 65536,
                        parity_cover: 1 << 20,
                        metadata_mode: MetadataMode::Gpt,
                        metadata: MetadataStatus::Gpt {
                            copies: 1,
                            intent_dir: None,
                        },
                        parity_scheme: ParityScheme::Native,
                        read_only: false,
                        intent_degraded: false,
                        intent_degraded_members: Vec::new(),
                        warnings: Vec::new(),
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
            false,
            true,
            ColorMode::Never,
            true,
            1_000,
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
            false,
            true,
            ColorMode::Never,
            true,
            1_000,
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
            ferraid_control::control::pool_service::classify_error_exit(&down_err).0,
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
        let sock = ferraid_datapath::disk::pool_lock::admin_sock_path(&run_dir, guid);
        let meta_path = ferraid_datapath::disk::pool_lock::meta_json_path(&run_dir, guid);
        ferraid_datapath::disk::pool_lock::write_runtime_meta(
            &meta_path,
            &ferraid_datapath::disk::pool_lock::RuntimeMeta {
                pool_guid: guid.to_hex(),
                pool_name: "jsonpool".into(),
                pid: std::process::id(),
                boot_id: 1,
                protocol_version: PROTOCOL_VERSION,
                started_at_unix: 1_700_000_000,
            },
        )
        .unwrap();

        let server = ipc::serve_fn(&sock, move |req| match req {
            RpcRequest::Ping => RpcResponse::Pong,
            RpcRequest::PreviewPlan { action } => RpcResponse::Plan(ActionPlan {
                summary: format!("plan {action:?}"),
                config_seqno: 1,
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

        assert_eq!(
            cmd_scrub(
                Some("jsonpool"),
                false,
                true,
                true,
                RenderStyle::PLAIN,
                Some(&run_dir),
                Some(&var_dir),
            )
            .unwrap(),
            EXIT_OK
        );
        assert_eq!(
            cmd_scrub(
                Some("jsonpool"),
                true,
                true,
                true,
                RenderStyle::PLAIN,
                Some(&run_dir),
                Some(&var_dir),
            )
            .unwrap(),
            EXIT_OK
        );
        assert_eq!(
            cmd_job_control(
                "jsonpool",
                OpKind::Scrub,
                JobAction::Cancel,
                true,
                RenderStyle::PLAIN,
                Some(&run_dir),
                Some(&var_dir),
            )
            .unwrap(),
            EXIT_OK
        );

        server.shutdown().unwrap();
    }

    #[test]
    fn verify_json_wait_mode_preserves_exit_attention_on_mismatches() {
        use ferraid_core::array::{ArrayStats, OpUnit, Progress, VerifyReport};
        use ferraid_core::meta::Guid;
        use ferraid_proto::rpc::{ArrayLiveTotals, PROTOCOL_VERSION};
        use ferraid_proto::status::{ArrayStatus, CompletedJob, JobOutcome, MetadataStatus};

        let run_dir_guard = TmpDir::short();
        let run_dir = run_dir_guard.path.clone();
        let dir = TmpDir::new("verify_json");
        let var_dir = dir.join("var");
        std::fs::create_dir_all(&var_dir).unwrap();

        let guid = Guid([0x99; 32]);
        let sock = ferraid_datapath::disk::pool_lock::admin_sock_path(&run_dir, guid);
        let meta_path = ferraid_datapath::disk::pool_lock::meta_json_path(&run_dir, guid);
        ferraid_datapath::disk::pool_lock::write_runtime_meta(
            &meta_path,
            &ferraid_datapath::disk::pool_lock::RuntimeMeta {
                pool_guid: guid.to_hex(),
                pool_name: "vpool".into(),
                pid: std::process::id(),
                boot_id: 1,
                protocol_version: PROTOCOL_VERSION,
                started_at_unix: 1_700_000_000,
            },
        )
        .unwrap();

        let server = ipc::serve_fn(&sock, move |req| match req {
            RpcRequest::Ping => RpcResponse::Pong,
            RpcRequest::Scrub { verify_only: true } => RpcResponse::Accepted {
                job: Some(OpKind::Verify),
            },
            RpcRequest::Status => RpcResponse::Status(StatusInfo {
                version: "0.1.0".into(),
                pid: 1234,
                boot_id: 1,
                uptime_secs: 10,
                uptime_ms: 10_000,
                status: ArrayStatus {
                    array_name: "vpool".into(),
                    array_guid: guid,
                    config_seqno: 1,
                    state: ArrayState::Healthy,
                    stats: ArrayStats::default(),
                    dirty_regions: 0,
                    members: Vec::new(),
                    ops: Vec::new(),
                    recent_jobs: vec![CompletedJob {
                        outcome: JobOutcome::Verify {
                            report: VerifyReport {
                                progress: Progress {
                                    kind: OpKind::Verify,
                                    unit: OpUnit::Granules,
                                    cursor: 10,
                                    total: 10,
                                    done: true,
                                },
                                clean_granules: 8,
                                mismatched_granules: 2,
                                mismatches: Default::default(),
                                aborted: false,
                            },
                        },
                        duration_ms: 42,
                        finished_at_unix_ms: 0,
                        error: None,
                    }],
                    granule_size: 4096,
                    region_size: 65536,
                    parity_cover: 1 << 20,
                    metadata_mode: MetadataMode::Gpt,
                    metadata: MetadataStatus::Gpt {
                        copies: 1,
                        intent_dir: None,
                    },
                    parity_scheme: ParityScheme::Native,
                    read_only: false,
                    intent_degraded: false,
                    intent_degraded_members: Vec::new(),
                    warnings: Vec::new(),
                },
                array_totals: ArrayLiveTotals::default(),
                disk_os: Vec::new(),
                vdevs: Vec::new(),
                recent_events: Vec::new(),
            }),
            _ => RpcResponse::Ok,
        })
        .unwrap();

        let code = cmd_scrub(
            Some("vpool"),
            true,
            false,
            true,
            RenderStyle::PLAIN,
            Some(&run_dir),
            Some(&var_dir),
        )
        .unwrap();
        assert_eq!(code, EXIT_ATTENTION);

        server.shutdown().unwrap();
    }

    #[test]
    fn stopped_local_pool_exit_codes_and_scan_disks_root_gate() {
        use ferraid_core::meta::{
            ARRAY_META_FORMAT_VERSION, ArrayMeta, Guid, MemberMeta, ReplacementMeta,
        };
        use std::collections::BTreeMap;

        // Root gating on `--scan-disks`.
        let non_root_err = ensure_scan_disks_root_with_euid(true, 1000).unwrap_err();
        assert!(format!("{non_root_err:#}").contains("--scan-disks requires root privileges"));
        assert!(ensure_scan_disks_root_with_euid(true, 0).is_ok());
        assert!(ensure_scan_disks_root_with_euid(false, 1000).is_ok());

        let base_meta = |mode: MetadataMode, d0_st: MemberState, p0_st: MemberState| ArrayMeta {
            format_version: ARRAY_META_FORMAT_VERSION,
            metadata_mode: mode,
            parity_scheme: ParityScheme::Native,
            array_guid: Guid([0x33; 32]),
            array_name: "tank".into(),
            granule_size: 4096,
            region_size: 65536,
            members: vec![
                MemberMeta {
                    guid: Guid([1; 32]),
                    name: "d0".into(),
                    role: MemberRole::Data,
                    state: d0_st,
                    usable_bytes: 1 << 20,
                    io_offset: 0,
                    slot: None,
                    parity_epoch: 0,
                    tail_geom: None,
                    identity: None,
                },
                MemberMeta {
                    guid: Guid([2; 32]),
                    name: "p0".into(),
                    role: MemberRole::Parity,
                    state: p0_st,
                    usable_bytes: 1 << 20,
                    io_offset: 0,
                    slot: None,
                    parity_epoch: 0,
                    tail_geom: None,
                    identity: None,
                },
            ],
            replacements: Vec::new(),
            lineage: Vec::new(),
        };

        let make_kp = |meta: Option<ArrayMeta>, warn: Option<&str>| KnownPool {
            pool_guid: Guid([0x33; 32]),
            pool_name: "tank".into(),
            is_live: false,
            runtime_meta: None,
            admin_sock: PathBuf::from("/run/ferraid/pools/33/admin.sock"),
            mon_sock: PathBuf::from("/run/ferraid/pools/33/mon.sock"),
            meta,
            config_seqno: 1,
            locality: PoolLocality::Local,
            member_paths: BTreeMap::new(),
            raw_anchor_count: 0,
            config_redundancy_warning: warn.map(str::to_string),
        };

        // 1. Unreadable metadata -> EXIT_ATTENTION, Fail, "unreadable".
        let summary = build_pool_summary(&make_kp(None, None));
        assert_eq!(summary.exit_code, EXIT_ATTENTION);
        assert_eq!(summary.health_kind, PoolHealthBadge::Fail);
        assert_eq!(summary.health, "unreadable");

        // 2. Single failed member (failed <= parity) -> EXIT_ATTENTION, Warn, degraded.
        let summary = build_pool_summary(&make_kp(
            Some(base_meta(
                MetadataMode::Gpt,
                MemberState::Failed,
                MemberState::Ok,
            )),
            None,
        ));
        assert_eq!(summary.exit_code, EXIT_ATTENTION);
        assert_eq!(summary.health_kind, PoolHealthBadge::Warn);
        assert_eq!(summary.health, "degraded (1 failed)");
        assert_eq!(summary.note, "ferraid up tank --allow-degraded");

        // 3. Two failed members (failed > parity) -> EXIT_ATTENTION, Fail, degraded.
        let summary = build_pool_summary(&make_kp(
            Some(base_meta(
                MetadataMode::Gpt,
                MemberState::Failed,
                MemberState::Failed,
            )),
            None,
        ));
        assert_eq!(summary.exit_code, EXIT_ATTENTION);
        assert_eq!(summary.health_kind, PoolHealthBadge::Fail);
        assert_eq!(summary.health, "degraded (2 failed)");
        assert_eq!(summary.note, "ferraid up tank --allow-degraded");

        // 4. Pending replacement -> EXIT_ATTENTION, Warn, "rebuild pending".
        let mut m_repl = base_meta(MetadataMode::Gpt, MemberState::Ok, MemberState::Ok);
        m_repl.replacements.push(ReplacementMeta {
            old: Guid([1; 32]),
            new: Guid([9; 32]),
            role: MemberRole::Data,
            cursor_granule: 4,
        });
        let summary = build_pool_summary(&make_kp(Some(m_repl), None));
        assert_eq!(summary.exit_code, EXIT_ATTENTION);
        assert_eq!(summary.health_kind, PoolHealthBadge::Warn);
        assert_eq!(summary.health, "rebuild pending");

        // 5. External with config redundancy warning -> EXIT_ATTENTION, Warn, "stopped (warn)".
        let summary = build_pool_summary(&make_kp(
            Some(base_meta(
                MetadataMode::External,
                MemberState::Ok,
                MemberState::Ok,
            )),
            Some("SingleConfigCopy"),
        ));
        assert_eq!(summary.exit_code, EXIT_ATTENTION);
        assert_eq!(summary.health_kind, PoolHealthBadge::Warn);
        assert_eq!(summary.health, "stopped (warn)");

        // 6. Clean stopped local pool -> EXIT_OK, Ok, "clean".
        let summary = build_pool_summary(&make_kp(
            Some(base_meta(
                MetadataMode::Gpt,
                MemberState::Ok,
                MemberState::Ok,
            )),
            None,
        ));
        assert_eq!(summary.exit_code, EXIT_OK);
        assert_eq!(summary.health_kind, PoolHealthBadge::Ok);
        assert_eq!(summary.health, "clean");
    }

    enum MockAction<T> {
        Reply(T),
        Eof,
    }

    struct MockUdsState {
        default_events: EventsReply,
        events_queue: VecDeque<MockAction<EventsReply>>,
        close_on_empty_events: bool,
        default_status: Option<StatusInfo>,
        status_queue: VecDeque<MockAction<StatusInfo>>,
        close_on_empty_status: bool,
        recorded: Vec<RpcRequest>,
    }

    struct MockUdsPool {
        admin_sock: PathBuf,
        mon_sock: PathBuf,
        state: std::sync::Arc<std::sync::Mutex<MockUdsState>>,
        stop: std::sync::Arc<std::sync::atomic::AtomicBool>,
        join: Option<std::thread::JoinHandle<()>>,
    }

    impl MockUdsPool {
        fn start(run_dir: &Path, guid: ferraid_core::meta::Guid, pool_name: &str) -> Self {
            use ferraid_datapath::disk::pool_lock::{
                RuntimeMeta, admin_sock_path, meta_json_path, mon_sock_path, write_runtime_meta,
            };
            use ferraid_proto::rpc::{PROTOCOL_VERSION, WireRequest, WireResponse};
            use std::io::{BufRead, BufReader};
            use std::os::unix::net::UnixListener;
            use std::sync::atomic::AtomicBool;
            use std::sync::{Arc, Mutex};

            let admin_sock = admin_sock_path(run_dir, guid);
            let mon_sock = mon_sock_path(run_dir, guid);
            assert!(
                admin_sock.as_os_str().len() < 100,
                "socket path too long for SUN_LEN: {}",
                admin_sock.display()
            );
            write_runtime_meta(
                &meta_json_path(run_dir, guid),
                &RuntimeMeta {
                    pool_guid: guid.to_hex(),
                    pool_name: pool_name.into(),
                    pid: std::process::id(),
                    boot_id: 1,
                    protocol_version: PROTOCOL_VERSION,
                    started_at_unix: 1_700_000_000,
                },
            )
            .unwrap();

            let _ = std::fs::remove_file(&mon_sock);
            std::fs::create_dir_all(mon_sock.parent().unwrap()).unwrap();
            let listener = UnixListener::bind(&mon_sock).unwrap();

            let state = Arc::new(Mutex::new(MockUdsState {
                default_events: EventsReply {
                    events: Vec::new(),
                    latest_seq: 0,
                    missed: 0,
                    boot_id: 1,
                },
                events_queue: VecDeque::new(),
                close_on_empty_events: false,
                default_status: None,
                status_queue: VecDeque::new(),
                close_on_empty_status: false,
                recorded: Vec::new(),
            }));
            let stop = Arc::new(AtomicBool::new(false));
            let state_bg = Arc::clone(&state);
            let stop_bg = Arc::clone(&stop);

            let join = std::thread::spawn(move || {
                while let Ok((mut stream, _)) = listener.accept() {
                    if stop_bg.load(Ordering::Acquire) {
                        break;
                    }
                    let mut line = String::new();
                    let n = BufReader::new(&stream).read_line(&mut line).unwrap_or(0);
                    if n == 0 {
                        continue;
                    }
                    let wire: WireRequest = serde_json::from_str(line.trim_end()).unwrap();
                    match wire.req {
                        RpcRequest::Ping => {
                            let mut bytes =
                                serde_json::to_vec(&WireResponse::new(wire.id, RpcResponse::Pong))
                                    .unwrap();
                            bytes.push(b'\n');
                            let _ = stream.write_all(&bytes);
                            let _ = stream.flush();
                        }
                        RpcRequest::Status => {
                            let action = {
                                let mut st = state_bg.lock().unwrap();
                                st.recorded.push(RpcRequest::Status);
                                if let Some(act) = st.status_queue.pop_front() {
                                    Some(act)
                                } else if st.close_on_empty_status {
                                    Some(MockAction::Eof)
                                } else {
                                    st.default_status.clone().map(MockAction::Reply)
                                }
                            };
                            match action {
                                Some(MockAction::Reply(info)) => {
                                    let mut bytes = serde_json::to_vec(&WireResponse::new(
                                        wire.id,
                                        RpcResponse::Status(info),
                                    ))
                                    .unwrap();
                                    bytes.push(b'\n');
                                    let _ = stream.write_all(&bytes);
                                    let _ = stream.flush();
                                }
                                Some(MockAction::Eof) => {
                                    // Drop stream without writing to simulate daemon EOF.
                                }
                                None => {
                                    let mut bytes = serde_json::to_vec(&WireResponse::new(
                                        wire.id,
                                        RpcResponse::Error {
                                            code: ferraid_proto::rpc::RpcErrorCode::Internal,
                                            message: "no status configured in MockUdsPool".into(),
                                        },
                                    ))
                                    .unwrap();
                                    bytes.push(b'\n');
                                    let _ = stream.write_all(&bytes);
                                    let _ = stream.flush();
                                }
                            }
                        }
                        RpcRequest::Events {
                            since_seq,
                            limit,
                            wait_ms,
                        } => {
                            let action = {
                                let mut st = state_bg.lock().unwrap();
                                st.recorded.push(RpcRequest::Events {
                                    since_seq,
                                    limit,
                                    wait_ms,
                                });
                                if let Some(act) = st.events_queue.pop_front() {
                                    act
                                } else if st.close_on_empty_events {
                                    MockAction::Eof
                                } else {
                                    let mut events: Vec<_> = match since_seq {
                                        Some(s) => st
                                            .default_events
                                            .events
                                            .iter()
                                            .filter(|e| e.seq > s)
                                            .cloned()
                                            .collect(),
                                        None => st.default_events.events.clone(),
                                    };
                                    if let Some(lim) = limit
                                        && events.len() > lim
                                    {
                                        events.truncate(lim);
                                    }
                                    MockAction::Reply(EventsReply {
                                        events,
                                        latest_seq: st.default_events.latest_seq,
                                        missed: st.default_events.missed,
                                        boot_id: st.default_events.boot_id,
                                    })
                                }
                            };
                            if let MockAction::Reply(reply) = action {
                                let mut bytes = serde_json::to_vec(&WireResponse::new(
                                    wire.id,
                                    RpcResponse::Events {
                                        events: reply.events,
                                        latest_seq: reply.latest_seq,
                                        missed: reply.missed,
                                        boot_id: reply.boot_id,
                                    },
                                ))
                                .unwrap();
                                bytes.push(b'\n');
                                let _ = stream.write_all(&bytes);
                                let _ = stream.flush();
                            }
                        }
                        other => {
                            state_bg.lock().unwrap().recorded.push(other);
                            let mut bytes =
                                serde_json::to_vec(&WireResponse::new(wire.id, RpcResponse::Ok))
                                    .unwrap();
                            bytes.push(b'\n');
                            let _ = stream.write_all(&bytes);
                            let _ = stream.flush();
                        }
                    }
                }
            });

            Self {
                admin_sock,
                mon_sock,
                state,
                stop,
                join: Some(join),
            }
        }

        fn set_events(&self, events: Vec<ferraid_proto::rpc::ArrayEvent>, latest_seq: u64) {
            let mut st = self.state.lock().unwrap();
            st.events_queue.clear();
            st.close_on_empty_events = false;
            st.default_events = EventsReply {
                events,
                latest_seq,
                missed: 0,
                boot_id: 1,
            };
        }

        fn script_events(&self, replies: impl IntoIterator<Item = EventsReply>, close_after: bool) {
            let mut st = self.state.lock().unwrap();
            st.events_queue.clear();
            for r in replies {
                st.events_queue.push_back(MockAction::Reply(r));
            }
            st.close_on_empty_events = close_after;
        }

        fn script_statuses(
            &self,
            statuses: impl IntoIterator<Item = StatusInfo>,
            close_after: bool,
        ) {
            let mut st = self.state.lock().unwrap();
            st.status_queue.clear();
            for s in statuses {
                st.status_queue.push_back(MockAction::Reply(s));
            }
            st.close_on_empty_status = close_after;
        }

        fn take_recorded(&self) -> Vec<RpcRequest> {
            std::mem::take(&mut self.state.lock().unwrap().recorded)
        }
    }

    impl Drop for MockUdsPool {
        fn drop(&mut self) {
            self.stop.store(true, Ordering::Release);
            let _ = std::os::unix::net::UnixStream::connect(&self.mon_sock);
            if let Some(j) = self.join.take() {
                let _ = j.join();
            }
            let _ = std::fs::remove_file(&self.mon_sock);
        }
    }

    fn sample_event(seq: u64, boot_id: u64, op: OpKind) -> ferraid_proto::rpc::ArrayEvent {
        use ferraid_proto::rpc::{ArrayEvent, EventKind, Severity};
        ArrayEvent {
            seq,
            boot_id,
            timestamp_unix_ms: 1_700_000_000_000 + seq,
            uptime_ms: seq * 1_000,
            severity: Severity::Info,
            kind: EventKind::JobStarted { op },
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn sample_status_with_metrics(
        guid: ferraid_core::meta::Guid,
        name: &str,
        state: ArrayState,
        boot_id: u64,
        uptime_ms: u64,
        dirty_regions: u64,
        guest_read_bytes: u64,
        guest_write_bytes: u64,
        dev_write_bytes: u64,
        sample_lat_us: Option<u64>,
    ) -> StatusInfo {
        use ferraid_core::array::ArrayStats;
        use ferraid_core::disk::DiskMetrics;
        use ferraid_core::disk_ref::DiskRef;
        use ferraid_core::meta::Guid;
        use ferraid_proto::rpc::ArrayLiveTotals;
        use ferraid_proto::status::{ArrayStatus, MemberStatus, MetadataStatus, VdevStatus};
        use ferraid_proto::telemetry::{
            DevIoClassHist, DiskLiveRates, DiskOsSnapshot, IoClass, LatencyHist,
        };

        let mut d0_hist = DevIoClassHist::default();
        let mut g_lat = LatencyHist::default();
        let mut g_wlat = LatencyHist::default();
        if let Some(us) = sample_lat_us {
            d0_hist.record_write_us(IoClass::Data, us);
            g_wlat.record_us(us);
            g_lat.record_us(us);
        }

        StatusInfo {
            version: "0.1.0".into(),
            pid: std::process::id(),
            boot_id,
            uptime_secs: uptime_ms / 1000,
            uptime_ms,
            status: ArrayStatus {
                array_name: name.into(),
                array_guid: guid,
                config_seqno: 3,
                state,
                stats: ArrayStats {
                    guest_reads: guest_read_bytes / 4096,
                    guest_writes: guest_write_bytes / 4096,
                    guest_read_bytes,
                    guest_write_bytes,
                    dev_reads: guest_read_bytes / 4096,
                    dev_writes: dev_write_bytes / 4096,
                    dev_read_bytes: guest_read_bytes,
                    dev_write_bytes,
                    ..Default::default()
                },
                dirty_regions,
                members: vec![
                    MemberStatus {
                        name: "d0".into(),
                        guid: Guid([1; 32]),
                        role: MemberRole::Data,
                        state: MemberState::Ok,
                        dref: DiskRef::Data(0),
                        dev_path: "/dev/sda".into(),
                        health: DiskHealth::Healthy,
                        size_bytes: 1 << 30,
                        metrics: DiskMetrics {
                            guest_reads: guest_read_bytes / 4096,
                            guest_writes: guest_write_bytes / 4096,
                            guest_read_bytes,
                            guest_write_bytes,
                            dev_reads: guest_read_bytes / 4096,
                            dev_writes: guest_write_bytes / 4096,
                            dev_read_bytes: guest_read_bytes,
                            dev_write_bytes: guest_write_bytes,
                            ..Default::default()
                        },
                        slot: None,
                        io_offset: 0,
                        failure_reason: None,
                    },
                    MemberStatus {
                        name: "p0".into(),
                        guid: Guid([2; 32]),
                        role: MemberRole::Parity,
                        state: MemberState::Ok,
                        dref: DiskRef::Parity(0),
                        dev_path: "/dev/sdb".into(),
                        health: DiskHealth::Healthy,
                        size_bytes: 1 << 30,
                        metrics: DiskMetrics {
                            dev_writes: dev_write_bytes.saturating_sub(guest_write_bytes) / 4096,
                            dev_write_bytes: dev_write_bytes.saturating_sub(guest_write_bytes),
                            ..Default::default()
                        },
                        slot: None,
                        io_offset: 0,
                        failure_reason: None,
                    },
                ],
                ops: Vec::new(),
                recent_jobs: Vec::new(),
                granule_size: 4096,
                region_size: 65536,
                parity_cover: 1 << 20,
                metadata_mode: MetadataMode::Gpt,
                metadata: MetadataStatus::Gpt {
                    copies: 2,
                    intent_dir: None,
                },
                parity_scheme: ParityScheme::Native,
                read_only: false,
                intent_degraded: false,
                intent_degraded_members: Vec::new(),
                warnings: Vec::new(),
            },
            array_totals: ArrayLiveTotals::default(),
            disk_os: vec![
                DiskOsSnapshot {
                    lat: d0_hist,
                    ..Default::default()
                },
                DiskOsSnapshot::default(),
            ],
            vdevs: vec![VdevStatus {
                name: "d0".into(),
                dev_id: 0,
                bdev_path: "/dev/ublkb0".into(),
                symlink_path: None,
                size_bytes: 1 << 30,
                mounts: Vec::new(),
                guest_lat: g_lat,
                guest_read_lat: LatencyHist::default(),
                guest_write_lat: g_wlat,
                guest_rates: DiskLiveRates::default(),
            }],
            recent_events: Vec::new(),
        }
    }

    #[test]
    fn cmd_events_oneshot_plain_empty_nonempty_and_json() {
        use ferraid_core::meta::Guid;

        let run_dir = TmpDir::short();
        let host_dir = TmpDir::new("ev_oneshot_host");
        let guid = Guid([0x12; 32]);
        let mock = MockUdsPool::start(&run_dir.path, guid, "evpool");

        // 1. Plain mode with empty events.
        mock.set_events(Vec::new(), 5);
        let mut out = Vec::new();
        let mut err = Vec::new();
        let code = cmd_events_with_io(
            Some("evpool"),
            false,
            None,
            None,
            false,
            RenderStyle::PLAIN,
            Some(&run_dir.path),
            Some(&host_dir.path),
            &mut out,
            &mut err,
        )
        .unwrap();
        assert_eq!(code, EXIT_OK);
        let out_s = String::from_utf8(out).unwrap();
        assert_eq!(out_s.trim(), "(no events; latest seq #5)");
        assert!(err.is_empty());

        // 2. Plain mode with non-empty events + explicit since/limit.
        mock.set_events(
            vec![
                sample_event(6, 1, OpKind::Scrub),
                sample_event(7, 1, OpKind::Verify),
            ],
            7,
        );
        let mut out = Vec::new();
        let mut err = Vec::new();
        let code = cmd_events_with_io(
            Some("evpool"),
            false,
            Some(5),
            Some(10),
            false,
            RenderStyle::PLAIN,
            Some(&run_dir.path),
            Some(&host_dir.path),
            &mut out,
            &mut err,
        )
        .unwrap();
        assert_eq!(code, EXIT_OK);
        let out_s = String::from_utf8(out).unwrap();
        assert!(
            out_s.contains("#6") && out_s.contains("#7"),
            "got:\n{out_s}"
        );
        assert!(
            out_s.contains("scrub") && out_s.contains("verify"),
            "got:\n{out_s}"
        );
        let reqs = mock.take_recorded();
        assert!(matches!(
            reqs.last(),
            Some(RpcRequest::Events {
                since_seq: Some(5),
                limit: Some(10),
                wait_ms: None,
            })
        ));

        // 3. JSON mode one-shot + direct public `cmd_events` call.
        let mut out = Vec::new();
        let mut err = Vec::new();
        let code = cmd_events_with_io(
            Some("evpool"),
            false,
            Some(5),
            Some(2),
            true,
            RenderStyle::PLAIN,
            Some(&run_dir.path),
            Some(&host_dir.path),
            &mut out,
            &mut err,
        )
        .unwrap();
        assert_eq!(code, EXIT_OK);
        let parsed: serde_json::Value = serde_json::from_slice(&out).unwrap();
        assert_eq!(parsed["latest_seq"], 7);
        assert_eq!(parsed["events"].as_array().unwrap().len(), 2);

        assert_eq!(
            cmd_events(
                Some("evpool"),
                false,
                Some(5),
                Some(2),
                true,
                RenderStyle::PLAIN,
                Some(&run_dir.path),
                Some(&host_dir.path),
            )
            .unwrap(),
            EXIT_OK
        );
    }

    #[test]
    fn cmd_events_follow_long_poll_plain_json_boot_reset_and_eof() {
        use ferraid_core::meta::Guid;
        use ferraid_proto::rpc::ArrayEvent;

        let run_dir = TmpDir::short();
        let host_dir = TmpDir::new("ev_follow_host");
        let guid = Guid([0x23; 32]);
        let mock = MockUdsPool::start(&run_dir.path, guid, "evfollow");

        // 1. Plain long-poll follow with `missed > 0` warning and `boot_id` reset.
        mock.script_events(
            [
                EventsReply {
                    events: vec![sample_event(10, 1, OpKind::Scrub)],
                    latest_seq: 10,
                    missed: 4,
                    boot_id: 1,
                },
                EventsReply {
                    // Daemon rebooted with boot_id=2; old since_seq=10 yields empty.
                    events: Vec::new(),
                    latest_seq: 2,
                    missed: 0,
                    boot_id: 2,
                },
                EventsReply {
                    // Client resets cursor=None and fetches boot_id=2 events from start.
                    events: vec![
                        sample_event(1, 2, OpKind::Recovery),
                        sample_event(2, 2, OpKind::Rebuild),
                    ],
                    latest_seq: 2,
                    missed: 0,
                    boot_id: 2,
                },
            ],
            false,
        );

        let mut out = Vec::new();
        let mut err = Vec::new();
        let code = cmd_events_follow_with_polls(
            &mock.admin_sock,
            &mock.mon_sock,
            Some(9),
            false,
            RenderStyle::PLAIN,
            Some(3),
            &mut out,
            &mut err,
        )
        .unwrap();
        assert_eq!(code, EXIT_OK);
        let out_s = String::from_utf8(out).unwrap();
        let err_s = String::from_utf8(err).unwrap();
        assert!(
            out_s.contains("#10") && out_s.contains("#1") && out_s.contains("#2"),
            "got:\n{out_s}"
        );
        assert!(
            err_s.contains("warning: missed 4 event(s)"),
            "got:\n{err_s}"
        );
        let reqs = mock.take_recorded();
        assert!(matches!(
            reqs.as_slice(),
            [
                RpcRequest::Events {
                    since_seq: Some(9),
                    limit: None,
                    wait_ms: Some(15_000),
                },
                RpcRequest::Events {
                    since_seq: Some(10),
                    limit: None,
                    wait_ms: Some(15_000),
                },
                RpcRequest::Events {
                    since_seq: None,
                    limit: None,
                    wait_ms: Some(15_000),
                },
            ]
        ));

        // 2. JSON follow suppresses missed warning on stderr and exits cleanly on socket EOF.
        mock.script_events(
            [
                EventsReply {
                    events: vec![sample_event(10, 1, OpKind::Scrub)],
                    latest_seq: 10,
                    missed: 4,
                    boot_id: 1,
                },
                EventsReply {
                    events: vec![sample_event(15, 1, OpKind::Rebuild)],
                    latest_seq: 15,
                    missed: 0,
                    boot_id: 1,
                },
            ],
            true,
        );

        let mut out = Vec::new();
        let mut err = Vec::new();
        let code = cmd_events_with_io(
            Some("evfollow"),
            true,
            Some(9),
            None,
            true,
            RenderStyle::PLAIN,
            Some(&run_dir.path),
            Some(&host_dir.path),
            &mut out,
            &mut err,
        )
        .unwrap();
        assert_eq!(code, EXIT_OK);
        assert!(err.is_empty());
        let out_s = String::from_utf8(out).unwrap();
        let lines: Vec<ArrayEvent> = out_s
            .lines()
            .map(|l| serde_json::from_str(l).unwrap())
            .collect();
        assert_eq!(lines.len(), 2);
        assert_eq!(lines[0].seq, 10);
        assert_eq!(lines[1].seq, 15);

        mock.script_events(
            [EventsReply {
                events: vec![sample_event(11, 1, OpKind::Verify)],
                latest_seq: 11,
                missed: 0,
                boot_id: 1,
            }],
            true,
        );
        assert_eq!(
            cmd_events(
                Some("evfollow"),
                true,
                Some(9),
                None,
                true,
                RenderStyle::PLAIN,
                Some(&run_dir.path),
                Some(&host_dir.path),
            )
            .unwrap(),
            EXIT_OK
        );
    }

    #[test]
    fn run_watch_plain_and_cmd_top_plain_poll_telemetry_and_json() {
        use ferraid_core::meta::Guid;

        let run_dir = TmpDir::short();
        let host_dir = TmpDir::new("watch_host");
        let guid = Guid([0x34; 32]);
        let mock = MockUdsPool::start(&run_dir.path, guid, "watchpool");

        let s1 = sample_status_with_metrics(
            guid,
            "watchpool",
            ArrayState::Degraded,
            1,
            1_000,
            2,
            0,
            0,
            0,
            None,
        );
        let s2 = sample_status_with_metrics(
            guid,
            "watchpool",
            ArrayState::Degraded,
            1,
            2_000,
            5,
            16 << 20,
            8 << 20,
            16 << 20,
            Some(2_000),
        );

        // 1. `run_watch_plain_with_polls` human mode (sub-1000ms interval clamps to 1000ms),
        //    computes delta rates via TelemetrySampler, and polls Status directly.
        mock.script_statuses([s1.clone(), s2.clone()], false);

        let mut out = Vec::new();
        let code = run_watch_plain_with_polls(
            &mock.admin_sock,
            &mock.mon_sock,
            500,
            false,
            Some(2),
            &mut out,
        )
        .unwrap();
        assert_eq!(code, EXIT_OK);
        let out_s = String::from_utf8(out).unwrap();
        let lines: Vec<&str> = out_s.lines().collect();
        assert_eq!(lines.len(), 2, "got:\n{out_s}");
        assert!(lines[0].contains("state=degraded"), "got: {}", lines[0]);
        assert!(lines[0].contains("dirty=2"), "got: {}", lines[0]);
        assert!(lines[1].contains("dirty=5"), "got: {}", lines[1]);
        assert!(
            lines[1].contains("guest_rw_mib_s=16.0/8.0"),
            "got: {}",
            lines[1]
        );
        assert!(
            lines[1].contains("phys_rw_mib_s=16.0/16.0"),
            "got: {}",
            lines[1]
        );
        assert!(lines[1].contains("amp=2.00x"), "got: {}", lines[1]);
        let reqs = mock.take_recorded();
        assert!(matches!(
            reqs.as_slice(),
            [RpcRequest::Status, RpcRequest::Status]
        ));

        // 2. JSON mode emits NDJSON `StatusInfo` snapshots with sampled `array_totals`.
        mock.script_statuses([s1.clone(), s2.clone()], false);
        let mut out = Vec::new();
        let code = run_watch_plain_with_polls(
            &mock.admin_sock,
            &mock.mon_sock,
            2_000,
            true,
            Some(2),
            &mut out,
        )
        .unwrap();
        assert_eq!(code, EXIT_OK);
        let out_s = String::from_utf8(out).unwrap();
        let infos: Vec<StatusInfo> = out_s
            .lines()
            .map(|l| serde_json::from_str(l).unwrap())
            .collect();
        assert_eq!(infos.len(), 2);
        assert_eq!(infos[0].status.dirty_regions, 2);
        assert_eq!(infos[1].status.dirty_regions, 5);
        assert_eq!(infos[1].array_totals.guest_read_bps, 16 << 20);
        assert_eq!(infos[1].array_totals.guest_write_bps, 8 << 20);
        assert_eq!(infos[1].array_totals.write_amp_x100, Some(200));
        let reqs = mock.take_recorded();
        assert!(matches!(
            reqs.as_slice(),
            [RpcRequest::Status, RpcRequest::Status]
        ));

        // 3. `boot_id` change resets sampler baseline and exits cleanly on socket close/EOF via
        //    `cmd_top_with_io` / `run_watch_plain` / `cmd_top`.
        let s_boot2 = sample_status_with_metrics(
            guid,
            "watchpool",
            ArrayState::Healthy,
            2,
            500,
            0,
            0,
            0,
            0,
            None,
        );
        mock.script_statuses([s1.clone(), s_boot2], true);
        let mut out = Vec::new();
        assert_eq!(
            cmd_top_with_io(
                Some("watchpool"),
                2_000,
                true,
                ColorMode::Never,
                false,
                Some(&run_dir.path),
                Some(&host_dir.path),
                &mut out,
            )
            .unwrap(),
            EXIT_OK
        );
        let top_human = String::from_utf8(out).unwrap();
        assert_eq!(top_human.lines().count(), 2);
        assert!(top_human.contains("state=degraded"));
        assert!(top_human.contains("state=healthy"));
        let boot_reqs = mock.take_recorded();
        assert!(matches!(
            boot_reqs.as_slice(),
            [RpcRequest::Status, RpcRequest::Status, RpcRequest::Status]
        ));

        mock.script_statuses([s1.clone(), s2], true);
        let mut out = Vec::new();
        assert_eq!(
            cmd_top_with_io(
                Some("watchpool"),
                2_000,
                true,
                ColorMode::Never,
                true,
                Some(&run_dir.path),
                Some(&host_dir.path),
                &mut out,
            )
            .unwrap(),
            EXIT_OK
        );
        let top_json = String::from_utf8(out).unwrap();
        assert_eq!(top_json.lines().count(), 2);

        mock.script_statuses([s1.clone()], true);
        assert_eq!(
            run_watch_plain_with_io(
                &mock.admin_sock,
                &mock.mon_sock,
                1_000,
                false,
                &mut std::io::stdout()
            )
            .unwrap(),
            EXIT_OK
        );

        mock.script_statuses([s1], true);
        assert_eq!(
            cmd_top(
                Some("watchpool"),
                1_000,
                true,
                ColorMode::Never,
                true,
                Some(&run_dir.path),
                Some(&host_dir.path),
            )
            .unwrap(),
            EXIT_OK
        );
    }
}
