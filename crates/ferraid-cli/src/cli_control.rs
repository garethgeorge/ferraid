//! Control-plane RPC clients: `status` (single-pool, `--all`),
//! `top`, `events` (snapshot + `--follow`), `scrub` / `--verify-only`,
//! cooperative job control (`cancel`/`pause`/`resume`), and online
//! `PreviewPlan -> Execute` mutations (`disk fail`/`replace`/`reattach`).

use std::fmt::Write as _;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use anyhow::{Result, bail};
use ferraid_core::array::{DiskHealth, OpKind};
use ferraid_core::meta::{ConfigPlacement, MemberRole, MemberState};
use ferraid_proto::rpc::{
    ArrayLiveTotals, ConfirmFlags, ConflictReason, JobAction, PlanAction, StatusInfo,
};
use ferraid_proto::status::{ArrayState, CompletedJob, JobOutcome, JobTerminalState};
use ferraid_proto::telemetry::{DiskLiveRates, DiskOsRates};

use crate::cli::{PlanConfirmArgs, PlanConfirmOutcome, confirm_action_plan};
use crate::output::CommandOutcome;
use crate::render::{
    self, ColorMode, PoolHealthBadge, PoolSummary, ProgressReporter, RenderStyle,
    config_placement_str, human_bytes, human_duration_ms, human_rate, parity_coding_label,
    stdout_is_tty,
};
use crate::sampler::TelemetrySampler;
use ferraid_control::control::errors::ExitClass;
use ferraid_control::control::ipc::{self, IpcClient};
use ferraid_control::control::pool_service::{
    CliExitError, DownOutcome, KnownPool, MountedVdevsRefusal, discover_all_pools,
    discover_local_pools, down_pool, is_root, match_pool_in_list, resolve_live_pool,
    resolve_live_pool_from,
};
use ferraid_datapath::disk::pool_lock::resolve_run_dir;
use ferraid_datapath::disk::select::PoolLocality;

const VANISH_GRACE: Duration = Duration::from_secs(5);

/// Shared boot-aware event cursor for `ferraid events --follow` and `ferraid top`.
#[derive(Debug, Clone, Default)]
pub(crate) struct EventCursor {
    cursor: Option<u64>,
    last_boot_id: Option<u64>,
}

/// Outcome of advancing [`EventCursor`] with one [`ipc::EventsReply`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct EventCursorStep {
    pub(crate) boot_changed: bool,
    pub(crate) had_new_events: bool,
    pub(crate) missed: u64,
}

impl EventCursor {
    pub(crate) fn new(since: Option<u64>) -> Self {
        Self {
            cursor: since,
            last_boot_id: None,
        }
    }

    pub(crate) fn seq(&self) -> Option<u64> {
        self.cursor
    }

    #[cfg(test)]
    pub(crate) fn boot_id(&self) -> Option<u64> {
        self.last_boot_id
    }

    #[cfg(any(feature = "tui", test))]
    pub(crate) fn observe_boot_id(&mut self, boot_id: u64) {
        if self.last_boot_id.is_some_and(|prev| prev != boot_id) {
            self.cursor = None;
        }
        self.last_boot_id = Some(boot_id);
    }

    pub(crate) fn advance(&mut self, reply: &ipc::EventsReply) -> EventCursorStep {
        if self.last_boot_id.is_some_and(|prev| prev != reply.boot_id) {
            self.last_boot_id = Some(reply.boot_id);
            let had_stale_cursor = self.cursor.is_some();
            self.cursor = None;
            if had_stale_cursor {
                return EventCursorStep {
                    boot_changed: true,
                    had_new_events: false,
                    missed: 0,
                };
            }
        } else {
            self.last_boot_id = Some(reply.boot_id);
        }
        let prev_cursor = self.cursor;
        let max_event_seq = reply.events.last().map_or(0, |e| e.seq);
        let next_seq = reply.latest_seq.max(max_event_seq);
        let new_cursor = Some(self.cursor.unwrap_or(0).max(next_seq));
        let had_new_events = !reply.events.is_empty() && new_cursor != prev_cursor;
        self.cursor = new_cursor;
        EventCursorStep {
            boot_changed: false,
            had_new_events,
            missed: reply.missed,
        }
    }
}

/// Single canonical exit-class mapping for completed background jobs (`P1-11`).
///
/// - `Succeeded`: `Attention` (2) if verify mismatches, rebuild read errors, or
///   unrecoverable recovery granules occurred; otherwise `Ok` (0).
/// - `Cancelled` | `Interrupted`: `Attention` (2).
/// - `Failed { .. }`: `Error` (1).
pub(crate) fn classify_completed_job(job: &CompletedJob) -> ExitClass {
    match &job.terminal {
        JobTerminalState::Failed { .. } => ExitClass::Error,
        JobTerminalState::Cancelled | JobTerminalState::Interrupted => ExitClass::Attention,
        JobTerminalState::Succeeded => match &job.outcome {
            JobOutcome::Verify { report } if report.mismatched_granules > 0 => ExitClass::Attention,
            JobOutcome::Rebuild { report, .. } if report.read_errors > 0 => ExitClass::Attention,
            JobOutcome::Recovery { report } if report.unrecoverable_granules > 0 => {
                ExitClass::Attention
            }
            _ => ExitClass::Ok,
        },
    }
}

fn job_heading(op_word: &str, terminal: &JobTerminalState) -> String {
    match terminal {
        JobTerminalState::Succeeded => format!("{op_word} complete:"),
        JobTerminalState::Cancelled => format!("{op_word} cancelled:"),
        JobTerminalState::Interrupted => format!("{op_word} interrupted:"),
        JobTerminalState::Failed { message } => format!("{op_word} failed: {message}"),
    }
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub(crate) struct WatchSample {
    #[serde(flatten)]
    pub(crate) info: StatusInfo,
    pub(crate) array_totals: ArrayLiveTotals,
    pub(crate) disk_rates: Vec<DiskOsRates>,
    pub(crate) vdev_rates: Vec<DiskLiveRates>,
}

fn fetch_status(admin_sock: &Path, mon_sock: &Path) -> Result<(StatusInfo, PathBuf)> {
    let client = IpcClient::connect_read_only(admin_sock, mon_sock)?;
    let chosen = client.path().to_path_buf();
    let info = client.status()?;
    Ok((info, chosen))
}

fn fetch_status_watch(admin_sock: &Path, mon_sock: &Path) -> Result<StatusInfo> {
    let deadline = Instant::now() + VANISH_GRACE;
    loop {
        match IpcClient::read_only(admin_sock, mon_sock).status() {
            Ok(info) => return Ok(info),
            Err(e) if e.is_disconnected() || matches!(e, ipc::RpcClientError::Timeout) => {
                if Instant::now() >= deadline {
                    bail!(
                        "operation outcome unknown: the daemon stopped answering ({e}); \
                         the operation may still be running -- re-check with `ferraid status`"
                    );
                }
                eprintln!("daemon not responding, retrying...");
                std::thread::sleep(Duration::from_millis(500));
            }
            Err(e) => return Err(e.into()),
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

#[derive(Clone, Copy)]
enum OfflineHealth {
    Foreign,
    Unreadable,
    Degraded { failed: usize, parity: usize },
    RebuildPending,
    ExternalWarn,
    Clean,
}

const fn exit_class_for_status(outcome: render::StatusOutcome) -> ExitClass {
    match outcome {
        render::StatusOutcome::Healthy => ExitClass::Ok,
        render::StatusOutcome::NeedsAttention => ExitClass::Attention,
    }
}

impl OfflineHealth {
    const fn exit_class(self) -> ExitClass {
        match self {
            Self::Foreign | Self::Clean => ExitClass::Ok,
            Self::Unreadable
            | Self::Degraded { .. }
            | Self::RebuildPending
            | Self::ExternalWarn => ExitClass::Attention,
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
    if kp.rebuild_pending {
        return OfflineHealth::RebuildPending;
    }
    let failed = meta
        .members
        .iter()
        .filter(|m| m.state == MemberState::Failed)
        .count();
    if failed > 0 {
        let parity = meta
            .members
            .iter()
            .filter(|m| m.role() == MemberRole::Parity)
            .count();
        return OfflineHealth::Degraded { failed, parity };
    }
    if kp.config_redundancy_warning.is_some() && meta.config_placement == ConfigPlacement::Host {
        return OfflineHealth::ExternalWarn;
    }
    OfflineHealth::Clean
}

enum PoolRuntimeState {
    Online(Box<StatusInfo>),
    Unreachable { pid: Option<u32>, error: String },
    Stopped(OfflineHealth),
}

fn build_pool_summary(kp: &KnownPool) -> PoolSummary {
    let runtime = if kp.is_live {
        match fetch_status(&kp.admin_sock, &kp.mon_sock) {
            Ok((info, _chosen)) => PoolRuntimeState::Online(Box::new(info)),
            Err(e) => PoolRuntimeState::Unreachable {
                pid: kp.runtime_meta.as_ref().map(|m| m.pid),
                error: format!("{e:#}"),
            },
        }
    } else {
        PoolRuntimeState::Stopped(classify_offline_pool(kp))
    };

    if let PoolRuntimeState::Online(info) = runtime {
        let info = *info;
        let st = &info.status;
        let outcome = render::status_outcome(st);
        let exit_class = exit_class_for_status(outcome);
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
            parity_coding_label(parity_cnt)
        );
        let config_placement = config_placement_str(st.metadata.config_placement).to_string();
        let disks = format!("{ok_cnt}/{} ok", st.members.len());
        return PoolSummary {
            name: st.array_name.clone(),
            guid: st.array_guid,
            status: "online".into(),
            locality: "local".into(),
            health_kind: badge,
            health,
            scheme,
            config_placement,
            disks,
            note,
            exit_code: exit_class,
            live: Some(info),
        };
    }

    let (scheme, config_placement, total_disks) = if let Some(ref meta) = kp.meta {
        let d = meta
            .members
            .iter()
            .filter(|m| m.role() == MemberRole::Data)
            .count();
        let p = meta.members.len().saturating_sub(d);
        (
            format!("{} ({d}D+{p}P)", parity_coding_label(p)),
            config_placement_str(meta.config_placement).to_string(),
            meta.members.len(),
        )
    } else {
        ("unknown".into(), "unknown".into(), kp.config_replica_count)
    };
    let found = kp.member_paths.len().max(kp.config_replica_count);
    let disks = if found > 0 {
        format!("{found}/{total_disks} found")
    } else {
        format!("{total_disks} configured")
    };
    let (status, locality, health_kind, health, note, exit_code) = match runtime {
        PoolRuntimeState::Unreachable { pid, error } => {
            let note = match pid {
                Some(p) => format!("pid {p}: {error}"),
                None => error,
            };
            (
                "unreachable".into(),
                "local".into(),
                PoolHealthBadge::Fail,
                "unreachable".into(),
                note,
                ExitClass::Attention,
            )
        }
        PoolRuntimeState::Stopped(offline) => {
            let (s, l, b, h, n) = offline.into_summary_fields(&kp.pool_name);
            (s, l, b, h, n, offline.exit_class())
        }
        PoolRuntimeState::Online(_) => unreachable!("handled above"),
    };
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
        config_placement,
        disks,
        note,
        exit_code,
        live: None,
    }
}

fn ensure_scan_disks_root_with_flag(scan_disks: bool, has_root: bool) -> Result<()> {
    if scan_disks && !has_root {
        bail!(
            "--scan-disks requires root privileges (uid == 0) to probe block devices; \
             omit --scan-disks to list known pools"
        );
    }
    Ok(())
}

fn ensure_scan_disks_root(scan_disks: bool) -> Result<()> {
    ensure_scan_disks_root_with_flag(scan_disks, is_root())
}

fn render_pool_list(pools: &[KnownPool], style: RenderStyle) -> Result<CommandOutcome> {
    let summaries: Vec<PoolSummary> = pools.iter().map(build_pool_summary).collect();
    let worst_class = summaries
        .iter()
        .map(|s| s.exit_code)
        .max_by_key(|c| c.code())
        .unwrap_or(ExitClass::Ok);

    let human = render::format_pools_table(&summaries, style);
    CommandOutcome::with_class(worst_class, Some(human), &summaries)
}

/// Multi-pool table listing (`ferraid status --all` / `ferraid pool list`).
/// Returns the highest attention exit code observed (`2` if any pool needs
/// attention, `0` otherwise).
pub fn cmd_pool_list(
    scan_dir: Option<&Path>,
    run_dir: Option<&Path>,
    host_config_dirs: &[PathBuf],
    scan_disks: bool,
    style: RenderStyle,
) -> Result<CommandOutcome> {
    ensure_scan_disks_root(scan_disks)?;
    let run_dir = resolve_run_dir(run_dir);
    let pools = discover_all_pools(&run_dir, host_config_dirs, scan_dir, scan_disks)?;
    render_pool_list(&pools, style)
}

/// Plain-TTY / piped fallback for `ferraid top --plain`.
fn run_watch_plain_with_io<W: Write>(
    admin_sock: &Path,
    mon_sock: &Path,
    interval_ms: u64,
    json: bool,
    out: &mut W,
) -> Result<ExitClass> {
    run_watch_plain_with_polls(admin_sock, mon_sock, interval_ms, json, None, out)
}

fn run_watch_plain_with_polls<W: Write>(
    admin_sock: &Path,
    mon_sock: &Path,
    interval_ms: u64,
    json: bool,
    max_polls: Option<usize>,
    out: &mut W,
) -> Result<ExitClass> {
    let client = IpcClient::connect_read_only(admin_sock, mon_sock)?;
    let interval = Duration::from_millis(interval_ms.clamp(1_000, 60_000));
    let mut sampler = TelemetrySampler::default();
    let mut polls: usize = 0;
    let mut next_tick = Instant::now();

    loop {
        if let Some(max) = max_polls
            && polls >= max
        {
            break;
        }
        let mut info = match client.status() {
            Ok(info) => info,
            Err(e) if e.is_closed(polls > 0) => break,
            Err(e) => return Err(e.into()),
        };
        polls += 1;

        let sample = sampler.observe(&mut info);
        if json {
            let ws = WatchSample {
                info,
                array_totals: sample.array_totals,
                disk_rates: sample.disk_rates,
                vdev_rates: sample.vdev_rates,
            };
            writeln!(out, "{}", serde_json::to_string(&ws)?)?;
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
        next_tick += interval;
        if let Some(rem) = next_tick.checked_duration_since(Instant::now()) {
            std::thread::sleep(rem);
        } else {
            next_tick = Instant::now();
        }
    }
    Ok(ExitClass::Ok)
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
    host_config_dirs: &[PathBuf],
) -> Result<ExitClass> {
    let mut out = std::io::stdout();
    cmd_top_with_io(
        pool,
        interval_ms,
        plain,
        color,
        json,
        run_dir,
        host_config_dirs,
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
    host_config_dirs: &[PathBuf],
    out: &mut W,
) -> Result<ExitClass> {
    let run_dir = resolve_run_dir(run_dir);
    let pools = discover_local_pools(&run_dir, host_config_dirs);
    let target = resolve_live_pool_from(&pools, pool, true)?;

    #[cfg(feature = "tui")]
    if !plain && !json && stdout_is_tty() {
        let style = RenderStyle::resolve(color, plain);
        let all_live: Vec<KnownPool> = pools.into_iter().filter(|p| p.is_live).collect();
        let initial_idx = all_live
            .iter()
            .position(|p| p.pool_guid == target.pool_guid)
            .unwrap_or(0);
        crate::tui::run_tui(&all_live, initial_idx, interval_ms, style.color)?;
        return Ok(ExitClass::Ok);
    }
    #[cfg(not(feature = "tui"))]
    let _ = (plain, color);

    run_watch_plain_with_io(&target.admin_sock, &target.mon_sock, interval_ms, json, out)
}

/// `ferraid status [pool] [--all] [--scan-disks] [--plain] [--color ...] [--json]`
#[allow(clippy::too_many_arguments)]
pub fn cmd_status(
    pool: Option<&str>,
    all: bool,
    scan_disks: bool,
    plain: bool,
    color: ColorMode,
    scan_dir: Option<&Path>,
    run_dir: Option<&Path>,
    host_config_dirs: &[PathBuf],
) -> Result<CommandOutcome> {
    ensure_scan_disks_root(scan_disks)?;
    let style = RenderStyle::resolve(color, plain);

    let resolved_run_dir = resolve_run_dir(run_dir);
    if all || (pool.is_none() && (scan_dir.is_some() || scan_disks)) {
        return cmd_pool_list(
            scan_dir,
            Some(&resolved_run_dir),
            host_config_dirs,
            scan_disks,
            style,
        );
    }

    let target = if scan_disks || scan_dir.is_some() {
        let pools = discover_all_pools(&resolved_run_dir, host_config_dirs, scan_dir, scan_disks)?;
        match_pool_in_list(&pools, pool, true)?.clone()
    } else {
        let locals = discover_local_pools(&resolved_run_dir, host_config_dirs);
        if pool.is_none() && locals.len() != 1 {
            return render_pool_list(&locals, style);
        }
        match_pool_in_list(&locals, pool, true)?.clone()
    };
    if target.is_live {
        let (info, chosen_sock) = fetch_status(&target.admin_sock, &target.mon_sock)?;
        let (human, outcome) = render::format_status_styled(&info, &chosen_sock, style);
        return CommandOutcome::with_class(exit_class_for_status(outcome), Some(human), &info);
    }

    // Stopped local (or scanned foreign) pool view.
    let summary = build_pool_summary(&target);
    let exit_class = summary.exit_code;
    let human = if let Some(ref meta) = target.meta {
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
    } else {
        render::format_pools_table(std::slice::from_ref(&summary), style)
    };
    CommandOutcome::with_class(exit_class, Some(human), &summary)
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
    host_config_dirs: &[PathBuf],
) -> Result<CommandOutcome> {
    let run_dir = resolve_run_dir(run_dir);
    let target = resolve_live_pool(pool, true, &run_dir, host_config_dirs)?;

    if follow {
        let mut out = std::io::stdout();
        let mut err = std::io::stderr();
        let class = cmd_events_follow_with_polls(
            &target.admin_sock,
            &target.mon_sock,
            since,
            json,
            style,
            None,
            &mut out,
            &mut err,
        )?;
        return Ok(CommandOutcome::AlreadyEmitted(class));
    }

    let reply =
        IpcClient::read_only(&target.admin_sock, &target.mon_sock).events(since, limit, None)?;
    let mut human = String::new();
    if reply.events.is_empty() {
        let _ = writeln!(human, "(no events; latest seq #{})", reply.latest_seq);
    } else {
        for ev in &reply.events {
            let _ = writeln!(human, "{}", render::format_event_line(ev, None, style));
        }
    }
    CommandOutcome::ok(
        human,
        &serde_json::json!({
            "latest_seq": reply.latest_seq,
            "events": reply.events,
        }),
    )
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
) -> Result<ExitClass> {
    let client = IpcClient::connect_read_only(admin_sock, mon_sock)?;
    let mut cursor = EventCursor::new(since);
    let mut polls: usize = 0;

    loop {
        if let Some(max) = max_polls
            && polls >= max
        {
            break;
        }
        let reply = match client.events(cursor.seq(), None, Some(15_000)) {
            Ok(r) => r,
            Err(e) if e.is_closed(polls > 0) => break,
            Err(e) => return Err(e.into()),
        };
        polls += 1;

        let step = cursor.advance(&reply);
        if step.boot_changed {
            continue;
        }

        if step.missed > 0 && !json {
            writeln!(
                err,
                "warning: missed {} event(s) (event ring wrapped)",
                step.missed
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
    }
    Ok(ExitClass::Ok)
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
    host_config_dirs: &[PathBuf],
) -> Result<CommandOutcome> {
    let run_dir = resolve_run_dir(run_dir);
    let target = resolve_live_pool(pool, true, &run_dir, host_config_dirs)?;

    IpcClient::new(&target.admin_sock).scrub(verify_only)?;

    let op_word = if verify_only { "verify" } else { "scrub" };
    if no_wait {
        let human = format!(
            "{op_word} started on pool '{}'\n\
             poll `ferraid status {}` for progress and the outcome\n",
            target.pool_name, target.pool_name
        );
        return CommandOutcome::ok(
            human,
            &serde_json::json!({
                "pool": target.pool_name,
                "array_guid": target.pool_guid.to_hex(),
                "job": op_word,
                "waited": false,
            }),
        );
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
    if let JobTerminalState::Failed { ref message } = completed.terminal {
        return Err(CliExitError::error(format!("{op_word} failed: {message}")).into());
    }
    let exit_class = classify_completed_job(&completed);
    match &completed.outcome {
        JobOutcome::Verify { report } => {
            let mut human = String::new();
            let _ = writeln!(human, "{}", job_heading("verify", &completed.terminal));
            let _ = writeln!(human, "  checked:    {} granules", report.progress.total);
            let _ = writeln!(human, "  clean:      {}", report.clean_granules);
            let _ = writeln!(human, "  mismatches: {}", report.mismatched_granules);
            let _ = writeln!(
                human,
                "  took:       {}",
                human_duration_ms(completed.duration_ms)
            );
            CommandOutcome::with_class(
                exit_class,
                Some(human),
                &serde_json::json!({
                    "pool": target.pool_name,
                    "array_guid": target.pool_guid.to_hex(),
                    "job": "verify",
                    "waited": true,
                    "terminal": completed.terminal,
                    "checked_granules": report.progress.total,
                    "clean_granules": report.clean_granules,
                    "mismatched_granules": report.mismatched_granules,
                    "aborted": report.aborted,
                    "duration_ms": completed.duration_ms,
                }),
            )
        }
        JobOutcome::Scrub { report } => {
            let mut human = String::new();
            let _ = writeln!(human, "{}", job_heading("scrub", &completed.terminal));
            let _ = writeln!(human, "  checked:   {} granules", report.progress.total);
            let _ = writeln!(human, "  clean:     {}", report.clean);
            let _ = writeln!(human, "  repaired:  {} parity", report.repaired_parity);
            render::write_scrub_repairs(&mut human, "  ", report);
            let _ = writeln!(
                human,
                "  took:      {}",
                human_duration_ms(completed.duration_ms)
            );
            CommandOutcome::with_class(
                exit_class,
                Some(human),
                &serde_json::json!({
                    "pool": target.pool_name,
                    "array_guid": target.pool_guid.to_hex(),
                    "job": "scrub",
                    "waited": true,
                    "terminal": completed.terminal,
                    "checked_granules": report.progress.total,
                    "clean_granules": report.clean,
                    "repaired_parity": report.repaired_parity,
                    "aborted": report.aborted,
                    "duration_ms": completed.duration_ms,
                }),
            )
        }
        other => bail!(
            "unexpected job outcome for {} (got {})",
            op_kind.name(),
            completed_outcome_name(other)
        ),
    }
}

const fn completed_outcome_name(outcome: &JobOutcome) -> &'static str {
    match outcome {
        JobOutcome::Rebuild { .. } => "rebuild",
        JobOutcome::Scrub { .. } => "scrub",
        JobOutcome::Verify { .. } => "verify",
        JobOutcome::Recovery { .. } => "recovery",
        JobOutcome::IdleClear { .. } => "idle_clear",
    }
}

#[allow(clippy::too_many_arguments)]
pub fn cmd_job_control(
    pool: &str,
    op: OpKind,
    action: JobAction,
    style: RenderStyle,
    run_dir: Option<&Path>,
    host_config_dirs: &[PathBuf],
) -> Result<CommandOutcome> {
    let run_dir = resolve_run_dir(run_dir);
    let target = resolve_live_pool(Some(pool), false, &run_dir, host_config_dirs)?;
    IpcClient::new(&target.admin_sock).job_control(op, action)?;
    let action_word = action.to_string();
    let human = format!(
        "{action_word} {} on pool '{}': {}",
        op.name(),
        target.pool_name,
        style.green("ok")
    );
    CommandOutcome::ok(
        human,
        &serde_json::json!({
            "pool": target.pool_name,
            "array_guid": target.pool_guid.to_hex(),
            "job": op.name(),
            "action": action_word,
        }),
    )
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
    let interval = poll_interval();
    let mut reporter =
        emit_progress.then(|| ProgressReporter::with_style(op_kind.name(), granule_size, style));
    let completed = loop {
        std::thread::sleep(interval);
        let info = match fetch_status_watch(admin_sock, mon_sock) {
            Ok(i) => i,
            Err(e) => {
                if let Some(rep) = reporter.as_mut() {
                    rep.finish();
                }
                return Err(e);
            }
        };
        if let Some(op) = info.status.op(op_kind) {
            if let Some(rep) = reporter.as_mut() {
                rep.update(op.progress());
            }
            continue;
        }
        if let Some(rep) = reporter.as_mut() {
            rep.finish();
        }
        match info.status.last_job(op_kind).cloned() {
            Some(last) => break last,
            None => bail!(
                "{} ended without a summary (see the daemon log)",
                op_kind.name()
            ),
        }
    };
    Ok((completed, granule_size))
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
/// `admin.sock`. Returns `Ok(None)` when executed, or `Ok(Some(outcome))` on
/// `--dry-run` (so `main.rs` emits the plan wrapped in `CliJsonEnvelope`).
pub fn execute_online_plan(
    socket: &Path,
    action: PlanAction,
    confirm: ConfirmFlags,
    args: PlanConfirmArgs,
) -> Result<Option<CommandOutcome>> {
    let client = IpcClient::new(socket);
    let plan = client.preview_plan(action.clone())?;

    if let PlanConfirmOutcome::DryRun(outcome) = confirm_action_plan(&plan, &confirm, args)? {
        return Ok(Some(outcome));
    }

    client.execute(action, plan.target_fingerprint, plan.config_seqno, confirm)?;
    Ok(None)
}

fn finish_online_rebuild(
    target: &KnownPool,
    disk: &str,
    new_dev: Option<&Path>,
    no_wait: bool,
    plan_args: PlanConfirmArgs,
) -> Result<CommandOutcome> {
    let mut payload = serde_json::json!({
        "pool": target.pool_name,
        "array_guid": target.pool_guid.to_hex(),
        "disk": disk,
        "job": "rebuild",
        "waited": !no_wait,
    });
    if let Some(dev) = new_dev {
        payload["new_dev"] = serde_json::json!(dev.display().to_string());
    }
    let mut human = String::new();
    match new_dev {
        Some(dev) => {
            let _ = writeln!(
                human,
                "rebuild of {disk} onto {} started in pool '{}'",
                dev.display(),
                target.pool_name
            );
        }
        None => {
            let _ = writeln!(
                human,
                "full rebuild of {disk} onto its recorded device started in pool '{}'",
                target.pool_name
            );
        }
    }
    if no_wait {
        let _ = writeln!(
            human,
            "poll `ferraid status {}` for progress and the outcome",
            target.pool_name
        );
        return CommandOutcome::ok(human, &payload);
    }
    if !plan_args.json {
        println!(
            "watching progress (Ctrl-C detaches; the rebuild keeps running in the worker -- \
             re-check with `ferraid status {}`)",
            target.pool_name
        );
    }
    let (completed, granule_size) = poll_socket_job(
        &target.admin_sock,
        &target.mon_sock,
        OpKind::Rebuild,
        plan_args.style,
        !plan_args.json,
    )?;
    let JobOutcome::Rebuild {
        disk: rebuilt_disk,
        dev_path,
        report,
    } = &completed.outcome
    else {
        bail!(
            "unexpected job outcome for rebuild (got {})",
            completed_outcome_name(&completed.outcome)
        );
    };
    let bytes = completed.bytes_rebuilt(granule_size).unwrap_or(0);
    if let JobTerminalState::Failed { ref message } = completed.terminal {
        return Err(CliExitError::error(format!("rebuild failed: {message}")).into());
    }
    let exit_class = classify_completed_job(&completed);
    let _ = writeln!(human, "{}", job_heading("rebuild", &completed.terminal));
    let _ = writeln!(human, "  member:    {rebuilt_disk} (now on {dev_path})");
    let _ = writeln!(
        human,
        "  rebuilt:   {} granules, {}",
        report.progress.cursor,
        human_bytes(bytes)
    );
    if report.read_errors > 0 {
        let _ = writeln!(
            human,
            "  errors:    {} read error(s) on survivors during the rebuild \
             (reconstructed around; check `ferraid status` for per-disk counts)",
            report.read_errors
        );
    }
    let _ = writeln!(
        human,
        "  took:      {} ({})",
        human_duration_ms(completed.duration_ms),
        human_rate(bytes, completed.duration_ms)
    );
    payload["terminal"] = serde_json::to_value(&completed.terminal)?;
    payload["rebuild"] = rebuild_summary_json(&completed, granule_size);
    CommandOutcome::with_class(exit_class, Some(human), &payload)
}

pub fn cmd_disk_fail(
    pool: &str,
    disk: &str,
    plan_args: PlanConfirmArgs,
    run_dir: Option<&Path>,
    host_config_dirs: &[PathBuf],
) -> Result<CommandOutcome> {
    let run_dir = resolve_run_dir(run_dir);
    let target = resolve_live_pool(Some(pool), false, &run_dir, host_config_dirs)?;
    if let Some(dry_run) = execute_online_plan(
        &target.admin_sock,
        PlanAction::DiskFail {
            disk: disk.to_string(),
        },
        ConfirmFlags::default(),
        plan_args,
    )? {
        return Ok(dry_run);
    }
    let human = format!(
        "disk {disk} marked failed in pool '{}'\n  \
         the array is now degraded -- run `ferraid disk replace` or `ferraid disk reattach` to restore redundancy\n",
        target.pool_name
    );
    CommandOutcome::ok(
        human,
        &serde_json::json!({
            "pool": target.pool_name,
            "array_guid": target.pool_guid.to_hex(),
            "disk": disk,
        }),
    )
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
    host_config_dirs: &[PathBuf],
) -> Result<CommandOutcome> {
    let run_dir = resolve_run_dir(run_dir);
    let target = resolve_live_pool(Some(pool), false, &run_dir, host_config_dirs)?;
    let confirm = ConfirmFlags {
        force,
        ..Default::default()
    };
    if let Some(dry_run) = execute_online_plan(
        &target.admin_sock,
        PlanAction::DiskReplace {
            disk: old.to_string(),
            new_dev: new_dev.display().to_string(),
        },
        confirm,
        plan_args,
    )? {
        return Ok(dry_run);
    }
    finish_online_rebuild(&target, old, Some(new_dev), no_wait, plan_args)
}

pub fn cmd_disk_reattach(
    pool: &str,
    disk: &str,
    no_wait: bool,
    plan_args: PlanConfirmArgs,
    run_dir: Option<&Path>,
    host_config_dirs: &[PathBuf],
) -> Result<CommandOutcome> {
    let run_dir = resolve_run_dir(run_dir);
    let target = resolve_live_pool(Some(pool), false, &run_dir, host_config_dirs)?;
    if let Some(dry_run) = execute_online_plan(
        &target.admin_sock,
        PlanAction::DiskReattach {
            disk: disk.to_string(),
        },
        ConfirmFlags::default(),
        plan_args,
    )? {
        return Ok(dry_run);
    }
    finish_online_rebuild(&target, disk, None, no_wait, plan_args)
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
    host_config_dirs: &[PathBuf],
    by_ferraid_dir: Option<&Path>,
    json: bool,
    style: RenderStyle,
) -> Result<CommandOutcome> {
    let outcome = down_pool(
        pool,
        force,
        timeout_secs,
        run_dir,
        host_config_dirs,
        by_ferraid_dir,
        |phase, detail| {
            if !json {
                println!("  [{phase}] {detail}");
            }
        },
    )?;

    match outcome {
        DownOutcome::ForceCleanedQuiesced {
            pool_name,
            deleted_quiesced_vdevs,
        } => CommandOutcome::ok(
            format!(
                "pool '{pool_name}': force-cleaned {deleted_quiesced_vdevs} orphaned quiesced ublk device(s)"
            ),
            &serde_json::json!({
                "pool": pool_name,
                "deleted_quiesced_vdevs": deleted_quiesced_vdevs,
            }),
        ),
        DownOutcome::Stopped { pool_name } => CommandOutcome::ok(
            format!("pool '{pool_name}' stopped"),
            &serde_json::json!({ "pool": pool_name }),
        ),
        DownOutcome::MountedVdevs(MountedVdevsRefusal { pool_name, vdevs }) => {
            let message = if json {
                format!("pool '{pool_name}' has mounted volumes")
            } else {
                render::format_mounted_vdevs_refusal(&pool_name, &vdevs, style)
                    .trim_end()
                    .to_string()
            };
            Err(
                CliExitError::conflict(message, Some(ConflictReason::MountedVdevs { vdevs }))
                    .into(),
            )
        }
    }
}

/// Helper kept for tests: render all discovered offline pools into a string.
#[cfg(test)]
pub(crate) fn render_status_offline_for_test(
    scan_dir: Option<std::path::PathBuf>,
    run_dir: Option<std::path::PathBuf>,
    host_config_dirs: &[PathBuf],
) -> Result<String> {
    let rdir = resolve_run_dir(run_dir.as_deref());
    let pools = discover_all_pools(&rdir, host_config_dirs, scan_dir.as_deref(), true)?;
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
    use crate::test_support::{
        MockUdsPool, make_disk, sample_status_info, sample_status_with_metrics, short_tempdir,
        tempdir, with_recent_jobs, write_test_runtime_meta,
    };
    use ferraid_control::admin::pool_create::{
        CreateOptions, DataInitMode, format_pool_with_options,
    };
    use ferraid_control::control::ipc::EventsReply;
    use ferraid_proto::rpc::{RpcRequest, RpcResponse};
    use std::sync::{Arc, Mutex};

    #[test]
    fn offline_status_shows_foreign_gpt_and_local_external_warning() {
        let dir = tempdir();
        let scan_dir = dir.path().join("devs");
        let orig_host = dir.path().join("orig_host");
        let local_host = dir.path().join("local_host");
        let run_dir = dir.path().join("run");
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
                config_placement: ConfigPlacement::All,
                data_init: DataInitMode::Fresh,
                host_config_dirs: vec![orig_host],
                ..Default::default()
            },
        )
        .unwrap();

        let off_d0 = dir.path().join("off_d0.img");
        let off_p0 = dir.path().join("off_p0.img");
        make_disk(&off_d0, 20 << 20);
        make_disk(&off_p0, 20 << 20);
        format_pool_with_options(
            "local_off",
            std::slice::from_ref(&off_d0),
            std::slice::from_ref(&off_p0),
            4096,
            64 << 10,
            &CreateOptions {
                config_placement: ConfigPlacement::Host,
                data_init: DataInitMode::Fresh,
                host_config_dirs: vec![local_host.clone()],
                ..Default::default()
            },
        )
        .unwrap();

        let text = render_status_offline_for_test(
            Some(scan_dir),
            Some(run_dir),
            std::slice::from_ref(&local_host),
        )
        .unwrap();
        assert!(text.contains("pool foreign_pm"), "got:\n{text}");
        assert!(
            text.contains("placement: all   locality: FOREIGN (not imported)"),
            "got:\n{text}"
        );
        assert!(
            text.contains("ferraid pool import foreign_pm"),
            "got:\n{text}"
        );
        assert!(text.contains("pool local_off"), "got:\n{text}");
        assert!(
            text.contains("placement: host   locality: local"),
            "got:\n{text}"
        );
        assert!(text.contains("SingleConfigCopy"), "got:\n{text}");
        assert!(text.contains("epoch=0"), "got:\n{text}");
    }

    #[test]
    fn status_json_and_down_mounted_vdevs_exit_codes_0_2_3() {
        use ferraid_core::meta::Guid;
        use ferraid_proto::rpc::{ConflictReason, VdevMount};
        use std::sync::{Arc, Mutex};

        let run_dir_guard = short_tempdir();
        let run_dir = run_dir_guard.path().to_path_buf();
        let dir = tempdir();
        let var_dir = dir.path().join("var");
        std::fs::create_dir_all(&var_dir).unwrap();

        let guid = Guid([0x77; 16]);
        let (sock, _) = write_test_runtime_meta(&run_dir, guid, "mockpool");

        let state_slot = Arc::new(Mutex::new(ArrayState::Healthy));
        let state_bg = Arc::clone(&state_slot);
        let server = ipc::serve_fn(&sock, move |req| match req {
            RpcRequest::Ping => RpcResponse::Pong,
            RpcRequest::Status => {
                let mut info = sample_status_info("mockpool", guid);
                info.status.state = *state_bg.lock().unwrap();
                RpcResponse::Status(info)
            }
            RpcRequest::Stop { force: false, .. } => {
                RpcResponse::Conflict(ConflictReason::MountedVdevs {
                    vdevs: vec![(
                        "data-0".into(),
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
        let out0 = cmd_status(
            None,
            false,
            false,
            true,
            ColorMode::Never,
            None,
            Some(&run_dir),
            std::slice::from_ref(&var_dir),
        )
        .unwrap();
        assert_eq!(out0.exit_code(), 0);

        // 2. Degraded -> exit 2 (using >=4-char GUID prefix + --json).
        *state_slot.lock().unwrap() = ArrayState::Degraded;
        let out2 = cmd_status(
            Some("7777"),
            false,
            false,
            true,
            ColorMode::Never,
            None,
            Some(&run_dir),
            std::slice::from_ref(&var_dir),
        )
        .unwrap();
        assert_eq!(out2.exit_code(), 2);

        // 3. Mounted vdev on `down` without `--force` -> exit 3 (`CliExitError::conflict`).
        let down_err = cmd_down(
            "mockpool",
            false,
            30,
            Some(&run_dir),
            std::slice::from_ref(&var_dir),
            None,
            true,
            RenderStyle::PLAIN,
        )
        .unwrap_err();
        assert_eq!(
            ferraid_control::control::pool_service::classify_error_exit(&down_err),
            3
        );

        server.shutdown().unwrap();
    }

    #[test]
    fn online_disk_fail_replace_reattach_json_execution() {
        use ferraid_core::meta::Guid;
        use ferraid_proto::rpc::ActionPlan;

        let run_dir_guard = short_tempdir();
        let run_dir = run_dir_guard.path().to_path_buf();
        let dir = tempdir();
        let var_dir = dir.path().join("var");
        std::fs::create_dir_all(&var_dir).unwrap();

        let guid = Guid([0x88; 16]);
        let (sock, _) = write_test_runtime_meta(&run_dir, guid, "jsonpool");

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
            cmd_disk_fail(
                "jsonpool",
                "data-0",
                json_yes,
                Some(&run_dir),
                std::slice::from_ref(&var_dir)
            )
            .unwrap()
            .exit_code(),
            ExitClass::Ok.code()
        );
        assert_eq!(
            cmd_disk_replace(
                "jsonpool",
                "data-0",
                Path::new("/dev/null"),
                true,
                false,
                json_yes,
                Some(&run_dir),
                std::slice::from_ref(&var_dir),
            )
            .unwrap()
            .exit_code(),
            ExitClass::Ok.code()
        );
        assert_eq!(
            cmd_disk_reattach(
                "jsonpool",
                "data-0",
                true,
                json_yes,
                Some(&run_dir),
                std::slice::from_ref(&var_dir),
            )
            .unwrap()
            .exit_code(),
            ExitClass::Ok.code()
        );

        assert_eq!(
            cmd_scrub(
                Some("jsonpool"),
                false,
                true,
                true,
                RenderStyle::PLAIN,
                Some(&run_dir),
                std::slice::from_ref(&var_dir),
            )
            .unwrap()
            .exit_code(),
            ExitClass::Ok.code()
        );
        assert_eq!(
            cmd_scrub(
                Some("jsonpool"),
                true,
                true,
                true,
                RenderStyle::PLAIN,
                Some(&run_dir),
                std::slice::from_ref(&var_dir),
            )
            .unwrap()
            .exit_code(),
            ExitClass::Ok.code()
        );
        assert_eq!(
            cmd_job_control(
                "jsonpool",
                OpKind::Scrub,
                JobAction::Cancel,
                RenderStyle::PLAIN,
                Some(&run_dir),
                std::slice::from_ref(&var_dir),
            )
            .unwrap()
            .exit_code(),
            ExitClass::Ok.code()
        );

        server.shutdown().unwrap();
    }

    #[test]
    fn verify_json_wait_mode_preserves_exit_attention_on_mismatches() {
        use ferraid_core::array::{OpUnit, Progress, VerifyReport};
        use ferraid_core::meta::Guid;
        use ferraid_proto::status::{CompletedJob, JobOutcome, JobTerminalState};

        let run_dir_guard = short_tempdir();
        let run_dir = run_dir_guard.path().to_path_buf();
        let dir = tempdir();
        let var_dir = dir.path().join("var");
        std::fs::create_dir_all(&var_dir).unwrap();

        let guid = Guid([0x99; 16]);
        let (sock, _) = write_test_runtime_meta(&run_dir, guid, "vpool");

        let server = ipc::serve_fn(&sock, move |req| match req {
            RpcRequest::Ping => RpcResponse::Pong,
            RpcRequest::Scrub { verify_only: true } => RpcResponse::Accepted {
                job: Some(OpKind::Verify),
            },
            RpcRequest::Status => RpcResponse::Status(with_recent_jobs(
                sample_status_info("vpool", guid),
                vec![CompletedJob {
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
                    terminal: JobTerminalState::Succeeded,
                    duration_ms: 42,
                    finished_at_unix_ms: 0,
                }],
            )),
            _ => RpcResponse::Ok,
        })
        .unwrap();

        let outcome = cmd_scrub(
            Some("vpool"),
            true,
            false,
            true,
            RenderStyle::PLAIN,
            Some(&run_dir),
            std::slice::from_ref(&var_dir),
        )
        .unwrap();
        assert_eq!(outcome.exit_code(), ExitClass::Attention.code());

        server.shutdown().unwrap();
    }

    #[test]
    fn stopped_local_pool_exit_codes_and_scan_disks_root_gate() {
        use ferraid_core::meta::{
            ARRAY_META_FORMAT_VERSION, ArrayMeta, DEFAULT_IO_ALIGN, Guid, MemberMeta, PoolGuid,
            PoolName,
        };
        use std::collections::BTreeMap;

        // Root gating on `--scan-disks`.
        let non_root_err = ensure_scan_disks_root_with_flag(true, false).unwrap_err();
        assert!(format!("{non_root_err:#}").contains("--scan-disks requires root privileges"));
        assert!(ensure_scan_disks_root_with_flag(true, true).is_ok());
        assert!(ensure_scan_disks_root_with_flag(false, false).is_ok());

        let base_meta =
            |placement: ConfigPlacement, d0_st: MemberState, p0_st: MemberState| ArrayMeta {
                format_version: ARRAY_META_FORMAT_VERSION,
                config_placement: placement,
                array_guid: PoolGuid::try_from(Guid([0x33; 16])).unwrap(),
                array_name: PoolName::new("tank").unwrap(),
                granule_size: 4096,
                region_size: 65536,
                io_align: DEFAULT_IO_ALIGN,
                expected_host_replicas: 0,
                members: vec![
                    MemberMeta::new_data(
                        ferraid_core::meta::PayloadPartUuid::try_from(Guid([1; 16])).unwrap(),
                        ferraid_core::parity::DataSlot::new(0).unwrap(),
                        d0_st,
                        1 << 20,
                        (placement == ConfigPlacement::All).then(|| {
                            ferraid_core::meta::MetaPartUuid::try_from(Guid([11; 16])).unwrap()
                        }),
                    ),
                    MemberMeta::new_parity(
                        ferraid_core::meta::PayloadPartUuid::try_from(Guid([2; 16])).unwrap(),
                        ferraid_core::parity::ParityKind::P,
                        p0_st,
                        1 << 20,
                        0,
                        (placement != ConfigPlacement::Host).then(|| {
                            ferraid_core::meta::MetaPartUuid::try_from(Guid([22; 16])).unwrap()
                        }),
                        None,
                    ),
                ],
                lineage: Vec::new(),
            };

        let make_kp =
            |meta: Option<ArrayMeta>, warn: Option<&str>, rebuild_pending: bool| KnownPool {
                pool_guid: Guid([0x33; 16]),
                pool_name: "tank".into(),
                is_live: false,
                runtime_meta: None,
                admin_sock: PathBuf::from("/run/ferraid/pools/33/admin.sock"),
                mon_sock: PathBuf::from("/run/ferraid/pools/33/mon.sock"),
                meta,
                config_seqno: 1,
                config_epoch: 0,
                locality: PoolLocality::Local,
                member_paths: BTreeMap::new(),
                config_replica_count: 0,
                config_redundancy_warning: warn.map(str::to_string),
                rebuild_pending,
            };

        // 1. Unreadable metadata -> ExitClass::Attention, Fail, "unreadable".
        let summary = build_pool_summary(&make_kp(None, None, false));
        assert_eq!(summary.exit_code, ExitClass::Attention);
        assert_eq!(summary.health_kind, PoolHealthBadge::Fail);
        assert_eq!(summary.health, "unreadable");

        // 2. Single failed member (failed <= parity) -> ExitClass::Attention, Warn, degraded.
        let summary = build_pool_summary(&make_kp(
            Some(base_meta(
                ConfigPlacement::All,
                MemberState::Failed,
                MemberState::Ok,
            )),
            None,
            false,
        ));
        assert_eq!(summary.exit_code, ExitClass::Attention);
        assert_eq!(summary.health_kind, PoolHealthBadge::Warn);
        assert_eq!(summary.health, "degraded (1 failed)");
        assert_eq!(summary.note, "ferraid up tank --allow-degraded");

        // 3. Two failed members (failed > parity) -> ExitClass::Attention, Fail, degraded.
        let summary = build_pool_summary(&make_kp(
            Some(base_meta(
                ConfigPlacement::All,
                MemberState::Failed,
                MemberState::Failed,
            )),
            None,
            false,
        ));
        assert_eq!(summary.exit_code, ExitClass::Attention);
        assert_eq!(summary.health_kind, PoolHealthBadge::Fail);
        assert_eq!(summary.health, "degraded (2 failed)");
        assert_eq!(summary.note, "ferraid up tank --allow-degraded");

        // 4. Pending replacement (failed member + rebuild.state) -> ExitClass::Attention, Warn, "rebuild pending".
        let m_repl = base_meta(ConfigPlacement::All, MemberState::Failed, MemberState::Ok);
        let summary = build_pool_summary(&make_kp(Some(m_repl), None, true));
        assert_eq!(summary.exit_code, ExitClass::Attention);
        assert_eq!(summary.health_kind, PoolHealthBadge::Warn);
        assert_eq!(summary.health, "rebuild pending");

        // 5. Host placement with config redundancy warning -> ExitClass::Attention, Warn, "stopped (warn)".
        let summary = build_pool_summary(&make_kp(
            Some(base_meta(
                ConfigPlacement::Host,
                MemberState::Ok,
                MemberState::Ok,
            )),
            Some("SingleConfigCopy"),
            false,
        ));
        assert_eq!(summary.exit_code, ExitClass::Attention);
        assert_eq!(summary.health_kind, PoolHealthBadge::Warn);
        assert_eq!(summary.health, "stopped (warn)");

        // 6. Clean stopped local pool -> ExitClass::Ok, Ok, "clean".
        let summary = build_pool_summary(&make_kp(
            Some(base_meta(
                ConfigPlacement::All,
                MemberState::Ok,
                MemberState::Ok,
            )),
            None,
            false,
        ));
        assert_eq!(summary.exit_code, ExitClass::Ok);
        assert_eq!(summary.health_kind, PoolHealthBadge::Ok);
        assert_eq!(summary.health, "clean");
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

    #[test]
    fn cmd_events_oneshot_plain_empty_nonempty_and_json() {
        use ferraid_core::meta::Guid;
        use std::sync::{Arc, Mutex};

        let run_dir = short_tempdir();
        let host_dir = tempdir();
        let guid = Guid([0x12; 16]);
        let (_, mon_sock) = write_test_runtime_meta(run_dir.path(), guid, "evpool");

        let state = Arc::new(Mutex::new((
            Vec::<ferraid_proto::rpc::ArrayEvent>::new(),
            5u64,
            Vec::<RpcRequest>::new(),
        )));
        let state_bg = Arc::clone(&state);
        let server = ipc::serve_fn(&mon_sock, move |req| match req {
            RpcRequest::Ping => RpcResponse::Pong,
            RpcRequest::Events {
                since_seq,
                limit,
                wait_ms,
            } => {
                let mut guard = state_bg.lock().unwrap();
                guard.2.push(RpcRequest::Events {
                    since_seq,
                    limit,
                    wait_ms,
                });
                let mut events: Vec<_> = match since_seq {
                    Some(s) => guard.0.iter().filter(|e| e.seq > s).cloned().collect(),
                    None => guard.0.clone(),
                };
                if let Some(lim) = limit
                    && events.len() > lim
                {
                    events.truncate(lim);
                }
                RpcResponse::Events {
                    events,
                    latest_seq: guard.1,
                    missed: 0,
                    boot_id: 1,
                }
            }
            _ => RpcResponse::Ok,
        })
        .unwrap();

        // 1. Plain mode with empty events.
        let outcome = cmd_events(
            Some("evpool"),
            false,
            None,
            None,
            false,
            RenderStyle::PLAIN,
            Some(run_dir.path()),
            &[host_dir.path().to_path_buf()],
        )
        .unwrap();
        let mut out = Vec::new();
        assert_eq!(
            crate::output::emit_outcome(&outcome, false, &mut out).unwrap(),
            ExitClass::Ok.code()
        );
        let out_s = String::from_utf8(out).unwrap();
        assert_eq!(out_s.trim(), "(no events; latest seq #5)");

        // 2. Plain mode with non-empty events + explicit since/limit.
        {
            let mut guard = state.lock().unwrap();
            guard.0 = vec![
                sample_event(6, 1, OpKind::Scrub),
                sample_event(7, 1, OpKind::Verify),
            ];
            guard.1 = 7;
        }
        let outcome = cmd_events(
            Some("evpool"),
            false,
            Some(5),
            Some(10),
            false,
            RenderStyle::PLAIN,
            Some(run_dir.path()),
            &[host_dir.path().to_path_buf()],
        )
        .unwrap();
        let mut out = Vec::new();
        assert_eq!(
            crate::output::emit_outcome(&outcome, false, &mut out).unwrap(),
            ExitClass::Ok.code()
        );
        let out_s = String::from_utf8(out).unwrap();
        assert!(
            out_s.contains("#6") && out_s.contains("#7"),
            "got:\n{out_s}"
        );
        assert!(
            out_s.contains("scrub") && out_s.contains("verify"),
            "got:\n{out_s}"
        );
        let reqs = std::mem::take(&mut state.lock().unwrap().2);
        assert!(matches!(
            reqs.last(),
            Some(RpcRequest::Events {
                since_seq: Some(5),
                limit: Some(10),
                wait_ms: None,
            })
        ));

        // 3. JSON mode one-shot emits nested CliJsonEnvelope.
        let outcome = cmd_events(
            Some("evpool"),
            false,
            Some(5),
            Some(2),
            true,
            RenderStyle::PLAIN,
            Some(run_dir.path()),
            &[host_dir.path().to_path_buf()],
        )
        .unwrap();
        let mut out = Vec::new();
        assert_eq!(
            crate::output::emit_outcome(&outcome, true, &mut out).unwrap(),
            ExitClass::Ok.code()
        );
        let env: serde_json::Value = serde_json::from_slice(&out).unwrap();
        assert_eq!(env["status"], "ok");
        assert_eq!(env["exit_code"], 0);
        assert_eq!(env["data"]["latest_seq"], 7);
        assert_eq!(env["data"]["events"].as_array().unwrap().len(), 2);

        server.shutdown().unwrap();
    }

    #[test]
    fn cmd_events_follow_long_poll_plain_json_boot_reset_and_eof() {
        use ferraid_core::meta::Guid;
        use ferraid_proto::rpc::ArrayEvent;

        let run_dir = short_tempdir();
        let host_dir = tempdir();
        let guid = Guid([0x23; 16]);
        let mock = MockUdsPool::start(run_dir.path(), guid, "evfollow");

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
        assert_eq!(code, ExitClass::Ok);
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
        let code = cmd_events_follow_with_polls(
            &mock.admin_sock,
            &mock.mon_sock,
            Some(9),
            true,
            RenderStyle::PLAIN,
            None,
            &mut out,
            &mut err,
        )
        .unwrap();
        assert_eq!(code, ExitClass::Ok);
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
                Some(run_dir.path()),
                &[host_dir.path().to_path_buf()],
            )
            .unwrap()
            .exit_code(),
            ExitClass::Ok.code()
        );
    }

    #[test]
    fn run_watch_plain_and_cmd_top_plain_poll_telemetry_and_json() {
        use ferraid_core::meta::Guid;

        let run_dir = short_tempdir();
        let host_dir = tempdir();
        let guid = Guid([0x34; 16]);
        let mock = MockUdsPool::start(run_dir.path(), guid, "watchpool");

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
        assert_eq!(code, ExitClass::Ok);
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

        // 2. JSON mode emits NDJSON `WatchSample` snapshots with sampled `array_totals`.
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
        assert_eq!(code, ExitClass::Ok);
        let out_s = String::from_utf8(out).unwrap();
        let samples: Vec<WatchSample> = out_s
            .lines()
            .map(|l| serde_json::from_str(l).unwrap())
            .collect();
        assert_eq!(samples.len(), 2);
        assert_eq!(samples[0].info.status.dirty_regions, 2);
        assert_eq!(samples[1].info.status.dirty_regions, 5);
        assert_eq!(samples[1].array_totals.guest_read_bps, 16 << 20);
        assert_eq!(samples[1].array_totals.guest_write_bps, 8 << 20);
        assert_eq!(samples[1].array_totals.write_amp_x100, Some(200));
        assert_eq!(samples[1].disk_rates.len(), 2);
        assert_eq!(samples[1].vdev_rates.len(), 1);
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
                Some(run_dir.path()),
                &[host_dir.path().to_path_buf()],
                &mut out,
            )
            .unwrap(),
            ExitClass::Ok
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
                Some(run_dir.path()),
                &[host_dir.path().to_path_buf()],
                &mut out,
            )
            .unwrap(),
            ExitClass::Ok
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
            ExitClass::Ok
        );

        mock.script_statuses([s1], true);
        assert_eq!(
            cmd_top(
                Some("watchpool"),
                1_000,
                true,
                ColorMode::Never,
                true,
                Some(run_dir.path()),
                &[host_dir.path().to_path_buf()],
            )
            .unwrap(),
            ExitClass::Ok
        );
    }

    #[test]
    fn classify_completed_job_and_cancelled_failed_scrub_verify_rebuild() {
        use ferraid_core::array::{OpUnit, Progress, RebuildReport, ScrubReport, VerifyReport};
        use ferraid_core::disk_ref::DiskRef;
        use ferraid_core::meta::Guid;
        use ferraid_proto::rpc::ActionPlan;
        use ferraid_proto::status::{CompletedJob, JobOutcome, JobTerminalState};

        let mk_scrub = |terminal: JobTerminalState, aborted: bool| CompletedJob {
            outcome: JobOutcome::Scrub {
                report: ScrubReport {
                    progress: Progress {
                        kind: OpKind::Scrub,
                        unit: OpUnit::Granules,
                        cursor: 5,
                        total: 10,
                        done: !aborted && terminal.is_ok(),
                    },
                    clean: 5,
                    repaired_parity: 0,
                    repairs: Default::default(),
                    aborted,
                },
            },
            terminal,
            duration_ms: 10,
            finished_at_unix_ms: 0,
        };
        let mk_verify = |terminal: JobTerminalState, mismatches: u64, aborted: bool| CompletedJob {
            outcome: JobOutcome::Verify {
                report: VerifyReport {
                    progress: Progress {
                        kind: OpKind::Verify,
                        unit: OpUnit::Granules,
                        cursor: 5,
                        total: 10,
                        done: !aborted && terminal.is_ok(),
                    },
                    clean_granules: 5,
                    mismatched_granules: mismatches,
                    mismatches: Default::default(),
                    aborted,
                },
            },
            terminal,
            duration_ms: 12,
            finished_at_unix_ms: 0,
        };
        let mk_rebuild = |terminal: JobTerminalState, read_errors: u64| CompletedJob {
            outcome: JobOutcome::Rebuild {
                disk: "data-0".into(),
                dev_path: "/dev/null".into(),
                report: RebuildReport {
                    target: DiskRef::Data(0),
                    progress: Progress {
                        kind: OpKind::Rebuild,
                        unit: OpUnit::Granules,
                        cursor: 4,
                        total: 10,
                        done: terminal.is_ok(),
                    },
                    read_errors,
                },
            },
            terminal,
            duration_ms: 20,
            finished_at_unix_ms: 0,
        };

        // Direct classification matrix.
        assert_eq!(
            classify_completed_job(&mk_scrub(JobTerminalState::Succeeded, false)),
            ExitClass::Ok
        );
        assert_eq!(
            classify_completed_job(&mk_scrub(JobTerminalState::Cancelled, true)),
            ExitClass::Attention
        );
        assert_eq!(
            classify_completed_job(&mk_scrub(JobTerminalState::Interrupted, true)),
            ExitClass::Attention
        );
        assert_eq!(
            classify_completed_job(&mk_scrub(
                JobTerminalState::Failed {
                    message: "disk io error".into()
                },
                false
            )),
            ExitClass::Error
        );
        assert_eq!(
            classify_completed_job(&mk_verify(JobTerminalState::Succeeded, 1, false)),
            ExitClass::Attention
        );
        assert_eq!(
            classify_completed_job(&mk_rebuild(JobTerminalState::Succeeded, 2)),
            ExitClass::Attention
        );

        let run_dir = short_tempdir();
        let host_dir = tempdir();
        let guid = Guid([0x51; 16]);
        let (sock, _) = write_test_runtime_meta(run_dir.path(), guid, "jobpool");
        let recent_slot: Arc<Mutex<Option<CompletedJob>>> = Arc::new(Mutex::new(None));
        let recent_bg = Arc::clone(&recent_slot);

        let server = ipc::serve_fn(&sock, move |req| match req {
            RpcRequest::Ping => RpcResponse::Pong,
            RpcRequest::Scrub { verify_only } => RpcResponse::Accepted {
                job: Some(if verify_only {
                    OpKind::Verify
                } else {
                    OpKind::Scrub
                }),
            },
            RpcRequest::PreviewPlan { action } => RpcResponse::Plan(ActionPlan {
                summary: format!("plan for {action:?}"),
                config_seqno: 1,
                target_fingerprint: "fp".into(),
                impacts: Vec::new(),
                required_confirmations: ConfirmFlags::default(),
            }),
            RpcRequest::Execute { .. } => RpcResponse::Accepted {
                job: Some(OpKind::Rebuild),
            },
            RpcRequest::Status => {
                let jobs = recent_bg.lock().unwrap().clone().into_iter().collect();
                RpcResponse::Status(with_recent_jobs(sample_status_info("jobpool", guid), jobs))
            }
            _ => RpcResponse::Ok,
        })
        .unwrap();

        let check_cancelled =
            |job: CompletedJob,
             expected_heading: &str,
             run: &dyn Fn() -> Result<CommandOutcome>| {
                *recent_slot.lock().unwrap() = Some(job);
                let outcome = run().unwrap();
                assert_eq!(outcome.exit_code(), ExitClass::Attention.code());

                let mut human = Vec::new();
                assert_eq!(
                    crate::output::emit_outcome(&outcome, false, &mut human).unwrap(),
                    ExitClass::Attention.code()
                );
                let human_s = String::from_utf8(human).unwrap();
                assert!(
                    human_s.contains(expected_heading),
                    "expected {expected_heading:?} in:\n{human_s}"
                );

                let mut json = Vec::new();
                assert_eq!(
                    crate::output::emit_outcome(&outcome, true, &mut json).unwrap(),
                    ExitClass::Attention.code()
                );
                let env: serde_json::Value = serde_json::from_slice(&json).unwrap();
                assert_eq!(env["status"], "attention");
                assert_eq!(env["exit_code"], ExitClass::Attention.code());
                assert_eq!(env["data"]["terminal"]["state"], "cancelled");
            };

        let check_failed = |job: CompletedJob,
                            expected_heading: &str,
                            run: &dyn Fn() -> Result<CommandOutcome>| {
            *recent_slot.lock().unwrap() = Some(job);
            let err = run().unwrap_err();
            let mut out = Vec::new();
            let mut err_buf = Vec::new();
            let code = crate::output::emit_error(&err, true, &mut out, &mut err_buf);
            assert_eq!(code, ExitClass::Error.code());
            assert!(err_buf.is_empty());
            let env: serde_json::Value = serde_json::from_slice(&out).unwrap();
            assert_eq!(env["status"], "error");
            assert_eq!(env["exit_code"], ExitClass::Error.code());
            assert!(env.get("data").is_none());
            assert!(
                env["error"]["message"]
                    .as_str()
                    .is_some_and(|m| m.contains(expected_heading)),
                "expected {expected_heading:?} in error envelope: {env}"
            );
        };

        let json_yes = PlanConfirmArgs {
            dry_run: false,
            yes: true,
            json: true,
            style: RenderStyle::PLAIN,
        };
        let host_slice = [host_dir.path().to_path_buf()];

        check_cancelled(
            mk_scrub(JobTerminalState::Cancelled, true),
            "scrub cancelled:",
            &|| {
                cmd_scrub(
                    Some("jobpool"),
                    false,
                    false,
                    true,
                    RenderStyle::PLAIN,
                    Some(run_dir.path()),
                    &host_slice,
                )
            },
        );
        check_cancelled(
            mk_verify(JobTerminalState::Cancelled, 0, true),
            "verify cancelled:",
            &|| {
                cmd_scrub(
                    Some("jobpool"),
                    true,
                    false,
                    true,
                    RenderStyle::PLAIN,
                    Some(run_dir.path()),
                    &host_slice,
                )
            },
        );
        check_cancelled(
            mk_rebuild(JobTerminalState::Cancelled, 0),
            "rebuild cancelled:",
            &|| {
                cmd_disk_reattach(
                    "jobpool",
                    "data-0",
                    false,
                    json_yes,
                    Some(run_dir.path()),
                    &host_slice,
                )
            },
        );

        let failed = JobTerminalState::Failed {
            message: "boom".into(),
        };
        check_failed(
            mk_scrub(failed.clone(), false),
            "scrub failed: boom",
            &|| {
                cmd_scrub(
                    Some("jobpool"),
                    false,
                    false,
                    true,
                    RenderStyle::PLAIN,
                    Some(run_dir.path()),
                    &host_slice,
                )
            },
        );
        check_failed(
            mk_verify(failed.clone(), 0, false),
            "verify failed: boom",
            &|| {
                cmd_scrub(
                    Some("jobpool"),
                    true,
                    false,
                    true,
                    RenderStyle::PLAIN,
                    Some(run_dir.path()),
                    &host_slice,
                )
            },
        );
        check_failed(mk_rebuild(failed, 0), "rebuild failed: boom", &|| {
            cmd_disk_reattach(
                "jobpool",
                "data-0",
                false,
                json_yes,
                Some(run_dir.path()),
                &host_slice,
            )
        });

        server.shutdown().unwrap();
    }

    #[test]
    fn build_pool_summary_reports_unreachable_live_pool_on_rpc_error() {
        use ferraid_core::meta::Guid;
        use ferraid_proto::rpc::RpcErrorCode;
        use std::collections::BTreeMap;

        let run_dir = short_tempdir();
        let guid = Guid([0x62; 16]);
        let (admin_sock, mon_sock) = write_test_runtime_meta(run_dir.path(), guid, "unreach");

        let server = ipc::serve_fn(&mon_sock, |req| match req {
            RpcRequest::Ping => RpcResponse::Pong,
            RpcRequest::Status => RpcResponse::Error {
                code: RpcErrorCode::PermissionDenied,
                message: "permission denied".into(),
            },
            _ => RpcResponse::Ok,
        })
        .unwrap();

        let kp = KnownPool {
            pool_guid: guid,
            pool_name: "unreach".into(),
            is_live: true,
            runtime_meta: Some(ferraid_datapath::disk::pool_lock::RuntimeMeta {
                pool_guid: guid.to_hex(),
                pool_name: "unreach".into(),
                pid: 4242,
                boot_id: 1,
                protocol_version: ferraid_proto::rpc::PROTOCOL_VERSION,
                started_at_unix: 0,
            }),
            admin_sock: admin_sock.clone(),
            mon_sock: mon_sock.clone(),
            meta: None,
            config_seqno: 1,
            config_epoch: 0,
            locality: PoolLocality::Local,
            member_paths: BTreeMap::new(),
            config_replica_count: 0,
            config_redundancy_warning: None,
            rebuild_pending: false,
        };

        let summary = build_pool_summary(&kp);
        assert_eq!(summary.status, "unreachable");
        assert_ne!(summary.status, "stopped");
        assert_eq!(summary.health, "unreachable");
        assert_eq!(summary.health_kind, PoolHealthBadge::Fail);
        assert_eq!(summary.exit_code, ExitClass::Attention);
        assert!(summary.note.contains("4242"), "note: {}", summary.note);
        assert!(summary.live.is_none());
        server.shutdown().unwrap();

        // Closed/EOF socket on a pool marked `is_live` also reports unreachable.
        let _ = std::fs::remove_file(&mon_sock);
        let summary_eof = build_pool_summary(&kp);
        assert_eq!(summary_eof.status, "unreachable");
        assert_eq!(summary_eof.health_kind, PoolHealthBadge::Fail);
        assert_eq!(summary_eof.exit_code, ExitClass::Attention);
    }
}
