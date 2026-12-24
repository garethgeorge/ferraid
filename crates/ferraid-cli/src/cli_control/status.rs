use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use anyhow::{Result, bail};
use ferraid_control::control::errors::ExitClass;
use ferraid_control::control::ipc::IpcClient;
use ferraid_control::control::pool_service::{
    KnownPool, discover_all_pools, discover_local_pools, is_root, match_pool_in_list,
    resolve_live_pool_from,
};
use ferraid_core::array::DiskHealth;
use ferraid_core::meta::{ConfigPlacement, MemberRole, MemberState};
use ferraid_datapath::disk::pool_lock::resolve_run_dir;
use ferraid_datapath::disk::select::PoolLocality;
use ferraid_proto::rpc::{ArrayLiveTotals, StatusInfo};
use ferraid_proto::status::ArrayState;
use ferraid_proto::telemetry::{DiskLiveRates, DiskOsRates};

use crate::output::CommandOutcome;
#[cfg(feature = "tui")]
use crate::render::stdout_is_tty;
use crate::render::{
    self, ColorMode, PoolHealthBadge, PoolSummary, RenderStyle, config_placement_str,
    parity_coding_label,
};
use crate::sampler::{ObserveOutcome, TelemetrySampler};

use super::fetch_status;

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub(super) struct WatchSample {
    #[serde(flatten)]
    pub(crate) info: StatusInfo,
    pub(crate) array_totals: ArrayLiveTotals,
    pub(crate) disk_rates: Vec<DiskOsRates>,
    pub(crate) vdev_rates: Vec<DiskLiveRates>,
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

pub(super) fn build_pool_summary(kp: &KnownPool) -> PoolSummary {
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
            ArrayState::Healthy if outcome == render::StatusOutcome::NeedsAttention => {
                (PoolHealthBadge::Warn, "healthy (warnings)".to_string())
            }
            ArrayState::Healthy => (PoolHealthBadge::Ok, "healthy".to_string()),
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

pub(super) fn ensure_scan_disks_root_with_flag(scan_disks: bool, has_root: bool) -> Result<()> {
    if scan_disks && !has_root {
        bail!(
            "--scan-disks requires root privileges (uid == 0) to probe block devices; \
             omit --scan-disks to list known pools"
        );
    }
    Ok(())
}

fn render_pool_list(
    pools: &[KnownPool],
    style: RenderStyle,
    scanned: bool,
) -> Result<CommandOutcome> {
    let summaries: Vec<PoolSummary> = pools.iter().map(build_pool_summary).collect();
    let worst_class = summaries
        .iter()
        .map(|s| s.exit_code)
        .max_by_key(|c| c.code())
        .unwrap_or(ExitClass::Ok);

    let has_unprobed_stopped = !scanned
        && pools
            .iter()
            .any(|kp| !kp.is_live && kp.member_paths.is_empty() && kp.config_replica_count == 0);
    let human = render::format_pools_table_with_hint(&summaries, style, has_unprobed_stopped);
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
    cmd_pool_list_with_root(
        scan_dir,
        run_dir,
        host_config_dirs,
        scan_disks,
        is_root(),
        style,
    )
}

fn cmd_pool_list_with_root(
    scan_dir: Option<&Path>,
    run_dir: Option<&Path>,
    host_config_dirs: &[PathBuf],
    scan_disks: bool,
    has_root: bool,
    style: RenderStyle,
) -> Result<CommandOutcome> {
    ensure_scan_disks_root_with_flag(scan_disks, has_root)?;
    let run_dir = resolve_run_dir(run_dir);
    let pools = discover_all_pools(&run_dir, host_config_dirs, scan_dir, scan_disks)?;
    render_pool_list(&pools, style, scan_disks || scan_dir.is_some())
}

pub(super) const WATCH_INTERVAL_MIN_MS: u64 = 1_000;
pub(super) const WATCH_INTERVAL_MAX_MS: u64 = 60_000;

/// Clamp a watch polling interval (in milliseconds) to `[1_000, 60_000]`.
pub(super) fn clamp_watch_interval_ms(interval_ms: u64) -> u64 {
    interval_ms.clamp(WATCH_INTERVAL_MIN_MS, WATCH_INTERVAL_MAX_MS)
}

/// Plain-TTY / piped fallback for `ferraid top --plain` with an explicit poll
/// interval (pass `Duration::ZERO` in unit tests to skip real sleeps).
pub(super) fn run_watch_plain_with_interval<W: Write>(
    admin_sock: &Path,
    mon_sock: &Path,
    interval: Duration,
    json: bool,
    max_polls: Option<usize>,
    out: &mut W,
) -> Result<ExitClass> {
    let client = IpcClient::connect_read_only(admin_sock, mon_sock)?;
    let mut sampler = TelemetrySampler::default();
    let mut polls: usize = 0;
    let mut next_tick = Instant::now();
    let mut initial_seed = if !json && max_polls != Some(0) {
        client
            .telemetry_history(None, Some(1))
            .ok()
            .and_then(|reply| {
                let tick = reply.samples.into_iter().last()?;
                Some((reply.boot_id, tick))
            })
    } else {
        None
    };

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

        if json {
            let sample = sampler.observe(&mut info);
            let ws = WatchSample {
                info,
                array_totals: sample.array_totals,
                disk_rates: sample.disk_rates,
                vdev_rates: sample.vdev_rates,
            };
            writeln!(out, "{}", serde_json::to_string(&ws)?)?;
        } else {
            let outcome = sampler.observe_classified(&mut info);
            let seed = initial_seed.take();
            let (is_seeded, sample) = match outcome {
                ObserveOutcome::Seeded(sample) => (true, sample),
                ObserveOutcome::SameTick(sample) | ObserveOutcome::Sampled(sample) => {
                    (false, sample)
                }
            };
            let totals = match seed {
                Some((seed_boot_id, tick))
                    if is_seeded
                        && seed_boot_id == info.boot_id
                        && info.uptime_ms.saturating_sub(tick.uptime_ms) <= 5_000 =>
                {
                    tick.array_totals
                }
                _ => sample.array_totals,
            };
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
                    &totals,
                    &info.status.ops,
                )
            )?;
        }
        out.flush()?;

        if max_polls.is_some_and(|max| polls >= max) {
            break;
        }
        if !interval.is_zero() {
            next_tick += interval;
            if let Some(rem) = next_tick.checked_duration_since(Instant::now()) {
                std::thread::sleep(rem);
            } else {
                next_tick = Instant::now();
            }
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
pub(super) fn cmd_top_with_io<W: Write>(
    pool: Option<&str>,
    interval_ms: u64,
    plain: bool,
    color: ColorMode,
    json: bool,
    run_dir: Option<&Path>,
    host_config_dirs: &[PathBuf],
    out: &mut W,
) -> Result<ExitClass> {
    let clamped_ms = clamp_watch_interval_ms(interval_ms);
    cmd_top_with_interval(
        pool,
        Duration::from_millis(clamped_ms),
        plain,
        color,
        json,
        run_dir,
        host_config_dirs,
        out,
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn cmd_top_with_interval<W: Write>(
    pool: Option<&str>,
    interval: Duration,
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
        let interval_ms = u64::try_from(interval.as_millis()).unwrap_or(u64::MAX);
        crate::tui::run_tui(&all_live, initial_idx, interval_ms, style.color)?;
        return Ok(ExitClass::Ok);
    }
    #[cfg(not(feature = "tui"))]
    let _ = (plain, color);

    run_watch_plain_with_interval(
        &target.admin_sock,
        &target.mon_sock,
        interval,
        json,
        None,
        out,
    )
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
    let mut stderr = std::io::stderr();
    cmd_status_with_io(
        pool,
        all,
        scan_disks,
        plain,
        color,
        scan_dir,
        run_dir,
        host_config_dirs,
        is_root(),
        &mut stderr,
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn cmd_status_with_io<W: Write>(
    pool: Option<&str>,
    all: bool,
    scan_disks: bool,
    plain: bool,
    color: ColorMode,
    scan_dir: Option<&Path>,
    run_dir: Option<&Path>,
    host_config_dirs: &[PathBuf],
    has_root: bool,
    err: &mut W,
) -> Result<CommandOutcome> {
    ensure_scan_disks_root_with_flag(scan_disks, has_root)?;
    let style = RenderStyle::resolve(color, plain);

    let resolved_run_dir = resolve_run_dir(run_dir);
    if all || (pool.is_none() && (scan_dir.is_some() || scan_disks)) {
        return cmd_pool_list_with_root(
            scan_dir,
            Some(&resolved_run_dir),
            host_config_dirs,
            scan_disks,
            has_root,
            style,
        );
    }

    let scanned = scan_disks || scan_dir.is_some();
    let target = if scanned {
        let live_local = if scan_dir.is_none() && pool.is_some() {
            let locals = discover_local_pools(&resolved_run_dir, host_config_dirs);
            match_pool_in_list(&locals, pool, true)
                .ok()
                .filter(|kp| kp.is_live)
                .cloned()
        } else {
            None
        };
        match live_local {
            Some(kp) => kp,
            None => {
                let pools =
                    discover_all_pools(&resolved_run_dir, host_config_dirs, scan_dir, scan_disks)?;
                match_pool_in_list(&pools, pool, true)?.clone()
            }
        }
    } else {
        let locals = discover_local_pools(&resolved_run_dir, host_config_dirs);
        if pool.is_none() && locals.len() != 1 {
            return render_pool_list(&locals, style, false);
        }
        match_pool_in_list(&locals, pool, true)?.clone()
    };
    if target.is_live {
        if scan_disks {
            let _ = writeln!(
                err,
                "note: --scan-disks ignored because pool '{}' is already online",
                target.pool_name
            );
        }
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
            scanned,
            style,
        })
    } else {
        render::format_pools_table(std::slice::from_ref(&summary), style)
    };
    CommandOutcome::with_class(exit_class, Some(human), &summary)
}
