use std::io::Write;
use std::path::Path;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use anyhow::{Result, bail};
use ferraid_control::control::errors::ExitClass;
use ferraid_control::control::ipc::IpcClient;
use ferraid_control::control::pool_service::{
    KnownPool, PoolLiveness, discover_all_pools, discover_local_pools, is_root, match_pool_in_list,
    resolve_live_pool_from,
};
use ferraid_core::array::DiskHealth;
use ferraid_core::meta::{ConfigPlacement, MemberRole, MemberState};
use ferraid_datapath::disk::pool_lock::resolve_run_dir;
use ferraid_datapath::disk::select::PoolLocality;
use ferraid_proto::rpc::{ArrayLiveTotals, StatusInfo};
use ferraid_proto::status::ArrayState;
use ferraid_proto::telemetry::{DiskLiveRates, DiskOsRates};

use crate::cli::StatusFormat;
use crate::output::CommandOutcome;
#[cfg(feature = "tui")]
use crate::render::stdout_is_tty;
use crate::render::{
    self, ColorMode, PoolHealthBadge, PoolSummary, RenderStyle, config_placement_str,
    parity_coding_label,
};
use ferraid_proto::sampler::{ObserveOutcome, TelemetrySampler};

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
    LocalCorrupt,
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
            Self::LocalCorrupt
            | Self::Unreadable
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
            Self::LocalCorrupt => (
                "stopped".into(),
                "local-corrupt".into(),
                PoolHealthBadge::Fail,
                "corrupt host config".into(),
                format!("ferraid pool import --force {pool_name}"),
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
    match kp.locality {
        PoolLocality::Foreign => return OfflineHealth::Foreign,
        PoolLocality::LocalCorrupt => return OfflineHealth::LocalCorrupt,
        PoolLocality::Local => {}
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
    let runtime = match &kp.liveness {
        PoolLiveness::Live => match fetch_status(&kp.admin_sock, &kp.mon_sock) {
            Ok((info, _chosen)) => PoolRuntimeState::Online(Box::new(info)),
            Err(e) => PoolRuntimeState::Unreachable {
                pid: kp.runtime_meta.as_ref().map(|m| m.pid),
                error: format!("{e:#}"),
            },
        },
        PoolLiveness::Unreachable(err) => PoolRuntimeState::Unreachable {
            pid: kp.runtime_meta.as_ref().map(|m| m.pid),
            error: format!("{err:#}"),
        },
        PoolLiveness::Stopped => PoolRuntimeState::Stopped(classify_offline_pool(kp)),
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
    format: StatusFormat,
) -> Result<CommandOutcome> {
    let summaries: Vec<PoolSummary> = pools.iter().map(build_pool_summary).collect();
    let worst_class = summaries
        .iter()
        .map(|s| s.exit_code)
        .max_by_key(|c| c.code())
        .unwrap_or(ExitClass::Ok);

    if format == StatusFormat::Prometheus {
        let text = render::format_prometheus_summaries(&summaries);
        return CommandOutcome::with_class(worst_class, Some(text), &summaries);
    }

    let has_unprobed_stopped = !scanned
        && pools.iter().any(|kp| {
            kp.liveness.is_stopped() && kp.member_paths.is_empty() && kp.config_replica_count == 0
        });
    let human = render::format_pools_table_with_hint(&summaries, style, has_unprobed_stopped);
    CommandOutcome::with_class(worst_class, Some(human), &summaries)
}

/// Multi-pool table listing (`ferraid status --all` / `ferraid pool list`).
/// Returns the highest attention exit code observed (`2` if any pool needs
/// attention, `0` otherwise).
pub fn cmd_pool_list(
    scan_dir: Option<&Path>,
    run_dir: Option<&Path>,
    host_config_dir: Option<&Path>,
    scan_disks: bool,
    style: RenderStyle,
) -> Result<CommandOutcome> {
    cmd_pool_list_with_root(
        scan_dir,
        run_dir,
        host_config_dir,
        scan_disks,
        is_root(),
        style,
        StatusFormat::Human,
    )
}

fn cmd_pool_list_with_root(
    scan_dir: Option<&Path>,
    run_dir: Option<&Path>,
    host_config_dir: Option<&Path>,
    scan_disks: bool,
    has_root: bool,
    style: RenderStyle,
    format: StatusFormat,
) -> Result<CommandOutcome> {
    ensure_scan_disks_root_with_flag(scan_disks, has_root)?;
    let run_dir = resolve_run_dir(run_dir);
    let pools = discover_all_pools(&run_dir, host_config_dir, scan_dir, scan_disks)?;
    render_pool_list(&pools, style, scan_disks || scan_dir.is_some(), format)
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
    host_config_dir: Option<&Path>,
) -> Result<ExitClass> {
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
pub(super) fn cmd_top_with_io<W: Write>(
    pool: Option<&str>,
    interval_ms: u64,
    plain: bool,
    color: ColorMode,
    json: bool,
    run_dir: Option<&Path>,
    host_config_dir: Option<&Path>,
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
        host_config_dir,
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
    host_config_dir: Option<&Path>,
    out: &mut W,
) -> Result<ExitClass> {
    let run_dir = resolve_run_dir(run_dir);
    let pools = discover_local_pools(&run_dir, host_config_dir);
    let target = resolve_live_pool_from(&pools, pool, true)?;

    #[cfg(feature = "tui")]
    if !plain && !json && stdout_is_tty() {
        let style = RenderStyle::resolve(color, plain);
        let all_live: Vec<KnownPool> = pools.into_iter().filter(|p| p.is_live()).collect();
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
    host_config_dir: Option<&Path>,
) -> Result<CommandOutcome> {
    cmd_status_formatted(
        pool,
        all,
        scan_disks,
        plain,
        color,
        StatusFormat::Human,
        scan_dir,
        run_dir,
        host_config_dir,
    )
}

/// `ferraid status [pool] [--all] [--format human|prometheus] ...`
#[allow(clippy::too_many_arguments)]
pub fn cmd_status_formatted(
    pool: Option<&str>,
    all: bool,
    scan_disks: bool,
    plain: bool,
    color: ColorMode,
    format: StatusFormat,
    scan_dir: Option<&Path>,
    run_dir: Option<&Path>,
    host_config_dir: Option<&Path>,
) -> Result<CommandOutcome> {
    let mut stderr = std::io::stderr();
    cmd_status_with_format_and_io(
        pool,
        all,
        scan_disks,
        plain,
        color,
        format,
        scan_dir,
        run_dir,
        host_config_dir,
        is_root(),
        &mut stderr,
    )
}

#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(super) fn cmd_status_with_io<W: Write>(
    pool: Option<&str>,
    all: bool,
    scan_disks: bool,
    plain: bool,
    color: ColorMode,
    scan_dir: Option<&Path>,
    run_dir: Option<&Path>,
    host_config_dir: Option<&Path>,
    has_root: bool,
    err: &mut W,
) -> Result<CommandOutcome> {
    cmd_status_with_format_and_io(
        pool,
        all,
        scan_disks,
        plain,
        color,
        StatusFormat::Human,
        scan_dir,
        run_dir,
        host_config_dir,
        has_root,
        err,
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn cmd_status_with_format_and_io<W: Write>(
    pool: Option<&str>,
    all: bool,
    scan_disks: bool,
    plain: bool,
    color: ColorMode,
    format: StatusFormat,
    scan_dir: Option<&Path>,
    run_dir: Option<&Path>,
    host_config_dir: Option<&Path>,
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
            host_config_dir,
            scan_disks,
            has_root,
            style,
            format,
        );
    }

    let scanned = scan_disks || scan_dir.is_some();
    let target = if scanned {
        let live_local = if scan_dir.is_none() && pool.is_some() {
            let locals = discover_local_pools(&resolved_run_dir, host_config_dir);
            match_pool_in_list(&locals, pool, true)
                .ok()
                .filter(|kp| !kp.liveness.is_stopped())
                .cloned()
        } else {
            None
        };
        match live_local {
            Some(kp) => kp,
            None => {
                let pools =
                    discover_all_pools(&resolved_run_dir, host_config_dir, scan_dir, scan_disks)?;
                match_pool_in_list(&pools, pool, true)?.clone()
            }
        }
    } else {
        let locals = discover_local_pools(&resolved_run_dir, host_config_dir);
        if pool.is_none() && locals.len() != 1 {
            return render_pool_list(&locals, style, false, format);
        }
        match_pool_in_list(&locals, pool, true)?.clone()
    };
    match &target.liveness {
        PoolLiveness::Live => {
            if scan_disks {
                let _ = writeln!(
                    err,
                    "note: --scan-disks ignored because pool '{}' is already online",
                    target.pool_name
                );
            }
            let (info, chosen_sock) = fetch_status(&target.admin_sock, &target.mon_sock)?;
            if format == StatusFormat::Prometheus {
                let outcome = render::status_outcome(&info.status);
                let text = render::format_prometheus_status(&info);
                return CommandOutcome::with_class(
                    exit_class_for_status(outcome),
                    Some(text),
                    &info,
                );
            }
            let (human, outcome) = render::format_status_styled(&info, &chosen_sock, style);
            return CommandOutcome::with_class(exit_class_for_status(outcome), Some(human), &info);
        }
        PoolLiveness::Unreachable(_) => {
            let summary = build_pool_summary(&target);
            let exit_class = summary.exit_code;
            if format == StatusFormat::Prometheus {
                let text = render::format_prometheus_summaries(std::slice::from_ref(&summary));
                return CommandOutcome::with_class(exit_class, Some(text), &summary);
            }
            let human = render::format_pools_table(std::slice::from_ref(&summary), style);
            return CommandOutcome::with_class(exit_class, Some(human), &summary);
        }
        PoolLiveness::Stopped => {}
    }

    // Stopped local (or scanned foreign) pool view.
    let summary = build_pool_summary(&target);
    let exit_class = summary.exit_code;
    if format == StatusFormat::Prometheus {
        let text = render::format_prometheus_summaries(std::slice::from_ref(&summary));
        return CommandOutcome::with_class(exit_class, Some(text), &summary);
    }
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

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use super::*;
    use ferraid_core::meta::Guid;
    use std::collections::BTreeMap;

    #[test]
    fn build_pool_summary_marks_local_corrupt_attention_with_force_import_note() {
        let kp = KnownPool {
            pool_guid: Guid([0x77; 16]),
            pool_name: "corruptpool".into(),
            liveness: PoolLiveness::Stopped,
            runtime_meta: None,
            admin_sock: PathBuf::from("/run/ferraid/pools/x/admin.sock"),
            mon_sock: PathBuf::from("/run/ferraid/pools/x/mon.sock"),
            meta: None,
            config_seqno: 1,
            config_epoch: 1,
            locality: PoolLocality::LocalCorrupt,
            member_paths: BTreeMap::new(),
            config_replica_count: 1,
            config_redundancy_warning: None,
            rebuild_pending: false,
        };
        let summary = build_pool_summary(&kp);
        assert_eq!(summary.locality, "local-corrupt");
        assert_eq!(summary.health_kind, PoolHealthBadge::Fail);
        assert_eq!(summary.health, "corrupt host config");
        assert_eq!(summary.note, "ferraid pool import --force corruptpool");
        assert_eq!(summary.exit_code, ExitClass::Attention);
    }

    #[test]
    fn unreachable_stalled_and_denied_pools_report_unreachable_attention_in_status() {
        use std::os::unix::fs::PermissionsExt;
        use std::os::unix::net::UnixListener;

        use ferraid_control::control::ipc::RpcClientError;
        use ferraid_core::format::config_page::ConfigPage;
        use ferraid_core::meta::{
            ARRAY_META_FORMAT_VERSION, DEFAULT_IO_ALIGN, Hash128, MemberMeta, PoolGuid, PoolName,
        };
        use ferraid_datapath::disk::host_config::host_config_path_for_pool;
        use ferraid_datapath::disk::pool_lock::{
            RuntimeMeta, admin_sock_path, meta_json_path, write_runtime_meta,
        };
        use ferraid_proto::rpc::PROTOCOL_VERSION;

        use crate::output::emit_outcome;

        let seed_pool = |host_dir: &Path, name: &str, guid: Guid| {
            let meta = ferraid_core::meta::ArrayMeta {
                format_version: ARRAY_META_FORMAT_VERSION,
                config_placement: ConfigPlacement::Host,
                array_guid: PoolGuid::try_from(guid).unwrap(),
                array_name: PoolName::new(name).unwrap(),
                region_size: 65536,
                io_align: DEFAULT_IO_ALIGN,
                members: vec![
                    MemberMeta::new_data(
                        ferraid_core::meta::PayloadPartUuid::try_from(Guid([0x11; 16])).unwrap(),
                        ferraid_core::parity::DataSlot::new(0).unwrap(),
                        MemberState::Ok,
                        1 << 20,
                        None,
                    ),
                    MemberMeta::new_parity(
                        ferraid_core::meta::PayloadPartUuid::try_from(Guid([0x22; 16])).unwrap(),
                        ferraid_core::parity::ParityKind::P,
                        MemberState::Ok,
                        1 << 20,
                        0,
                        None,
                        None,
                    ),
                ],
            };
            let page = ConfigPage::encode_page(&meta, 1, 1, Hash128::ZERO).unwrap();
            let mut img = vec![0u8; 8192];
            img[..4096].copy_from_slice(&page);
            let path = host_config_path_for_pool(Some(host_dir), guid);
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(&path, &img).unwrap();
        };

        let tmp = tempfile::Builder::new()
            .prefix("frst")
            .tempdir_in("/tmp")
            .unwrap();
        let run_dir = tmp.path().join("r");
        let host_dir = tmp.path().join("h");
        std::fs::create_dir_all(&run_dir).unwrap();
        std::fs::create_dir_all(&host_dir).unwrap();

        // 1. Stalled (>500ms) socket on a registered local pool -> `unreachable` + ExitClass::Attention
        //    (must NOT render offline view as `stopped`).
        let stalled_guid = Guid([0x41; 16]);
        seed_pool(&host_dir, "stalled", stalled_guid);
        write_runtime_meta(
            &meta_json_path(&run_dir, stalled_guid),
            &RuntimeMeta {
                pool_guid: stalled_guid.to_hex(),
                pool_name: "stalled".into(),
                pid: 4242,
                boot_id: 1,
                protocol_version: PROTOCOL_VERSION,
                started_at_unix: 0,
            },
        )
        .unwrap();
        let stalled_sock = admin_sock_path(&run_dir, stalled_guid);
        let listener = UnixListener::bind(&stalled_sock).unwrap();
        let (stop_tx, stop_rx) = std::sync::mpsc::channel::<()>();
        let srv_thread = std::thread::spawn(move || {
            listener.set_nonblocking(true).unwrap();
            let mut held = Vec::new();
            while stop_rx.try_recv().is_err() {
                if let Ok((s, _)) = listener.accept() {
                    held.push(s);
                }
                std::thread::sleep(Duration::from_millis(10));
            }
            drop(held);
        });

        let mut stderr = Vec::new();
        let outcome = cmd_status_with_io(
            Some("stalled"),
            false,
            false,
            true,
            ColorMode::Never,
            None,
            Some(&run_dir),
            Some(&host_dir),
            false,
            &mut stderr,
        )
        .unwrap();
        assert_eq!(outcome.exit_code(), ExitClass::Attention.code());

        let mut human_out = Vec::new();
        assert_eq!(
            emit_outcome(&outcome, false, &mut human_out).unwrap(),
            ExitClass::Attention.code()
        );
        let human = String::from_utf8(human_out).unwrap();
        assert!(human.contains("unreachable"), "human:\n{human}");
        assert!(human.contains("4242"), "human:\n{human}");
        assert!(!human.contains("stopped"), "human:\n{human}");

        let mut json_out = Vec::new();
        assert_eq!(
            emit_outcome(&outcome, true, &mut json_out).unwrap(),
            ExitClass::Attention.code()
        );
        let env: serde_json::Value = serde_json::from_slice(&json_out).unwrap();
        assert_eq!(env["status"], "attention");
        assert_eq!(env["exit_code"], 2);
        assert_eq!(env["data"]["status"], "unreachable");
        assert_eq!(env["data"]["health"], "unreachable");

        let _ = stop_tx.send(());
        srv_thread.join().unwrap();
        let _ = std::fs::remove_file(&stalled_sock);

        // 2. Permission-denied socket (non-root only) -> `unreachable` + ExitClass::Attention.
        if !is_root() {
            let denied_guid = Guid([0x42; 16]);
            seed_pool(&host_dir, "denied", denied_guid);
            write_runtime_meta(
                &meta_json_path(&run_dir, denied_guid),
                &RuntimeMeta {
                    pool_guid: denied_guid.to_hex(),
                    pool_name: "denied".into(),
                    pid: 5151,
                    boot_id: 2,
                    protocol_version: PROTOCOL_VERSION,
                    started_at_unix: 0,
                },
            )
            .unwrap();
            let denied_sock = admin_sock_path(&run_dir, denied_guid);
            let _denied_listener = UnixListener::bind(&denied_sock).unwrap();

            struct RestoreMode(PathBuf);
            impl Drop for RestoreMode {
                fn drop(&mut self) {
                    let _ =
                        std::fs::set_permissions(&self.0, std::fs::Permissions::from_mode(0o600));
                }
            }
            let _restore = RestoreMode(denied_sock.clone());
            std::fs::set_permissions(&denied_sock, std::fs::Permissions::from_mode(0o000)).unwrap();

            let mut stderr2 = Vec::new();
            let out_denied = cmd_status_with_io(
                Some("denied"),
                false,
                false,
                true,
                ColorMode::Never,
                None,
                Some(&run_dir),
                Some(&host_dir),
                false,
                &mut stderr2,
            )
            .unwrap();
            assert_eq!(out_denied.exit_code(), ExitClass::Attention.code());

            let mut json2 = Vec::new();
            emit_outcome(&out_denied, true, &mut json2).unwrap();
            let env2: serde_json::Value = serde_json::from_slice(&json2).unwrap();
            assert_eq!(env2["data"]["status"], "unreachable");
            assert!(
                env2["data"]["note"]
                    .as_str()
                    .unwrap()
                    .contains("permission denied"),
                "note: {}",
                env2["data"]["note"]
            );
        }

        // 3. Direct build_pool_summary with PoolLiveness::Unreachable(Protocol).
        let kp_proto = KnownPool {
            pool_guid: Guid([0x43; 16]),
            pool_name: "badproto".into(),
            liveness: PoolLiveness::Unreachable(RpcClientError::Protocol("corrupt frame".into())),
            runtime_meta: None,
            admin_sock: PathBuf::from("/run/ferraid/pools/x/admin.sock"),
            mon_sock: PathBuf::from("/run/ferraid/pools/x/mon.sock"),
            meta: None,
            config_seqno: 1,
            config_epoch: 0,
            locality: PoolLocality::Local,
            member_paths: BTreeMap::new(),
            config_replica_count: 0,
            config_redundancy_warning: None,
            rebuild_pending: false,
        };
        let proto_summary = build_pool_summary(&kp_proto);
        assert_eq!(proto_summary.status, "unreachable");
        assert_eq!(proto_summary.health_kind, PoolHealthBadge::Fail);
        assert_eq!(proto_summary.exit_code, ExitClass::Attention);
        assert!(proto_summary.note.contains("corrupt frame"));
    }

    #[test]
    fn status_format_prometheus_works_for_sole_pool_and_all_without_duplicate_headers() {
        use std::collections::BTreeSet;
        use std::sync::Arc;

        use ferraid_control::control::ipc::{HandlerAction, IpcHandler, SocketRole, serve};
        use ferraid_core::format::config_page::ConfigPage;
        use ferraid_core::meta::{
            ARRAY_META_FORMAT_VERSION, DEFAULT_IO_ALIGN, Hash128, MemberMeta, PoolGuid, PoolName,
        };
        use ferraid_datapath::disk::host_config::host_config_path_for_pool;
        use ferraid_datapath::disk::pool_lock::{
            RuntimeMeta, admin_sock_path, meta_json_path, mon_sock_path, write_runtime_meta,
        };
        use ferraid_proto::rpc::{PROTOCOL_VERSION, RpcRequest, RpcResponse};

        use crate::output::emit_outcome;
        use crate::test_support::{sample_status_info, with_vdev_count};

        struct FakeStatusHandler(StatusInfo);
        impl IpcHandler for FakeStatusHandler {
            fn handle(&self, _role: SocketRole, req: RpcRequest) -> HandlerAction {
                match req {
                    RpcRequest::Ping => HandlerAction::Reply(RpcResponse::Pong),
                    RpcRequest::Status => HandlerAction::Reply(RpcResponse::Status(self.0.clone())),
                    _ => HandlerAction::Reply(RpcResponse::Ok),
                }
            }
        }

        let seed_live_pool = |run_dir: &Path, host_dir: &Path, name: &str, guid: Guid| {
            let meta = ferraid_core::meta::ArrayMeta {
                format_version: ARRAY_META_FORMAT_VERSION,
                config_placement: ConfigPlacement::Host,
                array_guid: PoolGuid::try_from(guid).unwrap(),
                array_name: PoolName::new(name).unwrap(),
                region_size: 65536,
                io_align: DEFAULT_IO_ALIGN,
                members: vec![
                    MemberMeta::new_data(
                        ferraid_core::meta::PayloadPartUuid::try_from(Guid([0x11; 16])).unwrap(),
                        ferraid_core::parity::DataSlot::new(0).unwrap(),
                        MemberState::Ok,
                        1 << 20,
                        None,
                    ),
                    MemberMeta::new_parity(
                        ferraid_core::meta::PayloadPartUuid::try_from(Guid([0x22; 16])).unwrap(),
                        ferraid_core::parity::ParityKind::P,
                        MemberState::Ok,
                        1 << 20,
                        0,
                        None,
                        None,
                    ),
                ],
            };
            let page = ConfigPage::encode_page(&meta, 1, 1, Hash128::ZERO).unwrap();
            let mut img = vec![0u8; 8192];
            img[..4096].copy_from_slice(&page);
            let path = host_config_path_for_pool(Some(host_dir), guid);
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(&path, &img).unwrap();

            write_runtime_meta(
                &meta_json_path(run_dir, guid),
                &RuntimeMeta {
                    pool_guid: guid.to_hex(),
                    pool_name: name.into(),
                    pid: std::process::id(),
                    boot_id: 1,
                    protocol_version: PROTOCOL_VERSION,
                    started_at_unix: 0,
                },
            )
            .unwrap();
            let mut info = with_vdev_count(sample_status_info(name, guid), 1, 1 << 20);
            info.vdevs[0].guest_read_lat.record_us(50);
            let admin = admin_sock_path(run_dir, guid);
            let mon = mon_sock_path(run_dir, guid);
            serve(
                &admin,
                Some((mon.as_path(), None)),
                Arc::new(FakeStatusHandler(info)),
            )
            .unwrap()
        };

        let tmp = tempfile::Builder::new()
            .prefix("frpr")
            .tempdir_in("/tmp")
            .unwrap();
        let run_dir = tmp.path().join("r");
        let host_dir = tmp.path().join("h");
        std::fs::create_dir_all(&run_dir).unwrap();
        std::fs::create_dir_all(&host_dir).unwrap();

        let g1 = Guid([0xA1; 16]);
        let srv1 = seed_live_pool(&run_dir, &host_dir, "alpha", g1);

        // 1. Sole live pool auto-selected with `--format prometheus`.
        let out_sole = cmd_status_formatted(
            None,
            false,
            false,
            false,
            ColorMode::Auto,
            StatusFormat::Prometheus,
            None,
            Some(&run_dir),
            Some(&host_dir),
        )
        .unwrap();
        assert_eq!(out_sole.exit_code(), 0);
        let mut prom_sole = Vec::new();
        emit_outcome(&out_sole, false, &mut prom_sole).unwrap();
        let sole_text = String::from_utf8(prom_sole).unwrap();
        assert!(sole_text.contains("ferraid_pool_online{pool=\"alpha\""));
        assert!(sole_text.contains("le=\"+Inf\""));

        // 2. Add a 2nd live pool and scrape `--all --format prometheus`: zero duplicate `# HELP`/`# TYPE`.
        let g2 = Guid([0xB2; 16]);
        let srv2 = seed_live_pool(&run_dir, &host_dir, "beta", g2);
        let out_all = cmd_status_formatted(
            None,
            true,
            false,
            false,
            ColorMode::Auto,
            StatusFormat::Prometheus,
            None,
            Some(&run_dir),
            Some(&host_dir),
        )
        .unwrap();
        assert_eq!(out_all.exit_code(), 0);
        let mut prom_all = Vec::new();
        emit_outcome(&out_all, false, &mut prom_all).unwrap();
        let all_text = String::from_utf8(prom_all).unwrap();
        assert!(all_text.contains("pool=\"alpha\""));
        assert!(all_text.contains("pool=\"beta\""));

        let mut helps = BTreeSet::new();
        let mut types = BTreeSet::new();
        for line in all_text.lines() {
            if let Some(rest) = line.strip_prefix("# HELP ") {
                let family = rest.split_whitespace().next().unwrap();
                assert!(
                    helps.insert(family.to_string()),
                    "duplicate # HELP for {family}"
                );
            } else if let Some(rest) = line.strip_prefix("# TYPE ") {
                let family = rest.split_whitespace().next().unwrap();
                assert!(
                    types.insert(family.to_string()),
                    "duplicate # TYPE for {family}"
                );
            }
        }
        assert!(!helps.is_empty());
        assert_eq!(helps, types);

        srv1.shutdown().unwrap();
        srv2.shutdown().unwrap();
    }
}
