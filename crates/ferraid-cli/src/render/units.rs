use ferraid_core::meta::ConfigPlacement;
use ferraid_datapath::disk::select::PoolLocality;
use ferraid_proto::rpc::{ArrayEvent, EventKind, FailureReason, Severity};

use super::RenderStyle;

// ---- Enum display helpers --------------------------------------------------

pub fn config_placement_str(placement: ConfigPlacement) -> &'static str {
    placement.as_str()
}

pub fn parity_coding_label(parity_count: usize) -> &'static str {
    match parity_count {
        0 | 1 => "gf28-p",
        2 => "gf28-pq",
        _ => "gf28-pqr",
    }
}

pub fn pool_locality_str(locality: PoolLocality) -> &'static str {
    match locality {
        PoolLocality::Local => "local",
        PoolLocality::LocalCorrupt => "LOCAL (corrupt config.img)",
        PoolLocality::Foreign => "FOREIGN (not imported)",
    }
}

/// Format a `write_amp_x100` fixed-point ratio as `"{:.2}x"`.
pub(crate) fn format_write_amp(x100: u32) -> String {
    format!("{:.2}x", x100 as f64 / 100.0)
}

/// Dirty bytes covered by `dirty_regions` of `region_size`, clamped to
/// `parity_cover` when `parity_cover > 0` (so a final partial region never
/// over-reports more dirty bytes than the array's actual parity span).
pub(crate) const fn clamped_dirty_bytes(
    dirty_regions: u64,
    region_size: u64,
    parity_cover: u64,
) -> u64 {
    let raw = dirty_regions.saturating_mul(region_size);
    if parity_cover > 0 && raw > parity_cover {
        parity_cover
    } else {
        raw
    }
}

// ---- Humanized units -------------------------------------------------------

pub use ferraid_control::control::pool_service::human_bytes;

/// `4200 → "4.2s"`, scaling through ms/s/min/h/d.
pub fn human_duration_ms(ms: u64) -> String {
    if ms < 1000 {
        return format!("{ms}ms");
    }
    let s = ms as f64 / 1000.0;
    if s < 60.0 {
        return format!("{s:.1}s");
    }
    let m = (s / 60.0) as u64;
    if m < 60 {
        return format!("{m}m{:02}s", (s as u64) % 60);
    }
    let h = m / 60;
    if h < 48 {
        return format!("{h}h{:02}m", m % 60);
    }
    format!("{}d{}h", h / 24, h % 24)
}

/// Throughput over a wall-clock interval, e.g. `"121.9 MiB/s"`.
pub fn human_rate(bytes: u64, ms: u64) -> String {
    format!("{}/s", human_bytes(bytes.saturating_mul(1000) / ms.max(1)))
}

/// Format bytes/sec as decimal MiB/s (`"26.0"`).
pub fn bps_to_mib_str(bps: u64) -> String {
    format!("{:.1}", bps as f64 / (1024.0 * 1024.0))
}

/// Format microseconds as milliseconds (`"1.4"` or `"—"`/`"-"`).
pub fn opt_us_to_ms(us: Option<u64>, style: RenderStyle) -> String {
    match us {
        Some(v) => format!("{:.1}", v as f64 / 1000.0),
        None => style.dash().to_string(),
    }
}

/// Compact counts: `1234 → "1.2K"`, `56_000_000 → "56.0M"`; sub-1000 plain.
/// Promotes at `999.95` so `999_999` renders as `"1.0M"` rather than `"1000.0K"`.
pub fn human_count(n: u64) -> String {
    const UNITS: [&str; 4] = ["K", "M", "G", "T"];
    if n < 1000 {
        return n.to_string();
    }
    let mut v = n as f64 / 1000.0;
    let mut u = 0;
    while v >= 999.95 && u < UNITS.len() - 1 {
        v /= 1000.0;
        u += 1;
    }
    format!("{v:.1}{}", UNITS[u])
}

// ---- Event formatting ------------------------------------------------------

pub fn format_event_kind(kind: &EventKind) -> String {
    match kind {
        EventKind::StateChanged { from, to } => {
            format!("array state changed: {} -> {}", from.name(), to.name())
        }
        EventKind::DiskFailed {
            disk,
            guid,
            reason,
            error,
        } => {
            let member = ferraid_core::meta::format_member_display_opt(disk, *guid);
            let reason_str = match reason {
                FailureReason::IoError => "io_error",
                FailureReason::AdminFail => "admin_fail",
                FailureReason::AbsentOnBoot => "absent_on_boot",
                FailureReason::ConfigFailed => "config_failed",
            };
            match error {
                Some(e) => format!("{member} failed ({reason_str}): {e}"),
                None => format!("{member} failed ({reason_str})"),
            }
        }
        EventKind::FailurePersisted { disk, guid, seqno } => {
            let member = ferraid_core::meta::format_member_display_opt(disk, *guid);
            format!("persisted failure of {member} to config (seqno {seqno})")
        }
        EventKind::JobStarted { op, disk, guid } => match disk {
            Some(d) => format!(
                "{} of {} started",
                op.name(),
                ferraid_core::meta::format_member_display_opt(d, *guid)
            ),
            None => format!("{} started", op.name()),
        },
        EventKind::JobPaused { op, disk, guid } => match disk {
            Some(d) => format!(
                "{} of {} paused",
                op.name(),
                ferraid_core::meta::format_member_display_opt(d, *guid)
            ),
            None => format!("{} paused", op.name()),
        },
        EventKind::JobResumed { op, disk, guid } => match disk {
            Some(d) => format!(
                "{} of {} resumed",
                op.name(),
                ferraid_core::meta::format_member_display_opt(d, *guid)
            ),
            None => format!("{} resumed", op.name()),
        },
        EventKind::JobFinished {
            op,
            disk,
            guid,
            error,
            aborted,
        } => {
            let subj = match disk {
                Some(d) => format!(
                    "{} of {}",
                    op.name(),
                    ferraid_core::meta::format_member_display_opt(d, *guid)
                ),
                None => op.name().to_string(),
            };
            match (error, *aborted) {
                (Some(e), _) => format!("{subj} failed: {e}"),
                (None, true) => format!("{subj} cancelled"),
                (None, false) => format!("{subj} completed"),
            }
        }
        EventKind::StopPhase { phase, detail } => {
            if detail.is_empty() {
                format!("stop phase: {phase}")
            } else {
                format!("stop phase {phase}: {detail}")
            }
        }
        EventKind::StopFailed { error } => format!("stop failed: {error}"),
        EventKind::IdleClearFailed { error } => format!("idle intent clear failed: {error}"),
        EventKind::IntentDegraded { disk, guid, detail } => {
            let member = ferraid_core::meta::format_member_display_opt(disk, *guid);
            format!("intent degraded on {member}: {detail}")
        }
        EventKind::ConfigMirrorDegraded { detail } => format!("config mirror degraded: {detail}"),
        EventKind::WorkerRecovered { reattached_vdevs } => {
            format!("worker recovered via UBLK_F_USER_RECOVERY ({reattached_vdevs} vdev(s))")
        }
    }
}

pub fn format_event_line(
    ev: &ArrayEvent,
    now_uptime_ms: Option<u64>,
    style: RenderStyle,
) -> String {
    let time_col = match now_uptime_ms {
        Some(now) if now >= ev.uptime_ms => {
            format!(
                "{} ago",
                human_duration_ms(now.saturating_sub(ev.uptime_ms))
            )
        }
        _ => format!("+{}", human_duration_ms(ev.uptime_ms)),
    };
    let sev_raw = match ev.severity {
        Severity::Info => "[info] ",
        Severity::Warn => "[warn] ",
        Severity::Error => "[error]",
    };
    let sev = match ev.severity {
        Severity::Info => style.cyan(sev_raw),
        Severity::Warn => style.amber(sev_raw),
        Severity::Error => style.red(sev_raw),
    };
    format!(
        "  #{:<4} {:>10}  {}  {}",
        ev.seq,
        style.dim(&time_col),
        sev,
        format_event_kind(&ev.kind)
    )
}
