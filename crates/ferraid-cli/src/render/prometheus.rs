//! Valid Prometheus / OpenMetrics text exposition formatter for `ferraid status
//! --format prometheus`.
//!
//! Guarantees:
//! - `# HELP` and `# TYPE` are emitted **strictly once** per metric family
//!   across the entire output (including multi-pool `--all` scrapes).
//! - Every label value is escaped per the Prometheus text format specification
//!   (`\\`, `\"`, `\n`).
//! - Every latency histogram uses [`LatencyHist::bucket_upper_bound_us`] to
//!   emit monotonic cumulative buckets in seconds, ending in `le="+Inf"` equal
//!   to `_count`, followed by `_sum` and `_count`.

use std::fmt::Write as _;

use ferraid_control::control::errors::ExitClass;
use ferraid_core::array::{DiskHealth, OpKind};
use ferraid_core::meta::{Guid, MemberRole};
use ferraid_proto::status::{
    ArrayState, LastSweepSummary, LiveJobSnapshot, MemberStatus, StatusInfo,
};
use ferraid_proto::telemetry::LatencyHist;

use super::PoolSummary;

/// Input pool entry for Prometheus exposition (online live pool or offline /
/// unreachable pool discovered via `--all`).
pub enum PromPool<'a> {
    Online(&'a StatusInfo),
    Offline {
        name: &'a str,
        guid: Guid,
        needs_attention: bool,
    },
}

/// Escape a Prometheus label value per the text exposition format spec
/// (`\` -> `\\`, `"` -> `\"`, newline -> `\n`; bare CR stripped so every
/// sample stays single-line).
pub fn escape_prom_label_value(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for ch in raw.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\r' => {}
            c => out.push(c),
        }
    }
    out
}

fn format_us_as_seconds(us: u64) -> String {
    format!("{}.{:06}", us / 1_000_000, us % 1_000_000)
}

fn format_ms_as_seconds(ms: u64) -> String {
    format!("{}.{:03}", ms / 1_000, ms % 1_000)
}

fn pool_labels(name: &str, guid: Guid) -> String {
    format!(
        "pool=\"{}\",pool_guid=\"{}\"",
        escape_prom_label_value(name),
        guid.to_hex()
    )
}

fn disk_labels(plbl: &str, m: &MemberStatus) -> String {
    format!(
        "{plbl},disk=\"{}\",role=\"{}\",slot=\"{}\"",
        escape_prom_label_value(&m.label()),
        role_label(m.role),
        m.slot
    )
}

fn role_label(role: MemberRole) -> &'static str {
    match role {
        MemberRole::Data => "data",
        MemberRole::Parity => "parity",
    }
}

fn write_family_header(out: &mut String, name: &str, help: &str, kind: &str) {
    let _ = writeln!(out, "# HELP {name} {help}");
    let _ = writeln!(out, "# TYPE {name} {kind}");
}

fn write_histogram_samples(out: &mut String, base: &str, labels: &str, hist: &LatencyHist) {
    let mut cum = 0u64;
    let mut total_count = hist.count;
    for idx in 0..LatencyHist::NUM_BUCKETS {
        cum = cum.saturating_add(hist.buckets[idx]);
        match LatencyHist::bucket_upper_bound_us(idx) {
            Some(upper_us) => {
                let _ = writeln!(
                    out,
                    "{base}_bucket{{{labels},le=\"{}\"}} {cum}",
                    format_us_as_seconds(upper_us)
                );
            }
            None => {
                total_count = cum.max(hist.count);
                let _ = writeln!(out, "{base}_bucket{{{labels},le=\"+Inf\"}} {total_count}");
            }
        }
    }
    let _ = writeln!(
        out,
        "{base}_sum{{{labels}}} {}",
        format_us_as_seconds(hist.sum_us)
    );
    let _ = writeln!(out, "{base}_count{{{labels}}} {total_count}");
}

/// Format a single live pool's [`StatusInfo`] as Prometheus text exposition.
pub fn format_prometheus_status(info: &StatusInfo) -> String {
    format_prometheus(&[PromPool::Online(info)])
}

/// Format a list of [`PoolSummary`] entries (from `--all` or stopped/unreachable
/// single-pool views) as a single valid Prometheus text exposition with zero
/// duplicate `# HELP` or `# TYPE` declarations.
pub fn format_prometheus_summaries(summaries: &[PoolSummary]) -> String {
    let pools: Vec<PromPool<'_>> = summaries
        .iter()
        .map(|s| match s.live {
            Some(ref info) => PromPool::Online(info),
            None => PromPool::Offline {
                name: &s.name,
                guid: s.guid,
                needs_attention: s.exit_code != ExitClass::Ok,
            },
        })
        .collect();
    format_prometheus(&pools)
}

/// Format one or more [`PromPool`]s into a single valid Prometheus text
/// exposition document.
pub fn format_prometheus(pools: &[PromPool<'_>]) -> String {
    if pools.is_empty() {
        return String::new();
    }

    let mut out = String::new();

    // ---- 1. Pool-level liveness & attention gauges (all pools) ----
    write_family_header(
        &mut out,
        "ferraid_pool_online",
        "Whether the Ferraid pool daemon is currently online (1) or stopped/unreachable (0).",
        "gauge",
    );
    for p in pools {
        match *p {
            PromPool::Online(info) => {
                let lbl = pool_labels(&info.status.array_name, info.status.array_guid);
                let _ = writeln!(out, "ferraid_pool_online{{{lbl}}} 1");
            }
            PromPool::Offline { name, guid, .. } => {
                let lbl = pool_labels(name, guid);
                let _ = writeln!(out, "ferraid_pool_online{{{lbl}}} 0");
            }
        }
    }

    write_family_header(
        &mut out,
        "ferraid_pool_needs_attention",
        "Whether the pool requires operator attention (1 = exit code 2, 0 = healthy).",
        "gauge",
    );
    for p in pools {
        match *p {
            PromPool::Online(info) => {
                let lbl = pool_labels(&info.status.array_name, info.status.array_guid);
                let val = u8::from(info.status.needs_attention());
                let _ = writeln!(out, "ferraid_pool_needs_attention{{{lbl}}} {val}");
            }
            PromPool::Offline {
                name,
                guid,
                needs_attention,
            } => {
                let lbl = pool_labels(name, guid);
                let val = u8::from(needs_attention);
                let _ = writeln!(out, "ferraid_pool_needs_attention{{{lbl}}} {val}");
            }
        }
    }

    let online: Vec<&StatusInfo> = pools
        .iter()
        .filter_map(|p| match *p {
            PromPool::Online(info) => Some(info),
            PromPool::Offline { .. } => None,
        })
        .collect();
    if online.is_empty() {
        return out;
    }

    // ---- 2. Online pool-level state & geometry gauges ----
    write_family_header(
        &mut out,
        "ferraid_pool_state",
        "Current pool operational state (1 for active state, 0 otherwise).",
        "gauge",
    );
    for info in &online {
        let lbl = pool_labels(&info.status.array_name, info.status.array_guid);
        for candidate in [
            ArrayState::Healthy,
            ArrayState::Degraded,
            ArrayState::Rebuilding,
            ArrayState::Recovering,
        ] {
            let v = u8::from(info.status.state == candidate);
            let _ = writeln!(
                out,
                "ferraid_pool_state{{{lbl},state=\"{}\"}} {v}",
                candidate.name()
            );
        }
    }

    write_family_header(
        &mut out,
        "ferraid_pool_config_seqno",
        "Latest committed pool configuration sequence number.",
        "gauge",
    );
    for info in &online {
        let lbl = pool_labels(&info.status.array_name, info.status.array_guid);
        let _ = writeln!(
            out,
            "ferraid_pool_config_seqno{{{lbl}}} {}",
            info.status.config_seqno
        );
    }

    write_family_header(
        &mut out,
        "ferraid_pool_uptime_seconds",
        "Pool worker daemon uptime in seconds.",
        "gauge",
    );
    for info in &online {
        let lbl = pool_labels(&info.status.array_name, info.status.array_guid);
        let _ = writeln!(
            out,
            "ferraid_pool_uptime_seconds{{{lbl}}} {}",
            format_ms_as_seconds(info.uptime_ms)
        );
    }

    write_family_header(
        &mut out,
        "ferraid_pool_dirty_regions",
        "Number of write-intent regions currently marked dirty across parity disks.",
        "gauge",
    );
    for info in &online {
        let lbl = pool_labels(&info.status.array_name, info.status.array_guid);
        let _ = writeln!(
            out,
            "ferraid_pool_dirty_regions{{{lbl}}} {}",
            info.status.dirty_regions
        );
    }

    write_family_header(
        &mut out,
        "ferraid_pool_region_size_bytes",
        "Write-intent dirty-region size in bytes.",
        "gauge",
    );
    for info in &online {
        let lbl = pool_labels(&info.status.array_name, info.status.array_guid);
        let _ = writeln!(
            out,
            "ferraid_pool_region_size_bytes{{{lbl}}} {}",
            info.status.region_size
        );
    }

    write_family_header(
        &mut out,
        "ferraid_pool_parity_cover_bytes",
        "Parity coverage extent in bytes.",
        "gauge",
    );
    for info in &online {
        let lbl = pool_labels(&info.status.array_name, info.status.array_guid);
        let _ = writeln!(
            out,
            "ferraid_pool_parity_cover_bytes{{{lbl}}} {}",
            info.status.parity_cover
        );
    }

    write_family_header(
        &mut out,
        "ferraid_pool_warnings",
        "Number of active structured operational warnings on the pool.",
        "gauge",
    );
    for info in &online {
        let lbl = pool_labels(&info.status.array_name, info.status.array_guid);
        let _ = writeln!(
            out,
            "ferraid_pool_warnings{{{lbl}}} {}",
            info.status.warnings.len()
        );
    }

    write_family_header(
        &mut out,
        "ferraid_pool_read_only",
        "Whether the pool is served strictly read-only (1) or read-write (0).",
        "gauge",
    );
    for info in &online {
        let lbl = pool_labels(&info.status.array_name, info.status.array_guid);
        let _ = writeln!(
            out,
            "ferraid_pool_read_only{{{lbl}}} {}",
            u8::from(info.status.read_only)
        );
    }

    // ---- 3. Array-wide cumulative I/O counters ----
    write_family_header(
        &mut out,
        "ferraid_array_io_ops_total",
        "Cumulative array I/O operations by layer and operation type.",
        "counter",
    );
    for info in &online {
        let lbl = pool_labels(&info.status.array_name, info.status.array_guid);
        let s = &info.status.stats;
        let _ = writeln!(
            out,
            "ferraid_array_io_ops_total{{{lbl},layer=\"guest\",op=\"read\"}} {}",
            s.guest_reads
        );
        let _ = writeln!(
            out,
            "ferraid_array_io_ops_total{{{lbl},layer=\"guest\",op=\"write\"}} {}",
            s.guest_writes
        );
        let _ = writeln!(
            out,
            "ferraid_array_io_ops_total{{{lbl},layer=\"physical\",op=\"read\"}} {}",
            s.dev_reads
        );
        let _ = writeln!(
            out,
            "ferraid_array_io_ops_total{{{lbl},layer=\"physical\",op=\"write\"}} {}",
            s.dev_writes
        );
        let _ = writeln!(
            out,
            "ferraid_array_io_ops_total{{{lbl},layer=\"physical\",op=\"flush\"}} {}",
            s.dev_flushes
        );
        let _ = writeln!(
            out,
            "ferraid_array_io_ops_total{{{lbl},layer=\"intent\",op=\"write\"}} {}",
            s.intent_writes
        );
    }

    write_family_header(
        &mut out,
        "ferraid_array_io_bytes_total",
        "Cumulative array I/O bytes transferred by layer and operation type.",
        "counter",
    );
    for info in &online {
        let lbl = pool_labels(&info.status.array_name, info.status.array_guid);
        let s = &info.status.stats;
        let _ = writeln!(
            out,
            "ferraid_array_io_bytes_total{{{lbl},layer=\"guest\",op=\"read\"}} {}",
            s.guest_read_bytes
        );
        let _ = writeln!(
            out,
            "ferraid_array_io_bytes_total{{{lbl},layer=\"guest\",op=\"write\"}} {}",
            s.guest_write_bytes
        );
        let _ = writeln!(
            out,
            "ferraid_array_io_bytes_total{{{lbl},layer=\"physical\",op=\"read\"}} {}",
            s.dev_read_bytes
        );
        let _ = writeln!(
            out,
            "ferraid_array_io_bytes_total{{{lbl},layer=\"physical\",op=\"write\"}} {}",
            s.dev_write_bytes
        );
        let _ = writeln!(
            out,
            "ferraid_array_io_bytes_total{{{lbl},layer=\"intent\",op=\"write\"}} {}",
            s.intent_write_bytes
        );
    }

    write_family_header(
        &mut out,
        "ferraid_array_io_errors_total",
        "Cumulative array I/O errors by operation type.",
        "counter",
    );
    for info in &online {
        let lbl = pool_labels(&info.status.array_name, info.status.array_guid);
        let s = &info.status.stats;
        let _ = writeln!(
            out,
            "ferraid_array_io_errors_total{{{lbl},op=\"read\"}} {}",
            s.read_errors
        );
        let _ = writeln!(
            out,
            "ferraid_array_io_errors_total{{{lbl},op=\"write\"}} {}",
            s.write_errors
        );
        let _ = writeln!(
            out,
            "ferraid_array_io_errors_total{{{lbl},op=\"intent\"}} {}",
            s.intent_errors
        );
    }

    // ---- 4. Per-member disk gauges & counters ----
    let has_any_member = online.iter().any(|info| !info.status.members.is_empty());
    if has_any_member {
        write_family_header(
            &mut out,
            "ferraid_disk_healthy",
            "Whether a member disk is currently healthy (1) or non-healthy (0).",
            "gauge",
        );
        for info in &online {
            let plbl = pool_labels(&info.status.array_name, info.status.array_guid);
            for m in &info.status.members {
                let dlbl = disk_labels(&plbl, m);
                let _ = writeln!(
                    out,
                    "ferraid_disk_healthy{{{dlbl}}} {}",
                    u8::from(m.health == DiskHealth::Healthy)
                );
            }
        }

        write_family_header(
            &mut out,
            "ferraid_disk_size_bytes",
            "Usable size of a member disk in bytes.",
            "gauge",
        );
        for info in &online {
            let plbl = pool_labels(&info.status.array_name, info.status.array_guid);
            for m in &info.status.members {
                let dlbl = disk_labels(&plbl, m);
                let _ = writeln!(out, "ferraid_disk_size_bytes{{{dlbl}}} {}", m.size_bytes);
            }
        }

        write_family_header(
            &mut out,
            "ferraid_disk_io_ops_total",
            "Cumulative physical I/O operations on a member disk.",
            "counter",
        );
        for info in &online {
            let plbl = pool_labels(&info.status.array_name, info.status.array_guid);
            for m in &info.status.members {
                let dlbl = disk_labels(&plbl, m);
                let _ = writeln!(
                    out,
                    "ferraid_disk_io_ops_total{{{dlbl},op=\"read\"}} {}",
                    m.metrics.dev_reads
                );
                let _ = writeln!(
                    out,
                    "ferraid_disk_io_ops_total{{{dlbl},op=\"write\"}} {}",
                    m.metrics.dev_writes
                );
                let _ = writeln!(
                    out,
                    "ferraid_disk_io_ops_total{{{dlbl},op=\"flush\"}} {}",
                    m.metrics.dev_flushes
                );
            }
        }

        write_family_header(
            &mut out,
            "ferraid_disk_io_bytes_total",
            "Cumulative physical I/O bytes transferred on a member disk.",
            "counter",
        );
        for info in &online {
            let plbl = pool_labels(&info.status.array_name, info.status.array_guid);
            for m in &info.status.members {
                let dlbl = disk_labels(&plbl, m);
                let _ = writeln!(
                    out,
                    "ferraid_disk_io_bytes_total{{{dlbl},op=\"read\"}} {}",
                    m.metrics.dev_read_bytes
                );
                let _ = writeln!(
                    out,
                    "ferraid_disk_io_bytes_total{{{dlbl},op=\"write\"}} {}",
                    m.metrics.dev_write_bytes
                );
            }
        }

        write_family_header(
            &mut out,
            "ferraid_disk_io_errors_total",
            "Cumulative I/O errors observed on a member disk.",
            "counter",
        );
        for info in &online {
            let plbl = pool_labels(&info.status.array_name, info.status.array_guid);
            for m in &info.status.members {
                let dlbl = disk_labels(&plbl, m);
                let _ = writeln!(
                    out,
                    "ferraid_disk_io_errors_total{{{dlbl},op=\"read\"}} {}",
                    m.metrics.read_errors
                );
                let _ = writeln!(
                    out,
                    "ferraid_disk_io_errors_total{{{dlbl},op=\"write\"}} {}",
                    m.metrics.write_errors
                );
                let _ = writeln!(
                    out,
                    "ferraid_disk_io_errors_total{{{dlbl},op=\"intent\"}} {}",
                    m.metrics.intent_errors
                );
            }
        }
    }

    // ---- 5. Latency histograms (`LatencyHist::bucket_upper_bound_us`) ----
    let has_any_vdev = online.iter().any(|info| !info.vdevs.is_empty());
    if has_any_vdev {
        write_family_header(
            &mut out,
            "ferraid_vdev_guest_io_duration_seconds",
            "End-to-end guest I/O request latency histogram per data vdev in seconds.",
            "histogram",
        );
        for info in &online {
            let plbl = pool_labels(&info.status.array_name, info.status.array_guid);
            for v in &info.vdevs {
                let vlbl = escape_prom_label_value(&v.label);
                write_histogram_samples(
                    &mut out,
                    "ferraid_vdev_guest_io_duration_seconds",
                    &format!("{plbl},vdev=\"{vlbl}\",op=\"read\""),
                    &v.guest_read_lat,
                );
                write_histogram_samples(
                    &mut out,
                    "ferraid_vdev_guest_io_duration_seconds",
                    &format!("{plbl},vdev=\"{vlbl}\",op=\"write\""),
                    &v.guest_write_lat,
                );
            }
        }
    }

    let has_any_disk_os = online
        .iter()
        .any(|info| !info.disk_os.is_empty() && !info.status.members.is_empty());
    if has_any_disk_os {
        write_family_header(
            &mut out,
            "ferraid_disk_io_duration_seconds",
            "Physical disk and intent-log I/O latency histogram per member disk in seconds.",
            "histogram",
        );
        for info in &online {
            let plbl = pool_labels(&info.status.array_name, info.status.array_guid);
            for (m, os) in info.status.members.iter().zip(&info.disk_os) {
                let dlbl = disk_labels(&plbl, m);
                write_histogram_samples(
                    &mut out,
                    "ferraid_disk_io_duration_seconds",
                    &format!("{dlbl},op=\"read\""),
                    &os.lat.dev_read_hist(),
                );
                write_histogram_samples(
                    &mut out,
                    "ferraid_disk_io_duration_seconds",
                    &format!("{dlbl},op=\"write\""),
                    &os.lat.dev_write_hist(),
                );
                let flush_hist = os.lat.data.flush.merge(&os.lat.parity.flush);
                write_histogram_samples(
                    &mut out,
                    "ferraid_disk_io_duration_seconds",
                    &format!("{dlbl},op=\"flush\""),
                    &flush_hist,
                );
                if m.role == MemberRole::Parity {
                    write_histogram_samples(
                        &mut out,
                        "ferraid_disk_io_duration_seconds",
                        &format!("{dlbl},op=\"intent\""),
                        &os.lat.intent.combined(),
                    );
                }
            }
        }
    }

    // ---- 6. Active background jobs (when present) ----
    let has_any_op = online.iter().any(|info| !info.status.ops.is_empty());
    if has_any_op {
        write_family_header(
            &mut out,
            "ferraid_job_progress_ratio",
            "Progress ratio (0.0 to 1.0) of an active background operation.",
            "gauge",
        );
        for info in &online {
            let plbl = pool_labels(&info.status.array_name, info.status.array_guid);
            for op in &info.status.ops {
                let ratio = match &op.snapshot {
                    LiveJobSnapshot::Recovery(r) if r.total_bytes > 0 => {
                        let done = r
                            .bytes_rewritten
                            .saturating_add(r.unrecoverable_bytes)
                            .min(r.total_bytes);
                        (done as f64) / (r.total_bytes as f64)
                    }
                    _ => {
                        let p = op.progress();
                        if p.total == 0 {
                            if p.done { 1.0 } else { 0.0 }
                        } else {
                            (p.cursor.min(p.total) as f64) / (p.total as f64)
                        }
                    }
                };
                let _ = writeln!(
                    out,
                    "ferraid_job_progress_ratio{{{plbl},job=\"{}\"}} {:.6}",
                    op.kind().name(),
                    ratio
                );
            }
        }
    }

    // ---- 7. Persisted last scrub/verify summary (when present) ----
    let sweeps: Vec<(&StatusInfo, &LastSweepSummary)> = online
        .iter()
        .filter_map(|info| info.last_sweep.as_ref().map(|s| (*info, s)))
        .collect();
    if !sweeps.is_empty() {
        write_family_header(
            &mut out,
            "ferraid_last_sweep_timestamp_seconds",
            "Unix timestamp (seconds) when the last scrub or verify sweep finished.",
            "gauge",
        );
        for &(info, sw) in &sweeps {
            let plbl = pool_labels(&info.status.array_name, info.status.array_guid);
            let _ = writeln!(
                out,
                "ferraid_last_sweep_timestamp_seconds{{{plbl},op=\"{}\",state=\"{}\"}} {}",
                sw.op.name(),
                sw.terminal.as_str(),
                format_ms_as_seconds(sw.finished_at_unix_ms)
            );
        }

        write_family_header(
            &mut out,
            "ferraid_last_sweep_clean_bytes",
            "Clean bytes verified in the last completed scrub or verify sweep.",
            "gauge",
        );
        for &(info, sw) in &sweeps {
            let plbl = pool_labels(&info.status.array_name, info.status.array_guid);
            let _ = writeln!(
                out,
                "ferraid_last_sweep_clean_bytes{{{plbl},op=\"{}\"}} {}",
                sw.op.name(),
                sw.clean_bytes
            );
        }

        if sweeps.iter().any(|(_, sw)| sw.op == OpKind::Verify) {
            write_family_header(
                &mut out,
                "ferraid_last_sweep_mismatched_bytes",
                "Mismatched bytes detected in the last completed verify sweep.",
                "gauge",
            );
            for &(info, sw) in &sweeps {
                if sw.op == OpKind::Verify {
                    let plbl = pool_labels(&info.status.array_name, info.status.array_guid);
                    let _ = writeln!(
                        out,
                        "ferraid_last_sweep_mismatched_bytes{{{plbl}}} {}",
                        sw.mismatched_bytes
                    );
                }
            }
        }

        if sweeps.iter().any(|(_, sw)| sw.op == OpKind::Scrub) {
            write_family_header(
                &mut out,
                "ferraid_last_sweep_repaired_parity",
                "Inconsistent chunks repaired in the last completed scrub sweep.",
                "gauge",
            );
            for &(info, sw) in &sweeps {
                if sw.op == OpKind::Scrub {
                    let plbl = pool_labels(&info.status.array_name, info.status.array_guid);
                    let _ = writeln!(
                        out,
                        "ferraid_last_sweep_repaired_parity{{{plbl}}} {}",
                        sw.repaired_parity
                    );
                }
            }

            write_family_header(
                &mut out,
                "ferraid_last_sweep_repaired_bytes",
                "Inconsistent bytes repaired in the last completed scrub sweep.",
                "gauge",
            );
            for &(info, sw) in &sweeps {
                if sw.op == OpKind::Scrub {
                    let plbl = pool_labels(&info.status.array_name, info.status.array_guid);
                    let _ = writeln!(
                        out,
                        "ferraid_last_sweep_repaired_bytes{{{plbl}}} {}",
                        sw.repaired_bytes
                    );
                }
            }
        }
    }

    out
}

#[cfg(test)]
mod tests {
    use std::collections::{BTreeMap, BTreeSet};

    use super::*;
    use crate::test_support::{sample_status_info, with_boot_uptime, with_vdev_count};
    use ferraid_core::array::{OpUnit, Progress, RecoveryReport};
    use ferraid_proto::status::{JobTerminalState, LastSweepSummary, OpProgress};
    use ferraid_proto::telemetry::{DevIoClassHist, DiskOsSnapshot};

    /// Strict Prometheus text exposition validator verifying:
    /// - Zero duplicate `# HELP` or `# TYPE` per metric family.
    /// - Every `# TYPE` follows its `# HELP` before samples of that family.
    /// - Every histogram series has 24 buckets ending in `le="+Inf"`,
    ///   monotonically non-decreasing cumulative counts, `+Inf == _count`,
    ///   and a matching `_sum`.
    fn validate_prometheus_text(text: &str) {
        let mut seen_help = BTreeSet::new();
        let mut seen_type: BTreeMap<String, String> = BTreeMap::new();
        let mut seen_sample_families = BTreeSet::new();

        // Map (base_name, series_labels_without_le) -> (Vec<(le, count)>, Option<sum>, Option<count>)
        type HistSeries = (Vec<(String, u64)>, Option<f64>, Option<u64>);
        let mut hists: BTreeMap<(String, String), HistSeries> = BTreeMap::new();

        for (lineno, line) in text.lines().enumerate() {
            let lineno = lineno + 1;
            assert!(!line.is_empty(), "unexpected empty line at {lineno}");
            if let Some(rest) = line.strip_prefix("# HELP ") {
                let (family, desc) = rest
                    .split_once(' ')
                    .unwrap_or_else(|| panic!("malformed # HELP at line {lineno}: {line}"));
                assert!(!desc.is_empty(), "empty # HELP desc at line {lineno}");
                assert!(
                    seen_help.insert(family.to_string()),
                    "duplicate # HELP for family {family} at line {lineno}"
                );
                assert!(
                    !seen_sample_families.contains(family),
                    "# HELP for {family} emitted after sample at line {lineno}"
                );
                continue;
            }
            if let Some(rest) = line.strip_prefix("# TYPE ") {
                let (family, kind) = rest
                    .split_once(' ')
                    .unwrap_or_else(|| panic!("malformed # TYPE at line {lineno}: {line}"));
                assert!(
                    matches!(kind, "gauge" | "counter" | "histogram" | "summary"),
                    "invalid metric type {kind} at line {lineno}"
                );
                assert!(
                    seen_type
                        .insert(family.to_string(), kind.to_string())
                        .is_none(),
                    "duplicate # TYPE for family {family} at line {lineno}"
                );
                assert!(
                    !seen_sample_families.contains(family),
                    "# TYPE for {family} emitted after sample at line {lineno}"
                );
                continue;
            }

            // Sample line: `<metric>{<labels>} <value>`
            let brace_open = line
                .find('{')
                .unwrap_or_else(|| panic!("sample missing labels at line {lineno}: {line}"));
            let brace_close = line
                .rfind('}')
                .unwrap_or_else(|| panic!("sample missing closing brace at line {lineno}: {line}"));
            let metric = &line[..brace_open];
            let labels = &line[brace_open + 1..brace_close];
            let val_str = line[brace_close + 1..].trim();
            assert!(
                !val_str.is_empty(),
                "missing sample value at line {lineno}: {line}"
            );

            // Validate escaped label values (no unescaped inner quotes or newlines).
            assert!(!labels.contains('\n'), "raw newline in labels at {lineno}");

            let family = metric
                .strip_suffix("_bucket")
                .or_else(|| metric.strip_suffix("_sum"))
                .or_else(|| metric.strip_suffix("_count"))
                .filter(|base| seen_type.get(*base).is_some_and(|t| t == "histogram"))
                .unwrap_or(metric);
            assert!(
                seen_help.contains(family) && seen_type.contains_key(family),
                "sample for undeclared family {family} at line {lineno}: {line}"
            );
            seen_sample_families.insert(family.to_string());

            if let Some(base) = metric.strip_suffix("_bucket") {
                let (series_lbl, le_part) = labels
                    .rsplit_once(",le=\"")
                    .unwrap_or_else(|| panic!("bucket missing le label at {lineno}: {line}"));
                let le = le_part
                    .strip_suffix('"')
                    .unwrap_or_else(|| panic!("unterminated le quote at {lineno}: {line}"));
                let count: u64 = val_str
                    .parse()
                    .unwrap_or_else(|_| panic!("non-integer bucket count at {lineno}: {line}"));
                hists
                    .entry((base.to_string(), series_lbl.to_string()))
                    .or_default()
                    .0
                    .push((le.to_string(), count));
            } else if let Some(base) = metric.strip_suffix("_sum")
                && seen_type.get(base).is_some_and(|t| t == "histogram")
            {
                let sum: f64 = val_str
                    .parse()
                    .unwrap_or_else(|_| panic!("non-float histogram sum at {lineno}: {line}"));
                let entry = hists
                    .entry((base.to_string(), labels.to_string()))
                    .or_default();
                assert!(entry.1.is_none(), "duplicate _sum for {base}{{{labels}}}");
                entry.1 = Some(sum);
            } else if let Some(base) = metric.strip_suffix("_count")
                && seen_type.get(base).is_some_and(|t| t == "histogram")
            {
                let count: u64 = val_str
                    .parse()
                    .unwrap_or_else(|_| panic!("non-integer histogram count at {lineno}: {line}"));
                let entry = hists
                    .entry((base.to_string(), labels.to_string()))
                    .or_default();
                assert!(entry.2.is_none(), "duplicate _count for {base}{{{labels}}}");
                entry.2 = Some(count);
            } else {
                let _: f64 = val_str
                    .parse()
                    .unwrap_or_else(|_| panic!("non-numeric sample value at {lineno}: {line}"));
            }
        }

        // Every declared histogram series must have 24 monotonic buckets + +Inf == _count + _sum.
        assert!(!hists.is_empty(), "expected at least one histogram series");
        for ((base, lbl), (buckets, sum_opt, count_opt)) in &hists {
            assert_eq!(
                buckets.len(),
                LatencyHist::NUM_BUCKETS,
                "{base}{{{lbl}}} expected {} buckets, got {}",
                LatencyHist::NUM_BUCKETS,
                buckets.len()
            );
            assert_eq!(
                buckets.last().map(|(le, _)| le.as_str()),
                Some("+Inf"),
                "{base}{{{lbl}}} last bucket must be +Inf"
            );
            for pair in buckets.windows(2) {
                assert!(
                    pair[0].1 <= pair[1].1,
                    "{base}{{{lbl}}} non-monotonic cumulative buckets: {:?} -> {:?}",
                    pair[0],
                    pair[1]
                );
            }
            let inf_count = buckets.last().unwrap().1;
            assert_eq!(
                *count_opt,
                Some(inf_count),
                "{base}{{{lbl}}} +Inf bucket ({inf_count}) must equal _count ({count_opt:?})"
            );
            assert!(sum_opt.is_some(), "{base}{{{lbl}}} missing _sum");
        }
    }

    #[test]
    fn prometheus_formatter_valid_across_multi_pool_histograms_sweeps_and_escaping() {
        let mut p1 = with_vdev_count(
            with_boot_uptime(
                sample_status_info("tank \"main\"\\1\nline", Guid([0x11; 16])),
                1,
                42_500,
            ),
            1,
            1 << 30,
        );
        p1.vdevs[0].guest_read_lat.record_us(1); // bucket 0 (< 2 us)
        p1.vdevs[0].guest_read_lat.record_us(150); // bucket 7 (< 256 us)
        p1.vdevs[0].guest_read_lat.record_us(10_000_000); // bucket 23 (+Inf)
        let mut d_hist = DevIoClassHist::default();
        d_hist.data.write.record_us(500);
        p1.disk_os[0] = DiskOsSnapshot {
            lat: d_hist,
            last_error_age_ms: None,
        };
        p1.last_sweep = Some(LastSweepSummary {
            op: OpKind::Scrub,
            finished_at_unix_ms: 1_750_000_000_250,
            duration_ms: 12_000,
            clean_bytes: 64 << 20,
            mismatched_bytes: 0,
            repaired_parity: 1,
            repaired_bytes: 256 << 10,
            terminal: JobTerminalState::Succeeded,
        });

        let mut p2 = with_vdev_count(
            with_boot_uptime(sample_status_info("backup", Guid([0x22; 16])), 2, 99_000),
            1,
            2 << 30,
        );
        p2.status.ops.push(OpProgress {
            boot_id: 2,
            job_id: 1,
            snapshot: LiveJobSnapshot::Recovery(RecoveryReport {
                progress: Progress {
                    kind: OpKind::Recovery,
                    unit: OpUnit::Regions,
                    cursor: 0,
                    total: 4,
                    done: false,
                },
                bytes_rewritten: 256,
                unrecoverable_bytes: 0,
                total_bytes: 1024,
                was_clean: false,
            }),
            paused: false,
            elapsed_ms: 500,
            rate: Default::default(),
            cancellable: false,
        });
        p2.last_sweep = Some(LastSweepSummary {
            op: OpKind::Verify,
            finished_at_unix_ms: 1_750_000_100_000,
            duration_ms: 5_000,
            clean_bytes: 32 << 20,
            mismatched_bytes: 4096,
            repaired_parity: 0,
            repaired_bytes: 0,
            terminal: JobTerminalState::Succeeded,
        });

        let text = format_prometheus(&[
            PromPool::Online(&p1),
            PromPool::Online(&p2),
            PromPool::Offline {
                name: "cold",
                guid: Guid([0x33; 16]),
                needs_attention: true,
            },
        ]);

        validate_prometheus_text(&text);

        // Escaped label values must appear cleanly on one line.
        assert!(
            text.contains(r#"pool="tank \"main\"\\1\nline""#),
            "escaped pool label missing:\n{text}"
        );
        // Verify exact cumulative bucket counts for p1 guest_read_lat (1us, 150us, 10s).
        assert!(text.contains(
            r#"ferraid_vdev_guest_io_duration_seconds_bucket{pool="tank \"main\"\\1\nline",pool_guid="11111111111111111111111111111111",vdev="data-0",op="read",le="0.000002"} 1"#
        ));
        assert!(text.contains(
            r#"ferraid_vdev_guest_io_duration_seconds_bucket{pool="tank \"main\"\\1\nline",pool_guid="11111111111111111111111111111111",vdev="data-0",op="read",le="0.000256"} 2"#
        ));
        assert!(text.contains(
            r#"ferraid_vdev_guest_io_duration_seconds_bucket{pool="tank \"main\"\\1\nline",pool_guid="11111111111111111111111111111111",vdev="data-0",op="read",le="+Inf"} 3"#
        ));
        assert!(text.contains(
            r#"ferraid_vdev_guest_io_duration_seconds_sum{pool="tank \"main\"\\1\nline",pool_guid="11111111111111111111111111111111",vdev="data-0",op="read"} 10.000151"#
        ));
        assert!(text.contains(
            r#"ferraid_vdev_guest_io_duration_seconds_count{pool="tank \"main\"\\1\nline",pool_guid="11111111111111111111111111111111",vdev="data-0",op="read"} 3"#
        ));
        // Offline pool reported cleanly with online=0 and needs_attention=1.
        assert!(text.contains(
            r#"ferraid_pool_online{pool="cold",pool_guid="33333333333333333333333333333333"} 0"#
        ));
        assert!(text.contains(r#"ferraid_pool_needs_attention{pool="cold",pool_guid="33333333333333333333333333333333"} 1"#));
        // Active recovery uses smooth byte-based progress ratio (256/1024 = 0.250000).
        assert!(text.contains(
            r#"ferraid_job_progress_ratio{pool="backup",pool_guid="22222222222222222222222222222222",job="recovery"} 0.250000"#
        ));
        // Last sweep metrics for both scrub (p1) and verify (p2).
        assert!(text.contains("ferraid_last_sweep_repaired_parity{"));
        assert!(text.contains("ferraid_last_sweep_mismatched_bytes{"));

        // Active online clear emits `ferraid_job_progress_ratio{...,job="clear"}`.
        let mut p_clear = sample_status_info("grow", Guid([0x44; 16]));
        p_clear.status.ops.push(OpProgress {
            boot_id: 1,
            job_id: 7,
            snapshot: LiveJobSnapshot::Clear(ferraid_core::array::ClearReport {
                progress: Progress {
                    kind: OpKind::Clear,
                    unit: OpUnit::Bytes,
                    cursor: 768,
                    total: 1024,
                    done: false,
                },
                active_disks: 1,
                promoted_disks: 0,
                failed_disks: 0,
            }),
            elapsed_ms: 1_000,
            rate: Default::default(),
            paused: false,
            cancellable: false,
        });
        let clear_prom = format_prometheus_status(&p_clear);
        assert!(
            clear_prom.contains(
                r#"ferraid_job_progress_ratio{pool="grow",pool_guid="44444444444444444444444444444444",job="clear"} 0.750000"#
            ),
            "expected job=\"clear\" progress ratio:\n{clear_prom}"
        );
    }
}
