//! Prometheus / OpenMetrics text exposition (`text/plain; version=0.0.4;
//! charset=utf-8`) built directly from monotonic `DiskMetrics` counters and
//! cumulative `LatencyHist` histograms (Design 02 §6.2).
//!
//! All 11 metric families are rendered deterministically in canonical pool
//! order with strict Prometheus label escaping (`\`, `"`, `\n`) and exact
//! cumulative histogram bucket bounds (`2, 4, 8, ..., 32768, +Inf`).

use std::fmt::Write as _;

use ferraid_common::array::DiskHealth;
use ferraid_common::meta::{MemberRole, MetadataMode, ParityScheme};
use ferraid_common::status::{ArrayState, MetadataStatus, StatusInfo};
use ferraid_common::telemetry::{IoClass, LatencyHist};

/// Content-Type header value for Prometheus / OpenMetrics text exposition.
pub const PROMETHEUS_CONTENT_TYPE: &str = "text/plain; version=0.0.4; charset=utf-8";

const ALL_ARRAY_STATES: [ArrayState; 4] = [
    ArrayState::Healthy,
    ArrayState::Degraded,
    ArrayState::Rebuilding,
    ArrayState::Recovering,
];

const ALL_DISK_HEALTHS: [DiskHealth; 4] = [
    DiskHealth::Healthy,
    DiskHealth::Failed,
    DiskHealth::Absent,
    DiskHealth::Rebuilding,
];

/// Escape a Prometheus label value per the text exposition specification:
/// `\` -> `\\`, `"` -> `\"`, `\n` -> `\n`.
pub fn escape_label_value(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for ch in raw.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            other => out.push(other),
        }
    }
    out
}

fn disk_health_str(h: DiskHealth) -> &'static str {
    match h {
        DiskHealth::Healthy => "healthy",
        DiskHealth::Failed => "failed",
        DiskHealth::Absent => "absent",
        DiskHealth::Rebuilding => "rebuilding",
    }
}

fn member_role_str(role: MemberRole) -> &'static str {
    match role {
        MemberRole::Data => "data",
        MemberRole::Parity => "parity",
    }
}

fn scheme_label(info: &StatusInfo) -> &'static str {
    match info.status.parity_scheme {
        ParityScheme::NonraidPq => "nonraid_pq",
        ParityScheme::Native => {
            let parity_count = info
                .status
                .members
                .iter()
                .filter(|m| m.role == MemberRole::Parity)
                .count();
            match parity_count {
                0 => "native",
                1 => "native_xor",
                _ => "native_rs",
            }
        }
    }
}

fn meta_mode_label(mode: MetadataMode) -> &'static str {
    match mode {
        MetadataMode::ParityMeta => "parity_meta",
        MetadataMode::OffArray => "off_array",
        MetadataMode::TailAll => "tail_all",
    }
}

fn config_copies(meta: &MetadataStatus) -> usize {
    match meta {
        MetadataStatus::ParityMeta { copies, .. } => *copies,
        MetadataStatus::OffArray { config_copies, .. } => *config_copies,
        MetadataStatus::LegacyTailAll { copies } => *copies,
    }
}

/// Emit cumulative Prometheus histogram lines (`_bucket`, `_sum`, `_count`)
/// for `hist` using `LatencyHist`'s exact upper bounds `2, 4, ..., 32768, +Inf`.
fn write_latency_histogram(
    out: &mut String,
    metric_base: &str,
    base_labels: &str,
    hist: &LatencyHist,
) {
    let mut cumulative: u64 = 0;
    for idx in 0..LatencyHist::NUM_BUCKETS {
        cumulative = cumulative.saturating_add(hist.buckets[idx]);
        match LatencyHist::bucket_upper_bound_us(idx) {
            Some(upper) => {
                let _ = writeln!(
                    out,
                    "{metric_base}_bucket{{{base_labels},le=\"{upper}\"}} {cumulative}"
                );
            }
            None => {
                // `+Inf` bucket must match total count.
                let inf_count = cumulative.max(hist.count);
                let _ = writeln!(
                    out,
                    "{metric_base}_bucket{{{base_labels},le=\"+Inf\"}} {inf_count}"
                );
            }
        }
    }
    let _ = writeln!(out, "{metric_base}_sum{{{base_labels}}} {}", hist.sum_us);
    let _ = writeln!(out, "{metric_base}_count{{{base_labels}}} {}", hist.count);
}

/// Render all 11 Prometheus metric families across all live pools.
///
/// Pools are sorted deterministically by `(array_name, array_guid)` before
/// emission so scrape output is stable across runs.
pub fn render_metrics(pools: &[StatusInfo]) -> String {
    let mut sorted: Vec<&StatusInfo> = pools.iter().collect();
    sorted.sort_by(|a, b| {
        a.status
            .array_name
            .cmp(&b.status.array_name)
            .then_with(|| a.status.array_guid.cmp(&b.status.array_guid))
    });

    let mut out = String::with_capacity(4096usize.saturating_mul(sorted.len().max(1)));

    // 1. ferraid_pool_info{pool,guid,scheme,meta_mode}
    out.push_str("# HELP ferraid_pool_info Static pool metadata labels (always 1).\n");
    out.push_str("# TYPE ferraid_pool_info gauge\n");
    for info in &sorted {
        let pool = escape_label_value(&info.status.array_name);
        let guid = info.status.array_guid.to_hex();
        let scheme = scheme_label(info);
        let meta_mode = meta_mode_label(info.status.metadata_mode);
        let _ = writeln!(
            out,
            "ferraid_pool_info{{pool=\"{pool}\",guid=\"{guid}\",scheme=\"{scheme}\",meta_mode=\"{meta_mode}\"}} 1"
        );
    }

    // 2. ferraid_pool_state{pool,guid,state}
    out.push_str("# HELP ferraid_pool_state Current pool state indicator (1 for active state, 0 otherwise).\n");
    out.push_str("# TYPE ferraid_pool_state gauge\n");
    for info in &sorted {
        let pool = escape_label_value(&info.status.array_name);
        let guid = info.status.array_guid.to_hex();
        for st in ALL_ARRAY_STATES {
            let val = u8::from(info.status.state == st);
            let _ = writeln!(
                out,
                "ferraid_pool_state{{pool=\"{pool}\",guid=\"{guid}\",state=\"{}\"}} {val}",
                st.name()
            );
        }
    }

    // 3a. ferraid_pool_dirty_regions{pool,guid}
    out.push_str(
        "# HELP ferraid_pool_dirty_regions Write-intent regions currently marked dirty.\n",
    );
    out.push_str("# TYPE ferraid_pool_dirty_regions gauge\n");
    for info in &sorted {
        let pool = escape_label_value(&info.status.array_name);
        let guid = info.status.array_guid.to_hex();
        let _ = writeln!(
            out,
            "ferraid_pool_dirty_regions{{pool=\"{pool}\",guid=\"{guid}\"}} {}",
            info.status.dirty_regions
        );
    }

    // 3b. ferraid_pool_intent_degraded{pool,guid}
    out.push_str("# HELP ferraid_pool_intent_degraded 1 if an off-array intent log is degraded, 0 otherwise.\n");
    out.push_str("# TYPE ferraid_pool_intent_degraded gauge\n");
    for info in &sorted {
        let pool = escape_label_value(&info.status.array_name);
        let guid = info.status.array_guid.to_hex();
        let val = u8::from(info.status.intent_degraded);
        let _ = writeln!(
            out,
            "ferraid_pool_intent_degraded{{pool=\"{pool}\",guid=\"{guid}\"}} {val}"
        );
    }

    // 3c. ferraid_pool_config_copies{pool,guid}
    out.push_str("# HELP ferraid_pool_config_copies Number of active mirrored configuration copies for the pool.\n");
    out.push_str("# TYPE ferraid_pool_config_copies gauge\n");
    for info in &sorted {
        let pool = escape_label_value(&info.status.array_name);
        let guid = info.status.array_guid.to_hex();
        let copies = config_copies(&info.status.metadata);
        let _ = writeln!(
            out,
            "ferraid_pool_config_copies{{pool=\"{pool}\",guid=\"{guid}\"}} {copies}"
        );
    }

    // 4. ferraid_disk_health{pool,guid,disk,role,slot,health}
    out.push_str("# HELP ferraid_disk_health Per-disk live health indicator (1 for active state, 0 otherwise).\n");
    out.push_str("# TYPE ferraid_disk_health gauge\n");
    for info in &sorted {
        let pool = escape_label_value(&info.status.array_name);
        let guid = info.status.array_guid.to_hex();
        for m in &info.status.members {
            let disk = escape_label_value(&m.name);
            let role = member_role_str(m.role);
            let slot = m.slot.map(|s| s.to_string()).unwrap_or_default();
            for h in ALL_DISK_HEALTHS {
                let val = u8::from(m.health == h);
                let _ = writeln!(
                    out,
                    "ferraid_disk_health{{pool=\"{pool}\",guid=\"{guid}\",disk=\"{disk}\",role=\"{role}\",slot=\"{slot}\",health=\"{}\"}} {val}",
                    disk_health_str(h)
                );
            }
        }
    }

    // 5. ferraid_disk_io_ops_total{pool,guid,disk,role,layer,op}
    out.push_str("# HELP ferraid_disk_io_ops_total Cumulative disk IO operations by layer (guest, dev, intent) and operation.\n");
    out.push_str("# TYPE ferraid_disk_io_ops_total counter\n");
    for info in &sorted {
        let pool = escape_label_value(&info.status.array_name);
        let guid = info.status.array_guid.to_hex();
        for m in &info.status.members {
            let disk = escape_label_value(&m.name);
            let role = member_role_str(m.role);
            let dm = &m.metrics;

            if m.role == MemberRole::Data || dm.guest_reads > 0 || dm.guest_writes > 0 {
                let _ = writeln!(
                    out,
                    "ferraid_disk_io_ops_total{{pool=\"{pool}\",guid=\"{guid}\",disk=\"{disk}\",role=\"{role}\",layer=\"guest\",op=\"read\"}} {}",
                    dm.guest_reads
                );
                let _ = writeln!(
                    out,
                    "ferraid_disk_io_ops_total{{pool=\"{pool}\",guid=\"{guid}\",disk=\"{disk}\",role=\"{role}\",layer=\"guest\",op=\"write\"}} {}",
                    dm.guest_writes
                );
            }

            let _ = writeln!(
                out,
                "ferraid_disk_io_ops_total{{pool=\"{pool}\",guid=\"{guid}\",disk=\"{disk}\",role=\"{role}\",layer=\"dev\",op=\"read\"}} {}",
                dm.dev_reads
            );
            let _ = writeln!(
                out,
                "ferraid_disk_io_ops_total{{pool=\"{pool}\",guid=\"{guid}\",disk=\"{disk}\",role=\"{role}\",layer=\"dev\",op=\"write\"}} {}",
                dm.dev_writes
            );
            let _ = writeln!(
                out,
                "ferraid_disk_io_ops_total{{pool=\"{pool}\",guid=\"{guid}\",disk=\"{disk}\",role=\"{role}\",layer=\"dev\",op=\"flush\"}} {}",
                dm.dev_flushes
            );

            if m.role == MemberRole::Parity
                || dm.intent_reads > 0
                || dm.intent_writes > 0
                || dm.intent_flushes > 0
            {
                let _ = writeln!(
                    out,
                    "ferraid_disk_io_ops_total{{pool=\"{pool}\",guid=\"{guid}\",disk=\"{disk}\",role=\"{role}\",layer=\"intent\",op=\"read\"}} {}",
                    dm.intent_reads
                );
                let _ = writeln!(
                    out,
                    "ferraid_disk_io_ops_total{{pool=\"{pool}\",guid=\"{guid}\",disk=\"{disk}\",role=\"{role}\",layer=\"intent\",op=\"write\"}} {}",
                    dm.intent_writes
                );
                let _ = writeln!(
                    out,
                    "ferraid_disk_io_ops_total{{pool=\"{pool}\",guid=\"{guid}\",disk=\"{disk}\",role=\"{role}\",layer=\"intent\",op=\"flush\"}} {}",
                    dm.intent_flushes
                );
            }
        }
    }

    // 6. ferraid_disk_io_bytes_total{pool,guid,disk,role,layer,op}
    out.push_str("# HELP ferraid_disk_io_bytes_total Cumulative disk IO bytes transferred by layer (guest, dev, intent) and operation.\n");
    out.push_str("# TYPE ferraid_disk_io_bytes_total counter\n");
    for info in &sorted {
        let pool = escape_label_value(&info.status.array_name);
        let guid = info.status.array_guid.to_hex();
        for m in &info.status.members {
            let disk = escape_label_value(&m.name);
            let role = member_role_str(m.role);
            let dm = &m.metrics;

            if m.role == MemberRole::Data || dm.guest_read_bytes > 0 || dm.guest_write_bytes > 0 {
                let _ = writeln!(
                    out,
                    "ferraid_disk_io_bytes_total{{pool=\"{pool}\",guid=\"{guid}\",disk=\"{disk}\",role=\"{role}\",layer=\"guest\",op=\"read\"}} {}",
                    dm.guest_read_bytes
                );
                let _ = writeln!(
                    out,
                    "ferraid_disk_io_bytes_total{{pool=\"{pool}\",guid=\"{guid}\",disk=\"{disk}\",role=\"{role}\",layer=\"guest\",op=\"write\"}} {}",
                    dm.guest_write_bytes
                );
            }

            let _ = writeln!(
                out,
                "ferraid_disk_io_bytes_total{{pool=\"{pool}\",guid=\"{guid}\",disk=\"{disk}\",role=\"{role}\",layer=\"dev\",op=\"read\"}} {}",
                dm.dev_read_bytes
            );
            let _ = writeln!(
                out,
                "ferraid_disk_io_bytes_total{{pool=\"{pool}\",guid=\"{guid}\",disk=\"{disk}\",role=\"{role}\",layer=\"dev\",op=\"write\"}} {}",
                dm.dev_write_bytes
            );

            if m.role == MemberRole::Parity || dm.intent_bytes > 0 {
                let _ = writeln!(
                    out,
                    "ferraid_disk_io_bytes_total{{pool=\"{pool}\",guid=\"{guid}\",disk=\"{disk}\",role=\"{role}\",layer=\"intent\",op=\"total\"}} {}",
                    dm.intent_bytes
                );
            }
        }
    }

    // 7. ferraid_disk_errors_total{pool,guid,disk,role,kind}
    out.push_str(
        "# HELP ferraid_disk_errors_total Cumulative disk and intent-log IO errors by kind.\n",
    );
    out.push_str("# TYPE ferraid_disk_errors_total counter\n");
    for info in &sorted {
        let pool = escape_label_value(&info.status.array_name);
        let guid = info.status.array_guid.to_hex();
        for m in &info.status.members {
            let disk = escape_label_value(&m.name);
            let role = member_role_str(m.role);
            let dm = &m.metrics;
            let _ = writeln!(
                out,
                "ferraid_disk_errors_total{{pool=\"{pool}\",guid=\"{guid}\",disk=\"{disk}\",role=\"{role}\",kind=\"read\"}} {}",
                dm.read_errors
            );
            let _ = writeln!(
                out,
                "ferraid_disk_errors_total{{pool=\"{pool}\",guid=\"{guid}\",disk=\"{disk}\",role=\"{role}\",kind=\"write\"}} {}",
                dm.write_errors
            );
            let _ = writeln!(
                out,
                "ferraid_disk_errors_total{{pool=\"{pool}\",guid=\"{guid}\",disk=\"{disk}\",role=\"{role}\",kind=\"transient\"}} {}",
                dm.transient_errors
            );
            let _ = writeln!(
                out,
                "ferraid_disk_errors_total{{pool=\"{pool}\",guid=\"{guid}\",disk=\"{disk}\",role=\"{role}\",kind=\"intent\"}} {}",
                dm.intent_errors
            );
        }
    }

    // 8. ferraid_disk_io_latency_microseconds_{bucket,sum,count}{pool,guid,disk,class,op,le}
    out.push_str("# HELP ferraid_disk_io_latency_microseconds Cumulative physical disk IO latency distribution in microseconds.\n");
    out.push_str("# TYPE ferraid_disk_io_latency_microseconds histogram\n");
    for info in &sorted {
        let pool = escape_label_value(&info.status.array_name);
        let guid = info.status.array_guid.to_hex();
        for (idx, m) in info.status.members.iter().enumerate() {
            let Some(os) = info.disk_os.get(idx) else {
                continue;
            };
            let disk = escape_label_value(&m.name);
            for class in IoClass::ALL {
                let ch = os.lat.class(class);
                let ops = [
                    ("read", &ch.read),
                    ("write", &ch.write),
                    ("flush", &ch.flush),
                ];
                for (op_name, hist) in ops {
                    let is_primary = match m.role {
                        MemberRole::Data => {
                            class == IoClass::Data && matches!(op_name, "read" | "write")
                        }
                        MemberRole::Parity => {
                            (class == IoClass::Parity && matches!(op_name, "read" | "write"))
                                || (class == IoClass::Intent && op_name == "write")
                        }
                    };
                    if hist.count == 0 && !is_primary {
                        continue;
                    }
                    let base = format!(
                        "pool=\"{pool}\",guid=\"{guid}\",disk=\"{disk}\",class=\"{}\",op=\"{op_name}\"",
                        class.name()
                    );
                    write_latency_histogram(
                        &mut out,
                        "ferraid_disk_io_latency_microseconds",
                        &base,
                        hist,
                    );
                }
            }
        }
    }

    // 9. ferraid_vdev_guest_latency_microseconds_{bucket,sum,count}{pool,guid,vdev,op,le}
    out.push_str("# HELP ferraid_vdev_guest_latency_microseconds Cumulative end-to-end ublk guest IO latency distribution in microseconds.\n");
    out.push_str("# TYPE ferraid_vdev_guest_latency_microseconds histogram\n");
    for info in &sorted {
        let pool = escape_label_value(&info.status.array_name);
        let guid = info.status.array_guid.to_hex();
        for vdev in &info.vdevs {
            let vdev_name = escape_label_value(&vdev.name);
            let base = format!("pool=\"{pool}\",guid=\"{guid}\",vdev=\"{vdev_name}\",op=\"all\"");
            write_latency_histogram(
                &mut out,
                "ferraid_vdev_guest_latency_microseconds",
                &base,
                &vdev.guest_lat,
            );
        }
    }

    // 10a. ferraid_job_progress_ratio{pool,guid,op}
    out.push_str("# HELP ferraid_job_progress_ratio Progress ratio (0.0 to 1.0) of active background jobs.\n");
    out.push_str("# TYPE ferraid_job_progress_ratio gauge\n");
    for info in &sorted {
        let pool = escape_label_value(&info.status.array_name);
        let guid = info.status.array_guid.to_hex();
        for job in &info.status.ops {
            let op = escape_label_value(job.kind().name());
            let p = job.progress();
            let ratio = if p.total == 0 {
                1.0
            } else {
                (p.cursor as f64 / p.total as f64).clamp(0.0, 1.0)
            };
            let _ = writeln!(
                out,
                "ferraid_job_progress_ratio{{pool=\"{pool}\",guid=\"{guid}\",op=\"{op}\"}} {ratio:.6}"
            );
        }
    }

    // 10b. ferraid_job_rate_bytes_per_second{pool,guid,op}
    out.push_str("# HELP ferraid_job_rate_bytes_per_second Sliding-window throughput in bytes/second of active background jobs.\n");
    out.push_str("# TYPE ferraid_job_rate_bytes_per_second gauge\n");
    for info in &sorted {
        let pool = escape_label_value(&info.status.array_name);
        let guid = info.status.array_guid.to_hex();
        for job in &info.status.ops {
            let op = escape_label_value(job.kind().name());
            let _ = writeln!(
                out,
                "ferraid_job_rate_bytes_per_second{{pool=\"{pool}\",guid=\"{guid}\",op=\"{op}\"}} {}",
                job.rate.bytes_per_sec
            );
        }
    }

    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use ferraid_common::array::status::{OpKind, OpUnit, Progress};
    use ferraid_common::array::{ArrayStats, ScrubReport};
    use ferraid_common::disk::DiskMetrics;
    use ferraid_common::disk_ref::DiskRef;
    use ferraid_common::meta::{Guid, MemberState};
    use ferraid_common::status::{
        ArrayStatus, LiveJobSnapshot, MemberStatus, OpProgress, VdevStatus, WindowedRate,
    };
    use ferraid_common::telemetry::{
        ArrayLiveTotals, DevIoClassHist, DiskLiveRates, DiskOsSnapshot,
    };

    #[test]
    fn label_escaping_handles_backslash_quote_and_newline() {
        assert_eq!(escape_label_value("plain-pool_1"), "plain-pool_1");
        assert_eq!(escape_label_value("a\\b\"c\nd"), "a\\\\b\\\"c\\nd");
    }

    #[test]
    fn renders_all_11_families_and_exact_cumulative_buckets() {
        let mut d0_hist = DevIoClassHist::default();
        d0_hist.record_read_us(IoClass::Data, 1); // bucket 0 -> le="2"
        d0_hist.record_read_us(IoClass::Data, 10); // bucket 3 -> le="16"
        d0_hist.record_read_us(IoClass::Data, 50_000); // bucket 15 -> le="+Inf"

        let mut guest_lat = LatencyHist::default();
        guest_lat.record_us(5); // bucket 2 -> le="8"
        guest_lat.record_us(1000); // bucket 9 -> le="1024"

        let status = StatusInfo {
            version: "0.1.0".into(),
            pid: 42,
            boot_id: 99,
            uptime_secs: 120,
            status: ArrayStatus {
                array_name: "tank\"1".into(),
                array_guid: Guid([0xab; 32]),
                config_seqno: 7,
                state: ArrayState::Degraded,
                stats: ArrayStats::default(),
                dirty_regions: 3,
                members: vec![
                    MemberStatus {
                        name: "d0".into(),
                        guid: Guid([0x01; 32]),
                        role: MemberRole::Data,
                        state: MemberState::Ok,
                        dref: DiskRef::Data(0),
                        dev_path: "/dev/sda".into(),
                        health: DiskHealth::Healthy,
                        size_bytes: 1 << 30,
                        metrics: DiskMetrics {
                            guest_reads: 100,
                            guest_writes: 50,
                            guest_read_bytes: 409_600,
                            guest_write_bytes: 204_800,
                            dev_reads: 120,
                            dev_writes: 55,
                            dev_read_bytes: 491_520,
                            dev_write_bytes: 225_280,
                            dev_flushes: 10,
                            read_errors: 1,
                            write_errors: 2,
                            transient_errors: 3,
                            intent_errors: 0,
                            ..Default::default()
                        },
                        slot: Some(1),
                        io_offset: 0,
                        failure_reason: None,
                    },
                    MemberStatus {
                        name: "p0".into(),
                        guid: Guid([0x02; 32]),
                        role: MemberRole::Parity,
                        state: MemberState::Ok,
                        dref: DiskRef::Parity(0),
                        dev_path: "/dev/sdb".into(),
                        health: DiskHealth::Failed,
                        size_bytes: 1 << 30,
                        metrics: DiskMetrics {
                            dev_reads: 30,
                            dev_writes: 60,
                            dev_read_bytes: 122_880,
                            dev_write_bytes: 245_760,
                            dev_flushes: 12,
                            intent_reads: 4,
                            intent_writes: 25,
                            intent_bytes: 102_400,
                            intent_flushes: 25,
                            intent_errors: 7,
                            ..Default::default()
                        },
                        slot: Some(0),
                        io_offset: 0,
                        failure_reason: None,
                    },
                ],
                ops: vec![OpProgress {
                    snapshot: LiveJobSnapshot::Scrub(ScrubReport {
                        progress: Progress {
                            kind: OpKind::Scrub,
                            unit: OpUnit::Granules,
                            cursor: 25,
                            total: 100,
                            done: false,
                        },
                        clean: 24,
                        repaired_parity: 1,
                        repairs: Default::default(),
                        aborted: false,
                    }),
                    elapsed_ms: 5000,
                    rate: WindowedRate {
                        bytes_per_sec: 12_345_678,
                        eta_ms: Some(15_000),
                    },
                    paused: false,
                    cancellable: true,
                }],
                last_rebuild: None,
                last_scrub: None,
                last_verify: None,
                last_recovery: None,
                last_idle_clear: None,
                granule_size: 4096,
                region_size: 65536,
                parity_cover: 1 << 30,
                metadata_mode: MetadataMode::ParityMeta,
                metadata: MetadataStatus::ParityMeta {
                    placement: "tail_16m".into(),
                    copies: 2,
                },
                parity_scheme: ParityScheme::Native,
                read_only: false,
                intent_degraded: true,
                intent_degraded_members: vec!["p0".into()],
                warnings: Vec::new(),
                config_redundancy_warning: None,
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
                guest_lat,
                guest_rates: DiskLiveRates::default(),
            }],
            recent_events: Vec::new(),
        };

        let text = render_metrics(&[status]);

        let g = "abababababababababababababababababababababababababababababababab";

        // Escaped label check + pool info/state/dirty/intent/copies
        assert!(text.contains(&format!(
            "ferraid_pool_info{{pool=\"tank\\\"1\",guid=\"{g}\",scheme=\"native_xor\",meta_mode=\"parity_meta\"}} 1"
        )));
        assert!(text.contains(&format!(
            "ferraid_pool_state{{pool=\"tank\\\"1\",guid=\"{g}\",state=\"degraded\"}} 1"
        )));
        assert!(text.contains(&format!(
            "ferraid_pool_state{{pool=\"tank\\\"1\",guid=\"{g}\",state=\"healthy\"}} 0"
        )));
        assert!(text.contains(&format!(
            "ferraid_pool_dirty_regions{{pool=\"tank\\\"1\",guid=\"{g}\"}} 3"
        )));
        assert!(text.contains(&format!(
            "ferraid_pool_intent_degraded{{pool=\"tank\\\"1\",guid=\"{g}\"}} 1"
        )));
        assert!(text.contains(&format!(
            "ferraid_pool_config_copies{{pool=\"tank\\\"1\",guid=\"{g}\"}} 2"
        )));

        // Disk health + ops + bytes + errors
        assert!(text.contains(&format!(
            "ferraid_disk_health{{pool=\"tank\\\"1\",guid=\"{g}\",disk=\"d0\",role=\"data\",slot=\"1\",health=\"healthy\"}} 1"
        )));
        assert!(text.contains(&format!(
            "ferraid_disk_health{{pool=\"tank\\\"1\",guid=\"{g}\",disk=\"p0\",role=\"parity\",slot=\"0\",health=\"failed\"}} 1"
        )));
        assert!(text.contains(&format!(
            "ferraid_disk_io_ops_total{{pool=\"tank\\\"1\",guid=\"{g}\",disk=\"d0\",role=\"data\",layer=\"guest\",op=\"read\"}} 100"
        )));
        assert!(text.contains(&format!(
            "ferraid_disk_io_ops_total{{pool=\"tank\\\"1\",guid=\"{g}\",disk=\"p0\",role=\"parity\",layer=\"intent\",op=\"write\"}} 25"
        )));
        assert!(text.contains(&format!(
            "ferraid_disk_io_bytes_total{{pool=\"tank\\\"1\",guid=\"{g}\",disk=\"d0\",role=\"data\",layer=\"dev\",op=\"write\"}} 225280"
        )));
        assert!(text.contains(&format!(
            "ferraid_disk_io_bytes_total{{pool=\"tank\\\"1\",guid=\"{g}\",disk=\"p0\",role=\"parity\",layer=\"intent\",op=\"total\"}} 102400"
        )));
        assert!(text.contains(&format!(
            "ferraid_disk_errors_total{{pool=\"tank\\\"1\",guid=\"{g}\",disk=\"p0\",role=\"parity\",kind=\"intent\"}} 7"
        )));

        // Exact cumulative LatencyHist buckets: 1 us (<2), 10 us (<16), 50_000 us (+Inf)
        assert!(text.contains(&format!(
            "ferraid_disk_io_latency_microseconds_bucket{{pool=\"tank\\\"1\",guid=\"{g}\",disk=\"d0\",class=\"data\",op=\"read\",le=\"2\"}} 1"
        )));
        assert!(text.contains(&format!(
            "ferraid_disk_io_latency_microseconds_bucket{{pool=\"tank\\\"1\",guid=\"{g}\",disk=\"d0\",class=\"data\",op=\"read\",le=\"8\"}} 1"
        )));
        assert!(text.contains(&format!(
            "ferraid_disk_io_latency_microseconds_bucket{{pool=\"tank\\\"1\",guid=\"{g}\",disk=\"d0\",class=\"data\",op=\"read\",le=\"16\"}} 2"
        )));
        assert!(text.contains(&format!(
            "ferraid_disk_io_latency_microseconds_bucket{{pool=\"tank\\\"1\",guid=\"{g}\",disk=\"d0\",class=\"data\",op=\"read\",le=\"32768\"}} 2"
        )));
        assert!(text.contains(&format!(
            "ferraid_disk_io_latency_microseconds_bucket{{pool=\"tank\\\"1\",guid=\"{g}\",disk=\"d0\",class=\"data\",op=\"read\",le=\"+Inf\"}} 3"
        )));
        assert!(text.contains(&format!(
            "ferraid_disk_io_latency_microseconds_sum{{pool=\"tank\\\"1\",guid=\"{g}\",disk=\"d0\",class=\"data\",op=\"read\"}} 50011"
        )));
        assert!(text.contains(&format!(
            "ferraid_disk_io_latency_microseconds_count{{pool=\"tank\\\"1\",guid=\"{g}\",disk=\"d0\",class=\"data\",op=\"read\"}} 3"
        )));

        // Vdev guest latency buckets: 5 us (<8), 1000 us (<1024)
        assert!(text.contains(&format!(
            "ferraid_vdev_guest_latency_microseconds_bucket{{pool=\"tank\\\"1\",guid=\"{g}\",vdev=\"d0\",op=\"all\",le=\"4\"}} 0"
        )));
        assert!(text.contains(&format!(
            "ferraid_vdev_guest_latency_microseconds_bucket{{pool=\"tank\\\"1\",guid=\"{g}\",vdev=\"d0\",op=\"all\",le=\"8\"}} 1"
        )));
        assert!(text.contains(&format!(
            "ferraid_vdev_guest_latency_microseconds_bucket{{pool=\"tank\\\"1\",guid=\"{g}\",vdev=\"d0\",op=\"all\",le=\"1024\"}} 2"
        )));
        assert!(text.contains(&format!(
            "ferraid_vdev_guest_latency_microseconds_bucket{{pool=\"tank\\\"1\",guid=\"{g}\",vdev=\"d0\",op=\"all\",le=\"+Inf\"}} 2"
        )));
        assert!(text.contains(&format!(
            "ferraid_vdev_guest_latency_microseconds_sum{{pool=\"tank\\\"1\",guid=\"{g}\",vdev=\"d0\",op=\"all\"}} 1005"
        )));
        assert!(text.contains(&format!(
            "ferraid_vdev_guest_latency_microseconds_count{{pool=\"tank\\\"1\",guid=\"{g}\",vdev=\"d0\",op=\"all\"}} 2"
        )));

        // Job progress & rate
        assert!(text.contains(&format!(
            "ferraid_job_progress_ratio{{pool=\"tank\\\"1\",guid=\"{g}\",op=\"scrub\"}} 0.250000"
        )));
        assert!(text.contains(&format!(
            "ferraid_job_rate_bytes_per_second{{pool=\"tank\\\"1\",guid=\"{g}\",op=\"scrub\"}} 12345678"
        )));
    }

    #[test]
    fn multi_pool_same_name_preserves_unique_guid_on_all_series() {
        use std::collections::{HashMap, HashSet};

        fn make_pool(
            guid: Guid,
            dirty_regions: u64,
            reads: u64,
            errors: u64,
            lat_us: u64,
            cursor: u64,
            rate_bps: u64,
        ) -> StatusInfo {
            let mut d0_hist = DevIoClassHist::default();
            d0_hist.record_read_us(IoClass::Data, lat_us);
            let mut guest_lat = LatencyHist::default();
            guest_lat.record_us(lat_us);

            StatusInfo {
                version: "0.1.0".into(),
                pid: 100,
                boot_id: 1,
                uptime_secs: 60,
                status: ArrayStatus {
                    array_name: "tank".into(),
                    array_guid: guid,
                    config_seqno: 1,
                    state: ArrayState::Healthy,
                    stats: ArrayStats::default(),
                    dirty_regions,
                    members: vec![
                        MemberStatus {
                            name: "d0".into(),
                            guid: Guid([0x10; 32]),
                            role: MemberRole::Data,
                            state: MemberState::Ok,
                            dref: DiskRef::Data(0),
                            dev_path: "/dev/sda".into(),
                            health: DiskHealth::Healthy,
                            size_bytes: 1 << 30,
                            metrics: DiskMetrics {
                                guest_reads: reads,
                                dev_reads: reads,
                                read_errors: errors,
                                ..Default::default()
                            },
                            slot: None,
                            io_offset: 0,
                            failure_reason: None,
                        },
                        MemberStatus {
                            name: "p0".into(),
                            guid: Guid([0x20; 32]),
                            role: MemberRole::Parity,
                            state: MemberState::Ok,
                            dref: DiskRef::Parity(0),
                            dev_path: "/dev/sdb".into(),
                            health: DiskHealth::Healthy,
                            size_bytes: 1 << 30,
                            metrics: DiskMetrics {
                                intent_writes: reads,
                                intent_bytes: reads * 4096,
                                intent_errors: errors,
                                ..Default::default()
                            },
                            slot: None,
                            io_offset: 0,
                            failure_reason: None,
                        },
                    ],
                    ops: vec![OpProgress {
                        snapshot: LiveJobSnapshot::Scrub(ScrubReport {
                            progress: Progress {
                                kind: OpKind::Scrub,
                                unit: OpUnit::Granules,
                                cursor,
                                total: 100,
                                done: false,
                            },
                            clean: cursor,
                            repaired_parity: 0,
                            repairs: Default::default(),
                            aborted: false,
                        }),
                        elapsed_ms: 1000,
                        rate: WindowedRate {
                            bytes_per_sec: rate_bps,
                            eta_ms: Some(1000),
                        },
                        paused: false,
                        cancellable: true,
                    }],
                    last_rebuild: None,
                    last_scrub: None,
                    last_verify: None,
                    last_recovery: None,
                    last_idle_clear: None,
                    granule_size: 4096,
                    region_size: 65536,
                    parity_cover: 1 << 30,
                    metadata_mode: MetadataMode::ParityMeta,
                    metadata: MetadataStatus::ParityMeta {
                        placement: "tail_16m".into(),
                        copies: 2,
                    },
                    parity_scheme: ParityScheme::Native,
                    read_only: false,
                    intent_degraded: false,
                    intent_degraded_members: Vec::new(),
                    warnings: Vec::new(),
                    config_redundancy_warning: None,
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
                    guest_lat,
                    guest_rates: DiskLiveRates::default(),
                }],
                recent_events: Vec::new(),
            }
        }

        let guid_a = Guid([0x11; 32]);
        let guid_b = Guid([0x22; 32]);
        let ga = guid_a.to_hex();
        let gb = guid_b.to_hex();

        let p_a = make_pool(guid_a, 2, 100, 1, 5, 25, 1_000_000);
        let p_b = make_pool(guid_b, 9, 500, 4, 500, 75, 9_000_000);

        let text = render_metrics(&[p_b, p_a]);

        // Every single sample line MUST carry `pool="tank",guid="..."` and have a unique series key
        // (zero collisions even though both pools share identical name, disk, vdev, and job names).
        let mut seen_series = HashSet::new();
        let mut prev_bucket: HashMap<String, u64> = HashMap::new();
        for line in text.lines() {
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let (series_key, val_str) = line.rsplit_once(' ').expect("metric line has value");
            assert!(
                series_key.contains("pool=\"tank\",guid=\""),
                "missing pool+guid identity on series: {line}"
            );
            assert!(
                seen_series.insert(series_key.to_string()),
                "duplicate colliding Prometheus time series: {series_key}"
            );
            if let Some(idx) = series_key.find(",le=\"") {
                let count: u64 = val_str.parse().unwrap();
                let base_key = series_key[..idx].to_string();
                if let Some(&prev) = prev_bucket.get(&base_key) {
                    assert!(
                        count >= prev,
                        "non-monotonic bucket for {base_key}: {count} < {prev}"
                    );
                }
                prev_bucket.insert(base_key, count);
            }
        }

        // Spot-check distinct per-GUID values on pool, disk, vdev, and job families.
        assert!(text.contains(&format!(
            "ferraid_pool_dirty_regions{{pool=\"tank\",guid=\"{ga}\"}} 2"
        )));
        assert!(text.contains(&format!(
            "ferraid_pool_dirty_regions{{pool=\"tank\",guid=\"{gb}\"}} 9"
        )));
        assert!(text.contains(&format!(
            "ferraid_disk_io_ops_total{{pool=\"tank\",guid=\"{ga}\",disk=\"d0\",role=\"data\",layer=\"guest\",op=\"read\"}} 100"
        )));
        assert!(text.contains(&format!(
            "ferraid_disk_io_ops_total{{pool=\"tank\",guid=\"{gb}\",disk=\"d0\",role=\"data\",layer=\"guest\",op=\"read\"}} 500"
        )));
        assert!(text.contains(&format!(
            "ferraid_disk_errors_total{{pool=\"tank\",guid=\"{ga}\",disk=\"d0\",role=\"data\",kind=\"read\"}} 1"
        )));
        assert!(text.contains(&format!(
            "ferraid_disk_errors_total{{pool=\"tank\",guid=\"{gb}\",disk=\"d0\",role=\"data\",kind=\"read\"}} 4"
        )));
        assert!(text.contains(&format!(
            "ferraid_vdev_guest_latency_microseconds_sum{{pool=\"tank\",guid=\"{ga}\",vdev=\"d0\",op=\"all\"}} 5"
        )));
        assert!(text.contains(&format!(
            "ferraid_vdev_guest_latency_microseconds_sum{{pool=\"tank\",guid=\"{gb}\",vdev=\"d0\",op=\"all\"}} 500"
        )));
        assert!(text.contains(&format!(
            "ferraid_job_progress_ratio{{pool=\"tank\",guid=\"{ga}\",op=\"scrub\"}} 0.250000"
        )));
        assert!(text.contains(&format!(
            "ferraid_job_progress_ratio{{pool=\"tank\",guid=\"{gb}\",op=\"scrub\"}} 0.750000"
        )));
        assert!(text.contains(&format!(
            "ferraid_job_rate_bytes_per_second{{pool=\"tank\",guid=\"{ga}\",op=\"scrub\"}} 1000000"
        )));
        assert!(text.contains(&format!(
            "ferraid_job_rate_bytes_per_second{{pool=\"tank\",guid=\"{gb}\",op=\"scrub\"}} 9000000"
        )));
    }
}
