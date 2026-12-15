//! Client-side delta telemetry sampler replacing daemon-side `MetricsTick`
//! synthesis.
//!
//! Tracks cumulative counters and latency histograms across consecutive
//! [`StatusInfo`] polls to derive per-disk OS rates, per-vdev guest rates,
//! array-wide throughput/IOPS/write-amplification/latency percentiles, and
//! sliding-window 8-sample background job rates/ETAs.

use std::collections::BTreeMap;

use ferraid_core::array::{ArrayStats, OpKind, OpUnit};
use ferraid_core::disk::DiskMetrics;
use ferraid_core::disk_ref::DiskRef;
use ferraid_proto::status::StatusInfo;
use ferraid_proto::telemetry::{
    ArrayLiveTotals, DevIoClassHist, LatencyHist, RateWindow, compute_array_totals,
    compute_disk_os_snapshot, compute_guest_rates,
};

/// Client-sampled array metrics snapshot produced by [`TelemetrySampler::observe`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct MetricsSample {
    pub uptime_ms: u64,
    pub dirty_regions: u64,
    pub array_totals: ArrayLiveTotals,
}

#[derive(Debug, Clone)]
struct SamplerBaseline {
    boot_id: u64,
    uptime_ms: u64,
    stats: ArrayStats,
    disk_metrics: BTreeMap<DiskRef, DiskMetrics>,
    disk_hists: BTreeMap<DiskRef, DevIoClassHist>,
    vdev_read_hists: Vec<LatencyHist>,
    vdev_write_hists: Vec<LatencyHist>,
    vdev_combined_hists: Vec<LatencyHist>,
}

const fn op_kind_slot(kind: OpKind) -> usize {
    match kind {
        OpKind::Recovery => 0,
        OpKind::Rebuild => 1,
        OpKind::Scrub => 2,
        OpKind::Verify => 3,
        OpKind::IdleClear => 4,
    }
}

/// Stateful client-side telemetry sampler that diffs consecutive [`StatusInfo`]
/// snapshots to compute live rates, latency percentiles, and job ETAs.
#[derive(Debug, Clone, Default)]
pub struct TelemetrySampler {
    prev: Option<SamplerBaseline>,
    job_rates: [Option<RateWindow>; 5],
}

impl TelemetrySampler {
    pub fn new() -> Self {
        Self::default()
    }

    fn build_baseline(info: &StatusInfo) -> SamplerBaseline {
        let disk_metrics = info
            .status
            .members
            .iter()
            .map(|m| (m.dref, m.metrics))
            .collect();
        let disk_hists = info
            .status
            .members
            .iter()
            .zip(info.disk_os.iter())
            .map(|(m, os)| (m.dref, os.lat))
            .collect();
        let vdev_read_hists = info.vdevs.iter().map(|v| v.guest_read_lat).collect();
        let vdev_write_hists = info.vdevs.iter().map(|v| v.guest_write_lat).collect();
        let vdev_combined_hists = info.vdevs.iter().map(|v| v.guest_lat).collect();
        SamplerBaseline {
            boot_id: info.boot_id,
            uptime_ms: info.uptime_ms,
            stats: info.status.stats,
            disk_metrics,
            disk_hists,
            vdev_read_hists,
            vdev_write_hists,
            vdev_combined_hists,
        }
    }

    fn seed_job_rates(&mut self, info: &StatusInfo) {
        for op in &info.status.ops {
            let p = op.progress();
            let unit_bytes = match p.unit {
                OpUnit::Regions => info.status.region_size,
                OpUnit::Granules => info.status.granule_size,
            };
            let cursor_bytes = p.cursor.saturating_mul(unit_bytes);
            let slot = op_kind_slot(p.kind);
            let mut rw = RateWindow::with_start(cursor_bytes, op.elapsed_ms);
            if op.paused {
                rw.pause();
            }
            self.job_rates[slot] = Some(rw);
        }
    }

    fn update_job_rates(&mut self, info: &mut StatusInfo) {
        let mut active_slots = [false; 5];
        for op in &info.status.ops {
            active_slots[op_kind_slot(op.kind())] = true;
        }
        for (slot, active) in active_slots.iter().enumerate() {
            if !active {
                self.job_rates[slot] = None;
            }
        }

        let granule_size = info.status.granule_size;
        let region_size = info.status.region_size;
        for op in &mut info.status.ops {
            let p = op.progress();
            let unit_bytes = match p.unit {
                OpUnit::Regions => region_size,
                OpUnit::Granules => granule_size,
            };
            let cursor_bytes = p.cursor.saturating_mul(unit_bytes);
            let slot = op_kind_slot(p.kind);
            let rw = self.job_rates[slot]
                .get_or_insert_with(|| RateWindow::with_start(cursor_bytes, op.elapsed_ms));
            rw.observe_with_pause(cursor_bytes, op.elapsed_ms, op.paused);
            let remaining_bytes = p.total.saturating_sub(p.cursor).saturating_mul(unit_bytes);
            op.rate = rw.compute(remaining_bytes);
        }
    }

    /// Observe a newly polled [`StatusInfo`], mutating its live rate fields
    /// (`disk_os[*].rates`, `vdevs[*].guest_rates`, `array_totals`, and
    /// `status.ops[*].rate`) in place once a positive-`dt_ms` delta exists.
    pub fn observe(&mut self, info: &mut StatusInfo) -> MetricsSample {
        let boot_changed = self
            .prev
            .as_ref()
            .is_some_and(|p| p.boot_id != info.boot_id);
        let needs_seed = match &self.prev {
            None => true,
            Some(prev) => {
                prev.boot_id != info.boot_id || prev.vdev_combined_hists.len() != info.vdevs.len()
            }
        };
        if needs_seed {
            if self.prev.is_none() || boot_changed {
                self.job_rates = [None; 5];
                self.seed_job_rates(info);
            }
            self.prev = Some(Self::build_baseline(info));
            return MetricsSample {
                uptime_ms: info.uptime_ms,
                dirty_regions: info.status.dirty_regions,
                array_totals: info.array_totals,
            };
        }

        let prev = self.prev.as_ref().expect("baseline seeded above");
        let dt_ms = info.uptime_ms.saturating_sub(prev.uptime_ms);
        if dt_ms > 0 {
            let mut curr_disk_metrics = BTreeMap::new();
            let mut curr_disk_hists = BTreeMap::new();
            let mut delta_dev_lat = LatencyHist::default();

            for (i, m) in info.status.members.iter().enumerate() {
                curr_disk_metrics.insert(m.dref, m.metrics);
                if let Some(os) = info.disk_os.get_mut(i) {
                    let prev_metrics = prev.disk_metrics.get(&m.dref).copied().unwrap_or_default();
                    let prev_hist = prev.disk_hists.get(&m.dref).copied().unwrap_or_default();
                    let curr_hist = os.lat;
                    let d_read = curr_hist
                        .dev_read_hist()
                        .saturating_sub(&prev_hist.dev_read_hist());
                    let d_write = curr_hist
                        .dev_write_hist()
                        .saturating_sub(&prev_hist.dev_write_hist());
                    delta_dev_lat.merge_in_place(&d_read);
                    delta_dev_lat.merge_in_place(&d_write);

                    *os = compute_disk_os_snapshot(
                        &prev_metrics,
                        &m.metrics,
                        &prev_hist,
                        &curr_hist,
                        dt_ms,
                        os.last_error_age_ms,
                    );
                    curr_disk_hists.insert(m.dref, curr_hist);
                }
            }

            let mut delta_guest_lat = LatencyHist::default();
            let mut curr_vdev_read = Vec::with_capacity(info.vdevs.len());
            let mut curr_vdev_write = Vec::with_capacity(info.vdevs.len());
            let mut curr_vdev_combined = Vec::with_capacity(info.vdevs.len());

            for (i, v) in info.vdevs.iter_mut().enumerate() {
                let dref = DiskRef::Data(i as u32);
                let pm = prev.disk_metrics.get(&dref).copied().unwrap_or_default();
                let cm = curr_disk_metrics.get(&dref).copied().unwrap_or_default();
                let pr = prev.vdev_read_hists.get(i).copied().unwrap_or_default();
                let pw = prev.vdev_write_hists.get(i).copied().unwrap_or_default();
                let pc = prev.vdev_combined_hists.get(i).copied().unwrap_or_default();

                delta_guest_lat.merge_in_place(&v.guest_lat.saturating_sub(&pc));
                v.guest_rates = compute_guest_rates(
                    &pm,
                    &cm,
                    &pr,
                    &v.guest_read_lat,
                    &pw,
                    &v.guest_write_lat,
                    dt_ms,
                );

                curr_vdev_read.push(v.guest_read_lat);
                curr_vdev_write.push(v.guest_write_lat);
                curr_vdev_combined.push(v.guest_lat);
            }

            info.array_totals = compute_array_totals(
                &prev.stats,
                &info.status.stats,
                dt_ms,
                (!delta_guest_lat.is_empty()).then_some(&delta_guest_lat),
                (!delta_dev_lat.is_empty()).then_some(&delta_dev_lat),
            );

            self.update_job_rates(info);

            self.prev = Some(SamplerBaseline {
                boot_id: info.boot_id,
                uptime_ms: info.uptime_ms,
                stats: info.status.stats,
                disk_metrics: curr_disk_metrics,
                disk_hists: curr_disk_hists,
                vdev_read_hists: curr_vdev_read,
                vdev_write_hists: curr_vdev_write,
                vdev_combined_hists: curr_vdev_combined,
            });
        }

        MetricsSample {
            uptime_ms: info.uptime_ms,
            dirty_regions: info.status.dirty_regions,
            array_totals: info.array_totals,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ferraid_core::array::{DiskHealth, Progress, RebuildReport, RecoveryReport};
    use ferraid_core::meta::{Guid, MemberRole, MemberState, MetadataMode, ParityScheme};
    use ferraid_proto::status::{
        ArrayState, ArrayStatus, LiveJobSnapshot, MemberStatus, MetadataStatus, OpProgress,
        VdevStatus,
    };
    use ferraid_proto::telemetry::{DiskLiveRates, DiskOsSnapshot, IoClass, WindowedRate};

    fn make_status(boot_id: u64, uptime_ms: u64, vdev_count: usize) -> StatusInfo {
        let mut members = vec![MemberStatus {
            name: "d0".into(),
            guid: Guid([1; 32]),
            role: MemberRole::Data,
            state: MemberState::Ok,
            dref: DiskRef::Data(0),
            dev_path: "/dev/sda".into(),
            health: DiskHealth::Healthy,
            size_bytes: 1 << 30,
            metrics: DiskMetrics::default(),
            slot: None,
            io_offset: 0,
            failure_reason: None,
        }];
        members.push(MemberStatus {
            name: "p0".into(),
            guid: Guid([2; 32]),
            role: MemberRole::Parity,
            state: MemberState::Ok,
            dref: DiskRef::Parity(0),
            dev_path: "/dev/sdb".into(),
            health: DiskHealth::Healthy,
            size_bytes: 1 << 30,
            metrics: DiskMetrics::default(),
            slot: None,
            io_offset: 0,
            failure_reason: None,
        });

        let vdevs = (0..vdev_count)
            .map(|i| VdevStatus {
                name: format!("d{i}"),
                dev_id: i as i32,
                bdev_path: format!("/dev/ublkb{i}"),
                symlink_path: None,
                size_bytes: 1 << 30,
                mounts: Vec::new(),
                guest_lat: LatencyHist::default(),
                guest_read_lat: LatencyHist::default(),
                guest_write_lat: LatencyHist::default(),
                guest_rates: DiskLiveRates::default(),
            })
            .collect();

        StatusInfo {
            version: "0.1.0".into(),
            pid: 1000,
            boot_id,
            uptime_secs: uptime_ms / 1000,
            uptime_ms,
            status: ArrayStatus {
                array_name: "tank".into(),
                array_guid: Guid([0x11; 32]),
                config_seqno: 1,
                state: ArrayState::Healthy,
                stats: ArrayStats::default(),
                dirty_regions: 0,
                members,
                ops: Vec::new(),
                recent_jobs: Vec::new(),
                granule_size: 4096,
                region_size: 65536,
                parity_cover: 1 << 30,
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
            disk_os: vec![DiskOsSnapshot::default(), DiskOsSnapshot::default()],
            vdevs,
            recent_events: Vec::new(),
        }
    }

    #[test]
    fn sampler_computes_throughput_iops_write_amp_and_latency_deltas() {
        let mut sampler = TelemetrySampler::new();

        // Seed observation at uptime_ms = 1_000 with prior cumulative samples
        // (must be subtracted out on subsequent intervals).
        let mut s0 = make_status(1, 1_000, 1);
        s0.status.stats = ArrayStats {
            guest_reads: 10,
            guest_writes: 10,
            guest_read_bytes: 40_960,
            guest_write_bytes: 40_960,
            dev_reads: 20,
            dev_writes: 20,
            dev_read_bytes: 81_920,
            dev_write_bytes: 81_920,
            intent_writes: 5,
            intent_bytes: 20_480,
            ..Default::default()
        };
        s0.status.members[0].metrics = DiskMetrics {
            guest_reads: 10,
            guest_writes: 10,
            guest_read_bytes: 40_960,
            guest_write_bytes: 40_960,
            dev_reads: 10,
            dev_writes: 10,
            dev_read_bytes: 40_960,
            dev_write_bytes: 40_960,
            ..Default::default()
        };
        s0.status.members[1].metrics = DiskMetrics {
            dev_reads: 10,
            dev_writes: 10,
            dev_read_bytes: 40_960,
            dev_write_bytes: 40_960,
            intent_writes: 5,
            intent_bytes: 20_480,
            ..Default::default()
        };
        // Seed old low-latency baseline samples (50 us) so we verify delta isolation.
        for _ in 0..10 {
            s0.disk_os[0].lat.record_read_us(IoClass::Data, 50);
            s0.disk_os[1].lat.record_write_us(IoClass::Parity, 50);
            s0.disk_os[1].lat.record_write_us(IoClass::Intent, 50);
            s0.vdevs[0].guest_read_lat.record_us(50);
            s0.vdevs[0].guest_lat.record_us(50);
        }

        let sample0 = sampler.observe(&mut s0);
        assert_eq!(sample0.uptime_ms, 1_000);
        assert_eq!(sample0.array_totals, ArrayLiveTotals::default());

        // Zero-dt observation must not reset baseline or divide by zero.
        let mut s0_dup = s0.clone();
        let sample_dup = sampler.observe(&mut s0_dup);
        assert_eq!(sample_dup.array_totals, ArrayLiveTotals::default());

        // Second observation at uptime_ms = 1_500 (dt_ms = 500 -> rates scale x2):
        // Guest: +50 reads (200 KiB), +25 writes (100 KiB) -> 100 R IOPS, 50 W IOPS, 400 KiB/s R, 200 KiB/s W
        // Dev:   +75 reads (300 KiB), +50 writes (200 KiB) -> 150 R IOPS, 100 W IOPS, 600 KiB/s R, 400 KiB/s W
        // Intent: +4 writes (16 KiB) -> 8 W/s, 32 KiB/s
        // Write amp: ((200 KiB + 16 KiB) * 100) / 100 KiB = 216 (2.16x)
        let mut s1 = s0.clone();
        s1.uptime_ms = 1_500;
        s1.uptime_secs = 1;
        s1.status.dirty_regions = 4;
        s1.status.stats.guest_reads += 50;
        s1.status.stats.guest_writes += 25;
        s1.status.stats.guest_read_bytes += 200 * 1024;
        s1.status.stats.guest_write_bytes += 100 * 1024;
        s1.status.stats.dev_reads += 75;
        s1.status.stats.dev_writes += 50;
        s1.status.stats.dev_read_bytes += 300 * 1024;
        s1.status.stats.dev_write_bytes += 200 * 1024;
        s1.status.stats.intent_writes += 4;
        s1.status.stats.intent_bytes += 16 * 1024;

        s1.status.members[0].metrics.guest_reads += 50;
        s1.status.members[0].metrics.guest_writes += 25;
        s1.status.members[0].metrics.guest_read_bytes += 200 * 1024;
        s1.status.members[0].metrics.guest_write_bytes += 100 * 1024;
        s1.status.members[0].metrics.dev_reads += 50;
        s1.status.members[0].metrics.dev_writes += 25;
        s1.status.members[0].metrics.dev_read_bytes += 200 * 1024;
        s1.status.members[0].metrics.dev_write_bytes += 100 * 1024;

        s1.status.members[1].metrics.dev_reads += 25;
        s1.status.members[1].metrics.dev_writes += 25;
        s1.status.members[1].metrics.dev_read_bytes += 100 * 1024;
        s1.status.members[1].metrics.dev_write_bytes += 100 * 1024;
        s1.status.members[1].metrics.intent_writes += 4;
        s1.status.members[1].metrics.intent_bytes += 16 * 1024;

        // Add delta latency samples in distinct buckets (e.g. 1_500 us for dev, 4_000 us for guest).
        for _ in 0..5 {
            s1.disk_os[0].lat.record_read_us(IoClass::Data, 1_500);
            s1.disk_os[1].lat.record_write_us(IoClass::Parity, 2_500);
            s1.disk_os[1].lat.record_write_us(IoClass::Intent, 600);
            s1.vdevs[0].guest_read_lat.record_us(3_000);
            s1.vdevs[0].guest_write_lat.record_us(5_000);
            s1.vdevs[0].guest_lat.record_us(3_000);
            s1.vdevs[0].guest_lat.record_us(5_000);
        }

        let sample1 = sampler.observe(&mut s1);
        assert_eq!(sample1.uptime_ms, 1_500);
        assert_eq!(sample1.dirty_regions, 4);

        let t = &sample1.array_totals;
        assert_eq!(t.guest_read_iops, 100);
        assert_eq!(t.guest_write_iops, 50);
        assert_eq!(t.guest_read_bps, 400 * 1024);
        assert_eq!(t.guest_write_bps, 200 * 1024);
        assert_eq!(t.dev_read_iops, 150);
        assert_eq!(t.dev_write_iops, 100);
        assert_eq!(t.dev_read_bps, 600 * 1024);
        assert_eq!(t.dev_write_bps, 400 * 1024);
        assert_eq!(t.intent_writes_per_sec, 8);
        assert_eq!(t.intent_bps, 32 * 1024);
        assert_eq!(t.write_amp_x100, Some(216));

        // Delta latency percentiles must reflect ONLY the new samples (>= 1_000 us),
        // NOT the 10 seeded 50 us samples!
        assert!(
            t.dev_p50_us.unwrap() >= 1_000,
            "dev_p50_us={:?}",
            t.dev_p50_us
        );
        assert!(
            t.dev_p99_us.unwrap() >= 2_048,
            "dev_p99_us={:?}",
            t.dev_p99_us
        );
        assert!(
            t.guest_p50_us.unwrap() >= 2_048,
            "guest_p50_us={:?}",
            t.guest_p50_us
        );
        assert!(
            t.guest_p99_us.unwrap() >= 4_096,
            "guest_p99_us={:?}",
            t.guest_p99_us
        );

        // Per-disk and per-vdev rates updated in place on `s1`.
        assert_eq!(s1.disk_os[0].rates.read_iops, 100);
        assert_eq!(s1.disk_os[0].rates.write_iops, 50);
        assert!(s1.disk_os[0].rates.read_p50_us.unwrap() >= 1_000);
        assert_eq!(s1.disk_os[0].rates.write_p50_us, None);
        assert_eq!(s1.disk_os[1].intent_writes_per_sec, 8);
        assert_eq!(s1.disk_os[1].intent_bps, 32 * 1024);
        assert!(s1.disk_os[1].intent_p99_us.unwrap() >= 512);

        assert_eq!(s1.vdevs[0].guest_rates.read_iops, 100);
        assert_eq!(s1.vdevs[0].guest_rates.write_iops, 50);
        assert_eq!(s1.vdevs[0].guest_rates.read_bps, 400 * 1024);
        assert_eq!(s1.vdevs[0].guest_rates.write_bps, 200 * 1024);
        assert!(s1.vdevs[0].guest_rates.read_p99_us.unwrap() >= 2_048);
        assert!(s1.vdevs[0].guest_rates.write_p99_us.unwrap() >= 4_096);
    }

    #[test]
    fn sampler_tracks_job_rates_with_unit_bytes_and_resets_on_boot_id_and_vdev_change() {
        let mut sampler = TelemetrySampler::new();

        // Seed boot_id=1 with an active Recovery job (OpUnit::Regions, region_size=65536).
        let mut s0 = make_status(1, 1_000, 0);
        s0.status.ops = vec![OpProgress {
            snapshot: LiveJobSnapshot::Recovery(RecoveryReport {
                progress: Progress {
                    kind: OpKind::Recovery,
                    unit: OpUnit::Regions,
                    cursor: 2,
                    total: 10,
                    done: false,
                },
                granules_rewritten: 0,
                unrecoverable_granules: 0,
                was_clean: false,
            }),
            elapsed_ms: 1_000,
            rate: WindowedRate::default(),
            paused: false,
            cancellable: false,
        }];
        sampler.observe(&mut s0);

        // Next tick (+1000ms): +4 regions = 4 * 65536 = 262144 bytes/sec, 4 remaining = 1000ms ETA.
        let mut s1 = s0.clone();
        s1.uptime_ms = 2_000;
        s1.status.ops[0] = OpProgress {
            snapshot: LiveJobSnapshot::Recovery(RecoveryReport {
                progress: Progress {
                    kind: OpKind::Recovery,
                    unit: OpUnit::Regions,
                    cursor: 6,
                    total: 10,
                    done: false,
                },
                granules_rewritten: 4,
                unrecoverable_granules: 0,
                was_clean: false,
            }),
            elapsed_ms: 2_000,
            rate: WindowedRate::default(),
            paused: false,
            cancellable: false,
        };
        sampler.observe(&mut s1);
        assert_eq!(s1.status.ops[0].rate.bytes_per_sec, 4 * 65_536);
        assert_eq!(s1.status.ops[0].rate.eta_ms, Some(1_000));

        // vdevs.len() changes (0 -> 1 when recovery finishes): re-seeds cleanly.
        let mut s2 = make_status(1, 3_000, 1);
        s2.status.stats.guest_reads = 500;
        let sample2 = sampler.observe(&mut s2);
        assert_eq!(sample2.array_totals.guest_read_iops, 0);

        // Start a Rebuild job (OpUnit::Granules, granule_size=4096) on boot_id=1.
        let mut s3 = make_status(1, 4_000, 1);
        s3.status.stats.guest_reads = 510;
        s3.status.ops = vec![OpProgress {
            snapshot: LiveJobSnapshot::Rebuild(RebuildReport {
                target: DiskRef::Data(0),
                progress: Progress {
                    kind: OpKind::Rebuild,
                    unit: OpUnit::Granules,
                    cursor: 10,
                    total: 100,
                    done: false,
                },
                read_errors: 0,
            }),
            elapsed_ms: 1_000,
            rate: WindowedRate::default(),
            paused: false,
            cancellable: true,
        }];
        let sample3 = sampler.observe(&mut s3);
        assert_eq!(sample3.array_totals.guest_read_iops, 10);

        let mut s4 = s3.clone();
        s4.uptime_ms = 5_000;
        s4.status.ops[0] = OpProgress {
            snapshot: LiveJobSnapshot::Rebuild(RebuildReport {
                target: DiskRef::Data(0),
                progress: Progress {
                    kind: OpKind::Rebuild,
                    unit: OpUnit::Granules,
                    cursor: 30,
                    total: 100,
                    done: false,
                },
                read_errors: 0,
            }),
            elapsed_ms: 2_000,
            rate: WindowedRate::default(),
            paused: false,
            cancellable: true,
        };
        sampler.observe(&mut s4);
        assert_eq!(s4.status.ops[0].rate.bytes_per_sec, 20 * 4096);
        assert_eq!(s4.status.ops[0].rate.eta_ms, Some(3_500));

        // boot_id resets (1 -> 2) with smaller counters and smaller uptime_ms:
        // must re-seed without corrupting rates or carrying stale job anchors.
        let mut s_reboot = make_status(2, 500, 1);
        s_reboot.status.stats.guest_reads = 5;
        s_reboot.status.ops = vec![OpProgress {
            snapshot: LiveJobSnapshot::Rebuild(RebuildReport {
                target: DiskRef::Data(0),
                progress: Progress {
                    kind: OpKind::Rebuild,
                    unit: OpUnit::Granules,
                    cursor: 1,
                    total: 100,
                    done: false,
                },
                read_errors: 0,
            }),
            elapsed_ms: 500,
            rate: WindowedRate::default(),
            paused: false,
            cancellable: true,
        }];
        let sample_reboot = sampler.observe(&mut s_reboot);
        assert_eq!(sample_reboot.uptime_ms, 500);
        assert_eq!(sample_reboot.array_totals, ArrayLiveTotals::default());

        // Subsequent poll on boot_id=2 computes deltas cleanly from boot_id=2's seed.
        let mut s_reboot_next = s_reboot.clone();
        s_reboot_next.uptime_ms = 1_500;
        s_reboot_next.status.stats.guest_reads = 25;
        s_reboot_next.status.ops[0] = OpProgress {
            snapshot: LiveJobSnapshot::Rebuild(RebuildReport {
                target: DiskRef::Data(0),
                progress: Progress {
                    kind: OpKind::Rebuild,
                    unit: OpUnit::Granules,
                    cursor: 11,
                    total: 100,
                    done: false,
                },
                read_errors: 0,
            }),
            elapsed_ms: 1_500,
            rate: WindowedRate::default(),
            paused: false,
            cancellable: true,
        };
        let sample_after = sampler.observe(&mut s_reboot_next);
        assert_eq!(sample_after.array_totals.guest_read_iops, 20);
        assert_eq!(s_reboot_next.status.ops[0].rate.bytes_per_sec, 10 * 4096);
    }
}
