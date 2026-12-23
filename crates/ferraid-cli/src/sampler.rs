//! Client-side delta telemetry sampler replacing daemon-side `MetricsTick`
//! synthesis.
//!
//! Tracks cumulative counters and latency histograms across consecutive
//! [`StatusInfo`] polls to derive per-disk OS rates, per-vdev guest rates,
//! array-wide throughput/IOPS/write-amplification/latency percentiles, and
//! sliding-window 8-sample background job rates/ETAs.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use ferraid_core::array::{ArrayStats, OpKind, OpUnit};
use ferraid_core::disk::DiskMetrics;
use ferraid_core::disk_ref::DiskRef;
use ferraid_proto::status::StatusInfo;
use ferraid_proto::telemetry::{
    ArrayLiveTotals, DevIoClassHist, DiskLiveRates, DiskOsRates, LatencyHist, RateWindow,
    compute_array_totals, compute_disk_os_rates, compute_guest_rates,
};

/// Client-sampled array metrics snapshot produced by [`TelemetrySampler::observe`].
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct MetricsSample {
    pub uptime_ms: u64,
    pub dirty_regions: u64,
    pub array_totals: ArrayLiveTotals,
    pub disk_rates: Vec<DiskOsRates>,
    pub vdev_rates: Vec<DiskLiveRates>,
}

#[derive(Debug, Clone)]
struct SamplerBaseline {
    boot_id: u64,
    uptime_ms: u64,
    stats: ArrayStats,
    disk_metrics: BTreeMap<DiskRef, DiskMetrics>,
    disk_hists: BTreeMap<DiskRef, DevIoClassHist>,
    vdev_read_hists: BTreeMap<DiskRef, LatencyHist>,
    vdev_write_hists: BTreeMap<DiskRef, LatencyHist>,
    vdev_combined_hists: BTreeMap<DiskRef, LatencyHist>,
}

/// Stateful client-side telemetry sampler that diffs consecutive [`StatusInfo`]
/// snapshots to compute live rates, latency percentiles, and job ETAs.
#[derive(Debug, Clone, Default)]
pub struct TelemetrySampler {
    prev: Option<SamplerBaseline>,
    last_sample: Option<MetricsSample>,
    job_rates: [Option<RateWindow>; OpKind::COUNT],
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
        let vdev_read_hists = info
            .vdevs
            .iter()
            .map(|v| (v.dref, v.guest_read_lat))
            .collect();
        let vdev_write_hists = info
            .vdevs
            .iter()
            .map(|v| (v.dref, v.guest_write_lat))
            .collect();
        let vdev_combined_hists = info.vdevs.iter().map(|v| (v.dref, v.guest_lat)).collect();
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
            let slot = p.kind.index();
            let mut rw = RateWindow::with_start(cursor_bytes, op.elapsed_ms);
            if op.paused {
                rw.pause();
            }
            self.job_rates[slot] = Some(rw);
        }
    }

    fn update_job_rates(&mut self, info: &mut StatusInfo) {
        let mut active_slots = [false; OpKind::COUNT];
        for op in &info.status.ops {
            active_slots[op.kind().index()] = true;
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
            let slot = p.kind.index();
            let rw = self.job_rates[slot]
                .get_or_insert_with(|| RateWindow::with_start(cursor_bytes, op.elapsed_ms));
            rw.observe_with_pause(cursor_bytes, op.elapsed_ms, op.paused);
            let remaining_bytes = p.total.saturating_sub(p.cursor).saturating_mul(unit_bytes);
            op.rate = rw.compute(remaining_bytes);
        }
    }

    /// Observe a newly polled [`StatusInfo`], updating `status.ops[*].rate` in
    /// place and returning client-sampled live rates in [`MetricsSample`].
    pub fn observe(&mut self, info: &mut StatusInfo) -> MetricsSample {
        let boot_changed = self
            .prev
            .as_ref()
            .is_some_and(|p| p.boot_id != info.boot_id);
        let needs_seed = match &self.prev {
            None => true,
            Some(prev) => {
                prev.boot_id != info.boot_id
                    || prev.vdev_combined_hists.len() != info.vdevs.len()
                    || info
                        .vdevs
                        .iter()
                        .any(|v| !prev.vdev_combined_hists.contains_key(&v.dref))
            }
        };
        if needs_seed {
            if self.prev.is_none() || boot_changed {
                self.job_rates = [None; 5];
                self.seed_job_rates(info);
            }
            self.prev = Some(Self::build_baseline(info));
            self.last_sample = None;
            return MetricsSample {
                uptime_ms: info.uptime_ms,
                dirty_regions: info.status.dirty_regions,
                array_totals: ArrayLiveTotals::default(),
                disk_rates: vec![DiskOsRates::default(); info.status.members.len()],
                vdev_rates: vec![DiskLiveRates::default(); info.vdevs.len()],
            };
        }

        let prev = self.prev.as_ref().expect("baseline seeded above");
        let dt_ms = info.uptime_ms.saturating_sub(prev.uptime_ms);
        if dt_ms == 0 {
            let mut sample = self
                .last_sample
                .clone()
                .filter(|s| {
                    s.disk_rates.len() == info.status.members.len()
                        && s.vdev_rates.len() == info.vdevs.len()
                })
                .unwrap_or_else(|| MetricsSample {
                    uptime_ms: info.uptime_ms,
                    dirty_regions: info.status.dirty_regions,
                    array_totals: ArrayLiveTotals::default(),
                    disk_rates: vec![DiskOsRates::default(); info.status.members.len()],
                    vdev_rates: vec![DiskLiveRates::default(); info.vdevs.len()],
                });
            sample.uptime_ms = info.uptime_ms;
            sample.dirty_regions = info.status.dirty_regions;
            return sample;
        }

        let mut curr_disk_metrics = BTreeMap::new();
        let mut curr_disk_hists = BTreeMap::new();
        let mut delta_dev_lat = LatencyHist::default();
        let mut disk_rates = Vec::with_capacity(info.status.members.len());

        for (i, m) in info.status.members.iter().enumerate() {
            curr_disk_metrics.insert(m.dref, m.metrics);
            if let Some(os) = info.disk_os.get(i) {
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

                disk_rates.push(compute_disk_os_rates(
                    &prev_metrics,
                    &m.metrics,
                    &prev_hist,
                    &curr_hist,
                    dt_ms,
                ));
                curr_disk_hists.insert(m.dref, curr_hist);
            } else {
                disk_rates.push(DiskOsRates::default());
            }
        }

        let mut delta_guest_lat = LatencyHist::default();
        let mut curr_vdev_read = BTreeMap::new();
        let mut curr_vdev_write = BTreeMap::new();
        let mut curr_vdev_combined = BTreeMap::new();
        let mut vdev_rates = Vec::with_capacity(info.vdevs.len());

        for v in &info.vdevs {
            let dref = v.dref;
            let pm = prev.disk_metrics.get(&dref).copied().unwrap_or_default();
            let cm = curr_disk_metrics.get(&dref).copied().unwrap_or_default();
            let pr = prev.vdev_read_hists.get(&dref).copied().unwrap_or_default();
            let pw = prev
                .vdev_write_hists
                .get(&dref)
                .copied()
                .unwrap_or_default();
            let pc = prev
                .vdev_combined_hists
                .get(&dref)
                .copied()
                .unwrap_or_default();

            delta_guest_lat.merge_in_place(&v.guest_lat.saturating_sub(&pc));
            vdev_rates.push(compute_guest_rates(
                &pm,
                &cm,
                &pr,
                &v.guest_read_lat,
                &pw,
                &v.guest_write_lat,
                dt_ms,
            ));

            curr_vdev_read.insert(dref, v.guest_read_lat);
            curr_vdev_write.insert(dref, v.guest_write_lat);
            curr_vdev_combined.insert(dref, v.guest_lat);
        }

        let array_totals = compute_array_totals(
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

        let sample = MetricsSample {
            uptime_ms: info.uptime_ms,
            dirty_regions: info.status.dirty_regions,
            array_totals,
            disk_rates,
            vdev_rates,
        };
        self.last_sample = Some(sample.clone());
        sample
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support::{sample_status_info, with_boot_uptime, with_vdev_count};
    use ferraid_core::array::{Progress, RebuildReport, RecoveryReport};
    use ferraid_core::meta::Guid;
    use ferraid_proto::status::{LiveJobSnapshot, OpProgress};
    use ferraid_proto::telemetry::{IoClass, WindowedRate};

    fn make_status(boot_id: u64, uptime_ms: u64, vdev_count: usize) -> StatusInfo {
        let mut info = with_vdev_count(
            with_boot_uptime(
                sample_status_info("tank", Guid([0x11; 16])),
                boot_id,
                uptime_ms,
            ),
            vdev_count,
            1 << 30,
        );
        info.pid = 1000;
        info.status.parity_cover = 1 << 30;
        info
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
            intent_write_bytes: 20_480,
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
            intent_write_bytes: 20_480,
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
        assert_eq!(sample0.disk_rates, vec![DiskOsRates::default(); 2]);
        assert_eq!(sample0.vdev_rates, vec![DiskLiveRates::default(); 1]);

        // Zero-dt observation must not reset baseline or divide by zero.
        let mut s0_dup = s0.clone();
        let sample_dup = sampler.observe(&mut s0_dup);
        assert_eq!(sample_dup.array_totals, ArrayLiveTotals::default());
        assert_eq!(sample_dup.disk_rates, vec![DiskOsRates::default(); 2]);
        assert_eq!(sample_dup.vdev_rates, vec![DiskLiveRates::default(); 1]);

        // Second observation at uptime_ms = 1_500 (dt_ms = 500 -> rates scale x2):
        // Guest: +50 reads (200 KiB), +25 writes (100 KiB) -> 100 R IOPS, 50 W IOPS, 400 KiB/s R, 200 KiB/s W
        // Dev:   +75 reads (300 KiB), +50 writes (200 KiB) -> 150 R IOPS, 100 W IOPS, 600 KiB/s R, 400 KiB/s W
        // Intent: +4 writes (16 KiB) -> 8 W/s, 32 KiB/s
        // Write amp: ((200 KiB + 16 KiB) * 100) / 100 KiB = 216 (2.16x)
        let mut s1 = s0.clone();
        s1.uptime_ms = 1_500;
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
        s1.status.stats.intent_write_bytes += 16 * 1024;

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
        s1.status.members[1].metrics.intent_write_bytes += 16 * 1024;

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

        // Per-disk and per-vdev rates returned in `MetricsSample`.
        assert_eq!(sample1.disk_rates[0].io.read_iops, 100);
        assert_eq!(sample1.disk_rates[0].io.write_iops, 50);
        assert!(sample1.disk_rates[0].io.read_p50_us.unwrap() >= 1_000);
        assert_eq!(sample1.disk_rates[0].io.write_p50_us, None);
        assert_eq!(sample1.disk_rates[1].intent_writes_per_sec, 8);
        assert_eq!(sample1.disk_rates[1].intent_bps, 32 * 1024);
        assert!(sample1.disk_rates[1].intent_p99_us.unwrap() >= 512);

        assert_eq!(sample1.vdev_rates[0].read_iops, 100);
        assert_eq!(sample1.vdev_rates[0].write_iops, 50);
        assert_eq!(sample1.vdev_rates[0].read_bps, 400 * 1024);
        assert_eq!(sample1.vdev_rates[0].write_bps, 200 * 1024);
        assert!(sample1.vdev_rates[0].read_p99_us.unwrap() >= 2_048);
        assert!(sample1.vdev_rates[0].write_p99_us.unwrap() >= 4_096);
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
                total_granules: 0,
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
                total_granules: 0,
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

    #[test]
    fn sampler_keys_vdevs_by_dref_not_position_and_preserves_rates_on_zero_dt() {
        use crate::test_support::{sample_member_status, sample_vdev_status};
        use ferraid_core::meta::MemberRole;
        use ferraid_proto::telemetry::DiskOsSnapshot;

        let mut sampler = TelemetrySampler::new();

        // Sparse/reordered vdevs: position 0 holds Data(2), position 1 holds Data(0).
        let mut s0 = sample_status_info("tank", Guid([0x22; 16]));
        s0.boot_id = 7;
        s0.uptime_ms = 1_000;
        s0.status.members = vec![
            sample_member_status(1, MemberRole::Data, 0, "/dev/sda", 1 << 30),
            sample_member_status(3, MemberRole::Data, 2, "/dev/sdc", 1 << 30),
            sample_member_status(9, MemberRole::Parity, 0, "/dev/sdp", 1 << 30),
        ];
        s0.disk_os = vec![DiskOsSnapshot::default(); 3];
        s0.vdevs = vec![
            sample_vdev_status(2, 1 << 30),
            sample_vdev_status(0, 1 << 30),
        ];
        // Seed low-latency baseline samples on each vdev.
        for _ in 0..4 {
            s0.vdevs[0].guest_read_lat.record_us(50);
            s0.vdevs[0].guest_lat.record_us(50);
            s0.vdevs[1].guest_read_lat.record_us(50);
            s0.vdevs[1].guest_lat.record_us(50);
        }

        let seed = sampler.observe(&mut s0);
        assert_eq!(seed.vdev_rates, vec![DiskLiveRates::default(); 2]);

        // Advance uptime_ms by 1_000ms with distinct metrics & latencies per DiskRef:
        // - Data(0) (at vdevs[1]): +10 reads, +40 KiB, 500 us read latency
        // - Data(2) (at vdevs[0]): +50 reads, +200 KiB, 4_000 us read latency
        let mut s1 = s0.clone();
        s1.uptime_ms = 2_000;
        s1.status.members[0].metrics.guest_reads = 10;
        s1.status.members[0].metrics.guest_read_bytes = 40 * 1024;
        s1.status.members[1].metrics.guest_reads = 50;
        s1.status.members[1].metrics.guest_read_bytes = 200 * 1024;
        for _ in 0..5 {
            s1.vdevs[0].guest_read_lat.record_us(4_000);
            s1.vdevs[0].guest_lat.record_us(4_000);
            s1.vdevs[1].guest_read_lat.record_us(500);
            s1.vdevs[1].guest_lat.record_us(500);
        }

        let sample1 = sampler.observe(&mut s1);
        // vdevs[0] is Data(2): must receive Data(2) metrics and ~4_000 us latency.
        assert_eq!(sample1.vdev_rates[0].read_iops, 50);
        assert_eq!(sample1.vdev_rates[0].read_bps, 200 * 1024);
        assert!(sample1.vdev_rates[0].read_p50_us.unwrap() >= 2_048);

        // vdevs[1] is Data(0): must receive Data(0) metrics and ~500 us latency.
        assert_eq!(sample1.vdev_rates[1].read_iops, 10);
        assert_eq!(sample1.vdev_rates[1].read_bps, 40 * 1024);
        let d0_p50 = sample1.vdev_rates[1].read_p50_us.unwrap();
        assert!((256..1_024).contains(&d0_p50), "d0_p50={d0_p50}");

        // Same-millisecond duplicate (dt_ms == 0) must preserve previous non-zero
        // rates instead of zeroing them, and must not corrupt the baseline.
        let mut s1_dup = s1.clone();
        let sample_dup = sampler.observe(&mut s1_dup);
        assert_eq!(sample_dup.vdev_rates, sample1.vdev_rates);
        assert_eq!(sample_dup.disk_rates, sample1.disk_rates);
        assert_eq!(sample_dup.array_totals, sample1.array_totals);

        // Reordering the same DiskRefs in a subsequent sample still pairs each
        // vdev with its own baseline histogram and metrics.
        let mut s2 = s1.clone();
        s2.uptime_ms = 3_000;
        s2.vdevs.swap(0, 1); // Now [Data(0), Data(2)]
        s2.status.members[0].metrics.guest_reads += 7;
        s2.status.members[1].metrics.guest_reads += 33;
        let sample2 = sampler.observe(&mut s2);
        assert_eq!(sample2.vdev_rates[0].read_iops, 7);
        assert_eq!(sample2.vdev_rates[1].read_iops, 33);
    }
}
