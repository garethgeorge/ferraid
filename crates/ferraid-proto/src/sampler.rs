//! Pure, clock-free delta telemetry sampler shared between the daemon's 1 s
//! telemetry history ring and CLI clients (`ferraid top`, `ferraid top --plain`).
//!
//! Tracks cumulative counters, member health, and latency histograms across
//! consecutive snapshots to derive per-disk OS rates, optional per-vdev guest
//! rates, array-wide throughput/IOPS/write-amplification/latency percentiles,
//! and sliding-window 8-sample background job rates/ETAs.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use ferraid_core::array::{ArrayStats, DiskHealth, OpKind, OpUnit};
use ferraid_core::disk::DiskMetrics;
use ferraid_core::disk_ref::DiskRef;

use crate::status::{MemberStatus, StatusInfo};
use crate::telemetry::{
    ArrayLiveTotals, DevIoClassHist, DiskLiveRates, DiskOsRates, LatencyHist, RateWindow,
    compute_array_totals, compute_disk_os_rates, compute_guest_rates,
};

/// Sampled array metrics snapshot produced by [`TelemetrySampler`].
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct MetricsSample {
    pub uptime_ms: u64,
    pub dirty_regions: u64,
    pub array_totals: ArrayLiveTotals,
    pub disk_rates: Vec<DiskOsRates>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub vdev_rates: Vec<DiskLiveRates>,
}

/// Classification of one [`TelemetrySampler`] observation so callers can
/// distinguish initial/re-seeded baselines and zero-dt duplicates from genuine
/// positive-dt delta ticks.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ObserveOutcome {
    /// First observation, `boot_id` change, or vdev-set change (baseline
    /// established; rates are synthetic zeros).
    Seeded(MetricsSample),
    /// Duplicate observation with `dt_ms == 0` (previous sample carried forward
    /// without mutating baseline).
    SameTick(MetricsSample),
    /// Genuine positive-`dt_ms` delta sample.
    Sampled(MetricsSample),
}

impl ObserveOutcome {
    /// Unwrap the inner [`MetricsSample`] regardless of outcome kind.
    pub fn into_sample(self) -> MetricsSample {
        match self {
            Self::Seeded(s) | Self::SameTick(s) | Self::Sampled(s) => s,
        }
    }
}

#[derive(Debug, Clone)]
struct SamplerBaseline {
    boot_id: u64,
    uptime_ms: u64,
    stats: ArrayStats,
    disk_metrics: BTreeMap<DiskRef, DiskMetrics>,
    disk_health: BTreeMap<DiskRef, DiskHealth>,
    disk_hists: BTreeMap<DiskRef, DevIoClassHist>,
    vdev_read_hists: BTreeMap<DiskRef, LatencyHist>,
    vdev_write_hists: BTreeMap<DiskRef, LatencyHist>,
    vdev_combined_hists: BTreeMap<DiskRef, LatencyHist>,
}

/// Stateful telemetry sampler that diffs consecutive snapshots to compute live
/// rates, latency percentiles, and background job ETAs.
#[derive(Debug, Clone, Default)]
pub struct TelemetrySampler {
    prev: Option<SamplerBaseline>,
    last_sample: Option<MetricsSample>,
    job_rates: [Option<(u64, u64, RateWindow)>; OpKind::COUNT],
}

impl TelemetrySampler {
    pub fn new() -> Self {
        Self::default()
    }

    fn build_baseline_raw(
        boot_id: u64,
        uptime_ms: u64,
        stats: ArrayStats,
        members: &[MemberStatus],
        disk_hists: &[DevIoClassHist],
        vdevs: &[(DiskRef, LatencyHist, LatencyHist, LatencyHist)],
        include_vdev_rates: bool,
    ) -> SamplerBaseline {
        let disk_metrics = members.iter().map(|m| (m.dref, m.metrics)).collect();
        let disk_health = members.iter().map(|m| (m.dref, m.health)).collect();
        let disk_hists = members
            .iter()
            .zip(disk_hists.iter())
            .map(|(m, &hist)| (m.dref, hist))
            .collect();
        let (vdev_read_hists, vdev_write_hists) = if include_vdev_rates {
            (
                vdevs.iter().map(|&(dref, _, r, _)| (dref, r)).collect(),
                vdevs.iter().map(|&(dref, _, _, w)| (dref, w)).collect(),
            )
        } else {
            (BTreeMap::new(), BTreeMap::new())
        };
        let vdev_combined_hists = vdevs.iter().map(|&(dref, c, _, _)| (dref, c)).collect();
        SamplerBaseline {
            boot_id,
            uptime_ms,
            stats,
            disk_metrics,
            disk_health,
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
            self.job_rates[slot] = Some((op.boot_id, op.job_id, rw));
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
            let reset = self.job_rates[slot]
                .as_ref()
                .is_none_or(|(b, j, _)| *b != op.boot_id || *j != op.job_id);
            if reset {
                self.job_rates[slot] = Some((
                    op.boot_id,
                    op.job_id,
                    RateWindow::with_start(cursor_bytes, op.elapsed_ms),
                ));
            }
            let (_, _, rw) = self.job_rates[slot].as_mut().expect("just populated");
            rw.observe_with_pause(cursor_bytes, op.elapsed_ms, op.paused);
            let remaining_bytes = p.total.saturating_sub(p.cursor).saturating_mul(unit_bytes);
            op.rate = rw.compute(remaining_bytes);
        }
    }

    /// Observe raw snapshot slices directly (zero input wrapper structs).
    ///
    /// Each `vdevs` tuple is `(dref, guest_combined_lat, guest_read_lat, guest_write_lat)`.
    /// When `include_vdev_rates == false` (daemon history ring), `delta_guest_lat`
    /// is still accumulated across `vdevs` so `array_totals.guest_p50_us` and
    /// `guest_p99_us` remain populated while `vdev_rates` stays empty.
    #[allow(clippy::too_many_arguments)]
    pub fn observe_raw(
        &mut self,
        boot_id: u64,
        uptime_ms: u64,
        stats: ArrayStats,
        dirty_regions: u64,
        members: &[MemberStatus],
        disk_hists: &[DevIoClassHist],
        vdevs: &[(DiskRef, LatencyHist, LatencyHist, LatencyHist)],
        include_vdev_rates: bool,
    ) -> ObserveOutcome {
        let expected_vdev_rates_len = if include_vdev_rates { vdevs.len() } else { 0 };
        let needs_seed = match &self.prev {
            None => true,
            Some(prev) => {
                prev.boot_id != boot_id
                    || prev.vdev_combined_hists.len() != vdevs.len()
                    || vdevs
                        .iter()
                        .any(|&(dref, _, _, _)| !prev.vdev_combined_hists.contains_key(&dref))
            }
        };
        if needs_seed {
            self.prev = Some(Self::build_baseline_raw(
                boot_id,
                uptime_ms,
                stats,
                members,
                disk_hists,
                vdevs,
                include_vdev_rates,
            ));
            self.last_sample = None;
            return ObserveOutcome::Seeded(MetricsSample {
                uptime_ms,
                dirty_regions,
                array_totals: ArrayLiveTotals::default(),
                disk_rates: vec![DiskOsRates::default(); members.len()],
                vdev_rates: vec![DiskLiveRates::default(); expected_vdev_rates_len],
            });
        }

        let prev = self.prev.as_ref().expect("baseline seeded above");
        let dt_ms = uptime_ms.saturating_sub(prev.uptime_ms);
        if dt_ms == 0 {
            let mut sample = self
                .last_sample
                .clone()
                .filter(|s| {
                    s.disk_rates.len() == members.len()
                        && s.vdev_rates.len() == expected_vdev_rates_len
                })
                .unwrap_or_else(|| MetricsSample {
                    uptime_ms,
                    dirty_regions,
                    array_totals: ArrayLiveTotals::default(),
                    disk_rates: vec![DiskOsRates::default(); members.len()],
                    vdev_rates: vec![DiskLiveRates::default(); expected_vdev_rates_len],
                });
            sample.uptime_ms = uptime_ms;
            sample.dirty_regions = dirty_regions;
            return ObserveOutcome::SameTick(sample);
        }

        let mut curr_disk_metrics = BTreeMap::new();
        let mut curr_disk_health = BTreeMap::new();
        let mut curr_disk_hists = BTreeMap::new();
        let mut delta_dev_lat = LatencyHist::default();
        let mut disk_rates = Vec::with_capacity(members.len());

        for (i, m) in members.iter().enumerate() {
            curr_disk_metrics.insert(m.dref, m.metrics);
            curr_disk_health.insert(m.dref, m.health);
            if let Some(&curr_hist) = disk_hists.get(i) {
                let prev_metrics = prev.disk_metrics.get(&m.dref).copied().unwrap_or_default();
                let prev_hist = prev.disk_hists.get(&m.dref).copied().unwrap_or_default();
                let prev_health = prev.disk_health.get(&m.dref).copied();
                let replaced =
                    (matches!(prev_health, Some(DiskHealth::Failed | DiskHealth::Absent))
                        && matches!(m.health, DiskHealth::Rebuilding | DiskHealth::Healthy))
                        || (m.health == DiskHealth::Rebuilding
                            && prev_health != Some(DiskHealth::Rebuilding))
                        || m.metrics.dev_reads < prev_metrics.dev_reads
                        || m.metrics.dev_writes < prev_metrics.dev_writes
                        || m.metrics.dev_read_bytes < prev_metrics.dev_read_bytes
                        || m.metrics.dev_write_bytes < prev_metrics.dev_write_bytes
                        || m.metrics.intent_writes < prev_metrics.intent_writes
                        || m.metrics.intent_bytes < prev_metrics.intent_bytes
                        || curr_hist.dev_combined_hist().count
                            < prev_hist.dev_combined_hist().count;
                let (eff_prev_metrics, eff_prev_hist) = if replaced {
                    (DiskMetrics::default(), DevIoClassHist::default())
                } else {
                    (prev_metrics, prev_hist)
                };
                let d_read = curr_hist
                    .dev_read_hist()
                    .saturating_sub(&eff_prev_hist.dev_read_hist());
                let d_write = curr_hist
                    .dev_write_hist()
                    .saturating_sub(&eff_prev_hist.dev_write_hist());
                delta_dev_lat.merge_in_place(&d_read);
                delta_dev_lat.merge_in_place(&d_write);

                disk_rates.push(compute_disk_os_rates(
                    &eff_prev_metrics,
                    &m.metrics,
                    &eff_prev_hist,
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
        let mut vdev_rates = Vec::with_capacity(expected_vdev_rates_len);

        for &(dref, guest_lat, guest_read_lat, guest_write_lat) in vdevs {
            let pc = prev
                .vdev_combined_hists
                .get(&dref)
                .copied()
                .unwrap_or_default();
            delta_guest_lat.merge_in_place(&guest_lat.saturating_sub(&pc));
            curr_vdev_combined.insert(dref, guest_lat);

            if include_vdev_rates {
                let pm = prev.disk_metrics.get(&dref).copied().unwrap_or_default();
                let cm = curr_disk_metrics.get(&dref).copied().unwrap_or_default();
                let pr = prev.vdev_read_hists.get(&dref).copied().unwrap_or_default();
                let pw = prev
                    .vdev_write_hists
                    .get(&dref)
                    .copied()
                    .unwrap_or_default();
                vdev_rates.push(compute_guest_rates(
                    &pm,
                    &cm,
                    &pr,
                    &guest_read_lat,
                    &pw,
                    &guest_write_lat,
                    dt_ms,
                ));
                curr_vdev_read.insert(dref, guest_read_lat);
                curr_vdev_write.insert(dref, guest_write_lat);
            }
        }

        let array_totals = compute_array_totals(
            &prev.stats,
            &stats,
            dt_ms,
            (!delta_guest_lat.is_empty()).then_some(&delta_guest_lat),
            (!delta_dev_lat.is_empty()).then_some(&delta_dev_lat),
        );

        self.prev = Some(SamplerBaseline {
            boot_id,
            uptime_ms,
            stats,
            disk_metrics: curr_disk_metrics,
            disk_health: curr_disk_health,
            disk_hists: curr_disk_hists,
            vdev_read_hists: curr_vdev_read,
            vdev_write_hists: curr_vdev_write,
            vdev_combined_hists: curr_vdev_combined,
        });

        let sample = MetricsSample {
            uptime_ms,
            dirty_regions,
            array_totals,
            disk_rates,
            vdev_rates,
        };
        self.last_sample = Some(sample.clone());
        ObserveOutcome::Sampled(sample)
    }

    /// Observe a newly polled [`StatusInfo`], updating `status.ops[*].rate` in
    /// place and returning a classified [`ObserveOutcome`].
    pub fn observe_classified(&mut self, info: &mut StatusInfo) -> ObserveOutcome {
        let should_seed_jobs = self.prev.as_ref().is_none_or(|p| p.boot_id != info.boot_id);
        let disk_hists: Vec<DevIoClassHist> = info.disk_os.iter().map(|os| os.lat).collect();
        let vdevs: Vec<(DiskRef, LatencyHist, LatencyHist, LatencyHist)> = info
            .vdevs
            .iter()
            .map(|v| (v.dref, v.guest_lat, v.guest_read_lat, v.guest_write_lat))
            .collect();
        let outcome = self.observe_raw(
            info.boot_id,
            info.uptime_ms,
            info.status.stats,
            info.status.dirty_regions,
            &info.status.members,
            &disk_hists,
            &vdevs,
            true,
        );
        match &outcome {
            ObserveOutcome::Seeded(_) => {
                if should_seed_jobs {
                    self.job_rates = [None; OpKind::COUNT];
                    self.seed_job_rates(info);
                }
            }
            ObserveOutcome::SameTick(_) => {}
            ObserveOutcome::Sampled(_) => {
                self.update_job_rates(info);
            }
        }
        outcome
    }

    /// Observe a newly polled [`StatusInfo`], updating `status.ops[*].rate` in
    /// place and returning client-sampled live rates in [`MetricsSample`].
    pub fn observe(&mut self, info: &mut StatusInfo) -> MetricsSample {
        self.observe_classified(info).into_sample()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ferraid_core::array::{Progress, RebuildReport, RecoveryReport};
    use ferraid_core::meta::{ConfigPlacement, Guid, MemberRole, MemberState};

    use crate::status::{
        ArrayState, ArrayStatus, LiveJobSnapshot, MetadataStatus, OpProgress, VdevStatus,
    };
    use crate::telemetry::{DiskOsSnapshot, IoClass, WindowedRate};

    fn sample_member_status(
        guid_byte: u8,
        role: MemberRole,
        slot: u8,
        dev_path: &str,
        size_bytes: u64,
    ) -> MemberStatus {
        let dref = match role {
            MemberRole::Data => DiskRef::Data(u32::from(slot)),
            MemberRole::Parity => DiskRef::Parity(u32::from(slot)),
        };
        MemberStatus {
            guid: Guid([guid_byte; 16]),
            role,
            state: MemberState::Ok,
            dref,
            dev_path: dev_path.into(),
            health: DiskHealth::Healthy,
            size_bytes,
            metrics: DiskMetrics::default(),
            slot,
            failure_reason: None,
        }
    }

    fn sample_vdev_status(idx: usize, size_bytes: u64) -> VdevStatus {
        VdevStatus {
            dref: DiskRef::Data(idx as u32),
            label: format!("data-{idx}"),
            dev_id: idx as i32,
            bdev_path: format!("/dev/ublkb{idx}"),
            symlink_path: None,
            size_bytes,
            mounts: Vec::new(),
            guest_lat: LatencyHist::default(),
            guest_read_lat: LatencyHist::default(),
            guest_write_lat: LatencyHist::default(),
        }
    }

    fn sample_status_info(name: &str, guid: Guid) -> StatusInfo {
        let members = vec![
            sample_member_status(1, MemberRole::Data, 0, "/dev/sda", 1 << 30),
            sample_member_status(2, MemberRole::Parity, 0, "/dev/sdb", 1 << 30),
        ];
        StatusInfo {
            version: "0.1.0".into(),
            pid: 4120,
            boot_id: 1,
            uptime_ms: 0,
            status: ArrayStatus {
                array_name: name.into(),
                array_guid: guid,
                config_seqno: 1,
                state: ArrayState::Healthy,
                stats: ArrayStats::default(),
                dirty_regions: 0,
                members,
                ops: Vec::new(),
                recent_jobs: Vec::new(),
                granule_size: 4096,
                region_size: 65_536,
                parity_cover: 1 << 20,
                metadata: MetadataStatus {
                    config_placement: ConfigPlacement::OnDisk,
                    disk_copies: 2,
                    host_config_paths: Vec::new(),
                    intent_dir: None,
                },
                read_only: false,
                intent_degraded_members: Vec::new(),
                warnings: Vec::new(),
            },
            disk_os: vec![DiskOsSnapshot::default(); 2],
            vdevs: Vec::new(),
            recent_events: Vec::new(),
        }
    }

    fn make_status(boot_id: u64, uptime_ms: u64, vdev_count: usize) -> StatusInfo {
        let mut info = sample_status_info("tank", Guid([0x11; 16]));
        info.boot_id = boot_id;
        info.uptime_ms = uptime_ms;
        info.pid = 1000;
        info.status.parity_cover = 1 << 30;
        info.disk_os = vec![DiskOsSnapshot::default(); info.status.members.len()];
        info.vdevs = (0..vdev_count)
            .map(|i| sample_vdev_status(i, 1 << 30))
            .collect();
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
            boot_id: 1,
            job_id: 1,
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
            boot_id: 1,
            job_id: 1,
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
            boot_id: 1,
            job_id: 2,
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
            boot_id: 1,
            job_id: 2,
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
            boot_id: 2,
            job_id: 1,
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
            boot_id: 2,
            job_id: 1,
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

    #[test]
    fn observe_raw_without_vdev_rates_still_accumulates_guest_latency_and_compact_json() {
        let mut sampler = TelemetrySampler::new();
        let members = vec![
            sample_member_status(1, MemberRole::Data, 0, "/dev/sda", 1 << 30),
            sample_member_status(2, MemberRole::Parity, 0, "/dev/sdb", 1 << 30),
        ];
        let mut dh0 = vec![DevIoClassHist::default(); 2];
        let mut g0 = LatencyHist::default();
        for _ in 0..5 {
            dh0[0].record_read_us(IoClass::Data, 40);
            g0.record_us(50);
        }
        let v0 = vec![(DiskRef::Data(0), g0, g0, LatencyHist::default())];

        let out0 = sampler.observe_raw(
            77,
            1_000,
            ArrayStats::default(),
            0,
            &members,
            &dh0,
            &v0,
            false,
        );
        assert!(matches!(out0, ObserveOutcome::Seeded(ref s) if s.vdev_rates.is_empty()));

        // Same-tick returns SameTick without clobbering baseline.
        let out_dup = sampler.observe_raw(
            77,
            1_000,
            ArrayStats::default(),
            0,
            &members,
            &dh0,
            &v0,
            false,
        );
        assert!(matches!(out_dup, ObserveOutcome::SameTick(ref s) if s.vdev_rates.is_empty()));

        // Next tick with new 4_000 us guest latency: guest_p50_us / guest_p99_us
        // MUST be populated even with include_vdev_rates = false, while vdev_rates is empty.
        let mut dh1 = dh0.clone();
        let mut g1 = g0;
        for _ in 0..5 {
            dh1[0].record_read_us(IoClass::Data, 1_500);
            g1.record_us(4_000);
        }
        let v1 = vec![(DiskRef::Data(0), g1, g1, LatencyHist::default())];
        let stats1 = ArrayStats {
            guest_reads: 10,
            guest_read_bytes: 40_960,
            ..Default::default()
        };
        let out1 = sampler.observe_raw(77, 2_000, stats1, 1, &members, &dh1, &v1, false);
        let sample1 = match out1 {
            ObserveOutcome::Sampled(s) => s,
            other => panic!("expected Sampled, got {other:?}"),
        };
        assert!(sample1.vdev_rates.is_empty());
        assert_eq!(sample1.array_totals.guest_read_iops, 10);
        assert!(sample1.array_totals.guest_p50_us.unwrap() >= 2_048);
        assert!(sample1.array_totals.guest_p99_us.unwrap() >= 2_048);
        assert!(sample1.array_totals.dev_p50_us.unwrap() >= 1_000);

        // Next tick with zero new guest ops must yield None guest latency (verifying
        // vdev_combined_hists baseline was updated even with include_vdev_rates = false).
        let out2 = sampler.observe_raw(77, 3_000, stats1, 1, &members, &dh1, &v1, false);
        let sample2 = match out2 {
            ObserveOutcome::Sampled(s) => s,
            other => panic!("expected Sampled, got {other:?}"),
        };
        assert_eq!(sample2.array_totals.guest_p50_us, None);
        assert_eq!(sample2.array_totals.guest_p99_us, None);

        // Compact JSON omits empty `vdev_rates` and `None` optionals, yet round-trips cleanly.
        let json = serde_json::to_string(&sample2).unwrap();
        assert!(!json.contains("vdev_rates"), "json={json}");
        assert!(!json.contains("write_amp_x100"), "json={json}");
        assert!(!json.contains("guest_p99_us"), "json={json}");
        assert!(!json.contains("read_p50_us"), "json={json}");
        let back: MetricsSample = serde_json::from_str(&json).unwrap();
        assert_eq!(back, sample2);
    }

    #[test]
    fn observe_raw_resets_slot_baseline_on_replaced_disk_reuse_and_sub_second_rebuild() {
        let mut sampler = TelemetrySampler::new();

        // Tick 0: failed Data(0) had accumulated high physical counters & 50 us latency.
        let mut m0 = vec![
            sample_member_status(1, MemberRole::Data, 0, "/dev/sda", 1 << 30),
            sample_member_status(2, MemberRole::Parity, 0, "/dev/sdb", 1 << 30),
        ];
        m0[0].health = DiskHealth::Failed;
        m0[0].metrics = DiskMetrics {
            guest_reads: 100,
            guest_read_bytes: 409_600,
            dev_reads: 500,
            dev_writes: 400,
            dev_read_bytes: 2_048_000,
            dev_write_bytes: 1_638_400,
            ..Default::default()
        };
        let mut dh0 = vec![DevIoClassHist::default(); 2];
        for _ in 0..100 {
            dh0[0].record_write_us(IoClass::Data, 50);
        }
        let v0 = vec![(
            DiskRef::Data(0),
            LatencyHist::default(),
            LatencyHist::default(),
            LatencyHist::default(),
        )];
        assert!(matches!(
            sampler.observe_raw(1, 1_000, ArrayStats::default(), 0, &m0, &dh0, &v0, true),
            ObserveOutcome::Seeded(_)
        ));

        // Tick 1 (Failed -> Rebuilding): spare resets physical metrics & hist (smaller counts).
        // Both `delta_dev_lat` AND `disk_rates[0]` must diff against zero, while vdev guest
        // rates stay continuous across the replacement!
        let mut m1 = m0.clone();
        m1[0].health = DiskHealth::Rebuilding;
        m1[0].metrics = DiskMetrics {
            guest_reads: 110,
            guest_read_bytes: 450_560,
            dev_reads: 0,
            dev_writes: 60,
            dev_read_bytes: 0,
            dev_write_bytes: 245_760,
            ..Default::default()
        };
        let mut dh1 = vec![DevIoClassHist::default(); 2];
        for _ in 0..10 {
            dh1[0].record_write_us(IoClass::Data, 3_000);
        }
        let sample1 =
            match sampler.observe_raw(1, 2_000, ArrayStats::default(), 0, &m1, &dh1, &v0, true) {
                ObserveOutcome::Sampled(s) => s,
                other => panic!("expected Sampled, got {other:?}"),
            };
        assert_eq!(sample1.disk_rates[0].io.write_iops, 60);
        assert_eq!(sample1.disk_rates[0].io.write_bps, 245_760);
        assert!(sample1.disk_rates[0].io.write_p50_us.unwrap() >= 2_048);
        assert!(
            sample1.array_totals.dev_p50_us.unwrap() >= 2_048,
            "delta_dev_lat must use zeroed eff_prev_hist on replacement: {:?}",
            sample1.array_totals.dev_p50_us
        );
        // Vdev guest rate remains continuous (+10 reads = 10 IOPS, NOT 110 IOPS).
        assert_eq!(sample1.vdev_rates[0].read_iops, 10);

        // Tick 2: disk fails again with modest counters, then Tick 3 completes a <1s rebuild
        // (Failed -> Healthy in a single tick) with HIGHER counters than the failed disk.
        let mut m2 = m1.clone();
        m2[0].health = DiskHealth::Failed;
        m2[0].metrics.dev_writes = 80;
        m2[0].metrics.dev_write_bytes = 327_680;
        let _ = sampler.observe_raw(1, 3_000, ArrayStats::default(), 0, &m2, &dh1, &v0, false);

        let mut m3 = m2.clone();
        m3[0].health = DiskHealth::Healthy;
        // Spare wrote 200 ops (greater than old 80), so regression alone wouldn't catch it!
        m3[0].metrics.dev_writes = 200;
        m3[0].metrics.dev_write_bytes = 819_200;
        let mut dh3 = vec![DevIoClassHist::default(); 2];
        for _ in 0..20 {
            dh3[0].record_write_us(IoClass::Data, 6_000);
        }
        let sample3 =
            match sampler.observe_raw(1, 4_000, ArrayStats::default(), 0, &m3, &dh3, &v0, false) {
                ObserveOutcome::Sampled(s) => s,
                other => panic!("expected Sampled, got {other:?}"),
            };
        assert_eq!(
            sample3.disk_rates[0].io.write_iops, 200,
            "sub-second Failed->Healthy replacement must not subtract dead disk's 80 writes"
        );
        assert_eq!(sample3.disk_rates[0].io.write_bps, 819_200);
        assert!(sample3.array_totals.dev_p50_us.unwrap() >= 4_096);
    }
}
