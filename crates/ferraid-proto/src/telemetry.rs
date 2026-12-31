//! Pure, clock-free telemetry value types and rate/histogram math.
//!
//! All wall-clock measurements (`Instant::now()`, `SystemTime`) live outside
//! this crate (`ferraid-datapath` / `ferraid-control`); this module provides the
//! deterministic value types, log2-microsecond histograms, rolling
//! rate/write-amplification calculators, and sliding-window job throughput/ETA
//! estimators shared across the daemon, `ferraid-sim`, and wire schemas.

use serde::{Deserialize, Serialize};

use ferraid_core::array::ArrayStats;
use ferraid_core::disk::DiskMetrics;

pub use crate::sampler::{MetricsSample, ObserveOutcome, TelemetrySampler};

// ---- LatencyHist & IoClass -------------------------------------------------

/// 24-bucket log2-microsecond latency histogram.
///
/// Bucket index formula: `idx = (63 - us.max(1).leading_zeros()).min(23)`:
///   - bucket 0:          `< 2 us` (i.e. `[0, 2)` us)
///   - bucket i (`1..23`): `[2^i, 2^(i+1))` us (e.g. 9: `512..1024` us, 15: `32_768..65_536` us, 22: `4_194_304..8_388_608` us)
///   - bucket 23:         `>= 8_388_608 us` (`>= 8.39 s`)
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct LatencyHist {
    pub buckets: [u64; 24],
    pub count: u64,
    pub sum_us: u64,
    pub max_us: u64,
}

impl LatencyHist {
    /// Total number of histogram buckets.
    pub const NUM_BUCKETS: usize = 24;

    /// Map a microsecond sample to its bucket index in `0..24`.
    pub const fn bucket_index(us: u64) -> usize {
        let clamped = if us == 0 { 1 } else { us };
        let idx = 63 - clamped.leading_zeros();
        if idx > 23 { 23 } else { idx as usize }
    }

    /// Inclusive lower bound and exclusive upper bound (in microseconds) for
    /// bucket `idx`. Bucket 23 is open-ended (`None` upper bound).
    pub(crate) const fn bucket_bounds_us(idx: usize) -> (u64, Option<u64>) {
        match idx {
            0 => (0, Some(2)),
            1..=22 => (1u64 << idx, Some(1u64 << (idx + 1))),
            _ => (1u64 << 23, None),
        }
    }

    /// Exclusive upper bound in microseconds for Prometheus `le` exposition
    /// (`Some(2), Some(4), ..., Some(8_388_608)` for buckets `0..23`; `None` for
    /// the `+Inf` overflow bucket 23).
    pub const fn bucket_upper_bound_us(idx: usize) -> Option<u64> {
        if idx < 23 {
            Some(1u64 << (idx + 1))
        } else {
            None
        }
    }

    /// True if no samples have been recorded.
    pub const fn is_empty(&self) -> bool {
        self.count == 0
    }

    /// Record a single latency observation in microseconds.
    pub fn record_us(&mut self, us: u64) {
        let idx = Self::bucket_index(us);
        self.buckets[idx] = self.buckets[idx].saturating_add(1);
        self.count = self.count.saturating_add(1);
        self.sum_us = self.sum_us.saturating_add(us);
        if us > self.max_us {
            self.max_us = us;
        }
    }

    /// Return a new histogram merging `self` and `other`.
    pub fn merge(&self, other: &Self) -> Self {
        let mut out = *self;
        out.merge_in_place(other);
        out
    }

    /// Merge `other`'s counts, sum, and max into `self`.
    pub fn merge_in_place(&mut self, other: &Self) {
        for (dst, &src) in self.buckets.iter_mut().zip(other.buckets.iter()) {
            *dst = dst.saturating_add(src);
        }
        self.count = self.count.saturating_add(other.count);
        self.sum_us = self.sum_us.saturating_add(other.sum_us);
        if other.max_us > self.max_us {
            self.max_us = other.max_us;
        }
    }

    /// Compute the delta histogram between a newer cumulative snapshot (`self`)
    /// and an earlier cumulative snapshot (`earlier`). Saturates at zero if a
    /// counter reset occurred.
    pub fn saturating_sub(&self, earlier: &Self) -> Self {
        let mut buckets = [0u64; Self::NUM_BUCKETS];
        let mut count = 0u64;
        for (i, slot) in buckets.iter_mut().enumerate() {
            let d = self.buckets[i].saturating_sub(earlier.buckets[i]);
            *slot = d;
            count = count.saturating_add(d);
        }
        let sum_us = self.sum_us.saturating_sub(earlier.sum_us);
        let max_us = if count == 0 {
            0
        } else if count == 1 {
            sum_us
        } else if self.max_us > earlier.max_us {
            self.max_us
        } else {
            let top_idx = buckets.iter().rposition(|&c| c > 0).unwrap_or(0);
            let hi = Self::bucket_upper_bound_us(top_idx)
                .map(|u| u.saturating_sub(1))
                .unwrap_or(self.max_us);
            hi.min(self.max_us).min(sum_us)
        };
        Self {
            buckets,
            count,
            sum_us,
            max_us,
        }
    }

    /// Estimate the `q_num / q_den` quantile in microseconds via linear
    /// intra-bucket interpolation using exact `u128` arithmetic.
    ///
    /// Returns `None` if the histogram is empty or `q_den == 0`.
    /// Guaranteed monotonic in `q_num / q_den` and bounded above by `max_us`
    /// for histograms populated via [`Self::record_us`].
    pub(crate) fn quantile_us(&self, q_num: u64, q_den: u64) -> Option<u64> {
        if q_den == 0 {
            return None;
        }
        let total: u64 = self.buckets.iter().copied().sum();
        if total == 0 {
            return None;
        }
        let q_num = q_num.min(q_den);
        let target_scaled = (q_num as u128) * (total as u128);
        let q_den_u128 = q_den as u128;

        let mut cum: u64 = 0;
        for (i, &b) in self.buckets.iter().enumerate() {
            if b == 0 {
                continue;
            }
            let prev_cum = cum;
            cum = cum.saturating_add(b);
            if (cum as u128) * q_den_u128 >= target_scaled {
                let (lo, hi_opt) = Self::bucket_bounds_us(i);
                let hi = match hi_opt {
                    Some(upper) => upper,
                    None => self.max_us.max(lo),
                };
                let within_num = target_scaled.saturating_sub((prev_cum as u128) * q_den_u128);
                let within_den = (b as u128) * q_den_u128;
                let width = (hi - lo) as u128;
                let interp = (lo as u128) + (width * within_num) / within_den;
                let val = u64::try_from(interp).unwrap_or(u64::MAX);
                let clamp_to_max =
                    self.max_us > 0 || (self.sum_us == 0 && self.buckets[0] == total);
                return Some(if clamp_to_max {
                    val.min(self.max_us)
                } else {
                    val
                });
            }
        }
        Some(self.max_us)
    }

    /// Median (p50) latency estimate in microseconds.
    pub fn p50_us(&self) -> Option<u64> {
        self.quantile_us(50, 100)
    }

    /// 99th-percentile (p99) latency estimate in microseconds.
    pub fn p99_us(&self) -> Option<u64> {
        self.quantile_us(99, 100)
    }

    /// Arithmetic mean latency in microseconds (`sum_us / count`).
    #[cfg(test)]
    pub(crate) fn mean_us(&self) -> Option<u64> {
        self.sum_us.checked_div(self.count)
    }
}

/// Logical IO class tag used by `MeteredUringDev` in `ferraid-datapath` to
/// separate data, parity, intent-log, and config-mirror latency histograms per
/// device.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum IoClass {
    Data,
    Parity,
    Intent,
    Config,
}

impl IoClass {
    /// Dense array index in `0..4`.
    pub const fn index(self) -> usize {
        match self {
            IoClass::Data => 0,
            IoClass::Parity => 1,
            IoClass::Intent => 2,
            IoClass::Config => 3,
        }
    }

    /// Lowercase metric/label name.
    pub const fn name(self) -> &'static str {
        match self {
            IoClass::Data => "data",
            IoClass::Parity => "parity",
            IoClass::Intent => "intent",
            IoClass::Config => "config",
        }
    }
}

/// Cumulative read, write, and flush [`LatencyHist`]s for one [`IoClass`].
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ClassLatencyHists {
    pub read: LatencyHist,
    pub write: LatencyHist,
    pub flush: LatencyHist,
}

impl ClassLatencyHists {
    pub fn saturating_sub(&self, earlier: &Self) -> Self {
        Self {
            read: self.read.saturating_sub(&earlier.read),
            write: self.write.saturating_sub(&earlier.write),
            flush: self.flush.saturating_sub(&earlier.flush),
        }
    }

    pub fn merge(&self, other: &Self) -> Self {
        Self {
            read: self.read.merge(&other.read),
            write: self.write.merge(&other.write),
            flush: self.flush.merge(&other.flush),
        }
    }

    /// Combined histogram across read, write, and flush ops in this class.
    pub fn combined(&self) -> LatencyHist {
        self.read.merge(&self.write).merge(&self.flush)
    }
}

/// Per-device cumulative latency histograms across all four [`IoClass`]es.
///
/// `Copy` and allocation-free so `ferraid-datapath`'s `MeteredUringDev` can share
/// it via `Rc<Cell<...>>` with zero `RefCell` borrow-across-await hazards.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct DevIoClassHist {
    pub data: ClassLatencyHists,
    pub parity: ClassLatencyHists,
    pub intent: ClassLatencyHists,
    pub config: ClassLatencyHists,
}

impl DevIoClassHist {
    pub const fn class(&self, class: IoClass) -> &ClassLatencyHists {
        match class {
            IoClass::Data => &self.data,
            IoClass::Parity => &self.parity,
            IoClass::Intent => &self.intent,
            IoClass::Config => &self.config,
        }
    }

    pub(crate) fn class_mut(&mut self, class: IoClass) -> &mut ClassLatencyHists {
        match class {
            IoClass::Data => &mut self.data,
            IoClass::Parity => &mut self.parity,
            IoClass::Intent => &mut self.intent,
            IoClass::Config => &mut self.config,
        }
    }

    pub fn record_read_us(&mut self, class: IoClass, us: u64) {
        self.class_mut(class).read.record_us(us);
    }

    pub fn record_write_us(&mut self, class: IoClass, us: u64) {
        self.class_mut(class).write.record_us(us);
    }

    pub fn record_flush_us(&mut self, class: IoClass, us: u64) {
        self.class_mut(class).flush.record_us(us);
    }

    pub fn saturating_sub(&self, earlier: &Self) -> Self {
        Self {
            data: self.data.saturating_sub(&earlier.data),
            parity: self.parity.saturating_sub(&earlier.parity),
            intent: self.intent.saturating_sub(&earlier.intent),
            config: self.config.saturating_sub(&earlier.config),
        }
    }

    pub fn merge(&self, other: &Self) -> Self {
        Self {
            data: self.data.merge(&other.data),
            parity: self.parity.merge(&other.parity),
            intent: self.intent.merge(&other.intent),
            config: self.config.merge(&other.config),
        }
    }

    /// Physical data/parity read latency histogram (`data.read ∪ parity.read`).
    pub fn dev_read_hist(&self) -> LatencyHist {
        self.data.read.merge(&self.parity.read)
    }

    /// Physical data/parity write latency histogram (`data.write ∪ parity.write`).
    pub fn dev_write_hist(&self) -> LatencyHist {
        self.data.write.merge(&self.parity.write)
    }

    /// Combined physical data/parity read + write latency histogram.
    pub fn dev_combined_hist(&self) -> LatencyHist {
        self.dev_read_hist().merge(&self.dev_write_hist())
    }

    /// Combined write-intent log latency histogram (read + write + flush).
    pub(crate) fn intent_combined_hist(&self) -> LatencyHist {
        self.intent.combined()
    }
}

// ---- Live Rates & Snapshots ------------------------------------------------

/// Rolling per-disk (or per-vdev guest) IOPS, byte throughput, and latency
/// quantiles over the most recent telemetry interval.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct DiskLiveRates {
    pub read_iops: u64,
    pub write_iops: u64,
    pub read_bps: u64,
    pub write_bps: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub read_p50_us: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub read_p99_us: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub write_p50_us: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub write_p99_us: Option<u64>,
}

/// Aggregate rolling array-wide live telemetry (guest vs physical IO, intent
/// rate, write amplification, and guest vs physical latency quantiles).
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ArrayLiveTotals {
    pub guest_read_iops: u64,
    pub guest_write_iops: u64,
    pub guest_read_bps: u64,
    pub guest_write_bps: u64,
    pub dev_read_iops: u64,
    pub dev_write_iops: u64,
    pub dev_read_bps: u64,
    pub dev_write_bps: u64,
    pub intent_writes_per_sec: u64,
    pub intent_bps: u64,
    /// Total physical-write / guest-write amplification scaled by 100:
    /// `((dev_write_bps + intent_write_bps) * 100) / guest_write_bps` (`None` when `guest_write_bps == 0`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub write_amp_x100: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub guest_p50_us: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub guest_p99_us: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dev_p50_us: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dev_p99_us: Option<u64>,
}

/// Per-member OS-layer cumulative telemetry snapshot carried in `StatusInfo`
/// parallel to `ArrayStatus::members`: cumulative `IoClass` histograms (for
/// Prometheus, cumulative status views, and client delta rate math) and
/// wall-clock age of the most recent IO error.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct DiskOsSnapshot {
    /// Cumulative OS-timed histograms per [`IoClass`] (`Data`, `Parity`, `Intent`, `Config`).
    pub lat: DevIoClassHist,
    /// Milliseconds elapsed since the last recorded IO error on this disk.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_error_age_ms: Option<u64>,
}

/// Client-sampled rolling physical and intent-log rates for one member disk
/// over the most recent telemetry interval.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct DiskOsRates {
    /// Rolling physical read/write IOPS, bytes/sec, and p50/p99 over the latest tick.
    pub io: DiskLiveRates,
    /// Rolling intent-log write ops/sec over the latest tick.
    #[serde(default)]
    pub intent_writes_per_sec: u64,
    /// Rolling intent-log bytes/sec over the latest tick.
    #[serde(default)]
    pub intent_bps: u64,
    /// Rolling intent-log p99 latency (us) over the latest tick.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub intent_p99_us: Option<u64>,
}

#[cfg(any(test, feature = "test-utils"))]
impl DiskOsSnapshot {
    /// Cumulative read latency histogram for `class`.
    pub const fn class_read_lat(&self, class: IoClass) -> LatencyHist {
        self.lat.class(class).read
    }

    /// Cumulative write latency histogram for `class`.
    pub const fn class_write_lat(&self, class: IoClass) -> LatencyHist {
        self.lat.class(class).write
    }

    /// Cumulative flush latency histogram for `class`.
    pub const fn class_flush_lat(&self, class: IoClass) -> LatencyHist {
        self.lat.class(class).flush
    }
}

/// Scale a delta count or byte count over `dt_ms` milliseconds to a per-second
/// integer rate using overflow-free `u128` arithmetic. Returns `0` when `dt_ms == 0`.
pub(crate) const fn rate_per_sec(delta: u64, dt_ms: u64) -> u64 {
    if dt_ms == 0 {
        return 0;
    }
    let scaled = (delta as u128) * 1000 / (dt_ms as u128);
    if scaled > u64::MAX as u128 {
        u64::MAX
    } else {
        scaled as u64
    }
}

/// Compute physical-device [`DiskLiveRates`] over an interval `dt_ms` from two
/// monotonic [`DiskMetrics`] snapshots and corresponding cumulative read/write
/// [`LatencyHist`] snapshots.
pub fn compute_disk_rates(
    prev: &DiskMetrics,
    curr: &DiskMetrics,
    prev_read_lat: &LatencyHist,
    curr_read_lat: &LatencyHist,
    prev_write_lat: &LatencyHist,
    curr_write_lat: &LatencyHist,
    dt_ms: u64,
) -> DiskLiveRates {
    let d_reads = curr.dev_reads.saturating_sub(prev.dev_reads);
    let d_writes = curr.dev_writes.saturating_sub(prev.dev_writes);
    let d_read_bytes = curr.dev_read_bytes.saturating_sub(prev.dev_read_bytes);
    let d_write_bytes = curr.dev_write_bytes.saturating_sub(prev.dev_write_bytes);

    let d_rlat = curr_read_lat.saturating_sub(prev_read_lat);
    let d_wlat = curr_write_lat.saturating_sub(prev_write_lat);

    DiskLiveRates {
        read_iops: rate_per_sec(d_reads, dt_ms),
        write_iops: rate_per_sec(d_writes, dt_ms),
        read_bps: rate_per_sec(d_read_bytes, dt_ms),
        write_bps: rate_per_sec(d_write_bytes, dt_ms),
        read_p50_us: d_rlat.p50_us(),
        read_p99_us: d_rlat.p99_us(),
        write_p50_us: d_wlat.p50_us(),
        write_p99_us: d_wlat.p99_us(),
    }
}

/// Compute client-sampled [`DiskOsRates`] over `dt_ms` from previous and
/// current [`DiskMetrics`] + [`DevIoClassHist`] snapshots.
pub fn compute_disk_os_rates(
    prev_metrics: &DiskMetrics,
    curr_metrics: &DiskMetrics,
    prev_lat: &DevIoClassHist,
    curr_lat: &DevIoClassHist,
    dt_ms: u64,
) -> DiskOsRates {
    let io = compute_disk_rates(
        prev_metrics,
        curr_metrics,
        &prev_lat.dev_read_hist(),
        &curr_lat.dev_read_hist(),
        &prev_lat.dev_write_hist(),
        &curr_lat.dev_write_hist(),
        dt_ms,
    );
    let d_intent_writes = curr_metrics
        .intent_writes
        .saturating_sub(prev_metrics.intent_writes);
    let d_intent_bytes = curr_metrics
        .intent_bytes
        .saturating_sub(prev_metrics.intent_bytes);
    let d_intent_lat = curr_lat
        .intent_combined_hist()
        .saturating_sub(&prev_lat.intent_combined_hist());

    DiskOsRates {
        io,
        intent_writes_per_sec: rate_per_sec(d_intent_writes, dt_ms),
        intent_bps: rate_per_sec(d_intent_bytes, dt_ms),
        intent_p99_us: d_intent_lat.p99_us(),
    }
}

/// Compute guest-level [`DiskLiveRates`] for a data vdev from two monotonic
/// [`DiskMetrics`] snapshots and corresponding cumulative guest read/write
/// [`LatencyHist`] snapshots.
pub fn compute_guest_rates(
    prev: &DiskMetrics,
    curr: &DiskMetrics,
    prev_read_lat: &LatencyHist,
    curr_read_lat: &LatencyHist,
    prev_write_lat: &LatencyHist,
    curr_write_lat: &LatencyHist,
    dt_ms: u64,
) -> DiskLiveRates {
    let d_reads = curr.guest_reads.saturating_sub(prev.guest_reads);
    let d_writes = curr.guest_writes.saturating_sub(prev.guest_writes);
    let d_read_bytes = curr.guest_read_bytes.saturating_sub(prev.guest_read_bytes);
    let d_write_bytes = curr
        .guest_write_bytes
        .saturating_sub(prev.guest_write_bytes);

    let d_rlat = curr_read_lat.saturating_sub(prev_read_lat);
    let d_wlat = curr_write_lat.saturating_sub(prev_write_lat);

    DiskLiveRates {
        read_iops: rate_per_sec(d_reads, dt_ms),
        write_iops: rate_per_sec(d_writes, dt_ms),
        read_bps: rate_per_sec(d_read_bytes, dt_ms),
        write_bps: rate_per_sec(d_write_bytes, dt_ms),
        read_p50_us: d_rlat.p50_us(),
        read_p99_us: d_rlat.p99_us(),
        write_p50_us: d_wlat.p50_us(),
        write_p99_us: d_wlat.p99_us(),
    }
}

/// Compute total physical-write / guest-write amplification scaled by 100:
/// `((dev_write + intent_write) * 100) / guest_write` (saturated to
/// `u32::MAX`), or `None` when `guest_write == 0`.
pub const fn write_amp_x100(guest_write: u64, dev_write: u64, intent_write: u64) -> Option<u32> {
    if guest_write == 0 {
        None
    } else {
        let phys_write = (dev_write as u128).saturating_add(intent_write as u128);
        let amp = phys_write.saturating_mul(100) / (guest_write as u128);
        if amp > u32::MAX as u128 {
            Some(u32::MAX)
        } else {
            Some(amp as u32)
        }
    }
}

/// Compute aggregate [`ArrayLiveTotals`] over `dt_ms` from two monotonic
/// [`ArrayStats`] snapshots and optional interval-delta guest/device latency
/// histograms.
pub fn compute_array_totals(
    prev: &ArrayStats,
    curr: &ArrayStats,
    dt_ms: u64,
    delta_guest_lat: Option<&LatencyHist>,
    delta_dev_lat: Option<&LatencyHist>,
) -> ArrayLiveTotals {
    let guest_read_iops = rate_per_sec(curr.guest_reads.saturating_sub(prev.guest_reads), dt_ms);
    let guest_write_iops = rate_per_sec(curr.guest_writes.saturating_sub(prev.guest_writes), dt_ms);
    let guest_read_bps = rate_per_sec(
        curr.guest_read_bytes.saturating_sub(prev.guest_read_bytes),
        dt_ms,
    );
    let guest_write_bps = rate_per_sec(
        curr.guest_write_bytes
            .saturating_sub(prev.guest_write_bytes),
        dt_ms,
    );
    let dev_read_iops = rate_per_sec(curr.dev_reads.saturating_sub(prev.dev_reads), dt_ms);
    let dev_write_iops = rate_per_sec(curr.dev_writes.saturating_sub(prev.dev_writes), dt_ms);
    let dev_read_bps = rate_per_sec(
        curr.dev_read_bytes.saturating_sub(prev.dev_read_bytes),
        dt_ms,
    );
    let dev_write_bps = rate_per_sec(
        curr.dev_write_bytes.saturating_sub(prev.dev_write_bytes),
        dt_ms,
    );
    let intent_writes_per_sec =
        rate_per_sec(curr.intent_writes.saturating_sub(prev.intent_writes), dt_ms);
    let intent_bps = rate_per_sec(curr.intent_bytes.saturating_sub(prev.intent_bytes), dt_ms);
    let intent_write_bps = rate_per_sec(
        curr.intent_write_bytes
            .saturating_sub(prev.intent_write_bytes),
        dt_ms,
    );

    let write_amp_x100 = write_amp_x100(guest_write_bps, dev_write_bps, intent_write_bps);

    ArrayLiveTotals {
        guest_read_iops,
        guest_write_iops,
        guest_read_bps,
        guest_write_bps,
        dev_read_iops,
        dev_write_iops,
        dev_read_bps,
        dev_write_bps,
        intent_writes_per_sec,
        intent_bps,
        write_amp_x100,
        guest_p50_us: delta_guest_lat.and_then(LatencyHist::p50_us),
        guest_p99_us: delta_guest_lat.and_then(LatencyHist::p99_us),
        dev_p50_us: delta_dev_lat.and_then(LatencyHist::p50_us),
        dev_p99_us: delta_dev_lat.and_then(LatencyHist::p99_us),
    }
}

// ---- WindowedRate & Sliding-Window RateWindow ------------------------------

/// Smoothed throughput and estimated remaining duration for a background job.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct WindowedRate {
    pub bytes_per_sec: u64,
    pub eta_ms: Option<u64>,
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
struct RateDelta {
    bytes: u64,
    dt_ms: u64,
}

/// Pure, clock-free 8-sample sliding-window rate & ETA estimator for
/// background jobs (recovery, rebuild, scrub, verify).
///
/// Stores per-interval `(delta_bytes, delta_ms)` samples rather than raw
/// wall-clock endpoints so pause/resume gaps and zero-dt ticks never dilute
/// throughput or corrupt ETA.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RateWindow {
    deltas: [RateDelta; Self::WINDOW],
    next: usize,
    len: usize,
    /// Last active `(cursor_bytes, elapsed_ms)` observation used to derive the
    /// next interval delta. Cleared while paused so paused intervals are never
    /// charged as active time.
    anchor: Option<(u64, u64)>,
    paused: bool,
}

impl Default for RateWindow {
    fn default() -> Self {
        Self::new()
    }
}

impl RateWindow {
    /// Fixed sliding-window depth (8 interval deltas).
    pub(crate) const WINDOW: usize = 8;

    /// Create an empty rate window with no initial anchor.
    pub const fn new() -> Self {
        Self {
            deltas: [RateDelta { bytes: 0, dt_ms: 0 }; Self::WINDOW],
            next: 0,
            len: 0,
            anchor: None,
            paused: false,
        }
    }

    /// Create a rate window anchored at a known starting `(cursor_bytes, elapsed_ms)`
    /// (safe for checkpoint-resumed rebuilds starting at `cursor_bytes > 0`).
    pub const fn with_start(cursor_bytes: u64, elapsed_ms: u64) -> Self {
        Self {
            deltas: [RateDelta { bytes: 0, dt_ms: 0 }; Self::WINDOW],
            next: 0,
            len: 0,
            anchor: Some((cursor_bytes, elapsed_ms)),
            paused: false,
        }
    }

    /// Number of active interval deltas currently held (`0..=WINDOW`).
    pub const fn sample_count(&self) -> usize {
        self.len
    }

    /// Whether the estimator is currently in the paused state.
    pub const fn is_paused(&self) -> bool {
        self.paused
    }

    /// Enter paused state: drops the active anchor so the paused wall-clock
    /// duration is never added to any interval delta, while preserving the
    /// prior active samples so throughput stabilizes immediately upon resume.
    pub fn pause(&mut self) {
        self.paused = true;
        self.anchor = None;
    }

    /// Leave paused state and establish a fresh active anchor at
    /// `(cursor_bytes, elapsed_ms)`.
    pub fn resume(&mut self, cursor_bytes: u64, elapsed_ms: u64) {
        self.paused = false;
        self.anchor = Some((cursor_bytes, elapsed_ms));
    }

    /// Directly push an active `(delta_bytes, delta_ms)` sample. Ignores
    /// zero-dt gaps (`delta_ms == 0`) and samples while paused.
    pub(crate) fn record_delta(&mut self, delta_bytes: u64, delta_ms: u64) {
        if self.paused || delta_ms == 0 {
            return;
        }
        self.deltas[self.next] = RateDelta {
            bytes: delta_bytes,
            dt_ms: delta_ms,
        };
        self.next = (self.next + 1) % Self::WINDOW;
        if self.len < Self::WINDOW {
            self.len += 1;
        }
    }

    /// Observe `(cursor_bytes, elapsed_ms)` for a running job.
    ///
    /// - If paused, does nothing.
    /// - If unanchored, sets the anchor without emitting a synthetic delta.
    /// - If `elapsed_ms <= prev_elapsed_ms`, skips the zero/non-monotonic dt
    ///   without dropping bytes (keeps the previous anchor intact).
    /// - If `cursor_bytes < prev_cursor_bytes` (cursor reset), clears stale
    ///   deltas and re-anchors cleanly.
    pub fn observe(&mut self, cursor_bytes: u64, elapsed_ms: u64) {
        if self.paused {
            return;
        }
        let Some((prev_bytes, prev_ms)) = self.anchor else {
            self.anchor = Some((cursor_bytes, elapsed_ms));
            return;
        };
        if elapsed_ms <= prev_ms {
            return;
        }
        if cursor_bytes < prev_bytes {
            self.len = 0;
            self.next = 0;
            self.anchor = Some((cursor_bytes, elapsed_ms));
            return;
        }
        let delta_bytes = cursor_bytes - prev_bytes;
        let delta_ms = elapsed_ms - prev_ms;
        self.record_delta(delta_bytes, delta_ms);
        self.anchor = Some((cursor_bytes, elapsed_ms));
    }

    /// Convenience wrapper handling pause/resume transitions automatically on
    /// every periodic tick.
    pub fn observe_with_pause(&mut self, cursor_bytes: u64, elapsed_ms: u64, paused: bool) {
        if paused {
            if !self.paused {
                self.pause();
            }
            return;
        }
        if self.paused {
            self.resume(cursor_bytes, elapsed_ms);
            return;
        }
        self.observe(cursor_bytes, elapsed_ms);
    }

    /// Compute smoothed throughput and ETA for `remaining_bytes`.
    ///
    /// Returns `{ bytes_per_sec: 0, eta_ms: None }` while paused or before any
    /// positive-dt sample has been recorded. Returns `eta_ms: Some(0)` when
    /// active and `remaining_bytes == 0`, or `eta_ms: None` if zero bytes have
    /// been moved across the active window.
    pub fn compute(&self, remaining_bytes: u64) -> WindowedRate {
        if self.paused || self.len == 0 {
            return WindowedRate {
                bytes_per_sec: 0,
                eta_ms: None,
            };
        }
        let mut total_bytes = 0u128;
        let mut total_ms = 0u128;
        // When len < WINDOW, active entries occupy 0..len; when len == WINDOW,
        // all WINDOW slots are active.
        for slot in &self.deltas[..self.len] {
            total_bytes = total_bytes.saturating_add(slot.bytes as u128);
            total_ms = total_ms.saturating_add(slot.dt_ms as u128);
        }
        let bps = total_bytes.saturating_mul(1000) / total_ms;
        let bytes_per_sec = u64::try_from(bps).unwrap_or(u64::MAX);
        let eta_ms = if remaining_bytes == 0 {
            Some(0)
        } else {
            (remaining_bytes as u128)
                .saturating_mul(total_ms)
                .checked_div(total_bytes)
                .map(|eta| u64::try_from(eta).unwrap_or(u64::MAX))
        };
        WindowedRate {
            bytes_per_sec,
            eta_ms,
        }
    }
}

#[cfg(test)]
mod tests {

    use super::*;

    #[test]
    fn latency_hist_exact_bucket_boundaries() {
        assert_eq!(LatencyHist::bucket_index(0), 0);
        assert_eq!(LatencyHist::bucket_index(1), 0);
        assert_eq!(LatencyHist::bucket_index(2), 1);
        assert_eq!(LatencyHist::bucket_index(3), 1);
        assert_eq!(LatencyHist::bucket_index(4), 2);
        assert_eq!(LatencyHist::bucket_index(7), 2);
        assert_eq!(LatencyHist::bucket_index(8), 3);
        assert_eq!(LatencyHist::bucket_index(511), 8);
        assert_eq!(LatencyHist::bucket_index(512), 9);
        assert_eq!(LatencyHist::bucket_index(1023), 9);
        assert_eq!(LatencyHist::bucket_index(1024), 10);
        assert_eq!(LatencyHist::bucket_index(16_383), 13);
        assert_eq!(LatencyHist::bucket_index(16_384), 14);
        assert_eq!(LatencyHist::bucket_index(32_767), 14);
        assert_eq!(LatencyHist::bucket_index(32_768), 15);
        assert_eq!(LatencyHist::bucket_index(65_535), 15);
        assert_eq!(LatencyHist::bucket_index(65_536), 16);
        assert_eq!(LatencyHist::bucket_index(1_000_000), 19);
        assert_eq!(LatencyHist::bucket_index(4_194_303), 21);
        assert_eq!(LatencyHist::bucket_index(4_194_304), 22);
        assert_eq!(LatencyHist::bucket_index(8_388_607), 22);
        assert_eq!(LatencyHist::bucket_index(8_388_608), 23);
        assert_eq!(LatencyHist::bucket_index(10_000_000), 23);
        assert_eq!(LatencyHist::bucket_index(u64::MAX), 23);

        assert_eq!(LatencyHist::bucket_bounds_us(0), (0, Some(2)));
        assert_eq!(LatencyHist::bucket_bounds_us(9), (512, Some(1024)));
        assert_eq!(LatencyHist::bucket_bounds_us(14), (16_384, Some(32_768)));
        assert_eq!(LatencyHist::bucket_bounds_us(15), (32_768, Some(65_536)));
        assert_eq!(
            LatencyHist::bucket_bounds_us(22),
            (4_194_304, Some(8_388_608))
        );
        assert_eq!(LatencyHist::bucket_bounds_us(23), (8_388_608, None));
        assert_eq!(LatencyHist::bucket_upper_bound_us(0), Some(2));
        assert_eq!(LatencyHist::bucket_upper_bound_us(14), Some(32_768));
        assert_eq!(LatencyHist::bucket_upper_bound_us(15), Some(65_536));
        assert_eq!(LatencyHist::bucket_upper_bound_us(22), Some(8_388_608));
        assert_eq!(LatencyHist::bucket_upper_bound_us(23), None);
    }

    #[test]
    fn latency_hist_empty_zero_and_single_sample() {
        let empty = LatencyHist::default();
        assert!(empty.is_empty());
        assert_eq!(empty.p50_us(), None);
        assert_eq!(empty.p99_us(), None);
        assert_eq!(empty.mean_us(), None);
        assert_eq!(empty.quantile_us(50, 0), None);

        let mut zeros = LatencyHist::default();
        zeros.record_us(0);
        zeros.record_us(0);
        assert_eq!(zeros.count, 2);
        assert_eq!(zeros.buckets[0], 2);
        assert_eq!(zeros.p50_us(), Some(0));
        assert_eq!(zeros.p99_us(), Some(0));
        assert_eq!(zeros.mean_us(), Some(0));

        let mut single = LatencyHist::default();
        single.record_us(1000);
        assert_eq!(single.p50_us(), Some(768)); // midpoint of [512, 1024)
        assert_eq!(single.p99_us(), Some(1000)); // clamped to max_us
        assert_eq!(single.quantile_us(50, 0), None);
    }

    #[test]
    fn latency_hist_hdd_seeks_and_overflow_bucket_interpolation() {
        // Multi-millisecond HDD seeks (32.7 ms..200 ms) land in finite buckets 15..22
        // without overflowing bucket 23.
        let mut hdd = LatencyHist::default();
        hdd.record_us(32_768);
        hdd.record_us(100_000);
        hdd.record_us(200_000);
        assert_eq!(hdd.buckets[15], 1);
        assert_eq!(hdd.buckets[16], 1);
        assert_eq!(hdd.buckets[17], 1);
        assert_eq!(hdd.buckets[23], 0);
        let hdd_p50 = hdd.p50_us().unwrap();
        let hdd_p99 = hdd.p99_us().unwrap();
        assert!((65_536..=131_072).contains(&hdd_p50));
        assert!((131_072..=200_000).contains(&hdd_p99));

        // Samples >= 8_388_608 us (>= 8.39 s) land in overflow bucket 23 and
        // interpolate cleanly between 2^23 and max_us.
        let mut h = LatencyHist::default();
        h.record_us(10_000_000);
        h.record_us(20_000_000);
        assert_eq!(h.buckets[23], 2);
        let p50 = h.p50_us().unwrap();
        let p99 = h.p99_us().unwrap();
        assert!((8_388_608..=20_000_000).contains(&p50));
        assert!((p50..=20_000_000).contains(&p99));
    }

    #[test]
    fn compute_disk_rates_and_array_totals_exact_write_amp() {
        let prev_disk = DiskMetrics::default();
        let curr_disk = DiskMetrics {
            guest_reads: 50,
            guest_writes: 40,
            guest_read_bytes: 50 * 4096,
            guest_write_bytes: 40 * 4096,
            dev_reads: 90,
            dev_writes: 40,
            dev_read_bytes: 90 * 4096,
            dev_write_bytes: 40 * 4096,
            intent_writes: 4,
            intent_bytes: 4 * 4096,
            ..Default::default()
        };
        let prev_lat = LatencyHist::default();
        let mut curr_rlat = LatencyHist::default();
        let mut curr_wlat = LatencyHist::default();
        for _ in 0..10 {
            curr_rlat.record_us(600);
            curr_wlat.record_us(1500);
        }

        // dt_ms = 500 -> rates double relative to counts.
        let rates = compute_disk_rates(
            &prev_disk, &curr_disk, &prev_lat, &curr_rlat, &prev_lat, &curr_wlat, 500,
        );
        assert_eq!(rates.read_iops, 180);
        assert_eq!(rates.write_iops, 80);
        assert_eq!(rates.read_bps, 180 * 4096);
        assert_eq!(rates.write_bps, 80 * 4096);
        assert!(rates.read_p50_us.is_some());
        assert!(rates.write_p99_us.unwrap() >= rates.write_p50_us.unwrap());

        // dt_ms = 0 must never panic and returns 0 rates.
        let zero_dt = compute_disk_rates(
            &prev_disk, &curr_disk, &prev_lat, &curr_rlat, &prev_lat, &curr_wlat, 0,
        );
        assert_eq!(zero_dt.read_iops, 0);
        assert_eq!(zero_dt.write_bps, 0);

        // ArrayLiveTotals write_amp_x100:
        // guest_write_bytes = 100 KiB, dev_write_bytes = 300 KiB (4D+2P RMW),
        // intent_write_bytes = 16 KiB, intent_read_bytes = 32 KiB (intent reads
        // must count in intent_bps but NOT inflate write_amp_x100!)
        // => ((300 + 16) * 100) / 100 = 316 (3.16x)
        let prev_stats = ArrayStats::default();
        let curr_stats = ArrayStats {
            guest_reads: 10,
            guest_writes: 25,
            guest_read_bytes: 40 * 1024,
            guest_write_bytes: 100 * 1024,
            dev_reads: 85,
            dev_writes: 75,
            dev_read_bytes: 340 * 1024,
            dev_write_bytes: 300 * 1024,
            intent_reads: 8,
            intent_writes: 4,
            intent_bytes: 48 * 1024,
            intent_read_bytes: 32 * 1024,
            intent_write_bytes: 16 * 1024,
            ..Default::default()
        };
        let totals = compute_array_totals(
            &prev_stats,
            &curr_stats,
            1000,
            Some(&curr_rlat),
            Some(&curr_wlat),
        );
        assert_eq!(totals.guest_write_bps, 100 * 1024);
        assert_eq!(totals.dev_write_bps, 300 * 1024);
        assert_eq!(totals.intent_bps, 48 * 1024);
        assert_eq!(totals.write_amp_x100, Some(316));
        assert_eq!(totals.guest_p50_us, curr_rlat.p50_us());
        assert_eq!(totals.dev_p99_us, curr_wlat.p99_us());

        // Zero guest writes -> write_amp_x100 is None.
        let read_only = ArrayStats {
            dev_write_bytes: 4096,
            ..Default::default()
        };
        let ro_totals = compute_array_totals(&prev_stats, &read_only, 1000, None, None);
        assert_eq!(ro_totals.write_amp_x100, None);

        // Direct write_amp_x100 helper checks (including u32::MAX saturation).
        assert_eq!(write_amp_x100(0, 4096, 4096), None);
        assert_eq!(write_amp_x100(100, 300, 16), Some(316));
        assert_eq!(write_amp_x100(1, u64::MAX, u64::MAX), Some(u32::MAX));
    }

    #[test]
    fn rate_window_handles_pause_gaps_zero_dt_and_eviction() {
        let mib = 1024 * 1024u64;
        let mut rw = RateWindow::with_start(0, 0);

        // Steady 100 MiB/s for 3 seconds.
        rw.observe(100 * mib, 1000);
        rw.observe(200 * mib, 2000);
        rw.observe(300 * mib, 3000);
        let r = rw.compute(500 * mib);
        assert_eq!(r.bytes_per_sec, 100 * mib);
        assert_eq!(r.eta_ms, Some(5000));

        // Zero-dt duplicate ticks must not corrupt or drop bytes.
        rw.observe(300 * mib, 3000);
        rw.observe(320 * mib, 3000); // same timestamp: deferred to next positive dt
        assert_eq!(rw.sample_count(), 3);
        rw.observe(400 * mib, 4000);
        let r = rw.compute(400 * mib);
        assert_eq!(r.bytes_per_sec, 100 * mib);
        assert_eq!(r.eta_ms, Some(4000));

        // Pause for 1 FULL HOUR (3_600_000 ms).
        rw.observe_with_pause(400 * mib, 4500, true);
        assert!(rw.is_paused());
        assert_eq!(
            rw.compute(400 * mib),
            WindowedRate {
                bytes_per_sec: 0,
                eta_ms: None,
            }
        );
        rw.observe_with_pause(400 * mib, 1_800_000, true);
        rw.observe_with_pause(400 * mib, 3_604_000, true);

        // Resume at t = 3_604_000 ms: active rate immediately restored without
        // charging the 1-hour pause gap!
        rw.observe_with_pause(400 * mib, 3_604_000, false);
        assert!(!rw.is_paused());
        let after_resume = rw.compute(400 * mib);
        assert_eq!(after_resume.bytes_per_sec, 100 * mib);
        assert_eq!(after_resume.eta_ms, Some(4000));

        // Continue at 100 MiB/s after resume.
        rw.observe_with_pause(500 * mib, 3_605_000, false);
        let after_tick = rw.compute(300 * mib);
        assert_eq!(after_tick.bytes_per_sec, 100 * mib);
        assert_eq!(after_tick.eta_ms, Some(3000));

        // Push 8 samples at 200 MiB/s -> old 100 MiB/s samples completely evicted.
        let mut cursor = 500 * mib;
        let mut t = 3_605_000u64;
        for _ in 0..RateWindow::WINDOW {
            cursor += 200 * mib;
            t += 1000;
            rw.observe(cursor, t);
        }
        assert_eq!(rw.sample_count(), RateWindow::WINDOW);
        let fast = rw.compute(400 * mib);
        assert_eq!(fast.bytes_per_sec, 200 * mib);
        assert_eq!(fast.eta_ms, Some(2000));
        assert_eq!(rw.compute(0).eta_ms, Some(0));
    }

    #[test]
    fn json_roundtrip_all_telemetry_types() {
        let mut dev_hist = DevIoClassHist::default();
        dev_hist.record_read_us(IoClass::Data, 420);
        dev_hist.record_write_us(IoClass::Parity, 1250);
        dev_hist.record_flush_us(IoClass::Intent, 300);
        dev_hist.record_write_us(IoClass::Config, 800);

        let snap = DiskOsSnapshot {
            lat: dev_hist,
            last_error_age_ms: Some(123),
        };
        assert_eq!(snap.class_read_lat(IoClass::Data).count, 1);
        assert_eq!(snap.class_write_lat(IoClass::Parity).count, 1);
        assert_eq!(snap.class_flush_lat(IoClass::Intent).count, 1);
        assert_eq!(snap.class_write_lat(IoClass::Config).count, 1);
        assert_eq!(snap.last_error_age_ms, Some(123));

        let j = serde_json::to_string(&snap).unwrap();
        assert_eq!(serde_json::from_str::<DiskOsSnapshot>(&j).unwrap(), snap);

        let snap_no_err = DiskOsSnapshot {
            lat: dev_hist,
            last_error_age_ms: None,
        };
        let j_no_err = serde_json::to_string(&snap_no_err).unwrap();
        assert!(!j_no_err.contains("last_error_age_ms"));
        assert_eq!(
            serde_json::from_str::<DiskOsSnapshot>(&j_no_err).unwrap(),
            snap_no_err
        );

        let curr_metrics = DiskMetrics {
            dev_reads: 10,
            dev_read_bytes: 40_960,
            dev_writes: 20,
            dev_write_bytes: 81_920,
            intent_writes: 4,
            intent_bytes: 16_384,
            ..Default::default()
        };
        let os_rates = compute_disk_os_rates(
            &DiskMetrics::default(),
            &curr_metrics,
            &DevIoClassHist::default(),
            &dev_hist,
            500,
        );
        assert_eq!(os_rates.io.read_iops, 20);
        assert_eq!(os_rates.io.write_iops, 40);
        assert_eq!(os_rates.io.read_bps, 81_920);
        assert_eq!(os_rates.io.write_bps, 163_840);
        assert!(os_rates.io.read_p50_us.is_some());
        assert!(os_rates.io.write_p99_us.is_some());
        assert_eq!(os_rates.intent_writes_per_sec, 8);
        assert_eq!(os_rates.intent_bps, 32_768);
        assert!(os_rates.intent_p99_us.is_some());

        let rj = serde_json::to_string(&os_rates).unwrap();
        assert_eq!(serde_json::from_str::<DiskOsRates>(&rj).unwrap(), os_rates);

        let zero_rates = compute_disk_os_rates(
            &DiskMetrics::default(),
            &curr_metrics,
            &DevIoClassHist::default(),
            &dev_hist,
            0,
        );
        assert_eq!(zero_rates.io.read_iops, 0);
        assert_eq!(zero_rates.intent_writes_per_sec, 0);
        assert_eq!(zero_rates.intent_bps, 0);

        let totals = compute_array_totals(
            &ArrayStats::default(),
            &ArrayStats {
                guest_write_bytes: 4096,
                dev_write_bytes: 8192,
                ..Default::default()
            },
            1000,
            None,
            None,
        );
        let tj = serde_json::to_string(&totals).unwrap();
        assert_eq!(
            serde_json::from_str::<ArrayLiveTotals>(&tj).unwrap(),
            totals
        );
    }

    #[test]
    fn prop_latency_hist_invariants_and_monotonic_quantiles() {
        let generator = (
            bolero::produce::<Vec<u64>>()
                .with()
                .len(0usize..64)
                .values(0u64..20_000_000),
            bolero::produce::<Vec<u64>>()
                .with()
                .len(0usize..64)
                .values(0u64..20_000_000),
            0u64..=1000,
            0u64..=1000,
        );
        bolero::check!(name = "prop_latency_hist_invariants_and_monotonic_quantiles")
            .with_generator(generator)
            .with_iterations(256)
            .for_each(|(a, b, q1, q2)| {
                let (q1, q2) = (*q1, *q2);
                let mut h1 = LatencyHist::default();
                for &us in a {
                    h1.record_us(us);
                }
                let mut h2 = h1;
                for &us in b {
                    h2.record_us(us);
                }

                // Sum of buckets always equals count.
                assert_eq!(h1.buckets.iter().sum::<u64>(), h1.count);
                assert_eq!(h2.buckets.iter().sum::<u64>(), h2.count);

                // Delta recovery: h2.saturating_sub(&h1) matches recording `b` alone on buckets/count/sum.
                let mut hb = LatencyHist::default();
                for &us in b {
                    hb.record_us(us);
                }
                let delta = h2.saturating_sub(&h1);
                assert_eq!(delta.buckets, hb.buckets);
                assert_eq!(delta.count, hb.count);
                assert_eq!(delta.sum_us, hb.sum_us);
                assert!(delta.max_us <= h2.max_us);

                // Merge commutativity & equivalence to combined recording.
                let merged_ab = h1.merge(&hb);
                let merged_ba = hb.merge(&h1);
                assert_eq!(merged_ab, h2);
                assert_eq!(merged_ba, h2);

                // Quantile monotonicity & upper bound.
                let (lo_q, hi_q) = if q1 <= q2 { (q1, q2) } else { (q2, q1) };
                match (h2.quantile_us(lo_q, 1000), h2.quantile_us(hi_q, 1000)) {
                    (None, None) => assert!(h2.is_empty()),
                    (Some(v_lo), Some(v_hi)) => {
                        assert!(v_lo <= v_hi, "quantile non-monotonic: {v_lo} > {v_hi}");
                        assert!(v_hi <= h2.max_us, "quantile {v_hi} > max_us {}", h2.max_us);
                    }
                    _ => panic!("inconsistent quantile presence"),
                }
                if !h2.is_empty() {
                    assert!(h2.p50_us().unwrap() <= h2.p99_us().unwrap());
                }
            });
    }

    #[test]
    fn prop_rate_window_monotonic_eta_and_pause_invariance() {
        let generator = (
            bolero::produce::<Vec<(u64, u64)>>()
                .with()
                .len(1usize..20)
                .values((1u64..10_000_000, 1u64..5_000)),
            1u64..10_000_000,
            0u64..1_000_000_000,
            0u64..1_000_000_000,
        );
        bolero::check!(name = "prop_rate_window_monotonic_eta_and_pause_invariance")
            .with_generator(generator)
            .with_iterations(256)
            .for_each(|(deltas, pause_gap_ms, rem1, rem2)| {
                let (pause_gap_ms, rem1, rem2) = (*pause_gap_ms, *rem1, *rem2);
                let mut clean = RateWindow::with_start(0, 0);
                let mut with_pause = RateWindow::with_start(0, 0);
                let split = deltas.len() / 2;

                let mut bytes = 0u64;
                let mut t_clean = 0u64;
                let mut t_paused = 0u64;

                for (i, &(db, dt)) in deltas.iter().enumerate() {
                    if i == split {
                        with_pause.pause();
                        t_paused = t_paused.saturating_add(pause_gap_ms);
                        with_pause.observe(bytes, t_paused); // ignored while paused
                        with_pause.resume(bytes, t_paused);
                    }
                    bytes = bytes.saturating_add(db);
                    t_clean = t_clean.saturating_add(dt);
                    t_paused = t_paused.saturating_add(dt);
                    clean.observe(bytes, t_clean);
                    with_pause.observe(bytes, t_paused);
                    // Duplicate zero-dt poll must have zero effect.
                    with_pause.observe(bytes, t_paused);
                }

                let (r_lo, r_hi) = if rem1 <= rem2 {
                    (rem1, rem2)
                } else {
                    (rem2, rem1)
                };
                let w_lo = clean.compute(r_lo);
                let w_hi = clean.compute(r_hi);
                let w_paused_lo = with_pause.compute(r_lo);
                let w_paused_hi = with_pause.compute(r_hi);

                // Pause gap must produce the EXACT same rate and ETA as unpaused run.
                assert_eq!(w_lo, w_paused_lo);
                assert_eq!(w_hi, w_paused_hi);

                // ETA must be monotonic in remaining_bytes.
                assert!(w_lo.eta_ms.unwrap() <= w_hi.eta_ms.unwrap());
            });
    }

    #[test]
    fn latency_hist_boundary_quantiles_reset_and_saturation() {
        // Empty histogram and q_den == 0 boundaries.
        let empty = LatencyHist::default();
        assert!(empty.is_empty());
        assert_eq!(empty.quantile_us(0, 1), None);
        assert_eq!(empty.quantile_us(1, 1), None);
        assert_eq!(empty.quantile_us(50, 0), None);
        assert_eq!(empty.p50_us(), None);
        assert_eq!(empty.p99_us(), None);
        assert_eq!(empty.mean_us(), None);

        // Zero-latency samples with q_num in {0, q_den, > q_den} and q_den == 0.
        let mut zeros = LatencyHist::default();
        zeros.record_us(0);
        assert_eq!(zeros.quantile_us(0, 0), None);
        assert_eq!(zeros.quantile_us(0, 100), Some(0));
        assert_eq!(zeros.quantile_us(100, 100), Some(0));
        assert_eq!(zeros.quantile_us(500, 100), Some(0));

        // Single non-zero sample: q_num == 0 -> bucket lo, q_num >= q_den -> max_us.
        let mut single = LatencyHist::default();
        single.record_us(1000);
        assert_eq!(single.quantile_us(50, 0), None);
        assert_eq!(single.quantile_us(u64::MAX, 0), None);
        assert_eq!(single.quantile_us(0, 100), Some(512));
        assert_eq!(single.quantile_us(100, 100), Some(1000));
        assert_eq!(single.quantile_us(u64::MAX, 100), Some(1000));

        // u64::MAX recording & sum/count saturation without overflow panics.
        let mut max_hist = LatencyHist::default();
        max_hist.record_us(u64::MAX);
        assert_eq!(max_hist.buckets[23], 1);
        assert_eq!(max_hist.count, 1);
        assert_eq!(max_hist.sum_us, u64::MAX);
        assert_eq!(max_hist.max_us, u64::MAX);
        max_hist.record_us(u64::MAX);
        assert_eq!(max_hist.buckets[23], 2);
        assert_eq!(max_hist.count, 2);
        assert_eq!(max_hist.sum_us, u64::MAX);
        assert_eq!(max_hist.max_us, u64::MAX);
        assert_eq!(max_hist.quantile_us(0, 100), Some(1u64 << 23));
        let max_p50 = max_hist.p50_us().unwrap();
        let max_p99 = max_hist.p99_us().unwrap();
        assert!((1u64 << 23) <= max_p50 && max_p50 <= max_p99 && max_p99 <= max_hist.max_us);
        assert_eq!(max_hist.quantile_us(100, 100), Some(u64::MAX));

        // Bucket/count/sum saturation via record_us and merge_in_place at u64::MAX.
        let mut sat = LatencyHist {
            buckets: [0; LatencyHist::NUM_BUCKETS],
            count: u64::MAX,
            sum_us: u64::MAX,
            max_us: 100,
        };
        sat.buckets[0] = u64::MAX;
        sat.record_us(0);
        assert_eq!(sat.buckets[0], u64::MAX);
        assert_eq!(sat.count, u64::MAX);
        assert_eq!(sat.sum_us, u64::MAX);
        sat.merge_in_place(&max_hist);
        assert_eq!(sat.buckets[0], u64::MAX);
        assert_eq!(sat.buckets[23], 2);
        assert_eq!(sat.count, u64::MAX);
        assert_eq!(sat.sum_us, u64::MAX);
        assert_eq!(sat.max_us, u64::MAX);

        // Counter reset: full reset (curr empty, earlier non-empty) saturates to empty.
        let mut earlier = LatencyHist::default();
        for _ in 0..5 {
            earlier.record_us(64);
        }
        earlier.record_us(5000);
        let full_reset = LatencyHist::default().saturating_sub(&earlier);
        assert_eq!(full_reset, LatencyHist::default());

        // Partial counter reset (some buckets smaller, some larger) saturates cleanly.
        let mut partial_curr = LatencyHist::default();
        partial_curr.record_us(64);
        partial_curr.record_us(1500);
        partial_curr.record_us(1600);
        let partial_delta = partial_curr.saturating_sub(&earlier);
        assert_eq!(partial_delta.buckets[LatencyHist::bucket_index(64)], 0);
        assert_eq!(partial_delta.buckets[LatencyHist::bucket_index(1500)], 2);
        assert_eq!(partial_delta.count, 2);
        assert!(partial_delta.max_us <= partial_curr.max_us);
        assert!(partial_delta.max_us <= partial_delta.sum_us);

        // Single-sample delta recovers exact sample as max_us; multi-sample delta
        // with unchanged max_us uses bounded bucket-upper / sum_us fallback.
        let mut plus_one = earlier;
        plus_one.record_us(200);
        let d1 = plus_one.saturating_sub(&earlier);
        assert_eq!(d1.count, 1);
        assert_eq!(d1.sum_us, 200);
        assert_eq!(d1.max_us, 200);

        let mut plus_two = plus_one;
        plus_two.record_us(300);
        let d2 = plus_two.saturating_sub(&earlier);
        assert_eq!(d2.count, 2);
        assert_eq!(d2.sum_us, 500);
        assert!(d2.max_us <= 500 && d2.max_us <= plus_two.max_us);
    }

    #[test]
    fn rate_window_and_rate_per_sec_boundaries() {
        // rate_per_sec boundaries: dt_ms == 0, delta == 0, u64::MAX saturation & truncation.
        assert_eq!(rate_per_sec(0, 0), 0);
        assert_eq!(rate_per_sec(1_000, 0), 0);
        assert_eq!(rate_per_sec(u64::MAX, 0), 0);
        assert_eq!(rate_per_sec(0, 1), 0);
        assert_eq!(rate_per_sec(0, u64::MAX), 0);
        assert_eq!(rate_per_sec(u64::MAX, 1), u64::MAX);
        assert_eq!(rate_per_sec(u64::MAX, 999), u64::MAX);
        assert_eq!(rate_per_sec(u64::MAX, 1_000), u64::MAX);
        assert_eq!(rate_per_sec(u64::MAX, u64::MAX), 1_000);
        assert_eq!(rate_per_sec(1, 1_001), 0);

        // Empty / unanchored RateWindow and zero-progress / backward-time observations.
        let mut rw = RateWindow::new();
        assert_eq!(rw.sample_count(), 0);
        assert_eq!(
            rw.compute(0),
            WindowedRate {
                bytes_per_sec: 0,
                eta_ms: None
            }
        );
        assert_eq!(
            rw.compute(1_024),
            WindowedRate {
                bytes_per_sec: 0,
                eta_ms: None
            }
        );

        // First observe sets anchor only.
        rw.observe(500, 1_000);
        assert_eq!(rw.sample_count(), 0);
        assert_eq!(rw.compute(100).eta_ms, None);

        // Equal or backward elapsed_ms must be ignored.
        rw.observe(600, 1_000);
        rw.observe(700, 500);
        assert_eq!(rw.sample_count(), 0);

        // Positive dt with zero byte progress -> bps == 0, eta_ms == Some(0) for 0 remaining, None otherwise.
        rw.observe(500, 2_000);
        assert_eq!(rw.sample_count(), 1);
        assert_eq!(
            rw.compute(0),
            WindowedRate {
                bytes_per_sec: 0,
                eta_ms: Some(0)
            }
        );
        assert_eq!(
            rw.compute(100),
            WindowedRate {
                bytes_per_sec: 0,
                eta_ms: None
            }
        );

        // Window len transitions across len in {1, 8, 9} (exact ring eviction at 9).
        let mut ring = RateWindow::with_start(0, 0);
        let mut cursor = 0u64;
        let mut t = 0u64;

        // len == 1: 1_000 B/s.
        cursor += 1_000;
        t += 1_000;
        ring.observe(cursor, t);
        assert_eq!(ring.sample_count(), 1);
        assert_eq!(
            ring.compute(500),
            WindowedRate {
                bytes_per_sec: 1_000,
                eta_ms: Some(500)
            }
        );

        // Fill up to len == 8 (RateWindow::WINDOW).
        for _ in 1..RateWindow::WINDOW {
            cursor += 1_000;
            t += 1_000;
            ring.observe(cursor, t);
        }
        assert_eq!(ring.sample_count(), 8);
        assert_eq!(
            ring.compute(8_000),
            WindowedRate {
                bytes_per_sec: 1_000,
                eta_ms: Some(8_000)
            }
        );

        // 9th sample evicts slot 0: 7 * 1_000 + 9_000 = 16_000 bytes over 8_000 ms => 2_000 B/s.
        cursor += 9_000;
        t += 1_000;
        ring.observe(cursor, t);
        assert_eq!(ring.sample_count(), 8);
        assert_eq!(
            ring.compute(4_000),
            WindowedRate {
                bytes_per_sec: 2_000,
                eta_ms: Some(2_000)
            }
        );

        // Cursor reset (`cursor_bytes < prev_bytes` with positive dt) clears stale samples and re-anchors.
        t += 1_000;
        ring.observe(100, t);
        assert_eq!(ring.sample_count(), 0);
        assert_eq!(
            ring.compute(1_000),
            WindowedRate {
                bytes_per_sec: 0,
                eta_ms: None
            }
        );
        t += 1_000;
        ring.observe(600, t);
        assert_eq!(ring.sample_count(), 1);
        assert_eq!(
            ring.compute(1_000),
            WindowedRate {
                bytes_per_sec: 500,
                eta_ms: Some(2_000)
            }
        );

        // u64::MAX saturation in RateWindow bps and ETA (plus zero-dt record_delta ignored).
        let mut extreme_bps = RateWindow::new();
        extreme_bps.record_delta(u64::MAX, 0);
        assert_eq!(extreme_bps.sample_count(), 0);
        extreme_bps.record_delta(u64::MAX, 1);
        assert_eq!(extreme_bps.sample_count(), 1);
        let fast = extreme_bps.compute(0);
        assert_eq!(fast.bytes_per_sec, u64::MAX);
        assert_eq!(fast.eta_ms, Some(0));

        let mut extreme_eta = RateWindow::new();
        extreme_eta.record_delta(1, u64::MAX);
        let slow = extreme_eta.compute(u64::MAX);
        assert_eq!(slow.bytes_per_sec, 0);
        assert_eq!(slow.eta_ms, Some(u64::MAX));

        assert_eq!(RateWindow::default(), RateWindow::new());
    }

    #[test]
    fn io_class_names_and_class_and_dev_hist_algebra_and_guest_rates() {
        assert_eq!(IoClass::Data.index(), 0);
        assert_eq!(IoClass::Parity.index(), 1);
        assert_eq!(IoClass::Intent.index(), 2);
        assert_eq!(IoClass::Config.index(), 3);
        assert_eq!(IoClass::Data.name(), "data");
        assert_eq!(IoClass::Parity.name(), "parity");
        assert_eq!(IoClass::Intent.name(), "intent");
        assert_eq!(IoClass::Config.name(), "config");

        // ClassLatencyHists::merge / saturating_sub / combined
        let mut earlier_cls = ClassLatencyHists::default();
        earlier_cls.read.record_us(100);
        earlier_cls.write.record_us(200);
        earlier_cls.flush.record_us(300);

        let mut delta_cls = ClassLatencyHists::default();
        delta_cls.read.record_us(500);
        delta_cls.write.record_us(700);
        delta_cls.flush.record_us(900);

        let merged_cls = earlier_cls.merge(&delta_cls);
        assert_eq!(merged_cls.read.count, 2);
        assert_eq!(merged_cls.write.count, 2);
        assert_eq!(merged_cls.flush.count, 2);
        assert_eq!(merged_cls.combined().count, 6);
        assert_eq!(merged_cls.combined().sum_us, 2_700);

        let diff_cls = merged_cls.saturating_sub(&earlier_cls);
        assert_eq!(diff_cls.read.count, 1);
        assert_eq!(diff_cls.read.sum_us, 500);
        assert_eq!(diff_cls.write.count, 1);
        assert_eq!(diff_cls.write.sum_us, 700);
        assert_eq!(diff_cls.flush.count, 1);
        assert_eq!(diff_cls.flush.sum_us, 900);

        // DevIoClassHist::merge / saturating_sub / dev_combined_hist
        let mut dev_a = DevIoClassHist::default();
        dev_a.record_read_us(IoClass::Data, 100);
        dev_a.record_write_us(IoClass::Parity, 250);
        dev_a.record_flush_us(IoClass::Intent, 400);
        dev_a.record_write_us(IoClass::Config, 600);

        let mut dev_b = DevIoClassHist::default();
        dev_b.record_read_us(IoClass::Parity, 150);
        dev_b.record_write_us(IoClass::Data, 350);
        dev_b.record_read_us(IoClass::Intent, 450);
        dev_b.record_flush_us(IoClass::Config, 700);

        let dev_merged = dev_a.merge(&dev_b);
        assert_eq!(dev_merged.class(IoClass::Data).read.count, 1);
        assert_eq!(dev_merged.class(IoClass::Parity).write.count, 1);
        assert_eq!(dev_merged.class(IoClass::Intent).combined().count, 2);
        assert_eq!(dev_merged.class(IoClass::Config).combined().count, 2);
        assert_eq!(dev_merged.data.read.count, 1);
        assert_eq!(dev_merged.data.write.count, 1);
        assert_eq!(dev_merged.parity.read.count, 1);
        assert_eq!(dev_merged.parity.write.count, 1);
        assert_eq!(dev_merged.intent.combined().count, 2);
        assert_eq!(dev_merged.config.combined().count, 2);
        assert_eq!(dev_merged.dev_read_hist().count, 2);
        assert_eq!(dev_merged.dev_write_hist().count, 2);
        assert_eq!(dev_merged.dev_combined_hist().count, 4);
        assert_eq!(dev_merged.dev_combined_hist().sum_us, 850);

        let dev_diff = dev_merged.saturating_sub(&dev_a);
        assert_eq!(dev_diff.data.write.sum_us, 350);
        assert_eq!(dev_diff.parity.read.sum_us, 150);
        assert_eq!(dev_diff.intent.read.sum_us, 450);
        assert_eq!(dev_diff.config.flush.sum_us, 700);
        assert_eq!(dev_diff.data.read.count, 0);

        // compute_guest_rates computes guest IOPS/BPS/quantiles and handles dt_ms == 0.
        let prev_m = DiskMetrics {
            guest_reads: 10,
            guest_writes: 20,
            guest_read_bytes: 40_960,
            guest_write_bytes: 81_920,
            ..Default::default()
        };
        let curr_m = DiskMetrics {
            guest_reads: 35,
            guest_writes: 60,
            guest_read_bytes: 143_360,
            guest_write_bytes: 245_760,
            ..Default::default()
        };
        let mut rlat = LatencyHist::default();
        let mut wlat = LatencyHist::default();
        rlat.record_us(200);
        wlat.record_us(800);
        let guest = compute_guest_rates(
            &prev_m,
            &curr_m,
            &LatencyHist::default(),
            &rlat,
            &LatencyHist::default(),
            &wlat,
            500,
        );
        assert_eq!(guest.read_iops, 50);
        assert_eq!(guest.write_iops, 80);
        assert_eq!(guest.read_bps, 204_800);
        assert_eq!(guest.write_bps, 327_680);
        assert!(guest.read_p50_us.is_some());
        assert!(guest.write_p99_us.is_some());
    }
}
