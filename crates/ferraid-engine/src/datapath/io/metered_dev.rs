//! Lock-free OS wall-clock latency instrumentation at the `BlockDev` and ublk
//! boundaries.
//!
//! `ferraid-core` remains strictly clock-free for deterministic simulation; all
//! `Instant::now()` latency measurements attach here in `ferraid-engine`:
//! - [`MeteredUringDev`] wraps [`UringDev`] with a shared
//!   `Arc<AtomicDiskTelemetry>` and an [`IoClass`] tag so Data, Parity, Intent,
//!   and Config IO on the same physical disk share one lock-free telemetry
//!   record without `dyn Trait` and without copying a full histogram struct on
//!   every IOP (each IOP updates one 8-byte bucket plus count/sum/max via
//!   `Relaxed` atomics).
//! - [`AtomicDiskTelemetry`] and [`GuestVdevTelemetry`] are `Send + Sync`,
//!   allowing `ferraid-obs` to snapshot OS and guest histograms directly from
//!   its own thread without blocking or interrupting `ferraid-coord`.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use anyhow::Result;
use ferraid_core::blockdev::{AlignedBuf, BlockDev, DevResult};
use ferraid_proto::telemetry::{ClassLatencyHists, DevIoClassHist, IoClass, LatencyHist};

use crate::datapath::io::uring_dev::UringDev;

/// Sentinel value stored in [`AtomicDiskTelemetry::last_error_ms`] when no IO
/// error has been observed on this physical disk yet.
const NO_ERROR_MS: u64 = u64::MAX;

/// Lock-free 24-bucket log2-microsecond latency histogram (`Send + Sync`, zero
/// locks).
pub struct AtomicLatencyHist {
    buckets: [AtomicU64; LatencyHist::NUM_BUCKETS],
    count: AtomicU64,
    sum_us: AtomicU64,
    max_us: AtomicU64,
}

impl Default for AtomicLatencyHist {
    fn default() -> Self {
        Self::new()
    }
}

impl std::fmt::Debug for AtomicLatencyHist {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AtomicLatencyHist")
            .field("snapshot", &self.snapshot())
            .finish()
    }
}

impl AtomicLatencyHist {
    /// Construct an empty lock-free latency histogram.
    pub const fn new() -> Self {
        Self {
            buckets: [const { AtomicU64::new(0) }; LatencyHist::NUM_BUCKETS],
            count: AtomicU64::new(0),
            sum_us: AtomicU64::new(0),
            max_us: AtomicU64::new(0),
        }
    }

    /// Record one latency observation in microseconds using `Relaxed` atomics
    /// (touches only 1 bucket slot + count/sum/max).
    #[inline]
    pub fn record_us(&self, us: u64) {
        let idx = LatencyHist::bucket_index(us);
        self.buckets[idx].fetch_add(1, Ordering::Relaxed);
        self.count.fetch_add(1, Ordering::Relaxed);
        self.sum_us.fetch_add(us, Ordering::Relaxed);
        self.max_us.fetch_max(us, Ordering::Relaxed);
    }

    /// Capture a consistent [`LatencyHist`] value snapshot.
    ///
    /// Computes `count` directly from the loaded bucket counts so the
    /// `buckets.iter().sum() == count` invariant holds even under concurrent
    /// lock-free recording.
    pub fn snapshot(&self) -> LatencyHist {
        let mut buckets = [0u64; LatencyHist::NUM_BUCKETS];
        let mut count = 0u64;
        for (dst, src) in buckets.iter_mut().zip(self.buckets.iter()) {
            let v = src.load(Ordering::Relaxed);
            *dst = v;
            count = count.saturating_add(v);
        }
        let sum_us = self.sum_us.load(Ordering::Relaxed);
        let max_us = self.max_us.load(Ordering::Relaxed);
        let _raw_count = self.count.load(Ordering::Relaxed);
        LatencyHist {
            buckets,
            count,
            sum_us,
            max_us,
        }
    }
}

/// Lock-free read, write, and flush [`AtomicLatencyHist`]s for one [`IoClass`].
#[derive(Debug, Default)]
pub struct AtomicIoClassHist {
    pub read: AtomicLatencyHist,
    pub write: AtomicLatencyHist,
    pub flush: AtomicLatencyHist,
}

impl AtomicIoClassHist {
    pub const fn new() -> Self {
        Self {
            read: AtomicLatencyHist::new(),
            write: AtomicLatencyHist::new(),
            flush: AtomicLatencyHist::new(),
        }
    }

    /// Capture a point-in-time [`ClassLatencyHists`] snapshot.
    pub fn snapshot(&self) -> ClassLatencyHists {
        ClassLatencyHists {
            read: self.read.snapshot(),
            write: self.write.snapshot(),
            flush: self.flush.snapshot(),
        }
    }
}

/// Point-in-time value snapshot of one physical disk's [`AtomicDiskTelemetry`],
/// consumed by `ferraid-obs` to compute rolling rates and build `DiskOsSnapshot`.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct DevOsSnapshot {
    pub hists: DevIoClassHist,
    pub last_error_age_ms: Option<u64>,
}

impl DevOsSnapshot {
    /// Cumulative histogram for `(class, write)` (`false` = read, `true` = write).
    #[inline]
    pub const fn hist(&self, class: IoClass, write: bool) -> LatencyHist {
        let c = self.hists.class(class);
        if write { c.write } else { c.read }
    }

    /// Cumulative flush histogram for `class`.
    #[inline]
    pub const fn flush_hist(&self, class: IoClass) -> LatencyHist {
        self.hists.class(class).flush
    }
}

/// Lock-free per-physical-disk OS-layer telemetry shared between
/// [`MeteredUringDev`] handles (Data, Parity, Intent, Config on `ferraid-coord`)
/// and cross-thread readers (`ferraid-obs`).
#[derive(Debug)]
pub struct AtomicDiskTelemetry {
    classes: [AtomicIoClassHist; 4],
    started_at: Instant,
    /// Milliseconds elapsed since `started_at` at the most recent IO error, or
    /// [`NO_ERROR_MS`] (`u64::MAX`) when no error has occurred.
    last_error_ms: AtomicU64,
}

impl Default for AtomicDiskTelemetry {
    fn default() -> Self {
        Self::new(Instant::now())
    }
}

impl AtomicDiskTelemetry {
    /// Construct an empty telemetry block anchored to the array's shared
    /// `started_at` clock epoch.
    pub fn new(started_at: Instant) -> Self {
        Self {
            classes: [const { AtomicIoClassHist::new() }; 4],
            started_at,
            last_error_ms: AtomicU64::new(NO_ERROR_MS),
        }
    }

    /// Reference epoch used for [`Self::last_error_age_ms`].
    #[inline]
    pub fn started_at(&self) -> Instant {
        self.started_at
    }

    /// Access the atomic histograms for `class`.
    #[inline]
    pub fn class(&self, class: IoClass) -> &AtomicIoClassHist {
        &self.classes[class.index()]
    }

    /// Record a read completion duration (microseconds) under `class`.
    #[inline]
    pub fn record_read_us(&self, class: IoClass, us: u64) {
        self.classes[class.index()].read.record_us(us);
    }

    /// Record a write completion duration (microseconds) under `class`.
    #[inline]
    pub fn record_write_us(&self, class: IoClass, us: u64) {
        self.classes[class.index()].write.record_us(us);
    }

    /// Record a flush completion duration (microseconds) under `class`.
    #[inline]
    pub fn record_flush_us(&self, class: IoClass, us: u64) {
        self.classes[class.index()].flush.record_us(us);
    }

    /// Record the timestamp of an IO error relative to `started_at`.
    #[inline]
    pub fn record_error(&self, now: Instant) {
        let ms = now
            .saturating_duration_since(self.started_at)
            .as_millis()
            .min((NO_ERROR_MS - 1) as u128) as u64;
        self.last_error_ms.store(ms, Ordering::Relaxed);
    }

    /// Milliseconds elapsed between the most recent error and `now`, or `None`
    /// if no error has been recorded on this disk.
    #[inline]
    pub fn last_error_age_ms(&self, now: Instant) -> Option<u64> {
        let err_ms = self.last_error_ms.load(Ordering::Relaxed);
        if err_ms == NO_ERROR_MS {
            return None;
        }
        let now_ms = now
            .saturating_duration_since(self.started_at)
            .as_millis()
            .min((NO_ERROR_MS - 1) as u128) as u64;
        Some(now_ms.saturating_sub(err_ms))
    }

    /// Snapshot all four [`IoClass`] histogram triples lock-free.
    pub fn hists_snapshot(&self) -> DevIoClassHist {
        DevIoClassHist {
            data: self.classes[IoClass::Data.index()].snapshot(),
            parity: self.classes[IoClass::Parity.index()].snapshot(),
            intent: self.classes[IoClass::Intent.index()].snapshot(),
            config: self.classes[IoClass::Config.index()].snapshot(),
        }
    }

    /// Capture a complete lock-free [`DevOsSnapshot`] at wall-clock `now`.
    pub fn snapshot(&self, now: Instant) -> DevOsSnapshot {
        DevOsSnapshot {
            hists: self.hists_snapshot(),
            last_error_age_ms: self.last_error_age_ms(now),
        }
    }
}

/// Monomorphized [`BlockDev`] wrapper around [`UringDev`] that times every
/// `read_at`, `write_at`, and `flush` with [`Instant::now()`] into a shared
/// `Arc<AtomicDiskTelemetry>` tagged by [`IoClass`].
#[derive(Clone)]
pub struct MeteredUringDev {
    inner: UringDev,
    telemetry: Arc<AtomicDiskTelemetry>,
    class: IoClass,
}

impl MeteredUringDev {
    /// Wrap `inner` with a fresh [`AtomicDiskTelemetry`] anchored to now and
    /// tagged with `class`.
    pub fn new(inner: UringDev, class: IoClass) -> Self {
        Self {
            inner,
            telemetry: Arc::new(AtomicDiskTelemetry::new(Instant::now())),
            class,
        }
    }

    /// Wrap `inner` sharing an existing `Arc<AtomicDiskTelemetry>` tagged with
    /// `class`.
    pub fn with_telemetry(
        inner: UringDev,
        telemetry: Arc<AtomicDiskTelemetry>,
        class: IoClass,
    ) -> Self {
        Self {
            inner,
            telemetry,
            class,
        }
    }

    /// Clone this handle tagged with another [`IoClass`] (`Data`, `Parity`,
    /// `Intent`, `Config`) while sharing the exact same
    /// `Arc<AtomicDiskTelemetry>`.
    pub fn with_class(&self, class: IoClass) -> Self {
        Self {
            inner: self.inner.clone(),
            telemetry: Arc::clone(&self.telemetry),
            class,
        }
    }

    /// Access the shared atomic OS telemetry block.
    pub fn telemetry(&self) -> &Arc<AtomicDiskTelemetry> {
        &self.telemetry
    }

    /// Capture a point-in-time snapshot of this device's OS telemetry.
    pub fn telemetry_snapshot(&self, now: Instant) -> DevOsSnapshot {
        self.telemetry.snapshot(now)
    }

    /// Logical IO class tag on this handle.
    pub const fn class(&self) -> IoClass {
        self.class
    }

    /// Underlying [`UringDev`].
    pub fn inner(&self) -> &UringDev {
        &self.inner
    }

    /// Forward `UringDev::try_lock_exclusive`.
    pub fn try_lock_exclusive(&self, label: &str) -> Result<()> {
        self.inner.try_lock_exclusive(label)
    }

    /// Forward `UringDev::dev_inode`.
    pub fn dev_inode(&self) -> Option<(u64, u64)> {
        self.inner.dev_inode()
    }
}

impl BlockDev for MeteredUringDev {
    fn len_bytes(&self) -> u64 {
        self.inner.len_bytes()
    }

    fn io_align(&self) -> u32 {
        self.inner.io_align()
    }

    async fn read_at(&self, off: u64, buf: &mut AlignedBuf) -> DevResult<()> {
        let t0 = Instant::now();
        let res = self.inner.read_at(off, buf).await;
        let now = Instant::now();
        let us = now.saturating_duration_since(t0).as_micros() as u64;
        self.telemetry.record_read_us(self.class, us);
        if res.is_err() {
            self.telemetry.record_error(now);
        }
        res
    }

    async fn write_at(&self, off: u64, buf: &AlignedBuf) -> DevResult<()> {
        let t0 = Instant::now();
        let res = self.inner.write_at(off, buf).await;
        let now = Instant::now();
        let us = now.saturating_duration_since(t0).as_micros() as u64;
        self.telemetry.record_write_us(self.class, us);
        if res.is_err() {
            self.telemetry.record_error(now);
        }
        res
    }

    async fn flush(&self) -> DevResult<()> {
        let t0 = Instant::now();
        let res = self.inner.flush().await;
        let now = Instant::now();
        let us = now.saturating_duration_since(t0).as_micros() as u64;
        self.telemetry.record_flush_us(self.class, us);
        if res.is_err() {
            self.telemetry.record_error(now);
        }
        res
    }
}

/// Lock-free per-vdev guest request latency histograms shared between a ublk
/// queue thread (writer) and `ferraid-obs` (reader).
#[derive(Debug, Default)]
pub struct GuestVdevTelemetry {
    pub read: AtomicLatencyHist,
    pub write: AtomicLatencyHist,
    pub flush: AtomicLatencyHist,
}

impl GuestVdevTelemetry {
    pub const fn new() -> Self {
        Self {
            read: AtomicLatencyHist::new(),
            write: AtomicLatencyHist::new(),
            flush: AtomicLatencyHist::new(),
        }
    }

    /// Snapshot cumulative read latency histogram.
    pub fn read_snapshot(&self) -> LatencyHist {
        self.read.snapshot()
    }

    /// Snapshot cumulative write latency histogram.
    pub fn write_snapshot(&self) -> LatencyHist {
        self.write.snapshot()
    }

    /// Snapshot combined read + write + flush guest latency histogram.
    pub fn combined_snapshot(&self) -> LatencyHist {
        self.read
            .snapshot()
            .merge(&self.write.snapshot())
            .merge(&self.flush.snapshot())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::datapath::coordinator::drive_to_completion;
    use crate::datapath::io::uring_dev::UringReactor;
    use std::rc::Rc;
    use std::sync::atomic::AtomicU64 as StdAtomicU64;

    fn tmp_file(tag: &str, len: u64) -> std::path::PathBuf {
        static N: StdAtomicU64 = StdAtomicU64::new(0);
        let id = N.fetch_add(1, Ordering::Relaxed);
        let p = std::env::temp_dir().join(format!(
            "ferraid_metered_{}_{}_{tag}.img",
            std::process::id(),
            id
        ));
        let f = std::fs::File::create(&p).unwrap();
        f.set_len(len).unwrap();
        p
    }

    #[test]
    fn metered_uring_dev_shares_atomic_telemetry_across_classes_and_records_errors() {
        let path = tmp_file("classes", 65536);
        let reactor = UringReactor::new(32).unwrap();
        let exe = Rc::new(smol::LocalExecutor::new());

        let base = UringDev::open(&path, reactor.clone()).unwrap();
        let data_dev = MeteredUringDev::new(base, IoClass::Data);
        let parity_dev = data_dev.with_class(IoClass::Parity);
        let intent_dev = data_dev.with_class(IoClass::Intent);
        let config_dev = data_dev.with_class(IoClass::Config);

        // All four handles point to the exact same Arc<AtomicDiskTelemetry>.
        assert!(Arc::ptr_eq(data_dev.telemetry(), parity_dev.telemetry()));
        assert!(Arc::ptr_eq(data_dev.telemetry(), intent_dev.telemetry()));
        assert!(Arc::ptr_eq(data_dev.telemetry(), config_dev.telemetry()));

        let snap = drive_to_completion(&exe, &reactor, async move {
            let mut buf = AlignedBuf::new(4096);
            buf.as_mut_slice().fill(0x5A);

            data_dev.write_at(0, &buf).await.unwrap();
            data_dev.read_at(0, &mut buf).await.unwrap();
            parity_dev.write_at(4096, &buf).await.unwrap();
            intent_dev.flush().await.unwrap();
            config_dev.read_at(8192, &mut buf).await.unwrap();

            // Out-of-range read must record an error timestamp as well as latency.
            assert!(data_dev.read_at(65536, &mut buf).await.is_err());

            data_dev.telemetry_snapshot(Instant::now())
        })
        .unwrap();

        let _ = std::fs::remove_file(&path);

        assert_eq!(snap.hist(IoClass::Data, false).count, 2); // 1 ok + 1 err
        assert_eq!(snap.hist(IoClass::Data, true).count, 1);
        assert_eq!(snap.hist(IoClass::Parity, true).count, 1);
        assert_eq!(snap.flush_hist(IoClass::Intent).count, 1);
        assert_eq!(snap.hist(IoClass::Config, false).count, 1);
        assert!(snap.last_error_age_ms.is_some());
    }

    #[test]
    fn atomic_disk_telemetry_lock_free_cross_thread_snapshot() {
        let started_at = Instant::now();
        let telem = Arc::new(AtomicDiskTelemetry::new(started_at));
        assert_eq!(telem.last_error_age_ms(Instant::now()), None);

        let writer = Arc::clone(&telem);
        let th = std::thread::spawn(move || {
            for i in 0..200u64 {
                writer.record_read_us(IoClass::Data, 50 + i);
                writer.record_write_us(IoClass::Parity, 100 + i);
                writer.record_flush_us(IoClass::Intent, 200 + i);
                writer.record_write_us(IoClass::Config, 300 + i);
            }
            writer.record_error(Instant::now());
        });
        th.join().unwrap();

        let snap = telem.snapshot(Instant::now());
        assert_eq!(snap.hist(IoClass::Data, false).count, 200);
        assert_eq!(snap.hist(IoClass::Parity, true).count, 200);
        assert_eq!(snap.flush_hist(IoClass::Intent).count, 200);
        assert_eq!(snap.hist(IoClass::Config, true).count, 200);
        assert!(snap.last_error_age_ms.is_some());
    }

    #[test]
    fn atomic_latency_hist_concurrent_recording_is_exact() {
        let hist = Arc::new(AtomicLatencyHist::new());
        let mut threads = Vec::new();
        for t in 0..4u64 {
            let h = Arc::clone(&hist);
            threads.push(std::thread::spawn(move || {
                for i in 0..250u64 {
                    h.record_us((t + 1) * 100 + i);
                }
            }));
        }
        for th in threads {
            th.join().unwrap();
        }
        let snap = hist.snapshot();
        assert_eq!(snap.count, 1000);
        assert_eq!(snap.buckets.iter().sum::<u64>(), 1000);
        assert_eq!(snap.max_us, 4 * 100 + 249);
        assert!(snap.p50_us().unwrap() <= snap.p99_us().unwrap());
        assert!(snap.p99_us().unwrap() <= snap.max_us);
    }
}
