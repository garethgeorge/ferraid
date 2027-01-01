//! Lock-free OS wall-clock latency instrumentation at the `BlockDev` and ublk
//! boundaries.
//!
//! `ferraid-core` remains strictly clock-free for deterministic simulation; all
//! `Instant::now()` latency measurements attach here in `ferraid-datapath`:
//! - [`MeteredUringDev`] wraps [`UringDev`] with a shared
//!   `Arc<AtomicDiskTelemetry>` and an [`IoClass`] tag so Data, Parity, Intent,
//!   and Config IO on the same physical disk share one lock-free telemetry
//!   record without `dyn Trait` and without copying a full histogram struct on
//!   every IOP (each IOP updates one 8-byte bucket plus sum/max via `Relaxed`
//!   atomics).
//! - [`AtomicDiskTelemetry`] and [`AtomicIoClassHist`] are `Send + Sync`,
//!   allowing `ferraid-obs` / `ferraid-control` to snapshot OS and guest
//!   histograms directly from another thread without blocking or interrupting
//!   `ferraid-coord`.

use std::future::Future;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use ferraid_core::blockdev::{AlignedBuf, BlockDev, DevResult, UnfilledBuf};
use ferraid_proto::telemetry::{
    ClassLatencyHists, DevIoClassHist, DiskOsSnapshot, IoClass, LatencyHist,
};

use crate::io::uring_dev::UringDev;

/// Sentinel value stored in [`AtomicDiskTelemetry::last_error_ms`] when no IO
/// error has been observed on this physical disk yet.
const NO_ERROR_MS: u64 = u64::MAX;

/// Lock-free 24-bucket log2-microsecond latency histogram (`Send + Sync`, zero
/// locks).
pub struct AtomicLatencyHist {
    buckets: [AtomicU64; LatencyHist::NUM_BUCKETS],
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
            sum_us: AtomicU64::new(0),
            max_us: AtomicU64::new(0),
        }
    }

    /// Record one latency observation in microseconds using `Relaxed` atomics
    /// (touches only 1 bucket slot + sum/max).
    #[inline]
    pub fn record_us(&self, us: u64) {
        let idx = LatencyHist::bucket_index(us);
        self.buckets[idx].fetch_add(1, Ordering::Relaxed);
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
        LatencyHist {
            buckets,
            count,
            sum_us,
            max_us,
        }
    }
}

/// Lock-free read, write, and flush [`AtomicLatencyHist`]s for one [`IoClass`]
/// or one guest ublk vdev.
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

    #[inline]
    pub fn record_read_us(&self, us: u64) {
        self.read.record_us(us);
    }

    #[inline]
    pub fn record_write_us(&self, us: u64) {
        self.write.record_us(us);
    }

    #[inline]
    pub fn record_flush_us(&self, us: u64) {
        self.flush.record_us(us);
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

/// Lock-free per-physical-disk OS-layer telemetry shared between
/// [`MeteredUringDev`] handles (Data, Parity, Intent, Config on `ferraid-coord`)
/// and cross-thread readers (`ferraid-control` / `ferraid-obs`).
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

    /// Record a read completion duration (microseconds) under `class`.
    #[inline]
    pub fn record_read_us(&self, class: IoClass, us: u64) {
        self.classes[class.index()].record_read_us(us);
    }

    /// Record a write completion duration (microseconds) under `class`.
    #[inline]
    pub fn record_write_us(&self, class: IoClass, us: u64) {
        self.classes[class.index()].record_write_us(us);
    }

    /// Record a flush completion duration (microseconds) under `class`.
    #[inline]
    pub fn record_flush_us(&self, class: IoClass, us: u64) {
        self.classes[class.index()].record_flush_us(us);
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

    /// Capture a complete lock-free [`DiskOsSnapshot`] at wall-clock `now`.
    pub fn snapshot(&self, now: Instant) -> DiskOsSnapshot {
        DiskOsSnapshot {
            lat: self.hists_snapshot(),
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
    #[cfg(test)]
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
    #[cfg(test)]
    pub fn with_class(&self, class: IoClass) -> Self {
        Self {
            inner: self.inner.clone(),
            telemetry: Arc::clone(&self.telemetry),
            class,
        }
    }

    /// Return a windowed sub-slice `[base, base + len)` sharing the same
    /// underlying open file, reactor, `IoClass`, and `Arc<AtomicDiskTelemetry>`.
    pub fn slice(&self, base: u64, len: u64) -> DevResult<Self> {
        Ok(Self {
            inner: self.inner.slice(base, len)?,
            telemetry: Arc::clone(&self.telemetry),
            class: self.class,
        })
    }

    /// `(st_dev, st_ino)` identity of the underlying open file/device.
    pub fn dev_inode(&self) -> Option<(u64, u64)> {
        self.inner.dev_inode()
    }

    /// Access the shared atomic OS telemetry block.
    pub fn telemetry(&self) -> &Arc<AtomicDiskTelemetry> {
        &self.telemetry
    }

    async fn timed(
        &self,
        record: impl FnOnce(&AtomicIoClassHist, u64),
        fut: impl Future<Output = DevResult<()>>,
    ) -> DevResult<()> {
        let t0 = Instant::now();
        let res = fut.await;
        let now = Instant::now();
        let us = now.saturating_duration_since(t0).as_micros() as u64;
        record(&self.telemetry.classes[self.class.index()], us);
        if res.is_err() {
            self.telemetry.record_error(now);
        }
        res
    }
}

impl BlockDev for MeteredUringDev {
    fn len_bytes(&self) -> u64 {
        self.inner.len_bytes()
    }

    fn io_align(&self) -> u32 {
        self.inner.io_align()
    }

    fn read_at(&self, off: u64, buf: &mut UnfilledBuf) -> impl Future<Output = DevResult<()>> {
        self.timed(
            AtomicIoClassHist::record_read_us,
            self.inner.read_at(off, buf),
        )
    }

    fn write_at(&self, off: u64, buf: &AlignedBuf) -> impl Future<Output = DevResult<()>> {
        self.timed(
            AtomicIoClassHist::record_write_us,
            self.inner.write_at(off, buf),
        )
    }

    fn flush(&self) -> impl Future<Output = DevResult<()>> {
        self.timed(AtomicIoClassHist::record_flush_us, self.inner.flush())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::coordinator::drive_to_completion;
    use crate::io::uring_dev::UringReactor;
    use crate::test_support::temp_disk;
    use std::rc::Rc;

    #[test]
    fn metered_uring_dev_shares_atomic_telemetry_across_classes_and_records_errors() {
        let disk = temp_disk(65536);
        let reactor = UringReactor::new(32).unwrap();
        let exe = Rc::new(smol::LocalExecutor::new());

        let base = UringDev::open(disk.path(), reactor.clone()).unwrap();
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
            let mut rbuf = UnfilledBuf::new(4096);

            data_dev.write_at(0, &buf).await.unwrap();
            data_dev.read_at(0, &mut rbuf).await.unwrap();
            parity_dev.write_at(4096, &buf).await.unwrap();
            intent_dev.flush().await.unwrap();
            config_dev.read_at(8192, &mut rbuf).await.unwrap();

            // Out-of-range read must record an error timestamp as well as latency.
            assert!(data_dev.read_at(65536, &mut rbuf).await.is_err());

            data_dev.telemetry().snapshot(Instant::now())
        })
        .unwrap();

        assert_eq!(snap.class_read_lat(IoClass::Data).count, 2); // 1 ok + 1 err
        assert_eq!(snap.class_write_lat(IoClass::Data).count, 1);
        assert_eq!(snap.class_write_lat(IoClass::Parity).count, 1);
        assert_eq!(snap.class_flush_lat(IoClass::Intent).count, 1);
        assert_eq!(snap.class_read_lat(IoClass::Config).count, 1);
        assert!(snap.last_error_age_ms.is_some());
    }

    #[test]
    fn metered_uring_dev_slice_shares_telemetry_and_offsets_io() {
        let disk = temp_disk(32768);
        let reactor = UringReactor::new(16).unwrap();
        let exe = Rc::new(smol::LocalExecutor::new());

        let base = UringDev::open(disk.path(), reactor.clone()).unwrap();
        let parent = MeteredUringDev::new(base.clone(), IoClass::Data);
        let slice = parent
            .slice(8192, 8192)
            .unwrap()
            .with_class(IoClass::Parity);

        assert!(Arc::ptr_eq(parent.telemetry(), slice.telemetry()));
        assert_eq!(parent.dev_inode(), slice.dev_inode());
        assert_eq!(slice.len_bytes(), 8192);

        let snap = drive_to_completion(&exe, &reactor, async move {
            let mut wbuf = AlignedBuf::new(4096);
            wbuf.as_mut_slice().fill(0x5B);
            slice.write_at(4096, &wbuf).await.unwrap();

            let mut rbuf = ferraid_core::blockdev::MaybeFilled::new_unfilled(4096);
            rbuf.read_from(&base, 12288).await.unwrap();
            assert_eq!(rbuf.as_filled().unwrap().as_slice(), wbuf.as_slice());

            parent.telemetry().snapshot(Instant::now())
        })
        .unwrap();

        assert_eq!(snap.class_write_lat(IoClass::Parity).count, 1);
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
        assert_eq!(snap.class_read_lat(IoClass::Data).count, 200);
        assert_eq!(snap.class_write_lat(IoClass::Parity).count, 200);
        assert_eq!(snap.class_flush_lat(IoClass::Intent).count, 200);
        assert_eq!(snap.class_write_lat(IoClass::Config).count, 200);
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
