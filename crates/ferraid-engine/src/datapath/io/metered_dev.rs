//! OS wall-clock latency instrumentation at the `BlockDev` and ublk boundaries
//! (Design 02 §5.2).
//!
//! `ferraid-common` stays 100% clock-free; all `Instant::now()` latency
//! measurements attach strictly here in `ferraidd`:
//! - [`MeteredUringDev`] wraps [`UringDev`] with a shared
//!   `Rc<Cell<DevOsTelemetry>>` and an [`IoClass`] tag so Data, Parity, Intent,
//!   and Config IO on the same physical disk share one telemetry cell without
//!   any `RefCell` borrow across `.await` and with zero `dyn Trait`.
//! - [`AtomicLatencyHist`] and [`GuestVdevTelemetry`] provide lock-free
//!   histogram recording on ublk queue threads for end-to-end guest IO latency.

use std::cell::Cell;
use std::rc::Rc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use anyhow::Result;
use ferraid_core::blockdev::{AlignedBuf, BlockDev, DevResult};
use ferraid_proto::telemetry::{DevIoClassHist, IoClass, LatencyHist};

use crate::datapath::io::uring_dev::UringDev;

/// Per-physical-disk OS-layer telemetry cell: cumulative [`LatencyHist`]s per
/// `(IoClass, op)` plus the wall-clock [`Instant`] of the most recent IO error.
///
/// `Copy` so it fits inside `Rc<Cell<DevOsTelemetry>>` with zero `RefCell`
/// borrow-across-await hazards.
#[derive(Debug, Default, Clone, Copy)]
pub struct DevOsTelemetry {
    pub hists: DevIoClassHist,
    pub last_error_at: Option<Instant>,
}

impl DevOsTelemetry {
    /// Record a read completion duration (microseconds) under `class`.
    #[inline]
    pub fn record_read_us(&mut self, class: IoClass, us: u64) {
        self.hists.record_read_us(class, us);
    }

    /// Record a write completion duration (microseconds) under `class`.
    #[inline]
    pub fn record_write_us(&mut self, class: IoClass, us: u64) {
        self.hists.record_write_us(class, us);
    }

    /// Record a flush completion duration (microseconds) under `class`.
    #[inline]
    pub fn record_flush_us(&mut self, class: IoClass, us: u64) {
        self.hists.record_flush_us(class, us);
    }

    /// Stamp the wall-clock timestamp of an IO error.
    #[inline]
    pub fn record_error(&mut self, now: Instant) {
        self.last_error_at = Some(now);
    }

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

    /// Milliseconds elapsed between `last_error_at` and `now`, if any error has
    /// occurred on this device.
    #[inline]
    pub fn last_error_age_ms(&self, now: Instant) -> Option<u64> {
        self.last_error_at
            .map(|t| now.saturating_duration_since(t).as_millis() as u64)
    }
}

/// Monomorphized [`BlockDev`] wrapper around [`UringDev`] that times every
/// `read_at`, `write_at`, and `flush` with [`Instant::now()`] into a shared
/// `Rc<Cell<DevOsTelemetry>>` tagged by [`IoClass`].
#[derive(Clone)]
pub struct MeteredUringDev {
    inner: UringDev,
    telemetry: Rc<Cell<DevOsTelemetry>>,
    class: IoClass,
}

impl MeteredUringDev {
    /// Wrap `inner` with a fresh [`DevOsTelemetry`] cell tagged with `class`.
    pub fn new(inner: UringDev, class: IoClass) -> Self {
        Self {
            inner,
            telemetry: Rc::new(Cell::new(DevOsTelemetry::default())),
            class,
        }
    }

    /// Wrap `inner` sharing an existing `Rc<Cell<DevOsTelemetry>>` tagged with
    /// `class`.
    pub fn with_telemetry(
        inner: UringDev,
        telemetry: Rc<Cell<DevOsTelemetry>>,
        class: IoClass,
    ) -> Self {
        Self {
            inner,
            telemetry,
            class,
        }
    }

    /// Clone this handle tagged with another [`IoClass`] (`Data`, `Parity`,
    /// `Intent`, `Config`) while sharing the EXACT same `Rc<Cell<DevOsTelemetry>>`.
    pub fn with_class(&self, class: IoClass) -> Self {
        Self {
            inner: self.inner.clone(),
            telemetry: Rc::clone(&self.telemetry),
            class,
        }
    }

    /// Access the shared OS telemetry cell.
    pub fn telemetry(&self) -> &Rc<Cell<DevOsTelemetry>> {
        &self.telemetry
    }

    /// Read a point-in-time copy of this device's OS telemetry.
    pub fn telemetry_snapshot(&self) -> DevOsTelemetry {
        self.telemetry.get()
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
        let mut st = self.telemetry.get();
        st.record_read_us(self.class, us);
        if res.is_err() {
            st.record_error(now);
        }
        self.telemetry.set(st);
        res
    }

    async fn write_at(&self, off: u64, buf: &AlignedBuf) -> DevResult<()> {
        let t0 = Instant::now();
        let res = self.inner.write_at(off, buf).await;
        let now = Instant::now();
        let us = now.saturating_duration_since(t0).as_micros() as u64;
        let mut st = self.telemetry.get();
        st.record_write_us(self.class, us);
        if res.is_err() {
            st.record_error(now);
        }
        self.telemetry.set(st);
        res
    }

    async fn flush(&self) -> DevResult<()> {
        let t0 = Instant::now();
        let res = self.inner.flush().await;
        let now = Instant::now();
        let us = now.saturating_duration_since(t0).as_micros() as u64;
        let mut st = self.telemetry.get();
        st.record_flush_us(self.class, us);
        if res.is_err() {
            st.record_error(now);
        }
        self.telemetry.set(st);
        res
    }
}

/// Lock-free 16-bucket log2-microsecond latency histogram for ublk queue
/// threads (`Send + Sync`, zero locks).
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
            buckets: [
                AtomicU64::new(0),
                AtomicU64::new(0),
                AtomicU64::new(0),
                AtomicU64::new(0),
                AtomicU64::new(0),
                AtomicU64::new(0),
                AtomicU64::new(0),
                AtomicU64::new(0),
                AtomicU64::new(0),
                AtomicU64::new(0),
                AtomicU64::new(0),
                AtomicU64::new(0),
                AtomicU64::new(0),
                AtomicU64::new(0),
                AtomicU64::new(0),
                AtomicU64::new(0),
            ],
            count: AtomicU64::new(0),
            sum_us: AtomicU64::new(0),
            max_us: AtomicU64::new(0),
        }
    }

    /// Record one latency observation in microseconds.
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

/// Lock-free per-vdev guest request latency histograms shared between a ublk
/// queue thread (writer) and the coordinator (reader).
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
    use std::sync::Arc;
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
    fn metered_uring_dev_shares_cell_across_classes_and_records_errors() {
        let path = tmp_file("classes", 65536);
        let reactor = UringReactor::new(32).unwrap();
        let exe = Rc::new(smol::LocalExecutor::new());

        let base = UringDev::open(&path, reactor.clone()).unwrap();
        let data_dev = MeteredUringDev::new(base, IoClass::Data);
        let parity_dev = data_dev.with_class(IoClass::Parity);
        let intent_dev = data_dev.with_class(IoClass::Intent);
        let config_dev = data_dev.with_class(IoClass::Config);

        // All four handles point to the exact same Rc<Cell<DevOsTelemetry>>.
        assert!(Rc::ptr_eq(data_dev.telemetry(), parity_dev.telemetry()));
        assert!(Rc::ptr_eq(data_dev.telemetry(), intent_dev.telemetry()));
        assert!(Rc::ptr_eq(data_dev.telemetry(), config_dev.telemetry()));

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

            data_dev.telemetry_snapshot()
        })
        .unwrap();

        let _ = std::fs::remove_file(&path);

        assert_eq!(snap.hist(IoClass::Data, false).count, 2); // 1 ok + 1 err
        assert_eq!(snap.hist(IoClass::Data, true).count, 1);
        assert_eq!(snap.hist(IoClass::Parity, true).count, 1);
        assert_eq!(snap.flush_hist(IoClass::Intent).count, 1);
        assert_eq!(snap.hist(IoClass::Config, false).count, 1);
        assert!(snap.last_error_at.is_some());
        assert!(snap.last_error_age_ms(Instant::now()).is_some());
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
