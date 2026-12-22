//! Shared metered device-I/O and RAII inflight helpers used by
//! `DataDiskManager` and [`super::ParityDiskManager`].
//!
//! A disk fails *itself* on a fatal device error: every physical device I/O
//! runs through `run_metered_pinned_io`, which guards `metrics.inflight`,
//! accounts counters, classifies the result, and invokes `on_fatal` on fatal
//! errors unless the slot was concurrently replaced by a newer device handle.

use std::cell::Cell;
use std::rc::Rc;

use crate::blockdev::{BlockDev, DevError, DevResult};
use crate::disk::metrics::{DiskMetrics, IoOpKind};

/// Update a `Cell<DiskMetrics>` in place without `RefCell`.
#[inline]
pub(crate) fn update_metrics(metrics: &Cell<DiskMetrics>, f: impl FnOnce(&mut DiskMetrics)) {
    let mut m = metrics.get();
    f(&mut m);
    metrics.set(m);
}

/// Execute one metered, self-failing physical device I/O operation against a
/// caller-pinned `Rc<D>` handle.
///
/// Guards `metrics.inflight`, accounts the operation counters, classifies
/// errors, and invokes `on_fatal` on fatal errors unless the slot was
/// concurrently replaced by a newer device handle (`current_dev` MUST return
/// the actual installed device without health filtering so a stale error never
/// fails a newly installed rebuilding spare).
#[allow(clippy::too_many_arguments)]
pub(crate) async fn run_metered_pinned_io<D: BlockDev>(
    metrics: &Cell<DiskMetrics>,
    op: IoOpKind,
    offset: u64,
    bytes: u64,
    dev: Rc<D>,
    current_dev: impl Fn() -> Option<Rc<D>>,
    on_fatal: impl FnOnce(&DevError),
    io: impl AsyncFnOnce(&D) -> DevResult<()>,
) -> DevResult<()> {
    let _inflight = InflightGuard::enter(metrics);
    update_metrics(metrics, |m| match op {
        IoOpKind::Read => m.record_dev_read(bytes),
        IoOpKind::Write => m.record_dev_write(bytes),
        IoOpKind::Flush => m.record_dev_flush(),
        IoOpKind::IntentRead | IoOpKind::IntentWrite | IoOpKind::IntentFlush => {
            unreachable!("intent IO errors are recorded by IntentMeteredDev")
        }
    });
    let res = io(&dev).await;
    if let Err(ref e) = res {
        let replaced = current_dev().is_some_and(|cur| !Rc::ptr_eq(&cur, &dev));
        if !replaced {
            let mut fatal = false;
            update_metrics(metrics, |m| {
                fatal = m.record_io_error(op, offset, e).is_fatal();
            });
            if fatal {
                on_fatal(e);
            }
        }
    }
    res
}

/// RAII guard that increments `DiskMetrics::inflight` on entry and decrements
/// it on drop so future cancellation or early error return can never leak depth.
pub(crate) struct InflightGuard<'a>(&'a Cell<DiskMetrics>);

impl<'a> InflightGuard<'a> {
    pub(crate) fn enter(metrics: &'a Cell<DiskMetrics>) -> Self {
        let mut m = metrics.get();
        m.inflight = m.inflight.saturating_add(1);
        metrics.set(m);
        Self(metrics)
    }
}

impl Drop for InflightGuard<'_> {
    fn drop(&mut self) {
        let mut m = self.0.get();
        m.inflight = m.inflight.saturating_sub(1);
        self.0.set(m);
    }
}
