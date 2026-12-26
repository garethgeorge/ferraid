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
/// caller-pinned `Rc<D>` handle captured at `install_gen`.
///
/// Guards `metrics.inflight`, accounts the operation counters, classifies
/// errors, and invokes `on_fatal` on fatal errors unless the slot has advanced
/// to a newer `install_gen` (`current_install_gen.get() != install_gen`), so a
/// retired handle's late error never pollutes a replacement spare's metrics or
/// fails it (even if that spare was subsequently cancelled back to `Failed`).
#[allow(clippy::too_many_arguments)]
pub(crate) async fn run_metered_pinned_io<D: BlockDev>(
    metrics: &Cell<DiskMetrics>,
    op: IoOpKind,
    offset: u64,
    bytes: u64,
    dev: Rc<D>,
    install_gen: u64,
    current_install_gen: &Cell<u64>,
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
        let replaced = current_install_gen.get() != install_gen;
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

#[cfg(test)]
pub(crate) mod test_helpers {
    use std::cell::{Cell, RefCell};
    use std::rc::Rc;
    use std::task::{Poll, Waker};

    use crate::blockdev::{AlignedBuf, BlockDev, DevResult};
    use crate::test_support::TokenDev;

    /// Manual async gate allowing tests to park a single device I/O future and
    /// release it with an explicit outcome after state transitions.
    pub(crate) struct IoGate {
        armed: Cell<bool>,
        pub(crate) parked: Cell<bool>,
        outcome: Cell<Option<DevResult<()>>>,
        waker: RefCell<Option<Waker>>,
    }

    impl IoGate {
        pub(crate) fn new() -> Rc<Self> {
            Rc::new(Self {
                armed: Cell::new(false),
                parked: Cell::new(false),
                outcome: Cell::new(None),
                waker: RefCell::new(None),
            })
        }

        pub(crate) fn arm(&self) {
            self.armed.set(true);
        }

        pub(crate) fn release(&self, res: DevResult<()>) {
            self.armed.set(false);
            self.outcome.set(Some(res));
            if let Some(w) = self.waker.borrow_mut().take() {
                w.wake();
            }
        }

        async fn wait(&self) -> DevResult<()> {
            if !self.armed.get() {
                return Ok(());
            }
            std::future::poll_fn(|cx| {
                if let Some(res) = self.outcome.take() {
                    Poll::Ready(res)
                } else {
                    self.parked.set(true);
                    *self.waker.borrow_mut() = Some(cx.waker().clone());
                    Poll::Pending
                }
            })
            .await
        }
    }

    /// `TokenDev` wrapper with independently armed read and write [`IoGate`]s.
    pub(crate) struct ParkedTokenDev {
        pub(crate) inner: TokenDev,
        pub(crate) read_gate: Rc<IoGate>,
        pub(crate) write_gate: Rc<IoGate>,
    }

    impl BlockDev for ParkedTokenDev {
        fn len_bytes(&self) -> u64 {
            self.inner.len_bytes()
        }

        fn io_align(&self) -> u32 {
            self.inner.io_align()
        }

        async fn read_at(&self, off: u64, buf: &mut AlignedBuf) -> DevResult<()> {
            self.read_gate.wait().await?;
            self.inner.read_at(off, buf).await
        }

        async fn write_at(&self, off: u64, buf: &AlignedBuf) -> DevResult<()> {
            self.write_gate.wait().await?;
            self.inner.write_at(off, buf).await
        }

        async fn flush(&self) -> DevResult<()> {
            self.inner.flush().await
        }
    }
}
