//! Thin blocking-offload helper built on `smol::unblock` (`blocking`).
//!
//! `ferraid-coord` runs its datapath, control RPCs, and ublk IO on a single
//! `smol::LocalExecutor` event loop. Blocking syscalls such as `fdatasync`,
//! `fsync`, GPT partition writes, `BLKRRPART`, and device probing run off-loop
//! via [`smol::unblock`] or [`unblock_with_timeout`].

use std::fmt;
#[cfg(test)]
use std::panic::{AssertUnwindSafe, catch_unwind};
#[cfg(test)]
use std::sync::Arc;
#[cfg(test)]
use std::sync::atomic::{AtomicBool, Ordering};
#[cfg(test)]
use std::time::Duration;

/// Failure returned when an offloaded blocking operation cannot complete.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum OffloadError {
    /// The operation did not finish within the requested timeout.
    #[cfg(test)]
    TimedOut(Duration),
    /// The offloaded closure panicked on the worker thread.
    Panicked,
}

impl fmt::Display for OffloadError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            #[cfg(test)]
            Self::TimedOut(d) => write!(f, "offload operation timed out after {d:?}"),
            Self::Panicked => write!(f, "offload worker task panicked"),
        }
    }
}

impl std::error::Error for OffloadError {}

/// Run a blocking closure `f` via `smol::unblock` with a bounded wall-clock
/// timeout and panic containment.
///
/// If `timeout` elapses before a worker starts `f`, the worker observes the
/// timed-out flag and skips running `f`.
#[cfg(test)]
pub async fn unblock_with_timeout<F, R>(timeout: Duration, f: F) -> Result<R, OffloadError>
where
    F: FnOnce() -> R + Send + 'static,
    R: Send + 'static,
{
    let timed_out = Arc::new(AtomicBool::new(false));
    let timed_out_worker = Arc::clone(&timed_out);
    let work = async move {
        smol::unblock(move || {
            if timed_out_worker.load(Ordering::Acquire) {
                return Err(OffloadError::TimedOut(timeout));
            }
            catch_unwind(AssertUnwindSafe(f)).map_err(|_| OffloadError::Panicked)
        })
        .await
    };
    let deadline = async move {
        smol::Timer::after(timeout).await;
        timed_out.store(true, Ordering::Release);
        Err(OffloadError::TimedOut(timeout))
    };
    smol::future::or(work, deadline).await
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::rc::Rc;
    use std::sync::atomic::AtomicUsize;
    use std::sync::{Condvar, Mutex};
    use std::thread;
    use std::time::Instant;

    #[test]
    fn unblock_with_timeout_runs_off_thread_and_returns_value() {
        let caller_tid = thread::current().id();
        let exe = Rc::new(smol::LocalExecutor::new());

        let (worker_tid, val, ticks) = smol::block_on(exe.run(async {
            let ticks = Rc::new(AtomicUsize::new(0));
            let ticks_bg = Rc::clone(&ticks);
            let done = Rc::new(AtomicBool::new(false));
            let done_bg = Rc::clone(&done);

            let ticker = exe.spawn(async move {
                while !done_bg.load(Ordering::Relaxed) {
                    ticks_bg.fetch_add(1, Ordering::Relaxed);
                    smol::Timer::after(Duration::from_millis(5)).await;
                }
            });

            let (tid, val) = unblock_with_timeout(Duration::from_secs(2), || {
                thread::sleep(Duration::from_millis(30));
                (thread::current().id(), 42usize)
            })
            .await
            .unwrap();

            done.store(true, Ordering::Relaxed);
            ticker.await;
            (tid, val, ticks.load(Ordering::Relaxed))
        }));

        assert_ne!(worker_tid, caller_tid);
        assert_eq!(val, 42);
        assert!(ticks >= 2, "LocalExecutor should keep ticking: {ticks}");
    }

    #[test]
    fn unblock_with_timeout_returns_timed_out_promptly() {
        let gate = Arc::new((Mutex::new(false), Condvar::new()));
        let finished = Arc::new((Mutex::new(false), Condvar::new()));

        let gate_job = Arc::clone(&gate);
        let finished_job = Arc::clone(&finished);
        let t0 = Instant::now();
        let res = smol::block_on(unblock_with_timeout(Duration::from_millis(30), move || {
            let (m, cv) = &*gate_job;
            let mut open = m.lock().unwrap();
            while !*open {
                open = cv.wait(open).unwrap();
            }
            let (fm, fcv) = &*finished_job;
            *fm.lock().unwrap() = true;
            fcv.notify_all();
            7usize
        }));

        assert_eq!(res, Err(OffloadError::TimedOut(Duration::from_millis(30))));
        assert!(
            t0.elapsed() < Duration::from_secs(1),
            "timeout should return promptly"
        );

        // Release the blocked closure and wait for it to unwind cleanly.
        {
            let (m, cv) = &*gate;
            *m.lock().unwrap() = true;
            cv.notify_all();
        }
        let (fm, fcv) = &*finished;
        let mut done = fm.lock().unwrap();
        while !*done {
            done = fcv.wait(done).unwrap();
        }
    }

    #[test]
    fn unblock_with_timeout_catches_panic() {
        let res: Result<(), OffloadError> =
            smol::block_on(unblock_with_timeout(Duration::from_secs(1), || {
                panic!("deliberate offload panic test");
            }));
        assert_eq!(res, Err(OffloadError::Panicked));
        assert_eq!(
            smol::block_on(unblock_with_timeout(Duration::from_secs(1), || 99usize)),
            Ok(99)
        );
    }
}
