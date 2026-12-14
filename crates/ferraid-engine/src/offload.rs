//! Bounded blocking helper thread pool for offloading slow synchronous syscalls.
//!
//! `ferraid-coord` runs its datapath, control RPCs, and ublk IO on a single
//! `smol::LocalExecutor` event loop. Blocking syscalls such as `fdatasync`,
//! `fsync`, GPT partition writes, `BLKRRPART`, and `/dev/disk/by-id` scans must
//! never execute directly on that loop thread.
//!
//! [`OffloadPool`] owns a small, fixed set of named OS worker threads
//! (`ferraid-offload-0..N`, configurable between 2 and 4 threads, default 2) fed
//! by a bounded `smol::channel` queue (default capacity 64). Async callers await
//! completion without blocking the `LocalExecutor`, optionally enforcing a
//! short-TTL timeout via [`OffloadPool::run_with_timeout`]. Dropping the last
//! pool handle closes the queue and joins every worker thread cleanly.

use std::fmt;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::Duration;

use anyhow::{Context, Result, ensure};

/// Minimum allowed number of offload worker threads.
pub const MIN_OFFLOAD_WORKERS: usize = 2;

/// Maximum allowed number of offload worker threads.
pub const MAX_OFFLOAD_WORKERS: usize = 4;

/// Default number of offload worker threads.
pub const DEFAULT_OFFLOAD_WORKERS: usize = 2;

/// Default bounded capacity of the offload job queue.
pub const DEFAULT_QUEUE_CAPACITY: usize = 64;

/// Failure returned when an offloaded blocking operation cannot complete.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum OffloadError {
    /// The bounded job queue is full and could not accept the job immediately.
    QueueFull,
    /// The offload pool is shutting down and no longer accepts jobs.
    Closed,
    /// The job did not finish within the requested timeout.
    ///
    /// Blocking Linux syscalls cannot be forcibly interrupted from user space;
    /// if the job already started executing on a worker thread, it finishes in
    /// the background and its result is discarded. If the job had not started
    /// yet, the worker skips it upon dequeue.
    TimedOut(Duration),
    /// The offloaded closure panicked on the worker thread.
    Panicked,
}

impl fmt::Display for OffloadError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::QueueFull => write!(f, "offload job queue is full"),
            Self::Closed => write!(f, "offload pool is closed"),
            Self::TimedOut(d) => write!(f, "offload operation timed out after {d:?}"),
            Self::Panicked => write!(f, "offload worker task panicked"),
        }
    }
}

impl std::error::Error for OffloadError {}

/// Type-erased, heap-allocated one-shot job without `dyn Trait`.
struct Job {
    data: *mut (),
    run: unsafe fn(*mut ()),
    drop_unrun: unsafe fn(*mut ()),
}

// Safety: `Job::new` only accepts `F: FnOnce() + Send + 'static` and moves sole
// ownership of the boxed closure into `data`.
unsafe impl Send for Job {}

impl Job {
    fn new<F>(f: F) -> Self
    where
        F: FnOnce() + Send + 'static,
    {
        unsafe fn run_impl<F: FnOnce() + Send + 'static>(ptr: *mut ()) {
            // Safety: `ptr` came from `Box::into_raw(Box::new(f))` and is
            // consumed at most once (either here or in `Drop`).
            let boxed = unsafe { Box::from_raw(ptr.cast::<F>()) };
            boxed();
        }

        unsafe fn drop_impl<F: FnOnce() + Send + 'static>(ptr: *mut ()) {
            // Safety: `ptr` came from `Box::into_raw(Box::new(f))` and was
            // never passed to `run_impl`.
            let _ = unsafe { Box::from_raw(ptr.cast::<F>()) };
        }

        let ptr = Box::into_raw(Box::new(f)).cast::<()>();
        Self {
            data: ptr,
            run: run_impl::<F>,
            drop_unrun: drop_impl::<F>,
        }
    }

    fn execute(mut self) {
        let ptr = self.data;
        let run = self.run;
        // Clear `data` before invoking `run` so `Drop` never double-frees even
        // if `run` unwinds.
        self.data = std::ptr::null_mut();
        // Safety: `ptr` is exclusively owned by `self` and matches `run`'s type.
        unsafe { run(ptr) };
    }
}

impl Drop for Job {
    fn drop(&mut self) {
        if !self.data.is_null() {
            let ptr = self.data;
            self.data = std::ptr::null_mut();
            // Safety: `ptr` was not consumed by `execute`, so it still owns the `Box<F>`.
            unsafe { (self.drop_unrun)(ptr) };
        }
    }
}

struct OffloadPoolInner {
    tx: Option<smol::channel::Sender<Job>>,
    workers: Mutex<Vec<JoinHandle<()>>>,
    worker_count: usize,
    queue_capacity: usize,
}

impl Drop for OffloadPoolInner {
    fn drop(&mut self) {
        if let Some(tx) = self.tx.take() {
            tx.close();
            drop(tx);
        }
        let current = thread::current().id();
        let handles = {
            let mut guard = self.workers.lock().unwrap_or_else(|e| e.into_inner());
            std::mem::take(&mut *guard)
        };
        for handle in handles {
            if handle.thread().id() != current {
                let _ = handle.join();
            }
        }
    }
}

/// Cheaply cloneable handle to a bounded blocking offload thread pool.
///
/// Cloning increments an internal `Arc` reference count. When the last handle
/// drops, the bounded job channel is closed and all `ferraid-offload-N` worker
/// threads are joined cleanly.
#[derive(Clone)]
pub struct OffloadPool {
    inner: Arc<OffloadPoolInner>,
}

impl fmt::Debug for OffloadPool {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("OffloadPool")
            .field("worker_count", &self.inner.worker_count)
            .field("queue_capacity", &self.inner.queue_capacity)
            .field("pending_jobs", &self.pending_jobs())
            .finish()
    }
}

impl OffloadPool {
    /// Create a new bounded offload pool with `workers` threads (`2..=4`) and
    /// [`DEFAULT_QUEUE_CAPACITY`] (64) queued job slots.
    pub fn new(workers: usize) -> Result<Self> {
        Self::with_capacity(workers, DEFAULT_QUEUE_CAPACITY)
    }

    /// Create a new bounded offload pool with [`DEFAULT_OFFLOAD_WORKERS`] (2)
    /// threads and [`DEFAULT_QUEUE_CAPACITY`] (64) queued job slots.
    pub fn with_default_workers() -> Result<Self> {
        Self::new(DEFAULT_OFFLOAD_WORKERS)
    }

    /// Create a new bounded offload pool with explicit worker count (`2..=4`)
    /// and bounded job queue capacity (`>= 1`).
    pub fn with_capacity(workers: usize, queue_capacity: usize) -> Result<Self> {
        ensure!(
            (MIN_OFFLOAD_WORKERS..=MAX_OFFLOAD_WORKERS).contains(&workers),
            "offload worker count {workers} outside allowed range {MIN_OFFLOAD_WORKERS}..={MAX_OFFLOAD_WORKERS}"
        );
        ensure!(
            queue_capacity >= 1,
            "offload queue capacity must be at least 1"
        );

        let (tx, rx) = smol::channel::bounded::<Job>(queue_capacity);
        let mut handles = Vec::with_capacity(workers);

        for idx in 0..workers {
            let worker_rx = rx.clone();
            let name = format!("ferraid-offload-{idx}");
            match thread::Builder::new().name(name.clone()).spawn(move || {
                while let Ok(job) = worker_rx.recv_blocking() {
                    job.execute();
                }
            }) {
                Ok(handle) => handles.push(handle),
                Err(err) => {
                    tx.close();
                    drop(tx);
                    drop(rx);
                    for h in handles {
                        let _ = h.join();
                    }
                    return Err(err).with_context(|| format!("spawn worker thread {name}"));
                }
            }
        }

        Ok(Self {
            inner: Arc::new(OffloadPoolInner {
                tx: Some(tx),
                workers: Mutex::new(handles),
                worker_count: workers,
                queue_capacity,
            }),
        })
    }

    /// Number of worker threads in this pool.
    pub fn worker_count(&self) -> usize {
        self.inner.worker_count
    }

    /// Bounded capacity of the job queue.
    pub fn queue_capacity(&self) -> usize {
        self.inner.queue_capacity
    }

    /// Approximate number of jobs currently waiting in the queue.
    pub fn pending_jobs(&self) -> usize {
        self.inner.tx.as_ref().map_or(0, |tx| tx.len())
    }

    /// Run a blocking closure `f` on one of the pool's worker threads and
    /// asynchronously await its return value without blocking the caller's
    /// `smol::LocalExecutor`.
    ///
    /// If the returned future is dropped before a worker begins running `f`,
    /// the worker detects the closed completion channel and skips `f`.
    pub async fn run<F, R>(&self, f: F) -> Result<R, OffloadError>
    where
        F: FnOnce() -> R + Send + 'static,
        R: Send + 'static,
    {
        let tx = self.inner.tx.as_ref().ok_or(OffloadError::Closed)?;
        let (reply_tx, reply_rx) = smol::channel::bounded::<Result<R, OffloadError>>(1);
        let job = Job::new(move || {
            if reply_tx.is_closed() {
                return;
            }
            let outcome = match catch_unwind(AssertUnwindSafe(f)) {
                Ok(val) => Ok(val),
                Err(_) => Err(OffloadError::Panicked),
            };
            // Capacity is 1 and only this worker sends once; `try_send` never
            // blocks and safely drops `outcome` if the caller already timed out
            // or cancelled.
            let _ = reply_tx.try_send(outcome);
        });

        tx.send(job).await.map_err(|_| OffloadError::Closed)?;
        match reply_rx.recv().await {
            Ok(outcome) => outcome,
            Err(_) => Err(OffloadError::Closed),
        }
    }

    /// Run a blocking closure `f` on a worker thread with a bounded wall-clock
    /// timeout covering both queue wait and execution time.
    ///
    /// Returns [`OffloadError::TimedOut`] if `timeout` elapses before `f`
    /// completes. If `f` had not started yet when the timeout expired, the
    /// worker skips it on dequeue; if it was already running, its result is
    /// discarded when it eventually returns.
    pub async fn run_with_timeout<F, R>(&self, timeout: Duration, f: F) -> Result<R, OffloadError>
    where
        F: FnOnce() -> R + Send + 'static,
        R: Send + 'static,
    {
        let work = self.run(f);
        let deadline = async move {
            smol::Timer::after(timeout).await;
            Err(OffloadError::TimedOut(timeout))
        };
        smol::future::or(work, deadline).await
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;
    use std::rc::Rc;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::sync::{Barrier, Condvar};
    use std::time::Instant;

    #[test]
    fn validates_worker_count_and_queue_capacity() {
        assert!(OffloadPool::new(0).is_err());
        assert!(OffloadPool::new(1).is_err());
        assert!(OffloadPool::new(5).is_err());
        assert!(OffloadPool::with_capacity(2, 0).is_err());

        for n in MIN_OFFLOAD_WORKERS..=MAX_OFFLOAD_WORKERS {
            let pool = OffloadPool::new(n).unwrap();
            assert_eq!(pool.worker_count(), n);
            assert_eq!(pool.queue_capacity(), DEFAULT_QUEUE_CAPACITY);
        }

        let default_pool = OffloadPool::with_default_workers().unwrap();
        assert_eq!(default_pool.worker_count(), DEFAULT_OFFLOAD_WORKERS);
    }

    #[test]
    fn runs_off_caller_thread_with_expected_worker_name_and_nonblocking_local_executor() {
        let pool = OffloadPool::new(2).unwrap();
        let caller_tid = thread::current().id();
        let exe = Rc::new(smol::LocalExecutor::new());

        let (worker_tid, worker_name, ticks) = smol::block_on(exe.run(async {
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

            let (tid, name) = pool
                .run(|| {
                    thread::sleep(Duration::from_millis(40));
                    let cur = thread::current();
                    (cur.id(), cur.name().unwrap_or("").to_string())
                })
                .await
                .unwrap();

            done.store(true, Ordering::Relaxed);
            ticker.await;
            (tid, name, ticks.load(Ordering::Relaxed))
        }));

        assert_ne!(worker_tid, caller_tid);
        assert!(
            worker_name == "ferraid-offload-0" || worker_name == "ferraid-offload-1",
            "unexpected worker name: {worker_name}"
        );
        assert!(
            ticks >= 2,
            "LocalExecutor should keep ticking while offload worker blocks; got {ticks} ticks"
        );
    }

    #[test]
    fn enforces_bounded_concurrency_across_workers() {
        let workers = 3usize;
        let pool = OffloadPool::new(workers).unwrap();
        let exe = Rc::new(smol::LocalExecutor::new());

        let active = Arc::new(AtomicUsize::new(0));
        let max_active = Arc::new(AtomicUsize::new(0));
        // First wave of `workers` jobs synchronizes on a barrier so we prove all
        // workers run concurrently while extra queued jobs wait for a free slot.
        let barrier = Arc::new(Barrier::new(workers));

        let seen_threads: HashSet<thread::ThreadId> = smol::block_on(exe.run(async {
            let mut tasks = Vec::new();
            for i in 0..(workers * 3) {
                let p = pool.clone();
                let a = Arc::clone(&active);
                let m = Arc::clone(&max_active);
                let b = if i < workers {
                    Some(Arc::clone(&barrier))
                } else {
                    None
                };
                tasks.push(exe.spawn(async move {
                    p.run(move || {
                        let now = a.fetch_add(1, Ordering::SeqCst) + 1;
                        m.fetch_max(now, Ordering::SeqCst);
                        if let Some(bar) = b {
                            bar.wait();
                        } else {
                            thread::sleep(Duration::from_millis(15));
                        }
                        let tid = thread::current().id();
                        a.fetch_sub(1, Ordering::SeqCst);
                        tid
                    })
                    .await
                    .unwrap()
                }));
            }

            let mut tids = HashSet::new();
            for t in tasks {
                tids.insert(t.await);
            }
            tids
        }));

        assert_eq!(active.load(Ordering::SeqCst), 0);
        assert_eq!(
            max_active.load(Ordering::SeqCst),
            workers,
            "concurrency must reach worker_count without exceeding it"
        );
        assert_eq!(seen_threads.len(), workers);
    }

    #[test]
    fn run_with_timeout_returns_error_cleanly_and_skips_unstarted_cancelled_jobs() {
        let pool = OffloadPool::new(2).unwrap();
        let gate = Arc::new((Mutex::new(false), Condvar::new()));

        let gate_job = Arc::clone(&gate);
        let t0 = Instant::now();
        let res = smol::block_on(pool.run_with_timeout(Duration::from_millis(40), move || {
            let (m, cv) = &*gate_job;
            let mut open = m.lock().unwrap();
            while !*open {
                open = cv.wait(open).unwrap();
            }
            42usize
        }));

        assert_eq!(res, Err(OffloadError::TimedOut(Duration::from_millis(40))));
        assert!(
            t0.elapsed() < Duration::from_secs(1),
            "timeout should return promptly"
        );

        // Release the timed-out job so both workers return to idle.
        {
            let (m, cv) = &*gate;
            *m.lock().unwrap() = true;
            cv.notify_all();
        }
        let fast = smol::block_on(pool.run_with_timeout(Duration::from_secs(1), || 7 + 5)).unwrap();
        assert_eq!(fast, 12);

        // Deterministically occupy both workers, then submit a 3rd job with a
        // short timeout so it times out while still queued and is skipped on dequeue.
        let release_both = Arc::new((Mutex::new(false), Condvar::new()));
        let (started_tx, started_rx) = smol::channel::bounded::<()>(2);
        let skipped_ran = Arc::new(AtomicBool::new(false));
        let skipped_ran_job = Arc::clone(&skipped_ran);
        let exe = Rc::new(smol::LocalExecutor::new());

        smol::block_on(exe.run(async {
            let mut holders = Vec::new();
            for _ in 0..2 {
                let p = pool.clone();
                let rel = Arc::clone(&release_both);
                let stx = started_tx.clone();
                holders.push(exe.spawn(async move {
                    p.run(move || {
                        let _ = stx.try_send(());
                        let (m, cv) = &*rel;
                        let mut open = m.lock().unwrap();
                        while !*open {
                            open = cv.wait(open).unwrap();
                        }
                    })
                    .await
                    .unwrap();
                }));
            }

            // Wait until both workers are definitely busy.
            started_rx.recv().await.unwrap();
            started_rx.recv().await.unwrap();

            let queued_res = pool
                .run_with_timeout(Duration::from_millis(30), move || {
                    skipped_ran_job.store(true, Ordering::SeqCst);
                })
                .await;
            assert_eq!(
                queued_res,
                Err(OffloadError::TimedOut(Duration::from_millis(30)))
            );

            // Release both occupied workers.
            {
                let (m, cv) = &*release_both;
                *m.lock().unwrap() = true;
                cv.notify_all();
            }
            for h in holders {
                h.await;
            }
        }));

        // Run one more job to guarantee the cancelled queued job was dequeued and skipped.
        assert_eq!(smol::block_on(pool.run(|| 99)).unwrap(), 99);
        assert!(
            !skipped_ran.load(Ordering::SeqCst),
            "timed-out job still sitting in queue must be skipped on dequeue"
        );
    }

    #[test]
    fn worker_panic_reports_error_without_killing_worker_thread() {
        let pool = OffloadPool::new(2).unwrap();
        let res: Result<(), OffloadError> = smol::block_on(pool.run(|| {
            panic!("deliberate offload worker panic test");
        }));
        assert_eq!(res, Err(OffloadError::Panicked));

        // Both workers must still be alive and healthy.
        let barrier = Arc::new(Barrier::new(2));
        let exe = Rc::new(smol::LocalExecutor::new());
        let results = smol::block_on(exe.run(async {
            let p1 = pool.clone();
            let b1 = Arc::clone(&barrier);
            let t1 = exe.spawn(async move {
                p1.run(move || {
                    b1.wait();
                    1u32
                })
                .await
                .unwrap()
            });
            let p2 = pool.clone();
            let b2 = Arc::clone(&barrier);
            let t2 = exe.spawn(async move {
                p2.run(move || {
                    b2.wait();
                    2u32
                })
                .await
                .unwrap()
            });
            (t1.await, t2.await)
        }));
        assert_eq!(results, (1, 2));
    }

    #[test]
    fn drop_joins_workers_cleanly_after_last_handle_released() {
        let pool = OffloadPool::new(2).unwrap();
        let clone = pool.clone();
        let (started_tx, started_rx) = smol::channel::bounded::<()>(1);
        let finished = Arc::new(AtomicBool::new(false));
        let finished_job = Arc::clone(&finished);
        let exe = Rc::new(smol::LocalExecutor::new());

        smol::block_on(exe.run(async {
            let p = clone.clone();
            let task = exe.spawn(async move {
                let _ = p
                    .run(move || {
                        let _ = started_tx.try_send(());
                        thread::sleep(Duration::from_millis(80));
                        finished_job.store(true, Ordering::SeqCst);
                    })
                    .await;
            });
            // Wait until the worker thread is actively inside the closure, then
            // cancel the async waiter (which drops `p` inside the task) before
            // the sleep completes.
            started_rx.recv().await.unwrap();
            let _ = task.cancel().await;
        }));
        drop(exe);

        assert!(
            !finished.load(Ordering::SeqCst),
            "job should still be in flight right after waiter cancellation"
        );

        // Dropping one clone must NOT tear down the pool; the other worker stays active.
        drop(clone);
        assert_eq!(smol::block_on(pool.run(|| 123)).unwrap(), 123);

        // Dropping the last handle must join all workers, waiting for the
        // in-flight job to finish cleanly before `drop` returns.
        drop(pool);
        assert!(
            finished.load(Ordering::SeqCst),
            "last pool drop must join worker threads cleanly"
        );
    }
}
