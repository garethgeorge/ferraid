//! `SimExecutor`: a single-threaded, deterministic task executor.
//!
//! Unlike a real async runtime, `SimExecutor` runs exactly one poll per
//! [`SimExecutor::step`] and chooses which runnable task to poll using a
//! *seeded* RNG. That random pick is what actively explores task interleavings:
//! the same master seed replays the identical schedule, and different seeds
//! surface different orderings of concurrent device operations.
//!
//! Wakers are deliberately simple: each task carries an `Arc<AtomicBool>`
//! ready-flag that its waker sets. The executor clears the flag before polling,
//! so a task that re-wakes itself during the poll (e.g. via [`yield_now`])
//! stays runnable. Everything is single-threaded; the atomics are only there to
//! satisfy the `Waker` `Send + Sync` bound.

use std::collections::BTreeMap;
use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::task::{Context, Poll, Wake, Waker};

use rand::Rng;
use rand_chacha::ChaCha8Rng;

use crate::seed;

/// Opaque identifier for a spawned task. Assigned in spawn order.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct TaskId(pub u64);

/// Result of a single [`SimExecutor::step`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StepOutcome {
    /// A task was polled and is still pending.
    Polled(TaskId),
    /// A task was polled and ran to completion (and has been dropped).
    Completed(TaskId),
    /// No task was runnable; nothing was polled and the step counter did not
    /// advance.
    Idle,
}

/// Result of [`SimExecutor::run_until`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RunOutcome {
    /// The predicate became true.
    PredicateMet,
    /// No runnable tasks remained before the predicate was met.
    Stalled,
    /// The step budget was exhausted before the predicate was met.
    BudgetExceeded,
}

/// Waker payload: flips a task's ready-flag on wake.
struct FlagWaker {
    ready: Arc<AtomicBool>,
}

impl Wake for FlagWaker {
    fn wake(self: Arc<Self>) {
        self.ready.store(true, Ordering::Release);
    }
    fn wake_by_ref(self: &Arc<Self>) {
        self.ready.store(true, Ordering::Release);
    }
}

struct Task {
    future: Pin<Box<dyn Future<Output = ()>>>,
    ready: Arc<AtomicBool>,
    waker: Waker,
}

/// Deterministic single-threaded executor. See the module docs.
pub struct SimExecutor {
    tasks: BTreeMap<TaskId, Task>,
    next_id: u64,
    rng: ChaCha8Rng,
    step: u64,
}

impl SimExecutor {
    /// Build an executor whose scheduler draws from `rng`.
    pub fn new(rng: ChaCha8Rng) -> Self {
        Self {
            tasks: BTreeMap::new(),
            next_id: 0,
            rng,
            step: 0,
        }
    }

    /// Convenience: derive the scheduler stream from a master seed.
    pub fn from_seed(master: u64) -> Self {
        Self::new(seed::substream(master, "executor.scheduler"))
    }

    /// Spawn a future. It becomes immediately runnable and is polled for the
    /// first time on a later [`step`](Self::step).
    pub fn spawn(&mut self, fut: impl Future<Output = ()> + 'static) -> TaskId {
        let id = TaskId(self.next_id);
        self.next_id += 1;
        let ready = Arc::new(AtomicBool::new(true));
        let waker = Waker::from(Arc::new(FlagWaker {
            ready: ready.clone(),
        }));
        self.tasks.insert(
            id,
            Task {
                future: Box::pin(fut),
                ready,
                waker,
            },
        );
        id
    }

    /// Poll exactly one runnable task, chosen via the scheduler RNG. Returns
    /// [`StepOutcome::Idle`] without advancing the counter when nothing is
    /// runnable.
    pub fn step(&mut self) -> StepOutcome {
        // Deterministic candidate order (BTreeMap yields sorted TaskIds).
        let runnable: Vec<TaskId> = self
            .tasks
            .iter()
            .filter(|(_, t)| t.ready.load(Ordering::Acquire))
            .map(|(id, _)| *id)
            .collect();
        if runnable.is_empty() {
            return StepOutcome::Idle;
        }
        let id = runnable[self.rng.random_range(0..runnable.len())];
        self.step += 1;

        let task = self.tasks.get_mut(&id).expect("picked task exists");
        // Clear before polling so a self-wake during the poll re-arms the task.
        task.ready.store(false, Ordering::Release);
        let mut cx = Context::from_waker(&task.waker);
        match task.future.as_mut().poll(&mut cx) {
            Poll::Ready(()) => {
                self.tasks.remove(&id);
                StepOutcome::Completed(id)
            }
            Poll::Pending => StepOutcome::Polled(id),
        }
    }

    /// Step until no task is runnable. Returns the number of steps taken.
    pub fn run_until_stalled(&mut self) -> u64 {
        let start = self.step;
        while !matches!(self.step(), StepOutcome::Idle) {}
        self.step - start
    }

    /// Step until `pred` returns true, at most `budget` steps.
    ///
    /// `pred` is checked before each step and once more if the executor
    /// stalls. Distinguishes predicate satisfaction, stall (ran out of
    /// runnable work), and budget exhaustion.
    pub fn run_until(&mut self, mut pred: impl FnMut() -> bool, budget: u64) -> RunOutcome {
        let mut taken = 0u64;
        loop {
            if pred() {
                return RunOutcome::PredicateMet;
            }
            if taken >= budget {
                return RunOutcome::BudgetExceeded;
            }
            if matches!(self.step(), StepOutcome::Idle) {
                return if pred() {
                    RunOutcome::PredicateMet
                } else {
                    RunOutcome::Stalled
                };
            }
            taken += 1;
        }
    }

    /// True once every task has completed (or been cleared).
    pub fn is_idle(&self) -> bool {
        self.tasks.is_empty()
    }

    /// Number of polls performed so far (the logical "step" clock).
    pub fn step_count(&self) -> u64 {
        self.step
    }

    /// Number of tasks still alive (pending or not yet first-polled).
    pub fn task_count(&self) -> usize {
        self.tasks.len()
    }

    /// Crash semantics: drop every task future without completing it. Models a
    /// process kill where in-flight operations simply vanish.
    pub fn clear_tasks(&mut self) {
        self.tasks.clear();
    }
}

/// The canonical await-point primitive: pending exactly once, then ready.
///
/// It wakes itself immediately, so a task awaiting `yield_now()` stays runnable
/// and simply yields control back to the scheduler for one step.
pub fn yield_now() -> YieldNow {
    YieldNow { yielded: false }
}

/// Future returned by [`yield_now`].
pub struct YieldNow {
    yielded: bool,
}

impl Future for YieldNow {
    type Output = ();
    fn poll(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<()> {
        if self.yielded {
            Poll::Ready(())
        } else {
            self.yielded = true;
            cx.waker().wake_by_ref();
            Poll::Pending
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;
    use std::rc::Rc;

    /// Record the order in which 10 competing tasks are polled for `seed`.
    fn poll_order(seed: u64) -> Vec<u64> {
        let log = Rc::new(RefCell::new(Vec::new()));
        let mut ex = SimExecutor::from_seed(seed);
        for i in 0..10u64 {
            let log = log.clone();
            ex.spawn(async move {
                for _ in 0..3 {
                    log.borrow_mut().push(i);
                    yield_now().await;
                }
            });
        }
        ex.run_until_stalled();
        assert!(ex.is_idle());
        Rc::try_unwrap(log).unwrap().into_inner()
    }

    #[test]
    fn interleaving_is_seed_deterministic() {
        let a = poll_order(42);
        let b = poll_order(42);
        assert_eq!(a, b, "same seed must replay the identical schedule");
        assert_eq!(a.len(), 30);
        let c = poll_order(99);
        assert_ne!(
            a, c,
            "different seed should explore a different interleaving"
        );
    }

    #[test]
    fn step_budget_exceeded_is_reported() {
        let mut ex = SimExecutor::from_seed(7);
        // A task that never completes.
        ex.spawn(async {
            loop {
                yield_now().await;
            }
        });
        assert_eq!(ex.run_until(|| false, 5), RunOutcome::BudgetExceeded);
        assert_eq!(ex.step_count(), 5);
    }

    #[test]
    fn run_until_predicate_and_stall() {
        // Predicate met.
        let done = Rc::new(RefCell::new(false));
        let mut ex = SimExecutor::from_seed(1);
        {
            let done = done.clone();
            ex.spawn(async move {
                yield_now().await;
                *done.borrow_mut() = true;
            });
        }
        let d = done.clone();
        assert_eq!(
            ex.run_until(move || *d.borrow(), 100),
            RunOutcome::PredicateMet
        );
        assert!(*done.borrow());

        // Stall: nothing spawned, predicate never true.
        let mut ex = SimExecutor::from_seed(1);
        assert_eq!(ex.run_until(|| false, 100), RunOutcome::Stalled);
    }

    #[test]
    fn clear_tasks_drops_in_flight_work() {
        let mut ex = SimExecutor::from_seed(3);
        ex.spawn(async {
            loop {
                yield_now().await;
            }
        });
        ex.step();
        assert!(!ex.is_idle());
        ex.clear_tasks();
        assert!(ex.is_idle());
    }
}
