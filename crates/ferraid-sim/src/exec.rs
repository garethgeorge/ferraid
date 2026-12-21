//! `SimExecutor`: a single-threaded, deterministic task executor.
//!
//! Each [`SimExecutor::step`] picks a runnable task using a *seeded* RNG so
//! the same master seed replays the identical schedule and different seeds
//! explore different interleavings of concurrent device operations.
//!
//! By default (`reentrant = true`), cross-task `Waker::wake` / `wake_by_ref`
//! calls randomly poll the awakened task *inline* (re-entrantly, bounded to
//! [`MAX_INLINE_REENTRANT_DEPTH`] nested levels) using the same seeded RNG.
//! This mirrors real synchronous/inline waker paths and immediately catches
//! `RefCell` borrows erroneously held across `waker.wake()` (`P0-4` / `F3`).
//! Already-borrowed self-wakes (such as [`yield_now`]) and active-stack cycles
//! cleanly fall back to the deferred ready flag, and every inline poll is
//! counted against the `step` counter and [`SimExecutor::run_until`] budget.

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::future::Future;
use std::pin::Pin;
use std::rc::Rc;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::task::{Context, Poll, Wake, Waker};

use rand::Rng;
use rand_chacha::ChaCha8Rng;

use crate::seed;

/// Maximum nested inline re-entrant wake depth per outer [`SimExecutor::step`].
pub const MAX_INLINE_REENTRANT_DEPTH: usize = 4;

/// Probability that an eligible cross-task wake polls the target task inline.
const INLINE_WAKE_PROBABILITY: f64 = 0.5;

/// Monotonic instance ID so a waker only ever triggers inline waking on the
/// exact [`SimExecutor`] that created it (never influences RNG or ordering).
static NEXT_EXEC_ID: AtomicU64 = AtomicU64::new(1);

thread_local! {
    /// Currently stepping executor on this thread, enabling safe (zero-`unsafe`)
    /// `Send + Sync` [`FlagWaker`]s to perform inline re-entrant polls on the
    /// single-threaded executor.
    static ACTIVE_EXEC: RefCell<Option<Rc<RefCell<ExecState>>>> = const { RefCell::new(None) };
}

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

struct TaskInner {
    future: Option<Pin<Box<dyn Future<Output = ()>>>>,
    ready: Arc<AtomicBool>,
    waker: Waker,
}

struct ExecState {
    exec_id: u64,
    tasks: BTreeMap<TaskId, Rc<RefCell<TaskInner>>>,
    next_id: u64,
    rng: ChaCha8Rng,
    step: u64,
    reentrant: bool,
    reentrant_depth: usize,
    reentrant_polls: u64,
    step_limit: Option<u64>,
}

/// RAII guard binding `ACTIVE_EXEC` for the duration of one `step()` and
/// restoring the prior slot even across panics.
struct ActiveExecGuard {
    prev: Option<Rc<RefCell<ExecState>>>,
}

impl ActiveExecGuard {
    fn enter(state: Rc<RefCell<ExecState>>) -> Self {
        let prev = ACTIVE_EXEC.with(|cell| cell.borrow_mut().replace(state));
        Self { prev }
    }
}

impl Drop for ActiveExecGuard {
    fn drop(&mut self) {
        ACTIVE_EXEC.with(|cell| {
            *cell.borrow_mut() = self.prev.take();
        });
    }
}

/// RAII guard decrementing `reentrant_depth` on return or unwind.
struct DepthGuard(Rc<RefCell<ExecState>>);

impl Drop for DepthGuard {
    fn drop(&mut self) {
        self.0.borrow_mut().reentrant_depth -= 1;
    }
}

/// RAII guard capping total steps (outer + inline) during `run_until`.
struct StepLimitGuard {
    state: Rc<RefCell<ExecState>>,
    prev: Option<u64>,
}

impl StepLimitGuard {
    fn enter(state: Rc<RefCell<ExecState>>, limit: u64) -> Self {
        let prev = {
            let mut st = state.borrow_mut();
            let prev = st.step_limit;
            st.step_limit = Some(prev.map_or(limit, |p| p.min(limit)));
            prev
        };
        Self { state, prev }
    }
}

impl Drop for StepLimitGuard {
    fn drop(&mut self) {
        self.state.borrow_mut().step_limit = self.prev;
    }
}

/// RAII guard that removes a task from `ExecState::tasks` and drops its future
/// if `Future::poll` unwinds, preventing a panicked future from ever being
/// re-polled after `catch_unwind` (`F-7`).
struct RemoveOnPanic<'a> {
    exec_state: &'a Rc<RefCell<ExecState>>,
    id: TaskId,
    task_rc: &'a Rc<RefCell<TaskInner>>,
    armed: bool,
}

impl Drop for RemoveOnPanic<'_> {
    fn drop(&mut self) {
        if !self.armed {
            return;
        }
        self.exec_state.borrow_mut().tasks.remove(&self.id);
        let dropped_fut = self
            .task_rc
            .try_borrow_mut()
            .ok()
            .and_then(|mut t| t.future.take());
        drop(dropped_fut);
    }
}

/// Poll `task_rc` once, returning `true` if the task completed.
///
/// Drops both the task's `RefCell` borrow and the executor's `RefCell` borrow
/// before dropping a completed future (whose `Drop` may itself wake peers).
fn poll_task(
    exec_state: &Rc<RefCell<ExecState>>,
    id: TaskId,
    task_rc: &Rc<RefCell<TaskInner>>,
) -> bool {
    let mut panic_guard = RemoveOnPanic {
        exec_state,
        id,
        task_rc,
        armed: true,
    };
    let completed_fut = {
        let Ok(mut task) = task_rc.try_borrow_mut() else {
            panic_guard.armed = false;
            return false;
        };
        // Clear before polling so a self-wake during the poll re-arms the task.
        task.ready.store(false, Ordering::Release);
        let waker = task.waker.clone();
        let fut = task
            .future
            .as_mut()
            .expect("scheduled task must hold an active future");
        let mut cx = Context::from_waker(&waker);
        match fut.as_mut().poll(&mut cx) {
            Poll::Ready(()) => task.future.take(),
            Poll::Pending => {
                panic_guard.armed = false;
                return false;
            }
        }
    };
    panic_guard.armed = false;

    {
        let mut st = exec_state.borrow_mut();
        st.tasks.remove(&id);
    }
    drop(completed_fut);
    true
}

/// Waker payload: flips a task's ready-flag on wake and, when inline
/// re-entrant waking is active on the current thread, randomly polls an
/// unborrowed target task synchronously within the recursion and step bounds.
struct FlagWaker {
    ready: Arc<AtomicBool>,
    exec_id: u64,
    task_id: TaskId,
}

impl FlagWaker {
    fn wake_inner(&self) {
        self.ready.store(true, Ordering::Release);
        if std::thread::panicking() {
            return;
        }

        let maybe_poll = ACTIVE_EXEC.with(|cell| {
            let active = cell.borrow().clone()?;
            let mut st = active.try_borrow_mut().ok()?;
            if st.exec_id != self.exec_id
                || !st.reentrant
                || st.reentrant_depth >= MAX_INLINE_REENTRANT_DEPTH
                || st.step_limit.is_some_and(|limit| st.step >= limit)
            {
                return None;
            }
            let target_rc = st.tasks.get(&self.task_id)?.clone();
            // Skip tasks already borrowed on this call stack (e.g. `yield_now()`
            // self-wakes or A -> B -> A cycles) and already-completed tasks
            // BEFORE consuming scheduler RNG or step budget.
            {
                let guard = target_rc.try_borrow_mut().ok()?;
                guard.future.as_ref()?;
            }
            if !st.rng.random_bool(INLINE_WAKE_PROBABILITY) {
                return None;
            }
            st.step += 1;
            st.reentrant_depth += 1;
            st.reentrant_polls += 1;
            drop(st);
            Some((active, target_rc))
        });

        if let Some((active, target_rc)) = maybe_poll {
            let _depth = DepthGuard(Rc::clone(&active));
            poll_task(&active, self.task_id, &target_rc);
        }
    }
}

impl Wake for FlagWaker {
    fn wake(self: Arc<Self>) {
        self.wake_inner();
    }
    fn wake_by_ref(self: &Arc<Self>) {
        self.wake_inner();
    }
}

/// Deterministic single-threaded executor. See the module docs.
pub struct SimExecutor {
    state: Rc<RefCell<ExecState>>,
}

impl SimExecutor {
    /// Build an executor whose scheduler draws from `rng` with bounded inline
    /// re-entrant waking enabled by default (`F3`).
    pub fn new(rng: ChaCha8Rng) -> Self {
        Self {
            state: Rc::new(RefCell::new(ExecState {
                exec_id: NEXT_EXEC_ID.fetch_add(1, Ordering::Relaxed),
                tasks: BTreeMap::new(),
                next_id: 0,
                rng,
                step: 0,
                reentrant: true,
                reentrant_depth: 0,
                reentrant_polls: 0,
                step_limit: None,
            })),
        }
    }

    /// Convenience: derive the scheduler stream from a master seed.
    pub fn from_seed(master: u64) -> Self {
        Self::new(seed::substream(master, "executor.scheduler"))
    }

    /// Enable or disable bounded inline re-entrant waking (default: `true`).
    pub fn set_reentrant(&mut self, enabled: bool) {
        self.state.borrow_mut().reentrant = enabled;
    }

    /// Whether bounded inline re-entrant waking is currently enabled.
    pub fn is_reentrant(&self) -> bool {
        self.state.borrow().reentrant
    }

    /// Total number of inline re-entrant polls performed by this executor so far.
    pub fn reentrant_poll_count(&self) -> u64 {
        self.state.borrow().reentrant_polls
    }

    /// Spawn a future. It becomes immediately runnable and is polled for the
    /// first time on a later [`step`](Self::step).
    pub fn spawn(&mut self, fut: impl Future<Output = ()> + 'static) -> TaskId {
        let mut st = self.state.borrow_mut();
        let id = TaskId(st.next_id);
        st.next_id += 1;
        let ready = Arc::new(AtomicBool::new(true));
        let waker = Waker::from(Arc::new(FlagWaker {
            ready: ready.clone(),
            exec_id: st.exec_id,
            task_id: id,
        }));
        st.tasks.insert(
            id,
            Rc::new(RefCell::new(TaskInner {
                future: Some(Box::pin(fut)),
                ready,
                waker,
            })),
        );
        id
    }

    /// Poll one runnable task, chosen via the scheduler RNG (plus any bounded
    /// inline re-entrant polls triggered by cross-task wakes). Returns
    /// [`StepOutcome::Idle`] without advancing the counter when nothing is
    /// runnable.
    pub fn step(&mut self) -> StepOutcome {
        let (id, task_rc) = {
            let mut st = self.state.borrow_mut();
            // Deterministic candidate order (BTreeMap yields sorted TaskIds).
            let runnable: Vec<TaskId> = st
                .tasks
                .iter()
                .filter(|(_, t)| t.borrow().ready.load(Ordering::Acquire))
                .map(|(id, _)| *id)
                .collect();
            if runnable.is_empty() {
                return StepOutcome::Idle;
            }
            let id = runnable[st.rng.random_range(0..runnable.len())];
            st.step += 1;
            let task_rc = Rc::clone(st.tasks.get(&id).expect("picked task exists"));
            (id, task_rc)
        };

        let _active = ActiveExecGuard::enter(Rc::clone(&self.state));
        if poll_task(&self.state, id, &task_rc) {
            StepOutcome::Completed(id)
        } else {
            StepOutcome::Polled(id)
        }
    }

    /// Step until no task is runnable. Returns the total number of polls taken
    /// (including any inline re-entrant polls).
    pub fn run_until_stalled(&mut self) -> u64 {
        let start = self.step_count();
        while !matches!(self.step(), StepOutcome::Idle) {}
        self.step_count() - start
    }

    /// Step until `pred` returns true, at most `budget` total polls (counting
    /// both outer `step()` polls and inline re-entrant polls).
    ///
    /// `pred` is checked before each step and once more if the executor
    /// stalls. Distinguishes predicate satisfaction, stall (ran out of
    /// runnable work), and budget exhaustion.
    pub fn run_until(&mut self, mut pred: impl FnMut() -> bool, budget: u64) -> RunOutcome {
        let start_step = self.step_count();
        let limit = start_step.saturating_add(budget);
        let _limit_guard = StepLimitGuard::enter(Rc::clone(&self.state), limit);
        loop {
            if pred() {
                return RunOutcome::PredicateMet;
            }
            if self.step_count() - start_step >= budget {
                return RunOutcome::BudgetExceeded;
            }
            if matches!(self.step(), StepOutcome::Idle) {
                return if pred() {
                    RunOutcome::PredicateMet
                } else {
                    RunOutcome::Stalled
                };
            }
        }
    }

    /// True once every task has completed (or been cleared).
    pub fn is_idle(&self) -> bool {
        self.state.borrow().tasks.is_empty()
    }

    /// Number of polls performed so far (the logical "step" clock).
    pub fn step_count(&self) -> u64 {
        self.state.borrow().step
    }

    /// Crash semantics: drop every task future without completing it. Models a
    /// process kill where in-flight operations simply vanish.
    pub fn clear_tasks(&mut self) {
        let dropped: Vec<Rc<RefCell<TaskInner>>> = {
            let mut st = self.state.borrow_mut();
            std::mem::take(&mut st.tasks).into_values().collect()
        };
        drop(dropped);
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
    use std::cell::Cell;
    use std::future::poll_fn;
    use std::panic::{AssertUnwindSafe, catch_unwind};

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

    /// Ping-pong cross-task wake trace exercising randomized inline re-entrant waking.
    fn ping_pong_trace(seed: u64, reentrant: bool) -> (Vec<&'static str>, u64, u64) {
        let trace = Rc::new(RefCell::new(Vec::new()));
        let turn = Rc::new(Cell::new(0u32));
        let waiter_a: Rc<RefCell<Option<Waker>>> = Rc::new(RefCell::new(None));
        let waiter_b: Rc<RefCell<Option<Waker>>> = Rc::new(RefCell::new(None));

        let mut ex = SimExecutor::from_seed(seed);
        assert!(ex.is_reentrant(), "re-entrant waking must be on by default");
        ex.set_reentrant(reentrant);

        // Task A runs on even turns and wakes Task B after advancing the turn.
        {
            let trace = Rc::clone(&trace);
            let turn = Rc::clone(&turn);
            let wa = Rc::clone(&waiter_a);
            let wb = Rc::clone(&waiter_b);
            ex.spawn(async move {
                for expected in (0..24u32).step_by(2) {
                    poll_fn(|cx| {
                        if turn.get() == expected {
                            Poll::Ready(())
                        } else {
                            *wa.borrow_mut() = Some(cx.waker().clone());
                            Poll::Pending
                        }
                    })
                    .await;
                    trace.borrow_mut().push("A");
                    turn.set(expected + 1);
                    let w = wb.borrow_mut().take();
                    if let Some(w) = w {
                        w.wake();
                    }
                }
            });
        }

        // Task B runs on odd turns and wakes Task A after advancing the turn.
        {
            let trace = Rc::clone(&trace);
            let turn = Rc::clone(&turn);
            let wa = Rc::clone(&waiter_a);
            let wb = Rc::clone(&waiter_b);
            ex.spawn(async move {
                for expected in (1..24u32).step_by(2) {
                    poll_fn(|cx| {
                        if turn.get() == expected {
                            Poll::Ready(())
                        } else {
                            *wb.borrow_mut() = Some(cx.waker().clone());
                            Poll::Pending
                        }
                    })
                    .await;
                    trace.borrow_mut().push("B");
                    turn.set(expected + 1);
                    let w = wa.borrow_mut().take();
                    if let Some(w) = w {
                        w.wake();
                    }
                }
            });
        }

        ex.run_until_stalled();
        assert!(ex.is_idle());
        (
            Rc::try_unwrap(trace).unwrap().into_inner(),
            ex.reentrant_poll_count(),
            ex.step_count(),
        )
    }

    #[test]
    fn reentrant_waking_fires_and_is_seed_deterministic() {
        let (trace_a, reent_a, steps_a) = ping_pong_trace(0xF3_0001, true);
        let (trace_b, reent_b, steps_b) = ping_pong_trace(0xF3_0001, true);
        assert_eq!(trace_a.len(), 24);
        assert_eq!(trace_a, trace_b);
        assert_eq!(reent_a, reent_b);
        assert_eq!(steps_a, steps_b);
        assert!(
            reent_a > 0,
            "inline re-entrant waking must fire during cross-task wakes"
        );

        let (_, reent_off, _) = ping_pong_trace(0xF3_0001, false);
        assert_eq!(
            reent_off, 0,
            "disabling re-entrant waking must suppress inline polls"
        );
    }

    #[test]
    fn reentrant_waker_catches_refcell_borrow_held_across_wake() {
        // Models the P0-4 bug class: Task A holds a RefCell::borrow_mut() across
        // `waker.wake()` while waking Task B, which borrows the same RefCell on
        // poll. Inline re-entrant waking must catch this immediately with a
        // BorrowMutError panic.
        let caught = catch_unwind(AssertUnwindSafe(|| {
            let shared: Rc<RefCell<(u32, Option<Waker>)>> = Rc::new(RefCell::new((0, None)));
            let mut ex = SimExecutor::from_seed(0xBAD_0001);

            // Task B: parks on `shared`, then mutably borrows `shared` on resume.
            {
                let shared = Rc::clone(&shared);
                ex.spawn(async move {
                    for round in 1..=64u32 {
                        poll_fn(|cx| {
                            let mut st = shared.borrow_mut();
                            if st.0 >= round {
                                Poll::Ready(())
                            } else {
                                st.1 = Some(cx.waker().clone());
                                Poll::Pending
                            }
                        })
                        .await;
                    }
                });
            }

            // Task A: BUGGILY holds `borrow_mut()` across `w.wake()`.
            {
                let shared = Rc::clone(&shared);
                ex.spawn(async move {
                    for round in 1..=64u32 {
                        yield_now().await;
                        let mut st = shared.borrow_mut();
                        st.0 = round;
                        if let Some(w) = st.1.take() {
                            // BUG: `st` (RefMut) is still held across wake()!
                            w.wake();
                        }
                    }
                });
            }

            ex.run_until_stalled();
        }));

        assert!(
            caught.is_err(),
            "SimExecutor's default inline re-entrant waker must panic on a RefCell borrow held across wake()"
        );

        // Thread-local ACTIVE_EXEC must have unwound cleanly so subsequent
        // executors on this thread continue to work normally.
        let mut ex = SimExecutor::from_seed(123);
        ex.spawn(async {
            yield_now().await;
        });
        ex.run_until_stalled();
        assert!(ex.is_idle());
    }

    #[test]
    fn reentrant_recursion_depth_is_bounded() {
        // Chain of 10 tasks where T_k wakes T_{k+1} inside poll().
        // Track live nested poll frames: 1 outer poll + at most
        // MAX_INLINE_REENTRANT_DEPTH inline frames.
        const CHAIN: usize = 10;
        let mut overall_max_frames = 0usize;
        for seed in 0..32u64 {
            let cur_frames = Rc::new(Cell::new(0usize));
            let max_frames = Rc::new(Cell::new(0usize));
            let ready_flags: Vec<Rc<Cell<bool>>> =
                (0..CHAIN).map(|_| Rc::new(Cell::new(false))).collect();
            let wakers: Vec<Rc<RefCell<Option<Waker>>>> =
                (0..CHAIN).map(|_| Rc::new(RefCell::new(None))).collect();

            let mut ex = SimExecutor::from_seed(0xD397_0000 + seed);
            for k in 0..CHAIN {
                let cur = Rc::clone(&cur_frames);
                let max = Rc::clone(&max_frames);
                let my_ready = Rc::clone(&ready_flags[k]);
                let my_waker = Rc::clone(&wakers[k]);
                let next_ready = ready_flags.get(k + 1).cloned();
                let next_waker = wakers.get(k + 1).cloned();
                ex.spawn(async move {
                    poll_fn(|cx| {
                        let d = cur.get() + 1;
                        cur.set(d);
                        if d > max.get() {
                            max.set(d);
                        }
                        let out = if k == 0 || my_ready.get() {
                            if let Some(nr) = &next_ready {
                                nr.set(true);
                            }
                            if let Some(nw) = &next_waker {
                                let w = nw.borrow_mut().take();
                                if let Some(w) = w {
                                    w.wake();
                                }
                            }
                            Poll::Ready(())
                        } else {
                            *my_waker.borrow_mut() = Some(cx.waker().clone());
                            Poll::Pending
                        };
                        cur.set(d - 1);
                        out
                    })
                    .await;
                });
            }
            // Let downstream tasks park first by spawning a kick-off trigger?
            // With randomized scheduling, across 32 seeds many chains park
            // before T0 fires; also check the depth ceiling unconditionally.
            ex.run_until_stalled();
            assert!(ex.is_idle());
            let mf = max_frames.get();
            assert!(
                mf <= 1 + MAX_INLINE_REENTRANT_DEPTH,
                "seed {seed}: observed {mf} nested poll frames, exceeding 1 + {MAX_INLINE_REENTRANT_DEPTH}"
            );
            overall_max_frames = overall_max_frames.max(mf);
        }
        assert!(
            overall_max_frames >= 2,
            "expected nested inline re-entrant polls across chain seeds, max frames was {overall_max_frames}"
        );
    }

    #[test]
    fn step_budget_counts_inline_reentrant_polls_exactly() {
        let mut saw_reentrant = false;
        for seed in 0..8u64 {
            let turn = Rc::new(Cell::new(0u64));
            let wa: Rc<RefCell<Option<Waker>>> = Rc::new(RefCell::new(None));
            let wb: Rc<RefCell<Option<Waker>>> = Rc::new(RefCell::new(None));
            let mut ex = SimExecutor::from_seed(0xB0D9_0000 + seed);

            {
                let turn = Rc::clone(&turn);
                let wa = Rc::clone(&wa);
                let wb = Rc::clone(&wb);
                ex.spawn(async move {
                    loop {
                        poll_fn(|cx| {
                            if turn.get().is_multiple_of(2) {
                                Poll::Ready(())
                            } else {
                                *wa.borrow_mut() = Some(cx.waker().clone());
                                Poll::Pending
                            }
                        })
                        .await;
                        turn.set(turn.get() + 1);
                        let w = wb.borrow_mut().take();
                        if let Some(w) = w {
                            w.wake();
                        }
                    }
                });
            }
            {
                let turn = Rc::clone(&turn);
                let wa = Rc::clone(&wa);
                let wb = Rc::clone(&wb);
                ex.spawn(async move {
                    loop {
                        poll_fn(|cx| {
                            if !turn.get().is_multiple_of(2) {
                                Poll::Ready(())
                            } else {
                                *wb.borrow_mut() = Some(cx.waker().clone());
                                Poll::Pending
                            }
                        })
                        .await;
                        turn.set(turn.get() + 1);
                        let w = wa.borrow_mut().take();
                        if let Some(w) = w {
                            w.wake();
                        }
                    }
                });
            }

            assert_eq!(ex.run_until(|| false, 17), RunOutcome::BudgetExceeded);
            assert_eq!(
                ex.step_count(),
                17,
                "step budget must count inline re-entrant polls without overshoot"
            );
            if ex.reentrant_poll_count() > 0 {
                saw_reentrant = true;
            }
        }
        assert!(
            saw_reentrant,
            "expected at least one inline re-entrant poll during budgeted ping-pong"
        );
    }

    #[test]
    fn waking_peer_from_destructor_during_unwind_does_not_abort() {
        struct WakeOnDrop(Option<Waker>);
        impl Drop for WakeOnDrop {
            fn drop(&mut self) {
                if let Some(w) = self.0.take() {
                    w.wake();
                }
            }
        }

        // Across 16 seeds, an unguarded inline wake (p = 0.5) would fire during
        // unwind with probability 1 - 2^-16 and double-panic abort the process.
        for seed in 0..16u64 {
            let parked = Rc::new(Cell::new(false));
            let in_unwind = Rc::new(Cell::new(false));
            let peer_resumed = Rc::new(Cell::new(false));
            let peer_waker: Rc<RefCell<Option<Waker>>> = Rc::new(RefCell::new(None));
            let mut ex = SimExecutor::from_seed(0xF6_0000 + seed);

            // Peer task: parks once; panics if polled while outer task is unwinding.
            {
                let parked = Rc::clone(&parked);
                let in_unwind = Rc::clone(&in_unwind);
                let peer_resumed = Rc::clone(&peer_resumed);
                let peer_waker = Rc::clone(&peer_waker);
                ex.spawn(async move {
                    poll_fn(|cx| {
                        if !parked.get() {
                            parked.set(true);
                            *peer_waker.borrow_mut() = Some(cx.waker().clone());
                            Poll::Pending
                        } else {
                            assert!(
                                !in_unwind.get(),
                                "peer must not be polled inline while unwinding"
                            );
                            peer_resumed.set(true);
                            Poll::Ready(())
                        }
                    })
                    .await;
                });
            }

            // Outer task: waits until peer is parked, arms WakeOnDrop, then panics.
            {
                let parked = Rc::clone(&parked);
                let in_unwind = Rc::clone(&in_unwind);
                let peer_waker = Rc::clone(&peer_waker);
                ex.spawn(async move {
                    while !parked.get() {
                        yield_now().await;
                    }
                    let _guard = WakeOnDrop(peer_waker.borrow_mut().take());
                    in_unwind.set(true);
                    panic!("deliberate unwind with WakeOnDrop armed");
                });
            }

            let caught = catch_unwind(AssertUnwindSafe(|| ex.run_until_stalled()));
            assert!(caught.is_err(), "outer task panic must unwind cleanly");
            in_unwind.set(false);
            // The wake issued in WakeOnDrop still armed the peer's ready flag.
            ex.run_until_stalled();
            assert!(
                peer_resumed.get(),
                "peer woken during unwind must still run on subsequent step"
            );
            assert!(ex.is_idle());
        }
    }

    #[test]
    fn panicked_task_is_removed_and_not_repolled_after_catch_unwind() {
        let polls = Rc::new(Cell::new(0u32));
        let survivor_ran = Rc::new(Cell::new(false));
        let mut ex = SimExecutor::from_seed(0xF7_0001);

        {
            let polls = Rc::clone(&polls);
            ex.spawn(async move {
                poll_fn(|cx| -> Poll<()> {
                    polls.set(polls.get() + 1);
                    // Self-wake right before panicking so a stale task left in
                    // `tasks` would remain runnable and be re-polled.
                    cx.waker().wake_by_ref();
                    panic!("deliberate task panic")
                })
                .await;
            });
        }
        {
            let survivor_ran = Rc::clone(&survivor_ran);
            ex.spawn(async move {
                yield_now().await;
                survivor_ran.set(true);
            });
        }

        let caught = catch_unwind(AssertUnwindSafe(|| ex.run_until_stalled()));
        assert!(caught.is_err());
        assert_eq!(polls.get(), 1);

        // Resuming the executor after catch_unwind must complete the survivor
        // and never re-poll the panicked task.
        ex.run_until_stalled();
        assert_eq!(polls.get(), 1, "panicked task must never be re-polled");
        assert!(survivor_ran.get(), "healthy survivor task must complete");
        assert!(ex.is_idle());
    }
}
