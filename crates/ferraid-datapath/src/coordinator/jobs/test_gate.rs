//! Deterministic test-only step gate for background rebuild/clear/sync jobs.
//!
//! Kept as a child of `coordinator::jobs` so [`BackgroundJob`]'s `waker` and
//! `test_step_gate` fields remain encapsulated inside `jobs/`.

use std::cell::Cell;
use std::future::Future;
use std::pin::Pin;
use std::sync::{Arc, Condvar, Mutex};
use std::task::{Context, Poll, Waker};
use std::time::Duration;

use super::super::mailbox::EventfdDoorbell;
use super::BackgroundJob;

/// Deterministic test-only step gate allowing rebuild/clear control tests to
/// pause/cancel without racing against disk image size.
///
/// Unlike `BackgroundJob::request_pause`, holding this gate parks the driver
/// between step batches while keeping `paused == false` so tests can exercise
/// real `Pause` / `Resume` / `Cancel` RPC transitions deterministically.
#[derive(Clone)]
pub struct TestRebuildGate {
    inner: Arc<(Mutex<TestRebuildGateState>, Condvar)>,
}

struct TestRebuildGateState {
    remaining_steps: u64,
    parked_count: u64,
    waiter: Option<(Waker, Arc<EventfdDoorbell>)>,
}

impl std::fmt::Debug for TestRebuildGate {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("TestRebuildGate(..)")
    }
}

impl TestRebuildGate {
    /// Create a gate held before the first rebuild step (budget = 0).
    pub fn new_held() -> Self {
        Self::new_with_steps(0)
    }

    /// Create a gate permitting `steps` rebuild steps before parking.
    pub fn new_with_steps(steps: u64) -> Self {
        Self {
            inner: Arc::new((
                Mutex::new(TestRebuildGateState {
                    remaining_steps: steps,
                    parked_count: 0,
                    waiter: None,
                }),
                Condvar::new(),
            )),
        }
    }

    /// Reset budget to 0 so the next rebuild step parks until cancelled,
    /// paused, shut down, or released.
    pub fn hold(&self) {
        let mut st = self.inner.0.lock().unwrap_or_else(|e| e.into_inner());
        st.remaining_steps = 0;
    }

    /// Lift the gate so rebuild steps proceed freely and wake any parked task.
    pub fn release(&self) {
        let waiter = {
            let mut st = self.inner.0.lock().unwrap_or_else(|e| e.into_inner());
            st.remaining_steps = u64::MAX;
            st.waiter.take()
        };
        if let Some((waker, doorbell)) = waiter {
            waker.wake();
            doorbell.ring();
        }
    }

    /// Block the calling test thread until the rebuild driver has parked at
    /// this gate at least `target` times.
    pub fn wait_parked(&self, target: u64) {
        let (lock, cv) = &*self.inner;
        let guard = lock.lock().unwrap_or_else(|e| e.into_inner());
        let (guard, timeout) = cv
            .wait_timeout_while(guard, Duration::from_secs(30), |st| {
                st.parked_count < target
            })
            .unwrap_or_else(|e| e.into_inner());
        assert!(
            !timeout.timed_out() || guard.parked_count >= target,
            "timed out waiting for rebuild gate to park (target={target}, parked={})",
            guard.parked_count
        );
    }

    async fn wait_for_step(
        &self,
        job: &BackgroundJob,
        shutdown: &Cell<bool>,
        doorbell: &Arc<EventfdDoorbell>,
    ) {
        struct WaitForStep<'a> {
            gate: &'a TestRebuildGate,
            job: &'a BackgroundJob,
            shutdown: &'a Cell<bool>,
            doorbell: &'a Arc<EventfdDoorbell>,
            counted_park: bool,
        }

        impl Drop for WaitForStep<'_> {
            fn drop(&mut self) {
                let mut st = self.gate.inner.0.lock().unwrap_or_else(|e| e.into_inner());
                st.waiter = None;
            }
        }

        impl Future for WaitForStep<'_> {
            type Output = ();

            fn poll(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<()> {
                if self.job.is_cancelled()
                    || self.job.is_paused()
                    || self.job.is_preempted()
                    || self.shutdown.get()
                {
                    let mut st = self.gate.inner.0.lock().unwrap_or_else(|e| e.into_inner());
                    st.waiter = None;
                    return Poll::Ready(());
                }
                let notify = {
                    let mut st = self.gate.inner.0.lock().unwrap_or_else(|e| e.into_inner());
                    if st.remaining_steps > 0 {
                        if st.remaining_steps != u64::MAX {
                            st.remaining_steps -= 1;
                        }
                        st.waiter = None;
                        return Poll::Ready(());
                    }
                    st.waiter = Some((cx.waker().clone(), Arc::clone(self.doorbell)));
                    if !self.counted_park {
                        self.counted_park = true;
                        st.parked_count += 1;
                        true
                    } else {
                        false
                    }
                };
                self.job.waker.set(Some(cx.waker().clone()));
                if notify {
                    self.gate.inner.1.notify_all();
                }
                Poll::Pending
            }
        }

        WaitForStep {
            gate: self,
            job,
            shutdown,
            doorbell,
            counted_park: false,
        }
        .await;
    }
}

impl BackgroundJob {
    pub(crate) fn set_test_step_gate(&self, gate: Option<(TestRebuildGate, Arc<EventfdDoorbell>)>) {
        *self.test_step_gate.borrow_mut() = gate;
    }

    pub(super) async fn wait_if_test_gated(&self, shutdown: &Cell<bool>) {
        let Some((gate, doorbell)) = self.test_step_gate.borrow().clone() else {
            return;
        };
        gate.wait_for_step(self, shutdown, &doorbell).await;
    }
}
