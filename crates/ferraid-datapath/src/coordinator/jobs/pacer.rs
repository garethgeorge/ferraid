//! Foreground guest I/O activity tracker and cooperative pacer for background
//! storage sweeps (`rebuild`, `sync_parity`, `clear`, `scrub`, `verify`).
//!
//! Kept as a child of `coordinator::jobs` so [`BackgroundJob`]'s `waker` field
//! remains encapsulated inside `jobs/`.

use std::cell::Cell;
use std::future::Future;
use std::pin::Pin;
use std::rc::Rc;
use std::sync::Arc;
use std::task::{Context, Poll};
use std::time::{Duration, Instant};

use ferraid_core::layout::SWEEP_CHUNK_BYTES;

use super::super::mailbox::{DoorbellWakeFuture, EventfdDoorbell, wake_doorbell};
use super::BackgroundJob;

/// Reduced background sweep step budget (64 KiB vs 256 KiB idle) while
/// foreground guest I/O is active or recently active, shrinking stripe-lock
/// contention and per-step disk queue bursts.
pub(crate) const THROTTLED_STEP_BYTES: u64 = 64 * 1024;
/// Cooldown window after the last foreground guest I/O completes during which
/// background sweeps remain paced (bridges gaps in synchronous QD=1 bursts).
pub(crate) const GUEST_ACTIVITY_WINDOW: Duration = Duration::from_millis(100);
/// Bounded cooperative pause between throttled background steps while
/// foreground guest I/O is active/recent, yielding the coordinator loop so
/// incoming guest I/Os drain promptly without starving background progress.
pub(crate) const GUEST_ACTIVE_STEP_PAUSE: Duration = Duration::from_millis(2);

/// Single-threaded foreground guest I/O activity tracker owned by
/// [`super::JobRegistry`] to pace cooperative background sweeps (`rebuild`,
/// `scrub`, `verify`).
///
/// Zero-cost when idle (`inflight == 0 && last_completed.is_none()` requires
/// zero clock reads or timers) and zero clock reads while `inflight > 0`
/// (only records `Instant::now()` when `inflight` drains `1 -> 0`).
pub(crate) struct GuestIoActivity {
    inflight: Cell<u32>,
    pub(super) last_completed: Cell<Option<Instant>>,
    busy_window: Duration,
    step_pause: Duration,
}

impl GuestIoActivity {
    pub(crate) fn new() -> Self {
        Self::with_params(GUEST_ACTIVITY_WINDOW, GUEST_ACTIVE_STEP_PAUSE)
    }

    pub(crate) fn with_params(busy_window: Duration, step_pause: Duration) -> Self {
        Self {
            inflight: Cell::new(0),
            last_completed: Cell::new(None),
            busy_window,
            step_pause,
        }
    }

    /// Enter a foreground guest I/O request, returning an RAII guard that
    /// decrements `inflight` and starts the cooldown window when the last
    /// concurrent request completes.
    pub(crate) fn enter(self: &Rc<Self>) -> GuestIoGuard {
        let next = self.inflight.get().saturating_add(1);
        self.inflight.set(next);
        GuestIoGuard {
            activity: Rc::clone(self),
        }
    }

    /// True if any foreground guest I/O is currently in flight or completed
    /// within `busy_window` of `now`. Clears `last_completed` once expired so
    /// subsequent idle checks avoid calling `Instant::now()`.
    pub(crate) fn is_busy_at(&self, now: Instant) -> bool {
        if self.inflight.get() > 0 {
            return true;
        }
        let Some(last) = self.last_completed.get() else {
            return false;
        };
        if now.saturating_duration_since(last) < self.busy_window {
            true
        } else {
            self.last_completed.set(None);
            false
        }
    }

    /// True if foreground guest I/O is active or within `busy_window`.
    pub(crate) fn is_busy(&self) -> bool {
        if self.inflight.get() > 0 {
            return true;
        }
        if self.last_completed.get().is_none() {
            return false;
        }
        self.is_busy_at(Instant::now())
    }

    /// Per-step byte budget (`SWEEP_CHUNK_BYTES` when idle,
    /// `THROTTLED_STEP_BYTES` while guest I/O is active/recent).
    pub(crate) fn step_bytes(&self) -> u64 {
        if self.is_busy() {
            THROTTLED_STEP_BYTES
        } else {
            SWEEP_CHUNK_BYTES
        }
    }

    /// Bounded cooperative pause after a non-terminal step, or `None` when
    /// foreground guest I/O is idle (full speed).
    pub(crate) fn pause_duration(&self) -> Option<Duration> {
        if !self.step_pause.is_zero() && self.is_busy() {
            Some(self.step_pause)
        } else {
            None
        }
    }
}

/// RAII token tracking one active foreground guest I/O on `ferraid-coord`.
pub(crate) struct GuestIoGuard {
    activity: Rc<GuestIoActivity>,
}

impl Drop for GuestIoGuard {
    fn drop(&mut self) {
        let next = self.activity.inflight.get().saturating_sub(1);
        self.activity.inflight.set(next);
        if next == 0 {
            self.activity.last_completed.set(Some(Instant::now()));
        }
    }
}

/// Guest-activity-aware pacer passed into [`super::drive_step_job`] and
/// [`super::drive_checkpointed_steps`] for `rebuild`, `sync_parity`, `clear`,
/// `scrub`, and `verify`.
pub(crate) struct JobPacer {
    activity: Rc<GuestIoActivity>,
    doorbell: Option<Arc<EventfdDoorbell>>,
}

impl JobPacer {
    pub(crate) fn new(activity: Rc<GuestIoActivity>, doorbell: Arc<EventfdDoorbell>) -> Self {
        Self {
            activity,
            doorbell: Some(doorbell),
        }
    }

    #[cfg(test)]
    pub(crate) fn new_without_doorbell(activity: Rc<GuestIoActivity>) -> Self {
        Self {
            activity,
            doorbell: None,
        }
    }

    pub(crate) fn step_bytes(&self) -> u64 {
        self.activity.step_bytes()
    }

    /// Yield for a bounded cooperative pause between non-terminal background
    /// steps while foreground guest I/O is active/recent. Returns immediately
    /// (zero timer overhead) when idle, and wakes immediately on `pause`,
    /// `cancel`, or `shutdown`.
    pub(crate) async fn wait_if_busy(&self, job: &BackgroundJob, shutdown: &Cell<bool>) {
        if job.is_cancelled() || job.is_paused() || job.is_preempted() || shutdown.get() {
            return;
        }
        let Some(dur) = self.activity.pause_duration() else {
            return;
        };

        enum PaceTimer {
            WithDoorbell(DoorbellWakeFuture<smol::Timer>),
            Plain(smol::Timer),
        }

        struct ThrottleWait<'a> {
            job: &'a BackgroundJob,
            shutdown: &'a Cell<bool>,
            timer: PaceTimer,
        }

        impl Drop for ThrottleWait<'_> {
            fn drop(&mut self) {
                let _ = self.job.waker.take();
            }
        }

        impl Future for ThrottleWait<'_> {
            type Output = ();

            fn poll(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<()> {
                if self.job.is_cancelled()
                    || self.job.is_paused()
                    || self.job.is_preempted()
                    || self.shutdown.get()
                {
                    return Poll::Ready(());
                }
                let ready = match &mut self.timer {
                    PaceTimer::WithDoorbell(t) => Pin::new(t).poll(cx).is_ready(),
                    PaceTimer::Plain(t) => Pin::new(t).poll(cx).is_ready(),
                };
                if ready {
                    Poll::Ready(())
                } else {
                    self.job.waker.set(Some(cx.waker().clone()));
                    Poll::Pending
                }
            }
        }

        let timer = match &self.doorbell {
            Some(db) => {
                PaceTimer::WithDoorbell(wake_doorbell(Arc::clone(db), smol::Timer::after(dur)))
            }
            None => PaceTimer::Plain(smol::Timer::after(dur)),
        };
        ThrottleWait {
            job,
            shutdown,
            timer,
        }
        .await;
    }
}
