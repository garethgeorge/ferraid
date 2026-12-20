//! A cooperative async mutex (single permit, no payload).
//!
//! `lock()` yields an RAII [`AsyncMutexGuard`]; dropping the guard releases the
//! mutex and wakes the next waiter. Unlike `std::sync::Mutex<T>` it carries no
//! data — it provides mutual exclusion over a *critical section*, the way
//! `tokio::sync::Mutex<()>` is sometimes used (and the way this crate's
//! [`crate::sync::range_lock`] provides exclusion without owning what it protects).
//!
//! The intent log uses it to serialize every bitmap/header persist so that
//! concurrent read-modify-writes of the same page cannot clobber each other,
//! and so no caller observes a dirty bit before the flush that made it durable
//! completes (the mark-durability contract in [`crate::intent`]). It stays a
//! bare mutex rather than a `Mutex<State>` because the log's zero-IO fast path
//! reads its bitmap *without* holding the mutex — the protected state must stay
//! independently borrowable, so the critical section is coarser than any single
//! state access.
//!
//! **Why not `smol`/`async-lock`'s `Mutex`.** The workspace already depends on
//! `smol`, but its async `Mutex` (re-exported from `async-lock`) reads the wall
//! clock (`Instant::now()` / `elapsed() > 500µs`) inside its acquire poll to
//! switch fairness strategy — non-deterministic under the seed-replay
//! `SimExecutor`, so it is banned in this pure core. (`async-lock`'s
//! `Semaphore`/`RwLock` are clock-free but add a heavy transitive dependency for
//! no gain at this contention, and none of them offers the interval lock that
//! `range_lock` needs.) Hence this small hand-rolled primitive.
//!
//! Single-threaded cooperative model: interior `RefCell`, `&self` methods, no
//! borrow held across a suspension point. Release wakes all waiters, which
//! re-race for the permit.

use std::future::Future;
use std::pin::Pin;
use std::task::{Context, Poll};

use super::waiters::WaitCell;

pub struct AsyncMutex {
    /// True while the mutex is locked.
    inner: WaitCell<bool>,
}

impl AsyncMutex {
    pub fn new() -> Self {
        Self {
            inner: WaitCell::new(false),
        }
    }

    /// Lock the mutex, waiting (waker-parked) if it is held. The returned
    /// future resolves to a guard whose drop releases the mutex.
    pub fn lock(&self) -> Lock<'_> {
        Lock {
            mutex: self,
            waiter_id: None,
        }
    }

    /// Release the mutex and wake every waiter (they re-race). Called only by
    /// [`AsyncMutexGuard::drop`].
    fn unlock(&self) {
        self.inner.mutate_and_wake_all(|held| {
            debug_assert!(*held);
            *held = false;
        });
    }
}

impl Default for AsyncMutex {
    fn default() -> Self {
        Self::new()
    }
}

/// RAII lock guard. Dropping it releases the mutex and wakes the next waiter.
pub struct AsyncMutexGuard<'a> {
    mutex: &'a AsyncMutex,
}

impl Drop for AsyncMutexGuard<'_> {
    fn drop(&mut self) {
        self.mutex.unlock();
    }
}

/// Future that resolves once the mutex is held. Cancel-safe: dropping it while
/// parked deregisters the waiter, and it never leaves the mutex held on a
/// cancelled poll because it flips `held` only at the instant it resolves
/// `Ready` (handing ownership straight to the [`AsyncMutexGuard`]).
pub struct Lock<'a> {
    mutex: &'a AsyncMutex,
    waiter_id: Option<u64>,
}

impl<'a> Future for Lock<'a> {
    type Output = AsyncMutexGuard<'a>;

    fn poll(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<AsyncMutexGuard<'a>> {
        let this = &mut *self;
        this.mutex
            .inner
            .poll_acquire(&mut this.waiter_id, cx, |held| {
                if !*held {
                    *held = true;
                    Some(AsyncMutexGuard { mutex: this.mutex })
                } else {
                    None
                }
            })
    }
}

impl Drop for Lock<'_> {
    fn drop(&mut self) {
        self.mutex.inner.unpark(&mut self.waiter_id);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;
    use std::rc::Rc;
    use std::sync::Arc;
    use std::task::{Wake, Waker};

    #[test]
    fn lock_is_exclusive_and_released_on_drop() {
        let m = AsyncMutex::new();
        let waker = Waker::noop();
        let mut cx = Context::from_waker(waker);

        // First lock resolves immediately.
        let mut a = Box::pin(m.lock());
        let guard = match a.as_mut().poll(&mut cx) {
            Poll::Ready(g) => g,
            Poll::Pending => panic!("first lock should be ready"),
        };

        // A second lock parks while the guard is held.
        let mut b = Box::pin(m.lock());
        assert!(matches!(b.as_mut().poll(&mut cx), Poll::Pending));

        // Releasing (drop) frees it; the waiter now resolves.
        drop(guard);
        assert!(matches!(b.as_mut().poll(&mut cx), Poll::Ready(_)));
    }

    #[test]
    fn cancelled_waiter_deregisters_and_leaves_mutex_free() {
        let m = Rc::new(AsyncMutex::new());
        let waker = Waker::noop();
        let mut cx = Context::from_waker(waker);

        let mut a = Box::pin(m.lock());
        let guard = match a.as_mut().poll(&mut cx) {
            Poll::Ready(g) => g,
            Poll::Pending => panic!("ready"),
        };

        // Park a waiter, then cancel it by dropping the future.
        let mut b = Box::pin(m.lock());
        assert!(matches!(b.as_mut().poll(&mut cx), Poll::Pending));
        assert_eq!(m.inner.waiter_count(), 1);
        drop(b);
        assert_eq!(m.inner.waiter_count(), 0);

        // The mutex was never leaked to the cancelled waiter.
        drop(guard);
        let mut c = Box::pin(m.lock());
        assert!(matches!(c.as_mut().poll(&mut cx), Poll::Ready(_)));
    }

    #[test]
    fn reentrant_waker_polls_and_drops_without_refcell_panic() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        struct SlotWaker(usize);
        impl Wake for SlotWaker {
            fn wake(self: Arc<Self>) {
                CALLBACKS.with(|cbs| {
                    let cb = cbs.borrow_mut()[self.0].take();
                    if let Some(f) = cb {
                        f();
                    }
                });
            }
        }
        struct CountingWaker(Arc<AtomicUsize>);
        impl Wake for CountingWaker {
            fn wake(self: Arc<Self>) {
                self.0.fetch_add(1, Ordering::SeqCst);
            }
        }

        type WakeCb = Box<dyn FnOnce()>;
        thread_local! {
            static CALLBACKS: RefCell<Vec<Option<WakeCb>>> = const { RefCell::new(Vec::new()) };
            static HELD_D: RefCell<Option<AsyncMutexGuard<'static>>> = const { RefCell::new(None) };
        }

        let m: &'static AsyncMutex = Box::leak(Box::new(AsyncMutex::new()));
        let mut a = Box::pin(m.lock());
        let ga = match a.as_mut().poll(&mut Context::from_waker(Waker::noop())) {
            Poll::Ready(g) => g,
            Poll::Pending => panic!("initial lock must acquire"),
        };

        let mut b = Box::pin(m.lock());
        let mut c = Box::pin(m.lock());
        let mut d = Box::pin(m.lock());

        let wb = Waker::from(Arc::new(SlotWaker(0)));
        let wc = Waker::from(Arc::new(SlotWaker(1)));
        let wd = Waker::from(Arc::new(SlotWaker(2)));
        assert!(b.as_mut().poll(&mut Context::from_waker(&wb)).is_pending());
        assert!(c.as_mut().poll(&mut Context::from_waker(&wc)).is_pending());
        assert!(d.as_mut().poll(&mut Context::from_waker(&wd)).is_pending());
        assert_eq!(m.inner.waiter_count(), 3);

        let nested_wakes = Arc::new(AtomicUsize::new(0));
        let nested_wakes_cb = Arc::clone(&nested_wakes);
        let cb_b: Box<dyn FnOnce()> = Box::new(move || {
            let gb = match b.as_mut().poll(&mut Context::from_waker(&wb)) {
                Poll::Ready(g) => g,
                Poll::Pending => panic!("b must acquire inside inline wake"),
            };
            let mut e = Box::pin(m.lock());
            let we = Waker::from(Arc::new(CountingWaker(Arc::clone(&nested_wakes_cb))));
            assert!(e.as_mut().poll(&mut Context::from_waker(&we)).is_pending());
            drop(gb);
            assert_eq!(nested_wakes_cb.load(Ordering::SeqCst), 1);
        });
        let cb_c: Box<dyn FnOnce()> = Box::new(move || {
            drop(c);
        });
        let cb_d: Box<dyn FnOnce()> = Box::new(move || {
            let gd = match d.as_mut().poll(&mut Context::from_waker(&wd)) {
                Poll::Ready(g) => g,
                Poll::Pending => panic!("d must acquire inside inline wake"),
            };
            HELD_D.with(|slot| *slot.borrow_mut() = Some(gd));
        });

        CALLBACKS.with(|cbs| {
            *cbs.borrow_mut() = vec![Some(cb_b), Some(cb_c), Some(cb_d)];
        });

        drop(ga);
        assert_eq!(nested_wakes.load(Ordering::SeqCst), 1);
        assert!(m.inner.with_state(|held| *held));
        assert_eq!(m.inner.waiter_count(), 0);

        HELD_D.with(|slot| drop(slot.borrow_mut().take()));
        assert!(!m.inner.with_state(|held| *held));
        assert_eq!(m.inner.waiter_count(), 0);
    }
}
