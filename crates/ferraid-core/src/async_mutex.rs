//! A cooperative async mutex (single permit, no payload).
//!
//! `lock()` yields an RAII [`AsyncMutexGuard`]; dropping the guard releases the
//! mutex and wakes the next waiter. Unlike `std::sync::Mutex<T>` it carries no
//! data — it provides mutual exclusion over a *critical section*, the way
//! `tokio::sync::Mutex<()>` is sometimes used (and the way this crate's
//! [`crate::range_lock`] provides exclusion without owning what it protects).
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

use std::cell::RefCell;
use std::future::Future;
use std::pin::Pin;
use std::task::{Context, Poll};

use crate::waiters::WaiterSet;

pub struct AsyncMutex {
    inner: RefCell<Inner>,
}

struct Inner {
    /// True while the mutex is locked.
    held: bool,
    waiters: WaiterSet,
}

impl AsyncMutex {
    pub fn new() -> Self {
        Self {
            inner: RefCell::new(Inner {
                held: false,
                waiters: WaiterSet::new(),
            }),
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
        let mut inner = self.inner.borrow_mut();
        inner.held = false;
        inner.waiters.wake_all();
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
        let mut inner = this.mutex.inner.borrow_mut();
        if !inner.held {
            inner.held = true;
            inner.waiters.unpark(&mut this.waiter_id);
            Poll::Ready(AsyncMutexGuard { mutex: this.mutex })
        } else {
            inner.waiters.park(&mut this.waiter_id, cx.waker());
            Poll::Pending
        }
    }
}

impl Drop for Lock<'_> {
    fn drop(&mut self) {
        self.mutex
            .inner
            .borrow_mut()
            .waiters
            .unpark(&mut self.waiter_id);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::rc::Rc;
    use std::task::{RawWaker, RawWakerVTable, Waker};

    fn noop_waker() -> Waker {
        fn no_op(_: *const ()) {}
        fn clone(_: *const ()) -> RawWaker {
            RawWaker::new(std::ptr::null(), &VTABLE)
        }
        static VTABLE: RawWakerVTable = RawWakerVTable::new(clone, no_op, no_op, no_op);
        unsafe { Waker::from_raw(RawWaker::new(std::ptr::null(), &VTABLE)) }
    }

    #[test]
    fn lock_is_exclusive_and_released_on_drop() {
        let m = AsyncMutex::new();
        let waker = noop_waker();
        let mut cx = Context::from_waker(&waker);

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
        let waker = noop_waker();
        let mut cx = Context::from_waker(&waker);

        let mut a = Box::pin(m.lock());
        let guard = match a.as_mut().poll(&mut cx) {
            Poll::Ready(g) => g,
            Poll::Pending => panic!("ready"),
        };

        // Park a waiter, then cancel it by dropping the future.
        let mut b = Box::pin(m.lock());
        assert!(matches!(b.as_mut().poll(&mut cx), Poll::Pending));
        assert_eq!(m.inner.borrow().waiters.len(), 1);
        drop(b);
        assert_eq!(m.inner.borrow().waiters.len(), 0);

        // The mutex was never leaked to the cancelled waiter.
        drop(guard);
        let mut c = Box::pin(m.lock());
        assert!(matches!(c.as_mut().poll(&mut cx), Poll::Ready(_)));
    }
}
