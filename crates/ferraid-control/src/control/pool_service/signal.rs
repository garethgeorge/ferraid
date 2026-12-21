use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use anyhow::{Context, Result, ensure};

// ---- Signal handling -------------------------------------------------------

static SIGNAL_COUNT: AtomicUsize = AtomicUsize::new(0);
/// Process-permanent non-blocking `eventfd` used by signal handlers and IPC
/// `Stop` to wake both boot recovery (`BootWaiter::wait_timeout_or_wake`) and
/// the main serve loop (`wait_for_stop_signal`). Never closed once created so
/// async-signal writes can never race with `close(2)` / fd reuse (`P1-9`).
pub(super) static SIGNAL_WAKE_FD: OnceLock<i32> = OnceLock::new();
const FORCE_QUIT_AFTER: usize = 3;

pub(crate) fn reset_signal_counter() {
    SIGNAL_COUNT.store(0, Ordering::SeqCst);
}

pub(crate) fn signalled() -> bool {
    SIGNAL_COUNT.load(Ordering::Relaxed) > 0
}

fn ensure_signal_wake_fd() -> Result<i32> {
    if let Some(&fd) = SIGNAL_WAKE_FD.get() {
        return Ok(fd);
    }
    // Safety: standard Linux `eventfd(0, EFD_CLOEXEC | EFD_NONBLOCK)`.
    let fd = unsafe { libc::eventfd(0, libc::EFD_CLOEXEC | libc::EFD_NONBLOCK) };
    ensure!(
        fd >= 0,
        "create signal wake eventfd: {}",
        std::io::Error::last_os_error()
    );
    match SIGNAL_WAKE_FD.set(fd) {
        Ok(()) => Ok(fd),
        Err(_) => {
            // Another thread won initialization; close our unused fd immediately.
            // Safety: `fd` was never published to `SIGNAL_WAKE_FD`.
            unsafe {
                let _ = libc::close(fd);
            }
            Ok(*SIGNAL_WAKE_FD.get().expect("SIGNAL_WAKE_FD initialized"))
        }
    }
}

pub(super) fn wake_signal_loop() {
    if let Some(&fd) = SIGNAL_WAKE_FD.get() {
        let val: u64 = 1;
        // Safety: `fd` is a process-permanent `EFD_NONBLOCK` eventfd (never closed);
        // 8-byte `write` on eventfd is async-signal-safe on Linux.
        unsafe {
            let _ = libc::write(fd, (&raw const val).cast::<libc::c_void>(), 8);
        }
    }
}

pub(super) fn drain_signal_wake_fd(fd: i32) {
    let mut buf = 0u64;
    // Safety: `fd` is a process-permanent `EFD_NONBLOCK` eventfd.
    unsafe {
        let _ = libc::read(fd, (&raw mut buf).cast::<libc::c_void>(), 8);
    }
}

/// RAII guard installing async-signal-safe `sigaction(2)` handlers for
/// `SIGINT`/`SIGTERM` backed by the process-permanent [`SIGNAL_WAKE_FD`], and
/// restoring the previous signal dispositions on [`Drop`].
pub(super) struct SignalHandlerGuard {
    wake_fd: i32,
    prev_sigint: libc::sigaction,
    prev_sigterm: libc::sigaction,
}

impl SignalHandlerGuard {
    pub(super) fn install() -> Result<Self> {
        let wake_fd = ensure_signal_wake_fd()?;
        drain_signal_wake_fd(wake_fd);
        reset_signal_counter();

        // Safety: zeroed `sigaction` populated with `on_signal` and empty mask
        // (`SA_RESTART` intentionally omitted so `poll(2)` wakes promptly).
        let mut sa: libc::sigaction = unsafe { std::mem::zeroed() };
        sa.sa_sigaction = on_signal as *const () as libc::sighandler_t;
        unsafe {
            libc::sigemptyset(&mut sa.sa_mask);
        }
        sa.sa_flags = 0;

        let mut prev_sigint: libc::sigaction = unsafe { std::mem::zeroed() };
        let mut prev_sigterm: libc::sigaction = unsafe { std::mem::zeroed() };

        // Safety: valid `sigaction` pointers for `SIGINT` and `SIGTERM`.
        if unsafe { libc::sigaction(libc::SIGINT, &sa, &mut prev_sigint) } != 0 {
            return Err(std::io::Error::last_os_error()).context("install SIGINT handler");
        }
        if unsafe { libc::sigaction(libc::SIGTERM, &sa, &mut prev_sigterm) } != 0 {
            let err = std::io::Error::last_os_error();
            // Roll back SIGINT disposition on partial install failure.
            unsafe {
                let _ = libc::sigaction(libc::SIGINT, &prev_sigint, std::ptr::null_mut());
            }
            return Err(err).context("install SIGTERM handler");
        }

        Ok(Self {
            wake_fd,
            prev_sigint,
            prev_sigterm,
        })
    }

    pub(super) fn wake_fd(&self) -> i32 {
        self.wake_fd
    }
}

impl Drop for SignalHandlerGuard {
    fn drop(&mut self) {
        // Safety: restore previous signal dispositions saved by `install()`.
        // `self.wake_fd` is process-permanent and intentionally NEVER closed.
        unsafe {
            let _ = libc::sigaction(libc::SIGINT, &self.prev_sigint, std::ptr::null_mut());
            let _ = libc::sigaction(libc::SIGTERM, &self.prev_sigterm, std::ptr::null_mut());
        }
    }
}

pub(super) fn wait_for_stop_signal(stop_requested: &AtomicBool, wake_fd: i32) {
    while !signalled() && !stop_requested.load(Ordering::Acquire) {
        let mut pfd = libc::pollfd {
            fd: wake_fd,
            events: libc::POLLIN,
            revents: 0,
        };
        // Safety: single stack `pollfd`, infinite wait until eventfd readable or signal.
        let rc = unsafe { libc::poll(&mut pfd, 1, -1) };
        if rc > 0 && (pfd.revents & libc::POLLIN) != 0 {
            drain_signal_wake_fd(wake_fd);
        }
    }
}

pub(super) extern "C" fn on_signal(_sig: libc::c_int) {
    // Safety: `__errno_location()` is async-signal-safe on Linux; preserve
    // thread-local `errno` across `libc::write` / `wake_signal_loop`.
    let saved_errno = unsafe { *libc::__errno_location() };
    let n = SIGNAL_COUNT.fetch_add(1, Ordering::SeqCst) + 1;
    let msg: &[u8] = if n == 1 {
        b"\nreceived signal; stopping cleanly (press Ctrl-C again to force-quit)...\n"
    } else if n < FORCE_QUIT_AFTER {
        b"\nstill stopping; press Ctrl-C again to force-quit (dirty regions recover on the next start)...\n"
    } else {
        b"\nforce-quitting (recovery resumes on the next start)\n"
    };
    unsafe {
        libc::write(2, msg.as_ptr() as *const libc::c_void, msg.len());
    }
    wake_signal_loop();
    if n >= FORCE_QUIT_AFTER {
        unsafe {
            libc::_exit(130);
        }
    }
    unsafe {
        *libc::__errno_location() = saved_errno;
    }
}
