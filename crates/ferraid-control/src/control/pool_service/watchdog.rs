use std::ffi::{OsStr, OsString};
use std::sync::{Arc, Condvar, Mutex};
use std::time::Duration;

use crate::control::systemd::{NOTIFY_SOCKET_ENV, sd_notify_to};
use ferraid_datapath::coordinator::CoordHandle;

/// Meaningful systemd watchdog thread (`ferraid-watchdog`).
///
/// Rather than blindly ticking, this thread wakes every `interval`
/// (`$WATCHDOG_USEC / 3`, clamped to `100ms..=10s`), submits a lightweight
/// `CoordMsg::Heartbeat` probe through the coordinator mailbox
/// (`CoordHandle::heartbeat`), and sends `WATCHDOG=1` (`sd_notify_to()`)
/// ONLY when the coordinator replies cleanly within the probe timeout.
///
/// If the coordinator thread wedges or stops draining its mailbox, the probe
/// fails and `WATCHDOG=1` is withheld so systemd delivers `SIGABRT` and
/// triggers clean `UBLK_F_USER_RECOVERY` restart. Spawned only when systemd
/// watchdog supervision is enabled (`NOTIFY_SOCKET` + `WATCHDOG_USEC > 0` +
/// matching/unset `WATCHDOG_PID`).
pub(super) struct WatchdogGuard {
    stop: Arc<(Mutex<bool>, Condvar)>,
    join: Option<std::thread::JoinHandle<()>>,
}

impl WatchdogGuard {
    pub(super) fn spawn(coord: CoordHandle, interval: Duration) -> Self {
        Self::spawn_with_notify_socket(coord, interval, std::env::var_os(NOTIFY_SOCKET_ENV))
    }

    pub(super) fn spawn_with_notify_socket(
        coord: CoordHandle,
        interval: Duration,
        notify_socket: Option<OsString>,
    ) -> Self {
        let stop = Arc::new((Mutex::new(false), Condvar::new()));
        let stop_bg = Arc::clone(&stop);
        let probe_timeout = interval.min(Duration::from_secs(5));
        let join = std::thread::Builder::new()
            .name("ferraid-watchdog".into())
            .spawn(move || {
                let (lock, cv) = &*stop_bg;
                loop {
                    {
                        let guard = lock.lock().unwrap();
                        if *guard {
                            break;
                        }
                        let (guard, _) = cv.wait_timeout(guard, interval).unwrap();
                        if *guard {
                            break;
                        }
                    }
                    match coord.heartbeat(probe_timeout) {
                        Ok(()) => {
                            if let Err(e) = sd_notify_to(notify_socket.as_deref(), "WATCHDOG=1") {
                                log::warn!("sd_notify WATCHDOG=1 failed: {e:#}");
                            }
                        }
                        Err(e) => {
                            log::error!(
                                "coordinator heartbeat probe failed (withholding WATCHDOG=1): {e:#}"
                            );
                        }
                    }
                }
            })
            .ok();
        Self { stop, join }
    }

    pub(super) fn stop(mut self) {
        self.do_stop();
    }

    fn do_stop(&mut self) {
        let (lock, cv) = &*self.stop;
        {
            let mut stopped = lock.lock().unwrap();
            *stopped = true;
            cv.notify_all();
        }
        if let Some(j) = self.join.take() {
            let _ = j.join();
        }
    }
}

impl Drop for WatchdogGuard {
    fn drop(&mut self) {
        self.do_stop();
    }
}

/// Pure `sd_watchdog_enabled(3)` cadence resolver:
/// returns `Some(interval)` (`WATCHDOG_USEC / 3`, clamped to `100ms..=10s`)
/// ONLY when `$NOTIFY_SOCKET` is non-empty, `$WATCHDOG_USEC` parses to a
/// positive microsecond value, and `$WATCHDOG_PID` (if set) matches
/// `current_pid`. Returns `None` outside systemd watchdog supervision.
pub(super) fn watchdog_probe_interval_from(
    notify_socket: Option<&OsStr>,
    watchdog_usec: Option<&str>,
    watchdog_pid: Option<&str>,
    current_pid: u32,
) -> Option<Duration> {
    if notify_socket.is_none_or(|s| s.is_empty()) {
        return None;
    }
    if let Some(pid_raw) = watchdog_pid.map(str::trim).filter(|s| !s.is_empty()) {
        let Ok(pid) = pid_raw.parse::<u32>() else {
            return None;
        };
        if pid != current_pid {
            return None;
        }
    }
    let usec = watchdog_usec?.trim().parse::<u64>().ok()?;
    if usec == 0 {
        return None;
    }
    let third_ms = (usec / 3000).clamp(100, 10_000);
    Some(Duration::from_millis(third_ms))
}

/// Determine watchdog probe cadence from `$NOTIFY_SOCKET`, `$WATCHDOG_USEC`,
/// and `$WATCHDOG_PID`. Returns `None` when systemd watchdog supervision is
/// not configured for this process.
pub(super) fn watchdog_probe_interval() -> Option<Duration> {
    let notify_socket = std::env::var_os(NOTIFY_SOCKET_ENV);
    let watchdog_usec = std::env::var("WATCHDOG_USEC").ok();
    let watchdog_pid = std::env::var("WATCHDOG_PID").ok();
    watchdog_probe_interval_from(
        notify_socket.as_deref(),
        watchdog_usec.as_deref(),
        watchdog_pid.as_deref(),
        std::process::id(),
    )
}
