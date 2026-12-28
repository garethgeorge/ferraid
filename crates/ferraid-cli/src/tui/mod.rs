//! Interactive `ratatui` + `crossterm` live dashboard powering `ferraid top`
//! and `ferraid status --watch`.

pub mod state;
pub mod ui;

use std::io;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc;
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use crossterm::event::{self, Event};
use crossterm::execute;
use crossterm::terminal::{
    EnterAlternateScreen, LeaveAlternateScreen, disable_raw_mode, enable_raw_mode,
};
use ferraid_proto::rpc::{ArrayEvent, RpcErrorCode, RpcRequest, RpcResponse, StatusInfo};
use ratatui::Terminal;
use ratatui::backend::CrosstermBackend;

use crate::cli_control::EventCursor;
use crate::sampler::MetricsSample;
use ferraid_control::control::ipc::{self, IpcClient};
use ferraid_control::control::pool_service::KnownPool;

pub use state::{
    AppState, ConfirmModal, FooterNotice, NoticeSeverity, PoolSession, READ_ONLY_NOTICE,
    TimeWindow, TuiAction, op_is_pausable,
};
pub use ui::{centered_clamped_rect, draw, render_dashboard};

struct ActionOutcome {
    pool_idx: usize,
    read_only: bool,
    notice: Option<FooterNotice>,
}

enum PollMsg {
    History {
        pool_idx: usize,
        boot_id: u64,
        samples: Vec<MetricsSample>,
    },
    Status {
        pool_idx: usize,
        info: Box<StatusInfo>,
        read_only: bool,
    },
    Events {
        pool_idx: usize,
        events: Vec<ArrayEvent>,
        missed: u64,
    },
    Disconnected(usize),
    ActionResult(ActionOutcome),
}

struct PollerGroup {
    stop: Arc<AtomicBool>,
    action_tx: Option<mpsc::Sender<TuiAction>>,
    handles: Vec<JoinHandle<()>>,
}

impl PollerGroup {
    fn new(stop: Arc<AtomicBool>, action_tx: mpsc::Sender<TuiAction>) -> Self {
        Self {
            stop,
            action_tx: Some(action_tx),
            handles: Vec::new(),
        }
    }

    fn push(&mut self, handle: JoinHandle<()>) {
        self.handles.push(handle);
    }

    fn send_action(&self, action: TuiAction) -> bool {
        self.action_tx
            .as_ref()
            .is_some_and(|tx| tx.send(action).is_ok())
    }

    fn shutdown(&mut self) {
        self.stop.store(true, Ordering::Release);
        self.action_tx.take();
        const SHUTDOWN_DEADLINE: Duration = Duration::from_millis(500);
        const POLL_SLICE: Duration = Duration::from_millis(5);
        let deadline = Instant::now() + SHUTDOWN_DEADLINE;
        for handle in self.handles.drain(..) {
            let name = handle.thread().name().unwrap_or("<unnamed>").to_owned();
            while !handle.is_finished() && Instant::now() < deadline {
                let remaining = deadline.saturating_duration_since(Instant::now());
                std::thread::sleep(POLL_SLICE.min(remaining));
            }
            if handle.is_finished() {
                if handle.join().is_err() {
                    log::warn!("poller thread '{name}' panicked during shutdown");
                }
            } else {
                log::warn!(
                    "detaching poller thread '{name}' still running past {SHUTDOWN_DEADLINE:?} shutdown deadline"
                );
            }
        }
    }
}

impl Drop for PollerGroup {
    fn drop(&mut self) {
        self.shutdown();
    }
}

struct TerminalGuard;

impl TerminalGuard {
    fn enter() -> Result<Self> {
        enable_raw_mode().context("enable terminal raw mode")?;
        let mut stdout = io::stdout();
        execute!(stdout, EnterAlternateScreen).context("enter alternate screen")?;
        Ok(Self)
    }
}

impl Drop for TerminalGuard {
    fn drop(&mut self) {
        let _ = disable_raw_mode();
        let _ = execute!(io::stdout(), LeaveAlternateScreen);
    }
}

fn sleep_interruptible(stop: &AtomicBool, total: Duration) {
    let slice = Duration::from_millis(25);
    let mut slept = Duration::ZERO;
    while slept < total && !stop.load(Ordering::Acquire) {
        let step = slice.min(total - slept);
        std::thread::sleep(step);
        slept += step;
    }
}

fn spawn_poller_thread(
    pool_idx: usize,
    admin_sock: PathBuf,
    mon_sock: PathBuf,
    interval_ms: u64,
    tx: mpsc::Sender<PollMsg>,
    stop: Arc<AtomicBool>,
) -> Option<JoinHandle<()>> {
    std::thread::Builder::new()
        .name(format!("ferraid-tui-poll-{pool_idx}"))
        .spawn(move || {
            let mut cursor = EventCursor::new(None);
            let mut seeded_boot_id: Option<u64> = None;
            while !stop.load(Ordering::Acquire) {
                let Ok(client) = IpcClient::connect_read_only(&admin_sock, &mon_sock) else {
                    if stop.load(Ordering::Acquire) {
                        return;
                    }
                    seeded_boot_id = None;
                    if tx.send(PollMsg::Disconnected(pool_idx)).is_err() {
                        return;
                    }
                    // Wait briefly before reconnecting (handles UBLK_F_USER_RECOVERY restarts).
                    sleep_interruptible(&stop, Duration::from_millis(500));
                    continue;
                };
                let read_only = client.path() == mon_sock.as_path() && mon_sock != admin_sock;
                match client.status() {
                    Ok(info) => {
                        cursor.observe_boot_id(info.boot_id);
                        if seeded_boot_id != Some(info.boot_id) {
                            seeded_boot_id = Some(info.boot_id);
                            if let Ok(reply) = client.telemetry_history(None, Some(120))
                                && reply.boot_id == info.boot_id
                                && !reply.samples.is_empty()
                                && tx
                                    .send(PollMsg::History {
                                        pool_idx,
                                        boot_id: reply.boot_id,
                                        samples: reply.samples,
                                    })
                                    .is_err()
                            {
                                return;
                            }
                        }
                        if tx
                            .send(PollMsg::Status {
                                pool_idx,
                                info: Box::new(info),
                                read_only,
                            })
                            .is_err()
                        {
                            return;
                        }
                    }
                    Err(_) => {
                        if stop.load(Ordering::Acquire) {
                            return;
                        }
                        seeded_boot_id = None;
                        if tx.send(PollMsg::Disconnected(pool_idx)).is_err() {
                            return;
                        }
                        // Wait briefly before reconnecting (handles UBLK_F_USER_RECOVERY restarts).
                        sleep_interruptible(&stop, Duration::from_millis(500));
                        continue;
                    }
                }

                let deadline = Instant::now() + Duration::from_millis(interval_ms);
                loop {
                    if stop.load(Ordering::Acquire) {
                        return;
                    }
                    let rem = deadline
                        .saturating_duration_since(Instant::now())
                        .as_millis() as u64;
                    if rem == 0 {
                        break;
                    }
                    // Cap long-poll slices at 200ms so shutdown joins promptly
                    // even when `interval_ms` is up to 60s.
                    let wait_ms = rem.min(200);
                    let call_start = Instant::now();
                    match client.events(cursor.seq(), None, Some(wait_ms)) {
                        Ok(reply) => {
                            let step = cursor.advance(&reply);
                            if step.boot_changed {
                                break;
                            }
                            let is_empty = reply.events.is_empty();
                            if (!is_empty || step.missed > 0)
                                && tx
                                    .send(PollMsg::Events {
                                        pool_idx,
                                        events: reply.events,
                                        missed: step.missed,
                                    })
                                    .is_err()
                            {
                                return;
                            }
                            if is_empty || !step.had_new_events {
                                if Instant::now() >= deadline {
                                    break;
                                }
                                if call_start.elapsed().as_millis() as u64 * 2 < wait_ms {
                                    sleep_interruptible(&stop, Duration::from_millis(25));
                                }
                                continue;
                            }
                        }
                        Err(_) => {
                            if stop.load(Ordering::Acquire) {
                                return;
                            }
                            seeded_boot_id = None;
                            if tx.send(PollMsg::Disconnected(pool_idx)).is_err() {
                                return;
                            }
                            sleep_interruptible(&stop, Duration::from_millis(500));
                            break;
                        }
                    }
                }
            }
        })
        .ok()
}

fn perform_tui_action(action: TuiAction) -> ActionOutcome {
    let label = action.label();
    let (pool_idx, sock, req) = match action {
        TuiAction::JobControl {
            pool_idx,
            admin_sock,
            op,
            action,
        } => (pool_idx, admin_sock, RpcRequest::JobControl { op, action }),
        TuiAction::Scrub {
            pool_idx,
            admin_sock,
            verify_only,
        } => (pool_idx, admin_sock, RpcRequest::Scrub { verify_only }),
    };

    match ipc::request(&sock, &req) {
        Ok(RpcResponse::Ok | RpcResponse::Accepted { .. }) => ActionOutcome {
            pool_idx,
            read_only: false,
            notice: Some(FooterNotice::info(format!("{label}: accepted"))),
        },
        Ok(RpcResponse::Error {
            code: RpcErrorCode::PermissionDenied,
            ..
        }) => ActionOutcome {
            pool_idx,
            read_only: true,
            notice: None,
        },
        Ok(RpcResponse::Error { message, .. }) => ActionOutcome {
            pool_idx,
            read_only: false,
            notice: Some(FooterNotice::error(format!("{label} rejected: {message}"))),
        },
        Ok(RpcResponse::Conflict(reason)) => ActionOutcome {
            pool_idx,
            read_only: false,
            notice: Some(FooterNotice::warn(format!("{label} conflict: {reason}"))),
        },
        Ok(other) => ActionOutcome {
            pool_idx,
            read_only: false,
            notice: Some(FooterNotice::error(format!(
                "{label}: unexpected reply ({})",
                ipc::response_kind(&other)
            ))),
        },
        Err(e) if e.is_permission_denied() => ActionOutcome {
            pool_idx,
            read_only: true,
            notice: None,
        },
        Err(e) => ActionOutcome {
            pool_idx,
            read_only: false,
            notice: Some(FooterNotice::error(format!("{label} failed: {e}"))),
        },
    }
}

fn spawn_action_worker(
    action_rx: mpsc::Receiver<TuiAction>,
    tx: mpsc::Sender<PollMsg>,
    stop: Arc<AtomicBool>,
) -> Option<JoinHandle<()>> {
    std::thread::Builder::new()
        .name("ferraid-tui-action".into())
        .spawn(move || {
            while !stop.load(Ordering::Acquire) {
                match action_rx.recv_timeout(Duration::from_millis(50)) {
                    Ok(action) => {
                        let outcome = perform_tui_action(action);
                        if tx.send(PollMsg::ActionResult(outcome)).is_err() {
                            return;
                        }
                    }
                    Err(mpsc::RecvTimeoutError::Timeout) => {}
                    Err(mpsc::RecvTimeoutError::Disconnected) => return,
                }
            }
        })
        .ok()
}

/// Launch the full-screen interactive `ferraid top` dashboard against one or
/// more live pools.
pub fn run_tui(
    pools: &[KnownPool],
    initial_pool: usize,
    interval_ms: u64,
    use_color: bool,
) -> Result<()> {
    anyhow::ensure!(!pools.is_empty(), "no live pools available for TUI");
    let interval_ms = interval_ms.clamp(1_000, 60_000);
    let sessions: Vec<PoolSession> = pools
        .iter()
        .map(|p| {
            PoolSession::new(
                p.pool_name.clone(),
                p.pool_guid,
                p.admin_sock.clone(),
                p.mon_sock.clone(),
            )
        })
        .collect();
    let mut state = AppState::new(sessions, initial_pool, interval_ms).with_color(use_color);

    let (tx, rx) = mpsc::channel::<PollMsg>();
    let (action_tx, action_rx) = mpsc::channel::<TuiAction>();
    let stop = Arc::new(AtomicBool::new(false));
    let mut pollers = PollerGroup::new(Arc::clone(&stop), action_tx);
    for (idx, p) in pools.iter().enumerate() {
        if let Some(handle) = spawn_poller_thread(
            idx,
            p.admin_sock.clone(),
            p.mon_sock.clone(),
            interval_ms,
            tx.clone(),
            Arc::clone(&stop),
        ) {
            pollers.push(handle);
        }
    }
    if let Some(handle) = spawn_action_worker(action_rx, tx.clone(), Arc::clone(&stop)) {
        pollers.push(handle);
    }
    drop(tx);

    // Declare `_guard` after `pollers` so terminal state restores immediately
    // on exit/panic before background threads are joined by `PollerGroup::drop`.
    let _guard = TerminalGuard::enter()?;
    let backend = CrosstermBackend::new(io::stdout());
    let mut terminal = Terminal::new(backend).context("initialize ratatui terminal")?;
    terminal.clear().ok();

    while !state.should_quit {
        while let Ok(msg) = rx.try_recv() {
            match msg {
                PollMsg::History {
                    pool_idx,
                    boot_id,
                    samples,
                } => state.seed_history(pool_idx, boot_id, samples),
                PollMsg::Status {
                    pool_idx,
                    info,
                    read_only,
                } => {
                    state.apply_status(pool_idx, *info);
                    if read_only {
                        state.latch_pool_read_only(pool_idx);
                    }
                }
                PollMsg::Events {
                    pool_idx,
                    events,
                    missed,
                } => state.apply_events(pool_idx, events, missed),
                PollMsg::Disconnected(idx) => state.mark_disconnected(idx),
                PollMsg::ActionResult(outcome) => {
                    state.pending_action = None;
                    if outcome.read_only {
                        state.mark_pool_read_only(outcome.pool_idx);
                    } else if outcome.notice.is_some() {
                        state.footer_notice = outcome.notice;
                    }
                }
            }
        }

        let mut drawn_area = ratatui::layout::Rect::default();
        terminal
            .draw(|frame| {
                drawn_area = frame.area();
                ui::draw(frame, &state);
            })
            .context("draw TUI frame")?;
        state.set_terminal_size(drawn_area.width, drawn_area.height);

        if event::poll(Duration::from_millis(100)).unwrap_or(false)
            && let Ok(ev) = event::read()
        {
            match ev {
                Event::Resize(w, h) => state.set_terminal_size(w, h),
                Event::Key(key) => {
                    if let Some(action) = state.handle_key(key) {
                        let label = action.label();
                        if pollers.send_action(action) {
                            state.pending_action = Some(label.clone());
                            state.footer_notice =
                                Some(FooterNotice::info(format!("{label}: sending...")));
                        } else {
                            state.footer_notice = Some(FooterNotice::error(format!(
                                "{label}: action worker unavailable"
                            )));
                        }
                    }
                }
                _ => {}
            }
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support::{sample_mounted_vdev, sample_status_info, with_boot_uptime};
    use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
    use ferraid_control::control::ipc::EventsReply;
    use ferraid_core::array::{OpKind, OpUnit, Progress, RebuildReport};
    use ferraid_core::disk_ref::DiskRef;
    use ferraid_core::meta::Guid;
    use ferraid_proto::rpc::{
        ArrayEvent, EventKind, FailureReason, JobAction, Severity, StatusInfo,
    };
    use ferraid_proto::status::{ArrayState, LiveJobSnapshot, OpProgress};
    use ferraid_proto::telemetry::{
        DevIoClassHist, DiskOsSnapshot, IoClass, LatencyHist, WindowedRate,
    };
    use ratatui::Terminal;
    use ratatui::backend::TestBackend;

    fn sample_snapshot(name: &str, boot_id: u64, with_job: bool) -> StatusInfo {
        let mut hist = LatencyHist::default();
        hist.record_us(150);
        hist.record_us(1200);
        hist.record_us(2500);
        let mut dev_hist = DevIoClassHist::default();
        dev_hist.data.write = hist;

        let mut info =
            with_boot_uptime(sample_status_info(name, Guid([0x8f; 16])), boot_id, 300_000);
        info.status.config_seqno = 17;
        info.status.dirty_regions = 4;
        info.status.region_size = 1 << 30;
        info.status.parity_cover = 4 << 30;
        info.status.members[0].dev_path = "/dev/sda1".into();
        info.status.members[0].size_bytes = 4 << 30;
        info.status.members[0].metrics.dev_reads = 1000;
        info.status.members[0].metrics.dev_writes = 2000;
        info.status.members[0].metrics.dev_read_bytes = 64 << 20;
        info.status.members[0].metrics.dev_write_bytes = 128 << 20;
        info.status.members[0].metrics.dev_flushes = 42;
        info.status.members[0].metrics.inflight = 2;
        info.status.members[1].dev_path = "/dev/sdb1".into();
        info.status.members[1].size_bytes = 4 << 30;
        if with_job {
            info.status.state = ArrayState::Rebuilding;
            info.status.ops = vec![OpProgress {
                boot_id,
                job_id: 2,
                snapshot: LiveJobSnapshot::Rebuild(RebuildReport {
                    target: DiskRef::Data(0),
                    progress: Progress {
                        kind: OpKind::Rebuild,
                        unit: OpUnit::Bytes,
                        cursor: 42,
                        total: 100,
                        done: false,
                    },
                    read_errors: 0,
                }),
                elapsed_ms: 60_000,
                rate: WindowedRate {
                    bytes_per_sec: 48 << 20,
                    eta_ms: Some(120_000),
                },
                paused: false,
                cancellable: true,
            }];
        }
        info.disk_os = vec![
            DiskOsSnapshot {
                lat: dev_hist,
                last_error_age_ms: None,
            },
            DiskOsSnapshot::default(),
        ];
        info.vdevs = vec![sample_mounted_vdev("data-0", "tank", 4 << 30, "/mnt/d0")];
        info.recent_events = vec![
            ArrayEvent {
                seq: 1,
                boot_id,
                timestamp_unix_ms: 1_700_000_000_000,
                uptime_ms: 1000,
                severity: Severity::Info,
                kind: EventKind::JobStarted {
                    op: OpKind::Rebuild,
                    disk: None,
                    guid: None,
                },
            },
            ArrayEvent {
                seq: 2,
                boot_id,
                timestamp_unix_ms: 1_700_000_005_000,
                uptime_ms: 5000,
                severity: Severity::Error,
                kind: EventKind::DiskFailed {
                    disk: "p1".into(),
                    guid: None,
                    reason: FailureReason::IoError,
                    error: Some("EIO".into()),
                },
            },
        ];
        info
    }

    fn buffer_text(backend: &TestBackend) -> String {
        let buf = backend.buffer();
        let area = buf.area;
        let mut out = String::new();
        for y in area.y..area.y + area.height {
            for x in area.x..area.x + area.width {
                out.push_str(buf[(x, y)].symbol());
            }
            out.push('\n');
        }
        out
    }

    fn key(code: KeyCode) -> KeyEvent {
        KeyEvent::new(code, KeyModifiers::NONE)
    }

    #[test]
    fn tui_dashboard_renders_all_widgets_drilldown_filter_and_reconnect() {
        let s1 = PoolSession::new(
            "tank".into(),
            Guid([0x8f; 16]),
            PathBuf::from("/tmp/a.admin.sock"),
            PathBuf::from("/tmp/a.mon.sock"),
        );
        let s2 = PoolSession::new(
            "backup".into(),
            Guid([0x3c; 16]),
            PathBuf::from("/tmp/b.admin.sock"),
            PathBuf::from("/tmp/b.mon.sock"),
        );
        let mut state = AppState::new(vec![s1, s2], 0, 500);
        assert_eq!(state.interval_ms, 1_000, "interval_ms floor must be 1000ms");

        state.apply_status(0, sample_snapshot("tank", 10, true));
        state.apply_status(1, sample_snapshot("backup", 20, false));

        // Feed 250 StatusInfo polls and verify client ring caps at 240 while
        // TelemetrySampler populates live throughput, write-amp, and latency.
        for i in 1..=250u64 {
            let mut snap = sample_snapshot("tank", 10, true);
            snap.uptime_ms = 300_000 + i * 1_000;
            snap.status.stats.guest_reads = i * 65;
            snap.status.stats.guest_writes = i * 42;
            snap.status.stats.guest_read_bytes = i * (25 << 20);
            snap.status.stats.guest_write_bytes = i * (12 << 20);
            snap.status.stats.dev_read_bytes = i * (100 << 20);
            snap.status.stats.dev_write_bytes = i * (40 << 20);
            snap.status.members[0].metrics.inflight = 3;
            snap.status.members[0].metrics.dev_reads = 1000 + i * 100;
            snap.status.members[0].metrics.dev_writes = 2000 + i * 20;
            snap.status.members[0].metrics.dev_read_bytes = (64 << 20) + i * (50 << 20);
            snap.status.members[0].metrics.dev_write_bytes = (128 << 20) + i * (10 << 20);
            for _ in 0..i {
                snap.disk_os[0].lat.record_read_us(IoClass::Data, 1_100);
                snap.vdevs[0].guest_read_lat.record_us(2_200);
                snap.vdevs[0].guest_lat.record_us(2_200);
            }
            snap.status.ops[0] = OpProgress {
                boot_id: 10,
                job_id: 2,
                snapshot: LiveJobSnapshot::Rebuild(RebuildReport {
                    target: DiskRef::Data(0),
                    progress: Progress {
                        kind: OpKind::Rebuild,
                        unit: OpUnit::Bytes,
                        cursor: 42 + i / 5,
                        total: 100,
                        done: false,
                    },
                    read_errors: 0,
                }),
                elapsed_ms: 60_000 + i * 1_000,
                rate: WindowedRate::default(),
                paused: false,
                cancellable: true,
            };
            state.apply_status(0, snap);
        }
        assert_eq!(state.pools[0].samples.len(), state::MAX_RING_SAMPLES);
        assert_eq!(state.pools[0].write_amp_series(10).len(), 10);

        let backend = TestBackend::new(120, 36);
        let mut term = Terminal::new(backend).unwrap();

        // 1. Default view renders pool header, throughput chart, active rebuild, disks, events.
        term.draw(|f| draw(f, &state)).unwrap();
        let text = buffer_text(term.backend());
        assert!(text.contains("ferraid top"), "got:\n{text}");
        assert!(text.contains("POOL: tank"), "got:\n{text}");
        assert!(
            text.contains("THROUGHPUT (MiB/s · last 60s)"),
            "got:\n{text}"
        );
        assert!(text.contains("ACTIVE OPERATION: rebuild"), "got:\n{text}");
        assert!(text.contains("DISKS"), "got:\n{text}");
        assert!(text.contains("/mnt/d0"), "got:\n{text}");
        assert!(text.contains("LIVE EVENTS"), "got:\n{text}");
        assert!(text.contains("rebuild started"), "got:\n{text}");
        assert!(
            text.contains("[v] Verify"),
            "footer must list [v] Verify:\n{text}"
        );

        // 2. Toggle [1] -> 30s, [Enter] -> drill-down LatencyHist drawer, [e] -> errors/warns only.
        assert!(state.handle_key(key(KeyCode::Char('1'))).is_none());
        assert!(state.handle_key(key(KeyCode::Enter)).is_none());
        assert!(state.handle_key(key(KeyCode::Char('e'))).is_none());
        term.draw(|f| draw(f, &state)).unwrap();
        let text2 = buffer_text(term.backend());
        assert!(text2.contains("last 30s"), "got:\n{text2}");
        assert!(text2.contains("DRILL-DOWN: data-0"), "got:\n{text2}");
        assert!(text2.contains("LatencyHist (cumulative"), "got:\n{text2}");
        assert!(text2.contains("errors/warns ONLY"), "got:\n{text2}");
        assert!(
            text2.contains("p1 failed"),
            "error event must show:\n{text2}"
        );
        assert!(
            !text2.contains("rebuild started"),
            "info event must be filtered out:\n{text2}"
        );

        // 3. Worker disconnect & reconnect across boot_id preserves graph history.
        state.mark_disconnected(0);
        term.draw(|f| draw(f, &state)).unwrap();
        let text3 = buffer_text(term.backend());
        assert!(text3.contains("reconnecting to worker"), "got:\n{text3}");
        assert_eq!(state.pools[0].samples.len(), state::MAX_RING_SAMPLES);

        state.apply_status(0, sample_snapshot("tank", 11, true));
        assert!(!state.pools[0].reconnecting);
        assert_eq!(state.pools[0].samples.len(), state::MAX_RING_SAMPLES);

        // 3b. Events update via apply_events (including missed counter).
        state.apply_events(
            0,
            vec![ArrayEvent {
                seq: 3,
                boot_id: 11,
                timestamp_unix_ms: 1_700_000_010_000,
                uptime_ms: 10_000,
                severity: Severity::Warn,
                kind: EventKind::ConfigMirrorDegraded {
                    detail: "mirror offline".into(),
                },
            }],
            2,
        );
        assert_eq!(state.pools[0].lagged_skipped, 2);
        term.draw(|f| draw(f, &state)).unwrap();
        assert!(buffer_text(term.backend()).contains("mirror offline"));

        // 4. [Tab] switches to pool 2 ('backup') and clamps dirty bytes to parity_cover.
        let mut clamped_backup = sample_snapshot("backup", 20, false);
        clamped_backup.status.dirty_regions = 1;
        clamped_backup.status.region_size = 1 << 30;
        clamped_backup.status.parity_cover = 397 << 20;
        state.apply_status(1, clamped_backup);
        assert!(state.handle_key(key(KeyCode::Tab)).is_none());
        term.draw(|f| draw(f, &state)).unwrap();
        let text4 = buffer_text(term.backend());
        assert!(text4.contains("POOL: backup"), "got:\n{text4}");
        assert!(
            text4.contains("dirty 1 (397.0 MiB)"),
            "TUI header must clamp dirty bytes to parity_cover:\n{text4}"
        );
    }

    #[test]
    fn tui_control_modals_and_readonly_hotkey_gating() {
        let s1 = PoolSession::new(
            "tank".into(),
            Guid([0x8f; 16]),
            PathBuf::from("/tmp/a.admin.sock"),
            PathBuf::from("/tmp/a.mon.sock"),
        );
        let mut state = AppState::new(vec![s1], 0, 500);
        state.apply_status(0, sample_snapshot("tank", 1, true));

        // Pressing [p] opens Pause confirmation modal; [y] returns JobControl::Pause.
        assert!(state.handle_key(key(KeyCode::Char('p'))).is_none());
        assert!(matches!(
            state.modal,
            Some(ConfirmModal::PauseOrResume {
                op: OpKind::Rebuild,
                paused: false
            })
        ));
        let backend = TestBackend::new(100, 30);
        let mut term = Terminal::new(backend).unwrap();
        term.draw(|f| draw(f, &state)).unwrap();
        assert!(buffer_text(term.backend()).contains("Confirm Action"));

        let act = state.handle_key(key(KeyCode::Char('y'))).unwrap();
        assert!(matches!(
            act,
            TuiAction::JobControl {
                op: OpKind::Rebuild,
                action: JobAction::Pause,
                ..
            }
        ));

        // Read-only peer (ferraid-mon): hotkeys [p]/[c]/[s]/[v] are blocked with clear notice.
        state.mark_pool_read_only(0);
        assert!(state.handle_key(key(KeyCode::Char('c'))).is_none());
        assert!(state.modal.is_none());
        assert!(state.handle_key(key(KeyCode::Char('s'))).is_none());
        assert!(state.modal.is_none());
        assert!(state.handle_key(key(KeyCode::Char('v'))).is_none());
        assert!(state.modal.is_none());
        assert_eq!(
            state
                .footer_notice
                .as_ref()
                .map(|n| (n.severity, n.text.as_str())),
            Some((NoticeSeverity::ReadOnly, READ_ONLY_NOTICE))
        );

        term.draw(|f| draw(f, &state)).unwrap();
        let ro_text = buffer_text(term.backend());
        assert!(
            ro_text.contains(READ_ONLY_NOTICE),
            "read-only footer notice must render:\n{ro_text}"
        );
        assert!(
            !ro_text.contains("[p] Pause") && !ro_text.contains("[c] Cancel"),
            "read-only session must hide [p]/[c] controls:\n{ro_text}"
        );
        state.footer_notice = None;
        term.draw(|f| draw(f, &state)).unwrap();
        let ro_footer = buffer_text(term.backend());
        assert!(ro_footer.contains(READ_ONLY_NOTICE));
        assert!(!ro_footer.contains("[s] Scrub") && !ro_footer.contains("[v] Verify"));
    }

    #[test]
    fn confirm_modal_enter_cancels_and_only_y_confirms() {
        let s1 = PoolSession::new(
            "tank".into(),
            Guid([0x8f; 16]),
            PathBuf::from("/tmp/a.admin.sock"),
            PathBuf::from("/tmp/a.mon.sock"),
        );
        let mut state = AppState::new(vec![s1], 0, 1_000);
        state.apply_status(0, sample_snapshot("tank", 1, true));

        for modal in [
            ConfirmModal::PauseOrResume {
                op: OpKind::Rebuild,
                paused: false,
            },
            ConfirmModal::Cancel {
                op: OpKind::Rebuild,
            },
            ConfirmModal::ScrubOrVerify { verify_only: false },
            ConfirmModal::ScrubOrVerify { verify_only: true },
        ] {
            state.modal = Some(modal.clone());
            assert!(
                state.handle_key(key(KeyCode::Enter)).is_none(),
                "Enter must cancel {modal:?}"
            );
            assert!(state.modal.is_none());
            assert_eq!(
                state.footer_notice.as_ref().map(|n| n.text.as_str()),
                Some("cancelled")
            );

            state.modal = Some(modal.clone());
            assert!(state.handle_key(key(KeyCode::Char('n'))).is_none());
            assert!(state.modal.is_none());

            state.modal = Some(modal.clone());
            assert!(state.handle_key(key(KeyCode::Esc)).is_none());
            assert!(state.modal.is_none());

            state.modal = Some(modal.clone());
            assert!(
                state.handle_key(key(KeyCode::Char('y'))).is_some(),
                "y must confirm {modal:?}"
            );
            assert!(state.modal.is_none());

            state.modal = Some(modal);
            assert!(state.handle_key(key(KeyCode::Char('Y'))).is_some());
            assert!(state.modal.is_none());
        }
    }

    #[test]
    fn sweep_all_terminal_sizes_with_modal_and_drilldown_never_panics() {
        use ferraid_core::disk::{CoreDiskError, DevErrorClass, IoOpKind};

        let s1 = PoolSession::new(
            "tank".into(),
            Guid([0x8f; 16]),
            PathBuf::from("/tmp/a.admin.sock"),
            PathBuf::from("/tmp/a.mon.sock"),
        );
        let mut state = AppState::new(vec![s1], 0, 1_000);
        let mut snap = sample_snapshot("tank", 1, true);
        snap.disk_os[0].lat.data.flush.record_us(4_000);
        snap.status.members[0].metrics.last_error = Some(CoreDiskError {
            op: IoOpKind::Read,
            offset: 4096,
            errno: Some(5),
            class: DevErrorClass::Fatal,
        });
        state.apply_status(0, snap);
        state.drill_down_open = true;
        state.modal = Some(ConfirmModal::ScrubOrVerify { verify_only: true });

        // Exhaustively verify pure `centered_clamped_rect` geometry across all 0..=120 × 0..=40.
        for width in 0..=120u16 {
            for height in 0..=40u16 {
                let area = ratatui::layout::Rect::new(0, 0, width, height);
                let clamped = centered_clamped_rect(area, 50, 5);
                assert!(clamped.x >= area.x && clamped.y >= area.y);
                assert!(clamped.right() <= area.right());
                assert!(clamped.bottom() <= area.bottom());
            }
        }

        // Sweep full `render_dashboard` over the 165-cell breakpoint grid covering
        // MIN_TUI_WIDTH (20), MIN_TUI_HEIGHT (10), and standard terminal sizes,
        // plus targeted ±1 boundary pairs for confirm-modal wrap/clamp (w=45/46/49),
        // disk-table inline sparkline overlay (inner.width>=105 -> w=106/107), and
        // vertical drill-down constraint sum (1+9+4+6+5+5+1=31 -> h=31/32).
        const WIDTHS: &[u16] = &[0, 1, 2, 19, 20, 21, 30, 40, 50, 59, 60, 79, 80, 100, 120];
        const HEIGHTS: &[u16] = &[0, 1, 5, 9, 10, 11, 15, 20, 24, 30, 40];
        const EXTRA_BREAKPOINTS: &[(u16, u16)] = &[
            (45, 10),
            (46, 10),
            (49, 10),
            (45, 20),
            (46, 20),
            (49, 20),
            (45, 31),
            (46, 31),
            (49, 31),
            (97, 28),
            (98, 28),
            (115, 36),
            (116, 36),
            (106, 24),
            (107, 24),
            (106, 30),
            (107, 30),
            (106, 31),
            (107, 31),
            (106, 32),
            (107, 32),
            (20, 31),
            (50, 31),
            (80, 31),
            (120, 31),
            (20, 32),
            (50, 32),
            (80, 32),
            (120, 32),
        ];
        for &width in WIDTHS {
            for &height in HEIGHTS {
                let area = ratatui::layout::Rect::new(0, 0, width, height);
                let mut buf = ratatui::buffer::Buffer::empty(area);
                render_dashboard(&state, area, &mut buf);
            }
        }
        for &(width, height) in EXTRA_BREAKPOINTS {
            let area = ratatui::layout::Rect::new(0, 0, width, height);
            let mut buf = ratatui::buffer::Buffer::empty(area);
            render_dashboard(&state, area, &mut buf);
        }
    }

    #[test]
    fn upfront_readonly_pending_action_and_tiny_terminal_block_mutations() {
        let s1 = PoolSession::new(
            "tank".into(),
            Guid([0x8f; 16]),
            PathBuf::from("/tmp/a.admin.sock"),
            PathBuf::from("/tmp/a.mon.sock"),
        );
        let mut state = AppState::new(vec![s1], 0, 1_000);
        state.apply_status(0, sample_snapshot("tank", 1, true));

        // 1. Pending action blocks starting another action or confirming a modal.
        state.pending_action = Some("scrub".into());
        for c in ['p', 'c', 's', 'v'] {
            assert!(state.handle_key(key(KeyCode::Char(c))).is_none());
            assert!(state.modal.is_none());
        }
        state.modal = Some(ConfirmModal::ScrubOrVerify { verify_only: false });
        assert!(state.handle_key(key(KeyCode::Char('y'))).is_none());
        assert!(state.modal.is_none());
        state.pending_action = None;

        // 2. Tiny terminal dismisses open modals and ignores mutation/confirm keys,
        //    while still allowing `q` / `Esc` to exit cleanly.
        state.modal = Some(ConfirmModal::ScrubOrVerify { verify_only: false });
        state.set_terminal_size(19, 9);
        assert!(state.terminal_too_small);
        assert!(state.modal.is_none());
        assert!(state.handle_key(key(KeyCode::Char('s'))).is_none());
        assert!(state.modal.is_none());
        assert!(state.handle_key(key(KeyCode::Char('y'))).is_none());
        assert!(!state.should_quit);
        assert!(state.handle_key(key(KeyCode::Char('q'))).is_none());
        assert!(state.should_quit);

        state.should_quit = false;
        state.set_terminal_size(80, 24);
        assert!(!state.terminal_too_small);

        // 3. Upfront `latch_pool_read_only` (from `mon.sock`) hides write hints
        //    on frame 1 without clobbering an existing footer notice.
        state.footer_notice = Some(FooterNotice::info("graph window: 30s"));
        state.latch_pool_read_only(0);
        assert_eq!(
            state.footer_notice.as_ref().map(|n| n.text.as_str()),
            Some("graph window: 30s")
        );
        state.footer_notice = None;
        let backend = TestBackend::new(120, 36);
        let mut term = Terminal::new(backend).unwrap();
        term.draw(|f| draw(f, &state)).unwrap();
        let text = buffer_text(term.backend());
        assert!(text.contains(READ_ONLY_NOTICE));
        assert!(!text.contains("[p] Pause") && !text.contains("[c] Cancel"));
        assert!(!text.contains("[s] Scrub") && !text.contains("[v] Verify"));
    }

    #[test]
    fn pause_gating_uses_capability_not_cancellable_and_drilldown_includes_flushes() {
        use ferraid_core::array::RecoveryReport;
        use ferraid_core::disk::{CoreDiskError, DevErrorClass, IoOpKind};

        let s1 = PoolSession::new(
            "tank".into(),
            Guid([0x8f; 16]),
            PathBuf::from("/tmp/a.admin.sock"),
            PathBuf::from("/tmp/a.mon.sock"),
        );
        let mut state = AppState::new(vec![s1], 0, 1_000);

        // 1. Recovery with `cancellable: true` is NOT pausable, though cancellable.
        let mut rec_snap = sample_snapshot("tank", 1, false);
        rec_snap.status.ops = vec![OpProgress {
            boot_id: 1,
            job_id: 1,
            snapshot: LiveJobSnapshot::Recovery(RecoveryReport {
                progress: Progress {
                    kind: OpKind::Recovery,
                    unit: OpUnit::Regions,
                    cursor: 1,
                    total: 4,
                    done: false,
                },
                bytes_rewritten: 0,
                unrecoverable_bytes: 0,
                total_bytes: 0,
                was_clean: false,
            }),
            elapsed_ms: 1_000,
            rate: WindowedRate::default(),
            paused: false,
            cancellable: true,
        }];
        state.apply_status(0, rec_snap);
        assert!(!op_is_pausable(
            &state.pools[0].snapshot.as_ref().unwrap().status.ops[0]
        ));
        assert!(state.handle_key(key(KeyCode::Char('p'))).is_none());
        assert!(state.modal.is_none());
        assert!(state.handle_key(key(KeyCode::Char('c'))).is_none());
        assert!(matches!(
            state.modal,
            Some(ConfirmModal::Cancel {
                op: OpKind::Recovery
            })
        ));
        state.modal = None;

        // 2. Rebuild with `cancellable: false` IS pausable, though not cancellable.
        let mut reb_snap = sample_snapshot("tank", 1, true);
        reb_snap.status.ops[0].cancellable = false;
        reb_snap.disk_os[0] = DiskOsSnapshot::default();
        reb_snap.disk_os[0].lat.data.flush.record_us(5_000);
        reb_snap.status.members[0].metrics.last_error = Some(CoreDiskError {
            op: IoOpKind::Read,
            offset: 8192,
            errno: Some(5),
            class: DevErrorClass::Fatal,
        });
        state.apply_status(0, reb_snap);
        assert!(op_is_pausable(
            &state.pools[0].snapshot.as_ref().unwrap().status.ops[0]
        ));
        assert!(state.handle_key(key(KeyCode::Char('c'))).is_none());
        assert!(state.modal.is_none());
        assert!(state.handle_key(key(KeyCode::Char('p'))).is_none());
        assert!(matches!(
            state.modal,
            Some(ConfirmModal::PauseOrResume {
                op: OpKind::Rebuild,
                paused: false
            })
        ));
        state.modal = None;

        // 3. Drill-down includes flush histogram count and uses Display for `e.op`.
        state.drill_down_open = true;
        let backend = TestBackend::new(120, 36);
        let mut term = Terminal::new(backend).unwrap();
        term.draw(|f| draw(f, &state)).unwrap();
        let text = buffer_text(term.backend());
        assert!(
            text.contains("LatencyHist (cumulative, 1 ops)"),
            "flush-only latency must be counted in drill-down:\n{text}"
        );
        assert!(
            text.contains("last_error: read error @ 8 KiB (errno 5)"),
            "last_error must use CoreDiskError Display, not Debug:\n{text}"
        );
        assert!(
            !text.contains("Read @") && !text.contains("CoreDiskError {"),
            "Debug formatting leaked into last_error:\n{text}"
        );
    }

    #[test]
    fn poller_group_joins_threads_promptly_on_drop() {
        let stop = Arc::new(AtomicBool::new(false));
        let finished = Arc::new(AtomicBool::new(false));
        let (action_tx, _action_rx) = mpsc::channel::<TuiAction>();
        let mut group = PollerGroup::new(Arc::clone(&stop), action_tx);

        let stop_bg = Arc::clone(&stop);
        let fin_bg = Arc::clone(&finished);
        group.push(
            std::thread::Builder::new()
                .name("test-poller-stop".into())
                .spawn(move || {
                    sleep_interruptible(&stop_bg, Duration::from_secs(30));
                    fin_bg.store(true, Ordering::Release);
                })
                .unwrap(),
        );

        let start = Instant::now();
        drop(group);
        assert!(finished.load(Ordering::Acquire));
        assert!(
            start.elapsed() < Duration::from_secs(1),
            "PollerGroup::drop took {:?}",
            start.elapsed()
        );
    }

    #[test]
    fn typed_footer_notice_styles_without_string_matching() {
        let s1 = PoolSession::new(
            "tank".into(),
            Guid([0x8f; 16]),
            PathBuf::from("/tmp/a.admin.sock"),
            PathBuf::from("/tmp/a.mon.sock"),
        );
        let mut state = AppState::new(vec![s1], 0, 1_000).with_color(true);
        state.footer_notice = Some(FooterNotice::info("note about read-only flag"));

        let backend = TestBackend::new(100, 30);
        let mut term = Terminal::new(backend).unwrap();
        term.draw(|f| draw(f, &state)).unwrap();
        let footer_y = 29;
        assert_eq!(
            term.backend().buffer()[(1, footer_y)].fg,
            ratatui::style::Color::DarkGray,
            "Info notice containing 'read-only' must NOT be mis-styled as ReadOnly"
        );

        state.footer_notice = Some(FooterNotice::read_only("locked"));
        term.draw(|f| draw(f, &state)).unwrap();
        assert_eq!(
            term.backend().buffer()[(1, footer_y)].fg,
            ratatui::style::Color::Yellow
        );

        state.footer_notice = Some(FooterNotice::error("boom"));
        term.draw(|f| draw(f, &state)).unwrap();
        assert_eq!(
            term.backend().buffer()[(1, footer_y)].fg,
            ratatui::style::Color::Red
        );
    }

    #[test]
    fn poller_cursor_advances_and_resets_on_boot_id_change() {
        let mut cursor = EventCursor::new(None);

        // Initial boot_id=10 Status leaves cursor at None.
        cursor.observe_boot_id(10);
        assert_eq!(cursor.boot_id(), Some(10));
        assert_eq!(cursor.seq(), None);

        // Events reply on boot_id=10 advances cursor to seq=42.
        let reply1 = EventsReply {
            events: vec![ArrayEvent {
                seq: 42,
                boot_id: 10,
                timestamp_unix_ms: 1_700_000_010_000,
                uptime_ms: 10_000,
                severity: Severity::Info,
                kind: EventKind::JobStarted {
                    op: OpKind::Scrub,
                    disk: None,
                    guid: None,
                },
            }],
            latest_seq: 42,
            missed: 0,
            boot_id: 10,
        };
        let step1 = cursor.advance(&reply1);
        assert!(!step1.boot_changed && step1.had_new_events);
        assert_eq!(cursor.seq(), Some(42));

        // Same boot_id=10 Status preserves cursor=42.
        cursor.observe_boot_id(10);
        assert_eq!(cursor.seq(), Some(42));

        // Reboot detected in EventsReply (boot_id=11 while cursor=Some(42)) resets cursor=None
        // and signals boot_changed=true so poller re-fetches boot 11 cleanly.
        let reply_reboot = EventsReply {
            events: Vec::new(),
            latest_seq: 1,
            missed: 0,
            boot_id: 11,
        };
        let step_reboot = cursor.advance(&reply_reboot);
        assert!(step_reboot.boot_changed && !step_reboot.had_new_events);
        assert_eq!(cursor.boot_id(), Some(11));
        assert_eq!(cursor.seq(), None);

        // Fresh EventsReply for boot_id=11 with cursor=None starts at seq=1 cleanly.
        let reply_new_boot = EventsReply {
            events: vec![ArrayEvent {
                seq: 1,
                boot_id: 11,
                timestamp_unix_ms: 1_700_000_020_000,
                uptime_ms: 500,
                severity: Severity::Info,
                kind: EventKind::WorkerRecovered {
                    reattached_vdevs: 1,
                },
            }],
            latest_seq: 1,
            missed: 0,
            boot_id: 11,
        };
        let step_new = cursor.advance(&reply_new_boot);
        assert!(!step_new.boot_changed && step_new.had_new_events);
        assert_eq!(cursor.seq(), Some(1));

        // Reboot detected on Status (boot_id=12) also resets cursor=None.
        cursor.observe_boot_id(12);
        assert_eq!(cursor.boot_id(), Some(12));
        assert_eq!(cursor.seq(), None);
    }

    #[test]
    fn tui_color_never_emits_zero_color_attributes_and_clamps_interval() {
        let s1 = PoolSession::new(
            "tank".into(),
            Guid([0x8f; 16]),
            PathBuf::from("/tmp/a.admin.sock"),
            PathBuf::from("/tmp/a.mon.sock"),
        );
        let mut state = AppState::new(vec![s1], 0, 120_000).with_color(false);
        assert_eq!(state.interval_ms, 60_000);
        state.apply_status(0, sample_snapshot("tank", 1, true));
        state.mark_disconnected(0);

        let backend = TestBackend::new(120, 36);
        let mut term = Terminal::new(backend).unwrap();
        term.draw(|f| draw(f, &state)).unwrap();
        let buf = term.backend().buffer();
        for cell in buf.content() {
            assert_eq!(cell.fg, ratatui::style::Color::Reset);
            assert_eq!(cell.bg, ratatui::style::Color::Reset);
        }
    }

    #[test]
    fn perform_tui_action_covers_all_reply_and_error_arms() {
        use crate::test_support::short_tempdir;
        use ferraid_proto::rpc::{ConflictReason, JobAction};

        let tmp = short_tempdir();

        let run_with_reply =
            |name: &str, reply: RpcResponse, action_fn: fn(PathBuf) -> TuiAction| {
                let sock = tmp.path().join(name);
                let srv = ipc::serve_fn(&sock, move |_| reply.clone()).unwrap();
                let out = perform_tui_action(action_fn(sock));
                srv.shutdown().unwrap();
                out
            };

        let scrub_action = |sock| TuiAction::Scrub {
            pool_idx: 2,
            admin_sock: sock,
            verify_only: false,
        };
        let jc_action = |sock| TuiAction::JobControl {
            pool_idx: 1,
            admin_sock: sock,
            op: OpKind::Scrub,
            action: JobAction::Pause,
        };

        // 1. Ok / Accepted.
        let ok = run_with_reply("ok.sock", RpcResponse::Ok, jc_action);
        assert_eq!(ok.pool_idx, 1);
        assert!(!ok.read_only);
        assert!(ok.notice.as_ref().unwrap().text.contains("accepted"));

        let acc = run_with_reply(
            "acc.sock",
            RpcResponse::Accepted {
                job: Some(ferraid_proto::rpc::JobHandle::new(OpKind::Scrub, 1, 2)),
            },
            scrub_action,
        );
        assert_eq!(acc.pool_idx, 2);
        assert!(!acc.read_only);
        assert!(acc.notice.as_ref().unwrap().text.contains("accepted"));

        // 2. PermissionDenied RPC reply -> read_only latch, no notice.
        let perm = run_with_reply(
            "perm.sock",
            RpcResponse::Error {
                code: RpcErrorCode::PermissionDenied,
                message: "nope".into(),
            },
            scrub_action,
        );
        assert!(perm.read_only);
        assert!(perm.notice.is_none());

        // 3. Other RPC error -> rejected notice.
        let rej = run_with_reply(
            "rej.sock",
            RpcResponse::Error {
                code: RpcErrorCode::InvalidState,
                message: "busy".into(),
            },
            scrub_action,
        );
        assert!(!rej.read_only);
        assert!(rej.notice.as_ref().unwrap().text.contains("rejected: busy"));

        // 4. Conflict -> warn notice.
        let cf = run_with_reply(
            "cf.sock",
            RpcResponse::Conflict(ConflictReason::PoolLocked {
                holder_pid: Some(42),
            }),
            scrub_action,
        );
        assert!(!cf.read_only);
        assert!(cf.notice.as_ref().unwrap().text.contains("conflict"));

        // 5. Unexpected variant (Pong) -> error notice.
        let unexp = run_with_reply("pong.sock", RpcResponse::Pong, scrub_action);
        assert!(!unexp.read_only);
        assert!(
            unexp
                .notice
                .as_ref()
                .unwrap()
                .text
                .contains("unexpected reply")
        );

        // 6. Connect PermissionDenied (non-root only).
        if std::os::unix::fs::MetadataExt::uid(&std::fs::metadata("/proc/self").unwrap()) != 0 {
            use std::os::unix::fs::PermissionsExt;
            let psock = tmp.path().join("noperm.sock");
            let srv = ipc::serve_fn(&psock, |_| RpcResponse::Ok).unwrap();
            std::fs::set_permissions(&psock, std::fs::Permissions::from_mode(0o000)).unwrap();
            let out = perform_tui_action(scrub_action(psock.clone()));
            let _ = std::fs::set_permissions(&psock, std::fs::Permissions::from_mode(0o600));
            srv.shutdown().unwrap();
            assert!(out.read_only);
            assert!(out.notice.is_none());
        }

        // 7. Missing socket -> NotRunning error notice.
        let missing = perform_tui_action(scrub_action(tmp.path().join("missing.sock")));
        assert!(!missing.read_only);
        assert!(missing.notice.as_ref().unwrap().text.contains("failed:"));
    }

    #[test]
    fn spawn_poller_thread_covers_admin_mon_fallback_events_reboot_and_disconnect() {
        use crate::test_support::{sample_array_status, short_tempdir, status_info_from_array};
        use std::sync::atomic::AtomicUsize;

        let tmp = short_tempdir();
        let make_status = |boot_id: u64| {
            let mut info = status_info_from_array(sample_array_status("tank", Guid([0x44; 16])));
            info.boot_id = boot_id;
            info
        };

        // A. admin_sock live -> read_only=false, Events with missed>0, boot_id change re-fetches Status.
        let admin_sock = tmp.path().join("admin.sock");
        let mon_sock = tmp.path().join("mon.sock");
        let calls = Arc::new(AtomicUsize::new(0));
        let calls_bg = Arc::clone(&calls);
        let st_count = Arc::new(AtomicUsize::new(0));
        let st_bg = Arc::clone(&st_count);
        let srv = ipc::serve_fn(&admin_sock, move |req| match req {
            RpcRequest::Status => {
                let n = st_bg.fetch_add(1, Ordering::AcqRel);
                RpcResponse::Status(make_status(if n == 0 { 10 } else { 11 }))
            }
            RpcRequest::Events { .. } => {
                let n = calls_bg.fetch_add(1, Ordering::AcqRel);
                if n == 0 {
                    RpcResponse::Events {
                        events: vec![ArrayEvent {
                            seq: 5,
                            boot_id: 10,
                            timestamp_unix_ms: 1_700_000_000_000,
                            uptime_ms: 1_000,
                            severity: Severity::Info,
                            kind: EventKind::JobStarted {
                                op: OpKind::Verify,
                                disk: None,
                                guid: None,
                            },
                        }],
                        latest_seq: 5,
                        missed: 2,
                        boot_id: 10,
                    }
                } else if n == 1 {
                    // Simulate reboot (boot_id 10 -> 11) -> breaks loop to re-fetch Status.
                    RpcResponse::Events {
                        events: Vec::new(),
                        latest_seq: 1,
                        missed: 0,
                        boot_id: 11,
                    }
                } else {
                    RpcResponse::Error {
                        code: RpcErrorCode::Internal,
                        message: "boom".into(),
                    }
                }
            }
            _ => RpcResponse::Pong,
        })
        .unwrap();

        let (tx, rx) = mpsc::channel();
        let stop = Arc::new(AtomicBool::new(false));
        let jh = spawn_poller_thread(0, admin_sock, mon_sock, 100, tx, Arc::clone(&stop)).unwrap();

        let mut saw_status_ro_false = false;
        let mut saw_missed_events = false;
        let mut saw_reboot_status = false;
        let mut saw_disconnect = false;
        let deadline = Instant::now() + Duration::from_secs(5);
        while Instant::now() < deadline
            && !(saw_status_ro_false && saw_missed_events && saw_reboot_status && saw_disconnect)
        {
            if let Ok(msg) = rx.recv_timeout(Duration::from_millis(200)) {
                match msg {
                    PollMsg::Status {
                        read_only, info, ..
                    } => {
                        if !read_only && info.boot_id == 10 {
                            saw_status_ro_false = true;
                        } else if info.boot_id == 11 {
                            saw_reboot_status = true;
                        }
                    }
                    PollMsg::Events { missed, events, .. } => {
                        if missed == 2 && events.len() == 1 {
                            saw_missed_events = true;
                        }
                    }
                    PollMsg::Disconnected(0) => saw_disconnect = true,
                    _ => {}
                }
            }
        }
        stop.store(true, Ordering::Release);
        jh.join().unwrap();
        srv.shutdown().unwrap();
        assert!(saw_status_ro_false);
        assert!(saw_missed_events);
        assert!(saw_reboot_status);
        assert!(saw_disconnect);

        // B. mon_sock fallback when admin_sock missing -> read_only=true.
        let mon_only = tmp.path().join("only.mon.sock");
        let srv_mon = ipc::serve_fn(&mon_only, move |req| match req {
            RpcRequest::Status => RpcResponse::Status(make_status(7)),
            RpcRequest::Events { .. } => RpcResponse::Events {
                events: Vec::new(),
                latest_seq: 0,
                missed: 0,
                boot_id: 7,
            },
            _ => RpcResponse::Pong,
        })
        .unwrap();
        let (tx, rx) = mpsc::channel();
        let stop = Arc::new(AtomicBool::new(false));
        let jh = spawn_poller_thread(
            1,
            tmp.path().join("no-admin.sock"),
            mon_only,
            100,
            tx,
            Arc::clone(&stop),
        )
        .unwrap();
        let msg = rx.recv_timeout(Duration::from_secs(3)).unwrap();
        assert!(matches!(
            msg,
            PollMsg::Status {
                pool_idx: 1,
                read_only: true,
                ..
            }
        ));
        stop.store(true, Ordering::Release);
        jh.join().unwrap();
        srv_mon.shutdown().unwrap();

        // C. Neither socket exists -> Disconnected.
        let (tx, rx) = mpsc::channel();
        let stop = Arc::new(AtomicBool::new(false));
        let jh = spawn_poller_thread(
            2,
            tmp.path().join("absent.admin.sock"),
            tmp.path().join("absent.mon.sock"),
            100,
            tx,
            Arc::clone(&stop),
        )
        .unwrap();
        assert!(matches!(
            rx.recv_timeout(Duration::from_secs(3)).unwrap(),
            PollMsg::Disconnected(2)
        ));
        stop.store(true, Ordering::Release);
        jh.join().unwrap();

        // D. status() error -> Disconnected.
        let bad_sock = tmp.path().join("bad_status.sock");
        let srv_bad = ipc::serve_fn(&bad_sock, |_| RpcResponse::Error {
            code: RpcErrorCode::Internal,
            message: "status boom".into(),
        })
        .unwrap();
        let (tx, rx) = mpsc::channel();
        let stop = Arc::new(AtomicBool::new(false));
        let jh =
            spawn_poller_thread(3, bad_sock.clone(), bad_sock, 100, tx, Arc::clone(&stop)).unwrap();
        assert!(matches!(
            rx.recv_timeout(Duration::from_secs(3)).unwrap(),
            PollMsg::Disconnected(3)
        ));
        stop.store(true, Ordering::Release);
        jh.join().unwrap();
        srv_bad.shutdown().unwrap();
    }

    #[test]
    fn action_worker_poller_group_and_empty_run_tui() {
        use crate::test_support::short_tempdir;

        // run_tui rejects empty pool list before touching terminal raw mode.
        let err = run_tui(&[], 0, 1_000, false).unwrap_err();
        assert!(err.to_string().contains("no live pools"));

        let tmp = short_tempdir();
        let sock = tmp.path().join("act.sock");
        let srv = ipc::serve_fn(&sock, |_| RpcResponse::Ok).unwrap();
        let stop = Arc::new(AtomicBool::new(false));
        let (action_tx, action_rx) = mpsc::channel();
        let (msg_tx, msg_rx) = mpsc::channel();
        let mut group = PollerGroup::new(Arc::clone(&stop), action_tx);
        group.push(spawn_action_worker(action_rx, msg_tx, Arc::clone(&stop)).unwrap());
        group.send_action(TuiAction::Scrub {
            pool_idx: 0,
            admin_sock: sock,
            verify_only: true,
        });
        match msg_rx.recv_timeout(Duration::from_secs(3)).unwrap() {
            PollMsg::ActionResult(out) => {
                assert_eq!(out.pool_idx, 0);
                assert!(out.notice.as_ref().unwrap().text.contains("accepted"));
            }
            _ => panic!("expected ActionResult"),
        }
        group.shutdown();
        srv.shutdown().unwrap();
    }

    fn five_disk_demo_snapshot(boot_id: u64, uptime_ms: u64) -> StatusInfo {
        use crate::test_support::{
            sample_array_status, sample_member_status, status_info_from_array,
        };
        use ferraid_core::meta::MemberRole;

        let mut st = sample_array_status(
            "demo",
            Guid([
                0xeb, 0xbb, 0xdd, 0x76, 0x45, 0xbd, 0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88,
                0x99, 0xaa,
            ]),
        );
        st.config_seqno = 2;
        st.state = ArrayState::Healthy;
        st.dirty_regions = 1;
        st.region_size = 1 << 30;
        st.parity_cover = 381 << 20;
        st.stats.dev_read_bytes = 1_395_864_371;
        st.stats.dev_write_bytes = 293_706_137;
        st.members = vec![
            sample_member_status(0x11, MemberRole::Data, 0, "/dev/mapper/demo-d0", 381 << 20),
            sample_member_status(0x22, MemberRole::Data, 1, "/dev/mapper/demo-d1", 381 << 20),
            sample_member_status(0x33, MemberRole::Data, 2, "/dev/mapper/demo-d2", 381 << 20),
            sample_member_status(
                0x44,
                MemberRole::Parity,
                0,
                "/dev/mapper/demo-p0",
                381 << 20,
            ),
            sample_member_status(
                0x55,
                MemberRole::Parity,
                1,
                "/dev/mapper/demo-p1",
                381 << 20,
            ),
        ];
        st.members[0].metrics.dev_reads = 18_800;
        st.members[0].metrics.dev_writes = 282;
        st.members[0].metrics.dev_read_bytes = 1_395_864_371; // 1.3G
        st.members[0].metrics.dev_write_bytes = 112_092_774; // 107M
        st.members[0].metrics.dev_flushes = 54;

        let mut info = status_info_from_array(st);
        info.boot_id = boot_id;
        info.uptime_ms = uptime_ms;
        let mut hist = LatencyHist::default();
        hist.record_us(150);
        hist.record_us(1_200);
        let mut dev_hist = DevIoClassHist::default();
        dev_hist.data.read = hist;
        info.disk_os = vec![
            DiskOsSnapshot {
                lat: dev_hist,
                last_error_age_ms: None,
            },
            DiskOsSnapshot::default(),
            DiskOsSnapshot::default(),
            DiskOsSnapshot::default(),
            DiskOsSnapshot::default(),
        ];
        info.vdevs = vec![
            sample_mounted_vdev("data-0", "demo", 381 << 20, "/mnt/d0"),
            sample_mounted_vdev("data-1", "demo", 381 << 20, "/mnt/d1"),
            sample_mounted_vdev("data-2", "demo", 381 << 20, "/mnt/d2"),
        ];
        info.vdevs[1].dref = DiskRef::Data(1);
        info.vdevs[1].bdev_path = "/dev/ublkb1".into();
        info.vdevs[2].dref = DiskRef::Data(2);
        info.vdevs[2].bdev_path = "/dev/ublkb2".into();
        info
    }

    #[test]
    fn render_five_disk_drilldown_120x36_and_responsive_100x30_80x24() {
        use ferraid_proto::telemetry::{ArrayLiveTotals, DiskLiveRates, DiskOsRates};

        let s1 = PoolSession::new(
            "demo".into(),
            Guid([0xeb; 16]),
            PathBuf::from("/tmp/demo.admin.sock"),
            PathBuf::from("/tmp/demo.mon.sock"),
        );
        let mut state = AppState::new(vec![s1], 0, 1_000);

        let history: Vec<MetricsSample> = (1..=15)
            .map(|sec| MetricsSample {
                uptime_ms: sec * 1_000,
                dirty_regions: 1,
                array_totals: ArrayLiveTotals {
                    guest_read_iops: 17,
                    guest_write_iops: 29,
                    guest_read_bps: 9 << 20,
                    guest_write_bps: 10 << 20,
                    dev_read_iops: 107,
                    dev_write_iops: 89,
                    dev_read_bps: 39 << 20,
                    dev_write_bps: 30 << 20,
                    guest_p50_us: Some(5_200),
                    guest_p99_us: Some(57_700),
                    dev_p50_us: Some(1_300),
                    dev_p99_us: Some(7_900),
                    write_amp_x100: Some(300),
                    ..Default::default()
                },
                disk_rates: vec![
                    DiskOsRates {
                        io: DiskLiveRates {
                            read_iops: 21,
                            write_iops: 11,
                            read_bps: 40 << 20,
                            write_bps: 4 << 20,
                            read_p50_us: Some(1_300),
                            read_p99_us: Some(8_000),
                            ..Default::default()
                        },
                        ..Default::default()
                    },
                    DiskOsRates::default(),
                    DiskOsRates {
                        io: DiskLiveRates {
                            read_iops: 25,
                            write_iops: 17,
                            read_bps: 10 << 20,
                            write_bps: 6 << 20,
                            ..Default::default()
                        },
                        ..Default::default()
                    },
                    DiskOsRates {
                        io: DiskLiveRates {
                            read_iops: 29,
                            write_iops: 29,
                            read_bps: 10 << 20,
                            write_bps: 40 << 20,
                            ..Default::default()
                        },
                        ..Default::default()
                    },
                    DiskOsRates {
                        io: DiskLiveRates {
                            read_iops: 29,
                            write_iops: 29,
                            read_bps: 10 << 20,
                            write_bps: 10 << 20,
                            ..Default::default()
                        },
                        ..Default::default()
                    },
                ],
                vdev_rates: Vec::new(),
            })
            .collect();
        state.seed_history(0, 77, history);
        state.apply_status(0, five_disk_demo_snapshot(77, 15_200));

        // 1. 120x36 without drill-down: full columns, inline legend, Cumul IO, pool GUID, all 5 disks.
        let mut term120 = Terminal::new(TestBackend::new(120, 36)).unwrap();
        term120.draw(|f| draw(f, &state)).unwrap();
        let full_text = buffer_text(term120.backend());
        assert!(
            full_text.contains("POOL: demo (ebbbdd7645bd)"),
            "got:\n{full_text}"
        );
        assert!(
            full_text.contains("THROUGHPUT (MiB/s · last 60s) ─ Phys R · Phys W · Guest"),
            "inline legend missing:\n{full_text}"
        );
        assert!(full_text.contains("Cumul IO:"), "got:\n{full_text}");
        assert!(full_text.contains("ACT(R│W)"), "got:\n{full_text}");
        assert!(full_text.contains("p50/99ms"), "got:\n{full_text}");
        assert!(full_text.contains("TOTAL(R/W)"), "got:\n{full_text}");
        assert!(full_text.contains("1.3G/107M"), "got:\n{full_text}");
        assert!(
            full_text.contains("█████│"),
            "read meter missing:\n{full_text}"
        );
        assert!(
            full_text.contains("│▓▓▓▓▓"),
            "write meter missing:\n{full_text}"
        );
        for disk in ["data-0", "data-1", "data-2", "parity-0", "parity-1"] {
            assert!(full_text.contains(disk), "missing {disk}:\n{full_text}");
        }

        // 2. 120x36 WITH drill-down: ALL 5 disks MUST remain visible without clipping,
        //    plus PARTUUID, friendly path, LatencyHist, and side-by-side R/W sparklines.
        state.drill_down_open = true;
        term120.draw(|f| draw(f, &state)).unwrap();
        let drill_text = buffer_text(term120.backend());
        for disk in ["data-0", "data-1", "data-2", "parity-0", "parity-1"] {
            assert!(
                drill_text.contains(disk),
                "5-disk drill-down at 120x36 clipped {disk}:\n{drill_text}"
            );
        }
        assert!(
            drill_text.contains(
                "DRILL-DOWN: data-0 · part 111111111111 · /dev/mapper/demo-d0 · /dev/ublkb0"
            ),
            "drill-down title missing identity:\n{drill_text}"
        );
        assert!(
            drill_text.contains("LatencyHist (cumulative,"),
            "got:\n{drill_text}"
        );
        assert!(
            drill_text.contains("Read  (last 60s)"),
            "got:\n{drill_text}"
        );
        assert!(
            drill_text.contains("Write (last 60s)"),
            "got:\n{drill_text}"
        );

        // 3. 100x30 (medium width): hides TOTAL(R/W), keeps ACT(R│W) and INTENT.
        state.drill_down_open = false;
        let mut term100 = Terminal::new(TestBackend::new(100, 30)).unwrap();
        term100.draw(|f| draw(f, &state)).unwrap();
        let med_text = buffer_text(term100.backend());
        assert!(med_text.contains("ACT(R│W)"), "got:\n{med_text}");
        assert!(med_text.contains("INTENT"), "got:\n{med_text}");
        assert!(!med_text.contains("TOTAL(R/W)"), "got:\n{med_text}");
        assert!(med_text.contains("p50/99ms"), "got:\n{med_text}");

        // 4. 80x24 (narrow width): hides TOTAL(R/W), ACT(R│W), INTENT; keeps core columns + /mnt/d0;
        //    drill-down falls back cleanly to LatencyHist only.
        let mut term80 = Terminal::new(TestBackend::new(80, 24)).unwrap();
        term80.draw(|f| draw(f, &state)).unwrap();
        let narrow_text = buffer_text(term80.backend());
        assert!(!narrow_text.contains("TOTAL(R/W)"), "got:\n{narrow_text}");
        assert!(!narrow_text.contains("ACT(R│W)"), "got:\n{narrow_text}");
        assert!(!narrow_text.contains("INTENT"), "got:\n{narrow_text}");
        assert!(narrow_text.contains("p50/99ms"), "got:\n{narrow_text}");
        assert!(narrow_text.contains("/mnt/d0"), "got:\n{narrow_text}");

        state.drill_down_open = true;
        term80.draw(|f| draw(f, &state)).unwrap();
        let narrow_drill = buffer_text(term80.backend());
        assert!(
            narrow_drill.contains("LatencyHist (cumulative,"),
            "got:\n{narrow_drill}"
        );
        assert!(
            !narrow_drill.contains("Read  (last 60s)"),
            "got:\n{narrow_drill}"
        );
    }

    #[test]
    fn header_renders_warning_badge_degraded_rebuild_and_read_only_tag() {
        use ferraid_core::array::DiskHealth;

        let s1 = PoolSession::new(
            "demo".into(),
            Guid([0xeb; 16]),
            PathBuf::from("/tmp/demo.admin.sock"),
            PathBuf::from("/tmp/demo.mon.sock"),
        );
        let mut state = AppState::new(vec![s1], 0, 1_000);
        let mut term = Terminal::new(TestBackend::new(120, 36)).unwrap();

        // 1. Healthy + active member IO errors (empty warnings) -> yellow ▲ healthy (warnings).
        let mut snap_warn = five_disk_demo_snapshot(1, 10_000);
        snap_warn.status.members[0].metrics.read_errors = 2;
        snap_warn.status.read_only = true;
        state.apply_status(0, snap_warn);
        term.draw(|f| draw(f, &state)).unwrap();
        let warn_text = buffer_text(term.backend());
        assert!(
            warn_text.contains("[▲ healthy (warnings)] [READ-ONLY]"),
            "got:\n{warn_text}"
        );

        // 2. Rebuilding with another failed member -> ↻ rebuilding (degraded).
        let mut snap_reb = five_disk_demo_snapshot(1, 11_000);
        snap_reb.status.state = ArrayState::Rebuilding;
        snap_reb.status.members[1].health = DiskHealth::Rebuilding;
        snap_reb.status.members[2].health = DiskHealth::Failed;
        state.apply_status(0, snap_reb);
        term.draw(|f| draw(f, &state)).unwrap();
        let reb_text = buffer_text(term.backend());
        assert!(
            reb_text.contains("[↻ rebuilding (degraded)]"),
            "got:\n{reb_text}"
        );
    }

    #[test]
    fn poller_fetches_history_once_per_boot_before_status_and_reseeds_on_reboot_and_disconnect() {
        use crate::test_support::{sample_array_status, short_tempdir, status_info_from_array};
        use ferraid_proto::telemetry::ArrayLiveTotals;
        use std::sync::Mutex;
        use std::sync::atomic::AtomicUsize;

        let tmp = short_tempdir();
        let admin_sock = tmp.path().join("hist.admin.sock");
        let mon_sock = tmp.path().join("hist.mon.sock");

        let status_calls = Arc::new(AtomicUsize::new(0));
        let hist_calls = Arc::new(AtomicUsize::new(0));
        let req_order = Arc::new(Mutex::new(Vec::<(&'static str, u64)>::new()));
        let sc_bg = Arc::clone(&status_calls);
        let hc_bg = Arc::clone(&hist_calls);
        let ord_bg = Arc::clone(&req_order);

        let srv = ipc::serve_fn(&admin_sock, move |req| match req {
            RpcRequest::Status => {
                let n = sc_bg.fetch_add(1, Ordering::AcqRel);
                // Calls 0, 1: boot 10; call 2: status error (disconnect); call 3: boot 10 reconnect; call 4+: boot 11.
                if n == 2 {
                    ord_bg.lock().unwrap().push(("status_err", 0));
                    return RpcResponse::Error {
                        code: RpcErrorCode::Internal,
                        message: "transient disconnect".into(),
                    };
                }
                let boot_id = if n >= 4 { 11 } else { 10 };
                ord_bg.lock().unwrap().push(("status", boot_id));
                let mut info =
                    status_info_from_array(sample_array_status("tank", Guid([0x55; 16])));
                info.boot_id = boot_id;
                info.uptime_ms = 5_000 + n as u64 * 1_000;
                RpcResponse::Status(info)
            }
            RpcRequest::TelemetryHistory {
                since_uptime_ms,
                limit,
            } => {
                assert_eq!(since_uptime_ms, None);
                assert_eq!(limit, Some(120));
                let n = hc_bg.fetch_add(1, Ordering::AcqRel);
                let boot_id = if sc_bg.load(Ordering::Acquire) >= 5 {
                    11
                } else {
                    10
                };
                ord_bg.lock().unwrap().push(("history", boot_id));
                RpcResponse::TelemetryHistory {
                    boot_id,
                    samples: vec![MetricsSample {
                        uptime_ms: 1_000 + n as u64 * 1_000,
                        dirty_regions: 0,
                        array_totals: ArrayLiveTotals {
                            dev_read_bps: 8 << 20,
                            ..Default::default()
                        },
                        disk_rates: Vec::new(),
                        vdev_rates: Vec::new(),
                    }],
                }
            }
            RpcRequest::Events { .. } => {
                let boot_id = if sc_bg.load(Ordering::Acquire) >= 5 {
                    11
                } else {
                    10
                };
                RpcResponse::Events {
                    events: Vec::new(),
                    latest_seq: 0,
                    missed: 0,
                    boot_id,
                }
            }
            _ => RpcResponse::Pong,
        })
        .unwrap();

        let (tx, rx) = mpsc::channel();
        let stop = Arc::new(AtomicBool::new(false));
        let jh = spawn_poller_thread(0, admin_sock, mon_sock, 40, tx, Arc::clone(&stop)).unwrap();

        let mut log = Vec::<(&'static str, u64)>::new();
        let deadline = Instant::now() + Duration::from_secs(5);
        while Instant::now() < deadline && !log.contains(&("status", 11)) {
            if let Ok(msg) = rx.recv_timeout(Duration::from_millis(100)) {
                match msg {
                    PollMsg::History { boot_id, .. } => log.push(("history", boot_id)),
                    PollMsg::Status { info, .. } => log.push(("status", info.boot_id)),
                    PollMsg::Disconnected(_) => log.push(("disconnect", 0)),
                    _ => {}
                }
            }
        }
        stop.store(true, Ordering::Release);
        jh.join().unwrap();
        srv.shutdown().unwrap();

        // Server received Status FIRST before TelemetryHistory.
        let srv_order = req_order.lock().unwrap().clone();
        assert_eq!(srv_order[0], ("status", 10));
        assert_eq!(srv_order[1], ("history", 10));
        // Second Status on same boot 10 did NOT trigger another TelemetryHistory!
        assert_eq!(srv_order[2], ("status", 10));
        assert_eq!(srv_order[3], ("status_err", 0));
        // Reconnect after disconnect re-fetched history once for boot 10,
        // and reboot to boot 11 fetched history once for boot 11.
        assert_eq!(srv_order[4], ("status", 10));
        assert_eq!(srv_order[5], ("history", 10));
        assert_eq!(srv_order[6], ("status", 11));
        assert_eq!(srv_order[7], ("history", 11));

        // Channel delivered PollMsg::History BEFORE PollMsg::Status on every seed.
        assert_eq!(log[0], ("history", 10));
        assert_eq!(log[1], ("status", 10));
        assert_eq!(log[2], ("status", 10));
        assert_eq!(log[3], ("disconnect", 0));
        assert_eq!(log[4], ("history", 10));
        assert_eq!(log[5], ("status", 10));
        assert_eq!(log[6], ("history", 11));
        assert_eq!(log[7], ("status", 11));
    }
}
