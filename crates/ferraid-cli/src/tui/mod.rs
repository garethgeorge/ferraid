//! Interactive `ratatui` + `crossterm` live dashboard powering `ferraid top`
//! and `ferraid status --watch`.

pub mod state;
pub mod ui;

use std::io;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc;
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

use ferraid_control::control::ipc::{self, EventsReply, IpcClient};
use ferraid_control::control::pool_service::KnownPool;

pub use state::{AppState, ConfirmModal, PoolSession, READ_ONLY_NOTICE, TimeWindow, TuiAction};
pub use ui::{draw, render_dashboard};

enum PollMsg {
    Status(usize, Box<StatusInfo>),
    Events {
        pool_idx: usize,
        events: Vec<ArrayEvent>,
        missed: u64,
    },
    Disconnected(usize),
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
    let slice = Duration::from_millis(50);
    let mut slept = Duration::ZERO;
    while slept < total && !stop.load(Ordering::Acquire) {
        let step = slice.min(total - slept);
        std::thread::sleep(step);
        slept += step;
    }
}

fn advance_status_boot_id(boot_id: u64, last_boot_id: &mut Option<u64>, cursor: &mut Option<u64>) {
    if last_boot_id.is_some_and(|prev| prev != boot_id) {
        *cursor = None;
    }
    *last_boot_id = Some(boot_id);
}

fn advance_event_cursor(
    reply: &EventsReply,
    last_boot_id: &mut Option<u64>,
    cursor: &mut Option<u64>,
) -> (bool, bool) {
    if last_boot_id.is_some_and(|prev| prev != reply.boot_id) {
        *last_boot_id = Some(reply.boot_id);
        let had_stale_cursor = cursor.is_some();
        *cursor = None;
        if had_stale_cursor {
            return (true, false);
        }
    } else {
        *last_boot_id = Some(reply.boot_id);
    }
    let prev_cursor = *cursor;
    let max_event_seq = reply.events.last().map_or(0, |e| e.seq);
    let next_seq = reply.latest_seq.max(max_event_seq);
    let new_cursor = Some(cursor.unwrap_or(0).max(next_seq));
    let had_new_events = !reply.events.is_empty() && new_cursor != prev_cursor;
    *cursor = new_cursor;
    (false, had_new_events)
}

fn spawn_poller_thread(
    pool_idx: usize,
    admin_sock: PathBuf,
    mon_sock: PathBuf,
    interval_ms: u64,
    tx: mpsc::Sender<PollMsg>,
    stop: Arc<AtomicBool>,
) {
    let _ = std::thread::Builder::new()
        .name(format!("ferraid-tui-poll-{pool_idx}"))
        .spawn(move || {
            let mut cursor: Option<u64> = None;
            let mut last_boot_id: Option<u64> = None;
            while !stop.load(Ordering::Acquire) {
                let Ok(client) = IpcClient::connect_read_only(&admin_sock, &mon_sock) else {
                    if stop.load(Ordering::Acquire) {
                        return;
                    }
                    if tx.send(PollMsg::Disconnected(pool_idx)).is_err() {
                        return;
                    }
                    // Wait briefly before reconnecting (handles UBLK_F_USER_RECOVERY restarts).
                    sleep_interruptible(&stop, Duration::from_millis(500));
                    continue;
                };
                match client.call(&RpcRequest::Status) {
                    Ok(RpcResponse::Status(info)) => {
                        advance_status_boot_id(info.boot_id, &mut last_boot_id, &mut cursor);
                        if tx.send(PollMsg::Status(pool_idx, Box::new(info))).is_err() {
                            return;
                        }
                    }
                    Ok(_) | Err(_) => {
                        if stop.load(Ordering::Acquire) {
                            return;
                        }
                        if tx.send(PollMsg::Disconnected(pool_idx)).is_err() {
                            return;
                        }
                        // Wait briefly before reconnecting (handles UBLK_F_USER_RECOVERY restarts).
                        sleep_interruptible(&stop, Duration::from_millis(500));
                        continue;
                    }
                }

                let deadline = Instant::now() + Duration::from_millis(interval_ms);
                let mut first_wait = true;
                loop {
                    if stop.load(Ordering::Acquire) {
                        return;
                    }
                    let wait_ms = if first_wait {
                        first_wait = false;
                        interval_ms
                    } else {
                        let rem = deadline
                            .saturating_duration_since(Instant::now())
                            .as_millis() as u64;
                        if rem == 0 {
                            break;
                        }
                        rem.min(interval_ms)
                    };
                    match client.events(cursor, None, Some(wait_ms)) {
                        Ok(reply) => {
                            let (boot_changed, had_new_events) =
                                advance_event_cursor(&reply, &mut last_boot_id, &mut cursor);
                            if boot_changed {
                                break;
                            }
                            let is_empty = reply.events.is_empty();
                            if (!is_empty || reply.missed > 0)
                                && tx
                                    .send(PollMsg::Events {
                                        pool_idx,
                                        events: reply.events,
                                        missed: reply.missed,
                                    })
                                    .is_err()
                            {
                                return;
                            }
                            if is_empty || !had_new_events {
                                break;
                            }
                        }
                        Err(_) => {
                            if stop.load(Ordering::Acquire) {
                                return;
                            }
                            if tx.send(PollMsg::Disconnected(pool_idx)).is_err() {
                                return;
                            }
                            sleep_interruptible(&stop, Duration::from_millis(500));
                            break;
                        }
                    }
                }
            }
        });
}

fn execute_tui_action(state: &mut AppState, action: TuiAction) {
    let (pool_idx, sock, req, label) = match action {
        TuiAction::JobControl {
            pool_idx,
            admin_sock,
            op,
            action,
        } => (
            pool_idx,
            admin_sock,
            RpcRequest::JobControl { op, action },
            format!("{action:?} {}", op.name()),
        ),
        TuiAction::Scrub {
            pool_idx,
            admin_sock,
            verify_only,
        } => (
            pool_idx,
            admin_sock,
            RpcRequest::Scrub { verify_only },
            if verify_only {
                "verify".into()
            } else {
                "scrub".into()
            },
        ),
    };

    match ipc::request(&sock, &req) {
        Ok(RpcResponse::Ok | RpcResponse::Accepted { .. }) => {
            state.footer_notice = Some(format!("{label}: accepted"));
        }
        Ok(RpcResponse::Error {
            code: RpcErrorCode::PermissionDenied,
            ..
        }) => {
            state.mark_pool_read_only(pool_idx);
        }
        Ok(RpcResponse::Error { message, .. }) => {
            state.footer_notice = Some(format!("{label} rejected: {message}"));
        }
        Ok(RpcResponse::Conflict(reason)) => {
            state.footer_notice = Some(format!("{label} conflict: {reason:?}"));
        }
        Ok(other) => {
            state.footer_notice = Some(format!("{label}: unexpected reply {other:?}"));
        }
        Err(e)
            if e.chain().any(|cause| {
                cause
                    .downcast_ref::<std::io::Error>()
                    .is_some_and(|ioe| ioe.kind() == std::io::ErrorKind::PermissionDenied)
            }) =>
        {
            state.mark_pool_read_only(pool_idx);
        }
        Err(e) => {
            state.footer_notice = Some(format!("{label} failed: {e:#}"));
        }
    }
}

/// Launch the full-screen interactive `ferraid top` / `ferraid status -w`
/// dashboard against one or more live pools.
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
    let stop = Arc::new(AtomicBool::new(false));
    for (idx, p) in pools.iter().enumerate() {
        spawn_poller_thread(
            idx,
            p.admin_sock.clone(),
            p.mon_sock.clone(),
            interval_ms,
            tx.clone(),
            Arc::clone(&stop),
        );
    }
    drop(tx);

    let _guard = TerminalGuard::enter()?;
    let backend = CrosstermBackend::new(io::stdout());
    let mut terminal = Terminal::new(backend).context("initialize ratatui terminal")?;
    terminal.clear().ok();

    while !state.should_quit {
        while let Ok(msg) = rx.try_recv() {
            match msg {
                PollMsg::Status(idx, info) => state.apply_status(idx, *info),
                PollMsg::Events {
                    pool_idx,
                    events,
                    missed,
                } => state.apply_events(pool_idx, events, missed),
                PollMsg::Disconnected(idx) => state.mark_disconnected(idx),
            }
        }

        terminal
            .draw(|frame| ui::draw(frame, &state))
            .context("draw TUI frame")?;

        if event::poll(Duration::from_millis(100)).unwrap_or(false)
            && let Ok(Event::Key(key)) = event::read()
            && let Some(action) = state.handle_key(key)
        {
            execute_tui_action(&mut state, action);
        }
    }

    stop.store(true, Ordering::Release);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support::{sample_mounted_vdev, sample_status_info, with_boot_uptime};
    use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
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
                snapshot: LiveJobSnapshot::Rebuild(RebuildReport {
                    target: DiskRef::Data(0),
                    progress: Progress {
                        kind: OpKind::Rebuild,
                        unit: OpUnit::Granules,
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
            snap.uptime_secs = 300 + i;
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
                snapshot: LiveJobSnapshot::Rebuild(RebuildReport {
                    target: DiskRef::Data(0),
                    progress: Progress {
                        kind: OpKind::Rebuild,
                        unit: OpUnit::Granules,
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

        // 4. [Tab] switches to pool 2 ('backup').
        assert!(state.handle_key(key(KeyCode::Tab)).is_none());
        term.draw(|f| draw(f, &state)).unwrap();
        let text4 = buffer_text(term.backend());
        assert!(text4.contains("POOL: backup"), "got:\n{text4}");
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

        // Read-only peer (ferraid-mon): hotkeys [p]/[c]/[s] are blocked with clear notice.
        state.mark_pool_read_only(0);
        assert!(state.handle_key(key(KeyCode::Char('c'))).is_none());
        assert!(state.modal.is_none());
        assert!(state.handle_key(key(KeyCode::Char('s'))).is_none());
        assert!(state.modal.is_none());
        assert_eq!(state.footer_notice.as_deref(), Some(READ_ONLY_NOTICE));

        term.draw(|f| draw(f, &state)).unwrap();
        let ro_text = buffer_text(term.backend());
        assert!(
            ro_text.contains(READ_ONLY_NOTICE),
            "read-only footer notice must render:\n{ro_text}"
        );
    }

    #[test]
    fn poller_cursor_advances_and_resets_on_boot_id_change() {
        let mut last_boot_id = None;
        let mut cursor = None;

        // Initial boot_id=10 Status leaves cursor at None.
        advance_status_boot_id(10, &mut last_boot_id, &mut cursor);
        assert_eq!(last_boot_id, Some(10));
        assert_eq!(cursor, None);

        // Events reply on boot_id=10 advances cursor to seq=42.
        let reply1 = EventsReply {
            events: vec![ArrayEvent {
                seq: 42,
                boot_id: 10,
                timestamp_unix_ms: 1_700_000_010_000,
                uptime_ms: 10_000,
                severity: Severity::Info,
                kind: EventKind::JobStarted { op: OpKind::Scrub },
            }],
            latest_seq: 42,
            missed: 0,
            boot_id: 10,
        };
        assert_eq!(
            advance_event_cursor(&reply1, &mut last_boot_id, &mut cursor),
            (false, true)
        );
        assert_eq!(cursor, Some(42));

        // Same boot_id=10 Status preserves cursor=42.
        advance_status_boot_id(10, &mut last_boot_id, &mut cursor);
        assert_eq!(cursor, Some(42));

        // Reboot detected in EventsReply (boot_id=11 while cursor=Some(42)) resets cursor=None
        // and signals boot_changed=true so poller re-fetches boot 11 cleanly.
        let reply_reboot = EventsReply {
            events: Vec::new(),
            latest_seq: 1,
            missed: 0,
            boot_id: 11,
        };
        assert_eq!(
            advance_event_cursor(&reply_reboot, &mut last_boot_id, &mut cursor),
            (true, false)
        );
        assert_eq!(last_boot_id, Some(11));
        assert_eq!(cursor, None);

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
        assert_eq!(
            advance_event_cursor(&reply_new_boot, &mut last_boot_id, &mut cursor),
            (false, true)
        );
        assert_eq!(cursor, Some(1));

        // Reboot detected on Status (boot_id=12) also resets cursor=None.
        advance_status_boot_id(12, &mut last_boot_id, &mut cursor);
        assert_eq!(last_boot_id, Some(12));
        assert_eq!(cursor, None);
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
}
