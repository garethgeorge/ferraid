//! Interactive `ratatui` + `crossterm` live dashboard powering `ferraid top`
//! and `ferraid status --watch`.

pub mod state;
pub mod ui;

use std::io;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc;
use std::time::Duration;

use anyhow::{Context, Result};
use crossterm::event::{self, Event};
use crossterm::execute;
use crossterm::terminal::{
    EnterAlternateScreen, LeaveAlternateScreen, disable_raw_mode, enable_raw_mode,
};
use ferraid_proto::rpc::{RpcErrorCode, RpcRequest, RpcResponse, StreamFrame};
use ratatui::Terminal;
use ratatui::backend::CrosstermBackend;

use ferraid_control::control::ipc::{self, IpcClient};
use ferraid_control::control::pool_service::KnownPool;

pub use state::{AppState, ConfirmModal, PoolSession, READ_ONLY_NOTICE, TimeWindow, TuiAction};
pub use ui::{draw, render_dashboard};

enum StreamMsg {
    Frame(usize, Box<StreamFrame>),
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

fn subscriber_read_timeout(interval_ms: u64) -> Duration {
    Duration::from_millis((interval_ms.saturating_mul(2)).max(12_000))
}

fn update_subscriber_cursor(
    frame: &StreamFrame,
    last_boot_id: &mut Option<u64>,
    last_event_seq: &mut Option<u64>,
) {
    match frame {
        StreamFrame::Snapshot(info) => {
            if last_boot_id.is_some_and(|prev| prev != info.boot_id) {
                *last_event_seq = None;
            }
            *last_boot_id = Some(info.boot_id);
        }
        StreamFrame::Event(ev) => {
            if last_boot_id.is_some_and(|prev| prev != ev.boot_id) {
                *last_event_seq = None;
            }
            *last_boot_id = Some(ev.boot_id);
            *last_event_seq = Some(ev.seq);
        }
        _ => {}
    }
}

fn spawn_subscriber_thread(
    pool_idx: usize,
    sock: PathBuf,
    interval_ms: u64,
    tx: mpsc::Sender<StreamMsg>,
    stop: Arc<AtomicBool>,
) {
    let _ = std::thread::Builder::new()
        .name(format!("ferraid-tui-sub-{pool_idx}"))
        .spawn(move || {
            let client = IpcClient::new(sock);
            let read_timeout = subscriber_read_timeout(interval_ms);
            let mut last_event_seq: Option<u64> = None;
            let mut last_boot_id: Option<u64> = None;
            while !stop.load(Ordering::Acquire) {
                let stop_inner = Arc::clone(&stop);
                let tx_inner = tx.clone();
                let res = client.subscribe(
                    last_event_seq,
                    Some(interval_ms),
                    Some(10_000),
                    Some(read_timeout),
                    |frame| {
                        update_subscriber_cursor(&frame, &mut last_boot_id, &mut last_event_seq);
                        if tx_inner
                            .send(StreamMsg::Frame(pool_idx, Box::new(frame)))
                            .is_err()
                        {
                            return Ok(false);
                        }
                        Ok(!stop_inner.load(Ordering::Acquire))
                    },
                );
                if stop.load(Ordering::Acquire) {
                    break;
                }
                let _ = res;
                let _ = tx.send(StreamMsg::Disconnected(pool_idx));
                // Wait briefly before reconnecting (handles UBLK_F_USER_RECOVERY restarts).
                for _ in 0..10 {
                    if stop.load(Ordering::Acquire) {
                        return;
                    }
                    std::thread::sleep(Duration::from_millis(50));
                }
            }
        });
}

fn execute_tui_action(state: &mut AppState, action: TuiAction) {
    let (pool_idx, sock, req, label) = match action {
        TuiAction::JobControl {
            pool_idx,
            pool_sock,
            op,
            action,
        } => (
            pool_idx,
            pool_sock,
            RpcRequest::JobControl { op, action },
            format!("{action:?} {}", op.name()),
        ),
        TuiAction::Scrub {
            pool_idx,
            pool_sock,
            verify_only,
        } => (
            pool_idx,
            pool_sock,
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
        .map(|p| PoolSession::new(p.pool_name.clone(), p.pool_guid, p.pool_sock.clone()))
        .collect();
    let mut state = AppState::new(sessions, initial_pool, interval_ms).with_color(use_color);

    let (tx, rx) = mpsc::channel::<StreamMsg>();
    let stop = Arc::new(AtomicBool::new(false));
    for (idx, p) in pools.iter().enumerate() {
        spawn_subscriber_thread(
            idx,
            p.pool_sock.clone(),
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
                StreamMsg::Frame(idx, frame) => state.apply_frame(idx, *frame),
                StreamMsg::Disconnected(idx) => state.mark_disconnected(idx),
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
    use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
    use ferraid_core::array::{ArrayStats, DiskHealth, OpKind, OpUnit, Progress, RebuildReport};
    use ferraid_core::disk::DiskMetrics;
    use ferraid_core::disk_ref::DiskRef;
    use ferraid_core::meta::{Guid, MemberRole, MemberState, MetadataMode, ParityScheme};
    use ferraid_proto::rpc::{
        ArrayEvent, ArrayLiveTotals, DiskLiveRates, DiskOsSnapshot, DiskTickSample, EventKind,
        FailureReason, JobAction, LiveJobSnapshot, MemberStatus, MetadataStatus, MetricsTick,
        OpProgress, Severity, StatusInfo, StreamFrame, VdevMount, VdevStatus, WindowedRate,
    };
    use ferraid_proto::status::{ArrayState, ArrayStatus};
    use ferraid_proto::telemetry::{DevIoClassHist, LatencyHist};
    use ratatui::Terminal;
    use ratatui::backend::TestBackend;

    fn sample_snapshot(name: &str, boot_id: u64, with_job: bool) -> StatusInfo {
        let mut hist = LatencyHist::default();
        hist.record_us(150);
        hist.record_us(1200);
        hist.record_us(2500);
        let mut dev_hist = DevIoClassHist::default();
        dev_hist.data.write = hist;

        let ops = if with_job {
            vec![OpProgress {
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
            }]
        } else {
            Vec::new()
        };

        StatusInfo {
            version: "0.1.0".into(),
            pid: 4120,
            boot_id,
            uptime_secs: 300,
            status: ArrayStatus {
                array_name: name.into(),
                array_guid: Guid([0x8f; 32]),
                config_seqno: 17,
                state: if with_job {
                    ArrayState::Rebuilding
                } else {
                    ArrayState::Healthy
                },
                stats: ArrayStats::default(),
                dirty_regions: 4,
                members: vec![
                    MemberStatus {
                        name: "d0".into(),
                        guid: Guid([1; 32]),
                        role: MemberRole::Data,
                        state: MemberState::Ok,
                        dref: DiskRef::Data(0),
                        dev_path: "/dev/sda1".into(),
                        health: DiskHealth::Healthy,
                        size_bytes: 4 << 30,
                        metrics: DiskMetrics {
                            dev_reads: 1000,
                            dev_writes: 2000,
                            dev_read_bytes: 64 << 20,
                            dev_write_bytes: 128 << 20,
                            dev_flushes: 42,
                            inflight: 2,
                            ..Default::default()
                        },
                        slot: None,
                        io_offset: 0,
                        failure_reason: None,
                    },
                    MemberStatus {
                        name: "p0".into(),
                        guid: Guid([2; 32]),
                        role: MemberRole::Parity,
                        state: MemberState::Ok,
                        dref: DiskRef::Parity(0),
                        dev_path: "/dev/sdb1".into(),
                        health: DiskHealth::Healthy,
                        size_bytes: 4 << 30,
                        metrics: DiskMetrics::default(),
                        slot: None,
                        io_offset: 0,
                        failure_reason: None,
                    },
                ],
                ops,
                last_rebuild: None,
                last_scrub: None,
                last_verify: None,
                last_recovery: None,
                last_idle_clear: None,
                granule_size: 4096,
                region_size: 1 << 30,
                parity_cover: 4 << 30,
                metadata_mode: MetadataMode::Gpt,
                metadata: MetadataStatus::Gpt {
                    copies: 2,
                    intent_dir: None,
                },
                parity_scheme: ParityScheme::Native,
                read_only: false,
                intent_degraded: false,
                intent_degraded_members: Vec::new(),
                warnings: Vec::new(),
                config_redundancy_warning: None,
            },
            array_totals: ArrayLiveTotals {
                guest_read_iops: 65,
                guest_write_iops: 42,
                guest_read_bps: 26 << 20,
                guest_write_bps: 12 << 20,
                dev_read_iops: 587,
                dev_write_iops: 204,
                dev_read_bps: 230 << 20,
                dev_write_bps: 73 << 20,
                intent_writes_per_sec: 18,
                intent_bps: 72 << 10,
                write_amp_x100: Some(581),
                guest_p50_us: Some(1400),
                guest_p99_us: Some(9800),
                dev_p50_us: Some(1100),
                dev_p99_us: Some(6200),
            },
            disk_os: vec![
                DiskOsSnapshot {
                    lat: dev_hist,
                    rates: DiskLiveRates {
                        read_iops: 150,
                        write_iops: 38,
                        read_bps: 60 << 20,
                        write_bps: 11 << 20,
                        read_p50_us: Some(1100),
                        read_p99_us: Some(4800),
                        write_p50_us: Some(1200),
                        write_p99_us: Some(5100),
                    },
                    intent_writes_per_sec: 0,
                    intent_bps: 0,
                    intent_p99_us: None,
                    last_error_age_ms: None,
                },
                DiskOsSnapshot::default(),
            ],
            vdevs: vec![VdevStatus {
                name: "d0".into(),
                dev_id: 0,
                bdev_path: "/dev/ublkb0".into(),
                symlink_path: Some("/dev/disk/by-ferraid/tank/d0".into()),
                size_bytes: 4 << 30,
                mounts: vec![VdevMount {
                    mountpoint: "/mnt/d0".into(),
                    fstype: "xfs".into(),
                    read_only: false,
                    source: "/dev/ublkb0".into(),
                }],
                guest_lat: LatencyHist::default(),
                guest_rates: DiskLiveRates::default(),
            }],
            recent_events: vec![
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
            ],
        }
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
            Guid([0x8f; 32]),
            PathBuf::from("/tmp/a.sock"),
        );
        let s2 = PoolSession::new(
            "backup".into(),
            Guid([0x3c; 32]),
            PathBuf::from("/tmp/b.sock"),
        );
        let mut state = AppState::new(vec![s1, s2], 0, 500);
        assert_eq!(state.interval_ms, 1_000, "interval_ms floor must be 1000ms");

        state.apply_frame(
            0,
            StreamFrame::Snapshot(Box::new(sample_snapshot("tank", 10, true))),
        );
        state.apply_frame(
            1,
            StreamFrame::Snapshot(Box::new(sample_snapshot("backup", 20, false))),
        );

        // Feed 250 MetricsTicks and verify client ring caps at 240.
        for i in 0..250u64 {
            state.apply_frame(
                0,
                StreamFrame::MetricsTick(MetricsTick {
                    uptime_ms: 300_000 + i * 500,
                    config_seqno: 17,
                    dirty_regions: 4,
                    array_totals: ArrayLiveTotals {
                        dev_read_bps: (100 + (i % 50)) << 20,
                        dev_write_bps: (40 + (i % 20)) << 20,
                        guest_read_bps: 25 << 20,
                        guest_write_bps: 12 << 20,
                        write_amp_x100: Some(320),
                        guest_p99_us: Some(4200),
                        dev_p99_us: Some(2800),
                        ..Default::default()
                    },
                    disks: vec![DiskTickSample {
                        member_idx: 0,
                        inflight: 3,
                        rates: DiskLiveRates {
                            read_iops: 100,
                            write_iops: 20,
                            read_bps: 50 << 20,
                            write_bps: 10 << 20,
                            ..Default::default()
                        },
                        intent_writes_per_sec: 0,
                        intent_p99_us: None,
                        read_errors: 0,
                        write_errors: 0,
                        intent_errors: 0,
                    }],
                    vdevs: Vec::new(),
                    ops: state.pools[0].snapshot.as_ref().unwrap().status.ops.clone(),
                }),
            );
        }
        assert_eq!(state.pools[0].ticks.len(), state::MAX_RING_SAMPLES);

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
        assert!(text2.contains("DRILL-DOWN: d0"), "got:\n{text2}");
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
        assert_eq!(state.pools[0].ticks.len(), state::MAX_RING_SAMPLES);

        state.apply_frame(
            0,
            StreamFrame::Snapshot(Box::new(sample_snapshot("tank", 11, true))),
        );
        assert!(!state.pools[0].reconnecting);
        assert_eq!(state.pools[0].ticks.len(), state::MAX_RING_SAMPLES);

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
            Guid([0x8f; 32]),
            PathBuf::from("/tmp/a.sock"),
        );
        let mut state = AppState::new(vec![s1], 0, 500);
        state.apply_frame(
            0,
            StreamFrame::Snapshot(Box::new(sample_snapshot("tank", 1, true))),
        );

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
    fn subscriber_read_timeout_and_boot_id_cursor_reset() {
        assert_eq!(subscriber_read_timeout(500), Duration::from_millis(12_000));
        assert_eq!(
            subscriber_read_timeout(3_500),
            Duration::from_millis(12_000)
        );
        assert_eq!(
            subscriber_read_timeout(5_000),
            Duration::from_millis(12_000)
        );
        assert_eq!(
            subscriber_read_timeout(10_000),
            Duration::from_millis(20_000)
        );

        let mut last_boot_id = None;
        let mut last_event_seq = None;

        // Initial boot_id=10 snapshot + event seq=42.
        update_subscriber_cursor(
            &StreamFrame::Snapshot(Box::new(sample_snapshot("tank", 10, false))),
            &mut last_boot_id,
            &mut last_event_seq,
        );
        assert_eq!(last_boot_id, Some(10));
        assert_eq!(last_event_seq, None);

        update_subscriber_cursor(
            &StreamFrame::Event(ArrayEvent {
                seq: 42,
                boot_id: 10,
                timestamp_unix_ms: 1_700_000_010_000,
                uptime_ms: 10_000,
                severity: Severity::Info,
                kind: EventKind::JobStarted { op: OpKind::Scrub },
            }),
            &mut last_boot_id,
            &mut last_event_seq,
        );
        assert_eq!(last_event_seq, Some(42));

        // Same boot_id snapshot preserves last_event_seq.
        update_subscriber_cursor(
            &StreamFrame::Snapshot(Box::new(sample_snapshot("tank", 10, false))),
            &mut last_boot_id,
            &mut last_event_seq,
        );
        assert_eq!(last_event_seq, Some(42));

        // Restarted worker (new boot_id=11) resets last_event_seq to None!
        update_subscriber_cursor(
            &StreamFrame::Snapshot(Box::new(sample_snapshot("tank", 11, false))),
            &mut last_boot_id,
            &mut last_event_seq,
        );
        assert_eq!(last_boot_id, Some(11));
        assert_eq!(last_event_seq, None);

        // New boot's events start at seq=1 cleanly.
        update_subscriber_cursor(
            &StreamFrame::Event(ArrayEvent {
                seq: 1,
                boot_id: 11,
                timestamp_unix_ms: 1_700_000_020_000,
                uptime_ms: 500,
                severity: Severity::Info,
                kind: EventKind::WorkerRecovered {
                    reattached_vdevs: 1,
                },
            }),
            &mut last_boot_id,
            &mut last_event_seq,
        );
        assert_eq!(last_event_seq, Some(1));
    }

    #[test]
    fn tui_color_never_emits_zero_color_attributes_and_clamps_interval() {
        let s1 = PoolSession::new(
            "tank".into(),
            Guid([0x8f; 32]),
            PathBuf::from("/tmp/a.sock"),
        );
        let mut state = AppState::new(vec![s1], 0, 120_000).with_color(false);
        assert_eq!(state.interval_ms, 60_000);
        state.apply_frame(
            0,
            StreamFrame::Snapshot(Box::new(sample_snapshot("tank", 1, true))),
        );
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
