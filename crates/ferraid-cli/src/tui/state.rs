//! Pure client-side state machine for the interactive `ferraid top` /
//! `ferraid status -w` TUI dashboard.
//!
//! Strictly pure (zero TTY / terminal IO) so every keybinding, rolling ring,
//! drill-down toggle, reconnect continuity transition, and read-only hotkey
//! gate is unit-testable with `ratatui::backend::TestBackend`.

use std::collections::VecDeque;
use std::path::PathBuf;

use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
use ferraid_core::array::OpKind;
use ferraid_core::meta::Guid;
use ferraid_proto::rpc::{ArrayEvent, JobAction, MetricsTick, Severity, StatusInfo, StreamFrame};

/// Client-side rolling `MetricsTick` ring capacity (up to 240 s at 1 s).
pub const MAX_RING_SAMPLES: usize = 240;
/// Maximum events retained in the TUI live-event panel.
pub const MAX_EVENT_LOG: usize = 256;

/// Selectable time-series zoom window (`[1]` / `[2]` / `[3]`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TimeWindow {
    Sec30,
    Sec60,
    Sec120,
}

impl TimeWindow {
    pub fn secs(self) -> u64 {
        match self {
            Self::Sec30 => 30,
            Self::Sec60 => 60,
            Self::Sec120 => 120,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Sec30 => "30s",
            Self::Sec60 => "60s",
            Self::Sec120 => "120s",
        }
    }

    /// Number of samples at `interval_ms` needed to cover this window (capped at
    /// `MAX_RING_SAMPLES`).
    pub fn sample_count(self, interval_ms: u64) -> usize {
        let iv = interval_ms.max(1_000);
        ((self.secs() * 1000) / iv).clamp(1, MAX_RING_SAMPLES as u64) as usize
    }
}

/// Inline confirmation modal opened before sending admin mutating RPCs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ConfirmModal {
    PauseOrResume { op: OpKind, paused: bool },
    Cancel { op: OpKind },
    ScrubOrVerify { verify_only: bool },
}

impl ConfirmModal {
    pub fn prompt_text(&self) -> String {
        match self {
            Self::PauseOrResume { op, paused: false } => {
                format!("Pause running {} job? [y/N]", op.name())
            }
            Self::PauseOrResume { op, paused: true } => {
                format!("Resume paused {} job? [y/N]", op.name())
            }
            Self::Cancel { op } => {
                format!("Cancel running {} job? [y/N]", op.name())
            }
            Self::ScrubOrVerify { verify_only: false } => {
                "Start background parity scrub? [y/N]".into()
            }
            Self::ScrubOrVerify { verify_only: true } => {
                "Start read-only parity verification? [y/N]".into()
            }
        }
    }
}

/// Outbound admin RPC action requested by a confirmed TUI hotkey.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TuiAction {
    JobControl {
        pool_idx: usize,
        pool_sock: PathBuf,
        op: OpKind,
        action: JobAction,
    },
    Scrub {
        pool_idx: usize,
        pool_sock: PathBuf,
        verify_only: bool,
    },
}

/// Live telemetry and event state for one pool watched by the TUI.
#[derive(Debug, Clone)]
pub struct PoolSession {
    pub pool_name: String,
    pub pool_guid: Guid,
    pub pool_sock: PathBuf,
    pub snapshot: Option<StatusInfo>,
    pub last_boot_id: Option<u64>,
    pub ticks: VecDeque<MetricsTick>,
    pub events: VecDeque<ArrayEvent>,
    pub reconnecting: bool,
    pub lagged_skipped: u64,
    pub peer_read_only: bool,
}

impl PoolSession {
    pub fn new(pool_name: String, pool_guid: Guid, pool_sock: PathBuf) -> Self {
        Self {
            pool_name,
            pool_guid,
            pool_sock,
            snapshot: None,
            last_boot_id: None,
            ticks: VecDeque::with_capacity(MAX_RING_SAMPLES),
            events: VecDeque::with_capacity(MAX_EVENT_LOG),
            reconnecting: false,
            lagged_skipped: 0,
            peer_read_only: false,
        }
    }

    pub fn apply_frame(&mut self, frame: StreamFrame) {
        match frame {
            StreamFrame::Snapshot(info) => {
                let info = *info;
                self.reconnecting = false;
                self.pool_name = info.status.array_name.clone();
                let boot_changed = self.last_boot_id.is_some_and(|prev| prev != info.boot_id);
                self.last_boot_id = Some(info.boot_id);
                if self.events.is_empty() || boot_changed {
                    for ev in &info.recent_events {
                        self.push_event(ev.clone());
                    }
                }
                self.snapshot = Some(info);
            }
            StreamFrame::MetricsTick(tick) => {
                self.reconnecting = false;
                // Patch cached StatusInfo live fields so tables stay fresh
                // between 10 s Snapshot resyncs.
                if let Some(ref mut snap) = self.snapshot {
                    snap.status.dirty_regions = tick.dirty_regions;
                    snap.status.ops = tick.ops.clone();
                    snap.array_totals = tick.array_totals;
                    for dt in &tick.disks {
                        let idx = dt.member_idx as usize;
                        if let Some(m) = snap.status.members.get_mut(idx) {
                            m.metrics.inflight = dt.inflight;
                            m.metrics.read_errors = dt.read_errors;
                            m.metrics.write_errors = dt.write_errors;
                            m.metrics.intent_errors = dt.intent_errors;
                        }
                        if let Some(os) = snap.disk_os.get_mut(idx) {
                            os.rates = dt.rates;
                            os.intent_writes_per_sec = dt.intent_writes_per_sec;
                            os.intent_p99_us = dt.intent_p99_us;
                        }
                    }
                    for vt in &tick.vdevs {
                        if let Some(v) = snap.vdevs.get_mut(vt.vdev_idx as usize) {
                            v.guest_rates = vt.guest_rates;
                        }
                    }
                }
                if self.ticks.len() >= MAX_RING_SAMPLES {
                    self.ticks.pop_front();
                }
                self.ticks.push_back(tick);
            }
            StreamFrame::Event(ev) => {
                self.reconnecting = false;
                self.push_event(ev);
            }
            StreamFrame::Lagged { skipped_events } => {
                self.lagged_skipped = self.lagged_skipped.saturating_add(skipped_events);
            }
            StreamFrame::StopPhase { .. } | StreamFrame::Done { .. } => {
                self.reconnecting = true;
            }
        }
    }

    pub fn mark_disconnected(&mut self) {
        self.reconnecting = true;
    }

    fn push_event(&mut self, ev: ArrayEvent) {
        if self
            .events
            .iter()
            .any(|e| e.boot_id == ev.boot_id && e.seq == ev.seq)
        {
            return;
        }
        if self.events.len() >= MAX_EVENT_LOG {
            self.events.pop_front();
        }
        self.events.push_back(ev);
    }

    /// Extract recent throughput samples `(x_sec_ago, phys_r_mib, phys_w_mib, guest_rw_mib)`
    /// for the selected [`TimeWindow`].
    pub fn throughput_series(
        &self,
        window: TimeWindow,
        interval_ms: u64,
    ) -> Vec<(f64, f64, f64, f64)> {
        let max_n = window.sample_count(interval_ms);
        let skip = self.ticks.len().saturating_sub(max_n);
        let slice_len = self.ticks.len().saturating_sub(skip);
        let dt_s = interval_ms.max(1_000) as f64 / 1000.0;
        let to_mib = |bps: u64| bps as f64 / (1024.0 * 1024.0);
        self.ticks
            .iter()
            .skip(skip)
            .enumerate()
            .map(|(i, tick)| {
                let x = -((slice_len.saturating_sub(1 + i)) as f64) * dt_s;
                let t = &tick.array_totals;
                (
                    x,
                    to_mib(t.dev_read_bps),
                    to_mib(t.dev_write_bps),
                    to_mib(t.guest_read_bps.saturating_add(t.guest_write_bps)),
                )
            })
            .collect()
    }

    /// Recent per-disk total bandwidth samples (KiB/s) for inline mini sparkline.
    pub fn disk_bw_sparkline(&self, member_idx: usize, max_points: usize) -> Vec<u64> {
        let skip = self.ticks.len().saturating_sub(max_points);
        self.ticks
            .iter()
            .skip(skip)
            .map(|tick| {
                tick.disks
                    .iter()
                    .find(|d| d.member_idx as usize == member_idx)
                    .map(|d| (d.rates.read_bps.saturating_add(d.rates.write_bps)) / 1024)
                    .unwrap_or(0)
            })
            .collect()
    }

    /// Recent latency p99 values in microseconds (`guest_p99`, `disk_p99`) for sparklines.
    pub fn latency_p99_series(&self, max_points: usize) -> (Vec<u64>, Vec<u64>) {
        let skip = self.ticks.len().saturating_sub(max_points);
        let mut guest = Vec::new();
        let mut disk = Vec::new();
        for tick in self.ticks.iter().skip(skip) {
            guest.push(tick.array_totals.guest_p99_us.unwrap_or(0));
            disk.push(tick.array_totals.dev_p99_us.unwrap_or(0));
        }
        (guest, disk)
    }

    pub fn filtered_events(&self, errors_warns_only: bool) -> Vec<&ArrayEvent> {
        self.events
            .iter()
            .rev()
            .filter(|e| {
                !errors_warns_only || matches!(e.severity, Severity::Warn | Severity::Error)
            })
            .collect()
    }
}

/// Root TUI application state.
pub struct AppState {
    pub pools: Vec<PoolSession>,
    pub active_pool: usize,
    pub interval_ms: u64,
    pub use_color: bool,
    pub window: TimeWindow,
    pub selected_disk: usize,
    pub drill_down_open: bool,
    pub errors_warns_only: bool,
    pub modal: Option<ConfirmModal>,
    pub footer_notice: Option<String>,
    pub should_quit: bool,
}

pub const READ_ONLY_NOTICE: &str = "read-only session (ferraid-mon): control keys disabled";

impl AppState {
    pub fn new(pools: Vec<PoolSession>, initial_pool: usize, interval_ms: u64) -> Self {
        let active_pool = if pools.is_empty() {
            0
        } else {
            initial_pool.min(pools.len() - 1)
        };
        Self {
            pools,
            active_pool,
            interval_ms: interval_ms.clamp(1_000, 60_000),
            use_color: true,
            window: TimeWindow::Sec60,
            selected_disk: 0,
            drill_down_open: false,
            errors_warns_only: false,
            modal: None,
            footer_notice: None,
            should_quit: false,
        }
    }

    pub fn with_color(mut self, use_color: bool) -> Self {
        self.use_color = use_color;
        self
    }

    pub fn current_pool(&self) -> Option<&PoolSession> {
        self.pools.get(self.active_pool)
    }

    pub fn current_pool_mut(&mut self) -> Option<&mut PoolSession> {
        self.pools.get_mut(self.active_pool)
    }

    pub fn apply_frame(&mut self, pool_idx: usize, frame: StreamFrame) {
        if let Some(pool) = self.pools.get_mut(pool_idx) {
            pool.apply_frame(frame);
            if pool_idx == self.active_pool {
                self.clamp_selected_disk();
            }
        }
    }

    pub fn mark_disconnected(&mut self, pool_idx: usize) {
        if let Some(pool) = self.pools.get_mut(pool_idx) {
            pool.mark_disconnected();
        }
    }

    pub fn mark_pool_read_only(&mut self, pool_idx: usize) {
        if let Some(pool) = self.pools.get_mut(pool_idx) {
            pool.peer_read_only = true;
        }
        self.footer_notice = Some(READ_ONLY_NOTICE.into());
    }

    fn clamp_selected_disk(&mut self) {
        let count = self
            .current_pool()
            .and_then(|p| p.snapshot.as_ref())
            .map(|s| s.status.members.len())
            .unwrap_or(0);
        if count == 0 {
            self.selected_disk = 0;
        } else if self.selected_disk >= count {
            self.selected_disk = count - 1;
        }
    }

    /// Handle one keyboard event, returning an optional admin [`TuiAction`]
    /// to dispatch over `pool.sock`.
    pub fn handle_key(&mut self, key: KeyEvent) -> Option<TuiAction> {
        // Ctrl+C always exits cleanly.
        if key.code == KeyCode::Char('c') && key.modifiers.contains(KeyModifiers::CONTROL) {
            self.should_quit = true;
            return None;
        }

        // Handle active confirmation modal first.
        if let Some(modal) = self.modal.clone() {
            match key.code {
                KeyCode::Char('y') | KeyCode::Char('Y') | KeyCode::Enter => {
                    self.modal = None;
                    let pool = self.current_pool()?;
                    let sock = pool.pool_sock.clone();
                    let pool_idx = self.active_pool;
                    return match modal {
                        ConfirmModal::PauseOrResume { op, paused } => Some(TuiAction::JobControl {
                            pool_idx,
                            pool_sock: sock,
                            op,
                            action: if paused {
                                JobAction::Resume
                            } else {
                                JobAction::Pause
                            },
                        }),
                        ConfirmModal::Cancel { op } => Some(TuiAction::JobControl {
                            pool_idx,
                            pool_sock: sock,
                            op,
                            action: JobAction::Cancel,
                        }),
                        ConfirmModal::ScrubOrVerify { verify_only } => Some(TuiAction::Scrub {
                            pool_idx,
                            pool_sock: sock,
                            verify_only,
                        }),
                    };
                }
                KeyCode::Char('n') | KeyCode::Char('N') | KeyCode::Esc => {
                    self.modal = None;
                    self.footer_notice = Some("cancelled".into());
                }
                _ => {}
            }
            return None;
        }

        match key.code {
            KeyCode::Char('q') => {
                self.should_quit = true;
            }
            KeyCode::Esc => {
                if self.drill_down_open {
                    self.drill_down_open = false;
                } else {
                    self.should_quit = true;
                }
            }
            KeyCode::Up | KeyCode::Char('k') => {
                self.selected_disk = self.selected_disk.saturating_sub(1);
            }
            KeyCode::Down | KeyCode::Char('j') => {
                let count = self
                    .current_pool()
                    .and_then(|p| p.snapshot.as_ref())
                    .map(|s| s.status.members.len())
                    .unwrap_or(0);
                if count > 0 && self.selected_disk + 1 < count {
                    self.selected_disk += 1;
                }
            }
            KeyCode::Enter => {
                self.drill_down_open = !self.drill_down_open;
            }
            KeyCode::Char('1') => {
                self.window = TimeWindow::Sec30;
                self.footer_notice = Some("graph window: 30s".into());
            }
            KeyCode::Char('2') => {
                self.window = TimeWindow::Sec60;
                self.footer_notice = Some("graph window: 60s".into());
            }
            KeyCode::Char('3') => {
                self.window = TimeWindow::Sec120;
                self.footer_notice = Some("graph window: 120s".into());
            }
            KeyCode::Char('e') => {
                self.errors_warns_only = !self.errors_warns_only;
                self.footer_notice = Some(if self.errors_warns_only {
                    "events filter: errors & warnings only".into()
                } else {
                    "events filter: all severities".into()
                });
            }
            KeyCode::Tab => {
                if self.pools.len() > 1 {
                    self.active_pool = (self.active_pool + 1) % self.pools.len();
                    self.selected_disk = 0;
                    self.clamp_selected_disk();
                    if let Some(p) = self.current_pool() {
                        self.footer_notice = Some(format!("switched to pool '{}'", p.pool_name));
                    }
                }
            }
            KeyCode::Char('p') => {
                let pool = self.current_pool()?;
                if pool.peer_read_only {
                    self.footer_notice = Some(READ_ONLY_NOTICE.into());
                    return None;
                }
                if let Some(op) = pool
                    .snapshot
                    .as_ref()
                    .and_then(|s| s.status.ops.iter().find(|o| o.cancellable))
                {
                    self.modal = Some(ConfirmModal::PauseOrResume {
                        op: op.kind(),
                        paused: op.paused,
                    });
                } else {
                    self.footer_notice = Some("no pausable background job running".into());
                }
            }
            KeyCode::Char('c') => {
                let pool = self.current_pool()?;
                if pool.peer_read_only {
                    self.footer_notice = Some(READ_ONLY_NOTICE.into());
                    return None;
                }
                if let Some(op) = pool
                    .snapshot
                    .as_ref()
                    .and_then(|s| s.status.ops.iter().find(|o| o.cancellable))
                {
                    self.modal = Some(ConfirmModal::Cancel { op: op.kind() });
                } else {
                    self.footer_notice = Some("no cancellable background job running".into());
                }
            }
            KeyCode::Char('s') => {
                let pool = self.current_pool()?;
                if pool.peer_read_only {
                    self.footer_notice = Some(READ_ONLY_NOTICE.into());
                    return None;
                }
                self.modal = Some(ConfirmModal::ScrubOrVerify { verify_only: false });
            }
            KeyCode::Char('v') => {
                let pool = self.current_pool()?;
                if pool.peer_read_only {
                    self.footer_notice = Some(READ_ONLY_NOTICE.into());
                    return None;
                }
                self.modal = Some(ConfirmModal::ScrubOrVerify { verify_only: true });
            }
            _ => {}
        }
        None
    }
}
