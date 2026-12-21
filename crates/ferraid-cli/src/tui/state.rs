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
use ferraid_proto::rpc::{ArrayEvent, JobAction, Severity, StatusInfo};
use ferraid_proto::status::OpProgress;

use crate::sampler::{MetricsSample, TelemetrySampler};

/// Client-side rolling `MetricsSample` ring capacity (up to 240 s at 1 s).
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
        admin_sock: PathBuf,
        op: OpKind,
        action: JobAction,
    },
    Scrub {
        pool_idx: usize,
        admin_sock: PathBuf,
        verify_only: bool,
    },
}

impl TuiAction {
    /// Human-readable label for notices and in-flight status (uses `Display`,
    /// never `Debug`).
    pub fn label(&self) -> String {
        match self {
            Self::JobControl { op, action, .. } => format!("{action} {}", op.name()),
            Self::Scrub {
                verify_only: true, ..
            } => "verify".into(),
            Self::Scrub {
                verify_only: false, ..
            } => "scrub".into(),
        }
    }
}

/// True when an in-flight background job supports cooperative pause/resume.
///
/// Kept distinct from [`OpProgress::cancellable`] so non-pausable operations
/// (e.g. boot recovery or idle-clear) are never conflated with cancellation.
pub fn op_is_pausable(op: &OpProgress) -> bool {
    op.paused || matches!(op.kind(), OpKind::Rebuild | OpKind::Scrub | OpKind::Verify)
}

/// Typed severity classification for footer notices, eliminating substring
/// sniffing in the renderer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NoticeSeverity {
    Info,
    ReadOnly,
    Warn,
    Error,
}

/// Typed feedback message displayed in the TUI footer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FooterNotice {
    pub severity: NoticeSeverity,
    pub text: String,
}

impl FooterNotice {
    pub fn info(text: impl Into<String>) -> Self {
        Self {
            severity: NoticeSeverity::Info,
            text: text.into(),
        }
    }

    pub fn read_only(text: impl Into<String>) -> Self {
        Self {
            severity: NoticeSeverity::ReadOnly,
            text: text.into(),
        }
    }

    pub fn warn(text: impl Into<String>) -> Self {
        Self {
            severity: NoticeSeverity::Warn,
            text: text.into(),
        }
    }

    pub fn error(text: impl Into<String>) -> Self {
        Self {
            severity: NoticeSeverity::Error,
            text: text.into(),
        }
    }
}

/// Live telemetry and event state for one pool watched by the TUI.
#[derive(Debug, Clone)]
pub struct PoolSession {
    pub pool_name: String,
    pub pool_guid: Guid,
    pub admin_sock: PathBuf,
    pub mon_sock: PathBuf,
    pub snapshot: Option<StatusInfo>,
    pub last_boot_id: Option<u64>,
    pub samples: VecDeque<MetricsSample>,
    pub events: VecDeque<ArrayEvent>,
    pub reconnecting: bool,
    pub lagged_skipped: u64,
    pub peer_read_only: bool,
    sampler: TelemetrySampler,
    disk_bw_samples: VecDeque<Vec<u64>>,
}

impl PoolSession {
    pub fn new(pool_name: String, pool_guid: Guid, admin_sock: PathBuf, mon_sock: PathBuf) -> Self {
        Self {
            pool_name,
            pool_guid,
            admin_sock,
            mon_sock,
            snapshot: None,
            last_boot_id: None,
            samples: VecDeque::with_capacity(MAX_RING_SAMPLES),
            events: VecDeque::with_capacity(MAX_EVENT_LOG),
            reconnecting: false,
            lagged_skipped: 0,
            peer_read_only: false,
            sampler: TelemetrySampler::new(),
            disk_bw_samples: VecDeque::with_capacity(MAX_RING_SAMPLES),
        }
    }

    pub fn latest_sample(&self) -> Option<&MetricsSample> {
        self.samples.back()
    }

    pub fn apply_status(&mut self, mut info: StatusInfo) {
        self.reconnecting = false;
        self.pool_name = info.status.array_name.clone();
        let boot_changed = self.last_boot_id.is_some_and(|prev| prev != info.boot_id);
        self.last_boot_id = Some(info.boot_id);
        if self.events.is_empty() || boot_changed {
            for ev in &info.recent_events {
                self.push_event(ev.clone());
            }
        }
        let sample = self.sampler.observe(&mut info);
        let disk_bw: Vec<u64> = sample
            .disk_rates
            .iter()
            .map(|r| r.io.read_bps.saturating_add(r.io.write_bps) / 1024)
            .collect();
        if self.samples.len() >= MAX_RING_SAMPLES {
            self.samples.pop_front();
        }
        self.samples.push_back(sample);

        if self.disk_bw_samples.len() >= MAX_RING_SAMPLES {
            self.disk_bw_samples.pop_front();
        }
        self.disk_bw_samples.push_back(disk_bw);

        self.snapshot = Some(info);
    }

    pub fn apply_events(&mut self, events: Vec<ArrayEvent>, missed: u64) {
        self.reconnecting = false;
        if missed > 0 {
            self.lagged_skipped = self.lagged_skipped.saturating_add(missed);
        }
        for ev in events {
            self.push_event(ev);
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
        let skip = self.samples.len().saturating_sub(max_n);
        let slice_len = self.samples.len().saturating_sub(skip);
        let dt_s = interval_ms.max(1_000) as f64 / 1000.0;
        let to_mib = |bps: u64| bps as f64 / (1024.0 * 1024.0);
        self.samples
            .iter()
            .skip(skip)
            .enumerate()
            .map(|(i, sample)| {
                let x = -((slice_len.saturating_sub(1 + i)) as f64) * dt_s;
                let t = &sample.array_totals;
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
        let skip = self.disk_bw_samples.len().saturating_sub(max_points);
        self.disk_bw_samples
            .iter()
            .skip(skip)
            .map(|row| row.get(member_idx).copied().unwrap_or(0))
            .collect()
    }

    /// Recent write-amplification values (`write_amp_x100`) for trend sparklines.
    #[cfg(test)]
    pub fn write_amp_series(&self, max_points: usize) -> Vec<Option<u32>> {
        let skip = self.samples.len().saturating_sub(max_points);
        self.samples
            .iter()
            .skip(skip)
            .map(|sample| sample.array_totals.write_amp_x100)
            .collect()
    }

    /// Recent latency p99 values in microseconds (`guest_p99`, `disk_p99`) for sparklines.
    pub fn latency_p99_series(&self, max_points: usize) -> (Vec<u64>, Vec<u64>) {
        let skip = self.samples.len().saturating_sub(max_points);
        let mut guest = Vec::new();
        let mut disk = Vec::new();
        for sample in self.samples.iter().skip(skip) {
            guest.push(sample.array_totals.guest_p99_us.unwrap_or(0));
            disk.push(sample.array_totals.dev_p99_us.unwrap_or(0));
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

/// Minimum terminal dimensions required to render the full dashboard and
/// confirmation modals.
pub const MIN_TUI_WIDTH: u16 = 20;
pub const MIN_TUI_HEIGHT: u16 = 10;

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
    pub footer_notice: Option<FooterNotice>,
    pub pending_action: Option<String>,
    pub terminal_too_small: bool,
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
            pending_action: None,
            terminal_too_small: false,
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

    pub fn apply_status(&mut self, pool_idx: usize, info: StatusInfo) {
        if let Some(pool) = self.pools.get_mut(pool_idx) {
            pool.apply_status(info);
            if pool_idx == self.active_pool {
                self.clamp_selected_disk();
            }
        }
    }

    pub fn apply_events(&mut self, pool_idx: usize, events: Vec<ArrayEvent>, missed: u64) {
        if let Some(pool) = self.pools.get_mut(pool_idx) {
            pool.apply_events(events, missed);
        }
    }

    pub fn mark_disconnected(&mut self, pool_idx: usize) {
        if let Some(pool) = self.pools.get_mut(pool_idx) {
            pool.mark_disconnected();
        }
    }

    /// Latch `peer_read_only` for `pool_idx` without clobbering any active
    /// footer notice (used when the poller connects over `mon.sock`).
    pub fn latch_pool_read_only(&mut self, pool_idx: usize) {
        if let Some(pool) = self.pools.get_mut(pool_idx) {
            pool.peer_read_only = true;
        }
    }

    pub fn mark_pool_read_only(&mut self, pool_idx: usize) {
        self.latch_pool_read_only(pool_idx);
        self.footer_notice = Some(FooterNotice::read_only(READ_ONLY_NOTICE));
    }

    /// Update the known terminal viewport size; dismisses any open modal when
    /// the viewport shrinks below [`MIN_TUI_WIDTH`] × [`MIN_TUI_HEIGHT`] so an
    /// invisible confirmation prompt can never be confirmed blindly.
    pub fn set_terminal_size(&mut self, width: u16, height: u16) {
        self.terminal_too_small = width < MIN_TUI_WIDTH || height < MIN_TUI_HEIGHT;
        if self.terminal_too_small {
            self.modal = None;
        }
    }

    fn check_action_ready(&mut self) -> bool {
        let Some(pool) = self.current_pool() else {
            return false;
        };
        if pool.peer_read_only {
            self.footer_notice = Some(FooterNotice::read_only(READ_ONLY_NOTICE));
            return false;
        }
        if let Some(ref label) = self.pending_action {
            self.footer_notice = Some(FooterNotice::info(format!(
                "action already in progress ({label})"
            )));
            return false;
        }
        true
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
    /// to dispatch over `admin.sock`.
    pub fn handle_key(&mut self, key: KeyEvent) -> Option<TuiAction> {
        // Ctrl+C always exits cleanly.
        if key.code == KeyCode::Char('c') && key.modifiers.contains(KeyModifiers::CONTROL) {
            self.should_quit = true;
            return None;
        }

        // When the viewport is too small to render the dashboard or modals,
        // allow exiting cleanly while ignoring mutation/confirmation keys.
        if self.terminal_too_small {
            self.modal = None;
            if matches!(key.code, KeyCode::Char('q') | KeyCode::Esc) {
                self.should_quit = true;
            }
            return None;
        }

        // Handle active confirmation modal first.
        // Only explicit `y`/`Y` confirms; `Enter`, `n`, `N`, and `Esc` cancel.
        if let Some(modal) = self.modal.clone() {
            match key.code {
                KeyCode::Char('y') | KeyCode::Char('Y') => {
                    self.modal = None;
                    if !self.check_action_ready() {
                        return None;
                    }
                    let pool = self.current_pool()?;
                    let sock = pool.admin_sock.clone();
                    let pool_idx = self.active_pool;
                    return match modal {
                        ConfirmModal::PauseOrResume { op, paused } => Some(TuiAction::JobControl {
                            pool_idx,
                            admin_sock: sock,
                            op,
                            action: if paused {
                                JobAction::Resume
                            } else {
                                JobAction::Pause
                            },
                        }),
                        ConfirmModal::Cancel { op } => Some(TuiAction::JobControl {
                            pool_idx,
                            admin_sock: sock,
                            op,
                            action: JobAction::Cancel,
                        }),
                        ConfirmModal::ScrubOrVerify { verify_only } => Some(TuiAction::Scrub {
                            pool_idx,
                            admin_sock: sock,
                            verify_only,
                        }),
                    };
                }
                KeyCode::Char('n') | KeyCode::Char('N') | KeyCode::Esc | KeyCode::Enter => {
                    self.modal = None;
                    self.footer_notice = Some(FooterNotice::info("cancelled"));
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
                self.footer_notice = Some(FooterNotice::info("graph window: 30s"));
            }
            KeyCode::Char('2') => {
                self.window = TimeWindow::Sec60;
                self.footer_notice = Some(FooterNotice::info("graph window: 60s"));
            }
            KeyCode::Char('3') => {
                self.window = TimeWindow::Sec120;
                self.footer_notice = Some(FooterNotice::info("graph window: 120s"));
            }
            KeyCode::Char('e') => {
                self.errors_warns_only = !self.errors_warns_only;
                self.footer_notice = Some(FooterNotice::info(if self.errors_warns_only {
                    "events filter: errors & warnings only"
                } else {
                    "events filter: all severities"
                }));
            }
            KeyCode::Tab if self.pools.len() > 1 => {
                self.active_pool = (self.active_pool + 1) % self.pools.len();
                self.selected_disk = 0;
                self.clamp_selected_disk();
                if let Some(p) = self.current_pool() {
                    self.footer_notice = Some(FooterNotice::info(format!(
                        "switched to pool '{}'",
                        p.pool_name
                    )));
                }
            }
            KeyCode::Char('p') => {
                if !self.check_action_ready() {
                    return None;
                }
                let pool = self.current_pool()?;
                if let Some(op) = pool
                    .snapshot
                    .as_ref()
                    .and_then(|s| s.status.ops.iter().find(|o| op_is_pausable(o)))
                {
                    self.modal = Some(ConfirmModal::PauseOrResume {
                        op: op.kind(),
                        paused: op.paused,
                    });
                } else {
                    self.footer_notice =
                        Some(FooterNotice::info("no pausable background job running"));
                }
            }
            KeyCode::Char('c') => {
                if !self.check_action_ready() {
                    return None;
                }
                let pool = self.current_pool()?;
                if let Some(op) = pool
                    .snapshot
                    .as_ref()
                    .and_then(|s| s.status.ops.iter().find(|o| o.cancellable))
                {
                    self.modal = Some(ConfirmModal::Cancel { op: op.kind() });
                } else {
                    self.footer_notice =
                        Some(FooterNotice::info("no cancellable background job running"));
                }
            }
            KeyCode::Char('s') => {
                if !self.check_action_ready() {
                    return None;
                }
                self.modal = Some(ConfirmModal::ScrubOrVerify { verify_only: false });
            }
            KeyCode::Char('v') => {
                if !self.check_action_ready() {
                    return None;
                }
                self.modal = Some(ConfirmModal::ScrubOrVerify { verify_only: true });
            }
            _ => {}
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support::sample_status_info;
    use ferraid_proto::rpc::EventKind;

    fn key(code: KeyCode) -> KeyEvent {
        KeyEvent::new(code, KeyModifiers::NONE)
    }

    fn ctrl_key(ch: char) -> KeyEvent {
        KeyEvent::new(KeyCode::Char(ch), KeyModifiers::CONTROL)
    }

    fn make_pool(name: &str, seed: u8) -> PoolSession {
        PoolSession::new(
            name.into(),
            Guid([seed; 16]),
            PathBuf::from(format!("/run/ferraid/{name}/admin.sock")),
            PathBuf::from(format!("/run/ferraid/{name}/mon.sock")),
        )
    }

    #[test]
    fn navigation_windows_filter_drilldown_and_tab_switching() {
        let mut app = AppState::new(vec![make_pool("alpha", 1), make_pool("beta", 2)], 0, 1000);
        app.apply_status(0, sample_status_info("alpha", Guid([1; 16])));
        app.apply_status(1, sample_status_info("beta", Guid([2; 16])));

        // Up/k clamp at 0; Down/j clamp at members.len() - 1 (2 members -> max index 1).
        app.handle_key(key(KeyCode::Up));
        assert_eq!(app.selected_disk, 0);
        app.handle_key(key(KeyCode::Char('j')));
        assert_eq!(app.selected_disk, 1);
        app.handle_key(key(KeyCode::Down));
        assert_eq!(app.selected_disk, 1);
        app.handle_key(key(KeyCode::Char('k')));
        assert_eq!(app.selected_disk, 0);
        app.handle_key(key(KeyCode::Char('j')));
        assert_eq!(app.selected_disk, 1);

        // Time window keys 1/2/3.
        app.handle_key(key(KeyCode::Char('1')));
        assert_eq!(app.window, TimeWindow::Sec30);
        app.handle_key(key(KeyCode::Char('3')));
        assert_eq!(app.window, TimeWindow::Sec120);
        app.handle_key(key(KeyCode::Char('2')));
        assert_eq!(app.window, TimeWindow::Sec60);

        // Event filter cycling with `e` filters `filtered_events`.
        app.apply_events(
            0,
            vec![
                ArrayEvent {
                    seq: 1,
                    boot_id: 1,
                    timestamp_unix_ms: 1,
                    uptime_ms: 1,
                    severity: Severity::Info,
                    kind: EventKind::JobStarted { op: OpKind::Scrub },
                },
                ArrayEvent {
                    seq: 2,
                    boot_id: 1,
                    timestamp_unix_ms: 2,
                    uptime_ms: 2,
                    severity: Severity::Warn,
                    kind: EventKind::JobStarted { op: OpKind::Verify },
                },
            ],
            0,
        );
        assert_eq!(app.current_pool().unwrap().filtered_events(false).len(), 2);
        app.handle_key(key(KeyCode::Char('e')));
        assert!(app.errors_warns_only);
        assert_eq!(
            app.current_pool()
                .unwrap()
                .filtered_events(app.errors_warns_only)
                .len(),
            1
        );
        app.handle_key(key(KeyCode::Char('e')));
        assert!(!app.errors_warns_only);

        // Tab switches active pool and resets selected_disk to 0.
        app.handle_key(key(KeyCode::Tab));
        assert_eq!(app.active_pool, 1);
        assert_eq!(app.selected_disk, 0);
        assert_eq!(
            app.footer_notice.as_ref().map(|n| n.text.as_str()),
            Some("switched to pool 'beta'")
        );

        // Enter toggles drill-down; first Esc closes drill-down, second Esc quits.
        app.handle_key(key(KeyCode::Enter));
        assert!(app.drill_down_open);
        app.handle_key(key(KeyCode::Esc));
        assert!(!app.drill_down_open);
        assert!(!app.should_quit);
        app.handle_key(key(KeyCode::Esc));
        assert!(app.should_quit);
    }

    #[test]
    fn modal_cancellation_resize_dismiss_and_quit_keys() {
        let mut app = AppState::new(vec![make_pool("alpha", 1)], 0, 1000);
        app.apply_status(0, sample_status_info("alpha", Guid([1; 16])));

        for cancel_key in [
            KeyCode::Char('n'),
            KeyCode::Char('N'),
            KeyCode::Esc,
            KeyCode::Enter,
        ] {
            app.handle_key(key(KeyCode::Char('s')));
            assert_eq!(
                app.modal,
                Some(ConfirmModal::ScrubOrVerify { verify_only: false })
            );
            assert!(app.handle_key(key(cancel_key)).is_none());
            assert!(app.modal.is_none());
            assert_eq!(
                app.footer_notice.as_ref().map(|n| n.text.as_str()),
                Some("cancelled")
            );
        }

        // Shrinking below minimum terminal size clears any open modal and blocks `y`.
        app.handle_key(key(KeyCode::Char('v')));
        assert_eq!(
            app.modal,
            Some(ConfirmModal::ScrubOrVerify { verify_only: true })
        );
        app.set_terminal_size(MIN_TUI_WIDTH - 1, MIN_TUI_HEIGHT);
        assert!(app.terminal_too_small);
        assert!(app.modal.is_none());
        assert!(app.handle_key(key(KeyCode::Char('y'))).is_none());
        assert!(!app.should_quit);

        // `q` exits cleanly even when terminal is too small; `Ctrl+C` always quits.
        app.handle_key(key(KeyCode::Char('q')));
        assert!(app.should_quit);

        let mut app2 = AppState::new(vec![make_pool("alpha", 1)], 0, 1000);
        app2.handle_key(ctrl_key('c'));
        assert!(app2.should_quit);
    }
}
