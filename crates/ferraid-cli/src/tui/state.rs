//! Pure client-side state machine for the interactive `ferraid top` TUI
//! dashboard.
//!
//! Strictly pure (zero TTY / terminal IO) so every keybinding, rolling ring,
//! drill-down toggle, reconnect continuity transition, and read-only hotkey
//! gate is unit-testable with `ratatui::backend::TestBackend`.

use std::collections::{BTreeMap, VecDeque};
use std::path::PathBuf;

use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
use ferraid_core::array::OpKind;
use ferraid_core::meta::Guid;
use ferraid_proto::rpc::{ArrayEvent, JobAction, Severity, StatusInfo};
use ferraid_proto::status::OpProgress;

use crate::sampler::{MetricsSample, ObserveOutcome, TelemetrySampler};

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
/// (e.g. boot resync or idle-clear) are never conflated with cancellation.
pub fn op_is_pausable(op: &OpProgress) -> bool {
    op.paused
        || matches!(
            op.kind(),
            OpKind::Rebuild | OpKind::SyncParity | OpKind::Clear | OpKind::Scrub | OpKind::Verify
        )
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

/// One telemetry sample positioned on a monotonic client-side timeline.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TimedSample {
    pub boot_id: u64,
    pub timeline_ms: u64,
    pub sample: MetricsSample,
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
    pub samples: VecDeque<TimedSample>,
    pub events: VecDeque<ArrayEvent>,
    pub reconnecting: bool,
    pub lagged_skipped: u64,
    pub peer_read_only: bool,
    sampler: TelemetrySampler,
    boot_ordinals: BTreeMap<u64, u64>,
    next_boot_ordinal: u64,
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
            boot_ordinals: BTreeMap::new(),
            next_boot_ordinal: 0,
        }
    }

    pub fn latest_sample(&self) -> Option<&MetricsSample> {
        self.samples.back().map(|entry| &entry.sample)
    }

    fn boot_ordinal(&mut self, boot_id: u64) -> u64 {
        *self.boot_ordinals.entry(boot_id).or_insert_with(|| {
            let ord = self.next_boot_ordinal;
            self.next_boot_ordinal = self.next_boot_ordinal.saturating_add(1);
            ord
        })
    }

    fn prune_boot_ordinals(&mut self) {
        let last_boot = self.last_boot_id;
        self.boot_ordinals.retain(|&bid, _| {
            Some(bid) == last_boot || self.events.iter().any(|e| e.boot_id == bid)
        });
    }

    fn event_key(&self, ev: &ArrayEvent) -> (u64, u64) {
        let ord = self
            .boot_ordinals
            .get(&ev.boot_id)
            .copied()
            .unwrap_or(u64::MAX);
        (ord, ev.seq)
    }

    fn push_timed_sample(&mut self, boot_id: u64, sample: MetricsSample, interval_ms: u64) {
        let timeline_ms = match self.samples.back() {
            None => 0,
            Some(last) if last.boot_id == boot_id => {
                if sample.uptime_ms <= last.sample.uptime_ms {
                    return;
                }
                last.timeline_ms
                    .saturating_add(sample.uptime_ms - last.sample.uptime_ms)
            }
            Some(last) => last.timeline_ms.saturating_add(interval_ms.max(1)),
        };
        if self.samples.len() >= MAX_RING_SAMPLES {
            self.samples.pop_front();
        }
        self.samples.push_back(TimedSample {
            boot_id,
            timeline_ms,
            sample,
        });
    }

    pub fn seed_history(&mut self, boot_id: u64, samples: Vec<MetricsSample>, interval_ms: u64) {
        self.reconnecting = false;
        for sample in samples {
            self.push_timed_sample(boot_id, sample, interval_ms);
        }
    }

    pub fn apply_status(&mut self, mut info: StatusInfo, interval_ms: u64) {
        self.reconnecting = false;
        self.pool_name = info.status.array_name.clone();
        let boot_changed = self.last_boot_id.is_some_and(|prev| prev != info.boot_id);
        self.last_boot_id = Some(info.boot_id);
        self.boot_ordinal(info.boot_id);
        self.prune_boot_ordinals();
        if self.events.is_empty() || boot_changed {
            for ev in &info.recent_events {
                self.push_event(ev.clone());
            }
        }
        match self.sampler.observe_classified(&mut info) {
            ObserveOutcome::Seeded(sample) | ObserveOutcome::SameTick(sample) => {
                if !self
                    .samples
                    .back()
                    .is_some_and(|s| s.boot_id == info.boot_id)
                {
                    self.push_timed_sample(info.boot_id, sample, interval_ms);
                }
            }
            ObserveOutcome::Sampled(sample) => {
                self.push_timed_sample(info.boot_id, sample, interval_ms);
            }
        }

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
        let key = (self.boot_ordinal(ev.boot_id), ev.seq);
        let fast_back = self
            .events
            .back()
            .is_none_or(|back| self.event_key(back) < key);
        if fast_back {
            self.events.push_back(ev);
        } else {
            let mut pos = self.events.len();
            while pos > 0 && self.event_key(&self.events[pos - 1]) > key {
                pos -= 1;
            }
            self.events.insert(pos, ev);
        }
        while self.events.len() > MAX_EVENT_LOG {
            self.events.pop_front();
        }
        self.prune_boot_ordinals();
    }

    /// Extract recent throughput samples `(x_sec_ago, phys_r_mib, phys_w_mib, guest_rw_mib)`
    /// for the selected [`TimeWindow`] using monotonic `timeline_ms` offsets.
    pub fn throughput_series(
        &self,
        window: TimeWindow,
        _interval_ms: u64,
    ) -> Vec<(f64, f64, f64, f64)> {
        let Some(latest_ms) = self.samples.back().map(|entry| entry.timeline_ms) else {
            return Vec::new();
        };
        let min_x = -(window.secs() as f64);
        let to_mib = |bps: u64| bps as f64 / (1024.0 * 1024.0);
        self.samples
            .iter()
            .filter_map(|entry| {
                let x = -((latest_ms.saturating_sub(entry.timeline_ms)) as f64 / 1000.0);
                (x >= min_x).then(|| {
                    let t = &entry.sample.array_totals;
                    (
                        x,
                        to_mib(t.dev_read_bps),
                        to_mib(t.dev_write_bps),
                        to_mib(t.guest_read_bps.saturating_add(t.guest_write_bps)),
                    )
                })
            })
            .collect()
    }

    /// Per-disk Read and Write throughput history `(read_bps, write_bps)` over
    /// `window`, strictly filtered to the current `boot_id` so pre-reboot
    /// member indices never bleed across offline membership changes.
    pub fn disk_rw_series(&self, member_idx: usize, window: TimeWindow) -> (Vec<u64>, Vec<u64>) {
        let Some(current_boot_id) = self
            .snapshot
            .as_ref()
            .map(|s| s.boot_id)
            .or(self.last_boot_id)
        else {
            return (Vec::new(), Vec::new());
        };
        let Some(latest_ms) = self.samples.back().map(|entry| entry.timeline_ms) else {
            return (Vec::new(), Vec::new());
        };
        let cutoff_ms = latest_ms.saturating_sub(window.secs().saturating_mul(1_000));
        let mut reads = Vec::new();
        let mut writes = Vec::new();
        for entry in &self.samples {
            if entry.boot_id != current_boot_id || entry.timeline_ms < cutoff_ms {
                continue;
            }
            if let Some(dr) = entry.sample.disk_rates.get(member_idx) {
                reads.push(dr.io.read_bps);
                writes.push(dr.io.write_bps);
            }
        }
        (reads, writes)
    }

    /// Recent write-amplification values (`write_amp_x100`) for trend sparklines.
    #[cfg(test)]
    pub fn write_amp_series(&self, max_points: usize) -> Vec<Option<u32>> {
        let skip = self.samples.len().saturating_sub(max_points);
        self.samples
            .iter()
            .skip(skip)
            .map(|entry| entry.sample.array_totals.write_amp_x100)
            .collect()
    }

    /// Recent latency p99 values in microseconds (`guest_p99`, `disk_p99`) for sparklines.
    pub fn latency_p99_series(&self, max_points: usize) -> (Vec<u64>, Vec<u64>) {
        let skip = self.samples.len().saturating_sub(max_points);
        let mut guest = Vec::new();
        let mut disk = Vec::new();
        for entry in self.samples.iter().skip(skip) {
            guest.push(entry.sample.array_totals.guest_p99_us.unwrap_or(0));
            disk.push(entry.sample.array_totals.dev_p99_us.unwrap_or(0));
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

    pub fn seed_history(&mut self, pool_idx: usize, boot_id: u64, samples: Vec<MetricsSample>) {
        let interval_ms = self.interval_ms;
        if let Some(pool) = self.pools.get_mut(pool_idx) {
            pool.seed_history(boot_id, samples, interval_ms);
        }
    }

    pub fn apply_status(&mut self, pool_idx: usize, info: StatusInfo) {
        let interval_ms = self.interval_ms;
        if let Some(pool) = self.pools.get_mut(pool_idx) {
            pool.apply_status(info, interval_ms);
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
                    kind: EventKind::JobStarted {
                        op: OpKind::Scrub,
                        disk: None,
                        guid: None,
                    },
                },
                ArrayEvent {
                    seq: 2,
                    boot_id: 1,
                    timestamp_unix_ms: 2,
                    uptime_ms: 2,
                    severity: Severity::Warn,
                    kind: EventKind::JobStarted {
                        op: OpKind::Verify,
                        disk: None,
                        guid: None,
                    },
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

    fn make_event(boot_id: u64, seq: u64, severity: Severity) -> ArrayEvent {
        ArrayEvent {
            seq,
            boot_id,
            timestamp_unix_ms: 1_700_000_000_000 + seq * 1_000,
            uptime_ms: seq * 1_000,
            severity,
            kind: EventKind::JobStarted {
                op: OpKind::Scrub,
                disk: None,
                guid: None,
            },
        }
    }

    fn make_history_sample(uptime_ms: u64, read_bps: u64, write_bps: u64) -> MetricsSample {
        use ferraid_proto::telemetry::{ArrayLiveTotals, DiskLiveRates, DiskOsRates};
        MetricsSample {
            uptime_ms,
            dirty_regions: 1,
            array_totals: ArrayLiveTotals {
                dev_read_bps: read_bps,
                dev_write_bps: write_bps,
                guest_read_bps: read_bps / 2,
                guest_write_bps: write_bps / 2,
                guest_p99_us: Some(2_400),
                dev_p99_us: Some(1_100),
                ..Default::default()
            },
            disk_rates: vec![
                DiskOsRates {
                    io: DiskLiveRates {
                        read_bps,
                        write_bps,
                        ..Default::default()
                    },
                    ..Default::default()
                },
                DiskOsRates::default(),
            ],
            vdev_rates: Vec::new(),
        }
    }

    #[test]
    fn event_backfill_and_random_smaller_boot_id_preserve_chronological_order() {
        let mut app = AppState::new(vec![make_pool("demo", 1)], 0, 1_000);

        // Initial status carries recent_events #2..=#11 for boot_id=1000.
        let mut s1 = sample_status_info("demo", Guid([1; 16]));
        s1.boot_id = 1000;
        s1.uptime_ms = 20_000;
        s1.recent_events = (2..=11)
            .map(|seq| make_event(1000, seq, Severity::Info))
            .collect();
        app.apply_status(0, s1);

        // Full ring backfill delivers #1..=#11: #1 must land oldest, never above #11.
        let backfill: Vec<ArrayEvent> = (1..=11)
            .map(|seq| make_event(1000, seq, Severity::Info))
            .collect();
        app.apply_events(0, backfill, 0);
        let seqs_boot1: Vec<(u64, u64)> = app
            .current_pool()
            .unwrap()
            .filtered_events(false)
            .iter()
            .map(|e| (e.boot_id, e.seq))
            .collect();
        let expected_boot1: Vec<(u64, u64)> = (1..=11).rev().map(|s| (1000, s)).collect();
        assert_eq!(seqs_boot1, expected_boot1);

        // Worker restarts with a numerically SMALLER random boot_id=7.
        // Status carries recent_events #3..=#4, then backfill sends #1..=#4.
        let mut s2 = sample_status_info("demo", Guid([1; 16]));
        s2.boot_id = 7;
        s2.uptime_ms = 5_000;
        s2.recent_events = vec![
            make_event(7, 3, Severity::Warn),
            make_event(7, 4, Severity::Info),
        ];
        app.apply_status(0, s2);
        app.apply_events(
            0,
            (1..=4)
                .map(|seq| make_event(7, seq, Severity::Info))
                .collect(),
            0,
        );

        let seqs_after_reboot: Vec<(u64, u64)> = app
            .current_pool()
            .unwrap()
            .filtered_events(false)
            .iter()
            .map(|e| (e.boot_id, e.seq))
            .collect();
        let mut expected_reboot: Vec<(u64, u64)> = (1..=4).rev().map(|s| (7, s)).collect();
        expected_reboot.extend((1..=11).rev().map(|s| (1000, s)));
        assert_eq!(seqs_after_reboot, expected_reboot);

        // Flood beyond MAX_EVENT_LOG on boot_id=7 -> caps at 256 newest and prunes boot_id=1000.
        let flood: Vec<ArrayEvent> = (5..=270)
            .map(|seq| make_event(7, seq, Severity::Info))
            .collect();
        app.apply_events(0, flood, 0);
        let pool = app.current_pool().unwrap();
        assert_eq!(pool.events.len(), MAX_EVENT_LOG);
        assert_eq!(pool.filtered_events(false).first().unwrap().seq, 270);
        assert_eq!(pool.filtered_events(false).last().unwrap().seq, 15);
        assert!(
            !pool.boot_ordinals.contains_key(&1000),
            "evicted boot_id must be pruned from boot_ordinals"
        );
        assert!(pool.boot_ordinals.contains_key(&7));
    }

    #[test]
    fn cold_start_history_seeding_avoids_zero_drop_and_preserves_timeline_spacing() {
        let mut app = AppState::new(vec![make_pool("demo", 1)], 0, 5_000);

        // Seed 10 1s daemon ticks + one out-of-order duplicate uptime_ms=5_000.
        let mut history: Vec<MetricsSample> = (1..=10)
            .map(|sec| make_history_sample(sec * 1_000, 12 << 20, 4 << 20))
            .collect();
        history.insert(5, make_history_sample(5_000, 99 << 20, 99 << 20));
        app.seed_history(0, 42, history);
        assert_eq!(app.pools[0].samples.len(), 10);

        // Initial status produces ObserveOutcome::Seeded on boot_id=42 -> must NOT
        // overwrite latest_sample() with synthetic zeros.
        let mut status1 = sample_status_info("demo", Guid([1; 16]));
        status1.boot_id = 42;
        status1.uptime_ms = 10_200;
        status1.status.stats.dev_read_bytes = 100 << 20;
        app.apply_status(0, status1.clone());
        assert_eq!(app.pools[0].samples.len(), 10);
        assert_eq!(
            app.pools[0]
                .latest_sample()
                .unwrap()
                .array_totals
                .dev_read_bps,
            12 << 20
        );

        // Repeating status1 at the same uptime_ms=10_200 produces ObserveOutcome::SameTick
        // with all-zero rates (last_sample is still None) -> must also NOT clobber history.
        app.apply_status(0, status1);
        assert_eq!(app.pools[0].samples.len(), 10);
        assert_eq!(
            app.pools[0]
                .latest_sample()
                .unwrap()
                .array_totals
                .dev_read_bps,
            12 << 20
        );

        // Next 5s poll produces ObserveOutcome::Sampled at uptime_ms=15_200.
        let mut status2 = sample_status_info("demo", Guid([1; 16]));
        status2.boot_id = 42;
        status2.uptime_ms = 15_200;
        status2.status.stats.dev_read_bytes = 150 << 20;
        app.apply_status(0, status2.clone());
        assert_eq!(app.pools[0].samples.len(), 11);

        // Duplicate same-tick status (uptime_ms=15_200) must be ignored.
        app.apply_status(0, status2);
        assert_eq!(app.pools[0].samples.len(), 11);

        // Verify exact timeline_ms x-offsets: 1s daemon ticks stay 1.0s apart even with --interval 5.
        let series = app.pools[0].throughput_series(TimeWindow::Sec60, 5_000);
        assert_eq!(series.len(), 11);
        let xs: Vec<f64> = series.iter().map(|&(x, _, _, _)| x).collect();
        assert!((xs[10] - 0.0).abs() < 1e-6);
        assert!((xs[9] - (-5.2)).abs() < 1e-6);
        assert!((xs[8] - (-6.2)).abs() < 1e-6);
        assert!((xs[0] - (-14.2)).abs() < 1e-6);
    }

    #[test]
    fn disk_rw_series_isolates_current_boot_id_across_reboots() {
        let mut app = AppState::new(vec![make_pool("demo", 1)], 0, 2_000);

        // Boot 100: disk 0 busy at 50 MiB/s R / 20 MiB/s W.
        app.seed_history(
            0,
            100,
            vec![
                make_history_sample(1_000, 50 << 20, 20 << 20),
                make_history_sample(2_000, 50 << 20, 20 << 20),
            ],
        );
        let mut st_old = sample_status_info("demo", Guid([1; 16]));
        st_old.boot_id = 100;
        st_old.uptime_ms = 2_200;
        app.apply_status(0, st_old);

        // Reboot to smaller boot_id=5: disk 0 now at 3 MiB/s R / 7 MiB/s W.
        app.seed_history(0, 5, vec![make_history_sample(1_000, 3 << 20, 7 << 20)]);
        let mut st_new = sample_status_info("demo", Guid([1; 16]));
        st_new.boot_id = 5;
        st_new.uptime_ms = 1_200;
        app.apply_status(0, st_new);

        // Pool-level throughput series preserves continuity across the reboot (stepped by interval_ms=2000ms).
        let pool_series = app.pools[0].throughput_series(TimeWindow::Sec60, 2_000);
        assert_eq!(pool_series.len(), 3);
        assert!((pool_series[2].0 - 0.0).abs() < 1e-6);
        assert!((pool_series[1].0 - (-2.0)).abs() < 1e-6);
        assert!((pool_series[0].0 - (-3.0)).abs() < 1e-6);

        // Per-disk drill-down series filters strictly to current_boot_id=5.
        let (reads, writes) = app.pools[0].disk_rw_series(0, TimeWindow::Sec60);
        assert_eq!(reads, vec![3 << 20]);
        assert_eq!(writes, vec![7 << 20]);
    }
}
