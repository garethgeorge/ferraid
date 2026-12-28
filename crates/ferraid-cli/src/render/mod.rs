//! Operator-facing rendering: semantic 16-color ANSI styling with strict
//! `NO_COLOR` / `--color=never` / `--plain` / non-TTY ASCII fallback, modern
//! one-shot `status` view, multi-pool `POOLS` table, `ActionPlan` preview,
//! busy-mount refusal table, event lines, and `--watch --plain` single-line
//! metrics stream.

mod prometheus;
mod status;
#[cfg(test)]
mod tests;
mod units;
mod views;

pub use ferraid_proto::status::StatusOutcome;
pub use prometheus::{
    PromPool, escape_prom_label_value, format_prometheus, format_prometheus_status,
    format_prometheus_summaries,
};
pub(crate) use status::write_scrub_repairs;
pub use status::{
    format_status_styled, format_watch_plain_line, needs_attention, render_status, status_outcome,
};
pub use units::{
    bps_to_mib_str, config_placement_str, format_event_kind, format_event_line, human_bytes,
    human_count, human_duration_ms, human_rate, opt_us_to_ms, parity_coding_label,
    pool_locality_str,
};
pub(crate) use units::{clamped_dirty_bytes, format_write_amp};
pub(crate) use views::{OfflinePoolView, format_offline_pool};
pub use views::{
    PoolHealthBadge, PoolSummary, format_action_plan, format_mounted_vdevs_refusal,
    format_pools_table,
};

use std::fmt::Write as _;
use std::io::IsTerminal;
use std::time::Instant;

use ferraid_core::array::{OpUnit, Progress};
use ferraid_proto::telemetry::RateWindow;

// ---- Color & ASCII fallback discipline -------------------------------------

/// CLI `--color` setting.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, clap::ValueEnum)]
pub enum ColorMode {
    #[default]
    Auto,
    Always,
    Never,
}

/// Resolved terminal rendering capabilities.
///
/// Honors `NO_COLOR` (no-color.org), `--color=never`, `--plain`, and automatic
/// `!isatty(1)`. When color/Unicode are disabled, zero ANSI escape sequences
/// are emitted and Unicode box/badge glyphs degrade cleanly to ASCII.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RenderStyle {
    pub color: bool,
    pub unicode: bool,
}

impl RenderStyle {
    pub const PLAIN: Self = Self {
        color: false,
        unicode: false,
    };

    #[cfg(test)]
    pub const FANCY: Self = Self {
        color: true,
        unicode: true,
    };

    /// Resolve style from CLI flags and current stdout TTY + `$TERM` + `$NO_COLOR`.
    pub fn resolve(mode: ColorMode, plain: bool) -> Self {
        let no_color = std::env::var_os("NO_COLOR").is_some_and(|v| !v.is_empty());
        Self::resolve_with(
            mode,
            plain,
            stdout_is_tty() && !terminal_is_dumb(),
            no_color,
        )
    }

    /// Pure deterministic resolver for unit tests.
    pub fn resolve_with(mode: ColorMode, plain: bool, is_tty: bool, no_color: bool) -> Self {
        if plain {
            return Self::PLAIN;
        }
        let enable = match mode {
            ColorMode::Always => true,
            ColorMode::Never => false,
            ColorMode::Auto => is_tty && !no_color,
        };
        Self {
            color: enable,
            unicode: enable,
        }
    }

    fn wrap(self, code: &str, text: &str) -> String {
        if self.color {
            format!("\x1b[{code}m{text}\x1b[0m")
        } else {
            text.to_string()
        }
    }

    pub fn green(self, text: &str) -> String {
        self.wrap("32", text)
    }

    pub fn amber(self, text: &str) -> String {
        self.wrap("33", text)
    }

    pub fn cyan(self, text: &str) -> String {
        self.wrap("36", text)
    }

    pub fn red(self, text: &str) -> String {
        self.wrap("31", text)
    }

    pub fn bold(self, text: &str) -> String {
        self.wrap("1", text)
    }

    pub fn dim(self, text: &str) -> String {
        self.wrap("2", text)
    }

    pub fn badge_ok(self) -> String {
        let g = if self.unicode { "●" } else { "[OK]" };
        self.green(g)
    }

    pub fn badge_warn(self) -> String {
        let g = if self.unicode { "▲" } else { "[WARN]" };
        self.amber(g)
    }

    pub fn badge_run(self) -> String {
        let g = if self.unicode { "↻" } else { "[RUN]" };
        self.cyan(g)
    }

    pub fn badge_fail(self) -> String {
        let g = if self.unicode { "✖" } else { "[FAIL]" };
        self.red(g)
    }

    pub fn dash(self) -> &'static str {
        if self.unicode { "—" } else { "-" }
    }
}

pub fn stdout_is_tty() -> bool {
    std::io::stdout().is_terminal()
}

fn fold_non_ansi(s: &str, mut f: impl FnMut(char)) {
    let mut chars = s.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '\x1b' && chars.peek() == Some(&'[') {
            chars.next();
            for esc in chars.by_ref() {
                if ('@'..='~').contains(&esc) {
                    break;
                }
            }
        } else {
            f(c);
        }
    }
}

/// Count visible characters ignoring ANSI CSI SGR escape sequences (`\x1b[...m`).
pub fn visible_len(s: &str) -> usize {
    let mut n = 0usize;
    fold_non_ansi(s, |_| n += 1);
    n
}

/// Strip ANSI CSI escape sequences from a string (useful in tests & piping).
#[cfg(test)]
pub fn strip_ansi(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    fold_non_ansi(s, |c| out.push(c));
    out
}

// ---- ANSI-aware aligned table ----------------------------------------------

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Align {
    Left,
    Right,
}

pub struct Table {
    aligns: Vec<Align>,
    rows: Vec<Vec<String>>,
    with_rule: bool,
    style: RenderStyle,
}

impl Table {
    pub fn styled(header: &[&str], aligns: &[Align], style: RenderStyle, with_rule: bool) -> Self {
        let mut t = Self {
            aligns: (0..header.len())
                .map(|i| aligns.get(i).copied().unwrap_or(Align::Left))
                .collect(),
            rows: Vec::new(),
            with_rule,
            style,
        };
        t.row(header.iter().map(|s| s.to_string()).collect());
        t
    }

    pub fn row(&mut self, cells: Vec<String>) {
        self.rows.push(cells);
    }

    pub fn write_to(&self, out: &mut String) {
        let cols = self.aligns.len();
        let mut widths = vec![0usize; cols];
        for row in &self.rows {
            for (i, c) in row.iter().enumerate().take(cols) {
                widths[i] = widths[i].max(visible_len(c));
            }
        }

        for (r_idx, row) in self.rows.iter().enumerate() {
            let mut line = String::from("  ");
            for (i, c) in row.iter().enumerate() {
                let target_w = widths.get(i).copied().unwrap_or(0);
                let vis = visible_len(c);
                let pad = target_w.saturating_sub(vis);
                match self.aligns.get(i) {
                    Some(Align::Right) => {
                        for _ in 0..pad {
                            line.push(' ');
                        }
                        line.push_str(c);
                    }
                    _ => {
                        line.push_str(c);
                        if i + 1 < row.len() {
                            for _ in 0..pad {
                                line.push(' ');
                            }
                        }
                    }
                }
                if i + 1 < row.len() {
                    line.push_str("  ");
                }
            }
            let _ = writeln!(out, "{}", line.trim_end());

            if r_idx == 0 && self.with_rule {
                let ch = if self.style.unicode { '─' } else { '-' };
                let mut rule = String::from("  ");
                for (i, &w) in widths.iter().enumerate() {
                    let seg: String = std::iter::repeat_n(ch, w.max(2)).collect();
                    rule.push_str(&self.style.dim(&seg));
                    if i + 1 < widths.len() {
                        rule.push_str("  ");
                    }
                }
                let _ = writeln!(out, "{}", rule.trim_end());
            }
        }
    }
}

// ---- Progress bars ---------------------------------------------------------

/// Fixed-width progress bar: fractional Unicode blocks (`████████▓░░░░░`) when
/// `style.unicode` is true, or plain ASCII `[####....]` otherwise.
pub fn progress_bar(pct: u8, width: usize, style: RenderStyle) -> String {
    let pct = pct.min(100) as usize;
    if style.unicode {
        let full = (pct * width) / 100;
        let rem = (pct * width) % 100;
        let mut s = String::with_capacity(width * 3);
        for i in 0..width {
            if i < full {
                s.push('█');
            } else if i == full && rem >= 50 {
                s.push('▓');
            } else {
                s.push('░');
            }
        }
        style.cyan(&s)
    } else {
        let filled = (pct * width) / 100;
        let mut s = String::with_capacity(width + 2);
        s.push('[');
        for i in 0..width {
            s.push(if i < filled { '#' } else { '.' });
        }
        s.push(']');
        s
    }
}

#[cfg(test)]
fn bar(pct: u8) -> String {
    progress_bar(pct, 22, RenderStyle::PLAIN)
}

/// One live progress line for a watch loop (`\r` in-place on a TTY, plain
/// newline-delimited updates when piped or `TERM=dumb`).
pub(crate) struct ProgressReporter {
    label: &'static str,
    unit_bytes: u64,
    tty: bool,
    style: RenderStyle,
    rate: RateWindow,
    started_at: Instant,
    wrote_line: bool,
    last_plain_key: Option<(u64, u64)>,
}

/// Return `true` when `$TERM` is set to empty or `"dumb"`.
pub(crate) fn terminal_is_dumb() -> bool {
    std::env::var_os("TERM").is_some_and(|v| v.is_empty() || v == "dumb")
}

impl ProgressReporter {
    pub(crate) fn with_style(label: &'static str, unit_bytes: u64, style: RenderStyle) -> Self {
        Self::with_style_and_tty(
            label,
            unit_bytes,
            style,
            stdout_is_tty() && !terminal_is_dumb(),
        )
    }

    pub(crate) fn with_style_and_tty(
        label: &'static str,
        unit_bytes: u64,
        style: RenderStyle,
        is_tty: bool,
    ) -> Self {
        Self {
            label,
            unit_bytes,
            tty: is_tty && style.unicode,
            style,
            rate: RateWindow::new(),
            started_at: Instant::now(),
            wrote_line: false,
            last_plain_key: None,
        }
    }

    pub(crate) fn format_update(&mut self, p: Progress) -> Option<String> {
        if !self.tty {
            let key = (p.cursor, p.total);
            if self.last_plain_key == Some(key) {
                return None;
            }
            self.last_plain_key = Some(key);
        }
        let scale = self.unit_bytes.max(1);
        let cursor_scaled = p.cursor.saturating_mul(scale);
        let remaining_scaled = p.total.saturating_sub(p.cursor).saturating_mul(scale);
        let elapsed_ms = u64::try_from(self.started_at.elapsed().as_millis()).unwrap_or(u64::MAX);
        self.rate.observe(cursor_scaled, elapsed_ms);
        let windowed = self.rate.compute(remaining_scaled);
        let mut tail = String::new();
        if windowed.bytes_per_sec > 0 {
            if self.unit_bytes > 0 {
                tail.push_str(&format!("   {}/s", human_bytes(windowed.bytes_per_sec)));
            } else {
                tail.push_str(&format!("   {}/s", windowed.bytes_per_sec));
            }
            if let Some(eta) = windowed.eta_ms {
                tail.push_str(&format!("   ETA {}", human_duration_ms(eta)));
            }
        }
        let progress_text = match p.unit {
            OpUnit::Bytes => format!("{}/{}", human_bytes(p.cursor), human_bytes(p.total)),
            OpUnit::Regions => format!("{}/{} {}", p.cursor, p.total, p.unit.name()),
        };
        if self.tty {
            self.wrote_line = true;
            Some(format!(
                "\r\x1b[K{} {:>3}% {} {}{}",
                self.label,
                p.pct(),
                progress_bar(p.pct(), 22, self.style),
                progress_text,
                tail
            ))
        } else {
            Some(format!(
                "{}: {} ({}%){}\n",
                self.label,
                progress_text,
                p.pct(),
                tail
            ))
        }
    }

    pub(crate) fn update(&mut self, p: Progress) {
        if let Some(line) = self.format_update(p) {
            use std::io::Write;
            let mut stdout = std::io::stdout();
            let _ = stdout.write_all(line.as_bytes());
            if self.tty {
                let _ = stdout.flush();
            }
        }
    }

    pub(crate) fn finish(&mut self) {
        if self.tty && self.wrote_line {
            println!();
        }
    }
}
