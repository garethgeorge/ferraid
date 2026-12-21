//! Operator-facing rendering: semantic 16-color ANSI styling with strict
//! `NO_COLOR` / `--color=never` / `--plain` / non-TTY ASCII fallback, modern
//! one-shot `status` view, multi-pool `POOLS` table, `ActionPlan` preview,
//! busy-mount refusal table, event lines, and `--watch --plain` single-line
//! metrics stream.

use std::fmt::Write as _;
use std::io::IsTerminal;
use std::path::Path;
use std::time::Instant;

use ferraid_core::array::{DiskHealth, OpKind, OpUnit, Progress, ScrubReport};
use ferraid_core::meta::{ArrayMeta, ConfigPlacement, Guid, MemberRole, MemberState};
use ferraid_proto::rpc::{
    ActionPlan, ArrayEvent, EventKind, FailureReason, PlanImpact, Severity, StatusInfo, VdevMount,
};
pub use ferraid_proto::status::StatusOutcome;
use ferraid_proto::status::{
    ArrayState, ArrayStatus, CompletedJob, JobOutcome, JobTerminalState, OpProgress,
};
use ferraid_proto::telemetry::{ArrayLiveTotals, LatencyHist, RateWindow};

use ferraid_datapath::disk::select::PoolLocality;
use serde::Serialize;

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

    /// Resolve style from CLI flags and current stdout TTY + `$NO_COLOR`.
    pub fn resolve(mode: ColorMode, plain: bool) -> Self {
        let no_color = std::env::var_os("NO_COLOR").is_some_and(|v| !v.is_empty());
        Self::resolve_with(mode, plain, stdout_is_tty(), no_color)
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

// ---- Enum display helpers --------------------------------------------------

pub fn config_placement_str(placement: ConfigPlacement) -> &'static str {
    placement.as_str()
}

pub fn parity_coding_label(parity_count: usize) -> &'static str {
    match parity_count {
        0 | 1 => "gf28-p",
        2 => "gf28-pq",
        _ => "gf28-pqr",
    }
}

pub fn pool_locality_str(locality: PoolLocality) -> &'static str {
    match locality {
        PoolLocality::Local => "local",
        PoolLocality::Foreign => "FOREIGN (not imported)",
    }
}

pub fn short_guid_ellipsis(guid: Guid) -> String {
    let hex = guid.to_hex();
    if hex.len() >= 8 {
        format!("{}...{}", &hex[..4], &hex[hex.len() - 4..])
    } else {
        hex
    }
}

fn guid_prefix_ascii(hex: &str) -> String {
    match hex.get(..12) {
        Some(p) => format!("{p}..."),
        None => hex.to_string(),
    }
}

// ---- Humanized units -------------------------------------------------------

/// `1536 → "1.5 KiB"`; whole bytes below 1 KiB. Promotes at `1023.95` so
/// values like `1_048_575` render as `"1.0 MiB"` rather than `"1024.0 KiB"`.
pub fn human_bytes(b: u64) -> String {
    const UNITS: [&str; 6] = ["B", "KiB", "MiB", "GiB", "TiB", "PiB"];
    if b < 1024 {
        return format!("{b} B");
    }
    let mut v = b as f64 / 1024.0;
    let mut u = 1;
    while v >= 1023.95 && u < UNITS.len() - 1 {
        v /= 1024.0;
        u += 1;
    }
    format!("{v:.1} {}", UNITS[u])
}

/// `4200 → "4.2s"`, scaling through ms/s/min/h/d.
pub fn human_duration_ms(ms: u64) -> String {
    if ms < 1000 {
        return format!("{ms}ms");
    }
    let s = ms as f64 / 1000.0;
    if s < 60.0 {
        return format!("{s:.1}s");
    }
    let m = (s / 60.0) as u64;
    if m < 60 {
        return format!("{m}m{:02}s", (s as u64) % 60);
    }
    let h = m / 60;
    if h < 48 {
        return format!("{h}h{:02}m", m % 60);
    }
    format!("{}d{}h", h / 24, h % 24)
}

/// Throughput over a wall-clock interval, e.g. `"121.9 MiB/s"`.
pub fn human_rate(bytes: u64, ms: u64) -> String {
    format!("{}/s", human_bytes(bytes.saturating_mul(1000) / ms.max(1)))
}

/// Format bytes/sec as decimal MiB/s (`"26.0"`).
pub fn bps_to_mib_str(bps: u64) -> String {
    format!("{:.1}", bps as f64 / (1024.0 * 1024.0))
}

/// Format microseconds as milliseconds (`"1.4"` or `"—"`/`"-"`).
pub fn opt_us_to_ms(us: Option<u64>, style: RenderStyle) -> String {
    match us {
        Some(v) => format!("{:.1}", v as f64 / 1000.0),
        None => style.dash().to_string(),
    }
}

/// Compact counts: `1234 → "1.2K"`, `56_000_000 → "56.0M"`; sub-1000 plain.
/// Promotes at `999.95` so `999_999` renders as `"1.0M"` rather than `"1000.0K"`.
pub fn human_count(n: u64) -> String {
    const UNITS: [&str; 4] = ["K", "M", "G", "T"];
    if n < 1000 {
        return n.to_string();
    }
    let mut v = n as f64 / 1000.0;
    let mut u = 0;
    while v >= 999.95 && u < UNITS.len() - 1 {
        v /= 1000.0;
        u += 1;
    }
    format!("{v:.1}{}", UNITS[u])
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
/// newline-delimited updates when piped).
pub(crate) struct ProgressReporter {
    label: &'static str,
    unit_bytes: u64,
    tty: bool,
    style: RenderStyle,
    rate: RateWindow,
    started_at: Instant,
    wrote_line: bool,
}

impl ProgressReporter {
    pub(crate) fn new(label: &'static str, unit_bytes: u64) -> Self {
        Self::with_style(
            label,
            unit_bytes,
            RenderStyle::resolve(ColorMode::Auto, false),
        )
    }

    pub(crate) fn with_style(label: &'static str, unit_bytes: u64, style: RenderStyle) -> Self {
        Self {
            label,
            unit_bytes,
            tty: stdout_is_tty() && style.unicode,
            style,
            rate: RateWindow::new(),
            started_at: Instant::now(),
            wrote_line: false,
        }
    }

    pub(crate) fn update(&mut self, p: Progress) {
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
        if self.tty {
            use std::io::Write;
            print!(
                "\r\x1b[K{} {:>3}% {} {}/{} {}{}",
                self.label,
                p.pct(),
                progress_bar(p.pct(), 22, self.style),
                p.cursor,
                p.total,
                p.unit.name(),
                tail
            );
            let _ = std::io::stdout().flush();
            self.wrote_line = true;
        } else {
            println!(
                "{}: {}/{} {} ({}%){}",
                self.label,
                p.cursor,
                p.total,
                p.unit.name(),
                p.pct(),
                tail
            );
        }
    }

    pub(crate) fn finish(&mut self) {
        if self.tty && self.wrote_line {
            println!();
        }
    }
}

// ---- Exit-code classification ----------------------------------------------

/// Whether an [`ArrayStatus`] warrants exit code `2`.
pub fn needs_attention(st: &ArrayStatus) -> bool {
    st.needs_attention()
}

/// Shared exit-code classification honored identically in human and `--json`
/// `status` modes.
pub fn status_outcome(st: &ArrayStatus) -> StatusOutcome {
    st.outcome()
}

// ---- Event formatting ------------------------------------------------------

pub fn format_event_kind(kind: &EventKind) -> String {
    match kind {
        EventKind::StateChanged { from, to } => {
            format!("array state changed: {} -> {}", from.name(), to.name())
        }
        EventKind::DiskFailed {
            disk,
            reason,
            error,
        } => {
            let reason_str = match reason {
                FailureReason::IoError => "io_error",
                FailureReason::AdminFail => "admin_fail",
                FailureReason::AbsentOnBoot => "absent_on_boot",
                FailureReason::ConfigFailed => "config_failed",
            };
            match error {
                Some(e) => format!("{disk} failed ({reason_str}): {e}"),
                None => format!("{disk} failed ({reason_str})"),
            }
        }
        EventKind::FailurePersisted { disk, seqno } => {
            format!("persisted failure of {disk} to config (seqno {seqno})")
        }
        EventKind::JobStarted { op } => format!("{} started", op.name()),
        EventKind::JobPaused { op } => format!("{} paused", op.name()),
        EventKind::JobResumed { op } => format!("{} resumed", op.name()),
        EventKind::JobFinished { op, error, aborted } => match (error, *aborted) {
            (Some(e), _) => format!("{} failed: {e}", op.name()),
            (None, true) => format!("{} cancelled", op.name()),
            (None, false) => format!("{} completed", op.name()),
        },
        EventKind::StopPhase { phase, detail } => {
            if detail.is_empty() {
                format!("stop phase: {phase}")
            } else {
                format!("stop phase {phase}: {detail}")
            }
        }
        EventKind::StopFailed { error } => format!("stop failed: {error}"),
        EventKind::IdleClearFailed { error } => format!("idle intent clear failed: {error}"),
        EventKind::IntentDegraded { disk, detail } => {
            format!("intent degraded on {disk}: {detail}")
        }
        EventKind::ConfigMirrorDegraded { detail } => format!("config mirror degraded: {detail}"),
        EventKind::WorkerRecovered { reattached_vdevs } => {
            format!("worker recovered via UBLK_F_USER_RECOVERY ({reattached_vdevs} vdev(s))")
        }
    }
}

pub fn format_event_line(
    ev: &ArrayEvent,
    now_uptime_ms: Option<u64>,
    style: RenderStyle,
) -> String {
    let time_col = match now_uptime_ms {
        Some(now) if now >= ev.uptime_ms => {
            format!(
                "{} ago",
                human_duration_ms(now.saturating_sub(ev.uptime_ms))
            )
        }
        _ => format!("+{}", human_duration_ms(ev.uptime_ms)),
    };
    let sev_raw = match ev.severity {
        Severity::Info => "[info] ",
        Severity::Warn => "[warn] ",
        Severity::Error => "[error]",
    };
    let sev = match ev.severity {
        Severity::Info => style.cyan(sev_raw),
        Severity::Warn => style.amber(sev_raw),
        Severity::Error => style.red(sev_raw),
    };
    format!(
        "  #{:<4} {:>10}  {}  {}",
        ev.seq,
        style.dim(&time_col),
        sev,
        format_event_kind(&ev.kind)
    )
}

// ---- Modern one-shot status view -------------------------------------------

fn format_errs_compact(r: u64, w: u64, i: u64, style: RenderStyle) -> String {
    if r == 0 && w == 0 && i == 0 {
        return "0".to_string();
    }
    let mut parts = Vec::new();
    if r > 0 {
        parts.push(format!("{r}R"));
    }
    if w > 0 {
        parts.push(format!("{w}W"));
    }
    if i > 0 {
        parts.push(format!("{i}I"));
    }
    style.red(&parts.join("/"))
}

fn format_pool_box(out: &mut String, info: &StatusInfo, socket: &Path, style: RenderStyle) {
    let st = &info.status;
    let data_cnt = st
        .members
        .iter()
        .filter(|m| m.role == MemberRole::Data)
        .count();
    let parity_cnt = st.members.len().saturating_sub(data_cnt);
    let scheme_label = parity_coding_label(parity_cnt);

    let has_failed_member = st
        .members
        .iter()
        .any(|m| matches!(m.health, DiskHealth::Failed | DiskHealth::Absent));
    let (state_badge, state_text) = match st.state {
        ArrayState::Healthy if !st.warnings.is_empty() => {
            (style.badge_warn(), style.amber("healthy (warnings)"))
        }
        ArrayState::Healthy => (style.badge_ok(), style.green("healthy")),
        ArrayState::Degraded => (style.badge_warn(), style.amber("degraded")),
        ArrayState::Rebuilding if has_failed_member => {
            (style.badge_run(), style.cyan("rebuilding (degraded)"))
        }
        ArrayState::Rebuilding => (style.badge_run(), style.cyan("rebuilding")),
        ArrayState::Recovering => (style.badge_run(), style.cyan("recovering")),
    };
    let ro_tag = if st.read_only { " [READ-ONLY]" } else { "" };

    let title_left = format!(
        "POOL {}  {} {}{ro_tag}",
        style.bold(&st.array_name),
        state_badge,
        state_text
    );
    let sep = if style.unicode { "·" } else { "|" };
    let title_right = format!(
        "{scheme_label} {data_cnt}D+{parity_cnt}P {sep} up {} {sep} seqno {}",
        human_duration_ms(info.uptime_ms),
        st.config_seqno
    );

    let mut meta_parts = vec![
        format!("{} disk", st.metadata.disk_copies),
        format!("{} host", st.metadata.host_config_paths.len()),
    ];
    if let Some(ref dir) = st.metadata.intent_dir {
        meta_parts.push(format!("intent: {dir}"));
    }
    let meta_desc = format!(
        "{} ({})",
        st.metadata.config_placement,
        meta_parts.join(", ")
    );

    let dirty_bytes = st.dirty_regions.saturating_mul(st.region_size);
    let intent_note = if !st.intent_degraded_members.is_empty() {
        format!(
            " (intent: {} degraded on {})",
            style.badge_warn(),
            st.intent_degraded_members.join(", ")
        )
    } else {
        String::new()
    };

    let line1 = format!(
        "meta: {meta_desc}  dirty: {} regions ({}){intent_note}  worker: pid {}",
        st.dirty_regions,
        human_bytes(dirty_bytes),
        info.pid
    );

    let idle_str = match st.last_job(OpKind::IdleClear) {
        Some(c) if c.is_failed() => format!(
            "{} err ({})",
            style.badge_fail(),
            c.error_message().unwrap_or("")
        ),
        Some(c) if c.is_aborted() => format!(
            "{} {} ({})",
            style.badge_warn(),
            c.terminal.as_str(),
            human_duration_ms(c.duration_ms)
        ),
        Some(CompletedJob {
            outcome: JobOutcome::IdleClear { cleared_regions },
            duration_ms,
            ..
        }) => format!(
            "{} ok ({cleared_regions} cleared, {})",
            style.badge_ok(),
            human_duration_ms(*duration_ms)
        ),
        _ => format!("{} ok", style.badge_ok()),
    };
    let verify_part = match st.last_job(OpKind::Verify) {
        Some(v) if v.is_failed() => format!("  verified: {} err", style.badge_fail()),
        Some(v) if v.is_aborted() => format!(
            "  verified: {} {} ({})",
            style.badge_warn(),
            v.terminal.as_str(),
            human_duration_ms(v.duration_ms)
        ),
        Some(CompletedJob {
            outcome: JobOutcome::Verify { report },
            ..
        }) if report.mismatched_granules > 0 => format!(
            "  verified: {} {} mismatches",
            style.badge_warn(),
            report.mismatched_granules
        ),
        Some(v) => format!(
            "  verified: {} ok (0 mismatches, {})",
            style.badge_ok(),
            human_duration_ms(v.duration_ms)
        ),
        None => String::new(),
    };
    let line2 = format!(
        "idle-clear: {idle_str}{verify_part}  sock: {}",
        style.dim(&socket.display().to_string())
    );

    let min_inner = 90usize;
    let inner_w = min_inner
        .max(visible_len(&title_left) + visible_len(&title_right) + 6)
        .max(visible_len(&line1) + 2)
        .max(visible_len(&line2) + 2);

    if style.unicode {
        let fill = inner_w.saturating_sub(visible_len(&title_left) + visible_len(&title_right) + 4);
        let dashes: String = std::iter::repeat_n('─', fill.max(1)).collect();
        let _ = writeln!(
            out,
            "╭─ {title_left} {} {title_right} ─╮",
            style.dim(&dashes)
        );
        for body in [&line1, &line2] {
            let pad = inner_w.saturating_sub(visible_len(body) + 1);
            let _ = writeln!(out, "│ {body}{}│", " ".repeat(pad));
        }
        let bottom: String = std::iter::repeat_n('─', inner_w + 1).collect();
        let _ = writeln!(out, "╰{bottom}╯");
    } else {
        let _ = writeln!(out, "{title_left}  |  {title_right}");
        let _ = writeln!(
            out,
            "  guid: {}  {line1}",
            guid_prefix_ascii(&st.array_guid.to_hex())
        );
        let _ = writeln!(out, "  {line2}");
    }
}

fn write_op(
    out: &mut String,
    op: &OpProgress,
    granule_size: u64,
    region_size: u64,
    style: RenderStyle,
) {
    let p = op.progress();
    let unit_bytes = match p.unit {
        OpUnit::Granules => granule_size,
        OpUnit::Regions => region_size,
    };
    let done_b = p.cursor.saturating_mul(unit_bytes);
    let total_b = p.total.saturating_mul(unit_bytes);
    let mut tail = String::new();
    if op.paused {
        tail.push_str(&format!("  {}", style.amber("[PAUSED]")));
    } else if op.rate.bytes_per_sec > 0 {
        tail.push_str(&format!("  {}/s", human_bytes(op.rate.bytes_per_sec)));
        if let Some(eta_ms) = op.rate.eta_ms {
            tail.push_str(&format!("  ETA {}", human_duration_ms(eta_ms)));
        }
    } else if op.elapsed_ms > 500 && p.cursor > 0 {
        tail.push_str(&format!("  {}", human_rate(done_b, op.elapsed_ms)));
        let remaining = total_b.saturating_sub(done_b);
        let eta_ms = (remaining as f64 / (done_b as f64 / op.elapsed_ms as f64)) as u64;
        tail.push_str(&format!("  ETA {}", human_duration_ms(eta_ms)));
    }
    if let Some(repaired) = op.repaired_parity()
        && repaired > 0
    {
        tail.push_str(&format!("  ({repaired} parity repaired)"));
    }
    if let Some(errs) = op.read_errors() {
        tail.push_str(&format!("  ({errs} read errs)"));
    }
    if let Some(mm) = op.mismatched_granules()
        && mm > 0
    {
        tail.push_str(&format!("  ({mm} mismatches)"));
    }
    let _ = writeln!(
        out,
        "  {} {:<8} {}  {:>3}%  {} / {}  elapsed {}{}",
        style.badge_run(),
        p.kind.name(),
        progress_bar(p.pct(), 22, style),
        p.pct(),
        human_bytes(done_b),
        human_bytes(total_b),
        human_duration_ms(op.elapsed_ms),
        tail
    );
}

pub(crate) fn write_scrub_repairs(out: &mut String, indent: &str, report: &ScrubReport) {
    if report.repairs.items.is_empty() {
        return;
    }
    let idx: Vec<String> = report.repairs.items.iter().map(u64::to_string).collect();
    let more = if report.repairs.dropped > 0 {
        format!(" ... and {} more", report.repairs.dropped)
    } else {
        String::new()
    };
    let _ = writeln!(
        out,
        "{indent}repaired parity at granule(s) {}{more}",
        idx.join(", ")
    );
}

fn write_completed_job(
    out: &mut String,
    prefix: &str,
    job: &CompletedJob,
    granule_size: u64,
    style: RenderStyle,
) {
    let dur = human_duration_ms(job.duration_ms);
    let badge = if job.is_failed() {
        style.badge_fail()
    } else if job.is_attention_worthy() || job.is_aborted() {
        style.badge_warn()
    } else {
        style.badge_ok()
    };
    match &job.outcome {
        JobOutcome::Recovery { report } => {
            if let Some(e) = job.error_message() {
                let _ = writeln!(
                    out,
                    "{prefix}{badge} recovery  FAILED after {dur} ({} of {} regions): {e}",
                    report.progress.cursor, report.progress.total
                );
            } else if report.was_clean {
                let _ = writeln!(
                    out,
                    "{prefix}{badge} recovery  clean shutdown, nothing to sync (checked in {dur})"
                );
            } else {
                let unrec = if report.unrecoverable_granules > 0 {
                    format!(
                        ", {} UNRECOVERABLE granule(s)",
                        report.unrecoverable_granules
                    )
                } else {
                    String::new()
                };
                let _ = writeln!(
                    out,
                    "{prefix}{badge} recovery  synced {} dirty region(s), {} granule(s) rewritten{unrec}, in {dur}",
                    report.progress.cursor, report.granules_rewritten
                );
            }
        }
        JobOutcome::Scrub { report } => {
            let p = report.progress;
            if let Some(e) = job.error_message() {
                let _ = writeln!(
                    out,
                    "{prefix}{badge} scrub     FAILED after {dur} ({} of {} granules checked): {e}",
                    p.cursor, p.total
                );
            } else {
                let aborted = if job.is_aborted() { " (aborted)" } else { "" };
                let _ = writeln!(
                    out,
                    "{prefix}{badge} scrub     {} granules checked, {} parity repaired{aborted}, in {dur}",
                    human_count(p.total),
                    report.repaired_parity
                );
            }
            write_scrub_repairs(out, &format!("{prefix}          "), report);
        }
        JobOutcome::Verify { report } => {
            let p = report.progress;
            if let Some(e) = job.error_message() {
                let _ = writeln!(
                    out,
                    "{prefix}{badge} verify    FAILED after {dur} ({} of {} granules checked): {e}",
                    p.cursor, p.total
                );
            } else {
                let aborted = if job.is_aborted() { " (aborted)" } else { "" };
                let _ = writeln!(
                    out,
                    "{prefix}{badge} verify    {} granules checked, {} clean, {} mismatches{aborted}, in {dur}",
                    human_count(p.total),
                    report.clean_granules,
                    report.mismatched_granules
                );
            }
        }
        JobOutcome::Rebuild {
            disk,
            dev_path,
            report,
        } => {
            let p = report.progress;
            let bytes = job.bytes_rebuilt(granule_size).unwrap_or(0);
            match &job.terminal {
                JobTerminalState::Failed { message } => {
                    let _ = writeln!(
                        out,
                        "{prefix}{badge} rebuild   {disk} onto {dev_path} -- FAILED after {dur} ({} of {} granules): {message}",
                        p.cursor, p.total
                    );
                    let _ = writeln!(out, "{prefix}          re-run replace with a fresh device");
                }
                JobTerminalState::Cancelled => {
                    let _ = writeln!(
                        out,
                        "{prefix}{badge} rebuild   {disk} onto {dev_path} -- cancelled after {dur} ({} of {} granules)",
                        p.cursor, p.total
                    );
                }
                JobTerminalState::Interrupted => {
                    let _ = writeln!(
                        out,
                        "{prefix}{badge} rebuild   {disk} onto {dev_path} -- interrupted after {dur} ({} of {} granules)",
                        p.cursor, p.total
                    );
                }
                JobTerminalState::Succeeded => {
                    let errs = if report.read_errors > 0 {
                        format!(" ({} read errors reconstructed around)", report.read_errors)
                    } else {
                        String::new()
                    };
                    let _ = writeln!(
                        out,
                        "{prefix}{badge} rebuild   {disk} onto {dev_path} -- ok: {} in {dur} ({}){errs}",
                        human_bytes(bytes),
                        human_rate(bytes, job.duration_ms)
                    );
                }
            }
        }
        JobOutcome::IdleClear { .. } => {
            if let Some(e) = job.error_message() {
                let _ = writeln!(out, "{prefix}{badge} idle-clr  FAILED after {dur}: {e}");
            }
        }
    }
}

/// Render the full one-shot `status` view with explicit [`RenderStyle`].
pub fn format_status_styled(
    info: &StatusInfo,
    socket: &Path,
    style: RenderStyle,
) -> (String, StatusOutcome) {
    let mut out = String::new();
    let st = &info.status;
    let outcome = status_outcome(st);

    // 1. POOL box header
    format_pool_box(&mut out, info, socket, style);

    // 2. WARNINGS section
    if !st.warnings.is_empty() {
        let _ = writeln!(out);
        let _ = writeln!(
            out,
            "{}",
            style.amber(&format!("WARNINGS (exit code {})", outcome.code()))
        );
        for w in &st.warnings {
            let _ = writeln!(out, "  {} {w}", style.badge_warn());
        }
    }

    // 3. ARRAY IO (cumulative)
    let mut cum_guest_lat = LatencyHist::default();
    for v in &info.vdevs {
        cum_guest_lat.merge_in_place(&v.guest_lat);
    }
    let mut cum_dev_lat = LatencyHist::default();
    for os in &info.disk_os {
        cum_dev_lat.merge_in_place(&os.lat.dev_combined_hist());
    }
    let write_amp_x100 = if st.stats.guest_write_bytes == 0 {
        None
    } else {
        let phys_write =
            (st.stats.dev_write_bytes as u128).saturating_add(st.stats.intent_bytes as u128);
        let amp = phys_write.saturating_mul(100) / (st.stats.guest_write_bytes as u128);
        Some(u32::try_from(amp).unwrap_or(u32::MAX))
    };
    let amp_str = match write_amp_x100 {
        Some(x100) => format!("   amp: {:.2}x", x100 as f64 / 100.0),
        None => String::new(),
    };
    let _ = writeln!(out);
    let _ = writeln!(out, "{}", style.bold("ARRAY IO (cumulative)"));
    let _ = writeln!(
        out,
        "  guest     {:>6} R / {:>6} W ops   {:>9} R / {:>9} W   lat p50/p99: {} / {} ms",
        human_count(st.stats.guest_reads),
        human_count(st.stats.guest_writes),
        human_bytes(st.stats.guest_read_bytes),
        human_bytes(st.stats.guest_write_bytes),
        opt_us_to_ms(cum_guest_lat.p50_us(), style),
        opt_us_to_ms(cum_guest_lat.p99_us(), style),
    );
    let _ = writeln!(
        out,
        "  physical  {:>6} R / {:>6} W ops   {:>9} R / {:>9} W   lat p50/p99: {} / {} ms{amp_str}",
        human_count(st.stats.dev_reads),
        human_count(st.stats.dev_writes),
        human_bytes(st.stats.dev_read_bytes),
        human_bytes(st.stats.dev_write_bytes),
        opt_us_to_ms(cum_dev_lat.p50_us(), style),
        opt_us_to_ms(cum_dev_lat.p99_us(), style),
    );
    let _ = writeln!(
        out,
        "  intent    {:>6} W ({})   errors: {} R / {} W / {} I",
        human_count(st.stats.intent_writes),
        human_bytes(st.stats.intent_bytes),
        st.stats.read_errors,
        st.stats.write_errors,
        st.stats.intent_errors,
    );

    // 4. DISKS table (always show 0-based SLOT)
    let _ = writeln!(out);
    let _ = writeln!(out, "{}", style.bold("DISKS"));
    let mut disk_table = Table::styled(
        &[
            "SLOT",
            "NAME",
            "ROLE",
            "HEALTH",
            "SIZE",
            "IO(R/W)",
            "BYTES(R/W)",
            "p50/p99(ms)",
            "INTENT",
            "ERRS",
            "DEVICE",
        ],
        &[
            Align::Right,
            Align::Left,
            Align::Left,
            Align::Left,
            Align::Right,
            Align::Right,
            Align::Right,
            Align::Right,
            Align::Right,
            Align::Right,
            Align::Left,
        ],
        style,
        true,
    );

    let mut error_notes: Vec<String> = Vec::new();
    for (idx, m) in st.members.iter().enumerate() {
        let os_snap = info.disk_os.get(idx);

        let role_label = match m.role {
            MemberRole::Parity => match m.slot {
                0 => "parity-P",
                1 => "parity-Q",
                2 => "parity-R",
                _ => "parity",
            },
            MemberRole::Data => crate::cli::role_str(m.role),
        };

        let mut health = match m.health {
            DiskHealth::Healthy => format!("{} healthy", style.badge_ok()),
            DiskHealth::Rebuilding => {
                let pct = st
                    .op(OpKind::Rebuild)
                    .map(|op| format!(" {}%", op.progress().pct()))
                    .unwrap_or_default();
                format!(
                    "{} {}",
                    style.badge_run(),
                    style.cyan(&format!("rebuilding{pct}"))
                )
            }
            DiskHealth::Failed => {
                let why = match m.failure_reason {
                    Some(FailureReason::IoError) => " (eio)",
                    Some(FailureReason::AdminFail) => " (admin)",
                    Some(FailureReason::AbsentOnBoot) => " (absent)",
                    Some(FailureReason::ConfigFailed) => " (cfg)",
                    None => "",
                };
                format!(
                    "{} {}",
                    style.badge_fail(),
                    style.red(&format!("failed{why}"))
                )
            }
            DiskHealth::Absent => format!("{} {}", style.badge_fail(), style.red("absent")),
        };
        if m.state == MemberState::Failed
            && !matches!(m.health, DiskHealth::Failed | DiskHealth::Absent)
        {
            health.push_str(" [config: failed]");
        }

        let size_col = if m.size_bytes == 0 {
            style.dash().to_string()
        } else {
            human_bytes(m.size_bytes)
        };
        let io_col = format!(
            "{} / {}",
            human_count(m.metrics.dev_reads),
            human_count(m.metrics.dev_writes)
        );
        let bytes_col = format!(
            "{} / {}",
            human_bytes(m.metrics.dev_read_bytes),
            human_bytes(m.metrics.dev_write_bytes)
        );
        let cum = os_snap.map(|os| os.lat.dev_combined_hist());
        let (p50, p99) = (
            cum.as_ref().and_then(LatencyHist::p50_us),
            cum.as_ref().and_then(LatencyHist::p99_us),
        );
        let lat_col = format!(
            "{} / {}",
            opt_us_to_ms(p50, style),
            opt_us_to_ms(p99, style)
        );
        let label = m.label();
        let intent_col = if m.role == MemberRole::Parity {
            if st.intent_degraded_members.contains(&label) {
                format!("{} err", style.badge_warn())
            } else {
                human_count(m.metrics.intent_writes)
            }
        } else {
            style.dash().to_string()
        };
        let errs_col = format_errs_compact(
            m.metrics.read_errors,
            m.metrics.write_errors,
            m.metrics.intent_errors,
            style,
        );
        let device = if m.dev_path.is_empty() {
            "(no device)".to_string()
        } else {
            style.dim(&m.dev_path)
        };

        let slot_str = m.slot.to_string();
        disk_table.row(vec![
            slot_str,
            label.clone(),
            role_label.to_string(),
            health,
            size_col,
            io_col,
            bytes_col,
            lat_col,
            intent_col,
            errs_col,
            device,
        ]);

        if let Some(err) = m.metrics.last_error {
            let age = os_snap
                .and_then(|s| s.last_error_age_ms)
                .map(|ms| format!(", {} ago", human_duration_ms(ms)))
                .unwrap_or_default();
            let errno_s = err
                .errno
                .map(|e| format!("errno {e}"))
                .unwrap_or_else(|| "dev error".into());
            let branch = if style.unicode { "└─" } else { "`-" };
            error_notes.push(format!(
                "    {branch} {label}: last error {} @ {} ({errno_s}{age})",
                err.op.as_str(),
                human_bytes(err.offset)
            ));
        }
    }
    disk_table.write_to(&mut out);
    for note in error_notes {
        let _ = writeln!(out, "{}", style.dim(&note));
    }

    // 5. VOLUMES table
    let _ = writeln!(out);
    let _ = writeln!(out, "{}", style.bold("VOLUMES"));
    if info.vdevs.is_empty() {
        let _ = writeln!(out, "  (none published -- the array is still recovering)");
    } else {
        let mut vt = Table::styled(
            &[
                "NAME",
                "UBLK",
                "SYMLINK",
                "GUEST p50/p99",
                "MOUNT",
                "FS",
                "MODE",
            ],
            &[
                Align::Left,
                Align::Left,
                Align::Left,
                Align::Right,
                Align::Left,
                Align::Left,
                Align::Left,
            ],
            style,
            true,
        );
        for v in &info.vdevs {
            let (gp50, gp99) = (v.guest_lat.p50_us(), v.guest_lat.p99_us());
            let glat = format!(
                "{} / {} ms",
                opt_us_to_ms(gp50, style),
                opt_us_to_ms(gp99, style)
            );
            let sym = v
                .symlink_path
                .clone()
                .unwrap_or_else(|| style.dash().to_string());
            if v.mounts.is_empty() {
                vt.row(vec![
                    v.label.clone(),
                    v.bdev_path.clone(),
                    sym,
                    glat,
                    "(not mounted)".into(),
                    style.dash().into(),
                    style.dash().into(),
                ]);
            } else {
                for (mi, mnt) in v.mounts.iter().enumerate() {
                    vt.row(vec![
                        if mi == 0 {
                            v.label.clone()
                        } else {
                            String::new()
                        },
                        if mi == 0 {
                            v.bdev_path.clone()
                        } else {
                            String::new()
                        },
                        if mi == 0 { sym.clone() } else { String::new() },
                        if mi == 0 { glat.clone() } else { String::new() },
                        mnt.mountpoint.clone(),
                        mnt.fstype.clone(),
                        if mnt.read_only {
                            "ro".into()
                        } else {
                            "rw".into()
                        },
                    ]);
                }
            }
        }
        vt.write_to(&mut out);
    }

    // 6. ACTIVE JOBS
    let _ = writeln!(out);
    let _ = writeln!(out, "{}", style.bold("ACTIVE JOBS"));
    if st.ops.is_empty() {
        let _ = writeln!(out, "  idle");
    } else {
        for op in &st.ops {
            write_op(&mut out, op, st.granule_size, st.region_size, style);
        }
    }

    // 7. RECENT OPS & RECENT EVENTS
    let visible_recent: Vec<&CompletedJob> = st
        .recent_jobs
        .iter()
        .filter(|j| !matches!(j.outcome, JobOutcome::IdleClear { .. }) || !j.ok())
        .collect();
    if !visible_recent.is_empty() {
        let _ = writeln!(out);
        let _ = writeln!(out, "{}", style.bold("RECENT OPS"));
        for job in visible_recent {
            write_completed_job(&mut out, "  ", job, st.granule_size, style);
        }
    }

    if !info.recent_events.is_empty() {
        let _ = writeln!(out);
        let _ = writeln!(
            out,
            "{}",
            style.bold(&format!(
                "RECENT EVENTS (last {})",
                info.recent_events.len()
            ))
        );
        let now_ms = info.uptime_ms;
        for ev in &info.recent_events {
            let _ = writeln!(out, "{}", format_event_line(ev, Some(now_ms), style));
        }
    }

    (out, outcome)
}

/// Print the online `status <pool>` view and return its [`StatusOutcome`].
pub fn render_status(info: &StatusInfo, socket: &Path, style: RenderStyle) -> StatusOutcome {
    let (rendered, outcome) = format_status_styled(info, socket, style);
    print!("{rendered}");
    outcome
}

// ---- Multi-pool POOLS table & JSON summary ---------------------------------

fn serialize_guid_hex<S>(guid: &Guid, serializer: S) -> Result<S::Ok, S::Error>
where
    S: serde::Serializer,
{
    serializer.serialize_str(&guid.to_hex())
}

/// Unified pool summary powering both the `POOLS` table (`format_pools_table`)
/// and `--json` (`ferraid status --all --json` / `ferraid pool list --json`).
#[derive(Debug, Clone, Serialize)]
pub struct PoolSummary {
    pub name: String,
    #[serde(serialize_with = "serialize_guid_hex")]
    pub guid: Guid,
    pub status: String,
    pub locality: String,
    #[serde(skip)]
    pub health_kind: PoolHealthBadge,
    pub health: String,
    pub scheme: String,
    pub config_placement: String,
    pub disks: String,
    pub note: String,
    pub exit_code: u8,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub live: Option<StatusInfo>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PoolHealthBadge {
    Ok,
    Run,
    Warn,
    Fail,
}

pub fn format_pools_table(rows: &[PoolSummary], style: RenderStyle) -> String {
    let mut out = String::new();
    let _ = writeln!(out, "{}", style.bold("POOLS"));
    if rows.is_empty() {
        let _ = writeln!(out, "  (no ferraid pools found)");
        return out;
    }
    let mut t = Table::styled(
        &[
            "NAME",
            "GUID",
            "STATUS",
            "HEALTH",
            "SCHEME",
            "META",
            "DISKS",
            "ACTION / NOTE",
        ],
        &[
            Align::Left,
            Align::Left,
            Align::Left,
            Align::Left,
            Align::Left,
            Align::Left,
            Align::Left,
            Align::Left,
        ],
        style,
        true,
    );
    for r in rows {
        let health_cell = match r.health_kind {
            PoolHealthBadge::Ok => format!("{} {}", style.badge_ok(), style.green(&r.health)),
            PoolHealthBadge::Run => format!("{} {}", style.badge_run(), style.cyan(&r.health)),
            PoolHealthBadge::Warn => format!("{} {}", style.badge_warn(), style.amber(&r.health)),
            PoolHealthBadge::Fail => format!("{} {}", style.badge_fail(), style.red(&r.health)),
        };
        t.row(vec![
            style.bold(&r.name),
            short_guid_ellipsis(r.guid),
            r.status.clone(),
            health_cell,
            r.scheme.clone(),
            r.config_placement.clone(),
            r.disks.clone(),
            r.note.clone(),
        ]);
    }
    t.write_to(&mut out);
    out
}

// ---- ActionPlan & Busy-Mount Refusal ---------------------------------------

pub fn format_action_plan(plan: &ActionPlan, style: RenderStyle) -> String {
    let mut out = String::new();
    let fp = plan
        .target_fingerprint
        .get(..12)
        .unwrap_or(plan.target_fingerprint.as_str());
    let _ = writeln!(
        out,
        "{}  {} (seqno {}, fp {fp}...)",
        style.bold("PLAN"),
        plan.summary,
        plan.config_seqno
    );
    if !plan.impacts.is_empty() {
        let _ = writeln!(out, "  {}", style.bold("IMPACTS"));
        for imp in &plan.impacts {
            let bullet = if style.unicode { "•" } else { "*" };
            match imp {
                PlanImpact::DestroysData { device, detail } => {
                    let _ = writeln!(
                        out,
                        "    {} {}: {device} -- {detail}",
                        style.red(bullet),
                        style.red("DestroysData")
                    );
                }
                PlanImpact::ForeignSignature { device, signature } => {
                    let _ = writeln!(
                        out,
                        "    {} {}: {device} carries {signature}",
                        style.amber(bullet),
                        style.amber("ForeignSignature")
                    );
                }
                PlanImpact::AdoptsExistingData { device, fstype } => {
                    let fs = fstype.as_deref().unwrap_or("existing data");
                    let _ = writeln!(
                        out,
                        "    {} {}: {device} ({fs}, read-only adoption)",
                        style.cyan(bullet),
                        style.cyan("AdoptsExistingData")
                    );
                }
                PlanImpact::MountedVdev { vdev, mounts } => {
                    let mpts: Vec<&str> = mounts.iter().map(|m| m.mountpoint.as_str()).collect();
                    let _ = writeln!(
                        out,
                        "    {} {}: {vdev} mounted at {}",
                        style.red(bullet),
                        style.red("MountedVdev"),
                        mpts.join(", ")
                    );
                }
                PlanImpact::FullParityResync { bytes } => {
                    let _ = writeln!(
                        out,
                        "    {} FullParityResync: marks all regions dirty ({} resync on next `ferraid up`)",
                        style.amber(bullet),
                        human_bytes(*bytes)
                    );
                }
                PlanImpact::DegradesRedundancy {
                    remaining_fault_tolerance,
                } => {
                    let _ = writeln!(
                        out,
                        "    {} DegradesRedundancy: remaining fault tolerance = {remaining_fault_tolerance}",
                        style.amber(bullet)
                    );
                }
                PlanImpact::SingleConfigCopyWarning { parity_count } => {
                    let _ = writeln!(
                        out,
                        "    {} SingleConfigCopyWarning: host-only pool with P={parity_count} has only 1 config copy",
                        style.amber(bullet)
                    );
                }
            }
        }
    }

    let req = &plan.required_confirmations;
    let mut flags = Vec::new();
    if req.adopt {
        flags.push("--keep-existing-data".to_string());
    }
    if req.force {
        flags.push("--force".to_string());
    }
    if let Some(ref cp) = req.confirm_pool {
        flags.push(format!("--confirm-pool {cp}"));
    }
    if !flags.is_empty() {
        let _ = writeln!(
            out,
            "  {} {}",
            style.amber("REQUIRED FLAGS:"),
            flags.join(" ")
        );
    }
    out
}

/// Format the busy-mount refusal table for `ferraid down <pool>` (exit `3`).
pub fn format_mounted_vdevs_refusal(
    pool: &str,
    vdevs: &[(String, Vec<VdevMount>)],
    style: RenderStyle,
) -> String {
    let mut out = String::new();
    let _ = writeln!(
        out,
        "{}",
        style.red(&format!(
            "error: pool '{pool}' has mounted volumes (exit 3)"
        ))
    );
    let mut t = Table::styled(
        &["VOLUME", "SOURCE", "MOUNT", "FS", "MODE"],
        &[
            Align::Left,
            Align::Left,
            Align::Left,
            Align::Left,
            Align::Left,
        ],
        style,
        false,
    );
    for (vdev_name, mounts) in vdevs {
        for m in mounts {
            t.row(vec![
                vdev_name.clone(),
                m.source.clone(),
                m.mountpoint.clone(),
                m.fstype.clone(),
                if m.read_only { "ro" } else { "rw" }.into(),
            ]);
        }
    }
    t.write_to(&mut out);
    let _ = writeln!(
        out,
        "hint: unmount volumes first, or re-run with --force to tear down anyway"
    );
    out
}

// ---- Plain-TTY `--watch --plain` single-line stream ------------------------

pub fn format_watch_plain_line(
    ts_unix: u64,
    state: ArrayState,
    dirty_regions: u64,
    array_totals: &ArrayLiveTotals,
    ops: &[OpProgress],
) -> String {
    let t = array_totals;
    let amp = match t.write_amp_x100 {
        Some(x) => format!("{:.2}x", x as f64 / 100.0),
        None => "-".into(),
    };
    let gp99 = opt_us_to_ms(t.guest_p99_us, RenderStyle::PLAIN);
    let dp99 = opt_us_to_ms(t.dev_p99_us, RenderStyle::PLAIN);
    let (job_pct, eta) = match ops.first() {
        Some(op) => {
            let p = op.progress();
            let eta_s = op
                .rate
                .eta_ms
                .map(human_duration_ms)
                .unwrap_or_else(|| "-".into());
            (format!("{}:{}%", p.kind.name(), p.pct()), eta_s)
        }
        None => ("idle".into(), "-".into()),
    };
    format!(
        "ts={ts_unix} state={} guest_rw_mib_s={}/{} phys_rw_mib_s={}/{} amp={amp} guest_p99_ms={gp99} disk_p99_ms={dp99} dirty={} job={job_pct} eta={eta}",
        state.name(),
        bps_to_mib_str(t.guest_read_bps),
        bps_to_mib_str(t.guest_write_bps),
        bps_to_mib_str(t.dev_read_bps),
        bps_to_mib_str(t.dev_write_bps),
        dirty_regions,
    )
}

// ---- Detailed offline pool view --------------------------------------------

pub(crate) struct OfflinePoolView<'a> {
    pub(crate) array_guid: Guid,
    pub(crate) meta: &'a ArrayMeta,
    pub(crate) seqno: u64,
    pub(crate) locality: PoolLocality,
    pub(crate) daemon: &'a str,
    pub(crate) config_redundancy_warning: Option<&'a str>,
    pub(crate) member_paths: &'a std::collections::BTreeMap<Guid, String>,
    pub(crate) style: RenderStyle,
}

pub(crate) fn format_offline_pool(view: &OfflinePoolView<'_>) -> String {
    let mut out = String::new();
    let meta = view.meta;
    let style = view.style;
    let _ = writeln!(
        out,
        "pool {} (guid {}, config seqno {})",
        style.bold(&meta.array_name),
        guid_prefix_ascii(&view.array_guid.to_hex()),
        view.seqno
    );
    let locality_str = match view.locality {
        PoolLocality::Foreign => style.amber(pool_locality_str(view.locality)),
        PoolLocality::Local => pool_locality_str(view.locality).to_string(),
    };
    let _ = writeln!(
        out,
        "  placement: {}   locality: {}",
        config_placement_str(meta.config_placement),
        locality_str
    );
    if view.locality == PoolLocality::Foreign {
        let _ = writeln!(
            out,
            "  hint: foreign pool not registered locally -- run `ferraid pool import {}` to import it",
            meta.array_name
        );
    }
    let _ = writeln!(out, "  daemon: {}", view.daemon);
    if let Some(warn) = view.config_redundancy_warning {
        let _ = writeln!(out, "  {} {warn}", style.amber("WARNING:"));
    }
    for m in &meta.members {
        let found = view
            .member_paths
            .get(&m.part_uuid.as_guid())
            .cloned()
            .unwrap_or_else(|| "(device not found)".to_string());
        let state_str = match m.state {
            MemberState::Ok => style.green(crate::cli::state_str(m.state)),
            MemberState::Failed => style.red(crate::cli::state_str(m.state)),
        };
        let epoch_tag = if m.role() == MemberRole::Parity {
            format!(" epoch={}", m.parity_epoch())
        } else {
            String::new()
        };
        let _ = writeln!(
            out,
            "  {} [{}] {}{epoch_tag} guid {}  {}",
            m.label(),
            crate::cli::role_str(m.role()),
            state_str,
            guid_prefix_ascii(&m.part_uuid.to_hex()),
            style.dim(&found),
        );
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support::{sample_array_status, sample_mounted_vdev, status_info_from_array};
    use ferraid_core::array::ArrayStats;
    use ferraid_core::disk::DiskMetrics;
    use ferraid_core::disk_ref::DiskRef;
    use ferraid_core::meta::{ARRAY_META_FORMAT_VERSION, MemberMeta};
    use ferraid_proto::rpc::{ArrayLiveTotals, ConfirmFlags, VdevMount};
    use std::collections::BTreeMap;

    #[test]
    fn units_render() {
        assert_eq!(human_bytes(512), "512 B");
        assert_eq!(human_bytes(1536), "1.5 KiB");
        assert_eq!(human_count(999), "999");
        assert_eq!(human_count(1_200), "1.2K");
        assert_eq!(human_count(56_000_000), "56.0M");
        assert_eq!(human_duration_ms(4_200), "4.2s");
        assert_eq!(human_duration_ms(3_660_000), "1h01m");
    }

    #[test]
    fn bar_is_fixed_width() {
        assert_eq!(bar(0).len(), 24);
        assert_eq!(bar(100).len(), 24);
        assert!(bar(50).starts_with("[###########"));
        assert!(!bar(50).contains('\x1b'));
    }

    #[test]
    fn style_resolution_honors_no_color_plain_and_non_tty() {
        assert_eq!(
            RenderStyle::resolve_with(ColorMode::Auto, false, true, false),
            RenderStyle::FANCY
        );
        // NO_COLOR disables ANSI & Unicode.
        assert_eq!(
            RenderStyle::resolve_with(ColorMode::Auto, false, true, true),
            RenderStyle::PLAIN
        );
        // Non-TTY disables ANSI & Unicode under Auto.
        assert_eq!(
            RenderStyle::resolve_with(ColorMode::Auto, false, false, false),
            RenderStyle::PLAIN
        );
        // --plain always forces PLAIN even with --color=always.
        assert_eq!(
            RenderStyle::resolve_with(ColorMode::Always, true, true, false),
            RenderStyle::PLAIN
        );
        // --color=always enables ANSI even on non-TTY when not --plain.
        assert_eq!(
            RenderStyle::resolve_with(ColorMode::Always, false, false, true),
            RenderStyle::FANCY
        );
        // --color=never disables ANSI.
        assert_eq!(
            RenderStyle::resolve_with(ColorMode::Never, false, true, false),
            RenderStyle::PLAIN
        );
    }

    fn base_status() -> ArrayStatus {
        let mut st = sample_array_status("tank", Guid([0x8f; 16]));
        st.config_seqno = 17;
        st.region_size = 1 << 30;
        st.parity_cover = 4 << 30;
        st.members[0].dev_path = "/dev/sda1".into();
        st.members[0].size_bytes = 4 << 30;
        st.members[1].dev_path = "/dev/sdb1".into();
        st.members[1].size_bytes = 4 << 30;
        st
    }

    fn wrap_info(mut status: ArrayStatus) -> StatusInfo {
        if status.stats == ArrayStats::default() {
            status.stats = ArrayStats {
                guest_reads: 1_200,
                guest_writes: 600,
                guest_read_bytes: 26 << 20,
                guest_write_bytes: 100 << 20,
                dev_reads: 3_400,
                dev_writes: 1_800,
                dev_read_bytes: 230 << 20,
                dev_write_bytes: 580 << 20,
                intent_writes: 180,
                intent_bytes: 1 << 20,
                ..Default::default()
            };
        }
        if status.members.len() >= 2 && status.members[0].metrics == DiskMetrics::default() {
            status.members[0].metrics = DiskMetrics {
                guest_reads: 1_200,
                guest_writes: 600,
                guest_read_bytes: 26 << 20,
                guest_write_bytes: 100 << 20,
                dev_reads: 1_200,
                dev_writes: 600,
                dev_read_bytes: 26 << 20,
                dev_write_bytes: 100 << 20,
                ..Default::default()
            };
            status.members[1].metrics = DiskMetrics {
                dev_reads: 2_200,
                dev_writes: 1_200,
                dev_read_bytes: 204 << 20,
                dev_write_bytes: 480 << 20,
                intent_writes: 180,
                intent_bytes: 1 << 20,
                ..Default::default()
            };
        }
        let mut info = status_info_from_array(status);
        info.uptime_ms = 42_000;
        info.vdevs = vec![sample_mounted_vdev("d0", "tank", 4 << 30, "/mnt/d0")];
        info
    }

    #[test]
    fn plain_vs_fancy_status_snapshots_and_exit_codes() {
        let info = wrap_info(base_status());
        let sock = Path::new("/run/ferraid/pools/8f8f/mon.sock");

        let (plain, out_plain) = format_status_styled(&info, sock, RenderStyle::PLAIN);
        assert_eq!(out_plain, StatusOutcome::Healthy);
        assert_eq!(out_plain.code(), 0);
        assert!(
            !plain.contains('\x1b'),
            "plain must have zero ANSI escapes:\n{plain}"
        );
        assert!(
            !plain.contains('╭'),
            "plain must have zero Unicode box glyphs:\n{plain}"
        );
        assert!(
            plain.contains("[OK]"),
            "plain must use ASCII badge:\n{plain}"
        );
        assert!(plain.contains("ARRAY IO (cumulative)"), "got:\n{plain}");
        assert!(plain.contains("amp: 5.81x"), "got:\n{plain}");
        assert!(plain.contains("IO(R/W)"), "got:\n{plain}");
        assert!(plain.contains("BYTES(R/W)"), "got:\n{plain}");
        assert!(plain.contains("1.2K / 600"), "got:\n{plain}");
        assert!(plain.contains("26.0 MiB / 100.0 MiB"), "got:\n{plain}");
        assert!(
            plain.contains("/dev/disk/by-ferraid/tank/d0"),
            "got:\n{plain}"
        );

        let (fancy, out_fancy) = format_status_styled(&info, sock, RenderStyle::FANCY);
        assert_eq!(out_fancy, StatusOutcome::Healthy);
        assert!(
            fancy.contains('\x1b'),
            "fancy must contain ANSI escapes:\n{fancy}"
        );
        assert!(
            fancy.contains("╭─"),
            "fancy must render rounded box:\n{fancy}"
        );
        assert!(
            fancy.contains('●'),
            "fancy must use semantic dot badge:\n{fancy}"
        );
        assert_eq!(
            visible_len(&strip_ansi(&fancy)),
            strip_ansi(&fancy).chars().count()
        );
    }

    #[test]
    fn status_outcome_flags_warnings_idle_clear_and_unrecoverable_granules() {
        use ferraid_proto::status::PoolWarning;

        let ok = base_status();
        assert_eq!(status_outcome(&ok).code(), 0);

        let mut with_warn = base_status();
        with_warn
            .warnings
            .push(PoolWarning::SingleConfigCopy { parity_count: 2 });
        assert_eq!(status_outcome(&with_warn).code(), 2);

        let mut with_mirror_deg = base_status();
        with_mirror_deg
            .warnings
            .push(PoolWarning::ConfigMirrorDegraded {
                detail: "/mnt/usb/config.img: timed out".into(),
            });
        let (mirror_txt, mirror_out) = format_status_styled(
            &wrap_info(with_mirror_deg),
            Path::new("/run/ferraid/s"),
            RenderStyle::PLAIN,
        );
        assert_eq!(mirror_out.code(), 2);
        assert!(
            mirror_txt.contains("config mirror degraded: /mnt/usb/config.img: timed out"),
            "got:\n{mirror_txt}"
        );

        let mut with_idle_err = base_status();
        with_idle_err.recent_jobs.push(CompletedJob {
            outcome: JobOutcome::IdleClear { cleared_regions: 0 },
            terminal: JobTerminalState::Failed {
                message: "transient write error".into(),
            },
            duration_ms: 12,
            finished_at_unix_ms: 0,
        });
        assert_eq!(status_outcome(&with_idle_err).code(), 2);

        let mut with_unrec = base_status();
        with_unrec.recent_jobs.push(CompletedJob {
            outcome: JobOutcome::Recovery {
                report: ferraid_core::array::RecoveryReport {
                    progress: Progress {
                        kind: OpKind::Recovery,
                        unit: OpUnit::Regions,
                        cursor: 1,
                        total: 1,
                        done: true,
                    },
                    granules_rewritten: 0,
                    unrecoverable_granules: 3,
                    was_clean: false,
                },
            },
            terminal: JobTerminalState::Succeeded,
            duration_ms: 5,
            finished_at_unix_ms: 0,
        });
        assert_eq!(status_outcome(&with_unrec).code(), 2);

        // A succeeded rebuild supersedes an earlier cancelled rebuild in `recent_jobs`,
        // so the pool does NOT stay stuck at exit 2.
        let mut recovered_rebuild = base_status();
        recovered_rebuild.recent_jobs = vec![
            CompletedJob {
                outcome: JobOutcome::Rebuild {
                    disk: "d1".into(),
                    dev_path: "/dev/sdf".into(),
                    report: ferraid_core::array::RebuildReport {
                        target: DiskRef::Data(1),
                        progress: Progress {
                            kind: OpKind::Rebuild,
                            unit: OpUnit::Granules,
                            cursor: 10,
                            total: 10,
                            done: true,
                        },
                        read_errors: 0,
                    },
                },
                terminal: JobTerminalState::Succeeded,
                duration_ms: 50,
                finished_at_unix_ms: 200,
            },
            CompletedJob {
                outcome: JobOutcome::Rebuild {
                    disk: "d1".into(),
                    dev_path: "/dev/sde".into(),
                    report: ferraid_core::array::RebuildReport {
                        target: DiskRef::Data(1),
                        progress: Progress {
                            kind: OpKind::Rebuild,
                            unit: OpUnit::Granules,
                            cursor: 3,
                            total: 10,
                            done: false,
                        },
                        read_errors: 0,
                    },
                },
                terminal: JobTerminalState::Cancelled,
                duration_ms: 20,
                finished_at_unix_ms: 100,
            },
        ];
        assert_eq!(status_outcome(&recovered_rebuild).code(), 0);
    }

    #[test]
    fn status_renders_slot_parity_roles_and_warnings() {
        use ferraid_proto::status::PoolWarning;

        let mut st = base_status();
        st.metadata.config_placement = ConfigPlacement::Host;
        st.members[0].slot = 2;
        st.members[1].slot = 0;
        st.warnings
            .push(PoolWarning::SingleConfigCopy { parity_count: 2 });
        st.warnings.push(PoolWarning::IntentDegraded {
            disk: "parity-0".into(),
            detail: "EIO".into(),
        });
        st.intent_degraded_members = vec!["parity-0".into()];

        let (text, outcome) = format_status_styled(
            &wrap_info(st),
            Path::new("/run/ferraid/s"),
            RenderStyle::PLAIN,
        );
        assert_eq!(outcome.code(), 2);
        assert!(text.contains("SLOT"), "expected SLOT column:\n{text}");
        assert!(text.contains("parity-P"), "expected parity-P role:\n{text}");
        assert!(text.contains("WARNINGS (exit code 2)"), "got:\n{text}");
    }

    #[test]
    fn action_plan_and_mounted_refusal_render_cleanly() {
        let plan = ActionPlan {
            summary: "add 1 data disk to stopped pool 'backup'".into(),
            config_seqno: 9,
            target_fingerprint: "7a9f2c11aabbccddeeff001122334455".into(),
            impacts: vec![
                PlanImpact::FullParityResync { bytes: 4 << 30 },
                PlanImpact::SingleConfigCopyWarning { parity_count: 2 },
            ],
            required_confirmations: ConfirmFlags {
                adopt: true,
                force: false,
                confirm_pool: None,
            },
        };
        let txt = format_action_plan(&plan, RenderStyle::PLAIN);
        assert!(txt.contains("PLAN  add 1 data disk"));
        assert!(txt.contains("seqno 9, fp 7a9f2c11aabb..."));
        assert!(txt.contains("FullParityResync"));
        assert!(txt.contains("host-only pool with P=2"));
        assert!(txt.contains("--keep-existing-data"));

        let ref_txt = format_mounted_vdevs_refusal(
            "tank",
            &[(
                "d0".into(),
                vec![VdevMount {
                    mountpoint: "/mnt/d0".into(),
                    fstype: "xfs".into(),
                    read_only: false,
                    source: "/dev/ublkb0".into(),
                }],
            )],
            RenderStyle::PLAIN,
        );
        assert!(ref_txt.contains("has mounted volumes (exit 3)"));
        assert!(ref_txt.contains("/mnt/d0"));
        assert!(ref_txt.contains("--force"));
    }

    #[test]
    fn render_offline_pool_displays_foreign_hint_epochs_and_warning() {
        use ferraid_core::meta::{DEFAULT_IO_ALIGN, PoolGuid, PoolName};
        let meta = ArrayMeta {
            format_version: ARRAY_META_FORMAT_VERSION,
            config_placement: ConfigPlacement::All,
            array_guid: PoolGuid::try_from(Guid([0xAA; 16])).unwrap(),
            array_name: PoolName::new("nomad").unwrap(),
            granule_size: 4096,
            region_size: 65536,
            io_align: DEFAULT_IO_ALIGN,
            expected_host_replicas: 0,
            members: vec![
                MemberMeta::new_data(
                    ferraid_core::meta::PayloadPartUuid::try_from(Guid([1; 16])).unwrap(),
                    ferraid_core::parity::DataSlot::new(0).unwrap(),
                    MemberState::Ok,
                    1 << 20,
                    Some(ferraid_core::meta::MetaPartUuid::try_from(Guid([11; 16])).unwrap()),
                ),
                MemberMeta::new_parity(
                    ferraid_core::meta::PayloadPartUuid::try_from(Guid([2; 16])).unwrap(),
                    ferraid_core::parity::ParityKind::P,
                    MemberState::Ok,
                    1 << 20,
                    3,
                    Some(ferraid_core::meta::MetaPartUuid::try_from(Guid([22; 16])).unwrap()),
                    None,
                ),
            ],
            lineage: Vec::new(),
        };
        let mut paths = BTreeMap::new();
        paths.insert(Guid([2; 16]), "/dev/sdb2".to_string());

        let text = format_offline_pool(&OfflinePoolView {
            array_guid: meta.array_guid.as_guid(),
            meta: &meta,
            seqno: 7,
            locality: PoolLocality::Foreign,
            daemon: "not running",
            config_redundancy_warning: Some("SingleConfigCopy: only 1 config copy"),
            member_paths: &paths,
            style: RenderStyle::PLAIN,
        });
        assert!(!text.contains('\x1b'), "plain must have zero ANSI escapes");
        assert!(text.contains("pool nomad (guid aaaaaaaaaaaa..., config seqno 7)"));
        assert!(text.contains("ferraid pool import nomad"));
        assert!(text.contains("parity-0 [parity] ok epoch=3"));

        let fancy = format_offline_pool(&OfflinePoolView {
            array_guid: meta.array_guid.as_guid(),
            meta: &meta,
            seqno: 7,
            locality: PoolLocality::Foreign,
            daemon: "not running",
            config_redundancy_warning: Some("SingleConfigCopy: only 1 config copy"),
            member_paths: &paths,
            style: RenderStyle::FANCY,
        });
        assert!(fancy.contains('\x1b'), "fancy must emit ANSI escapes");
        assert_eq!(strip_ansi(&fancy), text);
    }

    #[test]
    fn format_status_renders_cumulative_metrics_and_histograms() {
        use ferraid_proto::telemetry::{DevIoClassHist, DiskOsSnapshot, IoClass};

        let mut info = wrap_info(base_status());
        let mut d0_hist = DevIoClassHist::default();
        d0_hist.record_read_us(IoClass::Data, 2_000);
        let mut p0_hist = DevIoClassHist::default();
        p0_hist.record_write_us(IoClass::Parity, 4_000);
        info.disk_os = vec![
            DiskOsSnapshot {
                lat: d0_hist,
                last_error_age_ms: None,
            },
            DiskOsSnapshot {
                lat: p0_hist,
                last_error_age_ms: None,
            },
        ];
        info.vdevs[0].guest_lat.record_us(6_000);

        let d0_comb = d0_hist.dev_combined_hist();
        let p0_comb = p0_hist.dev_combined_hist();
        let array_dev_comb = d0_comb.merge(&p0_comb);
        let expected_d0 = format!(
            "{} / {}",
            opt_us_to_ms(d0_comb.p50_us(), RenderStyle::PLAIN),
            opt_us_to_ms(d0_comb.p99_us(), RenderStyle::PLAIN)
        );
        let expected_p0 = format!(
            "{} / {}",
            opt_us_to_ms(p0_comb.p50_us(), RenderStyle::PLAIN),
            opt_us_to_ms(p0_comb.p99_us(), RenderStyle::PLAIN)
        );
        let expected_array_dev = format!(
            "{} / {} ms   amp: 5.81x",
            opt_us_to_ms(array_dev_comb.p50_us(), RenderStyle::PLAIN),
            opt_us_to_ms(array_dev_comb.p99_us(), RenderStyle::PLAIN)
        );
        let expected_guest = format!(
            "{} / {} ms",
            opt_us_to_ms(info.vdevs[0].guest_lat.p50_us(), RenderStyle::PLAIN),
            opt_us_to_ms(info.vdevs[0].guest_lat.p99_us(), RenderStyle::PLAIN)
        );

        let (text, outcome) =
            format_status_styled(&info, Path::new("/run/ferraid/s"), RenderStyle::PLAIN);
        assert_eq!(outcome, StatusOutcome::Healthy);
        assert!(d0_comb.p50_us().is_some() && p0_comb.p50_us().is_some());
        assert!(info.vdevs[0].guest_lat.p50_us().is_some());
        assert!(
            text.contains("ARRAY IO (cumulative)"),
            "expected cumulative ARRAY IO header:\n{text}"
        );
        assert!(
            text.contains(&expected_array_dev),
            "expected array cumulative dev latency + amp ({expected_array_dev}):\n{text}"
        );
        assert!(
            text.contains(&expected_d0),
            "expected d0 cumulative latency ({expected_d0}):\n{text}"
        );
        assert!(
            text.contains(&expected_p0),
            "expected p0 cumulative latency ({expected_p0}):\n{text}"
        );
        assert!(
            text.contains(&expected_guest),
            "expected guest cumulative latency ({expected_guest}):\n{text}"
        );
    }

    #[test]
    fn format_watch_plain_line_covers_healthy_degraded_rates_and_empty_ticks() {
        use ferraid_core::array::ScrubReport;
        use ferraid_proto::status::{LiveJobSnapshot, WindowedRate};

        // 1. Empty idle sample on a healthy pool.
        let empty_totals = ArrayLiveTotals::default();
        let empty_line =
            format_watch_plain_line(1_700_000_000, ArrayState::Healthy, 0, &empty_totals, &[]);
        assert_eq!(
            empty_line,
            "ts=1700000000 state=healthy guest_rw_mib_s=0.0/0.0 phys_rw_mib_s=0.0/0.0 amp=- guest_p99_ms=- disk_p99_ms=- dirty=0 job=idle eta=-"
        );
        assert!(!empty_line.contains('\x1b'));

        // 2. Active I/O on a healthy pool with active scrub + ETA.
        let active_totals = ArrayLiveTotals {
            guest_read_iops: 320,
            guest_write_iops: 140,
            guest_read_bps: 26 << 20,
            guest_write_bps: 12 << 20,
            dev_read_iops: 400,
            dev_write_iops: 280,
            dev_read_bps: 52 << 20,
            dev_write_bps: 24 << 20,
            intent_writes_per_sec: 16,
            intent_bps: 64 << 10,
            write_amp_x100: Some(200),
            guest_p50_us: Some(600),
            guest_p99_us: Some(2_500),
            dev_p50_us: Some(400),
            dev_p99_us: Some(1_200),
        };
        let scrub_ops = vec![OpProgress {
            snapshot: LiveJobSnapshot::Scrub(ScrubReport {
                progress: Progress {
                    kind: OpKind::Scrub,
                    unit: OpUnit::Granules,
                    cursor: 5,
                    total: 10,
                    done: false,
                },
                clean: 5,
                repaired_parity: 0,
                repairs: Default::default(),
                aborted: false,
            }),
            elapsed_ms: 4_000,
            rate: WindowedRate {
                bytes_per_sec: 8 << 20,
                eta_ms: Some(4_200),
            },
            paused: false,
            cancellable: true,
        }];
        let healthy_line = format_watch_plain_line(
            1_700_000_005,
            ArrayState::Healthy,
            7,
            &active_totals,
            &scrub_ops,
        );
        assert_eq!(
            healthy_line,
            "ts=1700000005 state=healthy guest_rw_mib_s=26.0/12.0 phys_rw_mib_s=52.0/24.0 amp=2.00x guest_p99_ms=2.5 disk_p99_ms=1.2 dirty=7 job=scrub:50% eta=4.2s"
        );

        // 3. Degraded array with rebuild op lacking ETA yet.
        let degraded_ops = vec![OpProgress {
            snapshot: LiveJobSnapshot::Rebuild(ferraid_core::array::RebuildReport {
                target: DiskRef::Data(0),
                progress: Progress {
                    kind: OpKind::Rebuild,
                    unit: OpUnit::Granules,
                    cursor: 3,
                    total: 10,
                    done: false,
                },
                read_errors: 0,
            }),
            elapsed_ms: 1_000,
            rate: WindowedRate {
                bytes_per_sec: 0,
                eta_ms: None,
            },
            paused: false,
            cancellable: true,
        }];
        let degraded_line = format_watch_plain_line(
            1_700_000_010,
            ArrayState::Degraded,
            12,
            &active_totals,
            &degraded_ops,
        );
        assert_eq!(
            degraded_line,
            "ts=1700000010 state=degraded guest_rw_mib_s=26.0/12.0 phys_rw_mib_s=52.0/24.0 amp=2.00x guest_p99_ms=2.5 disk_p99_ms=1.2 dirty=12 job=rebuild:30% eta=-"
        );
    }

    #[test]
    fn human_count_and_human_bytes_boundary_promotion() {
        assert_eq!(human_count(0), "0");
        assert_eq!(human_count(999), "999");
        assert_eq!(human_count(1_000), "1.0K");
        assert_eq!(human_count(999_949), "999.9K");
        assert_eq!(human_count(999_950), "1.0M");
        assert_eq!(human_count(999_999), "1.0M");
        assert_eq!(human_count(1_000_000), "1.0M");
        assert_eq!(human_count(999_999_999), "1.0G");

        assert_eq!(human_bytes(0), "0 B");
        assert_eq!(human_bytes(1_023), "1023 B");
        assert_eq!(human_bytes(1_024), "1.0 KiB");
        assert_eq!(human_bytes(1_048_575), "1.0 MiB");
        assert_eq!(human_bytes(1_048_576), "1.0 MiB");
        assert_eq!(human_bytes(1_073_741_823), "1.0 GiB");
        assert_eq!(human_bytes(1_073_741_824), "1.0 GiB");
    }

    #[test]
    fn event_age_preserves_sub_second_precision() {
        let ev = ArrayEvent {
            seq: 1,
            boot_id: 9,
            timestamp_unix_ms: 1_700_000_001_000,
            uptime_ms: 1_580,
            severity: Severity::Info,
            kind: EventKind::JobStarted { op: OpKind::Scrub },
        };
        let line = format_event_line(&ev, Some(2_000), RenderStyle::PLAIN);
        assert!(line.contains("420ms ago"), "expected 420ms ago in:\n{line}");
        assert!(line.is_ascii(), "plain event line must be ASCII:\n{line}");

        let older = format_event_line(&ev, Some(3_580), RenderStyle::PLAIN);
        assert!(older.contains("2.0s ago"), "expected 2.0s ago in:\n{older}");
    }

    #[test]
    fn format_pool_box_aborted_verify_and_plain_fancy_header_parity() {
        let mut st = base_status();
        st.warnings
            .push(ferraid_proto::status::PoolWarning::UserRecoveryUnavailable);
        st.recent_jobs.push(CompletedJob {
            outcome: JobOutcome::Verify {
                report: ferraid_core::array::VerifyReport {
                    progress: Progress {
                        kind: OpKind::Verify,
                        unit: OpUnit::Granules,
                        cursor: 5,
                        total: 10,
                        done: false,
                    },
                    clean_granules: 5,
                    mismatched_granules: 0,
                    mismatches: Default::default(),
                    aborted: true,
                },
            },
            terminal: ferraid_proto::status::JobTerminalState::Cancelled,
            duration_ms: 1_200,
            finished_at_unix_ms: 0,
        });
        st.recent_jobs.push(CompletedJob {
            outcome: JobOutcome::IdleClear { cleared_regions: 0 },
            terminal: ferraid_proto::status::JobTerminalState::Interrupted,
            duration_ms: 250,
            finished_at_unix_ms: 0,
        });

        let info = wrap_info(st);
        let sock = Path::new("/run/ferraid/pools/8f8f/mon.sock");
        let (plain, _) = format_status_styled(&info, sock, RenderStyle::PLAIN);
        let (fancy, _) = format_status_styled(&info, sock, RenderStyle::FANCY);
        assert!(plain.is_ascii(), "plain status must be ASCII:\n{plain}");
        assert!(
            plain.contains("verified: [WARN] cancelled (1.2s)"),
            "aborted verify must not print ok:\n{plain}"
        );
        assert!(
            plain.contains("idle-clear: [WARN] interrupted (250ms)"),
            "interrupted idle-clear must not print ok:\n{plain}"
        );
        assert!(
            plain.contains("[WARN] healthy (warnings)"),
            "plain box header must match fancy state_badge/state_text:\n{plain}"
        );
        assert!(
            strip_ansi(&fancy).contains("healthy (warnings)"),
            "fancy box header must match:\n{}",
            strip_ansi(&fancy)
        );
    }

    #[test]
    fn plain_status_is_strictly_ascii_with_full_content() {
        let mut st = base_status();
        st.read_only = true;
        st.members[0].metrics.last_error = Some(ferraid_core::disk::metrics::CoreDiskError {
            op: ferraid_core::disk::metrics::IoOpKind::Read,
            offset: 4096,
            errno: Some(5),
            class: ferraid_core::disk::metrics::DevErrorClass::Transient,
        });
        st.members[0].metrics.read_errors = 1;
        st.warnings
            .push(ferraid_proto::status::PoolWarning::SingleConfigCopy { parity_count: 1 });
        st.intent_degraded_members = vec!["parity-0".into()];
        st.ops = vec![OpProgress {
            snapshot: ferraid_proto::status::LiveJobSnapshot::Scrub(
                ferraid_core::array::ScrubReport {
                    progress: Progress {
                        kind: OpKind::Scrub,
                        unit: OpUnit::Granules,
                        cursor: 2,
                        total: 10,
                        done: false,
                    },
                    clean: 2,
                    repaired_parity: 0,
                    repairs: Default::default(),
                    aborted: false,
                },
            ),
            elapsed_ms: 1_500,
            rate: ferraid_proto::telemetry::WindowedRate {
                bytes_per_sec: 4 << 20,
                eta_ms: Some(5_000),
            },
            paused: false,
            cancellable: true,
        }];
        st.recent_jobs = vec![CompletedJob {
            outcome: JobOutcome::Scrub {
                report: ferraid_core::array::ScrubReport {
                    progress: Progress {
                        kind: OpKind::Scrub,
                        unit: OpUnit::Granules,
                        cursor: 10,
                        total: 10,
                        done: true,
                    },
                    clean: 9,
                    repaired_parity: 1,
                    repairs: ferraid_core::array::BoundedSample {
                        items: vec![3],
                        dropped: 2,
                    },
                    aborted: false,
                },
            },
            terminal: ferraid_proto::status::JobTerminalState::Succeeded,
            duration_ms: 3_400,
            finished_at_unix_ms: 0,
        }];
        let mut info = wrap_info(st);
        info.uptime_ms = 2_420;
        info.recent_events = vec![ArrayEvent {
            seq: 1,
            boot_id: 1,
            timestamp_unix_ms: 1_700_000_002_000,
            uptime_ms: 2_000,
            severity: Severity::Warn,
            kind: EventKind::DiskFailed {
                disk: "data-0".into(),
                reason: FailureReason::IoError,
                error: Some("EIO on /dev/disk/by-id/very-long-device-path".into()),
            },
        }];

        let (plain, _) = format_status_styled(
            &info,
            Path::new("/run/ferraid/pools/8f8f8f8f8f8f8f8f/mon.sock"),
            RenderStyle::PLAIN,
        );
        let non_ascii: Vec<(usize, char)> = plain
            .char_indices()
            .filter(|(_, c)| !c.is_ascii())
            .collect();
        assert!(
            non_ascii.is_empty(),
            "plain status must be strictly ASCII, found {non_ascii:?}:\n{plain}"
        );
        assert!(
            plain.contains("last error read @ 4.0 KiB"),
            "expected Display IoOpKind without Debug leak:\n{plain}"
        );
        assert!(
            plain.contains("420ms ago"),
            "expected sub-second age:\n{plain}"
        );
    }
}
