//! Operator-facing rendering: semantic 16-color ANSI styling with strict
//! `NO_COLOR` / `--color=never` / `--plain` / non-TTY ASCII fallback, modern
//! one-shot `status` view, multi-pool `POOLS` table, `ActionPlan` preview,
//! busy-mount refusal table, event lines, and `--watch --plain` single-line
//! metrics stream.

use std::fmt::Write as _;
use std::path::Path;
use std::time::Instant;

use ferraid_core::array::{DiskHealth, OpKind, OpUnit, Progress, ScrubReport};
use ferraid_core::meta::{ArrayMeta, Guid, MemberRole, MemberState, MetadataMode, ParityScheme};
use ferraid_proto::rpc::{
    ActionPlan, ArrayEvent, EventKind, FailureReason, PlanImpact, Severity, StatusInfo, VdevMount,
};
use ferraid_proto::status::{
    ArrayState, ArrayStatus, CompletedJob, JobOutcome, MetadataStatus, OpProgress, PoolWarning,
};
use ferraid_proto::telemetry::{ArrayLiveTotals, DiskLiveRates, LatencyHist, RateWindow};

use ferraid_datapath::disk::discovery::PoolLocality;
use serde::Serialize;

// ---- Color & ASCII fallback discipline -------------------------------------

/// CLI `--color` setting.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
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
    // Safety: fd 1 is always valid for the life of the process.
    unsafe { libc::isatty(1) == 1 }
}

/// Count visible characters ignoring ANSI CSI SGR escape sequences (`\x1b[...m`).
pub fn visible_len(s: &str) -> usize {
    let mut chars = s.chars().peekable();
    let mut n = 0usize;
    while let Some(c) = chars.next() {
        if c == '\x1b' && chars.peek() == Some(&'[') {
            chars.next();
            for esc in chars.by_ref() {
                if ('@'..='~').contains(&esc) {
                    break;
                }
            }
        } else {
            n += 1;
        }
    }
    n
}

/// Strip ANSI CSI escape sequences from a string (useful in tests & piping).
pub fn strip_ansi(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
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
            out.push(c);
        }
    }
    out
}

// ---- Enum display helpers --------------------------------------------------

pub fn metadata_mode_str(mode: MetadataMode) -> &'static str {
    match mode {
        MetadataMode::Gpt => "gpt",
        MetadataMode::External => "external",
    }
}

pub fn parity_scheme_str(scheme: ParityScheme) -> &'static str {
    match scheme {
        ParityScheme::Native => "native",
        ParityScheme::NonraidPq => "nonraid-pq",
    }
}

pub fn scheme_with_parity(scheme: ParityScheme, parity_count: usize) -> &'static str {
    match scheme {
        ParityScheme::Native if parity_count >= 2 => "native-rs",
        ParityScheme::Native => "native-xor",
        ParityScheme::NonraidPq => "nonraid-pq GF(2^8)",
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

// ---- Humanized units -------------------------------------------------------

/// `1536 → "1.5 KiB"`; whole bytes below 1 KiB.
pub fn human_bytes(b: u64) -> String {
    const UNITS: [&str; 6] = ["B", "KiB", "MiB", "GiB", "TiB", "PiB"];
    let mut v = b as f64;
    let mut u = 0;
    while v >= 1024.0 && u < UNITS.len() - 1 {
        v /= 1024.0;
        u += 1;
    }
    if u == 0 {
        format!("{b} B")
    } else {
        format!("{v:.1} {}", UNITS[u])
    }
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
pub fn human_count(n: u64) -> String {
    const UNITS: [&str; 4] = ["K", "M", "G", "T"];
    if n < 1000 {
        return n.to_string();
    }
    let mut v = n as f64;
    let mut u = 0;
    while v >= 1000.0 && u < UNITS.len() {
        v /= 1000.0;
        u += 1;
    }
    format!("{v:.1}{}", UNITS[u - 1])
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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StatusOutcome {
    Healthy,
    NeedsAttention,
}

impl StatusOutcome {
    pub fn code(self) -> u8 {
        match self {
            StatusOutcome::Healthy => 0,
            StatusOutcome::NeedsAttention => 2,
        }
    }
}

/// Whether an [`ArrayStatus`] warrants exit code `2`:
/// non-healthy state, any config-`failed` member, accumulated IO errors
/// (`read_errors + write_errors + intent_errors > 0`), `intent_degraded`,
/// any active [`PoolWarning`], or any attention-worthy most-recent completed
/// job per `OpKind` (recorded error, verify mismatches, or unrecoverable
/// recovery granules).
pub fn needs_attention(st: &ArrayStatus) -> bool {
    st.state != ArrayState::Healthy
        || st.intent_degraded
        || !st.intent_degraded_members.is_empty()
        || !st.warnings.is_empty()
        || st.members.iter().any(|m| m.state == MemberState::Failed)
        || st.stats.read_errors + st.stats.write_errors + st.stats.intent_errors > 0
        || [
            OpKind::Rebuild,
            OpKind::Scrub,
            OpKind::Verify,
            OpKind::Recovery,
            OpKind::IdleClear,
        ]
        .into_iter()
        .any(|kind| {
            st.last_job(kind)
                .is_some_and(CompletedJob::is_attention_worthy)
        })
}

/// Shared exit-code classification honored identically in human and `--json`
/// `status` modes.
pub fn status_outcome(st: &ArrayStatus) -> StatusOutcome {
    if needs_attention(st) {
        StatusOutcome::NeedsAttention
    } else {
        StatusOutcome::Healthy
    }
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
                format!("stop phase: {phase:?}")
            } else {
                format!("stop phase {phase:?}: {detail}")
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
    let scheme_label = scheme_with_parity(st.parity_scheme, parity_cnt);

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
    let title_right = format!(
        "{scheme_label} {data_cnt}D+{parity_cnt}P · up {} · seqno {}",
        human_duration_ms(info.uptime_secs.saturating_mul(1000)),
        st.config_seqno
    );

    let meta_desc = match &st.metadata {
        MetadataStatus::Gpt { copies, intent_dir } => match intent_dir {
            Some(dir) => format!("gpt ({copies} copies, intent: {dir})"),
            None => format!("gpt ({copies} copies)"),
        },
        MetadataStatus::External {
            meta_dir,
            config_copies,
            ..
        } => {
            format!("external ({meta_dir}, {config_copies} config copy/copies)")
        }
    };

    let dirty_bytes = st.dirty_regions.saturating_mul(st.region_size);
    let intent_note = if st.intent_degraded {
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
        Some(c) if c.error.is_some() => format!(
            "{} err ({})",
            style.badge_fail(),
            c.error.as_deref().unwrap_or("")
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
        Some(v) if v.error.is_some() => format!("  verified: {} err", style.badge_fail()),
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
        let _ = writeln!(
            out,
            "POOL {}  {} {}{ro_tag}  |  {title_right}",
            st.array_name,
            if st.state == ArrayState::Healthy && st.warnings.is_empty() {
                "[OK]"
            } else if st.state == ArrayState::Degraded || !st.warnings.is_empty() {
                "[WARN]"
            } else {
                "[RUN]"
            },
            st.state.name()
        );
        let _ = writeln!(
            out,
            "  guid: {}  {line1}",
            crate::cli::guid_short(&st.array_guid.to_hex())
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

fn write_scrub_repairs(out: &mut String, indent: &str, report: &ScrubReport) {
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

pub(crate) fn print_scrub_repairs(indent: &str, report: &ScrubReport) {
    let mut out = String::new();
    write_scrub_repairs(&mut out, indent, report);
    print!("{out}");
}

fn write_completed_job(
    out: &mut String,
    prefix: &str,
    job: &CompletedJob,
    granule_size: u64,
    style: RenderStyle,
) {
    let dur = human_duration_ms(job.duration_ms);
    let badge = if job.error.is_some() {
        style.badge_fail()
    } else if job.is_attention_worthy() || job.is_aborted() {
        style.badge_warn()
    } else {
        style.badge_ok()
    };
    match &job.outcome {
        JobOutcome::Recovery { report } => {
            if let Some(e) = &job.error {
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
            if let Some(e) = &job.error {
                let _ = writeln!(
                    out,
                    "{prefix}{badge} scrub     FAILED after {dur} ({} of {} granules checked): {e}",
                    p.cursor, p.total
                );
            } else {
                let aborted = if report.aborted { " (aborted)" } else { "" };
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
            if let Some(e) = &job.error {
                let _ = writeln!(
                    out,
                    "{prefix}{badge} verify    FAILED after {dur} ({} of {} granules checked): {e}",
                    p.cursor, p.total
                );
            } else {
                let aborted = if report.aborted { " (aborted)" } else { "" };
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
            if let Some(e) = &job.error {
                let _ = writeln!(
                    out,
                    "{prefix}{badge} rebuild   {disk} onto {dev_path} -- FAILED after {dur} ({} of {} granules): {e}",
                    p.cursor, p.total
                );
                let _ = writeln!(out, "{prefix}          re-run replace with a fresh device");
            } else {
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
        JobOutcome::IdleClear { .. } => {
            if let Some(e) = &job.error {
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
            match w {
                PoolWarning::SingleConfigCopy { parity_count } => {
                    let _ = writeln!(
                        out,
                        "  {} single config copy: external metadata with P={parity_count} parity has only 1 config.json copy",
                        style.badge_warn()
                    );
                    let _ = writeln!(
                        out,
                        "    hint: configure backup mirror paths via --config-backup"
                    );
                }
                PoolWarning::IntentDegraded { disk, detail } => {
                    let _ = writeln!(
                        out,
                        "  {} intent degraded on {disk}: {detail}",
                        style.badge_warn()
                    );
                }
                PoolWarning::ConfigMirrorDegraded { detail } => {
                    let _ = writeln!(
                        out,
                        "  {} config mirror degraded: {detail}",
                        style.badge_warn()
                    );
                }
                PoolWarning::UnverifiedNonraidPool => {
                    let _ = writeln!(
                        out,
                        "  {} unverified nonraid pool '{}': R/W mount disabled until parity verification support is available",
                        style.badge_warn(),
                        st.array_name
                    );
                }
                PoolWarning::UserRecoveryUnavailable => {
                    let _ = writeln!(
                        out,
                        "  {} UBLK_F_USER_RECOVERY unavailable on this kernel; worker crashes will drop mounted vdevs",
                        style.badge_warn()
                    );
                }
            }
        }
    }

    // 3. ARRAY IO (1s live)
    let t = &info.array_totals;
    let _ = writeln!(out);
    let _ = writeln!(out, "{}", style.bold("ARRAY IO (1s live)"));
    let _ = writeln!(
        out,
        "  guest     {:>5} R / {:>4} W IOPS   {:>6} R / {:>5} W MiB/s   lat p50/p99: {} / {} ms",
        t.guest_read_iops,
        t.guest_write_iops,
        bps_to_mib_str(t.guest_read_bps),
        bps_to_mib_str(t.guest_write_bps),
        opt_us_to_ms(t.guest_p50_us, style),
        opt_us_to_ms(t.guest_p99_us, style),
    );
    let amp_str = match t.write_amp_x100 {
        Some(x100) => format!("   amp: {:.2}x", x100 as f64 / 100.0),
        None => String::new(),
    };
    let _ = writeln!(
        out,
        "  physical  {:>5} R / {:>4} W IOPS   {:>6} R / {:>5} W MiB/s   lat p50/p99: {} / {} ms{amp_str}",
        t.dev_read_iops,
        t.dev_write_iops,
        bps_to_mib_str(t.dev_read_bps),
        bps_to_mib_str(t.dev_write_bps),
        opt_us_to_ms(t.dev_p50_us, style),
        opt_us_to_ms(t.dev_p99_us, style),
    );
    let _ = writeln!(
        out,
        "  intent    {:>5} W ops/s ({}/s)   errors: {} R / {} W / {} I",
        t.intent_writes_per_sec,
        human_bytes(t.intent_bps),
        st.stats.read_errors,
        st.stats.write_errors,
        st.stats.intent_errors,
    );

    // 4. DISKS table (with SLOT + OFFSET for NonraidPq)
    let _ = writeln!(out);
    let _ = writeln!(out, "{}", style.bold("DISKS"));
    let is_nonraid = st.parity_scheme == ParityScheme::NonraidPq;
    let mut disk_table = if is_nonraid {
        Table::styled(
            &[
                "SLOT",
                "NAME",
                "ROLE",
                "HEALTH",
                "OFFSET",
                "SIZE",
                "IOPS(R/W)",
                "BW(R/W MiB/s)",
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
                Align::Right,
                Align::Left,
            ],
            style,
            true,
        )
    } else {
        Table::styled(
            &[
                "NAME",
                "ROLE",
                "HEALTH",
                "SIZE",
                "IOPS(R/W)",
                "BW(R/W MiB/s)",
                "p50/p99(ms)",
                "INTENT",
                "ERRS",
                "DEVICE",
            ],
            &[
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
        )
    };

    let mut error_notes: Vec<String> = Vec::new();
    for (idx, m) in st.members.iter().enumerate() {
        let os_snap = info.disk_os.get(idx);
        let rates: DiskLiveRates = os_snap.map(|s| s.rates).unwrap_or_default();

        let role_label = if is_nonraid && m.role == MemberRole::Parity {
            match m.slot {
                Some(0) => "parity-P",
                Some(29) => "parity-Q",
                _ => "parity",
            }
        } else {
            crate::cli::role_str(m.role)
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
        let iops_col = format!("{:>3} / {:>3}", rates.read_iops, rates.write_iops);
        let bw_col = format!(
            "{} / {}",
            bps_to_mib_str(rates.read_bps),
            bps_to_mib_str(rates.write_bps)
        );
        let no_rate_lat = rates.read_p50_us.is_none()
            && rates.write_p50_us.is_none()
            && rates.read_p99_us.is_none()
            && rates.write_p99_us.is_none();
        let (p50, p99) = if no_rate_lat {
            let cum = os_snap.map(|os| os.lat.dev_read_hist().merge(&os.lat.dev_write_hist()));
            (
                cum.as_ref().and_then(LatencyHist::p50_us),
                cum.as_ref().and_then(LatencyHist::p99_us),
            )
        } else {
            (
                rates.read_p50_us.or(rates.write_p50_us),
                match (rates.read_p99_us, rates.write_p99_us) {
                    (Some(a), Some(b)) => Some(a.max(b)),
                    (a, b) => a.or(b),
                },
            )
        };
        let lat_col = format!(
            "{} / {}",
            opt_us_to_ms(p50, style),
            opt_us_to_ms(p99, style)
        );
        let intent_col = if m.role == MemberRole::Parity {
            if st.intent_degraded_members.contains(&m.name) {
                format!("{} err", style.badge_warn())
            } else {
                let iw = os_snap.map(|s| s.intent_writes_per_sec).unwrap_or(0);
                format!("{iw}/s")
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

        if is_nonraid {
            let slot_str = m
                .slot
                .map(|s| s.to_string())
                .unwrap_or_else(|| style.dash().to_string());
            let off_str = if m.io_offset == 0 {
                "0".to_string()
            } else {
                human_bytes(m.io_offset)
            };
            disk_table.row(vec![
                slot_str,
                m.name.clone(),
                role_label.to_string(),
                health,
                off_str,
                size_col,
                iops_col,
                bw_col,
                lat_col,
                intent_col,
                errs_col,
                device,
            ]);
        } else {
            disk_table.row(vec![
                m.name.clone(),
                role_label.to_string(),
                health,
                size_col,
                iops_col,
                bw_col,
                lat_col,
                intent_col,
                errs_col,
                device,
            ]);
        }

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
                "    {branch} {}: last error {:?} @ {} ({errno_s}{age})",
                m.name,
                err.op,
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
            let no_guest_rate_lat = v.guest_rates.read_p50_us.is_none()
                && v.guest_rates.write_p50_us.is_none()
                && v.guest_rates.read_p99_us.is_none()
                && v.guest_rates.write_p99_us.is_none();
            let (gp50, gp99) = if no_guest_rate_lat {
                (v.guest_lat.p50_us(), v.guest_lat.p99_us())
            } else {
                (
                    v.guest_rates.read_p50_us.or(v.guest_rates.write_p50_us),
                    match (v.guest_rates.read_p99_us, v.guest_rates.write_p99_us) {
                        (Some(a), Some(b)) => Some(a.max(b)),
                        (a, b) => a.or(b),
                    },
                )
            };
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
                    v.name.clone(),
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
                            v.name.clone()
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
        .filter(|j| !matches!(j.outcome, JobOutcome::IdleClear { .. }) || j.error.is_some())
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
        let now_ms = info.uptime_secs.saturating_mul(1000);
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
    pub metadata_mode: String,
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
            r.metadata_mode.clone(),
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
                        "    {} SingleConfigCopyWarning: external pool with P={parity_count} has only 1 config copy",
                        style.amber(bullet)
                    );
                }
                PlanImpact::OneWayConversion { from, to } => {
                    let _ = writeln!(
                        out,
                        "    {} OneWayConversion: {} -> {} (irreversible)",
                        style.red(bullet),
                        parity_scheme_str(*from),
                        parity_scheme_str(*to)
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
        crate::cli::guid_short(&view.array_guid.to_hex()),
        view.seqno
    );
    let locality_str = match view.locality {
        PoolLocality::Foreign => style.amber(pool_locality_str(view.locality)),
        PoolLocality::Local => pool_locality_str(view.locality).to_string(),
    };
    let _ = writeln!(
        out,
        "  mode: {}   scheme: {}   locality: {}",
        metadata_mode_str(meta.metadata_mode),
        parity_scheme_str(meta.parity_scheme),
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
        let found = view.member_paths.get(&m.guid).cloned().unwrap_or_else(|| {
            if meta.metadata_mode == MetadataMode::Gpt {
                "(device not found)".to_string()
            } else {
                "(external identity)".to_string()
            }
        });
        let state_str = match m.state {
            MemberState::Ok => style.green(crate::cli::state_str(m.state)),
            MemberState::Failed => style.red(crate::cli::state_str(m.state)),
        };
        let epoch_tag = if m.role == MemberRole::Parity {
            format!(" epoch={}", m.parity_epoch)
        } else {
            String::new()
        };
        let _ = writeln!(
            out,
            "  {} [{}] {}{epoch_tag} guid {}  {}",
            m.name,
            crate::cli::role_str(m.role),
            state_str,
            crate::cli::guid_short(&m.guid.to_hex()),
            style.dim(&found),
        );
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use ferraid_core::array::ArrayStats;
    use ferraid_core::disk::DiskMetrics;
    use ferraid_core::disk_ref::DiskRef;
    use ferraid_core::meta::{ARRAY_META_FORMAT_VERSION, MemberMeta};
    use ferraid_proto::rpc::{ArrayLiveTotals, ConfirmFlags, MemberStatus, VdevStatus};
    use ferraid_proto::telemetry::LatencyHist;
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
        ArrayStatus {
            array_name: "tank".into(),
            array_guid: Guid([0x8f; 32]),
            config_seqno: 17,
            state: ArrayState::Healthy,
            stats: ArrayStats::default(),
            dirty_regions: 0,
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
                    metrics: DiskMetrics::default(),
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
            ops: Vec::new(),
            recent_jobs: Vec::new(),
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
        }
    }

    fn wrap_info(status: ArrayStatus) -> StatusInfo {
        StatusInfo {
            version: "0.1.0".into(),
            pid: 4120,
            boot_id: 1,
            uptime_secs: 42,
            uptime_ms: 42_000,
            status,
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
            disk_os: Vec::new(),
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
                guest_read_lat: LatencyHist::default(),
                guest_write_lat: LatencyHist::default(),
                guest_rates: DiskLiveRates::default(),
            }],
            recent_events: Vec::new(),
        }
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
        assert!(plain.contains("ARRAY IO (1s live)"), "got:\n{plain}");
        assert!(plain.contains("amp: 5.81x"), "got:\n{plain}");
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
        let ok = base_status();
        assert_eq!(status_outcome(&ok).code(), 0);

        let mut with_warn = base_status();
        with_warn
            .warnings
            .push(PoolWarning::SingleConfigCopy { parity_count: 2 });
        assert_eq!(status_outcome(&with_warn).code(), 2);

        let mut with_unverified = base_status();
        with_unverified
            .warnings
            .push(PoolWarning::UnverifiedNonraidPool);
        assert_eq!(status_outcome(&with_unverified).code(), 2);

        let mut with_mirror_deg = base_status();
        with_mirror_deg
            .warnings
            .push(PoolWarning::ConfigMirrorDegraded {
                detail: "/mnt/usb/config.json: timed out".into(),
            });
        let (mirror_txt, mirror_out) = format_status_styled(
            &wrap_info(with_mirror_deg),
            Path::new("/run/ferraid/s"),
            RenderStyle::PLAIN,
        );
        assert_eq!(mirror_out.code(), 2);
        assert!(
            mirror_txt.contains("config mirror degraded: /mnt/usb/config.json: timed out"),
            "got:\n{mirror_txt}"
        );

        let mut with_idle_err = base_status();
        with_idle_err.recent_jobs.push(CompletedJob {
            outcome: JobOutcome::IdleClear { cleared_regions: 0 },
            duration_ms: 12,
            finished_at_unix_ms: 0,
            error: Some("transient write error".into()),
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
            duration_ms: 5,
            finished_at_unix_ms: 0,
            error: None,
        });
        assert_eq!(status_outcome(&with_unrec).code(), 2);

        // A succeeded rebuild supersedes an earlier failed rebuild in `recent_jobs`,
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
                duration_ms: 50,
                finished_at_unix_ms: 200,
                error: None,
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
                duration_ms: 20,
                finished_at_unix_ms: 100,
                error: Some("rebuild cancelled".into()),
            },
        ];
        assert_eq!(status_outcome(&recovered_rebuild).code(), 0);
    }

    #[test]
    fn nonraid_status_renders_slot_offset_and_warnings() {
        let mut st = base_status();
        st.metadata_mode = MetadataMode::External;
        st.parity_scheme = ParityScheme::NonraidPq;
        st.members[0].slot = Some(1);
        st.members[1].slot = Some(0);
        st.warnings
            .push(PoolWarning::SingleConfigCopy { parity_count: 2 });
        st.warnings.push(PoolWarning::IntentDegraded {
            disk: "p0".into(),
            detail: "EIO".into(),
        });
        st.intent_degraded = true;
        st.intent_degraded_members = vec!["p0".into()];

        let (text, outcome) = format_status_styled(
            &wrap_info(st),
            Path::new("/run/ferraid/s"),
            RenderStyle::PLAIN,
        );
        assert_eq!(outcome.code(), 2);
        assert!(text.contains("SLOT"), "expected SLOT column:\n{text}");
        assert!(text.contains("OFFSET"), "expected OFFSET column:\n{text}");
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
        assert!(txt.contains("external pool with P=2"));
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
        let meta = ArrayMeta {
            format_version: ARRAY_META_FORMAT_VERSION,
            metadata_mode: MetadataMode::Gpt,
            parity_scheme: ParityScheme::Native,
            array_guid: Guid([0xAA; 32]),
            array_name: "nomad".into(),
            granule_size: 4096,
            region_size: 65536,
            members: vec![
                MemberMeta {
                    guid: Guid([1; 32]),
                    name: "d0".into(),
                    role: MemberRole::Data,
                    state: MemberState::Ok,
                    usable_bytes: 1 << 20,
                    io_offset: 0,
                    slot: None,
                    parity_epoch: 0,
                    tail_geom: None,
                    identity: None,
                },
                MemberMeta {
                    guid: Guid([2; 32]),
                    name: "p0".into(),
                    role: MemberRole::Parity,
                    state: MemberState::Ok,
                    usable_bytes: 1 << 20,
                    io_offset: 0,
                    slot: None,
                    parity_epoch: 3,
                    tail_geom: None,
                    identity: None,
                },
            ],
            replacements: Vec::new(),
            lineage: Vec::new(),
        };
        let mut paths = BTreeMap::new();
        paths.insert(Guid([2; 32]), "/dev/sdb2".to_string());

        let text = format_offline_pool(&OfflinePoolView {
            array_guid: meta.array_guid,
            meta: &meta,
            seqno: 7,
            locality: PoolLocality::Foreign,
            daemon: "not running",
            config_redundancy_warning: Some("SingleConfigCopy: no backup mirror"),
            member_paths: &paths,
            style: RenderStyle::PLAIN,
        });
        assert!(!text.contains('\x1b'), "plain must have zero ANSI escapes");
        assert!(text.contains("pool nomad (guid aaaaaaaaaaaa…, config seqno 7)"));
        assert!(text.contains("ferraid pool import nomad"));
        assert!(text.contains("p0 [parity] ok epoch=3"));

        let fancy = format_offline_pool(&OfflinePoolView {
            array_guid: meta.array_guid,
            meta: &meta,
            seqno: 7,
            locality: PoolLocality::Foreign,
            daemon: "not running",
            config_redundancy_warning: Some("SingleConfigCopy: no backup mirror"),
            member_paths: &paths,
            style: RenderStyle::FANCY,
        });
        assert!(fancy.contains('\x1b'), "fancy must emit ANSI escapes");
        assert_eq!(strip_ansi(&fancy), text);
    }

    #[test]
    fn format_status_falls_back_to_cumulative_histograms_when_rates_are_empty() {
        use ferraid_proto::telemetry::{DevIoClassHist, DiskOsSnapshot, IoClass};

        let mut info = wrap_info(base_status());
        let mut d0_hist = DevIoClassHist::default();
        d0_hist.record_read_us(IoClass::Data, 2_000);
        let mut p0_hist = DevIoClassHist::default();
        p0_hist.record_write_us(IoClass::Parity, 4_000);
        info.disk_os = vec![
            DiskOsSnapshot {
                lat: d0_hist,
                ..Default::default()
            },
            DiskOsSnapshot {
                lat: p0_hist,
                ..Default::default()
            },
        ];
        info.vdevs[0].guest_lat.record_us(6_000);

        let d0_comb = d0_hist.dev_read_hist().merge(&d0_hist.dev_write_hist());
        let p0_comb = p0_hist.dev_read_hist().merge(&p0_hist.dev_write_hist());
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
}
