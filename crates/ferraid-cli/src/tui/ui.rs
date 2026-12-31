//! Pure `ratatui` widget rendering for the interactive `ferraid top`
//! dashboard.
//!
//! Exposes [`render_dashboard`] directly against `(area: Rect, buf: &mut Buffer)`
//! so `ratatui::backend::TestBackend` unit tests can inspect every widget
//! deterministically without a real TTY.

use ferraid_core::array::DiskHealth;
use ferraid_core::meta::{MemberRole, MemberState};
use ferraid_proto::rpc::Severity;
use ferraid_proto::status::{ArrayState, LiveJobSnapshot, MemberStatus};
use ferraid_proto::telemetry::LatencyHist;
use ratatui::Frame;
use ratatui::buffer::Buffer;
use ratatui::layout::{Constraint, Direction, Layout, Rect};
use ratatui::style::{Color, Modifier, Style};
use ratatui::symbols;
use ratatui::text::{Line, Span};
use ratatui::widgets::{
    Axis, BarChart, Block, Borders, Cell, Chart, Clear, Dataset, Gauge, GraphType, Paragraph, Row,
    Sparkline, Table, Widget, Wrap,
};

use crate::render::{
    RenderStyle, bps_to_mib_str, clamped_dirty_bytes, format_event_kind, format_write_amp,
    human_bytes, human_count, human_duration_ms, opt_us_to_ms, parity_coding_label,
};

use super::state::{
    AppState, MIN_TUI_HEIGHT, MIN_TUI_WIDTH, NoticeSeverity, PoolSession, op_is_pausable,
};

fn fg_style(use_color: bool, color: Color) -> Style {
    if use_color {
        Style::default().fg(color)
    } else {
        Style::default()
    }
}

fn banner_style(use_color: bool, bg: Color) -> Style {
    if use_color {
        Style::default()
            .fg(Color::Black)
            .bg(bg)
            .add_modifier(Modifier::BOLD)
    } else {
        Style::default().add_modifier(Modifier::REVERSED | Modifier::BOLD)
    }
}

/// Compute a centered rectangle inside `area` clamped safely for arbitrarily
/// small terminals (never panics even when `area.width < width` or `0`).
pub fn centered_clamped_rect(area: Rect, width: u16, height: u16) -> Rect {
    let w = width.min(area.width.saturating_sub(2));
    let h = height.min(area.height);
    let x = area.x + area.width.saturating_sub(w) / 2;
    let y = area.y + area.height.saturating_sub(h) / 2;
    Rect::new(x, y, w, h)
}

fn hist_bins(hist: &LatencyHist) -> [(&'static str, u64); 8] {
    // Group 24 log2-us buckets into 8 compact display bins:
    // 0..=5 (<64us), 6..=7 (<256us), 8..=9 (<1ms), 10 (<2ms), 11 (<4ms),
    // 12 (<8ms), 13 (<16ms), 14.. (>=16ms).
    [
        ("<64µs", hist.buckets[0..=5].iter().sum()),
        ("<256µs", hist.buckets[6..=7].iter().sum()),
        ("<1ms", hist.buckets[8..=9].iter().sum()),
        ("<2ms", hist.buckets[10]),
        ("<4ms", hist.buckets[11]),
        ("<8ms", hist.buckets[12]),
        ("<16ms", hist.buckets[13]),
        (">=16ms", hist.buckets[14..].iter().sum()),
    ]
}

fn render_sparkline_widget(
    values: &[u64],
    width: usize,
    style: Style,
    area: Rect,
    buf: &mut Buffer,
) {
    if area.is_empty() || width == 0 {
        return;
    }
    if values.is_empty() {
        let empty = vec![None::<u64>; width.min(area.width as usize)];
        Sparkline::default()
            .data(empty)
            .absent_value_symbol("─")
            .absent_value_style(style)
            .style(style)
            .render(area, buf);
        return;
    }
    let start = values.len().saturating_sub(width);
    Sparkline::default()
        .data(&values[start..])
        .style(style)
        .render(area, buf);
}

fn render_hist_barchart(hist: &LatencyHist, use_color: bool, area: Rect, buf: &mut Buffer) {
    if area.is_empty() {
        return;
    }
    let bins = hist_bins(hist);
    let peak = bins.iter().map(|&(_, v)| v).max().unwrap_or(0);
    if peak == 0 {
        Paragraph::new("(no samples recorded yet)").render(area, buf);
        return;
    }
    if area.width < 6 || area.height < 2 {
        return;
    }
    let (bar_style, val_style) = if use_color {
        (
            Style::default().fg(Color::Cyan),
            Style::default().fg(Color::Black).bg(Color::Cyan),
        )
    } else {
        (Style::default(), Style::default())
    };
    BarChart::default()
        .data(bins.as_slice())
        .bar_width(6)
        .bar_gap(1)
        .bar_style(bar_style)
        .value_style(val_style)
        .label_style(Style::default())
        .render(area, buf);
}

/// Round a throughput Y-axis ceiling up to calm, even steps (`10, 20, 50, 100,
/// 150, 200, 300, 500, 1000, ...`) so mid-tick labels stay whole integers.
fn nice_y_ceiling(raw: f64) -> f64 {
    if !raw.is_finite() || raw <= 10.0 {
        return 10.0;
    }
    const SMALL_STEPS: [f64; 3] = [20.0, 50.0, 100.0];
    for step in SMALL_STEPS {
        if raw <= step {
            return step;
        }
    }
    let exp = raw.log10().floor();
    let base = 10.0_f64.powf(exp);
    for mult in [1.0, 1.5, 2.0, 3.0, 5.0, 10.0] {
        let candidate = base * mult;
        if raw <= candidate {
            return candidate;
        }
    }
    base * 10.0
}

/// Compact byte formatter strictly bounded to `<= 5` chars (`1023B`, `1.3G`,
/// `107M`), promoting at `999.5` so `TOTAL(R/W)` never exceeds 11 chars.
fn compact_bytes(b: u64) -> String {
    const UNITS: [char; 6] = ['K', 'M', 'G', 'T', 'P', 'E'];
    if b < 1024 {
        return format!("{b}B");
    }
    let mut v = b as f64 / 1024.0;
    let mut u = 0usize;
    while v >= 999.5 && u + 1 < UNITS.len() {
        v /= 1024.0;
        u += 1;
    }
    if v < 9.95 {
        format!("{v:.1}{}", UNITS[u])
    } else {
        format!("{v:.0}{}", UNITS[u])
    }
}

/// Shared-scale split Read/Write horizontal meter (`ACT(R│W)`, always 11 chars:
/// 5 left Cyan `█` cells growing left + `│` + 5 right Yellow `▓` cells growing
/// right). Distinct glyphs preserve R/W separation under `--color never`.
fn render_split_rw_meter(
    read_bps: u64,
    write_bps: u64,
    scale_bps: u64,
    use_color: bool,
) -> Line<'static> {
    const HALF: usize = 5;
    let scale = scale_bps.max(1) as f64;

    let r_units = ((read_bps as f64 / scale).clamp(0.0, 1.0)) * HALF as f64;
    let r_full = (r_units.floor() as usize).min(HALF);
    let r_frac = r_units - r_full as f64;
    let r_partial = if read_bps == 0 || r_full >= HALF {
        None
    } else if r_full == 0 {
        Some(if r_frac >= 0.70 {
            '▓'
        } else if r_frac >= 0.35 {
            '▒'
        } else {
            '░'
        })
    } else if r_frac >= 0.75 {
        Some('▓')
    } else if r_frac >= 0.50 {
        Some('▒')
    } else if r_frac >= 0.25 {
        Some('░')
    } else {
        None
    };
    let r_used = r_full + usize::from(r_partial.is_some());
    let mut left = String::with_capacity(HALF * 3);
    for _ in 0..HALF.saturating_sub(r_used) {
        left.push(' ');
    }
    if let Some(ch) = r_partial {
        left.push(ch);
    }
    for _ in 0..r_full {
        left.push('█');
    }

    let w_units = ((write_bps as f64 / scale).clamp(0.0, 1.0)) * HALF as f64;
    let w_full = (w_units.floor() as usize).min(HALF);
    let w_frac = w_units - w_full as f64;
    let w_partial = if write_bps == 0 || w_full >= HALF {
        None
    } else if w_full == 0 {
        Some(if w_frac >= 0.50 { '▒' } else { '░' })
    } else if w_frac >= 0.60 {
        Some('▒')
    } else if w_frac >= 0.25 {
        Some('░')
    } else {
        None
    };
    let w_used = w_full + usize::from(w_partial.is_some());
    let mut right = String::with_capacity(HALF * 3);
    for _ in 0..w_full {
        right.push('▓');
    }
    if let Some(ch) = w_partial {
        right.push(ch);
    }
    for _ in 0..HALF.saturating_sub(w_used) {
        right.push(' ');
    }

    Line::from(vec![
        Span::styled(left, fg_style(use_color, Color::Cyan)),
        Span::styled("│", fg_style(use_color, Color::DarkGray)),
        Span::styled(right, fg_style(use_color, Color::Yellow)),
    ])
}

/// Max-pool downsample `values` into at most `max_width` buckets so sparklines
/// always represent the full selected time window without losing spikes.
fn downsample_max(values: &[u64], max_width: usize) -> Vec<u64> {
    if max_width == 0 || values.is_empty() {
        return Vec::new();
    }
    if values.len() <= max_width {
        return values.to_vec();
    }
    let n = values.len();
    (0..max_width)
        .map(|i| {
            let lo = i * n / max_width;
            let hi = ((i + 1) * n / max_width).max(lo + 1).min(n);
            values[lo..hi].iter().copied().max().unwrap_or(0)
        })
        .collect()
}

/// Entrypoint for live `Terminal::draw`.
pub fn draw(frame: &mut Frame<'_>, state: &AppState) {
    render_dashboard(state, frame.area(), frame.buffer_mut());
}

/// Pure dashboard renderer writing every widget into `buf` within `area`.
pub fn render_dashboard(state: &AppState, area: Rect, buf: &mut Buffer) {
    if area.width < MIN_TUI_WIDTH || area.height < MIN_TUI_HEIGHT {
        Paragraph::new("terminal too small for ferraid top").render(area, buf);
        return;
    }

    let Some(pool) = state.current_pool() else {
        Paragraph::new("no live ferraid pools discovered")
            .block(
                Block::default()
                    .borders(Borders::ALL)
                    .title(" ferraid top "),
            )
            .render(area, buf);
        return;
    };

    let has_reconnect = pool.reconnecting;
    let has_drill = state.drill_down_open;
    let top_height = if area.height >= 32 && !has_drill {
        11u16
    } else {
        9u16
    };
    let op_height = 4u16;
    let drill_height = if has_drill {
        if area.height >= 28 { 7u16 } else { 5u16 }
    } else {
        0u16
    };
    let banner_height = if has_reconnect { 1u16 } else { 0u16 };

    let mut constraints = vec![
        Constraint::Length(1),             // Top header strip
        Constraint::Length(banner_height), // Reconnecting banner (if active)
        Constraint::Length(top_height),    // Throughput chart + Live stats
        Constraint::Length(op_height),     // Active operation panel
        Constraint::Min(6),                // Interactive Disks table
    ];
    if has_drill {
        constraints.push(Constraint::Length(drill_height));
    }
    constraints.push(Constraint::Length(5)); // Live events
    constraints.push(Constraint::Length(1)); // Footer hotkeys + notice

    let chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints(constraints)
        .split(area);

    let mut idx = 0usize;
    render_header(state, pool, chunks[idx], buf);
    idx += 1;

    if has_reconnect {
        render_reconnect_banner(state, pool, chunks[idx], buf);
    }
    idx += 1;

    render_top_metrics(state, pool, chunks[idx], buf);
    idx += 1;

    render_active_op(state, pool, chunks[idx], buf);
    idx += 1;

    render_disks_table(state, pool, chunks[idx], buf);
    idx += 1;

    if has_drill {
        render_drill_down(state, pool, chunks[idx], buf);
        idx += 1;
    }

    render_events_panel(state, pool, chunks[idx], buf);
    idx += 1;

    render_footer(state, pool, chunks[idx], buf);

    if let Some(ref modal) = state.modal {
        render_confirm_modal(state.use_color, &modal.prompt_text(), area, buf);
    }
}

fn render_header(state: &AppState, pool: &PoolSession, area: Rect, buf: &mut Buffer) {
    let uc = state.use_color;
    let line = if let Some(ref snap) = pool.snapshot {
        let st = &snap.status;
        let data_cnt = st
            .members
            .iter()
            .filter(|m| m.role == MemberRole::Data)
            .count();
        let parity_cnt = st.members.len().saturating_sub(data_cnt);
        let scheme = parity_coding_label(parity_cnt);
        let has_failed_member = st
            .members
            .iter()
            .any(|m| matches!(m.health, DiskHealth::Failed | DiskHealth::Absent));
        let (state_color, badge, state_label) = match st.state {
            ArrayState::Healthy if st.needs_attention() => {
                (Color::Yellow, "▲", "healthy (warnings)")
            }
            ArrayState::Healthy => (Color::Green, "●", "healthy"),
            ArrayState::Degraded => (Color::Yellow, "▲", "degraded"),
            ArrayState::Rebuilding if has_failed_member => {
                (Color::Cyan, "↻", "rebuilding (degraded)")
            }
            ArrayState::Rebuilding => (Color::Cyan, "↻", "rebuilding"),
            ArrayState::Resyncing => (Color::Cyan, "↻", "resyncing"),
        };
        let pool_switch = if state.pools.len() > 1 {
            format!(" ({}/{})", state.active_pool + 1, state.pools.len())
        } else {
            String::new()
        };
        let mut spans = vec![
            Span::styled(" ferraid top ", banner_style(uc, Color::Cyan)),
            Span::raw(" POOL: "),
            Span::styled(
                format!(
                    "{} ({}){pool_switch}",
                    st.array_name,
                    st.array_guid.short_hex()
                ),
                Style::default().add_modifier(Modifier::BOLD),
            ),
            Span::raw(" ["),
            Span::styled(
                format!("{badge} {state_label}"),
                fg_style(uc, state_color).add_modifier(Modifier::BOLD),
            ),
            Span::raw("]"),
        ];
        if st.read_only {
            spans.push(Span::styled(
                " [READ-ONLY]",
                fg_style(uc, Color::Yellow).add_modifier(Modifier::BOLD),
            ));
        }
        spans.push(Span::raw(format!(
            " {scheme} {data_cnt}D+{parity_cnt}P · seqno {} · dirty {} ({}) · {}ms",
            st.config_seqno,
            st.dirty_regions,
            human_bytes(clamped_dirty_bytes(
                st.dirty_regions,
                st.region_size,
                st.parity_cover
            )),
            state.interval_ms
        )));
        Line::from(spans)
    } else {
        Line::from(vec![
            Span::styled(" ferraid top ", banner_style(uc, Color::Cyan)),
            Span::raw(format!(
                " POOL: {} ({}) (connecting...)",
                pool.pool_name,
                pool.pool_guid.short_hex()
            )),
        ])
    };
    Paragraph::new(line).render(area, buf);
}

fn render_reconnect_banner(state: &AppState, pool: &PoolSession, area: Rect, buf: &mut Buffer) {
    let msg = format!(
        " ▲ reconnecting to worker for pool '{}' (preserving {} samples)...",
        pool.pool_name,
        pool.samples.len()
    );
    Paragraph::new(Span::styled(
        msg,
        banner_style(state.use_color, Color::Yellow),
    ))
    .render(area, buf);
}

fn render_top_metrics(state: &AppState, pool: &PoolSession, area: Rect, buf: &mut Buffer) {
    let cols = Layout::default()
        .direction(Direction::Horizontal)
        .constraints([Constraint::Percentage(55), Constraint::Percentage(45)])
        .split(area);

    // Left: Throughput time-series chart (Physical R, Physical W, Guest R+W).
    let series = pool.throughput_series(state.window, state.interval_ms);
    let phys_r: Vec<(f64, f64)> = series.iter().map(|&(x, pr, _, _)| (x, pr)).collect();
    let phys_w: Vec<(f64, f64)> = series.iter().map(|&(x, _, pw, _)| (x, pw)).collect();
    let guest_rw: Vec<(f64, f64)> = series.iter().map(|&(x, _, _, g)| (x, g)).collect();

    let raw_max_y = series
        .iter()
        .fold(0.0f64, |acc, &(_, pr, pw, g)| acc.max(pr).max(pw).max(g));
    let max_y = nice_y_ceiling(raw_max_y);
    let x_min = -(state.window.secs() as f64);

    let uc = state.use_color;
    let datasets = vec![
        Dataset::default()
            .name("Phys R")
            .marker(symbols::Marker::Braille)
            .graph_type(GraphType::Line)
            .style(fg_style(uc, Color::Cyan))
            .data(&phys_r),
        Dataset::default()
            .name("Phys W")
            .marker(symbols::Marker::Braille)
            .graph_type(GraphType::Line)
            .style(fg_style(uc, Color::Yellow))
            .data(&phys_w),
        Dataset::default()
            .name("Guest")
            .marker(symbols::Marker::Braille)
            .graph_type(GraphType::Line)
            .style(fg_style(uc, Color::Green))
            .data(&guest_rw),
    ];

    let x_mid = format!("-{}s", state.window.secs() / 2);
    let x_start = format!("-{}s", state.window.secs());
    let chart_title = Line::from(vec![
        Span::raw(format!(
            " THROUGHPUT (MiB/s · last {}) ─ ",
            state.window.label()
        )),
        Span::styled("Phys R", fg_style(uc, Color::Cyan)),
        Span::raw(" · "),
        Span::styled("Phys W", fg_style(uc, Color::Yellow)),
        Span::raw(" · "),
        Span::styled("Guest", fg_style(uc, Color::Green)),
        Span::raw(" "),
    ]);
    let chart = Chart::new(datasets)
        .legend_position(None)
        .block(Block::default().borders(Borders::ALL).title(chart_title))
        .x_axis(Axis::default().bounds([x_min, 0.0]).labels(vec![
            Span::raw(x_start),
            Span::raw(x_mid),
            Span::raw("now"),
        ]))
        .y_axis(Axis::default().bounds([0.0, max_y]).labels(vec![
            Span::raw("0"),
            Span::raw(format!("{:.0}", max_y / 2.0)),
            Span::raw(format!("{max_y:.0}")),
        ]));
    chart.render(cols[0], buf);

    // Right: Aggregate Array Live Stats & Latency Sparklines.
    let stats_block = Block::default().borders(Borders::ALL).title(format!(
        " ARRAY LIVE STATS & LATENCY (last {}) ",
        state.window.label()
    ));
    let inner = stats_block.inner(cols[1]);
    stats_block.render(cols[1], buf);

    if inner.is_empty() {
        return;
    }

    if let Some(ref snap) = pool.snapshot {
        let t = pool
            .latest_sample()
            .map(|s| s.array_totals)
            .unwrap_or_default();
        let plain = RenderStyle::PLAIN;
        let amp = match t.write_amp_x100 {
            Some(x) => format!("  amp {}", format_write_amp(x)),
            None => String::new(),
        };
        let spark_w = inner
            .width
            .saturating_sub(32)
            .clamp(6, 20)
            .min(inner.width.saturating_sub(11));
        let (guest_hist, disk_hist) = pool.latency_p99_series(spark_w as usize);
        let top_lines = vec![
            Line::from(format!(
                "Guest IO:  {:>4} R / {:>4} W IOPS",
                t.guest_read_iops, t.guest_write_iops
            )),
            Line::from(format!(
                "           {:>5} R / {:>5} W MiB/s",
                bps_to_mib_str(t.guest_read_bps),
                bps_to_mib_str(t.guest_write_bps)
            )),
            Line::from(format!(
                "Phys IO:   {:>4} R / {:>4} W IOPS{amp}",
                t.dev_read_iops, t.dev_write_iops
            )),
            Line::from(format!(
                "           {:>5} R / {:>5} W MiB/s",
                bps_to_mib_str(t.dev_read_bps),
                bps_to_mib_str(t.dev_write_bps)
            )),
            Line::from(format!(
                "Intent IO: {:>4} W/s ({}/s)",
                t.intent_writes_per_sec,
                human_bytes(t.intent_bps)
            )),
        ];
        let rows = Layout::default()
            .direction(Direction::Vertical)
            .constraints([
                Constraint::Length(5),
                Constraint::Length(1),
                Constraint::Length(1),
                Constraint::Min(0),
            ])
            .split(inner);
        Paragraph::new(top_lines).render(rows[0], buf);

        let lat_rows = [
            (
                rows[1],
                "Guest p99: ",
                guest_hist.as_slice(),
                Color::Green,
                format!(
                    " {} ms (p50 {})",
                    opt_us_to_ms(t.guest_p99_us, plain),
                    opt_us_to_ms(t.guest_p50_us, plain)
                ),
            ),
            (
                rows[2],
                "Disk  p99: ",
                disk_hist.as_slice(),
                Color::Cyan,
                format!(
                    " {} ms (p50 {})",
                    opt_us_to_ms(t.dev_p99_us, plain),
                    opt_us_to_ms(t.dev_p50_us, plain)
                ),
            ),
        ];
        for (row_area, label, data, color, suffix) in lat_rows {
            if row_area.is_empty() {
                continue;
            }
            let parts = Layout::default()
                .direction(Direction::Horizontal)
                .constraints([
                    Constraint::Length(11),
                    Constraint::Length(spark_w),
                    Constraint::Min(0),
                ])
                .split(row_area);
            Paragraph::new(label).render(parts[0], buf);
            render_sparkline_widget(data, spark_w as usize, fg_style(uc, color), parts[1], buf);
            Paragraph::new(suffix).render(parts[2], buf);
        }

        if inner.height >= 9 && rows[3].height >= 2 {
            let cumul_area = Rect::new(rows[3].x, rows[3].y + 1, rows[3].width, 1);
            let st_io = &snap.status.stats;
            Paragraph::new(format!(
                "Cumul IO:  {} R / {} W",
                human_bytes(st_io.dev_read_bytes),
                human_bytes(st_io.dev_write_bytes),
            ))
            .render(cumul_area, buf);
        }
    } else {
        Paragraph::new("Waiting for initial snapshot...").render(inner, buf);
    }
}

fn render_active_op(state: &AppState, pool: &PoolSession, area: Rect, buf: &mut Buffer) {
    let uc = state.use_color;
    let Some(ref snap) = pool.snapshot else {
        Paragraph::new("idle")
            .block(
                Block::default()
                    .borders(Borders::ALL)
                    .title(" ACTIVE OPERATION "),
            )
            .render(area, buf);
        return;
    };
    let st = &snap.status;
    if let Some(op) = st.ops.first() {
        let p = op.progress();
        let (done_b, total_b) = op.byte_progress(st.region_size);
        let pct = op.pct();
        let rate_str = if op.rate.bytes_per_sec > 0 {
            format!("{}/s", human_bytes(op.rate.bytes_per_sec))
        } else {
            "-".into()
        };
        let eta_str = op
            .rate
            .eta_ms
            .map(human_duration_ms)
            .unwrap_or_else(|| "-".into());
        let mut hints = Vec::new();
        if !pool.peer_read_only {
            if op_is_pausable(op) {
                hints.push(if op.paused { "[p] Resume" } else { "[p] Pause" });
            }
            if op.cancellable {
                hints.push("[c] Cancel");
            }
        }
        let targets: Vec<String> = match &op.snapshot {
            LiveJobSnapshot::SyncParity(r) => st
                .members
                .iter()
                .filter(|m| m.health == DiskHealth::Syncing && r.includes_target(m.dref))
                .map(MemberStatus::label)
                .collect(),
            LiveJobSnapshot::Rebuild(r) => st
                .members
                .iter()
                .filter(|m| m.health == DiskHealth::Rebuilding && m.dref == r.target)
                .map(MemberStatus::label)
                .collect(),
            LiveJobSnapshot::Clear(_) => st
                .members
                .iter()
                .filter(|m| m.health == DiskHealth::Clearing)
                .map(MemberStatus::label)
                .collect(),
            _ => Vec::new(),
        };
        let op_heading = if targets.is_empty() {
            p.kind.label().to_string()
        } else {
            format!("{} ({})", p.kind.label(), targets.join(", "))
        };
        let title = if hints.is_empty() {
            format!(" ACTIVE OPERATION: {op_heading} ")
        } else {
            format!(" ACTIVE OPERATION: {op_heading} ── {} ", hints.join("  "))
        };
        let mut extras = format!(
            "elapsed: {}  status: {}",
            human_duration_ms(op.elapsed_ms),
            if op.paused { "paused" } else { "running" }
        );
        if let Some(r) = op.repaired_parity() {
            extras.push_str(&format!("  repaired: {r}"));
        }
        if let Some(e) = op.read_errors() {
            extras.push_str(&format!("  read_errors: {e}"));
        }
        if let Some(m) = op.mismatched_bytes() {
            extras.push_str(&format!("  mismatched: {}", human_bytes(m)));
        }
        let block = Block::default().borders(Borders::ALL).title(title);
        let inner = block.inner(area);
        block.render(area, buf);
        if !inner.is_empty() {
            let rows = Layout::default()
                .direction(Direction::Vertical)
                .constraints([Constraint::Length(1), Constraint::Min(0)])
                .split(inner);
            let label = format!(
                "{:>3}%  {} / {}   {}   ETA {}",
                pct,
                human_bytes(done_b),
                human_bytes(total_b),
                rate_str,
                eta_str
            );
            Gauge::default()
                .percent(u16::from(pct.min(100)))
                .label(label)
                .style(Style::default())
                .gauge_style(fg_style(uc, Color::Cyan))
                .use_unicode(true)
                .render(rows[0], buf);
            Paragraph::new(Span::styled(extras, fg_style(uc, Color::Gray))).render(rows[1], buf);
        }
    } else {
        let hint = if pool.peer_read_only {
            "Read-only session (ferraid-mon): monitoring only"
        } else {
            "Press [s] to start scrub or [v] for read-only parity verification"
        };
        let lines = vec![
            Line::from("No active background job (idle)"),
            Line::from(Span::styled(hint, fg_style(uc, Color::DarkGray))),
        ];
        Paragraph::new(lines)
            .block(
                Block::default()
                    .borders(Borders::ALL)
                    .title(" ACTIVE OPERATION (idle) "),
            )
            .render(area, buf);
    }
}

fn render_disks_table(state: &AppState, pool: &PoolSession, area: Rect, buf: &mut Buffer) {
    let Some(ref snap) = pool.snapshot else {
        Paragraph::new("waiting for snapshot...")
            .block(Block::default().borders(Borders::ALL).title(" DISKS "))
            .render(area, buf);
        return;
    };
    let st = &snap.status;
    let block = Block::default()
        .borders(Borders::ALL)
        .title(" DISKS (↑/↓ select · Enter histogram drill-down) ");
    let inner = block.inner(area);

    let show_total = inner.width >= 114;
    let show_mid = inner.width >= 96;

    let scale_bps: u64 = st
        .members
        .iter()
        .enumerate()
        .fold(1u64 << 20, |acc, (i, _)| {
            let io = pool
                .latest_sample()
                .and_then(|s| s.disk_rates.get(i))
                .map(|dr| dr.io)
                .unwrap_or_default();
            acc.max(io.read_bps).max(io.write_bps)
        });

    let active_sync = st.ops.iter().find_map(|op| match &op.snapshot {
        LiveJobSnapshot::SyncParity(r) => Some((op, r)),
        _ => None,
    });
    let has_active_rebuild = st
        .ops
        .iter()
        .any(|op| matches!(op.snapshot, LiveJobSnapshot::Rebuild(_)));
    let disk_health_badge = |m: &MemberStatus| -> (String, Color) {
        match m.health {
            DiskHealth::Healthy => ("● healthy".to_string(), Color::Green),
            DiskHealth::Rebuilding => ("↻ rebuilding".to_string(), Color::Cyan),
            DiskHealth::Syncing => {
                let s = if let Some((op, r)) = active_sync {
                    if r.includes_target(m.dref) {
                        let suffix = if op.paused { " (paused)" } else { "" };
                        format!("↻ syncing {}%{suffix}", op.pct())
                    } else {
                        "↻ syncing (queued)".to_string()
                    }
                } else if has_active_rebuild {
                    "↻ syncing (queued)".to_string()
                } else {
                    "↻ syncing".to_string()
                };
                (s, Color::Cyan)
            }
            DiskHealth::Clearing => ("↻ clearing".to_string(), Color::Cyan),
            DiskHealth::ClearingFailed => ("✖ clear-fail".to_string(), Color::Red),
            DiskHealth::Failed => ("✖ failed".to_string(), Color::Red),
            DiskHealth::Absent => ("✖ absent".to_string(), Color::Red),
        }
    };
    let health_width = st
        .members
        .iter()
        .map(|m| disk_health_badge(m).0.chars().count() as u16)
        .max()
        .unwrap_or(12)
        .max(12);

    let mut header_cells = vec![" ", "DISK", "ROLE", "HEALTH", "IOPS(R/W)", "BW(MiB/s)"];
    let mut constraints = vec![
        Constraint::Length(1),
        Constraint::Length(8),
        Constraint::Length(8),
        Constraint::Length(health_width),
        Constraint::Length(9),
        Constraint::Length(10),
    ];
    if show_mid {
        header_cells.push("ACT(R│W)");
        constraints.push(Constraint::Length(11));
    }
    header_cells.push("p50/99ms");
    constraints.push(Constraint::Length(if show_mid { 9 } else { 8 }));
    if show_total {
        header_cells.push("TOTAL(R/W)");
        constraints.push(Constraint::Length(11));
    }
    if show_mid {
        header_cells.push("INTENT");
        constraints.push(Constraint::Length(6));
    }
    header_cells.extend(["QD", "ERRS", "MOUNT"]);
    constraints.extend([
        Constraint::Length(2),
        Constraint::Length(4),
        Constraint::Fill(1),
    ]);

    let header = Row::new(header_cells).style(Style::default().add_modifier(Modifier::BOLD));

    let rows: Vec<Row<'_>> = st
        .members
        .iter()
        .enumerate()
        .map(|(i, m)| {
            let selected = i == state.selected_disk;
            let dr = pool
                .latest_sample()
                .and_then(|s| s.disk_rates.get(i))
                .copied()
                .unwrap_or_default();
            let rates = dr.io;
            let role = match m.role {
                MemberRole::Parity => match m.slot {
                    0 => "parity-P",
                    1 => "parity-Q",
                    2 => "parity-R",
                    _ => "parity",
                },
                MemberRole::Data => crate::cli::role_str(m.role),
            };
            let (health_str, health_color) = disk_health_badge(m);
            let p50 = rates.read_p50_us.or(rates.write_p50_us);
            let p99 = match (rates.read_p99_us, rates.write_p99_us) {
                (Some(a), Some(b)) => Some(a.max(b)),
                (a, b) => a.or(b),
            };
            let label = m.label();
            let intent = if m.role == MemberRole::Parity {
                if st.intent_degraded_members.contains(&label) {
                    "▲ err".into()
                } else {
                    format!("{}/s", dr.intent_writes_per_sec)
                }
            } else {
                "—".into()
            };
            let errs = m.metrics.read_errors + m.metrics.write_errors + m.metrics.intent_errors;
            let mount_label = if m.role == MemberRole::Parity {
                "(par)".to_string()
            } else if matches!(m.health, DiskHealth::Clearing | DiskHealth::ClearingFailed)
                || m.state == MemberState::Clearing
            {
                "(clearing)".to_string()
            } else {
                snap.vdevs
                    .iter()
                    .find(|v| v.label == label)
                    .and_then(|v| v.mounts.first())
                    .map(|mnt| mnt.mountpoint.clone())
                    .unwrap_or_else(|| "(unmnt)".into())
            };
            let row_style = if selected {
                Style::default().add_modifier(Modifier::REVERSED)
            } else {
                Style::default()
            };

            let mut cells = vec![
                Cell::from(if selected { ">" } else { " " }),
                Cell::from(label),
                Cell::from(role),
                Cell::from(health_str).style(fg_style(state.use_color, health_color)),
                Cell::from(format!("{:>3}/{:>3}", rates.read_iops, rates.write_iops)),
                Cell::from(format!(
                    "{}/{}",
                    bps_to_mib_str(rates.read_bps),
                    bps_to_mib_str(rates.write_bps)
                )),
            ];
            if show_mid {
                cells.push(Cell::from(render_split_rw_meter(
                    rates.read_bps,
                    rates.write_bps,
                    scale_bps,
                    state.use_color,
                )));
            }
            cells.push(Cell::from(format!(
                "{}/{}",
                opt_us_to_ms(p50, RenderStyle::PLAIN),
                opt_us_to_ms(p99, RenderStyle::PLAIN)
            )));
            if show_total {
                cells.push(Cell::from(format!(
                    "{}/{}",
                    compact_bytes(m.metrics.dev_read_bytes),
                    compact_bytes(m.metrics.dev_write_bytes)
                )));
            }
            if show_mid {
                cells.push(Cell::from(intent));
            }
            cells.push(Cell::from(m.metrics.inflight.to_string()));
            cells.push(Cell::from(errs.to_string()).style(if errs > 0 {
                fg_style(state.use_color, Color::Red)
            } else {
                Style::default()
            }));
            cells.push(Cell::from(mount_label));

            Row::new(cells).style(row_style)
        })
        .collect();

    let table = Table::new(rows, constraints)
        .column_spacing(1)
        .header(header)
        .block(block);
    table.render(area, buf);
}

fn render_drill_down(state: &AppState, pool: &PoolSession, area: Rect, buf: &mut Buffer) {
    let Some(ref snap) = pool.snapshot else {
        return;
    };
    let Some(member) = snap.status.members.get(state.selected_disk) else {
        return;
    };
    let os = snap.disk_os.get(state.selected_disk);
    let combined = os
        .map(|o| {
            let hist_ref = if member.role == MemberRole::Parity {
                &o.lat.parity
            } else {
                &o.lat.data
            };
            hist_ref.combined()
        })
        .unwrap_or_default();

    let member_label = member.label();
    let vdev_note = snap
        .vdevs
        .iter()
        .find(|v| v.label == member_label)
        .map(|v| {
            let sym = v
                .symlink_path
                .as_deref()
                .map(|s| format!(" · {s}"))
                .unwrap_or_default();
            format!(" · {}{sym}", v.bdev_path)
        })
        .unwrap_or_default();
    let dev_str = if member.dev_path.is_empty() {
        "no device"
    } else {
        member.dev_path.as_str()
    };
    let title = format!(
        " DRILL-DOWN: {} · part {} · {}{vdev_note} ",
        member_label,
        member.guid.short_hex(),
        dev_str,
    );
    let last_err = member
        .metrics
        .last_error
        .map(|e| e.to_string())
        .unwrap_or_else(|| "none".into());
    let block = Block::default().borders(Borders::ALL).title(title);
    let inner = block.inner(area);
    block.render(area, buf);
    if inner.is_empty() {
        return;
    }
    let rows = Layout::default()
        .direction(Direction::Vertical)
        .constraints([Constraint::Length(1), Constraint::Min(0)])
        .split(inner);
    let summary = format!(
        "LatencyHist (cumulative, {} ops) · {} R/{} W ({}/{}) · flush {} · last_error: {}",
        human_count(combined.count),
        human_count(member.metrics.dev_reads),
        human_count(member.metrics.dev_writes),
        compact_bytes(member.metrics.dev_read_bytes),
        compact_bytes(member.metrics.dev_write_bytes),
        human_count(member.metrics.dev_flushes),
        last_err
    );
    Paragraph::new(summary).render(rows[0], buf);

    let uc = state.use_color;
    if inner.width >= 96 && inner.height >= 5 && rows[1].height >= 4 {
        let cols = Layout::default()
            .direction(Direction::Horizontal)
            .constraints([
                Constraint::Length(58),
                Constraint::Length(2),
                Constraint::Min(0),
            ])
            .split(rows[1]);
        render_hist_barchart(&combined, uc, cols[0], buf);

        let sep_lines: Vec<Line<'_>> = (0..cols[1].height)
            .map(|_| Line::from(Span::styled("│", fg_style(uc, Color::DarkGray))))
            .collect();
        Paragraph::new(sep_lines).render(cols[1], buf);

        let (reads, writes) = pool.disk_rw_series(state.selected_disk, state.window);
        let right_rows = Layout::default()
            .direction(Direction::Vertical)
            .constraints([
                Constraint::Length(1),
                Constraint::Length(1),
                Constraint::Length(1),
                Constraint::Length(1),
            ])
            .split(cols[2]);

        let win_label = state.window.label();
        let read_peak = reads.iter().copied().max().unwrap_or(0);
        let read_now = reads.last().copied().unwrap_or(0);
        let write_peak = writes.iter().copied().max().unwrap_or(0);
        let write_now = writes.last().copied().unwrap_or(0);

        let (read_hdr, write_hdr) = if cols[2].width >= 48 {
            (
                Line::from(vec![
                    Span::styled("Read ", fg_style(uc, Color::Cyan)),
                    Span::raw(format!(
                        " (last {win_label})  peak {}  now {} MiB/s",
                        bps_to_mib_str(read_peak),
                        bps_to_mib_str(read_now),
                    )),
                ]),
                Line::from(vec![
                    Span::styled("Write", fg_style(uc, Color::Yellow)),
                    Span::raw(format!(
                        " (last {win_label})  peak {}  now {} MiB/s",
                        bps_to_mib_str(write_peak),
                        bps_to_mib_str(write_now),
                    )),
                ]),
            )
        } else {
            (
                Line::from(vec![
                    Span::styled("Read", fg_style(uc, Color::Cyan)),
                    Span::raw(format!(
                        " ({win_label}) pk {} now {} MiB/s",
                        bps_to_mib_str(read_peak),
                        bps_to_mib_str(read_now),
                    )),
                ]),
                Line::from(vec![
                    Span::styled("Write", fg_style(uc, Color::Yellow)),
                    Span::raw(format!(
                        " ({win_label}) pk {} now {} MiB/s",
                        bps_to_mib_str(write_peak),
                        bps_to_mib_str(write_now),
                    )),
                ]),
            )
        };

        Paragraph::new(read_hdr).render(right_rows[0], buf);
        let r_spark = downsample_max(&reads, right_rows[1].width as usize);
        render_sparkline_widget(
            &r_spark,
            right_rows[1].width as usize,
            fg_style(uc, Color::Cyan),
            right_rows[1],
            buf,
        );

        Paragraph::new(write_hdr).render(right_rows[2], buf);
        let w_spark = downsample_max(&writes, right_rows[3].width as usize);
        render_sparkline_widget(
            &w_spark,
            right_rows[3].width as usize,
            fg_style(uc, Color::Yellow),
            right_rows[3],
            buf,
        );
    } else {
        render_hist_barchart(&combined, uc, rows[1], buf);
    }
}

fn render_events_panel(state: &AppState, pool: &PoolSession, area: Rect, buf: &mut Buffer) {
    let filter_tag = if state.errors_warns_only {
        "errors/warns ONLY"
    } else {
        "all"
    };
    let title = format!(" LIVE EVENTS (cap 256 · [e] filter: {filter_tag}) ");
    let evs = pool.filtered_events(state.errors_warns_only);
    let uc = state.use_color;
    let lines: Vec<Line<'_>> = if evs.is_empty() {
        vec![Line::from(Span::styled(
            "  (no matching events)",
            fg_style(uc, Color::DarkGray),
        ))]
    } else {
        evs.into_iter()
            .take(area.height.saturating_sub(2) as usize)
            .map(|ev| {
                let (sev_str, color) = match ev.severity {
                    Severity::Info => ("[info] ", Color::Cyan),
                    Severity::Warn => ("[warn] ", Color::Yellow),
                    Severity::Error => ("[error]", Color::Red),
                };
                Line::from(vec![
                    Span::styled(format!(" #{:<4} ", ev.seq), fg_style(uc, Color::DarkGray)),
                    Span::styled(format!("{sev_str} "), fg_style(uc, color)),
                    Span::raw(format_event_kind(&ev.kind)),
                ])
            })
            .collect()
    };
    Paragraph::new(lines)
        .block(Block::default().borders(Borders::ALL).title(title))
        .render(area, buf);
}

fn render_footer(state: &AppState, pool: &PoolSession, area: Rect, buf: &mut Buffer) {
    let busy_prefix = state
        .pending_action
        .as_deref()
        .map(|label| format!(" [busy: {label}]"))
        .unwrap_or_default();
    let (text, style) = if let Some(ref notice) = state.footer_notice {
        let color = match notice.severity {
            NoticeSeverity::Info => Color::DarkGray,
            NoticeSeverity::ReadOnly | NoticeSeverity::Warn => Color::Yellow,
            NoticeSeverity::Error => Color::Red,
        };
        (
            format!("{busy_prefix} {}", notice.text),
            fg_style(state.use_color, color),
        )
    } else if pool.peer_read_only {
        (
            format!("{busy_prefix} {}", super::state::READ_ONLY_NOTICE),
            fg_style(state.use_color, Color::Yellow),
        )
    } else {
        let (show_pause, show_cancel) = match pool.snapshot.as_ref() {
            Some(s) if !s.status.ops.is_empty() => (
                s.status.ops.iter().any(op_is_pausable),
                s.status.ops.iter().any(|o| o.cancellable),
            ),
            _ => (true, true),
        };
        let pause_hint = if show_pause { " [p] Pause" } else { "" };
        let cancel_hint = if show_cancel { " [c] Cancel" } else { "" };
        (
            format!(
                "{busy_prefix} [↑/↓] Disk [Enter] Detail [1/2/3] 30/60/120s{pause_hint}{cancel_hint} [s] Scrub [v] Verify [e] Filter [Tab] Pool [q] Quit "
            ),
            fg_style(state.use_color, Color::DarkGray),
        )
    };
    Paragraph::new(Span::styled(text, style)).render(area, buf);
}

fn render_confirm_modal(use_color: bool, prompt: &str, area: Rect, buf: &mut Buffer) {
    let desired_w = (prompt.chars().count() as u16).saturating_add(6).max(36);
    let modal_rect = centered_clamped_rect(area, desired_w, 5);
    if modal_rect.is_empty() {
        return;
    }
    let inner_w = modal_rect.width.saturating_sub(2);
    let wrapped_lines = if inner_w > 0 {
        (prompt.chars().count() as u16).div_ceil(inner_w).max(1)
    } else {
        1
    };
    let modal_h = wrapped_lines.saturating_add(4).max(5);
    let modal_rect = centered_clamped_rect(area, desired_w, modal_h);
    Clear.render(modal_rect, buf);
    Paragraph::new(vec![
        Line::from(""),
        Line::from(Span::styled(
            prompt,
            fg_style(use_color, Color::Yellow).add_modifier(Modifier::BOLD),
        )),
    ])
    .wrap(Wrap { trim: true })
    .block(
        Block::default()
            .borders(Borders::ALL)
            .title(" Confirm Action ")
            .border_style(fg_style(use_color, Color::Yellow)),
    )
    .render(modal_rect, buf);
}

#[cfg(test)]
mod tests {
    use super::*;
    use ratatui::Terminal;
    use ratatui::backend::TestBackend;

    #[test]
    fn render_hist_bars_includes_high_latency_buckets_16_to_23() {
        let mut hist = LatencyHist::default();
        // Samples in buckets 16 (100 ms), 19 (1 s), and 23 (10 s overflow).
        hist.record_us(100_000);
        hist.record_us(1_000_000);
        hist.record_us(10_000_000);
        assert_eq!(hist.buckets[14], 0);
        assert_eq!(hist.buckets[15], 0);

        let backend = TestBackend::new(64, 4);
        let mut term = Terminal::new(backend).unwrap();
        term.draw(|f| render_hist_barchart(&hist, false, f.area(), f.buffer_mut()))
            .unwrap();
        let buf = term.backend().buffer();
        let mut rendered = String::new();
        for y in 0..buf.area.height {
            for x in 0..buf.area.width {
                rendered.push_str(buf[(x, y)].symbol());
            }
            rendered.push('\n');
        }
        assert!(
            rendered.contains(">=16ms"),
            "expected high-latency samples in buckets 16..23 to render under >=16ms, got:\n{rendered}"
        );
        assert!(
            rendered.contains('█'),
            "expected non-empty bar rendered via BarChart, got:\n{rendered}"
        );
    }

    #[test]
    fn compact_bytes_nice_y_ceiling_and_split_rw_meter_invariants() {
        // compact_bytes must stay strictly <= 5 chars across the entire u64 domain
        // and promote cleanly at 999.5.
        let cases = [
            (0u64, "0B"),
            (512, "512B"),
            (1023, "1023B"),
            (1024, "1.0K"),
            (1_023_488, "1.0M"),
            (112_092_774, "107M"),
            (1_395_864_371, "1.3G"),
            (1023 * 1024 * 1024, "1.0G"),
            (u64::MAX, "16E"),
        ];
        for (bytes, expected) in cases {
            let s = compact_bytes(bytes);
            assert_eq!(s, expected, "compact_bytes({bytes})");
            assert!(
                s.len() <= 5,
                "compact_bytes({bytes}) = {s:?} exceeds 5 chars"
            );
        }

        // nice_y_ceiling rounds up cleanly to even steps.
        for (raw, expected) in [
            (f64::NAN, 10.0),
            (0.0, 10.0),
            (10.0, 10.0),
            (10.1, 20.0),
            (43.0, 50.0),
            (100.0, 100.0),
            (133.9, 150.0),
            (150.1, 200.0),
            (250.0, 300.0),
            (400.0, 500.0),
            (999.0, 1000.0),
            (1000.0, 1000.0),
            (1000.1, 1500.0),
        ] {
            assert_eq!(nice_y_ceiling(raw), expected, "nice_y_ceiling({raw})");
        }

        // Split R/W meter is always 11 chars, shows faint `░` for tiny non-zero IO,
        // and distinguishes Read (`█`) vs Write (`▓`) even without color.
        let scale = 40 << 20;
        let idle = render_split_rw_meter(0, 0, scale, false);
        assert_eq!(idle.to_string(), "     │     ");
        assert_eq!(idle.to_string().chars().count(), 11);

        let tiny = render_split_rw_meter(1, 1, scale, false);
        assert_eq!(tiny.to_string(), "    ░│░    ");
        assert_eq!(tiny.to_string().chars().count(), 11);

        let full_read = render_split_rw_meter(scale, 0, scale, true);
        assert_eq!(full_read.to_string(), "█████│     ");
        assert_eq!(full_read.spans[0].style.fg, Some(Color::Cyan));

        let full_write = render_split_rw_meter(0, scale, scale, true);
        assert_eq!(full_write.to_string(), "     │▓▓▓▓▓");
        assert_eq!(full_write.spans[2].style.fg, Some(Color::Yellow));

        let mono = render_split_rw_meter(scale, scale, scale, false);
        assert_eq!(mono.to_string(), "█████│▓▓▓▓▓");
        for span in &mono.spans {
            assert_eq!(span.style.fg, None);
            assert_eq!(span.style.bg, None);
        }
    }

    #[test]
    fn render_dashboard_displays_clearing_health_and_clearing_mount_label() {
        use crate::test_support::sample_status_info;
        use crate::tui::state::{AppState, PoolSession};
        use ferraid_core::array::{ClearReport, OpKind, OpUnit, Progress};
        use ferraid_core::meta::{Guid, MemberState};
        use ferraid_proto::status::{LiveJobSnapshot, OpProgress};
        use std::path::PathBuf;

        let mut info = sample_status_info("tank", Guid([0x21; 16]));
        let mut d1 = info.status.members[0].clone();
        d1.slot = 1;
        d1.dref = ferraid_core::disk_ref::DiskRef::Data(1);
        d1.guid = Guid([0x22; 16]);
        d1.state = MemberState::Clearing;
        d1.health = DiskHealth::ClearingFailed;
        info.status.members[0].state = MemberState::Clearing;
        info.status.members[0].health = DiskHealth::Clearing;
        info.status.members.insert(1, d1);
        let clear_op = OpProgress {
            boot_id: 1,
            job_id: 2,
            snapshot: LiveJobSnapshot::Clear(ClearReport {
                progress: Progress {
                    kind: OpKind::Clear,
                    unit: OpUnit::Bytes,
                    cursor: 256,
                    total: 1024,
                    done: false,
                },
                active_disks: 1,
                promoted_disks: 0,
                failed_disks: 1,
            }),
            elapsed_ms: 1_000,
            rate: Default::default(),
            paused: false,
            cancellable: false,
        };
        assert!(op_is_pausable(&clear_op));
        info.status.ops.push(clear_op);

        let mut app = AppState::new(
            vec![PoolSession::new(
                "tank".into(),
                Guid([0x21; 16]),
                PathBuf::from("/tmp/admin.sock"),
                PathBuf::from("/tmp/mon.sock"),
            )],
            0,
            1_000,
        );
        app.apply_status(0, info);

        let backend = TestBackend::new(120, 34);
        let mut term = Terminal::new(backend).unwrap();
        term.draw(|f| draw(f, &app)).unwrap();
        let buf = term.backend().buffer();
        let mut rendered = String::new();
        for y in 0..buf.area.height {
            for x in 0..buf.area.width {
                rendered.push_str(buf[(x, y)].symbol());
            }
            rendered.push('\n');
        }
        assert!(rendered.contains("↻ clearing"), "got:\n{rendered}");
        assert!(rendered.contains("✖ clear-fail"), "got:\n{rendered}");
        assert!(rendered.contains("(clearing)"), "got:\n{rendered}");
        assert!(
            !rendered.contains("(unmnt)"),
            "clearing disks must show (clearing), not (unmnt):\n{rendered}"
        );
        assert!(
            rendered.contains("ACTIVE OPERATION: clear new disk (data-0) ── [p] Pause ─"),
            "clear op box must offer [p] Pause without [c] Cancel:\n{rendered}"
        );
        assert!(
            !rendered.contains("[c] Cancel"),
            "footer must hide [c] Cancel during non-cancellable clear:\n{rendered}"
        );

        // Verify `DiskHealth::Syncing` + `ACTIVE OPERATION: sync parity (...)` + hidden `[c] Cancel`.
        let mut sync_info = sample_status_info("tank", Guid([0x21; 16]));
        sync_info.status.members[1].state = MemberState::Syncing;
        sync_info.status.members[1].health = DiskHealth::Syncing;
        let sync_op = OpProgress {
            boot_id: 1,
            job_id: 3,
            snapshot: LiveJobSnapshot::SyncParity(ferraid_core::array::ParitySyncReport {
                progress: Progress {
                    kind: OpKind::SyncParity,
                    unit: OpUnit::Bytes,
                    cursor: 512,
                    total: 1024,
                    done: false,
                },
                read_errors: 0,
                active_disks: 1,
                promoted_disks: 0,
                failed_disks: 0,
                active_slot_mask: 1 << 0,
            }),
            elapsed_ms: 1_000,
            rate: Default::default(),
            paused: false,
            cancellable: false,
        };
        assert!(op_is_pausable(&sync_op));
        sync_info.status.ops.push(sync_op);
        app.apply_status(0, sync_info);
        term.draw(|f| draw(f, &app)).unwrap();
        let sync_buf = term.backend().buffer();
        let mut sync_rendered = String::new();
        for y in 0..sync_buf.area.height {
            for x in 0..sync_buf.area.width {
                sync_rendered.push_str(sync_buf[(x, y)].symbol());
            }
            sync_rendered.push('\n');
        }
        assert!(
            sync_rendered.contains("↻ syncing 50%"),
            "got:\n{sync_rendered}"
        );
        assert!(
            sync_rendered.contains("ACTIVE OPERATION: sync parity (parity-0) ── [p] Pause ─"),
            "got:\n{sync_rendered}"
        );
        assert!(
            !sync_rendered.contains("[c] Cancel"),
            "footer must hide [c] Cancel during non-cancellable sync:\n{sync_rendered}"
        );

        // Verify mid-region `Resync` fills the Gauge bar cells (not stuck at 0%)
        // and hides both `[p] Pause` and `[c] Cancel` in the footer.
        let mut resync_info = sample_status_info("tank", Guid([0x21; 16]));
        resync_info.status.region_size = 1 << 30;
        resync_info.status.state = ArrayState::Resyncing;
        resync_info.status.ops.push(OpProgress {
            boot_id: 1,
            job_id: 1,
            snapshot: LiveJobSnapshot::Resync(ferraid_core::array::RecoveryReport {
                progress: Progress {
                    kind: OpKind::Resync,
                    unit: OpUnit::Regions,
                    cursor: 0,
                    total: 1,
                    done: false,
                },
                bytes_rewritten: 13 << 20,
                unrecoverable_bytes: 0,
                total_bytes: 29 << 20,
                was_clean: false,
            }),
            elapsed_ms: 1_000,
            rate: Default::default(),
            paused: false,
            cancellable: false,
        });
        app.apply_status(0, resync_info);
        term.draw(|f| draw(f, &app)).unwrap();
        let resync_buf = term.backend().buffer();
        let mut resync_rendered = String::new();
        for y in 0..resync_buf.area.height {
            for x in 0..resync_buf.area.width {
                resync_rendered.push_str(resync_buf[(x, y)].symbol());
            }
            resync_rendered.push('\n');
        }
        assert!(
            resync_rendered.contains("44%  13.0 MiB / 29.0 MiB"),
            "got:\n{resync_rendered}"
        );
        assert!(
            resync_rendered.contains('█'),
            "mid-region resync gauge bar must render filled cells:\n{resync_rendered}"
        );
        assert!(
            !resync_rendered.contains("[p] Pause") && !resync_rendered.contains("[c] Cancel"),
            "footer must hide [p] Pause and [c] Cancel during resync:\n{resync_rendered}"
        );
    }

    #[test]
    fn render_dashboard_attributes_parity_sync_progress_only_to_active_targets() {
        use crate::test_support::sample_status_info;
        use crate::tui::state::{AppState, PoolSession};
        use ferraid_core::array::{OpKind, OpUnit, ParitySyncReport, Progress};
        use ferraid_core::disk_ref::DiskRef;
        use ferraid_core::meta::{Guid, MemberState};
        use ferraid_proto::status::{LiveJobSnapshot, OpProgress};
        use std::path::PathBuf;

        let mut info = sample_status_info("tank", Guid([0x31; 16]));
        info.status.members[1].state = MemberState::Syncing;
        info.status.members[1].health = DiskHealth::Syncing;
        let mut p1 = info.status.members[1].clone();
        p1.slot = 1;
        p1.dref = DiskRef::Parity(1);
        p1.guid = Guid([0x32; 16]);
        p1.dev_path = "/dev/sdc".into();
        info.status.members.push(p1);
        info.status.ops.push(OpProgress {
            boot_id: 1,
            job_id: 4,
            snapshot: LiveJobSnapshot::SyncParity(ParitySyncReport {
                progress: Progress {
                    kind: OpKind::SyncParity,
                    unit: OpUnit::Bytes,
                    cursor: 42,
                    total: 100,
                    done: false,
                },
                read_errors: 0,
                active_disks: 1,
                promoted_disks: 0,
                failed_disks: 0,
                active_slot_mask: 1 << 0,
            }),
            elapsed_ms: 1_000,
            rate: Default::default(),
            paused: false,
            cancellable: true,
        });

        let mut app = AppState::new(
            vec![PoolSession::new(
                "tank".into(),
                Guid([0x31; 16]),
                PathBuf::from("/tmp/admin.sock"),
                PathBuf::from("/tmp/mon.sock"),
            )],
            0,
            1_000,
        );
        app.apply_status(0, info);

        let backend = TestBackend::new(120, 34);
        let mut term = Terminal::new(backend).unwrap();
        term.draw(|f| draw(f, &app)).unwrap();
        let buf = term.backend().buffer();
        let mut rendered = String::new();
        for y in 0..buf.area.height {
            for x in 0..buf.area.width {
                rendered.push_str(buf[(x, y)].symbol());
            }
            rendered.push('\n');
        }

        assert!(
            rendered.contains("ACTIVE OPERATION: sync parity (parity-0) ──"),
            "active op title must include only active parity-0:\n{rendered}"
        );
        assert!(
            !rendered.contains("sync parity (parity-0, parity-1)"),
            "queued peer parity-1 must be excluded from active op title:\n{rendered}"
        );
        let p0_line = rendered
            .lines()
            .find(|l| l.contains("parity-0") && l.contains("parity-P"))
            .expect("parity-0 row must render");
        let p1_line = rendered
            .lines()
            .find(|l| l.contains("parity-1") && l.contains("parity-Q"))
            .expect("parity-1 row must render");
        assert!(
            p0_line.contains("syncing 42%"),
            "parity-0 row must show active 42%:\n{p0_line}"
        );
        assert!(
            p1_line.contains("syncing (queued)") && !p1_line.contains("42%"),
            "parity-1 row must show syncing (queued) without 42%:\n{p1_line}"
        );
    }

    #[test]
    fn empty_sparkline_empty_histogram_and_downsample_max_cover_edge_cases() {
        // 1. downsample_max: empty, zero width, passthrough, and multi-bucket max pooling.
        assert_eq!(downsample_max(&[], 10), Vec::<u64>::new());
        assert_eq!(downsample_max(&[1, 2, 3], 0), Vec::<u64>::new());
        assert_eq!(downsample_max(&[3, 1, 4], 5), vec![3, 1, 4]);
        assert_eq!(
            downsample_max(&[1, 9, 2, 3, 4, 8, 2, 1], 4),
            vec![9, 3, 8, 2]
        );

        // 2. Empty sparkline renders absent-value `─` symbols.
        let mut buf = Buffer::empty(Rect::new(0, 0, 8, 1));
        render_sparkline_widget(&[], 6, Style::default(), buf.area, &mut buf);
        let spark: String = (0..8).map(|x| buf[(x, 0)].symbol()).collect();
        assert!(
            spark.contains('─'),
            "empty sparkline must draw absent symbols, got {spark:?}"
        );
        // Zero-width / empty area must be a safe no-op.
        render_sparkline_widget(&[1, 2], 0, Style::default(), buf.area, &mut buf);
        render_sparkline_widget(&[1, 2], 4, Style::default(), Rect::default(), &mut buf);

        // 3. Empty histogram renders placeholder message.
        let empty_hist = LatencyHist::default();
        let backend = TestBackend::new(40, 3);
        let mut term = Terminal::new(backend).unwrap();
        term.draw(|f| render_hist_barchart(&empty_hist, false, f.area(), f.buffer_mut()))
            .unwrap();
        let hbuf = term.backend().buffer();
        let text: String = (0..hbuf.area.width)
            .map(|x| hbuf[(x, 0)].symbol())
            .collect();
        assert!(
            text.contains("(no samples recorded yet)"),
            "expected empty histogram placeholder, got {text:?}"
        );
    }

    #[test]
    fn render_dashboard_covers_empty_pools_degraded_ro_op_extras_absent_and_parity_r() {
        use crate::test_support::sample_status_info;
        use crate::tui::state::{AppState, PoolSession};
        use ferraid_core::array::{
            DataRebuildReport, OpKind, OpUnit, Progress, ScrubReport, VerifyReport,
        };
        use ferraid_core::disk_ref::DiskRef;
        use ferraid_core::meta::{Guid, MemberState};
        use ferraid_proto::status::{LiveJobSnapshot, OpProgress};
        use std::path::PathBuf;

        let render_buf = |app: &AppState, w: u16, h: u16| -> String {
            let backend = TestBackend::new(w, h);
            let mut term = Terminal::new(backend).unwrap();
            term.draw(|f| draw(f, app)).unwrap();
            let buf = term.backend().buffer();
            let mut s = String::new();
            for y in 0..buf.area.height {
                for x in 0..buf.area.width {
                    s.push_str(buf[(x, y)].symbol());
                }
                s.push('\n');
            }
            s
        };

        // 1. Empty pools list.
        let empty_app = AppState::new(Vec::new(), 0, 1_000);
        let empty_out = render_buf(&empty_app, 100, 24);
        assert!(
            empty_out.contains("no live ferraid pools discovered"),
            "got:\n{empty_out}"
        );

        // 2. Degraded + read-only banner + Scrub repaired + Syncing queued behind Rebuild +
        //    Absent + parity-R + non-zero disk errors + degraded parity intent.
        let mut info = sample_status_info("tank", Guid([0x55; 16]));
        info.status.state = ArrayState::Degraded;
        info.status.read_only = true;
        info.status.members[0].health = DiskHealth::Absent;
        info.status.members[0].metrics.read_errors = 3;
        info.status.members[1].health = DiskHealth::Syncing;
        info.status.members[1].state = MemberState::Syncing;
        info.status
            .intent_degraded_members
            .push("parity-0".to_string());
        let mut pr = info.status.members[1].clone();
        pr.slot = 2;
        pr.dref = DiskRef::Parity(2);
        pr.guid = Guid([0x56; 16]);
        pr.state = MemberState::Ok;
        pr.health = DiskHealth::Healthy;
        info.status.members.push(pr);

        info.status.ops.push(OpProgress {
            boot_id: 1,
            job_id: 10,
            snapshot: LiveJobSnapshot::Scrub(ScrubReport {
                progress: Progress {
                    kind: OpKind::Scrub,
                    unit: OpUnit::Bytes,
                    cursor: 50,
                    total: 100,
                    done: false,
                },
                clean_bytes: 40,
                repaired_parity: 7,
                repaired_bytes: 10,
                repairs: Default::default(),
                aborted: false,
            }),
            elapsed_ms: 2_000,
            rate: Default::default(),
            paused: false,
            cancellable: true,
        });
        info.status.ops.push(OpProgress {
            boot_id: 1,
            job_id: 11,
            snapshot: LiveJobSnapshot::Rebuild(DataRebuildReport {
                target: DiskRef::Data(0),
                progress: Progress {
                    kind: OpKind::Rebuild,
                    unit: OpUnit::Bytes,
                    cursor: 10,
                    total: 100,
                    done: false,
                },
                read_errors: 0,
            }),
            elapsed_ms: 1_000,
            rate: Default::default(),
            paused: false,
            cancellable: true,
        });

        let mut app = AppState::new(
            vec![PoolSession::new(
                "tank".into(),
                Guid([0x55; 16]),
                PathBuf::from("/tmp/admin.sock"),
                PathBuf::from("/tmp/mon.sock"),
            )],
            0,
            1_000,
        );
        app.apply_status(0, info);
        app.use_color = true;
        let out = render_buf(&app, 120, 34);
        for needle in [
            "▲ degraded",
            "[READ-ONLY]",
            "repaired: 7",
            "✖ absent",
            "↻ syncing (queued)",
            "parity-R",
            "▲ err",
        ] {
            assert!(out.contains(needle), "missing {needle:?} in:\n{out}");
        }

        // Verify error count cell is styled Red when errs > 0.
        let backend = TestBackend::new(120, 34);
        let mut term = Terminal::new(backend).unwrap();
        term.draw(|f| draw(f, &app)).unwrap();
        let buf = term.backend().buffer();
        let has_red_three = (0..buf.area.height)
            .flat_map(|y| (0..buf.area.width).map(move |x| (x, y)))
            .any(|(x, y)| buf[(x, y)].symbol() == "3" && buf[(x, y)].fg == Color::Red);
        assert!(has_red_three, "disk error count must be styled Red");

        // 3. Verify op renders `mismatched:`.
        let mut verify_info = sample_status_info("tank", Guid([0x55; 16]));
        verify_info.status.ops.push(OpProgress {
            boot_id: 1,
            job_id: 12,
            snapshot: LiveJobSnapshot::Verify(VerifyReport {
                progress: Progress {
                    kind: OpKind::Verify,
                    unit: OpUnit::Bytes,
                    cursor: 100,
                    total: 200,
                    done: false,
                },
                clean_bytes: 90,
                mismatched_bytes: 4096,
                mismatches: Default::default(),
                aborted: false,
            }),
            elapsed_ms: 1_000,
            rate: Default::default(),
            paused: false,
            cancellable: true,
        });
        app.apply_status(0, verify_info);
        let v_out = render_buf(&app, 120, 34);
        assert!(v_out.contains("mismatched: 4.0 KiB"), "got:\n{v_out}");
    }
}
