//! Pure `ratatui` widget rendering for the interactive `ferraid top` /
//! `ferraid status -w` dashboard.
//!
//! Exposes [`render_dashboard`] directly against `(area: Rect, buf: &mut Buffer)`
//! so `ratatui::backend::TestBackend` unit tests can inspect every widget
//! deterministically without a real TTY.

use ferraid_core::array::{DiskHealth, OpUnit};
use ferraid_core::meta::{MemberRole, ParityScheme};
use ferraid_proto::rpc::Severity;
use ferraid_proto::status::ArrayState;
use ferraid_proto::telemetry::LatencyHist;
use ratatui::Frame;
use ratatui::buffer::Buffer;
use ratatui::layout::{Constraint, Direction, Layout, Rect};
use ratatui::style::{Color, Modifier, Style};
use ratatui::symbols;
use ratatui::text::{Line, Span};
use ratatui::widgets::{
    Axis, Block, Borders, Cell, Chart, Clear, Dataset, GraphType, Paragraph, Row, Table, Widget,
};

use crate::render::{
    RenderStyle, bps_to_mib_str, format_event_kind, human_bytes, human_count, human_duration_ms,
    opt_us_to_ms, progress_bar, scheme_with_parity,
};

use super::state::{AppState, PoolSession};

const SPARK_BARS: [char; 8] = ['▁', '▂', '▃', '▄', '▅', '▆', '▇', '█'];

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

fn render_spark_str(values: &[u64], width: usize) -> String {
    if values.is_empty() {
        return "─".repeat(width);
    }
    let max_v = values.iter().copied().max().unwrap_or(0);
    if max_v == 0 {
        return "▁".repeat(values.len().min(width));
    }
    let start = values.len().saturating_sub(width);
    values[start..]
        .iter()
        .map(|&v| {
            let idx = ((v as f64 / max_v as f64) * 7.0).round() as usize;
            SPARK_BARS[idx.min(7)]
        })
        .collect()
}

fn render_hist_bars(hist: &LatencyHist) -> String {
    const LABELS: [&str; 8] = [
        "<64µs", "<256µs", "<1ms", "<2ms", "<4ms", "<8ms", "<16ms", ">=16ms",
    ];
    // Group 24 log2-us buckets into 8 compact display bins:
    // 0..=5 (<64us), 6..=7 (<256us), 8..=9 (<1ms), 10 (<2ms), 11 (<4ms),
    // 12 (<8ms), 13 (<16ms), 14.. (>=16ms).
    let bins: [u64; 8] = [
        hist.buckets[0..=5].iter().sum(),
        hist.buckets[6..=7].iter().sum(),
        hist.buckets[8..=9].iter().sum(),
        hist.buckets[10],
        hist.buckets[11],
        hist.buckets[12],
        hist.buckets[13],
        hist.buckets[14..].iter().sum(),
    ];
    let peak = bins.iter().copied().max().unwrap_or(0);
    if peak == 0 {
        return "(no samples recorded yet)".into();
    }
    let mut parts = Vec::with_capacity(8);
    for (label, &cnt) in LABELS.iter().zip(bins.iter()) {
        if cnt == 0 {
            continue;
        }
        let blocks = (((cnt as f64 / peak as f64) * 8.0).ceil() as usize).clamp(1, 8);
        parts.push(format!("{label} {}", "█".repeat(blocks)));
    }
    parts.join("  ")
}

/// Entrypoint for live `Terminal::draw`.
pub fn draw(frame: &mut Frame<'_>, state: &AppState) {
    render_dashboard(state, frame.area(), frame.buffer_mut());
}

/// Pure dashboard renderer writing every widget into `buf` within `area`.
pub fn render_dashboard(state: &AppState, area: Rect, buf: &mut Buffer) {
    if area.width < 20 || area.height < 10 {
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
    let op_height = 4u16;
    let drill_height = if has_drill { 4u16 } else { 0u16 };
    let banner_height = if has_reconnect { 1u16 } else { 0u16 };

    let mut constraints = vec![
        Constraint::Length(1),             // Top header strip
        Constraint::Length(banner_height), // Reconnecting banner (if active)
        Constraint::Length(9),             // Throughput chart + Live stats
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
        let scheme = scheme_with_parity(st.parity_scheme, parity_cnt);
        let (state_color, badge) = match st.state {
            ArrayState::Healthy if st.warnings.is_empty() => (Color::Green, "●"),
            ArrayState::Healthy | ArrayState::Degraded => (Color::Yellow, "▲"),
            ArrayState::Rebuilding | ArrayState::Recovering => (Color::Cyan, "↻"),
        };
        let pool_switch = if state.pools.len() > 1 {
            format!(" ({}/{})", state.active_pool + 1, state.pools.len())
        } else {
            String::new()
        };
        Line::from(vec![
            Span::styled(" ferraid top ", banner_style(uc, Color::Cyan)),
            Span::raw("  POOL: "),
            Span::styled(
                format!("{}{pool_switch}", st.array_name),
                Style::default().add_modifier(Modifier::BOLD),
            ),
            Span::raw(" ["),
            Span::styled(
                format!("{badge} {}", st.state.name()),
                fg_style(uc, state_color).add_modifier(Modifier::BOLD),
            ),
            Span::raw(format!(
                "]  {scheme} {data_cnt}D+{parity_cnt}P · seqno {} · dirty {} ({}) · {}ms",
                st.config_seqno,
                st.dirty_regions,
                human_bytes(st.dirty_regions.saturating_mul(st.region_size)),
                state.interval_ms
            )),
        ])
    } else {
        Line::from(vec![
            Span::styled(" ferraid top ", banner_style(uc, Color::Cyan)),
            Span::raw(format!("  POOL: {} (connecting...)", pool.pool_name)),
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

    let max_y = series
        .iter()
        .fold(10.0f64, |acc, &(_, pr, pw, g)| acc.max(pr).max(pw).max(g))
        .ceil();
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
            .name("Guest R/W")
            .marker(symbols::Marker::Braille)
            .graph_type(GraphType::Line)
            .style(fg_style(uc, Color::Green))
            .data(&guest_rw),
    ];

    let x_mid = format!("-{}s", state.window.secs() / 2);
    let x_start = format!("-{}s", state.window.secs());
    let chart = Chart::new(datasets)
        .block(Block::default().borders(Borders::ALL).title(format!(
            " THROUGHPUT (MiB/s · last {}) ─ Guest vs Physical ",
            state.window.label()
        )))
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
    let mut lines = Vec::new();
    if pool.snapshot.is_some() {
        let t = pool
            .latest_sample()
            .map(|s| s.array_totals)
            .unwrap_or_default();
        let plain = RenderStyle::PLAIN;
        let amp = match t.write_amp_x100 {
            Some(x) => format!("  amp {:.2}x", x as f64 / 100.0),
            None => String::new(),
        };
        let (guest_hist, disk_hist) = pool.latency_p99_series(14);
        lines.push(Line::from(format!(
            "Guest IO:  {:>4} R / {:>4} W IOPS",
            t.guest_read_iops, t.guest_write_iops
        )));
        lines.push(Line::from(format!(
            "           {:>5} R / {:>5} W MiB/s",
            bps_to_mib_str(t.guest_read_bps),
            bps_to_mib_str(t.guest_write_bps)
        )));
        lines.push(Line::from(format!(
            "Phys IO:   {:>4} R / {:>4} W IOPS{amp}",
            t.dev_read_iops, t.dev_write_iops
        )));
        lines.push(Line::from(format!(
            "           {:>5} R / {:>5} W MiB/s",
            bps_to_mib_str(t.dev_read_bps),
            bps_to_mib_str(t.dev_write_bps)
        )));
        lines.push(Line::from(format!(
            "Intent IO: {:>4} W/s ({}/s)",
            t.intent_writes_per_sec,
            human_bytes(t.intent_bps)
        )));
        lines.push(Line::from(vec![
            Span::raw("Guest p99: "),
            Span::styled(
                render_spark_str(&guest_hist, 12),
                fg_style(uc, Color::Green),
            ),
            Span::raw(format!(
                " {} ms (p50 {})",
                opt_us_to_ms(t.guest_p99_us, plain),
                opt_us_to_ms(t.guest_p50_us, plain)
            )),
        ]));
        lines.push(Line::from(vec![
            Span::raw("Disk  p99: "),
            Span::styled(render_spark_str(&disk_hist, 12), fg_style(uc, Color::Cyan)),
            Span::raw(format!(
                " {} ms (p50 {})",
                opt_us_to_ms(t.dev_p99_us, plain),
                opt_us_to_ms(t.dev_p50_us, plain)
            )),
        ]));
    } else {
        lines.push(Line::from("Waiting for initial snapshot..."));
    }

    Paragraph::new(lines)
        .block(Block::default().borders(Borders::ALL).title(format!(
            " ARRAY LIVE STATS & LATENCY (last {}) ",
            state.window.label()
        )))
        .render(cols[1], buf);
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
        let unit_b = match p.unit {
            OpUnit::Granules => st.granule_size,
            OpUnit::Regions => st.region_size,
        };
        let done_b = p.cursor.saturating_mul(unit_b);
        let total_b = p.total.saturating_mul(unit_b);
        let bar_str = progress_bar(
            p.pct(),
            26,
            RenderStyle {
                color: false,
                unicode: true,
            },
        );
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
        let pause_label = if op.paused { "[p] Resume" } else { "[p] Pause" };
        let title = if op.cancellable {
            format!(
                " ACTIVE OPERATION: {} ── {}  [c] Cancel ",
                p.kind.name(),
                pause_label
            )
        } else {
            format!(" ACTIVE OPERATION: {} ", p.kind.name())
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
        if let Some(m) = op.mismatched_granules() {
            extras.push_str(&format!("  mismatches: {m}"));
        }
        let lines = vec![
            Line::from(vec![
                Span::styled(bar_str, fg_style(uc, Color::Cyan)),
                Span::raw(format!(
                    "  {:>3}%  {} / {}   {}   ETA {}",
                    p.pct(),
                    human_bytes(done_b),
                    human_bytes(total_b),
                    rate_str,
                    eta_str
                )),
            ]),
            Line::from(Span::styled(extras, fg_style(uc, Color::Gray))),
        ];
        Paragraph::new(lines)
            .block(Block::default().borders(Borders::ALL).title(title))
            .render(area, buf);
    } else {
        let lines = vec![
            Line::from("No active background job (idle)"),
            Line::from(Span::styled(
                "Press [s] to start scrub or [v] for read-only parity verification",
                fg_style(uc, Color::DarkGray),
            )),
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
    let is_nonraid = st.parity_scheme == ParityScheme::NonraidPq;

    let header = Row::new(vec![
        " ",
        "DISK",
        "ROLE",
        "HEALTH",
        "IOPS(R/W)",
        "BW(MiB/s)",
        "p50/p99(ms)",
        "INTENT",
        "QD",
        "ERRS",
        "MOUNT / IO",
    ])
    .style(Style::default().add_modifier(Modifier::BOLD));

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
            let role = if is_nonraid && m.role == MemberRole::Parity {
                match m.slot {
                    Some(0) => "parity-P",
                    Some(29) => "parity-Q",
                    _ => "parity",
                }
            } else {
                crate::cli::role_str(m.role)
            };
            let (health_str, health_color) = match m.health {
                DiskHealth::Healthy => ("● healthy".to_string(), Color::Green),
                DiskHealth::Rebuilding => ("↻ rebuilding".to_string(), Color::Cyan),
                DiskHealth::Failed => ("✖ failed".to_string(), Color::Red),
                DiskHealth::Absent => ("✖ absent".to_string(), Color::Red),
            };
            let p50 = rates.read_p50_us.or(rates.write_p50_us);
            let p99 = match (rates.read_p99_us, rates.write_p99_us) {
                (Some(a), Some(b)) => Some(a.max(b)),
                (a, b) => a.or(b),
            };
            let intent = if m.role == MemberRole::Parity {
                if st.intent_degraded_members.contains(&m.name) {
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
            } else {
                snap.vdevs
                    .iter()
                    .find(|v| v.name == m.name)
                    .and_then(|v| v.mounts.first())
                    .map(|mnt| mnt.mountpoint.clone())
                    .unwrap_or_else(|| "(unmnt)".into())
            };
            let spark = render_spark_str(&pool.disk_bw_sparkline(i, 7), 7);
            let row_style = if selected {
                Style::default().add_modifier(Modifier::REVERSED)
            } else {
                Style::default()
            };
            Row::new(vec![
                Cell::from(if selected { ">" } else { " " }),
                Cell::from(m.name.clone()),
                Cell::from(role),
                Cell::from(health_str).style(fg_style(state.use_color, health_color)),
                Cell::from(format!("{:>3}/{:>3}", rates.read_iops, rates.write_iops)),
                Cell::from(format!(
                    "{}/{}",
                    bps_to_mib_str(rates.read_bps),
                    bps_to_mib_str(rates.write_bps)
                )),
                Cell::from(format!(
                    "{}/{}",
                    opt_us_to_ms(p50, RenderStyle::PLAIN),
                    opt_us_to_ms(p99, RenderStyle::PLAIN)
                )),
                Cell::from(intent),
                Cell::from(m.metrics.inflight.to_string()),
                Cell::from(errs.to_string()).style(if errs > 0 {
                    fg_style(state.use_color, Color::Red)
                } else {
                    Style::default()
                }),
                Cell::from(format!("{mount_label} {spark}")),
            ])
            .style(row_style)
        })
        .collect();

    let table = Table::new(
        rows,
        [
            Constraint::Length(1),
            Constraint::Length(6),
            Constraint::Length(8),
            Constraint::Length(13),
            Constraint::Length(9),
            Constraint::Length(12),
            Constraint::Length(11),
            Constraint::Length(7),
            Constraint::Length(4),
            Constraint::Length(5),
            Constraint::Min(14),
        ],
    )
    .header(header)
    .block(
        Block::default()
            .borders(Borders::ALL)
            .title(" DISKS (↑/↓ select · Enter histogram drill-down) "),
    );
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
            hist_ref.read.merge(&hist_ref.write)
        })
        .unwrap_or_default();

    let vdev_note = snap
        .vdevs
        .iter()
        .find(|v| v.name == member.name)
        .map(|v| {
            let sym = v
                .symlink_path
                .as_deref()
                .map(|s| format!(" · {s}"))
                .unwrap_or_default();
            format!(" · {}{sym}", v.bdev_path)
        })
        .unwrap_or_default();
    let title = format!(
        " DRILL-DOWN: {} ({}{vdev_note}) ",
        member.name,
        if member.dev_path.is_empty() {
            "no device"
        } else {
            member.dev_path.as_str()
        }
    );
    let last_err = member
        .metrics
        .last_error
        .map(|e| format!("{:?} @ {}", e.op, human_bytes(e.offset)))
        .unwrap_or_else(|| "none".into());
    let lines = vec![
        Line::from(format!(
            "LatencyHist (cumulative, {} ops): {}",
            human_count(combined.count),
            render_hist_bars(&combined)
        )),
        Line::from(format!(
            "Totals: dev {} R ({}) / {} W ({}) · flushes {} · last_error: {}",
            human_count(member.metrics.dev_reads),
            human_bytes(member.metrics.dev_read_bytes),
            human_count(member.metrics.dev_writes),
            human_bytes(member.metrics.dev_write_bytes),
            human_count(member.metrics.dev_flushes),
            last_err
        )),
    ];
    Paragraph::new(lines)
        .block(Block::default().borders(Borders::ALL).title(title))
        .render(area, buf);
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
    let text = if let Some(ref notice) = state.footer_notice {
        format!(" {notice}")
    } else if pool.peer_read_only {
        format!(" {}", super::state::READ_ONLY_NOTICE)
    } else {
        " [↑/↓] Disk  [Enter] Drill-down  [1/2/3] 30s/60s/120s  [p] Pause  [c] Cancel  [s] Scrub  [e] Filter  [Tab] Pool  [q] Quit ".into()
    };
    let style = if pool.peer_read_only
        || state
            .footer_notice
            .as_deref()
            .is_some_and(|n| n.contains("read-only"))
    {
        fg_style(state.use_color, Color::Yellow)
    } else {
        fg_style(state.use_color, Color::DarkGray)
    };
    Paragraph::new(Span::styled(text, style)).render(area, buf);
}

fn render_confirm_modal(use_color: bool, prompt: &str, area: Rect, buf: &mut Buffer) {
    let w = (prompt.len() as u16 + 8).clamp(36, area.width.saturating_sub(4));
    let h = 5u16;
    let x = area.x + area.width.saturating_sub(w) / 2;
    let y = area.y + area.height.saturating_sub(h) / 2;
    let modal_rect = Rect::new(x, y, w, h);
    Clear.render(modal_rect, buf);
    Paragraph::new(vec![
        Line::from(""),
        Line::from(Span::styled(
            format!("  {prompt}"),
            fg_style(use_color, Color::Yellow).add_modifier(Modifier::BOLD),
        )),
    ])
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

    #[test]
    fn render_hist_bars_includes_high_latency_buckets_16_to_23() {
        let mut hist = LatencyHist::default();
        // Samples in buckets 16 (100 ms), 19 (1 s), and 23 (10 s overflow).
        hist.record_us(100_000);
        hist.record_us(1_000_000);
        hist.record_us(10_000_000);
        assert_eq!(hist.buckets[14], 0);
        assert_eq!(hist.buckets[15], 0);
        let rendered = render_hist_bars(&hist);
        assert!(
            rendered.contains(">=16ms"),
            "expected high-latency samples in buckets 16..23 to render under >=16ms, got: {rendered}"
        );
    }
}
