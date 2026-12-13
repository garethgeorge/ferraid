//! Operator-facing rendering: humanized units, the column-aligned table,
//! the in-place progress reporter for watch loops, and the full `status`
//! view. Everything here CONSUMES the shared `ferraid_common::status`
//! document — no field re-derivation, no state of its own beyond display.
//!
//! Output discipline: operator text goes to stdout via `println!`; TTY-only
//! affordances (the `\r`-rewritten progress line) degrade to plain periodic
//! lines when stdout is a pipe, so tests and logs see newline-delimited
//! output. No colors, no external deps.

use std::time::Instant;

use ferraid_common::array::{OpKind, OpUnit, Progress};
use ferraid_common::rpc::StatusInfo;
use ferraid_common::status::{
    ArrayState, ArrayStatus, OpProgress, RebuildSummary, RecoverySummary, ScrubSummary,
};

// ---- humanized units -------------------------------------------------------

/// `1536 → "1.5 KiB"`; whole bytes below 1 KiB.
pub(crate) fn human_bytes(b: u64) -> String {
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

/// `4200 → "4.2s"`, scaling through ms/s/min/h.
pub(crate) fn human_duration_ms(ms: u64) -> String {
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
    format!("{}h{:02}m", m / 60, m % 60)
}

/// Throughput over a wall-clock interval, e.g. `"121.9 MiB/s"`.
pub(crate) fn human_rate(bytes: u64, ms: u64) -> String {
    format!("{}/s", human_bytes(bytes.saturating_mul(1000) / ms.max(1)))
}

/// Compact counts: `1234 → "1.2K"`, `56_000_000 → "56.0M"`; sub-1000 plain.
pub(crate) fn human_count(n: u64) -> String {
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

// ---- table -----------------------------------------------------------------

/// Column alignment for [`Table`].
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Align {
    Left,
    Right,
}

/// A minimal column-aligning table: collect rows, compute per-column widths,
/// print with a two-space gutter under a two-space left indent.
pub(crate) struct Table {
    aligns: Vec<Align>,
    rows: Vec<Vec<String>>,
}

impl Table {
    /// `header` also fixes the column count; `aligns` may be shorter (missing
    /// columns default to left).
    pub(crate) fn new(header: &[&str], aligns: &[Align]) -> Self {
        let mut t = Self {
            aligns: (0..header.len())
                .map(|i| aligns.get(i).copied().unwrap_or(Align::Left))
                .collect(),
            rows: Vec::new(),
        };
        t.row(header.iter().map(|s| s.to_string()).collect());
        t
    }

    pub(crate) fn row(&mut self, cells: Vec<String>) {
        self.rows.push(cells);
    }

    pub(crate) fn print(&self) {
        let cols = self.aligns.len();
        let mut widths = vec![0usize; cols];
        for row in &self.rows {
            for (i, c) in row.iter().enumerate().take(cols) {
                widths[i] = widths[i].max(c.chars().count());
            }
        }
        for row in &self.rows {
            let mut line = String::from("  ");
            for (i, c) in row.iter().enumerate() {
                let pad = widths.get(i).copied().unwrap_or(0);
                let cell = match self.aligns.get(i) {
                    Some(Align::Right) => format!("{c:>pad$}"),
                    _ => format!("{c:<pad$}"),
                };
                line.push_str(&cell);
                if i + 1 < row.len() {
                    line.push_str("  ");
                }
            }
            println!("{}", line.trim_end());
        }
    }
}

// ---- progress --------------------------------------------------------------

/// A fixed-width `[####....]` bar.
fn bar(pct: u8) -> String {
    const CELLS: usize = 22;
    let filled = (pct as usize * CELLS) / 100;
    let mut s = String::with_capacity(CELLS + 2);
    s.push('[');
    for i in 0..CELLS {
        s.push(if i < filled { '#' } else { '.' });
    }
    s.push(']');
    s
}

/// Smoothed throughput from the last few `(Instant, units)` samples.
pub(crate) struct RateEstimator {
    samples: std::collections::VecDeque<(Instant, u64)>,
}

impl RateEstimator {
    const WINDOW: usize = 8;

    pub(crate) fn new() -> Self {
        Self {
            samples: std::collections::VecDeque::new(),
        }
    }

    pub(crate) fn observe(&mut self, units: u64) {
        self.samples.push_back((Instant::now(), units));
        while self.samples.len() > Self::WINDOW {
            self.samples.pop_front();
        }
    }

    /// Units per second over the sample window, if it spans real time.
    pub(crate) fn per_sec(&self) -> Option<f64> {
        let (t0, u0) = self.samples.front()?;
        let (t1, u1) = self.samples.back()?;
        let dt = t1.duration_since(*t0).as_secs_f64();
        if dt < 0.5 || u1 <= u0 {
            return None;
        }
        Some((u1 - u0) as f64 / dt)
    }

    pub(crate) fn eta_ms(&self, remaining_units: u64) -> Option<u64> {
        let rate = self.per_sec()?;
        Some(((remaining_units as f64 / rate) * 1000.0) as u64)
    }
}

/// One live progress line for a watch loop. On a TTY it rewrites itself in
/// place (`\r` + clear-to-EOL); on a pipe it prints one plain line per
/// update — exactly the historical periodic output.
pub(crate) struct ProgressReporter {
    label: &'static str,
    /// Bytes per progress unit (granule/region size) for rate/ETA display;
    /// 0 = report rates in units instead of bytes.
    unit_bytes: u64,
    tty: bool,
    rate: RateEstimator,
    wrote_line: bool,
}

pub(crate) fn stdout_is_tty() -> bool {
    // Safety: fd 1 is always valid for the life of the process.
    unsafe { libc::isatty(1) == 1 }
}

impl ProgressReporter {
    pub(crate) fn new(label: &'static str, unit_bytes: u64) -> Self {
        Self {
            label,
            unit_bytes,
            tty: stdout_is_tty(),
            rate: RateEstimator::new(),
            wrote_line: false,
        }
    }

    /// Render one progress sample.
    pub(crate) fn update(&mut self, p: Progress) {
        self.rate.observe(p.cursor);
        let mut tail = String::new();
        if let Some(ups) = self.rate.per_sec() {
            if self.unit_bytes > 0 {
                tail.push_str(&format!(
                    "   {}",
                    human_rate((ups * self.unit_bytes as f64) as u64, 1000)
                ));
            } else {
                tail.push_str(&format!("   {ups:.0}/s"));
            }
            if let Some(eta) = self.rate.eta_ms(p.total.saturating_sub(p.cursor)) {
                tail.push_str(&format!("   ETA {}", human_duration_ms(eta)));
            }
        }
        if self.tty {
            use std::io::Write;
            print!(
                "\r\x1b[K{} {:>3}% {} {}/{} {}{}",
                self.label,
                p.pct(),
                bar(p.pct()),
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

    /// End the in-place line (TTY) so summary output starts on a fresh line.
    pub(crate) fn finish(&mut self) {
        if self.tty && self.wrote_line {
            println!();
        }
    }
}

// ---- status view -----------------------------------------------------------

/// What the `status` command learned, for the process exit code: `0` when
/// healthy, `2` when the array needs operator attention.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum StatusOutcome {
    Healthy,
    NeedsAttention,
}

impl StatusOutcome {
    pub(crate) fn code(self) -> u8 {
        match self {
            StatusOutcome::Healthy => 0,
            StatusOutcome::NeedsAttention => 2,
        }
    }
}

/// Whether the document warrants exit code 2: any non-healthy state, failed
/// or config-failed member, recorded op error (including idle-clear errors),
/// unrecoverable recovery granules, or accumulated IO errors.
fn needs_attention(st: &ArrayStatus) -> bool {
    st.state != ArrayState::Healthy
        || st
            .members
            .iter()
            .any(|m| m.state == ferraid_common::meta::MemberState::Failed)
        || st.stats.read_errors + st.stats.write_errors > 0
        || st.last_rebuild.as_ref().is_some_and(|r| r.error.is_some())
        || st.last_scrub.as_ref().is_some_and(|s| s.error.is_some())
        || st
            .last_recovery
            .as_ref()
            .is_some_and(|r| r.error.is_some() || r.report.unrecoverable_granules > 0)
        || st
            .last_idle_clear
            .as_ref()
            .is_some_and(|c| c.error.is_some())
}

/// Exit-code classification for `status` (shared by human rendering and
/// `--json` output so both honor the exit-code 2 monitoring contract).
pub(crate) fn status_outcome(st: &ArrayStatus) -> StatusOutcome {
    if needs_attention(st) {
        StatusOutcome::NeedsAttention
    } else {
        StatusOutcome::Healthy
    }
}

/// Render one in-flight op line pair for the `operations` section.
fn print_op(op: &OpProgress, granule_size: u64, region_size: u64) {
    let p = op.progress;
    let unit_bytes = match p.unit {
        OpUnit::Granules => granule_size,
        OpUnit::Regions => region_size,
    };
    let done_b = p.cursor.saturating_mul(unit_bytes);
    let total_b = p.total.saturating_mul(unit_bytes);
    // Average rate/ETA from the daemon-stamped elapsed time (a one-shot
    // snapshot has no second sample to differentiate against).
    let mut tail = String::new();
    if op.elapsed_ms > 500 && p.cursor > 0 {
        tail.push_str(&format!("   {}", human_rate(done_b, op.elapsed_ms)));
        let remaining = total_b.saturating_sub(done_b);
        let eta_ms = (remaining as f64 / (done_b as f64 / op.elapsed_ms as f64)) as u64;
        tail.push_str(&format!("   ETA {}", human_duration_ms(eta_ms)));
    }
    if let Some(repaired) = op.repaired_parity
        && repaired > 0
    {
        tail.push_str(&format!("   ({repaired} parity repaired)"));
    }
    if let Some(errs) = op.read_errors
        && errs > 0
    {
        tail.push_str(&format!("   ({errs} read errors)"));
    }
    println!(
        "  {:<8} {:>3}%  {}  {} / {}   elapsed {}{}",
        p.kind.name(),
        p.pct(),
        bar(p.pct()),
        human_bytes(done_b),
        human_bytes(total_b),
        human_duration_ms(op.elapsed_ms),
        tail
    );
}

pub(crate) fn print_recovery_summary(prefix: &str, r: &RecoverySummary) {
    if let Some(e) = &r.error {
        println!(
            "{prefix}recovery  FAILED after {} ({} of {} regions): {e}",
            human_duration_ms(r.duration_ms),
            r.report.progress.cursor,
            r.report.progress.total
        );
    } else if r.report.was_clean {
        println!(
            "{prefix}recovery  clean shutdown, nothing to sync (checked in {})",
            human_duration_ms(r.duration_ms)
        );
    } else {
        let unrec = if r.report.unrecoverable_granules > 0 {
            format!(
                ", {} UNRECOVERABLE granule(s)",
                r.report.unrecoverable_granules
            )
        } else {
            String::new()
        };
        println!(
            "{prefix}recovery  synced {} dirty region(s), {} granule(s) rewritten{unrec}, in {}",
            r.report.progress.cursor,
            r.report.granules_rewritten,
            human_duration_ms(r.duration_ms)
        );
    }
}

pub(crate) fn print_scrub_recent(prefix: &str, s: &ScrubSummary) {
    let p = s.report.progress;
    if let Some(e) = &s.error {
        println!(
            "{prefix}scrub     FAILED after {} ({} of {} granules checked): {e}",
            human_duration_ms(s.duration_ms),
            p.cursor,
            p.total
        );
    } else {
        println!(
            "{prefix}scrub     {} granules checked, {} parity repaired, in {}",
            human_count(p.total),
            s.report.repaired_parity,
            human_duration_ms(s.duration_ms)
        );
    }
    print_scrub_repairs(&format!("{prefix}          "), s);
}

/// The bounded WHERE sample: repaired granule indices, `… and N more`.
pub(crate) fn print_scrub_repairs(indent: &str, s: &ScrubSummary) {
    if s.report.repairs.items.is_empty() {
        return;
    }
    let idx: Vec<String> = s
        .report
        .repairs
        .items
        .iter()
        .map(|g| g.to_string())
        .collect();
    let more = if s.report.repairs.dropped > 0 {
        format!(" … and {} more", s.report.repairs.dropped)
    } else {
        String::new()
    };
    println!(
        "{indent}repaired parity at granule(s) {}{more}",
        idx.join(", ")
    );
}

pub(crate) fn print_rebuild_recent(prefix: &str, r: &RebuildSummary, granule_size: u64) {
    let p = r.report.progress;
    let bytes = r.bytes_rebuilt(granule_size);
    match &r.error {
        Some(e) => {
            println!(
                "{prefix}rebuild   {} onto {} — FAILED after {} ({} of {} granules): {e}",
                r.disk,
                r.dev_path,
                human_duration_ms(r.duration_ms),
                p.cursor,
                p.total
            );
            println!("{prefix}          re-run replace with a fresh device");
        }
        None => {
            let errs = if r.report.read_errors > 0 {
                format!(
                    " ({} read errors reconstructed around)",
                    r.report.read_errors
                )
            } else {
                String::new()
            };
            println!(
                "{prefix}rebuild   {} onto {} — ok: {} in {} ({}){errs}",
                r.disk,
                r.dev_path,
                human_bytes(bytes),
                human_duration_ms(r.duration_ms),
                human_rate(bytes, r.duration_ms)
            );
        }
    }
}

/// The whole online `status <pool>` view. Returns the exit-code outcome.
pub(crate) fn render_status(info: &StatusInfo, socket: &std::path::Path) -> StatusOutcome {
    let st = &info.status;
    let guid_short = crate::cli::guid_short(&st.array_guid.to_hex());

    println!("POOL    {:<24} STATE   {}", st.array_name, st.state.name());
    println!(
        "guid    {guid_short}   daemon v{} up {}   config seqno {}",
        info.version,
        human_duration_ms(info.uptime_secs * 1000),
        st.config_seqno
    );
    println!("socket  {}", socket.display());
    let data = st
        .members
        .iter()
        .filter(|m| m.role == ferraid_common::meta::MemberRole::Data)
        .count();
    let parity = st.members.len() - data;
    println!(
        "layout  {data} data + {parity} parity   granule {}   intent region {}   parity cover {}",
        human_bytes(st.granule_size),
        human_bytes(st.region_size),
        human_bytes(st.parity_cover)
    );
    println!(
        "dirty   {} intent regions (auto-cleared once write-idle)",
        st.dirty_regions
    );

    println!();
    println!("disks");
    let mut t = Table::new(
        &[
            "NAME", "ROLE", "HEALTH", "SIZE", "READS", "WRITES", "ERRORS", "GUID", "DEVICE",
        ],
        &[
            Align::Left,
            Align::Left,
            Align::Left,
            Align::Right,
            Align::Right,
            Align::Right,
            Align::Right,
            Align::Left,
            Align::Left,
        ],
    );
    for m in &st.members {
        let mut health = m.health.name().to_string();
        if m.health == ferraid_common::array::DiskHealth::Rebuilding
            && let Some(op) = st.op(OpKind::Rebuild)
        {
            health.push_str(&format!(" ({}%)", op.progress.pct()));
        }
        if m.state == ferraid_common::meta::MemberState::Failed
            && !matches!(
                m.health,
                ferraid_common::array::DiskHealth::Failed
                    | ferraid_common::array::DiskHealth::Absent
            )
        {
            health.push_str(" [config: failed]");
        }
        let device = if m.dev_path.is_empty() {
            "(no device)".to_string()
        } else {
            m.dev_path.clone()
        };
        t.row(vec![
            m.name.clone(),
            crate::cli::role_str(m.role).to_string(),
            health,
            if m.size_bytes == 0 {
                "—".to_string()
            } else {
                human_bytes(m.size_bytes)
            },
            human_count(m.metrics.reads),
            human_count(m.metrics.writes),
            (m.metrics.read_errors + m.metrics.write_errors).to_string(),
            crate::cli::guid_short(&m.guid.to_hex()),
            device,
        ]);
    }
    t.print();

    println!();
    println!("volumes");
    if info.vdevs.is_empty() {
        println!("  (none published — the array is still recovering)");
    } else {
        let mut t = Table::new(
            &["NAME", "SIZE", "DEVICE", "MOUNT"],
            &[Align::Left, Align::Right, Align::Left, Align::Left],
        );
        for (i, v) in info.vdevs.iter().enumerate() {
            let mount = info
                .vdev_mounts
                .get(i)
                .filter(|m| !m.is_empty())
                .cloned()
                .unwrap_or_else(|| "(not mounted)".to_string());
            t.row(vec![
                v.name.clone(),
                human_bytes(v.size_bytes),
                v.bdev_path.clone(),
                mount,
            ]);
        }
        t.print();
    }

    println!();
    println!("operations");
    if st.ops.is_empty() {
        println!("  idle");
    } else {
        for op in &st.ops {
            print_op(op, st.granule_size, st.region_size);
        }
    }

    println!();
    println!(
        "lifetime (since daemon start, {} ago)",
        human_duration_ms(info.uptime_secs * 1000)
    );
    println!(
        "  io               {} reads, {} writes",
        human_count(st.stats.reads),
        human_count(st.stats.writes)
    );
    println!(
        "  io errors        {} read, {} write",
        st.stats.read_errors, st.stats.write_errors
    );
    println!(
        "  degraded reads   {} (served via parity reconstruction)",
        human_count(st.stats.degraded_reads)
    );
    println!(
        "  reconstructed    {} granules (degraded reads + rebuild + scrub repair)",
        human_count(st.stats.reconstructed_granules)
    );
    let failed_now = st
        .members
        .iter()
        .filter(|m| {
            matches!(
                m.health,
                ferraid_common::array::DiskHealth::Failed
                    | ferraid_common::array::DiskHealth::Absent
            )
        })
        .count();
    println!(
        "  disk failures    {} event(s) ({failed_now} member(s) currently failed)",
        st.stats.disks_failed
    );

    let idle_clear_err = st.last_idle_clear.as_ref().filter(|c| c.error.is_some());
    if st.last_recovery.is_some()
        || st.last_scrub.is_some()
        || st.last_rebuild.is_some()
        || idle_clear_err.is_some()
    {
        println!();
        println!("recent");
        if let Some(r) = &st.last_recovery {
            print_recovery_summary("  ", r);
        }
        if let Some(s) = &st.last_scrub {
            print_scrub_recent("  ", s);
        }
        if let Some(r) = &st.last_rebuild {
            print_rebuild_recent("  ", r, st.granule_size);
        }
        if let Some(c) = idle_clear_err
            && let Some(e) = &c.error
        {
            println!(
                "  idle-clr  FAILED after {}: {e}",
                human_duration_ms(c.duration_ms)
            );
        }
    }

    status_outcome(st)
}

#[cfg(test)]
mod tests {
    use super::*;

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
    }

    fn base_status() -> ArrayStatus {
        ArrayStatus {
            array_name: "tank".into(),
            array_guid: ferraid_common::meta::Guid([1; 32]),
            config_seqno: 1,
            state: ArrayState::Healthy,
            stats: ferraid_common::array::ArrayStats::default(),
            dirty_regions: 0,
            members: Vec::new(),
            ops: Vec::new(),
            last_rebuild: None,
            last_scrub: None,
            last_recovery: None,
            last_idle_clear: None,
            granule_size: 4096,
            region_size: 16384,
            parity_cover: 1 << 20,
            metadata_mode: Default::default(),
            parity_scheme: Default::default(),
            read_only: false,
            intent_degraded_members: Vec::new(),
            config_redundancy_warning: None,
        }
    }

    #[test]
    fn status_outcome_flags_idle_clear_error_and_unrecoverable_granules() {
        let ok = base_status();
        assert_eq!(status_outcome(&ok), StatusOutcome::Healthy);
        assert_eq!(status_outcome(&ok).code(), 0);

        let mut with_idle_err = base_status();
        with_idle_err.last_idle_clear = Some(ferraid_common::status::IdleClearSummary {
            cleared_regions: 0,
            duration_ms: 12,
            error: Some("transient write error".into()),
        });
        assert_eq!(
            status_outcome(&with_idle_err),
            StatusOutcome::NeedsAttention
        );
        assert_eq!(status_outcome(&with_idle_err).code(), 2);

        let mut with_unrec = base_status();
        with_unrec.last_recovery = Some(RecoverySummary {
            report: ferraid_common::array::RecoveryReport {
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
            duration_ms: 5,
            error: None,
        });
        assert_eq!(status_outcome(&with_unrec), StatusOutcome::NeedsAttention);
        assert_eq!(status_outcome(&with_unrec).code(), 2);
    }
}
