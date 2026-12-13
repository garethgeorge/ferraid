//! Operator-facing rendering: humanized units, the column-aligned table,
//! the in-place progress reporter for watch loops, the online `status` view,
//! and the offline pool-listing view. Everything here CONSUMES the shared
//! `ferraid_common::status` / `ferraid_common::meta` documents — no field
//! re-derivation, no state of its own beyond display.
//!
//! Output discipline: operator text goes to stdout via `println!`; TTY-only
//! affordances (the `\r`-rewritten progress line) degrade to plain periodic
//! lines when stdout is a pipe, so tests and logs see newline-delimited
//! output. No colors, no external deps.

use std::fmt::Write as _;
use std::time::Instant;

use ferraid_common::array::{OpKind, OpUnit, Progress};
use ferraid_common::meta::{ArrayMeta, Guid, MemberRole, MetadataMode, ParityScheme};
use ferraid_common::rpc::StatusInfo;
use ferraid_common::status::{
    ArrayState, ArrayStatus, OpProgress, RebuildSummary, RecoverySummary, ScrubSummary,
};

use crate::discovery::PoolLocality;

// ---- enum display helpers --------------------------------------------------

pub(crate) fn metadata_mode_str(mode: MetadataMode) -> &'static str {
    match mode {
        MetadataMode::TailAll => "tail-all",
        MetadataMode::ParityMeta => "parity-meta",
        MetadataMode::OffArray => "off-array",
    }
}

pub(crate) fn parity_scheme_str(scheme: ParityScheme) -> &'static str {
    match scheme {
        ParityScheme::Native => "native",
        ParityScheme::NonraidPq => "nonraid-pq",
    }
}

pub(crate) fn pool_locality_str(locality: PoolLocality) -> &'static str {
    match locality {
        PoolLocality::Local => "local",
        PoolLocality::Foreign => "FOREIGN (not imported)",
    }
}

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
/// render with a two-space gutter under a two-space left indent.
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

    pub(crate) fn write_to(&self, out: &mut String) {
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
            let _ = writeln!(out, "{}", line.trim_end());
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
/// or config-failed member, degraded off-array intent log, recorded op error
/// (including idle-clear errors), unrecoverable recovery granules, or
/// accumulated IO errors.
///
/// Note: `config_redundancy_warning` (`SingleOffArrayCopy`) is an advisory
/// non-fatal warning per Design 01 §2.3 and does not by itself force exit 2.
fn needs_attention(st: &ArrayStatus) -> bool {
    st.state != ArrayState::Healthy
        || !st.intent_degraded_members.is_empty()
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

/// Render one in-flight op line for the `operations` section.
fn write_op(out: &mut String, op: &OpProgress, granule_size: u64, region_size: u64) {
    let p = op.progress();
    let unit_bytes = match p.unit {
        OpUnit::Granules => granule_size,
        OpUnit::Regions => region_size,
    };
    let done_b = p.cursor.saturating_mul(unit_bytes);
    let total_b = p.total.saturating_mul(unit_bytes);
    let mut tail = String::new();
    if op.paused {
        tail.push_str("   [PAUSED]");
    } else if op.rate.bytes_per_sec > 0 {
        tail.push_str(&format!("   {}/s", human_bytes(op.rate.bytes_per_sec)));
        if let Some(eta_ms) = op.rate.eta_ms {
            tail.push_str(&format!("   ETA {}", human_duration_ms(eta_ms)));
        }
    } else if op.elapsed_ms > 500 && p.cursor > 0 {
        tail.push_str(&format!("   {}", human_rate(done_b, op.elapsed_ms)));
        let remaining = total_b.saturating_sub(done_b);
        let eta_ms = (remaining as f64 / (done_b as f64 / op.elapsed_ms as f64)) as u64;
        tail.push_str(&format!("   ETA {}", human_duration_ms(eta_ms)));
    }
    if let Some(repaired) = op.repaired_parity()
        && repaired > 0
    {
        tail.push_str(&format!("   ({repaired} parity repaired)"));
    }
    if let Some(errs) = op.read_errors()
        && errs > 0
    {
        tail.push_str(&format!("   ({errs} read errors)"));
    }
    if let Some(mm) = op.mismatched_granules()
        && mm > 0
    {
        tail.push_str(&format!("   ({mm} mismatches)"));
    }
    let _ = writeln!(
        out,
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

fn write_recovery_summary(out: &mut String, prefix: &str, r: &RecoverySummary) {
    if let Some(e) = &r.error {
        let _ = writeln!(
            out,
            "{prefix}recovery  FAILED after {} ({} of {} regions): {e}",
            human_duration_ms(r.duration_ms),
            r.report.progress.cursor,
            r.report.progress.total
        );
    } else if r.report.was_clean {
        let _ = writeln!(
            out,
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
        let _ = writeln!(
            out,
            "{prefix}recovery  synced {} dirty region(s), {} granule(s) rewritten{unrec}, in {}",
            r.report.progress.cursor,
            r.report.granules_rewritten,
            human_duration_ms(r.duration_ms)
        );
    }
}

fn write_scrub_recent(out: &mut String, prefix: &str, s: &ScrubSummary) {
    let p = s.report.progress;
    if let Some(e) = &s.error {
        let _ = writeln!(
            out,
            "{prefix}scrub     FAILED after {} ({} of {} granules checked): {e}",
            human_duration_ms(s.duration_ms),
            p.cursor,
            p.total
        );
    } else {
        let _ = writeln!(
            out,
            "{prefix}scrub     {} granules checked, {} parity repaired, in {}",
            human_count(p.total),
            s.report.repaired_parity,
            human_duration_ms(s.duration_ms)
        );
    }
    write_scrub_repairs(out, &format!("{prefix}          "), s);
}

fn write_scrub_repairs(out: &mut String, indent: &str, s: &ScrubSummary) {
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
    let _ = writeln!(
        out,
        "{indent}repaired parity at granule(s) {}{more}",
        idx.join(", ")
    );
}

/// The bounded WHERE sample: repaired granule indices, `… and N more`.
pub(crate) fn print_scrub_repairs(indent: &str, s: &ScrubSummary) {
    let mut out = String::new();
    write_scrub_repairs(&mut out, indent, s);
    print!("{out}");
}

fn write_rebuild_recent(out: &mut String, prefix: &str, r: &RebuildSummary, granule_size: u64) {
    let p = r.report.progress;
    let bytes = r.bytes_rebuilt(granule_size);
    match &r.error {
        Some(e) => {
            let _ = writeln!(
                out,
                "{prefix}rebuild   {} onto {} — FAILED after {} ({} of {} granules): {e}",
                r.disk,
                r.dev_path,
                human_duration_ms(r.duration_ms),
                p.cursor,
                p.total
            );
            let _ = writeln!(out, "{prefix}          re-run replace with a fresh device");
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
            let _ = writeln!(
                out,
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

/// Render the online `status <pool>` view into a [`String`] alongside its
/// exit-code [`StatusOutcome`].
pub(crate) fn format_status(
    info: &StatusInfo,
    socket: &std::path::Path,
) -> (String, StatusOutcome) {
    let mut out = String::new();
    let st = &info.status;
    let guid_short = crate::cli::guid_short(&st.array_guid.to_hex());
    let ro_tag = if st.read_only { " [READ-ONLY]" } else { "" };

    let _ = writeln!(
        out,
        "POOL    {:<24} STATE   {}{ro_tag}",
        st.array_name,
        st.state.name()
    );
    let _ = writeln!(
        out,
        "guid    {guid_short}   daemon v{} up {}   config seqno {}",
        info.version,
        human_duration_ms(info.uptime_secs * 1000),
        st.config_seqno
    );
    let _ = writeln!(
        out,
        "mode    {}   scheme {}",
        metadata_mode_str(st.metadata_mode),
        parity_scheme_str(st.parity_scheme)
    );
    let _ = writeln!(out, "socket  {}", socket.display());
    let data = st
        .members
        .iter()
        .filter(|m| m.role == MemberRole::Data)
        .count();
    let parity = st.members.len() - data;
    let _ = writeln!(
        out,
        "layout  {data} data + {parity} parity   granule {}   intent region {}   parity cover {}",
        human_bytes(st.granule_size),
        human_bytes(st.region_size),
        human_bytes(st.parity_cover)
    );
    let _ = writeln!(
        out,
        "dirty   {} intent regions (auto-cleared once write-idle)",
        st.dirty_regions
    );

    if !st.intent_degraded_members.is_empty() {
        let _ = writeln!(out);
        let _ = writeln!(
            out,
            "WARNING: off-array intent log degraded on parity member(s): {} \
             (unclean crash will require a full parity resync)",
            st.intent_degraded_members.join(", ")
        );
    }
    if let Some(ref warn) = st.config_redundancy_warning {
        let _ = writeln!(out);
        let _ = writeln!(out, "WARNING: {warn}");
    }

    let _ = writeln!(out);
    let _ = writeln!(out, "disks");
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
            health.push_str(&format!(" ({}%)", op.progress().pct()));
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
            human_count(m.metrics.dev_reads),
            human_count(m.metrics.dev_writes),
            (m.metrics.read_errors + m.metrics.write_errors).to_string(),
            crate::cli::guid_short(&m.guid.to_hex()),
            device,
        ]);
    }
    t.write_to(&mut out);

    let _ = writeln!(out);
    let _ = writeln!(out, "volumes");
    if info.vdevs.is_empty() {
        let _ = writeln!(out, "  (none published — the array is still recovering)");
    } else {
        let mut t = Table::new(
            &["NAME", "SIZE", "DEVICE", "MOUNT"],
            &[Align::Left, Align::Right, Align::Left, Align::Left],
        );
        for v in &info.vdevs {
            let mount = if v.mounts.is_empty() {
                "(not mounted)".to_string()
            } else {
                v.mounts
                    .iter()
                    .map(|m| m.mountpoint.as_str())
                    .collect::<Vec<_>>()
                    .join(", ")
            };
            t.row(vec![
                v.name.clone(),
                human_bytes(v.size_bytes),
                v.bdev_path.clone(),
                mount,
            ]);
        }
        t.write_to(&mut out);
    }

    let _ = writeln!(out);
    let _ = writeln!(out, "operations");
    if st.ops.is_empty() {
        let _ = writeln!(out, "  idle");
    } else {
        for op in &st.ops {
            write_op(&mut out, op, st.granule_size, st.region_size);
        }
    }

    let _ = writeln!(out);
    let _ = writeln!(
        out,
        "lifetime (since daemon start, {} ago)",
        human_duration_ms(info.uptime_secs * 1000)
    );
    let _ = writeln!(
        out,
        "  io               {} reads, {} writes",
        human_count(st.stats.dev_reads),
        human_count(st.stats.dev_writes)
    );
    let _ = writeln!(
        out,
        "  io errors        {} read, {} write",
        st.stats.read_errors, st.stats.write_errors
    );
    let _ = writeln!(
        out,
        "  degraded reads   {} (served via parity reconstruction)",
        human_count(st.stats.degraded_reads)
    );
    let _ = writeln!(
        out,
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
    let _ = writeln!(
        out,
        "  disk failures    {} event(s) ({failed_now} member(s) currently failed)",
        st.stats.disks_failed
    );

    let idle_clear_err = st.last_idle_clear.as_ref().filter(|c| c.error.is_some());
    if st.last_recovery.is_some()
        || st.last_scrub.is_some()
        || st.last_rebuild.is_some()
        || idle_clear_err.is_some()
    {
        let _ = writeln!(out);
        let _ = writeln!(out, "recent");
        if let Some(r) = &st.last_recovery {
            write_recovery_summary(&mut out, "  ", r);
        }
        if let Some(s) = &st.last_scrub {
            write_scrub_recent(&mut out, "  ", s);
        }
        if let Some(r) = &st.last_rebuild {
            write_rebuild_recent(&mut out, "  ", r, st.granule_size);
        }
        if let Some(c) = idle_clear_err
            && let Some(e) = &c.error
        {
            let _ = writeln!(
                out,
                "  idle-clr  FAILED after {}: {e}",
                human_duration_ms(c.duration_ms)
            );
        }
    }

    (out, status_outcome(st))
}

/// The whole online `status <pool>` view. Returns the exit-code outcome.
pub(crate) fn render_status(info: &StatusInfo, socket: &std::path::Path) -> StatusOutcome {
    let (rendered, outcome) = format_status(info, socket);
    print!("{rendered}");
    outcome
}

// ---- offline pool listing view ---------------------------------------------

/// Inputs for formatting one discovered pool in offline `ferraidd status`.
pub(crate) struct OfflinePoolView<'a> {
    pub(crate) array_guid: Guid,
    pub(crate) meta: &'a ArrayMeta,
    pub(crate) seqno: u64,
    pub(crate) locality: PoolLocality,
    pub(crate) daemon: &'a str,
    pub(crate) config_redundancy_warning: Option<&'a str>,
    /// Resolved device display string per member GUID (`None` if not located).
    pub(crate) member_paths: &'a std::collections::BTreeMap<Guid, String>,
}

/// Format one offline pool entry (showing `metadata_mode`, `parity_scheme`,
/// `locality`, `ferraidd import` hint when `Foreign`, parity epochs, and any
/// `SingleOffArrayCopy` warning).
pub(crate) fn format_offline_pool(view: &OfflinePoolView<'_>) -> String {
    let mut out = String::new();
    let meta = view.meta;
    let _ = writeln!(
        out,
        "pool {} (guid {}, config seqno {})",
        meta.array_name,
        crate::cli::guid_short(&view.array_guid.to_hex()),
        view.seqno
    );
    let _ = writeln!(
        out,
        "  mode: {}   scheme: {}   locality: {}",
        metadata_mode_str(meta.metadata_mode),
        parity_scheme_str(meta.parity_scheme),
        pool_locality_str(view.locality)
    );
    if view.locality == PoolLocality::Foreign && meta.metadata_mode != MetadataMode::TailAll {
        let _ = writeln!(
            out,
            "  hint: foreign pool not registered locally — run `ferraidd import {}` to import it",
            meta.array_name
        );
    }
    let _ = writeln!(out, "  daemon: {}", view.daemon);
    if let Some(warn) = view.config_redundancy_warning {
        let _ = writeln!(out, "  WARNING: {warn}");
    }
    for m in &meta.members {
        let found = view.member_paths.get(&m.guid).cloned().unwrap_or_else(|| {
            if meta.metadata_mode == MetadataMode::TailAll || m.role == MemberRole::Parity {
                "(device not found)".to_string()
            } else {
                "(zero-touch identity)".to_string()
            }
        });
        let epoch_tag = if m.role == MemberRole::Parity {
            format!(" epoch={}", m.parity_epoch)
        } else {
            String::new()
        };
        let _ = writeln!(
            out,
            "  {} [{}] {}{epoch_tag} guid {}  {found}",
            m.name,
            crate::cli::role_str(m.role),
            crate::cli::state_str(m.state),
            crate::cli::guid_short(&m.guid.to_hex()),
        );
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use ferraid_common::meta::{ARRAY_META_FORMAT_V2, MemberMeta, MemberState};
    use std::collections::BTreeMap;
    use std::path::Path;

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
            last_verify: None,
            last_recovery: None,
            last_idle_clear: None,
            granule_size: 4096,
            region_size: 16384,
            parity_cover: 1 << 20,
            metadata_mode: Default::default(),
            metadata: Default::default(),
            parity_scheme: Default::default(),
            read_only: false,
            intent_degraded: false,
            intent_degraded_members: Vec::new(),
            warnings: Vec::new(),
            config_redundancy_warning: None,
        }
    }

    fn wrap_info(status: ArrayStatus) -> StatusInfo {
        StatusInfo {
            version: "0.1.0".into(),
            pid: 1,
            boot_id: 1,
            uptime_secs: 42,
            status,
            array_totals: Default::default(),
            disk_os: Vec::new(),
            vdevs: Vec::new(),
            recent_events: Vec::new(),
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

    #[test]
    fn render_status_surfaces_mode_scheme_read_only_and_banners() {
        let mut st = base_status();
        st.metadata_mode = MetadataMode::OffArray;
        st.parity_scheme = ParityScheme::NonraidPq;
        st.read_only = true;
        st.config_redundancy_warning = Some("SingleOffArrayCopy: add --config-mirror".into());

        // SingleOffArrayCopy alone is non-fatal (exit 0) when array is otherwise healthy.
        let (text, outcome) =
            format_status(&wrap_info(st.clone()), Path::new("/run/ferraid/tank.sock"));
        assert_eq!(outcome, StatusOutcome::Healthy);
        assert!(text.contains("STATE   healthy [READ-ONLY]"), "got:\n{text}");
        assert!(
            text.contains("mode    off-array   scheme nonraid-pq"),
            "got:\n{text}"
        );
        assert!(
            text.contains("WARNING: SingleOffArrayCopy: add --config-mirror"),
            "got:\n{text}"
        );

        // intent_degraded_members renders a prominent banner AND exits 2 (NeedsAttention).
        st.intent_degraded_members = vec!["p0".into(), "p1".into()];
        let (text2, outcome2) = format_status(&wrap_info(st), Path::new("/run/ferraid/tank.sock"));
        assert_eq!(outcome2, StatusOutcome::NeedsAttention);
        assert_eq!(outcome2.code(), 2);
        assert!(
            text2.contains("WARNING: off-array intent log degraded on parity member(s): p0, p1"),
            "got:\n{text2}"
        );
    }

    #[test]
    fn render_offline_pool_displays_foreign_hint_epochs_and_warning() {
        let meta = ArrayMeta {
            format_version: ARRAY_META_FORMAT_V2,
            metadata_mode: MetadataMode::ParityMeta,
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
            config_redundancy_warning: Some("SingleOffArrayCopy: no backup mirror"),
            member_paths: &paths,
        });
        assert!(text.contains("pool nomad (guid aaaaaaaaaaaa…, config seqno 7)"));
        assert!(
            text.contains("mode: parity-meta   scheme: native   locality: FOREIGN (not imported)")
        );
        assert!(text.contains("ferraidd import nomad"));
        assert!(text.contains("p0 [parity] ok epoch=3"));
        assert!(text.contains("WARNING: SingleOffArrayCopy"));
    }
}
