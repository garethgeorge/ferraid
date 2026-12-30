use std::fmt::Write as _;
use std::path::Path;

use ferraid_core::array::{DiskHealth, OpKind, ScrubReport};
use ferraid_core::meta::{MemberRole, MemberState};
use ferraid_proto::rpc::{FailureReason, StatusInfo};
use ferraid_proto::status::{
    ArrayState, ArrayStatus, CompletedJob, JobOutcome, JobTerminalState, LastSweepSummary,
    LiveJobSnapshot, OpProgress, PoolWarning, StatusOutcome,
};
use ferraid_proto::telemetry::{ArrayLiveTotals, LatencyHist, write_amp_x100};

use super::{
    Align, RenderStyle, Table, bps_to_mib_str, clamped_dirty_bytes, format_event_line,
    format_write_amp, human_bytes, human_count, human_duration_ms, human_rate, opt_us_to_ms,
    parity_coding_label, progress_bar, visible_len,
};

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

// ---- Modern one-shot status view -------------------------------------------

pub(super) fn format_errs_compact(r: u64, w: u64, i: u64, style: RenderStyle) -> String {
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

fn format_last_sweep_line(sw: &LastSweepSummary, style: RenderStyle) -> String {
    let op = sw.op.name();
    let dur = human_duration_ms(sw.duration_ms);
    let ts_s = sw.finished_at_unix_ms / 1_000;
    let detail = match &sw.terminal {
        JobTerminalState::Failed { message } => {
            format!("{} failed ({message})", style.badge_fail())
        }
        JobTerminalState::Cancelled | JobTerminalState::Interrupted => {
            format!(
                "{} {} (clean {}, {dur})",
                style.badge_warn(),
                sw.terminal.as_str(),
                human_bytes(sw.clean_bytes)
            )
        }
        JobTerminalState::Succeeded => match sw.op {
            OpKind::Verify if sw.mismatched_bytes > 0 => format!(
                "{} {} mismatched (clean {}, {dur})",
                style.badge_warn(),
                human_bytes(sw.mismatched_bytes),
                human_bytes(sw.clean_bytes)
            ),
            OpKind::Verify => format!(
                "{} ok (clean {}, 0 mismatches, {dur})",
                style.badge_ok(),
                human_bytes(sw.clean_bytes)
            ),
            OpKind::Scrub if sw.repaired_parity > 0 => {
                let bytes_part = if sw.repaired_bytes > 0 {
                    format!(" / {}", human_bytes(sw.repaired_bytes))
                } else {
                    String::new()
                };
                format!(
                    "{} ok (clean {}, {} repaired{bytes_part}, {dur})",
                    style.badge_ok(),
                    human_bytes(sw.clean_bytes),
                    sw.repaired_parity
                )
            }
            _ => format!(
                "{} ok (clean {}, 0 repaired, {dur})",
                style.badge_ok(),
                human_bytes(sw.clean_bytes)
            ),
        },
    };
    format!("last-sweep: {op} {detail}  finished_unix={ts_s}")
}

fn format_pool_box(
    out: &mut String,
    info: &StatusInfo,
    socket: &Path,
    outcome: StatusOutcome,
    style: RenderStyle,
) {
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
        ArrayState::Healthy if outcome == StatusOutcome::NeedsAttention => {
            (style.badge_warn(), style.amber("healthy (warnings)"))
        }
        ArrayState::Healthy => (style.badge_ok(), style.green("healthy")),
        ArrayState::Degraded => (style.badge_warn(), style.amber("degraded")),
        ArrayState::Rebuilding if has_failed_member => {
            (style.badge_run(), style.cyan("rebuilding (degraded)"))
        }
        ArrayState::Rebuilding => (style.badge_run(), style.cyan("rebuilding")),
        ArrayState::Resyncing => (style.badge_run(), style.cyan("resyncing")),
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

    let dirty_bytes = clamped_dirty_bytes(st.dirty_regions, st.region_size, st.parity_cover);
    let dirty_unit = if st.dirty_regions == 1 {
        "region"
    } else {
        "regions"
    };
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
        "guid: {}  meta: {meta_desc}  dirty: {} {dirty_unit} ({}){intent_note}  worker: pid {}",
        st.array_guid.short_hex(),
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
        }) if report.mismatched_bytes > 0 => format!(
            "  verified: {} {} mismatched",
            style.badge_warn(),
            human_bytes(report.mismatched_bytes)
        ),
        Some(v) => format!(
            "  verified: {} ok (0 mismatches, {})",
            style.badge_ok(),
            human_duration_ms(v.duration_ms)
        ),
        None => String::new(),
    };
    let line2 = format!(
        "intent-settle: {idle_str}{verify_part}  sock: {}",
        style.dim(&socket.display().to_string())
    );
    let line3 = info
        .last_sweep
        .as_ref()
        .map(|sw| format_last_sweep_line(sw, style));

    let min_inner = 90usize;
    let mut inner_w = min_inner
        .max(visible_len(&title_left) + visible_len(&title_right) + 6)
        .max(visible_len(&line1) + 2)
        .max(visible_len(&line2) + 2);
    if let Some(ref l3) = line3 {
        inner_w = inner_w.max(visible_len(l3) + 2);
    }

    if style.unicode {
        let fill = inner_w.saturating_sub(visible_len(&title_left) + visible_len(&title_right) + 4);
        let dashes: String = std::iter::repeat_n('─', fill.max(1)).collect();
        let _ = writeln!(
            out,
            "╭─ {title_left} {} {title_right} ─╮",
            style.dim(&dashes)
        );
        for body in [Some(&line1), Some(&line2), line3.as_ref()]
            .into_iter()
            .flatten()
        {
            let pad = inner_w.saturating_sub(visible_len(body) + 1);
            let _ = writeln!(out, "│ {body}{}│", " ".repeat(pad));
        }
        let bottom: String = std::iter::repeat_n('─', inner_w + 1).collect();
        let _ = writeln!(out, "╰{bottom}╯");
    } else {
        let _ = writeln!(out, "{title_left}  |  {title_right}");
        let _ = writeln!(out, "  {line1}");
        let _ = writeln!(out, "  {line2}");
        if let Some(ref l3) = line3 {
            let _ = writeln!(out, "  {l3}");
        }
    }
}

const fn max_op_label_width() -> usize {
    let mut w = 0;
    let mut i = 0;
    while i < OpKind::ALL.len() {
        let len = OpKind::ALL[i].label().len();
        if len > w {
            w = len;
        }
        i += 1;
    }
    w
}

const OP_LABEL_WIDTH: usize = max_op_label_width();

fn format_attention_job(job: &CompletedJob) -> String {
    let label = job.kind().label();
    if let Some(msg) = job.error_message() {
        return format!("last {label} failed: {msg}");
    }
    if matches!(job.terminal, JobTerminalState::Cancelled) {
        return format!("last {label} cancelled before completion");
    }
    if matches!(job.terminal, JobTerminalState::Interrupted) {
        return format!("last {label} interrupted before completion");
    }
    match &job.outcome {
        JobOutcome::Verify { report } if report.mismatched_bytes > 0 => {
            format!(
                "last {label} found {} mismatched",
                human_bytes(report.mismatched_bytes)
            )
        }
        JobOutcome::Rebuild { report, .. } if report.read_errors > 0 => {
            format!(
                "last {label} encountered {} survivor read error(s)",
                report.read_errors
            )
        }
        JobOutcome::SyncParity { report, .. } if report.failed_disks > 0 => {
            format!(
                "last {label} left {} parity disk(s) failed during sync",
                report.failed_disks
            )
        }
        JobOutcome::SyncParity { report, .. } if report.read_errors > 0 => {
            format!(
                "last {label} encountered {} survivor read error(s)",
                report.read_errors
            )
        }
        JobOutcome::Clear { report, .. } if report.failed_disks > 0 => {
            format!(
                "last {label} left {} disk(s) failed during clearing",
                report.failed_disks
            )
        }
        JobOutcome::Resync { report } if report.unrecoverable_bytes > 0 => {
            format!(
                "last {label} left {} unrecoverable",
                human_bytes(report.unrecoverable_bytes)
            )
        }
        _ => format!("last {label} needs attention"),
    }
}

fn collect_warning_lines(st: &ArrayStatus) -> Vec<String> {
    let mut lines: Vec<String> = st.warnings.iter().map(ToString::to_string).collect();

    for member in &st.intent_degraded_members {
        let covered = st
            .warnings
            .iter()
            .any(|w| matches!(w, PoolWarning::IntentDegraded { disk, .. } if disk == member));
        if !covered {
            lines.push(format!("intent degraded on {member}"));
        }
    }

    let (active_r, active_w, active_i) = st.active_member_errors();
    if active_r.saturating_add(active_w).saturating_add(active_i) > 0 {
        lines.push(format!(
            "active member IO errors: {active_r} R / {active_w} W / {active_i} I"
        ));
    }

    for m in &st.members {
        if m.health == DiskHealth::ClearingFailed {
            lines.push(format!(
                "{} failed during online clearing (withheld from ublk; run `ferraid down` and `ferraid disk remove {}`)",
                m.label(),
                m.label()
            ));
        }
        if m.state == MemberState::Failed
            && (st.state == ArrayState::Healthy || m.health == DiskHealth::Healthy)
        {
            lines.push(format!(
                "{} marked failed in config (live health: {})",
                m.label(),
                m.health.name()
            ));
        }
    }

    for kind in OpKind::ALL {
        if let Some(job) = st.last_job(kind)
            && job.is_attention_worthy()
        {
            lines.push(format_attention_job(job));
        }
    }

    lines
}

fn write_op(out: &mut String, op: &OpProgress, region_size: u64, style: RenderStyle) {
    let p = op.progress();
    let (done_b, total_b) = op.byte_progress(region_size);
    let pct = op.pct();
    let mut tail = String::new();
    if op.paused {
        tail.push_str(&format!("  {}", style.amber("[PAUSED]")));
    } else if op.rate.bytes_per_sec > 0 {
        tail.push_str(&format!("  {}/s", human_bytes(op.rate.bytes_per_sec)));
        if let Some(eta_ms) = op.rate.eta_ms {
            tail.push_str(&format!("  ETA {}", human_duration_ms(eta_ms)));
        }
    } else if op.elapsed_ms > 500 && done_b > 0 {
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
    if let Some(mm) = op.mismatched_bytes()
        && mm > 0
    {
        tail.push_str(&format!("  ({} mismatched)", human_bytes(mm)));
    }
    let _ = writeln!(
        out,
        "  {} {:<OP_LABEL_WIDTH$} {}  {:>3}%  {} / {}  elapsed {}{}",
        style.badge_run(),
        p.kind.label(),
        progress_bar(pct, 22, style),
        pct,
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
        "{indent}repaired parity at offset(s) {}{more}",
        idx.join(", ")
    );
}

fn write_completed_job(out: &mut String, prefix: &str, job: &CompletedJob, style: RenderStyle) {
    let dur = human_duration_ms(job.duration_ms);
    let lbl = job.kind().label();
    let cont_pad = " ".repeat(OP_LABEL_WIDTH + 1);
    let badge = if job.is_failed() {
        style.badge_fail()
    } else if job.is_attention_worthy() {
        style.badge_warn()
    } else {
        style.badge_ok()
    };
    let write_byte_terminal = |out: &mut String,
                               subj: &str,
                               p: ferraid_core::array::Progress,
                               ok_detail: String,
                               fail_hint: Option<&str>| {
        match &job.terminal {
            JobTerminalState::Failed { message } => {
                let _ = writeln!(
                    out,
                    "{prefix}{badge} {lbl:<OP_LABEL_WIDTH$} {subj} -- FAILED after {dur} ({} of {}): {message}",
                    human_bytes(p.cursor),
                    human_bytes(p.total)
                );
                if let Some(hint) = fail_hint {
                    let _ = writeln!(out, "{prefix}{cont_pad}{hint}");
                }
            }
            JobTerminalState::Cancelled | JobTerminalState::Interrupted => {
                let _ = writeln!(
                    out,
                    "{prefix}{badge} {lbl:<OP_LABEL_WIDTH$} {subj} -- {} after {dur} ({} of {})",
                    job.terminal.as_str(),
                    human_bytes(p.cursor),
                    human_bytes(p.total)
                );
            }
            JobTerminalState::Succeeded => {
                let _ = writeln!(
                    out,
                    "{prefix}{badge} {lbl:<OP_LABEL_WIDTH$} {subj} -- ok: {ok_detail}"
                );
            }
        }
    };
    match &job.outcome {
        JobOutcome::Resync { report } => {
            if let Some(e) = job.error_message() {
                let _ = writeln!(
                    out,
                    "{prefix}{badge} {lbl:<OP_LABEL_WIDTH$} FAILED after {dur} ({} of {} regions): {e}",
                    report.progress.cursor, report.progress.total
                );
            } else if report.was_clean {
                let _ = writeln!(
                    out,
                    "{prefix}{badge} {lbl:<OP_LABEL_WIDTH$} clean shutdown, nothing to sync (checked in {dur})"
                );
            } else {
                let unrec = if report.unrecoverable_bytes > 0 {
                    format!(
                        ", {} UNRECOVERABLE",
                        human_bytes(report.unrecoverable_bytes)
                    )
                } else {
                    String::new()
                };
                let _ = writeln!(
                    out,
                    "{prefix}{badge} {lbl:<OP_LABEL_WIDTH$} synced {} dirty region(s), {} rewritten{unrec}, in {dur}",
                    report.progress.cursor,
                    human_bytes(report.bytes_rewritten)
                );
            }
        }
        JobOutcome::Scrub { report } => {
            let p = report.progress;
            if let Some(e) = job.error_message() {
                let _ = writeln!(
                    out,
                    "{prefix}{badge} {lbl:<OP_LABEL_WIDTH$} FAILED after {dur} ({} of {} checked): {e}",
                    human_bytes(p.cursor),
                    human_bytes(p.total)
                );
            } else {
                let aborted = if job.is_aborted() { " (aborted)" } else { "" };
                let _ = writeln!(
                    out,
                    "{prefix}{badge} {lbl:<OP_LABEL_WIDTH$} {} checked, {} parity repaired{aborted}, in {dur}",
                    human_bytes(p.total),
                    report.repaired_parity
                );
            }
            write_scrub_repairs(out, &format!("{prefix}{cont_pad}"), report);
        }
        JobOutcome::Verify { report } => {
            let p = report.progress;
            if let Some(e) = job.error_message() {
                let _ = writeln!(
                    out,
                    "{prefix}{badge} {lbl:<OP_LABEL_WIDTH$} FAILED after {dur} ({} of {} checked): {e}",
                    human_bytes(p.cursor),
                    human_bytes(p.total)
                );
            } else {
                let aborted = if job.is_aborted() { " (aborted)" } else { "" };
                let _ = writeln!(
                    out,
                    "{prefix}{badge} {lbl:<OP_LABEL_WIDTH$} {} checked, {} clean, {} mismatched{aborted}, in {dur}",
                    human_bytes(p.total),
                    human_bytes(report.clean_bytes),
                    human_bytes(report.mismatched_bytes)
                );
            }
        }
        JobOutcome::Rebuild {
            disk,
            guid,
            dev_path,
            report,
        } => {
            let member = ferraid_core::meta::format_member_display_opt(disk, *guid);
            let bytes = job.bytes_rebuilt().unwrap_or(0);
            let errs = if report.read_errors > 0 {
                format!(" ({} read errors reconstructed around)", report.read_errors)
            } else {
                String::new()
            };
            write_byte_terminal(
                out,
                &format!("{member} onto {dev_path}"),
                report.progress,
                format!(
                    "{} in {dur} ({}){errs}",
                    human_bytes(bytes),
                    human_rate(bytes, job.duration_ms)
                ),
                Some("re-run replace with a fresh device"),
            );
        }
        JobOutcome::SyncParity {
            disks,
            guid,
            dev_path,
            report,
        } => {
            let member = ferraid_core::meta::format_member_display_opt(disks, *guid);
            let subj = match dev_path {
                Some(dev) => format!("{member} onto {dev}"),
                None => member,
            };
            let bytes = job.bytes_rebuilt().unwrap_or(0);
            let errs = if report.read_errors > 0 {
                format!(" ({} read errors reconstructed around)", report.read_errors)
            } else {
                String::new()
            };
            write_byte_terminal(
                out,
                &subj,
                report.progress,
                format!(
                    "{} in {dur} ({}){errs}",
                    human_bytes(bytes),
                    human_rate(bytes, job.duration_ms)
                ),
                None,
            );
        }
        JobOutcome::Clear { disks, report } => {
            let labels = if disks.is_empty() {
                "data"
            } else {
                disks.as_str()
            };
            let failed = if report.failed_disks > 0 {
                format!(", {} failed", report.failed_disks)
            } else {
                String::new()
            };
            write_byte_terminal(
                out,
                labels,
                report.progress,
                format!(
                    "{} ({} promoted{failed}) in {dur}",
                    human_bytes(report.progress.total),
                    report.promoted_disks
                ),
                None,
            );
        }
        JobOutcome::IdleClear { .. } => {
            if let Some(e) = job.error_message() {
                let _ = writeln!(
                    out,
                    "{prefix}{badge} {lbl:<OP_LABEL_WIDTH$} FAILED after {dur}: {e}"
                );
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
    format_pool_box(&mut out, info, socket, outcome, style);

    // 2. WARNINGS section (unified: PoolWarnings + non-PoolWarning attention triggers)
    let warning_lines = collect_warning_lines(st);
    if !warning_lines.is_empty() {
        let _ = writeln!(out);
        let _ = writeln!(
            out,
            "{}",
            style.amber(&format!("WARNINGS (exit code {})", outcome.code()))
        );
        for line in &warning_lines {
            let _ = writeln!(out, "  {} {line}", style.badge_warn());
        }
    }

    // 3. ARRAY IO (cumulative)
    let mut cum_guest_lat = LatencyHist::default();
    for v in &info.vdevs {
        cum_guest_lat.merge_in_place(&v.guest_lat);
    }
    let mut cum_dev_lat = LatencyHist::default();
    let mut cum_flush_lat = LatencyHist::default();
    for os in &info.disk_os {
        cum_dev_lat.merge_in_place(&os.lat.dev_combined_hist());
        cum_flush_lat.merge_in_place(&os.lat.data.flush);
        cum_flush_lat.merge_in_place(&os.lat.parity.flush);
    }
    let amp_x100 = write_amp_x100(
        st.stats.guest_write_bytes,
        st.stats.dev_write_bytes,
        st.stats.intent_write_bytes,
    );
    let amp_str = match amp_x100 {
        Some(x100) => format!("   amp: {} (incl. bg)", format_write_amp(x100)),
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
        "  flush     {:>6} ops{:<44}lat p50/p99: {} / {} ms",
        human_count(st.stats.dev_flushes),
        "",
        opt_us_to_ms(cum_flush_lat.p50_us(), style),
        opt_us_to_ms(cum_flush_lat.p99_us(), style),
    );
    let retired = st.retired_errors_total();
    let retired_note = if retired > 0 {
        format!(" ({retired} retired)")
    } else {
        String::new()
    };
    let _ = writeln!(
        out,
        "  intent    {:>6} W ({})   errors: {} R / {} W / {} I{retired_note}",
        human_count(st.stats.intent_writes),
        human_bytes(st.stats.intent_write_bytes),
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
            "PARTUUID",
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
                    .ops
                    .iter()
                    .find_map(|op| match &op.snapshot {
                        LiveJobSnapshot::Rebuild(r) if r.target == m.dref => {
                            let suffix = if op.paused { " (paused)" } else { "" };
                            Some(format!(" {}%{suffix}", op.pct()))
                        }
                        _ => None,
                    })
                    .unwrap_or_default();
                format!(
                    "{} {}",
                    style.badge_run(),
                    style.cyan(&format!("{}{pct}", m.health.name()))
                )
            }
            DiskHealth::Syncing => {
                let text = if let Some((op, r)) = st.ops.iter().find_map(|op| match &op.snapshot {
                    LiveJobSnapshot::SyncParity(r) => Some((op, r)),
                    _ => None,
                }) {
                    if r.includes_target(m.dref) {
                        let suffix = if op.paused { " (paused)" } else { "" };
                        format!("syncing {}%{suffix}", op.pct())
                    } else {
                        "syncing (queued)".to_string()
                    }
                } else if st
                    .ops
                    .iter()
                    .any(|op| matches!(op.snapshot, LiveJobSnapshot::Rebuild(_)))
                {
                    "syncing (queued)".to_string()
                } else {
                    m.health.name().to_string()
                };
                format!("{} {}", style.badge_run(), style.cyan(&text))
            }
            DiskHealth::Clearing => {
                let pct = st
                    .op(OpKind::Clear)
                    .map(|op| format!(" {}%", op.pct()))
                    .unwrap_or_default();
                format!(
                    "{} {}",
                    style.badge_run(),
                    style.cyan(&format!("{}{pct}", m.health.name()))
                )
            }
            DiskHealth::ClearingFailed => {
                format!("{} {}", style.badge_fail(), style.red("clearing-failed"))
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
        let partuuid = m.guid.short_hex().to_string();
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
            partuuid,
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
                "    {branch} {}: last error {} @ {} ({errno_s}{age})",
                m.display_name(),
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
        let reason = if st.state == ArrayState::Resyncing {
            "waiting for startup parity resync"
        } else if st
            .members
            .iter()
            .any(|m| m.role == MemberRole::Data && m.health == DiskHealth::Clearing)
        {
            "data disks are still clearing"
        } else {
            "attaching ublk devices"
        };
        let _ = writeln!(out, "  (none published -- {reason})");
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
    let withheld_clearing: Vec<String> = st
        .members
        .iter()
        .filter(|m| {
            m.role == MemberRole::Data
                && (m.state == MemberState::Clearing
                    || matches!(m.health, DiskHealth::Clearing | DiskHealth::ClearingFailed))
                && !info.vdevs.iter().any(|v| v.label == m.label())
        })
        .map(|m| m.label())
        .collect();
    if !withheld_clearing.is_empty() {
        let _ = writeln!(
            out,
            "  {}",
            style.dim(&format!(
                "(withheld from ublk until clearing completes: {})",
                withheld_clearing.join(", ")
            ))
        );
    }

    // 6. ACTIVE JOBS
    let _ = writeln!(out);
    let _ = writeln!(out, "{}", style.bold("ACTIVE JOBS"));
    if st.ops.is_empty() {
        let _ = writeln!(out, "  idle");
    } else {
        for op in &st.ops {
            write_op(&mut out, op, st.region_size, style);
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
            write_completed_job(&mut out, "  ", job, style);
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
        Some(x) => format_write_amp(x),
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
            (format!("{}:{}%", p.kind.name(), op.pct()), eta_s)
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
