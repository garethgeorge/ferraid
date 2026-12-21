use std::fmt::Write as _;
use std::io::Write;
use std::path::{Path, PathBuf};

use anyhow::Result;
use ferraid_control::control::errors::ExitClass;
use ferraid_control::control::ipc::{self, IpcClient};
use ferraid_control::control::pool_service::resolve_live_pool;
use ferraid_datapath::disk::pool_lock::resolve_run_dir;

use crate::output::CommandOutcome;
use crate::render::{self, RenderStyle};

/// Shared boot-aware event cursor for `ferraid events --follow` and `ferraid top`.
#[derive(Debug, Clone, Default)]
pub(crate) struct EventCursor {
    cursor: Option<u64>,
    last_boot_id: Option<u64>,
}

/// Outcome of advancing [`EventCursor`] with one [`ipc::EventsReply`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct EventCursorStep {
    pub(crate) boot_changed: bool,
    pub(crate) had_new_events: bool,
    pub(crate) missed: u64,
}

impl EventCursor {
    pub(crate) fn new(since: Option<u64>) -> Self {
        Self {
            cursor: since,
            last_boot_id: None,
        }
    }

    pub(crate) fn seq(&self) -> Option<u64> {
        self.cursor
    }

    #[cfg(test)]
    pub(crate) fn boot_id(&self) -> Option<u64> {
        self.last_boot_id
    }

    #[cfg(any(feature = "tui", test))]
    pub(crate) fn observe_boot_id(&mut self, boot_id: u64) {
        if self.last_boot_id.is_some_and(|prev| prev != boot_id) {
            self.cursor = None;
        }
        self.last_boot_id = Some(boot_id);
    }

    pub(crate) fn advance(&mut self, reply: &ipc::EventsReply) -> EventCursorStep {
        if self.last_boot_id.is_some_and(|prev| prev != reply.boot_id) {
            self.last_boot_id = Some(reply.boot_id);
            let had_stale_cursor = self.cursor.is_some();
            self.cursor = None;
            if had_stale_cursor {
                return EventCursorStep {
                    boot_changed: true,
                    had_new_events: false,
                    missed: 0,
                };
            }
        } else {
            self.last_boot_id = Some(reply.boot_id);
        }
        let prev_cursor = self.cursor;
        let max_event_seq = reply.events.last().map_or(0, |e| e.seq);
        let next_seq = reply.latest_seq.max(max_event_seq);
        let new_cursor = Some(self.cursor.unwrap_or(0).max(next_seq));
        let had_new_events = !reply.events.is_empty() && new_cursor != prev_cursor;
        self.cursor = new_cursor;
        EventCursorStep {
            boot_changed: false,
            had_new_events,
            missed: reply.missed,
        }
    }
}

// ---- `ferraid events` ------------------------------------------------------

#[allow(clippy::too_many_arguments)]
pub fn cmd_events(
    pool: Option<&str>,
    follow: bool,
    since: Option<u64>,
    limit: Option<usize>,
    json: bool,
    style: RenderStyle,
    run_dir: Option<&Path>,
    host_config_dirs: &[PathBuf],
) -> Result<CommandOutcome> {
    let run_dir = resolve_run_dir(run_dir);
    let target = resolve_live_pool(pool, true, &run_dir, host_config_dirs)?;

    if follow {
        let mut out = std::io::stdout();
        let mut err = std::io::stderr();
        let class = cmd_events_follow_with_polls(
            &target.admin_sock,
            &target.mon_sock,
            since,
            json,
            style,
            None,
            &mut out,
            &mut err,
        )?;
        return Ok(CommandOutcome::AlreadyEmitted(class));
    }

    let reply =
        IpcClient::read_only(&target.admin_sock, &target.mon_sock).events(since, limit, None)?;
    let mut human = String::new();
    if reply.events.is_empty() {
        let _ = writeln!(human, "(no events; latest seq #{})", reply.latest_seq);
    } else {
        for ev in &reply.events {
            let _ = writeln!(human, "{}", render::format_event_line(ev, None, style));
        }
    }
    CommandOutcome::ok(
        human,
        &serde_json::json!({
            "latest_seq": reply.latest_seq,
            "events": reply.events,
        }),
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn cmd_events_follow_with_polls<W1: Write, W2: Write>(
    admin_sock: &Path,
    mon_sock: &Path,
    since: Option<u64>,
    json: bool,
    style: RenderStyle,
    max_polls: Option<usize>,
    out: &mut W1,
    err: &mut W2,
) -> Result<ExitClass> {
    let client = IpcClient::connect_read_only(admin_sock, mon_sock)?;
    let mut cursor = EventCursor::new(since);
    let mut polls: usize = 0;

    loop {
        if let Some(max) = max_polls
            && polls >= max
        {
            break;
        }
        let reply = match client.events(cursor.seq(), None, Some(15_000)) {
            Ok(r) => r,
            Err(e) if e.is_closed(polls > 0) => break,
            Err(e) => return Err(e.into()),
        };
        polls += 1;

        let step = cursor.advance(&reply);
        if step.boot_changed {
            continue;
        }

        if step.missed > 0 && !json {
            writeln!(
                err,
                "warning: missed {} event(s) (event ring wrapped)",
                step.missed
            )?;
            err.flush()?;
        }

        for ev in &reply.events {
            if json {
                writeln!(out, "{}", serde_json::to_string(ev)?)?;
            } else {
                writeln!(out, "{}", render::format_event_line(ev, None, style))?;
            }
        }
        out.flush()?;
    }
    Ok(ExitClass::Ok)
}
