//! Control-socket RPC clients: `stop`, `status` (both the per-pool RPC form
//! and the offline scan listing), `fail`, `replace`, `reattach`, `scrub`.
//! Rendering lives in [`crate::render`]; this module owns the RPC round
//! trips and the watch loops.

use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use anyhow::Result;
use ferraid_common::array::OpKind;
use ferraid_common::rpc::{RpcRequest, RpcResponse, StatusInfo};
use ferraid_common::status::OpProgress;

use crate::cli::{guid_short, resolve_socket, role_str, scan_dir_or_default, state_str};
use crate::render::{
    self, ProgressReporter, human_bytes, human_duration_ms, human_rate, stdout_is_tty,
};
use crate::{discovery, ipc};

/// How long a watch loop keeps retrying `Status` after the daemon stops
/// answering before it gives up with "outcome unknown".
const VANISH_GRACE: Duration = Duration::from_secs(5);

pub fn cmd_stop(socket: &Path) -> Result<()> {
    match ipc::request(socket, &RpcRequest::Stop)? {
        RpcResponse::Stopping => {
            // Wait for the daemon to finish draining/settling and close its
            // socket. Bound exceeds `SETTLE_TIMEOUT` (300 s) so a busy settle
            // does not spuriously time out `ferraidd stop`.
            for _ in 0..1600 {
                if ipc::request(socket, &RpcRequest::Ping).is_err() {
                    println!("stopped");
                    return Ok(());
                }
                std::thread::sleep(Duration::from_millis(200));
            }
            anyhow::bail!("daemon acknowledged stop but is still running");
        }
        other => anyhow::bail!("unexpected response: {other:?}"),
    }
}

/// One `Status` round trip.
fn fetch_status(socket: &Path) -> Result<StatusInfo> {
    match ipc::request(socket, &RpcRequest::Status)? {
        RpcResponse::Status(info) => Ok(info),
        RpcResponse::Error { message } => anyhow::bail!("{message}"),
        other => anyhow::bail!("unexpected response: {other:?}"),
    }
}

/// `Status` for a watch loop: retries connection errors for [`VANISH_GRACE`]
/// (daemon restarting / socket briefly gone) before failing with an
/// "outcome unknown" error instead of a raw connect error.
fn fetch_status_watch(socket: &Path) -> Result<StatusInfo> {
    let deadline = Instant::now() + VANISH_GRACE;
    loop {
        match ipc::request(socket, &RpcRequest::Status) {
            Ok(RpcResponse::Status(info)) => return Ok(info),
            Ok(RpcResponse::Error { message }) => anyhow::bail!("{message}"),
            Ok(other) => anyhow::bail!("unexpected response: {other:?}"),
            Err(e) => {
                if Instant::now() >= deadline {
                    anyhow::bail!(
                        "operation outcome unknown: the daemon stopped answering ({e:#}); \
                         the operation may still be running — re-check with `status`"
                    );
                }
                eprintln!("daemon not responding, retrying...");
                std::thread::sleep(Duration::from_millis(500));
            }
        }
    }
}

/// Watch-loop poll cadence: snappier on an interactive terminal, the
/// historical 2 s when output is piped/captured.
fn poll_interval() -> Duration {
    if stdout_is_tty() {
        Duration::from_secs(1)
    } else {
        Duration::from_secs(2)
    }
}

/// `status <pool>`: render the shared status document (or dump it as JSON).
/// Returns the process exit code: 0 healthy, 2 needs attention (honored for
/// `--json` as well as human output).
pub fn cmd_status_pool(socket: &Path, json: bool) -> Result<u8> {
    let info = fetch_status(socket)?;
    if json {
        println!("{}", serde_json::to_string_pretty(&info)?);
        return Ok(render::status_outcome(&info.status).code());
    }
    Ok(render::render_status(&info, socket).code())
}

/// Offline listing: scan for anchors, group them by array, and describe each
/// pool found (config members vs. devices present, daemon liveness).
pub fn cmd_status_offline(scan_dir: Option<PathBuf>, socket: Option<PathBuf>) -> Result<()> {
    let dir = scan_dir_or_default(scan_dir);
    let groups = discovery::scan_groups(&dir)?;
    if groups.is_empty() {
        println!("no ferraid pools found under {}", dir.display());
        return Ok(());
    }
    let mut first = true;
    for (guid, group) in groups {
        if !std::mem::take(&mut first) {
            println!();
        }
        let Some(meta) = &group.meta else {
            println!(
                "pool <unreadable config> (guid {}): {} member device(s) found but no \
                 valid config slot",
                guid_short(&guid.to_hex()),
                group.members.len()
            );
            continue;
        };
        println!(
            "pool {} (guid {}, config seqno {})",
            meta.array_name,
            guid_short(&guid.to_hex()),
            group.seqno
        );
        let sock = resolve_socket(&meta.array_name, socket.clone());
        let daemon = match ipc::request(&sock, &RpcRequest::Ping) {
            Ok(RpcResponse::Pong) => format!("running ({})", sock.display()),
            _ if sock.exists() => format!("socket present but not answering ({})", sock.display()),
            _ => "not running".to_string(),
        };
        println!("  daemon: {daemon}");
        for m in &meta.members {
            let found = group
                .members
                .iter()
                .find(|(_, a)| a.disk_guid == m.guid)
                .map(|(p, _)| p.display().to_string());
            println!(
                "  {} [{}] {} guid {}  {}",
                m.name,
                role_str(m.role),
                state_str(m.state),
                guid_short(&m.guid.to_hex()),
                found.unwrap_or_else(|| "(device not found)".to_string())
            );
        }
    }
    Ok(())
}

pub fn cmd_fail(socket: &Path, disk: &str) -> Result<()> {
    match ipc::request(
        socket,
        &RpcRequest::Fail {
            disk: disk.to_string(),
        },
    )? {
        RpcResponse::Ok => {
            println!("disk {disk} marked failed");
            println!(
                "  the array is now degraded — reads reconstruct via parity; \
                 `replace` or `reattach` {disk} to restore redundancy"
            );
            Ok(())
        }
        RpcResponse::Error { message } => anyhow::bail!("{message}"),
        other => anyhow::bail!("unexpected response: {other:?}"),
    }
}

pub fn cmd_replace(socket: &Path, old: &str, new: &Path, no_wait: bool) -> Result<()> {
    match ipc::request(
        socket,
        &RpcRequest::Replace {
            disk: old.to_string(),
            path: new.display().to_string(),
        },
    )? {
        RpcResponse::Ok => {}
        RpcResponse::Error { message } => anyhow::bail!("{message}"),
        other => anyhow::bail!("unexpected response: {other:?}"),
    }
    println!("rebuild of {old} onto {} started", new.display());
    watch_or_detach_rebuild(socket, no_wait)
}

pub fn cmd_reattach(socket: &Path, disk: &str, no_wait: bool) -> Result<()> {
    match ipc::request(
        socket,
        &RpcRequest::Reattach {
            disk: disk.to_string(),
        },
    )? {
        RpcResponse::Ok => {}
        RpcResponse::Error { message } => anyhow::bail!("{message}"),
        other => anyhow::bail!("unexpected response: {other:?}"),
    }
    println!("full rebuild of {disk} onto its recorded device started");
    watch_or_detach_rebuild(socket, no_wait)
}

/// The shared back half of `replace`/`reattach`: either detach immediately
/// (`--no-wait`) or poll the rebuild to completion, printing progress and the
/// final summary.
fn watch_or_detach_rebuild(socket: &Path, no_wait: bool) -> Result<()> {
    if no_wait {
        println!("poll `status` for progress and the outcome");
        return Ok(());
    }
    println!(
        "watching progress (Ctrl-C detaches; the rebuild keeps running in the daemon — \
         re-check with `status`)"
    );
    // The granule size (for byte-denominated rate/ETA) is array geometry —
    // fetch it once up front.
    let granule_size = fetch_status_watch(socket)?.status.granule_size;
    let mut reporter = ProgressReporter::new("rebuild", granule_size);
    let res = crate::array_target::poll_rebuild_to_completion(
        poll_interval(),
        || {
            let info = fetch_status_watch(socket)?;
            Ok((
                info.status.op(OpKind::Rebuild).copied(),
                info.status.last_rebuild.clone(),
            ))
        },
        |r: OpProgress| reporter.update(r.progress),
    );
    reporter.finish();
    let s = res?;
    let bytes = s.bytes_rebuilt(granule_size);
    println!("rebuild complete:");
    println!("  member:    {} (now on {})", s.disk, s.dev_path);
    println!(
        "  rebuilt:   {} granules, {}",
        s.report.progress.cursor,
        human_bytes(bytes)
    );
    if s.report.read_errors > 0 {
        println!(
            "  errors:    {} read error(s) on survivors during the rebuild \
             (reconstructed around; check `status` for per-disk counts)",
            s.report.read_errors
        );
    }
    println!(
        "  took:      {} ({})",
        human_duration_ms(s.duration_ms),
        human_rate(bytes, s.duration_ms)
    );
    Ok(())
}

pub fn cmd_scrub(socket: &Path, no_wait: bool) -> Result<()> {
    // The daemon accepts the scrub and replies immediately; progress and the
    // outcome are polled from `Status`.
    match ipc::request(socket, &RpcRequest::Scrub)? {
        RpcResponse::Ok => {}
        RpcResponse::Error { message } => anyhow::bail!("{message}"),
        other => anyhow::bail!("unexpected response: {other:?}"),
    }
    println!("scrub started");
    if no_wait {
        println!("poll `status` for progress and the outcome");
        return Ok(());
    }
    println!(
        "watching progress (Ctrl-C detaches; the scrub keeps running in the daemon — \
         re-check with `status`)"
    );
    let granule_size = fetch_status_watch(socket)?.status.granule_size;
    let mut reporter = ProgressReporter::new("scrub", granule_size);
    // Poll `Status` for progress and the outcome; the terminal invariant
    // (last_scrub recorded before the op clears) lives in the shared helper,
    // which also surfaces a failed scrub's error.
    let res = crate::array_target::poll_scrub_to_completion(
        poll_interval(),
        || {
            let info = fetch_status_watch(socket)?;
            Ok((
                info.status.op(OpKind::Scrub).copied(),
                info.status.last_scrub.clone(),
            ))
        },
        |s: OpProgress| reporter.update(s.progress),
    );
    reporter.finish();
    let summary = res?;
    println!("scrub complete:");
    println!("  checked:   {} granules", summary.report.progress.total);
    println!("  clean:     {}", summary.report.clean);
    println!("  repaired:  {} parity", summary.report.repaired_parity);
    render::print_scrub_repairs("  ", &summary);
    println!("  took:      {}", human_duration_ms(summary.duration_ms));
    Ok(())
}
