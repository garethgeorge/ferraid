//! Control-socket RPC clients: `stop`, `status` (both the per-pool RPC form
//! and the offline scan listing), `fail`, `replace`, `reattach`, `scrub` —
//! and their printing.

use std::path::{Path, PathBuf};

use anyhow::Result;
use ferraid_common::rpc::{RebuildInfo, RpcRequest, RpcResponse, ScrubInfo};

use crate::cli::{guid_short, resolve_socket, role_str, scan_dir_or_default, state_str};
use crate::{discovery, ipc};

/// `1536 → "1.5 KiB"`; whole bytes below 1 KiB.
fn human_bytes(b: u64) -> String {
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
fn human_duration_ms(ms: u64) -> String {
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
fn human_rate(bytes: u64, ms: u64) -> String {
    format!("{}/s", human_bytes(bytes.saturating_mul(1000) / ms.max(1)))
}

pub fn cmd_stop(socket: &Path) -> Result<()> {
    match ipc::request(socket, &RpcRequest::Stop)? {
        RpcResponse::Stopping => {
            // Wait for the daemon to actually go away.
            for _ in 0..150 {
                if ipc::request(socket, &RpcRequest::Ping).is_err() {
                    println!("stopped");
                    return Ok(());
                }
                std::thread::sleep(std::time::Duration::from_millis(200));
            }
            anyhow::bail!("daemon acknowledged stop but is still running");
        }
        other => anyhow::bail!("unexpected response: {other:?}"),
    }
}

pub fn cmd_status_pool(socket: &Path) -> Result<()> {
    let info = match ipc::request(socket, &RpcRequest::Status)? {
        RpcResponse::Status(info) => info,
        RpcResponse::Error { message } => anyhow::bail!("{message}"),
        other => anyhow::bail!("unexpected response: {other:?}"),
    };
    println!(
        "array:   {} (guid {})",
        info.array_name,
        guid_short(&info.array_guid)
    );
    println!(
        "state:   {} (daemon v{} up {}, config seqno {})",
        info.state,
        info.version,
        human_duration_ms(info.uptime_secs * 1000),
        info.config_seqno
    );
    println!("socket:  {}", socket.display());
    let data = info.members.iter().filter(|m| m.role == "data").count();
    let parity = info.members.len() - data;
    println!(
        "layout:  {data} data + {parity} parity; {} granules, {} intent regions, {} parity cover",
        human_bytes(info.granule_size),
        human_bytes(info.region_size),
        human_bytes(info.parity_cover_bytes)
    );
    println!(
        "dirty:   {} intent regions (auto-cleared once write-idle)",
        info.dirty_regions
    );
    if info.ops.is_empty() {
        println!("ops:     idle");
    } else {
        println!("ops:");
        for op in &info.ops {
            let unit = if op.kind == "recovery" {
                "regions"
            } else {
                "granules"
            };
            println!(
                "  {}: {}/{} {unit} ({}%)",
                op.kind,
                op.cursor,
                op.total,
                pct(op.cursor, op.total)
            );
        }
    }
    println!("since daemon start:");
    println!(
        "  io:              {} reads, {} writes",
        info.stats.reads, info.stats.writes
    );
    println!(
        "  degraded reads:  {} (reads answered via parity reconstruction)",
        info.stats.degraded_reads
    );
    println!(
        "  reconstructed:   {} granules (degraded reads + rebuild + scrub repair)",
        info.stats.reconstructed_granules
    );
    let failed_now = info.members.iter().filter(|m| m.health == "failed").count();
    println!(
        "  disk failures:   {} event(s) ({failed_now} member(s) currently failed)",
        info.stats.disks_failed
    );
    if let Some(r) = &info.last_recovery {
        if r.was_clean {
            println!(
                "last recovery:  clean shutdown, nothing to sync (checked in {})",
                human_duration_ms(r.duration_ms)
            );
        } else {
            println!(
                "last recovery:  synced {} dirty region(s), {} granule(s) rewritten, in {}",
                r.regions_recovered,
                r.granules_rewritten,
                human_duration_ms(r.duration_ms)
            );
        }
    }
    if let Some(r) = &info.last_rebuild {
        match &r.error {
            Some(e) => println!(
                "last rebuild:   {} onto {} — FAILED after {} ({} of {} granules): {e}",
                r.disk,
                r.dev_path,
                human_duration_ms(r.duration_ms),
                r.granules_rebuilt,
                r.total_granules
            ),
            None => println!(
                "last rebuild:   {} onto {} — ok: {} in {} ({})",
                r.disk,
                r.dev_path,
                human_bytes(r.bytes_rebuilt),
                human_duration_ms(r.duration_ms),
                human_rate(r.bytes_rebuilt, r.duration_ms)
            ),
        }
    }
    if let Some(s) = &info.last_scrub {
        println!(
            "last scrub:     {} granules checked, {} parity repaired, in {}",
            s.total_granules,
            s.repaired_parity,
            human_duration_ms(s.duration_ms)
        );
    }
    println!("members:");
    for m in &info.members {
        let mut notes = String::new();
        if m.health == "rebuilding"
            && let Some(r) = &info.rebuild
        {
            notes = format!(" ({}% rebuilt)", pct(r.cursor_granules, r.total_granules));
        }
        if m.state == "failed" && m.health != "failed" {
            notes.push_str(" [config: failed]");
        }
        println!(
            "  {:<4} {:<8} {:<10}{} guid {}{}",
            m.name,
            format!("[{}]", m.role),
            m.health,
            notes,
            guid_short(&m.guid),
            if m.dev_path.is_empty() {
                " (no device)".to_string()
            } else {
                format!(" at {}", m.dev_path)
            }
        );
    }
    println!("vdevs:");
    for (i, v) in info.vdevs.iter().enumerate() {
        let mount = info.vdev_mounts.get(i).map(String::as_str).unwrap_or("");
        println!(
            "  {} -> {} ({}){}",
            v.name,
            v.bdev_path,
            human_bytes(v.size_bytes),
            if mount.is_empty() {
                " [not mounted]".to_string()
            } else {
                format!(" mounted at {mount}")
            }
        );
    }
    Ok(())
}

/// Offline listing: scan for anchors, group them by array, and describe each
/// pool found (config members vs. devices present, daemon liveness).
pub fn cmd_status_offline(scan_dir: Option<PathBuf>) -> Result<()> {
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
        let sock = resolve_socket(&meta.array_name, None);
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
    let s = crate::array_target::poll_rebuild_to_completion(
        std::time::Duration::from_secs(2),
        || match ipc::request(socket, &RpcRequest::Status)? {
            RpcResponse::Status(info) => Ok((info.rebuild, info.last_rebuild)),
            RpcResponse::Error { message } => anyhow::bail!("{message}"),
            other => anyhow::bail!("unexpected response: {other:?}"),
        },
        |r: RebuildInfo| {
            println!(
                "rebuild: {}/{} granules ({}%)",
                r.cursor_granules,
                r.total_granules,
                pct(r.cursor_granules, r.total_granules)
            );
        },
    )?;
    println!("rebuild complete:");
    println!("  member:            {} (now on {})", s.disk, s.dev_path);
    println!(
        "  rebuilt:           {} granules, {}",
        s.granules_rebuilt,
        human_bytes(s.bytes_rebuilt)
    );
    println!(
        "  took:              {} ({})",
        human_duration_ms(s.duration_ms),
        human_rate(s.bytes_rebuilt, s.duration_ms)
    );
    Ok(())
}

/// Integer progress percentage (100 for an empty total).
fn pct(cursor: u64, total: u64) -> u64 {
    (cursor * 100).checked_div(total).unwrap_or(100)
}

pub fn cmd_scrub(socket: &Path, no_wait: bool) -> Result<()> {
    // The daemon accepts the scrub and replies immediately; progress and the
    // outcome are polled from `Status` (scrub / last_scrub).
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
    // Poll `Status` for progress and the outcome; the terminal invariant
    // (last_scrub recorded before scrub is cleared) lives in the shared helper.
    let summary = crate::array_target::poll_scrub_to_completion(
        std::time::Duration::from_secs(2),
        || match ipc::request(socket, &RpcRequest::Status)? {
            RpcResponse::Status(info) => Ok((info.scrub, info.last_scrub)),
            RpcResponse::Error { message } => anyhow::bail!("{message}"),
            other => anyhow::bail!("unexpected response: {other:?}"),
        },
        |s: ScrubInfo| {
            println!(
                "scrub: {}/{} granules ({}%)",
                s.cursor_granules,
                s.total_granules,
                pct(s.cursor_granules, s.total_granules)
            );
        },
    )?;
    print_scrub_summary(&summary);
    Ok(())
}

fn print_scrub_summary(s: &ferraid_common::rpc::ScrubSummary) {
    println!("scrub complete:");
    println!("  total granules:    {}", s.total_granules);
    println!("  clean:             {}", s.clean);
    println!("  repaired parity:   {}", s.repaired_parity);
    println!("  took:              {}", human_duration_ms(s.duration_ms));
}
