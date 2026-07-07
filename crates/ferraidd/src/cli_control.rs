//! Control-socket RPC clients: `stop`, `status` (both the per-pool RPC form
//! and the offline scan listing), `fail`, `replace`, `reattach`, `scrub` —
//! and their printing.

use std::path::{Path, PathBuf};

use anyhow::Result;
use ferraid_common::array::{DiskHealth, OpKind};
use ferraid_common::meta::{MemberRole, MemberState};
use ferraid_common::rpc::{RpcRequest, RpcResponse};
use ferraid_common::status::OpProgress;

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
    let st = &info.status;
    println!(
        "array:   {} (guid {})",
        st.array_name,
        guid_short(&st.array_guid.to_hex())
    );
    println!(
        "state:   {} (daemon v{} up {}, config seqno {})",
        st.state.name(),
        info.version,
        human_duration_ms(info.uptime_secs * 1000),
        st.config_seqno
    );
    println!("socket:  {}", socket.display());
    let data = st
        .members
        .iter()
        .filter(|m| m.role == MemberRole::Data)
        .count();
    let parity = st.members.len() - data;
    println!(
        "layout:  {data} data + {parity} parity; {} granules, {} intent regions, {} parity cover",
        human_bytes(st.granule_size),
        human_bytes(st.region_size),
        human_bytes(st.parity_cover)
    );
    println!(
        "dirty:   {} intent regions (auto-cleared once write-idle)",
        st.dirty_regions
    );
    if st.ops.is_empty() {
        println!("ops:     idle");
    } else {
        println!("ops:");
        for op in &st.ops {
            let p = op.progress;
            println!(
                "  {}: {}/{} {} ({}%)",
                p.kind.name(),
                p.cursor,
                p.total,
                p.unit.name(),
                p.pct()
            );
        }
    }
    println!("since daemon start:");
    println!(
        "  io:              {} reads, {} writes",
        st.stats.reads, st.stats.writes
    );
    println!(
        "  degraded reads:  {} (reads answered via parity reconstruction)",
        st.stats.degraded_reads
    );
    println!(
        "  reconstructed:   {} granules (degraded reads + rebuild + scrub repair)",
        st.stats.reconstructed_granules
    );
    let failed_now = st
        .members
        .iter()
        .filter(|m| m.health == DiskHealth::Failed)
        .count();
    println!(
        "  disk failures:   {} event(s) ({failed_now} member(s) currently failed)",
        st.stats.disks_failed
    );
    if let Some(r) = &st.last_recovery {
        if r.report.was_clean {
            println!(
                "last recovery:  clean shutdown, nothing to sync (checked in {})",
                human_duration_ms(r.duration_ms)
            );
        } else {
            println!(
                "last recovery:  synced {} dirty region(s), {} granule(s) rewritten, in {}",
                r.report.progress.cursor,
                r.report.granules_rewritten,
                human_duration_ms(r.duration_ms)
            );
        }
    }
    if let Some(r) = &st.last_rebuild {
        let bytes = r.bytes_rebuilt(st.granule_size);
        match &r.error {
            Some(e) => println!(
                "last rebuild:   {} onto {} — FAILED after {} ({} of {} granules): {e}",
                r.disk,
                r.dev_path,
                human_duration_ms(r.duration_ms),
                r.report.progress.cursor,
                r.report.progress.total
            ),
            None => println!(
                "last rebuild:   {} onto {} — ok: {} in {} ({})",
                r.disk,
                r.dev_path,
                human_bytes(bytes),
                human_duration_ms(r.duration_ms),
                human_rate(bytes, r.duration_ms)
            ),
        }
    }
    if let Some(s) = &st.last_scrub {
        println!(
            "last scrub:     {} granules checked, {} parity repaired, in {}",
            s.report.progress.total,
            s.report.repaired_parity,
            human_duration_ms(s.duration_ms)
        );
    }
    println!("members:");
    for m in &st.members {
        let mut notes = String::new();
        if m.health == DiskHealth::Rebuilding
            && let Some(r) = st.op(OpKind::Rebuild)
        {
            notes = format!(" ({}% rebuilt)", r.progress.pct());
        }
        if m.state == MemberState::Failed && m.health != DiskHealth::Failed {
            notes.push_str(" [config: failed]");
        }
        println!(
            "  {:<4} {:<8} {:<10}{} guid {}{}",
            m.name,
            format!("[{}]", role_str(m.role)),
            m.health.name(),
            notes,
            guid_short(&m.guid.to_hex()),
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
            RpcResponse::Status(info) => Ok((
                info.status.op(OpKind::Rebuild).copied(),
                info.status.last_rebuild.clone(),
            )),
            RpcResponse::Error { message } => anyhow::bail!("{message}"),
            other => anyhow::bail!("unexpected response: {other:?}"),
        },
        |r: OpProgress| {
            let p = r.progress;
            println!("rebuild: {}/{} granules ({}%)", p.cursor, p.total, p.pct());
        },
    )?;
    // The rebuild's byte size derives from the granule size; fetch it from a
    // fresh status snapshot (cheap, and only on completion).
    let granule_size = match ipc::request(socket, &RpcRequest::Status)? {
        RpcResponse::Status(info) => info.status.granule_size,
        _ => 0,
    };
    let bytes = s.bytes_rebuilt(granule_size);
    println!("rebuild complete:");
    println!("  member:            {} (now on {})", s.disk, s.dev_path);
    println!(
        "  rebuilt:           {} granules, {}",
        s.report.progress.cursor,
        human_bytes(bytes)
    );
    println!(
        "  took:              {} ({})",
        human_duration_ms(s.duration_ms),
        human_rate(bytes, s.duration_ms)
    );
    Ok(())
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
            RpcResponse::Status(info) => Ok((
                info.status.op(OpKind::Scrub).copied(),
                info.status.last_scrub.clone(),
            )),
            RpcResponse::Error { message } => anyhow::bail!("{message}"),
            other => anyhow::bail!("unexpected response: {other:?}"),
        },
        |s: OpProgress| {
            let p = s.progress;
            println!("scrub: {}/{} granules ({}%)", p.cursor, p.total, p.pct());
        },
    )?;
    print_scrub_summary(&summary);
    Ok(())
}

fn print_scrub_summary(s: &ferraid_common::status::ScrubSummary) {
    println!("scrub complete:");
    println!("  total granules:    {}", s.report.progress.total);
    println!("  clean:             {}", s.report.clean);
    println!("  repaired parity:   {}", s.report.repaired_parity);
    println!("  took:              {}", human_duration_ms(s.duration_ms));
}
