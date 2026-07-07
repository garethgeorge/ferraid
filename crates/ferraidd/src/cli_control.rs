//! Control-socket RPC clients: `stop`, `status` (both the per-pool RPC form
//! and the offline scan listing), `fail`, `replace`, `reattach`, `scrub` —
//! and their printing.

use std::path::{Path, PathBuf};

use anyhow::Result;
use ferraid_common::rpc::{RpcRequest, RpcResponse, ScrubInfo};

use crate::cli::{guid_short, resolve_socket, role_str, scan_dir_or_default, state_str};
use crate::{discovery, ipc};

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
    match ipc::request(socket, &RpcRequest::Status)? {
        RpcResponse::Status(info) => {
            println!(
                "array:   {} (guid {})",
                info.array_name,
                guid_short(&info.array_guid)
            );
            println!(
                "state:   {} (daemon v{}, config seqno {})",
                info.state, info.version, info.config_seqno
            );
            println!("socket:  {}", socket.display());
            println!("dirty:   {} intent regions", info.dirty_regions);
            println!(
                "io:      {} reads, {} writes",
                info.stats.reads, info.stats.writes
            );
            println!(
                "degrade: {} degraded reads, {} reconstructed granules, {} disks failed",
                info.stats.degraded_reads,
                info.stats.reconstructed_granules,
                info.stats.disks_failed
            );
            if let Some(r) = &info.rebuild {
                println!(
                    "rebuild: {}/{} granules",
                    r.cursor_granules, r.total_granules
                );
            }
            if !info.ops.is_empty() {
                println!("ops:");
                for op in &info.ops {
                    println!(
                        "  {}: {}/{} ({}%)",
                        op.kind,
                        op.cursor,
                        op.total,
                        pct(op.cursor, op.total)
                    );
                }
            }
            println!("members:");
            for m in &info.members {
                println!(
                    "  {} [{}] -> {} (config: {}, guid {}){}",
                    m.name,
                    m.role,
                    m.health,
                    m.state,
                    guid_short(&m.guid),
                    if m.dev_path.is_empty() {
                        String::new()
                    } else {
                        format!(" at {}", m.dev_path)
                    }
                );
            }
            println!("vdevs:");
            for (i, v) in info.vdevs.iter().enumerate() {
                let mount = info.vdev_mounts.get(i).map(String::as_str).unwrap_or("");
                println!(
                    "  {} -> {} ({} bytes){}",
                    v.name,
                    v.bdev_path,
                    v.size_bytes,
                    if mount.is_empty() {
                        " [not mounted]".to_string()
                    } else {
                        format!(" mounted at {mount}")
                    }
                );
            }
            Ok(())
        }
        RpcResponse::Error { message } => anyhow::bail!("{message}"),
        other => anyhow::bail!("unexpected response: {other:?}"),
    }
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

pub fn cmd_replace(socket: &Path, old: &str, new: &Path) -> Result<()> {
    match ipc::request(
        socket,
        &RpcRequest::Replace {
            disk: old.to_string(),
            path: new.display().to_string(),
        },
    )? {
        RpcResponse::Ok => {
            println!(
                "disk {old} replaced with {}; rebuild started (poll `status`)",
                new.display()
            );
            Ok(())
        }
        RpcResponse::Error { message } => anyhow::bail!("{message}"),
        other => anyhow::bail!("unexpected response: {other:?}"),
    }
}

pub fn cmd_reattach(socket: &Path, disk: &str) -> Result<()> {
    match ipc::request(
        socket,
        &RpcRequest::Reattach {
            disk: disk.to_string(),
        },
    )? {
        RpcResponse::Ok => {
            println!(
                "disk {disk} reattached on its recorded device; full rebuild started \
                 (poll `status`)"
            );
            Ok(())
        }
        RpcResponse::Error { message } => anyhow::bail!("{message}"),
        other => anyhow::bail!("unexpected response: {other:?}"),
    }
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
        // An old daemon that blocked until completion: print its summary.
        RpcResponse::ScrubDone(s) => {
            print_scrub_summary(&s);
            return Ok(());
        }
        RpcResponse::Error { message } => anyhow::bail!("{message}"),
        other => anyhow::bail!("unexpected response: {other:?}"),
    }
    println!("scrub started");
    if no_wait {
        println!("poll `status` for progress and the outcome");
        return Ok(());
    }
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
}
