//! Offline pool verbs: `create`, `add`, `remove`. These run with NO daemon
//! serving the pool — `add`/`remove` refuse to proceed if the pool's
//! conventional socket answers a Ping. The heavy lifting lives in
//! [`crate::create_cmd`] (format) and [`crate::pool_admin`] (grow/shrink);
//! this module owns the argument plumbing and the printing.

use std::path::PathBuf;

use anyhow::Result;
use ferraid_common::meta::MemberRole;

use crate::cli::{guid_short, locate_pool_devices, role_str};
use crate::{create_cmd, pool_admin};

pub fn cmd_create(
    pool: &str,
    data: &[PathBuf],
    parity: &[PathBuf],
    granule_size: u64,
    region_size: u64,
) -> Result<()> {
    let report = create_cmd::format_pool(pool, data, parity, granule_size, region_size)?;
    println!("pool '{pool}' created:");
    println!("  array guid: {}", report.array_guid);
    for d in &report.disks {
        let role = role_str(d.role);
        println!(
            "  {role} disk {} ({}): {} usable bytes, {} reserved for tail metadata\n    guid {}",
            d.name,
            d.path.display(),
            d.usable_bytes,
            d.meta_bytes,
            d.guid
        );
    }
    println!("  parity cover: {} bytes", report.parity_cover);
    println!(
        "  {} region(s) marked for initial parity sync (runs on first start)",
        report.regions_to_sync
    );
    Ok(())
}

/// Bail out when a daemon already serves `pool` on a conventional socket.
fn refuse_if_running(pool: &str) -> Result<()> {
    if let Some(sock) = pool_admin::pool_daemon_running(pool, &[]) {
        anyhow::bail!(
            "pool '{pool}' is being served by a running daemon ({}); stop the pool first",
            sock.display()
        );
    }
    Ok(())
}

pub fn cmd_add(
    pool: &str,
    data: &[PathBuf],
    devices: &[PathBuf],
    scan_dir: Option<PathBuf>,
) -> Result<()> {
    refuse_if_running(pool)?;
    let members = locate_pool_devices(pool, devices, scan_dir)?;
    let report = pool_admin::add_data_disks(pool, &members, data)?;
    println!("pool '{pool}' grown (config seqno {}):", report.seqno);
    for (name, guid, path) in &report.added {
        println!(
            "  added data disk {} ({}): guid {}",
            name,
            path.display(),
            guid
        );
    }
    println!(
        "  {} parity disk(s) marked ALL-DIRTY ({} regions each)",
        report.parity_marked, report.regions_to_sync
    );
    println!(
        "NOTE: adding a data disk changes the array geometry, so ALL existing parity is \
         now invalid. The next `start` runs a FULL parity resync (it reads every data \
         disk in full) before the pool serves IO — expect it to take a while."
    );
    Ok(())
}

pub fn cmd_remove(
    pool: &str,
    disk: &str,
    devices: &[PathBuf],
    scan_dir: Option<PathBuf>,
) -> Result<()> {
    refuse_if_running(pool)?;
    let members = locate_pool_devices(pool, devices, scan_dir)?;
    let report = pool_admin::remove_disk(pool, &members, disk)?;
    println!(
        "pool '{pool}': removed {} member {} (guid {}, config seqno {})",
        role_str(report.removed.role),
        report.removed.name,
        guid_short(&report.removed.guid.to_hex()),
        report.seqno
    );
    if report.removed.role == MemberRole::Parity {
        println!(
            "NOTE: the removed disk still carries a stale ferraid anchor (and old parity \
             bytes). Wipe it (e.g. `wipefs`-style) before reusing it elsewhere, or a \
             future scan may still list it. TODO: a `wipe` command will automate this."
        );
    }
    if report.parity_resync {
        println!(
            "NOTE: removing a data member changes the array geometry, so ALL parity is \
             now invalid. The next `start` runs a FULL parity resync before the pool \
             serves IO — expect it to take a while."
        );
    }
    Ok(())
}
