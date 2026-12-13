//! Offline pool verbs: `create`, `add`, `remove`, `import`, `rebind`,
//! `refresh-id`. These run with NO daemon serving the pool — mutating verbs
//! refuse to proceed if the pool's control socket answers a Ping. The heavy
//! lifting lives in [`crate::pool_create`] and [`crate::pool_admin`]; this
//! module owns argument plumbing and operator-facing output.

use std::path::{Path, PathBuf};

use anyhow::Result;
use ferraid_common::meta::{MemberRole, MetadataMode};

use crate::cli::{guid_short, locate_pool_devices, role_str};
use crate::host_config::{host_pools_dir, scan_host_configs};
use crate::render::metadata_mode_str;
use crate::{pool_admin, pool_create};

pub fn cmd_create(
    pool: &str,
    data: &[PathBuf],
    parity: &[PathBuf],
    granule_size: u64,
    region_size: u64,
    opts: &pool_create::CreateOptions,
) -> Result<()> {
    let report =
        pool_create::format_pool_with_options(pool, data, parity, granule_size, region_size, opts)?;
    println!("pool '{pool}' created:");
    println!("  array guid: {}", report.array_guid);
    println!("  mode:       {}", metadata_mode_str(report.metadata_mode));
    for d in &report.disks {
        let role = role_str(d.role);
        let meta_desc = if d.meta_bytes == 0 {
            "0 bytes ferraid metadata (zero-touch)".to_string()
        } else {
            format!("{} reserved for metadata", d.meta_bytes)
        };
        println!(
            "  {role} disk {} ({}): {} usable bytes, {meta_desc}\n    guid {}",
            d.name,
            d.path.display(),
            d.usable_bytes,
            d.guid
        );
    }
    println!("  parity cover: {} bytes", report.parity_cover);
    println!(
        "  {} region(s) marked for initial parity sync (runs on first start)",
        report.regions_to_sync
    );
    if let Some(ref warn) = report.config_redundancy_warning {
        println!("WARNING: {warn}");
    }
    Ok(())
}

/// Bail out when a daemon already serves `pool`. The two conventional socket
/// paths are always probed; `socket` adds a custom path (from `--socket`) so
/// a daemon started off-convention is still detected.
fn refuse_if_running(pool: &str, socket: Option<&Path>) -> Result<()> {
    let extra: Vec<&Path> = socket.into_iter().collect();
    if let Some(sock) = pool_admin::pool_daemon_running(pool, &extra) {
        anyhow::bail!(
            "pool '{pool}' is being served by a running daemon ({}); stop the pool first",
            sock.display()
        );
    }
    Ok(())
}

/// Resolve member device paths for offline `add` / `remove`: honors explicit
/// `--device`, falls back cleanly to empty when `pool` is an `OffArray` or
/// host-registered v2 pool, and otherwise runs `locate_pool_devices`.
fn locate_offline_members(
    pool: &str,
    devices: &[PathBuf],
    scan_dir: Option<PathBuf>,
    host_config_dir: Option<&Path>,
) -> Result<Vec<PathBuf>> {
    if !devices.is_empty() {
        return Ok(devices.to_vec());
    }
    let host_base = host_pools_dir(host_config_dir);
    let host_match = scan_host_configs(&host_base).into_iter().find(|(_, env)| {
        env.meta.array_name == pool || env.meta.array_guid.to_hex().eq_ignore_ascii_case(pool)
    });
    if let Some((_, ref env)) = host_match
        && env.meta.metadata_mode == MetadataMode::OffArray
    {
        return Ok(Vec::new());
    }
    match locate_pool_devices(pool, devices, scan_dir) {
        Ok(paths) => Ok(paths),
        Err(_) if host_match.is_some() => Ok(Vec::new()),
        Err(e) => Err(e),
    }
}

pub fn cmd_add(
    pool: &str,
    data: &[PathBuf],
    devices: &[PathBuf],
    scan_dir: Option<PathBuf>,
    socket: Option<PathBuf>,
    opts: &pool_admin::AddOptions,
) -> Result<()> {
    refuse_if_running(pool, socket.as_deref())?;
    let members = locate_offline_members(pool, devices, scan_dir, opts.host_config_dir.as_deref())?;
    let report = pool_admin::add_data_disks_with_options(pool, &members, data, opts)?;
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
    socket: Option<PathBuf>,
    opts: &pool_admin::RemoveOptions,
) -> Result<()> {
    refuse_if_running(pool, socket.as_deref())?;
    let members = locate_offline_members(pool, devices, scan_dir, opts.host_config_dir.as_deref())?;
    let report = pool_admin::remove_disk_with_options(pool, &members, disk, opts)?;
    println!(
        "pool '{pool}': removed {} member {} (guid {}, config seqno {})",
        role_str(report.removed.role),
        report.removed.name,
        guid_short(&report.removed.guid.to_hex()),
        report.seqno
    );
    if report.removed.role == MemberRole::Parity && report.metadata_mode != MetadataMode::OffArray {
        println!(
            "NOTE: the removed disk still carries a stale ferraid anchor (and old parity \
             bytes). Wipe it (e.g. `wipefs`-style) before reusing it elsewhere, or a \
             future scan may still list it."
        );
    }
    if report.parity_resync {
        println!(
            "NOTE: removing a member changes the array geometry, so ALL remaining parity is \
             now invalid. The next `start` runs a FULL parity resync before the pool \
             serves IO — expect it to take a while."
        );
    }
    Ok(())
}

pub fn cmd_import(
    pool: &str,
    devices: &[PathBuf],
    scan_dir: Option<PathBuf>,
    assume_clean: bool,
    host_config_dir: Option<&Path>,
    config_mirrors: &[PathBuf],
    socket: Option<&Path>,
) -> Result<()> {
    refuse_if_running(pool, socket)?;
    let effective_devices: Vec<PathBuf> = if !devices.is_empty() {
        devices.to_vec()
    } else if let Some(dir) = scan_dir {
        let mut found = Vec::new();
        for entry in std::fs::read_dir(&dir)? {
            let Ok(entry) = entry else { continue };
            found.push(entry.path());
        }
        found.sort();
        found
    } else {
        Vec::new()
    };

    let rep = pool_admin::import_pool(
        pool,
        &effective_devices,
        assume_clean,
        host_config_dir,
        config_mirrors,
    )?;
    println!(
        "pool '{}' imported (guid {}, mode {}, config seqno {}):",
        rep.array_name,
        guid_short(&rep.array_guid.to_hex()),
        metadata_mode_str(rep.metadata_mode),
        rep.seqno
    );
    println!("  local config: {}", rep.config_path.display());
    println!(
        "  locality:     {}",
        if rep.was_foreign {
            "foreign -> local"
        } else {
            "already local (re-imported)"
        }
    );
    if rep.assumed_clean {
        println!(
            "  parity epoch: preserved (--assume-clean); run `ferraidd scrub {}` after \
             starting to verify parity consistency",
            rep.array_name
        );
    } else {
        println!(
            "  parity epoch: bumped on {} parity member(s) (first `start` will run a full \
             parity resync to fence any stale parity)",
            rep.epochs_bumped
        );
    }
    Ok(())
}

pub fn cmd_rebind(
    pool: &str,
    member_devices: &[PathBuf],
    maps: &[(String, PathBuf)],
    host_config_dir: Option<&Path>,
    force: bool,
    socket: Option<&Path>,
) -> Result<()> {
    refuse_if_running(pool, socket)?;
    let rep =
        pool_admin::rebind_disks_with_devices(pool, member_devices, maps, host_config_dir, force)?;
    println!(
        "pool '{}' rebound {} member(s) (guid {}, config seqno {}):",
        rep.array_name,
        rep.rebound.len(),
        guid_short(&rep.array_guid.to_hex()),
        rep.seqno
    );
    for (name, guid, path) in &rep.rebound {
        println!(
            "  {name} (guid {}) -> {}",
            guid_short(&guid.to_hex()),
            path.display()
        );
    }
    Ok(())
}

pub fn cmd_refresh_id(
    pool: &str,
    devices: &[PathBuf],
    host_config_dir: Option<&Path>,
    socket: Option<&Path>,
) -> Result<()> {
    refuse_if_running(pool, socket)?;
    let rep = pool_admin::refresh_identity(pool, devices, host_config_dir)?;
    if !rep.committed {
        println!(
            "pool '{}' (guid {}): all matched member identities are already up to date \
             (config seqno {})",
            rep.array_name,
            guid_short(&rep.array_guid.to_hex()),
            rep.seqno
        );
        return Ok(());
    }
    println!(
        "pool '{}' refreshed {} member identity(ies) (guid {}, config seqno {}):",
        rep.array_name,
        rep.refreshed.len(),
        guid_short(&rep.array_guid.to_hex()),
        rep.seqno
    );
    for (name, guid, tier, path) in &rep.refreshed {
        println!(
            "  {name} (guid {}) [{tier:?}] -> {}",
            guid_short(&guid.to_hex()),
            path.display()
        );
    }
    Ok(())
}
