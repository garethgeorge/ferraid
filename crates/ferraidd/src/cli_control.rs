//! Control-socket RPC clients: `stop`, `status` (both the per-pool RPC form
//! and the offline scan + host-store listing), `fail`, `replace`, `reattach`,
//! `scrub`. Rendering lives in [`crate::render`]; this module owns the RPC
//! round trips, offline discovery merge, and watch loops.

use std::collections::BTreeMap;
use std::fs::File;
use std::os::unix::fs::FileTypeExt;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use anyhow::Result;
use ferraid_common::array::OpKind;
use ferraid_common::blockdev::BlockDev;
use ferraid_common::config_store::read_best;
use ferraid_common::dev_adapters::WindowedDev;
use ferraid_common::file_dev::FileDev;
use ferraid_common::meta::{ArrayMeta, Guid, MetadataMode};
use ferraid_common::meta_region::{FERRAID_META_TYPE_GUID_BYTES, probe_anchor};
use ferraid_common::rpc::{
    ConfirmFlags, ConflictReason, PlanAction, RpcRequest, RpcResponse, StatusInfo, StreamFrame,
};
use ferraid_common::status::OpProgress;

use crate::cli::{guid_short, resolve_socket, scan_dir_or_default};
use crate::discovery::{self, PoolLocality, classify_pool_locality};
use crate::host_config::{host_pools_dir, scan_host_configs, store_for_pool};
use crate::ipc;
use crate::member_format::geometry_from_anchor;
use crate::passthrough::backing_geometry;
use crate::pool_create::try_read_gpt_any_lbs;
use crate::render::{
    self, OfflinePoolView, ProgressReporter, human_bytes, human_duration_ms, human_rate,
    stdout_is_tty,
};

/// How long a watch loop keeps retrying `Status` after the daemon stops
/// answering before it gives up with "outcome unknown".
const VANISH_GRACE: Duration = Duration::from_secs(5);

pub fn cmd_stop(socket: &Path) -> Result<()> {
    match ipc::stop_stream(socket, false, 300_000, |frame| {
        if let StreamFrame::StopPhase { detail, .. } = frame {
            println!("{detail}");
        }
    })? {
        ipc::StopClientOutcome::Done { exit_code: 0, .. } => {
            println!("stopped");
            Ok(())
        }
        ipc::StopClientOutcome::Done { exit_code, message } => {
            let msg = message.unwrap_or_else(|| format!("stop failed with exit code {exit_code}"));
            anyhow::bail!("{msg}");
        }
        ipc::StopClientOutcome::Conflict(ConflictReason::MountedVdevs { vdevs }) => {
            let mut details = Vec::new();
            for (name, mounts) in vdevs {
                let mpts: Vec<String> = mounts.into_iter().map(|m| m.mountpoint).collect();
                details.push(format!("{name} ({})", mpts.join(", ")));
            }
            anyhow::bail!(
                "refusing to stop pool while vdev(s) are mounted: {} (unmount first)",
                details.join("; ")
            );
        }
        ipc::StopClientOutcome::Conflict(other) => anyhow::bail!("stop conflict: {other:?}"),
        ipc::StopClientOutcome::Error { message, .. } => anyhow::bail!("{message}"),
    }
}

/// One `Status` round trip.
fn fetch_status(socket: &Path) -> Result<StatusInfo> {
    match ipc::request(socket, &RpcRequest::Status)? {
        RpcResponse::Status(info) => Ok(info),
        RpcResponse::Error { message, .. } => anyhow::bail!("{message}"),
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
            Ok(RpcResponse::Error { message, .. }) => anyhow::bail!("{message}"),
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

struct OfflinePoolEntry {
    meta: Option<ArrayMeta>,
    seqno: u64,
    member_paths: BTreeMap<Guid, String>,
    raw_anchor_count: usize,
}

/// Supplement `discovery::scan_groups` with strictly read-only scanning of
/// GPT `FERRAID_META_TYPE_GUID` Partition 2 anchors inside whole-disk /
/// regular `.img` files under `dir`.
fn scan_gpt_meta_partitions_in_dir(dir: &Path, pools: &mut BTreeMap<Guid, OfflinePoolEntry>) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let Ok(canon) = std::fs::canonicalize(entry.path()) else {
            continue;
        };
        let Ok(file) = File::open(&canon) else {
            continue;
        };
        let Ok(md) = file.metadata() else {
            continue;
        };
        let is_block = md.file_type().is_block_device();
        if !is_block && !md.file_type().is_file() {
            continue;
        }
        let Ok(geo) = backing_geometry(&file) else {
            continue;
        };
        let lbs = 1u64 << geo.logical_bs_shift;
        let Some(gpt) = try_read_gpt_any_lbs(&file, geo.size_bytes, lbs, is_block) else {
            continue;
        };
        let Ok(fdev) = FileDev::open(&canon, false) else {
            continue;
        };
        for p2 in gpt.find_by_type(&FERRAID_META_TYPE_GUID_BYTES) {
            let p2_start = p2.start_bytes(gpt.logical_bs);
            let p2_len = p2.len_bytes(gpt.logical_bs);
            if p2_start.saturating_add(p2_len) > fdev.len_bytes() {
                continue;
            }
            let Ok(p2_win) = WindowedDev::new(&fdev, p2_start, p2_len) else {
                continue;
            };
            let Ok(Some(anchor)) = smol::block_on(probe_anchor(&p2_win)) else {
                continue;
            };
            if !anchor.is_dedicated_partition() {
                continue;
            }
            let Ok(geom) = geometry_from_anchor(p2_len, &anchor) else {
                continue;
            };
            let entry = pools
                .entry(anchor.array_guid)
                .or_insert_with(|| OfflinePoolEntry {
                    meta: None,
                    seqno: 0,
                    member_paths: BTreeMap::new(),
                    raw_anchor_count: 0,
                });
            entry.raw_anchor_count += 1;
            entry
                .member_paths
                .entry(anchor.disk_guid)
                .or_insert_with(|| canon.display().to_string());
            if let Ok(Some(doc)) =
                smol::block_on(read_best(&p2_win, &geom, Some(&anchor.array_guid)))
                && (entry.meta.is_none() || doc.seqno > entry.seqno)
            {
                entry.seqno = doc.seqno;
                entry.meta = Some(doc.meta);
            }
        }
    }
}

/// Offline listing: render all discovered pools (on-disk anchors + GPT P2 +
/// local host configs) into a printable string. Strictly read-only.
pub(crate) fn render_status_offline(
    scan_dir: Option<PathBuf>,
    socket: Option<PathBuf>,
    host_config_dir: Option<PathBuf>,
) -> Result<String> {
    use std::fmt::Write as _;

    let explicit_scan_dir = scan_dir.is_some();
    let dir = scan_dir_or_default(scan_dir);
    let host_base = host_pools_dir(host_config_dir.as_deref());

    let mut pools: BTreeMap<Guid, OfflinePoolEntry> = BTreeMap::new();

    // 1. On-disk anchors (direct v1 TailAll + v2 kernel Partition 2).
    if dir.is_dir() || explicit_scan_dir {
        let groups = discovery::scan_groups(&dir)?;
        for (guid, group) in groups {
            let entry = pools.entry(guid).or_insert_with(|| OfflinePoolEntry {
                meta: None,
                seqno: 0,
                member_paths: BTreeMap::new(),
                raw_anchor_count: 0,
            });
            entry.raw_anchor_count += group.members.len();
            for (p, a) in group.members {
                entry
                    .member_paths
                    .insert(a.disk_guid, p.display().to_string());
            }
            if let Some(meta) = group.meta
                && (entry.meta.is_none() || group.seqno > entry.seqno)
            {
                entry.seqno = group.seqno;
                entry.meta = Some(meta);
            }
        }
        // Also scan GPT Partition 2 inside whole-disk / regular `.img` files.
        scan_gpt_meta_partitions_in_dir(&dir, &mut pools);
    }

    // 2. Local PosixHostConfigStore entries (`OffArray`, `ParityMeta` with or
    //    without parity attached).
    for (_path, env) in scan_host_configs(&host_base) {
        let guid = env.meta.array_guid;
        let entry = pools.entry(guid).or_insert_with(|| OfflinePoolEntry {
            meta: None,
            seqno: 0,
            member_paths: BTreeMap::new(),
            raw_anchor_count: 0,
        });
        if entry.meta.is_none() || env.seqno > entry.seqno {
            entry.seqno = env.seqno;
            entry.meta = Some(env.meta);
        }
    }

    let mut out = String::new();
    if pools.is_empty() {
        let _ = writeln!(
            out,
            "no ferraid pools found under {} or {}",
            dir.display(),
            host_base.display()
        );
        return Ok(out);
    }

    let mut first = true;
    for (guid, entry) in pools {
        if !std::mem::take(&mut first) {
            let _ = writeln!(out);
        }
        let Some(meta) = &entry.meta else {
            let _ = writeln!(
                out,
                "pool <unreadable config> (guid {}): {} member device(s) found but no \
                 valid config slot",
                guid_short(&guid.to_hex()),
                entry.raw_anchor_count
            );
            continue;
        };

        let locality = if meta.metadata_mode == MetadataMode::TailAll {
            PoolLocality::Local
        } else {
            classify_pool_locality(guid, &host_base)
        };

        let sock = resolve_socket(&meta.array_name, socket.clone());
        let daemon = match ipc::request(&sock, &RpcRequest::Ping) {
            Ok(RpcResponse::Pong) => format!("running ({})", sock.display()),
            _ if sock.exists() => format!("socket present but not answering ({})", sock.display()),
            _ => "not running".to_string(),
        };

        let redundancy_warning = if meta.metadata_mode == MetadataMode::OffArray {
            store_for_pool(host_config_dir.as_deref(), guid, &[])
                .ok()
                .and_then(|s| s.check_offarray_redundancy())
        } else {
            None
        };

        out.push_str(&render::format_offline_pool(&OfflinePoolView {
            array_guid: guid,
            meta,
            seqno: entry.seqno,
            locality,
            daemon: &daemon,
            config_redundancy_warning: redundancy_warning.as_deref(),
            member_paths: &entry.member_paths,
        }));
    }
    Ok(out)
}

/// Offline listing: print [`render_status_offline`] to stdout.
pub fn cmd_status_offline(
    scan_dir: Option<PathBuf>,
    socket: Option<PathBuf>,
    host_config_dir: Option<PathBuf>,
) -> Result<()> {
    let text = render_status_offline(scan_dir, socket, host_config_dir)?;
    print!("{text}");
    Ok(())
}

pub fn cmd_fail(socket: &Path, disk: &str) -> Result<()> {
    match ipc::plan_and_execute(
        socket,
        PlanAction::DiskFail {
            disk: disk.to_string(),
        },
        ConfirmFlags::default(),
    )? {
        RpcResponse::Ok | RpcResponse::Accepted { .. } => {
            println!("disk {disk} marked failed");
            println!(
                "  the array is now degraded — reads reconstruct via parity; \
                 `replace` or `reattach` {disk} to restore redundancy"
            );
            Ok(())
        }
        RpcResponse::Conflict(reason) => anyhow::bail!("conflict: {reason:?}"),
        RpcResponse::Error { message, .. } => anyhow::bail!("{message}"),
        other => anyhow::bail!("unexpected response: {other:?}"),
    }
}

pub fn cmd_replace(socket: &Path, old: &str, new: &Path, no_wait: bool) -> Result<()> {
    match ipc::plan_and_execute(
        socket,
        PlanAction::DiskReplace {
            disk: old.to_string(),
            new_dev: new.display().to_string(),
        },
        ConfirmFlags::default(),
    )? {
        RpcResponse::Ok | RpcResponse::Accepted { .. } => {}
        RpcResponse::Conflict(reason) => anyhow::bail!("conflict: {reason:?}"),
        RpcResponse::Error { message, .. } => anyhow::bail!("{message}"),
        other => anyhow::bail!("unexpected response: {other:?}"),
    }
    println!("rebuild of {old} onto {} started", new.display());
    watch_or_detach_rebuild(socket, no_wait)
}

pub fn cmd_reattach(socket: &Path, disk: &str, no_wait: bool) -> Result<()> {
    match ipc::plan_and_execute(
        socket,
        PlanAction::DiskReattach {
            disk: disk.to_string(),
        },
        ConfirmFlags::default(),
    )? {
        RpcResponse::Ok | RpcResponse::Accepted { .. } => {}
        RpcResponse::Conflict(reason) => anyhow::bail!("conflict: {reason:?}"),
        RpcResponse::Error { message, .. } => anyhow::bail!("{message}"),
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
    let granule_size = fetch_status_watch(socket)?.status.granule_size;
    let mut reporter = ProgressReporter::new("rebuild", granule_size);
    let res = crate::array_target::poll_rebuild_to_completion(
        poll_interval(),
        || {
            let info = fetch_status_watch(socket)?;
            Ok((
                info.status.op(OpKind::Rebuild).cloned(),
                info.status.last_rebuild.clone(),
            ))
        },
        |r: OpProgress| reporter.update(r.progress()),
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
    match ipc::request(socket, &RpcRequest::Scrub { verify_only: false })? {
        RpcResponse::Ok | RpcResponse::Accepted { .. } => {}
        RpcResponse::Error { message, .. } => anyhow::bail!("{message}"),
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
    let res = crate::array_target::poll_scrub_to_completion(
        poll_interval(),
        || {
            let info = fetch_status_watch(socket)?;
            Ok((
                info.status.op(OpKind::Scrub).cloned(),
                info.status.last_scrub.clone(),
            ))
        },
        |s: OpProgress| reporter.update(s.progress()),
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pool_create::{CreateOptions, DataInitMode, format_pool_with_options};
    use std::sync::atomic::{AtomicU64, Ordering};

    struct TmpDir {
        path: PathBuf,
    }

    impl TmpDir {
        fn new(tag: &str) -> Self {
            static N: AtomicU64 = AtomicU64::new(0);
            let id = N.fetch_add(1, Ordering::Relaxed);
            let mut path = std::env::temp_dir();
            path.push(format!("ferraid_ctl_{}_{}_{tag}", std::process::id(), id));
            std::fs::create_dir_all(&path).unwrap();
            Self { path }
        }

        fn join(&self, name: &str) -> PathBuf {
            self.path.join(name)
        }
    }

    impl Drop for TmpDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.path);
        }
    }

    fn make_disk(path: &Path, len: u64) {
        let f = File::create(path).unwrap();
        f.set_len(len).unwrap();
    }

    #[test]
    fn offline_status_shows_foreign_parity_meta_and_local_offarray_warning() {
        let dir = TmpDir::new("offline_status");
        let scan_dir = dir.join("devs");
        let orig_host = dir.join("orig_host");
        let local_host = dir.join("local_host");
        std::fs::create_dir_all(&scan_dir).unwrap();
        std::fs::create_dir_all(&local_host).unwrap();

        // Create a ParityMeta pool registered in `orig_host` (so FOREIGN relative to `local_host`).
        let pm_d0 = scan_dir.join("pm_d0.img");
        let pm_p0 = scan_dir.join("pm_p0.img");
        make_disk(&pm_d0, 20 << 20);
        make_disk(&pm_p0, 20 << 20);
        format_pool_with_options(
            "foreign_pm",
            std::slice::from_ref(&pm_d0),
            std::slice::from_ref(&pm_p0),
            4096,
            64 << 10,
            &CreateOptions {
                metadata_mode: MetadataMode::ParityMeta,
                data_init: DataInitMode::Fresh,
                host_config_dir: Some(orig_host),
                ..Default::default()
            },
        )
        .unwrap();

        // Create an OffArray pool registered in `local_host` with 0 secondary mirrors.
        let off_d0 = dir.join("off_d0.img");
        let off_p0 = dir.join("off_p0.img");
        make_disk(&off_d0, 2 << 20);
        make_disk(&off_p0, 2 << 20);
        format_pool_with_options(
            "local_off",
            std::slice::from_ref(&off_d0),
            std::slice::from_ref(&off_p0),
            4096,
            64 << 10,
            &CreateOptions {
                metadata_mode: MetadataMode::OffArray,
                data_init: DataInitMode::Raw,
                host_config_dir: Some(local_host.clone()),
                ..Default::default()
            },
        )
        .unwrap();

        let text = render_status_offline(Some(scan_dir), None, Some(local_host)).unwrap();
        assert!(text.contains("pool foreign_pm"), "got:\n{text}");
        assert!(
            text.contains("mode: parity-meta   scheme: native   locality: FOREIGN (not imported)"),
            "got:\n{text}"
        );
        assert!(text.contains("ferraidd import foreign_pm"), "got:\n{text}");
        assert!(text.contains("pool local_off"), "got:\n{text}");
        assert!(
            text.contains("mode: off-array   scheme: native   locality: local"),
            "got:\n{text}"
        );
        assert!(text.contains("SingleOffArrayCopy"), "got:\n{text}");
        assert!(text.contains("epoch=0"), "got:\n{text}");
    }
}
