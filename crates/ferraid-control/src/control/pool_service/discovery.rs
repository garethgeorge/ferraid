use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::time::Duration;

use anyhow::{Result, bail, ensure};
use ferraid_core::meta::{ArrayMeta, ConfigPlacement, Guid, MemberRole, MemberState};
use ferraid_proto::rpc::{RpcRequest, RpcResponse};

use crate::control::ipc;
use ferraid_datapath::disk::host_config::{
    effective_intent_dir, host_config_paths_for_pool, matches_pool_selector,
    resolve_host_config_dirs, scan_host_configs_in_dirs,
};
use ferraid_datapath::disk::pool_lock::{
    ADMIN_SOCK_FILENAME, MON_SOCK_FILENAME, RuntimeMeta, admin_sock_path, mon_sock_path,
    scan_runtime_pools,
};
use ferraid_datapath::disk::probe::probe_pools_in;
use ferraid_datapath::disk::rebuild_state::{read_rebuild_state, rebuild_state_path};
use ferraid_datapath::disk::select::{PoolLocality, classify_pool_locality};

// ---- Unified Pool Discovery & Target Resolution ----------------------------

/// Combined live / stopped / foreign pool descriptor used by CLI target
/// resolution, `status --all`, `pool list`, and `tui`.
#[derive(Debug, Clone)]
pub struct KnownPool {
    pub pool_guid: Guid,
    pub pool_name: String,
    pub is_live: bool,
    pub runtime_meta: Option<RuntimeMeta>,
    pub admin_sock: PathBuf,
    pub mon_sock: PathBuf,
    pub meta: Option<ArrayMeta>,
    pub config_seqno: u64,
    pub config_epoch: u64,
    pub locality: PoolLocality,
    pub member_paths: BTreeMap<Guid, String>,
    pub config_replica_count: usize,
    pub config_redundancy_warning: Option<String>,
    /// True when `<pools_base>/<pool_guid>/rebuild.state` exists and targets a
    /// currently failed member (interrupted disk rebuild pending resume).
    pub rebuild_pending: bool,
}

/// Check if a pool answers `RpcRequest::Ping` via either `admin.sock` or
/// `mon.sock` (`IpcClient::connect_read_only`).
pub fn socket_answers_ping_read_only(admin_sock: &Path, mon_sock: &Path) -> bool {
    matches!(
        ipc::request_read_only_timeout(
            admin_sock,
            mon_sock,
            &RpcRequest::Ping,
            Some(Duration::from_millis(500)),
        ),
        Ok(RpcResponse::Pong)
    )
}

/// Discover all local pools (live `<run_dir>/pools/*/meta.json` + local stopped
/// `<dir>/*/config.img` across equal `host_config_dirs`), merged by `pool_guid`.
/// Strictly read-only (zero member block-device IO).
pub fn discover_local_pools(run_dir: &Path, host_config_dirs: &[PathBuf]) -> Vec<KnownPool> {
    let mut by_guid: BTreeMap<Guid, KnownPool> = BTreeMap::new();
    let host_dirs = resolve_host_config_dirs(host_config_dirs);
    let intent_base = effective_intent_dir(None, &host_dirs);

    // 1. Local stopped / registered host configs (`<dir>/*/config.img`).
    for (_path, env) in scan_host_configs_in_dirs(&host_dirs) {
        let guid = env.meta.array_guid.as_guid();
        let redundancy_warning = if env.meta.config_placement == ConfigPlacement::Host {
            let paths = host_config_paths_for_pool(&host_dirs, guid);
            let copies = paths.iter().filter(|p| p.is_file()).count();
            if copies <= 1 {
                let parity_count = env.meta.members_of(MemberRole::Parity).count();
                Some(format!(
                    "SingleConfigCopy: host-only config placement with P={parity_count} parity has only {copies} config.img copy (pass repeatable --host-config-dir <DIR>)"
                ))
            } else {
                None
            }
        } else {
            None
        };
        let admin_sock = admin_sock_path(run_dir, guid);
        let mon_sock = mon_sock_path(run_dir, guid);
        let rebuild_pending = read_rebuild_state(&rebuild_state_path(&intent_base, &guid.to_hex()))
            .ok()
            .flatten()
            .is_some_and(|st| {
                st.array_guid.as_guid() == guid
                    && env.meta.members.iter().any(|m| {
                        m.state == MemberState::Failed
                            && m.role() == st.member_role
                            && m.part_uuid == st.old_part_uuid
                    })
            });
        let candidate = KnownPool {
            pool_guid: guid,
            pool_name: env.meta.array_name.to_string(),
            is_live: false,
            runtime_meta: None,
            admin_sock,
            mon_sock,
            meta: Some(env.meta),
            config_seqno: env.seqno,
            config_epoch: env.epoch,
            locality: PoolLocality::Local,
            member_paths: BTreeMap::new(),
            config_replica_count: 0,
            config_redundancy_warning: redundancy_warning,
            rebuild_pending,
        };
        match by_guid.get_mut(&guid) {
            Some(existing)
                if existing.meta.is_some()
                    && (existing.config_seqno, existing.config_epoch)
                        >= (candidate.config_seqno, candidate.config_epoch) => {}
            Some(existing) => {
                let was_live = existing.is_live;
                *existing = candidate;
                existing.is_live |= was_live;
            }
            None => {
                by_guid.insert(guid, candidate);
            }
        }
    }

    // 2. Runtime pool directories (`/run/ferraid/pools/*/meta.json`).
    if let Ok(live_entries) = scan_runtime_pools(run_dir) {
        for (dir, rmeta) in live_entries {
            let Ok(guid) = Guid::parse(&rmeta.pool_guid) else {
                continue;
            };
            let admin_sock = dir.join(ADMIN_SOCK_FILENAME);
            let mon_sock = dir.join(MON_SOCK_FILENAME);
            let is_live = socket_answers_ping_read_only(&admin_sock, &mon_sock);
            if let Some(existing) = by_guid.get_mut(&guid) {
                existing.is_live |= is_live;
                if is_live {
                    existing.admin_sock = admin_sock;
                    existing.mon_sock = mon_sock;
                    existing.pool_name = rmeta.pool_name.clone();
                    existing.runtime_meta = Some(rmeta);
                } else if existing.runtime_meta.is_none() {
                    existing.admin_sock = admin_sock;
                    existing.mon_sock = mon_sock;
                    existing.runtime_meta = Some(rmeta);
                }
            } else if is_live {
                // Live unregistered pool running in this run_dir.
                by_guid.insert(
                    guid,
                    KnownPool {
                        pool_guid: guid,
                        pool_name: rmeta.pool_name.clone(),
                        is_live: true,
                        runtime_meta: Some(rmeta),
                        admin_sock,
                        mon_sock,
                        meta: None,
                        config_seqno: 0,
                        config_epoch: 0,
                        locality: PoolLocality::Local,
                        member_paths: BTreeMap::new(),
                        config_replica_count: 0,
                        config_redundancy_warning: None,
                        rebuild_pending: false,
                    },
                );
            }
        }
    }

    let mut list: Vec<KnownPool> = by_guid.into_values().collect();
    list.sort_by(|a, b| {
        a.pool_name
            .cmp(&b.pool_name)
            .then_with(|| a.pool_guid.0.cmp(&b.pool_guid.0))
    });
    list
}

/// Discover live, stopped local, and (when `scan_dir` is provided or readable as
/// root) on-disk foreign pools. Strictly read-only.
pub fn discover_all_pools(
    run_dir: &Path,
    host_config_dirs: &[PathBuf],
    scan_dir: Option<&Path>,
    include_device_scan: bool,
) -> Result<Vec<KnownPool>> {
    let host_dirs = resolve_host_config_dirs(host_config_dirs);
    let mut pools: BTreeMap<Guid, KnownPool> = BTreeMap::new();

    for kp in discover_local_pools(run_dir, &host_dirs) {
        pools.insert(kp.pool_guid, kp);
    }

    let explicit_scan = scan_dir.is_some();

    if include_device_scan || explicit_scan {
        let groups = match probe_pools_in(scan_dir) {
            Ok(g) => g,
            Err(_) if !explicit_scan => BTreeMap::new(),
            Err(e) => return Err(e),
        };
        for (guid, group) in groups {
            let entry = pools.entry(guid).or_insert_with(|| KnownPool {
                pool_guid: guid,
                pool_name: String::new(),
                is_live: false,
                runtime_meta: None,
                admin_sock: admin_sock_path(run_dir, guid),
                mon_sock: mon_sock_path(run_dir, guid),
                meta: None,
                config_seqno: 0,
                config_epoch: 0,
                locality: classify_pool_locality(guid, &host_dirs),
                member_paths: BTreeMap::new(),
                config_replica_count: 0,
                config_redundancy_warning: None,
                rebuild_pending: false,
            });
            if entry.meta.is_none()
                || (group.seqno, group.epoch) > (entry.config_seqno, entry.config_epoch)
            {
                entry.config_seqno = group.seqno;
                entry.config_epoch = group.epoch;
                if entry.pool_name.is_empty() || !entry.is_live {
                    entry.pool_name = group.meta.array_name.to_string();
                }
                entry.meta = Some(group.meta);
            }
            entry.config_replica_count += group.member_paths.len();
            if let Some(ref meta) = entry.meta {
                for (p, meta_part_uuid_opt) in group.member_paths {
                    if let Some(mpu) = meta_part_uuid_opt
                        && let Some(m) = meta
                            .members
                            .iter()
                            .find(|m| m.meta_part_uuid.map(|u| u.as_guid()) == Some(mpu))
                    {
                        entry
                            .member_paths
                            .insert(m.part_uuid.as_guid(), p.display().to_string());
                    }
                }
            }
        }
    }

    let mut list: Vec<KnownPool> = pools.into_values().collect();
    list.sort_by(|a, b| {
        a.pool_name
            .cmp(&b.pool_name)
            .then_with(|| a.pool_guid.0.cmp(&b.pool_guid.0))
    });
    Ok(list)
}

/// Pure pool target matcher:
/// - Exact `pool_name` match OR exact full GUID hex OR unique `>= 4`-char hex
///   GUID prefix.
/// - Single-pool auto-selection when `query.is_none()` ONLY if
///   `allow_auto_single == true`.
/// - Ambiguous prefixes fail with a clear candidate listing.
pub fn match_pool_in_list<'a>(
    pools: &'a [KnownPool],
    query: Option<&str>,
    allow_auto_single: bool,
) -> Result<&'a KnownPool> {
    match query {
        None => {
            if !allow_auto_single {
                bail!("pool name or GUID prefix is required for this command");
            }
            match pools.len() {
                0 => bail!("no local ferraid pools found"),
                1 => Ok(&pools[0]),
                _ => {
                    let names: Vec<String> = pools
                        .iter()
                        .map(|p| format!("{} ({})", p.pool_name, p.pool_guid.short_hex()))
                        .collect();
                    bail!(
                        "multiple pools found ({}); specify <pool> explicitly",
                        names.join(", ")
                    );
                }
            }
        }
        Some(q) => {
            let trimmed = q.trim();
            ensure!(
                !trimmed.is_empty(),
                "pool name or GUID prefix must not be empty"
            );

            // 1. Exact pool name match.
            let exact_name: Vec<&KnownPool> =
                pools.iter().filter(|p| p.pool_name == trimmed).collect();
            if exact_name.len() == 1 {
                return Ok(exact_name[0]);
            }
            if exact_name.len() > 1 {
                let cands: Vec<String> = exact_name
                    .iter()
                    .map(|p| format!("{} ({})", p.pool_name, p.pool_guid.short_hex()))
                    .collect();
                bail!(
                    "multiple pools named '{trimmed}': {}; disambiguate by GUID prefix",
                    cands.join(", ")
                );
            }

            // 2. Exact full GUID or unique >=4-char hex GUID prefix match.
            let selector_matches: Vec<&KnownPool> = pools
                .iter()
                .filter(|p| matches_pool_selector(trimmed, "", &p.pool_guid))
                .collect();
            match selector_matches.len() {
                1 => return Ok(selector_matches[0]),
                n if n > 1 => {
                    let cands: Vec<String> = selector_matches
                        .iter()
                        .map(|p| format!("{} ({})", p.pool_name, p.pool_guid.short_hex()))
                        .collect();
                    bail!(
                        "ambiguous pool GUID prefix '{trimmed}' matches {n} pools: {}",
                        cands.join(", ")
                    );
                }
                _ => {}
            }

            bail!("pool '{trimmed}' not found");
        }
    }
}

/// Resolve a live running pool from a pre-discovered pool slice.
///
/// When `query.is_none() && allow_auto_single`, auto-picks the sole live pool
/// even if one or more stopped pools are also registered on this host (`P2-K1`).
pub fn resolve_live_pool_from(
    pools: &[KnownPool],
    query: Option<&str>,
    allow_auto_single: bool,
) -> Result<KnownPool> {
    if query.is_none() && allow_auto_single {
        let live_only: Vec<KnownPool> = pools.iter().filter(|p| p.is_live).cloned().collect();
        if live_only.len() == 1 {
            return Ok(live_only.into_iter().next().unwrap());
        }
        if live_only.len() > 1 {
            return Ok(match_pool_in_list(&live_only, None, true)?.clone());
        }
        let target = match_pool_in_list(pools, None, true)?.clone();
        ensure!(
            target.is_live,
            "pool '{}' is not running (run `ferraid up {}` first)",
            target.pool_name,
            target.pool_name
        );
        return Ok(target);
    }

    let target = match_pool_in_list(pools, query, allow_auto_single)?.clone();
    ensure!(
        target.is_live,
        "pool '{}' is not running (run `ferraid up {}` first)",
        target.pool_name,
        target.pool_name
    );
    Ok(target)
}

/// Resolve a live running pool's control sockets (`<run_dir>/pools/<guid>/{admin,mon}.sock`).
pub fn resolve_live_pool(
    query: Option<&str>,
    allow_auto_single: bool,
    run_dir: &Path,
    host_config_dirs: &[PathBuf],
) -> Result<KnownPool> {
    let pools = discover_local_pools(run_dir, host_config_dirs);
    resolve_live_pool_from(&pools, query, allow_auto_single)
}
