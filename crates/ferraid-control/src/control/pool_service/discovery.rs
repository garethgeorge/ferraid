use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::time::Duration;

use anyhow::{Result, bail, ensure};
use ferraid_core::meta::{ArrayMeta, ConfigPlacement, Guid, MemberRole, MemberState};
use ferraid_proto::rpc::{RpcRequest, RpcResponse};

use crate::control::ipc::{self, RpcClientError};
use ferraid_datapath::disk::device::has_sysfs_holders;
use ferraid_datapath::disk::host_config::{
    effective_intent_dir, host_config_paths_for_pool, matches_pool_selector,
    read_verified_config_img_for_pool, resolve_host_config_dirs, scan_host_configs_in_dirs,
};
use ferraid_datapath::disk::pool_lock::{
    ADMIN_SOCK_FILENAME, MON_SOCK_FILENAME, RuntimeMeta, admin_sock_path, mon_sock_path,
    scan_runtime_pools,
};
use ferraid_datapath::disk::probe::{ProbedPool, probe_pools_in};
use ferraid_datapath::disk::rebuild_state::{read_rebuild_state, rebuild_state_path};
use ferraid_datapath::disk::select::{PoolLocality, classify_pool_locality};

// ---- Unified Pool Discovery & Target Resolution ----------------------------

/// Result of probing a pool's runtime IPC sockets (`admin.sock` / `mon.sock`)
/// via a read-only `Ping`.
#[derive(Debug)]
pub enum PoolLiveness {
    /// Pool answered `Ping` with `Pong`.
    Live,
    /// Runtime state (`meta.json`) exists and probing the socket failed for a
    /// reason other than `NotRunning` (e.g. `Timeout`, `PermissionDenied`,
    /// `Protocol`, `Disconnected`, `Io`).
    Unreachable(RpcClientError),
    /// Pool is not running (no runtime socket or `ENOENT` / `ECONNREFUSED`).
    Stopped,
}

fn clone_io_error(err: &std::io::Error) -> std::io::Error {
    if let Some(code) = err.raw_os_error() {
        std::io::Error::from_raw_os_error(code)
    } else {
        std::io::Error::new(err.kind(), err.to_string())
    }
}

fn clone_rpc_client_error(err: &RpcClientError) -> RpcClientError {
    match err {
        RpcClientError::Rpc { code, message } => RpcClientError::Rpc {
            code: *code,
            message: message.clone(),
        },
        RpcClientError::Conflict(reason) => RpcClientError::Conflict(reason.clone()),
        RpcClientError::FrameTooLarge { limit } => RpcClientError::FrameTooLarge { limit: *limit },
        RpcClientError::Disconnected => RpcClientError::Disconnected,
        RpcClientError::PermissionDenied { path, source } => RpcClientError::PermissionDenied {
            path: path.clone(),
            source: clone_io_error(source),
        },
        RpcClientError::NotRunning { path, source } => RpcClientError::NotRunning {
            path: path.clone(),
            source: clone_io_error(source),
        },
        RpcClientError::Timeout => RpcClientError::Timeout,
        RpcClientError::Protocol(msg) => RpcClientError::Protocol(msg.clone()),
        RpcClientError::Io(source) => RpcClientError::Io(clone_io_error(source)),
    }
}

impl Clone for PoolLiveness {
    fn clone(&self) -> Self {
        match self {
            Self::Live => Self::Live,
            Self::Unreachable(err) => Self::Unreachable(clone_rpc_client_error(err)),
            Self::Stopped => Self::Stopped,
        }
    }
}

impl PoolLiveness {
    /// True iff the pool answered a read-only `Ping` with `Pong`.
    pub const fn is_live(&self) -> bool {
        matches!(self, Self::Live)
    }

    /// True iff probing the runtime socket failed with a non-`NotRunning` error.
    pub const fn is_unreachable(&self) -> bool {
        matches!(self, Self::Unreachable(_))
    }

    /// True iff no live or unreachable runtime socket was observed.
    pub const fn is_stopped(&self) -> bool {
        matches!(self, Self::Stopped)
    }
}

/// Combined live / unreachable / stopped / foreign pool descriptor used by CLI
/// target resolution, `status --all`, `pool list`, and `tui`.
#[derive(Debug, Clone)]
pub struct KnownPool {
    pub pool_guid: Guid,
    pub pool_name: String,
    pub liveness: PoolLiveness,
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

impl KnownPool {
    /// True iff the pool answered a read-only `Ping` with `Pong`.
    pub const fn is_live(&self) -> bool {
        self.liveness.is_live()
    }
}

/// Probe a pool's runtime control sockets (`admin.sock` / `mon.sock`) via a
/// 500 ms read-only `Ping`, preserving `Timeout`, `PermissionDenied`,
/// `Protocol`, and other non-`NotRunning` transport errors as
/// [`PoolLiveness::Unreachable`].
pub fn probe_pool_liveness(admin_sock: &Path, mon_sock: &Path) -> PoolLiveness {
    match ipc::request_read_only_timeout(
        admin_sock,
        mon_sock,
        &RpcRequest::Ping,
        Some(Duration::from_millis(500)),
    ) {
        Ok(RpcResponse::Pong) => PoolLiveness::Live,
        Ok(RpcResponse::Error { code, message }) => {
            PoolLiveness::Unreachable(RpcClientError::Rpc { code, message })
        }
        Ok(RpcResponse::Conflict(reason)) => {
            PoolLiveness::Unreachable(RpcClientError::Conflict(reason))
        }
        Ok(other) => PoolLiveness::Unreachable(RpcClientError::Protocol(format!(
            "unexpected response to ping: {}",
            ipc::response_kind(&other)
        ))),
        Err(RpcClientError::NotRunning { .. }) => PoolLiveness::Stopped,
        Err(err) => PoolLiveness::Unreachable(err),
    }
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
            let copies = paths
                .iter()
                .filter(|p| read_verified_config_img_for_pool(p, guid).is_some())
                .count();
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
            liveness: PoolLiveness::Stopped,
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
                let prev_liveness =
                    std::mem::replace(&mut existing.liveness, PoolLiveness::Stopped);
                *existing = candidate;
                existing.liveness = prev_liveness;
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
            let liveness = probe_pool_liveness(&admin_sock, &mon_sock);
            if let Some(existing) = by_guid.get_mut(&guid) {
                match (&existing.liveness, liveness) {
                    (PoolLiveness::Stopped, next @ PoolLiveness::Unreachable(_))
                    | (
                        PoolLiveness::Stopped | PoolLiveness::Unreachable(_),
                        next @ PoolLiveness::Live,
                    ) => {
                        existing.liveness = next;
                        existing.admin_sock = admin_sock;
                        existing.mon_sock = mon_sock;
                        existing.pool_name = rmeta.pool_name.clone();
                        existing.runtime_meta = Some(rmeta);
                    }
                    (PoolLiveness::Stopped, PoolLiveness::Stopped)
                        if existing.runtime_meta.is_none() =>
                    {
                        existing.admin_sock = admin_sock;
                        existing.mon_sock = mon_sock;
                        existing.runtime_meta = Some(rmeta);
                    }
                    _ => {}
                }
            } else if !liveness.is_stopped() {
                // Live or unreachable unregistered pool running in this run_dir.
                by_guid.insert(
                    guid,
                    KnownPool {
                        pool_guid: guid,
                        pool_name: rmeta.pool_name.clone(),
                        liveness,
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

/// Deduplicate probed replica paths by `meta_part_uuid`, preferring top-level
/// devices (`!has_holders(&p)`) over held backing slaves (e.g. `loop0` under
/// `dm-0`), and return `(deduped_by_meta_uuid, unkeyed_count)`.
fn dedup_probed_member_paths(
    member_paths: Vec<(PathBuf, Option<Guid>)>,
    mut has_holders: impl FnMut(&Path) -> bool,
) -> (BTreeMap<Guid, PathBuf>, usize) {
    let mut by_meta_uuid: BTreeMap<Guid, (PathBuf, bool)> = BTreeMap::new();
    let mut unkeyed_count = 0usize;
    for (path, meta_part_uuid_opt) in member_paths {
        match meta_part_uuid_opt {
            Some(mpu) => {
                let held = has_holders(&path);
                match by_meta_uuid.get_mut(&mpu) {
                    Some((existing_path, existing_held)) => {
                        if *existing_held && !held {
                            *existing_path = path;
                            *existing_held = false;
                        }
                    }
                    None => {
                        by_meta_uuid.insert(mpu, (path, held));
                    }
                }
            }
            None => {
                unkeyed_count += 1;
            }
        }
    }
    let winners = by_meta_uuid
        .into_iter()
        .map(|(mpu, (path, _))| (mpu, path))
        .collect();
    (winners, unkeyed_count)
}

fn apply_probed_pool_group(
    entry: &mut KnownPool,
    group: ProbedPool,
    has_holders: impl FnMut(&Path) -> bool,
) {
    if entry.meta.is_none() || (group.seqno, group.epoch) > (entry.config_seqno, entry.config_epoch)
    {
        entry.config_seqno = group.seqno;
        entry.config_epoch = group.epoch;
        if entry.pool_name.is_empty() || entry.liveness.is_stopped() {
            entry.pool_name = group.meta.array_name.to_string();
        }
        entry.meta = Some(group.meta);
    }
    let (deduped_by_meta, unkeyed_count) =
        dedup_probed_member_paths(group.member_paths, has_holders);
    let meta = entry.meta.as_ref().expect("entry.meta initialized above");
    let mut matched_active = 0usize;
    for (mpu, path) in deduped_by_meta {
        if let Some(m) = meta
            .members
            .iter()
            .find(|m| m.meta_part_uuid.map(|u| u.as_guid()) == Some(mpu))
        {
            entry
                .member_paths
                .insert(m.part_uuid.as_guid(), path.display().to_string());
            matched_active += 1;
        }
    }
    entry.config_replica_count += matched_active + unkeyed_count;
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
                liveness: PoolLiveness::Stopped,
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
            apply_probed_pool_group(entry, group, has_sysfs_holders);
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

fn require_live_pool(target: KnownPool) -> Result<KnownPool> {
    match target.liveness {
        PoolLiveness::Live => Ok(target),
        PoolLiveness::Unreachable(err) => Err(anyhow::Error::from(err).context(format!(
            "pool '{}' control socket is unreachable",
            target.pool_name
        ))),
        PoolLiveness::Stopped => bail!(
            "pool '{}' is not running (run `ferraid up {}` first)",
            target.pool_name,
            target.pool_name
        ),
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
        let live_only: Vec<KnownPool> = pools.iter().filter(|p| p.is_live()).cloned().collect();
        if live_only.len() == 1 {
            return Ok(live_only.into_iter().next().unwrap());
        }
        if live_only.len() > 1 {
            return Ok(match_pool_in_list(&live_only, None, true)?.clone());
        }
        let target = match_pool_in_list(pools, None, true)?.clone();
        return require_live_pool(target);
    }

    let target = match_pool_in_list(pools, query, allow_auto_single)?.clone();
    require_live_pool(target)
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

#[cfg(test)]
mod tests {
    use super::*;
    use ferraid_core::meta::{
        ARRAY_META_FORMAT_VERSION, DEFAULT_IO_ALIGN, MemberMeta, MetaPartUuid, PayloadPartUuid,
        PoolGuid, PoolName,
    };
    use ferraid_core::parity::{DataSlot, ParityKind};

    fn five_member_meta() -> (ArrayMeta, Vec<(Guid, Guid)>) {
        let array_guid = PoolGuid::try_from(Guid([0xaa; 16])).unwrap();
        let mut members = Vec::new();
        let mut uuids = Vec::new();
        for i in 0u8..5 {
            let pu = PayloadPartUuid::try_from(Guid([0x10 + i; 16])).unwrap();
            let mu = MetaPartUuid::try_from(Guid([0x50 + i; 16])).unwrap();
            uuids.push((pu.as_guid(), mu.as_guid()));
            if i < 3 {
                members.push(MemberMeta::new_data(
                    pu,
                    DataSlot::new(i).unwrap(),
                    MemberState::Ok,
                    16 << 20,
                    Some(mu),
                ));
            } else {
                let kind = if i == 3 { ParityKind::P } else { ParityKind::Q };
                members.push(MemberMeta::new_parity(
                    pu,
                    kind,
                    MemberState::Ok,
                    16 << 20,
                    0,
                    Some(mu),
                    None,
                ));
            }
        }
        let meta = ArrayMeta {
            format_version: ARRAY_META_FORMAT_VERSION,
            config_placement: ConfigPlacement::All,
            array_guid,
            array_name: PoolName::new("demo").unwrap(),
            granule_size: 4096,
            region_size: 64 << 10,
            io_align: DEFAULT_IO_ALIGN,
            expected_host_replicas: 1,
            members,
            lineage: Vec::new(),
        };
        (meta, uuids)
    }

    fn empty_known_pool(guid: Guid) -> KnownPool {
        KnownPool {
            pool_guid: guid,
            pool_name: String::new(),
            liveness: PoolLiveness::Stopped,
            runtime_meta: None,
            admin_sock: PathBuf::from("/run/ferraid/pools/demo/admin.sock"),
            mon_sock: PathBuf::from("/run/ferraid/pools/demo/mon.sock"),
            meta: None,
            config_seqno: 0,
            config_epoch: 0,
            locality: PoolLocality::Local,
            member_paths: BTreeMap::new(),
            config_replica_count: 0,
            config_redundancy_warning: None,
            rebuild_pending: false,
        }
    }

    #[test]
    fn stacked_dm_and_loop_replicas_dedup_before_counting_and_prefer_non_holder() {
        let (meta, uuids) = five_member_meta();
        let guid = meta.array_guid.as_guid();
        let names = ["demo-d0", "demo-d1", "demo-d2", "demo-p0", "demo-p1"];

        // Test BOTH discovery orderings: `dm-*` before `loop*` AND `loop*` before `dm-*`.
        for loops_first in [false, true] {
            let mut member_paths = Vec::new();
            let dms: Vec<(PathBuf, Option<Guid>)> = (0..5)
                .map(|i| {
                    (
                        PathBuf::from(format!("/dev/mapper/{}", names[i])),
                        Some(uuids[i].1),
                    )
                })
                .collect();
            let loops: Vec<(PathBuf, Option<Guid>)> = (0..5)
                .map(|i| (PathBuf::from(format!("/dev/loop{i}")), Some(uuids[i].1)))
                .collect();
            if loops_first {
                member_paths.extend(loops);
                member_paths.extend(dms);
            } else {
                member_paths.extend(dms);
                member_paths.extend(loops);
            }

            let group = ProbedPool {
                array_guid: guid,
                meta: meta.clone(),
                seqno: 1,
                epoch: 0,
                member_paths,
            };

            let mut entry = empty_known_pool(guid);
            apply_probed_pool_group(&mut entry, group, |p| {
                p.file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| n.starts_with("loop"))
            });

            assert_eq!(
                entry.config_replica_count, 5,
                "loops_first={loops_first}: stacked dm+loop must count 5 replicas, not 10"
            );
            assert_eq!(entry.member_paths.len(), 5);
            for (i, (pu, _)) in uuids.iter().enumerate() {
                assert_eq!(
                    entry.member_paths.get(pu).map(String::as_str),
                    Some(format!("/dev/mapper/{}", names[i]).as_str()),
                    "loops_first={loops_first}: member {i} must prefer top-level dm alias over held loop"
                );
            }
        }
    }

    #[test]
    fn dedup_probed_member_paths_keeps_held_only_fallback_and_unkeyed_entries() {
        let mu0 = Guid([0x01; 16]);
        let mu1 = Guid([0x02; 16]);
        let input = vec![
            (PathBuf::from("/dev/loop0"), Some(mu0)),
            (PathBuf::from("/dev/loop1"), Some(mu1)),
            (PathBuf::from("/dev/dm-1"), Some(mu1)),
            (PathBuf::from("/dev/raw0"), None),
        ];

        let (winners, unkeyed_count) = dedup_probed_member_paths(input, |p| {
            p.file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.starts_with("loop"))
        });

        assert_eq!(winners.len(), 2);
        assert_eq!(unkeyed_count, 1);
        assert_eq!(winners.get(&mu0), Some(&PathBuf::from("/dev/loop0")));
        assert_eq!(winners.get(&mu1), Some(&PathBuf::from("/dev/dm-1")));
    }

    #[test]
    fn apply_probed_pool_group_ignores_retired_replaced_replicas_in_count() {
        let (meta, uuids) = five_member_meta();
        let guid = meta.array_guid.as_guid();
        let names = [
            "demo-d0",
            "demo-spare0",
            "demo-spare1",
            "demo-p0",
            "demo-p1",
        ];

        let mut member_paths: Vec<(PathBuf, Option<Guid>)> = (0..5)
            .map(|i| {
                (
                    PathBuf::from(format!("/dev/mapper/{}", names[i])),
                    Some(uuids[i].1),
                )
            })
            .collect();
        // Two retired replaced disks (e.g. unheld /dev/loop1 & /dev/loop2 after dm-error reload)
        // carrying stale meta_part_uuids absent from the active ArrayMeta.
        member_paths.push((PathBuf::from("/dev/loop1"), Some(Guid([0x91; 16]))));
        member_paths.push((PathBuf::from("/dev/loop2"), Some(Guid([0x92; 16]))));

        let group = ProbedPool {
            array_guid: guid,
            meta,
            seqno: 5,
            epoch: 2,
            member_paths,
        };

        let mut entry = empty_known_pool(guid);
        apply_probed_pool_group(&mut entry, group, |_| false);

        assert_eq!(entry.member_paths.len(), 5);
        assert_eq!(entry.config_replica_count, 5);
    }

    #[test]
    fn apply_probed_pool_group_excludes_retired_replica_when_host_entry_is_newer() {
        let (newer_meta, uuids) = five_member_meta();
        let guid = newer_meta.array_guid.as_guid();

        // Pre-populate entry with newer host ArrayMeta (seqno 5, epoch 3).
        let mut entry = empty_known_pool(guid);
        entry.pool_name = "demo".into();
        entry.config_seqno = 5;
        entry.config_epoch = 3;
        entry.meta = Some(newer_meta.clone());

        // Probed disk group is older (seqno 2, epoch 1) and still carries a retired member
        // whose meta_part_uuid is absent from the newer host ArrayMeta.
        let mut older_meta = newer_meta.clone();
        let retired_pu = PayloadPartUuid::try_from(Guid([0x88; 16])).unwrap();
        let retired_mu = MetaPartUuid::try_from(Guid([0x99; 16])).unwrap();
        older_meta.members.push(MemberMeta::new_data(
            retired_pu,
            DataSlot::new(3).unwrap(),
            MemberState::Ok,
            16 << 20,
            Some(retired_mu),
        ));
        let mut member_paths: Vec<(PathBuf, Option<Guid>)> = (0..5)
            .map(|i| (PathBuf::from(format!("/dev/disk{i}")), Some(uuids[i].1)))
            .collect();
        member_paths.push((PathBuf::from("/dev/retired"), Some(retired_mu.as_guid())));

        let older_group = ProbedPool {
            array_guid: guid,
            meta: older_meta,
            seqno: 2,
            epoch: 1,
            member_paths,
        };
        apply_probed_pool_group(&mut entry, older_group, |_| false);

        assert_eq!(entry.config_seqno, 5);
        assert_eq!(entry.config_epoch, 3);
        assert_eq!(entry.member_paths.len(), 5);
        assert_eq!(entry.config_replica_count, 5);
        assert!(!entry.member_paths.contains_key(&retired_pu.as_guid()));
    }

    #[test]
    fn discover_local_pools_emits_single_config_copy_when_second_host_copy_is_zero_byte_or_wrong_guid()
     {
        use crate::test_support::tempdir;
        use ferraid_core::config_store::{ConfigMirror, ReplicaId};
        use ferraid_core::file_dev::FileDev;
        use ferraid_datapath::disk::host_config::{create_or_ensure_config_img, host_config_path};

        let tmp = tempdir();
        let run_dir = tmp.path().join("run");
        let dir_a = tmp.path().join("host-a");
        let dir_b = tmp.path().join("host-b");
        std::fs::create_dir_all(&run_dir).unwrap();

        let (mut meta, _) = five_member_meta();
        meta.config_placement = ConfigPlacement::Host;
        meta.expected_host_replicas = 2;
        for m in &mut meta.members {
            m.meta_part_uuid = None;
        }
        let guid = meta.array_guid.as_guid();

        let cfg_a = host_config_path(&dir_a.join(guid.to_hex()));
        create_or_ensure_config_img(&cfg_a).unwrap();
        smol::block_on(ConfigMirror::format(
            vec![(FileDev::open(&cfg_a, true).unwrap(), ReplicaId::Host(0))],
            meta.clone(),
        ))
        .unwrap();

        // Second host dir has a 0-byte `config.img` -> MUST still emit SingleConfigCopy.
        let cfg_b = host_config_path(&dir_b.join(guid.to_hex()));
        std::fs::create_dir_all(cfg_b.parent().unwrap()).unwrap();
        std::fs::write(&cfg_b, b"").unwrap();

        let pools = discover_local_pools(&run_dir, &[dir_a.clone(), dir_b.clone()]);
        assert_eq!(pools.len(), 1);
        assert!(
            pools[0]
                .config_redundancy_warning
                .as_deref()
                .is_some_and(|w| w.contains("SingleConfigCopy")),
            "1 valid + 1 0-byte host config.img must emit SingleConfigCopy, got: {:?}",
            pools[0].config_redundancy_warning
        );

        // Second host dir has a valid ConfigPage for a DIFFERENT array_guid -> STILL SingleConfigCopy.
        let mut other_meta = meta.clone();
        other_meta.array_guid = PoolGuid::try_from(Guid([0xbb; 16])).unwrap();
        other_meta.array_name = PoolName::new("other").unwrap();
        create_or_ensure_config_img(&cfg_b).unwrap();
        smol::block_on(ConfigMirror::format(
            vec![(FileDev::open(&cfg_b, true).unwrap(), ReplicaId::Host(0))],
            other_meta,
        ))
        .unwrap();

        let pools_wrong = discover_local_pools(&run_dir, &[dir_a.clone(), dir_b.clone()]);
        let target = pools_wrong
            .iter()
            .find(|p| p.pool_guid == guid)
            .expect("target pool discovered");
        assert!(
            target
                .config_redundancy_warning
                .as_deref()
                .is_some_and(|w| w.contains("SingleConfigCopy")),
            "1 valid + 1 wrong-guid host copy must emit SingleConfigCopy, got: {:?}",
            target.config_redundancy_warning
        );

        // Once dir_b holds a valid ConfigPage matching `guid`, SingleConfigCopy clears.
        smol::block_on(ConfigMirror::format(
            vec![(FileDev::open(&cfg_b, true).unwrap(), ReplicaId::Host(1))],
            meta,
        ))
        .unwrap();
        let pools_ok = discover_local_pools(&run_dir, &[dir_a, dir_b]);
        assert_eq!(pools_ok.len(), 1);
        assert_eq!(pools_ok[0].config_redundancy_warning, None);
    }
}
