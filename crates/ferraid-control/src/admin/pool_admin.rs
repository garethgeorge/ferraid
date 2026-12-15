//! OFFLINE pool administration across [`MetadataMode::Gpt`] and
//! [`MetadataMode::External`]:
//!
//! - `open_pool` / `open_pool_in` — open a stopped pool in `Gpt` (symmetric
//!   Partition 2 across every member disk + `PosixHostConfigStore`) or
//!   `External` (`PosixHostConfigStore` with `disks = []`).
//! - `add_data_disks` / `add_data_disks_with_options` — grow a stopped pool
//!   with new data disks (symmetric GPT Partition 1 + Partition 2 or
//!   `--keep-existing-data` Partition 2 append in `Gpt`, joining Partition 2
//!   into `ConfigMirror`; zero-touch read-only binding in `External`).
//! - `remove_disk` / `remove_disk_with_options` / `remove_disk_with_wipe` —
//!   drop a parity member or a failed member, optionally wiping Partition 2
//!   metadata on `Gpt` disks and cleaning up trailing external `intent_p{j}.img`
//!   files when external intent logs are active.
//! - `import_pool` — foreign pool import: materializes local
//!   `PosixHostConfigStore` + `mirrors.conf` from surviving Partition 2
//!   replicas (even if all parity disks and `/var/lib/ferraid` were lost!) and
//!   bumps all parity epochs by default unless `--trust-existing-parity` is given.
//! - `rebind_disks` — explicitly rebind `DataDiskIdentity` fields for stopped
//!   `External` pools.
//!
//! All offline verbs run only while no daemon serves the pool (synchronous
//! [`FileDev`] IO driven with `smol::block_on`) and strictly preserve the
//! crash-safety ordering invariant: every parity intent log is marked
//! ALL-DIRTY, durably, **before** any config commit that invalidates parity.

use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail, ensure};
use ferraid_core::blockdev::BLOCK_ALIGN;
use ferraid_core::config_store::{ConfigMirror, read_best};
use ferraid_core::dev_adapters::WindowedDev;
use ferraid_core::file_dev::FileDev;
use ferraid_core::layout::ArrayLayout;
use ferraid_core::meta::{
    ArrayMeta, DataDiskIdentity, Guid, MemberMeta, MemberRole, MemberState, MetadataMode,
};
use ferraid_core::meta_region::MetaGeometry;

use crate::admin::pool_create::{DataInitMode, best_effort_udevadm_settle};
use ferraid_datapath::disk::device::{
    collect_hw_ids, is_block_partition, lookup_kernel_partition_gpt_by_path, open_locked_ro,
    open_locked_rw,
};
use ferraid_datapath::disk::discovery::identity_bind::BindPolicy;
use ferraid_datapath::disk::discovery::{
    AnchoredReplica, AssembleOptions, DeviceKey, FileOpener, InspectOptions, PoolLocality,
    ScanDirs, assemble_pool, classify_pool_locality, inspect_candidate_sources, scan_candidates_in,
    scan_gpt_meta_fast_path,
};
use ferraid_datapath::disk::host_config::{
    PosixHostConfigStore, host_pools_dir, matches_pool_selector, matches_pool_selector_hex,
    resolve_intent_log_dir, scan_host_configs, store_for_pool, write_mirrors_conf,
};
use ferraid_datapath::disk::member_format::{
    PlannedGptMember, ZeroTouchMember, commit_gpt_member, external_intent_path,
    format_external_intent, format_parity_intent, generate_guid, intent_params_with_epoch,
    plan_gpt_member, probe_zero_touch_member, wipe_member_disk,
};
use ferraid_datapath::disk::preflight::{
    PreflightOpts, TargetRole, check_mounts_and_holders, dedup_canonical_devices,
    preflight_check_target,
};

/// A pool opened OFFLINE: the agreed config, its unified monomorphized
/// [`ConfigMirror`], located member handles, and held exclusive locks.
pub struct LocatedPool {
    /// The adopted (highest-seqno) config document.
    pub meta: ArrayMeta,
    /// Its committed seqno.
    pub seqno: u64,
    /// Unified monomorphized config mirror (`Gpt` uses Partition 2 windows on
    /// ALL active members — data and parity alike — plus `PosixHostConfigStore`;
    /// `External` uses `disks = []` + `PosixHostConfigStore`).
    pub mirror: ConfigMirror<WindowedDev<FileDev>, PosixHostConfigStore>,
    /// Located member disks by member GUID.
    pub disks: BTreeMap<Guid, LocatedDisk>,
    /// Whether this pool has a local `config.json` in `host_config_dir`.
    pub locality: PoolLocality,
    /// Host config base directory used when opening this pool.
    pub host_config_dir: Option<PathBuf>,
    /// Resolved external intent-log directory (`intent_p*.img`), if active
    /// (always `Some` for `External`, and `Some` for `Gpt` when `meta_dir.link`
    /// is configured; `None` for on-disk Parity Partition 2 intent logs).
    pub intent_log_dir: Option<PathBuf>,
    /// Exclusive `flock` handles kept alive for the lifetime of `LocatedPool`.
    _locks: Vec<File>,
}

/// One located member disk.
pub struct LocatedDisk {
    pub path: PathBuf,
    pub dev: FileDev,
    /// Partition 2 metadata container geometry (`Some` for every `Gpt` member
    /// — data and parity alike; `None` for `External`).
    pub geom: Option<MetaGeometry>,
    /// Metadata container `(dev, base_offset, len)` for on-disk config/intent IO.
    pub meta_dev: Option<(FileDev, u64, u64)>,
    /// Separate Partition 2 path when distinct from `path` (kernel partition nodes).
    pub meta_path: Option<PathBuf>,
    /// Payload byte offset inside `dev`.
    pub payload_offset: u64,
    /// Logical payload length in bytes.
    pub payload_len: u64,
}

impl LocatedDisk {
    /// Build a [`WindowedDev<FileDev>`] over this member's metadata container.
    fn meta_window(&self) -> Result<Option<(WindowedDev<FileDev>, MetaGeometry)>> {
        let (Some((mdev, base, len)), Some(geom)) = (&self.meta_dev, self.geom) else {
            return Ok(None);
        };
        let win = WindowedDev::new(mdev.clone(), *base, *len)
            .map_err(|e| anyhow::anyhow!("metadata window on {}: {e}", self.path.display()))?;
        Ok(Some((win, geom)))
    }

    /// Build a [`WindowedDev<FileDev>`] over this parity member's intent window.
    fn intent_window(&self) -> Result<WindowedDev<FileDev>> {
        let (Some((mdev, base, _len)), Some(geom)) = (&self.meta_dev, self.geom) else {
            bail!(
                "parity disk {} has no on-disk metadata geometry for intent log",
                self.path.display()
            );
        };
        WindowedDev::new(mdev.clone(), *base, geom.intent_window_len())
            .map_err(|e| anyhow::anyhow!("intent window on {}: {e}", self.path.display()))
    }
}

fn scan_default_system_paths() -> Vec<PathBuf> {
    let mut paths = Vec::new();
    let dirs = ScanDirs::default();
    if let Some(ref d) = dirs.by_parttypeuuid
        && d.is_dir()
        && let Ok(cands) = scan_gpt_meta_fast_path(d)
    {
        for c in cands {
            paths.push(c.path);
        }
    }
    if let Some(ref d) = dirs.by_id
        && d.is_dir()
        && let Ok(cands) = scan_candidates_in(&ScanDirs {
            by_id: Some(d.clone()),
            by_partuuid: dirs.by_partuuid.filter(|p| p.is_dir()),
            by_parttypeuuid: dirs.by_parttypeuuid.filter(|p| p.is_dir()),
        })
    {
        for c in cands {
            paths.push(c.path);
        }
    }
    paths
}

fn open_pool_internal(
    pool: &str,
    devices: &[PathBuf],
    host_config_dir: Option<&Path>,
    bind_policy: BindPolicy,
    allow_bind_errors: bool,
) -> Result<LocatedPool> {
    let opts = AssembleOptions {
        allow_degraded: true,
        read_only: false,
        allow_foreign: false,
        trust_host_config: false,
        pool_hint: Some(pool.to_string()),
        host_config_dir: host_config_dir.map(Path::to_path_buf),
        extra_config_mirrors: Vec::new(),
        intent_log_dir: None,
        bind_policy,
        scan_dirs: None,
        auto_scan_when_empty: false,
        create_standins: false,
        require_pool_match: true,
        allow_missing_payloads: true,
        allow_bind_errors: allow_bind_errors || devices.is_empty(),
    };
    let mut opener = FileOpener::new();
    let assembly = assemble_pool(devices, &opts, &mut opener)?;
    let locks = opener.into_locks();

    let mut disks: BTreeMap<Guid, LocatedDisk> = BTreeMap::new();
    for md in assembly.data.into_iter().chain(assembly.parity) {
        let (geom, meta_dev) = match md.meta {
            Some((slice, geom)) => (Some(geom), Some((slice.dev, slice.base, slice.len))),
            None => (None, None),
        };
        disks.insert(
            md.member.guid,
            LocatedDisk {
                path: md.path,
                dev: md.dev,
                geom,
                meta_dev,
                meta_path: md.meta_path,
                payload_offset: md.payload_offset,
                payload_len: md.payload_len,
            },
        );
    }

    Ok(LocatedPool {
        meta: assembly.meta,
        seqno: assembly.seqno,
        mirror: assembly.mirror,
        disks,
        locality: assembly.locality,
        host_config_dir: host_config_dir.map(Path::to_path_buf),
        intent_log_dir: assembly.intent_log_dir,
        _locks: locks,
    })
}

/// Open `pool` offline from explicit member device paths using the default host
/// config directory (`host_config::host_pools_dir(None)`).
pub fn open_pool(pool: &str, devices: &[PathBuf]) -> Result<LocatedPool> {
    open_pool_in(pool, devices, None)
}

/// Open `pool` offline from explicit member device paths (or host config store
/// when `devices` is empty) with an optional `host_config_dir` override.
pub fn open_pool_in(
    pool: &str,
    devices: &[PathBuf],
    host_config_dir: Option<&Path>,
) -> Result<LocatedPool> {
    open_pool_internal(pool, devices, host_config_dir, BindPolicy::default(), false)
}

/// Require every config-bearing `state: ok` member (except `skip`, if given) to
/// be among the located disks:
/// - `Gpt`: every `Ok` member (data AND parity)
/// - `External`: zero on-disk config replicas required (host store is authority)
fn require_ok_members_present(lp: &LocatedPool, skip: Option<Guid>) -> Result<()> {
    for m in &lp.meta.members {
        if m.state != MemberState::Ok || Some(m.guid) == skip {
            continue;
        }
        let needed = match lp.meta.metadata_mode {
            MetadataMode::Gpt => true,
            MetadataMode::External => false,
        };
        if needed && !lp.disks.contains_key(&m.guid) {
            bail!(
                "member {} ({}) is not among the given/scanned devices; every ok config-bearing \
                 member must be attached for offline pool changes",
                m.name,
                m.guid
            );
        }
    }
    Ok(())
}

/// The mirror fan-out set for a commit: every located `state: ok`
/// config-bearing member, minus `exclude`, plus `extra`.
fn fanout_disks(
    lp: &LocatedPool,
    exclude: Option<Guid>,
    extra: Vec<(WindowedDev<FileDev>, MetaGeometry)>,
) -> Result<Vec<(WindowedDev<FileDev>, MetaGeometry)>> {
    let mut out: Vec<(WindowedDev<FileDev>, MetaGeometry)> = Vec::new();
    if lp.meta.metadata_mode == MetadataMode::Gpt {
        for m in &lp.meta.members {
            if m.state != MemberState::Ok || Some(m.guid) == exclude {
                continue;
            }
            if let Some(d) = lp.disks.get(&m.guid)
                && let Some(pair) = d.meta_window()?
            {
                out.push(pair);
            }
        }
    }
    out.extend(extra);
    Ok(out)
}

/// Recreate every `state: ok` parity member's intent log (except `exclude`, if
/// given) ALL-DIRTY with `parity_cover` at each parity member's own
/// `parity_epoch`. Callers MUST run this BEFORE their config commit.
fn mark_all_parity_dirty(
    lp: &LocatedPool,
    parity_cover: u64,
    exclude: Option<Guid>,
    override_meta_dir: Option<&Path>,
) -> Result<usize> {
    let uuid = lp.meta.array_guid.uuid16();
    let region_size = lp.meta.region_size;
    let mut rewritten = 0usize;

    let external_dir = resolve_intent_log_dir(
        lp.meta.metadata_mode,
        lp.mirror.host().pool_dir(),
        override_meta_dir.or(lp.intent_log_dir.as_deref()),
    )?;

    if let Some(meta_dir) = external_dir {
        let remaining_parity: Vec<&MemberMeta> = lp
            .meta
            .members_of(MemberRole::Parity)
            .filter(|m| Some(m.guid) != exclude)
            .collect();
        for (new_j, m) in remaining_parity.iter().enumerate() {
            if m.state != MemberState::Ok {
                continue;
            }
            let iparams = intent_params_with_epoch(uuid, region_size, parity_cover, m.parity_epoch);
            format_external_intent(&meta_dir, new_j, &iparams)
                .with_context(|| format!("recreate external intent for {}", m.name))?;
            rewritten += 1;
        }
    } else {
        for m in lp.meta.members_of(MemberRole::Parity) {
            if m.state != MemberState::Ok || Some(m.guid) == exclude {
                continue;
            }
            let Some(d) = lp.disks.get(&m.guid) else {
                continue; // caught earlier by require_ok_members_present
            };
            let iparams = intent_params_with_epoch(uuid, region_size, parity_cover, m.parity_epoch);
            let window = d.intent_window()?;
            smol::block_on(format_parity_intent(window, &iparams))
                .with_context(|| format!("recreate intent log on {}", m.name))?;
            rewritten += 1;
        }
    }

    Ok(rewritten)
}

// ---- Offline `add` ---------------------------------------------------------

/// Options controlling [`add_data_disks_with_options`].
#[derive(Debug, Clone, Default)]
pub struct AddOptions {
    pub data_init: DataInitMode,
    pub force: bool,
    pub host_config_dir: Option<PathBuf>,
    pub meta_dir: Option<PathBuf>,
}

/// What [`add_data_disks`] / [`add_data_disks_with_options`] did, for the CLI
/// to print.
pub struct AddReport {
    /// `(member name, guid, path)` per added disk, in CLI order.
    pub added: Vec<(String, Guid, PathBuf)>,
    /// Parity disks whose intent logs were reset all-dirty.
    pub parity_marked: usize,
    /// Regions per parity disk that the next start will resync (all of them).
    pub regions_to_sync: u64,
    /// The committed config seqno.
    pub seqno: u64,
}

/// Convenience OFFLINE `add` wrapper.
pub fn add_data_disks(
    pool: &str,
    member_devices: &[PathBuf],
    new_data: &[PathBuf],
) -> Result<AddReport> {
    add_data_disks_with_options(pool, member_devices, new_data, &AddOptions::default())
}

/// OFFLINE `add`: append new data disks to `pool` across [`MetadataMode::Gpt`]
/// (symmetric Partition 1 + Partition 2 or `--keep-existing-data` Partition 2
/// append, joining Partition 2 into `ConfigMirror`) and
/// [`MetadataMode::External`] (zero-touch read-only binding).
pub fn add_data_disks_with_options(
    pool: &str,
    member_devices: &[PathBuf],
    new_data: &[PathBuf],
    opts: &AddOptions,
) -> Result<AddReport> {
    ensure!(!new_data.is_empty(), "no data disks given to add");
    ensure!(
        !(opts.data_init == DataInitMode::Adopt && opts.force),
        "--keep-existing-data and --force are mutually exclusive"
    );

    let mut lp = open_pool_in(pool, member_devices, opts.host_config_dir.as_deref())?;
    require_ok_members_present(&lp, None)?;

    if lp.meta.metadata_mode == MetadataMode::Gpt {
        ensure!(
            opts.data_init != DataInitMode::Raw,
            "unpartitioned raw data disks are not supported on --mode gpt pools; use a whole disk or a --mode external pool"
        );
    }

    for m in &lp.meta.members {
        if m.role == MemberRole::Data && m.state == MemberState::Failed {
            bail!(
                "data member {} ({}) is marked failed; replace or remove it before \
                 growing the array",
                m.name,
                m.guid
            );
        }
    }

    // Reject duplicate devices among `new_data` AND against existing members.
    let mut check_paths: Vec<PathBuf> = lp.disks.values().map(|d| d.path.clone()).collect();
    for d in lp.disks.values() {
        if let Some(ref mp) = d.meta_path {
            check_paths.push(mp.clone());
        }
    }
    for p in member_devices {
        let canon = std::fs::canonicalize(p).unwrap_or_else(|_| p.clone());
        if !check_paths.iter().any(|existing| {
            std::fs::canonicalize(existing).unwrap_or_else(|_| existing.clone()) == canon
        }) {
            check_paths.push(p.clone());
        }
    }
    check_paths.extend(new_data.iter().cloned());
    dedup_canonical_devices(&check_paths)?;

    // Pre-flight check every new data disk BEFORE touching any disk.
    let pf_opts = PreflightOpts {
        adopt: opts.data_init == DataInitMode::Adopt,
        force: opts.force,
        raw: opts.data_init == DataInitMode::Raw,
        external_mode: lp.meta.metadata_mode == MetadataMode::External,
    };
    let mut pf_reports = Vec::with_capacity(new_data.len());
    for path in new_data {
        check_mounts_and_holders(path)?;
        let rep = preflight_check_target(path, TargetRole::DataAdd, pf_opts).map_err(|e| {
            let msg = format!("{e:#}");
            if msg.contains("existing Ferraid member anchor") {
                e.context(format!(
                    "{} already carries a ferraid member anchor; refusing to overwrite it",
                    path.display()
                ))
            } else {
                e
            }
        })?;
        pf_reports.push(rep);
    }

    let first_index = lp
        .meta
        .members_of(MemberRole::Data)
        .filter_map(|m| m.name.strip_prefix('d').and_then(|n| n.parse::<u64>().ok()))
        .max()
        .map(|n| n + 1)
        .unwrap_or_else(|| lp.meta.members_of(MemberRole::Data).count() as u64);

    let max_logical_bs = pf_reports.iter().map(|r| r.logical_bs).max().unwrap_or(512);
    let io_align = (BLOCK_ALIGN as u64).max(max_logical_bs).max(2);

    let n_data = lp.meta.members_of(MemberRole::Data).count() + new_data.len();
    let n_parity = lp.meta.members_of(MemberRole::Parity).count();
    let layout = ArrayLayout::new(
        lp.meta.granule_size,
        lp.meta.region_size,
        n_data as u32,
        n_parity as u32,
    )
    .map_err(|e| anyhow::anyhow!("invalid geometry after add: {e}"))?;

    let (new_members, added, extra_mirror_disks, new_locks, wrote_block_gpt, parity_cover) =
        match lp.meta.metadata_mode {
            MetadataMode::Gpt => {
                for path in new_data {
                    ensure!(
                        !is_block_partition(path),
                        "{} is a partition node; GPT pools require whole disks (for symmetric \
                         Partition 1 + Partition 2)",
                        path.display()
                    );
                }

                let mut new_locks = Vec::with_capacity(new_data.len());
                for path in new_data {
                    new_locks.push(open_locked_rw(path)?);
                }

                let adopt = opts.data_init == DataInitMode::Adopt;
                let mut plans: Vec<PlannedGptMember> = Vec::with_capacity(new_data.len());
                for (idx, path) in new_data.iter().enumerate() {
                    let plan = plan_gpt_member(
                        path,
                        &new_locks[idx],
                        MemberRole::Data,
                        adopt,
                        &lp.meta.array_name,
                        None,
                    )?;
                    plans.push(plan);
                }

                let parity_cover = compute_and_check_add_parity_cover(
                    &lp,
                    &layout,
                    plans.iter().map(|p| p.usable_bytes),
                    io_align,
                )?;

                let array_guid = lp.meta.array_guid;
                let mut new_members = Vec::with_capacity(new_data.len());
                let mut added = Vec::with_capacity(new_data.len());
                let mut extra_mirror_disks: Vec<(WindowedDev<FileDev>, MetaGeometry)> =
                    Vec::with_capacity(new_data.len());
                let mut wrote_block_gpt = false;

                for ((idx, next_index), (path, plan)) in (0..)
                    .zip(first_index..)
                    .zip(new_data.iter().zip(plans.iter()))
                {
                    let guid = generate_guid()?;
                    let mname = format!("d{next_index}");
                    let fmt =
                        commit_gpt_member(path, &new_locks[idx], plan, array_guid, guid, None)
                            .with_context(|| format!("format added disk {}", path.display()))?;
                    wrote_block_gpt |= fmt.wrote_block_gpt;
                    extra_mirror_disks.push((fmt.p2_window, fmt.p2_geom));
                    added.push((mname.clone(), guid, path.clone()));
                    new_members.push(MemberMeta {
                        guid,
                        name: mname,
                        role: MemberRole::Data,
                        state: MemberState::Ok,
                        usable_bytes: fmt.usable_bytes,
                        io_offset: 0,
                        slot: None,
                        parity_epoch: 0,
                        tail_geom: Some(fmt.p2_geom),
                        identity: Some(fmt.identity),
                    });
                }

                (
                    new_members,
                    added,
                    extra_mirror_disks,
                    new_locks,
                    wrote_block_gpt,
                    parity_cover,
                )
            }
            MetadataMode::External => {
                // Zero-touch: open strictly read-only, ZERO writes and ZERO GPT edits!
                let mut new_locks = Vec::with_capacity(new_data.len());
                for path in new_data {
                    new_locks.push(open_locked_ro(path)?);
                }
                let raw = opts.data_init == DataInitMode::Raw;

                let mut probes: Vec<ZeroTouchMember> = Vec::with_capacity(new_data.len());
                for (idx, path) in new_data.iter().enumerate() {
                    probes.push(probe_zero_touch_member(path, &new_locks[idx], raw)?);
                }

                let parity_cover = compute_and_check_add_parity_cover(
                    &lp,
                    &layout,
                    probes.iter().map(|p| p.usable_bytes),
                    io_align,
                )?;

                let mut new_members = Vec::with_capacity(new_data.len());
                let mut added = Vec::with_capacity(new_data.len());
                for (next_index, (path, probed)) in (first_index..).zip(new_data.iter().zip(probes))
                {
                    let guid = generate_guid()?;
                    let mname = format!("d{next_index}");
                    added.push((mname.clone(), guid, path.clone()));
                    new_members.push(MemberMeta {
                        guid,
                        name: mname,
                        role: MemberRole::Data,
                        state: MemberState::Ok,
                        usable_bytes: probed.usable_bytes,
                        io_offset: probed.io_offset,
                        slot: None,
                        parity_epoch: 0,
                        tail_geom: None,
                        identity: Some(probed.identity),
                    });
                }

                (
                    new_members,
                    added,
                    Vec::new(),
                    new_locks,
                    false,
                    parity_cover,
                )
            }
        };

    // Mark ALL Ok parity intent logs ALL-DIRTY BEFORE config commit.
    let parity_marked = mark_all_parity_dirty(&lp, parity_cover, None, opts.meta_dir.as_deref())?;
    let regions_to_sync = parity_cover.div_ceil(lp.meta.region_size).max(1);

    let fanout = fanout_disks(&lp, None, extra_mirror_disks)?;
    lp.mirror.set_disks(fanout);
    let seqno = smol::block_on(lp.mirror.update(|m| m.members.extend(new_members.clone())))
        .map_err(|e| anyhow::anyhow!("commit config update: {e}"))?;

    drop(new_locks);
    if wrote_block_gpt {
        best_effort_udevadm_settle();
    }
    Ok(AddReport {
        added,
        parity_marked,
        regions_to_sync,
        seqno,
    })
}

fn compute_and_check_add_parity_cover(
    lp: &LocatedPool,
    layout: &ArrayLayout,
    new_usables: impl Iterator<Item = u64>,
    io_align: u64,
) -> Result<u64> {
    let data_usables: Vec<u64> = lp
        .meta
        .members_of(MemberRole::Data)
        .map(MemberMeta::effective_usable)
        .chain(new_usables)
        .collect();
    let parity_cover = layout.required_parity_len_aligned(data_usables, io_align);
    for m in lp.meta.members_of(MemberRole::Parity) {
        if m.state != MemberState::Ok {
            continue;
        }
        let usable = m.effective_usable();
        if usable < parity_cover {
            bail!(
                "parity member {} is too small for the grown array: {usable} usable bytes \
                 < required {parity_cover}; add a smaller data disk or replace the parity \
                 disk with a larger one first",
                m.name
            );
        }
    }
    Ok(parity_cover)
}

// ---- Offline `remove` ------------------------------------------------------

/// Options controlling [`remove_disk_with_options`].
#[derive(Debug, Clone, Default)]
pub struct RemoveOptions {
    pub host_config_dir: Option<PathBuf>,
    pub meta_dir: Option<PathBuf>,
}

/// What [`remove_disk`] / [`remove_disk_with_options`] did, for the CLI to
/// print.
pub struct RemoveReport {
    /// The removed member (as it stood in the config).
    pub removed: MemberMeta,
    /// True when the removal changed N/P and all remaining parity was marked
    /// dirty (the next start performs a full resync).
    pub parity_resync: bool,
    /// The committed config seqno.
    pub seqno: u64,
    /// Pool metadata mode (helps CLI print accurate reuse guidance).
    pub metadata_mode: MetadataMode,
}

/// Convenience OFFLINE `remove` wrapper.
pub fn remove_disk(pool: &str, member_devices: &[PathBuf], spec: &str) -> Result<RemoveReport> {
    remove_disk_with_options(pool, member_devices, spec, &RemoveOptions::default())
}

/// OFFLINE `remove` with optional post-commit metadata wipe (`--wipe-metadata`).
pub fn remove_disk_with_wipe(
    pool: &str,
    member_devices: &[PathBuf],
    spec: &str,
    wipe: bool,
    opts: &RemoveOptions,
) -> Result<RemoveReport> {
    let mut removed_paths: Vec<PathBuf> = Vec::new();
    let report = remove_disk_inner(pool, member_devices, spec, opts, &mut removed_paths)?;
    if wipe && report.metadata_mode == MetadataMode::Gpt {
        for p in &removed_paths {
            let _ = wipe_member_metadata_at(p)
                .with_context(|| format!("wipe metadata on removed disk {}", p.display()))?;
        }
    }
    Ok(report)
}

/// OFFLINE `remove`: drop a parity member or a failed member from `pool`'s
/// config across [`MetadataMode::Gpt`] and [`MetadataMode::External`].
pub fn remove_disk_with_options(
    pool: &str,
    member_devices: &[PathBuf],
    spec: &str,
    opts: &RemoveOptions,
) -> Result<RemoveReport> {
    let mut ignored = Vec::new();
    remove_disk_inner(pool, member_devices, spec, opts, &mut ignored)
}

fn remove_disk_inner(
    pool: &str,
    member_devices: &[PathBuf],
    spec: &str,
    opts: &RemoveOptions,
    removed_paths_out: &mut Vec<PathBuf>,
) -> Result<RemoveReport> {
    let mut lp = open_pool_in(pool, member_devices, opts.host_config_dir.as_deref())?;
    let target = lp
        .meta
        .resolve_member_spec(spec)
        .map_err(|e| anyhow::anyhow!(e))?;
    if let Some(d) = lp.disks.get(&target.guid) {
        removed_paths_out.push(d.path.clone());
        if let Some(ref mp) = d.meta_path
            && mp != &d.path
        {
            removed_paths_out.push(mp.clone());
        }
    }

    if target.role == MemberRole::Data && target.state == MemberState::Ok {
        bail!(
            "member {} is an ok data member: removing it would orphan its data and \
             change the array geometry; only parity members or failed members may be \
             removed (fail it first if you accept losing its contents)",
            target.name
        );
    }
    let old_parity_count = lp.meta.members_of(MemberRole::Parity).count();
    let data_after = lp
        .meta
        .members_of(MemberRole::Data)
        .filter(|m| m.guid != target.guid)
        .count();
    let parity_after = lp
        .meta
        .members_of(MemberRole::Parity)
        .filter(|m| m.guid != target.guid)
        .count();
    ensure!(data_after >= 1, "cannot remove the last data member");
    ensure!(parity_after >= 1, "cannot remove the last parity member");

    require_ok_members_present(&lp, Some(target.guid))?;

    let parity_resync = true;
    {
        let data_usables: Vec<u64> = lp
            .meta
            .members_of(MemberRole::Data)
            .filter(|m| m.guid != target.guid)
            .map(MemberMeta::effective_usable)
            .collect();
        let layout = ArrayLayout::new(
            lp.meta.granule_size,
            lp.meta.region_size,
            data_after as u32,
            parity_after as u32,
        )
        .map_err(|e| anyhow::anyhow!("invalid geometry after remove: {e}"))?;
        let parity_cover = layout.required_parity_len_aligned(data_usables, BLOCK_ALIGN as u64);
        mark_all_parity_dirty(
            &lp,
            parity_cover,
            Some(target.guid),
            opts.meta_dir.as_deref(),
        )?;
    }

    let fanout = fanout_disks(&lp, Some(target.guid), Vec::new())?;
    lp.mirror.set_disks(fanout);
    let guid = target.guid;
    let metadata_mode = lp.meta.metadata_mode;
    let seqno = smol::block_on(lp.mirror.update(|m| {
        m.members.retain(|mm| mm.guid != guid);
        m.replacements.retain(|r| r.old != guid && r.new != guid);
    }))
    .map_err(|e| anyhow::anyhow!("commit config update: {e}"))?;

    // Remove now-unused trailing external `intent_p{j}.img` files AFTER commit
    // (applies to both `External` and `Gpt` with `--intent-log-dir`).
    if target.role == MemberRole::Parity
        && let Some(meta_dir) = resolve_intent_log_dir(
            metadata_mode,
            lp.mirror.host().pool_dir(),
            opts.meta_dir.as_deref().or(lp.intent_log_dir.as_deref()),
        )?
    {
        for stale_j in parity_after..old_parity_count {
            let ipath = external_intent_path(&meta_dir, stale_j);
            match std::fs::remove_file(&ipath) {
                Ok(()) => {}
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
                Err(e) => {
                    log::warn!(
                        "could not remove obsolete external intent file {}: {e}",
                        ipath.display()
                    );
                }
            }
        }
    }

    Ok(RemoveReport {
        removed: target,
        parity_resync,
        seqno,
        metadata_mode,
    })
}

// ---- Offline `import` ------------------------------------------------------

/// Summary of [`import_pool`], for the CLI to print.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ImportReport {
    pub array_name: String,
    pub array_guid: Guid,
    pub metadata_mode: MetadataMode,
    pub seqno: u64,
    pub assumed_clean: bool,
    pub epochs_bumped: usize,
    pub was_foreign: bool,
    pub config_path: PathBuf,
}

/// Import a foreign [`MetadataMode::Gpt`] pool onto this host from any
/// surviving Partition 2 replicas (data and/or parity alike):
/// - Refuses if the pool is running locally.
/// - Assembles `ConfigMirror<WindowedDev<FileDev>, PosixHostConfigStore>`
///   pointing at the local `PosixHostConfigStore`.
/// - Unless `assume_clean == true`, bumps every parity member's
///   `parity_epoch += 1` so stale `IntentLog` headers are fenced on first start.
/// - Commits `S+1` via 2PC across all active member Partition 2s + local
///   `config.json` (+ optional `mirrors.conf`).
pub fn import_pool(
    pool: &str,
    devices: &[PathBuf],
    assume_clean: bool,
    host_config_dir: Option<&Path>,
    config_mirrors: &[PathBuf],
) -> Result<ImportReport> {
    if let Some(sock) = pool_daemon_running(pool, &[]) {
        bail!(
            "pool '{pool}' is currently running (control socket {}); stop it before importing",
            sock.display()
        );
    }

    let scan_paths: Vec<PathBuf> = if devices.is_empty() {
        scan_default_system_paths()
    } else {
        devices.to_vec()
    };
    ensure!(
        !scan_paths.is_empty(),
        "no devices given and no candidate devices found under /dev/disk/by-*"
    );

    let (_sources, anchored) = inspect_candidate_sources(
        &scan_paths,
        &InspectOptions {
            skip_unreadable: devices.is_empty(),
            scan_dirs: None,
            auto_scan_when_empty: false,
            use_udev_map_for_blocks: false,
        },
    )?;
    ensure!(
        !anchored.is_empty(),
        "no ferraid member anchors found to import pool '{pool}'"
    );

    let mut grouped: BTreeMap<Guid, Vec<AnchoredReplica>> = BTreeMap::new();
    for rep in anchored {
        grouped.entry(rep.anchor.array_guid).or_default().push(rep);
    }

    let mut matched: Vec<(Guid, ArrayMeta, Vec<AnchoredReplica>)> = Vec::new();
    let mut available: Vec<String> = Vec::new();
    for (guid, reps) in grouped {
        let mut best_meta: Option<(u64, ArrayMeta)> = None;
        for r in &reps {
            if let Ok(fdev) = FileDev::open(&r.path, false)
                && let Ok(win) = WindowedDev::new(fdev, r.meta_slice_off, r.meta_slice_len)
                && let Ok(Some(doc)) = smol::block_on(read_best(&win, &r.geom, Some(&guid)))
                && best_meta.as_ref().is_none_or(|(s, _)| doc.seqno > *s)
            {
                best_meta = Some((doc.seqno, doc.meta));
            }
        }
        match best_meta {
            Some((_, meta)) => {
                available.push(format!("{} ({}…)", meta.array_name, &guid.to_hex()[..12]));
                if matches_pool_selector(pool, &meta.array_name, &meta.array_guid) {
                    matched.push((guid, meta, reps));
                }
            }
            None => {
                available.push(format!("<unreadable> ({}…)", &guid.to_hex()[..12]));
            }
        }
    }

    let (array_guid, probed_meta, reps) = match matched.len() {
        1 => matched.pop().expect("len checked"),
        0 => bail!(
            "no pool matching '{pool}' found on scanned devices; discovered: {}",
            available.join(", ")
        ),
        n => bail!(
            "pool spec '{pool}' is ambiguous ({n} arrays match); pass the full 64-hex pool GUID"
        ),
    };

    if let Some(sock) = pool_daemon_running(&probed_meta.array_name, &[]) {
        bail!(
            "pool '{}' is currently running (control socket {}); stop it before importing",
            probed_meta.array_name,
            sock.display()
        );
    }

    let host_base = host_pools_dir(host_config_dir);
    let was_foreign = classify_pool_locality(array_guid, &host_base) == PoolLocality::Foreign;

    let mut locked_devs: BTreeMap<DeviceKey, FileDev> = BTreeMap::new();
    let mut locks: Vec<File> = Vec::new();
    let mut opened: Vec<(AnchoredReplica, FileDev)> = Vec::with_capacity(reps.len());
    for rep in reps {
        let fdev = if let Some(d) = locked_devs.get(&rep.key) {
            d.clone()
        } else {
            let lock_fd = open_locked_rw(&rep.path)?;
            let d = FileDev::open(&rep.path, true)
                .with_context(|| format!("open {}", rep.path.display()))?;
            locks.push(lock_fd);
            locked_devs.insert(rep.key, d.clone());
            d
        };
        opened.push((rep, fdev));
    }

    let mut replica_windows = Vec::with_capacity(opened.len());
    for (rep, fdev) in &opened {
        let win = WindowedDev::new(fdev.clone(), rep.meta_slice_off, rep.meta_slice_len)
            .map_err(|e| anyhow::anyhow!("metadata window on {}: {e}", rep.path.display()))?;
        replica_windows.push((win, rep.geom));
    }

    let host_store = store_for_pool(host_config_dir, array_guid, config_mirrors)?;
    let config_path = host_store.config_path();
    if !host_store.secondary_mirrors().is_empty() {
        write_mirrors_conf(host_store.pool_dir(), host_store.secondary_mirrors())?;
    }

    let mut mirror = smol::block_on(
        ConfigMirror::<WindowedDev<FileDev>, PosixHostConfigStore>::read_agree_with_host(
            replica_windows,
            host_store,
            Some(&array_guid),
            false,
        ),
    )
    .map_err(|e| anyhow::anyhow!("assemble config for import of '{pool}': {e}"))?;

    let agreed = mirror.current();
    // Retain ALL `MemberState::Ok` member Partition 2 replicas (data AND parity!).
    let active_guids: BTreeSet<Guid> = agreed
        .members
        .iter()
        .filter(|m| m.state == MemberState::Ok)
        .map(|m| m.guid)
        .collect();
    mirror.retain_disks(|i| active_guids.contains(&opened[i].0.anchor.disk_guid));

    let epochs_bumped = if !assume_clean {
        let mut preview = mirror.current();
        preview
            .bump_all_parity_epochs()
            .map_err(|e| anyhow::anyhow!("bump parity epochs for import: {e}"))?
    } else {
        0
    };

    let seqno = smol::block_on(mirror.update(|m| {
        if !assume_clean {
            let _ = m.bump_all_parity_epochs();
        }
    }))
    .map_err(|e| anyhow::anyhow!("commit imported pool config: {e}"))?;

    drop(locks);

    let final_meta = mirror.current();
    Ok(ImportReport {
        array_name: final_meta.array_name,
        array_guid: final_meta.array_guid,
        metadata_mode: final_meta.metadata_mode,
        seqno,
        assumed_clean: assume_clean,
        epochs_bumped,
        was_foreign,
        config_path,
    })
}

// ---- Offline `rebind` (manual recovery for External pools) -----------------

/// Summary of [`rebind_disks`] / [`rebind_disks_with_devices`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RebindReport {
    pub array_name: String,
    pub array_guid: Guid,
    pub seqno: u64,
    pub rebound: Vec<(String, Guid, PathBuf)>,
}

/// Explicitly rebind member disk identities (`--map NAME=PATH`) on a stopped
/// [`MetadataMode::External`] pool.
pub fn rebind_disks(
    pool: &str,
    maps: &[(String, PathBuf)],
    host_config_dir: Option<&Path>,
    force: bool,
) -> Result<RebindReport> {
    rebind_disks_with_devices(pool, &[], maps, host_config_dir, force)
}

/// Like [`rebind_disks`], additionally accepting explicit `member_devices`.
pub fn rebind_disks_with_devices(
    pool: &str,
    member_devices: &[PathBuf],
    maps: &[(String, PathBuf)],
    host_config_dir: Option<&Path>,
    force: bool,
) -> Result<RebindReport> {
    ensure!(!maps.is_empty(), "at least one --map NAME=PATH is required");
    if let Some(sock) = pool_daemon_running(pool, &[]) {
        bail!(
            "pool '{pool}' is currently running (control socket {}); stop it before rebinding",
            sock.display()
        );
    }

    let map_paths: Vec<PathBuf> = maps.iter().map(|(_, p)| p.clone()).collect();
    dedup_canonical_devices(&map_paths)?;

    let lp = open_pool_internal(
        pool,
        member_devices,
        host_config_dir,
        BindPolicy { allow_grown: true },
        true,
    )?;

    if let Some(sock) = pool_daemon_running(&lp.meta.array_name, &[]) {
        bail!(
            "pool '{}' is currently running (control socket {}); stop it before rebinding",
            lp.meta.array_name,
            sock.display()
        );
    }

    ensure!(
        lp.meta.metadata_mode == MetadataMode::External,
        "rebind is only supported for --mode external pools; --mode gpt pools bind every member \
         directly by its Partition 2 anchor"
    );

    let mut seen_guids = BTreeSet::new();
    let mut updates: Vec<(Guid, String, PathBuf, DataDiskIdentity)> =
        Vec::with_capacity(maps.len());
    let mut locks: Vec<File> = Vec::with_capacity(maps.len());

    for (spec, new_path) in maps {
        let member = lp
            .meta
            .resolve_member_spec(spec)
            .map_err(|e| anyhow::anyhow!(e))?;
        ensure!(
            seen_guids.insert(member.guid),
            "duplicate member '{}' ({}) in --map list",
            member.name,
            member.guid
        );

        let pf_opts = PreflightOpts {
            adopt: !force,
            raw: false,
            force,
            external_mode: true,
        };
        let rep =
            preflight_check_target(new_path, TargetRole::DataAdd, pf_opts).with_context(|| {
                format!(
                    "pre-flight check failed for rebind target {}",
                    new_path.display()
                )
            })?;

        let ro_lock = open_locked_ro(new_path)?;
        let fresh_id = probe_rebind_identity(
            new_path,
            &ro_lock,
            rep.dev_len,
            rep.is_block_device,
            &member,
        )?;
        locks.push(ro_lock);

        let required_end = member
            .io_offset
            .checked_add(member.effective_usable())
            .ok_or_else(|| anyhow::anyhow!("member {} range overflow", member.name))?;
        ensure!(
            fresh_id.dev_len_bytes >= required_end,
            "rebind target {} for member '{}' is too small: {} bytes < required {} \
             (io_offset {} + usable {})",
            new_path.display(),
            member.name,
            fresh_id.dev_len_bytes,
            required_end,
            member.io_offset,
            member.effective_usable()
        );

        updates.push((member.guid, member.name, new_path.clone(), fresh_id));
    }

    let seqno = smol::block_on(lp.mirror.update(|m| {
        for (guid, _, _, fresh_id) in &updates {
            if let Some(mm) = m.members.iter_mut().find(|x| x.guid == *guid) {
                mm.identity = Some(fresh_id.clone());
            }
        }
    }))
    .map_err(|e| anyhow::anyhow!("commit rebound member identities: {e}"))?;

    drop(locks);

    Ok(RebindReport {
        array_name: lp.meta.array_name,
        array_guid: lp.meta.array_guid,
        seqno,
        rebound: updates
            .into_iter()
            .map(|(guid, name, path, _)| (name, guid, path))
            .collect(),
    })
}

fn probe_rebind_identity(
    path: &Path,
    file: &File,
    dev_len: u64,
    is_block: bool,
    member: &MemberMeta,
) -> Result<DataDiskIdentity> {
    if member.io_offset == 0 {
        return Ok(probe_zero_touch_member(path, file, false)?.identity);
    }

    let canon = std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
    let hw_ids = collect_hw_ids(&canon);
    let (part_uuid, gpt_disk_guid) = if is_block && is_block_partition(&canon) {
        match lookup_kernel_partition_gpt_by_path(&canon) {
            Some((pu, _tg, dg)) => (Some(pu), Some(dg)),
            None => (None, None),
        }
    } else {
        let (sources, _) = inspect_candidate_sources(
            std::slice::from_ref(&canon),
            &InspectOptions {
                skip_unreadable: false,
                scan_dirs: None,
                auto_scan_when_empty: false,
                use_udev_map_for_blocks: false,
            },
        )?;
        let dg = sources
            .into_iter()
            .find(|s| s.slice_offset == 0)
            .and_then(|s| s.cand.gpt_disk_guid);
        (None, dg)
    };
    let file_hint =
        if !is_block && part_uuid.is_none() && gpt_disk_guid.is_none() && hw_ids.is_empty() {
            Some(canon.display().to_string())
        } else {
            None
        };
    Ok(DataDiskIdentity {
        dev_len_bytes: dev_len,
        part_uuid,
        gpt_disk_guid,
        hw_ids,
        file_hint,
    })
}

/// Summary of [`rename_pool_offline`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RenamePoolReport {
    pub old_name: String,
    pub new_name: String,
    pub array_guid: Guid,
    pub seqno: u64,
}

/// OFFLINE `pool rename`: rename a stopped pool across all config replicas.
pub fn rename_pool_offline(
    pool: &str,
    new_name: &str,
    member_devices: &[PathBuf],
    host_config_dir: Option<&Path>,
) -> Result<RenamePoolReport> {
    ferraid_datapath::disk::pool_lock::validate_safe_name(new_name)
        .context("invalid new pool name")?;
    if let Some(sock) = pool_daemon_running(pool, &[]) {
        bail!(
            "pool '{pool}' is currently running (control socket {}); stop it with `ferraid down {pool}` first",
            sock.display()
        );
    }
    let mut lp = open_pool_in(pool, member_devices, host_config_dir)?;
    require_ok_members_present(&lp, None)?;
    let old_name = lp.meta.array_name.clone();
    if old_name == new_name {
        return Ok(RenamePoolReport {
            old_name,
            new_name: new_name.to_string(),
            array_guid: lp.meta.array_guid,
            seqno: lp.seqno,
        });
    }
    let fanout = fanout_disks(&lp, None, Vec::new())?;
    lp.mirror.set_disks(fanout);
    let target = new_name.to_string();
    let seqno = smol::block_on(lp.mirror.update(|m| {
        m.array_name = target.clone();
    }))
    .map_err(|e| anyhow::anyhow!("commit pool rename: {e}"))?;
    Ok(RenamePoolReport {
        old_name,
        new_name: new_name.to_string(),
        array_guid: lp.meta.array_guid,
        seqno,
    })
}

/// Summary of [`rename_disk_offline`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RenameDiskReport {
    pub array_name: String,
    pub array_guid: Guid,
    pub old_name: String,
    pub new_name: String,
    pub member_guid: Guid,
    pub seqno: u64,
}

/// OFFLINE `disk rename`: rename a member disk in a stopped pool.
pub fn rename_disk_offline(
    pool: &str,
    disk: &str,
    new_name: &str,
    member_devices: &[PathBuf],
    host_config_dir: Option<&Path>,
) -> Result<RenameDiskReport> {
    ferraid_datapath::disk::pool_lock::validate_safe_name(new_name)
        .context("invalid new disk name")?;
    if let Some(sock) = pool_daemon_running(pool, &[]) {
        bail!(
            "pool '{pool}' is currently running (control socket {}); stop it with `ferraid down {pool}` first",
            sock.display()
        );
    }
    let mut lp = open_pool_in(pool, member_devices, host_config_dir)?;
    require_ok_members_present(&lp, None)?;
    let target = lp
        .meta
        .resolve_member_spec(disk)
        .map_err(|e| anyhow::anyhow!(e))?;
    if lp
        .meta
        .members
        .iter()
        .any(|m| m.guid != target.guid && m.name == new_name)
    {
        bail!(
            "member name '{new_name}' is already in use in pool '{}'",
            lp.meta.array_name
        );
    }
    let fanout = fanout_disks(&lp, None, Vec::new())?;
    lp.mirror.set_disks(fanout);
    let mguid = target.guid;
    let new_label = new_name.to_string();
    let seqno = smol::block_on(lp.mirror.update(|m| {
        if let Some(mm) = m.members.iter_mut().find(|mm| mm.guid == mguid) {
            mm.name = new_label.clone();
        }
    }))
    .map_err(|e| anyhow::anyhow!("commit disk rename: {e}"))?;
    Ok(RenameDiskReport {
        array_name: lp.meta.array_name,
        array_guid: lp.meta.array_guid,
        old_name: target.name,
        new_name: new_name.to_string(),
        member_guid: mguid,
        seqno,
    })
}

/// Summary of [`recover_pool_offline`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RecoverPoolReport {
    pub array_name: String,
    pub array_guid: Guid,
    pub prev_seqno: u64,
    pub new_seqno: u64,
    pub replicas_synced: usize,
}

/// OFFLINE `pool recover`: 2PC `ConfigMirror` roll-forward / replica resync
/// repair helper. Re-commits the highest valid config across all reachable
/// member Partition 2 replicas and the local host store at `seqno + 1` so torn
/// prepares and lagging mirrors converge cleanly.
pub fn recover_pool_offline(
    pool: &str,
    member_devices: &[PathBuf],
    host_config_dir: Option<&Path>,
) -> Result<RecoverPoolReport> {
    if let Some(sock) = pool_daemon_running(pool, &[]) {
        bail!(
            "pool '{pool}' is currently running (control socket {}); stop it before recovering config",
            sock.display()
        );
    }
    let mut lp = open_pool_in(pool, member_devices, host_config_dir)?;
    let prev_seqno = lp.seqno;
    let fanout = fanout_disks(&lp, None, Vec::new())?;
    let replica_count = fanout.len() + 1;
    lp.mirror.set_disks(fanout);
    let new_seqno = smol::block_on(lp.mirror.update(|_m| {}))
        .map_err(|e| anyhow::anyhow!("commit recovered config mirror: {e}"))?;
    Ok(RecoverPoolReport {
        array_name: lp.meta.array_name,
        array_guid: lp.meta.array_guid,
        prev_seqno,
        new_seqno,
        replicas_synced: replica_count,
    })
}

/// Summary of [`wipe_devices_for_pool`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WipeReport {
    pub pool_name: String,
    pub pool_guid: Guid,
    pub wiped_devices: Vec<PathBuf>,
}

/// Erase ferraid Partition 2 metadata (anchor + config headers + intent header)
/// on a single device `path` (data or parity alike) once the caller holds an
/// exclusive lock and has already verified ownership.
pub fn wipe_member_metadata_at(path: &Path) -> Result<bool> {
    wipe_member_disk(path)
}

/// OFFLINE `disk wipe`: safely erase ferraid metadata anchors/config headers
/// from `devices` after proving exclusive `flock`, no active mounts/holders,
/// stopped pool state, and exact ownership match against `confirm_pool` (pool
/// name or GUID / >=4-char GUID prefix).
pub fn wipe_devices_for_pool(
    devices: &[PathBuf],
    confirm_pool: &str,
    host_config_dir: Option<&Path>,
    run_dir: Option<&Path>,
) -> Result<WipeReport> {
    ensure!(!devices.is_empty(), "at least one device path is required");
    ensure!(
        !confirm_pool.trim().is_empty(),
        "--confirm-pool <pool-or-guid> is required"
    );
    dedup_canonical_devices(devices)?;

    let effective_run_dir = ferraid_datapath::disk::pool_lock::resolve_run_dir(run_dir);
    if let Some(sock) = pool_daemon_running_in(confirm_pool, &effective_run_dir, &[]) {
        bail!(
            "pool '{confirm_pool}' is currently running (control socket {}); stop it before wiping disks",
            sock.display()
        );
    }

    let probe_lock = ferraid_datapath::disk::pool_lock::PoolLockGuard::acquire(None, devices)?;
    for d in devices {
        check_mounts_and_holders(d)
            .with_context(|| format!("mount/holder check on {}", d.display()))?;
    }

    let (_sources, anchored) = inspect_candidate_sources(
        devices,
        &InspectOptions {
            skip_unreadable: false,
            scan_dirs: None,
            auto_scan_when_empty: false,
            use_udev_map_for_blocks: false,
        },
    )?;
    ensure!(
        !anchored.is_empty(),
        "no ferraid metadata anchors found on the specified device(s)"
    );

    let host_base = host_pools_dir(host_config_dir);
    let host_configs = scan_host_configs(&host_base);

    let mut matched_guid: Option<Guid> = None;
    let mut matched_name: Option<String> = None;

    for rep in &anchored {
        let g = rep.anchor.array_guid;
        let g_hex = g.to_hex();
        let mut pool_name = host_configs
            .iter()
            .find(|(_, env)| env.meta.array_guid == g)
            .map(|(_, env)| env.meta.array_name.clone());
        if pool_name.is_none()
            && let Ok(fdev) = FileDev::open(&rep.path, false)
            && let Ok(win) = WindowedDev::new(&fdev, rep.meta_slice_off, rep.meta_slice_len)
            && let Ok(Some(doc)) = smol::block_on(read_best(&win, &rep.geom, Some(&g)))
        {
            pool_name = Some(doc.meta.array_name);
        }

        ensure!(
            matches_pool_selector(confirm_pool, pool_name.as_deref().unwrap_or(""), &g),
            "device {} belongs to pool '{}' (guid {}), which does not match --confirm-pool '{}'",
            rep.path.display(),
            pool_name.as_deref().unwrap_or("<unknown>"),
            g_hex,
            confirm_pool
        );

        if let Some(prev) = matched_guid {
            ensure!(
                prev == g,
                "devices belong to different pools ({} vs {}); wipe one pool at a time",
                prev,
                g
            );
        } else {
            matched_guid = Some(g);
            matched_name = pool_name;
        }
    }

    let pool_guid = matched_guid.expect("anchored is non-empty");
    let pool_name = matched_name.unwrap_or_else(|| confirm_pool.to_string());

    if let Some(sock) = pool_daemon_running_in(&pool_guid.to_hex(), &effective_run_dir, &[]) {
        bail!(
            "pool '{}' ({}) is currently running (control socket {}); stop it before wiping",
            pool_name,
            pool_guid,
            sock.display()
        );
    }

    let _pool_lock = ferraid_datapath::disk::pool_lock::PoolLockGuard::acquire(
        Some(&ferraid_datapath::disk::pool_lock::pool_lock_path(
            &effective_run_dir,
            pool_guid,
        )),
        &[],
    )?;
    drop(probe_lock);

    let mut wiped_devices = Vec::new();
    for d in devices {
        if wipe_member_metadata_at(d)? {
            wiped_devices.push(d.clone());
        }
    }
    ensure!(
        !wiped_devices.is_empty(),
        "no ferraid metadata was erased on any target device"
    );

    Ok(WipeReport {
        pool_name,
        pool_guid,
        wiped_devices,
    })
}

/// True when a daemon is already serving `pool` on any socket in `run_dir`
/// (`<run_dir>/pools/*/meta.json` + `pool.sock`), either conventional socket
/// path, or `extra`.
pub fn pool_daemon_running_in(pool: &str, run_dir: &Path, extra: &[&Path]) -> Option<PathBuf> {
    let mut candidates: Vec<PathBuf> = extra.iter().map(|p| p.to_path_buf()).collect();
    if let Ok(live_entries) = ferraid_datapath::disk::pool_lock::scan_runtime_pools(run_dir) {
        for (dir, meta) in live_entries {
            if matches_pool_selector_hex(pool, &meta.pool_name, &meta.pool_guid) {
                candidates.push(dir.join(ferraid_datapath::disk::pool_lock::POOL_SOCK_FILENAME));
            }
        }
    }
    candidates.extend(ferraid_datapath::disk::pool_lock::candidate_sockets(pool));
    for sock in candidates {
        if matches!(
            crate::control::ipc::request(&sock, &ferraid_proto::rpc::RpcRequest::Ping),
            Ok(ferraid_proto::rpc::RpcResponse::Pong)
        ) {
            return Some(sock);
        }
    }
    None
}

/// True when a daemon is already serving `pool` on the default runtime dir or
/// either conventional socket path (offline verbs refuse to run then). `extra`
/// sockets are checked too.
pub fn pool_daemon_running(pool: &str, extra: &[&Path]) -> Option<PathBuf> {
    let run_dir = ferraid_datapath::disk::pool_lock::resolve_run_dir(None);
    pool_daemon_running_in(pool, &run_dir, extra)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::admin::pool_create::tests::write_test_gpt_p1;
    use crate::admin::pool_create::{CreateOptions, format_pool_with_options};
    use ferraid_core::config_store::read_best;
    use ferraid_core::meta_region::probe_anchor;
    use ferraid_datapath::disk::member_format::{
        find_member_gpt_layout, geometry_from_anchor, open_parity_intent,
    };
    use std::fs::OpenOptions;
    use std::os::unix::fs::FileExt;
    use std::sync::atomic::{AtomicU64, Ordering};

    struct TmpDir {
        path: PathBuf,
    }

    impl TmpDir {
        fn new(tag: &str) -> Self {
            static N: AtomicU64 = AtomicU64::new(0);
            let id = N.fetch_add(1, Ordering::Relaxed);
            let mut path = std::env::temp_dir();
            path.push(format!("ferraid_admin_{}_{}_{tag}", std::process::id(), id));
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
        let f = std::fs::File::create(path).unwrap();
        f.set_len(len).unwrap();
    }

    fn open_p2_window(path: &Path, rw: bool) -> (WindowedDev<FileDev>, MetaGeometry) {
        let layout = find_member_gpt_layout(path).unwrap().expect("GPT present");
        let dev = FileDev::open(path, rw).unwrap();
        let win = WindowedDev::new(dev, layout.p2_start, layout.p2_len).unwrap();
        let anchor = smol::block_on(probe_anchor(&win)).unwrap().expect("anchor");
        let geom = geometry_from_anchor(layout.p2_len, &anchor).unwrap();
        (win, geom)
    }

    const DISK_LEN: u64 = 20 << 20;
    const GRANULE: u64 = 4096;
    const REGION: u64 = 64 << 10;

    #[test]
    fn remove_parity_marks_remaining_parity_all_dirty() {
        let dir = TmpDir::new("rmparity");
        let pools_dir = dir.join("pools");
        let d0 = dir.join("d0.img");
        let d1 = dir.join("d1.img");
        let p0 = dir.join("p0.img");
        let p1 = dir.join("p1.img");
        for p in [&d0, &d1, &p0, &p1] {
            make_disk(p, DISK_LEN);
        }
        let created = format_pool_with_options(
            "tank",
            &[d0.clone(), d1.clone()],
            &[p0.clone(), p1.clone()],
            GRANULE,
            REGION,
            &CreateOptions {
                host_config_dir: Some(pools_dir.clone()),
                ..Default::default()
            },
        )
        .unwrap();

        // Mark p0 clean first.
        {
            let (p2_win, geom) = open_p2_window(&p0, true);
            let window = geom.intent_window(p2_win).unwrap();
            let intent = smol::block_on(open_parity_intent(
                window,
                created.array_guid.uuid16(),
                None,
            ))
            .unwrap()
            .expect("valid intent");
            let all: Vec<u64> = intent.dirty_regions();
            smol::block_on(intent.clear_dirty(&all)).unwrap();
            smol::block_on(intent.set_clean_shutdown()).unwrap();
            assert!(intent.was_clean_shutdown());
        }

        let rep = remove_disk_with_wipe(
            "tank",
            &[d0.clone(), d1.clone(), p0.clone(), p1.clone()],
            "p1",
            true,
            &RemoveOptions {
                host_config_dir: Some(pools_dir),
                meta_dir: None,
            },
        )
        .unwrap();
        assert_eq!(rep.removed.name, "p1");
        assert!(rep.parity_resync);
        assert_eq!(rep.metadata_mode, MetadataMode::Gpt);

        // Verify p1 Partition 2 anchor was wiped.
        let p1_layout = find_member_gpt_layout(&p1).unwrap().unwrap();
        let p1_win = WindowedDev::new(
            FileDev::open(&p1, false).unwrap(),
            p1_layout.p2_start,
            p1_layout.p2_len,
        )
        .unwrap();
        assert!(smol::block_on(probe_anchor(&p1_win)).unwrap().is_none());

        // Verify remaining parity p0 intent log is ALL-DIRTY.
        let (p2_win, geom) = open_p2_window(&p0, false);
        let window = geom.intent_window(p2_win).unwrap();
        let intent = smol::block_on(open_parity_intent(
            window,
            created.array_guid.uuid16(),
            None,
        ))
        .unwrap()
        .expect("valid intent");
        assert!(!intent.was_clean_shutdown());
        assert_eq!(intent.dirty_regions().len() as u64, created.regions_to_sync);
    }

    #[test]
    fn remove_with_second_absent_failed_data_member_does_not_panic() {
        let dir = TmpDir::new("twofailed");
        let pools_dir = dir.join("pools");
        let d0 = dir.join("d0.img");
        let d1 = dir.join("d1.img");
        let d2 = dir.join("d2.img");
        let p0 = dir.join("p0.img");
        let p1 = dir.join("p1.img");
        for p in [&d0, &d1, &d2, &p0, &p1] {
            make_disk(p, DISK_LEN);
        }
        format_pool_with_options(
            "tank",
            &[d0.clone(), d1.clone(), d2.clone()],
            &[p0.clone(), p1.clone()],
            GRANULE,
            REGION,
            &CreateOptions {
                host_config_dir: Some(pools_dir.clone()),
                ..Default::default()
            },
        )
        .unwrap();

        {
            let mut lp = open_pool_in(
                "tank",
                &[d0.clone(), d1.clone(), d2.clone(), p0.clone(), p1.clone()],
                Some(&pools_dir),
            )
            .unwrap();
            let fanout = fanout_disks(&lp, None, Vec::new()).unwrap();
            lp.mirror.set_disks(fanout);
            smol::block_on(lp.mirror.update(|m| {
                for mm in &mut m.members {
                    if mm.name == "d1" || mm.name == "d2" {
                        mm.state = MemberState::Failed;
                    }
                }
            }))
            .unwrap();
        }

        let rep = remove_disk_with_options(
            "tank",
            &[d0.clone(), p0.clone(), p1.clone()],
            "d1",
            &RemoveOptions {
                host_config_dir: Some(pools_dir.clone()),
                meta_dir: None,
            },
        )
        .unwrap();
        assert_eq!(rep.removed.name, "d1");
        assert!(rep.parity_resync);

        let lp = open_pool_in("tank", &[d0, p0, p1], Some(&pools_dir)).unwrap();
        let names: Vec<&str> = lp.meta.members.iter().map(|m| m.name.as_str()).collect();
        assert_eq!(names, vec!["d0", "d2", "p0", "p1"]);
    }

    #[test]
    fn open_pool_skips_roll_forward_on_failed_disk() {
        let dir = TmpDir::new("norollfailed");
        let pools_dir = dir.join("pools");
        let d0 = dir.join("d0.img");
        let d1 = dir.join("d1.img");
        let p0 = dir.join("p0.img");
        for p in [&d0, &d1, &p0] {
            make_disk(p, DISK_LEN);
        }
        let created = format_pool_with_options(
            "tank",
            &[d0.clone(), d1.clone()],
            std::slice::from_ref(&p0),
            GRANULE,
            REGION,
            &CreateOptions {
                host_config_dir: Some(pools_dir.clone()),
                ..Default::default()
            },
        )
        .unwrap();

        {
            let mut lp = open_pool_in(
                "tank",
                &[d0.clone(), d1.clone(), p0.clone()],
                Some(&pools_dir),
            )
            .unwrap();
            let d1_guid = lp
                .meta
                .members
                .iter()
                .find(|m| m.name == "d1")
                .unwrap()
                .guid;
            let fanout = fanout_disks(&lp, Some(d1_guid), Vec::new()).unwrap();
            lp.mirror.set_disks(fanout);
            let seq = smol::block_on(lp.mirror.update(|m| {
                for mm in &mut m.members {
                    if mm.guid == d1_guid {
                        mm.state = MemberState::Failed;
                    }
                }
            }))
            .unwrap();
            assert_eq!(seq, 2);
        }

        let lp = open_pool_in("tank", &[d0, d1.clone(), p0], Some(&pools_dir)).unwrap();
        assert_eq!(lp.seqno, 2);
        drop(lp);

        let (p2_win, geom) = open_p2_window(&d1, false);
        let doc = smol::block_on(read_best(&p2_win, &geom, Some(&created.array_guid)))
            .unwrap()
            .expect("d1 Partition 2 config still readable");
        assert_eq!(
            doc.seqno, 1,
            "Failed member d1 must NOT be rolled forward during open_pool"
        );
    }

    #[test]
    fn add_data_disks_rejects_duplicate_paths() {
        let dir = TmpDir::new("adddup");
        let pools_dir = dir.join("pools");
        let d0 = dir.join("d0.img");
        let p0 = dir.join("p0.img");
        let d1 = dir.join("d1.img");
        for p in [&d0, &p0, &d1] {
            make_disk(p, DISK_LEN);
        }
        format_pool_with_options(
            "tank",
            std::slice::from_ref(&d0),
            std::slice::from_ref(&p0),
            GRANULE,
            REGION,
            &CreateOptions {
                host_config_dir: Some(pools_dir.clone()),
                ..Default::default()
            },
        )
        .unwrap();

        let opts = AddOptions {
            host_config_dir: Some(pools_dir),
            ..Default::default()
        };
        let err = add_data_disks_with_options(
            "tank",
            &[d0.clone(), p0.clone()],
            &[d1.clone(), d1],
            &opts,
        )
        .err()
        .expect("duplicate new_data must fail");
        assert!(
            format!("{err:#}").contains("duplicate device"),
            "got: {err:#}"
        );

        let err = add_data_disks_with_options(
            "tank",
            &[d0.clone(), p0],
            std::slice::from_ref(&d0),
            &opts,
        )
        .err()
        .expect("existing member as new_data must fail");
        assert!(
            format!("{err:#}").contains("duplicate device"),
            "got: {err:#}"
        );
    }

    #[test]
    fn import_pool_recovers_from_data_only_and_handles_assume_clean() {
        let dir = TmpDir::new("import_modes");
        let orig_host = dir.join("orig_host");
        let new_host_default = dir.join("new_host_default");
        let new_host_clean = dir.join("new_host_clean");
        let data_only_host = dir.join("data_only_host");
        let mirror_dir = dir.join("mirror_target");
        std::fs::create_dir_all(&mirror_dir).unwrap();

        let d0 = dir.join("d0.img");
        let p0 = dir.join("p0.img");
        make_disk(&d0, DISK_LEN);
        make_disk(&p0, DISK_LEN);

        let created = format_pool_with_options(
            "nomad",
            std::slice::from_ref(&d0),
            std::slice::from_ref(&p0),
            GRANULE,
            REGION,
            &CreateOptions {
                metadata_mode: MetadataMode::Gpt,
                data_init: DataInitMode::Fresh,
                host_config_dir: Some(orig_host),
                ..Default::default()
            },
        )
        .unwrap();

        assert_eq!(
            classify_pool_locality(created.array_guid, &new_host_clean),
            PoolLocality::Foreign
        );
        assert!(open_pool_in("nomad", &[d0.clone(), p0.clone()], Some(&new_host_clean)).is_err());

        // 1. Import with `--trust-existing-parity` onto `new_host_clean`.
        let rep_clean = import_pool(
            "nomad",
            &[d0.clone(), p0.clone()],
            true,
            Some(&new_host_clean),
            std::slice::from_ref(&mirror_dir),
        )
        .unwrap();
        assert_eq!(rep_clean.array_name, "nomad");
        assert_eq!(rep_clean.array_guid, created.array_guid);
        assert!(rep_clean.was_foreign);
        assert!(rep_clean.assumed_clean);
        assert_eq!(rep_clean.epochs_bumped, 0);
        assert_eq!(rep_clean.seqno, 2);
        let env_clean =
            ferraid_datapath::disk::host_config::read_verified_config_file(&rep_clean.config_path)
                .unwrap();
        assert_eq!(env_clean.meta.members[1].parity_epoch, 0);
        assert!(
            ferraid_datapath::disk::host_config::read_verified_config_file(
                &mirror_dir
                    .join(created.array_guid.to_hex())
                    .join("config.json")
            )
            .is_some()
        );

        // 2. Default import onto `new_host_default`: bumps parity_epoch 0 -> 1.
        let rep_def = import_pool(
            "nomad",
            &[d0.clone(), p0],
            false,
            Some(&new_host_default),
            &[],
        )
        .unwrap();
        assert_eq!(rep_def.epochs_bumped, 1);
        assert_eq!(rep_def.seqno, 3);
        let env_def =
            ferraid_datapath::disk::host_config::read_verified_config_file(&rep_def.config_path)
                .unwrap();
        assert_eq!(env_def.meta.members[1].parity_epoch, 1);

        // 3. Import from DATA DISK ALONE (parity lost + no host config)!
        let rep_data = import_pool(
            "nomad",
            std::slice::from_ref(&d0),
            false,
            Some(&data_only_host),
            &[],
        )
        .unwrap();
        assert_eq!(rep_data.array_guid, created.array_guid);
        assert_eq!(rep_data.epochs_bumped, 1);
        assert_eq!(rep_data.seqno, 4);
    }

    #[test]
    fn rebind_disks_updates_identity_and_rejects_undersized_target() {
        let dir = TmpDir::new("rebind_test");
        let pools_dir = dir.join("pools");
        let d0 = dir.join("d0.img");
        let p0 = dir.join("p0.img");
        let d0_moved = dir.join("d0_moved.img");
        let d0_tiny = dir.join("d0_tiny.img");
        let disk_len = 2u64 << 20;
        make_disk(&d0, disk_len);
        make_disk(&p0, disk_len);
        make_disk(&d0_moved, disk_len);
        make_disk(&d0_tiny, 512 << 10);

        let uuid_raw = [0x22u8; 16];
        {
            let f = OpenOptions::new().write(true).open(&d0_moved).unwrap();
            f.write_all_at(b"XFSB", 0).unwrap();
            f.write_all_at(&uuid_raw, 32).unwrap();
            f.sync_data().unwrap();
        }

        format_pool_with_options(
            "extrebind",
            std::slice::from_ref(&d0),
            std::slice::from_ref(&p0),
            GRANULE,
            REGION,
            &CreateOptions {
                metadata_mode: MetadataMode::External,
                data_init: DataInitMode::Raw,
                host_config_dir: Some(pools_dir.clone()),
                ..Default::default()
            },
        )
        .unwrap();

        let err = rebind_disks(
            "extrebind",
            &[("d0".into(), d0_tiny)],
            Some(&pools_dir),
            false,
        )
        .unwrap_err();
        assert!(format!("{err:#}").contains("too small"), "got: {err:#}");

        let rep = rebind_disks(
            "extrebind",
            &[("d0".into(), d0_moved.clone())],
            Some(&pools_dir),
            false,
        )
        .unwrap();
        assert_eq!(rep.seqno, 2);
        assert_eq!(rep.rebound.len(), 1);
        assert_eq!(rep.rebound[0].0, "d0");

        let lp = open_pool_in("extrebind", &[d0_moved.clone(), p0], Some(&pools_dir)).unwrap();
        let d0_id = lp.meta.members[0].identity.as_ref().unwrap();
        assert_eq!(d0_id.dev_len_bytes, disk_len);
        assert_eq!(
            d0_id.file_hint.as_deref(),
            Some(std::fs::canonicalize(&d0_moved).unwrap().to_str().unwrap())
        );
    }

    #[test]
    fn gpt_add_joins_p2_to_config_mirror_and_external_remove_cleans_intent() {
        let dir = TmpDir::new("gpt_add_rm");
        let pools_dir = dir.join("pools");

        // 1. GPT `--keep-existing-data` add of d1: appends Partition 2 and joins ConfigMirror!
        let d0 = dir.join("gpt_d0.img");
        let d1 = dir.join("gpt_d1.img");
        let p0 = dir.join("gpt_p0.img");
        for p in [&d0, &d1, &p0] {
            make_disk(p, DISK_LEN);
        }
        // Give d1 a 2 MiB Partition 1 + XFS magic with 17 MiB free tail space.
        {
            let p1_first_lba = (1u64 << 20) / 512;
            let p1_last_lba = ((3u64 << 20) / 512) - 1;
            write_test_gpt_p1(&d1, DISK_LEN, p1_first_lba, p1_last_lba, 0, "adopted-d1");
            let f = OpenOptions::new().read(true).write(true).open(&d1).unwrap();
            let p1_start = p1_first_lba * 512;
            f.write_all_at(b"XFSB", p1_start).unwrap();
            f.write_all_at(&[0x55; 16], p1_start + 32).unwrap();
            f.sync_data().unwrap();
        }
        let created = format_pool_with_options(
            "gptgrow",
            std::slice::from_ref(&d0),
            std::slice::from_ref(&p0),
            GRANULE,
            REGION,
            &CreateOptions {
                metadata_mode: MetadataMode::Gpt,
                data_init: DataInitMode::Fresh,
                host_config_dir: Some(pools_dir.clone()),
                ..Default::default()
            },
        )
        .unwrap();

        let add_rep = add_data_disks_with_options(
            "gptgrow",
            &[d0, p0],
            std::slice::from_ref(&d1),
            &AddOptions {
                data_init: DataInitMode::Adopt,
                force: false,
                host_config_dir: Some(pools_dir.clone()),
                meta_dir: None,
            },
        )
        .unwrap();
        assert_eq!(add_rep.seqno, 2);
        assert_eq!(add_rep.parity_marked, 1);
        assert_eq!(add_rep.added[0].0, "d1");

        // Verify d1 now carries Partition 2 with Data Anchor AND seqno 2 config!
        let (d1_p2, d1_geom) = open_p2_window(&d1, false);
        let doc = smol::block_on(read_best(&d1_p2, &d1_geom, Some(&created.array_guid)))
            .unwrap()
            .expect("d1 Partition 2 must carry committed config");
        assert_eq!(doc.seqno, 2);
        assert_eq!(doc.meta.members.len(), 3);

        // 2. External P=2 -> remove p1 cleans up obsolete `intent_p1.img`.
        let od0 = dir.join("ext_d0.img");
        let op0 = dir.join("ext_p0.img");
        let op1 = dir.join("ext_p1.img");
        for p in [&od0, &op0, &op1] {
            make_disk(p, 2u64 << 20);
        }
        let ext_created = format_pool_with_options(
            "extrm",
            std::slice::from_ref(&od0),
            &[op0.clone(), op1.clone()],
            GRANULE,
            REGION,
            &CreateOptions {
                metadata_mode: MetadataMode::External,
                data_init: DataInitMode::Raw,
                host_config_dir: Some(pools_dir.clone()),
                ..Default::default()
            },
        )
        .unwrap();
        let pool_dir = pools_dir.join(ext_created.array_guid.to_hex());
        assert!(external_intent_path(&pool_dir, 0).is_file());
        assert!(external_intent_path(&pool_dir, 1).is_file());

        let rm_rep = remove_disk_with_options(
            "extrm",
            &[od0, op0, op1],
            "p1",
            &RemoveOptions {
                host_config_dir: Some(pools_dir),
                meta_dir: None,
            },
        )
        .unwrap();
        assert_eq!(rm_rep.removed.name, "p1");
        assert_eq!(rm_rep.metadata_mode, MetadataMode::External);
        assert!(external_intent_path(&pool_dir, 0).is_file());
        assert!(!external_intent_path(&pool_dir, 1).exists());
    }

    #[test]
    fn gpt_import_boot_resync_semantics() {
        let dir = TmpDir::new("gpt_import_boot");
        let orig_host = dir.join("orig_host");
        let clean_host = dir.join("clean_host");
        let fenced_host = dir.join("fenced_host");
        let d0 = dir.join("d0.img");
        let p0 = dir.join("p0.img");
        make_disk(&d0, DISK_LEN);
        make_disk(&p0, DISK_LEN);

        let created = format_pool_with_options(
            "traveler",
            std::slice::from_ref(&d0),
            std::slice::from_ref(&p0),
            GRANULE,
            REGION,
            &CreateOptions {
                metadata_mode: MetadataMode::Gpt,
                data_init: DataInitMode::Fresh,
                host_config_dir: Some(orig_host.clone()),
                ..Default::default()
            },
        )
        .unwrap();

        // Boot once on orig_host and settle cleanly so p0's IntentLog is CLEAN at epoch 0.
        {
            let boot = ferraid_datapath::coordinator::spawn_with_options(
                vec![d0.clone(), p0.clone()],
                ferraid_datapath::coordinator::StartOptions {
                    host_config_dir: Some(orig_host),
                    ..Default::default()
                },
            )
            .unwrap();
            let o = boot.waiter.wait().unwrap();
            assert!(!o.was_clean);
            boot.handle.settle().unwrap();
            boot.handle.shutdown();
            boot.join.join().unwrap().unwrap();
        }

        // Import with `--trust-existing-parity` onto `clean_host`: next boot is CLEAN.
        let rep_clean = import_pool(
            "traveler",
            &[d0.clone(), p0.clone()],
            true,
            Some(&clean_host),
            &[],
        )
        .unwrap();
        assert_eq!(rep_clean.epochs_bumped, 0);
        {
            let boot = ferraid_datapath::coordinator::spawn_with_options(
                vec![d0.clone(), p0.clone()],
                ferraid_datapath::coordinator::StartOptions {
                    host_config_dir: Some(clean_host),
                    ..Default::default()
                },
            )
            .unwrap();
            let o = boot.waiter.wait().unwrap();
            assert!(o.was_clean);
            assert_eq!(o.recovered_regions, 0);
            boot.handle.settle().unwrap();
            boot.handle.shutdown();
            boot.join.join().unwrap().unwrap();
        }

        // Default import onto `fenced_host`: bumps parity_epoch 0 -> 1 -> FULL resync.
        let rep_fenced = import_pool(
            "traveler",
            &[d0.clone(), p0.clone()],
            false,
            Some(&fenced_host),
            &[],
        )
        .unwrap();
        assert_eq!(rep_fenced.epochs_bumped, 1);
        {
            let boot = ferraid_datapath::coordinator::spawn_with_options(
                vec![d0, p0],
                ferraid_datapath::coordinator::StartOptions {
                    host_config_dir: Some(fenced_host),
                    ..Default::default()
                },
            )
            .unwrap();
            let o = boot.waiter.wait().unwrap();
            assert!(!o.was_clean && o.recovered_regions == created.regions_to_sync);
            boot.handle.settle().unwrap();
            boot.handle.shutdown();
            boot.join.join().unwrap().unwrap();
        }
    }

    #[test]
    fn external_add_data_disks_adopt_and_raw_are_zero_touch() {
        use sha2::{Digest, Sha256};

        let dir = TmpDir::new("ext_add_zero_touch");
        let pools_dir = dir.join("pools");
        let d0 = dir.join("d0.img");
        let p0 = dir.join("p0.img");
        let d1_gpt = dir.join("d1_gpt.img");
        let d2_raw = dir.join("d2_raw.img");
        let disk_len: u64 = 2 << 20;
        for p in [&d0, &p0, &d1_gpt, &d2_raw] {
            make_disk(p, disk_len);
        }

        // Format d1_gpt with an existing 1 MiB GPT Partition 1 + XFS magic.
        let (p1_uuid_str, d1_disk_guid_str, p1_len) = {
            let p1_first_lba = (512 << 10) / 512;
            let p1_last_lba = ((1536 << 10) / 512) - 1;
            let (dg_str, p1_uuid_str, _) = write_test_gpt_p1(
                &d1_gpt,
                disk_len,
                p1_first_lba,
                p1_last_lba,
                0,
                "ext-adopt-d1",
            );
            let f = OpenOptions::new()
                .read(true)
                .write(true)
                .open(&d1_gpt)
                .unwrap();
            let p1_start = p1_first_lba * 512;
            f.write_all_at(b"XFSB", p1_start).unwrap();
            f.write_all_at(&[0x44; 16], p1_start + 32).unwrap();
            f.sync_data().unwrap();
            (p1_uuid_str, dg_str, (p1_last_lba - p1_first_lba + 1) * 512)
        };
        let d1_sha_before: [u8; 32] = Sha256::digest(std::fs::read(&d1_gpt).unwrap()).into();

        // Write non-signature sentinel bytes in d2_raw so we verify exact zero-touch preservation.
        {
            let f = OpenOptions::new().write(true).open(&d2_raw).unwrap();
            f.write_all_at(&[0xA5u8; 4096], 128 << 10).unwrap();
            f.sync_data().unwrap();
        }
        let d2_sha_before: [u8; 32] = Sha256::digest(std::fs::read(&d2_raw).unwrap()).into();

        let created = format_pool_with_options(
            "extgrow",
            std::slice::from_ref(&d0),
            std::slice::from_ref(&p0),
            GRANULE,
            REGION,
            &CreateOptions {
                metadata_mode: MetadataMode::External,
                data_init: DataInitMode::Raw,
                host_config_dir: Some(pools_dir.clone()),
                ..Default::default()
            },
        )
        .unwrap();

        // 1. Add d1_gpt with DataInitMode::Adopt.
        let rep1 = add_data_disks_with_options(
            "extgrow",
            &[d0.clone(), p0.clone()],
            std::slice::from_ref(&d1_gpt),
            &AddOptions {
                data_init: DataInitMode::Adopt,
                force: false,
                host_config_dir: Some(pools_dir.clone()),
                meta_dir: None,
            },
        )
        .unwrap();
        assert_eq!(rep1.seqno, 2);
        assert!(rep1.parity_marked > 0);
        assert_eq!(rep1.added.len(), 1);
        assert_eq!(rep1.added[0].0, "d1");
        let d1_sha_after: [u8; 32] = Sha256::digest(std::fs::read(&d1_gpt).unwrap()).into();
        assert_eq!(
            d1_sha_after, d1_sha_before,
            "External Adopt add must modify 0 bytes on newly added disk"
        );

        let cfg_path = pools_dir
            .join(created.array_guid.to_hex())
            .join("config.json");
        let env1 =
            ferraid_datapath::disk::host_config::read_verified_config_file(&cfg_path).unwrap();
        assert_eq!(env1.seqno, 2);
        let d1_meta = env1.meta.members.iter().find(|m| m.name == "d1").unwrap();
        assert_eq!(d1_meta.tail_geom, None);
        assert_eq!(d1_meta.usable_bytes, p1_len);
        let d1_id = d1_meta.identity.as_ref().expect("d1 identity recorded");
        assert_eq!(d1_id.part_uuid.as_deref(), Some(p1_uuid_str.as_str()));
        assert_eq!(
            d1_id.gpt_disk_guid.as_deref(),
            Some(d1_disk_guid_str.as_str())
        );
        assert_eq!(d1_id.dev_len_bytes, p1_len);

        // 2. Add d2_raw with DataInitMode::Raw.
        let rep2 = add_data_disks_with_options(
            "extgrow",
            &[d0.clone(), d1_gpt.clone(), p0.clone()],
            std::slice::from_ref(&d2_raw),
            &AddOptions {
                data_init: DataInitMode::Raw,
                force: false,
                host_config_dir: Some(pools_dir.clone()),
                meta_dir: None,
            },
        )
        .unwrap();
        assert_eq!(rep2.seqno, 3);
        assert!(rep2.parity_marked > 0);
        assert_eq!(rep2.added.len(), 1);
        assert_eq!(rep2.added[0].0, "d2");
        let d2_sha_after: [u8; 32] = Sha256::digest(std::fs::read(&d2_raw).unwrap()).into();
        assert_eq!(
            d2_sha_after, d2_sha_before,
            "External Raw add must modify 0 bytes on newly added disk"
        );

        let env2 =
            ferraid_datapath::disk::host_config::read_verified_config_file(&cfg_path).unwrap();
        assert_eq!(env2.seqno, 3);
        let d2_meta = env2.meta.members.iter().find(|m| m.name == "d2").unwrap();
        assert_eq!(d2_meta.tail_geom, None);
        assert_eq!(d2_meta.usable_bytes, disk_len);
        let d2_id = d2_meta.identity.as_ref().expect("d2 identity recorded");
        assert_eq!(d2_id.part_uuid, None);
        assert_eq!(d2_id.gpt_disk_guid, None);
        assert_eq!(d2_id.dev_len_bytes, disk_len);
        assert_eq!(
            d2_id.file_hint.as_deref(),
            Some(std::fs::canonicalize(&d2_raw).unwrap().to_str().unwrap())
        );

        // Verify parity intent log is ALL-DIRTY and grown pool opens cleanly.
        let ipath = external_intent_path(&pools_dir.join(created.array_guid.to_hex()), 0);
        let idev = FileDev::open(&ipath, false).unwrap();
        let intent = smol::block_on(open_parity_intent(idev, created.array_guid.uuid16(), None))
            .unwrap()
            .expect("valid external intent log");
        assert!(!intent.was_clean_shutdown());
        assert_eq!(intent.dirty_regions().len() as u64, rep2.regions_to_sync);

        let lp = open_pool_in("extgrow", &[d0, d1_gpt, d2_raw, p0], Some(&pools_dir)).unwrap();
        assert_eq!(lp.seqno, 3);
        assert_eq!(lp.disks.len(), 4);
    }

    #[test]
    fn external_add_data_disks_refuses_undersized_parity() {
        use sha2::{Digest, Sha256};

        let dir = TmpDir::new("ext_add_small_parity");
        let pools_dir = dir.join("pools");
        let d0 = dir.join("d0.img");
        let p0 = dir.join("p0.img");
        let d_big = dir.join("d_big.img");
        make_disk(&d0, 2 << 20);
        make_disk(&p0, 2 << 20);
        make_disk(&d_big, 4 << 20);
        let d_big_sha_before: [u8; 32] = Sha256::digest(std::fs::read(&d_big).unwrap()).into();

        let created = format_pool_with_options(
            "extsmallp",
            std::slice::from_ref(&d0),
            std::slice::from_ref(&p0),
            GRANULE,
            REGION,
            &CreateOptions {
                metadata_mode: MetadataMode::External,
                data_init: DataInitMode::Raw,
                host_config_dir: Some(pools_dir.clone()),
                ..Default::default()
            },
        )
        .unwrap();

        let err = add_data_disks_with_options(
            "extsmallp",
            &[d0.clone(), p0.clone()],
            std::slice::from_ref(&d_big),
            &AddOptions {
                data_init: DataInitMode::Raw,
                force: false,
                host_config_dir: Some(pools_dir.clone()),
                meta_dir: None,
            },
        )
        .err()
        .expect("undersized Ok parity must be refused");
        let msg = format!("{err:#}");
        assert!(
            msg.contains("parity member p0 is too small for the grown array"),
            "unexpected error: {msg}"
        );

        let d_big_sha_after: [u8; 32] = Sha256::digest(std::fs::read(&d_big).unwrap()).into();
        assert_eq!(d_big_sha_after, d_big_sha_before);

        let cfg_path = pools_dir
            .join(created.array_guid.to_hex())
            .join("config.json");
        let env =
            ferraid_datapath::disk::host_config::read_verified_config_file(&cfg_path).unwrap();
        assert_eq!(env.seqno, 1);
        assert_eq!(env.meta.members.len(), 2);
    }
}
