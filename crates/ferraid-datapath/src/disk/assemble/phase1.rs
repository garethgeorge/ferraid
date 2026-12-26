use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;

use anyhow::Result;
use ferraid_core::config_store::{
    CommitPhase, ConfigMirror, DecodedConfigPage, ReplicaId, read_best,
};
use ferraid_core::file_dev::FileDev;
use ferraid_core::meta::{
    ArrayMeta, Guid, MemberMeta, MemberRole, MemberState, MetaPartUuid, PoolGuid,
};

use super::backing_store::BackingStore;
use super::{AssembleError, OpenPoolOptions};
use crate::disk::device::{
    AccessMode, DEFAULT_PARTUUID_DIR, DeviceKey, device_key_for, is_block_partition,
    open_inspect_backing, verified_kernel_partition,
};
use crate::disk::host_config::{CONFIG_IMG_FILENAME, resolve_host_config_dirs};
use crate::disk::identity_bind::{
    self, BindResult, CandidateDevice, bind_array_members, is_disallowed_gpt_type_for_role,
};
use crate::disk::probe::{ProbeOptions, ProbedConfigSlice, ProbedDisk};
use crate::disk::select::{
    PoolLocality, PoolSelectError, SelectPoolOptions, SelectedPool, classify_pool_locality,
    select_pool,
};

/// Lockless read-only pool snapshot produced by Phase 1 consensus and
/// `bind_array_members` (zero `flock`, zero `O_EXCL`, zero `pool.lock`).
pub struct InspectedPool {
    pub meta: ArrayMeta,
    pub seqno: u64,
    pub locality: PoolLocality,
    pub host_config_dirs: Vec<PathBuf>,
    pub present_members: BTreeMap<Guid, PathBuf>,
}

pub(super) struct Phase1Snapshot {
    pub selected: SelectedPool,
    pub locality: PoolLocality,
    pub host_dirs: Vec<PathBuf>,
    pub meta: ArrayMeta,
    pub seqno: u64,
    pub bind_res: BindResult,
}

pub(super) fn format_bind_errors(errors: &[identity_bind::BindError]) -> String {
    errors
        .iter()
        .map(ToString::to_string)
        .collect::<Vec<_>>()
        .join("; ")
}

/// Shared strictly lockless Phase 1 discovery + consensus + member binding used
/// by both `open_pool_locked` and [`inspect_pool_readonly`].
pub(super) fn phase1_inspect_pool(
    devices: &[PathBuf],
    opts: &OpenPoolOptions,
) -> Result<Phase1Snapshot> {
    let auto_scanned = opts.auto_scan_when_empty && devices.is_empty();
    let host_dirs = resolve_host_config_dirs(&opts.host_config_dirs);

    let selected = select_pool(
        &opts.pool,
        devices,
        &SelectPoolOptions {
            host_config_dirs: host_dirs.clone(),
            include_host_configs: true,
            reject_other_disk_pools: opts.reject_other_disk_pools,
            probe: ProbeOptions {
                skip_unreadable: opts.allow_degraded || auto_scanned,
                scan_dir: opts.scan_dir.clone(),
                auto_scan_when_empty: opts.auto_scan_when_empty,
            },
        },
    )?;

    let array_guid = selected.array_guid;
    let locality = classify_pool_locality(array_guid, &host_dirs);
    if !opts.allow_foreign {
        match locality {
            PoolLocality::Local => {}
            PoolLocality::Foreign => {
                let dirs_desc = host_dirs
                    .iter()
                    .map(|d| d.display().to_string())
                    .collect::<Vec<_>>()
                    .join(", ");
                let pool_name = selected.best_meta.array_name.to_string();
                let detail = format!(
                    "pool '{pool_name}' ({array_guid}) is FOREIGN (no {CONFIG_IMG_FILENAME} in [{dirs_desc}]); \
                     run `ferraid pool import {pool_name}` to import it before starting"
                );
                return Err(AssembleError::ForeignPool {
                    pool_name,
                    pool_guid: array_guid,
                    detail,
                }
                .into());
            }
            PoolLocality::LocalCorrupt => {
                let dirs_desc = host_dirs
                    .iter()
                    .map(|d| d.display().to_string())
                    .collect::<Vec<_>>()
                    .join(", ");
                let pool_name = selected.best_meta.array_name.to_string();
                return Err(PoolSelectError::Corrupt(format!(
                    "pool '{pool_name}' ({array_guid}) has corrupt or empty local {CONFIG_IMG_FILENAME} \
                     in [{dirs_desc}] (zero valid host replicas matching pool GUID); \
                     inspect with `ferraid inspect-config` or re-import with `ferraid pool import --force {pool_name}`"
                ))
                .into());
            }
        }
    }

    let (meta, seqno) = phase1_lockless_consensus(
        array_guid,
        &selected.best_page,
        &selected.disk_config_slices,
        &selected.host_config_paths,
        opts.allow_degraded,
    )?;
    let all_cands: Vec<CandidateDevice> = selected
        .disks
        .iter()
        .flat_map(ProbedDisk::to_bind_candidates)
        .collect();
    let bind_res = bind_array_members(&meta, &all_cands);

    Ok(Phase1Snapshot {
        selected,
        locality,
        host_dirs,
        meta,
        seqno,
        bind_res,
    })
}

/// Pure lockless lookup of a kernel partition leaf matching `m.part_uuid` under
/// `/dev/disk/by-partuuid`, verifying GPT type compatibility for `m.role()`.
pub(super) fn resolve_partition_leaf_for_member(
    m: &MemberMeta,
) -> Option<(PathBuf, DeviceKey, (u32, u32))> {
    let by_pu_path = std::path::Path::new(DEFAULT_PARTUUID_DIR).join(m.part_uuid.to_string());
    let canon = std::fs::canonicalize(&by_pu_path).ok()?;
    if !is_block_partition(&canon) {
        return None;
    }
    let md = std::fs::metadata(&canon).ok()?;
    let (key, dev_num, true) = device_key_for(&md)? else {
        return None;
    };
    let id = verified_kernel_partition(dev_num, None, Some(m.part_uuid.into())).ok()?;
    if is_disallowed_gpt_type_for_role(m.role(), &id.gpt_type_guid) {
        return None;
    }
    Some((canon, key, dev_num))
}

/// Reject standalone kernel metadata partition leaves for active config slices
/// (shared between `inspect_pool_readonly` and `open_pool_locked`).
pub(super) fn reject_standalone_meta_partition_leaf(
    disks: &[ProbedDisk],
    rep: &ProbedConfigSlice,
) -> Result<()> {
    if disks.iter().any(|d| d.key == rep.key && d.is_partition) {
        return Err(AssembleError::InvalidMemberBacking {
            detail: format!(
                "standalone metadata partition leaf {} is unsupported; use whole disks or --config-placement host",
                rep.path.display()
            ),
        }
        .into());
    }
    Ok(())
}

/// Strictly lockless read-only pool inspection (zero `flock`, zero `O_EXCL`,
/// zero host `config.img` creation).
///
/// Mirrors `allow_foreign`, `allow_bind_errors || devices.is_empty()`,
/// standalone metadata partition rejection, auto-scanned partition-leaf
/// lookup for `!has_config` members, and P2-only member presence under
/// `allow_missing_payloads`. Member-size (`usable_bytes <= slice_len`/`dev_len`)
/// and partition-leaf `intent_part_uuid().is_none()` checks are deferred to
/// Phase 2.
pub fn inspect_pool_readonly(devices: &[PathBuf], opts: &OpenPoolOptions) -> Result<InspectedPool> {
    let snap = phase1_inspect_pool(devices, opts)?;
    finish_inspect_pool(snap, devices.is_empty(), opts)
}

pub(super) fn finish_inspect_pool(
    snap: Phase1Snapshot,
    devices_empty: bool,
    opts: &OpenPoolOptions,
) -> Result<InspectedPool> {
    let auto_scanned = opts.auto_scan_when_empty && devices_empty;

    let ok_member_meta_uuids: BTreeSet<MetaPartUuid> = snap
        .meta
        .members
        .iter()
        .filter(|m| m.state == MemberState::Ok)
        .filter_map(|m| m.meta_part_uuid)
        .collect();
    let mut ok_reps_by_meta: BTreeMap<MetaPartUuid, &ProbedConfigSlice> = BTreeMap::new();
    for rep in &snap.selected.disk_config_slices {
        if let Some(mpu) = rep.part_uuid
            && ok_member_meta_uuids.contains(&mpu)
        {
            reject_standalone_meta_partition_leaf(&snap.selected.disks, rep)?;
            ok_reps_by_meta.insert(mpu, rep);
        }
    }

    if !snap.bind_res.is_ok() && !(opts.allow_bind_errors || devices_empty) {
        return Err(AssembleError::IdentityBindFailed {
            pool: snap.meta.array_name.to_string(),
            detail: format_bind_errors(&snap.bind_res.errors),
        }
        .into());
    }

    let mut present_members = BTreeMap::new();
    for m in snap
        .meta
        .members_of(MemberRole::Data)
        .chain(snap.meta.members_of(MemberRole::Parity))
    {
        if let Some(binding) = snap.bind_res.binding_for(m.part_uuid.as_guid()) {
            present_members.insert(m.part_uuid.as_guid(), binding.candidate.path.clone());
        } else if auto_scanned
            && !m.has_config()
            && let Some((canon, _, _)) = resolve_partition_leaf_for_member(m)
        {
            present_members.insert(m.part_uuid.as_guid(), canon);
        } else if opts.allow_missing_payloads
            && let Some(r) = m
                .meta_part_uuid
                .and_then(|mpu| ok_reps_by_meta.get(&mpu).copied())
        {
            present_members.insert(m.part_uuid.as_guid(), r.path.clone());
        }
    }

    Ok(InspectedPool {
        meta: snap.meta,
        seqno: snap.seqno,
        locality: snap.locality,
        host_config_dirs: snap.host_dirs,
        present_members,
    })
}

pub(super) fn check_phase_drift(
    p1_seqno: u64,
    p1_meta: &ArrayMeta,
    p2_seqno: u64,
    p2_meta: &ArrayMeta,
) -> Result<()> {
    if p2_seqno != p1_seqno || p2_meta != p1_meta {
        return Err(AssembleError::ConfigDrift {
            pool: p2_meta.array_name.to_string(),
            phase1_seqno: p1_seqno,
            phase2_seqno: p2_seqno,
        }
        .into());
    }
    Ok(())
}

/// Compute the allowed active `Ok` disk `meta_part_uuid` set for Phase 1
/// lockless consensus so stale/ejected or forked spares and `Failed` members
/// never poison `ConfigMirror::read_agree` or trigger deterministic drift
/// between Phase 1 and Phase 2.
///
/// Critical 2PC rule: when `best_page` is `Tentative(S+1)`, also union the `Ok`
/// `meta_part_uuid`s from every `Committed(S)` page at `seqno == S` across disk
/// and host replicas so a torn prepare replacing/failing a member still sees
/// the full `Committed(S)` membership and discards cleanly instead of falsely
/// rolling forward.
fn phase1_allowed_disk_meta_uuids(
    best_page: &DecodedConfigPage,
    disk_config_slices: &[ProbedConfigSlice],
    host_config_paths: &[PathBuf],
) -> BTreeSet<MetaPartUuid> {
    let mut allowed: BTreeSet<MetaPartUuid> = best_page
        .meta
        .members
        .iter()
        .filter(|m| m.state == MemberState::Ok)
        .filter_map(|m| m.meta_part_uuid)
        .collect();

    if best_page.phase == CommitPhase::Tentative
        && let Some(prev_seqno) = best_page.seqno.checked_sub(1)
    {
        for rep in disk_config_slices {
            if let Some(ref d) = rep.decoded
                && d.phase == CommitPhase::Committed
                && d.seqno == prev_seqno
            {
                for m in &d.meta.members {
                    if m.state == MemberState::Ok
                        && let Some(mpu) = m.meta_part_uuid
                    {
                        allowed.insert(mpu);
                    }
                }
            }
        }
        for cfg_path in host_config_paths {
            if !cfg_path.is_file() {
                continue;
            }
            if let Ok(b) = open_inspect_backing(cfg_path)
                && let Ok(fdev) = b.into_file_dev()
                && let Ok(Some(d)) = smol::block_on(read_best(&fdev, None))
                && d.phase == CommitPhase::Committed
                && d.seqno == prev_seqno
                && d.meta.array_guid == best_page.meta.array_guid
            {
                for m in &d.meta.members {
                    if m.state == MemberState::Ok
                        && let Some(mpu) = m.meta_part_uuid
                    {
                        allowed.insert(mpu);
                    }
                }
            }
        }
    }

    allowed
}

/// Phase 1 (strictly lockless RO consensus): open active discovered disk config
/// slices (filtered to `Ok` `meta_part_uuid`s, with `Committed(S)` union under
/// `Tentative(S+1)`) and *existing* host `config.img` files via
/// [`open_inspect_backing`] (zero `flock`, zero `O_EXCL`, NEVER calls
/// `create_or_ensure_config_img`) and run [`ConfigMirror::read_agree`] to
/// determine the active `ArrayMeta` and `seqno`.
///
/// Exported for `ferraid-control`'s `ImportPoolOp::preview()` so foreign-pool
/// dry-runs perform lockless torn-prepare consensus directly over on-disk
/// Partition 2 replicas.
pub fn phase1_lockless_consensus(
    array_guid: Guid,
    best_page: &DecodedConfigPage,
    disk_config_slices: &[ProbedConfigSlice],
    host_config_paths: &[PathBuf],
    allow_degraded: bool,
) -> Result<(ArrayMeta, u64)> {
    let allowed_meta_uuids =
        phase1_allowed_disk_meta_uuids(best_page, disk_config_slices, host_config_paths);
    let mut ro_store = BackingStore::new();
    let mut ro_inputs: Vec<(FileDev, ReplicaId)> = Vec::new();

    for rep in disk_config_slices {
        let meta_uuid = match rep.part_uuid {
            Some(u) => u,
            None => {
                let msg = format!(
                    "GPT Partition 2 {} is missing a valid non-zero metadata partition UUID",
                    rep.path.display()
                );
                if allow_degraded {
                    log::warn!("degraded probe: skipping {msg}");
                    continue;
                }
                return Err(AssembleError::InvalidMemberBacking { detail: msg }.into());
            }
        };
        if !allowed_meta_uuids.contains(&meta_uuid) {
            continue;
        }
        match ro_store.slice_file_dev(
            rep.key,
            &rep.path,
            rep.slice_off,
            rep.slice_len,
            AccessMode::ReadOnly,
            false,
        ) {
            Ok(slice) => ro_inputs.push((slice, ReplicaId::Disk(meta_uuid))),
            Err(e) if allow_degraded => {
                log::warn!(
                    "degraded probe: skipping unreadable GPT Partition 2 {}: {e:#}",
                    rep.path.display()
                );
            }
            Err(e) => return Err(e),
        }
    }

    // Phase 1 NEVER creates missing host config.img files — only inspect files
    // that already exist on disk.
    let mut seen_host_keys: BTreeSet<DeviceKey> = BTreeSet::new();
    for (dir_ordinal, cfg_path) in host_config_paths.iter().enumerate() {
        if !cfg_path.is_file() {
            continue;
        }
        let Ok(canon) = std::fs::canonicalize(cfg_path) else {
            continue;
        };
        let Ok(md) = std::fs::metadata(&canon) else {
            continue;
        };
        let Some((key, _, _)) = device_key_for(&md) else {
            continue;
        };
        if !seen_host_keys.insert(key) {
            continue;
        }
        match ro_store.open_file_dev(key, &canon, AccessMode::ReadOnly, false) {
            Ok((hdev, _)) => ro_inputs.push((hdev, ReplicaId::Host(dir_ordinal))),
            Err(e) => {
                log::warn!(
                    "ignoring unreadable host config {} during lockless phase 1: {e:#}",
                    cfg_path.display()
                );
            }
        }
    }

    if ro_inputs.is_empty() {
        return Err(AssembleError::NoConfigReplicas {
            detail: format!("no readable config replicas found for pool {array_guid}"),
        }
        .into());
    }
    let expected_pool_guid = PoolGuid::try_from(array_guid)?;
    let ro_mirror = smol::block_on(ConfigMirror::read_agree(
        ro_inputs,
        Some(&expected_pool_guid),
    ))
    .map_err(|source| AssembleError::CorruptConfig {
        pool_guid: array_guid,
        op: "assemble config",
        source,
    })?;
    Ok((ro_mirror.current(), ro_mirror.seqno()))
}
