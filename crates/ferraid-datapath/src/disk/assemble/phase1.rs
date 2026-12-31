use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use anyhow::Result;
use ferraid_core::config_store::{ConfigMirror, ReplicaId};
use ferraid_core::file_dev::FileDev;
use ferraid_core::meta::{
    ArrayMeta, ConfigPlacement, Guid, MemberMeta, MemberRole, MemberState, MetaPartUuid, PoolGuid,
};

use super::backing_store::BackingStore;
use super::{AssembleError, MissingMember, OpenPoolOptions, collect_missing_active_members};
use crate::disk::device::{
    AccessMode, DEFAULT_PARTUUID_DIR, DeviceKey, device_key_for, is_block_partition,
    verified_kernel_partition,
};
use crate::disk::host_config::{CONFIG_IMG_FILENAME, resolve_host_config_dir};
use crate::disk::identity_bind::{
    self, BindResult, CandidateDevice, bind_array_members, is_disallowed_gpt_type_for_role,
};
use crate::disk::intent_resolve::resolve_same_disk_intent_slice;
use crate::disk::probe::{ProbedConfigSlice, ProbedDisk};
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
    pub host_config_dir: PathBuf,
    pub present_members: BTreeMap<Guid, PathBuf>,
    /// Byte length of each present parity member's same-disk GPT Partition 3
    /// write-intent slice (keyed by payload `part_uuid`), when present.
    pub present_intent_lens: BTreeMap<Guid, u64>,
}

pub(super) struct Phase1Snapshot {
    pub selected: SelectedPool,
    pub locality: PoolLocality,
    pub host_dir: PathBuf,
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

pub(super) fn check_pool_locality(
    array_guid: Guid,
    pool_name: &str,
    locality: PoolLocality,
    host_dir: &Path,
    allow_foreign: bool,
    allow_corrupt: bool,
) -> Result<()> {
    if allow_foreign {
        return Ok(());
    }
    match locality {
        PoolLocality::Local => Ok(()),
        PoolLocality::Foreign => {
            let detail = format!(
                "pool '{pool_name}' ({array_guid}) is FOREIGN (no {CONFIG_IMG_FILENAME} in {}); \
                 run `ferraid pool import {pool_name}` to import it before starting",
                host_dir.display()
            );
            Err(AssembleError::ForeignPool {
                pool_name: pool_name.to_string(),
                pool_guid: array_guid,
                detail,
            }
            .into())
        }
        PoolLocality::LocalCorrupt if allow_corrupt => Ok(()),
        PoolLocality::LocalCorrupt => Err(PoolSelectError::Corrupt(format!(
            "pool '{pool_name}' ({array_guid}) has corrupt or empty local {CONFIG_IMG_FILENAME} \
             in {} (no valid host replica matching pool GUID); \
             inspect with `ferraid inspect-config` or re-import with `ferraid pool import --force {pool_name}`",
            host_dir.display()
        ))
        .into()),
    }
}

/// Filter `slices` to active (`MemberState::Ok`) config-bearing disk replicas
/// in ascending `DeviceKey` order, optionally warning on slices belonging to
/// stale/ejected non-members.
pub fn active_ok_disk_slices<'a>(
    meta: &ArrayMeta,
    slices: &'a [ProbedConfigSlice],
    warn_stale: bool,
) -> Vec<&'a ProbedConfigSlice> {
    let member_states: BTreeMap<MetaPartUuid, MemberState> = meta
        .members
        .iter()
        .filter_map(|m| m.meta_part_uuid.map(|mpu| (mpu, m.state)))
        .collect();
    let mut active: Vec<&ProbedConfigSlice> = slices
        .iter()
        .filter(|rep| match rep.part_uuid.and_then(|mpu| member_states.get(&mpu)) {
            Some(MemberState::Ok) => true,
            Some(_) => false,
            None => {
                if warn_stale {
                    log::warn!(
                        "{}: carries this pool's config but is not in active config (stale/ejected spare?) — excluding",
                        rep.path.display()
                    );
                }
                false
            }
        })
        .collect();
    active.sort_by_key(|r| r.key);
    active
}

pub(super) fn bind_selected_members(selected: &SelectedPool, meta: &ArrayMeta) -> BindResult {
    let all_cands: Vec<CandidateDevice> = selected
        .disks
        .iter()
        .flat_map(ProbedDisk::to_bind_candidates)
        .collect();
    bind_array_members(meta, &all_cands)
}

/// Shared strictly lockless Phase 1 discovery + consensus + member binding used
/// by both `open_pool_locked` and [`inspect_pool_readonly`].
pub(super) fn phase1_inspect_pool(opts: &OpenPoolOptions) -> Result<Phase1Snapshot> {
    let host_dir = resolve_host_config_dir(opts.host_config_dir.as_deref());

    let selected = select_pool(
        &opts.pool,
        &SelectPoolOptions {
            host_config_dir: Some(host_dir.clone()),
            include_host_configs: true,
            scan: opts.scan.clone(),
        },
    )?;

    let array_guid = selected.array_guid;
    let locality = classify_pool_locality(array_guid, Some(&host_dir));
    check_pool_locality(
        array_guid,
        selected.best_meta.array_name.as_str(),
        locality,
        &host_dir,
        opts.allow_foreign,
        false,
    )?;

    let (meta, seqno) = phase1_lockless_consensus(
        array_guid,
        &selected.disk_config_slices,
        selected.host_config_path.as_deref(),
        opts.allow_missing_disks,
    )?;
    let bind_res = bind_selected_members(&selected, &meta);

    Ok(Phase1Snapshot {
        selected,
        locality,
        host_dir,
        meta,
        seqno,
        bind_res,
    })
}

/// Collect all active (`Ok`, `Clearing`, or `Syncing`) members in `meta` absent
/// from `selected`, checking payload bindings, standard-block-device
/// `/dev/disk/by-partuuid` lookup strictly under [`ConfigPlacement::Host`]
/// (when `scan.includes_sys_block()`), and — when `allow_p2_only` is true —
/// matching on-disk Partition 2 config slices.
pub fn find_missing_active_members_in_selected(
    selected: &SelectedPool,
    meta: &ArrayMeta,
    scan: &crate::disk::probe::ScanConfig,
    allow_p2_only: bool,
) -> Vec<MissingMember> {
    let bind_res = bind_selected_members(selected, meta);
    let allow_leaf = scan.includes_sys_block() && meta.config_placement == ConfigPlacement::Host;
    let present_meta_uuids: BTreeSet<MetaPartUuid> = if allow_p2_only {
        selected
            .disk_config_slices
            .iter()
            .filter_map(|r| r.part_uuid)
            .collect()
    } else {
        BTreeSet::new()
    };

    let mut present_guids = BTreeSet::new();
    for m in &meta.members {
        let bound = bind_res.binding_for(m.part_uuid.as_guid()).is_some();
        let leaf = !bound && allow_leaf && resolve_partition_leaf_for_member(m).is_some();
        let p2 = allow_p2_only
            && m.meta_part_uuid
                .is_some_and(|mpu| present_meta_uuids.contains(&mpu));
        if bound || leaf || p2 {
            present_guids.insert(m.part_uuid.as_guid());
        }
    }
    collect_missing_active_members(meta, &BTreeSet::new(), |g| present_guids.contains(&g))
}

/// Pure lockless lookup of a kernel partition leaf matching `m.part_uuid` under
/// `/dev/disk/by-partuuid`, verifying GPT type compatibility for `m.role()`.
///
/// Only called for [`ConfigPlacement::Host`] pools.
pub(crate) fn resolve_partition_leaf_for_member(
    m: &MemberMeta,
) -> Option<(PathBuf, DeviceKey, u64)> {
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
    Some((canon, key, id.len_bytes))
}

/// Strictly lockless read-only pool inspection (zero `flock`, zero `O_EXCL`,
/// zero host `config.img` creation).
///
/// Mirrors `allow_foreign`, `allow_bind_errors`, standard-block-device
/// partition-leaf lookup strictly under [`ConfigPlacement::Host`] (when
/// `opts.scan.includes_sys_block()`), and P2-only member presence under
/// `allow_missing_payloads`. Member-size (`usable_bytes <= slice_len`/
/// `dev_len`) checks are deferred to Phase 2.
pub fn inspect_pool_readonly(opts: &OpenPoolOptions) -> Result<InspectedPool> {
    let snap = phase1_inspect_pool(opts)?;
    let ok_reps_by_meta: BTreeMap<MetaPartUuid, &ProbedConfigSlice> =
        active_ok_disk_slices(&snap.meta, &snap.selected.disk_config_slices, false)
            .into_iter()
            .filter_map(|r| r.part_uuid.map(|mpu| (mpu, r)))
            .collect();

    if !snap.bind_res.is_ok() && !opts.allow_bind_errors {
        return Err(AssembleError::IdentityBindFailed {
            pool: snap.meta.array_name.to_string(),
            detail: format_bind_errors(&snap.bind_res.errors),
        }
        .into());
    }

    let allow_leaf =
        opts.scan.includes_sys_block() && snap.meta.config_placement == ConfigPlacement::Host;
    let mut present_members = BTreeMap::new();
    let mut present_intent_lens = BTreeMap::new();
    for m in snap
        .meta
        .members_of(MemberRole::Data)
        .chain(snap.meta.members_of(MemberRole::Parity))
    {
        if let Some(binding) = snap.bind_res.binding_for(m.part_uuid.as_guid()) {
            present_members.insert(m.part_uuid.as_guid(), binding.candidate.path.clone());
            if let Some(intent_uuid) = m.intent_part_uuid()
                && let Some(disk) = snap.selected.disks.iter().find(|d| {
                    d.slices
                        .iter()
                        .any(|s| s.part_uuid == Some(m.part_uuid.as_guid()))
                })
                && let Ok(Some(slice)) =
                    resolve_same_disk_intent_slice(&m.label(), intent_uuid, disk)
            {
                present_intent_lens.insert(m.part_uuid.as_guid(), slice.len);
            }
        } else if allow_leaf && let Some((canon, _, _)) = resolve_partition_leaf_for_member(m) {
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
        host_config_dir: snap.host_dir,
        present_members,
        present_intent_lens,
    })
}

/// Reject concurrent config drift between lockless Phase 1 inspection and
/// exclusive Phase 2 consensus (`AssembleError::ConfigDrift`).
pub fn check_phase_drift(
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

/// Phase 1 (strictly lockless RO consensus): open all discovered disk config
/// slices belonging to `array_guid` and the *existing* host `config.img` via
/// [`crate::disk::device::open_inspect_backing`] (zero `flock`, zero `O_EXCL`, NEVER calls
/// `create_or_ensure_config_img`) and run [`ConfigMirror::read_agree`] to
/// determine the active `ArrayMeta` and `seqno`.
///
/// Passing all discovered pool replicas directly to [`ConfigMirror::read_agree`]
/// ensures equal-`seqno` split-brain across diverged active sets is always
/// caught first, while retired/`Failed` disk replicas at older `seqno`s are
/// warned and ignored directly inside `read_agree_tagged`.
///
/// Exported for `ferraid-control`'s `ImportPoolOp::preview()` so foreign-pool
/// dry-runs perform lockless consensus directly over on-disk Partition 2
/// replicas.
pub fn phase1_lockless_consensus(
    array_guid: Guid,
    disk_config_slices: &[ProbedConfigSlice],
    host_config_path: Option<&Path>,
    allow_missing_disks: bool,
) -> Result<(ArrayMeta, u64)> {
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
                if allow_missing_disks {
                    log::warn!("degraded probe: skipping {msg}");
                    continue;
                }
                return Err(AssembleError::InvalidMemberBacking { detail: msg }.into());
            }
        };
        match ro_store.slice_file_dev(
            rep.key,
            &rep.path,
            rep.slice_off,
            rep.slice_len,
            AccessMode::ReadOnly,
            false,
        ) {
            Ok(slice) => ro_inputs.push((slice, ReplicaId::Disk(meta_uuid))),
            Err(e) if allow_missing_disks => {
                log::warn!(
                    "degraded probe: skipping unreadable GPT Partition 2 {}: {e:#}",
                    rep.path.display()
                );
            }
            Err(e) => return Err(e),
        }
    }

    // Phase 1 NEVER creates missing host config.img files — only inspect a file
    // that already exists on disk.
    if let Some(cfg_path) = host_config_path
        && cfg_path.is_file()
    {
        match ro_store.open_host_config(cfg_path, AccessMode::ReadOnly, false) {
            Ok((hdev, _)) => ro_inputs.push((hdev, ReplicaId::Host(0))),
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
