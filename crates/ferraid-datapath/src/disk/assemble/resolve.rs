use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::rc::Rc;

use anyhow::{Context, Result};
use ferraid_core::array::IntentLocation;
use ferraid_core::config_store::{ConfigMirror, ReplicaId};
use ferraid_core::file_dev::FileDev;
use ferraid_core::meta::{
    ArrayMeta, Guid, MemberMeta, MemberRole, MemberState, MetaPartUuid, PayloadPartUuid, PoolGuid,
};

use super::backing_store::{
    BackingStore, SliceCoord, is_kernel_ebusy, is_lock_contention, slice_uring,
};
use super::phase1::{check_phase_drift, phase1_lockless_consensus};
use super::resume::collect_resume_candidates;
#[cfg(test)]
use super::run_phase1_after_hook;
use super::{
    AssembleError, MemberDisk, MirrorReplicaTag, OfflineDisk, OfflinePool, OpenMode,
    OpenPoolOptions, PoolAssembly,
};
use crate::disk::device::{
    AccessMode, DEFAULT_PARTUUID_DIR, DeviceKey, device_key_for, is_block_partition,
};
use crate::disk::fs_atomic::CreatedPathsGuard;
use crate::disk::gpt::{FERRAID_INTENT_TYPE_GUID, FERRAID_META_TYPE_GUID};
use crate::disk::host_config::{
    CONFIG_IMG_FILENAME, create_or_ensure_config_img, effective_intent_dir,
    resolve_host_config_dirs,
};
use crate::disk::identity_bind::{self, CandidateDevice, bind_array_members};
use crate::disk::intent_resolve::{
    ParityDiskAnchor, resolve_from_probed_disks, verify_intent_header_owner,
};
use crate::disk::probe::{ProbeOptions, ProbedConfigSlice, ProbedDisk, ProbedSlice, SliceOrigin};
use crate::disk::select::{
    PoolLocality, PoolSelectError, SelectPoolOptions, classify_pool_locality, select_pool,
};
use crate::io::uring_dev::{UringDev, UringReactor};

struct ResolvedCoords {
    payload: Option<SliceCoord>,
    payload_len: u64,
    meta: Option<SliceCoord>,
    path: PathBuf,
    intent_part: Option<(SliceCoord, IntentLocation)>,
    intent_path: Option<PathBuf>,
}

struct OpenedPool {
    meta: ArrayMeta,
    seqno: u64,
    locality: PoolLocality,
    mirror: ConfigMirror<FileDev, (SliceCoord, MirrorReplicaTag)>,
    host_paths: Vec<PathBuf>,
    present: BTreeMap<Guid, ResolvedCoords>,
    store: BackingStore,
    intent_log_dir: PathBuf,
    disks: Vec<ProbedDisk>,
    /// Declared LAST so `mirror` and `store` drop (closing fds) BEFORE any
    /// armed rollback removes newly created host `config.img` files and dirs.
    host_staging: CreatedPathsGuard,
}

fn format_bind_errors(errors: &[identity_bind::BindError]) -> String {
    errors
        .iter()
        .map(ToString::to_string)
        .collect::<Vec<_>>()
        .join("; ")
}

fn anchor_for_slice(disk: &ProbedDisk, slice: &ProbedSlice) -> ParityDiskAnchor {
    ParityDiskAnchor {
        key: Some(disk.key),
        dev_num: Some(disk.dev_num),
        parent_dev_num: match slice.origin {
            SliceOrigin::GptVirtual => Some(disk.dev_num),
            SliceOrigin::KernelPartitionLeaf => disk.parent_dev_num,
        },
    }
}

type OpenedParityIntent = (Option<(SliceCoord, IntentLocation)>, Option<PathBuf>);

fn open_parity_intent_opt(
    array_guid: Guid,
    m: &MemberMeta,
    anchor: &ParityDiskAnchor,
    disks: &[ProbedDisk],
    access: AccessMode,
    store: &mut BackingStore,
) -> Result<OpenedParityIntent> {
    if m.role() != MemberRole::Parity || m.intent_part_uuid().is_none() {
        return Ok((None, None));
    }
    Ok(
        match open_parity_intent_part(array_guid, m, anchor, disks, access, store)? {
            Some((coord, loc, p)) => (Some((coord, loc)), Some(p)),
            None => (None, None),
        },
    )
}

fn try_open_partition_leaf_for_member(
    m: &MemberMeta,
    payload_access: AccessMode,
    store: &mut BackingStore,
) -> Result<Option<ResolvedCoords>> {
    let by_pu_path = Path::new(DEFAULT_PARTUUID_DIR).join(m.part_uuid.to_string());
    let Ok(canon) = std::fs::canonicalize(&by_pu_path) else {
        return Ok(None);
    };
    if !is_block_partition(&canon) {
        return Ok(None);
    }
    let Ok(md) = std::fs::metadata(&canon) else {
        return Ok(None);
    };
    let Some((key, dev_num, true)) = device_key_for(&md) else {
        return Ok(None);
    };
    let Ok(id) =
        crate::disk::device::verified_kernel_partition(dev_num, None, Some(m.part_uuid.into()))
    else {
        return Ok(None);
    };
    if identity_bind::is_disallowed_gpt_type_for_role(m.role(), &id.gpt_type_guid) {
        return Ok(None);
    }
    let (_, dev_len) = store.open_file_dev(key, &canon, payload_access, true)?;
    store.verify_claimed_slice(key, &canon, m.part_uuid.into(), 0, dev_len, None, true)?;
    let usable = m.usable_bytes;
    if usable > dev_len {
        return Err(AssembleError::InvalidMemberBacking {
            detail: format!(
                "member '{}' ({}) partition leaf {} too small: need {usable} B, partition has {dev_len} B",
                m.label(),
                m.part_uuid,
                canon.display()
            ),
        }
        .into());
    }
    if m.intent_part_uuid().is_some() {
        return Err(AssembleError::InvalidMemberBacking {
            detail: format!(
                "member '{}' ({}) is a kernel partition leaf ({}) and cannot use a dedicated GPT intent partition; use external host intent logs",
                m.label(),
                m.part_uuid,
                canon.display()
            ),
        }
        .into());
    }
    Ok(Some(ResolvedCoords {
        payload: Some(SliceCoord {
            key,
            off: 0,
            len: usable,
        }),
        payload_len: usable,
        meta: None,
        path: canon,
        intent_part: None,
        intent_path: None,
    }))
}

fn open_parity_intent_part(
    array_guid: Guid,
    m: &MemberMeta,
    owner: &ParityDiskAnchor,
    disks: &[ProbedDisk],
    access: AccessMode,
    store: &mut BackingStore,
) -> Result<Option<(SliceCoord, IntentLocation, PathBuf)>> {
    let Some(intent_uuid) = m.intent_part_uuid() else {
        return Ok(None);
    };
    let label = m.label();
    let Some(resolved) = resolve_from_probed_disks(&label, intent_uuid, owner, disks)? else {
        log::warn!(
            "parity member '{label}' ({}) dedicated intent partition {intent_uuid} not found",
            m.part_uuid
        );
        return Ok(None);
    };

    let (_, dev_len) = store.open_file_dev(resolved.key, &resolved.path, access, true)?;
    let slice_len = resolved.slice_len.unwrap_or(dev_len);
    store.verify_claimed_slice(
        resolved.key,
        &resolved.path,
        intent_uuid.into(),
        resolved.slice_off,
        slice_len,
        Some(FERRAID_INTENT_TYPE_GUID),
        resolved.slice_len.is_none(),
    )?;
    if let Some(backing) = store.exclusive.get(&resolved.key) {
        verify_intent_header_owner(
            backing.as_file(),
            u64::from(backing.logical_bs()),
            resolved.slice_off,
            slice_len,
            array_guid,
            m.part_uuid,
            &label,
        )?;
    }

    Ok(Some((
        SliceCoord {
            key: resolved.key,
            off: resolved.slice_off,
            len: slice_len,
        },
        resolved.location,
        resolved.path,
    )))
}

fn find_slice_for_candidate<'a>(
    disks: &'a [ProbedDisk],
    cand: &CandidateDevice,
) -> Option<(&'a ProbedDisk, &'a ProbedSlice)> {
    for disk in disks {
        for slice in &disk.slices {
            if slice.path == cand.path
                && slice.part_uuid == cand.part_uuid
                && slice.slice_len == cand.dev_len_bytes
            {
                return Some((disk, slice));
            }
        }
    }
    None
}

fn open_pool_locked(
    devices: &[PathBuf],
    opts: &OpenPoolOptions,
    mode: OpenMode,
) -> Result<OpenedPool> {
    let read_only = mode.read_only(opts.read_only);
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

    // ---- Phase 1: strictly lockless RO read_agree (zero locks, zero host file creation) ----
    let (p1_meta, p1_seqno) = phase1_lockless_consensus(
        array_guid,
        &selected.best_page,
        &selected.disk_config_slices,
        &selected.host_config_paths,
        opts.allow_degraded,
    )?;

    #[cfg(test)]
    run_phase1_after_hook();

    // ---- Phase 2: claim ONLY active replicas, active members, and active intents ----
    let all_member_meta_uuids: BTreeSet<MetaPartUuid> = p1_meta
        .members
        .iter()
        .filter_map(|m| m.meta_part_uuid)
        .collect();
    let ok_member_meta_uuids: BTreeSet<MetaPartUuid> = p1_meta
        .members
        .iter()
        .filter(|m| m.state == MemberState::Ok)
        .filter_map(|m| m.meta_part_uuid)
        .collect();

    let mut active_disk_reps: Vec<&ProbedConfigSlice> = Vec::new();
    for rep in &selected.disk_config_slices {
        match rep.part_uuid {
            Some(mpu) if ok_member_meta_uuids.contains(&mpu) => active_disk_reps.push(rep),
            Some(mpu) if all_member_meta_uuids.contains(&mpu) => {
                // Registered Failed member's P2: excluded from active ConfigMirror.
            }
            _ => {
                log::warn!(
                    "{}: carries this pool's config but is not in active config (stale/ejected spare?) — excluding",
                    rep.path.display()
                );
            }
        }
    }

    let all_cands: Vec<CandidateDevice> = selected
        .disks
        .iter()
        .flat_map(ProbedDisk::to_bind_candidates)
        .collect();
    let bind_res = bind_array_members(&p1_meta, &all_cands);

    // Compute `rw_keys` only on offline read-write opens (daemon & RO boots never consult it).
    let mut rw_keys: BTreeSet<DeviceKey> = BTreeSet::new();
    if mode == OpenMode::Offline && !read_only {
        rw_keys.extend(active_disk_reps.iter().map(|r| r.key));
        for m in p1_meta.members_of(MemberRole::Parity) {
            let Some(intent_uuid) = m.intent_part_uuid() else {
                continue;
            };
            let anchor = if let Some(binding) = bind_res.binding_for(m.part_uuid.as_guid())
                && let Some((disk, slice)) =
                    find_slice_for_candidate(&selected.disks, &binding.candidate)
            {
                anchor_for_slice(disk, slice)
            } else {
                ParityDiskAnchor::default()
            };
            if let Ok(Some(resolved)) =
                resolve_from_probed_disks(&m.label(), intent_uuid, &anchor, &selected.disks)
            {
                rw_keys.insert(resolved.key);
            }
        }
        // Explicit offline RW opt-in (e.g. `remove --wipe-metadata` on `!has_config` targets).
        if let Some(ref spec) = opts.rw_member_spec
            && let Ok(target) = p1_meta.resolve_member_spec(spec)
        {
            if let Some(binding) = bind_res.binding_for(target.part_uuid.as_guid())
                && let Some((disk, _)) =
                    find_slice_for_candidate(&selected.disks, &binding.candidate)
            {
                rw_keys.insert(disk.key);
            }
            if let Some(mpu) = target.meta_part_uuid
                && let Some(rep) = selected
                    .disk_config_slices
                    .iter()
                    .find(|r| r.part_uuid == Some(mpu))
            {
                rw_keys.insert(rep.key);
            }
        }
    }

    let rep_access = if read_only {
        AccessMode::ReadOnly
    } else {
        AccessMode::ReadWrite
    };
    // Declared BEFORE `store` / `mirror_inputs` so any Phase-2 failure closes
    // open handles first and then rolls back newly created `config.img` files
    // and ancestor directories without ever unlinking pre-existing files.
    let mut host_staging = CreatedPathsGuard::new();
    let mut store = BackingStore::new();
    let mut mirror_inputs: Vec<(FileDev, ReplicaId, (SliceCoord, Option<PathBuf>))> = Vec::new();
    let mut opened_disk_reps: Vec<ProbedConfigSlice> = Vec::new();

    for rep in &active_disk_reps {
        let Some(meta_uuid) = rep.part_uuid else {
            continue;
        };
        if selected
            .disks
            .iter()
            .any(|d| d.key == rep.key && d.is_partition)
        {
            return Err(AssembleError::InvalidMemberBacking {
                detail: format!(
                    "standalone metadata partition leaf {} is unsupported; use whole disks or --config-placement host",
                    rep.path.display()
                ),
            }
            .into());
        }
        match store.slice_file_dev(
            rep.key,
            &rep.path,
            rep.slice_off,
            rep.slice_len,
            rep_access,
            true,
        ) {
            Ok(slice) => {
                store.verify_claimed_slice(
                    rep.key,
                    &rep.path,
                    meta_uuid.into(),
                    rep.slice_off,
                    rep.slice_len,
                    Some(FERRAID_META_TYPE_GUID),
                    rep.is_whole_container(),
                )?;
                mirror_inputs.push((
                    slice,
                    ReplicaId::Disk(meta_uuid),
                    (
                        SliceCoord {
                            key: rep.key,
                            off: rep.slice_off,
                            len: rep.slice_len,
                        },
                        None,
                    ),
                ));
                opened_disk_reps.push((*rep).clone());
            }
            Err(e) if opts.allow_degraded && !is_lock_contention(&e) => {
                log::warn!(
                    "degraded probe: skipping unreadable GPT Partition 2 {}: {e:#}",
                    rep.path.display()
                );
            }
            Err(e) => return Err(e),
        }
    }

    // Symmetric equal-directory handling: create/ensure missing host config.img
    // files ONLY in Phase 2 (never in Phase 1). Warn/continue on non-contention
    // errors across ANY host config directory; propagate lock contention.
    let mut host_paths: Vec<PathBuf> = Vec::new();
    let mut seen_host_keys: BTreeSet<DeviceKey> = BTreeSet::new();
    let host_exclusive = mode.always_exclusive() || !read_only;
    for (dir_ordinal, cfg_path) in selected.host_config_paths.iter().enumerate() {
        let mut entry_staging = CreatedPathsGuard::new();
        if !read_only {
            match create_or_ensure_config_img(cfg_path) {
                Ok(res) => entry_staging.record(cfg_path, res),
                Err(e) => {
                    log::warn!(
                        "ignoring inaccessible host config dir entry {}: {e:#}",
                        cfg_path.display()
                    );
                    continue;
                }
            }
        } else if !cfg_path.is_file() {
            continue;
        }
        let canon = match std::fs::canonicalize(cfg_path) {
            Ok(c) => c,
            Err(e) => {
                log::warn!(
                    "ignoring unresolvable host config {}: {e}",
                    cfg_path.display()
                );
                continue;
            }
        };
        let md = match std::fs::metadata(&canon) {
            Ok(m) => m,
            Err(e) => {
                log::warn!("ignoring unstatable host config {}: {e}", canon.display());
                continue;
            }
        };
        let Some((key, _, _)) = device_key_for(&md) else {
            continue;
        };
        if !seen_host_keys.insert(key) {
            log::warn!(
                "ignoring duplicate host config alias {} (same backing device as earlier dir)",
                cfg_path.display()
            );
            continue;
        }
        match store.open_file_dev(key, &canon, rep_access, host_exclusive) {
            Ok((hdev, len)) => {
                host_staging.absorb(entry_staging);
                mirror_inputs.push((
                    hdev,
                    ReplicaId::Host(dir_ordinal),
                    (SliceCoord { key, off: 0, len }, Some(cfg_path.clone())),
                ));
                host_paths.push(cfg_path.clone());
            }
            Err(e) if is_lock_contention(&e) => return Err(e),
            Err(e) => {
                log::warn!(
                    "ignoring unreadable host config {}: {e:#}",
                    cfg_path.display()
                );
            }
        }
    }

    if mirror_inputs.is_empty() {
        return Err(AssembleError::NoConfigReplicas {
            detail: format!("no readable active config replicas found for pool {array_guid}"),
        }
        .into());
    }

    let expected_pool_guid = PoolGuid::try_from(array_guid)?;
    let mirror = smol::block_on(ConfigMirror::read_agree_tagged(
        mirror_inputs,
        Some(&expected_pool_guid),
    ))
    .map_err(|source| AssembleError::CorruptConfig {
        pool_guid: array_guid,
        op: "assemble config",
        source,
    })?;
    let meta = mirror.current();
    check_phase_drift(p1_seqno, &p1_meta, mirror.seqno(), &meta)?;

    if !bind_res.is_ok() && !opts.allow_bind_errors {
        return Err(AssembleError::IdentityBindFailed {
            pool: meta.array_name.to_string(),
            detail: format_bind_errors(&bind_res.errors),
        }
        .into());
    }

    let by_meta_uuid: BTreeMap<MetaPartUuid, &ProbedConfigSlice> = opened_disk_reps
        .iter()
        .filter_map(|r| r.part_uuid.map(|pu| (pu, r)))
        .collect();
    let all_disk_reps_by_meta: BTreeMap<MetaPartUuid, &ProbedConfigSlice> = selected
        .disk_config_slices
        .iter()
        .filter_map(|r| r.part_uuid.map(|pu| (pu, r)))
        .collect();

    let payload_access_for = |key: DeviceKey| -> AccessMode {
        match mode {
            OpenMode::Daemon { read_only: ro } => {
                if ro {
                    AccessMode::ReadOnly
                } else {
                    AccessMode::ReadWrite
                }
            }
            OpenMode::Offline => {
                if !read_only && rw_keys.contains(&key) {
                    AccessMode::ReadWrite
                } else {
                    AccessMode::ReadOnly
                }
            }
        }
    };

    let rw_target_part_uuid = (mode == OpenMode::Offline && !read_only)
        .then(|| {
            opts.rw_member_spec
                .as_deref()
                .and_then(|s| meta.resolve_member_spec(s).ok())
                .map(|t| t.part_uuid)
        })
        .flatten();

    let mut present: BTreeMap<Guid, ResolvedCoords> = BTreeMap::new();
    for m in meta
        .members_of(MemberRole::Data)
        .chain(meta.members_of(MemberRole::Parity))
    {
        let opened_rep = m
            .meta_part_uuid
            .and_then(|mpu| by_meta_uuid.get(&mpu).copied());
        let any_rep = m
            .meta_part_uuid
            .and_then(|mpu| all_disk_reps_by_meta.get(&mpu).copied());
        let meta_coord = opened_rep.map(|r| SliceCoord {
            key: r.key,
            off: r.slice_off,
            len: r.slice_len,
        });

        if let Some(binding) = bind_res.binding_for(m.part_uuid.as_guid()) {
            let (disk, slice) = find_slice_for_candidate(&selected.disks, &binding.candidate)
                .ok_or_else(|| {
                    anyhow::anyhow!(
                        "bound device {} for member '{}' missing from probed slice list",
                        binding.candidate.path.display(),
                        m.label()
                    )
                })?;
            let p_access = payload_access_for(disk.key);
            match store.open_file_dev(disk.key, &slice.path, p_access, true) {
                Ok(_) => {
                    store.verify_claimed_slice(
                        disk.key,
                        &slice.path,
                        m.part_uuid.into(),
                        slice.slice_off,
                        slice.slice_len,
                        None,
                        slice.origin == SliceOrigin::KernelPartitionLeaf,
                    )?;
                }
                Err(e) if !m.has_config() && is_kernel_ebusy(&e) => {
                    if let Some(rc) = try_open_partition_leaf_for_member(m, p_access, &mut store)? {
                        present.insert(m.part_uuid.as_guid(), rc);
                        continue;
                    }
                    return Err(e);
                }
                Err(e) => return Err(e),
            }

            let anchor = anchor_for_slice(disk, slice);
            let (intent_part, intent_path) = open_parity_intent_opt(
                array_guid,
                m,
                &anchor,
                &selected.disks,
                rep_access,
                &mut store,
            )?;

            let usable = m.usable_bytes;
            if usable > slice.slice_len {
                return Err(AssembleError::InvalidMemberBacking {
                    detail: format!(
                        "member '{}' ({}) backing {} too small: need {usable} B, slice has {} B",
                        m.label(),
                        m.part_uuid,
                        slice.path.display(),
                        slice.slice_len
                    ),
                }
                .into());
            }
            let meta_coord = meta_coord.or_else(|| {
                any_rep.and_then(|r| {
                    (r.key == disk.key).then_some(SliceCoord {
                        key: r.key,
                        off: r.slice_off,
                        len: r.slice_len,
                    })
                })
            });
            present.insert(
                m.part_uuid.as_guid(),
                ResolvedCoords {
                    payload: Some(SliceCoord {
                        key: disk.key,
                        off: slice.slice_off,
                        len: usable,
                    }),
                    payload_len: usable,
                    meta: meta_coord,
                    path: slice.path.clone(),
                    intent_part,
                    intent_path,
                },
            );
        } else if auto_scanned
            && !m.has_config()
            && let Some(rc) = try_open_partition_leaf_for_member(
                m,
                if mode == OpenMode::Offline {
                    if rw_target_part_uuid == Some(m.part_uuid) {
                        AccessMode::ReadWrite
                    } else {
                        AccessMode::ReadOnly
                    }
                } else {
                    rep_access
                },
                &mut store,
            )?
        {
            present.insert(m.part_uuid.as_guid(), rc);
        } else if opts.allow_missing_payloads
            && let Some(r) = opened_rep
        {
            let rep_parent = if r.is_whole_container() {
                None
            } else {
                selected
                    .disks
                    .iter()
                    .find(|d| d.key == r.key)
                    .map(|d| d.dev_num)
            };
            let anchor = ParityDiskAnchor {
                key: Some(r.key),
                dev_num: None,
                parent_dev_num: rep_parent,
            };
            let (intent_part, intent_path) = open_parity_intent_opt(
                array_guid,
                m,
                &anchor,
                &selected.disks,
                rep_access,
                &mut store,
            )?;
            present.insert(
                m.part_uuid.as_guid(),
                ResolvedCoords {
                    payload: None,
                    payload_len: m.usable_bytes,
                    meta: meta_coord,
                    path: r.path.clone(),
                    intent_part,
                    intent_path,
                },
            );
        }
    }

    // Narrow ConfigMirror to active `MemberState::Ok && has_config` disk P2
    // replicas + all host `config.img` replicas, re-tagging disk replicas with
    // their owning `PayloadPartUuid`.
    let active_meta_uuids: BTreeMap<MetaPartUuid, PayloadPartUuid> = meta
        .members
        .iter()
        .filter_map(|m| {
            let mpu = m.meta_part_uuid?;
            (m.state == MemberState::Ok && present.contains_key(&m.part_uuid.as_guid()))
                .then_some((mpu, m.part_uuid))
        })
        .collect();
    let mirror = mirror.filter_map_tags(|id, (coord, host_path)| match id {
        ReplicaId::Disk(mpu) => active_meta_uuids
            .get(&mpu)
            .copied()
            .map(|member_pu| (coord, MirrorReplicaTag::Disk(member_pu))),
        ReplicaId::Host(_) => Some((
            coord,
            MirrorReplicaTag::Host(host_path.expect("host replica carries path")),
        )),
    });
    if mirror.total_replicas() == 0 {
        return Err(AssembleError::NoConfigReplicas {
            detail: format!(
                "no active config replicas remain for pool '{}'",
                meta.array_name
            ),
        }
        .into());
    }

    let seqno = mirror.seqno();
    let intent_log_dir = effective_intent_dir(opts.intent_log_dir.as_deref(), &host_dirs);

    Ok(OpenedPool {
        meta,
        seqno,
        locality,
        mirror,
        host_paths,
        present,
        store,
        intent_log_dir,
        disks: selected.disks,
        host_staging,
    })
}

/// Open a pool offline for direct root administration, rolling config forward
/// unless `opts.read_only` is true.
pub fn open_offline_pool(devices: &[PathBuf], opts: &OpenPoolOptions) -> Result<OfflinePool> {
    let mut opened = open_pool_locked(devices, opts, OpenMode::Offline)?;
    let slice_opt = |coord: Option<SliceCoord>, store: &BackingStore| -> Result<Option<FileDev>> {
        let Some(c) = coord else {
            return Ok(None);
        };
        let base = store
            .exclusive
            .get(&c.key)
            .ok_or_else(|| anyhow::anyhow!("missing exclusive FileDev for key {}", c.key))?
            .clone_file_dev()?;
        Ok(Some(base.slice(c.off, c.len).map_err(|e| {
            anyhow::anyhow!(
                "file slice [{}..{}): {e}",
                c.off,
                c.off.saturating_add(c.len)
            )
        })?))
    };

    let mut disks: BTreeMap<Guid, OfflineDisk> = BTreeMap::new();
    for m in opened
        .meta
        .members_of(MemberRole::Data)
        .chain(opened.meta.members_of(MemberRole::Parity))
    {
        let Some(rc) = opened.present.remove(&m.part_uuid.as_guid()) else {
            continue;
        };
        let payload_key = rc.payload.map(|c| c.key);
        let meta_key = rc.meta.map(|c| c.key);
        let intent_key = rc.intent_part.map(|(c, _)| c.key);
        let dev = slice_opt(rc.payload, &opened.store)?;
        let meta_dev = slice_opt(rc.meta, &opened.store)?;
        let intent_part = match rc.intent_part {
            Some((coord, loc)) => {
                let d = slice_opt(Some(coord), &opened.store)?.expect("coord was Some");
                Some((d, loc))
            }
            None => None,
        };
        disks.insert(
            m.part_uuid.as_guid(),
            OfflineDisk {
                member: m.clone(),
                path: rc.path,
                dev,
                meta_dev,
                intent_part,
                payload_len: rc.payload_len,
                payload_key,
                meta_key,
                intent_key,
                intent_path: rc.intent_path,
            },
        );
    }

    let mirror = if opts.read_only {
        opened.mirror.filter_map_tags(|_, (_, tag)| Some(tag))
    } else {
        let mut m = opened.mirror.filter_map_tags(|_, (_, tag)| Some(tag));
        smol::block_on(m.roll_forward()).map_err(|source| AssembleError::CorruptConfig {
            pool_guid: opened.meta.array_guid.as_guid(),
            op: "roll forward config",
            source,
        })?;
        m
    };

    opened.host_staging.disarm();
    Ok(OfflinePool {
        meta: opened.meta,
        seqno: opened.seqno,
        locality: opened.locality,
        mirror,
        host_paths: opened.host_paths,
        disks,
        intent_log_dir: opened.intent_log_dir,
        locks: opened.store.exclusive,
    })
}

/// Assemble a pool for the live daemon coordinator on `reactor`.
///
/// Defers `ConfigMirror::roll_forward` so `coordinator::boot` can run
/// `roll_forward_reporting_failed` on the reactor thread and drop unreachable
/// host replicas when survivors remain.
pub fn assemble_for_daemon(
    devices: &[PathBuf],
    opts: &OpenPoolOptions,
    reactor: &Rc<UringReactor>,
) -> Result<PoolAssembly<UringDev>> {
    let mut opened = open_pool_locked(
        devices,
        opts,
        OpenMode::Daemon {
            read_only: opts.read_only,
        },
    )?;

    // Upgrade every held ExclusiveBacking token directly to UringDev (zero double-open),
    // recording every claimed backing key (active payloads, metas, intents, hosts)
    // for `ClaimedDeviceSet`.
    let claimed_keys: Vec<DeviceKey> = opened.store.exclusive.keys().copied().collect();
    let mut uring_devs: BTreeMap<DeviceKey, UringDev> = BTreeMap::new();
    for (key, backing) in opened.store.exclusive {
        uring_devs.insert(key, UringDev::from_exclusive(backing, (**reactor).clone()));
    }

    // Transform ConfigMirror<FileDev, (SliceCoord, MirrorReplicaTag)> ->
    // ConfigMirror<UringDev, MirrorReplicaTag> preserving cached A/B state.
    let mirror =
        opened
            .mirror
            .try_map_replicas::<_, _, anyhow::Error, _>(|_fdev, _id, (coord, tag)| {
                Ok((slice_uring(&uring_devs, coord)?, tag))
            })?;

    let build_present_member =
        |m: &MemberMeta, rc: ResolvedCoords| -> Result<MemberDisk<UringDev>> {
            let dev = rc
                .payload
                .map(|c| slice_uring(&uring_devs, c))
                .transpose()?;
            let meta_dev = rc.meta.map(|c| slice_uring(&uring_devs, c)).transpose()?;
            let intent_part = match rc.intent_part {
                Some((c, loc)) => Some((slice_uring(&uring_devs, c)?, loc)),
                None => None,
            };
            Ok(MemberDisk {
                member: m.clone(),
                dev,
                payload_len: rc.payload_len,
                meta_dev,
                path: rc.path,
                intent_part,
                absent_ok: false,
            })
        };

    let absent_member = |m: &MemberMeta, payload_len: u64, absent_ok: bool| MemberDisk {
        member: m.clone(),
        dev: None,
        payload_len,
        meta_dev: None,
        path: PathBuf::new(),
        intent_part: None,
        absent_ok,
    };

    let mut data: Vec<MemberDisk<UringDev>> = Vec::new();
    for m in opened.meta.members_of(MemberRole::Data) {
        match (m.state, opened.present.remove(&m.part_uuid.as_guid())) {
            (MemberState::Ok, Some(rc)) => data.push(build_present_member(m, rc)?),
            (MemberState::Failed, Some(rc)) if opts.allow_degraded => {
                log::warn!(
                    "data member {} ({}) is marked failed; attaching it held failed \
                     (reads reconstruct via parity) — `replace`/`reattach` it to restore redundancy",
                    m.label(),
                    m.part_uuid
                );
                data.push(build_present_member(m, rc)?);
            }
            (_, None) if opts.allow_degraded => {
                log::warn!(
                    "data member {} ({}) is absent; keeping slot absent held failed",
                    m.label(),
                    m.part_uuid
                );
                data.push(absent_member(m, m.usable_bytes, m.state == MemberState::Ok));
            }
            (MemberState::Failed, _) => {
                return Err(AssembleError::DegradedRequiresFlag {
                    role: "data",
                    label: m.label(),
                    part_uuid: m.part_uuid,
                    reason: "marked failed",
                }
                .into());
            }
            (MemberState::Ok, None) => {
                return Err(AssembleError::DegradedRequiresFlag {
                    role: "data",
                    label: m.label(),
                    part_uuid: m.part_uuid,
                    reason: "missing",
                }
                .into());
            }
        }
    }

    let layout = opened.meta.to_layout().context("config geometry")?;
    let io_align = u64::from(opened.meta.io_align);
    let parity_cover =
        layout.required_parity_len_aligned(data.iter().map(|d| d.payload_len), io_align);

    let mut parity: Vec<MemberDisk<UringDev>> = Vec::new();
    for m in opened.meta.members_of(MemberRole::Parity) {
        match (m.state, opened.present.remove(&m.part_uuid.as_guid())) {
            (MemberState::Ok, Some(rc)) | (MemberState::Failed, Some(rc)) => {
                if m.state == MemberState::Failed {
                    log::warn!(
                        "parity member {} ({}) is marked failed; attaching it held failed until replaced",
                        m.label(),
                        m.part_uuid
                    );
                }
                parity.push(build_present_member(m, rc)?);
            }
            (MemberState::Failed, None) => {
                log::warn!(
                    "parity member {} ({}) is failed and absent; keeping slot absent",
                    m.label(),
                    m.part_uuid
                );
                parity.push(absent_member(m, parity_cover.max(m.usable_bytes), false));
            }
            (MemberState::Ok, None) if opts.allow_degraded => {
                log::warn!(
                    "parity member {} ({}) is absent; keeping slot absent held failed",
                    m.label(),
                    m.part_uuid
                );
                parity.push(absent_member(m, parity_cover.max(m.usable_bytes), true));
            }
            (MemberState::Ok, None) => {
                return Err(AssembleError::DegradedRequiresFlag {
                    role: "parity",
                    label: m.label(),
                    part_uuid: m.part_uuid,
                    reason: "missing",
                }
                .into());
            }
        }
    }

    let resume_candidates = if !opts.read_only {
        collect_resume_candidates(&claimed_keys, &data, &parity, &opened.disks)
    } else {
        Vec::new()
    };

    opened.host_staging.disarm();
    Ok(PoolAssembly {
        meta: opened.meta,
        seqno: opened.seqno,
        locality: opened.locality,
        data,
        parity,
        mirror,
        host_paths: opened.host_paths,
        intent_log_dir: opened.intent_log_dir,
        resume_candidates,
    })
}
