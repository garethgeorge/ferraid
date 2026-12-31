use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::rc::Rc;

use anyhow::{Context, Result};
use ferraid_core::array::IntentLocation;
use ferraid_core::config_store::{ConfigMirror, ReplicaId};
use ferraid_core::file_dev::FileDev;
use ferraid_core::meta::{
    ArrayMeta, ConfigPlacement, Guid, MemberMeta, MemberRole, MemberState, MetaPartUuid,
    PayloadPartUuid, PoolGuid,
};

use super::backing_store::{
    BackingStore, ClaimSession, SliceCoord, is_device_drift, is_kernel_ebusy, is_lock_contention,
    slice_uring,
};
use super::phase1::{
    Phase1Snapshot, active_ok_disk_slices, check_phase_drift, format_bind_errors,
    phase1_inspect_pool, resolve_partition_leaf_for_member,
};
use super::resume::collect_resume_candidates;
#[cfg(test)]
use super::run_phase1_after_hook;
use super::{
    AssembleError, MemberDisk, MirrorReplicaTag, OfflineDisk, OfflinePool, OpenMode,
    OpenPoolOptions, PoolAssembly, require_active_members_present,
};
use crate::disk::device::{AccessMode, DeviceKey};
use crate::disk::gpt::{FERRAID_INTENT_TYPE_GUID, FERRAID_META_TYPE_GUID};
use crate::disk::host_config::effective_intent_dir;
use crate::disk::identity_bind::CandidateDevice;
use crate::disk::intent_resolve::{resolve_same_disk_intent_slice, verify_intent_header_owner};
use crate::disk::probe::{ProbedConfigSlice, ProbedDisk, ProbedSlice};
use crate::disk::select::PoolLocality;
use crate::io::uring_dev::{UringDev, UringReactor};

struct ResolvedCoords {
    payload: Option<SliceCoord>,
    payload_len: u64,
    meta: Option<SliceCoord>,
    path: PathBuf,
    intent_part: Option<(SliceCoord, IntentLocation)>,
    intent_path: Option<PathBuf>,
}

type SlicedMemberDevs<D> = (Option<D>, Option<D>, Option<(D, IntentLocation)>);

impl ResolvedCoords {
    fn slice_with<D>(
        &self,
        mut f: impl FnMut(SliceCoord) -> Result<D>,
    ) -> Result<SlicedMemberDevs<D>> {
        let dev = self.payload.map(&mut f).transpose()?;
        let meta_dev = self.meta.map(&mut f).transpose()?;
        let intent_part = self
            .intent_part
            .map(|(c, loc)| Ok::<_, anyhow::Error>((f(c)?, loc)))
            .transpose()?;
        Ok((dev, meta_dev, intent_part))
    }
}

struct OpenedPool<L> {
    meta: ArrayMeta,
    seqno: u64,
    locality: PoolLocality,
    mirror: ConfigMirror<FileDev, (SliceCoord, MirrorReplicaTag)>,
    host_dir: PathBuf,
    host_path: Option<PathBuf>,
    present: BTreeMap<Guid, ResolvedCoords>,
    intent_log_dir: PathBuf,
    disks: Vec<ProbedDisk>,
    /// Declared LAST so `mirror` closes cloned `FileDev` handles BEFORE
    /// `session` drops `store` -> `host_staging` -> `pool_lock`.
    session: ClaimSession<L>,
}

type OpenedParityIntent = (Option<(SliceCoord, IntentLocation)>, Option<PathBuf>);

fn finish_claimed_partition_leaf(
    m: &MemberMeta,
    canon: PathBuf,
    key: DeviceKey,
    expected_len: u64,
    store: &mut BackingStore,
) -> Result<ResolvedCoords> {
    store.verify_claimed_slice(key, &canon, m.part_uuid.into(), 0, expected_len, None, true)?;
    let dev_len = store
        .exclusive
        .get(&key)
        .expect("partition leaf pre-claimed exclusively")
        .len_bytes();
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
                "member '{}' ({}) is a kernel partition leaf ({}) and cannot use a dedicated GPT intent partition; use host intent logs",
                m.label(),
                m.part_uuid,
                canon.display()
            ),
        }
        .into());
    }
    Ok(ResolvedCoords {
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
    })
}

fn open_parity_intent_on_same_disk(
    array_guid: Guid,
    m: &MemberMeta,
    parity_disk: &ProbedDisk,
    access: AccessMode,
    store: &mut BackingStore,
) -> Result<OpenedParityIntent> {
    let Some(intent_uuid) = m.intent_part_uuid() else {
        return Ok((None, None));
    };
    let label = m.label();
    let Some(resolved) = resolve_same_disk_intent_slice(&label, intent_uuid, parity_disk)? else {
        if m.state == MemberState::Failed {
            log::warn!(
                "failed parity member '{label}' ({}) dedicated intent partition {intent_uuid} not found on {}",
                m.part_uuid,
                parity_disk.path.display()
            );
            return Ok((None, None));
        }
        return Err(AssembleError::InvalidMemberBacking {
            detail: format!(
                "parity member '{label}' ({}) dedicated intent partition {intent_uuid} was not found \
                 on parity disk {} — dedicated intent partitions must reside on the same physical disk \
                 as the parity member",
                m.part_uuid,
                parity_disk.path.display()
            ),
        }
        .into());
    };

    // Shares the parity disk's already-claimed ExclusiveBacking handle.
    let _ = store.open_file_dev(parity_disk.key, &parity_disk.path, access, true)?;
    store.verify_claimed_slice(
        parity_disk.key,
        &parity_disk.path,
        intent_uuid.into(),
        resolved.off,
        resolved.len,
        Some(FERRAID_INTENT_TYPE_GUID),
        false,
    )?;
    if let Some(backing) = store.exclusive.get(&parity_disk.key) {
        verify_intent_header_owner(
            backing.as_file(),
            u64::from(backing.logical_bs()),
            resolved.off,
            resolved.len,
            array_guid,
            m.part_uuid,
            &label,
        )?;
    }

    Ok((
        Some((
            SliceCoord {
                key: parity_disk.key,
                off: resolved.off,
                len: resolved.len,
            },
            IntentLocation::OnDisk,
        )),
        Some(parity_disk.path.clone()),
    ))
}

fn find_slice_for_candidate<'a>(
    disks: &'a [ProbedDisk],
    cand: &CandidateDevice,
) -> Option<(&'a ProbedDisk, &'a ProbedSlice)> {
    disks.iter().find_map(|disk| {
        disk.slices
            .iter()
            .find(|s| {
                s.path == cand.path
                    && s.part_uuid == cand.part_uuid
                    && s.slice_len == cand.dev_len_bytes
            })
            .map(|s| (disk, s))
    })
}

fn open_pool_locked<L>(
    opts: &OpenPoolOptions,
    mode: OpenMode,
    acquire_lock: impl FnOnce(Guid) -> Result<L>,
) -> Result<OpenedPool<L>> {
    let read_only = mode.read_only(opts.read_only);
    let include_sys_block = opts.scan.includes_sys_block();

    // ---- Phase 1: strictly lockless RO read_agree (zero locks, zero host file creation) ----
    let Phase1Snapshot {
        selected,
        locality,
        host_dir,
        meta: p1_meta,
        seqno: p1_seqno,
        bind_res,
    } = phase1_inspect_pool(opts)?;
    let array_guid = selected.array_guid;

    // Global lock order: lockless Phase 1 -> PoolLockGuard by GUID -> ExclusiveBacking -> Phase 2 verification.
    // Declared FIRST so every derived handle drops before `session` drops
    // `store` -> `host_staging` -> `pool_lock`.
    let mut session = ClaimSession::new(acquire_lock(array_guid)?);

    #[cfg(test)]
    run_phase1_after_hook();

    // ---- Phase 2: claim ONLY active replicas, active members, and active intents ----
    let active_disk_reps = active_ok_disk_slices(&p1_meta, &selected.disk_config_slices, true);

    // Compute `rw_keys` only on offline read-write opens (daemon & RO boots never consult it).
    let mut rw_keys: BTreeSet<DeviceKey> = BTreeSet::new();
    let rw_target = (mode == OpenMode::Offline && !read_only)
        .then(|| {
            opts.rw_member_spec
                .as_deref()
                .and_then(|s| p1_meta.resolve_member_spec(s).ok())
        })
        .flatten();
    let bound_disk_key = |pu: PayloadPartUuid| {
        bind_res
            .binding_for(pu.as_guid())
            .and_then(|b| find_slice_for_candidate(&selected.disks, &b.candidate))
            .map(|(d, _)| d.key)
    };
    if mode == OpenMode::Offline && !read_only {
        rw_keys.extend(active_disk_reps.iter().map(|r| r.key));
        // Active parity members carrying same-disk GPT P3 intent share the
        // parity disk's own DeviceKey (zero cross-disk intent pre-scanning).
        rw_keys.extend(
            p1_meta
                .members_of(MemberRole::Parity)
                .filter(|m| m.state.is_active() && m.intent_part_uuid().is_some())
                .filter_map(|m| bound_disk_key(m.part_uuid)),
        );
        // Explicit offline RW opt-in (e.g. `remove --wipe-metadata` on `!has_config` targets).
        if let Some(ref target) = rw_target {
            if let Some(k) = bound_disk_key(target.part_uuid) {
                rw_keys.insert(k);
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
    let mut mirror_inputs: Vec<(FileDev, ReplicaId, (SliceCoord, Option<PathBuf>))> = Vec::new();
    let mut by_meta_uuid: BTreeMap<MetaPartUuid, &ProbedConfigSlice> = BTreeMap::new();

    for &rep in &active_disk_reps {
        let Some(meta_uuid) = rep.part_uuid else {
            continue;
        };
        match session.claim_config_slice(rep, meta_uuid, rep_access) {
            Ok(slice) => {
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
                by_meta_uuid.insert(meta_uuid, rep);
            }
            Err(e)
                if opts.allow_missing_disks && !is_lock_contention(&e) && !is_device_drift(&e) =>
            {
                log::warn!(
                    "degraded probe: skipping unreadable GPT Partition 2 {}: {e:#}",
                    rep.path.display()
                );
            }
            Err(e) => return Err(e),
        }
    }

    // Single host config.img handling: create/ensure a missing host config.img
    // ONLY in Phase 2 (never in Phase 1). Warn on non-contention errors when
    // disk replicas remain; propagate lock contention.
    let mut host_path: Option<PathBuf> = None;
    let host_exclusive = mode.always_exclusive() || !read_only;
    if let Some(ref cfg_path) = selected.host_config_path {
        let opened_host = if !read_only {
            Some(session.stage_host_config_coord(cfg_path, rep_access, host_exclusive))
        } else if cfg_path.is_file() {
            Some(
                session
                    .store
                    .open_host_config(cfg_path, rep_access, host_exclusive),
            )
        } else {
            None
        };
        match opened_host {
            Some(Ok((hdev, coord))) => {
                mirror_inputs.push((hdev, ReplicaId::Host(0), (coord, Some(cfg_path.clone()))));
                host_path = Some(cfg_path.clone());
            }
            Some(Err(e)) if is_lock_contention(&e) => return Err(e),
            Some(Err(e)) => {
                log::warn!(
                    "ignoring inaccessible host config {}: {e:#}",
                    cfg_path.display()
                );
            }
            None => {}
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

    let all_disk_reps_by_meta: BTreeMap<MetaPartUuid, &ProbedConfigSlice> = selected
        .disk_config_slices
        .iter()
        .filter_map(|r| r.part_uuid.map(|pu| (pu, r)))
        .collect();

    let payload_access_for = |key: DeviceKey| {
        if read_only || (mode == OpenMode::Offline && !rw_keys.contains(&key)) {
            AccessMode::ReadOnly
        } else {
            AccessMode::ReadWrite
        }
    };
    let rw_target_part_uuid = rw_target.map(|t| t.part_uuid);
    let allow_leaf = include_sys_block && meta.config_placement == ConfigPlacement::Host;
    let leaf_access_for = |m: &MemberMeta| {
        if mode == OpenMode::Offline && rw_target_part_uuid != Some(m.part_uuid) {
            AccessMode::ReadOnly
        } else {
            rep_access
        }
    };

    // Pre-claim all uncached member payload devices in strictly ascending
    // DeviceKey order before slot-order verification/assembly.
    type PreopenEntry<'a> = (&'a Path, AccessMode, Vec<(&'a MemberMeta, u64)>);
    let mut preopen: BTreeMap<DeviceKey, PreopenEntry<'_>> = BTreeMap::new();
    let mut leaf_preopen: BTreeMap<DeviceKey, (PathBuf, AccessMode)> = BTreeMap::new();
    let mut resolved_leaves: BTreeMap<Guid, (PathBuf, DeviceKey, u64)> = BTreeMap::new();
    let mut queue_leaf = |m: &MemberMeta, access: AccessMode, probed_len: Option<u64>| -> bool {
        let Some((canon, leaf_key, leaf_len)) = resolve_partition_leaf_for_member(m) else {
            return false;
        };
        leaf_preopen
            .entry(leaf_key)
            .and_modify(|(_, a)| *a = (*a).max(access))
            .or_insert_with(|| (canon.clone(), access));
        resolved_leaves.insert(
            m.part_uuid.as_guid(),
            (canon, leaf_key, probed_len.unwrap_or(leaf_len)),
        );
        true
    };
    for m in meta
        .members_of(MemberRole::Data)
        .chain(meta.members_of(MemberRole::Parity))
    {
        if let Some(binding) = bind_res.binding_for(m.part_uuid.as_guid()) {
            let (disk, slice) = find_slice_for_candidate(&selected.disks, &binding.candidate)
                .ok_or_else(|| {
                    anyhow::anyhow!(
                        "bound device {} for member '{}' missing from probed slice list",
                        binding.candidate.path.display(),
                        m.label()
                    )
                })?;
            let access = payload_access_for(disk.key);
            let entry = preopen
                .entry(disk.key)
                .or_insert_with(|| (slice.path.as_path(), access, Vec::new()));
            entry.1 = entry.1.max(access);
            if allow_leaf {
                entry.2.push((m, slice.slice_len));
            }
        } else if allow_leaf {
            queue_leaf(m, leaf_access_for(m), None);
        }
    }
    for (key, (path, access, ebusy_members)) in preopen {
        match session.store.open_file_dev(key, path, access, true) {
            Ok(_) => {}
            Err(e) if !ebusy_members.is_empty() && is_kernel_ebusy(&e) => {
                for (m, probed_len) in ebusy_members {
                    if !queue_leaf(m, access, Some(probed_len)) {
                        return Err(e);
                    }
                }
            }
            Err(e) => return Err(e),
        }
    }
    for (leaf_key, (canon, access)) in leaf_preopen {
        session
            .store
            .open_file_dev(leaf_key, &canon, access, true)?;
    }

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

        if let Some((canon, leaf_key, expected_len)) =
            resolved_leaves.remove(&m.part_uuid.as_guid())
        {
            let rc = finish_claimed_partition_leaf(
                m,
                canon,
                leaf_key,
                expected_len,
                &mut session.store,
            )?;
            present.insert(m.part_uuid.as_guid(), rc);
        } else if let Some(binding) = bind_res.binding_for(m.part_uuid.as_guid()) {
            let (disk, slice) = find_slice_for_candidate(&selected.disks, &binding.candidate)
                .expect("validated during preopen");
            let p_access = payload_access_for(disk.key);
            session.store.verify_claimed_slice(
                disk.key,
                &slice.path,
                m.part_uuid.into(),
                slice.slice_off,
                slice.slice_len,
                None,
                false,
            )?;

            let (intent_part, intent_path) =
                open_parity_intent_on_same_disk(array_guid, m, disk, p_access, &mut session.store)?;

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
            // Attach (and TOCTOU-verify) Partition 2 `meta_dev` for non-`Ok`
            // members (`Clearing`/`Syncing`, whose blank P2 is activated on
            // promotion via `commit_config_adding_replica`, as well as `Failed`
            // members for offline `--wipe-metadata`) from `disk.config_slices`.
            let meta_coord = match meta_coord {
                Some(c) => Some(c),
                None => match (m.meta_part_uuid, any_rep) {
                    (Some(mpu), Some(r)) if r.key == disk.key => {
                        session.store.verify_claimed_slice(
                            r.key,
                            &r.path,
                            mpu.into(),
                            r.slice_off,
                            r.slice_len,
                            Some(FERRAID_META_TYPE_GUID),
                            r.is_whole_container(),
                        )?;
                        Some(SliceCoord {
                            key: r.key,
                            off: r.slice_off,
                            len: r.slice_len,
                        })
                    }
                    _ => None,
                },
            };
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
        } else if opts.allow_missing_payloads
            && let Some(r) = opened_rep
        {
            let (intent_part, intent_path) =
                if let Some(disk) = selected.disks.iter().find(|d| d.key == r.key) {
                    open_parity_intent_on_same_disk(
                        array_guid,
                        m,
                        disk,
                        rep_access,
                        &mut session.store,
                    )?
                } else {
                    (None, None)
                };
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
    let intent_log_dir = effective_intent_dir(opts.intent_log_dir.as_deref(), Some(&host_dir));

    Ok(OpenedPool {
        meta,
        seqno,
        locality,
        mirror,
        host_dir,
        host_path,
        present,
        intent_log_dir,
        disks: selected.disks,
        session,
    })
}

/// Open a pool offline for direct root administration, acquiring a pool lock
/// between strictly lockless Phase 1 discovery and exclusive Phase 2 device
/// locking (single `select_pool` pass), and rolling config forward unless
/// `opts.read_only` is true.
pub fn open_offline_pool_with_lock<L>(
    opts: &OpenPoolOptions,
    acquire_lock: impl FnOnce(Guid) -> Result<L>,
) -> Result<(OfflinePool, L)> {
    let mut opened = open_pool_locked(opts, OpenMode::Offline, acquire_lock)?;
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
        let (dev, meta_dev, intent_part) =
            rc.slice_with(|c| opened.session.store.slice_exclusive(c))?;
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

    let (locks, pool_lock) = opened.session.commit_into_parts();
    Ok((
        OfflinePool {
            meta: opened.meta,
            seqno: opened.seqno,
            locality: opened.locality,
            mirror,
            host_config_dir: opened.host_dir,
            host_path: opened.host_path,
            disks,
            intent_log_dir: opened.intent_log_dir,
            locks,
        },
        pool_lock,
    ))
}

/// Open a pool offline for direct root administration, rolling config forward
/// unless `opts.read_only` is true.
pub fn open_offline_pool(opts: &OpenPoolOptions) -> Result<OfflinePool> {
    open_offline_pool_with_lock(opts, |_| Ok(())).map(|(p, ())| p)
}

/// Assemble a pool for the live daemon coordinator on `reactor`.
///
/// Defers `ConfigMirror::roll_forward` so `coordinator::boot` can run
/// `roll_forward_reporting_failed` on the reactor thread and drop an
/// unreachable host replica when disk replicas survive.
pub fn assemble_for_daemon(
    opts: &OpenPoolOptions,
    reactor: &Rc<UringReactor>,
) -> Result<PoolAssembly<UringDev>> {
    let mut opened = open_pool_locked(
        opts,
        OpenMode::Daemon {
            read_only: opts.read_only,
        },
        |_| Ok(()),
    )?;

    // Check ALL expected active (`Ok`, `Clearing`, `Syncing`) members (data +
    // parity, both config-bearing and payload-only) before upgrading to UringDev
    // so every missing disk is reported in a single structured error.
    if !opts.allow_missing_disks {
        require_active_members_present(&opened.meta, &BTreeSet::new(), true, |g| {
            opened.present.contains_key(&g)
        })?;
    }

    // Upgrade every held ExclusiveBacking token directly to UringDev (zero double-open),
    // recording every claimed backing key (active payloads, metas, intents, host)
    // for `ClaimedDeviceSet`.
    let exclusive = std::mem::take(&mut opened.session.store.exclusive);
    let claimed_keys: Vec<DeviceKey> = exclusive.keys().copied().collect();
    let mut uring_devs: BTreeMap<DeviceKey, UringDev> = BTreeMap::new();
    for (key, backing) in exclusive {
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

    let mut assemble_role = |role: MemberRole,
                             absent_len: &dyn Fn(&MemberMeta) -> u64|
     -> Result<Vec<MemberDisk<UringDev>>> {
        let role_name = match role {
            MemberRole::Data => "data",
            MemberRole::Parity => "parity",
        };
        let mut out = Vec::new();
        for m in opened.meta.members_of(role) {
            match opened.present.remove(&m.part_uuid.as_guid()) {
                Some(rc) => {
                    if m.state == MemberState::Failed {
                        log::warn!(
                            "{role_name} member {} ({}) is marked failed; attaching it held failed until replaced",
                            m.label(),
                            m.part_uuid
                        );
                    }
                    let (dev, meta_dev, intent_part) =
                        rc.slice_with(|c| slice_uring(&uring_devs, c))?;
                    out.push(MemberDisk {
                        member: m.clone(),
                        dev,
                        payload_len: rc.payload_len,
                        meta_dev,
                        path: rc.path,
                        intent_part,
                        absent_ok: false,
                    });
                }
                None => {
                    let absent_ok = m.state.is_active();
                    debug_assert!(
                        !absent_ok || opts.allow_missing_disks,
                        "missing active members must be rejected upfront when !allow_missing_disks"
                    );
                    log::warn!(
                        "{role_name} member {} ({}, state={}) is absent; keeping slot absent held failed",
                        m.label(),
                        m.part_uuid,
                        m.state
                    );
                    out.push(MemberDisk {
                        member: m.clone(),
                        dev: None,
                        payload_len: absent_len(m),
                        meta_dev: None,
                        path: PathBuf::new(),
                        intent_part: None,
                        absent_ok,
                    });
                }
            }
        }
        Ok(out)
    };

    let data = assemble_role(MemberRole::Data, &|m| m.usable_bytes)?;
    let layout = opened.meta.to_layout().context("config geometry")?;
    let io_align = u64::from(opened.meta.io_align);
    let parity_cover =
        layout.required_parity_len_aligned(data.iter().map(|d| d.payload_len), io_align);
    let parity = assemble_role(MemberRole::Parity, &|m| parity_cover.max(m.usable_bytes))?;

    let resume_candidates = if !opts.read_only {
        collect_resume_candidates(&claimed_keys, &data, &parity, &opened.disks)
    } else {
        Vec::new()
    };

    opened.session.disarm_host_staging();
    Ok(PoolAssembly {
        meta: opened.meta,
        seqno: opened.seqno,
        locality: opened.locality,
        data,
        parity,
        mirror,
        host_path: opened.host_path,
        intent_log_dir: opened.intent_log_dir,
        resume_candidates,
    })
}
