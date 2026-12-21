use std::collections::BTreeSet;
use std::path::PathBuf;

use anyhow::Result;
use ferraid_core::config_store::{
    CommitPhase, ConfigMirror, DecodedConfigPage, ReplicaId, read_best,
};
use ferraid_core::file_dev::FileDev;
use ferraid_core::meta::{ArrayMeta, Guid, MemberState, MetaPartUuid, PoolGuid};

use super::AssembleError;
use super::backing_store::BackingStore;
use crate::disk::device::{AccessMode, DeviceKey, device_key_for, open_inspect_backing};
use crate::disk::probe::ProbedConfigSlice;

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
pub(super) fn phase1_lockless_consensus(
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
