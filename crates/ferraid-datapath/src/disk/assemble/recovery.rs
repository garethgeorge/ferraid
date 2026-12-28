//! Conflict-bypassing replica inspection and operator-authorized adoption for
//! `ferraid pool recover --accept-replica <target>`.
//!
//! Unlike standard assembly (`phase1_inspect_pool` / `open_pool_locked`), this
//! module deliberately bypasses [`ConfigMirror::read_agree`] so operators can
//! recover pools that fail consensus due to split-brain (`Diverged`) or an
//! active replica lagging by `>= 2` seqnos (`LineageDiverged`).

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail, ensure};
use ferraid_core::config_store::{ConfigMirror, DecodedConfigPage, ReplicaId, read_best};
use ferraid_core::file_dev::FileDev;
use ferraid_core::meta::{ArrayMeta, Guid, MemberState, MetaPartUuid, PayloadPartUuid, PoolGuid};

use super::backing_store::BackingStore;
use super::phase1::{
    check_pool_locality, reject_standalone_meta_partition_leaf, resolve_partition_leaf_for_member,
};
use super::{AssembleError, OpenPoolOptions, collect_missing_active_members};
use crate::disk::device::{AccessMode, DeviceKey};
use crate::disk::fs_atomic::CreatedPathsGuard;
use crate::disk::gpt::FERRAID_META_TYPE_GUID;
use crate::disk::host_config::{
    CONFIG_IMG_FILENAME, create_or_ensure_config_img, normalized_hex_prefix,
    resolve_host_config_dir,
};
use crate::disk::identity_bind::{CandidateDevice, bind_array_members};
use crate::disk::probe::{ProbedConfigSlice, ProbedDisk};
use crate::disk::select::{
    PoolLocality, SelectPoolOptions, SelectedPool, classify_pool_locality, select_pool,
};

/// One discovered config replica (disk Partition 2 or host `config.img`) read
/// directly without running `ConfigMirror::read_agree`.
#[derive(Debug, Clone)]
pub struct RecoveryReplica {
    pub id: ReplicaId,
    pub path: PathBuf,
    pub label: Option<String>,
    pub payload_part_uuid: Option<PayloadPartUuid>,
    pub doc: Option<DecodedConfigPage>,
}

/// Lockless or locked snapshot of a pool being recovered via `--accept-replica`.
#[derive(Debug, Clone)]
pub struct RecoverySnapshot {
    pub array_guid: Guid,
    pub pool_guid: PoolGuid,
    pub locality: PoolLocality,
    pub host_config_dir: PathBuf,
    pub accepted: RecoveryReplica,
    pub accepted_doc: DecodedConfigPage,
    pub max_observed_seqno: u64,
    pub replicas: Vec<RecoveryReplica>,
}

/// Locked recovery handle holding `PoolLockGuard`, exclusive RW backing handles
/// on all present replicas, and an armed host staging rollback guard until
/// [`Self::commit`] succeeds.
pub struct OpenedRecoveryPool<L> {
    pub snapshot: RecoverySnapshot,
    active_replicas: Vec<(FileDev, ReplicaId)>,
    /// Declared after `active_replicas` so sliced `FileDev` handles close
    /// before exclusive locks and any host-staging rollback run.
    _store: BackingStore,
    host_staging: CreatedPathsGuard,
    /// Released last (strict reverse of global lock order).
    _pool_lock: L,
}

impl<L> OpenedRecoveryPool<L> {
    /// Commit `self.snapshot.accepted_doc` across all active replicas of the
    /// accepted metadata at `seqno = max_observed_seqno + 1` with
    /// `parent_hash = accepted_doc.payload_hash`.
    pub fn commit(mut self) -> Result<(u64, usize, ArrayMeta)> {
        let count = self.active_replicas.len();
        let replicas: Vec<(FileDev, ReplicaId, ())> = self
            .active_replicas
            .drain(..)
            .map(|(dev, id)| (dev, id, ()))
            .collect();
        let mirror = smol::block_on(ConfigMirror::force_adopt(
            replicas,
            &self.snapshot.accepted_doc,
            self.snapshot.max_observed_seqno,
        ))
        .map_err(|source| AssembleError::CorruptConfig {
            pool_guid: self.snapshot.array_guid,
            op: "force-adopt config replica",
            source,
        })?;
        self.host_staging.disarm();
        Ok((mirror.seqno(), count, mirror.current()))
    }
}

fn select_pool_for_recovery(
    opts: &OpenPoolOptions,
) -> Result<(SelectedPool, PoolLocality, PathBuf, PoolGuid)> {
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
    let pool_guid = PoolGuid::try_from(array_guid).context("pool GUID must be non-zero")?;
    let locality = classify_pool_locality(array_guid, Some(&host_dir));
    // Allow Local and LocalCorrupt (accepting a disk replica repairs a corrupt
    // host config.img); refuse Foreign unless explicitly allowed.
    check_pool_locality(
        array_guid,
        selected.best_meta.array_name.as_str(),
        locality,
        &host_dir,
        opts.allow_foreign,
        true,
    )?;
    Ok((selected, locality, host_dir, pool_guid))
}

fn owner_info_for_disk_replica(
    mpu: MetaPartUuid,
    doc: Option<&DecodedConfigPage>,
) -> (Option<String>, Option<PayloadPartUuid>) {
    let Some(d) = doc else {
        return (None, None);
    };
    d.meta
        .members
        .iter()
        .find(|m| m.meta_part_uuid == Some(mpu))
        .map(|m| (Some(m.label()), Some(m.part_uuid)))
        .unwrap_or((None, None))
}

fn format_available_replicas(replicas: &[RecoveryReplica]) -> String {
    let mut parts = Vec::new();
    for r in replicas {
        let Some(ref d) = r.doc else {
            continue;
        };
        let label = r
            .label
            .as_deref()
            .map(|l| format!(" ({l})"))
            .unwrap_or_default();
        parts.push(format!(
            "{}{label} [seq={} path={}]",
            r.id,
            d.seqno,
            r.path.display()
        ));
    }
    if parts.is_empty() {
        "<none>".into()
    } else {
        parts.join(", ")
    }
}

fn path_matches(a: &Path, b: &Path) -> bool {
    if a == b {
        return true;
    }
    match (std::fs::canonicalize(a), std::fs::canonicalize(b)) {
        (Ok(ca), Ok(cb)) => ca == cb,
        _ => false,
    }
}

fn resolve_accept_target(
    replicas: &[RecoveryReplica],
    target: &str,
    pool_guid: PoolGuid,
) -> Result<(RecoveryReplica, DecodedConfigPage)> {
    let spec = target.trim();
    ensure!(
        !spec.is_empty(),
        "--accept-replica target must not be empty"
    );

    let readable: Vec<&RecoveryReplica> = replicas.iter().filter(|r| r.doc.is_some()).collect();
    ensure!(
        !readable.is_empty(),
        "no readable config replicas found for pool {pool_guid}"
    );

    let lower = spec.to_ascii_lowercase();
    let parsed_guid = spec.parse::<Guid>().ok();
    let hex_prefix = normalized_hex_prefix(spec);

    // Match tiers in priority order:
    // 1. Host alias (`host`, `host:0`, `config.img`) or exact `ReplicaId` display (`disk:<uuid>`).
    // 2. Exact / canonical path match.
    // 3. Member label (`data-0`, `parity-0`).
    // 4. Full UUID (meta_part_uuid or owning member part_uuid).
    // 5. Unique >= 4-char hex prefix of meta_part_uuid or owning member part_uuid.
    let mut matched: Vec<&RecoveryReplica> = Vec::new();

    if lower == "host" || lower == "host:0" || lower == CONFIG_IMG_FILENAME {
        matched.extend(readable.iter().copied().filter(|r| r.id.is_host()));
    }
    if matched.is_empty() {
        matched.extend(
            readable
                .iter()
                .copied()
                .filter(|r| r.id.to_string().eq_ignore_ascii_case(spec)),
        );
    }
    if matched.is_empty() {
        let target_path = Path::new(spec);
        matched.extend(
            readable
                .iter()
                .copied()
                .filter(|r| path_matches(&r.path, target_path)),
        );
    }
    if matched.is_empty() {
        matched.extend(readable.iter().copied().filter(|r| {
            r.label
                .as_deref()
                .is_some_and(|l| l.eq_ignore_ascii_case(spec))
        }));
    }
    if matched.is_empty()
        && let Some(g) = parsed_guid
    {
        matched.extend(readable.iter().copied().filter(|r| {
            let meta_match = matches!(r.id, ReplicaId::Disk(mpu) if mpu.as_guid() == g);
            let payload_match = r.payload_part_uuid.is_some_and(|pu| pu.as_guid() == g);
            meta_match || payload_match
        }));
    }
    if matched.is_empty()
        && let Some(ref pfx) = hex_prefix
        && pfx.len() >= 4
    {
        matched.extend(readable.iter().copied().filter(|r| {
            let meta_match =
                matches!(r.id, ReplicaId::Disk(mpu) if mpu.to_hex().starts_with(pfx.as_str()));
            let payload_match = r
                .payload_part_uuid
                .is_some_and(|pu| pu.to_hex().starts_with(pfx.as_str()));
            meta_match || payload_match
        }));
    }

    match matched.len() {
        1 => {
            let chosen = matched[0].clone();
            let doc = chosen.doc.clone().expect("filtered to doc.is_some()");
            ensure!(
                doc.meta.array_guid == pool_guid,
                "accepted replica {} belongs to pool {}, not {pool_guid}",
                chosen.id,
                doc.meta.array_guid
            );
            Ok((chosen, doc))
        }
        0 => bail!(
            "--accept-replica target '{spec}' did not match any readable config replica for pool {pool_guid}; \
             available replicas: {}",
            format_available_replicas(replicas)
        ),
        _ => bail!(
            "--accept-replica target '{spec}' is ambiguous across multiple replicas ({}); \
             specify a full `disk:<uuid>`, member label, `host`, or device path",
            format_available_replicas(&matched.into_iter().cloned().collect::<Vec<_>>())
        ),
    }
}

fn find_probed_slice_by_meta_uuid(
    selected: &SelectedPool,
    mpu: MetaPartUuid,
) -> Result<Option<&ProbedConfigSlice>> {
    let mut found: Option<&ProbedConfigSlice> = None;
    for s in selected
        .disk_config_slices
        .iter()
        .chain(selected.disks.iter().flat_map(|d| d.config_slices.iter()))
    {
        if s.part_uuid != Some(mpu) {
            continue;
        }
        if let Some(prev) = found {
            if prev.key != s.key {
                return Err(AssembleError::InvalidMemberBacking {
                    detail: format!(
                        "duplicate GPT Partition 2 metadata UUID {mpu} observed on {} and {}; \
                         detach cloned disks before running --accept-replica",
                        prev.path.display(),
                        s.path.display()
                    ),
                }
                .into());
            }
        } else {
            found = Some(s);
        }
    }
    Ok(found)
}

fn resolve_active_recovery_members(
    selected: &SelectedPool,
    accepted_meta: &ArrayMeta,
    opts: &OpenPoolOptions,
) -> Result<Vec<(MetaPartUuid, ProbedConfigSlice)>> {
    let all_cands: Vec<CandidateDevice> = selected
        .disks
        .iter()
        .flat_map(ProbedDisk::to_bind_candidates)
        .collect();
    let bind_res = bind_array_members(accepted_meta, &all_cands);
    let include_sys_block = opts.scan.includes_sys_block();

    let mut required = Vec::new();
    let mut present_guids: BTreeSet<Guid> = BTreeSet::new();
    for m in &accepted_meta.members {
        if !m.state.is_active() {
            continue;
        }
        if m.state == MemberState::Ok
            && let Some(mpu) = m.meta_part_uuid
        {
            if let Some(slice) = find_probed_slice_by_meta_uuid(selected, mpu)? {
                reject_standalone_meta_partition_leaf(&selected.disks, slice)?;
                required.push((mpu, slice.clone()));
                present_guids.insert(m.part_uuid.as_guid());
            }
        } else if bind_res.binding_for(m.part_uuid.as_guid()).is_some()
            || (include_sys_block && resolve_partition_leaf_for_member(m).is_some())
        {
            present_guids.insert(m.part_uuid.as_guid());
        }
    }

    if !opts.allow_missing_disks {
        let missing = collect_missing_active_members(accepted_meta, &BTreeSet::new(), |g| {
            present_guids.contains(&g)
        });
        if !missing.is_empty() {
            return Err(AssembleError::MissingMembers {
                pool: accepted_meta.array_name.to_string(),
                pool_guid: accepted_meta.array_guid.as_guid(),
                missing,
                overridable: true,
            }
            .into());
        }
    }

    required.sort_by_key(|(_, s)| s.key);
    Ok(required)
}

struct InspectedRecovery {
    selected: SelectedPool,
    locality: PoolLocality,
    host_config_dir: PathBuf,
    pool_guid: PoolGuid,
    replicas: Vec<RecoveryReplica>,
    accepted: RecoveryReplica,
    accepted_doc: DecodedConfigPage,
    accepted_disk_slice: Option<(MetaPartUuid, ProbedConfigSlice)>,
    required_disks: Vec<(MetaPartUuid, ProbedConfigSlice)>,
    max_observed_seqno: u64,
}

/// Shared strictly-lockless RO inspection helper used by both
/// [`inspect_replicas_for_recovery`] (`preview()`) and
/// [`open_replicas_for_recovery`] (`apply()` under `PoolLockGuard`).
///
/// Validates non-zero and unique `MetaPartUuid`s *before* opening any device,
/// resolves `accept_target`, and checks that all active config-bearing members
/// of the accepted metadata are present.
fn collect_recovery_replicas(
    opts: &OpenPoolOptions,
    accept_target: &str,
) -> Result<InspectedRecovery> {
    let (selected, locality, host_dir, pool_guid) = select_pool_for_recovery(opts)?;
    let mut ro_store = BackingStore::new();
    let mut replicas: Vec<RecoveryReplica> = Vec::new();
    let mut disk_slices_by_uuid: BTreeMap<MetaPartUuid, ProbedConfigSlice> = BTreeMap::new();
    let mut max_observed_seqno = 0u64;

    let mut disk_slices: Vec<&ProbedConfigSlice> = selected.disk_config_slices.iter().collect();
    disk_slices.sort_by_key(|s| s.key);
    let mut seen_meta_uuids: BTreeSet<MetaPartUuid> = BTreeSet::new();
    for rep in disk_slices {
        let Some(mpu) = rep.part_uuid else {
            return Err(AssembleError::InvalidMemberBacking {
                detail: format!(
                    "GPT Partition 2 {} is missing a valid non-zero metadata partition UUID",
                    rep.path.display()
                ),
            }
            .into());
        };
        if !seen_meta_uuids.insert(mpu) {
            return Err(AssembleError::InvalidMemberBacking {
                detail: format!(
                    "duplicate GPT Partition 2 metadata UUID {mpu} observed on multiple devices \
                     (including {}); detach cloned disks before running --accept-replica",
                    rep.path.display()
                ),
            }
            .into());
        }
        reject_standalone_meta_partition_leaf(&selected.disks, rep)?;
        let slice = ro_store.slice_file_dev(
            rep.key,
            &rep.path,
            rep.slice_off,
            rep.slice_len,
            AccessMode::ReadOnly,
            false,
        )?;
        let doc = smol::block_on(read_best(&slice, Some(&pool_guid))).map_err(|source| {
            AssembleError::CorruptConfig {
                pool_guid: selected.array_guid,
                op: "inspect replica for recovery",
                source,
            }
        })?;
        if let Some(ref d) = doc {
            max_observed_seqno = max_observed_seqno.max(d.seqno);
        }
        let (label, payload_part_uuid) = owner_info_for_disk_replica(mpu, doc.as_ref());
        replicas.push(RecoveryReplica {
            id: ReplicaId::Disk(mpu),
            path: rep.path.clone(),
            label,
            payload_part_uuid,
            doc,
        });
        disk_slices_by_uuid.insert(mpu, rep.clone());
    }

    if let Some(ref cfg_path) = selected.host_config_path
        && cfg_path.is_file()
    {
        let (hdev, _) = ro_store.open_host_config(cfg_path, AccessMode::ReadOnly, false)?;
        let doc = smol::block_on(read_best(&hdev, Some(&pool_guid))).map_err(|source| {
            AssembleError::CorruptConfig {
                pool_guid: selected.array_guid,
                op: "inspect host replica for recovery",
                source,
            }
        })?;
        if let Some(ref d) = doc {
            max_observed_seqno = max_observed_seqno.max(d.seqno);
        }
        replicas.push(RecoveryReplica {
            id: ReplicaId::Host(0),
            path: cfg_path.clone(),
            label: Some("host".into()),
            payload_part_uuid: None,
            doc,
        });
    }

    let (accepted, accepted_doc) = resolve_accept_target(&replicas, accept_target, pool_guid)?;
    let required_disks = resolve_active_recovery_members(&selected, &accepted_doc.meta, opts)?;
    let accepted_disk_slice = match accepted.id {
        ReplicaId::Disk(mpu) => disk_slices_by_uuid.remove(&mpu).map(|s| (mpu, s)),
        ReplicaId::Host(_) => None,
    };

    Ok(InspectedRecovery {
        selected,
        locality,
        host_config_dir: host_dir,
        pool_guid,
        replicas,
        accepted,
        accepted_doc,
        accepted_disk_slice,
        required_disks,
        max_observed_seqno,
    })
}

/// Strictly lockless preview for `ferraid pool recover --accept-replica <target>`.
///
/// Bypasses `ConfigMirror::read_agree`, reads every discovered disk Partition 2
/// slice and existing host `config.img`, resolves `<target>`, verifies all
/// active config-bearing members of the accepted metadata are present, and
/// returns the snapshot used to fingerprint the recovery `ActionPlan`.
pub fn inspect_replicas_for_recovery(
    opts: &OpenPoolOptions,
    accept_target: &str,
) -> Result<RecoverySnapshot> {
    let inspected = collect_recovery_replicas(opts, accept_target)?;
    Ok(RecoverySnapshot {
        array_guid: inspected.selected.array_guid,
        pool_guid: inspected.pool_guid,
        locality: inspected.locality,
        host_config_dir: inspected.host_config_dir,
        accepted: inspected.accepted,
        accepted_doc: inspected.accepted_doc,
        max_observed_seqno: inspected.max_observed_seqno,
        replicas: inspected.replicas,
    })
}

/// Locked exclusive open for `ferraid pool recover --accept-replica <target>`.
///
/// Strictly enforces the global lock order:
/// 1. Lockless `select_pool` -> `PoolLockGuard` (via `acquire_lock`).
/// 2. Under `PoolLockGuard`, lockless RO replica inspection (rejecting
///    duplicate `MetaPartUuid`s upfront and resolving `accept_target` +
///    `required_disks`).
/// 3. Single `DeviceKey`-sorted exclusive disk pass opening ONLY the required
///    disk set (active `Ok` config-bearing disks RW; if `accepted` is a
///    non-active disk, RO only) with `verify_claimed_slice` + TOCTOU re-read
///    verification of `accepted_doc`.
/// 4. RW host `config.img` staging and lock strictly LAST.
pub fn open_replicas_for_recovery<L>(
    opts: &OpenPoolOptions,
    accept_target: &str,
    acquire_lock: impl FnOnce(Guid) -> Result<L>,
) -> Result<OpenedRecoveryPool<L>> {
    let (pre_selected, _, _, _) = select_pool_for_recovery(opts)?;
    let pool_lock = acquire_lock(pre_selected.array_guid)?;

    // Inspect candidates locklessly RO under `PoolLockGuard` before claiming
    // any exclusive disk handle, rejecting duplicate MetaPartUuids upfront and
    // resolving the exact required disk set.
    let inspected = collect_recovery_replicas(opts, accept_target)?;
    if inspected.selected.array_guid != pre_selected.array_guid {
        return Err(AssembleError::DeviceDrift {
            path: inspected.accepted.path.clone(),
            detail: format!(
                "pool GUID changed while acquiring pool lock (expected {}, observed {})",
                pre_selected.array_guid, inspected.selected.array_guid
            ),
        }
        .into());
    }

    // Declared BEFORE `store` so any failure closes open fds first and rolls
    // back newly created host files/dirs.
    let mut host_staging = CreatedPathsGuard::new();
    let mut store = BackingStore::new();

    // Build a single DeviceKey-sorted disk claim plan containing ONLY:
    // - active `Ok` config-bearing disks (`ReadWrite`, `is_active = true`)
    // - optional non-active accepted disk (`ReadOnly`, `is_active = false`)
    // Retired/failed disks not needed here are never opened RW or locked.
    struct DiskClaim {
        access: AccessMode,
        slices: Vec<(MetaPartUuid, ProbedConfigSlice, bool)>,
    }
    let mut disk_claims: BTreeMap<DeviceKey, DiskClaim> = BTreeMap::new();
    let mut active_meta_uuids: BTreeSet<MetaPartUuid> = BTreeSet::new();
    for (mpu, rep) in inspected.required_disks {
        if !active_meta_uuids.insert(mpu) {
            continue;
        }
        let entry = disk_claims.entry(rep.key).or_insert_with(|| DiskClaim {
            access: AccessMode::ReadWrite,
            slices: Vec::new(),
        });
        entry.access = AccessMode::ReadWrite;
        entry.slices.push((mpu, rep, true));
    }
    if let Some((acc_mpu, acc_rep)) = inspected.accepted_disk_slice
        && !active_meta_uuids.contains(&acc_mpu)
    {
        let entry = disk_claims.entry(acc_rep.key).or_insert_with(|| DiskClaim {
            access: AccessMode::ReadOnly,
            slices: Vec::new(),
        });
        entry.slices.push((acc_mpu, acc_rep, false));
    }

    let mut active_replicas: Vec<(FileDev, ReplicaId)> = Vec::new();
    let mut max_observed_seqno = inspected.max_observed_seqno;

    // Pass 1: Exclusive disk opens strictly in ascending DeviceKey order.
    for (key, claim) in disk_claims {
        for (mpu, rep, is_active) in claim.slices {
            let slice = store.slice_file_dev(
                key,
                &rep.path,
                rep.slice_off,
                rep.slice_len,
                claim.access,
                true,
            )?;
            store.verify_claimed_slice(
                key,
                &rep.path,
                mpu.into(),
                rep.slice_off,
                rep.slice_len,
                Some(FERRAID_META_TYPE_GUID),
                rep.is_whole_container(),
            )?;
            let doc = smol::block_on(read_best(&slice, Some(&inspected.pool_guid))).map_err(
                |source| AssembleError::CorruptConfig {
                    pool_guid: inspected.selected.array_guid,
                    op: "verify claimed replica for recovery",
                    source,
                },
            )?;
            if let Some(ref d) = doc {
                max_observed_seqno = max_observed_seqno.max(d.seqno);
            }
            if ReplicaId::Disk(mpu) == inspected.accepted.id {
                let unchanged = doc.as_ref().is_some_and(|d| {
                    d.seqno == inspected.accepted_doc.seqno
                        && d.payload_hash == inspected.accepted_doc.payload_hash
                });
                if !unchanged {
                    return Err(AssembleError::DeviceDrift {
                        path: rep.path.clone(),
                        detail: format!(
                            "accepted disk replica {mpu} changed between probe and exclusive claim; retry recovery"
                        ),
                    }
                    .into());
                }
            }
            if is_active {
                active_replicas.push((slice, ReplicaId::Disk(mpu)));
            }
        }
    }

    // Pass 2: Stage and lock host `config.img` strictly LAST (after all disks).
    if let Some(ref cfg_path) = inspected.selected.host_config_path {
        let res = create_or_ensure_config_img(cfg_path)
            .with_context(|| format!("stage host config {}", cfg_path.display()))?;
        host_staging.record(cfg_path, res);
        let (hdev, _) = store.open_host_config(cfg_path, AccessMode::ReadWrite, true)?;
        let doc =
            smol::block_on(read_best(&hdev, Some(&inspected.pool_guid))).map_err(|source| {
                AssembleError::CorruptConfig {
                    pool_guid: inspected.selected.array_guid,
                    op: "verify claimed host replica for recovery",
                    source,
                }
            })?;
        if let Some(ref d) = doc {
            max_observed_seqno = max_observed_seqno.max(d.seqno);
        }
        if inspected.accepted.id == ReplicaId::Host(0) {
            let unchanged = doc.as_ref().is_some_and(|d| {
                d.seqno == inspected.accepted_doc.seqno
                    && d.payload_hash == inspected.accepted_doc.payload_hash
            });
            if !unchanged {
                return Err(AssembleError::DeviceDrift {
                    path: cfg_path.clone(),
                    detail: "accepted host config replica changed between probe and exclusive claim; retry recovery".into(),
                }
                .into());
            }
        }
        active_replicas.push((hdev, ReplicaId::Host(0)));
    }

    if active_replicas.is_empty() {
        return Err(AssembleError::NoConfigReplicas {
            detail: format!(
                "no active config replicas remain for pool '{}'",
                inspected.accepted_doc.meta.array_name
            ),
        }
        .into());
    }

    let snapshot = RecoverySnapshot {
        array_guid: inspected.selected.array_guid,
        pool_guid: inspected.pool_guid,
        locality: inspected.locality,
        host_config_dir: inspected.host_config_dir,
        accepted: inspected.accepted,
        accepted_doc: inspected.accepted_doc,
        max_observed_seqno,
        replicas: inspected.replicas,
    };

    Ok(OpenedRecoveryPool {
        snapshot,
        active_replicas,
        _store: store,
        host_staging,
        _pool_lock: pool_lock,
    })
}
