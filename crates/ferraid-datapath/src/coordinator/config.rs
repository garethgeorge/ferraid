//! Pure config-mirror persistence owned by the coordinator: [`ConfigManager`].
//!
//! Isolates:
//! - the serialized `AsyncMutex` + `ConfigMirror<UringDev>` (taken out of its
//!   `RefCell` only across an `.await` and always restored),
//! - lock-free snapshots of replica counts, host `config.img` paths, degraded
//!   host replicas, and the last committed `(ArrayMeta, seqno)` for `PeekHandle`,
//! - the retry/eject loop that drops fatally broken disk or host replicas
//!   mid-commit while at least one config replica survives.

use std::cell::{Cell, RefCell};
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use ferraid_core::async_mutex::AsyncMutex;
use ferraid_core::blockdev::BlockDev;
use ferraid_core::config_store::{ConfigMirror, ConfigStoreError, FailedReplica, ReplicaId};
use ferraid_core::meta::{ArrayMeta, ConfigPlacement, Guid, PartUuid};
use ferraid_proto::status::MetadataStatus;

use super::mailbox::{EventfdDoorbell, wake_doorbell};
use crate::disk::assemble::MirrorReplicaTag;
use crate::io::uring_dev::UringDev;

pub(super) type Mirror = ConfigMirror<UringDev>;

pub(crate) struct ConfigManager {
    pub(super) commit_lock: AsyncMutex,
    mirror: RefCell<Option<Mirror>>,
    /// Tags aligned 1:1 with `mirror.replicas()`, maintained alongside `mirror`
    /// so lock-free status/telemetry snapshots remain available even while
    /// `mirror` is taken across a `commit_lock`-serialized `.await`.
    mirror_tags: RefCell<Vec<MirrorReplicaTag>>,
    degraded_hosts: RefCell<Vec<(PathBuf, String)>>,
    doc: RefCell<ArrayMeta>,
    seqno: Cell<u64>,
}

impl ConfigManager {
    pub(crate) fn new(
        mirror: Mirror,
        mirror_tags: Vec<MirrorReplicaTag>,
        degraded_hosts: Vec<(PathBuf, String)>,
        doc: ArrayMeta,
        seqno: u64,
    ) -> Self {
        assert_eq!(
            mirror.total_replicas(),
            mirror_tags.len(),
            "ConfigManager::new requires 1:1 mirror replicas and tags"
        );
        for ((_, id), tag) in mirror.replicas().zip(mirror_tags.iter()) {
            match (id, tag) {
                (ReplicaId::Disk(_), MirrorReplicaTag::Disk(_))
                | (ReplicaId::Host(_), MirrorReplicaTag::Host(_)) => {}
                _ => panic!("ConfigManager::new tag origin mismatch with mirror"),
            }
        }
        Self {
            commit_lock: AsyncMutex::new(),
            mirror: RefCell::new(Some(mirror)),
            mirror_tags: RefCell::new(mirror_tags),
            degraded_hosts: RefCell::new(degraded_hosts),
            doc: RefCell::new(doc),
            seqno: Cell::new(seqno),
        }
    }

    /// Last committed `(ArrayMeta, seqno)` snapshot (lock-free).
    pub(crate) fn current(&self) -> (ArrayMeta, u64) {
        (self.doc.borrow().clone(), self.seqno.get())
    }

    /// Whether a config commit currently holds the mirror across an `.await`.
    pub(crate) fn commit_in_flight(&self) -> bool {
        self.mirror.borrow().is_none()
    }

    /// Number of active on-disk GPT Partition 2 config replicas (lock-free).
    pub(crate) fn disk_replica_count(&self) -> usize {
        self.mirror_tags
            .borrow()
            .iter()
            .filter(|t| matches!(t, MirrorReplicaTag::Disk(_)))
            .count()
    }

    /// Number of active host `config.img` replicas (lock-free).
    #[cfg(test)]
    pub(crate) fn host_replica_count(&self) -> usize {
        self.mirror_tags
            .borrow()
            .iter()
            .filter(|t| matches!(t, MirrorReplicaTag::Host(_)))
            .count()
    }

    /// Total active config replicas across disk partitions and host files (lock-free).
    pub(crate) fn total_replica_count(&self) -> usize {
        self.mirror_tags.borrow().len()
    }

    /// Active host `config.img` paths aligned with `ReplicaId::Host` replicas.
    pub(crate) fn host_paths(&self) -> Vec<PathBuf> {
        self.mirror_tags
            .borrow()
            .iter()
            .filter_map(|t| match t {
                MirrorReplicaTag::Host(p) => Some(p.clone()),
                MirrorReplicaTag::Disk(_) => None,
            })
            .collect()
    }

    /// Host replicas dropped at boot or runtime commit with failure descriptions.
    pub(crate) fn degraded_hosts(&self) -> Vec<(PathBuf, String)> {
        self.degraded_hosts.borrow().clone()
    }

    /// Record a failed host replica once (deduplicated by `config.img` path).
    pub(crate) fn record_degraded_host(&self, path: PathBuf, detail: String) {
        let mut degraded = self.degraded_hosts.borrow_mut();
        if !degraded.iter().any(|(p, _)| p == &path) {
            degraded.push((path, detail));
        }
    }

    /// True when at most one active config replica remains (`<= 1`).
    pub(crate) fn is_single_config_copy(&self) -> bool {
        self.total_replica_count() <= 1
    }

    /// Append a disk Partition 2 replica to `mirror` + `mirror_tags` while
    /// preserving every surviving replica's cached `ab` slot state. If
    /// `part_uuid` is already present, replaces it without disturbing siblings.
    pub(crate) fn add_replica(
        &self,
        part_uuid: Guid,
        meta_part_uuid: PartUuid,
        p2_dev: UringDev,
    ) -> Result<(), String> {
        let mut mirror_slot = self.mirror.borrow_mut();
        let Some(ref mut mirror) = *mirror_slot else {
            return Err("config mirror unavailable (commit in flight)".into());
        };
        let mut tags = self.mirror_tags.borrow_mut();
        if tags
            .iter()
            .any(|t| matches!(t, MirrorReplicaTag::Disk(g) if *g == part_uuid))
        {
            retain_mirror_with_tags(
                mirror,
                &mut tags,
                |t| !matches!(t, MirrorReplicaTag::Disk(g) if *g == part_uuid),
            );
        }
        mirror.push_replica(p2_dev, ReplicaId::Disk(meta_part_uuid));
        tags.push(MirrorReplicaTag::Disk(part_uuid));
        Ok(())
    }

    /// Remove any disk replica belonging to `part_uuid` from `mirror` + `mirror_tags`.
    pub(crate) fn remove_replica(&self, part_uuid: Guid) {
        self.retain_replicas(|g| *g != part_uuid);
    }

    /// Retain every host replica and every disk replica whose `part_uuid`
    /// satisfies `keep`.
    pub(crate) fn retain_replicas(&self, mut keep: impl FnMut(&Guid) -> bool) {
        let mut mirror_slot = self.mirror.borrow_mut();
        let mut tags = self.mirror_tags.borrow_mut();
        let keep_mask: Vec<bool> = tags
            .iter()
            .map(|t| match t {
                MirrorReplicaTag::Disk(g) => keep(g),
                MirrorReplicaTag::Host(_) => true,
            })
            .collect();
        if let Some(ref mut mirror) = *mirror_slot {
            mirror.retain_replicas(|idx| keep_mask.get(idx).copied().unwrap_or(false));
        }
        let mut k = 0usize;
        tags.retain(|_| {
            let keep_item = keep_mask.get(k).copied().unwrap_or(false);
            k += 1;
            keep_item
        });
    }

    pub(super) fn take_mirror(&self) -> Option<Mirror> {
        self.mirror.borrow_mut().take()
    }

    pub(super) fn restore_mirror_with_state(&self, mirror: Mirror, tags: Vec<MirrorReplicaTag>) {
        *self.mirror_tags.borrow_mut() = tags;
        *self.mirror.borrow_mut() = Some(mirror);
    }

    pub(super) fn set_mirror_tags(&self, tags: Vec<MirrorReplicaTag>) {
        *self.mirror_tags.borrow_mut() = tags;
    }

    pub(super) fn mirror_tags_snapshot(&self) -> Vec<MirrorReplicaTag> {
        self.mirror_tags.borrow().clone()
    }

    pub(super) fn refresh_doc_seqno(&self, doc: ArrayMeta, seqno: u64) {
        *self.doc.borrow_mut() = doc;
        self.seqno.set(seqno);
    }
}

/// Filter `mirror` and `tags` in lockstep, preserving every kept replica's
/// cached A/B slot state.
pub(super) fn retain_mirror_with_tags<D: BlockDev>(
    mirror: &mut ConfigMirror<D>,
    tags: &mut Vec<MirrorReplicaTag>,
    mut keep: impl FnMut(&MirrorReplicaTag) -> bool,
) {
    let flags: Vec<bool> = tags.iter().map(&mut keep).collect();
    mirror.retain_replicas(|idx| flags.get(idx).copied().unwrap_or(false));
    let mut i = 0usize;
    tags.retain(|_| {
        let keep_item = flags.get(i).copied().unwrap_or(false);
        i += 1;
        keep_item
    });
}

fn drop_replica_at<D: BlockDev>(
    mirror: &mut ConfigMirror<D>,
    tags: &mut Vec<MirrorReplicaTag>,
    drop_idx: usize,
) {
    mirror.retain_replicas(|idx| idx != drop_idx);
    if drop_idx < tags.len() {
        tags.remove(drop_idx);
    }
}

/// Run a single two-phase config commit against `mirror`, waking `doorbell` on
/// completion if provided.
pub(super) async fn commit_mirror_doc<D: BlockDev>(
    mirror: &mut ConfigMirror<D>,
    doorbell: Option<&Arc<EventfdDoorbell>>,
    edit: impl FnOnce(&mut ArrayMeta),
) -> Result<u64, (Option<FailedReplica>, ConfigStoreError)> {
    match doorbell {
        Some(db) => wake_doorbell(Arc::clone(db), mirror.update_reporting_failed(edit)).await,
        None => mirror.update_reporting_failed(edit).await,
    }
}

/// Execute `edit` against the coordinator's [`ConfigMirror`], dropping unhealthy
/// disk replicas before Phase 1 and ejecting any replica whose fatal I/O failure
/// aborts Phase 1 (so long as at least one config replica survives).
#[allow(clippy::too_many_arguments)]
pub(super) async fn drive_commit_retry_loop<D: BlockDev>(
    mut get_unhealthy: impl FnMut(&ArrayMeta) -> BTreeSet<Guid>,
    mut take_mirror: impl FnMut() -> Option<(ConfigMirror<D>, Vec<MirrorReplicaTag>)>,
    mut retain_active: impl FnMut(&mut ConfigMirror<D>, &mut Vec<MirrorReplicaTag>, &BTreeSet<Guid>),
    mut restore_mirror: impl FnMut(ConfigMirror<D>, Vec<MirrorReplicaTag>),
    doorbell: Option<&Arc<EventfdDoorbell>>,
    mut on_timing: impl FnMut(&ArrayMeta, &[Guid], u64, Option<Guid>),
    mut on_disk_fatal: impl FnMut(&ArrayMeta, Guid),
    mut on_host_degraded: impl FnMut(PathBuf, String),
    mut on_committed: impl FnMut(&ArrayMeta, u64),
    mut sync_tags: impl FnMut(&[MirrorReplicaTag]),
    mut edit: impl FnMut(&mut ArrayMeta),
) -> Result<u64, String> {
    let Some((mut mirror, mut tags)) = take_mirror() else {
        return Err("commit aborted: config mirror missing".into());
    };

    let unhealthy = get_unhealthy(&mirror.current());
    if !unhealthy.is_empty() {
        retain_active(&mut mirror, &mut tags, &unhealthy);
    }

    loop {
        let doc_before = mirror.current();
        let prev_seqno = mirror.seqno();
        let active_guids: Vec<Guid> = tags
            .iter()
            .filter_map(|t| match t {
                MirrorReplicaTag::Disk(g) => Some(*g),
                MirrorReplicaTag::Host(_) => None,
            })
            .collect();

        let t0 = Instant::now();
        let res = commit_mirror_doc(&mut mirror, doorbell, |m| edit(m)).await;
        let us = t0.elapsed().as_micros() as u64;

        let failed_guid = match &res {
            Err((
                Some(FailedReplica {
                    index,
                    id: ReplicaId::Disk(_),
                }),
                _,
            )) => match tags.get(*index) {
                Some(MirrorReplicaTag::Disk(g)) => Some(*g),
                _ => None,
            },
            _ => None,
        };
        on_timing(&doc_before, &active_guids, us, failed_guid);

        match res {
            Ok(seqno) => {
                let committed = mirror.current();
                on_committed(&committed, seqno);
                restore_mirror(mirror, tags);
                return Ok(seqno);
            }
            Err((failed, err)) if mirror.seqno() > prev_seqno => {
                // Phase 1 succeeded everywhere and RAM already committed
                // `mirror.seqno()`. Do NOT re-run `edit` or fail the commit.
                if let Some(FailedReplica {
                    index,
                    id: ReplicaId::Host(_),
                }) = failed
                    && mirror.total_replicas() > 1
                {
                    let failed_path = match tags.get(index) {
                        Some(MirrorReplicaTag::Host(p)) => p.clone(),
                        _ => PathBuf::from("<unknown-host-config>"),
                    };
                    drop_replica_at(&mut mirror, &mut tags, index);
                    sync_tags(&tags);
                    on_host_degraded(failed_path, err.to_string());
                }
                let committed = mirror.current();
                let committed_seqno = mirror.seqno();
                on_committed(&committed, committed_seqno);
                restore_mirror(mirror, tags);
                return Ok(committed_seqno);
            }
            Err((
                Some(FailedReplica {
                    index,
                    id: ReplicaId::Disk(_),
                }),
                ConfigStoreError::Dev(e),
            )) if e.is_fatal() => {
                if mirror.total_replicas() > 1
                    && let Some(dead_guid) = failed_guid
                {
                    on_disk_fatal(&doc_before, dead_guid);
                    drop_replica_at(&mut mirror, &mut tags, index);
                    sync_tags(&tags);
                    continue;
                }
                restore_mirror(mirror, tags);
                return Err(format!("config commit failed on last replica: {e}"));
            }
            Err((
                Some(FailedReplica {
                    index,
                    id: ReplicaId::Host(_),
                }),
                err,
            )) => {
                if mirror.total_replicas() > 1 {
                    let failed_path = match tags.get(index) {
                        Some(MirrorReplicaTag::Host(p)) => p.clone(),
                        _ => PathBuf::from("<unknown-host-config>"),
                    };
                    drop_replica_at(&mut mirror, &mut tags, index);
                    sync_tags(&tags);
                    on_host_degraded(failed_path, err.to_string());
                    continue;
                }
                restore_mirror(mirror, tags);
                return Err(format!("config commit failed on last host replica: {err}"));
            }
            Err((_, err)) => {
                restore_mirror(mirror, tags);
                return Err(format!("config commit failed: {err}"));
            }
        }
    }
}

/// Build [`MetadataStatus`] from the pool's placement policy and active replicas.
pub(super) fn compute_metadata_status(
    config_placement: ConfigPlacement,
    disk_copies: usize,
    host_paths: &[PathBuf],
    intent_log_dir: &Path,
) -> MetadataStatus {
    MetadataStatus {
        config_placement,
        disk_copies,
        host_config_paths: host_paths.iter().map(|p| p.display().to_string()).collect(),
        intent_dir: Some(intent_log_dir.display().to_string()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::coordinator::boot::drive_to_completion;
    use crate::disk::device::{AccessMode, open_exclusive_backing};
    use crate::disk::host_config::{CONFIG_IMG_FILENAME, create_or_ensure_config_img};
    use crate::disk::member_format::{
        commit_gpt_member, find_member_gpt_layout, placement_tail_policy, plan_gpt_member,
    };
    use crate::io::uring_dev::UringReactor;
    use crate::test_support::{make_sparse, tempdir};
    use ferraid_core::blockdev::{AlignedBuf, DevError};
    use ferraid_core::config_store::read_best_with_slot;
    use ferraid_core::file_dev::FileDev;
    use ferraid_core::format::sealed::PAGE_SIZE;
    use ferraid_core::meta::{
        ARRAY_META_FORMAT_VERSION, ConfigPlacement, DEFAULT_IO_ALIGN, MemberMeta, MemberRole,
        MemberState, PartUuid, PoolGuid, PoolName,
    };
    use ferraid_core::parity::{DataSlot, ParityKind};
    use std::os::unix::fs::FileExt;
    use std::path::{Path, PathBuf};
    use std::rc::Rc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    fn format_gpt_fixture(
        pool_name: &str,
        d0_path: &Path,
        p0_path: &Path,
        host_pool_dir: &Path,
    ) -> (ArrayMeta, PathBuf, (Guid, Guid)) {
        make_sparse(d0_path, 32 << 20);
        make_sparse(p0_path, 32 << 20);

        let f0 = open_exclusive_backing(d0_path, AccessMode::ReadWrite).unwrap();
        let f1 = open_exclusive_backing(p0_path, AccessMode::ReadWrite).unwrap();
        let (has_c0, res0) = placement_tail_policy(ConfigPlacement::All, MemberRole::Data);
        let (has_c1, res1) = placement_tail_policy(ConfigPlacement::All, MemberRole::Parity);
        let plan0 = plan_gpt_member(
            d0_path,
            &f0,
            MemberRole::Data,
            false,
            has_c0,
            res0,
            pool_name,
        )
        .unwrap();
        let plan1 = plan_gpt_member(
            p0_path,
            &f1,
            MemberRole::Parity,
            false,
            has_c1,
            res1,
            pool_name,
        )
        .unwrap();
        let fmt0 = commit_gpt_member(d0_path, &f0, &plan0).unwrap();
        let fmt1 = commit_gpt_member(p0_path, &f1, &plan1).unwrap();

        let array_guid = PoolGuid::from_bytes([0xA1; 16]).unwrap();
        let doc = ArrayMeta {
            format_version: ARRAY_META_FORMAT_VERSION,
            config_placement: ConfigPlacement::All,
            array_guid,
            array_name: PoolName::new(pool_name).unwrap(),
            granule_size: 4096,
            region_size: 64 * 4096,
            io_align: DEFAULT_IO_ALIGN,
            expected_host_replicas: 0,
            members: vec![
                MemberMeta::new_data(
                    PartUuid::try_from(fmt0.part_uuid).unwrap(),
                    DataSlot::new(0).unwrap(),
                    MemberState::Ok,
                    fmt0.usable_bytes.min(fmt1.usable_bytes),
                    PartUuid::try_new(fmt0.meta_part_uuid),
                ),
                MemberMeta::new_parity(
                    PartUuid::try_from(fmt1.part_uuid).unwrap(),
                    ParityKind::P,
                    MemberState::Ok,
                    fmt0.usable_bytes.min(fmt1.usable_bytes),
                    0,
                    PartUuid::try_new(fmt1.meta_part_uuid),
                    None,
                ),
            ],
            lineage: Vec::new(),
        };
        let cfg_img = host_pool_dir.join(CONFIG_IMG_FILENAME);
        create_or_ensure_config_img(&cfg_img).unwrap();
        let host_dev = FileDev::open_locked(&cfg_img).unwrap();
        let m0 = PartUuid::try_from(fmt0.meta_part_uuid).unwrap();
        let m1 = PartUuid::try_from(fmt1.meta_part_uuid).unwrap();
        smol::block_on(ConfigMirror::format(
            vec![
                (fmt0.p2_slice.unwrap(), ReplicaId::Disk(m0)),
                (fmt1.p2_slice.unwrap(), ReplicaId::Disk(m1)),
                (host_dev, ReplicaId::Host(0)),
            ],
            doc.clone(),
        ))
        .unwrap();
        (doc, cfg_img, (fmt0.part_uuid, fmt1.part_uuid))
    }

    fn p2_slice(path: &Path, dev: &UringDev) -> UringDev {
        let layout = find_member_gpt_layout(path).unwrap().unwrap();
        dev.slice(layout.p2_start.unwrap(), layout.p2_len.unwrap())
            .unwrap()
    }

    async fn test_mgr_commit(
        mgr: &ConfigManager,
        mut edit: impl FnMut(&mut ArrayMeta),
    ) -> Result<u64, String> {
        let _guard = mgr.commit_lock.lock().await;
        drive_commit_retry_loop(
            |_| BTreeSet::new(),
            || Some((mgr.take_mirror()?, mgr.mirror_tags_snapshot())),
            |m, tags, unhealthy| {
                retain_mirror_with_tags(m, tags, |tag| match tag {
                    MirrorReplicaTag::Disk(g) => !unhealthy.contains(g),
                    MirrorReplicaTag::Host(_) => true,
                });
                mgr.set_mirror_tags(tags.clone());
            },
            |m, tags| mgr.restore_mirror_with_state(m, tags),
            None,
            |_, _, _, _| {},
            |_, _| {},
            |path, detail| mgr.record_degraded_host(path, detail),
            |doc, seqno| mgr.refresh_doc_seqno(doc.clone(), seqno),
            |tags| mgr.set_mirror_tags(tags.to_vec()),
            |m| edit(m),
        )
        .await
    }

    #[test]
    fn config_manager_serializes_commits_and_keeps_disk_slots_warm() {
        let dir = tempdir();
        let d0 = dir.path().join("d0.img");
        let p0 = dir.path().join("p0.img");
        let host_dir = dir.path().join("host_pool");
        std::fs::create_dir_all(&host_dir).unwrap();
        let (doc0, cfg_img, (first_guid, second_guid)) =
            format_gpt_fixture("tank", &d0, &p0, &host_dir);
        let array_guid = doc0.array_guid;

        let reactor = UringReactor::new(64).unwrap();
        let exe = Rc::new(smol::LocalExecutor::new());
        let dev0 = UringDev::open(&d0, reactor.clone()).unwrap();
        let dev1 = UringDev::open(&p0, reactor.clone()).unwrap();
        let host_dev = UringDev::open(&cfg_img, reactor.clone()).unwrap();
        let s0 = p2_slice(&d0, &dev0);
        let s1 = p2_slice(&p0, &dev1);

        let m0 = doc0.members[0].meta_part_uuid.unwrap();
        let m1 = doc0.members[1].meta_part_uuid.unwrap();
        let mgr = drive_to_completion(&exe, &reactor, async move {
            let (mirror, rep) = ConfigMirror::assemble(
                vec![
                    (s0, ReplicaId::Disk(m0)),
                    (s1, ReplicaId::Disk(m1)),
                    (host_dev, ReplicaId::Host(0)),
                ],
                Some(&array_guid),
            )
            .await
            .unwrap();
            let doc = mirror.current();
            Rc::new(ConfigManager::new(
                mirror,
                vec![
                    MirrorReplicaTag::Disk(first_guid),
                    MirrorReplicaTag::Disk(second_guid),
                    MirrorReplicaTag::Host(cfg_img.clone()),
                ],
                Vec::new(),
                doc,
                rep.adopted_seqno,
            ))
        })
        .unwrap();

        assert_eq!(mgr.disk_replica_count(), 2);
        assert_eq!(mgr.host_replica_count(), 1);
        assert_eq!(mgr.current().1, 1);

        let m1 = mgr.clone();
        let m2 = mgr.clone();
        let exe2 = exe.clone();
        let (r1, r2) = drive_to_completion(&exe, &reactor, async move {
            let t1 = exe2.spawn(async move {
                test_mgr_commit(&m1, |m| {
                    m.array_name = PoolName::new("tank-2").unwrap();
                    if let Some(mm) = m
                        .members
                        .iter_mut()
                        .find(|mm| mm.part_uuid.as_guid() == first_guid)
                    {
                        mm.state = MemberState::Failed;
                    }
                })
                .await
            });
            let t2 = exe2.spawn(async move {
                test_mgr_commit(&m2, |m| {
                    m.array_name = PoolName::new("tank-3").unwrap();
                })
                .await
            });
            (t1.await, t2.await)
        })
        .unwrap();

        let s1 = r1.expect("first concurrent commit must succeed");
        let s2 = r2.expect("second concurrent commit must succeed");
        assert_ne!(s1, s2);
        assert_eq!(s1.min(s2), 2);
        assert_eq!(s1.max(s2), 3);

        // After 2 commits (`seqno 1 -> 2 -> 3`), cached `ab` slot is warm.
        // Stage a valid forged seqno-4 (`decoy-4`) config image into ONLY the
        // inactive slot of `d0` (leaving `p0` + `host` at `seqno 3`). If warm
        // slot tracking stayed intact, committing `seqno 4` overwrites that
        // inactive slot directly without reading slots.
        let layout0 = find_member_gpt_layout(&d0).unwrap().unwrap();
        let p2_len0 = layout0.p2_len.unwrap();
        let scratch_path = dir.path().join("decoy_p2.img");
        make_sparse(&scratch_path, p2_len0);
        let scratch_dev = FileDev::open(&scratch_path, true).unwrap();
        let mut decoy_base = mgr.current().0;
        decoy_base.array_name = PoolName::new("decoy-pre").unwrap();
        let mut decoy_mirror = smol::block_on(ConfigMirror::format(
            vec![(scratch_dev, ReplicaId::Disk(m0))],
            decoy_base,
        ))
        .unwrap();
        for n in 2..=4 {
            smol::block_on(decoy_mirror.update(|m| {
                m.array_name = PoolName::new(format!("decoy-{n}")).unwrap();
            }))
            .unwrap();
        }
        let scratch_ro = FileDev::open(&scratch_path, false).unwrap();
        let (_, slot_idx) = smol::block_on(read_best_with_slot(&scratch_ro, Some(&array_guid)))
            .unwrap()
            .expect("decoy must have a committed page");
        let target_slot_off = u64::from(slot_idx) * (PAGE_SIZE as u64);
        let mut decoy_buf = vec![0u8; PAGE_SIZE];
        std::fs::File::open(&scratch_path)
            .unwrap()
            .read_exact_at(&mut decoy_buf, target_slot_off)
            .unwrap();
        let d0_rw = std::fs::OpenOptions::new().write(true).open(&d0).unwrap();
        d0_rw
            .write_all_at(&decoy_buf, layout0.p2_start.unwrap() + target_slot_off)
            .unwrap();
        d0_rw.sync_all().unwrap();

        let mgr_warm = mgr.clone();
        let seq4 = drive_to_completion(&exe, &reactor, async move {
            test_mgr_commit(&mgr_warm, |m| {
                m.array_name = PoolName::new("tank-warm").unwrap();
            })
            .await
        })
        .unwrap()
        .unwrap();
        assert_eq!(seq4, 4);
        assert_eq!(mgr.disk_replica_count(), 2);

        // Re-assembling `[d0, p0]` cleanly agrees on `tank-warm` at seqno 4.
        let recheck_m0 = doc0.members[0].meta_part_uuid.unwrap();
        let recheck_m1 = doc0.members[1].meta_part_uuid.unwrap();
        let (recheck, _) = drive_to_completion(&exe, &reactor, async move {
            let s0 = p2_slice(&d0, &dev0);
            let s1 = p2_slice(&p0, &dev1);
            ConfigMirror::assemble(
                vec![
                    (s0, ReplicaId::Disk(recheck_m0)),
                    (s1, ReplicaId::Disk(recheck_m1)),
                ],
                Some(&array_guid),
            )
            .await
        })
        .unwrap()
        .unwrap();
        assert_eq!(recheck.seqno(), 4);
        assert_eq!(recheck.current().array_name, "tank-warm");

        let (final_doc, final_seq) = mgr.current();
        assert_eq!(final_seq, 4);
        assert_eq!(final_doc.array_name, "tank-warm");
        assert_eq!(
            final_doc
                .members
                .iter()
                .find(|m| m.part_uuid.as_guid() == first_guid)
                .unwrap()
                .state,
            MemberState::Failed
        );
    }

    struct FaultOnWriteDev {
        inner: FileDev,
        writes: Cell<u32>,
        fail_on_write: Option<u32>,
        on_fail_err: i32,
    }

    impl FaultOnWriteDev {
        fn new(inner: FileDev, fail_on_write: Option<u32>, on_fail_err: i32) -> Self {
            Self {
                inner,
                writes: Cell::new(0),
                fail_on_write,
                on_fail_err,
            }
        }
    }

    impl BlockDev for FaultOnWriteDev {
        fn len_bytes(&self) -> u64 {
            self.inner.len_bytes()
        }
        fn io_align(&self) -> u32 {
            self.inner.io_align()
        }
        async fn read_at(&self, offset: u64, buf: &mut AlignedBuf) -> Result<(), DevError> {
            self.inner.read_at(offset, buf).await
        }
        async fn write_at(&self, offset: u64, buf: &AlignedBuf) -> Result<(), DevError> {
            let n = self.writes.get() + 1;
            self.writes.set(n);
            if self.fail_on_write == Some(n) {
                return Err(DevError::Io {
                    errno: self.on_fail_err,
                    transient: false,
                });
            }
            self.inner.write_at(offset, buf).await
        }
        async fn flush(&self) -> Result<(), DevError> {
            self.inner.flush().await
        }
    }

    #[test]
    fn config_manager_drops_failed_host_replica_when_disks_survive_and_commits() {
        let dir = tempdir();
        let d0 = dir.path().join("d0.img");
        let p0 = dir.path().join("p0.img");
        let host_dir = dir.path().join("host_pool");
        std::fs::create_dir_all(&host_dir).unwrap();
        let (doc0, cfg_img, (g0, g1)) = format_gpt_fixture("tank", &d0, &p0, &host_dir);
        let array_guid = doc0.array_guid;

        let l0 = find_member_gpt_layout(&d0).unwrap().unwrap();
        let l1 = find_member_gpt_layout(&p0).unwrap().unwrap();
        let s0 = FileDev::open(&d0, true)
            .unwrap()
            .slice(l0.p2_start.unwrap(), l0.p2_len.unwrap())
            .unwrap();
        let s1 = FileDev::open(&p0, true)
            .unwrap()
            .slice(l1.p2_start.unwrap(), l1.p2_len.unwrap())
            .unwrap();
        let host_f = FileDev::open(&cfg_img, true).unwrap();

        let m0 = doc0.members[0].meta_part_uuid.unwrap();
        let m1 = doc0.members[1].meta_part_uuid.unwrap();
        let (mirror, _) = smol::block_on(ConfigMirror::assemble(
            vec![
                (FaultOnWriteDev::new(s0, None, 0), ReplicaId::Disk(m0)),
                (FaultOnWriteDev::new(s1, None, 0), ReplicaId::Disk(m1)),
                // Fail Phase 1 write on the host replica with EIO.
                (
                    FaultOnWriteDev::new(host_f, Some(1), libc::EIO),
                    ReplicaId::Host(0),
                ),
            ],
            Some(&array_guid),
        ))
        .unwrap();

        let initial_tags = vec![
            MirrorReplicaTag::Disk(g0),
            MirrorReplicaTag::Disk(g1),
            MirrorReplicaTag::Host(cfg_img.clone()),
        ];
        let slot_mirror = RefCell::new(Some(mirror));
        let slot_tags = RefCell::new(initial_tags);
        let degraded: RefCell<Vec<(PathBuf, String)>> = RefCell::new(Vec::new());
        let committed_doc = RefCell::new(doc0);
        let committed_seq = Cell::new(1u64);

        let res = smol::block_on(drive_commit_retry_loop(
            |_| BTreeSet::new(),
            || Some((slot_mirror.borrow_mut().take()?, slot_tags.borrow().clone())),
            |m, tags, unhealthy| {
                retain_mirror_with_tags(m, tags, |t| match t {
                    MirrorReplicaTag::Disk(g) => !unhealthy.contains(g),
                    MirrorReplicaTag::Host(_) => true,
                });
                *slot_tags.borrow_mut() = tags.clone();
            },
            |m, tags| {
                *slot_tags.borrow_mut() = tags;
                *slot_mirror.borrow_mut() = Some(m);
            },
            None,
            |_, _, _, _| {},
            |_, _| {},
            |p, detail| degraded.borrow_mut().push((p, detail)),
            |doc, seqno| {
                *committed_doc.borrow_mut() = doc.clone();
                committed_seq.set(seqno);
            },
            |tags| *slot_tags.borrow_mut() = tags.to_vec(),
            |m| {
                m.array_name = PoolName::new("tank-phase2").unwrap();
            },
        ));

        // Attempted seqno 2 aborted in Phase 1 on host -> retry committed seqno 3.
        assert_eq!(res, Ok(3));
        let remaining = slot_tags.borrow();
        let disk_cnt = remaining
            .iter()
            .filter(|t| matches!(t, MirrorReplicaTag::Disk(_)))
            .count();
        let host_cnt = remaining
            .iter()
            .filter(|t| matches!(t, MirrorReplicaTag::Host(_)))
            .count();
        assert_eq!(disk_cnt, 2);
        assert_eq!(host_cnt, 0);
        let deg = degraded.borrow();
        assert_eq!(deg.len(), 1);
        assert_eq!(deg[0].0, cfg_img);
        assert_eq!(committed_seq.get(), 3);
        assert_eq!(committed_doc.borrow().array_name, "tank-phase2");
    }

    #[test]
    fn peer_host_failure_mid_commit_survives_emits_degraded_and_flips_single_copy() {
        use crate::coordinator::peek::{CoreSnapshot, PeekHandle, TransitionTracker};
        use ferraid_core::array::ArrayStats;
        use ferraid_core::meta::MemberMeta;
        use ferraid_proto::rpc::EventKind;
        use ferraid_proto::status::ArrayState;

        let dir = tempdir();
        let array_guid = PoolGuid::from_bytes([0xB2; 16]).unwrap();
        let g0 = Guid([0x01; 16]);
        let g1 = Guid([0x02; 16]);
        let doc = ArrayMeta {
            format_version: ARRAY_META_FORMAT_VERSION,
            config_placement: ConfigPlacement::Host,
            array_guid,
            array_name: PoolName::new("ext-peer").unwrap(),
            granule_size: 4096,
            region_size: 64 * 4096,
            io_align: DEFAULT_IO_ALIGN,
            expected_host_replicas: 0,
            members: vec![
                MemberMeta::new_data(
                    PartUuid::try_from(g0).unwrap(),
                    DataSlot::new(0).unwrap(),
                    MemberState::Ok,
                    16 << 20,
                    None,
                ),
                MemberMeta::new_parity(
                    PartUuid::try_from(g1).unwrap(),
                    ParityKind::P,
                    MemberState::Ok,
                    16 << 20,
                    0,
                    None,
                    None,
                ),
            ],
            lineage: Vec::new(),
        };

        let base0 = dir.path().join("var_main");
        let base1 = dir.path().join("var_peer");
        let cfg0 = base0.join(array_guid.to_hex()).join(CONFIG_IMG_FILENAME);
        let cfg1 = base1.join(array_guid.to_hex()).join(CONFIG_IMG_FILENAME);
        create_or_ensure_config_img(&cfg0).unwrap();
        create_or_ensure_config_img(&cfg1).unwrap();

        smol::block_on(ConfigMirror::format(
            vec![
                (FileDev::open(&cfg0, true).unwrap(), ReplicaId::Host(0)),
                (FileDev::open(&cfg1, true).unwrap(), ReplicaId::Host(1)),
            ],
            doc.clone(),
        ))
        .unwrap();

        let (mirror, _) = smol::block_on(ConfigMirror::assemble(
            vec![
                (
                    FaultOnWriteDev::new(FileDev::open(&cfg0, true).unwrap(), None, 0),
                    ReplicaId::Host(0),
                ),
                (
                    FaultOnWriteDev::new(FileDev::open(&cfg1, true).unwrap(), Some(1), libc::EIO),
                    ReplicaId::Host(1),
                ),
            ],
            Some(&array_guid),
        ))
        .unwrap();

        let tags_ref = RefCell::new(vec![
            MirrorReplicaTag::Host(cfg0.clone()),
            MirrorReplicaTag::Host(cfg1.clone()),
        ]);
        let mirror_ref = RefCell::new(Some(mirror));
        let degraded: RefCell<Vec<(PathBuf, String)>> = RefCell::new(Vec::new());
        let doc_ref = RefCell::new(doc.clone());
        let seq_ref = Cell::new(1u64);

        let host_paths_snapshot = || -> Vec<PathBuf> {
            tags_ref
                .borrow()
                .iter()
                .filter_map(|t| match t {
                    MirrorReplicaTag::Host(p) => Some(p.clone()),
                    MirrorReplicaTag::Disk(_) => None,
                })
                .collect()
        };

        let initial_hosts = host_paths_snapshot();
        assert_eq!(initial_hosts.len(), 2);

        let initial_snap = CoreSnapshot::placeholder(
            1,
            Instant::now(),
            &doc,
            1,
            ArrayStats::default(),
            4096,
            64 * 4096,
            64 << 20,
            compute_metadata_status(ConfigPlacement::Host, 0, &initial_hosts, &base0),
            false,
        );
        let peek = PeekHandle::new(initial_snap);
        let tracker = TransitionTracker::new(ArrayState::Healthy, 0, 0, 0);
        assert!(peek.snapshot().status.warnings.is_empty());

        let res = smol::block_on(drive_commit_retry_loop(
            |_| BTreeSet::new(),
            || Some((mirror_ref.borrow_mut().take()?, tags_ref.borrow().clone())),
            |m, tags, unhealthy| {
                retain_mirror_with_tags(m, tags, |t| match t {
                    MirrorReplicaTag::Disk(g) => !unhealthy.contains(g),
                    MirrorReplicaTag::Host(_) => true,
                });
                *tags_ref.borrow_mut() = tags.clone();
            },
            |m, tags| {
                *tags_ref.borrow_mut() = tags;
                *mirror_ref.borrow_mut() = Some(m);
            },
            None,
            |_, _, _, _| {},
            |_, _| {},
            |p, detail| degraded.borrow_mut().push((p, detail)),
            |d, seq| {
                *doc_ref.borrow_mut() = d.clone();
                seq_ref.set(seq);
            },
            |tags| *tags_ref.borrow_mut() = tags.to_vec(),
            |m| {
                m.array_name = PoolName::new("ext-peer-surviving").unwrap();
            },
        ));
        assert_eq!(res, Ok(3));

        let deg = degraded.borrow().clone();
        assert_eq!(deg.len(), 1);
        assert_eq!(deg[0].0, cfg1);

        let remaining_hosts = host_paths_snapshot();
        assert_eq!(remaining_hosts.len(), 1);
        assert_eq!(remaining_hosts[0], cfg0);
        tracker.sync_mirror_degraded(deg.clone(), &peek);

        let mut next_snap = (*peek.snapshot()).clone();
        next_snap.status.config_seqno = seq_ref.get();
        next_snap.status.metadata =
            compute_metadata_status(ConfigPlacement::Host, 0, &remaining_hosts, &base0);
        assert_eq!(next_snap.status.metadata.disk_copies, 0);
        assert_eq!(next_snap.status.metadata.host_config_paths.len(), 1);
        peek.publish_snapshot(next_snap);

        let (events, _, _) = peek.events(Some(0), Some(16));
        assert!(
            events
                .iter()
                .any(|e| matches!(&e.kind, EventKind::ConfigMirrorDegraded { .. })),
            "expected ConfigMirrorDegraded event, got {events:?}"
        );
    }

    #[test]
    fn phase2_mid_commit_fatal_disk_error_returns_ok_without_double_applying_edit() {
        let dir = tempdir();
        let d0 = dir.path().join("d0.img");
        let p0 = dir.path().join("p0.img");
        let host_dir = dir.path().join("host_pool");
        std::fs::create_dir_all(&host_dir).unwrap();
        let (doc0, cfg_img, (g0, g1)) = format_gpt_fixture("tank", &d0, &p0, &host_dir);
        let array_guid = doc0.array_guid;

        let l0 = find_member_gpt_layout(&d0).unwrap().unwrap();
        let l1 = find_member_gpt_layout(&p0).unwrap().unwrap();
        let s0 = FileDev::open(&d0, true)
            .unwrap()
            .slice(l0.p2_start.unwrap(), l0.p2_len.unwrap())
            .unwrap();
        let s1 = FileDev::open(&p0, true)
            .unwrap()
            .slice(l1.p2_start.unwrap(), l1.p2_len.unwrap())
            .unwrap();

        let m0 = doc0.members[0].meta_part_uuid.unwrap();
        let m1 = doc0.members[1].meta_part_uuid.unwrap();
        let (mirror, _) = smol::block_on(ConfigMirror::assemble(
            vec![
                // Track 3A A/B ConfigPage writes 1 page in Phase 1 (Tentative)
                // and 1 page in Phase 2 (Committed): write #2 hits Phase 2!
                (
                    FaultOnWriteDev::new(s0, Some(2), libc::EIO),
                    ReplicaId::Disk(m0),
                ),
                (FaultOnWriteDev::new(s1, None, 0), ReplicaId::Disk(m1)),
            ],
            Some(&array_guid),
        ))
        .unwrap();

        let slot_mirror = RefCell::new(Some(mirror));
        let slot_tags = RefCell::new(vec![MirrorReplicaTag::Disk(g0), MirrorReplicaTag::Disk(g1)]);
        let apply_count = AtomicUsize::new(0);
        let _ = cfg_img;

        let res = smol::block_on(drive_commit_retry_loop(
            |_| BTreeSet::new(),
            || Some((slot_mirror.borrow_mut().take()?, slot_tags.borrow().clone())),
            |m, tags, unhealthy| {
                retain_mirror_with_tags(m, tags, |t| match t {
                    MirrorReplicaTag::Disk(g) => !unhealthy.contains(g),
                    MirrorReplicaTag::Host(_) => true,
                });
                *slot_tags.borrow_mut() = tags.clone();
            },
            |m, tags| {
                *slot_tags.borrow_mut() = tags;
                *slot_mirror.borrow_mut() = Some(m);
            },
            None,
            |_, _, _, _| {},
            |_, _| panic!("phase-2 disk error must not falsely mark disk dead"),
            |_, _| panic!("no host mirror should fail"),
            |_, _| {},
            |tags| *slot_tags.borrow_mut() = tags.to_vec(),
            |m| {
                apply_count.fetch_add(1, Ordering::Relaxed);
                m.array_name = PoolName::new("tank-phase2").unwrap();
            },
        ));

        assert_eq!(
            res,
            Ok(2),
            "phase-2 commit after phase-1 barrier must return Ok"
        );
        assert_eq!(
            apply_count.load(Ordering::Relaxed),
            1,
            "edit closure must run only once when phase 2 fails"
        );
        assert_eq!(slot_tags.borrow().len(), 2);
        let surviving_mirror = slot_mirror.borrow_mut().take().unwrap();
        assert_eq!(surviving_mirror.seqno(), 2);
        assert_eq!(surviving_mirror.current().array_name, "tank-phase2");
    }
}
