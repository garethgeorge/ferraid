//! Pure config-mirror persistence owned by the coordinator: [`ConfigManager`]
//! and [`ConfigCommitGuard`].
//!
//! Isolates:
//! - the private `AsyncMutex` owning `ConfigMirror<D, MirrorReplicaTag>` behind
//!   [`ConfigCommitGuard`] (RAII `Drop` unconditionally restores state even on
//!   cancellation/unwind, preventing replica add/remove mutations from ever
//!   racing with an in-flight commit),
//! - lock-free snapshots of replica counts, optional host `config.img` path,
//!   degraded host replica status, and the last committed `(ArrayMeta, seqno)`
//!   for `PeekHandle`,
//! - the commit/eject loop driven through [`CommitHooks`] that drops fatally
//!   broken disk or host replicas mid-commit while at least one config replica
//!   survives.

use std::cell::{Cell, RefCell};
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use ferraid_core::blockdev::{BlockDev, DevError};
use ferraid_core::config_store::{
    ConfigMirror, ConfigStoreError, ConfigUpdateOutcome, FailedReplica, ReplicaId,
};
use ferraid_core::disk_ref::DiskRef;
use ferraid_core::meta::{
    ArrayMeta, ConfigPlacement, Guid, MemberState, MetaPartUuid, PayloadPartUuid,
};
use ferraid_core::sync::{AsyncMutex, AsyncMutexGuard};
use ferraid_proto::status::MetadataStatus;

use super::mailbox::{EventfdDoorbell, wake_doorbell};
use crate::disk::assemble::MirrorReplicaTag;
use crate::io::uring_dev::UringDev;

/// Format the error list of an aborted or in-doubt [`ConfigUpdateOutcome`].
fn format_config_errors(failed: &[(Option<FailedReplica>, ConfigStoreError)]) -> String {
    if failed.is_empty() {
        return "unknown config store error".into();
    }
    failed
        .iter()
        .map(|(_, e)| e.to_string())
        .collect::<Vec<_>>()
        .join("; ")
}

fn disk_tag_for<D: BlockDev>(
    mirror: &ConfigMirror<D, MirrorReplicaTag>,
    id: ReplicaId,
) -> Option<PayloadPartUuid> {
    match mirror.tag_for(id) {
        Some(MirrorReplicaTag::Disk(g)) => Some(*g),
        _ => None,
    }
}

/// Outcome of applying [`ConfigUpdateOutcome`] replica-ejection rules to a
/// [`ConfigMirror`].
pub(super) enum MirrorOutcomeAction<T> {
    /// At least one replica durably committed `seqno`; caller MUST NOT re-run
    /// the edit closure.
    Committed { seqno: u64, value: T },
    /// Zero replicas wrote anything (`Aborted`), and at least one fatally
    /// failed replica was ejected while `total_replicas() > 1`; caller should
    /// retry the update on the surviving replicas.
    Retry,
}

/// Replica fatally ejected during [`resolve_config_update_outcome`].
pub(super) enum EjectedReplica<'a> {
    Disk {
        id: ReplicaId,
        part_uuid: PayloadPartUuid,
        err: &'a DevError,
    },
    Host {
        path: &'a Path,
        err: &'a ConfigStoreError,
    },
}

fn try_eject_fatal<D: BlockDev>(
    mirror: &mut ConfigMirror<D, MirrorReplicaTag>,
    op_label: &str,
    rep: Option<&FailedReplica>,
    err: &ConfigStoreError,
    on_ejected: &mut impl FnMut(&ConfigMirror<D, MirrorReplicaTag>, EjectedReplica<'_>),
) -> Result<bool, String> {
    match (rep, err) {
        (
            Some(FailedReplica {
                id: id @ ReplicaId::Disk(_),
                ..
            }),
            ConfigStoreError::Dev(e),
        ) if e.is_fatal() => {
            if mirror.total_replicas() <= 1 {
                return Err(format!("{op_label} failed on last replica: {e}"));
            }
            let Some(part_uuid) = disk_tag_for(mirror, *id) else {
                return Err(format!(
                    "{op_label} failed on disk replica with unknown UUID"
                ));
            };
            let _ = mirror.remove_replica_by_id(*id);
            on_ejected(
                mirror,
                EjectedReplica::Disk {
                    id: *id,
                    part_uuid,
                    err: e,
                },
            );
            Ok(true)
        }
        (
            Some(FailedReplica {
                id: id @ ReplicaId::Host(_),
                ..
            }),
            ConfigStoreError::Dev(e),
        ) if e.is_fatal() => {
            if mirror.total_replicas() <= 1 {
                return Err(format!("{op_label} failed on last host replica: {err}"));
            }
            let path = host_path_or_unknown(mirror.remove_replica_by_id(*id));
            on_ejected(mirror, EjectedReplica::Host { path: &path, err });
            Ok(true)
        }
        _ => Ok(false),
    }
}

/// Apply uniform [`ConfigUpdateOutcome`] failure-handling and replica-ejection
/// rules to `mirror`, shared by runtime [`ConfigCommitGuard::commit`] and boot
/// fencing (`boot::assemble::drive_boot_mirror_op`).
///
/// Invariants:
/// - `Committed`: asserts `durable_replicas >= 1`, ejects fatally-failed disk
///   and host replicas while `mirror.total_replicas() > 1`, and returns
///   [`MirrorOutcomeAction::Committed`] so callers never re-run the edit.
/// - `InDoubt`: ejects fatally-failed replicas while preserving the last
///   surviving replica and ALWAYS returns `Err`.
/// - `Aborted`: ejects fatally-failed disk and host replicas while
///   `mirror.total_replicas() > 1` and returns [`MirrorOutcomeAction::Retry`];
///   never drops the last surviving replica (`total_replicas() <= 1` returns
///   `Err`).
pub(super) fn resolve_config_update_outcome<D: BlockDev, T>(
    mirror: &mut ConfigMirror<D, MirrorReplicaTag>,
    op_label: &str,
    outcome: ConfigUpdateOutcome<T>,
    mut on_ejected: impl FnMut(&ConfigMirror<D, MirrorReplicaTag>, EjectedReplica<'_>),
) -> Result<MirrorOutcomeAction<T>, String> {
    match outcome {
        ConfigUpdateOutcome::Committed {
            seqno,
            value,
            durable_replicas,
            failed,
        } => {
            debug_assert!(durable_replicas >= 1);
            for (rep, err) in &failed {
                if !matches!(
                    try_eject_fatal(mirror, op_label, rep.as_ref(), err, &mut on_ejected),
                    Ok(true)
                ) {
                    log::warn!(
                        "{op_label} committed seqno {seqno} despite replica error ({err}); \
                         continuing without re-running"
                    );
                }
            }
            Ok(MirrorOutcomeAction::Committed { seqno, value })
        }
        ConfigUpdateOutcome::InDoubt { seqno, failed } => {
            for (rep, err) in &failed {
                let _ = try_eject_fatal(mirror, op_label, rep.as_ref(), err, &mut on_ejected);
            }
            Err(format!(
                "{op_label} in doubt at seqno {seqno} (zero durable replicas): {}",
                format_config_errors(&failed)
            ))
        }
        ConfigUpdateOutcome::Aborted { failed } => {
            let mut ejected_any = false;
            let mut first_other: Option<ConfigStoreError> = None;
            for (rep, err) in failed {
                if try_eject_fatal(mirror, op_label, rep.as_ref(), &err, &mut on_ejected)? {
                    ejected_any = true;
                } else if first_other.is_none() {
                    first_other = Some(err);
                }
            }
            if ejected_any {
                Ok(MirrorOutcomeAction::Retry)
            } else {
                Err(match first_other {
                    Some(err) => format!("{op_label} failed: {err}"),
                    None => format!("{op_label} failed"),
                })
            }
        }
    }
}

/// Coordinator-supplied side-effect hooks for [`ConfigCommitGuard::commit`].
pub(super) trait CommitHooks {
    fn doorbell(&self) -> Option<&Arc<EventfdDoorbell>> {
        None
    }

    fn unhealthy_disk_guids(&mut self, _doc: &ArrayMeta) -> BTreeSet<PayloadPartUuid> {
        BTreeSet::new()
    }

    fn on_timing(
        &mut self,
        _doc: &ArrayMeta,
        _active_guids: &[Guid],
        _elapsed_us: u64,
        _failed_guid: Option<Guid>,
    ) {
    }

    fn on_disk_fatal(&mut self, _doc: &ArrayMeta, _dead_guid: PayloadPartUuid) {}

    fn on_host_degraded(&mut self, _path: &Path, _detail: &str) {}

    fn on_committed(&mut self, _doc: &ArrayMeta, _seqno: u64) {}
}

pub(crate) struct ConfigManager<D: BlockDev = UringDev> {
    commit_lock: AsyncMutex,
    state: RefCell<Option<ConfigMirror<D, MirrorReplicaTag>>>,
    /// Lock-free read snapshot of active replica tags, synchronized strictly
    /// under [`ConfigCommitGuard`] so status/telemetry snapshots stay accurate
    /// while `state` is checked out across a serialized `.await`.
    snapshot_tags: RefCell<Vec<MirrorReplicaTag>>,
    degraded_host: RefCell<Option<String>>,
    doc: RefCell<ArrayMeta>,
    seqno: Cell<u64>,
}

impl<D: BlockDev> ConfigManager<D> {
    pub(crate) fn new(
        mirror: ConfigMirror<D, MirrorReplicaTag>,
        degraded_host: Option<String>,
        doc: ArrayMeta,
        seqno: u64,
    ) -> Self {
        let snapshot_tags: Vec<MirrorReplicaTag> = mirror.tags().cloned().collect();
        Self {
            commit_lock: AsyncMutex::new(),
            state: RefCell::new(Some(mirror)),
            snapshot_tags: RefCell::new(snapshot_tags),
            degraded_host: RefCell::new(degraded_host),
            doc: RefCell::new(doc),
            seqno: Cell::new(seqno),
        }
    }

    /// Last committed `(ArrayMeta, seqno)` snapshot (lock-free).
    pub(crate) fn current(&self) -> (ArrayMeta, u64) {
        (self.doc.borrow().clone(), self.seqno.get())
    }

    /// Collect GUIDs of any `MemberRole::Data` member whose committed config
    /// still shows `MemberState::Ok` while `is_failed_in_core(vdev_idx)` is
    /// true. Performs zero heap allocations when all data members are healthy
    /// or already persisted as `MemberState::Failed`.
    pub(crate) fn unpersisted_failed_data_guids(
        &self,
        mut is_failed_in_core: impl FnMut(usize) -> bool,
    ) -> Vec<Guid> {
        let doc = self.doc.borrow();
        let mut out = Vec::new();
        for (m, dref) in doc.members_with_refs() {
            if let DiskRef::Data(idx) = dref
                && m.state == MemberState::Ok
                && is_failed_in_core(idx as usize)
            {
                out.push(m.part_uuid.as_guid());
            }
        }
        out
    }

    /// Whether a [`ConfigCommitGuard`] currently owns the mirror across an `.await`.
    pub(crate) fn commit_in_flight(&self) -> bool {
        self.state.borrow().is_none()
    }

    /// Number of active on-disk GPT metadata partition config replicas (lock-free).
    pub(crate) fn disk_replica_count(&self) -> usize {
        self.snapshot_tags
            .borrow()
            .iter()
            .filter(|t| matches!(t, MirrorReplicaTag::Disk(_)))
            .count()
    }

    /// Number of active host `config.img` replicas (lock-free).
    #[cfg(test)]
    pub(crate) fn host_replica_count(&self) -> usize {
        self.snapshot_tags
            .borrow()
            .iter()
            .filter(|t| matches!(t, MirrorReplicaTag::Host(_)))
            .count()
    }

    /// Total active config replicas across disk partitions and host files (lock-free).
    pub(crate) fn total_replica_count(&self) -> usize {
        self.snapshot_tags.borrow().len()
    }

    /// Active host `config.img` path if a host replica is active.
    pub(crate) fn host_path(&self) -> Option<PathBuf> {
        self.snapshot_tags.borrow().iter().find_map(|t| match t {
            MirrorReplicaTag::Host(p) => Some(p.clone()),
            MirrorReplicaTag::Disk(_) => None,
        })
    }

    /// Failure description when the host config replica was dropped at boot or runtime.
    pub(crate) fn degraded_host(&self) -> Option<String> {
        self.degraded_host.borrow().clone()
    }

    /// True when at most one active config replica remains (`<= 1`).
    pub(crate) fn is_single_config_copy(&self) -> bool {
        self.total_replica_count() <= 1
    }

    /// Acquire exclusive serialized access to the mirror and its replica tags.
    pub(crate) async fn lock(&self) -> ConfigCommitGuard<'_, D> {
        let lock_guard = self.commit_lock.lock().await;
        let state = self
            .state
            .borrow_mut()
            .take()
            .expect("ConfigManager mirror state must be present when commit_lock is acquired");
        ConfigCommitGuard {
            _lock: lock_guard,
            mgr: self,
            state: Some(state),
        }
    }

    /// Record the failed host replica detail once.
    fn record_degraded_host(&self, path: &Path, detail: &str) {
        let mut degraded = self.degraded_host.borrow_mut();
        if degraded.is_none() {
            *degraded = Some(format!("{}: {detail}", path.display()));
        }
    }

    fn refresh_doc_seqno(&self, doc: ArrayMeta, seqno: u64) {
        *self.doc.borrow_mut() = doc;
        self.seqno.set(seqno);
    }

    fn sync_snapshot(&self, mirror: &ConfigMirror<D, MirrorReplicaTag>) {
        *self.snapshot_tags.borrow_mut() = mirror.tags().cloned().collect();
    }

    #[cfg(test)]
    pub(crate) fn contains_disk_replica(&self, part_uuid: PayloadPartUuid) -> bool {
        self.snapshot_tags
            .borrow()
            .iter()
            .any(|t| matches!(t, MirrorReplicaTag::Disk(g) if *g == part_uuid))
    }
}

/// Fallback display path when a dropped host config replica's tag is missing.
pub(super) fn host_path_or_unknown(tag: Option<MirrorReplicaTag>) -> PathBuf {
    match tag {
        Some(MirrorReplicaTag::Host(p)) => p,
        _ => PathBuf::from("<unknown-host-config>"),
    }
}

/// Exclusive serialized guard over [`ConfigManager`]'s tagged [`ConfigMirror`].
///
/// Every replica addition/removal and 2PC commit executes under this guard so
/// replica mutations can never interleave with an in-flight commit. `Drop`
/// unconditionally restores the mirror and refreshes `snapshot_tags` before
/// releasing the underlying `AsyncMutexGuard`.
pub(crate) struct ConfigCommitGuard<'a, D: BlockDev> {
    _lock: AsyncMutexGuard<'a>,
    mgr: &'a ConfigManager<D>,
    state: Option<ConfigMirror<D, MirrorReplicaTag>>,
}

impl<D: BlockDev> Drop for ConfigCommitGuard<'_, D> {
    fn drop(&mut self) {
        if let Some(mirror) = self.state.take() {
            self.mgr.sync_snapshot(&mirror);
            *self.mgr.state.borrow_mut() = Some(mirror);
        }
    }
}

impl<D: BlockDev> ConfigCommitGuard<'_, D> {
    fn mirror_mut(&mut self) -> &mut ConfigMirror<D, MirrorReplicaTag> {
        self.state
            .as_mut()
            .expect("ConfigCommitGuard state live until drop")
    }

    fn sync_snapshot(&self) {
        if let Some(ref mirror) = self.state {
            self.mgr.sync_snapshot(mirror);
        }
    }

    fn retain_state(&mut self, mut keep: impl FnMut(ReplicaId, &MirrorReplicaTag) -> bool) {
        self.mirror_mut()
            .retain_replicas_with_tag(|id, tag| keep(id, tag));
        self.sync_snapshot();
    }

    /// Append a disk metadata partition replica while preserving every
    /// surviving replica's cached A/B slot state. Any existing replica matching
    /// `part_uuid` or `meta_part_uuid` is replaced in place.
    pub(crate) fn add_replica(
        &mut self,
        part_uuid: PayloadPartUuid,
        meta_part_uuid: MetaPartUuid,
        p2_dev: D,
    ) {
        let new_id = ReplicaId::Disk(meta_part_uuid);
        self.retain_state(|id, tag| {
            id != new_id && !matches!(tag, MirrorReplicaTag::Disk(g) if *g == part_uuid)
        });
        self.mirror_mut()
            .push_replica_tagged(p2_dev, new_id, MirrorReplicaTag::Disk(part_uuid));
        self.sync_snapshot();
    }

    /// Remove any disk replica belonging to `part_uuid`.
    pub(crate) fn remove_replica(&mut self, part_uuid: PayloadPartUuid) {
        self.retain_disk_replicas(|g| *g != part_uuid);
    }

    #[cfg(test)]
    pub(super) fn remove_replica_by_id(&mut self, id: ReplicaId) {
        self.mirror_mut().remove_replica_by_id(id);
        self.sync_snapshot();
    }

    /// Retain every host replica and every disk replica whose `part_uuid`
    /// satisfies `keep`.
    pub(crate) fn retain_disk_replicas(&mut self, mut keep: impl FnMut(&PayloadPartUuid) -> bool) {
        self.retain_state(|_, tag| match tag {
            MirrorReplicaTag::Disk(g) => keep(g),
            MirrorReplicaTag::Host(_) => true,
        });
    }

    /// Execute `edit` against the locked [`ConfigMirror`], pruning unhealthy
    /// disk replicas before writing and ejecting any replica whose fatal I/O
    /// failure aborts the write while at least one config replica survives.
    pub(super) async fn commit(
        &mut self,
        hooks: &mut impl CommitHooks,
        mut edit: impl FnMut(&mut ArrayMeta),
    ) -> Result<u64, String> {
        let unhealthy = hooks.unhealthy_disk_guids(&self.mirror_mut().current());
        if !unhealthy.is_empty() {
            self.retain_disk_replicas(|g| !unhealthy.contains(g));
        }

        let doorbell = hooks.doorbell().cloned();

        loop {
            let (doc_before, active_guids) = {
                let mirror = self.mirror_mut();
                let active_guids: Vec<Guid> = mirror
                    .tags()
                    .filter_map(|tag| match tag {
                        MirrorReplicaTag::Disk(g) => Some(g.as_guid()),
                        MirrorReplicaTag::Host(_) => None,
                    })
                    .collect();
                (mirror.current(), active_guids)
            };

            let t0 = Instant::now();
            let outcome =
                commit_mirror_doc(self.mirror_mut(), doorbell.as_ref(), |m| edit(m)).await;
            let us = t0.elapsed().as_micros() as u64;

            let mirror = self
                .state
                .as_mut()
                .expect("ConfigCommitGuard state live until drop");
            let failed_disk_pu = outcome.failed().iter().find_map(|(rep, _)| match rep {
                Some(FailedReplica {
                    id: id @ ReplicaId::Disk(_),
                    ..
                }) => disk_tag_for(mirror, *id),
                _ => None,
            });
            hooks.on_timing(
                &doc_before,
                &active_guids,
                us,
                failed_disk_pu.map(PayloadPartUuid::as_guid),
            );

            let mgr = self.mgr;
            match resolve_config_update_outcome(
                mirror,
                "config commit",
                outcome,
                |mirror, ejected| {
                    mgr.sync_snapshot(mirror);
                    match ejected {
                        EjectedReplica::Disk { part_uuid, .. } => {
                            hooks.on_disk_fatal(&mirror.current(), part_uuid);
                        }
                        EjectedReplica::Host { path, err } => {
                            let detail = err.to_string();
                            mgr.record_degraded_host(path, &detail);
                            hooks.on_host_degraded(path, &detail);
                        }
                    }
                },
            )? {
                MirrorOutcomeAction::Committed { seqno, value: () } => {
                    let committed = mirror.current();
                    mgr.refresh_doc_seqno(committed.clone(), seqno);
                    hooks.on_committed(&committed, seqno);
                    return Ok(seqno);
                }
                MirrorOutcomeAction::Retry => continue,
            }
        }
    }

    /// Atomically add an optional disk metadata replica, execute [`Self::commit`],
    /// and unconditionally roll back the added replica if the commit fails — all
    /// under one guard.
    pub(super) async fn commit_adding_replica(
        &mut self,
        extra: Option<(PayloadPartUuid, MetaPartUuid, D)>,
        hooks: &mut impl CommitHooks,
        edit: impl FnMut(&mut ArrayMeta),
    ) -> Result<u64, String> {
        let added_pu = extra.as_ref().map(|(g, _, _)| *g);
        if let Some((part_uuid, meta_part_uuid, p2_dev)) = extra {
            self.add_replica(part_uuid, meta_part_uuid, p2_dev);
        }
        let res = self.commit(hooks, edit).await;
        if res.is_err()
            && let Some(new_pu) = added_pu
        {
            self.remove_replica(new_pu);
        }
        res
    }
}

/// Run a single 1-phase config commit against `mirror`, waking `doorbell` on
/// completion if provided.
async fn commit_mirror_doc<D: BlockDev, T>(
    mirror: &mut ConfigMirror<D, T>,
    doorbell: Option<&Arc<EventfdDoorbell>>,
    edit: impl FnOnce(&mut ArrayMeta),
) -> ConfigUpdateOutcome<()> {
    match doorbell {
        Some(db) => wake_doorbell(Arc::clone(db), mirror.update_reporting_failed(edit)).await,
        None => mirror.update_reporting_failed(edit).await,
    }
}

/// Build [`MetadataStatus`] from the pool's placement policy and active replicas.
pub(super) fn compute_metadata_status(
    config_placement: ConfigPlacement,
    disk_copies: usize,
    host_path: Option<&Path>,
    intent_log_dir: &Path,
) -> MetadataStatus {
    MetadataStatus {
        config_placement,
        disk_copies,
        host_config_paths: host_path
            .map(|p| vec![p.display().to_string()])
            .unwrap_or_default(),
        intent_dir: Some(intent_log_dir.display().to_string()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::coordinator::boot::drive_to_completion;
    use crate::disk::device::{ReadWrite, open_exclusive_backing};
    use crate::disk::host_config::{CONFIG_IMG_FILENAME, create_or_ensure_config_img};
    use crate::disk::member_format::{commit_gpt_member, find_member_gpt_layout, plan_gpt_member};
    use crate::io::uring_dev::UringReactor;
    use crate::test_support::{make_sparse, tempdir};
    use ferraid_core::blockdev::{AlignedBuf, DevError, UnfilledBuf};
    use ferraid_core::config_store::read_best_with_slot;
    use ferraid_core::file_dev::FileDev;
    use ferraid_core::format::sealed::PAGE_SIZE;
    use ferraid_core::meta::{
        ARRAY_META_FORMAT_VERSION, ConfigPlacement, DEFAULT_IO_ALIGN, MemberMeta, MemberRole,
        MemberState, PoolGuid, PoolName,
    };
    use ferraid_core::parity::{DataSlot, ParityKind};
    use std::os::unix::fs::FileExt;
    use std::path::{Path, PathBuf};
    use std::rc::Rc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[derive(Default)]
    struct NoopCommitHooks;

    impl CommitHooks for NoopCommitHooks {}

    fn format_gpt_fixture(
        pool_name: &str,
        d0_path: &Path,
        p0_path: &Path,
        host_pool_dir: &Path,
    ) -> (ArrayMeta, PathBuf, (PayloadPartUuid, PayloadPartUuid)) {
        make_sparse(d0_path, 32 << 20);
        make_sparse(p0_path, 32 << 20);

        let f0 = open_exclusive_backing::<ReadWrite>(d0_path).unwrap();
        let f1 = open_exclusive_backing::<ReadWrite>(p0_path).unwrap();
        let has_cfg = ConfigPlacement::OnDisk.has_disk_config();
        let plan0 = plan_gpt_member(
            d0_path,
            f0.as_backing_ref(),
            MemberRole::Data,
            has_cfg,
            false,
            pool_name,
        )
        .unwrap();
        let plan1 = plan_gpt_member(
            p0_path,
            f1.as_backing_ref(),
            MemberRole::Parity,
            has_cfg,
            false,
            pool_name,
        )
        .unwrap();
        let fmt0 = commit_gpt_member(d0_path, &f0, &plan0).unwrap();
        let fmt1 = commit_gpt_member(p0_path, &f1, &plan1).unwrap();

        let array_guid = PoolGuid::from_bytes([0xA1; 16]).unwrap();
        let doc = ArrayMeta {
            format_version: ARRAY_META_FORMAT_VERSION,
            config_placement: ConfigPlacement::OnDisk,
            array_guid,
            array_name: PoolName::new(pool_name).unwrap(),
            region_size: 64 * 4096,
            io_align: DEFAULT_IO_ALIGN,
            members: vec![
                MemberMeta::new_data(
                    fmt0.part_uuid,
                    DataSlot::new(0).unwrap(),
                    MemberState::Ok,
                    fmt0.usable_bytes.min(fmt1.usable_bytes),
                    fmt0.meta_part_uuid,
                ),
                MemberMeta::new_parity(
                    fmt1.part_uuid,
                    ParityKind::P,
                    MemberState::Ok,
                    fmt0.usable_bytes.min(fmt1.usable_bytes),
                    0,
                    fmt1.meta_part_uuid,
                    None,
                ),
            ],
        };
        let cfg_img = host_pool_dir.join(CONFIG_IMG_FILENAME);
        create_or_ensure_config_img(&cfg_img).unwrap();
        let host_dev = FileDev::open_locked(&cfg_img).unwrap();
        let m0 = fmt0.meta_part_uuid.unwrap();
        let m1 = fmt1.meta_part_uuid.unwrap();
        smol::block_on(ConfigMirror::format(
            vec![
                (fmt0.meta_slice.unwrap(), ReplicaId::Disk(m0)),
                (fmt1.meta_slice.unwrap(), ReplicaId::Disk(m1)),
                (host_dev, ReplicaId::Host(0)),
            ],
            doc.clone(),
        ))
        .unwrap();
        (doc, cfg_img, (fmt0.part_uuid, fmt1.part_uuid))
    }

    fn p2_slice(path: &Path, dev: &UringDev) -> UringDev {
        let layout = find_member_gpt_layout(path).unwrap().unwrap();
        dev.slice(layout.meta_start.unwrap(), layout.meta_len.unwrap())
            .unwrap()
    }

    async fn test_mgr_commit<D: BlockDev>(
        mgr: &ConfigManager<D>,
        edit: impl FnMut(&mut ArrayMeta),
    ) -> Result<u64, String> {
        let mut guard = mgr.lock().await;
        let mut hooks = NoopCommitHooks;
        guard.commit(&mut hooks, edit).await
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
            let (mirror, rep) = ConfigMirror::assemble_tagged(
                vec![
                    (s0, ReplicaId::Disk(m0), MirrorReplicaTag::Disk(first_guid)),
                    (s1, ReplicaId::Disk(m1), MirrorReplicaTag::Disk(second_guid)),
                    (
                        host_dev,
                        ReplicaId::Host(0),
                        MirrorReplicaTag::Host(cfg_img.clone()),
                    ),
                ],
                Some(&array_guid),
            )
            .await
            .unwrap();
            let doc = mirror.current();
            Rc::new(ConfigManager::new(mirror, None, doc, rep.adopted_seqno))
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
                    if let Some(mm) = m.members.iter_mut().find(|mm| mm.part_uuid == first_guid) {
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
        let p2_len0 = layout0.meta_len.unwrap();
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
            .write_all_at(&decoy_buf, layout0.meta_start.unwrap() + target_slot_off)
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
                .find(|m| m.part_uuid == first_guid)
                .unwrap()
                .state,
            MemberState::Failed
        );
    }

    struct FaultOnWriteDev {
        inner: FileDev,
        writes: Cell<u32>,
        flushes: Cell<u32>,
        fail_on_write: Option<u32>,
        fail_on_flush: Option<u32>,
        on_fail_err: i32,
        transient: bool,
    }

    impl FaultOnWriteDev {
        fn new(inner: FileDev, fail_on_write: Option<u32>, on_fail_err: i32) -> Self {
            Self {
                inner,
                writes: Cell::new(0),
                flushes: Cell::new(0),
                fail_on_write,
                fail_on_flush: None,
                on_fail_err,
                transient: false,
            }
        }

        fn with_flush_fault(inner: FileDev, fail_on_flush: u32, on_fail_err: i32) -> Self {
            Self {
                inner,
                writes: Cell::new(0),
                flushes: Cell::new(0),
                fail_on_write: None,
                fail_on_flush: Some(fail_on_flush),
                on_fail_err,
                transient: false,
            }
        }

        fn transient(mut self) -> Self {
            self.transient = true;
            self
        }
    }

    impl BlockDev for FaultOnWriteDev {
        fn len_bytes(&self) -> u64 {
            self.inner.len_bytes()
        }
        fn io_align(&self) -> u32 {
            self.inner.io_align()
        }
        async fn read_at(&self, offset: u64, buf: &mut UnfilledBuf) -> Result<(), DevError> {
            self.inner.read_at(offset, buf).await
        }
        async fn write_at(&self, offset: u64, buf: &AlignedBuf) -> Result<(), DevError> {
            let n = self.writes.get() + 1;
            self.writes.set(n);
            if self.fail_on_write == Some(n) {
                return Err(DevError::Io {
                    errno: self.on_fail_err,
                    transient: self.transient,
                });
            }
            self.inner.write_at(offset, buf).await
        }
        async fn flush(&self) -> Result<(), DevError> {
            let n = self.flushes.get() + 1;
            self.flushes.set(n);
            if self.fail_on_flush == Some(n) {
                return Err(DevError::Io {
                    errno: self.on_fail_err,
                    transient: self.transient,
                });
            }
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
            .slice(l0.meta_start.unwrap(), l0.meta_len.unwrap())
            .unwrap();
        let s1 = FileDev::open(&p0, true)
            .unwrap()
            .slice(l1.meta_start.unwrap(), l1.meta_len.unwrap())
            .unwrap();
        let host_f = FileDev::open(&cfg_img, true).unwrap();

        let m0 = doc0.members[0].meta_part_uuid.unwrap();
        let m1 = doc0.members[1].meta_part_uuid.unwrap();
        let (mirror, _) = smol::block_on(ConfigMirror::assemble_tagged(
            vec![
                (
                    FaultOnWriteDev::new(s0, None, 0),
                    ReplicaId::Disk(m0),
                    MirrorReplicaTag::Disk(g0),
                ),
                (
                    FaultOnWriteDev::new(s1, None, 0),
                    ReplicaId::Disk(m1),
                    MirrorReplicaTag::Disk(g1),
                ),
                // Fail Phase 1 write on the host replica with EIO.
                (
                    FaultOnWriteDev::new(host_f, Some(1), libc::EIO),
                    ReplicaId::Host(0),
                    MirrorReplicaTag::Host(cfg_img.clone()),
                ),
            ],
            Some(&array_guid),
        ))
        .unwrap();

        let mgr = ConfigManager::new(mirror, None, doc0, 1);

        let res = smol::block_on(test_mgr_commit(&mgr, |m| {
            m.array_name = PoolName::new("tank-commit").unwrap();
        }));

        // Disks succeeded (durable_replicas == 2) while host failed write #1 ->
        // Committed at seqno 2 with host degraded and dropped.
        assert_eq!(res, Ok(2));
        assert_eq!(mgr.disk_replica_count(), 2);
        assert_eq!(mgr.host_replica_count(), 0);
        let deg = mgr.degraded_host().expect("host should be marked degraded");
        assert!(deg.contains(&cfg_img.display().to_string()), "got: {deg}");
        let (committed_doc, committed_seq) = mgr.current();
        assert_eq!(committed_seq, 2);
        assert_eq!(committed_doc.array_name, "tank-commit");
    }

    #[test]
    fn host_failure_mid_commit_survives_emits_degraded_and_flips_single_copy() {
        use crate::coordinator::peek::{CoreSnapshot, PeekHandle, TransitionTracker};
        use ferraid_core::array::ArrayStats;
        use ferraid_proto::rpc::EventKind;
        use ferraid_proto::status::ArrayState;

        let dir = tempdir();
        let d0 = dir.path().join("d0.img");
        let p0 = dir.path().join("p0.img");
        let host_dir = dir.path().join("host_pool");
        std::fs::create_dir_all(&host_dir).unwrap();
        let (doc, cfg_img, (g0, _g1)) = format_gpt_fixture("ext-peer", &d0, &p0, &host_dir);
        let array_guid = doc.array_guid;
        let l0 = find_member_gpt_layout(&d0).unwrap().unwrap();
        let s0 = FileDev::open(&d0, true)
            .unwrap()
            .slice(l0.meta_start.unwrap(), l0.meta_len.unwrap())
            .unwrap();
        let m0 = doc.members[0].meta_part_uuid.unwrap();

        let (mirror, _) = smol::block_on(ConfigMirror::assemble_tagged(
            vec![
                (
                    FaultOnWriteDev::new(s0, None, 0),
                    ReplicaId::Disk(m0),
                    MirrorReplicaTag::Disk(g0),
                ),
                (
                    FaultOnWriteDev::new(
                        FileDev::open(&cfg_img, true).unwrap(),
                        Some(1),
                        libc::EIO,
                    ),
                    ReplicaId::Host(0),
                    MirrorReplicaTag::Host(cfg_img.clone()),
                ),
            ],
            Some(&array_guid),
        ))
        .unwrap();

        let mgr = ConfigManager::new(mirror, None, doc.clone(), 1);
        assert_eq!(mgr.disk_replica_count(), 1);
        assert_eq!(mgr.host_path(), Some(cfg_img.clone()));
        assert!(!mgr.is_single_config_copy());

        let initial_snap = CoreSnapshot::placeholder(
            1,
            Instant::now(),
            &doc,
            1,
            ArrayStats::default(),
            64 * 4096,
            64 << 20,
            compute_metadata_status(ConfigPlacement::OnDisk, 1, Some(&cfg_img), &host_dir),
            false,
        );
        let peek = PeekHandle::new(initial_snap);
        let tracker = TransitionTracker::new(ArrayState::Healthy, 0, 0);
        assert!(peek.snapshot().status.warnings.is_empty());

        let res = smol::block_on(test_mgr_commit(&mgr, |m| {
            m.array_name = PoolName::new("ext-peer-surviving").unwrap();
        }));
        assert_eq!(res, Ok(2));

        let deg = mgr.degraded_host();
        assert!(
            deg.as_deref()
                .is_some_and(|s| s.contains(&cfg_img.display().to_string())),
            "expected degraded host to mention {}, got {deg:?}",
            cfg_img.display()
        );
        assert!(mgr.host_path().is_none());
        assert!(mgr.is_single_config_copy());
        tracker.sync_mirror_degraded(deg, &peek);

        let mut next_snap = (*peek.snapshot()).clone();
        next_snap.status.config_seqno = mgr.current().1;
        next_snap.status.metadata =
            compute_metadata_status(ConfigPlacement::OnDisk, 1, None, &host_dir);
        assert_eq!(next_snap.status.metadata.disk_copies, 1);
        assert!(next_snap.status.metadata.host_config_paths.is_empty());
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
    fn mid_commit_fatal_disk_error_ejects_disk_and_commits_without_double_applying_edit() {
        struct RecordingCommitHooks {
            dead_disks: Vec<PayloadPartUuid>,
        }

        impl CommitHooks for RecordingCommitHooks {
            fn on_disk_fatal(&mut self, _doc: &ArrayMeta, dead_guid: PayloadPartUuid) {
                self.dead_disks.push(dead_guid);
            }
            fn on_host_degraded(&mut self, _path: &Path, _detail: &str) {
                panic!("no host mirror should fail");
            }
        }

        let dir = tempdir();
        let d0 = dir.path().join("d0.img");
        let p0 = dir.path().join("p0.img");
        let host_dir = dir.path().join("host_pool");
        std::fs::create_dir_all(&host_dir).unwrap();
        let (doc0, _cfg_img, (g0, g1)) = format_gpt_fixture("tank", &d0, &p0, &host_dir);
        let array_guid = doc0.array_guid;

        let l0 = find_member_gpt_layout(&d0).unwrap().unwrap();
        let l1 = find_member_gpt_layout(&p0).unwrap().unwrap();
        let s0 = FileDev::open(&d0, true)
            .unwrap()
            .slice(l0.meta_start.unwrap(), l0.meta_len.unwrap())
            .unwrap();
        let s1 = FileDev::open(&p0, true)
            .unwrap()
            .slice(l1.meta_start.unwrap(), l1.meta_len.unwrap())
            .unwrap();

        let m0 = doc0.members[0].meta_part_uuid.unwrap();
        let m1 = doc0.members[1].meta_part_uuid.unwrap();
        let (mirror, _) = smol::block_on(ConfigMirror::assemble_tagged(
            vec![
                // 1-phase commit writes 1 page per replica: write #1 fails fatally on d0.
                (
                    FaultOnWriteDev::new(s0, Some(1), libc::EIO),
                    ReplicaId::Disk(m0),
                    MirrorReplicaTag::Disk(g0),
                ),
                (
                    FaultOnWriteDev::new(s1, None, 0),
                    ReplicaId::Disk(m1),
                    MirrorReplicaTag::Disk(g1),
                ),
            ],
            Some(&array_guid),
        ))
        .unwrap();

        let mgr = ConfigManager::new(mirror, None, doc0, 1);
        let apply_count = AtomicUsize::new(0);
        let mut hooks = RecordingCommitHooks {
            dead_disks: Vec::new(),
        };

        let res = smol::block_on(async {
            let mut guard = mgr.lock().await;
            guard
                .commit(&mut hooks, |m| {
                    apply_count.fetch_add(1, Ordering::Relaxed);
                    m.array_name = PoolName::new("tank-commit").unwrap();
                })
                .await
        });

        assert_eq!(res, Ok(2), "commit with >=1 durable replica must return Ok");
        assert_eq!(
            apply_count.load(Ordering::Relaxed),
            1,
            "edit closure must run only once when commit partially fails"
        );
        assert_eq!(
            hooks.dead_disks,
            vec![g0],
            "fatal disk error must invoke on_disk_fatal for dead replica"
        );
        assert_eq!(mgr.disk_replica_count(), 1);
        assert!(!mgr.contains_disk_replica(g0));
        assert!(mgr.contains_disk_replica(g1));
        let (doc, seqno) = mgr.current();
        assert_eq!(seqno, 2);
        assert_eq!(doc.array_name, "tank-commit");
    }

    #[test]
    fn concurrent_replica_update_vs_in_flight_commit_has_zero_desync() {
        // Gate the first write of replica 0 so a second task racing to remove
        // `g0` must park on `ConfigManager::lock()` until the in-flight commit
        // finishes, keeping `mirror` and `tags` strictly 1:1 with zero desync.
        struct GatedDev {
            inner: FileDev,
            gate_rx: RefCell<Option<smol::channel::Receiver<()>>>,
            started_tx: RefCell<Option<smol::channel::Sender<()>>>,
        }

        impl BlockDev for GatedDev {
            fn len_bytes(&self) -> u64 {
                self.inner.len_bytes()
            }
            fn io_align(&self) -> u32 {
                self.inner.io_align()
            }
            async fn read_at(&self, offset: u64, buf: &mut UnfilledBuf) -> Result<(), DevError> {
                self.inner.read_at(offset, buf).await
            }
            async fn write_at(&self, offset: u64, buf: &AlignedBuf) -> Result<(), DevError> {
                let started_tx = self.started_tx.borrow_mut().take();
                if let Some(tx) = started_tx {
                    let _ = tx.send(()).await;
                }
                let gate_rx = self.gate_rx.borrow_mut().take();
                if let Some(rx) = gate_rx {
                    let _ = rx.recv().await;
                }
                self.inner.write_at(offset, buf).await
            }
            async fn flush(&self) -> Result<(), DevError> {
                self.inner.flush().await
            }
        }

        let dir = tempdir();
        let d0 = dir.path().join("d0.img");
        let p0 = dir.path().join("p0.img");
        let host_dir = dir.path().join("host_pool");
        std::fs::create_dir_all(&host_dir).unwrap();
        let (doc0, cfg_img, (g0, g1)) = format_gpt_fixture("race", &d0, &p0, &host_dir);
        let array_guid = doc0.array_guid;

        let l0 = find_member_gpt_layout(&d0).unwrap().unwrap();
        let l1 = find_member_gpt_layout(&p0).unwrap().unwrap();
        let s0 = FileDev::open(&d0, true)
            .unwrap()
            .slice(l0.meta_start.unwrap(), l0.meta_len.unwrap())
            .unwrap();
        let s1 = FileDev::open(&p0, true)
            .unwrap()
            .slice(l1.meta_start.unwrap(), l1.meta_len.unwrap())
            .unwrap();
        let host_f = FileDev::open(&cfg_img, true).unwrap();

        let (started_tx, started_rx) = smol::channel::bounded(1);
        let (gate_tx, gate_rx) = smol::channel::bounded(1);

        let m0 = doc0.members[0].meta_part_uuid.unwrap();
        let m1 = doc0.members[1].meta_part_uuid.unwrap();
        let (mirror, _) = smol::block_on(ConfigMirror::assemble_tagged(
            vec![
                (
                    GatedDev {
                        inner: s0,
                        gate_rx: RefCell::new(Some(gate_rx)),
                        started_tx: RefCell::new(Some(started_tx)),
                    },
                    ReplicaId::Disk(m0),
                    MirrorReplicaTag::Disk(g0),
                ),
                (
                    GatedDev {
                        inner: s1,
                        gate_rx: RefCell::new(None),
                        started_tx: RefCell::new(None),
                    },
                    ReplicaId::Disk(m1),
                    MirrorReplicaTag::Disk(g1),
                ),
                (
                    GatedDev {
                        inner: host_f,
                        gate_rx: RefCell::new(None),
                        started_tx: RefCell::new(None),
                    },
                    ReplicaId::Host(0),
                    MirrorReplicaTag::Host(cfg_img),
                ),
            ],
            Some(&array_guid),
        ))
        .unwrap();

        let mgr = Rc::new(ConfigManager::new(mirror, None, doc0, 1));

        let exe = Rc::new(smol::LocalExecutor::new());
        smol::block_on(exe.run(async {
            let mgr_commit = Rc::clone(&mgr);
            let commit_task = exe.spawn(async move {
                test_mgr_commit(&mgr_commit, |m| {
                    m.array_name = PoolName::new("race-2").unwrap();
                })
                .await
            });

            // Wait until the commit holds `ConfigCommitGuard` mid-write.
            started_rx.recv().await.unwrap();
            assert!(mgr.commit_in_flight());

            // Spawn a concurrent replica removal while the commit is paused mid-flight.
            let mgr_rm = Rc::clone(&mgr);
            let rm_task = exe.spawn(async move {
                let mut guard = mgr_rm.lock().await;
                guard.remove_replica(g0);
            });

            // Drive pending ticks: `rm_task` must park behind `commit_lock`, so
            // `disk_replica_count()` stays 2 while the commit is in flight.
            while exe.try_tick() {}
            assert_eq!(mgr.disk_replica_count(), 2);

            // Release the commit; both tasks complete in strict serial order.
            gate_tx.send(()).await.unwrap();
            assert_eq!(commit_task.await, Ok(2));
            rm_task.await;

            assert!(!mgr.commit_in_flight());
            assert_eq!(mgr.disk_replica_count(), 1);
            assert!(!mgr.contains_disk_replica(g0));
            assert!(mgr.contains_disk_replica(g1));

            // Subsequent commit succeeds cleanly across the remaining `[g1, host]`
            // replicas and keeps `mirror` tags 1:1 with replicas.
            assert_eq!(
                test_mgr_commit(&mgr, |m| {
                    m.array_name = PoolName::new("race-3").unwrap();
                })
                .await,
                Ok(3)
            );
            let mut guard = mgr.lock().await;
            let mirror = guard.mirror_mut();
            assert_eq!(mirror.total_replicas(), 2);
            assert_eq!(mirror.tags().count(), 2);
            for (_, id, tag) in mirror.replicas_with_tags() {
                assert_eq!(id.is_disk(), matches!(tag, MirrorReplicaTag::Disk(_)));
            }
        }));
    }

    #[test]
    fn simultaneous_fatal_disk_and_host_eio_ejects_disk_and_degrades_host() {
        #[derive(Default)]
        struct CaptureHooks {
            dead_disks: Vec<PayloadPartUuid>,
            degraded_hosts: Vec<PathBuf>,
            committed: Vec<u64>,
        }

        impl CommitHooks for CaptureHooks {
            fn on_disk_fatal(&mut self, _doc: &ArrayMeta, dead_guid: PayloadPartUuid) {
                self.dead_disks.push(dead_guid);
            }
            fn on_host_degraded(&mut self, path: &Path, _detail: &str) {
                self.degraded_hosts.push(path.to_path_buf());
            }
            fn on_committed(&mut self, _doc: &ArrayMeta, seqno: u64) {
                self.committed.push(seqno);
            }
        }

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
            .slice(l0.meta_start.unwrap(), l0.meta_len.unwrap())
            .unwrap();
        let s1 = FileDev::open(&p0, true)
            .unwrap()
            .slice(l1.meta_start.unwrap(), l1.meta_len.unwrap())
            .unwrap();
        let host_f = FileDev::open(&cfg_img, true).unwrap();

        let m0 = doc0.members[0].meta_part_uuid.unwrap();
        let m1 = doc0.members[1].meta_part_uuid.unwrap();
        let (mirror, _) = smol::block_on(ConfigMirror::assemble_tagged(
            vec![
                // Disk 0 fails fatally on write #1.
                (
                    FaultOnWriteDev::new(s0, Some(1), libc::EIO),
                    ReplicaId::Disk(m0),
                    MirrorReplicaTag::Disk(g0),
                ),
                // Disk 1 succeeds (durable_replicas == 1).
                (
                    FaultOnWriteDev::new(s1, None, 0),
                    ReplicaId::Disk(m1),
                    MirrorReplicaTag::Disk(g1),
                ),
                // Host 0 ALSO fails fatally on write #1.
                (
                    FaultOnWriteDev::new(host_f, Some(1), libc::EIO),
                    ReplicaId::Host(0),
                    MirrorReplicaTag::Host(cfg_img.clone()),
                ),
            ],
            Some(&array_guid),
        ))
        .unwrap();

        let mgr = ConfigManager::new(mirror, None, doc0, 1);
        let mut hooks = CaptureHooks::default();
        let apply_count = AtomicUsize::new(0);

        let res = smol::block_on(async {
            let mut guard = mgr.lock().await;
            guard
                .commit(&mut hooks, |m| {
                    apply_count.fetch_add(1, Ordering::Relaxed);
                    m.array_name = PoolName::new("both-fail").unwrap();
                })
                .await
        });

        assert_eq!(res, Ok(2));
        assert_eq!(apply_count.load(Ordering::Relaxed), 1);
        assert_eq!(hooks.dead_disks, vec![g0]);
        assert_eq!(hooks.degraded_hosts, vec![cfg_img.clone()]);
        assert_eq!(hooks.committed, vec![2]);
        assert_eq!(mgr.disk_replica_count(), 1);
        assert!(!mgr.contains_disk_replica(g0));
        assert!(mgr.contains_disk_replica(g1));
        assert_eq!(mgr.host_replica_count(), 0);
        assert!(
            mgr.degraded_host()
                .as_deref()
                .is_some_and(|s| s.contains(&cfg_img.display().to_string()))
        );
        assert_eq!(mgr.current().0.array_name, "both-fail");
        assert_eq!(mgr.current().1, 2);
    }

    #[test]
    fn in_doubt_returns_err_and_commit_adding_replica_rolls_back_on_self_replace_err() {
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
            .slice(l0.meta_start.unwrap(), l0.meta_len.unwrap())
            .unwrap();
        let s1 = FileDev::open(&p0, true)
            .unwrap()
            .slice(l1.meta_start.unwrap(), l1.meta_len.unwrap())
            .unwrap();

        let m0 = doc0.members[0].meta_part_uuid.unwrap();
        let m1 = doc0.members[1].meta_part_uuid.unwrap();

        // 1. InDoubt: d0 writes page #1 then fails flush #2 (flush #1 is assemble
        //    roll_forward) while p0 fails write #1 transiently.
        let (mirror_indoubt, _) = smol::block_on(ConfigMirror::assemble_tagged(
            vec![
                (
                    FaultOnWriteDev::with_flush_fault(s0, 2, libc::EIO),
                    ReplicaId::Disk(m0),
                    MirrorReplicaTag::Disk(g0),
                ),
                (
                    FaultOnWriteDev::new(s1, Some(1), libc::EIO).transient(),
                    ReplicaId::Disk(m1),
                    MirrorReplicaTag::Disk(g1),
                ),
            ],
            Some(&array_guid),
        ))
        .unwrap();
        let mgr_indoubt = ConfigManager::new(mirror_indoubt, None, doc0.clone(), 1);
        let err = smol::block_on(test_mgr_commit(&mgr_indoubt, |m| {
            m.array_name = PoolName::new("indoubt-fail").unwrap();
        }))
        .unwrap_err();
        assert!(
            err.contains("zero durable replicas"),
            "expected InDoubt error, got: {err}"
        );
        assert_eq!(mgr_indoubt.current().1, 1);
        assert_eq!(mgr_indoubt.current().0.array_name, "tank");

        // 2. self_replace commit_adding_replica: g0 is ALREADY in doc0.members
        //    (MemberState::Failed); when commit() fails with zero durable replicas,
        //    commit_adding_replica MUST unconditionally roll back g0's replica.
        let mut doc_failed = doc0;
        doc_failed.members[0].state = MemberState::Failed;
        let host_f = FileDev::open(&cfg_img, true).unwrap();
        let (mirror_self, _) = smol::block_on(ConfigMirror::assemble_tagged(
            vec![(
                FaultOnWriteDev::new(host_f, Some(1), libc::EAGAIN).transient(),
                ReplicaId::Host(0),
                MirrorReplicaTag::Host(cfg_img),
            )],
            Some(&array_guid),
        ))
        .unwrap();
        let mgr_self = ConfigManager::new(mirror_self, None, doc_failed, 1);
        assert_eq!(mgr_self.disk_replica_count(), 0);
        assert!(!mgr_self.contains_disk_replica(g0));

        let s0_retry = FileDev::open(&d0, true)
            .unwrap()
            .slice(l0.meta_start.unwrap(), l0.meta_len.unwrap())
            .unwrap();
        let failing_self_p2 = FaultOnWriteDev::new(s0_retry, Some(1), libc::EAGAIN).transient();
        let res = smol::block_on(async {
            let mut guard = mgr_self.lock().await;
            let mut hooks = NoopCommitHooks;
            guard
                .commit_adding_replica(Some((g0, m0, failing_self_p2)), &mut hooks, |m| {
                    m.members[0].state = MemberState::Ok;
                })
                .await
        });
        assert!(
            res.is_err(),
            "transient error across all replicas must fail commit"
        );
        assert_eq!(
            mgr_self.disk_replica_count(),
            0,
            "self_replace commit failure must roll back added disk replica"
        );
        assert!(!mgr_self.contains_disk_replica(g0));
        assert_eq!(mgr_self.host_replica_count(), 1);
        assert_eq!(mgr_self.current().0.members[0].state, MemberState::Failed);
    }

    #[test]
    fn fatal_eio_on_newly_added_spare_passes_committed_doc_to_on_disk_fatal() {
        use ferraid_core::disk_ref::DiskRef;

        #[derive(Default)]
        struct CaptureSpareHooks {
            fatal_lookups: Vec<(PayloadPartUuid, Option<DiskRef>)>,
            committed: Vec<u64>,
        }

        impl CommitHooks for CaptureSpareHooks {
            fn on_disk_fatal(&mut self, doc: &ArrayMeta, dead_guid: PayloadPartUuid) {
                let dref = doc
                    .members_with_refs()
                    .find(|(m, _)| m.part_uuid == dead_guid)
                    .map(|(_, dref)| dref);
                self.fatal_lookups.push((dead_guid, dref));
            }
            fn on_host_degraded(&mut self, _path: &Path, _detail: &str) {
                panic!("no host mirror should fail");
            }
            fn on_committed(&mut self, _doc: &ArrayMeta, seqno: u64) {
                self.committed.push(seqno);
            }
        }

        let dir = tempdir();
        let d0 = dir.path().join("d0.img");
        let p0 = dir.path().join("p0.img");
        let host_dir = dir.path().join("host_pool");
        std::fs::create_dir_all(&host_dir).unwrap();
        let (doc0, _cfg_img, (_g0, g1)) = format_gpt_fixture("tank", &d0, &p0, &host_dir);
        let array_guid = doc0.array_guid;

        let l1 = find_member_gpt_layout(&p0).unwrap().unwrap();
        let s1 = FileDev::open(&p0, true)
            .unwrap()
            .slice(l1.meta_start.unwrap(), l1.meta_len.unwrap())
            .unwrap();
        let m1 = doc0.members[1].meta_part_uuid.unwrap();

        // Start with only `p0` active (simulating `d0` already failed and its
        // config replica dropped prior to `ReplaceJob` committing a fresh spare).
        let (mirror, _) = smol::block_on(ConfigMirror::assemble_tagged(
            vec![(
                FaultOnWriteDev::new(s1, None, 0),
                ReplicaId::Disk(m1),
                MirrorReplicaTag::Disk(g1),
            )],
            Some(&array_guid),
        ))
        .unwrap();
        let mut doc_failed = doc0;
        doc_failed.members[0].state = MemberState::Failed;
        let mgr = ConfigManager::new(mirror, None, doc_failed, 1);

        // Fresh spare with brand-new PayloadPartUuid + MetaPartUuid absent from
        // `doc_before`: write #1 fails fatally with EIO while `p0` commits
        // durably (`durable_replicas == 1`).
        let spare_p2 = dir.path().join("spare_p2.img");
        make_sparse(
            &spare_p2,
            ferraid_core::format::config_page::CONFIG_MIN_BYTES,
        );
        let new_pu = PayloadPartUuid::try_new(Guid([0xEE; 16])).unwrap();
        let new_mu = MetaPartUuid::try_new(Guid([0xEF; 16])).unwrap();
        let failing_spare =
            FaultOnWriteDev::new(FileDev::open(&spare_p2, true).unwrap(), Some(1), libc::EIO);

        let mut hooks = CaptureSpareHooks::default();
        let res = smol::block_on(async {
            let mut guard = mgr.lock().await;
            guard
                .commit_adding_replica(Some((new_pu, new_mu, failing_spare)), &mut hooks, |m| {
                    m.members[0].part_uuid = new_pu;
                    m.members[0].meta_part_uuid = Some(new_mu);
                    m.members[0].state = MemberState::Ok;
                })
                .await
        });

        assert_eq!(res, Ok(2));
        assert_eq!(hooks.committed, vec![2]);
        assert_eq!(
            hooks.fatal_lookups,
            vec![(new_pu, Some(DiskRef::Data(0)))],
            "on_disk_fatal must receive committed doc so newly-added spare resolves to DiskRef::Data(0)"
        );
        assert_eq!(mgr.disk_replica_count(), 1);
        assert!(!mgr.contains_disk_replica(new_pu));
        assert!(mgr.contains_disk_replica(g1));
        let (committed_doc, committed_seq) = mgr.current();
        assert_eq!(committed_seq, 2);
        assert_eq!(committed_doc.member(new_pu).unwrap().state, MemberState::Ok);
    }

    #[test]
    fn config_manager_disk_ejection_and_last_replica_errors_without_panic() {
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
            .slice(l0.meta_start.unwrap(), l0.meta_len.unwrap())
            .unwrap();
        let s1 = FileDev::open(&p0, true)
            .unwrap()
            .slice(l1.meta_start.unwrap(), l1.meta_len.unwrap())
            .unwrap();
        let m0 = doc0.members[0].meta_part_uuid.unwrap();
        let m1 = doc0.members[1].meta_part_uuid.unwrap();

        // 1. Fatal disk error with a surviving peer ejects the dead disk and commits at seqno 2.
        #[derive(Default)]
        struct CaptureFatalHooks {
            dead: Vec<PayloadPartUuid>,
        }
        impl CommitHooks for CaptureFatalHooks {
            fn on_disk_fatal(&mut self, _doc: &ArrayMeta, dead_guid: PayloadPartUuid) {
                self.dead.push(dead_guid);
            }
        }
        let (mirror_peer, _) = smol::block_on(ConfigMirror::assemble_tagged(
            vec![
                (
                    FaultOnWriteDev::new(s0, Some(1), libc::EIO),
                    ReplicaId::Disk(m0),
                    MirrorReplicaTag::Disk(g0),
                ),
                (
                    FaultOnWriteDev::new(s1, None, 0),
                    ReplicaId::Disk(m1),
                    MirrorReplicaTag::Disk(g1),
                ),
            ],
            Some(&array_guid),
        ))
        .unwrap();
        let mgr_peer = ConfigManager::new(mirror_peer, None, doc0.clone(), 1);
        let mut hooks = CaptureFatalHooks::default();
        let res = smol::block_on(async {
            let mut guard = mgr_peer.lock().await;
            guard
                .commit(&mut hooks, |m| {
                    m.array_name = PoolName::new("disk-ejected").unwrap();
                })
                .await
        });
        assert_eq!(res, Ok(2));
        assert_eq!(hooks.dead, vec![g0]);
        assert_eq!(mgr_peer.disk_replica_count(), 1);
        assert!(!mgr_peer.contains_disk_replica(g0));
        assert!(mgr_peer.contains_disk_replica(g1));
        assert_eq!(mgr_peer.current().0.array_name, "disk-ejected");

        // 2. Last surviving disk replica failing fatally returns Err without panic.
        let s1_last = FileDev::open(&p0, true)
            .unwrap()
            .slice(l1.meta_start.unwrap(), l1.meta_len.unwrap())
            .unwrap();
        let (mirror_last_disk, _) = smol::block_on(ConfigMirror::assemble_tagged(
            vec![(
                FaultOnWriteDev::new(s1_last, Some(1), libc::EIO),
                ReplicaId::Disk(m1),
                MirrorReplicaTag::Disk(g1),
            )],
            Some(&array_guid),
        ))
        .unwrap();
        let mgr_last_disk = ConfigManager::new(mirror_last_disk, None, doc0.clone(), 1);
        let err_disk = smol::block_on(test_mgr_commit(&mgr_last_disk, |m| {
            m.array_name = PoolName::new("last-disk-fail").unwrap();
        }))
        .unwrap_err();
        assert!(!err_disk.is_empty());
        assert_eq!(mgr_last_disk.current().1, 1);

        // 3. Last surviving host replica failing fatally returns Err without panic.
        let host_f = FileDev::open(&cfg_img, true).unwrap();
        let (mirror_last_host, _) = smol::block_on(ConfigMirror::assemble_tagged(
            vec![(
                FaultOnWriteDev::new(host_f, Some(1), libc::EIO),
                ReplicaId::Host(0),
                MirrorReplicaTag::Host(cfg_img),
            )],
            Some(&array_guid),
        ))
        .unwrap();
        let mgr_last_host = ConfigManager::new(mirror_last_host, None, doc0, 1);
        let err_host = smol::block_on(test_mgr_commit(&mgr_last_host, |m| {
            m.array_name = PoolName::new("last-host-fail").unwrap();
        }))
        .unwrap_err();
        assert!(!err_host.is_empty());
        assert_eq!(mgr_last_host.current().1, 1);
    }
}
