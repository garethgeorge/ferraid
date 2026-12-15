//! Pure config-mirror persistence owned by the coordinator: [`ConfigManager`].
//!
//! Holds ONLY:
//! - the serialized `AsyncMutex` + `ConfigMirror` (taken out of its `RefCell`
//!   across `.await`s while keeping `mirror_guids` and `host_paths` intact and
//!   lock-free);
//! - `mirror_guids` kept 1:1 parallel with `mirror`'s disk vector so
//!   `retain_replicas` / `add_replica` / `remove_replica` keep surviving
//!   disks' cached slot states (`disk.slot`) warm across commits;
//! - `host_paths` kept 1:1 parallel with `mirror.hosts()` + `degraded_hosts`
//!   for lock-free `is_single_config_copy()`, `metadata_status()`, and
//!   `ConfigMirrorDegraded` reporting;
//! - committed `(ArrayMeta, seqno)` cache for lock-free snapshot builds.
//!
//! Runtime member tracking and `CoordState::commit_config` live on `CoordState`.

use std::cell::RefCell;
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use ferraid_core::async_mutex::AsyncMutex;
use ferraid_core::blockdev::BlockDev;
use ferraid_core::config_store::{ConfigMirror, ConfigStoreError, FailedReplica};
use ferraid_core::dev_adapters::WindowedDev;
use ferraid_core::meta::{ArrayMeta, Guid, MetadataMode};
use ferraid_core::meta_region::MetaGeometry;
use ferraid_proto::status::MetadataStatus;

use super::mailbox::{EventfdDoorbell, wake_doorbell};
use crate::disk::discovery::UringSlice;
use crate::disk::host_config::PosixHostConfigStore;
use crate::io::uring_dev::UringDev;

pub(super) type Mirror = ConfigMirror<WindowedDev<UringDev>, PosixHostConfigStore>;

pub(crate) struct ConfigManager {
    pub(super) commit_lock: AsyncMutex,
    mirror: RefCell<Option<Mirror>>,
    /// Kept 1:1 aligned with `mirror`'s disk vector and NEVER taken across
    /// `.await`, so `disk_replica_count()` stays lock-free and accurate even
    /// while a commit is in flight.
    mirror_guids: RefCell<Vec<Guid>>,
    /// Kept 1:1 aligned with `mirror.hosts()` and NEVER taken across `.await`,
    /// so `host_replica_count()`, `total_replica_count()`, and `host_paths()`
    /// stay lock-free even while a commit is in flight.
    host_paths: RefCell<Vec<PathBuf>>,
    /// Peer host replicas dropped at boot or mid-commit due to IO errors.
    degraded_hosts: RefCell<Vec<(PathBuf, String)>>,
    cache: RefCell<(ArrayMeta, u64)>,
}

impl ConfigManager {
    pub(crate) fn new(
        mirror: Mirror,
        mirror_guids: Vec<Guid>,
        host_paths: Vec<PathBuf>,
        degraded_hosts: Vec<(PathBuf, String)>,
        doc: ArrayMeta,
        seqno: u64,
    ) -> Self {
        assert_eq!(
            mirror.disk_count(),
            mirror_guids.len(),
            "ConfigManager::new requires 1:1 mirror disk_count and mirror_guids"
        );
        assert_eq!(
            mirror.host_count(),
            host_paths.len(),
            "ConfigManager::new requires 1:1 mirror host_count and host_paths"
        );
        Self {
            commit_lock: AsyncMutex::new(),
            mirror: RefCell::new(Some(mirror)),
            mirror_guids: RefCell::new(mirror_guids),
            host_paths: RefCell::new(host_paths),
            degraded_hosts: RefCell::new(degraded_hosts),
            cache: RefCell::new((doc, seqno)),
        }
    }

    /// The cached committed document + seqno (lock-free).
    pub(crate) fn current(&self) -> (ArrayMeta, u64) {
        self.cache.borrow().clone()
    }

    pub(crate) fn commit_in_flight(&self) -> bool {
        self.mirror.borrow().is_none()
    }

    /// Number of active on-disk config replicas (lock-free).
    pub(crate) fn disk_replica_count(&self) -> usize {
        self.mirror_guids.borrow().len()
    }

    /// Number of active peer host config replicas (lock-free).
    pub(crate) fn host_replica_count(&self) -> usize {
        self.host_paths.borrow().len()
    }

    /// Total active config replicas across disk partitions and host peers (lock-free).
    pub(crate) fn total_replica_count(&self) -> usize {
        self.disk_replica_count() + self.host_replica_count()
    }

    /// Active peer host pool directories aligned 1:1 with `mirror.hosts()`.
    pub(crate) fn host_paths(&self) -> Vec<PathBuf> {
        self.host_paths.borrow().clone()
    }

    /// Host replicas dropped at boot or runtime commit with failure descriptions.
    pub(crate) fn degraded_hosts(&self) -> Vec<(PathBuf, String)> {
        self.degraded_hosts.borrow().clone()
    }

    pub(crate) fn record_degraded_host(&self, path: PathBuf, detail: String) {
        let mut degraded = self.degraded_hosts.borrow_mut();
        if let Some((_, existing)) = degraded.iter_mut().find(|(p, _)| *p == path) {
            *existing = detail;
        } else {
            degraded.push((path, detail));
        }
    }

    /// Lock-free `SingleConfigCopy` check for snapshots.
    pub(crate) fn is_single_config_copy(&self) -> bool {
        self.total_replica_count() <= 1
    }

    /// Append a disk replica to `mirror` + `mirror_guids` while preserving
    /// every surviving disk's cached `slot` state. If `guid` is already present,
    /// replaces it without disturbing sibling disks.
    pub(crate) fn add_replica(
        &self,
        guid: Guid,
        slice: &UringSlice,
        geom: MetaGeometry,
    ) -> Result<(), String> {
        let win = slice
            .to_window()
            .map_err(|e| format!("config window build failed: {e}"))?;
        let mut mirror_slot = self.mirror.borrow_mut();
        let Some(ref mut mirror) = *mirror_slot else {
            return Err("config mirror unavailable (commit in flight)".into());
        };
        let mut guids = self.mirror_guids.borrow_mut();
        if guids.contains(&guid) {
            let flags: Vec<bool> = guids.iter().map(|&g| g != guid).collect();
            mirror.retain_disks(|i| flags[i]);
            guids.retain(|&g| g != guid);
        }
        mirror.push_disk(win, geom);
        guids.push(guid);
        debug_assert_eq!(mirror.disk_count(), guids.len());
        Ok(())
    }

    /// Remove `guid` from `mirror` + `mirror_guids`, preserving cached `slot`
    /// state on all surviving disks.
    pub(crate) fn remove_replica(&self, guid: Guid) {
        self.retain_replicas(|&g| g != guid);
    }

    /// Filter `mirror` + `mirror_guids` in lockstep, preserving cached `slot`
    /// state on all retained disks.
    pub(crate) fn retain_replicas(&self, mut keep: impl FnMut(&Guid) -> bool) {
        let mut mirror_slot = self.mirror.borrow_mut();
        let Some(ref mut mirror) = *mirror_slot else {
            return;
        };
        let mut guids = self.mirror_guids.borrow_mut();
        retain_mirror_with_guids(mirror, &mut guids, |g| keep(g));
    }

    // ---- Narrow helpers used only by `CoordState::commit_config` -----------

    pub(super) fn take_mirror(&self) -> Option<Mirror> {
        self.mirror.borrow_mut().take()
    }

    pub(super) fn restore_mirror_with_state(
        &self,
        mirror: Mirror,
        guids: Vec<Guid>,
        host_paths: Vec<PathBuf>,
    ) {
        debug_assert_eq!(mirror.disk_count(), guids.len());
        debug_assert_eq!(mirror.host_count(), host_paths.len());
        *self.mirror_guids.borrow_mut() = guids;
        *self.host_paths.borrow_mut() = host_paths;
        *self.mirror.borrow_mut() = Some(mirror);
    }

    pub(super) fn set_mirror_guids(&self, guids: Vec<Guid>) {
        *self.mirror_guids.borrow_mut() = guids;
    }

    pub(super) fn set_host_paths(&self, host_paths: Vec<PathBuf>) {
        *self.host_paths.borrow_mut() = host_paths;
    }

    pub(super) fn mirror_guids_snapshot(&self) -> Vec<Guid> {
        self.mirror_guids.borrow().clone()
    }

    pub(super) fn host_paths_snapshot(&self) -> Vec<PathBuf> {
        self.host_paths.borrow().clone()
    }

    pub(super) fn refresh_doc_seqno(&self, doc: ArrayMeta, seqno: u64) {
        *self.cache.borrow_mut() = (doc, seqno);
    }
}

pub(super) fn retain_mirror_with_guids<D: BlockDev>(
    mirror: &mut ConfigMirror<WindowedDev<D>, PosixHostConfigStore>,
    guids: &mut Vec<Guid>,
    mut keep: impl FnMut(&Guid) -> bool,
) {
    let flags: Vec<bool> = guids.iter().map(&mut keep).collect();
    mirror.retain_disks(|i| flags[i]);
    let mut i = 0usize;
    guids.retain(|_| {
        let k = flags[i];
        i += 1;
        k
    });
    debug_assert_eq!(mirror.disk_count(), guids.len());
}

/// Execute one doorbell-aware `update_reporting_failed` against `mirror`.
pub(super) async fn commit_mirror_doc<D: BlockDev>(
    mirror: &mut ConfigMirror<WindowedDev<D>, PosixHostConfigStore>,
    doorbell: Option<&Arc<EventfdDoorbell>>,
    mut edit: impl FnMut(&mut ArrayMeta),
) -> Result<u64, (Option<FailedReplica>, ConfigStoreError)> {
    match doorbell {
        Some(db) => {
            wake_doorbell(Arc::clone(db), mirror.update_reporting_failed(|m| edit(m))).await
        }
        None => mirror.update_reporting_failed(|m| edit(m)).await,
    }
}

/// Shared retry + Phase-2-partial-commit guard used by [`super::CoordState::commit_config`].
#[allow(clippy::too_many_arguments)]
pub(super) async fn drive_commit_retry_loop<D: BlockDev>(
    mut get_unhealthy: impl FnMut(&ArrayMeta) -> BTreeSet<Guid>,
    mut take_mirror: impl FnMut() -> Option<(
        ConfigMirror<WindowedDev<D>, PosixHostConfigStore>,
        Vec<Guid>,
        Vec<PathBuf>,
    )>,
    mut retain_active: impl FnMut(
        &mut ConfigMirror<WindowedDev<D>, PosixHostConfigStore>,
        &mut Vec<Guid>,
        &BTreeSet<Guid>,
    ),
    mut restore_mirror: impl FnMut(
        ConfigMirror<WindowedDev<D>, PosixHostConfigStore>,
        Vec<Guid>,
        Vec<PathBuf>,
    ),
    doorbell: Option<&Arc<EventfdDoorbell>>,
    mut on_timing: impl FnMut(&ArrayMeta, &[Guid], u64, Option<Guid>),
    mut on_fatal_disk: impl FnMut(&ArrayMeta, Guid),
    mut on_host_degraded: impl FnMut(PathBuf, String),
    mut on_committed: impl FnMut(&ArrayMeta, u64),
    mut edit: impl FnMut(&mut ArrayMeta),
) -> Result<u64, String> {
    loop {
        let Some((mut mirror, mut active_guids, mut active_hosts)) = take_mirror() else {
            return Err("config mirror unavailable (internal error)".into());
        };
        let doc_snapshot = mirror.current();
        let unhealthy = get_unhealthy(&doc_snapshot);
        retain_active(&mut mirror, &mut active_guids, &unhealthy);

        let prev_seqno = mirror.seqno();
        if active_guids.is_empty() && active_hosts.is_empty() {
            restore_mirror(mirror, active_guids, active_hosts);
            return Err("config update failed: no active config replicas remain".into());
        }

        let t0 = Instant::now();
        let res = commit_mirror_doc(&mut mirror, doorbell, |m| edit(m)).await;
        let us = t0.elapsed().as_micros() as u64;
        let failed_guid = res.as_ref().err().and_then(|(rep, _)| match rep {
            Some(FailedReplica::Disk(i)) => active_guids.get(*i).copied(),
            _ => None,
        });
        on_timing(&doc_snapshot, &active_guids, us, failed_guid);

        match res {
            Ok(seqno) => {
                on_committed(&mirror.current(), seqno);
                restore_mirror(mirror, active_guids, active_hosts);
                return Ok(seqno);
            }
            Err((Some(FailedReplica::Disk(idx)), ConfigStoreError::Dev(e))) if e.is_fatal() => {
                let dead_guid = active_guids[idx];
                on_fatal_disk(&doc_snapshot, dead_guid);
                retain_mirror_with_guids(&mut mirror, &mut active_guids, |&g| g != dead_guid);
                if mirror.seqno() > prev_seqno {
                    let seqno = mirror.seqno();
                    log::warn!(
                        "config commit hit fatal error on member {dead_guid} ({e}) after \
                         Phase 2 committed seqno {seqno}; dropped failed replica without \
                         re-applying edit"
                    );
                    on_committed(&mirror.current(), seqno);
                    restore_mirror(mirror, active_guids, active_hosts);
                    return Ok(seqno);
                }
                log::warn!(
                    "config commit failed fatally on member {dead_guid} during Phase 1 ({e}); \
                     dropping failed replica and retrying"
                );
                restore_mirror(mirror, active_guids, active_hosts);
                continue;
            }
            Err((Some(FailedReplica::Host(idx)), ConfigStoreError::Dev(e)))
                if active_guids.len() + active_hosts.len() > 1 =>
            {
                let path = active_hosts.remove(idx);
                mirror.retain_hosts(|i| i != idx);
                on_host_degraded(path.clone(), format!("{e}"));
                if mirror.seqno() > prev_seqno {
                    let seqno = mirror.seqno();
                    log::warn!(
                        "config commit failed on host replica {} ({e}) after \
                         Phase 2 committed seqno {seqno}; dropped degraded host replica \
                         without re-applying edit",
                        path.display()
                    );
                    on_committed(&mirror.current(), seqno);
                    restore_mirror(mirror, active_guids, active_hosts);
                    return Ok(seqno);
                }
                log::warn!(
                    "config commit failed on host replica {} during Phase 1 ({e}); \
                     dropping degraded host replica and retrying",
                    path.display()
                );
                restore_mirror(mirror, active_guids, active_hosts);
                continue;
            }
            Err((_, e)) => {
                if mirror.seqno() > prev_seqno {
                    on_committed(&mirror.current(), mirror.seqno());
                }
                restore_mirror(mirror, active_guids, active_hosts);
                return Err(format!("config update failed: {e}"));
            }
        }
    }
}

/// Shared calculation for [`MetadataStatus`] used by both boot placeholder
/// snapshots and [`super::CoordState::metadata_status`].
pub(super) fn compute_metadata_status(
    mode: MetadataMode,
    disk_replicas: usize,
    host_paths: &[PathBuf],
    intent_log_dir: Option<&Path>,
) -> MetadataStatus {
    match mode {
        MetadataMode::Gpt => MetadataStatus::Gpt {
            copies: disk_replicas + host_paths.len(),
            intent_dir: intent_log_dir.map(|p| p.display().to_string()),
        },
        MetadataMode::External => {
            let meta_dir = intent_log_dir
                .map(|p| p.display().to_string())
                .unwrap_or_default();
            let backup_paths: Vec<String> = host_paths
                .iter()
                .skip(1)
                .map(|p| p.display().to_string())
                .collect();
            MetadataStatus::External {
                meta_dir,
                config_copies: host_paths.len(),
                backup_paths,
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::coordinator::boot::drive_to_completion;
    use crate::disk::device::open_locked_rw;
    use crate::disk::member_format::{
        MemberFormatMode, find_member_gpt_layout, format_member_disk, generate_guid,
        geometry_from_anchor, intent_params_with_epoch,
    };
    use crate::io::uring_dev::UringReactor;
    use crate::test_support::{make_sparse, tempdir};
    use ferraid_core::blockdev::{AlignedBuf, DevError};
    use ferraid_core::file_dev::FileDev;
    use ferraid_core::meta::{
        ARRAY_META_FORMAT_VERSION, MemberMeta, MemberRole, MemberState, ParityScheme,
    };
    use ferraid_core::meta_region::probe_anchor;
    use std::os::unix::fs::FileExt;
    use std::path::{Path, PathBuf};
    use std::rc::Rc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    fn format_gpt_fixture(
        name: &str,
        d0: &Path,
        p0: &Path,
        host_config_dir: &Path,
    ) -> (Guid, Guid, Guid) {
        let file_len = 64u64 << 20;
        let granule = 4096;
        let region = 64 << 10;
        for p in [d0, p0] {
            make_sparse(p, file_len);
        }

        let array_guid = generate_guid().unwrap();
        let d0_guid = generate_guid().unwrap();
        let p0_guid = generate_guid().unwrap();

        let d0_lock = open_locked_rw(d0).unwrap();
        let d0_fmt = format_member_disk(
            d0,
            &d0_lock,
            MemberRole::Data,
            MemberFormatMode::Gpt {
                adopt: false,
                pool_name: name,
                array_guid,
                disk_guid: d0_guid,
                intent: None,
            },
        )
        .unwrap()
        .into_gpt()
        .unwrap();
        drop(d0_lock);

        let iparams = intent_params_with_epoch(array_guid.uuid16(), region, d0_fmt.p1_len, 0);
        let p0_lock = open_locked_rw(p0).unwrap();
        let p0_fmt = format_member_disk(
            p0,
            &p0_lock,
            MemberRole::Parity,
            MemberFormatMode::Gpt {
                adopt: false,
                pool_name: name,
                array_guid,
                disk_guid: p0_guid,
                intent: Some(&iparams),
            },
        )
        .unwrap()
        .into_gpt()
        .unwrap();
        drop(p0_lock);
        assert_eq!(d0_fmt.p1_len, p0_fmt.p1_len);

        let meta = ArrayMeta {
            format_version: ARRAY_META_FORMAT_VERSION,
            metadata_mode: MetadataMode::Gpt,
            parity_scheme: ParityScheme::Native,
            array_guid,
            array_name: name.to_string(),
            granule_size: granule,
            region_size: region,
            members: vec![
                MemberMeta {
                    guid: d0_guid,
                    name: "d0".into(),
                    role: MemberRole::Data,
                    state: MemberState::Ok,
                    usable_bytes: d0_fmt.p1_len,
                    io_offset: 0,
                    slot: None,
                    parity_epoch: 0,
                    tail_geom: Some(d0_fmt.p2_geom),
                    identity: Some(d0_fmt.identity),
                },
                MemberMeta {
                    guid: p0_guid,
                    name: "p0".into(),
                    role: MemberRole::Parity,
                    state: MemberState::Ok,
                    usable_bytes: p0_fmt.p1_len,
                    io_offset: 0,
                    slot: None,
                    parity_epoch: 0,
                    tail_geom: Some(p0_fmt.p2_geom),
                    identity: Some(p0_fmt.identity),
                },
            ],
            replacements: Vec::new(),
            lineage: Vec::new(),
        };
        meta.validate().unwrap();

        let store = PosixHostConfigStore::in_base_dir(host_config_dir, array_guid);
        smol::block_on(ConfigMirror::format(
            vec![
                (d0_fmt.p2_window, d0_fmt.p2_geom),
                (p0_fmt.p2_window, p0_fmt.p2_geom),
            ],
            vec![store],
            meta,
        ))
        .unwrap();
        (array_guid, d0_guid, p0_guid)
    }

    fn p2_slice(path: &Path, dev: &UringDev) -> UringSlice {
        let layout = find_member_gpt_layout(path).unwrap().expect("GPT present");
        UringSlice::new(dev.clone(), layout.p2_start, layout.p2_len)
    }

    async fn test_mgr_commit(
        mgr: &ConfigManager,
        mut edit: impl FnMut(&mut ArrayMeta),
    ) -> Result<u64, String> {
        let _guard = mgr.commit_lock.lock().await;
        drive_commit_retry_loop(
            |_| BTreeSet::new(),
            || {
                let m = mgr.take_mirror()?;
                let g = mgr.mirror_guids_snapshot();
                let h = mgr.host_paths_snapshot();
                Some((m, g, h))
            },
            |m, g, unhealthy| retain_mirror_with_guids(m, g, |guid| !unhealthy.contains(guid)),
            |m, g, h| mgr.restore_mirror_with_state(m, g, h),
            None,
            |_, _, _, _| {},
            |_, dead_guid| {
                let _ = dead_guid;
            },
            |path, detail| mgr.record_degraded_host(path, detail),
            |doc, seqno| *mgr.cache.borrow_mut() = (doc.clone(), seqno),
            |m| edit(m),
        )
        .await
    }

    #[test]
    fn config_manager_serializes_commits_and_keeps_disk_slots_warm() {
        let dir = tempdir();
        let pools_dir = dir.path().join("pools");
        let d0 = dir.path().join("d0.img");
        let p0 = dir.path().join("p0.img");
        let (_, _, _) = format_gpt_fixture("tank", &d0, &p0, &pools_dir);

        let reactor = UringReactor::new(64).unwrap();
        let exe = Rc::new(smol::LocalExecutor::new());

        let (dev0, dev1) = (
            UringDev::open(&d0, reactor.clone()).unwrap(),
            UringDev::open(&p0, reactor.clone()).unwrap(),
        );
        let s0 = p2_slice(&d0, &dev0);
        let s1 = p2_slice(&p0, &dev1);
        let (mgr, first_guid, w0_for_probe) = drive_to_completion(&exe, &reactor, async move {
            let w0 = s0.to_window().unwrap();
            let w1 = s1.to_window().unwrap();
            let a0 = probe_anchor(&w0).await.unwrap().unwrap();
            let a1 = probe_anchor(&w1).await.unwrap().unwrap();
            let g0 = geometry_from_anchor(s0.len, &a0).unwrap();
            let g1 = geometry_from_anchor(s1.len, &a1).unwrap();
            let (mirror, rep) =
                ConfigMirror::assemble(vec![(w0, g0), (w1, g1)], vec![], Some(&a0.array_guid))
                    .await
                    .unwrap();
            let doc = mirror.current();
            let mgr = Rc::new(ConfigManager::new(
                mirror,
                vec![a0.disk_guid, a1.disk_guid],
                Vec::new(),
                Vec::new(),
                doc,
                rep.adopted_seqno,
            ));
            (mgr, a0.disk_guid, (g0, a0.array_guid))
        })
        .unwrap();

        let mgr_a = mgr.clone();
        let mgr_b = mgr.clone();
        let exe_inner = exe.clone();
        let (r1, r2) = drive_to_completion(&exe, &reactor, async move {
            let t1 = exe_inner.spawn(async move {
                test_mgr_commit(&mgr_a, |m| {
                    m.array_name = "tank-renamed".into();
                })
                .await
            });
            let t2 = exe_inner.spawn(async move {
                test_mgr_commit(&mgr_b, |m| {
                    for mm in &mut m.members {
                        if mm.guid == first_guid {
                            mm.state = MemberState::Failed;
                        }
                    }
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

        // After 2 commits (`seqno 1 -> 2 (slot 0) -> 3 (slot 1)`), cached
        // `disk.slot` is `Some(committed_slot = 1, seqno = 3)`. Stage a valid
        // forged seqno-4 (`decoy`) config image into slot 0 of `d0` ONLY (leaving
        // `p0` at seqno 3).
        // If `disk_slots` stayed warm (`committed_slot = 1`), committing
        // `seqno 4` writes straight to `1 - 1 = slot 0` WITHOUT probing slots,
        // cleanly overwriting the decoy with `"tank-warm"` (`seqno 4`).
        // Had `set_disks` cleared `disk.slot` to `None`, lazy probing would see
        // `d0` slot 0 = seqno 4 vs `p0` = seqno 3 and fail (`Diverged`).
        let (g0_geom, array_guid) = w0_for_probe;
        let layout0 = find_member_gpt_layout(&d0).unwrap().unwrap();
        let scratch_path = dir.path().join("decoy_p2.img");
        make_sparse(&scratch_path, layout0.p2_len);
        let scratch_win = WindowedDev::new(
            FileDev::open(&scratch_path, true).unwrap(),
            0,
            layout0.p2_len,
        )
        .unwrap();
        let mut decoy_base = mgr.current().0;
        decoy_base.array_name = "decoy-pre".into();
        let decoy_mirror = smol::block_on(ConfigMirror::format(
            vec![(scratch_win, g0_geom)],
            Vec::<ferraid_core::config_store::NoHost>::new(),
            decoy_base,
        ))
        .unwrap();
        for n in 2..=4 {
            smol::block_on(decoy_mirror.update(|m| {
                m.array_name = format!("decoy-{n}");
            }))
            .unwrap();
        }
        // Copy scratch slot 0 bytes into `d0` slot 0 (`p2_start + slot0_offset`).
        let slot0_bytes = g0_geom.config_slot_bytes() as usize;
        let slot0_start_in_p2 = g0_geom.anchor_off() - 2 * (slot0_bytes as u64);
        let mut decoy_buf = vec![0u8; slot0_bytes];
        std::os::unix::fs::FileExt::read_exact_at(
            &std::fs::File::open(&scratch_path).unwrap(),
            &mut decoy_buf,
            slot0_start_in_p2,
        )
        .unwrap();
        let d0_rw = std::fs::OpenOptions::new().write(true).open(&d0).unwrap();
        d0_rw
            .write_all_at(&decoy_buf, layout0.p2_start + slot0_start_in_p2)
            .unwrap();
        d0_rw.sync_all().unwrap();

        let mgr_warm = mgr.clone();
        let seq4 = drive_to_completion(&exe, &reactor, async move {
            test_mgr_commit(&mgr_warm, |m| {
                m.array_name = "tank-warm".into();
            })
            .await
        })
        .unwrap()
        .unwrap();
        assert_eq!(seq4, 4);
        assert_eq!(mgr.disk_replica_count(), 2);

        // Verify re-assembling `[d0, p0]` cleanly agrees on `tank-warm` at seqno 4.
        let (recheck, _) = drive_to_completion(&exe, &reactor, async move {
            let s0 = p2_slice(&d0, &dev0);
            let s1 = p2_slice(&p0, &dev1);
            ConfigMirror::<WindowedDev<UringDev>, PosixHostConfigStore>::assemble(
                vec![
                    (s0.to_window().unwrap(), g0_geom),
                    (s1.to_window().unwrap(), g0_geom),
                ],
                vec![],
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
                .find(|m| m.guid == first_guid)
                .unwrap()
                .state,
            MemberState::Failed
        );
    }

    #[test]
    fn config_manager_drops_failed_host_replica_when_disks_survive_and_commits() {
        let dir = tempdir();
        let d0 = dir.path().join("d0.img");
        let p0 = dir.path().join("p0.img");
        let host_dir = dir.path().join("host_pool");
        std::fs::create_dir_all(&host_dir).unwrap();
        let (_, _, _) = format_gpt_fixture("tank", &d0, &p0, &host_dir);

        let reactor = UringReactor::new(64).unwrap();
        let exe = Rc::new(smol::LocalExecutor::new());
        let dev0 = UringDev::open(&d0, reactor.clone()).unwrap();
        let dev1 = UringDev::open(&p0, reactor.clone()).unwrap();
        let s0 = p2_slice(&d0, &dev0);
        let s1 = p2_slice(&p0, &dev1);

        let (mgr, host_dir_for_sabotage) = drive_to_completion(&exe, &reactor, async move {
            let w0 = s0.to_window().unwrap();
            let w1 = s1.to_window().unwrap();
            let a0 = probe_anchor(&w0).await.unwrap().unwrap();
            let a1 = probe_anchor(&w1).await.unwrap().unwrap();
            let g0 = geometry_from_anchor(s0.len, &a0).unwrap();
            let g1 = geometry_from_anchor(s1.len, &a1).unwrap();
            let store = PosixHostConfigStore::in_base_dir(&host_dir, a0.array_guid);
            let pool_dir = store.pool_dir().to_path_buf();
            let (mirror, rep) =
                ConfigMirror::assemble(vec![(w0, g0), (w1, g1)], vec![store], Some(&a0.array_guid))
                    .await
                    .unwrap();
            let doc = mirror.current();
            let mgr = Rc::new(ConfigManager::new(
                mirror,
                vec![a0.disk_guid, a1.disk_guid],
                vec![pool_dir.clone()],
                Vec::new(),
                doc,
                rep.adopted_seqno,
            ));
            (mgr, pool_dir)
        })
        .unwrap();

        let cfg_path = host_dir_for_sabotage.join("config.json");
        std::fs::remove_file(&cfg_path).unwrap();
        std::fs::create_dir_all(cfg_path.join("blocker")).unwrap();

        let mgr_c = mgr.clone();
        let res = drive_to_completion(&exe, &reactor, async move {
            test_mgr_commit(&mgr_c, |m| {
                m.array_name = "tank-phase2".into();
            })
            .await
        })
        .unwrap();

        assert_eq!(res, Ok(2));
        assert_eq!(mgr.disk_replica_count(), 2);
        assert_eq!(mgr.host_replica_count(), 0);
        let degraded = mgr.degraded_hosts();
        assert_eq!(degraded.len(), 1);
        assert_eq!(degraded[0].0, host_dir_for_sabotage);
        let (cached_doc, cached_seqno) = mgr.current();
        assert_eq!(cached_seqno, 2);
        assert_eq!(cached_doc.array_name, "tank-phase2");
    }

    #[test]
    fn peer_host_failure_mid_commit_survives_emits_degraded_and_flips_single_copy() {
        use crate::coordinator::peek::{CoreSnapshot, PeekHandle, TransitionTracker};
        use ferraid_core::config_store::HostConfigStore;
        use ferraid_core::meta::{DataDiskIdentity, MemberMeta, MemberRole};
        use ferraid_proto::rpc::EventKind;
        use ferraid_proto::status::ArrayState;

        let dir = tempdir();
        let base0 = dir.path().join("pools0");
        let base1 = dir.path().join("pools1");
        let array_guid = Guid([0x5A; 32]);
        let make_ext = |seed: u8, name: &str, role: MemberRole| MemberMeta {
            guid: Guid([seed; 32]),
            name: name.into(),
            role,
            state: MemberState::Ok,
            usable_bytes: 16 << 20,
            io_offset: 0,
            slot: None,
            parity_epoch: 0,
            tail_geom: None,
            identity: Some(DataDiskIdentity::from_part_uuid(format!(
                "11111111-2222-4333-8444-5555555555{:02x}",
                seed
            ))),
        };
        let meta = ArrayMeta {
            format_version: ARRAY_META_FORMAT_VERSION,
            metadata_mode: MetadataMode::External,
            parity_scheme: ParityScheme::Native,
            array_guid,
            array_name: "ext-peer".into(),
            granule_size: 4096,
            region_size: 1 << 20,
            members: vec![
                make_ext(1, "d0", MemberRole::Data),
                make_ext(2, "p0", MemberRole::Parity),
            ],
            replacements: Vec::new(),
            lineage: Vec::new(),
        };
        meta.validate().unwrap();

        let s0 = PosixHostConfigStore::in_base_dir(&base0, array_guid);
        let s1 = PosixHostConfigStore::in_base_dir(&base1, array_guid);
        let s1_dir = s1.pool_dir().to_path_buf();

        let reactor = UringReactor::new(32).unwrap();
        let exe = Rc::new(smol::LocalExecutor::new());
        let mirror = smol::block_on(ConfigMirror::format(
            Vec::<(WindowedDev<UringDev>, MetaGeometry)>::new(),
            vec![s0.clone(), s1.clone()],
            meta.clone(),
        ))
        .unwrap();
        let host_paths = vec![s0.pool_dir().to_path_buf(), s1_dir.clone()];
        let mgr = Rc::new(ConfigManager::new(
            mirror,
            Vec::new(),
            host_paths,
            Vec::new(),
            meta,
            1,
        ));
        assert!(!mgr.is_single_config_copy());
        assert_eq!(mgr.total_replica_count(), 2);

        // Sabotage peer 1's config.tentative.json so Phase 1 fails fatally on peer 1.
        std::fs::create_dir_all(s1_dir.join("config.tentative.json").join("blocker")).unwrap();

        let mgr_c = mgr.clone();
        let seq2 = drive_to_completion(&exe, &reactor, async move {
            test_mgr_commit(&mgr_c, |m| {
                m.array_name = "ext-peer-v2".into();
            })
            .await
        })
        .unwrap()
        .expect("surviving peer 0 must commit cleanly");
        // Attempt 1 burned seqno 2 in Phase 1 on peer 0 before failing on peer 1; retry commits seqno 3.
        assert_eq!(seq2, 3);
        assert!(
            mgr.is_single_config_copy(),
            "dropping peer 1 must flip is_single_config_copy() to true"
        );
        assert_eq!(mgr.total_replica_count(), 1);
        let degraded = mgr.degraded_hosts();
        assert_eq!(degraded.len(), 1);
        assert_eq!(degraded[0].0, s1_dir);

        // Surviving peer 0 durably committed seqno 3 and serves subsequent commits.
        assert_eq!(
            smol::block_on(s0.read_committed())
                .unwrap()
                .unwrap()
                .meta
                .array_name,
            "ext-peer-v2"
        );
        let tracker = TransitionTracker::new(ArrayState::Healthy, 0, 1, 0);
        let peek = PeekHandle::new(CoreSnapshot::placeholder(
            1,
            Instant::now(),
            &mgr.current().0,
            seq2,
            Default::default(),
            4096,
            1 << 20,
            Default::default(),
            compute_metadata_status(MetadataMode::External, 0, &mgr.host_paths(), None),
            false,
        ));
        tracker.sync_mirror_degraded(degraded, &peek);
        let (evs, _, _) = peek.events(None, None);
        assert!(
            evs.iter()
                .any(|e| matches!(e.kind, EventKind::ConfigMirrorDegraded { .. })),
            "expected ConfigMirrorDegraded event, got {evs:?}"
        );

        let mgr_c2 = mgr.clone();
        let seq3 = drive_to_completion(&exe, &reactor, async move {
            test_mgr_commit(&mgr_c2, |m| {
                m.array_name = "ext-peer-v3".into();
            })
            .await
        })
        .unwrap()
        .expect("sole survivor peer 0 commits cleanly");
        assert_eq!(seq3, 4);

        // Sabotaging the last surviving peer returns Err without dropping it.
        std::fs::create_dir_all(s0.pool_dir().join("config.tentative.json").join("blocker"))
            .unwrap();
        let mgr_c3 = mgr.clone();
        let err = drive_to_completion(&exe, &reactor, async move {
            test_mgr_commit(&mgr_c3, |m| {
                m.array_name = "ext-peer-v4".into();
            })
            .await
        })
        .unwrap();
        assert!(err.is_err());
        assert_eq!(mgr.host_replica_count(), 1);
    }

    #[derive(Clone)]
    struct Phase2FaultDev {
        inner: FileDev,
        write_count: Arc<AtomicUsize>,
        fail_on_write: Option<usize>,
    }

    impl BlockDev for Phase2FaultDev {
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
            let n = self.write_count.fetch_add(1, Ordering::Relaxed) + 1;
            if self.fail_on_write == Some(n) {
                return Err(DevError::Io {
                    errno: libc::EIO,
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
    fn phase2_mid_commit_fatal_disk_error_returns_ok_without_double_applying_edit() {
        let dir = tempdir();
        let pools_dir = dir.path().join("pools");
        let d0 = dir.path().join("d0.img");
        let p0 = dir.path().join("p0.img");
        let (array_guid, d0_guid, p0_guid) = format_gpt_fixture("tank", &d0, &p0, &pools_dir);

        let l0 = find_member_gpt_layout(&d0).unwrap().unwrap();
        let l1 = find_member_gpt_layout(&p0).unwrap().unwrap();
        let f0 = Phase2FaultDev {
            inner: FileDev::open(&d0, true).unwrap(),
            write_count: Arc::new(AtomicUsize::new(0)),
            fail_on_write: None,
        };
        let wc1 = Arc::new(AtomicUsize::new(0));
        // Phase 1 calls `write_slot_raw` (writes blob pages + header page = 2 writes).
        // Phase 2 calls `write_slot_header_only` (3rd write -> fatal EIO AFTER replica 0
        // already committed Phase 2!).
        let f1 = Phase2FaultDev {
            inner: FileDev::open(&p0, true).unwrap(),
            write_count: Arc::clone(&wc1),
            fail_on_write: Some(3),
        };

        let w0 = WindowedDev::new(f0, l0.p2_start, l0.p2_len).unwrap();
        let w1 = WindowedDev::new(f1, l1.p2_start, l1.p2_len).unwrap();
        let a0 = smol::block_on(probe_anchor(&w0)).unwrap().unwrap();
        let a1 = smol::block_on(probe_anchor(&w1)).unwrap().unwrap();
        let g0 = geometry_from_anchor(l0.p2_len, &a0).unwrap();
        let g1 = geometry_from_anchor(l1.p2_len, &a1).unwrap();

        let (mirror, _) = smol::block_on(ConfigMirror::assemble(
            vec![(w0, g0), (w1, g1)],
            vec![],
            Some(&array_guid),
        ))
        .unwrap();

        wc1.store(0, Ordering::Relaxed);
        let mirror_cell = RefCell::new(Some(mirror));
        let guids_cell = RefCell::new(vec![d0_guid, p0_guid]);
        let hosts_cell = RefCell::new(Vec::<PathBuf>::new());
        let failed_disks: RefCell<Vec<Guid>> = RefCell::new(Vec::new());
        let committed: RefCell<Option<(ArrayMeta, u64)>> = RefCell::new(None);
        let edit_calls = AtomicUsize::new(0);

        let res = smol::block_on(drive_commit_retry_loop(
            |_| BTreeSet::new(),
            || {
                let m = mirror_cell.borrow_mut().take()?;
                let g = guids_cell.borrow().clone();
                let h = hosts_cell.borrow().clone();
                Some((m, g, h))
            },
            |m, g, unhealthy| retain_mirror_with_guids(m, g, |guid| !unhealthy.contains(guid)),
            |m, g, h| {
                *guids_cell.borrow_mut() = g;
                *hosts_cell.borrow_mut() = h;
                *mirror_cell.borrow_mut() = Some(m);
            },
            None,
            |_, _, _, _| {},
            |_, dead| failed_disks.borrow_mut().push(dead),
            |_, _| {},
            |doc, seq| *committed.borrow_mut() = Some((doc.clone(), seq)),
            |m| {
                edit_calls.fetch_add(1, Ordering::Relaxed);
                m.array_name = format!("{}-step", m.array_name);
            },
        ));

        let seqno = res.expect("Phase 2 commit on surviving replica must return Ok(seqno)");
        assert_eq!(seqno, 2);
        assert_eq!(
            edit_calls.load(Ordering::Relaxed),
            1,
            "edit closure MUST NOT be re-applied after Phase 2 already committed on replica 0"
        );
        assert_eq!(*failed_disks.borrow(), vec![p0_guid]);
        assert_eq!(*guids_cell.borrow(), vec![d0_guid]);
        let (doc, cseq) = committed.borrow().clone().unwrap();
        assert_eq!(cseq, 2);
        assert_eq!(doc.array_name, "tank-step");
    }
}
