//! Pure config-mirror persistence owned by the coordinator: [`ConfigManager`].
//!
//! Holds ONLY:
//! - the serialized `AsyncMutex` + `ConfigMirror` (taken out of its `RefCell`
//!   across `.await`s while keeping `mirror_guids` intact and lock-free);
//! - `mirror_guids` kept 1:1 parallel with `mirror`'s disk vector so
//!   `retain_replicas` / `add_replica` / `remove_replica` keep surviving
//!   disks' cached slot states (`disk.slot`) warm across commits;
//! - optional [`PosixHostConfigStore`] handle (`Arc`-backed cheap reads for
//!   lock-free `last_mirror_report()` and `is_single_config_copy()`);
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
use ferraid_core::config_store::{ConfigMirror, ConfigStoreError};
use ferraid_core::dev_adapters::WindowedDev;
use ferraid_core::meta::{ArrayMeta, Guid, MetadataMode};
use ferraid_core::meta_region::MetaGeometry;
use ferraid_proto::status::MetadataStatus;

use super::mailbox::{EventfdDoorbell, wake_doorbell};
use crate::disk::discovery::UringSlice;
use crate::disk::host_config::{MirrorReport, PosixHostConfigStore};
use crate::io::uring_dev::UringDev;

pub(super) type Mirror = ConfigMirror<WindowedDev<UringDev>, PosixHostConfigStore>;

pub(crate) struct ConfigManager {
    pub(super) commit_lock: AsyncMutex,
    mirror: RefCell<Option<Mirror>>,
    /// Kept 1:1 aligned with `mirror`'s disk vector and NEVER taken across
    /// `.await`, so `disk_replica_count()` stays lock-free and accurate even
    /// while a commit is in flight.
    mirror_guids: RefCell<Vec<Guid>>,
    /// Cheap `Arc`-backed clone of the mirror's host store (when configured) so
    /// lock-free `last_mirror_report` and `is_single_config_copy` work while
    /// `mirror` is taken across an `.await`.
    host_store: Option<PosixHostConfigStore>,
    cache: RefCell<(ArrayMeta, u64)>,
}

impl ConfigManager {
    pub(crate) fn new(mirror: Mirror, mirror_guids: Vec<Guid>, doc: ArrayMeta, seqno: u64) -> Self {
        assert_eq!(
            mirror.disk_count(),
            mirror_guids.len(),
            "ConfigManager::new requires 1:1 mirror disk_count and mirror_guids"
        );
        let host_store = mirror.host().cloned();
        Self {
            commit_lock: AsyncMutex::new(),
            mirror: RefCell::new(Some(mirror)),
            mirror_guids: RefCell::new(mirror_guids),
            host_store,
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

    pub(crate) fn has_host_store(&self) -> bool {
        self.host_store.is_some()
    }

    pub(crate) fn secondary_mirrors(&self) -> &[PathBuf] {
        self.host_store
            .as_ref()
            .map(PosixHostConfigStore::secondary_mirrors)
            .unwrap_or(&[])
    }

    /// Latest secondary-mirror fan-out report from [`PosixHostConfigStore`].
    pub(crate) fn last_mirror_report(&self) -> MirrorReport {
        self.host_store
            .as_ref()
            .map(PosixHostConfigStore::last_mirror_report)
            .unwrap_or_default()
    }

    /// Lock-free `SingleConfigCopy` check for snapshots.
    pub(crate) fn is_single_config_copy(&self) -> bool {
        let doc = &self.cache.borrow().0;
        if doc.metadata_mode != MetadataMode::External {
            return false;
        }
        let Some(ref host) = self.host_store else {
            return false;
        };
        if host.secondary_mirrors().is_empty() {
            return true;
        }
        let r = host.last_mirror_report();
        r.configured > 0 && r.reachable == 0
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

    pub(super) fn restore_mirror_with_guids(&self, mirror: Mirror, guids: Vec<Guid>) {
        debug_assert_eq!(mirror.disk_count(), guids.len());
        *self.mirror_guids.borrow_mut() = guids;
        *self.mirror.borrow_mut() = Some(mirror);
    }

    pub(super) fn set_mirror_guids(&self, guids: Vec<Guid>) {
        *self.mirror_guids.borrow_mut() = guids;
    }

    pub(super) fn mirror_guids_snapshot(&self) -> Vec<Guid> {
        self.mirror_guids.borrow().clone()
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
) -> Result<u64, (Option<usize>, ConfigStoreError)> {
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
    )>,
    mut retain_active: impl FnMut(
        &mut ConfigMirror<WindowedDev<D>, PosixHostConfigStore>,
        &mut Vec<Guid>,
        &BTreeSet<Guid>,
    ),
    mut restore_mirror: impl FnMut(ConfigMirror<WindowedDev<D>, PosixHostConfigStore>, Vec<Guid>),
    doorbell: Option<&Arc<EventfdDoorbell>>,
    mut on_timing: impl FnMut(&ArrayMeta, &[Guid], u64, Option<Guid>),
    mut on_fatal_disk: impl FnMut(&ArrayMeta, Guid),
    mut on_committed: impl FnMut(&ArrayMeta, u64),
    mut edit: impl FnMut(&mut ArrayMeta),
) -> Result<u64, String> {
    loop {
        let Some((mut mirror, mut active_guids)) = take_mirror() else {
            return Err("config mirror unavailable (internal error)".into());
        };
        let doc_snapshot = mirror.current();
        let unhealthy = get_unhealthy(&doc_snapshot);
        retain_active(&mut mirror, &mut active_guids, &unhealthy);

        let prev_seqno = mirror.seqno();
        if active_guids.is_empty() && mirror.host().is_none() {
            restore_mirror(mirror, active_guids);
            return Err("config update failed: no active config replicas remain".into());
        }

        let t0 = Instant::now();
        let res = commit_mirror_doc(&mut mirror, doorbell, |m| edit(m)).await;
        let us = t0.elapsed().as_micros() as u64;
        let failed_guid = res
            .as_ref()
            .err()
            .and_then(|(idx, _)| idx.and_then(|i| active_guids.get(i).copied()));
        on_timing(&doc_snapshot, &active_guids, us, failed_guid);

        match res {
            Ok(seqno) => {
                on_committed(&mirror.current(), seqno);
                restore_mirror(mirror, active_guids);
                return Ok(seqno);
            }
            Err((Some(idx), ConfigStoreError::Dev(e))) if e.is_fatal() => {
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
                    restore_mirror(mirror, active_guids);
                    return Ok(seqno);
                }
                log::warn!(
                    "config commit failed fatally on member {dead_guid} during Phase 1 ({e}); \
                     dropping failed replica and retrying"
                );
                restore_mirror(mirror, active_guids);
                continue;
            }
            Err((_, e)) => {
                if mirror.seqno() > prev_seqno {
                    on_committed(&mirror.current(), mirror.seqno());
                }
                restore_mirror(mirror, active_guids);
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
    has_host_store: bool,
    secondary_mirrors: &[PathBuf],
    intent_log_dir: Option<&Path>,
) -> MetadataStatus {
    match mode {
        MetadataMode::Gpt => MetadataStatus::Gpt {
            copies: disk_replicas + usize::from(has_host_store),
            intent_dir: intent_log_dir.map(|p| p.display().to_string()),
        },
        MetadataMode::External => {
            let meta_dir = intent_log_dir
                .map(|p| p.display().to_string())
                .unwrap_or_default();
            let backup_paths: Vec<String> = secondary_mirrors
                .iter()
                .map(|p| p.display().to_string())
                .collect();
            let config_copies = usize::from(has_host_store) + backup_paths.len();
            MetadataStatus::External {
                meta_dir,
                config_copies,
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
    use ferraid_core::blockdev::{AlignedBuf, DevError};
    use ferraid_core::file_dev::FileDev;
    use ferraid_core::meta::{
        ARRAY_META_FORMAT_VERSION, MemberMeta, MemberRole, MemberState, ParityScheme,
    };
    use ferraid_core::meta_region::probe_anchor;
    use std::os::unix::fs::FileExt;
    use std::path::{Path, PathBuf};
    use std::rc::Rc;
    use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

    struct TmpDir(PathBuf);

    impl TmpDir {
        fn new(tag: &str) -> Self {
            static COUNTER: AtomicU64 = AtomicU64::new(0);
            let n = COUNTER.fetch_add(1, Ordering::Relaxed);
            let p = std::env::temp_dir().join(format!(
                "ferraid_cfg_{}_{}_{}",
                std::process::id(),
                n,
                tag
            ));
            let _ = std::fs::remove_dir_all(&p);
            std::fs::create_dir_all(&p).unwrap();
            Self(p)
        }
    }

    impl std::ops::Deref for TmpDir {
        type Target = PathBuf;
        fn deref(&self) -> &Self::Target {
            &self.0
        }
    }

    impl Drop for TmpDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn make_sparse(path: &Path, len: u64) {
        let f = std::fs::File::create(path).unwrap();
        f.set_len(len).unwrap();
    }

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
            Some(store),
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
                Some((m, g))
            },
            |m, g, unhealthy| retain_mirror_with_guids(m, g, |guid| !unhealthy.contains(guid)),
            |m, g| mgr.restore_mirror_with_guids(m, g),
            None,
            |_, _, _, _| {},
            |_, dead_guid| {
                // Keep `mgr.mirror_guids` aligned with `drop_from_taken_mirror`.
                let _ = dead_guid;
            },
            |doc, seqno| *mgr.cache.borrow_mut() = (doc.clone(), seqno),
            |m| edit(m),
        )
        .await
    }

    #[test]
    fn config_manager_serializes_commits_and_keeps_disk_slots_warm() {
        let dir = TmpDir::new("serial");
        let pools_dir = dir.join("pools");
        let d0 = dir.join("d0.img");
        let p0 = dir.join("p0.img");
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
                ConfigMirror::assemble(vec![(w0, g0), (w1, g1)], None, Some(&a0.array_guid))
                    .await
                    .unwrap();
            let doc = mirror.current();
            let mgr = Rc::new(ConfigManager::new(
                mirror,
                vec![a0.disk_guid, a1.disk_guid],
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
        let scratch_path = dir.join("decoy_p2.img");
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
            None::<ferraid_core::config_store::NoHost>,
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
                None,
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
    fn config_manager_refreshes_cache_when_phase2_host_commit_fails_after_disk_commit() {
        let dir = TmpDir::new("phase2_refresh");
        let d0 = dir.join("d0.img");
        let p0 = dir.join("p0.img");
        let host_dir = dir.join("host_pool");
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
                ConfigMirror::assemble(vec![(w0, g0), (w1, g1)], Some(store), Some(&a0.array_guid))
                    .await
                    .unwrap();
            let doc = mirror.current();
            let mgr = Rc::new(ConfigManager::new(
                mirror,
                vec![a0.disk_guid, a1.disk_guid],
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

        assert!(res.is_err(), "host Phase-2 EISDIR must surface as Err");
        let (cached_doc, cached_seqno) = mgr.current();
        assert_eq!(
            cached_seqno, 2,
            "cache must advance to seqno 2 after partial Phase-2 disk commit"
        );
        assert_eq!(cached_doc.array_name, "tank-phase2");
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
        let dir = TmpDir::new("phase2_nodouble");
        let pools_dir = dir.join("pools");
        let d0 = dir.join("d0.img");
        let p0 = dir.join("p0.img");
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
            None,
            Some(&array_guid),
        ))
        .unwrap();

        wc1.store(0, Ordering::Relaxed);
        let mirror_cell = RefCell::new(Some(mirror));
        let guids_cell = RefCell::new(vec![d0_guid, p0_guid]);
        let failed_disks: RefCell<Vec<Guid>> = RefCell::new(Vec::new());
        let committed: RefCell<Option<(ArrayMeta, u64)>> = RefCell::new(None);
        let edit_calls = AtomicUsize::new(0);

        let res = smol::block_on(drive_commit_retry_loop(
            |_| BTreeSet::new(),
            || {
                let m = mirror_cell.borrow_mut().take()?;
                let g = guids_cell.borrow().clone();
                Some((m, g))
            },
            |m, g, unhealthy| retain_mirror_with_guids(m, g, |guid| !unhealthy.contains(guid)),
            |m, g| {
                *guids_cell.borrow_mut() = g;
                *mirror_cell.borrow_mut() = Some(m);
            },
            None,
            |_, _, _, _| {},
            |_, dead| failed_disks.borrow_mut().push(dead),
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
