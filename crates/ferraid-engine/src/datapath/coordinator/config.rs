//! The mirrored-config concern, extracted from the coordinator loop into a
//! single owner: [`ConfigManager`].
//!
//! Bundles:
//! - the config **mirror** over live member disks + optional offloaded host
//!   store, serialized via `AsyncMutex` and taken out of its `RefCell` across
//!   awaits;
//! - the committed **document + seqno cache** for lock-free snapshot builds
//!   (kept monotonically aligned even if a Phase-2 commit partially succeeded
//!   before returning a non-fatal error);
//! - the live mirror **fan-out set**, keyed by member GUID;
//! - the member GUID → **device-path / metadata-path / inode** maps;
//! - per-member `IoClass::Config` write-latency recording into the member's
//!   shared `Arc<AtomicDiskTelemetry>`;
//! - non-blocking secondary-mirror drain (`drain_mirrors_async`) and
//!   `last_mirror_report()` inspection against [`PosixHostConfigStore`].

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::rc::Rc;
use std::sync::Arc;
use std::time::{Duration, Instant};

use ferraid_core::async_mutex::AsyncMutex;
use ferraid_core::config_store::{ConfigMirror, ConfigStoreError};
use ferraid_core::dev_adapters::WindowedDev;
use ferraid_core::disk_ref::DiskRef;
use ferraid_core::meta::{ArrayMeta, Guid, MemberRole, MemberState, MetadataMode};
use ferraid_core::meta_region::MetaGeometry;
use ferraid_proto::status::MetadataStatus;
use ferraid_proto::telemetry::IoClass;

use super::mailbox::{EventfdDoorbell, wake_doorbell};
use crate::datapath::io::metered_dev::AtomicDiskTelemetry;
use crate::datapath::io::uring_dev::UringDev;
use crate::storage::discovery::UringSlice;
use crate::storage::host_config::{MirrorReport, PosixHostConfigStore};

/// One config member as the committed document records it (identity + layout +
/// dev path only — live health and per-disk metrics are joined in by
/// `CoordState::build_core_snapshot`).
pub(crate) struct ConfigMember {
    pub(crate) name: String,
    pub(crate) guid: Guid,
    pub(crate) role: MemberRole,
    pub(crate) state: MemberState,
    pub(crate) dref: DiskRef,
    pub(crate) dev_path: String,
    pub(crate) slot: Option<u32>,
    pub(crate) io_offset: u64,
}

type Mirror = ConfigMirror<WindowedDev<UringDev>, PosixHostConfigStore>;
type TelemetryMap = Rc<RefCell<BTreeMap<DiskRef, Arc<AtomicDiskTelemetry>>>>;

pub(crate) struct ConfigManager {
    commit_lock: AsyncMutex,
    mirror: RefCell<Option<Mirror>>,
    /// Cheap `Arc`-backed clone of the mirror's host store so lock-free
    /// `last_mirror_report`, `check_offarray_redundancy`, and bounded
    /// `drain_mirrors_async` work even while `mirror` is taken across an await.
    host_store: PosixHostConfigStore,
    /// Optional coordinator doorbell used to bridge offloaded host-config
    /// worker wakes directly into `UringReactor::submit_and_drain`.
    doorbell: Option<Arc<EventfdDoorbell>>,
    cache: RefCell<(ArrayMeta, u64)>,
    fanout: RefCell<BTreeMap<Guid, (UringSlice, MetaGeometry)>>,
    dev_paths: RefCell<BTreeMap<Guid, String>>,
    meta_paths: RefCell<BTreeMap<Guid, PathBuf>>,
    dev_inodes: RefCell<BTreeMap<Guid, (u64, u64)>>,
    redundancy_warning: RefCell<Option<String>>,
    offarray_intent_inodes: RefCell<BTreeMap<u16, (u64, u64)>>,
    offarray_meta_dir: Option<PathBuf>,
    /// Optional reference to per-member atomic OS telemetry handles so config
    /// mirror commits record `IoClass::Config` latency and errors.
    dev_telemetry: RefCell<Option<TelemetryMap>>,
}

impl ConfigManager {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        mirror: Mirror,
        doc: ArrayMeta,
        seqno: u64,
        fanout: BTreeMap<Guid, (UringSlice, MetaGeometry)>,
        dev_paths: BTreeMap<Guid, String>,
        meta_paths: BTreeMap<Guid, PathBuf>,
        dev_inodes: BTreeMap<Guid, (u64, u64)>,
        redundancy_warning: Option<String>,
        offarray_meta_dir: Option<PathBuf>,
        doorbell: Option<Arc<EventfdDoorbell>>,
    ) -> Self {
        let host_store = mirror.host().clone();
        Self {
            commit_lock: AsyncMutex::new(),
            mirror: RefCell::new(Some(mirror)),
            host_store,
            doorbell,
            cache: RefCell::new((doc, seqno)),
            fanout: RefCell::new(fanout),
            dev_paths: RefCell::new(dev_paths),
            meta_paths: RefCell::new(meta_paths),
            dev_inodes: RefCell::new(dev_inodes),
            redundancy_warning: RefCell::new(redundancy_warning),
            offarray_intent_inodes: RefCell::new(BTreeMap::new()),
            offarray_meta_dir,
            dev_telemetry: RefCell::new(None),
        }
    }

    pub(crate) fn attach_telemetry(&self, telemetry: TelemetryMap) {
        *self.dev_telemetry.borrow_mut() = Some(telemetry);
    }

    pub(crate) fn set_offarray_intent_inodes(&self, inodes: BTreeMap<u16, (u64, u64)>) {
        *self.offarray_intent_inodes.borrow_mut() = inodes;
    }

    pub(crate) fn offarray_intent_inode(&self, parity_idx: u16) -> Option<(u64, u64)> {
        self.offarray_intent_inodes
            .borrow()
            .get(&parity_idx)
            .copied()
    }

    pub(crate) fn set_offarray_intent_inode(&self, parity_idx: u16, inode: Option<(u64, u64)>) {
        let mut map = self.offarray_intent_inodes.borrow_mut();
        match inode {
            Some(ino) => {
                map.insert(parity_idx, ino);
            }
            None => {
                map.remove(&parity_idx);
            }
        }
    }

    fn record_config_io_timing(&self, guids: &[Guid], us: u64, failed_guid: Option<Guid>) {
        let Some(ref telem_rc) = *self.dev_telemetry.borrow() else {
            return;
        };
        let doc = self.cache.borrow().0.clone();
        let telem_map = telem_rc.borrow();
        let now = Instant::now();
        for (m, dref) in doc.members_with_refs() {
            if guids.contains(&m.guid)
                && let Some(telem) = telem_map.get(&dref)
            {
                telem.record_write_us(IoClass::Config, us);
                if failed_guid == Some(m.guid) {
                    telem.record_error(now);
                }
            }
        }
    }

    /// Synchronize the in-RAM cache, device-path map, and redundancy warning
    /// directly from `mirror` whenever `mirror.seqno()` advanced (including on
    /// partial Phase-2 commits that later return a non-fatal error).
    fn refresh_from_mirror(&self, mirror: &Mirror) {
        let doc = mirror.current();
        let seqno = mirror.seqno();
        *self.cache.borrow_mut() = (doc.clone(), seqno);
        *self.redundancy_warning.borrow_mut() = mirror.host().check_offarray_redundancy();
        let mut paths = self.dev_paths.borrow_mut();
        paths.retain(|g, _| doc.members.iter().any(|m| m.guid == *g));
        for m in &doc.members {
            paths.entry(m.guid).or_default();
        }
    }

    /// Commit one config edit through the mirror. Prunes fatally failed member
    /// replicas from `fanout` and retries on remaining replicas; records
    /// `IoClass::Config` latency for every fanned-out replica.
    ///
    /// If Phase 2 already committed on at least one replica before another
    /// replica returned an error (`mirror.seqno() > cached_seqno`), refreshes
    /// `cache`, `dev_paths`, and `redundancy_warning` from `mirror` so
    /// `CoreStateSnapshot` never serves a stale seqno.
    pub(crate) async fn commit(&self, mut edit: impl FnMut(&mut ArrayMeta)) -> Result<u64, String> {
        let _guard = self.commit_lock.lock().await;
        loop {
            let Some(mut mirror) = self.mirror.borrow_mut().take() else {
                return Err("config mirror unavailable (internal error)".into());
            };
            let fanout_entries: Vec<(Guid, UringSlice, MetaGeometry)> = self
                .fanout
                .borrow()
                .iter()
                .map(|(&g, (s, geom))| (g, s.clone(), *geom))
                .collect();
            let fanout_guids: Vec<Guid> = fanout_entries.iter().map(|(g, _, _)| *g).collect();
            if fanout_entries.is_empty() && !mirror.host().is_enabled() {
                *self.mirror.borrow_mut() = Some(mirror);
                return Err("config update failed: no active config replicas remain".into());
            }
            let mut disks: Vec<(WindowedDev<UringDev>, MetaGeometry)> =
                Vec::with_capacity(fanout_entries.len());
            for (_, slice, geom) in &fanout_entries {
                match slice.to_window() {
                    Ok(win) => disks.push((win, *geom)),
                    Err(e) => {
                        *self.mirror.borrow_mut() = Some(mirror);
                        return Err(format!("config window build failed: {e}"));
                    }
                }
            }
            mirror.set_disks(disks);
            let t0 = Instant::now();
            let res = if let Some(ref doorbell) = self.doorbell {
                wake_doorbell(
                    Arc::clone(doorbell),
                    mirror.update_reporting_failed(|m| edit(m)),
                )
                .await
            } else {
                mirror.update_reporting_failed(|m| edit(m)).await
            };
            let us = t0.elapsed().as_micros() as u64;
            match res {
                Ok(seqno) => {
                    self.refresh_from_mirror(&mirror);
                    *self.mirror.borrow_mut() = Some(mirror);
                    self.record_config_io_timing(&fanout_guids, us, None);
                    return Ok(seqno);
                }
                Err((Some(idx), ConfigStoreError::Dev(e))) if e.is_fatal() => {
                    let dead_guid = fanout_entries[idx].0;
                    log::warn!(
                        "config commit failed fatally on member {dead_guid}: {e}; \
                         dropping it from mirror fan-out and retrying"
                    );
                    self.fanout.borrow_mut().remove(&dead_guid);
                    if mirror.seqno() > self.cache.borrow().1 {
                        self.refresh_from_mirror(&mirror);
                    }
                    *self.mirror.borrow_mut() = Some(mirror);
                    self.record_config_io_timing(&fanout_guids, us, Some(dead_guid));
                    continue;
                }
                Err((_, e)) => {
                    if mirror.seqno() > self.cache.borrow().1 {
                        self.refresh_from_mirror(&mirror);
                    }
                    *self.mirror.borrow_mut() = Some(mirror);
                    self.record_config_io_timing(&fanout_guids, us, None);
                    return Err(format!("config update failed: {e}"));
                }
            }
        }
    }

    /// Asynchronously wait up to `timeout` for any queued or in-flight
    /// background secondary config mirror fan-out to flush cleanly.
    pub(crate) async fn drain_mirrors_async(&self, timeout: Duration) -> bool {
        if let Some(ref doorbell) = self.doorbell {
            wake_doorbell(
                Arc::clone(doorbell),
                self.host_store.drain_mirrors_async(timeout),
            )
            .await
        } else {
            self.host_store.drain_mirrors_async(timeout).await
        }
    }

    /// Latest secondary-mirror fan-out report from [`PosixHostConfigStore`].
    pub(crate) fn last_mirror_report(&self) -> MirrorReport {
        self.host_store.last_mirror_report()
    }

    /// Lock-free `SingleOffArrayCopy` redundancy warning check for snapshots.
    pub(crate) fn check_offarray_redundancy(&self) -> Option<String> {
        let live = self.host_store.check_offarray_redundancy();
        if live.is_some() {
            *self.redundancy_warning.borrow_mut() = live.clone();
            live
        } else if self.host_store.has_offload()
            && self.host_store.last_mirror_report().configured == 0
        {
            // Preserve any boot-time unreachable-mirror warning until the first
            // offloaded mirror report completes.
            self.redundancy_warning.borrow().clone()
        } else {
            *self.redundancy_warning.borrow_mut() = None;
            None
        }
    }

    /// Build structured [`MetadataStatus`] for `CoreStateSnapshot::metadata`.
    pub(crate) fn metadata_status(&self) -> MetadataStatus {
        let doc = self.cache.borrow().0.clone();
        let fanout_count = self.fanout.borrow().len();
        match doc.metadata_mode {
            MetadataMode::TailAll => MetadataStatus::LegacyTailAll {
                copies: fanout_count,
            },
            MetadataMode::ParityMeta => {
                let is_head = doc
                    .members_of(MemberRole::Parity)
                    .filter_map(|m| m.tail_geom)
                    .any(|g| g.meta_len() <= (1 << 20));
                let placement = if is_head {
                    "head_960k".to_string()
                } else {
                    "tail_16m".to_string()
                };
                let host_copy = usize::from(self.host_store.is_enabled());
                MetadataStatus::ParityMeta {
                    placement,
                    copies: fanout_count + host_copy,
                }
            }
            MetadataMode::OffArray => {
                let meta_dir = self
                    .offarray_meta_dir
                    .as_ref()
                    .map(|p| p.display().to_string())
                    .unwrap_or_default();
                let backup_paths: Vec<String> = self
                    .host_store
                    .secondary_mirrors()
                    .iter()
                    .map(|p| p.display().to_string())
                    .collect();
                let config_copies = 1 + backup_paths.len();
                MetadataStatus::OffArray {
                    meta_dir,
                    config_copies,
                    backup_paths,
                }
            }
        }
    }

    /// The cached committed document + seqno (lock-free).
    pub(crate) fn current(&self) -> (ArrayMeta, u64) {
        self.cache.borrow().clone()
    }

    pub(crate) fn commit_in_flight(&self) -> bool {
        self.mirror.borrow().is_none()
    }

    pub(crate) fn dev_path(&self, guid: Guid) -> Option<String> {
        self.dev_paths
            .borrow()
            .get(&guid)
            .filter(|p| !p.is_empty())
            .cloned()
    }

    pub(crate) fn dev_inode(&self, guid: Guid) -> Option<(u64, u64)> {
        self.dev_inodes.borrow().get(&guid).copied()
    }

    pub(crate) fn resolve(&self, spec: &str) -> Result<(DiskRef, Guid, MemberRole), String> {
        let cache = self.cache.borrow();
        let doc = &cache.0;
        let target = doc.resolve_member_spec(spec)?;
        doc.members_with_refs()
            .find(|(m, _)| m.guid == target.guid)
            .map(|(m, dref)| (dref, m.guid, m.role))
            .ok_or_else(|| format!("no such member: {spec}"))
    }

    pub(crate) fn drop_from_fanout(&self, guid: Guid) {
        self.fanout.borrow_mut().remove(&guid);
    }

    pub(crate) fn add_to_fanout(&self, guid: Guid, slice: UringSlice, geom: MetaGeometry) {
        self.fanout.borrow_mut().insert(guid, (slice, geom));
    }

    pub(crate) fn meta_path(&self, guid: Guid) -> Option<PathBuf> {
        self.meta_paths.borrow().get(&guid).cloned()
    }

    pub(crate) fn replace_dev_path(
        &self,
        old: Guid,
        new: Guid,
        path: String,
        meta_path: Option<PathBuf>,
        inode: Option<(u64, u64)>,
    ) {
        let mut paths = self.dev_paths.borrow_mut();
        paths.remove(&old);
        paths.insert(new, path);
        let mut mpaths = self.meta_paths.borrow_mut();
        mpaths.remove(&old);
        if let Some(mp) = meta_path {
            mpaths.insert(new, mp);
        }
        let mut inodes = self.dev_inodes.borrow_mut();
        inodes.remove(&old);
        if let Some(ino) = inode {
            inodes.insert(new, ino);
        }
    }

    pub(crate) fn member_statuses(&self) -> Vec<ConfigMember> {
        let cache = self.cache.borrow();
        let doc = &cache.0;
        let paths = self.dev_paths.borrow();
        doc.members_with_refs()
            .map(|(m, dref)| ConfigMember {
                name: m.name.clone(),
                guid: m.guid,
                role: m.role,
                state: m.state,
                dref,
                dev_path: paths.get(&m.guid).cloned().unwrap_or_default(),
                slot: m.slot,
                io_offset: m.io_offset,
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::datapath::coordinator::boot::drive_to_completion;
    use crate::datapath::io::uring_dev::UringReactor;
    use crate::storage::member_format::config_slot_bytes;
    use crate::storage::pool_create::format_pool;
    use ferraid_core::blockdev::BlockDev;
    use ferraid_core::meta_region::{META_RESERVE_BYTES, probe_anchor};
    use std::path::PathBuf;
    use std::rc::Rc;
    use std::sync::atomic::{AtomicU64, Ordering};

    struct TmpDir {
        path: PathBuf,
    }

    impl TmpDir {
        fn new(tag: &str) -> Self {
            static N: AtomicU64 = AtomicU64::new(0);
            let id = N.fetch_add(1, Ordering::Relaxed);
            let mut path = std::env::temp_dir();
            path.push(format!("ferraid_cfg_{}_{}_{tag}", std::process::id(), id));
            std::fs::create_dir_all(&path).unwrap();
            Self { path }
        }

        fn join(&self, name: &str) -> PathBuf {
            self.path.join(name)
        }
    }

    impl Drop for TmpDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.path);
        }
    }

    #[test]
    fn config_manager_serializes_concurrent_commits_without_collision() {
        let dir = TmpDir::new("serial");
        let d0 = dir.join("d0.img");
        let p0 = dir.join("p0.img");
        for (p, len) in [
            (&d0, META_RESERVE_BYTES + (1 << 20)),
            (&p0, META_RESERVE_BYTES + (16 << 20)),
        ] {
            let f = std::fs::File::create(p).unwrap();
            f.set_len(len).unwrap();
        }
        format_pool(
            "tank",
            std::slice::from_ref(&d0),
            std::slice::from_ref(&p0),
            4096,
            16384,
        )
        .unwrap();

        let reactor = UringReactor::new(64).unwrap();
        let exe = Rc::new(smol::LocalExecutor::new());

        let (dev0, dev1) = (
            UringDev::open(&d0, reactor.clone()).unwrap(),
            UringDev::open(&p0, reactor.clone()).unwrap(),
        );
        let (mgr, first_guid) = drive_to_completion(&exe, &reactor, async move {
            let a0 = probe_anchor(&dev0).await.unwrap().unwrap();
            let a1 = probe_anchor(&dev1).await.unwrap().unwrap();
            let g0 =
                MetaGeometry::from_meta_len(dev0.len_bytes(), a0.meta_len, config_slot_bytes())
                    .unwrap();
            let g1 =
                MetaGeometry::from_meta_len(dev1.len_bytes(), a1.meta_len, config_slot_bytes())
                    .unwrap();
            let (mirror, rep) = ConfigMirror::assemble_with_host(
                vec![
                    (UringSlice::whole(dev0.clone()).to_window().unwrap(), g0),
                    (UringSlice::whole(dev1.clone()).to_window().unwrap(), g1),
                ],
                PosixHostConfigStore::disabled(),
                Some(&a0.array_guid),
                false,
            )
            .await
            .unwrap();
            let doc = mirror.current();
            let mut fanout = BTreeMap::new();
            fanout.insert(a0.disk_guid, (UringSlice::whole(dev0), g0));
            fanout.insert(a1.disk_guid, (UringSlice::whole(dev1), g1));
            let mgr = Rc::new(ConfigManager::new(
                mirror,
                doc,
                rep.adopted_seqno,
                fanout,
                BTreeMap::new(),
                BTreeMap::new(),
                BTreeMap::new(),
                None,
                None,
                None,
            ));
            (mgr, a0.disk_guid)
        })
        .unwrap();

        let mgr_a = mgr.clone();
        let mgr_b = mgr.clone();
        let exe_inner = exe.clone();
        let (r1, r2) = drive_to_completion(&exe, &reactor, async move {
            let t1 = exe_inner.spawn(async move {
                mgr_a
                    .commit(|m| {
                        m.array_name = "tank-renamed".into();
                    })
                    .await
            });
            let t2 = exe_inner.spawn(async move {
                mgr_b
                    .commit(|m| {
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

        let (final_doc, final_seq) = mgr.current();
        assert_eq!(final_seq, 3);
        assert_eq!(final_doc.array_name, "tank-renamed");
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
        // Verify the Wave 1 caller invariant: if Phase 1 succeeds on disk + host,
        // Phase 2 commits on disk (advancing `mirror.seqno()`), and then host
        // Phase 2 fails (non-fatal Err((None, _))), `ConfigManager` MUST still
        // refresh `cache` + `dev_paths` so snapshots never serve a stale seqno.
        let dir = TmpDir::new("phase2_refresh");
        let d0 = dir.join("d0.img");
        let p0 = dir.join("p0.img");
        let host_dir = dir.join("host_pool");
        std::fs::create_dir_all(&host_dir).unwrap();
        for (p, len) in [
            (&d0, META_RESERVE_BYTES + (1 << 20)),
            (&p0, META_RESERVE_BYTES + (16 << 20)),
        ] {
            let f = std::fs::File::create(p).unwrap();
            f.set_len(len).unwrap();
        }
        format_pool(
            "tank",
            std::slice::from_ref(&d0),
            std::slice::from_ref(&p0),
            4096,
            16384,
        )
        .unwrap();

        let reactor = UringReactor::new(64).unwrap();
        let exe = Rc::new(smol::LocalExecutor::new());
        let dev0 = UringDev::open(&d0, reactor.clone()).unwrap();
        let dev1 = UringDev::open(&p0, reactor.clone()).unwrap();

        let (mgr, host_dir_for_sabotage) = drive_to_completion(&exe, &reactor, async move {
            let a0 = probe_anchor(&dev0).await.unwrap().unwrap();
            let a1 = probe_anchor(&dev1).await.unwrap().unwrap();
            let g0 =
                MetaGeometry::from_meta_len(dev0.len_bytes(), a0.meta_len, config_slot_bytes())
                    .unwrap();
            let g1 =
                MetaGeometry::from_meta_len(dev1.len_bytes(), a1.meta_len, config_slot_bytes())
                    .unwrap();
            let store = PosixHostConfigStore::in_base_dir(&host_dir, a0.array_guid);
            let pool_dir = store.pool_dir().to_path_buf();
            let (mirror, rep) = ConfigMirror::assemble_with_host(
                vec![
                    (UringSlice::whole(dev0.clone()).to_window().unwrap(), g0),
                    (UringSlice::whole(dev1.clone()).to_window().unwrap(), g1),
                ],
                store,
                Some(&a0.array_guid),
                false,
            )
            .await
            .unwrap();
            let doc = mirror.current();
            let mut fanout = BTreeMap::new();
            fanout.insert(a0.disk_guid, (UringSlice::whole(dev0), g0));
            fanout.insert(a1.disk_guid, (UringSlice::whole(dev1), g1));
            let mut dev_paths = BTreeMap::new();
            dev_paths.insert(a0.disk_guid, d0.display().to_string());
            dev_paths.insert(a1.disk_guid, p0.display().to_string());
            let mgr = Rc::new(ConfigManager::new(
                mirror,
                doc,
                rep.adopted_seqno,
                fanout,
                dev_paths,
                BTreeMap::new(),
                BTreeMap::new(),
                None,
                None,
                None,
            ));
            (mgr, pool_dir)
        })
        .unwrap();

        // Replace `config.json` with a non-empty directory so Phase 1
        // (`write_tentative` -> `config.tentative.json`) succeeds, disk Phase 2
        // commits seqno 2, and host Phase 2 (`rename` onto `config.json`) fails
        // with `EISDIR`!
        let cfg_path = host_dir_for_sabotage.join("config.json");
        std::fs::remove_file(&cfg_path).unwrap();
        std::fs::create_dir_all(cfg_path.join("blocker")).unwrap();

        let mgr_c = mgr.clone();
        let res = drive_to_completion(&exe, &reactor, async move {
            mgr_c
                .commit(|m| {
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
}
