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
//! - `last_mirror_report()` and `check_external_redundancy()` inspection
//!   against [`PosixHostConfigStore`].

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::rc::Rc;
use std::sync::Arc;
use std::time::Instant;

use ferraid_core::async_mutex::AsyncMutex;
use ferraid_core::config_store::{ConfigMirror, ConfigStoreError};
use ferraid_core::dev_adapters::WindowedDev;
use ferraid_core::disk_ref::DiskRef;
use ferraid_core::meta::{ArrayMeta, Guid, MemberRole, MemberState, MetadataMode};
use ferraid_core::meta_region::MetaGeometry;
use ferraid_proto::status::MetadataStatus;
use ferraid_proto::telemetry::IoClass;

use super::mailbox::{EventfdDoorbell, wake_doorbell};
use crate::disk::discovery::UringSlice;
use crate::disk::host_config::{MirrorReport, PosixHostConfigStore};
use crate::io::metered_dev::AtomicDiskTelemetry;
use crate::io::uring_dev::UringDev;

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
    /// `last_mirror_report` and `check_external_redundancy` work even while
    /// `mirror` is taken across an await.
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
    external_intent_inodes: RefCell<BTreeMap<u16, (u64, u64)>>,
    intent_log_dir: Option<PathBuf>,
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
        intent_log_dir: Option<PathBuf>,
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
            external_intent_inodes: RefCell::new(BTreeMap::new()),
            intent_log_dir,
            dev_telemetry: RefCell::new(None),
        }
    }

    pub(crate) fn host_pool_dir(&self) -> PathBuf {
        self.host_store.pool_dir().to_path_buf()
    }

    pub(crate) fn attach_telemetry(&self, telemetry: TelemetryMap) {
        *self.dev_telemetry.borrow_mut() = Some(telemetry);
    }

    pub(crate) fn set_external_intent_inodes(&self, inodes: BTreeMap<u16, (u64, u64)>) {
        *self.external_intent_inodes.borrow_mut() = inodes;
    }

    pub(crate) fn external_intent_inode(&self, parity_idx: u16) -> Option<(u64, u64)> {
        self.external_intent_inodes
            .borrow()
            .get(&parity_idx)
            .copied()
    }

    pub(crate) fn set_external_intent_inode(&self, parity_idx: u16, inode: Option<(u64, u64)>) {
        let mut map = self.external_intent_inodes.borrow_mut();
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
        *self.redundancy_warning.borrow_mut() = mirror.host().check_external_redundancy();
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

    /// Latest secondary-mirror fan-out report from [`PosixHostConfigStore`].
    pub(crate) fn last_mirror_report(&self) -> MirrorReport {
        self.host_store.last_mirror_report()
    }

    /// Lock-free `SingleConfigCopy` redundancy warning check for snapshots.
    pub(crate) fn check_external_redundancy(&self) -> Option<String> {
        let report = self.host_store.last_mirror_report();
        if report.configured > 0 || self.host_store.secondary_mirrors().is_empty() {
            let live = self.host_store.check_external_redundancy();
            *self.redundancy_warning.borrow_mut() = live.clone();
            live
        } else if self.host_store.has_offload() {
            // No runtime commit has populated `last_mirror_report` yet; preserve
            // the boot-time probe result without doing blocking fs IO on coord.
            self.redundancy_warning.borrow().clone()
        } else {
            let live = self.host_store.check_external_redundancy();
            *self.redundancy_warning.borrow_mut() = live.clone();
            live
        }
    }

    /// Build structured [`MetadataStatus`] for `CoreStateSnapshot::metadata`.
    pub(crate) fn metadata_status(&self) -> MetadataStatus {
        let doc = self.cache.borrow().0.clone();
        let fanout_count = self.fanout.borrow().len();
        match doc.metadata_mode {
            MetadataMode::Gpt => {
                let host_copy = usize::from(self.host_store.is_enabled());
                MetadataStatus::Gpt {
                    copies: fanout_count + host_copy,
                    intent_dir: self
                        .intent_log_dir
                        .as_ref()
                        .map(|p| p.display().to_string()),
                }
            }
            MetadataMode::External => {
                let meta_dir = self
                    .intent_log_dir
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
                MetadataStatus::External {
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
    use crate::coordinator::boot::drive_to_completion;
    use crate::disk::gpt::{generate_gpt_uuid, plan_member_gpt, read_gpt, write_gpt_layout};
    use crate::disk::member_format::{
        data_meta_geometry, format_parity_intent, generate_guid, geometry_from_anchor,
        intent_params_with_epoch, parity_meta_geometry, write_member_anchor_v2,
    };
    use crate::io::uring_dev::UringReactor;
    use ferraid_core::file_dev::FileDev;
    use ferraid_core::meta::{
        ARRAY_META_FORMAT_VERSION, DataDiskIdentity, MemberMeta, ParityScheme,
    };
    use ferraid_core::meta_region::{
        FERRAID_META_TYPE_GUID_BYTES, FERRAID_PARITY_TYPE_GUID_BYTES, MEMBER_META_TAIL_BYTES,
        probe_anchor,
    };
    use std::fs::OpenOptions;
    use std::path::{Path, PathBuf};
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

    fn format_gpt_fixture(name: &str, d0: &Path, p0: &Path, host_config_dir: &Path) {
        let disk_len: u64 = 20 << 20;
        let lbs: u64 = 512;
        let granule: u64 = 4096;
        let region: u64 = 64 << 10;

        for p in [d0, p0] {
            let f = std::fs::File::create(p).unwrap();
            f.set_len(disk_len).unwrap();
        }

        let array_guid = generate_guid().unwrap();
        let d0_guid = generate_guid().unwrap();
        let p0_guid = generate_guid().unwrap();

        let d0_file = OpenOptions::new().read(true).write(true).open(d0).unwrap();
        let d0_specs = plan_member_gpt(
            disk_len,
            lbs,
            MemberRole::Data,
            &format!("ferraid-data-{name}"),
            name,
            MEMBER_META_TAIL_BYTES,
        )
        .unwrap();
        let d0_tbl = write_gpt_layout(
            &d0_file,
            disk_len,
            lbs,
            generate_gpt_uuid().unwrap(),
            &d0_specs,
        )
        .unwrap();
        let d0_p1 = d0_tbl.partition(1).unwrap();
        let d0_p2 = d0_tbl.find_by_type(&FERRAID_META_TYPE_GUID_BYTES)[0];
        let d0_p1_len = d0_p1.len_bytes(lbs);
        let d0_p2_geom = data_meta_geometry(d0_p2.len_bytes(lbs)).unwrap();
        let d0_fdev = FileDev::open(d0, true).unwrap();
        let d0_p2_win =
            WindowedDev::new(d0_fdev, d0_p2.start_bytes(lbs), d0_p2.len_bytes(lbs)).unwrap();
        smol::block_on(write_member_anchor_v2(
            &d0_p2_win,
            &d0_p2_geom,
            array_guid,
            d0_guid,
            MemberRole::Data,
        ))
        .unwrap();

        let p0_file = OpenOptions::new().read(true).write(true).open(p0).unwrap();
        let p0_specs = plan_member_gpt(
            disk_len,
            lbs,
            MemberRole::Parity,
            &format!("ferraid-parity-{name}"),
            name,
            MEMBER_META_TAIL_BYTES,
        )
        .unwrap();
        let p0_tbl = write_gpt_layout(
            &p0_file,
            disk_len,
            lbs,
            generate_gpt_uuid().unwrap(),
            &p0_specs,
        )
        .unwrap();
        let p0_p1 = p0_tbl.find_by_type(&FERRAID_PARITY_TYPE_GUID_BYTES)[0];
        let p0_p2 = p0_tbl.find_by_type(&FERRAID_META_TYPE_GUID_BYTES)[0];
        let p0_p1_len = p0_p1.len_bytes(lbs);
        let p0_p2_start = p0_p2.start_bytes(lbs);
        let p0_p2_len = p0_p2.len_bytes(lbs);
        assert_eq!(d0_p1_len, p0_p1_len);
        let p0_p2_geom = parity_meta_geometry(p0_p2_len, p0_p1_len, region).unwrap();

        let p0_fdev = FileDev::open(p0, true).unwrap();
        let p0_p2_win = WindowedDev::new(p0_fdev.clone(), p0_p2_start, p0_p2_len).unwrap();
        let intent_win =
            WindowedDev::new(p0_fdev, p0_p2_start, p0_p2_geom.intent_window_len()).unwrap();
        let iparams = intent_params_with_epoch(array_guid.uuid16(), region, p0_p1_len, 0);
        smol::block_on(format_parity_intent(intent_win, &iparams)).unwrap();
        smol::block_on(write_member_anchor_v2(
            &p0_p2_win,
            &p0_p2_geom,
            array_guid,
            p0_guid,
            MemberRole::Parity,
        ))
        .unwrap();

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
                    usable_bytes: d0_p1_len,
                    io_offset: 0,
                    slot: None,
                    parity_epoch: 0,
                    tail_geom: Some(d0_p2_geom),
                    identity: Some(DataDiskIdentity {
                        dev_len_bytes: d0_p1_len,
                        part_uuid: Some(d0_p1.part_uuid_str()),
                        gpt_disk_guid: Some(d0_tbl.disk_guid_str()),
                        hw_ids: Vec::new(),
                        file_hint: None,
                    }),
                },
                MemberMeta {
                    guid: p0_guid,
                    name: "p0".into(),
                    role: MemberRole::Parity,
                    state: MemberState::Ok,
                    usable_bytes: p0_p1_len,
                    io_offset: 0,
                    slot: None,
                    parity_epoch: 0,
                    tail_geom: Some(p0_p2_geom),
                    identity: Some(DataDiskIdentity {
                        dev_len_bytes: p0_p1_len,
                        part_uuid: Some(p0_p1.part_uuid_str()),
                        gpt_disk_guid: Some(p0_tbl.disk_guid_str()),
                        hw_ids: Vec::new(),
                        file_hint: None,
                    }),
                },
            ],
            replacements: Vec::new(),
            lineage: Vec::new(),
        };
        meta.validate().unwrap();

        let store = PosixHostConfigStore::in_base_dir(host_config_dir, array_guid);
        smol::block_on(ConfigMirror::format_with_host(
            vec![(d0_p2_win, d0_p2_geom), (p0_p2_win, p0_p2_geom)],
            store,
            meta,
        ))
        .unwrap();
    }

    fn p2_slice(path: &Path, dev: &UringDev) -> UringSlice {
        let f = std::fs::File::open(path).unwrap();
        let len = f.metadata().unwrap().len();
        let gpt = read_gpt(&f, len, 512).unwrap().expect("GPT present");
        let p2 = gpt
            .find_by_type(&FERRAID_META_TYPE_GUID_BYTES)
            .into_iter()
            .next()
            .expect("P2 present");
        UringSlice::new(dev.clone(), p2.start_bytes(512), p2.len_bytes(512))
    }

    #[test]
    fn config_manager_serializes_concurrent_commits_without_collision() {
        let dir = TmpDir::new("serial");
        let pools_dir = dir.join("pools");
        let d0 = dir.join("d0.img");
        let p0 = dir.join("p0.img");
        format_gpt_fixture("tank", &d0, &p0, &pools_dir);

        let reactor = UringReactor::new(64).unwrap();
        let exe = Rc::new(smol::LocalExecutor::new());

        let (dev0, dev1) = (
            UringDev::open(&d0, reactor.clone()).unwrap(),
            UringDev::open(&p0, reactor.clone()).unwrap(),
        );
        let s0 = p2_slice(&d0, &dev0);
        let s1 = p2_slice(&p0, &dev1);
        let (mgr, first_guid) = drive_to_completion(&exe, &reactor, async move {
            let w0 = s0.to_window().unwrap();
            let w1 = s1.to_window().unwrap();
            let a0 = probe_anchor(&w0).await.unwrap().unwrap();
            let a1 = probe_anchor(&w1).await.unwrap().unwrap();
            let g0 = geometry_from_anchor(s0.len, &a0).unwrap();
            let g1 = geometry_from_anchor(s1.len, &a1).unwrap();
            let (mirror, rep) = ConfigMirror::assemble_with_host(
                vec![(w0, g0), (w1, g1)],
                PosixHostConfigStore::disabled(),
                Some(&a0.array_guid),
                false,
            )
            .await
            .unwrap();
            let doc = mirror.current();
            let mut fanout = BTreeMap::new();
            fanout.insert(a0.disk_guid, (s0, g0));
            fanout.insert(a1.disk_guid, (s1, g1));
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
        let dir = TmpDir::new("phase2_refresh");
        let d0 = dir.join("d0.img");
        let p0 = dir.join("p0.img");
        let host_dir = dir.join("host_pool");
        std::fs::create_dir_all(&host_dir).unwrap();
        format_gpt_fixture("tank", &d0, &p0, &host_dir);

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
            let (mirror, rep) = ConfigMirror::assemble_with_host(
                vec![(w0, g0), (w1, g1)],
                store,
                Some(&a0.array_guid),
                false,
            )
            .await
            .unwrap();
            let doc = mirror.current();
            let mut fanout = BTreeMap::new();
            fanout.insert(a0.disk_guid, (s0, g0));
            fanout.insert(a1.disk_guid, (s1, g1));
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
