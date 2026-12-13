//! The mirrored-config concern, extracted from the coordinator loop into a
//! single owner: [`ConfigManager`].
//!
//! It bundles the four pieces of state that together implement the array's
//! durable identity/membership on the coordinator thread:
//!
//! - the config **mirror** over the live member disks, held under a
//!   single-flight commit discipline (an updater TAKES the mirror out of its
//!   cell, awaits the commit, and puts it back — no `RefCell` borrow is ever
//!   held across the `.await`, which is what keeps the executor live);
//! - the committed **document + seqno cache**, so `Status` reads are lock-free
//!   even while the mirror is momentarily absent from its cell mid-commit;
//! - the live mirror **fan-out set**, keyed by member GUID — every commit
//!   re-syncs the mirror's disk list from it, so dropping a failed disk or
//!   adopting a spare takes effect on the next write;
//! - the member GUID → **device-path** map, for `Status` reporting.
//!
//! Everything here is single-threaded `RefCell` state; handlers share it as
//! `Rc<ConfigManager>` and never leave the coordinator thread.

use std::cell::RefCell;
use std::collections::BTreeMap;

use ferraid_common::async_mutex::AsyncMutex;
use ferraid_common::config_store::{ConfigMirror, ConfigStoreError};
use ferraid_common::disk_ref::DiskRef;
use ferraid_common::meta::{ArrayMeta, Guid, MemberRole, MemberState};
use ferraid_common::meta_region::MetaGeometry;

use crate::uring_dev::UringDev;

/// One config member as the committed document records it (identity + dev
/// path only — live health and per-disk metrics are joined in by the status
/// handler, which owns the core).
pub(crate) struct ConfigMember {
    pub(crate) name: String,
    pub(crate) guid: Guid,
    pub(crate) role: MemberRole,
    pub(crate) state: MemberState,
    /// The member's array-wide position (role-local index), derived from the
    /// document's canonical order via `ArrayMeta::members_with_refs`.
    pub(crate) dref: DiskRef,
    /// Device path the member was opened from (empty when unknown — e.g. a
    /// missing failed disk served by a stand-in).
    pub(crate) dev_path: String,
}

/// The config mirror over the live member disks, serialized across concurrent
/// admin/reconciler tasks via [`AsyncMutex`] and taken out of its `RefCell`
/// during the await so no borrow ever crosses a suspension point.
type Mirror = ConfigMirror<UringDev>;

pub(crate) struct ConfigManager {
    /// Serializes concurrent commits (`ReplaceJob`, `on_fail`,
    /// `reconcile_failed_members`) so they queue cleanly instead of colliding
    /// with a fail-fast error.
    commit_lock: AsyncMutex,
    /// Single-flight cell: inside `commit_lock`, the active updater TAKES the
    /// mirror out, awaits the update, and puts it back.
    mirror: RefCell<Option<Mirror>>,
    /// Committed document + seqno, cached for lock-free `Status` reads.
    cache: RefCell<(ArrayMeta, u64)>,
    /// Live mirror fan-out set, keyed by member GUID. Handlers edit this (drop
    /// a failed disk, adopt a spare); every commit re-syncs the mirror's disk
    /// list from it.
    fanout: RefCell<BTreeMap<Guid, (UringDev, MetaGeometry)>>,
    /// Member GUID -> device path it was opened from, for `Status`.
    dev_paths: RefCell<BTreeMap<Guid, String>>,
    /// Member GUID -> `(st_dev, st_ino)` of its open backing device, so
    /// self-replace (`reattach` / replacing onto the member's own path) can
    /// recognize our own process's `flock`.
    dev_inodes: RefCell<BTreeMap<Guid, (u64, u64)>>,
}

impl ConfigManager {
    pub(crate) fn new(
        mirror: Mirror,
        doc: ArrayMeta,
        seqno: u64,
        fanout: BTreeMap<Guid, (UringDev, MetaGeometry)>,
        dev_paths: BTreeMap<Guid, String>,
        dev_inodes: BTreeMap<Guid, (u64, u64)>,
    ) -> Self {
        Self {
            commit_lock: AsyncMutex::new(),
            mirror: RefCell::new(Some(mirror)),
            cache: RefCell::new((doc, seqno)),
            fanout: RefCell::new(fanout),
            dev_paths: RefCell::new(dev_paths),
            dev_inodes: RefCell::new(dev_inodes),
        }
    }

    /// Commit one config edit through the mirror: queue on `commit_lock`
    /// (`AsyncMutex`), take the mirror out of its cell, re-sync its disk
    /// fan-out from the live set, write the next monotonic seqno to every disk,
    /// refresh the doc cache, and put the mirror back.
    ///
    /// If a disk in the fan-out fails fatally mid-commit, that peer is pruned
    /// from `fanout` and the commit retries on the remaining active disks with
    /// a fresh monotonic seqno — so `ReplaceJob`'s completing commit succeeds
    /// as long as at least one mirror disk survives.
    ///
    /// No `RefCell` borrow is held across any `.await`.
    pub(crate) async fn commit(&self, mut edit: impl FnMut(&mut ArrayMeta)) -> Result<u64, String> {
        let _guard = self.commit_lock.lock().await;
        loop {
            let Some(mut mirror) = self.mirror.borrow_mut().take() else {
                return Err("config mirror unavailable (internal error)".into());
            };
            let fanout_entries: Vec<(Guid, UringDev, MetaGeometry)> = self
                .fanout
                .borrow()
                .iter()
                .map(|(&g, (d, geom))| (g, d.clone(), *geom))
                .collect();
            if fanout_entries.is_empty() {
                *self.mirror.borrow_mut() = Some(mirror);
                return Err("config update failed: no active mirror disks remain".into());
            }
            let disks: Vec<(UringDev, MetaGeometry)> = fanout_entries
                .iter()
                .map(|(_, d, geom)| (d.clone(), *geom))
                .collect();
            mirror.set_disks(disks);
            let res = mirror.update_reporting_failed(|m| edit(m)).await;
            match res {
                Ok(seqno) => {
                    *self.cache.borrow_mut() = (mirror.current(), seqno);
                    *self.mirror.borrow_mut() = Some(mirror);
                    return Ok(seqno);
                }
                Err((Some(idx), ConfigStoreError::Dev(e))) if e.is_fatal() => {
                    let dead_guid = fanout_entries[idx].0;
                    log::warn!(
                        "config commit failed fatally on member {dead_guid}: {e}; \
                         dropping it from mirror fan-out and retrying"
                    );
                    self.fanout.borrow_mut().remove(&dead_guid);
                    *self.mirror.borrow_mut() = Some(mirror);
                    continue;
                }
                Err((_, e)) => {
                    *self.mirror.borrow_mut() = Some(mirror);
                    return Err(format!("config update failed: {e}"));
                }
            }
        }
    }

    /// The cached committed document + seqno (what `on_status` reads).
    pub(crate) fn current(&self) -> (ArrayMeta, u64) {
        self.cache.borrow().clone()
    }

    /// True while a config commit is actively awaiting disk IO. Lets the
    /// best-effort tick reconciler skip redundant ticks instead of queueing
    /// behind an already-running commit.
    pub(crate) fn commit_in_flight(&self) -> bool {
        self.mirror.borrow().is_none()
    }

    /// The device path member `guid` was opened from, if one is recorded.
    /// `None` when the member is unknown OR was assembled with a stand-in for
    /// a missing disk (stand-ins record an empty path — there is no real
    /// device to reopen).
    pub(crate) fn dev_path(&self, guid: Guid) -> Option<String> {
        self.dev_paths
            .borrow()
            .get(&guid)
            .filter(|p| !p.is_empty())
            .cloned()
    }

    /// `(st_dev, st_ino)` recorded for `guid`, if backed by a real device.
    pub(crate) fn dev_inode(&self, guid: Guid) -> Option<(u64, u64)> {
        self.dev_inodes.borrow().get(&guid).copied()
    }

    /// Resolve a `disk` spec (config member NAME first, then an unambiguous
    /// member-GUID hex prefix of >= 8 characters) to its `DiskRef` (role-local
    /// position), GUID and role.
    pub(crate) fn resolve(&self, spec: &str) -> Result<(DiskRef, Guid, MemberRole), String> {
        let cache = self.cache.borrow();
        let doc = &cache.0;
        let target = doc.resolve_member_spec(spec)?;
        doc.members_with_refs()
            .find(|(m, _)| m.guid == target.guid)
            .map(|(m, dref)| (dref, m.guid, m.role))
            .ok_or_else(|| format!("no such member: {spec}"))
    }

    /// Drop a member from the fan-out set (a failed disk is never written
    /// again; a replaced disk is superseded by its spare).
    pub(crate) fn drop_from_fanout(&self, guid: Guid) {
        self.fanout.borrow_mut().remove(&guid);
    }

    /// Adopt a device into the fan-out set (a rebuilt spare taking over a slot).
    pub(crate) fn add_to_fanout(&self, guid: Guid, dev: UringDev, geom: MetaGeometry) {
        self.fanout.borrow_mut().insert(guid, (dev, geom));
    }

    /// Swap a member's device-path and inode entries (rebuild completion: the
    /// spare's path/inode replaces the old disk's).
    pub(crate) fn replace_dev_path(
        &self,
        old: Guid,
        new: Guid,
        path: String,
        inode: Option<(u64, u64)>,
    ) {
        let mut paths = self.dev_paths.borrow_mut();
        paths.remove(&old);
        paths.insert(new, path);
        let mut inodes = self.dev_inodes.borrow_mut();
        inodes.remove(&old);
        if let Some(ino) = inode {
            inodes.insert(new, ino);
        }
    }

    /// Project the committed document's members onto the `Status` wire type,
    /// attaching each member's `DiskRef` (via `ArrayMeta::members_with_refs`,
    /// the one authority for the config-order -> role-local-position map) and
    /// its device path (empty when unknown — e.g. a missing failed disk
    /// served by a stand-in).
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
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::coordinator::boot::drive_to_completion;
    use crate::member_format::config_slot_bytes;
    use crate::pool_create::format_pool;
    use crate::uring_dev::UringReactor;
    use ferraid_common::blockdev::BlockDev;
    use ferraid_common::meta_region::{META_RESERVE_BYTES, probe_anchor};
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
            let (mirror, rep) = ConfigMirror::assemble(
                vec![(dev0.clone(), g0), (dev1.clone(), g1)],
                Some(&a0.array_guid),
            )
            .await
            .unwrap();
            let doc = mirror.current();
            let mut fanout = BTreeMap::new();
            fanout.insert(a0.disk_guid, (dev0, g0));
            fanout.insert(a1.disk_guid, (dev1, g1));
            let mgr = Rc::new(ConfigManager::new(
                mirror,
                doc,
                rep.adopted_seqno,
                fanout,
                BTreeMap::new(),
                BTreeMap::new(),
            ));
            (mgr, a0.disk_guid)
        })
        .unwrap();

        // Launch two concurrent commits on the same LocalExecutor; the
        // AsyncMutex must serialize them so BOTH succeed with distinct
        // monotonic seqnos and neither fails fast.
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
}
