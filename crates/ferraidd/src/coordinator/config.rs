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

use ferraid_common::config_store::ConfigMirror;
use ferraid_common::disk_ref::DiskRef;
use ferraid_common::meta::{ArrayMeta, Guid, MemberRole};
use ferraid_common::meta_region::MetaGeometry;

use ferraid_common::meta::MemberState;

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

/// The config mirror over the live member disks. Admin updates are kept
/// single-flight without holding a `RefCell` borrow across an await: an
/// updater TAKES the mirror out of the cell, awaits the commit, and puts it
/// back (concurrent updates get a retryable error — admin verbs are rare).
type Mirror = ConfigMirror<UringDev>;

pub(crate) struct ConfigManager {
    /// Single-flight commit discipline: an updater TAKES the mirror out,
    /// awaits the commit, puts it back.
    mirror: RefCell<Option<Mirror>>,
    /// Committed document + seqno, cached for lock-free `Status` reads.
    /// Private: it exists only because the mirror is absent from its cell
    /// mid-commit, so `current()`/`Status` cannot read the seqno/doc off the
    /// mirror itself during an update.
    cache: RefCell<(ArrayMeta, u64)>,
    /// Live mirror fan-out set, keyed by member GUID. Handlers edit this (drop
    /// a failed disk, adopt a spare); every commit re-syncs the mirror's disk
    /// list from it.
    fanout: RefCell<BTreeMap<Guid, (UringDev, MetaGeometry)>>,
    /// Member GUID -> device path it was opened from, for `Status`.
    dev_paths: RefCell<BTreeMap<Guid, String>>,
}

impl ConfigManager {
    pub(crate) fn new(
        mirror: Mirror,
        doc: ArrayMeta,
        seqno: u64,
        fanout: BTreeMap<Guid, (UringDev, MetaGeometry)>,
        dev_paths: BTreeMap<Guid, String>,
    ) -> Self {
        Self {
            mirror: RefCell::new(Some(mirror)),
            cache: RefCell::new((doc, seqno)),
            fanout: RefCell::new(fanout),
            dev_paths: RefCell::new(dev_paths),
        }
    }

    /// Commit one config edit through the mirror: take the mirror out of its
    /// cell (single-flight), re-sync its disk fan-out from the live set, write
    /// seqno+1 to every disk, refresh the doc cache, and put the mirror back.
    ///
    /// No `RefCell` borrow is held across the `.await`: the take/put pattern is
    /// the mechanism, and it must be preserved precisely.
    ///
    /// NOT cancellation-safe: if a `commit` future is dropped mid-await, the
    /// mirror is never put back in its cell and every later commit fails
    /// "another config update is in flight" forever. That is currently
    /// unreachable — commits run only inside detached, inflight-counted
    /// coordinator tasks that are always polled to completion (the service
    /// loop exits only once `inflight == 0`), never dropped mid-flight.
    /// Revisit this before giving coordinator tasks timeouts or cancellation.
    pub(crate) async fn commit(&self, edit: impl FnOnce(&mut ArrayMeta)) -> Result<u64, String> {
        let Some(mut mirror) = self.mirror.borrow_mut().take() else {
            return Err("another config update is in flight; retry".into());
        };
        let disks: Vec<(UringDev, MetaGeometry)> = self.fanout.borrow().values().cloned().collect();
        mirror.set_disks(disks);
        let res = mirror.update(edit).await;
        let out = match res {
            Ok(seqno) => {
                *self.cache.borrow_mut() = (mirror.current(), seqno);
                Ok(seqno)
            }
            Err(e) => Err(format!("config update failed: {e}")),
        };
        *self.mirror.borrow_mut() = Some(mirror);
        out
    }

    /// The cached committed document + seqno (what `on_status` reads).
    pub(crate) fn current(&self) -> (ArrayMeta, u64) {
        self.cache.borrow().clone()
    }

    /// True while a config commit is in flight (the mirror is taken out of
    /// its cell). Lets best-effort callers — the tick-driven health
    /// reconciler — skip a round instead of colliding with the single-flight
    /// discipline; a `commit` attempted anyway fails fast with a retryable
    /// error, never queues.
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

    /// Swap a member's device-path entry (rebuild completion: the spare's path
    /// replaces the old disk's).
    pub(crate) fn replace_dev_path(&self, old: Guid, new: Guid, path: String) {
        let mut paths = self.dev_paths.borrow_mut();
        paths.remove(&old);
        paths.insert(new, path);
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
