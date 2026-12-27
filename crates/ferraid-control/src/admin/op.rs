//! Uniform `Preview -> Confirm -> Lock & Apply` contract for all offline
//! mutating administration commands.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use anyhow::{Result, bail};
use ferraid_core::meta::{ArrayMeta, Guid, MemberState};
use ferraid_datapath::disk::assemble::{
    InspectedPool, OfflineDisk, OfflinePool, OpenPoolOptions, inspect_pool_readonly,
};
use ferraid_datapath::disk::planner::{check_confirmations, verify_stateless_plan};
use ferraid_proto::rpc::{ActionPlan, ConfirmFlags};

use super::pool_admin::{LockedPool, open_pool_locked};

/// Uniform contract implemented by all 8 offline mutating commands.
///
/// Dry-run runs only [`OfflineOp::preview`]. Wet-run runs `preview()` ->
/// confirmation -> `apply(Some(&plan))`.
pub trait OfflineOp {
    type Report;

    /// Strictly lockless read-only inspection, full validation, and
    /// [`ActionPlan`] derivation.
    fn preview(&self) -> Result<ActionPlan>;

    /// Acquire locks (`PoolLockGuard` + `ExclusiveBacking`), re-run the same
    /// `plan_*` core on held descriptors, verify `expected` via
    /// [`verify_stateless_plan`], and commit mutations.
    fn apply(&self, expected: Option<&ActionPlan>) -> Result<Self::Report>;

    /// Caller-supplied safety confirmation flags.
    fn confirm_flags(&self) -> ConfirmFlags {
        ConfirmFlags::default()
    }
}

/// Zero-I/O compare-and-swap and confirmation check invoked under lock by every
/// [`OfflineOp::apply`].
pub(crate) fn verify_expected_plan(
    expected: Option<&ActionPlan>,
    live: &ActionPlan,
    confirm: &ConfirmFlags,
) -> Result<()> {
    match expected {
        Some(prev) => {
            verify_stateless_plan(live, &prev.target_fingerprint, prev.config_seqno, confirm)?
        }
        None => check_confirmations(&live.required_confirmations, confirm)?,
    }
    Ok(())
}

/// Ordered verification for ops with per-target preflight outcomes:
/// - `expected.is_some()`: check `StalePlan`/confirmations FIRST, then enforce
///   mounts/holders and policy outcomes unconditionally.
/// - `expected.is_none()`: enforce mounts/holders and exact
///   `ForeignMember`/`PreFlightFailed` outcomes FIRST, then check confirmations.
pub(crate) fn verify_plan_and_outcomes(
    expected: Option<&ActionPlan>,
    live: &ActionPlan,
    confirm: &ConfirmFlags,
    enforce: impl FnOnce() -> Result<()>,
) -> Result<()> {
    if expected.is_some() {
        verify_expected_plan(expected, live, confirm)?;
        enforce()
    } else {
        enforce()?;
        verify_expected_plan(None, live, confirm)
    }
}

/// Locator parameters shared by the 5 local existing-pool ops (`Add`, `Remove`,
/// `Rename`, `Recover`, `Rebind`).
#[derive(Clone, Copy)]
pub struct LocalPoolTarget<'a> {
    pub pool: &'a str,
    pub member_devices: &'a [PathBuf],
    pub host_config_dir: Option<&'a Path>,
    pub run_dir: Option<&'a Path>,
}

impl<'a> LocalPoolTarget<'a> {
    /// Step 1 (strictly lockless RO): inspect a local pool without taking any
    /// `pool.lock` or device `flock`, rejecting foreign pools.
    pub(crate) fn inspect(&self, allow_bind_errors: bool) -> Result<InspectedPool> {
        let mut opts = OpenPoolOptions::for_pool(self.pool);
        opts.allow_degraded = true;
        opts.read_only = true;
        opts.allow_foreign = false;
        opts.host_config_dir = self.host_config_dir.map(Path::to_path_buf);
        opts.auto_scan_when_empty = false;
        opts.reject_other_disk_pools = true;
        opts.allow_missing_payloads = true;
        opts.allow_bind_errors = allow_bind_errors || self.member_devices.is_empty();
        inspect_pool_readonly(self.member_devices, &opts)
    }

    /// Step 3 (locked): `select_pool` -> `PoolLockGuard` (refuses `ublk.json`)
    /// -> `open_offline_pool_with_lock`.
    pub(in crate::admin) fn lock(
        &self,
        allow_bind_errors: bool,
        rw_member_spec: Option<&str>,
    ) -> Result<LockedPool> {
        open_pool_locked(
            self.pool,
            self.member_devices,
            self.host_config_dir,
            self.run_dir,
            allow_bind_errors,
            rw_member_spec,
        )
    }
}

/// Zero-allocation member-presence view shared by [`InspectedPool`] and
/// [`OfflinePool`].
pub(crate) enum PresentMembers<'a> {
    Inspected(&'a BTreeMap<Guid, PathBuf>),
    Located(&'a BTreeMap<Guid, OfflineDisk>),
}

impl<'a> PresentMembers<'a> {
    pub(crate) fn contains(&self, guid: Guid) -> bool {
        match self {
            Self::Inspected(m) => m.contains_key(&guid),
            Self::Located(m) => m.contains_key(&guid),
        }
    }

    pub(crate) fn collect_paths(&self) -> Vec<PathBuf> {
        match self {
            Self::Inspected(m) => m.values().cloned().collect(),
            Self::Located(m) => m.values().map(|d| d.path.clone()).collect(),
        }
    }
}

/// Minimal read-only view of a local pool passed to shared `plan_*` functions.
pub(crate) struct PoolView<'a> {
    pub meta: &'a ArrayMeta,
    pub seqno: u64,
    pub host_config_dir: &'a Path,
    pub present: PresentMembers<'a>,
}

impl<'a> PoolView<'a> {
    pub(crate) fn from_inspected(p: &'a InspectedPool) -> Self {
        Self {
            meta: &p.meta,
            seqno: p.seqno,
            host_config_dir: &p.host_config_dir,
            present: PresentMembers::Inspected(&p.present_members),
        }
    }

    pub(crate) fn from_offline(p: &'a OfflinePool) -> Self {
        Self {
            meta: &p.meta,
            seqno: p.seqno,
            host_config_dir: &p.host_config_dir,
            present: PresentMembers::Located(&p.disks),
        }
    }

    /// Require every config-bearing `state: ok` member (except `skip`, if given)
    /// to be present in this pool view.
    pub(crate) fn require_ok_members_present(&self, skip: Option<Guid>) -> Result<()> {
        for m in &self.meta.members {
            if m.state != MemberState::Ok || Some(m.part_uuid.as_guid()) == skip {
                continue;
            }
            if m.has_config() && !self.present.contains(m.part_uuid.as_guid()) {
                bail!(
                    "member {} ({}) is not among the given/scanned devices; every ok config-bearing \
                     member must be attached for offline pool changes",
                    m.label(),
                    m.part_uuid
                );
            }
        }
        Ok(())
    }
}
