//! Uniform `Preview -> Confirm -> Lock & Apply` contract for all offline
//! mutating administration commands.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use anyhow::Result;
use ferraid_core::blockdev::BlockDev;
use ferraid_core::meta::{ArrayMeta, Guid};
use ferraid_datapath::disk::assemble::{
    AssembleError, InspectedPool, OfflineDisk, OfflinePool, OpenPoolOptions,
    collect_missing_active_members, inspect_pool_readonly,
};
use ferraid_datapath::disk::planner::{check_confirmations, verify_stateless_plan};
use ferraid_datapath::disk::probe::ScanConfig;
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
    pub scan: &'a ScanConfig,
    pub host_config_dir: Option<&'a Path>,
    pub run_dir: Option<&'a Path>,
}

impl<'a> LocalPoolTarget<'a> {
    /// Step 1 (strictly lockless RO): inspect a local pool without taking any
    /// `pool.lock` or device `flock`, rejecting foreign pools.
    pub(crate) fn inspect(
        &self,
        allow_bind_errors: bool,
        allow_missing_disks: bool,
    ) -> Result<InspectedPool> {
        let mut opts = OpenPoolOptions::for_pool(self.pool);
        opts.allow_missing_disks = allow_missing_disks;
        opts.read_only = true;
        opts.allow_foreign = false;
        opts.host_config_dir = self.host_config_dir.map(Path::to_path_buf);
        opts.scan = self.scan.clone();
        opts.allow_missing_payloads = true;
        opts.allow_bind_errors = allow_bind_errors;
        inspect_pool_readonly(&opts)
    }

    /// Step 3 (locked): `select_pool` -> `PoolLockGuard` (refuses `ublk.json`)
    /// -> `open_offline_pool_with_lock`.
    pub(in crate::admin) fn lock(
        &self,
        allow_bind_errors: bool,
        allow_missing_disks: bool,
        rw_member_spec: Option<&str>,
    ) -> Result<LockedPool> {
        open_pool_locked(
            self.pool,
            self.scan,
            self.host_config_dir,
            self.run_dir,
            allow_bind_errors,
            allow_missing_disks,
            rw_member_spec,
        )
    }
}

/// Zero-allocation member-presence view shared by [`InspectedPool`] and
/// [`OfflinePool`].
pub(crate) enum PresentMembers<'a> {
    Inspected {
        members: &'a BTreeMap<Guid, PathBuf>,
        intent_lens: &'a BTreeMap<Guid, u64>,
    },
    Located(&'a BTreeMap<Guid, OfflineDisk>),
}

impl<'a> PresentMembers<'a> {
    pub(crate) fn contains(&self, guid: Guid) -> bool {
        match self {
            Self::Inspected { members, .. } => members.contains_key(&guid),
            Self::Located(m) => m.contains_key(&guid),
        }
    }

    pub(crate) fn collect_paths(&self) -> Vec<PathBuf> {
        match self {
            Self::Inspected { members, .. } => members.values().cloned().collect(),
            Self::Located(m) => m.values().map(|d| d.path.clone()).collect(),
        }
    }

    /// Return `(intent_partition_len, member_disk_path)` for a present parity
    /// member carrying an on-disk GPT Partition 3 write-intent slice.
    pub(crate) fn parity_intent_len_and_path(&self, guid: Guid) -> Option<(u64, &Path)> {
        match self {
            Self::Inspected {
                members,
                intent_lens,
            } => {
                let len = *intent_lens.get(&guid)?;
                let path = members.get(&guid)?;
                Some((len, path.as_path()))
            }
            Self::Located(m) => {
                let d = m.get(&guid)?;
                let (dev, _) = d.intent_part.as_ref()?;
                Some((dev.len_bytes(), d.path.as_path()))
            }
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
            present: PresentMembers::Inspected {
                members: &p.present_members,
                intent_lens: &p.present_intent_lens,
            },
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

    /// Require every `MemberState::Ok` member (both config-bearing AND
    /// payload-only, excluding `skip`) to be present in this pool view.
    ///
    /// Hard-refuses with [`AssembleError::MissingMembers`] (`overridable: false`)
    /// listing every missing member.
    pub(crate) fn require_ok_members_present(&self, skip: Option<Guid>) -> Result<()> {
        let mut skip_set = BTreeSet::new();
        if let Some(g) = skip {
            skip_set.insert(g);
        }
        self.require_ok_members_present_excluding(&skip_set)
    }

    /// Require every active (`Ok`, `Clearing`, `Syncing`) member (excluding any
    /// GUID in `skip`) to be present, hard-refusing with
    /// [`AssembleError::MissingMembers`] (`overridable: false`) when any member
    /// is missing.
    pub(crate) fn require_ok_members_present_excluding(&self, skip: &BTreeSet<Guid>) -> Result<()> {
        let missing = collect_missing_active_members(self.meta, skip, |g| self.present.contains(g));
        if !missing.is_empty() {
            return Err(AssembleError::MissingMembers {
                pool: self.meta.array_name.to_string(),
                pool_guid: self.meta.array_guid.as_guid(),
                missing,
                overridable: false,
            }
            .into());
        }
        Ok(())
    }

    /// Require every active (`Ok`, `Clearing`, `Syncing`) member to be present
    /// unless `allow_missing_disks` is set, failing closed with an overridable
    /// [`AssembleError::MissingMembers`] (`overridable: true`).
    pub(crate) fn check_ok_members_for_recovery(&self, allow_missing_disks: bool) -> Result<()> {
        if allow_missing_disks {
            return Ok(());
        }
        let missing = collect_missing_active_members(self.meta, &BTreeSet::new(), |g| {
            self.present.contains(g)
        });
        if !missing.is_empty() {
            return Err(AssembleError::MissingMembers {
                pool: self.meta.array_name.to_string(),
                pool_guid: self.meta.array_guid.as_guid(),
                missing,
                overridable: true,
            }
            .into());
        }
        Ok(())
    }
}
