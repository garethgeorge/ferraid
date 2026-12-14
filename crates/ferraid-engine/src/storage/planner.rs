//! Shared anti-TOCTOU two-step `ActionPlan -> Execute` guard (Design 02 §4.3).
//!
//! Used identically by Ring-2 online actions on `pool.sock` (`PoolRename`,
//! `DiskFail`, `DiskReplace`, `DiskReattach`, `DiskRename`), Ring-3 offline
//! actions on `admin.sock`, and direct CLI execution:
//!
//! 1. **Phase 1 (`Plan`):** Read-only probe of target devices (`st_rdev` or
//!    `(st_dev, st_ino)`, byte length, `/proc/self/mountinfo` mounts,
//!    `/sys/dev/block/.../holders`, foreign signatures / ferraid anchors) +
//!    current pool `config_seqno`. Produces a deterministic SHA-256
//!    `target_fingerprint`, structured [`PlanImpact`]s, and required
//!    [`ConfirmFlags`], caching the pending plan (`ttl_secs = 120`, cap `32`
//!    plans per process, evicting oldest).
//! 2. **Phase 2 (`Execute`):** Re-probes the target devices and `config_seqno`,
//!    verifies `plan_token` exists and has not expired
//!    ([`ConflictReason::PlanExpired`]), verifies `target_fingerprint` matches
//!    bit-for-bit ([`ConflictReason::StalePlan`]), and validates every bit of
//!    `required_confirmations` before executing.

use std::collections::VecDeque;
use std::fmt;
use std::fs::File;
use std::os::unix::fs::{FileTypeExt, MetadataExt};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use ferraid_core::meta::{Guid, MemberRole, MetadataMode, ParityScheme};
use ferraid_proto::rpc::{
    ActionPlan, ConfirmFlags, ConflictReason, PlanAction, PlanImpact, VdevMount,
};
use sha2::{Digest, Sha256};

use crate::control::mountinfo;
use crate::datapath::ublk::passthrough::backing_geometry;
use crate::storage::pool_lock::validate_safe_name;
use crate::storage::preflight::{ForeignSignature, probe_foreign_signatures};

/// Default pending plan TTL in seconds (Design 02 §4.3).
pub const DEFAULT_PLAN_TTL_SECS: u64 = 120;

/// Maximum number of pending plans retained per process (evicting oldest).
pub const MAX_PENDING_PLANS: usize = 32;

/// Read-only probe snapshot of a single target device, contributing both to
/// [`compute_target_fingerprint`] and to [`PlanImpact`] derivation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProbedDevice {
    pub display_path: String,
    pub canonical_key: String,
    pub exists: bool,
    pub len_bytes: u64,
    pub signatures: Vec<String>,
    pub fs_kind: Option<String>,
    pub has_ferraid_anchor: bool,
    pub mounts: Vec<VdevMount>,
    pub holders: Vec<String>,
}

/// Probe `path` strictly read-only to capture its device identity (`st_rdev` or
/// `st_dev+st_ino`), byte length, mounts, sysfs holders, and foreign
/// signatures/anchors. Never fails on a missing path — records `exists: false`
/// so appearance/disappearance between Plan and Execute reliably triggers
/// [`ConflictReason::StalePlan`].
pub fn probe_device(path: &Path) -> ProbedDevice {
    let display_path = path.display().to_string();
    let canon = std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
    let Ok(md) = std::fs::metadata(&canon) else {
        return ProbedDevice {
            display_path,
            canonical_key: format!("missing:{}", canon.display()),
            exists: false,
            len_bytes: 0,
            signatures: Vec::new(),
            fs_kind: None,
            has_ferraid_anchor: false,
            mounts: Vec::new(),
            holders: Vec::new(),
        };
    };

    let ft = md.file_type();
    let is_block = ft.is_block_device();
    let canonical_key = if is_block {
        let rdev = md.rdev();
        format!("blk:{}:{}", libc::major(rdev), libc::minor(rdev))
    } else {
        format!("file:{}:{}", md.dev(), md.ino())
    };

    let mut len_bytes = md.len();
    let mut logical_bs = 512u64;
    let mut signatures = Vec::new();
    let mut fs_kind = None;
    let mut has_ferraid_anchor = false;

    if let Ok(file) = File::open(&canon) {
        if let Ok(geo) = backing_geometry(&file) {
            len_bytes = geo.size_bytes;
            logical_bs = 1u64 << geo.logical_bs_shift;
        }
        if let Ok(sigs) = probe_foreign_signatures(&file, len_bytes, logical_bs) {
            for sig in sigs {
                match &sig {
                    ForeignSignature::Filesystem(fs) => {
                        if fs_kind.is_none() {
                            fs_kind = Some(format!("{:?}", fs.kind).to_ascii_lowercase());
                        }
                    }
                    ForeignSignature::FerraidAnchor { .. } => {
                        has_ferraid_anchor = true;
                    }
                    _ => {}
                }
                signatures.push(sig.to_string());
            }
            signatures.sort();
            signatures.dedup();
        }
    }

    let mounts = if is_block {
        mountinfo::mounts_for_bdev(&canon)
            .unwrap_or_default()
            .into_iter()
            .map(|m| VdevMount {
                mountpoint: m.mountpoint,
                fstype: m.fstype,
                read_only: m.read_only,
                source: m.source,
            })
            .collect()
    } else {
        Vec::new()
    };

    let holders = if is_block {
        let rdev = md.rdev();
        let maj = libc::major(rdev);
        let min = libc::minor(rdev);
        let mut h = Vec::new();
        if let Ok(rd) = std::fs::read_dir(format!("/sys/dev/block/{maj}:{min}/holders")) {
            for entry in rd.flatten() {
                h.push(entry.file_name().to_string_lossy().into_owned());
            }
            h.sort();
        }
        h
    } else {
        Vec::new()
    };

    ProbedDevice {
        display_path,
        canonical_key,
        exists: true,
        len_bytes,
        signatures,
        fs_kind,
        has_ferraid_anchor,
        mounts,
        holders,
    }
}

/// Compute the deterministic lowercase hex SHA-256 `target_fingerprint` over
/// `pool_guid` (if any), `config_seqno`, and sorted [`ProbedDevice`] identities
/// (`st_rdev`/`st_dev+st_ino`, length, anchors/signatures, mounts, holders).
pub fn compute_target_fingerprint(
    probed: &[ProbedDevice],
    config_seqno: u64,
    pool_guid: Option<Guid>,
) -> String {
    let mut sorted: Vec<&ProbedDevice> = probed.iter().collect();
    sorted.sort_by(|a, b| {
        a.canonical_key
            .cmp(&b.canonical_key)
            .then_with(|| a.display_path.cmp(&b.display_path))
    });
    sorted.dedup_by(|a, b| a.canonical_key == b.canonical_key && a.exists == b.exists);

    let mut hasher = Sha256::new();
    hasher.update(b"ferraid-plan-fp-v2\0");
    if let Some(g) = pool_guid {
        hasher.update(g.0);
    } else {
        hasher.update([0u8; 32]);
    }
    hasher.update(config_seqno.to_le_bytes());
    hasher.update((sorted.len() as u64).to_le_bytes());

    for dev in sorted {
        hasher.update(if dev.exists { [1u8] } else { [0u8] });
        hash_str(&mut hasher, &dev.canonical_key);
        hasher.update(dev.len_bytes.to_le_bytes());
        hasher.update((dev.signatures.len() as u64).to_le_bytes());
        for s in &dev.signatures {
            hash_str(&mut hasher, s);
        }
        hasher.update((dev.mounts.len() as u64).to_le_bytes());
        for m in &dev.mounts {
            hash_str(&mut hasher, &m.mountpoint);
            hash_str(&mut hasher, &m.fstype);
            hasher.update([u8::from(m.read_only)]);
            hash_str(&mut hasher, &m.source);
        }
        hasher.update((dev.holders.len() as u64).to_le_bytes());
        for h in &dev.holders {
            hash_str(&mut hasher, h);
        }
    }

    hex_lower(&hasher.finalize())
}

/// Convenience helper probing a slice of device paths and computing their
/// deterministic `target_fingerprint`.
pub fn fingerprint_paths(
    paths: &[PathBuf],
    config_seqno: u64,
    pool_guid: Option<Guid>,
) -> (Vec<ProbedDevice>, String) {
    let probed: Vec<ProbedDevice> = paths.iter().map(|p| probe_device(p)).collect();
    let fp = compute_target_fingerprint(&probed, config_seqno, pool_guid);
    (probed, fp)
}

/// Context about a live pool passed to [`build_online_plan_details`] for
/// Ring-2 online actions.
pub struct OnlinePoolContext<'a> {
    pub pool_name: &'a str,
    pub pool_guid: Guid,
    pub config_seqno: u64,
    pub parity_cover: u64,
    pub healthy_parity_count: u32,
    pub degraded_member_count: u32,
    /// Optional resolved target member `(name, role, recorded_dev_path)`.
    pub target_member: Option<(String, MemberRole, Option<PathBuf>)>,
}

/// Result of deriving impacts, summary, target paths, and required
/// confirmations for a [`PlanAction`].
#[derive(Debug, Clone)]
pub struct DerivedPlan {
    pub summary: String,
    pub target_paths: Vec<PathBuf>,
    pub target_fingerprint: String,
    pub impacts: Vec<PlanImpact>,
    pub required_confirmations: ConfirmFlags,
}

/// Derive impacts, confirmations, and anti-TOCTOU fingerprint for an online
/// Ring-2 [`PlanAction`].
pub fn derive_online_plan(
    action: &PlanAction,
    ctx: &OnlinePoolContext<'_>,
) -> Result<DerivedPlan, String> {
    let mut impacts = Vec::new();
    let mut confirm = ConfirmFlags::default();
    let mut target_paths = Vec::new();

    let summary = match action {
        PlanAction::PoolRename { new_name } => {
            validate_safe_name(new_name).map_err(|e| format!("{e:#}"))?;
            format!("rename pool '{}' -> '{}'", ctx.pool_name, new_name)
        }
        PlanAction::DiskRename { disk, new_name } => {
            validate_safe_name(new_name).map_err(|e| format!("{e:#}"))?;
            let target_name = ctx
                .target_member
                .as_ref()
                .map(|(n, _, _)| n.as_str())
                .unwrap_or(disk.as_str());
            format!(
                "rename disk '{target_name}' -> '{new_name}' in pool '{}'",
                ctx.pool_name
            )
        }
        PlanAction::DiskFail { disk } => {
            let (name, _role, rec_path) = ctx
                .target_member
                .as_ref()
                .ok_or_else(|| format!("unknown member '{disk}'"))?;
            if let Some(p) = rec_path {
                target_paths.push(p.clone());
            }
            let remaining_ft = ctx
                .healthy_parity_count
                .saturating_sub(ctx.degraded_member_count.saturating_add(1));
            impacts.push(PlanImpact::DegradesRedundancy {
                remaining_fault_tolerance: remaining_ft,
            });
            format!("mark disk '{name}' failed in pool '{}'", ctx.pool_name)
        }
        PlanAction::DiskReplace { disk, new_dev } => {
            let (name, _role, _rec_path) = ctx
                .target_member
                .as_ref()
                .ok_or_else(|| format!("unknown member '{disk}'"))?;
            let path = PathBuf::from(new_dev);
            target_paths.push(path.clone());
            let probed = probe_device(&path);
            impacts.push(PlanImpact::DestroysData {
                device: new_dev.clone(),
                detail: format!("target device will be overwritten by rebuild of '{name}'"),
            });
            if !probed.mounts.is_empty() {
                impacts.push(PlanImpact::MountedVdev {
                    vdev: new_dev.clone(),
                    mounts: probed.mounts.clone(),
                });
            }
            if !probed.signatures.is_empty() {
                for sig in &probed.signatures {
                    impacts.push(PlanImpact::ForeignSignature {
                        device: new_dev.clone(),
                        signature: sig.clone(),
                    });
                }
                confirm.force = true;
            }
            format!(
                "replace disk '{name}' with '{new_dev}' in pool '{}'",
                ctx.pool_name
            )
        }
        PlanAction::DiskReattach { disk } => {
            let (name, _role, rec_path) = ctx
                .target_member
                .as_ref()
                .ok_or_else(|| format!("unknown member '{disk}'"))?;
            let path = rec_path.clone().ok_or_else(|| {
                format!(
                    "member '{name}' has no recorded device path; use `disk replace` with an explicit device"
                )
            })?;
            target_paths.push(path.clone());
            impacts.push(PlanImpact::DestroysData {
                device: path.display().to_string(),
                detail: format!("member '{name}' will be rebuilt onto its recorded device"),
            });
            format!(
                "reattach and rebuild disk '{name}' onto '{}' in pool '{}'",
                path.display(),
                ctx.pool_name
            )
        }
        _ => {
            return Err(
                "action is an offline/host Ring-3 operation and cannot be planned on pool.sock"
                    .into(),
            );
        }
    };

    let (_probed, target_fingerprint) =
        fingerprint_paths(&target_paths, ctx.config_seqno, Some(ctx.pool_guid));

    Ok(DerivedPlan {
        summary,
        target_paths,
        target_fingerprint,
        impacts,
        required_confirmations: confirm,
    })
}

/// Derive impacts, confirmations, and anti-TOCTOU fingerprint for an offline /
/// Ring-3 [`PlanAction`] (shared by CLI and optional `admin.sock`).
pub fn derive_offline_plan(
    action: &PlanAction,
    config_seqno: u64,
    pool_guid: Option<Guid>,
    parity_cover_hint: u64,
) -> Result<DerivedPlan, String> {
    let mut impacts = Vec::new();
    let mut confirm = ConfirmFlags::default();
    let mut target_paths = Vec::new();

    let summary = match action {
        PlanAction::PoolCreate(spec) => {
            validate_safe_name(&spec.pool).map_err(|e| format!("{e:#}"))?;
            let mut max_data_len = 0u64;
            for d in &spec.data {
                let p = PathBuf::from(d);
                target_paths.push(p.clone());
                let probed = probe_device(&p);
                max_data_len = max_data_len.max(probed.len_bytes);
                if !probed.mounts.is_empty() {
                    impacts.push(PlanImpact::MountedVdev {
                        vdev: d.clone(),
                        mounts: probed.mounts.clone(),
                    });
                }
                if probed.fs_kind.is_some() {
                    impacts.push(PlanImpact::AdoptsExistingData {
                        device: d.clone(),
                        fstype: probed.fs_kind.clone(),
                    });
                    confirm.adopt = true;
                } else if !probed.signatures.is_empty() {
                    for sig in &probed.signatures {
                        impacts.push(PlanImpact::ForeignSignature {
                            device: d.clone(),
                            signature: sig.clone(),
                        });
                    }
                    confirm.force = true;
                }
            }
            for par in &spec.parity {
                let p = PathBuf::from(par);
                target_paths.push(p.clone());
                let probed = probe_device(&p);
                impacts.push(PlanImpact::DestroysData {
                    device: par.clone(),
                    detail: "parity disk contents will be overwritten".into(),
                });
                if !probed.mounts.is_empty() {
                    impacts.push(PlanImpact::MountedVdev {
                        vdev: par.clone(),
                        mounts: probed.mounts.clone(),
                    });
                }
                if !probed.signatures.is_empty() {
                    for sig in &probed.signatures {
                        impacts.push(PlanImpact::ForeignSignature {
                            device: par.clone(),
                            signature: sig.clone(),
                        });
                    }
                    confirm.force = true;
                }
            }
            if max_data_len > 0 {
                impacts.push(PlanImpact::FullParityResync {
                    bytes: max_data_len,
                });
            }
            if spec.metadata_mode == MetadataMode::OffArray
                && spec.parity.len() >= 2
                && spec.config_backups.is_empty()
            {
                impacts.push(PlanImpact::SingleConfigCopyWarning {
                    parity_count: spec.parity.len(),
                });
            }
            format!(
                "create pool '{}' ({} data + {} parity)",
                spec.pool,
                spec.data.len(),
                spec.parity.len()
            )
        }
        PlanAction::PoolImport {
            pool_or_guid,
            assume_clean,
        } => {
            if !assume_clean && parity_cover_hint > 0 {
                impacts.push(PlanImpact::FullParityResync {
                    bytes: parity_cover_hint,
                });
            }
            format!("import foreign pool '{pool_or_guid}'")
        }
        PlanAction::PoolRecover { pool } => format!("recover config mirror for pool '{pool}'"),
        PlanAction::DiskAdd {
            pool,
            devices,
            zeroed_slot,
        } => {
            let mut max_added = 0u64;
            for d in devices {
                let p = PathBuf::from(d);
                target_paths.push(p.clone());
                let probed = probe_device(&p);
                max_added = max_added.max(probed.len_bytes);
                if probed.fs_kind.is_some() {
                    impacts.push(PlanImpact::AdoptsExistingData {
                        device: d.clone(),
                        fstype: probed.fs_kind.clone(),
                    });
                    confirm.adopt = true;
                } else if !probed.signatures.is_empty() {
                    for sig in &probed.signatures {
                        impacts.push(PlanImpact::ForeignSignature {
                            device: d.clone(),
                            signature: sig.clone(),
                        });
                    }
                    confirm.force = true;
                }
            }
            if zeroed_slot.is_none() {
                impacts.push(PlanImpact::FullParityResync {
                    bytes: parity_cover_hint.max(max_added),
                });
            }
            format!("add {} data disk(s) to pool '{pool}'", devices.len())
        }
        PlanAction::DiskRemove { pool, disk, wipe } => {
            if *wipe {
                impacts.push(PlanImpact::DestroysData {
                    device: disk.clone(),
                    detail: "ferraid metadata on removed disk will be wiped".into(),
                });
            }
            format!("remove disk '{disk}' from pool '{pool}'")
        }
        PlanAction::DiskWipe { devices } => {
            for d in devices {
                let p = PathBuf::from(d);
                target_paths.push(p.clone());
                impacts.push(PlanImpact::DestroysData {
                    device: d.clone(),
                    detail: "ferraid metadata anchor and config slots will be erased".into(),
                });
            }
            confirm.confirm_pool = pool_guid.map(|g| g.to_hex());
            if confirm.confirm_pool.is_none() {
                confirm.force = true;
            }
            format!("wipe ferraid metadata from {} device(s)", devices.len())
        }
        PlanAction::DiskRebind { pool, disk, dev } => {
            target_paths.push(PathBuf::from(dev));
            format!("rebind disk '{disk}' in pool '{pool}' to '{dev}'")
        }
        PlanAction::NonraidImport(spec) => {
            validate_safe_name(&spec.pool).map_err(|e| format!("{e:#}"))?;
            for (_, dev) in &spec.slots {
                target_paths.push(PathBuf::from(dev));
            }
            if spec.config_backups.is_empty() {
                impacts.push(PlanImpact::SingleConfigCopyWarning { parity_count: 2 });
            }
            format!(
                "import nonraid pool '{}' (off-array, unverified)",
                spec.pool
            )
        }
        PlanAction::NonraidConvert { pool } => {
            impacts.push(PlanImpact::OneWayConversion {
                from: ParityScheme::NonraidPq,
                to: ParityScheme::Native,
            });
            confirm.force = true;
            format!("convert nonraid pool '{pool}' to native ParityMeta")
        }
        _ => return Err("action is an online Ring-2 operation".into()),
    };

    let (_probed, target_fingerprint) = fingerprint_paths(&target_paths, config_seqno, pool_guid);
    Ok(DerivedPlan {
        summary,
        target_paths,
        target_fingerprint,
        impacts,
        required_confirmations: confirm,
    })
}

/// One pending plan stored inside [`PlanCache`].
#[derive(Debug, Clone)]
pub struct PendingPlan {
    pub plan: ActionPlan,
    pub action: PlanAction,
    pub target_paths: Vec<PathBuf>,
    pub created_at: Instant,
    pub expires_at: Instant,
}

/// Validation failure returned by [`PlanCache::validate_and_take`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PlanValidationError {
    /// Plan token is unknown (never existed or already evicted/consumed).
    NotFound,
    /// Structured conflict (`PlanExpired` or `StalePlan`).
    Conflict(ConflictReason),
    /// Caller's [`ConfirmFlags`] did not satisfy `required_confirmations`.
    MissingConfirmation(String),
}

impl fmt::Display for PlanValidationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotFound => f.write_str("unknown or already-consumed plan_token"),
            Self::Conflict(ConflictReason::PlanExpired) => {
                f.write_str("action plan has expired; re-run plan")
            }
            Self::Conflict(ConflictReason::StalePlan { expected, current }) => write!(
                f,
                "device or pool state changed since planning (expected fingerprint {expected}, current {current})"
            ),
            Self::Conflict(other) => write!(f, "plan conflict: {other:?}"),
            Self::MissingConfirmation(msg) => f.write_str(msg),
        }
    }
}

impl std::error::Error for PlanValidationError {}

/// Verify that caller-supplied `provided` [`ConfirmFlags`] satisfy every bit
/// demanded by `required`.
pub fn check_confirmations(required: &ConfirmFlags, provided: &ConfirmFlags) -> Result<(), String> {
    if required.adopt && !provided.adopt {
        return Err("confirmation required: pass --adopt to adopt populated data disk(s)".into());
    }
    if required.force && !provided.force {
        return Err(
            "confirmation required: pass --force to overwrite foreign signatures or perform one-way conversion"
                .into(),
        );
    }
    if let Some(ref expected) = required.confirm_pool {
        let matched = provided
            .confirm_pool
            .as_deref()
            .is_some_and(|got| got.eq_ignore_ascii_case(expected));
        if !matched {
            return Err(format!(
                "confirmation required: pass --confirm-pool {expected}"
            ));
        }
    }
    Ok(())
}

/// Bounded per-process pending-plan cache enforcing TTL expiry
/// (`DEFAULT_PLAN_TTL_SECS = 120`), capacity (`MAX_PENDING_PLANS = 32`,
/// evicting oldest), single-use consumption, and anti-TOCTOU fingerprint checks.
pub struct PlanCache {
    entries: VecDeque<PendingPlan>,
    max_entries: usize,
    ttl: Duration,
    nonce_seq: u64,
}

impl Default for PlanCache {
    fn default() -> Self {
        Self::new()
    }
}

impl PlanCache {
    /// Construct a cache with default `MAX_PENDING_PLANS = 32` and
    /// `DEFAULT_PLAN_TTL_SECS = 120`.
    pub fn new() -> Self {
        Self::with_config(
            MAX_PENDING_PLANS,
            Duration::from_secs(DEFAULT_PLAN_TTL_SECS),
        )
    }

    /// Construct a cache with custom capacity and TTL (used by unit tests).
    pub fn with_config(max_entries: usize, ttl: Duration) -> Self {
        Self {
            entries: VecDeque::new(),
            max_entries: max_entries.max(1),
            ttl,
            nonce_seq: 0,
        }
    }

    /// Number of plans currently cached.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// True if no plans are currently cached.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Insert a freshly derived plan, evicting oldest entries once the cache
    /// reaches `max_entries`, and return the [`ActionPlan`] carrying its unique
    /// SHA-256 `plan_token`.
    pub fn insert(
        &mut self,
        action: PlanAction,
        derived: DerivedPlan,
        config_seqno: u64,
        now: Instant,
    ) -> ActionPlan {
        self.nonce_seq = self.nonce_seq.wrapping_add(1);
        let plan_token = compute_plan_token(
            &action,
            &derived.target_fingerprint,
            config_seqno,
            self.nonce_seq,
        );
        let plan = ActionPlan {
            plan_token,
            ttl_secs: self.ttl.as_secs(),
            summary: derived.summary,
            target_fingerprint: derived.target_fingerprint,
            impacts: derived.impacts,
            required_confirmations: derived.required_confirmations,
        };

        while self.entries.len() >= self.max_entries {
            self.entries.pop_front();
        }
        self.entries.push_back(PendingPlan {
            plan: plan.clone(),
            action,
            target_paths: derived.target_paths,
            created_at: now,
            expires_at: now + self.ttl,
        });
        plan
    }

    /// Inspect a pending plan by `plan_token` without removing it (so the
    /// caller knows which target paths to re-probe before calling
    /// [`Self::validate_and_take`]).
    pub fn peek(&self, plan_token: &str) -> Option<&PendingPlan> {
        self.entries
            .iter()
            .find(|e| e.plan.plan_token == plan_token)
    }

    /// Validate `plan_token` against TTL expiry (`now`), freshly re-probed
    /// `current_fingerprint`, and caller `confirm` flags.
    ///
    /// On success, removes and returns the [`PendingPlan`] (single-use token).
    /// On expiry, removes the stale entry and returns
    /// [`PlanValidationError::Conflict(ConflictReason::PlanExpired)`].
    /// On fingerprint drift, leaves or drops the stale entry and returns
    /// [`PlanValidationError::Conflict(ConflictReason::StalePlan { .. })`].
    pub fn validate_and_take(
        &mut self,
        plan_token: &str,
        current_fingerprint: &str,
        confirm: &ConfirmFlags,
        now: Instant,
    ) -> Result<PendingPlan, PlanValidationError> {
        let Some(pos) = self
            .entries
            .iter()
            .position(|e| e.plan.plan_token == plan_token)
        else {
            return Err(PlanValidationError::NotFound);
        };

        if now >= self.entries[pos].expires_at {
            self.entries.remove(pos);
            return Err(PlanValidationError::Conflict(ConflictReason::PlanExpired));
        }

        if self.entries[pos].plan.target_fingerprint != current_fingerprint {
            let expected = self.entries[pos].plan.target_fingerprint.clone();
            self.entries.remove(pos);
            return Err(PlanValidationError::Conflict(ConflictReason::StalePlan {
                expected,
                current: current_fingerprint.to_string(),
            }));
        }

        if let Err(msg) =
            check_confirmations(&self.entries[pos].plan.required_confirmations, confirm)
        {
            return Err(PlanValidationError::MissingConfirmation(msg));
        }

        Ok(self.entries.remove(pos).expect("position validated"))
    }
}

fn compute_plan_token(
    action: &PlanAction,
    target_fingerprint: &str,
    config_seqno: u64,
    nonce: u64,
) -> String {
    let mut hasher = Sha256::new();
    hasher.update(b"ferraid-plan-token-v2\0");
    if let Ok(action_json) = serde_json::to_vec(action) {
        hasher.update((action_json.len() as u64).to_le_bytes());
        hasher.update(&action_json);
    }
    hash_str(&mut hasher, target_fingerprint);
    hasher.update(config_seqno.to_le_bytes());
    hasher.update(nonce.to_le_bytes());
    hasher.update(std::process::id().to_le_bytes());
    hex_lower(&hasher.finalize())
}

fn hash_str(hasher: &mut Sha256, s: &str) {
    hasher.update((s.len() as u64).to_le_bytes());
    hasher.update(s.as_bytes());
}

fn hex_lower(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(char::from_digit((b >> 4) as u32, 16).expect("nibble"));
        out.push(char::from_digit((b & 0x0f) as u32, 16).expect("nibble"));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs::OpenOptions;
    use std::os::unix::fs::FileExt;
    use std::sync::atomic::{AtomicU64, Ordering};

    fn tmp_img(tag: &str, len: u64) -> PathBuf {
        static N: AtomicU64 = AtomicU64::new(0);
        let id = N.fetch_add(1, Ordering::Relaxed);
        let p = std::env::temp_dir().join(format!(
            "ferraid_planner_{}_{}_{tag}.img",
            std::process::id(),
            id
        ));
        let f = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(true)
            .open(&p)
            .unwrap();
        f.set_len(len).unwrap();
        p
    }

    #[test]
    fn fingerprint_drift_returns_stale_plan() {
        let img = tmp_img("drift", 65536);
        let pool_guid = Guid([0x42; 32]);
        let ctx = OnlinePoolContext {
            pool_name: "tank",
            pool_guid,
            config_seqno: 5,
            parity_cover: 65536,
            healthy_parity_count: 1,
            degraded_member_count: 1,
            target_member: Some(("d1".into(), MemberRole::Data, None)),
        };
        let action = PlanAction::DiskReplace {
            disk: "d1".into(),
            new_dev: img.display().to_string(),
        };
        let derived = derive_online_plan(&action, &ctx).unwrap();
        assert!(!derived.required_confirmations.force);

        let t0 = Instant::now();
        let mut cache = PlanCache::new();
        let plan = cache.insert(action, derived, 5, t0);
        assert_eq!(plan.ttl_secs, DEFAULT_PLAN_TTL_SECS);
        assert_eq!(plan.plan_token.len(), 64);
        assert_eq!(plan.target_fingerprint.len(), 64);

        // Mutate the target image (write XFS superblock magic -> signature changes!).
        {
            let f = OpenOptions::new().write(true).open(&img).unwrap();
            f.write_all_at(b"XFSB", 0).unwrap();
        }
        let (_, new_fp) = fingerprint_paths(std::slice::from_ref(&img), 5, Some(pool_guid));
        assert_ne!(new_fp, plan.target_fingerprint);

        let err = cache
            .validate_and_take(&plan.plan_token, &new_fp, &ConfirmFlags::default(), t0)
            .unwrap_err();
        assert_eq!(
            err,
            PlanValidationError::Conflict(ConflictReason::StalePlan {
                expected: plan.target_fingerprint,
                current: new_fp,
            })
        );

        // Config seqno drift also produces a distinct fingerprint.
        let (_, fp_seq6) = fingerprint_paths(std::slice::from_ref(&img), 6, Some(pool_guid));
        let (_, fp_seq5) = fingerprint_paths(std::slice::from_ref(&img), 5, Some(pool_guid));
        assert_ne!(fp_seq6, fp_seq5);

        let _ = std::fs::remove_file(&img);
    }

    #[test]
    fn expired_plan_returns_plan_expired() {
        let t0 = Instant::now();
        let mut cache = PlanCache::with_config(32, Duration::from_secs(120));
        let action = PlanAction::PoolRename {
            new_name: "vault".into(),
        };
        let derived = DerivedPlan {
            summary: "rename".into(),
            target_paths: Vec::new(),
            target_fingerprint: "fp_abc".into(),
            impacts: Vec::new(),
            required_confirmations: ConfirmFlags::default(),
        };
        let plan = cache.insert(action, derived, 1, t0);

        let err = cache
            .validate_and_take(
                &plan.plan_token,
                "fp_abc",
                &ConfirmFlags::default(),
                t0 + Duration::from_secs(121),
            )
            .unwrap_err();
        assert_eq!(
            err,
            PlanValidationError::Conflict(ConflictReason::PlanExpired)
        );
        assert!(cache.is_empty());
    }

    #[test]
    fn confirm_flags_gating_adopt_force_and_confirm_pool() {
        let t0 = Instant::now();
        let mut cache = PlanCache::new();

        // 1. Foreign signature on DiskReplace requires `--force`.
        let dirty = tmp_img("dirty_xfs", 65536);
        {
            let f = OpenOptions::new().write(true).open(&dirty).unwrap();
            f.write_all_at(b"XFSB", 0).unwrap();
        }
        let pool_guid = Guid([0x11; 32]);
        let ctx = OnlinePoolContext {
            pool_name: "tank",
            pool_guid,
            config_seqno: 2,
            parity_cover: 65536,
            healthy_parity_count: 1,
            degraded_member_count: 1,
            target_member: Some(("d0".into(), MemberRole::Data, None)),
        };
        let action = PlanAction::DiskReplace {
            disk: "d0".into(),
            new_dev: dirty.display().to_string(),
        };
        let derived = derive_online_plan(&action, &ctx).unwrap();
        assert!(derived.required_confirmations.force);
        assert!(
            derived
                .impacts
                .iter()
                .any(|i| matches!(i, PlanImpact::ForeignSignature { .. }))
        );
        let fp = derived.target_fingerprint.clone();
        let plan = cache.insert(action, derived, 2, t0);

        // Missing --force is rejected WITHOUT consuming the plan (caller can re-submit with --force).
        let err = cache
            .validate_and_take(&plan.plan_token, &fp, &ConfirmFlags::default(), t0)
            .unwrap_err();
        assert!(matches!(err, PlanValidationError::MissingConfirmation(_)));

        // Supplying --force succeeds and consumes the single-use token.
        let taken = cache
            .validate_and_take(
                &plan.plan_token,
                &fp,
                &ConfirmFlags {
                    force: true,
                    ..Default::default()
                },
                t0,
            )
            .unwrap();
        assert_eq!(taken.plan.plan_token, plan.plan_token);

        // Second execution with same token fails NotFound (single-use).
        assert_eq!(
            cache
                .validate_and_take(
                    &plan.plan_token,
                    &fp,
                    &ConfirmFlags {
                        force: true,
                        ..Default::default()
                    },
                    t0
                )
                .unwrap_err(),
            PlanValidationError::NotFound
        );

        // 2. Adopt + confirm_pool direct check_confirmations tests.
        let req = ConfirmFlags {
            adopt: true,
            force: true,
            confirm_pool: Some("tank".into()),
        };
        assert!(check_confirmations(&req, &ConfirmFlags::default()).is_err());
        assert!(
            check_confirmations(
                &req,
                &ConfirmFlags {
                    adopt: true,
                    force: true,
                    confirm_pool: Some("wrong".into()),
                }
            )
            .is_err()
        );
        assert!(
            check_confirmations(
                &req,
                &ConfirmFlags {
                    adopt: true,
                    force: true,
                    confirm_pool: Some("tank".into()),
                }
            )
            .is_ok()
        );

        let _ = std::fs::remove_file(&dirty);
    }

    #[test]
    fn plan_cache_evicts_oldest_at_cap_32() {
        let t0 = Instant::now();
        let mut cache = PlanCache::new();
        let mut tokens = Vec::new();
        for i in 0..35u64 {
            let plan = cache.insert(
                PlanAction::PoolRename {
                    new_name: format!("pool{i}"),
                },
                DerivedPlan {
                    summary: format!("rename {i}"),
                    target_paths: Vec::new(),
                    target_fingerprint: format!("fp_{i}"),
                    impacts: Vec::new(),
                    required_confirmations: ConfirmFlags::default(),
                },
                i,
                t0,
            );
            tokens.push(plan.plan_token);
        }

        assert_eq!(cache.len(), MAX_PENDING_PLANS);
        // Oldest 3 (0, 1, 2) were evicted.
        for tok in &tokens[..3] {
            assert!(cache.peek(tok).is_none());
        }
        // Newest 32 (3..35) remain present.
        for tok in &tokens[3..] {
            assert!(cache.peek(tok).is_some());
        }
    }
}
