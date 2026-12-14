//! Stateless anti-TOCTOU `PreviewPlan -> Execute` guard.
//!
//! Shared by online pool mutations on `pool.sock` (`DiskFail`, `DiskReplace`,
//! `DiskReattach`, `DiskRename`) and offline direct root CLI mutations:
//!
//! 1. **Preview:** Read-only probe of target devices (`st_rdev` or
//!    `(st_dev, st_ino)`, byte length, `/proc/self/mountinfo` mounts,
//!    `/sys/dev/block/.../holders`, foreign signatures / ferraid anchors) +
//!    current pool `config_seqno`. Produces a deterministic SHA-256
//!    `target_fingerprint`, structured [`PlanImpact`]s, and required
//!    [`ConfirmFlags`] wrapped in an [`ActionPlan`] (zero server-side state).
//! 2. **Execute (compare-and-swap):** Re-derives the live [`ActionPlan`] right
//!    before mutating (on the coordinator thread or under `PoolLockGuard`),
//!    verifies `expected_fingerprint` and `expected_seqno` match
//!    ([`ConflictReason::StalePlan`] on drift), and validates every bit of
//!    `required_confirmations`.

use std::fmt;
use std::fs::File;
use std::os::unix::fs::{FileTypeExt, MetadataExt};
use std::path::{Path, PathBuf};

use ferraid_core::meta::{Guid, MemberRole, MetadataMode, ParityScheme};
use ferraid_proto::rpc::{
    ActionPlan, ConfirmFlags, ConflictReason, PlanAction, PlanImpact, VdevMount,
};
use sha2::{Digest, Sha256};

use crate::control::mountinfo;
use crate::datapath::ublk::passthrough::backing_geometry;
use crate::storage::pool_lock::validate_safe_name;
use crate::storage::preflight::{ForeignSignature, probe_foreign_signatures};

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

/// Context about a live pool passed to [`derive_online_plan`].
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

/// Derived stateless [`ActionPlan`] paired with its probed target paths.
#[derive(Debug, Clone)]
pub struct DerivedPlan {
    pub plan: ActionPlan,
    pub target_paths: Vec<PathBuf>,
}

/// Derive impacts, confirmations, and anti-TOCTOU fingerprint for an online
/// [`PlanAction`] served on `pool.sock`.
pub fn derive_online_plan(
    action: &PlanAction,
    ctx: &OnlinePoolContext<'_>,
) -> Result<DerivedPlan, String> {
    let mut impacts = Vec::new();
    let mut confirm = ConfirmFlags::default();
    let mut target_paths = Vec::new();

    let summary = match action {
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
            return Err("action is an offline operation and cannot be planned on pool.sock".into());
        }
    };

    let (_probed, target_fingerprint) =
        fingerprint_paths(&target_paths, ctx.config_seqno, Some(ctx.pool_guid));

    Ok(DerivedPlan {
        plan: ActionPlan {
            summary,
            config_seqno: ctx.config_seqno,
            target_fingerprint,
            impacts,
            required_confirmations: confirm,
        },
        target_paths,
    })
}

/// Derive impacts, confirmations, and anti-TOCTOU fingerprint for an offline
/// [`PlanAction`] executed directly by the root CLI.
pub fn derive_offline_plan(
    action: &PlanAction,
    extra_paths: &[PathBuf],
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
            if spec.metadata_mode == MetadataMode::External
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
        PlanAction::PoolRename { pool, new_name } => {
            validate_safe_name(new_name).map_err(|e| format!("{e:#}"))?;
            format!("rename stopped pool '{pool}' -> '{new_name}'")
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
        PlanAction::DiskRename { disk, new_name } => {
            validate_safe_name(new_name).map_err(|e| format!("{e:#}"))?;
            format!("rename disk '{disk}' -> '{new_name}'")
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
            format!("import nonraid pool '{}' (external, unverified)", spec.pool)
        }
        PlanAction::NonraidConvert { pool } => {
            impacts.push(PlanImpact::OneWayConversion {
                from: ParityScheme::NonraidPq,
                to: ParityScheme::Native,
            });
            confirm.force = true;
            format!("convert nonraid pool '{pool}' to native GPT")
        }
        _ => return Err("action is an online operation and must be planned on pool.sock".into()),
    };

    target_paths.extend(extra_paths.iter().cloned());
    let (_probed, target_fingerprint) = fingerprint_paths(&target_paths, config_seqno, pool_guid);
    Ok(DerivedPlan {
        plan: ActionPlan {
            summary,
            config_seqno,
            target_fingerprint,
            impacts,
            required_confirmations: confirm,
        },
        target_paths,
    })
}

/// Validation failure returned by [`verify_stateless_plan`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PlanVerifyError {
    /// Live device state or `config_seqno` drifted since the preview.
    Stale(ConflictReason),
    /// Caller's [`ConfirmFlags`] did not satisfy `required_confirmations`.
    MissingConfirmation(String),
}

impl fmt::Display for PlanVerifyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Stale(ConflictReason::StalePlan { expected, current }) => write!(
                f,
                "device or pool state changed since planning (expected {expected}, current {current})"
            ),
            Self::Stale(other) => write!(f, "plan conflict: {other:?}"),
            Self::MissingConfirmation(msg) => f.write_str(msg),
        }
    }
}

impl std::error::Error for PlanVerifyError {}

/// Verify that caller-supplied `provided` [`ConfirmFlags`] satisfy every bit
/// demanded by `required`.
pub fn check_confirmations(required: &ConfirmFlags, provided: &ConfirmFlags) -> Result<(), String> {
    if required.adopt && !(provided.adopt || provided.force) {
        return Err(
            "confirmation required: pass --keep-existing-data to adopt populated data disk(s) (or --force to overwrite)"
                .into(),
        );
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

/// Stateless compare-and-swap verification before mutating: ensures
/// `expected_fingerprint` and `expected_seqno` match the freshly derived
/// `current` [`ActionPlan`] (otherwise returning [`ConflictReason::StalePlan`])
/// and that `provided` satisfies `current.required_confirmations`.
pub fn verify_stateless_plan(
    current: &ActionPlan,
    expected_fingerprint: &str,
    expected_seqno: u64,
    provided: &ConfirmFlags,
) -> Result<(), PlanVerifyError> {
    if current.target_fingerprint != expected_fingerprint || current.config_seqno != expected_seqno
    {
        let (expected, current_val) = if current.target_fingerprint != expected_fingerprint {
            (
                expected_fingerprint.to_string(),
                current.target_fingerprint.clone(),
            )
        } else {
            (
                format!("seqno:{expected_seqno}"),
                format!("seqno:{}", current.config_seqno),
            )
        };
        return Err(PlanVerifyError::Stale(ConflictReason::StalePlan {
            expected,
            current: current_val,
        }));
    }
    check_confirmations(&current.required_confirmations, provided)
        .map_err(PlanVerifyError::MissingConfirmation)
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
    fn fingerprint_and_seqno_drift_return_stale_plan() {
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
        let preview = derive_online_plan(&action, &ctx).unwrap().plan;
        assert!(!preview.required_confirmations.force);
        assert_eq!(preview.config_seqno, 5);
        assert_eq!(preview.target_fingerprint.len(), 64);

        // Unchanged live state passes verification.
        assert!(
            verify_stateless_plan(
                &preview,
                &preview.target_fingerprint,
                preview.config_seqno,
                &ConfirmFlags::default(),
            )
            .is_ok()
        );

        // Mutate target image (write XFS superblock magic -> signature changes).
        {
            let f = OpenOptions::new().write(true).open(&img).unwrap();
            f.write_all_at(b"XFSB", 0).unwrap();
        }
        let drifted = derive_online_plan(&action, &ctx).unwrap().plan;
        assert_ne!(drifted.target_fingerprint, preview.target_fingerprint);

        let err = verify_stateless_plan(
            &drifted,
            &preview.target_fingerprint,
            preview.config_seqno,
            &ConfirmFlags::default(),
        )
        .unwrap_err();
        assert_eq!(
            err,
            PlanVerifyError::Stale(ConflictReason::StalePlan {
                expected: preview.target_fingerprint.clone(),
                current: drifted.target_fingerprint.clone(),
            })
        );

        // Seqno drift alone also triggers StalePlan.
        let err_seq = verify_stateless_plan(
            &drifted,
            &drifted.target_fingerprint,
            99,
            &ConfirmFlags {
                force: true,
                ..Default::default()
            },
        )
        .unwrap_err();
        assert!(matches!(
            err_seq,
            PlanVerifyError::Stale(ConflictReason::StalePlan { .. })
        ));

        let _ = std::fs::remove_file(&img);
    }

    #[test]
    fn confirm_flags_gating_and_pool_rename_is_offline_only() {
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
        let plan = derive_online_plan(&action, &ctx).unwrap().plan;
        assert!(plan.required_confirmations.force);
        assert!(
            plan.impacts
                .iter()
                .any(|i| matches!(i, PlanImpact::ForeignSignature { .. }))
        );

        let err = verify_stateless_plan(
            &plan,
            &plan.target_fingerprint,
            plan.config_seqno,
            &ConfirmFlags::default(),
        )
        .unwrap_err();
        assert!(matches!(err, PlanVerifyError::MissingConfirmation(_)));

        assert!(
            verify_stateless_plan(
                &plan,
                &plan.target_fingerprint,
                plan.config_seqno,
                &ConfirmFlags {
                    force: true,
                    ..Default::default()
                },
            )
            .is_ok()
        );

        // 2. PoolRename is offline-only: rejected online, accepted offline.
        let rename = PlanAction::PoolRename {
            pool: "tank".into(),
            new_name: "vault".into(),
        };
        assert!(!rename.is_online());
        assert!(derive_online_plan(&rename, &ctx).is_err());
        let off = derive_offline_plan(&rename, &[], 2, Some(pool_guid), 0).unwrap();
        assert_eq!(off.plan.config_seqno, 2);
        assert!(off.plan.summary.contains("vault"));

        // 3. Adopt + confirm_pool direct check_confirmations checks.
        let adopt_only = ConfirmFlags {
            adopt: true,
            ..Default::default()
        };
        let err_adopt = check_confirmations(&adopt_only, &ConfirmFlags::default()).unwrap_err();
        assert!(err_adopt.contains("--keep-existing-data"));
        assert!(err_adopt.contains("--force"));
        assert!(
            check_confirmations(
                &adopt_only,
                &ConfirmFlags {
                    adopt: true,
                    ..Default::default()
                }
            )
            .is_ok()
        );
        // `--force` also satisfies `required.adopt` (overwrite populated data disk).
        assert!(
            check_confirmations(
                &adopt_only,
                &ConfirmFlags {
                    force: true,
                    ..Default::default()
                }
            )
            .is_ok()
        );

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
}
