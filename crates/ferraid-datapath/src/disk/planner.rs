//! Stateless anti-TOCTOU `PreviewPlan -> Execute` guard.
//!
//! Shared by online pool mutations on `admin.sock` (`DiskFail`, `DiskReplace`,
//! `DiskReattach`) and offline direct root CLI mutations:
//!
//! 1. **Preview:** Read-only probe of target devices (`st_rdev` or
//!    `(st_dev, st_ino)`, byte length, `/proc/self/mountinfo` mounts,
//!    `/sys/dev/block/.../holders`, foreign signatures / ferraid anchors) +
//!    current pool `config_seqno`. Produces a deterministic XXH3-128
//!    `target_fingerprint`, structured [`PlanImpact`]s, and required
//!    [`ConfirmFlags`] wrapped in an [`ActionPlan`] (zero server-side state).
//! 2. **Execute (compare-and-swap):** Re-derives the live [`ActionPlan`] right
//!    before mutating (on the coordinator thread or under `PoolLockGuard`),
//!    verifies `expected_fingerprint` and `expected_seqno` match
//!    ([`ConflictReason::StalePlan`] on drift), and validates every bit of
//!    `required_confirmations`.

use std::os::unix::fs::{FileTypeExt, MetadataExt};
use std::path::{Path, PathBuf};

use ferraid_core::blockdev::BLOCK_ALIGN;
use ferraid_core::layout::align_down;
use ferraid_core::meta::{ConfigPlacement, Guid, MemberRole};
use ferraid_proto::rpc::{
    ActionPlan, ConfirmFlags, ConflictReason, PlanAction, PlanImpact, VdevMount,
};
use xxhash_rust::xxh3::Xxh3;

use crate::disk::device::{
    BackingOpenError, collect_related_block_devs_in, open_inspect_backing, rdev_major_minor,
    read_sysfs_holders_in,
};
use crate::disk::gpt::{plan_member_gpt_bounds, try_read_gpt_any_lbs};
use crate::disk::host_config::resolve_host_config_dirs;
use crate::disk::member_format::{placement_tail_policy, select_single_adoptable_payload};
use crate::disk::mountinfo;
use crate::disk::pool_lock::validate_safe_name;
use crate::disk::preflight::{
    ForeignSignature, SignatureSummary, classify_signatures, probe_foreign_signatures,
};

/// Result of read-only inspection for a single target device during planning.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum ProbeStatus {
    /// Target path does not exist (`NotFound`).
    Missing,
    /// Target was opened and probed read-only cleanly.
    Readable,
    /// Target could not be inspected read-only (e.g. `EACCES`, `EIO`,
    /// unsupported node type); callers must fail closed rather than treating
    /// the target as blank.
    Unreadable(String),
}

/// Read-only probe snapshot of a single target device, contributing both to
/// [`compute_target_fingerprint`] and to [`PlanImpact`] derivation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ProbedDevice {
    pub display_path: String,
    pub canonical_key: String,
    pub probe_status: ProbeStatus,
    pub len_bytes: u64,
    pub logical_bs: u64,
    pub is_partition: bool,
    pub adopted_payload_usable_bytes: Option<u64>,
    pub signatures: Vec<String>,
    /// Non-partition-table signatures (filesystems, LVM2 PVs, MDADM, Ferraid metadata).
    pub non_ptable_signatures: Vec<String>,
    pub fs_kind: Option<String>,
    pub has_ferraid_meta: bool,
    pub sig_summary: SignatureSummary,
    pub mounts: Vec<VdevMount>,
    pub holders: Vec<String>,
}

/// Collect active mounts and sysfs kernel holders across the full
/// parent-whole-disk / child-partition closure of `(major, minor)` (`F-14`),
/// matching [`crate::disk::preflight`].
fn probe_related_mounts_and_holders_in(
    major: u32,
    minor: u32,
    sysfs_root: &Path,
    mountinfo_path: &Path,
) -> (Vec<VdevMount>, Vec<String>) {
    let related = collect_related_block_devs_in(sysfs_root, major, minor);
    let mounts: Vec<VdevMount> = mountinfo::find_mounts_for_devs(mountinfo_path, &related)
        .unwrap_or_default()
        .into_iter()
        .map(|m| VdevMount {
            mountpoint: m.entry.mountpoint,
            fstype: m.entry.fstype,
            read_only: m.entry.read_only,
            source: m.entry.source,
        })
        .collect();

    let mut holders = Vec::new();
    for &(r_maj, r_min) in &related {
        for h in read_sysfs_holders_in(sysfs_root, r_maj, r_min) {
            holders.push(format!("{r_maj}:{r_min}:{h}"));
        }
    }
    holders.sort();
    holders.dedup();
    (mounts, holders)
}
/// Probe `path` strictly read-only to capture its device identity (`st_rdev` or
/// `st_dev+st_ino`), byte length, mounts, sysfs holders, and foreign
/// signatures. Never fails on a missing path — records `exists: false`
/// so appearance/disappearance between Plan and Execute reliably triggers
/// [`ConflictReason::StalePlan`].
/// Read-only inspection of an existing UEFI GPT disk's unique adoptable payload
/// partition usable bytes (matching `probe_zero_touch_member`).
fn probe_adopted_gpt_usable_bytes(
    file: &std::fs::File,
    len_bytes: u64,
    logical_bs: u64,
    is_block: bool,
    is_partition: bool,
    sigs: &[ForeignSignature],
    path: &Path,
) -> Option<u64> {
    if is_partition || !classify_signatures(sigs).is_adoptable_existing() {
        return None;
    }
    let gpt = try_read_gpt_any_lbs(file, len_bytes, logical_bs, is_block)?;
    let payload = select_single_adoptable_payload(&gpt, path).ok()?;
    let start = payload.start_bytes(gpt.logical_bs);
    let len = payload.len_bytes(gpt.logical_bs);
    if start.checked_add(len).is_some_and(|end| end <= len_bytes) {
        Some(align_down(len, BLOCK_ALIGN as u64))
    } else {
        None
    }
}

#[allow(clippy::too_many_arguments)]
fn build_probed_device_from_sigs(
    display_path: String,
    canonical_key: String,
    len_bytes: u64,
    logical_bs: u64,
    is_partition: bool,
    adopted_payload_usable_bytes: Option<u64>,
    sigs: &[ForeignSignature],
    mounts: Vec<VdevMount>,
    holders: Vec<String>,
) -> ProbedDevice {
    let sig_summary = classify_signatures(sigs);
    let mut signatures = Vec::new();
    let mut non_ptable_signatures = Vec::new();
    for sig in sigs {
        let is_ptable_only = matches!(
            sig,
            ForeignSignature::Mbr { .. } | ForeignSignature::Gpt { .. }
        );
        let s = sig.to_string();
        if !is_ptable_only {
            non_ptable_signatures.push(s.clone());
        }
        signatures.push(s);
    }
    signatures.sort();
    signatures.dedup();
    non_ptable_signatures.sort();
    non_ptable_signatures.dedup();
    let fs_kind = sig_summary
        .fs_sig
        .as_ref()
        .map(|fs| format!("{:?}", fs.kind).to_ascii_lowercase());
    let has_ferraid_meta = sig_summary.has_ferraid;
    ProbedDevice {
        display_path,
        canonical_key,
        probe_status: ProbeStatus::Readable,
        len_bytes,
        logical_bs,
        is_partition,
        adopted_payload_usable_bytes,
        signatures,
        non_ptable_signatures,
        fs_kind,
        has_ferraid_meta,
        sig_summary,
        mounts,
        holders,
    }
}

fn build_missing_probed_device(display_path: String, canon: &Path) -> ProbedDevice {
    ProbedDevice {
        display_path,
        canonical_key: format!("missing:{}", canon.display()),
        probe_status: ProbeStatus::Missing,
        len_bytes: 0,
        logical_bs: 512,
        is_partition: false,
        adopted_payload_usable_bytes: None,
        signatures: Vec::new(),
        non_ptable_signatures: Vec::new(),
        fs_kind: None,
        has_ferraid_meta: false,
        sig_summary: classify_signatures(&[]),
        mounts: Vec::new(),
        holders: Vec::new(),
    }
}

#[allow(clippy::too_many_arguments)]
fn build_unreadable_probed_device(
    display_path: String,
    canonical_key: String,
    len_bytes: u64,
    logical_bs: u64,
    is_partition: bool,
    mounts: Vec<VdevMount>,
    holders: Vec<String>,
    reason: String,
) -> ProbedDevice {
    ProbedDevice {
        display_path,
        canonical_key,
        probe_status: ProbeStatus::Unreadable(reason),
        len_bytes,
        logical_bs,
        is_partition,
        adopted_payload_usable_bytes: None,
        signatures: Vec::new(),
        non_ptable_signatures: Vec::new(),
        fs_kind: None,
        has_ferraid_meta: false,
        sig_summary: classify_signatures(&[]),
        mounts,
        holders,
    }
}

/// Build a [`ProbedDevice`] AND retain the raw [`ForeignSignature`] list from
/// an already-locked [`ExclusiveBacking<ReadWrite>`] so callers run
/// `probe_foreign_signatures` only once across plan verification and preflight.
pub(crate) fn probe_device_from_locked(
    path: &Path,
    backing: &crate::disk::device::ExclusiveBacking<crate::disk::device::ReadWrite>,
) -> anyhow::Result<(ProbedDevice, Vec<ForeignSignature>)> {
    let display_path = path.display().to_string();
    let is_block = backing.is_block();
    let is_partition = backing.is_partition();
    let dev_num = backing.dev_num();
    let canonical_key = if is_block {
        format!("blk:{}:{}", dev_num.0, dev_num.1)
    } else {
        let md = backing.as_file().metadata()?;
        format!("file:{}:{}", md.dev(), md.ino())
    };
    let len_bytes = backing.len_bytes();
    let logical_bs = u64::from(backing.logical_bs());
    let sigs = probe_foreign_signatures(backing.as_file(), len_bytes, logical_bs)?;
    let adopted_payload_usable_bytes = probe_adopted_gpt_usable_bytes(
        backing.as_file(),
        len_bytes,
        logical_bs,
        is_block,
        is_partition,
        &sigs,
        path,
    );
    let (mounts, holders) = if is_block {
        probe_related_mounts_and_holders_in(
            dev_num.0,
            dev_num.1,
            Path::new("/sys"),
            Path::new(mountinfo::PROC_MOUNTINFO_PATH),
        )
    } else {
        (Vec::new(), Vec::new())
    };
    let probed = build_probed_device_from_sigs(
        display_path,
        canonical_key,
        len_bytes,
        logical_bs,
        is_partition,
        adopted_payload_usable_bytes,
        &sigs,
        mounts,
        holders,
    );
    Ok((probed, sigs))
}

pub(crate) fn probe_device(path: &Path) -> ProbedDevice {
    let display_path = path.display().to_string();
    let canon = std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
    let md = match std::fs::metadata(&canon) {
        Ok(md) => md,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            return build_missing_probed_device(display_path, &canon);
        }
        Err(e) => {
            return build_unreadable_probed_device(
                display_path,
                format!("unreadable:{}", canon.display()),
                0,
                512,
                false,
                Vec::new(),
                Vec::new(),
                format!("stat {}: {e}", canon.display()),
            );
        }
    };

    let ft = md.file_type();
    let is_block = ft.is_block_device();
    let canonical_key = if is_block {
        let (maj, min) = rdev_major_minor(md.rdev());
        format!("blk:{maj}:{min}")
    } else {
        format!("file:{}:{}", md.dev(), md.ino())
    };
    let (mounts, holders) = if is_block {
        let (maj, min) = rdev_major_minor(md.rdev());
        probe_related_mounts_and_holders_in(
            maj,
            min,
            Path::new("/sys"),
            Path::new(mountinfo::PROC_MOUNTINFO_PATH),
        )
    } else {
        (Vec::new(), Vec::new())
    };

    let backing = match open_inspect_backing(&canon) {
        Ok(b) => b,
        Err(e) => {
            if e.chain().any(|c| {
                matches!(
                    c.downcast_ref::<BackingOpenError>(),
                    Some(BackingOpenError::NotFound { .. })
                )
            }) {
                return build_missing_probed_device(display_path, &canon);
            }
            return build_unreadable_probed_device(
                display_path,
                canonical_key,
                md.len(),
                512,
                false,
                mounts,
                holders,
                format!("{e:#}"),
            );
        }
    };

    let len_bytes = backing.len_bytes();
    let logical_bs = u64::from(backing.logical_bs());
    let is_partition = backing.is_partition();
    let sigs = match probe_foreign_signatures(backing.as_file(), len_bytes, logical_bs) {
        Ok(s) => s,
        Err(e) => {
            return build_unreadable_probed_device(
                display_path,
                canonical_key,
                len_bytes,
                logical_bs,
                is_partition,
                mounts,
                holders,
                format!("probe signatures on {}: {e:#}", canon.display()),
            );
        }
    };
    let adopted_payload_usable_bytes = probe_adopted_gpt_usable_bytes(
        backing.as_file(),
        len_bytes,
        logical_bs,
        backing.is_block(),
        is_partition,
        &sigs,
        &canon,
    );
    build_probed_device_from_sigs(
        display_path,
        canonical_key,
        len_bytes,
        logical_bs,
        is_partition,
        adopted_payload_usable_bytes,
        &sigs,
        mounts,
        holders,
    )
}

/// Compute the deterministic 32-char lowercase hex XXH3-128 `target_fingerprint`
/// over `pool_guid` (if any), `config_seqno`, and sorted [`ProbedDevice`]
/// identities (`st_rdev`/`st_dev+st_ino`, length, anchors/signatures, mounts,
/// holders).
pub(crate) fn compute_target_fingerprint(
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
    sorted.dedup_by(|a, b| a.canonical_key == b.canonical_key && a.probe_status == b.probe_status);

    let mut hasher = Xxh3::new();
    hasher.update(b"ferraid-plan-fp\0");
    if let Some(g) = pool_guid {
        hasher.update(&g.0);
    } else {
        hasher.update(&[0u8; 16]);
    }
    hasher.update(&config_seqno.to_le_bytes());
    hasher.update(&(sorted.len() as u64).to_le_bytes());

    for dev in sorted {
        match &dev.probe_status {
            ProbeStatus::Missing => {
                hasher.update(&[0u8]);
            }
            ProbeStatus::Readable => {
                hasher.update(&[1u8]);
            }
            ProbeStatus::Unreadable(reason) => {
                hasher.update(&[2u8]);
                hash_str(&mut hasher, reason);
            }
        }
        hash_str(&mut hasher, &dev.canonical_key);
        hasher.update(&dev.len_bytes.to_le_bytes());
        hasher.update(&(dev.signatures.len() as u64).to_le_bytes());
        for s in &dev.signatures {
            hash_str(&mut hasher, s);
        }
        hasher.update(&(dev.mounts.len() as u64).to_le_bytes());
        for m in &dev.mounts {
            hash_str(&mut hasher, &m.mountpoint);
            hash_str(&mut hasher, &m.fstype);
            hasher.update(&[u8::from(m.read_only)]);
            hash_str(&mut hasher, &m.source);
        }
        hasher.update(&(dev.holders.len() as u64).to_le_bytes());
        for h in &dev.holders {
            hash_str(&mut hasher, h);
        }
    }

    format!("{:032x}", hasher.digest128())
}

/// Context about a live pool passed to [`derive_online_plan`].
pub(crate) struct OnlinePoolContext<'a> {
    pub pool_name: &'a str,
    pub pool_guid: Guid,
    pub config_seqno: u64,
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

fn ensure_probe_readable(probed: &ProbedDevice) -> Result<(), PlanError> {
    if let ProbeStatus::Unreadable(ref reason) = probed.probe_status {
        return Err(PlanError::PreFlightFailed(format!(
            "cannot inspect target '{}': {reason}",
            probed.display_path
        )));
    }
    Ok(())
}

fn collect_device_impacts(
    device: &str,
    probed: &ProbedDevice,
    allow_adopt: bool,
    impacts: &mut Vec<PlanImpact>,
    confirm: &mut ConfirmFlags,
) -> Result<(), PlanError> {
    ensure_probe_readable(probed)?;
    if !probed.mounts.is_empty() {
        impacts.push(PlanImpact::MountedVdev {
            vdev: device.to_string(),
            mounts: probed.mounts.clone(),
        });
    }
    if allow_adopt && probed.sig_summary.is_adoptable_existing() {
        impacts.push(PlanImpact::AdoptsExistingData {
            device: device.to_string(),
            fstype: probed.fs_kind.clone(),
        });
        confirm.adopt = true;
    } else if !probed.signatures.is_empty() {
        for sig in &probed.signatures {
            impacts.push(PlanImpact::ForeignSignature {
                device: device.to_string(),
                signature: sig.clone(),
            });
        }
        confirm.force = true;
    }
    Ok(())
}

/// Derive impacts, confirmations, and anti-TOCTOU fingerprint for an online
/// [`PlanAction`] served on `admin.sock`.
pub(crate) fn derive_online_plan(
    action: &PlanAction,
    ctx: &OnlinePoolContext<'_>,
) -> Result<DerivedPlan, PlanError> {
    derive_online_plan_with_probed(action, ctx, None)
}

pub(crate) fn derive_online_plan_with_probed(
    action: &PlanAction,
    ctx: &OnlinePoolContext<'_>,
    pre_probed: Option<ProbedDevice>,
) -> Result<DerivedPlan, PlanError> {
    let mut impacts = Vec::new();
    let mut confirm = ConfirmFlags::default();
    let mut target_paths = Vec::new();
    let mut probed_devs = Vec::new();

    let summary = match action {
        PlanAction::DiskFail { disk } => {
            let (name, _role, rec_path) = ctx
                .target_member
                .as_ref()
                .ok_or_else(|| PlanError::InvalidAction(format!("unknown member '{disk}'")))?;
            if let Some(p) = rec_path {
                probed_devs.push(probe_device(p));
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
                .ok_or_else(|| PlanError::InvalidAction(format!("unknown member '{disk}'")))?;
            let path = PathBuf::from(new_dev);
            let probed = pre_probed.unwrap_or_else(|| probe_device(&path));
            ensure_probe_readable(&probed)?;
            impacts.push(PlanImpact::DestroysData {
                device: new_dev.clone(),
                detail: format!("target device will be overwritten by rebuild of '{name}'"),
            });
            collect_device_impacts(new_dev, &probed, false, &mut impacts, &mut confirm)?;
            probed_devs.push(probed);
            target_paths.push(path);
            format!(
                "replace disk '{name}' with '{new_dev}' in pool '{}'",
                ctx.pool_name
            )
        }
        PlanAction::DiskReattach { disk } => {
            let (name, _role, rec_path) = ctx
                .target_member
                .as_ref()
                .ok_or_else(|| PlanError::InvalidAction(format!("unknown member '{disk}'")))?;
            let path = rec_path.clone().ok_or_else(|| {
                PlanError::InvalidAction(format!(
                    "member '{name}' has no recorded device path; use `disk replace` with an explicit device"
                ))
            })?;
            let probed = probe_device(&path);
            ensure_probe_readable(&probed)?;
            probed_devs.push(probed);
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
            return Err(PlanError::InvalidAction(
                "action is an offline operation and cannot be planned on admin.sock".into(),
            ));
        }
    };

    let target_fingerprint =
        compute_target_fingerprint(&probed_devs, ctx.config_seqno, Some(ctx.pool_guid));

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

/// Compute the exact usable payload bytes a data disk will contribute during
/// `pool create` under `config_placement`, matching `plan_gpt_member` /
/// `probe_zero_touch_member`.
fn planned_data_usable_bytes(probed: &ProbedDevice, config_placement: ConfigPlacement) -> u64 {
    if !matches!(probed.probe_status, ProbeStatus::Readable) || probed.len_bytes == 0 {
        return 0;
    }
    if probed.is_partition {
        return align_down(probed.len_bytes, BLOCK_ALIGN as u64);
    }
    if probed.sig_summary.is_adoptable_existing() {
        return probed
            .adopted_payload_usable_bytes
            .unwrap_or_else(|| align_down(probed.len_bytes, BLOCK_ALIGN as u64));
    }
    let (has_config, reserve_tail) = placement_tail_policy(config_placement, MemberRole::Data);
    match plan_member_gpt_bounds(
        probed.len_bytes,
        probed.logical_bs,
        has_config,
        reserve_tail,
    ) {
        Ok(bounds) => bounds.usable_bytes,
        Err(_) => align_down(probed.len_bytes, BLOCK_ALIGN as u64),
    }
}

/// Operator-facing GPT/metadata layout note emitted for freshly formatted data
/// disks in `pool create --dry-run`.
fn fresh_data_gpt_impact_detail(has_config: bool, reserve_tail: u64) -> String {
    if has_config {
        "fresh data disk will be formatted with a new GPT table \
         (payload partition + 1 MiB Ferraid metadata partition)"
            .into()
    } else if reserve_tail > 0 {
        "fresh data disk will be formatted with a new GPT table \
         (payload partition, 1 MiB tail reserved for parity alignment)"
            .into()
    } else {
        "fresh data disk will be formatted with a new GPT table \
         (payload partition; host-only config)"
            .into()
    }
}

/// Derive impacts, confirmations, and anti-TOCTOU fingerprint for an offline
/// [`PlanAction`] executed directly by the root CLI.
pub fn derive_offline_plan(
    action: &PlanAction,
    extra_paths: &[PathBuf],
    config_seqno: u64,
    pool_guid: Option<Guid>,
    parity_cover_hint: u64,
) -> Result<DerivedPlan, PlanError> {
    let mut impacts = Vec::new();
    let mut confirm = ConfirmFlags::default();
    let mut target_paths = Vec::new();
    let mut probed_devs = Vec::new();

    let summary = match action {
        PlanAction::PoolCreate(spec) => {
            validate_safe_name(&spec.pool)
                .map_err(|e| PlanError::InvalidAction(format!("{e:#}")))?;
            let (data_has_config, data_reserve_tail) =
                placement_tail_policy(spec.config_placement, MemberRole::Data);
            let mut max_data_len = 0u64;
            for d in &spec.data {
                let p = PathBuf::from(d);
                let probed = probe_device(&p);
                ensure_probe_readable(&probed)?;
                max_data_len =
                    max_data_len.max(planned_data_usable_bytes(&probed, spec.config_placement));
                if !probed.is_partition && !probed.sig_summary.is_adoptable_existing() {
                    impacts.push(PlanImpact::DestroysData {
                        device: d.clone(),
                        detail: fresh_data_gpt_impact_detail(data_has_config, data_reserve_tail),
                    });
                }
                collect_device_impacts(d, &probed, true, &mut impacts, &mut confirm)?;
                probed_devs.push(probed);
                target_paths.push(p);
            }
            for par in &spec.parity {
                let p = PathBuf::from(par);
                let probed = probe_device(&p);
                ensure_probe_readable(&probed)?;
                impacts.push(PlanImpact::DestroysData {
                    device: par.clone(),
                    detail: "parity disk contents will be overwritten".into(),
                });
                collect_device_impacts(par, &probed, false, &mut impacts, &mut confirm)?;
                probed_devs.push(probed);
                target_paths.push(p);
            }
            if max_data_len > 0 {
                impacts.push(PlanImpact::FullParityResync {
                    bytes: max_data_len,
                });
            }
            // Warn when total config replicas across disks and equal
            // `--host-config-dir` entries leave only a single copy.
            let host_dirs: Vec<PathBuf> = spec.host_config_dirs.iter().map(PathBuf::from).collect();
            if spec.config_placement == ConfigPlacement::Host
                && resolve_host_config_dirs(&host_dirs).len() <= 1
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
            rename,
        } => {
            if let Some(new_name) = rename {
                validate_safe_name(new_name)
                    .map_err(|e| PlanError::InvalidAction(format!("{e:#}")))?;
            }
            if !assume_clean && parity_cover_hint > 0 {
                impacts.push(PlanImpact::FullParityResync {
                    bytes: parity_cover_hint,
                });
            }
            match rename {
                Some(new_name) => format!("import foreign pool '{pool_or_guid}' as '{new_name}'"),
                None => format!("import foreign pool '{pool_or_guid}'"),
            }
        }
        PlanAction::PoolRename { pool, new_name } => {
            validate_safe_name(new_name).map_err(|e| PlanError::InvalidAction(format!("{e:#}")))?;
            format!("rename stopped pool '{pool}' -> '{new_name}'")
        }
        PlanAction::PoolRecover { pool } => format!("recover config mirror for pool '{pool}'"),
        PlanAction::DiskAdd { pool, devices } => {
            let mut max_added = 0u64;
            for d in devices {
                let p = PathBuf::from(d);
                let probed = probe_device(&p);
                ensure_probe_readable(&probed)?;
                max_added = max_added.max(probed.len_bytes);
                collect_device_impacts(d, &probed, true, &mut impacts, &mut confirm)?;
                probed_devs.push(probed);
                target_paths.push(p);
            }
            impacts.push(PlanImpact::FullParityResync {
                bytes: parity_cover_hint.max(max_added),
            });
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
                let probed = probe_device(&p);
                ensure_probe_readable(&probed)?;
                probed_devs.push(probed);
                target_paths.push(p);
                impacts.push(PlanImpact::DestroysData {
                    device: d.clone(),
                    detail: "ferraid config and intent metadata headers will be erased".into(),
                });
            }
            confirm.confirm_pool = pool_guid.map(|g| g.to_hex());
            if confirm.confirm_pool.is_none() {
                confirm.force = true;
            }
            format!("wipe ferraid metadata from {} device(s)", devices.len())
        }
        PlanAction::DiskRebind { pool, disk, dev } => {
            let p = PathBuf::from(dev);
            let probed = probe_device(&p);
            ensure_probe_readable(&probed)?;
            if matches!(probed.probe_status, ProbeStatus::Missing) {
                return Err(PlanError::InvalidAction(format!(
                    "rebind target '{}' does not exist",
                    p.display()
                )));
            }
            if !probed.mounts.is_empty() {
                impacts.push(PlanImpact::MountedVdev {
                    vdev: dev.clone(),
                    mounts: probed.mounts.clone(),
                });
            }
            probed_devs.push(probed);
            target_paths.push(p);
            format!("rebind disk '{disk}' in pool '{pool}' to '{dev}'")
        }
        _ => {
            return Err(PlanError::InvalidAction(
                "action is an online operation and must be planned on admin.sock".into(),
            ));
        }
    };

    for p in extra_paths {
        if !target_paths.contains(p) {
            probed_devs.push(probe_device(p));
        }
        target_paths.push(p.clone());
    }
    let target_fingerprint = compute_target_fingerprint(&probed_devs, config_seqno, pool_guid);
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

/// Typed error returned by planning, stateless compare-and-swap verification,
/// and target pre-flight safety checks.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum PlanError {
    /// Live device state or `config_seqno` drifted since the preview.
    #[error("{0}")]
    StalePlan(ConflictReason),

    /// Caller's [`ConfirmFlags`] did not satisfy `required_confirmations`.
    #[error("{0}")]
    MissingConfirmation(String),

    /// Target member, pool name, or action mode is invalid.
    #[error("{0}")]
    InvalidAction(String),

    /// Pre-flight safety refusal (mounted target, active kernel holder,
    /// duplicate/parent-child target conflict, incompatible signature, or
    /// non-blank target without `--force`).
    #[error("{0}")]
    PreFlightFailed(String),

    /// Target device already carries Ferraid metadata belonging to an existing
    /// or foreign pool/member and `--force` was not passed.
    #[error("{detail}")]
    ForeignMember { device: PathBuf, detail: String },
}

/// Verify that caller-supplied `provided` [`ConfirmFlags`] satisfy every bit
/// demanded by `required`.
pub fn check_confirmations(
    required: &ConfirmFlags,
    provided: &ConfirmFlags,
) -> Result<(), PlanError> {
    if required.adopt && !(provided.adopt || provided.force) {
        return Err(PlanError::MissingConfirmation(
            "confirmation required: pass --keep-existing-data to adopt populated data disk(s) (or --force to overwrite)"
                .into(),
        ));
    }
    if required.force && !provided.force {
        return Err(PlanError::MissingConfirmation(
            "confirmation required: pass --force to overwrite foreign signatures or perform one-way conversion"
                .into(),
        ));
    }
    if let Some(ref expected) = required.confirm_pool {
        let matched = provided
            .confirm_pool
            .as_deref()
            .is_some_and(|got| got.eq_ignore_ascii_case(expected));
        if !matched {
            return Err(PlanError::MissingConfirmation(format!(
                "confirmation required: pass --confirm-pool {expected}"
            )));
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
) -> Result<(), PlanError> {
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
        return Err(PlanError::StalePlan(ConflictReason::StalePlan {
            expected,
            current: current_val,
        }));
    }
    check_confirmations(&current.required_confirmations, provided)
}

/// Anti-TOCTOU compare-and-swap token captured from an offline [`ActionPlan`]
/// preview and verified strictly under [`crate::disk::pool_lock::PoolLockGuard`]
/// (or exclusive member locks) before applying any offline mutation (`P2-K7`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PlanCas {
    /// Pool GUID observed during planning (`None` for brand-new pools or
    /// unregistered `disk wipe`).
    pub pool_guid: Option<Guid>,
    /// Committed config `seqno` observed during planning.
    pub seqno: u64,
    /// Deterministic 32-char lowercase hex XXH3-128 plan hash (`target_fingerprint`).
    pub plan_hash: String,
    /// Exact action, extra paths, and caller confirmations re-verified under lock.
    pub action: PlanAction,
    pub extra_paths: Vec<PathBuf>,
    pub confirm: ConfirmFlags,
}

impl PlanCas {
    /// Capture a [`PlanCas`] token from a previewed offline [`ActionPlan`].
    pub fn from_plan(
        action: PlanAction,
        extra_paths: Vec<PathBuf>,
        pool_guid: Option<Guid>,
        plan: &ActionPlan,
        confirm: ConfirmFlags,
    ) -> Self {
        Self {
            pool_guid,
            seqno: plan.config_seqno,
            plan_hash: plan.target_fingerprint.clone(),
            action,
            extra_paths,
            confirm,
        }
    }

    /// Re-derive the live offline plan under a held lock and verify
    /// `(pool_guid, seqno, plan_hash, confirm)` atomically. Returns
    /// [`PlanError::StalePlan`] on any GUID, seqno, or target device drift.
    pub fn verify_under_lock(
        &self,
        live_guid: Option<Guid>,
        live_seqno: u64,
    ) -> Result<(), PlanError> {
        if let (Some(exp), Some(got)) = (self.pool_guid, live_guid)
            && exp != got
        {
            return Err(PlanError::StalePlan(ConflictReason::StalePlan {
                expected: format!("guid:{exp}"),
                current: format!("guid:{got}"),
            }));
        }
        let live = derive_offline_plan(&self.action, &self.extra_paths, live_seqno, live_guid, 0)?;
        verify_stateless_plan(&live.plan, &self.plan_hash, self.seqno, &self.confirm)
    }
}

fn hash_str(hasher: &mut Xxh3, s: &str) {
    hasher.update(&(s.len() as u64).to_le_bytes());
    hasher.update(s.as_bytes());
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support::temp_disk;
    use std::fs::OpenOptions;
    use std::os::unix::fs::FileExt;

    #[test]
    fn fingerprint_and_seqno_drift_return_stale_plan() {
        let img = temp_disk(65536);
        let pool_guid = Guid([0x42; 16]);
        let ctx = OnlinePoolContext {
            pool_name: "tank",
            pool_guid,
            config_seqno: 5,
            healthy_parity_count: 1,
            degraded_member_count: 1,
            target_member: Some(("data-1".into(), MemberRole::Data, None)),
        };
        let action = PlanAction::DiskReplace {
            disk: "data-1".into(),
            new_dev: img.path().display().to_string(),
        };
        let preview = derive_online_plan(&action, &ctx).unwrap().plan;
        assert!(!preview.required_confirmations.force);
        assert_eq!(preview.config_seqno, 5);
        assert_eq!(preview.target_fingerprint.len(), 32);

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
            let f = OpenOptions::new().write(true).open(img.path()).unwrap();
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
            PlanError::StalePlan(ConflictReason::StalePlan {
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
            PlanError::StalePlan(ConflictReason::StalePlan { .. })
        ));
    }

    #[test]
    fn confirm_flags_gating_and_pool_rename_is_offline_only() {
        // 1. Foreign signature on DiskReplace requires `--force`.
        let dirty = temp_disk(65536);
        {
            let f = OpenOptions::new().write(true).open(dirty.path()).unwrap();
            f.write_all_at(b"XFSB", 0).unwrap();
        }
        let pool_guid = Guid([0x11; 16]);
        let ctx = OnlinePoolContext {
            pool_name: "tank",
            pool_guid,
            config_seqno: 2,
            healthy_parity_count: 1,
            degraded_member_count: 1,
            target_member: Some(("data-0".into(), MemberRole::Data, None)),
        };
        let action = PlanAction::DiskReplace {
            disk: "data-0".into(),
            new_dev: dirty.path().display().to_string(),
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
        assert!(matches!(err, PlanError::MissingConfirmation(_)));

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

        // 2a. PoolImport validates optional `--rename` and embeds it in summary.
        let imp_ren = PlanAction::PoolImport {
            pool_or_guid: "tank".into(),
            assume_clean: false,
            rename: Some("tank-imported".into()),
        };
        let imp_plan = derive_offline_plan(&imp_ren, &[], 2, Some(pool_guid), 1 << 20).unwrap();
        assert!(imp_plan.plan.summary.contains("as 'tank-imported'"));
        let imp_bad = PlanAction::PoolImport {
            pool_or_guid: "tank".into(),
            assume_clean: false,
            rename: Some("../bad".into()),
        };
        assert!(matches!(
            derive_offline_plan(&imp_bad, &[], 2, Some(pool_guid), 0),
            Err(PlanError::InvalidAction(_))
        ));

        // 2b. ConfigPlacement::Host with <=1 host config dir emits SingleConfigCopyWarning;
        // multiple equal `--host-config-dir` entries suppress it.
        let host_par = temp_disk(65536);
        let host_par_str = host_par.path().display().to_string();
        let host_create = PlanAction::PoolCreate(ferraid_proto::rpc::PoolCreateSpec {
            pool: "hostonly".into(),
            data: Vec::new(),
            parity: vec![host_par_str.clone()],
            config_placement: ConfigPlacement::Host,
            intent_log_dir: None,
            host_config_dirs: Vec::new(),
            granule_size: None,
            region_size: None,
        });
        let host_plan = derive_offline_plan(&host_create, &[], 0, None, 0).unwrap();
        assert!(
            host_plan
                .plan
                .impacts
                .iter()
                .any(|i| matches!(i, PlanImpact::SingleConfigCopyWarning { parity_count: 1 }))
        );

        let multi_dir_create = PlanAction::PoolCreate(ferraid_proto::rpc::PoolCreateSpec {
            pool: "hostmulti".into(),
            data: Vec::new(),
            parity: vec![host_par_str],
            config_placement: ConfigPlacement::Host,
            intent_log_dir: None,
            host_config_dirs: vec!["/var/lib/ferraid/pools".into(), "/mnt/usb/pools".into()],
            granule_size: None,
            region_size: None,
        });
        let multi_plan = derive_offline_plan(&multi_dir_create, &[], 0, None, 0).unwrap();
        assert!(
            !multi_plan
                .plan
                .impacts
                .iter()
                .any(|i| matches!(i, PlanImpact::SingleConfigCopyWarning { .. }))
        );

        // 3. Adopt + confirm_pool direct check_confirmations checks.
        let adopt_only = ConfirmFlags {
            adopt: true,
            ..Default::default()
        };
        let err_adopt = check_confirmations(&adopt_only, &ConfirmFlags::default())
            .unwrap_err()
            .to_string();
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
    }

    #[test]
    fn hybrid_xfs_with_lvm2_mdadm_or_legacy_mbr_requires_force_not_adopt() {
        let make_create = |path: &Path| {
            PlanAction::PoolCreate(ferraid_proto::rpc::PoolCreateSpec {
                pool: "tank".into(),
                data: vec![path.display().to_string()],
                parity: Vec::new(),
                config_placement: ConfigPlacement::Host,
                intent_log_dir: None,
                host_config_dirs: Vec::new(),
                granule_size: None,
                region_size: None,
            })
        };

        // Pure XFS adopts with `--keep-existing-data` (no `--force` required).
        let xfs_only = temp_disk(65536);
        {
            let f = OpenOptions::new()
                .write(true)
                .open(xfs_only.path())
                .unwrap();
            f.write_all_at(b"XFSB", 0).unwrap();
        }
        let xfs_plan = derive_offline_plan(&make_create(xfs_only.path()), &[], 0, None, 0)
            .unwrap()
            .plan;
        assert!(xfs_plan.required_confirmations.adopt);
        assert!(!xfs_plan.required_confirmations.force);

        // Hybrid XFS + LVM2 PV must reject adopt-only and require `--force`.
        let xfs_lvm = temp_disk(65536);
        {
            let f = OpenOptions::new().write(true).open(xfs_lvm.path()).unwrap();
            f.write_all_at(b"XFSB", 0).unwrap();
            f.write_all_at(b"LABELONE", 512).unwrap();
            f.write_all_at(b"LVM2 001", 512 + 24).unwrap();
        }
        let lvm_plan = derive_offline_plan(&make_create(xfs_lvm.path()), &[], 0, None, 0)
            .unwrap()
            .plan;
        assert!(
            !lvm_plan.required_confirmations.adopt,
            "hybrid XFS + LVM2 must NOT set adopt confirmation"
        );
        assert!(
            lvm_plan.required_confirmations.force,
            "hybrid XFS + LVM2 MUST require --force"
        );
        assert!(
            verify_stateless_plan(
                &lvm_plan,
                &lvm_plan.target_fingerprint,
                0,
                &ConfirmFlags {
                    adopt: true,
                    ..Default::default()
                },
            )
            .is_err()
        );

        // Hybrid XFS + mdadm 1.x must reject adopt-only and require `--force`.
        let xfs_md = temp_disk(65536);
        {
            let f = OpenOptions::new().write(true).open(xfs_md.path()).unwrap();
            f.write_all_at(b"XFSB", 0).unwrap();
            f.write_all_at(&0xA92B_4EFCu32.to_le_bytes(), 4096).unwrap();
            f.write_all_at(&1u32.to_le_bytes(), 4100).unwrap();
        }
        let md_plan = derive_offline_plan(&make_create(xfs_md.path()), &[], 0, None, 0)
            .unwrap()
            .plan;
        assert!(!md_plan.required_confirmations.adopt);
        assert!(md_plan.required_confirmations.force);

        // Hybrid XFS + legacy MBR must reject adopt-only and require `--force`.
        let xfs_mbr = temp_disk(65536);
        {
            let f = OpenOptions::new().write(true).open(xfs_mbr.path()).unwrap();
            f.write_all_at(b"XFSB", 0).unwrap();
            f.write_all_at(&[0x83], 446 + 4).unwrap();
            f.write_all_at(&[0x55, 0xAA], 510).unwrap();
        }
        let mbr_plan = derive_offline_plan(&make_create(xfs_mbr.path()), &[], 0, None, 0)
            .unwrap()
            .plan;
        assert!(!mbr_plan.required_confirmations.adopt);
        assert!(mbr_plan.required_confirmations.force);
    }

    #[test]
    fn probe_related_mounts_and_holders_catches_child_partition_mount_and_holder() {
        let dir = crate::test_support::tempdir();
        let sysfs = dir.path().join("sys");

        // Build synthetic /sys layout matching Linux sysfs:
        // /sys/devices/block/sda (8:0) with child sda1 (8:1) + /sys/dev/block/{8:0,8:1} symlinks.
        let sda_dir = sysfs.join("devices/block/sda");
        let sda1_dir = sda_dir.join("sda1");
        std::fs::create_dir_all(sda_dir.join("holders")).unwrap();
        std::fs::create_dir_all(sda1_dir.join("holders")).unwrap();
        std::fs::write(sda_dir.join("dev"), "8:0\n").unwrap();
        std::fs::write(sda1_dir.join("dev"), "8:1\n").unwrap();
        std::fs::write(sda1_dir.join("partition"), "1\n").unwrap();
        std::fs::write(sda1_dir.join("holders/dm-0"), "").unwrap();

        let dev_block = sysfs.join("dev/block");
        std::fs::create_dir_all(&dev_block).unwrap();
        std::os::unix::fs::symlink(&sda_dir, dev_block.join("8:0")).unwrap();
        std::os::unix::fs::symlink(&sda1_dir, dev_block.join("8:1")).unwrap();

        let mountinfo = dir.path().join("mountinfo");
        std::fs::write(
            &mountinfo,
            "101 22 8:1 / /mnt/child_part rw,noatime - xfs /dev/sda1 rw\n",
        )
        .unwrap();

        // Probing whole disk 8:0 MUST detect BOTH the child partition's mount AND holder (`F-14`).
        let (mounts, holders) = probe_related_mounts_and_holders_in(8, 0, &sysfs, &mountinfo);
        assert_eq!(mounts.len(), 1);
        assert_eq!(mounts[0].mountpoint, "/mnt/child_part");
        assert_eq!(holders, vec!["8:1:dm-0".to_string()]);

        // Probing child partition 8:1 also sees its mount and holder (and parent 8:0 if held).
        std::fs::write(sda_dir.join("holders/dm-parent"), "").unwrap();
        let (child_mounts, child_holders) =
            probe_related_mounts_and_holders_in(8, 1, &sysfs, &mountinfo);
        assert_eq!(child_mounts.len(), 1);
        assert_eq!(
            child_holders,
            vec!["8:0:dm-parent".to_string(), "8:1:dm-0".to_string()]
        );
    }

    #[test]
    fn plan_cas_detects_guid_seqno_and_device_drift_under_lock() {
        let img = temp_disk(65536);
        let guid = Guid([0x33; 16]);
        let action = PlanAction::DiskRebind {
            pool: "tank".into(),
            disk: "data-0".into(),
            dev: img.path().display().to_string(),
        };
        let derived = derive_offline_plan(&action, &[], 4, Some(guid), 65536).unwrap();
        let cas = PlanCas::from_plan(
            action,
            Vec::new(),
            Some(guid),
            &derived.plan,
            ConfirmFlags::default(),
        );

        // Matching live state passes.
        assert!(cas.verify_under_lock(Some(guid), 4).is_ok());

        // Seqno drift -> PlanError::StalePlan.
        assert!(matches!(
            cas.verify_under_lock(Some(guid), 5),
            Err(PlanError::StalePlan(_))
        ));

        // Pool GUID drift -> PlanError::StalePlan.
        assert!(matches!(
            cas.verify_under_lock(Some(Guid([0x44; 16])), 4),
            Err(PlanError::StalePlan(_))
        ));

        // Device content/signature drift -> PlanError::StalePlan.
        {
            let f = OpenOptions::new().write(true).open(img.path()).unwrap();
            f.write_all_at(b"XFSB", 0).unwrap();
        }
        assert!(matches!(
            cas.verify_under_lock(Some(guid), 4),
            Err(PlanError::StalePlan(_))
        ));

        // Rebind on a nonexistent path fails fast with PlanError::InvalidAction.
        let missing = PlanAction::DiskRebind {
            pool: "tank".into(),
            disk: "data-0".into(),
            dev: "/nonexistent/ferraid/rebind/target".into(),
        };
        assert!(matches!(
            derive_offline_plan(&missing, &[], 4, Some(guid), 0),
            Err(PlanError::InvalidAction(_))
        ));
    }

    #[test]
    fn planner_target_role_policy_matches_preflight_cartesian_sweep() {
        use crate::disk::device::{ReadOnly, open_exclusive_backing};
        use crate::disk::preflight::{
            FerraidMetaKind, PreflightOpts, TargetRole, preflight_and_lock,
            preflight_locked_with_signatures,
        };
        use ferraid_core::meta::{FsKind, FsSignature};

        let all_sigs: Vec<ForeignSignature> = vec![
            ForeignSignature::Mbr { protective: false },
            ForeignSignature::Mbr { protective: true },
            ForeignSignature::Gpt {
                primary: true,
                backup: true,
                disk_guid: Some("11111111-2222-3333-4444-555555555555".into()),
            },
            ForeignSignature::Gpt {
                primary: true,
                backup: false,
                disk_guid: None,
            },
            ForeignSignature::Gpt {
                primary: false,
                backup: true,
                disk_guid: None,
            },
            ForeignSignature::Filesystem(FsSignature {
                kind: FsKind::Xfs,
                uuid: "aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa".into(),
            }),
            ForeignSignature::Filesystem(FsSignature {
                kind: FsKind::Ext4,
                uuid: "bbbbbbbb-bbbb-bbbb-bbbb-bbbbbbbbbbbb".into(),
            }),
            ForeignSignature::Filesystem(FsSignature {
                kind: FsKind::Btrfs,
                uuid: "cccccccc-cccc-cccc-cccc-cccccccccccc".into(),
            }),
            ForeignSignature::Filesystem(FsSignature {
                kind: FsKind::Luks,
                uuid: "dddddddd-dddd-dddd-dddd-dddddddddddd".into(),
            }),
            ForeignSignature::Filesystem(FsSignature {
                kind: FsKind::Zfs,
                uuid: "cafebabe12345678".into(),
            }),
            ForeignSignature::Lvm2Pv,
            ForeignSignature::Mdadm { offset: 4096 },
            ForeignSignature::FerraidMetadata {
                kind: FerraidMetaKind::Config,
                array_guid: Some(Guid([0x11; 16])),
                in_gpt_part: None,
            },
            ForeignSignature::FerraidMetadata {
                kind: FerraidMetaKind::Intent,
                array_guid: Some(Guid([0x22; 16])),
                in_gpt_part: None,
            },
            ForeignSignature::FerraidMetadata {
                kind: FerraidMetaKind::Config,
                array_guid: Some(Guid([0x11; 16])),
                in_gpt_part: Some(2),
            },
            ForeignSignature::FerraidMetadata {
                kind: FerraidMetaKind::MetaPartition,
                array_guid: None,
                in_gpt_part: Some(5),
            },
            ForeignSignature::FerraidMetadata {
                kind: FerraidMetaKind::Intent,
                array_guid: Some(Guid([0x22; 16])),
                in_gpt_part: Some(3),
            },
            ForeignSignature::FerraidMetadata {
                kind: FerraidMetaKind::IntentPartition,
                array_guid: None,
                in_gpt_part: Some(6),
            },
            ForeignSignature::FerraidMetadata {
                kind: FerraidMetaKind::ParityPartition,
                array_guid: None,
                in_gpt_part: Some(4),
            },
        ];

        // Build all 1 blank + 19 single + C(19, 2) = 171 pair signature sets = 191 sets.
        let mut sig_sets: Vec<Vec<ForeignSignature>> = Vec::with_capacity(191);
        sig_sets.push(Vec::new());
        for s in &all_sigs {
            sig_sets.push(vec![s.clone()]);
        }
        for i in 0..all_sigs.len() {
            for j in (i + 1)..all_sigs.len() {
                sig_sets.push(vec![all_sigs[i].clone(), all_sigs[j].clone()]);
            }
        }
        assert_eq!(sig_sets.len(), 191);

        let backing_disk = temp_disk(65536);
        let roles = [
            (TargetRole::DataAdd, true),
            (TargetRole::Parity, false),
            (TargetRole::DataReplace, false),
        ];
        // Non-mutually-exclusive (adopt, force) confirmations where planner & preflight agree 1:1.
        let flag_pairs = [(false, false), (true, false), (false, true)];

        let mut cells = 0usize;
        for sigs in &sig_sets {
            let probed = build_probed_device_from_sigs(
                backing_disk.path().display().to_string(),
                "file:1:1".into(),
                65536,
                512,
                false,
                None,
                sigs,
                Vec::new(),
                Vec::new(),
            );
            let is_clean_adoptable = !sigs.is_empty()
                && !sigs.iter().any(|s| {
                    matches!(
                        s,
                        ForeignSignature::FerraidMetadata { .. }
                            | ForeignSignature::Lvm2Pv
                            | ForeignSignature::Mdadm { .. }
                            | ForeignSignature::Mbr { protective: false }
                    )
                })
                && sigs.iter().any(|s| {
                    matches!(
                        s,
                        ForeignSignature::Filesystem(_) | ForeignSignature::Gpt { .. }
                    )
                });

            for (role, allow_adopt) in roles {
                let mut impacts = Vec::new();
                let mut required = ConfirmFlags::default();
                collect_device_impacts(
                    &probed.display_path,
                    &probed,
                    allow_adopt,
                    &mut impacts,
                    &mut required,
                )
                .unwrap();

                // Verify exact required ConfirmFlags and PlanImpact classification.
                if sigs.is_empty() {
                    assert!(!required.adopt && !required.force, "blank {role:?}");
                    assert!(impacts.is_empty(), "blank {role:?} impacts={impacts:?}");
                } else if allow_adopt && is_clean_adoptable {
                    assert!(
                        required.adopt && !required.force,
                        "adoptable {role:?} {sigs:?}"
                    );
                    assert!(
                        impacts
                            .iter()
                            .any(|i| matches!(i, PlanImpact::AdoptsExistingData { .. })),
                        "missing AdoptsExistingData for {sigs:?}"
                    );
                    assert!(
                        !impacts
                            .iter()
                            .any(|i| matches!(i, PlanImpact::ForeignSignature { .. })),
                        "unexpected ForeignSignature for adoptable {sigs:?}"
                    );
                } else {
                    assert!(
                        !required.adopt && required.force,
                        "force-only {role:?} {sigs:?}"
                    );
                    assert!(
                        impacts
                            .iter()
                            .any(|i| matches!(i, PlanImpact::ForeignSignature { .. })),
                        "missing ForeignSignature for {role:?} {sigs:?}"
                    );
                    assert!(
                        !impacts
                            .iter()
                            .any(|i| matches!(i, PlanImpact::AdoptsExistingData { .. })),
                        "unexpected AdoptsExistingData for {role:?} {sigs:?}"
                    );
                }

                // Cross-check check_confirmations against preflight_locked_with_signatures.
                let has_ferraid = sigs
                    .iter()
                    .any(|s| matches!(s, ForeignSignature::FerraidMetadata { .. }));
                for (adopt, force) in flag_pairs {
                    let provided = ConfirmFlags {
                        adopt,
                        force,
                        confirm_pool: None,
                    };
                    let planner_res = check_confirmations(&required, &provided);
                    let backing = open_exclusive_backing::<ReadOnly>(backing_disk.path()).unwrap();
                    let preflight_res = preflight_locked_with_signatures(
                        backing_disk.path(),
                        backing,
                        sigs.clone(),
                        role,
                        PreflightOpts { adopt, force },
                    );
                    match (planner_res, preflight_res) {
                        (Ok(()), Ok(_)) => {}
                        (Err(PlanError::MissingConfirmation(_)), Err(pf_err)) => {
                            let expected_foreign = has_ferraid && !force;
                            match (expected_foreign, pf_err.downcast_ref::<PlanError>()) {
                                (true, Some(PlanError::ForeignMember { .. }))
                                | (false, Some(PlanError::PreFlightFailed(_))) => {}
                                (_, other) => panic!(
                                    "unexpected preflight error role={role:?} adopt={adopt} force={force} sigs={sigs:?}: {other:?}"
                                ),
                            }
                        }
                        (p, pf) => panic!(
                            "planner/preflight mismatch role={role:?} adopt={adopt} force={force} sigs={sigs:?}: planner={p:?}, preflight={}",
                            pf.map(|t| format!("{:?}", t.report().action))
                                .unwrap_or_else(|e| format!("{e:#}"))
                        ),
                    }
                    cells += 1;
                }
            }
        }
        assert_eq!(cells, 191 * 3 * 3);

        // End-to-end real-file cross-check across PoolCreate (data/parity), DiskAdd, DiskReplace.
        struct RealFileFixture {
            label: &'static str,
            data_adopt: bool,
            data_force: bool,
            write: fn(&Path, &std::fs::File),
        }
        let disk = temp_disk(256 << 10);
        let fixtures: [RealFileFixture; 8] = [
            RealFileFixture {
                label: "blank",
                data_adopt: false,
                data_force: false,
                write: |_, _| {},
            },
            RealFileFixture {
                label: "xfs",
                data_adopt: true,
                data_force: false,
                write: |_, f| f.write_all_at(b"XFSB", 0).unwrap(),
            },
            RealFileFixture {
                label: "pmbr-only",
                data_adopt: false,
                data_force: true,
                write: |_, f| {
                    f.write_all_at(&[0xEE], 450).unwrap();
                    f.write_all_at(&[0x55, 0xAA], 510).unwrap();
                },
            },
            RealFileFixture {
                label: "pmbr-plus-ext4",
                data_adopt: true,
                data_force: false,
                write: |_, f| {
                    f.write_all_at(&[0xEE], 450).unwrap();
                    f.write_all_at(&[0x55, 0xAA], 510).unwrap();
                    f.write_all_at(&0xEF53u16.to_le_bytes(), 1080).unwrap();
                },
            },
            RealFileFixture {
                label: "xfs-plus-lvm2",
                data_adopt: false,
                data_force: true,
                write: |_, f| {
                    f.write_all_at(b"XFSB", 0).unwrap();
                    f.write_all_at(b"LABELONE", 512).unwrap();
                },
            },
            RealFileFixture {
                label: "btrfs-plus-mdadm",
                data_adopt: false,
                data_force: true,
                write: |_, f| {
                    f.write_all_at(b"_BHRfS_M", 65600).unwrap();
                    f.write_all_at(&0xA92B_4EFCu32.to_le_bytes(), 4096).unwrap();
                },
            },
            RealFileFixture {
                label: "luks-plus-legacy-mbr",
                data_adopt: false,
                data_force: true,
                write: |_, f| {
                    f.write_all_at(b"LUKS\xba\xbe", 0).unwrap();
                    f.write_all_at(&[0x83], 450).unwrap();
                    f.write_all_at(&[0x55, 0xAA], 510).unwrap();
                },
            },
            RealFileFixture {
                label: "ferraid-direct-config",
                data_adopt: false,
                data_force: true,
                write: |path, _| {
                    use ferraid_core::config_store::{ConfigMirror, ReplicaId};
                    use ferraid_core::file_dev::FileDev;
                    use ferraid_core::meta::{
                        ARRAY_META_FORMAT_VERSION, ArrayMeta, DEFAULT_IO_ALIGN, MemberMeta,
                        MemberState, MetaPartUuid, PayloadPartUuid, PoolGuid, PoolName,
                    };
                    use ferraid_core::parity::{DataSlot, ParityKind};

                    let meta_pu = MetaPartUuid::from_bytes([0xE2; 16]).unwrap();
                    let meta = ArrayMeta {
                        format_version: ARRAY_META_FORMAT_VERSION,
                        config_placement: ConfigPlacement::All,
                        array_guid: PoolGuid::from_bytes([0xE0; 16]).unwrap(),
                        array_name: PoolName::new("foreign").unwrap(),
                        granule_size: 4096,
                        region_size: 65536,
                        io_align: DEFAULT_IO_ALIGN,
                        expected_host_replicas: 0,
                        members: vec![
                            MemberMeta::new_data(
                                PayloadPartUuid::from_bytes([0xE1; 16]).unwrap(),
                                DataSlot::new(0).unwrap(),
                                MemberState::Ok,
                                1 << 20,
                                None,
                            ),
                            MemberMeta::new_parity(
                                PayloadPartUuid::from_bytes([0xE3; 16]).unwrap(),
                                ParityKind::P,
                                MemberState::Ok,
                                1 << 20,
                                0,
                                Some(meta_pu),
                                None,
                            ),
                        ],
                        lineage: Vec::new(),
                    };
                    let fdev = FileDev::open(path, true).unwrap();
                    smol::block_on(ConfigMirror::format(
                        vec![(fdev, ReplicaId::Disk(meta_pu))],
                        meta,
                    ))
                    .unwrap();
                },
            },
        ];

        let pool_guid = Guid([0x77; 16]);
        let online_ctx = OnlinePoolContext {
            pool_name: "tank",
            pool_guid,
            config_seqno: 3,
            healthy_parity_count: 1,
            degraded_member_count: 1,
            target_member: Some(("data-0".into(), MemberRole::Data, None)),
        };

        for fx in &fixtures {
            let label = fx.label;
            disk.as_file().set_len(0).unwrap();
            disk.as_file().set_len(256 << 10).unwrap();
            (fx.write)(disk.path(), disk.as_file());
            let dev_str = disk.path().display().to_string();

            let create_data = derive_offline_plan(
                &PlanAction::PoolCreate(ferraid_proto::rpc::PoolCreateSpec {
                    pool: "tank".into(),
                    data: vec![dev_str.clone()],
                    parity: Vec::new(),
                    config_placement: ConfigPlacement::Host,
                    intent_log_dir: None,
                    host_config_dirs: Vec::new(),
                    granule_size: None,
                    region_size: None,
                }),
                &[],
                0,
                None,
                0,
            )
            .unwrap()
            .plan;

            let disk_add = derive_offline_plan(
                &PlanAction::DiskAdd {
                    pool: "tank".into(),
                    devices: vec![dev_str.clone()],
                },
                &[],
                3,
                Some(pool_guid),
                0,
            )
            .unwrap()
            .plan;

            let create_parity = derive_offline_plan(
                &PlanAction::PoolCreate(ferraid_proto::rpc::PoolCreateSpec {
                    pool: "tank".into(),
                    data: Vec::new(),
                    parity: vec![dev_str.clone()],
                    config_placement: ConfigPlacement::Host,
                    intent_log_dir: None,
                    host_config_dirs: Vec::new(),
                    granule_size: None,
                    region_size: None,
                }),
                &[],
                0,
                None,
                0,
            )
            .unwrap()
            .plan;

            let replace_plan = derive_online_plan(
                &PlanAction::DiskReplace {
                    disk: "data-0".into(),
                    new_dev: dev_str,
                },
                &online_ctx,
            )
            .unwrap()
            .plan;

            let want_data_confirm = ConfirmFlags {
                adopt: fx.data_adopt,
                force: fx.data_force,
                confirm_pool: None,
            };
            let want_destructive_confirm = ConfirmFlags {
                adopt: false,
                force: label != "blank",
                confirm_pool: None,
            };
            assert_eq!(
                create_data.required_confirmations, want_data_confirm,
                "fixture={label} PoolCreate.data required_confirmations"
            );
            assert_eq!(
                disk_add.required_confirmations, want_data_confirm,
                "fixture={label} DiskAdd required_confirmations"
            );
            assert_eq!(
                create_parity.required_confirmations, want_destructive_confirm,
                "fixture={label} PoolCreate.parity required_confirmations"
            );
            assert_eq!(
                replace_plan.required_confirmations, want_destructive_confirm,
                "fixture={label} DiskReplace required_confirmations"
            );

            let mut real_cells_ok = 0usize;
            for (plan, role, op_name) in [
                (&create_data, TargetRole::DataAdd, "PoolCreate.data"),
                (&disk_add, TargetRole::DataAdd, "DiskAdd"),
                (&create_parity, TargetRole::Parity, "PoolCreate.parity"),
                (&replace_plan, TargetRole::DataReplace, "DiskReplace"),
            ] {
                for (adopt, force) in flag_pairs {
                    let plan_res = verify_stateless_plan(
                        plan,
                        &plan.target_fingerprint,
                        plan.config_seqno,
                        &ConfirmFlags {
                            adopt,
                            force,
                            confirm_pool: None,
                        },
                    );
                    let pf_res = preflight_and_lock::<ReadOnly>(
                        disk.path(),
                        role,
                        PreflightOpts { adopt, force },
                    );
                    match (plan_res, pf_res) {
                        (Ok(()), Ok(_)) => {}
                        (Err(PlanError::MissingConfirmation(_)), Err(pf_err)) => {
                            let is_ferraid = label == "ferraid-direct-config";
                            match (is_ferraid, pf_err.downcast_ref::<PlanError>()) {
                                (true, Some(PlanError::ForeignMember { .. }))
                                | (false, Some(PlanError::PreFlightFailed(_))) => {}
                                (_, other) => panic!(
                                    "real-file unexpected preflight err fixture={label} op={op_name} role={role:?}: {other:?}"
                                ),
                            }
                        }
                        (p, pf) => panic!(
                            "real-file mismatch fixture={label} op={op_name} role={role:?} adopt={adopt} force={force}: plan={p:?}, pf={}",
                            pf.map(|t| format!("{:?}", t.report().action))
                                .unwrap_or_else(|e| format!("{e:#}"))
                        ),
                    }
                    real_cells_ok += 1;
                }
            }
            assert_eq!(real_cells_ok, 12);
        }
    }

    #[test]
    fn pool_create_dry_run_exact_gpt_usable_bytes_and_fresh_data_impact() {
        use crate::disk::gpt::{
            DEFAULT_META_PARTITION_BYTES, GptPartition, LINUX_FILESYSTEM_TYPE_GUID_BYTES,
            generate_gpt_uuid, plan_member_gpt, plan_member_gpt_bounds, write_gpt_layout,
        };

        let d0 = temp_disk(400 << 20);
        let p0 = temp_disk(400 << 20);
        let d0_str = d0.path().display().to_string();
        let p0_str = p0.path().display().to_string();

        // 1. `plan_member_gpt_bounds` matches `plan_member_gpt` identically for 512 B & 4096 B.
        for lbs in [512u64, 4096u64] {
            for (placement, expected_usable) in [
                (ConfigPlacement::All, 397 << 20),
                (ConfigPlacement::Parity, 397 << 20),
                (ConfigPlacement::Host, 398 << 20),
            ] {
                let (has_cfg, res_tail) = placement_tail_policy(placement, MemberRole::Data);
                let bounds = plan_member_gpt_bounds(400 << 20, lbs, has_cfg, res_tail).unwrap();
                let planned = plan_member_gpt(
                    400 << 20,
                    lbs,
                    MemberRole::Data,
                    "ferraid-data-demo",
                    "demo",
                    has_cfg,
                    res_tail,
                )
                .unwrap();
                assert_eq!(bounds.usable_bytes, expected_usable);
                assert_eq!(bounds.payload_len, planned.payload.len_bytes(lbs));
                assert_eq!(
                    bounds.meta_len,
                    planned.meta.as_ref().map_or(0, |m| m.len_bytes(lbs))
                );
            }
        }
        assert!(plan_member_gpt_bounds(65536, 512, true, DEFAULT_META_PARTITION_BYTES).is_err());

        // 2. Fresh 400 MiB data + parity disks: exact usable bytes + GPT/metadata note.
        for (placement, expected_bytes, expected_note_substr) in [
            (ConfigPlacement::All, 397 << 20, "1 MiB Ferraid metadata"),
            (ConfigPlacement::Parity, 397 << 20, "1 MiB tail reserved"),
            (ConfigPlacement::Host, 398 << 20, "host-only config"),
        ] {
            let plan = derive_offline_plan(
                &PlanAction::PoolCreate(ferraid_proto::rpc::PoolCreateSpec {
                    pool: "demo".into(),
                    data: vec![d0_str.clone()],
                    parity: vec![p0_str.clone()],
                    config_placement: placement,
                    intent_log_dir: None,
                    host_config_dirs: Vec::new(),
                    granule_size: None,
                    region_size: None,
                }),
                &[],
                0,
                None,
                0,
            )
            .unwrap()
            .plan;

            assert_eq!(plan.required_confirmations, ConfirmFlags::default());
            assert!(
                plan.impacts
                    .iter()
                    .any(|i| matches!(i, PlanImpact::FullParityResync { bytes } if *bytes == expected_bytes)),
                "placement={placement:?} expected FullParityResync({expected_bytes}), got {:?}",
                plan.impacts
            );
            assert!(
                plan.impacts.iter().any(|i| matches!(
                    i,
                    PlanImpact::DestroysData { device, detail }
                        if device == &d0_str
                            && detail.contains("GPT")
                            && detail.contains(expected_note_substr)
                )),
                "placement={placement:?} missing fresh data GPT impact note, got {:?}",
                plan.impacts
            );
        }

        // 3. Adopted GPT data disk (200 MiB existing Linux filesystem partition inside 400 MiB):
        //    exact 200 MiB resync size, AdoptsExistingData (NO DestroysData on data disk).
        let adopted = temp_disk(400 << 20);
        let adopted_payload_len = 200 << 20;
        let part = GptPartition {
            part_num: 1,
            type_guid: LINUX_FILESYSTEM_TYPE_GUID_BYTES,
            part_uuid: generate_gpt_uuid().unwrap(),
            first_lba: (1 << 20) / 512,
            last_lba: ((1 << 20) + adopted_payload_len) / 512 - 1,
            attributes: 0,
            name: "existing-xfs".into(),
        };
        write_gpt_layout(
            adopted.as_file(),
            400 << 20,
            512,
            generate_gpt_uuid().unwrap(),
            &[part],
        )
        .unwrap();
        adopted.as_file().write_all_at(b"XFSB", 1 << 20).unwrap();
        let adopted_str = adopted.path().display().to_string();

        let adopt_plan = derive_offline_plan(
            &PlanAction::PoolCreate(ferraid_proto::rpc::PoolCreateSpec {
                pool: "adopted".into(),
                data: vec![adopted_str.clone()],
                parity: vec![p0_str],
                config_placement: ConfigPlacement::All,
                intent_log_dir: None,
                host_config_dirs: Vec::new(),
                granule_size: None,
                region_size: None,
            }),
            &[],
            0,
            None,
            0,
        )
        .unwrap()
        .plan;

        assert!(adopt_plan.required_confirmations.adopt);
        assert!(!adopt_plan.required_confirmations.force);
        assert!(
            adopt_plan
                .impacts
                .iter()
                .any(|i| matches!(i, PlanImpact::FullParityResync { bytes } if *bytes == adopted_payload_len)),
            "expected adopted payload bytes {adopted_payload_len}, got {:?}",
            adopt_plan.impacts
        );
        assert!(
            !adopt_plan.impacts.iter().any(
                |i| matches!(i, PlanImpact::DestroysData { device, .. } if device == &adopted_str)
            ),
            "adopted data disk must NOT emit DestroysData, got {:?}",
            adopt_plan.impacts
        );

        // 4. Kernel partition leaf returns align_down(len_bytes, 4096) without subtracting GPT overhead.
        let part_probed = build_probed_device_from_sigs(
            "/dev/sda1".into(),
            "blk:8:1".into(),
            (400 << 20) + 512,
            512,
            true,
            None,
            &[],
            Vec::new(),
            Vec::new(),
        );
        assert_eq!(
            planned_data_usable_bytes(&part_probed, ConfigPlacement::Parity),
            400 << 20
        );
    }

    #[test]
    fn unreadable_chmod_000_target_fails_closed_in_planner_and_cas() {
        use std::os::unix::fs::PermissionsExt;

        // Root (`euid == 0`) bypasses DAC `000` permissions on Linux, so skip this
        // chmod-based check when running as root; `unreadable_non_block_or_synthetic_target_fails_closed`
        // covers the same fail-closed paths unconditionally even under root.
        // Safety: `geteuid()` is a standard, side-effect-free POSIX syscall.
        if unsafe { libc::geteuid() } == 0 {
            return;
        }

        let target = temp_disk(65536);
        let path = target.path().to_path_buf();
        let path_str = path.display().to_string();
        let pool_guid = Guid([0x55; 16]);

        // Capture a valid preview + fingerprint + PlanCas while the disk is readable & blank.
        let readable_probe = probe_device(&path);
        assert_eq!(readable_probe.probe_status, ProbeStatus::Readable);
        let fp_readable =
            compute_target_fingerprint(std::slice::from_ref(&readable_probe), 3, Some(pool_guid));

        let create_action = PlanAction::PoolCreate(ferraid_proto::rpc::PoolCreateSpec {
            pool: "permtest".into(),
            data: vec![path_str.clone()],
            parity: Vec::new(),
            config_placement: ConfigPlacement::Host,
            intent_log_dir: None,
            host_config_dirs: Vec::new(),
            granule_size: None,
            region_size: None,
        });
        let preview = derive_offline_plan(&create_action, &[], 0, None, 0).unwrap();
        let cas = PlanCas::from_plan(
            create_action.clone(),
            Vec::new(),
            None,
            &preview.plan,
            ConfirmFlags::default(),
        );

        // Stamp an XFS signature and strip all read/write permissions (`chmod 000`).
        {
            let f = OpenOptions::new().write(true).open(&path).unwrap();
            f.write_all_at(b"XFSB", 0).unwrap();
        }
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o000)).unwrap();

        let unreadable_probe = probe_device(&path);
        assert!(
            matches!(unreadable_probe.probe_status, ProbeStatus::Unreadable(_)),
            "chmod 000 target must probe as Unreadable, got {:?}",
            unreadable_probe.probe_status
        );
        let fp_unreadable =
            compute_target_fingerprint(std::slice::from_ref(&unreadable_probe), 3, Some(pool_guid));
        assert_ne!(
            fp_unreadable, fp_readable,
            "Unreadable probe status must hash distinctly from Readable blank"
        );

        // All offline planning actions targeting the unreadable device fail closed.
        assert!(matches!(
            derive_offline_plan(&create_action, &[], 0, None, 0),
            Err(PlanError::PreFlightFailed(_))
        ));
        assert!(matches!(
            derive_offline_plan(
                &PlanAction::PoolCreate(ferraid_proto::rpc::PoolCreateSpec {
                    pool: "permtest".into(),
                    data: Vec::new(),
                    parity: vec![path_str.clone()],
                    config_placement: ConfigPlacement::Host,
                    intent_log_dir: None,
                    host_config_dirs: Vec::new(),
                    granule_size: None,
                    region_size: None,
                }),
                &[],
                0,
                None,
                0,
            ),
            Err(PlanError::PreFlightFailed(_))
        ));
        assert!(matches!(
            derive_offline_plan(
                &PlanAction::DiskAdd {
                    pool: "permtest".into(),
                    devices: vec![path_str.clone()],
                },
                &[],
                3,
                Some(pool_guid),
                0,
            ),
            Err(PlanError::PreFlightFailed(_))
        ));
        assert!(matches!(
            derive_offline_plan(
                &PlanAction::DiskWipe {
                    devices: vec![path_str.clone()],
                },
                &[],
                3,
                Some(pool_guid),
                0,
            ),
            Err(PlanError::PreFlightFailed(_))
        ));
        assert!(matches!(
            derive_offline_plan(
                &PlanAction::DiskRebind {
                    pool: "permtest".into(),
                    disk: "data-0".into(),
                    dev: path_str.clone(),
                },
                &[],
                3,
                Some(pool_guid),
                0,
            ),
            Err(PlanError::PreFlightFailed(_))
        ));

        // PlanCas::verify_under_lock fails closed instead of accepting the unreadable target as blank.
        assert!(matches!(
            cas.verify_under_lock(None, 0),
            Err(PlanError::PreFlightFailed(_))
        ));

        // Online planning fails closed on DiskReplace and DiskReattach (both direct and pre-probed).
        let online_ctx = OnlinePoolContext {
            pool_name: "permtest",
            pool_guid,
            config_seqno: 3,
            healthy_parity_count: 1,
            degraded_member_count: 1,
            target_member: Some(("data-0".into(), MemberRole::Data, Some(path.clone()))),
        };
        let replace_action = PlanAction::DiskReplace {
            disk: "data-0".into(),
            new_dev: path_str,
        };
        assert!(matches!(
            derive_online_plan(&replace_action, &online_ctx),
            Err(PlanError::PreFlightFailed(_))
        ));
        assert!(matches!(
            derive_online_plan_with_probed(&replace_action, &online_ctx, Some(unreadable_probe)),
            Err(PlanError::PreFlightFailed(_))
        ));
        assert!(matches!(
            derive_online_plan(
                &PlanAction::DiskReattach {
                    disk: "data-0".into()
                },
                &online_ctx
            ),
            Err(PlanError::PreFlightFailed(_))
        ));

        // Restore permissions for clean drop.
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o600)).unwrap();
    }

    #[test]
    fn unreadable_non_block_or_synthetic_target_fails_closed() {
        let dir = crate::test_support::tempdir();
        let dir_str = dir.path().display().to_string();
        let pool_guid = Guid([0x66; 16]);

        // Directories fail `open_inspect_backing` with `NotBlockOrFile` even as root.
        let probed = probe_device(dir.path());
        assert!(matches!(probed.probe_status, ProbeStatus::Unreadable(_)));

        let blank_same_key = build_probed_device_from_sigs(
            dir_str.clone(),
            probed.canonical_key.clone(),
            0,
            512,
            false,
            None,
            &[],
            Vec::new(),
            Vec::new(),
        );
        let fp_unreadable =
            compute_target_fingerprint(std::slice::from_ref(&probed), 1, Some(pool_guid));
        let fp_readable =
            compute_target_fingerprint(std::slice::from_ref(&blank_same_key), 1, Some(pool_guid));
        assert_ne!(fp_unreadable, fp_readable);

        assert!(matches!(
            derive_offline_plan(
                &PlanAction::DiskAdd {
                    pool: "tank".into(),
                    devices: vec![dir_str.clone()],
                },
                &[],
                1,
                Some(pool_guid),
                0,
            ),
            Err(PlanError::PreFlightFailed(_))
        ));

        let ctx = OnlinePoolContext {
            pool_name: "tank",
            pool_guid,
            config_seqno: 1,
            healthy_parity_count: 1,
            degraded_member_count: 1,
            target_member: Some(("data-0".into(), MemberRole::Data, None)),
        };
        assert!(matches!(
            derive_online_plan_with_probed(
                &PlanAction::DiskReplace {
                    disk: "data-0".into(),
                    new_dev: dir_str,
                },
                &ctx,
                Some(probed),
            ),
            Err(PlanError::PreFlightFailed(_))
        ));
    }
}
