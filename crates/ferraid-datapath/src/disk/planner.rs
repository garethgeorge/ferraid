//! Stateless anti-TOCTOU `PreviewPlan -> Execute` guard.
//!
//! Shared by online pool mutations on `admin.sock` (`DiskFail`, `DiskReplace`,
//! `DiskReattach`) and offline direct root CLI mutations (`OfflineOp`):
//!
//! 1. **Preview:** Read-only probe of target devices (`DeviceKey`, byte length,
//!    sector size, partition flag, `/proc/self/mountinfo` mounts,
//!    `/sys/dev/block/.../holders`, foreign signatures / ferraid anchors) +
//!    current pool `config_seqno`. Produces a deterministic XXH3-128
//!    `target_fingerprint`, structured [`PlanImpact`]s, and required
//!    [`ConfirmFlags`] wrapped in an [`ActionPlan`] (zero server-side state).
//! 2. **Execute (compare-and-swap):** Re-derives the live [`ActionPlan`] right
//!    before mutating (on the coordinator thread or under `PoolLockGuard` +
//!    exclusive backing fds), verifies `expected_fingerprint` and
//!    `expected_seqno` match ([`ConflictReason::StalePlan`] on drift), and
//!    validates every bit of `required_confirmations`.

use std::os::unix::ffi::OsStrExt;
use std::path::{Path, PathBuf};

use ferraid_core::meta::{ConfigPlacement, Guid, Hash128, MemberRole};
use ferraid_proto::rpc::{
    ActionPlan, ConfirmFlags, ConflictReason, PlanAction, PlanImpact, VdevMount,
};
use xxhash_rust::xxh3::Xxh3;

use crate::disk::device::{BackingOpenError, DeviceKey};
use crate::disk::preflight::{
    InspectedDevice, PreflightOpts, TargetRole, assess_target_policy, inspect_device_readonly,
};

/// Target domain hashed into a stateless plan anti-TOCTOU fingerprint.
pub enum FingerprintTarget<'a> {
    Devices(&'a [&'a InspectedDevice]),
    Member {
        action: &'a str,
        member_guid: Guid,
    },
    MissingPath(&'a Path),
    /// Pool-level action (`pool_rename`, `pool_recover`); `pool_guid` is
    /// already hashed in the envelope header.
    PoolAction(&'a str),
    /// Operator-authorized conflict resolution (`pool recover --accept-replica`):
    /// binds both the selected replica identity and its verified payload digest.
    AcceptReplica {
        replica_id: &'a str,
        payload_hash: Hash128,
    },
}

/// Deterministic 32-char lowercase hex XXH3-128 fingerprint over pool identity,
/// `config_seqno`, and [`FingerprintTarget`]. Never hashes freshly generated
/// GPT UUIDs.
pub fn fingerprint_plan(
    pool_guid: Option<Guid>,
    config_seqno: u64,
    target: FingerprintTarget<'_>,
) -> String {
    let mut hasher = Xxh3::new();
    hasher.update(b"ferraid-plan-fp-v2\0");
    match pool_guid {
        Some(g) => {
            hasher.update(&[1u8]);
            hasher.update(&g.0);
        }
        None => hasher.update(&[0u8]),
    }
    hasher.update(&config_seqno.to_le_bytes());

    match target {
        FingerprintTarget::Devices(devices) => {
            hasher.update(&[1u8]);
            let mut sorted: Vec<&InspectedDevice> = devices.to_vec();
            sorted.sort_by(|a, b| {
                a.identity
                    .key
                    .cmp(&b.identity.key)
                    .then_with(|| a.path.cmp(&b.path))
            });
            sorted.dedup_by(|a, b| a.identity.key == b.identity.key);
            hasher.update(&(sorted.len() as u64).to_le_bytes());
            for dev in sorted {
                match dev.identity.key {
                    DeviceKey::Block(maj, min) => {
                        hasher.update(&[1u8]);
                        hasher.update(&maj.to_le_bytes());
                        hasher.update(&min.to_le_bytes());
                    }
                    DeviceKey::File(d, i) => {
                        hasher.update(&[2u8]);
                        hasher.update(&d.to_le_bytes());
                        hasher.update(&i.to_le_bytes());
                    }
                }
                hasher.update(&dev.identity.len_bytes.to_le_bytes());
                hasher.update(&dev.identity.logical_bs.to_le_bytes());
                hasher.update(&[u8::from(dev.identity.is_partition)]);

                let mut sigs: Vec<String> =
                    dev.signatures.iter().map(ToString::to_string).collect();
                sigs.sort();
                sigs.dedup();
                hasher.update(&(sigs.len() as u64).to_le_bytes());
                for s in &sigs {
                    hash_str(&mut hasher, s);
                }

                let mut mounts: Vec<&VdevMount> = dev.mounts.iter().collect();
                mounts.sort_by(|a, b| {
                    a.mountpoint
                        .cmp(&b.mountpoint)
                        .then_with(|| a.fstype.cmp(&b.fstype))
                        .then_with(|| a.read_only.cmp(&b.read_only))
                        .then_with(|| a.source.cmp(&b.source))
                });
                mounts.dedup();
                hasher.update(&(mounts.len() as u64).to_le_bytes());
                for m in mounts {
                    hash_str(&mut hasher, &m.mountpoint);
                    hash_str(&mut hasher, &m.fstype);
                    hasher.update(&[u8::from(m.read_only)]);
                    hash_str(&mut hasher, &m.source);
                }

                let mut holders: Vec<&str> = dev.holders.iter().map(String::as_str).collect();
                holders.sort();
                holders.dedup();
                hasher.update(&(holders.len() as u64).to_le_bytes());
                for h in holders {
                    hash_str(&mut hasher, h);
                }
            }
        }
        FingerprintTarget::Member {
            action,
            member_guid,
        } => {
            hasher.update(&[2u8]);
            hash_str(&mut hasher, action);
            hasher.update(&member_guid.0);
        }
        FingerprintTarget::MissingPath(path) => {
            hasher.update(&[3u8]);
            hash_bytes(&mut hasher, path.as_os_str().as_bytes());
        }
        FingerprintTarget::PoolAction(action) => {
            hasher.update(&[4u8]);
            hash_str(&mut hasher, action);
        }
        FingerprintTarget::AcceptReplica {
            replica_id,
            payload_hash,
        } => {
            hasher.update(&[5u8]);
            hash_str(&mut hasher, replica_id);
            hasher.update(&payload_hash.0);
        }
    }

    format!("{:032x}", hasher.digest128())
}

/// Context about a live pool passed to [`plan_online_action`].
pub(crate) struct OnlinePoolContext<'a> {
    pub pool_name: &'a str,
    pub pool_guid: Guid,
    pub config_placement: ConfigPlacement,
    pub config_seqno: u64,
    pub healthy_parity_count: u32,
    pub degraded_member_count: u32,
    /// Optional resolved target member `(name, guid, role, recorded_dev_path)`.
    pub target_member: Option<(String, Guid, MemberRole, Option<PathBuf>)>,
}

/// Shared online planner used by both `preview_online_plan` and `on_execute`:
/// - `DiskFail`: zero disk I/O (never probes a hung/failing disk); hashes the
///   resolved member `Guid` so distinct members at the same `config_seqno`
///   never collide.
/// - `DiskReattach`: rejects `rec_path == None` with [`PlanError::InvalidAction`]
///   and tolerates missing paths via [`FingerprintTarget::MissingPath`].
/// - `DiskReplace`: assesses the single inspected snapshot via
///   [`assess_target_policy`] (falling back to [`FingerprintTarget::MissingPath`]
///   when the target path cannot be inspected).
fn inspect_and_fingerprint<'a>(
    pool_guid: Guid,
    config_seqno: u64,
    path: &Path,
    inspected: Option<&'a InspectedDevice>,
    owned: &'a mut Option<InspectedDevice>,
) -> Result<(Option<&'a InspectedDevice>, String), PlanError> {
    if inspected.is_none() {
        match inspect_device_readonly(path) {
            Ok(dev) => *owned = Some(dev),
            Err(e)
                if e.chain().any(|c| {
                    matches!(
                        c.downcast_ref::<BackingOpenError>(),
                        Some(BackingOpenError::NotFound { .. })
                    )
                }) => {}
            Err(e) => {
                return Err(PlanError::PreFlightFailed(format!(
                    "cannot inspect target '{}': {e:#}",
                    path.display()
                )));
            }
        }
    }
    let dev = inspected.or(owned.as_ref());
    let fp = match dev {
        Some(d) => fingerprint_plan(
            Some(pool_guid),
            config_seqno,
            FingerprintTarget::Devices(std::slice::from_ref(&d)),
        ),
        None => fingerprint_plan(
            Some(pool_guid),
            config_seqno,
            FingerprintTarget::MissingPath(path),
        ),
    };
    Ok((dev, fp))
}

/// Verify that a kernel partition leaf node (`is_partition == true`) is allowed
/// for this pool/operation: partition-leaf members are strictly restricted to
/// `--host-only-config` (`ConfigPlacement::Host` + `IntentPlacement::Host`)
/// payload-only pools (zero on-disk config or intent partitions).
pub fn ensure_partition_leaf_allowed(
    path: &Path,
    role_or_label: &str,
    config_placement: ConfigPlacement,
    has_config: bool,
    has_disk_intent: bool,
) -> anyhow::Result<()> {
    if config_placement != ConfigPlacement::Host || has_config || has_disk_intent {
        anyhow::bail!(
            "{role_or_label} ({}) is a kernel partition node; partition-leaf members require \
             --host-only-config (config and intent logs live on the host and the partition \
             is used purely for data or parity payload)",
            path.display()
        );
    }
    Ok(())
}

pub(crate) fn plan_online_action(
    action: &PlanAction,
    ctx: &OnlinePoolContext<'_>,
    inspected: Option<&InspectedDevice>,
) -> Result<ActionPlan, PlanError> {
    let mut impacts = Vec::new();
    let mut required = ConfirmFlags::default();

    let (summary, target_fingerprint) = match action {
        PlanAction::DiskFail { disk } => {
            let (name, member_guid, _role, _rec_path) = ctx
                .target_member
                .as_ref()
                .ok_or_else(|| PlanError::InvalidAction(format!("unknown member '{disk}'")))?;
            let remaining_ft = ctx
                .healthy_parity_count
                .saturating_sub(ctx.degraded_member_count.saturating_add(1));
            impacts.push(PlanImpact::DegradesRedundancy {
                remaining_fault_tolerance: remaining_ft,
            });
            let fp = fingerprint_plan(
                Some(ctx.pool_guid),
                ctx.config_seqno,
                FingerprintTarget::Member {
                    action: "disk_fail",
                    member_guid: *member_guid,
                },
            );
            (
                format!("mark disk '{name}' failed in pool '{}'", ctx.pool_name),
                fp,
            )
        }
        PlanAction::DiskReplace { disk, new_dev } => {
            let (name, _member_guid, role, _rec_path) = ctx
                .target_member
                .as_ref()
                .ok_or_else(|| PlanError::InvalidAction(format!("unknown member '{disk}'")))?;
            let path = PathBuf::from(new_dev);
            impacts.push(PlanImpact::DestroysData {
                device: new_dev.clone(),
                detail: format!("target device will be overwritten by rebuild of '{name}'"),
            });
            let mut owned = None;
            let (dev, fp) = inspect_and_fingerprint(
                ctx.pool_guid,
                ctx.config_seqno,
                &path,
                inspected,
                &mut owned,
            )?;
            if let Some(dev) = dev {
                if dev.identity.is_partition {
                    ensure_partition_leaf_allowed(
                        &path,
                        name,
                        ctx.config_placement,
                        ctx.config_placement.has_disk_config(),
                        false,
                    )
                    .map_err(|e| PlanError::InvalidAction(format!("{e:#}")))?;
                }
                let target_role = match role {
                    MemberRole::Data => TargetRole::DataReplace,
                    MemberRole::Parity => TargetRole::Parity,
                };
                let assessment = assess_target_policy(dev, target_role, PreflightOpts::default());
                impacts.extend(assessment.impacts);
                required = assessment.required;
            }
            (
                format!(
                    "replace disk '{name}' with '{new_dev}' in pool '{}'",
                    ctx.pool_name
                ),
                fp,
            )
        }
        PlanAction::DiskReattach { disk } => {
            let (name, _member_guid, _role, rec_path) = ctx
                .target_member
                .as_ref()
                .ok_or_else(|| PlanError::InvalidAction(format!("unknown member '{disk}'")))?;
            let path = rec_path.clone().ok_or_else(|| {
                PlanError::InvalidAction(format!(
                    "member '{name}' has no recorded device path; use `disk replace` with an explicit device"
                ))
            })?;
            let mut owned = None;
            let (_, fp) = inspect_and_fingerprint(
                ctx.pool_guid,
                ctx.config_seqno,
                &path,
                inspected,
                &mut owned,
            )?;
            impacts.push(PlanImpact::DestroysData {
                device: path.display().to_string(),
                detail: format!("member '{name}' will be rebuilt onto its recorded device"),
            });
            (
                format!(
                    "reattach and rebuild disk '{name}' onto '{}' in pool '{}'",
                    path.display(),
                    ctx.pool_name
                ),
                fp,
            )
        }
    };

    Ok(ActionPlan {
        summary,
        config_seqno: ctx.config_seqno,
        target_fingerprint,
        impacts,
        required_confirmations: required,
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
    if required.allow_parity_invalidation && !provided.allow_parity_invalidation {
        return Err(PlanError::MissingConfirmation(
            "confirmation required: adopting existing data into an existing pool invalidates ALL \
             existing parity and leaves the array unprotected during a full parity resync; \
             prefer adding a cleared disk and copying data onto it, or pass \
             --allow-parity-invalidation alongside --keep-existing-data to accept this exposure window"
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

fn hash_bytes(hasher: &mut Xxh3, bytes: &[u8]) {
    hasher.update(&(bytes.len() as u64).to_le_bytes());
    hasher.update(bytes);
}

fn hash_str(hasher: &mut Xxh3, s: &str) {
    hash_bytes(hasher, s.as_bytes());
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::disk::device::BackingIdentity;
    use crate::disk::preflight::{ForeignSignature, classify_signatures};
    use crate::test_support::temp_disk;
    use std::ffi::OsStr;
    use std::fs::OpenOptions;
    use std::os::unix::fs::FileExt;

    #[test]
    fn fingerprint_plan_determinism_dedup_and_domain_separation() {
        let make_dev =
            |path: &str, key: DeviceKey, len: u64, lbs: u32, is_part: bool| InspectedDevice {
                path: PathBuf::from(path),
                identity: BackingIdentity {
                    is_block: matches!(key, DeviceKey::Block(..)),
                    is_partition: is_part,
                    len_bytes: len,
                    logical_bs: lbs,
                    physical_bs: lbs,
                    key,
                    dev_num: (8, 0),
                },
                signatures: vec![
                    ForeignSignature::Lvm2Pv { in_gpt_part: None },
                    ForeignSignature::Mbr { protective: true },
                ],
                summary: classify_signatures(&[]),
                mounts: vec![
                    VdevMount {
                        mountpoint: "/mnt/b".into(),
                        fstype: "ext4".into(),
                        read_only: false,
                        source: "/dev/sdb".into(),
                    },
                    VdevMount {
                        mountpoint: "/mnt/a".into(),
                        fstype: "xfs".into(),
                        read_only: true,
                        source: "/dev/sda".into(),
                    },
                ],
                holders: vec!["8:1:dm-1".into(), "8:0:dm-0".into()],
            };

        let g1 = Guid([0x11; 16]);
        let g2 = Guid([0x22; 16]);
        let d0 = make_dev("/dev/sda", DeviceKey::Block(8, 0), 1024, 512, false);
        let d1 = make_dev("/dev/sdb", DeviceKey::Block(8, 16), 2048, 4096, false);

        // Permuted device order, signature order, mount order, and holder order hash identically.
        let mut d0_perm = d0.clone();
        d0_perm.signatures.reverse();
        d0_perm.mounts.reverse();
        d0_perm.holders.reverse();
        let fp_a = fingerprint_plan(Some(g1), 7, FingerprintTarget::Devices(&[&d0, &d1]));
        let fp_b = fingerprint_plan(Some(g1), 7, FingerprintTarget::Devices(&[&d1, &d0_perm]));
        assert_eq!(fp_a.len(), 32);
        assert_eq!(fp_a, fp_b);

        // Canonical DeviceKey dedup: duplicate alias path collapses to the same hash.
        let mut d0_alias = d0.clone();
        d0_alias.path = PathBuf::from("/dev/disk/by-id/ata-DISK0");
        assert_eq!(
            fingerprint_plan(Some(g1), 7, FingerprintTarget::Devices(&[&d0])),
            fingerprint_plan(Some(g1), 7, FingerprintTarget::Devices(&[&d0, &d0_alias]))
        );

        // Sensitivity to device identity fields (len_bytes, logical_bs, is_partition).
        let base_single = fingerprint_plan(Some(g1), 7, FingerprintTarget::Devices(&[&d0]));
        let mut d0_len = d0.clone();
        d0_len.identity.len_bytes += 512;
        assert_ne!(
            base_single,
            fingerprint_plan(Some(g1), 7, FingerprintTarget::Devices(&[&d0_len]))
        );
        let mut d0_lbs = d0.clone();
        d0_lbs.identity.logical_bs = 4096;
        assert_ne!(
            base_single,
            fingerprint_plan(Some(g1), 7, FingerprintTarget::Devices(&[&d0_lbs]))
        );
        let mut d0_part = d0.clone();
        d0_part.identity.is_partition = true;
        assert_ne!(
            base_single,
            fingerprint_plan(Some(g1), 7, FingerprintTarget::Devices(&[&d0_part]))
        );

        // Mutating signatures, mounts, or holders changes the digest; duplicates dedup identically.
        let mut d0_sig = d0.clone();
        d0_sig.signatures.push(ForeignSignature::Mdadm {
            offset: 4096,
            in_gpt_part: None,
        });
        assert_ne!(
            base_single,
            fingerprint_plan(Some(g1), 7, FingerprintTarget::Devices(&[&d0_sig]))
        );
        let mut d0_sig_dup = d0.clone();
        d0_sig_dup.signatures.push(d0.signatures[0].clone());
        assert_eq!(
            base_single,
            fingerprint_plan(Some(g1), 7, FingerprintTarget::Devices(&[&d0_sig_dup]))
        );

        let mut d0_mnt = d0.clone();
        d0_mnt.mounts.push(VdevMount {
            mountpoint: "/mnt/c".into(),
            fstype: "btrfs".into(),
            read_only: false,
            source: "/dev/sdc".into(),
        });
        assert_ne!(
            base_single,
            fingerprint_plan(Some(g1), 7, FingerprintTarget::Devices(&[&d0_mnt]))
        );
        let mut d0_mnt_dup = d0.clone();
        d0_mnt_dup.mounts.push(d0.mounts[0].clone());
        assert_eq!(
            base_single,
            fingerprint_plan(Some(g1), 7, FingerprintTarget::Devices(&[&d0_mnt_dup]))
        );

        let mut d0_hld = d0.clone();
        d0_hld.holders.push("8:2:dm-2".into());
        assert_ne!(
            base_single,
            fingerprint_plan(Some(g1), 7, FingerprintTarget::Devices(&[&d0_hld]))
        );
        let mut d0_hld_dup = d0.clone();
        d0_hld_dup.holders.push(d0.holders[0].clone());
        assert_eq!(
            base_single,
            fingerprint_plan(Some(g1), 7, FingerprintTarget::Devices(&[&d0_hld_dup]))
        );

        // Sensitivity to pool_guid (including None vs Some(all-zero)) and config_seqno.
        assert_ne!(
            fingerprint_plan(None, 7, FingerprintTarget::Devices(&[])),
            fingerprint_plan(Some(Guid([0; 16])), 7, FingerprintTarget::Devices(&[]))
        );
        assert_ne!(
            fingerprint_plan(Some(g1), 7, FingerprintTarget::Devices(&[])),
            fingerprint_plan(Some(g2), 7, FingerprintTarget::Devices(&[]))
        );
        assert_ne!(
            fingerprint_plan(Some(g1), 7, FingerprintTarget::Devices(&[])),
            fingerprint_plan(Some(g1), 8, FingerprintTarget::Devices(&[]))
        );

        // Sensitivity to Member action and member_guid.
        let fp_mem = fingerprint_plan(
            Some(g1),
            7,
            FingerprintTarget::Member {
                action: "disk_fail",
                member_guid: g1,
            },
        );
        assert_ne!(
            fp_mem,
            fingerprint_plan(
                Some(g1),
                7,
                FingerprintTarget::Member {
                    action: "disk_remove",
                    member_guid: g1,
                },
            )
        );
        assert_ne!(
            fp_mem,
            fingerprint_plan(
                Some(g1),
                7,
                FingerprintTarget::Member {
                    action: "disk_fail",
                    member_guid: g2,
                },
            )
        );

        // Distinct non-UTF-8 OsStr byte sequences produce distinct hashes.
        let p_fe = Path::new(OsStr::from_bytes(b"/dev/disk-\xfe"));
        let p_ff = Path::new(OsStr::from_bytes(b"/dev/disk-\xff"));
        let fp_miss_fe = fingerprint_plan(Some(g1), 7, FingerprintTarget::MissingPath(p_fe));
        let fp_miss_ff = fingerprint_plan(Some(g1), 7, FingerprintTarget::MissingPath(p_ff));
        assert_ne!(fp_miss_fe, fp_miss_ff);

        // Cross-variant domain separation (Devices(&[]) vs Member vs MissingPath vs PoolAction).
        let fp_empty = fingerprint_plan(Some(g1), 7, FingerprintTarget::Devices(&[]));
        let fp_pool_ren =
            fingerprint_plan(Some(g1), 7, FingerprintTarget::PoolAction("pool_rename"));
        let fp_pool_rec =
            fingerprint_plan(Some(g1), 7, FingerprintTarget::PoolAction("pool_recover"));
        assert_ne!(fp_empty, fp_mem);
        assert_ne!(fp_empty, fp_miss_fe);
        assert_ne!(fp_mem, fp_miss_fe);
        assert_ne!(fp_pool_ren, fp_pool_rec);
        assert_ne!(fp_pool_ren, fp_empty);
        assert_ne!(fp_pool_ren, fp_mem);
        assert_ne!(fp_pool_ren, fp_miss_fe);
    }

    #[test]
    fn fingerprint_and_seqno_drift_return_stale_plan() {
        let img = temp_disk(65536);
        let pool_guid = Guid([0x42; 16]);
        let ctx = OnlinePoolContext {
            pool_name: "tank",
            pool_guid,
            config_placement: ConfigPlacement::OnDisk,
            config_seqno: 5,
            healthy_parity_count: 1,
            degraded_member_count: 1,
            target_member: Some(("data-1".into(), Guid([0xD1; 16]), MemberRole::Data, None)),
        };
        let action = PlanAction::DiskReplace {
            disk: "data-1".into(),
            new_dev: img.path().display().to_string(),
        };
        let preview = plan_online_action(&action, &ctx, None).unwrap();
        assert!(!preview.required_confirmations.force);
        assert_eq!(preview.config_seqno, 5);
        assert_eq!(preview.target_fingerprint.len(), 32);

        assert!(
            verify_stateless_plan(
                &preview,
                &preview.target_fingerprint,
                preview.config_seqno,
                &ConfirmFlags::default(),
            )
            .is_ok()
        );

        let f = OpenOptions::new().write(true).open(img.path()).unwrap();
        f.write_all_at(b"XFSB", 0).unwrap();
        drop(f);

        let drifted = plan_online_action(&action, &ctx, None).unwrap();
        assert_ne!(drifted.target_fingerprint, preview.target_fingerprint);
        assert!(drifted.required_confirmations.force);
        assert_eq!(
            verify_stateless_plan(
                &drifted,
                &preview.target_fingerprint,
                preview.config_seqno,
                &ConfirmFlags::default(),
            )
            .unwrap_err(),
            PlanError::StalePlan(ConflictReason::StalePlan {
                expected: preview.target_fingerprint.clone(),
                current: drifted.target_fingerprint.clone(),
            })
        );

        assert!(matches!(
            verify_stateless_plan(
                &drifted,
                &drifted.target_fingerprint,
                99,
                &ConfirmFlags {
                    force: true,
                    ..Default::default()
                },
            ),
            Err(PlanError::StalePlan(ConflictReason::StalePlan { .. }))
        ));
    }

    #[test]
    fn confirm_flags_gating_and_disk_fail_uniqueness() {
        let dirty = temp_disk(65536);
        OpenOptions::new()
            .write(true)
            .open(dirty.path())
            .unwrap()
            .write_all_at(b"XFSB", 0)
            .unwrap();

        let pool_guid = Guid([0x11; 16]);
        let ctx0 = OnlinePoolContext {
            pool_name: "tank",
            pool_guid,
            config_placement: ConfigPlacement::OnDisk,
            config_seqno: 2,
            healthy_parity_count: 1,
            degraded_member_count: 0,
            target_member: Some(("data-0".into(), Guid([0xA0; 16]), MemberRole::Data, None)),
        };
        let ctx1 = OnlinePoolContext {
            pool_name: "tank",
            pool_guid,
            config_placement: ConfigPlacement::OnDisk,
            config_seqno: 2,
            healthy_parity_count: 1,
            degraded_member_count: 0,
            target_member: Some(("data-1".into(), Guid([0xA1; 16]), MemberRole::Data, None)),
        };

        // DiskFail hashes member Guid without touching disk, so distinct members differ.
        let fail0 = plan_online_action(
            &PlanAction::DiskFail {
                disk: "data-0".into(),
            },
            &ctx0,
            None,
        )
        .unwrap();
        let fail1 = plan_online_action(
            &PlanAction::DiskFail {
                disk: "data-1".into(),
            },
            &ctx1,
            None,
        )
        .unwrap();
        assert_ne!(fail0.target_fingerprint, fail1.target_fingerprint);
        assert_eq!(fail0.summary, "mark disk 'data-0' failed in pool 'tank'");

        // Foreign signature on DiskReplace requires `--force`.
        let replace = PlanAction::DiskReplace {
            disk: "data-0".into(),
            new_dev: dirty.path().display().to_string(),
        };
        let plan = plan_online_action(&replace, &ctx0, None).unwrap();
        assert!(plan.required_confirmations.force);
        assert!(
            plan.impacts
                .iter()
                .any(|i| matches!(i, PlanImpact::ForeignSignature { .. }))
        );
        assert!(matches!(
            verify_stateless_plan(
                &plan,
                &plan.target_fingerprint,
                plan.config_seqno,
                &ConfirmFlags::default(),
            ),
            Err(PlanError::MissingConfirmation(_))
        ));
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

        // Adopt + confirm_pool direct check_confirmations checks.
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
            allow_parity_invalidation: false,
            confirm_pool: Some("tank".into()),
        };
        assert!(check_confirmations(&req, &ConfirmFlags::default()).is_err());
        assert!(
            check_confirmations(
                &req,
                &ConfirmFlags {
                    adopt: true,
                    force: true,
                    allow_parity_invalidation: false,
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
                    allow_parity_invalidation: false,
                    confirm_pool: Some("tank".into()),
                }
            )
            .is_ok()
        );

        // `allow_parity_invalidation` must be explicitly provided and is never bypassed by `force`.
        let parity_inv_req = ConfirmFlags {
            adopt: true,
            allow_parity_invalidation: true,
            ..Default::default()
        };
        let err_inv = check_confirmations(
            &parity_inv_req,
            &ConfirmFlags {
                adopt: true,
                ..Default::default()
            },
        )
        .unwrap_err()
        .to_string();
        assert!(err_inv.contains("--allow-parity-invalidation"));
        assert!(err_inv.contains("invalidates ALL existing parity"));
        assert!(
            check_confirmations(
                &parity_inv_req,
                &ConfirmFlags {
                    force: true,
                    ..Default::default()
                },
            )
            .is_err(),
            "--force must not bypass --allow-parity-invalidation"
        );
        assert!(
            check_confirmations(
                &parity_inv_req,
                &ConfirmFlags {
                    adopt: true,
                    allow_parity_invalidation: true,
                    ..Default::default()
                },
            )
            .is_ok()
        );
    }

    #[test]
    fn unreadable_chmod_000_target_fails_closed_in_online_planning() {
        use std::os::unix::fs::PermissionsExt;

        let img = temp_disk(65536);
        let path = img.path().to_path_buf();
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o000)).unwrap();
        // Root bypasses mode 0000; skip gracefully under root VM runs.
        let is_unreadable = std::fs::File::open(&path).is_err();
        if !is_unreadable {
            std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o600)).unwrap();
            return;
        }

        let ctx = OnlinePoolContext {
            pool_name: "permtest",
            pool_guid: Guid([0x55; 16]),
            config_placement: ConfigPlacement::OnDisk,
            config_seqno: 3,
            healthy_parity_count: 1,
            degraded_member_count: 1,
            target_member: Some((
                "data-0".into(),
                Guid([0xA0; 16]),
                MemberRole::Data,
                Some(path.clone()),
            )),
        };
        let replace_action = PlanAction::DiskReplace {
            disk: "data-0".into(),
            new_dev: path.display().to_string(),
        };
        assert!(matches!(
            plan_online_action(&replace_action, &ctx, None),
            Err(PlanError::PreFlightFailed(_))
        ));
        assert!(matches!(
            plan_online_action(
                &PlanAction::DiskReattach {
                    disk: "data-0".into()
                },
                &ctx,
                None,
            ),
            Err(PlanError::PreFlightFailed(_))
        ));

        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o600)).unwrap();
    }

    #[test]
    fn unreadable_non_block_target_fails_closed_and_missing_path_allowed() {
        let dir = crate::test_support::tempdir();
        let dir_str = dir.path().display().to_string();
        let pool_guid = Guid([0x66; 16]);
        let missing = dir.path().join("absent.img");
        let ctx = OnlinePoolContext {
            pool_name: "tank",
            pool_guid,
            config_placement: ConfigPlacement::OnDisk,
            config_seqno: 1,
            healthy_parity_count: 1,
            degraded_member_count: 1,
            target_member: Some((
                "data-0".into(),
                Guid([0xB0; 16]),
                MemberRole::Data,
                Some(missing.clone()),
            )),
        };

        // Directories fail `open_inspect_backing` with `NotBlockOrFile` even as root.
        assert!(matches!(
            plan_online_action(
                &PlanAction::DiskReplace {
                    disk: "data-0".into(),
                    new_dev: dir_str,
                },
                &ctx,
                None,
            ),
            Err(PlanError::PreFlightFailed(_))
        ));

        // Genuinely missing path (`BackingOpenError::NotFound`) uses `MissingPath`.
        let reattach = plan_online_action(
            &PlanAction::DiskReattach {
                disk: "data-0".into(),
            },
            &ctx,
            None,
        )
        .unwrap();
        assert_eq!(
            reattach.target_fingerprint,
            fingerprint_plan(Some(pool_guid), 1, FingerprintTarget::MissingPath(&missing))
        );
    }

    #[test]
    fn plan_online_replace_rejects_partition_leaf_under_on_disk_and_allows_host() {
        let part_dev = InspectedDevice {
            path: PathBuf::from("/dev/sda2"),
            identity: BackingIdentity {
                is_block: true,
                is_partition: true,
                len_bytes: 16 << 20,
                logical_bs: 512,
                physical_bs: 512,
                key: DeviceKey::Block(8, 2),
                dev_num: (8, 2),
            },
            signatures: Vec::new(),
            summary: classify_signatures(&[]),
            mounts: Vec::new(),
            holders: Vec::new(),
        };
        let action = PlanAction::DiskReplace {
            disk: "data-0".into(),
            new_dev: "/dev/sda2".into(),
        };
        let make_ctx = |config_placement| OnlinePoolContext {
            pool_name: "tank",
            pool_guid: Guid([0x77; 16]),
            config_placement,
            config_seqno: 2,
            healthy_parity_count: 1,
            degraded_member_count: 1,
            target_member: Some(("data-0".into(), Guid([0xC0; 16]), MemberRole::Data, None)),
        };

        let err = plan_online_action(&action, &make_ctx(ConfigPlacement::OnDisk), Some(&part_dev))
            .unwrap_err();
        assert!(
            matches!(err, PlanError::InvalidAction(ref msg) if msg.contains("--host-only-config")),
            "expected InvalidAction requiring --host-only-config, got {err:?}"
        );

        let ok_plan =
            plan_online_action(&action, &make_ctx(ConfigPlacement::Host), Some(&part_dev))
                .expect("Host config placement must allow partition-leaf replace target");
        assert_eq!(ok_plan.config_seqno, 2);
    }
}
