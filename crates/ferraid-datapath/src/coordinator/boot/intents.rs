//! Boot-time and replacement parity write-intent log opening and formatting.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{Context, Result};
use ferraid_core::array::IntentLocation;
use ferraid_core::intent::{IntentLog, IntentParams};
use ferraid_core::meta::{ArrayMeta, MemberState};
use ferraid_proto::telemetry::IoClass;

use super::super::Dev;
use super::BootDriver;
use crate::disk::assemble::MemberDisk;
use crate::disk::device::AccessMode;
use crate::disk::host_config::pool_intent_path;
use crate::disk::member_format::{
    ensure_external_intent_file, format_parity_intent, intent_params_with_epoch, open_parity_intent,
};
use crate::io::metered_dev::{AtomicDiskTelemetry, MeteredUringDev};
use crate::io::uring_dev::UringDev;

pub(super) struct OpenedIntents {
    pub(super) intents: Vec<Option<IntentLog<Dev>>>,
    pub(super) locations: Vec<Option<IntentLocation>>,
    pub(super) read_only_was_clean: bool,
}

/// Policy controlling how [`open_or_format_intent_dev`] handles missing or
/// mismatched parity intent logs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::coordinator) enum IntentOpenMode {
    /// Strictly read-only: open an existing matching log or return `Ok(None)`
    /// with zero writes.
    ReadOnly,
    /// Open an existing matching log if present, otherwise format a fresh
    /// all-dirty log at `expected`.
    OpenOrFormat,
    /// Always format a fresh all-dirty log at `expected` (skipping open).
    FormatFresh,
}

/// Open and/or format a metered parity [`IntentLog`] over an already-sliced
/// `UringDev` window according to `mode`, shared by boot intent opening and
/// online parity replacement.
pub(in crate::coordinator) async fn open_or_format_intent_dev(
    dev: UringDev,
    telem: Arc<AtomicDiskTelemetry>,
    uuid: [u8; 16],
    expected: &IntentParams,
    label: &str,
    mode: IntentOpenMode,
) -> Result<Option<IntentLog<Dev>>> {
    let mk_dev =
        || MeteredUringDev::with_telemetry(dev.clone(), Arc::clone(&telem), IoClass::Intent);
    if matches!(
        mode,
        IntentOpenMode::ReadOnly | IntentOpenMode::OpenOrFormat
    ) {
        if let Some(log) = open_parity_intent(mk_dev(), uuid, Some(expected))
            .await
            .with_context(|| format!("open {label}"))?
        {
            return Ok(Some(log));
        }
        if mode == IntentOpenMode::ReadOnly {
            log::warn!(
                "intent log ({label}): missing/stale (expected parity_epoch={}) on read-only \
                 boot; holding parity failed without modifying backing",
                expected.parity_epoch()
            );
            return Ok(None);
        }
        log::warn!(
            "intent log ({label}): recreating all-dirty at parity_epoch={}",
            expected.parity_epoch()
        );
    }
    let log = format_parity_intent(mk_dev(), expected)
        .await
        .with_context(|| format!("format {label}"))?;
    Ok(Some(log))
}

pub(super) fn open_boot_parity_intents(
    driver: &mut BootDriver<'_>,
    parity: &[MemberDisk<UringDev>],
    intent_log_dir: &Path,
    parity_telems: &[Arc<AtomicDiskTelemetry>],
    meta: &ArrayMeta,
    parity_cover: u64,
    read_only: bool,
) -> Result<OpenedIntents> {
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum ParitySkipReason {
        AbsentSlot,
        ConfigFailed,
        DedicatedIntentPartitionMissing,
    }
    impl ParitySkipReason {
        const fn as_str(self) -> &'static str {
            match self {
                Self::AbsentSlot => "absent slot",
                Self::ConfigFailed => "config failed",
                Self::DedicatedIntentPartitionMissing => "dedicated intent partition missing",
            }
        }
    }
    enum ParityIntentTarget {
        Partition {
            dev: UringDev,
            location: IntentLocation,
        },
        HostFile {
            path: PathBuf,
        },
    }
    struct ParityIntentPlan {
        name: String,
        expected: IntentParams,
        telem: Arc<AtomicDiskTelemetry>,
        target: Option<ParityIntentTarget>,
        skip_reason: Option<ParitySkipReason>,
        is_ok_parity: bool,
    }

    let array_guid = meta.array_guid.as_guid();
    let uuid = *array_guid.as_bytes();
    let array_guid_hex = array_guid.to_hex();
    let mut plans: Vec<ParityIntentPlan> = Vec::with_capacity(parity.len());
    for (j, md) in parity.iter().enumerate() {
        let telem = Arc::clone(&parity_telems[j]);
        let label = md.member.label();
        let is_ok_parity = md.member.state == MemberState::Ok;
        let expected = intent_params_with_epoch(
            uuid,
            *md.member.part_uuid.as_bytes(),
            meta.region_size,
            parity_cover,
            md.member.parity_epoch(),
        );
        if md.member.state == MemberState::Failed || md.dev.is_none() {
            plans.push(ParityIntentPlan {
                name: label,
                expected,
                telem,
                target: None,
                skip_reason: Some(if md.dev.is_none() {
                    ParitySkipReason::AbsentSlot
                } else {
                    ParitySkipReason::ConfigFailed
                }),
                is_ok_parity,
            });
            continue;
        }
        let target = if md.member.intent_part_uuid().is_some() {
            md.intent_part
                .as_ref()
                .map(|(dev, loc)| ParityIntentTarget::Partition {
                    dev: dev.clone(),
                    location: *loc,
                })
        } else {
            Some(ParityIntentTarget::HostFile {
                path: pool_intent_path(
                    intent_log_dir,
                    &array_guid_hex,
                    &md.member.part_uuid.to_hex(),
                ),
            })
        };
        let skip_reason = target
            .is_none()
            .then_some(ParitySkipReason::DedicatedIntentPartitionMissing);
        plans.push(ParityIntentPlan {
            name: label,
            expected,
            telem,
            target,
            skip_reason,
            is_ok_parity,
        });
    }

    let reactor_for_intents = driver.reactor.clone();
    driver.drive(async move {
        let mut intents = Vec::with_capacity(plans.len());
        let mut locations = Vec::with_capacity(plans.len());
        let mut ro_clean = true;
        for plan in plans {
            let Some(target) = plan.target else {
                let reason = plan.skip_reason.map_or("skipped", ParitySkipReason::as_str);
                log::warn!(
                    "holding parity member {} inactive ({reason}) — skipping intent-log IO",
                    plan.name
                );
                if plan.is_ok_parity
                    && plan.skip_reason == Some(ParitySkipReason::DedicatedIntentPartitionMissing)
                {
                    ro_clean = false;
                }
                intents.push(None);
                locations.push(None);
                continue;
            };
            let (intent_dev, loc) = match target {
                ParityIntentTarget::Partition { dev, location } => (dev, location),
                ParityIntentTarget::HostFile { path } => {
                    let req_len = plan.expected.device_len_required();
                    if read_only {
                        let existing_ok = std::fs::metadata(&path)
                            .ok()
                            .is_some_and(|m| m.is_file() && m.len() >= req_len);
                        if !existing_ok {
                            log::warn!(
                                "read-only boot: host intent file {} for {} missing or too small; \
                                 holding parity failed without creating file",
                                path.display(),
                                plan.name
                            );
                            if plan.is_ok_parity {
                                ro_clean = false;
                            }
                            intents.push(None);
                            locations.push(Some(IntentLocation::External));
                            continue;
                        }
                    } else {
                        ensure_external_intent_file(&path, req_len)?;
                    }
                    let idev = UringDev::open_exclusive(
                        &path,
                        if read_only {
                            AccessMode::ReadOnly
                        } else {
                            AccessMode::ReadWrite
                        },
                        reactor_for_intents.clone(),
                    )
                    .with_context(|| format!("open host intent file {}", path.display()))?;
                    (idev, IntentLocation::External)
                }
            };
            let mode = if read_only {
                IntentOpenMode::ReadOnly
            } else {
                IntentOpenMode::OpenOrFormat
            };
            let log = open_or_format_intent_dev(
                intent_dev,
                plan.telem,
                uuid,
                &plan.expected,
                &plan.name,
                mode,
            )
            .await?;
            if plan.is_ok_parity
                && log
                    .as_ref()
                    .is_none_or(|l| !l.was_clean_shutdown() || !l.dirty_regions().is_empty())
            {
                ro_clean = false;
            }
            intents.push(log);
            locations.push(Some(loc));
        }
        Ok::<_, anyhow::Error>(OpenedIntents {
            intents,
            locations,
            read_only_was_clean: ro_clean,
        })
    })?
}
