use std::path::Path;

use anyhow::{Context, Result, bail};
use ferraid_core::blockdev::BlockDev;
use ferraid_core::intent::{IntentError, IntentLog, IntentParams};
use ferraid_core::meta::Guid;

use crate::disk::device::{ReadWrite, open_exclusive_backing};
use crate::disk::fs_atomic::{
    EnsureFileResult, RegularFileSize, ensure_sized_regular_file, mon_group_gid,
};

/// The array-wide intent geometry bound to a specific parity member's GPT
/// `part_uuid`: one dirty-region bit per region of parity coverage.
pub fn intent_params(
    uuid: [u8; 16],
    parity_part_uuid: [u8; 16],
    region_size: u64,
    parity_cover: u64,
) -> IntentParams {
    IntentParams::new(
        uuid,
        parity_part_uuid,
        region_size,
        parity_cover.div_ceil(region_size).max(1),
    )
}

/// Like [`intent_params`], additionally binding `parity_epoch` into the intent
/// header (`MemberMeta.parity_epoch`) for stale-parity fencing.
pub fn intent_params_with_epoch(
    uuid: [u8; 16],
    parity_part_uuid: [u8; 16],
    region_size: u64,
    parity_cover: u64,
    parity_epoch: u64,
) -> IntentParams {
    intent_params(uuid, parity_part_uuid, region_size, parity_cover).with_epoch(parity_epoch)
}

/// Create a fresh intent log in `window` and durably mark EVERY region dirty.
/// Both steps flush before returning; `Ok` means the all-dirty state is durable.
pub async fn format_parity_intent<D: BlockDev>(
    window: D,
    iparams: &IntentParams,
) -> Result<IntentLog<D>, IntentError> {
    let log = IntentLog::create(window, iparams.clone()).await?;
    log.mark_dirty(0..iparams.region_count()).await?;
    Ok(log)
}

/// Create a fresh intent log in `window` pre-populated with an explicit set of
/// `dirty_regions` (and `clean_shutdown = dirty.is_empty()`) in a single flush.
/// Used when expanding an existing parity intent log's `region_count` so
/// previously clean regions remain clean while expanded tail regions are
/// immediately durable-dirty.
pub async fn format_parity_intent_with_dirty<D: BlockDev>(
    window: D,
    iparams: &IntentParams,
    dirty_regions: impl IntoIterator<Item = u64>,
) -> Result<IntentLog<D>, IntentError> {
    IntentLog::create_with_dirty_regions(window, iparams.clone(), dirty_regions).await
}

/// Ensure a daemon-owned host intent-log file exists with mode `0600` and is
/// at least `min_len` bytes long (without truncating an already-large-enough
/// existing file), creating ancestor directories with mode `0750`.
pub fn ensure_external_intent_file(path: &Path, min_len: u64) -> Result<EnsureFileResult> {
    ensure_sized_regular_file(
        path,
        RegularFileSize::AtLeast(min_len),
        0o600,
        0o750,
        mon_group_gid(),
        None,
        false,
    )
    .with_context(|| format!("ensure external intent file {}", path.display()))
}

/// Create/size a parity member's host intent file at `path` and durably
/// format + mark all regions dirty.
pub fn format_host_intent_file(path: &Path, iparams: &IntentParams) -> Result<()> {
    ensure_external_intent_file(path, iparams.device_len_required())?;
    let idev = open_exclusive_backing::<ReadWrite>(path)
        .with_context(|| format!("open host intent file {}", path.display()))?
        .into_file_dev()?;
    smol::block_on(format_parity_intent(idev, iparams))
        .with_context(|| format!("format host intent file {}", path.display()))?;
    Ok(())
}

/// Open one parity disk's intent log, validating the stored array UUID.
/// `Ok(None)` means the window holds no usable log — blank, damaged beyond
/// both header slots, or failing [`IntentParams::matches_expected`] (geometry
/// or `parity_epoch` mismatch).
pub async fn open_parity_intent<D: BlockDev>(
    window: D,
    uuid: [u8; 16],
    expected: Option<&IntentParams>,
) -> Result<Option<IntentLog<D>>> {
    match IntentLog::open(window).await {
        Ok(intent) => {
            if intent.params().array_uuid() != &uuid {
                bail!(
                    "intent log belongs to array {}, this array is {}",
                    Guid::from_bytes(*intent.params().array_uuid()),
                    Guid::from_bytes(uuid)
                );
            }
            if let Some(exp) = expected {
                let p = intent.params();
                if p.parity_part_uuid() != exp.parity_part_uuid() {
                    log::warn!(
                        "intent log parity_part_uuid ({}) disagrees with expected ({}); \
                         treating it as no valid log",
                        Guid::from_bytes(*p.parity_part_uuid()),
                        Guid::from_bytes(*exp.parity_part_uuid())
                    );
                }
                if p.parity_epoch() != exp.parity_epoch() {
                    log::warn!(
                        "intent log parity_epoch ({}) disagrees with config parity_epoch ({}); \
                         fencing stale parity log",
                        p.parity_epoch(),
                        exp.parity_epoch()
                    );
                }
                if !p.matches_expected(exp) {
                    if p.region_size() != exp.region_size()
                        || p.region_count() != exp.region_count()
                    {
                        log::warn!(
                            "intent log geometry ({} regions of {}) disagrees with the \
                             config ({} regions of {}); treating it as no valid log",
                            p.region_count(),
                            p.region_size(),
                            exp.region_count(),
                            exp.region_size()
                        );
                    }
                    return Ok(None);
                }
            }
            Ok(Some(intent))
        }
        Err(IntentError::NoValidHeader) => Ok(None),
        Err(e) => Err(anyhow::Error::new(e).context("open intent log")),
    }
}
