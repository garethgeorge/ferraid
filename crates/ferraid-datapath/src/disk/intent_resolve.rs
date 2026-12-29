//! Shared dedicated GPT intent-partition (`FERRAID_INTENT_TYPE_GUID`)
//! resolution and ownership verification.
//!
//! Used by both pool assembly ([`crate::disk::assemble`]) and live parity
//! replacement (`crate::coordinator::replace`) so GPT type verification,
//! `if is_block` kernel-partition checks, `OnDisk` vs `External` locality
//! classification, and `IntentHeader` `parity_part_uuid` ownership checks
//! exist in exactly one place.

use std::fs::File;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use ferraid_core::array::IntentLocation;
use ferraid_core::blockdev::AlignedBuf;
use ferraid_core::format::sealed::{PAGE_SIZE, is_all_zero};
pub(crate) use ferraid_core::intent::IntentHeaderSummary;
use ferraid_core::intent::decode_intent_header_page;
use ferraid_core::meta::{Guid, IntentPartUuid, PayloadPartUuid};

use crate::disk::device::{
    DEFAULT_PARTUUID_DIR, DeviceKey, KernelPartVerifyError, device_key_for, read_aligned_at,
    resolve_parent_dev_num, verified_kernel_partition,
};
use crate::disk::gpt::{
    FERRAID_INTENT_TYPE_GUID, FERRAID_INTENT_TYPE_GUID_BYTES, try_read_gpt_any_lbs,
};
use crate::disk::identity_bind::guid_eq;
use crate::disk::probe::{ProbedDisk, SliceOrigin};

/// Physical device identity of the parity member owning a dedicated intent
/// partition, used to classify [`IntentLocation::OnDisk`] vs
/// [`IntentLocation::External`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct ParityDiskAnchor {
    pub key: Option<DeviceKey>,
    pub dev_num: Option<(u32, u32)>,
    pub parent_dev_num: Option<(u32, u32)>,
}

impl ParityDiskAnchor {
    /// Classify whether a dedicated intent partition at `(intent_key,
    /// intent_parent_dev_num)` sits on the same physical disk as this parity
    /// member (`OnDisk`) or on a separate device (`External`).
    pub(crate) fn classify_location(
        &self,
        intent_key: DeviceKey,
        intent_parent_dev_num: Option<(u32, u32)>,
    ) -> IntentLocation {
        let same_disk = self.key == Some(intent_key)
            || (self.parent_dev_num.is_some() && self.parent_dev_num == intent_parent_dev_num)
            || (self.dev_num.is_some() && intent_parent_dev_num == self.dev_num);
        if same_disk {
            IntentLocation::OnDisk
        } else {
            IntentLocation::External
        }
    }
}

/// Located dedicated GPT intent partition (`FERRAID_INTENT_TYPE_GUID`) prior to
/// acquiring an exclusive handle.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ResolvedIntentTarget {
    pub key: DeviceKey,
    pub path: PathBuf,
    pub slice_off: u64,
    /// Explicit byte length for a virtual GPT slice (`Some`), or `None` when
    /// addressing an entire kernel partition leaf node `[0..len)`.
    pub slice_len: Option<u64>,
    pub location: IntentLocation,
    pub is_block: bool,
    pub dev_num: (u32, u32),
    pub parent_dev_num: Option<(u32, u32)>,
}

/// Result of resolving a dedicated intent partition for an already-held
/// replacement spare descriptor ([`resolve_on_held_spare_or_partuuid`]).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum SpareIntentResolution {
    /// Dedicated intent partition sits directly inside the spare's own GPT.
    SameSpareSlice { off: u64, len: u64 },
    /// Dedicated intent partition resolved via `/dev/disk/by-partuuid/<uuid>`.
    ExternalPath(ResolvedIntentTarget),
}

/// Resolve a dedicated intent partition via `/dev/disk/by-partuuid/<uuid>`,
/// preserving `if is_block` kernel partition-table GPT type verification and
/// classifying [`IntentLocation`].
pub(crate) fn resolve_by_partuuid_link(
    member_label: &str,
    intent_uuid: IntentPartUuid,
    owner: &ParityDiskAnchor,
) -> Result<Option<ResolvedIntentTarget>> {
    let by_pu_path = Path::new(DEFAULT_PARTUUID_DIR).join(intent_uuid.to_string());
    let Ok(canon) = std::fs::canonicalize(&by_pu_path) else {
        return Ok(None);
    };
    let Ok(md) = std::fs::metadata(&canon) else {
        return Ok(None);
    };
    let Some((key, dev_num, is_block)) = device_key_for(&md) else {
        return Ok(None);
    };
    let parent_dev_num = is_block
        .then(|| resolve_parent_dev_num(dev_num.0, dev_num.1))
        .flatten();
    if is_block {
        verified_kernel_partition(
            dev_num,
            Some(FERRAID_INTENT_TYPE_GUID),
            Some(intent_uuid.into()),
        )
        .map_err(|err| match err {
            KernelPartVerifyError::MissingParentGpt => anyhow::anyhow!(
                "parity member '{member_label}' intent partition {intent_uuid} ({}) could not be verified against its parent GPT partition table",
                canon.display()
            ),
            KernelPartVerifyError::TypeMismatch { expected, got } => anyhow::anyhow!(
                "parity member '{member_label}' intent partition {intent_uuid} ({}) has GPT type {got}, expected {expected}",
                canon.display()
            ),
            KernelPartVerifyError::PartUuidMismatch { expected, got } => anyhow::anyhow!(
                "parity member '{member_label}' intent partition {} has verified PARTUUID {got}, expected {expected}",
                canon.display()
            ),
        })?;
    }
    let location = owner.classify_location(key, parent_dev_num);
    Ok(Some(ResolvedIntentTarget {
        key,
        path: canon,
        slice_off: 0,
        slice_len: None,
        location,
        is_block,
        dev_num,
        parent_dev_num,
    }))
}

/// Resolve a parity member's dedicated intent partition from already-probed
/// disks first, falling back to `/dev/disk/by-partuuid/<uuid>`.
pub(crate) fn resolve_from_probed_disks(
    member_label: &str,
    intent_uuid: IntentPartUuid,
    owner: &ParityDiskAnchor,
    disks: &[ProbedDisk],
) -> Result<Option<ResolvedIntentTarget>> {
    let target_guid = intent_uuid.as_guid();
    for disk in disks {
        if let Some(slice) = disk
            .slices
            .iter()
            .find(|s| s.part_uuid == Some(target_guid))
        {
            if !slice
                .gpt_type_guid
                .as_deref()
                .is_some_and(|g| guid_eq(g, FERRAID_INTENT_TYPE_GUID))
            {
                bail!(
                    "parity member '{member_label}' intent partition UUID {intent_uuid} has GPT type {:?}, expected {FERRAID_INTENT_TYPE_GUID}",
                    slice.gpt_type_guid
                );
            }
            let slice_parent = match slice.origin {
                SliceOrigin::GptVirtual => Some(disk.dev_num),
                SliceOrigin::KernelPartitionLeaf => disk.parent_dev_num,
            };
            let location = owner.classify_location(disk.key, slice_parent);
            return Ok(Some(ResolvedIntentTarget {
                key: disk.key,
                path: slice.path.clone(),
                slice_off: slice.slice_off,
                slice_len: Some(slice.slice_len),
                location,
                is_block: disk.is_block,
                dev_num: disk.dev_num,
                parent_dev_num: disk.parent_dev_num,
            }));
        }
    }

    resolve_by_partuuid_link(member_label, intent_uuid, owner)
}

/// Resolve a dedicated intent partition on an already-opened spare descriptor
/// (`UringDev::try_clone_file()`) without re-opening the spare by path,
/// falling back to `/dev/disk/by-partuuid/<uuid>`.
pub(crate) fn resolve_on_held_spare_or_partuuid(
    member_label: &str,
    intent_uuid: IntentPartUuid,
    spare_file: &File,
    spare_len: u64,
    spare_lbs: u64,
) -> Result<Option<SpareIntentResolution>> {
    let spare_md = spare_file.metadata().ok();
    let spare_id = spare_md.as_ref().and_then(device_key_for);
    let spare_is_block = spare_id.is_some_and(|(_, _, is_blk)| is_blk);
    let spare_dev = spare_id.map(|x| x.1);
    let spare_parent = spare_is_block
        .then(|| spare_dev.and_then(|d| resolve_parent_dev_num(d.0, d.1)))
        .flatten();
    let owner = ParityDiskAnchor {
        key: spare_id.map(|x| x.0),
        dev_num: spare_dev,
        parent_dev_num: spare_parent,
    };

    if let Some(tbl) = try_read_gpt_any_lbs(spare_file, spare_len, spare_lbs, spare_is_block)
        && let Some(part) = tbl.find_by_part_uuid(intent_uuid)
    {
        if part.type_guid != FERRAID_INTENT_TYPE_GUID_BYTES {
            bail!(
                "parity member '{member_label}' intent partition {intent_uuid} on spare has GPT type {}, expected {FERRAID_INTENT_TYPE_GUID}",
                part.type_guid_str()
            );
        }
        let off = part.start_bytes(tbl.logical_bs);
        let len = part.len_bytes(tbl.logical_bs);
        if off.checked_add(len).is_some_and(|e| e <= spare_len) {
            return Ok(Some(SpareIntentResolution::SameSpareSlice { off, len }));
        }
    }

    Ok(resolve_by_partuuid_link(member_label, intent_uuid, &owner)?
        .map(SpareIntentResolution::ExternalPath))
}

/// Outcome of inspecting A/B intent header slots in `[base, base + len)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum IntentHeaderProbe {
    /// Every inspected header page read cleanly and contained all-zero bytes
    /// (blank / unformatted intent window).
    Blank,
    /// At least one valid v2 `IntentHeader` was decoded (highest epoch).
    Valid(IntentHeaderSummary),
    /// All inspected header pages read cleanly with no valid v2
    /// `IntentHeader`, and at least one checked page contained non-zero
    /// bytes (corrupt, torn, wrong role, or unsupported `format_version`).
    CorruptOrUnsupported,
}

/// Inspect A/B header slots in `[base, base + len)` on `file`, distinguishing
/// blank all-zero pages from valid v2 `IntentHeader`s, non-zero
/// corrupt/unsupported pages, and backing read errors.
///
/// Fails closed if `len < PAGE_SIZE` so zero-page windows never report
/// [`IntentHeaderProbe::Blank`].
pub(crate) fn read_best_intent_header(
    file: &File,
    logical_bs: u64,
    base: u64,
    len: u64,
) -> Result<IntentHeaderProbe> {
    if len < PAGE_SIZE as u64 {
        bail!("intent header window too small ({len} bytes < {PAGE_SIZE} bytes)");
    }
    let slots = if len >= (PAGE_SIZE * 2) as u64 {
        2u64
    } else {
        1u64
    };
    let mut page_buf = AlignedBuf::new(PAGE_SIZE);
    let mut best: Option<IntentHeaderSummary> = None;
    let mut saw_nonzero = false;

    for slot in 0..slots {
        let off = base
            .checked_add(slot * PAGE_SIZE as u64)
            .ok_or_else(|| anyhow::anyhow!("intent header offset overflow @ {base} slot {slot}"))?;
        read_aligned_at(file, logical_bs, off, page_buf.as_mut_slice())
            .with_context(|| format!("read intent header slot {slot} @ {off}"))?;
        if !is_all_zero(page_buf.as_slice()) {
            saw_nonzero = true;
        }
        if let Some(summary) = decode_intent_header_page(page_buf.as_slice(), Some(len))
            && best.is_none_or(|b| summary.epoch > b.epoch)
        {
            best = Some(summary);
        }
    }

    Ok(match best {
        Some(summary) => IntentHeaderProbe::Valid(summary),
        None if saw_nonzero => IntentHeaderProbe::CorruptOrUnsupported,
        None => IntentHeaderProbe::Blank,
    })
}

/// Inspect A/B header slots in `[base, base + len)` on `file` and verify that:
/// - both A/B header slots fit (`len >= 2 * PAGE_SIZE`); shorter windows fail
///   closed with `Err(...)`,
/// - a cleanly read all-zero window returns `Ok(())` so callers may initialize
///   it all-dirty,
/// - a valid sealed v2 `IntentHeader` matches `expected_array_guid` and
///   `expected_parity_part_uuid`,
/// - non-zero corrupt/unsupported header pages and backing read errors fail
///   closed with `Err(...)`.
pub(crate) fn verify_intent_header_owner(
    file: &File,
    logical_bs: u64,
    base: u64,
    len: u64,
    expected_array_guid: Guid,
    expected_parity_part_uuid: PayloadPartUuid,
    member_label: &str,
) -> Result<()> {
    let min_ab_len = (PAGE_SIZE * 2) as u64;
    if len < min_ab_len {
        bail!(
            "dedicated intent partition for parity member '{member_label}' is too small ({len} bytes < {min_ab_len} bytes for A/B header slots)"
        );
    }
    match read_best_intent_header(file, logical_bs, base, len)? {
        IntentHeaderProbe::Blank => Ok(()),
        IntentHeaderProbe::Valid(best) => {
            if best.array_guid != expected_array_guid {
                bail!(
                    "dedicated intent partition for parity member '{member_label}' belongs to array {}, expected {expected_array_guid}",
                    best.array_guid
                );
            }
            if best.parity_part_uuid != expected_parity_part_uuid.as_guid() {
                bail!(
                    "dedicated intent partition for parity member '{member_label}' ({expected_parity_part_uuid}) is owned by parity member {}",
                    best.parity_part_uuid
                );
            }
            Ok(())
        }
        IntentHeaderProbe::CorruptOrUnsupported => {
            bail!(
                "dedicated intent partition for parity member '{member_label}' contains non-zero corrupt or unsupported header bytes; refusing to treat as blank"
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::disk::member_format::{format_parity_intent, intent_params_with_epoch};
    use crate::test_support::temp_disk;
    use ferraid_core::file_dev::FileDev;

    #[test]
    fn parity_disk_anchor_classifies_on_disk_vs_external() {
        let whole_disk = ParityDiskAnchor {
            key: Some(DeviceKey::Block(8, 0)),
            dev_num: Some((8, 0)),
            parent_dev_num: None,
        };
        assert_eq!(
            whole_disk.classify_location(DeviceKey::Block(8, 0), Some((8, 0))),
            IntentLocation::OnDisk
        );
        assert_eq!(
            whole_disk.classify_location(DeviceKey::Block(8, 3), Some((8, 0))),
            IntentLocation::OnDisk
        );
        assert_eq!(
            whole_disk.classify_location(DeviceKey::Block(259, 1), Some((259, 0))),
            IntentLocation::External
        );

        let part_leaf = ParityDiskAnchor {
            key: Some(DeviceKey::Block(8, 1)),
            dev_num: Some((8, 1)),
            parent_dev_num: Some((8, 0)),
        };
        assert_eq!(
            part_leaf.classify_location(DeviceKey::Block(8, 3), Some((8, 0))),
            IntentLocation::OnDisk
        );
        assert_eq!(
            part_leaf.classify_location(DeviceKey::Block(8, 17), Some((8, 16))),
            IntentLocation::External
        );
    }

    #[test]
    fn verify_intent_header_owner_checks_array_and_parity_part_uuid() {
        let array_guid = Guid([0x11; 16]);
        let other_array = Guid([0x22; 16]);
        let parity_pu = PayloadPartUuid::from_bytes([0xA1; 16]).unwrap();
        let other_parity_pu = PayloadPartUuid::from_bytes([0xB2; 16]).unwrap();

        let iparams = intent_params_with_epoch(
            *array_guid.as_bytes(),
            *parity_pu.as_bytes(),
            16384,
            64 * 16384,
            0,
        );
        let disk = temp_disk(iparams.device_len_required());

        // Blank window is accepted so fresh/unformatted intent partitions can initialize.
        verify_intent_header_owner(
            disk.as_file(),
            512,
            0,
            iparams.device_len_required(),
            array_guid,
            parity_pu,
            "parity-0",
        )
        .unwrap();

        // Format for `array_guid` + `parity_pu`.
        let fdev = FileDev::open(disk.path(), true).unwrap();
        smol::block_on(format_parity_intent(fdev, &iparams)).unwrap();

        // Matching owner passes.
        verify_intent_header_owner(
            disk.as_file(),
            512,
            0,
            iparams.device_len_required(),
            array_guid,
            parity_pu,
            "parity-0",
        )
        .unwrap();

        // Wrong parity_part_uuid fails.
        let err = verify_intent_header_owner(
            disk.as_file(),
            512,
            0,
            iparams.device_len_required(),
            array_guid,
            other_parity_pu,
            "parity-1",
        )
        .unwrap_err();
        assert!(
            format!("{err:#}").contains("is owned by parity member"),
            "unexpected error: {err:#}"
        );

        // Wrong array_guid fails.
        let err_arr = verify_intent_header_owner(
            disk.as_file(),
            512,
            0,
            iparams.device_len_required(),
            other_array,
            parity_pu,
            "parity-0",
        )
        .unwrap_err();
        assert!(
            format!("{err_arr:#}").contains("belongs to array"),
            "unexpected error: {err_arr:#}"
        );
    }

    #[test]
    fn verify_intent_header_owner_rejects_corrupt_future_version_and_io_errors() {
        use std::fs::OpenOptions;
        use std::os::unix::fs::FileExt;

        let array_guid = Guid([0x33; 16]);
        let parity_pu = PayloadPartUuid::from_bytes([0xC3; 16]).unwrap();
        let iparams = intent_params_with_epoch(
            *array_guid.as_bytes(),
            *parity_pu.as_bytes(),
            16384,
            64 * 16384,
            0,
        );
        let len = iparams.device_len_required();

        // 1. Garbage non-zero bytes in slot 0 (and slot 1 only) -> CorruptOrUnsupported.
        for &slot_off in &[0u64, PAGE_SIZE as u64] {
            let disk = temp_disk(len);
            disk.as_file()
                .write_all_at(&[0xDE, 0xAD, 0xBE, 0xEF], slot_off)
                .unwrap();
            assert_eq!(
                read_best_intent_header(disk.as_file(), 512, 0, len).unwrap(),
                IntentHeaderProbe::CorruptOrUnsupported
            );
            let err = verify_intent_header_owner(
                disk.as_file(),
                512,
                0,
                len,
                array_guid,
                parity_pu,
                "parity-0",
            )
            .unwrap_err();
            assert!(
                format!("{err:#}").contains("corrupt or unsupported"),
                "unexpected error: {err:#}"
            );
        }

        // 2. Sealed IntentHeader with future `FORMAT_VERSION + 1` -> CorruptOrUnsupported.
        {
            use ferraid_core::format::sealed::FORMAT_VERSION;
            use ferraid_core::intent::encode_intent_header_page;

            let disk = temp_disk(len);
            let mut sealed = encode_intent_header_page(&iparams, 1, false).unwrap();
            sealed[8..10].copy_from_slice(&(FORMAT_VERSION + 1).to_le_bytes());
            disk.as_file().write_all_at(&sealed, 0).unwrap();
            assert_eq!(
                read_best_intent_header(disk.as_file(), 512, 0, len).unwrap(),
                IntentHeaderProbe::CorruptOrUnsupported
            );
            let err = verify_intent_header_owner(
                disk.as_file(),
                512,
                0,
                len,
                array_guid,
                parity_pu,
                "parity-0",
            )
            .unwrap_err();
            assert!(
                format!("{err:#}").contains("corrupt or unsupported"),
                "unexpected error: {err:#}"
            );
        }

        // 3. Torn slot 1 alongside a valid slot 0 still resolves as Valid(slot 0).
        {
            use ferraid_core::intent::encode_intent_header_page;

            let disk = temp_disk(len);
            let sealed = encode_intent_header_page(&iparams, 7, false).unwrap();
            disk.as_file().write_all_at(&sealed, 0).unwrap();
            disk.as_file()
                .write_all_at(&[0xFF; 64], PAGE_SIZE as u64)
                .unwrap();
            assert_eq!(
                read_best_intent_header(disk.as_file(), 512, 0, len).unwrap(),
                IntentHeaderProbe::Valid(IntentHeaderSummary {
                    epoch: 7,
                    array_guid,
                    parity_part_uuid: parity_pu.as_guid(),
                })
            );
            verify_intent_header_owner(
                disk.as_file(),
                512,
                0,
                len,
                array_guid,
                parity_pu,
                "parity-0",
            )
            .unwrap();
        }

        // 4. Unreadable backing (`O_WRONLY` fd -> EBADF on pread) propagates I/O error.
        {
            let disk = temp_disk(len);
            let wronly = OpenOptions::new().write(true).open(disk.path()).unwrap();
            let probe_err = read_best_intent_header(&wronly, 512, 0, len).unwrap_err();
            assert!(
                probe_err.downcast_ref::<std::io::Error>().is_some(),
                "expected io::Error in chain: {probe_err:#}"
            );
            assert!(
                verify_intent_header_owner(
                    &wronly,
                    512,
                    0,
                    len,
                    array_guid,
                    parity_pu,
                    "parity-0",
                )
                .is_err()
            );
        }

        // 5. Truncated backing (slot 1 read hits UnexpectedEof even when slot 0 is blank/valid)
        //    propagates error instead of masking slot 1.
        {
            use ferraid_core::intent::encode_intent_header_page;

            let disk = temp_disk(PAGE_SIZE as u64);
            let sealed = encode_intent_header_page(&iparams, 1, false).unwrap();
            disk.as_file().write_all_at(&sealed, 0).unwrap();
            assert!(read_best_intent_header(disk.as_file(), 512, 0, len).is_err());
            assert!(
                verify_intent_header_owner(
                    disk.as_file(),
                    512,
                    0,
                    len,
                    array_guid,
                    parity_pu,
                    "parity-0",
                )
                .is_err()
            );
        }

        // 6. Short/single-slot windows (`len = 0`, `len = 512` with non-zero bytes, and
        //    `len = PAGE_SIZE` both blank and with a valid slot 0) fail closed.
        {
            use ferraid_core::intent::encode_intent_header_page;

            let short = temp_disk(len);
            short.as_file().write_all_at(&[0xAA; 512], 0).unwrap();
            for &short_len in &[0u64, 512u64] {
                assert!(
                    read_best_intent_header(short.as_file(), 512, 0, short_len).is_err(),
                    "read_best_intent_header must fail closed for len={short_len}"
                );
                assert!(
                    verify_intent_header_owner(
                        short.as_file(),
                        512,
                        0,
                        short_len,
                        array_guid,
                        parity_pu,
                        "parity-0",
                    )
                    .is_err(),
                    "verify_intent_header_owner must fail closed for len={short_len}"
                );
            }

            let blank_one_page = temp_disk(PAGE_SIZE as u64);
            assert!(
                verify_intent_header_owner(
                    blank_one_page.as_file(),
                    512,
                    0,
                    PAGE_SIZE as u64,
                    array_guid,
                    parity_pu,
                    "parity-0",
                )
                .is_err(),
                "verify_intent_header_owner must fail closed on single-slot blank window"
            );

            let valid_one_page = temp_disk(PAGE_SIZE as u64);
            let sealed = encode_intent_header_page(&iparams, 1, false).unwrap();
            valid_one_page.as_file().write_all_at(&sealed, 0).unwrap();
            // `iparams.device_len_required()` exceeds the 1-page window, so `dev_len`
            // validation rejects the oversized header as `CorruptOrUnsupported`
            // (matching `IntentLog::open`).
            assert_eq!(
                read_best_intent_header(valid_one_page.as_file(), 512, 0, PAGE_SIZE as u64)
                    .unwrap(),
                IntentHeaderProbe::CorruptOrUnsupported
            );
            assert!(
                verify_intent_header_owner(
                    valid_one_page.as_file(),
                    512,
                    0,
                    PAGE_SIZE as u64,
                    array_guid,
                    parity_pu,
                    "parity-0",
                )
                .is_err(),
                "verify_intent_header_owner must fail closed on single-slot valid window"
            );
        }
    }

    #[test]
    fn read_best_intent_header_rejects_oversized_geometry_and_falls_back_to_lower_epoch() {
        use ferraid_core::intent::encode_intent_header_page;
        use std::os::unix::fs::FileExt;

        let array_a = Guid([0x11; 16]);
        let parity_a = PayloadPartUuid::from_bytes([0xA1; 16]).unwrap();
        let array_b = Guid([0x22; 16]);
        let parity_b = PayloadPartUuid::from_bytes([0xB2; 16]).unwrap();

        // Slot 0 fits within `len` (1 bitmap page pair -> 16 KiB required).
        let fitting_params = intent_params_with_epoch(
            *array_a.as_bytes(),
            *parity_a.as_bytes(),
            16384,
            64 * 16384,
            0,
        );
        let len = fitting_params.device_len_required();
        // Slot 1 has a HIGHER epoch (9 > 2), matching the expected owner `array_b`/`parity_b`,
        // but claims a `region_count` requiring > `len` bytes (2+ bitmap page pairs -> 24 KiB).
        let oversized_params = intent_params_with_epoch(
            *array_b.as_bytes(),
            *parity_b.as_bytes(),
            16384,
            (ferraid_core::intent::REGIONS_PER_PAGE + 1) * 16384,
            0,
        );
        assert!(oversized_params.device_len_required() > len);

        let disk = temp_disk(len);
        let slot0 = encode_intent_header_page(&fitting_params, 2, false).unwrap();
        let slot1 = encode_intent_header_page(&oversized_params, 9, false).unwrap();
        disk.as_file().write_all_at(&slot0, 0).unwrap();
        disk.as_file()
            .write_all_at(&slot1, PAGE_SIZE as u64)
            .unwrap();

        // Matching `IntentLog::open`, Slot 1's oversized geometry is rejected and
        // Slot 0 (`epoch = 2`, `array_a` / `parity_a`) wins.
        assert_eq!(
            read_best_intent_header(disk.as_file(), 512, 0, len).unwrap(),
            IntentHeaderProbe::Valid(IntentHeaderSummary {
                epoch: 2,
                array_guid: array_a,
                parity_part_uuid: parity_a.as_guid(),
            })
        );
        // Therefore `verify_intent_header_owner` accepts `array_a`/`parity_a`
        // and rejects `array_b`/`parity_b` (no spoofing via an oversized higher-epoch slot).
        verify_intent_header_owner(disk.as_file(), 512, 0, len, array_a, parity_a, "parity-0")
            .unwrap();
        assert!(
            verify_intent_header_owner(disk.as_file(), 512, 0, len, array_b, parity_b, "parity-0")
                .is_err()
        );
    }

    #[test]
    fn resolve_from_probed_disks_and_held_spare_cover_locality_type_and_bounds() {
        use crate::disk::gpt::{
            FERRAID_INTENT_TYPE_GUID_BYTES, FERRAID_PARITY_TYPE_GUID_BYTES, GptPartition,
            generate_gpt_uuid, write_gpt_layout,
        };
        use crate::disk::probe::ProbedSlice;

        let intent_uuid_bytes = [0x51u8; 16];
        let intent_uuid = IntentPartUuid::from_bytes(intent_uuid_bytes).unwrap();
        let owner_key = DeviceKey::Block(8, 0);
        let other_key = DeviceKey::Block(8, 16);
        let owner = ParityDiskAnchor {
            key: Some(owner_key),
            dev_num: Some((8, 0)),
            parent_dev_num: None,
        };

        let make_probed = |key: DeviceKey,
                           dev_num: (u32, u32),
                           origin: SliceOrigin,
                           parent: Option<(u32, u32)>,
                           gpt_type: &str| {
            ProbedDisk {
                key,
                path: PathBuf::from("/dev/fake"),
                dev_num,
                parent_dev_num: parent,
                dev_len_bytes: 16 << 20,
                logical_bs: 512,
                is_block: true,
                is_partition: origin == SliceOrigin::KernelPartitionLeaf,
                has_holders: false,
                disk_guid: None,
                slices: vec![ProbedSlice {
                    origin,
                    path: PathBuf::from("/dev/fake"),
                    slice_off: 4096,
                    slice_len: 1 << 20,
                    part_uuid: Some(intent_uuid.as_guid()),
                    gpt_type_guid: Some(gpt_type.to_string()),
                    disk_guid: None,
                }],
                config_slices: Vec::new(),
            }
        };

        // Virtual GPT slice on the parity disk itself -> OnDisk.
        let on_disk = resolve_from_probed_disks(
            "parity-0",
            intent_uuid,
            &owner,
            &[make_probed(
                owner_key,
                (8, 0),
                SliceOrigin::GptVirtual,
                None,
                FERRAID_INTENT_TYPE_GUID,
            )],
        )
        .unwrap()
        .expect("should resolve OnDisk");
        assert_eq!(on_disk.location, IntentLocation::OnDisk);
        assert_eq!(on_disk.slice_off, 4096);
        assert_eq!(on_disk.slice_len, Some(1 << 20));

        // Different disk -> External.
        let ext = resolve_from_probed_disks(
            "parity-0",
            intent_uuid,
            &owner,
            &[make_probed(
                other_key,
                (8, 16),
                SliceOrigin::GptVirtual,
                None,
                FERRAID_INTENT_TYPE_GUID,
            )],
        )
        .unwrap()
        .expect("should resolve External");
        assert_eq!(ext.location, IntentLocation::External);

        // Wrong GPT type -> error naming expected intent type GUID.
        let err = resolve_from_probed_disks(
            "parity-0",
            intent_uuid,
            &owner,
            &[make_probed(
                owner_key,
                (8, 0),
                SliceOrigin::GptVirtual,
                None,
                crate::disk::gpt::FERRAID_META_TYPE_GUID,
            )],
        )
        .unwrap_err();
        assert!(
            format!("{err:#}").contains(FERRAID_INTENT_TYPE_GUID),
            "unexpected error: {err:#}"
        );

        // resolve_on_held_spare_or_partuuid: SameSpareSlice, wrong type, oversized fallback.
        let dev_len = 8u64 << 20;
        let lbs = 512u64;
        let spare = temp_disk(dev_len);
        let good_part = GptPartition {
            part_num: 1,
            type_guid: FERRAID_INTENT_TYPE_GUID_BYTES,
            part_uuid: *intent_uuid.as_bytes(),
            first_lba: (1 << 20) / lbs,
            last_lba: (2 << 20) / lbs - 1,
            attributes: 0,
            name: "ferraid-intent".into(),
        };
        write_gpt_layout(
            spare.as_file(),
            dev_len,
            lbs,
            generate_gpt_uuid().unwrap(),
            std::slice::from_ref(&good_part),
        )
        .unwrap();
        let found = resolve_on_held_spare_or_partuuid(
            "parity-0",
            intent_uuid,
            spare.as_file(),
            dev_len,
            lbs,
        )
        .unwrap()
        .expect("should find SameSpareSlice");
        assert_eq!(
            found,
            SpareIntentResolution::SameSpareSlice {
                off: 1 << 20,
                len: 1 << 20,
            }
        );

        // Oversized slice (spare_len smaller than partition end) falls back to Ok(None)
        // when no /dev/disk/by-partuuid link exists.
        assert_eq!(
            resolve_on_held_spare_or_partuuid(
                "parity-0",
                intent_uuid,
                spare.as_file(),
                (1 << 20) + 4096,
                lbs,
            )
            .unwrap(),
            None
        );

        // Wrong GPT type on held spare fails loudly.
        let wrong_part = GptPartition {
            type_guid: FERRAID_PARITY_TYPE_GUID_BYTES,
            ..good_part
        };
        write_gpt_layout(
            spare.as_file(),
            dev_len,
            lbs,
            generate_gpt_uuid().unwrap(),
            &[wrong_part],
        )
        .unwrap();
        let wrong_err = resolve_on_held_spare_or_partuuid(
            "parity-0",
            intent_uuid,
            spare.as_file(),
            dev_len,
            lbs,
        )
        .unwrap_err();
        assert!(
            format!("{wrong_err:#}").contains(FERRAID_INTENT_TYPE_GUID),
            "unexpected error: {wrong_err:#}"
        );
    }
}
