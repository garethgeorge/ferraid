//! Shared same-disk dedicated GPT intent-partition (`FERRAID_INTENT_TYPE_GUID`)
//! resolution and ownership verification.
//!
//! Used by both pool assembly ([`crate::disk::assemble`]) and live parity
//! replacement (`crate::coordinator::replace`) so same-disk GPT lookup, GPT
//! type verification, and `IntentHeaderPage::parity_part_uuid` ownership checks
//! exist in exactly one place. Cross-disk external GPT intent partitions are
//! forbidden: a parity member's dedicated intent partition must reside on that
//! exact parity member's physical disk.

use std::fs::File;

use anyhow::{Context, Result, bail};
use ferraid_core::blockdev::AlignedBuf;
use ferraid_core::format::sealed::{PAGE_SIZE, is_all_zero};
use ferraid_core::intent::decode_intent_header_page;
use ferraid_core::meta::{Guid, IntentPartUuid, PayloadPartUuid};

use crate::disk::device::read_aligned_at;
use crate::disk::gpt::FERRAID_INTENT_TYPE_GUID;
use crate::disk::identity_bind::guid_eq;
use crate::disk::probe::ProbedDisk;

/// Byte slice of a dedicated GPT intent partition (`FERRAID_INTENT_TYPE_GUID`)
/// residing directly on the owning parity member's physical disk.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct SameDiskIntentSlice {
    pub off: u64,
    pub len: u64,
}

/// Resolve a parity member's dedicated intent partition strictly from that
/// exact parity member's probed GPT slices (never hunting across other disks
/// or `/dev/disk/by-partuuid`).
///
/// Returns `Ok(None)` when `intent_uuid` does not exist on `parity_disk`
/// (callers for active parity members convert `None` into a hard diagnostic
/// error). Returns `Err` if `intent_uuid` exists on `parity_disk` with a
/// non-`FERRAID_INTENT_TYPE_GUID` GPT partition type.
pub(crate) fn resolve_same_disk_intent_slice(
    member_label: &str,
    intent_uuid: IntentPartUuid,
    parity_disk: &ProbedDisk,
) -> Result<Option<SameDiskIntentSlice>> {
    let target_guid = intent_uuid.as_guid();
    let Some(slice) = parity_disk
        .slices
        .iter()
        .find(|s| s.part_uuid == Some(target_guid))
    else {
        return Ok(None);
    };
    if !slice
        .gpt_type_guid
        .as_deref()
        .is_some_and(|g| guid_eq(g, FERRAID_INTENT_TYPE_GUID))
    {
        bail!(
            "parity member '{member_label}' intent partition UUID {intent_uuid} on {} has GPT type {:?}, expected {FERRAID_INTENT_TYPE_GUID}",
            parity_disk.path.display(),
            slice.gpt_type_guid
        );
    }
    Ok(Some(SameDiskIntentSlice {
        off: slice.slice_off,
        len: slice.slice_len,
    }))
}

/// Validated fields from the highest-epoch sealed v2 intent header in an
/// A/B header slot window.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct IntentHeaderSummary {
    pub epoch: u64,
    pub array_guid: Guid,
    pub parity_part_uuid: Guid,
}

/// Outcome of inspecting A/B intent header slots in `[base, base + len)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum IntentHeaderProbe {
    /// Every inspected header page read cleanly and contained all-zero bytes
    /// (blank / unformatted intent window).
    Blank,
    /// At least one valid v2 intent header was decoded (highest epoch).
    Valid(IntentHeaderSummary),
    /// All inspected header pages read cleanly with no valid v2 intent header,
    /// and at least one checked page contained non-zero bytes (corrupt, torn,
    /// wrong role, or unsupported format version).
    CorruptOrUnsupported,
}

/// Inspect A/B header slots in `[base, base + len)` on `file`, distinguishing
/// blank all-zero pages from valid v2 intent headers, non-zero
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
        if let Some(hdr) = decode_intent_header_page(page_buf.as_slice(), len)
            && best.is_none_or(|b| hdr.epoch > b.epoch)
        {
            best = Some(IntentHeaderSummary {
                epoch: hdr.epoch,
                array_guid: Guid::from_bytes(*hdr.params.array_uuid()),
                parity_part_uuid: Guid::from_bytes(*hdr.params.parity_part_uuid()),
            });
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
/// - a valid sealed v2 [`IntentHeaderPage`] matches `expected_array_guid` and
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

        // 2. Validly framed IntentHeader with future `FORMAT_VERSION + 1` -> CorruptOrUnsupported.
        {
            let disk = temp_disk(len);
            let mut raw = ferraid_core::intent::encode_intent_header_page(&iparams, 1, false)
                .unwrap()
                .as_slice()
                .to_vec();
            let future_ver = ferraid_core::format::sealed::FORMAT_VERSION + 1;
            raw[8..10].copy_from_slice(&future_ver.to_le_bytes());
            disk.as_file().write_all_at(&raw, 0).unwrap();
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
            let disk = temp_disk(len);
            let sealed =
                ferraid_core::intent::encode_intent_header_page(&iparams, 7, false).unwrap();
            disk.as_file().write_all_at(sealed.as_slice(), 0).unwrap();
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
            let disk = temp_disk(PAGE_SIZE as u64);
            let sealed =
                ferraid_core::intent::encode_intent_header_page(&iparams, 1, false).unwrap();
            disk.as_file().write_all_at(sealed.as_slice(), 0).unwrap();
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
            let sealed =
                ferraid_core::intent::encode_intent_header_page(&iparams, 1, false).unwrap();
            valid_one_page
                .as_file()
                .write_all_at(sealed.as_slice(), 0)
                .unwrap();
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
    fn resolve_same_disk_intent_and_spare_prep_cover_type_presence_and_bounds() {
        use std::path::PathBuf;

        use crate::disk::device::{DeviceKey, ReadWrite, open_exclusive_backing};
        use crate::disk::gpt::{
            FERRAID_INTENT_TYPE_GUID_BYTES, FERRAID_PARITY_TYPE_GUID_BYTES, GptPartition,
            generate_gpt_uuid, guid_to_gpt_bytes, write_gpt_layout,
        };
        use crate::disk::member_format::{PreparedSpareLayout, SparePrepSpec, prepare_spare_disk};
        use crate::disk::preflight::VerifiedTarget;
        use crate::disk::probe::ProbedSlice;
        use ferraid_core::meta::{ConfigPlacement, MemberRole};

        let payload_uuid = PayloadPartUuid::from_bytes([0x41u8; 16]).unwrap();
        let intent_uuid = IntentPartUuid::from_bytes([0x51u8; 16]).unwrap();
        let other_uuid = IntentPartUuid::from_bytes([0x52u8; 16]).unwrap();

        let make_probed = |gpt_type: &str, slice_uuid: IntentPartUuid| ProbedDisk {
            key: DeviceKey::Block(8, 0),
            path: PathBuf::from("/dev/fake"),
            dev_num: (8, 0),
            parent_dev_num: None,
            dev_len_bytes: 16 << 20,
            logical_bs: 512,
            is_block: true,
            is_partition: false,
            has_holders: false,
            disk_guid: None,
            slices: vec![ProbedSlice {
                path: PathBuf::from("/dev/fake"),
                slice_off: 4096,
                slice_len: 1 << 20,
                part_uuid: Some(slice_uuid.as_guid()),
                gpt_type_guid: Some(gpt_type.to_string()),
                disk_guid: None,
            }],
            config_slices: Vec::new(),
        };

        // Virtual GPT slice on the parity disk itself -> resolved.
        let same_disk = make_probed(FERRAID_INTENT_TYPE_GUID, intent_uuid);
        let on_disk = resolve_same_disk_intent_slice("parity-0", intent_uuid, &same_disk)
            .unwrap()
            .expect("should resolve on same disk");
        assert_eq!(
            on_disk,
            SameDiskIntentSlice {
                off: 4096,
                len: 1 << 20,
            }
        );

        // Missing from parity disk -> Ok(None) (never looks on other disks).
        assert_eq!(
            resolve_same_disk_intent_slice("parity-0", other_uuid, &same_disk).unwrap(),
            None
        );

        // Wrong GPT type -> error naming expected intent type GUID.
        let wrong_disk = make_probed(crate::disk::gpt::FERRAID_META_TYPE_GUID, intent_uuid);
        let err = resolve_same_disk_intent_slice("parity-0", intent_uuid, &wrong_disk).unwrap_err();
        assert!(
            format!("{err:#}").contains(FERRAID_INTENT_TYPE_GUID),
            "unexpected error: {err:#}"
        );

        // prepare_spare_disk (resuming OnDisk parity): same-spare P3 reuse, missing,
        // wrong GPT type, and truncated/out-of-bounds rejection.
        let dev_len = 8u64 << 20;
        let lbs = 512u64;
        let spare = temp_disk(dev_len);
        let payload_part = GptPartition {
            part_num: 1,
            type_guid: FERRAID_PARITY_TYPE_GUID_BYTES,
            part_uuid: guid_to_gpt_bytes(payload_uuid.as_guid()),
            first_lba: (1 << 20) / lbs,
            last_lba: (5 << 20) / lbs - 1,
            attributes: 0,
            name: "ferraid-parity".into(),
        };
        let intent_part = GptPartition {
            part_num: 3,
            type_guid: FERRAID_INTENT_TYPE_GUID_BYTES,
            part_uuid: guid_to_gpt_bytes(intent_uuid.as_guid()),
            first_lba: (5 << 20) / lbs,
            last_lba: (6 << 20) / lbs - 1,
            attributes: 0,
            name: "ferraid-intent".into(),
        };
        write_gpt_layout(
            spare.as_file(),
            dev_len,
            lbs,
            generate_gpt_uuid().unwrap(),
            &[payload_part.clone(), intent_part.clone()],
        )
        .unwrap();

        let make_spec = |expected_intent: IntentPartUuid| SparePrepSpec {
            role: MemberRole::Parity,
            required_len: 4 << 20,
            required_intent_len: 1 << 20,
            config_placement: ConfigPlacement::Host,
            has_config: false,
            has_disk_intent: true,
            self_replace: false,
            resuming: true,
            expected_payload_uuid: Some(payload_uuid),
            expected_meta_uuid: None,
            expected_intent_uuid: Some(expected_intent),
            array_name: "intres".into(),
        };

        let target = VerifiedTarget::for_existing_member(
            spare.path().to_path_buf(),
            open_exclusive_backing::<ReadWrite>(spare.path()).unwrap(),
        )
        .unwrap();
        match prepare_spare_disk(&target, &make_spec(intent_uuid)).unwrap() {
            PreparedSpareLayout::WholeDisk {
                reused_existing,
                intent_part_uuid,
                intent_range,
                ..
            } => {
                assert!(reused_existing);
                assert_eq!(intent_part_uuid, Some(intent_uuid));
                assert_eq!(intent_range, Some((5 << 20, 1 << 20)));
            }
            PreparedSpareLayout::PartitionNode { .. } => panic!("expected WholeDisk"),
        }

        // Missing / cross-disk intent UUID on held spare fails closed without reformatting.
        let missing_err = prepare_spare_disk(&target, &make_spec(other_uuid))
            .err()
            .expect("missing intent UUID must fail");
        assert!(
            format!("{missing_err:#}").contains("refusing to reformat mid-rebuild"),
            "unexpected missing error: {missing_err:#}"
        );

        // Wrong GPT type on held spare intent partition fails closed.
        let wrong_part = GptPartition {
            type_guid: FERRAID_PARITY_TYPE_GUID_BYTES,
            ..intent_part.clone()
        };
        write_gpt_layout(
            spare.as_file(),
            dev_len,
            lbs,
            generate_gpt_uuid().unwrap(),
            &[payload_part.clone(), wrong_part],
        )
        .unwrap();
        let wrong_err = prepare_spare_disk(&target, &make_spec(intent_uuid))
            .err()
            .expect("wrong GPT type for intent partition must fail");
        assert!(
            format!("{wrong_err:#}").contains("refusing to reformat mid-rebuild"),
            "unexpected wrong-type error: {wrong_err:#}"
        );

        // Out-of-bounds intent slice (truncated file smaller than intent end) fails closed.
        drop(target);
        write_gpt_layout(
            spare.as_file(),
            dev_len,
            lbs,
            generate_gpt_uuid().unwrap(),
            &[payload_part, intent_part],
        )
        .unwrap();
        spare.as_file().set_len((5 << 20) + 4096).unwrap();
        let trunc_target = VerifiedTarget::for_existing_member(
            spare.path().to_path_buf(),
            open_exclusive_backing::<ReadWrite>(spare.path()).unwrap(),
        )
        .unwrap();
        let over_err = prepare_spare_disk(&trunc_target, &make_spec(intent_uuid))
            .err()
            .expect("out-of-bounds intent slice must fail");
        assert!(
            format!("{over_err:#}").contains("refusing to reformat mid-rebuild"),
            "unexpected out-of-bounds error: {over_err:#}"
        );
    }
}
