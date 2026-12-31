use super::codec::{encode_partition_entry, standard_gpt_bounds};
use super::*;
use crate::test_support::temp_disk;
use ferraid_core::meta::MemberRole;
use std::fs::File;
use std::os::unix::fs::FileExt;

#[test]
fn crc32_ieee_known_vectors() {
    assert_eq!(crc32_ieee(b""), 0x0000_0000);
    assert_eq!(crc32_ieee(b"123456789"), 0xCBF4_3926);
    assert_eq!(
        crc32_ieee(b"The quick brown fox jumps over the lazy dog"),
        0x414F_A339
    );
}

#[test]
fn linux_fs_guid_encoding_matches_parser() {
    assert_eq!(
        parse_gpt_guid(LINUX_FILESYSTEM_TYPE_GUID),
        Some(LINUX_FILESYSTEM_TYPE_GUID_BYTES)
    );
    assert_eq!(
        format_gpt_guid(&LINUX_FILESYSTEM_TYPE_GUID_BYTES),
        LINUX_FILESYSTEM_TYPE_GUID.to_ascii_lowercase()
    );
    assert_eq!(
        parse_gpt_guid(FERRAID_PARITY_TYPE_GUID),
        Some(FERRAID_PARITY_TYPE_GUID_BYTES)
    );
    assert_eq!(
        parse_gpt_guid(FERRAID_META_TYPE_GUID),
        Some(FERRAID_META_TYPE_GUID_BYTES)
    );
    assert_eq!(
        parse_gpt_guid(FERRAID_INTENT_TYPE_GUID),
        Some(FERRAID_INTENT_TYPE_GUID_BYTES)
    );
    assert_eq!(
        parse_gpt_guid(EFI_SYSTEM_TYPE_GUID),
        Some(EFI_SYSTEM_TYPE_GUID_BYTES)
    );
    assert_eq!(
        parse_gpt_guid(BIOS_BOOT_TYPE_GUID),
        Some(BIOS_BOOT_TYPE_GUID_BYTES)
    );
    assert_eq!(
        parse_gpt_guid(MICROSOFT_RESERVED_TYPE_GUID),
        Some(MICROSOFT_RESERVED_TYPE_GUID_BYTES)
    );
    assert_eq!(
        parse_gpt_guid(LINUX_SWAP_TYPE_GUID),
        Some(LINUX_SWAP_TYPE_GUID_BYTES)
    );
    assert!(is_non_adoptable_gpt_type(&EFI_SYSTEM_TYPE_GUID_BYTES));
    assert!(is_non_adoptable_gpt_type(&BIOS_BOOT_TYPE_GUID_BYTES));
    assert!(is_non_adoptable_gpt_type(
        &MICROSOFT_RESERVED_TYPE_GUID_BYTES
    ));
    assert!(is_non_adoptable_gpt_type(&LINUX_SWAP_TYPE_GUID_BYTES));
    assert!(is_non_adoptable_gpt_type(&FERRAID_PARITY_TYPE_GUID_BYTES));
    assert!(is_non_adoptable_gpt_type(&FERRAID_META_TYPE_GUID_BYTES));
    assert!(is_non_adoptable_gpt_type(&FERRAID_INTENT_TYPE_GUID_BYTES));
    assert!(!is_non_adoptable_gpt_type(
        &LINUX_FILESYSTEM_TYPE_GUID_BYTES
    ));
    assert_eq!(
        format_gpt_guid(&FERRAID_PARITY_TYPE_GUID_BYTES),
        FERRAID_PARITY_TYPE_GUID.to_ascii_lowercase()
    );
    assert_eq!(
        format_gpt_guid(&FERRAID_META_TYPE_GUID_BYTES),
        FERRAID_META_TYPE_GUID.to_ascii_lowercase()
    );
    assert_eq!(
        format_gpt_guid(&FERRAID_INTENT_TYPE_GUID_BYTES),
        FERRAID_INTENT_TYPE_GUID.to_ascii_lowercase()
    );
    // RFC 4122 v4 (nibble 4 in group 3) and variant 1 (0x80 in clock_seq_hi).
    assert_eq!(FERRAID_PARITY_TYPE_GUID_BYTES[7] >> 4, 4);
    assert_eq!(FERRAID_PARITY_TYPE_GUID_BYTES[8] >> 6, 2);
    assert_eq!(FERRAID_META_TYPE_GUID_BYTES[7] >> 4, 4);
    assert_eq!(FERRAID_META_TYPE_GUID_BYTES[8] >> 6, 2);
    assert_eq!(FERRAID_INTENT_TYPE_GUID_BYTES[7] >> 4, 4);
    assert_eq!(FERRAID_INTENT_TYPE_GUID_BYTES[8] >> 6, 2);
    assert_eq!(parse_gpt_guid("not-a-guid"), None);
    assert_eq!(parse_gpt_guid("666572726169-4470-8000-706172697479"), None);
}

#[test]
fn generated_gpt_uuid_is_rfc4122_v4_variant1() {
    for _ in 0..16 {
        let u = generate_gpt_uuid().unwrap();
        let s = format_gpt_guid(&u);
        assert_eq!(s.len(), 36);
        assert_eq!(s.as_bytes()[14], b'4', "version nibble must be 4: {s}");
        assert!(
            matches!(s.as_bytes()[19], b'8' | b'9' | b'a' | b'b'),
            "variant nibble must be 8/9/a/b: {s}"
        );
    }
}

#[test]
fn gpt_roundtrip_512b_and_4kn_primary_and_backup_verified() {
    for &lbs in &[512u64, 4096u64] {
        let dev_len = 64 << 20; // 64 MiB
        let tmp = temp_disk(dev_len);
        let disk_guid = generate_gpt_uuid().unwrap();
        let planned = plan_member_gpt(
            dev_len,
            lbs,
            MemberRole::Parity,
            "ferraid-parity-tank",
            "tank",
            true,
            false,
        )
        .unwrap();
        let specs = planned.partitions();

        let written = write_gpt_layout(tmp.as_file(), dev_len, lbs, disk_guid, &specs).unwrap();
        assert_eq!(written.logical_bs, lbs);
        assert_eq!(written.disk_guid, disk_guid);
        assert_eq!(written.partitions.len(), 2);

        // Verify Protective MBR at LBA 0.
        let mut mbr = vec![0u8; lbs as usize];
        ReadAt::read_exact_at(tmp.as_file(), &mut mbr, 0).unwrap();
        assert_eq!(&mbr[510..512], &[0x55, 0xAA]);
        assert_eq!(mbr[450], 0xEE);
        assert_eq!(u32::from_le_bytes(mbr[454..458].try_into().unwrap()), 1);
        let expected_pmbr_size = (dev_len / lbs - 1) as u32;
        assert_eq!(
            u32::from_le_bytes(mbr[458..462].try_into().unwrap()),
            expected_pmbr_size
        );

        // Verify BOTH Primary (LBA 1) and Backup (last LBA) headers & entry arrays
        // independently pass CRC32 validation and match identically.
        let primary = read_gpt_at(tmp.as_file(), dev_len, lbs, 1)
            .unwrap()
            .expect("primary GPT valid");
        let backup_lba = dev_len / lbs - 1;
        let backup = read_gpt_at(tmp.as_file(), dev_len, lbs, backup_lba)
            .unwrap()
            .expect("backup GPT valid");
        assert_eq!(primary, written);
        assert_eq!(backup, written);

        let read = read_gpt(tmp.as_file(), dev_len, lbs)
            .unwrap()
            .expect("read_gpt valid");
        assert_eq!(read, written);

        // Safe no-op on regular files.
        reread_partition_table(tmp.as_file()).unwrap();
    }
}

#[test]
fn corrupt_primary_falls_back_to_backup_gpt() {
    let lbs = 512u64;
    let dev_len = 64 << 20;
    let tmp = temp_disk(dev_len);
    let disk_guid = generate_gpt_uuid().unwrap();
    let specs = plan_member_gpt(
        dev_len,
        lbs,
        MemberRole::Data,
        "ferraid-data-tank",
        "tank",
        true,
        false,
    )
    .unwrap()
    .partitions();
    let written = write_gpt_layout(tmp.as_file(), dev_len, lbs, disk_guid, &specs).unwrap();

    // Corrupt one byte in Primary GPT header (breaks header CRC32).
    let mut byte = [0u8; 1];
    ReadAt::read_exact_at(tmp.as_file(), &mut byte, lbs + 40).unwrap();
    byte[0] ^= 0x01;
    tmp.as_file().write_all_at(&byte, lbs + 40).unwrap();

    assert!(
        read_gpt_at(tmp.as_file(), dev_len, lbs, 1)
            .unwrap()
            .is_none()
    );
    let recovered = read_gpt(tmp.as_file(), dev_len, lbs)
        .unwrap()
        .expect("backup GPT must recover");
    assert_eq!(recovered, written);

    // Corrupt Backup GPT partition entry array too -> Ok(None).
    let backup_entries_lba = dev_len / lbs - 33;
    tmp.as_file()
        .write_all_at(&[0xFF], backup_entries_lba * lbs + 10)
        .unwrap();
    assert!(read_gpt(tmp.as_file(), dev_len, lbs).unwrap().is_none());
}

#[test]
fn bounded_byte_range_checks_bounds_overflow_and_inverted_lbas() {
    let make_part = |first_lba: u64, last_lba: u64| GptPartition {
        part_num: 1,
        type_guid: LINUX_FILESYSTEM_TYPE_GUID_BYTES,
        part_uuid: [0x11; 16],
        first_lba,
        last_lba,
        attributes: 0,
        name: "p".into(),
    };

    let p = make_part(2048, 4095);
    assert_eq!(p.bounded_byte_range(512, 2 << 20), Some((1 << 20, 1 << 20)));
    assert_eq!(p.bounded_byte_range(512, (2 << 20) - 1), None);

    // Inverted LBA range and overflow return None.
    assert_eq!(make_part(100, 99).bounded_byte_range(512, u64::MAX), None);
    assert_eq!(
        make_part(0, u64::MAX).bounded_byte_range(512, u64::MAX),
        None
    );
    assert_eq!(
        make_part(u64::MAX / 2, u64::MAX / 2 + 1).bounded_byte_range(512, u64::MAX),
        None
    );
}

#[test]
fn blank_disk_reads_as_none() {
    let tmp = temp_disk(4 << 20);
    assert!(read_gpt(tmp.as_file(), 4 << 20, 512).unwrap().is_none());
    assert!(read_gpt(tmp.as_file(), 4 << 20, 4096).unwrap().is_none());
}

#[test]
fn symmetric_member_gpt_data_p1_equals_parity_p1() {
    let cases = [
        (64u64 << 20, 512u64),
        (64u64 << 20, 4096u64),
        (20_000_588_955_648u64, 512u64),
        (20_000_588_955_648u64, 4096u64),
        ((100 << 20) + 123 * 4096, 512u64),
        ((100 << 20) + 123 * 4096, 4096u64),
    ];

    for (dev_len, lbs) in cases {
        let data_plan = plan_member_gpt(
            dev_len,
            lbs,
            MemberRole::Data,
            "ferraid-data-pool0",
            "pool0",
            true,
            false,
        )
        .unwrap();
        let parity_plan = plan_member_gpt(
            dev_len,
            lbs,
            MemberRole::Parity,
            "ferraid-parity-pool0",
            "pool0",
            true,
            false,
        )
        .unwrap();

        let dp1 = &data_plan.payload;
        let dp2 = data_plan.meta.as_ref().expect("data meta partition");
        let pp1 = &parity_plan.payload;
        let pp2 = parity_plan.meta.as_ref().expect("parity meta partition");

        // Partition numbers & types.
        assert_eq!(dp1.part_num, 1);
        assert_eq!(dp1.type_guid, LINUX_FILESYSTEM_TYPE_GUID_BYTES);
        assert_eq!(dp2.part_num, 2);
        assert_eq!(dp2.type_guid, FERRAID_META_TYPE_GUID_BYTES);
        assert_eq!(dp2.name, "ferraid-meta-pool0");

        assert_eq!(pp1.part_num, 1);
        assert_eq!(pp1.type_guid, FERRAID_PARITY_TYPE_GUID_BYTES);
        assert_eq!(pp1.name, "ferraid-parity-pool0");
        assert_eq!(pp2.part_num, 2);
        assert_eq!(pp2.type_guid, FERRAID_META_TYPE_GUID_BYTES);
        assert_eq!(pp2.name, "ferraid-meta-pool0");

        // Exact symmetric alignment & byte-identical data payload == parity payload and meta bounds!
        assert_eq!(dp1.start_bytes(lbs), GPT_ALIGN_1MIB);
        assert_eq!(pp1.start_bytes(lbs), GPT_ALIGN_1MIB);
        assert_eq!(dp1.first_lba, pp1.first_lba);
        assert_eq!(dp1.last_lba, pp1.last_lba);
        assert_eq!(dp1.len_bytes(lbs), pp1.len_bytes(lbs));
        assert!(pp1.len_bytes(lbs).is_multiple_of(GPT_ALIGN_1MIB));

        assert_eq!(dp2.first_lba, pp2.first_lba);
        assert_eq!(dp2.last_lba, pp2.last_lba);
        assert_eq!(pp2.first_lba, pp1.last_lba + 1);
        assert_eq!(pp2.len_bytes(lbs), DEFAULT_META_PARTITION_BYTES);
        assert!(pp2.start_bytes(lbs).is_multiple_of(GPT_ALIGN_1MIB));

        // Backup GPT stays completely intact above metadata partition.
        let (_, last_usable) = usable_lba_bounds(dev_len, lbs).unwrap();
        assert!(pp2.last_lba <= last_usable);

        // Host-only mode omits meta partition and leaves full usable space for payload.
        let host_only_data = plan_member_gpt(
            dev_len,
            lbs,
            MemberRole::Data,
            "ferraid-data-pool0",
            "pool0",
            false,
            false,
        )
        .unwrap();
        assert!(host_only_data.meta.is_none());
        assert!(host_only_data.intent.is_none());
        assert_eq!(
            host_only_data.payload.len_bytes(lbs),
            pp1.len_bytes(lbs) + DEFAULT_META_PARTITION_BYTES
        );

        // On-disk intent mode reserves symmetric 8 MiB tail on BOTH data and parity
        // so equal-sized drives get identical usable_bytes, while materializing
        // GPT Partition 3 (`FERRAID_INTENT_TYPE_GUID`) on parity only.
        let data_with_intent = plan_member_gpt(
            dev_len,
            lbs,
            MemberRole::Data,
            "ferraid-data-pool0",
            "pool0",
            true,
            true,
        )
        .unwrap();
        let parity_with_intent = plan_member_gpt(
            dev_len,
            lbs,
            MemberRole::Parity,
            "ferraid-parity-pool0",
            "pool0",
            true,
            true,
        )
        .unwrap();
        assert_eq!(
            data_with_intent.payload.len_bytes(lbs),
            parity_with_intent.payload.len_bytes(lbs)
        );
        assert_eq!(
            data_with_intent.payload.len_bytes(lbs) + DEFAULT_INTENT_PARTITION_BYTES,
            dp1.len_bytes(lbs)
        );
        assert!(data_with_intent.intent.is_none());
        assert_eq!(data_with_intent.partitions().len(), 2);
        let p_meta = parity_with_intent.meta.as_ref().expect("parity P2");
        let p_intent = parity_with_intent.intent.as_ref().expect("parity P3");
        assert_eq!(parity_with_intent.partitions().len(), 3);
        assert_eq!(p_meta.part_num, 2);
        assert_eq!(p_meta.len_bytes(lbs), DEFAULT_META_PARTITION_BYTES);
        assert_eq!(p_intent.part_num, 3);
        assert_eq!(p_intent.type_guid, FERRAID_INTENT_TYPE_GUID_BYTES);
        assert_eq!(p_intent.name, "ferraid-intent-pool0");
        assert_eq!(p_intent.first_lba, p_meta.last_lba + 1);
        assert_eq!(p_intent.len_bytes(lbs), DEFAULT_INTENT_PARTITION_BYTES);
        assert!(p_intent.last_lba <= last_usable);
    }
}

#[test]
fn writer_rejects_overlapping_or_out_of_bounds_partitions() {
    let dev_len = 8 << 20;
    let tmp = temp_disk(dev_len);
    let dg = generate_gpt_uuid().unwrap();
    let specs = vec![
        GptPartition {
            part_num: 1,
            type_guid: FERRAID_PARITY_TYPE_GUID_BYTES,
            part_uuid: generate_gpt_uuid().unwrap(),
            first_lba: 2048,
            last_lba: 4096,
            attributes: 0,
            name: "p1".into(),
        },
        GptPartition {
            part_num: 2,
            type_guid: FERRAID_META_TYPE_GUID_BYTES,
            part_uuid: generate_gpt_uuid().unwrap(),
            first_lba: 4096, // overlaps p1's last_lba
            last_lba: 8192,
            attributes: 0,
            name: "p2".into(),
        },
    ];
    assert!(write_gpt_layout(tmp.as_file(), dev_len, 512, dg, &specs).is_err());
}

#[test]
fn sfdisk_verifies_written_gpt_if_available() {
    use std::process::Command;

    if Command::new("sfdisk").arg("--version").output().is_err() {
        return;
    }

    for &lbs in &[512u64, 4096u64] {
        let dev_len = 64 << 20;
        let cases: Vec<(&str, Vec<GptPartition>)> = vec![
            (
                "data",
                plan_member_gpt(
                    dev_len,
                    lbs,
                    MemberRole::Data,
                    "ferraid-data-pool0",
                    "pool0",
                    true,
                    true,
                )
                .unwrap()
                .partitions(),
            ),
            (
                "parity",
                plan_member_gpt(
                    dev_len,
                    lbs,
                    MemberRole::Parity,
                    "ferraid-parity-pool0",
                    "pool0",
                    true,
                    true,
                )
                .unwrap()
                .partitions(),
            ),
        ];

        for (label, specs) in cases {
            let tmp = temp_disk(dev_len);
            let dg = generate_gpt_uuid().unwrap();
            let written = write_gpt_layout(tmp.as_file(), dev_len, lbs, dg, &specs).unwrap();

            let out = Command::new("sfdisk")
                .arg("--verify")
                .arg("--sector-size")
                .arg(lbs.to_string())
                .arg(tmp.path())
                .output()
                .unwrap();
            assert!(
                out.status.success(),
                "sfdisk --verify failed for {label} @ {lbs} B:\nstdout: {}\nstderr: {}",
                String::from_utf8_lossy(&out.stdout),
                String::from_utf8_lossy(&out.stderr),
            );

            // Also cross-check sfdisk --dump sees the exact DiskGUID and partition type GUIDs.
            let dump = Command::new("sfdisk")
                .arg("--dump")
                .arg("--sector-size")
                .arg(lbs.to_string())
                .arg(tmp.path())
                .output()
                .unwrap();
            assert!(dump.status.success());
            let dump_str = String::from_utf8_lossy(&dump.stdout).to_ascii_lowercase();
            assert!(
                dump_str.contains(&written.disk_guid_str()),
                "sfdisk dump missing disk_guid {}:\n{dump_str}",
                written.disk_guid_str()
            );
            for p in &written.partitions {
                assert!(
                    dump_str.contains(&p.type_guid_str()),
                    "sfdisk dump missing type_guid {}:\n{dump_str}",
                    p.type_guid_str()
                );
                assert!(
                    dump_str.contains(&p.part_uuid_str()),
                    "sfdisk dump missing part_uuid {}:\n{dump_str}",
                    p.part_uuid_str()
                );
            }
        }
    }
}

/// Helper: rewrite a header sector at `header_lba` after applying `mutate`,
/// recomputing the HeaderCRC32 so structural checks (not CRC failure) are exercised.
fn mutate_header_rechecksum(
    file: &File,
    lbs: u64,
    header_lba: u64,
    mutate: impl FnOnce(&mut [u8]),
) {
    let mut hdr = vec![0u8; lbs as usize];
    ReadAt::read_exact_at(file, &mut hdr, header_lba * lbs).unwrap();
    mutate(&mut hdr);
    hdr[16..20].fill(0);
    let crc = crc32_ieee(&hdr[..GPT_HEADER_SIZE as usize]);
    hdr[16..20].copy_from_slice(&crc.to_le_bytes());
    file.write_all_at(&hdr, header_lba * lbs).unwrap();
}

/// Helper: write a raw partition entry array at `entry_lba` and update the
/// header at `header_lba` with its CRC32 and header CRC32.
fn write_raw_entries_rechecksum(
    file: &File,
    lbs: u64,
    header_lba: u64,
    entry_lba: u64,
    parts: &[GptPartition],
) {
    let array_bytes = (GPT_ENTRY_COUNT * GPT_ENTRY_SIZE) as usize;
    let mut buf = vec![0u8; array_bytes];
    let esz = GPT_ENTRY_SIZE as usize;
    for part in parts {
        let slot = (part.part_num - 1) as usize;
        encode_partition_entry(part, &mut buf[slot * esz..(slot + 1) * esz]);
    }
    let entries_crc = crc32_ieee(&buf);
    file.write_all_at(&buf, entry_lba * lbs).unwrap();
    mutate_header_rechecksum(file, lbs, header_lba, |hdr| {
        hdr[72..80].copy_from_slice(&entry_lba.to_le_bytes());
        hdr[88..92].copy_from_slice(&entries_crc.to_le_bytes());
    });
}

#[test]
fn parse_gpt_rejects_bad_revision_reserved_and_alternate_lba() {
    let lbs = 512u64;
    let dev_len = 8u64 << 20;
    let total_lbas = dev_len / lbs;
    let backup_lba = total_lbas - 1;
    let (_, _, first_usable, last_usable) = standard_gpt_bounds(dev_len, lbs).unwrap();

    let make_valid_disk = || {
        let tmp = temp_disk(dev_len);
        let dg = generate_gpt_uuid().unwrap();
        let specs = plan_member_gpt(
            dev_len,
            lbs,
            MemberRole::Data,
            "ferraid-data-t",
            "t",
            true,
            false,
        )
        .unwrap()
        .partitions();
        write_gpt_layout(tmp.as_file(), dev_len, lbs, dg, &specs).unwrap();
        tmp
    };

    // 1. Bad revision on primary.
    for bad_rev in [0u32, 0x0002_0000] {
        let tmp = make_valid_disk();
        mutate_header_rechecksum(tmp.as_file(), lbs, 1, |hdr| {
            hdr[8..12].copy_from_slice(&bad_rev.to_le_bytes());
        });
        assert!(
            read_gpt_at(tmp.as_file(), dev_len, lbs, 1)
                .unwrap()
                .is_none(),
            "revision {bad_rev:#x} must be rejected"
        );
    }

    // 2. Non-zero header reserved bytes.
    {
        let tmp = make_valid_disk();
        mutate_header_rechecksum(tmp.as_file(), lbs, 1, |hdr| {
            hdr[20] = 1;
        });
        assert!(
            read_gpt_at(tmp.as_file(), dev_len, lbs, 1)
                .unwrap()
                .is_none()
        );
    }

    // 3. Invalid alternate_lba on primary: 0, my_lba(1), inside usable, last_usable, >= total_lbas.
    for bad_alt in [0, 1, first_usable, last_usable, total_lbas, u64::MAX] {
        let tmp = make_valid_disk();
        mutate_header_rechecksum(tmp.as_file(), lbs, 1, |hdr| {
            hdr[32..40].copy_from_slice(&bad_alt.to_le_bytes());
        });
        assert!(
            read_gpt_at(tmp.as_file(), dev_len, lbs, 1)
                .unwrap()
                .is_none(),
            "primary alternate_lba={bad_alt} must be rejected"
        );
    }

    // 4. Invalid alternate_lba on backup: must be 1.
    for bad_alt in [0, 2, backup_lba, total_lbas] {
        let tmp = make_valid_disk();
        mutate_header_rechecksum(tmp.as_file(), lbs, backup_lba, |hdr| {
            hdr[32..40].copy_from_slice(&bad_alt.to_le_bytes());
        });
        assert!(
            read_gpt_at(tmp.as_file(), dev_len, lbs, backup_lba)
                .unwrap()
                .is_none(),
            "backup alternate_lba={bad_alt} must be rejected"
        );
    }

    // 5. Grown disk: primary with valid alternate_lba < new_total_lbas - 1 still parses.
    {
        let tmp = make_valid_disk();
        let grown_len = dev_len + (4 << 20);
        tmp.as_file().set_len(grown_len).unwrap();
        assert!(
            read_gpt_at(tmp.as_file(), grown_len, lbs, 1)
                .unwrap()
                .is_some()
        );
    }
}

#[test]
fn parse_gpt_rejects_entry_array_overlaps() {
    let lbs = 512u64;
    let dev_len = 8u64 << 20;
    let total_lbas = dev_len / lbs;
    let backup_lba = total_lbas - 1;
    let (_, array_lbas, first_usable, last_usable) = standard_gpt_bounds(dev_len, lbs).unwrap();

    let make_valid_disk = || {
        let tmp = temp_disk(dev_len);
        let dg = generate_gpt_uuid().unwrap();
        let specs = plan_member_gpt(
            dev_len,
            lbs,
            MemberRole::Data,
            "ferraid-data-t",
            "t",
            false,
            false,
        )
        .unwrap()
        .partitions();
        write_gpt_layout(tmp.as_file(), dev_len, lbs, dg, &specs).unwrap();
        tmp
    };

    // Primary entry array overlapping usable range or backup area, with a
    // 100% CRC-valid entry array placed at each bad LBA so rejection MUST
    // come from the disjointness check (not entries CRC mismatch).
    for bad_entry_lba in [
        3,
        first_usable - 1,
        first_usable,
        last_usable + 1,
        backup_lba - array_lbas,
    ] {
        let tmp = make_valid_disk();
        write_raw_entries_rechecksum(tmp.as_file(), lbs, 1, bad_entry_lba, &[]);
        assert!(
            read_gpt_at(tmp.as_file(), dev_len, lbs, 1)
                .unwrap()
                .is_none(),
            "primary entry_lba={bad_entry_lba} (valid CRC) must be rejected"
        );
    }

    // Primary entry_lba < 2 with a 1-LBA CRC-valid entry array at LBA 0
    // (does NOT overwrite primary header at LBA 1, directly exercising `entry_lba < 2`).
    {
        let tmp = make_valid_disk();
        let zero_lba = vec![0u8; lbs as usize];
        tmp.as_file().write_all_at(&zero_lba, 0).unwrap();
        let entries_crc = crc32_ieee(&zero_lba);
        mutate_header_rechecksum(tmp.as_file(), lbs, 1, |hdr| {
            hdr[72..80].copy_from_slice(&0u64.to_le_bytes());
            hdr[80..84].copy_from_slice(&4u32.to_le_bytes()); // 4 * 128 = 512 B = 1 LBA
            hdr[88..92].copy_from_slice(&entries_crc.to_le_bytes());
        });
        assert!(
            read_gpt_at(tmp.as_file(), dev_len, lbs, 1)
                .unwrap()
                .is_none(),
            "primary entry_lba=0 (1-LBA valid CRC) must be rejected"
        );
    }

    // Primary entry_lba == 1 overlaps header itself.
    {
        let tmp = make_valid_disk();
        mutate_header_rechecksum(tmp.as_file(), lbs, 1, |hdr| {
            hdr[72..80].copy_from_slice(&1u64.to_le_bytes());
        });
        assert!(
            read_gpt_at(tmp.as_file(), dev_len, lbs, 1)
                .unwrap()
                .is_none(),
            "primary entry_lba=1 must be rejected"
        );
    }

    // Backup entry array overlapping primary area or usable range, with
    // CRC-valid entry array written at each bad LBA.
    for bad_entry_lba in [0, 1, 2, last_usable] {
        let tmp = make_valid_disk();
        write_raw_entries_rechecksum(tmp.as_file(), lbs, backup_lba, bad_entry_lba, &[]);
        assert!(
            read_gpt_at(tmp.as_file(), dev_len, lbs, backup_lba)
                .unwrap()
                .is_none(),
            "backup entry_lba={bad_entry_lba} (valid CRC) must be rejected"
        );
    }

    // Backup `entry_last_lba >= header_lba` with a 100% CRC-valid entry
    // array placed strictly past `backup_lba` on a grown disk (does NOT
    // overwrite `header_lba`, directly exercising `entry_last_lba >= header_lba`).
    {
        let tmp = make_valid_disk();
        let grown_len = dev_len + (1 << 20);
        tmp.as_file().set_len(grown_len).unwrap();
        let bad_entry_lba = backup_lba + 1;
        write_raw_entries_rechecksum(tmp.as_file(), lbs, backup_lba, bad_entry_lba, &[]);
        assert!(
            read_gpt_at(tmp.as_file(), grown_len, lbs, backup_lba)
                .unwrap()
                .is_none(),
            "backup entry_lba={bad_entry_lba} >= header_lba (valid CRC) must be rejected"
        );
    }

    // Backup entry array overlapping backup header itself.
    for bad_entry_lba in [backup_lba - array_lbas + 1, backup_lba] {
        let tmp = make_valid_disk();
        mutate_header_rechecksum(tmp.as_file(), lbs, backup_lba, |hdr| {
            hdr[72..80].copy_from_slice(&bad_entry_lba.to_le_bytes());
        });
        assert!(
            read_gpt_at(tmp.as_file(), dev_len, lbs, backup_lba)
                .unwrap()
                .is_none(),
            "backup entry_lba={bad_entry_lba} must be rejected"
        );
    }
}

#[test]
fn parse_gpt_rejects_overlapping_partitions_duplicate_uuids_and_zero_uuid() {
    let lbs = 512u64;
    let dev_len = 8u64 << 20;
    let make_base = || {
        let tmp = temp_disk(dev_len);
        let dg = generate_gpt_uuid().unwrap();
        write_gpt_layout(tmp.as_file(), dev_len, lbs, dg, &[]).unwrap();
        tmp
    };

    // 0. Positive control: valid disjoint partitions with unique non-zero
    //    UUIDs written via `write_raw_entries_rechecksum` parse cleanly.
    {
        let tmp = make_base();
        let parts = vec![
            GptPartition {
                part_num: 1,
                type_guid: LINUX_FILESYSTEM_TYPE_GUID_BYTES,
                part_uuid: generate_gpt_uuid().unwrap(),
                first_lba: 2048,
                last_lba: 4095,
                attributes: 0,
                name: "valid-a".into(),
            },
            GptPartition {
                part_num: 2,
                type_guid: FERRAID_META_TYPE_GUID_BYTES,
                part_uuid: generate_gpt_uuid().unwrap(),
                first_lba: 4096,
                last_lba: 6143,
                attributes: 0,
                name: "valid-b".into(),
            },
        ];
        write_raw_entries_rechecksum(tmp.as_file(), lbs, 1, 2, &parts);
        let parsed = read_gpt_at(tmp.as_file(), dev_len, lbs, 1)
            .unwrap()
            .expect("positive control with valid disjoint partitions must parse Some");
        assert_eq!(parsed.partitions.len(), 2);
        assert_eq!(parsed.partitions[0].part_uuid, parts[0].part_uuid);
        assert_eq!(parsed.partitions[1].part_uuid, parts[1].part_uuid);
    }

    // 1. Touching on inclusive boundary LBA (p1.last_lba == p2.first_lba).
    {
        let tmp = make_base();
        let parts = vec![
            GptPartition {
                part_num: 1,
                type_guid: LINUX_FILESYSTEM_TYPE_GUID_BYTES,
                part_uuid: generate_gpt_uuid().unwrap(),
                first_lba: 2048,
                last_lba: 4096,
                attributes: 0,
                name: "a".into(),
            },
            GptPartition {
                part_num: 2,
                type_guid: FERRAID_META_TYPE_GUID_BYTES,
                part_uuid: generate_gpt_uuid().unwrap(),
                first_lba: 4096,
                last_lba: 6143,
                attributes: 0,
                name: "b".into(),
            },
        ];
        write_raw_entries_rechecksum(tmp.as_file(), lbs, 1, 2, &parts);
        assert!(
            read_gpt_at(tmp.as_file(), dev_len, lbs, 1)
                .unwrap()
                .is_none(),
            "boundary-touching partitions must be rejected"
        );
    }

    // 2. Out-of-order overlapping partitions (slot 1 after slot 2).
    {
        let tmp = make_base();
        let parts = vec![
            GptPartition {
                part_num: 1,
                type_guid: LINUX_FILESYSTEM_TYPE_GUID_BYTES,
                part_uuid: generate_gpt_uuid().unwrap(),
                first_lba: 3000,
                last_lba: 6000,
                attributes: 0,
                name: "later".into(),
            },
            GptPartition {
                part_num: 2,
                type_guid: FERRAID_META_TYPE_GUID_BYTES,
                part_uuid: generate_gpt_uuid().unwrap(),
                first_lba: 2048,
                last_lba: 4000,
                attributes: 0,
                name: "earlier".into(),
            },
        ];
        write_raw_entries_rechecksum(tmp.as_file(), lbs, 1, 2, &parts);
        assert!(
            read_gpt_at(tmp.as_file(), dev_len, lbs, 1)
                .unwrap()
                .is_none(),
            "out-of-order overlapping partitions must be rejected"
        );
    }

    // 3. Duplicate partition UUID across disjoint partitions.
    {
        let tmp = make_base();
        let dup = generate_gpt_uuid().unwrap();
        let parts = vec![
            GptPartition {
                part_num: 1,
                type_guid: LINUX_FILESYSTEM_TYPE_GUID_BYTES,
                part_uuid: dup,
                first_lba: 2048,
                last_lba: 4095,
                attributes: 0,
                name: "a".into(),
            },
            GptPartition {
                part_num: 2,
                type_guid: FERRAID_META_TYPE_GUID_BYTES,
                part_uuid: dup,
                first_lba: 4096,
                last_lba: 6143,
                attributes: 0,
                name: "b".into(),
            },
        ];
        assert!(
            write_gpt_layout(
                tmp.as_file(),
                dev_len,
                lbs,
                generate_gpt_uuid().unwrap(),
                &parts
            )
            .is_err()
        );
        write_raw_entries_rechecksum(tmp.as_file(), lbs, 1, 2, &parts);
        assert!(
            read_gpt_at(tmp.as_file(), dev_len, lbs, 1)
                .unwrap()
                .is_none(),
            "duplicate part_uuid must be rejected"
        );
    }

    // 4. All-zero partition UUID on populated entry.
    {
        let tmp = make_base();
        let parts = vec![GptPartition {
            part_num: 1,
            type_guid: LINUX_FILESYSTEM_TYPE_GUID_BYTES,
            part_uuid: [0u8; 16],
            first_lba: 2048,
            last_lba: 4095,
            attributes: 0,
            name: "zero-uuid".into(),
        }];
        assert!(
            write_gpt_layout(
                tmp.as_file(),
                dev_len,
                lbs,
                generate_gpt_uuid().unwrap(),
                &parts
            )
            .is_err()
        );
        write_raw_entries_rechecksum(tmp.as_file(), lbs, 1, 2, &parts);
        assert!(
            read_gpt_at(tmp.as_file(), dev_len, lbs, 1)
                .unwrap()
                .is_none(),
            "all-zero part_uuid must be rejected"
        );
    }
}

#[test]
fn read_gpt_from_in_memory_slice_roundtrip_and_backup_fallback() {
    for lbs in [512u64, 4096u64] {
        let dev_len: u64 = 4 << 20; // 4 MiB in-memory disk image (zero syscalls)
        let (first_usable, last_usable) = usable_lba_bounds(dev_len, lbs).unwrap();
        let disk_guid = [0x11u8; 16];
        let part_data_uuid = [0x22u8; 16];
        let part_meta_uuid = [0x33u8; 16];
        let part_intent_uuid = [0x44u8; 16];

        let p1_start = (GPT_ALIGN_1MIB / lbs).max(first_usable);
        let p1_end = p1_start + (GPT_ALIGN_1MIB / lbs) - 1;
        let p2_start = p1_end + 1;
        let p2_end = p2_start + (64 * 1024 / lbs) - 1;
        let p3_start = p2_end + 1;
        let p3_end = (p3_start + (64 * 1024 / lbs) - 1).min(last_usable);

        let parts = vec![
            GptPartition {
                part_num: 1,
                type_guid: FERRAID_PARITY_TYPE_GUID_BYTES,
                part_uuid: part_data_uuid,
                first_lba: p1_start,
                last_lba: p1_end,
                attributes: 0,
                name: "ferraid-parity-0".into(),
            },
            GptPartition {
                part_num: 2,
                type_guid: FERRAID_META_TYPE_GUID_BYTES,
                part_uuid: part_meta_uuid,
                first_lba: p2_start,
                last_lba: p2_end,
                attributes: 0,
                name: "ferraid-meta".into(),
            },
            GptPartition {
                part_num: 3,
                type_guid: FERRAID_INTENT_TYPE_GUID_BYTES,
                part_uuid: part_intent_uuid,
                first_lba: p3_start,
                last_lba: p3_end,
                attributes: 0,
                name: "ferraid-intent".into(),
            },
        ];

        let mut img = vec![0u8; dev_len as usize];
        let written = write_gpt_to_slice(&mut img, lbs, disk_guid, &parts).unwrap();

        // Works across `[u8]`, `&[u8]`, and `Vec<u8>` via `ReadAt`.
        let slice: &[u8] = img.as_slice();
        let parsed_slice = read_gpt_from(slice, dev_len, lbs).unwrap().unwrap();
        let parsed_ref_slice = read_gpt_from(&slice, dev_len, lbs).unwrap().unwrap();
        let parsed_vec = read_gpt_from(&img, dev_len, lbs).unwrap().unwrap();
        assert_eq!(parsed_slice, written);
        assert_eq!(parsed_ref_slice, written);
        assert_eq!(parsed_vec, written);

        let probe = probe_gpt_from(slice, dev_len, lbs).unwrap();
        assert!(probe.primary_sig);
        assert!(probe.backup_sig);
        assert_eq!(probe.table.as_ref(), Some(&written));

        // Corrupt primary header at LBA 1 -> cleanly falls back to backup GPT.
        img[lbs as usize] ^= 0xFF;
        let primary_only = read_gpt_at_from(img.as_slice(), dev_len, lbs, 1).unwrap();
        assert!(primary_only.is_none());
        let recovered = read_gpt_from(img.as_slice(), dev_len, lbs)
            .unwrap()
            .expect("backup GPT fallback from slice");
        assert_eq!(recovered, written);
        let probe_deg = probe_gpt_from(img.as_slice(), dev_len, lbs).unwrap();
        assert!(!probe_deg.primary_sig);
        assert!(probe_deg.backup_sig);
        assert_eq!(probe_deg.table.as_ref(), Some(&written));

        // Blank/tiny slice returns Ok(None) cleanly.
        let tiny = vec![0u8; (lbs * 4) as usize];
        assert!(
            read_gpt_from(tiny.as_slice(), tiny.len() as u64, lbs)
                .unwrap()
                .is_none()
        );
        // Out-of-bounds read on `ReadAt` reports UnexpectedEof cleanly.
        let mut tmp = [0u8; 16];
        let err = ReadAt::read_exact_at(tiny.as_slice(), &mut tmp, tiny.len() as u64).unwrap_err();
        assert_eq!(err.kind(), std::io::ErrorKind::UnexpectedEof);
    }
}

// ---- Structured Bolero GPT planner & structural mutation property tests ----

/// Microsoft Basic Data GUID (`EBD0A0A2-B9E5-4433-87C0-68B6B72699C7`) in UEFI mixed-endian bytes.
const MS_BASIC_DATA_TYPE_GUID_BYTES: [u8; 16] = [
    0xA2, 0xA0, 0xD0, 0xEB, 0xE5, 0xB9, 0x33, 0x44, 0x87, 0xC0, 0x68, 0xB6, 0xB7, 0x26, 0x99, 0xC7,
];

const NON_META_PART_TYPES: &[[u8; 16]] = &[
    LINUX_FILESYSTEM_TYPE_GUID_BYTES,
    MS_BASIC_DATA_TYPE_GUID_BYTES,
    EFI_SYSTEM_TYPE_GUID_BYTES,
    BIOS_BOOT_TYPE_GUID_BYTES,
    MICROSOFT_RESERVED_TYPE_GUID_BYTES,
    LINUX_SWAP_TYPE_GUID_BYTES,
    FERRAID_PARITY_TYPE_GUID_BYTES,
    FERRAID_INTENT_TYPE_GUID_BYTES,
];

fn make_gpt_uuid(salt: u32, seed: u16) -> [u8; 16] {
    let hi = ferraid_core::test_seed::splitmix64((u64::from(salt) << 16) | u64::from(seed));
    let lo = ferraid_core::test_seed::splitmix64(hi ^ 0x9E37_79B9_7F4A_7C15);
    let mut raw = [0u8; 16];
    raw[..8].copy_from_slice(&hi.to_le_bytes());
    raw[8..].copy_from_slice(&lo.to_le_bytes());
    raw[7] = (raw[7] & 0x0F) | 0x40;
    raw[8] = (raw[8] & 0x3F) | 0x80;
    raw
}

fn make_unique_gpt_uuid(
    mut salt: u32,
    seed: u16,
    used: &mut std::collections::BTreeSet<[u8; 16]>,
) -> [u8; 16] {
    loop {
        let u = make_gpt_uuid(salt, seed);
        if used.insert(u) {
            return u;
        }
        salt = salt.wrapping_add(1);
    }
}

fn bounded_u64(pick: u16, max_inclusive: u64) -> u64 {
    if max_inclusive == 0 {
        0
    } else {
        u64::from(pick) % max_inclusive.saturating_add(1)
    }
}

#[derive(Debug, Clone, Copy, bolero::TypeGenerator)]
enum LbsChoice {
    B512,
    B4096,
}

impl LbsChoice {
    fn bytes(self) -> u64 {
        match self {
            Self::B512 => 512,
            Self::B4096 => 4096,
        }
    }
}

#[derive(Debug, Clone, Copy, bolero::TypeGenerator)]
enum RoleChoice {
    Data,
    Parity,
}

impl RoleChoice {
    fn role(self) -> MemberRole {
        match self {
            Self::Data => MemberRole::Data,
            Self::Parity => MemberRole::Parity,
        }
    }
}

#[derive(Debug, Clone, Copy, bolero::TypeGenerator)]
enum GptGapProfile {
    Standard,
    TightTail,
    OddAlign,
    Packed,
}

impl GptGapProfile {
    fn head_gap(self, pick: u16, first_usable: u64, lbs: u64, max_room: u64) -> u64 {
        let mib = GPT_ALIGN_1MIB / lbs;
        match self {
            Self::Standard if first_usable < mib && mib - first_usable <= max_room / 2 => {
                mib - first_usable
            }
            Self::Standard => bounded_u64(pick, (max_room / 4).min(64)),
            Self::TightTail => match pick % 3 {
                0 => 0,
                1 if first_usable < mib && mib - first_usable <= max_room => mib - first_usable,
                _ => bounded_u64(pick / 3, max_room.min(64)),
            },
            Self::OddAlign => bounded_u64(pick, max_room.min(23)),
            Self::Packed => {
                if lbs == 512 {
                    bounded_u64(pick, max_room.min(7))
                } else {
                    0
                }
            }
        }
    }

    fn tail_gap(self, pick: u16, lbs: u64, max_room: u64) -> u64 {
        let mib = GPT_ALIGN_1MIB / lbs;
        match self {
            Self::Standard if max_room >= mib + 8 => {
                mib + bounded_u64(pick, (max_room - mib).min(256))
            }
            Self::Standard => bounded_u64(pick, max_room),
            Self::TightTail => {
                let cands: &[u64] = if lbs == 512 {
                    &[0, 1, 7, 8, 15, 16, 17, 23, 24, 32]
                } else {
                    &[0, 1, 2, 3, 4]
                };
                cands[usize::from(pick) % cands.len()].min(max_room)
            }
            // Includes 16..=23 512 B sectors (8..11.5 KiB raw) which may have < 8 KiB 4K-aligned.
            Self::OddAlign => bounded_u64(pick, max_room.min(if lbs == 512 { 25 } else { 4 })),
            Self::Packed => bounded_u64(pick, max_room.min(if lbs == 512 { 15 } else { 1 })),
        }
    }

    fn inner_gap(self, pick: u16, lbs: u64, room: u64) -> u64 {
        match self {
            Self::Packed => {
                if lbs == 512 {
                    bounded_u64(pick, room.min(7))
                } else {
                    0
                }
            }
            Self::OddAlign => bounded_u64(pick, room.min(if lbs == 512 { 25 } else { 3 })),
            Self::TightTail => bounded_u64(pick, room.min(if lbs == 512 { 40 } else { 6 })),
            Self::Standard if pick & 1 == 0 => 0,
            Self::Standard => bounded_u64(pick >> 1, room.min((GPT_ALIGN_1MIB / lbs) / 2 + 8)),
        }
    }
}

#[derive(Debug, Clone, Copy, bolero::TypeGenerator)]
enum PartNameKind {
    Empty,
    Short,
    Medium,
    Exact36,
    Over36,
}

#[derive(Debug, Clone, Copy, bolero::TypeGenerator)]
enum PartLenPolicy {
    Short(#[generator(1..=8)] u64),
    FairFrac(u16),
    WideFrac(u16),
}

#[derive(Debug, bolero::TypeGenerator)]
struct PartGenSpec {
    #[generator(1..=GPT_ENTRY_COUNT)]
    slot_hint: u32,
    type_idx: u8,
    name_kind: PartNameKind,
    len_policy: PartLenPolicy,
    inner_gap_pick: u16,
    attributes: Option<u64>,
    uuid_seed: u16,
}

struct PartGenBounds {
    first_usable: u64,
    last_usable: u64,
    lbs: u64,
}

fn build_prop_partitions(
    specs: &[PartGenSpec],
    bounds: PartGenBounds,
    profile: GptGapProfile,
    gap_picks: (u16, u16),
    meta_idx: Option<usize>,
) -> Vec<GptPartition> {
    use std::collections::BTreeSet;

    let PartGenBounds {
        first_usable,
        last_usable,
        lbs,
    } = bounds;
    let (head_gap_pick, tail_gap_pick) = gap_picks;

    let n_parts = specs.len();
    if n_parts == 0 {
        return Vec::new();
    }
    let n_u64 = n_parts as u64;
    let max_head = (last_usable - first_usable + 1) - n_u64;
    let span_start = first_usable + profile.head_gap(head_gap_pick, first_usable, lbs, max_head);
    let max_tail = (last_usable - span_start + 1) - n_u64;
    let span_end = last_usable - profile.tail_gap(tail_gap_pick, lbs, max_tail);

    let mut used_slots = BTreeSet::new();
    let mut used_uuids = BTreeSet::new();
    let mut parts = Vec::with_capacity(n_parts);
    let mut cur = span_start;

    for (i, spec) in specs.iter().enumerate() {
        let mut part_num = spec.slot_hint;
        while !used_slots.insert(part_num) {
            part_num = (part_num % GPT_ENTRY_COUNT) + 1;
        }

        let rem_after = (n_parts - 1 - i) as u64;
        let max_len = (span_end - cur + 1) - rem_after;
        let len_lbas = if i == n_parts - 1 && !matches!(profile, GptGapProfile::Standard) {
            max_len
        } else {
            let fair = (max_len / (rem_after + 1)).max(1);
            match spec.len_policy {
                PartLenPolicy::Short(v) => v.min(max_len).max(1),
                PartLenPolicy::FairFrac(v) => 1 + (u64::from(v) % fair),
                PartLenPolicy::WideFrac(v) => {
                    let cap = max_len.min(fair.saturating_mul(2).max(1));
                    1 + (u64::from(v) % cap)
                }
            }
        };
        let p_last = cur + len_lbas - 1;
        let type_guid = if Some(i) == meta_idx {
            FERRAID_META_TYPE_GUID_BYTES
        } else {
            NON_META_PART_TYPES[usize::from(spec.type_idx) % NON_META_PART_TYPES.len()]
        };
        let name = match spec.name_kind {
            PartNameKind::Empty => String::new(),
            PartNameKind::Short => format!("p-{part_num}"),
            PartNameKind::Medium => format!("prop-part-{i}-slot-{part_num}"),
            PartNameKind::Exact36 => "a".repeat(36),
            PartNameKind::Over36 => {
                format!("long-gpt-partition-name-over-36-chars-{part_num}-tail")
            }
        };
        parts.push(GptPartition {
            part_num,
            type_guid,
            part_uuid: make_unique_gpt_uuid((i as u32) + 1, spec.uuid_seed, &mut used_uuids),
            first_lba: cur,
            last_lba: p_last,
            attributes: spec.attributes.unwrap_or(0),
            name,
        });
        if i + 1 < n_parts {
            let after = p_last + 1;
            let room = (span_end - after + 1) - rem_after;
            cur = after + profile.inner_gap(spec.inner_gap_pick, lbs, room);
        }
    }
    parts
}

fn fill_pattern(slice: &mut [u8], tag: u8) {
    for (i, b) in slice.iter_mut().enumerate() {
        *b = tag.wrapping_mul(31).wrapping_add(i as u8);
    }
}

fn stamp_partition_payloads(img: &mut [u8], table: &GptTable, seed_byte: u8) {
    let lbs = table.logical_bs;
    for p in &table.partitions {
        let start = p.start_bytes(lbs) as usize;
        let len = p.len_bytes(lbs) as usize;
        let end = start + len;
        let tag = seed_byte ^ (p.part_num as u8);
        let head = len.min(4096);
        fill_pattern(&mut img[start..start + head], tag);
        img[start] |= 0x01;
        if len > 4096 {
            let tail = (len - 4096).min(4096);
            fill_pattern(&mut img[end - tail..end], tag.wrapping_add(0x55));
            img[end - 1] |= 0x80;
        }
        if len > 12288 {
            let mid = start + len / 2;
            let mid_len = (end - mid).min(512);
            fill_pattern(&mut img[mid..mid + mid_len], tag.wrapping_add(0xAA));
            img[mid] |= 0x42;
        }
    }
}

fn mutate_slice_header_rechecksum(
    img: &mut [u8],
    lbs: u64,
    header_lba: u64,
    crc_len_override: Option<usize>,
    mutate: impl FnOnce(&mut [u8]),
) {
    let off = (header_lba * lbs) as usize;
    let hdr = &mut img[off..off + lbs as usize];
    mutate(hdr);
    hdr[16..20].fill(0);
    let crc_len = crc_len_override
        .unwrap_or(GPT_HEADER_SIZE as usize)
        .min(lbs as usize);
    let crc = crc32_ieee(&hdr[..crc_len]);
    hdr[16..20].copy_from_slice(&crc.to_le_bytes());
}

fn write_slice_entries_rechecksum(
    img: &mut [u8],
    lbs: u64,
    header_lba: u64,
    entry_lba: u64,
    parts: &[GptPartition],
) {
    let array_bytes = (GPT_ENTRY_COUNT * GPT_ENTRY_SIZE) as usize;
    let mut buf = vec![0u8; array_bytes];
    let esz = GPT_ENTRY_SIZE as usize;
    for part in parts {
        let slot = (part.part_num - 1) as usize;
        encode_partition_entry(part, &mut buf[slot * esz..(slot + 1) * esz]);
    }
    let entries_crc = crc32_ieee(&buf);
    let eoff = (entry_lba * lbs) as usize;
    img[eoff..eoff + array_bytes].copy_from_slice(&buf);
    mutate_slice_header_rechecksum(img, lbs, header_lba, None, |hdr| {
        hdr[72..80].copy_from_slice(&entry_lba.to_le_bytes());
        hdr[88..92].copy_from_slice(&entries_crc.to_le_bytes());
    });
}

fn assert_writer_rejects_and_write_raw(
    img: &mut [u8],
    lbs: u64,
    disk_guid: [u8; 16],
    hdr_lba: u64,
    ent_lba: u64,
    bad_parts: &[GptPartition],
) {
    let snap = img.to_vec();
    assert!(write_gpt_to_slice(img, lbs, disk_guid, bad_parts).is_err());
    assert_eq!(img, snap.as_slice(), "failed write must not mutate buffer");
    write_slice_entries_rechecksum(img, lbs, hdr_lba, ent_lba, bad_parts);
}

#[derive(Debug, Clone, Copy, bolero::TypeGenerator)]
enum MemberDevLenChoice {
    Zero,
    SubTwoMib(#[generator(1..(2 << 20))] u64),
    NearTwoMib(#[generator(0..=40)] u64),
    NearThreeMib(#[generator(0..=40)] u64),
    MultiMib(#[generator(4..=64)] u64),
    OnePib,
    MaxU64,
    Arbitrary(u64),
}

impl MemberDevLenChoice {
    fn bytes(self, lbs: u64) -> u64 {
        match self {
            Self::Zero => 0,
            Self::SubTwoMib(v) => v,
            Self::NearTwoMib(delta) => (2 << 20) + delta * lbs,
            Self::NearThreeMib(delta) => (3 << 20) + delta * lbs,
            Self::MultiMib(mib) => mib << 20,
            Self::OnePib => 1u64 << 50,
            Self::MaxU64 => u64::MAX,
            Self::Arbitrary(v) => v,
        }
    }
}

#[derive(Debug, bolero::TypeGenerator)]
struct PlanMemberCase {
    lbs: LbsChoice,
    role: RoleChoice,
    has_config: bool,
    has_disk_intent: bool,
    dev_len: MemberDevLenChoice,
}

#[derive(Debug, bolero::TypeGenerator)]
enum StructuralMutationKind {
    // 0: Overlapping partition LBAs (boundary-touching, deeper, or out-of-slot-order).
    OverlapLba {
        a: u8,
        b: u8,
        touch_only: bool,
    },
    // 1: Partition OOB or inverted LBAs (incl. u64::MAX overflow probes).
    OobOrInvertedLba {
        idx: u8,
        #[generator(0..=4)]
        mode: u8,
    },
    // 2: All-zero partition GUID on a populated entry.
    ZeroPartGuid {
        idx: u8,
    },
    // 3: Duplicate partition GUID across two disjoint partitions.
    DupPartGuid {
        a: u8,
        b: u8,
    },
    // 4: Invalid header_size (< 92 or > lbs or u32::MAX) with recomputed CRC.
    BadHeaderSize {
        #[generator(0..=6)]
        mode: u8,
    },
    // 5a: Bad GPT revision.
    BadRevision {
        #[generator(0..=3)]
        mode: u8,
    },
    // 5b: Non-zero header reserved bytes.
    NonZeroReserved {
        #[generator(0..=3)]
        byte_off: usize,
        #[generator(1..=255)]
        mask: u8,
    },
    // 6a: Bad my_lba.
    BadMyLba {
        #[generator(0..=2)]
        mode: u8,
    },
    // 6b: Bad alternate_lba.
    BadAlternateLba {
        mode: u8,
    },
    // 7: Invalid header usable LBA bounds (inverted / OOB / overflow).
    BadUsableBounds {
        #[generator(0..=4)]
        mode: u8,
    },
    // 8: Invalid num_entries / entry_size / array-bytes overflow / cap.
    BadEntryArrayShape {
        #[generator(0..=5)]
        mode: u8,
    },
    // 9: Entry array LBA overlap (CRC-valid) or OOB / overflow.
    BadEntryArrayLba {
        crc_valid_overlap: bool,
        #[generator(0..=3)]
        oob_mode: u8,
    },
    // 10: Writer-only structural rejects (bad part_num, dup part_num, zero type_guid).
    WriterOnlyReject {
        #[generator(0..=3)]
        mode: u8,
    },
}

#[derive(Debug, bolero::TypeGenerator)]
struct StructuralMutationCase {
    mutation: StructuralMutationKind,
    target_primary: bool,
    lbs: LbsChoice,
    check_extended_header_size: Option<u16>,
    #[generator(0..=64)]
    extra_lbas: u64,
    sub_sector_pick: u16,
    head_gap_pick: u16,
    tail_gap_pick: u16,
    #[generator(bolero::produce::<Vec<PartGenSpec>>().with().len(2usize..=12))]
    parts: Vec<PartGenSpec>,
    disk_guid_seed: u16,
    payload_seed: u8,
}

#[derive(Debug, bolero::TypeGenerator)]
enum GptPropCase {
    PlanMember(PlanMemberCase),
    StructuralMutation(StructuralMutationCase),
}

fn check_plan_member_case(case: &PlanMemberCase) {
    let lbs = case.lbs.bytes();
    let role = case.role.role();
    let has_config = case.has_config;
    let has_disk_intent = case.has_disk_intent;
    let dev_len = case.dev_len.bytes(lbs);

    let bounds_res = plan_member_gpt_bounds(dev_len, lbs, has_config, has_disk_intent);
    let plan_res = plan_member_gpt(
        dev_len,
        lbs,
        role,
        "prop-payload",
        "prop",
        has_config,
        has_disk_intent,
    );
    assert_eq!(bounds_res.is_ok(), plan_res.is_ok());

    match plan_res {
        Ok(planned) => {
            let bounds = bounds_res.unwrap();
            let (_, _, first_u, last_u) = standard_gpt_bounds(dev_len, lbs).unwrap();
            assert_eq!(planned.payload.part_num, 1);
            assert_eq!(
                planned.payload.type_guid,
                match role {
                    MemberRole::Data => LINUX_FILESYSTEM_TYPE_GUID_BYTES,
                    MemberRole::Parity => FERRAID_PARITY_TYPE_GUID_BYTES,
                }
            );
            assert_ne!(planned.payload.part_uuid, [0u8; 16]);
            assert_eq!(planned.payload.first_lba, bounds.payload_first_lba);
            assert_eq!(planned.payload.last_lba, bounds.payload_last_lba);
            assert!(planned.payload.first_lba >= first_u && planned.payload.last_lba <= last_u);
            assert_eq!(planned.payload.start_bytes(lbs), GPT_ALIGN_1MIB);
            assert!(
                planned.payload.len_bytes(lbs) > 0
                    && planned
                        .payload
                        .len_bytes(lbs)
                        .is_multiple_of(GPT_ALIGN_1MIB)
            );
            assert_eq!(planned.payload.len_bytes(lbs), bounds.payload_len);
            if has_config {
                let meta = planned.meta.as_ref().expect("has_config must plan meta");
                assert_eq!(meta.part_num, 2);
                assert_eq!(meta.type_guid, FERRAID_META_TYPE_GUID_BYTES);
                assert_ne!(meta.part_uuid, [0u8; 16]);
                assert_eq!(meta.first_lba, planned.payload.last_lba + 1);
                assert!(meta.last_lba <= last_u);
                assert_eq!(meta.len_bytes(lbs), DEFAULT_META_PARTITION_BYTES);
                assert_eq!(meta.len_bytes(lbs), bounds.meta_len);
            } else {
                assert!(planned.meta.is_none());
                assert_eq!(bounds.meta_len, 0);
            }
            if has_disk_intent && role == MemberRole::Parity {
                let intent = planned
                    .intent
                    .as_ref()
                    .expect("parity with has_disk_intent must plan intent");
                assert_eq!(intent.part_num, if has_config { 3 } else { 2 });
                assert_eq!(intent.type_guid, FERRAID_INTENT_TYPE_GUID_BYTES);
                assert_ne!(intent.part_uuid, [0u8; 16]);
                assert_eq!(intent.last_lba, bounds.tail_last_lba);
                assert!(intent.last_lba <= last_u);
                assert_eq!(intent.len_bytes(lbs), DEFAULT_INTENT_PARTITION_BYTES);
                assert_eq!(intent.len_bytes(lbs), bounds.intent_len);
            } else {
                assert!(planned.intent.is_none());
                assert_eq!(
                    bounds.intent_len,
                    if has_disk_intent {
                        DEFAULT_INTENT_PARTITION_BYTES
                    } else {
                        0
                    }
                );
            }
        }
        Err(_) => {
            let tail = (if has_config {
                DEFAULT_META_PARTITION_BYTES
            } else {
                0
            }) + (if has_disk_intent {
                DEFAULT_INTENT_PARTITION_BYTES
            } else {
                0
            });
            let should_fail = standard_gpt_bounds(dev_len, lbs).is_err() || {
                let (_, _, _, last_u) = standard_gpt_bounds(dev_len, lbs).unwrap();
                let Some(usable_end) = last_u.checked_add(1).and_then(|l| l.checked_mul(lbs))
                else {
                    return;
                };
                let tail_end = usable_end - (usable_end % GPT_ALIGN_1MIB);
                tail_end
                    .checked_sub(tail)
                    .is_none_or(|pe| pe <= GPT_ALIGN_1MIB)
            };
            assert!(
                should_fail,
                "unexpected Err (dev_len={dev_len}, lbs={lbs}, has_config={has_config}, has_disk_intent={has_disk_intent})"
            );
        }
    }
}

fn check_structural_mutation_case(case: &StructuralMutationCase) {
    let lbs = case.lbs.bytes();
    let base_lbas = if lbs == 512 { 128u64 } else { 36u64 };
    let sub_sector = u64::from(case.sub_sector_pick) % lbs;
    let dev_len = (base_lbas + case.extra_lbas) * lbs + sub_sector;
    let (total_lbas, array_lbas, first_usable, last_usable) =
        standard_gpt_bounds(dev_len, lbs).unwrap();
    let backup_lba = total_lbas - 1;
    let backup_entries_lba = backup_lba - array_lbas;

    let specs = build_prop_partitions(
        &case.parts,
        PartGenBounds {
            first_usable,
            last_usable,
            lbs,
        },
        GptGapProfile::Standard,
        (case.head_gap_pick, case.tail_gap_pick),
        None,
    );
    let disk_guid = make_gpt_uuid(0x57A0, case.disk_guid_seed);
    let mut base_img = vec![0u8; dev_len as usize];
    let base_table = write_gpt_to_slice(&mut base_img, lbs, disk_guid, &specs).unwrap();
    stamp_partition_payloads(&mut base_img, &base_table, case.payload_seed);

    // Positive control: extended valid header_size (92 < sz <= lbs) parses on both 512 B & 4Kn.
    if let Some(ext_delta) = case.check_extended_header_size {
        let mut ext_img = base_img.clone();
        let ext_sz = GPT_HEADER_SIZE + 1 + (u32::from(ext_delta) % (lbs as u32 - GPT_HEADER_SIZE));
        mutate_slice_header_rechecksum(&mut ext_img, lbs, 1, Some(ext_sz as usize), |hdr| {
            hdr[12..16].copy_from_slice(&ext_sz.to_le_bytes());
        });
        assert_eq!(
            read_gpt_at_from(&ext_img, dev_len, lbs, 1).unwrap(),
            Some(base_table.clone()),
            "extended header_size={ext_sz} must parse (lbs={lbs})"
        );
    }

    let target_primary = case.target_primary;
    let hdr_lba = if target_primary { 1 } else { backup_lba };
    let ent_lba = if target_primary {
        2
    } else {
        backup_entries_lba
    };
    let mut img = base_img;

    match case.mutation {
        StructuralMutationKind::OverlapLba { a, b, touch_only } => {
            let mut bad = base_table.partitions.clone();
            let ia = usize::from(a) % bad.len();
            let mut ib = usize::from(b) % bad.len();
            if ib == ia {
                ib = (ia + 1) % bad.len();
            }
            let (lo, hi) = if bad[ia].first_lba <= bad[ib].first_lba {
                (ia, ib)
            } else {
                (ib, ia)
            };
            bad[lo].last_lba = if touch_only {
                bad[hi].first_lba
            } else {
                bad[hi].last_lba
            };
            assert_writer_rejects_and_write_raw(&mut img, lbs, disk_guid, hdr_lba, ent_lba, &bad);
        }
        StructuralMutationKind::OobOrInvertedLba { idx, mode } => {
            let mut bad = base_table.partitions.clone();
            let i = usize::from(idx) % bad.len();
            match mode {
                0 => bad[i].first_lba = first_usable - 1,
                1 => bad[i].last_lba = last_usable + 1,
                2 => bad[i].last_lba = u64::MAX,
                3 => {
                    bad[i].first_lba = 0;
                    bad[i].last_lba = u64::MAX;
                }
                _ => {
                    let f = bad[i].first_lba.max(first_usable + 1);
                    bad[i].first_lba = f;
                    bad[i].last_lba = f - 1;
                }
            }
            assert_writer_rejects_and_write_raw(&mut img, lbs, disk_guid, hdr_lba, ent_lba, &bad);
        }
        StructuralMutationKind::ZeroPartGuid { idx } => {
            let mut bad = base_table.partitions.clone();
            let i = usize::from(idx) % bad.len();
            bad[i].part_uuid = [0u8; 16];
            assert_writer_rejects_and_write_raw(&mut img, lbs, disk_guid, hdr_lba, ent_lba, &bad);
        }
        StructuralMutationKind::DupPartGuid { a, b } => {
            let mut bad = base_table.partitions.clone();
            let ia = usize::from(a) % bad.len();
            let mut ib = usize::from(b) % bad.len();
            if ib == ia {
                ib = (ia + 1) % bad.len();
            }
            bad[ib].part_uuid = bad[ia].part_uuid;
            assert_writer_rejects_and_write_raw(&mut img, lbs, disk_guid, hdr_lba, ent_lba, &bad);
        }
        StructuralMutationKind::BadHeaderSize { mode } => {
            let bad_sizes = [0u32, 1, 16, 91, lbs as u32 + 1, lbs as u32 + 4, u32::MAX];
            let bad_sz = bad_sizes[usize::from(mode) % bad_sizes.len()];
            let crc_len = if bad_sz >= 20 && u64::from(bad_sz) <= lbs {
                bad_sz as usize
            } else {
                GPT_HEADER_SIZE as usize
            };
            mutate_slice_header_rechecksum(&mut img, lbs, hdr_lba, Some(crc_len), |hdr| {
                hdr[12..16].copy_from_slice(&bad_sz.to_le_bytes());
            });
        }
        StructuralMutationKind::BadRevision { mode } => {
            let revs = [0u32, 0x0001_0001, 0x0002_0000, u32::MAX];
            let rev = revs[usize::from(mode) % revs.len()];
            mutate_slice_header_rechecksum(&mut img, lbs, hdr_lba, None, |hdr| {
                hdr[8..12].copy_from_slice(&rev.to_le_bytes());
            });
        }
        StructuralMutationKind::NonZeroReserved { byte_off, mask } => {
            mutate_slice_header_rechecksum(&mut img, lbs, hdr_lba, None, |hdr| {
                hdr[20 + (byte_off % 4)] = mask;
            });
        }
        StructuralMutationKind::BadMyLba { mode } => {
            let bad_my =
                [0, if target_primary { backup_lba } else { 1 }, u64::MAX][usize::from(mode) % 3];
            mutate_slice_header_rechecksum(&mut img, lbs, hdr_lba, None, |hdr| {
                hdr[24..32].copy_from_slice(&bad_my.to_le_bytes());
            });
        }
        StructuralMutationKind::BadAlternateLba { mode } => {
            let bad_alt = if target_primary {
                let c = [0, 1, first_usable, last_usable, total_lbas, u64::MAX];
                c[usize::from(mode) % c.len()]
            } else {
                let c = [0, 2, backup_lba, total_lbas, u64::MAX];
                c[usize::from(mode) % c.len()]
            };
            mutate_slice_header_rechecksum(&mut img, lbs, hdr_lba, None, |hdr| {
                hdr[32..40].copy_from_slice(&bad_alt.to_le_bytes());
            });
        }
        StructuralMutationKind::BadUsableBounds { mode } => {
            let (bf, bl) = [
                (0, last_usable),
                (1, last_usable),
                (last_usable, first_usable),
                (first_usable, total_lbas),
                (u64::MAX, u64::MAX),
            ][usize::from(mode) % 5];
            mutate_slice_header_rechecksum(&mut img, lbs, hdr_lba, None, |hdr| {
                hdr[40..48].copy_from_slice(&bf.to_le_bytes());
                hdr[48..56].copy_from_slice(&bl.to_le_bytes());
            });
        }
        StructuralMutationKind::BadEntryArrayShape { mode } => {
            let (ne, es) = [
                (0u32, GPT_ENTRY_SIZE),
                (GPT_ENTRY_COUNT, 0u32),
                (GPT_ENTRY_COUNT, 64u32),
                (GPT_ENTRY_COUNT, 192u32),
                ((MAX_ENTRY_ARRAY_BYTES / 128) as u32 + 1, 128u32),
                (u32::MAX, 1u32 << 31),
            ][usize::from(mode) % 6];
            mutate_slice_header_rechecksum(&mut img, lbs, hdr_lba, None, |hdr| {
                hdr[80..84].copy_from_slice(&ne.to_le_bytes());
                hdr[84..88].copy_from_slice(&es.to_le_bytes());
            });
        }
        StructuralMutationKind::BadEntryArrayLba {
            crc_valid_overlap,
            oob_mode,
        } => {
            if crc_valid_overlap {
                let bad_entry_lba = if target_primary {
                    first_usable - 1
                } else {
                    last_usable
                };
                write_slice_entries_rechecksum(&mut img, lbs, hdr_lba, bad_entry_lba, &[]);
            } else {
                let bad_entry_lba =
                    [0, hdr_lba, total_lbas, u64::MAX - 1][usize::from(oob_mode) % 4];
                mutate_slice_header_rechecksum(&mut img, lbs, hdr_lba, None, |hdr| {
                    hdr[72..80].copy_from_slice(&bad_entry_lba.to_le_bytes());
                });
            }
        }
        StructuralMutationKind::WriterOnlyReject { mode } => {
            let mut bad = base_table.partitions.clone();
            match mode {
                0 => bad[0].part_num = 0,
                1 => bad[0].part_num = GPT_ENTRY_COUNT + 1,
                2 => bad[1].part_num = bad[0].part_num,
                _ => bad[0].type_guid = [0u8; 16],
            }
            let snap = img.clone();
            assert!(write_gpt_to_slice(&mut img, lbs, disk_guid, &bad).is_err());
            assert_eq!(img, snap, "failed write must leave image untouched");
            return;
        }
    }

    assert!(
        read_gpt_at_from(&img, dev_len, lbs, hdr_lba)
            .unwrap()
            .is_none(),
        "invalid GPT must fail closed (lbs={lbs}, mutation={:?})",
        case.mutation
    );
    if target_primary {
        assert_eq!(
            read_gpt_from(&img, dev_len, lbs).unwrap(),
            Some(base_table),
            "must fall back cleanly to backup (lbs={lbs}, mutation={:?})",
            case.mutation
        );
    }
    let other_lba = if target_primary { backup_lba } else { 1 };
    mutate_slice_header_rechecksum(&mut img, lbs, other_lba, None, |hdr| {
        hdr[20] = 0xFF;
    });
    assert!(read_gpt_from(&img, dev_len, lbs).unwrap().is_none());
}

#[test]
fn prop_gpt_planner_and_structural_mutation() {
    bolero::check!(name = "prop_gpt_planner_and_structural_mutation")
        .with_type::<GptPropCase>()
        .with_iterations(384)
        .for_each(|case| match case {
            GptPropCase::PlanMember(c) => check_plan_member_case(c),
            GptPropCase::StructuralMutation(c) => check_structural_mutation_case(c),
        });
}
