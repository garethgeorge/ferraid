use super::codec::{encode_partition_entry, standard_gpt_bounds};
use super::*;
use crate::test_support::temp_disk;
use ferraid_core::format::config_page::CONFIG_MIN_BYTES;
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
            DEFAULT_META_PARTITION_BYTES,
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
        DEFAULT_META_PARTITION_BYTES,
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
            DEFAULT_META_PARTITION_BYTES,
        )
        .unwrap();
        let parity_plan = plan_member_gpt(
            dev_len,
            lbs,
            MemberRole::Parity,
            "ferraid-parity-pool0",
            "pool0",
            true,
            DEFAULT_META_PARTITION_BYTES,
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

        // Parity-placement mode omits meta on data while reserving identical 1 MiB tail headroom.
        let parity_only_data = plan_member_gpt(
            dev_len,
            lbs,
            MemberRole::Data,
            "ferraid-data-pool0",
            "pool0",
            false,
            DEFAULT_META_PARTITION_BYTES,
        )
        .unwrap();
        assert!(parity_only_data.meta.is_none());
        assert_eq!(parity_only_data.payload.len_bytes(lbs), pp1.len_bytes(lbs));

        // Host-placement mode omits meta and tail headroom on all disks.
        let host_only_data = plan_member_gpt(
            dev_len,
            lbs,
            MemberRole::Data,
            "ferraid-data-pool0",
            "pool0",
            false,
            0,
        )
        .unwrap();
        assert!(host_only_data.meta.is_none());
        assert_eq!(
            host_only_data.payload.len_bytes(lbs),
            pp1.len_bytes(lbs) + DEFAULT_META_PARTITION_BYTES
        );
    }
}

#[test]
fn plan_append_meta_partition_preserves_p1_and_payload_verbatim() {
    for &lbs in &[512u64, 4096u64] {
        let dev_len = 64u64 << 20;
        let tmp = temp_disk(dev_len);
        let orig_disk_guid = generate_gpt_uuid().unwrap();
        let orig_p1_uuid = generate_gpt_uuid().unwrap();
        let p1_first_lba = GPT_ALIGN_1MIB / lbs;
        let p1_last_lba = (40u64 << 20) / lbs - 1; // leaves > 23 MiB at GPT tail
        let orig_specs = vec![GptPartition {
            part_num: 1,
            type_guid: LINUX_FILESYSTEM_TYPE_GUID_BYTES,
            part_uuid: orig_p1_uuid,
            first_lba: p1_first_lba,
            last_lba: p1_last_lba,
            attributes: 0x0000_0000_0000_0005, // custom UEFI attribute bits
            name: "existing-user-data".into(),
        }];
        let initial_table =
            write_gpt_layout(tmp.as_file(), dev_len, lbs, orig_disk_guid, &orig_specs).unwrap();

        // Write recognizable user payload bytes across Partition 1 head & tail.
        let head_pattern = vec![0xA5u8; 8192];
        let tail_pattern = vec![0x5Au8; 8192];
        let p1_start = p1_first_lba * lbs;
        let p1_end = (p1_last_lba + 1) * lbs;
        tmp.as_file().write_all_at(&head_pattern, p1_start).unwrap();
        tmp.as_file()
            .write_all_at(&tail_pattern, p1_end - tail_pattern.len() as u64)
            .unwrap();

        let appended = plan_append_meta_partition(&initial_table, "keeppool").unwrap();
        assert_eq!(appended.all_partitions.len(), 2);
        let updated_table = write_gpt_layout(
            tmp.as_file(),
            dev_len,
            lbs,
            initial_table.disk_guid,
            &appended.all_partitions,
        )
        .unwrap();

        // DiskGUID and EVERY payload partition field must be preserved verbatim.
        let orig_p1_guid = gpt_bytes_to_guid(&orig_p1_uuid);
        assert_eq!(updated_table.disk_guid, orig_disk_guid);
        let p1_before = initial_table.find_by_part_uuid(orig_p1_guid).unwrap();
        let p1_after = updated_table.find_by_part_uuid(orig_p1_guid).unwrap();
        assert_eq!(p1_after, p1_before);
        assert_eq!(p1_after.attributes, 0x0000_0000_0000_0005);
        assert_eq!(p1_after.name, "existing-user-data");
        assert_eq!(p1_after.part_uuid, orig_p1_uuid);

        // Appended metadata partition sits strictly after payload with exact 1 MiB size.
        let p2 = updated_table
            .find_by_part_uuid(appended.meta.part_uuid_guid())
            .unwrap();
        assert_eq!(p2.type_guid, FERRAID_META_TYPE_GUID_BYTES);
        assert_eq!(p2.name, "ferraid-meta-keeppool");
        assert!(p2.first_lba > p1_after.last_lba);
        assert_eq!(p2.len_bytes(lbs), DEFAULT_META_PARTITION_BYTES);

        // Partition 1 payload bytes must be 100% untouched.
        let mut got_head = vec![0u8; head_pattern.len()];
        let mut got_tail = vec![0u8; tail_pattern.len()];
        ReadAt::read_exact_at(tmp.as_file(), &mut got_head, p1_start).unwrap();
        ReadAt::read_exact_at(
            tmp.as_file(),
            &mut got_tail,
            p1_end - tail_pattern.len() as u64,
        )
        .unwrap();
        assert_eq!(got_head, head_pattern);
        assert_eq!(got_tail, tail_pattern);

        // Refuses if a FERRAID_META_TYPE_GUID partition already exists.
        let err = plan_append_meta_partition(&updated_table, "keeppool").unwrap_err();
        assert!(
            err.to_string().contains("already contains"),
            "unexpected error: {err:#}"
        );
    }

    // Accepts small >= 8 KiB GPT slack in the head gap (before P1 @ 1 MiB) when tail is tight.
    for &lbs in &[512u64, 4096u64] {
        let dev_len = 64u64 << 20;
        let (first_usable, last_usable) = usable_lba_bounds(dev_len, lbs).unwrap();
        let full_tail_table = GptTable {
            logical_bs: lbs,
            disk_guid: generate_gpt_uuid().unwrap(),
            first_usable_lba: first_usable,
            last_usable_lba: last_usable,
            partitions: vec![GptPartition {
                part_num: 1,
                type_guid: LINUX_FILESYSTEM_TYPE_GUID_BYTES,
                part_uuid: generate_gpt_uuid().unwrap(),
                first_lba: GPT_ALIGN_1MIB / lbs,
                last_lba: last_usable, // zero tail slack!
                attributes: 0,
                name: "full-tail".into(),
            }],
        };
        let appended = plan_append_meta_partition(&full_tail_table, "headgap").unwrap();
        assert_eq!(appended.all_partitions.len(), 2);
        let p2 = &appended.meta;
        assert_eq!(p2.type_guid, FERRAID_META_TYPE_GUID_BYTES);
        assert!(p2.len_bytes(lbs) >= CONFIG_MIN_BYTES);
        assert!(p2.first_lba >= first_usable);
        assert!(p2.last_lba < GPT_ALIGN_1MIB / lbs);
    }

    // Refuses with actionable --config-placement hint when no gap has >= 8 KiB free.
    let dev_len = 64u64 << 20;
    let lbs = 512u64;
    let (first_usable, last_usable) = usable_lba_bounds(dev_len, lbs).unwrap();
    let full_table = GptTable {
        logical_bs: lbs,
        disk_guid: generate_gpt_uuid().unwrap(),
        first_usable_lba: first_usable,
        last_usable_lba: last_usable,
        partitions: vec![GptPartition {
            part_num: 1,
            type_guid: LINUX_FILESYSTEM_TYPE_GUID_BYTES,
            part_uuid: generate_gpt_uuid().unwrap(),
            first_lba: first_usable,
            last_lba: last_usable - 8, // only 4 KiB free (< 8 KiB)
            attributes: 0,
            name: "truly-full".into(),
        }],
    };
    let err = plan_append_meta_partition(&full_table, "pool0").unwrap_err();
    let msg = format!("{err:#}");
    assert!(
        msg.contains("--config-placement"),
        "unexpected error: {msg}"
    );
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
                    DEFAULT_META_PARTITION_BYTES,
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
                    DEFAULT_META_PARTITION_BYTES,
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
            DEFAULT_META_PARTITION_BYTES,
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
            0,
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
