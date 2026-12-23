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

// ---- Deterministic ChaCha8Rng GPT planner & structural mutation fuzzer ----

const GPT_FUZZ_DEFAULT_SEED: u64 = 0x6770_745F_F022_2026;
/// Microsoft Basic Data GUID (`EBD0A0A2-B9E5-4433-87C0-68B6B72699C7`) in UEFI mixed-endian bytes.
const MS_BASIC_DATA_TYPE_GUID_BYTES: [u8; 16] = [
    0xA2, 0xA0, 0xD0, 0xEB, 0xE5, 0xB9, 0x33, 0x44, 0x87, 0xC0, 0x68, 0xB6, 0xB7, 0x26, 0x99, 0xC7,
];

fn gpt_fuzz_seed() -> u64 {
    std::env::var("FERRAID_TEST_SEED")
        .ok()
        .and_then(|s| {
            let t = s.trim();
            if let Some(hex) = t.strip_prefix("0x").or_else(|| t.strip_prefix("0X")) {
                u64::from_str_radix(hex, 16).ok()
            } else {
                t.parse::<u64>().ok()
            }
        })
        .unwrap_or(GPT_FUZZ_DEFAULT_SEED)
}

fn rand_gpt_uuid(rng: &mut rand_chacha::ChaCha8Rng) -> [u8; 16] {
    use rand::RngCore;

    let mut raw = [0u8; 16];
    rng.fill_bytes(&mut raw);
    raw[7] = (raw[7] & 0x0F) | 0x40;
    raw[8] = (raw[8] & 0x3F) | 0x80;
    raw
}

fn rand_unique_gpt_uuid(
    rng: &mut rand_chacha::ChaCha8Rng,
    used: &mut std::collections::BTreeSet<[u8; 16]>,
) -> [u8; 16] {
    loop {
        let u = rand_gpt_uuid(rng);
        if used.insert(u) {
            return u;
        }
    }
}

#[derive(Clone, Copy)]
enum GptGapProfile {
    Standard,
    TightTail,
    OddAlign,
    Packed,
}

const ALL_GPT_PROFILES: [GptGapProfile; 4] = [
    GptGapProfile::Standard,
    GptGapProfile::TightTail,
    GptGapProfile::OddAlign,
    GptGapProfile::Packed,
];

impl GptGapProfile {
    fn head_gap(
        self,
        rng: &mut rand_chacha::ChaCha8Rng,
        first_usable: u64,
        lbs: u64,
        max_room: u64,
    ) -> u64 {
        use rand::Rng;

        let mib = GPT_ALIGN_1MIB / lbs;
        match self {
            Self::Standard if first_usable < mib && mib - first_usable <= max_room / 2 => {
                mib - first_usable
            }
            Self::Standard => rng.random_range(0..=(max_room / 4).min(64)),
            Self::TightTail => match rng.random_range(0..3u8) {
                0 => 0,
                1 if first_usable < mib && mib - first_usable <= max_room => mib - first_usable,
                _ => rng.random_range(0..=max_room.min(64)),
            },
            Self::OddAlign => rng.random_range(0..=max_room.min(23)),
            Self::Packed => {
                if lbs == 512 {
                    rng.random_range(0..=max_room.min(7))
                } else {
                    0
                }
            }
        }
    }

    fn tail_gap(self, rng: &mut rand_chacha::ChaCha8Rng, lbs: u64, max_room: u64) -> u64 {
        use rand::Rng;

        let mib = GPT_ALIGN_1MIB / lbs;
        match self {
            Self::Standard if max_room >= mib + 8 => {
                mib + rng.random_range(0..=(max_room - mib).min(256))
            }
            Self::Standard => rng.random_range(0..=max_room),
            Self::TightTail => {
                let cands: &[u64] = if lbs == 512 {
                    &[0, 1, 7, 8, 15, 16, 17, 23, 24, 32]
                } else {
                    &[0, 1, 2, 3, 4]
                };
                cands[rng.random_range(0..cands.len())].min(max_room)
            }
            // Includes 16..=23 512 B sectors (8..11.5 KiB raw) which may have < 8 KiB 4K-aligned.
            Self::OddAlign => rng.random_range(0..=max_room.min(if lbs == 512 { 25 } else { 4 })),
            Self::Packed => rng.random_range(0..=max_room.min(if lbs == 512 { 15 } else { 1 })),
        }
    }

    fn inner_gap(self, rng: &mut rand_chacha::ChaCha8Rng, lbs: u64, room: u64) -> u64 {
        use rand::Rng;

        match self {
            Self::Packed => {
                if lbs == 512 {
                    rng.random_range(0..=room.min(7))
                } else {
                    0
                }
            }
            Self::OddAlign => rng.random_range(0..=room.min(if lbs == 512 { 25 } else { 3 })),
            Self::TightTail => rng.random_range(0..=room.min(if lbs == 512 { 40 } else { 6 })),
            Self::Standard if rng.random_bool(0.5) => 0,
            Self::Standard => rng.random_range(0..=room.min((GPT_ALIGN_1MIB / lbs) / 2 + 8)),
        }
    }
}

fn gen_fuzz_partitions(
    rng: &mut rand_chacha::ChaCha8Rng,
    first_usable: u64,
    last_usable: u64,
    lbs: u64,
    n_parts: usize,
    profile: GptGapProfile,
    force_meta: bool,
) -> Vec<GptPartition> {
    use rand::Rng;
    use std::collections::BTreeSet;

    const TYPES: &[[u8; 16]] = &[
        LINUX_FILESYSTEM_TYPE_GUID_BYTES,
        MS_BASIC_DATA_TYPE_GUID_BYTES,
        EFI_SYSTEM_TYPE_GUID_BYTES,
        BIOS_BOOT_TYPE_GUID_BYTES,
        MICROSOFT_RESERVED_TYPE_GUID_BYTES,
        LINUX_SWAP_TYPE_GUID_BYTES,
        FERRAID_PARITY_TYPE_GUID_BYTES,
        FERRAID_INTENT_TYPE_GUID_BYTES,
    ];

    if n_parts == 0 {
        return Vec::new();
    }
    let n_u64 = n_parts as u64;
    let max_head = (last_usable - first_usable + 1) - n_u64;
    let span_start = first_usable + profile.head_gap(rng, first_usable, lbs, max_head);
    let max_tail = (last_usable - span_start + 1) - n_u64;
    let span_end = last_usable - profile.tail_gap(rng, lbs, max_tail);

    let mut slot_set = BTreeSet::new();
    let mut slots = Vec::with_capacity(n_parts);
    while slots.len() < n_parts {
        let s = rng.random_range(1..=GPT_ENTRY_COUNT);
        if slot_set.insert(s) {
            slots.push(s);
        }
    }

    let meta_idx = force_meta.then(|| rng.random_range(0..n_parts));
    let mut used_uuids = BTreeSet::new();
    let mut parts = Vec::with_capacity(n_parts);
    let mut cur = span_start;

    for (i, part_num) in slots.into_iter().enumerate() {
        let rem_after = (n_parts - 1 - i) as u64;
        let max_len = (span_end - cur + 1) - rem_after;
        let len_lbas = if i == n_parts - 1 && !matches!(profile, GptGapProfile::Standard) {
            max_len
        } else {
            let fair = (max_len / (rem_after + 1)).max(1);
            match rng.random_range(0..4u8) {
                0 => rng.random_range(1..=max_len.min(8)),
                1 => rng.random_range(1..=fair),
                _ => rng.random_range(1..=max_len.min(fair.saturating_mul(2).max(1))),
            }
        };
        let p_last = cur + len_lbas - 1;
        let type_guid = if Some(i) == meta_idx {
            FERRAID_META_TYPE_GUID_BYTES
        } else {
            TYPES[rng.random_range(0..TYPES.len())]
        };
        let name = match rng.random_range(0..5u8) {
            0 => String::new(),
            1 => format!("p-{part_num}"),
            2 => format!("fuzz-part-{i}-slot-{part_num}"),
            3 => "a".repeat(36),
            _ => format!("long-gpt-partition-name-over-36-chars-{part_num}-tail"),
        };
        parts.push(GptPartition {
            part_num,
            type_guid,
            part_uuid: rand_unique_gpt_uuid(rng, &mut used_uuids),
            first_lba: cur,
            last_lba: p_last,
            attributes: if rng.random_bool(0.5) {
                rng.random::<u64>()
            } else {
                0
            },
            name,
        });
        if i + 1 < n_parts {
            let after = p_last + 1;
            let room = (span_end - after + 1) - rem_after;
            cur = after + profile.inner_gap(rng, lbs, room);
        }
    }
    parts
}

/// Independent reference oracle for `plan_append_meta_partition` slack feasibility.
/// Returns `(has_1m_aligned_window, has_4k_aligned_ge_8k_window)`.
fn oracle_meta_gap_availability(table: &GptTable) -> (bool, bool) {
    let lbs = table.logical_bs;
    let mut occ: Vec<(u64, u64)> = table
        .partitions
        .iter()
        .map(|p| (p.first_lba * lbs, (p.last_lba + 1) * lbs))
        .collect();
    occ.sort_unstable();

    let mut gaps = Vec::new();
    let mut cur = table.first_usable_lba * lbs;
    let usable_end = (table.last_usable_lba + 1) * lbs;
    for (s, e) in occ {
        if s > cur {
            gaps.push((cur, s));
        }
        cur = cur.max(e);
    }
    if usable_end > cur {
        gaps.push((cur, usable_end));
    }

    let has_1m = gaps.iter().any(|&(s, e)| {
        (e - (e % GPT_ALIGN_1MIB))
            .checked_sub(DEFAULT_META_PARTITION_BYTES)
            .is_some_and(|st| st >= s)
    });
    let has_4k = gaps.iter().any(|&(s, e)| {
        let a_start = s.next_multiple_of(GPT_ALIGN_4KIB);
        let a_end = e - (e % GPT_ALIGN_4KIB);
        a_end
            .checked_sub(a_start)
            .is_some_and(|avail| avail >= CONFIG_MIN_BYTES)
    });
    (has_1m, has_4k)
}

fn stamp_partition_payloads(img: &mut [u8], table: &GptTable, rng: &mut rand_chacha::ChaCha8Rng) {
    use rand::RngCore;

    let lbs = table.logical_bs;
    for p in &table.partitions {
        let start = p.start_bytes(lbs) as usize;
        let len = p.len_bytes(lbs) as usize;
        let end = start + len;
        let head = len.min(4096);
        rng.fill_bytes(&mut img[start..start + head]);
        img[start] |= 0x01;
        if len > 4096 {
            let tail = (len - 4096).min(4096);
            rng.fill_bytes(&mut img[end - tail..end]);
            img[end - 1] |= 0x80;
        }
        if len > 12288 {
            let mid = start + len / 2;
            let mid_len = (end - mid).min(512);
            rng.fill_bytes(&mut img[mid..mid + mid_len]);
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

fn fuzz_plan_append_meta(seed: u64, rng: &mut rand_chacha::ChaCha8Rng) {
    use rand::Rng;
    use std::collections::BTreeSet;

    let mut seen_zero_parts = [0usize; 2];
    let mut appended_1m = [0usize; 2];
    let mut appended_4k_slack = [0usize; 2];
    let mut rejected_existing_meta = [0usize; 2];
    let mut rejected_no_slack = [0usize; 2];
    let mut file_roundtrips = [0usize; 2];
    let mut backup_hdr_corrupt = [0usize; 2];
    let mut backup_ent_corrupt = [0usize; 2];

    for iter in 0..192usize {
        let lbs_idx = iter & 1;
        let lbs = if lbs_idx == 0 { 512u64 } else { 4096u64 };
        let profile = ALL_GPT_PROFILES[(iter >> 1) & 3];
        let n_parts = if iter < 8 {
            0
        } else {
            rng.random_range(0..16usize)
        };
        if n_parts == 0 {
            seen_zero_parts[lbs_idx] += 1;
        }

        let dev_len = match rng.random_range(0..5u8) {
            0 => {
                let min_lbas = 2 + (16384 / lbs) * 2 + 2;
                (min_lbas + rng.random_range(24..=256u64)) * lbs
            }
            1 => (rng.random_range(2..=5u64) << 20) + rng.random_range(1..=127u64) * lbs,
            2 => (rng.random_range(2..=4u64) << 20) + rng.random_range(1..lbs),
            _ => rng.random_range(2..=6u64) << 20,
        };

        let (total_lbas, array_lbas, first_usable, last_usable) =
            standard_gpt_bounds(dev_len, lbs).unwrap();
        let backup_lba = total_lbas - 1;
        let backup_entries_lba = backup_lba - array_lbas;
        let force_meta = n_parts > 0 && rng.random_bool(0.22);

        let specs = gen_fuzz_partitions(
            rng,
            first_usable,
            last_usable,
            lbs,
            n_parts,
            profile,
            force_meta,
        );
        let disk_guid = rand_gpt_uuid(rng);
        let mut img = vec![0u8; dev_len as usize];
        let initial = write_gpt_to_slice(&mut img, lbs, disk_guid, &specs)
            .unwrap_or_else(|e| panic!("seed={seed:#x} iter={iter}: write_gpt_to_slice: {e:#}"));

        assert_eq!(
            read_gpt_at_from(&img, dev_len, lbs, 1).unwrap(),
            Some(initial.clone())
        );
        assert_eq!(
            read_gpt_at_from(&img, dev_len, lbs, backup_lba).unwrap(),
            Some(initial.clone())
        );
        let probed = probe_gpt_from(&img, dev_len, lbs).unwrap();
        assert!(probed.primary_sig && probed.backup_sig && probed.table.as_ref() == Some(&initial));

        stamp_partition_payloads(&mut img, &initial, rng);
        let usable_start = (first_usable * lbs) as usize;
        let usable_end = ((last_usable + 1) * lbs) as usize;
        let usable_before = img[usable_start..usable_end].to_vec();

        let (has_1m, has_4k) = oracle_meta_gap_availability(&initial);
        let plan_res = plan_append_meta_partition(&initial, "fuzzpool");

        if force_meta {
            assert!(
                plan_res.is_err(),
                "seed={seed:#x} iter={iter}: existing meta must reject"
            );
            rejected_existing_meta[lbs_idx] += 1;
            continue;
        }
        if !has_4k {
            assert!(
                plan_res.is_err(),
                "seed={seed:#x} iter={iter}: no >= 8 KiB 4K-aligned gap must reject (lbs={lbs})"
            );
            rejected_no_slack[lbs_idx] += 1;
            continue;
        }

        let appended = plan_res
            .unwrap_or_else(|e| panic!("seed={seed:#x} iter={iter}: expected append Ok: {e:#}"));
        assert_eq!(appended.all_partitions.len(), initial.partitions.len() + 1);
        assert_eq!(appended.meta.type_guid, FERRAID_META_TYPE_GUID_BYTES);
        assert_ne!(appended.meta.part_uuid, [0u8; 16]);

        let used_slots: BTreeSet<u32> = initial.partitions.iter().map(|p| p.part_num).collect();
        let expected_slot = (1..=GPT_ENTRY_COUNT)
            .find(|s| !used_slots.contains(s))
            .unwrap();
        assert_eq!(appended.meta.part_num, expected_slot);
        assert!(appended.meta.first_lba >= first_usable && appended.meta.last_lba <= last_usable);
        assert_eq!(appended.meta.start_bytes(lbs) % GPT_ALIGN_4KIB, 0);
        assert!(
            appended.meta.len_bytes(lbs) >= CONFIG_MIN_BYTES
                && appended.meta.len_bytes(lbs) <= DEFAULT_META_PARTITION_BYTES
                && appended.meta.len_bytes(lbs).is_multiple_of(GPT_ALIGN_4KIB)
        );

        if has_1m {
            assert_eq!(appended.meta.start_bytes(lbs) % GPT_ALIGN_1MIB, 0);
            assert_eq!(appended.meta.len_bytes(lbs), DEFAULT_META_PARTITION_BYTES);
            appended_1m[lbs_idx] += 1;
        } else {
            appended_4k_slack[lbs_idx] += 1;
        }

        for orig in &initial.partitions {
            assert!(
                appended.meta.last_lba < orig.first_lba || appended.meta.first_lba > orig.last_lba,
                "seed={seed:#x} iter={iter}: appended meta overlaps part {}",
                orig.part_num
            );
            assert_eq!(
                appended
                    .all_partitions
                    .iter()
                    .find(|p| p.part_num == orig.part_num),
                Some(orig)
            );
        }
        assert!(
            appended
                .all_partitions
                .windows(2)
                .all(|w| w[0].part_num < w[1].part_num)
        );

        let updated =
            write_gpt_to_slice(&mut img, lbs, initial.disk_guid, &appended.all_partitions)
                .unwrap_or_else(|e| {
                    panic!("seed={seed:#x} iter={iter}: rewrite GPT failed: {e:#}")
                });
        assert_eq!(updated.disk_guid, initial.disk_guid);
        assert_eq!(
            read_gpt_at_from(&img, dev_len, lbs, 1).unwrap(),
            Some(updated.clone())
        );
        assert_eq!(
            read_gpt_at_from(&img, dev_len, lbs, backup_lba).unwrap(),
            Some(updated.clone())
        );
        for orig in &initial.partitions {
            assert_eq!(
                updated.find_by_part_uuid(orig.part_uuid_guid()),
                Some(orig),
                "seed={seed:#x} iter={iter}: existing partition not preserved verbatim"
            );
        }
        assert_eq!(
            &img[usable_start..usable_end],
            usable_before.as_slice(),
            "seed={seed:#x} iter={iter}: GPT rewrite mutated usable payload bytes"
        );
        assert!(plan_append_meta_partition(&updated, "fuzzpool").is_err());

        if (iter >> 1).is_multiple_of(12) {
            let tmp = temp_disk(dev_len);
            let f_written = write_gpt_layout(
                tmp.as_file(),
                dev_len,
                lbs,
                initial.disk_guid,
                &appended.all_partitions,
            )
            .unwrap();
            assert_eq!(
                read_gpt(tmp.as_file(), dev_len, lbs).unwrap(),
                Some(f_written)
            );
            file_roundtrips[lbs_idx] += 1;
        }

        // Primary CRC corruption falls back to backup; corrupting backup header or entries -> None.
        let mut corrupt_img = img;
        corrupt_img[lbs as usize + 24] ^= 0x01;
        assert!(
            read_gpt_at_from(&corrupt_img, dev_len, lbs, 1)
                .unwrap()
                .is_none()
        );
        assert_eq!(
            read_gpt_from(&corrupt_img, dev_len, lbs).unwrap(),
            Some(updated)
        );
        if (iter >> 1) & 1 == 0 {
            corrupt_img[(backup_lba * lbs) as usize + 24] ^= 0x01;
            backup_hdr_corrupt[lbs_idx] += 1;
        } else {
            corrupt_img[(backup_entries_lba * lbs) as usize + 10] ^= 0xFF;
            backup_ent_corrupt[lbs_idx] += 1;
        }
        assert!(read_gpt_from(&corrupt_img, dev_len, lbs).unwrap().is_none());
    }

    // Seeded edge case: full 128-slot GPT must fail closed on plan_append_meta_partition.
    for lbs in [512u64, 4096u64] {
        let dev_len = 4u64 << 20;
        let (_, _, first_usable, last_usable) = standard_gpt_bounds(dev_len, lbs).unwrap();
        let mut used_uuids = BTreeSet::new();
        let full_parts: Vec<GptPartition> = (0..GPT_ENTRY_COUNT)
            .map(|i| GptPartition {
                part_num: i + 1,
                type_guid: LINUX_FILESYSTEM_TYPE_GUID_BYTES,
                part_uuid: rand_unique_gpt_uuid(rng, &mut used_uuids),
                first_lba: first_usable + u64::from(i) * 2,
                last_lba: first_usable + u64::from(i) * 2 + 1,
                attributes: 0,
                name: format!("slot-{}", i + 1),
            })
            .collect();
        let mut img = vec![0u8; dev_len as usize];
        let tbl = write_gpt_to_slice(&mut img, lbs, rand_gpt_uuid(rng), &full_parts).unwrap();
        assert!(tbl.partitions.last().unwrap().last_lba < last_usable);
        assert!(plan_append_meta_partition(&tbl, "fullpool").is_err());
    }

    for i in 0..2 {
        assert!(seen_zero_parts[i] > 0 && file_roundtrips[i] > 0);
        assert!(appended_1m[i] > 0 && appended_4k_slack[i] > 0);
        assert!(rejected_existing_meta[i] > 0 && rejected_no_slack[i] > 0);
        assert!(backup_hdr_corrupt[i] > 0 && backup_ent_corrupt[i] > 0);
    }
}

fn fuzz_plan_member_gpt(seed: u64, rng: &mut rand_chacha::ChaCha8Rng) {
    use rand::Rng;

    let mut fresh_ok = [0usize; 2];
    let mut fresh_err = [0usize; 2];
    for iter in 0..64usize {
        let lbs_idx = iter & 1;
        let lbs = if lbs_idx == 0 { 512u64 } else { 4096u64 };
        let role = if rng.random_bool(0.5) {
            MemberRole::Data
        } else {
            MemberRole::Parity
        };
        let has_config = rng.random_bool(0.5);
        let reserve_tail_bytes = match rng.random_range(0..6u8) {
            0 => 0,
            1 => DEFAULT_META_PARTITION_BYTES,
            2 => 2 * DEFAULT_META_PARTITION_BYTES,
            3 => 4096,
            4 => u64::MAX - (u64::MAX % GPT_ALIGN_1MIB),
            _ => u64::MAX,
        };
        let dev_len = match rng.random_range(0..7u8) {
            0 => 0,
            1 => rng.random_range(1..(2 << 20)),
            2 => (2 << 20) + rng.random_range(0..=(40 * lbs)),
            3 => (3 << 20) + rng.random_range(0..=(40 * lbs)),
            4 => rng.random_range(4..=64u64) << 20,
            5 => 1u64 << 50,
            _ => u64::MAX,
        };

        match plan_member_gpt(
            dev_len,
            lbs,
            role,
            "fuzz-payload",
            "fuzz",
            has_config,
            reserve_tail_bytes,
        ) {
            Ok(planned) => {
                fresh_ok[lbs_idx] += 1;
                let (_, _, first_u, last_u) = standard_gpt_bounds(dev_len, lbs).unwrap();
                assert!(planned.payload.first_lba >= first_u && planned.payload.last_lba <= last_u);
                assert_eq!(planned.payload.start_bytes(lbs), GPT_ALIGN_1MIB);
                assert!(
                    planned.payload.len_bytes(lbs) > 0
                        && planned
                            .payload
                            .len_bytes(lbs)
                            .is_multiple_of(GPT_ALIGN_1MIB)
                );
                if has_config {
                    let meta = planned.meta.as_ref().expect("has_config must plan meta");
                    assert_eq!(meta.first_lba, planned.payload.last_lba + 1);
                    assert!(meta.last_lba <= last_u);
                    assert!(
                        meta.len_bytes(lbs) >= DEFAULT_META_PARTITION_BYTES
                            && meta.len_bytes(lbs).is_multiple_of(GPT_ALIGN_1MIB)
                    );
                } else {
                    assert!(planned.meta.is_none());
                }
            }
            Err(_) => {
                fresh_err[lbs_idx] += 1;
                let tail = if has_config {
                    reserve_tail_bytes.max(DEFAULT_META_PARTITION_BYTES)
                } else {
                    reserve_tail_bytes
                };
                let should_fail = !tail.is_multiple_of(GPT_ALIGN_1MIB)
                    || standard_gpt_bounds(dev_len, lbs).is_err()
                    || {
                        let (_, _, _, last_u) = standard_gpt_bounds(dev_len, lbs).unwrap();
                        let usable_end = (last_u + 1) * lbs;
                        let tail_end = usable_end - (usable_end % GPT_ALIGN_1MIB);
                        tail_end
                            .checked_sub(tail)
                            .is_none_or(|pe| pe <= GPT_ALIGN_1MIB)
                    };
                assert!(
                    should_fail,
                    "seed={seed:#x} phase2 iter={iter}: unexpected Err (dev_len={dev_len}, lbs={lbs}, has_config={has_config}, tail={reserve_tail_bytes})"
                );
            }
        }
    }
    for i in 0..2 {
        assert!(fresh_ok[i] > 0 && fresh_err[i] > 0);
    }
}

fn fuzz_structural_mutations(seed: u64, rng: &mut rand_chacha::ChaCha8Rng) {
    use rand::Rng;

    let mut mut_overlap_lba = [0usize; 2];
    let mut mut_oob_lba = [0usize; 2];
    let mut mut_zero_or_dup_guid = [0usize; 2];
    let mut mut_bad_header = [0usize; 2];
    let mut mut_writer_reject = [0usize; 2];
    let mut extended_header_ok = [0usize; 2];

    for iter in 0..198usize {
        let lbs_idx = iter & 1;
        let lbs = if lbs_idx == 0 { 512u64 } else { 4096u64 };
        let dev_len = (rng.random_range(3..=5u64) << 20) + rng.random_range(0..=15u64) * lbs;
        let (total_lbas, array_lbas, first_usable, last_usable) =
            standard_gpt_bounds(dev_len, lbs).unwrap();
        let backup_lba = total_lbas - 1;
        let backup_entries_lba = backup_lba - array_lbas;
        let n_parts = rng.random_range(2..16usize);
        let specs = gen_fuzz_partitions(
            rng,
            first_usable,
            last_usable,
            lbs,
            n_parts,
            GptGapProfile::Standard,
            false,
        );
        let disk_guid = rand_gpt_uuid(rng);
        let mut base_img = vec![0u8; dev_len as usize];
        let base_table = write_gpt_to_slice(&mut base_img, lbs, disk_guid, &specs).unwrap();
        stamp_partition_payloads(&mut base_img, &base_table, rng);

        // Positive control: extended valid header_size (92 < sz <= lbs) parses on both 512 B & 4Kn.
        if iter.is_multiple_of(15) {
            let mut ext_img = base_img.clone();
            let ext_sz = if lbs == 512 { 128u32 } else { 512u32 };
            mutate_slice_header_rechecksum(&mut ext_img, lbs, 1, Some(ext_sz as usize), |hdr| {
                hdr[12..16].copy_from_slice(&ext_sz.to_le_bytes());
            });
            assert_eq!(
                read_gpt_at_from(&ext_img, dev_len, lbs, 1).unwrap(),
                Some(base_table.clone()),
                "seed={seed:#x} phase3 iter={iter}: extended header_size={ext_sz} must parse"
            );
            extended_header_ok[lbs_idx] += 1;
        }

        let target_primary = rng.random_bool(0.5);
        let hdr_lba = if target_primary { 1 } else { backup_lba };
        let ent_lba = if target_primary {
            2
        } else {
            backup_entries_lba
        };
        let mut img = base_img;
        let kind = iter % 11;

        match kind {
            // 0: Overlapping partition LBAs (boundary-touching, deeper, or out-of-slot-order).
            0 => {
                mut_overlap_lba[lbs_idx] += 1;
                let mut bad = base_table.partitions.clone();
                let a = rng.random_range(0..bad.len());
                let mut b = rng.random_range(0..bad.len());
                if b == a {
                    b = (a + 1) % bad.len();
                }
                let (lo, hi) = if bad[a].first_lba <= bad[b].first_lba {
                    (a, b)
                } else {
                    (b, a)
                };
                bad[lo].last_lba = if rng.random_bool(0.5) {
                    bad[hi].first_lba
                } else {
                    bad[hi].last_lba
                };
                assert_writer_rejects_and_write_raw(
                    &mut img, lbs, disk_guid, hdr_lba, ent_lba, &bad,
                );
            }
            // 1: Partition OOB or inverted LBAs (incl. u64::MAX overflow probes).
            1 => {
                mut_oob_lba[lbs_idx] += 1;
                let mut bad = base_table.partitions.clone();
                let idx = rng.random_range(0..bad.len());
                match rng.random_range(0..5u8) {
                    0 => bad[idx].first_lba = first_usable - 1,
                    1 => bad[idx].last_lba = last_usable + 1,
                    2 => bad[idx].last_lba = u64::MAX,
                    3 => {
                        bad[idx].first_lba = 0;
                        bad[idx].last_lba = u64::MAX;
                    }
                    _ => {
                        let f = bad[idx].first_lba.max(first_usable + 1);
                        bad[idx].first_lba = f;
                        bad[idx].last_lba = f - 1;
                    }
                }
                assert_writer_rejects_and_write_raw(
                    &mut img, lbs, disk_guid, hdr_lba, ent_lba, &bad,
                );
            }
            // 2: All-zero partition GUID on a populated entry.
            2 => {
                mut_zero_or_dup_guid[lbs_idx] += 1;
                let mut bad = base_table.partitions.clone();
                let idx = rng.random_range(0..bad.len());
                bad[idx].part_uuid = [0u8; 16];
                assert_writer_rejects_and_write_raw(
                    &mut img, lbs, disk_guid, hdr_lba, ent_lba, &bad,
                );
            }
            // 3: Duplicate partition GUID across two disjoint partitions.
            3 => {
                mut_zero_or_dup_guid[lbs_idx] += 1;
                let mut bad = base_table.partitions.clone();
                let a = rng.random_range(0..bad.len());
                let mut b = rng.random_range(0..bad.len());
                if b == a {
                    b = (a + 1) % bad.len();
                }
                bad[b].part_uuid = bad[a].part_uuid;
                assert_writer_rejects_and_write_raw(
                    &mut img, lbs, disk_guid, hdr_lba, ent_lba, &bad,
                );
            }
            // 4: Invalid header_size (< 92 or > lbs or u32::MAX) with recomputed CRC.
            4 => {
                mut_bad_header[lbs_idx] += 1;
                let bad_sizes = [0u32, 1, 16, 91, lbs as u32 + 1, lbs as u32 + 4, u32::MAX];
                let bad_sz = bad_sizes[rng.random_range(0..bad_sizes.len())];
                let crc_len = if bad_sz >= 20 && u64::from(bad_sz) <= lbs {
                    bad_sz as usize
                } else {
                    GPT_HEADER_SIZE as usize
                };
                mutate_slice_header_rechecksum(&mut img, lbs, hdr_lba, Some(crc_len), |hdr| {
                    hdr[12..16].copy_from_slice(&bad_sz.to_le_bytes());
                });
            }
            // 5: Bad revision or non-zero header reserved bytes.
            5 => {
                mut_bad_header[lbs_idx] += 1;
                if rng.random_bool(0.5) {
                    let revs = [0u32, 0x0001_0001, 0x0002_0000, u32::MAX];
                    let rev = revs[rng.random_range(0..revs.len())];
                    mutate_slice_header_rechecksum(&mut img, lbs, hdr_lba, None, |hdr| {
                        hdr[8..12].copy_from_slice(&rev.to_le_bytes());
                    });
                } else {
                    let byte_off = 20 + rng.random_range(0..4usize);
                    let mask = rng.random_range(1..=255u8);
                    mutate_slice_header_rechecksum(&mut img, lbs, hdr_lba, None, |hdr| {
                        hdr[byte_off] = mask;
                    });
                }
            }
            // 6: Bad my_lba or bad alternate_lba.
            6 => {
                mut_oob_lba[lbs_idx] += 1;
                if rng.random_bool(0.4) {
                    let bad_my = [0, if target_primary { backup_lba } else { 1 }, u64::MAX]
                        [rng.random_range(0..3usize)];
                    mutate_slice_header_rechecksum(&mut img, lbs, hdr_lba, None, |hdr| {
                        hdr[24..32].copy_from_slice(&bad_my.to_le_bytes());
                    });
                } else {
                    let bad_alt = if target_primary {
                        let c = [0, 1, first_usable, last_usable, total_lbas, u64::MAX];
                        c[rng.random_range(0..c.len())]
                    } else {
                        let c = [0, 2, backup_lba, total_lbas, u64::MAX];
                        c[rng.random_range(0..c.len())]
                    };
                    mutate_slice_header_rechecksum(&mut img, lbs, hdr_lba, None, |hdr| {
                        hdr[32..40].copy_from_slice(&bad_alt.to_le_bytes());
                    });
                }
            }
            // 7: Invalid header usable LBA bounds (inverted / OOB / overflow).
            7 => {
                mut_oob_lba[lbs_idx] += 1;
                let (bf, bl) = [
                    (0, last_usable),
                    (1, last_usable),
                    (last_usable, first_usable),
                    (first_usable, total_lbas),
                    (u64::MAX, u64::MAX),
                ][rng.random_range(0..5usize)];
                mutate_slice_header_rechecksum(&mut img, lbs, hdr_lba, None, |hdr| {
                    hdr[40..48].copy_from_slice(&bf.to_le_bytes());
                    hdr[48..56].copy_from_slice(&bl.to_le_bytes());
                });
            }
            // 8: Invalid num_entries / entry_size / array-bytes overflow / cap.
            8 => {
                mut_bad_header[lbs_idx] += 1;
                let (ne, es) = [
                    (0u32, GPT_ENTRY_SIZE),
                    (GPT_ENTRY_COUNT, 0u32),
                    (GPT_ENTRY_COUNT, 64u32),
                    (GPT_ENTRY_COUNT, 192u32),
                    ((MAX_ENTRY_ARRAY_BYTES / 128) as u32 + 1, 128u32),
                    (u32::MAX, 1u32 << 31),
                ][rng.random_range(0..6usize)];
                mutate_slice_header_rechecksum(&mut img, lbs, hdr_lba, None, |hdr| {
                    hdr[80..84].copy_from_slice(&ne.to_le_bytes());
                    hdr[84..88].copy_from_slice(&es.to_le_bytes());
                });
            }
            // 9: Entry array LBA overlap or overflow (CRC-valid where in-bounds).
            9 => {
                mut_oob_lba[lbs_idx] += 1;
                if rng.random_bool(0.5) {
                    let bad_entry_lba = if target_primary {
                        first_usable - 1
                    } else {
                        last_usable
                    };
                    write_slice_entries_rechecksum(&mut img, lbs, hdr_lba, bad_entry_lba, &[]);
                } else {
                    let bad_entry_lba =
                        [0, hdr_lba, total_lbas, u64::MAX - 1][rng.random_range(0..4usize)];
                    mutate_slice_header_rechecksum(&mut img, lbs, hdr_lba, None, |hdr| {
                        hdr[72..80].copy_from_slice(&bad_entry_lba.to_le_bytes());
                    });
                }
            }
            // 10: Writer-only structural rejects (bad part_num, dup part_num, zero type_guid).
            _ => {
                mut_writer_reject[lbs_idx] += 1;
                let mut bad = base_table.partitions.clone();
                match rng.random_range(0..4u8) {
                    0 => bad[0].part_num = 0,
                    1 => bad[0].part_num = GPT_ENTRY_COUNT + 1,
                    2 => bad[1].part_num = bad[0].part_num,
                    _ => bad[0].type_guid = [0u8; 16],
                }
                let snap = img.clone();
                assert!(write_gpt_to_slice(&mut img, lbs, disk_guid, &bad).is_err());
                assert_eq!(img, snap, "failed write must leave image untouched");
                continue;
            }
        }

        assert!(
            read_gpt_at_from(&img, dev_len, lbs, hdr_lba)
                .unwrap()
                .is_none(),
            "seed={seed:#x} phase3 iter={iter} kind={kind} lbs={lbs}: invalid GPT must fail closed"
        );
        if target_primary {
            assert_eq!(
                read_gpt_from(&img, dev_len, lbs).unwrap(),
                Some(base_table.clone()),
                "seed={seed:#x} phase3 iter={iter} kind={kind}: must fall back cleanly to backup"
            );
        }
        let other_lba = if target_primary { backup_lba } else { 1 };
        mutate_slice_header_rechecksum(&mut img, lbs, other_lba, None, |hdr| {
            hdr[20] = 0xFF;
        });
        assert!(read_gpt_from(&img, dev_len, lbs).unwrap().is_none());
    }

    for i in 0..2 {
        assert!(mut_overlap_lba[i] > 0 && mut_oob_lba[i] > 0);
        assert!(mut_zero_or_dup_guid[i] > 0 && mut_bad_header[i] > 0);
        assert!(mut_writer_reject[i] > 0 && extended_header_ok[i] > 0);
    }
}

#[test]
fn gpt_planner_and_structural_mutation_fuzz() {
    use rand_chacha::ChaCha8Rng;
    use rand_chacha::rand_core::SeedableRng;

    let seed = gpt_fuzz_seed();
    let mut rng = ChaCha8Rng::seed_from_u64(seed);

    fuzz_plan_append_meta(seed, &mut rng);
    fuzz_plan_member_gpt(seed, &mut rng);
    fuzz_structural_mutations(seed, &mut rng);
}
