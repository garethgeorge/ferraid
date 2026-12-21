#![no_main]

use arbitrary::Unstructured;
use ferraid_datapath::disk::gpt::{
    GptPartition, read_gpt_at_from, read_gpt_from, probe_gpt_from, write_gpt_to_slice,
};
use libfuzzer_sys::fuzz_target;

const LINUX_DATA_GUID: [u8; 16] = [
    0xAF, 0x3D, 0xC6, 0x0F, 0x83, 0x84, 0x72, 0x47, 0x8E, 0x79, 0x3D, 0x69, 0xD8, 0x47, 0x7D, 0xE4,
];

fuzz_target!(|data: &[u8]| {
    // 1. Direct parse on raw arbitrary bytes at both 512 B and 4096 B sector sizes.
    for lbs in [512u64, 4096u64] {
        let len = data.len() as u64;
        let _ = read_gpt_from(data, len, lbs);
        let _ = probe_gpt_from(data, len, lbs);
        let _ = read_gpt_at_from(data, len, lbs, 1);
    }

    // 2. Mutated valid GPT round-trip + backup header/entry fallback check.
    let mut u = Unstructured::new(data);
    let lbs = if u.int_in_range(0..=1u8).unwrap_or(0) == 0 {
        512u64
    } else {
        4096u64
    };
    let total_lbas = if lbs == 512 { 1024u64 } else { 128u64 };
    let array_lbas = (128u64 * 128u64) / lbs;
    let buf_len = (total_lbas * lbs) as usize;
    let mut disk = vec![0u8; buf_len];

    let mut disk_guid = [0u8; 16];
    for b in &mut disk_guid {
        *b = u.arbitrary().unwrap_or(0x42);
    }
    if disk_guid == [0u8; 16] {
        disk_guid[0] = 1;
    }

    let first_usable = 2 + array_lbas;
    let last_usable = total_lbas - 2 - array_lbas;
    let n_parts = u.int_in_range(0..=4usize).unwrap_or(0);
    let mut parts = Vec::with_capacity(n_parts);
    let mut cur = first_usable;
    for i in 0..n_parts {
        let span = u.int_in_range(1..=8u64).unwrap_or(1);
        let start = cur;
        let end = (start + span - 1).min(last_usable);
        cur = end + 1;
        let mut part_uuid = [0u8; 16];
        for b in &mut part_uuid {
            *b = u.arbitrary().unwrap_or(0x11);
        }
        part_uuid[15] = (i + 1) as u8;
        let attributes: u64 = u.arbitrary().unwrap_or(0);
        let name_len = u.int_in_range(0..=48usize.min(u.len())).unwrap_or(0);
        let name_bytes = u.bytes(name_len).unwrap_or(&[]);
        let name = String::from_utf8_lossy(name_bytes).into_owned();
        parts.push(GptPartition {
            part_num: (i + 1) as u32,
            type_guid: LINUX_DATA_GUID,
            part_uuid,
            first_lba: start,
            last_lba: end,
            attributes,
            name,
        });
    }
    let written = write_gpt_to_slice(&mut disk, lbs, disk_guid, &parts)
        .expect("valid geometry GPT write succeeds");

    let corrupt_primary_only = u.arbitrary().unwrap_or(false);
    if corrupt_primary_only {
        // Corrupt a fuzzer-chosen byte anywhere across the primary header + primary entry array.
        let primary_start = lbs as usize;
        let primary_end = ((2 + array_lbas) * lbs) as usize;
        let off = u
            .int_in_range(primary_start..=(primary_end - 1))
            .unwrap_or(primary_start);
        let mask = u.int_in_range(1..=255u8).unwrap_or(0xFF);
        disk[off] ^= mask;
        let recovered = read_gpt_from(disk.as_slice(), disk.len() as u64, lbs)
            .expect("backup fallback must parse intact backup GPT")
            .expect("backup GPT present");
        assert_eq!(recovered.disk_guid, written.disk_guid);
        assert_eq!(recovered.partitions, written.partitions);
    } else {
        let flips = u.int_in_range(0..=4usize).unwrap_or(0);
        for _ in 0..flips {
            let off = u.int_in_range(0..=(buf_len - 1)).unwrap_or(0);
            disk[off] ^= u.arbitrary().unwrap_or(0xFF);
        }
        let got = read_gpt_from(disk.as_slice(), disk.len() as u64, lbs);
        if flips == 0 {
            let roundtrip = got
                .expect("uncorrupted GPT parses")
                .expect("uncorrupted GPT present");
            assert_eq!(roundtrip.disk_guid, written.disk_guid);
            assert_eq!(roundtrip.partitions, written.partitions);
        }
        let _ = probe_gpt_from(disk.as_slice(), disk.len() as u64, lbs);
    }
});
