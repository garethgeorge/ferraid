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

    // 2. Mutated valid GPT round-trip + backup header fallback check.
    let mut u = Unstructured::new(data);
    let lbs = if u.arbitrary().unwrap_or(true) {
        512u64
    } else {
        4096u64
    };
    let total_lbas = if lbs == 512 { 1024u64 } else { 128u64 };
    let buf_len = (total_lbas * lbs) as usize;
    let mut disk = vec![0u8; buf_len];

    let mut disk_guid = [0u8; 16];
    for b in &mut disk_guid {
        *b = u.arbitrary().unwrap_or(0x42);
    }
    if disk_guid == [0u8; 16] {
        disk_guid[0] = 1;
    }

    let first_usable = if lbs == 512 { 64u64 } else { 16u64 };
    let last_usable = total_lbas - first_usable;
    let part_uuid = [0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88, 1, 2, 3, 4, 5, 6, 7, 8];
    let p = GptPartition {
        part_num: 1,
        type_guid: LINUX_DATA_GUID,
        part_uuid,
        first_lba: first_usable,
        last_lba: first_usable + 8.min(last_usable - first_usable),
        attributes: 0,
        name: "data".to_string(),
    };
    if let Ok(written) = write_gpt_to_slice(&mut disk, lbs, disk_guid, &[p]) {
        // Optional mutation of primary header/bytes (backup fallback must keep valid GPT readable
        // when only primary LBA 1 is corrupted).
        let corrupt_primary_only = u.arbitrary().unwrap_or(false);
        if corrupt_primary_only {
            let lba1 = lbs as usize;
            disk[lba1] ^= 0xFF;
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
            let _ = read_gpt_from(disk.as_slice(), disk.len() as u64, lbs);
            let _ = probe_gpt_from(disk.as_slice(), disk.len() as u64, lbs);
        }
    }
});
