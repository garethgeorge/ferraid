//! Pure-Rust UEFI GPT reader, writer, validator, and Ferraid layout planners.
//!
//! Implements Design 01 §2.1 & §2.2 with zero external crates:
//! - Table-driven IEEE 802.3 CRC32 (polynomial `0xEDB8_8320`)
//! - Protective MBR (LBA 0) + Primary GPT (LBA 1..) + Backup GPT (last LBAs)
//! - Exact `ParityMeta` Variant A (16 MiB tail Partition 2), matching fresh
//!   blank data disk GPT (`data_p1_len == parity_p1_len`), and Variant B
//!   (head Partition 2 at `LBA 40..=2047` on 512 B or `LBA 6..=255` on 4Kn)
//! - Safe `BLKRRPART` partition-table reread helper (no-op on regular files)

use std::collections::BTreeSet;
use std::fs::File;
use std::io::Read;
use std::os::unix::fs::{FileExt, FileTypeExt};
use std::os::unix::io::AsRawFd;

use anyhow::{Context, Result, bail, ensure};
use ferraid_common::layout::align_down;
use ferraid_common::meta_region::{
    FERRAID_META_TYPE_GUID_BYTES, FERRAID_PARITY_TYPE_GUID_BYTES, PARITY_META_TAIL_BYTES,
    format_gpt_guid,
};

/// Standard UEFI GPT signature (`"EFI PART"`).
pub const GPT_SIGNATURE: [u8; 8] = *b"EFI PART";

/// UEFI GPT revision 1.0 (`0x0001_0000`).
pub const GPT_REVISION_1_0: u32 = 0x0001_0000;

/// Standard UEFI GPT header size in bytes.
pub const GPT_HEADER_SIZE: u32 = 92;

/// Standard UEFI GPT partition entry size in bytes.
pub const GPT_ENTRY_SIZE: u32 = 128;

/// Standard UEFI GPT partition entry count (`128 * 128 = 16 KiB`).
pub const GPT_ENTRY_COUNT: u32 = 128;

/// Standard 1 MiB partition alignment boundary.
pub const GPT_ALIGN_1MIB: u64 = 1 << 20;

/// 4 KiB page / O_DIRECT alignment boundary.
pub const GPT_ALIGN_4KIB: u64 = 4096;

/// Maximum partition-entry array size accepted by [`read_gpt`] (4 MiB safety cap).
const MAX_ENTRY_ARRAY_BYTES: u64 = 4 << 20;

/// Linux filesystem data GPT partition type GUID (`0FC63DAF-8483-4772-8E79-3D69D8477DE4`).
pub const LINUX_FILESYSTEM_TYPE_GUID: &str = "0FC63DAF-8483-4772-8E79-3D69D8477DE4";

/// Mixed-endian on-disk UEFI GPT bytes for [`LINUX_FILESYSTEM_TYPE_GUID`].
pub const LINUX_FILESYSTEM_TYPE_GUID_BYTES: [u8; 16] = [
    0xAF, 0x3D, 0xC6, 0x0F, 0x83, 0x84, 0x72, 0x47, 0x8E, 0x79, 0x3D, 0x69, 0xD8, 0x47, 0x7D, 0xE4,
];

/// Linux `BLKRRPART` ioctl (`_IO(0x12, 95)`): instruct kernel to re-read partition table.
const BLKRRPART: libc::Ioctl = 0x125f;

// ---- IEEE 802.3 CRC32 (table-driven, zero external deps) -----------------

const CRC32_POLY: u32 = 0xEDB8_8320;

const fn make_crc32_table() -> [u32; 256] {
    let mut table = [0u32; 256];
    let mut i = 0usize;
    while i < 256 {
        let mut c = i as u32;
        let mut bit = 0;
        while bit < 8 {
            if (c & 1) != 0 {
                c = CRC32_POLY ^ (c >> 1);
            } else {
                c >>= 1;
            }
            bit += 1;
        }
        table[i] = c;
        i += 1;
    }
    table
}

const CRC32_TABLE: [u32; 256] = make_crc32_table();

/// Compute the IEEE 802.3 (Ethernet / UEFI GPT) CRC32 of `data`.
pub fn crc32_ieee(data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &b in data {
        let idx = ((crc ^ u32::from(b)) & 0xFF) as usize;
        crc = CRC32_TABLE[idx] ^ (crc >> 8);
    }
    !crc
}

/// Generate a fresh RFC 4122 v4 / variant 1 GUID in UEFI GPT mixed-endian byte
/// order using `/dev/urandom`.
pub fn generate_gpt_uuid() -> Result<[u8; 16]> {
    let mut raw = [0u8; 16];
    let mut f = File::open("/dev/urandom").context("open /dev/urandom")?;
    f.read_exact(&mut raw).context("read /dev/urandom")?;
    // In GPT mixed-endian layout, group 3 (bytes 6..8) is little-endian so the
    // high version byte sits at index 7; group 4 (bytes 8..10) is big-endian so
    // the variant byte sits at index 8.
    raw[7] = (raw[7] & 0x0F) | 0x40;
    raw[8] = (raw[8] & 0x3F) | 0x80;
    Ok(raw)
}

// ---- Public GPT types ----------------------------------------------------

/// One non-empty partition entry parsed from a UEFI GPT table.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GptPartition {
    /// 1-based GPT partition slot index (`1..=128` for standard tables).
    pub part_num: u32,
    /// PartitionTypeGUID in UEFI mixed-endian byte order.
    pub type_guid: [u8; 16],
    /// UniquePartitionGUID in UEFI mixed-endian byte order.
    pub part_uuid: [u8; 16],
    /// Starting LBA (inclusive).
    pub first_lba: u64,
    /// Ending LBA (inclusive, per UEFI spec).
    pub last_lba: u64,
    /// Decoded UTF-16LE partition name (up to 36 UTF-16 code units).
    pub name: String,
}

impl GptPartition {
    /// Number of logical blocks spanned by this partition.
    pub fn len_lbas(&self) -> u64 {
        self.last_lba - self.first_lba + 1
    }

    /// Byte offset of partition start for a disk with `logical_bs` bytes/sector.
    pub fn start_bytes(&self, logical_bs: u64) -> u64 {
        self.first_lba * logical_bs
    }

    /// Exact byte length of this partition for a disk with `logical_bs` bytes/sector.
    pub fn len_bytes(&self, logical_bs: u64) -> u64 {
        self.len_lbas() * logical_bs
    }

    /// Canonical lowercase hyphenated PartitionTypeGUID string.
    pub fn type_guid_str(&self) -> String {
        format_gpt_guid(&self.type_guid)
    }

    /// Canonical lowercase hyphenated UniquePartitionGUID string.
    pub fn part_uuid_str(&self) -> String {
        format_gpt_guid(&self.part_uuid)
    }
}

/// Specification for one partition entry passed to [`write_gpt_layout`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GptPartitionSpec {
    /// 1-based GPT partition slot number (`1..=128`).
    pub part_num: u32,
    /// PartitionTypeGUID in UEFI mixed-endian byte order.
    pub type_guid: [u8; 16],
    /// UniquePartitionGUID in UEFI mixed-endian byte order.
    pub part_uuid: [u8; 16],
    /// Starting LBA (inclusive).
    pub first_lba: u64,
    /// Ending LBA (inclusive).
    pub last_lba: u64,
    /// UEFI partition attribute bitmask (normally `0`).
    pub attributes: u64,
    /// Partition name (UTF-16LE encoded, truncated to 36 code units).
    pub name: String,
}

impl GptPartitionSpec {
    /// Number of logical blocks spanned by this partition spec.
    pub fn len_lbas(&self) -> u64 {
        self.last_lba - self.first_lba + 1
    }

    /// Byte offset of partition start for `logical_bs`.
    pub fn start_bytes(&self, logical_bs: u64) -> u64 {
        self.first_lba * logical_bs
    }

    /// Exact byte length of this partition spec for `logical_bs`.
    pub fn len_bytes(&self, logical_bs: u64) -> u64 {
        self.len_lbas() * logical_bs
    }
}

/// Validated UEFI GPT table read from or written to a disk.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GptTable {
    /// Logical sector size in bytes (`512` or `4096`).
    pub logical_bs: u64,
    /// DiskGUID in UEFI mixed-endian byte order.
    pub disk_guid: [u8; 16],
    /// First usable LBA for partitions (`34` on 512 B, `6` on 4Kn for 128 entries).
    pub first_usable_lba: u64,
    /// Last usable LBA for partitions (inclusive).
    pub last_usable_lba: u64,
    /// Non-empty partitions ordered by `part_num`.
    pub partitions: Vec<GptPartition>,
}

impl GptTable {
    /// Canonical lowercase hyphenated DiskGUID string.
    pub fn disk_guid_str(&self) -> String {
        format_gpt_guid(&self.disk_guid)
    }

    /// Look up a partition by its 1-based partition number.
    pub fn partition(&self, part_num: u32) -> Option<&GptPartition> {
        self.partitions.iter().find(|p| p.part_num == part_num)
    }

    /// Return all partitions carrying the given mixed-endian type GUID.
    pub fn find_by_type(&self, type_guid: &[u8; 16]) -> Vec<&GptPartition> {
        self.partitions
            .iter()
            .filter(|p| p.type_guid == *type_guid)
            .collect()
    }
}

// ---- Geometry helpers ----------------------------------------------------

fn validate_logical_bs(logical_bs: u64) -> Result<()> {
    ensure!(
        (512..=4096).contains(&logical_bs) && logical_bs.is_power_of_two(),
        "unsupported logical block size {logical_bs} (expected 512 or 4096)"
    );
    Ok(())
}

/// Compute `(total_lbas, array_lbas, first_usable_lba, last_usable_lba)` for a
/// standard 128-entry UEFI GPT disk.
fn standard_gpt_bounds(dev_len: u64, logical_bs: u64) -> Result<(u64, u64, u64, u64)> {
    validate_logical_bs(logical_bs)?;
    let total_lbas = dev_len / logical_bs;
    let array_bytes = u64::from(GPT_ENTRY_COUNT) * u64::from(GPT_ENTRY_SIZE);
    let array_lbas = array_bytes.div_ceil(logical_bs);
    // Primary: LBA 0 (PMBR) + LBA 1 (header) + array_lbas.
    // Backup:  array_lbas + 1 (header) at the tail.
    let first_usable_lba = 2 + array_lbas;
    let min_lbas = first_usable_lba + array_lbas + 2; // at least 1 usable LBA
    ensure!(
        total_lbas >= min_lbas,
        "device too small for GPT ({dev_len} bytes / {total_lbas} LBAs @ {logical_bs} B)"
    );
    let last_usable_lba = total_lbas - 2 - array_lbas;
    Ok((total_lbas, array_lbas, first_usable_lba, last_usable_lba))
}

/// Compute `(first_usable_lba, last_usable_lba)` for a standard 128-entry GPT.
pub fn usable_lba_bounds(dev_len: u64, logical_bs: u64) -> Result<(u64, u64)> {
    let (_, _, first, last) = standard_gpt_bounds(dev_len, logical_bs)?;
    Ok((first, last))
}

// ---- UTF-16LE partition name codec ---------------------------------------

fn encode_gpt_name(name: &str) -> [u8; 72] {
    let mut out = [0u8; 72];
    let mut units = 0usize;
    let mut tmp = [0u16; 2];
    for ch in name.chars() {
        let enc = ch.encode_utf16(&mut tmp);
        if units + enc.len() > 36 {
            break;
        }
        for &u in enc.iter() {
            let off = units * 2;
            out[off..off + 2].copy_from_slice(&u.to_le_bytes());
            units += 1;
        }
    }
    out
}

fn decode_gpt_name(raw: &[u8; 72]) -> String {
    let mut units = Vec::with_capacity(36);
    for &chunk in raw.as_chunks::<2>().0 {
        let u = u16::from_le_bytes(chunk);
        if u == 0 {
            break;
        }
        units.push(u);
    }
    String::from_utf16_lossy(&units)
}

// ---- Binary header / PMBR / entry codecs ---------------------------------

fn build_protective_mbr(total_lbas: u64, logical_bs: u64) -> Vec<u8> {
    let mut sector = vec![0u8; logical_bs as usize];
    // Partition entry 0 at offset 446..462: type 0xEE spanning LBA 1..end.
    sector[446] = 0x00; // non-bootable
    sector[447] = 0x00; // starting head
    sector[448] = 0x02; // starting sector = 2 (CHS 0/0/2 = LBA 1)
    sector[449] = 0x00; // starting cylinder
    sector[450] = 0xEE; // GPT Protective MBR OS type
    sector[451] = 0xFF; // ending head
    sector[452] = 0xFF; // ending sector/cyl
    sector[453] = 0xFF; // ending cylinder
    sector[454..458].copy_from_slice(&1u32.to_le_bytes());
    let size_lbas = total_lbas.saturating_sub(1).min(u64::from(u32::MAX)) as u32;
    sector[458..462].copy_from_slice(&size_lbas.to_le_bytes());
    sector[510] = 0x55;
    sector[511] = 0xAA;
    sector
}

#[allow(clippy::too_many_arguments)]
fn build_gpt_header(
    logical_bs: u64,
    my_lba: u64,
    alternate_lba: u64,
    first_usable_lba: u64,
    last_usable_lba: u64,
    disk_guid: [u8; 16],
    partition_entry_lba: u64,
    entries_crc32: u32,
) -> Vec<u8> {
    let mut sector = vec![0u8; logical_bs as usize];
    sector[0..8].copy_from_slice(&GPT_SIGNATURE);
    sector[8..12].copy_from_slice(&GPT_REVISION_1_0.to_le_bytes());
    sector[12..16].copy_from_slice(&GPT_HEADER_SIZE.to_le_bytes());
    // bytes 16..20 = HeaderCRC32 (zeroed while computing CRC)
    // bytes 20..24 = Reserved (zero)
    sector[24..32].copy_from_slice(&my_lba.to_le_bytes());
    sector[32..40].copy_from_slice(&alternate_lba.to_le_bytes());
    sector[40..48].copy_from_slice(&first_usable_lba.to_le_bytes());
    sector[48..56].copy_from_slice(&last_usable_lba.to_le_bytes());
    sector[56..72].copy_from_slice(&disk_guid);
    sector[72..80].copy_from_slice(&partition_entry_lba.to_le_bytes());
    sector[80..84].copy_from_slice(&GPT_ENTRY_COUNT.to_le_bytes());
    sector[84..88].copy_from_slice(&GPT_ENTRY_SIZE.to_le_bytes());
    sector[88..92].copy_from_slice(&entries_crc32.to_le_bytes());

    let hdr_crc = crc32_ieee(&sector[..GPT_HEADER_SIZE as usize]);
    sector[16..20].copy_from_slice(&hdr_crc.to_le_bytes());
    sector
}

fn encode_partition_entry(spec: &GptPartitionSpec, dst: &mut [u8]) {
    debug_assert_eq!(dst.len(), GPT_ENTRY_SIZE as usize);
    dst.fill(0);
    dst[0..16].copy_from_slice(&spec.type_guid);
    dst[16..32].copy_from_slice(&spec.part_uuid);
    dst[32..40].copy_from_slice(&spec.first_lba.to_le_bytes());
    dst[40..48].copy_from_slice(&spec.last_lba.to_le_bytes());
    dst[48..56].copy_from_slice(&spec.attributes.to_le_bytes());
    dst[56..128].copy_from_slice(&encode_gpt_name(&spec.name));
}

// ---- Reader / Validator --------------------------------------------------

/// Try to read and fully validate one GPT header + partition entry array at
/// `header_lba`. Returns `Ok(None)` if no valid GPT is present at `header_lba`
/// (wrong magic, bad header CRC32, bad array CRC32, or malformed bounds).
/// Genuine OS IO errors are returned as `Err`.
pub fn read_gpt_at(
    file: &File,
    dev_len: u64,
    logical_bs: u64,
    header_lba: u64,
) -> Result<Option<GptTable>> {
    validate_logical_bs(logical_bs)?;
    let total_lbas = dev_len / logical_bs;
    if header_lba >= total_lbas {
        return Ok(None);
    }
    let Some(hdr_off) = header_lba.checked_mul(logical_bs) else {
        return Ok(None);
    };
    if hdr_off.saturating_add(logical_bs) > dev_len {
        return Ok(None);
    }

    let mut hdr = vec![0u8; logical_bs as usize];
    file.read_exact_at(&mut hdr, hdr_off)
        .with_context(|| format!("read GPT header at LBA {header_lba}"))?;

    if hdr[0..8] != GPT_SIGNATURE {
        return Ok(None);
    }

    let header_size = u32::from_le_bytes(hdr[12..16].try_into().unwrap());
    if header_size < GPT_HEADER_SIZE || u64::from(header_size) > logical_bs {
        return Ok(None);
    }
    let stored_hdr_crc = u32::from_le_bytes(hdr[16..20].try_into().unwrap());
    let mut crc_buf = hdr[..header_size as usize].to_vec();
    crc_buf[16..20].fill(0);
    if crc32_ieee(&crc_buf) != stored_hdr_crc {
        return Ok(None);
    }

    let my_lba = u64::from_le_bytes(hdr[24..32].try_into().unwrap());
    if my_lba != header_lba {
        return Ok(None);
    }
    let first_usable_lba = u64::from_le_bytes(hdr[40..48].try_into().unwrap());
    let last_usable_lba = u64::from_le_bytes(hdr[48..56].try_into().unwrap());
    if first_usable_lba > last_usable_lba || last_usable_lba >= total_lbas {
        return Ok(None);
    }
    let mut disk_guid = [0u8; 16];
    disk_guid.copy_from_slice(&hdr[56..72]);

    let entry_lba = u64::from_le_bytes(hdr[72..80].try_into().unwrap());
    let num_entries = u32::from_le_bytes(hdr[80..84].try_into().unwrap());
    let entry_size = u32::from_le_bytes(hdr[84..88].try_into().unwrap());
    let stored_entries_crc = u32::from_le_bytes(hdr[88..92].try_into().unwrap());

    if num_entries == 0 || entry_size < GPT_ENTRY_SIZE || !entry_size.is_power_of_two() {
        return Ok(None);
    }
    let Some(entries_bytes) = u64::from(num_entries).checked_mul(u64::from(entry_size)) else {
        return Ok(None);
    };
    if entries_bytes > MAX_ENTRY_ARRAY_BYTES {
        return Ok(None);
    }
    let Some(entries_off) = entry_lba.checked_mul(logical_bs) else {
        return Ok(None);
    };
    let Some(entries_end) = entries_off.checked_add(entries_bytes) else {
        return Ok(None);
    };
    if entries_end > dev_len {
        return Ok(None);
    }

    let mut entries_buf = vec![0u8; entries_bytes as usize];
    file.read_exact_at(&mut entries_buf, entries_off)
        .with_context(|| format!("read GPT partition entries at LBA {entry_lba}"))?;

    if crc32_ieee(&entries_buf) != stored_entries_crc {
        return Ok(None);
    }

    let mut partitions = Vec::new();
    let esz = entry_size as usize;
    for idx in 0..(num_entries as usize) {
        let raw = &entries_buf[idx * esz..(idx + 1) * esz];
        if raw[0..16] == [0u8; 16] {
            continue;
        }
        let mut type_guid = [0u8; 16];
        type_guid.copy_from_slice(&raw[0..16]);
        let mut part_uuid = [0u8; 16];
        part_uuid.copy_from_slice(&raw[16..32]);
        let first_lba = u64::from_le_bytes(raw[32..40].try_into().unwrap());
        let last_lba = u64::from_le_bytes(raw[40..48].try_into().unwrap());
        if first_lba > last_lba || first_lba < first_usable_lba || last_lba > last_usable_lba {
            return Ok(None);
        }
        let mut name_raw = [0u8; 72];
        name_raw.copy_from_slice(&raw[56..128]);
        let name = decode_gpt_name(&name_raw);
        partitions.push(GptPartition {
            part_num: (idx + 1) as u32,
            type_guid,
            part_uuid,
            first_lba,
            last_lba,
            name,
        });
    }

    Ok(Some(GptTable {
        logical_bs,
        disk_guid,
        first_usable_lba,
        last_usable_lba,
        partitions,
    }))
}

/// Read and validate the UEFI GPT from `file`, validating signature
/// (`"EFI PART"`), header CRC32, and partition-entry array CRC32.
///
/// Checks the Primary GPT at LBA 1 first; if missing or corrupt, cleanly falls
/// back to the Backup GPT at `total_lbas - 1`. Returns `Ok(None)` if neither
/// holds a valid GPT.
pub fn read_gpt(file: &File, dev_len: u64, logical_bs: u64) -> Result<Option<GptTable>> {
    validate_logical_bs(logical_bs)?;
    let total_lbas = dev_len / logical_bs;
    if total_lbas < 6 {
        return Ok(None);
    }

    if let Some(primary) = read_gpt_at(file, dev_len, logical_bs, 1)? {
        return Ok(Some(primary));
    }

    let backup_lba = total_lbas - 1;
    if let Some(backup) = read_gpt_at(file, dev_len, logical_bs, backup_lba)? {
        log::warn!(
            "primary GPT at LBA 1 missing or invalid; using valid backup GPT at LBA {backup_lba}"
        );
        return Ok(Some(backup));
    }

    Ok(None)
}

// ---- Writer --------------------------------------------------------------

/// Write a complete UEFI-compliant Protective MBR (LBA 0), Primary GPT
/// (LBA 1..), and Backup GPT (last LBAs), then flush durably (`sync_data`).
pub fn write_gpt_layout(
    file: &File,
    dev_len: u64,
    logical_bs: u64,
    disk_guid: [u8; 16],
    partitions: &[GptPartitionSpec],
) -> Result<GptTable> {
    let (total_lbas, array_lbas, first_usable_lba, last_usable_lba) =
        standard_gpt_bounds(dev_len, logical_bs)?;

    let mut seen_nums = BTreeSet::new();
    let mut intervals: Vec<(u64, u64, u32)> = Vec::with_capacity(partitions.len());
    for spec in partitions {
        ensure!(
            spec.part_num >= 1 && spec.part_num <= GPT_ENTRY_COUNT,
            "partition number {} out of range 1..={GPT_ENTRY_COUNT}",
            spec.part_num
        );
        ensure!(
            seen_nums.insert(spec.part_num),
            "duplicate partition number {}",
            spec.part_num
        );
        ensure!(
            spec.type_guid != [0u8; 16],
            "partition {} has all-zero type GUID",
            spec.part_num
        );
        ensure!(
            spec.first_lba <= spec.last_lba,
            "partition {} has inverted LBA range {}..={}",
            spec.part_num,
            spec.first_lba,
            spec.last_lba
        );
        ensure!(
            spec.first_lba >= first_usable_lba && spec.last_lba <= last_usable_lba,
            "partition {} LBA range {}..={} outside usable bounds {}..={}",
            spec.part_num,
            spec.first_lba,
            spec.last_lba,
            first_usable_lba,
            last_usable_lba
        );
        intervals.push((spec.first_lba, spec.last_lba, spec.part_num));
    }
    intervals.sort_unstable_by_key(|&(s, _, _)| s);
    for pair in intervals.windows(2) {
        let (s1, e1, n1) = pair[0];
        let (s2, e2, n2) = pair[1];
        ensure!(
            e1 < s2,
            "partitions {n1} ({s1}..={e1}) and {n2} ({s2}..={e2}) overlap"
        );
    }

    let array_bytes = (GPT_ENTRY_COUNT * GPT_ENTRY_SIZE) as usize;
    let mut entries_buf = vec![0u8; array_bytes];
    let esz = GPT_ENTRY_SIZE as usize;
    for spec in partitions {
        let slot = (spec.part_num - 1) as usize;
        encode_partition_entry(spec, &mut entries_buf[slot * esz..(slot + 1) * esz]);
    }
    let entries_crc = crc32_ieee(&entries_buf);

    let backup_hdr_lba = total_lbas - 1;
    let backup_entries_lba = backup_hdr_lba - array_lbas;

    let pmbr = build_protective_mbr(total_lbas, logical_bs);
    let primary_hdr = build_gpt_header(
        logical_bs,
        1,
        backup_hdr_lba,
        first_usable_lba,
        last_usable_lba,
        disk_guid,
        2,
        entries_crc,
    );
    let backup_hdr = build_gpt_header(
        logical_bs,
        backup_hdr_lba,
        1,
        first_usable_lba,
        last_usable_lba,
        disk_guid,
        backup_entries_lba,
        entries_crc,
    );

    // Write Backup GPT, then Primary GPT, then Protective MBR, then sync_data.
    file.write_all_at(&entries_buf, backup_entries_lba * logical_bs)
        .context("write backup GPT partition entry array")?;
    file.write_all_at(&backup_hdr, backup_hdr_lba * logical_bs)
        .context("write backup GPT header")?;
    file.write_all_at(&entries_buf, 2 * logical_bs)
        .context("write primary GPT partition entry array")?;
    file.write_all_at(&primary_hdr, logical_bs)
        .context("write primary GPT header")?;
    file.write_all_at(&pmbr, 0)
        .context("write protective MBR")?;
    file.sync_data().context("sync GPT layout to disk")?;

    let mut out_parts: Vec<GptPartition> = partitions
        .iter()
        .map(|s| {
            let name = decode_gpt_name(&encode_gpt_name(&s.name));
            GptPartition {
                part_num: s.part_num,
                type_guid: s.type_guid,
                part_uuid: s.part_uuid,
                first_lba: s.first_lba,
                last_lba: s.last_lba,
                name,
            }
        })
        .collect();
    out_parts.sort_by_key(|p| p.part_num);

    Ok(GptTable {
        logical_bs,
        disk_guid,
        first_usable_lba,
        last_usable_lba,
        partitions: out_parts,
    })
}

// ---- Ferraid Doc 1 §2.1 & §2.2 Layout Planners ---------------------------

/// Plan a fresh blank data disk GPT layout (Design 01 §2.1):
///
/// Single 1 MiB-aligned `Linux filesystem` Partition 1 stopping
/// `reserve_tail_bytes` (normally [`PARITY_META_TAIL_BYTES`] = 16 MiB) shy of
/// the 1 MiB-aligned ceiling below Backup GPT so identical-size fresh data and
/// parity disks have bit-for-bit identical `data_p1_len == parity_p1_len`.
/// Zero ferraid bytes are written into that trailing slack.
pub fn plan_fresh_data_gpt(
    dev_len: u64,
    logical_bs: u64,
    label: &str,
    reserve_tail_bytes: u64,
) -> Result<Vec<GptPartitionSpec>> {
    let (_, _, first_usable_lba, last_usable_lba) = standard_gpt_bounds(dev_len, logical_bs)?;
    ensure!(
        reserve_tail_bytes.is_multiple_of(GPT_ALIGN_4KIB),
        "reserve_tail_bytes ({reserve_tail_bytes}) must be 4 KiB-aligned"
    );

    let usable_end_bytes = (last_usable_lba + 1) * logical_bs;
    let ceil_1mib = align_down(usable_end_bytes, GPT_ALIGN_1MIB);
    let p1_start = GPT_ALIGN_1MIB;
    let p1_end = ceil_1mib.checked_sub(reserve_tail_bytes).ok_or_else(|| {
        anyhow::anyhow!(
            "disk too small ({dev_len} B) for 1 MiB alignment + {reserve_tail_bytes} B tail reserve"
        )
    })?;
    ensure!(
        p1_end > p1_start,
        "disk too small ({dev_len} B): P1 end ({p1_end}) <= P1 start ({p1_start})"
    );

    let first_lba = p1_start / logical_bs;
    let last_lba = p1_end / logical_bs - 1;
    ensure!(
        first_lba >= first_usable_lba && last_lba <= last_usable_lba,
        "planned data partition {first_lba}..={last_lba} outside usable bounds {first_usable_lba}..={last_usable_lba}"
    );

    Ok(vec![GptPartitionSpec {
        part_num: 1,
        type_guid: LINUX_FILESYSTEM_TYPE_GUID_BYTES,
        part_uuid: generate_gpt_uuid()?,
        first_lba,
        last_lba,
        attributes: 0,
        name: label.to_string(),
    }])
}

/// Plan a `MetadataMode::ParityMeta` Variant A (default tail Partition 2) GPT
/// layout (Design 01 §2.2):
///
/// - Partition 1: `FERRAID_PARITY_TYPE_GUID`, `[1 MiB .. P2_start)`
/// - Partition 2: `FERRAID_META_TYPE_GUID`, `[P2_start .. P2_end)` of exact
///   length `meta_bytes` (default [`PARITY_META_TAIL_BYTES`] = 16 MiB)
///
/// Matches [`plan_fresh_data_gpt`] with `reserve_tail_bytes == meta_bytes` so
/// `data_p1_len == parity_p1_len` to the exact byte.
pub fn plan_parity_tail_gpt(
    dev_len: u64,
    logical_bs: u64,
    pool_name: &str,
    meta_bytes: u64,
) -> Result<Vec<GptPartitionSpec>> {
    let (_, _, first_usable_lba, last_usable_lba) = standard_gpt_bounds(dev_len, logical_bs)?;
    ensure!(
        meta_bytes > 0 && meta_bytes.is_multiple_of(GPT_ALIGN_4KIB),
        "meta_bytes ({meta_bytes}) must be a positive 4 KiB multiple"
    );

    let usable_end_bytes = (last_usable_lba + 1) * logical_bs;
    let p2_end = align_down(usable_end_bytes, GPT_ALIGN_1MIB);
    let p2_start = p2_end.checked_sub(meta_bytes).ok_or_else(|| {
        anyhow::anyhow!("disk too small ({dev_len} B) for {meta_bytes} B tail metadata partition")
    })?;
    let p1_start = GPT_ALIGN_1MIB;
    ensure!(
        p2_start > p1_start,
        "disk too small ({dev_len} B): no room for parity Partition 1 before tail Partition 2"
    );

    let p1_first_lba = p1_start / logical_bs;
    let p1_last_lba = p2_start / logical_bs - 1;
    let p2_first_lba = p2_start / logical_bs;
    let p2_last_lba = p2_end / logical_bs - 1;
    ensure!(
        p1_first_lba >= first_usable_lba && p2_last_lba <= last_usable_lba,
        "planned parity partitions outside usable bounds {first_usable_lba}..={last_usable_lba}"
    );

    Ok(vec![
        GptPartitionSpec {
            part_num: 1,
            type_guid: FERRAID_PARITY_TYPE_GUID_BYTES,
            part_uuid: generate_gpt_uuid()?,
            first_lba: p1_first_lba,
            last_lba: p1_last_lba,
            attributes: 0,
            name: format!("ferraid-parity-{pool_name}"),
        },
        GptPartitionSpec {
            part_num: 2,
            type_guid: FERRAID_META_TYPE_GUID_BYTES,
            part_uuid: generate_gpt_uuid()?,
            first_lba: p2_first_lba,
            last_lba: p2_last_lba,
            attributes: 0,
            name: format!("ferraid-meta-{pool_name}"),
        },
    ])
}

/// Plan a `MetadataMode::ParityMeta` Variant B (opportunistic head Partition 2)
/// GPT layout for equal-sized adoption of 1 MiB-aligned full-capacity data
/// disks (Design 01 §2.2):
///
/// - Partition 2 (`FERRAID_META_TYPE_GUID`):
///   - 512 B logical sectors: `LBA 40..=2047` (`[20 KiB, 1024 KiB)`, `1,004 KiB` = `251` × 4 KiB pages)
///   - 4096 B (4Kn) logical sectors: `LBA 6..=255` (`[24 KiB, 1024 KiB)`, `1,000 KiB` = `250` × 4 KiB pages)
/// - Partition 1 (`FERRAID_PARITY_TYPE_GUID`):
///   - `[1 MiB .. align_down((last_usable_lba + 1) * lbs, 4 KiB))`
///   - Verifies `P1_len >= min_p1_len`.
pub fn plan_parity_head_gpt(
    dev_len: u64,
    logical_bs: u64,
    pool_name: &str,
    min_p1_len: u64,
) -> Result<Vec<GptPartitionSpec>> {
    let (_, _, first_usable_lba, last_usable_lba) = standard_gpt_bounds(dev_len, logical_bs)?;

    let (p2_first_lba, p2_last_lba) = match logical_bs {
        512 => (40u64, 2047u64),
        4096 => (6u64, 255u64),
        other => bail!(
            "Variant B head Partition 2 requires 512 B or 4096 B logical sectors (got {other})"
        ),
    };

    let p1_start = GPT_ALIGN_1MIB;
    let usable_end_bytes = (last_usable_lba + 1) * logical_bs;
    let p1_end = align_down(usable_end_bytes, GPT_ALIGN_4KIB);
    let p1_len = p1_end.checked_sub(p1_start).ok_or_else(|| {
        anyhow::anyhow!("disk too small ({dev_len} B) for Variant B head-gap GPT layout")
    })?;
    ensure!(
        p1_len > 0 && p1_len >= min_p1_len,
        "parity Partition 1 ({p1_len} B) is smaller than required min_p1_len ({min_p1_len} B)"
    );

    let p1_first_lba = p1_start / logical_bs;
    let p1_last_lba = p1_end / logical_bs - 1;
    ensure!(
        p2_first_lba >= first_usable_lba
            && p2_last_lba < p1_first_lba
            && p1_last_lba <= last_usable_lba,
        "Variant B partitions outside usable bounds {first_usable_lba}..={last_usable_lba}"
    );

    Ok(vec![
        GptPartitionSpec {
            part_num: 1,
            type_guid: FERRAID_PARITY_TYPE_GUID_BYTES,
            part_uuid: generate_gpt_uuid()?,
            first_lba: p1_first_lba,
            last_lba: p1_last_lba,
            attributes: 0,
            name: format!("ferraid-parity-{pool_name}"),
        },
        GptPartitionSpec {
            part_num: 2,
            type_guid: FERRAID_META_TYPE_GUID_BYTES,
            part_uuid: generate_gpt_uuid()?,
            first_lba: p2_first_lba,
            last_lba: p2_last_lba,
            attributes: 0,
            name: format!("ferraid-meta-{pool_name}"),
        },
    ])
}

/// Default tail metadata size re-exported for callers planning fresh pools.
pub const DEFAULT_PARITY_META_TAIL_BYTES: u64 = PARITY_META_TAIL_BYTES;

// ---- Kernel partition table reread ---------------------------------------

/// Ask the Linux kernel to re-read the partition table of `file` via
/// `BLKRRPART`. Safe no-op on regular files (e.g. host unit tests).
pub fn reread_partition_table(file: &File) -> Result<()> {
    let meta = file.metadata().context("stat device for BLKRRPART")?;
    if !meta.file_type().is_block_device() {
        return Ok(());
    }
    // Safety: BLKRRPART takes no pointer arguments and operates on our valid block-device fd.
    let rc = unsafe { libc::ioctl(file.as_raw_fd(), BLKRRPART) };
    if rc != 0 {
        return Err(std::io::Error::last_os_error()).context("BLKRRPART ioctl failed");
    }
    Ok(())
}

// ---- Tests ---------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use ferraid_common::meta_region::{
        FERRAID_META_TYPE_GUID, FERRAID_PARITY_TYPE_GUID, MetaGeometry, MetaParams, parse_gpt_guid,
    };
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    struct TmpFile {
        path: PathBuf,
        file: File,
    }

    impl TmpFile {
        fn new(tag: &str, len: u64) -> Self {
            static N: AtomicU64 = AtomicU64::new(0);
            let id = N.fetch_add(1, Ordering::Relaxed);
            let mut path = std::env::temp_dir();
            path.push(format!(
                "ferraid_gpt_{}_{}_{tag}.img",
                std::process::id(),
                id
            ));
            let file = std::fs::OpenOptions::new()
                .read(true)
                .write(true)
                .create(true)
                .truncate(true)
                .open(&path)
                .unwrap();
            file.set_len(len).unwrap();
            Self { path, file }
        }
    }

    impl Drop for TmpFile {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.path);
        }
    }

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
            let tmp = TmpFile::new(&format!("rt_{lbs}"), dev_len);
            let disk_guid = generate_gpt_uuid().unwrap();
            let specs = plan_parity_tail_gpt(dev_len, lbs, "tank", PARITY_META_TAIL_BYTES).unwrap();

            let written = write_gpt_layout(&tmp.file, dev_len, lbs, disk_guid, &specs).unwrap();
            assert_eq!(written.logical_bs, lbs);
            assert_eq!(written.disk_guid, disk_guid);
            assert_eq!(written.partitions.len(), 2);

            // Verify Protective MBR at LBA 0.
            let mut mbr = vec![0u8; lbs as usize];
            tmp.file.read_exact_at(&mut mbr, 0).unwrap();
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
            let primary = read_gpt_at(&tmp.file, dev_len, lbs, 1)
                .unwrap()
                .expect("primary GPT valid");
            let backup_lba = dev_len / lbs - 1;
            let backup = read_gpt_at(&tmp.file, dev_len, lbs, backup_lba)
                .unwrap()
                .expect("backup GPT valid");
            assert_eq!(primary, written);
            assert_eq!(backup, written);

            let read = read_gpt(&tmp.file, dev_len, lbs)
                .unwrap()
                .expect("read_gpt valid");
            assert_eq!(read, written);

            // Safe no-op on regular files.
            reread_partition_table(&tmp.file).unwrap();
        }
    }

    #[test]
    fn corrupt_primary_falls_back_to_backup_gpt() {
        let lbs = 512u64;
        let dev_len = 64 << 20;
        let tmp = TmpFile::new("fallback", dev_len);
        let disk_guid = generate_gpt_uuid().unwrap();
        let specs =
            plan_fresh_data_gpt(dev_len, lbs, "ferraid-data-tank", PARITY_META_TAIL_BYTES).unwrap();
        let written = write_gpt_layout(&tmp.file, dev_len, lbs, disk_guid, &specs).unwrap();

        // Corrupt one byte in Primary GPT header (breaks header CRC32).
        let mut byte = [0u8; 1];
        tmp.file.read_exact_at(&mut byte, lbs + 40).unwrap();
        byte[0] ^= 0x01;
        tmp.file.write_all_at(&byte, lbs + 40).unwrap();

        assert!(read_gpt_at(&tmp.file, dev_len, lbs, 1).unwrap().is_none());
        let recovered = read_gpt(&tmp.file, dev_len, lbs)
            .unwrap()
            .expect("backup GPT must recover");
        assert_eq!(recovered, written);

        // Corrupt Backup GPT partition entry array too -> Ok(None).
        let backup_entries_lba = dev_len / lbs - 33;
        tmp.file
            .write_all_at(&[0xFF], backup_entries_lba * lbs + 10)
            .unwrap();
        assert!(read_gpt(&tmp.file, dev_len, lbs).unwrap().is_none());
    }

    #[test]
    fn blank_disk_reads_as_none() {
        let tmp = TmpFile::new("blank", 4 << 20);
        assert!(read_gpt(&tmp.file, 4 << 20, 512).unwrap().is_none());
        assert!(read_gpt(&tmp.file, 4 << 20, 4096).unwrap().is_none());
    }

    #[test]
    fn variant_a_exact_layout_and_data_p1_equals_parity_p1() {
        // Test both round capacities and realistic odd HDD sizes on 512 B and 4Kn.
        let cases = [
            (64u64 << 20, 512u64),
            (64u64 << 20, 4096u64),
            // Realistic odd-sized 20 TB drive (not a 1 MiB multiple).
            (20_000_588_955_648u64, 512u64),
            (20_000_588_955_648u64, 4096u64),
            // 100 MiB + 123 * 4096 bytes.
            ((100 << 20) + 123 * 4096, 512u64),
            ((100 << 20) + 123 * 4096, 4096u64),
        ];

        for (dev_len, lbs) in cases {
            let data_specs =
                plan_fresh_data_gpt(dev_len, lbs, "ferraid-data-pool0", PARITY_META_TAIL_BYTES)
                    .unwrap();
            let parity_specs =
                plan_parity_tail_gpt(dev_len, lbs, "pool0", PARITY_META_TAIL_BYTES).unwrap();

            assert_eq!(data_specs.len(), 1);
            assert_eq!(parity_specs.len(), 2);

            let dp1 = &data_specs[0];
            let pp1 = &parity_specs[0];
            let pp2 = &parity_specs[1];

            // Partition numbers & types.
            assert_eq!(dp1.part_num, 1);
            assert_eq!(dp1.type_guid, LINUX_FILESYSTEM_TYPE_GUID_BYTES);
            assert_eq!(pp1.part_num, 1);
            assert_eq!(pp1.type_guid, FERRAID_PARITY_TYPE_GUID_BYTES);
            assert_eq!(pp1.name, "ferraid-parity-pool0");
            assert_eq!(pp2.part_num, 2);
            assert_eq!(pp2.type_guid, FERRAID_META_TYPE_GUID_BYTES);
            assert_eq!(pp2.name, "ferraid-meta-pool0");

            // Exact alignment & byte-identical data_p1_len == parity_p1_len!
            assert_eq!(dp1.start_bytes(lbs), GPT_ALIGN_1MIB);
            assert_eq!(pp1.start_bytes(lbs), GPT_ALIGN_1MIB);
            assert_eq!(dp1.len_bytes(lbs), pp1.len_bytes(lbs));
            assert_eq!(dp1.first_lba, pp1.first_lba);
            assert_eq!(dp1.last_lba, pp1.last_lba);
            assert_eq!(pp1.len_bytes(lbs) % GPT_ALIGN_1MIB, 0);

            // Partition 2 sits immediately after Partition 1 and is exact 16 MiB.
            assert_eq!(pp2.first_lba, pp1.last_lba + 1);
            assert_eq!(pp2.len_bytes(lbs), PARITY_META_TAIL_BYTES);
            assert_eq!(pp2.start_bytes(lbs) % GPT_ALIGN_1MIB, 0);

            // Backup GPT stays completely intact above Partition 2.
            let (_, last_usable) = usable_lba_bounds(dev_len, lbs).unwrap();
            assert!(pp2.last_lba <= last_usable);

            // Partition 2 satisfies MetaGeometry::dedicated_partition at 1 GiB regions.
            let geom = MetaGeometry::dedicated_partition(
                pp2.len_bytes(lbs),
                pp1.len_bytes(lbs),
                1 << 30,
                MetaParams::default(),
            )
            .unwrap();
            assert_eq!(geom.meta_len(), PARITY_META_TAIL_BYTES);
            assert_eq!(geom.usable(), 0);
        }
    }

    #[test]
    fn variant_b_exact_doc1_table_512b_and_4kn() {
        // 512 B: Partition 2 at LBA 40..=2047 ([20 KiB, 1024 KiB) = 1,004 KiB = 1,028,096 B = 251 pages).
        let dev_len_512 = 1u64 << 30; // 1 GiB
        let specs_512 = plan_parity_head_gpt(dev_len_512, 512, "adopted", 0).unwrap();
        assert_eq!(specs_512.len(), 2);
        let p1 = &specs_512[0];
        let p2 = &specs_512[1];
        assert_eq!(p1.part_num, 1);
        assert_eq!(p1.type_guid, FERRAID_PARITY_TYPE_GUID_BYTES);
        assert_eq!(p2.part_num, 2);
        assert_eq!(p2.type_guid, FERRAID_META_TYPE_GUID_BYTES);
        assert_eq!(p2.first_lba, 40);
        assert_eq!(p2.last_lba, 2047);
        assert_eq!(p2.start_bytes(512), 20 * 1024);
        assert_eq!(p2.len_bytes(512), 1_028_096); // 1,004 KiB
        assert_eq!(p2.len_bytes(512) / 4096, 251);
        assert_eq!(p1.first_lba, 2048); // 1 MiB
        assert_eq!(p1.start_bytes(512), GPT_ALIGN_1MIB);
        let (_, last_usable_512) = usable_lba_bounds(dev_len_512, 512).unwrap();
        let expected_p1_end_512 = align_down((last_usable_512 + 1) * 512, 4096);
        assert_eq!(p1.len_bytes(512), expected_p1_end_512 - GPT_ALIGN_1MIB);
        assert_eq!(p1.len_bytes(512) % 4096, 0);

        // Verify Variant B 512 B Partition 2 fits MetaGeometry::dedicated_partition (122 intent pages).
        let geom_512 = MetaGeometry::dedicated_partition(
            p2.len_bytes(512),
            p1.len_bytes(512),
            1 << 26, // 64 MiB regions
            MetaParams::default(),
        )
        .unwrap();
        assert_eq!(geom_512.intent_window_len(), 122 * 4096);

        // 4Kn: Partition 2 at LBA 6..=255 ([24 KiB, 1024 KiB) = 1,000 KiB = 1,024,000 B = 250 pages).
        let dev_len_4k = 1u64 << 30;
        let specs_4k = plan_parity_head_gpt(dev_len_4k, 4096, "adopted", 0).unwrap();
        let p1_4k = &specs_4k[0];
        let p2_4k = &specs_4k[1];
        assert_eq!(p2_4k.first_lba, 6);
        assert_eq!(p2_4k.last_lba, 255);
        assert_eq!(p2_4k.start_bytes(4096), 24 * 1024);
        assert_eq!(p2_4k.len_bytes(4096), 1_024_000); // 1,000 KiB
        assert_eq!(p2_4k.len_bytes(4096) / 4096, 250);
        assert_eq!(p1_4k.first_lba, 256); // 1 MiB
        assert_eq!(p1_4k.start_bytes(4096), GPT_ALIGN_1MIB);
        let (_, last_usable_4k) = usable_lba_bounds(dev_len_4k, 4096).unwrap();
        let expected_p1_end_4k = align_down((last_usable_4k + 1) * 4096, 4096);
        assert_eq!(p1_4k.len_bytes(4096), expected_p1_end_4k - GPT_ALIGN_1MIB);

        let geom_4k = MetaGeometry::dedicated_partition(
            p2_4k.len_bytes(4096),
            p1_4k.len_bytes(4096),
            1 << 26,
            MetaParams::default(),
        )
        .unwrap();
        assert_eq!(geom_4k.intent_window_len(), 121 * 4096);

        // Verify Variant B writes and round-trips cleanly on disk (note P2 precedes P1 on disk!).
        let tmp = TmpFile::new("var_b", 8 << 20);
        let specs = plan_parity_head_gpt(8 << 20, 512, "bpool", 6 << 20).unwrap();
        let disk_guid = generate_gpt_uuid().unwrap();
        let written = write_gpt_layout(&tmp.file, 8 << 20, 512, disk_guid, &specs).unwrap();
        let read = read_gpt(&tmp.file, 8 << 20, 512).unwrap().unwrap();
        assert_eq!(read, written);
        assert_eq!(read.partition(2).unwrap().first_lba, 40);
        assert_eq!(read.partition(2).unwrap().last_lba, 2047);
        assert_eq!(read.partition(1).unwrap().first_lba, 2048);

        // min_p1_len larger than available must fail.
        assert!(plan_parity_head_gpt(8 << 20, 512, "bpool", 8 << 20).is_err());
    }

    #[test]
    fn writer_rejects_overlapping_or_out_of_bounds_partitions() {
        let dev_len = 8 << 20;
        let tmp = TmpFile::new("overlap", dev_len);
        let dg = generate_gpt_uuid().unwrap();
        let specs = vec![
            GptPartitionSpec {
                part_num: 1,
                type_guid: FERRAID_PARITY_TYPE_GUID_BYTES,
                part_uuid: generate_gpt_uuid().unwrap(),
                first_lba: 2048,
                last_lba: 4096,
                attributes: 0,
                name: "p1".into(),
            },
            GptPartitionSpec {
                part_num: 2,
                type_guid: FERRAID_META_TYPE_GUID_BYTES,
                part_uuid: generate_gpt_uuid().unwrap(),
                first_lba: 4096, // overlaps p1's last_lba
                last_lba: 8192,
                attributes: 0,
                name: "p2".into(),
            },
        ];
        assert!(write_gpt_layout(&tmp.file, dev_len, 512, dg, &specs).is_err());
    }

    #[test]
    fn sfdisk_verifies_written_gpt_if_available() {
        use std::process::Command;

        if Command::new("sfdisk").arg("--version").output().is_err() {
            return;
        }

        for &lbs in &[512u64, 4096u64] {
            let dev_len = 64 << 20;
            let cases: Vec<(&str, Vec<GptPartitionSpec>)> = vec![
                (
                    "data",
                    plan_fresh_data_gpt(dev_len, lbs, "ferraid-data-pool0", PARITY_META_TAIL_BYTES)
                        .unwrap(),
                ),
                (
                    "parity_tail",
                    plan_parity_tail_gpt(dev_len, lbs, "pool0", PARITY_META_TAIL_BYTES).unwrap(),
                ),
                (
                    "parity_head",
                    plan_parity_head_gpt(dev_len, lbs, "pool0", 60 << 20).unwrap(),
                ),
            ];

            for (label, specs) in cases {
                let tmp = TmpFile::new(&format!("sfdisk_{label}_{lbs}"), dev_len);
                let dg = generate_gpt_uuid().unwrap();
                let written = write_gpt_layout(&tmp.file, dev_len, lbs, dg, &specs).unwrap();

                let out = Command::new("sfdisk")
                    .arg("--verify")
                    .arg("--sector-size")
                    .arg(lbs.to_string())
                    .arg(&tmp.path)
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
                    .arg(&tmp.path)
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
}
