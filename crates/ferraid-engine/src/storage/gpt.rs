//! Pure-Rust UEFI GPT reader, writer, validator, and Ferraid layout planners.
//!
//! Zero external crates:
//! - Table-driven IEEE 802.3 CRC32 (polynomial `0xEDB8_8320`)
//! - Protective MBR (LBA 0) + Primary GPT (LBA 1..) + Backup GPT (last LBAs)
//! - Symmetric 2-partition GPT planning for [`MetadataMode::Gpt`]
//!   ([`plan_member_gpt`]: Partition 1 payload + 16 MiB tail Partition 2
//!   metadata on every member disk, with bit-for-bit identical Partition 1
//!   sizes on equal-sized data and parity disks)
//! - Non-destructive Partition 2 append for `--keep-existing-data`
//!   ([`plan_append_meta_partition`])
//! - Safe `BLKRRPART` partition-table reread helper (no-op on regular files)

use std::collections::BTreeSet;
use std::fs::File;
use std::io::Read;
use std::os::unix::fs::{FileExt, FileTypeExt, MetadataExt};
use std::os::unix::io::AsRawFd;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, ensure};
use ferraid_core::layout::align_down;
use ferraid_core::meta::MemberRole;
use ferraid_core::meta_region::{
    FERRAID_META_TYPE_GUID_BYTES, FERRAID_PARITY_TYPE_GUID_BYTES, MEMBER_META_TAIL_BYTES,
    format_gpt_guid,
};

use crate::datapath::ublk::passthrough::backing_geometry;
use crate::storage::discovery::DEFAULT_SCAN_DIR;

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
    /// UEFI partition attribute bitmask (preserved verbatim on table updates).
    pub attributes: u64,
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
        let attributes = u64::from_le_bytes(raw[48..56].try_into().unwrap());
        let mut name_raw = [0u8; 72];
        name_raw.copy_from_slice(&raw[56..128]);
        let name = decode_gpt_name(&name_raw);
        partitions.push(GptPartition {
            part_num: (idx + 1) as u32,
            type_guid,
            part_uuid,
            first_lba,
            last_lba,
            attributes,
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
                attributes: s.attributes,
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

// ---- Symmetric MetadataMode::Gpt Layout Planners -------------------------

/// Plan a symmetric 2-partition UEFI GPT layout for ANY member disk (data or
/// parity) in `MetadataMode::Gpt`:
///
/// - Partition 1 (`[1 MiB .. p2_start)`):
///   - `MemberRole::Data`: `LINUX_FILESYSTEM_TYPE_GUID_BYTES`
///   - `MemberRole::Parity`: `FERRAID_PARITY_TYPE_GUID_BYTES`
/// - Partition 2 (`[p2_start .. p2_end)`, exact `meta_bytes` = 16 MiB):
///   `FERRAID_META_TYPE_GUID_BYTES` on EVERY member disk (data and parity alike)
///
/// Equal-sized data and parity disks get bit-for-bit identical Partition 1 and
/// Partition 2 LBA bounds (`data_p1_len == parity_p1_len`).
pub fn plan_member_gpt(
    dev_len: u64,
    logical_bs: u64,
    role: MemberRole,
    part1_label: &str,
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
        "disk too small ({dev_len} B): no room for Partition 1 before {meta_bytes} B tail metadata partition"
    );

    let p1_first_lba = p1_start / logical_bs;
    let p1_last_lba = p2_start / logical_bs - 1;
    let p2_first_lba = p2_start / logical_bs;
    let p2_last_lba = p2_end / logical_bs - 1;
    ensure!(
        p1_first_lba >= first_usable_lba && p2_last_lba <= last_usable_lba,
        "planned partitions outside usable bounds {first_usable_lba}..={last_usable_lba}"
    );

    let p1_type = match role {
        MemberRole::Data => LINUX_FILESYSTEM_TYPE_GUID_BYTES,
        MemberRole::Parity => FERRAID_PARITY_TYPE_GUID_BYTES,
    };

    Ok(vec![
        GptPartitionSpec {
            part_num: 1,
            type_guid: p1_type,
            part_uuid: generate_gpt_uuid()?,
            first_lba: p1_first_lba,
            last_lba: p1_last_lba,
            attributes: 0,
            name: part1_label.to_string(),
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

/// Non-destructively append a dedicated `FERRAID_META_TYPE_GUID` metadata
/// partition (exact length `meta_bytes`, normally 16 MiB) in free tail space
/// after all existing partitions on an existing UEFI GPT disk
/// (`--mode gpt --keep-existing-data`).
///
/// - Preserves EVERY existing partition entry verbatim (`part_num`, `type_guid`,
///   `part_uuid`, `first_lba`, `last_lba`, `attributes`, `name`).
/// - Callers must pass `existing.disk_guid` to [`write_gpt_layout`] so the
///   existing `DiskGUID` is also preserved verbatim.
/// - Refuses if a `FERRAID_META_TYPE_GUID` partition already exists.
/// - Returns a clear error if fewer than `meta_bytes` remain free at the GPT
///   tail, advising freeing 16 MiB at the GPT tail or using `--mode external`.
pub fn plan_append_meta_partition(
    existing: &GptTable,
    meta_bytes: u64,
    pool_name: &str,
) -> Result<Vec<GptPartitionSpec>> {
    validate_logical_bs(existing.logical_bs)?;
    ensure!(
        meta_bytes > 0 && meta_bytes.is_multiple_of(GPT_ALIGN_4KIB),
        "meta_bytes ({meta_bytes}) must be a positive 4 KiB multiple"
    );
    ensure!(
        existing
            .find_by_type(&FERRAID_META_TYPE_GUID_BYTES)
            .is_empty(),
        "disk already contains a ferraid metadata partition ({}); refusing to append another",
        ferraid_core::meta_region::FERRAID_META_TYPE_GUID
    );

    let mut used_nums: BTreeSet<u32> = BTreeSet::new();
    let mut specs: Vec<GptPartitionSpec> = Vec::with_capacity(existing.partitions.len() + 1);
    let mut max_last_lba: Option<u64> = None;
    for p in &existing.partitions {
        used_nums.insert(p.part_num);
        max_last_lba = Some(max_last_lba.map_or(p.last_lba, |m| m.max(p.last_lba)));
        specs.push(GptPartitionSpec {
            part_num: p.part_num,
            type_guid: p.type_guid,
            part_uuid: p.part_uuid,
            first_lba: p.first_lba,
            last_lba: p.last_lba,
            attributes: p.attributes,
            name: p.name.clone(),
        });
    }

    let next_part_num = (1..=GPT_ENTRY_COUNT)
        .find(|n| !used_nums.contains(n))
        .ok_or_else(|| {
            anyhow::anyhow!(
                "GPT partition table is full (all {GPT_ENTRY_COUNT} slots occupied); \
                 free a partition slot or use --mode external"
            )
        })?;

    let lbs = existing.logical_bs;
    let min_start_lba = max_last_lba.map_or(existing.first_usable_lba, |l| l.saturating_add(1));
    let min_start_bytes = min_start_lba.saturating_mul(lbs);
    let usable_end_bytes = existing
        .last_usable_lba
        .saturating_add(1)
        .saturating_mul(lbs);

    // Prefer 1 MiB end-alignment at the GPT tail; fall back to 4 KiB alignment
    // if 1 MiB rounding trims away just enough slack to prevent a fit.
    let candidate_1m = align_down(usable_end_bytes, GPT_ALIGN_1MIB)
        .checked_sub(meta_bytes)
        .filter(|&start| start >= min_start_bytes)
        .map(|start| (start, start + meta_bytes));
    let candidate_4k = align_down(usable_end_bytes, GPT_ALIGN_4KIB)
        .checked_sub(meta_bytes)
        .filter(|&start| start >= min_start_bytes)
        .map(|start| (start, start + meta_bytes));

    let Some((p2_start, p2_end)) = candidate_1m.or(candidate_4k) else {
        let free_bytes = usable_end_bytes.saturating_sub(min_start_bytes);
        let need_mib = meta_bytes.div_ceil(GPT_ALIGN_1MIB);
        anyhow::bail!(
            "insufficient free space at GPT tail for {meta_bytes} B ({need_mib} MiB) ferraid \
             metadata partition (only {free_bytes} B free after last partition); \
             shrink the last partition to free at least {need_mib} MiB at the GPT tail or use \
             --mode external"
        );
    };

    let p2_first_lba = p2_start / lbs;
    let p2_last_lba = p2_end / lbs - 1;
    ensure!(
        p2_first_lba >= existing.first_usable_lba
            && p2_last_lba <= existing.last_usable_lba
            && max_last_lba.is_none_or(|m| p2_first_lba > m),
        "planned appended metadata partition {p2_first_lba}..={p2_last_lba} conflicts with \
         existing partitions or usable bounds {}..={}",
        existing.first_usable_lba,
        existing.last_usable_lba
    );

    specs.push(GptPartitionSpec {
        part_num: next_part_num,
        type_guid: FERRAID_META_TYPE_GUID_BYTES,
        part_uuid: generate_gpt_uuid()?,
        first_lba: p2_first_lba,
        last_lba: p2_last_lba,
        attributes: 0,
        name: format!("ferraid-meta-{pool_name}"),
    });
    specs.sort_by_key(|s| s.part_num);
    Ok(specs)
}

/// Default tail metadata size re-exported for callers planning `MetadataMode::Gpt` pools.
pub const DEFAULT_MEMBER_META_TAIL_BYTES: u64 = MEMBER_META_TAIL_BYTES;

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

// ---- Shared block-device / sysfs / GPT probe helpers ---------------------

/// Read a UEFI GPT table using `logical_bs`, with a 4096 B fallback for
/// regular `.img` files whose `backing_geometry` defaults to 512 B.
pub fn try_read_gpt_any_lbs(
    file: &File,
    dev_len: u64,
    logical_bs: u64,
    is_block: bool,
) -> Option<GptTable> {
    if let Ok(Some(g)) = read_gpt(file, dev_len, logical_bs) {
        return Some(g);
    }
    if !is_block
        && logical_bs == 512
        && let Ok(Some(g)) = read_gpt(file, dev_len, 4096)
    {
        return Some(g);
    }
    None
}

/// Parse a Linux sysfs `major:minor` device number string (e.g. `"8:0"`).
pub fn parse_sysfs_dev_num(s: &str) -> Option<(u32, u32)> {
    let (maj, min) = s.trim().split_once(':')?;
    Some((maj.parse().ok()?, min.parse().ok()?))
}

/// True if `path` is a Linux kernel block partition node (has
/// `/sys/dev/block/<maj>:<min>/partition`).
pub fn is_block_partition(path: &Path) -> bool {
    let Ok(md) = std::fs::metadata(path) else {
        return false;
    };
    if !md.file_type().is_block_device() {
        return false;
    }
    let rdev = md.rdev();
    let maj = libc::major(rdev);
    let min = libc::minor(rdev);
    PathBuf::from(format!("/sys/dev/block/{maj}:{min}/partition")).exists()
}

/// If `/sys/dev/block/<maj>:<min>` is a partition node, return its parent
/// whole-disk `(major, minor)`.
pub fn resolve_parent_dev_num(maj: u32, min: u32) -> Option<(u32, u32)> {
    let sys_node = PathBuf::from(format!("/sys/dev/block/{maj}:{min}"));
    if !sys_node.join("partition").exists() {
        return None;
    }
    let real_sys = std::fs::canonicalize(&sys_node).unwrap_or(sys_node);
    let raw = std::fs::read_to_string(real_sys.parent()?.join("dev")).ok()?;
    parse_sysfs_dev_num(&raw)
}

/// Collect sorted, deduplicated `/dev/disk/by-id/*` basenames resolving to
/// `path`'s `(major, minor)` (empty for non-block devices).
pub fn collect_hw_ids(path: &Path) -> Vec<String> {
    let Ok(md) = std::fs::metadata(path) else {
        return Vec::new();
    };
    if !md.file_type().is_block_device() {
        return Vec::new();
    }
    let target_rdev = md.rdev();
    let Ok(entries) = std::fs::read_dir(DEFAULT_SCAN_DIR) else {
        return Vec::new();
    };
    let mut ids = Vec::new();
    for entry in entries.flatten() {
        if let Ok(canon) = std::fs::canonicalize(entry.path())
            && let Ok(m) = std::fs::metadata(&canon)
            && m.file_type().is_block_device()
            && m.rdev() == target_rdev
        {
            ids.push(entry.file_name().to_string_lossy().into_owned());
        }
    }
    ids.sort();
    ids.dedup();
    ids
}

/// Best-effort lookup of `(part_uuid, gpt_type_guid, gpt_disk_guid)` for a
/// Linux kernel block partition node by reading its parent whole disk's GPT.
pub fn lookup_kernel_partition_gpt(
    maj: u32,
    min: u32,
    parent: (u32, u32),
) -> Option<(String, String, String)> {
    let part_num: u32 = std::fs::read_to_string(format!("/sys/dev/block/{maj}:{min}/partition"))
        .ok()?
        .trim()
        .parse()
        .ok()?;
    let uevent =
        std::fs::read_to_string(format!("/sys/dev/block/{}:{}/uevent", parent.0, parent.1)).ok()?;
    let devname = uevent
        .lines()
        .find_map(|l| l.strip_prefix("DEVNAME="))?
        .trim();
    let parent_file = File::open(PathBuf::from("/dev").join(devname)).ok()?;
    let pgeo = backing_geometry(&parent_file).ok()?;
    let plbs = 1u64 << pgeo.logical_bs_shift;
    let gpt = read_gpt(&parent_file, pgeo.size_bytes, plbs).ok()??;
    let part = gpt.partition(part_num)?;
    Some((
        part.part_uuid_str(),
        part.type_guid_str(),
        gpt.disk_guid_str(),
    ))
}

/// Convenience wrapper around [`lookup_kernel_partition_gpt`] starting from a
/// device path. Returns `(part_uuid, gpt_type_guid, gpt_disk_guid)`.
pub fn lookup_kernel_partition_gpt_by_path(path: &Path) -> Option<(String, String, String)> {
    let md = std::fs::metadata(path).ok()?;
    if !md.file_type().is_block_device() {
        return None;
    }
    let rdev = md.rdev();
    let maj = libc::major(rdev);
    let min = libc::minor(rdev);
    let parent = resolve_parent_dev_num(maj, min)?;
    lookup_kernel_partition_gpt(maj, min, parent)
}

// ---- Tests ---------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use ferraid_core::meta_region::{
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
            let specs = plan_member_gpt(
                dev_len,
                lbs,
                MemberRole::Parity,
                "ferraid-parity-tank",
                "tank",
                MEMBER_META_TAIL_BYTES,
            )
            .unwrap();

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
        let specs = plan_member_gpt(
            dev_len,
            lbs,
            MemberRole::Data,
            "ferraid-data-tank",
            "tank",
            MEMBER_META_TAIL_BYTES,
        )
        .unwrap();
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
            let data_specs = plan_member_gpt(
                dev_len,
                lbs,
                MemberRole::Data,
                "ferraid-data-pool0",
                "pool0",
                MEMBER_META_TAIL_BYTES,
            )
            .unwrap();
            let parity_specs = plan_member_gpt(
                dev_len,
                lbs,
                MemberRole::Parity,
                "ferraid-parity-pool0",
                "pool0",
                MEMBER_META_TAIL_BYTES,
            )
            .unwrap();

            assert_eq!(data_specs.len(), 2);
            assert_eq!(parity_specs.len(), 2);

            let dp1 = &data_specs[0];
            let dp2 = &data_specs[1];
            let pp1 = &parity_specs[0];
            let pp2 = &parity_specs[1];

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

            // Exact symmetric alignment & byte-identical data_p1_len == parity_p1_len and P2 bounds!
            assert_eq!(dp1.start_bytes(lbs), GPT_ALIGN_1MIB);
            assert_eq!(pp1.start_bytes(lbs), GPT_ALIGN_1MIB);
            assert_eq!(dp1.first_lba, pp1.first_lba);
            assert_eq!(dp1.last_lba, pp1.last_lba);
            assert_eq!(dp1.len_bytes(lbs), pp1.len_bytes(lbs));
            assert_eq!(pp1.len_bytes(lbs) % GPT_ALIGN_1MIB, 0);

            assert_eq!(dp2.first_lba, pp2.first_lba);
            assert_eq!(dp2.last_lba, pp2.last_lba);
            assert_eq!(pp2.first_lba, pp1.last_lba + 1);
            assert_eq!(pp2.len_bytes(lbs), MEMBER_META_TAIL_BYTES);
            assert_eq!(pp2.start_bytes(lbs) % GPT_ALIGN_1MIB, 0);

            // Backup GPT stays completely intact above Partition 2.
            let (_, last_usable) = usable_lba_bounds(dev_len, lbs).unwrap();
            assert!(pp2.last_lba <= last_usable);

            // Both data and parity Partition 2 satisfy MetaGeometry constructors.
            let dg =
                MetaGeometry::dedicated_data_partition(dp2.len_bytes(lbs), MetaParams::default())
                    .unwrap();
            let pg = MetaGeometry::dedicated_partition(
                pp2.len_bytes(lbs),
                pp1.len_bytes(lbs),
                1 << 30,
                MetaParams::default(),
            )
            .unwrap();
            assert_eq!(dg, pg);
            assert_eq!(pg.meta_len(), MEMBER_META_TAIL_BYTES);
            assert_eq!(pg.usable(), 0);
        }
    }

    #[test]
    fn plan_append_meta_partition_preserves_p1_and_payload_verbatim() {
        for &lbs in &[512u64, 4096u64] {
            let dev_len = 64u64 << 20;
            let tmp = TmpFile::new(&format!("append_{lbs}"), dev_len);
            let orig_disk_guid = generate_gpt_uuid().unwrap();
            let orig_p1_uuid = generate_gpt_uuid().unwrap();
            let p1_first_lba = GPT_ALIGN_1MIB / lbs;
            let p1_last_lba = (40u64 << 20) / lbs - 1; // leaves > 23 MiB at GPT tail
            let orig_specs = vec![GptPartitionSpec {
                part_num: 1,
                type_guid: LINUX_FILESYSTEM_TYPE_GUID_BYTES,
                part_uuid: orig_p1_uuid,
                first_lba: p1_first_lba,
                last_lba: p1_last_lba,
                attributes: 0x0000_0000_0000_0005, // custom UEFI attribute bits
                name: "existing-user-data".into(),
            }];
            let initial_table =
                write_gpt_layout(&tmp.file, dev_len, lbs, orig_disk_guid, &orig_specs).unwrap();

            // Write recognizable user payload bytes across Partition 1 head & tail.
            let head_pattern = vec![0xA5u8; 8192];
            let tail_pattern = vec![0x5Au8; 8192];
            let p1_start = p1_first_lba * lbs;
            let p1_end = (p1_last_lba + 1) * lbs;
            tmp.file.write_all_at(&head_pattern, p1_start).unwrap();
            tmp.file
                .write_all_at(&tail_pattern, p1_end - tail_pattern.len() as u64)
                .unwrap();

            let appended_specs =
                plan_append_meta_partition(&initial_table, MEMBER_META_TAIL_BYTES, "keeppool")
                    .unwrap();
            assert_eq!(appended_specs.len(), 2);
            let updated_table = write_gpt_layout(
                &tmp.file,
                dev_len,
                lbs,
                initial_table.disk_guid,
                &appended_specs,
            )
            .unwrap();

            // DiskGUID and EVERY Partition 1 field must be preserved verbatim.
            assert_eq!(updated_table.disk_guid, orig_disk_guid);
            let p1_before = initial_table.partition(1).unwrap();
            let p1_after = updated_table.partition(1).unwrap();
            assert_eq!(p1_after, p1_before);
            assert_eq!(p1_after.attributes, 0x0000_0000_0000_0005);
            assert_eq!(p1_after.name, "existing-user-data");
            assert_eq!(p1_after.part_uuid, orig_p1_uuid);

            // Partition 2 sits strictly after Partition 1 with exact 16 MiB size.
            let p2 = updated_table.partition(2).unwrap();
            assert_eq!(p2.type_guid, FERRAID_META_TYPE_GUID_BYTES);
            assert_eq!(p2.name, "ferraid-meta-keeppool");
            assert!(p2.first_lba > p1_after.last_lba);
            assert_eq!(p2.len_bytes(lbs), MEMBER_META_TAIL_BYTES);

            // Partition 1 payload bytes must be 100% untouched.
            let mut got_head = vec![0u8; head_pattern.len()];
            let mut got_tail = vec![0u8; tail_pattern.len()];
            tmp.file.read_exact_at(&mut got_head, p1_start).unwrap();
            tmp.file
                .read_exact_at(&mut got_tail, p1_end - tail_pattern.len() as u64)
                .unwrap();
            assert_eq!(got_head, head_pattern);
            assert_eq!(got_tail, tail_pattern);

            // Refuses if a FERRAID_META_TYPE_GUID partition already exists.
            let err =
                plan_append_meta_partition(&updated_table, MEMBER_META_TAIL_BYTES, "keeppool")
                    .unwrap_err();
            assert!(
                err.to_string().contains("already contains"),
                "unexpected error: {err:#}"
            );
        }

        // Refuses with actionable --mode external hint when < 16 MiB free at GPT tail.
        let dev_len = 64u64 << 20;
        let lbs = 512u64;
        let (_, last_usable) = usable_lba_bounds(dev_len, lbs).unwrap();
        let full_table = GptTable {
            logical_bs: lbs,
            disk_guid: generate_gpt_uuid().unwrap(),
            first_usable_lba: 34,
            last_usable_lba: last_usable,
            partitions: vec![GptPartition {
                part_num: 1,
                type_guid: LINUX_FILESYSTEM_TYPE_GUID_BYTES,
                part_uuid: generate_gpt_uuid().unwrap(),
                first_lba: 2048,
                last_lba: last_usable - 1024, // only 512 KiB free
                attributes: 0,
                name: "full-data".into(),
            }],
        };
        let err =
            plan_append_meta_partition(&full_table, MEMBER_META_TAIL_BYTES, "pool0").unwrap_err();
        let msg = format!("{err:#}");
        assert!(msg.contains("--mode external"), "unexpected error: {msg}");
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
                    plan_member_gpt(
                        dev_len,
                        lbs,
                        MemberRole::Data,
                        "ferraid-data-pool0",
                        "pool0",
                        MEMBER_META_TAIL_BYTES,
                    )
                    .unwrap(),
                ),
                (
                    "parity",
                    plan_member_gpt(
                        dev_len,
                        lbs,
                        MemberRole::Parity,
                        "ferraid-parity-pool0",
                        "pool0",
                        MEMBER_META_TAIL_BYTES,
                    )
                    .unwrap(),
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
