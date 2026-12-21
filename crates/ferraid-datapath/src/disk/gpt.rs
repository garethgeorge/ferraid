//! Pure-Rust UEFI GPT reader, writer, validator, and Ferraid layout planners.
//!
//! Zero external crates:
//! - Table-driven IEEE 802.3 CRC32 (polynomial `0xEDB8_8320`)
//! - Protective MBR (LBA 0) + Primary GPT (LBA 1..) + Backup GPT (last LBAs)
//! - 1 MiB-aligned GPT planning ([`plan_member_gpt`]: payload partition +
//!   optional 1 MiB tail config replica partition, with bit-for-bit identical
//!   payload sizes on equal-sized data and parity disks when reserving
//!   tail headroom under `--config-placement parity`)
//! - Non-destructive config-partition append in any free GPT slack `>= 8 KiB` for
//!   `--keep-existing-data` ([`plan_append_meta_partition`])
//! - Safe `BLKRRPART` partition-table reread helper (no-op on regular files)

use std::collections::BTreeSet;
use std::fs::File;
use std::os::unix::fs::{FileExt, FileTypeExt};
use std::os::unix::io::AsRawFd;

use anyhow::{Context, Result, ensure};
use ferraid_core::blockdev::AlignedBuf;
use ferraid_core::format::config_page::CONFIG_MIN_BYTES;
use ferraid_core::layout::align_down;
use ferraid_core::meta::{
    Guid, IntentPartUuid, MemberRole, MetaPartUuid, PartUuid, PayloadPartUuid,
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
#[cfg(any(test, feature = "test-utils"))]
pub const LINUX_FILESYSTEM_TYPE_GUID: &str = "0FC63DAF-8483-4772-8E79-3D69D8477DE4";

/// Mixed-endian on-disk UEFI GPT bytes for [`LINUX_FILESYSTEM_TYPE_GUID`].
pub const LINUX_FILESYSTEM_TYPE_GUID_BYTES: [u8; 16] = [
    0xAF, 0x3D, 0xC6, 0x0F, 0x83, 0x84, 0x72, 0x47, 0x8E, 0x79, 0x3D, 0x69, 0xD8, 0x47, 0x7D, 0xE4,
];

/// GPT Partition Type GUID (RFC 4122 v4 / variant 1) for parity Partition 1
/// (positional parity payload).
pub const FERRAID_PARITY_TYPE_GUID: &str = "66657272-6169-4470-8000-706172697479";

/// GPT Partition Type GUID (RFC 4122 v4 / variant 1) for dedicated member
/// Partition 2 (ConfigPage A/B).
pub const FERRAID_META_TYPE_GUID: &str = "66657272-6169-446D-8000-6D6574610001";

/// GPT Partition Type GUID (RFC 4122 v4 / variant 1) for a dedicated parity
/// write-intent partition.
pub const FERRAID_INTENT_TYPE_GUID: &str = "66657272-6169-4469-8000-696e74656e74";

/// Mixed-endian on-disk UEFI GPT bytes for [`FERRAID_PARITY_TYPE_GUID`].
pub const FERRAID_PARITY_TYPE_GUID_BYTES: [u8; 16] = [
    0x72, 0x72, 0x65, 0x66, 0x69, 0x61, 0x70, 0x44, 0x80, 0x00, 0x70, 0x61, 0x72, 0x69, 0x74, 0x79,
];

/// Mixed-endian on-disk UEFI GPT bytes for [`FERRAID_META_TYPE_GUID`].
pub const FERRAID_META_TYPE_GUID_BYTES: [u8; 16] = [
    0x72, 0x72, 0x65, 0x66, 0x69, 0x61, 0x6D, 0x44, 0x80, 0x00, 0x6D, 0x65, 0x74, 0x61, 0x00, 0x01,
];

/// Mixed-endian on-disk UEFI GPT bytes for [`FERRAID_INTENT_TYPE_GUID`].
pub const FERRAID_INTENT_TYPE_GUID_BYTES: [u8; 16] = [
    0x72, 0x72, 0x65, 0x66, 0x69, 0x61, 0x69, 0x44, 0x80, 0x00, 0x69, 0x6e, 0x74, 0x65, 0x6e, 0x74,
];

/// EFI System Partition (ESP) GPT type GUID (`C12A7328-F81F-11D2-BA4B-00A0C93EC93B`).
#[cfg(any(test, feature = "test-utils"))]
pub const EFI_SYSTEM_TYPE_GUID: &str = "C12A7328-F81F-11D2-BA4B-00A0C93EC93B";

/// Mixed-endian on-disk UEFI GPT bytes for EFI System Partition (`C12A7328-F81F-11D2-BA4B-00A0C93EC93B`).
pub const EFI_SYSTEM_TYPE_GUID_BYTES: [u8; 16] = [
    0x28, 0x73, 0x2A, 0xC1, 0x1F, 0xF8, 0xD2, 0x11, 0xBA, 0x4B, 0x00, 0xA0, 0xC9, 0x3E, 0xC9, 0x3B,
];

/// BIOS Boot Partition GPT type GUID (`21686148-6449-6E6F-744E-656564454649`).
#[cfg(any(test, feature = "test-utils"))]
pub const BIOS_BOOT_TYPE_GUID: &str = "21686148-6449-6E6F-744E-656564454649";

/// Mixed-endian on-disk UEFI GPT bytes for BIOS Boot Partition (`21686148-6449-6E6F-744E-656564454649`).
pub const BIOS_BOOT_TYPE_GUID_BYTES: [u8; 16] = [
    0x48, 0x61, 0x68, 0x21, 0x49, 0x64, 0x6F, 0x6E, 0x74, 0x4E, 0x65, 0x65, 0x64, 0x45, 0x46, 0x49,
];

/// Microsoft Reserved Partition (MSR) GPT type GUID (`E3C9E316-0B5C-4DB8-817D-F92DF00215AE`).
#[cfg(any(test, feature = "test-utils"))]
pub const MICROSOFT_RESERVED_TYPE_GUID: &str = "E3C9E316-0B5C-4DB8-817D-F92DF00215AE";

/// Mixed-endian on-disk UEFI GPT bytes for Microsoft Reserved Partition (`E3C9E316-0B5C-4DB8-817D-F92DF00215AE`).
pub const MICROSOFT_RESERVED_TYPE_GUID_BYTES: [u8; 16] = [
    0x16, 0xE3, 0xC9, 0xE3, 0x5C, 0x0B, 0xB8, 0x4D, 0x81, 0x7D, 0xF9, 0x2D, 0xF0, 0x02, 0x15, 0xAE,
];

/// Linux Swap Partition GPT type GUID (`0657FD6D-A4AB-43C4-84E5-0933C84B4F4F`).
#[cfg(any(test, feature = "test-utils"))]
pub const LINUX_SWAP_TYPE_GUID: &str = "0657FD6D-A4AB-43C4-84E5-0933C84B4F4F";

/// Mixed-endian on-disk UEFI GPT bytes for Linux Swap Partition (`0657FD6D-A4AB-43C4-84E5-0933C84B4F4F`).
pub const LINUX_SWAP_TYPE_GUID_BYTES: [u8; 16] = [
    0x6D, 0xFD, 0x57, 0x06, 0xAB, 0xA4, 0xC4, 0x43, 0x84, 0xE5, 0x09, 0x33, 0xC8, 0x4B, 0x4F, 0x4F,
];

/// True when `type_guid` is a Ferraid internal type (parity/meta/intent) or a
/// firmware/non-data system partition type (ESP, BIOS Boot, MSR, Linux Swap)
/// that must never be auto-selected as an adoptable data payload.
pub fn is_non_adoptable_gpt_type(type_guid: &[u8; 16]) -> bool {
    *type_guid == FERRAID_PARITY_TYPE_GUID_BYTES
        || *type_guid == FERRAID_META_TYPE_GUID_BYTES
        || *type_guid == FERRAID_INTENT_TYPE_GUID_BYTES
        || *type_guid == EFI_SYSTEM_TYPE_GUID_BYTES
        || *type_guid == BIOS_BOOT_TYPE_GUID_BYTES
        || *type_guid == MICROSOFT_RESERVED_TYPE_GUID_BYTES
        || *type_guid == LINUX_SWAP_TYPE_GUID_BYTES
}

/// Parse a canonical hyphenated GUID (`xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx`)
/// into its 16-byte UEFI GPT mixed-endian representation (first three groups
/// little-endian, last two big-endian).
#[cfg(test)]
fn parse_gpt_guid(s: &str) -> Option<[u8; 16]> {
    let b = s.as_bytes();
    if b.len() != 36 || b[8] != b'-' || b[13] != b'-' || b[18] != b'-' || b[23] != b'-' {
        return None;
    }
    let hex_byte = |hi: u8, lo: u8| -> Option<u8> {
        let nibble = |c: u8| match c {
            b'0'..=b'9' => Some(c - b'0'),
            b'a'..=b'f' => Some(c - b'a' + 10),
            b'A'..=b'F' => Some(c - b'A' + 10),
            _ => None,
        };
        Some((nibble(hi)? << 4) | nibble(lo)?)
    };
    let mut raw = [0u8; 16];
    let offsets = [0, 2, 4, 6, 9, 11, 14, 16, 19, 21, 24, 26, 28, 30, 32, 34];
    for (dst, &off) in raw.iter_mut().zip(offsets.iter()) {
        *dst = hex_byte(b[off], b[off + 1])?;
    }
    // GPT mixed-endian: reverse groups 0..4, 4..6, 6..8; keep 8..16 big-endian.
    raw[0..4].reverse();
    raw[4..6].reverse();
    raw[6..8].reverse();
    Some(raw)
}

/// Format a 16-byte UEFI GPT mixed-endian GUID into canonical lowercase
/// hyphenated form (`xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx`).
pub fn format_gpt_guid(bytes: &[u8; 16]) -> String {
    gpt_bytes_to_guid(bytes).to_string()
}

/// Convert a 16-byte UEFI GPT mixed-endian GUID to a [`Guid`] (canonical big-endian).
pub fn gpt_bytes_to_guid(bytes: &[u8; 16]) -> Guid {
    let mut g = *bytes;
    g[0..4].reverse();
    g[4..6].reverse();
    g[6..8].reverse();
    Guid(g)
}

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
/// order using `getrandom(2)`.
pub fn generate_gpt_uuid() -> Result<[u8; 16]> {
    let mut raw = [0u8; 16];
    crate::disk::device::fill_random_bytes(&mut raw)?;
    // In GPT mixed-endian layout, group 3 (bytes 6..8) is little-endian so the
    // high version byte sits at index 7; group 4 (bytes 8..10) is big-endian so
    // the variant byte sits at index 8.
    raw[7] = (raw[7] & 0x0F) | 0x40;
    raw[8] = (raw[8] & 0x3F) | 0x80;
    Ok(raw)
}

// ---- Public GPT types ----------------------------------------------------

/// One GPT partition entry parsed from or passed to a UEFI GPT table.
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
    /// Partition name (UTF-16LE encoded, up to 36 UTF-16 code units).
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

    /// UniquePartitionGUID converted to canonical [`Guid`].
    pub fn part_uuid_guid(&self) -> Guid {
        gpt_bytes_to_guid(&self.part_uuid)
    }

    /// UniquePartitionGUID converted to a validated non-zero [`PartUuid`].
    pub fn part_uuid_typed(&self) -> Option<PartUuid> {
        PartUuid::try_new(self.part_uuid_guid())
    }

    /// UniquePartitionGUID as [`PayloadPartUuid`] when this partition is not a
    /// `FERRAID_META_TYPE_GUID` or `FERRAID_INTENT_TYPE_GUID` partition and is non-zero.
    pub fn payload_part_uuid(&self) -> Option<PayloadPartUuid> {
        if self.type_guid == FERRAID_META_TYPE_GUID_BYTES
            || self.type_guid == FERRAID_INTENT_TYPE_GUID_BYTES
        {
            return None;
        }
        PayloadPartUuid::try_new(self.part_uuid_guid())
    }

    /// UniquePartitionGUID as [`MetaPartUuid`] only when `type_guid` matches
    /// [`FERRAID_META_TYPE_GUID_BYTES`] and is non-zero.
    pub fn meta_part_uuid(&self) -> Option<MetaPartUuid> {
        if self.type_guid != FERRAID_META_TYPE_GUID_BYTES {
            return None;
        }
        MetaPartUuid::try_new(self.part_uuid_guid())
    }

    /// UniquePartitionGUID as [`IntentPartUuid`] only when `type_guid` matches
    /// [`FERRAID_INTENT_TYPE_GUID_BYTES`] and is non-zero.
    pub fn intent_part_uuid(&self) -> Option<IntentPartUuid> {
        if self.type_guid != FERRAID_INTENT_TYPE_GUID_BYTES {
            return None;
        }
        IntentPartUuid::try_new(self.part_uuid_guid())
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

    /// Look up a partition by its 1-based kernel slot index.
    ///
    /// Restricted to `pub(crate)` and intended ONLY for
    /// [`crate::disk::device::verify_kernel_partition_in_gpt`], which
    /// cross-checks the kernel's sysfs `start`/`size` (512-byte sectors)
    /// against the GPT partition bounds.
    pub(crate) fn partition_for_kernel_slot(&self, part_num: u32) -> Option<&GptPartition> {
        self.partitions.iter().find(|p| p.part_num == part_num)
    }

    /// Look up a partition by its canonical [`PartUuid`] or [`Guid`].
    /// Returns `None` for the all-zero [`Guid`].
    pub fn find_by_part_uuid(&self, uuid: impl Into<Guid>) -> Option<&GptPartition> {
        let guid = uuid.into();
        if guid.is_zero() {
            return None;
        }
        self.partitions.iter().find(|p| p.part_uuid_guid() == guid)
    }

    /// Return all partitions carrying the given mixed-endian type GUID.
    pub fn find_by_type(&self, type_guid: &[u8; 16]) -> Vec<&GptPartition> {
        self.partitions
            .iter()
            .filter(|p| p.type_guid == *type_guid)
            .collect()
    }

    /// Return the unique partition carrying the given mixed-endian type GUID,
    /// or `None` if zero or multiple partitions match.
    pub fn find_unique_by_type(&self, type_guid: &[u8; 16]) -> Option<&GptPartition> {
        let mut matches = self.partitions.iter().filter(|p| p.type_guid == *type_guid);
        let first = matches.next()?;
        if matches.next().is_some() {
            return None;
        }
        Some(first)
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
#[cfg(test)]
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

fn encode_partition_entry(part: &GptPartition, dst: &mut [u8]) {
    debug_assert_eq!(dst.len(), GPT_ENTRY_SIZE as usize);
    dst.fill(0);
    dst[0..16].copy_from_slice(&part.type_guid);
    dst[16..32].copy_from_slice(&part.part_uuid);
    dst[32..40].copy_from_slice(&part.first_lba.to_le_bytes());
    dst[40..48].copy_from_slice(&part.last_lba.to_le_bytes());
    dst[48..56].copy_from_slice(&part.attributes.to_le_bytes());
    dst[56..128].copy_from_slice(&encode_gpt_name(&part.name));
}

// ---- Reader / Validator --------------------------------------------------

/// Positioned exact-read abstraction for zero-syscall in-memory GPT parsing
/// (e.g. libFuzzer `fuzz_gpt` over `&[u8]`) alongside real [`std::fs::File`]
/// handles (`F7`).
pub trait ReadAt {
    fn read_exact_at(&self, buf: &mut [u8], offset: u64) -> std::io::Result<()>;
}

impl ReadAt for File {
    fn read_exact_at(&self, buf: &mut [u8], offset: u64) -> std::io::Result<()> {
        FileExt::read_exact_at(self, buf, offset)
    }
}

impl ReadAt for [u8] {
    fn read_exact_at(&self, buf: &mut [u8], offset: u64) -> std::io::Result<()> {
        let start = usize::try_from(offset).map_err(|_| {
            std::io::Error::new(
                std::io::ErrorKind::UnexpectedEof,
                "GPT read offset overflows usize",
            )
        })?;
        let end = start.checked_add(buf.len()).ok_or_else(|| {
            std::io::Error::new(
                std::io::ErrorKind::UnexpectedEof,
                "GPT read range overflows usize",
            )
        })?;
        if end > self.len() {
            return Err(std::io::Error::new(
                std::io::ErrorKind::UnexpectedEof,
                "unexpected end of GPT slice",
            ));
        }
        buf.copy_from_slice(&self[start..end]);
        Ok(())
    }
}

impl ReadAt for &[u8] {
    fn read_exact_at(&self, buf: &mut [u8], offset: u64) -> std::io::Result<()> {
        <[u8] as ReadAt>::read_exact_at(*self, buf, offset)
    }
}

impl ReadAt for Vec<u8> {
    fn read_exact_at(&self, buf: &mut [u8], offset: u64) -> std::io::Result<()> {
        <[u8] as ReadAt>::read_exact_at(self.as_slice(), buf, offset)
    }
}

/// Single-pass GPT header presence and parsed table probe result.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GptProbe {
    /// True if `"EFI PART"` signature is present at Primary LBA 1.
    pub primary_sig: bool,
    /// True if `"EFI PART"` signature is present at Backup last LBA (`!= 1`).
    pub backup_sig: bool,
    /// Validated primary (or fallback backup) GPT table, if any.
    pub table: Option<GptTable>,
}

fn read_gpt_header_sector<R: ReadAt + ?Sized>(
    reader: &R,
    dev_len: u64,
    logical_bs: u64,
    header_lba: u64,
) -> Result<Option<AlignedBuf>> {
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

    let mut hdr = AlignedBuf::new(logical_bs as usize);
    reader
        .read_exact_at(hdr.as_mut_slice(), hdr_off)
        .with_context(|| format!("read GPT header at LBA {header_lba}"))?;

    if hdr[0..8] != GPT_SIGNATURE {
        return Ok(None);
    }
    Ok(Some(hdr))
}

fn parse_gpt_from_header<R: ReadAt + ?Sized>(
    reader: &R,
    dev_len: u64,
    logical_bs: u64,
    header_lba: u64,
    hdr: &[u8],
) -> Result<Option<GptTable>> {
    let total_lbas = dev_len / logical_bs;
    if header_lba == 0 || header_lba >= total_lbas {
        return Ok(None);
    }

    let revision = u32::from_le_bytes(hdr[8..12].try_into().unwrap());
    if revision != GPT_REVISION_1_0 {
        return Ok(None);
    }

    let header_size = u32::from_le_bytes(hdr[12..16].try_into().unwrap());
    if header_size < GPT_HEADER_SIZE || u64::from(header_size) > logical_bs {
        return Ok(None);
    }
    if hdr[20..24] != [0u8; 4] {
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
    let alternate_lba = u64::from_le_bytes(hdr[32..40].try_into().unwrap());
    if alternate_lba == 0 || alternate_lba >= total_lbas || alternate_lba == my_lba {
        return Ok(None);
    }

    let first_usable_lba = u64::from_le_bytes(hdr[40..48].try_into().unwrap());
    let last_usable_lba = u64::from_le_bytes(hdr[48..56].try_into().unwrap());
    if first_usable_lba < 2 || first_usable_lba > last_usable_lba || last_usable_lba >= total_lbas {
        return Ok(None);
    }
    if header_lba == 1 {
        if alternate_lba <= last_usable_lba {
            return Ok(None);
        }
    } else if alternate_lba != 1 || last_usable_lba >= header_lba {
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
    let entry_lbas = entries_bytes.div_ceil(logical_bs);
    let Some(entry_last_lba) = entry_lba.checked_add(entry_lbas - 1) else {
        return Ok(None);
    };
    if entry_lba == 0 || entry_last_lba >= total_lbas {
        return Ok(None);
    }
    if header_lba == 1 {
        if entry_lba < 2 || entry_last_lba >= first_usable_lba {
            return Ok(None);
        }
    } else if entry_lba <= last_usable_lba || entry_last_lba >= header_lba {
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

    let Some(entries_aligned_len) = entry_lbas.checked_mul(logical_bs) else {
        return Ok(None);
    };
    if entries_off
        .checked_add(entries_aligned_len)
        .is_none_or(|e| e > dev_len)
    {
        return Ok(None);
    }
    let mut entries_raw = AlignedBuf::new(entries_aligned_len as usize);
    reader
        .read_exact_at(entries_raw.as_mut_slice(), entries_off)
        .with_context(|| format!("read GPT partition entries at LBA {entry_lba}"))?;
    let entries_buf = &entries_raw.as_slice()[..entries_bytes as usize];

    if crc32_ieee(entries_buf) != stored_entries_crc {
        return Ok(None);
    }

    let mut partitions = Vec::new();
    let mut seen_part_uuids = BTreeSet::new();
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
        if part_uuid == [0u8; 16] || !seen_part_uuids.insert(part_uuid) {
            return Ok(None);
        }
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

    let mut intervals: Vec<(u64, u64)> = partitions
        .iter()
        .map(|p| (p.first_lba, p.last_lba))
        .collect();
    intervals.sort_unstable_by_key(|&(start, _)| start);
    for pair in intervals.windows(2) {
        if pair[0].1 >= pair[1].0 {
            return Ok(None);
        }
    }

    Ok(Some(GptTable {
        logical_bs,
        disk_guid,
        first_usable_lba,
        last_usable_lba,
        partitions,
    }))
}

/// Try to read and fully validate one GPT header + partition entry array at
/// `header_lba` from any [`ReadAt`] source. Returns `Ok(None)` if no valid GPT
/// is present at `header_lba`. Genuine reader IO errors are returned as `Err`.
pub fn read_gpt_at_from<R: ReadAt + ?Sized>(
    reader: &R,
    dev_len: u64,
    logical_bs: u64,
    header_lba: u64,
) -> Result<Option<GptTable>> {
    validate_logical_bs(logical_bs)?;
    let Some(hdr) = read_gpt_header_sector(reader, dev_len, logical_bs, header_lba)? else {
        return Ok(None);
    };
    parse_gpt_from_header(reader, dev_len, logical_bs, header_lba, &hdr)
}

/// Try to read and fully validate one GPT header + partition entry array at
/// `header_lba`. Returns `Ok(None)` if no valid GPT is present at `header_lba`
/// (wrong magic, bad header CRC32, bad array CRC32, or malformed bounds).
/// Genuine OS IO errors are returned as `Err`.
#[cfg(any(test, feature = "test-utils"))]
pub fn read_gpt_at(
    file: &File,
    dev_len: u64,
    logical_bs: u64,
    header_lba: u64,
) -> Result<Option<GptTable>> {
    read_gpt_at_from(file, dev_len, logical_bs, header_lba)
}

fn read_or_probe_gpt<R: ReadAt + ?Sized>(
    reader: &R,
    dev_len: u64,
    logical_bs: u64,
    probe_backup_sig: bool,
) -> Result<GptProbe> {
    let total_lbas = dev_len / logical_bs;
    if total_lbas < 2 {
        return Ok(GptProbe {
            primary_sig: false,
            backup_sig: false,
            table: None,
        });
    }

    let primary_hdr = read_gpt_header_sector(reader, dev_len, logical_bs, 1)?;
    let primary_sig = primary_hdr.is_some();
    let mut table = if total_lbas >= 6
        && let Some(ref hdr) = primary_hdr
    {
        parse_gpt_from_header(reader, dev_len, logical_bs, 1, hdr)?
    } else {
        None
    };

    let backup_lba = total_lbas - 1;
    let need_backup = backup_lba != 1 && (probe_backup_sig || (table.is_none() && total_lbas >= 6));
    let backup_hdr = if need_backup {
        read_gpt_header_sector(reader, dev_len, logical_bs, backup_lba)?
    } else {
        None
    };
    let backup_sig = backup_hdr.is_some();
    if table.is_none()
        && total_lbas >= 6
        && let Some(ref hdr) = backup_hdr
    {
        table = parse_gpt_from_header(reader, dev_len, logical_bs, backup_lba, hdr)?;
        if table.is_some() {
            log::warn!(
                "primary GPT at LBA 1 missing or invalid; using valid backup GPT at LBA {backup_lba}"
            );
        }
    }

    Ok(GptProbe {
        primary_sig,
        backup_sig,
        table,
    })
}

/// Read and validate the UEFI GPT from any [`ReadAt`] source (`File`, `&[u8]`,
/// `[u8]`, `Vec<u8>`), validating signature (`"EFI PART"`), header CRC32, and
/// partition-entry array CRC32.
///
/// Checks the Primary GPT at LBA 1 first; if missing or corrupt, cleanly falls
/// back to the Backup GPT at `total_lbas - 1`. Returns `Ok(None)` if neither
/// holds a valid GPT.
pub fn read_gpt_from<R: ReadAt + ?Sized>(
    reader: &R,
    dev_len: u64,
    logical_bs: u64,
) -> Result<Option<GptTable>> {
    validate_logical_bs(logical_bs)?;
    if dev_len / logical_bs < 6 {
        return Ok(None);
    }
    Ok(read_or_probe_gpt(reader, dev_len, logical_bs, false)?.table)
}

/// Read and validate the UEFI GPT from `file`, validating signature
/// (`"EFI PART"`), header CRC32, and partition-entry array CRC32.
///
/// Checks the Primary GPT at LBA 1 first; if missing or corrupt, cleanly falls
/// back to the Backup GPT at `total_lbas - 1`. Returns `Ok(None)` if neither
/// holds a valid GPT.
pub fn read_gpt(file: &File, dev_len: u64, logical_bs: u64) -> Result<Option<GptTable>> {
    read_gpt_from(file, dev_len, logical_bs)
}

/// Single-pass GPT probe over any [`ReadAt`] source: checks Primary (LBA 1) and
/// Backup (last LBA) `"EFI PART"` signatures and validates Primary (falling back
/// to Backup) without re-reading either header sector.
pub fn probe_gpt_from<R: ReadAt + ?Sized>(
    reader: &R,
    dev_len: u64,
    logical_bs: u64,
) -> Result<GptProbe> {
    if !(512..=4096).contains(&logical_bs) || !logical_bs.is_power_of_two() {
        return Ok(GptProbe {
            primary_sig: false,
            backup_sig: false,
            table: None,
        });
    }
    read_or_probe_gpt(reader, dev_len, logical_bs, true)
}

/// Single-pass GPT probe: checks Primary (LBA 1) and Backup (last LBA)
/// `"EFI PART"` signatures and validates Primary (falling back to Backup)
/// without re-reading either header sector.
pub fn probe_gpt(file: &File, dev_len: u64, logical_bs: u64) -> Result<GptProbe> {
    probe_gpt_from(file, dev_len, logical_bs)
}

// ---- Writer --------------------------------------------------------------

struct EncodedGptLayout {
    pmbr: AlignedBuf,
    primary_hdr: AlignedBuf,
    backup_hdr: AlignedBuf,
    entries_buf: AlignedBuf,
    backup_entries_off: u64,
    backup_hdr_off: u64,
    primary_entries_off: u64,
    primary_hdr_off: u64,
    table: GptTable,
}

fn encode_gpt_layout_parts(
    dev_len: u64,
    logical_bs: u64,
    disk_guid: [u8; 16],
    partitions: &[GptPartition],
) -> Result<EncodedGptLayout> {
    let (total_lbas, array_lbas, first_usable_lba, last_usable_lba) =
        standard_gpt_bounds(dev_len, logical_bs)?;

    let mut seen_nums = BTreeSet::new();
    let mut seen_uuids = BTreeSet::new();
    let mut intervals: Vec<(u64, u64, u32)> = Vec::with_capacity(partitions.len());
    for part in partitions {
        ensure!(
            part.part_num >= 1 && part.part_num <= GPT_ENTRY_COUNT,
            "partition number {} out of range 1..={GPT_ENTRY_COUNT}",
            part.part_num
        );
        ensure!(
            seen_nums.insert(part.part_num),
            "duplicate partition number {}",
            part.part_num
        );
        ensure!(
            part.type_guid != [0u8; 16],
            "partition {} has all-zero type GUID",
            part.part_num
        );
        ensure!(
            part.part_uuid != [0u8; 16],
            "partition {} has all-zero unique partition GUID",
            part.part_num
        );
        ensure!(
            seen_uuids.insert(part.part_uuid),
            "duplicate partition GUID {}",
            part.part_uuid_str()
        );
        ensure!(
            part.first_lba <= part.last_lba,
            "partition {} has inverted LBA range {}..={}",
            part.part_num,
            part.first_lba,
            part.last_lba
        );
        ensure!(
            part.first_lba >= first_usable_lba && part.last_lba <= last_usable_lba,
            "partition {} LBA range {}..={} outside usable bounds {}..={}",
            part.part_num,
            part.first_lba,
            part.last_lba,
            first_usable_lba,
            last_usable_lba
        );
        intervals.push((part.first_lba, part.last_lba, part.part_num));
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
    let mut entries_buf = AlignedBuf::new(array_bytes);
    let esz = GPT_ENTRY_SIZE as usize;
    for part in partitions {
        let slot = (part.part_num - 1) as usize;
        encode_partition_entry(
            part,
            &mut entries_buf.as_mut_slice()[slot * esz..(slot + 1) * esz],
        );
    }
    let entries_crc = crc32_ieee(entries_buf.as_slice());

    let backup_hdr_lba = total_lbas - 1;
    let backup_entries_lba = backup_hdr_lba - array_lbas;

    let mut pmbr = AlignedBuf::new(logical_bs as usize);
    pmbr.as_mut_slice()
        .copy_from_slice(&build_protective_mbr(total_lbas, logical_bs));
    let mut primary_hdr = AlignedBuf::new(logical_bs as usize);
    primary_hdr
        .as_mut_slice()
        .copy_from_slice(&build_gpt_header(
            logical_bs,
            1,
            backup_hdr_lba,
            first_usable_lba,
            last_usable_lba,
            disk_guid,
            2,
            entries_crc,
        ));
    let mut backup_hdr = AlignedBuf::new(logical_bs as usize);
    backup_hdr.as_mut_slice().copy_from_slice(&build_gpt_header(
        logical_bs,
        backup_hdr_lba,
        1,
        first_usable_lba,
        last_usable_lba,
        disk_guid,
        backup_entries_lba,
        entries_crc,
    ));

    let mut out_parts: Vec<GptPartition> = partitions
        .iter()
        .cloned()
        .map(|mut p| {
            p.name = decode_gpt_name(&encode_gpt_name(&p.name));
            p
        })
        .collect();
    out_parts.sort_by_key(|p| p.part_num);

    Ok(EncodedGptLayout {
        pmbr,
        primary_hdr,
        backup_hdr,
        entries_buf,
        backup_entries_off: backup_entries_lba * logical_bs,
        backup_hdr_off: backup_hdr_lba * logical_bs,
        primary_entries_off: 2 * logical_bs,
        primary_hdr_off: logical_bs,
        table: GptTable {
            logical_bs,
            disk_guid,
            first_usable_lba,
            last_usable_lba,
            partitions: out_parts,
        },
    })
}

/// Write a complete UEFI-compliant Protective MBR (LBA 0), Primary GPT
/// (LBA 1..), and Backup GPT (last LBAs) into an in-memory disk image buffer
/// (zero syscalls — used by in-memory tests, `fuzz_gpt`, and seed emission).
pub fn write_gpt_to_slice(
    buf: &mut [u8],
    logical_bs: u64,
    disk_guid: [u8; 16],
    partitions: &[GptPartition],
) -> Result<GptTable> {
    let encoded = encode_gpt_layout_parts(buf.len() as u64, logical_bs, disk_guid, partitions)?;
    let write_at = |dst: &mut [u8], src: &[u8], off: u64| {
        let start = off as usize;
        dst[start..start + src.len()].copy_from_slice(src);
    };
    write_at(
        buf,
        encoded.entries_buf.as_slice(),
        encoded.backup_entries_off,
    );
    write_at(buf, encoded.backup_hdr.as_slice(), encoded.backup_hdr_off);
    write_at(
        buf,
        encoded.entries_buf.as_slice(),
        encoded.primary_entries_off,
    );
    write_at(buf, encoded.primary_hdr.as_slice(), encoded.primary_hdr_off);
    write_at(buf, encoded.pmbr.as_slice(), 0);
    Ok(encoded.table)
}

/// Write a complete UEFI-compliant Protective MBR (LBA 0), Primary GPT
/// (LBA 1..), and Backup GPT (last LBAs), then flush durably (`sync_data`).
pub fn write_gpt_layout(
    file: &File,
    dev_len: u64,
    logical_bs: u64,
    disk_guid: [u8; 16],
    partitions: &[GptPartition],
) -> Result<GptTable> {
    let encoded = encode_gpt_layout_parts(dev_len, logical_bs, disk_guid, partitions)?;

    // Write Backup GPT, then Primary GPT, then Protective MBR, then sync_data.
    file.write_all_at(encoded.entries_buf.as_slice(), encoded.backup_entries_off)
        .context("write backup GPT partition entry array")?;
    file.write_all_at(encoded.backup_hdr.as_slice(), encoded.backup_hdr_off)
        .context("write backup GPT header")?;
    file.write_all_at(encoded.entries_buf.as_slice(), encoded.primary_entries_off)
        .context("write primary GPT partition entry array")?;
    file.write_all_at(encoded.primary_hdr.as_slice(), encoded.primary_hdr_off)
        .context("write primary GPT header")?;
    file.write_all_at(encoded.pmbr.as_slice(), 0)
        .context("write protective MBR")?;
    file.sync_data().context("sync GPT layout to disk")?;

    Ok(encoded.table)
}

// ---- Member GPT Layout Planners ------------------------------------------

/// Default dedicated metadata config replica size on freshly formatted
/// member disks (`1 MiB`, 1 MiB-aligned).
pub const DEFAULT_META_PARTITION_BYTES: u64 = GPT_ALIGN_1MIB;

/// Typed GPT layout planned for a freshly formatted member disk.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PlannedFreshGpt {
    /// Payload partition (data or parity).
    pub payload: GptPartition,
    /// Optional dedicated `FERRAID_META_TYPE_GUID` config replica partition.
    pub meta: Option<GptPartition>,
}

impl PlannedFreshGpt {
    /// Return all planned partitions in slot order for [`write_gpt_layout`].
    pub fn partitions(&self) -> Vec<GptPartition> {
        let mut out = Vec::with_capacity(if self.meta.is_some() { 2 } else { 1 });
        out.push(self.payload.clone());
        if let Some(ref m) = self.meta {
            out.push(m.clone());
        }
        out
    }
}

/// Typed GPT layout planned when non-destructively appending a
/// `FERRAID_META_TYPE_GUID` partition to an existing UEFI GPT disk.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PlannedAppendMeta {
    /// Complete sorted partition list (existing entries preserved verbatim
    /// plus `meta`) ready for [`write_gpt_layout`].
    pub all_partitions: Vec<GptPartition>,
    /// Newly appended `FERRAID_META_TYPE_GUID` partition entry.
    pub meta: GptPartition,
}

/// Plan a 1 MiB-aligned UEFI GPT layout for a freshly formatted member disk
/// (data or parity):
///
/// - Payload partition (`[1 MiB .. payload_end)`):
///   - `MemberRole::Data`: `LINUX_FILESYSTEM_TYPE_GUID_BYTES`
///   - `MemberRole::Parity`: `FERRAID_PARITY_TYPE_GUID_BYTES`
/// - When `has_config == true`, metadata partition (`[payload_end .. tail_end)`,
///   exact `DEFAULT_META_PARTITION_BYTES` = 1 MiB): `FERRAID_META_TYPE_GUID_BYTES`.
/// - When `has_config == false` and `reserve_tail_bytes > 0` (e.g. a data
///   disk under `ConfigPlacement::Parity`), reserves `reserve_tail_bytes` at
///   the aligned tail so equal-sized data and parity disks get bit-for-bit
///   identical payload bounds.
pub fn plan_member_gpt(
    dev_len: u64,
    logical_bs: u64,
    role: MemberRole,
    payload_label: &str,
    pool_name: &str,
    has_config: bool,
    reserve_tail_bytes: u64,
) -> Result<PlannedFreshGpt> {
    let (_, _, first_usable_lba, last_usable_lba) = standard_gpt_bounds(dev_len, logical_bs)?;
    let tail_bytes = if has_config {
        reserve_tail_bytes.max(DEFAULT_META_PARTITION_BYTES)
    } else {
        reserve_tail_bytes
    };
    ensure!(
        tail_bytes.is_multiple_of(GPT_ALIGN_1MIB),
        "tail_bytes ({tail_bytes}) must be a 1 MiB multiple"
    );

    let usable_end_bytes = (last_usable_lba + 1) * logical_bs;
    let tail_end = align_down(usable_end_bytes, GPT_ALIGN_1MIB);
    let payload_end = tail_end.checked_sub(tail_bytes).ok_or_else(|| {
        anyhow::anyhow!("disk too small ({dev_len} B) for {tail_bytes} B tail reservation")
    })?;
    let payload_start = GPT_ALIGN_1MIB;
    ensure!(
        payload_end > payload_start,
        "disk too small ({dev_len} B): no room for payload partition before {tail_bytes} B tail"
    );

    let payload_first_lba = payload_start / logical_bs;
    let payload_last_lba = payload_end / logical_bs - 1;
    let tail_last_lba = tail_end / logical_bs - 1;
    ensure!(
        payload_first_lba >= first_usable_lba && tail_last_lba <= last_usable_lba,
        "planned partitions outside usable bounds {first_usable_lba}..={last_usable_lba}"
    );

    let payload_type = match role {
        MemberRole::Data => LINUX_FILESYSTEM_TYPE_GUID_BYTES,
        MemberRole::Parity => FERRAID_PARITY_TYPE_GUID_BYTES,
    };

    let payload = GptPartition {
        part_num: 1,
        type_guid: payload_type,
        part_uuid: generate_gpt_uuid()?,
        first_lba: payload_first_lba,
        last_lba: payload_last_lba,
        attributes: 0,
        name: payload_label.to_string(),
    };

    let meta = if has_config {
        let meta_first_lba = payload_end / logical_bs;
        Some(GptPartition {
            part_num: 2,
            type_guid: FERRAID_META_TYPE_GUID_BYTES,
            part_uuid: generate_gpt_uuid()?,
            first_lba: meta_first_lba,
            last_lba: tail_last_lba,
            attributes: 0,
            name: format!("ferraid-meta-{pool_name}"),
        })
    } else {
        None
    };

    Ok(PlannedFreshGpt { payload, meta })
}

/// Non-destructively append a dedicated `FERRAID_META_TYPE_GUID` config
/// partition in available GPT slack (`>= CONFIG_MIN_BYTES` = 8 KiB) on an
/// existing UEFI GPT disk (`--keep-existing-data`).
///
/// Search order:
/// 1. A 1 MiB-aligned `1 MiB` (`DEFAULT_META_PARTITION_BYTES`) window (tail
///    gap preferred, then any interior or head gap).
/// 2. Any 4 KiB-aligned slack window of `8 KiB ..= 1 MiB` (e.g. a head gap
///    between `first_usable_lba` and the first partition at `1 MiB`, or a
///    smaller tail gap).
///
/// - Preserves EVERY existing partition entry verbatim (`part_num`, `type_guid`,
///   `part_uuid`, `first_lba`, `last_lba`, `attributes`, `name`).
/// - Callers must pass `existing.disk_guid` to [`write_gpt_layout`] so the
///   existing `DiskGUID` is also preserved verbatim.
/// - Refuses if a `FERRAID_META_TYPE_GUID` partition already exists.
/// - Errors with actionable guidance when fewer than 8 KiB of free GPT slack
///   exist anywhere on the disk.
pub fn plan_append_meta_partition(
    existing: &GptTable,
    pool_name: &str,
) -> Result<PlannedAppendMeta> {
    validate_logical_bs(existing.logical_bs)?;
    ensure!(
        existing
            .find_by_type(&FERRAID_META_TYPE_GUID_BYTES)
            .is_empty(),
        "disk already contains a ferraid metadata partition ({FERRAID_META_TYPE_GUID}); refusing to append another"
    );

    let mut used_nums: BTreeSet<u32> = BTreeSet::new();
    let mut occupied: Vec<(u64, u64)> = Vec::with_capacity(existing.partitions.len());
    for p in &existing.partitions {
        used_nums.insert(p.part_num);
        occupied.push((p.first_lba, p.last_lba));
    }
    occupied.sort_unstable();

    let next_part_num = (1..=GPT_ENTRY_COUNT)
        .find(|n| !used_nums.contains(n))
        .ok_or_else(|| {
            anyhow::anyhow!(
                "GPT partition table is full (all {GPT_ENTRY_COUNT} slots occupied); \
                 free a partition slot or use --config-placement host"
            )
        })?;

    let lbs = existing.logical_bs;
    let usable_start_bytes = existing.first_usable_lba.saturating_mul(lbs);
    let usable_end_bytes = existing
        .last_usable_lba
        .saturating_add(1)
        .saturating_mul(lbs);

    // Collect free byte gaps: tail gap first, then head / interior gaps in ascending order.
    let mut gaps: Vec<(u64, u64, bool)> = Vec::new();
    let mut cur = usable_start_bytes;
    let mut non_tail: Vec<(u64, u64, bool)> = Vec::new();
    for (first_lba, last_lba) in &occupied {
        let p_start = first_lba.saturating_mul(lbs);
        let p_end = last_lba.saturating_add(1).saturating_mul(lbs);
        if p_start > cur {
            non_tail.push((cur, p_start, false));
        }
        cur = cur.max(p_end);
    }
    if usable_end_bytes > cur {
        gaps.push((cur, usable_end_bytes, true));
    }
    gaps.extend(non_tail);

    // Pass 1: 1 MiB-aligned 1 MiB window.
    let cand_1m = gaps.iter().find_map(|&(g_start, g_end, _)| {
        let end = align_down(g_end, GPT_ALIGN_1MIB);
        let start = end.checked_sub(DEFAULT_META_PARTITION_BYTES)?;
        (start >= g_start).then_some((start, end))
    });

    // Pass 2: 4 KiB-aligned slack window of CONFIG_MIN_BYTES ..= DEFAULT_META_PARTITION_BYTES.
    let cand_4k = gaps.iter().find_map(|&(g_start, g_end, is_tail)| {
        let a_start = g_start.next_multiple_of(GPT_ALIGN_4KIB);
        let a_end = align_down(g_end, GPT_ALIGN_4KIB);
        let avail = a_end.checked_sub(a_start)?;
        if avail < CONFIG_MIN_BYTES {
            return None;
        }
        let size = avail.min(DEFAULT_META_PARTITION_BYTES);
        if is_tail {
            Some((a_end - size, a_end))
        } else {
            Some((a_start, a_start + size))
        }
    });

    let Some((meta_start, meta_end)) = cand_1m.or(cand_4k) else {
        let max_gap = gaps
            .iter()
            .map(|&(s, e, _)| e.saturating_sub(s))
            .max()
            .unwrap_or(0);
        anyhow::bail!(
            "insufficient free GPT slack for a {CONFIG_MIN_BYTES} B ferraid config partition \
             (largest free GPT gap is {max_gap} B); shrink a partition or use \
             --config-placement parity / --config-placement host"
        );
    };

    let meta_first_lba = meta_start / lbs;
    let meta_last_lba = meta_end / lbs - 1;
    ensure!(
        meta_first_lba >= existing.first_usable_lba
            && meta_last_lba <= existing.last_usable_lba
            && occupied
                .iter()
                .all(|&(fs, ls)| meta_last_lba < fs || meta_first_lba > ls),
        "planned appended metadata partition {meta_first_lba}..={meta_last_lba} conflicts with \
         existing partitions or usable bounds {}..={}",
        existing.first_usable_lba,
        existing.last_usable_lba
    );

    let meta = GptPartition {
        part_num: next_part_num,
        type_guid: FERRAID_META_TYPE_GUID_BYTES,
        part_uuid: generate_gpt_uuid()?,
        first_lba: meta_first_lba,
        last_lba: meta_last_lba,
        attributes: 0,
        name: format!("ferraid-meta-{pool_name}"),
    };
    let mut all_partitions = Vec::with_capacity(existing.partitions.len() + 1);
    all_partitions.extend_from_slice(&existing.partitions);
    all_partitions.push(meta.clone());
    all_partitions.sort_by_key(|p| p.part_num);
    Ok(PlannedAppendMeta {
        all_partitions,
        meta,
    })
}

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

// ---- Shared GPT probe helpers --------------------------------------------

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

// ---- Tests ---------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support::temp_disk;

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
            assert_eq!(pp1.len_bytes(lbs) % GPT_ALIGN_1MIB, 0);

            assert_eq!(dp2.first_lba, pp2.first_lba);
            assert_eq!(dp2.last_lba, pp2.last_lba);
            assert_eq!(pp2.first_lba, pp1.last_lba + 1);
            assert_eq!(pp2.len_bytes(lbs), DEFAULT_META_PARTITION_BYTES);
            assert_eq!(pp2.start_bytes(lbs) % GPT_ALIGN_1MIB, 0);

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
            let err =
                ReadAt::read_exact_at(tiny.as_slice(), &mut tmp, tiny.len() as u64).unwrap_err();
            assert_eq!(err.kind(), std::io::ErrorKind::UnexpectedEof);
        }
    }
}
